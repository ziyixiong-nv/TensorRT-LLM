# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash MegaMoE on SM107 with the FP8 shared expert fused into the generation-phase kernel, on four
GPUs (attention DP, EP4) at the hi (636 rows per rank) and mid (210) decode shapes, also with an idle and a short
rank.

The routed rows come from the same fused kernel with an all-zero shared expert. Against FP32 math (those rows plus an
FP32 shared expert) the fused output must be as close as the routed rows plus the separate shared expert (the serving
path's GatedMLP), within 2% of its relative RMS error; both errors are printed. A repeat and a CUDA graph replay are
bit-exact. The model's fusion step declines a launch ladder ending at the mid size and fuses one ending at the hi size.
"""

import pickle
import sys
from types import SimpleNamespace
from typing import Optional

import cloudpickle
import pytest
import torch
import torch.nn.functional as F
from _torch.helpers import per_block_cast_to_fp8_e8m0
from _torch.moe.quantize_utils import NVFP4QuantizeUtil
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_deepseekv4 import (
    DeepseekV4MoE,
    fuse_megamoe_shared_experts,
)
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_WORLD_SIZE = 4
_NUM_EXPERTS = 384
_TOP_K = 6
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304
_CLAMP = 10.0
_SCALING = 1.5
_MAX_NUM_TOKENS = 1024
# Per-rank rows: the full shape, then one with an idle and a short rank.
_SHAPES = {
    "hi": ([636] * 4, [636, 318, 0, 33]),
    "mid": ([210] * 4, [210, 0, 105, 1]),
}
# Largest fused / separate ratio of the rel-RMS error against the FP32 reference.
_ERROR_RATIO = 1.02
# Weight scale of the routed experts too, so the shared expert's output is of the routed output's size.
_WEIGHT_STD = 0.05
_REPLAYS = 3

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    """Fail on every rank together, so no rank is left waiting in the next collective."""
    problems = mpi_allgather(problem)
    assert not any(problems), problems


def _rel_rms(value: torch.Tensor, reference: torch.Tensor) -> float:
    error = (value.float() - reference).pow(2).mean().sqrt()
    return (error / reference.pow(2).mean().sqrt().clamp(min=1e-30)).item()


def _run() -> list:
    """This rank's checks; returns its error statistics."""
    rank, world_size = mpi_rank(), mpi_world_size()
    torch.cuda.set_device(rank)
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    pretrained = PretrainedConfig(
        architectures=["DeepseekV41ForCausalLM"],
        hidden_size=_HIDDEN_SIZE,
        intermediate_size=_INTERMEDIATE_SIZE,
        num_experts=_NUM_EXPERTS,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=_SCALING,
        n_hash_layers=0,
        n_shared_experts=1,
        vocab_size=129280,
        swiglu_limit=_CLAMP,
        torch_dtype=torch.bfloat16,
    )
    shared_quant_config = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128)
    routed_quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)

    def model_config(max_num_tokens: int) -> ModelConfig:
        return ModelConfig(
            pretrained_config=pretrained,
            mapping=mapping,
            quant_config=shared_quant_config,
            moe_backend="MEGAMOE_CUTEDSL",
            max_num_tokens=max_num_tokens,
            moe_max_num_tokens=max_num_tokens,
            megamoe_fuse_shared_expert=True,
            # The separate shared expert then takes the serving path (GatedMLP, FP8 1x128 input).
            use_cuda_graph=True,
        )

    with torch.device("cuda", rank), torch.inference_mode():
        torch.manual_seed(1707)
        routed_weights = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=routed_quant_config,
        ).create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        shared_weights = {}
        for name, shape in (
            ("w1", (_INTERMEDIATE_SIZE, _HIDDEN_SIZE)),
            ("w3", (_INTERMEDIATE_SIZE, _HIDDEN_SIZE)),
            ("w2", (_HIDDEN_SIZE, _INTERMEDIATE_SIZE)),
        ):
            weight, scale = per_block_cast_to_fp8_e8m0(torch.randn(shape) * _WEIGHT_STD)
            shared_weights[f"0.{name}.weight"] = weight
            shared_weights[f"0.{name}.weight_scale"] = scale
        zero_shared_weights = {
            key: torch.zeros_like(value) if key.endswith(".weight") else value
            for key, value in shared_weights.items()
        }
        gate_weight = torch.randn(_NUM_EXPERTS, _HIDDEN_SIZE) / _HIDDEN_SIZE**0.5
        bias = torch.randn(_NUM_EXPERTS, dtype=torch.float32) * 0.05

        def build(
            layer_idx: int,
            shared: dict,
            fuse: Optional[bool],
            max_num_tokens: int = _MAX_NUM_TOKENS,
        ) -> DeepseekV4MoE:
            moe = DeepseekV4MoE(
                num_experts=_NUM_EXPERTS,
                top_k=_TOP_K,
                hidden_size=_HIDDEN_SIZE,
                intermediate_size=_INTERMEDIATE_SIZE,
                shared_expert_intermediate_size=_INTERMEDIATE_SIZE,
                aux_stream_dict={
                    AuxStreamType.MoeShared: torch.cuda.Stream(),
                    AuxStreamType.MoeChunkingOverlap: torch.cuda.Stream(),
                },
                dtype=torch.bfloat16,
                model_config=model_config(max_num_tokens),
                override_quant_config=routed_quant_config,
                layer_idx=layer_idx,
            )
            assert isinstance(moe.experts.backend, MegaMoECuteDsl)
            moe.experts.load_weights([routed_weights])
            moe.experts.post_load_weights()
            moe.gate.load_weights([{"weight": gate_weight, "e_score_correction_bias": bias}])
            moe.shared_experts.gate_up_proj.load_weights(
                [
                    {k: shared[f"0.{w}.{k}"] for k in ("weight", "weight_scale")}
                    for w in ("w1", "w3")
                ]
            )
            moe.shared_experts.down_proj.load_weights(
                [{k: shared[f"0.w2.{k}"] for k in ("weight", "weight_scale")}]
            )
            if fuse:
                assert moe.experts.fuse_shared_expert(moe.shared_experts)
                moe.shared_experts = None
            elif fuse is not None:
                moe.experts.backend.decline_shared_expert()
                moe.shared_experts.gate_up_proj.post_load_weights()
                moe.shared_experts.down_proj.post_load_weights()
            return moe

        # The model's fusion step, which needs the launch ladder to reach 256 tokens per rank on SM107.
        for layer_idx, (ladder_top, fuses) in enumerate(((210, False), (636, True)), start=4):
            moe = build(layer_idx, shared_weights, None, max_num_tokens=ladder_top)
            decision = fuse_megamoe_shared_experts([SimpleNamespace(mlp=moe)])
            _assert_on_all_ranks(
                None
                if decision is fuses
                else f"{ladder_top}-token ladder: fusion decision {decision}"
            )
            del moe

        # The fused layers share the workspaces, so consecutive calls alternate epoch parity. Only the separate
        # layer's shared expert runs: MoE layers of another kernel must not interleave on the same workspace.
        fused_layers = [build(0, shared_weights, True), build(1, shared_weights, True)]
        routed_only = build(2, zero_shared_weights, True)
        separate_shared = build(3, shared_weights, False).shared_experts

        def dequantize(projection: str) -> torch.Tensor:
            weight = shared_weights[f"0.{projection}.weight"]
            scale = shared_weights[f"0.{projection}.weight_scale"]
            scale = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
            return weight.float() * scale[: weight.shape[0], : weight.shape[1]]

        w1, w3, w2 = dequantize("w1"), dequantize("w3"), dequantize("w2")

        def shared_reference(x: torch.Tensor) -> torch.Tensor:
            gate = (x.float() @ w1.t()).clamp(max=_CLAMP)
            up = (x.float() @ w3.t()).clamp(-_CLAMP, _CLAMP)
            return (F.silu(gate) * up) @ w2.t()

        torch.manual_seed(1708 + rank)
        calls = []
        for shape, patterns in _SHAPES.items():
            for counts in patterns:
                x = torch.randn((counts[rank], _HIDDEN_SIZE), dtype=torch.bfloat16)
                calls.append((f"{shape} {counts}", fused_layers[len(calls) % 2], x, counts))

        stats, first = [], []
        for label, moe, x, counts in calls:
            fused = moe(x, all_rank_num_tokens=counts).clone()
            routed = routed_only(x, all_rank_num_tokens=counts).clone()
            first.append(fused)
            problem = None if torch.isfinite(fused).all() else f"{label}: non-finite fused output"
            if problem is None and x.shape[0] > 0:
                shared = shared_reference(x)
                expected = routed.float() + shared
                # The serving path adds the separate shared expert's BF16 output to the routed rows.
                separate_out = routed + separate_shared(x)
                fused_error, separate_error = (
                    _rel_rms(fused, expected),
                    _rel_rms(separate_out, expected),
                )
                stats.append(
                    f"rank {rank} {label}: rel-RMS vs FP32 fused {fused_error:.3e} separate {separate_error:.3e}; "
                    f"shared part fused {_rel_rms(fused.float() - routed.float(), shared):.3e} separate "
                    f"{_rel_rms(separate_out.float() - routed.float(), shared):.3e}; "
                    f"max |fused - separate| {(fused.float() - separate_out.float()).abs().max().item():.3e}"
                )
                if fused_error > separate_error * _ERROR_RATIO:
                    problem = f"{label}: fused rel-RMS {fused_error} vs separate {separate_error}"
            _assert_on_all_ranks(problem)

        again = [moe(x, all_rank_num_tokens=counts).clone() for _, moe, x, counts in calls]
        for i, out in enumerate(again):
            _assert_on_all_ranks(
                None if torch.equal(out, first[i]) else f"repeat: {calls[i][0]} differs"
            )

        graph = torch.cuda.CUDAGraph()
        slots = [torch.empty_like(out) for out in first]
        with torch.cuda.graph(graph):
            for slot, (_, moe, x, counts) in zip(slots, calls):
                slot.copy_(moe(x, all_rank_num_tokens=counts))
        for replay in range(_REPLAYS):
            for slot in slots:
                slot.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            for i, slot in enumerate(slots):
                same = torch.equal(slot, first[i])
                _assert_on_all_ranks(None if same else f"replay {replay}: {calls[i][0]} differs")
        del graph
        return stats


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(
    get_sm_version() != 107, reason="The generation-phase MegaMoE kernel is SM107-only"
)
def test_megamoe_shared_expert_sm107() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        # Launched on four MPI ranks: each runs its own share.
        print("\n".join(_run()))
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Runs on {_WORLD_SIZE} MPI ranks or spawns its own")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        futures = [executor.submit(_run) for _ in range(_WORLD_SIZE)]
        stats = [line for future in futures for line in future.result()]
    print("\n".join(stats))
