# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash MoE layer on MegaMoE with a separate shared expert, on four GPUs (attention DP, EP4): a forward
that moe_max_num_tokens splits into three chunks must match the same forward run in one chunk, chunk by chunk, also
with an idle and a short rank."""

import pickle
import sys
from typing import Optional

import cloudpickle
import pytest
import torch
from _torch.helpers import per_block_cast_to_fp8_e8m0
from _torch.moe.quantize_utils import NVFP4QuantizeUtil
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4MoE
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
_MAX_NUM_TOKENS = 1024
_CHUNK_TOKENS = 256
# Per-rank rows: all ranks full, then an idle and a short rank.
_COUNTS = ([600] * 4, [600, 300, 0, 33])
# Largest relative RMS difference of a chunk's rows from the one-chunk forward; aliased chunks differ by ~0.19.
_TOLERANCE = 0.02
_WEIGHT_STD = 0.05

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    """Fail on every rank together, so no rank is left waiting in the next collective."""
    problems = mpi_allgather(problem)
    assert not any(problems), problems


def _rel_rms(value: torch.Tensor, reference: torch.Tensor) -> float:
    error = (value.float() - reference.float()).pow(2).mean().sqrt()
    return (error / reference.float().pow(2).mean().sqrt().clamp(min=1e-30)).item()


def _run() -> list:
    """This rank's checks; returns its per-chunk differences."""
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
        routed_scaling_factor=1.5,
        n_hash_layers=0,
        n_shared_experts=1,
        vocab_size=129280,
        swiglu_limit=10.0,
        torch_dtype=torch.bfloat16,
    )
    shared_quant_config = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128)
    routed_quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)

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
            shared_weights[name] = per_block_cast_to_fp8_e8m0(torch.randn(shape) * _WEIGHT_STD)
        gate_weight = torch.randn(_NUM_EXPERTS, _HIDDEN_SIZE) / _HIDDEN_SIZE**0.5
        bias = torch.randn(_NUM_EXPERTS, dtype=torch.float32) * 0.05

        def build(layer_idx: int, moe_max_num_tokens: int) -> DeepseekV4MoE:
            model_config = ModelConfig(
                pretrained_config=pretrained,
                mapping=mapping,
                quant_config=shared_quant_config,
                moe_backend="MEGAMOE_CUTEDSL",
                max_num_tokens=_MAX_NUM_TOKENS,
                moe_max_num_tokens=moe_max_num_tokens,
                use_cuda_graph=True,
            )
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
                model_config=model_config,
                override_quant_config=routed_quant_config,
                layer_idx=layer_idx,
            )
            assert isinstance(moe.experts.backend, MegaMoECuteDsl)
            moe.experts.load_weights([routed_weights])
            moe.experts.post_load_weights()
            moe.gate.load_weights([{"weight": gate_weight, "e_score_correction_bias": bias}])
            moe.shared_experts.gate_up_proj.load_weights(
                [
                    {"weight": shared_weights[w][0], "weight_scale": shared_weights[w][1]}
                    for w in ("w1", "w3")
                ]
            )
            moe.shared_experts.down_proj.load_weights(
                [{"weight": shared_weights["w2"][0], "weight_scale": shared_weights["w2"][1]}]
            )
            moe.shared_experts.gate_up_proj.post_load_weights()
            moe.shared_experts.down_proj.post_load_weights()
            return moe

        chunked, whole = build(0, _CHUNK_TOKENS), build(1, _MAX_NUM_TOKENS)
        torch.manual_seed(1708 + rank)
        stats = []
        for counts in _COUNTS:
            x = torch.randn((counts[rank], _HIDDEN_SIZE), dtype=torch.bfloat16)
            expected = whole(x, all_rank_num_tokens=counts).clone()
            out = chunked(x, all_rank_num_tokens=counts)
            problem = None
            if out.shape != expected.shape or not torch.isfinite(out).all():
                problem = f"{counts}: output {tuple(out.shape)} (finite: {torch.isfinite(out).all().item()})"
            elif x.shape[0] > 0:
                # The scheduler splits every rank's rows into as many chunks as the busiest rank needs.
                num_chunks = -(-max(counts) // _CHUNK_TOKENS)
                errors = [
                    _rel_rms(value, reference)
                    for value, reference in zip(
                        out.tensor_split(num_chunks), expected.tensor_split(num_chunks)
                    )
                ]
                stats.append(
                    f"rank {rank} rows {counts}: rel-RMS per chunk vs one chunk "
                    + " ".join(f"{e:.3e}" for e in errors)
                )
                if max(errors) > _TOLERANCE:
                    problem = f"{counts}: chunk rel-RMS {errors} > {_TOLERANCE}"
            _assert_on_all_ranks(problem)
        return stats


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(
    get_sm_version() not in (100, 103, 107), reason="MegaMoE CuteDSL on SM100/SM103/SM107"
)
def test_megamoe_chunked_forward() -> None:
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
