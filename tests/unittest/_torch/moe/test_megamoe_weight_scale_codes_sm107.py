# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MegaMoE on SM107 with the routed weights' scale factors as exponent-offset codes
(TLLM_MEGAMOE_WEIGHT_SCALE_CODES=1): the layer's output equals, byte for byte, that of the kernel reading the E4M3
scales. On one GPU with a DeepSeek-V4.1 checkpoint's experts at a decode rank's rows (528 over 25 experts, 204 over
24), eagerly and in a CUDA graph; on four ranks with power-of-two synthetic scales, the shared expert separate and
fused, the split and the shared AB plans, idle and short ranks, and graph replays."""

import contextlib
import json
import os
import pickle
import sys
from typing import Optional

import cloudpickle
import pytest
import torch
from _torch.moe.quantize_utils import FP8BlockScalesQuantizeUtil, NVFP4QuantizeUtil
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4MoE
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op
from tensorrt_llm._torch.moe.fused_moe import (
    RenormalizeMoeRoutingMethod,
    SwigluActivation,
    create_moe,
)
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_KNOB = "TLLM_MEGAMOE_WEIGHT_SCALE_CODES"
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304
_TOP_K = 6
_CLAMP = 10.0
# A DeepSeek-V4.1 NVFP4 checkpoint (its routed experts converted from MXFP4); the one-GPU cases need it.
_CHECKPOINT = os.environ.get(
    "MEGAMOE_SCALE_CODES_CHECKPOINT",
    os.path.join(
        os.environ.get("LLM_MODELS_ROOT", "/nonexistent"),
        "nvidia_deepseek-v4.1-flash-1017-nvfp4/hf/hf-480550d_orig",
    ),
)
_CHECKPOINT_LAYER = 7

_WORLD_SIZE = 4
_NUM_EXPERTS = 384
# A mid rank (split AB plan), a hi bucket with idle and short ranks, a shared-plan bucket.
_COUNTS = ([204] * 4, [528, 300, 0, 1], [64] * 4)
_REPLAYS = 2

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


@contextlib.contextmanager
def _codes(on: bool, launches: list):
    """Run with or without the codes; ``launches`` gets, per MegaMoE launch, whether it carried codes."""
    op = cute_dsl_megamoe_custom_op.run_cute_dsl_megamoe_nvfp4_blackwell

    def recording(*args, **kwargs):
        launches.append(kwargs.get("fc1_scale_codes") is not None)
        return op(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(_KNOB, "1" if on else "0")
        patch.setattr(cute_dsl_megamoe_custom_op, "run_cute_dsl_megamoe_nvfp4_blackwell", recording)
        yield


def _checkpoint_experts(experts: int) -> dict:
    """The first ``experts`` routed experts of one checkpoint layer, named as ``load_weights`` takes them."""
    from safetensors import safe_open

    with open(os.path.join(_CHECKPOINT, "model.safetensors.index.json")) as fh:
        weight_map = json.load(fh)["weight_map"]
    weights = {}
    for expert in range(experts):
        for proj in ("w1", "w2", "w3"):
            for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                key = f"layers.{_CHECKPOINT_LAYER}.ffn.experts.{expert}.{proj}.{suffix}"
                with safe_open(
                    os.path.join(_CHECKPOINT, weight_map[key]), framework="pt", device="cpu"
                ) as f:
                    weights[f"{expert}.{proj}.{suffix}"] = f.get_tensor(key).cuda()
    return weights


@pytest.mark.skipif(
    get_sm_version() != 107, reason="The generation-phase MegaMoE kernel is SM107-only"
)
@pytest.mark.skipif(
    not os.path.isdir(_CHECKPOINT), reason="Needs the DeepSeek-V4.1 NVFP4 checkpoint"
)
@pytest.mark.parametrize("rows,experts", [(528, 25), (204, 24)])
def test_megamoe_weight_scale_codes_checkpoint_experts(
    rows: int, experts: int, monkeypatch
) -> None:
    monkeypatch.setenv(_KNOB, "1")
    mapping = Mapping(
        world_size=1,
        rank=0,
        gpus_per_node=1,
        tp_size=1,
        moe_ep_size=1,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            num_experts=experts,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16),
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=rows,
        moe_max_num_tokens=rows,
    )
    with torch.device("cuda", 0), torch.inference_mode():
        moe = create_moe(
            routing_method=RenormalizeMoeRoutingMethod(top_k=_TOP_K),
            model_config=model_config,
            reduce_results=False,
            activation=SwigluActivation(clamp=_CLAMP),
        )
        moe.load_weights([_checkpoint_experts(experts)])
        moe.post_load_weights()
        assert isinstance(moe.backend, MegaMoECuteDsl)
        assert moe.backend._scale_codes is not None, "the checkpoint's scales were not encoded"
        gen = torch.Generator(device="cuda").manual_seed(1702)
        x = (
            torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda", generator=gen)
            * 0.2
        )
        logits = torch.randn((rows, experts), dtype=torch.bfloat16, device="cuda", generator=gen)

        def call(on: bool):
            launches = []
            with _codes(on, launches):
                out = moe(x, logits, all_rank_num_tokens=[rows]).clone()
            assert launches and all(code == on for code in launches), launches
            return out

        plain, coded, plain2 = call(False), call(True), call(False)
        assert _same_bits(plain, plain2), "the plain kernel is not deterministic here"
        assert _same_bits(plain, coded), "the coded kernel's output differs"

        with _codes(True, []):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = moe(x, logits, all_rank_num_tokens=[rows])
        x.copy_(
            torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda", generator=gen)
            * 0.2
        )
        expected = call(False)
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert _same_bits(captured, expected), "the coded graph replay differs"


def _powers_of_two(scale: torch.Tensor) -> torch.Tensor:
    """Pair-equal power-of-two E4M3 scales within 15 octaves, from synthetic per-16 ones."""
    pair = torch.maximum(scale.float()[:, 0::2], scale.float()[:, 1::2]).clamp_min(2.0**-6)
    exponent = torch.ceil(torch.log2(pair)).clamp(-6, 8)
    return torch.exp2(exponent).repeat_interleave(2, dim=-1).to(torch.float8_e4m3fn)


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    """Fail on every rank together, so no rank is left waiting in the next collective."""
    problems = mpi_allgather(problem)
    assert not any(problems), problems


def _run(counts_cases: tuple = _COUNTS, graph_replays: int = _REPLAYS) -> None:
    for fuse_shared in (False, True):
        _run_layer(fuse_shared, counts_cases, graph_replays)


def _run_layer(fuse_shared: bool, counts_cases: tuple, graph_replays: int) -> None:
    rank, world_size = mpi_rank(), mpi_world_size()
    torch.cuda.set_device(rank)
    os.environ[_KNOB] = "1"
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
        swiglu_limit=_CLAMP,
        torch_dtype=torch.bfloat16,
    )
    shared_quant_config = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128)
    routed_quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    model_config = ModelConfig(
        pretrained_config=pretrained,
        mapping=mapping,
        quant_config=shared_quant_config,
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=1024,
        moe_max_num_tokens=1024,
        megamoe_fuse_shared_expert=fuse_shared,
        use_cuda_graph=True,
    )
    with torch.device("cuda", rank), torch.inference_mode():
        torch.manual_seed(1701)
        routed = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=routed_quant_config,
        ).create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        for key in [k for k in routed if k.endswith(".weight_scale")]:
            routed[key] = _powers_of_two(routed[key])
        shared = FP8BlockScalesQuantizeUtil(
            num_experts=1,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=shared_quant_config,
        ).create_weights(use_e8m0_scale=True)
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
            layer_idx=0,
        )
        assert isinstance(moe.experts.backend, MegaMoECuteDsl)
        moe.experts.load_weights([routed])
        moe.experts.post_load_weights()
        moe.gate.load_weights(
            [
                {
                    "weight": torch.randn(_NUM_EXPERTS, _HIDDEN_SIZE) / _HIDDEN_SIZE**0.5,
                    "e_score_correction_bias": torch.randn(_NUM_EXPERTS, dtype=torch.float32)
                    * 0.05,
                }
            ]
        )
        moe.shared_experts.gate_up_proj.load_weights(
            [{k: shared[f"0.{w}.{k}"] for k in ("weight", "weight_scale")} for w in ("w1", "w3")]
        )
        moe.shared_experts.down_proj.load_weights(
            [{k: shared[f"0.w2.{k}"] for k in ("weight", "weight_scale")}]
        )
        moe.shared_experts.gate_up_proj.post_load_weights()
        moe.shared_experts.down_proj.post_load_weights()
        problem = (
            None if moe.experts.backend._scale_codes is not None else "the scales were not encoded"
        )
        _assert_on_all_ranks(problem)
        gen = torch.Generator(device="cuda").manual_seed(100 + rank)

        def hidden(rows: int) -> torch.Tensor:
            return (0.5 * torch.randn(rows, _HIDDEN_SIZE, generator=gen, device="cuda")).to(
                torch.bfloat16
            )

        def call(x: torch.Tensor, counts: list, on: bool):
            launches = []
            with _codes(on, launches):
                out = moe(x, all_rank_num_tokens=counts).clone()
            return out, launches

        for counts in counts_cases:
            rows = counts[rank]
            inputs = [hidden(rows) for _ in range(2)]
            problem = None
            for index, x in enumerate(inputs):
                plain, plain_launches = call(x, counts, False)
                coded, coded_launches = call(x, counts, True)
                where = f"fuse_shared {fuse_shared} {counts} input {index}"
                if any(plain_launches) or not all(coded_launches):
                    problem = f"{where}: launches plain {plain_launches} coded {coded_launches}"
                elif not _same_bits(plain, coded):
                    problem = f"{where}: the output differs"
                if problem:
                    break
            _assert_on_all_ranks(problem)

        if not graph_replays:
            return
        counts = _COUNTS[1]
        rows = counts[rank]
        x = hidden(rows)
        sources = [hidden(rows) for _ in range(graph_replays)]
        expected = [call(source, counts, False)[0] for source in sources]
        with _codes(True, []):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = moe(x, all_rank_num_tokens=counts)
        for replay, source in enumerate(sources):
            # A plain call on other inputs between the replays.
            call(hidden(rows), counts, False)
            x.copy_(source)
            captured.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            _assert_on_all_ranks(
                None if _same_bits(captured, expected[replay]) else f"replay {replay} differs"
            )
        del graph


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(
    get_sm_version() != 107, reason="The generation-phase MegaMoE kernel is SM107-only"
)
def test_megamoe_weight_scale_codes_sm107() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        _run()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Runs on {_WORLD_SIZE} MPI ranks or spawns its own")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        futures = [executor.submit(_run) for _ in range(_WORLD_SIZE)]
        for future in futures:
            future.result()
