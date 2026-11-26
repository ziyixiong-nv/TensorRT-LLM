# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MegaMoE on SM107 handing its top-k sum to the next mHC split boundary (MegaMoePolledRows) on four GPUs: the
boundary's outputs equal, byte for byte, those of the launch that sums its own rows, eagerly and in CUDA graphs."""

import contextlib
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
from tensorrt_llm._torch.modules.mhc.mhc_lowm import mhc_post_collapse_norm
from tensorrt_llm._torch.moe.fused_moe.mega_moe import (
    MegaMoECuteDsl,
    MegaMoePolledRows,
    MegaMoeUnreduced,
)
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_WORLD_SIZE = 4
_NUM_EXPERTS = 96
_TOP_K = 6
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304
_CLAMP = 10.0
_SCALING = 1.5
_MAX_NUM_TOKENS = 256
_NORM_EPS = 1e-20
# Rows per rank: the mid decode step (34 requests x 6 tokens), an idle and a short rank, above one wave of SMs.
_COUNTS = ([204] * 4, [204, 150, 0, 1], [256] * 4)
_REPLAYS = 3

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    """Fail on every rank together, so no rank is left waiting in the next collective."""
    problems = mpi_allgather(problem)
    assert not any(problems), problems


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


@contextlib.contextmanager
def _own_reduce():
    """The MegaMoE launch sums its own top-k rows (the hand-off without the polled rows)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MegaMoECuteDsl, "defers_topk_reduce", lambda self: False)
        yield


def _run() -> None:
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
    model_config = ModelConfig(
        pretrained_config=pretrained,
        mapping=mapping,
        quant_config=shared_quant_config,
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=_MAX_NUM_TOKENS,
        moe_max_num_tokens=_MAX_NUM_TOKENS,
        megamoe_fuse_shared_expert=False,
        # The separate shared expert then takes the serving path (GatedMLP).
        use_cuda_graph=True,
    )

    with torch.device("cuda", rank), torch.inference_mode():
        torch.manual_seed(1701)
        routed_weights = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=routed_quant_config,
        ).create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        shared_weights = FP8BlockScalesQuantizeUtil(
            num_experts=1,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=shared_quant_config,
        ).create_weights(use_e8m0_scale=True)
        gate_weight = torch.randn(_NUM_EXPERTS, _HIDDEN_SIZE) / _HIDDEN_SIZE**0.5
        bias = torch.randn(_NUM_EXPERTS, dtype=torch.float32) * 0.05

        def build(layer_idx: int) -> DeepseekV4MoE:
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
                    {k: shared_weights[f"0.{w}.{k}"] for k in ("weight", "weight_scale")}
                    for w in ("w1", "w3")
                ]
            )
            moe.shared_experts.down_proj.load_weights(
                [{k: shared_weights[f"0.w2.{k}"] for k in ("weight", "weight_scale")}]
            )
            moe.shared_experts.gate_up_proj.post_load_weights()
            moe.shared_experts.down_proj.post_load_weights()
            return moe

        # The two layers share the MegaMoE workspaces, so consecutive calls alternate epoch parity.
        layers = [build(i) for i in range(2)]
        defers = layers[0].experts.backend.defers_topk_reduce()
        _assert_on_all_ranks(None if defers else "the backend keeps its top-k reduce")
        gen = torch.Generator(device="cuda").manual_seed(100 + rank)

        def hidden(rows: int) -> torch.Tensor:
            x = 0.5 * torch.randn(rows, _HIDDEN_SIZE, generator=gen, device="cuda")
            return x.to(torch.bfloat16)

        def boundary_inputs(rows: int) -> tuple:
            """The split boundary's residual, post, comb, pre and norm weight."""
            res = torch.randn(rows, 4, _HIDDEN_SIZE, generator=gen, device="cuda")
            post = 2 * torch.sigmoid(torch.randn(rows, 4, generator=gen, device="cuda"))
            comb = torch.softmax(torch.randn(rows, 4, 4, generator=gen, device="cuda"), -1)
            pre = torch.sigmoid(torch.randn(rows, 4, generator=gen, device="cuda")) + 1e-6
            weight = 1 + 0.1 * torch.randn(_HIDDEN_SIZE, generator=gen, device="cuda")
            return res.to(torch.bfloat16), post, comb, pre, weight.to(torch.bfloat16)

        def forward(layer: DeepseekV4MoE, x: torch.Tensor, counts: list):
            """The decoder layer's call: un-reduced for the next split entry, plain on an idle rank."""
            if x.shape[0] == 0:
                return layer(x, all_rank_num_tokens=counts)
            return layer(x, all_rank_num_tokens=counts, do_finalize=False)

        def boundary(out, inputs: tuple) -> list:
            return [t.clone() for t in mhc_post_collapse_norm(out, *inputs, _NORM_EPS)]

        def case(layer: DeepseekV4MoE, counts: list, polled_first: bool) -> Optional[str]:
            rows = counts[rank]
            x, inputs = hidden(rows), boundary_inputs(rows)
            outs = {}
            for polled in (polled_first, not polled_first):
                with contextlib.nullcontext() if polled else _own_reduce():
                    out = forward(layer, x, counts)
                if rows:
                    kind = MegaMoePolledRows if polled else MegaMoeUnreduced
                    if not isinstance(out, kind):
                        return f"{counts}: {type(out).__name__}, expected {kind.__name__}"
                    outs[polled] = boundary(out, inputs)
            if rows and not all(_same_bits(a, b) for a, b in zip(outs[True], outs[False])):
                return f"{counts}: the boundary's outputs differ"
            return None

        for i, counts in enumerate(_COUNTS):
            for j, layer in enumerate(layers):
                _assert_on_all_ranks(case(layer, counts, polled_first=(i + j) % 2 == 0))

        full = _COUNTS[0]
        x = hidden(full[rank])
        with _own_reduce():
            expected = forward(layers[0], x, full).finalize().clone()
        polled = forward(layers[0], x, full)
        same = isinstance(polled, MegaMoePolledRows) and _same_bits(polled.finalize(), expected)
        _assert_on_all_ranks(None if same else "finalize() differs from the launch's own reduce")

        xs = [hidden(full[rank]) for _ in layers]
        inputs = [boundary_inputs(full[rank]) for _ in layers]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = [boundary(forward(layers[0], xs[0], full), inputs[0])]
            with _own_reduce():
                captured.append(boundary(forward(layers[1], xs[1], full), inputs[1]))
        for replay in range(_REPLAYS):
            for x, layer_inputs in zip(xs, inputs):
                x.copy_(hidden(full[rank]))
                for t, new in zip(layer_inputs, boundary_inputs(full[rank])):
                    t.copy_(new)
            graph.replay()
            torch.cuda.synchronize()
            for j, layer in enumerate(layers):
                with _own_reduce():
                    want = boundary(forward(layer, xs[j], full), inputs[j])
                same = all(_same_bits(a, b) for a, b in zip(captured[j], want))
                _assert_on_all_ranks(None if same else f"replay {replay}: layer {j} differs")
        del graph


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(
    get_sm_version() != 107, reason="The generation-phase MegaMoE kernel is SM107-only"
)
def test_megamoe_polled_rows_sm107() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        # Launched on four MPI ranks: each runs its own share.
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
