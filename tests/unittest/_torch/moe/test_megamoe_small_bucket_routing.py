# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MegaMoE's small gen-phase buckets on Rubin, four GPUs (attention DP, EP4), for the model MoE and the DSpark draft
MoE: the routing launch writes the expert slots and the NVFP4 activation straight into the bucket. The kernel gets bit
for bit the inputs of the path that stages them separately, and the layer output matches it up to the order of the
top-k reduction."""

import pickle
import sys
from typing import Optional

import cloudpickle
import pytest
import torch
from _torch.moe.quantize_utils import NVFP4QuantizeUtil
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import SwigluActivation, create_moe
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    MoeLoadBalancer,
    MoeLoadBalancerIterContext,
)
from tensorrt_llm._torch.moe.fused_moe.routing import DeepSeekV4MoeRoutingMethod
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_WORLD_SIZE = 4
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304
_LAYER = 3
# (experts, top-k, bucket rows): the model MoE and the DSpark draft MoE.
_CASES = [(384, 6, 32), (128, 3, 32), (128, 3, 64)]
# Experts copied into the extra slots, one per rank, and boosted in the hot routing.
_HOT_EXPERTS = list(range(_WORLD_SIZE))

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    """Fail on every rank together, so no rank is left waiting in the next collective."""
    problems = mpi_allgather(problem)
    assert not any(problems), problems


def _input_mismatch(fused: tuple, reference: tuple) -> Optional[str]:
    """Which kernel inputs differ between two recorded launches; the fused one's padded rows must route nowhere."""
    rows, activation, scales, ids, weights = fused
    ref_rows, ref_activation, ref_scales, ref_ids, ref_weights = reference
    if rows != ref_rows:
        return "row counts"
    if not (torch.equal(activation, ref_activation) and torch.equal(scales, ref_scales)):
        return "activations"
    if not (
        torch.equal(ids[:rows].long(), ref_ids[:rows].long())
        and torch.equal(weights[:rows], ref_weights[:rows])
    ):
        return "expert slots or weights"
    if not ((ids[rows:] == -1).all() and (weights[rows:] == 0).all()):
        return "padded rows"
    return None


def _close(out: torch.Tensor, expected: torch.Tensor) -> bool:
    """Equal up to the order of the top-k sum, which the 32-row bucket adds in BF16 as the expert rows arrive."""
    scale = expected.float().abs().amax(dim=-1, keepdim=True)
    return bool(((out.float() - expected.float()).abs() <= scale / 16).all())


def _placements(world_size: int, num_experts: int) -> dict:
    """Shuffled one-copy experts for the first layer; the second adds each rank a slot with a hot expert's copy."""
    gen = torch.Generator().manual_seed(11)
    one_copy = torch.randperm(num_experts, generator=gen, device="cpu").tolist()
    shuffled = torch.randperm(num_experts, generator=gen, device="cpu").tolist()
    per_rank = num_experts // world_size
    copies = []
    for rank in range(world_size):
        copies += shuffled[rank * per_rank : (rank + 1) * per_rank] + [_HOT_EXPERTS[rank]]
    return {_LAYER: one_copy, _LAYER + 1: copies}


def _build(weights, bias, num_experts: int, top_k: int, max_tokens: int):
    """Both placements' layers on one static balancer."""
    rank, world_size = mpi_rank(), mpi_world_size()
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    balancer = MoeLoadBalancer(ep_rank=rank, ep_size=world_size, layer_updates_per_iter=0)
    layers = []
    with balancer:
        for layer_idx, assignments in _placements(world_size, num_experts).items():
            config = MoeLoadBalancerConfig(
                num_slots=len(assignments),
                initial_global_assignments={layer_idx: assignments},
                layer_updates_per_iter=0,
            )
            config.setup(ep_rank=rank, ep_size=world_size)
            routing = DeepSeekV4MoeRoutingMethod(
                top_k=top_k,
                n_group=1,
                topk_group=1,
                routed_scaling_factor=1.5,
                callable_e_score_correction_bias=lambda: bias,
                callable_tid2eid=lambda: None,
                is_hashed=False,
            )
            model_config = ModelConfig(
                pretrained_config=PretrainedConfig(
                    architectures=["DeepseekV41ForCausalLM"],
                    hidden_size=_HIDDEN_SIZE,
                    intermediate_size=_INTERMEDIATE_SIZE,
                    num_experts=num_experts,
                    torch_dtype=torch.bfloat16,
                ),
                mapping=mapping,
                quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16),
                moe_backend="MEGAMOE_CUTEDSL",
                max_num_tokens=max_tokens,
                moe_max_num_tokens=max_tokens,
                moe_load_balancer=config,
            )
            layers.append(
                create_moe(
                    routing_method=routing,
                    model_config=model_config,
                    reduce_results=False,
                    layer_idx=layer_idx,
                    activation=SwigluActivation(clamp=10.0),
                    allow_backend_degradation=False,
                )
            )
    for moe in layers:
        moe.load_weights([weights])
        moe.post_load_weights()
    balancer.register_weight_slots_after_to_cuda()
    balancer.finalize_model()
    return layers, balancer


def _inputs(rows: int, hot: bool, gen: torch.Generator, num_experts: int):
    x = torch.randn((rows, _HIDDEN_SIZE), generator=gen, device="cpu") * 0.2
    logits = torch.randn((rows, num_experts), generator=gen, device="cpu")
    if hot:
        logits[:, _HOT_EXPERTS] += 4.0
    return x.to(torch.bfloat16).cuda(), logits.cuda()


def _run(num_experts: int, top_k: int, bucket: int) -> None:
    rank = mpi_rank()
    # The full bucket, then a partial, an idle and a one-row rank; the ladder's top is the next rung up.
    patterns = ([bucket] * _WORLD_SIZE, [bucket - 8, 13, 0, 1])
    torch.cuda.set_device(rank)
    with torch.device("cuda", rank), torch.inference_mode():
        torch.manual_seed(1803)
        bias = torch.randn(num_experts, dtype=torch.float32) * 0.05
        weights = NVFP4QuantizeUtil(
            num_experts=num_experts,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16),
        ).create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        layers, balancer = _build(weights, bias, num_experts, top_k, 2 * bucket)
        del weights
        _assert_on_all_ranks(
            None if all(moe.backend.maps_expert_slots for moe in layers) else "no slot table"
        )

        def forward(moe, x, logits, counts):
            with MoeLoadBalancerIterContext(balancer):
                return moe(x, logits, all_rank_num_tokens=counts)

        route_quant_bucket = MegaMoECuteDsl._route_quant_bucket
        launch_kernel = MegaMoECuteDsl._launch_megamoe_kernel
        routed, launches = [], []

        def recording_route(self, *args, **kwargs):
            staged = route_quant_bucket(self, *args, **kwargs)
            routed.append(staged is not None and staged[0].shape[0] == bucket)
            return staged

        def recording_launch(self, **kwargs):
            if kwargs["launch_max_T"] == bucket:
                rows = kwargs["num_tokens"]
                launches.append(
                    (
                        rows,
                        kwargs["activation"][:rows].clone(),
                        kwargs["activation_sf"][:rows].clone(),
                        kwargs["topk_idx"].clone(),
                        kwargs["topk_weights"].clone(),
                    )
                )
            return launch_kernel(self, **kwargs)

        def reference(moe, x, logits, counts) -> torch.Tensor:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(MegaMoECuteDsl, "_route_quant_bucket", lambda *args, **kwargs: None)
                return forward(moe, x, logits, counts).clone()

        gen = torch.Generator().manual_seed(1900 + rank)
        cases = [(counts, hot) for counts in patterns for hot in (False, True)]
        inputs = [_inputs(counts[rank], hot, gen, num_experts) for counts, hot in cases]
        for i, moe in enumerate(layers):
            for (counts, hot), (x, logits) in zip(cases, inputs):
                label = f"{num_experts} experts top-{top_k} layer {i} rows {counts} hot {hot}"
                routed.clear()
                launches.clear()
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(MegaMoECuteDsl, "_route_quant_bucket", recording_route)
                    patch.setattr(MegaMoECuteDsl, "_launch_megamoe_kernel", recording_launch)
                    # The output aliases the bucket's combine buffer, which the next call reuses.
                    out = forward(moe, x, logits, counts).clone()
                    fused = launches[-1] if launches else None
                    launches.clear()
                    expected = reference(moe, x, logits, counts)
                    separate = launches[-1] if launches else None
                problem = None
                if counts[rank] and not (routed and all(routed)):
                    problem = f"{label}: not routed into the {bucket}-row bucket"
                elif fused is None or separate is None:
                    problem = f"{label}: no {bucket}-row kernel launch"
                elif counts[rank] and (mismatch := _input_mismatch(fused, separate)):
                    problem = f"{label}: kernel {mismatch} differ from the separately staged path"
                elif not torch.isfinite(out).all():
                    problem = f"{label}: non-finite output"
                elif not _close(out, expected):
                    problem = f"{label}: output differs from the separately staged path"
                _assert_on_all_ranks(problem)

        # A CUDA graph of the layer with copies at the full bucket, replayed on new inputs.
        counts, moe = patterns[0], layers[1]
        x, logits = _inputs(counts[rank], False, gen, num_experts)
        graph, slot = torch.cuda.CUDAGraph(), torch.empty_like(x)
        with torch.cuda.graph(graph):
            slot.copy_(forward(moe, x, logits, counts))
        new_x, new_logits = _inputs(counts[rank], True, gen, num_experts)
        x.copy_(new_x)
        logits.copy_(new_logits)
        graph.replay()
        expected = reference(moe, x, logits, counts)
        torch.cuda.synchronize()
        _assert_on_all_ranks(None if _close(slot, expected) else "graph replay differs")
        del graph


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(
    get_sm_version() != 107, reason="Gen-phase MegaMoE kernels with direct inputs are SM107 only"
)
@pytest.mark.parametrize("num_experts, top_k, bucket", _CASES)
def test_megamoe_small_bucket_routing(num_experts: int, top_k: int, bucket: int) -> None:
    if mpi_world_size() == _WORLD_SIZE:
        _run(num_experts, top_k, bucket)
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(_run, num_experts, top_k, bucket) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)
