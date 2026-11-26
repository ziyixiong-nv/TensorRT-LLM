# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4 router GEMM that routes in its own launch (SM107) against the router GEMM and
``routing_method.apply``."""

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.moe.fused_moe.routing import DeepSeekV4MoeRoutingMethod

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or not IS_CUTLASS_DSL_AVAILABLE,
    reason="Requires SM107 and the CuTe DSL",
)

NUM_EXPERTS, TOP_K, HIDDEN, SCALING = 384, 6, 5120, 2.5


def _inputs(num_tokens, ties):
    generator = torch.Generator(device="cuda").manual_seed(num_tokens)
    x = (torch.randn(num_tokens, HIDDEN, device="cuda", generator=generator) * 2).bfloat16()
    weight = (
        torch.randn(NUM_EXPERTS, HIDDEN, device="cuda", generator=generator) * 0.02
    ).bfloat16()
    bias = torch.randn(NUM_EXPERTS, device="cuda", generator=generator) * 0.05
    if ties:
        # Expert pairs with equal logits and biases: picks tie across lanes and both halves.
        weight[1::2] = weight[0::2]
        bias[1::2] = bias[0::2]
        weight[NUM_EXPERTS // 2 :: 7] = weight[0 : NUM_EXPERTS // 2 : 7]
        bias[NUM_EXPERTS // 2 :: 7] = bias[0 : NUM_EXPERTS // 2 : 7]
    return x, weight, bias


# From ~1K tokens cuBLAS does not split K, so the reference logits sum K in the kernel's order.
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("num_tokens", [1037, 4097, 12345, 32768, 65536])
def test_router_gemm_topk_is_bitwise_to_gemm_then_apply(num_tokens, ties):
    from tensorrt_llm._torch.kernels.rubin.router_gemm_topk import router_gemm_topk

    x, weight, bias = _inputs(num_tokens, ties)
    routing = DeepSeekV4MoeRoutingMethod(
        top_k=TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=SCALING,
        callable_e_score_correction_bias=lambda: bias,
        callable_tid2eid=lambda: None,
        is_hashed=False,
    )
    logits = torch.ops.trtllm.dsv3_router_gemm_op(x, weight.t(), bias=None, out_dtype=torch.float32)
    expected = routing.apply(logits)

    def filled():
        return (
            torch.full((num_tokens, TOP_K), -1, dtype=torch.int32, device="cuda"),
            torch.full((num_tokens, TOP_K), float("nan"), device="cuda"),
        )

    eager = filled()
    router_gemm_topk(x, weight, bias, TOP_K, SCALING, out=eager)
    graphed = filled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        router_gemm_topk(x, weight, bias, TOP_K, SCALING, out=graphed)
    for _ in range(2):
        graphed[0].fill_(-1)
        graphed[1].fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        for actual in (eager, graphed):
            torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
            torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)


# Grids of 2 and 4 clusters run several tiles per CTA, so the cross-half hand-off slots get reused.
@pytest.mark.parametrize(
    "num_tokens, ties, max_clusters",
    [(1037, True, 2), (8192, True, 4), (32768, False, 0), (65536, True, 0)],
)
def test_router_gemm_topk_cluster_merge_is_bitwise_to_default(
    monkeypatch, num_tokens, ties, max_clusters
):
    from tensorrt_llm._torch.kernels.rubin import router_gemm_topk as module

    x, weight, bias = _inputs(num_tokens, ties)
    if ties:
        # Strong experts tied across the 64-expert borders of the three epilogue groups, in both halves.
        later, earlier = [64, 128, 256, 320], [63, 127, 255, 319]
        weight[later] = (weight[later].float() * 3).bfloat16()
        weight[earlier] = weight[later]
        bias[earlier] = bias[later]
    compiled = []
    compile_kernel = module._compile
    monkeypatch.setattr(
        module, "_compile", lambda *args: compiled.append(args[-1]) or compile_kernel(*args)
    )
    results = []
    for knob in ("0", "1"):
        monkeypatch.setenv("TRTLLM_V4_ROUTER_CLUSTER_MERGE", knob)
        out = (
            torch.full((num_tokens, TOP_K), -1, dtype=torch.int32, device="cuda"),
            torch.full((num_tokens, TOP_K), float("nan"), device="cuda"),
        )
        for _ in range(2):
            module.router_gemm_topk(
                x, weight, bias, TOP_K, SCALING, max_clusters=max_clusters, out=out
            )
        results.append(out)
    torch.cuda.synchronize()
    assert compiled == [False, False, True, True]
    torch.testing.assert_close(results[1][0], results[0][0], atol=0, rtol=0)
    torch.testing.assert_close(results[1][1], results[0][1], atol=0, rtol=0)
