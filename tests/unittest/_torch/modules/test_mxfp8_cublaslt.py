# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The opt-in cuBLASLt route of SM107 MXFP8 GEMMs matches the CuTe DSL GEMMs it replaces."""

import pytest
import torch

from tensorrt_llm._torch.modules import mxfp8_cublaslt


def _sm107_dsl() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        return False
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    return IS_CUTLASS_DSL_RUBIN_AVAILABLE


def _weight(rows: int, cols: int, scale_rows: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    weight = (torch.randn(rows, cols, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.randint(
        118, 124, (scale_rows, cols // 32), device="cuda", dtype=torch.uint8, generator=g
    )
    return weight, scale


def _qkv_a_linear():
    """The CSA2 fused QKV-A shape as a native MXFP8 linear."""
    from tensorrt_llm._torch.modules.linear import Linear
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    with torch.device("cuda"):
        linear = Linear(
            5120,
            1792,
            bias=False,
            dtype=torch.bfloat16,
            quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8),
        )
    weight, scale = _weight(1792, 5120, 1792, seed=1)
    linear.load_weights([{"weight": weight, "weight_scale": scale}])
    return linear


def _engram_wkv():
    from tensorrt_llm._torch.modules.engram.projection import EngramFp8Projection

    with torch.device("cuda"):
        projection = EngramFp8Projection(6144, 25600, torch.bfloat16)
    weight, scale = _weight(25600, 6144, 25600 // 32, seed=2)
    projection.load_weights([{"weight": weight, "scale": scale}])
    if not projection.supports_mxfp8_k64():
        pytest.skip("no SM107 K64 MXFP8 GEMM for the Engram WKV")
    return projection


@pytest.mark.skipif(not _sm107_dsl(), reason="SM107 with the CuTe DSL")
@pytest.mark.parametrize("site", ["linear", "engram", "graph"])
@torch.inference_mode()
def test_cublaslt_route_matches_native(monkeypatch, site):
    """Knob off vs on at eager prefill rows (linear, Engram WKV) and in a captured breakable-graph region."""
    monkeypatch.setattr(mxfp8_cublaslt, "_MIN_M", 0)
    monkeypatch.setattr(mxfp8_cublaslt, "_GRAPH_MIN_M", 0)
    calls = []
    scaled_mm = torch._scaled_mm

    def spy(*args, **kwargs):
        calls.append(tuple(args[0].shape))
        return scaled_mm(*args, **kwargs)

    monkeypatch.setattr(torch, "_scaled_mm", spy)
    rows = 1280 if site == "graph" else 4096
    torch.manual_seed(rows)
    if site == "engram":
        module = _engram_wkv()
        act, act_scale = torch.ops.trtllm.mxfp8_quantize(
            torch.randn(rows, 6144, device="cuda", dtype=torch.bfloat16), True
        )

        def run():
            out = torch.empty((rows, 25600), device="cuda", dtype=torch.bfloat16)
            return module.forward_mxfp8_k64(act, act_scale.view(torch.uint8), out)
    else:
        module = _qkv_a_linear()
        x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)

        def run():
            return module(x)

    expected = run()
    assert not calls
    if site == "graph":
        from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

        monkeypatch.setattr(mxfp8_cublaslt, "_GRAPH_MIN_M", 1024)
        with enable_breakable_cuda_graph():
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = run()
        graph.replay()
    else:
        monkeypatch.setattr(mxfp8_cublaslt, "_MIN_M", 4096)
        actual = run()
    torch.cuda.synchronize()
    version = mxfp8_cublaslt._cublaslt_version()
    if version < mxfp8_cublaslt._MIN_CUBLASLT_VERSION:
        assert not calls, f"cuBLASLt {version} is below the guard but ran: {calls}"
        pytest.skip(f"cuBLASLt {version} < 13.8: the guard kept the native GEMM")
    assert len(calls) == (2 if site == "graph" else 1), calls
    torch.testing.assert_close(
        actual, expected, rtol=2**-7, atol=1e-3 * expected.abs().max().item()
    )
