# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for SM107 FP32 K-plane O-B -> mHC fusion (`ob_mhc_kplane`)."""

import pytest
import torch
__extra_import_path__ = ["../../..", "../../../../.."]
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep.ops.residual.ob_mhc_kplane import (  # noqa: E501
    ob_mhc_kplane,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (  # noqa: E501
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modules.linear import mxfp8_quantize_activation

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 (Rubin) FP32 K-plane O-B -> mHC fusion",
)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return (
        (a.float() - b.float()).square().mean().sqrt() / b.float().square().mean().sqrt()
    ).item()


def _inputs(m: int, gen: torch.Generator):
    n, k = 5120, 8192
    x = (torch.randn(m, k, generator=gen, device=DEV) * 0.25).bfloat16()
    o_lat, o_lat_sf = mxfp8_quantize_activation(x)
    wo_b = (torch.randn(n, k, generator=gen, device=DEV) * 0.2).to(torch.float8_e4m3fn).contiguous()
    wo_b_sw = mxfp8_swizzled_scales(torch.full((n, k // 32), 127, dtype=torch.uint8, device=DEV))
    alpha = torch.ones(1, dtype=torch.float32, device=DEV)
    res = (torch.randn(m, 4, n, generator=gen, device=DEV) * 0.25).bfloat16()
    post = torch.rand(m, 4, generator=gen, device=DEV, dtype=torch.float32) * 0.5
    comb = torch.randn(m, 4, 4, generator=gen, device=DEV, dtype=torch.float32) * 0.25
    pre = torch.rand(m, 4, generator=gen, device=DEV, dtype=torch.float32) * 0.5
    norm_w = (torch.randn(n, generator=gen, device=DEV) * 0.2 + 1.0).bfloat16()
    return o_lat, o_lat_sf, wo_b, wo_b_sw, alpha, res, post, comb, pre, norm_w, 1e-6


@pytest.mark.parametrize("cell", ob_mhc_kplane.CELLS, ids=[c.why[:48] for c in ob_mhc_kplane.CELLS])
@torch.inference_mode()
def test_cells(cell, certifying):  # noqa: F811
    certifying(ob_mhc_kplane)
    s, gen = cell.spec, gen_for(cell)
    args = _inputs(s["m"], gen)
    raw = s.get("residual_after_wait", False)
    with validating(ob_mhc_kplane):
        res_got, h_got = ob_mhc_kplane(*args, residual_after_wait=raw)
    res_ref, h_ref = ob_mhc_kplane.reference(*args, residual_after_wait=raw)
    assert res_got.shape == res_ref.shape and h_got.shape == h_ref.shape
    assert _rel(res_got, res_ref) < 5e-4, _rel(res_got, res_ref)
    assert _rel(h_got, h_ref) < 5e-4, _rel(h_got, h_ref)

    # Graph capture & replay with changed inputs
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        res_g, h_g = ob_mhc_kplane(*args, residual_after_wait=raw)
    args2 = _inputs(s["m"], torch.Generator(device=DEV).manual_seed(9000 + s["m"]))
    args[0].copy_(args2[0])
    args[1].copy_(args2[1])
    args[5].copy_(args2[5])
    graph.replay()
    res_ref2, h_ref2 = ob_mhc_kplane.reference(*args, residual_after_wait=raw)
    assert _rel(res_g, res_ref2) < 5e-4, _rel(res_g, res_ref2)
    assert _rel(h_g, h_ref2) < 5e-4, _rel(h_g, h_ref2)


def test_refuses_out_of_range_rows():
    gen = torch.Generator(device=DEV).manual_seed(17)
    args = _inputs(32, gen)
    with pytest.raises(AssertionError, match="outside 33..192"):
        ob_mhc_kplane.is_valid(*args)
