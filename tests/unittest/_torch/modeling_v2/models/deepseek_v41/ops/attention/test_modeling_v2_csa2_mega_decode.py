# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the csa2_mega_decode and csa2_mega_main_rows entries (SM107 FlashMLA MegaAttention)."""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mega_decode import (
    HEAD_DIM,
    HEADS,
    csa2_mega_block_ready,
    csa2_mega_decode,
    csa2_mega_decode_supported,
    csa2_mega_main_rows,
    csa2_mega_ready_counters,
    csa2_mega_ready_splits,
    dequant_mxfp8,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (
    mxfp8_row_scales,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_o_projection import (
    csa2_o_a_mxfp8_scales,
    csa2_o_projection,
    requantize_block128,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (
    csa2_pack_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
    csa2_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rows_io import (
    csa2_row_addr,
    csa2_scatter_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_stock_rope_table,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or not csa2_mega_decode_supported(HEADS, "cuda"),
    reason="FlashMLA MegaAttention requires SM107 with flash_mla_v41_cpp_tllm",
)
WIN = 128


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    return (
        (a.float() - b.float()).square().mean().sqrt()
        / b.float().square().mean().sqrt().clamp_min(1e-9)
    ).item()


@pytest.mark.parametrize(
    "cell", csa2_mega_main_rows.CELLS, ids=[c.why[:48] for c in csa2_mega_main_rows.CELLS]
)
def test_main_rows_cells(cell, certifying):  # noqa: F811
    certifying(csa2_mega_main_rows)
    s, gen = cell.spec, gen_for(cell)
    n, ratio, topk = s["n"], s["ratio"], s["topk"]
    nreq, pages = 16, 12
    rpp = 128 // ratio
    table = torch.randint(-1, nreq * pages, (nreq, pages), generator=gen, device=DEV, dtype=torch.int32)
    rid = torch.randint(0, nreq, (n,), generator=gen, device=DEV, dtype=torch.int64)
    visible = torch.randint(64, pages * rpp + 64, (n,), generator=gen, device=DEV, dtype=torch.int64)
    # Include -1 sentinels and values past visible/max_pos to exercise every masking branch.
    topk_idx = torch.randint(-8, pages * rpp + 32, (n, topk), generator=gen, device=DEV, dtype=torch.int32)
    got = csa2_mega_main_rows(topk_idx, rid, visible, table, ratio)
    ref = csa2_mega_main_rows.reference(topk_idx, rid, visible, table, ratio)
    assert got.dtype == torch.int32 and torch.equal(got, ref)


def _build_decode(n: int, ratio: int, topk: int, gen: torch.Generator):
    nreq = min(n, 32)
    hist = 640
    nblk = hist // 128 + 2
    swa_pool = torch.zeros(nreq * nblk + 2, 128, 528, dtype=torch.uint8, device=DEV)
    swa_table = (
        torch.arange(nreq * nblk, dtype=torch.int32, device=DEV).view(nreq, nblk).flip(1) + 1
    )
    for r in range(nreq):
        pp = torch.arange(hist, device=DEV)
        addr = csa2_row_addr(swa_table, torch.full_like(pp, r), pp, 128)
        raw = torch.randn(hist, HEAD_DIM, generator=gen, device=DEV)
        csa2_scatter_rows(
            swa_pool, addr, csa2_pack_rows(raw, "swa"), torch.ones_like(addr, dtype=torch.bool)
        )
    rid = torch.arange(n, device=DEV) % nreq
    pos = torch.randint(160, hist, (n,), generator=gen, device=DEV, dtype=torch.int32)
    qpos = pos.long()[:, None] - (WIN - 1) + torch.arange(WIN, device=DEV)
    swa_rows = csa2_row_addr(swa_table, rid[:, None].expand_as(qpos), qpos, 128).int().contiguous()
    main_pool = main_rows = None
    if ratio:
        rpp = 128 // ratio
        ncomp = hist // ratio + 1
        mblk = ncomp // rpp + 2
        main_pool = torch.zeros(nreq * mblk + 2, rpp, 288, dtype=torch.uint8, device=DEV)
        main_table = (
            torch.arange(nreq * mblk, dtype=torch.int32, device=DEV).view(nreq, mblk).flip(1) + 1
        )
        for r in range(nreq):
            rows = torch.arange(ncomp, device=DEV)
            addr = csa2_row_addr(main_table, torch.full_like(rows, r), rows, rpp)
            raw = torch.randn(ncomp, HEAD_DIM, generator=gen, device=DEV)
            csa2_scatter_rows(
                main_pool, addr, csa2_pack_rows(raw, "main"), torch.ones_like(addr, dtype=torch.bool)
            )
        visible = ((pos.long() + 1) // ratio).contiguous()
        logical = torch.full((n, topk), -1, dtype=torch.int32, device=DEV)
        for t in range(n):
            v = int(visible[t].item())
            k = min(topk, v)
            if k:
                logical[t, :k] = torch.arange(k, dtype=torch.int32, device=DEV)
        main_rows = csa2_mega_main_rows(logical, rid, visible, main_table, ratio)
    q = torch.randn(n, HEADS, HEAD_DIM, generator=gen, device=DEV).bfloat16()
    sink = torch.randn(HEADS, generator=gen, device=DEV)
    cos_sin = csa2_stock_rope_table(csa2_rope_table(64, 4096, 0, 10000.0, 1.0, 32, 1, DEV))
    return q, sink, pos, cos_sin, swa_pool, swa_rows, HEAD_DIM**-0.5, main_pool, main_rows


@pytest.mark.parametrize(
    "cell", csa2_mega_decode.CELLS, ids=[c.why[:48] for c in csa2_mega_decode.CELLS]
)
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_mega_decode)
    s, gen = cell.spec, gen_for(cell)
    args = _build_decode(s["n"], s["ratio"], s["topk"], gen)
    got_v, got_s = csa2_mega_decode(*args)
    ref_v, ref_s = csa2_mega_decode.reference(*args)
    assert got_v.shape == ref_v.shape == (s["n"], 8, 4096) and got_v.dtype == torch.float8_e4m3fn
    assert got_s.shape == ref_s.shape and got_s.dtype == torch.uint8
    err = _rel_rms(
        dequant_mxfp8(got_v, got_s, token_major=True),
        dequant_mxfp8(ref_v, ref_s, token_major=True),
    )
    assert err < 5e-2, f"rel RMS {err:.4f} on {cell.why}"

    # When block-ready O-A applies on this GPU (e.g. 528 rows on SM107), verify producer+consumer parity.
    splits = csa2_mega_ready_splits([(s["n"], s["n"])], 8, 1024, DEV)
    if s["n"] in splits:
        counters = csa2_mega_ready_counters(DEV)
        assert counters is not None
        ready = csa2_mega_block_ready(s["n"], 8, 1024, torch.device(DEV), counters, splits[s["n"]])
        dense = (torch.randn(8 * 1024, 4096, generator=gen, device=DEV) * 0.05).bfloat16()
        wq, wsc = requantize_block128(dense)
        wo_a, wo_a_scale = wq.view(8, 1024, 4096), wsc.view(8, 1024 // 128, 4096 // 128)
        wo_a_mx = csa2_o_a_mxfp8_scales(wo_a_scale)
        wo_b = (torch.randn(5120, 8 * 1024, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
        blocks = torch.randint(121, 127, (5120 // 32, 8 * 1024 // 32), generator=gen, device=DEV, dtype=torch.uint8)
        wo_b_sw = mxfp8_swizzled_scales(mxfp8_row_scales(blocks, (5120, 8 * 1024)))
        alpha = torch.ones(1, device=DEV)
        seq_out = csa2_o_projection(
            None, args[2], args[3], wo_a, wo_a_scale, wo_a_mx, wo_b, wo_b_sw, alpha,
            att_mxfp8=(got_v, got_s), token_major=True,
        )
        ready_mx = csa2_mega_decode(*args, ready=ready)
        ready_out = csa2_o_projection(
            None, args[2], args[3], wo_a, wo_a_scale, wo_a_mx, wo_b, wo_b_sw, alpha,
            att_mxfp8=ready_mx, token_major=True, ready=ready,
        )
        assert torch.equal(ready_out, seq_out) and not counters.any()


def test_mega_decode_refuses_bad_inputs():
    """Unaligned main_rows width or mismatched main_pool/main_rows must be rejected by is_valid."""
    gen = gen_for(csa2_mega_decode.CELLS[0])
    args = _build_decode(64, 1, 64, gen)
    csa2_mega_decode.is_valid(*args)
    q, sink, pos, cos_sin, swa_pool, swa_rows, scale, main_pool, main_rows = args
    with pytest.raises(AssertionError, match="multiple of 64"):
        csa2_mega_decode.is_valid(q, sink, pos, cos_sin, swa_pool, swa_rows, scale, main_pool, main_rows[:, :32])
    with pytest.raises(AssertionError):
        csa2_mega_decode.is_valid(q, sink, pos, cos_sin, swa_pool, swa_rows, scale, main_pool, None)
