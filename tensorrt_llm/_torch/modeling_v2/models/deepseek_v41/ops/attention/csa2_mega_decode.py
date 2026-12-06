# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MegaAttention decode: FlashMLA's fused RoPE + sparse attention + inverse RoPE + MXFP8 cast, one launch per layer.

The engine's `csa2/mega_attention.mega_decode` (FlashMLA `fused_norm_rope_attn_rope_cast_decode` with TensorRT-LLM's
layouts, `tensorrt_llm.flash_mla_v41_cpp_tllm`; ported from r4v-merge-back-2p) on the target's packed pools:

* the query is the UNROTATED bf16 Q-B output `[n, 64, 512]` (the kernel rotates the 64-dim GPT-J tails at `pos`);
* keys are the SWA window rows (`reads[layer]` of `csa2_swa_slots`, E4M3 rows of 528 bytes) and the selected
  compressed rows (`topk_idx` logical rows mapped through the owner's page table as the fused decode maps them:
  `-1`, beyond `visible` or unmapped = none), decoded to bf16 in shared memory;
* the output is the grouped O-A's MXFP8 input, rotated back at `pos`: E4M3 `[n, 8, 4096]` (token-major) and the
  per-group CUTLASS-swizzled UE8M0 scales `[8 * pad128(n) * 128]` (the layout `csa2_sparse_decode(mxfp8_out=...)`
  writes, whose values are `[8, n, 4096]`); `csa2_o_projection(att_mxfp8=..., token_major=True)` projects it.

Numerics (class NC): not bit-exact with the fused decode (`csa2_sparse_decode`): one CTA per query row without
split-KV, its own accumulation order and probability rounding. r4v measured 2.2-3.1% per-row relative L2 from the
BF16 staged decode on GB300 release weights (RPT:430); GSM8K passed there.
SM107 (VR200), 64 heads per rank, generation rows only; the engine's bounds are 32..2048 rows per rank.

"""

from __future__ import annotations

import functools
from typing import Dict, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2.mega_attention import (
    BlockReady,
    drop_ready_rows,
    main_slots,
    mega_decode,
    mega_op,
    ready_counters,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import block_ready_split
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

HEADS, HEAD_DIM, SWA_ROW, MAIN_ROW, GROUPS = 64, 512, 528, 288, 8


def csa2_mega_decode_supported(heads: int, device) -> bool:
    """True when MegaAttention serves this layer: 64 query heads, an SM107 GPU and the FlashMLA v41 op built."""
    dev = torch.device(device)
    return heads == HEADS and _device_supported(dev.index if dev.index is not None else torch.cuda.current_device())


@functools.lru_cache(maxsize=None)
def _device_supported(index: int) -> bool:
    return torch.cuda.get_device_capability(index) == (10, 7) and mega_op() is not None


def csa2_mega_ready_counters(device) -> Optional[torch.Tensor]:
    """Load-time: zeroed per-128-row stored-row counters for block-ready MegaAttention -> O-A."""
    return ready_counters(torch.device(device))


def csa2_mega_ready_splits(
    ranges: Sequence[Tuple[int, int]], groups: int, rank: int, device
) -> Dict[int, Tuple[int, int]]:
    """Load-time: map row counts in `ranges` that take block-ready O-A to `(early_blocks, rotation)`."""
    dev = torch.device(device)
    out: Dict[int, Tuple[int, int]] = {}
    for lo, hi in ranges:
        for rows in range(lo, hi + 1):
            split = block_ready_split(rows, groups, rank, dev)
            if split is not None:
                out[rows] = split
    return out


def csa2_mega_block_ready(
    rows: int,
    groups: int,
    rank: int,
    device: torch.device,
    counters: torch.Tensor,
    split: Tuple[int, int],
) -> BlockReady:
    """Allocate the O-A scratch and build a `BlockReady` handle for one step."""
    width = groups * rank
    projected = (
        torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=device),
        torch.empty(-(-rows // 128) * 128 * width // 32, dtype=torch.uint8, device=device),
    )
    return BlockReady(counters, *split, projected)


def csa2_mega_drop_ready(ready: Optional[BlockReady]) -> None:
    """Zero block-ready counters on error between `csa2_mega_decode` and `csa2_o_projection`."""
    drop_ready_rows(ready)


class Csa2MegaMainRows(OpWrapper):
    """int32 `[n, k]` flat main-pool rows of logical selections (`-1`: none) via `_main_slots_kernel`."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="MID DEP16 ratio-1 selections with -1 and out-of-range slots",
            spec=dict(n=204, ratio=1, topk=512),
        ),
        Cell(why="HI DEP16 ratio-2 selections", spec=dict(n=528, ratio=2, topk=512)),
    )

    def __call__(
        self,
        topk_idx: torch.Tensor,
        rid: torch.Tensor,
        visible: torch.Tensor,
        main_table: torch.Tensor,
        ratio: int,
    ) -> torch.Tensor:
        rpp = 128 // ratio
        requests = rid if rid.dtype == torch.int64 and rid.is_contiguous() else rid.long().contiguous()
        vis = visible if visible.dtype == torch.int64 else visible.long()
        idx = topk_idx if topk_idx.is_contiguous() else topk_idx.contiguous()
        return main_slots(idx, (main_table, rpp, main_table.shape[1] * rpp, requests, vis.contiguous()))

    def reference(
        self,
        topk_idx: torch.Tensor,
        rid: torch.Tensor,
        visible: torch.Tensor,
        main_table: torch.Tensor,
        ratio: int,
    ) -> torch.Tensor:
        if topk_idx.shape[0] == 0:
            return torch.empty_like(topk_idx, dtype=torch.int32)
        rpp = 128 // ratio
        table_rows, table_cols = main_table.shape
        max_pos = table_cols * rpp
        logical = topk_idx.long()
        req = rid.long()[:, None]
        vis = visible.long()[:, None]
        page = logical.clamp_min(0) // rpp
        valid = (
            (logical >= 0)
            & (logical < max_pos)
            & (logical < vis)
            & (page < table_cols)
            & (req >= 0)
            & (req < table_rows)
        )
        phys = main_table[req.clamp(0, table_rows - 1), page.clamp(0, table_cols - 1)].long()
        valid = valid & (phys >= 0)
        return torch.where(valid, phys * rpp + logical % rpp, -1).to(torch.int32)

    def is_valid(
        self,
        topk_idx: torch.Tensor,
        rid: torch.Tensor,
        visible: torch.Tensor,
        main_table: torch.Tensor,
        ratio: int,
    ) -> None:
        assert ratio in (1, 2)
        assert topk_idx.dim() == 2 and topk_idx.dtype in (torch.int32, torch.int64)
        n = topk_idx.shape[0]
        assert rid.shape == (n,) and visible.shape == (n,)
        assert main_table.dim() == 2 and main_table.dtype == torch.int32


csa2_mega_main_rows = Csa2MegaMainRows()


def csa2_mega_decode_fp32(
    q: torch.Tensor,
    sink: torch.Tensor,
    pos: torch.Tensor,
    cos_sin: torch.Tensor,
    swa_pool: torch.Tensor,
    swa_rows: torch.Tensor,
    scale: float,
    main_pool: Optional[torch.Tensor] = None,
    main_rows: Optional[torch.Tensor] = None,
    chunk: int = 64,
) -> torch.Tensor:
    """Plain-torch fp32 MegaAttention math, unquantized: rotate Q's tails at `pos`, attend over the decoded window and
    main rows (keys = values, -1 = none) with the sink column, rotate the output back. fp32 `[n, 8, 4096]`."""
    from .csa2_pack_rows import csa2_unpack_rows
    from .csa2_rope import csa2_rope_tail

    n = q.shape[0]
    table = torch.stack([cos_sin[:, : cos_sin.shape[1] // 2], cos_sin[:, cos_sin.shape[1] // 2 :]], dim=-1)
    swa_flat, out = swa_pool.view(-1, SWA_ROW), torch.empty(n, HEADS, HEAD_DIM, device=q.device)
    main_flat = None if main_pool is None else main_pool.view(-1, MAIN_ROW)
    for t0 in range(0, n, chunk):
        t1 = min(n, t0 + chunk)
        qr = csa2_rope_tail.reference(q[t0:t1].float(), table, pos[t0:t1], 64)
        idx = swa_rows[t0:t1].long()
        keys = csa2_unpack_rows(swa_flat[idx.clamp(min=0)], "swa", torch.float32)
        ok = idx >= 0
        if main_rows is not None:
            m = main_rows[t0:t1].long()
            keys = torch.cat([keys, csa2_unpack_rows(main_flat[m.clamp(min=0)], "main", torch.float32)], 1)
            ok = torch.cat([ok, m >= 0], 1)
        s = torch.einsum("thd,tkd->thk", qr, keys) * scale
        s = s.masked_fill(~ok[:, None, :], float("-inf"))
        mx = torch.maximum(s.amax(-1), sink.float()[None, :])
        e = torch.exp(s - mx[..., None]).masked_fill(~ok[:, None, :], 0.0)
        den = e.sum(-1) + torch.exp(sink.float()[None, :] - mx)
        o = torch.einsum("thk,tkd->thd", e, keys) / den[..., None]
        out[t0:t1] = csa2_rope_tail.reference(o, table, pos[t0:t1], 64, True)
    return out.view(n, GROUPS, HEADS // GROUPS * HEAD_DIM)


def mxfp8_token_major(x: torch.Tensor) -> tuple:
    """fp32 `[n, G, D]` -> (E4M3 `[n, G, D]`, UE8M0 scales of each 32-element block in the per-group CUTLASS 128x4
    swizzle `[G * pad128(n) * D / 32]`): power-of-two scale `2^ceil(log2(amax / 448))`, values rounded to E4M3."""
    n, g, d = x.shape
    blocks = x.view(n, g, d // 32, 32)
    amax = blocks.abs().amax(-1).clamp(min=2.0**-126)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    vals = (blocks / torch.exp2(e)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(n, g, d)
    codes = (e + 127).to(torch.uint8)  # [n, g, d/32]
    sf_rows = -(-n // 128) * 128
    sw = torch.zeros(g, sf_rows, d // 32, dtype=torch.uint8, device=x.device)
    sw[:, :n] = codes.permute(1, 0, 2)
    return vals, swizzle_sf(sw).reshape(-1)


def swizzle_sf(sf: torch.Tensor) -> torch.Tensor:
    """`[G, R, C]` (R % 128 == 0, C % 4 == 0) row-major scale codes -> CUTLASS 128x4 swizzled order."""
    g, r, c = sf.shape
    t = sf.view(g, r // 128, 4, 32, c // 4, 4)  # (g, rb, r%128//32, r%32, cb, c%4)
    return t.permute(0, 1, 4, 3, 2, 5).contiguous().view(g, -1)


def unswizzle_sf(sw: torch.Tensor, groups: int, rows: int, cols: int) -> torch.Tensor:
    """Inverse of `swizzle_sf`: flat swizzled codes -> `[G, pad128(rows), cols]`."""
    r = -(-rows // 128) * 128
    t = sw.reshape(groups, r // 128, cols // 4, 32, 4, 4)  # (g, rb, cb, r%32, r%128//32, c%4)
    return t.permute(0, 1, 4, 3, 2, 5).contiguous().view(groups, r, cols)


def dequant_mxfp8(values: torch.Tensor, scales: torch.Tensor, token_major: bool) -> torch.Tensor:
    """fp32 `[n, G, D]` of an MXFP8 O-A input (token-major `[n, G, D]` or group-major `[G, n, D]` E4M3 values)."""
    v = values if token_major else values.permute(1, 0, 2)
    n, g, d = v.shape
    sf = unswizzle_sf(scales, g, n, d // 32)[:, :n].permute(1, 0, 2)  # [n, g, d/32]
    mult = torch.exp2(sf.float() - 127.0)
    return (v.float().view(n, g, d // 32, 32) * mult[..., None]).view(n, g, d)


class Csa2MegaDecode(OpWrapper):
    """MegaAttention decode of 64-head generation rows on the packed pools, one launch.

    `q` `[n, 64, 512]` bf16 UNROTATED, `sink` `[64]` fp32, `pos` `[n]` int32, `cos_sin` the engine's fp32 `[P, 64]`
    rope table (all cos, then all sin) of the layer's query RoPE, `swa_pool` flat `[rows, 528]` uint8 with `swa_rows`
    `[n, window]` (int32 or int64, -1 = none: `reads[layer]`), `main_pool` flat `[rows, 288]` uint8 with `main_rows`
    `[n, k]` int32 flat rows (`csa2_mega_main_rows`; None for a layer without compression). Returns
    `(values E4M3 [n, 8, 4096], scales uint8 [8 * pad128(n) * 128])`.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(why="MID DEP16 decode, 204 rows, ratio-1 selections", spec=dict(n=204, ratio=1, topk=512)),
        Cell(why="HI DEP16 decode, 528 rows, ratio-2 selections", spec=dict(n=528, ratio=2, topk=512)),
        Cell(why="window-only layer, 96 rows", spec=dict(n=96, ratio=0, topk=0)),
    )
    note = """
    Not bit-exact with the fused decode: MegaAttention decodes the keys to bf16 and accumulates in its own order
    (class NC); the test reports the error against the fused decode and the plain-torch reference.
    """

    def __call__(
        self,
        q: torch.Tensor,
        sink: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_rows: torch.Tensor,
        scale: float,
        main_pool: Optional[torch.Tensor] = None,
        main_rows: Optional[torch.Tensor] = None,
        ready=None,
    ) -> tuple:
        """`ready` (`mega_attention.BlockReady`): also count each 128-row block's stored rows (and rotate the rows),
        for the block-ready O-A (`csa2_o_projection(ready=...)`); the values written are the same."""
        swa = swa_rows if swa_rows.dtype == torch.int32 else swa_rows.int()
        return mega_decode(
            q,
            swa_pool.view(-1, SWA_ROW),
            swa if swa.is_contiguous() else swa.contiguous(),
            None if main_pool is None else main_pool.view(-1, MAIN_ROW),
            main_rows,
            pos,
            cos_sin,
            sink if sink.dtype == torch.float32 else sink.float(),
            float(scale),
            ready=ready,
        )

    def reference(
        self,
        q: torch.Tensor,
        sink: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_rows: torch.Tensor,
        scale: float,
        main_pool: Optional[torch.Tensor] = None,
        main_rows: Optional[torch.Tensor] = None,
        ready=None,
    ) -> tuple:
        """`csa2_mega_decode_fp32` quantized as the op writes it (`mxfp8_token_major`)."""
        out = csa2_mega_decode_fp32(
            q, sink, pos, cos_sin, swa_pool, swa_rows, scale, main_pool, main_rows
        )
        return mxfp8_token_major(out)

    def is_valid(
        self, q, sink, pos, cos_sin, swa_pool, swa_rows, scale, main_pool=None, main_rows=None, ready=None
    ) -> None:
        assert q.dim() == 3 and q.dtype == torch.bfloat16 and q.shape[1:] == (HEADS, HEAD_DIM) and q.is_contiguous()
        n = q.shape[0]
        assert sink.shape == (HEADS,)
        assert pos.dtype == torch.int32 and pos.shape == (n,) and pos.is_contiguous()
        assert cos_sin.dtype == torch.float32 and cos_sin.shape[1] == 64 and cos_sin.is_contiguous()
        assert swa_pool.dtype == torch.uint8 and swa_pool.numel() % SWA_ROW == 0
        assert swa_rows.dim() == 2 and swa_rows.shape[0] == n and swa_rows.dtype in (torch.int32, torch.int64)
        assert (main_pool is None) == (main_rows is None)
        if main_rows is not None:
            assert (
                main_rows.dim() == 2
                and main_rows.dtype == torch.int32
                and main_rows.shape[0] == n
                and main_rows.shape[1] % 64 == 0
            ), "main_rows must be int32 [n, k] with k a multiple of 64"
            assert main_pool.dtype == torch.uint8 and main_pool.numel() % MAIN_ROW == 0


csa2_mega_decode = Csa2MegaDecode()
