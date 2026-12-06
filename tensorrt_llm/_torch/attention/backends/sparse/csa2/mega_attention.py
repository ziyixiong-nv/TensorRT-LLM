# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 decode attention on FlashMLA's fused MegaAttention op.

One launch per layer applies the query RoPE to Q as Q-B writes it, attends over the packed SWA (FP8) and main
(FP4) cache rows decoded to BF16, rotates the output back and writes it as the grouped MXFP8 O-A input
(token-major). The op is FlashMLA's ``fused_norm_rope_attn_rope_cast_decode`` with TensorRT-LLM's layouts
(``tensorrt_llm.flash_mla_v41_cpp_tllm``, built for the SM100 family).
"""

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

# Decode rows per rank up to which MegaAttention runs; through this size it beats SM107's fused decode kernel.
MEGA_MAX_ROWS = 2048


@functools.cache
def mega_op():
    """FlashMLA's ``fused_norm_rope_attn_rope_cast_decode``, or None in a build without it."""
    try:
        from tensorrt_llm import flash_mla_v41_cpp_tllm
    except ImportError:
        return None
    return flash_mla_v41_cpp_tllm.fused_norm_rope_attn_rope_cast_decode


# Fewest decode rows per rank MegaAttention takes. It runs one CTA per row without split-KV, so smaller steps leave
# most SMs idle and the fused decode kernel, which splits rows over CTAs, is faster.
MEGA_MIN_ROWS = 32


def mega_serves(rows: int) -> bool:
    """Whether a decode forward of ``rows`` rows per rank above the small-M bound runs MegaAttention."""
    return MEGA_MIN_ROWS <= rows <= MEGA_MAX_ROWS and mega_op() is not None


@triton.jit
def _main_slots_kernel(
    LOGICAL,
    REQUESTS,
    VISIBLE,
    TABLE,
    OUT,
    logical_stride,
    table_rows,
    table_cols,
    table_stride,
    page_size,
    max_positions,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(REQUESTS + row).to(tl.int64)
    visible = tl.load(VISIBLE + row).to(tl.int64)
    column = tl.arange(0, BLOCK)
    inside = column < K
    logical = tl.load(LOGICAL + row * logical_stride + column, mask=inside, other=-1).to(tl.int64)
    page = tl.maximum(logical, 0) // page_size
    valid = inside & (logical >= 0) & (logical < max_positions) & (logical < visible)
    valid &= (page < table_cols) & (request >= 0) & (request < table_rows)
    physical = tl.load(TABLE + request * table_stride + page, mask=valid, other=-1).to(tl.int64)
    valid &= physical >= 0
    slot = tl.where(valid, physical * page_size + logical % page_size, -1)
    tl.store(OUT + row * K + column, slot.to(tl.int32), mask=inside)


def main_slots(logical: torch.Tensor, mapping: tuple) -> torch.Tensor:
    """int32 physical main rows of logical selections, as the staging kernels resolve them (-1: none)."""
    table, page_size, max_positions, requests, visible = mapping
    rows, width = logical.shape
    out = torch.empty((rows, width), dtype=torch.int32, device=logical.device)
    if rows:
        _main_slots_kernel[(rows,)](
            logical,
            requests,
            visible,
            table,
            out,
            logical.stride(0),
            table.shape[0],
            table.shape[1],
            table.stride(0),
            page_size,
            max_positions,
            width,
            triton.next_power_of_2(width),
            num_warps=4,
        )
    return out


class BlockReady(NamedTuple):
    """A MegaAttention decode with the block-ready O-A over its output
    (``projection.grouped_output_mxfp8(ready=...)``)."""

    # ``ready_counters``: stored rows per 128-row block
    counters: torch.Tensor
    # 128-row blocks the O-A's first launch takes
    early_blocks: int
    # MegaAttention's job j writes row (j + rotation) % rows
    rotation: int
    # The O-A's output (values and scales, or BF16 twice), allocated before MegaAttention runs
    projected: tuple[torch.Tensor, torch.Tensor]


_READY_COUNTERS = {}


def ready_counters(device: torch.device) -> torch.Tensor | None:
    """Zeroed int32 stored-row counters per 128 rows for ``mega_decode`` and the grouped O-A that
    reads its output (which zeroes them again); None before their eager allocation."""
    counters = _READY_COUNTERS.get(device.index)
    if counters is None and not torch.cuda.is_current_stream_capturing():
        counters = _READY_COUNTERS[device.index] = torch.zeros(
            triton.cdiv(MEGA_MAX_ROWS, 128), dtype=torch.int32, device=device
        )
        logger.info(
            f"MegaAttention: block-ready O-A in two launches on device {device.index} "
            f"({counters.numel()} counters of stored rows per 128-row block)"
        )
    return counters


def drop_ready_rows(ready: BlockReady | None) -> None:
    """On an error between ``mega_decode`` and the O-A reading its output: zero the rows it counted."""
    if ready is not None and not torch.cuda.is_current_stream_capturing():
        ready.counters.zero_()


def mega_decode(
    q,
    swa_pool,
    swa_slots,
    main_pool,
    main_rows,
    positions,
    cos_sin,
    sinks,
    scale,
    ready: BlockReady | None = None,
):
    """E4M3 ``[T, groups, 8 * 512]`` attention output and each group's CUTLASS-swizzled UE8M0 scales,
    as the grouped MXFP8 O-A reads them. With ``ready``, MegaAttention also counts each 128-row
    block's stored rows, which lets that O-A start before this launch ends, and rotates its rows."""
    tokens = q.shape[0]
    heads = q.numel() // (tokens * 512)
    extra = {}
    if ready is not None:
        extra["block_counters"] = ready.counters
        if ready.rotation:
            extra["row_rotation"] = ready.rotation
    values, scales, _ = mega_op()(
        q.view(tokens, heads, 512),
        swa_pool.view(-1, 1, 1, swa_pool.shape[1]),
        swa_slots,
        scale,
        512,
        sinks,
        None,
        None if main_pool is None else main_pool.view(-1, 1, 1, main_pool.shape[1]),
        main_rows,
        None,
        False,
        0.0,
        positions,
        False,
        64,
        cos_sin,
        heads // 8,
        32,
        True,
        True,
        True,
        True,
        **extra,
    )
    return values, scales
