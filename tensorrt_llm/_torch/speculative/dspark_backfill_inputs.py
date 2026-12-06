# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs for backfill of accepted draft frames, including the bonus frame."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _main_kv_backfill_inputs_kernel(
    first_pos_ptr,
    count_ptr,
    pos_ptr,
    valid_ptr,
    FIRST_POS_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
):
    row = tl.program_id(0)
    first = tl.load(first_pos_ptr + row * FIRST_POS_STRIDE).to(tl.int64)
    count = tl.load(count_ptr + row).to(tl.int64)
    j = tl.arange(0, WIDTH_PAD)
    live = j < WIDTH
    tl.store(pos_ptr + row * WIDTH + j, first + j, mask=live)
    tl.store(valid_ptr + row * WIDTH + j, (j < count).to(tl.int8), mask=live)


def main_kv_backfill_inputs(
    first_pos: torch.Tensor, counts: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [G, width] frames and masks from each request's first accepted frame."""
    gens = first_pos.shape[0]
    positions = first_pos.new_empty((gens, width), dtype=torch.int64)
    valid = torch.empty((gens, width), dtype=torch.bool, device=first_pos.device)
    if gens:
        _main_kv_backfill_inputs_kernel[(gens,)](
            first_pos,
            counts,
            positions,
            valid.view(torch.int8),
            FIRST_POS_STRIDE=first_pos.stride(0),
            WIDTH=width,
            WIDTH_PAD=triton.next_power_of_2(width),
            num_warps=1,
        )
    return positions, valid


_BLOCK = 1024


@triton.jit
def _ring_main_kv_backfill_inputs_kernel(
    start_ptr,
    count_ptr,
    rows_ptr,
    main_x_ptr,
    pos_ptr,
    valid_ptr,
    bonus_ptr,
    hidden,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    g = tl.program_id(0)
    part = tl.program_id(1)
    if part == 0:
        start = tl.load(start_ptr + g).to(tl.int64)
        count = tl.load(count_ptr + g).to(tl.int64)
        j = tl.arange(0, WIDTH_PAD)
        live = j < WIDTH
        tl.store(pos_ptr + g * WIDTH + j, start - count + 1 + j, mask=live)
        tl.store(valid_ptr + g * WIDTH + j, (j < count).to(tl.int8), mask=live)
    row = tl.load(rows_ptr + g).to(tl.int64)
    offs = part * BLOCK + tl.arange(0, BLOCK)
    inside = offs < hidden
    tl.store(
        bonus_ptr + g * hidden + offs,
        tl.load(main_x_ptr + row * hidden + offs, mask=inside),
        mask=inside,
    )


def ring_main_kv_backfill_inputs(
    start_pos: torch.Tensor,
    counts: torch.Tensor,
    main_rows: torch.Tensor,
    main_x: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Window positions and validity ``[G, width]`` of the verified rows (the ``counts`` accepted
    ones end at ``start_pos``), and bonus rows ``main_x[main_rows]``."""
    gens = start_pos.shape[0]
    hidden = main_x.shape[-1]
    device = main_x.device
    positions = torch.empty((gens, width), dtype=torch.int64, device=device)
    valid = torch.empty((gens, width), dtype=torch.bool, device=device)
    bonus = torch.empty((gens, hidden), dtype=main_x.dtype, device=device)
    if gens:
        _ring_main_kv_backfill_inputs_kernel[(gens, triton.cdiv(hidden, _BLOCK))](
            start_pos,
            counts,
            main_rows,
            main_x,
            positions,
            valid.view(torch.int8),
            bonus,
            hidden,
            WIDTH=width,
            WIDTH_PAD=triton.next_power_of_2(width),
            BLOCK=_BLOCK,
        )
    return positions, valid, bonus


@triton.jit
def _main_kv_backfill_positions_kernel(
    start_ptr,
    count_ptr,
    pos_ptr,
    valid_ptr,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(start_ptr + row).to(tl.int64)
    count = tl.load(count_ptr + row).to(tl.int64)
    j = tl.arange(0, WIDTH_PAD)
    live = j < WIDTH
    tl.store(pos_ptr + row * WIDTH + j, start - count + 1 + j, mask=live)
    tl.store(valid_ptr + row * WIDTH + j, (j < count).to(tl.int8), mask=live)


def main_kv_backfill_positions(
    start_pos: torch.Tensor, counts: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and validity [G, width]; each request's accepted frames end at start_pos."""
    gens = start_pos.shape[0]
    positions = start_pos.new_empty((gens, width), dtype=torch.int64)
    valid = torch.empty((gens, width), dtype=torch.bool, device=start_pos.device)
    if gens:
        _main_kv_backfill_positions_kernel[(gens,)](
            start_pos,
            counts,
            positions,
            valid.view(torch.int8),
            WIDTH=width,
            WIDTH_PAD=triton.next_power_of_2(width),
            num_warps=1,
        )
    return positions, valid


@triton.jit
def _verify_frames_kernel(
    slots_ptr,
    ctx_len_ptr,
    initialized_ptr,
    positions_ptr,
    frames_ptr,
    valid_ptr,
    gen_start,
    scratch,
    cap,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    CAPPED: tl.constexpr,
):
    g = tl.program_id(0)
    slot = tl.load(slots_ptr + g).to(tl.int64)
    old = tl.load(positions_ptr + gen_start + g * WIDTH).to(tl.int64)
    # The acceptance resets the scratch slot before reading it.
    if slot != scratch:
        if tl.load(initialized_ptr + slot) != 0:
            old = tl.load(ctx_len_ptr + slot).to(tl.int64)
    j = tl.arange(0, WIDTH_PAD)
    live = j < WIDTH
    frames = old + 1 + j
    if CAPPED:
        frames = tl.minimum(frames, cap)
    tl.store(frames_ptr + g * WIDTH + j, frames, mask=live)
    tl.store(valid_ptr + g * WIDTH + j, live.to(tl.int8), mask=live)


def verify_frames(
    slots: torch.Tensor,
    ctx_len: torch.Tensor,
    initialized: torch.Tensor,
    positions: torch.Tensor,
    gen_start: int,
    width: int,
    scratch: int,
    position_cap: Optional[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE frames ``[G, width]`` of every verified row, as the acceptance numbers the accepted ones
    (read before it advances the slots), and an all-true mask."""
    gens = slots.shape[0]
    frames = torch.empty((gens, width), dtype=torch.int64, device=slots.device)
    valid = torch.empty((gens, width), dtype=torch.bool, device=slots.device)
    if gens:
        _verify_frames_kernel[(gens,)](
            slots,
            ctx_len,
            initialized,
            positions,
            frames,
            valid.view(torch.int8),
            gen_start,
            scratch,
            0 if position_cap is None else position_cap,
            WIDTH=width,
            WIDTH_PAD=triton.next_power_of_2(width),
            CAPPED=position_cap is not None,
        )
    return frames, valid
