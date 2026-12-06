# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-launch DSpark ring fill: new slots' window state and their draft windows from the pages."""

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.host_staging import current_stream
from tensorrt_llm._utils import prefer_pinned

_BLOCK_ROWS = 16
# Pinned entry buffers the launch reads in place; each is rewritten after its last launch ran.
_ENTRY_RING = 3


@triton.jit
def ring_fill_program(
    entry,
    stage,
    block,
    rings,
    pool_bases,
    tables,
    ctx_len,
    valid_len,
    initialized,
    cap,
    ring_slot_stride,
    ring_stage_stride,
    ring_row_stride,
    pool_page_stride,
    pool_row_stride,
    table_stride,
    table_width,
    page_size,
    staged,
    count,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    HAS_CAP: tl.constexpr,
    OVERLAY: tl.constexpr,
):
    """One (entry, stage, row block) of the ring fill; ``entry`` points at the entry's words
    ``[slot, flags, position, valid length]``, followed with OVERLAY by the ``[offset, length)`` of
    the slot's table entries that the same launch writes (destinations at ``staged + offset``, values
    ``count`` words later), which replace the loaded pages."""
    slot = tl.load(entry)
    flags = tl.load(entry + 1)
    if (flags & 1) != 0:
        end = tl.load(entry + 2)
        valid = tl.load(entry + 3)
        if (stage == 0) & (block == 0):
            tl.store(ctx_len + slot, end)
            tl.store(valid_len + slot, valid)
            tl.store(initialized + slot, ((flags >> 2) & 1).to(tl.uint8))
    else:
        end = tl.load(ctx_len + slot)
        valid = tl.load(valid_len + slot)
    if (flags & 2) != 0:
        if HAS_CAP:
            end = tl.minimum(end, cap)
        rows = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        # Ring row r holds the latest position before ``end`` that is r mod WINDOW.
        back = end - 1 - rows
        positions = end - 1 - (back % WINDOW + WINDOW) % WINDOW
        keep = (positions >= end - valid) & (positions >= 0)
        clamped = tl.maximum(positions, 0)
        columns = tl.minimum(clamped // page_size, table_width - 1)
        pages = tl.load(tables + slot * table_stride + columns, mask=keep, other=0)
        if OVERLAY:
            first = tl.load(entry + 4)
            destinations = slot * table_width + columns
            for j in range(tl.load(entry + 5)):
                pages = tl.where(
                    destinations == tl.load(staged + first + j),
                    tl.load(staged + count + first + j).to(tl.int32),
                    pages,
                )
        pages = pages.to(tl.int64)
        keep = keep & (pages >= 0)
        base = tl.load(pool_bases + stage).to(tl.pointer_type(tl.bfloat16))
        dims = tl.arange(0, BLOCK_DIM)
        in_dim = dims < HEAD_DIM
        source = (
            base
            + pages[:, None] * pool_page_stride
            + (clamped % page_size)[:, None] * pool_row_stride
            + dims[None, :]
        )
        values = tl.load(source, mask=keep[:, None] & in_dim[None, :], other=0.0)
        target = (
            rings
            + slot * ring_slot_stride
            + stage * ring_stage_stride
            + rows[:, None] * ring_row_stride
            + dims[None, :]
        )
        tl.store(target, values, mask=in_dim[None, :])


@triton.jit
def _ring_fill_kernel(
    entries,
    rings,
    pool_bases,
    tables,
    ctx_len,
    valid_len,
    initialized,
    cap,
    ring_slot_stride,
    ring_stage_stride,
    ring_row_stride,
    pool_page_stride,
    pool_row_stride,
    table_stride,
    table_width,
    page_size,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    HAS_CAP: tl.constexpr,
):
    ring_fill_program(
        entries + 4 * tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
        rings,
        pool_bases,
        tables,
        ctx_len,
        valid_len,
        initialized,
        cap,
        ring_slot_stride,
        ring_stage_stride,
        ring_row_stride,
        pool_page_stride,
        pool_row_stride,
        table_stride,
        table_width,
        page_size,
        entries,
        0,
        WINDOW,
        HEAD_DIM,
        BLOCK_ROWS,
        BLOCK_DIM,
        HAS_CAP,
        False,
    )


def ring_entries(slots, fills):
    """The fill's ``(slot, flags, position, valid length)`` entries: flag 1 writes a slot's window
    state (flag 4 sets position_initialized), flag 2 copies its window from the pages."""
    ring = set(slots)
    entries = [
        (slot, 1 | 2 * (slot in ring) | 4 * bool(init), position, length)
        for slot, (position, length, init) in fills.items()
    ]
    entries += [(slot, 2, 0, 0) for slot in slots if slot not in fills]
    return entries


class RingFill:
    """``mirror_windows_from_pages`` for a decode worker's rings, with the new slots' window state
    (position, valid length, initialized) written by the same launch."""

    BLOCK_ROWS = _BLOCK_ROWS

    def __init__(self, views):
        first = views[0]
        self._bases = torch.tensor(
            [view.data_ptr() for view in views], dtype=torch.int64, device=first.device
        )
        self._page_size, self._head_dim = first.shape[1], first.shape[2]
        self._page_stride, self._row_stride = first.stride(0), first.stride(1)
        self._entries: list[torch.Tensor | None] = [None] * _ENTRY_RING
        self._entry_events: list[torch.cuda.Event | None] = [None] * _ENTRY_RING
        self._next_entries = 0

    @property
    def pool_layout(self):
        """(stage page-view base pointers on the device, page size, head dim, page stride, row stride)."""
        return self._bases, self._page_size, self._head_dim, self._page_stride, self._row_stride

    @classmethod
    def create(cls, rings, pools):
        """A ring fill over each stage's ``pool[:, 0, 0]`` page view, or None when the stages'
        views differ in layout or are not bf16 rows like ``rings``."""
        views = [pool[:, 0, 0] for pool in pools]
        layout = (views[0].shape[1:], views[0].stride())
        if (
            rings.dtype != torch.bfloat16
            or rings.stride(-1) != 1
            or rings.shape[2] % _BLOCK_ROWS
            or views[0].stride(-1) != 1
            or views[0].shape[-1] != rings.shape[-1]
            or len(views) != rings.shape[1]
            or any(
                view.dtype != rings.dtype or (view.shape[1:], view.stride()) != layout
                for view in views
            )
        ):
            return None
        return cls(views)

    def __call__(self, rings, slots, fills, tables, ctx_len, valid_len, initialized, cap):
        """Write ``fills`` (slot -> (position, valid length)) and copy the windows of ``slots``
        ending at their positions (capped at ``cap``) from their pages into their rings."""
        entries = ring_entries(slots, fills)
        k = None
        if prefer_pinned():
            k = self._next_entries
            self._next_entries = (k + 1) % _ENTRY_RING
            event = self._entry_events[k]
            if event is not None:
                event.synchronize()
            device_entries = self._entries[k]
            if device_entries is None or device_entries.shape[0] < len(entries):
                # A normal tensor: the fill writes it both inside and outside inference mode.
                with torch.inference_mode(False):
                    device_entries = torch.empty(
                        (max(8, 2 * len(entries)), 4), dtype=torch.long, pin_memory=prefer_pinned()
                    )
                self._entries[k] = device_entries
            device_entries.numpy()[: len(entries)] = entries
        else:
            device_entries = torch.tensor(entries, dtype=torch.long).to(rings.device)
        window = rings.shape[2]
        _ring_fill_kernel[(len(entries), len(self._bases), window // _BLOCK_ROWS)](
            device_entries,
            rings,
            self._bases,
            tables,
            ctx_len,
            valid_len,
            initialized.view(torch.uint8),
            0 if cap is None else cap,
            rings.stride(0),
            rings.stride(1),
            rings.stride(2),
            self._page_stride,
            self._row_stride,
            tables.stride(0),
            tables.shape[1],
            self._page_size,
            WINDOW=window,
            HEAD_DIM=self._head_dim,
            BLOCK_ROWS=_BLOCK_ROWS,
            BLOCK_DIM=triton.next_power_of_2(self._head_dim),
            HAS_CAP=cap is not None,
        )
        if k is not None:
            event = self._entry_events[k]
            if event is None:
                event = self._entry_events[k] = torch.cuda.Event()
            event.record(current_stream(rings.device.index))
