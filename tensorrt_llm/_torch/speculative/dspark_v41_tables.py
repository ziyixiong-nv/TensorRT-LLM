# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-launch DSpark page-table staging: changed slot-table entries, row slots, capacities and row tables,
optionally with the ring tables and the ring fill of the same prepare."""

import torch
import triton
import triton.language as tl

from ..modules.multi_stream_utils import private_stream
from .dspark_v41_ring import RingFill, ring_fill_program

_BLOCK = 512
# Ring entry words in the staged row: slot, flags, position, valid length, table-entry offset, table-entry count.
RING_ENTRY_WORDS = 6


@triton.jit
def _stage_program(
    row,
    block,
    staged,
    slot_tables,
    batch_to_slot,
    capacities,
    row_tables,
    ring_tables,
    count,
    slots_changed,
    capacities_changed,
    refresh,
    rows,
    width,
    BLOCK: tl.constexpr,
    RING_TABLES: tl.constexpr,
):
    """Program ``(row, block)`` of the table staging; row ``rows`` scatters the changed entries."""
    if row == rows:
        if block == 0:
            for start in range(0, count, BLOCK):
                offsets = start + tl.arange(0, BLOCK)
                mask = offsets < count
                destinations = tl.load(staged + offsets, mask=mask, other=0)
                values = tl.load(staged + count + offsets, mask=mask, other=0)
                # In range: the host stages real slots and windows no wider than the table.
                tl.store(slot_tables + destinations, values.to(tl.int32), mask=mask)
    else:
        if slots_changed != 0:
            slot = tl.load(staged + 2 * count + row)
        else:
            slot = tl.load(batch_to_slot + row)
        if block == 0:
            if slots_changed != 0:
                tl.store(batch_to_slot + row, slot)
            if capacities_changed != 0:
                tl.store(capacities + row, tl.load(staged + 2 * count + slots_changed * rows + row))
        if refresh != 0:
            columns = block * BLOCK + tl.arange(0, BLOCK)
            in_row = columns < width
            values = tl.load(slot_tables + slot * width + columns, mask=in_row, other=0)
            # Entries this launch writes into the slot's table, which the scatter program may not have
            # stored yet.
            for j in range(count):
                column = tl.load(staged + j) - slot * width
                values = tl.where(
                    columns == column, tl.load(staged + count + j).to(tl.int32), values
                )
            tl.store(row_tables + row * width + columns, values, mask=in_row)
        if RING_TABLES:
            if slots_changed != 0:
                columns = block * BLOCK + tl.arange(0, BLOCK)
                ring_row = tl.zeros([BLOCK], dtype=tl.int32) + slot.to(tl.int32)
                tl.store(ring_tables + row * width + columns, ring_row, mask=columns < width)


@triton.jit(do_not_specialize=["count", "slots_changed", "capacities_changed", "refresh"])
def _stage_page_tables_kernel(
    staged,
    slot_tables,
    batch_to_slot,
    capacities,
    row_tables,
    count,
    slots_changed,
    capacities_changed,
    refresh,
    rows,
    width,
    BLOCK: tl.constexpr,
):
    _stage_program(
        tl.program_id(0),
        tl.program_id(1),
        staged,
        slot_tables,
        batch_to_slot,
        capacities,
        row_tables,
        row_tables,
        count,
        slots_changed,
        capacities_changed,
        refresh,
        rows,
        width,
        BLOCK,
        False,
    )


@triton.jit(
    do_not_specialize=[
        "count",
        "slots_changed",
        "capacities_changed",
        "refresh",
        "blocks",
        "ring_at",
        "cap",
    ]
)
def _stage_ring_kernel(
    staged,
    slot_tables,
    batch_to_slot,
    capacities,
    row_tables,
    ring_tables,
    rings,
    pool_bases,
    ctx_len,
    valid_len,
    initialized,
    count,
    slots_changed,
    capacities_changed,
    refresh,
    rows,
    width,
    blocks,
    ring_at,
    cap,
    ring_slot_stride,
    ring_stage_stride,
    ring_row_stride,
    pool_page_stride,
    pool_row_stride,
    page_size,
    BLOCK: tl.constexpr,
    STAGES: tl.constexpr,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    HAS_CAP: tl.constexpr,
    ENTRY_WORDS: tl.constexpr,
):
    """The table staging's ``(rows + 1) * blocks`` programs, then ``STAGES * WINDOW // BLOCK_ROWS`` ring-fill
    programs per ring entry (the entries start at word ``ring_at``)."""
    program = tl.program_id(0)
    table_programs = (rows + 1) * blocks
    if program < table_programs:
        _stage_program(
            program // blocks,
            program % blocks,
            staged,
            slot_tables,
            batch_to_slot,
            capacities,
            row_tables,
            ring_tables,
            count,
            slots_changed,
            capacities_changed,
            refresh,
            rows,
            width,
            BLOCK,
            True,
        )
    else:
        ring = program - table_programs
        entry = ring // (STAGES * (WINDOW // BLOCK_ROWS))
        rest = ring % (STAGES * (WINDOW // BLOCK_ROWS))
        ring_fill_program(
            staged + ring_at + ENTRY_WORDS * entry,
            rest // (WINDOW // BLOCK_ROWS),
            rest % (WINDOW // BLOCK_ROWS),
            rings,
            pool_bases,
            slot_tables,
            ctx_len,
            valid_len,
            initialized,
            cap,
            ring_slot_stride,
            ring_stage_stride,
            ring_row_stride,
            pool_page_stride,
            pool_row_stride,
            width,
            width,
            page_size,
            staged,
            count,
            WINDOW,
            HEAD_DIM,
            BLOCK_ROWS,
            BLOCK_DIM,
            HAS_CAP,
            True,
        )


class PageTableStage:
    """The page-table uploads of one DSpark prepare as one launch over a staged int64 row:
    ``[destinations | values | slots (if changed) | capacities (if changed)]``. Created with a ring fill, the
    same launch also writes the ring tables when the slots change and runs the ring fill of the ring entries
    the row carries after that part (``launch``)."""

    def __init__(self, slot_tables, batch_to_slot, capacities, row_tables, ring=None):
        self._tensors = (slot_tables, batch_to_slot, capacities, row_tables)
        self._rows, self._width = row_tables.shape
        self._staged = None
        # upload_early: the event after the last launch that read the staged row, and the row the upload stream has
        # been ordered after the allocating stream for.
        self._early = False
        self._staged_read = None
        self._upload_target = None
        self._ring = None
        if ring is not None:
            ring_fill, rings, ring_tables, ctx_len, valid_len, initialized = ring
            bases, page_size, head_dim, page_stride, row_stride = ring_fill.pool_layout
            self._ring = (
                ring_tables,
                rings,
                bases,
                ctx_len,
                valid_len,
                initialized.view(torch.uint8),
            )
            self._ring_strides = (
                rings.stride(0),
                rings.stride(1),
                rings.stride(2),
                page_stride,
                row_stride,
                page_size,
            )
            self._ring_constants = dict(
                STAGES=bases.numel(),
                WINDOW=rings.shape[2],
                HEAD_DIM=head_dim,
                BLOCK_ROWS=RingFill.BLOCK_ROWS,
                BLOCK_DIM=triton.next_power_of_2(head_dim),
                ENTRY_WORDS=RING_ENTRY_WORDS,
            )
            self._ring_programs = bases.numel() * (rings.shape[2] // RingFill.BLOCK_ROWS)

    @property
    def fuses_ring(self):
        """Whether ``launch`` also applies the ring tables and ring entries."""
        return self._ring is not None

    @classmethod
    def create(cls, slot_tables, batch_to_slot, capacities, row_tables, ring=None):
        """A stage over these tables, or None when they are not contiguous CUDA tables of the expected
        dtypes and shapes. ``ring`` = (ring fill, rings, ring tables, ctx_len, valid_len, initialized)."""
        rows, width = row_tables.shape
        if not (
            all(
                t.is_cuda and t.is_contiguous()
                for t in (slot_tables, batch_to_slot, capacities, row_tables)
            )
            and slot_tables.dtype == row_tables.dtype == torch.int32
            and batch_to_slot.dtype == capacities.dtype == torch.int64
            and slot_tables.shape[1] == width
            and batch_to_slot.shape == capacities.shape == (rows,)
        ):
            return None
        if ring is not None:
            _, rings, ring_tables, ctx_len, valid_len, initialized = ring
            if not (
                all(
                    t.is_cuda and t.is_contiguous()
                    for t in (rings, ring_tables, ctx_len, valid_len, initialized)
                )
                and ring_tables.dtype == torch.int32
                and ring_tables.shape == row_tables.shape
                and ctx_len.dtype == valid_len.dtype == torch.int64
                and initialized.dtype == torch.bool
                and ctx_len.shape == valid_len.shape == initialized.shape == (rings.shape[0],)
            ):
                return None
        stage = cls(slot_tables, batch_to_slot, capacities, row_tables, ring)
        empty = torch.empty(0, dtype=torch.int64)
        if ring is None:
            stage(empty, 0, False, False, False)
        else:
            stage.launch(empty, 0, False, False, False, 0, 0, 0)
        return stage

    def upload_early(self) -> None:
        """Upload each staged row on a stream of its own as soon as it is staged, ordered only after the last
        launch that read the device row."""
        self._early = True

    def _upload(self, host):
        size = host.numel()
        if self._staged is None or self._staged.numel() < size:
            self._staged = torch.empty(
                max(size, 1), dtype=torch.int64, device=self._tensors[0].device
            )
        if not size:
            return
        if not self._early:
            self._staged[:size].copy_(host, non_blocking=True)
            return
        upload = private_stream(self._staged.device.index, "dspark_stage_upload")
        if self._staged is not self._upload_target:
            # A row the allocator handed out on this stream: its block's earlier users here run first.
            upload.wait_stream(torch.cuda.current_stream())
            self._upload_target = self._staged
        if self._staged_read is not None:
            upload.wait_event(self._staged_read)
        with torch.cuda.stream(upload):
            self._staged[:size].copy_(host, non_blocking=True)
            uploaded = torch.cuda.Event()
            uploaded.record(upload)
        torch.cuda.current_stream().wait_event(uploaded)
        self._staged.record_stream(upload)

    def _launched(self) -> None:
        """With upload_early, mark the staged row read by the launch just issued on the current stream."""
        if self._early:
            if self._staged_read is None:
                self._staged_read = torch.cuda.Event()
            self._staged_read.record()
            self._staged.record_stream(torch.cuda.current_stream())

    def __call__(self, host, count, slots_changed, capacities_changed, refresh):
        """Upload ``host`` (pinned, the staged row) and apply it; ``count`` changed slot-table entries."""
        self._upload(host)
        blocks = triton.cdiv(self._width, _BLOCK) if refresh else 1
        _stage_page_tables_kernel[(self._rows + 1, blocks)](
            self._staged,
            *self._tensors,
            count,
            int(slots_changed),
            int(capacities_changed),
            int(refresh),
            self._rows,
            self._width,
            BLOCK=_BLOCK,
        )
        self._launched()

    def launch(
        self, host, count, slots_changed, capacities_changed, refresh, ring_at, entries, cap
    ):
        """Upload ``host`` and apply its table part (``count`` changed entries) and its ``entries`` ring
        entries at word ``ring_at`` (window ends capped at ``cap`` unless None) in one launch."""
        self._upload(host)
        blocks = triton.cdiv(self._width, _BLOCK) if refresh or slots_changed else 1
        programs = (self._rows + 1) * blocks + entries * self._ring_programs
        _stage_ring_kernel[(programs,)](
            self._staged,
            *self._tensors,
            *self._ring,
            count,
            int(slots_changed),
            int(capacities_changed),
            int(refresh),
            self._rows,
            self._width,
            blocks,
            ring_at,
            0 if cap is None else cap,
            *self._ring_strides,
            BLOCK=_BLOCK,
            HAS_CAP=cap is not None,
            **self._ring_constants,
        )
        self._launched()
