# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Engram context-batch exchange through peer memory, straight into the WKV GEMM's operands.

Under attention DP each rank of an Engram exchange group holds contiguous heads of each table and
looks them up for the group's tokens (packed rows: the heads' E4M3 bytes, then their UE8M0 codes).
The NCCL path then sends each rank its tokens' rows on the model stream. Here, on the Engram stream:

1. :meth:`EngramContextExchange.push` stores every looked-up row into its token owner's operands of
   the layer: the E4M3 bytes into columns ``[source * local_k, (source + 1) * local_k)`` of a
   ``[capacity, K]`` matrix and the codes into an R128c4 scale matrix, then raises this source's
   flag of the layer in every peer's buffer to the layer's epoch.
2. :meth:`EngramContextExchange.wait` waits until every peer's flag of the layer reached the epoch;
   the WKV GEMM then reads :meth:`EngramContextExchange.operands`.

Every rank of a group runs the same pushes in the same order (the decision reads only state every
rank holds), so the epochs agree. One buffer per layer: a rank pushes a layer's rows of the next
forward only after that forward's hash all-gather, which every rank enters after the MoE exchanges
of the layers that read the buffer, so no push overwrites rows a projection still reads.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

# Bytes of the flag header: one int64 per (layer, source rank).
_HEADER_BYTES = 4096
# Region alignment of the operands (TMA needs 16 bytes).
_ALIGN = 1024
# Packed rows per push program: one program per block keeps enough loads in flight.
_PUSH_ROWS = 8


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


@triton.jit(do_not_specialize=["num_rows", "split", "source"])
def _push_kernel(
    rows_ptr,
    values_ptr,
    scales_ptr,
    num_rows,
    split,
    source,
    ROW_WORDS: tl.constexpr,
    LOCAL_WORDS: tl.constexpr,
    CODE_WORDS: tl.constexpr,
    K_WORDS: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """``rows_ptr``: int32 view of the group's packed rows, group rank 0's tokens then (from row
    ``split``) rank 1's; ``values_ptr`` / ``scales_ptr``: int64 ``[2]`` addresses of each group
    rank's value matrix (``K_WORDS`` words a row) and R128c4 scale matrix (``K_TILES`` tiles of
    four codes a row) of the layer."""
    words = tl.arange(0, BLOCK_W)
    codes = tl.arange(0, BLOCK_C)
    for base in tl.range(tl.program_id(0) * BLOCK_R, num_rows, tl.num_programs(0) * BLOCK_R):
        rows = base + tl.arange(0, BLOCK_R)
        live = rows < num_rows
        owner = (rows >= split).to(tl.int32)
        token = (rows - owner * split).to(tl.int64)
        values = tl.load(values_ptr + owner, mask=live, other=0).to(tl.uint64)
        values = values.to(tl.pointer_type(tl.int32))
        scales = tl.load(scales_ptr + owner, mask=live, other=0).to(tl.uint64)
        scales = scales.to(tl.pointer_type(tl.int32))
        src = rows_ptr + rows.to(tl.int64)[:, None] * ROW_WORDS
        keep = live[:, None] & (words < LOCAL_WORDS)[None, :]
        word = tl.load(src + words[None, :], mask=keep)
        dst = values[:, None] + token[:, None] * K_WORDS + source * LOCAL_WORDS + words[None, :]
        tl.store(dst, word, mask=keep)
        # One word holds the codes of four 32-lane blocks: one R128c4 entry of row ``token``.
        keep = live[:, None] & (codes < CODE_WORDS)[None, :]
        code = tl.load(src + LOCAL_WORDS + codes[None, :], mask=keep)
        tile = source * CODE_WORDS + codes[None, :]
        entry = ((token[:, None] // 128) * K_TILES + tile) * 128
        entry += (token[:, None] % 32) * 4 + (token[:, None] % 128) // 32
        tl.store(scales[:, None] + entry, code, mask=keep)


@triton.jit(do_not_specialize=["epoch"])
def _signal_kernel(flags_ptr, epoch, NR: tl.constexpr):
    """Raise the flags at the int64 addresses ``flags_ptr[:NR]`` (peers' flags of this source) to
    ``epoch``; the stores above in this stream are complete before this launch starts."""
    for peer in tl.static_range(NR):
        flag = tl.load(flags_ptr + peer).to(tl.uint64).to(tl.pointer_type(tl.int64))
        tl.atomic_xchg(flag, epoch.to(tl.int64), sem="release", scope="sys")


@triton.jit(do_not_specialize=["epoch"])
def _wait_kernel(flags_ptr, epoch, NR: tl.constexpr):
    """Wait until the local int64 flags at ``flags_ptr[:NR]`` reach ``epoch``."""
    for peer in tl.static_range(NR):
        flag = tl.load(flags_ptr + peer).to(tl.uint64).to(tl.pointer_type(tl.int64))
        while tl.atomic_add(flag, 0, sem="acquire", scope="sys") < epoch:
            pass


class EngramContextExchange:
    """Peer buffers and launches of the context-batch Engram exchange of a two-rank group for
    ``num_layers`` layers of ``[capacity, 2 * local_k]`` WKV inputs."""

    def __init__(
        self,
        rank: int,
        nranks: int,
        local_ptr: int,
        peer_ptrs: Sequence[int],
        capacity: int,
        local_k: int,
        num_layers: int,
        keepalive: object = None,
    ):
        self.rank = rank
        self.nranks = nranks
        self.capacity = capacity
        self.local_k = local_k
        self.k = nranks * local_k
        self.num_layers = num_layers
        self._value_bytes, self._scale_bytes, self._layer_bytes = self._layout(capacity, self.k)
        device = torch.device("cuda", torch.cuda.current_device())
        self._buffer = self._view(
            local_ptr, self.buffer_bytes(nranks, capacity, local_k, num_layers)
        )
        self._keepalive = keepalive
        self._epochs = [0] * num_layers
        peers = [p for r, p in enumerate(peer_ptrs) if r != rank]
        # Per layer: the operands of every group rank; this source's flag in every peer; every
        # peer's flag here.
        self._values = []
        self._scales = []
        self._signal_flags = []
        self._wait_flags = []
        for layer in range(num_layers):
            base = _HEADER_BYTES + layer * self._layer_bytes
            self._values.append(
                torch.tensor([p + base for p in peer_ptrs], dtype=torch.int64, device=device)
            )
            self._scales.append(
                torch.tensor(
                    [p + base + self._value_bytes for p in peer_ptrs],
                    dtype=torch.int64,
                    device=device,
                )
            )
            self._signal_flags.append(
                torch.tensor(
                    [p + self._flag_offset(layer, rank) for p in peers],
                    dtype=torch.int64,
                    device=device,
                )
            )
            self._wait_flags.append(
                torch.tensor(
                    [local_ptr + self._flag_offset(layer, r) for r in range(nranks) if r != rank],
                    dtype=torch.int64,
                    device=device,
                )
            )

    @staticmethod
    def _layout(capacity: int, k: int) -> tuple[int, int, int]:
        value_bytes = _round_up(capacity * k, _ALIGN)
        scale_bytes = _round_up(_round_up(capacity, 128) * (k // 32), _ALIGN)
        return value_bytes, scale_bytes, value_bytes + scale_bytes

    def _flag_offset(self, layer: int, source: int) -> int:
        return 8 * (layer * self.nranks + source)

    @staticmethod
    def _view(ptr: int, nbytes: int) -> torch.Tensor:
        from tensorrt_llm._dlpack_utils import pack_strided_memory

        return pack_strided_memory(
            ptr, nbytes, nbytes, 1, torch.uint8, torch.cuda.current_device()
        ).view(-1)

    @classmethod
    def buffer_bytes(cls, nranks: int, capacity: int, local_k: int, num_layers: int) -> int:
        return _HEADER_BYTES + num_layers * cls._layout(capacity, nranks * local_k)[2]

    @staticmethod
    def supports(group_size: int, local_k: int, num_layers: int) -> bool:
        """Whether ``create`` accepts this group size, feature count per rank and layer count."""
        return (
            group_size == 2 and num_layers * group_size <= _HEADER_BYTES // 8 and local_k % 128 == 0
        )

    @classmethod
    def create(
        cls,
        mapping,
        group_start: int,
        group_size: int,
        capacity: int,
        local_k: int,
        num_layers: int,
    ) -> Optional["EngramContextExchange"]:
        """The exchange of the group of tensor-parallel ranks ``[group_start, group_start +
        group_size)`` that holds ``mapping``'s rank, or None where the tensor-parallel group has no
        peer memory (every rank alike). Collective over the tensor-parallel group."""
        from ...distributed.peer_buffers import PeerBuffers

        if not cls.supports(group_size, local_k, num_layers):
            raise ValueError(
                f"unsupported Engram context exchange: {num_layers} layers, {group_size} ranks, "
                f"{local_k} features per rank"
            )
        nbytes = cls.buffer_bytes(group_size, capacity, local_k, num_layers)
        buffers = PeerBuffers.create(mapping, nbytes)
        if buffers is None:
            return None
        exchange = cls(
            mapping.tp_rank - group_start,
            group_size,
            buffers.local_ptr,
            buffers.peer_ptrs[group_start : group_start + group_size],
            capacity,
            local_k,
            num_layers,
            keepalive=buffers,
        )
        logger.info(
            f"DeepSeek-V4.1 Engram context exchange: groups of {group_size} of {mapping.tp_size} "
            f"ranks, {capacity} rows per rank, {num_layers} layers, {nbytes / 2**20:.1f} MiB "
            f"{buffers.transport.value} peer memory"
        )
        return exchange

    def takes(self, counts: Sequence[int]) -> bool:
        """Whether a forward with these per-rank token counts of the group uses the exchange;
        every rank answers alike."""
        return len(counts) == self.nranks and max(counts) <= self.capacity

    def push(self, rows: torch.Tensor, counts: Sequence[int], layer: int) -> None:
        """Store the group's packed rows ``[sum(counts), row_bytes]`` (group rank order: each row
        ``local_k`` E4M3 bytes, then their UE8M0 codes) into their owners' operands of ``layer``
        and raise this rank's flag of the layer in every peer (current stream; never waits on
        other ranks)."""
        row_bytes = rows.shape[1]
        if (
            rows.shape[0] != sum(counts)
            or row_bytes % 4
            or row_bytes < self.local_k + self.local_k // 32
            or not rows.is_contiguous()
        ):
            raise ValueError(
                f"Engram context exchange rows must be contiguous [{sum(counts)}, row_bytes] "
                f"packed rows of {self.local_k} features, got {tuple(rows.shape)}"
            )
        self._epochs[layer] += 1
        if rows.shape[0]:
            grid = triton.cdiv(rows.shape[0], _PUSH_ROWS)
            local_words = self.local_k // 4
            _push_kernel[(grid,)](
                rows.view(torch.int32),
                self._values[layer],
                self._scales[layer],
                rows.shape[0],
                counts[0],
                self.rank,
                ROW_WORDS=row_bytes // 4,
                LOCAL_WORDS=local_words,
                CODE_WORDS=self.local_k // 128,
                K_WORDS=self.k // 4,
                K_TILES=self.k // 128,
                BLOCK_R=_PUSH_ROWS,
                BLOCK_W=triton.next_power_of_2(local_words),
                BLOCK_C=triton.next_power_of_2(self.local_k // 128),
                num_warps=8,
            )
        _signal_kernel[(1,)](
            self._signal_flags[layer], self._epochs[layer], NR=self.nranks - 1, num_warps=1
        )

    def wait(self, layer: int) -> None:
        """Order the current stream after every peer's latest push of ``layer``."""
        _wait_kernel[(1,)](
            self._wait_flags[layer], self._epochs[layer], NR=self.nranks - 1, num_warps=1
        )

    def operands(self, layer: int, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """This rank's E4M3 ``[rows, K]`` and R128c4 UE8M0 scales of ``layer`` (valid after
        :meth:`wait`)."""
        base = _HEADER_BYTES + layer * self._layer_bytes
        values = self._buffer[base : base + rows * self.k].view(torch.float8_e4m3fn)
        scale_base = base + self._value_bytes
        scales = self._buffer[scale_base : scale_base + _round_up(rows, 128) * (self.k // 32)]
        return values.view(rows, self.k), scales


__all__ = ["EngramContextExchange"]
