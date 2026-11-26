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
"""Engram tables split by rows over the HBM of a tensor-parallel group, read in place through peer
pointers: every rank looks up all heads of its own tokens and waits on no other rank."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

from tensorrt_llm._torch.kernels.blackwell.engram.lookup import (
    check_lookup_geometry,
    compile_engram_peer_lookup,
)
from tensorrt_llm.logger import logger

from .engram import _bucket_offsets, _CudaArrayInterfaceView, _multi_processor_count

# Checkpoint rows copied to the device per step while a rank fills its slice.
_COPY_ROWS = 1 << 22
# Slice alignment inside a rank's buffer.
_ALIGN = 1 << 12


class PeerSplitEngramTable(nn.Module):
    """MXFP8 or packed MXFP4 (``mxfp4``) n-gram rows split over ``group_size`` GPUs: rank ``r`` holds
    rows ``[r * rows_per_rank, (r + 1) * rows_per_rank)``, then their UE8M0 codes."""

    # Head shards and their exchanges do not apply: every rank reads every head.
    shard_heads = False
    # The checkpoint tensors must be lazily sliceable when the group's buffers exist.
    _requires_standard_hf_loading = True

    def __init__(
        self,
        list_of_N: List[int],
        D: int,
        block_size: int = 32,
        dtype: Optional[torch.dtype] = None,
        group_size: int = 1,
        group_rank: int = 0,
        mxfp4: bool = False,
    ):
        super().__init__()
        if D % block_size:
            raise ValueError(
                f"Engram embedding dim {D} is not a multiple of block size {block_size}"
            )
        check_lookup_geometry(D, block_size)
        self.num_heads = len(list_of_N)
        self.num_local_heads = self.num_heads
        self.embedding_dim = D
        self.block_size = block_size
        self.mxfp4 = mxfp4
        self.dtype = dtype if dtype is not None else torch.bfloat16
        self.group_size = group_size
        self.group_rank = group_rank
        self.num_embeddings = sum(list_of_N)
        # The lookup divides row indices in 32 bits.
        if self.num_embeddings >= 1 << 32:
            raise ValueError(
                f"Engram peer tables hold fewer than 2**32 rows, got {self.num_embeddings}"
            )
        self.rows_per_rank = -(-self.num_embeddings // group_size)
        self.row_bytes = D // 2 if mxfp4 else D
        self.scale_bytes = D // block_size
        self.vocab_start_idx = min(group_rank * self.rows_per_rank, self.num_embeddings)
        self.vocab_end_idx = min(self.vocab_start_idx + self.rows_per_rank, self.num_embeddings)
        self.register_buffer("offsets", _bucket_offsets(list_of_N))
        # Empty placeholders: the weight loader hands only modules with parameters their tensors.
        self.weight = nn.Parameter(torch.empty(0, dtype=torch.uint8), requires_grad=False)
        self.scale = nn.Parameter(torch.empty(0, dtype=torch.uint8), requires_grad=False)
        self._source: Optional[Dict] = None
        # This rank's slice and the address of each rank's slice in this process, set by ``attach``.
        self._local: Optional[torch.Tensor] = None
        self._peers: Optional[torch.Tensor] = None

    @property
    def nbytes(self) -> int:
        """Bytes of one rank's slice: its rows, then their codes."""
        return self.rows_per_rank * (self.row_bytes + self.scale_bytes)

    @property
    def attached(self) -> bool:
        return self._peers is not None

    @property
    def source(self) -> Optional[Dict]:
        """The checkpoint tensors kept by ``load_weights`` until this rank's rows are copied."""
        return self._source

    def load_weights(self, weights) -> None:
        self._source = weights[0] if isinstance(weights, list) else weights

    def attach(self, local: torch.Tensor, peer_ptrs: Sequence[int]) -> None:
        """Copy this rank's rows into ``local`` (its ``nbytes`` of uint8 device memory) and read
        the group's slices at ``peer_ptrs``, once every rank has copied its own."""
        if len(peer_ptrs) != self.group_size or local.numel() != self.nbytes:
            raise ValueError("Engram peer table needs one slice of nbytes per group rank")
        self._local = local
        self.refill()
        self._peers = torch.tensor(list(peer_ptrs), dtype=torch.int64, device=local.device)

    def refill(self) -> None:
        """Copy the checkpoint rows of this rank's slice in place; the group's lookups must wait
        until every rank has (a reload after ``attach``)."""
        if self._source is None or self._local is None:
            raise RuntimeError("Engram peer table has no checkpoint rows or slice to fill")
        source, self._source = self._source, None
        start, end = self.vocab_start_idx, self.vocab_end_idx
        split = self.rows_per_rank * self.row_bytes
        targets = {
            "weight": self._local[:split].view(self.rows_per_rank, self.row_bytes),
            "scale": self._local[split:].view(self.rows_per_rank, self.scale_bytes),
        }
        expected = {
            "weight": torch.uint8 if self.mxfp4 else torch.float8_e4m3fn,
            "scale": torch.float8_e8m0fnu,
        }
        for name, target in targets.items():
            src = source[name]
            for first in range(start, end, _COPY_ROWS):
                last = min(first + _COPY_ROWS, end)
                rows = src[first:last]
                if not isinstance(rows, torch.Tensor):
                    rows = torch.as_tensor(rows)
                if rows.dtype != expected[name]:
                    raise ValueError(
                        f"Engram peer table: {name} is {rows.dtype}, expected {expected[name]}"
                    )
                rows = rows.contiguous().view(torch.uint8)
                if rows.shape != (last - first, target.shape[1]):
                    raise ValueError(
                        f"Engram peer table: {name} rows [{first}, {last}) have shape "
                        f"{tuple(rows.shape)}, expected {(last - first, target.shape[1])}"
                    )
                target[first - start : last - start].copy_(rows)

    def compile(self):
        """The lookup kernel for this table's geometry (compiled on first use)."""
        return compile_engram_peer_lookup(
            self.num_heads, self.embedding_dim, self.block_size, self.dtype, mxfp4=self.mxfp4
        )

    def forward(self, input_ids: torch.Tensor, background: bool = False) -> torch.Tensor:
        """``[T, num_heads]`` bucket-local indices -> ``[T, num_heads, D]``; ``background`` leaves
        half the SMs to concurrent work."""
        out = torch.empty(
            (input_ids.shape[0], self.num_heads, self.embedding_dim),
            dtype=self.dtype,
            device=input_ids.device,
        )
        if out.numel() == 0:
            return out
        if self._peers is None:
            raise RuntimeError("Engram peer table is not attached")
        num_sms = _multi_processor_count(input_ids.device.index)
        self.compile()(
            self._peers,
            input_ids,
            self.offsets,
            out.view(-1, self.embedding_dim),
            self.rows_per_rank,
            max(1, num_sms // 2) if background else num_sms,
        )
        return out


def attach_peer_tables(tables: Sequence[PeerSplitEngramTable], mapping) -> Optional[object]:
    """Attach ``tables`` to one peer buffer per TP rank and fill this rank's slices (collective);
    returns the buffers to keep alive, or None where the group has no peer memory."""
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers

    offsets, total = [], 0
    for table in tables:
        if table.group_size != mapping.tp_size or table.group_rank != mapping.tp_rank:
            raise ValueError("Engram peer tables are split over the tensor-parallel group")
        offsets.append(total)
        total += -(-table.nbytes // _ALIGN) * _ALIGN
    buffers = PeerBuffers.create(mapping, total)
    if buffers is None:
        return None
    device = torch.device("cuda", torch.cuda.current_device())
    local = torch.as_tensor(_CudaArrayInterfaceView(buffers.local_ptr, (total,)), device=device)
    for table, offset in zip(tables, offsets):
        table.attach(
            local[offset : offset + table.nbytes], [ptr + offset for ptr in buffers.peer_ptrs]
        )
    torch.cuda.synchronize()
    # No rank looks up a slice before its owner has filled it.
    Distributed.get(mapping).tp_barrier()
    logger.info(
        f"Engram: {len(tables)} tables split by rows over {mapping.tp_size} GPUs, "
        f"{total / (1 << 30):.2f} GiB per rank ({buffers.transport.value} peer memory)"
    )
    return buffers


__all__ = ["PeerSplitEngramTable", "attach_peer_tables"]
