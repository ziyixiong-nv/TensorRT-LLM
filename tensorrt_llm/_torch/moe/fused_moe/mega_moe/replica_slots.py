# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernel mapping replicated static-placement expert IDs to physical slots."""

import torch
import triton
import triton.language as tl


@triton.jit
def _replica_slots_kernel(table, ids, out, n, top_k, num_experts, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    e = tl.load(ids + i, mask=m, other=0).to(tl.int64)
    meta = tl.load(table + e, mask=m, other=1 << 16).to(tl.int64)
    row = (i // top_k).to(tl.int64)
    h = ((row * 0x9E3779B1) & 0xFFFFFFFF) >> 16
    copy = h % (meta >> 16)
    slot = tl.load(table + (num_experts + (meta & 0xFFFF) + copy), mask=m, other=0)
    tl.store(out + i, slot.to(tl.int32), mask=m)


def replica_slots(table: torch.Tensor, expert_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Map ``expert_ids`` (``[rows, top_k]``) to physical slots in one launch, bitwise equal to ``_replica_slots``."""
    ids = expert_ids.contiguous()
    out = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    n = ids.numel()
    if n:
        top_k = ids.shape[-1] if ids.dim() > 1 else 1
        block = 1024
        _replica_slots_kernel[(triton.cdiv(n, block),)](
            table, ids, out, n, top_k, int(num_experts), BLOCK=block, num_warps=4
        )
    return out
