# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""mHC post mapping that sums an EP2 pull combine's partials (``PulledMoeOutput``) in its own launch."""

import os
import time
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

PULLED_POST_ENV = "TLLM_MHC_PULLED_POST"
_BLOCK = 1024


def pulled_post_enabled() -> bool:
    """Whether an mHC post mapping may take a pull combine's partials (``TLLM_MHC_PULLED_POST=1``)."""
    return os.environ.get(PULLED_POST_ENV, "0") == "1"


def is_pulled_moe_output(x) -> bool:
    from tensorrt_llm._torch.moe.fused_moe.communication.pull_combine import PulledMoeOutput

    return isinstance(x, PulledMoeOutput)


@triton.jit
def _pulled_post_mapping_kernel(
    own_ptr,
    peer_ptr,
    addend_ptr,
    residual_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < HIDDEN
    row = token * HIDDEN + offsets
    # The peer's partial first: its NVLink reads take the longest
    peer = tl.load(peer_ptr + row, mask=mask, other=0.0).to(tl.float32)
    own = tl.load(own_ptr + row, mask=mask, other=0.0).to(tl.float32)
    shared = tl.load(addend_ptr + row, mask=mask, other=0.0).to(tl.float32)
    # pull_rows: the partials' sum rounded to BF16, then the addend added and rounded again
    x = (shared + (own + peer).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    routes = residual_ptr + token * (4 * HIDDEN) + offsets
    r0 = tl.load(routes, mask=mask, other=0.0).to(tl.float32)
    r1 = tl.load(routes + HIDDEN, mask=mask, other=0.0).to(tl.float32)
    r2 = tl.load(routes + 2 * HIDDEN, mask=mask, other=0.0).to(tl.float32)
    r3 = tl.load(routes + 3 * HIDDEN, mask=mask, other=0.0).to(tl.float32)
    out = out_ptr + token * (4 * HIDDEN) + offsets
    # Each comb weight loaded into every lane: tl.fma takes operands of one shape
    comb = comb_ptr + token * 16 + tl.zeros((BLOCK,), dtype=tl.int32)
    for j in tl.static_range(4):
        # mhcPostMappingKernel's arithmetic: post * x, then one FMA per route in route order
        acc = tl.load(post_ptr + token * 4 + j) * x
        acc = tl.fma(tl.load(comb + j), r0, acc)
        acc = tl.fma(tl.load(comb + 4 + j), r1, acc)
        acc = tl.fma(tl.load(comb + 8 + j), r2, acc)
        acc = tl.fma(tl.load(comb + 12 + j), r3, acc)
        tl.store(out + j * HIDDEN, acc.to(tl.bfloat16), mask=mask)


def mhc_pulled_post_mapping(
    x, residual: torch.Tensor, post_mix: torch.Tensor, comb_mix: torch.Tensor
) -> torch.Tensor:
    """``mhc_post_mapping_cuda(residual, x.finalize(), post_mix, comb_mix, 4)`` in one launch, bit for bit.

    ``x``: a ``PulledMoeOutput`` of ``[B, hidden]`` rows; ``residual``: ``[B, 4, hidden]`` BF16;
    ``post_mix`` / ``comb_mix``: ``[B, 4]`` / ``[B, 4, 4]`` FP32.
    """
    num_tokens, mult, hidden = residual.shape
    if mult != 4:
        raise ValueError(f"pulled post mapping supports 4 residual routes, got {mult}")
    parts = (x.own, x.peer, x.addend)
    if any(p.shape != (num_tokens, hidden) or p.stride() != (hidden, 1) for p in parts):
        raise ValueError(
            "pulled post mapping needs [tokens, hidden] row-contiguous partials and addend"
        )
    if not residual.is_contiguous():
        raise ValueError("pulled post mapping needs a contiguous residual")
    # 16-byte aligned like the warm-up's, so a graph capture never compiles another specialization
    post_mix, comb_mix = (
        t if t.data_ptr() % 16 == 0 else t.clone()
        for t in (
            post_mix.reshape(num_tokens, 4).contiguous(),
            comb_mix.reshape(num_tokens, 4, 4).contiguous(),
        )
    )
    out = torch.empty_like(residual)
    if num_tokens == 0:
        return out
    _pulled_post_mapping_kernel[(num_tokens, triton.cdiv(hidden, _BLOCK))](
        x.own,
        x.peer,
        x.addend,
        residual,
        post_mix,
        comb_mix,
        out,
        HIDDEN=hidden,
        BLOCK=_BLOCK,
        num_warps=4,
    )
    return out


def warm_pulled_post_mapping(hidden: int) -> float:
    """Compile the kernel for ``hidden`` on the current device, outside any CUDA graph capture; returns seconds."""
    start = time.perf_counter()
    rows = torch.zeros(1, hidden, dtype=torch.bfloat16, device="cuda")
    residual = torch.zeros(1, 4, hidden, dtype=torch.bfloat16, device="cuda")
    mix = torch.zeros(1, 4, 4, dtype=torch.float32, device="cuda")
    mhc_pulled_post_mapping(
        SimpleNamespace(own=rows, peer=rows, addend=rows), residual, mix[:, 0], mix
    )
    torch.cuda.synchronize()
    return time.perf_counter() - start
