# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Router logits as FP32 K-chunk partials ``[S, M, N]`` for mid-size decode batches, launched with
programmatic dependent launch (PDL).

The partials are those of ``router_logit_partials`` (the same K chunks, each summed in its own
order), which ``dsv4_route_nvfp4_quant`` sums in order. A CTA copies its weight slice into shared
memory by TMA before ``griddepcontrol.wait``, so the copy runs while the previous kernel finishes,
and releases its dependents right after the wait, so the routing launch is resident when this one
ends. A CTA owns 32 experts (four n8 tiles) of one K chunk for 64 rows (four m16 tiles, a warp
each); a warp chains ``mma.sync.m16n8k16`` over the chunk from a zero accumulator, lane ``(g, q)``
loading k ``8q .. 8q + 8`` of every 32-wide step for its rows and expert (the fragment layout of
``kimi_k3_router_logits``).
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from ....kernels.blackwell.utils import TRTLLM_ENABLE_PDL
from . import raw_ptx as ptx

#: Token counts served: SM107's router partials from 65 rows (fewer take the small-M router GEMM); past
#: 80 rows the strided-batched cuBLAS GEMM is faster, as this kernel re-reads its operands from L2.
MIN_ROWS = 65
MAX_ROWS = 80
#: K chunks of the partials in this range (``router_logit_partials.num_splits``).
SPLITS = 8
#: Four n8 expert tiles per CTA, four m16 row tiles per CTA (a warp each).
_TILES = 4
_CTA_EXPERTS = 8 * _TILES
_WARPS = 4
_CTA_ROWS = 16 * _WARPS
#: Weight TMA box: 8 rows x 64 BF16 (one 1 KB 128-byte-swizzle atom).
_BOX_K = 64
_BOX_BYTES = 8 * _BOX_K * 2
#: L2 eviction hint for the streamed weight (CacheHintSm90::EVICT_FIRST).
_EVICT_FIRST = 0x12F0000000000000


@dsl_user_op
def _mma_bf16(a, b0, b1, c, *, loc=None, ip=None):
    """``d[16x8] = a[16x16] @ b[16x8] + c`` (BF16 inputs, FP32 accumulate)."""
    res = ptx.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [ptx.i32(x, loc=loc, ip=ip) for x in (*a, b0, b1)]
        + [ptx.f32(x, loc=loc, ip=ip) for x in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc=loc,
        ip=ip,
    )
    return ptx.unpack(res, T.f32(), Float32, 4, loc=loc, ip=ip)


@dsl_user_op
def _ldg_v4_b32_if(valid, addr, *, loc=None, ip=None):
    """16 bytes of global memory as four 32-bit words if ``valid != 0``, else zeros."""
    res = ptx.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [ptx.i32(valid, loc=loc, ip=ip), ptx.i64(addr, loc=loc, ip=ip)],
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.s32 p, $4, 0;\n"
        "mov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\nmov.b32 $3, 0;\n"
        "@p ld.global.v4.b32 {$0, $1, $2, $3}, [$5];\n"
        "}",
        "=r,=r,=r,=r,r,l",
        loc=loc,
        ip=ip,
    )
    return ptx.unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


class DSv4RouterPartialsKernel:
    """``out[s, m, n] = sum over K chunk s of x[m, k] * w[n, k]`` (see the module docstring)."""

    def __init__(self, num_experts: int, hidden: int, use_pdl: bool) -> None:
        self.num_experts = num_experts
        self.hidden = hidden
        self.chunk_k = hidden // SPLITS
        # 64-wide weight boxes and 32-wide MMA steps of a chunk.
        self.boxes = self.chunk_k // _BOX_K
        self.steps = self.chunk_k // 32
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        x_addr: Int64,
        x_stride: Int32,
        m: Int32,
        out_addr: Int64,
        stream: cuda.CUstream,
    ):
        mW = cute.make_tensor(
            w_ptr, cute.make_layout((self.num_experts, self.hidden), stride=(self.hidden, 1))
        )
        atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16
        )
        # Weight boxes [8 rows, 64 k, (tile, box)].
        w_layout = cute.tile_to_shape(atom, (8, _BOX_K, _TILES * self.boxes), order=(0, 1, 2))
        tma_atom_w, tma_w = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mW,
            cute.tile_to_shape(atom, (8, _BOX_K), order=(0, 1)),
            (8, _BOX_K),
        )

        @cute.struct
        class SharedStorage:
            w_full: cute.struct.MemRange[cutlass.Int64, 1]
            sW: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(w_layout.outer)], 1024
            ]

        self.shared_storage = SharedStorage
        row_groups = (m + _CTA_ROWS - 1) // _CTA_ROWS
        self.kernel(tma_atom_w, tma_w, w_layout, x_addr, x_stride, m, out_addr).launch(
            grid=(self.num_experts // _CTA_EXPERTS, SPLITS, row_groups),
            block=(32 * _WARPS, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_w: cute.CopyAtom,
        mWt: cute.Tensor,
        w_layout: cute.ComposedLayout,
        x_addr: Int64,
        x_stride: Int32,
        m: Int32,
        out_addr: Int64,
    ):
        expert_group, split, row_group = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        w_full = storage.w_full.data_ptr()
        w_base = storage.sW.data_ptr().toint()

        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(w_full, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        # The CTA's weight slice, before the wait: the router weight is no kernel's output.
        sW = storage.sW.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        gW = cute.local_tile(mWt, (8, _BOX_K), (None, None))
        tWs, tWg = cpasync.tma_partition(
            tma_atom_w,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 2),
            cute.group_modes(gW, 0, 2),
        )
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(w_full, _TILES * self.boxes * _BOX_BYTES)
            for t in cutlass.range_constexpr(_TILES):
                for j in cutlass.range_constexpr(self.boxes):
                    cute.copy(
                        tma_atom_w,
                        tWg[(None, expert_group * _TILES + t, split * self.boxes + j)],
                        tWs[(None, t * self.boxes + j)],
                        tma_bar_ptr=w_full,
                        cache_policy=Int64(_EVICT_FIRST),
                    )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            # Every CTA is resident once all have passed here: the dependent cannot crowd them out.
            cute.arch.griddepcontrol_launch_dependents()

        g = lane >> 2
        q = lane & 3
        row0 = row_group * _CTA_ROWS + warp * 16 + g
        row1 = row0 + 8
        valid0 = Int32(0)
        if row0 < m:
            valid0 = Int32(1)
        valid1 = Int32(0)
        if row1 < m:
            valid1 = Int32(1)
        k0 = split * self.chunk_k + q * 8
        a0_base = x_addr + (Int64(row0) * Int64(x_stride) + Int64(k0)) * 2
        a1_base = a0_base + Int64(x_stride) * 16
        acts = []
        for step in cutlass.range_constexpr(self.steps):
            off = Int64(step * 64)
            acts.append(
                (_ldg_v4_b32_if(valid0, a0_base + off), _ldg_v4_b32_if(valid1, a1_base + off))
            )
        cute.arch.mbarrier_wait(w_full, 0)
        accs = [[Float32(0.0)] * 4 for _ in range(_TILES)]
        nxt = [self._wfrag(w_base, g, q, t, 0) for t in range(_TILES)]
        for step in cutlass.range_constexpr(self.steps):
            cur = nxt
            if step + 1 < self.steps:
                nxt = [self._wfrag(w_base, g, q, t, step + 1) for t in range(_TILES)]
            a0, a1 = acts[step]
            for t in cutlass.range_constexpr(_TILES):
                bw = cur[t]
                acc = _mma_bf16((a0[0], a1[0], a0[1], a1[1]), bw[0], bw[1], accs[t])
                accs[t] = list(_mma_bf16((a0[2], a1[2], a0[3], a1[3]), bw[2], bw[3], acc))

        # C fragment of tile t: rows g / g + 8, experts 2q and 2q + 1.
        n = self.num_experts
        part = out_addr + Int64(split) * Int64(m) * (n * 4)
        col = expert_group * _CTA_EXPERTS + q * 2
        for t in cutlass.range_constexpr(_TILES):
            acc = accs[t]
            if valid0 != 0:
                addr = part + (Int64(row0) * n + Int64(col + t * 8)) * 4
                ptx.st_global_f32(addr, acc[0])
                ptx.st_global_f32(addr + 4, acc[1])
            if valid1 != 0:
                addr = part + (Int64(row1) * n + Int64(col + t * 8)) * 4
                ptx.st_global_f32(addr, acc[2])
                ptx.st_global_f32(addr + 4, acc[3])

    @cute.jit
    def _wfrag(self, w_base, g, q, t: int, step: int):
        """Weight row ``g`` of tile ``t`` at MMA step ``step`` (swizzled box)."""
        box = t * self.boxes + step // 2
        unit = (4 * (step % 2) + q) ^ g
        return ptx.ld_shared_v4_b32(w_base + box * _BOX_BYTES + g * 128 + (unit << 4))


@functools.cache
def _compiled(num_experts: int, hidden: int, use_pdl: bool) -> object:
    kernel = DSv4RouterPartialsKernel(num_experts, hidden, use_pdl)
    return cute.compile(
        kernel,
        make_ptr(cutlass.BFloat16, 1 << 20, cute.AddressSpace.gmem, assumed_align=16),
        Int64(1 << 20),
        Int32(hidden),
        Int32(MAX_ROWS),
        Int64(1 << 20),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


@functools.cache
def _supported_device(device_index: int) -> bool:
    from ....cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    return torch.cuda.get_device_capability(device_index) == (10, 7) and bool(
        IS_CUTLASS_DSL_RUBIN_AVAILABLE
    )


def can_run(x: torch.Tensor, weight: torch.Tensor, splits: int) -> bool:
    """Whether :func:`run_router_partials` serves ``splits`` partials of ``x @ weight.T``."""
    num_tokens, hidden = x.shape
    return (
        splits == SPLITS
        and MIN_ROWS <= num_tokens <= MAX_ROWS
        and x.is_cuda
        and _supported_device(x.device.index)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and weight.shape[1] == hidden
        and weight.shape[0] % _CTA_EXPERTS == 0
        and hidden % (SPLITS * _BOX_K) == 0
    )


def run_router_partials(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    """Launch on the current stream: ``out`` (FP32 ``[SPLITS, M, N]``, contiguous) gets the K-chunk
    partials of ``x @ weight.T``; inputs as :func:`can_run` accepts them."""
    num_tokens, hidden = x.shape
    _compiled(weight.shape[0], hidden, TRTLLM_ENABLE_PDL)(
        make_ptr(cutlass.BFloat16, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        Int64(x.data_ptr()),
        Int32(x.stride(0)),
        Int32(num_tokens),
        Int64(out.data_ptr()),
        cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )
