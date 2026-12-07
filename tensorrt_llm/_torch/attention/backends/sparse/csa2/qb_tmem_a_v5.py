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
"""SM107 1-CTA 128x128x64 MXFP8 TMEM-A Persistent Q-B Kernel (v5).

Keeps A tiles K[0..7] resident in TMEM columns 256..511 (with K[8..9] in SMEM tail
and SFA K[0..9] in TMEM columns 512..551) across all N tiles assigned to a CTA,
eliminating per-N-tile A-operand SMEM reads and lowering energy per FLOP under
VR200 2,300 W TDP power caps.

Hardened on VR200 (SM107a) silicon with three production safety fixes over v5 draft:
  1. Epilogue ``sC[0]`` TMA-store barrier (``if sub_n == 0: epi_bar.arrive_and_wait()``)
     preventing Warps 1..3 from overwriting ``sC[0]`` before Warp 0's
     ``c_pipe.producer_acquire()`` completes (100.0000% bitwise parity vs
     ``fp8_query_gemm`` across non-unit E8M0 SFA/SFB and 20/20 poisoned CG replays).
  2. CTA-local ``sync_threads()`` after ``tmem.allocate(576)`` and tail cluster
     barrier (``cluster_arrive_relaxed(); cluster_wait()``) before ``tmem.free`` /
     CTA exit so no sibling CTA multicasts into an exited CTA's DSMEM.
  3. Runtime ``HardwareInfo().get_max_active_clusters(cm)`` grid selection (46 max
     active 4-CTA clusters / 106 max active 2-CTA clusters on VR200) and ragged
     ``m_tiles % cm`` fallback to ``cm=1`` so multi-CTA clusters never deadlock or
     spill into a 2-wave cliff.
"""
from __future__ import annotations

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as prims
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.rubin_helpers as sm107_utils
import torch
from cutlass._mlir import ir as _mlir_ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import CtaGroup, OperandSource
from cutlass.cute.runtime import make_fake_stream, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

DESC_K_SW128 = 0x4000404000010000
L2_EVICT_FIRST = 0x12F0000000000000
L2_EVICT_LAST = 0x14F0000000000000
K_TILES = 10
K_TMEM_TILES = 8
K_GROUPS = 5
K_TMEM_GROUPS = 4
_QB_N = 32768
_QB_K = 1280


@dsl_user_op
def _ld_g_nc_v4_f32(gaddr: cutlass.Int64, *, loc=None, ip=None):
    st = _mlir_ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    r = llvm.inline_asm(
        st,
        [cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), r, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _rope_bf16x2(
    pair: cutlass.Uint32, cosine: cutlass.Float32, sine: cutlass.Float32, *, loc=None, ip=None
) -> cutlass.Uint32:
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [v.ir_value(loc=loc, ip=ip) for v in (pair, cosine, sine)],
            "{ .reg .b32 lo, hi; .reg .f32 x, y, ns, p, q, nx, ny;"
            " shl.b32 lo, $1, 16; and.b32 hi, $1, 0xFFFF0000; mov.b32 x, lo; mov.b32 y, hi;"
            " neg.f32 ns, $3; mul.rn.f32 p, ns, y; fma.rn.f32 nx, $2, x, p;"
            " mul.rn.f32 q, $2, y; fma.rn.f32 ny, $3, x, q;"
            " cvt.rn.bf16x2.f32 $0, ny, nx; }",
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _load_rope_transposed_v4(
    rope: cute.Tensor, cos_sin: cute.Tensor, safe_row: cutlass.Int32, m_rows: cutlass.Int32
):
    base_addr = cutlass.Int64(cos_sin.iterator.toint())
    chunk_stride = cutlass.Int64(m_rows) * cutlass.Int64(16)
    row_bytes = cutlass.Int64(safe_row) * cutlass.Int64(16)
    for chunk in cutlass.range_constexpr(16):
        v0, v1, v2, v3 = _ld_g_nc_v4_f32(base_addr + cutlass.Int64(chunk) * chunk_stride + row_bytes)
        rope[chunk, 0] = v0
        rope[chunk, 1] = v1
        rope[chunk, 2] = v2
        rope[chunk, 3] = v3


@cute.jit
def _make_s2t_sf_1cta(sSF, tSF):
    sf_dt = cutlass.Float8E8M0FNU
    tCs = cute.filter_zeros(sSF)
    tCt = cute.filter_zeros(tSF)
    atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(CtaGroup.ONE), sf_dt)
    tc = tcgen05.make_s2t_copy(atom, tCt)
    thr = tc.get_slice(0)
    sl = tCs.layout
    mn = cute.append(cute.get(sl, mode=[0, 0]), cute.make_layout((4), stride=(0)))
    l2 = cute.append(cute.group_modes(mn, 0), cute.get(sl, mode=[0, 1]))
    l2 = cute.append(cute.group_modes(l2, 0), cute.get(sl, mode=[1]))
    l2 = cute.append(l2, cute.get(sl, mode=[2]))
    l2 = cute.append(l2, cute.get(sl, mode=[3]))
    tCs_b = cute.make_tensor(tCs.iterator, l2)
    src = tcgen05.get_s2t_smem_desc_tensor(tc, thr.partition_S(tCs_b))
    dst = thr.partition_D(tCt)
    return tc, src, dst


class Sm107QbTmemAV5Kernel:
    """SM107 1-CTA 128x128x64 MXFP8 TMEM-A persistent Q-B kernel with fused GPT-J RoPE."""

    def __init__(
        self,
        cluster_m: int = 2,
        num_b_groups: int = 8,
        num_c_stages: int = 2,
        strided_n: bool = False,
        flat_persistent: bool = False,
        use_pdl: bool = False,
        pdl_preload_b: int = 0,
        early_ld_mode: int = 0,
        b_evict_first: bool = False,
    ):
        self.cluster_m = cluster_m
        self.num_b_groups = num_b_groups
        self.num_b_stages = num_b_groups * 2
        self.num_c_stages = num_c_stages
        self.strided_n = strided_n
        self.flat_persistent = bool(flat_persistent)
        self.use_pdl = bool(use_pdl)
        self.pdl_preload_b = int(pdl_preload_b) if self.use_pdl else 0
        self.early_ld_mode = int(early_ld_mode) if self.use_pdl else 0
        self.b_evict_first = bool(b_evict_first)

    @cute.kernel
    def kernel(
        self,
        mma_tmem: cute.TiledMma,
        mma_smem: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_sfa: cute.CopyAtom,
        mSFA: cute.Tensor,
        tma_sfb: cute.CopyAtom,
        mSFB: cute.Tensor,
        tma_c: cute.CopyAtom,
        mC: cute.Tensor,
        cos_sin: cute.Tensor,
        m_rows: cutlass.Int32,
        m_tiles_total: cutlass.Int32,
        n_splits: cutlass.Int32,
        base_n: cutlass.Int32,
        rem_n: cutlass.Int32,
        a_tail_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        b_smem_layout: cute.ComposedLayout,
        sfb_smem_layout: cute.Layout,
        c_smem_layout: cute.ComposedLayout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
        cluster_m: cutlass.Constexpr,
        strided_n: cutlass.Constexpr,
        flat_persistent: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, bidy, _ = cute.arch.block_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
        mcast_mask = cutlass.Uint16((1 << cluster_m) - 1)

        fp8 = cutlass.Float8E4M3FN
        sf_dt = cutlass.Float8E8M0FNU

        smem = cutlass.memory.SmemAllocator()
        sA_tail = smem.allocate_tensor(fp8, a_tail_layout.outer, 1024, a_tail_layout.inner)
        sB = smem.allocate_tensor(fp8, b_smem_layout.outer, 1024, b_smem_layout.inner)
        sA_load = sB
        sSFA = smem.allocate_tensor(sf_dt, sfa_layout, 1024)
        sSFB = smem.allocate_tensor(sf_dt, sfb_smem_layout, 1024)
        sC = smem.allocate_tensor(fp8, c_smem_layout.outer, 1024, c_smem_layout.inner)

        n_bg = self.num_b_groups
        mbar_a_full = smem.allocate_array(cutlass.Int64, K_GROUPS)
        mbar_a_rel = smem.allocate_array(cutlass.Int64, K_TMEM_GROUPS)
        mbar_b_full = smem.allocate_array(cutlass.Int64, n_bg)
        mbar_b_empty = smem.allocate_array(cutlass.Int64, n_bg)
        mbar_acc_full = smem.allocate_array(cutlass.Int64, 2)
        mbar_acc_empty = smem.allocate_array(cutlass.Int64, 2)
        mbar_m_done = smem.allocate_array(cutlass.Int64, 1)

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(K_GROUPS):
                    cute.arch.mbarrier_init(mbar_a_full + i, 1)
                for i in cutlass.range_constexpr(K_TMEM_GROUPS):
                    cute.arch.mbarrier_init(mbar_a_rel + i, cluster_m)
                for i in cutlass.range_constexpr(n_bg):
                    cute.arch.mbarrier_init(mbar_b_full + i, 1)
                    cute.arch.mbarrier_init(mbar_b_empty + i, cluster_m)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(mbar_acc_full + i, 1)
                    cute.arch.mbarrier_init(mbar_acc_empty + i, 1)
                cute.arch.mbarrier_init(mbar_m_done + 0, cluster_m)
        cute.arch.mbarrier_init_fence()

        tmem = cutlass.memory.TmemAllocator(
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=192),
            arch="sm_107",
        )
        tmem.allocate(576)
        cute.arch.sync_threads()
        if cutlass.const_expr(cluster_m > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

        tmem.relinquish_alloc_permit()
        tmem_f32 = tmem.retrieve_ptr(cutlass.Float32)
        tb = tmem_f32.toint()

        n_count = base_n
        n_start = rem_n * (base_n + 1) + (bidy - rem_n) * base_n
        if bidy < rem_n:
            n_count = base_n + 1
            n_start = bidy * (base_n + 1)

        t_start = cutlass.Int32(0)
        t_end = cutlass.Int32(0)
        if cutlass.const_expr(flat_persistent):
            cl_id = bidx // cluster_m
            n_cl = gdim_x // cluster_m
            m_pairs = m_tiles_total // cluster_m
            total_tiles = m_pairs * 256
            base_t = total_tiles // n_cl
            rem_t = total_tiles - base_t * n_cl
            if cl_id < rem_t:
                t_start = cl_id * (base_t + 1)
                t_end = t_start + base_t + 1
            else:
                t_start = rem_t * (base_t + 1) + (cl_id - rem_t) * base_t
                t_end = t_start + base_t

        gA = cute.local_tile(mA, (128, 128), (None, None, None))
        gB = cute.local_tile(mB, (128, 128), (None, None, None))
        gSFA = cute.local_tile(mSFA, (128, 128), (None, None, None))
        gSFB = cute.local_tile(mSFB, (128, 128), (None, None, None))

        thr_smem = mma_smem.get_slice(0)
        tCgA = thr_smem.partition_A(gA)
        tCgB = thr_smem.partition_B(gB)
        tCgSFA = thr_smem.partition_A(gSFA)
        tCgSFB = thr_smem.partition_B(gSFB)

        tAsA_load, tAgA_load = cpasync.tma_partition(
            tma_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA_load, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tAsA_tail, tAgA_tail = cpasync.tma_partition(
            tma_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA_tail, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_sfa,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        b_cl_layout = cute.make_layout((cluster_m,))
        tBsB, tBgB = cpasync.tma_partition(
            tma_b,
            cta_rank_in_cluster,
            b_cl_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_sfb,
            cta_rank_in_cluster,
            b_cl_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        gC_mn = cute.local_tile(mC, (128, 64), (None, None))
        bSG_sC, bSG_gC = cpasync.tma_partition(
            tma_c,
            0,
            cute.make_layout(1),
            cute.group_modes(sC, 0, 2),
            cute.group_modes(gC_mn, 0, 2),
        )

        a_bytes_grp = 2 * (
            cute.size_in_bytes(fp8, cute.slice_(a_tail_layout, (None, None, None, 0)))
            + cute.size_in_bytes(sf_dt, cute.slice_(sfa_layout, (None, None, None, 0)))
        )
        b_bytes_grp = 2 * (
            cute.size_in_bytes(fp8, cute.slice_(b_smem_layout, (None, None, None, 0)))
            + cute.size_in_bytes(sf_dt, cute.slice_(sfb_smem_layout, (None, None, None, 0)))
        )

        # WARP 5: TMA PRODUCER
        if warp == 5:
            a_rel_ph = cutlass.Int32(0)
            m_done_ph = cutlass.Int32(0)
            b_g = cutlass.Int32(0)
            b_ph = cutlass.Int32(1)
            did_pre = cutlass.Int32(0)
            _pre_b = min(4, self.pdl_preload_b) if (self.use_pdl and not self.flat_persistent) else 0
            if cutlass.const_expr(_pre_b > 0):
                if (bidx < m_tiles_total) and (n_count > 0):
                    nt0 = bidy if cutlass.const_expr(strided_n) else n_start
                    for kg in cutlass.range_constexpr(_pre_b):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                mbar_b_full + kg, b_bytes_grp
                            )
                        _b_kw = (
                            {"cache_policy": cutlass.Int64(L2_EVICT_FIRST)}
                            if self.b_evict_first
                            else {}
                        )
                        if cutlass.const_expr(cluster_m > 1):
                            cute.copy(
                                tma_b,
                                tBgB[(None, nt0, kg * 2, 0)],
                                tBsB[(None, kg * 2)],
                                tma_bar_ptr=mbar_b_full + kg,
                                mcast_mask=mcast_mask,
                                **_b_kw,
                            )
                            cute.copy(
                                tma_sfb,
                                tBgSFB[(None, nt0, kg * 2, 0)],
                                tBsSFB[(None, kg * 2)],
                                tma_bar_ptr=mbar_b_full + kg,
                                mcast_mask=mcast_mask,
                                **_b_kw,
                            )
                            cute.copy(
                                tma_b,
                                tBgB[(None, nt0, kg * 2 + 1, 0)],
                                tBsB[(None, kg * 2 + 1)],
                                tma_bar_ptr=mbar_b_full + kg,
                                mcast_mask=mcast_mask,
                                **_b_kw,
                            )
                            cute.copy(
                                tma_sfb,
                                tBgSFB[(None, nt0, kg * 2 + 1, 0)],
                                tBsSFB[(None, kg * 2 + 1)],
                                tma_bar_ptr=mbar_b_full + kg,
                                mcast_mask=mcast_mask,
                                **_b_kw,
                            )
                        else:
                            cute.copy(
                                tma_b,
                                tBgB[(None, nt0, kg * 2, 0)],
                                tBsB[(None, kg * 2)],
                                tma_bar_ptr=mbar_b_full + kg,
                                **_b_kw,
                            )
                            cute.copy(
                                tma_sfb,
                                tBgSFB[(None, nt0, kg * 2, 0)],
                                tBsSFB[(None, kg * 2)],
                                tma_bar_ptr=mbar_b_full + kg,
                                **_b_kw,
                            )
                            cute.copy(
                                tma_b,
                                tBgB[(None, nt0, kg * 2 + 1, 0)],
                                tBsB[(None, kg * 2 + 1)],
                                tma_bar_ptr=mbar_b_full + kg,
                                **_b_kw,
                            )
                            cute.copy(
                                tma_sfb,
                                tBgSFB[(None, nt0, kg * 2 + 1, 0)],
                                tBsSFB[(None, kg * 2 + 1)],
                                tma_bar_ptr=mbar_b_full + kg,
                                **_b_kw,
                            )
                    did_pre = cutlass.Int32(1)
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
            cur_iter = t_start if cutlass.const_expr(flat_persistent) else bidx
            end_iter = t_end if cutlass.const_expr(flat_persistent) else m_tiles_total
            while cur_iter < end_iter:
                if cutlass.const_expr(flat_persistent):
                    m_pair = cur_iter // 256
                    m_tile = m_pair * cluster_m + cta_rank_in_cluster
                    n_start_it = cur_iter - m_pair * 256
                    n_count_it = 256 - n_start_it
                    if end_iter - cur_iter < n_count_it:
                        n_count_it = end_iter - cur_iter
                    next_iter = cur_iter + n_count_it
                else:
                    m_tile = cur_iter
                    n_start_it = n_start
                    n_count_it = n_count
                    next_iter = cur_iter + gdim_x
                if n_count_it > 0:
                    a_base_g = (b_g + 4) & (n_bg - 1)
                    for kg in cutlass.range_constexpr(K_TMEM_GROUPS):
                        sg = (a_base_g + kg) & (n_bg - 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mbar_a_full + kg, a_bytes_grp)
                        cute.copy(
                            tma_a,
                            tAgA_load[(None, m_tile, kg * 2, 0)],
                            tAsA_load[(None, sg * 2)],
                            tma_bar_ptr=mbar_a_full + kg,
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, m_tile, kg * 2, 0)],
                            tAsSFA[(None, kg * 2)],
                            tma_bar_ptr=mbar_a_full + kg,
                        )
                        cute.copy(
                            tma_a,
                            tAgA_load[(None, m_tile, kg * 2 + 1, 0)],
                            tAsA_load[(None, sg * 2 + 1)],
                            tma_bar_ptr=mbar_a_full + kg,
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, m_tile, kg * 2 + 1, 0)],
                            tAsSFA[(None, kg * 2 + 1)],
                            tma_bar_ptr=mbar_a_full + kg,
                        )
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar_a_full + 4, a_bytes_grp)
                    cute.copy(
                        tma_a,
                        tAgA_tail[(None, m_tile, 8, 0)],
                        tAsA_tail[(None, 0)],
                        tma_bar_ptr=mbar_a_full + 4,
                    )
                    cute.copy(
                        tma_sfa,
                        tAgSFA[(None, m_tile, 8, 0)],
                        tAsSFA[(None, 8)],
                        tma_bar_ptr=mbar_a_full + 4,
                    )
                    cute.copy(
                        tma_a,
                        tAgA_tail[(None, m_tile, 9, 0)],
                        tAsA_tail[(None, 1)],
                        tma_bar_ptr=mbar_a_full + 4,
                    )
                    cute.copy(
                        tma_sfa,
                        tAgSFA[(None, m_tile, 9, 0)],
                        tAsSFA[(None, 9)],
                        tma_bar_ptr=mbar_a_full + 4,
                    )

                    b_emit = cutlass.Int32(0)
                    _b_kw = (
                        {"cache_policy": cutlass.Int64(L2_EVICT_LAST)}
                        if self.flat_persistent
                        else (
                            {"cache_policy": cutlass.Int64(L2_EVICT_FIRST)}
                            if self.b_evict_first
                            else {}
                        )
                    )
                    for ni in range(n_count_it):
                        nt = bidy + ni * n_splits if cutlass.const_expr(strided_n) else n_start_it + ni
                        for kg in cutlass.range_constexpr(K_GROUPS):
                            skip_pre = cutlass.Int32(0)
                            if cutlass.const_expr(_pre_b > 0 and kg < _pre_b):
                                if (did_pre != 0) and (ni == 0):
                                    skip_pre = cutlass.Int32(1)
                            if skip_pre == 0:
                                cute.arch.mbarrier_wait(mbar_b_empty + b_g, b_ph)
                                if (b_emit >= 4) and (b_emit < 8):
                                    cute.arch.mbarrier_wait(mbar_a_rel + (b_emit - 4), a_rel_ph)
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        mbar_b_full + b_g, b_bytes_grp
                                    )
                                if cutlass.const_expr(cluster_m > 1):
                                    cute.copy(
                                        tma_b,
                                        tBgB[(None, nt, kg * 2, 0)],
                                        tBsB[(None, b_g * 2)],
                                        tma_bar_ptr=mbar_b_full + b_g,
                                        mcast_mask=mcast_mask,
                                        **_b_kw,
                                    )
                                    cute.copy(
                                        tma_sfb,
                                        tBgSFB[(None, nt, kg * 2, 0)],
                                        tBsSFB[(None, b_g * 2)],
                                        tma_bar_ptr=mbar_b_full + b_g,
                                        mcast_mask=mcast_mask,
                                        **_b_kw,
                                    )
                                    cute.copy(
                                        tma_b,
                                        tBgB[(None, nt, kg * 2 + 1, 0)],
                                        tBsB[(None, b_g * 2 + 1)],
                                        tma_bar_ptr=mbar_b_full + b_g,
                                        mcast_mask=mcast_mask,
                                        **_b_kw,
                                    )
                                    cute.copy(
                                        tma_sfb,
                                        tBgSFB[(None, nt, kg * 2 + 1, 0)],
                                        tBsSFB[(None, b_g * 2 + 1)],
                                        tma_bar_ptr=mbar_b_full + b_g,
                                        mcast_mask=mcast_mask,
                                        **_b_kw,
                                    )
                                else:
                                    cute.copy(
                                        tma_b,
                                        tBgB[(None, nt, kg * 2, 0)],
                                        tBsB[(None, b_g * 2)],
                                        tma_bar_ptr=mbar_b_full + b_g,
                                        **_b_kw,
                                    )
                                    cute.copy(
                                        tma_sfb,
                                        tBgSFB[(None, nt, kg * 2, 0)],
                                        tBsSFB[(None, b_g * 2)],
                                        tma_bar_ptr=mbar_b_full + b_g,
                                        **_b_kw,
                                    )
                                    cute.copy(
                                        tma_b,
                                        tBgB[(None, nt, kg * 2 + 1, 0)],
                                        tBsB[(None, b_g * 2 + 1)],
                                        tma_bar_ptr=mbar_b_full + b_g,
                                        **_b_kw,
                                    )
                                    cute.copy(
                                        tma_sfb,
                                        tBgSFB[(None, nt, kg * 2 + 1, 0)],
                                        tBsSFB[(None, b_g * 2 + 1)],
                                        tma_bar_ptr=mbar_b_full + b_g,
                                        **_b_kw,
                                    )
                            b_emit = b_emit + 1
                            b_g = (b_g + 1) & (n_bg - 1)
                            if b_g == 0:
                                b_ph = b_ph ^ 1

                    did_pre = cutlass.Int32(0)
                    if cutlass.const_expr(flat_persistent):
                        for kg_rem in cutlass.range_constexpr(K_TMEM_GROUPS):
                            if b_emit <= 4 + kg_rem:
                                cute.arch.mbarrier_wait(mbar_a_rel + kg_rem, a_rel_ph)
                    a_rel_ph = a_rel_ph ^ 1
                    if next_iter < end_iter:
                        cute.arch.mbarrier_wait(mbar_m_done + 0, m_done_ph)
                        m_done_ph = m_done_ph ^ 1
                cur_iter = next_iter
            if cutlass.const_expr(self.use_pdl and self.early_ld_mode == 2):
                griddepcontrol_launch_dependents()

        # WARP 4: MMA WARP
        elif warp == 4:
            acc_l = mma_tmem.make_fragment_C(mma_tmem.partition_shape_C((128, 128))).layout
            a_tmem_l = mma_tmem.make_fragment_A(mma_tmem.partition_shape_A((128, 128))).layout
            tCrA_tail = mma_smem.make_fragment_A(sA_tail)
            tCrB = mma_tmem.make_fragment_B(sB)

            a_full_ph = cutlass.Int32(0)
            b_g = cutlass.Int32(0)
            b_ph = cutlass.Int32(0)
            acc_st = cutlass.Int32(0)
            acc_empty_ph = cutlass.Int32(1)

            sB_base = cutlass.Int64(sB.iterator.toint())
            sB_stage_bytes = cutlass.Int64(
                cute.size_in_bytes(fp8, cute.slice_(b_smem_layout, (None, None, None, 0)))
            )

            cur_iter = t_start if cutlass.const_expr(flat_persistent) else bidx
            end_iter = t_end if cutlass.const_expr(flat_persistent) else m_tiles_total
            while cur_iter < end_iter:
                if cutlass.const_expr(flat_persistent):
                    m_pair = cur_iter // 256
                    n_off_it = cur_iter - m_pair * 256
                    n_count_it = 256 - n_off_it
                    if end_iter - cur_iter < n_count_it:
                        n_count_it = end_iter - cur_iter
                    next_iter = cur_iter + n_count_it
                else:
                    n_count_it = n_count
                    next_iter = cur_iter + gdim_x
                if n_count_it > 0:
                    a_base_g = (b_g + 4) & (n_bg - 1)
                    for kg in cutlass.range_constexpr(K_TMEM_GROUPS):
                        sg = (a_base_g + kg) & (n_bg - 1)
                        cute.arch.mbarrier_wait(mbar_a_full + kg, a_full_ph)
                        for sub_k in cutlass.range_constexpr(2):
                            kt = kg * 2 + sub_k
                            st_idx = sg * 2 + sub_k
                            tCtSFA_k = cute.make_tensor(
                                cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt), tCtSFA_layout
                            )
                            c_sfa, src_sfa, dst_sfa = _make_s2t_sf_1cta(sSFA, tCtSFA_k)
                            cute.copy(c_sfa, src_sfa[(None, None, None, None, kt)], dst_sfa)
                            desc_base = (
                                ((sB_base + cutlass.Int64(st_idx) * sB_stage_bytes) >> 4) & 0x7FFF
                            ) | cutlass.Int64(DESC_K_SW128)
                            with cute.arch.elect_one():
                                for sub in cutlass.range_constexpr(4):
                                    dst = cutlass.inttoptr(
                                        tb + 256 + kt * 32 + sub * 8, 6, cutlass.Uint32
                                    )
                                    prims.tcgen05_cp(
                                        prims.Tcgen05CpShape.SHAPE_128X256B, dst, desc_base + sub * 2
                                    )
                        with cute.arch.elect_one():
                            if cutlass.const_expr(cluster_m > 1):
                                tcgen05.commit(mbar_a_rel + kg, mcast_mask, CtaGroup.ONE)
                            else:
                                tcgen05.commit(mbar_a_rel + kg, None, CtaGroup.ONE)

                    cute.arch.mbarrier_wait(mbar_a_full + 4, a_full_ph)
                    for sub_k in cutlass.range_constexpr(2):
                        kt = 8 + sub_k
                        tCtSFA_k = cute.make_tensor(
                            cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt), tCtSFA_layout
                        )
                        c_sfa, src_sfa, dst_sfa = _make_s2t_sf_1cta(sSFA, tCtSFA_k)
                        cute.copy(c_sfa, src_sfa[(None, None, None, None, kt)], dst_sfa)
                    a_full_ph = a_full_ph ^ 1

                    for ni in range(n_count_it):
                        cute.arch.mbarrier_wait(mbar_acc_empty + acc_st, acc_empty_ph)
                        tCtAcc = cute.make_tensor(tmem_f32 + acc_st * 128, acc_l)

                        for kg in cutlass.range_constexpr(K_TMEM_GROUPS):
                            cute.arch.mbarrier_wait(mbar_b_full + b_g, b_ph)
                            for sub_k in cutlass.range_constexpr(2):
                                kt = kg * 2 + sub_k
                                st_idx = b_g * 2 + sub_k
                                tCtSFA_k = cute.make_tensor(
                                    cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt),
                                    tCtSFA_layout,
                                )
                                tCtSFB_cur = cute.make_tensor(
                                    cute.recast_ptr(tmem_f32 + 552 + sub_k * 4, dtype=sf_dt),
                                    tCtSFB_layout,
                                )
                                c_sfb, src_sfb, dst_sfb = _make_s2t_sf_1cta(sSFB, tCtSFB_cur)
                                cute.copy(c_sfb, src_sfb[(None, None, None, None, st_idx)], dst_sfb)
                                tCtA_k = cute.make_tensor(
                                    cute.recast_ptr(tmem_f32 + 256 + kt * 32, dtype=fp8), a_tmem_l
                                )
                                for kb in cutlass.range_constexpr(2):
                                    mma_tmem.set(tcgen05.Field.ACCUMULATE, (kt != 0) or (kb != 0))
                                    cute.gemm(
                                        mma_tmem,
                                        tCtAcc,
                                        [tCtA_k[(None, None, kb)], tCtSFA_k[(None, None, kb)]],
                                        [
                                            tCrB[(None, None, kb, st_idx)],
                                            tCtSFB_cur[(None, None, kb)],
                                        ],
                                        tCtAcc,
                                    )
                            with cute.arch.elect_one():
                                if cutlass.const_expr(cluster_m > 1):
                                    tcgen05.commit(mbar_b_empty + b_g, mcast_mask, CtaGroup.ONE)
                                else:
                                    tcgen05.commit(mbar_b_empty + b_g, None, CtaGroup.ONE)
                            b_g = (b_g + 1) & (n_bg - 1)
                            if b_g == 0:
                                b_ph = b_ph ^ 1

                        cute.arch.mbarrier_wait(mbar_b_full + b_g, b_ph)
                        for sub_k in cutlass.range_constexpr(2):
                            kt = 8 + sub_k
                            st_idx = b_g * 2 + sub_k
                            tCtSFA_k = cute.make_tensor(
                                cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt), tCtSFA_layout
                            )
                            tCtSFB_cur = cute.make_tensor(
                                cute.recast_ptr(tmem_f32 + 552 + sub_k * 4, dtype=sf_dt),
                                tCtSFB_layout,
                            )
                            c_sfb, src_sfb, dst_sfb = _make_s2t_sf_1cta(sSFB, tCtSFB_cur)
                            cute.copy(c_sfb, src_sfb[(None, None, None, None, st_idx)], dst_sfb)
                            for kb in cutlass.range_constexpr(2):
                                mma_smem.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    mma_smem,
                                    tCtAcc,
                                    [tCrA_tail[(None, None, kb, sub_k)], tCtSFA_k[(None, None, kb)]],
                                    [tCrB[(None, None, kb, st_idx)], tCtSFB_cur[(None, None, kb)]],
                                    tCtAcc,
                                )
                        with cute.arch.elect_one():
                            if cutlass.const_expr(cluster_m > 1):
                                tcgen05.commit(mbar_b_empty + b_g, mcast_mask, CtaGroup.ONE)
                            else:
                                tcgen05.commit(mbar_b_empty + b_g, None, CtaGroup.ONE)
                            tcgen05.commit(mbar_acc_full + acc_st, None, CtaGroup.ONE)
                        b_g = (b_g + 1) & (n_bg - 1)
                        if b_g == 0:
                            b_ph = b_ph ^ 1
                        acc_st = acc_st ^ 1
                        if acc_st == 0:
                            acc_empty_ph = acc_empty_ph ^ 1

                    if next_iter < end_iter:
                        with cute.arch.elect_one():
                            if cutlass.const_expr(cluster_m > 1):
                                tcgen05.commit(mbar_m_done + 0, mcast_mask, CtaGroup.ONE)
                            else:
                                tcgen05.commit(mbar_m_done + 0, None, CtaGroup.ONE)
                cur_iter = next_iter

        # WARPS 0..3: EPILOGUE + ONCE-PER-M-BLOCK RoPE
        else:
            epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            c_pipe = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            )
            tAcc0_2d = cute.make_tensor(tmem_f32, cute.make_layout((128, 128), stride=(65536, 1)))
            acc_epi_0 = cute.flat_divide(tAcc0_2d, (128, 64))
            ld_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), cutlass.Float32
            )
            t_copy = tcgen05.make_tmem_copy(ld_atom, acc_epi_0[(None, None, 0, 0)])
            thr_ld = t_copy.get_slice(tidx)
            id_epi = cute.flat_divide(cute.make_identity_tensor((128, 128)), (128, 64))
            tTR_g = thr_ld.partition_D(id_epi[(None, None, 0, 0)])
            rAcc = cute.make_rmem_tensor(tTR_g.shape, cutlass.Float32)
            r2s_atom = sm100_utils.get_smem_store_op(
                utils.LayoutEnum.ROW_MAJOR, fp8, cutlass.Float32, t_copy
            )
            tiled_r2s = cute.make_tiled_copy_D(r2s_atom, t_copy)
            thr_r2s = tiled_r2s.get_slice(tidx)
            tRS_sC = thr_r2s.partition_D(sC)
            rQ = cute.make_rmem_tensor(tTR_g.shape, cutlass.BFloat16)
            rC = cute.make_rmem_tensor(tTR_g.shape, fp8)
            tRS_rC = tiled_r2s.retile(rC)
            tRS_rQ = tiled_r2s.retile(rQ)
            tRS_rAcc = tiled_r2s.retile(rAcc)
            packed = cute.recast_tensor(
                cute.make_tensor(rQ.iterator, cute.make_layout(64)), cutlass.Uint32
            )
            rope = cute.make_rmem_tensor((16, 4), cutlass.Float32)

            acc_st = cutlass.Int32(0)
            acc_full_ph = cutlass.Int32(0)
            c_idx = cutlass.Int32(0)

            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
            cur_iter = t_start if cutlass.const_expr(flat_persistent) else bidx
            end_iter = t_end if cutlass.const_expr(flat_persistent) else m_tiles_total
            while cur_iter < end_iter:
                if cutlass.const_expr(flat_persistent):
                    m_pair = cur_iter // 256
                    m_tile = m_pair * cluster_m + cta_rank_in_cluster
                    n_start_it = cur_iter - m_pair * 256
                    n_count_it = 256 - n_start_it
                    if end_iter - cur_iter < n_count_it:
                        n_count_it = end_iter - cur_iter
                    next_iter = cur_iter + n_count_it
                else:
                    m_tile = cur_iter
                    n_start_it = n_start
                    n_count_it = n_count
                    next_iter = cur_iter + gdim_x
                if n_count_it > 0:
                    row = m_tile * 128 + tidx
                    safe_row = row
                    if row >= m_rows:
                        safe_row = m_rows - 1
                    if row < m_rows:
                        _load_rope_transposed_v4(rope, cos_sin, safe_row, m_rows)

                    for ni in range(n_count_it):
                        nt = bidy + ni * n_splits if cutlass.const_expr(strided_n) else n_start_it + ni
                        cute.arch.mbarrier_wait(mbar_acc_full + acc_st, acc_full_ph)
                        tAcc_cur_2d = cute.make_tensor(
                            tmem_f32 + acc_st * 128, cute.make_layout((128, 128), stride=(65536, 1))
                        )
                        tCtAcc_epi = cute.flat_divide(tAcc_cur_2d, (128, 64))
                        tTR_tAcc = thr_ld.partition_S(tCtAcc_epi)
                        for sub_n in range(2):
                            cute.copy(t_copy, tTR_tAcc[(None, None, None, 0, sub_n)], rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            if sub_n == 1:
                                epi_bar.arrive_and_wait()
                                if warp == 0:
                                    with cute.arch.elect_one():
                                        cute.arch.mbarrier_arrive(mbar_acc_empty + acc_st)
                            tRS_rQ.store(tRS_rAcc.load().to(cutlass.BFloat16))
                            if ((nt & 3) == 3) and (sub_n == 1):
                                for pair in cutlass.range_constexpr(32):
                                    c = pair
                                    s = pair + 32
                                    packed[pair] = _rope_bf16x2(
                                        packed[pair], rope[c // 4, c % 4], rope[s // 4, s % 4]
                                    )
                            tRS_rC.store(tRS_rQ.load().to(fp8))
                            c_buf = c_idx % self.num_c_stages
                            if sub_n == 0:
                                epi_bar.arrive_and_wait()
                            cute.copy(tiled_r2s, tRS_rC, tRS_sC[(None, None, None, c_buf)])
                            cute.arch.fence_proxy("async.shared", space="cta")
                            epi_bar.arrive_and_wait()
                            if warp == 0:
                                if cutlass.const_expr(flat_persistent):
                                    cute.copy(
                                        tma_c,
                                        bSG_sC[(None, c_buf)],
                                        bSG_gC[(None, m_tile, nt * 2 + sub_n)],
                                        cache_policy=cutlass.Int64(L2_EVICT_FIRST),
                                    )
                                else:
                                    cute.copy(
                                        tma_c,
                                        bSG_sC[(None, c_buf)],
                                        bSG_gC[(None, m_tile, nt * 2 + sub_n)],
                                    )
                                c_pipe.producer_commit()
                                c_pipe.producer_acquire()
                            c_idx = c_idx + 1
                        acc_st = acc_st ^ 1
                        if acc_st == 0:
                            acc_full_ph = acc_full_ph ^ 1
                cur_iter = next_iter
            c_pipe.producer_tail()
            if cutlass.const_expr(self.use_pdl and self.early_ld_mode == 1):
                griddepcontrol_launch_dependents()

        cute.arch.sync_threads()
        if cutlass.const_expr(cluster_m > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        tmem.free(tmem_f32)

    @cute.jit
    def launch_wrapper(
        self,
        m: cutlass.Int32,
        n: cutlass.Constexpr,
        k: cutlass.Constexpr,
        pA: cute.Pointer,
        pB: cute.Pointer,
        pSFA: cute.Pointer,
        pSFB: cute.Pointer,
        pC: cute.Pointer,
        pRope: cute.Pointer,
        grid_m: cutlass.Int32,
        n_splits: cutlass.Int32,
        base_n: cutlass.Int32,
        rem_n: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        fp8 = cutlass.Float8E4M3FN
        sf_dt = cutlass.Float8E8M0FNU
        tiler = (128, 128, 128)
        mA = cute.make_tensor(pA, cute.make_layout((m, k, 1), stride=(k, 1, 0)))
        mB = cute.make_tensor(pB, cute.make_layout((n, k, 1), stride=(k, 1, 0)))
        mSFA = cute.make_tensor(pSFA, blockscaled_utils.tile_atom_to_shape_SF((m, k, 1), 32))
        mSFB = cute.make_tensor(pSFB, blockscaled_utils.tile_atom_to_shape_SF((n, k, 1), 32))
        mC = cute.make_tensor(pC, cute.make_layout((m, n), stride=(n, 1)))
        rope_table = cute.make_tensor(pRope, cute.make_layout((16, m, 4), stride=(4 * m, 4, 1)))

        mma_tmem = sm107_utils.make_blockscaled_trivial_tiled_mma(
            fp8,
            fp8,
            OperandMajorMode.K,
            OperandMajorMode.K,
            sf_dt,
            32,
            CtaGroup.ONE,
            (128, 128, 64),
            a_source=OperandSource.TMEM,
        )
        mma_smem = sm107_utils.make_blockscaled_trivial_tiled_mma(
            fp8,
            fp8,
            OperandMajorMode.K,
            OperandMajorMode.K,
            sf_dt,
            32,
            CtaGroup.ONE,
            (128, 128, 64),
            a_source=OperandSource.SMEM,
        )
        a_tail_layout = sm100_utils.make_smem_layout_a(mma_smem, tiler, fp8, 2)
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(mma_smem, tiler, 32, K_TILES)
        b_smem_layout = sm100_utils.make_smem_layout_b(mma_smem, tiler, fp8, self.num_b_stages)
        sfb_smem_layout = blockscaled_utils.make_smem_layout_sfb(
            mma_smem, tiler, 32, self.num_b_stages
        )
        c_smem_layout = sm100_utils.make_smem_layout_epi(
            fp8, utils.LayoutEnum.ROW_MAJOR, (128, 64), self.num_c_stages
        )

        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            mma_smem, tiler, 32, cute.slice_(sfa_layout, (None, None, None, 0))
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            mma_smem, tiler, 32, cute.slice_(sfb_smem_layout, (None, None, None, 0))
        )

        a_sl = cute.slice_(a_tail_layout, (None, None, None, 0))
        sfa_sl = cute.slice_(sfa_layout, (None, None, None, 0))
        b_sl = cute.slice_(b_smem_layout, (None, None, None, 0))
        sfb_sl = cute.slice_(sfb_smem_layout, (None, None, None, 0))
        c_sl = cute.slice_(c_smem_layout, (None, None, 0))

        cl1 = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma_smem.thr_id.shape,))
        clM = cute.tiled_divide(cute.make_layout((self.cluster_m, 1, 1)), (mma_smem.thr_id.shape,))
        b_op = (
            cpasync.CopyBulkTensorTileG2SMulticastOp(CtaGroup.ONE)
            if self.cluster_m > 1
            else cpasync.CopyBulkTensorTileG2SOp(CtaGroup.ONE)
        )

        tma_a, tma_mA = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(CtaGroup.ONE), mA, a_sl, tiler, mma_smem, cl1.shape
        )
        tma_sfa, tma_mSFA = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(CtaGroup.ONE),
            mSFA,
            sfa_sl,
            tiler,
            mma_smem,
            cl1.shape,
            internal_type=cutlass.Int16,
        )
        tma_b, tma_mB = cute.nvgpu.make_tiled_tma_atom_B(b_op, mB, b_sl, tiler, mma_smem, clM.shape)
        tma_sfb, tma_mSFB = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mSFB, sfb_sl, tiler, mma_smem, clM.shape, internal_type=cutlass.Int16
        )
        tma_c, tma_mC = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mC, c_sl, (128, 64)
        )

        m_tiles_total = (m + 127) // 128

        _launch_kw = {"use_pdl": True} if self.use_pdl else {}
        self.kernel(
            mma_tmem,
            mma_smem,
            tma_a,
            tma_mA,
            tma_b,
            tma_mB,
            tma_sfa,
            tma_mSFA,
            tma_sfb,
            tma_mSFB,
            tma_c,
            tma_mC,
            rope_table,
            m,
            m_tiles_total,
            n_splits,
            base_n,
            rem_n,
            a_tail_layout,
            sfa_layout,
            b_smem_layout,
            sfb_smem_layout,
            c_smem_layout,
            tCtSFA_layout,
            tCtSFB_layout,
            self.cluster_m,
            self.strided_n,
            self.flat_persistent,
        ).launch(
            grid=(grid_m, n_splits, 1),
            block=(192, 1, 1),
            cluster=(self.cluster_m, 1, 1),
            stream=stream,
            **_launch_kw,
        )


_COMPILED_V5: dict[tuple[int, int, bool, bool, bool, int, int, bool], object] = {}


@cache
def _max_active_clusters_for_cm(device_idx: int, cm: int) -> int:
    _ = device_idx
    return cutlass.utils.HardwareInfo().get_max_active_clusters(cm)


def select_qb_tmem_a_v5_grid(
    m: int,
    device_idx: int,
    flat_persistent: bool = False,
    max_clusters: int | None = None,
) -> tuple[int, int, int, bool]:
    """Select SM107 ``(cluster_m, grid_m, n_splits, strided_n)`` respecting hw cluster caps."""
    m_tiles = (m + 127) // 128
    n_tiles = _QB_N // 128  # 256

    if m >= 4096:
        cm = 2 if (m_tiles % 2 == 0) else 1
        max_cl = _max_active_clusters_for_cm(device_idx, cm)
        if max_clusters is not None and max_clusters > 0:
            max_cl = min(max_cl, max_clusters)
        if flat_persistent:
            total_cl_tiles = (m_tiles // cm) * n_tiles
            n_cl = max(1, min(max_cl, total_cl_tiles))
            return cm, n_cl * cm, 1, False
        max_ctas = max_cl * cm
        ns = 4
        gm = max(cm, min(m_tiles, ((max_ctas // ns) // cm) * cm))
        return cm, gm, ns, False

    if m_tiles == 12:
        cm = 4
        max_cl = _max_active_clusters_for_cm(device_idx, cm)
        if max_clusters is not None and max_clusters > 0:
            max_cl = min(max_cl, max_clusters)
        gm = 12
        ns = min(12, max(1, (max_cl * cm) // gm))
        return cm, gm, ns, False

    cm = 2 if (m_tiles % 2 == 0) else 1
    max_cl = _max_active_clusters_for_cm(device_idx, cm)
    if max_clusters is not None and max_clusters > 0:
        max_cl = min(max_cl, max_clusters)
    max_ctas = max_cl * cm
    gm = max(cm, min(m_tiles, (max_ctas // cm) * cm))
    ns = max(1, min(128, min(n_tiles, max_ctas // gm)))
    return cm, gm, ns, (m_tiles == 8)


def qb_tmem_a_v5_compiled(
    device_idx: int,
    cm: int,
    strided_n: bool,
    flat_persistent: bool = False,
    use_pdl: bool = False,
    pdl_preload_b: int = 0,
    early_ld_mode: int = 0,
    b_evict_first: bool = False,
) -> bool:
    return (
        device_idx,
        cm,
        strided_n,
        bool(flat_persistent),
        bool(use_pdl),
        int(pdl_preload_b) if use_pdl else 0,
        int(early_ld_mode) if use_pdl else 0,
        bool(b_evict_first),
    ) in _COMPILED_V5


def run_qb_tmem_a_v5(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    rope_rows: torch.Tensor,
    quant_q: torch.Tensor,
    *,
    flat_persistent: bool | None = None,
    max_clusters: int | None = None,
    use_pdl: bool = False,
    pdl_preload_b: int = 0,
    early_ld_mode: int = 0,
    b_evict_first: bool = False,
) -> bool:
    """Compile (outside graph capture) and launch ``Sm107QbTmemAV5Kernel`` on the current stream."""
    m = activation.shape[0]
    dev_idx = activation.device.index
    use_flat = (m >= 4096) if flat_persistent is None else (bool(flat_persistent) and m >= 4096)
    cm, grid_m, n_splits, strided_n = select_qb_tmem_a_v5_grid(
        m, dev_idx, flat_persistent=use_flat, max_clusters=max_clusters
    )
    eff_pdl = bool(use_pdl)
    eff_pre = int(pdl_preload_b) if eff_pdl else 0
    eff_eld = int(early_ld_mode) if eff_pdl else 0
    eff_ev = bool(b_evict_first)
    key = (dev_idx, cm, strided_n, use_flat, eff_pdl, eff_pre, eff_eld, eff_ev)
    if key not in _COMPILED_V5:
        if torch.cuda.is_current_stream_capturing():
            return False
        kern = Sm107QbTmemAV5Kernel(
            cluster_m=cm,
            num_b_groups=8,
            num_c_stages=2,
            strided_n=strided_n,
            flat_persistent=use_flat,
            use_pdl=eff_pdl,
            pdl_preload_b=eff_pre,
            early_ld_mode=eff_eld,
            b_evict_first=eff_ev,
        )
        _COMPILED_V5[key] = cute.compile(
            kern.launch_wrapper,
            cutlass.Int32(m),
            _QB_N,
            _QB_K,
            make_ptr(cutlass.Float8E4M3FN, activation.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float8E4M3FN, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float8E8M0FNU, activation_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float8E8M0FNU, weight_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float8E4M3FN, quant_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, rope_rows.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            cutlass.Int32(grid_m),
            cutlass.Int32(n_splits),
            cutlass.Int32((_QB_N // 128) // n_splits),
            cutlass.Int32((_QB_N // 128) % n_splits),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--opt-level 2 --enable-tvm-ffi",
        )

    n_tiles = _QB_N // 128
    base_n = n_tiles // n_splits
    rem_n = n_tiles - base_n * n_splits
    stream = cuda.CUstream(torch.cuda.current_stream(activation.device).cuda_stream)
    _COMPILED_V5[key](
        m,
        activation.data_ptr(),
        weight.data_ptr(),
        activation_scale.data_ptr(),
        weight_scale.data_ptr(),
        quant_q.data_ptr(),
        rope_rows.data_ptr(),
        grid_m,
        n_splits,
        base_n,
        rem_n,
        stream,
    )
    return True
