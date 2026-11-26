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
"""SM107 grouped MXFP8 GEMMs with B reuse whose epilogue writes the BF16 result as token-major MXFP8 (E4M3 values,
UE8M0 scales per 32 columns in the CUTLASS 128x4 layout), through shared memory and TMA / bulk stores."""

from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.rubin_helpers as sm107_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05.mma import CollectorOp
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils.gemm.sm100 import (
    epilogue_smem_copy_and_partition,
    epilogue_tmem_copy_and_partition,
    transform_partitioned_tensor_layout,
)

from .dense_blockscaled_gemm_persistent import (
    Sm107BlockScaledPersistentDenseGemmMixedClustersKernel,
)
from .dense_blockscaled_gemm_swiglu import _asm

# UE8M0 bytes of one 128-row half of a tile: two 512-byte 128x4 atoms (256 columns).
_SCALE_HALF_BYTES = 1024
_SCALE_STAGE_BYTES = 2 * _SCALE_HALF_BYTES


@dsl_user_op
def _st_shared_b32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [cutlass.Int32(addr), cutlass.Uint32(value)],
        "st.shared.b32 [$0], $1;",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _bulk_store(dst, src, *, loc=None, ip=None):
    _asm(
        None,
        [cutlass.Int64(dst), cutlass.Int32(src)],
        f"cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], {_SCALE_HALF_BYTES};",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _abs_max_pairs(a, b, *, loc=None, ip=None) -> cutlass.Uint32:
    """Per lane, the larger magnitude of two BF16 pairs (sign bits meaningless)."""
    return cutlass.Uint32(
        _asm(
            T.i32(),
            [cutlass.Uint32(a), cutlass.Uint32(b)],
            "max.xorsign.abs.bf16x2 $0, $1, $2;",
            "=r,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _e4m3x4(w0, w1, scale, *, loc=None, ip=None) -> cutlass.Uint32:
    """Four E4M3 bytes of two BF16 pairs times the BF16 pair ``scale``, in element order. A power-of-two scale
    keeps the products exact, so this matches rounding FP32 products to BF16 and then to E4M3."""
    text = (
        "{\n\t.reg .b32 a, b;\n\t.reg .b16 h0, h1;\n\t"
        "mul.rn.bf16x2 a, $1, $3;\n\tmul.rn.bf16x2 b, $2, $3;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h0, a;\n\tcvt.rn.satfinite.e4m3x2.bf16x2 h1, b;\n\t"
        "mov.b32 $0, {h0, h1};\n\t}"
    )
    operands = [cutlass.Uint32(w0), cutlass.Uint32(w1), cutlass.Uint32(scale)]
    return cutlass.Uint32(_asm(T.i32(), operands, text, "=r,r,r,r", False, loc, ip))


def _f32_of_bits(bits) -> cutlass.Float32:
    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, bits.ir_value()))


def _abs_max(words) -> cutlass.Float32:
    """Largest magnitude of the BF16 pairs ``words``, as FP32."""
    level = list(words)
    while len(level) > 1:
        level = [_abs_max_pairs(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    pair = level[0] & cutlass.Uint32(0x7FFF7FFF)
    halves = cute.arch.fmax(
        _f32_of_bits(pair << cutlass.Uint32(16)), _f32_of_bits(pair & cutlass.Uint32(0xFFFF0000))
    )
    # An all-NaN block yields 0, as a NaN-quiet maximum from 0 does.
    return cute.arch.fmax(halves, cutlass.Float32(0.0))


class Sm107BlockScaledMxfp8OutGemmKernel(Sm107BlockScaledPersistentDenseGemmMixedClustersKernel):
    """Mixed-cluster SM107 MXFP8 GEMMs ``a[l] @ b[l].T`` on 512x256 B-reuse tiles writing E4M3 ``[M, L * N]`` and
    128x4 UE8M0 scales, bit for bit ``Sm100BlockScaledPersistentDenseGemmKernel(mxfp8_out=True)``'s output."""

    def __init__(
        self,
        preferred_cluster_shape_mn: Tuple[int, int] = (4, 2),
        fallback_cluster_shape_mn: Tuple[int, int] = (2, 1),
        raster_order: str = "n",
    ):
        super().__init__(
            32,
            (256, 256, 64),
            (512, 256, 128),
            preferred_cluster_shape_mn,
            fallback_cluster_shape_mn,
            0,
            raster_order=raster_order,
            scheduler_type=utils.StaticPersistentTileScheduler,
        )

    def _compute_stages(
        self,
        tiled_mma,
        mma_tiler_mnk,
        a_dtype,
        b_dtype,
        epi_tile,
        c_dtype,
        c_layout,
        sf_dtype,
        sf_vec_size,
        smem_capacity,
        occupancy,
        with_breuse,
    ):
        # The scale staging rides behind the C stages.
        return super()._compute_stages(
            tiled_mma,
            mma_tiler_mnk,
            a_dtype,
            b_dtype,
            epi_tile,
            c_dtype,
            c_layout,
            sf_dtype,
            sf_vec_size,
            smem_capacity - _SCALE_STAGE_BYTES,
            occupancy,
            with_breuse,
        )

    def _setup_attributes(self):
        super()._setup_attributes()
        if self.cta_tile_shape_mnk[:2] != (256, 256) or self.epi_tile_n != 32:
            raise ValueError("The MXFP8 epilogue takes 256x256 CTA tiles in 128x32 subtiles")
        # Stores leave in groups of two C stages; the scale staging is rewritten after seven such groups.
        if not 2 <= self.num_c_stage <= 14:
            raise ValueError("The MXFP8 epilogue needs 2 to 14 C stages")

    @cute.jit
    def wrapper_grouped(
        self,
        m: cutlass.Int64,
        n: cutlass.Constexpr,
        k: cutlass.Constexpr,
        groups: cutlass.Constexpr,
        a: cute.Pointer,
        b: cute.Pointer,
        sa: cute.Pointer,
        sb: cute.Pointer,
        c: cute.Pointer,
        c_scale: cute.Pointer,
        alpha: cute.Tensor,
        preferred_max_active_clusters: cutlass.Constexpr,
        fallback_max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """``a`` E4M3 ``[groups, m, k]``, ``b`` E4M3 ``[groups, n, k]``, each with 128x4 UE8M0 scales per group;
        ``c`` E4M3 ``[m, groups * n]`` and ``c_scale`` its 128x4 UE8M0 scales."""
        self(
            a,
            b,
            sa,
            sb,
            c,
            c_scale,
            (cutlass.Int32(m), n, k, groups),
            preferred_max_active_clusters,
            fallback_max_active_clusters,
            stream,
            alpha,
        )

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        c_scale_ptr: cute.Pointer,
        problem_mnkl: Tuple,
        preferred_max_active_clusters: cutlass.Constexpr,
        fallback_max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        alpha: cute.Tensor,
    ):
        self.a_dtype = a_ptr.value_type
        self.b_dtype = b_ptr.value_type
        self.sf_dtype = sfa_ptr.value_type
        self.c_dtype = c_ptr.value_type
        self.a_major_mode, self.b_major_mode, self.c_layout = (
            OperandMajorMode.K,
            OperandMajorMode.K,
            utils.LayoutEnum.ROW_MAJOR,
        )
        m, n, k, l = problem_mnkl  # noqa: E741
        self.out_n, self.out_groups = n, l

        self._setup_attributes()

        a_tensor = cute.make_tensor(a_ptr, cute.make_ordered_layout((m, k, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(b_ptr, cute.make_ordered_layout((n, k, l), order=(1, 0, 2)))
        # Rows are tokens holding every group's columns side by side.
        c_tensor = cute.make_tensor(c_ptr, cute.make_layout((m, n, l), stride=(l * n, 1, n)))
        sfa_tensor = cute.make_tensor(
            sfa_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, self.sf_vec_size)
        )
        sfb_tensor = cute.make_tensor(
            sfb_ptr, blockscaled_utils.tile_atom_to_shape_SF(b_tensor.shape, self.sf_vec_size)
        )

        tiled_mmas = []
        for b_collector in (CollectorOp.DISCARD, CollectorOp.FILL, CollectorOp.LASTUSE):
            mma = sm107_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.sf_dtype,
                self.sf_vec_size,
                self.cta_group,
                self.mma_inst_shape,
                a_collector_op=CollectorOp.DISCARD,
                b_collector_op=b_collector,
                atom_layout_mnk=(1, 1, 1),
                permutation_mnk=self._get_mma_permutation_mnk(),
            )
            mma.set(tcgen05.Field.NEGATE_A, False)
            mma.set(tcgen05.Field.NEGATE_B, False)
            tiled_mmas.append(mma)
        tiled_mma, tiled_mma_bkeep, tiled_mma_breuse = tiled_mmas
        tiled_mma_sfb = sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_sfb,
            a_collector_op=CollectorOp.DISCARD,
            b_collector_op=CollectorOp.DISCARD,
        )
        tiled_mma_sfb.set(tcgen05.Field.NEGATE_A, False)
        tiled_mma_sfb.set(tcgen05.Field.NEGATE_B, False)
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        sfb_smem_layout = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        atoms = []
        for cluster_mn, layout_vmnk, layout_sfb_vmnk in (
            (
                self.preferred_cluster_shape_mn,
                self.preferred_cluster_layout_vmnk,
                self.preferred_cluster_layout_sfb_vmnk,
            ),
            (
                self.fallback_cluster_shape_mn,
                self.fallback_cluster_layout_vmnk,
                self.fallback_cluster_layout_sfb_vmnk,
            ),
        ):
            atom_a = cute.nvgpu.make_tiled_tma_atom_A(
                sm100_utils.cluster_shape_to_tma_atom_A(cluster_mn, tiled_mma.thr_id),
                a_tensor,
                a_smem_layout,
                self.mma_tiler,
                tiled_mma,
                layout_vmnk.shape,
            )
            atom_b = cute.nvgpu.make_tiled_tma_atom_B(
                sm100_utils.cluster_shape_to_tma_atom_B(cluster_mn, tiled_mma.thr_id),
                b_tensor,
                b_smem_layout,
                self.mma_tiler,
                tiled_mma,
                layout_vmnk.shape,
            )
            atom_sfa = cute.nvgpu.make_tiled_tma_atom_A(
                sm100_utils.cluster_shape_to_tma_atom_A(cluster_mn, tiled_mma.thr_id),
                sfa_tensor,
                sfa_smem_layout,
                self.mma_tiler,
                tiled_mma,
                layout_vmnk.shape,
                internal_type=cutlass.Int16,
            )
            atom_sfb = cute.nvgpu.make_tiled_tma_atom_B(
                sm100_utils.cluster_shape_to_tma_atom_SFB(cluster_mn, tiled_mma.thr_id),
                sfb_tensor,
                sfb_smem_layout,
                self.mma_tiler_sfb,
                tiled_mma_sfb,
                layout_sfb_vmnk.shape,
                internal_type=cutlass.Int16,
            )
            atoms.append((atom_a, atom_b, atom_sfa, atom_sfb))
        (
            (tma_atom_a, tma_tensor_a),
            (tma_atom_b, tma_tensor_b),
            (tma_atom_sfa, tma_tensor_sfa),
            (tma_atom_sfb, tma_tensor_sfb),
        ) = atoms[0]
        (
            (tma_atom_a_fallback, tma_tensor_a_fallback),
            (tma_atom_b_fallback, tma_tensor_b_fallback),
            (tma_atom_sfa_fallback, tma_tensor_sfa_fallback),
            (tma_atom_sfb_fallback, tma_tensor_sfb_fallback),
        ) = atoms[1]
        self.num_tma_load_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_layout)
            + cute.size_in_bytes(self.b_dtype, b_smem_layout)
            + cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
            + cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        ) * atom_thr_size

        epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), c_tensor, epi_smem_layout, self.epi_tile
        )

        (
            self.tile_sched_params,
            self.fallback_tile_sched_params,
            grid,
        ) = self._compute_mixed_cluster_grid(
            c_tensor,
            self.cta_tile_shape_mnk,
            self.preferred_cluster_shape_mn,
            self.fallback_cluster_shape_mn,
            preferred_max_active_clusters,
            fallback_max_active_clusters,
        )

        self.buffer_align_bytes = 1024
        self.c_stage_bytes = cute.cosize(self.c_smem_layout_staged.outer)

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_clc_stage * 2]
            clc_response: cute.struct.MemRange[cutlass.Int32, self.num_clc_response_bytes // 4]
            # The E4M3 subtile stages, then the tile's scale staging.
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype,
                    self.c_stage_bytes + _SCALE_STAGE_BYTES,
                ],
                self.buffer_align_bytes,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        self.mxfp8_out_kernel(
            tiled_mma,
            tiled_mma_bkeep,
            tiled_mma_breuse,
            tiled_mma_sfb,
            (tma_atom_a, tma_atom_a_fallback),
            (tma_tensor_a, tma_tensor_a_fallback),
            (tma_atom_b, tma_atom_b_fallback),
            (tma_tensor_b, tma_tensor_b_fallback),
            (tma_atom_sfa, tma_atom_sfa_fallback),
            (tma_tensor_sfa, tma_tensor_sfa_fallback),
            (tma_atom_sfb, tma_atom_sfb_fallback),
            (tma_tensor_sfb, tma_tensor_sfb_fallback),
            tma_atom_c,
            tma_tensor_c,
            (self.preferred_cluster_layout_vmnk, self.fallback_cluster_layout_vmnk),
            (self.preferred_cluster_layout_sfb_vmnk, self.fallback_cluster_layout_sfb_vmnk),
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.tCtSFA_layout,
            self.tCtSFB_layout,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
            self.fallback_tile_sched_params,
            alpha,
            c_scale_ptr,
            m,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.preferred_cluster_shape_mn, 1),
            fallback_cluster=(*self.fallback_cluster_shape_mn, 1),
            stream=stream,
            min_blocks_per_mp=1,
            smem_merge_branch_allocs=True,
        )

    @cute.kernel
    def mxfp8_out_kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_bkeep: cute.TiledMma,
        tiled_mma_breuse: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: Tuple[cute.CopyAtom, cute.CopyAtom],
        mA_mkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_b: Tuple[cute.CopyAtom, cute.CopyAtom],
        mB_nkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_sfa: Tuple[cute.CopyAtom, cute.CopyAtom],
        mSFA_mkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_sfb: Tuple[cute.CopyAtom, cute.CopyAtom],
        mSFB_nkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: Tuple[cute.Layout, cute.Layout],
        cluster_layout_sfb_vmnk: Tuple[cute.Layout, cute.Layout],
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        tile_sched_params,
        fallback_tile_sched_params,
        alpha: cute.Tensor,
        c_scale_ptr: cute.Pointer,
        m_rows: cutlass.Int32,
    ):
        cbdim_x, cbdim_y, cbdim_z = cute.arch.block_in_cluster_dim()
        is_preferred_cluster = (
            cbdim_x == self.preferred_cluster_shape_mn[0]
            and cbdim_y == self.preferred_cluster_shape_mn[1]
            and cbdim_z == 1
        )
        epilogue_args = (c_scale_ptr, m_rows, alpha)
        if is_preferred_cluster:
            self.kernel_impl(
                tiled_mma,
                tiled_mma_bkeep,
                tiled_mma_breuse,
                tiled_mma_sfb,
                tma_atom_a[0],
                mA_mkl[0],
                tma_atom_b[0],
                mB_nkl[0],
                tma_atom_sfa[0],
                mSFA_mkl[0],
                tma_atom_sfb[0],
                mSFB_nkl[0],
                tma_atom_c,
                mC_mnl,
                cluster_layout_vmnk[0],
                cluster_layout_sfb_vmnk[0],
                a_smem_layout_staged,
                b_smem_layout_staged,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                tCtSFA_layout,
                tCtSFB_layout,
                c_smem_layout_staged,
                epi_tile,
                tile_sched_params,
                lambda x: x,
                self.preferred_cluster_shape_mn,
                self.num_preferred_mcast_ctas_a + self.num_preferred_mcast_ctas_b - 1,
                self.is_preferred_a_mcast,
                self.is_preferred_b_mcast,
                alpha,
                epilogue_args,
            )
        else:
            self.kernel_impl(
                tiled_mma,
                tiled_mma_bkeep,
                tiled_mma_breuse,
                tiled_mma_sfb,
                tma_atom_a[1],
                mA_mkl[1],
                tma_atom_b[1],
                mB_nkl[1],
                tma_atom_sfa[1],
                mSFA_mkl[1],
                tma_atom_sfb[1],
                mSFB_nkl[1],
                tma_atom_c,
                mC_mnl,
                cluster_layout_vmnk[1],
                cluster_layout_sfb_vmnk[1],
                a_smem_layout_staged,
                b_smem_layout_staged,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                tCtSFA_layout,
                tCtSFB_layout,
                c_smem_layout_staged,
                epi_tile,
                fallback_tile_sched_params,
                lambda x: x,
                self.fallback_cluster_shape_mn,
                self.num_fallback_mcast_ctas_a + self.num_fallback_mcast_ctas_b - 1,
                self.is_fallback_a_mcast,
                self.is_fallback_b_mcast,
                alpha,
                epilogue_args,
            )

    @cute.jit
    def _epilogue_tile(
        self,
        tidx,
        warp_idx,
        tma_atom_c,
        tCtAcc,
        sC,
        tCgC,
        epi_tile,
        epi_tiles_executed,
        epilogue_op,
        mma_tile_coord_mnl,
        acc_consumer_state,
        acc_pipeline,
        c_pipeline,
        epilogue_args,
    ):
        """Quantizes each thread's row by 32-column subtiles into E4M3 for TMA stores; after the last subtile each
        128-row half's UE8M0 scales leave in one 1 KB bulk store."""
        scale_ptr, m_rows, alpha = epilogue_args
        tCgC = transform_partitioned_tensor_layout(tCgC)
        tCtAcc = transform_partitioned_tensor_layout(tCtAcc)
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, STAGE): EPI_M is the tile's 128-row half, EPI_N its 32-column block.
        tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = epilogue_tmem_copy_and_partition(
            self, tidx, tCtAcc, tCgC, epi_tile, self.use_2cta_instrs
        )
        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
        tiled_copy_r2s, tRS_rC, tRS_sC = epilogue_smem_copy_and_partition(
            self, tiled_copy_t2r, tTR_rC, tidx, sC
        )
        tCgC_epi = cute.flat_divide(tCgC, epi_tile)
        bSG_sC, bSG_gC_partitioned = cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            cute.group_modes(sC, 0, 2),
            cute.group_modes(tCgC_epi, 0, 2),
        )
        # ((ATOM_V, REST_V), EPI_M, EPI_N)
        bSG_gC = bSG_gC_partitioned[(None, None, None, *mma_tile_coord_mnl)]
        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]

        values = [cute.make_rmem_tensor(tTR_rAcc.shape, cutlass.BFloat16) for _ in range(2)]
        words = [
            cute.recast_tensor(cute.make_tensor(v.iterator, cute.make_layout(32)), cutlass.Uint32)
            for v in values
        ]
        quantized = cute.recast_tensor(
            cute.make_tensor(tTR_rC.iterator, cute.make_layout(32)), cutlass.Uint32
        )
        alpha_value = alpha[0].to(cutlass.BFloat16)
        num_blocks = cute.size(tTR_tAcc.shape, mode=[4])
        num_prev_subtiles = epi_tiles_executed * 2 * num_blocks
        bidx, _, _ = cute.arch.block_idx()
        # CTA v of a 2-CTA pair holds rows [256 v, 256 v + 256) of the 512-row tile, half h at 128 h; thread = row.
        tile_row = (
            mma_tile_coord_mnl[0] * self.mma_tiler[0] + (bidx % 2) * self.cta_tile_shape_mnk[0]
        )
        tile_col = mma_tile_coord_mnl[1] * self.cta_tile_shape_mnk[1]
        stage = cutlass.Int32(sC.iterator.toint()) + self.c_stage_bytes
        # UE8M0 bytes of the thread's row in each half, one per 32-column block.
        exponents0 = cutlass.Uint64(0)
        exponents1 = cutlass.Uint64(0)

        acc_pipeline.consumer_wait(acc_consumer_state)
        # TMEM loads run a subtile ahead; a subtile is packed to BF16 before the next load reuses its registers.
        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc)
        for block in cutlass.range(num_blocks, unroll=1):
            for half in cutlass.range_constexpr(2):
                values[half].store(alpha_value * tTR_rAcc.load().to(cutlass.BFloat16))
                if cutlass.const_expr(half == 0):
                    cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 1, block)], tTR_rAcc)
                    if block == num_blocks - 1:
                        # The accumulator is free once its last columns are in registers.
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                else:
                    if block < num_blocks - 1:
                        cute.copy(
                            tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, block + 1)], tTR_rAcc
                        )
                amax = _abs_max([words[half][i] for i in range(16)])
                bits = cutlass.Uint32(
                    llvm.bitcast(
                        cutlass.Uint32.mlir_type, (amax * cutlass.Float32(1.0 / 448.0)).ir_value()
                    )
                )
                exponent = (bits >> 23) & cutlass.Uint32(255)
                if bits & cutlass.Uint32(0x7FFFFF) != cutlass.Uint32(0):
                    exponent = exponent + cutlass.Uint32(1)
                if exponent > cutlass.Uint32(254):
                    exponent = cutlass.Uint32(254)
                # 2^(127 - exponent) as FP32 bits, zero for an all-zero block; its BF16 pair.
                reciprocal = (cutlass.Uint32(254) - exponent) << cutlass.Uint32(23)
                if amax == cutlass.Float32(0.0):
                    reciprocal = cutlass.Uint32(0)
                scale = reciprocal | (reciprocal >> cutlass.Uint32(16))
                for i in cutlass.range_constexpr(8):
                    quantized[i] = _e4m3x4(words[half][2 * i], words[half][2 * i + 1], scale)
                # Rows past M up to the next multiple of 128 get zero scales.
                if tile_row + half * 128 + tidx >= m_rows:
                    exponent = cutlass.Uint32(0)
                if cutlass.const_expr(half == 0):
                    exponents0 = exponents0 | (
                        cutlass.Uint64(exponent) << cutlass.Uint64(8 * block)
                    )
                else:
                    exponents1 = exponents1 | (
                        cutlass.Uint64(exponent) << cutlass.Uint64(8 * block)
                    )

                c_buffer = (num_prev_subtiles + 2 * block + half) % self.num_c_stage
                cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
            if block == num_blocks - 1:
                # 128x4 atom: row r at (r % 32) * 16 + (r // 32) * 4, a word of four blocks' bytes.
                row = stage + (tidx % 32) * 16 + (tidx // 32) * 4
                _st_shared_b32(row, cutlass.Uint32(exponents0 & cutlass.Uint64(0xFFFFFFFF)))
                _st_shared_b32(row + 512, cutlass.Uint32(exponents0 >> cutlass.Uint64(32)))
                row = row + _SCALE_HALF_BYTES
                _st_shared_b32(row, cutlass.Uint32(exponents1 & cutlass.Uint64(0xFFFFFFFF)))
                _st_shared_b32(row + 512, cutlass.Uint32(exponents1 >> cutlass.Uint64(32)))
            # Both halves' subtiles leave together.
            cute.arch.fence_proxy("async.shared", space="cta")
            self.epilog_sync_barrier.arrive_and_wait()
            if warp_idx == self.epilogue_warp_id[0]:
                for half in cutlass.range_constexpr(2):
                    c_buffer = (num_prev_subtiles + 2 * block + half) % self.num_c_stage
                    cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, half, block)])
                if (block == num_blocks - 1) & (cute.arch.lane_idx() == 0):
                    for h in cutlass.range_constexpr(2):
                        row0 = tile_row + h * 128
                        # Only whole 128-row blocks below M rounded up hold scales.
                        if (row0 < (m_rows + 127) // 128 * 128) & (tile_col < self.out_n):
                            _bulk_store(
                                cutlass.Int64(scale_ptr.toint())
                                + cutlass.Int64(row0) * (self.out_groups * self.out_n // 32)
                                + cutlass.Int64(mma_tile_coord_mnl[2] * self.out_n + tile_col) * 4,
                                stage + h * _SCALE_HALF_BYTES,
                            )
                c_pipeline.producer_commit()
                # Each group holds two subtile stages.
                cute.arch.cp_async_bulk_wait_group(self.num_c_stage // 2 - 1, read=True)
            self.epilog_sync_barrier.arrive_and_wait()

        acc_consumer_state.advance()
        return acc_consumer_state
