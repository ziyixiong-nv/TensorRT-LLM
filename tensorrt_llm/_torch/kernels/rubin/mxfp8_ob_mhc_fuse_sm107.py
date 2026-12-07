# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 (Rubin) FP32 K-plane MXFP8 O-B -> mHC post-update/collapse/RMSNorm fusion."""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.rubin_helpers as sm107_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05.mma import CollectorOp
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ..blackwell.ptx_helpers import _policy_evict_first, _policy_evict_last
from ..blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    make_ptr,
)
from . import dense_blockscaled_gemm_persistent as ru_dense

_LOCK = threading.Lock()
_KPFAST_COMPILED: dict = {}
_PLANE_SCRATCH: dict[tuple[int, int, int, int, torch.dtype], torch.Tensor] = {}
_NVRTC_CACHE: dict[tuple, tuple] = {}
_NVRTC_CUBINS: dict[str, bytes] = {}
def _pad(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


class ObKPlanesSm107:
    """Deferred O-B output [M, H] stored as L2-resident K-planes [P, M, H]."""

    is_ob_kplanes_sm107 = True
    __slots__ = ("planes", "base_planes", "extra_mask", "plane_bf16", "_out")

    def __init__(self, planes: torch.Tensor, base_planes: int, extra_mask: int = 0):
        assert planes.dim() == 3 and planes.is_contiguous()
        assert planes.dtype == torch.float32
        self.planes = planes
        self.base_planes = int(base_planes)
        self.extra_mask = int(extra_mask)
        self.plane_bf16 = planes.dtype == torch.bfloat16
        self._out: Optional[torch.Tensor] = None

    @property
    def shape(self):
        return self.planes.shape[1:]

    @property
    def dtype(self):
        return torch.bfloat16

    @property
    def device(self):
        return self.planes.device

    def applies(self, m: int, hidden: int) -> bool:
        max_p, rows, h = self.planes.shape
        return (
            rows == m
            and h == hidden
            and hidden == 5120
            and 1 <= self.base_planes <= max_p <= 8
            and self.planes.data_ptr() % 32 == 0
        )

    def finalize(self) -> torch.Tensor:
        """Fallback materialization: deterministic plane-order FP32 sum rounded to BF16."""
        if self._out is None:
            acc = self.planes[0].float()
            for j in range(1, self.base_planes):
                acc = acc + self.planes[j].float()
            if self.extra_mask != 0:
                extra = self.planes[self.base_planes].float()
                for t in range(self.planes.shape[2] // 256):
                    if (self.extra_mask >> t) & 1:
                        acc[:, t * 256 : (t + 1) * 256] += extra[:, t * 256 : (t + 1) * 256]
            self._out = acc.to(torch.bfloat16)
        return self._out


def _get_plane_scratch(
    dev: torch.device, max_planes: int, rows: int, n_out: int, dtype: torch.dtype
) -> torch.Tensor:
    key = (dev.index, max_planes, rows, n_out, dtype)
    buf = _PLANE_SCRATCH.get(key)
    if buf is None:
        buf = torch.empty((max_planes, rows, n_out), dtype=dtype, device=dev)
        _PLANE_SCRATCH[key] = buf
    return buf


class Sm107MXFP8KPlaneFastObKernel(ru_dense.Sm107BlockScaledPersistentDenseGemmKernel):
    """SM107 K64 uniform P-plane MXFP8 O-B kernel with BF16/FP32 planes, L2 hints, Early-PDL."""

    def __init__(
        self,
        tile_mn: Tuple[int, int] = (256, 192),
        cluster_shape_mn: Tuple[int, int] = (4, 1),
        planes: int = 4,
        *,
        raster_order: str = "m",
        a_evict_first: bool = True,
        pdl_preload_k: int = 4,
        early_pdl_mode: int = 4,
        _test_skip_pdl_wait: bool = False,
    ):
        super().__init__(
            32,
            (tile_mn[0], tile_mn[1], 64),
            (tile_mn[0], tile_mn[1], 128),
            cluster_shape_mn,
            prefetch_dist=0,
            swizzle_size=1,
            raster_order=raster_order,
            scheduler_type=utils.StaticPersistentTileScheduler,
            split_k=planes,
            alpha_is_one=True,
            pdl_preload_operand="none",
            pdl_preload_k=0,
        )
        self._native_pdl = bool(TRTLLM_ENABLE_PDL)
        self._alpha_is_one = True
        self.a_evict_first = bool(a_evict_first)
        self.pdl_preload_k = int(pdl_preload_k) if self._native_pdl else 0
        self.early_pdl_mode = int(early_pdl_mode) if self._native_pdl else 0
        self._test_skip_pdl_wait = bool(_test_skip_pdl_wait)

    @cute.jit
    def wrapper_kplanes(
        self,
        n_rows: cutlass.Int64,
        sf_n: cutlass.Int64,
        m: cutlass.Constexpr,
        k: cutlass.Constexpr,
        planes: cutlass.Constexpr,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        max_active_clusters: cutlass.Constexpr,
        current_stream: cuda.CUstream,
    ):
        self.a_dtype = a_ptr.value_type
        self.b_dtype = b_ptr.value_type
        self.sf_dtype = a_sf_ptr.value_type
        self.c_dtype = c_ptr.value_type
        self.a_major_mode = OperandMajorMode.K
        self.b_major_mode = OperandMajorMode.K
        self.c_layout = utils.LayoutEnum.COL_MAJOR
        self._setup_attributes()

        n32 = cutlass.Int32(n_rows)
        a_tensor = cute.make_tensor(a_ptr, cute.make_ordered_layout((m, k, 1), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(b_ptr, cute.make_ordered_layout((n32, k, 1), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(
            c_ptr, cute.make_layout((m, n32, planes), stride=(1, m, m * n32))
        )
        sfa_tensor = cute.make_tensor(
            a_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, self.sf_vec_size)
        )
        sfb_tensor = cute.make_tensor(
            b_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(b_tensor.shape, self.sf_vec_size)
        )

        tiled_mma = sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape,
            a_collector_op=CollectorOp.DISCARD,
            b_collector_op=CollectorOp.DISCARD,
            atom_layout_mnk=(1, 1, 1),
            permutation_mnk=self._get_mma_permutation_mnk(),
        )
        tiled_mma.set(tcgen05.Field.NEGATE_A, False)
        tiled_mma.set(tcgen05.Field.NEGATE_B, False)
        tiled_mma_sfb = sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            tcgen05.CtaGroup.ONE,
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

        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id),
            a_tensor,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id),
            b_tensor,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id),
            sfa_tensor,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_SFB(self.cluster_shape_mn, tiled_mma.thr_id),
            sfb_tensor,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
            x = tma_tensor_sfb.stride[0][1]
            y = cute.ceil_div(tma_tensor_sfb.shape[0][1], 4)
            new_shape = (
                (tma_tensor_sfb.shape[0][0], ((2, 2), y)),
                tma_tensor_sfb.shape[1],
                tma_tensor_sfb.shape[2],
            )
            new_stride = (
                (tma_tensor_sfb.stride[0][0], ((x, x), 3 * x)),
                tma_tensor_sfb.stride[1],
                tma_tensor_sfb.stride[2],
            )
            tma_tensor_sfb = cute.make_tensor(
                tma_tensor_sfb.iterator, cute.make_layout(new_shape, stride=new_stride)
            )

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

        c_shape = cute.slice_(self.cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c_tensor, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        self.tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, (*self.cluster_shape_mn, 1), self.swizzle_size, self.raster_order == "m"
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            self.tile_sched_params, max_active_clusters
        )
        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(self.c_smem_layout_staged.outer)],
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
        self.kp_kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.tCtSFA_layout,
            self.tCtSFB_layout,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=current_stream,
            min_blocks_per_mp=1,
            use_pdl=self._native_pdl,
        )

    @cute.kernel
    def kp_kernel(
        self,
        tiled_mma,
        tiled_mma_sfb,
        tma_atom_a,
        mA_mkl,
        tma_atom_b,
        mB_nkl,
        tma_atom_sfa,
        mSFA_mkl,
        tma_atom_sfb,
        mSFB_nkl,
        tma_atom_c,
        mC_mnl,
        cluster_layout_vmnk,
        cluster_layout_sfb_vmnk,
        a_smem_layout_staged,
        b_smem_layout_staged,
        sfa_smem_layout_staged,
        sfb_smem_layout_staged,
        tCtSFA_layout,
        tCtSFB_layout,
        c_smem_layout_staged,
        epi_tile,
        tile_sched_params,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
        bidx, _, _ = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        tidx, _, _ = cute.arch.thread_idx()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        num_acc_consumer_threads = len(self.epilog_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_acc_consumer_threads
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            arch=self.arch,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        a_mcast = b_mcast = sfa_mcast = sfb_mcast = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_mcast = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_mcast = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
            sfa_mcast = a_mcast
            sfb_mcast = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gSFB_nkl = cute.local_tile(
            mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None)
        )
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        k_tile_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA, tAgSFA = cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB, tBgSFB = cute.filter_zeros(tBsSFB), cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        tmem.allocate(self.num_tmem_alloc_cols)
        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            pol_w = _policy_evict_first() if cutlass.const_expr(self.a_evict_first) else cutlass.Int64(0)
            pol_a = _policy_evict_last() if cutlass.const_expr(self.a_evict_first) else cutlass.Int64(0)

            pdl_preload_cnt = min(self.pdl_preload_k, self.num_ab_stage)
            pdl_did_preload = cutlass.Int32(0)
            if cutlass.const_expr(self._native_pdl and pdl_preload_cnt > 0):
                if work_tile.is_valid_tile:
                    cur0 = work_tile.tile_idx
                    m0 = cur0[0] // cute.size(tiled_mma.thr_id.shape)
                    k0_start, k0_cnt = self._split_k_range(k_tile_cnt, cur0[2])
                    if k0_cnt >= pdl_preload_cnt:
                        preload_state = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer, self.num_ab_stage
                        )
                        tAgA0 = tAgA[(None, m0, None, 0)]
                        tAgSFA0 = tAgSFA[(None, m0, None, 0)]
                        for p in cutlass.range_constexpr(pdl_preload_cnt):
                            ab_pipeline.producer_acquire(preload_state)
                            mbar_p = ab_pipeline.producer_get_barrier(preload_state)
                            if cutlass.const_expr(self.a_evict_first):
                                cute.copy(
                                    tma_atom_a,
                                    tAgA0[(None, k0_start + p)],
                                    tAsA[(None, preload_state.index)],
                                    tma_bar_ptr=mbar_p,
                                    mcast_mask=a_mcast,
                                    cache_policy=pol_w,
                                )
                                cute.copy(
                                    tma_atom_sfa,
                                    tAgSFA0[(None, k0_start + p)],
                                    tAsSFA[(None, preload_state.index)],
                                    tma_bar_ptr=mbar_p,
                                    mcast_mask=sfa_mcast,
                                    cache_policy=pol_w,
                                )
                            else:
                                cute.copy(
                                    tma_atom_a,
                                    tAgA0[(None, k0_start + p)],
                                    tAsA[(None, preload_state.index)],
                                    tma_bar_ptr=mbar_p,
                                    mcast_mask=a_mcast,
                                )
                                cute.copy(
                                    tma_atom_sfa,
                                    tAgSFA0[(None, k0_start + p)],
                                    tAsSFA[(None, preload_state.index)],
                                    tma_bar_ptr=mbar_p,
                                    mcast_mask=sfa_mcast,
                                )
                            preload_state.advance()
                        pdl_did_preload = cutlass.Int32(1)
            if cutlass.const_expr(self._native_pdl and not self._test_skip_pdl_wait):
                griddepcontrol_wait()
            if cutlass.const_expr(self.early_pdl_mode == 6):
                griddepcontrol_launch_dependents()

            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                m_coord = cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape)
                n_coord = cur_tile_coord[1]
                k_tile_start, tile_k_cnt = self._split_k_range(k_tile_cnt, cur_tile_coord[2])
                tile_sched.advance_to_next_work()
                next_tile = tile_sched.get_current_work()
                is_last_work = not next_tile.is_valid_tile

                tAgA_slice = tAgA[(None, m_coord, None, 0)]
                tBgB_slice = tBgB[(None, n_coord, None, 0)]
                tAgSFA_slice = tAgSFA[(None, m_coord, None, 0)]
                slice_n = (
                    n_coord // 2 if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64) else n_coord
                )
                tBgSFB_slice = tBgSFB[(None, slice_n, None, 0)]

                ab_producer_state.reset_count()
                if cutlass.const_expr(self._native_pdl and pdl_preload_cnt > 0):
                    if pdl_did_preload != 0:
                        for p in cutlass.range_constexpr(pdl_preload_cnt):
                            mbar_p = ab_pipeline.producer_get_barrier(ab_producer_state)
                            if cutlass.const_expr(self.a_evict_first):
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slice[(None, k_tile_start + p)],
                                    tBsB[(None, ab_producer_state.index)],
                                    tma_bar_ptr=mbar_p,
                                    mcast_mask=b_mcast,
                                    cache_policy=pol_a,
                                )
                                cute.copy(
                                    tma_atom_sfb,
                                    tBgSFB_slice[(None, k_tile_start + p)],
                                    tBsSFB[(None, ab_producer_state.index)],
                                    tma_bar_ptr=mbar_p,
                                    mcast_mask=sfb_mcast,
                                    cache_policy=pol_a,
                                )
                            else:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slice[(None, k_tile_start + p)],
                                    tBsB[(None, ab_producer_state.index)],
                                    tma_bar_ptr=mbar_p,
                                    mcast_mask=b_mcast,
                                )
                                cute.copy(
                                    tma_atom_sfb,
                                    tBgSFB_slice[(None, k_tile_start + p)],
                                    tBsSFB[(None, ab_producer_state.index)],
                                    tma_bar_ptr=mbar_p,
                                    mcast_mask=sfb_mcast,
                                )
                            ab_producer_state.advance()
                        pdl_did_preload = cutlass.Int32(0)

                rem_k_tiles = tile_k_cnt - ab_producer_state.count
                peek = cutlass.Boolean(1)
                if ab_producer_state.count < tile_k_cnt:
                    peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                for _ in cutlass.range(0, rem_k_tiles, 1, unroll=1):
                    k_iter = ab_producer_state.count
                    if cutlass.const_expr(self.early_pdl_mode == 4):
                        if is_last_work and k_iter == (tile_k_cnt * 3) // 4:
                            griddepcontrol_launch_dependents()
                    elif cutlass.const_expr(self.early_pdl_mode == 5):
                        if is_last_work and k_iter == tile_k_cnt // 2:
                            griddepcontrol_launch_dependents()

                    ab_pipeline.producer_acquire(ab_producer_state, peek)
                    load_k = k_tile_start + k_iter
                    mbar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    if cutlass.const_expr(self.a_evict_first):
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, load_k)],
                            tAsA[(None, ab_producer_state.index)],
                            tma_bar_ptr=mbar,
                            mcast_mask=a_mcast,
                            cache_policy=pol_w,
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, load_k)],
                            tBsB[(None, ab_producer_state.index)],
                            tma_bar_ptr=mbar,
                            mcast_mask=b_mcast,
                            cache_policy=pol_a,
                        )
                        cute.copy(
                            tma_atom_sfa,
                            tAgSFA_slice[(None, load_k)],
                            tAsSFA[(None, ab_producer_state.index)],
                            tma_bar_ptr=mbar,
                            mcast_mask=sfa_mcast,
                            cache_policy=pol_w,
                        )
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB_slice[(None, load_k)],
                            tBsSFB[(None, ab_producer_state.index)],
                            tma_bar_ptr=mbar,
                            mcast_mask=sfb_mcast,
                            cache_policy=pol_a,
                        )
                    else:
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, load_k)],
                            tAsA[(None, ab_producer_state.index)],
                            tma_bar_ptr=mbar,
                            mcast_mask=a_mcast,
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, load_k)],
                            tBsB[(None, ab_producer_state.index)],
                            tma_bar_ptr=mbar,
                            mcast_mask=b_mcast,
                        )
                        cute.copy(
                            tma_atom_sfa,
                            tAgSFA_slice[(None, load_k)],
                            tAsSFA[(None, ab_producer_state.index)],
                            tma_bar_ptr=mbar,
                            mcast_mask=sfa_mcast,
                        )
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB_slice[(None, load_k)],
                            tBsSFB[(None, ab_producer_state.index)],
                            tma_bar_ptr=mbar,
                            mcast_mask=sfb_mcast,
                        )
                    ab_producer_state.advance()
                    peek = cutlass.Boolean(1)
                    if ab_producer_state.count < tile_k_cnt:
                        peek = ab_pipeline.producer_try_acquire(ab_producer_state)
                work_tile = next_tile
            if cutlass.const_expr(self.early_pdl_mode == 1):
                griddepcontrol_launch_dependents()
            ab_pipeline.producer_tail(ab_producer_state)
            if cutlass.const_expr(self.early_pdl_mode in (3, 4, 5)):
                griddepcontrol_launch_dependents()

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            sfa_s2t = self._mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            sfb_s2t = self._mainloop_s2t_copy_and_partition(sSFB, tCtSFB)
            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            num_kblocks = cute.size(tCrA, mode=[2])
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                _, tile_k_cnt = self._split_k_range(k_tile_cnt, cur_tile_coord[2])
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                ab_consumer_state.reset_count()
                peek = cutlass.Boolean(1)
                if ab_consumer_state.count < tile_k_cnt and is_leader_cta:
                    peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tCtSFB_mma = tCtSFB
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] in {64, 192}):
                    offset = cutlass.Int32((cur_tile_coord[1] % 2) * 2)
                    tCtSFB_mma = cute.make_tensor(
                        cute.recast_ptr(
                            acc_tmem_ptr
                            + self.num_accumulator_tmem_cols
                            + self.num_sfa_tmem_cols
                            + offset,
                            dtype=self.sf_dtype,
                        ),
                        tCtSFB_layout,
                    )
                for k_tile in range(tile_k_cnt):
                    if is_leader_cta:
                        ab_pipeline.consumer_wait(ab_consumer_state, peek)
                        self._mainloop_s2t_copies(ab_consumer_state.index, sfa_s2t, sfb_s2t)
                        for k_block in cutlass.range(num_kblocks, unroll_full=True):
                            kblk_crd = (None, None, k_block, ab_consumer_state.index)
                            sf_kblk_crd = (None, None, k_block)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0 or k_block != 0)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                [tCrA[kblk_crd], tCtSFA[sf_kblk_crd]],
                                [tCrB[kblk_crd], tCtSFB_mma[sf_kblk_crd]],
                                tCtAcc,
                            )
                        ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                    peek = cutlass.Boolean(1)
                    if ab_consumer_state.count < tile_k_cnt and is_leader_cta:
                        peek = ab_pipeline.consumer_try_wait(ab_consumer_state)
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < self.mma_warp_id:
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id)
                ),
            )
            work_tile = tile_sched.initial_work_tile_info()
            epi_tiles_executed = cutlass.Int32(0)
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                epi_tiles_executed += 1
                acc_consumer_state = utils.gemm.sm100.epilogue_tma_store(
                    self,
                    tidx,
                    warp_idx,
                    tma_atom_c,
                    tCtAcc,
                    sC,
                    tCgC,
                    epi_tile,
                    epi_tiles_executed,
                    lambda x: ru_dense._retire_tmem_loads(x),
                    mma_tile_coord_mnl,
                    acc_consumer_state,
                    acc_pipeline,
                    c_pipeline,
                )
            c_pipeline.producer_tail()
            if cutlass.const_expr(self._native_pdl and self.early_pdl_mode == 0):
                griddepcontrol_launch_dependents()

        cute.arch.sync_threads()
        if warp_idx < self.mma_warp_id:
            tmem.relinquish_alloc_permit()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))


def mxfp8_ob_kpfast_sm107(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    planes: int = 4,
    tile: Tuple[int, int] = (256, 192),
    cluster: Tuple[int, int] = (4, 1),
    plane_dtype: torch.dtype = torch.float32,
    raster_order: str = "m",
    a_evict_first: bool = True,
    prewait_weight_k: int = 4,
    early_pdl_mode: int = 4,
    out: Optional[torch.Tensor] = None,
    _test_skip_pdl_wait: bool = False,
) -> ObKPlanesSm107:
    """Launch SM107 K64 uniform P-plane MXFP8 O-B returning :class:`ObKPlanesSm107`."""
    rows, k_dim = act.shape
    n_out = weight.shape[0]
    assert weight.shape[1] == k_dim and act.dtype == weight.dtype == torch.float8_e4m3fn
    assert plane_dtype == torch.float32
    if out is None:
        out = _get_plane_scratch(act.device, planes, rows, n_out, plane_dtype)
    assert out.shape == (planes, rows, n_out) and out.dtype == plane_dtype and out.is_contiguous()

    c_cute = cutlass.Float32 if plane_dtype == torch.float32 else cutlass.BFloat16
    key = (
        act.device.index,
        n_out,
        k_dim,
        planes,
        tile,
        cluster,
        plane_dtype,
        raster_order,
        bool(a_evict_first),
        int(prewait_weight_k),
        int(early_pdl_mode),
        bool(_test_skip_pdl_wait),
    )
    compiled = _KPFAST_COMPILED.get(key)
    stream = cuda.CUstream(torch.cuda.current_stream(act.device).cuda_stream)
    sf_n = _pad(rows, 128) // 128

    a_ptr = make_ptr(cutlass.Float8E4M3FN, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)
    b_ptr = make_ptr(cutlass.Float8E4M3FN, act.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)
    a_sf_ptr = make_ptr(cutlass.Float8E8M0FNU, weight_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    b_sf_ptr = make_ptr(cutlass.Float8E8M0FNU, act_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    c_ptr = make_ptr(c_cute, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)

    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up Sm107MXFP8KPlaneFastObKernel before CUDA Graph capture")
        with _LOCK:
            compiled = _KPFAST_COMPILED.get(key)
            if compiled is None:
                kern = Sm107MXFP8KPlaneFastObKernel(
                    tile_mn=tile,
                    cluster_shape_mn=cluster,
                    planes=planes,
                    raster_order=raster_order,
                    a_evict_first=a_evict_first,
                    pdl_preload_k=prewait_weight_k,
                    early_pdl_mode=early_pdl_mode,
                    _test_skip_pdl_wait=_test_skip_pdl_wait,
                )
                max_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(
                    cluster[0] * cluster[1]
                )
                compiled = cute.compile(
                    kern.wrapper_kplanes,
                    rows,
                    sf_n,
                    n_out,
                    k_dim,
                    planes,
                    a_ptr,
                    b_ptr,
                    a_sf_ptr,
                    b_sf_ptr,
                    c_ptr,
                    max_clusters,
                    stream,
                    options="--opt-level 2",
                )
                _KPFAST_COMPILED[key] = compiled
    compiled(rows, sf_n, a_ptr, b_ptr, a_sf_ptr, b_sf_ptr, c_ptr, stream)
    return ObKPlanesSm107(out, planes, 0)


_MHC_KPLANE_SM107_CUDA_SRC = r"""
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef int int32_t;

constexpr int kH = 5120;
constexpr int kMult = 4;
constexpr int kSfCols32 = kH / 32;    // 160
constexpr int kSfTiles128 = kH / 128; // 40

struct __align__(32) v8u32 {
    uint32_t w[8];
};

struct __align__(16) v4u32 {
    uint32_t x, y, z, w;
};

struct __align__(16) v4f32 {
    float x, y, z, w;
};

struct KPlanePcnArgs {
    const uint8_t* planes_ptr;
    const uint8_t* res_ptr;
    const float* post_ptr;
    const float* comb_ptr;
    const float* pre_ptr;
    const uint8_t* w_ptr;
    uint8_t* res_out_ptr;
    uint8_t* out_ptr;
    uint8_t* q_ptr;
    uint8_t* sf_ptr;
    float* sq_out_ptr;
    int64_t plane_stride_bytes;
    float norm_eps;
    uint32_t extra_plane_mask;
    int32_t use_pdl;
    int32_t early_pdl_out;
};

__device__ __forceinline__ uint64_t pol_ef() {
    uint64_t p = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint64_t pol_el() {
    uint64_t p = 0;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ v4f32 ld_f4(const float* ptr) {
    v4f32 v;
    asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}
__device__ __forceinline__ v8u32 ld_v8_na_l2(const void* ptr, uint64_t pol) {
    v8u32 r;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]),
                   "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7]) : "l"(ptr), "l"(pol) : "memory");
    return r;
}
__device__ __forceinline__ v4u32 ld_v4_na_l2(const void* ptr, uint64_t pol) {
    v4u32 r;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol) : "memory");
    return r;
}
__device__ __forceinline__ v4u32 ld_v4_nc(const void* ptr) {
    v4u32 r;
    asm volatile("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}
__device__ __forceinline__ v4u32 ld_v4_nc_l2(const void* ptr, uint64_t pol) {
    v4u32 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol));
    return r;
}
__device__ __forceinline__ void st_v4_l2(void* ptr, const v4u32& r, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(r.x), "r"(r.y), "r"(r.z), "r"(r.w), "l"(pol) : "memory");
}
__device__ __forceinline__ void st_v4_na(void* ptr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void st_v2_na(void* ptr, uint32_t a, uint32_t b) {
    asm volatile("st.global.L1::no_allocate.v2.b32 [%0], {%1,%2};"
                 :: "l"(ptr), "r"(a), "r"(b) : "memory");
}

__device__ __forceinline__ float b2_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float b2_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t pk_bf2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}
__device__ __forceinline__ float rsqrt_f(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float mxfp8_inv_ptx(float amax, uint32_t& sf_out) {
    float os;
    asm("{\n"
        ".reg .f32 r, sf;\n"
        ".reg .b16 e;\n"
        ".reg .b32 sb;\n"
        ".reg .pred z, p;\n"
        "rcp.approx.ftz.f32 r, 0f43E00000;\n"
        "mul.rn.f32 sf, %2, r;\n"
        "cvt.rp.satfinite.ue8m0x2.f32 e, 0f00000000, sf;\n"
        "cvt.u32.u16 sb, e;\n"
        "and.b32 sb, sb, 255;\n"
        "cvt.rn.f32.u32 %0, sb;\n"
        "sub.f32 %0, 0f42FE0000, %0;\n"
        "ex2.approx.f32 %0, %0;\n"
        "setp.eq.u32 p, sb, 0;\n"
        "selp.f32 %0, 0f3F800000, %0, p;\n"
        "setp.neu.f32 z, %2, 0f00000000;\n"
        "selp.f32 %0, %0, 0f00000000, z;\n"
        "mov.b32 %1, sb;\n"
        "}"
        : "=f"(os), "=r"(sf_out)
        : "f"(amax));
    return os;
}
__device__ __forceinline__ float fp8_1x128_inv_ptx(float amax, uint32_t& sf_u32_out) {
    float enc_f;
    asm("{\n"
        ".reg .b32 a128, r448, bits, ex, c, enc, s2, s4;\n"
        ".reg .pred p_nz, p_gt, p_254;\n"
        "max.f32 a128, %2, 0f2EDBE6FF;\n"
        "mov.b32 r448, 0f43E00000;\n"
        "rcp.approx.ftz.f32 r448, r448;\n"
        "mul.rn.f32 bits, a128, r448;\n"
        "shr.u32 ex, bits, 23;\n"
        "and.b32 c, bits, 8388607;\n"
        "setp.ne.u32 p_nz, c, 0;\n"
        "selp.u32 c, 1, 0, p_nz;\n"
        "add.u32 ex, ex, c;\n"
        "setp.gt.u32 p_gt, ex, 254;\n"
        "selp.u32 ex, 254, ex, p_gt;\n"
        "sub.u32 enc, 254, ex;\n"
        "shl.b32 enc, enc, 23;\n"
        "setp.eq.u32 p_254, ex, 254;\n"
        "selp.b32 enc, 0x00400000, enc, p_254;\n"
        "mov.b32 %0, enc;\n"
        "shl.b32 s2, ex, 8;  or.b32 s2, s2, ex;\n"
        "shl.b32 s4, s2, 16; or.b32 %1, s4, s2;\n"
        "}"
        : "=f"(enc_f), "=r"(sf_u32_out)
        : "f"(amax));
    return enc_f;
}
__device__ __forceinline__ uint32_t pk_e4m3x4(float v0, float v1, float v2, float v3, float os) {
    uint32_t out;
    asm("{\n"
        ".reg .f32 f0, f1, f2, f3;\n"
        ".reg .b16 h0, h1;\n"
        "mul.rn.f32 f0, %1, %5;\n"
        "mul.rn.f32 f1, %2, %5;\n"
        "mul.rn.f32 f2, %3, %5;\n"
        "mul.rn.f32 f3, %4, %5;\n"
        "cvt.rn.satfinite.e4m3x2.f32 h0, f1, f0;\n"
        "cvt.rn.satfinite.e4m3x2.f32 h1, f3, f2;\n"
        "mov.b32 %0, {h0, h1};\n"
        "}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(os));
    return out;
}
__device__ __forceinline__ int64_t sf_off_128x4(int64_t row, int64_t blk) {
    return (row / 128) * (kSfCols32 * 128LL)
         + (blk / 4) * 512LL
         + (row % 32) * 16LL
         + ((row % 128) / 32) * 4LL
         + (blk % 4);
}
__device__ __forceinline__ int64_t sf_off_fp8_1x128(int64_t row, int64_t k_tile) {
    return (row / 128) * (kSfTiles128 * 512LL)
         + k_tile * 512LL
         + (row % 32) * 16LL
         + ((row % 128) / 32) * 4LL;
}

// Primary VR200 consumer for M <= 212 (1 wave): 640T x 1-pass uint4, 95-96 regs, 0 B spills
template <int PLANES, int HAS_EXTRA, int PLANE_BF16, int RES_BEFORE_WAIT, int QUANT_MODE, int SKIP_BF16>
__launch_bounds__(640, 1)
__global__ void mhc_pcn_kplane_v4_640_kernel(const __grid_constant__ KPlanePcnArgs a) {
    constexpr int NUM_WARPS = 20;
    const int tid = threadIdx.x;
    const int tok = blockIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint64_t pf = pol_ef();
    const uint64_t pl = pol_el();
    const int64_t tok_h = static_cast<int64_t>(tok) * (kH * 2LL);
    const int64_t tok_res = static_cast<int64_t>(tok) * (kMult * kH * 2LL);
    const int64_t col_elem = static_cast<int64_t>(tid) * 8LL;
    const int64_t col_byte = col_elem * 2LL;

    const v4f32 pre4 = ld_f4(a.pre_ptr + static_cast<int64_t>(tok) * 4);
    const v4f32 post4 = ld_f4(a.post_ptr + static_cast<int64_t>(tok) * 4);
    const float* cbase = a.comb_ptr + static_cast<int64_t>(tok) * 16;
    const bool want_sq = (a.sq_out_ptr != nullptr);

    v4u32 r0, r1, r2, r3;
    if constexpr (RES_BEFORE_WAIT != 0) {
        const uint8_t* rbase = a.res_ptr + tok_res + col_byte;
        r0 = ld_v4_nc_l2(rbase + 0 * (kH * 2LL), pf);
        r1 = ld_v4_nc_l2(rbase + 1 * (kH * 2LL), pf);
        r2 = ld_v4_nc_l2(rbase + 2 * (kH * 2LL), pf);
        r3 = ld_v4_nc_l2(rbase + 3 * (kH * 2LL), pf);
    }
    const v4u32 wv = ld_v4_nc(a.w_ptr + col_byte);

    if (a.use_pdl) pdl_wait();
    if (a.use_pdl && a.early_pdl_out == 2) pdl_launch();

    if constexpr (RES_BEFORE_WAIT == 0) {
        const uint8_t* rbase = a.res_ptr + tok_res + col_byte;
        r0 = ld_v4_na_l2(rbase + 0 * (kH * 2LL), pf);
        r1 = ld_v4_na_l2(rbase + 1 * (kH * 2LL), pf);
        r2 = ld_v4_na_l2(rbase + 2 * (kH * 2LL), pf);
        r3 = ld_v4_na_l2(rbase + 3 * (kH * 2LL), pf);
    }

    uint32_t xw[4];
    if constexpr (PLANE_BF16 != 0) {
        const uint8_t* pbase = a.planes_ptr + tok_h + col_byte;
        v4u32 p0 = ld_v4_na_l2(pbase, pf);
        if constexpr (PLANES == 1 && HAS_EXTRA == 0) {
            xw[0] = p0.x; xw[1] = p0.y; xw[2] = p0.z; xw[3] = p0.w;
        } else {
            float slo[4] = {b2_lo(p0.x), b2_lo(p0.y), b2_lo(p0.z), b2_lo(p0.w)};
            float shi[4] = {b2_hi(p0.x), b2_hi(p0.y), b2_hi(p0.z), b2_hi(p0.w)};
            #pragma unroll
            for (int pl_idx = 1; pl_idx < PLANES; ++pl_idx) {
                v4u32 pk = ld_v4_na_l2(pbase + static_cast<int64_t>(pl_idx) * a.plane_stride_bytes, pf);
                slo[0] = __fadd_rn(slo[0], b2_lo(pk.x)); shi[0] = __fadd_rn(shi[0], b2_hi(pk.x));
                slo[1] = __fadd_rn(slo[1], b2_lo(pk.y)); shi[1] = __fadd_rn(shi[1], b2_hi(pk.y));
                slo[2] = __fadd_rn(slo[2], b2_lo(pk.z)); shi[2] = __fadd_rn(shi[2], b2_hi(pk.z));
                slo[3] = __fadd_rn(slo[3], b2_lo(pk.w)); shi[3] = __fadd_rn(shi[3], b2_hi(pk.w));
            }
            if constexpr (HAS_EXTRA != 0) {
                if ((a.extra_plane_mask >> static_cast<uint32_t>(col_elem >> 8)) & 1u) {
                    v4u32 pk = ld_v4_na_l2(pbase + static_cast<int64_t>(PLANES) * a.plane_stride_bytes, pf);
                    slo[0] = __fadd_rn(slo[0], b2_lo(pk.x)); shi[0] = __fadd_rn(shi[0], b2_hi(pk.x));
                    slo[1] = __fadd_rn(slo[1], b2_lo(pk.y)); shi[1] = __fadd_rn(shi[1], b2_hi(pk.y));
                    slo[2] = __fadd_rn(slo[2], b2_lo(pk.z)); shi[2] = __fadd_rn(shi[2], b2_hi(pk.z));
                    slo[3] = __fadd_rn(slo[3], b2_lo(pk.w)); shi[3] = __fadd_rn(shi[3], b2_hi(pk.w));
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) xw[i] = pk_bf2(slo[i], shi[i]);
        }
    } else {
        const uint8_t* pbase = a.planes_ptr + (static_cast<int64_t>(tok) * kH + col_elem) * 4LL;
        v8u32 f0 = ld_v8_na_l2(pbase, pf);
        float slo[4], shi[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            slo[i] = __uint_as_float(f0.w[2 * i]);
            shi[i] = __uint_as_float(f0.w[2 * i + 1]);
        }
        #pragma unroll
        for (int pl_idx = 1; pl_idx < PLANES; ++pl_idx) {
            v8u32 fk = ld_v8_na_l2(pbase + static_cast<int64_t>(pl_idx) * a.plane_stride_bytes, pf);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                slo[i] = __fadd_rn(slo[i], __uint_as_float(fk.w[2 * i]));
                shi[i] = __fadd_rn(shi[i], __uint_as_float(fk.w[2 * i + 1]));
            }
        }
        if constexpr (HAS_EXTRA != 0) {
            if ((a.extra_plane_mask >> static_cast<uint32_t>(col_elem >> 8)) & 1u) {
                v8u32 fk = ld_v8_na_l2(pbase + static_cast<int64_t>(PLANES) * a.plane_stride_bytes, pf);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    slo[i] = __fadd_rn(slo[i], __uint_as_float(fk.w[2 * i]));
                    shi[i] = __fadd_rn(shi[i], __uint_as_float(fk.w[2 * i + 1]));
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) xw[i] = pk_bf2(slo[i], shi[i]);
    }

    uint32_t r0a[4] = {r0.x, r0.y, r0.z, r0.w};
    uint32_t r1a[4] = {r1.x, r1.y, r1.z, r1.w};
    uint32_t r2a[4] = {r2.x, r2.y, r2.z, r2.w};
    uint32_t r3a[4] = {r3.x, r3.y, r3.z, r3.w};
    float acc_lo[4], acc_hi[4];
    float res_sq = 0.0f;
    auto do_stream = [&](int j, float pj, float prj) {
        const float c0 = __ldg(cbase + 0 + j);
        const float c1 = __ldg(cbase + 4 + j);
        const float c2 = __ldg(cbase + 8 + j);
        const float c3 = __ldg(cbase + 12 + j);
        uint32_t cw[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float alo = __fmaf_rn(c3, b2_lo(r3a[p]), __fmaf_rn(c2, b2_lo(r2a[p]), __fmaf_rn(c1, b2_lo(r1a[p]), __fmaf_rn(c0, b2_lo(r0a[p]), __fmul_rn(pj, b2_lo(xw[p]))))));
            float ahi = __fmaf_rn(c3, b2_hi(r3a[p]), __fmaf_rn(c2, b2_hi(r2a[p]), __fmaf_rn(c1, b2_hi(r1a[p]), __fmaf_rn(c0, b2_hi(r0a[p]), __fmul_rn(pj, b2_hi(xw[p]))))));
            cw[p] = pk_bf2(alo, ahi);
            float lo = b2_lo(cw[p]), hi = b2_hi(cw[p]);
            if (want_sq) { res_sq = fmaf(lo, lo, res_sq); res_sq = fmaf(hi, hi, res_sq); }
            if (j == 0) { acc_lo[p] = __fmul_rn(prj, lo); acc_hi[p] = __fmul_rn(prj, hi); }
            else { acc_lo[p] = __fmaf_rn(prj, lo, acc_lo[p]); acc_hi[p] = __fmaf_rn(prj, hi, acc_hi[p]); }
        }
        v4u32 cur{cw[0], cw[1], cw[2], cw[3]};
        st_v4_l2(a.res_out_ptr + tok_res + static_cast<int64_t>(j) * (kH * 2LL) + col_byte, cur, pl);
    };
    do_stream(0, post4.x, pre4.x);
    do_stream(1, post4.y, pre4.y);
    do_stream(2, post4.z, pre4.z);
    do_stream(3, post4.w, pre4.w);

    if (a.use_pdl && a.early_pdl_out == 1) pdl_launch();

    uint32_t lw[4];
    float sumsq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        lw[p] = pk_bf2(acc_lo[p], acc_hi[p]);
        float lo = b2_lo(lw[p]), hi = b2_hi(lw[p]);
        sumsq = fmaf(lo, lo, sumsq);
        sumsq = fmaf(hi, hi, sumsq);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumsq += __shfl_xor_sync(0xFFFFFFFFu, sumsq, off);
        if (want_sq) res_sq += __shfl_xor_sync(0xFFFFFFFFu, res_sq, off);
    }
    __shared__ float s_sq[NUM_WARPS];
    __shared__ float s_rsq[NUM_WARPS];
    if (lane == 0) {
        s_sq[warp] = sumsq;
        if (want_sq) s_rsq[warp] = res_sq;
    }
    __syncthreads();

    float tot_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) tot_sq += s_sq[w];
    const float rstd = rsqrt_f(tot_sq * (1.0f / static_cast<float>(kH)) + a.norm_eps);

    if (want_sq && tid == 0) {
        float tot_r = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) tot_r += s_rsq[w];
        a.sq_out_ptr[tok] = tot_r;
    }

    uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t yw[4];
    float amax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float ylo = __fmul_rn(__fmul_rn(b2_lo(lw[p]), rstd), b2_lo(wa[p]));
        float yhi = __fmul_rn(__fmul_rn(b2_hi(lw[p]), rstd), b2_hi(wa[p]));
        yw[p] = pk_bf2(ylo, yhi);
        if constexpr (QUANT_MODE == 1 || QUANT_MODE == 2) {
            amax = fmaxf(amax, fmaxf(fabsf(b2_lo(yw[p])), fabsf(b2_hi(yw[p]))));
        }
    }
    if constexpr (SKIP_BF16 == 0) {
        st_v4_na(a.out_ptr + tok_h + col_byte, yw[0], yw[1], yw[2], yw[3]);
    }
    if constexpr (QUANT_MODE == 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        uint32_t sf_u32;
        float os = mxfp8_inv_ptx(amax, sf_u32);
        uint32_t q0 = pk_e4m3x4(b2_lo(yw[0]), b2_hi(yw[0]), b2_lo(yw[1]), b2_hi(yw[1]), os);
        uint32_t q1 = pk_e4m3x4(b2_lo(yw[2]), b2_hi(yw[2]), b2_lo(yw[3]), b2_hi(yw[3]), os);
        st_v2_na(a.q_ptr + static_cast<int64_t>(tok) * kH + col_elem, q0, q1);
        uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, sf_u32, 4);
        uint32_t s2 = __shfl_xor_sync(0xFFFFFFFFu, sf_u32, 8);
        uint32_t s3 = __shfl_xor_sync(0xFFFFFFFFu, sf_u32, 12);
        if ((lane & 15) == 0) {
            uint32_t packed = (sf_u32 & 0xFFu) | ((s1 & 0xFFu) << 8) | ((s2 & 0xFFu) << 16) | ((s3 & 0xFFu) << 24);
            *reinterpret_cast<uint32_t*>(a.sf_ptr + sf_off_128x4(tok, tid >> 2)) = packed;
        }
    } else if constexpr (QUANT_MODE == 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        uint32_t sf_u32;
        float os = fp8_1x128_inv_ptx(amax, sf_u32);
        uint32_t q0 = pk_e4m3x4(b2_lo(yw[0]), b2_hi(yw[0]), b2_lo(yw[1]), b2_hi(yw[1]), os);
        uint32_t q1 = pk_e4m3x4(b2_lo(yw[2]), b2_hi(yw[2]), b2_lo(yw[3]), b2_hi(yw[3]), os);
        st_v2_na(a.q_ptr + static_cast<int64_t>(tok) * kH + col_elem, q0, q1);
        if ((lane & 15) == 0) {
            *reinterpret_cast<uint32_t*>(a.sf_ptr + sf_off_fp8_1x128(tok, tid >> 4)) = sf_u32;
        }
    }
    if (a.use_pdl && a.early_pdl_out == 0) pdl_launch();
}
"""


class _KPlanePcnArgsC(ctypes.Structure):
    _fields_ = [
        ("planes_ptr", ctypes.c_uint64),
        ("res_ptr", ctypes.c_uint64),
        ("post_ptr", ctypes.c_uint64),
        ("comb_ptr", ctypes.c_uint64),
        ("pre_ptr", ctypes.c_uint64),
        ("w_ptr", ctypes.c_uint64),
        ("res_out_ptr", ctypes.c_uint64),
        ("out_ptr", ctypes.c_uint64),
        ("q_ptr", ctypes.c_uint64),
        ("sf_ptr", ctypes.c_uint64),
        ("sq_out_ptr", ctypes.c_uint64),
        ("plane_stride_bytes", ctypes.c_int64),
        ("norm_eps", ctypes.c_float),
        ("extra_plane_mask", ctypes.c_uint32),
        ("use_pdl", ctypes.c_int32),
        ("early_pdl_out", ctypes.c_int32),
    ]


def _compile_mhc_kplane_fn(
    base_planes: int,
    has_extra: bool,
    plane_bf16: bool,
    res_before_wait: bool,
    quant_mode: int,
    skip_bf16: bool,
):
    key = (
        int(base_planes),
        int(has_extra),
        int(plane_bf16),
        int(res_before_wait),
        int(quant_mode),
        int(skip_bf16),
    )
    entry = _NVRTC_CACHE.get(key)
    if entry is not None:
        return entry
    with _LOCK:
        entry = _NVRTC_CACHE.get(key)
        if entry is not None:
            return entry
        from cuda.bindings import nvrtc

        inst_name = (
            f"mhc_pcn_kplane_v4_640_kernel<{int(base_planes)}, {int(has_extra)}, "
            f"{int(plane_bf16)}, {int(res_before_wait)}, {int(quant_mode)}, {int(skip_bf16)}>"
        )
        err, prog = nvrtc.nvrtcCreateProgram(
            _MHC_KPLANE_SM107_CUDA_SRC.encode(), b"mhc_pcn_kplane_sm107.cu", 0, [], []
        )
        assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
        (err,) = nvrtc.nvrtcAddNameExpression(prog, inst_name.encode())
        assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
        mj, mn = torch.cuda.get_device_capability()
        opts = [
            f"--gpu-architecture=sm_{mj}{mn}a".encode(),
            b"-std=c++17",
            b"--use_fast_math",
        ]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, log_sz = nvrtc.nvrtcGetProgramLogSize(prog)
            log_buf = bytearray(log_sz)
            nvrtc.nvrtcGetProgramLog(prog, log_buf)
            nvrtc.nvrtcDestroyProgram(prog)
            raise RuntimeError(f"NVRTC failed ({err}):\n{log_buf.decode(errors='replace')}")
        err, lowered = nvrtc.nvrtcGetLoweredName(prog, inst_name.encode())
        assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
        err, cubin_sz = nvrtc.nvrtcGetCUBINSize(prog)
        assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
        cubin = bytearray(cubin_sz)
        (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
        assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
        nvrtc.nvrtcDestroyProgram(prog)

        cubin_bytes = bytes(cubin)
        _NVRTC_CUBINS[inst_name] = cubin_bytes
        err, mod = cuda.cuModuleLoadData(cubin_bytes)
        assert err == cuda.CUresult.CUDA_SUCCESS, err
        err, fn = cuda.cuModuleGetFunction(mod, lowered)
        assert err == cuda.CUresult.CUDA_SUCCESS, err
        entry = (mod, fn, inst_name, 640)
        _NVRTC_CACHE[key] = entry
        return entry


def mhc_pcn_kplane_sm107(
    ob_planes: ObKPlanesSm107 | torch.Tensor,
    res_flat: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    *,
    q_addr: int = 0,
    sf_addr: int = 0,
    sq_addr: int = 0,
    norm_eps: float = 1e-6,
    quant_mode: int = 0,
    skip_bf16: bool = False,
    residual_after_wait: bool = False,
    use_pdl: bool = True,
    early_pdl_out: int | None = None,
) -> None:
    """Launch zero-spill SM107 Pre-PDL K-plane mHC post+collapse+RMSNorm kernel."""
    if isinstance(ob_planes, ObKPlanesSm107):
        planes_tensor = ob_planes.planes
        base_planes = ob_planes.base_planes
        extra_mask = ob_planes.extra_mask
    else:
        planes_tensor = ob_planes
        base_planes = int(planes_tensor.shape[0])
        extra_mask = 0

    m = int(res_flat.shape[0])
    if m <= 0:
        return
    if early_pdl_out is None:
        early_pdl_out = 2
    plane_bf16 = planes_tensor.dtype == torch.bfloat16
    elem_bytes = 2 if plane_bf16 else 4
    plane_stride_bytes = m * 5120 * elem_bytes

    _, fn, _, threads = _compile_mhc_kplane_fn(
        base_planes=base_planes,
        has_extra=(extra_mask != 0),
        plane_bf16=plane_bf16,
        res_before_wait=(not residual_after_wait),
        quant_mode=quant_mode,
        skip_bf16=skip_bf16,
    )
    args_c = _KPlanePcnArgsC(
        planes_ptr=planes_tensor.data_ptr(),
        res_ptr=res_flat.data_ptr(),
        post_ptr=post.data_ptr(),
        comb_ptr=comb.data_ptr(),
        pre_ptr=pre.data_ptr(),
        w_ptr=weight.data_ptr(),
        res_out_ptr=res_out.data_ptr(),
        out_ptr=out.data_ptr(),
        q_ptr=int(q_addr),
        sf_ptr=int(sf_addr),
        sq_out_ptr=int(sq_addr),
        plane_stride_bytes=int(plane_stride_bytes),
        norm_eps=float(norm_eps),
        extra_plane_mask=int(extra_mask) & 0xFFFFFFFF,
        use_pdl=1 if use_pdl else 0,
        early_pdl_out=int(early_pdl_out),
    )
    arg_ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(args_c))
    stream = cuda.CUstream(torch.cuda.current_stream(res_flat.device).cuda_stream)

    if use_pdl:
        cfg = cuda.CUlaunchConfig()
        cfg.gridDimX = m
        cfg.gridDimY = 1
        cfg.gridDimZ = 1
        cfg.blockDimX = threads
        cfg.blockDimY = 1
        cfg.blockDimZ = 1
        cfg.sharedMemBytes = 0
        cfg.hStream = stream
        attr = cuda.CUlaunchAttribute()
        attr.id = cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [attr]
        cfg.numAttrs = 1
        (err,) = cuda.cuLaunchKernelEx(cfg, fn, ctypes.addressof(arg_ptrs), 0)
        assert err == cuda.CUresult.CUDA_SUCCESS, f"cuLaunchKernelEx failed: {err}"
    else:
        (err,) = cuda.cuLaunchKernel(
            fn, m, 1, 1, threads, 1, 1, 0, stream, ctypes.addressof(arg_ptrs), 0
        )
        assert err == cuda.CUresult.CUDA_SUCCESS, f"cuLaunchKernel failed: {err}"


def default_ob_kplane_sm107_tactic(
    rows: int,
) -> Tuple[int, Tuple[int, int], Tuple[int, int], torch.dtype, int, int]:
    """Return ``(planes, tile, cluster, torch.float32, prewait_k, early_pdl_mode)`` for SM107 O-B."""
    if rows <= 64:
        return 5, (256, 64), (2, 1), torch.float32, 8, 4
    if rows <= 128:
        return 4, (256, 128), (4, 1), torch.float32, 6, 4
    return 4, (256, 192), (4, 1), torch.float32, 4, 4


def ob_mhc_kplane_sm107_compiled(
    dev: torch.device,
    rows: int,
    n_out: int,
    k_dim: int,
    *,
    residual_after_wait: bool = False,
) -> bool:
    """Whether the FP32 K-plane O-B GEMM, scratch, and NVRTC consumer are already ready for capture."""
    planes, tile, cluster, pdtype, pw_k, epdl_mode = default_ob_kplane_sm107_tactic(rows)
    gemm_key = (dev.index, n_out, k_dim, planes, tile, cluster, pdtype, "m", True, pw_k, epdl_mode, False)
    scratch_key = (dev.index, planes, rows, n_out, pdtype)
    pcn_key = (planes, 0, 0, int(not residual_after_wait), 0, 0)
    return gemm_key in _KPFAST_COMPILED and scratch_key in _PLANE_SCRATCH and pcn_key in _NVRTC_CACHE
