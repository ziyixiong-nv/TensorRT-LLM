# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 (Rubin) CuTe-DSL persistent K64 MXFP8 dense GEMM for verified DS-V4.1 shapes."""

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL
from tensorrt_llm._utils import get_sm_version

_CTX_GEMM_COMPILED: dict = {}
_UNIT_ALPHA: dict = {}


def _get_unit_alpha(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else 0
    alpha = _UNIT_ALPHA.get(idx)
    if alpha is None:
        alpha = _UNIT_ALPHA[idx] = torch.ones(1, dtype=torch.float32, device=device)
    return alpha


def _select_sm107_ctx_tactic(m: int, n: int, k: int) -> Optional[Tuple]:
    """Return ``(mma_tiler, mma_inst, cluster, swap_ab, raster, swizzle, use_clc, preload_k)`` or None."""
    # O-B [M, 8192] x [5120, 8192]^T
    if n == 5120 and k == 8192:
        if 6145 <= m <= 12288:
            return ((256, 256, 128), (256, 256, 64), (2, 1), False, "n", 1, True, 1)
        if 1401 <= m <= 1728:
            return ((512, 192, 128), (256, 192, 64), (4, 1), True, "m", 1, False, 1)
        if 128 <= m <= 256:
            return ((256, 64, 128), (256, 64, 64), (2, 1), True, "m", 1, False, 1)
        return None
    # QKV-A [M, 5120] x [1792, 5120]^T
    if n == 1792 and k == 5120:
        if m >= 26624:
            return ((512, 256, 128), (256, 256, 64), (2, 1), False, "n", 1, True, 2)
        if m >= 8192:
            return ((256, 256, 128), (256, 256, 64), (2, 1), False, "n", 1, True, 1)
        if 257 <= m <= 512:
            return ((256, 64, 128), (256, 64, 64), (4, 1), False, "m", 1, False, 1)
        if 128 <= m <= 256:
            return ((256, 64, 128), (256, 64, 64), (2, 1), True, "m", 1, False, 1)
        return None
    # DS-V4.1 IndexQ [M, 1280] x [4096, 1280]^T
    if n == 4096 and k == 1280 and m >= 4096:
        return ((256, 256, 128), (256, 256, 64), (2, 1), False, "n", 1, True, 1)
    # IndexQ [M, 1536] x [1280, 1536]^T
    if n == 1280 and k == 1536 and m >= 8192:
        return ((256, 256, 128), (256, 256, 64), (2, 1), False, "n", 1, True, 1)
    return None


def _compile_sm107_ctx_tactic(device: torch.device, tactic: Tuple):
    pdl_on = bool(TRTLLM_ENABLE_PDL)
    idx = device.index if device.index is not None else 0
    key = (idx, tactic, pdl_on)
    fn = _CTX_GEMM_COMPILED.get(key)
    if fn is not None:
        return fn

    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils

    from ..blackwell.utils import make_ptr
    from .dense_blockscaled_gemm_persistent import Sm107BlockScaledPersistentDenseGemmKernel

    tiler, inst, cluster, swap_ab, raster, swizzle, use_clc, pk = tactic
    alpha = _get_unit_alpha(device)
    hw = utils.HardwareInfo()
    sched = utils.ClcDynamicPersistentTileScheduler if use_clc else None

    a0 = torch.empty((1024, 5120), dtype=torch.float8_e4m3fn, device=device)
    b0 = torch.empty((5120, 5120), dtype=torch.float8_e4m3fn, device=device)
    sa0 = torch.empty(1024 * 160, dtype=torch.uint8, device=device)
    sb0 = torch.empty(5120 * 160, dtype=torch.uint8, device=device)
    c0 = torch.empty((1024, 5120), dtype=torch.bfloat16, device=device)
    if swap_ab:
        c0 = c0.permute(1, 0)

    a_ptr = make_ptr(
        cutlass.Float8E4M3FN,
        b0.data_ptr() if swap_ab else a0.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    b_ptr = make_ptr(
        cutlass.Float8E4M3FN,
        a0.data_ptr() if swap_ab else b0.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    sa_ptr = make_ptr(
        cutlass.Float8E8M0FNU,
        sb0.data_ptr() if swap_ab else sa0.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    sb_ptr = make_ptr(
        cutlass.Float8E8M0FNU,
        sa0.data_ptr() if swap_ab else sb0.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    c_ptr = make_ptr(cutlass.BFloat16, c0.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    gemm = Sm107BlockScaledPersistentDenseGemmKernel(
        32,
        inst,
        tiler,
        cluster,
        prefetch_dist=0,
        swizzle_size=swizzle,
        raster_order=raster,
        scheduler_type=sched,
        alpha_is_one=True,
        pdl_preload_operand=("a" if swap_ab else "b") if (pdl_on and pk > 0) else "none",
        pdl_preload_k=pk if pdl_on else 0,
        early_launch_dependents=pdl_on,
    )
    active = hw.get_max_active_clusters(cluster[0] * cluster[1])
    fn = cute.compile(
        gemm.wrapper,
        5120 if swap_ab else 1024,
        1024 if swap_ab else 5120,
        5120,
        40 if swap_ab else 8,
        8 if swap_ab else 40,
        40,
        1,
        a_ptr,
        b_ptr,
        sa_ptr,
        sb_ptr,
        c_ptr,
        cute.runtime.from_dlpack(alpha),
        0,
        active,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        swap_ab,
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _CTX_GEMM_COMPILED[key] = fn
    return fn


def sm107_ctx_mxfp8_gemm_compiled(device: torch.device, m: int, n: int, k: int) -> bool:
    tactic = _select_sm107_ctx_tactic(m, n, k)
    if tactic is None:
        return False
    idx = device.index if device.index is not None else 0
    return (idx, tactic, bool(TRTLLM_ENABLE_PDL)) in _CTX_GEMM_COMPILED and idx in _UNIT_ALPHA


def sm107_ctx_mxfp8_gemm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Run unit-scale SM107 persistent K64 MXFP8 GEMM for verified shapes, else return None."""
    if (
        get_sm_version() != 107
        or out_dtype != torch.bfloat16
        or act.dim() != 2
        or weight.dim() != 2
        or act.dtype != torch.float8_e4m3fn
        or weight.dtype != torch.float8_e4m3fn
        or not (
            act.is_contiguous()
            and weight.is_contiguous()
            and act_scale.is_contiguous()
            and weight_scale.is_contiguous()
        )
    ):
        return None

    m, k = act.shape
    n = weight.shape[0]
    if (
        weight.shape[1] != k
        or k % 128 != 0
        or n % 128 != 0
        or act.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
        or act_scale.data_ptr() % 16 != 0
        or weight_scale.data_ptr() % 16 != 0
    ):
        return None
    if out is not None and not (
        out.shape == (m, n)
        and out.dtype == out_dtype
        and out.device == act.device
        and out.is_contiguous()
        and out.data_ptr() % 16 == 0
    ):
        return None

    tactic = _select_sm107_ctx_tactic(m, n, k)
    if tactic is None:
        return None

    dev = act.device
    idx = dev.index if dev.index is not None else 0
    key = (idx, tactic, bool(TRTLLM_ENABLE_PDL))
    if torch.cuda.is_current_stream_capturing() and (
        key not in _CTX_GEMM_COMPILED or idx not in _UNIT_ALPHA
    ):
        return None

    fn = _compile_sm107_ctx_tactic(dev, tactic)
    alpha = _get_unit_alpha(dev)
    swap_ab = tactic[3]
    output = out if out is not None else torch.empty((m, n), dtype=out_dtype, device=dev)

    km, kn = (n, m) if swap_ab else (m, n)
    sfm = (km + 127) // 128
    sfn = (kn + 127) // 128
    sfk = (k // 32 + 3) // 4
    ka, kb, ksa, ksb = (
        (weight, act, weight_scale, act_scale) if swap_ab else (act, weight, act_scale, weight_scale)
    )
    fn(
        km,
        kn,
        k,
        sfm,
        sfn,
        sfk,
        ka.data_ptr(),
        kb.data_ptr(),
        ksa.data_ptr(),
        ksb.data_ptr(),
        output.data_ptr(),
        alpha,
        0,
    )
    return output
