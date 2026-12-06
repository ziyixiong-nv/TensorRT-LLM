# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``rms_norm_mxfp8`` of a decode step with a warp per row (NVRTC, first eager call): each lane owns whole
32-column MX blocks, so a block's amax needs no shuffles; the sum of squares runs in another order."""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Optional

import torch

# Prefill chunks keep the Triton kernel: with a warp per row they run fewer rows in flight per SM.
MAX_ROWS = 1024  # 1K
# Two MX blocks per lane.
MAX_WIDTH = 2048  # 2K
_WARPS = 4

_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ void unpack8(uint4 u, float* f) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 t = __bfloat1622float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

// One warp per row; lane l owns the 32-column MX blocks l, l + 32, ...
extern "C" __global__ void __launch_bounds__(256) rms_norm_mxfp8_warp(
    const __nv_bfloat16* __restrict__ x, long long stride, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y, unsigned char* __restrict__ q, unsigned char* __restrict__ s, int m, int n,
    float eps, int store_norm) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int nb = n >> 5;
  const int padded = (m + 127) / 128 * 128;
  float wv[MAXB][32];
#pragma unroll
  for (int j = 0; j < MAXB; ++j) {
    const int b = lane + 32 * j;
    if (b < nb) {
      const uint4* src = reinterpret_cast<const uint4*>(w + b * 32);
#pragma unroll
      for (int k = 0; k < 4; ++k) unpack8(__ldg(src + k), &wv[j][8 * k]);
    }
  }
#ifdef USE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const bool live = row < m;
  float v[MAXB][32];
  float acc = 0.f;
  if (live) {
    uint4 r[MAXB][4];
#pragma unroll
    for (int j = 0; j < MAXB; ++j) {
      const int b = lane + 32 * j;
      if (b < nb) {
        const uint4* src = reinterpret_cast<const uint4*>(x + (long long)row * stride + b * 32);
#pragma unroll
        for (int k = 0; k < 4; ++k) r[j][k] = src[k];
      }
    }
#pragma unroll
    for (int j = 0; j < MAXB; ++j) {
      const int b = lane + 32 * j;
      if (b < nb) {
#pragma unroll
        for (int k = 0; k < 4; ++k) unpack8(r[j][k], &v[j][8 * k]);
#pragma unroll
        for (int i = 0; i < 32; ++i) acc = __fadd_rn(acc, __fmul_rn(v[j][i], v[j][i]));
      }
    }
  }
#ifdef USE_PDL
  asm volatile("griddepcontrol.launch_dependents;");
#endif
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
  const float inv = rsqrtf(__fdiv_rn(acc, (float)n) + eps);
#pragma unroll
  for (int j = 0; j < MAXB; ++j) {
    const int b = lane + 32 * j;
    if (b >= nb) continue;
    int e = 0;
    if (live) {
      float nv[32];
      unsigned int packed[16];
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i += 2) {
        __nv_bfloat16 lo = __float2bfloat16_rn(__fmul_rn(__fmul_rn(v[j][i], inv), wv[j][i]));
        __nv_bfloat16 hi = __float2bfloat16_rn(__fmul_rn(__fmul_rn(v[j][i + 1], inv), wv[j][i + 1]));
        nv[i] = __bfloat162float(lo);
        nv[i + 1] = __bfloat162float(hi);
        packed[i / 2] = (unsigned int)__bfloat16_as_ushort(lo) | ((unsigned int)__bfloat16_as_ushort(hi) << 16);
        amax = fmaxf(amax, fmaxf(fabsf(nv[i]), fabsf(nv[i + 1])));
      }
      if (store_norm) {
        uint4* dst = reinterpret_cast<uint4*>(y + (long long)row * n + b * 32);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          dst[k] = make_uint4(packed[4 * k], packed[4 * k + 1], packed[4 * k + 2], packed[4 * k + 3]);
      }
      // UE8M0 scale and its reciprocal as the Triton kernel and mxfp8_quantize compute them.
      const float scale = __fmul_rn(amax, 1.0f / 448.0f);
      const int bits = __float_as_int(scale);
      e = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0);
      e = scale <= 0x1p-127f ? 0 : min(e, 254);
      const float rcp = amax == 0.f ? 0.f : __int_as_float((254 - e) << 23);
      unsigned int words[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        __nv_fp8x2_storage_t a = __nv_cvt_float2_to_fp8x2(
            make_float2(__fmul_rn(nv[4 * k], rcp), __fmul_rn(nv[4 * k + 1], rcp)), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t c = __nv_cvt_float2_to_fp8x2(
            make_float2(__fmul_rn(nv[4 * k + 2], rcp), __fmul_rn(nv[4 * k + 3], rcp)), __NV_SATFINITE, __NV_E4M3);
        words[k] = (unsigned int)a | ((unsigned int)c << 16);
      }
      uint4* qd = reinterpret_cast<uint4*>(q + (long long)row * n + b * 32);
      qd[0] = make_uint4(words[0], words[1], words[2], words[3]);
      qd[1] = make_uint4(words[4], words[5], words[6], words[7]);
    }
    // CUTLASS 128x4 scale layout; rows up to the next multiple of 128 get zero scales.
    if (row < padded)
      s[(row / 128) * nb * 128 + (b / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + b % 4] =
          (unsigned char)e;
  }
}
"""


class _Kernel:
    def __init__(self, device_index: int, blocks_per_lane: int, pdl: bool):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        def check(res):
            err = res[0]
            ok = (
                err == cu.CUresult.CUDA_SUCCESS
                if isinstance(err, cu.CUresult)
                else err == nvrtc.nvrtcResult.NVRTC_SUCCESS
            )
            if not ok:
                raise RuntimeError(f"rms_norm_mxfp8_warp: {err}")
            return res[1] if len(res) == 2 else res[1:]

        self._cu, self._check = cu, check
        prog = check(nvrtc.nvrtcCreateProgram(_SRC.encode(), b"rms_norm_mxfp8_warp.cu", 0, [], []))
        major, minor = torch.cuda.get_device_capability(device_index)
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
        opts = [
            f"--gpu-architecture=sm_{major}{minor}a".encode(),
            b"-std=c++17",
            f"--include-path={cuda_home}/include".encode(),
            f"-DMAXB={blocks_per_lane}".encode(),
        ]
        if pdl:
            opts.append(b"-DUSE_PDL")
        if nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            size = check(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(
                "rms_norm_mxfp8_warp: NVRTC failed:\n" + log.decode(errors="replace")
            )
        cubin = b" " * check(nvrtc.nvrtcGetCUBINSize(prog))
        check(nvrtc.nvrtcGetCUBIN(prog, cubin))
        nvrtc.nvrtcDestroyProgram(prog)
        # cuModuleLoadData needs the device's primary context current.
        torch.zeros(1, device=torch.device("cuda", device_index))
        self.module = check(cu.cuModuleLoadData(cubin))
        self.fn = check(cu.cuModuleGetFunction(self.module, b"rms_norm_mxfp8_warp"))
        self.pdl = pdl

    def launch(self, rows: int, args) -> None:
        cu = self._cu
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (rows + _WARPS - 1) // _WARPS, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 32 * _WARPS, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        cfg.numAttrs = 0
        if self.pdl:
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attr.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check(cu.cuLaunchKernelEx(cfg, self.fn, ctypes.addressof(ptrs), 0))


_kernels: dict[tuple[int, int, bool], _Kernel] = {}
_lock = threading.Lock()
_unavailable = False


def _kernel(device_index: int, blocks_per_lane: int, pdl: bool) -> Optional[_Kernel]:
    """The kernel, compiled at the first eager call (never inside a graph capture)."""
    global _unavailable
    key = (device_index, blocks_per_lane, pdl)
    kernel = _kernels.get(key)
    if kernel is not None or _unavailable or torch.cuda.is_current_stream_capturing():
        return kernel
    with _lock:
        kernel = _kernels.get(key)
        if kernel is None:
            try:
                kernel = _Kernel(*key)
            except (RuntimeError, ImportError) as e:
                _unavailable = True
                from tensorrt_llm.logger import logger

                logger.warning(f"CSA2 warp-per-row q-norm kernel unavailable ({e})")
                return None
            _kernels[key] = kernel
    return kernel


def rms_norm_mxfp8_warp(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, normalized: bool, pdl: bool
) -> Optional[tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]]:
    """``rms_norm_mxfp8(x, weight, eps, normalized=normalized)`` for up to ``MAX_ROWS`` rows, or None to leave the
    call to the Triton kernel (another shape or layout, or no compiled kernel)."""
    rows, width = x.shape
    if (
        not 0 < rows <= MAX_ROWS
        or width > MAX_WIDTH
        or (x.stride(0) * x.element_size()) % 16
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
    ):
        return None
    kernel = _kernel(x.device.index, (width // 32 + 31) // 32, pdl)
    if kernel is None:
        return None
    padded = (rows + 127) // 128 * 128
    output = torch.empty((rows, width), device=x.device, dtype=x.dtype) if normalized else None
    quantized = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(padded * (width // 32), device=x.device, dtype=torch.uint8)
    args = [
        ctypes.c_uint64(x.data_ptr()), ctypes.c_int64(x.stride(0)), ctypes.c_uint64(weight.data_ptr()),
        ctypes.c_uint64((quantized if output is None else output).data_ptr()), ctypes.c_uint64(quantized.data_ptr()),
        ctypes.c_uint64(scales.data_ptr()), ctypes.c_int32(rows), ctypes.c_int32(width), ctypes.c_float(eps),
        ctypes.c_int32(int(normalized)),
    ]  # fmt: skip
    kernel.launch(padded, args)
    return output, quantized, scales
