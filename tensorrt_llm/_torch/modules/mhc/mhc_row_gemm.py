# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The mHC mixer GEMM + sum of squares of decode rows as one CTA per row and output column (NVRTC, first eager call).

Bit for bit ``torch.ops.trtllm.mhc_gemm_sqrsum_fma`` with ``tile_n=1``: every thread accumulates the same K elements in
the same order and the reductions are the same. The CTA's weight row reaches shared memory in one bulk copy and every
activation load of a thread is in flight at once. Launched in stream order; it releases its dependents (bigfuse) once
its loads are issued.
"""

from __future__ import annotations

import ctypes
import threading
from typing import Optional

import torch

# Reduction lengths served (mult x hidden: 4 x 4096, 5120 or 7168), in 1024-element steps.
K_ITERS = (16, 20, 28)

_SRC = r"""
typedef unsigned long long u64;

template <int K_ITERS>
__device__ __forceinline__ void row_gemm(const unsigned short* __restrict__ X, const float* __restrict__ W_T,
                                         float* __restrict__ Y, float* __restrict__ R, int N) {
  constexpr int BLOCK_SIZE = 256, WARP_SIZE = 32, NUM_WARPS = BLOCK_SIZE / WARP_SIZE, K_VEC = 4;
  constexpr int K_STEP = BLOCK_SIZE * K_VEC;
  constexpr int K = K_ITERS * K_STEP;
  extern __shared__ __align__(128) float s_w[];
  __shared__ __align__(8) u64 s_bar;
  __shared__ float s_warp[NUM_WARPS][2];
  const int tid = threadIdx.x, warp_id = tid / WARP_SIZE, lane = tid % WARP_SIZE;
  const int row = blockIdx.x, col = blockIdx.y;
  const bool do_sqr = col == 0;
  const unsigned bar = (unsigned)__cvta_generic_to_shared(&s_bar);
  if (tid == 0) {
    const unsigned dst = (unsigned)__cvta_generic_to_shared(s_w);
    const unsigned bytes = K * 4u;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"((u64)(W_T + (long long)col * K)), "r"(bytes), "r"(bar) : "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const unsigned short* x_row = X + (long long)row * K + tid * K_VEC;
  unsigned xp[K_ITERS][2];
#pragma unroll
  for (int i = 0; i < K_ITERS; i++)
    asm volatile("ld.global.cs.v2.b32 {%0, %1}, [%2];" : "=r"(xp[i][0]), "=r"(xp[i][1]) : "l"(x_row + i * K_STEP));
  asm volatile("griddepcontrol.launch_dependents;" :::);
  unsigned landed;
  do {
    asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.b32 %0, 1, 0, P; }"
                 : "=r"(landed) : "r"(bar), "r"(0u) : "memory");
  } while (!landed);
  float acc = 0.0f, sqr = 0.0f;
#pragma unroll
  for (int i = 0; i < K_ITERS; i++) {
    float xv0, xv1, xv2, xv3;
    asm volatile("{ .reg .b32 t0, t1, t2, t3;\n\t prmt.b32 t0, %4, %5, %6;\n\t prmt.b32 t1, %4, %5, %7;\n\t"
                 " prmt.b32 t2, %4, %8, %6;\n\t prmt.b32 t3, %4, %8, %7;\n\t mov.b32 %0, t0;\n\t mov.b32 %1, t1;\n\t"
                 " mov.b32 %2, t2;\n\t mov.b32 %3, t3; }"
                 : "=f"(xv0), "=f"(xv1), "=f"(xv2), "=f"(xv3)
                 : "r"(0), "r"(xp[i][0]), "r"(0x5410), "r"(0x7610), "r"(xp[i][1]));
    if (do_sqr) {
      sqr = fmaf(xv0, xv0, sqr);
      sqr = fmaf(xv1, xv1, sqr);
      sqr = fmaf(xv2, xv2, sqr);
      sqr = fmaf(xv3, xv3, sqr);
    }
    const float4 w = *reinterpret_cast<const float4*>(&s_w[i * K_STEP + tid * K_VEC]);
    acc = fmaf(xv0, w.x, acc);
    acc = fmaf(xv1, w.y, acc);
    acc = fmaf(xv2, w.z, acc);
    acc = fmaf(xv3, w.w, acc);
  }
#pragma unroll
  for (int off = WARP_SIZE / 2; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  if (do_sqr) {
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) sqr += __shfl_xor_sync(0xffffffffu, sqr, off);
  }
  if (lane == 0) {
    s_warp[warp_id][0] = acc;
    if (do_sqr) s_warp[warp_id][1] = sqr;
  }
  __syncthreads();
  if (tid == 0) {
    float val = 0.0f;
#pragma unroll
    for (int w = 0; w < NUM_WARPS; w++) val += s_warp[w][0];
    Y[(long long)row * N + col] = val;
    if (do_sqr) {
      float sq = 0.0f;
#pragma unroll
      for (int w = 0; w < NUM_WARPS; w++) sq += s_warp[w][1];
      R[row] = sq;
    }
  }
}

#define ROW_GEMM(I) \
  extern "C" __global__ void __launch_bounds__(256) mhc_row_gemm_##I( \
      const unsigned short* X, const float* W_T, float* Y, float* R, int N) { row_gemm<I>(X, W_T, Y, R, N); }
ROW_GEMM(16)
ROW_GEMM(20)
ROW_GEMM(28)
"""


class _Module:
    def __init__(self, device_index: int):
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
                raise RuntimeError(f"mhc_row_gemm: {err}")
            return res[1] if len(res) == 2 else res[1:]

        self._cu, self._check = cu, check
        prog = check(nvrtc.nvrtcCreateProgram(_SRC.encode(), b"mhc_row_gemm.cu", 0, [], []))
        major, minor = torch.cuda.get_device_capability(device_index)
        opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"-std=c++17"]
        if nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            size = check(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("mhc_row_gemm: NVRTC failed:\n" + log.decode(errors="replace"))
        cubin = b" " * check(nvrtc.nvrtcGetCUBINSize(prog))
        check(nvrtc.nvrtcGetCUBIN(prog, cubin))
        nvrtc.nvrtcDestroyProgram(prog)
        # cuModuleLoadData needs the device's primary context current.
        torch.zeros(1, device=torch.device("cuda", device_index))
        self.module = check(cu.cuModuleLoadData(cubin))
        self.fns = {}
        for iters in K_ITERS:
            fn = check(cu.cuModuleGetFunction(self.module, f"mhc_row_gemm_{iters}".encode()))
            attr = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            check(cu.cuFuncSetAttribute(fn, attr, iters * 1024 * 4))
            self.fns[iters] = fn
        self.carveout = {}

    def launch(self, iters: int, rows: int, cols: int, carveout: int, args) -> None:
        cu = self._cu
        fn = self.fns[iters]
        if self.carveout.get(iters) != carveout:
            attr = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
            self._check(cu.cuFuncSetAttribute(fn, attr, carveout if carveout > 0 else -1))
            self.carveout[iters] = carveout
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = rows, cols, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 256, 1, 1
        cfg.sharedMemBytes = iters * 1024 * 4
        cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        cfg.numAttrs = 0
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check(cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(ptrs), 0))


_modules: dict[int, _Module] = {}
_lock = threading.Lock()
_unavailable = False


def _module(device_index: int) -> Optional[_Module]:
    """The kernels, compiled at the first eager call (never inside a graph capture)."""
    global _unavailable
    module = _modules.get(device_index)
    if module is not None or _unavailable or torch.cuda.is_current_stream_capturing():
        return module
    with _lock:
        module = _modules.get(device_index)
        if module is None:
            try:
                module = _Module(device_index)
            except (RuntimeError, ImportError) as e:
                _unavailable = True
                from tensorrt_llm.logger import logger

                logger.warning(f"mHC row-per-CTA mixer GEMM unavailable ({e})")
                return None
            _modules[device_index] = module
    return module


def supports(k: int) -> bool:
    return k % 1024 == 0 and k // 1024 in K_ITERS


def mhc_gemm_rms_row(
    x: torch.Tensor, w_t: torch.Tensor, *, smem_carveout: int = 0
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """``(y_acc [M, N] fp32, r_acc [M] fp32)`` of BF16 ``x [M, K]`` and FP32 ``w_t [N, K]``, as
    ``mhc_gemm_rms_fma_cuda(..., tile_n=1)`` computes them; None when this kernel cannot serve the call.
    ``smem_carveout``: in percent (0: the driver's choice)."""
    m, k = x.shape
    n = w_t.shape[0]
    if (
        not supports(k)
        or x.dtype != torch.bfloat16
        or w_t.dtype != torch.float32
        or w_t.shape[1] != k
        or not (x.is_contiguous() and w_t.is_contiguous())
        or x.data_ptr() % 8
        or w_t.data_ptr() % 16
    ):
        return None
    module = _module(x.device.index)
    if module is None:
        return None
    y_acc = torch.empty((m, n), dtype=torch.float32, device=x.device)
    r_acc = torch.empty((m,), dtype=torch.float32, device=x.device)
    args = [
        ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(w_t.data_ptr()), ctypes.c_uint64(y_acc.data_ptr()),
        ctypes.c_uint64(r_acc.data_ptr()), ctypes.c_int32(n),
    ]  # fmt: skip
    module.launch(k // 1024, m, n, smem_carveout, args)
    return y_acc, r_acc
