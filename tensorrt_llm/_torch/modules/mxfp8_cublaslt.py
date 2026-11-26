# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in cuBLASLt route for SM107 MXFP8 GEMMs of prefill-sized row counts.

``TRTLLM_MXFP8_CUBLASLT_MIN_M=<rows>`` runs MXFP8 x MXFP8 GEMMs from that many rows on cuBLASLt (``torch._scaled_mm``
with UE8M0 block-32 scales); ``TRTLLM_MXFP8_CUBLASLT_GRAPH_MIN_M=<rows>`` is the threshold inside breakable CUDA
graph regions, whose warm-up, capture and eager breaks all see it. Both operands keep the CUTLASS 128x4-interleaved
scale layout, which is cuBLASLt's blocked MX layout. 0 (default) keeps the native GEMMs.
"""

import ctypes
import os
from typing import Optional

import torch

from tensorrt_llm.logger import logger

_MIN_M = int(os.environ.get("TRTLLM_MXFP8_CUBLASLT_MIN_M", "0"))
_GRAPH_MIN_M = int(os.environ.get("TRTLLM_MXFP8_CUBLASLT_GRAPH_MIN_M", "0"))
# Older cuBLASLt picks kernels slower than SM107's CuTe DSL GEMMs at these shapes.
_MIN_CUBLASLT_VERSION = 130800  # 13.8
_version = 0
_logged: set = set()


def _cublaslt_version() -> int:
    """``cublasLtGetVersion()`` of the cuBLASLt library torch's process bound, 0 while unknown."""
    global _version
    if _version <= 0:
        soname = f"libcublasLt.so.{(torch.version.cuda or '0').split('.')[0]}"
        try:
            library = ctypes.CDLL(soname, mode=os.RTLD_NOLOAD)
            library.cublasLtGetVersion.restype = ctypes.c_size_t
            _version = int(library.cublasLtGetVersion())
        except (OSError, AttributeError):
            _version = 0
    return _version


def _log_once(key: tuple, message: str, warning: bool = False) -> None:
    if key not in _logged:
        _logged.add(key)
        (logger.warning if warning else logger.info)(message)


def _scale_numel(rows: int, depth: int) -> int:
    return -(-rows // 128) * 128 * (-(-(depth // 32) // 4) * 4)


def maybe_cublaslt_mxfp8_gemm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    *,
    tag: str = "mxfp8",
) -> Optional[torch.Tensor]:
    """``act [M, K] @ weight [N, K]^T`` on cuBLASLt for a unit alpha from the row thresholds, else None.

    The result goes into ``out`` when it is given; an ``out`` cuBLASLt cannot write keeps the native GEMM.
    """
    if _MIN_M <= 0 and _GRAPH_MIN_M <= 0:
        return None
    from ..pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph

    in_graph = is_in_breakable_cuda_graph()
    min_m = _GRAPH_MIN_M if in_graph else _MIN_M
    if min_m <= 0 or act.dim() != 2 or act.shape[0] < min_m:
        return None
    rows, depth = act.shape
    columns = weight.shape[0]
    if (
        out_dtype != torch.bfloat16
        or act.dtype != torch.float8_e4m3fn
        or weight.dtype != torch.float8_e4m3fn
        or weight.dim() != 2
        or weight.shape[1] != depth
        or depth % 128
        or columns % 128
        or act_scale.numel() != _scale_numel(rows, depth)
        or weight_scale.numel() != _scale_numel(columns, depth)
    ):
        return None
    if out is not None and not (
        out.shape == (rows, columns)
        and out.dtype == out_dtype
        and out.device == act.device
        and out.is_contiguous()
    ):
        return None
    version = _cublaslt_version()
    if version < _MIN_CUBLASLT_VERSION:
        _log_once(
            ("old", version),
            f"TRTLLM_MXFP8_CUBLASLT: cuBLASLt {version} is older than {_MIN_CUBLASLT_VERSION}; "
            "MXFP8 GEMMs stay on the native kernels",
            warning=True,
        )
        return None
    a_scale = act_scale.view(torch.float8_e8m0fnu).reshape(-1)
    b_scale = weight_scale.view(torch.float8_e8m0fnu).reshape(-1)
    if out is None:
        output = torch._scaled_mm(act, weight.t(), a_scale, b_scale, out_dtype=out_dtype)
    else:
        output = torch._scaled_mm(act, weight.t(), a_scale, b_scale, out_dtype=out_dtype, out=out)
    _log_once(
        (tag, columns, depth, in_graph),
        f"TRTLLM_MXFP8_CUBLASLT: {tag} MXFP8 GEMM [N {columns}, K {depth}] on cuBLASLt {version} "
        f"from {min_m} rows{' in breakable graphs' if in_graph else ''}",
    )
    return output
