# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 query normalization, native MXFP8 projections and the grouped O-A projection.

The grouped O-A projection runs as batched MXFP8 GEMMs when the grouped weight's 128x128 block scales are
powers of two: the same E4M3 weight then has exact UE8M0 1x32 scales, and the attention output is quantized
to MXFP8 instead of 1x128 FP8 blocks.
"""

from functools import cache
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.custom_ops.torch_custom_ops import mxfp8_gemm_autotuned
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._utils import get_sm_version

if TYPE_CHECKING:
    from tensorrt_llm._torch.modules.linear import Linear


def native_mxfp8_gemm(
    linear: "Linear",
    activation: torch.Tensor,
    scales: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    weight_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Consume prequantized input: SM107's prefill-sized GEMM for an opted-in ``linear``, else the
    native projection's startup tactic cache."""
    from tensorrt_llm._torch.modules.linear import _mxfp8_prefill_gemm_sm107

    weight = linear.weight if weight is None else weight
    weight_scale = linear.weight_scale if weight_scale is None else weight_scale
    output = _mxfp8_prefill_gemm_sm107(linear, activation, scales, weight, weight_scale)
    if output is not None:
        return output
    gemm = (
        torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned
        if linear.quant_method.needs_native_autotune
        else torch.ops.trtllm.mxfp8_mxfp8_gemm
    )
    return gemm(
        activation,
        scales,
        weight,
        weight_scale,
        linear._mxfp8_alpha,
        linear.dtype,
    )


@triton.jit
def _prefetch_share(BASE, BYTES, LINES: tl.constexpr):
    """Prefetch this program's share of the ``BYTES`` bytes at ``BASE`` into L2.

    Program ``p`` of ``P`` takes the 128-byte lines ``p, p + P, ...``; ``LINES`` covers
    every line once over all programs.
    """
    programs = tl.num_programs(0)
    offsets = (tl.program_id(0) + tl.arange(0, LINES) * programs).to(tl.int64) * 128
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.u32 $0, 0; }",
        "=r,l,r",
        [BASE + offsets, (offsets < BYTES).to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


def _prefetch_args(tensors, programs: int, enabled: bool, slots: int = 2) -> list:
    """``(base, bytes, lines)`` kernel arguments that spread each tensor over ``programs``.

    Unused slots, and every slot unless ``enabled``, get zero lines, which the kernels
    skip at compile time.
    """
    if len(tensors) > slots or not all(tensor.is_contiguous() for tensor in tensors):
        raise ValueError("L2 prefetch takes at most two contiguous tensors")
    args = []
    for tensor in tensors if enabled else ():
        size = tensor.numel() * tensor.element_size()
        lines = triton.cdiv(size, 128)
        args += [
            tensor.view(torch.uint8),
            size,
            triton.next_power_of_2(triton.cdiv(lines, programs)),
        ]
    while len(args) < 3 * slots:
        args += [None, 0, 0]
    return args


@triton.jit
def _touch_range(BASE, WORDS, acc, BLOCK: tl.constexpr):
    for start in range(tl.program_id(0) * BLOCK, WORDS, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        acc ^= tl.load(BASE + offsets, offsets < WORDS, 0)
    return acc


@triton.jit
def _l2_touch_kernel(A, A_WORDS, B, B_WORDS, C, C_WORDS, SINK, BLOCK: tl.constexpr):
    """Read every int32 word of three ranges, spread over the programs, so they land in L2."""
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    acc = _touch_range(A, A_WORDS, acc, BLOCK)
    acc = _touch_range(B, B_WORDS, acc, BLOCK)
    acc = _touch_range(C, C_WORDS, acc, BLOCK)
    # The per-program sink keeps the loads; nothing reads it.
    tl.store(SINK + tl.program_id(0), tl.sum(acc, 0))


def l2_touch(tensors: tuple[torch.Tensor, ...], sink: torch.Tensor, block: int = 2048) -> None:
    """Load up to three contiguous tensors on the current stream so later reads hit L2.

    Unlike ``prefetch.global.L2``, the loads cannot be dropped; ``sink`` (int32, one word per
    program) sizes the grid.
    """
    if len(tensors) > 3 or sink.dtype != torch.int32:
        raise ValueError("L2 touch takes at most three tensors and an int32 sink")
    args = []
    for tensor in tensors:
        size = tensor.numel() * tensor.element_size()
        if not tensor.is_contiguous() or size % 4:
            raise ValueError("L2 touch ranges must be contiguous whole int32 words")
        args += [tensor.view(torch.uint8).view(torch.int32), size // 4]
    while len(args) < 6:
        args += [sink, 0]
    _l2_touch_kernel[(sink.numel(),)](*args, sink, block, num_warps=8)


_PREFETCH_COMPILED = {}
# Per device: a word whose only use is to carry the TVM FFI stream into the prefetch launch.
_PREFETCH_ANCHOR: dict[int, torch.Tensor] = {}


def prefetch_output_weights(
    o_a_weight: torch.Tensor,
    o_b_weight: torch.Tensor,
    ctas: int,
    budget_ns: int,
) -> bool:
    """TMA-prefetch E4M3 O-A ``[groups, R, D]`` and O-B ``[hidden, groups*R]`` into L2 from
    ``ctas`` CTAs, each issuing for at most ``budget_ns``; False (nothing launched) if a capture
    would compile the kernel."""
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.csa2_weight_prefetch import Csa2WeightPrefetch
    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    shapes = tuple(
        (weight.numel() // weight.shape[-1], weight.shape[-1])
        for weight in (o_a_weight, o_b_weight)
    )
    device = o_a_weight.device
    key = (device.index, shapes)
    compiled = _PREFETCH_COMPILED.get(key)
    anchor = _PREFETCH_ANCHOR.get(device.index)
    if compiled is None or anchor is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        if anchor is None:
            anchor = _PREFETCH_ANCHOR[device.index] = torch.zeros(
                1, device=device, dtype=torch.int32
            )
        if compiled is None:
            pointers = (
                make_ptr(
                    cutlass.Float8E4M3FN,
                    weight.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                for weight in (o_a_weight, o_b_weight)
            )
            compiled = _PREFETCH_COMPILED[key] = cute.compile(
                Csa2WeightPrefetch(*shapes).run,
                *pointers,
                cute.runtime.from_dlpack(anchor),
                ctas,
                budget_ns,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
    compiled(o_a_weight.data_ptr(), o_b_weight.data_ptr(), anchor, ctas, budget_ns)
    return True


# QUANTIZE is a runtime value, so both modes run one compiled kernel and write the same BF16
# rows; it only masks the MXFP8 stores.
@triton.jit(do_not_specialize=["M", "QUANTIZE"])
def _rms_norm_mxfp8_kernel(
    X,
    W,
    Y,
    Q,
    S,
    M,
    QUANTIZE,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr,
    NORM: tl.constexpr,
    STORE_NORM: tl.constexpr,
    PA,
    PA_BYTES,
    PA_LINES: tl.constexpr,
    PB,
    PB_BYTES,
    PB_LINES: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    # Under PDL, the next projection's weights head for L2 while earlier kernels finish.
    if PA_LINES > 0:
        _prefetch_share(PA, PA_BYTES, PA_LINES)
    if PB_LINES > 0:
        _prefetch_share(PB, PB_BYTES, PB_LINES)
    if NORM:
        weight = tl.load(W + columns, columns < N, 0).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + row * STRIDE + columns, (row < M) & (columns < N), 0).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if NORM:
        inv = tl.rsqrt(tl.sum(x * x, 0) / N + EPS)
        normalized = ((x * inv) * weight).to(tl.bfloat16)
        if STORE_NORM:
            tl.store(Y + row * N + columns, normalized, (row < M) & (columns < N))
        # Quantization consumes the same rounded BF16 value as the separate norm.
        values = tl.reshape(normalized.to(tl.float32), (BLOCK // 32, 32))
    else:
        values = tl.reshape(x, (BLOCK // 32, 32))
    amax = tl.max(tl.abs(values), 1)
    scale = amax * (1.0 / 448.0)
    bits = scale.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exponent = tl.where(scale <= 2.0**-127, 0, tl.minimum(exponent, 254))
    reciprocal = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    reciprocal = tl.where(amax == 0, 0.0, reciprocal)
    quantized = (values * reciprocal[:, None]).to(tl.float8e4nv)
    quantize = QUANTIZE != 0
    tl.store(
        Q + row * N + columns,
        tl.reshape(quantized, (BLOCK,)),
        (row < M) & (columns < N) & quantize,
    )
    blocks = tl.arange(0, BLOCK // 32)
    # CUTLASS 128x4 scale layout, including initialized padding rows.
    offset = (
        (row // 128) * (N // 32) * 128
        + (blocks // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + blocks % 4
    )
    tl.store(S + offset, tl.where(row < M, exponent, 0).to(tl.uint8), (blocks < N // 32) & quantize)


@triton.jit
def _rms_norm_mxfp8_tile(
    Y,
    Q,
    S,
    M,
    row,
    inv,
    x,
    weight,
    B0: tl.constexpr,
    NB: tl.constexpr,
    N: tl.constexpr,
    STORE_NORM: tl.constexpr,
):
    """``_rms_norm_mxfp8_kernel``'s outputs for the 32-column blocks ``B0 .. B0 + NB - 1`` of one row."""
    blocks = B0 + tl.arange(0, NB)
    columns = blocks[:, None] * 32 + tl.arange(0, 32)[None, :]
    live = row < M
    normalized = ((x * inv) * weight).to(tl.bfloat16)
    if STORE_NORM:
        tl.store(Y + row * N + columns, normalized, live)
    values = normalized.to(tl.float32)
    amax = tl.max(tl.abs(values), 1)
    scale = amax * (1.0 / 448.0)
    bits = scale.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exponent = tl.where(scale <= 2.0**-127, 0, tl.minimum(exponent, 254))
    reciprocal = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    reciprocal = tl.where(amax == 0, 0.0, reciprocal)
    tl.store(Q + row * N + columns, (values * reciprocal[:, None]).to(tl.float8e4nv), live)
    offset = (
        (row // 128) * (N // 32) * 128
        + (blocks // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + blocks % 4
    )
    tl.store(S + offset, tl.where(live, exponent, 0).to(tl.uint8))


# One row per single-warp program: no padded columns and no cross-warp reduction.
@triton.jit(do_not_specialize=["M"])
def _rms_norm_mxfp8_row_kernel(
    X,
    W,
    Y,
    Q,
    S,
    M,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    NB1: tl.constexpr,
    NB2: tl.constexpr,
    PDL: tl.constexpr,
    STORE_NORM: tl.constexpr,
):
    row = tl.program_id(0)
    lanes = tl.arange(0, 32)
    columns1 = tl.arange(0, NB1)[:, None] * 32 + lanes[None, :]
    weight1 = tl.load(W + columns1).to(tl.float32)
    if NB2 > 0:
        columns2 = (NB1 + tl.arange(0, NB2))[:, None] * 32 + lanes[None, :]
        weight2 = tl.load(W + columns2).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()
    live = row < M
    x1 = tl.load(X + row * STRIDE + columns1, live, 0).to(tl.float32)
    sum_sq = tl.sum(tl.sum(x1 * x1, 1), 0)
    if NB2 > 0:
        x2 = tl.load(X + row * STRIDE + columns2, live, 0).to(tl.float32)
        sum_sq += tl.sum(tl.sum(x2 * x2, 1), 0)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    inv = tl.rsqrt(sum_sq / N + EPS)
    _rms_norm_mxfp8_tile(Y, Q, S, M, row, inv, x1, weight1, 0, NB1, N, STORE_NORM)
    if NB2 > 0:
        _rms_norm_mxfp8_tile(Y, Q, S, M, row, inv, x2, weight2, NB1, NB2, N, STORE_NORM)


def _row_program_blocks(width: int) -> tuple[int, int] | None:
    """The two power-of-two 32-column block counts of ``_rms_norm_mxfp8_row_kernel``'s tiles, if ``width`` splits so."""
    blocks = width // 32
    first = 1 << (blocks.bit_length() - 1)
    rest = blocks - first
    return (first, rest) if rest & (rest - 1) == 0 else None


def rms_norm_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    prefetch: tuple[torch.Tensor, ...] = (),
    normalized: bool = True,
    quantize: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return normalized BF16, E4M3 values and swizzled UE8M0 scales.

    The BF16 output preserves the indexer's independent input; without ``normalized``
    it is not stored and None is returned in its place, and without ``quantize`` neither
    are the E4M3 values and scales. Column slices of fused projections are supported
    without copying their row padding. Under PDL, the kernel pulls the (at most two)
    contiguous ``prefetch`` tensors into L2 before waiting on earlier kernels. Calls on SM107
    without a prefetch run a warp per row (``warp_norm``) up to ``warp_norm.MAX_ROWS`` rows and
    one row per single-warp program above.
    """
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.stride(1) != 1
        or x.shape[1] % 128
        or x.shape[1] > 8192
        or weight.shape != (x.shape[1],)
        or not weight.is_contiguous()
        or weight.device != x.device
        or weight.dtype != x.dtype
    ):
        raise ValueError("CSA2 fused norm requires CUDA BF16 rows with 128-aligned width <= 8192")
    if not (normalized or quantize):
        raise ValueError("CSA2 fused norm must store its BF16 rows or their MXFP8 copy")
    rows, width = x.shape
    if quantize and not prefetch and get_sm_version() == 107:
        from . import warp_norm

        if rows <= warp_norm.MAX_ROWS:
            result = warp_norm.rms_norm_mxfp8_warp(
                x, weight, eps, normalized=normalized, pdl=_pdl()
            )
            if result is not None:
                return result
        elif (tiles := _row_program_blocks(width)) is not None:
            padded = triton.cdiv(rows, 128) * 128
            output = (
                torch.empty((rows, width), device=x.device, dtype=x.dtype) if normalized else None
            )
            quantized = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
            scales = torch.empty(padded * (width // 32), device=x.device, dtype=torch.uint8)
            pdl = _pdl()
            _rms_norm_mxfp8_row_kernel[(padded,)](
                x,
                weight,
                quantized if output is None else output,
                quantized,
                scales,
                rows,
                width,
                x.stride(0),
                eps,
                *tiles,
                pdl,
                normalized,
                num_warps=1,
                enable_fp_fusion=False,
                launch_pdl=pdl,
            )
            return output, quantized, scales
    output = torch.empty((rows, width), device=x.device, dtype=x.dtype) if normalized else None
    quantized = scales = None
    programs = rows
    if quantize:
        # The scale layout's padding rows are written too.
        programs = triton.cdiv(rows, 128) * 128
        quantized = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
        scales = torch.empty(programs * (width // 32), device=x.device, dtype=torch.uint8)
    if rows:
        pdl = _pdl()
        _rms_norm_mxfp8_kernel[(programs,)](
            x,
            weight,
            quantized if output is None else output,
            # Unwritten outputs take same-typed views of the BF16 rows: one compiled kernel.
            quantized if quantized is not None else output.view(torch.float8_e4m3fn),
            scales if scales is not None else output.view(torch.uint8),
            rows,
            int(quantize),
            width,
            x.stride(0),
            eps,
            triton.next_power_of_2(width),
            pdl,
            True,
            normalized,
            *_prefetch_args(prefetch, programs, pdl),
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=pdl,
        )
    return output, quantized, scales


def mxfp8_quantize_rows(
    x: torch.Tensor, *, prefetch: tuple[torch.Tensor, ...] = ()
) -> tuple[torch.Tensor, torch.Tensor]:
    """``mxfp8_quantize(x, True)`` of BF16 rows: E4M3 values and swizzled UE8M0 scales.

    Scale rows past ``x`` up to the next multiple of 128 are written as zero. Under
    PDL, the kernel pulls the (at most two) contiguous ``prefetch`` tensors into L2
    before waiting on earlier kernels.
    """
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.stride(1) != 1
        or x.shape[1] % 128
        or x.shape[1] > 8192
    ):
        raise ValueError(
            "CSA2 row quantization requires CUDA BF16 rows with 128-aligned width <= 8192"
        )
    rows, width = x.shape
    padded_rows = triton.cdiv(rows, 128) * 128
    quantized = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(padded_rows * (width // 32), device=x.device, dtype=torch.uint8)
    if rows:
        pdl = _pdl()
        _rms_norm_mxfp8_kernel[(padded_rows,)](
            x,
            x,
            x,
            quantized,
            scales,
            rows,
            1,
            width,
            x.stride(0),
            0.0,
            triton.next_power_of_2(width),
            pdl,
            False,
            False,
            *_prefetch_args(prefetch, padded_rows, pdl),
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=pdl,
        )
    return quantized, scales


# Decode steps of up to this many rows run the attention projections (QKV-A, Q-B, O-B) without the
# FlashInfer CUTLASS GEMM. Their weights then stream from HBM, where it loses to the CuTe DSL GEMMs
# on GB300, while the autotuner compares the candidates with the weight resident in L2.
PROJECTION_CUTE_DSL_ROWS = 256


def projection_backends(rows: int, allowed_backends: tuple[str, ...]) -> tuple[str, ...]:
    """The MXFP8 GEMM candidates of a ``rows``-row projection (``PROJECTION_CUTE_DSL_ROWS``).

    Above ``SMALL_M_MAX_ROWS`` rows on SM107 the swap-AB candidate loads its first weight stages
    before waiting on the launch it depends on; its output is the same.
    """
    if rows > SMALL_M_MAX_ROWS and get_sm_version() == 107:
        allowed_backends = tuple(
            "cutedsl_swap_ab_wf" if backend == "cutedsl_swap_ab" else backend
            for backend in allowed_backends
        )
    if rows <= PROJECTION_CUTE_DSL_ROWS:
        kept = tuple(backend for backend in allowed_backends if backend != "flashinfer_cutlass")
        if kept:
            return kept
    return allowed_backends


def mxfp8_query_gemm(
    activation: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    allowed_backends: tuple[str, ...] | None = None,
) -> torch.Tensor:
    """Consume fused activation quantization using the existing GEMM tactic cache."""
    from tensorrt_llm._torch.custom_ops.mxfp8_gemm import MXFP8_DEFAULT_BACKENDS

    return mxfp8_gemm_autotuned(
        activation,
        scales,
        weight,
        weight_scale,
        torch.bfloat16,
        MXFP8_DEFAULT_BACKENDS if allowed_backends is None else allowed_backends,
    )


def mxfp8_linear_quantized(
    linear: "Linear",
    activation: torch.Tensor,
    scales: torch.Tensor,
    *,
    cute_min_rows: int | None = None,
    allowed_backends: tuple[str, ...] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``linear`` applied to an MXFP8-quantized activation, dispatched as its ``apply`` would.

    ``scales`` are the activation's CUTLASS-swizzled UE8M0 scales, as from
    ``mxfp8_quantize``; ``linear`` must use the CUTLASS MXFP8 method without bias. From
    ``cute_min_rows`` rows on, the native GEMM runs as the byte-identical persistent CuTe
    DSL GEMM (``dense_mxfp8_gemm``), which writes into ``out`` when given. The autotuned GEMM
    chooses among ``allowed_backends``, by default the linear's.
    """
    from tensorrt_llm._torch.modules.linear import (
        _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE,
        _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE,
    )

    method = linear.quant_method
    capture = _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
    tune = _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get()
    if method.uses_mxfp8_backend_autotune:
        return mxfp8_query_gemm(
            activation,
            scales,
            linear.weight,
            linear.weight_scale,
            allowed_backends=(
                linear.mxfp8_allowed_backends if allowed_backends is None else allowed_backends
            ),
        )
    if method.backend == "flashinfer" or (
        method.backend == "auto" and (tune or (method._flashinfer_autotuned and capture))
    ):
        return method._flashinfer_mxfp8(
            activation, scales, linear.weight, linear.weight_scale, linear.dtype
        )
    if cute_min_rows is not None:
        return dense_or_native_mxfp8_gemm(
            linear, activation, scales, min_rows=cute_min_rows, out=out
        )
    return native_mxfp8_gemm(linear, activation, scales)


# Rows from which eager context projections take SM107's K64 prefill GEMM; pass-graph warm runs
# below it compile the dense GEMM their captures replay.
_K64_MIN_ROWS = 4096  # 4K


def dense_or_native_mxfp8_gemm(
    linear: "Linear",
    activation: torch.Tensor,
    scales: torch.Tensor,
    *,
    min_rows: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``native_mxfp8_gemm`` of ``linear`` on the byte-identical persistent CuTe DSL GEMM
    (``dense_mxfp8_gemm``, which writes into ``out`` when given) from ``min_rows`` rows where its
    weight shape allows; a graph capture takes that GEMM only once an eager call compiled it.
    Eager calls from ``_K64_MIN_ROWS`` rows on SM107 run the K64 prefill GEMM instead (same
    operands, FP32 accumulation in another order)."""
    columns, depth = linear.weight.shape
    rows = activation.shape[0]
    usable_out = (
        out is not None
        and out.shape == (rows, columns)
        and out.dtype == torch.bfloat16
        and out.device == activation.device
        and out.is_contiguous()
        and out.data_ptr() % 16 == 0
    )
    if (
        rows >= max(min_rows, _K64_MIN_ROWS)
        and linear.dtype == torch.bfloat16
        and not torch.cuda.is_current_stream_capturing()
    ):
        from tensorrt_llm._torch.modules.linear import _mxfp8_prefill_gemm_sm107

        projected = _mxfp8_prefill_gemm_sm107(
            linear,
            activation,
            scales,
            linear.weight,
            linear.weight_scale,
            out=out if usable_out else None,
        )
        if projected is not None:
            return projected
    if (
        activation.shape[0] >= max(min_rows, 1)
        and linear.dtype == torch.bfloat16
        and columns % 256 == 0
        and depth % 128 == 0
        and linear.weight.is_contiguous()
        and linear.weight_scale.numel() == columns * depth // 32
        and (
            not torch.cuda.is_current_stream_capturing()
            or dense_mxfp8_gemm_compiled(activation.device, columns, depth, rows)
        )
    ):
        return dense_mxfp8_gemm(
            activation,
            scales,
            linear.weight,
            linear.weight_scale,
            linear._mxfp8_alpha,
            out=out,
        )
    return native_mxfp8_gemm(linear, activation, scales)


# Rows a small-M projection serves: decode with a handful of tokens per step.
SMALL_M_ROWS = 16
# Rows the small-M kernels take at most (attention TP on SM107 runs them that far).
SMALL_M_MAX_ROWS = 64
# Past this FP8 weight size the warp-MMA kernel's weight stream is slower than the tensor-core GEMM.
LOWM_MAX_WEIGHT_BYTES = 8 << 20  # 8 MiB
# On SM107 one row tile (<= 16 rows) streams attention TP4's 10 MiB Q-B and O-B faster on it.
LOWM_MAX_WEIGHT_BYTES_SM107 = 12 << 20  # 12 MiB


def lowm_max_weight_bytes(rows: int) -> int:
    """FP8 weight bytes up to which a projection of ``rows`` rows runs on the warp-MMA kernel."""
    if rows <= SMALL_M_ROWS and get_sm_version() == 107:
        return LOWM_MAX_WEIGHT_BYTES_SM107
    return LOWM_MAX_WEIGHT_BYTES


# FP32 partial sums and self-clearing tile counters per (device, call site, shape).
_SPLIT_K_WORKSPACES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _split_k_workspace(
    device: torch.device, name: str, columns: int, tiles: int, split_k: int, block_m: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Workspace of one call site, kept for the lifetime of the graphs that captured it."""
    key = (device, name, columns, tiles, split_k, block_m)
    workspace = _SPLIT_K_WORKSPACES.get(key)
    if workspace is None:
        workspace = (
            torch.empty(split_k * block_m * columns, device=device, dtype=torch.float32),
            torch.zeros(max(tiles, 1), device=device, dtype=torch.int32),
        )
        _SPLIT_K_WORKSPACES[key] = workspace
    return workspace


# Zero-padded UE8M0 activation scales of quantized small-M outputs, per call site.
_SMALL_M_SCALES: dict[tuple, torch.Tensor] = {}


def _small_m_scales(device: torch.device, name: str, columns: int) -> torch.Tensor:
    """CUTLASS 128x4 scale buffer of one 128-row tile; rows past the step stay zero."""
    key = (device, name, columns)
    scales = _SMALL_M_SCALES.get(key)
    if scales is None:
        scales = torch.zeros(128 * columns // 32, device=device, dtype=torch.uint8)
        _SMALL_M_SCALES[key] = scales
    return scales


def _pdl() -> bool:
    return get_env_enable_pdl() and get_sm_version() >= 90


@triton.jit
def _wait_prefetching(rows, span: tl.constexpr, LINES: tl.constexpr):
    """Prefetch ``span`` bytes from each row pointer into L2, then wait on earlier kernels.

    Weights do not depend on earlier kernels, so under PDL their HBM reads overlap them.
    """
    lines = tl.minimum(tl.arange(0, LINES), (span + 127) // 128 - 1)
    tl.inline_asm_elementwise(
        "mov.u32 $0, 0; prefetch.global.L2 [$1];",
        "=r,l",
        [rows[:, None] + lines[None, :] * 128],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.extra.cuda.gdc_wait()


@triton.jit
def _store_small_m_output(
    total,
    Y,
    SF,
    M,
    stride_ym,
    columns,
    COLUMNS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    """Store BF16 rows, or their MXFP8 quantization when the columns are one 1x32 block.

    The quantization matches ``mxfp8_quantize`` of the BF16 rows: E4M3 values in ``Y``
    and UE8M0 bytes in ``SF`` (CUTLASS 128x4 layout of a single 128-row tile).
    """
    rows = tl.arange(0, BLOCK_M)
    mask = rows[:, None] < M
    output = Y + rows[:, None] * stride_ym + columns[None, :]
    if QUANTIZE:
        values = total.to(tl.bfloat16).to(tl.float32)
        amax = tl.max(tl.abs(values), 1)
        scale = amax * (1.0 / 448.0)
        bits = scale.to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exponent = tl.where(scale <= 2.0**-127, 0, tl.minimum(exponent, 254))
        reciprocal = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
        reciprocal = tl.where(amax == 0, 0.0, reciprocal)
        tl.store(output, (values * reciprocal[:, None]).to(tl.float8e4nv), mask)
        block = tl.min(columns, 0) // 32
        offset = (block // 4) * 512 + (rows % 32) * 16 + (rows // 32) * 4 + block % 4
        tl.store(SF + offset, tl.where(rows < M, exponent, 0).to(tl.uint8))
    else:
        tl.store(output, total.to(tl.bfloat16), mask)


@triton.jit
def _split_k_epilogue(
    accumulator,
    Y,
    SF,
    P,
    C,
    M,
    stride_ym,
    columns,
    tile,
    part,
    COLUMNS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    """Store one K part; the last part of a tile adds all parts in a fixed order."""
    rows = tl.arange(0, BLOCK_M)
    mask = rows[:, None] < M
    if SPLIT_K == 1:
        _store_small_m_output(accumulator, Y, SF, M, stride_ym, columns, COLUMNS, BLOCK_M, QUANTIZE)
    else:
        partials = P + rows[:, None] * COLUMNS + columns[None, :]
        tl.store(partials + part * BLOCK_M * COLUMNS, accumulator, mask)
        tl.debug_barrier()
        if tl.atomic_add(C + tile, 1, sem="acq_rel", scope="gpu") == SPLIT_K - 1:
            total = tl.load(partials, mask, 0.0, cache_modifier=".cg")
            for index in tl.static_range(1, SPLIT_K):
                total += tl.load(
                    partials + index * BLOCK_M * COLUMNS, mask, 0.0, cache_modifier=".cg"
                )
            _store_small_m_output(total, Y, SF, M, stride_ym, columns, COLUMNS, BLOCK_M, QUANTIZE)
            tl.store(C + tile, 0)


@triton.jit
def _inverse_rope_block128_small_m_kernel(
    X,
    POS,
    CS,
    W,
    S,
    Y,
    SF,
    P,
    C,
    M,
    stride_xm,
    stride_ym,
    GROUPS: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    PDL: tl.constexpr,
    PREFETCH_LINES: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    """Y[M, g, :] = inverse_rope(X[M, g]) @ dequant(W[g])^T with block-128 FP8 weights.

    X holds BF16 attention output, heads of 512 channels whose last 64 carry GPT-J
    RoPE; those are rotated back in FP32 on load. Programs own BLOCK_N columns of one
    group and one of SPLIT_K slices of its heads, prefetched into L2 before waiting on
    earlier kernels under PDL. Each 128-wide K chunk is one weight scale block: its
    FP32 dot product is scaled once, as the block-128 BMM does, but the activation
    stays BF16 instead of being quantized to E4M3.
    """
    tile = tl.program_id(0)
    part = tl.program_id(1)
    group = tile // (R // BLOCK_N)
    local = (tile % (R // BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)
    weights = W + group * R * D + local[:, None] * D
    heads: tl.constexpr = D // 512 // SPLIT_K
    if PDL:
        _wait_prefetching(
            W + group * R * D + local * D + part * heads * 512, heads * 512, PREFETCH_LINES
        )
    rows = tl.arange(0, BLOCK_M)
    positions = tl.load(POS + rows, rows < M, 0)
    pairs = tl.arange(0, 64)
    rotary = (rows[:, None] < M) & (pairs >= 32)[None, :]
    trig = positions[:, None] * 64 + tl.where(pairs >= 32, pairs - 32, 0)[None, :]
    # Pairs 32..63 of a head's last chunk are rotary; the rest keep cos 1, sin 0.
    cosine = tl.load(CS + trig, rotary, 1.0)
    sine = tl.load(CS + trig + 32, rotary, 0.0)
    scales = S + (group * (R // 128) + local // 128) * (D // 128)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for head in range(part * heads, part * heads + heads):
        for chunk in tl.static_range(4):
            depth = head * 512 + chunk * 128 + tl.arange(0, 128)
            x = tl.load(
                X + rows[:, None] * stride_xm + group * D + depth[None, :],
                rows[:, None] < M,
                0.0,
            ).to(tl.float32)
            if chunk == 3:
                even, odd = tl.split(tl.reshape(x, (BLOCK_M, 64, 2)))
                x = tl.reshape(
                    tl.join(even * cosine + odd * sine, odd * cosine - even * sine),
                    (BLOCK_M, 128),
                )
            w = tl.load(weights + depth[None, :])
            partial = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
            accumulator += partial * tl.load(scales + head * 4 + chunk)[None, :]
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    _split_k_epilogue(
        accumulator,
        Y,
        SF,
        P,
        C,
        M,
        stride_ym,
        group * R + local,
        tile,
        part,
        GROUPS * R,
        BLOCK_M,
        SPLIT_K,
        QUANTIZE,
    )


def inverse_rope_block128_small_m(
    output: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    name: str,
    block_n: int = 32,
    split_k: int | None = None,
    num_warps: int = 4,
    num_stages: int = 2,
    quantize_output: bool = False,
    max_rows: int = SMALL_M_ROWS,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Grouped O-A projection of at most ``max_rows`` decode rows with inverse RoPE fused.

    ``output`` is ``[M, groups * D]`` BF16 attention output (GPT-J rotary tails),
    ``weight`` ``[groups, R, D]`` E4M3 and ``weight_scale`` ``[groups, R / 128, D / 128]``
    FP32. ``split_k`` must divide the ``D / 512`` heads of a group; unset, every head
    up to eight is its own K slice. ``name`` identifies the call site's split-K
    workspace, sized for ``max_rows`` (the most rows the site projects). Returns BF16
    ``[M, groups * R]``, or with ``quantize_output`` (32-column tiles) its MXFP8 E4M3
    values and CUTLASS-swizzled UE8M0 scales as ``mxfp8_quantize`` lays them out; the
    scales belong to the call site and are rewritten by its next call.
    """
    rows = output.shape[0]
    groups, rank, depth = weight.shape
    if split_k is None:
        split_k = next((split for split in (8, 4, 2) if depth % (512 * split) == 0), 1)
    if (
        output.dtype != torch.bfloat16
        or output.stride(1) != 1
        or output.shape[1] != groups * depth
        or not 0 < rows <= max_rows <= SMALL_M_MAX_ROWS
        or positions.dtype != torch.int32
        or positions.numel() != rows
        or not positions.is_contiguous()
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or weight_scale.dtype != torch.float32
        or weight_scale.shape != (groups, rank // 128, depth // 128)
        or not weight_scale.is_contiguous()
        or depth % 512
        or (depth // 512) % split_k
        or rank % 128
        or 128 % block_n
        or (quantize_output and block_n != 32)
    ):
        raise ValueError("CSA2 small-M O-A projection got an unsupported input")
    tiles = groups * rank // block_n
    block_m = max(16, triton.next_power_of_2(max_rows))
    partials, counters = _split_k_workspace(
        output.device, name, groups * rank, tiles, split_k, block_m
    )
    out = torch.empty(
        (rows, groups * rank),
        device=output.device,
        dtype=torch.float8_e4m3fn if quantize_output else torch.bfloat16,
    )
    scales = _small_m_scales(output.device, name, groups * rank) if quantize_output else out
    pdl = _pdl()
    _inverse_rope_block128_small_m_kernel[(tiles, split_k)](
        output,
        positions,
        cos_sin,
        weight,
        weight_scale,
        out,
        scales,
        partials,
        counters,
        rows,
        output.stride(0),
        out.stride(0),
        groups,
        rank,
        depth,
        max(16, triton.next_power_of_2(rows)),
        block_n,
        split_k,
        pdl,
        triton.next_power_of_2(depth // split_k // 128),
        quantize_output,
        num_warps=num_warps,
        num_stages=num_stages,
        launch_pdl=pdl,
    )
    return (out, scales) if quantize_output else out


@triton.jit
def _gptj_rope_small_m_kernel(
    Q,
    POS,
    CS,
    AMAX,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    HAS_AMAX: tl.constexpr,
    PDL: tl.constexpr,
):
    """Rotate the last 64 channels of every head of one token in place, as ``mla_rope_inplace``.

    With ``HAS_AMAX`` the token's rotated ``amax(|Q|)`` also raises the int32 at ``AMAX`` to
    its FP32 bits: a BF16 with its sign bit cleared orders as an integer, NaN above infinity.
    """
    token = tl.program_id(0)
    heads = tl.arange(0, BLOCK_H)
    valid = (heads < HEADS)[:, None]
    trig = tl.load(POS + token).to(tl.int64) * 64 + tl.arange(0, 32)
    cosine = tl.load(CS + trig)[None, :]
    sine = tl.load(CS + trig + 32)[None, :]
    base = (token * HEADS + heads[:, None]).to(tl.int64) * HEAD_DIM
    offset = base + (HEAD_DIM - 64) + tl.arange(0, 64)[None, :]
    if PDL:
        tl.extra.cuda.gdc_wait()
    x, y = tl.split(tl.reshape(tl.load(Q + offset, valid, 0.0).to(tl.float32), (BLOCK_H, 32, 2)))
    if HAS_AMAX:
        channels = tl.arange(0, NOPE_BLOCK)[None, :]
        nope = tl.load(Q + base + channels, valid & (channels < HEAD_DIM - 64), 0.0)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    # A rounded product, then one FMA, then a BF16 round, as the CUDA RoPE kernel.
    rotated = tl.join(tl.fma(cosine, x, -(sine * y)), tl.fma(sine, x, cosine * y))
    rotated = tl.reshape(rotated, (BLOCK_H, 64)).to(tl.bfloat16)
    tl.store(Q + offset, rotated, valid)
    if HAS_AMAX:
        largest = tl.maximum(
            tl.max(tl.max(nope.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF, 1), 0),
            tl.max(tl.max(rotated.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF, 1), 0),
        )
        if largest > 0:
            tl.atomic_max(AMAX, largest << 16)


def gptj_rope_small_m(
    q: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    amax: torch.Tensor | None = None,
) -> None:
    """GPT-J RoPE of the last 64 channels of each head of ``q`` (``[M, heads, D]`` BF16), in place.

    For at most ``SMALL_M_MAX_ROWS`` tokens; bit-identical to ``mla_rope_inplace`` and launched
    with PDL so it overlaps the end of the projection that produced ``q``. ``amax`` (int32),
    when given, is raised to the FP32 bits of the rotated ``amax(|q|)``, exactly as the CSA2
    staging scale reduction reads it from ``q``.
    """
    rows, heads, depth = q.shape
    if (
        q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or not 0 < rows <= SMALL_M_MAX_ROWS
        or depth < 64
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.numel() != rows
        or not positions.is_contiguous()
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
        or (
            amax is not None
            and (amax.dtype != torch.int32 or amax.numel() < 1 or amax.device != q.device)
        )
    ):
        raise ValueError("CSA2 small-M RoPE got an unsupported input")
    pdl = _pdl()
    _gptj_rope_small_m_kernel[(rows,)](
        q,
        positions,
        cos_sin,
        positions if amax is None else amax,
        heads,
        triton.next_power_of_2(heads),
        depth,
        triton.next_power_of_2(max(depth - 64, 1)),
        amax is not None,
        pdl,
        num_warps=2 if amax is None else 4,
        enable_fp_fusion=False,
        launch_pdl=pdl,
    )


def mxfp8_weight_scale(scale: torch.Tensor | None) -> torch.Tensor | None:
    """CUTLASS-swizzled UE8M0 ``[groups, R * D / 32]`` scales equal to power-of-two 128-block ones.

    ``scale`` is the FP32 ``[groups, R / 128, D / 128]`` block scale. Returns None when
    any block scale is not an exact power of two in the UE8M0 range.
    """
    if scale is None or scale.dtype != torch.float32 or scale.ndim != 3 or scale.numel() == 0:
        return None
    mantissa, exponent = torch.frexp(scale)
    if not bool(((mantissa == 0.5) & (exponent >= -126) & (exponent <= 128)).all()):
        return None
    # 2**k = 0.5 * 2**(k + 1), so the UE8M0 byte k + 127 is exponent + 126.
    rows = (exponent + 126).to(torch.uint8).repeat_interleave(128, 1).repeat_interleave(4, 2)
    return torch.stack(
        [torch.ops.trtllm.block_scale_interleave(group.contiguous()).reshape(-1) for group in rows]
    )


@triton.jit
def _mxfp8_blocks(values):
    """E4M3 values and UE8M0 exponents of rows of 32 FP32 values, as ``mxfp8_quantize``."""
    amax = tl.max(tl.abs(values), 1)
    scale = amax * (1.0 / 448.0)
    bits = scale.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exponent = tl.where(scale <= 2.0**-127, 0, tl.minimum(exponent, 254))
    reciprocal = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    reciprocal = tl.where(amax == 0, 0.0, reciprocal)
    return (values * reciprocal[:, None]).to(tl.float8e4nv), exponent


# The row counts are runtime values, so every token count runs one compiled kernel.
@triton.jit(do_not_specialize=["M", "SF_ROWS"])
def _inverse_rope_mxfp8_kernel(
    X,
    POS,
    CS,
    Q,
    S,
    LIVE,
    M,
    SF_ROWS,
    stride_xm,
    D: tl.constexpr,
    HEADS: tl.constexpr,
    MASKED: tl.constexpr,
):
    """One token row x HEADS heads of one group -> E4M3 ``[groups, M, D]`` + swizzled UE8M0.

    Channels 0..447 of each head quantize as loaded. The last 64 carry GPT-J RoPE:
    they load again as pairs, rotate back in FP32 and round to BF16 before their two
    1x32 blocks quantize. Padding rows up to SF_ROWS write zero scales. With MASKED,
    rows at or past LIVE[0] quantize as zero rows without reading X.
    """
    # Element offsets reach groups * M * D, which passes int32 for long token batches.
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    part = tl.program_id(2)
    valid = row < M
    read = valid
    if MASKED:
        read = valid & (row < tl.load(LIVE))
    heads = part * HEADS + tl.arange(0, HEADS)
    channel = tl.arange(0, 512)
    column = heads[:, None] * 512 + channel[None, :]
    source = X + row * stride_xm + group * D
    target = Q + (group * M + row) * D
    # CUTLASS 128x4 scale layout per group.
    scales = (
        S
        + group * SF_ROWS * (D // 32)
        + (row // 128) * (D // 32) * 128
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
    )
    plain = (channel < 448)[None, :]
    x = tl.load(source + column, read & plain, 0.0).to(tl.float32)
    quantized, exponent = _mxfp8_blocks(tl.reshape(x, (HEADS * 16, 32)))
    tl.store(target + column, tl.reshape(quantized, (HEADS, 512)), valid & plain)
    blocks = part * HEADS * 16 + tl.arange(0, HEADS * 16)
    tl.store(
        scales + (blocks // 4) * 512 + blocks % 4,
        tl.where(valid, exponent, 0).to(tl.uint8),
        blocks % 16 < 14,
    )
    tail = heads[:, None] * 512 + 448 + tl.arange(0, 64)[None, :]
    trig = tl.load(POS + row, valid, 0) * 64 + tl.arange(0, 32)
    cosine = tl.load(CS + trig, valid, 1.0)[None, :]
    sine = tl.load(CS + trig + 32, valid, 0.0)[None, :]
    even, odd = tl.split(
        tl.reshape(tl.load(source + tail, read, 0.0).to(tl.float32), (HEADS, 32, 2))
    )
    rotated = tl.join(even * cosine + odd * sine, odd * cosine - even * sine)
    quantized, exponent = _mxfp8_blocks(
        tl.reshape(rotated.to(tl.bfloat16).to(tl.float32), (HEADS * 2, 32))
    )
    tl.store(target + tail, tl.reshape(quantized, (HEADS, 64)), valid)
    blocks = (heads * 16 + 14)[:, None] + tl.arange(0, 2)[None, :]
    tl.store(
        scales + (blocks // 4) * 512 + blocks % 4,
        tl.reshape(tl.where(valid, exponent, 0).to(tl.uint8), (HEADS, 2)),
    )


def inverse_rope_mxfp8(
    output: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    groups: int,
    live: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse GPT-J RoPE and MXFP8 quantization of ``[M, groups * D]`` BF16 attention output.

    Returns E4M3 ``[groups, M, D]`` and per-group CUTLASS-swizzled UE8M0 scales with
    rows padded to 128. With ``live`` (int32 ``[1]`` on the device, read when the kernel
    runs), rows at or past its value come out as zero rows would, unread.
    """
    rows = output.shape[0]
    depth = output.shape[1] // groups
    sf_rows = triton.cdiv(rows, 128) * 128
    quantized = torch.empty((groups, rows, depth), device=output.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(groups * sf_rows * (depth // 32), device=output.device, dtype=torch.uint8)
    heads = next(count for count in (8, 4, 2, 1) if (depth // 512) % count == 0)
    _inverse_rope_mxfp8_kernel[(sf_rows, groups, depth // 512 // heads)](
        output,
        positions,
        cos_sin,
        quantized,
        scales,
        positions if live is None else live,
        rows,
        sf_rows,
        output.stride(0),
        depth,
        heads,
        live is not None,
        num_warps=2,
    )
    return quantized, scales


@cache
def _kernel_type() -> type:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.dense_blockscaled_gemm_persistent import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    class GroupedOutputGemm(Sm100BlockScaledPersistentDenseGemmKernel):
        # The E4M3 input as [M, groups * K] rows (one token's groups side by side), not [groups, M, K].
        a_token_major = False

        @cute.jit
        def wrapper_grouped(
            self,
            m: cutlass.Int64,
            sf_m: cutlass.Int64,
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
            max_active_clusters: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            self._grouped(
                m, sf_m, n, k, groups, a, b, sa, sb, c, c_scale, alpha, max_active_clusters, stream
            )

        @cute.jit
        def wrapper_grouped_ready(
            self,
            m: cutlass.Int64,
            sf_m: cutlass.Int64,
            lo: cutlass.Int32,
            hi: cutlass.Int32,
            n: cutlass.Constexpr,
            k: cutlass.Constexpr,
            groups: cutlass.Constexpr,
            a: cute.Pointer,
            b: cute.Pointer,
            sa: cute.Pointer,
            sb: cute.Pointer,
            c: cute.Pointer,
            c_scale: cute.Pointer,
            ready: cute.Pointer,
            alpha: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            # ``ready``: one int32 stored-row counter per 128-row block of A (``block_ready``);
            # the launch takes blocks [lo, hi).
            ready_tensor = cute.make_tensor(ready, cute.make_layout((sf_m,)))
            self._grouped(
                m,
                sf_m,
                n,
                k,
                groups,
                a,
                b,
                sa,
                sb,
                c,
                c_scale,
                alpha,
                max_active_clusters,
                stream,
                ready_tensor,
                lo,
                hi,
            )

        def _grouped(
            self,
            m,
            sf_m,
            n,
            k,
            groups,
            a,
            b,
            sa,
            sb,
            c,
            c_scale,
            alpha,
            max_active_clusters,
            stream,
            ready=None,
            ready_lo=None,
            ready_hi=None,
        ):
            if cutlass.const_expr(self.a_token_major):
                a_layout = cute.make_layout((m, k, groups), stride=(groups * k, 1, k))
            else:
                a_layout = cute.make_ordered_layout((m, k, groups), order=(1, 0, 2))
            a_tensor = cute.make_tensor(a, a_layout)
            b_tensor = cute.make_tensor(
                b, cute.make_ordered_layout((n, k, groups), order=(1, 0, 2))
            )
            # Rows are tokens holding every group's ranks side by side: [M, groups * N].
            c_layout = cute.make_layout((m, n, groups), stride=(groups * n, 1, n))
            sa_tensor = cute.make_tensor(
                sa,
                cute.make_ordered_layout(
                    (32, 4, sf_m, 4, k // 128, groups), order=(2, 1, 4, 0, 3, 5)
                ),
            )
            sb_tensor = cute.make_tensor(
                sb,
                cute.make_ordered_layout(
                    (32, 4, n // 128, 4, k // 128, groups), order=(2, 1, 4, 0, 3, 5)
                ),
            )
            if cutlass.const_expr(self.mxfp8_out):
                # The BF16 tile is never stored; its descriptor only needs a valid address.
                quantized = cute.make_tensor(c, c_layout)
                self(
                    a_tensor,
                    b_tensor,
                    sa_tensor,
                    sb_tensor,
                    cute.make_tensor(cute.recast_ptr(c, dtype=cutlass.BFloat16), c_layout),
                    alpha,
                    max_active_clusters,
                    stream,
                    q_fp8_tensor=quantized,
                    out_scale_tensor=cute.make_tensor(
                        c_scale, cute.make_layout((sf_m * 128 * groups * n // 32,))
                    ),
                    ready_counters=ready,
                    ready_lo=ready_lo,
                    ready_hi=ready_hi,
                )
            else:
                self(
                    a_tensor,
                    b_tensor,
                    sa_tensor,
                    sb_tensor,
                    cute.make_tensor(c, c_layout),
                    alpha,
                    max_active_clusters,
                    stream,
                    ready_counters=ready,
                    ready_lo=ready_lo,
                    ready_hi=ready_hi,
                )

    return GroupedOutputGemm


_COMPILED = {}
# 8K: below it the B-reuse kernel's 512-row tiles leave too much of their last wave idle.
_B_REUSE_MIN_ROWS = 8192  # 8K


def _grouped_output_tactic(rows: int, groups: int, rank: int) -> tuple:
    """``(tile, cluster, sm107_k64)`` of the grouped O-A GEMM at ``rows``."""
    # Measured on GB300: up to 128 rows the GEMM streams the weight, which one-CTA 128x64
    # tiles spread over twice the SMs of 128x128 ones; 2-CTA 256x128 tiles beyond.
    if rows <= 128:
        return (128, 64), (1, 1), False
    # SM107, from three 256-row M tiles: 2-CTA 256x256 tiles with K64 MMAs beat the 256x128
    # ones while they still fit one wave of 2x1 clusters (up to 768 rows at 8 x 1024), and from
    # _N256_MIN_ROWS rows, where each input tile is read for half as many output tiles.
    if rows > 512 and rank % 256 == 0 and get_sm_version() == 107:
        one_wave = triton.cdiv(rows, 256) * groups * rank // 256 <= _active_clusters(2)
        if one_wave or rows >= _N256_MIN_ROWS:
            return (256, 256), (2, 1), True
    return (256, 128), (2, 1), False


# Block-ready O-A after MegaAttention: 128x256 tiles for the blocks stored before its last wave,
# 128x128 tiles for the rest, both with SM107 K64 MMAs (the bits of the 2-CTA 256x256 K64 tiles).
_READY_EARLY_TILE = (128, 256)
_READY_LATE_TILE = (128, 128)


@cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def block_ready_split(
    rows: int, groups: int, rank: int, device: torch.device
) -> tuple[int, int] | None:
    """``(early blocks, row rotation)`` of the block-ready O-A after MegaAttention at ``rows``, or
    None where the sequential O-A is faster."""
    # MegaAttention runs a CTA per row on every SM. The first O-A launch takes the blocks stored before
    # its last (third) wave if its tiles fit on the SMs that wave leaves free; a wave spanning two blocks
    # is rotated by -(rows % 128) rows, so the partial last block is stored in the first wave.
    if get_sm_version() != 107 or rank % _READY_EARLY_TILE[1]:
        return None
    sms = _sm_count(device.index)
    first = 2 * sms  # MegaAttention's first last-wave row
    if not first < rows <= 3 * sms:
        return None
    early = first // 128
    if early * groups * (rank // _READY_EARLY_TILE[1]) > sms - (rows - first):
        return None
    if (rows - 1) // 128 == early:
        return early, 0
    partial = rows % 128
    if partial and (first - partial) // 128 == early and rows // 128 == early + 1:
        return early, rows - partial
    return None


def grouped_output_mxfp8(
    output: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    *,
    quantize_output: bool = False,
    prequantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    token_major: bool = False,
    live: torch.Tensor | None = None,
    ready=None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Grouped O-A of BF16 attention output with inverse RoPE, as MXFP8 GEMMs.

    ``output`` is ``[M, groups * D]`` BF16 with GPT-J rotary tails on each 512-channel
    head, ``weight`` ``[groups, R, D]`` E4M3, ``weight_scale`` from ``mxfp8_weight_scale``
    and ``alpha`` a unit FP32 scalar. ``prequantized``, when given, is what
    ``inverse_rope_mxfp8`` makes of ``output``, which is then not read (``token_major``: its
    values as ``[M, groups, D]`` instead of ``[groups, M, D]``). ``live`` is passed to
    ``inverse_rope_mxfp8``. Returns BF16 ``[M, groups * R]``, or with ``quantize_output`` its
    MXFP8 E4M3 values and CUTLASS-swizzled UE8M0 scales as ``mxfp8_quantize`` lays them out.
    Returns None while a graph capture would have to compile the GEMM.

    ``ready`` (``mega_attention.BlockReady``) projects a token-major ``prequantized`` that
    MegaAttention is still writing, in two block-ready launches into ``ready.projected``.
    """
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    rows = output.shape[0]
    groups, rank, depth = weight.shape
    if (
        rows == 0
        or output.dtype != torch.bfloat16
        or output.stride(1) != 1
        or output.stride(0) % 8
        or output.shape[1] != groups * depth
        or positions.numel() != rows
        or positions.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous()
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or weight_scale.dtype != torch.uint8
        or weight_scale.numel() != groups * rank * depth // 32
        or not weight_scale.is_contiguous()
        or alpha.dtype != torch.float32
        or alpha.numel() != 1
        or depth % 512
        or rank % 128
    ):
        raise ValueError("CSA2 grouped MXFP8 O-A projection got an unsupported input")
    if ready is not None:
        return _grouped_output_ready(
            prequantized, weight, weight_scale, alpha, quantize_output, token_major, ready
        )
    tile, cluster, k64 = _grouped_output_tactic(rows, groups, rank)
    # SM107's 512x256 B-reuse kernel writes the 256x256 K64 tiles' MXFP8 output bit for bit.
    b_reuse = (
        quantize_output
        and not token_major
        and rows >= _B_REUSE_MIN_ROWS
        and (tile, cluster, k64) == ((256, 256), (2, 1), True)
    )
    if b_reuse:
        key = (output.device.index, "b_reuse", rank, depth, groups)
    else:
        key = (output.device.index, tile, k64, rank, depth, groups, quantize_output, token_major)
    if key not in _COMPILED and torch.cuda.is_current_stream_capturing():
        return None
    if token_major and prequantized is None:
        raise ValueError("CSA2 grouped MXFP8 O-A quantizes its input group-major")
    sf_rows = triton.cdiv(rows, 128) * 128
    quantized, scales = (
        prequantized
        if prequantized is not None
        else inverse_rope_mxfp8(output, positions, cos_sin, groups, live)
    )
    if quantize_output:
        projected = torch.empty(
            (rows, groups * rank), device=output.device, dtype=torch.float8_e4m3fn
        )
        projected_scale = torch.empty(
            sf_rows * groups * rank // 32, device=output.device, dtype=torch.uint8
        )
    else:
        projected = torch.empty((rows, groups * rank), device=output.device, dtype=torch.bfloat16)
        projected_scale = projected
    tensors = (quantized, weight, scales, weight_scale, projected, projected_scale)
    if key not in _COMPILED:
        dtypes = (
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            cutlass.Float8E8M0FNU,
            cutlass.Float8E4M3FN if quantize_output else cutlass.BFloat16,
            cutlass.Uint8,
        )
        pointers = [
            make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for tensor, dtype in zip(tensors, dtypes)
        ]
        if b_reuse:
            from tensorrt_llm._torch.kernels.rubin.dense_blockscaled_gemm_mxfp8_out import (
                Sm107BlockScaledMxfp8OutGemmKernel,
            )

            kernel = Sm107BlockScaledMxfp8OutGemmKernel((4, 2), (2, 1))
            _COMPILED[key] = cute.compile(
                kernel.wrapper_grouped,
                rows,
                rank,
                depth,
                groups,
                *pointers,
                cute.runtime.from_dlpack(alpha),
                _active_clusters(8),
                _active_clusters(2),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
        else:
            kernel = _kernel_type()(32, tile, cluster, mxfp8_out=quantize_output, use_sm107_mma=k64)
            kernel.a_token_major = token_major
            active = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1])
            _COMPILED[key] = cute.compile(
                kernel.wrapper_grouped,
                rows,
                sf_rows // 128,
                rank,
                depth,
                groups,
                *pointers,
                cute.runtime.from_dlpack(alpha),
                active,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
    if b_reuse:
        _COMPILED[key](rows, *(tensor.data_ptr() for tensor in tensors), alpha)
    else:
        _COMPILED[key](rows, sf_rows // 128, *(tensor.data_ptr() for tensor in tensors), alpha)
    return (projected, projected_scale) if quantize_output else projected


def _grouped_output_ready(
    prequantized, weight, weight_scale, alpha, quantize_output, token_major, ready
):
    """``grouped_output_mxfp8`` with ``ready``."""
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    groups, rank, depth = weight.shape
    counters, early, projected = ready.counters, ready.early_blocks, ready.projected
    rows = 0 if prequantized is None else prequantized[0].shape[0]
    blocks = triton.cdiv(rows, 128)
    values, scales = projected
    if (
        not token_major
        or prequantized is None
        or get_sm_version() != 107
        or rank % _READY_EARLY_TILE[1]
        or not 0 < early < blocks
        or counters.device != weight.device
        or counters.dtype != torch.int32
        or not counters.is_contiguous()
        or counters.numel() < blocks
        or values.shape != (rows, groups * rank)
        or values.dtype != (torch.float8_e4m3fn if quantize_output else torch.bfloat16)
        or not values.is_contiguous()
        or (
            quantize_output
            and (
                scales.dtype != torch.uint8 or scales.numel() != blocks * 128 * groups * rank // 32
            )
        )
    ):
        raise ValueError("CSA2 grouped MXFP8 O-A got an unsupported block-ready request")
    launches = ((0, early, _READY_EARLY_TILE), (early, blocks, _READY_LATE_TILE))
    keys = [
        (weight.device.index, "block_ready", tile, rank, depth, groups, quantize_output)
        for _, _, tile in launches
    ]
    if torch.cuda.is_current_stream_capturing() and any(key not in _COMPILED for key in keys):
        return None
    quantized, input_scales = prequantized
    tensors = (quantized, weight, input_scales, weight_scale, values, scales)
    for (lo, hi, tile), key in zip(launches, keys):
        if key not in _COMPILED:
            dtypes = (
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                cutlass.Float8E8M0FNU,
                cutlass.Float8E8M0FNU,
                cutlass.Float8E4M3FN if quantize_output else cutlass.BFloat16,
                cutlass.Uint8,
            )
            pointers = [
                make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
                for tensor, dtype in zip(tensors, dtypes)
            ]
            pointers.append(
                make_ptr(
                    cutlass.Int32, counters.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            # The first launch lets the second start in MegaAttention's last wave; the second
            # takes its blocks last first, as a partial last block is stored in the first wave.
            first = lo == 0
            kernel = _kernel_type()(
                32,
                tile,
                (1, 1),
                mxfp8_out=quantize_output,
                use_sm107_mma=True,
                block_ready=True,
                early_dependents=first,
                reverse_blocks=not first,
                last_cta_store_wait=True,
            )
            kernel.a_token_major = True
            _COMPILED[key] = cute.compile(
                kernel.wrapper_grouped_ready,
                rows,
                blocks,
                lo,
                hi,
                rank,
                depth,
                groups,
                *pointers,
                cute.runtime.from_dlpack(alpha),
                _active_clusters(1),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
        _COMPILED[key](
            rows,
            blocks,
            lo,
            hi,
            *(tensor.data_ptr() for tensor in tensors),
            counters.data_ptr(),
            alpha,
        )
    return projected if quantize_output else values


_DENSE_TILE, _DENSE_CLUSTER = (256, 256), (2, 2)


@cache
def _active_clusters(size: int) -> int:
    import cutlass

    return cutlass.utils.HardwareInfo().get_max_active_clusters(size)


def _dense_key(device: torch.device, columns: int, depth: int, rows: int) -> tuple:
    cluster = _DENSE_CLUSTER
    if get_sm_version() == 107:
        # SM107 fits 46 four-CTA clusters: take 2x1 ones where they finish in one wave fewer
        # and 2x2 would need at most two (multicast wins on longer GEMMs).
        tiles = triton.cdiv(rows, _DENSE_TILE[0]) * triton.cdiv(columns, _DENSE_TILE[1])
        waves = triton.cdiv(triton.cdiv(tiles, 2), _active_clusters(4))
        pair_waves = triton.cdiv(tiles, _active_clusters(2))
        if pair_waves < waves <= 2:
            cluster = (2, 1)
    return ("dense", device.index, _DENSE_TILE, cluster, columns, depth)


def dense_mxfp8_gemm_compiled(device: torch.device, columns: int, depth: int, rows: int) -> bool:
    """Whether ``dense_mxfp8_gemm`` is compiled for ``rows`` rows and an ``[N, K]`` weight, so a
    graph capture can run it."""
    return _dense_key(device, columns, depth, rows) in _COMPILED


def dense_mxfp8_gemm(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """BF16 ``activation @ weight.T`` of MXFP8 operands on the persistent CuTe DSL GEMM.

    ``activation`` is E4M3 ``[M, K]`` and ``weight`` E4M3 ``[N, K]``, each with
    CUTLASS-swizzled UE8M0 scales (activation rows padded to 128), and ``alpha`` a unit
    FP32 scalar. The result equals ``mxfp8_mxfp8_gemm`` byte for byte; measured on GB300
    for the O-B shape (N 5120, K 8192), 2-CTA 256x256 tiles on 2x2 clusters beat the
    autotuned CUTLASS GEMM from 1024 rows on. A contiguous BF16 ``[M, N]`` ``out`` receives it.
    """
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    rows, depth = activation.shape
    columns = weight.shape[0]
    if (
        rows == 0
        or activation.dtype != torch.float8_e4m3fn
        or weight.dtype != torch.float8_e4m3fn
        or weight.shape[1] != depth
        or depth % 128
        or columns % 256
        or activation_scale.dtype != torch.uint8
        or activation_scale.numel() != triton.cdiv(rows, 128) * 128 * depth // 32
        or weight_scale.dtype != torch.uint8
        or weight_scale.numel() != columns * depth // 32
        or alpha.dtype != torch.float32
        or alpha.numel() != 1
        or not all(
            tensor.is_contiguous()
            for tensor in (activation, activation_scale, weight, weight_scale, alpha)
        )
    ):
        raise ValueError("CSA2 dense MXFP8 GEMM got an unsupported input")
    key = _dense_key(activation.device, columns, depth, rows)
    tile, cluster = key[2:4]
    sf_rows = triton.cdiv(rows, 128) * 128
    if (
        out is not None
        and out.shape == (rows, columns)
        and out.dtype == torch.bfloat16
        and out.device == activation.device
        and out.is_contiguous()
        and out.data_ptr() % 16 == 0
    ):
        output = out
    else:
        output = torch.empty((rows, columns), device=activation.device, dtype=torch.bfloat16)
    tensors = (activation, weight, activation_scale, weight_scale, output, output)
    if key not in _COMPILED:
        dtypes = (
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            cutlass.Float8E8M0FNU,
            cutlass.BFloat16,
            cutlass.Uint8,
        )
        pointers = [
            make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for tensor, dtype in zip(tensors, dtypes)
        ]
        # One group of the grouped O-A kernel is a plain [M, N] GEMM.
        kernel = _kernel_type()(32, tile, cluster)
        active = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1])
        _COMPILED[key] = cute.compile(
            kernel.wrapper_grouped,
            rows,
            sf_rows // 128,
            columns,
            depth,
            1,
            *pointers,
            cute.runtime.from_dlpack(alpha),
            active,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
    _COMPILED[key](rows, sf_rows // 128, *(tensor.data_ptr() for tensor in tensors), alpha)
    return output


@cache
def _block128_kernel_type() -> type:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.blockwise_gemm.blockwise_gemm import (
        Sm100BlockwiseGemmKernel,
    )

    class GroupedBlock128OutputGemm(Sm100BlockwiseGemmKernel):
        @cute.jit
        def wrapper_mxfp8(
            self,
            m: cutlass.Int32,
            sf_m: cutlass.Int32,
            n: cutlass.Constexpr,
            k: cutlass.Constexpr,
            groups: cutlass.Constexpr,
            a: cute.Pointer,
            b: cute.Pointer,
            sa: cute.Pointer,
            c: cute.Pointer,
            c_scale: cute.Pointer,
            sb: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            sa_token_major: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            # ``sb`` is a tensor so that TVM FFI finds the device stream.
            # Rows are tokens holding every group's ranks side by side: [M, groups * N].
            c_layout = cute.make_layout((m, n, groups), stride=(groups * n, 1, n))
            self(
                cute.make_tensor(a, cute.make_ordered_layout((m, k, groups), order=(1, 0, 2))),
                cute.make_tensor(b, cute.make_ordered_layout((n, k, groups), order=(1, 0, 2))),
                # The BF16 tile is never stored; its descriptor only sizes the output.
                cute.make_tensor(cute.recast_ptr(c, dtype=cutlass.BFloat16), c_layout),
                cute.make_tensor(
                    sa,
                    cute.make_ordered_layout(
                        (sf_m, k // 128, groups), order=(1, 0, 2) if sa_token_major else (0, 1, 2)
                    ),
                ),
                cute.make_tensor(
                    sb.iterator,
                    cute.make_ordered_layout((n // 128, k // 128, groups), order=(1, 0, 2)),
                ),
                max_active_clusters,
                stream,
                c_fp8=cute.make_tensor(c, c_layout),
                c_scale=cute.make_tensor(
                    c_scale, cute.make_layout(((m + 127) // 128 * 128 * groups * n // 32,))
                ),
            )

    return GroupedBlock128OutputGemm


@cache
def _n256_kernel_type() -> type:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.blockwise_gemm.blockwise_gemm_n256 import (
        Sm100BlockwiseGemmMxfp8N256Kernel,
    )

    class GroupedN256OutputGemm(Sm100BlockwiseGemmMxfp8N256Kernel):
        @cute.jit
        def wrapper_mxfp8(
            self,
            m: cutlass.Int32,
            sf_m: cutlass.Int32,
            n: cutlass.Constexpr,
            k: cutlass.Constexpr,
            groups: cutlass.Constexpr,
            a: cute.Pointer,
            b: cute.Pointer,
            sa: cute.Pointer,
            c: cute.Pointer,
            c_scale: cute.Pointer,
            sb: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            sa_token_major: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            # Same operands and token-major output as the 256x128 kernel's ``wrapper_mxfp8``.
            self(
                cute.make_tensor(a, cute.make_ordered_layout((m, k, groups), order=(1, 0, 2))),
                cute.make_tensor(b, cute.make_ordered_layout((n, k, groups), order=(1, 0, 2))),
                cute.make_tensor(c, cute.make_layout((m, n, groups), stride=(groups * n, 1, n))),
                cute.make_tensor(
                    sa,
                    cute.make_ordered_layout(
                        (sf_m, k // 128, groups), order=(1, 0, 2) if sa_token_major else (0, 1, 2)
                    ),
                ),
                cute.make_tensor(
                    sb.iterator,
                    cute.make_ordered_layout((n // 128, k // 128, groups), order=(1, 0, 2)),
                ),
                max_active_clusters,
                stream,
                out_sf=cute.make_tensor(
                    c_scale, cute.make_layout(((m + 127) // 128 * 128 * groups * n // 32,))
                ),
            )

    return GroupedN256OutputGemm


# Rows from which the 2-CTA 256x256 tiles beat the 256x128 ones on GB300 when a context pass
# brings each layer's weights in cold.
_N256_MIN_ROWS = 4096  # 4K
_BLOCK128_COMPILED = {}


def grouped_output_block128_mxfp8(
    data: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    cluster: tuple[int, int] | None = None,
    raster_along_m: bool = False,
    n256: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grouped O-A of 1x128 block-scaled E4M3 attention output, quantized to MXFP8 for O-B.

    ``data`` is E4M3 ``[groups, M, D]`` with FP32 ``scale`` ``[groups, D / 128, pad4(M)]``
    (one scale per token and 128 channels; contiguous, or a view of token-major storage
    ``[groups, pad4(M), D / 128]``), ``weight`` E4M3 ``[groups, R, D]`` with FP32
    128x128 block scales ``[groups, R / 128, D / 128]``. Returns the projection's MXFP8
    E4M3 values ``[M, groups * R]`` and CUTLASS-swizzled UE8M0 scales, as ``mxfp8_quantize``
    of the BF16 projection lays them out, without materializing that BF16 tensor.
    ``cluster`` overrides the measured cluster shape of the 2-CTA 256x128 tiles;
    ``raster_along_m`` sets the persistent tile order (same bits); N-major order keeps a
    group's 128-row input block in L2 while its output columns are computed.
    ``n256`` runs the N-major 2-CTA 256x256-tile kernel instead (same bits; default from
    ``_N256_MIN_ROWS`` rows when the rank is a multiple of 256).
    """
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    groups, rows, depth = data.shape
    rank = weight.shape[1]
    scale_rows = (rows + 3) // 4 * 4
    scale_token_major = scale.stride() == (scale_rows * (depth // 128), 1, depth // 128)
    if (
        rows == 0
        or data.dtype != torch.float8_e4m3fn
        or not data.is_contiguous()
        or weight.dtype != torch.float8_e4m3fn
        or weight.shape != (groups, rank, depth)
        or not weight.is_contiguous()
        or scale.dtype != torch.float32
        or scale.shape != (groups, depth // 128, scale_rows)
        or not (scale.is_contiguous() or scale_token_major)
        or weight_scale.dtype != torch.float32
        or weight_scale.shape != (groups, rank // 128, depth // 128)
        or not weight_scale.is_contiguous()
        or depth % 128
        or rank % 128
    ):
        raise ValueError("CSA2 grouped block-128 O-A projection got an unsupported input")
    if n256 is None:
        n256 = (
            _N256_MIN_ROWS <= rows
            and rank % 256 == 0
            and (depth % 512 == 0 or not scale_token_major)
        )
    elif n256 and rank % 256:
        raise ValueError("The 256x256-tile O-A needs a rank that is a multiple of 256")
    # Measured on GB300 at 16K rows: 2-CTA 256x128 tiles on 2x2 clusters. A cluster cannot
    # span groups, so it pairs N tiles only when every group has an even number of them
    # (a pair would otherwise idle half its CTAs).
    tactic = (True, (256, 128), cluster or (2, 2 if rank % 256 == 0 else 1))
    key = (
        (data.device.index, "n256", rank, depth, groups, scale_token_major)
        if n256
        else (data.device.index, tactic, rank, depth, groups, raster_along_m, scale_token_major)
    )
    sf_rows = triton.cdiv(rows, 128) * 128
    projected = torch.empty((rows, groups * rank), device=data.device, dtype=torch.float8_e4m3fn)
    projected_scale = torch.empty(
        sf_rows * groups * rank // 32, device=data.device, dtype=torch.uint8
    )
    tensors = (data, weight, scale, projected, projected_scale)
    if key not in _BLOCK128_COMPILED:
        dtypes = (
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float32,
            cutlass.Float8E4M3FN,
            cutlass.Uint8,
        )
        pointers = [
            make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for tensor, dtype in zip(tensors, dtypes)
        ]
        use_2cta, tile, cluster = tactic
        if n256:
            cluster = (2, 1)  # the 256x256-tile kernel's fixed cluster shape
            kernel = _n256_kernel_type()(
                sfa_token_major=scale_token_major, use_sm107_mma=get_sm_version() == 107
            )
        else:
            kernel = _block128_kernel_type()(
                cutlass.Float32,
                use_2cta,
                tile,
                cluster,
                mxfp8_out=True,
                raster_along_m=raster_along_m,
            )
        active = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1])
        _BLOCK128_COMPILED[key] = cute.compile(
            kernel.wrapper_mxfp8,
            rows,
            (rows + 3) // 4 * 4,
            rank,
            depth,
            groups,
            *pointers,
            cute.runtime.from_dlpack(weight_scale),
            active,
            scale_token_major,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
    _BLOCK128_COMPILED[key](
        rows, (rows + 3) // 4 * 4, *(tensor.data_ptr() for tensor in tensors), weight_scale
    )
    return projected, projected_scale
