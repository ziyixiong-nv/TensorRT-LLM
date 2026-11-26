# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MXFP8 input of the fused shared expert, quantized by its own launch between the token comm and MegaMoE.

The comm fires ``launch_dependents`` at entry (after its epoch wait), releasing this grid, which fires it at entry too,
releasing MegaMoE: every comm CTA is still resident before MegaMoE starts. This grid waits on nothing and the comm
waits on no MegaMoE signal, so a CTA here can only be delayed, never blocked. Each CTA releases one count on ``ready``
once its rows and scales are stored; MegaMoE's shared-expert token loads acquire the full count (a grid's completion
would come only after the comm's, in stream order). MegaMoE's tail resets the count before the next call's comm passes
its epoch wait.
"""

from typing import ClassVar

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, T, Uint8, Uint32, dsl_user_op

from .....helpers.dsl_helpers import mark_alignment
from .....helpers.ptx_helpers import red_add_release_gpu_s32


def _asm(result_type, operands, code: str, constraints: str, loc, ip):
    return llvm.inline_asm(
        result_type,
        [operand.ir_value(loc=loc, ip=ip) for operand in operands],
        code,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [Float32(a), Float32(b)], "mul.rn.f32 $0, $1, $2;", "=f,f,f", loc, ip))


@dsl_user_op
def _abs(value: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [Float32(value)], "abs.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _bits(value: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.bitcast(T.i32(), Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def _from_bits(value: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.bitcast(T.f32(), Int32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def _to_e4m3x4(v0, v1, v2, v3, *, loc=None, ip=None) -> Uint32:
    """Four E4M3 codes, rounded to nearest and saturated to finite; ``v0`` is the low byte."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(v) for v in (v0, v1, v2, v3)],
            "{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\nmov.b32 $0, {lo, hi};\n}",
            "=r,f,f,f,f",
            loc,
            ip,
        )
    )


class SharedInputQuant:
    """BF16 rows to E4M3 rows and UE8M0 scales of 32-element blocks (128x4 scale atoms), bit for bit as the
    DeepSeek-V4 route + quant launch writes them: one thread per 16 elements, two lanes per block."""

    group_size: ClassVar[int] = 16
    threads_per_cta: ClassVar[int] = 256
    # 128 x 256 threads fit beside the whole comm grid at once (no CTA waits for an SM).
    cta_count: ClassVar[int] = 128
    # Groups per thread whose loads are all issued before the first is converted.
    groups_in_flight: ClassVar[int] = 4

    def __init__(self, hidden_size: int) -> None:
        # A warp's 32 groups never straddle a row, and the scale atoms are 128 columns wide.
        if hidden_size % (32 * self.group_size):
            raise ValueError(f"The shared expert's MXFP8 input needs hidden divisible by 512, got {hidden_size}.")
        self.hidden_size = hidden_size
        self.groups_per_row = hidden_size // self.group_size
        self.k_atoms = hidden_size // 128

    @cute.jit
    def launch(
        self,
        source: cute.Tensor,  # (tokens, hidden) BF16
        values: cute.Tensor,  # (tokens, hidden) E4M3
        scales: cute.Tensor,  # (round_up(tokens, 128) * hidden / 32,) UE8M0 in 128x4 atoms
        num_tokens: Int32,
        ready: cute.Pointer,  # Int32, one count per CTA
        stream: cuda.CUstream,
    ) -> None:
        words = cute.recast_tensor(values, Uint32)
        self._kernel(source, words, scales, num_tokens, ready).launch(
            grid=[self.cta_count, 1, 1], block=[self.threads_per_cta, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def _kernel(
        self, source: cute.Tensor, words: cute.Tensor, scales: cute.Tensor, num_tokens: Int32, ready: cute.Pointer
    ) -> None:
        cute.arch.griddepcontrol_launch_dependents()
        warps_per_cta = self.threads_per_cta // 32
        block_idx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = cute.arch.lane_idx()
        groups_per_row = Int32(self.groups_per_row)
        total = num_tokens * groups_per_row
        chunk = self.groups_in_flight * 32
        # Warp-uniform chunks of 32 groups (total is a multiple of 32), so both lanes of a block run the amax exchange.
        step = (block_idx * Int32(warps_per_cta) + warp_idx) * Int32(chunk)
        while step < total:
            rows = [None] * self.groups_in_flight
            groups = [None] * self.groups_in_flight
            loaded = [None] * self.groups_in_flight
            for j in cutlass.range_constexpr(self.groups_in_flight):
                item = step + Int32(j * 32) + lane_idx
                row = item // groups_per_row
                rows[j] = row
                groups[j] = item - row * groups_per_row
                loaded[j] = cute.make_rmem_tensor((self.group_size,), source.element_type)
                if step + Int32(j * 32) < total:
                    cute.autovec_copy(
                        cute.zipped_divide(source[row, None], (self.group_size,))[None, groups[j]], loaded[j]
                    )
            for j in cutlass.range_constexpr(self.groups_in_flight):
                if step + Int32(j * 32) < total:
                    self._quantize_group(loaded[j], words, scales, rows[j], groups[j])
            step = step + Int32(self.cta_count * warps_per_cta * chunk)
        cute.arch.sync_threads()
        if cute.arch.thread_idx()[0] == Int32(0):
            cute.arch.fence_acq_rel_gpu()
            red_add_release_gpu_s32(ready, Int32(1))

    @cute.jit
    def _quantize_group(
        self, values: cute.Tensor, words: cute.Tensor, scales: cute.Tensor, row: Int32, group: Int32
    ) -> None:
        elements = [values[i].to(Float32) for i in range(self.group_size)]
        amax = Float32(0.0)
        for element in elements:
            amax = cute.arch.fmax(amax, _abs(element))
        amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        # UE8M0 rounded up like cvt.rp.ue8m0; 2**(127 - exponent) is the exact reciprocal of the decode scale.
        bits = _bits(_mul_rn(amax, Float32(1.0 / 448.0)))
        exponent = bits >> 23
        if (bits & Int32(0x7FFFFF)) != Int32(0):
            exponent = exponent + Int32(1)
        if exponent > Int32(254):
            exponent = Int32(254)
        encode = _from_bits((Int32(254) - exponent) << 23)
        packed = cute.make_rmem_tensor((self.group_size // 4,), Uint32)
        for word in cutlass.range_constexpr(self.group_size // 4):
            packed[word] = _to_e4m3x4(*[_mul_rn(element, encode) for element in elements[4 * word : 4 * word + 4]])
        destination = cute.zipped_divide(words[row, None], (self.group_size // 4,))[None, group]
        cute.autovec_copy(packed, mark_alignment(destination, 4 * self.group_size // 4))
        if group % 2 == 0:
            block = group // 2
            scales[
                (row // 128) * (self.k_atoms * 512)
                + (block // 4) * 512
                + (row % 32) * 16
                + ((row // 32) % 4) * 4
                + block % 4
            ] = Uint8(exponent)
