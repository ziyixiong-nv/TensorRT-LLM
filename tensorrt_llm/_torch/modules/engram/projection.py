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
"""Native MXFP8 execution for DeepSeek-V4.1's 32x32-scaled Engram WKV."""

import torch

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from ...cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
from ...kernels.blackwell.engram.packed_projection import engram_packed_projection
from ..linear import Linear, MXFP8LinearMethod
from ..mxfp8_cublaslt import maybe_cublaslt_mxfp8_gemm

# SM107 K64 MXFP8 GEMM tactics of the context-batch WKV, in order of preference: the fastest
# measured on [32K, 6144] x [25600, 6144]^T, then the prefill tile with the static scheduler.
_K64_TACTICS = (
    ("base", (512, 256, 128), (256, 256, 64), (4, 2), False, True, "clc_dynamic", "n", 1),
    ("base", (512, 256, 128), (256, 256, 64), (4, 2), False, True, "static", "m", 1),
)
# Tactic validity does not depend on the row count here (K-major A, N-major output).
_k64_tactics: dict = {}


def expand_engram_scales(scale: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    """Expand UE8M0 ``[ceil(N/32), K/32]`` tiles into native ``[N, K/32]`` scales.

    Only scale metadata is repeated: the E4M3 weight bytes remain unchanged, so
    this conversion introduces no additional weight quantization error.
    """
    expected = ((out_features + 31) // 32, in_features // 32)
    if in_features % 32 or scale.shape != expected:
        raise ValueError(f"Engram WKV requires 32x32 scales of shape {expected}, got {scale.shape}")
    if scale.dtype == torch.float8_e8m0fnu:
        scale = scale.view(torch.uint8)
    elif scale.dtype != torch.uint8:
        raise ValueError(f"Engram WKV scales must be UE8M0 bytes, got {scale.dtype}")
    return scale.repeat_interleave(32, dim=0)[:out_features].contiguous()


class EngramFp8Projection(Linear):
    """Replicated WKV using the native MXFP8 GEMM and existing backend tuning.

    Weights retain the report's E4M3/UE8M0 values. The loader expands the 32-row
    scale tiles, then the shared linear method interleaves them for Blackwell.
    Activations are dynamically quantized per 32 lanes. On devices without the
    compiled MXFP8 backend, the linear method supplies its dequantized reference.

    The engine tunes native prefill and FlashInfer decode separately. At the
    released ``[25600, 6144]`` shape, the tuned FlashInfer graph path avoids the
    native kernel's low-token utilization penalty on GB300. An explicit
    ``TRTLLM_MXFP8_GEMM_BACKEND`` setting still takes precedence.
    """

    # Consumed by the engine's existing MXFP8 warmup/capture lifecycle. Keep
    # standalone and eager execution native; FlashInfer is selected only after
    # startup tuning and inside the decode graph capture context.
    _use_flashinfer_mxfp8_decode_graph_default = True

    def __init__(self, in_features: int, out_features: int, dtype: torch.dtype) -> None:
        super().__init__(
            in_features,
            out_features,
            bias=False,
            dtype=dtype,
            quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32),
            reduce_output=False,
        )

    def create_weights(self) -> None:
        """Retain WKV's explicit checkpoint format through model quant policies.

        The model's generic ``*engram*`` exclusion is intended for its table,
        norms and legacy BF16 projection. The shared post-init walk resets the
        quant config and recreates weights on excluded Linear modules. This
        specialized FP8 consumer must restore its format before that recreation,
        or its loader would silently feed unscaled E4M3 values to BF16 GEMM.
        """
        self.quant_config = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)
        super().create_weights()

    def supports_packed_input(self) -> bool:
        """Whether ``forward_packed`` can read this projection's native MXFP8 weight."""
        method = self.quant_method
        return (
            isinstance(method, MXFP8LinearMethod)
            and method.use_cutlass
            and method.backend == "trtllm"
            # The packed GEMM is validated on SM103 and SM107.
            and torch.cuda.get_device_capability() in ((10, 3), (10, 7))
        )

    def forward_packed(self, packed: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Project uint8 ``[num_sources, tokens, row_bytes]`` rows into the BF16 ``[tokens,
        out_features]`` ``out``; source ``s`` holds features ``[s * local_k, (s + 1) * local_k)``
        as E4M3 bytes, then UE8M0 codes, in rows padded to a multiple of 16 bytes."""
        return engram_packed_projection(
            packed, self.weight, self.weight_scale, self._mxfp8_alpha, out=out
        )

    def supports_mxfp8_k64(self) -> bool:
        """Whether ``forward_mxfp8_k64`` runs here: SM107's K64 MXFP8 GEMM on the native weight."""
        method = self.quant_method
        if not (
            IS_CUTLASS_DSL_RUBIN_AVAILABLE
            and get_sm_version() == 107
            and isinstance(method, MXFP8LinearMethod)
            and method.use_cutlass
            and self.in_features % 128 == 0
        ):
            return False
        # The runner offers its unswapped tiles from 256 rows; they also run fewer rows.
        rows, device = 1024, self.weight.device
        act = torch.zeros((rows, self.in_features), dtype=torch.float8_e4m3fn, device=device)
        scale = torch.zeros(rows * self.in_features // 32, dtype=torch.uint8, device=device)
        out = torch.empty((rows, self.out_features), dtype=torch.bfloat16, device=device)
        return self._k64_tactic(act, scale, out)[2] is not None

    def _k64_tactic(self, act: torch.Tensor, act_scale: torch.Tensor, out: torch.Tensor):
        """The SM107 MXFP8 runner and its inputs and tactic for this projection (None if none)."""
        from ...custom_ops.cute_dsl_custom_ops import CuteDSLMXFP8InplaceRubinLinear

        runner = CuteDSLMXFP8InplaceRubinLinear(output_dtype=torch.bfloat16)
        inputs = [
            act,
            self.weight,
            act_scale.view(torch.uint8),
            self.weight_scale.view(torch.uint8),
            self._mxfp8_alpha,
            out,
        ]
        key = (self.out_features, self.in_features, act.device)
        if key not in _k64_tactics:
            valid = runner.get_valid_tactics(inputs, None)
            _k64_tactics[key] = next((t for t in _K64_TACTICS if t in valid), None)
        return runner, inputs, _k64_tactics[key]

    def forward_mxfp8_k64(
        self, act: torch.Tensor, act_scale: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        """Project E4M3 ``act [rows, in_features]`` with R128c4 UE8M0 ``act_scale`` into the BF16
        ``out [rows, out_features]`` on SM107's K64 MXFP8 GEMM (``supports_mxfp8_k64``) or the opt-in
        cuBLASLt route."""
        if (
            maybe_cublaslt_mxfp8_gemm(
                act,
                act_scale,
                self.weight,
                self.weight_scale,
                torch.bfloat16,
                out=out,
                tag="engram",
            )
            is not None
        ):
            return out
        runner, inputs, tactic = self._k64_tactic(act, act_scale, out)
        runner(inputs, tactic=tactic)
        return out

    def load_weights(self, weights: list[dict]) -> None:
        """Load one replicated ``weight`` and checkpoint ``scale`` pair."""
        if not isinstance(self.quant_method, MXFP8LinearMethod):
            raise RuntimeError("Engram FP8 WKV requires MXFP8LinearMethod to consume its scales")
        if len(weights) != 1 or "weight" not in weights[0] or "scale" not in weights[0]:
            raise ValueError("Engram FP8 WKV requires exactly one weight/scale checkpoint pair")
        weight = weights[0]["weight"][:]
        scale = weights[0]["scale"][:]
        if weight.shape != (self.out_features, self.in_features):
            raise ValueError("Engram WKV weight shape does not match the projection")
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError("Engram FP8 WKV requires E4M3 checkpoint weights")
        expanded_scale = expand_engram_scales(scale, self.out_features, self.in_features)
        super().load_weights([{"weight": weight, "weight_scale": expanded_scale}])
