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
"""Quantized DS-V4.1 routed/shared MoE parity with real MPI reductions."""

import contextlib
import pickle
import sys
from itertools import repeat
from typing import NamedTuple

import cloudpickle
import pytest
import torch
import torch.nn.functional as F
from _torch.helpers import per_token_cast_to_fp8_e8m0
from _torch.moe import test_deepseek_v41_parallel_moe as parallel_moe
from _torch.moe.quantize_utils import (
    BaseQuantizeUtil,
    FP8BlockScalesQuantizeUtil,
    MXFP4MXFP8QuantizeUtil,
    NVFP4QuantizeUtil,
)
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers import PretrainedConfig
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models import modeling_deepseekv4
from tensorrt_llm._torch.models.modeling_deepseekv4 import (
    _EAGER_SHARED_EXPERT_OVERLAP_MIN_TOKENS,
    DeepseekV4MoE,
    full_tp_shared_expert_forward,
)
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.mhc.hyper_connection import HCState, mHC
from tensorrt_llm._torch.modules.mhc.mhc_cuda import (
    mega_mhc_pulls_x,
    mhc_fused_hc,
    mhc_post_mapping_cuda,
)
from tensorrt_llm._torch.modules.mhc.mhc_pulled_post import PULLED_POST_ENV, mhc_pulled_post_mapping
from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
from tensorrt_llm._torch.moe.fused_moe.communication.pull_combine import (
    PULL_COMBINE_MIN_TOKENS,
    PulledMoeOutput,
)
from tensorrt_llm._torch.moe.fused_moe.fused_moe_cute_dsl import CuteDslFusedMoE
from tensorrt_llm._torch.moe.fused_moe.fused_moe_cute_dsl_fc12 import CuteDslFc12FusedMoE
from tensorrt_llm._torch.moe.fused_moe.fused_moe_cutlass import CutlassFusedMoE
from tensorrt_llm._torch.moe.fused_moe.impl_base import MoEImplBase
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import TrtllmGenFusedMoEBase
from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope
from tensorrt_llm._torch.utils import AuxStreamType, Fp4QuantizedTensor
from tensorrt_llm._utils import get_sm_version, mpi_comm, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

parallel_moe_executor = parallel_moe.parallel_moe_executor


class _RoutedExperts(NamedTuple):
    """The routed experts of one MoE backend."""

    quant_algo: QuantAlgo
    quantizer_cls: type[BaseQuantizeUtil]
    weight_kwargs: dict[str, int | torch.Tensor]
    backend_cls: type[MoEImplBase]


# CUTEDSL and TRTLLM run the NVFP4 checkpoint's routed experts, CUTLASS the MXFP4 ones of DeepSeek-V4.1-Flash.
_ROUTED_EXPERTS = {
    "CUTLASS": _RoutedExperts(
        quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8,
        quantizer_cls=MXFP4MXFP8QuantizeUtil,
        weight_kwargs={"input_hidden_alignment": 128},
        backend_cls=CutlassFusedMoE,
    ),
    "CUTEDSL": _RoutedExperts(
        quant_algo=QuantAlgo.NVFP4,
        quantizer_cls=NVFP4QuantizeUtil,
        # Maps the binary inputs' maximum, 1, to FP4's range.
        weight_kwargs={"x_sf_global": torch.tensor(448.0 * 6.0)},
        backend_cls=CuteDslFusedMoE,
    ),
    "TRTLLM": _RoutedExperts(
        quant_algo=QuantAlgo.NVFP4,
        quantizer_cls=NVFP4QuantizeUtil,
        weight_kwargs={"x_sf_global": torch.tensor(448.0 * 6.0)},
        backend_cls=TrtllmGenFusedMoEBase,
    ),
    "CUTEDSL_FC12": _RoutedExperts(
        quant_algo=QuantAlgo.NVFP4,
        quantizer_cls=NVFP4QuantizeUtil,
        weight_kwargs={"x_sf_global": torch.tensor(448.0 * 6.0)},
        backend_cls=CuteDslFc12FusedMoE,
    ),
}
cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _load_shared_weights(mlp: GatedMLP, weights: dict[str, torch.Tensor]) -> None:
    mlp.gate_up_proj.load_weights(
        [
            {key: weights[f"0.{projection}.{key}"] for key in ("weight", "weight_scale")}
            for projection in ("w1", "w3")
        ]
    )
    mlp.down_proj.load_weights(
        [{key: weights[f"0.w2.{key}"] for key in ("weight", "weight_scale")}]
    )
    # As DeepseekV4ForCausalLM sets it: the full-TP shared-expert piece needs the small-M scales.
    mlp.gate_up_proj.use_fp8_small_m_gemm = mlp.down_proj.use_fp8_small_m_gemm = True
    mlp.gate_up_proj.post_load_weights()
    mlp.down_proj.post_load_weights()


def _ue8m0_activation_qdq(x: torch.Tensor) -> torch.Tensor:
    quantized, scales = per_token_cast_to_fp8_e8m0(x)
    return quantized.float() * scales.repeat_interleave(128, dim=1)


def _shared_fp8_reference(
    x: torch.Tensor, weights: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the shared output and global pre-clamp gate/up projection."""
    import torch
    from _torch.moe import test_deepseek_v41_parallel_moe as parallel_moe

    def dequantize_weight(projection: str) -> torch.Tensor:
        scales = weights[f"0.{projection}.weight_scale"]
        scales = scales.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        return weights[f"0.{projection}.weight"].float() * scales

    quantized_input = _ue8m0_activation_qdq(x)
    gate = F.linear(quantized_input, dequantize_weight("w1")).to(x.dtype)
    up = F.linear(quantized_input, dequantize_weight("w3")).to(x.dtype)
    hidden = (
        F.silu(gate.float().clamp(max=parallel_moe._CLAMP))
        * up.float().clamp(-parallel_moe._CLAMP, parallel_moe._CLAMP)
    ).to(x.dtype)
    quantized_hidden = _ue8m0_activation_qdq(hidden)
    native_quantized, native_scales = torch.ops.trtllm.fp8_quantize_1x128(
        hidden.contiguous(), use_ue8m0=True
    )
    native_hidden = native_quantized.float() * native_scales.t().repeat_interleave(128, dim=1)
    torch.testing.assert_close(quantized_hidden, native_hidden, rtol=0, atol=0)
    # Clamp10 produces BF16 100: UE8M0 quantization rounds it to 96, not 100.
    saturated = hidden == parallel_moe._CLAMP**2
    assert saturated.any()
    assert (quantized_hidden[saturated] == 96).all()
    output = F.linear(quantized_hidden, dequantize_weight("w2")).to(x.dtype)
    return output, torch.cat((gate, up), dim=-1)


def _nvfp4_input(x: torch.Tensor, scale: torch.Tensor) -> Fp4QuantizedTensor:
    """The rows as the FFN boundary's NVFP4 pass hands them to the routed experts."""
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_boundary

    return Fp4QuantizedTensor(*mhc_boundary.nvfp4_quantize(x, scale.view(1)), is_sf_swizzled=False)


def _run_shared_moe(
    ep_size: int,
    attention_dp: bool,
    moe_backend: str,
    comm_method: str,
    num_tokens: int = 1,
    nvfp4_input: bool = False,
) -> None:
    from _torch.moe import test_deepseek_v41_parallel_moe as parallel_moe

    rank = mpi_rank()
    world_size = mpi_world_size()
    local_rank, local_size = parallel_moe._local_mpi_topology()
    torch.cuda.set_device(local_rank)
    if comm_method == "NVLINK_ONE_SIDED":
        supported = mpi_comm().allgather(NVLinkOneSided.is_platform_supported())
        if not all(supported):
            pytest.skip(f"Requires NVLink/MNNVL support on every EP rank: {supported}")
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=local_size,
        tp_size=world_size,
        moe_ep_size=ep_size,
        moe_tp_size=world_size // ep_size,
        enable_attention_dp=attention_dp,
    )
    routed_experts = _ROUTED_EXPERTS[moe_backend]
    routed_quant_config = QuantConfig(quant_algo=routed_experts.quant_algo)
    shared_quant_config = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128)
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            hidden_size=parallel_moe._HIDDEN_SIZE,
            intermediate_size=parallel_moe._INTERMEDIATE_SIZE,
            num_experts=parallel_moe._NUM_EXPERTS,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=parallel_moe._ROUTED_SCALE,
            n_hash_layers=0,
            vocab_size=129280,
            swiglu_limit=parallel_moe._CLAMP,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=shared_quant_config,
        moe_backend=moe_backend,
        max_num_tokens=max(256, num_tokens + world_size),
    )

    with (
        torch.device(f"cuda:{local_rank}"),
        torch.inference_mode(),
        pytest.MonkeyPatch.context() as env,
    ):
        env.setenv("TRTLLM_FORCE_COMM_METHOD", comm_method)
        torch.manual_seed(1701)

        def make_layer(layer_idx: int) -> DeepseekV4MoE:
            return DeepseekV4MoE(
                num_experts=parallel_moe._NUM_EXPERTS,
                top_k=parallel_moe._TOP_K,
                hidden_size=parallel_moe._HIDDEN_SIZE,
                intermediate_size=parallel_moe._INTERMEDIATE_SIZE,
                shared_expert_intermediate_size=parallel_moe._INTERMEDIATE_SIZE,
                aux_stream_dict={AuxStreamType.MoeShared: torch.cuda.Stream()},
                dtype=torch.bfloat16,
                model_config=model_config,
                override_quant_config=routed_quant_config,
                layer_idx=layer_idx,
            )

        moe = make_layer(0)
        # The next layer: its routed experts write into the combine region this layer's pull zeroes.
        next_layer = (
            make_layer(1)
            if moe_backend == "CUTEDSL_FC12" and num_tokens >= PULL_COMBINE_MIN_TOKENS
            else None
        )
        with contextlib.ExitStack() as layers:
            layers.enter_context(moe.experts)
            if next_layer is not None:
                layers.enter_context(next_layer.experts)
            assert isinstance(moe.experts.backend, routed_experts.backend_cls)
            assert moe.eager_overlap_min_tokens == (
                _EAGER_SHARED_EXPERT_OVERLAP_MIN_TOKENS if attention_dp else None
            )
            assert not moe.experts.reduce_results
            expected_shared_tp = 1 if attention_dp else 2
            expected_shared_rank = rank % expected_shared_tp
            assert moe.shared_experts.gate_up_proj.mapping.tp_size == expected_shared_tp
            assert moe.shared_experts.down_proj.mapping.tp_size == expected_shared_tp
            assert moe.shared_experts.gate_up_proj.mapping.tp_rank == expected_shared_rank
            assert moe.shared_experts.down_proj.mapping.tp_rank == expected_shared_rank
            assert moe.shared_output_scale == (None if attention_dp else 2 / world_size)
            assert moe.shared_experts.down_proj.weight.dtype == torch.float8_e4m3fn

            moe.gate.weight.copy_(
                torch.randn_like(moe.gate.weight) / parallel_moe._HIDDEN_SIZE**0.5
            )
            moe.gate.e_score_correction_bias.copy_(
                torch.randn(parallel_moe._NUM_EXPERTS, dtype=torch.float32) * 0.05
            )
            if next_layer is not None:
                next_layer.gate.weight.copy_(moe.gate.weight)
                next_layer.gate.e_score_correction_bias.copy_(moe.gate.e_score_correction_bias)
            routed_quantizer = routed_experts.quantizer_cls(
                num_experts=parallel_moe._NUM_EXPERTS,
                dtype=torch.bfloat16,
                intermediate_size=parallel_moe._INTERMEDIATE_SIZE,
                hidden_size=parallel_moe._HIDDEN_SIZE,
                quant_config=routed_quant_config,
                swiglu_alpha=1.0,
                swiglu_beta=0.0,
                swiglu_limit=parallel_moe._CLAMP,
            )
            routed_weights = routed_quantizer.create_weights(**routed_experts.weight_kwargs)
            reference_routed = routed_quantizer.create_ref_module(
                parallel_moe._ReferenceRouting(moe.gate.e_score_correction_bias)
            )
            reference_routed.load_weights([routed_weights])
            moe.experts.load_weights([routed_weights])
            moe.experts.post_load_weights()
            if next_layer is not None:
                next_layer.experts.load_weights([routed_weights])
                next_layer.experts.post_load_weights()
            del routed_weights
            if moe_backend == "TRTLLM":
                # TRTLLM-Gen keeps a 64-row-aligned shard (576 rows at MoE TP4) unpadded.
                shard = parallel_moe._INTERMEDIATE_SIZE // mapping.moe_tp_size
                assert moe.experts.backend.w3_w1_weight.shape[-2] == 2 * shard
            elif not attention_dp:
                # TP4's 576-wide routed shards need 128-element alignment.
                assert parallel_moe._INTERMEDIATE_SIZE // mapping.moe_tp_size == 576
                weight_elements = torch.iinfo(moe.experts.backend.w2_weight.dtype).bits // 4
                assert moe.experts.backend.w2_weight.shape[-1] * weight_elements == 640

            shared_quantizer = FP8BlockScalesQuantizeUtil(
                num_experts=1,
                dtype=torch.bfloat16,
                intermediate_size=parallel_moe._INTERMEDIATE_SIZE,
                hidden_size=parallel_moe._HIDDEN_SIZE,
                quant_config=shared_quant_config,
                swiglu_alpha=1.0,
                swiglu_beta=0.0,
                swiglu_limit=parallel_moe._CLAMP,
            )
            shared_weights = shared_quantizer.create_weights(use_e8m0_scale=True)
            # The helper's repeating FP8 values otherwise make the two 1152-row
            # shards identical. Distinct block scales expose wrong shard loads.
            # Powers of two preserve UE8M0 scales in both GEMM backends.
            for projection in ("w1", "w2", "w3"):
                scales = shared_weights[f"0.{projection}.weight_scale"]
                row_exponent = torch.arange(scales.shape[0]) // (scales.shape[0] // 2) - 1
                column_exponent = torch.arange(scales.shape[1]) // (scales.shape[1] // 2) - 1
                row_gain = torch.exp2(row_exponent.float())[:, None]
                column_gain = torch.exp2(column_exponent.float())[None, :]
                scales.mul_(row_gain * column_gain)
                if projection == "w2":
                    # Keep both branches visible in the combined-output check.
                    scales.div_(1024)
                elif projection == "w3":
                    # Distinguish gate/up weights so their swap cannot pass.
                    scales.mul_(2)
            _load_shared_weights(moe.shared_experts, shared_weights)
            if next_layer is not None:
                _load_shared_weights(next_layer.shared_experts, shared_weights)

            counts = list(range(num_tokens, num_tokens + world_size))
            # Binary rows stay exact under FP8 quantization and distinguish DP slices.
            # Nonnegative inputs keep the shared expert out of the zero SiLU tail.
            torch.manual_seed(1702)
            global_x = torch.randint(
                0, 2, (sum(counts), parallel_moe._HIDDEN_SIZE), dtype=torch.int32
            ).to(torch.bfloat16)
            start = sum(counts[:rank])
            x = global_x[start : start + counts[rank]] if attention_dp else global_x
            all_rank_num_tokens = counts if attention_dp else None
            routed_input = {}
            if nvfp4_input:
                routed_input["hidden_states_fp4"] = _nvfp4_input(
                    x, moe.experts.backend.fc31_input_scale
                )
            reference_logits = F.linear(x.float(), moe.gate.weight.float())
            expected_routed = reference_routed(x, reference_logits)
            expected_shared, expected_gate_up = _shared_fp8_reference(x, shared_weights)
            del shared_weights
            assert expected_routed.abs().max() > 0
            assert expected_shared.abs().max() > 0

            local_width = parallel_moe._INTERMEDIATE_SIZE // expected_shared_tp
            shard_start = expected_shared_rank * local_width
            shard_end = shard_start + local_width
            expected_gate, expected_up = expected_gate_up.chunk(2, dim=-1)
            expected_local_gate_up = torch.cat(
                (expected_gate[:, shard_start:shard_end], expected_up[:, shard_start:shard_end]),
                dim=-1,
            )
            # Standalone outputs remain live through reference and accuracy checks.
            with nccl_window_tensor_scope(x):
                # Saturation hides wrong positive FC1 shards from the final output.
                torch.testing.assert_close(
                    moe.shared_experts.gate_up_proj(x),
                    expected_local_gate_up,
                    rtol=1e-2,
                    atol=0.1,
                )
                actual_shared = moe.shared_experts(x)
                if moe.shared_output_scale is not None:
                    actual_shared *= moe.shared_output_scale
                if moe.allreduce is not None:
                    actual_shared = moe.allreduce(actual_shared)
                torch.testing.assert_close(actual_shared, expected_shared, rtol=1e-2, atol=0.1)

                actual_routed = moe.compute_routed_output(
                    x,
                    routed_input.get("hidden_states_fp4"),
                    None,
                    all_rank_num_tokens,
                    do_finalize=True,
                )
                if moe.allreduce is not None:
                    actual_routed = moe.allreduce(actual_routed)
                reference_routed.check_accuracy(actual_routed, expected_routed)

                comm = moe.experts.comm
                if isinstance(comm, NVLinkOneSided):
                    # The FC2 output (the combine payload) must not depend on what its buffer held.
                    torch.cuda.synchronize()
                    mpi_comm().Barrier()
                    offset = int(comm.moe_a2a_metainfo[comm.COMBINE_INPUT_OFFSET_INDEX])
                    size = int(comm.moe_a2a_metainfo[comm.COMBINE_INPUT_SIZE_INDEX])
                    comm.workspace[comm.ep_rank, offset : offset + size].fill_(0xFF)
                    torch.cuda.synchronize()
                    mpi_comm().Barrier()
                    # Two ranks above the pull threshold: the combine pulls and adds the shared output.
                    assert comm.pull_combine_applies(max(counts)) == (
                        ep_size == 2
                        and moe_backend in ("CUTEDSL", "CUTEDSL_FC12")
                        and num_tokens >= PULL_COMBINE_MIN_TOKENS
                    )

                # Records the stream that runs the shared expert (or this rank's 1/tp piece of it).
                shared_expert_streams = []
                moe.shared_experts.register_forward_pre_hook(
                    lambda *_: shared_expert_streams.append(torch.cuda.current_stream())
                )

                def run_piece(*args):
                    shared_expert_streams.append(torch.cuda.current_stream())
                    return full_tp_shared_expert_forward(*args)

                env.setattr(modeling_deepseekv4, "full_tp_shared_expert_forward", run_piece)
                if attention_dp:
                    # A floor above this rank's rows keeps the first forward serial.
                    moe.eager_overlap_min_tokens = counts[rank] + 1
                actual = moe(x, all_rank_num_tokens=all_rank_num_tokens, **routed_input)
                torch.cuda.synchronize()
                assert shared_expert_streams == [torch.cuda.current_stream()], (
                    "the serial forward forked"
                )
                assert actual.shape == x.shape
                assert torch.isfinite(actual).all()
                expected = expected_routed + expected_shared
                reference_routed.check_accuracy(actual, expected)
                if attention_dp:
                    if moe_backend == "CUTLASS":
                        # Send rank 0's prefix to the last rank to check row-order sensitivity
                        # (MXFP4's tolerance tells the rows apart; NVFP4's does not).
                        misordered = torch.cat(mpi_comm().allgather(actual.cpu())).roll(
                            sum(counts[:-1]), dims=0
                        )
                        misordered = misordered[start : start + counts[rank]].to(actual.device)
                        with pytest.raises(Exception, match="Mismatch percentage"):
                            reference_routed.check_accuracy(misordered, expected)
                    # With the floor at one token the layer forks; the output must not change.
                    moe.eager_overlap_min_tokens = 1
                    forked = moe(x, all_rank_num_tokens=all_rank_num_tokens, **routed_input)
                    assert shared_expert_streams[1:] == [moe.aux_stream], (
                        "the forward with the floor at one token did not fork"
                    )
                    if comm_method == "NVLINK_ONE_SIDED":
                        assert isinstance(moe.experts.comm, NVLinkOneSided)
                    if moe_backend == "CUTLASS":
                        assert torch.equal(forked, actual), (
                            "the shared-expert fork changed the output"
                        )
                    else:
                        # CUTEDSL varies by a bf16 rounding step run to run, also in per-rank partials.
                        scale = actual.abs().max().item()
                        torch.testing.assert_close(forked, actual, rtol=0, atol=2**-5 * scale)
                if moe_backend == "CUTEDSL_FC12":
                    # The SM107 router GEMM that routes in its own launch gives the separate routing's
                    # ids and weights bit for bit, and the layer's output.
                    assert moe.gate.routes_in_gemm(x)
                    routed = moe.gate.route_in_gemm(x)
                    ids, weights = moe.gate.routing_method.apply(moe.gate(x))
                    assert torch.equal(routed.ids, ids) and torch.equal(routed.weights, weights)
                    fused = moe(x, all_rank_num_tokens=all_rank_num_tokens, **routed_input)
                    env.setattr(modeling_deepseekv4, "_ROUTER_GEMM_TOPK_MIN_TOKENS", 1 << 30)
                    separate = moe(x, all_rank_num_tokens=all_rank_num_tokens, **routed_input)
                    scale = fused.abs().max().item()
                    torch.testing.assert_close(fused, separate, rtol=0, atol=2**-5 * scale)
                if next_layer is not None:
                    # NaN-filled combine regions: each layer's routed experts must find theirs zeroed,
                    # by the step's own zeroing, the previous layer's pull or the layer's dispatch.
                    comm = moe.experts.comm
                    assert comm.zeroes_combine_payload and comm is not next_layer.experts.comm
                    # Partials at their dispatched rows, then at their owners' token rows.
                    for token_rows in (False, True):
                        for layer in (moe, next_layer):
                            layer.experts.pull_token_rows = token_rows
                        torch.cuda.synchronize()
                        mpi_comm().Barrier()
                        comm.workspace[comm.ep_rank, offset : offset + size].fill_(0xFF)
                        comm._pull_regions.region(comm.ep_rank).fill_(0xFF)
                        comm._pull_regions.invalidate(0)
                        comm._pull_regions.invalidate(1)
                        torch.cuda.synchronize()
                        mpi_comm().Barrier()
                        for layer in (moe, next_layer, moe, next_layer):
                            layered = layer(
                                x, all_rank_num_tokens=all_rank_num_tokens, **routed_input
                            )
                            assert torch.isfinite(layered).all()
                            reference_routed.check_accuracy(layered, expected)
                    if get_sm_version() == 107 and comm._pull_regions.dispatch_zeroes:
                        # With this change's C++ (dispatch-side zeroing), SM107's mega mHC sums the
                        # partials, the peer's over NVLink, in its launch with the pull's bits.
                        assert mega_mhc_pulls_x()
                        pulled = moe(
                            x,
                            all_rank_num_tokens=all_rank_num_tokens,
                            pulled_output=True,
                            **routed_input,
                        )
                        assert isinstance(pulled, PulledMoeOutput)
                        summed = pulled.finalize()
                        reference_routed.check_accuracy(summed, expected)
                        _check_pulled_boundary(pulled, summed)
                        _check_pulled_post_mapping(
                            env,
                            (moe, next_layer),
                            x,
                            counts,
                            routed_input,
                            reference_routed,
                            expected,
                        )
                if moe_backend == "TRTLLM":
                    # The one-launch route (with the runner's routing tables) gives the separate launches' bits.
                    backend = moe.experts.backend
                    assert backend._fuses_route
                    backend._fuses_route = False
                    try:
                        separate = moe(x, all_rank_num_tokens=all_rank_num_tokens, **routed_input)
                    finally:
                        backend._fuses_route = True
                    assert torch.equal(separate, actual), "the one-launch route changed the output"


def _check_pulled_boundary(pulled: PulledMoeOutput, summed: torch.Tensor) -> None:
    """The next layer's mHC entry boundary on the pulled partials equals it on their sum."""
    rows, hidden = summed.shape
    generator = torch.Generator(device="cuda").manual_seed(1702)

    def rand(*shape):
        return torch.rand(*shape, device="cuda", generator=generator)

    residual = torch.randn(rows, 4, hidden, device="cuda", generator=generator).bfloat16()
    fn = torch.randn(24, 4 * hidden, device="cuda", generator=generator) / hidden**0.5

    def boundary(x_prev):
        return mhc_fused_hc(
            x_prev,
            residual,
            rand(rows, 4) * 2,
            rand(rows, 4, 4).softmax(-1),
            fn,
            torch.tensor([0.5, 0.8, 0.4], device="cuda"),
            rand(24) * 0.1,
            4,
            hidden,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            norm_weight=(rand(hidden) + 0.5).bfloat16(),
            norm_eps=1e-6,
            pre_mix_ext=rand(rows, 4) + 1e-6,
        )

    class ReadInLaunch(PulledMoeOutput):
        def finalize(self):
            raise AssertionError("the boundary summed the partials in a separate pull")

    state = generator.get_state()
    fused = boundary(ReadInLaunch(pulled.own, pulled.peer, pulled.addend))
    generator.set_state(state)
    plain = boundary(summed)
    for fused_output, plain_output in zip(fused, plain, strict=True):
        assert torch.equal(fused_output, plain_output)


def _check_pulled_post_mapping(
    env, layers, x, counts, routed_input, reference_routed, expected
) -> None:
    """TLLM_MHC_PULLED_POST: the post mapping that materializes a deferred MoE output sums the pull combine's
    partials in its launch, bit for bit, and leaves their region to the next same-parity dispatch's zeroing: an
    exit layer of either parity over NaN-filled regions, the token count changing between steps, eager and in a
    replayed CUDA graph."""
    comm = layers[0].experts.comm
    rows, hidden = x.shape
    generator = torch.Generator(device="cuda").manual_seed(1703)
    residual = torch.randn(rows, 4, hidden, device="cuda", generator=generator).bfloat16()
    post = torch.rand(rows, 4, device="cuda", generator=generator) * 2
    comb = torch.rand(rows, 4, 4, device="cuda", generator=generator).softmax(-1)
    short = rows - 777

    def forward(layer, step_rows, **kwargs):
        inputs = dict(routed_input)
        if inputs and step_rows != rows:
            inputs["hidden_states_fp4"] = _nvfp4_input(
                x[:step_rows], layer.experts.backend.fc31_input_scale
            )
        step_counts = [c - rows + step_rows for c in counts]
        return layer(x[:step_rows], all_rank_num_tokens=step_counts, **inputs, **kwargs)

    def exit_step(exit_layer, other, step_rows):
        """The exit layer's output pulled and post-mapped (also on its sum), then the other layer."""
        pulled = forward(exit_layer, step_rows, pulled_output=True)
        assert isinstance(pulled, PulledMoeOutput)
        mix = (residual[:step_rows], post[:step_rows], comb[:step_rows])
        fused = mhc_pulled_post_mapping(pulled, *mix)
        summed = pulled.finalize()
        plain = mhc_post_mapping_cuda(mix[0], summed, mix[1], mix[2], 4)
        return fused, plain, summed, forward(other, step_rows)

    def check(outputs, step_rows):
        fused, plain, summed, following = outputs
        assert torch.equal(fused, plain), (
            "the pulled post mapping differs from it on the pull's sum"
        )
        for output in (summed, following):
            assert torch.isfinite(output).all()
            reference_routed.check_accuracy(output, expected[:step_rows])

    pulled = forward(layers[0], rows, pulled_output=True)
    first = mhc_pulled_post_mapping(pulled, residual, post, comb)
    summed = pulled.finalize()
    assert torch.equal(first, mhc_post_mapping_cuda(residual, summed, post, comb, 4))
    # The model's path: HCState hands the partials to mHC.post_mapping only with the knob on.
    hc = mHC(4, hidden, 20).cuda()
    env.delenv(PULLED_POST_ENV, raising=False)
    assert HCState(residual, post, comb, pulled).post_mapping_x() is not pulled
    env.setenv(PULLED_POST_ENV, "1")
    state = HCState(residual, post, comb, pulled)
    assert state.post_mapping_x() is pulled
    assert torch.equal(hc.post_mapping(state.post_mapping_x(), residual, post, comb), first)

    for exit_layer, other in (layers, layers[::-1]):
        torch.cuda.synchronize()
        mpi_comm().Barrier()
        offset = int(comm.moe_a2a_metainfo[comm.COMBINE_INPUT_OFFSET_INDEX])
        size = int(comm.moe_a2a_metainfo[comm.COMBINE_INPUT_SIZE_INDEX])
        comm.workspace[comm.ep_rank, offset : offset + size].fill_(0xFF)
        comm._pull_regions.region(comm.ep_rank).fill_(0xFF)
        comm._pull_regions.invalidate(0)
        comm._pull_regions.invalidate(1)
        torch.cuda.synchronize()
        mpi_comm().Barrier()
        for step_rows in (rows, short, rows, short):
            check(exit_step(exit_layer, other, step_rows), step_rows)
        # A captured step, replayed between eager steps with fewer rows.
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        mpi_comm().Barrier()
        with torch.cuda.graph(graph, capture_error_mode="relaxed"):
            captured = exit_step(exit_layer, other, rows)
        for _ in range(3):
            check(exit_step(exit_layer, other, short), short)
            torch.cuda.synchronize()
            mpi_comm().Barrier()
            graph.replay()
            torch.cuda.synchronize()
            check(captured, rows)
        del graph
    env.delenv(PULLED_POST_ENV)


@skip_pre_blackwell
@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize(
    "parallel_moe_executor,ep_size,attention_dp,moe_backend,comm_method,num_tokens,nvfp4_input",
    [
        pytest.param(4, 1, False, "CUTLASS", "ALLGATHER", 1, False, id="tp4-ep1-sharedtp2"),
        pytest.param(4, 4, True, "CUTLASS", "ALLGATHER", 1, False, id="tp4-ep4-dp-sharedtp1"),
        # The GB300 ctx_only target's MoE kernels and dispatch/combine.
        pytest.param(
            4,
            4,
            True,
            "CUTEDSL",
            "NVLINK_ONE_SIDED",
            1,
            False,
            id="tp4-ep4-dp-sharedtp1-cutedsl-nvfp4",
        ),
        # The ctx DEP2 target at 32K tokens per rank on the FFN boundary's NVFP4 rows: one-launch routing,
        # pull combine with the shared output added, FC1 zeroing the payload.
        pytest.param(
            2,
            2,
            True,
            "CUTEDSL",
            "NVLINK_ONE_SIDED",
            32768,
            True,
            id="tp2-ep2-dp-sharedtp1-cutedsl-nvfp4-pull",
        ),
        # The same ctx target on the fused FC1+FC2 kernel, which runs on SM107.
        pytest.param(
            (2, (107,)),
            2,
            True,
            "CUTEDSL_FC12",
            "NVLINK_ONE_SIDED",
            32768,
            True,
            id="tp2-ep2-dp-sharedtp1-fc12-nvfp4-pull",
        ),
        # The ll TP8 decode step (6 rows) on TRTLLM-Gen from the boundary's NVFP4 rows: MoE TP4 (unpadded
        # 576-row shards, the shared expert's 1/tp pieces) and MoE TP2 x EP2 (expert-parallel routing tables).
        pytest.param(4, 1, False, "TRTLLM", "ALLGATHER", 0, True, id="tp4-ep1-trtllm-nvfp4"),
        pytest.param(4, 2, False, "TRTLLM", "ALLGATHER", 0, True, id="tp4-ep2-trtllm-nvfp4"),
    ],
    indirect=["parallel_moe_executor"],
)
def test_deepseek_v41_shared_moe(
    parallel_moe_executor: MPIPoolExecutor | None,
    ep_size: int,
    attention_dp: bool,
    moe_backend: str,
    comm_method: str,
    num_tokens: int,
    nvfp4_input: bool,
) -> None:
    if parallel_moe_executor is None:
        _run_shared_moe(ep_size, attention_dp, moe_backend, comm_method, num_tokens, nvfp4_input)
        return
    world_size = parallel_moe_executor.num_workers
    results = parallel_moe_executor.map(
        _run_shared_moe,
        repeat(ep_size, world_size),
        repeat(attention_dp, world_size),
        repeat(moe_backend, world_size),
        repeat(comm_method, world_size),
        repeat(num_tokens, world_size),
        repeat(nvfp4_input, world_size),
    )
    assert all(result is None for result in results)
