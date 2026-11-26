# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 MoE on Rubin, four GPUs (attention DP, EP4): a forked shared expert whose DeepGEMM GEMMs run on a
few SMs beside the fused-comm MegaMoE launch gives the layer output of one running them on every SM, bit for bit."""

import pickle
import sys
from typing import Optional

import cloudpickle
import pytest
import torch
from _torch.moe.quantize_utils import FP8BlockScalesQuantizeUtil, NVFP4QuantizeUtil
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models import modeling_deepseekv4
from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4MoE
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_WORLD_SIZE = 4
_NUM_EXPERTS = 384
_TOP_K = 6
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304
# Decode rows per rank at two launch buckets whose top-k sum is deterministic.
_ROWS = (72, 144)

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    """Fail on every rank together, so no rank is left waiting in the next collective."""
    problems = mpi_allgather(problem)
    assert not any(problems), problems


def _run() -> None:
    rank, world_size = mpi_rank(), mpi_world_size()
    torch.cuda.set_device(rank)
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    shared_quant_config = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128)
    routed_quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            num_experts=_NUM_EXPERTS,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=1.5,
            n_hash_layers=0,
            n_shared_experts=1,
            vocab_size=129280,
            swiglu_limit=10.0,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=shared_quant_config,
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=max(_ROWS),
        moe_max_num_tokens=max(_ROWS),
    )
    with torch.device("cuda", rank), torch.inference_mode():
        torch.manual_seed(1701)
        routed_weights = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=routed_quant_config,
        ).create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        shared_weights = FP8BlockScalesQuantizeUtil(
            num_experts=1,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=shared_quant_config,
        ).create_weights(use_e8m0_scale=True)
        moe = DeepseekV4MoE(
            num_experts=_NUM_EXPERTS,
            top_k=_TOP_K,
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            shared_expert_intermediate_size=_INTERMEDIATE_SIZE,
            aux_stream_dict={
                AuxStreamType.MoeShared: torch.cuda.Stream(),
                AuxStreamType.MoeChunkingOverlap: torch.cuda.Stream(),
            },
            dtype=torch.bfloat16,
            model_config=model_config,
            override_quant_config=routed_quant_config,
            layer_idx=0,
        )
        assert isinstance(moe.experts.backend, MegaMoECuteDsl) and moe.shared_experts is not None
        moe.experts.load_weights([routed_weights])
        moe.experts.post_load_weights()
        moe.gate.load_weights(
            [
                {
                    "weight": torch.randn(_NUM_EXPERTS, _HIDDEN_SIZE) / _HIDDEN_SIZE**0.5,
                    "e_score_correction_bias": torch.randn(_NUM_EXPERTS) * 0.05,
                }
            ]
        )
        moe.shared_experts.gate_up_proj.load_weights(
            [
                {k: shared_weights[f"0.{w}.{k}"] for k in ("weight", "weight_scale")}
                for w in ("w1", "w3")
            ]
        )
        moe.shared_experts.down_proj.load_weights(
            [{k: shared_weights[f"0.w2.{k}"] for k in ("weight", "weight_scale")}]
        )
        moe.shared_experts.gate_up_proj.post_load_weights()
        moe.shared_experts.down_proj.post_load_weights()
        # Every forward forks the shared expert onto its stream, as a decode graph does.
        moe.eager_overlap_min_tokens = 1

        gen = torch.Generator().manual_seed(1900 + rank)
        for rows in _ROWS:
            counts = [rows] * world_size
            x = torch.randn((rows, _HIDDEN_SIZE), generator=gen, device="cpu") * 0.2
            x = x.to(torch.bfloat16).cuda()
            outputs = []
            for sms in (modeling_deepseekv4._SHARED_EXPERT_SM107_MEGAMOE_SMS, 1 << 20):
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(modeling_deepseekv4, "_SHARED_EXPERT_SM107_MEGAMOE_SMS", sms)
                    # The output aliases the bucket's combine buffer, which the next call reuses.
                    outputs.append(moe(x, all_rank_num_tokens=counts).clone())
            torch.cuda.synchronize()
            capped, full = outputs
            problem = None
            if not torch.isfinite(capped).all() or capped.abs().max() == 0:
                problem = f"{rows} rows: degenerate output"
            elif not torch.equal(capped, full):
                problem = f"{rows} rows: the capped shared expert changed the output"
            _assert_on_all_ranks(problem)


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(get_sm_version() != 107, reason="The shared expert's SM cap is SM107 only")
def test_megamoe_shared_expert_sms() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        _run()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(_run) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)
