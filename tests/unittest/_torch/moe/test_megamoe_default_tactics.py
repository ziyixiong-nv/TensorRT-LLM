# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash MegaMoE on four GPUs: the quantized-combine defaults, SM107's gen-phase kernel above 1,024
rows per rank, its decode schedule above the gen-phase table and its token comm launched as a programmatic dependent
match the previous kernels, defaults and launch bit for bit."""

import os
import pickle
import sys

import cloudpickle
import pytest
import torch
from _torch.moe.quantize_utils import NVFP4QuantizeUtil
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import (
    RenormalizeMoeRoutingMethod,
    SwigluActivation,
    create_moe,
)
from tensorrt_llm._utils import get_sm_version, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_WORLD_SIZE = 4
_NUM_EXPERTS = 384
_TOP_K = 6
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


# (live tokens on rank 0, expected rung) of the quantized-combine check: the per-tile publish tactic
# and the bulk FC2 store from 2048 tokens per rank.
_COMBINE_RUNG_TOKENS = ((1000, 1024), (1664, 2048))


def _run_quantized_combine() -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    os.environ["MEGAMOE_COMBINE_FORMAT"] = "16e2m1xbf16"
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
    quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    max_rung = max(rung for _, rung in _COMBINE_RUNG_TOKENS)
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            num_experts=_NUM_EXPERTS,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=quant_config,
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=max_rung,
        moe_max_num_tokens=max_rung,
    )
    with torch.device(f"cuda:{rank}"), torch.inference_mode():
        torch.manual_seed(1701)
        quantizer = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=quant_config,
        )
        weights = quantizer.create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        with create_moe(
            routing_method=RenormalizeMoeRoutingMethod(top_k=_TOP_K),
            model_config=model_config,
            reduce_results=False,
            activation=SwigluActivation(clamp=10.0),
        ) as moe:
            assert moe.backend.combine_format == "16e2m1xbf16"
            moe.load_weights([weights])
            moe.post_load_weights()
            del weights
            for tokens, rung in _COMBINE_RUNG_TOKENS:
                assert rung in moe.backend._maxt_buckets, moe.backend._maxt_buckets
                torch.manual_seed(1702 + rank)
                x = torch.randn((tokens, _HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
                logits = torch.randn((tokens, _NUM_EXPERTS), dtype=torch.bfloat16)
                counts = [tokens] * world_size

                def run(tactic):
                    with pytest.MonkeyPatch.context() as patch:
                        patch.setattr(
                            op,
                            "_default_megamoe_tactic_for_key",
                            lambda key, *, num_tokens: tactic,
                        )
                        patch.setattr(op, "_megamoe_default_tactic_candidates", lambda t: (t,))
                        return moe(x, logits, all_rank_num_tokens=counts).clone()

                # The previous default publishes FC2 completions in batches of 4 tiles.
                reference = run(op._MEGAMOE_NONBULK_STANDALONE_TACTIC)
                assert torch.isfinite(reference).all()
                for tactic in (
                    op._MEGAMOE_QUANTIZED_COMBINE_TACTIC,
                    op._MEGAMOE_NVFP4_COMBINE_BULK_TACTIC,
                ):
                    torch.testing.assert_close(run(tactic), reference, rtol=0, atol=0)
                default = moe(x, logits, all_rank_num_tokens=counts).clone()
                torch.testing.assert_close(default, reference, rtol=0, atol=0)


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="MegaMoE CuteDSL on SM100/SM103")
def test_megamoe_quantized_combine_tactics_bitwise() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        _run_quantized_combine()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(_run_quantized_combine) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)


# Rows per rank of the SM107 checks: a gen-phase bucket above 1,024 rows (scale factors on the plain plane), and
# one above the gen-phase table.
_SM107_GENPHASE_ROWS = 2048
# Gen-phase checks at DEP16 per-rank load (24 experts per rank): 384 and 512 tokens per expert.
_SM107_DEP16_CHECKS = ((1536, 96), (2048, 96))
_SM107_DECODE_ROWS = 2560


def _sm107_forward(rows: int, patches: tuple = (), num_experts: int = _NUM_EXPERTS) -> torch.Tensor:
    """One forward of a fresh four-rank MoE at ``rows`` tokens per rank with ``patches`` on the MegaMoE op."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    rank, world_size = mpi_rank(), mpi_world_size()
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            num_experts=num_experts,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=quant_config,
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=rows,
        moe_max_num_tokens=rows,
    )
    with pytest.MonkeyPatch.context() as patch:
        # Compiled kernels and local workspaces are cached per tactic, not per kernel class.
        patch.setattr(op.Sm100MegaMoENvfp4Runner, "kernel_cache", {})
        patch.setattr(op.Sm100MegaMoENvfp4Runner, "_kernel_descriptor_cache", {})
        patch.setattr(op, "_MEGAMOE_LOCAL_WORKSPACE_CACHE", {})
        patch.setattr(op, "_MEGAMOE_FENCED_KEYS", set())
        patch.setattr(op, "_MEGAMOE_FENCED_KEY_WS_REFS", {})
        for name, value in patches:
            patch.setattr(op, name, value)
        torch.manual_seed(1701)
        quantizer = NVFP4QuantizeUtil(
            num_experts=num_experts,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=quant_config,
        )
        weights = quantizer.create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        with create_moe(
            routing_method=RenormalizeMoeRoutingMethod(top_k=_TOP_K),
            model_config=model_config,
            reduce_results=False,
            activation=SwigluActivation(clamp=10.0),
        ) as moe:
            moe.load_weights([weights])
            moe.post_load_weights()
            del weights
            torch.manual_seed(1702 + rank)
            x = torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
            logits = torch.randn((rows, num_experts), dtype=torch.bfloat16)
            return moe(x, logits, all_rank_num_tokens=[rows] * world_size).clone()


def _run_sm107_decode_schedule() -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    rank = mpi_rank()
    torch.cuda.set_device(rank)
    with torch.device(f"cuda:{rank}"), torch.inference_mode():
        genphase = _sm107_forward(_SM107_GENPHASE_ROWS)
        # The generic kernel and tactic these rows took while the gen-phase table ended at 1,024.
        generic = _sm107_forward(
            _SM107_GENPHASE_ROWS, (("_SM107_GENPHASE_MAX_TOKENS_PER_RANK", 1024),)
        )
        assert torch.isfinite(generic).all()
        torch.testing.assert_close(genphase, generic, rtol=0, atol=0)
        for rows, num_experts in _SM107_DEP16_CHECKS:
            genphase = _sm107_forward(rows, num_experts=num_experts)
            generic = _sm107_forward(
                rows, (("_SM107_GENPHASE_MAX_TOKENS_PER_RANK", 1024),), num_experts=num_experts
            )
            assert torch.isfinite(generic).all()
            torch.testing.assert_close(genphase, generic, rtol=0, atol=0)
        default = _sm107_forward(_SM107_DECODE_ROWS)
        previous = op.default_megamoe_tactic(_SM107_DECODE_ROWS)
        reference = _sm107_forward(
            _SM107_DECODE_ROWS,
            (
                ("_default_megamoe_tactic_for_key", lambda key, *, num_tokens: previous),
                ("_megamoe_default_tactic_candidates", lambda t: (t,)),
            ),
        )
        assert torch.isfinite(reference).all()
        torch.testing.assert_close(default, reference, rtol=0, atol=0)


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(get_sm_version() != 107, reason="SM107 decode schedule")
def test_megamoe_sm107_decode_schedule_bitwise() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        _run_sm107_decode_schedule()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(_run_sm107_decode_schedule) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)


# Rows per rank of the token comm launch check: the mid and hi decode shapes.
_SM107_TOKEN_COMM_ROWS = (126, 864, 1266)


def _run_sm107_token_comm_launch() -> None:
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.rubin.inference.mega import (
        token_comm_gen_specialized as token_comm,
    )

    rank = mpi_rank()
    torch.cuda.set_device(rank)
    with torch.device(f"cuda:{rank}"), torch.inference_mode():
        for rows in _SM107_TOKEN_COMM_ROWS:
            programmatic = _sm107_forward(rows)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(token_comm.GenphaseTokenComm, "programmatic_launch", False)
                plain = _sm107_forward(rows)
            assert torch.isfinite(plain).all()
            torch.testing.assert_close(programmatic, plain, rtol=0, atol=0)


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(get_sm_version() != 107, reason="SM107 gen-phase token comm")
def test_megamoe_sm107_token_comm_launch_bitwise() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        _run_sm107_token_comm_launch()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(_run_sm107_token_comm_launch) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)
