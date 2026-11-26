# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A bounded-replay DeepSeek-V4.1 context worker on attention DP with the overlap scheduler."""

import os

import pytest
import torch
from utils.llm_data import llm_models_root
from utils.util import skip_pre_blackwell

from tensorrt_llm import LLM, DisaggregatedParams, SamplingParams

__extra_import_path__ = ["~/tests/integration"]
from defs.deepseek_v41_serving import model_kwargs


@skip_pre_blackwell
def test_context_worker_pads_idle_attention_dp_rank_with_context_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One request at a time leaves an attention-DP rank idle, padded by a context-row dummy."""
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two GPUs")
    model_dir = llm_models_root() / os.environ.get(
        "TRTLLM_V41_TEST_CHECKPOINT", "DeepSeek-V4.1-Flash-NVFP4"
    )
    if not (model_dir / "config.json").is_file():
        pytest.skip(f"Checkpoint not present at {model_dir}")
    # The context role prunes the decoder, so the cache cannot run generation rows.
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    # NIXL registers the KV pools over node-local UCX transports.
    monkeypatch.setenv("UCX_TLS", "cuda_ipc,cuda_copy,sm,self,tcp")
    kwargs = model_kwargs(2, attention_dp=True) | {
        "bounded_replay_on_generation": True,
        "cuda_graph_config": None,
        "cache_transceiver_config": {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
            # No generation worker pulls the KV; release it promptly.
            "kv_transfer_timeout_ms": 1000,
        },
    }
    moe_backend = os.environ.get("TRTLLM_V41_TEST_MOE_BACKEND")
    if moe_backend:
        kwargs["moe_config"] = {"backend": moe_backend}
    with LLM(str(model_dir), **kwargs) as llm:
        assert not llm.args.disable_overlap_scheduler
        for prompt in (list(range(1000, 1300)), list(range(3000, 3200))):
            output = llm.generate(
                prompt,
                SamplingParams(max_tokens=1),
                disaggregated_params=DisaggregatedParams(request_type="context_only"),
            )
            assert output.disaggregated_params.request_type == "context_only"
            assert output.disaggregated_params.ctx_request_id is not None
