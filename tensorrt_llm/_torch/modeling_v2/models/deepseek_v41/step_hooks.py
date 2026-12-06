# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine step-loop hooks every DeepSeek-V4.1 target declares (``runtime_hooks``).

Matches ``DeepseekV41ForCausalLM.runtime_hooks`` in ``models/modeling_deepseekv41.py``.
"""

from __future__ import annotations

import dataclasses

from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._utils import is_sm_100f

STEP_HOOKS = RuntimeHooks(
    stage_decode_inputs=True,
    prioritize_decode_graphs=True,
    prompts_to_owners=True,
    merge_tuned_tactics_across_ranks=True,
    iteration_timing_one_event=True,
    ctx_pass_pairing=True,
    lean_request_loops=True,
)
SPEC_STEP_HOOKS = dataclasses.replace(
    STEP_HOOKS,
    loop_on_execution_stream=True,
    skip_adp_count_gather=True,
    skip_verify_row_gather=True,
)


def step_hooks(spec_config) -> RuntimeHooks:
    """Return DeepSeek-V4.1 runtime hooks (speculative set when ``spec_config`` is present)."""
    steady = is_sm_100f()
    base = SPEC_STEP_HOOKS if spec_config is not None else STEP_HOOKS
    return dataclasses.replace(
        base,
        steady_decode_prepare=steady,
        pack_spec_rng_uploads=steady,
    )
