# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP16 decode admission through the engine's attention-DP router, on a churned queue."""

import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep16.modeling import (
    _ROW_TOKENS,
    _GenerationAdmission,
)
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import ADPRouter
from tensorrt_llm.bindings.executor import RequestType
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY
from tensorrt_llm.llmapi.llm_args import AttentionDpConfig

pytestmark = pytest.mark.cpu_only

RANKS, SLOTS, OUTPUT_TOKENS = 16, 12, 1024
# Tokens per rank in the full-attention pool, sized so that it holds requests back on this churn.
CAPACITY = 1_500_000
MAX_SEQ_LEN, LEAD, BLOCK = 1 << 20, 34, 32


def _churn(planner: _GenerationAdmission | None) -> tuple[float, float, int]:
    """Admit through the router at every step while requests arrive and finish.

    With ``planner``, check each round. Return the mean step width, the mean modelled step cost
    (padded rows and the heaviest rank's KV) and the rounds held back by KV.
    """
    dist = MagicMock(tp_size=RANKS, has_cp_helix=False)
    # Every rank reports the same pool.
    dist.tp_allgather_int64.return_value.tolist.return_value = [
        [CAPACITY, MAX_SEQ_LEN, LEAD, BLOCK]
    ] * RANKS
    router = ADPRouter.create(
        dist=dist,
        has_seq_slot_headroom=False,
        attention_dp_config=AttentionDpConfig(enable_kv_balanced_admission=True),
        kv_balanced_admission_planner=planner,
    )
    need = None if planner is None else planner.request_tokens
    rng = random.Random(7)
    queue = FCFSWaitingQueue()
    live = [{} for _ in range(RANKS)]
    steps, widths, cost, held_back, next_id = 4000, 0, 0, 0, 0
    for step in range(steps):
        for held in live:
            for rid in [rid for rid, active in held.items() if active.end <= step]:
                del held[rid]
        while rng.random() < 0.3:
            prompt = min(1_000_000, int(rng.lognormvariate(11.4, 1.0)))
            life = int(rng.paretovariate(1.6) * 88)
            request = SimpleNamespace(
                num_input_tokens=prompt,
                max_tokens=OUTPUT_TOKENS,
                life=life,
                request_type=RequestType.REQUEST_TYPE_GENERATION_ONLY,
                py_scheduling_params=None,
                py_conversation_params=None,
                py_prompt_trimmed_prefix=0,
                priority=DEFAULT_REQUEST_PRIORITY,
            )
            queue.add_request(RequestQueueItem(next_id, request))
            next_id += 1
        states = []
        for rank, held in enumerate(live):
            dist.tp_rank = rank
            states.append(router.create_rank_state(list(held.values()), []))
        queued = list(queue)
        max_new = RANKS * SLOTS - sum(len(held) for held in live)
        chosen, placement = router.pop_requests(queue, states, max_new, SLOTS)
        routed, _ = router.route_requests(states, chosen, SLOTS, placement)
        for rank, items in routed.items():
            for item in items:
                live[rank][item.id] = SimpleNamespace(
                    py_orig_prompt_len=item.request.num_input_tokens,
                    py_max_new_tokens=OUTPUT_TOKENS,
                    end=step + item.request.life,
                )
        counts = [len(held) for held in live]
        widths += max(counts)
        cost += _ROW_TOKENS * max(counts) + max(
            sum(r.py_orig_prompt_len for r in held.values()) for held in live
        )
        if need is None:
            continue
        reserved = [
            sum(need(r.py_orig_prompt_len, r.py_max_new_tokens) for r in held.values())
            for held in live
        ]
        assert max(reserved) <= CAPACITY
        # A request is passed over only when it does not fit in the place of a later admitted one.
        position = {item.id: i for i, item in enumerate(queued)}
        for item in chosen:
            rest = reserved[placement[item.id]] - need(item.request.num_input_tokens, OUTPUT_TOKENS)
            for earlier in queued[: position[item.id]]:
                if earlier.id not in placement:
                    assert rest + need(earlier.request.num_input_tokens, OUTPUT_TOKENS) > CAPACITY
        # The request left at the head has no rank with a free slot and room for it.
        if queue:
            head = need(queue.peek_request().request.num_input_tokens, OUTPUT_TOKENS)
            assert all(c >= SLOTS or kv + head > CAPACITY for c, kv in zip(counts, reserved))
            held_back += min(counts) < SLOTS
    return widths / steps, cost / steps, held_back


def test_dep16_admits_in_queue_order_within_the_pool_on_a_cheaper_step():
    """Every request that fits is admitted in queue order, no rank outgrows its pool, and the
    lockstep step is narrower and cheaper than with the engine's own planner."""
    width, cost, held_back = _churn(
        _GenerationAdmission(capacity=CAPACITY, max_seq_len=MAX_SEQ_LEN, lead=LEAD, block=BLOCK)
    )
    engine_width, engine_cost, _ = _churn(None)
    assert held_back
    assert width < engine_width
    assert cost < 0.98 * engine_cost
