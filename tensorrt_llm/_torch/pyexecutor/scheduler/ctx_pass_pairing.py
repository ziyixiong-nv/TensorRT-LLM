# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-agreed pairing of the context passes of a two-rank attention-DP context server.

Both ranks run every pass together and each MoE exchange waits for the slower rank, so a pass costs
about the larger of the two ranks' work. With a deep queue a rank can run a later pass first: each
rank estimates its next ``depth`` passes in arrival order (``plan_context_candidates``), one small
all-gather per pass gives every rank all estimates, and every rank picks the same pair of passes
whose costs are closest. A rank that runs its pass ``i`` moves the not-started requests of its
passes before ``i`` behind the others for this pass; a request is moved at most ``depth - 1``
times, and started requests are never moved. Scheduling only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Sequence

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from .scheduler_v2 import KVCacheV2Scheduler

# Passes each rank offers per decision: TLLM_CTX_PASS_PAIRING (0 turns pairing off).
DEFAULT_DEPTH = 4
MAX_DEPTH = 8
# A pass's cost in prefill tokens: its tokens, ~1M attended query x key pairs per token and a
# fixed ~384 tokens per request (DeepSeek-V4.1 context passes on SM107).
ATTENDED_PAIRS_PER_TOKEN = 1 << 20
REQUEST_TOKENS = 384


@dataclass
class PassCandidate:
    """One of a rank's next passes: its estimated cost and the not-started requests it would run."""

    cost: int = 0
    request_ids: list[int] = field(default_factory=list)
    # Some not-started request of this pass has been moved depth - 1 times.
    overdue: bool = False


def pass_cost(chunks: Sequence[tuple[int, int]]) -> int:
    """Cost in prefill tokens of ``(cached tokens, new tokens)`` chunks run in one pass."""
    tokens = sum(new for _, new in chunks)
    pairs = sum(new * (cached + new // 2) for cached, new in chunks)
    return tokens + pairs // ATTENDED_PAIRS_PER_TOKEN + REQUEST_TOKENS * len(chunks)


def choose_passes(gathered: Sequence[Sequence[int]], depth: int) -> list[int]:
    """Every rank's pass index from the gathered ``(enabled, candidates, overdue, cost_0, ...)``
    rows: the pair with the closest costs, the earlier passes on a tie; index 0 for a rank whose
    first pass is overdue, and 0 everywhere unless both ranks offer a pass."""
    if len(gathered) != 2 or not all(row[0] and row[1] > 0 for row in gathered):
        return [0] * len(gathered)
    options = [[0] if row[2] else range(min(int(row[1]), depth)) for row in gathered]
    best = min(
        (abs(int(gathered[0][3 + i]) - int(gathered[1][3 + j])), i + j, i, j)
        for i in options[0]
        for j in options[1]
    )
    return [best[2], best[3]]


class CtxPassPairer:
    """Per-executor state, used on the executor thread around ``schedule_request``."""

    def __init__(self, executor, scheduler: "KVCacheV2Scheduler", depth: int):
        self.executor = executor
        self.scheduler = scheduler
        self.depth = depth
        self.num_paired_passes = 0

    def before_schedule(self, active_requests, inflight_ids) -> None:
        try:
            candidates = self.scheduler.plan_context_candidates(
                active_requests, inflight_ids, self.depth
            )
        except Exception as error:  # noqa: BLE001 - a rank that skips the all-gather hangs the other
            logger.warning(f"Context pass pairing: no plan this pass ({error!r})")
            candidates = []
        costs = [c.cost for c in candidates] + [0] * (MAX_DEPTH - len(candidates))
        overdue = bool(candidates) and candidates[0].overdue
        gathered = self.executor.dist.tp_allgather_int64(
            [1, len(candidates), int(overdue), *costs]
        ).tolist()
        index = choose_passes(gathered, self.depth)[self.executor.dist.tp_rank]
        deferred: set[int] = set()
        for candidate in candidates[:index]:
            deferred.update(candidate.request_ids)
        if deferred:
            self.num_paired_passes += 1
            for req in active_requests:
                if req.py_request_id in deferred:
                    req.py_ctx_pair_moves += 1
        self.scheduler.set_ctx_pair_deferred(deferred)

    def after_schedule(self) -> None:
        self.scheduler.set_ctx_pair_deferred(set())


def pairing_depth() -> int:
    """Passes each rank offers per decision (TLLM_CTX_PASS_PAIRING, default 4, at most 8; 0 or 1 off)."""
    value = os.environ.get("TLLM_CTX_PASS_PAIRING")
    depth = DEFAULT_DEPTH if value is None else int(value)
    return min(max(depth, 0), MAX_DEPTH)


def install_ctx_pass_pairing(executor) -> Optional[CtxPassPairer]:
    """Attach a pairer to a disaggregated two-rank attention-DP context executor whose scheduler
    chunks context requests."""
    from .scheduler_v2 import KVCacheV2Scheduler

    depth = pairing_depth()
    scheduler = executor.scheduler
    if not (
        depth > 1
        and isinstance(scheduler, KVCacheV2Scheduler)
        and scheduler.chunking_enabled
        and executor.enable_attention_dp is True
        and executor.kv_cache_transceiver is not None
        and executor.dist.tp_size == 2
        and executor.dist.pp_size == 1
    ):
        return None
    logger.info(f"Context pass pairing: each rank offers its next {depth} passes")
    return CtxPassPairer(executor, scheduler, depth)
