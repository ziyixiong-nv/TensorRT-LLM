# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context pass pairing on two processes with a real all-gather: both ranks reach the same decision
every pass with different queues (one drains early), every request runs, none is moved more than
depth - 1 times, and paired passes leave the ranks' costs closer than arrival order does."""

import os
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.pyexecutor.scheduler import ctx_pass_pairing
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

BUDGET, UNIT, MAX_REQUESTS, CONTEXT_INIT = 32768, 256, 32, 1


class _GlooDist:
    def __init__(self, rank):
        self.tp_rank, self.tp_size, self.pp_size = rank, 2, 1

    def tp_allgather_int64(self, values):
        rows = [None, None]
        dist.all_gather_object(rows, [int(v) for v in values])
        return np.asarray(rows, dtype=np.int64)


def _scheduler():
    scheduler = KVCacheV2Scheduler.__new__(KVCacheV2Scheduler)
    scheduler.max_num_tokens = BUDGET
    scheduler.max_num_requests = MAX_REQUESTS
    scheduler.chunk_unit_size = UNIT
    scheduler._context_init_state_value = CONTEXT_INIT
    scheduler._ctx_demote_uncached_tokens = 0
    scheduler._ctx_demote_released = set()
    scheduler._ctx_pair_deferred = set()
    return scheduler


def _queue(rank, count):
    rng = random.Random(17 + rank)
    return [
        SimpleNamespace(
            py_request_id=1000 * rank + i,
            request_id=1000 * rank + i,
            is_attention_dp_dummy=False,
            state_value=CONTEXT_INIT,
            py_csa2_remote_tail_mode=None,
            context_current_position=0,
            context_remaining_length=new,
            py_uncached_prefill_tokens=new,
            prompt_len=cached + new,
            py_ctx_pair_moves=0,
        )
        for i, (cached, new) in enumerate(
            (rng.choice((0, 65536, 262144, 786432)), rng.randrange(1024, 12288, UNIT))
            for _ in range(count)
        )
    ]


def _run_pass(queue, deferred):
    """The context phase as the scheduler chunks it: started requests first, then arrival order
    with the deferred requests last, each taking what is left of the budget (whole chunk units)."""
    started = [req for req in queue if req.context_current_position > 0]
    waiting = sorted(
        (req for req in queue if req.context_current_position == 0),
        key=lambda req: req.py_request_id in deferred,
    )
    chunks, finished, left = [], [], BUDGET
    for req in started + waiting:
        if left < UNIT or len(chunks) >= MAX_REQUESTS:
            break
        remaining = req.context_remaining_length
        take = remaining if remaining <= left else left // UNIT * UNIT
        chunks.append((req.prompt_len - remaining, take))
        req.context_remaining_length -= take
        req.context_current_position = req.prompt_len - req.context_remaining_length
        left -= take
        if req.context_remaining_length == 0:
            finished.append(req)
    return (
        [req for req in queue if req not in finished],
        finished,
        ctx_pass_pairing.pass_cost(chunks),
    )


def _rank(rank, port, depth, result):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    scheduler = _scheduler()
    executor = SimpleNamespace(dist=_GlooDist(rank), scheduler=scheduler)
    pairer = ctx_pass_pairing.CtxPassPairer(executor, scheduler, depth)
    choices, choose = [], ctx_pass_pairing.choose_passes

    def recording_choose(gathered, depth):
        choice = choose(gathered, depth)
        choices.append(list(choice))
        return choice

    ctx_pass_pairing.choose_passes = recording_choose
    queue = _queue(rank, 160 if rank == 0 else 60)
    decisions, costs, done = [], [], []
    for _ in range(400):
        pairer.before_schedule(queue, set())
        decisions.append(sorted(scheduler._ctx_pair_deferred))
        queue, taken, cost = _run_pass(queue, scheduler._ctx_pair_deferred)
        pairer.after_schedule()
        costs.append(cost)
        done += [req.py_request_id for req in taken]
        assert all(req.py_ctx_pair_moves <= depth - 1 for req in queue)
        remaining = torch.tensor(len(queue))
        dist.all_reduce(remaining, op=dist.ReduceOp.MAX)
        if remaining.item() == 0:
            break
    rows = [None, None]
    dist.all_gather_object(
        rows, (choices, decisions, costs, sorted(done), pairer.num_paired_passes)
    )
    dist.destroy_process_group()
    if rank == 0:
        result.update(rows=rows)


def _run_two_ranks(depth):
    port = 29500 + random.randrange(1000)
    manager = mp.Manager()
    result = manager.dict()
    mp.spawn(_rank, args=(port, depth, result), nprocs=2, join=True)
    return result["rows"]


@pytest.mark.parametrize("depth", [4, 8])
def test_ctx_pass_pairing_two_ranks_agree(depth):
    rows = _run_two_ranks(depth)
    (
        (choices0, decisions0, costs0, done0, paired0),
        (choices1, decisions1, costs1, done1, paired1),
    ) = rows
    # Every pass both ranks took part in the same exchange and chose the same pair of passes.
    assert len(decisions0) == len(decisions1) and len(costs0) == len(costs1)
    assert choices0 == choices1 and len(choices0) == len(decisions0)
    assert any(choice != [0, 0] for choice in choices0) and paired0 + paired1 > 0
    # Every request ran exactly once.
    assert done0 == list(range(160)) and done1 == list(range(1000, 1060))
    # While both ranks have work, pairing keeps the ranks' pass costs closer than arrival order.
    both = [(a, b) for a, b in zip(costs0, costs1) if a and b]
    paired_gap = sum(abs(a - b) for a, b in both) / len(both)
    fcfs_both = list(zip(_fcfs_costs(_queue(0, 160)), _fcfs_costs(_queue(1, 60))))
    fcfs_gap = sum(abs(a - b) for a, b in fcfs_both) / len(fcfs_both)
    assert paired_gap < fcfs_gap


def _fcfs_costs(queue):
    costs = []
    while queue:
        queue, _, cost = _run_pass(queue, set())
        costs.append(cost)
    return costs
