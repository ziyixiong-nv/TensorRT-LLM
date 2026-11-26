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
"""TLLM_LEAN_REQUEST_LOOPS: a decode run under KV pressure schedules and responds as with the general loops."""

import gc
from unittest.mock import MagicMock

import pytest
import torch

import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, KvCacheConfig
from tensorrt_llm.mapping import Mapping

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType

DRAFT_LEN = 3
MAX_BATCH = 256
STEPS = 40


def _replay(lean: bool) -> list:
    """Admit requests until the KV pool is full, then decode with staggered finishes; record every pass."""
    manager = KVCacheManagerV2(
        KvCacheConfig(enable_block_reuse=False, max_gpu_total_bytes=512 << 10),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=4096,
        max_batch_size=MAX_BATCH,
        max_num_tokens=256,
        mapping=Mapping(),
        dtype=DataType.HALF,
    )
    # A token budget below the batch's demand also stops some passes early.
    scheduler = KVCacheV2Scheduler(
        max_batch_size=MAX_BATCH,
        max_num_tokens=8 * (1 + DRAFT_LEN),
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        enable_recompute_pause=False,
    )
    assert scheduler._lean_generation is lean

    active = []
    for request_id in range(MAX_BATCH):
        added = manager.add_dummy_requests(
            [request_id],
            token_nums=[33 + 5 * (request_id % 7)],
            is_gen=True,
            max_num_draft_tokens=DRAFT_LEN,
        )
        if added is None:
            break
        request = added[0]
        request.streaming = True
        # Staggered stream-interval phases and lengths; some finish on a stream-interval iteration.
        request.py_decoding_iter = 2 + request_id % 3
        request.py_finish_at = 10 + 2 * (request_id % 9)
        active.append(request)
    # The pool is full: a request's next block comes only from evictions and finished requests.
    assert 6 <= len(active) < MAX_BATCH, f"{len(active)} requests did not fill the pool"

    enqueued, terminated = [], []
    executor = object.__new__(PyExecutor)
    executor.active_requests = active
    executor.perf_manager = MagicMock(enabled=False)
    executor.perf_manager.get_timestamp.return_value = None
    executor.iter_counter = 0
    executor.stream_interval = 3
    executor.first_content_emit_iters = 1
    executor.disable_overlap_scheduler = False
    executor.force_terminate_ctx_for_partial_reuse = False
    executor._is_kv_manager_v2 = True
    executor.kv_cache_manager = manager
    executor._disagg_coordinator = MagicMock()
    executor._maybe_attach_ctx_usage = lambda request, response: None
    executor._enqueue_responses = enqueued.extend

    def terminate(request):
        terminated.append(request.py_request_id)
        manager.free_resources(request)

    executor._terminate_request = terminate

    transcript = []
    for step in range(STEPS):
        output = scheduler.schedule_request(executor.active_requests, set())
        transcript.append(
            (
                step,
                [r.py_request_id for r in output.generation_requests],
                [r.py_request_id for r in output.paused_requests],
                sorted(
                    (rid, cache.capacity, cache.is_active)
                    for rid, cache in manager.kv_cache_map.items()
                ),
            )
        )
        for request in output.generation_requests:
            request.add_new_token(step, 0)
            request.py_decoding_iter += 1
            if request.py_decoding_iter >= request.py_finish_at:
                request.finish_by(FinishReason.LENGTH, 0)
        enqueued.clear()
        terminated.clear()
        executor.iter_counter += 1
        PyExecutor._handle_responses(executor, lean=lean)
        transcript.append(
            (
                [
                    (rid, response.result.is_final, bytes(response.result._result))
                    for rid, response in enqueued
                ],
                list(terminated),
                [r.py_request_id for r in executor.active_requests],
            )
        )
    for request in executor.active_requests:
        manager.free_resources(request)
    manager.shutdown()
    return transcript


@pytest.mark.skipif(not torch.cuda.is_available(), reason="allocates real KV cache pools")
def test_lean_request_loops_match_general_loops(monkeypatch) -> None:
    torch.cuda.init()
    transcripts = []
    for lean in (False, True):
        monkeypatch.setenv("TLLM_LEAN_REQUEST_LOOPS", "1" if lean else "0")
        transcripts.append(_replay(lean))
        gc.collect()
        torch.cuda.empty_cache()
    general, lean = transcripts
    # The run must exercise allocation failures and finishes.
    assert any(paused for _, _, paused, _ in general[0::2]), f"no allocation failure: {general[-2]}"
    assert any(terminated for _, terminated, _ in general[1::2]), (
        f"no finished request: {general[-1]}"
    )
    assert lean == general
