# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A remote tail run as decode verify rows matches the context-step remote tail and the bounded-replay prefill."""

import pytest
import torch
from _deepseek_v41_test_utils import (
    _init_random_weights,
    cache_case,
    canonical_routing,
    global_bytes,
    replay_model_config,
    request,
    run,
)
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole
from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41ForCausalLM

pytestmark = skip_pre_blackwell


@pytest.fixture(params=["auto", "fp8"])
def generation_worker(request):
    """The tiny model as a remote-tail generation worker, with default bounded replay."""
    config, sparse, dtype = replay_model_config(request.param)
    config.extra_attrs["bounded_replay_on_generation"] = True
    model = DeepseekV41ForCausalLM(config).cuda()
    _init_random_weights(model)
    yield model, config, sparse, dtype
    del model
    torch.cuda.empty_cache()


def _swa_rows(manager, request_id, layers, start, end):
    """The SWA cache bytes of positions [start, end) in ``layers``."""
    block = manager.tokens_per_block
    rows = {}
    for layer in layers:
        pages = manager.get_cache_indices(request_id, layer, CSA2CacheRole.SWA)
        data = manager.get_buffers(layer, CSA2CacheRole.SWA)
        rows[layer] = torch.stack(
            [data[pages[p // block], p % block].view(torch.uint8) for p in range(start, end)]
        )
    return rows


def _poison_decoder_swa(manager, request_id, split, start, end):
    """Fill Decoder SWA rows in [start, end) with NaN bytes: a generation worker never computes them."""
    block = manager.tokens_per_block
    for layer in manager.pp_layers:
        if layer < split or not manager.has_swa_cache(layer):
            continue
        pages = manager.get_cache_indices(request_id, layer, CSA2CacheRole.SWA)
        data = manager.get_buffers(layer, CSA2CacheRole.SWA)
        for position in range(start, end):
            data[pages[position // block], position % block].fill_(0x7F)


def _cosine(actual, expected):
    return torch.nn.functional.cosine_similarity(actual.float(), expected.float(), dim=-1)


@pytest.mark.parametrize("width,handoff", [(4, 256), (5, 301)])
def test_decode_tail_rows_match_context_tail_and_bounded_replay_prefill(
    generation_worker, width, handoff
):
    """Whole w-row tail chunks after a transferred prefix run as decode rows: they match the
    context-step tail of the same chunks (bitwise with a BF16 cache), stay close to one
    bounded-replay prefill of the prompt, and never read Decoder SWA below the handoff."""
    model, config, sparse, dtype = generation_worker
    split = model.model.decoder_replay_split
    tail = model.model.decoder_replay_window
    assert model.model.disagg_remote_tail_replay and tail % width == 0
    total = handoff + tail
    generator = torch.Generator(device="cuda").manual_seed(1)
    vocab = config.pretrained_config.text_config.vocab_size
    ids = torch.randint(
        0, vocab, (total + 1,), device="cuda", dtype=torch.int32, generator=generator
    )
    with (
        torch.inference_mode(),
        cache_case(config, sparse, dtype, [total + 1] * 4, [0] * 4, 4) as case,
        canonical_routing(),
    ):
        metadata = case[0]
        manager = metadata.kv_cache_manager
        window = manager.layout.window_size
        reference, context_tail, decode_tail, unfloored = (request(i, total) for i in range(4))

        def advance(req, end):
            assert manager.kv_cache_map[req.py_request_id].resize(None, end)

        def next_step(req):
            out = run(model, metadata, [req], ids[total:], [total], [1], 0, pass_requests=False)
            advance(req, total + 1)
            return out.clone()

        def tail_rows(req, num_contexts):
            rows = []
            for start in range(handoff, total, width):
                if not num_contexts:
                    metadata.csa2_decode_tail_starts = (handoff,)
                rows.append(
                    run(
                        model,
                        metadata,
                        [req],
                        ids[start : start + width],
                        [start],
                        [width],
                        num_contexts,
                        return_context_logits=True,
                        pass_requests=False,
                    ).clone()
                )
                advance(req, start + width)
            metadata.csa2_decode_tail_starts = None
            return torch.cat(rows)

        # The non-remote path: one prefill with decoder bounded replay, then a decode step.
        expected = run(model, metadata, [reference], ids[:total], [0], [total], 1).clone()
        advance(reference, total)
        expected_next = next_step(reference)

        # The context worker's prefix; Decoder SWA below the handoff never reaches the GEN worker.
        for req in (context_tail, decode_tail, unfloored):
            run(model, metadata, [req], ids[:handoff], [0], [handoff], 1, pass_requests=False)
            advance(req, handoff)
            _poison_decoder_swa(manager, req.py_request_id, split, handoff - window, handoff)

        metadata.csa2_remote_tail_mode = "destination"
        metadata.csa2_remote_tail_starts = [handoff]
        context_rows = tail_rows(context_tail, 1)
        metadata.csa2_remote_tail_mode = None
        metadata.csa2_remote_tail_starts = []
        decode_rows = tail_rows(decode_tail, 0)
        context_next = next_step(context_tail)
        decode_next = next_step(decode_tail)

        # Without the floor the same rows read the poisoned Decoder SWA.
        poisoned = run(
            model,
            metadata,
            [unfloored],
            ids[handoff : handoff + width],
            [handoff],
            [width],
            0,
            return_context_logits=True,
            pass_requests=False,
        ).clone()

        layers = [layer for layer in manager.pp_layers if manager.has_swa_cache(layer)]
        kv = {}
        for req in (context_tail, decode_tail):
            metadata.request_ids = [req.py_request_id]
            kv[req.py_request_id] = (
                _swa_rows(manager, req.py_request_id, layers, handoff, total),
                global_bytes(metadata, handoff, total),
            )

    assert not poisoned.isfinite().all()
    assert decode_rows.isfinite().all() and decode_next.isfinite().all()
    (context_swa, context_global), (decode_swa, decode_global) = (
        kv[context_tail.py_request_id],
        kv[decode_tail.py_request_id],
    )
    if dtype == "auto":
        assert torch.equal(decode_rows, context_rows)
        assert torch.equal(decode_next, context_next)
        for decode_kv, context_kv in ((decode_swa, context_swa), (decode_global, context_global)):
            assert all(torch.equal(decode_kv[key], context_kv[key]) for key in context_kv)
    else:
        # Decode rows read their chunk's K/V back from the FP8 cache; context rows use it unquantized.
        cosine = _cosine(decode_rows, context_rows)
        assert cosine.min() > 0.98 and cosine.mean() > 0.99
        assert torch.equal(decode_swa[layers[0]], context_swa[layers[0]])
    # Chunking alone separates w-row tails from one prefill (FP4 rounding of the compressed caches).
    assert _cosine(decode_rows[-1:], expected).min() > 0.99
    assert _cosine(decode_next, expected_next).min() > 0.99
