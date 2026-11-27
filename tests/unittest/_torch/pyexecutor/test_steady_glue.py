# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The steady glue: a steady decode step's staging launch also doing the graph's Engram pre-replay refresh
(for joining requests, with their history seeds) writes what the staging launch plus the replay's own hook
write, bit for bit."""

import random
import types

import pytest
import torch
from _torch.helpers import create_mock_cuda_graph_runner

from tensorrt_llm._torch.modules.engram import EngramConfig, EngramHashProvider, EngramPreReplayHook
from tensorrt_llm._torch.modules.engram import engram as engram_module
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.steady_spec_prepare import SteadyMtpPrepare
from tensorrt_llm._torch.speculative.spec_sampler_base import StepOutputRows
from tensorrt_llm._utils import is_sm_100f

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),
    reason="The steady glue's one-launch Engram refresh runs on the SM100 family",
)

SLOTS, MAX_SEQ = 8, 4096


def _provider(monkeypatch, ngram, heads, layers):
    bound = torch.iinfo(torch.int64).max // 256
    mapping = types.SimpleNamespace(
        compressed_tokenizer=types.SimpleNamespace(lookup_table=torch.arange(256) // 2),
        pad_id=-7,
        layer_multipliers={
            layer: torch.tensor([bound - 2 * (layer + i) for i in range(ngram)]) for layer in layers
        },
        vocab_size_across_layers={
            layer: [
                [101 + 2 * (order * heads + head) for head in range(heads)]
                for order in range(ngram - 1)
            ]
            for layer in layers
        },
    )
    monkeypatch.setattr(engram_module, "NgramHashMapping", lambda **kwargs: mapping)
    config = EngramConfig(layer_ids=list(layers), max_ngram_size=ngram, n_head_per_ngram=heads)
    return EngramHashProvider(config)


class _Side:
    """One engine's steady decode path: graph runner with the Engram hook, provider, steady prepare."""

    def __init__(self, monkeypatch, engram, glue, b, t, slots, bases):
        n = b * t
        self.provider = _provider(monkeypatch, *engram)
        self.runner = create_mock_cuda_graph_runner(n, max_num_tokens=n)
        self.key = KeyType(batch_size=b, draft_len=t - 1)
        self.hook_calls = 0
        i32 = dict(dtype=torch.int32, device="cuda")
        self.buffers = types.SimpleNamespace(
            input_ids_cuda=torch.zeros((n,), **i32),
            draft_tokens_cuda=torch.zeros((n,), **i32),
            previous_batch_indices_cuda=torch.zeros((n,), **i32),
            previous_pos_indices_cuda=torch.zeros((n,), **i32),
            previous_pos_id_offsets_cuda=torch.zeros((n,), **i32),
            previous_kv_lens_offsets_cuda=torch.zeros((b,), **i32),
            position_ids_cuda=torch.zeros((n,), **i32),
            mrope_position_ids_cuda=None,
            gather_ids_cuda=torch.zeros((n,), **i32),
        )
        self.requests = [
            types.SimpleNamespace(
                py_request_id=100 + r,
                py_seq_slot=slot,
                py_batch_idx=slot,
                is_dummy=False,
                py_multimodal_data=None,
                py_needs_onehot_draft_probs=False,
                max_beam_num_tokens=base + 1,
                py_num_compressed_tokens=0,
                py_prompt_len=1,
            )
            for r, (slot, base) in enumerate(zip(slots, bases))
        ]
        self.attn = types.SimpleNamespace(
            is_cuda_graph=True,
            num_ctx_tokens=0,
            num_tokens=n,
            request_ids=[request.py_request_id for request in self.requests],
            seq_lens=torch.full((b,), t, dtype=torch.int32),
            seq_lens_kv=torch.full((b,), t, dtype=torch.int32),
            kv_cache_manager=types.SimpleNamespace(max_seq_len=MAX_SEQ),
        )

        def refresh(key, num_tokens, static_tensors, current_inputs):
            # DeepseekV41ForCausalLM's hook (_compute_engram_hashes with refresh=True).
            self.hook_calls += 1
            attn = current_inputs["attn_metadata"]
            self.provider.refresh_captured_hashes(
                static_tensors["input_ids"][:num_tokens].view(-1)[: attn.num_tokens],
                position_ids=static_tensors["position_ids"][..., :num_tokens][
                    ..., : attn.num_tokens
                ],
                request_ids=attn.request_ids,
                seq_lens_host=attn.seq_lens,
                max_seq_len=attn.kv_cache_manager.max_seq_len,
                padded_num_tokens=num_tokens,
            )

        self.runner.register_pre_replay_hook(EngramPreReplayHook(self.provider, refresh))
        self.steady = SteadyMtpPrepare(
            max_batch_size=b,
            max_num_tokens=n,
            max_tokens_per_step=t,
            use_mrope=False,
            has_static_inputs=True,
            graph_runner=self.runner if glue else None,
            steady_decode_prepare=True,
        )
        assert (self.steady.glue_provider is not None) == glue

    def full_pass(self, ids, positions, seeds):
        """The recorded full pass: history seeds, the provider's own refresh, graph capture, record."""
        for request, seed in zip(self.requests, seeds):
            self.provider.queue_history_seed(request.py_request_id, *seed)
        n = ids.numel()
        hashes = self.provider.compute_hashes(
            ids,
            position_ids=positions,
            request_ids=self.attn.request_ids,
            seq_lens_host=self.attn.seq_lens,
            max_seq_len=MAX_SEQ,
            padded_num_tokens=n,
        )
        static = self.runner.shared_static_tensors
        inputs = dict(
            attn_metadata=self.attn,
            input_ids=static["input_ids"][:n],
            position_ids=static["position_ids"][:, :n],
        )
        layers = sorted(hashes)
        self.runner.capture(
            self.key,
            lambda inputs: torch.cat(
                [inputs["input_ids"].long()] + [hashes[layer].view(-1) for layer in layers]
            ),
            inputs,
        )
        self.steady.record_batch(
            requests=self.requests,
            prompt_lengths=[1] * len(self.requests),
            sequence_lengths=[n // len(self.requests)] * len(self.requests),
            tokens_per_step=n // len(self.requests),
            runtime_draft_len=n // len(self.requests) - 1,
            num_extra_kv_tokens=0,
            use_full_generation_page_table=False,
            attn_metadata=self.attn,
            spec_metadata=object(),
            static_tensors=static,
        )

    def admit(self, slots, bases, seeds, tokens):
        """New requests take the batch's rows at their first step, their history seeds queued as at a
        disaggregated generation request's arrival."""
        for request in self.requests:
            self.provider.release_request_state(request.py_request_id)
        self.requests = [
            types.SimpleNamespace(
                py_request_id=200 + r,
                py_seq_slot=slot,
                py_batch_idx=None,
                is_dummy=False,
                py_multimodal_data=None,
                py_needs_onehot_draft_probs=False,
                max_beam_num_tokens=base + 1,
                py_num_compressed_tokens=0,
                py_prompt_len=base,
                py_draft_tokens=list(ids[1:]),
                get_last_tokens=lambda beam, last=ids[0]: last,
            )
            for r, (slot, base, ids) in enumerate(zip(slots, bases, tokens))
        ]
        for request, seed in zip(self.requests, seeds):
            self.provider.queue_history_seed(request.py_request_id, *seed)
        self.steady.admit(self.requests)
        self.attn.request_ids = [request.py_request_id for request in self.requests]

    def step(self, device_tensors, from_host=False):
        n = self.attn.num_tokens
        _, _, staged, _, glue = self.steady.stage(
            self.requests, device_tensors, self.buffers, self.attn, from_host=from_host
        )
        for request in self.requests:
            request.py_batch_idx = request.py_seq_slot
        inputs = dict(
            attn_metadata=self.attn,
            input_ids=self.buffers.input_ids_cuda[:n],
            position_ids=self.buffers.position_ids_cuda[:n].view(1, n),
        )
        output = self.runner.replay(
            self.key,
            inputs,
            position_id_offsets=self.buffers.previous_pos_id_offsets_cuda,
            static_inputs_staged=staged,
            pre_replay_staged=glue,
        )
        return glue, output.clone()


def test_steady_glue_matches_the_staging_launch_and_replay_hook(monkeypatch):
    engram, b, t = (3, 8, (1, 15)), 2, 6
    n = b * t
    gen = torch.Generator().manual_seed(11)
    slots, bases = [5, 2], [1000, 2500]
    candidate = _Side(monkeypatch, engram, True, b, t, slots, bases)
    reference = _Side(monkeypatch, engram, False, b, t, slots, bases)
    ids = torch.randint(-5, 300, (n,), generator=gen, dtype=torch.int32).cuda()
    positions = torch.tensor(
        [base + j for base in bases for j in range(t)], dtype=torch.int32
    ).cuda()
    seeds = [(base - 2, [7 + base % 5, 300]) for base in bases]
    for side in (candidate, reference):
        side.full_pass(ids.clone(), positions.clone(), seeds)
    for step in range(9):
        device_tensors = types.SimpleNamespace(
            new_tokens=torch.randint(
                -5, 300, (t, SLOTS, 1), generator=gen, dtype=torch.int32
            ).cuda(),
            new_tokens_lens=torch.randint(
                1, t + 1, (SLOTS,), generator=gen, dtype=torch.int32
            ).cuda(),
            next_draft_tokens=torch.randint(
                0, 300, (SLOTS, t), generator=gen, dtype=torch.int32
            ).cuda(),
        )
        if step == 4:
            # A pending history seed in the batch: the step takes the replay's hook.
            for side in (candidate, reference):
                side.provider.queue_history_seed(100, 2400 + step, [17, 23])
        if step == 6:
            # New requests join on recycled history rows, seeded: the launch writes the seeds too.
            tokens = torch.randint(-5, 300, (b, t), generator=gen, dtype=torch.int32).tolist()
            for side in (candidate, reference):
                side.admit([3, 6], [3000, 700], [(2998, [11, 302]), (698, [4, 9])], tokens)
            first, second = (request.py_request_id for request in candidate.requests)
            first_seed = candidate.provider._pending_history_seeds[first]
            candidate.provider.queue_history_seed(second, MAX_SEQ - 1, [4, 9])
            with pytest.raises(ValueError, match="exceeds the configured sequence length"):
                candidate.step(device_tensors, from_host=True)
            assert candidate.provider._pending_history_seeds[first] == first_seed
            candidate.provider.queue_history_seed(second, 698, [4, 9])
        results = [
            side.step(device_tensors, from_host=step == 6) for side in (candidate, reference)
        ]
        torch.cuda.synchronize()
        assert results[0][0] == (step < 4 or step >= 6) and not results[1][0], step
        assert torch.equal(results[0][1], results[1][1]), step
        assert torch.equal(candidate.provider._history, reference.provider._history), step
        if step == 6:
            assert not candidate.provider._pending_history_seeds
        assert torch.equal(
            candidate.runner._pre_replay_position_ids, reference.runner._pre_replay_position_ids
        ), step
        for name, value in vars(candidate.buffers).items():
            if value is not None:
                assert torch.equal(value, getattr(reference.buffers, name)), (step, name)
        for side in (candidate, reference):
            for request in side.requests:
                request.max_beam_num_tokens += 3
    assert candidate.hook_calls == 2 and reference.hook_calls == 9


# One program per request: attention-DP batches with CUDA graph padding rows (one dummy request, repeated)
# and sequence slots past the batch size.
PAD_ID, NUM_SLOTS = (1 << 64) - 1, 96


def _mp_request(rid, slot, base, ids=None):
    request = types.SimpleNamespace(
        py_request_id=rid,
        py_seq_slot=slot,
        py_batch_idx=slot if ids is None else None,
        is_dummy=False,
        py_multimodal_data=None,
        py_needs_onehot_draft_probs=False,
        max_beam_num_tokens=base + 1,
        py_num_compressed_tokens=0,
        py_prompt_len=base,
    )
    if ids is not None:
        request.py_draft_tokens = list(ids[1:])
        request.get_last_tokens = lambda beam, last=ids[0]: last
    return request


class _MpSide:
    """One attention-DP engine's steady decode path at a fixed graph size of ``rows`` requests."""

    def __init__(self, provider, glue, rows, t, steady_attn):
        n = rows * t
        self.provider, self.rows, self.t, self.steady_attn = provider, rows, t, steady_attn
        self.runner = create_mock_cuda_graph_runner(n, max_num_tokens=n)
        self.key = KeyType(batch_size=rows, draft_len=t - 1)
        i32 = dict(dtype=torch.int32, device="cuda")
        self.buffers = types.SimpleNamespace(
            input_ids_cuda=torch.zeros((n,), **i32),
            draft_tokens_cuda=torch.zeros((n,), **i32),
            previous_batch_indices_cuda=torch.zeros((n,), **i32),
            previous_pos_indices_cuda=torch.zeros((n,), **i32),
            previous_pos_id_offsets_cuda=torch.zeros((n,), **i32),
            previous_kv_lens_offsets_cuda=torch.zeros((rows,), **i32),
            position_ids_cuda=torch.zeros((n,), **i32),
            mrope_position_ids_cuda=None,
            gather_ids_cuda=torch.zeros((n,), **i32),
        )
        self.padding = _mp_request(PAD_ID, None, 900)
        self.padding.is_dummy = True
        self.requests = []
        self.attn = types.SimpleNamespace(
            is_cuda_graph=True,
            num_ctx_tokens=0,
            num_tokens=n,
            request_ids=[],
            seq_lens=torch.full((rows,), t, dtype=torch.int32),
            seq_lens_kv=torch.full((rows,), t, dtype=torch.int32),
            kv_lens_cuda=torch.zeros((rows,), **i32),
            prompt_lens_cuda=torch.zeros((rows,), **i32),
            kv_cache_manager=types.SimpleNamespace(max_seq_len=MAX_SEQ),
        )

        def refresh(key, num_tokens, static_tensors, current_inputs):
            attn = current_inputs["attn_metadata"]
            self.provider.refresh_captured_hashes(
                static_tensors["input_ids"][:num_tokens].view(-1)[: attn.num_tokens],
                position_ids=static_tensors["position_ids"][..., :num_tokens][
                    ..., : attn.num_tokens
                ],
                request_ids=attn.request_ids,
                seq_lens_host=attn.seq_lens,
                max_seq_len=attn.kv_cache_manager.max_seq_len,
                padded_num_tokens=num_tokens,
            )

        self.refresh = refresh
        self.runner.register_pre_replay_hook(EngramPreReplayHook(self.provider, refresh))
        self.steady = SteadyMtpPrepare(
            max_batch_size=rows,
            max_num_tokens=n,
            max_tokens_per_step=t,
            use_mrope=False,
            has_static_inputs=True,
            graph_runner=self.runner if glue else None,
            steady_decode_prepare=True,
        )
        assert self.steady.mp_glue == glue

    def batch(self):
        return self.requests + [self.padding] * (self.rows - len(self.requests))

    def _sync_ids(self):
        self.attn.request_ids = [request.py_request_id for request in self.batch()]

    def full_pass(self, requests, ids, positions, seeds, use_graph):
        """In production order: prepare_inputs records the batch, then the forward's refresh reserves rows."""
        self.requests = requests
        self._sync_ids()
        for request, seed in zip(requests, seeds):
            self.provider.queue_history_seed(request.py_request_id, *seed)
        static = self.runner.shared_static_tensors
        self.steady.record_batch(
            requests=self.batch(),
            prompt_lengths=[1] * self.rows,
            sequence_lengths=[self.t] * self.rows,
            tokens_per_step=self.t,
            runtime_draft_len=self.t - 1,
            num_extra_kv_tokens=0,
            use_full_generation_page_table=False,
            attn_metadata=self.attn,
            spec_metadata=object(),
            static_tensors=static,
            num_padding=self.rows - len(requests),
        )
        # The slab layout of a metadata with a steady prepare: KV and prompt lengths.
        self.steady.record.attn_steady = self.steady_attn
        n = ids.numel()
        hashes = self.provider.compute_hashes(
            ids,
            position_ids=positions,
            request_ids=self.attn.request_ids,
            seq_lens_host=self.attn.seq_lens,
            max_seq_len=MAX_SEQ,
            padded_num_tokens=n,
        )
        self.layers = sorted(hashes)
        if use_graph:
            inputs = dict(
                attn_metadata=self.attn,
                input_ids=static["input_ids"][:n],
                position_ids=static["position_ids"][:, :n],
            )
            self.runner.capture(
                self.key,
                lambda inputs: torch.cat(
                    [inputs["input_ids"].long()] + [hashes[layer].view(-1) for layer in self.layers]
                ),
                inputs,
            )

    def turn(self, leaving, joining):
        """Requests at ``leaving`` finish; ``joining`` (id, slot, base, tokens, seed) take the front rows."""
        for index in sorted(leaving, reverse=True):
            self.provider.release_request_state(self.requests.pop(index).py_request_id)
        joined = [_mp_request(rid, slot, base, ids) for rid, slot, base, ids, _ in joining]
        for request, (*_, seed) in zip(joined, joining):
            if seed is not None:
                self.provider.queue_history_seed(request.py_request_id, *seed)
        self.requests = joined + self.requests
        self._sync_ids()
        self.steady.turnover(self.batch(), len(joined))
        return len(joined)

    def admit_all(self, joining):
        for request in self.requests:
            self.provider.release_request_state(request.py_request_id)
        self.requests = [_mp_request(rid, slot, base, ids) for rid, slot, base, ids, _ in joining]
        for request, (*_, seed) in zip(self.requests, joining):
            if seed is not None:
                self.provider.queue_history_seed(request.py_request_id, *seed)
        self._sync_ids()
        self.steady.admit(self.batch())

    def step(self, device_tensors, joined, from_host, use_graph):
        n = self.attn.num_tokens
        _, _, staged, _, glue = self.steady.stage(
            self.batch(),
            device_tensors,
            self.buffers,
            self.attn,
            from_host=from_host,
            joined=joined,
        )
        for request in self.requests:
            request.py_batch_idx = request.py_seq_slot
        if use_graph:
            inputs = dict(
                attn_metadata=self.attn,
                input_ids=self.buffers.input_ids_cuda[:n],
                position_ids=self.buffers.position_ids_cuda[:n].view(1, n),
            )
            output = self.runner.replay(
                self.key,
                inputs,
                position_id_offsets=self.buffers.previous_pos_id_offsets_cuda,
                static_inputs_staged=staged,
                pre_replay_staged=glue,
            )
            return glue, output.clone()
        # Eager (sanitizer runs): the hook as the replay calls it, then the same output.
        static = self.runner.shared_static_tensors
        if not glue:
            positions = self.runner.pre_replay_hook_positions(n)
            torch.add(
                static["position_ids"].view(-1)[:n],
                self.buffers.previous_pos_id_offsets_cuda[:n],
                out=positions,
            )
            self.refresh(
                self.key,
                n,
                dict(static, position_ids=positions.view(1, n)),
                dict(attn_metadata=self.attn),
            )
        hashes = self.provider._cached_hashes
        return glue, torch.cat(
            [static["input_ids"][:n].long()] + [hashes[layer].view(-1) for layer in self.layers]
        )


def run_mp_gate(
    make_provider, engram, steady_attn=True, use_graph=True, b=37, p=3, t=4, upload=False
):
    """Steps of every kind through the multi-program glue (candidate) and the replay hook (reference), bit
    for bit; returns the number of steps the glue did."""
    rng = random.Random(7)
    gen = torch.Generator().manual_seed(7)
    rows = b + p
    sides = [_MpSide(make_provider(*engram), glue, rows, t, steady_attn) for glue in (True, False)]
    assert all(
        (side.steady.upload_slabs is not None) == (upload and side.steady.packed_args)
        for side in sides
    )
    free_slots = list(range(NUM_SLOTS))
    rng.shuffle(free_slots)
    lookback = engram[0] - 1
    next_id = 100

    def new_request(with_ids, kind):
        nonlocal next_id
        rid, slot, base = next_id, free_slots.pop(), rng.randrange(8, 3000)
        next_id += 1
        ids = [rng.randrange(-5, 300) for _ in range(t)] if with_ids else None
        # Seeds of the whole lookback, one cell short, none, and the whole lookback with a masked cell.
        length = (lookback, lookback - 1, 0, lookback)[kind % 4]
        cells = [rng.randrange(0, 300) for _ in range(length)]
        mask = [k != 1 for k in range(length)] if kind % 4 == 3 else None
        return rid, slot, base, ids, (base - length, cells, mask) if length else None

    first = [new_request(False, 0) for _ in range(b)]
    ids = torch.randint(-5, 300, (rows * t,), generator=gen, dtype=torch.int32).cuda()
    positions = torch.tensor(
        [base + j for _, _, base, _, _ in first for j in range(t)]
        + [899 + j for _ in range(p) for j in range(t)],
        dtype=torch.int32,
    ).cuda()
    for side in sides:
        side.full_pass(
            [_mp_request(rid, slot, base) for rid, slot, base, _, _ in first],
            ids.clone(),
            positions.clone(),
            [seed for *_, seed in first],
            use_graph,
        )
    plan = [
        ("steady", 0, 0),  # the first step reads the rows the full pass reserved
        ("by_row", 0, 0),
        ("turn", 1, 1),
        ("turn", 3, 4),  # padding 3 -> 2
        ("turn", 0, 2),  # padding 2 -> 0
        ("by_row", 0, 0),
        (
            "reseed",
            1,
            1,
        ),  # the hook: a reseeded request loses its row to the request joining in front
        ("steady", 0, 0),  # rows read again, without padding
        ("turn", 2, 0),  # padding 0 -> 2 on the padding request's row
        ("regrow", 0, 2),  # padding 2 -> 0 into a full history
        ("steady", 0, 0),
        ("admit", 0, 0),
        ("by_row", 0, 0),
        ("turn", 1, 1),
        ("steady", 0, 0),
    ]
    used = 0
    for step, (kind, leave, join) in enumerate(plan):
        tokens = torch.randint(-5, 300, (t, NUM_SLOTS, 1), generator=gen, dtype=torch.int32).cuda()
        lens = torch.randint(1, t + 1, (NUM_SLOTS,), generator=gen, dtype=torch.int32).cuda()
        drafts = torch.randint(0, 300, (NUM_SLOTS, t), generator=gen, dtype=torch.int32).cuda()
        device_tensors = types.SimpleNamespace(
            new_tokens=tokens, new_tokens_lens=lens, next_draft_tokens=drafts
        )
        if kind == "by_row":
            # Forward outputs unlike the stores: a refresh must read these.
            count = len(sides[0].requests)
            device_tensors.rows = StepOutputRows(
                next_new_tokens=torch.randint(
                    -5, 300, (count, t), generator=gen, dtype=torch.int32
                ).cuda(),
                new_tokens_lens=torch.randint(
                    1, t + 1, (count,), generator=gen, dtype=torch.int32
                ).cuda(),
                next_draft_tokens=torch.randint(
                    0, 300, (count, t), generator=gen, dtype=torch.int32
                ).cuda(),
                slots=tuple(request.py_seq_slot for request in sides[0].requests),
            )
        joined, from_host, victim = None, False, None
        if kind in ("turn", "reseed", "regrow"):
            leaving = rng.sample(range(len(sides[0].requests)), leave)
            departed = [sides[0].requests[index].py_seq_slot for index in leaving]
            joining = [new_request(True, k) for k in range(join)]
            if kind == "reseed":
                stays = [index for index in range(len(sides[0].requests)) if index not in leaving]
                victim = sides[0].requests[stays[0]].py_request_id
                victim_row = sides[1].provider._history_row_of[victim]
            if kind == "regrow":
                # Other requests of the worker hold the rest of the history.
                provider = sides[0].provider
                spare = provider._history.shape[0] - len(provider._history_row_of)
                for side in sides:
                    side.provider._reserve_history_rows(
                        list(range(50000, 50000 + spare)), MAX_SEQ, torch.device("cuda")
                    )
            for side in sides:
                joined = side.turn(leaving, joining)
                if victim is not None:
                    # After the leavers' release: the hook pops the victim's row first.
                    side.provider.queue_history_seed(victim, 2000, [17, 23])
            free_slots.extend(departed)
        elif kind == "admit":
            joining = [new_request(True, k) for k in range(len(sides[0].requests))]
            departed = [request.py_seq_slot for request in sides[0].requests]
            for side in sides:
                side.admit_all(joining)
            free_slots.extend(departed)
            from_host = True
        history_rows = sides[0].provider._history.shape[0]
        results = [side.step(device_tensors, joined, from_host, use_graph) for side in sides]
        torch.cuda.synchronize()
        assert results[0][0] == (kind != "reseed") and not results[1][0], (step, kind)
        if kind == "reseed":
            reference = sides[1].provider
            assert reference._history_row_of[joining[0][0]] == victim_row, step
            assert reference._history_row_of[victim] != victim_row, step
        if kind == "regrow":
            assert sides[0].provider._history.shape[0] > history_rows, step
        assert torch.equal(results[0][1], results[1][1]), (step, kind)
        candidate, reference = (side.provider for side in sides)
        assert torch.equal(candidate._history, reference._history), (step, kind)
        assert candidate._history_row_of == reference._history_row_of, (step, kind)
        assert candidate._history_free_rows == reference._history_free_rows, (step, kind)
        assert torch.equal(
            sides[0].runner._pre_replay_position_ids, sides[1].runner._pre_replay_position_ids
        ), (step, kind)
        for name, value in [
            *vars(sides[0].buffers).items(),
            ("kv_lens", sides[0].attn.kv_lens_cuda),
        ]:
            other = (
                sides[1].attn.kv_lens_cuda if name == "kv_lens" else getattr(sides[1].buffers, name)
            )
            if value is not None:
                assert torch.equal(value, other), (step, kind, name)
        used += results[0][0]
        for side in sides:
            for request in side.requests:
                request.max_beam_num_tokens += t - 1
    assert used == len(plan) - 1
    # With packed arguments, every staging launch read them from the slab (or, with the upload, its device copy).
    assert all(side.steady.staging_launches[1] == 0 for side in sides if side.steady.packed_args)
    assert not upload or all(
        side.steady.staging_launches[0] for side in sides if side.steady.packed_args
    )
    return used


@pytest.mark.parametrize("upload", [False, True], ids=["zero_copy", "slab_upload"])
@pytest.mark.parametrize("steady_attn", [True, False], ids=["kv_prompt_slab", "plain_slab"])
@pytest.mark.parametrize("engram", [(4, 8, (1, 14)), (3, 8, (1, 15))], ids=["ngram4", "ngram3"])
def test_steady_glue_one_program_per_request_matches_the_replay_hook(
    monkeypatch, engram, steady_attn, upload
):
    """Attention-DP steps (steady, forward-output rows, turnovers that change the padding count, admits,
    a hook step and a history regrow): one program per request writes what the replay's hook writes, also when
    the launch reads a device copy of its slab (TRTLLM_STEADY_SLAB_UPLOAD)."""
    monkeypatch.setenv("TRTLLM_STEADY_SLAB_UPLOAD", "1" if upload else "0")
    run_mp_gate(lambda *config: _provider(monkeypatch, *config), engram, steady_attn, upload=upload)
