# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused DSpark acceptance / next-token / draft-block-input launches against the eager paths
they replace."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.kernels.blackwell.dspark.generation_prepare import (
    dspark_capture_mean,
    dspark_draft_block_inputs,
    dspark_next_new_tokens,
)
from tensorrt_llm._torch.models.modeling_dspark import (
    DSv4DSparkDraftModel,
    _prepare_dspark_attention_rope,
    build_draft_input_ids,
    precompute_dspark_freqs_cis,
)
from tensorrt_llm._torch.modules.embedding import Embedding
from tensorrt_llm._torch.speculative.dspark import DSv4DSparkWorker
from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _StubWorker(SpecWorkerBase):
    """Acceptance on given target tokens (the sampler is stubbed out)."""

    _fused_accept = DSv4DSparkWorker._fused_accept

    def __init__(self, target_tokens, force):
        super().__init__()
        self._target_tokens = target_tokens
        self.force_num_accepted_tokens = force

    @property
    def max_draft_len(self) -> int:
        return 8

    def _forward_impl(self, *args, **kwargs):
        raise NotImplementedError

    def _sample_tokens_for_batch(self, logits, spec_metadata, num_contexts, batch_size):
        return self._target_tokens


@pytest.mark.parametrize("num_gens,K", [(4, 5), (132, 3)])
@pytest.mark.parametrize("force", [0.0, 2.51])
def test_fused_accept_matches_eager_path(force, num_gens, K):
    """Strict acceptance (with the forced counts) on greedy logits, whose argmax the fused path
    takes itself: ties to the lowest column, -0.0 == 0.0, the first NaN wins, padded rows."""
    vocab, old = 129280, 300
    torch.manual_seed(int(force * 10))
    rows = num_gens * (K + 1)
    logits = torch.empty((rows, vocab + 64), dtype=torch.bfloat16, device="cuda")[:, :vocab]
    logits.copy_(torch.randint(-3, 4, (rows, vocab)))
    logits[1] = -1.0
    logits[1, 3], logits[1, 7] = -0.0, 0.0
    logits[2, [9, 300]] = float("nan")
    target = torch.argmax(logits, dim=-1)
    draft = target.view(num_gens, K + 1)[:, :K].clone().to(torch.int32)
    # Partial matches: request g keeps g % (K + 1) leading draft tokens.
    for g in range(num_gens):
        draft[g, g % (K + 1) :] += 1
    spec = SimpleNamespace(
        runtime_draft_len=K,
        draft_tokens=draft.reshape(-1),
        is_ragged_verify=False,
        is_cuda_graph=False,
        use_rejection_sampling=False,
        is_all_greedy_sample=True,
    )
    attn = SimpleNamespace(num_seqs=num_gens, num_contexts=0, num_ctx_tokens=0)
    # ``prepared`` accepts in the launch that also advances the generation state.
    eager, fused, prepared = (_StubWorker(target, force) for _ in range(3))
    _slot_state(prepared, num_gens, num_gens, old)
    position_ids = (torch.arange(K + 1, device="cuda") + old + 1).repeat(num_gens)
    # Later steps see the RNG counter the earlier ones advanced.
    for _ in range(3):
        want = eager.sample_and_accept_draft_tokens(logits, attn, spec)
        got = fused._fused_accept(logits, attn, spec)
        accepted, num_accepted, bonus = prepared._fused_accept(
            logits, attn, spec, prepare=(position_ids, rows)
        )[:3]
        for g, w in zip(got, want):
            assert g.dtype == w.dtype and torch.equal(g, w)
        for g, w in zip((accepted, num_accepted), want):
            assert g.dtype == w.dtype and torch.equal(g, w)
        assert torch.equal(bonus, want[0].gather(1, want[1].long()[:, None] - 1)[:, 0].long())


class _StubV41Worker(DSv41DSparkWorker):
    """The V4.1 worker's acceptance on given target tokens, without pages or a draft model."""

    def __init__(self, target_tokens):
        SpecWorkerBase.__init__(self)
        self._target_tokens = target_tokens
        self.force_num_accepted_tokens = 0.0
        self._prep_fork = None

    @property
    def max_draft_len(self) -> int:
        return 8

    def _sample_tokens_for_batch(self, logits, spec_metadata, num_contexts, batch_size):
        return self._target_tokens


def _slot_state(worker, num_gens, num_slots, old):
    worker._batch_to_slot = torch.arange(num_gens, device="cuda")
    worker._ctx_len = torch.full((num_slots + 1,), old, dtype=torch.int64, device="cuda")
    worker._valid_len = torch.full((num_slots + 1,), 40, dtype=torch.int64, device="cuda")
    worker._position_initialized = torch.ones(num_slots + 1, dtype=torch.uint8, device="cuda")
    worker._scratch_slot, worker._win, worker._position_cap = num_slots, 128, None


def test_v41_worker_accepts_forced_rows():
    """Forced rows (promoted remote-tail chunks) accept every draft through the V4.1 worker's
    acceptance, with and without the generation-state advance, as the base worker's do."""
    K, num_gens, vocab, old = 5, 4, 129280, 300
    torch.manual_seed(7)
    rows = num_gens * (K + 1)
    logits = torch.empty((rows, vocab + 64), dtype=torch.bfloat16, device="cuda")[:, :vocab]
    logits.copy_(torch.randint(-3, 4, (rows, vocab)))
    target = torch.argmax(logits, dim=-1)
    draft = target.view(num_gens, K + 1)[:, :K].clone().to(torch.int32)
    for g in range(num_gens):
        draft[g, g % (K + 1) :] += 1
    forced = torch.tensor([False, True, False, True], device="cuda")
    spec = SimpleNamespace(
        runtime_draft_len=K,
        draft_tokens=draft.reshape(-1),
        is_ragged_verify=False,
        is_cuda_graph=False,
        use_rejection_sampling=False,
        is_all_greedy_sample=True,
    )
    attn = SimpleNamespace(num_seqs=num_gens, num_contexts=0, num_ctx_tokens=0)
    v41, base = _StubV41Worker(target), _StubWorker(target, 0.0)

    want = base.sample_and_accept_draft_tokens(logits, attn, spec)
    want[1].masked_fill_(forced, K + 1)
    got = v41._fused_accept(logits, attn, spec, forced=forced)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and torch.equal(g, w)

    position_ids = (torch.arange(K + 1, device="cuda") + old + 1).repeat(num_gens)
    for worker in (v41, base):
        _slot_state(worker, num_gens, 8, old)
    got = v41._fused_accept(logits, attn, spec, prepare=(position_ids, rows), forced=forced)
    want = base._fused_accept(logits, attn, spec, prepare=(position_ids, rows), forced=forced)
    assert torch.equal(got[1][forced], torch.full((2,), K + 1, dtype=got[1].dtype, device="cuda"))
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and torch.equal(g, w)
    for name in ("_ctx_len", "_valid_len", "_position_initialized"):
        assert torch.equal(getattr(v41, name), getattr(base, name)), name


def test_next_new_tokens_matches_eager_path():
    batch, k = 3, 5
    torch.manual_seed(batch * 100 + k)
    accepted = torch.randint(-(1 << 30), 1 << 30, (batch + 2, k + 1), dtype=torch.int32).cuda()
    draft = torch.randint(-(1 << 30), 1 << 30, (batch, k), dtype=torch.int32).cuda()
    accepted = accepted.t().contiguous().t()  # column-major rows
    draft = torch.cat([draft, draft], dim=1)[:, :k]  # row stride 2k
    # 0 accepted tokens index column -1, which wraps to the last column.
    num_accepted = torch.randint(0, k + 2, (batch,), dtype=torch.int32).cuda()
    orders = (
        torch.arange(batch + 3, dtype=torch.int32),
        torch.randperm(batch + 2)[:batch].to(torch.int32),
    )
    for batch_indices in orders:
        batch_indices = batch_indices.cuda()
        want = SpecWorkerBase._prepare_next_new_tokens(
            None, accepted, draft, batch_indices, batch, num_accepted
        )
        got = dspark_next_new_tokens(accepted, draft, batch_indices, num_accepted)
        assert got.dtype == want.dtype and torch.equal(got, want)


def test_draft_block_inputs_match_eager_path():
    gens, noise, block, hc, vocab, hidden, positions = 5, 64, 5, 4, 64, 7168, 128
    torch.manual_seed(gens)
    embedding = Embedding(vocab, hidden, dtype=torch.bfloat16)
    embedding.weight.data = torch.randn(vocab, hidden, dtype=torch.bfloat16, device="cuda")
    freqs = precompute_dspark_freqs_cis(64, positions, device="cuda")
    # Ids outside the table (and the noise id == vocab) embed to zero rows.
    bonus = torch.randint(-2, vocab + 2, (gens,), device="cuda")
    start_pos = torch.randint(0, positions - block, (gens,), device="cuda")

    ids = build_draft_input_ids(bonus, block_size=block, noise_token_id=noise)
    x = torch.stack([embedding(ids)] * hc, dim=-2)
    want = (
        x,
        ids,
        *_prepare_dspark_attention_rope(start_pos, block, freqs),
        DSv4DSparkDraftModel._initial_pre_mix(SimpleNamespace(uses_lagged_pre=True), x),
    )
    x, ids, (main_freqs, block_freqs), pre_mix = dspark_draft_block_inputs(
        bonus,
        start_pos,
        embedding.weight,
        freqs,
        block_size=block,
        noise_token_id=noise,
        hc_mult=hc,
        pre_mix=True,
    )
    for g, w in zip((x, ids, main_freqs, block_freqs, pre_mix), want):
        assert g.dtype == w.dtype and g.shape == w.shape and torch.equal(g, w)


def test_capture_mean_matches_torch_mean():
    """The capture mean writes ``torch.mean`` over the mHC streams byte for byte into a strided
    capture slot: mixed magnitudes, cancellations and signed zeros."""
    rows, hc, hidden, layers = 3, 4, 5120, 3
    torch.manual_seed(rows)
    x = torch.randn(rows, hc, hidden, device="cuda")
    scale = torch.tensor([1e4, 1e-3, 1.0, 3e-38], device="cuda")
    x = (x * scale[torch.randint(0, 4, x.shape, device="cuda")]).bfloat16()
    x[:, 1] = -x[:, 0]
    x[0] = -0.0
    x[1, :, :64] = torch.tensor([-0.0, 0.0, -0.0, 0.0], device="cuda").bfloat16().view(-1, 1)
    capture = torch.full((rows, layers * hidden), float("nan"), device="cuda").bfloat16()
    want = capture.clone()
    torch.mean(x, dim=1, out=want[:, hidden : 2 * hidden])
    dspark_capture_mean(x.view(rows, hc * hidden), capture[:, hidden : 2 * hidden])
    assert torch.equal(capture.view(torch.int16), want.view(torch.int16))
