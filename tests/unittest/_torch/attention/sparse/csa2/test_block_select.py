# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Large CSA2 decode batches select from the scorer's block maxima with the masked TopK's results."""

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.sparse.csa2 import block_select as csa2_block_select
from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as csa2_indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2 import metadata as csa2_metadata
from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout, CSA2Params

from ._utils import _paged_decode_batch, _replay_paged_decode


def _tie_only(old, new, scores):
    """Rows of two increasing selections differ only by entries scoring the new k-th score."""
    for row in (old != new).any(1).nonzero().flatten().tolist():
        a = set(old[row][old[row] >= 0].tolist())
        b = set(new[row][new[row] >= 0].tolist())
        kth = scores[row, sorted(b)].min()
        assert bool((scores[row, sorted(a ^ b)] == kth).all()), f"row {row} differs beyond ties"


def _block_scores(logits, valid, visible):
    """Masked 8-position block maxima with the newest visible block pinned, as published."""
    width = logits.shape[1]
    columns = torch.arange(width, device=logits.device)
    ok = (columns[None, :] < visible[:, None]) & valid[:, columns // 64]
    masked = F.pad(logits.masked_fill(~ok, -torch.inf), (0, -width % 8), value=-torch.inf)
    blocks = masked.view(logits.shape[0], -1, 8).amax(-1)
    newest = ((visible - 1) // 8).clamp_min(0)
    return blocks.scatter(1, newest[:, None].long(), torch.inf)


def _narrow_launches(monkeypatch, narrow):
    """As for batches past the SMs' row capacity: 256-thread publication rows, register-capped rows."""
    if narrow:
        monkeypatch.setattr(csa2_block_select, "_PUBLISH_ROWS_PER_SM", 0)
        monkeypatch.setattr(csa2_block_select, "_ROWS_PER_SM", 0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="The block selection runs on the SM100 family",
)
@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize("next_n", [6])
@torch.inference_mode()
def test_block_select_matches_topk_decode(monkeypatch, next_n, narrow):
    torch.manual_seed(4401 + next_n)
    _narrow_launches(monkeypatch, narrow)
    batch = _paged_decode_batch(next_n, (4100, 1000))
    metadata, state, visible = batch.metadata, batch.state, batch.visible
    rows, width = batch.rows, batch.width
    # Both paths score FP32 logits (the plain one has no BF16 variant).
    options = CSA2Params(
        layout=batch.layout, enable_heuristic_topk=True, bf16_block_select_logits=False
    )
    source, consumer = (CSA2Indexer(batch.layout, i, 32, 128, options) for i in (0, 1))
    # A FULL layer without a publication, block-selecting at this batch size too.
    plain_layout = CSA2Layout((1,), (0,), (0,), None, index_topk=512)
    plain = CSA2Indexer(
        plain_layout,
        0,
        32,
        128,
        CSA2Params(layout=plain_layout, enable_heuristic_topk=True, bf16_block_select_logits=False),
    )
    monkeypatch.setattr(csa2_metadata, "BLOCK_SELECT_FULL_MIN_ROWS", 1)
    monkeypatch.setattr(csa2_metadata, "BLOCK_SELECT_FULL_MIN_ROWS_SM107", 1)
    scored = {}
    paged = source._paged_mqa_logits

    def keep_logits(*args, **kwargs):
        scored["split_heads"] = metadata.csa2_indexer_split_heads
        logits = paged(*args, **kwargs)
        scored["logits"] = logits.clone()
        return logits

    monkeypatch.setattr(source, "_paged_mqa_logits", keep_logits)
    launched = []
    kernel = csa2_indexer.block_select_
    monkeypatch.setattr(
        csa2_indexer, "block_select_", lambda *a, **kw: launched.append(1) or kernel(*a, **kw)
    )

    def forward():
        metadata._csa2_forward_serial = getattr(metadata, "_csa2_forward_serial", 0) + 1
        selected = source(state, 0, rows)
        return selected, consumer(state, 0, rows), plain(state, 0, rows)

    def outputs_of_metadata():
        return (
            metadata.csa2_candidates[0],
            metadata.csa2_candidate_blocks[0],
            metadata.csa2_candidate_counts[0],
        )

    def outputs(result):
        return [t.clone() for t in (*result, *outputs_of_metadata(), scored["logits"])]

    min_rows = csa2_metadata.BLOCK_SELECT_SOURCE_MIN_ROWS

    def run(block_select):
        # A row bound above the batch keeps the plain scorer and the masked TopK.
        monkeypatch.setattr(
            csa2_metadata, "BLOCK_SELECT_SOURCE_MIN_ROWS", min_rows if block_select else 1 << 30
        )
        for _ in range(2):
            result = forward()
        assert scored["split_heads"] == (32 if next_n == 6 or block_select else 0)
        torch.cuda.synchronize()
        return outputs(result)

    def check(old, new):
        selected, chosen, full, published, blocks, counts, logits = new
        valid = metadata.csa2_indexer_valid_pages[:, : -(-width // 64)]
        # Both paths score every visible, backed position with DeepGEMM's bits.
        columns = torch.arange(width, device="cuda")
        seen = (columns[None, :] < visible[:, None]) & valid[:, columns // 64]
        assert torch.equal(
            logits[:, :width][seen].view(torch.int32), old[6][:, :width][seen].view(torch.int32)
        )
        _tie_only(old[0], selected, logits)
        _tie_only(old[2], full, logits)
        # Publications agree up to ties of the last selected block's score; consumers of rows
        # with equal publications select the same positions.
        same = (old[3] == published).all(1)
        if not bool(same.all()):
            scores = _block_scores(logits, valid, visible)
            _tie_only(old[3][~same][:, ::8] // 8, published[~same][:, ::8] // 8, scores[~same])
        assert torch.equal(old[1][same], chosen[same])
        assert torch.equal(old[4][same], blocks[same]) and torch.equal(old[5][same], counts[same])

    old = run(False)
    assert not launched
    new = run(True)
    assert len(launched) == 4
    check(old, new)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Eager forwards publish into new tensors: keep the graph's own.
        captured = (*forward(), *outputs_of_metadata(), scored["logits"])

    def check_replay():
        replayed = [t.clone() for t in captured]
        check(run(False), replayed)

    _replay_paged_decode(batch, graph, check_replay)


def _stable_topk(scores, k):
    """Increasing columns of each row's ``k`` largest finite scores, lowest column first on ties;
    ``-1`` pads rows with fewer."""
    order = torch.sort(-scores, dim=1, stable=True).indices[:, :k]
    finite = scores.gather(1, order) > -torch.inf
    return torch.sort(torch.where(finite, order, -1), dim=1).values


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="The block selection runs on the SM100 family",
)
@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize("next_n", [6])
@torch.inference_mode()
def test_block_select_bf16_logits(monkeypatch, next_n, narrow):
    """BF16 block-select logits stay within BF16 reduction error of the FP32 scorer's, and the source and a plain
    FULL layer still select (and publish) the masked Top-K of the logits they read, eagerly and in graph replays."""
    torch.manual_seed(4421)
    _narrow_launches(monkeypatch, narrow)
    batch = _paged_decode_batch(next_n, (4100, 1000))
    metadata, state, visible = batch.metadata, batch.state, batch.visible
    rows, width = batch.rows, batch.width
    monkeypatch.setattr(csa2_metadata, "BLOCK_SELECT_FULL_MIN_ROWS", 1)
    monkeypatch.setattr(csa2_metadata, "BLOCK_SELECT_FULL_MIN_ROWS_SM107", 1)
    plain_layout = CSA2Layout((1,), (0,), (0,), None, index_topk=512)

    def build(bf16):
        scored = {}
        made = []
        for layout in (batch.layout, plain_layout):
            options = CSA2Params(
                layout=layout, enable_heuristic_topk=True, bf16_block_select_logits=bf16
            )
            indexer = CSA2Indexer(layout, 0, 32, 128, options)
            paged = indexer._paged_mqa_logits

            def keep(*args, _paged=paged, _key=len(made), **kwargs):
                logits = _paged(*args, **kwargs)
                scored[_key] = logits.clone()
                return logits

            monkeypatch.setattr(indexer, "_paged_mqa_logits", keep)
            made.append(indexer)
        source, plain = made
        # The consumer reads the publication (and joins the source's side-stream work).
        consumer = CSA2Indexer(
            batch.layout,
            1,
            32,
            128,
            CSA2Params(
                layout=batch.layout, enable_heuristic_topk=True, bf16_block_select_logits=bf16
            ),
        )

        def forward():
            metadata._csa2_forward_serial = getattr(metadata, "_csa2_forward_serial", 0) + 1
            selected = source(state, 0, rows).clone()
            consumer(state, 0, rows)
            published = metadata.csa2_candidates[0].clone()
            return selected, published, plain(state, 0, rows).clone(), scored[0], scored[1]

        return forward

    def check(outputs):
        selected, published, full, source_logits, plain_logits = outputs
        assert source_logits.dtype == plain_logits.dtype == torch.bfloat16
        valid = metadata.csa2_indexer_valid_pages[:, : -(-width // 64)]
        columns = torch.arange(width, device="cuda")
        seen = (columns[None, :] < visible[:, None]) & valid[:, columns // 64]
        for logits, chosen in ((source_logits, selected), (plain_logits, full)):
            scores = logits[:, :width].float().masked_fill(~seen, -torch.inf)
            _tie_only(_stable_topk(scores, 512), chosen, scores)
        blocks = _block_scores(source_logits[:, :width].float(), valid, visible)
        _tie_only(_stable_topk(blocks, 2048), published[:, ::8] // 8, blocks)
        return seen

    forward32, forward16 = build(False), build(True)
    reference = forward32()
    outputs = forward16()
    torch.cuda.synchronize()
    seen = check(outputs)
    torch.testing.assert_close(
        outputs[3][:, :width].float()[seen], reference[3][:, :width][seen], rtol=2**-5, atol=1e-6
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward16()
    _replay_paged_decode(batch, graph, lambda: check(captured))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="The block selection runs on the SM100 family",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_block_select_radix_passes_and_exits(dtype):
    """Rows whose keys share high digits, tie at the k-th place, fill a digit's bin exactly or number fewer than k
    select and publish their masked Top-K through every radix pass and early exit."""
    torch.manual_seed(4481)
    rows, width, top_k, publish_k = 8, 12000, 512, 1024
    blocks = width // 8
    columns = torch.arange(width, device="cuda")
    logits = torch.randn(rows, width, device="cuda")
    # Distinct keys sharing their high digits: all four passes.
    logits[1] = 1 + torch.randperm(1 << 20, device="cuda")[:width] * 2**-23
    # Seven values: k-th place ties.
    logits[2] = torch.randint(-3, 4, (width,), device="cuda") * 0.25
    # One binade above the rest: k positions, then (beside the pinned newest) as many blocks as published.
    for row, count in ((3, top_k), (4, 1023)):
        logits[row] = torch.rand(width, device="cuda") + 1
        logits[row, torch.randperm(blocks - 1, device="cuda")[:count] * 8] += 63
    signs = torch.randint(0, 2, (width,), device="cuda") * 2 - 1
    logits[7] = torch.where(columns % 97 == 0, torch.rand(width, device="cuda") + 0.5, signs * 0.0)
    visible = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    visible[5] = 300
    visible[6] = width - 7
    valid = torch.ones(rows, -(-width // 64), dtype=torch.bool, device="cuda")
    valid[6, ::3] = False
    logits = logits.to(dtype)
    seen = (columns[None, :] < visible[:, None]) & valid[:, columns // 64]
    scores = logits.float().masked_fill(~seen, -torch.inf)
    block_max32 = F.pad(scores, (0, -width % 128), value=-torch.inf).view(rows, -1, 32).amax(-1)
    # An entry the kernel leaves unwritten reads as a column past the row.
    output = torch.full((rows, top_k), width, dtype=torch.int32, device="cuda")
    slots = -(-8 * min(publish_k, blocks) // 32) * 32
    publication = (
        torch.full((rows, slots), -1, dtype=torch.int32, device="cuda"),
        torch.full((rows, slots // 8), -1, dtype=torch.int32, device="cuda"),
        torch.zeros(rows, dtype=torch.int32, device="cuda"),
    )
    csa2_block_select.block_select_(
        logits, block_max32, valid, visible, output, publication, publish_k
    )

    def check(chosen, scores, k):
        assert torch.equal((chosen >= 0).sum(1), (scores > -torch.inf).sum(1).clamp_max(k))
        _tie_only(_stable_topk(scores, k), chosen, scores)

    check(output, scores, top_k)
    published = publication[0][:, : 8 * publish_k : 8] // 8
    check(published, _block_scores(logits.float(), valid, visible), publish_k)
