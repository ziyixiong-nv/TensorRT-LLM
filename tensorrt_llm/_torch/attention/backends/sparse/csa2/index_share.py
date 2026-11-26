# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sharing the prefill indexer rows of the Full index layers between two attention-DP ranks.

Both ranks of a two-rank attention-DP context server wait for each other at every MoE exchange,
so a pass costs about the larger of the two ranks' work. At the Full index layers without a
candidate publication (DeepSeek-V4.1 layers 2, 8 and 14), the rank with more attended query x key
pairs ("heavy") hands the tail of its context rows to the other rank ("light"), which scores them
after its own rows and returns the finalized selections:

- every rank appends a profile of its prepared pass to the attention-DP token-count gather, and
  both ranks derive the same plan from the gathered profiles (``plan_index_share``);
- the heavy rank pushes the delegated rows' queries, scales and weights and gathers their
  requests' prefix keys straight into the light rank's receive buffers (SM stores over NVLink),
  then raises the light rank's payload flag;
- the light rank scores the delegated rows from its local buffers only, pushes the selections
  into the heavy rank's receive buffer and raises the heavy rank's selection flag.

Flag values identify the pass and the layer, every wait checks the header written with its flag,
and a mismatch traps. The selections are those of the same kernels on the same bytes; exact k-th
ties may pick either key, as between any two groupings of the rows.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from .metadata import CSA2IndexerGroup
from .params import CSA2Layout, CSA2Mode

ENV = "TLLM_CSA2_INDEXER_SHARE"
# Last context requests per rank that the profile describes; only they can be delegated.
_TAIL = 64
# Profile: marker (tp rank + 1, 0 = no sharing this pass), pass count, compress ratio, max
# positions, chunk rows, logits budget, context rows, context requests, decode rows, attended
# pairs, widest request, then (first row, rows, cached prefix) per tail request, last first.
_HEAD = 11
PROFILE_LEN = _HEAD + 3 * _TAIL
# Full-layer prefill indexer time per 1e9 compressed query x key pairs (logits + Top-K, SM107).
_MS_PER_GPAIR = 2.0
_NVLINK_BYTES_PER_MS = 0.95e9  # 950 GB/s
_HANDSHAKE_MS = 0.016
_MAX_GROUPS = 128
_ALIGN = 256
_PAYLOAD, _SELECTIONS, _WARMUP = 0, 1, 2
_HEADER_WORDS = 6


def share_requested() -> bool:
    return os.environ.get(ENV, "0") == "1"


def create_index_share(model_config) -> None:
    """Allocate the sharing buffers when requested on a two-rank attention-DP server.

    Collective: every rank calls it after weight loading, before KV sizing counts the memory.
    """
    if not share_requested():
        return
    mapping = model_config.mapping
    sparse = model_config.sparse_attention_config
    layout = (
        None
        if sparse is None
        else sparse.to_sparse_params(pretrained_config=model_config.pretrained_config).layout
    )
    eligible = (
        mapping.enable_attention_dp
        and mapping.tp_size == 2
        and mapping.pp_size == 1
        and mapping.cp_size == 1
        and layout is not None
        and layout.index_head_dim == 128
        and bool(share_owners(layout))
        and get_sm_version() >= 100
    )
    if not eligible or not MnnvlMemory.supports_mnnvl():
        logger.warning(f"{ENV}=1 needs two attention-DP ranks of a CSA2 model on MNNVL; ignored")
        return
    IndexShareBuffers.create(mapping, layout, model_config.max_num_tokens or 8192)


def _min_gain_ms() -> float:
    # A smaller predicted gain does not pay for the handshake and the copies.
    return float(os.environ.get("TLLM_CSA2_INDEXER_SHARE_MIN_GAIN_MS", "0.15"))


def share_owners(layout: CSA2Layout) -> tuple[int, ...]:
    """Full index layers without a candidate publication, if they share one compress ratio."""
    owners = tuple(
        i
        for i in layout.kv_source_layer_ids
        if i != layout.candidate_source_layer_id and layout.layer(i).mode == CSA2Mode.FULL
    )
    if not owners or len({layout.compress_ratios[i] for i in owners}) != 1 or len(owners) > 4:
        return ()
    return owners


def _columns(width: int) -> int:
    # DeepGEMM pads each compressed logits row to 256 columns.
    return -(-width // 256) * 256


def _floor_sum(n: int, ratio: int) -> int:
    """sum(x // ratio for x in range(n))."""
    q = n // ratio
    return ratio * q * (q - 1) // 2 + q * (n - ratio * q)


def _visible_sum(prefix: int, start: int, stop: int, ratio: int, cap: int) -> int:
    """Compressed keys visible to rows [start, stop) of a request with ``prefix`` cached tokens."""
    if stop <= start:
        return 0
    first, end, limit = prefix + start + 1, prefix + stop + 1, cap * ratio
    capped = cap * max(0, end - max(first, limit))
    return _floor_sum(min(end, limit), ratio) - _floor_sum(min(first, limit), ratio) + capped


def _pack(spans, ratio: int, cap: int, chunk_size: int, budget: int) -> list[list[tuple]]:
    """Context pieces grouped as ``CSA2TrtllmMetadata._prepare_indexer_plans`` groups them.

    ``spans``: (first row, end row, request's first row, cached prefix, request index). A piece's
    width is the visible key count of its last row.
    """
    raw = []
    for first, end, begin, prefix, request in spans:
        widest = min(cap, (prefix + end - begin) // ratio)
        step = max(1, min(chunk_size, budget // max(1, _columns(widest))))
        for start in range(first, end, step):
            stop = min(start + step, end)
            width = min(cap, (prefix + stop - begin) // ratio)
            piece = (start, stop, width, request)
            if raw and width > 0 and raw[-1][-1][2] > 0:
                group = raw[-1]
                merged = max(width, *(block[2] for block in group))
                if (
                    stop - group[0][0] <= chunk_size
                    and (stop - group[0][0]) * _columns(merged) <= budget
                ):
                    group.append(piece)
                    continue
            raw.append([piece])
    return raw


def _describe(raw) -> tuple[list[tuple[int, ...]], list[tuple[int, int, int, int, int, int]]]:
    """Prefix-gather rows and per group (first, last, width, keys, first row index, pieces)."""
    rows, groups = [], []
    for pieces in raw:
        first, last = pieces[0][0], pieces[-1][1]
        if pieces[0][2] <= 0:
            groups.append((first, last, 0, 0, len(rows), 0))
            continue
        offset, keys, width = len(rows), 0, 0
        for start, stop, piece_width, request in pieces:
            rows.append((request, piece_width, keys, start, start - first))
            keys += piece_width
            width = max(width, piece_width)
        groups.append((first, last, width, keys, offset, len(pieces)))
    return rows, groups


@dataclass(frozen=True)
class ShareGroup:
    """One packed MQA call over delegated rows [first, last) (heavy-rank row numbers)."""

    first: int
    last: int
    width: int
    keys: int
    pieces: int
    # Its first prefix-gather row in ``IndexSharePlan.descriptors``.
    row: int
    # Its first key in the keys region and first int32 of its [5, rows] row bounds.
    key_base: int
    bound_base: int


@dataclass
class IndexSharePlan:
    """One pass's delegation, identical on both ranks (all inputs are gathered or constant)."""

    pass_id: int
    rank: int
    heavy: int
    cut: int
    rows: int
    keys: int
    groups: tuple[ShareGroup, ...]
    # Prefix-gather rows of the delegated pieces (request, width, key offset, row, row in group).
    descriptors: np.ndarray
    # The heavy rank's gathered profile, re-checked against its metadata before the push.
    profile: tuple[int, ...]
    owners: tuple[int, ...]
    _steps: dict = field(default_factory=dict)
    _tables: tuple | None = None

    @property
    def is_heavy(self) -> bool:
        return self.rank == self.heavy

    def step(self, layer_idx: int) -> IndexShareStep | None:
        if layer_idx not in self.owners or torch.cuda.is_current_stream_capturing():
            return None
        step = self._steps.get(layer_idx)
        if step is None:
            slot = self.owners.index(layer_idx)
            step = self._steps[layer_idx] = IndexShareStep(self, layer_idx, slot)
        return step

    def header(self, slot: int, direction: int) -> tuple[int, ...]:
        if direction == _PAYLOAD:
            return (self.pass_id, slot, self.rows, self.keys, self.cut, len(self.groups))
        return (self.pass_id, slot, self.rows, 0, 0, 0)

    def heavy_tables(self, metadata) -> list[torch.Tensor]:
        """Install the heavy rank's own groups over [0, cut) and return the push gather rows.

        Raises if the prepared batch is not the one profiled: the plan sizes would be wrong.
        """
        if self._tables is None:
            if metadata._csa2_pending_owner_tables is not None:
                # The owner part of an eager context prepare, so its groups are not rebuilt over these.
                metadata._prepare_pending_owner_tables()
            profile = tuple(index_profile(metadata, self.profile[1], check=False))
            if profile != self.profile:
                raise RuntimeError(
                    "CSA2 indexer sharing: the prepared batch differs from its profile"
                )
            ratio, cap, chunk_size, budget = profile[2:6]
            ranges = metadata.csa2_request_query_ranges
            starts = metadata.csa2_request_start_positions
            contexts = metadata.csa2_num_context_requests
            spans = [
                (begin, min(end, self.cut), begin, starts[request], request)
                for request, (begin, end) in enumerate(ranges[:contexts])
                if begin < self.cut
            ]
            kept_rows, kept = _describe(_pack(spans, ratio, cap, chunk_size, budget))
            table = np.asarray(kept_rows + self.descriptors.tolist(), dtype=np.int32).reshape(-1, 5)
            device = metadata._copy_csa2_tensor("csa2_index_share_descriptors", table)
            groups = []
            for first, last, width, keys, row, pieces in kept:
                descriptors = device[row : row + pieces] if keys else None
                # Never set ``sizes``: that would gather the rows over the attention TP group.
                groups.append(
                    CSA2IndexerGroup(True, first, last, first, last, None, width, keys, descriptors)
                )
            installed = dict(metadata.csa2_indexer_groups)
            for owner in self.owners:
                installed[owner] = groups
            base = len(kept_rows)
            push = [device[base + g.row : base + g.row + g.pieces] for g in self.groups]
            self._tables = (installed, push)
        metadata.csa2_indexer_groups = self._tables[0]
        return self._tables[1]


def index_profile(metadata, passes: int, *, check: bool = True) -> list[int]:
    """This rank's pass for the share plan; a zero marker opts the pass out."""
    profile = [0] * PROFILE_LEN
    profile[1] = passes
    buffers = IndexShareBuffers.get()
    manager = getattr(metadata, "kv_cache_manager", None)
    ranges = getattr(metadata, "csa2_request_query_ranges", None)
    if (
        buffers is None
        or manager is None
        or ranges is None
        or metadata.is_cuda_graph
        or getattr(metadata, "_csa2_pending_prepare", None) is not None
    ):
        return profile
    if check and _in_warmup():
        return profile
    ratio = manager.layout.compress_ratios[buffers.owners[0]]
    # As prepare's csa2_global_max_positions, which an eager context batch fills only at its first owner layer.
    cap = manager.max_seq_len // ratio
    starts = metadata.csa2_request_start_positions
    contexts = metadata.csa2_num_context_requests
    from ..dsa.indexer import _INDEXER_MQA_LOGITS_ELEM_BUDGET

    rows = ranges[contexts - 1][1] if contexts else 0
    pairs = sum(
        _visible_sum(starts[i], 0, end - begin, ratio, cap)
        for i, (begin, end) in enumerate(ranges[:contexts])
    )
    widest = max(
        (min(cap, (prefix + end - begin) // ratio) for prefix, (begin, end) in zip(starts, ranges)),
        default=0,
    )
    decode_rows = (ranges[-1][1] if ranges else 0) - rows
    profile[:_HEAD] = [
        buffers.rank + 1,
        passes,
        ratio,
        cap,
        metadata.indexer_max_chunk_size,
        _INDEXER_MQA_LOGITS_ELEM_BUDGET,
        rows,
        contexts,
        decode_rows,
        pairs,
        widest,
    ]
    for k in range(min(contexts, _TAIL)):
        request = contexts - 1 - k
        begin, end = ranges[request]
        profile[_HEAD + 3 * k : _HEAD + 3 * k + 3] = [begin, end - begin, starts[request]]
    return profile


def _in_warmup() -> bool:
    from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import moe_comm_in_warmup

    return moe_comm_in_warmup()


def plan_index_share(columns) -> IndexSharePlan | None:
    """The pass's delegation from the gathered profile columns (``columns[field][rank]``).

    Every input is a gathered value or a constant, so both ranks compute the same plan.
    """
    buffers = IndexShareBuffers.get()
    if buffers is None or len(columns) != PROFILE_LEN or any(len(c) != 2 for c in columns):
        return None
    profiles = [tuple(int(column[rank]) for column in columns) for rank in range(2)]
    pass_id = max(p[1] for p in profiles) + 1
    buffers.passes = pass_id
    if [p[0] for p in profiles] != [1, 2] or profiles[0][2:6] != profiles[1][2:6]:
        return None
    ratio, cap, chunk_size, budget = profiles[0][2:6]
    top_k = buffers.top_k
    heavy = 0 if profiles[0][9] >= profiles[1][9] else 1
    h, light = profiles[heavy], profiles[1 - heavy]
    # The light rank must run a prefill pass, and the heavy rank must have only context rows
    # and score them (rows narrower than the Top-K skip the indexer).
    if light[7] < 1 or h[7] < 1 or h[8] != 0 or h[10] <= top_k:
        return None
    gap = h[9] - light[9]
    target = gap // 2
    moved = rows = keys = 0
    spans = []
    for k in range(min(h[7], _TAIL)):
        begin, count, prefix = h[_HEAD + 3 * k : _HEAD + 3 * k + 3]
        whole = _visible_sum(prefix, 0, count, ratio, cap)
        if moved + whole <= target:
            start = 0
        else:
            low, high = 0, count  # smallest start whose suffix fits the target
            while low < high:
                mid = (low + high) // 2
                if moved + _visible_sum(prefix, mid, count, ratio, cap) <= target:
                    high = mid
                else:
                    low = mid + 1
            start = low
        if start == count:
            break
        span = (begin + start, begin + count, begin, prefix, h[7] - 1 - k)
        span_keys = sum(
            piece[2] for group in _pack([span], ratio, cap, chunk_size, budget) for piece in group
        )
        if rows + count - start > buffers.rows or keys + span_keys > buffers.keys:
            break
        spans.append(span)
        moved += _visible_sum(prefix, start, count, ratio, cap)
        rows += count - start
        keys += span_keys
        if start:
            break
    if not rows:
        return None
    # Selections back on the light rank's path, the payload push on the heavy rank's.
    copies = rows * (top_k * 4 + buffers.row_bytes) + keys * (buffers.key_row + 5)
    gain = min(moved, gap - moved) * _MS_PER_GPAIR / 1e9
    gain -= _HANDSHAKE_MS + copies / _NVLINK_BYTES_PER_MS
    if gain < _min_gain_ms():
        return None
    spans.reverse()
    descriptors, described = _describe(_pack(spans, ratio, cap, chunk_size, budget))
    if len(described) > _MAX_GROUPS:
        return None
    groups, key_base, bound_base = [], 0, 0
    for first, last, width, group_keys, row, pieces in described:
        groups.append(ShareGroup(first, last, width, group_keys, pieces, row, key_base, bound_base))
        # 16-byte aligned key scales and row bounds for every group.
        key_base += -(-group_keys // 4) * 4
        bound_base += -(-(5 * (last - first)) // 4) * 4
    cut = h[6] - rows
    if groups[0].first != cut or groups[-1].last != h[6]:
        return None
    return IndexSharePlan(
        pass_id=pass_id,
        rank=buffers.rank,
        heavy=heavy,
        cut=cut,
        rows=rows,
        keys=keys,
        groups=tuple(groups),
        descriptors=np.asarray(descriptors, dtype=np.int32).reshape(-1, 5),
        profile=h,
        owners=buffers.owners,
    )


class IndexShareStep:
    """One shared layer of a plan: the heavy rank's push and collect, the light rank's serve."""

    def __init__(self, plan: IndexSharePlan, layer_idx: int, slot: int) -> None:
        self.plan = plan
        self.layer_idx = layer_idx
        self.slot = slot
        # Unique per pass and layer: a wait can only match the flag of its own step.
        self.value = plan.pass_id * 4 + slot + 1
        self.heavy = plan.is_heavy
        self.buffers = IndexShareBuffers.get()

    def push(self, metadata, q_data: torch.Tensor, q_scale: torch.Tensor, weights: torch.Tensor):
        """Heavy rank, before scoring its own rows: send the delegated rows and their keys."""
        from .kernel import gather_prefix_keys_

        plan, buffers = self.plan, self.buffers
        peer = 1 - buffers.rank
        try:
            descriptors = plan.heavy_tables(metadata)
            q_rows, scale_rows, weight_rows = buffers.payload(peer, plan.rows, q_data, q_scale)
            targets = [
                (rows_in, buffers.keys_of(peer, group), buffers.bounds_of(peer, group))
                for group, rows_in in zip(plan.groups, descriptors)
                if group.keys
            ]
            rows = slice(plan.cut, plan.cut + plan.rows)
            _copy(q_data[rows], q_rows)
            _copy(q_scale[rows], scale_rows)
            _copy(weights[rows], weight_rows)
            owner = self.layer_idx
            visible = metadata.csa2_visible_lengths[self.layer_idx]
            pages = metadata.kv_cache_manager.get_index_pages(owner)
            for rows_in, keys, bounds in targets:
                gather_prefix_keys_(
                    pages,
                    metadata.csa2_global_page_tables[owner],
                    visible,
                    rows_in,
                    metadata.csa2_global_page_sizes[owner],
                    metadata.csa2_global_max_positions[owner],
                    *keys,
                    bounds,
                )
        except Exception:
            # The light rank traps on this header at once instead of at the timeout.
            buffers.signal(peer, _PAYLOAD, self.value, (-1,) * _HEADER_WORDS)
            raise
        buffers.signal(peer, _PAYLOAD, self.value, plan.header(self.slot, _PAYLOAD))

    def collect(self, logical: torch.Tensor) -> None:
        """Heavy rank, after its own rows: wait for the light rank's selections of the cut rows."""
        plan, buffers = self.plan, self.buffers
        own = buffers.rank
        buffers.wait(own, _SELECTIONS, self.value, plan.header(self.slot, _SELECTIONS))
        _copy(buffers.selections(own, plan.rows), logical[plan.cut : plan.cut + plan.rows])

    def serve(self, indexer, q_data: torch.Tensor, q_scale: torch.Tensor) -> None:
        """Light rank, after its own rows: score the delegated rows and send their selections."""
        plan, buffers = self.plan, self.buffers
        own = buffers.rank
        buffers.wait(own, _PAYLOAD, self.value, plan.header(self.slot, _PAYLOAD))
        try:
            self._score(indexer, q_data, q_scale)
        except Exception:
            # The heavy rank traps on this header at once instead of at the timeout.
            buffers.signal(1 - own, _SELECTIONS, self.value, (-1,) * _HEADER_WORDS)
            raise
        buffers.signal(1 - own, _SELECTIONS, self.value, plan.header(self.slot, _SELECTIONS))

    def _score(self, indexer, q_data: torch.Tensor, q_scale: torch.Tensor) -> None:
        """Score the delegated rows from this rank's payload area; push their selections."""
        from .indexer import _HAS_SPARSE_MQA_LOGITS
        from .kernel import finalize_selection_, mask_packed_logits_

        plan, buffers = self.plan, self.buffers
        own = buffers.rank
        q, scales, weights = buffers.payload(own, plan.rows, q_data, q_scale)
        heads = q.shape[1]
        # Also the first kernel after the wait: it is not a programmatic (PDL) launch.
        selections = torch.full((plan.rows, buffers.top_k), -1, dtype=torch.int32, device=q.device)
        scheduled = (
            _HAS_SPARSE_MQA_LOGITS
            and indexer.head_dim == 128
            and heads in (8, 16, 32, 64)
            and get_sm_version() in (100, 103, 107)
        )
        for group in plan.groups:
            first, last = group.first - plan.cut, group.last - plan.cut
            output = selections[first:last]
            if not group.keys:
                continue
            keys, key_scales, valid = buffers.keys_of(own, group)
            row_starts, row_ends, row_lengths, _, zeros = buffers.bounds_of(own, group).unbind(0)
            # Built per call: the foreign group has no descriptors to key a cached schedule on.
            schedule = None
            if scheduled and group.pieces > 1:
                from tensorrt_llm.deep_gemm import get_mqa_logits_metadata

                schedule = get_mqa_logits_metadata(row_starts, row_ends, group.keys, heads)
            logits = indexer._call_mqa_logits(
                q[first:last],
                keys,
                key_scales,
                weights[first:last],
                row_starts,
                row_ends,
                scales[first:last],
                clean_logits=False,
                max_seqlen_k=-(-group.width // 8) * 8,
                schedule_meta=schedule,
            )
            mask_packed_logits_(logits, valid, row_starts, row_lengths)
            indexer.select_prepared_scores(logits, output, zeros, row_lengths)
            finalize_selection_(
                output, logits.shape[1], valid=valid, row_starts=row_starts, row_lengths=row_lengths
            )
        _copy(selections, buffers.selections(1 - own, plan.rows))


@triton.jit
def _globaltimer():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )


@triton.jit
def _trap():
    tl.inline_asm_elementwise("trap;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit(do_not_specialize=["num_words"])
def _copy_words_kernel(source_ptr, target_ptr, num_words, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_words
    tl.store(target_ptr + offsets, tl.load(source_ptr + offsets, mask=mask), mask=mask)


def _copy(source: torch.Tensor, target: torch.Tensor) -> None:
    """SM copy of a contiguous tensor's bytes (local or peer memory), never a copy engine."""
    source = source.contiguous()
    words = source.numel() * source.element_size() // 4
    if words == 0:
        return
    block = 4096
    _copy_words_kernel[(triton.cdiv(words, block),)](
        source.view(-1).view(torch.int32),
        target.view(-1).view(torch.int32),
        words,
        BLOCK=block,
        num_warps=8,
    )


@triton.jit(do_not_specialize=["value", "h0", "h1", "h2", "h3", "h4", "h5"])
def _signal_kernel(header_ptr, flag_ptr, value, h0, h1, h2, h3, h4, h5):
    # Launched without PDL, after every earlier kernel on the stream: the system release
    # publishes their stores and the header before the flag.
    tl.store(header_ptr + 0, h0.to(tl.int64))
    tl.store(header_ptr + 1, h1.to(tl.int64))
    tl.store(header_ptr + 2, h2.to(tl.int64))
    tl.store(header_ptr + 3, h3.to(tl.int64))
    tl.store(header_ptr + 4, h4.to(tl.int64))
    tl.store(header_ptr + 5, h5.to(tl.int64))
    tl.atomic_xchg(flag_ptr, value.to(tl.int64), sem="release", scope="sys")


@triton.jit(do_not_specialize=["value", "h0", "h1", "h2", "h3", "h4", "h5", "timeout_ns"])
def _wait_kernel(header_ptr, flag_ptr, value, h0, h1, h2, h3, h4, h5, timeout_ns):
    # Waits for exactly this step's flag value, so a flag of another pass or layer never
    # releases it; a peer later than the MoE communication timeout traps.
    value = value.to(tl.int64)
    deadline = _globaltimer() + timeout_ns
    seen = tl.load(flag_ptr, volatile=True)
    while seen != value:
        if _globaltimer() > deadline:
            _trap()
        seen = tl.load(flag_ptr, volatile=True)
    tl.atomic_add(flag_ptr, 0, sem="acquire", scope="sys")
    wrong = (tl.load(header_ptr + 0, volatile=True) != h0.to(tl.int64)).to(tl.int32)
    wrong += (tl.load(header_ptr + 1, volatile=True) != h1.to(tl.int64)).to(tl.int32)
    wrong += (tl.load(header_ptr + 2, volatile=True) != h2.to(tl.int64)).to(tl.int32)
    wrong += (tl.load(header_ptr + 3, volatile=True) != h3.to(tl.int64)).to(tl.int32)
    wrong += (tl.load(header_ptr + 4, volatile=True) != h4.to(tl.int64)).to(tl.int32)
    wrong += (tl.load(header_ptr + 5, volatile=True) != h5.to(tl.int64)).to(tl.int32)
    if wrong > 0:
        _trap()


class IndexShareBuffers:
    """Both ranks' receive buffers and flags in symmetric NVLink memory.

    Each rank's segment holds a payload area (the rows it scores for its peer) and a selection
    area (its own rows scored by the peer), since either rank can be the heavy one. Construction
    is collective (an MNNVL allocation and a barrier), after weight loading, before KV sizing.
    """

    _instance: IndexShareBuffers | None = None

    @classmethod
    def get(cls) -> IndexShareBuffers | None:
        return cls._instance

    @classmethod
    def create(cls, mapping: Mapping, layout: CSA2Layout, max_num_tokens: int) -> None:
        if cls._instance is None:
            cls._instance = cls(mapping, layout, max_num_tokens)

    def __init__(self, mapping: Mapping, layout: CSA2Layout, max_num_tokens: int) -> None:
        self.owners = share_owners(layout)
        if not self.owners:
            raise ValueError("CSA2 indexer sharing needs Full index layers of one compress ratio")
        self.rank = mapping.tp_rank
        self.top_k = layout.index_topk
        self.heads = layout.index_heads
        self.rows = min(max_num_tokens // 2, 32768)
        self.keys = int(os.environ.get("TLLM_CSA2_INDEXER_SHARE_KEYS", 1 << 19))
        self.passes = 0
        # FP4 rows: half a byte per dimension.
        self.key_row = layout.index_head_dim // 2
        query_bytes = self.heads * self.key_row
        # Query rows, their scales and their FP32 weights.
        self.row_bytes = query_bytes + 8 * self.heads
        key_capacity = self.keys + 4 * _MAX_GROUPS
        sizes = (
            ("control", 1536),
            ("q", self.rows * query_bytes),
            ("q_scale", self.rows * self.heads * 4),
            ("weights", self.rows * self.heads * 4),
            ("keys", key_capacity * self.key_row),
            ("key_scales", key_capacity * 4),
            ("valid", key_capacity),
            ("bounds", (5 * self.rows + 4 * _MAX_GROUPS) * 4),
            ("selections", self.rows * self.top_k * 4),
        )
        self._offsets, self._sizes, offset = {}, dict(sizes), 0
        for name, size in sizes:
            self._offsets[name] = offset
            offset += -(-size // _ALIGN) * _ALIGN
        MnnvlMemory.initialize()
        self._memory = MnnvlMemory(mapping, offset)
        # The DLPack-backed tensor must outlive every view of its storage, so views are taken
        # per use rather than kept.
        self._segments = self._memory.as_torch_strided_tensor(torch.uint8)
        self._view(self.rank, "control", 1536, torch.uint8).zero_()
        # Compile the copy, signal and wait kernels now, not in a serving pass.
        word = torch.zeros(4, dtype=torch.int32, device="cuda")
        _copy(word, torch.empty_like(word))
        self.signal(self.rank, _WARMUP, 1, (0,) * _HEADER_WORDS)
        self.wait(self.rank, _WARMUP, 1, (0,) * _HEADER_WORDS)
        torch.cuda.synchronize()
        # Both ranks' flags are zero before either can raise its peer's.
        MnnvlMemory.get_comm(mapping).barrier()

    def _view(self, rank: int, name: str, nbytes: int, dtype: torch.dtype, offset: int = 0):
        if offset + nbytes > self._sizes[name]:
            raise ValueError(f"CSA2 indexer sharing: {nbytes} bytes overflow the {name} buffer")
        start = self._offsets[name] + offset
        return self._segments[rank, start : start + nbytes].view(dtype)

    def _control(self, rank: int, direction: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Flag and header of each direction (and of the warm-up) in their own 256 bytes.
        base = 512 * direction
        flag = self._view(rank, "control", 8, torch.int64, base)
        header = self._view(rank, "control", 8 * _HEADER_WORDS, torch.int64, base + 256)
        return flag, header

    def payload(self, rank: int, rows: int, q_like: torch.Tensor, scale_like: torch.Tensor):
        """``rank``'s received query rows, scales and FP32 weights, shaped like this rank's."""
        heads = q_like.shape[1]
        q_row = q_like[0].numel() * q_like.element_size()
        scale_row = scale_like[0].numel() * scale_like.element_size()
        q = self._view(rank, "q", rows * q_row, q_like.dtype).view(rows, *q_like.shape[1:])
        scales = self._view(rank, "q_scale", rows * scale_row, scale_like.dtype)
        weights = self._view(rank, "weights", rows * heads * 4, torch.float32)
        return q, scales.view(rows, *scale_like.shape[1:]), weights.view(rows, heads)

    def keys_of(self, rank: int, group: ShareGroup):
        """``group``'s gathered keys, key scales and validity in ``rank``'s payload area."""
        row = self.key_row
        keys = self._view(rank, "keys", group.keys * row, torch.int8, group.key_base * row)
        scales = self._view(rank, "key_scales", group.keys * 4, torch.int32, group.key_base * 4)
        valid = self._view(rank, "valid", group.keys, torch.bool, group.key_base)
        return keys.view(group.keys, row), scales, valid

    def bounds_of(self, rank: int, group: ShareGroup) -> torch.Tensor:
        rows = group.last - group.first
        return self._view(rank, "bounds", 5 * rows * 4, torch.int32, group.bound_base * 4).view(
            5, rows
        )

    def selections(self, rank: int, rows: int) -> torch.Tensor:
        return self._view(rank, "selections", rows * self.top_k * 4, torch.int32).view(
            rows, self.top_k
        )

    def signal(self, rank: int, direction: int, value: int, header: tuple[int, ...]) -> None:
        """Raise ``rank``'s flag of ``direction`` after every earlier kernel on this stream."""
        flag, words = self._control(rank, direction)
        _signal_kernel[(1,)](words, flag, value, *header, num_warps=1)

    def wait(self, rank: int, direction: int, value: int, header: tuple[int, ...]) -> None:
        """Hold this stream until ``rank``'s flag of ``direction`` equals ``value``; trap on a
        wrong header or after the MoE communication timeout."""
        from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import _TIMEOUT_PROXY

        flag, words = self._control(rank, direction)
        timeout_ns = _TIMEOUT_PROXY.handshake_timeout_seconds() * 1_000_000_000
        _wait_kernel[(1,)](words, flag, value, *header, timeout_ns, num_warps=1)
