# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Steady-state one-model MTP decode input preparation.

A decode step whose batch is the previous step's (same requests and slots, each verifying the previous
step's device drafts, same CUDA graph metadata, no padding) needs only a few new integers per request. The
preparer records a full ``DecoderInputPreparer.prepare_inputs`` pass of such a step (``record_batch``); later
matching steps write those integers to a pinned host slab (3-slot ring, fenced by events) and one Triton
kernel stages every device input from it, including the CUDA graph's static inputs. The attention
metadata's ``prepare_steady_decode_step`` stands in for its ``prepare()`` where it supports it.

A model with ``steady_decode_prepare`` stages its steps with a kernel that issues its loads before its
stores and also takes CUDA graph padding rows, the previous step's output rows and, on the SM100 family,
the graph's Engram pre-replay refresh (hook positions, history scatter, every layer's hashes; the replay
then skips its hooks), in one program for a small attention-TP batch and otherwise one program per
request. Its passes with no previous step on the device are recorded too, and a step whose requests all
join on the recorded metadata and padding rows (their first step on this worker: the last token and the
drafts from the host, no previous step to correct) is staged the same way (``admits``): the slab also
carries those tokens, and the record then describes the joined batch. So is a step where requests left
the recorded batch and/or new ones joined in front of it (``turns_over``).

Whether a full pass qualifies is decided when it is recorded (``DecoderInputPreparer._record_steady_mtp``);
a later step matches when it runs the recorded requests on the recorded slots and metadata. Any other step
(another batch or slot change, context rows, attention-DP dummies, multimodal, LoRA, guided decoding,
beams, helix CP, warmup) takes the full pass, which records again when it qualifies.

With ``stage_rng`` (``RuntimeHooks.pack_spec_rng_uploads``) and zero-copy slabs the same kernel also writes the
step's Philox state for sampling (``SpecMetadata.request_seeds`` / ``request_offsets`` / ``seeds`` /
``offsets``) from a second pinned ring, instead of four host-to-device copies on the critical stream. The host
computes the same values and advances the same offset windows (``SpecMetadata._populate_request_rng_state``); only
the delivery changes.
"""

import functools
import operator
import os
import types
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.kernels.blackwell.engram.steady_refresh import scatter_and_hash_decode_rows
from tensorrt_llm._utils import current_cuda_stream, is_sm_100f, prefer_pinned
from tensorrt_llm.logger import logger

from ..attention.backends.interface import AttentionMetadata
from ..attention.backends.trtllm import TrtllmAttentionMetadata
from ..modules.multi_stream_utils import private_stream
from ..speculative.spec_sampler_base import SampleStateTensorsSpec, StepOutputRows
from .llm_request import get_draft_token_length

if TYPE_CHECKING:
    from ..modules.engram.engram import DecodeRefreshPlan, EngramHashProvider, SteadyGluePlan
    from ..speculative.interface import SpecMetadata
    from .cuda_graph_runner import CUDAGraphRunner
    from .engine.runners.decoder.inputs import _SteadyStepInputs
    from .llm_request import LlmRequest

__all__ = ["SteadyMtpPrepare", "SteadyMtpRecord", "stage_steady_inputs", "steady_glue_enabled"]

# Depth of the host slab ring.
_RING = 3

# TRTLLM_STEADY_SLAB_UPLOAD=1 (default off): a written slab is copied to a device slab of its ring slot on a side
# stream, and the packed launch reads the copy instead of host memory (every program reads the whole header).
_SLAB_UPLOAD_ENV = "TRTLLM_STEADY_SLAB_UPLOAD"

# Staging launches between the launch-count log lines: at the first, the 1000th and every 100000th.
_STAGING_LOG_EVERY = 1000


def _staging_words(num_rows: int, num_tokens: int) -> int:
    """Worst-case slab words before seed cells: slots, KV and prompt lengths,
    history rows, positions, and tokens for an admission or a turnover."""
    return 4 * num_rows + 2 * num_tokens


# Integer args unspecialized, pointers not specialized on alignment, one BLOCK for every batch size: one variant
# per engine, compiled during warmup instead of at each new batch size.
_STAGE_INT_ARGS = [
    "nnt_tok_stride",
    "nnt_slot_stride",
    "nd_slot_stride",
    "mrope_axis_stride",
    "static_pos_axis_stride",
    "rng_span",
    "B",
]
_STAGE_PTR_ARGS = [
    "slab",
    "next_new_tokens",
    "next_drafts",
    "new_lens",
    "input_ids",
    "draft_tokens",
    "prev_batch_idx",
    "prev_pos_idx",
    "prev_pos_offsets",
    "prev_kv_offsets",
    "positions",
    "mrope_positions",
    "gather_ids",
    "kv_lens_out",
    "static_ids",
    "static_pos",
    "rng_slab",
    "req_seeds_out",
    "req_offsets_out",
    "seeds_out",
    "offsets_out",
]
_DECODE_STAGE_INT_ARGS = [
    *_STAGE_INT_ARGS,
    "nd_col_stride",
    "B_ALL",
    "J",
    "history_columns",
    "lookup_max",
    "pad_id",
    "dead",
    "hash_rows",
    "num_seeds",
    "rows_off",
    "seeds_off",
    "seed_cells",
    "padding_row",
    "num_padding",
]
_DECODE_STAGE_PTR_ARGS = [
    *_STAGE_PTR_ARGS,
    "prompt_lens_out",
    "hook_pos",
    "rows",
    "lookup",
    "history",
    "multipliers",
    "moduli",
    "hashes",
]

# The packed decode launch reads its arguments from int64 words in front of the slab: those of
# _steady_decode_stage_kernel after the slab, in order, with a pointer's element type (None: an integer).
_DECODE_WORDS = (
    ("next_new_tokens", torch.int32),
    ("nnt_tok_stride", None),
    ("nnt_slot_stride", None),
    ("next_drafts", torch.int32),
    ("nd_slot_stride", None),
    ("nd_col_stride", None),
    ("new_lens", torch.int32),
    ("input_ids", torch.int32),
    ("draft_tokens", torch.int32),
    ("prev_batch_idx", torch.int32),
    ("prev_pos_idx", torch.int32),
    ("prev_pos_offsets", torch.int32),
    ("prev_kv_offsets", torch.int32),
    ("positions", torch.int32),
    ("mrope_positions", torch.int32),
    ("mrope_axis_stride", None),
    ("gather_ids", torch.int32),
    ("kv_lens_out", torch.int32),
    ("prompt_lens_out", torch.int32),
    ("static_ids", torch.int32),
    ("static_pos", torch.int32),
    ("static_pos_axis_stride", None),
    ("rng_slab", torch.int64),
    ("req_seeds_out", torch.int64),
    ("req_offsets_out", torch.int64),
    ("seeds_out", torch.int64),
    ("offsets_out", torch.int64),
    ("rng_span", None),
    ("B", None),
    ("B_ALL", None),
    ("J", None),
    ("hook_pos", torch.int32),
    ("rows", torch.int64),
    ("lookup", torch.int64),
    ("history", torch.int32),
    ("history_columns", None),
    ("lookup_max", None),
    ("pad_id", None),
    ("dead", None),
    ("multipliers", torch.int64),
    ("moduli", torch.int64),
    ("hashes", torch.int64),
    ("hash_rows", None),
    ("num_seeds", None),
    ("rows_off", None),
    ("seeds_off", None),
    ("seed_cells", None),
    ("padding_row", None),
    ("num_padding", None),
)
# Header words: even, so the int32 slab after them stays 8-byte aligned.
_DECODE_HEADER = len(_DECODE_WORDS) + len(_DECODE_WORDS) % 2
_DECODE_HEADER_WORDS = tl.constexpr(_DECODE_HEADER)
# Tensors that are usually another object at every launch (the previous step's outputs, the prompt
# lens target, the hook positions view, the Philox ring slot); the stable pointers' addresses are
# re-read only when one of their tensors changes.
_DECODE_VOLATILE = {
    "next_new_tokens",
    "next_drafts",
    "new_lens",
    "prompt_lens_out",
    "rng_slab",
    "hook_pos",
}
_DECODE_INTS = [k for k, (_, dtype) in enumerate(_DECODE_WORDS) if dtype is None]
_DECODE_VOLATILE_PTRS = [
    k
    for k, (name, dtype) in enumerate(_DECODE_WORDS)
    if dtype is not None and name in _DECODE_VOLATILE
]
_DECODE_STABLE_PTRS = [
    k
    for k, (name, dtype) in enumerate(_DECODE_WORDS)
    if dtype is not None and name not in _DECODE_VOLATILE
]
_decode_ints = operator.itemgetter(*_DECODE_INTS)
_decode_volatile = operator.itemgetter(*_DECODE_VOLATILE_PTRS)
_decode_stable = operator.itemgetter(*_DECODE_STABLE_PTRS)


class _DecodeStageHeader:
    """Writes the packed decode launch's header words. The addresses of the stable pointers are read again
    only when one of their tensors (by identity) changes; it holds the stable tensors whose addresses it wrote."""

    def __init__(self) -> None:
        # False once a read pointer has another element type than its word: launches take the argument kernel.
        self.ok = True
        self._stable: tuple | None = None
        self._stable_addresses: list[int] = []

    def _check(self, indices: list[int], tensors: tuple, stand_ins: tuple) -> bool:
        for k, tensor in zip(indices, tensors):
            name, dtype = _DECODE_WORDS[k]
            if tensor.dtype != dtype and not any(tensor is s for s in stand_ins):
                logger.warning(
                    f"steady staging: {name} is {tensor.dtype}, not {dtype}; launching the argument kernel"
                )
                self.ok = False
                return False
        return True

    def write(self, words: np.ndarray, args: tuple, stand_ins: tuple) -> bool:
        """Write the launch's ``args`` (the argument kernel's after the slab) into ``words``; False when the
        launch must take the argument kernel. ``stand_ins`` are the tensors passed for unread pointers."""
        if not self.ok:
            return False
        stable = _decode_stable(args)
        if self._stable is None or not all(map(operator.is_, stable, self._stable)):
            if not self._check(_DECODE_STABLE_PTRS, stable, stand_ins):
                return False
            self._stable = stable
            self._stable_addresses = [tensor.data_ptr() for tensor in stable]
        volatile = _decode_volatile(args)
        if not self._check(_DECODE_VOLATILE_PTRS, volatile, stand_ins):
            return False
        words[_DECODE_STABLE_PTRS] = self._stable_addresses
        words[_DECODE_VOLATILE_PTRS] = [tensor.data_ptr() for tensor in volatile]
        words[_DECODE_INTS] = _decode_ints(args)
        return True


def steady_glue_enabled(enable_attention_dp: bool = False) -> bool:
    """Whether the staging launch may also do the Engram pre-replay refresh: on the SM100 family, with
    attention TP or DP (under attention DP as one program per request, ``SteadyMtpPrepare.mp_glue``)."""
    return is_sm_100f()


@functools.cache
def _glue_constants(n_head: int, max_ngram: int, layers: int) -> dict[str, int]:
    """The staging kernel's Engram constexprs for one geometry (callers must not modify the dict)."""
    return dict(
        N_HEAD=n_head,
        MAX_NGRAM=max_ngram,
        NUM_LAYERS=layers,
        BLOCK_HEAD=triton.next_power_of_2(n_head),
        BLOCK_NGRAM=triton.next_power_of_2(max_ngram),
        BLOCK_LAYERS=triton.next_power_of_2(layers),
        BLOCK_ORDERS=triton.next_power_of_2(layers * (max_ngram - 1)),
    )


def _stage_jit(**kwargs):
    try:
        return triton.jit(**kwargs)
    except TypeError:  # a Triton without do_not_specialize_on_alignment
        kwargs.pop("do_not_specialize_on_alignment", None)
        return triton.jit(**kwargs)


@_stage_jit(do_not_specialize=_STAGE_INT_ARGS, do_not_specialize_on_alignment=_STAGE_PTR_ARGS)
def _steady_stage_kernel(
    slab,  # int32 [slots (B) | positions (B * T) | kv lens (B, HAS_KV)]
    next_new_tokens,  # [>= T, num_slots, 1] previous step's next-step input tokens
    nnt_tok_stride,
    nnt_slot_stride,
    next_drafts,  # [num_slots, >= D]
    nd_slot_stride,
    new_lens,  # [num_slots] previous step's accepted-token counts
    input_ids,
    draft_tokens,
    prev_batch_idx,
    prev_pos_idx,
    prev_pos_offsets,
    prev_kv_offsets,
    positions,
    mrope_positions,  # [3, 1, max_tokens] or a dummy when HAS_MROPE is False
    mrope_axis_stride,
    gather_ids,
    kv_lens_out,  # [B] kv_lens_cuda (HAS_KV): slab[2B + B*T + r]
    static_ids,  # graph static input ids (HAS_STATIC)
    static_pos,  # graph static positions, [3, 1, M] (mrope) or [1, M]
    static_pos_axis_stride,
    rng_slab,  # int64 [2 * B] (HAS_RNG): each request's Philox seed, then its offset-window base
    req_seeds_out,  # int64 [B] SpecMetadata.request_seeds (HAS_RNG)
    req_offsets_out,  # int64 [B] SpecMetadata.request_offsets (HAS_RNG)
    seeds_out,  # int64 [B * T] SpecMetadata.seeds, one per logits row (HAS_RNG)
    offsets_out,  # int64 [B * T] SpecMetadata.offsets (HAS_RNG)
    rng_span,  # Philox offsets between a request's consecutive rows (_RNG_SLOT_SPAN)
    B,
    T: tl.constexpr,
    D: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    HAS_KV: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    HAS_RNG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    # token rows: request r = i // T, position j = i % T
    tok = i < B * T
    r = i // T
    j = i % T
    slot = tl.load(slab + r, mask=tok, other=0)
    pos = tl.load(slab + B + i, mask=tok, other=0)
    ids = tl.load(next_new_tokens + j * nnt_tok_stride + slot * nnt_slot_stride, mask=tok, other=0)
    tl.store(input_ids + i, ids, mask=tok)
    tl.store(positions + i, pos, mask=tok)
    if HAS_STATIC:
        tl.store(static_ids + i, ids, mask=tok)
        tl.store(static_pos + i, pos, mask=tok)
        if HAS_MROPE:
            tl.store(static_pos + static_pos_axis_stride + i, pos, mask=tok)
            tl.store(static_pos + 2 * static_pos_axis_stride + i, pos, mask=tok)
    if HAS_MROPE:
        tl.store(mrope_positions + i, pos, mask=tok)
        tl.store(mrope_positions + mrope_axis_stride + i, pos, mask=tok)
        tl.store(mrope_positions + 2 * mrope_axis_stride + i, pos, mask=tok)
    tl.store(gather_ids + i, i, mask=tok)
    tl.store(prev_pos_idx + i, slot, mask=tok)
    lens = tl.load(new_lens + slot, mask=tok, other=0)
    tl.store(prev_pos_offsets + i, lens, mask=tok)
    # request rows
    req = i < B
    slot_r = tl.load(slab + i, mask=req, other=0)
    tl.store(prev_batch_idx + i, slot_r, mask=req)
    lens_r = tl.load(new_lens + slot_r, mask=req, other=0)
    tl.store(prev_kv_offsets + i, lens_r - T, mask=req)
    if HAS_KV:
        tl.store(kv_lens_out + i, tl.load(slab + B + B * T + i, mask=req, other=0), mask=req)
    if HAS_RNG:
        # The layout SpecMetadata._populate_request_rng_state uploads: request_* per request, and per logits
        # row (request r = i // T, row j = i % T) the request's seed and offset_r + j * rng_span.
        tl.store(req_seeds_out + i, tl.load(rng_slab + i, mask=req, other=0), mask=req)
        tl.store(req_offsets_out + i, tl.load(rng_slab + B + i, mask=req, other=0), mask=req)
        row_seed = tl.load(rng_slab + r, mask=tok, other=0)
        row_off = tl.load(rng_slab + B + r, mask=tok, other=0)
        tl.store(seeds_out + i, row_seed, mask=tok)
        tl.store(offsets_out + i, row_off + j.to(tl.int64) * rng_span, mask=tok)
    # draft rows: request i // D, draft i % D
    drf = i < B * D
    slot_d = tl.load(slab + i // D, mask=drf, other=0)
    dval = tl.load(next_drafts + slot_d * nd_slot_stride + i % D, mask=drf, other=0)
    tl.store(draft_tokens + i, dval, mask=drf)


@triton.jit
def _steady_engram_glue(
    r,  # request row, or B for the padding rows
    slab,
    B,
    J,
    host_tokens,
    next_new_tokens,
    nnt_tok_stride,
    nnt_slot_stride,
    new_lens,
    rows_off,
    seeds_off,
    seed_cells,
    padding_row,
    num_padding,
    lookup,
    history,
    history_columns,
    lookup_max,
    pad_id,
    dead,
    multipliers,
    moduli,
    hashes,
    hash_rows,
    T: tl.constexpr,
    T_BLOCK: tl.constexpr,
    L_BLOCK: tl.constexpr,
    FROM_HOST: tl.constexpr,
    BY_ROW: tl.constexpr,
    MIXED: tl.constexpr,
    N_HEAD: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_NGRAM: tl.constexpr,
    BLOCK_LAYERS: tl.constexpr,
    BLOCK_ORDERS: tl.constexpr,
):
    """One request's Engram refresh (or, for ``r == B``, the padding rows' once) as the single-program
    glue computes it: its seeds, its step's history cells and every layer's hashes of its rows."""
    j = tl.arange(0, T_BLOCK)
    live = j < T
    real = r < B
    ks = tl.arange(0, BLOCK_NGRAM)
    heads = tl.arange(0, BLOCK_HEAD)
    in_heads = heads < N_HEAD
    layer_ids = tl.arange(0, BLOCK_LAYERS)
    mults = tl.load(
        multipliers + layer_ids[:, None] * MAX_NGRAM + ks[None, :],
        mask=(layer_ids[:, None] < NUM_LAYERS) & (ks[None, :] < MAX_NGRAM),
        other=0,
    )
    orders = tl.arange(0, BLOCK_ORDERS)
    mods = tl.load(
        moduli + orders[:, None] * N_HEAD + heads[None, :],
        mask=(orders[:, None] < NUM_LAYERS * (MAX_NGRAM - 1)) & in_heads[None, :],
        other=1,
    )
    if FROM_HOST:
        joining = real
    elif MIXED:
        joining = r < J
    else:
        joining = r < 0
    verifying = real & (joining == 0)
    slot = tl.load(slab + r, mask=real, other=0)
    if BY_ROW:
        src = r
    else:
        src = slot
    # Padding rows: the first padding row's positions, token 0, no offsets, the padding request's row.
    first_token = tl.where(real, r * T, B * T)
    pos = tl.load(slab + B + first_token + j, mask=live, other=0)
    lens = tl.load(new_lens + src, mask=verifying, other=0)
    position = (pos + lens.to(tl.int32)).to(tl.int64)
    row = tl.where(real, tl.load(slab + rows_off + r, mask=real, other=0), padding_row).to(tl.int64)
    valid = row >= 0
    cells = history + row * history_columns
    if FROM_HOST or MIXED:
        if joining:
            # The joining request's seed cells, which its earlier cells below read back.
            c = tl.arange(0, L_BLOCK)
            has = c < seed_cells
            base = seeds_off + (r * seed_cells + c) * 3
            seed_position = tl.load(slab + base, mask=has, other=0).to(tl.int64)
            seed_raw = tl.load(slab + base + 1, mask=has, other=0).to(tl.int64)
            seed_flag = tl.load(slab + base + 2, mask=has, other=-1)
            seed_lookup = tl.load(lookup + seed_raw, mask=has & (seed_flag == 1), other=0)
            seed_value = tl.where(seed_flag == 1, seed_lookup, dead)
            stored = (
                has & (seed_flag >= 0) & (seed_position >= 0) & (seed_position < history_columns)
            )
            tl.store(cells + seed_position, seed_value.to(tl.int32), mask=stored)
            tl.debug_barrier()
    ids = tl.load(host_tokens + r * T + j, mask=live & joining, other=0) + tl.load(
        next_new_tokens + j * nnt_tok_stride + src * nnt_slot_stride, mask=live & verifying, other=0
    )
    raw = tl.minimum(tl.maximum(ids.to(tl.int32).to(tl.int64), 0), lookup_max)
    compressed = tl.load(lookup + raw, mask=live, other=0)
    # Each token's n-gram cells: offset k is token j - k of this step (j >= k), else an earlier step's cell.
    back = j[:, None] - ks[None, :]
    in_window = live[:, None] & (ks[None, :] < MAX_NGRAM)
    here = in_window & (back >= 0)
    window_ids = tl.load(host_tokens + r * T + back, mask=here & joining, other=0) + tl.load(
        next_new_tokens + back * nnt_tok_stride + src * nnt_slot_stride,
        mask=here & verifying,
        other=0,
    )
    window_raw = tl.minimum(tl.maximum(window_ids.to(tl.int32).to(tl.int64), 0), lookup_max)
    window_compressed = tl.load(lookup + window_raw, mask=here, other=0)
    cell = position[:, None] - ks[None, :]
    in_range = (cell >= 0) & (cell < history_columns)
    earlier = in_window & (back < 0) & in_range & valid
    window_history = tl.load(cells + tl.maximum(cell, 0), mask=earlier, other=dead).to(tl.int64)
    target = tl.where(position < 0, position + history_columns, position)
    tl.store(
        cells + target,
        compressed.to(tl.int32),
        mask=live & valid & (target >= 0) & (target < history_columns),
    )
    # This step's cells as the history holds them (int32); dead out of range.
    window = tl.where(
        here,
        tl.where(in_range, window_compressed.to(tl.int32).to(tl.int64), dead),
        window_history,
    )
    width = (MAX_NGRAM - 1) * N_HEAD
    first_row = tl.where(real, r * T, B * T)
    copies = tl.where(real, 1, num_padding)
    for layer in tl.static_range(NUM_LAYERS):
        current = tl.sum(tl.where(ks[None, :] == 0, window, 0), axis=1)
        blocked = (position < 0) | (current == dead)
        first = tl.sum(tl.where((layer_ids[:, None] == layer) & (ks[None, :] == 0), mults, 0))
        mix = tl.where(blocked, pad_id, current) * first
        for offset in tl.static_range(1, MAX_NGRAM):
            previous = position - offset
            source = tl.sum(tl.where(ks[None, :] == offset, window, 0), axis=1)
            blocked = blocked | (previous < 0) | (source == dead)
            multiplier = tl.sum(
                tl.where((layer_ids[:, None] == layer) & (ks[None, :] == offset), mults, 0)
            )
            mix = mix ^ (tl.where(blocked, pad_id, source) * multiplier)
            modulus = tl.sum(
                tl.where(orders[:, None] == layer * (MAX_NGRAM - 1) + offset - 1, mods, 0),
                axis=0,
            )
            remainder = mix[:, None] % modulus[None, :]
            remainder = tl.where(remainder < 0, remainder + modulus[None, :], remainder)
            # Every padding row hashes the same window: one tile, stored to each of them.
            for copy in range(0, copies):
                out = (
                    (layer * hash_rows + first_row + copy * T + j[:, None]) * width
                    + (offset - 1) * N_HEAD
                    + heads[None, :]
                )
                tl.store(hashes + out, remainder, mask=live[:, None] & in_heads[None, :] & valid)


# The staging kernel of a model with steady_decode_prepare: also padding rows, first steps from the
# host, turnovers, the previous step's output rows and the Engram refresh, with every load before the stores.
@triton.jit
def _steady_decode_stage_body(
    slab,  # int32 [slots (B) | positions (B_ALL*T) | kv lens (B_ALL, HAS_KV) | tokens (B*T, FROM_HOST; J*T, MIXED) |
    # prompt lengths (B_ALL, HAS_PROMPT) | history rows (B) and seeds (4 x num_seeds) (GLUE and FROM_HOST) |
    # history rows and seed cells (MP_GLUE, at rows_off and seeds_off)]
    # The previous step's next-step input tokens [>= T, num_slots, 1], drafts [num_slots, >= D] and
    # accepted-token counts [num_slots]; with BY_ROW its forward outputs, one row per request instead.
    next_new_tokens,
    nnt_tok_stride,
    nnt_slot_stride,
    next_drafts,
    nd_slot_stride,
    nd_col_stride,
    new_lens,
    input_ids,
    draft_tokens,
    prev_batch_idx,
    prev_pos_idx,
    prev_pos_offsets,
    prev_kv_offsets,
    positions,
    mrope_positions,  # [3, 1, max_tokens] or a dummy when HAS_MROPE is False
    mrope_axis_stride,
    gather_ids,
    kv_lens_out,  # [B_ALL] kv_lens_cuda (HAS_KV): slab[B + B_ALL*T + r]
    prompt_lens_out,  # [B_ALL] prompt_lens_cuda (HAS_PROMPT)
    static_ids,  # graph static input ids (HAS_STATIC)
    static_pos,  # graph static positions, [3, 1, M] (mrope) or [1, M]
    static_pos_axis_stride,
    rng_slab,  # int64 [2 * B_ALL] (HAS_RNG): each request's Philox seed, then its offset-window base
    req_seeds_out,  # int64 [B_ALL] SpecMetadata.request_seeds (HAS_RNG)
    req_offsets_out,  # int64 [B_ALL] SpecMetadata.request_offsets (HAS_RNG)
    seeds_out,  # int64 [B_ALL * T] SpecMetadata.seeds, one per logits row (HAS_RNG)
    offsets_out,  # int64 [B_ALL * T] SpecMetadata.offsets (HAS_RNG)
    rng_span,  # Philox offsets between a request's consecutive rows (_RNG_SLOT_SPAN)
    B,  # requests verifying their previous drafts (FROM_HOST: their host drafts)
    B_ALL,  # B plus the CUDA graph padding rows after them
    J,  # MIXED: the first J requests join (tokens and drafts from the slab), the others verify
    hook_pos,  # GLUE or MP_GLUE: the pre-replay hooks' positions [>= B_ALL * T]
    rows,  # GLUE: int64 Engram history row of each token
    lookup,  # GLUE: int64 compressed-token lookup table
    history,  # GLUE: int32 [history rows, history_columns]
    history_columns,
    lookup_max,
    pad_id,
    dead,
    multipliers,  # GLUE: int64 [NUM_LAYERS, MAX_NGRAM]
    moduli,  # GLUE: int64 [NUM_LAYERS, MAX_NGRAM - 1, N_HEAD]
    hashes,  # GLUE: int64 [NUM_LAYERS, hash_rows, (MAX_NGRAM - 1) * N_HEAD]
    hash_rows,
    num_seeds,  # GLUE and FROM_HOST: history seed cells
    # MP_GLUE: slab words of the requests' history rows (B) and the joining requests' seed cells ([J,
    # seed_cells, 3]: position, raw id, flag 1 text / 0 masked / -1 none), the padding rows' history row and
    # count; program 0 stages, program 1 + r refreshes request r, program 1 + B the padding rows.
    rows_off,
    seeds_off,
    seed_cells,
    padding_row,
    num_padding,
    T: tl.constexpr,
    D: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    HAS_KV: tl.constexpr,
    HAS_PROMPT: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    HAS_RNG: tl.constexpr,
    GLUE: tl.constexpr,
    FROM_HOST: tl.constexpr,
    BY_ROW: tl.constexpr,
    MIXED: tl.constexpr,
    N_HEAD: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK: tl.constexpr,
    # Powers of two covering MAX_NGRAM, NUM_LAYERS and NUM_LAYERS * (MAX_NGRAM - 1) (GLUE).
    BLOCK_NGRAM: tl.constexpr,
    BLOCK_LAYERS: tl.constexpr,
    BLOCK_ORDERS: tl.constexpr,
    MP_GLUE: tl.constexpr,
    # Powers of two covering T and seed_cells (MP_GLUE).
    T_BLOCK: tl.constexpr,
    L_BLOCK: tl.constexpr,
):
    if MP_GLUE:
        program = tl.program_id(0)
        if program > 0:
            host_tokens = slab + B + B_ALL * T
            if HAS_KV:
                host_tokens += B_ALL
            _steady_engram_glue(
                program - 1,
                slab,
                B,
                J,
                host_tokens,
                next_new_tokens,
                nnt_tok_stride,
                nnt_slot_stride,
                new_lens,
                rows_off,
                seeds_off,
                seed_cells,
                padding_row,
                num_padding,
                lookup,
                history,
                history_columns,
                lookup_max,
                pad_id,
                dead,
                multipliers,
                moduli,
                hashes,
                hash_rows,
                T,
                T_BLOCK,
                L_BLOCK,
                FROM_HOST,
                BY_ROW,
                MIXED,
                N_HEAD,
                MAX_NGRAM,
                NUM_LAYERS,
                BLOCK_HEAD,
                BLOCK_NGRAM,
                BLOCK_LAYERS,
                BLOCK_ORDERS,
            )
            return
    i = tl.arange(0, BLOCK)
    # token rows: request r = i // T, position j = i % T; padding rows read token 0 and no offsets
    tok = i < B_ALL * T
    real = i < B * T
    r = i // T
    j = i % T
    # request rows; draft rows: request i // D, draft i % D
    req = i < B_ALL
    req_real = i < B
    drf = i < B * D
    # Loads precede the stores they might alias, except an admission's history reads after its seeds.
    slot = tl.load(slab + r, mask=real, other=0)
    pos = tl.load(slab + B + i, mask=tok, other=0)
    host_tokens = slab + B + B_ALL * T
    if HAS_KV:
        kv_lens = tl.load(slab + B + B_ALL * T + i, mask=req, other=0)
        host_tokens += B_ALL
    if HAS_PROMPT:
        if MIXED:
            prompt_lens = tl.load(host_tokens + J * T + i, mask=req, other=0)
        else:
            prompt_lens = tl.load(host_tokens + B * T + i, mask=req, other=0)
    if FROM_HOST:
        ids = tl.load(host_tokens + i, mask=real, other=0)
        # No previous step: zero offsets, and the previous-step indices stay unread.
        lens = tl.zeros([BLOCK], dtype=tl.int32)
        dval = tl.load(host_tokens + (i // D) * T + 1 + i % D, mask=drf, other=0)
    elif MIXED:
        # Joining rows take their tokens and drafts from the slab; the others read the previous step's
        # outputs at their slots.
        joined_tok = real & (r < J)
        prior_tok = real & (r >= J)
        ids = tl.where(
            joined_tok,
            tl.load(host_tokens + i, mask=joined_tok, other=0),
            tl.load(
                next_new_tokens + j * nnt_tok_stride + slot * nnt_slot_stride,
                mask=prior_tok,
                other=0,
            ),
        )
        lens = tl.load(new_lens + slot, mask=prior_tok, other=0)
        slot_r = tl.load(slab + i, mask=req_real, other=0)
        lens_r = tl.load(new_lens + slot_r, mask=req_real & (i >= J), other=T)
        draft_row = i // D
        joined_drf = drf & (draft_row < J)
        prior_drf = drf & (draft_row >= J)
        src_d = tl.load(slab + draft_row, mask=prior_drf, other=0)
        dval = tl.where(
            joined_drf,
            tl.load(host_tokens + draft_row * T + 1 + i % D, mask=joined_drf, other=0),
            tl.load(
                next_drafts + src_d * nd_slot_stride + (i % D) * nd_col_stride,
                mask=prior_drf,
                other=0,
            ),
        )
    else:
        slot_r = tl.load(slab + i, mask=req_real, other=0)
        # Where each row reads the previous step: its request's output row, or its slot.
        if BY_ROW:
            src = r
            src_r = i
            src_d = i // D
        else:
            src = slot
            src_r = slot_r
            src_d = tl.load(slab + i // D, mask=drf, other=0)
        ids = tl.load(
            next_new_tokens + j * nnt_tok_stride + src * nnt_slot_stride, mask=real, other=0
        )
        lens = tl.load(new_lens + src, mask=real, other=0)
        lens_r = tl.load(new_lens + src_r, mask=req_real, other=T)
        dval = tl.load(
            next_drafts + src_d * nd_slot_stride + (i % D) * nd_col_stride, mask=drf, other=0
        )
    if HAS_RNG:
        req_seed = tl.load(rng_slab + i, mask=req, other=0)
        req_offset = tl.load(rng_slab + B_ALL + i, mask=req, other=0)
        row_seed = tl.load(rng_slab + r, mask=tok, other=0)
        row_offset = tl.load(rng_slab + B_ALL + r, mask=tok, other=0)
    if GLUE:
        # The hook positions, then the Engram refresh as EngramDecodeRefreshKernel computes it
        # (static ids and hook positions as the token inputs; no padding rows, B == B_ALL).
        ks = tl.arange(0, BLOCK_NGRAM)
        hooked = pos + lens.to(tl.int32)
        position = hooked.to(tl.int64)
        if FROM_HOST:
            # Joining requests: each token's history row (kept as the batch's row map) and the
            # history seeds (row, position, raw id, text flag).
            joined = host_tokens + B * T
            if HAS_PROMPT:
                joined += B_ALL
            row = tl.load(joined + r, mask=real, other=0).to(tl.int64)
            seeds = joined + B
            seeded = i < num_seeds
            seed_row = tl.load(seeds + i, mask=seeded, other=0).to(tl.int64)
            seed_position = tl.load(seeds + num_seeds + i, mask=seeded, other=0).to(tl.int64)
            seed_raw = tl.load(seeds + 2 * num_seeds + i, mask=seeded, other=0).to(tl.int64)
            seed_text = tl.load(seeds + 3 * num_seeds + i, mask=seeded, other=0)
            seed_lookup = tl.load(lookup + seed_raw, mask=seeded, other=0)
        else:
            row = tl.load(rows + i, mask=real, other=0)
        cells = history + row * history_columns
        raw = tl.minimum(tl.maximum(ids.to(tl.int32).to(tl.int64), 0), lookup_max)
        compressed = tl.load(lookup + raw, mask=real, other=0)
        # Each token's n-gram cells: offset k is token j - k of this step (j >= k), else an earlier step's cell.
        back = j[:, None] - ks[None, :]
        in_window = real[:, None] & (ks[None, :] < MAX_NGRAM)
        here = in_window & (back >= 0)
        if FROM_HOST:
            window_ids = tl.load(host_tokens + i[:, None] - ks[None, :], mask=here, other=0)
        else:
            window_ids = tl.load(
                next_new_tokens + back * nnt_tok_stride + src[:, None] * nnt_slot_stride,
                mask=here,
                other=0,
            )
        window_raw = tl.minimum(tl.maximum(window_ids.to(tl.int32).to(tl.int64), 0), lookup_max)
        window_compressed = tl.load(lookup + window_raw, mask=here, other=0)
        cell = position[:, None] - ks[None, :]
        in_range = (cell >= 0) & (cell < history_columns)
        earlier = in_window & (back < 0) & in_range
        if not FROM_HOST:
            window_history = tl.load(
                cells[:, None] + tl.maximum(cell, 0), mask=earlier, other=dead
            ).to(tl.int64)
    tl.store(input_ids + i, ids, mask=tok)
    tl.store(positions + i, pos, mask=tok)
    if HAS_STATIC:
        tl.store(static_ids + i, ids, mask=tok)
        tl.store(static_pos + i, pos, mask=tok)
        if HAS_MROPE:
            tl.store(static_pos + static_pos_axis_stride + i, pos, mask=tok)
            tl.store(static_pos + 2 * static_pos_axis_stride + i, pos, mask=tok)
    if HAS_MROPE:
        tl.store(mrope_positions + i, pos, mask=tok)
        tl.store(mrope_positions + mrope_axis_stride + i, pos, mask=tok)
        tl.store(mrope_positions + 2 * mrope_axis_stride + i, pos, mask=tok)
    tl.store(gather_ids + i, i, mask=tok)
    if MIXED:
        # The previous-step indices list the verifying rows only, from index 0.
        tl.store(prev_pos_idx + (i - J * T), slot, mask=real & (r >= J))
    elif not FROM_HOST:
        tl.store(prev_pos_idx + i, slot, mask=real)
    tl.store(prev_pos_offsets + i, lens, mask=tok)
    if MP_GLUE:
        tl.store(hook_pos + i, pos + lens.to(tl.int32), mask=tok)
    if FROM_HOST:
        tl.store(prev_kv_offsets + i, lens, mask=req)
    elif MIXED:
        tl.store(prev_batch_idx + (i - J), slot_r, mask=req_real & (i >= J))
        tl.store(prev_kv_offsets + i, lens_r - T, mask=req)
    else:
        tl.store(prev_batch_idx + i, slot_r, mask=req_real)
        tl.store(prev_kv_offsets + i, lens_r - T, mask=req)
    if HAS_KV:
        tl.store(kv_lens_out + i, kv_lens, mask=req)
    if HAS_PROMPT:
        tl.store(prompt_lens_out + i, prompt_lens, mask=req)
    if HAS_RNG:
        tl.store(req_seeds_out + i, req_seed, mask=req)
        tl.store(req_offsets_out + i, req_offset, mask=req)
        tl.store(seeds_out + i, row_seed, mask=tok)
        tl.store(offsets_out + i, row_offset + j.to(tl.int64) * rng_span, mask=tok)
    tl.store(draft_tokens + i, dval, mask=drf)
    if GLUE:
        tl.store(hook_pos + i, hooked, mask=tok)
        if FROM_HOST:
            tl.store(rows + i, row, mask=real)
            seed_value = tl.where(seed_text != 0, seed_lookup, dead)
            tl.store(
                history + seed_row * history_columns + seed_position,
                seed_value.to(tl.int32),
                mask=seeded,
            )
            # The earlier cells include the seeds stored above.
            tl.debug_barrier()
            window_history = tl.load(
                cells[:, None] + tl.maximum(cell, 0), mask=earlier, other=dead
            ).to(tl.int64)
        # This step's cells as the history holds them (int32); dead out of range.
        window = tl.where(
            here,
            tl.where(in_range, window_compressed.to(tl.int32).to(tl.int64), dead),
            window_history,
        )
        scatter_and_hash_decode_rows(
            cells,
            history_columns,
            position,
            compressed,
            window,
            multipliers,
            moduli,
            hashes,
            hash_rows,
            i,
            real,
            pad_id,
            dead,
            N_HEAD,
            MAX_NGRAM,
            NUM_LAYERS,
            BLOCK_HEAD,
            BLOCK_NGRAM,
            BLOCK_LAYERS,
            BLOCK_ORDERS,
        )


@_stage_jit(
    do_not_specialize=_DECODE_STAGE_INT_ARGS,
    do_not_specialize_on_alignment=_DECODE_STAGE_PTR_ARGS,
)
def _steady_decode_stage_kernel(
    slab,
    next_new_tokens,
    nnt_tok_stride,
    nnt_slot_stride,
    next_drafts,
    nd_slot_stride,
    nd_col_stride,
    new_lens,
    input_ids,
    draft_tokens,
    prev_batch_idx,
    prev_pos_idx,
    prev_pos_offsets,
    prev_kv_offsets,
    positions,
    mrope_positions,
    mrope_axis_stride,
    gather_ids,
    kv_lens_out,
    prompt_lens_out,
    static_ids,
    static_pos,
    static_pos_axis_stride,
    rng_slab,
    req_seeds_out,
    req_offsets_out,
    seeds_out,
    offsets_out,
    rng_span,
    B,
    B_ALL,
    J,
    hook_pos,
    rows,
    lookup,
    history,
    history_columns,
    lookup_max,
    pad_id,
    dead,
    multipliers,
    moduli,
    hashes,
    hash_rows,
    num_seeds,
    rows_off,
    seeds_off,
    seed_cells,
    padding_row,
    num_padding,
    T: tl.constexpr,
    D: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    HAS_KV: tl.constexpr,
    HAS_PROMPT: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    HAS_RNG: tl.constexpr,
    GLUE: tl.constexpr,
    FROM_HOST: tl.constexpr,
    BY_ROW: tl.constexpr,
    MIXED: tl.constexpr,
    N_HEAD: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_NGRAM: tl.constexpr,
    BLOCK_LAYERS: tl.constexpr,
    BLOCK_ORDERS: tl.constexpr,
    MP_GLUE: tl.constexpr,
    T_BLOCK: tl.constexpr,
    L_BLOCK: tl.constexpr,
):
    _steady_decode_stage_body(
        slab,
        next_new_tokens,
        nnt_tok_stride,
        nnt_slot_stride,
        next_drafts,
        nd_slot_stride,
        nd_col_stride,
        new_lens,
        input_ids,
        draft_tokens,
        prev_batch_idx,
        prev_pos_idx,
        prev_pos_offsets,
        prev_kv_offsets,
        positions,
        mrope_positions,
        mrope_axis_stride,
        gather_ids,
        kv_lens_out,
        prompt_lens_out,
        static_ids,
        static_pos,
        static_pos_axis_stride,
        rng_slab,
        req_seeds_out,
        req_offsets_out,
        seeds_out,
        offsets_out,
        rng_span,
        B,
        B_ALL,
        J,
        hook_pos,
        rows,
        lookup,
        history,
        history_columns,
        lookup_max,
        pad_id,
        dead,
        multipliers,
        moduli,
        hashes,
        hash_rows,
        num_seeds,
        rows_off,
        seeds_off,
        seed_cells,
        padding_row,
        num_padding,
        T,
        D,
        HAS_MROPE,
        HAS_KV,
        HAS_PROMPT,
        HAS_STATIC,
        HAS_RNG,
        GLUE,
        FROM_HOST,
        BY_ROW,
        MIXED,
        N_HEAD,
        MAX_NGRAM,
        NUM_LAYERS,
        BLOCK_HEAD,
        BLOCK,
        BLOCK_NGRAM,
        BLOCK_LAYERS,
        BLOCK_ORDERS,
        MP_GLUE,
        T_BLOCK,
        L_BLOCK,
    )


@_stage_jit(do_not_specialize_on_alignment=["slab"])
def _steady_decode_stage_packed_kernel(
    slab,  # int32: the int64 header (_DECODE_WORDS), then the slab of _steady_decode_stage_kernel
    T: tl.constexpr,
    D: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    HAS_KV: tl.constexpr,
    HAS_PROMPT: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    HAS_RNG: tl.constexpr,
    GLUE: tl.constexpr,
    FROM_HOST: tl.constexpr,
    BY_ROW: tl.constexpr,
    MIXED: tl.constexpr,
    N_HEAD: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_NGRAM: tl.constexpr,
    BLOCK_LAYERS: tl.constexpr,
    BLOCK_ORDERS: tl.constexpr,
    MP_GLUE: tl.constexpr,
    T_BLOCK: tl.constexpr,
    L_BLOCK: tl.constexpr,
):
    """_steady_decode_stage_kernel with every argument after the slab read from the header."""
    header = slab.to(tl.pointer_type(tl.int64))
    _steady_decode_stage_body(
        slab + 2 * _DECODE_HEADER_WORDS,
        tl.load(header + 0).to(tl.pointer_type(tl.int32)),  # next_new_tokens
        tl.load(header + 1).to(tl.int32),  # nnt_tok_stride
        tl.load(header + 2).to(tl.int32),  # nnt_slot_stride
        tl.load(header + 3).to(tl.pointer_type(tl.int32)),  # next_drafts
        tl.load(header + 4).to(tl.int32),  # nd_slot_stride
        tl.load(header + 5).to(tl.int32),  # nd_col_stride
        tl.load(header + 6).to(tl.pointer_type(tl.int32)),  # new_lens
        tl.load(header + 7).to(tl.pointer_type(tl.int32)),  # input_ids
        tl.load(header + 8).to(tl.pointer_type(tl.int32)),  # draft_tokens
        tl.load(header + 9).to(tl.pointer_type(tl.int32)),  # prev_batch_idx
        tl.load(header + 10).to(tl.pointer_type(tl.int32)),  # prev_pos_idx
        tl.load(header + 11).to(tl.pointer_type(tl.int32)),  # prev_pos_offsets
        tl.load(header + 12).to(tl.pointer_type(tl.int32)),  # prev_kv_offsets
        tl.load(header + 13).to(tl.pointer_type(tl.int32)),  # positions
        tl.load(header + 14).to(tl.pointer_type(tl.int32)),  # mrope_positions
        tl.load(header + 15).to(tl.int32),  # mrope_axis_stride
        tl.load(header + 16).to(tl.pointer_type(tl.int32)),  # gather_ids
        tl.load(header + 17).to(tl.pointer_type(tl.int32)),  # kv_lens_out
        tl.load(header + 18).to(tl.pointer_type(tl.int32)),  # prompt_lens_out
        tl.load(header + 19).to(tl.pointer_type(tl.int32)),  # static_ids
        tl.load(header + 20).to(tl.pointer_type(tl.int32)),  # static_pos
        tl.load(header + 21).to(tl.int32),  # static_pos_axis_stride
        tl.load(header + 22).to(tl.pointer_type(tl.int64)),  # rng_slab
        tl.load(header + 23).to(tl.pointer_type(tl.int64)),  # req_seeds_out
        tl.load(header + 24).to(tl.pointer_type(tl.int64)),  # req_offsets_out
        tl.load(header + 25).to(tl.pointer_type(tl.int64)),  # seeds_out
        tl.load(header + 26).to(tl.pointer_type(tl.int64)),  # offsets_out
        tl.load(header + 27).to(tl.int32),  # rng_span
        tl.load(header + 28).to(tl.int32),  # B
        tl.load(header + 29).to(tl.int32),  # B_ALL
        tl.load(header + 30).to(tl.int32),  # J
        tl.load(header + 31).to(tl.pointer_type(tl.int32)),  # hook_pos
        tl.load(header + 32).to(tl.pointer_type(tl.int64)),  # rows
        tl.load(header + 33).to(tl.pointer_type(tl.int64)),  # lookup
        tl.load(header + 34).to(tl.pointer_type(tl.int32)),  # history
        tl.load(header + 35).to(tl.int32),  # history_columns
        tl.load(header + 36).to(tl.int32),  # lookup_max
        tl.load(header + 37).to(tl.int32),  # pad_id
        tl.load(header + 38).to(tl.int32),  # dead
        tl.load(header + 39).to(tl.pointer_type(tl.int64)),  # multipliers
        tl.load(header + 40).to(tl.pointer_type(tl.int64)),  # moduli
        tl.load(header + 41).to(tl.pointer_type(tl.int64)),  # hashes
        tl.load(header + 42).to(tl.int32),  # hash_rows
        tl.load(header + 43).to(tl.int32),  # num_seeds
        tl.load(header + 44).to(tl.int32),  # rows_off
        tl.load(header + 45).to(tl.int32),  # seeds_off
        tl.load(header + 46).to(tl.int32),  # seed_cells
        tl.load(header + 47).to(tl.int32),  # padding_row
        tl.load(header + 48).to(tl.int32),  # num_padding
        T,
        D,
        HAS_MROPE,
        HAS_KV,
        HAS_PROMPT,
        HAS_STATIC,
        HAS_RNG,
        GLUE,
        FROM_HOST,
        BY_ROW,
        MIXED,
        N_HEAD,
        MAX_NGRAM,
        NUM_LAYERS,
        BLOCK_HEAD,
        BLOCK,
        BLOCK_NGRAM,
        BLOCK_LAYERS,
        BLOCK_ORDERS,
        MP_GLUE,
        T_BLOCK,
        L_BLOCK,
    )


def stage_steady_inputs(
    slab: torch.Tensor,
    b: int,
    t: int,
    new_tensors_device: Any,
    *,
    input_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    prev_batch_idx: torch.Tensor,
    prev_pos_idx: torch.Tensor,
    prev_pos_offsets: torch.Tensor,
    prev_kv_offsets: torch.Tensor,
    positions: torch.Tensor,
    mrope_positions: torch.Tensor | None,
    gather_ids: torch.Tensor,
    kv_lens_cuda: torch.Tensor | None = None,
    static_input_ids: torch.Tensor | None = None,
    static_position_ids: torch.Tensor | None = None,
    block: int | None = None,
    rng_slab: torch.Tensor | None = None,
    rng_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    rng_span: int = 0,
    loads_first: bool = False,
    num_rows: int | None = None,
    hook_positions: torch.Tensor | None = None,
    engram: "DecodeRefreshPlan | SteadyGluePlan | None" = None,
    from_host: bool = False,
    prompt_lens_cuda: torch.Tensor | None = None,
    num_seeds: int = 0,
    rows: "StepOutputRows | None" = None,
    joined: int | None = None,
    mp_glue: "tuple[int, int, int, int, int] | None" = None,
    packed: "tuple[_DecodeStageHeader, np.ndarray, torch.Tensor, tuple | None] | None" = None,
) -> bool:
    """One launch of the steady staging kernel; True when it was the packed launch.

    Args:
        slab: int32 [b + num_rows * t (+ num_rows with ``kv_lens_cuda``) (+ b * t with
            ``from_host``) (+ num_rows with ``prompt_lens_cuda``) (+ b + 4 * num_seeds with
            ``engram`` and ``from_host``)]: the sequence slots of the requests, the positions and
            the KV lengths of every row, each request's last token and drafts, the prompt lengths,
            and the joining requests' Engram history rows and seed cells; a device tensor or a
            pinned host tensor (read through its device mapping).
        b: Number of requests verifying their previous drafts (with ``from_host``: their host drafts).
        t: Tokens per request (draft length + 1).
        new_tensors_device: The previous step's device sampler tensors (``new_tokens``
            [>= t, num_slots, 1], ``next_draft_tokens`` [num_slots, >= t - 1],
            ``new_tokens_lens`` [num_slots]); not read with ``from_host``.
        input_ids, draft_tokens, prev_batch_idx, prev_pos_idx, prev_pos_offsets, prev_kv_offsets,
            positions, gather_ids: The decoder input buffers the full pass writes.
        mrope_positions: The [3, 1, N] mrope position buffer, or None without mrope.
        kv_lens_cuda: ``TrtllmAttentionMetadata.kv_lens_cuda`` when the slab carries the KV lengths.
        static_input_ids, static_position_ids: The CUDA graph's static inputs, when staged here.
        block: The BLOCK of the launch when it covers the batch (one variant for all batch sizes),
            else the batch's own power of two.
        rng_slab: int64 [2 * num_rows]: each request's Philox seed, then its offset-window base (a pinned
            host tensor read through its device mapping), or None to leave the Philox state alone.
        rng_buffers: ``SpecMetadata``'s (request_seeds, request_offsets, seeds, offsets), written
            when ``rng_slab`` is given.
        rng_span: Philox offsets between consecutive rows of a request (``_RNG_SLOT_SPAN``).
        loads_first: Launch the kernel of a model with ``steady_decode_prepare``, which issues every
            load before its stores. The arguments below need it.
        num_rows: ``b`` plus the CUDA graph padding rows after them (default ``b``), which take
            input token 0, their slab positions and KV lengths, and zero acceptance offsets.
        hook_positions, engram: The hooks' position buffer and a ``DecodeRefreshPlan``. With both
            (and the static inputs, ``num_rows == b``) the launch also writes the hooks' positions,
            static positions plus ``prev_pos_offsets``, and runs the plan on the static ids.
        from_host: The requests' first step: the tokens come from the slab, the previous-step
            offsets are zero and the previous-step indices are left as they are. With ``engram``
            the launch also writes the plan's row map and ``num_seeds`` history seed cells.
        prompt_lens_cuda: ``TrtllmAttentionMetadata.prompt_lens_cuda`` (with ``from_host`` or
            ``joined``) when the slab carries the prompt lengths.
        rows: The previous step's forward outputs for these requests in order, read instead of
            ``new_tensors_device`` (int32, at least ``t`` tokens and ``t - 1`` drafts per row).
        joined: A turnover step: its first ``joined`` requests join (their last token and drafts from
            the slab, as with ``from_host``) and the others verify their previous drafts at their slots,
            whose previous-step indices are written from index 0, as the full pass lists them.
        mp_glue: With ``engram`` (a ``SteadyGluePlan``) and the hook positions: (rows offset, seeds offset,
            seed cells per joining request, padding history row, padding rows) of the slab, for one program per
            request and one for the padding rows doing the Engram refresh beside the staging program.
        packed: With ``loads_first``: (header writer, the int64 words in front of ``slab``, the pinned
            tensor of those words and the slab, and its device upload (device tensor, side stream, int32
            words) or None): the launch reads every argument from the words, in the upload when given.
    """
    d = t - 1
    num_rows = b if num_rows is None else num_rows
    need = max(num_rows * t, b * d, num_rows, 1)
    if block is None or block < need:
        block = triton.next_power_of_2(need)
    has_mrope = mrope_positions is not None
    has_rng = rng_slab is not None
    if has_rng:
        req_seeds_out, req_offsets_out, seeds_out, offsets_out = rng_buffers
    else:
        # Untouched without HAS_RNG; one dtype for every launch keeps a single variant.
        rng_slab = req_seeds_out = req_offsets_out = seeds_out = offsets_out = gather_ids
    if not loads_first:
        assert num_rows == b and not from_host and engram is None and rows is None
        assert prompt_lens_cuda is None and joined is None and mp_glue is None
        new_tokens = new_tensors_device.new_tokens
        next_drafts = new_tensors_device.next_draft_tokens
        _steady_stage_kernel[(1,)](
            slab,
            new_tokens,
            new_tokens.stride(0),
            new_tokens.stride(1),
            next_drafts,
            next_drafts.stride(0),
            new_tensors_device.new_tokens_lens,
            input_ids,
            draft_tokens,
            prev_batch_idx,
            prev_pos_idx,
            prev_pos_offsets,
            prev_kv_offsets,
            positions,
            mrope_positions if has_mrope else positions,
            mrope_positions.stride(0) if has_mrope else 0,
            gather_ids,
            kv_lens_cuda if kv_lens_cuda is not None else gather_ids,
            static_input_ids if static_input_ids is not None else gather_ids,
            static_position_ids if static_position_ids is not None else gather_ids,
            static_position_ids.stride(0) if (static_position_ids is not None and has_mrope) else 0,
            rng_slab,
            req_seeds_out,
            req_offsets_out,
            seeds_out,
            offsets_out,
            rng_span,
            b,
            T=t,
            D=d,
            HAS_MROPE=has_mrope,
            HAS_KV=kv_lens_cuda is not None,
            HAS_STATIC=static_input_ids is not None,
            HAS_RNG=has_rng,
            BLOCK=block,
        )
        return False
    if from_host:
        # Stand-ins for the unread previous-step tensors: one kernel variant with or without them.
        previous = (slab, 0, 0, slab, 0, 0, slab)
    elif rows is not None:
        tokens, drafts = rows.next_new_tokens, rows.next_draft_tokens
        previous = (
            tokens,
            tokens.stride(1),
            tokens.stride(0),
            drafts,
            drafts.stride(0),
            drafts.stride(1),
            rows.new_tokens_lens,
        )
    else:
        new_tokens = new_tensors_device.new_tokens
        next_drafts = new_tensors_device.next_draft_tokens
        previous = (
            new_tokens,
            new_tokens.stride(0),
            new_tokens.stride(1),
            next_drafts,
            next_drafts.stride(0),
            next_drafts.stride(1),
            new_tensors_device.new_tokens_lens,
        )
    mp = mp_glue is not None
    # GLUE: the single-program refresh; MP_GLUE: one program per request beside the staging program.
    glue = engram is not None and not mp
    mixed = joined is not None
    assert not mixed or (not from_host and rows is None and not glue)
    assert (prompt_lens_cuda is None or from_host or mixed) and (
        not num_seeds or (from_host and glue)
    )
    if engram is not None:
        assert hook_positions is not None and static_input_ids is not None and (mp or num_rows == b)
        history = engram.history
        glue_args = (
            hook_positions,
            gather_ids if mp else engram.rows,
            engram.lookup,
            history,
            history.shape[1],
            engram.lookup.shape[0] - 1,
            engram.pad_id,
            engram.dead,
            engram.multipliers,
            engram.moduli,
            engram.hashes,
            engram.hashes.shape[1],
            num_seeds,
        )
        glue_constants = _glue_constants(
            engram.n_head, engram.max_ngram, engram.multipliers.shape[0]
        )
    else:
        glue_args = (gather_ids, gather_ids, gather_ids, gather_ids, 1, 0, 0, 0)
        glue_args += (gather_ids, gather_ids, gather_ids, 0, 0)
        glue_constants = _glue_constants(1, 2, 1)
    if mp:
        mp_args = mp_glue
        grid = (1 + b + (1 if mp_glue[4] else 0),)
    else:
        mp_args = (0, 0, 1, -1, 0)
        grid = (1,)
    args = (
        *previous,
        input_ids,
        draft_tokens,
        prev_batch_idx,
        prev_pos_idx,
        prev_pos_offsets,
        prev_kv_offsets,
        positions,
        mrope_positions if has_mrope else positions,
        mrope_positions.stride(0) if has_mrope else 0,
        gather_ids,
        kv_lens_cuda if kv_lens_cuda is not None else gather_ids,
        prompt_lens_cuda if prompt_lens_cuda is not None else gather_ids,
        static_input_ids if static_input_ids is not None else gather_ids,
        static_position_ids if static_position_ids is not None else gather_ids,
        static_position_ids.stride(0) if (static_position_ids is not None and has_mrope) else 0,
        rng_slab,
        req_seeds_out,
        req_offsets_out,
        seeds_out,
        offsets_out,
        rng_span,
        b,
        num_rows,
        joined or 0,
        *glue_args,
        *mp_args,
    )
    constants = dict(
        T=t,
        D=d,
        HAS_MROPE=has_mrope,
        HAS_KV=kv_lens_cuda is not None,
        HAS_PROMPT=prompt_lens_cuda is not None,
        HAS_STATIC=static_input_ids is not None,
        HAS_RNG=has_rng,
        GLUE=glue,
        FROM_HOST=from_host,
        BY_ROW=rows is not None,
        MIXED=mixed,
        BLOCK=block,
        **glue_constants,
        MP_GLUE=mp,
        T_BLOCK=triton.next_power_of_2(t),
        L_BLOCK=triton.next_power_of_2(max(1, mp_args[2])),
        # Tiles of 32 rows or more run faster on eight warps.
        num_warps=8 if block >= 32 else 4,
    )
    if packed is not None:
        writer, words, header_and_slab, upload = packed
        if writer.write(words, args, (gather_ids, slab)):
            if upload is not None:
                # Ordered after the host's writes only: the ring's slab events keep the device slab's
                # previous reader ahead of the copy.
                destination, stream, count = upload
                with torch.cuda.stream(stream):
                    destination[:count].copy_(header_and_slab[:count], non_blocking=True)
                    uploaded = torch.cuda.Event()
                    uploaded.record(stream)
                torch.cuda.current_stream().wait_event(uploaded)
                header_and_slab = destination
            _steady_decode_stage_packed_kernel[grid](header_and_slab, **constants)
            return True
    _steady_decode_stage_kernel[grid](slab, *args, **constants)
    return False


@dataclass
class SteadyMtpRecord:
    """Prepared state keyed by the recorded or most recently admitted batch.

    Request IDs and lengths include padding rows. Slots describe real requests only.
    """

    request_ids: list[int]
    slots: list[int]
    prompt_lengths: list[int]
    sequence_lengths: list[int]
    tokens_per_step: int  # T = runtime draft length + 1
    runtime_draft_len: int
    num_extra_kv_tokens: int
    use_full_generation_page_table: bool
    attn_metadata: AttentionMetadata
    spec_metadata: "SpecMetadata"
    # Whether attn_metadata.prepare_steady_decode_step replaces its prepare() (and the slab carries the
    # KV lengths).
    attn_steady: bool
    # The CUDA graph's static input ids / positions the staging kernel writes, or None.
    static_ids: torch.Tensor | None
    static_pos: torch.Tensor | None
    # The CUDA graph padding rows after the requests (one dummy request, repeated), as recorded.
    padding_request: "LlmRequest | None" = None
    num_padding: int = 0
    padding_num_tokens: int = 0
    padding_positions: np.ndarray | None = None
    padding_num_cached: list[int] = field(default_factory=list)
    padding_kv_lens: np.ndarray | None = None
    # The requests' slots as a slab segment, and the KV length each adds to its cached tokens.
    slots_array: np.ndarray | None = None
    seq_lens_kv_array: np.ndarray | None = None
    # The preparer's _SteadyStepInputs of the recorded batch.
    step_inputs: "_SteadyStepInputs | None" = None
    # The Engram refresh its steady steps do in the staging launch (None: unknown yet, False: none).
    glue_plan: "DecodeRefreshPlan | bool | None" = None
    # MP glue: each sequence slot's Engram history row, the padding request's (-1: none), and whether they
    # must be read again from the provider before a step uses them (a full pass or the hook ran).
    slot_history_rows: np.ndarray | None = None
    padding_history_row: int = -1
    rows_dirty: bool = True
    # The requests of the rows before the padding, their prompt lengths, and each one's row by request id.
    requests: list = field(default_factory=list)
    request_prompt_lens: list[int] = field(default_factory=list)
    request_index: dict[int, int] = field(default_factory=dict)


class SteadyMtpPrepare:
    """Record, host slab ring and staging-kernel launch of the steady one-model MTP decode prepare.

    Owned by ``DecoderInputPreparer``, which decides when a full pass is recorded.

    Args:
        max_batch_size: The engine's maximum number of requests per step.
        max_num_tokens: The engine's maximum number of tokens per step.
        max_tokens_per_step: Tokens per request at the maximum draft length.
        use_mrope: Whether the model reads the [3, 1, N] mrope positions.
        has_static_inputs: Whether decode steps replay CUDA graphs (to compile the kernel variant
            that also writes their static inputs).
        stage_rng: Whether the staging kernel also writes the step's Philox state.
        graph_runner: The CUDA graph runner whose Engram hook the staging launch may take over
            (with ``steady_decode_prepare``).
        steady_decode_prepare: The model's ``steady_decode_prepare`` opt-in: the loads-first staging
            kernel, which can also read the previous step's output rows.
    """

    # With stage_rng: Philox offsets between a request's consecutive rows, and the pinned ring of the step's Philox
    # state (fenced by the slab events); 0 / empty otherwise.
    rng_span: int = 0
    host_rng_slabs: tuple[torch.Tensor, ...] = ()
    host_rng_views: tuple[np.ndarray, ...] = ()

    def __init__(
        self,
        *,
        max_batch_size: int,
        max_num_tokens: int,
        max_tokens_per_step: int,
        use_mrope: bool,
        has_static_inputs: bool,
        stage_rng: bool = False,
        graph_runner: "CUDAGraphRunner | None" = None,
        steady_decode_prepare: bool = False,
    ) -> None:
        self.record: SteadyMtpRecord | None = None
        self.use_mrope = use_mrope
        self.steady_decode_prepare = steady_decode_prepare
        # Steps where requests left or joined the recorded batch are staged too (turns_over).
        self.turnover_enabled = os.environ.get("TLLM_STEADY_MTP_TURNOVER", "1") != "0"
        max_requests = max(1, int(max_batch_size))
        # One staging-kernel BLOCK for every batch size of this engine, and its variant compiled now.
        self.block: int | None = None
        self.glue_runner: "CUDAGraphRunner | None" = None
        self.glue_provider: "EngramHashProvider | None" = None
        # The refresh runs as one program per request (attention DP, or more tokens than one program covers).
        self.mp_glue = False
        # turns_over's survivors (batch, joined, their recorded rows) for the turnover of the same batch.
        self._turnover_scan: "tuple[list[LlmRequest], int, list[int]] | None" = None
        self._mp_plan: "SteadyGluePlan | None" = None
        if max_tokens_per_step >= 2:
            self.block = triton.next_power_of_2(max_requests * max_tokens_per_step)
            if (
                steady_decode_prepare
                and graph_runner is not None
                and has_static_inputs
                and not use_mrope
            ):
                hook = graph_runner.fusible_engram_hook
                if hook is not None:
                    from ..modules.engram.engram import DECODE_REFRESH_MAX_ROWS

                    # One program refreshes a batch the block (the engine's maximum batch and draft
                    # width) covers; attention DP and larger blocks take one program per request.
                    mp = (
                        graph_runner.config.enable_attention_dp
                        or self.block > DECODE_REFRESH_MAX_ROWS
                    )
                    if not mp or os.environ.get("TLLM_STEADY_MTP_ENGRAM_GLUE", "1") != "0":
                        self.glue_runner, self.glue_provider = graph_runner, hook.provider
                        self.mp_glue = mp
                    else:
                        logger.info(
                            "Engram refresh uses the replay hook: TLLM_STEADY_MTP_ENGRAM_GLUE=0 turns off "
                            "its one-program-per-request form (staging block %d, fused refresh limit %d, "
                            "attention DP %s)",
                            self.block,
                            DECODE_REFRESH_MAX_ROWS,
                            graph_runner.config.enable_attention_dp,
                        )
        # The joining requests' seed cells carry four words each.
        seed_words = 0
        if self.glue_provider is not None:
            seed_words = 4 * max_requests * (self.glue_provider.config.max_ngram_size - 1)
        self.slab_capacity = _staging_words(max_requests, int(max_num_tokens)) + seed_words
        # With pinned memory the kernel reads the host slab through its device mapping (no H2D copy); otherwise
        # the slab goes through a device copy.
        self.zero_copy = prefer_pinned()
        # A loads-first launch from a zero-copy slab reads its arguments from int64 words in front of the slab
        # (TLLM_STEADY_MTP_PACKED_ARGS=0: from its argument list).
        self.packed_args = (
            steady_decode_prepare
            and self.zero_copy
            and os.environ.get("TLLM_STEADY_MTP_PACKED_ARGS", "1") != "0"
        )
        header = 2 * _DECODE_HEADER if self.packed_args else 0
        self.host_headed_slabs = [
            torch.zeros(header + self.slab_capacity, dtype=torch.int32, pin_memory=self.zero_copy)
            for _ in range(_RING)
        ]
        self.host_slabs = [slab[header:] for slab in self.host_headed_slabs]
        self.host_views = [slab.numpy() for slab in self.host_slabs]
        self.host_headers = [
            slab[:header].view(torch.int64).numpy() for slab in self.host_headed_slabs
        ]
        # TRTLLM_STEADY_SLAB_UPLOAD (read once per instance): one device slab per ring slot.
        self.upload_slabs = None
        if self.packed_args and os.environ.get(_SLAB_UPLOAD_ENV, "0") == "1":
            self.upload_slabs = [
                torch.zeros(header + self.slab_capacity, dtype=torch.int32, device="cuda")
                for _ in range(_RING)
            ]
            logger.info(
                f"[steady glue] {_SLAB_UPLOAD_ENV}=1: the staging launch reads a device copy of its slab"
            )
        self.stage_header = _DecodeStageHeader()
        # Packed and argument launches of the staging kernel.
        self.staging_launches = [0, 0]
        self.slab_events: list[torch.cuda.Event | None] = [None] * _RING
        self.device_slab = (
            None
            if self.zero_copy
            else torch.zeros(self.slab_capacity, dtype=torch.int32, device="cuda")
        )
        self.ring_pos = 0
        # With stage_rng the step's Philox state rides in a second pinned ring (int64, fenced by the same
        # events). Zero-copy only: the device-copy fallback has no mirror for this ring.
        if stage_rng and self.zero_copy and max_tokens_per_step >= 2:
            from ..speculative.interface import _RNG_SLOT_SPAN

            self.rng_span = int(_RNG_SLOT_SPAN)
            self.host_rng_slabs = tuple(
                torch.zeros(2 * max_requests, dtype=torch.int64, pin_memory=self.zero_copy)
                for _ in range(_RING)
            )
            self.host_rng_views = tuple(slab.numpy() for slab in self.host_rng_slabs)
        if self.block is not None:
            self._warm_stage_kernel(max_tokens_per_step, has_static_inputs)

    def _warm_stage_kernel(self, t: int, has_static_inputs: bool) -> None:
        """Compile the staging kernel variants the steady steps launch (same constexprs,
        unspecialized ints and alignments) with B = 0 launches, which write nothing."""
        if torch.cuda.is_current_stream_capturing():
            return
        dummy = torch.zeros(1, dtype=torch.int32, device="cuda")
        rng_variants = [{}]
        if self.rng_span:
            dummy64 = torch.zeros(1, dtype=torch.int64, device="cuda")
            rng_variants.append(
                dict(
                    rng_slab=dummy64,
                    rng_buffers=(dummy64, dummy64, dummy64, dummy64),
                    rng_span=self.rng_span,
                )
            )
        previous = types.SimpleNamespace(
            new_tokens=dummy.view(1, 1, 1),
            next_draft_tokens=dummy.view(1, 1),
            new_tokens_lens=dummy,
        )
        buffers = dict(
            input_ids=dummy,
            draft_tokens=dummy,
            prev_batch_idx=dummy,
            prev_pos_idx=dummy,
            prev_pos_offsets=dummy,
            prev_kv_offsets=dummy,
            positions=dummy,
            gather_ids=dummy,
            kv_lens_cuda=dummy,
            block=self.block,
        )
        static = dict(
            mrope_positions=dummy.view(1, 1, 1) if self.use_mrope else None,
            static_input_ids=dummy if has_static_inputs else None,
            static_position_ids=(
                (dummy.view(1, 1, 1) if self.use_mrope else dummy.view(1, 1))
                if has_static_inputs
                else None
            ),
        )
        if not self.steady_decode_prepare:
            for rng_kwargs in rng_variants:
                stage_steady_inputs(dummy, 0, t, previous, **buffers, **static, **rng_kwargs)
            return
        engram = mp_glue = None
        if self.glue_provider is not None:
            config = self.glue_provider.config
            dummy64 = torch.zeros((1, 1, 1), dtype=torch.long, device="cuda")
            layers = len(config.layer_ids)
            engram = types.SimpleNamespace(
                rows=dummy64.view(1),
                lookup=dummy64.view(1),
                history=dummy.view(1, 1),
                multipliers=torch.zeros(
                    (layers, config.max_ngram_size), dtype=torch.long, device="cuda"
                ),
                moduli=torch.ones(
                    (layers, config.max_ngram_size - 1, config.n_head_per_ngram),
                    dtype=torch.long,
                    device="cuda",
                ),
                hashes=dummy64,
                pad_id=0,
                dead=0,
                n_head=config.n_head_per_ngram,
                max_ngram=config.max_ngram_size,
            )
            if self.mp_glue:
                mp_glue = (0, 0, config.max_ngram_size - 1, -1, 0)
        rows = StepOutputRows(
            next_new_tokens=dummy.view(1, 1),
            new_tokens_lens=dummy,
            next_draft_tokens=dummy.view(1, 1),
            slots=(),
        )
        launches = [None]
        if self.packed_args:
            # Slot 0's words, read before the next warm-up launch rewrites them.
            launches.append(
                (self.stage_header, self.host_headers[0], self.host_headed_slabs[0], None)
            )
        for packed in launches:
            for from_host, by_row, joined in (
                (False, None, None),
                (False, rows, None),
                (True, None, None),
                (False, None, 0),
            ):
                variant = dict(
                    loads_first=True,
                    from_host=from_host,
                    prompt_lens_cuda=dummy if from_host or joined is not None else None,
                    rows=by_row,
                    joined=joined,
                    packed=packed,
                )
                for rng_kwargs in rng_variants:
                    # A turnover takes the refresh only as one program per request.
                    if engram is not None and (mp_glue is not None or joined is None):
                        stage_steady_inputs(
                            dummy,
                            0,
                            t,
                            previous,
                            **buffers,
                            **variant,
                            mrope_positions=None,
                            static_input_ids=dummy,
                            static_position_ids=dummy.view(1, 1),
                            hook_positions=dummy,
                            engram=engram,
                            mp_glue=mp_glue,
                            **rng_kwargs,
                        )
                        if packed is not None:
                            torch.cuda.current_stream().synchronize()
                    stage_steady_inputs(
                        dummy, 0, t, previous, **buffers, **static, **variant, **rng_kwargs
                    )
                    if packed is not None:
                        torch.cuda.current_stream().synchronize()

    def rng_rows(self) -> int | None:
        """Logits rows per request when this stager writes the step's Philox state (``stage_rng``),
        else None. The caller hands it to ``SpecMetadata`` before populating the sampling parameters."""
        if not self.rng_span or self.record is None:
            return None
        return self.record.tokens_per_step

    def invalidate(self) -> None:
        """Drop the record (every full pass does, before it may record again)."""
        self.record = None
        self._turnover_scan = None

    def record_batch(
        self,
        *,
        requests: list["LlmRequest"],
        prompt_lengths: list[int],
        sequence_lengths: list[int],
        tokens_per_step: int,
        runtime_draft_len: int,
        num_extra_kv_tokens: int,
        use_full_generation_page_table: bool,
        attn_metadata: AttentionMetadata,
        spec_metadata: "SpecMetadata",
        static_tensors: dict[str, torch.Tensor] | None,
        num_padding: int = 0,
        step_inputs: "_SteadyStepInputs | None" = None,
    ) -> None:
        """Record a full pass that prepared ``requests``, all verifying their previous device drafts
        (or all without a previous step on the device) but the last ``num_padding`` padding rows.

        The caller has checked the batch-level conditions (see ``DecoderInputPreparer._record_steady_mtp``).
        """
        b = len(requests)
        num_real = b - num_padding
        n_tokens = b * tokens_per_step
        if _staging_words(b, n_tokens) > self.slab_capacity or any(
            request.is_dummy or request.py_multimodal_data is not None
            for request in requests[:num_real]
        ):
            return
        attn_steady = (
            isinstance(attn_metadata, TrtllmAttentionMetadata)
            and attn_metadata.supports_steady_decode_step
            and attn_metadata.num_seqs == b
        )
        static_ids = static_pos = None
        static = static_tensors or {}
        if (
            "input_ids" in static
            and "position_ids" in static
            and static["input_ids"].shape[0] >= n_tokens
            and static["position_ids"].shape[-1] >= n_tokens
            and static["position_ids"].dim() == (3 if self.use_mrope else 2)
            and static["input_ids"].dtype == torch.int32
            and static["position_ids"].dtype == torch.int32
        ):
            static_ids, static_pos = static["input_ids"], static["position_ids"]
        if attn_steady:
            # The first steady step skips the block-offset copy this pass made when nothing changed.
            attn_metadata.key_prepared_block_offsets()
        seq_lens_kv = np.asarray(attn_metadata.seq_lens_kv[:b].tolist(), dtype=np.int64)
        padding = requests[num_real] if num_padding else None
        padding_num_tokens = 0
        padding_positions = padding_kv_lens = None
        padding_num_cached = []
        if padding is not None:
            # A padding row has no previous step: positions from its last token, cache before it.
            padding_num_tokens = padding.max_beam_num_tokens
            past_seen = padding_num_tokens - 1
            padding_positions = np.tile(
                np.arange(past_seen, past_seen + tokens_per_step, dtype=np.int32), num_padding
            )
            cached = past_seen - padding.py_num_compressed_tokens
            padding_num_cached = [cached] * num_padding
            padding_kv_lens = cached + seq_lens_kv[num_real:]
        slots = [request.py_seq_slot for request in requests[:num_real]]
        real_requests = requests[:num_real]
        self.record = SteadyMtpRecord(
            request_ids=[request.py_request_id for request in requests],
            slots=slots,
            prompt_lengths=list(prompt_lengths),
            sequence_lengths=list(sequence_lengths),
            tokens_per_step=tokens_per_step,
            runtime_draft_len=runtime_draft_len,
            num_extra_kv_tokens=num_extra_kv_tokens,
            use_full_generation_page_table=use_full_generation_page_table,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            attn_steady=attn_steady,
            static_ids=static_ids,
            static_pos=static_pos,
            padding_request=padding,
            num_padding=num_padding,
            padding_num_tokens=padding_num_tokens,
            padding_positions=padding_positions,
            padding_num_cached=padding_num_cached,
            padding_kv_lens=padding_kv_lens,
            slots_array=np.asarray(slots, dtype=np.int32),
            seq_lens_kv_array=seq_lens_kv[:num_real],
            step_inputs=step_inputs,
            requests=real_requests,
            request_prompt_lens=[request.py_prompt_len for request in real_requests],
            request_index={request.py_request_id: k for k, request in enumerate(real_requests)},
        )

    def matches(
        self,
        requests: list["LlmRequest"],
        attn_metadata: AttentionMetadata,
        spec_metadata: "SpecMetadata | None",
        new_tensors_device: Any,
        runtime_draft_len: int,
    ) -> bool:
        """Whether the generation-only batch ``requests`` is the recorded one, one step later."""
        rec = self.record
        if (
            rec is None
            or attn_metadata is not rec.attn_metadata
            or spec_metadata is not rec.spec_metadata
            or not attn_metadata.is_cuda_graph
            or runtime_draft_len != rec.runtime_draft_len
            or not isinstance(new_tensors_device, SampleStateTensorsSpec)
            or new_tensors_device.next_draft_tokens is None
            or new_tensors_device.new_tokens_lens is None
            or len(requests) != len(rec.request_ids)
            or not self._padding_matches(requests)
        ):
            return False
        # zip stops after the requests: rec.requests has no padding rows. A recorded request was a real
        # text request with this slot; only its last-step row and its one-hot need can change since.
        return all(
            request is recorded
            and request.py_batch_idx == slot
            and not request.py_needs_onehot_draft_probs
            for request, recorded, slot in zip(requests, rec.requests, rec.slots)
        )

    def admits(
        self,
        requests: list["LlmRequest"],
        attn_metadata: AttentionMetadata,
        spec_metadata: "SpecMetadata | None",
        runtime_draft_len: int,
    ) -> bool:
        """Whether the generation-only batch ``requests`` joins on the recorded metadata and padding rows:
        each request's first step on this worker (no batch index yet) with every draft slot filled."""
        rec = self.record
        if (
            rec is None
            or attn_metadata is not rec.attn_metadata
            or spec_metadata is not rec.spec_metadata
            or not attn_metadata.is_cuda_graph
            or runtime_draft_len != rec.runtime_draft_len
            or len(requests) != len(rec.request_ids)
            or not self._padding_matches(requests)
        ):
            return False
        num_drafts = rec.tokens_per_step - 1
        return all(
            request.py_batch_idx is None
            and request.py_seq_slot is not None
            and get_draft_token_length(request) == num_drafts
            and self.request_qualifies(request)
            for request in requests[: len(rec.slots)]
        )

    def admit(self, requests: list["LlmRequest"]) -> None:
        """Make the record describe ``requests``, which join on it (``admits``) this step."""
        rec = self.record
        real_requests = requests[: len(rec.slots)]
        rec.request_ids = [request.py_request_id for request in requests]
        rec.slots = [request.py_seq_slot for request in real_requests]
        rec.slots_array = np.asarray(rec.slots, dtype=np.int32)
        rec.prompt_lengths = [request.py_prompt_len for request in requests]
        rec.requests = real_requests
        rec.request_prompt_lens = rec.prompt_lengths[: len(real_requests)]
        rec.request_index = {request.py_request_id: k for k, request in enumerate(real_requests)}
        rec.glue_plan = None

    def turns_over(
        self,
        requests: list["LlmRequest"],
        attn_metadata: AttentionMetadata,
        spec_metadata: "SpecMetadata | None",
        new_tensors_device: Any,
        runtime_draft_len: int,
    ) -> int | None:
        """The number of joining requests when ``requests`` is the recorded batch after some left and new
        ones joined in front with every draft slot filled, on the recorded metadata; else None."""
        self._turnover_scan = None
        rec = self.record
        if (
            not self.turnover_enabled
            or rec is None
            or attn_metadata is not rec.attn_metadata
            or spec_metadata is not rec.spec_metadata
            or not attn_metadata.is_cuda_graph
            or runtime_draft_len != rec.runtime_draft_len
            or not isinstance(new_tensors_device, SampleStateTensorsSpec)
            or new_tensors_device.next_draft_tokens is None
            or new_tensors_device.new_tokens_lens is None
            or len(requests) != len(rec.request_ids)
        ):
            return None
        num_real = len(requests)
        padding = rec.padding_request
        if padding is not None:
            while num_real and requests[num_real - 1] is padding:
                num_real -= 1
            if padding.max_beam_num_tokens != rec.padding_num_tokens:
                return None
        num_drafts = rec.tokens_per_step - 1
        joined = 0
        while joined < num_real and requests[joined].py_batch_idx is None:
            request = requests[joined]
            if (
                request.py_seq_slot is None
                or get_draft_token_length(request) != num_drafts
                or not self.request_qualifies(request)
            ):
                return None
            joined += 1
        if num_real == 0:
            return None
        # Survivors, in any order: recorded requests that ran the last step on their recorded slot.
        index, recorded, slots = rec.request_index, rec.requests, rec.slots
        rows = []
        for request in requests[joined:num_real]:
            row = index.get(request.py_request_id)
            if (
                row is None
                or recorded[row] is not request
                or request.py_batch_idx != slots[row]
                or request.py_needs_onehot_draft_probs
            ):
                return None
            rows.append(row)
        self._turnover_scan = (requests, joined, rows)
        return joined

    def turnover(self, requests: list["LlmRequest"], joined: int) -> None:
        """Make the record describe ``requests``, which ``turns_over`` accepted with ``joined``
        joining requests this step."""
        rec = self.record
        padding = rec.padding_request
        num_real = len(requests)
        while padding is not None and num_real and requests[num_real - 1] is padding:
            num_real -= 1
        scan, self._turnover_scan = self._turnover_scan, None
        joiners = requests[:joined]
        if scan is not None and scan[0] is requests and scan[1] == joined:
            # Survivors' fields from their recorded rows, in this batch's order.
            rows = scan[2]
            real_ids = [request.py_request_id for request in joiners] + [
                rec.request_ids[row] for row in rows
            ]
            slots = [request.py_seq_slot for request in joiners] + [rec.slots[row] for row in rows]
            prompts = [request.py_prompt_len for request in joiners] + [
                rec.request_prompt_lens[row] for row in rows
            ]
        else:
            real_ids = [request.py_request_id for request in requests[:num_real]]
            slots = [request.py_seq_slot for request in requests[:num_real]]
            prompts = [request.py_prompt_len for request in requests[:num_real]]
        padding_rows = len(requests) - num_real
        rec.requests = requests[:num_real]
        rec.request_prompt_lens = prompts
        rec.request_index = {rid: k for k, rid in enumerate(real_ids)}
        rec.request_ids = real_ids + (
            [padding.py_request_id] * padding_rows if padding_rows else []
        )
        rec.slots = slots
        rec.slots_array = np.asarray(slots, dtype=np.int32)
        rec.prompt_lengths = prompts + (
            [padding.py_prompt_len] * padding_rows if padding_rows else []
        )
        # Every recorded row adds the same KV length (one step of tokens).
        seq_len_kv = int(rec.seq_lens_kv_array[0])
        rec.seq_lens_kv_array = np.full(num_real, seq_len_kv, dtype=np.int64)
        num_padding = len(requests) - num_real
        if num_padding != rec.num_padding:
            t = rec.tokens_per_step
            past_seen = rec.padding_num_tokens - 1
            cached = past_seen - padding.py_num_compressed_tokens if num_padding else 0
            rec.num_padding = num_padding
            rec.padding_positions = np.tile(
                np.arange(past_seen, past_seen + t, dtype=np.int32), num_padding
            )
            rec.padding_num_cached = [cached] * num_padding
            rec.padding_kv_lens = np.full(num_padding, cached + seq_len_kv, dtype=np.int64)
        rec.glue_plan = None

    def _padding_matches(self, requests: list["LlmRequest"]) -> bool:
        """Whether the rows after the requests are the recorded CUDA graph padding rows."""
        rec = self.record
        if not rec.num_padding:
            return True
        padding = rec.padding_request
        return padding.max_beam_num_tokens == rec.padding_num_tokens and all(
            request is padding for request in requests[len(rec.slots) :]
        )

    @staticmethod
    def request_qualifies(request: "LlmRequest") -> bool:
        """Whether a request's step can be staged: a real, text-only request that needs no one-hot draft
        probabilities this step."""
        return (
            not request.is_dummy
            and request.py_multimodal_data is None
            and not request.py_needs_onehot_draft_probs
        )

    def _next_slab(self) -> int:
        k = self.ring_pos
        self.ring_pos = (k + 1) % _RING
        event = self.slab_events[k]
        if event is not None and not event.query():
            # The kernel launched from this slot _RING steps ago has not run yet; with the
            # overlap loop's per-step sync this does not happen, but never overwrite it early.
            event.synchronize()
        return k

    def _glue_plan(self, rec: SteadyMtpRecord, num_tokens: int) -> "DecodeRefreshPlan | None":
        """The Engram refresh the staging launch does in place of the replay's hook, or None."""
        provider = self.glue_provider
        plan = rec.glue_plan
        if plan is False or provider is None or not self._glue_applies(rec, num_tokens):
            return None
        if plan is not None and provider.decode_refresh_plan_current(plan):
            return plan
        plan = provider.decode_refresh_plan(
            rec.request_ids,
            rec.attn_metadata.seq_lens,
            num_tokens,
            getattr(rec.attn_metadata.kv_cache_manager, "max_seq_len", None),
        )
        # Looked up once per record: a batch the refresh did not record takes the hook every step.
        rec.glue_plan = plan if plan is not None else False
        return plan

    def _glue_applies(self, rec: SteadyMtpRecord, num_tokens: int) -> bool:
        """Whether the replay's only hook is the provider's refresh of the recorded batch."""
        assert self.glue_runner is not None
        hook = self.glue_runner.fusible_engram_hook
        return (
            rec.num_padding == 0
            and rec.static_ids is not None
            and hook is not None
            and hook.provider is self.glue_provider
            and rec.attn_metadata.num_tokens == num_tokens
        )

    def _admission_plan(
        self, rec: SteadyMtpRecord, num_tokens: int, free_words: int
    ) -> "tuple[DecodeRefreshPlan, list[int], tuple[list[int], list[int], list[int], list[bool]]] | None":
        """The Engram refresh of joining requests (with their history rows and seed cells) that the
        staging launch does in place of the replay's hook, or None."""
        if self.glue_provider is None or not self._glue_applies(rec, num_tokens):
            return None
        return self.glue_provider.admission_refresh_plan(
            rec.request_ids,
            rec.attn_metadata.seq_lens,
            num_tokens,
            getattr(rec.attn_metadata.kv_cache_manager, "max_seq_len", None),
            min(self.block, (free_words - len(rec.slots)) // 4),
        )

    def stage(
        self,
        requests: list["LlmRequest"],
        new_tensors_device: Any,
        buffers: Any,
        attn_metadata: AttentionMetadata,
        rng_state: tuple[list[int], list[int]] | None = None,
        rng_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        from_host: bool = False,
        copy_host_positions: bool = False,
        joined: int | None = None,
    ) -> tuple[list[int], list[int], int, np.ndarray | None, bool]:
        """Write this step's device inputs (one slab write, one kernel launch).

        Args:
            requests: The matched generation requests, padding rows included.
            new_tensors_device: The previous step's device sampler tensors.
            buffers: The preparer's DecoderInputBuffers.
            attn_metadata: The recorded attention metadata.
            rng_state: What ``SpecMetadata.populate_sampling_params_for_one_model`` returns (each request's Philox
                seed and offset-window base, in batch order), or None. Written only when this stager has the Philox
                ring.
            rng_buffers: ``SpecMetadata``'s (request_seeds, request_offsets, seeds, offsets).
            from_host: The requests joined this step (``admit``): their last token and drafts come
                from the host, and nothing past their last token is cached.
            copy_host_positions: Return a copy of the positions for host-side metadata.
            joined: A turnover step (``turnover``): its first ``joined`` requests join as with
                ``from_host``, the others verify their previous drafts.

        Returns:
            The per-row cached-token counts (``KVCacheParams.num_cached_tokens_per_seq``) and KV
            lengths (without the extra spec tokens), the number of tokens staged in the CUDA graph's
            static inputs (0: none), the host positions when requested, and whether the launch did
            the hooks' work.
        """
        rec = self.record
        b = len(rec.slots)
        num_rows = len(requests)
        t = rec.tokens_per_step
        n = num_rows * t
        k = self._next_slab()
        view = self.host_views[k]
        past_seen = np.fromiter(
            (request.max_beam_num_tokens for request in requests[:b]), dtype=np.int64, count=b
        )
        past_seen -= 1
        view[:b] = rec.slots_array
        positions = view[b : b + n]
        np.add(
            past_seen[:, None],
            np.arange(t, dtype=np.int64),
            out=positions[: b * t].reshape(b, t),
            casting="unsafe",
        )
        # A verifying request's KV length assumes all its drafts accepted; the kernel corrects it. Steady
        # steps never run with history-managing KV compression, so no row has compressed tokens.
        num_cached_real = past_seen if from_host else past_seen + t
        if joined:
            num_cached_real[:joined] -= t
        kv_lens_real = num_cached_real + rec.seq_lens_kv_array
        if rec.num_padding:
            positions[b * t :] = rec.padding_positions
        used = b + n
        if rec.attn_steady:
            view[used : used + b] = kv_lens_real
            if rec.num_padding:
                view[used + b : used + num_rows] = rec.padding_kv_lens
            used += num_rows
        prompt_staged = (from_host or joined is not None) and rec.attn_steady
        plan, num_seeds = None, 0
        if joined is not None:
            if joined:
                tokens = view[used : used + joined * t].reshape(joined, t)
                tokens[:, 0] = [request.get_last_tokens(0) for request in requests[:joined]]
                tokens[:, 1:] = [request.py_draft_tokens for request in requests[:joined]]
                used += joined * t
            if prompt_staged:
                view[used : used + num_rows] = rec.prompt_lengths
                used += num_rows
        elif from_host:
            tokens = view[used : used + b * t].reshape(b, t)
            tokens[:, 0] = [request.get_last_tokens(0) for request in requests[:b]]
            tokens[:, 1:] = [request.py_draft_tokens for request in requests[:b]]
            used += b * t
            if prompt_staged:
                view[used : used + num_rows] = rec.prompt_lengths
                used += num_rows
            admission = (
                None if self.mp_glue else self._admission_plan(rec, n, self.slab_capacity - used)
            )
            if admission is not None:
                plan, rows, cells = admission
                num_seeds = len(cells[0])
                view[used : used + b] = rows
                used += b
                for values in cells:
                    view[used : used + num_seeds] = values
                    used += num_seeds
        elif not self.mp_glue:
            plan = self._glue_plan(rec, n)
        mp_args = None
        if self.mp_glue:
            mp = self._mp_glue_step(rec, n, from_host, joined, view, used)
            if mp is not None:
                plan, mp_args, used = mp
        assert used <= self.slab_capacity
        host_positions = positions.copy() if copy_host_positions else None
        if self.zero_copy:
            slab = self.host_slabs[k]
        else:
            self.device_slab[:used].copy_(self.host_slabs[k][:used], non_blocking=True)
            slab = self.device_slab
        rng_kwargs = {}
        if rng_state is not None and self.rng_span:
            seeds, offsets = rng_state
            assert len(seeds) == num_rows and len(offsets) == num_rows and rng_buffers is not None
            rng_view = self.host_rng_views[k]
            rng_view[:num_rows] = seeds
            rng_view[num_rows : 2 * num_rows] = offsets
            rng_kwargs = dict(
                rng_slab=self.host_rng_slabs[k], rng_buffers=rng_buffers, rng_span=self.rng_span
            )
        upload = None
        if self.upload_slabs is not None:
            device_slab = self.upload_slabs[k]
            upload = (
                device_slab,
                private_stream(device_slab.device.index, "steady_slab_upload"),
                2 * _DECODE_HEADER + used,
            )

        stores_ready = getattr(new_tensors_device, "stores_ready", None)
        rows = None
        if self.steady_decode_prepare and not from_host and joined is None:
            rows = self._previous_rows(new_tensors_device, rec, t)
        if stores_ready is not None and rows is None and not from_host:
            # The kernel reads the stores, which the sampler's side stream updates.
            current_cuda_stream().wait_event(stores_ready)
        packed = stage_steady_inputs(
            slab,
            b,
            t,
            new_tensors_device,
            input_ids=buffers.input_ids_cuda,
            draft_tokens=buffers.draft_tokens_cuda,
            prev_batch_idx=buffers.previous_batch_indices_cuda,
            prev_pos_idx=buffers.previous_pos_indices_cuda,
            prev_pos_offsets=buffers.previous_pos_id_offsets_cuda,
            prev_kv_offsets=buffers.previous_kv_lens_offsets_cuda,
            positions=buffers.position_ids_cuda,
            mrope_positions=buffers.mrope_position_ids_cuda if self.use_mrope else None,
            gather_ids=buffers.gather_ids_cuda,
            kv_lens_cuda=attn_metadata.kv_lens_cuda if rec.attn_steady else None,
            static_input_ids=rec.static_ids,
            static_position_ids=rec.static_pos,
            block=self.block,
            **rng_kwargs,
            loads_first=self.steady_decode_prepare,
            num_rows=num_rows,
            hook_positions=None if plan is None else self.glue_runner.pre_replay_hook_positions(n),
            engram=plan,
            from_host=from_host,
            prompt_lens_cuda=attn_metadata.prompt_lens_cuda if prompt_staged else None,
            num_seeds=num_seeds,
            rows=rows,
            joined=joined,
            mp_glue=mp_args,
            packed=(
                (self.stage_header, self.host_headers[k], self.host_headed_slabs[k], upload)
                if self.packed_args
                else None
            ),
        )
        launches = self.staging_launches
        launches[0 if packed else 1] += 1
        if launches[0] + launches[1] in (1, _STAGING_LOG_EVERY) or not (
            (launches[0] + launches[1]) % (100 * _STAGING_LOG_EVERY)
        ):
            logger.info(f"[steady staging] launches: packed {launches[0]}, argument {launches[1]}")
        if plan is not None:
            self.glue_provider.adopt_decode_refresh(plan)
            if mp_args is None:
                rec.glue_plan = plan
        # The host slots (and the Philox slot) may be rewritten once their reader (the copy, or the kernel
        # itself) has run.
        event = self.slab_events[k]
        if event is None:
            event = self.slab_events[k] = torch.cuda.Event()
        event.record(current_cuda_stream())
        if stores_ready is not None and (rows is not None or from_host):
            # The replay overwrites the outputs the side stream's store update reads.
            current_cuda_stream().wait_event(stores_ready)
        num_cached = num_cached_real.tolist()
        kv_lens = kv_lens_real.tolist()
        if rec.num_padding:
            num_cached += rec.padding_num_cached
            kv_lens += rec.padding_kv_lens.tolist()
        staged = n if rec.static_ids is not None else 0
        return num_cached, kv_lens, staged, host_positions, plan is not None

    @staticmethod
    def _slot_rows(rec: SteadyMtpRecord, slots: np.ndarray) -> np.ndarray:
        """The record's slot -> history row map, grown to cover ``slots`` (new entries -1)."""
        rows = rec.slot_history_rows
        need = int(slots.max()) + 1 if slots.size else 0
        if rows is None or rows.size < need:
            grown = np.full(
                max(need, 2 * (rows.size if rows is not None else 0)), -1, dtype=np.int64
            )
            if rows is not None:
                grown[: rows.size] = rows
            rows = rec.slot_history_rows = grown
        return rows

    def _mp_glue_step(
        self,
        rec: SteadyMtpRecord,
        n: int,
        from_host: bool,
        joined: int | None,
        view: np.ndarray,
        used: int,
    ) -> "tuple[SteadyGluePlan, tuple[int, int, int, int, int], int] | None":
        """The multi-program refresh of this step: (plan, launch arguments, slab words used), or None when
        the replay's hook does it. Every check precedes the joining requests' row reservation."""
        provider = self.glue_provider
        attn = rec.attn_metadata
        hook = self.glue_runner.fusible_engram_hook
        max_seq_len = getattr(attn.kv_cache_manager, "max_seq_len", None)
        b = len(rec.slots)
        j = b if from_host else (joined or 0)
        ids = rec.request_ids
        lookback = provider.config.max_ngram_size - 1
        plan = None
        if (
            rec.static_ids is not None
            and hook is not None
            and hook.provider is provider
            and attn.num_tokens == n
            and used + b + 3 * lookback * j <= self.slab_capacity
        ):
            plan = self._mp_plan
            if (
                plan is None
                or plan.hashes.shape[1] != n
                or not provider.steady_glue_plan_current(plan)
            ):
                plan = self._mp_plan = provider.steady_glue_plan(
                    n, max_seq_len, rec.static_ids.device
                )
        if plan is None or not provider.joining_seeds_ready(rec.request_index, ids[:j]):
            rec.rows_dirty = True
            return None
        slots = rec.slots_array
        rows = self._slot_rows(rec, slots)
        # Only a rebuilt map or joining rows can leave a staying row unset.
        changed = rec.rows_dirty or j > 0
        if rec.rows_dirty:
            # Rows the replay's hook reserved since the record (or a fallback step) was taken.
            staying = provider.history_rows(ids[j:b])
            padding = rec.padding_request
            padding_row = -1 if padding is None else provider.history_row(padding.py_request_id)
            if staying is None:
                return None
            staying = np.asarray(staying, dtype=np.int64)
            if staying.size and (
                np.unique(staying).size != staying.size
                or (staying == padding_row).any()
                or staying.max() >= plan.history.shape[0]
            ):
                return None
            rows[slots[j:]] = staying
            rec.padding_history_row = padding_row
        if (rec.num_padding and not 0 <= rec.padding_history_row < plan.history.shape[0]) or (
            changed and j < b and (rows[slots[j:]] < 0).any()
        ):
            rec.rows_dirty = True
            return None
        # From here on the step does the refresh: reserve the joining rows and take their seeds.
        cells = ()
        if j:
            joining_rows, cells = provider.take_joining_rows(
                ids[:j], max_seq_len, rec.static_ids.device
            )
            rows[slots[:j]] = joining_rows
            if not provider.steady_glue_plan_current(plan):
                # The reservation grew the history.
                plan = self._mp_plan = provider.steady_glue_plan(
                    n, max_seq_len, rec.static_ids.device
                )
                assert plan is not None, "a row reservation left the Engram history unusable"
        rec.rows_dirty = False
        rows_off = used
        view[used : used + b] = rows[slots]
        used += b
        seeds_off = used
        seeds = view[used : used + 3 * lookback * j].reshape(j, lookback, 3)
        seeds.fill(-1)
        for row, request_cells in enumerate(cells):
            if request_cells:
                seeds[row, : len(request_cells)] = request_cells
        used += 3 * lookback * j
        padding_row = rec.padding_history_row if rec.num_padding else -1
        return plan, (rows_off, seeds_off, lookback, padding_row, rec.num_padding), used

    @staticmethod
    def _previous_rows(
        new_tensors_device: Any, rec: SteadyMtpRecord, t: int
    ) -> "StepOutputRows | None":
        """The previous step's output rows when they are this batch's requests in order and wide
        enough for the kernel (the stores hold the same values then), else None."""
        rows = getattr(new_tensors_device, "rows", None)
        b = len(rec.slots)
        if (
            rows is None
            or rows.slots[:b] != tuple(rec.slots)
            or rows.next_new_tokens.shape[1] < t
            or rows.next_draft_tokens.shape[1] < t - 1
        ):
            return None
        return rows

    def prepare_attention(
        self, attn_metadata: AttentionMetadata, kv_lens: list[int], admitted: bool = False
    ) -> None:
        """The attention metadata's prepare() of a staged step (``admitted``: one that ``admit``
        re-keyed the record for, whose prompt lengths changed)."""
        if self.record.attn_steady:
            attn_metadata.prepare_steady_decode_step(
                kv_lens, self.record.prompt_lengths if admitted else None
            )
        else:
            attn_metadata.prepare()
