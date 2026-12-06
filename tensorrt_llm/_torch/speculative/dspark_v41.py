# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embedded DSpark over the CSA2 manager's explicit draft layers."""

import contextlib
from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from tensorrt_llm._utils import get_sm_version, prefer_pinned
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX, ReusePolicy

from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from ..modules.multi_stream_utils import (
    do_multi_stream,
    dspark_stage_event,
    dspark_stage_stream,
    private_stream,
    wait_dspark_stage,
)
from ..pyexecutor import device_copy
from .dspark import DSparkSpecMetadata, DSv4DSparkWorker, _backfills_main_kv
from .dspark_v41_ring import RingFill, ring_entries
from .dspark_v41_tables import RING_ENTRY_WORDS, PageTableStage


def _record_stream(tensors, stream) -> None:
    """Mark every tensor in the nested tuple ``tensors`` as used on ``stream``."""
    for item in tensors:
        if isinstance(item, torch.Tensor):
            item.record_stream(stream)
        elif isinstance(item, tuple):
            _record_stream(item, stream)


def mirror_windows_from_pages(rings, slots, pools, tables, ends, valid):
    """Copy each slot's ``valid`` rows before position ``ends[slot]`` from its pages into its ring.

    ``pools``: each stage's ``[pages, page_size, head_dim]`` view; ``tables``/``ends``/``valid``: per
    slot. Ring row ``r`` holds the latest position ``= r mod 128``.
    """
    window, page_size = rings.shape[2], pools[0].shape[1]
    end = ends[slots].unsqueeze(1)
    positions = end - 1 - (end - 1 - torch.arange(window, device=rings.device)).remainder(window)
    keep = (positions >= end - valid[slots].unsqueeze(1)) & (positions >= 0)
    columns = (positions.clamp(min=0) // page_size).clamp(max=tables.shape[1] - 1)
    pages = torch.where(keep, tables[slots.unsqueeze(1), columns].long(), 0)
    # Unmapped (BAD_PAGE_INDEX) columns give zero rows, as in the one-launch ring fill.
    keep &= pages >= 0
    pages = pages.clamp(min=0)
    rows = positions.clamp(min=0) % page_size
    for stage, pool in enumerate(pools):
        rings[slots, stage] = torch.where(keep.unsqueeze(-1), pool[pages, rows], 0)

if TYPE_CHECKING:
    from ..attention.backends.interface import AttentionMetadata
    from ..models.modeling_dspark_v41 import DSv41DSparkForCausalLM
    from ..pyexecutor.resource_manager import ResourceManager


class DSparkCopySite(device_copy.CopySiteEnum):
    PAGE_TABLE_OFFSETS = ("dspark.page_table_offsets", device_copy.Direction.H2D)
    PAGE_TABLE_ENTRIES = ("dspark.page_table_entries", device_copy.Direction.H2D)
    REQUEST_SLOTS = ("dspark.request_slots", device_copy.Direction.H2D)
    ROW_TOKEN_CAPACITIES = ("dspark.row_token_capacities", device_copy.Direction.H2D)


class DSv41DSparkWorker(DSv4DSparkWorker):
    """Seed and consume embedded draft KV owned by the CSA2 cache manager."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._context_kv_only = False
        self._draft_kv_manager = None
        self._draft_kv_buffers = ()
        self._draft_layer_ids = ()
        self._draft_block_tables = None
        self._draft_managed_block_tables = None
        self._draft_fallback_block_tables = None
        self._draft_slot_block_tables = None
        self._draft_table_storage = None
        self._draft_capacities = None
        self._draft_reuse_policy = None
        self._slot_upload = None
        self._capacity_upload = None
        self._host_slots = None
        self._host_capacities = None
        self._draft_page_versions = {}
        self._draft_page_indices = {}
        self._draft_prepared_batch = None
        # (pool, page-index scale, view stride) per distinct draft pool.
        self._draft_page_pools = None
        self._managed_residency = {}
        self._chunking_ids: set[int] = set()
        # A suspended context can retain its draft pages after releasing its GPU slot.
        self._private_context_history = {}
        self._page_stage = None
        # An SM107 decode worker stages a steady step's draft tables on a side stream (_launch_page_stage); the
        # done event of the projection fork that waited for it.
        self._stage_side = get_sm_version() == 107
        self._stage_fork_done = None
        # A stage that also runs the ring fill: _prepare_page_tables stages the tables, _sync_page_mirror
        # adds the ring entries and launches (host row, table words, count, flags, slots, capacities,
        # each updated slot's table-entry [offset, length)).
        self._pending_stage = None
        self._ring_fill = None
        # New slots' (position, valid length), written by the ring fill of _sync_page_mirror.
        self._slot_fills = {}
        self._draft_metadata_host_buffers = []
        # The slots and capacities the device tables hold once the last prepare's uploads land.
        self._uploaded_slots = None
        self._uploaded_capacities = None
        self._table_slots = None
        self._draft_updates_device = None
        self._draft_indices_device = None
        self._draft_rings = None
        self._draft_ring_tables = None
        self._ring_table_slots = None
        self._ring_pending = set()
        # (spec_metadata, main_x, kv) of a step whose verified rows' pages were written before the
        # acceptance (_backfill_before_accept).
        self._paged_ahead = None

    def _allocate_context_storage(self, rows: int, stages: int, window: int, head_dim: int) -> None:
        return None

    def _can_backfill_main_kv(self, draft_model) -> bool:
        if not self._draft_kv_buffers:
            return False
        if self.mapping.enable_attention_dp:
            return super()._can_backfill_main_kv(draft_model)
        return draft_model.dspark_model._tp_attention_ready

    def _fused_accept(
        self, logits, attn_metadata, spec_metadata, vocab_sharded=False, prepare=None
    ):
        if prepare is not None:
            self._backfill_before_accept(spec_metadata, attn_metadata, prepare[0])
        return super()._fused_accept(
            logits, attn_metadata, spec_metadata, vocab_sharded=vocab_sharded, prepare=prepare
        )

    def _backfill_before_accept(self, spec_metadata, attn_metadata, position_ids) -> None:
        """Write the pages of every verified row on the projection's side stream before the
        acceptance advances the slots; the acceptance then only mirrors the accepted rows into the
        rings (``first_stage_after_accept``). Rows past the new end are never read and the next
        step overwrites them."""
        self._paged_ahead = None
        fork = self._prep_fork
        if (
            fork is None
            or fork[0] is not spec_metadata
            or self._draft_rings is None
            or attn_metadata.num_contexts != 0
            or attn_metadata.num_ctx_tokens != 0
            or not do_multi_stream()
        ):
            return
        _, gens, width, main_x, kv, _ = fork
        draft_model = self._prep_fork_model[0]
        if (
            kv.shape[1] != width
            or gens != 1
            or not draft_model.dspark_model.fused_page_writes()
            or not draft_model.first_stage_after_accept_ready(
                gens, self._draft_kv_buffers, self._draft_rings
            )
        ):
            return
        from .dspark_backfill_inputs import verify_frames

        self._join_prep_fork()
        main = torch.cuda.current_stream()
        # The fork's stream already follows the step's inputs (a side-stream stage of the tables is waited for
        # below); the slots advance only after the join.
        side = private_stream(kv.device.index, "dspark_prep_fork")
        slots = self._batch_to_slot[:gens]
        tables = self._draft_block_tables[:gens]
        capacities = self._draft_capacities[:gens]
        with torch.cuda.stream(side):
            if self._stage_side:
                wait_dspark_stage()
            frames, valid = verify_frames(
                slots,
                self._ctx_len,
                self._position_initialized,
                position_ids.reshape(-1),
                0,
                width,
                self._scratch_slot,
                self._position_cap,
            )
            draft_model.write_context_pages(
                None, frames, valid, self._draft_kv_buffers, tables, capacities, kv=kv
            )
            written = torch.cuda.Event()
            written.record(side)
        main.wait_event(written)
        _record_stream((slots, tables, capacities, kv, position_ids, frames, valid), side)
        self._paged_ahead = (spec_metadata, main_x, kv)

    def _backfill_writes_main_kv(self) -> bool:
        """The draft pages take the bonus rows' main-KV frames from the forked back-fill."""
        return _backfills_main_kv()

    def before_verify_head(self, attn_metadata, spec_metadata) -> None:
        """Under attention DP, project every verified row for the draft's back-fill on a side stream
        while the target's verify head runs (after the target's last MoE layer, so the fork never
        shares SMs with a MegaMoE kernel). The acceptance's back-fill then takes the result
        (``_take_prep_fork``) instead of projecting after it."""
        if not self._prep_fork_model or not do_multi_stream() or attn_metadata.num_contexts != 0:
            return
        draft_model = self._prep_fork_model[0]
        num_gens = spec_metadata.num_generations
        width = spec_metadata.runtime_draft_len + 1
        num_tokens = num_gens * width
        if (
            num_gens == 0
            or width <= 1
            or width != self.max_draft_len + 1
            or spec_metadata.is_ragged_verify
            or spec_metadata.request_ids is None
            or len(spec_metadata.request_ids) != num_gens
        ):
            return
        captured = spec_metadata.get_hidden_states(num_tokens)
        if captured is None or not draft_model.forks_backfill_dp(captured):
            return
        self._join_prep_fork()
        main = torch.cuda.current_stream()
        side = private_stream(captured.device.index, "dspark_prep_fork")
        side.wait_stream(main)
        with torch.cuda.stream(side):
            if self._stage_side:
                # The back-fill reads the side-staged draft tables after joining this projection.
                wait_dspark_stage()
            rows = torch.arange(num_tokens, device=captured.device).view(num_gens, width)
            all_rows = self._backfill_writes_main_kv()
            main_x, kv = draft_model.project_backfill_rows(
                captured, rows, all_rows=all_rows, in_order=all_rows
            )
            done = torch.cuda.Event()
            done.record(side)
        captured.record_stream(side)
        self._prep_fork = (spec_metadata, num_gens, width, main_x, kv, done)
        self._stage_fork_done = done if self._stage_side else None

    def prepare_managed_draft_cache(
        self,
        draft_model: "DSv41DSparkForCausalLM",
        spec_metadata: DSparkSpecMetadata | None,
        attn_metadata: "AttentionMetadata",
        resource_manager: "ResourceManager",
    ) -> None:
        """Bind the draft cache and publish page tables for this target step.

        Args:
            draft_model: Embedded drafter that reads the managed pages.
            spec_metadata: Current step's requests and capture state.
            attn_metadata: Target metadata defining the context and generation rows.
            resource_manager: Resolver for the target's KV cache manager.
        """
        if spec_metadata is None:
            return
        self._context_kv_only = draft_model.context_kv_only
        if draft_model.is_dspark_context_worker:
            # Confidence calibration and verification planning belong to GEN.
            self.return_confidence = False
        self._lazy_init(draft_model, spec_metadata, attn_metadata)
        if self._stage_side and not torch.cuda.is_current_stream_capturing():
            # A captured forward can only wait on an event that exists.
            dspark_stage_event()
        manager = self.get_draft_kv_cache_manager(resource_manager)
        if manager is None:
            raise ValueError("V4.1 DSpark requires explicit draft layers in its KV cache manager")
        if manager is not self._draft_kv_manager:
            layers = manager.draft_layer_ids
            if len(layers) != draft_model.num_stages:
                raise ValueError("DSpark stage count does not match the manager's draft layers")
            specs = [manager.get_layer_cache_spec(layer) for layer in layers]
            if any(
                spec.num_kv_heads != 1
                or spec.kv_factor != 1
                or spec.head_dim != int(draft_model._attn_params["head_dim"])
                or spec.sliding_window_size != self._win + 1
                for spec in specs
            ):
                raise ValueError("V4.1 DSpark draft storage does not match the checkpoint")
            shape = (self._batch_to_slot.shape[0], manager.max_blocks_per_seq)
            managed_table = manager.draft_page_table()
            if managed_table is None or managed_table.shape[0] < shape[0]:
                raise ValueError("The manager's draft page table does not cover the worker batch")
            # Decode workers also keep each draft window in a per-slot 128-row ring (slots x
            # stages x 128 KB) so attention reads whole 64-row tiles across page boundaries.
            rings = (
                not self._context_kv_only
                and manager.tokens_per_block == self._win == 128
                and draft_model.dspark_model.fused_page_writes()
            )
            self._prewarm_draft_pages(draft_model, manager, rings)
            # An allocation failure can be retried during warmup. A partial
            # bind must not be reused, including when switching back to another manager.
            self._draft_kv_manager = None
            self._draft_layer_ids = layers
            self._draft_reuse_policy = specs[0].reuse_policy
            self._draft_kv_buffers = tuple(
                manager.get_buffers(layer, kv_layout="HND") for layer in layers
            )
            slots = self._ctx_len.numel()
            self._draft_table_storage = torch.full(
                (slots + shape[0], shape[1]),
                BAD_PAGE_INDEX,
                dtype=torch.int32,
                device=self._ctx_len.device,
            )
            self._draft_slot_block_tables = self._draft_table_storage[:slots]
            self._draft_fallback_block_tables = self._draft_table_storage[slots:]
            self._draft_block_tables = self._draft_fallback_block_tables
            self._draft_managed_block_tables = managed_table[: shape[0]]
            self._draft_capacities = torch.zeros(
                shape[0], dtype=torch.long, device=self._ctx_len.device
            )
            self._slot_upload = device_copy.DeviceCopyBuffer(
                self._batch_to_slot, site=DSparkCopySite.REQUEST_SLOTS, pin_memory=prefer_pinned()
            )
            self._capacity_upload = device_copy.DeviceCopyBuffer(
                self._draft_capacities,
                site=DSparkCopySite.ROW_TOKEN_CAPACITIES,
                pin_memory=prefer_pinned(),
            )
            self._host_slots = torch.empty(shape[0], dtype=torch.long, device="cpu")
            self._host_capacities = torch.empty_like(self._host_slots)
            self._page_stage = self._pending_stage = None
            self._draft_page_versions.clear()
            self._draft_page_indices.clear()
            self._draft_page_pools = None
            self._draft_prepared_batch = None
            self._managed_residency.clear()
            self._chunking_ids.clear()
            self._private_context_history.clear()
            self._uploaded_slots = self._uploaded_capacities = None
            self._table_slots = None
            self._draft_rings = self._draft_ring_tables = self._ring_table_slots = None
            self._ring_pending = set()
            self._ring_fill = None
            self._slot_fills = {}
            if rings:
                self._draft_rings = torch.zeros(
                    (self._ctx_len.numel(), len(layers), self._win, specs[0].head_dim),
                    dtype=torch.bfloat16,
                    device=self._ctx_len.device,
                )
                self._draft_ring_tables = torch.full_like(
                    self._draft_block_tables, self._scratch_slot
                )
                self._ring_fill = RingFill.create(self._draft_rings, self._draft_kv_buffers)
            ring = None
            if self._ring_fill is not None:
                ring = (
                    self._ring_fill,
                    self._draft_rings,
                    self._draft_ring_tables,
                    self._ctx_len,
                    self._valid_len,
                    self._position_initialized,
                )
            # Staged entries address the slot rows and, written directly, the fallback rows.
            self._page_stage = PageTableStage.create(
                self._draft_table_storage,
                self._batch_to_slot,
                self._draft_capacities,
                self._draft_fallback_block_tables,
                ring,
            )
            if self._stage_side and self._page_stage is not None:
                # The staged row's copy does not wait for the previous step.
                self._page_stage.upload_early()
            self._draft_kv_manager = manager
        spec_metadata._dspark_worker = self
        self._prepare_page_tables(
            spec_metadata.request_ids,
            attn_metadata.num_contexts,
            paused_in_place_ids=getattr(spec_metadata, "paused_in_place_ids", frozenset()),
            context_chunking_ids=spec_metadata.context_chunking_ids,
        )
        self._sync_page_mirror(spec_metadata.request_ids, attn_metadata.num_contexts)

    def _prewarm_draft_pages(self, draft_model, manager, rings: bool = False) -> None:
        params = draft_model._attn_params
        if (
            not IS_CUTLASS_DSL_AVAILABLE
            or int(params["head_dim"]) != 512
            or int(params["rope_head_dim"]) != 64
        ):
            return
        from ..custom_ops.dspark_attention_custom_op import warmup_paged_dspark

        heads = set()
        tp_heads = set()
        if not self._context_kv_only and self._win == 128:
            inner = draft_model.dspark_model
            heads.add(int(params["n_heads"]))
            if inner._tp_attention_ready:
                tp_heads.update(stage.self_attn.num_heads_tp for stage in inner.mtp_layers)
        warmup_paged_dspark(
            self._ctx_len.device,
            manager.tokens_per_block,
            draft_model.num_stages,
            float(params["eps"]),
            self.max_draft_len,
            heads | tp_heads,
            tp_heads=tp_heads,
            mirror=rings,
        )

    def _draft_pools(self):
        """(pool, page-index scale, view stride) of each distinct draft pool, first layer's scale."""
        if self._draft_page_pools is None:
            manager = self._draft_kv_manager
            pools = {}
            for layer in self._draft_layer_ids:
                pool = manager.layer_to_pool_mapping_dict[manager.layer_offsets[layer]]
                if pool not in pools:
                    scale = manager.get_layer_page_index_scale(layer)
                    pools[pool] = (pool, scale, manager._get_cache_view_page_stride(scale, 1))
            self._draft_page_pools = tuple(pools.values())
        return self._draft_page_pools

    def _page_indices(self, cache, is_context: bool) -> tuple[int, tuple[int, ...]]:
        manager = self._draft_kv_manager
        first = max(0, cache.history_length - self._win) // manager.tokens_per_block
        count = cache.num_blocks
        if count > manager.max_blocks_per_seq:
            raise ValueError("DSpark page table exceeds its allocated width")
        tables = []
        for pool, scale, stride in self._draft_pools():
            indices = [*map(int, cache.get_base_page_indices(pool)[first:count])]
            if not indices or indices.count(BAD_PAGE_INDEX) == len(indices):
                raise ValueError("DSpark request has no writable draft pages")
            if not is_context and BAD_PAGE_INDEX in indices:
                raise ValueError("DSpark generation is missing retained draft KV pages")
            tables.append(
                tuple(indices)
                if scale == stride
                else tuple(
                    BAD_PAGE_INDEX if index == BAD_PAGE_INDEX else index * scale // stride
                    for index in indices
                )
            )
        if any(table != tables[0] for table in tables[1:]):
            raise ValueError("DSpark stages require identical page-table geometry")
        return first, tables[0]

    def _prepare_page_tables(
        self,
        request_ids: list[int],
        num_contexts: int,
        *,
        paused_in_place_ids: frozenset[int] = frozenset(),
        context_chunking_ids: frozenset[int] = frozenset(),
    ) -> None:
        if len(request_ids) > self._batch_to_slot.shape[0]:
            raise ValueError("DSpark batch exceeds the allocated page-table rows")
        if self._pending_stage is not None:
            raise RuntimeError(
                "the previous DSpark page-table launch never ran (_sync_page_mirror)"
            )
        manager = self._draft_kv_manager
        private = self._draft_reuse_policy == ReusePolicy.PRIVATE
        native = private and not num_contexts
        managed = native and manager.draft_page_table_prepared(request_ids)
        # CTX keeps a snapshot: its encoder/decoder passes can prepare inner
        # batches after this call. GEN's single target pass publishes its draft
        # table directly, including the stable address captured by each graph.
        table = self._draft_managed_block_tables if native else self._draft_fallback_block_tables
        if self._draft_block_tables is not table:
            self._draft_block_tables = table
            self._table_slots = None
        batch_state = manager.page_table_conversion_state() if managed else None
        batch_snapshot = (
            (batch_state, tuple(request_ids), paused_in_place_ids)
            if batch_state is not None
            else None
        )
        previous_batch = self._draft_prepared_batch
        if (
            batch_snapshot is not None
            and previous_batch is not None
            and (previous_batch[0] is batch_state and previous_batch[1:] == batch_snapshot[1:])
            and (
                self._slot_upload.host_values is not None
                and self._capacity_upload.host_values is not None
                if self._page_stage is None
                else self._uploaded_slots is not None and self._uploaded_capacities is not None
            )
            and not device_copy.CHECK_MODE
        ):
            return
        self._draft_prepared_batch = None
        versioned_window = private and not num_contexts and manager.tokens_per_block == self._win
        real_rows = [
            row
            for row, rid in enumerate(request_ids)
            if rid != 0
            and rid < self._graph_dummy_id_floor
            and rid in manager.kv_cache_map
            and manager.kv_cache_map[rid].is_active
        ]
        real_ids = {request_ids[row] for row in real_rows}
        # An absent context can still be between chunks on a resident cache.
        # Finished contexts release their slot even while their pages are pinned for transfer.
        retained = {
            rid
            for rid in self._chunking_ids - real_ids
            if (cache := manager.kv_cache_map.get(rid)) is not None
            and cache.is_active
            and self._managed_residency.get(rid) is cache
        }
        released = self._req_to_slot.keys() - real_ids - paused_in_place_ids - retained
        for rid in released:
            self._free_slots.append(self._req_to_slot.pop(rid))
            self._managed_residency.pop(rid, None)
        self._chunking_ids.difference_update(released | real_ids)
        self._chunking_ids.update(context_chunking_ids & real_ids)
        history = self._private_context_history
        for rid, (cache, _) in tuple(history.items()):
            if manager.kv_cache_map.get(rid) is not cache:
                del history[rid]
        slots = [self._scratch_slot] * len(request_ids)
        updates = []
        page_records = []
        residency_records = []
        ring_pending_slots = []

        def stage_pages(slot, row, page_indices):
            old_indices = self._draft_page_indices.get(slot)
            if old_indices == page_indices:
                return
            first, indices = page_indices
            if old_indices is not None:
                # Clear retired columns before exposing the updated row.
                old_first, old_pages = old_indices
                old_end = old_first + len(old_pages)
                left_end = min(first, old_end)
                right_start = max(old_first, first + len(indices))
                if left_end > old_first:
                    updates.append(
                        (slot, row, old_first, (BAD_PAGE_INDEX,) * (left_end - old_first))
                    )
                if old_end > right_start:
                    updates.append(
                        (slot, row, right_start, (BAD_PAGE_INDEX,) * (old_end - right_start))
                    )
            updates.append((slot, row, first, indices))

        capacities = [0] * self._draft_capacities.shape[0]
        # Native capacity bounds addressing by the fixed table width. For real
        # GEN rows, the manager maps every page in the retained attention window.
        # Synthetic rows have zero capacity and no live context keys.
        native_capacity = table.shape[1] * manager.tokens_per_block if managed else 0
        # The ring fill writes a new slot's window state, so its clear is only needed without one.
        fused = self._ring_fill is not None
        new_slots = [] if fused else None
        for row in real_rows:
            rid = request_ids[row]
            cache = manager.kv_cache_map[rid]
            slot = self._req_to_slot.get(rid)
            if slot is None:
                slot = self._assign_slot(rid, reset=False, resets=new_slots)
            slots[row] = slot
            if managed:
                capacities[row] = native_capacity
            else:
                previous = self._draft_page_versions.get(slot)
                page_indices = self._draft_page_indices.get(slot)
                page_version = cache.page_storage_version
                # A page-sized window moves only at a history-block boundary,
                # which the native storage version tracks alongside page changes.
                if (
                    versioned_window
                    and previous is not None
                    and previous[0] is cache
                    and previous[1] == page_version
                    and previous[-1] is False
                ):
                    version = previous
                else:
                    first = max(0, cache.history_length - self._win) // manager.tokens_per_block
                    version = (cache, page_version, first, cache.num_blocks, row < num_contexts)
                if previous != version:
                    page_indices = self._page_indices(cache, row < num_contexts)
                    stage_pages(slot, row, page_indices)
                    page_records.append((slot, version, page_indices))
                first, indices = page_indices
                capacities[row] = (first + len(indices)) * manager.tokens_per_block
            if self._managed_residency.get(rid) is not cache:
                if managed:
                    # Validate a new/resumed cache once. Later page changes are
                    # published by the same native batch conversion as target KV.
                    page_indices = self._page_indices(cache, False)
                    if self._draft_rings is not None:
                        # The ring fill reads the window from the slot's own table.
                        stage_pages(slot, row, page_indices)
                        page_records.append((slot, None, page_indices))
                position = cache.history_length
                length = min(position, self._win)
                if row < num_contexts and self._draft_reuse_policy == ReusePolicy.PRIVATE:
                    length = history.get(rid, (cache, 0))[1]
                if fused:
                    self._slot_fills[slot] = (position, length, row < num_contexts)
                else:
                    self._ctx_len[slot].fill_(position)
                    self._valid_len[slot].fill_(length)
                    self._position_initialized[slot].fill_(row < num_contexts)
                residency_records.append((rid, cache))
                ring_pending_slots.append(slot)
        for slot in new_slots or ():
            if slot not in self._slot_fills or self._kv_windows is not None:
                self._clear_slot(slot)
        # Generation preparation resets scratch state inside the graph before
        # consuming it. Context seeding still needs the eager reset.
        if num_contexts or not private:
            self._ctx_len[self._scratch_slot].zero_()
            self._valid_len[self._scratch_slot].zero_()
        slot_values = tuple(slots)
        if managed:
            self._table_slots = None
        gather_table = not managed and (native or self._table_slots != slot_values)
        direct = private and not native and self._table_slots == slot_values
        if self._page_stage is not None:
            self._stage_tables(
                updates, slots, capacities, slot_values, native, managed, direct, gather_table
            )
            for slot, version, page_indices in page_records:
                if version is None:
                    self._draft_page_versions.pop(slot, None)
                else:
                    self._draft_page_versions[slot] = version
                self._draft_page_indices[slot] = page_indices
            self._managed_residency.update(residency_records)
            self._ring_pending.update(ring_pending_slots)
            self._draft_prepared_batch = batch_snapshot
            return
        host_slots = self._host_slots.numpy()
        host_slots.fill(self._scratch_slot)
        host_slots[: len(slots)] = slots
        self._host_capacities.numpy()[:] = capacities
        self._slot_upload.update(self._host_slots)
        self._capacity_upload.update(self._host_capacities)
        if managed:
            self._table_slots = None
        gather_table = not managed and (native or self._table_slots != slot_values)
        direct = private and not native and self._table_slots == slot_values
        self._uploaded_slots = slot_values
        count = sum(len(indices) for _, _, _, indices in updates) * (2 if direct else 1)
        if count:
            host = next(
                (item for item in self._draft_metadata_host_buffers if item["event"].query()), None
            )
            if host is None:
                host = {"event": torch.cuda.Event()}
                self._draft_metadata_host_buffers.append(host)
            for name, dtype in (("indices", torch.long), ("values", torch.int32)):
                if name not in host or host[name].numel() < count:
                    host[name] = torch.empty(count, dtype=dtype, pin_memory=prefer_pinned())
            width = self._draft_slot_block_tables.shape[1]
            destinations = host["indices"].numpy()
            values = host["values"].numpy()
            offset = 0
            for slot, row, first, indices in updates:
                end = offset + len(indices)
                begin = slot * width + first
                destinations[offset:end] = range(begin, begin + len(indices))
                values[offset:end] = indices
                offset = end
                if direct:
                    end = offset + len(indices)
                    begin = (self._ctx_len.numel() + row) * width + first
                    destinations[offset:end] = range(begin, begin + len(indices))
                    values[offset:end] = indices
                    offset = end
            if self._draft_updates_device is None or self._draft_updates_device.numel() < count:
                self._draft_updates_device, self._draft_indices_device = (
                    torch.empty(count, dtype=torch.int32, device=self._ctx_len.device),
                    torch.empty(count, dtype=torch.long, device=self._ctx_len.device),
                )
            indices_device = self._draft_indices_device[:count]
            values_device = self._draft_updates_device[:count]
            try:
                device_copy.copy(
                    DSparkCopySite.PAGE_TABLE_OFFSETS, indices_device, host["indices"][:count]
                )
                device_copy.copy(
                    DSparkCopySite.PAGE_TABLE_ENTRIES, values_device, host["values"][:count]
                )
                if device_copy.CHECK_MODE:
                    device_copy.expect_landed(DSparkCopySite.PAGE_TABLE_OFFSETS, indices_device)
                    device_copy.expect_landed(DSparkCopySite.PAGE_TABLE_ENTRIES, values_device)
                self._draft_table_storage.view(-1).index_copy_(0, indices_device, values_device)
            finally:
                host["event"].record()
        # These records describe the per-slot storage, even if the batch gather fails.
        for slot, version, page_indices in page_records:
            if version is None:
                self._draft_page_versions.pop(slot, None)
            else:
                self._draft_page_versions[slot] = version
            self._draft_page_indices[slot] = page_indices
        if not managed and not direct and (updates or gather_table):
            self._table_slots = None
            if device_copy.CHECK_MODE:
                device_copy.expect_landed(DSparkCopySite.REQUEST_SLOTS, self._batch_to_slot)
            with manager.overwrite_draft_page_table(table.shape[0]) if native else nullcontext():
                torch.index_select(self._draft_slot_block_tables, 0, self._batch_to_slot, out=table)
            if not native:
                self._table_slots = slot_values
        self._managed_residency.update(residency_records)
        self._ring_pending.update(ring_pending_slots)
        self._draft_prepared_batch = batch_snapshot

    def _stage_tables(
        self, updates, slots, capacities, slot_values, native, managed, direct, gather_table
    ) -> None:
        """The uploads of ``_prepare_page_tables`` through the page-table stage: one launch, which
        the ring fill of ``_sync_page_mirror`` joins when the stage fuses it. The launch refreshes
        the fallback rows; an unprepared native table is gathered after it."""
        capacity_values = tuple(capacities)
        slots_changed = self._uploaded_slots != slot_values
        capacities_changed = self._uploaded_capacities != capacity_values
        changed = bool(updates) or gather_table
        refresh = changed and not native and not direct
        native_gather = changed and native and not managed
        if not (updates or slots_changed or capacities_changed or refresh or native_gather):
            return
        host = self._page_row_buffer()
        fused = self._page_stage.fuses_ring and not native_gather
        reserve = RING_ENTRY_WORDS * self._batch_to_slot.numel() if fused else 0
        count, size, overlays = self._stage_page_tables(
            host, updates, direct, slots, capacities, slots_changed, capacities_changed, reserve
        )
        if fused:
            self._pending_stage = (
                host,
                size,
                count,
                slots_changed,
                capacities_changed,
                refresh,
                slot_values,
                capacity_values,
                overlays,
            )
            return
        if self._page_stage.fuses_ring:
            # The ring tables follow the slots in this launch; the ring entries launch on their own.
            if self._stage_side:
                wait_dspark_stage()
            self._page_stage.launch(
                host["staged"][:size],
                count,
                slots_changed,
                capacities_changed,
                refresh,
                size,
                0,
                self._position_cap,
            )
            if slots_changed:
                self._ring_table_slots = slot_values
        else:
            self._page_stage(
                host["staged"][:size], count, slots_changed, capacities_changed, refresh
            )
        self._tables_uploaded(
            host, slot_values, capacity_values, slots_changed, capacities_changed, refresh
        )
        if native_gather:
            self._table_slots = None
            with self._draft_kv_manager.overwrite_draft_page_table(
                self._draft_block_tables.shape[0]
            ):
                torch.index_select(
                    self._draft_slot_block_tables,
                    0,
                    self._batch_to_slot,
                    out=self._draft_block_tables,
                )

    def _page_row_buffer(self):
        """A host row whose last launch has finished."""
        host = next(
            (item for item in self._draft_metadata_host_buffers if item["event"].query()), None
        )
        if host is None:
            host = {"event": torch.cuda.Event()}
            self._draft_metadata_host_buffers.append(host)
        return host

    def _tables_uploaded(
        self, host, slot_values, capacity_values, slots_changed, capacities_changed, refresh
    ):
        """Record what the launch that read ``host`` wrote, and when the row is free again."""
        if slots_changed:
            self._uploaded_slots = slot_values
        if capacities_changed:
            self._uploaded_capacities = capacity_values
        if refresh:
            self._table_slots = slot_values
        host["event"].record()

    def _stage_page_tables(
        self, host, updates, direct, slots, capacities, slots_changed, capacities_changed, reserve
    ):
        """Write the changed entries (also into the fallback rows when ``direct``), slots and
        capacities to the pinned row with ``reserve`` more words after them; returns the entry
        count, the word count and, with a reserve, each updated slot's ``[offset, length)`` among
        the destinations."""
        rows = self._batch_to_slot.numel()
        width = self._draft_slot_block_tables.shape[1]
        fallback = self._ctx_len.numel()
        destinations = []
        values = []
        overlays = {} if reserve else None
        for slot, row, first, indices in updates:
            if reserve:
                overlays[slot] = (len(destinations), len(indices))
            begin = slot * width + first
            destinations += range(begin, begin + len(indices))
            values += indices
            if direct:
                begin = (fallback + row) * width + first
                destinations += range(begin, begin + len(indices))
                values += indices
        count = len(destinations)
        staged = destinations + values
        if slots_changed:
            staged += slots
            staged += [self._scratch_slot] * (rows - len(slots))
        if capacities_changed:
            staged += capacities
        size = len(staged)
        if "staged" not in host or host["staged"].numel() < size + reserve:
            host["staged"] = torch.empty(
                size + reserve, dtype=torch.long, pin_memory=prefer_pinned()
            )
        host["staged"].numpy()[:size] = staged
        return count, size, overlays

    def _sync_page_mirror(self, request_ids, num_contexts):
        """Point the ring tables at the current slots; fill the rings of generation requests that are
        new or ran a context chunk since their last generation step (one launch with the new slots'
        window state when the ring fill is fused)."""
        if self._page_stage is not None and self._page_stage.fuses_ring:
            self._launch_page_stage(request_ids, num_contexts)
            return
        if self._draft_rings is None:
            return
        if self._ring_table_slots != self._uploaded_slots:
            self._draft_ring_tables.copy_(
                self._batch_to_slot.unsqueeze(1).expand_as(self._draft_ring_tables)
            )
            self._ring_table_slots = self._uploaded_slots
        # Context chunks write pages only, so a request's ring is refilled at its next generation step
        # (a remote tail can run an eager context chunk between generation steps).
        self._ring_pending.update(
            slot
            for rid in request_ids[:num_contexts]
            if (slot := self._req_to_slot.get(rid)) is not None
        )
        slots = [
            self._req_to_slot[rid]
            for rid in request_ids[num_contexts:]
            if self._req_to_slot.get(rid) in self._ring_pending
        ]
        if self._ring_fill is not None:
            fills, self._slot_fills = self._slot_fills, {}
            if slots or fills:
                self._ring_pending.difference_update(slots)
                self._ring_fill(
                    self._draft_rings,
                    slots,
                    fills,
                    self._draft_slot_block_tables,
                    self._ctx_len,
                    self._valid_len,
                    self._position_initialized,
                    self._position_cap,
                )
            return
        if not slots:
            return
        self._ring_pending.difference_update(slots)
        # The generation step clamps its window end to the position cap; the fill must match it.
        ends = self._ctx_len
        if self._position_cap is not None:
            ends = ends.clamp(max=self._position_cap)
        mirror_windows_from_pages(
            self._draft_rings,
            torch.tensor(slots, dtype=torch.long, pin_memory=prefer_pinned()).to(
                self._draft_rings.device, non_blocking=True
            ),
            [pool[:, 0, 0] for pool in self._draft_kv_buffers],
            self._draft_slot_block_tables,
            ends,
            self._valid_len,
        )

    def _launch_page_stage(self, request_ids, num_contexts):
        """_sync_page_mirror with the ring fill in the stage's launch: one launch applies the staged
        tables (and the ring tables when the slots changed) and fills the rings."""
        pending, self._pending_stage = self._pending_stage, None
        # Context chunks write pages only, so a request's ring is refilled at its next generation step
        # (a remote tail can run an eager context chunk between generation steps).
        self._ring_pending.update(
            slot
            for rid in request_ids[:num_contexts]
            if (slot := self._req_to_slot.get(rid)) is not None
        )
        slots = []
        if self._ring_pending:
            slots = [
                self._req_to_slot[rid]
                for rid in request_ids[num_contexts:]
                if self._req_to_slot.get(rid) in self._ring_pending
            ]
        fills, self._slot_fills = self._slot_fills, {}
        entries = ()
        if slots or fills:
            self._ring_pending.difference_update(slots)
            entries = ring_entries(slots, fills)
        if pending is None:
            if not entries:
                return
            host = self._page_row_buffer()
            if "staged" not in host or host["staged"].numel() < RING_ENTRY_WORDS * len(entries):
                host["staged"] = torch.empty(
                    RING_ENTRY_WORDS * self._batch_to_slot.numel(),
                    dtype=torch.long,
                    pin_memory=prefer_pinned(),
                )
            size = count = 0
            slots_changed = capacities_changed = refresh = False
            overlays = {}
        else:
            host, size, count, slots_changed, capacities_changed, refresh = pending[:6]
            overlays = pending[8]
        words = []
        for entry in entries:
            words += entry
            words += overlays.get(entry[0], (0, 0))
        end = size + len(words)
        host["staged"].numpy()[size:end] = words
        # With _stage_side, a steady generation step (no slot change, no ring fill: the acceptance reads neither)
        # stages on a side stream that the drafter waits for at its back-fill; any other launch first waits for
        # the last side-stream stage.
        steady = num_contexts == 0 and not entries and not slots_changed
        side = dspark_stage_stream() if self._stage_side and steady else None
        if side is None and self._stage_side:
            wait_dspark_stage()
        with torch.cuda.stream(side) if side is not None else contextlib.nullcontext():
            self._page_stage.launch(
                host["staged"][:end],
                count,
                slots_changed,
                capacities_changed,
                refresh,
                size,
                len(entries),
                self._position_cap,
            )
            if pending is None:
                host["event"].record()
            else:
                self._tables_uploaded(
                    host, *pending[6:8], slots_changed, capacities_changed, refresh
                )
            if side is not None:
                dspark_stage_event().record()
        if pending is not None and slots_changed:
            self._ring_table_slots = self._uploaded_slots

    def _seed_context_windows(
        self,
        draft_model,
        spec_metadata: "DSparkSpecMetadata",
        attn_metadata,
        position_ids: torch.Tensor,
        total_target_tokens: int,
    ) -> None:
        """Seed context chunks using their absolute positions.

        A request can arrive in multiple prefill chunks; continuation chunks
        append to the same request's pages.
        """
        captured = spec_metadata.get_hidden_states(total_target_tokens)
        capture_lens = spec_metadata.context_capture_lens
        if capture_lens is not None and len(capture_lens) != attn_metadata.num_contexts:
            raise ValueError("DSpark capture lengths must match the context requests")
        flat_position_ids = position_ids.reshape(-1)
        private = self._draft_reuse_policy == ReusePolicy.PRIVATE
        manager = self._draft_kv_manager
        host_positions = None
        if not private and manager.enable_block_reuse and manager.enable_swa_scratch_reuse:
            # Context inputs have consecutive absolute positions. Use the host
            # copy to trim scratch blocks without synchronizing with the device.
            host_positions = spec_metadata.host_position_ids
        private_rows = []
        end = 0
        for i in range(attn_metadata.num_contexts):
            chunk_len = int(attn_metadata._seq_lens[i])
            capture_len = chunk_len if capture_lens is None else capture_lens[i]
            if not 0 <= capture_len <= chunk_len:
                raise ValueError("DSpark capture length must be a suffix of its context chunk")
            end += chunk_len
            if chunk_len == 0:
                continue
            rid = spec_metadata.request_ids[i]
            slot = self._req_to_slot.get(rid, self._scratch_slot)
            if slot == self._scratch_slot:
                continue
            if captured is None:
                raise RuntimeError(
                    "Embedded DSpark requires captured context to initialize KV history"
                )
            keep = min(self._win, capture_len)
            if private:
                if keep:
                    private_rows.append((i, end, keep))
                    continue
                if rid not in self._chunking_ids:
                    self._private_context_history.pop(rid, None)
            if keep:
                count = capture_len if manager.enable_block_reuse else keep
                if host_positions is not None:
                    first, pages = self._draft_page_indices[slot]
                    first += next(j for j, page in enumerate(pages) if page != BAD_PAGE_INDEX)
                    first_mapped_pos = first * manager.tokens_per_block
                    count = min(count, max(0, int(host_positions[end - 1]) + 1 - first_mapped_pos))
            else:
                count = 0
            if count:
                frames = (flat_position_ids[end - count : end].long() + 1).unsqueeze(0)
                draft_model.write_context_pages(
                    captured[end - count : end].unsqueeze(0),
                    frames,
                    torch.ones_like(frames, dtype=torch.bool),
                    self._draft_kv_buffers,
                    self._draft_block_tables[i : i + 1],
                    self._draft_capacities[i : i + 1],
                )
                self._valid_len[slot] = (self._valid_len[slot] + min(keep, count)).clamp(
                    max=self._win
                )
            self._ctx_len[slot] = flat_position_ids[end - 1] + 1

        # Group similar suffix lengths to limit padding. Each projection is
        # bounded by the work in eight full windows.
        private_rows.sort(key=lambda row: row[2], reverse=True)
        first = 0
        while first < len(private_rows):
            width = private_rows[first][2]
            last = first + 1
            while (
                last < min(first + 8 * self._win // width, len(private_rows))
                and 2 * private_rows[last][2] >= width
            ):
                last += 1
            rows = private_rows[first:last]
            batch_rows = len(rows)
            row_start, first_end, _ = rows[0]
            capture_start = first_end - width
            if all(
                row == row_start + j and keep == width and end == first_end + j * width
                for j, (row, end, keep) in enumerate(rows)
            ):
                capture = slice(capture_start, rows[-1][1])
                row_slice = slice(row_start, row_start + batch_rows)
                hidden = captured[capture].reshape(batch_rows, width, -1)
                frames = flat_position_ids[capture].long().reshape(batch_rows, width) + 1
                ends = frames[:, -1]
                mask = torch.ones_like(frames, dtype=torch.bool)
                tables = self._draft_block_tables[row_slice]
                capacities = self._draft_capacities[row_slice]
                slots = self._batch_to_slot[row_slice]
                num_valid = width
            else:
                hidden_rows, frame_rows, last_frames = [], [], []
                for _, end, keep in rows:
                    suffix = captured[end - keep : end]
                    positions = flat_position_ids[end - keep : end].long() + 1
                    last_frames.append(positions[-1])
                    if keep != width:
                        suffix = F.pad(suffix, (0, 0, 0, width - keep))
                        positions = F.pad(positions, (0, width - keep))
                    hidden_rows.append(suffix)
                    frame_rows.append(positions)
                hidden, frames, ends = map(torch.stack, (hidden_rows, frame_rows, last_frames))
                mask = frames != 0
                tables = torch.stack([self._draft_block_tables[row] for row, _, _ in rows])
                capacities = torch.stack([self._draft_capacities[row] for row, _, _ in rows])
                slots = torch.stack([self._batch_to_slot[row] for row, _, _ in rows])
                num_valid = mask.sum(dim=1)
            draft_model.write_context_pages(
                hidden, frames, mask, self._draft_kv_buffers, tables, capacities
            )
            self._ctx_len.index_copy_(0, slots, ends)
            valid_len = (self._valid_len.index_select(0, slots) + num_valid).clamp(max=self._win)
            self._valid_len.index_copy_(0, slots, valid_len)
            if getattr(self, '_chunking_ids', None) or getattr(self, '_private_context_history', None):
                for row, _, keep in rows:
                    rid = spec_metadata.request_ids[row]
                    if rid in self._chunking_ids:
                        cache = self._managed_residency[rid]
                        previous_len = self._private_context_history.get(rid, (cache, 0))[1]
                        self._private_context_history[rid] = (
                            cache,
                            min(self._win, previous_len + keep),
                        )
                    else:
                        self._private_context_history.pop(rid, None)
            first = last

    def _follow_target_step(
        self,
        draft_model,
        spec_metadata: "DSparkSpecMetadata",
        attn_metadata,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        position_ids: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        total_target_tokens: int,
    ) -> None:
        """Keep managed draft history current when this step proposes no drafts."""
        if self._context_kv_only:
            return
        captured = spec_metadata.get_hidden_states(total_target_tokens)
        if captured is None:
            raise RuntimeError(
                "DSpark generation requires captured target hidden states; "
                "check target_layer_ids and the target model's capture hooks."
            )
        slots = self._batch_to_slot[num_contexts:batch_size]
        base = attn_metadata.num_ctx_tokens + torch.arange(slots.shape[0], device=slots.device)
        _bonus, rows, start_pos, *_ = self._advance_ragged_generation_state(
            slots,
            accepted_tokens[num_contexts:batch_size],
            num_accepted_tokens[num_contexts:batch_size],
            position_ids.reshape(-1),
            base,
            captured.shape[0],
        )
        if self._stage_side:
            # This back-fill is the first reader of the side-staged draft tables.
            wait_dspark_stage()
        rings = self._draft_rings
        mirror = {} if rings is None else {"rings": rings, "slots": slots, "ends": start_pos}
        draft_model.write_context_pages(
            None,
            start_pos.unsqueeze(1),
            (slots != self._scratch_slot).unsqueeze(1),
            self._draft_kv_buffers,
            self._draft_block_tables[num_contexts:batch_size],
            self._draft_capacities[num_contexts:batch_size],
            main_x=draft_model.project_captured_rows(captured, rows.unsqueeze(1)),
            **mirror,
        )

    def _draft_gen_block_batched(
        self,
        draft_model,
        spec_metadata: "DSparkSpecMetadata",
        attn_metadata,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        total_target_tokens: int,
        position_ids: torch.Tensor,
        all_rank_num_tokens: list[int] | None = None,
        return_tokens: bool = False,
        prepared: tuple | None = None,
        next_tokens: bool = False,
    ) -> torch.Tensor | None:
        """CUDA-graph-safe batched gen draft (all gen requests in one forward).

        Free of host syncs and data-dependent shapes: per-request quantities
        (``nacc``, the bonus, ``main_hidden``, ``start_pos``, the multi-accept
        back-fill) are gathered as tensors, slots come from the host-built
        ``_batch_to_slot`` mirror, and the backbone runs once via
        ``DSv4DSparkDraftModel.forward_batched``. Returns the per-position corrected
        block logits ``[num_gens, K, vocab]`` (or ``None`` when there is nothing to
        draft); the worker feeds them to ``SpecWorkerBase.sample_draft_tokens``.
        With ``return_tokens``, returns the model's greedy ``[num_gens, K]``
        int32 proposals instead; the caller must first check sampler eligibility.
        Confidence truncation stays disabled — the full block is proposed. When
        enabled, fixed-shape confidence scores are stored separately for
        verification scheduling; they never truncate the proposal.
        ``prepared`` is ``_advance_generation_state``'s result when the acceptance launch ran it.
        """
        num_gens = batch_size - num_contexts
        if num_gens == 0:
            return None
        if self._context_kv_only:
            # Shared warmup includes synthetic decode batches on context workers.
            if return_tokens:
                return torch.zeros(
                    (num_gens, self.max_draft_len), dtype=torch.int32, device=accepted_tokens.device
                )
            return None
        captured = spec_metadata.get_hidden_states(total_target_tokens)
        if captured is None:
            raise RuntimeError(
                "DSpark generation requires captured target hidden states; "
                "check target_layer_ids and the target model's capture hooks."
            )
        gen_start = attn_metadata.num_ctx_tokens
        slots = self._batch_to_slot[num_contexts:batch_size]
        if prepared is None:
            prepared = self._advance_unprepared_generation_state(
                spec_metadata,
                slots,
                accepted_tokens[num_contexts:batch_size],
                num_accepted_tokens[num_contexts:batch_size],
                position_ids.reshape(-1),
                gen_start,
                captured.shape[0],
            )
        bonus, main_rows, start_pos, valid_len, interim_rows, interim_pos, interim_valid = prepared
        K = interim_rows.shape[1]
        tables = self._draft_block_tables[num_contexts:batch_size]
        capacities = self._draft_capacities[num_contexts:batch_size]
        paged_ahead, self._paged_ahead = self._paged_ahead, None
        if paged_ahead is not None and paged_ahead[0] is spec_metadata and num_contexts == 0:
            _, main_x, kv = paged_ahead
            after_accept = draft_model.first_stage_after_accept(
                bonus,
                start_pos,
                valid_len,
                num_accepted_tokens[num_contexts:batch_size],
                main_rows,
                slots,
                main_x.flatten(0, 1),
                tables,
                capacities,
                self._draft_kv_buffers,
                self._draft_rings,
                kv.shape[1],
            )
            if after_accept is not None:
                first_stage, bonus_x, main_kv = after_accept
                return self._draft_forward(
                    draft_model,
                    spec_metadata,
                    bonus,
                    start_pos,
                    slots,
                    valid_len,
                    tables,
                    capacities,
                    bonus_x,
                    main_kv,
                    first_stage,
                    num_contexts,
                    batch_size,
                    all_rank_num_tokens,
                    return_tokens,
                    next_tokens,
                )
            # The pages already hold every verified row; this rewrites the accepted ones and mirrors them.
            fork_rows = (main_x, kv)
        else:
            fork_rows = None
        first_stage = side = None
        if do_multi_stream():
            # The first-stage inputs read only the bonus and positions: built beside the back-fill.
            side = private_stream(bonus.device.index, "dspark_first_stage")
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                first_stage = draft_model.first_stage_inputs(bonus, start_pos, valid_len)
        pending = self._prep_fork
        fork = fork_rows or self._take_prep_fork(
            spec_metadata, gen_start, accepted_tokens.shape[1], num_gens, captured.shape[0]
        )
        if (
            self._stage_side
            and fork_rows is None
            and (fork is None or pending[5] is not self._stage_fork_done)
        ):
            # The back-fill below is the first reader of the side-staged draft tables.
            wait_dspark_stage()
        rings = self._draft_rings
        mirror = {} if rings is None else {"rings": rings, "slots": slots, "ends": start_pos}

        def write_backfill(
            *, main_x: torch.Tensor | None = None, kv: torch.Tensor | None = None
        ) -> None:
            draft_model.write_context_pages(
                None,
                interim_pos,
                interim_valid,
                self._draft_kv_buffers,
                tables,
                capacities,
                main_x=main_x,
                kv=kv,
                **mirror,
            )

        windows_ready = main_x_rows = None
        main_kv_written = False
        if fork is not None:
            main_x, kv = fork
            if kv.shape[1] > K:
                # The fork projected every verified row: the bonus rows' frames are back-filled too.
                from .dspark_backfill_inputs import main_kv_backfill_positions

                main = torch.cuda.current_stream()
                fork_side = private_stream(kv.device.index, "dspark_prep_fork")
                # Both streams read this table. Publish it on main before the fork.
                draft_model.dspark_model._dspark_freqs_table(start_pos.device)
                fork_side.wait_stream(main)
                with torch.cuda.stream(fork_side):
                    positions, valid = main_kv_backfill_positions(
                        start_pos,
                        num_accepted_tokens[num_contexts:batch_size],
                        kv.shape[1],
                    )
                    draft_model.write_context_pages(
                        None,
                        positions,
                        valid,
                        self._draft_kv_buffers,
                        tables,
                        capacities,
                        kv=kv,
                        **mirror,
                    )
                    windows_ready = torch.cuda.Event()
                    windows_ready.record(fork_side)
                for tensor in (
                    num_accepted_tokens,
                    interim_pos,
                    kv,
                    tables,
                    capacities,
                ):
                    tensor.record_stream(fork_side)
                main_kv_written = True
                bonus_x = main_x.flatten(0, 1)
                main_x_rows = main_rows
            else:
                write_backfill(kv=kv)
                bonus_x = main_x.flatten(0, 1).index_select(0, main_rows)
        else:
            row_index = torch.cat((interim_rows, main_rows.unsqueeze(1)), dim=1)
            projected = draft_model.project_captured_rows(captured, row_index)
            write_backfill(main_x=projected[:, :K])
            bonus_x = projected[:, K]
        if side is not None:
            main = torch.cuda.current_stream()
            main.wait_stream(side)
            _record_stream(first_stage, main)
        return self._draft_forward(
            draft_model,
            spec_metadata,
            bonus,
            start_pos,
            slots,
            valid_len,
            tables,
            capacities,
            bonus_x,
            None,
            first_stage,
            num_contexts,
            batch_size,
            all_rank_num_tokens,
            return_tokens,
            next_tokens,
            windows_ready=windows_ready,
            main_kv_written=main_kv_written,
            main_x_rows=main_x_rows,
        )

    def _draft_forward(
        self,
        draft_model,
        spec_metadata,
        bonus,
        start_pos,
        slots,
        valid_len,
        tables,
        capacities,
        bonus_x,
        main_kv,
        first_stage,
        num_contexts,
        batch_size,
        all_rank_num_tokens,
        return_tokens,
        next_tokens,
        windows_ready=None,
        main_kv_written=False,
        main_x_rows=None,
    ):
        """The batched draft over the backfilled pages; returns the proposals or the logits."""
        rings = self._draft_rings
        draft_output = draft_model.forward_batched(
            None,
            bonus,
            start_pos,
            kv_windows=self._kv_windows,
            kv_pages=self._draft_kv_buffers,
            block_tables=tables,
            capacities=capacities,
            slots=slots,
            valid_len=valid_len,
            temperature=0.0,
            return_confidence=self.return_confidence,
            return_logits=not return_tokens,
            all_rank_num_tokens=all_rank_num_tokens,
            main_x=bonus_x,
            next_tokens=next_tokens and return_tokens,
            windows_ready=windows_ready,
            main_kv_written=bool(main_kv_written or main_kv is not None),
            main_x_rows=main_x_rows,
            kv_rings=rings,
            ring_tables=None if rings is None else self._draft_ring_tables[num_contexts:batch_size],
            first_stage=first_stage,
        )
        confidence = draft_output[1]
        if confidence is not None:
            self._confidence_logits[slots] = confidence.detach()
            self._confidence_stamp[slots] = self._draft_seq_cuda
        return draft_output[0].to(torch.int32) if return_tokens else draft_output[2]
