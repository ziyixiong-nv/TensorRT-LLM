# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram tables split by rows over the attention-DP group's HBM vs the peer-memory
exchange of host head shards, bit for bit; four GPUs on one node, or ``mpirun -n 4``."""

import gc
import pickle
import sys

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from utils.util import skip_pre_blackwell

import tensorrt_llm
from tensorrt_llm._torch.distributed import AllReduceStrategy
from tensorrt_llm._torch.models.modeling_deepseekv41 import (
    DeepseekV41Engram,
    _ExchangedEngramLookup,
    _PeerEngramLookup,
    _PrecomputedEngramKV,
)
from tensorrt_llm._torch.modules.engram import EngramConfig, adp_exchange
from tensorrt_llm._torch.modules.engram.peer_table import attach_peer_tables
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
pytestmark = pytest.mark.threadleak(enabled=False)

_WORLD = 4
# DeepSeek-V4.1's geometry: 3 n-gram orders x 8 heads of 256 lanes, WKV 6144 -> 5 x 5120.
_HEADS = 24
_HEAD_DIM = 256
_HIDDEN = 5120
_HC = 4
# Rows per rank of the high- and mid-throughput decode points, and an uneven batch with idle ranks.
_COUNTS = ([636] * _WORLD, [210] * _WORLD, [636, 0, 210, 1])


def _buckets() -> list[int]:
    return [997 + 61 * head for head in range(_HEADS)]


def _checkpoint(mxfp4: bool, seed: int = 71) -> dict[str, torch.Tensor]:
    """Random table bytes (no E4M3 NaN codes) and UE8M0 codes including 0 (FP32-subnormal scale)."""
    generator = torch.Generator().manual_seed(seed)
    rows = sum(_buckets())
    if mxfp4:
        weight = torch.randint(
            0, 256, (rows, _HEAD_DIM // 2), dtype=torch.uint8, generator=generator
        )
    else:
        weight = torch.randint(0, 254, (rows, _HEAD_DIM), dtype=torch.uint8, generator=generator)
        weight = torch.where(weight == 0x7F, 0x7E, weight).view(torch.float8_e4m3fn)
    scale = torch.randint(118, 135, (rows, _HEAD_DIM // 32), dtype=torch.uint8, generator=generator)
    scale[::7, 0] = 0
    return {"weight": weight, "scale": scale.view(torch.float8_e8m0fnu)}


_E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def _dense_lookup(indices: torch.Tensor, mxfp4: bool, seed: int = 71) -> torch.Tensor:
    """An independent lookup: FP32 table values times 2 ** (code - 127), rounded once to BF16."""
    checkpoint = _checkpoint(mxfp4, seed)
    weight = checkpoint["weight"]
    if mxfp4:
        values = _E2M1[torch.stack([weight & 0xF, weight >> 4], dim=-1).flatten(-2).long()]
    else:
        values = weight.float()
    scales = torch.exp2(checkpoint["scale"].view(torch.uint8).float() - 127)
    table = (values * scales.repeat_interleave(32, dim=-1)).to(device="cuda", dtype=torch.bfloat16)
    offsets = torch.tensor([0, *_buckets()[:-1]], device="cuda").cumsum(0)
    return table[indices + offsets].flatten(1)


def _module(mapping: Mapping, mxfp4: bool, peer_split: bool) -> DeepseekV41Engram:
    config = EngramConfig(
        max_ngram_size=4,
        n_head_per_ngram=_HEADS // 3,
        n_embed_per_ngram=_HEADS // 3 * _HEAD_DIM,
        layer_ids=[1],
        hidden_size=_HIDDEN,
        hc_mult=_HC,
        dtype=torch.bfloat16,
    )
    with pytest.MonkeyPatch.context() as settings:
        settings.setenv("TRTLLM_MXFP8_GEMM_BACKEND", "trtllm")
        with torch.device("cuda"):
            module = DeepseekV41Engram(
                layer_id=1,
                config=config,
                vocab_sizes_flat=_buckets(),
                stream=torch.cuda.Stream(),
                mapping=mapping,
                allreduce_strategy=AllReduceStrategy.NCCL,
                table_mxfp4=mxfp4,
                peer_split=peer_split,
            )
        module.multi_head_embedding.load_weights([_checkpoint(mxfp4)])
    generator = torch.Generator().manual_seed(47)
    out_features, in_features = module.kv_proj.weight.shape
    weight = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(
        torch.float8_e4m3fn
    )
    scale = torch.randint(
        122, 128, (out_features // 32, in_features // 32), dtype=torch.uint8, generator=generator
    ).view(torch.float8_e8m0fnu)
    module.kv_proj.load_weights([{"weight": weight, "scale": scale}])
    module.query_norm_weight.copy_(torch.randn(_HC, _HIDDEN, generator=generator).cuda())
    module.key_norm_weight.copy_(torch.randn(_HC, _HIDDEN, generator=generator).cuda())
    module.post_load_weights()
    return module


def _indices(rank: int, num_tokens: int, step: int, rows_per_rank: int) -> torch.Tensor:
    """Bucket-local hashes; the first tokens hit every bucket's ends and every slice boundary."""
    buckets = torch.tensor(_buckets())
    generator = torch.Generator().manual_seed(1000 * step + rank)
    indices = (torch.rand(num_tokens, _HEADS, generator=generator) * buckets).long()
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), buckets.cumsum(0)])
    edges = [(head, 0) for head in range(_HEADS)] + [
        (head, n - 1) for head, n in enumerate(buckets)
    ]
    for boundary in range(1, _WORLD):
        for row in (boundary * rows_per_rank - 1, boundary * rows_per_rank):
            head = int(torch.searchsorted(offsets, row, right=True)) - 1
            edges.append((head, row - int(offsets[head])))
    for slot, (head, local) in enumerate(edges):
        if slot // 2 < num_tokens:
            # Two edges per token, in different heads where possible.
            indices[slot // 2, head] = local
    return indices.cuda()


def _hidden(rank: int, num_tokens: int, step: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(53 + 100 * step + rank)
    return torch.randn(num_tokens, _HC, _HIDDEN, generator=generator).to(
        device="cuda", dtype=torch.bfloat16
    )


def _same_bits(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    return actual.shape == expected.shape and torch.equal(
        actual.view(torch.int16), expected.view(torch.int16)
    )


def _precomputed(module: DeepseekV41Engram, indices: torch.Tensor) -> _PrecomputedEngramKV:
    """The decode-graph schedule: lookup, then WKV, on the Engram stream ahead of the layer."""
    lookup = module.precompute(indices)
    kv = module.project_combined(lookup.rows)
    torch.cuda.current_stream().wait_event(module.sync_event)
    return _PrecomputedEngramKV(kv)


def _today(exchange, module: DeepseekV41Engram, indices: torch.Tensor, counts: list[int], hidden):
    """The production decode path: hash exchange, owner push, receive, WKV, gate."""
    round_ = exchange.exchange_hashes([indices], counts)
    exchange.push(round_, 0, module.multi_head_embedding)
    lookup = _ExchangedEngramLookup(exchange, round_, 0)
    rows = lookup.receive()
    return rows, module(hidden, lookup, add_residual=True)


@torch.inference_mode()
def _run_rank(mxfp4: bool) -> bool:
    rank = tensorrt_llm.mpi_rank()
    local_comm = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
    torch.cuda.set_device(local_comm.Get_rank())
    local_comm.Free()
    mapping = Mapping(
        world_size=_WORLD,
        rank=rank,
        tp_size=_WORLD,
        enable_attention_dp=True,
        gpus_per_node=torch.cuda.device_count(),
    )
    host = _module(mapping, mxfp4, peer_split=False)
    peer = _module(mapping, mxfp4, peer_split=True)
    # The fallback where a group has no peer memory: the same host head shards.
    fallback = _module(mapping, mxfp4, peer_split=True)
    fallback.use_host_table()
    assert fallback.exchanges_token_rows and not fallback.peer_table_attached
    buffers = attach_peer_tables([peer.multi_head_embedding], mapping)
    assert buffers is not None and peer.peer_table_attached and not peer.exchanges_token_rows
    rows_per_rank = peer.multi_head_embedding.rows_per_rank
    exchange = adp_exchange.EngramAdpExchange.create(
        mapping,
        0,
        _WORLD,
        capacity=max(map(max, _COUNTS)),
        heads=_HEADS,
        dim=_HEAD_DIM,
        num_layers=1,
    )
    assert exchange is not None

    for step, counts in enumerate(_COUNTS):
        indices = _indices(rank, counts[rank], step, rows_per_rank)
        hidden = _hidden(rank, counts[rank], step)
        rows, expected = _today(exchange, host, indices, counts, hidden)
        _, fallback_out = _today(exchange, fallback, indices, counts, hidden)
        lookup = peer.precompute(indices)
        torch.cuda.current_stream().wait_event(peer.sync_event)
        assert isinstance(lookup, _PeerEngramLookup)
        checks = {
            "rows vs exchange": _same_bits(lookup.rows, rows),
            "rows vs dense": _same_bits(lookup.rows, _dense_lookup(indices, mxfp4)),
            "WKV at the layer": _same_bits(peer(hidden, lookup, add_residual=True), expected),
            "fallback": _same_bits(fallback_out, expected),
        }
        if counts[rank]:
            checks["WKV ahead"] = _same_bits(
                peer(hidden, _precomputed(peer, indices), add_residual=True), expected
            )
        failed = [name for name, ok in checks.items() if not ok]
        # Every rank checks every step, so one rank's mismatch fails all instead of hanging them.
        assert not any(MPI.COMM_WORLD.allgather(failed)), f"rank {rank} counts {counts}: {failed}"

    # A captured decode step reads new hashes through the same buffers; the peer path waits on no
    # other rank, so each rank captures alone.
    num_tokens = _COUNTS[0][rank]
    static_indices = _indices(rank, num_tokens, 10, rows_per_rank)
    static_hidden = _hidden(rank, num_tokens, 10)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            peer(static_hidden, _precomputed(peer, static_indices), add_residual=True)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = peer(static_hidden, _precomputed(peer, static_indices), add_residual=True)
    for step in (11, 12):
        static_indices.copy_(_indices(rank, num_tokens, step, rows_per_rank))
        static_hidden.copy_(_hidden(rank, num_tokens, step))
        graph.replay()
        _, expected = _today(exchange, host, static_indices, _COUNTS[0], static_hidden)
        ok = _same_bits(captured, expected)
        assert all(MPI.COMM_WORLD.allgather(ok)), f"rank {rank} graph replay {step} differs"

    # A weight reload refills every slice in place, where the captured graph reads it.
    table = peer.multi_head_embedding
    table.load_weights([_checkpoint(mxfp4, seed=72)])
    table.refill()
    torch.cuda.synchronize()
    MPI.COMM_WORLD.Barrier()
    graph.replay()
    eager = peer(static_hidden, _precomputed(peer, static_indices), add_residual=True)
    lookup = peer.precompute(static_indices)
    torch.cuda.current_stream().wait_event(peer.sync_event)
    ok = _same_bits(lookup.rows, _dense_lookup(static_indices, mxfp4, seed=72))
    ok = ok and _same_bits(captured, eager)
    assert all(MPI.COMM_WORLD.allgather(ok)), f"rank {rank} reloaded table differs"
    graph.reset()
    # Free every rank's peer buffers before any pool worker can exit.
    del graph, captured, exchange, buffers, peer
    gc.collect()
    torch.cuda.synchronize()
    MPI.COMM_WORLD.Barrier()
    return True


@skip_pre_blackwell
@pytest.mark.parametrize("mxfp4", [True, False], ids=["mxfp4", "mxfp8"])
def test_engram_peer_tables_match_exchange(mxfp4: bool) -> None:
    external_world = tensorrt_llm.mpi_world_size()
    if external_world > 1:
        if external_world != _WORLD:
            pytest.skip(f"MPI launch has {external_world} ranks, test requires {_WORLD}")
        assert _run_rank(mxfp4)
        return
    if torch.cuda.device_count() < _WORLD:
        pytest.skip(f"need {_WORLD} local GPUs or an external MPI launch")
    with MPIPoolExecutor(max_workers=_WORLD) as executor:
        assert all(executor.map(_run_rank, [mxfp4] * _WORLD))
