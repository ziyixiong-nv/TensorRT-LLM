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
"""One DSpark draft step of DeepSeek-V4.1-Flash against its plain path: the acceptance with the
slot-state advance in one launch, and the draft attention with its K/V half on a side stream and the
q RoPE in place."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not IS_CUTLASS_DSL_AVAILABLE
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="SM100/SM103/SM107 with CuTe DSL required",
)

HIDDEN, CAPTURES = 5120, 3
HEADS, HEAD_DIM, ROPE_DIM, Q_RANK, GROUPS, O_RANK, WINDOW = 64, 512, 64, 1280, 8, 1024, 128
# The checkpoint's square FP8 weight blocks.
BLOCK = 32


def _checkpoint_fp8(gen, rows, cols):
    """An E4M3 weight with square ``BLOCK`` UE8M0 scales, as the checkpoint stores it."""
    weight = (torch.randn(rows, cols, device="cuda", generator=gen) * 64).to(torch.float8_e4m3fn)
    exponents = torch.randint(
        110, 122, (rows // BLOCK, cols // BLOCK), device="cuda", generator=gen
    )
    return weight, exponents.to(torch.uint8).view(torch.float8_e8m0fnu)


def _draft_model(gen):
    """Stage 0 of the V4.1 draft on an attention-DP rank, loaded from FP8 checkpoint tensors."""
    from tensorrt_llm._torch.models.modeling_dspark_v41 import DSv41DSparkDraftModel
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm

    src = {"mtp.0.attn.attn_sink": torch.randn(HEADS, device="cuda", generator=gen) * 0.1}
    for name, shape in {
        "attn.wq_a": (Q_RANK, HIDDEN),
        "attn.wq_b": (HEADS * HEAD_DIM, Q_RANK),
        "attn.wkv": (HEAD_DIM, HIDDEN),
        "attn.wo_a": (GROUPS * O_RANK, HEADS * HEAD_DIM // GROUPS),
        "attn.wo_b": (HIDDEN, GROUPS * O_RANK),
        "main_proj": (HIDDEN, CAPTURES * HIDDEN),
    }.items():
        src[f"mtp.0.{name}.weight"], src[f"mtp.0.{name}.scale"] = _checkpoint_fp8(gen, *shape)
    src["mtp.0.attn.q_norm.weight"] = torch.ones(Q_RANK, device="cuda")
    src["mtp.0.attn.kv_norm.weight"] = torch.ones(HEAD_DIM, device="cuda")

    model = DSv41DSparkDraftModel.__new__(DSv41DSparkDraftModel)
    nn.Module.__init__(model)
    model.model_config = SimpleNamespace(
        mapping=Mapping(world_size=4, tp_size=4, rank=0, gpus_per_node=4, enable_attention_dp=True)
    )
    model.checkpoint_fp8_block_size = BLOCK
    stage = nn.Module()
    stage.input_layernorm = RMSNorm(hidden_size=HIDDEN, eps=1e-6, dtype=torch.bfloat16)
    stage.main_proj = nn.Linear(CAPTURES * HIDDEN, HIDDEN, bias=False, dtype=torch.bfloat16)
    stage.main_proj.weight.copy_(
        model._block_dequant(src["mtp.0.main_proj.weight"], src["mtp.0.main_proj.scale"], BLOCK)
    )
    stage.main_norm = RMSNorm(hidden_size=HIDDEN, eps=1e-6, dtype=torch.bfloat16)
    stage.main_norm.weight.copy_(1 + 0.1 * torch.randn(HIDDEN, generator=gen, device="cuda"))
    model.mtp_layers = nn.ModuleList([stage]).cuda()
    model._bind_bf16_attn_projections(src)
    return model


def _accept(gen, gens, draft_len):
    """The acceptance of the previous drafts with the slot-state advance in one launch equals
    ``dspark_strict_accept`` + ``dspark_generation_prepare``; returns the bonus rows."""
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark.generation_prepare import (
        dspark_accept_prepare,
        dspark_generation_prepare,
        dspark_strict_accept,
    )

    width, num_slots, cap = draft_len + 1, gens + 8, 4096
    scratch, rows = num_slots - 1, gens * width
    target = torch.randint(0, 50, (rows,), dtype=torch.int64, device="cuda", generator=gen)
    draft = target.view(gens, width)[:, :draft_len].clone().to(torch.int32)
    for g in range(gens):
        draft[g, g % width :] += 1
    slots = torch.randperm(num_slots - 1, device="cuda", generator=gen)[:gens]
    # Two padding requests share the scratch slot.
    slots[-2:] = scratch
    state = (
        torch.randint(0, cap + 10, (num_slots,), device="cuda", generator=gen),
        torch.randint(0, WINDOW + 1, (num_slots,), device="cuda", generator=gen),
        torch.rand(num_slots, device="cuda", generator=gen) < 0.5,
    )
    positions = torch.randint(0, cap + 10, (rows,), dtype=torch.int32, device="cuda", generator=gen)
    two, one = [t.clone() for t in state], [t.clone() for t in state]
    common = dict(gen_start=0, num_rows=rows, scratch_slot=scratch, window=WINDOW, position_cap=cap)
    accepted = dspark_strict_accept(target, draft)
    want = (
        *accepted,
        *dspark_generation_prepare(
            *accepted, positions, slots, *two, draft_len=draft_len, **common
        ),
    )
    got = dspark_accept_prepare(target, draft, positions, slots, *one, **common)
    racy = slots == scratch
    for index, (g, w) in enumerate(zip(got, want)):
        assert g.dtype == w.dtype and g.shape == w.shape
        if index == 5:  # the window lengths re-read after the writes
            g, w = g[~racy], w[~racy]
        assert torch.equal(g, w), index
    for g, w in zip(one, two):
        g[scratch] = w[scratch]
        assert torch.equal(g, w)
    return got[3]


@pytest.mark.parametrize("gens,draft_len", [(25, 5), (320, 3)], ids=["mid", "hi"])
@torch.inference_mode()
def test_dspark_draft_step(monkeypatch, gens, draft_len):
    """Bitwise against the plain path: the one-launch acceptance and the K/V side stream with the
    in-place q RoPE."""
    from tensorrt_llm._torch.models import modeling_dspark as dspark

    gen = torch.Generator(device="cuda").manual_seed(gens)
    width = draft_len + 1
    main_rows = _accept(gen, gens, draft_len)
    all_rows = torch.arange(gens * width, device="cuda").view(gens, width)
    assert ((main_rows >= all_rows[:, 0]) & (main_rows <= all_rows[:, -1])).all()

    stage = _draft_model(gen).mtp_layers[0]

    params = {
        "n_heads": HEADS,
        "head_dim": HEAD_DIM,
        "rope_head_dim": ROPE_DIM,
        "n_groups": GROUPS,
        "o_lora_rank": O_RANK,
        "window_size": WINDOW,
        "eps": 1e-6,
        "softmax_scale": HEAD_DIM**-0.5,
        "freqs_cis": dspark.precompute_dspark_freqs_cis(ROPE_DIM, 1024, device="cuda"),
        "persist": True,
        "q_b_norm_enabled": False,
        **stage._dspark_attn,
    }
    x = (torch.randn(gens, width, HIDDEN, generator=gen, device="cuda") * 0.1).bfloat16()
    bonus = (torch.randn(gens, 1, HIDDEN, generator=gen, device="cuda") * 0.1).bfloat16()
    start_pos = torch.randint(5, 400, (gens,), generator=gen, device="cuda")
    slots = torch.randperm(gens, generator=gen, device="cuda")
    valid_len = torch.minimum(start_pos, torch.full_like(start_pos, WINDOW))
    cache = (torch.randn(gens, WINDOW, HEAD_DIM, generator=gen, device="cuda") * 0.1).bfloat16()
    caches = [cache.clone() for _ in range(2)]
    inputs = (x, bonus)

    def attention(cache, **kwargs):
        return dspark.dspark_attention_forward_batched(
            *inputs, start_pos, cache, slots, valid_len, **params, **kwargs
        )

    out = attention(caches[0])
    with monkeypatch.context() as patch:
        patch.setattr(dspark, "private_stream", lambda *a: torch.cuda.current_stream())
        patch.setattr(dspark, "_mla_rope_into", lambda *a: False)
        serial = attention(caches[1])
    torch.cuda.synchronize()
    assert torch.equal(out, serial) and torch.equal(caches[0], caches[1])


@pytest.mark.parametrize("gens,draft_len", [(25, 5), (124, 3)], ids=["mid", "hi"])
@torch.inference_mode()
def test_dp_backfill_fork_matches_post_accept(gens, draft_len):
    """The attention-DP back-fill projected for every verified row on a side stream, beside other
    work and inside a CUDA graph, equals the projection of the interim and bonus rows after the
    acceptance, bitwise for every row the back-fill consumes."""
    model = _draft_model(torch.Generator(device="cuda").manual_seed(gens))
    model._main_proj_shard = model._context_wkv_fp8 = model._backfill_wkv_fp8 = None
    model._backfill_wkv_weight = torch.cat([s._dspark_attn["wkv"] for s in model.mtp_layers])
    for name in ("_main_proj_mxfp8", "_backfill_wkv_mxfp8"):
        if not hasattr(model, name):
            setattr(model, name, None)
    gen = torch.Generator(device="cuda").manual_seed(gens + 1)
    width = draft_len + 1
    rows = gens * width
    captured = (torch.randn(rows, CAPTURES * HIDDEN, generator=gen, device="cuda") * 2).bfloat16()
    base = torch.arange(gens, device="cuda") * width
    interim = base[:, None] + torch.arange(draft_len, device="cuda")
    main_rows = base + torch.randint(0, width, (gens,), generator=gen, device="cuda")

    projected = model.project_captured_rows(captured, torch.cat((interim, main_rows[:, None]), 1))
    want = (model._project_backfill_kv(projected[:, :draft_len]), projected[:, draft_len])

    other = torch.randn(4096, 4096, generator=gen, device="cuda").bfloat16()
    got = {}

    def fork():
        main, side = torch.cuda.current_stream(), torch.cuda.Stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            main_x, kv = model.project_backfill_rows(
                captured, torch.arange(rows, device="cuda").view(gens, width)
            )
        other @ other
        main.wait_stream(side)
        got["kv"], got["bonus"] = kv, main_x.flatten(0, 1).index_select(0, main_rows)

    fork()
    eager = (got["kv"].clone(), got["bonus"].clone())
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        fork()
    graph.replay()
    torch.cuda.synchronize()
    for result in (eager, (got["kv"], got["bonus"])):
        assert all(torch.equal(a, b) for a, b in zip(want, result))


@pytest.mark.parametrize("gens,block", [(25, 5), (124, 3)], ids=["mid", "hi"])
@torch.inference_mode()
def test_stage0_noise_rows_match_full_projection(gens, block):
    """Stage 0 with the noise token's projections kept across steps (eager, then replayed in a
    CUDA graph with new inputs) matches projecting every block row."""
    from tensorrt_llm._torch.models import modeling_dspark as dspark

    gen = torch.Generator(device="cuda").manual_seed(gens)
    stage = _draft_model(gen).mtp_layers[0]
    params = {
        "n_heads": HEADS,
        "head_dim": HEAD_DIM,
        "rope_head_dim": ROPE_DIM,
        "n_groups": GROUPS,
        "o_lora_rank": O_RANK,
        "window_size": WINDOW,
        "eps": 1e-6,
        "softmax_scale": HEAD_DIM**-0.5,
        "freqs_cis": dspark.precompute_dspark_freqs_cis(ROPE_DIM, 1024, device="cuda"),
        "persist": True,
        "q_b_norm_enabled": False,
        **stage._dspark_attn,
    }
    noise = (torch.randn(HIDDEN, generator=gen, device="cuda") * 0.1).bfloat16()
    cache = (torch.randn(gens, WINDOW, HEAD_DIM, generator=gen, device="cuda") * 0.1).bfloat16()
    rows = dspark.DSparkNoiseRows(gens)

    def inputs():
        x = noise.expand(gens, block, HIDDEN).clone()
        x[:, 0] = torch.randn(gens, HIDDEN, generator=gen, device="cuda") * 0.1
        main_x = (torch.randn(gens, 1, HIDDEN, generator=gen, device="cuda") * 0.1).bfloat16()
        start_pos = torch.randint(5, 900, (gens,), generator=gen, device="cuda")
        slots = torch.randperm(gens, generator=gen, device="cuda")
        return [x, main_x, start_pos, slots, start_pos.clamp(max=WINDOW)]

    def attention(args, kv_cache, **kwargs):
        x, main_x, start_pos, slots, valid_len = args
        return dspark.dspark_attention_forward_batched(
            x, main_x, start_pos, kv_cache, slots, valid_len, **params, **kwargs
        )

    def check(args, got, got_cache):
        want_cache = cache.clone()
        want = attention(args, want_cache)
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2 * want.abs().max().item())
        assert torch.equal(got_cache, want_cache)

    for _ in range(3):
        args, kv_cache = inputs(), cache.clone()
        check(args, attention(args, kv_cache, noise_rows=rows), kv_cache)
    static, kv_cache = inputs(), cache.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = attention(static, kv_cache, noise_rows=rows)
    for _ in range(2):
        for dst, src in zip(static, inputs()):
            dst.copy_(src)
        kv_cache.copy_(cache)
        graph.replay()
        check(static, out, kv_cache)


@pytest.mark.parametrize("gens,block", [(25, 5), (124, 3)], ids=["mid", "hi"])
@torch.inference_mode()
def test_dp_backfill_main_kv_frame_matches_attention_write(gens, block):
    """The attention-DP fork projecting every verified row in place, and the paged attention
    skipping the main-KV frame the back-fill wrote, match the gather and the attention's own
    frame write bitwise (one stage: the packed back-fill wkv is that stage's wkv)."""
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        cute_dsl_dspark_paged_backfill,
    )
    from tensorrt_llm._torch.models import modeling_dspark as dspark

    gen = torch.Generator(device="cuda").manual_seed(gens)
    model = _draft_model(gen)
    model._main_proj_shard = model._context_wkv_fp8 = model._backfill_wkv_fp8 = None
    for name in ("_main_proj_mxfp8", "_backfill_wkv_mxfp8"):
        if not hasattr(model, name):
            setattr(model, name, None)
    model._backfill_wkv_weight = torch.cat([s._dspark_attn["wkv"] for s in model.mtp_layers])
    stage = model.mtp_layers[0]

    width = block + 1
    captured = torch.randn(gens * width, CAPTURES * HIDDEN, generator=gen, device="cuda") * 2
    captured = captured.bfloat16()
    rows = torch.arange(gens * width, device="cuda").view(gens, width)
    want = model.project_backfill_rows(captured, rows, all_rows=True)
    got = model.project_backfill_rows(captured, rows, all_rows=True, in_order=True)
    assert all(torch.equal(a, b) for a, b in zip(want, got))

    freqs_cis = dspark.precompute_dspark_freqs_cis(ROPE_DIM, 8192, device="cuda")
    params = {
        "n_heads": HEADS,
        "head_dim": HEAD_DIM,
        "rope_head_dim": ROPE_DIM,
        "n_groups": GROUPS,
        "o_lora_rank": O_RANK,
        "window_size": WINDOW,
        "eps": 1e-6,
        "softmax_scale": HEAD_DIM**-0.5,
        "freqs_cis": freqs_cis,
        "persist": True,
        "q_b_norm_enabled": False,
        **stage._dspark_attn,
    }
    blocks = 48
    tables = torch.randperm(gens * blocks, generator=gen, device="cuda").view(gens, blocks)
    tables = tables.to(torch.int32)
    start_pos = torch.randint(300, 5000, (gens,), generator=gen, device="cuda")
    capacities = start_pos + 64
    x = (torch.randn(gens, block, HIDDEN, generator=gen, device="cuda") * 0.1).bfloat16()
    main_x = got[0][:, :1]
    pools = (
        torch.randn(gens * blocks, 128, HEAD_DIM, generator=gen, device="cuda") * 0.1
    ).bfloat16()
    pools = [pools, pools.clone()]

    def attention(pool, **kwargs):
        return dspark.dspark_attention_forward_batched(
            x,
            main_x,
            start_pos,
            pool,
            torch.arange(gens, device="cuda"),
            torch.full_like(start_pos, WINDOW),
            block_tables=tables,
            capacities=capacities,
            **params,
            **kwargs,
        )

    out = attention(pools[0])
    cute_dsl_dspark_paged_backfill(
        model._project_backfill_kv(main_x),
        stage._dspark_attn["kv_norm_w"][None],
        torch.view_as_real(freqs_cis),
        torch.ones(gens, 1, dtype=torch.bool, device="cuda"),
        start_pos[:, None],
        tables,
        capacities,
        [pools[1]],
        1e-6,
    )
    skipped = attention(pools[1], main_kv_written=True)
    assert torch.equal(skipped, out) and torch.equal(pools[1], pools[0])
