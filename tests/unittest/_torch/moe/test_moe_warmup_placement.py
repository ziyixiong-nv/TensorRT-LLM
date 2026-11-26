# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MegaMoE expert placement learned online, on four GPUs (attention DP, EP4) with DeepSeek-V4.1-Flash MoE shapes at
the mid (25 requests x 6 rows per rank) and hi (320 x 4) decode steps.

MegaMoE layers on static balancers: a one-copy layer, one under a drafter's row pass (its own rows per generation
request, as DSpark draft stages run) and one with an extra slot per rank, then a one-copy layer and one with an extra
slot per rank of the DeepSeek-V4.1 draft's shape (128 experts, top-3) under the drafter's pass. Traffic phases put the
hot experts on a different rank each (on the draft-shaped layers one of them takes most rows, above a mean rank's
load, or about a mean rank's load), with an idle attention-DP rank, a dummy request and half of the requests on their
first decode step. The routing launch counts only the live rows past that step (each pass its own), straight into the
kernel's bucket. A skipped round keeps the placement; every round moves at most a tenth of a layer's slots on halved
counters (swaps, and on the layers with copies copy moves that re-choose their extra copies), no layer's slowest rank
gets slower on the counts the round planned with, the ranks agree and every per-slot tensor moves. After every round
the eager outputs and those of CUDA graphs captured before it stay bitwise the one-copy identity placements'; after
the last one the counters stop.

The context servers' fused FC12 MoE (EP2, attention DP) is re-placed the same way from counted context rows (the picks
of exactly the rows below the live-row bound, counted from the logits or from the router's ready-made top-k, which a
static balancer keeps), on two GPUs; its outputs after each round, routed either way, agree with the unmoved
placement's up to the rounding of each rank's partial sums.
"""

import functools
import pickle
import sys
from types import SimpleNamespace
from typing import Optional

import cloudpickle
import numpy as np
import pytest
import torch
from _torch.moe.quantize_utils import NVFP4QuantizeUtil
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers import PretrainedConfig

from tensorrt_llm._torch.custom_ops.router_topk import RouterTopK
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import SwigluActivation, create_moe
from tensorrt_llm._torch.moe.fused_moe import moe_warmup_placement as mwp
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    MoeLoadBalancer,
    MoeLoadBalancerIterContext,
)
from tensorrt_llm._torch.moe.fused_moe.routing import DeepSeekV4MoeRoutingMethod
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig, MoeWarmupPlacementConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_WORLD_SIZE = 4
_NUM_EXPERTS = 384
_TOP_K = 6
_DRAFT_EXPERTS = 128
_DRAFT_TOP_K = 3
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304
_LAYER = 3
_PHASES = 4

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    """Fail on every rank together, so no rank is left waiting in the next collective."""
    problems = mpi_allgather(problem)
    assert not any(problems), problems


def _routing(bias: torch.Tensor, top_k: int) -> DeepSeekV4MoeRoutingMethod:
    return DeepSeekV4MoeRoutingMethod(
        top_k=top_k,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=1.5,
        callable_e_score_correction_bias=lambda: bias,
        callable_tid2eid=lambda: None,
        is_hashed=False,
    )


def _build(weights, bias, settings, tokens: int, passes, moe_backend: str = "MEGAMOE_CUTEDSL"):
    """One layer per (row pass, rows per request, extra slots per rank, experts, top-k) of ``passes`` on a static
    balancer, with a warmup placement controller for ``settings``."""
    rank, world_size = mpi_rank(), mpi_world_size()
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )

    def lb_config(num_experts, extra_slots):
        config = MoeLoadBalancerConfig(
            num_slots=num_experts + extra_slots * world_size, layer_updates_per_iter=0
        )
        config.setup(ep_rank=rank, ep_size=world_size)
        return config

    def pretrained_config(num_experts):
        return PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            num_experts=num_experts,
            torch_dtype=torch.bfloat16,
        )

    model_config = dict(
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16),
        moe_backend=moe_backend,
        max_num_tokens=tokens,
        moe_max_num_tokens=tokens,
    )
    controller = mwp.WarmupPlacementController(settings, ep_rank=rank, ep_size=world_size)
    balancer = MoeLoadBalancer(
        ep_rank=rank, ep_size=world_size, layer_updates_per_iter=0, warmup_placement=controller
    )
    layers = []
    with balancer:
        for i, (row_space, rows_per_request, extra_slots, num_experts, top_k) in enumerate(passes):
            layers.append(
                create_moe(
                    routing_method=_routing(bias[:num_experts], top_k),
                    model_config=ModelConfig(
                        **model_config,
                        pretrained_config=pretrained_config(num_experts),
                        moe_load_balancer=lb_config(num_experts, extra_slots),
                        moe_row_space=row_space,
                        moe_row_space_rows_per_request=rows_per_request,
                    ),
                    reduce_results=False,
                    layer_idx=_LAYER + i,
                    activation=SwigluActivation(clamp=10.0),
                    allow_backend_degradation=False,
                )
            )
    for moe in layers:
        moe.load_weights([weights])
        moe.post_load_weights()
    balancer.register_weight_slots_after_to_cuda()
    balancer.finalize_model()
    return layers, balancer, controller


def _forward(moe, balancer, x, logits):
    with MoeLoadBalancerIterContext(balancer):
        return moe(x, logits, all_rank_num_tokens=[x.shape[0]] * mpi_world_size())


def _slot_tensors(backend, slots_per_rank):
    """Every non-empty CUDA parameter or buffer of the backend with a leading per-slot dim."""
    named = list(backend.named_parameters(recurse=False)) + list(
        backend.named_buffers(recurse=False)
    )
    return {
        name: t.detach()
        for name, t in named
        if t.is_cuda and t.dim() > 0 and t.shape[0] == slots_per_rank and t.numel() > 0
    }


def _check_moved_state(controller, moe) -> Optional[str]:
    """The controller moves every per-slot tensor of the backend."""
    layer = controller.layers[moe._warmup_placement_index]
    moved = {t.data_ptr() for t in layer.slot_tensors}
    missed = [
        name
        for name, t in _slot_tensors(moe.backend, layer.slots_per_rank).items()
        if t.data_ptr() not in moved
    ]
    return f"per-slot tensors not moved: {missed}" if missed else None


def _phase_inputs(phase: int, tokens: int, num_experts: int, spike: bool):
    """This rank's input in a traffic phase whose hot experts are the first sixteenth of rank
    ``phase``'s (``spike``: the first of them takes most rows in even phases, near a mean rank's
    load in odd ones); the last rank is idle (attention-DP dummy rows, zero logits)."""
    gen = torch.Generator(device="cpu").manual_seed(1900 + 13 * mpi_rank() + phase)
    x = torch.randn((tokens, _HIDDEN_SIZE), generator=gen, device="cpu") * 0.2
    logits = torch.randn((tokens, num_experts), generator=gen, device="cpu")
    hot = phase * (num_experts // mpi_world_size())
    logits[:, hot : hot + num_experts // 16] += 4.0
    if spike:
        logits[:, hot] += 4.0 if phase % 2 == 0 else 0.5
    if mpi_rank() == mpi_world_size() - 1:
        logits.zero_()
    return x.to(torch.bfloat16).cuda(), logits.cuda()


def _phase_requests(gens: int, idle: bool = False):
    """Live generation requests of a forward: half past their first decode step, half on it, then an
    attention-DP dummy; only the dummy on the idle last rank (or anywhere when ``idle``)."""
    dummy = [SimpleNamespace(is_dummy=True)]
    if idle or mpi_rank() == mpi_world_size() - 1:
        return SimpleNamespace(context_requests=[], generation_requests=dummy)
    half = gens // 2
    live = [
        SimpleNamespace(is_dummy=False, max_beam_num_tokens=1100, orig_prompt_len=100)
        for _ in range(half)
    ]
    live += [
        SimpleNamespace(is_dummy=False, max_beam_num_tokens=101, orig_prompt_len=100)
        for _ in range(gens - half)
    ]
    return SimpleNamespace(context_requests=[], generation_requests=live + dummy)


def _slowest_over_mean(load, assign, slots_per_rank) -> float:
    """The slowest rank's load over the mean rank load, each copy taking an equal share of its expert's."""
    slots = np.asarray(assign)
    share = load[slots] / np.bincount(slots, minlength=load.size)[slots]
    ranks = share.reshape(-1, slots_per_rank).sum(axis=1)
    mean = ranks.mean()
    return float(ranks.max() / mean - 1.0) if mean > 0 else 0.0


def _check_live_round(controller, layers, balancer, inputs, reference, graphs, before, draft_len):
    """After a round: one table on every rank, copies on distinct ranks, at most the swap budget
    moved, no slower slowest rank on the counts planned with, halved counters, and identity outputs
    eager and replayed."""
    world = mpi_world_size()
    counts = np.sum(mpi_allgather(before["hist"].cpu().numpy()), axis=0).astype(np.float64)
    for i, (moe, old) in enumerate(zip(layers, before["assign"])):
        new = moe.initial_global_assignments
        tables = mpi_allgather(new)
        _assert_on_all_ranks(
            None if all(t == tables[0] for t in tables) else f"layer {i}: ranks disagree"
        )
        spr = moe.expert_size_per_partition
        if len(new) > moe.num_experts:
            cover = mwp.is_replicated_cover(new, moe.num_experts, spr, world)
            _assert_on_all_ranks(None if cover else f"layer {i}: two copies on one rank")
        load = counts[moe._warmup_placement_index, : moe.num_experts]
        was, now = (_slowest_over_mean(load, assign, spr) for assign in (old, new))
        _assert_on_all_ranks(
            f"layer {i}: slowest rank {now:.4f} > {was:.4f} over the mean"
            if now > was + 1e-9
            else None
        )
        moved = sum(a != b for a, b in zip(old, new))
        budget = 2 * (int(0.1 * len(new)) // 2)
        _assert_on_all_ranks(
            f"layer {i}: {moved} slots moved > {budget}" if moved > budget else None
        )
        before["moved"][i] += moved
    halved = torch.equal(
        controller._hist, torch.floor(before["hist"].double() * 0.5).to(torch.int32)
    )
    _assert_on_all_ranks(None if halved else "counters not halved after the round")
    controller.set_live_rows(_phase_requests(0, idle=True), draft_len=draft_len)
    for i, moe in enumerate(layers):
        for phase, (x, logits) in enumerate(inputs[i]):
            out = _forward(moe, balancer, x, logits).clone()
            graph, graph_out = graphs[i * _PHASES + phase]
            graph_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            ref = reference[i][phase]
            _assert_on_all_ranks(
                None if torch.equal(out, ref) else f"layer {i} eager phase {phase}"
            )
            _assert_on_all_ranks(
                None if torch.equal(graph_out, ref) else f"layer {i} graph phase {phase}"
            )


def _run_placement(gens: int, draft_len: int) -> None:
    rank = mpi_rank()
    torch.cuda.set_device(rank)
    rows_per_request = 1 + draft_len
    # The live requests' rows, then one dummy request's.
    tokens = (gens + 1) * rows_per_request
    patch = pytest.MonkeyPatch()
    with torch.device("cuda", rank), torch.inference_mode():
        torch.manual_seed(1801)
        bias = torch.randn(_NUM_EXPERTS, dtype=torch.float32) * 0.05
        quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
        weights = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=quant_config,
        ).create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        settings = MoeWarmupPlacementConfig(
            start_step=0,
            interval_steps=1,
            max_migrations=_PHASES,
            min_rows=1,
            min_pos=2,
            decay=0.5,
            max_moved_fraction=0.1,
            min_gain=0.0,
        )
        passes = (
            ("main", None, 0, _NUM_EXPERTS, _TOP_K),
            ("draft", draft_len, 0, _NUM_EXPERTS, _TOP_K),
            ("main", None, 1, _NUM_EXPERTS, _TOP_K),
            ("draft", draft_len, 0, _DRAFT_EXPERTS, _DRAFT_TOP_K),
            ("draft", draft_len, 1, _DRAFT_EXPERTS, _DRAFT_TOP_K),
        )
        # (layer with extra slots, its one-copy layer)
        copy_pairs = ((2, 0), (4, 3))
        layers, balancer, controller = _build(weights, bias, settings, tokens, passes)
        del weights
        defaults = {i: list(layers[i].initial_global_assignments) for i, _ in copy_pairs}
        assert all(moe.backend.maps_expert_slots for moe in layers)
        inputs = [
            [
                _phase_inputs(phase, tokens, p[3], spike=p[3] == _DRAFT_EXPERTS)
                for phase in range(_PHASES)
            ]
            for p in passes
        ]
        # The output aliases the bucket's combine buffer, which the next call reuses.
        reference = [
            [_forward(moe, balancer, x, lg).clone() for x, lg in layer_inputs]
            for moe, layer_inputs in zip(layers, inputs)
        ]
        for phase in range(_PHASES):
            # Copies hold the same bytes: a layer with extra slots gives its one-copy layer's outputs.
            for i, one in copy_pairs:
                same = torch.equal(reference[i][phase], reference[one][phase])
                _assert_on_all_ranks(None if same else f"layer {i}: copies change phase {phase}")
        graphs = []
        for i, moe in enumerate(layers):
            for x, logits in inputs[i]:
                graph, out = torch.cuda.CUDAGraph(), torch.empty_like(reference[i][0])
                with torch.cuda.graph(graph):
                    out.copy_(_forward(moe, balancer, x, logits))
                graphs.append((graph, out))
        staging, separate_counts = [], []
        stage = mega_moe_cute_dsl.stage_megamoe_inputs
        patch.setattr(
            mega_moe_cute_dsl,
            "stage_megamoe_inputs",
            lambda *a, **k: staging.append(1) or stage(*a, **k),
        )
        patch.setattr(mwp, "count_routing", lambda *a, **k: separate_counts.append(1))
        moved = [0] * len(layers)
        # Step 1 plans under a min_round_gain no plan meets: it moves nothing but halves the
        # counters as a round that moves does; step 2 then places phase 0 from both of its forwards.
        skip = settings.model_copy(update={"min_round_gain": 1e9})
        for step in range(_PHASES + 2):
            torch.cuda.synchronize()
            before = {
                "hist": controller._hist.clone(),
                "assign": [list(moe.initial_global_assignments) for moe in layers],
                "moved": moved,
            }
            rounds = controller.migrations_done
            controller.settings = skip if step == 1 else settings
            controller.on_step(step)
            ran = controller.migrations_done > rounds
            _assert_on_all_ranks(None if ran == (step > 1) else f"step {step}: round ran {ran}")
            if step == 1:
                kept = all(
                    list(moe.initial_global_assignments) == old
                    for moe, old in zip(layers, before["assign"])
                )
                _assert_on_all_ranks(None if kept else "a skipped round changed the placement")
                halved = torch.equal(
                    controller._hist, torch.floor(before["hist"].double() * 0.5).to(torch.int32)
                )
                _assert_on_all_ranks(None if halved else "a skipped round kept its counters")
            if ran:
                _check_live_round(
                    controller, layers, balancer, inputs, reference, graphs, before, draft_len
                )
            if step == 2:
                for moe in layers:
                    _assert_on_all_ranks(_check_moved_state(controller, moe))
                # The first moving round re-chooses the experts with a second copy.
                for i, default in defaults.items():
                    assign = layers[i].initial_global_assignments
                    rechosen = {e for e in assign if assign.count(e) > 1} != {
                        e for e in default if default.count(e) > 1
                    }
                    _assert_on_all_ranks(None if rechosen else f"layer {i}: no copy moved")
            if step == _PHASES + 1:
                break
            controller.set_live_rows(_phase_requests(gens), draft_len=draft_len)
            for i, moe in enumerate(layers):
                _forward(moe, balancer, *inputs[i][max(0, step - 1)])
            torch.cuda.synchronize()
            if step == 0:
                # Only the requests past their first decode step count, each pass its own rows.
                for i, moe in enumerate(layers):
                    logits = inputs[i][0][1]
                    draft = controller.layers[moe._warmup_placement_index].row_space != 0
                    rows = (gens // 2) * (draft_len if draft else rows_per_request)
                    ids = moe.routing_method.apply(logits)[0][:rows]
                    live = logits[:rows].abs().amax(dim=1) > 0
                    expected = torch.bincount(
                        ids[live].reshape(-1).long(), minlength=moe.num_experts
                    )
                    counted = controller._hist[
                        moe._warmup_placement_index, : moe.num_experts
                    ].long()
                    same = torch.equal(counted, expected)
                    _assert_on_all_ranks(None if same else "counts differ from the counted rows")
        _assert_on_all_ranks(None if controller.frozen else "not frozen after the last round")
        _assert_on_all_ranks(None if all(moved) else f"a layer never moved: {moved}")
        frozen_counts = controller._hist.clone()
        _forward(layers[0], balancer, *inputs[0][1])
        torch.cuda.synchronize()
        _assert_on_all_ranks(
            None if torch.equal(controller._hist, frozen_counts) else "counted after the freeze"
        )
        patch.undo()
        _assert_on_all_ranks(f"re-staged launches: {len(staging)}" if staging else None)
        _assert_on_all_ranks(
            f"separate count launches: {len(separate_counts)}" if separate_counts else None
        )


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(
    get_sm_version() not in (100, 103, 107), reason="MegaMoE CuteDSL on SM100/SM103/SM107"
)
@pytest.mark.parametrize("gens,draft_len", [(25, 5), (320, 3)], ids=["mid", "hi"])
def test_megamoe_placement(gens: int, draft_len: int) -> None:
    run = functools.partial(_run_placement, gens, draft_len)
    if mpi_world_size() == _WORLD_SIZE:
        run()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(run) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)


_FC12_WORLD_SIZE = 2
_FC12_ROWS = 2048


def _context_pass(rows: int):
    """A context pass of ``rows`` live rows; only an attention-DP dummy on the idle last rank."""
    if mpi_rank() == mpi_world_size() - 1:
        return _phase_requests(0, idle=True)
    live = SimpleNamespace(is_dummy=False, context_chunk_size=rows, py_ced_replay=None)
    return SimpleNamespace(context_requests=[live], generation_requests=[])


def _run_fc12_placement() -> None:
    rank = mpi_rank()
    torch.cuda.set_device(rank)
    with torch.device("cuda", rank), torch.inference_mode():
        torch.manual_seed(1801)
        bias = torch.randn(_NUM_EXPERTS, dtype=torch.float32) * 0.05
        quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
        weights = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=quant_config,
        ).create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        # Context rows count (min_pos 0); each step re-places from the decayed counters.
        settings = MoeWarmupPlacementConfig(
            start_step=0,
            interval_steps=1,
            max_migrations=2,
            min_rows=1,
            min_pos=0,
            decay=0.5,
            max_moved_fraction=0.1,
            min_gain=0.0,
        )
        (moe,), balancer, controller = _build(
            weights,
            bias,
            settings,
            _FC12_ROWS,
            (("main", None, 0, _NUM_EXPERTS, _TOP_K),),
            moe_backend="CUTEDSL_FC12",
        )
        del weights
        inputs = [_phase_inputs(phase, _FC12_ROWS, _NUM_EXPERTS, spike=False) for phase in range(2)]
        # The router GEMM's ready-made top-k, which a static balancer keeps taking.
        routed = [RouterTopK(*moe.routing_method.apply(logits)) for _, logits in inputs]
        takes_topk = moe.routes_from_router_topk()
        _assert_on_all_ranks(None if takes_topk else "a static balancer drops the router top-k")
        reference = [_forward(moe, balancer, x, logits).clone() for x, logits in inputs]
        graphs = []
        for x, logits in inputs:
            graph, out = torch.cuda.CUDAGraph(), torch.empty_like(reference[0])
            with torch.cuda.graph(graph):
                out.copy_(_forward(moe, balancer, x, logits))
            graphs.append((graph, out))
        moved, bitwise, worst = 0, True, 0.0
        live_rows = _FC12_ROWS - 64
        for step in range(3):
            before = list(moe.initial_global_assignments)
            controller.on_step(step)
            after = list(moe.initial_global_assignments)
            tables = mpi_allgather(after)
            _assert_on_all_ranks(None if all(t == tables[0] for t in tables) else "ranks disagree")
            if after != before:
                moved += sum(a != b for a, b in zip(before, after))
                _assert_on_all_ranks(_check_moved_state(controller, moe))
            # A move changes only which rank computes an expert: outputs agree up to the order of the
            # cross-rank sums, eager and from graphs captured before any move. Nothing counts here.
            controller.set_live_rows(_phase_requests(0, idle=True), draft_len=0)
            for phase, (x, logits) in enumerate(inputs):
                graph, graph_out = graphs[phase]
                graph_out.fill_(float("nan"))
                graph.replay()
                out = _forward(moe, balancer, x, logits).clone()
                out_topk = _forward(moe, balancer, x, routed[phase]).clone()
                torch.cuda.synchronize()
                ref = reference[phase].float()
                scale = ref.abs().max().item()
                for got in (out, out_topk, graph_out):
                    bitwise = bitwise and torch.equal(got, reference[phase])
                    diff = (got.float() - ref).abs().max().item()
                    worst = max(worst, diff / max(scale, 1e-30))
                    # Each rank sums its experts into a BF16 partial, so near-cancelling partials
                    # differ by BF16 ulps of the partials, not of the output.
                    close = torch.allclose(got.float(), ref, rtol=2**-6, atol=2**-5 * scale)
                    _assert_on_all_ranks(
                        None if close else f"step {step} phase {phase}: diff {diff}"
                    )
            if step == 2:
                break
            # Step 0 counts from the ready-made top-k (no logits), step 1 from the logits: either way
            # the rows past the live-row bound and the idle rank's rows must not count.
            controller.set_live_rows(_context_pass(live_rows), draft_len=0)
            hist = controller._hist[moe._warmup_placement_index, :_NUM_EXPERTS]
            counted_before = hist.long()
            x, logits = inputs[step]
            _forward(moe, balancer, x, routed[step] if step == 0 else logits)
            torch.cuda.synchronize()
            ids = moe.routing_method.apply(logits)[0][:live_rows]
            live = logits[:live_rows].abs().amax(dim=1) > 0
            expected = torch.bincount(ids[live].reshape(-1).long(), minlength=_NUM_EXPERTS)
            same = torch.equal(hist.long() - counted_before, expected)
            _assert_on_all_ranks(None if same else f"step {step}: counts differ from the live rows")
        _assert_on_all_ranks(None if moved else "no expert moved")
        _assert_on_all_ranks(None if controller.frozen else "not frozen after the last round")
        print(
            f"FC12_PLACEMENT rank {rank}: moved {moved} slots, bitwise {bitwise}, "
            f"max |diff| / max |ref| {worst:.3e}",
            flush=True,
        )


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _FC12_WORLD_SIZE,
    reason=f"Requires {_FC12_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(get_sm_version() != 107, reason="The fused FC12 MoE runs on SM107")
def test_fc12_context_placement() -> None:
    """The context servers' FC12 EP2 MoE (attention DP) re-placed online from counted context rows."""
    if mpi_world_size() == _FC12_WORLD_SIZE:
        _run_fc12_placement()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_FC12_WORLD_SIZE} or a single process")
    with MPIPoolExecutor(
        max_workers=_FC12_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(_run_fc12_placement) for _ in range(_FC12_WORLD_SIZE)]
        assert all(result.result() is None for result in results)
