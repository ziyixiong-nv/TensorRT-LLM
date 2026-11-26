# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""On SM107 the TRTLLM-Gen NVFP4 MoE tunes decode-sized calls over tile-8 tactics only; the bigger tiles
it no longer offers give the same output bit for bit."""

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107, reason="Requires SM107"
)

# DeepSeek-V4.1-Flash MoE: 384 experts, top-6, hidden 5120; attention TP4 (576 intermediate columns of all
# experts per rank) or TP2 x EP2 (1152 columns of 192 experts).
NUM_EXPERTS, TOP_K, HIDDEN, SCALING = 384, 6, 5120, 2.5


@pytest.mark.parametrize("num_tokens,inter,local", [(18, 576, 384), (36, 1152, 192)])
@torch.inference_mode()
def test_decode_calls_tune_tile8_tactics(num_tokens, inter, local):
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route_nvfp4_quant

    generator = torch.Generator(device="cuda").manual_seed(num_tokens)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=generator) * scale

    def packed(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=generator)

    def scales(*shape):  # E4M3 in [0.25, 2]
        codes = torch.randint(
            0x28, 0x41, shape, dtype=torch.uint8, device="cuda", generator=generator
        )
        return codes.view(torch.float8_e4m3fn)

    def per_expert(low, high):
        return low + (high - low) * torch.rand(local, device="cuda", generator=generator)

    global_scale = torch.tensor([448.0 * 6.0 / 20.0], device="cuda")
    ids, weights, x_fp4, x_sf, _ = dsv4_route_nvfp4_quant(
        randn(num_tokens, NUM_EXPERTS, scale=4),
        randn(NUM_EXPERTS, scale=0.5),
        randn(num_tokens, HIDDEN).bfloat16(),
        global_scale,
        TOP_K,
        SCALING,
        torch.bfloat16,
    )
    inputs = [
        None, None, x_fp4, x_sf.flatten().view(torch.float8_e4m3fn),
        packed(local, 2 * inter, HIDDEN // 2), scales(local, 2 * inter, HIDDEN // 16),
        None, None, None, per_expert(2e4, 1e5),
        packed(local, HIDDEN, inter // 2), scales(local, HIDDEN, inter // 16),
        None, per_expert(5e-5, 2e-4), per_expert(5e-5, 2e-4), per_expert(5e-5, 2e-4), weights, ids,
    ]  # fmt: skip
    runner = FP4BlockScaleMoERunner(
        NUM_EXPERTS, TOP_K, None, None, inter, 0, local, SCALING, 1, True, 0
    )
    tuned = runner.get_valid_tactics(inputs, None)
    assert tuned and all(tactic[0] == 8 for tactic in tuned)
    every = runner.get_runner().get_valid_configs(TOP_K, HIDDEN, inter, local, num_tokens)
    bigger = [tactic for tactic in every if tactic[0] > 8]
    assert bigger, "no bigger tile to compare with"
    want = runner.forward(inputs, tactic=list(tuned[0]))[0]
    for tactic in (bigger[0], bigger[-1]):
        got = runner.forward(inputs, tactic=list(tactic))[0]
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), tactic
