# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MegaMoE on SM107 with the routed weights' scale factors as exponent-offset codes: the layer's output equals,
byte for byte, that of the kernel reading the E4M3 scales, with a DeepSeek-V4.1 checkpoint's experts at a decode
rank's rows (528 over 25 experts, 204 over 24), eagerly and in a CUDA graph."""

import contextlib
import json
import os

import pytest
import torch
from transformers import PretrainedConfig
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op
from tensorrt_llm._torch.moe.fused_moe import (
    RenormalizeMoeRoutingMethod,
    SwigluActivation,
    create_moe,
)
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304
_TOP_K = 6
_CLAMP = 10.0
# The accuracy tests' DeepSeek-V4.1 NVFP4 export, whose routed experts were converted from MXFP4.
_CHECKPOINT = os.environ.get(
    "MEGAMOE_SCALE_CODES_CHECKPOINT", f"{llm_models_root()}/DeepSeek-V4.1-Flash-1017-NVFP4"
)
_CHECKPOINT_LAYER = 7


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


@contextlib.contextmanager
def _codes(backend: MegaMoECuteDsl, on: bool, launches: list):
    """Run with or without the codes; ``launches`` gets, per MegaMoE launch, whether it carried codes."""
    op = cute_dsl_megamoe_custom_op.run_cute_dsl_megamoe_nvfp4_blackwell

    def recording(*args, **kwargs):
        launches.append(kwargs.get("fc1_scale_codes") is not None)
        return op(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        if not on:
            patch.setattr(backend, "_scale_codes", None)
        patch.setattr(cute_dsl_megamoe_custom_op, "run_cute_dsl_megamoe_nvfp4_blackwell", recording)
        yield


def _checkpoint_experts(experts: int) -> dict:
    """The first ``experts`` routed experts of one checkpoint layer, named as ``load_weights`` takes them."""
    from safetensors import safe_open

    with open(os.path.join(_CHECKPOINT, "model.safetensors.index.json")) as fh:
        weight_map = json.load(fh)["weight_map"]
    weights = {}
    for expert in range(experts):
        for proj in ("w1", "w2", "w3"):
            for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                key = f"layers.{_CHECKPOINT_LAYER}.ffn.experts.{expert}.{proj}.{suffix}"
                with safe_open(
                    os.path.join(_CHECKPOINT, weight_map[key]), framework="pt", device="cpu"
                ) as f:
                    weights[f"{expert}.{proj}.{suffix}"] = f.get_tensor(key).cuda()
    return weights


@pytest.mark.skipif(
    get_sm_version() != 107, reason="The generation-phase MegaMoE kernel is SM107-only"
)
@pytest.mark.skipif(
    not os.path.isdir(_CHECKPOINT), reason="Needs the DeepSeek-V4.1 NVFP4 checkpoint"
)
@pytest.mark.parametrize("rows,experts", [(528, 25), (204, 24)])
def test_megamoe_weight_scale_codes_checkpoint_experts(rows: int, experts: int) -> None:
    mapping = Mapping(
        world_size=1,
        rank=0,
        gpus_per_node=1,
        tp_size=1,
        moe_ep_size=1,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            num_experts=experts,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16),
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=rows,
        moe_max_num_tokens=rows,
    )
    with torch.device("cuda", 0), torch.inference_mode():
        moe = create_moe(
            routing_method=RenormalizeMoeRoutingMethod(top_k=_TOP_K),
            model_config=model_config,
            reduce_results=False,
            activation=SwigluActivation(clamp=_CLAMP),
        )
        moe.load_weights([_checkpoint_experts(experts)])
        moe.post_load_weights()
        assert isinstance(moe.backend, MegaMoECuteDsl)
        assert moe.backend._scale_codes is not None, "the checkpoint's scales were not encoded"
        gen = torch.Generator(device="cuda").manual_seed(1702)
        x = (
            torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda", generator=gen)
            * 0.2
        )
        logits = torch.randn((rows, experts), dtype=torch.bfloat16, device="cuda", generator=gen)

        def call(on: bool):
            launches = []
            with _codes(moe.backend, on, launches):
                out = moe(x, logits, all_rank_num_tokens=[rows]).clone()
            assert launches and all(code == on for code in launches), launches
            return out

        plain, coded, plain2 = call(False), call(True), call(False)
        assert _same_bits(plain, plain2), "the plain kernel is not deterministic here"
        assert _same_bits(plain, coded), "the coded kernel's output differs"

        with _codes(moe.backend, True, []):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = moe(x, logits, all_rank_num_tokens=[rows])
        x.copy_(
            torch.randn((rows, _HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda", generator=gen)
            * 0.2
        )
        expected = call(False)
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert _same_bits(captured, expected), "the coded graph replay differs"
