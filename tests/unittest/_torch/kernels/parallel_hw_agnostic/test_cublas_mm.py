# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import numpy as np
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize(
    "k_n",
    [(7168, 2112), (8192, 8192), (8192, 57344), (28672, 8192)],
)
@pytest.mark.parametrize(
    "m",
    [1, 8, 16],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16],
)
def test_cublas_mm(dtype, m, k_n):
    k, n = k_n
    torch.random.manual_seed(0)
    shape_x = (m, k)
    shape_w = (n, k)
    x = torch.randn(shape_x, device="cuda").to(dtype)
    w = torch.randn(shape_w, device="cuda").to(dtype)
    output = torch.ops.trtllm.cublas_mm(
        x,
        w.t(),
        bias=None,
        out_dtype=None,
    )
    ref = torch.matmul(x, w.t())
    np.testing.assert_allclose(ref.float().cpu(), output.float().cpu(), atol=0.01, rtol=0.01)


# The first and last M of each SM120 algo table range (hidden 2560: m 33-64, hidden 1536: m 17-64).
@pytest.mark.parametrize("m,k", [(33, 2560), (64, 2560), (17, 1536), (64, 1536)])
def test_cublas_mm_lm_head(m, k):
    """Gemma tied lm_head shapes, which have algo table entries on SM120."""
    n = 262144
    torch.random.manual_seed(0)
    x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
    w = (torch.randn((n, k), device="cuda") * 0.02).to(torch.bfloat16)
    output = torch.ops.trtllm.cublas_mm(x, w.t(), bias=None, out_dtype=None)
    ref = torch.matmul(x, w.t())
    torch.testing.assert_close(output.float(), ref.float(), atol=0.01, rtol=0.01)


@pytest.mark.parametrize(
    "k_n",
    [(7168, 256)],
)
@pytest.mark.parametrize(
    "m",
    [1, 8, 512, 1024],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16],
)
def test_cublas_mm_out_fp32(dtype, m, k_n):
    k, n = k_n
    torch.random.manual_seed(44)
    shape_x = (m, k)
    shape_w = (n, k)
    x = torch.randn(shape_x, device="cuda").to(dtype)
    w = torch.randn(shape_w, device="cuda").to(dtype)
    output = torch.ops.trtllm.cublas_mm(
        x,
        w.t(),
        bias=None,
        out_dtype=torch.float32,
    )
    ref = F.linear(x.float(), w.float())
    np.testing.assert_allclose(ref.float().cpu(), output.float().cpu(), atol=0.01, rtol=0.01)


@pytest.mark.parametrize("m, n, k", [(132, 4096, 1280), (528, 1280, 5120)])
def test_cublaslt_bf16_gemm(m, n, k):
    """Every heuristic tactic, ids this cuBLAS rejects, the tuned op and its graph replay all write x @ w.T
    into a row-strided output."""
    from tensorrt_llm._torch.autotuner import autotune
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import CublasLtBf16GemmRunner

    torch.random.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    ref = x.float() @ w.float().t()
    out = torch.empty(m, 3, n, device="cuda", dtype=torch.bfloat16)[:, 0]
    runner = CublasLtBf16GemmRunner(torch.bfloat16)
    tactics = runner.get_valid_tactics([x, w, out], None)
    assert tactics
    rejected = (0, 66, 1 << 30, 0, 1, 0, 0, 0, 0)
    for tactic in (-1, *tactics, rejected):
        out.zero_()
        runner([x, w, out], tactic=tactic)
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)

    with autotune():
        torch.ops.trtllm.cublaslt_bf16_gemm(x, w, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.trtllm.cublaslt_bf16_gemm(x, w, out)
    out.zero_()
    graph.replay()
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    test_cublas_mm(torch.float16, 12, (8192, 10240))
