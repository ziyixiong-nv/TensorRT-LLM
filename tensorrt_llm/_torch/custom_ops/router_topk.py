# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MoE routing that the router GEMM's launch already did, in place of the router logits."""

from __future__ import annotations

from typing import List, Sequence

import torch


class RouterTopK:
    """``routing_method.apply`` of the router logits: int32 ``ids`` and FP32 ``weights``, ``[M, top_k]``.

    It supports only the row slicing and splitting a MoE scheduler applies to logits.
    """

    __slots__ = ("ids", "weights")

    def __init__(self, ids: torch.Tensor, weights: torch.Tensor):
        if ids.dtype != torch.int32 or weights.dtype != torch.float32 or ids.shape != weights.shape:
            raise ValueError(
                f"expected int32 ids and FP32 weights of one shape, got {ids.dtype} "
                f"{tuple(ids.shape)} and {weights.dtype} {tuple(weights.shape)}"
            )
        self.ids = ids
        self.weights = weights

    @property
    def shape(self) -> torch.Size:
        return self.ids.shape

    def __getitem__(self, rows: slice) -> "RouterTopK":
        if not isinstance(rows, slice):
            raise TypeError("router top-k takes row slices only")
        return RouterTopK(self.ids[rows], self.weights[rows])

    def split(self, sizes: Sequence[int]) -> List["RouterTopK"]:
        sizes = list(sizes)
        return [RouterTopK(i, w) for i, w in zip(self.ids.split(sizes), self.weights.split(sizes))]
