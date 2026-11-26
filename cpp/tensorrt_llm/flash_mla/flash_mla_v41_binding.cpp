/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// FlashMLA's fused norm/RoPE/attention/RoPE/cast op alone, without the rest of FlashMLA's API.
#include <pybind11/pybind11.h>

void register_fused_norm_rope_attn_rope_cast_fwd(pybind11::module_& m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    register_fused_norm_rope_attn_rope_cast_fwd(m);
}
