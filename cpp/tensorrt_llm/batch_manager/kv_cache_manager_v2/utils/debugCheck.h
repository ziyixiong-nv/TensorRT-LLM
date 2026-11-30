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

#pragma once

#include "tensorrt_llm/common/assert.h"

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{
extern bool const gDebug; // Defined in common.cpp from DebugConfig::isCheckDebugEnabled().
} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2

// TLLM_CHECK_DEBUG / TLLM_CHECK_DEBUG_WITH_INFO gated on the package's cached flag: a load per check instead of an
// out-of-line call, which per-page paths make thousands of times per request.
#define KVCM2_CHECK_DEBUG(val)                                                                                         \
    do                                                                                                                 \
    {                                                                                                                  \
        if (TLLM_UNLIKELY(::tensorrt_llm::batch_manager::kv_cache_manager_v2::gDebug))                                 \
        {                                                                                                              \
            TLLM_CHECK(val);                                                                                           \
        }                                                                                                              \
    } while (0)

#define KVCM2_CHECK_DEBUG_WITH_INFO(val, info, ...)                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (TLLM_UNLIKELY(::tensorrt_llm::batch_manager::kv_cache_manager_v2::gDebug))                                 \
        {                                                                                                              \
            TLLM_CHECK_WITH_INFO(val, info, ##__VA_ARGS__);                                                            \
        }                                                                                                              \
    } while (0)
