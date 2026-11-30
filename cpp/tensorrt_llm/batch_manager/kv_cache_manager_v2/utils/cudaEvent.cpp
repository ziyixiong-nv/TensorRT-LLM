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

#include "kv_cache_manager_v2/utils/cudaEvent.h"
#include "kv_cache_manager_v2/exceptions.h"

#include <optional>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// ---------------------------------------------------------------------------
// CudaEventPool / CudaStreamPool singleton implementations
// ---------------------------------------------------------------------------

CudaEventPool::CudaEventPool()
    : SimplePool(
        []() -> CUevent
        {
            CUevent ev;
            cuCheck(cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING));
            return ev;
        },
        [](CUevent ev) { cuEventDestroy(ev); },
        /*initSize=*/1024)
{
}

CudaEventPool& CudaEventPool::instance()
{
    static CudaEventPool pool;
    return pool;
}

CudaStreamPool::CudaStreamPool()
    : SimplePool(
        []() -> CUstream
        {
            CUstream s;
            cuCheck(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
            return s;
        },
        [](CUstream s) { cuStreamDestroy(s); },
        /*initSize=*/128)
{
}

CudaStreamPool& CudaStreamPool::instance()
{
    static CudaStreamPool pool;
    return pool;
}

// ---------------------------------------------------------------------------
// CachedCudaEvent implementation
// ---------------------------------------------------------------------------

CachedCudaEvent CachedCudaEvent::makeNull() noexcept
{
    return CachedCudaEvent{};
}

uint64_t cudaStreamId(CudaStream stream)
{
    unsigned long long id = 0;
    cuCheck(cuStreamGetId(reinterpret_cast<CUstream>(stream), &id));
    return id;
}

CachedCudaEvent::CachedCudaEvent(CudaStream stream) noexcept
{
    static std::atomic<uint64_t> serials{0};
    KVCM2_POISON_ON_EXCEPT(
        [&]()
        {
            mEvent = std::make_shared<PooledEvent>(CudaEventPool::instance().get(), cudaStreamId(stream),
                serials.fetch_add(1, std::memory_order_relaxed) + 1);
            cuCheck(cuEventRecord(mEvent->load(), reinterpret_cast<CUstream>(stream)));
        });
}

bool CachedCudaEvent::queryComplete() const
{
    CUevent event = handle();
    if (event == nullptr)
    {
        return true;
    }
    CUresult result = cuEventQuery(event);
    if (result == CUDA_SUCCESS)
    {
        close();
        return true;
    }
    if (result == CUDA_ERROR_NOT_READY)
    {
        return false;
    }
    throw CuError(result);
}

void CachedCudaEvent::synchronize() const
{
    CUevent event = handle();
    if (event == nullptr)
    {
        return;
    }
    cuCheck(cuEventSynchronize(event));
    close();
}

void CachedCudaEvent::waitInStream(CudaStream stream) const
{
    ReadyEvent const event = toWait();
    if (event.handle == nullptr || event.streamId == cudaStreamId(stream))
    {
        return;
    }
    cuCheck(cuStreamWaitEvent(reinterpret_cast<CUstream>(stream), event.handle, 0));
}

void streamWaitReadyEvents(CudaStream stream, std::vector<ReadyEvent> const& events)
{
    std::vector<CUevent> handles;
    handles.reserve(events.size());
    std::optional<uint64_t> waiter;
    for (auto const& event : events)
    {
        if (event.handle == nullptr)
            continue;
        if (!waiter)
            waiter = cudaStreamId(stream);
        if (event.streamId != *waiter)
            handles.push_back(event.handle);
    }
    streamWaitEvents(stream, std::move(handles));
}

void CachedCudaEvent::close() const noexcept
{
    if (mEvent)
    {
        mEvent->retire();
    }
}

// ---------------------------------------------------------------------------
// CachedCudaStream implementation
// ---------------------------------------------------------------------------

CachedCudaStream::CachedCudaStream()
    : mPoolItem(CudaStreamPool::instance().get())
{
}

CachedCudaEvent CachedCudaStream::recordEvent() noexcept
{
    return CachedCudaEvent{reinterpret_cast<CudaStream>(handle())};
}

void CachedCudaStream::synchronize()
{
    cuCheck(cuStreamSynchronize(handle()));
}

// ---------------------------------------------------------------------------
// TemporaryCudaStream implementation
// ---------------------------------------------------------------------------

TemporaryCudaStream::TemporaryCudaStream(std::vector<CUevent> priorEvents)
    : mStream()
{
    CudaStream cs = reinterpret_cast<CudaStream>(mStream.handle());
    streamWaitEvents(cs, std::move(priorEvents));
}

// ---------------------------------------------------------------------------
// mergeEvents — merge multiple CUDA events into one.
// Mirrors Python's merge_events() in _utils.py.
// ---------------------------------------------------------------------------

namespace
{

// The latest merges, keyed by the serials of their live events: every page a request releases
// carries the same readers' finish events, so its pages would otherwise merge one set each.
class MergeMemo
{
public:
    static MergeMemo& instance()
    {
        static MergeMemo memo;
        return memo;
    }

    std::optional<CachedCudaEvent> find(std::vector<uint64_t> const& key)
    {
        std::lock_guard<std::mutex> const lock(mMutex);
        for (auto const& [serials, merged] : mEntries)
        {
            if (serials == key)
            {
                return merged;
            }
        }
        return std::nullopt;
    }

    void insert(std::vector<uint64_t> key, CachedCudaEvent const& merged)
    {
        std::lock_guard<std::mutex> const lock(mMutex);
        if (mEntries.size() < kEntries)
        {
            mEntries.emplace_back(std::move(key), merged);
            return;
        }
        mEntries[mNext] = {std::move(key), merged};
        mNext = (mNext + 1) % kEntries;
    }

private:
    static constexpr size_t kEntries = 8;
    std::mutex mMutex;
    std::vector<std::pair<std::vector<uint64_t>, CachedCudaEvent>> mEntries;
    size_t mNext = 0;
};

} // namespace

CachedCudaEvent mergeEvents(CachedCudaEvent* events, size_t count)
{
    // A single live event is returned as is rather than merged, so track one live event and
    // how many distinct ones there are.
    CachedCudaEvent* onlyLive = nullptr;
    size_t numLive = 0;
    auto const countLive = [&]()
    {
        onlyLive = nullptr;
        numLive = 0;
        for (size_t i = 0; i < count; ++i)
        {
            CUevent const handle = events[i].handle();
            if (handle != nullptr
                && std::none_of(events, events + i, [handle](auto const& prior) { return prior.handle() == handle; }))
            {
                ++numLive;
                onlyLive = &events[i];
            }
        }
    };
    countLive();
    if (numLive == 0)
        return CachedCudaEvent::makeNull();
    if (numLive == 1)
        return std::move(*onlyLive);
    std::vector<uint64_t> key;
    key.reserve(count);
    for (size_t i = 0; i < count; ++i)
    {
        if (!events[i].isClosed())
            key.push_back(events[i].serial());
    }
    std::sort(key.begin(), key.end());
    key.erase(std::unique(key.begin(), key.end()), key.end());
    if (auto merged = MergeMemo::instance().find(key))
        return std::move(*merged);
    // A merge costs a pooled stream, a wait per event and a record. Completed events order
    // nothing: dropping them leaves a released page with its owner's finish event alone.
    for (size_t i = 0; i < count; ++i)
        (void) events[i].queryComplete();
    countLive();
    CachedCudaEvent merged = CachedCudaEvent::makeNull();
    if (numLive == 1)
    {
        merged = *onlyLive;
    }
    else if (numLive > 1)
    {
        // Multiple live events: merge via TemporaryCudaStream. Closed events yield a null handle,
        // which streamWaitEvents drops.
        std::vector<CUevent> priors;
        priors.reserve(count);
        for (size_t i = 0; i < count; ++i)
            priors.push_back(events[i].handle());
        TemporaryCudaStream tempStream(std::move(priors));
        {
            auto scope = tempStream.enter();
        }
        merged = tempStream.takeFinishEvent();
    }
    MergeMemo::instance().insert(std::move(key), merged);
    return merged;
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
