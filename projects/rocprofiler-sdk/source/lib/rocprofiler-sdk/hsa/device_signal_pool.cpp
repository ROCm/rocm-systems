// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "lib/rocprofiler-sdk/hsa/device_signal_pool.hpp"

#include "lib/common/logging.hpp"

#include <array>
#include <cstddef>
#include <mutex>
#include <new>
#include <vector>

namespace rocprofiler
{
namespace hsa
{
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x17
struct device_signal_pool
{
    device_signal_pool(hsa_agent_t           gpu,
                       const CoreApiTable&   core_api,
                       const AmdExtTable&    ext_api,
                       hsa_amd_memory_pool_t memory_pool)
    : agent{gpu}
    , core{core_api}
    , ext{ext_api}
    , memory{memory_pool}
    {}

    hsa_agent_t                         agent;
    const CoreApiTable&                 core;
    const AmdExtTable&                  ext;
    hsa_amd_memory_pool_t               memory;
    std::mutex                          mutex    = {};
    bool                                closed   = false;
    bool                                can_grow = true;
    std::vector<hsa_signal_t>           free     = {};
    std::vector<hsa_amd_signal_batch_t> batches  = {};
};
#endif

std::shared_ptr<device_signal_pool>
create_device_signal_pool(hsa_agent_t agent, const CoreApiTable& core, const AmdExtTable& ext)
{
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x17
    // The SDK's internal tables are zero-filled, size-bounded copies. Check
    // both the extent and the entries: an older runtime need not supply them.
    constexpr auto required_size = offsetof(AmdExtTable, hsa_amd_signal_batch_destroy_fn) +
                                   sizeof(ext.hsa_amd_signal_batch_destroy_fn);
    if(ext.version.major_id != HSA_AMD_EXT_API_TABLE_MAJOR_VERSION ||
       ext.version.minor_id < required_size || !ext.hsa_amd_signal_batch_create_fn ||
       !ext.hsa_amd_signal_batch_destroy_fn || !ext.hsa_amd_agent_iterate_memory_pools_fn ||
       !ext.hsa_amd_memory_pool_get_info_fn || !core.hsa_signal_store_screlease_fn ||
       !core.hsa_signal_destroy_fn)
        return {};

    struct search_data
    {
        const AmdExtTable&    ext;
        hsa_amd_memory_pool_t memory;
    };
    auto search = search_data{ext, {}};
    auto visit  = [](hsa_amd_memory_pool_t pool, void* data) {
        auto& self    = *static_cast<search_data*>(data);
        bool  capable = false;
        if(self.ext.hsa_amd_memory_pool_get_info_fn(
               pool, HSA_AMD_MEMORY_POOL_INFO_SIGNAL_CAPABLE, &capable) == HSA_STATUS_SUCCESS &&
           capable)
        {
            self.memory = pool;
            return HSA_STATUS_INFO_BREAK;
        }
        return HSA_STATUS_SUCCESS;
    };
    auto status = ext.hsa_amd_agent_iterate_memory_pools_fn(agent, visit, &search);
    if((status == HSA_STATUS_INFO_BREAK || status == HSA_STATUS_SUCCESS) &&
       search.memory.handle != 0)
        return std::make_shared<device_signal_pool>(agent, core, ext, search.memory);
#else
    (void) agent;
    (void) core;
    (void) ext;
#endif
    return {};
}

hsa_signal_t
acquire_device_signal(device_signal_pool& pool)
{
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x17
    std::lock_guard<std::mutex> lk{pool.mutex};
    if(pool.closed) return {};

    if(pool.free.empty())
    {
        if(!pool.can_grow) return {};
        constexpr size_t  count   = 1024;
        static const auto initial = [] {
            std::array<hsa_signal_value_t, count> values{};
            values.fill(1);
            return values;
        }();

        // Reserve *before* acquiring any ROCr resources. Even when all the
        // outstanding batches return at once, returning a signal must not allocate.
        try
        {
            pool.batches.reserve(pool.batches.size() + 1);
            pool.free.reserve(count * (pool.batches.size() + 1));
            pool.free.resize(count);
        } catch(const std::bad_alloc&)
        {
            pool.can_grow = false;
            return {};
        }
        hsa_amd_signal_batch_t batch{};
        auto                   status = pool.ext.hsa_amd_signal_batch_create_fn(count,
                                                              initial.data(),
                                                              1,
                                                              &pool.agent,
                                                              HSA_AMD_SIGNAL_AMD_GPU_ONLY,
                                                              pool.memory,
                                                              &batch,
                                                              pool.free.data());
        if(status != HSA_STATUS_SUCCESS)
        {
            pool.free.clear();
            pool.can_grow = false;
            // Still reuse earlier batches as their kernels retire. Do not retry
            // a failing allocation for every packet of a large graph.
            ROCP_INFO << "Device timing signal allocation failed for HSA agent "
                      << pool.agent.handle << " (status " << status
                      << "); using host signals for overflow";
            return {};
        }
        if(pool.batches.empty())
            ROCP_INFO << "Using device-local kernel timing signals for HSA agent "
                      << pool.agent.handle;
        pool.batches.push_back(batch);
    }

    auto signal = pool.free.back();
    pool.free.pop_back();
    // Use ROCr's store, which flushes host writes where required. A host
    // atomic increment on GPU memory is not supported on all interconnects.
    pool.core.hsa_signal_store_screlease_fn(signal, 1);
    return signal;
#else
    (void) pool;
    return {};
#endif
}

void
release_device_signal(device_signal_pool& pool, hsa_signal_t signal)
{
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x17
    std::lock_guard<std::mutex> lk{pool.mutex};
    if(!pool.closed) pool.free.push_back(signal);
#else
    (void) pool;
    (void) signal;
#endif
}

void
close_device_signal_pool(device_signal_pool& pool)
{
#if HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x17
    std::lock_guard<std::mutex> lk{pool.mutex};
    if(pool.closed) return;
    pool.closed = true;
    // A member not returned to the free list may still be written by the
    // GPU. Dropping the batch handle does NOT free its surviving members.
    for(auto signal : pool.free)
    {
        auto status = pool.core.hsa_signal_destroy_fn(signal);
        ROCP_WARNING_IF(status != HSA_STATUS_SUCCESS)
            << "Failed to destroy device timing signal: " << status;
    }
    for(auto batch : pool.batches)
    {
        auto status = pool.ext.hsa_amd_signal_batch_destroy_fn(batch);
        ROCP_WARNING_IF(status != HSA_STATUS_SUCCESS)
            << "Failed to destroy device signal batch: " << status;
    }
    pool.free.clear();
    pool.batches.clear();
#else
    (void) pool;
#endif
}
}  // namespace hsa
}  // namespace rocprofiler
