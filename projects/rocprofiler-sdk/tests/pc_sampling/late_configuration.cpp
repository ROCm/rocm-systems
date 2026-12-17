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
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "utils.hpp"

#include <hip/hip_runtime.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <chrono>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace
{
using dispatch_t = rocprofiler_buffer_tracing_kernel_dispatch_record_t;
using sample_t   = rocprofiler_pc_sampling_record_host_trap_v0_t;

rocprofiler_context_id_t                trace_ctx{};
rocprofiler_context_id_t                pcs_ctx{};
rocprofiler_buffer_id_t                 trace_buffer{};
rocprofiler_buffer_id_t                 pcs_buffer{};
rocprofiler_agent_id_t                  agent{};
rocprofiler_pc_sampling_configuration_t config{};

std::mutex                              records_mutex{};
std::vector<dispatch_t>                 dispatches{};
std::set<std::pair<uint64_t, uint64_t>> samples{};

void
collect(rocprofiler_context_id_t,
        rocprofiler_buffer_id_t,
        rocprofiler_record_header_t** headers,
        size_t                        count,
        void*,
        uint64_t)
{
    auto lock = std::scoped_lock{records_mutex};
    for(size_t i = 0; i < count; ++i)
    {
        const auto& header = *headers[i];
        if(header.category == ROCPROFILER_BUFFER_CATEGORY_TRACING &&
           header.kind == ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH)
            dispatches.emplace_back(*static_cast<const dispatch_t*>(header.payload));
        if(header.category == ROCPROFILER_BUFFER_CATEGORY_PC_SAMPLING &&
           header.kind == ROCPROFILER_PC_SAMPLING_RECORD_HOST_TRAP_V0_SAMPLE)
        {
            const auto& sample = *static_cast<const sample_t*>(header.payload);
            samples.emplace(sample.dispatch_id, sample.correlation_id.internal);
        }
    }
}

template <bool Sampling>
rocprofiler_tool_configure_result_t*
configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* id)
{
    id->name  = Sampling ? "late-sampler" : "kernel-tracer";
    auto init = [](rocprofiler_client_finalize_t, void*) {
        auto& ctx = Sampling ? pcs_ctx : trace_ctx;
        auto& buf = Sampling ? pcs_buffer : trace_buffer;
        ROCPROFILER_CHECK(rocprofiler_create_context(&ctx));
        ROCPROFILER_CHECK(rocprofiler_create_buffer(
            ctx, 1 << 20, 1 << 19, ROCPROFILER_BUFFER_POLICY_LOSSLESS, collect, nullptr, &buf));
        if constexpr(Sampling)
        {
            ROCPROFILER_CHECK(rocprofiler_configure_pc_sampling_service(
                ctx, agent, config.method, config.unit, config.min_interval, buf, 0));
        }
        else
        {
            ROCPROFILER_CHECK(rocprofiler_configure_buffer_tracing_service(
                ctx, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, buf));
        }
        ROCPROFILER_CHECK(rocprofiler_start_context(ctx));
        return 0;
    };
    static auto result = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t),
        init,
        [](void*) {},
        nullptr,
    };
    return &result;
}

__global__ void
sample_kernel()
{
    // Keep waves resident across many host-trap intervals.
    for(int i = 0; i < 150000; ++i)
        __builtin_amdgcn_s_sleep(1);
}

void
launch_and_wait(size_t count)
{
    for(size_t i = 0; i < count; ++i)
        sample_kernel<<<128, 64>>>();
    if(hipGetLastError() != hipSuccess || hipDeviceSynchronize() != hipSuccess)
        throw std::runtime_error{"HIP dispatch failed"};
}

void
wait_for_records(size_t count)
{
    // GPU synchronization does not wait for the SDK's completion worker.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    do
    {
        ROCPROFILER_CHECK(rocprofiler_flush_buffer(trace_buffer));
        {
            auto lock = std::scoped_lock{records_mutex};
            if(dispatches.size() >= count) return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    } while(std::chrono::steady_clock::now() < deadline);
    throw std::runtime_error{"Missing kernel dispatch records"};
}
}  // namespace

int
main()
{
    ROCPROFILER_CHECK(rocprofiler_force_configure(configure<false>));
    launch_and_wait(1);
    wait_for_records(1);
    agent       = dispatches.front().dispatch_info.agent_id;
    auto status = rocprofiler_query_pc_sampling_agent_configurations(
        agent,
        [](const auto* configs, size_t count, void* data) {
            for(size_t i = 0; i < count; ++i)
                if(configs[i].method == ROCPROFILER_PC_SAMPLING_METHOD_HOST_TRAP)
                    *static_cast<rocprofiler_pc_sampling_configuration_t*>(data) = configs[i];
            return ROCPROFILER_STATUS_SUCCESS;
        },
        &config);
    if(status == ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE ||
       status == ROCPROFILER_STATUS_ERROR_INCOMPATIBLE_KERNEL ||
       status == ROCPROFILER_STATUS_ERROR_AGENT_ARCH_NOT_SUPPORTED ||
       (status == ROCPROFILER_STATUS_SUCCESS && config.max_interval == 0))
    {
        std::cout << "PC sampling unavailable: no host trap configuration\n";
        return 0;
    }
    ROCPROFILER_CHECK(status);

    constexpr size_t launches = 4;
    ROCPROFILER_CHECK(rocprofiler_force_configure(configure<true>));
    launch_and_wait(launches);
    ROCPROFILER_CHECK(rocprofiler_stop_context(pcs_ctx));
    ROCPROFILER_CHECK(rocprofiler_flush_buffer(pcs_buffer));
    wait_for_records(1 + launches);
    ROCPROFILER_CHECK(rocprofiler_stop_context(trace_ctx));

    auto lock = std::scoped_lock{records_mutex};
    if(dispatches.size() != 1 + launches || samples.empty())
        throw std::runtime_error{"Wrong dispatch count or no PC samples"};
    auto ids    = std::set<rocprofiler_dispatch_id_t>{};
    auto traced = std::set<std::pair<uint64_t, uint64_t>>{};
    for(const auto& record : dispatches)
    {
        const auto& info = record.dispatch_info;
        if(info.dispatch_id == 0 || !ids.insert(info.dispatch_id).second ||
           info.queue_id.handle != dispatches.front().dispatch_info.queue_id.handle)
            throw std::runtime_error{"Invalid dispatch ID or unexpected queue change"};
        if(&record != &dispatches.front())
            traced.emplace(info.dispatch_id, record.correlation_id.internal);
    }
    for(const auto& sample : samples)
        if(traced.count(sample) == 0)
            throw std::runtime_error{"Sample does not match a post-configuration dispatch"};
}
