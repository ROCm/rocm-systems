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

/**
 * @file tests/kernel-replay-rccl/client.cpp
 *
 * @brief Client tool for the RCCL kernel replay integration test.
 *
 * Replays every RCCL collective kernel (identified via code-object kernel symbol lookup) for three
 * passes and verifies at finalization that every participating GPU replayed at least
 * KR_RCCL_LAUNCHES collective dispatches with three passes each and balanced CONFIG enter/exit
 * callbacks.
 */

#include <rocprofiler-sdk/experimental/kernel_replay.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace
{
constexpr uint64_t kPasses = 3;

struct agent_counts_t
{
    uint64_t replays      = 0;
    uint64_t config_exits = 0;
    uint64_t passes       = 0;
};

rocprofiler_context_id_t                  g_context{0};
std::mutex                                g_mutex{};
std::unordered_map<uint64_t, std::string> g_kernel_names{};
std::map<uint64_t, agent_counts_t>        g_counts{};

bool
is_rccl_kernel_name(std::string_view name)
{
    return name.find("ncclDevKernel_") != std::string_view::npos ||
           name.find("ncclSymk") != std::string_view::npos ||
           name.find("ncclGenk") != std::string_view::npos ||
           name.find("oneRankReduce") != std::string_view::npos ||
           name.find("ncclCeLocalReduce") != std::string_view::npos ||
           name.find("mscclKernel") != std::string_view::npos;
}

uint64_t replay_pass_count(rocprofiler_kernel_dispatch_info_t, rocprofiler_user_data_t)
{
    return kPasses;
}

void
code_object_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT ||
       record.operation != ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER ||
       record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD)
        return;

    const auto* data =
        static_cast<const rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(
            record.payload);
    if(data == nullptr || data->kernel_name == nullptr) return;

    auto lock                       = std::lock_guard{g_mutex};
    g_kernel_names[data->kernel_id] = data->kernel_name;
}

void
kernel_replay_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY) return;
    auto* p = static_cast<rocprofiler_callback_tracing_kernel_replay_data_t*>(record.payload);

    std::string name{};
    {
        auto lock = std::lock_guard{g_mutex};
        if(auto itr = g_kernel_names.find(p->dispatch_info.kernel_id); itr != g_kernel_names.end())
            name = itr->second;
    }
    if(!is_rccl_kernel_name(name)) return;

    const auto agent = p->dispatch_info.agent_id.handle;
    if(record.operation == ROCPROFILER_KERNEL_REPLAY_CONFIG &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        p->replay_pass_count = replay_pass_count;
        auto lock            = std::lock_guard{g_mutex};
        ++g_counts[agent].replays;
    }
    else if(record.operation == ROCPROFILER_KERNEL_REPLAY_CONFIG &&
            record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT)
    {
        auto lock = std::lock_guard{g_mutex};
        ++g_counts[agent].config_exits;
    }
    else if(record.operation == ROCPROFILER_KERNEL_REPLAY_PASS &&
            record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        auto lock = std::lock_guard{g_mutex};
        ++g_counts[agent].passes;
    }
}

int
tool_init(rocprofiler_client_finalize_t, void*)
{
    if(rocprofiler_create_context(&g_context) != ROCPROFILER_STATUS_SUCCESS ||
       rocprofiler_configure_callback_tracing_service(g_context,
                                                      ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT,
                                                      nullptr,
                                                      0,
                                                      code_object_cb,
                                                      nullptr) != ROCPROFILER_STATUS_SUCCESS ||
       rocprofiler_configure_callback_tracing_service(g_context,
                                                      ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY,
                                                      nullptr,
                                                      0,
                                                      kernel_replay_cb,
                                                      nullptr) != ROCPROFILER_STATUS_SUCCESS ||
       rocprofiler_start_context(g_context) != ROCPROFILER_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "[kr-rccl-client] FAIL: could not configure replay context\n");
        std::_Exit(EXIT_FAILURE);
    }
    return 0;
}

void
tool_fini(void*)
{
    const char* env_launches = std::getenv("KR_RCCL_LAUNCHES");
    const auto  min_launches = (env_launches != nullptr)
                                   ? static_cast<uint64_t>(std::strtoull(env_launches, nullptr, 10))
                                   : uint64_t{1};

    auto lock = std::lock_guard{g_mutex};
    if(g_counts.empty())
    {
        std::fprintf(stderr, "[kr-rccl-client] FAIL: no RCCL collective kernels were replayed\n");
        std::_Exit(EXIT_FAILURE);
    }

    for(const auto& [agent, c] : g_counts)
    {
        std::fprintf(stderr,
                     "[kr-rccl-client] agent=%llu replays=%llu config_exits=%llu passes=%llu\n",
                     static_cast<unsigned long long>(agent),
                     static_cast<unsigned long long>(c.replays),
                     static_cast<unsigned long long>(c.config_exits),
                     static_cast<unsigned long long>(c.passes));
        if(c.replays < min_launches || c.config_exits != c.replays ||
           c.passes != c.replays * kPasses)
        {
            std::fprintf(stderr,
                         "[kr-rccl-client] FAIL: agent %llu expected >=%llu replays with %llu "
                         "passes each (got replays=%llu exits=%llu passes=%llu)\n",
                         static_cast<unsigned long long>(agent),
                         static_cast<unsigned long long>(min_launches),
                         static_cast<unsigned long long>(kPasses),
                         static_cast<unsigned long long>(c.replays),
                         static_cast<unsigned long long>(c.config_exits),
                         static_cast<unsigned long long>(c.passes));
            std::_Exit(EXIT_FAILURE);
        }
    }
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* id)
{
    id->name        = "kernel-replay-rccl-client";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}
