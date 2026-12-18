// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// Tool half of the RCCL function-based ROCTx host range-replay sample.

#include "client.hpp"

#include <rocprofiler-sdk/registration.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
constexpr uint64_t    kPasses              = 4;
constexpr const char* kRcclSampleRangeName = "rccl_allreduce_step";

rocprofiler_context_id_t g_ctx{0};

std::atomic<int>      g_configs{0};
std::atomic<int>      g_passes{0};
std::atomic<int>      g_closes{0};
std::atomic<uint64_t> g_dispatches{0};
std::atomic<uint64_t> g_divergence{UINT64_MAX};
std::atomic<int>      g_status{ROCPROFILER_RANGE_REPLAY_STATUS_LAST};

uint64_t pass_count(uint64_t, rocprofiler_user_data_t) { return kPasses; }

void
range_replay_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY) return;

    auto* data = static_cast<rocprofiler_callback_tracing_range_replay_data_t*>(record.payload);
    if(data == nullptr || data->range_name == nullptr) return;
    if(std::strcmp(data->range_name, kRcclSampleRangeName) != 0) return;

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CONFIG &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        data->pass_count_cb = pass_count;
        g_configs.fetch_add(1);
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_PASS &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        g_passes.fetch_add(1);
        g_dispatches.store(data->dispatch_count);
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CLOSE &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        g_closes.fetch_add(1);
        g_status.store(data->status);
        g_dispatches.store(data->dispatch_count);
        g_divergence.store(data->divergence_count);
        fprintf(stderr,
                "[rccl-roctx-client] close range='%s' status=%s dispatches=%lu divergence=%lu\n",
                data->range_name,
                status_name(data->status),
                static_cast<unsigned long>(data->dispatch_count),
                static_cast<unsigned long>(data->divergence_count));
    }
}

int
tool_init(rocprofiler_client_finalize_t, void*)
{
    RR_CHECK(rocprofiler_create_context(&g_ctx));
    RR_CHECK(rocprofiler_configure_callback_tracing_service(
        g_ctx, ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY, nullptr, 0, range_replay_cb, nullptr));
    RR_CHECK(rocprofiler_start_context(g_ctx));
    return 0;
}

void
tool_fini(void*)
{
#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    const bool ok = g_configs.load() == 1 && g_closes.load() == 1 &&
                    g_passes.load() == static_cast<int>(kPasses - 1) &&
                    g_status.load() == ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED &&
                    g_dispatches.load() > 0 && g_divergence.load() == 0;
#else
    const bool ok = g_configs.load() == 0 && g_closes.load() == 0;
#endif
    if(!ok)
    {
        fprintf(stderr,
                "[rccl-roctx-client] FAIL configs=%d passes=%d closes=%d status=%s dispatches=%lu "
                "divergence=%lu\n",
                g_configs.load(),
                g_passes.load(),
                g_closes.load(),
                status_name(static_cast<rocprofiler_range_replay_status_t>(g_status.load())),
                static_cast<unsigned long>(g_dispatches.load()),
                static_cast<unsigned long>(g_divergence.load()));
        std::abort();
    }
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t priority, rocprofiler_client_id_t* id)
{
    if(priority > 0) return nullptr;
    id->name        = "range-replay-rccl-roctx";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}
