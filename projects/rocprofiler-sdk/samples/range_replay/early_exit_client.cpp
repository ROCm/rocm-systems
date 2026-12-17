// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// A tool that does not know in advance how many passes it needs. pass_count_cb returns 0, which
// asks for open-ended re-execution, and replay_continue_cb is consulted after every re-executed
// pass: it returns non-zero to keep going and zero to stop. Here it stops once enough passes have
// run, the way a tool would stop once a measurement has converged.

#include "client.hpp"

#include <rocprofiler-sdk/registration.h>

#include <atomic>
#include <cstdint>

namespace
{
// Re-executed passes to run before replay_continue_cb says stop. Pass 0, the application's own
// execution, is not counted.
constexpr uint64_t kStopAfterPass = 2;

rocprofiler_context_id_t g_ctx{0};

std::atomic<int>      g_configs{0};
std::atomic<int>      g_passes{0};
std::atomic<int>      g_closes{0};
std::atomic<uint64_t> g_last_pass{0};
std::atomic<uint64_t> g_total_passes_seen{UINT64_MAX};
std::atomic<int>      g_status{ROCPROFILER_RANGE_REPLAY_STATUS_LAST};

// 0 means open-ended: the SDK keeps re-executing for as long as replay_continue_cb says to.
uint64_t pass_count(uint64_t, rocprofiler_user_data_t) { return 0; }

int
replay_continue(uint64_t, uint64_t current_pass, uint64_t, rocprofiler_user_data_t)
{
    return current_pass < kStopAfterPass ? 1 : 0;
}

void
range_replay_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY) return;

    auto* data = static_cast<rocprofiler_callback_tracing_range_replay_data_t*>(record.payload);
    if(data->range_id != kRangeId) return;
    if(record.phase != ROCPROFILER_CALLBACK_PHASE_ENTER) return;

    switch(record.operation)
    {
        case ROCPROFILER_RANGE_REPLAY_CONFIG:
            data->pass_count_cb      = pass_count;
            data->replay_continue_cb = replay_continue;
            data->host_replay        = 1;
            g_configs.fetch_add(1);
            break;
        case ROCPROFILER_RANGE_REPLAY_PASS:
            fprintf(
                stderr, "[early-exit] pass %lu\n", static_cast<unsigned long>(data->current_pass));
            g_passes.fetch_add(1);
            g_last_pass.store(data->current_pass);
            g_total_passes_seen.store(data->total_passes);
            break;
        case ROCPROFILER_RANGE_REPLAY_CLOSE:
            fprintf(stderr, "[early-exit] close status=%s\n", status_name(data->status));
            g_closes.fetch_add(1);
            g_status.store(data->status);
            break;
        default: break;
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
    fprintf(stderr,
            "[early-exit] configs=%d passes=%d (expected %lu) closes=%d status=%s\n",
            g_configs.load(),
            g_passes.load(),
            static_cast<unsigned long>(kStopAfterPass),
            g_closes.load(),
            status_name(static_cast<rocprofiler_range_replay_status_t>(g_status.load())));

    bool ok = true;
    ok      = ok && g_configs.load() == 1;
    ok      = ok && g_closes.load() == 1;
    // The loop ran exactly as long as replay_continue_cb allowed, and an open-ended range does not
    // report a total.
    ok = ok && g_passes.load() == static_cast<int>(kStopAfterPass);
    ok = ok && g_last_pass.load() == kStopAfterPass;
    ok = ok && g_total_passes_seen.load() == 0;
    ok = ok && g_status.load() == ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED;

    if(!ok)
    {
        fprintf(stderr, "[early-exit] FAIL\n");
        std::abort();
    }
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t priority, rocprofiler_client_id_t* id)
{
    if(priority > 0) return nullptr;
    id->name        = "range-replay-early-exit";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}
