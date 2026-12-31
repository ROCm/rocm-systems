// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// Tool half of the function-based ROCTx range-replay sample.
//
// Matches ranges by data->range_name ("step_chain" -> 4 passes, "setup" -> opt out) instead of a
// hardcoded numeric range_id. When RR_EXPECT_REPLAY=0 (used by range-replay-roctx-disabled),
// verifies that a binary compiled with -DROCTX_DISABLE_RANGE_REPLAY never triggers replay.

#include "client.hpp"

#include <rocprofiler-sdk/registration.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
constexpr uint64_t kPasses = 4;

rocprofiler_context_id_t g_ctx{0};

std::atomic<int>      g_target_configs{0};
std::atomic<int>      g_setup_configs{0};
std::atomic<int>      g_passes{0};
std::atomic<int>      g_target_closes{0};
std::atomic<int>      g_setup_closes{0};
std::atomic<uint64_t> g_last_pass{0};
std::atomic<uint64_t> g_dispatch_count{0};
std::atomic<int>      g_status{ROCPROFILER_RANGE_REPLAY_STATUS_LAST};
std::atomic<uint64_t> g_divergence{0};
std::atomic<bool>     g_agent_bound{false};
std::atomic<int>      g_name_mismatches{0};

uint64_t pass_count(uint64_t, rocprofiler_user_data_t) { return kPasses; }

void
range_replay_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY) return;

    auto* data = static_cast<rocprofiler_callback_tracing_range_replay_data_t*>(record.payload);
    if(data == nullptr || data->range_name == nullptr) return;

    const bool is_target = std::strcmp(data->range_name, "step_chain") == 0;
    const bool is_setup  = std::strcmp(data->range_name, "setup") == 0;

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CONFIG &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        if(is_target)
        {
            data->pass_count_cb = pass_count;
            g_target_configs.fetch_add(1);
        }
        else if(is_setup)
        {
            // Leave pass_count_cb == nullptr to opt "setup" out of replay.
            g_setup_configs.fetch_add(1);
        }
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_PASS &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        if(!is_target) g_name_mismatches.fetch_add(1);
        fprintf(stderr,
                "[roctx-client] range='%s' pass %lu / %lu dispatches=%lu\n",
                data->range_name,
                static_cast<unsigned long>(data->current_pass),
                static_cast<unsigned long>(data->total_passes),
                static_cast<unsigned long>(data->dispatch_count));
        g_passes.fetch_add(1);
        g_last_pass.store(data->current_pass);
        g_dispatch_count.store(data->dispatch_count);
        if(data->agent_id.handle != 0) g_agent_bound.store(true);
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CLOSE &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        fprintf(stderr,
                "[roctx-client] close range='%s' status=%s dispatches=%lu divergence=%lu\n",
                data->range_name,
                status_name(data->status),
                static_cast<unsigned long>(data->dispatch_count),
                static_cast<unsigned long>(data->divergence_count));
        if(is_target)
        {
            g_target_closes.fetch_add(1);
            g_status.store(data->status);
            g_divergence.store(data->divergence_count);
        }
        else if(is_setup)
        {
            g_setup_closes.fetch_add(1);
        }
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
    const auto* expect_env = std::getenv("RR_EXPECT_REPLAY");
#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    const bool expect_replay = (expect_env == nullptr || std::strcmp(expect_env, "0") != 0);
#else
    (void) expect_env;
    const bool expect_replay = false;
#endif

    fprintf(stderr,
            "[roctx-client] expect_replay=%d target_configs=%d passes=%d target_closes=%d "
            "setup_configs=%d setup_closes=%d status=%s\n",
            static_cast<int>(expect_replay),
            g_target_configs.load(),
            g_passes.load(),
            g_target_closes.load(),
            g_setup_configs.load(),
            g_setup_closes.load(),
            status_name(static_cast<rocprofiler_range_replay_status_t>(g_status.load())));

    bool ok = true;
    if(expect_replay)
    {
        const auto expected_passes = static_cast<int>(kPasses - 1);
        ok                         = ok && g_target_configs.load() == 1;
        ok                         = ok && g_target_closes.load() == 1;
        ok                         = ok && g_setup_configs.load() == 1;
        ok                         = ok && g_setup_closes.load() == 1;
        ok                         = ok && g_passes.load() == expected_passes;
        ok                         = ok && g_last_pass.load() == kPasses - 1;
        ok = ok && g_status.load() == ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED;
        ok = ok && g_dispatch_count.load() == kRangeDispatches;
        ok = ok && g_agent_bound.load();
        ok = ok && g_divergence.load() == 0;
        ok = ok && g_name_mismatches.load() == 0;
    }
    else
    {
        ok = ok && g_target_configs.load() == 0;
        ok = ok && g_target_closes.load() == 0;
        ok = ok && g_setup_configs.load() == 0;
        ok = ok && g_setup_closes.load() == 0;
        ok = ok && g_passes.load() == 0;
    }

    if(!ok)
    {
        fprintf(stderr, "[roctx-client] FAIL\n");
        std::abort();
    }
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t priority, rocprofiler_client_id_t* id)
{
    if(priority > 0) return nullptr;
    id->name        = "range-replay-roctx";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}
