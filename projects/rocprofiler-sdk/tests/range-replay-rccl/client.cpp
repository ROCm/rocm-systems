// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// Tool client for RCCL host range replay integration test.
//
// Drives replay for both:
//  1. Function-based ROCTx range ("rccl_roctx_allreduce") via roctxRangePushA / roctxRangePop /
//     roctxTrackHostMemory (primary API).
//  2. Macro/sigsetjmp range (kRcclMacroRangeId) as the side equivalence option.
//
// Verifies REPLAYED close status, exact pass count, non-zero dispatch count, and zero divergence
// under ROCPROFILER_RANGE_REPLAY_VERIFY=1 (confirming both coarse-grained devComm and fine-grained
// P2P channel rings + host tracked state rewind identically across all GPUs).

#include "range.hpp"

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/experimental/range_replay.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
rocprofiler_context_id_t g_ctx{0};
uint64_t                 g_passes = 4;

struct range_obs_t
{
    std::atomic<int>      configs{0};
    std::atomic<int>      pass_enters{0};
    std::atomic<int>      pass_exits{0};
    std::atomic<int>      closes{0};
    std::atomic<int>      status{ROCPROFILER_RANGE_REPLAY_STATUS_LAST};
    std::atomic<uint64_t> dispatch_count{0};
    std::atomic<uint64_t> divergence{UINT64_MAX};
    std::atomic<bool>     agent_bound{false};
};

range_obs_t g_roctx_obs{};
range_obs_t g_macro_obs{};

const char*
status_name(rocprofiler_range_replay_status_t status)
{
    switch(status)
    {
        case ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED: return "REPLAYED";
        case ROCPROFILER_RANGE_REPLAY_STATUS_NO_PASS_COUNT: return "NO_PASS_COUNT";
        case ROCPROFILER_RANGE_REPLAY_STATUS_NO_DISPATCH: return "NO_DISPATCH";
        case ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH: return "CONCURRENT_DISPATCH";
        case ROCPROFILER_RANGE_REPLAY_STATUS_MEMORY_COPY_IN_RANGE: return "MEMORY_COPY_IN_RANGE";
        case ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED: return "SNAPSHOT_FAILED";
        case ROCPROFILER_RANGE_REPLAY_STATUS_ALLOCATION_CHANGED_IN_RANGE:
            return "ALLOCATION_CHANGED_IN_RANGE";
        case ROCPROFILER_RANGE_REPLAY_STATUS_CODE_OBJECT_CHANGED_IN_RANGE:
            return "CODE_OBJECT_CHANGED_IN_RANGE";
        case ROCPROFILER_RANGE_REPLAY_STATUS_FENCE_TIMEOUT: return "FENCE_TIMEOUT";
        case ROCPROFILER_RANGE_REPLAY_STATUS_HOST_JMP_NOT_SET: return "HOST_JMP_NOT_SET";
        case ROCPROFILER_RANGE_REPLAY_STATUS_UNSUPPORTED_QUEUE_PATH:
            return "UNSUPPORTED_QUEUE_PATH";
        case ROCPROFILER_RANGE_REPLAY_STATUS_LAST: break;
    }
    return "UNKNOWN";
}

uint64_t pass_count_cb(uint64_t, rocprofiler_user_data_t) { return g_passes; }

range_obs_t*
classify_range(const rocprofiler_callback_tracing_range_replay_data_t* data)
{
    if(data == nullptr) return nullptr;
    if(data->range_name != nullptr && std::strcmp(data->range_name, kRcclRoctxRangeName) == 0)
        return &g_roctx_obs;
    if(data->range_id == kRcclMacroRangeId) return &g_macro_obs;
    return nullptr;
}

void
range_replay_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY) return;

    auto* data = static_cast<rocprofiler_callback_tracing_range_replay_data_t*>(record.payload);
    auto* obs  = classify_range(data);
    if(obs == nullptr) return;

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CONFIG &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        data->pass_count_cb = pass_count_cb;
        obs->configs.fetch_add(1);
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_PASS)
    {
        if(record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
        {
            obs->pass_enters.fetch_add(1);
            obs->dispatch_count.store(data->dispatch_count);
            if(data->agent_id.handle != 0) obs->agent_bound.store(true);
        }
        else if(record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT)
        {
            obs->pass_exits.fetch_add(1);
        }
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CLOSE &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        obs->closes.fetch_add(1);
        obs->status.store(data->status);
        obs->dispatch_count.store(data->dispatch_count);
        obs->divergence.store(data->divergence_count);
        fprintf(stderr,
                "[rr-rccl] close range=%s id=%lu status=%s dispatches=%lu divergence=%lu\n",
                data->range_name != nullptr ? data->range_name : "<macro>",
                static_cast<unsigned long>(data->range_id),
                status_name(data->status),
                static_cast<unsigned long>(data->dispatch_count),
                static_cast<unsigned long>(data->divergence_count));
    }
}

bool
check_obs(const char* label, const range_obs_t& obs, bool expect_replay)
{
    bool ok = true;
    if(expect_replay)
    {
        const int expected_replayed_passes = static_cast<int>(g_passes - 1);
        ok                                 = ok && obs.configs.load() == 1;
        ok                                 = ok && obs.closes.load() == 1;
        ok = ok && obs.pass_enters.load() == expected_replayed_passes;
        ok = ok && obs.pass_exits.load() == expected_replayed_passes;
        ok = ok && obs.status.load() == ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED;
        ok = ok && obs.dispatch_count.load() > 0;
        ok = ok && obs.agent_bound.load();
        ok = ok && obs.divergence.load() == 0;
    }
    else
    {
        ok = ok && obs.configs.load() == 0;
        ok = ok && obs.closes.load() == 0;
    }
    if(!ok)
    {
        fprintf(stderr,
                "[rr-rccl] FAIL (%s): configs=%d closes=%d pass_enters=%d pass_exits=%d "
                "status=%s dispatches=%lu divergence=%lu agent_bound=%d\n",
                label,
                obs.configs.load(),
                obs.closes.load(),
                obs.pass_enters.load(),
                obs.pass_exits.load(),
                status_name(static_cast<rocprofiler_range_replay_status_t>(obs.status.load())),
                static_cast<unsigned long>(obs.dispatch_count.load()),
                static_cast<unsigned long>(obs.divergence.load()),
                static_cast<int>(obs.agent_bound.load()));
    }
    return ok;
}

int
tool_init(rocprofiler_client_finalize_t, void*)
{
    if(const char* v = std::getenv("RR_RCCL_PASSES"); v != nullptr && *v != '\0')
    {
        const auto parsed = std::strtoull(v, nullptr, 10);
        if(parsed >= 2 && parsed <= static_cast<unsigned long long>(kRcclMaxPasses))
            g_passes = static_cast<uint64_t>(parsed);
    }

    if(rocprofiler_create_context(&g_ctx) != ROCPROFILER_STATUS_SUCCESS) return -1;
    if(rocprofiler_configure_callback_tracing_service(g_ctx,
                                                      ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY,
                                                      nullptr,
                                                      0,
                                                      range_replay_cb,
                                                      nullptr) != ROCPROFILER_STATUS_SUCCESS)
        return -1;
    if(rocprofiler_start_context(g_ctx) != ROCPROFILER_STATUS_SUCCESS) return -1;
    return 0;
}

void
tool_fini(void*)
{
#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    constexpr bool expect_roctx_replay = true;
#else
    constexpr bool expect_roctx_replay = false;
#endif
    const bool ok_roctx = check_obs("roctx", g_roctx_obs, expect_roctx_replay);
    const bool ok_macro = check_obs("macro", g_macro_obs, true);
    if(ok_roctx && ok_macro)
    {
        printf("[rr-rccl] PASS\n");
    }
    else
    {
        fprintf(stderr, "[rr-rccl] FAIL\n");
        std::abort();
    }
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t priority, rocprofiler_client_id_t* id)
{
    if(priority > 0) return nullptr;
    id->name        = "range-replay-rccl-client";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}
