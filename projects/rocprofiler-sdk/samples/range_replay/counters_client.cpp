// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// The reason to replay a range: a GPU exposes only a few hardware counters per run, so a tool that
// wants more collects a different counter on each pass over the same range.
//
// Pass 0 is the application's own execution and passes 1..N-1 are host re-executions, and every
// one of them dispatches the range's kernels again. The dispatch counting service asks this tool
// for a counter configuration on every dispatch; the tool answers with the counter that belongs to
// the pass the dispatch is in. The PASS callback runs on the application's thread just before each
// re-execution, so a thread-local pass index is enough to tell which pass a dispatch belongs to.

#include "client.hpp"

#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/registration.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
constexpr uint64_t kPasses = 4;

// One counter per pass. With more passes than names the list wraps around.
constexpr auto kCounterNames =
    std::array<const char*, 3>{"SQ_WAVES", "GRBM_COUNT", "GRBM_GUI_ACTIVE"};

rocprofiler_context_id_t g_replay_ctx{0};
rocprofiler_context_id_t g_counters_ctx{0};

std::atomic<bool>     g_in_range{false};
std::atomic<int>      g_configs{0};
std::atomic<int>      g_closes{0};
std::atomic<int>      g_status{ROCPROFILER_RANGE_REPLAY_STATUS_LAST};
std::atomic<int>      g_records_by_pass[kPasses] = {};
thread_local uint64_t tl_pass                    = 0;

rocprofiler_counter_config_id_t
config_for_pass(rocprofiler_agent_id_t agent, uint64_t pass)
{
    static auto mutex = std::mutex{};
    static auto cache = std::unordered_map<uint64_t, rocprofiler_counter_config_id_t>{};

    const auto name = kCounterNames[pass % kCounterNames.size()];
    const auto key  = (agent.handle << 8) | (pass % kCounterNames.size());
    {
        auto lock = std::lock_guard<std::mutex>{mutex};
        if(auto itr = cache.find(key); itr != cache.end()) return itr->second;
    }

    auto all = std::vector<rocprofiler_counter_id_t>{};
    RR_CHECK(rocprofiler_iterate_agent_supported_counters(
        agent,
        [](rocprofiler_agent_id_t, rocprofiler_counter_id_t* counters, size_t count, void* data) {
            auto* out = static_cast<std::vector<rocprofiler_counter_id_t>*>(data);
            out->insert(out->end(), counters, counters + count);
            return ROCPROFILER_STATUS_SUCCESS;
        },
        &all));

    auto want = std::vector<rocprofiler_counter_id_t>{};
    for(auto counter : all)
    {
        auto info = rocprofiler_counter_info_v0_t{};
        RR_CHECK(
            rocprofiler_query_counter_info(counter, ROCPROFILER_COUNTER_INFO_VERSION_0, &info));
        if(info.name != nullptr && std::string{info.name} == name) want.emplace_back(counter);
    }
    // A GPU that does not expose the counter still gets collected, with whatever it does expose.
    if(want.empty()) want.emplace_back(all.front());

    auto config = rocprofiler_counter_config_id_t{.handle = 0};
    RR_CHECK(rocprofiler_create_counter_config(agent, want.data(), want.size(), &config));
    {
        auto lock = std::lock_guard<std::mutex>{mutex};
        cache.emplace(key, config);
    }
    return config;
}

uint64_t pass_count(uint64_t, rocprofiler_user_data_t) { return kPasses; }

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
            data->pass_count_cb = pass_count;
            data->host_replay   = 1;
            tl_pass             = 0;
            g_in_range.store(true);
            g_configs.fetch_add(1);
            break;
        case ROCPROFILER_RANGE_REPLAY_PASS: tl_pass = data->current_pass; break;
        case ROCPROFILER_RANGE_REPLAY_CLOSE:
            g_in_range.store(false);
            g_closes.fetch_add(1);
            g_status.store(data->status);
            break;
        default: break;
    }
}

// Chooses the counter for a dispatch. Only the range's own dispatches are collected: the pass is
// recorded in the dispatch's user_data so the record callback, which may run on another thread
// after the range has closed, still knows which pass the record belongs to.
void
counter_dispatch_cb(rocprofiler_dispatch_counting_service_data_t dispatch,
                    rocprofiler_counter_config_id_t*             config,
                    rocprofiler_user_data_t*                     user_data,
                    void*)
{
    if(!g_in_range.load() || dispatch.dispatch_info.workgroup_size.x != kRangeBlockX) return;

    user_data->value = tl_pass + 1;
    *config          = config_for_pass(dispatch.dispatch_info.agent_id, tl_pass);
}

void
counter_record_cb(rocprofiler_dispatch_counting_service_data_t,
                  rocprofiler_counter_record_t*,
                  size_t,
                  rocprofiler_user_data_t user_data,
                  void*)
{
    if(user_data.value == 0 || user_data.value > kPasses) return;
    g_records_by_pass[user_data.value - 1].fetch_add(1);
}

int
tool_init(rocprofiler_client_finalize_t, void*)
{
    RR_CHECK(rocprofiler_create_context(&g_replay_ctx));
    RR_CHECK(
        rocprofiler_configure_callback_tracing_service(g_replay_ctx,
                                                       ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY,
                                                       nullptr,
                                                       0,
                                                       range_replay_cb,
                                                       nullptr));

    RR_CHECK(rocprofiler_create_context(&g_counters_ctx));
    RR_CHECK(rocprofiler_configure_callback_dispatch_counting_service(
        g_counters_ctx, counter_dispatch_cb, nullptr, counter_record_cb, nullptr));

    RR_CHECK(rocprofiler_start_context(g_counters_ctx));
    RR_CHECK(rocprofiler_start_context(g_replay_ctx));
    return 0;
}

void
tool_fini(void*)
{
    bool ok = g_configs.load() == 1 && g_closes.load() == 1 &&
              g_status.load() == ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED;

    // Every pass dispatches the range's kernels once each, and each dispatch is collected with the
    // counter of its pass.
    for(uint64_t pass = 0; pass < kPasses; ++pass)
    {
        fprintf(stderr,
                "[counters] pass %lu counter=%s records=%d expected=%lu\n",
                static_cast<unsigned long>(pass),
                kCounterNames[pass % kCounterNames.size()],
                g_records_by_pass[pass].load(),
                static_cast<unsigned long>(kRangeDispatches));
        ok = ok && g_records_by_pass[pass].load() == static_cast<int>(kRangeDispatches);
    }

    fprintf(stderr,
            "[counters] status=%s\n",
            status_name(static_cast<rocprofiler_range_replay_status_t>(g_status.load())));
    if(!ok)
    {
        fprintf(stderr, "[counters] FAIL\n");
        std::abort();
    }
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t priority, rocprofiler_client_id_t* id)
{
    if(priority > 0) return nullptr;
    id->name        = "range-replay-counters";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}
