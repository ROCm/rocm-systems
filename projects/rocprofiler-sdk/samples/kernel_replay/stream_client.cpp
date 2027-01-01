// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// A tool for the stream application (stream.cpp). It runs every launch of the application's
// kernels three times with kernel replay, collects a different group of counters on each pass,
// and prints one line per kernel launch and pass when the application ends.

#include "client.hpp"

#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/experimental/kernel_replay.h>
#include <rocprofiler-sdk/registration.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
// One group of counters for each pass. The first two counters are in every group: a counter that
// every pass collects shows whether the passes did the same work.
constexpr uint64_t                                        kPasses = 3;
constexpr std::array<std::array<const char*, 3>, kPasses> kGroups{{
    {"SQ_WAVES", "SQ_INSTS_VALU", "GRBM_COUNT"},
    {"SQ_WAVES", "SQ_INSTS_VALU", "GRBM_GUI_ACTIVE"},
    {"SQ_WAVES", "SQ_INSTS_VALU", "SQ_INSTS_SMEM"},
}};

// What one pass of one kernel launch collected.
struct row_t
{
    uint64_t                                    dispatch_id = 0;
    uint64_t                                    kernel_id   = 0;
    uint64_t                                    pass        = 0;
    std::vector<std::pair<std::string, double>> counters    = {};
};

rocprofiler_context_id_t g_replay_ctx{0};
rocprofiler_context_id_t g_counters_ctx{0};

std::mutex                                g_mutex{};
std::unordered_map<uint64_t, std::string> g_kernel_names{};   // kernel_id -> name
std::unordered_map<uint64_t, std::string> g_counter_names{};  // counter id -> name
std::vector<row_t>                        g_rows{};

// The pass that the calling thread is in. The SDK reports it in the PASS callback.
thread_local uint64_t tl_pass = 0;

// "stream_copy" from the symbol name "_Z11stream_copyPKdPdi.kd". Empty for any other kernel.
std::string
stream_kernel_name(std::string_view symbol)
{
    const auto pos = symbol.find("stream_");
    if(pos == std::string_view::npos) return {};
    auto end = pos;
    while(end < symbol.size() && (symbol[end] == '_' || (symbol[end] >= 'a' && symbol[end] <= 'z')))
        ++end;
    return std::string{symbol.substr(pos, end - pos)};
}

bool
is_stream_kernel(uint64_t kernel_id)
{
    std::lock_guard<std::mutex> lock{g_mutex};
    return g_kernel_names.count(kernel_id) > 0;
}

// The kernels are known by name from the code object that HIP loads.
void
code_object_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT ||
       record.operation != ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER ||
       record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD)
        return;

    auto* symbol =
        static_cast<rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(
            record.payload);
    auto name = stream_kernel_name(symbol->kernel_name ? symbol->kernel_name : "");
    if(name.empty()) return;

    std::lock_guard<std::mutex> lock{g_mutex};
    g_kernel_names.emplace(symbol->kernel_id, std::move(name));
}

// The counter group of a pass, as a counter configuration for one GPU.
rocprofiler_counter_config_id_t
config_for_pass(rocprofiler_agent_id_t agent, uint64_t pass)
{
    static std::map<std::pair<uint64_t, uint64_t>, rocprofiler_counter_config_id_t> cache{};

    const auto                  key = std::make_pair(agent.handle, pass % kPasses);
    std::lock_guard<std::mutex> lock{g_mutex};
    if(auto it = cache.find(key); it != cache.end()) return it->second;

    std::vector<rocprofiler_counter_id_t> all{};
    KR_CHECK(rocprofiler_iterate_agent_supported_counters(
        agent,
        [](rocprofiler_agent_id_t, rocprofiler_counter_id_t* cs, size_t n, void* ud) {
            auto* v = static_cast<std::vector<rocprofiler_counter_id_t>*>(ud);
            v->insert(v->end(), cs, cs + n);
            return ROCPROFILER_STATUS_SUCCESS;
        },
        &all));
    if(all.empty())
    {
        fprintf(stderr, "[stream-tool] the GPU reports no counters\n");
        std::abort();
    }

    std::vector<rocprofiler_counter_id_t> want{};
    for(const char* name : kGroups.at(key.second))
    {
        for(auto id : all)
        {
            rocprofiler_counter_info_v0_t info{};
            KR_CHECK(rocprofiler_query_counter_info(id, ROCPROFILER_COUNTER_INFO_VERSION_0, &info));
            if(info.name && std::string_view{info.name} == name)
            {
                want.push_back(id);
                g_counter_names.emplace(id.handle, name);
                break;
            }
        }
    }
    // A GPU that has none of the counters of the group still gets a counter to collect.
    if(want.empty())
    {
        rocprofiler_counter_info_v0_t info{};
        KR_CHECK(
            rocprofiler_query_counter_info(all.front(), ROCPROFILER_COUNTER_INFO_VERSION_0, &info));
        want.push_back(all.front());
        g_counter_names.emplace(all.front().handle, info.name ? info.name : "counter");
    }

    // A GPU that cannot count the whole group in one pass collects the first counter of it.
    rocprofiler_counter_config_id_t cfg{.handle = 0};
    if(rocprofiler_create_counter_config(agent, want.data(), want.size(), &cfg) !=
       ROCPROFILER_STATUS_SUCCESS)
        KR_CHECK(rocprofiler_create_counter_config(agent, want.data(), 1, &cfg));

    cache.emplace(key, cfg);
    return cfg;
}

// The number of passes for a launch of the application's kernels.
uint64_t
replay_pass_count([[maybe_unused]] rocprofiler_kernel_dispatch_info_t dispatch,
                  [[maybe_unused]] rocprofiler_user_data_t            data)
{
    return kPasses;
}

// Kernel replay. CONFIG is called once for each kernel launch: the tool asks for three passes of
// the application's kernels and leaves every other launch alone. PASS is called before each pass.
void
kernel_replay_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY ||
       record.phase != ROCPROFILER_CALLBACK_PHASE_ENTER)
        return;

    auto* replay = static_cast<rocprofiler_callback_tracing_kernel_replay_data_t*>(record.payload);
    if(record.operation == ROCPROFILER_KERNEL_REPLAY_CONFIG)
    {
        tl_pass = 0;
        if(is_stream_kernel(replay->dispatch_info.kernel_id))
            replay->replay_pass_count = replay_pass_count;
    }
    else if(record.operation == ROCPROFILER_KERNEL_REPLAY_PASS)
    {
        tl_pass = replay->current_pass;
    }
}

// Called for each pass of a kernel launch, before the kernel runs: choose the counters of the
// pass, and hand the pass number to the record callback through the user data.
void
counter_dispatch_cb(rocprofiler_dispatch_counting_service_data_t dispatch,
                    rocprofiler_counter_config_id_t*             config,
                    rocprofiler_user_data_t*                     user_data,
                    void*)
{
    if(!is_stream_kernel(dispatch.dispatch_info.kernel_id)) return;
    *config          = config_for_pass(dispatch.dispatch_info.agent_id, tl_pass);
    user_data->value = tl_pass;
}

// Called when a pass of a kernel launch has completed, with the counters of that pass. A counter
// can have several records, one for each hardware instance. The tool adds them up.
void
counter_record_cb(rocprofiler_dispatch_counting_service_data_t dispatch,
                  rocprofiler_counter_record_t*                records,
                  size_t                                       count,
                  rocprofiler_user_data_t                      user_data,
                  void*)
{
    auto row        = row_t{};
    row.dispatch_id = dispatch.dispatch_info.dispatch_id;
    row.kernel_id   = dispatch.dispatch_info.kernel_id;
    row.pass        = user_data.value;

    std::lock_guard<std::mutex> lock{g_mutex};
    for(size_t i = 0; i < count; ++i)
    {
        rocprofiler_counter_id_t counter{.handle = 0};
        KR_CHECK(rocprofiler_query_record_counter_id(records[i].id, &counter));
        const auto& name = g_counter_names[counter.handle];
        auto        pos  = std::find_if(
            row.counters.begin(), row.counters.end(), [&](auto& itr) { return itr.first == name; });
        if(pos == row.counters.end())
            row.counters.emplace_back(name, records[i].counter_value);
        else
            pos->second += records[i].counter_value;
    }
    g_rows.emplace_back(std::move(row));
}

// The tool has two contexts: one for kernel replay and the names of the kernels, and one for the
// counters. Both are started here and stay active for the whole run.
int
tool_init(rocprofiler_client_finalize_t, void*)
{
    KR_CHECK(rocprofiler_create_context(&g_replay_ctx));
    KR_CHECK(
        rocprofiler_configure_callback_tracing_service(g_replay_ctx,
                                                       ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT,
                                                       nullptr,
                                                       0,
                                                       code_object_cb,
                                                       nullptr));
    KR_CHECK(
        rocprofiler_configure_callback_tracing_service(g_replay_ctx,
                                                       ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY,
                                                       nullptr,
                                                       0,
                                                       kernel_replay_cb,
                                                       nullptr));
    KR_CHECK(rocprofiler_create_context(&g_counters_ctx));
    KR_CHECK(rocprofiler_configure_callback_dispatch_counting_service(
        g_counters_ctx, counter_dispatch_cb, nullptr, counter_record_cb, nullptr));
    KR_CHECK(rocprofiler_start_context(g_counters_ctx));
    KR_CHECK(rocprofiler_start_context(g_replay_ctx));
    return 0;
}

// Print the results: one line for each kernel launch and pass, identified by the dispatch ID of
// the launch and the pass number.
void
tool_fini(void*)
{
    std::lock_guard<std::mutex> lock{g_mutex};
    std::sort(g_rows.begin(), g_rows.end(), [](const row_t& lhs, const row_t& rhs) {
        return std::make_pair(lhs.dispatch_id, lhs.pass) <
               std::make_pair(rhs.dispatch_id, rhs.pass);
    });

    auto passes_of = std::map<uint64_t, uint64_t>{};  // dispatch_id -> number of passes
    for(const auto& row : g_rows)
    {
        fprintf(stderr,
                "[stream-tool] dispatch_id=%lu kernel=%s pass=%lu",
                static_cast<unsigned long>(row.dispatch_id),
                g_kernel_names[row.kernel_id].c_str(),
                static_cast<unsigned long>(row.pass));
        for(const auto& counter : row.counters)
            fprintf(stderr, " %s=%.0f", counter.first.c_str(), counter.second);
        fprintf(stderr, "\n");
        passes_of[row.dispatch_id] += 1;
    }

    const auto replayed = std::count_if(
        passes_of.begin(), passes_of.end(), [](const auto& itr) { return itr.second == kPasses; });
    fprintf(stderr,
            "[stream-tool] %zu kernel launches, %ld of them ran %lu passes, %zu counter records\n",
            passes_of.size(),
            static_cast<long>(replayed),
            static_cast<unsigned long>(kPasses),
            g_rows.size());

    // An abort would make ctest report a failure even when SKIP_REGULAR_EXPRESSION matches, and
    // _Exit skips the flush of the application's buffered output.
    if(replayed == 0)
    {
        fprintf(stderr, "[stream-tool] FAIL: no kernel launch was replayed\n");
        std::fflush(nullptr);
        std::_Exit(EXIT_FAILURE);
    }
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t priority, rocprofiler_client_id_t* id)
{
    if(priority > 0) return nullptr;
    id->name        = "kernel-replay-stream";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}
