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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// LD_PRELOAD tool for tests/range-replay-host/roctx_main.cpp.
//
// Replays both the function-based ROCTx range ("roctx_solver") and the macro-equivalent range
// (kMacroEquivRangeId) with dispatch counter collection enabled, optionally alongside ROCTx marker
// callback tracing (RR_ROCTX_MARKER_TRACE=1), and asserts exact pass sequences, zero divergence,
// range_name propagation, and identical counter record counts between the two front-ends.

#include "roctx_range.hpp"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/counters.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/experimental/range_replay.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/marker.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#define RC(call)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        rocprofiler_status_t _s = (call);                                                          \
        if(_s != ROCPROFILER_STATUS_SUCCESS)                                                       \
        {                                                                                          \
            fprintf(stderr,                                                                        \
                    "[rr-roctx] error '%s' @%d: %s\n",                                             \
                    #call,                                                                         \
                    __LINE__,                                                                      \
                    rocprofiler_get_status_string(_s));                                            \
            std::abort();                                                                          \
        }                                                                                          \
    } while(0)

namespace
{
struct range_stats_t
{
    std::atomic<int>      configs{0};
    std::atomic<int>      pass_enters{0};
    std::atomic<int>      pass_exits{0};
    std::atomic<int>      pass_order_errors{0};
    std::atomic<int>      closes{0};
    std::atomic<int>      close_status{-1};
    std::atomic<uint64_t> last_pass{0};
    std::atomic<uint64_t> close_dispatches{0};
    std::atomic<uint64_t> close_divergence{0};
    std::atomic<int>      counter_records{0};
    std::atomic<int>      name_errors{0};
};

rocprofiler_context_id_t g_replay_ctx{0};
rocprofiler_context_id_t g_counters_ctx{0};
rocprofiler_context_id_t g_marker_ctx{0};

int64_t g_passes       = 4;
bool    g_continue     = false;
bool    g_marker_trace = false;

range_stats_t g_roctx_stats{};
range_stats_t g_macro_stats{};

std::atomic<int> g_setup_configs{0};
std::atomic<int> g_setup_closes{0};
std::atomic<int> g_active_kind{0};  // 0 = none, 1 = roctx, 2 = macro
std::atomic<int> g_marker_pushes{0};
std::atomic<int> g_marker_pops{0};

std::mutex         g_kernels_mtx{};
std::set<uint64_t> g_target_kernels{};

int64_t
env_i64(const char* name, int64_t fallback)
{
    const char* v = std::getenv(name);
    if(!v || *v == '\0') return fallback;
    return std::strtoll(v, nullptr, 10);
}

bool
is_target_kernel(uint64_t kernel_id)
{
    auto lk = std::lock_guard<std::mutex>{g_kernels_mtx};
    return g_target_kernels.count(kernel_id) != 0;
}

uint64_t pass_count(uint64_t, rocprofiler_user_data_t)
{
    return g_continue ? 0 : static_cast<uint64_t>(g_passes);
}

int
replay_continue(uint64_t, uint64_t current_pass, uint64_t, rocprofiler_user_data_t)
{
    return static_cast<int64_t>(current_pass) + 1 < g_passes ? 1 : 0;
}

void
handle_range_event(range_stats_t&                                    stats,
                   int                                               kind_id,
                   bool                                              expect_named,
                   const rocprofiler_callback_tracing_record_t&      record,
                   rocprofiler_callback_tracing_range_replay_data_t* p)
{
    if(expect_named)
    {
        if(p->range_name == nullptr || std::strcmp(p->range_name, kRoctxTargetRangeName) != 0)
            stats.name_errors.fetch_add(1);
    }
    else
    {
        if(p->range_name != nullptr) stats.name_errors.fetch_add(1);
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CONFIG &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        p->pass_count_cb = pass_count;
        if(g_continue) p->replay_continue_cb = replay_continue;
        stats.configs.fetch_add(1);
        g_active_kind.store(kind_id);
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_PASS)
    {
        if(record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
        {
            if(p->current_pass != stats.last_pass.load() + 1 ||
               stats.pass_enters.load() != stats.pass_exits.load())
                stats.pass_order_errors.fetch_add(1);
            stats.last_pass.store(p->current_pass);
            stats.pass_enters.fetch_add(1);
        }
        else if(record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT)
        {
            stats.pass_exits.fetch_add(1);
        }
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CLOSE &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        stats.closes.fetch_add(1);
        stats.close_status.store(p->status);
        stats.close_dispatches.store(p->dispatch_count);
        stats.close_divergence.store(p->divergence_count);
        g_active_kind.store(0);
    }
}

void
range_replay_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY) return;
    auto* p = static_cast<rocprofiler_callback_tracing_range_replay_data_t*>(record.payload);
    if(p == nullptr) return;

    if(p->range_name != nullptr && std::strcmp(p->range_name, kRoctxSetupRangeName) == 0)
    {
        if(record.operation == ROCPROFILER_RANGE_REPLAY_CONFIG &&
           record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
            g_setup_configs.fetch_add(1);
        else if(record.operation == ROCPROFILER_RANGE_REPLAY_CLOSE &&
                record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
            g_setup_closes.fetch_add(1);
        return;
    }

    if(p->range_name != nullptr && std::strcmp(p->range_name, kRoctxTargetRangeName) == 0)
    {
        handle_range_event(g_roctx_stats, 1, true, record, p);
        return;
    }

    if(p->range_id == kMacroEquivRangeId)
    {
        handle_range_event(g_macro_stats, 2, false, record, p);
    }
}

void
marker_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_API ||
       record.phase != ROCPROFILER_CALLBACK_PHASE_ENTER)
        return;
    if(record.operation == ROCPROFILER_MARKER_CORE_API_ID_roctxRangePushA)
        g_marker_pushes.fetch_add(1);
    else if(record.operation == ROCPROFILER_MARKER_CORE_API_ID_roctxRangePop)
        g_marker_pops.fetch_add(1);
}

void
code_object_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT ||
       record.operation != ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER ||
       record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD)
        return;
    const auto* data =
        static_cast<rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(
            record.payload);
    if(data == nullptr || data->kernel_name == nullptr) return;
    if(std::strstr(data->kernel_name, kRoctxKernelPrefix) != nullptr)
    {
        auto lk = std::lock_guard<std::mutex>{g_kernels_mtx};
        g_target_kernels.insert(data->kernel_id);
    }
}

void
counter_record_cb(rocprofiler_dispatch_counting_service_data_t,
                  rocprofiler_counter_record_t*,
                  size_t,
                  rocprofiler_user_data_t user_data,
                  void*)
{
    if(user_data.value == 1)
        g_roctx_stats.counter_records.fetch_add(1);
    else if(user_data.value == 2)
        g_macro_stats.counter_records.fetch_add(1);
}

void
counter_dispatch_cb(rocprofiler_dispatch_counting_service_data_t d,
                    rocprofiler_counter_config_id_t*             config,
                    rocprofiler_user_data_t*                     user_data,
                    void*)
{
    const int kind = g_active_kind.load();
    if(kind == 0 || !is_target_kernel(d.dispatch_info.kernel_id)) return;
    user_data->value = static_cast<uint64_t>(kind);

    static std::mutex                                                    m{};
    static std::unordered_map<uint64_t, rocprofiler_counter_config_id_t> cache{};
    const auto agent = d.dispatch_info.agent_id;
    {
        std::lock_guard<std::mutex> lk{m};
        if(auto it = cache.find(agent.handle); it != cache.end())
        {
            *config = it->second;
            return;
        }
    }

    std::vector<rocprofiler_counter_id_t> all{};
    RC(rocprofiler_iterate_agent_supported_counters(
        agent,
        [](rocprofiler_agent_id_t, rocprofiler_counter_id_t* cs, size_t n, void* ud) {
            auto* v = static_cast<std::vector<rocprofiler_counter_id_t>*>(ud);
            for(size_t i = 0; i < n; ++i)
                v->push_back(cs[i]);
            return ROCPROFILER_STATUS_SUCCESS;
        },
        &all));
    std::vector<rocprofiler_counter_id_t> want{};
    for(auto cc : all)
    {
        rocprofiler_counter_info_v0_t info{};
        RC(rocprofiler_query_counter_info(cc, ROCPROFILER_COUNTER_INFO_VERSION_0, &info));
        if(info.name && std::string{info.name} == "SQ_WAVES") want.push_back(cc);
    }
    if(want.empty())
    {
        fprintf(stderr, "[rr-roctx] SQ_WAVES not found\n");
        std::abort();
    }
    rocprofiler_counter_config_id_t cfg{.handle = 0};
    RC(rocprofiler_create_counter_config(agent, want.data(), want.size(), &cfg));
    {
        std::lock_guard<std::mutex> lk{m};
        cache.emplace(agent.handle, cfg);
    }
    *config = cfg;
}

int
tool_init(rocprofiler_client_finalize_t, void*)
{
    g_passes       = env_i64("RR_ROCTX_PASSES", 4);
    g_continue     = env_i64("RR_ROCTX_CONTINUE", 0) != 0;
    g_marker_trace = env_i64("RR_ROCTX_MARKER_TRACE", 0) != 0;

    RC(rocprofiler_create_context(&g_replay_ctx));
    RC(rocprofiler_configure_callback_tracing_service(g_replay_ctx,
                                                      ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY,
                                                      nullptr,
                                                      0,
                                                      range_replay_cb,
                                                      nullptr));
    RC(rocprofiler_configure_callback_tracing_service(g_replay_ctx,
                                                      ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT,
                                                      nullptr,
                                                      0,
                                                      code_object_cb,
                                                      nullptr));

    RC(rocprofiler_create_context(&g_counters_ctx));
    RC(rocprofiler_configure_callback_dispatch_counting_service(
        g_counters_ctx, counter_dispatch_cb, nullptr, counter_record_cb, nullptr));

    if(g_marker_trace)
    {
        RC(rocprofiler_create_context(&g_marker_ctx));
        RC(rocprofiler_configure_callback_tracing_service(
            g_marker_ctx,
            ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_API,
            nullptr,
            0,
            marker_cb,
            nullptr));
        RC(rocprofiler_start_context(g_marker_ctx));
    }

    RC(rocprofiler_start_context(g_counters_ctx));
    RC(rocprofiler_start_context(g_replay_ctx));
    return 0;
}

bool
verify_stats(const char* label, const range_stats_t& s, int64_t expected_passes)
{
    const int64_t expected_replays = expected_passes - 1;
    bool          ok               = true;
    ok                             = ok && s.configs.load() == 1;
    ok                             = ok && s.closes.load() == 1;
    ok                             = ok && s.pass_enters.load() == expected_replays;
    ok                             = ok && s.pass_exits.load() == expected_replays;
    ok                             = ok && s.pass_order_errors.load() == 0;
    ok = ok && s.last_pass.load() == static_cast<uint64_t>(expected_replays);
    ok = ok && s.close_status.load() == ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED;
    ok = ok && s.close_dispatches.load() >= static_cast<uint64_t>(kRoctxKernelsPerPass);
    ok = ok && s.close_divergence.load() == 0;
    ok = ok && s.name_errors.load() == 0;

    fprintf(stderr,
            "[rr-roctx] %s: configs=%d passes=%d/%d closes=%d status=%d dispatches=%lu "
            "divergence=%lu counters=%d name_err=%d\n",
            label,
            s.configs.load(),
            s.pass_enters.load(),
            s.pass_exits.load(),
            s.closes.load(),
            s.close_status.load(),
            static_cast<unsigned long>(s.close_dispatches.load()),
            static_cast<unsigned long>(s.close_divergence.load()),
            s.counter_records.load(),
            s.name_errors.load());
    return ok;
}

void
tool_fini(void*)
{
    bool ok = true;
    ok      = ok && verify_stats("macro", g_macro_stats, g_passes);

#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    ok                         = ok && verify_stats("roctx", g_roctx_stats, g_passes);
    ok                         = ok && g_setup_configs.load() == 1;
    ok                         = ok && g_setup_closes.load() == 1;
    const int expected_records = static_cast<int>(g_passes) * kRoctxKernelsPerPass;
    ok                         = ok && (g_roctx_stats.counter_records.load() == expected_records);
    ok                         = ok && (g_macro_stats.counter_records.load() == expected_records);
    if(g_marker_trace)
    {
        fprintf(stderr,
                "[rr-roctx] marker_pushes=%d marker_pops=%d\n",
                g_marker_pushes.load(),
                g_marker_pops.load());
        ok = ok && (g_marker_pushes.load() > 0) && (g_marker_pushes.load() == g_marker_pops.load());
    }
#endif

    if(ok)
    {
        printf("[rr-roctx] PASS\n");
    }
    else
    {
        fprintf(stderr, "[rr-roctx] FAIL\n");
        std::abort();
    }
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t priority, rocprofiler_client_id_t* id)
{
    if(priority > 0) return nullptr;
    id->name        = "range-replay-host-roctx";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}
