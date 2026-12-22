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

// LD_PRELOAD client for tests/range-replay-host/perf_main.cpp (RR_PERF_MODE=replay).
// Replays "perf_roctx" and kPerfMacroId for RR_PERF_PASSES passes, opts out of "perf_opt_out",
// and asserts that every measured range completed as REPLAYED with zero divergence.

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/experimental/range_replay.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define RC(call)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        rocprofiler_status_t _s = (call);                                                          \
        if(_s != ROCPROFILER_STATUS_SUCCESS)                                                       \
        {                                                                                          \
            fprintf(stderr,                                                                        \
                    "[rr-perf] error '%s' @%d: %s\n",                                              \
                    #call,                                                                         \
                    __LINE__,                                                                      \
                    rocprofiler_get_status_string(_s));                                            \
            std::abort();                                                                          \
        }                                                                                          \
    } while(0)

namespace
{
constexpr const char* kPerfRoctxName  = "perf_roctx";
constexpr const char* kPerfOptOutName = "perf_opt_out";
constexpr uint64_t    kPerfMacroId    = 0x5E4059;
constexpr int         kPerfTrials     = 5;  // + 1 warmup = 6 total trials

rocprofiler_context_id_t g_ctx{0};
int64_t                  g_passes = 4;

std::atomic<int> g_roctx_closes{0};
std::atomic<int> g_macro_closes{0};
std::atomic<int> g_opt_out_closes{0};
std::atomic<int> g_status_errors{0};
std::atomic<int> g_divergence_errors{0};

int64_t
env_i64(const char* name, int64_t fallback)
{
    const char* v = std::getenv(name);
    if(!v || *v == '\0') return fallback;
    return std::strtoll(v, nullptr, 10);
}

uint64_t pass_count(uint64_t, rocprofiler_user_data_t) { return static_cast<uint64_t>(g_passes); }

void
range_replay_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY ||
       record.phase != ROCPROFILER_CALLBACK_PHASE_ENTER)
        return;

    auto* p = static_cast<rocprofiler_callback_tracing_range_replay_data_t*>(record.payload);
    if(p == nullptr) return;

    const bool is_roctx =
        (p->range_name != nullptr && std::strcmp(p->range_name, kPerfRoctxName) == 0);
    const bool is_opt_out =
        (p->range_name != nullptr && std::strcmp(p->range_name, kPerfOptOutName) == 0);
    const bool is_macro = (p->range_name == nullptr && p->range_id == kPerfMacroId);

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CONFIG)
    {
        if(is_roctx || is_macro) p->pass_count_cb = pass_count;
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CLOSE)
    {
        if(is_roctx)
        {
            g_roctx_closes.fetch_add(1);
            if(p->status != ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED) g_status_errors.fetch_add(1);
            if(p->divergence_count != 0) g_divergence_errors.fetch_add(1);
        }
        else if(is_macro)
        {
            g_macro_closes.fetch_add(1);
            if(p->status != ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED) g_status_errors.fetch_add(1);
            if(p->divergence_count != 0) g_divergence_errors.fetch_add(1);
        }
        else if(is_opt_out)
        {
            g_opt_out_closes.fetch_add(1);
            if(p->status != ROCPROFILER_RANGE_REPLAY_STATUS_NO_PASS_COUNT)
                g_status_errors.fetch_add(1);
        }
    }
}

int
tool_init(rocprofiler_client_finalize_t, void*)
{
    g_passes = env_i64("RR_PERF_PASSES", 4);
    RC(rocprofiler_create_context(&g_ctx));
    RC(rocprofiler_configure_callback_tracing_service(
        g_ctx, ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY, nullptr, 0, range_replay_cb, nullptr));
    RC(rocprofiler_start_context(g_ctx));
    return 0;
}

void
tool_fini(void*)
{
    const int expected_trials = kPerfTrials + 1;
    bool      ok              = true;
    ok                        = ok && g_macro_closes.load() == expected_trials;
#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    ok = ok && g_roctx_closes.load() == expected_trials;
    ok = ok && g_opt_out_closes.load() > 0;
#endif
    ok = ok && g_status_errors.load() == 0;
    ok = ok && g_divergence_errors.load() == 0;

    fprintf(stderr,
            "[rr-perf] client: roctx_closes=%d macro_closes=%d opt_out_closes=%d "
            "status_err=%d div_err=%d\n",
            g_roctx_closes.load(),
            g_macro_closes.load(),
            g_opt_out_closes.load(),
            g_status_errors.load(),
            g_divergence_errors.load());

    if(ok)
    {
        printf("[rr-perf] PASS\n");
    }
    else
    {
        fprintf(stderr, "[rr-perf] FAIL\n");
        std::abort();
    }
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t priority, rocprofiler_client_id_t* id)
{
    if(priority > 0) return nullptr;
    id->name        = "range-replay-host-perf";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}
