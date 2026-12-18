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

// Tool half of the range replay benchmark workload.
//
// Asks for RR_PERF_PASSES passes (the application's own execution counts as pass 0) for both the
// primary function-based ROCTx range ("rr_perf_range") and the comparison macro-based range
// (kPerfRangeId), then checks at exit that every target range it saw was replayed and that the
// number of PASS callbacks matches the timing assumptions. A range the SDK declined would otherwise
// make the benchmark time the application and report it as replay overhead, so a decline aborts the
// run instead of producing a number.

#include "client.hpp"

#include <rocprofiler-sdk/registration.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace
{
template <typename T, typename = void>
struct has_host_replay_field : std::false_type
{};

template <typename T>
struct has_host_replay_field<T, std::void_t<decltype(std::declval<T&>().host_replay)>>
: std::true_type
{};

template <typename T, typename = void>
struct has_range_name_field : std::false_type
{};

template <typename T>
struct has_range_name_field<T, std::void_t<decltype(std::declval<T&>().range_name)>>
: std::true_type
{};

template <typename DataT>
void
set_host_replay_if_present(DataT* data)
{
    if constexpr(has_host_replay_field<DataT>::value) data->host_replay = 1;
}

template <typename DataT>
const char*
get_range_name_if_present(const DataT* data)
{
    if constexpr(has_range_name_field<DataT>::value)
        return data->range_name;
    else
        return nullptr;
}

uint64_t
pass_count_from_env()
{
    if(const char* env = std::getenv("RR_PERF_PASSES"))
    {
        const long v = std::strtol(env, nullptr, 10);
        // One pass records the range and never re-executes it, which times the application rather
        // than the replay. Rejected instead of clamped: a harness that asked for it has a bug.
        if(v >= 2) return static_cast<uint64_t>(v);
        fprintf(stderr, "[rr-perf-client] RR_PERF_PASSES=%ld is below 2\n", v);
        std::abort();
    }
    return 3;
}

const uint64_t kPasses = pass_count_from_env();

rocprofiler_context_id_t g_ctx{0};

std::atomic<uint64_t> g_passes{0};
std::atomic<uint64_t> g_closes{0};
std::atomic<uint64_t> g_replayed{0};
std::atomic<uint64_t> g_roctx_closes{0};
std::atomic<uint64_t> g_roctx_replayed{0};
std::atomic<uint64_t> g_macro_closes{0};
std::atomic<uint64_t> g_macro_replayed{0};
std::atomic<uint64_t> g_dispatches{0};
std::atomic<uint64_t> g_divergence{0};

uint64_t pass_count(uint64_t, rocprofiler_user_data_t) { return kPasses; }

void
range_replay_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY) return;
    if(record.phase != ROCPROFILER_CALLBACK_PHASE_ENTER) return;

    auto* data = static_cast<rocprofiler_callback_tracing_range_replay_data_t*>(record.payload);
    if(data == nullptr) return;

    const char* range_name = get_range_name_if_present(data);
    const bool  is_roctx = (range_name != nullptr && std::strcmp(range_name, kPerfRangeName) == 0);
    const bool  is_macro = (range_name == nullptr && data->range_id == kPerfRangeId);
    if(!is_roctx && !is_macro) return;

    switch(record.operation)
    {
        case ROCPROFILER_RANGE_REPLAY_CONFIG:
            data->pass_count_cb = pass_count;
            set_host_replay_if_present(data);
            break;
        case ROCPROFILER_RANGE_REPLAY_PASS: g_passes.fetch_add(1); break;
        case ROCPROFILER_RANGE_REPLAY_CLOSE:
            g_closes.fetch_add(1);
            if(is_roctx) g_roctx_closes.fetch_add(1);
            if(is_macro) g_macro_closes.fetch_add(1);
            if(data->status == ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED)
            {
                g_replayed.fetch_add(1);
                if(is_roctx) g_roctx_replayed.fetch_add(1);
                if(is_macro) g_macro_replayed.fetch_add(1);
            }
            g_dispatches.fetch_add(data->dispatch_count);
            g_divergence.fetch_add(data->divergence_count);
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
    const auto closes         = g_closes.load();
    const auto replayed       = g_replayed.load();
    const auto passes         = g_passes.load();
    const auto roctx_closes   = g_roctx_closes.load();
    const auto roctx_replayed = g_roctx_replayed.load();
    const auto macro_closes   = g_macro_closes.load();
    const auto macro_replayed = g_macro_replayed.load();

    fprintf(stderr,
            "[rr-perf-client] passes_requested=%lu ranges=%lu replayed=%lu pass_callbacks=%lu "
            "roctx_ranges=%lu roctx_replayed=%lu macro_ranges=%lu macro_replayed=%lu "
            "dispatches=%lu divergence=%lu\n",
            static_cast<unsigned long>(kPasses),
            static_cast<unsigned long>(closes),
            static_cast<unsigned long>(replayed),
            static_cast<unsigned long>(passes),
            static_cast<unsigned long>(roctx_closes),
            static_cast<unsigned long>(roctx_replayed),
            static_cast<unsigned long>(macro_closes),
            static_cast<unsigned long>(macro_replayed),
            static_cast<unsigned long>(g_dispatches.load()),
            static_cast<unsigned long>(g_divergence.load()));

    if(closes == 0 || replayed != closes)
    {
        fprintf(stderr,
                "[rr-perf-client] FAIL %lu of %lu range(s) were not replayed; the timing would "
                "measure the decline path, not the replay\n",
                static_cast<unsigned long>(closes - replayed),
                static_cast<unsigned long>(closes));
        std::abort();
    }

    // Each replayed range raises one PASS per re-execution, so the callback count is a direct
    // check that the pass loop ran the number of times the timing assumes it did.
    if(passes != closes * (kPasses - 1))
    {
        fprintf(stderr,
                "[rr-perf-client] FAIL %lu PASS callbacks across %lu range(s), expected %lu\n",
                static_cast<unsigned long>(passes),
                static_cast<unsigned long>(closes),
                static_cast<unsigned long>(closes * (kPasses - 1)));
        std::abort();
    }
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t priority, rocprofiler_client_id_t* id)
{
    if(priority > 0) return nullptr;
    id->name        = "range-replay-perf-client";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}
