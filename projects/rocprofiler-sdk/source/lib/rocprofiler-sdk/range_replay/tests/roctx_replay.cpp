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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// GPU-free unit tests for the function-based ROCTx range-replay front-end:
//  - deterministic range_name -> range_id hashing
//  - range_name ownership & propagation through CONFIG/PASS/CLOSE callbacks
//  - roctxRangePushAReplayable asm stub + returns_twice + siglongjmp round-trip
//  - lazy initialization when roctxRangePushA is the first roctx call in the process
//  - ROCTX_DISABLE_RANGE_REPLAY / old-header callers never being replayed
//  - nested ranges (both replayable and disabled) inside a replayed range
//  - host memory tracking (before non-replayed ranges and inside pass 0)
//  - multi-threaded concurrent replay with thread-local jump buffers

#include "lib/rocprofiler-sdk/range_replay/roctx_replay.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/context/domain.hpp"
#include "lib/rocprofiler-sdk/range_replay/range_state.hpp"
#include "lib/rocprofiler-sdk/range_replay/replay_callbacks.hpp"
#include "lib/rocprofiler-sdk/tracing/tracing.hpp"

#include <rocprofiler-sdk-roctx/roctx.h>
#include <rocprofiler-sdk/experimental/range_replay.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rr   = ::rocprofiler::range_replay;
namespace ctxc = ::rocprofiler::context;
namespace trc  = ::rocprofiler::tracing;

namespace rocprofiler
{
namespace range_replay
{
namespace test
{
// Defined in roctx_replay_disabled.cpp (compiled with -DROCTX_DISABLE_RANGE_REPLAY).
int
roctx_disabled_run_range(const char* name, void (*body)(void*), void* arg);
}  // namespace test
}  // namespace range_replay
}  // namespace rocprofiler

namespace
{
constexpr int kElements = 1024;
constexpr int kPasses   = 3;

thread_local int tl_live_guards = 0;

struct guard_t
{
    guard_t() { ++tl_live_guards; }
    ~guard_t() { --tl_live_guards; }
    guard_t(const guard_t&) = delete;
    guard_t& operator=(const guard_t&) = delete;
};

struct outcome_t
{
    std::vector<int64_t> sums             = {};
    std::vector<int>     passes_seen      = {};
    int                  setup_runs       = 0;
    int                  inner_runs       = 0;
    int                  disabled_in_runs = 0;
    bool                 data_ok          = false;
    bool                 extra_data_ok    = false;
    bool                 guard_ok         = false;
};

struct tool_observations_t
{
    std::mutex               mtx              = {};
    std::atomic<int>         timestep_configs = {0};
    std::atomic<int>         setup_configs    = {0};
    std::atomic<int>         pass_enters      = {0};
    std::atomic<int>         pass_exits       = {0};
    std::atomic<int>         timestep_closes  = {0};
    std::atomic<int>         setup_closes     = {0};
    std::atomic<int>         name_mismatches  = {0};
    std::atomic<int>         id_mismatches    = {0};
    std::vector<std::string> close_names      = {};
    rocprofiler_context_id_t ctx              = {0};
};

tool_observations_t* g_obs = nullptr;

uint64_t pass_count_three(uint64_t, rocprofiler_user_data_t) { return kPasses; }

void
roctx_tool_callback(rocprofiler_callback_tracing_record_t record,
                    rocprofiler_user_data_t*,
                    void* user_data)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY) return;
    auto* obs  = static_cast<tool_observations_t*>(user_data);
    auto* data = static_cast<rocprofiler_callback_tracing_range_replay_data_t*>(record.payload);
    if(obs == nullptr || data == nullptr) return;

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CONFIG &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        if(data->range_name != nullptr && std::strcmp(data->range_name, "timestep") == 0)
        {
            if(data->range_id != rr::hash_range_name("timestep")) obs->id_mismatches.fetch_add(1);
            data->pass_count_cb = &pass_count_three;
            obs->timestep_configs.fetch_add(1);
        }
        else if(data->range_name != nullptr && std::strcmp(data->range_name, "setup") == 0)
        {
            // Leave pass_count_cb == nullptr so "setup" opts out of replay.
            obs->setup_configs.fetch_add(1);
        }
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_PASS)
    {
        if(data->range_name == nullptr || std::strcmp(data->range_name, "timestep") != 0)
            obs->name_mismatches.fetch_add(1);
        if(data->range_id != rr::hash_range_name("timestep")) obs->id_mismatches.fetch_add(1);

        if(record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
            obs->pass_enters.fetch_add(1);
        else
            obs->pass_exits.fetch_add(1);
        return;
    }

    if(record.operation == ROCPROFILER_RANGE_REPLAY_CLOSE &&
       record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        if(data->range_name != nullptr)
        {
            auto lk = std::lock_guard<std::mutex>{obs->mtx};
            obs->close_names.emplace_back(data->range_name);
        }
        if(data->range_name != nullptr && std::strcmp(data->range_name, "timestep") == 0)
        {
            EXPECT_EQ(data->status, ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED);
            obs->timestep_closes.fetch_add(1);
        }
        else if(data->range_name != nullptr && std::strcmp(data->range_name, "setup") == 0)
        {
            EXPECT_EQ(data->status, ROCPROFILER_RANGE_REPLAY_STATUS_NO_PASS_COUNT);
            obs->setup_closes.fetch_add(1);
        }
    }
}

void
run_replayable_workload(int* data, int* extra_data, outcome_t& out)
{
    for(int i = 0; i < kElements; ++i)
        data[i] = i;
    *extra_data = 17;

    // Registered before a non-replayed "setup" range: opting out of "setup" must not consume
    // pending host memory registrations meant for "timestep".
    roctxTrackHostMemory(data, sizeof(int) * kElements);

    roctxRangePushA("setup");
    ++out.setup_runs;
    roctxRangePop();

    const int pass = roctxRangePushA("timestep");
    {
        // Registered inside pass 0; ignored on passes 1..N-1.
        roctxTrackHostMemory(extra_data, sizeof(int));

        guard_t     guard;
        std::string label = "pass-" + std::to_string(pass);
        (void) label;

        // Simulate a GPU dispatch so host::finish_pass does not decline with NO_DISPATCH on a
        // CPU-only unit test host.
        if(auto* live = rr::current_range(); live != nullptr && pass == 0)
            live->record.count_dispatches(1);

        // Nested replayable range: treated as an ordinary marker.
        roctxRangePushA("inner");
        ++out.inner_runs;
        int64_t sum = 0;
        for(int i = 0; i < kElements; ++i)
        {
            data[i] = data[i] * 3 + 1;
            sum += data[i];
        }
        *extra_data = *extra_data * 2 + 5;
        roctxRangePop();

        // Nested plain (ROCTX_DISABLE_RANGE_REPLAY) range inside the replayed range: its pop must
        // not prematurely close "timestep".
        rr::test::roctx_disabled_run_range(
            "disabled-inner", [](void* ud) { ++(*static_cast<int*>(ud)); }, &out.disabled_in_runs);

        out.sums.push_back(sum);
        out.passes_seen.push_back(pass);
    }
    roctxRangePop();

    out.guard_ok      = (tl_live_guards == 0);
    out.extra_data_ok = (*extra_data == 17 * 2 + 5);
    out.data_ok       = true;
    for(int i = 0; i < kElements; ++i)
    {
        if(data[i] != i * 3 + 1)
        {
            out.data_ok = false;
            break;
        }
    }
}
}  // namespace

TEST(range_replay_roctx, hash_range_name_is_deterministic_and_distinct)
{
    EXPECT_EQ(rr::hash_range_name(nullptr), 0u);
    EXPECT_NE(rr::hash_range_name(""), 0u);
    EXPECT_EQ(rr::hash_range_name("timestep"), rr::hash_range_name("timestep"));
    EXPECT_NE(rr::hash_range_name("timestep"), rr::hash_range_name("setup"));
    EXPECT_NE(rr::hash_range_name("timestep"), rr::hash_range_name("timestep2"));
}

TEST(range_replay_roctx, range_name_propagates_through_pass_and_close_callbacks)
{
    struct capture_t
    {
        std::string pass_name  = {};
        std::string close_name = {};
        bool        close_null = false;
    };

    auto capture        = capture_t{};
    auto ctx            = ctxc::context{};
    ctx.context_idx     = 1;
    ctx.callback_tracer = std::make_unique<ctxc::callback_tracing_service>();
    ASSERT_EQ(
        ctxc::add_domain(ctx.callback_tracer->domains, ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY),
        ROCPROFILER_STATUS_SUCCESS);
    for(auto op : {ROCPROFILER_RANGE_REPLAY_CONFIG,
                   ROCPROFILER_RANGE_REPLAY_PASS,
                   ROCPROFILER_RANGE_REPLAY_CLOSE})
    {
        ASSERT_EQ(ctxc::add_domain_op(
                      ctx.callback_tracer->domains, ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY, op),
                  ROCPROFILER_STATUS_SUCCESS);
    }
    ctx.callback_tracer->callback_data.at(ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY) = {
        [](rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void* ud) {
            auto*       out = static_cast<capture_t*>(ud);
            const auto* p   = static_cast<const rocprofiler_callback_tracing_range_replay_data_t*>(
                record.payload);
            if(record.operation == ROCPROFILER_RANGE_REPLAY_PASS &&
               record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT && p->range_name != nullptr)
                out->pass_name = p->range_name;
            if(record.operation == ROCPROFILER_RANGE_REPLAY_CLOSE &&
               record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
            {
                if(p->range_name == nullptr)
                    out->close_null = true;
                else
                    out->close_name = p->range_name;
            }
        },
        &capture};

    // Named ROCTx range plan owns its copy of range_name even after caller's temporary is gone.
    auto plan = rr::range_plan_t{};
    {
        std::string transient = "dynamic_roctx_range";
        plan.range_name_storage.emplace(transient);
        transient.assign(transient.size(), 'X');
    }
    plan.config_data.range_id = rr::hash_range_name("dynamic_roctx_range");
    plan.total_passes         = 2;
    plan.replay_requested     = true;
    plan.close_contexts.emplace_back(
        trc::callback_context_data{&ctx, rocprofiler_callback_tracing_record_t{}});
    plan.close_correlation_ids.emplace(&ctx, trc::empty_user_data);

    auto pass_state = rr::pass_context_state_t{};
    pass_state.contexts.emplace_back(
        trc::callback_context_data{&ctx, rocprofiler_callback_tracing_record_t{}});
    pass_state.external_correlation_ids.emplace(&ctx, trc::empty_user_data);
    // PASS exit reuses the operation recorded at enter. Production stamps it in
    // execute_pass_phase_enter; this test calls exit directly.
    pass_state.contexts.front().record.operation = ROCPROFILER_RANGE_REPLAY_PASS;

    rr::execute_pass_phase_exit(plan, 1, rocprofiler_agent_id_t{.handle = 0}, 1, pass_state);
    rr::execute_close_callback(plan,
                               ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED,
                               rocprofiler_agent_id_t{.handle = 0},
                               1,
                               0,
                               0,
                               0,
                               0);

    EXPECT_EQ(capture.pass_name, "dynamic_roctx_range");
    EXPECT_EQ(capture.close_name, "dynamic_roctx_range");
    EXPECT_FALSE(capture.close_null);

    // Direct/macro range plan has no range_name -> nullptr in callbacks.
    auto unnamed_plan = rr::range_plan_t{};
    unnamed_plan.close_contexts.emplace_back(
        trc::callback_context_data{&ctx, rocprofiler_callback_tracing_record_t{}});
    unnamed_plan.close_correlation_ids.emplace(&ctx, trc::empty_user_data);
    rr::execute_close_callback(unnamed_plan,
                               ROCPROFILER_RANGE_REPLAY_STATUS_NO_PASS_COUNT,
                               rocprofiler_agent_id_t{.handle = 0},
                               0,
                               0,
                               0,
                               0,
                               0);
    EXPECT_TRUE(capture.close_null);
}

TEST(range_replay_roctx, stub_replay_roundtrip_nested_disabled_and_multithreaded)
{
    // Exercise lazy initialization when roctxRangePushA (via roctxRangePushAReplayable) is the
    // very first ROCTx call in the process, before any tool attaches.
    EXPECT_EQ(roctxRangePushA("pre-init-outer"), 0);
    EXPECT_EQ(roctxRangePushA("pre-init-inner"), 1);
    EXPECT_EQ(roctxRangePop(), 1);
    EXPECT_EQ(roctxRangePop(), 0);
    EXPECT_EQ(roctxRangePop(), -1);

    static auto obs = tool_observations_t{};
    g_obs           = &obs;

    using init_func_t = int (*)(rocprofiler_client_finalize_t, void*);
    using fini_func_t = void (*)(void*);

    static init_func_t tool_init = [](rocprofiler_client_finalize_t, void*) -> int {
        EXPECT_EQ(rocprofiler_create_context(&g_obs->ctx), ROCPROFILER_STATUS_SUCCESS);
        EXPECT_EQ(rocprofiler_configure_callback_tracing_service(
                      g_obs->ctx,
                      ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY,
                      nullptr,
                      0,
                      &roctx_tool_callback,
                      g_obs),
                  ROCPROFILER_STATUS_SUCCESS);
        EXPECT_EQ(rocprofiler_start_context(g_obs->ctx), ROCPROFILER_STATUS_SUCCESS);
        return 0;
    };
    static fini_func_t tool_fini = [](void*) {};
    static auto        cfg       = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), tool_init, tool_fini, nullptr};
    static rocprofiler_configure_func_t configure =
        [](uint32_t, const char*, uint32_t, rocprofiler_client_id_t* id) {
            id->name = "range-replay-roctx-unit";
            return &cfg;
        };

    ASSERT_EQ(rocprofiler_force_configure(configure), ROCPROFILER_STATUS_SUCCESS);

#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    constexpr size_t kExpectedPasses = kPasses;
#else
    constexpr size_t kExpectedPasses = 1;
#endif

    // 1. Single-thread replayable range with host memory tracking, non-replayed "setup", nested
    //    replayable "inner", and nested ROCTX_DISABLE_RANGE_REPLAY "disabled-inner".
    static int main_data[kElements];
    int        main_extra = 0;
    auto       main_out   = outcome_t{};
    run_replayable_workload(main_data, &main_extra, main_out);

    ASSERT_EQ(main_out.sums.size(), kExpectedPasses);
    for(const auto s : main_out.sums)
        EXPECT_EQ(s, main_out.sums.front()) << "host memory must rewind identically on each pass";
    for(size_t i = 0; i < kExpectedPasses; ++i)
        EXPECT_EQ(main_out.passes_seen[i], static_cast<int>(i));
    EXPECT_EQ(main_out.setup_runs, 1);
    EXPECT_EQ(main_out.inner_runs, static_cast<int>(kExpectedPasses));
    EXPECT_EQ(main_out.disabled_in_runs, static_cast<int>(kExpectedPasses));
    EXPECT_TRUE(main_out.data_ok);
    EXPECT_TRUE(main_out.extra_data_ok);
    EXPECT_TRUE(main_out.guard_ok);

    // 2. Top-level ROCTX_DISABLE_RANGE_REPLAY caller targeting "timestep": must NEVER replay.
    int disabled_runs = 0;
    rr::test::roctx_disabled_run_range(
        "timestep",
        [](void* ud) {
            ++(*static_cast<int*>(ud));
            if(auto* live = rr::current_range(); live != nullptr) live->record.count_dispatches(1);
        },
        &disabled_runs);
    EXPECT_EQ(disabled_runs, 1) << "ROCTX_DISABLE_RANGE_REPLAY callers must never be replayed";

    // 3. Multi-threaded concurrent replay: two threads replaying their own "timestep" ranges at
    //    the same time, each with its own thread-local sigjmp_buf and host memory regions.
    static int data_a[kElements];
    static int data_b[kElements];
    int        extra_a = 0;
    int        extra_b = 0;
    auto       out_a   = outcome_t{};
    auto       out_b   = outcome_t{};

    std::thread t_a{[&]() { run_replayable_workload(data_a, &extra_a, out_a); }};
    std::thread t_b{[&]() { run_replayable_workload(data_b, &extra_b, out_b); }};
    t_a.join();
    t_b.join();

    for(const auto* out : {&out_a, &out_b})
    {
        ASSERT_EQ(out->sums.size(), kExpectedPasses);
        for(const auto s : out->sums)
            EXPECT_EQ(s, out->sums.front());
        EXPECT_EQ(out->setup_runs, 1);
        EXPECT_EQ(out->inner_runs, static_cast<int>(kExpectedPasses));
        EXPECT_EQ(out->disabled_in_runs, static_cast<int>(kExpectedPasses));
        EXPECT_TRUE(out->data_ok);
        EXPECT_TRUE(out->extra_data_ok);
        EXPECT_TRUE(out->guard_ok);
    }

#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    EXPECT_EQ(obs.timestep_configs.load(), 3);
    EXPECT_EQ(obs.setup_configs.load(), 3);
    EXPECT_EQ(obs.timestep_closes.load(), 3);
    EXPECT_EQ(obs.setup_closes.load(), 3);
    EXPECT_EQ(obs.pass_enters.load(), 3 * (kPasses - 1));
    EXPECT_EQ(obs.pass_exits.load(), 3 * (kPasses - 1));
    EXPECT_EQ(obs.name_mismatches.load(), 0);
    EXPECT_EQ(obs.id_mismatches.load(), 0);
#endif
}
