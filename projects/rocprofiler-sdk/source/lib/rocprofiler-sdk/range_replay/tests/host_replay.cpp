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

// Host replay's GPU-free half: the jump buffer's arming, the public begin macro, the registry rules
// for host ranges, and the capture/restore of registered host memory. The device snapshot and the
// pass loop proper need a GPU and are covered by tests/range-replay-host.

#include "lib/rocprofiler-sdk/range_replay/host_replay.hpp"
#include "lib/rocprofiler-sdk/code_object/code_object.hpp"
#include "lib/rocprofiler-sdk/hsa/queue_controller.hpp"
#include "lib/rocprofiler-sdk/hsa/replay_window.hpp"
#include "lib/rocprofiler-sdk/range_replay/peer_sync.hpp"
#include "lib/rocprofiler-sdk/range_replay/range_state.hpp"

#include "fake_queue.hpp"

#include <rocprofiler-sdk/experimental/range_replay.h>

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <csetjmp>
#include <cstdint>
#include <future>
#include <mutex>
#include <optional>
#include <random>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

namespace range_replay = ::rocprofiler::range_replay;

namespace
{
constexpr uint64_t agent_a = 0x2001;
constexpr uint64_t agent_b = 0x2002;

range_replay::range_context_t*
open_host_range(uint64_t range_id)
{
    if(!range_replay::open_range(range_id)) return nullptr;
    auto* ctx = range_replay::current_range();
    range_replay::set_host_mode(*ctx);
    return ctx;
}

rocprofiler_range_replay_status_t
close_status()
{
    auto taken = range_replay::range_context_t{};
    if(!range_replay::take_range(taken)) return ROCPROFILER_RANGE_REPLAY_STATUS_LAST;
    return taken.record.status();
}
}  // namespace

TEST(range_replay_host, arming_is_consumed_exactly_once)
{
    EXPECT_FALSE(range_replay::take_host_jmp_armed()) << "nothing armed by default";

    auto* buffer = range_replay::host_jmpbuf();
    ASSERT_NE(buffer, nullptr);
    EXPECT_NE(buffer, range_replay::host_jmp_target()) << "arming writes a staged target";

    EXPECT_TRUE(range_replay::take_host_jmp_armed());
    EXPECT_EQ(buffer, range_replay::host_jmp_target());
    EXPECT_FALSE(range_replay::take_host_jmp_armed())
        << "a second begin must not inherit the first begin's jump target";
}

TEST(range_replay_host, arming_is_thread_local)
{
    range_replay::host_jmpbuf();

    auto other_armed  = true;
    auto other_buffer = static_cast<void*>(nullptr);
    std::thread{[&]() {
        other_armed  = range_replay::take_host_jmp_armed();
        other_buffer = range_replay::host_jmp_target();
    }}.join();

    EXPECT_FALSE(other_armed);
    EXPECT_NE(other_buffer, range_replay::host_jmp_target());
    EXPECT_TRUE(range_replay::take_host_jmp_armed());
}

TEST(range_replay_host, begin_consumes_arming_and_pending_regions_even_when_it_fails)
{
    auto value = 7;
    ASSERT_EQ(rocprofiler_range_replay_host_track_memory(&value, sizeof(value)),
              ROCPROFILER_STATUS_SUCCESS);
    range_replay::host_jmpbuf();

    // No context configured range replay in this process, so begin fails -- after consuming both.
    EXPECT_EQ(rocprofiler_range_replay_begin(1), ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND);
    EXPECT_FALSE(range_replay::take_host_jmp_armed());
    EXPECT_TRUE(range_replay::take_pending_host_regions().empty());
}

TEST(range_replay_host, begin_macro_calls_begin_once_and_reports_success_on_reentry)
{
    // volatile: written after the sigsetjmp, read after the siglongjmp.
    volatile int  entries      = 0;
    volatile auto first_status = ROCPROFILER_STATUS_SUCCESS;
    auto          status       = ROCPROFILER_STATUS_ERROR;

    ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(1, status);
    ++entries;
    if(entries == 1)
    {
        first_status = status;
        // What end() does for a re-executed pass, minus the restore.
        siglongjmp(*static_cast<sigjmp_buf*>(range_replay::host_jmp_target()), 1);
    }

    EXPECT_EQ(entries, 2);
    EXPECT_EQ(first_status, ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND)
        << "the first entry reports begin's own status";
    EXPECT_EQ(status, ROCPROFILER_STATUS_SUCCESS) << "a re-entry must not call begin again";
}

namespace
{
rocprofiler_status_t
attempt_nested_host_begin()
{
    auto status = ROCPROFILER_STATUS_SUCCESS;
    ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(2, status);
    return status;
}
}  // namespace

TEST(range_replay_host, rejected_nested_begin_preserves_active_jump_target)
{
    volatile bool reentered = false;
    auto*         target    = static_cast<sigjmp_buf*>(range_replay::host_jmpbuf());
    if(sigsetjmp(*target, 1) == 0)
    {
        ASSERT_TRUE(range_replay::take_host_jmp_armed());
        ASSERT_NE(open_host_range(1), nullptr);

        auto* staged = range_replay::host_jmpbuf();
        EXPECT_NE(staged, target);
        EXPECT_NE(attempt_nested_host_begin(), ROCPROFILER_STATUS_SUCCESS);
        EXPECT_FALSE(range_replay::take_host_jmp_armed());
        EXPECT_EQ(range_replay::host_jmp_target(), target);
        // Do not jump to the returned nested frame if staging or promotion was broken.
        if(staged != target && range_replay::host_jmp_target() == target) siglongjmp(*target, 1);
    }
    else
    {
        reentered = true;
    }

    EXPECT_TRUE(reentered);
    EXPECT_EQ(close_status(), ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED);
}

TEST(range_replay_host, track_memory_and_get_host_pass_validate_arguments)
{
    auto value = 1;
    EXPECT_EQ(rocprofiler_range_replay_host_track_memory(nullptr, 4),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(rocprofiler_range_replay_host_track_memory(&value, 0),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(rocprofiler_range_replay_host_track_memory(&value, UINT64_MAX),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT)
        << "a region that wraps past the end of the address space";
    EXPECT_TRUE(range_replay::take_pending_host_regions().empty());
    EXPECT_EQ(rocprofiler_range_replay_get_host_pass(nullptr),
              ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT);

    auto pass = uint64_t{99};
    EXPECT_EQ(rocprofiler_range_replay_get_host_pass(&pass), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(pass, 0U) << "outside a range the host is on the application's own pass";
}

TEST(range_replay_host, regions_registered_before_begin_are_pending_in_order)
{
    auto a = std::array<int, 4>{};
    auto b = 0.0;
    ASSERT_EQ(rocprofiler_range_replay_host_track_memory(a.data(), sizeof(a)),
              ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(rocprofiler_range_replay_host_track_memory(&b, sizeof(b)),
              ROCPROFILER_STATUS_SUCCESS);

    const auto pending = range_replay::take_pending_host_regions();
    ASSERT_EQ(pending.size(), 2U);
    EXPECT_EQ(pending[0].ptr, a.data());
    EXPECT_EQ(pending[0].size, sizeof(a));
    EXPECT_EQ(pending[1].ptr, &b);
    EXPECT_TRUE(range_replay::take_pending_host_regions().empty());
}

TEST(range_replay_host, captured_regions_restore_their_entry_contents)
{
    auto data  = std::array<uint32_t, 8>{1, 2, 3, 4, 5, 6, 7, 8};
    auto other = uint64_t{42};

    auto regions = std::vector<range_replay::host_region_t>{};
    regions.emplace_back(range_replay::host::capture_region(data.data(), sizeof(data)));
    regions.emplace_back(range_replay::host::capture_region(&other, sizeof(other)));

    data.fill(0xDEADBEEF);
    other = 0;
    range_replay::host::restore_regions(regions);

    EXPECT_EQ(data, (std::array<uint32_t, 8>{1, 2, 3, 4, 5, 6, 7, 8}));
    EXPECT_EQ(other, 42U);
}

TEST(range_replay_host, overlapping_regions_restore_the_earliest_capture)
{
    auto data = std::array<uint32_t, 4>{1, 2, 3, 4};

    auto regions = std::vector<range_replay::host_region_t>{};
    regions.emplace_back(range_replay::host::capture_region(data.data(), sizeof(data)));
    // The range modifies part of the buffer, then registers that part again.
    data[1] = 20;
    data[2] = 30;
    regions.emplace_back(range_replay::host::capture_region(&data[1], 2 * sizeof(uint32_t)));

    data.fill(0);
    range_replay::host::restore_regions(regions);
    EXPECT_EQ(data, (std::array<uint32_t, 4>{1, 2, 3, 4}));

    // A later region extending past an earlier one still restores its own bytes.
    auto wide = std::array<uint32_t, 4>{1, 2, 3, 4};
    regions.clear();
    regions.emplace_back(range_replay::host::capture_region(wide.data(), 2 * sizeof(uint32_t)));
    wide[1] = 20;
    wide[2] = 30;
    regions.emplace_back(range_replay::host::capture_region(&wide[1], 3 * sizeof(uint32_t)));
    wide.fill(0);
    range_replay::host::restore_regions(regions);
    EXPECT_EQ(wide, (std::array<uint32_t, 4>{1, 2, 30, 4}));
}

// Random registrations over a buffer the range keeps writing: every byte a region covers is
// restored to its value at the earliest registration covering it, and bytes no region covers are
// untouched.
TEST(range_replay_host, random_overlapping_regions_restore_every_byte_from_its_earliest_capture)
{
    constexpr size_t width = 96;
    auto             rng   = std::mt19937{7};
    for(int trial = 0; trial < 500; ++trial)
    {
        auto buffer   = std::vector<uint8_t>(width);
        auto earliest = std::vector<int>(width, -1);
        for(auto& byte : buffer)
            byte = static_cast<uint8_t>(rng());

        auto regions = std::vector<range_replay::host_region_t>{};
        auto expect  = std::vector<uint8_t>(width);
        for(auto count = 1 + rng() % 6; count > 0; --count)
        {
            const auto begin = rng() % width;
            const auto size  = 1 + rng() % (width - begin);
            regions.emplace_back(range_replay::host::capture_region(buffer.data() + begin, size));
            for(size_t i = begin; i < begin + size; ++i)
            {
                if(earliest[i] >= 0) continue;
                earliest[i] = static_cast<int>(regions.size());
                expect[i]   = buffer[i];
            }
            for(auto& byte : buffer)
                byte = static_cast<uint8_t>(rng());
        }

        const auto untouched = buffer;
        range_replay::host::restore_regions(regions);
        for(size_t i = 0; i < width; ++i)
            ASSERT_EQ(buffer[i], earliest[i] >= 0 ? expect[i] : untouched[i])
                << "trial " << trial << " byte " << i;
    }
}

TEST(range_replay_host, regions_tracked_inside_a_range_are_captured_on_the_first_pass_only)
{
    auto* ctx = open_host_range(5);
    ASSERT_NE(ctx, nullptr);
    // As if enter_range had captured the entry state.
    ctx->host.snapshot_taken = true;

    auto first = 10;
    ASSERT_EQ(rocprofiler_range_replay_host_track_memory(&first, sizeof(first)),
              ROCPROFILER_STATUS_SUCCESS);
    ASSERT_EQ(ctx->host.regions.size(), 1U);

    ctx->host.pass = 1;
    auto pass      = uint64_t{0};
    ASSERT_EQ(rocprofiler_range_replay_get_host_pass(&pass), ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(pass, 1U);

    auto second = 20;
    ASSERT_EQ(rocprofiler_range_replay_host_track_memory(&second, sizeof(second)),
              ROCPROFILER_STATUS_SUCCESS);
    EXPECT_EQ(ctx->host.regions.size(), 1U) << "a re-executed pass must not re-capture";
    EXPECT_TRUE(range_replay::take_pending_host_regions().empty());

    first = 11;
    range_replay::host::restore_regions(ctx->host.regions);
    EXPECT_EQ(first, 10);

    EXPECT_EQ(close_status(), ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED);
}

TEST(range_replay_host, own_device_writes_do_not_decline_a_host_range)
{
    ASSERT_NE(open_host_range(1), nullptr);

    // Copies and memsets are part of the program a host range re-executes.
    range_replay::note_device_write(agent_a);
    range_replay::note_device_write(agent_b);

    EXPECT_EQ(close_status(), ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED);
}

TEST(range_replay_host, another_threads_device_write_declines_a_host_range)
{
    ASSERT_NE(open_host_range(1), nullptr);

    // No agent was bound: a host range snapshots every agent, so it matches any of them.
    std::thread{[]() { range_replay::note_device_write(agent_b); }}.join();

    EXPECT_EQ(close_status(), ROCPROFILER_RANGE_REPLAY_STATUS_MEMORY_COPY_IN_RANGE);
}

TEST(range_replay_host, another_threads_dispatch_on_any_agent_declines_a_host_range)
{
    ASSERT_NE(open_host_range(1), nullptr);

    range_replay::note_foreign_dispatch(agent_a);  // same thread: ignored
    std::thread{[]() { range_replay::note_foreign_dispatch(agent_b); }}.join();

    EXPECT_EQ(close_status(), ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
}

TEST(range_replay_host, dispatch_from_another_range_owner_declines_a_host_range)
{
    ASSERT_NE(open_host_range(1), nullptr);

    std::thread{[]() {
        ASSERT_NE(open_host_range(2), nullptr);
        range_replay::note_foreign_dispatch(agent_b);
        EXPECT_EQ(close_status(), ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED)
            << "a submission does not interfere with its own range";
    }}.join();

    EXPECT_EQ(close_status(), ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
}

TEST(range_replay_host, an_unbound_packet_range_ignores_other_threads)
{
    ASSERT_TRUE(range_replay::open_range(1));

    // The packet rule, unchanged: a range that has recorded nothing has no agent to interfere with.
    std::thread{[]() {
        range_replay::note_foreign_dispatch(agent_a);
        range_replay::note_device_write(agent_a);
    }}.join();

    EXPECT_EQ(close_status(), ROCPROFILER_RANGE_REPLAY_STATUS_REPLAYED);
}

TEST(range_replay_host, code_object_unload_declines_a_host_range)
{
    auto* ctx = open_host_range(1);
    ASSERT_NE(ctx, nullptr);
    ctx->host.snapshot_taken = true;

    // Executable globals in the entry snapshot must not be restored after their owner unloads.
    range_replay::note_code_object_unload();

    EXPECT_EQ(close_status(), ROCPROFILER_RANGE_REPLAY_STATUS_CODE_OBJECT_CHANGED_IN_RANGE);
}

TEST(range_replay_host, executable_retirement_waits_for_snapshot_restore_guard)
{
    auto* ctx = open_host_range(1);
    ASSERT_NE(ctx, nullptr);
    ctx->host.snapshot_taken = true;

    auto restore_guard = std::shared_lock{rocprofiler::code_object::executable_lifetime_mutex()};
    auto attempted     = std::promise<bool>{};
    auto blocked       = attempted.get_future();
    auto unload        = std::thread{[&]() {
        auto retirement_guard = std::unique_lock{
            rocprofiler::code_object::executable_lifetime_mutex(), std::defer_lock};
        const bool must_wait = !retirement_guard.try_lock();
        attempted.set_value(must_wait);
        if(must_wait) retirement_guard.lock();
        range_replay::note_code_object_unload();
    }};

    EXPECT_TRUE(blocked.get());
    range_replay::fold_external_decline(*ctx);
    EXPECT_TRUE(ctx->record.eligible()) << "the executable cannot retire during restoration";
    restore_guard.unlock();
    unload.join();

    EXPECT_EQ(close_status(), ROCPROFILER_RANGE_REPLAY_STATUS_CODE_OBJECT_CHANGED_IN_RANGE);
}

TEST(range_replay_host, dispatch_counting_stops_at_a_decline)
{
    auto record = range_replay::range_record_t{1};
    record.count_dispatches(3);
    record.count_dispatches(2);
    EXPECT_EQ(record.observed_dispatch_count(), 5U);

    record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
    record.count_dispatches(4);
    EXPECT_EQ(record.observed_dispatch_count(), 5U);
}

namespace
{
// Namespace scope rather than locals of the test: objects the range modifies between the
// sigsetjmp and the siglongjmp have indeterminate values afterwards unless they are volatile or
// have static storage.
std::array<int, 4> jump_state  = {};
std::array<int, 3> jump_sums   = {};
int                jump_passes = 0;
}  // namespace

TEST(range_replay_host, a_jump_re_executes_the_range_over_restored_host_state)
{
    // The control flow end() drives, with only the host half: capture at entry, run, restore, jump.
    jump_state  = {1, 2, 3, 4};
    jump_sums   = {};
    jump_passes = 0;

    static auto regions = std::vector<range_replay::host_region_t>{};
    regions.clear();
    regions.emplace_back(range_replay::host::capture_region(jump_state.data(), sizeof(jump_state)));

    if(sigsetjmp(*static_cast<sigjmp_buf*>(range_replay::host_jmp_target()), 1) != 0)
    {
        // Re-entry: the range runs again from here.
    }

    // The range: host computation that is not idempotent, so a pass over un-restored state differs.
    for(auto& v : jump_state)
        v *= 2;
    jump_sums.at(jump_passes) = jump_state[0] + jump_state[1] + jump_state[2] + jump_state[3];
    ++jump_passes;

    if(jump_passes < 3)
    {
        range_replay::host::restore_regions(regions);
        siglongjmp(*static_cast<sigjmp_buf*>(range_replay::host_jmp_target()), jump_passes);
    }

    EXPECT_EQ(jump_passes, 3);
    EXPECT_EQ(jump_sums, (std::array<int, 3>{20, 20, 20}));
    regions.clear();
}

TEST(range_replay_host, pending_region_capture_failures_decline_without_throwing)
{
    auto value                = 7;
    auto ctx                  = range_replay::range_context_t{};
    ctx.plan.replay_requested = true;
    auto pending              = std::vector<range_replay::pending_host_region_t>{
        {&value, sizeof(value)}, {&value, std::vector<uint8_t>{}.max_size() + 1}};

    EXPECT_NO_THROW(range_replay::host::enter_range(ctx, std::move(pending)));
    EXPECT_EQ(ctx.record.status(), ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);
    EXPECT_FALSE(ctx.host.snapshot_taken);
    EXPECT_TRUE(ctx.host.regions.empty());
    EXPECT_EQ(value, 7);
}

TEST(range_replay_host, in_range_region_capture_failures_decline_without_throwing)
{
    auto value              = 7;
    auto ctx                = range_replay::range_context_t{};
    ctx.host.enabled        = true;
    ctx.host.snapshot_taken = true;
    range_replay::host::track_region(ctx, &value, sizeof(value));
    ASSERT_EQ(ctx.host.regions.size(), 1U);

    EXPECT_NO_THROW(
        range_replay::host::track_region(ctx, &value, std::vector<uint8_t>{}.max_size() + 1));
    EXPECT_EQ(ctx.record.status(), ROCPROFILER_RANGE_REPLAY_STATUS_SNAPSHOT_FAILED);
    EXPECT_TRUE(ctx.host.regions.empty());
    range_replay::host::track_region(ctx, &value, sizeof(value));
    EXPECT_TRUE(ctx.host.regions.empty()) << "a declined range must not keep capturing";
    EXPECT_EQ(value, 7);
}

TEST(range_replay_host, replacing_or_resizing_an_entry_allocation_declines_before_restore)
{
    namespace mt     = ::rocprofiler::kernel_replay::memory_tracker;
    auto       value = 7;
    const auto agent = hsa_agent_t{.handle = agent_a};
    for(const auto replacement :
        {mt::alloc_info_t{sizeof(value) + 1, agent, 1}, mt::alloc_info_t{sizeof(value), agent, 2}})
    {
        auto ctx                  = range_replay::range_context_t{};
        ctx.plan.replay_requested = true;
        ctx.record.count_dispatches(1);
        ctx.host.snapshot_taken     = true;
        auto agent_state            = range_replay::host_agent_state_t{};
        agent_state.hsa_agent       = agent;
        agent_state.agent_id.handle = agent_a;
        mt::inventory().wlock([&](auto& map) {
            map[&value] = mt::alloc_info_t{sizeof(value), agent, 1};
        });
        agent_state.tracked = mt::snap_allocation_identity(agent);
        EXPECT_TRUE(mt::allocations_match(agent, agent_state.tracked));
        ctx.host.agents.emplace_back(std::move(agent_state));
        ctx.host.regions.emplace_back(range_replay::host::capture_region(&value, sizeof(value)));
        ++value;
        mt::inventory().wlock([&](auto& map) { map[&value] = replacement; });

        const auto result = range_replay::host::finish_pass(ctx);
        EXPECT_EQ(result.next_pass, 0U);
        EXPECT_EQ(result.status, ROCPROFILER_RANGE_REPLAY_STATUS_ALLOCATION_CHANGED_IN_RANGE);
        EXPECT_EQ(value, 8) << "the host snapshot must not be restored after an identity change";
        mt::record_free(&value);
        value = 7;
    }
}

TEST(range_replay_host, allocation_change_after_initial_checks_declines_before_any_agent_restore)
{
    namespace mt                = ::rocprofiler::kernel_replay::memory_tracker;
    auto first                  = 7;
    auto second                 = 11;
    auto ctx                    = range_replay::range_context_t{};
    ctx.plan.replay_requested   = true;
    ctx.plan.indefinite         = true;
    ctx.plan.user_data.ptr      = &second;
    ctx.plan.replay_continue_cb = [](uint64_t, uint64_t, uint64_t, rocprofiler_user_data_t data) {
        mt::inventory().wlock([&](auto& map) { ++map.at(data.ptr).lifetime_id; });
        return 1;
    };
    ctx.host.pass           = 1;
    ctx.host.snapshot_taken = true;

    for(const auto& item : {std::pair<void*, uint64_t>{&first, agent_a}, {&second, agent_b}})
    {
        auto state             = range_replay::host_agent_state_t{};
        state.hsa_agent.handle = item.second;
        state.agent_id.handle  = item.second;
        mt::inventory().wlock([&](auto& map) {
            map[item.first] = mt::alloc_info_t{sizeof(int), state.hsa_agent, 1};
        });
        state.tracked = mt::snap_allocation_identity(state.hsa_agent);
        // A complete snapshot with no storage behind it: a restore that started would fail its
        // copy.
        namespace ms          = ::rocprofiler::kernel_replay::memory_snapshot;
        state.snapshot.status = ms::capture_status::complete;
        state.snapshot.regions.push_back(
            ms::snapshot_region_t{sizeof(int), item.first, ms::liveness_kind::tracked_allocation});
        state.snapshot.segments.emplace_back();
        state.snapshot.extents.push_back(ms::snapshot_extent_t{sizeof(int), 0, 0, 0, 0});
        ctx.host.agents.emplace_back(std::move(state));
        ctx.host.regions.emplace_back(range_replay::host::capture_region(item.first, sizeof(int)));
    }
    ++first;
    ++second;

    // The callback changes the second agent's identity after the initial allocation check. No
    // device copy may start on the first agent before the second agent's identity is validated.
    const auto result = range_replay::host::finish_pass(ctx);
    EXPECT_EQ(result.next_pass, 0U);
    EXPECT_EQ(result.status, ROCPROFILER_RANGE_REPLAY_STATUS_ALLOCATION_CHANGED_IN_RANGE);
    EXPECT_EQ(first, 8);
    EXPECT_EQ(second, 12);
    mt::record_free(&first);
    mt::record_free(&second);
}

TEST(range_replay_host, device_write_from_a_continuation_callback_declines_before_restore)
{
    auto value   = 7;
    auto ctx     = range_replay::range_context_t{};
    ctx.external = std::make_shared<range_replay::external_decline_t>();
    // Copies the application made during the pass are already counted and must not decline.
    ctx.external->owning_device_writes.store(3);
    ctx.plan.replay_requested   = true;
    ctx.plan.indefinite         = true;
    ctx.plan.user_data.ptr      = &ctx;
    ctx.plan.replay_continue_cb = [](uint64_t, uint64_t, uint64_t, rocprofiler_user_data_t data) {
        auto& range = *static_cast<range_replay::range_context_t*>(data.ptr);
        range.external->owning_device_writes.fetch_add(1);
        return 1;
    };
    ctx.host.pass           = 1;
    ctx.host.snapshot_taken = true;
    ctx.host.regions.emplace_back(range_replay::host::capture_region(&value, sizeof(value)));
    ++value;

    const auto result = range_replay::host::finish_pass(ctx);
    EXPECT_EQ(result.next_pass, 0U);
    EXPECT_EQ(result.status, ROCPROFILER_RANGE_REPLAY_STATUS_MEMORY_COPY_IN_RANGE);
    EXPECT_EQ(value, 8) << "a callback copy must decline before the entry snapshot is restored";
}

TEST(range_replay_host, continuation_unload_is_folded_after_reacquiring_executable_lifetime)
{
    auto value                  = 7;
    auto ctx                    = range_replay::range_context_t{};
    ctx.external                = std::make_shared<range_replay::external_decline_t>();
    ctx.plan.replay_requested   = true;
    ctx.plan.indefinite         = true;
    ctx.plan.user_data.ptr      = &ctx;
    ctx.plan.replay_continue_cb = [](uint64_t, uint64_t, uint64_t, rocprofiler_user_data_t data) {
        auto& range    = *static_cast<range_replay::range_context_t*>(data.ptr);
        auto  acquired = false;
        std::thread{[&] {
            auto guard = std::unique_lock{::rocprofiler::code_object::executable_lifetime_mutex(),
                                          std::try_to_lock};
            acquired   = guard.owns_lock();
            if(acquired)
                range_replay::publish_external_decline(
                    *range.external, ROCPROFILER_RANGE_REPLAY_STATUS_CODE_OBJECT_CHANGED_IN_RANGE);
        }}.join();
        EXPECT_TRUE(acquired) << "continuation callbacks must not hold executable lifetime locks";
        return 1;
    };
    ctx.host.pass           = 1;
    ctx.host.snapshot_taken = true;
    ctx.host.regions.emplace_back(range_replay::host::capture_region(&value, sizeof(value)));
    ++value;

    const auto result = range_replay::host::finish_pass(ctx);
    EXPECT_EQ(result.next_pass, 0U);
    EXPECT_EQ(result.status, ROCPROFILER_RANGE_REPLAY_STATUS_CODE_OBJECT_CHANGED_IN_RANGE);
    EXPECT_EQ(value, 8);
}

namespace
{
namespace hsa = ::rocprofiler::hsa;
namespace rrt = ::rocprofiler::range_replay::test;

// Production fences wait about a minute before they give up.
constexpr auto fence_timeout_budget = std::chrono::milliseconds{2};

range_replay::host_agent_state_t
host_agent(uint64_t handle)
{
    auto state             = range_replay::host_agent_state_t{};
    state.hsa_agent.handle = handle;
    state.agent_id.handle  = handle;
    return state;
}
}  // namespace

TEST(range_replay_host, gpu_work_that_outlasts_the_pass_fence_declines_instead_of_aborting)
{
    auto  agent      = rrt::test_agent_t{agent_a};
    auto& controller = *hsa::get_queue_controller();
    auto  hsa_queue  = hsa_queue_t{};
    hsa_queue.id     = 1;
    auto& queue      = rrt::add_test_queue(controller, hsa_queue, agent);
    // A completion handler that is still running when the pass ends.
    queue.async_started();

    auto value                = 7;
    auto ctx                  = range_replay::range_context_t{};
    ctx.plan.replay_requested = true;
    ctx.record.count_dispatches(1);
    ctx.host.snapshot_taken = true;
    ctx.host.fence_budget   = fence_timeout_budget;
    ctx.host.agents.emplace_back(host_agent(agent_a));
    ctx.host.regions.emplace_back(range_replay::host::capture_region(&value, sizeof(value)));
    ++value;

    const auto result = range_replay::host::finish_pass(ctx);
    EXPECT_EQ(result.next_pass, 0U);
    EXPECT_EQ(result.status, ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
    EXPECT_EQ(value, 8) << "a range whose fence timed out must not restore its entry state";

    queue.async_complete();
    controller.destroy_queue(&hsa_queue);
}

TEST(range_replay_host, gpu_work_a_continuation_callback_leaves_running_declines_at_the_refence)
{
    struct callback_state_t
    {
        rrt::test_queue_t* queue           = nullptr;
        int                continue_replay = 0;
    };

    // Stopping and continuing both re-fence the work the callback submitted.
    for(const auto continue_replay : {0, 1})
    {
        auto  agent      = rrt::test_agent_t{agent_a};
        auto& controller = *hsa::get_queue_controller();
        auto  hsa_queue  = hsa_queue_t{};
        hsa_queue.id     = 2;
        auto& queue      = rrt::add_test_queue(controller, hsa_queue, agent);
        auto  state      = callback_state_t{&queue, continue_replay};

        auto value                = 7;
        auto ctx                  = range_replay::range_context_t{};
        ctx.plan.replay_requested = true;
        ctx.plan.indefinite       = true;
        ctx.plan.user_data.ptr    = &state;
        ctx.plan.replay_continue_cb =
            [](uint64_t, uint64_t, uint64_t, rocprofiler_user_data_t data) {
                // Dispatches on agent_a and returns before that dispatch completes.
                auto& callback = *static_cast<callback_state_t*>(data.ptr);
                hsa::agent_submit_epoch(rocprofiler_agent_id_t{.handle = agent_a}).fetch_add(1);
                callback.queue->async_started();
                return callback.continue_replay;
            };
        ctx.host.pass           = 1;
        ctx.host.snapshot_taken = true;
        ctx.host.fence_budget   = fence_timeout_budget;
        ctx.host.agents.emplace_back(host_agent(agent_a));
        ctx.host.regions.emplace_back(range_replay::host::capture_region(&value, sizeof(value)));
        ++value;

        const auto result = range_replay::host::finish_pass(ctx);
        EXPECT_EQ(result.next_pass, 0U) << "continue_replay=" << continue_replay;
        EXPECT_EQ(result.status, ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH)
            << "continue_replay=" << continue_replay;
        EXPECT_EQ(value, 8) << "continue_replay=" << continue_replay;

        queue.async_complete();
        controller.destroy_queue(&hsa_queue);
    }
}

namespace
{
struct peer_exchange_t
{
    rocprofiler_range_replay_peer_sync_phase_t phase = ROCPROFILER_RANGE_REPLAY_PEER_SYNC_PASS_END;
    uint64_t                                   pass  = 0;
    uint32_t                                   local = 0;
};

// The exchanges the tool's collective saw, and the queue a continuation callback leaves busy.
struct peer_job_t
{
    std::vector<peer_exchange_t> exchanges = {};
    rrt::test_queue_t*           queue     = nullptr;
};

uint32_t
record_peer_sync(uint64_t,
                 uint64_t                                   pass,
                 rocprofiler_range_replay_peer_sync_phase_t phase,
                 uint32_t                                   local,
                 rocprofiler_user_data_t                    data)
{
    static_cast<peer_job_t*>(data.ptr)->exchanges.push_back({phase, pass, local});
    // Every peer offers what this process offers.
    return local;
}
}  // namespace

// The peers of a multi-process job wait in the PASS_END collective, so a fence timeout must
// decline through it exactly once rather than leave the boundary without it.
TEST(range_replay_host, a_fence_timeout_declines_through_the_pass_end_exchange)
{
    // Pass 0 times out in the pass fence. Pass 1 times out re-fencing the work its continuation
    // callback left running, before the job agrees on the next pass.
    for(const auto pass : {uint64_t{0}, uint64_t{1}})
    {
        auto  agent      = rrt::test_agent_t{agent_a};
        auto& controller = *hsa::get_queue_controller();
        auto  hsa_queue  = hsa_queue_t{};
        hsa_queue.id     = 3;
        auto& queue      = rrt::add_test_queue(controller, hsa_queue, agent);
        auto  job        = peer_job_t{};
        job.queue        = &queue;

        auto value                = 7;
        auto ctx                  = range_replay::range_context_t{};
        ctx.plan.replay_requested = true;
        ctx.plan.indefinite       = true;
        ctx.plan.user_data.ptr    = &job;
        ctx.plan.peer_sync_cb     = record_peer_sync;
        ctx.plan.replay_continue_cb =
            [](uint64_t, uint64_t, uint64_t, rocprofiler_user_data_t data) {
                hsa::agent_submit_epoch(rocprofiler_agent_id_t{.handle = agent_a}).fetch_add(1);
                static_cast<peer_job_t*>(data.ptr)->queue->async_started();
                return 1;
            };
        ctx.record.count_dispatches(1);
        ctx.host.pass           = pass;
        ctx.host.snapshot_taken = true;
        ctx.host.fence_budget   = fence_timeout_budget;
        ctx.host.agents.emplace_back(host_agent(agent_a));
        ctx.host.regions.emplace_back(range_replay::host::capture_region(&value, sizeof(value)));
        ++value;
        if(pass == 0) queue.async_started();

        const auto result = range_replay::host::finish_pass(ctx);
        EXPECT_EQ(result.next_pass, 0U) << "pass=" << pass;
        EXPECT_EQ(result.status, ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH)
            << "pass=" << pass;
        EXPECT_EQ(value, 8) << "pass=" << pass;
        EXPECT_EQ(job.exchanges.size(), 1U) << "pass=" << pass;
        if(!job.exchanges.empty())
        {
            EXPECT_EQ(job.exchanges.front().phase, ROCPROFILER_RANGE_REPLAY_PEER_SYNC_PASS_END);
            EXPECT_EQ(job.exchanges.front().pass, pass);
            EXPECT_EQ(job.exchanges.front().local, range_replay::peer::local_flags(false, false))
                << "a declined process must not offer to continue";
        }

        queue.async_complete();
        controller.destroy_queue(&hsa_queue);
    }
}

TEST(range_replay_host, unarmed_and_opt_out_boundaries_still_exchange_with_peers)
{
    auto job = peer_job_t{};

    // Unarmed / pre-declined range sends local_flags(false, false) = 0 at pass 0.
    {
        auto ctx               = range_replay::range_context_t{};
        ctx.plan.user_data.ptr = &job;
        ctx.plan.peer_sync_cb  = record_peer_sync;
        ctx.record.decline(ROCPROFILER_RANGE_REPLAY_STATUS_HOST_JMP_NOT_SET);
        range_replay::host::exchange_unarmed_boundary(ctx);
    }

    // Opt-out range (e.g. a rank whose tool returned 1 pass for an roctxRangePushA range)
    // sends local_flags(true, false) = ELIGIBLE at pass 0 so peers stop cleanly instead of
    // hanging in the collective.
    {
        auto ctx               = range_replay::range_context_t{};
        ctx.plan.user_data.ptr = &job;
        ctx.plan.peer_sync_cb  = record_peer_sync;
        range_replay::host::exchange_unarmed_boundary(ctx);
    }

    ASSERT_EQ(job.exchanges.size(), 2U);
    EXPECT_EQ(job.exchanges[0].phase, ROCPROFILER_RANGE_REPLAY_PEER_SYNC_PASS_END);
    EXPECT_EQ(job.exchanges[0].pass, 0U);
    EXPECT_EQ(job.exchanges[0].local, range_replay::peer::local_flags(false, false));
    EXPECT_EQ(job.exchanges[1].phase, ROCPROFILER_RANGE_REPLAY_PEER_SYNC_PASS_END);
    EXPECT_EQ(job.exchanges[1].pass, 0U);
    EXPECT_EQ(job.exchanges[1].local, range_replay::peer::local_flags(true, false));
}

namespace
{
// The end of a range's first pass: it dispatched, captured `value` at entry, and changed it since.
void
end_first_pass(range_replay::range_context_t& ctx,
               int&                           value,
               std::chrono::milliseconds      fence_budget)
{
    ctx.plan.replay_requested = true;
    ctx.record.count_dispatches(1);
    ctx.host.snapshot_taken = true;
    ctx.host.fence_budget   = fence_budget;
    ctx.host.agents.emplace_back(host_agent(agent_a));
    ctx.host.regions.emplace_back(range_replay::host::capture_region(&value, sizeof(value)));
    ++value;
}
}  // namespace

TEST(range_replay_host, a_ring_that_stays_full_declines_the_fence_and_returns_its_signal)
{
    rrt::install_process_signal_table();
    auto  agent      = rrt::test_agent_t{agent_a};
    auto& controller = *hsa::get_queue_controller();
    auto  ring       = rrt::fake_ring_t{21};
    ring.fill();
    rrt::add_ring_queue(controller, ring, agent);
    const auto free_signals = rrt::free_pooled_signals();

    auto value = 7;
    auto ctx   = range_replay::range_context_t{};
    end_first_pass(ctx, value, std::chrono::milliseconds{20});

    const auto result = range_replay::host::finish_pass(ctx);
    EXPECT_EQ(result.next_pass, 0U);
    EXPECT_EQ(result.status, ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
    EXPECT_EQ(value, 8) << "a range whose fence timed out must not restore its entry state";
    EXPECT_EQ(ring.write_index.load(), ring.read_index.load() + rrt::fake_ring_t::size)
        << "a fence that found no free slot must not claim one";
    EXPECT_EQ(rrt::free_pooled_signals(), free_signals)
        << "the signal of a barrier that was never written goes back to the pool";

    controller.destroy_queue(&ring.queue);
}

TEST(range_replay_host, a_barrier_that_outlasts_the_fence_keeps_its_signal_out_of_the_pool)
{
    rrt::install_process_signal_table();
    auto  agent      = rrt::test_agent_t{agent_a};
    auto& controller = *hsa::get_queue_controller();
    auto  ring       = rrt::fake_ring_t{22};
    rrt::add_ring_queue(controller, ring, agent);
    const auto free_signals = rrt::free_pooled_signals();

    auto value = 7;
    auto ctx   = range_replay::range_context_t{};
    end_first_pass(ctx, value, std::chrono::milliseconds{20});

    const auto result = range_replay::host::finish_pass(ctx);
    EXPECT_EQ(result.status, ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
    EXPECT_EQ(value, 8);
    ASSERT_EQ(ring.write_index.load(), 1U) << "the fence writes one barrier";
    const auto completion = ring.packets.front().completion_signal;
    ASSERT_NE(completion.handle, 0U);
    EXPECT_EQ(rrt::counter(completion).load(), 1) << "the barrier has not retired";
    EXPECT_EQ(rrt::free_pooled_signals(), free_signals - 1)
        << "the packet processor still owns the signal of a barrier in the ring";

    // As the packet processor does once the work ahead of the barrier finishes.
    rrt::counter(completion) -= 1;
    controller.destroy_queue(&ring.queue);
}

// The work on each of two queues takes 60% of the budget: either alone fits in it, both in a row
// do not.
TEST(range_replay_host, one_fence_waits_one_budget_however_many_queues_it_covers)
{
    rrt::install_process_signal_table();
    constexpr auto budget     = std::chrono::milliseconds{500};
    auto           agent      = rrt::test_agent_t{agent_a};
    auto&          controller = *hsa::get_queue_controller();
    auto           ring_a     = rrt::fake_ring_t{23};
    auto           ring_b     = rrt::fake_ring_t{24};
    rrt::add_ring_queue(controller, ring_a, agent);
    rrt::add_ring_queue(controller, ring_b, agent);

    auto value = 7;
    auto ctx   = range_replay::range_context_t{};
    end_first_pass(ctx, value, budget);

    auto elapsed = std::chrono::steady_clock::duration{};
    {
        auto       gpu_a  = rrt::fake_packet_processor_t{ring_a, budget * 6 / 10};
        auto       gpu_b  = rrt::fake_packet_processor_t{ring_b, budget * 6 / 10};
        const auto start  = std::chrono::steady_clock::now();
        const auto result = range_replay::host::finish_pass(ctx);
        elapsed           = std::chrono::steady_clock::now() - start;
        EXPECT_EQ(result.status, ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
        EXPECT_EQ(value, 8);
    }
    EXPECT_LT(elapsed, budget * 3 / 2)
        << "the second queue's barrier may only wait for what is left of the fence's budget";

    controller.destroy_queue(&ring_a.queue);
    controller.destroy_queue(&ring_b.queue);
}

TEST(range_replay_host, fence_timeout_takes_whole_milliseconds_and_ignores_anything_else)
{
    using std::chrono::milliseconds;
    const auto parse = [](const char* value) {
        return range_replay::host::parse_fence_timeout(std::string{value});
    };
    const auto drain_budget = milliseconds{std::chrono::seconds{hsa::drain_budget_secs}};

    EXPECT_EQ(range_replay::host::parse_fence_timeout(std::nullopt), drain_budget);
    EXPECT_EQ(parse("1000"), milliseconds{1000});
    EXPECT_EQ(parse("1"), milliseconds{1});
    EXPECT_EQ(parse("3600000"), range_replay::host::max_fence_timeout);
    for(const auto* invalid :
        {"", "0", "-5", "3600001", "1.5", "250ms", " 250 ", "abc", "99999999999999999999"})
        EXPECT_EQ(parse(invalid), drain_budget) << "'" << invalid << "'";
}

TEST(range_replay_host, a_host_range_fences_with_the_configured_timeout)
{
    EXPECT_EQ(range_replay::host_range_state_t{}.fence_budget, range_replay::host::fence_timeout());
}
