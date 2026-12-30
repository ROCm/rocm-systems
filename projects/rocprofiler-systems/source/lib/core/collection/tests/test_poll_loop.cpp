// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/clocks.hpp"
#include "core/collection/poll_loop.hpp"
#include "core/collection/tests/wait_helpers.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <future>
#include <latch>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace rocprofsys::collection
{
namespace
{
using namespace std::chrono_literals;
using testing::call_counter;
using testing::failing_thread_creation;
using testing::k_timeout;
using testing::latch_releaser;

constexpr auto k_fast_interval = std::chrono::nanoseconds{ 1ms };
constexpr auto k_slow_interval = std::chrono::nanoseconds{ 1h };
constexpr int  k_wanted_ticks  = 5;

/** A poll_loop callback that counts its calls and keeps going. */
[[nodiscard]] poll_loop::callback
counting(call_counter& counter)
{
    return [&counter](std::uint64_t) {
        counter();
        return true;
    };
}

[[nodiscard]] bool
is_ready(const std::future<void>& future)
{
    return future.wait_for(k_timeout) == std::future_status::ready;
}

void
throw_non_std_exception()
{
    std::rethrow_exception(std::make_exception_ptr(k_wanted_ticks));
}
}  // namespace

TEST(next_tick, an_on_time_tick_moves_to_the_next_grid_point)
{
    constexpr auto k_start    = std::chrono::steady_clock::time_point{};
    constexpr auto k_interval = std::chrono::nanoseconds{ 10ms };

    static_assert(next_tick(k_start, k_start, k_interval) == k_start + k_interval);
    static_assert(next_tick(k_start, k_start + k_interval / 2, k_interval) ==
                  k_start + k_interval);
}

TEST(next_tick, missed_ticks_are_skipped_without_drift)
{
    constexpr auto k_start    = std::chrono::steady_clock::time_point{};
    constexpr auto k_interval = std::chrono::nanoseconds{ 10ms };

    static_assert(next_tick(k_start, k_start + 25ms, k_interval) ==
                  k_start + 3 * k_interval);
    static_assert(next_tick(k_start, k_start + 2 * k_interval, k_interval) ==
                  k_start + 3 * k_interval);
    static_assert(next_tick(k_start + 3 * k_interval, k_start + 3 * k_interval + 1ns,
                            k_interval) == k_start + 4 * k_interval);
}

TEST(poll_loop, interval_above_the_maximum_is_clamped_and_the_first_tick_is_immediate)
{
    call_counter ticks{ 1 };
    poll_loop    sched{ "test" };

    sched.start(std::chrono::nanoseconds::max(), counting(ticks));

    EXPECT_TRUE(ticks.wait());
}

TEST(poll_loop, first_tick_is_immediate_and_ticks_repeat)
{
    call_counter ticks{ k_wanted_ticks };
    poll_loop    sched{ "test" };

    sched.start(k_fast_interval, counting(ticks));

    EXPECT_TRUE(ticks.wait());
}

TEST(poll_loop, first_tick_is_immediate_with_a_slow_interval)
{
    call_counter ticks{ 1 };
    poll_loop    sched{ "test" };

    sched.start(k_slow_interval, counting(ticks));

    EXPECT_TRUE(ticks.wait());
}

TEST(poll_loop, callback_gets_the_timeline_time)
{
    std::promise<std::uint64_t> seen;
    auto                        seen_future = seen.get_future();
    std::atomic<bool>           first{ true };
    poll_loop                   sched{ "test" };
    const auto                  before = clocks::timeline::now_ns();

    sched.start(k_slow_interval, [&](std::uint64_t now) {
        if(first.exchange(false))
        {
            seen.set_value(now);
        }
        return true;
    });

    ASSERT_EQ(seen_future.wait_for(k_timeout), std::future_status::ready);
    const auto after = clocks::timeline::now_ns();
    const auto now   = seen_future.get();
    EXPECT_GE(now, before);
    EXPECT_LE(now, after);
}

TEST(poll_loop, thread_start_runs_on_the_thread_before_the_first_tick)
{
    std::atomic<bool>  started{ false };
    std::thread::id    start_thread;
    std::promise<bool> first_tick_after_start;
    auto               first_tick_future = first_tick_after_start.get_future();
    std::atomic<bool>  first{ true };
    poll_loop          sched{ "test" };

    sched.start(
        k_slow_interval,
        [&](std::uint64_t) {
            if(first.exchange(false))
            {
                first_tick_after_start.set_value(
                    started.load() && start_thread == std::this_thread::get_id());
            }
            return true;
        },
        [&] {
            start_thread = std::this_thread::get_id();
            started      = true;
        });

    ASSERT_EQ(first_tick_future.wait_for(k_timeout), std::future_status::ready);
    EXPECT_TRUE(first_tick_future.get());
}

TEST(poll_loop, throwing_thread_start_ends_the_thread_without_a_tick)
{
    std::promise<void> exited;
    const auto         exited_future = exited.get_future();
    std::atomic<int>   ticks{ 0 };
    poll_loop          sched{ "test" };

    sched.start(
        k_fast_interval,
        [&](std::uint64_t) {
            ++ticks;
            return true;
        },
        [&] {
            exited.set_value_at_thread_exit();
            throw std::runtime_error("thread start failed");
        });

    EXPECT_TRUE(is_ready(exited_future));
    EXPECT_EQ(ticks.load(), 0);
}

TEST(poll_loop, start_that_cannot_create_its_thread_throws_and_can_be_retried)
{
    call_counter ticks{ 1 };
    poll_loop    sched{ "test" };
    {
        const failing_thread_creation no_threads;
        EXPECT_THROW(sched.start(k_slow_interval, counting(ticks)), std::system_error);
    }

    sched.start(k_slow_interval, counting(ticks));

    EXPECT_TRUE(ticks.wait());
}

TEST(poll_loop, stop_returns_from_a_long_wait)
{
    call_counter ticks{ 1 };
    poll_loop    sched{ "test" };
    sched.start(k_slow_interval, counting(ticks));
    ASSERT_TRUE(ticks.wait());

    sched.stop();

    EXPECT_EQ(ticks.count(), 1);
}

TEST(poll_loop, stop_without_start_is_a_no_op)
{
    poll_loop sched{ "test" };

    sched.stop();
}

TEST(poll_loop, callback_returning_false_ends_the_thread)
{
    std::promise<void> exited;
    const auto         exited_future = exited.get_future();
    std::atomic<int>   calls{ 0 };
    poll_loop          sched{ "test" };

    sched.start(k_fast_interval, [&](std::uint64_t) {
        exited.set_value_at_thread_exit();
        ++calls;
        return false;
    });

    EXPECT_TRUE(is_ready(exited_future));
    EXPECT_EQ(calls.load(), 1);
}

TEST(poll_loop, std_exception_in_the_callback_ends_the_thread)
{
    std::promise<void> exited;
    const auto         exited_future = exited.get_future();
    std::atomic<int>   calls{ 0 };
    poll_loop          sched{ "test" };

    sched.start(k_fast_interval, [&](std::uint64_t) -> bool {
        exited.set_value_at_thread_exit();
        ++calls;
        throw std::runtime_error("poll failed");
    });

    EXPECT_TRUE(is_ready(exited_future));
    EXPECT_EQ(calls.load(), 1);
}

TEST(poll_loop, non_std_exception_in_the_callback_ends_the_thread)
{
    std::promise<void> exited;
    const auto         exited_future = exited.get_future();
    std::atomic<int>   calls{ 0 };
    poll_loop          sched{ "test" };

    sched.start(k_fast_interval, [&](std::uint64_t) -> bool {
        exited.set_value_at_thread_exit();
        ++calls;
        throw_non_std_exception();
        return true;
    });

    EXPECT_TRUE(is_ready(exited_future));
    EXPECT_EQ(calls.load(), 1);
}

TEST(poll_loop, stop_from_the_callback_detaches_and_the_thread_ends)
{
    std::promise<void> exited;
    const auto         exited_future = exited.get_future();
    poll_loop          sched{ "test" };

    sched.start(k_fast_interval, [&](std::uint64_t) {
        exited.set_value_at_thread_exit();
        sched.stop();
        return true;
    });

    EXPECT_TRUE(is_ready(exited_future));
}

TEST(poll_loop, stop_from_the_first_tick_is_safe_repeatedly)
{
    constexpr int k_iterations = 300;

    for(int iter = 0; iter < k_iterations; ++iter)
    {
        std::promise<void> exited;
        const auto         exited_future = exited.get_future();
        call_counter       callback_runs{ 1 };
        poll_loop          sched{ "test" };

        sched.start(std::chrono::nanoseconds{ 1ms }, [&](std::uint64_t) {
            exited.set_value_at_thread_exit();
            callback_runs();
            sched.stop();
            return true;
        });

        ASSERT_TRUE(is_ready(exited_future)) << "Iteration " << iter;
        ASSERT_TRUE(callback_runs.wait()) << "Callback did not run on iteration " << iter;
    }
}

TEST(poll_loop, second_start_throws)
{
    poll_loop sched{ "test" };
    sched.start(k_slow_interval, [](std::uint64_t) { return true; });

    EXPECT_THROW(sched.start(k_slow_interval, [](std::uint64_t) { return true; }),
                 std::logic_error);
}

TEST(poll_loop, non_positive_interval_throws)
{
    poll_loop sched{ "test" };

    EXPECT_THROW(
        sched.start(std::chrono::nanoseconds::zero(), [](std::uint64_t) { return true; }),
        std::invalid_argument);
}

TEST(poll_loop, a_blocked_callback_does_not_hold_back_another_poll_loop)
{
    std::latch   unblock{ 1 };
    call_counter blocked_started{ 1 };
    call_counter other{ k_wanted_ticks };
    poll_loop    blocked{ "blocked" };
    poll_loop    running{ "running" };
    // destroyed before the poll loops, so the blocked thread can be joined
    const latch_releaser release_at_exit{ unblock };

    blocked.start(k_fast_interval, [&](std::uint64_t) {
        blocked_started();
        unblock.wait();
        return true;
    });
    ASSERT_TRUE(blocked_started.wait());
    running.start(k_fast_interval, counting(other));

    EXPECT_TRUE(other.wait());
}
}  // namespace rocprofsys::collection
