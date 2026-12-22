// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/clocks.hpp"
#include "core/collection/poll_driver.hpp"
#include "core/collection/source_options.hpp"
#include "core/collection/tests/wait_helpers.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace rocprofsys::collection
{
namespace
{
using ::testing::_;
using ::testing::AtLeast;
using ::testing::MockFunction;
using ::testing::StrictMock;
using ::testing::Throw;

constexpr std::string_view k_name          = "mock";
constexpr std::uint64_t    k_tick_ns       = 1000;
constexpr auto             k_interval      = std::chrono::milliseconds{ 1 };
constexpr auto             k_long_interval = std::chrono::hours{ 1 };

class poll_driver_test_interface : public ::testing::Test
{
protected:
    /** Builds the driver; m_options must be set before. */
    [[nodiscard]] poll_driver& driver()
    {
        if(!m_driver)
        {
            m_driver = std::make_unique<poll_driver>(
                std::string{ k_name }, m_options,
                [this](std::uint64_t timeline_ns) { m_poll.Call(timeline_ns); });
        }
        return *m_driver;
    }

    source_options                                m_options{ .interval = k_interval,
                                                             .duration = std::chrono::nanoseconds::max(),
                                                             .on_thread_start = {} };
    StrictMock<MockFunction<void(std::uint64_t)>> m_poll;
    std::unique_ptr<poll_driver>                  m_driver;
};
}  // namespace

TEST_F(poll_driver_test_interface, tick_polls_with_the_time_read_after_the_checks)
{
    std::uint64_t polled_at = 0;
    EXPECT_CALL(m_poll, Call(_)).WillOnce([&polled_at](std::uint64_t timeline_ns) {
        polled_at = timeline_ns;
    });
    const auto before = clocks::timeline::now_ns();

    const bool keep_going = driver().tick(k_tick_ns);

    EXPECT_TRUE(keep_going);
    EXPECT_GE(polled_at, before);
    EXPECT_LE(polled_at, clocks::timeline::now_ns());
}

TEST_F(poll_driver_test_interface, tick_while_paused_skips_the_poll)
{
    driver().pause();

    const bool keep_going = driver().tick(k_tick_ns);

    EXPECT_TRUE(keep_going);
}

TEST_F(poll_driver_test_interface, tick_after_resume_polls)
{
    driver().pause();
    driver().resume();
    EXPECT_CALL(m_poll, Call(_));

    const bool keep_going = driver().tick(k_tick_ns);

    EXPECT_TRUE(keep_going);
}

TEST_F(poll_driver_test_interface, tick_during_a_fork_skips_the_poll)
{
    driver().before_fork();
    const bool keep_going = driver().tick(k_tick_ns);
    driver().after_fork();

    EXPECT_TRUE(keep_going);
}

TEST_F(poll_driver_test_interface, tick_after_the_fork_polls)
{
    driver().before_fork();
    driver().after_fork();
    EXPECT_CALL(m_poll, Call(_));

    const bool keep_going = driver().tick(k_tick_ns);

    EXPECT_TRUE(keep_going);
}

TEST_F(poll_driver_test_interface, tick_between_nested_forks_skips_the_poll)
{
    driver().before_fork();
    driver().before_fork();
    driver().after_fork();
    const bool keep_going = driver().tick(k_tick_ns);
    driver().after_fork();

    EXPECT_TRUE(keep_going);
}

TEST_F(poll_driver_test_interface, before_fork_inside_a_poll_does_not_wait_for_itself)
{
    EXPECT_CALL(m_poll, Call(_)).WillOnce([this](std::uint64_t) {
        driver().before_fork();
        driver().after_fork();
    });

    const bool keep_going = driver().tick(k_tick_ns);

    EXPECT_TRUE(keep_going);
}

TEST_F(poll_driver_test_interface, tick_after_the_duration_ends_without_polling)
{
    m_options.interval = k_long_interval;
    m_options.duration = std::chrono::nanoseconds::zero();
    driver().start();

    const bool keep_going = driver().tick(clocks::timeline::now_ns());

    EXPECT_FALSE(keep_going);
    EXPECT_TRUE(driver().stop());
}

TEST_F(poll_driver_test_interface, tick_within_the_duration_polls)
{
    m_options.interval = k_long_interval;
    m_options.duration = k_long_interval;
    // once by this test, at most once more by the thread's immediate first tick
    EXPECT_CALL(m_poll, Call(_)).Times(AtLeast(1));
    driver().start();

    const bool keep_going = driver().tick(clocks::timeline::now_ns());

    EXPECT_TRUE(keep_going);
    EXPECT_TRUE(driver().stop());
}

TEST_F(poll_driver_test_interface, start_with_a_negative_duration_throws)
{
    m_options.duration = std::chrono::nanoseconds{ -1 };

    EXPECT_THROW(driver().start(), std::invalid_argument);
}

TEST_F(poll_driver_test_interface, start_with_non_positive_interval_throws)
{
    m_options.interval = std::chrono::nanoseconds::zero();

    EXPECT_THROW(driver().start(), std::invalid_argument);
}

TEST_F(poll_driver_test_interface, tick_does_not_run_on_thread_start)
{
    int start_calls           = 0;
    m_options.on_thread_start = [&start_calls](std::string_view) { ++start_calls; };
    EXPECT_CALL(m_poll, Call(_));

    const bool keep_going = driver().tick(k_tick_ns);

    EXPECT_TRUE(keep_going);
    EXPECT_EQ(start_calls, 0);
}

TEST_F(poll_driver_test_interface, on_thread_start_gets_the_name_once_while_paused)
{
    std::promise<std::string> started;
    auto                      started_future = started.get_future();
    m_options.on_thread_start                = [&started](std::string_view source) {
        started.set_value(std::string{ source });
    };
    driver().pause();

    driver().start();

    ASSERT_EQ(started_future.wait_for(testing::k_timeout), std::future_status::ready);
    EXPECT_EQ(started_future.get(), k_name);
    EXPECT_TRUE(driver().stop());
}

TEST_F(poll_driver_test_interface, on_thread_start_waits_for_a_fork_in_progress)
{
    std::atomic<bool>  unblocked{ false };
    std::promise<bool> started;
    auto               started_future = started.get_future();
    m_options.on_thread_start         = [&](std::string_view) {
        started.set_value(unblocked.load());
    };
    driver().pause();

    driver().before_fork();
    driver().start();
    testing::let_other_threads_run();
    unblocked = true;
    driver().after_fork();

    ASSERT_EQ(started_future.wait_for(testing::k_timeout), std::future_status::ready);
    EXPECT_TRUE(started_future.get());
    EXPECT_TRUE(driver().stop());
}

TEST_F(poll_driver_test_interface, throwing_on_thread_start_ends_polling)
{
    m_options.on_thread_start = [](std::string_view) {
        throw std::runtime_error("no name");
    };

    driver().start();

    EXPECT_TRUE(driver().stop());
}

TEST_F(poll_driver_test_interface, poll_exception_propagates_out_of_tick)
{
    EXPECT_CALL(m_poll, Call(_)).WillOnce(Throw(std::runtime_error("read failed")));

    EXPECT_THROW(static_cast<void>(driver().tick(k_tick_ns)), std::runtime_error);
}

TEST_F(poll_driver_test_interface, poll_exception_releases_the_fork_pass)
{
    EXPECT_CALL(m_poll, Call(_)).WillOnce(Throw(std::runtime_error("read failed")));
    EXPECT_THROW(static_cast<void>(driver().tick(k_tick_ns)), std::runtime_error);

    // before_fork() returns only when no pass is held
    driver().before_fork();
    driver().after_fork();
}

TEST_F(poll_driver_test_interface, stop_without_start_reports_another_thread)
{
    EXPECT_TRUE(driver().stop());
}

TEST_F(poll_driver_test_interface, stop_from_another_thread_after_a_poll_reports_it)
{
    EXPECT_CALL(m_poll, Call(_));
    std::jthread{ [this] { EXPECT_TRUE(driver().tick(k_tick_ns)); } }.join();

    EXPECT_TRUE(driver().stop());
}

TEST_F(poll_driver_test_interface, stop_from_its_own_poll_reports_the_poll_thread)
{
    std::promise<bool> stopped;
    auto               stopped_future = stopped.get_future();
    EXPECT_CALL(m_poll, Call(_)).WillOnce([this, &stopped](std::uint64_t) {
        stopped.set_value(driver().stop());
    });

    driver().start();

    ASSERT_EQ(stopped_future.wait_for(testing::k_timeout), std::future_status::ready);
    EXPECT_FALSE(stopped_future.get());
    // the detached thread is done with the fixture once its fork pass is released
    driver().before_fork();
    driver().after_fork();
    // the detached thread may still be leaving the poll_loop: leak the driver
    static_cast<void>(m_driver.release());
}
}  // namespace rocprofsys::collection
