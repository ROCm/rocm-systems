// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/clocks.hpp"
#include "core/collection/sample_collector.hpp"
#include "core/collection/sink_interface.hpp"
#include "core/collection/source_interface.hpp"
#include "core/collection/tests/fake_sink.hpp"
#include "core/collection/tests/mock_source.hpp"
#include "core/collection/tests/wait_helpers.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <latch>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace rocprofsys::collection
{
namespace
{
using ::testing::_;
using testing::fake_sink;
using ::testing::InSequence;
using testing::let_other_threads_run;
using testing::mock_source;
using ::testing::Ref;
using ::testing::Return;
using ::testing::StrictMock;
using ::testing::Throw;

constexpr int k_not_an_exception = 5;

class sample_collector_test_interface : public ::testing::Test
{
protected:
    /** Stops the sources while the test locals their mock actions use still live (an
     * ASSERT returns before the end of the test). */
    void TearDown() override { m_collector.stop(); }

    /** Adds a strict mock source; the collector owns it. */
    StrictMock<mock_source>& add_source(std::string_view name)
    {
        auto  owned  = std::make_unique<StrictMock<mock_source>>();
        auto& source = *owned;
        EXPECT_CALL(source, name()).WillRepeatedly(Return(name));
        m_collector.add_source(std::move(owned));
        return source;
    }

    /** connect() succeeds, then start() and, last, stop() are called once each. */
    static void expect_running(StrictMock<mock_source>& source)
    {
        const InSequence order;
        EXPECT_CALL(source, connect(_)).WillOnce(Return(true));
        EXPECT_CALL(source, start());
        EXPECT_CALL(source, stop());
    }

    fake_sink        m_sink;
    sample_collector m_collector{ m_sink };
};

void
throw_non_std_exception()
{
    std::rethrow_exception(std::make_exception_ptr(k_not_an_exception));
}
}  // namespace

TEST_F(sample_collector_test_interface, connect_gets_the_collector_sink)
{
    auto& source = add_source("source");
    EXPECT_CALL(source, connect(Ref(m_sink))).WillOnce(Return(false));

    m_collector.start();
}

TEST_F(sample_collector_test_interface, add_source_without_a_source_throws)
{
    EXPECT_THROW(m_collector.add_source(nullptr), std::invalid_argument);
}

TEST_F(sample_collector_test_interface, add_source_after_stop_throws)
{
    m_collector.stop();

    EXPECT_THROW(m_collector.add_source(std::make_unique<StrictMock<mock_source>>()),
                 std::logic_error);
}

TEST_F(sample_collector_test_interface, connected_source_is_started_then_stopped)
{
    auto& source = add_source("source");
    expect_running(source);

    m_collector.start();
    m_collector.stop();
}

TEST_F(sample_collector_test_interface,
       source_without_columns_is_neither_started_nor_stopped)
{
    auto& source = add_source("empty");
    EXPECT_CALL(source, connect(_)).WillOnce(Return(false));

    m_collector.start();
    m_collector.stop();
}

TEST_F(sample_collector_test_interface, throwing_connect_disables_only_that_source)
{
    auto& failing = add_source("failing");
    auto& healthy = add_source("healthy");
    EXPECT_CALL(failing, connect(_)).WillOnce(Throw(std::runtime_error("no devices")));
    EXPECT_CALL(failing, stop());
    expect_running(healthy);

    m_collector.start();
    m_collector.stop();
}

TEST_F(sample_collector_test_interface, non_std_exception_in_connect_disables_the_source)
{
    auto& failing = add_source("failing");
    EXPECT_CALL(failing, connect(_)).WillOnce([](sink_interface&) -> bool {
        throw_non_std_exception();
        return true;
    });
    EXPECT_CALL(failing, stop());

    m_collector.start();
    m_collector.stop();
}

TEST_F(sample_collector_test_interface, throwing_start_disables_only_that_source)
{
    auto& failing = add_source("failing");
    auto& healthy = add_source("healthy");
    EXPECT_CALL(failing, connect(_)).WillOnce(Return(true));
    EXPECT_CALL(failing, start()).WillOnce(Throw(std::runtime_error("no thread")));
    EXPECT_CALL(failing, stop());
    expect_running(healthy);

    m_collector.start();
    m_collector.stop();
}

TEST_F(sample_collector_test_interface, start_only_launches_sources_added_since_the_last)
{
    auto& first = add_source("first");
    expect_running(first);
    m_collector.start();
    auto& second = add_source("second");
    expect_running(second);

    m_collector.start();
    m_collector.stop();
}

TEST_F(sample_collector_test_interface, stop_twice_stops_once)
{
    auto& source = add_source("source");
    expect_running(source);
    m_collector.start();

    m_collector.stop();
    m_collector.stop();
}

TEST_F(sample_collector_test_interface, throwing_stop_still_stops_the_other_sources)
{
    auto& failing = add_source("failing");
    auto& healthy = add_source("healthy");
    EXPECT_CALL(failing, connect(_)).WillOnce(Return(true));
    EXPECT_CALL(failing, start());
    EXPECT_CALL(failing, stop()).WillOnce(Throw(std::runtime_error("shutdown failed")));
    expect_running(healthy);
    m_collector.start();

    EXPECT_NO_THROW(m_collector.stop());
    EXPECT_NO_THROW(m_collector.stop());
}

TEST_F(sample_collector_test_interface, stop_before_start_neither_connects_nor_stops)
{
    static_cast<void>(add_source("source"));

    m_collector.stop();
}

TEST(sample_collector, destructor_stops_running_sources)
{
    fake_sink sink;
    auto      owned  = std::make_unique<StrictMock<mock_source>>();
    auto&     source = *owned;
    EXPECT_CALL(source, name()).WillRepeatedly(Return("source"));
    EXPECT_CALL(source, connect(_)).WillOnce(Return(true));
    EXPECT_CALL(source, start());
    EXPECT_CALL(source, stop());
    {
        sample_collector collector{ sink };
        collector.add_source(std::move(owned));
        collector.start();
    }
}

TEST_F(sample_collector_test_interface, pause_and_resume_reach_every_source_once)
{
    auto& running = add_source("running");
    expect_running(running);
    m_collector.start();
    auto& waiting = add_source("waiting");
    EXPECT_CALL(running, pause());
    EXPECT_CALL(waiting, pause());
    EXPECT_CALL(running, resume());
    EXPECT_CALL(waiting, resume());

    m_collector.pause();
    m_collector.pause();
    m_collector.resume();
    m_collector.resume();
}

TEST_F(sample_collector_test_interface, source_added_while_paused_is_paused_before_start)
{
    m_collector.pause();
    auto                     owned  = std::make_unique<StrictMock<mock_source>>();
    StrictMock<mock_source>& source = *owned;
    EXPECT_CALL(source, name()).WillRepeatedly(Return("late"));
    {
        const InSequence order;
        EXPECT_CALL(source, pause());
        EXPECT_CALL(source, connect(_)).WillOnce(Return(true));
        EXPECT_CALL(source, start());
        EXPECT_CALL(source, stop());
    }

    m_collector.add_source(std::move(owned));
    m_collector.start();
}

TEST_F(sample_collector_test_interface, source_added_while_running_is_not_paused)
{
    auto& source = add_source("source");
    expect_running(source);

    m_collector.start();
}

TEST_F(sample_collector_test_interface, throwing_pause_still_pauses_the_other_sources)
{
    auto& failing = add_source("failing");
    auto& healthy = add_source("healthy");
    EXPECT_CALL(failing, pause()).WillOnce(Throw(std::runtime_error("busy")));
    EXPECT_CALL(healthy, pause());

    EXPECT_NO_THROW(m_collector.pause());
}

TEST_F(sample_collector_test_interface, gap_is_written_once_per_pause_at_resume)
{
    m_collector.pause();
    m_collector.pause();
    EXPECT_TRUE(m_sink.gaps().empty());
    m_collector.resume();
    m_collector.resume();

    const auto gaps = m_sink.gaps();
    EXPECT_EQ(gaps.size(), 1U);
}

TEST_F(sample_collector_test_interface, each_pause_writes_its_own_gap)
{
    m_collector.pause();
    m_collector.resume();
    m_collector.pause();
    m_collector.resume();

    const auto gaps = m_sink.gaps();
    ASSERT_EQ(gaps.size(), 2U);
    EXPECT_LE(gaps[0], gaps[1]);
}

TEST_F(sample_collector_test_interface, stop_while_paused_writes_the_gap_once)
{
    m_collector.pause();

    m_collector.stop();
    m_collector.stop();

    const auto gaps = m_sink.gaps();
    EXPECT_EQ(gaps.size(), 1U);
}

TEST_F(sample_collector_test_interface, resume_without_pause_writes_no_gap)
{
    m_collector.resume();
    m_collector.stop();

    EXPECT_TRUE(m_sink.gaps().empty());
}

TEST_F(sample_collector_test_interface, fork_reaches_every_source_also_one_not_started)
{
    auto& running = add_source("running");
    expect_running(running);
    m_collector.start();
    auto& waiting = add_source("waiting");
    {
        const InSequence order;
        EXPECT_CALL(waiting, before_fork());
        EXPECT_CALL(waiting, after_fork());
    }
    {
        const InSequence order;
        EXPECT_CALL(running, before_fork());
        EXPECT_CALL(running, after_fork());
    }

    m_collector.before_fork();
    m_collector.after_fork();
}

TEST_F(sample_collector_test_interface, throwing_before_fork_still_reaches_the_others)
{
    auto& failing = add_source("failing");
    auto& healthy = add_source("healthy");
    EXPECT_CALL(failing, before_fork()).WillOnce(Throw(std::runtime_error("busy")));
    EXPECT_CALL(healthy, before_fork());
    EXPECT_CALL(failing, after_fork());
    EXPECT_CALL(healthy, after_fork());

    EXPECT_NO_THROW(m_collector.before_fork());
    EXPECT_NO_THROW(m_collector.after_fork());
}

TEST_F(sample_collector_test_interface, fork_waits_for_a_running_connect)
{
    std::latch        in_connect{ 1 };
    std::latch        finish_connect{ 1 };
    std::atomic<bool> connected{ false };
    std::atomic<bool> connected_before_fork_returned{ false };
    auto&             source = add_source("source");
    EXPECT_CALL(source, connect(_)).WillOnce([&](sink_interface&) {
        in_connect.count_down();
        finish_connect.wait();
        connected = true;
        return false;
    });
    EXPECT_CALL(source, before_fork());
    EXPECT_CALL(source, after_fork());

    std::jthread starter{ [this] { m_collector.start(); } };
    in_connect.wait();
    std::jthread forker{ [&] {
        m_collector.before_fork();
        connected_before_fork_returned = connected.load();
        m_collector.after_fork();
    } };
    let_other_threads_run();
    finish_connect.count_down();
    forker.join();
    starter.join();

    EXPECT_TRUE(connected_before_fork_returned);
}

TEST_F(sample_collector_test_interface, fork_inside_connect_does_not_wait_for_itself)
{
    auto& source = add_source("source");
    EXPECT_CALL(source, connect(_)).WillOnce([this](sink_interface&) {
        m_collector.before_fork();
        m_collector.after_fork();
        return false;
    });
    EXPECT_CALL(source, before_fork());
    EXPECT_CALL(source, after_fork());

    m_collector.start();
}

TEST_F(sample_collector_test_interface, connect_waits_for_a_fork_in_progress)
{
    std::atomic<bool> connected{ false };
    auto&             source = add_source("source");
    EXPECT_CALL(source, connect(_)).WillOnce([&connected](sink_interface&) {
        connected = true;
        return false;
    });
    EXPECT_CALL(source, before_fork());
    EXPECT_CALL(source, after_fork());

    m_collector.before_fork();
    std::jthread starter{ [this] { m_collector.start(); } };
    let_other_threads_run();
    const bool connected_during_fork = connected.load();
    m_collector.after_fork();
    starter.join();

    EXPECT_FALSE(connected_during_fork);
    EXPECT_TRUE(connected.load());
}

TEST_F(sample_collector_test_interface, add_source_waits_for_a_fork_in_progress)
{
    std::atomic<bool> added{ false };

    m_collector.before_fork();
    // a source added during the fork would get after_fork() without before_fork()
    std::jthread adder{ [this, &added] {
        static_cast<void>(add_source("late"));
        added = true;
    } };
    let_other_threads_run();
    const bool added_during_fork = added.load();
    m_collector.after_fork();
    adder.join();

    EXPECT_FALSE(added_during_fork);
    EXPECT_TRUE(added.load());
}

namespace
{
constexpr auto k_slow_pause = std::chrono::milliseconds{ 20 };

/** A source whose pause() is slow and records when it returns. */
class slow_pause_source final : public source_interface
{
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "slow"; }
    bool                           connect(sink_interface&) override { return true; }
    void                           start() override {}
    void                           pause() override
    {
        std::this_thread::sleep_for(k_slow_pause);
        m_paused_until_ns = clocks::timeline::now_ns();
    }
    void resume() override {}
    void before_fork() override {}
    void after_fork() override {}
    void stop() override {}

    [[nodiscard]] std::uint64_t paused_until_ns() const { return m_paused_until_ns; }

private:
    std::uint64_t m_paused_until_ns = 0;
};
}  // namespace

TEST(sample_collector, the_gap_begins_after_every_source_has_been_paused)
{
    fake_sink        sink;
    sample_collector collector{ sink };

    auto        first_owned  = std::make_unique<slow_pause_source>();
    auto        second_owned = std::make_unique<slow_pause_source>();
    const auto& first        = *first_owned;
    const auto& second       = *second_owned;
    collector.add_source(std::move(first_owned));
    collector.add_source(std::move(second_owned));
    collector.start();

    collector.pause();
    collector.resume();
    collector.stop();

    const auto gaps = sink.gaps();
    ASSERT_EQ(gaps.size(), 1U);
    EXPECT_GE(gaps.front(), first.paused_until_ns());
    EXPECT_GE(gaps.front(), second.paused_until_ns());
}
}  // namespace rocprofsys::collection
