// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/threads/internal_thread_list.hpp"
#include "services/threads/tests/mock_task_backend.hpp"
#include "services/threads/thread_monitor.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <future>
#include <string>
#include <vector>

namespace
{
using rocprofsys::services::threads::internal_thread_list;
using rocprofsys::services::threads::pid_type;
using rocprofsys::services::threads::thread_monitor;
using rocprofsys::services::threads::thread_origin;
using rocprofsys::services::threads::tests::mock_task_backend;

constexpr pid_type k_tid_internal    = 201;
constexpr pid_type k_tid_application = 202;

constexpr std::uint64_t k_ticks_internal    = 10;
constexpr std::uint64_t k_ticks_application = 20;

struct backend_reset_guard
{
    backend_reset_guard() { mock_task_backend::reset(); }
    ~backend_reset_guard() { mock_task_backend::reset(); }

    backend_reset_guard(const backend_reset_guard&)            = delete;
    backend_reset_guard& operator=(const backend_reset_guard&) = delete;
    backend_reset_guard(backend_reset_guard&&)                 = delete;
    backend_reset_guard& operator=(backend_reset_guard&&)      = delete;
};

void
list_both()
{
    mock_task_backend::listing =
        std::vector<pid_type>{ k_tid_internal, k_tid_application };
    mock_task_backend::start_ticks = { { k_tid_internal, k_ticks_internal },
                                       { k_tid_application, k_ticks_application } };
    mock_task_backend::names       = { { k_tid_internal, "prof" },
                                       { k_tid_application, "app" } };
}

TEST(thread_monitor, started_threads_are_classified_by_the_list)
{
    const backend_reset_guard         guard;
    internal_thread_list              list;
    thread_monitor<mock_task_backend> monitor{ list };

    list.add(k_tid_internal);
    list_both();

    const auto events = monitor.run_once();

    ASSERT_EQ(events.size(), 2U);
    EXPECT_EQ(events[0].tid, k_tid_internal);
    EXPECT_EQ(events[0].origin, thread_origin::internal);
    EXPECT_TRUE(events[0].started);
    EXPECT_EQ(events[0].name, "prof");
    EXPECT_EQ(events[1].tid, k_tid_application);
    EXPECT_EQ(events[1].origin, thread_origin::application);
    EXPECT_TRUE(events[1].started);
    EXPECT_EQ(events[1].name, "app");
}

// Internal threads remove themselves from the list before the monitor sees them exit.
TEST(thread_monitor, exited_internal_thread_keeps_its_origin_and_name)
{
    const backend_reset_guard         guard;
    internal_thread_list              list;
    thread_monitor<mock_task_backend> monitor{ list };

    list.add(k_tid_internal);
    list_both();
    ASSERT_EQ(monitor.run_once().size(), 2U);

    list.remove(k_tid_internal);
    mock_task_backend::listing = std::vector<pid_type>{ k_tid_application };
    mock_task_backend::names.erase(k_tid_internal);
    const auto events = monitor.run_once();

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events[0].tid, k_tid_internal);
    EXPECT_EQ(events[0].origin, thread_origin::internal);
    EXPECT_FALSE(events[0].started);
    EXPECT_EQ(events[0].name, "prof");
    EXPECT_FALSE(list.contains(k_tid_internal));
}

TEST(thread_monitor, exited_application_thread_keeps_its_origin_and_name)
{
    const backend_reset_guard         guard;
    internal_thread_list              list;
    thread_monitor<mock_task_backend> monitor{ list };

    list_both();
    ASSERT_EQ(monitor.run_once().size(), 2U);

    // Listed by an internal thread after the start, so only the start-time origin
    // can still say application.
    list.add(k_tid_application);
    mock_task_backend::listing = std::vector<pid_type>{ k_tid_internal };
    mock_task_backend::names.erase(k_tid_application);
    const auto events = monitor.run_once();

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events[0].tid, k_tid_application);
    EXPECT_EQ(events[0].origin, thread_origin::application);
    EXPECT_FALSE(events[0].started);
    EXPECT_EQ(events[0].name, "app");
}

TEST(thread_monitor, recycled_tid_reports_the_old_exit_then_the_new_start)
{
    const backend_reset_guard         guard;
    internal_thread_list              list;
    thread_monitor<mock_task_backend> monitor{ list };

    list.add(k_tid_internal);
    list_both();
    ASSERT_EQ(monitor.run_once().size(), 2U);

    list.remove(k_tid_internal);
    mock_task_backend::start_ticks[k_tid_internal] = k_ticks_internal + 1;
    mock_task_backend::names[k_tid_internal]       = "reused";
    const auto events                              = monitor.run_once();

    ASSERT_EQ(events.size(), 2U);
    EXPECT_FALSE(events[0].started);
    EXPECT_EQ(events[0].origin, thread_origin::internal);
    EXPECT_EQ(events[0].name, "prof");
    EXPECT_TRUE(events[1].started);
    EXPECT_EQ(events[1].origin, thread_origin::application);
    EXPECT_EQ(events[1].name, "reused");

    mock_task_backend::listing = std::vector<pid_type>{ k_tid_application };
    const auto exits           = monitor.run_once();

    ASSERT_EQ(exits.size(), 1U);
    EXPECT_EQ(exits[0].origin, thread_origin::application);
    EXPECT_EQ(exits[0].name, "reused");
}

TEST(thread_monitor, failed_listing_yields_no_events_and_prunes_nothing)
{
    const backend_reset_guard         guard;
    internal_thread_list              list;
    thread_monitor<mock_task_backend> monitor{ list };

    list.add(k_tid_internal);
    mock_task_backend::listing.reset();

    EXPECT_TRUE(monitor.run_once().empty());
    EXPECT_TRUE(list.contains(k_tid_internal));
}

// The once-only LOG_WARNING is not asserted: the logger has no test seam.
TEST(thread_monitor, repeated_failed_listing_keeps_yielding_nothing)
{
    const backend_reset_guard         guard;
    internal_thread_list              list;
    thread_monitor<mock_task_backend> monitor{ list };

    list.add(k_tid_internal);
    mock_task_backend::listing.reset();

    EXPECT_TRUE(monitor.run_once().empty());
    EXPECT_TRUE(monitor.run_once().empty());
    EXPECT_TRUE(list.contains(k_tid_internal));

    list_both();
    EXPECT_EQ(monitor.run_once().size(), 2U);
}

TEST(thread_monitor, run_once_holds_the_rescan_gate_during_the_scan)
{
    const backend_reset_guard         guard;
    internal_thread_list              list;
    thread_monitor<mock_task_backend> monitor{ list };

    list_both();
    bool gate_owned_by_other   = true;
    mock_task_backend::on_list = [&] {
        gate_owned_by_other = std::async(std::launch::async, [&] {
                                  return list.try_begin_rescan().owns_lock();
                              }).get();
    };

    ASSERT_EQ(monitor.run_once().size(), 2U);

    EXPECT_FALSE(gate_owned_by_other);
    EXPECT_TRUE(list.try_begin_rescan().owns_lock());
}
}  // namespace
