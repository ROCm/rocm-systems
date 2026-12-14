// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/threads/internal_thread_list.hpp"
#include "services/threads/tests/mock_posix.hpp"
#include "services/threads/tests/mock_thread_subscriber.hpp"
#include "services/threads/thread_monitor.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <future>

namespace
{
using rocprofsys::services::threads::internal_thread_list;
using rocprofsys::services::threads::pid_type;
using rocprofsys::services::threads::thread_monitor;
using rocprofsys::services::threads::thread_origin;
using rocprofsys::services::threads::tests::expect_comm;
using rocprofsys::services::threads::tests::expect_failed_listing;
using rocprofsys::services::threads::tests::expect_listing;
using rocprofsys::services::threads::tests::gmock_posix_api;
using rocprofsys::services::threads::tests::mock_posix;
using rocprofsys::services::threads::tests::mock_thread_subscriber;
using rocprofsys::services::threads::tests::posix_mock_session;
using testing::InSequence;
using testing::StrictMock;

constexpr pid_type k_tid_internal    = 201;
constexpr pid_type k_tid_application = 202;

constexpr std::uint64_t k_ticks_internal    = 10;
constexpr std::uint64_t k_ticks_application = 20;

// One scan that lists both threads and reads the name of each.
void
expect_first_scan(gmock_posix_api& api)
{
    expect_listing(api,
                   { { .tid = k_tid_internal, .start_ticks = k_ticks_internal },
                     { .tid = k_tid_application, .start_ticks = k_ticks_application } });
    expect_comm(api, k_tid_internal, "prof");
    expect_comm(api, k_tid_application, "app");
}

TEST(thread_monitor, started_threads_are_classified_by_the_list)
{
    posix_mock_session         posix;
    internal_thread_list       list;
    thread_monitor<mock_posix> monitor{ list };

    list.add(k_tid_internal);
    expect_first_scan(posix.api);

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
    posix_mock_session         posix;
    internal_thread_list       list;
    thread_monitor<mock_posix> monitor{ list };

    list.add(k_tid_internal);
    expect_first_scan(posix.api);
    ASSERT_EQ(monitor.run_once().size(), 2U);

    list.remove(k_tid_internal);
    expect_listing(posix.api,
                   { { .tid = k_tid_application, .start_ticks = k_ticks_application } });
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
    posix_mock_session         posix;
    internal_thread_list       list;
    thread_monitor<mock_posix> monitor{ list };

    expect_first_scan(posix.api);
    ASSERT_EQ(monitor.run_once().size(), 2U);

    // Listed by an internal thread after the start, so only the start-time origin
    // can still say application.
    list.add(k_tid_application);
    expect_listing(posix.api,
                   { { .tid = k_tid_internal, .start_ticks = k_ticks_internal } });
    const auto events = monitor.run_once();

    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events[0].tid, k_tid_application);
    EXPECT_EQ(events[0].origin, thread_origin::application);
    EXPECT_FALSE(events[0].started);
    EXPECT_EQ(events[0].name, "app");
}

TEST(thread_monitor, recycled_tid_reports_the_old_exit_then_the_new_start)
{
    posix_mock_session         posix;
    internal_thread_list       list;
    thread_monitor<mock_posix> monitor{ list };

    list.add(k_tid_internal);
    expect_first_scan(posix.api);
    ASSERT_EQ(monitor.run_once().size(), 2U);

    list.remove(k_tid_internal);
    expect_listing(posix.api,
                   { { .tid = k_tid_internal, .start_ticks = k_ticks_internal + 1 },
                     { .tid = k_tid_application, .start_ticks = k_ticks_application } });
    expect_comm(posix.api, k_tid_internal, "reused");
    const auto events = monitor.run_once();

    ASSERT_EQ(events.size(), 2U);
    EXPECT_FALSE(events[0].started);
    EXPECT_EQ(events[0].origin, thread_origin::internal);
    EXPECT_EQ(events[0].name, "prof");
    EXPECT_TRUE(events[1].started);
    EXPECT_EQ(events[1].origin, thread_origin::application);
    EXPECT_EQ(events[1].name, "reused");

    expect_listing(posix.api,
                   { { .tid = k_tid_application, .start_ticks = k_ticks_application } });
    const auto exits = monitor.run_once();

    ASSERT_EQ(exits.size(), 1U);
    EXPECT_EQ(exits[0].origin, thread_origin::application);
    EXPECT_EQ(exits[0].name, "reused");
}

TEST(thread_monitor, failed_listing_yields_no_events_and_prunes_nothing)
{
    posix_mock_session         posix;
    internal_thread_list       list;
    thread_monitor<mock_posix> monitor{ list };

    list.add(k_tid_internal);
    expect_failed_listing(posix.api);

    EXPECT_TRUE(monitor.run_once().empty());
    EXPECT_TRUE(list.contains(k_tid_internal));
}

// The once-only LOG_WARNING is not asserted: the logger has no test seam.
TEST(thread_monitor, repeated_failed_listing_keeps_yielding_nothing)
{
    posix_mock_session         posix;
    internal_thread_list       list;
    thread_monitor<mock_posix> monitor{ list };

    list.add(k_tid_internal);
    expect_failed_listing(posix.api);
    expect_failed_listing(posix.api);

    EXPECT_TRUE(monitor.run_once().empty());
    EXPECT_TRUE(monitor.run_once().empty());
    EXPECT_TRUE(list.contains(k_tid_internal));

    expect_first_scan(posix.api);
    EXPECT_EQ(monitor.run_once().size(), 2U);
}

TEST(thread_monitor, run_once_holds_the_rescan_gate_during_the_scan)
{
    posix_mock_session         posix;
    internal_thread_list       list;
    thread_monitor<mock_posix> monitor{ list };

    bool gate_owned_by_other = true;
    expect_listing(posix.api,
                   { { .tid = k_tid_internal, .start_ticks = k_ticks_internal },
                     { .tid = k_tid_application, .start_ticks = k_ticks_application } },
                   [&] {
                       gate_owned_by_other =
                           std::async(std::launch::async, [&] {
                               return list.try_begin_rescan().owns_lock();
                           }).get();
                   });
    expect_comm(posix.api, k_tid_internal, "prof");
    expect_comm(posix.api, k_tid_application, "app");

    ASSERT_EQ(monitor.run_once().size(), 2U);

    EXPECT_FALSE(gate_owned_by_other);
    EXPECT_TRUE(list.try_begin_rescan().owns_lock());
}

TEST(thread_monitor, subscriber_is_told_of_application_threads_only)
{
    posix_mock_session                 posix;
    internal_thread_list               list;
    thread_monitor<mock_posix>         monitor{ list };
    StrictMock<mock_thread_subscriber> subscriber;

    monitor.subscribe(subscriber);
    list.add(k_tid_internal);
    expect_first_scan(posix.api);
    EXPECT_CALL(subscriber, register_thread(k_tid_application));

    ASSERT_EQ(monitor.run_once().size(), 2U);
}

TEST(thread_monitor, subscriber_is_told_when_an_application_thread_exits)
{
    posix_mock_session                 posix;
    internal_thread_list               list;
    thread_monitor<mock_posix>         monitor{ list };
    StrictMock<mock_thread_subscriber> subscriber;

    monitor.subscribe(subscriber);
    list.add(k_tid_internal);
    expect_first_scan(posix.api);
    EXPECT_CALL(subscriber, register_thread(k_tid_application));
    ASSERT_EQ(monitor.run_once().size(), 2U);

    // The internal thread exits as well; only the application exit is published.
    list.remove(k_tid_internal);
    expect_listing(posix.api, {});
    EXPECT_CALL(subscriber, unregister_thread(k_tid_application));
    ASSERT_EQ(monitor.run_once().size(), 2U);
}

TEST(thread_monitor, every_subscriber_is_told_in_the_order_it_subscribed)
{
    posix_mock_session                 posix;
    internal_thread_list               list;
    thread_monitor<mock_posix>         monitor{ list };
    StrictMock<mock_thread_subscriber> first;
    StrictMock<mock_thread_subscriber> second;

    monitor.subscribe(first);
    monitor.subscribe(second);
    list.add(k_tid_internal);
    expect_first_scan(posix.api);
    const InSequence order;
    EXPECT_CALL(first, register_thread(k_tid_application));
    EXPECT_CALL(second, register_thread(k_tid_application));

    ASSERT_EQ(monitor.run_once().size(), 2U);
}

TEST(thread_monitor, recycled_tid_is_unregistered_then_registered_again)
{
    posix_mock_session                 posix;
    internal_thread_list               list;
    thread_monitor<mock_posix>         monitor{ list };
    StrictMock<mock_thread_subscriber> subscriber;

    monitor.subscribe(subscriber);
    list.add(k_tid_internal);
    expect_first_scan(posix.api);
    EXPECT_CALL(subscriber, register_thread(k_tid_application));
    ASSERT_EQ(monitor.run_once().size(), 2U);

    // The application TID is reused by a new thread with a different start time.
    expect_listing(
        posix.api,
        { { .tid = k_tid_internal, .start_ticks = k_ticks_internal },
          { .tid = k_tid_application, .start_ticks = k_ticks_application + 1 } });
    expect_comm(posix.api, k_tid_application, "reused");
    const InSequence order;
    EXPECT_CALL(subscriber, unregister_thread(k_tid_application));
    EXPECT_CALL(subscriber, register_thread(k_tid_application));

    ASSERT_EQ(monitor.run_once().size(), 2U);
}
}  // namespace
