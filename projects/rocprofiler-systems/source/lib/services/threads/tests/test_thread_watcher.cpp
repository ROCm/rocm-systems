// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/threads/internal_thread_list.hpp"
#include "services/threads/tests/mock_posix.hpp"
#include "services/threads/tests/mock_thread_observer.hpp"
#include "services/threads/thread_watcher.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <optional>

namespace
{
using rocprofsys::services::threads::pid_type;
using rocprofsys::services::threads::thread_watcher;
using rocprofsys::services::threads::tests::expect_failed_listing;
using rocprofsys::services::threads::tests::expect_listing;
using rocprofsys::services::threads::tests::mock_posix;
using rocprofsys::services::threads::tests::mock_thread_observer;
using rocprofsys::services::threads::tests::posix_mock_session;
using testing::ElementsAre;
using testing::InSequence;
using testing::StrictMock;

constexpr pid_type k_tid_a = 101;
constexpr pid_type k_tid_b = 102;
constexpr pid_type k_tid_c = 103;

constexpr std::uint64_t k_ticks_a     = 1000;
constexpr std::uint64_t k_ticks_b     = 2000;
constexpr std::uint64_t k_ticks_c     = 3000;
constexpr std::uint64_t k_ticks_other = 9000;

using ticks_t = std::optional<std::uint64_t>;

// Matches a thread_entry by tid and start ticks.
MATCHER_P2(entry_is, tid, ticks, "")
{
    return arg.tid == tid && arg.start_ticks == ticks;
}

TEST(thread_watcher, first_scan_reports_all_started_then_scan_complete)
{
    posix_mock_session               posix;
    thread_watcher<mock_posix>       watcher;
    StrictMock<mock_thread_observer> observer;

    expect_listing(posix.api, { { .tid = k_tid_b, .start_ticks = k_ticks_b },
                                { .tid = k_tid_a, .start_ticks = k_ticks_a } });

    InSequence order;
    EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
    EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_b, ticks_t{ k_ticks_b })));
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a, k_tid_b)));

    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, new_thread_started_and_missing_thread_exited)
{
    posix_mock_session               posix;
    thread_watcher<mock_posix>       watcher;
    StrictMock<mock_thread_observer> observer;

    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = k_ticks_a },
                                { .tid = k_tid_b, .start_ticks = k_ticks_b } });
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
        EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_b, ticks_t{ k_ticks_b })));
        EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a, k_tid_b)));
    }
    ASSERT_TRUE(watcher.scan(observer));

    expect_listing(posix.api, { { .tid = k_tid_b, .start_ticks = k_ticks_b },
                                { .tid = k_tid_c, .start_ticks = k_ticks_c } });
    InSequence order;
    EXPECT_CALL(observer, on_thread_exited(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
    EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_c, ticks_t{ k_ticks_c })));
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_b, k_tid_c)));

    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, recycled_tid_reports_exited_then_started)
{
    posix_mock_session               posix;
    thread_watcher<mock_posix>       watcher;
    StrictMock<mock_thread_observer> observer;

    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = k_ticks_a } });
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
        EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a)));
    }
    ASSERT_TRUE(watcher.scan(observer));

    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = k_ticks_other } });
    InSequence order;
    EXPECT_CALL(observer, on_thread_exited(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
    EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_other })));
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a)));

    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, unreadable_start_ticks_are_never_recycled)
{
    posix_mock_session               posix;
    thread_watcher<mock_posix>       watcher;
    StrictMock<mock_thread_observer> observer;

    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = std::nullopt },
                                { .tid = k_tid_b, .start_ticks = k_ticks_b } });
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{})));
        EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_b, ticks_t{ k_ticks_b })));
        EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a, k_tid_b)));
    }
    ASSERT_TRUE(watcher.scan(observer));

    // a: unreadable before, readable now. b: readable before, unreadable now.
    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = k_ticks_a },
                                { .tid = k_tid_b, .start_ticks = std::nullopt } });
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a, k_tid_b)));

    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, failed_listing_returns_false_and_keeps_state)
{
    posix_mock_session               posix;
    thread_watcher<mock_posix>       watcher;
    StrictMock<mock_thread_observer> observer;

    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = k_ticks_a } });
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
        EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a)));
    }
    ASSERT_TRUE(watcher.scan(observer));

    expect_failed_listing(posix.api);
    EXPECT_FALSE(watcher.scan(observer));

    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = k_ticks_a } });
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a)));
    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, reset_makes_next_scan_the_first)
{
    posix_mock_session               posix;
    thread_watcher<mock_posix>       watcher;
    StrictMock<mock_thread_observer> observer;

    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = k_ticks_a } });
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
        EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a)));
    }
    ASSERT_TRUE(watcher.scan(observer));

    watcher.reset();
    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = k_ticks_a } });
    InSequence order;
    EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a)));

    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, scan_complete_called_once_when_nothing_changed)
{
    posix_mock_session               posix;
    thread_watcher<mock_posix>       watcher;
    StrictMock<mock_thread_observer> observer;

    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = k_ticks_a },
                                { .tid = k_tid_b, .start_ticks = k_ticks_b } });
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
        EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_b, ticks_t{ k_ticks_b })));
        EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a, k_tid_b)));
    }
    ASSERT_TRUE(watcher.scan(observer));

    expect_listing(posix.api, { { .tid = k_tid_a, .start_ticks = k_ticks_a },
                                { .tid = k_tid_b, .start_ticks = k_ticks_b } });
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a, k_tid_b))).Times(1);

    EXPECT_TRUE(watcher.scan(observer));
}
}  // namespace
