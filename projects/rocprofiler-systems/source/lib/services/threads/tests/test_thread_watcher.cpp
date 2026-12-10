// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/threads/internal_thread_list.hpp"
#include "services/threads/tests/mock_task_backend.hpp"
#include "services/threads/tests/mock_thread_observer.hpp"
#include "services/threads/thread_watcher.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace
{
using rocprofsys::services::threads::pid_type;
using rocprofsys::services::threads::thread_watcher;
using rocprofsys::services::threads::tests::mock_task_backend;
using rocprofsys::services::threads::tests::mock_thread_observer;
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
set_listing(std::vector<pid_type> tids)
{
    mock_task_backend::listing = std::move(tids);
}

TEST(thread_watcher, first_scan_reports_all_started_then_scan_complete)
{
    const backend_reset_guard         guard;
    thread_watcher<mock_task_backend> watcher;
    StrictMock<mock_thread_observer>  observer;

    set_listing({ k_tid_b, k_tid_a });
    mock_task_backend::start_ticks = { { k_tid_a, k_ticks_a }, { k_tid_b, k_ticks_b } };

    InSequence order;
    EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
    EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_b, ticks_t{ k_ticks_b })));
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a, k_tid_b)));

    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, new_thread_started_and_missing_thread_exited)
{
    const backend_reset_guard         guard;
    thread_watcher<mock_task_backend> watcher;
    StrictMock<mock_thread_observer>  observer;

    set_listing({ k_tid_a, k_tid_b });
    mock_task_backend::start_ticks = { { k_tid_a, k_ticks_a }, { k_tid_b, k_ticks_b } };
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(testing::_)).Times(2);
        EXPECT_CALL(observer, on_scan_complete(testing::_));
    }
    ASSERT_TRUE(watcher.scan(observer));

    set_listing({ k_tid_b, k_tid_c });
    mock_task_backend::start_ticks = { { k_tid_b, k_ticks_b }, { k_tid_c, k_ticks_c } };
    InSequence order;
    EXPECT_CALL(observer, on_thread_exited(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
    EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_c, ticks_t{ k_ticks_c })));
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_b, k_tid_c)));

    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, recycled_tid_reports_exited_then_started)
{
    const backend_reset_guard         guard;
    thread_watcher<mock_task_backend> watcher;
    StrictMock<mock_thread_observer>  observer;

    set_listing({ k_tid_a });
    mock_task_backend::start_ticks = { { k_tid_a, k_ticks_a } };
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(testing::_));
        EXPECT_CALL(observer, on_scan_complete(testing::_));
    }
    ASSERT_TRUE(watcher.scan(observer));

    mock_task_backend::start_ticks = { { k_tid_a, k_ticks_other } };
    InSequence order;
    EXPECT_CALL(observer, on_thread_exited(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
    EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_other })));
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a)));

    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, unreadable_start_ticks_are_never_recycled)
{
    const backend_reset_guard         guard;
    thread_watcher<mock_task_backend> watcher;
    StrictMock<mock_thread_observer>  observer;

    set_listing({ k_tid_a, k_tid_b });
    mock_task_backend::start_ticks = { { k_tid_a, std::nullopt },
                                       { k_tid_b, k_ticks_b } };
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(testing::_)).Times(2);
        EXPECT_CALL(observer, on_scan_complete(testing::_));
    }
    ASSERT_TRUE(watcher.scan(observer));

    // a: unreadable before, readable now. b: readable before, unreadable now.
    mock_task_backend::start_ticks = { { k_tid_a, k_ticks_a },
                                       { k_tid_b, std::nullopt } };
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a, k_tid_b)));

    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, failed_listing_returns_false_and_keeps_state)
{
    const backend_reset_guard         guard;
    thread_watcher<mock_task_backend> watcher;
    StrictMock<mock_thread_observer>  observer;

    set_listing({ k_tid_a });
    mock_task_backend::start_ticks = { { k_tid_a, k_ticks_a } };
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(testing::_));
        EXPECT_CALL(observer, on_scan_complete(testing::_));
    }
    ASSERT_TRUE(watcher.scan(observer));

    mock_task_backend::listing.reset();
    EXPECT_FALSE(watcher.scan(observer));

    set_listing({ k_tid_a });
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a)));
    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, reset_makes_next_scan_the_first)
{
    const backend_reset_guard         guard;
    thread_watcher<mock_task_backend> watcher;
    StrictMock<mock_thread_observer>  observer;

    set_listing({ k_tid_a });
    mock_task_backend::start_ticks = { { k_tid_a, k_ticks_a } };
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(testing::_));
        EXPECT_CALL(observer, on_scan_complete(testing::_));
    }
    ASSERT_TRUE(watcher.scan(observer));

    watcher.reset();
    InSequence order;
    EXPECT_CALL(observer, on_thread_started(entry_is(k_tid_a, ticks_t{ k_ticks_a })));
    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a)));

    EXPECT_TRUE(watcher.scan(observer));
}

TEST(thread_watcher, scan_complete_called_once_when_nothing_changed)
{
    const backend_reset_guard         guard;
    thread_watcher<mock_task_backend> watcher;
    StrictMock<mock_thread_observer>  observer;

    set_listing({ k_tid_a, k_tid_b });
    mock_task_backend::start_ticks = { { k_tid_a, k_ticks_a }, { k_tid_b, k_ticks_b } };
    {
        InSequence first;
        EXPECT_CALL(observer, on_thread_started(testing::_)).Times(2);
        EXPECT_CALL(observer, on_scan_complete(testing::_));
    }
    ASSERT_TRUE(watcher.scan(observer));

    EXPECT_CALL(observer, on_scan_complete(ElementsAre(k_tid_a, k_tid_b))).Times(1);

    EXPECT_TRUE(watcher.scan(observer));
}
}  // namespace
