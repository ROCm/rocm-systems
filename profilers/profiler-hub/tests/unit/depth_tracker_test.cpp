// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "depth_tracker.hpp"

#include <gtest/gtest.h>

namespace
{

using profiler_hub::depth_tracker;

TEST(depth_tracker_test, a_new_tracker_has_depth_zero)
{
    const depth_tracker tracker;

    EXPECT_EQ(tracker.depth(), 0U);
}

TEST(depth_tracker_test, events_one_after_another_have_depth_one)
{
    depth_tracker tracker;

    EXPECT_EQ(tracker.add(0, 10), 1U);
    EXPECT_EQ(tracker.add(20, 30), 1U);
    EXPECT_EQ(tracker.add(40, 50), 1U);

    EXPECT_EQ(tracker.depth(), 1U);
}

TEST(depth_tracker_test, an_event_starting_when_another_ends_does_not_overlap_it)
{
    depth_tracker tracker;

    tracker.add(0, 10);
    EXPECT_EQ(tracker.add(10, 20), 1U);

    EXPECT_EQ(tracker.depth(), 1U);
}

TEST(depth_tracker_test, nested_events_add_up)
{
    depth_tracker tracker;

    EXPECT_EQ(tracker.add(0, 10), 1U);
    EXPECT_EQ(tracker.add(2, 5), 2U);
    EXPECT_EQ(tracker.add(3, 4), 3U);
    EXPECT_EQ(tracker.add(6, 8), 2U);

    EXPECT_EQ(tracker.depth(), 3U);
}

TEST(depth_tracker_test, a_free_lower_level_is_reused)
{
    depth_tracker tracker;

    tracker.add(0, 5);
    EXPECT_EQ(tracker.add(3, 8), 2U);
    // The first event has ended, so this one does not overlap level 1.
    EXPECT_EQ(tracker.add(6, 9), 1U);

    EXPECT_EQ(tracker.depth(), 2U);
}

TEST(depth_tracker_test, depth_drops_when_the_lower_level_is_free)
{
    depth_tracker tracker;

    EXPECT_EQ(tracker.add(0, 100), 1U);
    EXPECT_EQ(tracker.add(10, 200), 2U);
    EXPECT_EQ(tracker.add(110, 150), 1U);

    EXPECT_EQ(tracker.depth(), 2U);
}

TEST(depth_tracker_test, events_starting_together_all_overlap)
{
    depth_tracker tracker;

    tracker.add(5, 10);
    tracker.add(5, 10);
    EXPECT_EQ(tracker.add(5, 7), 3U);

    EXPECT_EQ(tracker.depth(), 3U);
}

TEST(depth_tracker_test, an_event_without_duration_still_has_depth_one)
{
    depth_tracker tracker;

    EXPECT_EQ(tracker.add(5, 5), 1U);
    EXPECT_EQ(tracker.add(5, 5), 1U);

    EXPECT_EQ(tracker.depth(), 1U);
}

TEST(depth_tracker_test, the_depth_stays_at_its_maximum_after_events_end)
{
    depth_tracker tracker;

    tracker.add(0, 10);
    tracker.add(1, 9);
    tracker.add(100, 110);

    EXPECT_EQ(tracker.depth(), 2U);
}

TEST(depth_tracker_test, reset_starts_a_new_track)
{
    depth_tracker tracker;
    tracker.add(0, 10);
    tracker.add(1, 9);

    tracker.reset();

    EXPECT_EQ(tracker.depth(), 0U);
    EXPECT_EQ(tracker.add(2, 3), 1U);
    EXPECT_EQ(tracker.depth(), 1U);
}

TEST(depth_tracker_test, place_reports_the_event_one_level_below)
{
    depth_tracker tracker;

    EXPECT_FALSE(tracker.place(0, 10).parent.has_value());
    const auto inner     = tracker.place(2, 5);
    const auto innermost = tracker.place(3, 4);
    const auto later     = tracker.place(6, 8);

    ASSERT_TRUE(inner.parent.has_value());
    EXPECT_EQ(inner.parent->index, 0U);
    EXPECT_EQ(inner.parent->end, 10U);
    ASSERT_TRUE(innermost.parent.has_value());
    EXPECT_EQ(innermost.parent->index, 1U);
    ASSERT_TRUE(later.parent.has_value());
    EXPECT_EQ(later.parent->index, 0U);

    tracker.reset();
    tracker.place(0, 10);
    EXPECT_EQ(tracker.place(1, 2).parent->index, 0U);
}

}  // namespace
