// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/pmc/collectors/common/pending_pauses.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>

namespace
{
using rocprofsys::pmc::collectors::pending_pauses;

constexpr std::int64_t k_first_pause_ns  = 1500;
constexpr std::int64_t k_second_pause_ns = 2135;
constexpr std::int64_t k_third_pause_ns  = 2863;
}  // namespace

// regression: ROCM-34617 - a pause queued while the sampler held the AMD SMI lock
// overwrote the previous one, so its zero sample was never written.
TEST(pending_pauses_test, take_all_returns_every_push_made_before_the_drain_in_order)
{
    pending_pauses pauses;
    pauses.push(k_first_pause_ns);
    pauses.push(k_second_pause_ns);
    pauses.push(k_third_pause_ns);

    EXPECT_THAT(
        pauses.take_all(),
        ::testing::ElementsAre(k_first_pause_ns, k_second_pause_ns, k_third_pause_ns));
}

TEST(pending_pauses_test, take_all_on_an_empty_queue_returns_nothing)
{
    pending_pauses pauses;

    EXPECT_THAT(pauses.take_all(), ::testing::IsEmpty());
}

TEST(pending_pauses_test, take_all_leaves_the_queue_empty)
{
    pending_pauses pauses;
    pauses.push(k_first_pause_ns);
    pauses.push(k_second_pause_ns);

    const auto drained = pauses.take_all();

    EXPECT_THAT(drained, ::testing::SizeIs(2));
    EXPECT_THAT(pauses.take_all(), ::testing::IsEmpty());
    EXPECT_TRUE(pauses.empty());
}

TEST(pending_pauses_test, empty_is_false_only_while_a_pause_is_queued)
{
    pending_pauses pauses;
    EXPECT_TRUE(pauses.empty());

    pauses.push(k_first_pause_ns);
    EXPECT_FALSE(pauses.empty());
}
