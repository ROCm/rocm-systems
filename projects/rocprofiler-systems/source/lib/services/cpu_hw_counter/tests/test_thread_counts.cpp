// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/cpu_hw_counter/thread_counts.hpp"
#include "services/cpu_hw_counter/types.hpp"

#include <gtest/gtest.h>

namespace rocprofsys::services::cpu_hw_counter::tests
{
namespace
{
constexpr long long k_step   = 10;    // counts between two reads
constexpr long long k_paused = 1000;  // counts while collection was off
constexpr long long k_base   = 5000;  // counts of the thread before it registered

// Raw counts of two events.
counter_values
raw(long long first, long long second = 0)
{
    counter_values values = {};
    values.at(0)          = first;
    values.at(1)          = second;
    return values;
}

TEST(cpu_hw_thread_counts, registered_while_off_counts_from_the_first_running_read)
{
    thread_counts counts;
    counts.restart(raw(k_base), thread_counts::k_no_epoch);

    const auto values = counts.update(raw(k_base + k_paused), 1);

    EXPECT_EQ(values.at(0), 0);
}

TEST(cpu_hw_thread_counts, registered_while_running_counts_from_registration)
{
    thread_counts counts;
    counts.restart(raw(k_base), 1);

    const auto values = counts.update(raw(k_base + k_step), 1);

    EXPECT_EQ(values.at(0), k_step);
}

TEST(cpu_hw_thread_counts, counts_grow_within_an_epoch)
{
    thread_counts counts;
    counts.restart(raw(0), thread_counts::k_no_epoch);
    static_cast<void>(counts.update(raw(k_step), 1));

    const auto second = counts.update(raw(2 * k_step), 1);
    const auto third  = counts.update(raw(3 * k_step), 1);

    EXPECT_EQ(second.at(0), k_step);
    EXPECT_EQ(third.at(0), 2 * k_step);
}

TEST(cpu_hw_thread_counts, a_new_epoch_leaves_out_the_time_since_the_previous_read)
{
    thread_counts counts;
    counts.restart(raw(0), thread_counts::k_no_epoch);
    static_cast<void>(counts.update(raw(k_step), 1));
    static_cast<void>(counts.update(raw(2 * k_step), 1));

    const auto resumed = counts.update(raw(2 * k_step + k_paused), 2);
    const auto later   = counts.update(raw(3 * k_step + k_paused), 2);

    EXPECT_EQ(resumed.at(0), k_step);
    EXPECT_EQ(later.at(0), 2 * k_step);
}

TEST(cpu_hw_thread_counts, every_event_is_adjusted_on_its_own)
{
    thread_counts counts;
    counts.restart(raw(0, k_base), thread_counts::k_no_epoch);
    static_cast<void>(counts.update(raw(k_step, k_base + k_step), 1));

    const auto values = counts.update(raw(2 * k_step, k_base + 3 * k_step), 1);

    EXPECT_EQ(values.at(0), k_step);
    EXPECT_EQ(values.at(1), 2 * k_step);
}

TEST(cpu_hw_thread_counts, last_is_the_latest_update)
{
    thread_counts counts;
    counts.restart(raw(0), thread_counts::k_no_epoch);
    static_cast<void>(counts.update(raw(k_step), 1));
    static_cast<void>(counts.update(raw(2 * k_step), 1));

    const auto values = counts.last();

    EXPECT_EQ(values.at(0), k_step);
}

TEST(cpu_hw_thread_counts, restart_counts_from_zero_again)
{
    thread_counts counts;
    counts.restart(raw(0), thread_counts::k_no_epoch);
    static_cast<void>(counts.update(raw(k_step), 1));
    static_cast<void>(counts.update(raw(2 * k_step), 1));

    counts.restart(raw(k_base), thread_counts::k_no_epoch);
    const auto after_restart = counts.last();
    const auto first_read    = counts.update(raw(k_base + k_step), 1);

    EXPECT_EQ(after_restart.at(0), 0);
    EXPECT_EQ(first_read.at(0), 0);
}

}  // namespace
}  // namespace rocprofsys::services::cpu_hw_counter::tests
