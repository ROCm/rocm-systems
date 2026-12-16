// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// thread_counts: per-thread counts that leave out stopped and paused intervals.

#include "backends/papi/types.hpp"
#include "services/cpu_hw_counter/thread_counts.hpp"

#include <gtest/gtest.h>

#include <array>

namespace
{
namespace papi = rocprofsys::backends::papi;

using rocprofsys::services::cpu_hw_counter::thread_counts;

constexpr long long k_step   = 10;    // counts between two reads
constexpr long long k_paused = 1000;  // counts while collection was off
constexpr long long k_base   = 5000;  // counts of the thread before it registered

// Raw counts of two events.
papi::counter_values
raw(long long first, long long second = 0)
{
    papi::counter_values values = {};
    values.at(0)                = first;
    values.at(1)                = second;
    return values;
}

TEST(cpu_hw_counter_thread_counts,
     registered_while_off_counts_from_the_first_running_read)
{
    thread_counts counts;
    counts.restart(raw(k_base), thread_counts::k_no_epoch);

    EXPECT_EQ(counts.update(raw(k_base + k_paused), 1).at(0), 0);
}

TEST(cpu_hw_counter_thread_counts, counts_grow_within_an_epoch)
{
    thread_counts counts;
    counts.restart(raw(0), thread_counts::k_no_epoch);
    static_cast<void>(counts.update(raw(k_step), 1));

    EXPECT_EQ(counts.update(raw(2 * k_step), 1).at(0), k_step);
    EXPECT_EQ(counts.update(raw(3 * k_step), 1).at(0), 2 * k_step);
}

TEST(cpu_hw_counter_thread_counts,
     a_new_epoch_leaves_out_the_time_since_the_previous_read)
{
    thread_counts counts;
    counts.restart(raw(0), thread_counts::k_no_epoch);
    static_cast<void>(counts.update(raw(k_step), 1));
    static_cast<void>(counts.update(raw(2 * k_step), 1));  // k_step

    // collection was off for k_paused counts: epoch 2 continues from k_step
    EXPECT_EQ(counts.update(raw(2 * k_step + k_paused), 2).at(0), k_step);
    EXPECT_EQ(counts.update(raw(3 * k_step + k_paused), 2).at(0), 2 * k_step);
}

TEST(cpu_hw_counter_thread_counts, every_event_is_adjusted_on_its_own)
{
    thread_counts counts;
    counts.restart(raw(0, k_base), thread_counts::k_no_epoch);
    static_cast<void>(counts.update(raw(k_step, k_base + k_step), 1));

    const auto values = counts.update(raw(2 * k_step, k_base + 3 * k_step), 1);

    EXPECT_EQ(values.at(0), k_step);
    EXPECT_EQ(values.at(1), 2 * k_step);
}

TEST(cpu_hw_counter_thread_counts, restart_counts_from_zero_again)
{
    thread_counts counts;
    counts.restart(raw(0), thread_counts::k_no_epoch);
    static_cast<void>(counts.update(raw(k_step), 1));
    static_cast<void>(counts.update(raw(2 * k_step), 1));

    counts.restart(raw(k_base), thread_counts::k_no_epoch);

    EXPECT_EQ(counts.update(raw(k_base + k_step), 1).at(0), 0)
        << "a restart also leaves out counts before its first running read";
}

TEST(cpu_hw_counter_thread_counts, registered_while_running_counts_from_registration)
{
    thread_counts counts;
    counts.restart(raw(k_base), 1);

    EXPECT_EQ(counts.update(raw(k_base + k_step), 1).at(0), k_step);
}

constexpr std::array<papi::value_kind, 3> k_kinds = { papi::value_kind::counter,
                                                      papi::value_kind::absolute,
                                                      papi::value_kind::gauge };

// Raw counts of a counter, an absolute total and a gauge.
papi::counter_values
raw3(long long counter, long long absolute, long long gauge)
{
    papi::counter_values values = {};
    values.at(0)                = counter;
    values.at(1)                = absolute;
    values.at(2)                = gauge;
    return values;
}

TEST(cpu_hw_counter_thread_counts,
     kinds_start_a_counter_from_zero_an_absolute_from_its_first_read)
{
    thread_counts counts;
    const auto    start = raw3(k_step, k_base, k_base);
    counts.restart(start, 1, k_kinds);

    const auto first = counts.update(start, 1);
    EXPECT_EQ(first.at(0), k_step) << "the source counted from zero";
    EXPECT_EQ(first.at(1), 0) << "the total before the first read is left out";
    EXPECT_EQ(first.at(2), k_base) << "a gauge is as read";

    const auto later = counts.update(raw3(2 * k_step, k_base + k_step, k_base + 1), 1);
    EXPECT_EQ(later.at(0), 2 * k_step);
    EXPECT_EQ(later.at(1), k_step);
    EXPECT_EQ(later.at(2), k_base + 1);
}

TEST(cpu_hw_counter_thread_counts,
     a_new_epoch_offsets_counters_and_absolutes_but_never_a_gauge)
{
    thread_counts counts;
    counts.restart(raw3(0, k_base, k_base), 1, k_kinds);
    static_cast<void>(counts.update(raw3(k_step, k_base + k_step, k_base + k_step), 1));

    const auto values = counts.update(
        raw3(k_step + k_paused, k_base + k_step + k_paused, k_base + k_paused), 2);

    EXPECT_EQ(values.at(0), k_step);
    EXPECT_EQ(values.at(1), k_step);
    EXPECT_EQ(values.at(2), k_base + k_paused);
}
}  // namespace
