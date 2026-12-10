// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/posix/backend.hpp"
#include "backends/procfs/task_backend.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace
{
using ::rocprofsys::backends::procfs::parse_stat_start_ticks;
using ::rocprofsys::backends::procfs::task_backend;
using pid_type = ::rocprofsys::backends::posix::backend::pid_type;

constexpr std::uint64_t k_start_ticks = 987654;
// Fields 3..21, field 22 (k_start_ticks) and the first fields after it.
constexpr std::string_view k_fields_after_comm =
    " S 1 100 100 0 -1 4194304 10 0 0 0 5 6 0 0 20 0 3 0 987654 1000000 250 ";
// Larger than the kernel's upper limit for a thread id (2^22).
constexpr pid_type k_missing_tid = std::numeric_limits<pid_type>::max();

std::string
stat_line_with_comm(std::string_view comm)
{
    return std::string{ "4242 (" }.append(comm).append(")").append(k_fields_after_comm);
}

pid_type
current_tid()
{
    return ::rocprofsys::backends::posix::backend::current_tid();
}

TEST(parse_stat_start_ticks_test, parses_plain_name)
{
    const auto start_ticks = parse_stat_start_ticks(stat_line_with_comm("worker"));

    ASSERT_TRUE(start_ticks.has_value());
    EXPECT_EQ(*start_ticks, k_start_ticks);
}

TEST(parse_stat_start_ticks_test, parses_name_with_spaces)
{
    const auto start_ticks = parse_stat_start_ticks(stat_line_with_comm("my worker 7"));

    ASSERT_TRUE(start_ticks.has_value());
    EXPECT_EQ(*start_ticks, k_start_ticks);
}

TEST(parse_stat_start_ticks_test, parses_name_containing_closing_parenthesis)
{
    const auto start_ticks = parse_stat_start_ticks(stat_line_with_comm("a) R 1 (b"));

    ASSERT_TRUE(start_ticks.has_value());
    EXPECT_EQ(*start_ticks, k_start_ticks);
}

TEST(parse_stat_start_ticks_test, rejects_line_truncated_before_start_time)
{
    const auto start_ticks = parse_stat_start_ticks("4242 (worker) S 1 100 100 0 -1");

    EXPECT_FALSE(start_ticks.has_value());
}

TEST(parse_stat_start_ticks_test, rejects_line_truncated_inside_start_time)
{
    const auto start_ticks = parse_stat_start_ticks(
        "4242 (worker) S 1 100 100 0 -1 4194304 10 0 0 0 5 6 0 0 20 0 3 0 9876");

    EXPECT_FALSE(start_ticks.has_value());
}

TEST(parse_stat_start_ticks_test, rejects_line_without_comm)
{
    const auto start_ticks = parse_stat_start_ticks("4242");

    EXPECT_FALSE(start_ticks.has_value());
}

TEST(parse_stat_start_ticks_test, rejects_non_numeric_start_time)
{
    const auto start_ticks = parse_stat_start_ticks(
        "4242 (worker) S 1 100 100 0 -1 4194304 10 0 0 0 5 6 0 0 20 0 3 0 12ab 1000000 ");

    EXPECT_FALSE(start_ticks.has_value());
}

TEST(task_backend_test, list_tids_contains_the_calling_thread)
{
    const auto tids = task_backend::list_tids();

    ASSERT_TRUE(tids.has_value());
    EXPECT_NE(std::ranges::find(*tids, current_tid()), tids->end());
}

TEST(task_backend_test, read_start_ticks_of_the_calling_thread_has_a_value)
{
    const auto start_ticks = task_backend::read_start_ticks(current_tid());

    EXPECT_TRUE(start_ticks.has_value());
}

TEST(task_backend_test, read_start_ticks_of_a_missing_thread_has_no_value)
{
    const auto start_ticks = task_backend::read_start_ticks(k_missing_tid);

    EXPECT_FALSE(start_ticks.has_value());
}

TEST(task_backend_test, read_comm_of_the_calling_thread_is_a_name_without_newline)
{
    const auto comm = task_backend::read_comm(current_tid());

    EXPECT_FALSE(comm.empty());
    EXPECT_FALSE(comm.ends_with('\n'));
}

TEST(task_backend_test, read_comm_of_a_missing_thread_is_empty)
{
    const auto comm = task_backend::read_comm(k_missing_tid);

    EXPECT_TRUE(comm.empty());
}
}  // namespace
