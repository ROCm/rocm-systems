// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/threads/internal_thread_list.hpp"
#include "services/threads/task_reader.hpp"
#include "services/threads/tests/mock_posix.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
using rocprofsys::services::threads::pid_type;
using rocprofsys::services::threads::task_reader;
using rocprofsys::services::threads::tests::expect_comm;
using rocprofsys::services::threads::tests::gmock_posix_api;
using rocprofsys::services::threads::tests::k_task_directory;
using rocprofsys::services::threads::tests::mock_posix;
using rocprofsys::services::threads::tests::posix_mock_session;
using rocprofsys::services::threads::tests::task_file_path;
using testing::Return;
using testing::StrEq;

constexpr pid_type      k_tid         = 4242;
constexpr std::uint64_t k_start_ticks = 987654;
// Fields 3..21, field 22 (k_start_ticks) and the first fields after it.
constexpr std::string_view k_fields_after_comm =
    " S 1 100 100 0 -1 4194304 10 0 0 0 5 6 0 0 20 0 3 0 987654 1000000 250 ";

using reader = task_reader<mock_posix>;

void
expect_directory(gmock_posix_api& api, std::optional<std::vector<std::string>> entries)
{
    EXPECT_CALL(api, list_directory(StrEq(std::string{ k_task_directory })))
        .WillOnce(Return(std::move(entries)));
}

void
expect_stat(gmock_posix_api& api, std::optional<std::string> content)
{
    EXPECT_CALL(api, read_file(StrEq(task_file_path(k_tid, "stat"))))
        .WillOnce(Return(std::move(content)));
}

std::string
stat_with_comm(std::string_view comm)
{
    return std::string{ "4242 (" }.append(comm).append(")").append(k_fields_after_comm);
}

TEST(task_reader, list_tids_returns_the_numeric_entries)
{
    posix_mock_session posix;
    expect_directory(posix.api, std::vector<std::string>{ "101", "102" });

    const auto tids = reader::list_tids();

    ASSERT_TRUE(tids.has_value());
    EXPECT_THAT(*tids, testing::ElementsAre(101, 102));
}

TEST(task_reader, list_tids_skips_entries_that_are_not_numbers)
{
    posix_mock_session posix;
    expect_directory(posix.api, std::vector<std::string>{ "101", "notatid", "" });

    const auto tids = reader::list_tids();

    ASSERT_TRUE(tids.has_value());
    EXPECT_THAT(*tids, testing::ElementsAre(101));
}

TEST(task_reader, list_tids_is_nullopt_when_the_directory_cannot_be_listed)
{
    posix_mock_session posix;
    expect_directory(posix.api, std::nullopt);

    EXPECT_FALSE(reader::list_tids().has_value());
}

TEST(task_reader, start_ticks_of_a_plain_name)
{
    posix_mock_session posix;
    expect_stat(posix.api, stat_with_comm("worker"));

    EXPECT_EQ(reader::read_start_ticks(k_tid), k_start_ticks);
}

TEST(task_reader, start_ticks_of_a_name_with_spaces)
{
    posix_mock_session posix;
    expect_stat(posix.api, stat_with_comm("my worker 7"));

    EXPECT_EQ(reader::read_start_ticks(k_tid), k_start_ticks);
}

TEST(task_reader, start_ticks_of_a_name_containing_a_closing_parenthesis)
{
    posix_mock_session posix;
    expect_stat(posix.api, stat_with_comm("a) R 1 (b"));

    EXPECT_EQ(reader::read_start_ticks(k_tid), k_start_ticks);
}

TEST(task_reader, start_ticks_are_nullopt_for_a_line_cut_before_the_start_time)
{
    posix_mock_session posix;
    expect_stat(posix.api, "4242 (worker) S 1 100 100 0 -1");

    EXPECT_FALSE(reader::read_start_ticks(k_tid).has_value());
}

TEST(task_reader, start_ticks_are_nullopt_for_a_line_cut_inside_the_start_time)
{
    posix_mock_session posix;
    expect_stat(posix.api,
                "4242 (worker) S 1 100 100 0 -1 4194304 10 0 0 0 5 6 0 0 20 0 3 0 9876");

    EXPECT_FALSE(reader::read_start_ticks(k_tid).has_value());
}

TEST(task_reader, start_ticks_are_nullopt_for_a_line_without_comm)
{
    posix_mock_session posix;
    expect_stat(posix.api, "4242");

    EXPECT_FALSE(reader::read_start_ticks(k_tid).has_value());
}

TEST(task_reader, start_ticks_are_nullopt_for_a_non_numeric_start_time)
{
    posix_mock_session posix;
    expect_stat(
        posix.api,
        "4242 (worker) S 1 100 100 0 -1 4194304 10 0 0 0 5 6 0 0 20 0 3 0 abc 1 ");

    EXPECT_FALSE(reader::read_start_ticks(k_tid).has_value());
}

TEST(task_reader, start_ticks_of_a_missing_thread_are_nullopt)
{
    posix_mock_session posix;
    expect_stat(posix.api, std::nullopt);

    EXPECT_FALSE(reader::read_start_ticks(k_tid).has_value());
}

TEST(task_reader, comm_loses_its_trailing_newline)
{
    posix_mock_session posix;
    expect_comm(posix.api, k_tid, "worker");

    EXPECT_EQ(reader::read_comm(k_tid), "worker");
}

TEST(task_reader, comm_of_a_missing_thread_is_empty)
{
    posix_mock_session posix;
    EXPECT_CALL(posix.api, read_file(StrEq(task_file_path(k_tid, "comm"))))
        .WillOnce(Return(std::nullopt));

    EXPECT_EQ(reader::read_comm(k_tid), "");
}
}  // namespace
