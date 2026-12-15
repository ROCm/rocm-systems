// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/threads/application_thread_list.hpp"

#include "services/threads/types.hpp"

#include <gtest/gtest.h>

namespace
{
using rocprofsys::services::threads::application_thread_list;
using rocprofsys::services::threads::pid_type;

constexpr pid_type k_tid_a = 3001;
constexpr pid_type k_tid_b = 3002;
}  // namespace

TEST(application_thread_list, add_remove_contains_report_changes)
{
    application_thread_list list;
    EXPECT_FALSE(list.contains(k_tid_a));
    EXPECT_TRUE(list.add(k_tid_a));
    EXPECT_FALSE(list.add(k_tid_a));
    EXPECT_TRUE(list.contains(k_tid_a));
    EXPECT_FALSE(list.contains(k_tid_b));
    EXPECT_TRUE(list.remove(k_tid_a));
    EXPECT_FALSE(list.remove(k_tid_a));
    EXPECT_FALSE(list.contains(k_tid_a));
}

TEST(application_thread_list, reset_after_fork_clears_the_set)
{
    application_thread_list list;
    EXPECT_TRUE(list.add(k_tid_a));
    list.reset_after_fork();
    EXPECT_FALSE(list.contains(k_tid_a));
    EXPECT_TRUE(list.add(k_tid_b));
    EXPECT_EQ(list.snapshot().size(), 1U);
}
