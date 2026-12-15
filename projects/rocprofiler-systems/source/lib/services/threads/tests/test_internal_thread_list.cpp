// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/posix/backend.hpp"
#include "core/state.hpp"
#include "services/threads/internal_thread_list.hpp"
#include "services/threads/thread_registry.hpp"
#include "services/threads/types.hpp"

#include <gtest/gtest.h>

namespace
{
using rocprofsys::services::threads::internal_thread_scope;
using rocprofsys::services::threads::pid_type;
using rocprofsys::services::threads::thread_kind;
using rocprofsys::services::threads::thread_registry;
using thread_state = rocprofsys::state::thread;
using posix        = rocprofsys::backends::posix::backend;

constexpr pid_type k_tid_a = 1001;
constexpr pid_type k_tid_b = 1002;
}  // namespace

TEST(internal_thread_list, holds_only_internal_threads_added_by_the_registry)
{
    thread_registry registry;
    registry.add_thread(k_tid_a, thread_kind::internal);
    registry.add_thread(k_tid_b, thread_kind::application);

    EXPECT_TRUE(registry.is_internal(k_tid_a));
    EXPECT_FALSE(registry.is_internal(k_tid_b));
}

TEST(internal_thread_list, internal_thread_scope_sets_state_and_does_not_register)
{
    thread_registry registry;
    const auto      before = thread_state::get();
    {
        const internal_thread_scope scope;
        EXPECT_EQ(thread_state::get(), thread_state::Internal);
        EXPECT_FALSE(registry.contains(posix::current_tid()));
    }
    EXPECT_EQ(thread_state::get(), before);
}
