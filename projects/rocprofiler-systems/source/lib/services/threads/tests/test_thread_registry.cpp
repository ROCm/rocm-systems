// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/posix/backend.hpp"
#include "mock_thread_subscriber.hpp"
#include "services/threads/thread_registry.hpp"
#include "services/threads/types.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <thread>

namespace
{
using rocprofsys::services::threads::pid_type;
using rocprofsys::services::threads::thread_kind;
using rocprofsys::services::threads::thread_registry;
using rocprofsys::services::threads::tests::mock_thread_subscriber;
using posix = rocprofsys::backends::posix::backend;
using ::testing::InSequence;
using ::testing::StrictMock;

constexpr pid_type k_tid_a = 4001;
constexpr pid_type k_tid_b = 4002;
constexpr pid_type k_tid_c = 4003;
constexpr pid_type k_tid_d = 4004;
constexpr pid_type k_tid_e = 4005;
constexpr pid_type k_tid_f = 4006;
constexpr pid_type k_tid_g = 7;

constexpr int  k_child_failure      = 1;
constexpr auto k_hammer_head_start  = std::chrono::milliseconds{ 20 };
constexpr auto k_remover_head_start = std::chrono::milliseconds{ 50 };
}  // namespace

TEST(thread_registry, add_remove_and_membership_for_both_kinds)
{
    thread_registry registry;
    registry.add_thread(k_tid_a, thread_kind::application);
    registry.add_thread(k_tid_b, thread_kind::internal);
    EXPECT_TRUE(registry.contains(k_tid_a));
    EXPECT_TRUE(registry.contains(k_tid_b));
    EXPECT_FALSE(registry.is_internal(k_tid_a));
    EXPECT_TRUE(registry.is_internal(k_tid_b));
    EXPECT_FALSE(registry.contains(k_tid_c));

    registry.remove_thread(k_tid_a);
    registry.remove_thread(k_tid_b);
    EXPECT_FALSE(registry.contains(k_tid_a));
    EXPECT_FALSE(registry.contains(k_tid_b));
}

TEST(thread_registry, double_add_in_same_or_other_list_throws)
{
    thread_registry registry;
    registry.add_thread(k_tid_a, thread_kind::application);
    registry.add_thread(k_tid_b, thread_kind::internal);
    EXPECT_THROW(registry.add_thread(k_tid_a, thread_kind::application),
                 std::logic_error);
    EXPECT_THROW(registry.add_thread(k_tid_b, thread_kind::internal), std::logic_error);
    EXPECT_THROW(registry.add_thread(k_tid_a, thread_kind::internal), std::logic_error);
    EXPECT_THROW(registry.add_thread(k_tid_b, thread_kind::application),
                 std::logic_error);
    EXPECT_FALSE(registry.is_internal(k_tid_a));
    EXPECT_TRUE(registry.is_internal(k_tid_b));
}

TEST(thread_registry, remove_of_unknown_tid_throws)
{
    thread_registry registry;
    EXPECT_THROW(registry.remove_thread(k_tid_a), std::logic_error);
    registry.add_thread(k_tid_a, thread_kind::application);
    registry.remove_thread(k_tid_a);
    EXPECT_THROW(registry.remove_thread(k_tid_a), std::logic_error);
}

TEST(thread_registry, recycled_tid_changes_kind_and_publishes_only_application)
{
    thread_registry registry;
    const auto      subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(subscriber);
    {
        const InSequence order;
        EXPECT_CALL(*subscriber, register_thread(k_tid_g));
        EXPECT_CALL(*subscriber, unregister_thread(k_tid_g));
    }
    registry.add_thread(k_tid_g, thread_kind::application);
    registry.remove_thread(k_tid_g);
    registry.add_thread(k_tid_g, thread_kind::internal);

    EXPECT_TRUE(registry.is_internal(k_tid_g));
    EXPECT_TRUE(registry.contains(k_tid_g));
    registry.remove_thread(k_tid_g);
}

TEST(thread_registry, internal_threads_never_reach_the_subscriber)
{
    thread_registry registry;
    const auto      subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(subscriber);
    registry.add_thread(k_tid_a, thread_kind::internal);
    registry.remove_thread(k_tid_a);
}

TEST(thread_registry,
     subscriber_sees_tid_listed_on_register_and_unlisted_after_unregister)
{
    thread_registry registry;
    const auto      subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(subscriber);
    EXPECT_CALL(*subscriber, register_thread(k_tid_a)).WillOnce([&] {
        EXPECT_TRUE(registry.contains(k_tid_a));
    });
    EXPECT_CALL(*subscriber, unregister_thread(k_tid_a)).WillOnce([&] {
        EXPECT_TRUE(registry.contains(k_tid_a));
    });
    registry.add_thread(k_tid_a, thread_kind::application);
    registry.remove_thread(k_tid_a);
    EXPECT_FALSE(registry.contains(k_tid_a));
}

TEST(thread_registry, register_main_thread_from_helper_thread_lists_process_id_once)
{
    thread_registry registry;
    const auto      subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(subscriber);
    EXPECT_CALL(*subscriber, register_thread(posix::current_pid()));

    pid_type    helper_tid{};
    std::thread helper{ [&registry, &helper_tid] {
        helper_tid = posix::current_tid();
        registry.register_main_thread();
        registry.register_main_thread();
    } };
    helper.join();

    EXPECT_TRUE(registry.contains(posix::current_pid()));
    EXPECT_FALSE(registry.is_internal(posix::current_pid()));
    EXPECT_FALSE(registry.contains(helper_tid));
}

TEST(thread_registry, subscribe_tells_the_subscriber_about_listed_application_threads)
{
    thread_registry registry;
    registry.add_thread(k_tid_b, thread_kind::application);
    registry.add_thread(k_tid_a, thread_kind::application);
    registry.add_thread(k_tid_c, thread_kind::internal);

    const auto subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    {
        const InSequence order;
        EXPECT_CALL(*subscriber, register_thread(k_tid_a));
        EXPECT_CALL(*subscriber, register_thread(k_tid_b));
    }
    registry.subscribe(subscriber);

    EXPECT_CALL(*subscriber, unregister_thread(k_tid_a));
    registry.remove_thread(k_tid_a);
    EXPECT_CALL(*subscriber, unregister_thread(k_tid_b));
    registry.remove_thread(k_tid_b);
    registry.remove_thread(k_tid_c);
}

TEST(thread_registry, expired_subscriber_is_dropped_and_the_others_are_still_called)
{
    thread_registry registry;
    auto            expired  = std::make_shared<StrictMock<mock_thread_subscriber>>();
    const auto      existing = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(expired);
    registry.subscribe(existing);
    EXPECT_CALL(*expired, register_thread(k_tid_a));
    EXPECT_CALL(*existing, register_thread(k_tid_a));
    registry.add_thread(k_tid_a, thread_kind::application);

    expired.reset();

    EXPECT_CALL(*existing, unregister_thread(k_tid_a));
    registry.remove_thread(k_tid_a);
}

TEST(thread_registry, subscribe_of_an_expired_subscriber_throws)
{
    thread_registry registry;
    EXPECT_THROW(registry.subscribe({}), std::bad_weak_ptr);
}

TEST(thread_registry, subscriber_stays_alive_during_a_call_that_drops_its_last_owner)
{
    thread_registry registry;
    auto            owner = std::make_shared<StrictMock<mock_thread_subscriber>>();
    const std::weak_ptr<mock_thread_subscriber> observer{ owner };
    registry.subscribe(owner);
    bool was_alive_during_call = false;
    EXPECT_CALL(*owner, register_thread(k_tid_a)).WillOnce([&] {
        owner.reset();
        was_alive_during_call = !observer.expired();
    });

    registry.add_thread(k_tid_a, thread_kind::application);

    EXPECT_TRUE(was_alive_during_call);
    EXPECT_TRUE(observer.expired()) << "the registry keeps no ownership after the call";
    registry.remove_thread(k_tid_a);
}

TEST(thread_registry, removal_waits_for_the_replay_of_the_same_thread)
{
    thread_registry registry;
    registry.add_thread(k_tid_a, thread_kind::application);
    const auto  subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    std::thread remover;

    const InSequence sequence;
    EXPECT_CALL(*subscriber, register_thread(k_tid_a)).WillOnce([&] {
        remover = std::thread{ [&] { registry.remove_thread(k_tid_a); } };
        // Time for the remover to reach the registry; it must not get past it.
        std::this_thread::sleep_for(k_remover_head_start);
        EXPECT_TRUE(registry.contains(k_tid_a));
    });
    EXPECT_CALL(*subscriber, unregister_thread(k_tid_a));

    registry.subscribe(subscriber);
    remover.join();

    EXPECT_FALSE(registry.contains(k_tid_a));
}

TEST(thread_registry, dump_lists_both_sets)
{
    thread_registry registry;
    registry.add_thread(k_tid_b, thread_kind::application);
    registry.add_thread(k_tid_a, thread_kind::application);
    registry.add_thread(k_tid_c, thread_kind::internal);
    EXPECT_EQ(registry.dump(), "application: [4001, 4002] internal: [4003]");
}

TEST(thread_registry, reset_after_fork_keeps_only_forking_thread_with_its_kind)
{
    thread_registry registry;
    const auto      self = posix::current_tid();
    registry.add_thread(self, thread_kind::internal);
    registry.add_thread(k_tid_a, thread_kind::application);
    registry.add_thread(k_tid_b, thread_kind::internal);

    registry.reset_after_fork(self);

    EXPECT_TRUE(registry.is_internal(self));
    EXPECT_FALSE(registry.contains(k_tid_a));
    EXPECT_FALSE(registry.contains(k_tid_b));
    registry.remove_thread(self);
}

TEST(thread_registry, reset_after_fork_drops_the_subscribers)
{
    thread_registry registry;
    const auto      subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(subscriber);
    const auto self = posix::current_tid();
    EXPECT_CALL(*subscriber, register_thread(self));
    registry.add_thread(self, thread_kind::application);

    registry.reset_after_fork(self);

    registry.add_thread(k_tid_a, thread_kind::application);
    registry.remove_thread(k_tid_a);
    registry.remove_thread(self);
}

TEST(thread_registry, reset_after_fork_without_recorded_kind_leaves_both_lists_empty)
{
    thread_registry registry;
    registry.add_thread(k_tid_a, thread_kind::application);
    registry.reset_after_fork(posix::current_tid());
    EXPECT_FALSE(registry.contains(k_tid_a));
    EXPECT_FALSE(registry.contains(posix::current_tid()));
}

namespace
{
// Runs in the forked child; returns the process exit status.
int
check_registry_after_fork(thread_registry& registry)
{
    const auto self = posix::current_tid();
    registry.reset_after_fork(self);
    if(!registry.contains(self) || registry.is_internal(self))
    {
        return k_child_failure;
    }
    if(registry.contains(k_tid_d) || registry.contains(k_tid_e))
    {
        return k_child_failure;
    }
    registry.add_thread(k_tid_f, thread_kind::internal);
    registry.remove_thread(k_tid_f);
    registry.remove_thread(self);
    return registry.contains(self) ? k_child_failure : 0;
}
}  // namespace

TEST(thread_registry, reset_after_fork_works_while_another_thread_uses_the_registry)
{
    thread_registry registry;
    registry.add_thread(posix::current_tid(), thread_kind::application);

    std::atomic<bool> stop{ false };
    std::thread       hammer{ [&registry, &stop] {
        while(!stop.load())
        {
            registry.add_thread(k_tid_d, thread_kind::application);
            registry.add_thread(k_tid_e, thread_kind::internal);
            registry.remove_thread(k_tid_d);
            registry.remove_thread(k_tid_e);
        }
    } };
    std::this_thread::sleep_for(k_hammer_head_start);

    const pid_type child = posix::fork();
    ASSERT_GE(child, 0);
    if(child == 0)
    {
        posix::exit_immediately(check_registry_after_fork(registry));
    }

    stop.store(true);
    hammer.join();
    int status = 0;
    ASSERT_EQ(posix::wait_for_exit(child, &status), child);
    EXPECT_TRUE(posix::exited_successfully(status));
    registry.remove_thread(posix::current_tid());
}
