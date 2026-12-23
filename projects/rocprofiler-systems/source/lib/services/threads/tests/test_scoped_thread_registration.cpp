// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/posix/backend.hpp"
#include "core/state.hpp"
#include "mock_thread_subscriber.hpp"
#include "services/threads/scoped_thread_registration.hpp"
#include "services/threads/thread_registry.hpp"
#include "services/threads/types.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <stdexcept>

namespace
{
using rocprofsys::services::threads::scoped_thread_registration;
using rocprofsys::services::threads::thread_kind;
using rocprofsys::services::threads::thread_registry;
using rocprofsys::services::threads::tests::mock_thread_subscriber;
using posix = rocprofsys::backends::posix::backend;
using ::testing::InSequence;
using ::testing::StrictMock;

// state::process cannot be lowered with set(), so restore through reset().
class finalized_process_state
{
public:
    finalized_process_state()
    : m_previous{ rocprofsys::state::process::set(rocprofsys::state::process::Finalized) }
    {}

    ~finalized_process_state()
    {
        rocprofsys::state::process::reset();
        rocprofsys::state::process::set(m_previous);
    }

    finalized_process_state(const finalized_process_state&)            = delete;
    finalized_process_state& operator=(const finalized_process_state&) = delete;
    finalized_process_state(finalized_process_state&&)                 = delete;
    finalized_process_state& operator=(finalized_process_state&&)      = delete;

private:
    rocprofsys::state::process::State m_previous;
};
}  // namespace

TEST(scoped_thread_registration, registers_for_scope_and_publishes_application)
{
    thread_registry registry;
    const auto      subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(subscriber);
    const auto tid = posix::current_tid();
    {
        const InSequence order;
        EXPECT_CALL(*subscriber, register_thread(tid));
        EXPECT_CALL(*subscriber, unregister_thread(tid));
    }
    {
        const scoped_thread_registration scope{ registry, thread_kind::application };
        EXPECT_TRUE(registry.contains(tid));
        EXPECT_FALSE(registry.is_internal(tid));
    }
    EXPECT_FALSE(registry.contains(tid));
}

TEST(scoped_thread_registration, unregisters_on_exception_unwinding)
{
    thread_registry registry;
    const auto      subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(subscriber);
    const auto tid = posix::current_tid();
    EXPECT_CALL(*subscriber, register_thread(tid));
    EXPECT_CALL(*subscriber, unregister_thread(tid));
    EXPECT_THROW(
        {
            const scoped_thread_registration scope(registry, thread_kind::application);
            throw std::runtime_error{ "unwind" };
        },
        std::runtime_error);
    EXPECT_FALSE(registry.contains(tid));
}

TEST(scoped_thread_registration, internal_kind_is_listed_and_not_published)
{
    thread_registry registry;
    const auto      subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(subscriber);
    const auto tid = posix::current_tid();
    {
        const scoped_thread_registration scope{ registry, thread_kind::internal };
        EXPECT_TRUE(registry.is_internal(tid));
    }
    EXPECT_FALSE(registry.contains(tid));
}

TEST(scoped_thread_registration, second_scope_for_same_thread_throws_and_keeps_first)
{
    thread_registry                  registry;
    const scoped_thread_registration first{ registry, thread_kind::internal };
    EXPECT_THROW((scoped_thread_registration{ registry, thread_kind::application }),
                 std::logic_error);
    EXPECT_TRUE(registry.is_internal(posix::current_tid()));
}

TEST(scoped_thread_registration, registers_and_removes_after_finalization)
{
    thread_registry registry;
    const auto      subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(subscriber);
    const auto                    tid = posix::current_tid();
    const finalized_process_state finalized;
    {
        const InSequence order;
        EXPECT_CALL(*subscriber, register_thread(tid));
        EXPECT_CALL(*subscriber, unregister_thread(tid));
    }
    {
        const scoped_thread_registration scope{ registry, thread_kind::application };
        EXPECT_TRUE(registry.contains(tid));
    }
    EXPECT_FALSE(registry.contains(tid));
}

TEST(scoped_thread_registration,
     tid_can_register_again_after_scope_ends_during_finalization)
{
    thread_registry registry;
    const auto      subscriber = std::make_shared<StrictMock<mock_thread_subscriber>>();
    registry.subscribe(subscriber);
    const auto tid = posix::current_tid();
    EXPECT_CALL(*subscriber, register_thread(tid)).Times(2);
    EXPECT_CALL(*subscriber, unregister_thread(tid)).Times(2);
    auto scope = std::optional<scoped_thread_registration>{};
    scope.emplace(registry, thread_kind::application);
    {
        const finalized_process_state finalized;
        scope.reset();
    }
    EXPECT_FALSE(registry.contains(tid));
    EXPECT_NO_THROW(scope.emplace(registry, thread_kind::application));
}

TEST(scoped_thread_registration, forked_child_leaves_the_scope_without_removing)
{
    thread_registry registry;
    auto            scope = std::optional<scoped_thread_registration>{};
    scope.emplace(registry, thread_kind::application);

    const auto child = posix::fork();
    ASSERT_GE(child, 0);
    if(child == 0)
    {
        registry.reset_after_fork(posix::current_tid());
        scope.reset();
        posix::exit_immediately(registry.contains(posix::current_tid()) ? 0 : 1);
    }

    int status = 0;
    ASSERT_EQ(posix::wait_for_exit(child, &status), child);
    EXPECT_TRUE(posix::exited_successfully(status));
}
