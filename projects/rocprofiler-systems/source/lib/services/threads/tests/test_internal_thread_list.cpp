// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/posix/backend.hpp"
#include "core/state.hpp"
#include "services/threads/internal_thread_list.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <gtest/gtest.h>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace
{
using rocprofsys::services::threads::get_internal_thread_list;
using rocprofsys::services::threads::internal_thread_list;
using rocprofsys::services::threads::internal_thread_scope;
using rocprofsys::services::threads::scoped_internal_thread;
using thread_state = rocprofsys::state::thread;
using posix        = rocprofsys::backends::posix::backend;
using rocprofsys::services::threads::pid_type;

constexpr pid_type k_tid_a        = 1001;
constexpr pid_type k_tid_b        = 1002;
constexpr pid_type k_tid_c        = 1003;
constexpr pid_type k_tid_sentinel = 2001;

constexpr auto k_stress_duration = std::chrono::milliseconds{ 200 };
constexpr auto k_block_probe     = std::chrono::milliseconds{ 100 };
constexpr int  k_stress_adders   = 4;
constexpr int  k_child_failure   = 1;

// Holds a creation scope on another thread until release() or destruction.
class creation_holder
{
public:
    explicit creation_holder(const internal_thread_list& list)
    : m_thread{ [this, &list] {
        const auto scope = list.begin_creation();
        m_held.set_value();
        m_release.get_future().wait();
    } }
    {
        m_held.get_future().wait();
    }

    ~creation_holder() { release(); }

    creation_holder(const creation_holder&)            = delete;
    creation_holder& operator=(const creation_holder&) = delete;
    creation_holder(creation_holder&&)                 = delete;
    creation_holder& operator=(creation_holder&&)      = delete;

    void release()
    {
        if(m_thread.joinable())
        {
            m_release.set_value();
            m_thread.join();
        }
    }

private:
    std::promise<void> m_held;
    std::promise<void> m_release;
    std::thread        m_thread;
};

// Registers, queries, passes the creation gate and unregisters @p tid until @p stop.
void
churn_entries(internal_thread_list& list, const std::atomic<bool>& stop, pid_type tid)
{
    while(!stop.load())
    {
        list.add(tid);
        static_cast<void>(list.contains(tid));
        {
            const auto scope = list.begin_creation();
        }
        list.remove(tid);
    }
}

// Prunes and probes the rescan gate until @p stop, keeping only the sentinel.
void
churn_rescan(internal_thread_list& list, const std::atomic<bool>& stop)
{
    const std::vector<pid_type> live{ k_tid_sentinel };
    while(!stop.load())
    {
        list.prune_exited(live);
        const auto scope = list.try_begin_rescan();
    }
}

// Runs in the forked child; returns the process exit status.
int
check_list_usable_after_fork(internal_thread_list& list)
{
    list.reset_after_fork();
    if(list.contains(k_tid_a))
    {
        return k_child_failure;
    }
    list.add(k_tid_b);
    if(!list.contains(k_tid_b))
    {
        return k_child_failure;
    }
    list.remove(k_tid_b);
    const auto scope = list.begin_rescan();
    return scope.owns_lock() ? 0 : k_child_failure;
}
}  // namespace

TEST(internal_thread_list, add_remove_contains)
{
    internal_thread_list list;
    EXPECT_FALSE(list.contains(k_tid_a));
    list.add(k_tid_a);
    list.add(k_tid_a);
    EXPECT_TRUE(list.contains(k_tid_a));
    EXPECT_FALSE(list.contains(k_tid_b));
    list.remove(k_tid_a);
    EXPECT_FALSE(list.contains(k_tid_a));
    list.remove(k_tid_a);
    list.add(k_tid_a);
    EXPECT_TRUE(list.contains(k_tid_a));
}

TEST(internal_thread_list, scoped_registers_and_removes)
{
    internal_thread_list list;
    {
        scoped_internal_thread scoped{ list };
        EXPECT_TRUE(list.contains(posix::current_tid()));
    }
    EXPECT_FALSE(list.contains(posix::current_tid()));
}

TEST(internal_thread_list, scoped_removes_on_exception)
{
    internal_thread_list list;
    EXPECT_THROW(
        {
            scoped_internal_thread scoped{ list };
            throw std::runtime_error{ "unwind" };
        },
        std::runtime_error);
    EXPECT_FALSE(list.contains(posix::current_tid()));
}

TEST(internal_thread_list, scoped_move_removes_once)
{
    internal_thread_list list;
    {
        scoped_internal_thread first{ list };
        scoped_internal_thread second{ std::move(first) };
        EXPECT_TRUE(list.contains(posix::current_tid()));
    }
    EXPECT_FALSE(list.contains(posix::current_tid()));
}

TEST(internal_thread_list, scoped_internal_thread_keeps_thread_state)
{
    internal_thread_list   list;
    const auto             before = thread_state::get();
    scoped_internal_thread scoped{ list };
    EXPECT_EQ(thread_state::get(), before);
}

TEST(internal_thread_list, prune_exited_keeps_listed_live_tids_and_drops_others)
{
    internal_thread_list        list;
    const std::vector<pid_type> live{ k_tid_a, k_tid_c };
    list.add(k_tid_a);
    list.add(k_tid_b);
    list.add(k_tid_c);
    list.prune_exited(live);

    EXPECT_TRUE(list.contains(k_tid_a));
    EXPECT_FALSE(list.contains(k_tid_b));
    EXPECT_TRUE(list.contains(k_tid_c));
}

TEST(internal_thread_list, prune_exited_with_no_live_tids_empties_the_list)
{
    internal_thread_list list;
    list.add(k_tid_a);
    list.prune_exited({});
    EXPECT_FALSE(list.contains(k_tid_a));
}

TEST(internal_thread_list, rescan_blocks_while_creation_alive)
{
    internal_thread_list list;
    creation_holder      holder{ list };
    EXPECT_FALSE(list.try_begin_rescan().owns_lock());

    std::atomic<bool> rescan_started{ false };
    auto              blocked = std::async(std::launch::async, [&] {
        const auto scope = list.begin_rescan();
        rescan_started.store(true);
    });
    EXPECT_EQ(blocked.wait_for(k_block_probe), std::future_status::timeout);
    EXPECT_FALSE(rescan_started.load());

    holder.release();
    blocked.get();
    EXPECT_TRUE(rescan_started.load());
    EXPECT_TRUE(list.try_begin_rescan().owns_lock());
}

TEST(internal_thread_list, creations_coexist_and_add_does_not_deadlock)
{
    internal_thread_list  list;
    const creation_holder first{ list };
    const creation_holder second{ list };

    // A child registers itself while its creators hold the gate.
    std::thread{ [&list] { list.add(k_tid_a); } }.join();
    EXPECT_TRUE(list.contains(k_tid_a));
}

TEST(internal_thread_list, concurrent_operations_end_in_expected_state)
{
    internal_thread_list     list;
    std::atomic<bool>        stop{ false };
    std::vector<std::thread> workers;
    workers.reserve(k_stress_adders + 1);
    list.add(k_tid_sentinel);
    for(int i = 0; i < k_stress_adders; ++i)
    {
        workers.emplace_back(churn_entries, std::ref(list), std::cref(stop), k_tid_a + i);
    }
    workers.emplace_back(churn_rescan, std::ref(list), std::cref(stop));

    std::this_thread::sleep_for(k_stress_duration);
    stop.store(true);
    for(auto& worker : workers)
    {
        worker.join();
    }

    EXPECT_TRUE(list.contains(k_tid_sentinel));
    for(int i = 0; i < k_stress_adders; ++i)
    {
        EXPECT_FALSE(list.contains(k_tid_a + i));
    }
}

TEST(internal_thread_list, reset_after_fork_leaves_usable_list_while_gate_is_held)
{
    internal_thread_list list;
    list.add(k_tid_a);
    const creation_holder holder{ list };

    const pid_type child = posix::fork();
    ASSERT_GE(child, 0);
    if(child == 0)
    {
        posix::exit_immediately(check_list_usable_after_fork(list));
    }

    int status = 0;
    ASSERT_EQ(posix::wait_for_exit(child, &status), child);
    EXPECT_TRUE(posix::exited_successfully(status));
}

TEST(internal_thread_list, get_internal_thread_list_returns_one_object)
{
    EXPECT_EQ(&get_internal_thread_list(), &get_internal_thread_list());
}

TEST(internal_thread_list, creation_scope_holds_internal_state)
{
    internal_thread_list list;
    const auto           before = thread_state::get();
    {
        const auto scope = list.begin_creation();
        EXPECT_EQ(thread_state::get(), thread_state::Internal);
    }
    EXPECT_EQ(thread_state::get(), before);
}

TEST(internal_thread_list, rescan_scope_holds_internal_state)
{
    internal_thread_list list;
    const auto           before = thread_state::get();
    {
        const auto scope = list.begin_rescan();
        EXPECT_EQ(thread_state::get(), thread_state::Internal);
    }
    EXPECT_EQ(thread_state::get(), before);
}

TEST(internal_thread_list, try_rescan_scope_holds_internal_state_without_the_gate)
{
    internal_thread_list list;
    const auto           before = thread_state::get();
    {
        const auto owning = list.try_begin_rescan();
        EXPECT_TRUE(owning.owns_lock());
        EXPECT_EQ(thread_state::get(), thread_state::Internal);
    }
    EXPECT_EQ(thread_state::get(), before);

    const creation_holder holder{ list };
    {
        const auto scope = list.try_begin_rescan();
        EXPECT_FALSE(scope.owns_lock());
        EXPECT_EQ(thread_state::get(), thread_state::Internal);
    }
    EXPECT_EQ(thread_state::get(), before);
}

TEST(internal_thread_list, internal_thread_scope_sets_state_and_registers)
{
    internal_thread_list list;
    const auto           before = thread_state::get();
    {
        internal_thread_scope scope{ list };
        EXPECT_EQ(thread_state::get(), thread_state::Internal);
        EXPECT_TRUE(list.contains(posix::current_tid()));
    }
    EXPECT_EQ(thread_state::get(), before);
    EXPECT_FALSE(list.contains(posix::current_tid()));
}
