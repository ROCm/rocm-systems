// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/collector_slot.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <thread>
#include <utility>

namespace rocprofsys::process_sampler
{
namespace
{
constexpr std::chrono::milliseconds k_blocked_wait{ 50 };

struct fake_collector
{
    int                   pause_count       = 0;
    int                   resume_count      = 0;
    int                   before_fork_count = 0;
    int                   after_fork_count  = 0;
    std::function<void()> on_pause;

    void pause()
    {
        ++pause_count;
        if(on_pause)
        {
            on_pause();
        }
    }

    void resume() { ++resume_count; }

    void before_fork() { ++before_fork_count; }

    void after_fork() { ++after_fork_count; }
};

struct fake_bundle
{
    fake_collector counters;

    fake_collector& collector() { return counters; }
};

using slot_t = collector_slot<fake_bundle>;

TEST(collector_slot, get_is_null_before_replace)
{
    slot_t slot;

    EXPECT_EQ(slot.get(), nullptr);
}

TEST(collector_slot, replace_installs_and_returns_the_previous_bundle)
{
    slot_t      slot;
    auto        first      = std::make_unique<fake_bundle>();
    const auto* first_addr = first.get();

    const auto before_first = slot.replace(std::move(first));
    const auto previous     = slot.replace(std::make_unique<fake_bundle>());

    EXPECT_EQ(before_first, nullptr);
    EXPECT_EQ(previous.get(), first_addr);
    EXPECT_NE(slot.get(), first_addr);
}

TEST(collector_slot, replace_with_null_removes_the_bundle_and_returns_it)
{
    slot_t slot;
    slot.replace(std::make_unique<fake_bundle>());

    const auto removed = slot.replace(nullptr);

    EXPECT_NE(removed, nullptr);
    EXPECT_EQ(slot.get(), nullptr);
}

TEST(collector_slot, pause_is_forwarded_to_the_current_collector)
{
    slot_t slot;
    slot.replace(std::make_unique<fake_bundle>());

    slot.pause();

    EXPECT_EQ(slot.get()->counters.pause_count, 1);
}

TEST(collector_slot, resume_is_forwarded_to_the_current_collector)
{
    slot_t slot;
    slot.replace(std::make_unique<fake_bundle>());

    slot.resume();

    EXPECT_EQ(slot.get()->counters.resume_count, 1);
}

TEST(collector_slot, replacement_starts_paused_when_a_pause_is_pending)
{
    slot_t slot;
    slot.replace(std::make_unique<fake_bundle>());
    slot.pause();

    slot.replace(std::make_unique<fake_bundle>());

    EXPECT_EQ(slot.get()->counters.pause_count, 1);
}

TEST(collector_slot, replacement_does_not_pause_after_resume)
{
    slot_t slot;
    slot.replace(std::make_unique<fake_bundle>());
    slot.pause();
    slot.resume();

    slot.replace(std::make_unique<fake_bundle>());

    EXPECT_EQ(slot.get()->counters.pause_count, 0);
}

TEST(collector_slot, replacement_does_not_pause_when_no_pause_was_requested)
{
    slot_t slot;

    slot.replace(std::make_unique<fake_bundle>());

    EXPECT_EQ(slot.get()->counters.pause_count, 0);
}

TEST(collector_slot, pause_without_a_collector_is_remembered)
{
    slot_t slot;
    slot.pause();

    slot.replace(std::make_unique<fake_bundle>());

    EXPECT_EQ(slot.get()->counters.pause_count, 1);
}

TEST(collector_slot, fork_hooks_reach_the_same_collector)
{
    slot_t slot;
    slot.replace(std::make_unique<fake_bundle>());

    slot.before_fork();
    slot.after_fork();

    EXPECT_EQ(slot.get()->counters.before_fork_count, 1);
    EXPECT_EQ(slot.get()->counters.after_fork_count, 1);
}

TEST(collector_slot, replace_waits_while_a_fork_is_in_progress)
{
    slot_t slot;
    slot.replace(std::make_unique<fake_bundle>());
    const auto* first_addr = slot.get();
    slot.before_fork();

    std::atomic<bool> replaced{ false };
    std::thread       replacer{ [&slot, &replaced] {
        slot.replace(std::make_unique<fake_bundle>());
        replaced = true;
    } };
    std::this_thread::sleep_for(k_blocked_wait);
    const bool  replaced_during_fork = replaced.load();
    const auto* during_fork          = slot.get();

    slot.after_fork();
    replacer.join();

    EXPECT_FALSE(replaced_during_fork);
    EXPECT_EQ(during_fork, first_addr);
    EXPECT_TRUE(replaced.load());
    EXPECT_NE(slot.get(), first_addr);
}

TEST(collector_slot, fork_hooks_without_a_collector_do_not_block_a_later_replace)
{
    slot_t slot;

    slot.before_fork();
    slot.after_fork();
    slot.replace(std::make_unique<fake_bundle>());

    EXPECT_NE(slot.get(), nullptr);
}

TEST(collector_slot, before_fork_waits_for_a_replacement_in_progress)
{
    slot_t slot;
    slot.replace(std::make_unique<fake_bundle>());
    slot.pause();

    std::atomic<bool> in_replace{ false };
    std::atomic<bool> release{ false };
    auto              second  = std::make_unique<fake_bundle>();
    second->counters.on_pause = [&in_replace, &release] {
        in_replace = true;
        while(!release.load())
        {
            std::this_thread::yield();
        }
    };

    std::thread replacer{ [&slot, &second] { slot.replace(std::move(second)); } };

    while(!in_replace.load())
    {
        std::this_thread::yield();
    }

    std::atomic<bool> forked{ false };
    std::thread       forker{ [&slot, &forked] {
        slot.before_fork();
        forked = true;
    } };

    std::this_thread::sleep_for(k_blocked_wait);
    EXPECT_FALSE(forked.load());

    release = true;
    replacer.join();

    forker.join();
    EXPECT_TRUE(forked.load());

    slot.after_fork();
}
}  // namespace
}  // namespace rocprofsys::process_sampler
