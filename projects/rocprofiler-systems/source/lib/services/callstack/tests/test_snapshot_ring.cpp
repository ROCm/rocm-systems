// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/snapshot_ring.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <set>

#include <stdlib.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace rocprofsys::services::callstack
{
namespace
{
using namespace std::chrono_literals;

constexpr std::size_t   k_capacity    = 128;  // two words of the mask of free slots
constexpr std::uint32_t k_stack_bytes = 4096;

/// The byte that fills the stack copy of sample @p number.
constexpr std::uint8_t
fill_of(std::uint64_t number)
{
    constexpr std::uint64_t k_patterns = 251;
    return static_cast<std::uint8_t>(number % k_patterns);
}

/// Whether the memory for the stack copy of @p slot is mapped in this process.
[[nodiscard]] bool
has_stack_memory(const snapshot* slot)
{
    unsigned char is_resident = 0;
    return ::mincore(slot->stack, k_stack_bytes, &is_resident) == 0;
}

/// Whether a child that is forked now has no memory for any stack copy of @p slots.
[[nodiscard]] bool
forked_child_has_no_stack_memory(const std::set<const snapshot*>& slots)
{
    const auto child = ::fork();
    if(child == 0)
    {
        // Only what is safe in a signal handler: another thread of the test binary may
        // have held a lock at the fork().
        const bool has_none = std::ranges::none_of(slots, &has_stack_memory);
        ::_exit(has_none ? EXIT_SUCCESS : EXIT_FAILURE);
    }
    int status = 0;
    return child > 0 && ::waitpid(child, &status, 0) == child && WIFEXITED(status) &&
           WEXITSTATUS(status) == EXIT_SUCCESS;
}

class snapshot_ring_test_interface : public ::testing::Test
{
protected:
    /// Takes, fills and publishes one slot, as the signal handler does.
    /// @return The slot, or nullptr when the ring is full.
    const snapshot* produce(std::uint64_t number)
    {
        snapshot* const slot = m_ring.acquire();
        if(slot != nullptr)
        {
            slot->timestamp_ns = number;
            slot->stack_size   = k_stack_bytes;
            std::memset(slot->stack, fill_of(number), k_stack_bytes);
            m_ring.commit();
        }
        return slot;
    }

    /// Checks that the oldest sample is @p number with its own stack, and frees its slot.
    void expect_next(std::uint64_t number)
    {
        const snapshot* const oldest = m_ring.pop();
        ASSERT_NE(oldest, nullptr);
        EXPECT_EQ(oldest->timestamp_ns, number);
        EXPECT_EQ(std::count(oldest->stack, oldest->stack + oldest->stack_size,
                             fill_of(number)),
                  k_stack_bytes)
            << "sample " << number;
        m_ring.consume();
    }

    /// Publishes the samples [begin, end). @return The slots they took.
    std::set<const snapshot*> produce_all(std::uint64_t begin, std::uint64_t end)
    {
        std::set<const snapshot*> slots;
        for(auto number = begin; number < end; ++number)
        {
            slots.insert(produce(number));
        }
        return slots;
    }

    void expect_all(std::uint64_t begin, std::uint64_t end)
    {
        for(auto number = begin; number < end; ++number)
        {
            expect_next(number);
        }
    }

    snapshot_ring m_ring{ k_capacity, k_stack_bytes };
};
}  // namespace

TEST_F(snapshot_ring_test_interface, empty_ring_has_nothing_to_pop)
{
    EXPECT_EQ(m_ring.pop(), nullptr);
    produce(1);
    expect_next(1);
    EXPECT_EQ(m_ring.pop(), nullptr);
}

TEST_F(snapshot_ring_test_interface,
       samples_come_out_in_order_when_slots_are_reused_out_of_order)
{
    constexpr int k_rounds = 50;

    std::uint64_t produced = 0;
    std::uint64_t consumed = 0;
    // The fill goes up and down, so that the free slots are scattered, and the order
    // array wraps around many times.
    for(const std::size_t fill : { 3U, 100U, 1U, 128U, 40U, 90U, 2U, 65U, 5U, 0U })
    {
        for(int round = 0; round < k_rounds; ++round)
        {
            const auto until = std::max(produced, consumed + fill);
            EXPECT_FALSE(produce_all(produced, until).contains(nullptr));
            produced = until;
            expect_all(consumed, produced - (fill / 2));
            consumed = produced - (fill / 2);
        }
    }
    EXPECT_GT(produced, k_rounds * k_capacity);
    EXPECT_EQ(m_ring.lost(), 0U);
}

TEST_F(snapshot_ring_test_interface, full_ring_counts_lost_samples_and_keeps_the_old_ones)
{
    const auto slots = produce_all(0, k_capacity);
    EXPECT_EQ(slots.size(), k_capacity);
    EXPECT_FALSE(slots.contains(nullptr));
    EXPECT_EQ(m_ring.lost(), 0U);

    EXPECT_EQ(m_ring.acquire(), nullptr);
    EXPECT_EQ(m_ring.acquire(), nullptr);
    EXPECT_EQ(m_ring.lost(), 2U);

    // One free slot is enough for one more sample.
    expect_next(0);
    EXPECT_NE(produce(k_capacity), nullptr);
    EXPECT_EQ(m_ring.acquire(), nullptr);
    EXPECT_EQ(m_ring.lost(), 3U);
    expect_all(1, k_capacity + 1);
    EXPECT_EQ(m_ring.pop(), nullptr);
}

TEST_F(snapshot_ring_test_interface, first_free_slot_is_reused)
{
    const auto* const first = produce(0);
    expect_next(0);
    for(std::uint64_t i = 1; i <= 2 * k_capacity; ++i)
    {
        EXPECT_EQ(produce(i), first);
        expect_next(i);
    }

    // With the first slot in use the next one is taken, then the first again.
    produce(0);
    const auto* const second = produce(1);
    EXPECT_NE(second, first);
    expect_next(0);
    EXPECT_EQ(produce(2), first);
    expect_next(1);
    expect_next(2);
}

TEST_F(snapshot_ring_test_interface, slot_that_is_never_committed_is_taken_again)
{
    produce(0);
    snapshot* const abandoned = m_ring.acquire();
    ASSERT_NE(abandoned, nullptr);
    abandoned->timestamp_ns = 1;

    EXPECT_EQ(produce(2), abandoned);
    expect_next(0);
    expect_next(2);
    EXPECT_EQ(m_ring.pop(), nullptr);

    // No slot got lost: the ring still holds its full capacity.
    EXPECT_FALSE(produce_all(0, k_capacity).contains(nullptr));
    EXPECT_EQ(m_ring.acquire(), nullptr);
    EXPECT_EQ(m_ring.lost(), 1U);
}

TEST_F(snapshot_ring_test_interface, commit_returns_the_number_of_waiting_samples)
{
    EXPECT_EQ(m_ring.wake_depth(), k_capacity / 4);
    ASSERT_NE(m_ring.acquire(), nullptr);
    EXPECT_EQ(m_ring.commit(), 1U);
    ASSERT_NE(m_ring.acquire(), nullptr);
    EXPECT_EQ(m_ring.commit(), 2U);
    ASSERT_NE(m_ring.pop(), nullptr);
    m_ring.consume();
    ASSERT_NE(m_ring.acquire(), nullptr);
    EXPECT_EQ(m_ring.commit(), 2U);
}

TEST_F(snapshot_ring_test_interface,
       cpu_time_counts_from_the_base_and_then_from_each_call)
{
    m_ring.set_cpu_time_base(10us);

    EXPECT_EQ(m_ring.take_cpu_time(15us), 5us);
    EXPECT_EQ(m_ring.take_cpu_time(17us), 2us);

    m_ring.set_cpu_time_base(30us);
    EXPECT_EQ(m_ring.take_cpu_time(31us), 1us);
}

TEST_F(snapshot_ring_test_interface, base_later_than_the_reading_gives_no_cpu_time)
{
    m_ring.set_cpu_time_base(20us);

    EXPECT_EQ(m_ring.take_cpu_time(15us), 0us);
    EXPECT_EQ(m_ring.take_cpu_time(18us), 3us);
}

TEST_F(snapshot_ring_test_interface, forked_child_has_no_memory_for_the_stack_copies)
{
    const auto slots = produce_all(0, k_capacity);
    ASSERT_EQ(slots.size(), k_capacity);
    ASSERT_FALSE(slots.contains(nullptr));

    EXPECT_TRUE(forked_child_has_no_stack_memory(slots));
    EXPECT_TRUE(std::ranges::all_of(slots, &has_stack_memory));
}

TEST(snapshot_ring_memory_test, failed_reservation_throws)
{
    // 65,536 slots of 4 GiB: more than the address space of a process.
    constexpr std::size_t k_too_many = 65'536;
    EXPECT_THROW((snapshot_ring{ k_too_many, std::numeric_limits<std::uint32_t>::max() }),
                 std::bad_alloc);
}
}  // namespace rocprofsys::services::callstack
