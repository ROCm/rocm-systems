// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/ring_table.hpp"
#include "services/callstack/snapshot_ring.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace rocprofsys::services::callstack
{
namespace
{
constexpr std::size_t   k_ring_slots  = 64;
constexpr std::uint32_t k_stack_bytes = 64;
constexpr std::uint64_t k_stack_end   = 0x7ffd'0000'1000;

// The test calls enter() and leave() as the signal handler does.
class ring_table_test_interface : public ::testing::Test
{
protected:
    /// Publishes @p ring; the table must have a free slot.
    ring_table::ticket publish(snapshot_ring& ring, std::uint64_t stack_end = 0)
    {
        const auto published = m_table->publish(ring, stack_end);
        EXPECT_TRUE(published.has_value());
        return published.value_or(ring_table::ticket{});
    }

    /// Enters and leaves. @return The ring that enter() gave.
    snapshot_ring* visit(ring_table::ticket carried)
    {
        auto* const ring = m_table->enter(carried);
        if(ring != nullptr)
        {
            m_table->leave(carried);
        }
        return ring;
    }

    snapshot_ring m_ring{ k_ring_slots, k_stack_bytes };
    snapshot_ring m_other_ring{ k_ring_slots, k_stack_bytes };
    // Too large for the stack.
    std::unique_ptr<ring_table> m_table = std::make_unique<ring_table>();
};
}  // namespace

TEST_F(ring_table_test_interface, entered_ticket_gives_its_ring_and_stack_end)
{
    const auto first  = publish(m_ring, k_stack_end);
    const auto second = publish(m_other_ring, k_stack_end + 1);

    // The ticket arrives in the handler as the value of a signal.
    const auto carried =
        ring_table::from_signal_value(ring_table::to_signal_value(second));
    EXPECT_EQ(carried.slot, second.slot);
    EXPECT_EQ(carried.generation, second.generation);

    ASSERT_EQ(m_table->enter(carried), &m_other_ring);
    EXPECT_EQ(m_table->stack_end(carried), k_stack_end + 1);
    m_table->leave(carried);

    ASSERT_EQ(m_table->enter(first), &m_ring);
    EXPECT_EQ(m_table->stack_end(first), k_stack_end);
    m_table->leave(first);
}

TEST_F(ring_table_test_interface, retired_ticket_is_rejected)
{
    const auto retired = publish(m_ring);
    const auto kept    = publish(m_other_ring);
    EXPECT_EQ(visit(retired), &m_ring);

    m_table->retire(retired);

    EXPECT_EQ(visit(retired), nullptr);
    EXPECT_EQ(visit(kept), &m_other_ring);
    // The rejected entry left the slot not busy.
    EXPECT_TRUE(m_table->try_release(retired));
}

TEST_F(ring_table_test_interface, slot_stays_reserved_while_a_handler_is_inside)
{
    const auto entered = publish(m_ring);
    ASSERT_EQ(m_table->enter(entered), &m_ring);
    m_table->retire(entered);

    EXPECT_FALSE(m_table->try_release(entered));
    EXPECT_NE(publish(m_other_ring).slot, entered.slot);

    m_table->leave(entered);
    EXPECT_TRUE(m_table->try_release(entered));
    EXPECT_EQ(publish(m_other_ring).slot, entered.slot);
}

TEST_F(ring_table_test_interface, freed_slot_gets_a_new_generation)
{
    const auto old = publish(m_ring);
    m_table->retire(old);
    ASSERT_TRUE(m_table->try_release(old));

    const auto reused = publish(m_other_ring);

    EXPECT_EQ(reused.slot, old.slot);
    EXPECT_EQ(reused.generation, old.generation + 1);
    EXPECT_EQ(visit(old), nullptr);
    EXPECT_EQ(visit(reused), &m_other_ring);
}

TEST_F(ring_table_test_interface, full_table_gives_no_ticket)
{
    std::vector<ring_table::ticket> tickets;
    tickets.reserve(ring_table::k_slots);
    for(std::size_t i = 0; i < ring_table::k_slots; ++i)
    {
        tickets.push_back(publish(m_ring));
    }
    EXPECT_EQ(tickets.back().slot, ring_table::k_slots - 1);
    EXPECT_EQ(visit(tickets.back()), &m_ring);

    EXPECT_EQ(m_table->publish(m_other_ring, 0), std::nullopt);

    m_table->retire(tickets.front());
    ASSERT_TRUE(m_table->try_release(tickets.front()));
    EXPECT_EQ(publish(m_other_ring).slot, tickets.front().slot);
}

TEST_F(ring_table_test_interface, foreign_signal_values_are_rejected)
{
    const auto     published = publish(m_ring);
    const auto     past_end  = static_cast<std::uint32_t>(ring_table::k_slots);
    constexpr auto k_max     = std::numeric_limits<std::uint32_t>::max();

    // The value 0 is the default of a timer that is not the sampler's.
    EXPECT_EQ(visit(ring_table::from_signal_value(nullptr)), nullptr);
    EXPECT_EQ(visit({ .slot = past_end, .generation = published.generation }), nullptr);
    EXPECT_EQ(visit({ .slot = k_max, .generation = k_max }), nullptr);
    // A slot that nothing was published in.
    EXPECT_EQ(visit({ .slot = published.slot + 1, .generation = published.generation }),
              nullptr);

    EXPECT_EQ(visit(published), &m_ring);
}

TEST_F(ring_table_test_interface, clear_frees_all_slots_and_invalidates_old_tickets)
{
    const auto first  = publish(m_ring);
    const auto second = publish(m_other_ring);
    // A handler that never leaves, as after fork().
    ASSERT_EQ(m_table->enter(second), &m_other_ring);

    m_table->clear();

    EXPECT_EQ(visit(first), nullptr);
    EXPECT_EQ(visit(second), nullptr);
    const auto new_first  = publish(m_ring);
    const auto new_second = publish(m_other_ring);
    EXPECT_EQ(new_first.slot, first.slot);
    EXPECT_EQ(new_second.slot, second.slot);
    // The old tickets do not open the slots that are in use again.
    EXPECT_EQ(visit(first), nullptr);
    EXPECT_EQ(visit(second), nullptr);
    EXPECT_EQ(visit(new_second), &m_other_ring);
    // Not busy any more.
    m_table->retire(new_second);
    EXPECT_TRUE(m_table->try_release(new_second));
}
}  // namespace rocprofsys::services::callstack
