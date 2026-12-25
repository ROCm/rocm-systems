// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file ring_table.hpp
 * @brief Lock-free table of snapshot rings shared between the sampler worker
 *        (single writer) and the signal handlers (many async-signal readers).
 *
 * The worker gives every sampled thread one slot. The thread's timer carries the
 * ticket of that slot in its signal, so the handler indexes the table directly. A
 * ticket names one use of a slot: retiring the slot starts a new generation, and a
 * signal that a deleted timer left pending no longer matches.
 */

#include "common/defines.h"
#include "services/callstack/snapshot_ring.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace rocprofsys::services::callstack
{

/** @brief The rings that the signal handlers can reach, one slot per sampled thread. */
class ring_table
{
public:
    /** Number of slots, and so of threads sampled at the same time. rocprof-sys does not
     * trace more threads than this either. */
    static constexpr std::size_t k_slots = ROCPROFSYS_MAX_THREADS;

    /** One use of one slot. Travels in sigevent::sigev_value. */
    struct ticket
    {
        std::uint32_t slot       = 0;
        std::uint32_t generation = 0;
    };

    /** @brief The ticket as the value that the timer puts into its signal. */
    [[nodiscard]] static void* to_signal_value(ticket used) noexcept
    {
        return std::bit_cast<void*>(used);
    }

    /** @brief The ticket from the value of a signal. ASYNC-SIGNAL-SAFE. */
    [[nodiscard]] static ticket from_signal_value(void* value) noexcept
    {
        return std::bit_cast<ticket>(value);
    }

    /**
     * @brief Reserve a slot for @p ring. Worker only.
     * @param ring       The thread's ring.
     * @param stack_end  First address above the thread's stack, 0 if unknown.
     * @return The slot's ticket, or nullopt when every slot is reserved.
     */
    [[nodiscard]] std::optional<ticket> publish(snapshot_ring& ring,
                                                std::uint64_t  stack_end) noexcept
    {
        const auto free_slot = std::ranges::find(m_slots, false, &slot::is_reserved);
        if(free_slot == m_slots.end())
        {
            return std::nullopt;
        }
        free_slot->is_reserved = true;
        // A handler with an old ticket may be passing through the free slot. It does not
        // read stack_end: enter() rejects it. The release below publishes stack_end to
        // the handlers with the new ticket.
        free_slot->stack_end = stack_end;
        free_slot->ring.store(&ring, std::memory_order_release);
        return ticket{ .slot = static_cast<std::uint32_t>(free_slot - m_slots.begin()),
                       .generation =
                           free_slot->generation.load(std::memory_order_relaxed) };
    }

    /**
     * @brief Make @p used invalid. Worker only.
     *
     * A handler may still be inside the slot: it stays reserved, and its ring must
     * stay alive, until try_release() returns true.
     */
    void retire(ticket used) noexcept
    {
        slot& entry = m_slots[used.slot];
        entry.ring.store(nullptr, std::memory_order_seq_cst);
        entry.generation.fetch_add(1, std::memory_order_seq_cst);
    }

    /**
     * @brief Free the slot of a retired ticket if no handler is inside. Worker only.
     * @return True when the slot is free again and its ring may be destroyed.
     */
    [[nodiscard]] bool try_release(ticket retired) noexcept
    {
        slot& entry = m_slots[retired.slot];
        if(entry.busy.load(std::memory_order_seq_cst) != 0)
        {
            return false;
        }
        entry.is_reserved = false;
        return true;
    }

    /**
     * @brief Handler-side entry into a slot. ASYNC-SIGNAL-SAFE.
     *
     * Marks the slot busy before it checks the generation: a worker that retires the
     * slot and then finds it not busy knows that no handler can still get the ring.
     * Every successful enter() must be paired with leave().
     *
     * @param carried Ticket from the signal; any value is safe.
     * @return The ring, or nullptr (and the slot is not busy) for a ticket that is out of
     *         range or retired.
     */
    [[nodiscard]] snapshot_ring* enter(ticket carried) noexcept
    {
        if(carried.slot >= k_slots)
        {
            return nullptr;
        }
        slot& entry = m_slots[carried.slot];
        entry.busy.fetch_add(1, std::memory_order_seq_cst);
        if(entry.generation.load(std::memory_order_seq_cst) == carried.generation)
        {
            if(auto* ring = entry.ring.load(std::memory_order_acquire); ring != nullptr)
            {
                return ring;
            }
        }
        entry.busy.fetch_sub(1, std::memory_order_release);
        return nullptr;
    }

    /** @brief The thread's stack_end from publish(). ASYNC-SIGNAL-SAFE. Only between
     * enter() and leave(). */
    [[nodiscard]] std::uint64_t stack_end(ticket entered) const noexcept
    {
        return m_slots[entered.slot].stack_end;
    }

    /** @brief Leave a slot entered with enter(). ASYNC-SIGNAL-SAFE. */
    void leave(ticket entered) noexcept
    {
        m_slots[entered.slot].busy.fetch_sub(1, std::memory_order_release);
    }

    /** @brief Free every slot. Only valid when no handler can run (after fork). */
    void clear() noexcept
    {
        for(slot& entry : m_slots)
        {
            entry.ring.store(nullptr, std::memory_order_relaxed);
            entry.generation.fetch_add(1, std::memory_order_relaxed);
            entry.busy.store(0, std::memory_order_relaxed);
            entry.is_reserved = false;
        }
    }

private:
    static_assert(sizeof(ticket) == sizeof(void*));

    struct slot
    {
        std::atomic<snapshot_ring*> ring{ nullptr };
        // Starts at 1: the value 0, the default of a timer that is not ours, is no
        // ticket.
        std::atomic<std::uint32_t> generation{ 1 };
        std::atomic<std::uint32_t> busy{ 0 };
        std::uint64_t              stack_end = 0;
        // Worker only.
        bool is_reserved = false;
    };

    std::array<slot, k_slots> m_slots;
};

}  // namespace rocprofsys::services::callstack
