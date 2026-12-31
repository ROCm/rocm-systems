// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file snapshot_ring.hpp
 * @brief Async-signal-safe per-thread snapshot record and SPSC ring used by
 *        signal_capture.
 *
 * One snapshot is produced inside the timer-delivered signal handler (single
 * producer, the sampled thread) and consumed off-handler by the sampler worker
 * (single consumer). The record carries everything the libdwfl unwind in
 * post-processing needs (saved GPRs + a bounded copy of the user stack + the
 * stack base address).
 *
 * x86_64.
 */

#include "services/callstack/snapshot_regs.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

#include <sys/mman.h>

namespace rocprofsys::services::callstack
{

/**
 * @brief One sampled snapshot captured inside the signal handler.
 *
 * The register array is packed in the PERF_REG_X86_* slot order that dwarf_unwinder
 * consumes (see k_snapshot_reg_count). The stack copy is a bounded slab
 * starting a little below the interrupted RSP (stack_copy_begin()).
 *
 * @note The handler fills regs + stack_size bytes of stack + the scalar fields;
 *       indices [stack_size, capacity) of stack are unspecified.
 */
struct snapshot
{
    /** Sample timestamp in nanoseconds of the timeline clock. */
    std::uint64_t timestamp_ns = 0;
    /** CPU time that the thread used since its previous sample, or since its timer was
     * started. */
    std::uint64_t cpu_time_ns = 0;
    /** Base address of the captured stack slab in the thread VAS: stack_copy_begin() of
     * the interrupted RSP. */
    std::uint64_t stack_base_addr = 0;
    /** Number of valid bytes in @ref stack. */
    std::uint32_t stack_size = 0;
    /** Saved GPRs packed in PERF_REG_X86_* slot order (RIP at slot 8, RSP at slot 7). */
    std::array<std::uint64_t, k_snapshot_reg_count> regs{};
    /**
     * Bounded copy of the user stack starting at @ref stack_base_addr.
     *
     * Points into the ring's memory; the capacity is fixed at snapshot_ring
     * construction (stack_capacity).
     */
    std::uint8_t* stack = nullptr;
};

/**
 * @brief Fixed-capacity lock-free SPSC ring of snapshot records.
 *
 * The producer (signal handler) always takes the first free slot, so a ring that is
 * nearly empty touches only its first slots, and only those cost memory. A bit mask
 * holds the free slots. The order of the samples is a circular array of slot numbers:
 * the producer advances its head index, the consumer (worker) its tail index. All of it
 * is wait-free and allocation-free: acquire() + commit() are safe to call from a signal
 * handler.
 *
 * The memory of a slot that was used once is kept until the ring is destroyed.
 *
 * A forked child must neither use nor destroy a ring of its parent: the memory of the
 * stack copies is not mapped there, and other memory may have taken its place.
 *
 * Overflow policy: when the ring is full, acquire() drops the new snapshot and
 * increments an atomic lost counter. The producer never blocks and never overwrites
 * unconsumed data.
 *
 * @note Single producer, single consumer only. The producer is exactly one
 *       thread (the sampled thread, in-handler); the consumer is exactly one
 *       thread (the sampler worker).
 */
class snapshot_ring
{
public:
    /**
     * @brief Construct and reserve the memory of every slot.
     *
     * @param capacity        Number of slots. Rounded up to a power of two,
     *                         minimum 64.
     * @param stack_capacity  Bytes of stack storage per slot.
     * @throws std::bad_alloc When the memory cannot be reserved.
     */
    snapshot_ring(std::size_t capacity, std::uint32_t stack_capacity)
    : m_slots(std::bit_ceil(std::max(capacity, k_slots_per_word)))
    , m_order(m_slots.size())
    , m_free_slots(m_slots.size() / k_slots_per_word)
    , m_stacks{ m_slots.size() * stack_capacity }
    {
        for(std::size_t i = 0; i < m_slots.size(); ++i)
        {
            m_slots[i].stack = m_stacks.data() + (i * stack_capacity);
        }
        for(auto& word : m_free_slots)
        {
            word.store(~std::uint64_t{ 0 }, std::memory_order_relaxed);
        }
    }

    snapshot_ring(const snapshot_ring&)            = delete;
    snapshot_ring& operator=(const snapshot_ring&) = delete;
    snapshot_ring(snapshot_ring&&)                 = delete;
    snapshot_ring& operator=(snapshot_ring&&)      = delete;
    ~snapshot_ring()                               = default;

    /**
     * @brief Reserve the first free slot, or nullptr if the ring is full.
     *
     * ASYNC-SIGNAL-SAFE. Returns a pointer to the slot the producer should fill,
     * WITHOUT taking it: the producer fills the slot then calls commit() to publish it.
     * A handler that never gets to commit() costs nothing, the next acquire() returns
     * the same slot. On a full ring this increments the lost counter and returns
     * nullptr.
     */
    [[nodiscard]] snapshot* acquire() noexcept
    {
        for(std::size_t word = 0; word < m_free_slots.size(); ++word)
        {
            // Pairs with consume(): the worker has finished reading a slot seen free.
            const auto free_bits = m_free_slots[word].load(std::memory_order_acquire);
            if(free_bits != 0)
            {
                m_acquired = (word * k_slots_per_word) +
                             static_cast<std::size_t>(std::countr_zero(free_bits));
                return &m_slots[m_acquired];
            }
        }
        m_lost.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    /**
     * @brief Publish the slot returned by the most recent acquire().
     *
     * ASYNC-SIGNAL-SAFE. Release-stores the advanced head so the consumer sees
     * a fully written slot. Must be called at most once per non-null acquire().
     *
     * @return Number of committed, not yet consumed slots including this one.
     */
    std::size_t commit() noexcept
    {
        const std::size_t head = m_head.load(std::memory_order_relaxed);
        // Before the head: once the worker sees the sample it may free the slot again.
        m_free_slots[m_acquired / k_slots_per_word].fetch_and(~slot_bit(m_acquired),
                                                              std::memory_order_relaxed);
        m_order[head & order_mask()] = static_cast<std::uint32_t>(m_acquired);
        m_head.store(head + 1, std::memory_order_release);
        return head + 1 - m_tail.load(std::memory_order_acquire);
    }

    /**
     * @brief Fill depth at which the producer should wake the consumer.
     *
     * A quarter of the capacity: the consumer's own timeout covers a ring that
     * fills more slowly, so only crossing this depth needs a wake.
     */
    [[nodiscard]] std::size_t wake_depth() const noexcept { return m_slots.size() / 4; }

    /**
     * @brief Pop the oldest committed slot, or nullptr if empty.
     *
     * Consumer side (worker). The returned pointer is valid until consume();
     * the consumer must finish reading before it.
     */
    [[nodiscard]] const snapshot* pop() noexcept
    {
        const std::size_t tail = m_tail.load(std::memory_order_relaxed);
        const std::size_t head = m_head.load(std::memory_order_acquire);
        if(tail == head)
        {
            return nullptr;
        }
        return &m_slots[m_order[tail & order_mask()]];
    }

    /** @brief Release the slot returned by the most recent pop(). Consumer side. */
    void consume() noexcept
    {
        const std::size_t tail = m_tail.load(std::memory_order_relaxed);
        const std::size_t slot = m_order[tail & order_mask()];
        // The tail first: a producer that takes the freed slot may reuse this entry of
        // m_order.
        m_tail.store(tail + 1, std::memory_order_release);
        m_free_slots[slot / k_slots_per_word].fetch_or(slot_bit(slot),
                                                       std::memory_order_release);
    }

    /** @brief Number of snapshots dropped on overflow since construction. */
    [[nodiscard]] std::uint64_t lost() const noexcept
    {
        return m_lost.load(std::memory_order_relaxed);
    }

    /**
     * @brief Let the next sample count its CPU time from @p now on.
     *
     * Worker, before it starts the timer of the thread.
     *
     * @param now CPU time that the sampled thread has used so far.
     */
    void set_cpu_time_base(std::chrono::nanoseconds now) noexcept
    {
        m_cpu_time_base.store(now, std::memory_order_relaxed);
    }

    /**
     * @brief CPU time from the base to @p now, which becomes the base.
     *
     * ASYNC-SIGNAL-SAFE. Only for a sample that has a slot: the time of a lost sample
     * then stays for the next one.
     *
     * @param now CPU time that the sampled thread has used so far.
     * @return 0 when the base is later than @p now: the worker has set it after the
     *         handler read the clock.
     */
    [[nodiscard]] std::chrono::nanoseconds take_cpu_time(
        std::chrono::nanoseconds now) noexcept
    {
        const auto base = m_cpu_time_base.exchange(now, std::memory_order_relaxed);
        return std::max(now - base, std::chrono::nanoseconds::zero());
    }

private:
    static constexpr std::size_t k_slots_per_word = 64;
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
    static_assert(std::atomic<std::chrono::nanoseconds>::is_always_lock_free);

    // The stack copies of all slots in one mapping. Not zeroed and not touched: a page
    // costs memory from its first use on.
    class stack_block
    {
    public:
        explicit stack_block(std::size_t size)
        : m_size{ size }
        , m_data{ ::mmap(nullptr, size, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) }
        {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast): a libc macro
            if(m_data == MAP_FAILED)
            {
                throw std::bad_alloc{};
            }
            // With huge pages the first use of one slot would cost 2 MiB. It fails only
            // on a kernel without them.
            (void) ::madvise(m_data, m_size, MADV_NOHUGEPAGE);
            // A forked child has no use for the samples of its parent. With this memory
            // it would keep every page that the parent writes to again, as long as it
            // lives.
            (void) ::madvise(m_data, m_size, MADV_DONTFORK);
        }

        stack_block(const stack_block&)            = delete;
        stack_block& operator=(const stack_block&) = delete;
        stack_block(stack_block&&)                 = delete;
        stack_block& operator=(stack_block&&)      = delete;
        ~stack_block() { (void) ::munmap(m_data, m_size); }

        [[nodiscard]] std::uint8_t* data() const noexcept
        {
            return static_cast<std::uint8_t*>(m_data);
        }

    private:
        std::size_t m_size;
        void*       m_data;
    };

    [[nodiscard]] static constexpr std::uint64_t slot_bit(std::size_t slot) noexcept
    {
        return std::uint64_t{ 1 } << (slot % k_slots_per_word);
    }

    [[nodiscard]] std::size_t order_mask() const noexcept { return m_order.size() - 1; }

    std::atomic<std::size_t>   m_head{ 0 };
    std::atomic<std::size_t>   m_tail{ 0 };
    std::atomic<std::uint64_t> m_lost{ 0 };
    // The sampled thread's CPU time at its last sample, or at the start of its timer.
    // Relaxed order is enough: no other data is published with it, and a single exchange
    // reads and replaces it. The timer is started by a system call after the store, and
    // only then sends signals.
    std::atomic<std::chrono::nanoseconds> m_cpu_time_base{
        std::chrono::nanoseconds::zero()
    };
    std::vector<snapshot> m_slots;
    // Slot numbers of the committed samples, oldest at the tail.
    std::vector<std::uint32_t> m_order;
    // One bit per slot, set while the slot is free.
    std::vector<std::atomic<std::uint64_t>> m_free_slots;
    stack_block                             m_stacks;
    // Producer only: the slot of the last acquire().
    std::size_t m_acquired = 0;
};

}  // namespace rocprofsys::services::callstack
