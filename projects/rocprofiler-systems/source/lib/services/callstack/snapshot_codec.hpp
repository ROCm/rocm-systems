// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file snapshot_codec.hpp
 * @brief Writes a thread's raw snapshots (registers and stack copy) as differences from
 *        its previous one, and rebuilds them.
 *
 * Three record bodies, little-endian, without padding. The stack copy starts at a fixed
 * distance from the RSP register, see stack_copy_begin(), so its address is not stored.
 *
 *   full    u64 timestamp, u64 cpu_time, u32 tid, u32 stack_size, u64 regs[18],
 *           u8 stack[stack_size]
 *   delta   u64 timestamp, u64 cpu_time, u32 tid, u32 stack_size, u32 reg_mask,
 *           u64 changed regs, edge bytes, runs up to the end of the body
 *   repeat  u64 timestamp, u64 cpu_time, u32 tid
 *
 * The stack is compared by address in words of 8 bytes: RSP moves, but a word of an
 * outer frame stays where it is. A run is {u16 word index, u16 word count, words}; the
 * index counts from the first aligned word of the new stack. The runs hold the words
 * that changed and the words that the previous stack did not cover. Edge bytes are the
 * bytes before the first and after the last aligned word (none when RSP and the size
 * are multiples of 8).
 */

#include "services/callstack/records.hpp"
#include "services/callstack/snapshot_regs.hpp"
#include "services/callstack/snapshot_ring.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>

namespace rocprofsys::services::callstack
{

/// Bytes below the RSP register that a stack copy starts with. The CFI can say that a
/// caller's register is saved there: after `pop %rbp` it still finds rbp 8 bytes below
/// RSP. There are 6 callee-saved registers of 8 bytes: 48 bytes. The CFI of the 17
/// programs and libraries that were looked at goes no deeper either.
inline constexpr std::uint32_t k_snapshot_bytes_below_rsp = 64;

/// Most bytes of stack that the signal handler copies per sample, with those below RSP.
/// 192 bytes below 64 KiB: a full record holds the registers too, and the size of a
/// record is a u16.
inline constexpr std::uint32_t k_snapshot_stack_bytes = (64 * 1024) - 192;

/// Bytes of memory for one stack copy: a power of two, and whole pages.
inline constexpr std::uint32_t k_snapshot_window_bytes =
    std::bit_ceil(k_snapshot_stack_bytes);

/// Address of the first byte of the stack copy of a snapshot with this RSP.
[[nodiscard]] constexpr std::uint64_t
stack_copy_begin(std::uint64_t rsp) noexcept
{
    return rsp - k_snapshot_bytes_below_rsp;
}

/// One snapshot as the reader rebuilds it. @ref stack is valid during the handler call.
struct snapshot_record
{
    std::uint64_t timestamp_ns = 0;
    /// See snapshot::cpu_time_ns.
    std::uint64_t                                   cpu_time_ns = 0;
    std::uint32_t                                   tid         = 0;
    std::array<std::uint64_t, k_snapshot_reg_count> regs{};
    std::uint64_t                                   stack_addr = 0;
    std::span<const std::byte>                      stack;
};

/// The aligned words inside a stack copy of @p size bytes at @p addr.
struct word_range
{
    static constexpr std::uint64_t k_word = sizeof(std::uint64_t);

    word_range() = default;
    word_range(std::uint64_t addr, std::uint32_t size)
    {
        // The copy may end before the first whole word: the range is then empty and
        // starts at the end of the copy.
        const std::uint64_t to_first_word = (k_word - (addr % k_word)) % k_word;
        const std::uint64_t head          = std::min<std::uint64_t>(size, to_first_word);
        begin                             = addr + head;
        end                               = begin + ((size - head) / k_word * k_word);
    }

    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

/**
 * @brief The last snapshot of one thread, on the writing and on the reading side.
 *
 * The byte at address A is kept at A modulo the capacity: a stack copy is not longer than
 * the capacity, so its bytes never collide, and nothing moves when RSP does. The memory
 * is not cleared: a thread with a short stack touches only the pages that its stack
 * covers.
 */
class snapshot_window
{
    using buffer = std::array<std::byte, k_snapshot_window_bytes>;
    static_assert(sizeof(buffer) == k_snapshot_window_bytes && alignof(buffer) == 1);

public:
    snapshot_window()
    : m_bytes{ std::make_unique_for_overwrite<buffer>() }
    {}

    /// Where the byte of address @p addr is kept.
    [[nodiscard]] std::byte* at(std::uint64_t addr) noexcept
    {
        return m_bytes->data() + (addr & (k_snapshot_window_bytes - 1));
    }

    /// Keeps the @p count bytes at @p src as those from address @p addr on.
    void put(std::uint64_t addr, const std::byte* src, std::size_t count) noexcept
    {
        // A snapshot without a stack copy: @p src may then be null, which memcpy does
        // not allow even for 0 bytes.
        if(count == 0)
        {
            return;
        }
        const std::size_t first = until_wrap(addr, count);
        std::memcpy(at(addr), src, first);
        std::memcpy(m_bytes->data(), src + first, count - first);
    }

    /// Copies the @p count bytes from address @p addr on to @p dst.
    void get(std::uint64_t addr, std::byte* dst, std::size_t count) noexcept
    {
        // As in put(): @p dst may be null.
        if(count == 0)
        {
            return;
        }
        const std::size_t first = until_wrap(addr, count);
        std::memcpy(dst, at(addr), first);
        std::memcpy(dst + first, m_bytes->data(), count - first);
    }

    /// Whether the window holds a snapshot.
    bool                                            is_set = false;
    std::array<std::uint64_t, k_snapshot_reg_count> regs{};
    std::uint32_t                                   stack_size = 0;
    /// Words of the last stack that @ref at() holds.
    word_range words;

private:
    [[nodiscard]] static std::size_t until_wrap(std::uint64_t addr,
                                                std::size_t   count) noexcept
    {
        const std::size_t offset = addr & (k_snapshot_window_bytes - 1);
        return std::min<std::size_t>(count, k_snapshot_window_bytes - offset);
    }

    std::unique_ptr<buffer> m_bytes;
};

/**
 * @brief Encodes snapshots into the smallest of the three records.
 *
 * Allocates nothing per snapshot. The returned body points into the encoder and is valid
 * until the next encode().
 */
class snapshot_encoder
{
public:
    /// One encoded record.
    struct result
    {
        record_type                type = record_type::invalid;
        std::span<const std::byte> body;
    };

    /// @param previous The thread's window; becomes @p now.
    [[nodiscard]] result encode(snapshot_window& previous, std::uint32_t tid,
                                const snapshot& now) noexcept
    {
        const auto addr = now.stack_base_addr;
        // std::byte may alias any object.
        const auto*       stack = reinterpret_cast<const std::byte*>(now.stack);
        const word_range  words{ addr, now.stack_size };
        const std::size_t edge_bytes  = now.stack_size - (words.end - words.begin);
        const auto        known_begin = std::max(words.begin, previous.words.begin);
        const auto        known_end   = std::min(words.end, previous.words.end);

        if(!previous.is_set || known_begin >= known_end)
        {
            return encode_full(previous, tid, now, words);
        }

        begin_body(now, tid);
        put(now.stack_size);
        std::uint32_t reg_mask = 0;
        for(std::size_t i = 0; i < now.regs.size(); ++i)
        {
            reg_mask |= (now.regs[i] != previous.regs[i] ? 1U : 0U) << i;
        }
        put(reg_mask);
        for(std::uint32_t left = reg_mask; left != 0; left &= left - 1)
        {
            put(now.regs[static_cast<std::size_t>(std::countr_zero(left))]);
        }
        put_bytes(stack, words.begin - addr);
        put_bytes(stack + (words.end - addr), addr + now.stack_size - words.end);

        m_run_header  = nullptr;
        m_run_end     = 0;
        m_words_begin = words.begin;
        m_stack       = stack;
        m_stack_addr  = addr;
        add_words(previous, words.begin, known_begin);
        compare_words(previous, known_begin, known_end);
        add_words(previous, known_end, words.end);
        close_run();

        const bool is_repeat = reg_mask == 0 && m_run_header == nullptr &&
                               edge_bytes == 0 && now.stack_size == previous.stack_size;
        remember(previous, now, words);
        if(is_repeat)
        {
            return { .type = record_type::snapshot_repeat,
                     .body = { m_body.data(), k_repeat_body_bytes } };
        }
        const std::size_t size = body_size();
        if(size >= k_full_prefix_bytes + now.stack_size)
        {
            return encode_full(previous, tid, now, words);
        }
        return { .type = record_type::snapshot_delta, .body = { m_body.data(), size } };
    }

    /// Body size of a repeat record.
    static constexpr std::size_t k_repeat_body_bytes = 20;
    /// Body size of a full record without its stack.
    static constexpr std::size_t k_full_prefix_bytes =
        24 + (k_snapshot_reg_count * sizeof(std::uint64_t));

private:
    static constexpr std::size_t k_word       = word_range::k_word;
    static constexpr std::size_t k_block      = 64;
    static constexpr std::size_t k_chunk      = 1024;
    static constexpr std::size_t k_run_header = 4;

    result encode_full(snapshot_window& previous, std::uint32_t tid, const snapshot& now,
                       word_range words) noexcept
    {
        // std::byte may alias any object.
        const auto* stack = reinterpret_cast<const std::byte*>(now.stack);
        begin_body(now, tid);
        put(now.stack_size);
        // std::byte may alias any object.
        put_bytes(reinterpret_cast<const std::byte*>(now.regs.data()),
                  sizeof(now.regs[0]) * now.regs.size());
        put_bytes(stack, now.stack_size);
        previous.put(words.begin, stack + (words.begin - now.stack_base_addr),
                     words.end - words.begin);
        remember(previous, now, words);
        return { .type = record_type::snapshot_full,
                 .body = { m_body.data(), body_size() } };
    }

    static void remember(snapshot_window& window, const snapshot& now,
                         word_range words) noexcept
    {
        window.is_set     = true;
        window.regs       = now.regs;
        window.stack_size = now.stack_size;
        window.words      = words;
    }

    void begin_body(const snapshot& now, std::uint32_t tid) noexcept
    {
        m_cursor = m_body.data();
        put(now.timestamp_ns);
        put(now.cpu_time_ns);
        put(tid);
    }

    [[nodiscard]] std::size_t body_size() const noexcept
    {
        return static_cast<std::size_t>(m_cursor - m_body.data());
    }

    template <typename T>
    void put(T value) noexcept
    {
        std::memcpy(m_cursor, &value, sizeof(T));
        m_cursor += sizeof(T);
    }

    void put_bytes(const std::byte* src, std::size_t count) noexcept
    {
        std::memcpy(m_cursor, src, count);
        m_cursor += count;
    }

    // Appends the words [begin, end) to the current run, or starts a new one.
    void add_words(snapshot_window& window, std::uint64_t begin,
                   std::uint64_t end) noexcept
    {
        if(begin >= end)
        {
            return;
        }
        if(m_run_header == nullptr || begin != m_run_end)
        {
            close_run();
            m_run_header = m_cursor;
            m_run_begin  = begin;
            m_cursor += k_run_header;
        }
        put_bytes(stack_at(begin), end - begin);
        window.put(begin, stack_at(begin), end - begin);
        m_run_end = end;
    }

    void close_run() noexcept
    {
        if(m_run_header == nullptr)
        {
            return;
        }
        const std::array<std::uint16_t, 2> header{
            static_cast<std::uint16_t>((m_run_begin - m_words_begin) / k_word),
            static_cast<std::uint16_t>((m_run_end - m_run_begin) / k_word)
        };
        std::memcpy(m_run_header, header.data(), k_run_header);
    }

    void compare_words(snapshot_window& window, std::uint64_t begin,
                       std::uint64_t end) noexcept
    {
        std::uint64_t addr = begin;
        while(addr < end)
        {
            // Most of a deep stack does not change between two samples, and memcmp()
            // passes it faster than the blocks do. Aligned chunks, like aligned blocks,
            // never cross the end of the window's buffer.
            if(addr % k_chunk == 0 && end - addr >= k_chunk &&
               std::memcmp(window.at(addr), stack_at(addr), k_chunk) == 0)
            {
                addr += k_chunk;
                continue;
            }
            // Aligned blocks never cross the end of the window's buffer.
            if(addr % k_block == 0 && end - addr >= k_block)
            {
                if(is_same_block(window.at(addr), stack_at(addr)))
                {
                    addr += k_block;
                    continue;
                }
                for(const auto block_end = addr + k_block; addr < block_end;
                    addr += k_word)
                {
                    compare_word(window, addr);
                }
                continue;
            }
            compare_word(window, addr);
            addr += k_word;
        }
    }

    void compare_word(snapshot_window& window, std::uint64_t addr) noexcept
    {
        if(std::memcmp(window.at(addr), stack_at(addr), k_word) != 0)
        {
            add_words(window, addr, addr + k_word);
        }
    }

    [[nodiscard]] const std::byte* stack_at(std::uint64_t addr) const noexcept
    {
        return m_stack + (addr - m_stack_addr);
    }

    [[nodiscard]] static bool is_same_block(const std::byte* lhs,
                                            const std::byte* rhs) noexcept
    {
        std::array<std::uint64_t, k_block / k_word> left;
        std::array<std::uint64_t, k_block / k_word> right;
        std::memcpy(left.data(), lhs, k_block);
        std::memcpy(right.data(), rhs, k_block);
        std::uint64_t difference = 0;
        for(std::size_t i = 0; i < left.size(); ++i)
        {
            difference |= left[i] ^ right[i];
        }
        return difference == 0;
    }

    // Worst case of a delta: every second word changed, so 12 bytes per 16 bytes of
    // stack; or all of them in one run. Then the full record, which is smaller, is used.
    static constexpr std::size_t k_body_capacity =
        k_full_prefix_bytes + (2 * std::size_t{ k_snapshot_stack_bytes });

    std::array<std::byte, k_body_capacity> m_body;
    std::byte*                             m_cursor      = nullptr;
    std::byte*                             m_run_header  = nullptr;
    std::uint64_t                          m_run_begin   = 0;
    std::uint64_t                          m_run_end     = 0;
    std::uint64_t                          m_words_begin = 0;
    const std::byte*                       m_stack       = nullptr;
    std::uint64_t                          m_stack_addr  = 0;
};

}  // namespace rocprofsys::services::callstack
