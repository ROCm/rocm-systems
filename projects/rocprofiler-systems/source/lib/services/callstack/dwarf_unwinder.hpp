// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file dwarf_unwinder.hpp
 * @brief Unwinds a copy of a thread's registers and stack with elfutils libdwfl.
 *
 *   1. dwfl_report_elf, one call per module that was loaded at the snapshot's time,
 *      gives libdwfl the modules and their unwind tables. The Dwfl is rebuilt when that
 *      set of modules changes.
 *   2. dwfl_attach_state with Dwfl_Thread_Callbacks gives it the registers and the
 *      stack of the snapshot.
 *   3. dwfl_getthread_frames walks the frames, dwfl_frame_pc gives each address.
 *
 * @note x86_64 only.
 */

#include "services/callstack/machine_snapshot.hpp"
#include "services/callstack/module_map.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace rocprofsys::services::callstack
{

/**
 * @brief Offset of the 8-byte word at @p addr inside the snapshot stack.
 *
 * Overflow-safe: an address near the top of the address space, below the
 * snapshot base, or a word that would run past the end yields nullopt.
 */
[[nodiscard]] constexpr std::optional<std::uint64_t>
snapshot_word_offset(const machine_snapshot& snap, std::uint64_t addr) noexcept
{
    constexpr std::uint64_t k_word = sizeof(std::uint64_t);
    const std::uint64_t     size   = snap.stack.size();
    if(size < k_word || addr < snap.stack_addr)
    {
        return std::nullopt;
    }
    const std::uint64_t offset = addr - snap.stack_addr;
    if(offset > size - k_word)
    {
        return std::nullopt;
    }
    return offset;
}

/**
 * @brief RAII wrapper around a libdwfl session for the modules of a recorded
 *        process.
 *
 * The thread state is attached once per session and reused: each unwind() call points it
 * at the caller's snapshot.
 *
 * Not thread-safe: each thread that needs to unwind must own its own
 * instance.
 */
class dwarf_unwinder
{
public:
    /**
     * @brief Construct an unwinder.
     *
     * Reads nothing from this process: the modules come from @p modules at the time given
     * to set_time(), the stack only from the snapshot, and instruction bytes from the
     * modules' files. A read outside the snapshot's stack fails and ends the stack.
     *
     * @param modules Must outlive the unwinder.
     */
    explicit dwarf_unwinder(const module_map& modules) noexcept;

    /** @brief The time of the snapshots unwound next. */
    void set_time(std::uint64_t timestamp_ns) noexcept;

    ~dwarf_unwinder();

    dwarf_unwinder(const dwarf_unwinder&)            = delete;
    dwarf_unwinder& operator=(const dwarf_unwinder&) = delete;
    dwarf_unwinder(dwarf_unwinder&&)                 = delete;
    dwarf_unwinder& operator=(dwarf_unwinder&&)      = delete;

    /**
     * @brief Unwind from @p snap.
     *
     * Writes IPs to @p out, the innermost first, until it is full.
     *
     * @param snap Registers and stack bytes of the thread.
     * @param out  Destination buffer.
     * @return Number of frames written. Zero on any failure.
     */
    [[nodiscard]] std::size_t unwind(const machine_snapshot&  snap,
                                     std::span<std::uint64_t> out) noexcept;

private:
    class impl;
    std::unique_ptr<impl> m_impl;
};

}  // namespace rocprofsys::services::callstack
