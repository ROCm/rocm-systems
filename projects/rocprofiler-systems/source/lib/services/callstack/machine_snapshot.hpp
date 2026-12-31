// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file machine_snapshot.hpp
 * @brief Interrupted-thread state that dwarf_unwinder unwinds.
 */

#include <cstddef>
#include <cstdint>
#include <span>

namespace rocprofsys::services::callstack
{

/**
 * @brief Registers and a bounded copy of the user stack of one sample.
 *
 * Every field is a non-owning view into caller-owned buffers, valid only for the
 * duration of the unwind() call.
 */
struct machine_snapshot
{
    /** Register snapshot, packed in PERF_REG_X86_* slot order. */
    const std::uint64_t* regs = nullptr;
    /** Address of stack[0] in the sampled thread's VAS. */
    std::uint64_t stack_addr = 0;
    /** Bounded copy of the user stack starting at stack_addr. */
    std::span<const std::byte> stack;
};

}  // namespace rocprofsys::services::callstack
