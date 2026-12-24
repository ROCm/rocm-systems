// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file captured_stack.hpp
 * @brief Registers and stack of the calling function, as a snapshot. x86_64 only.
 */

#include "services/callstack/machine_snapshot.hpp"
#include "services/callstack/perf_regs.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <asm/perf_regs.h>
#include <pthread.h>
#include <sys/ucontext.h>

namespace rocprofsys::services::callstack
{

/** @brief A copy of a thread's registers and stack that owns its memory. */
struct captured_stack
{
    /** Registers, packed in the slot order of perf_regs.hpp. */
    std::array<std::uint64_t, k_perf_dwarf_n_regs_x86_64> regs{};
    /** Address of stack[0]. */
    std::uint64_t          stack_addr = 0;
    std::vector<std::byte> stack;

    /** @brief What dwarf_unwinder takes. Valid as long as this object. */
    [[nodiscard]] machine_snapshot view() const noexcept
    {
        return { .regs = regs.data(), .stack_addr = stack_addr, .stack = stack };
    }
};

/**
 * @brief Copy the registers of @p context and the stack above its stack pointer.
 *
 * @p context comes from getcontext() in a function that has not returned: the snapshot
 * is that function's. getcontext() does not save every register; the others are as in
 * @p context before the call.
 *
 * @return An empty stack when the bounds of the thread's stack are unknown.
 */
[[nodiscard]] inline captured_stack
capture_stack(const ucontext_t& context)
{
    struct reg_pair
    {
        int      greg;
        unsigned perf;
    };
    constexpr std::array<reg_pair, k_perf_dwarf_n_regs_x86_64> k_regs{ {
        { .greg = REG_RAX, .perf = PERF_REG_X86_AX },
        { .greg = REG_RBX, .perf = PERF_REG_X86_BX },
        { .greg = REG_RCX, .perf = PERF_REG_X86_CX },
        { .greg = REG_RDX, .perf = PERF_REG_X86_DX },
        { .greg = REG_RSI, .perf = PERF_REG_X86_SI },
        { .greg = REG_RDI, .perf = PERF_REG_X86_DI },
        { .greg = REG_RBP, .perf = PERF_REG_X86_BP },
        { .greg = REG_RSP, .perf = PERF_REG_X86_SP },
        { .greg = REG_RIP, .perf = PERF_REG_X86_IP },
        { .greg = REG_EFL, .perf = PERF_REG_X86_FLAGS },
        { .greg = REG_R8, .perf = PERF_REG_X86_R8 },
        { .greg = REG_R9, .perf = PERF_REG_X86_R9 },
        { .greg = REG_R10, .perf = PERF_REG_X86_R10 },
        { .greg = REG_R11, .perf = PERF_REG_X86_R11 },
        { .greg = REG_R12, .perf = PERF_REG_X86_R12 },
        { .greg = REG_R13, .perf = PERF_REG_X86_R13 },
        { .greg = REG_R14, .perf = PERF_REG_X86_R14 },
        { .greg = REG_R15, .perf = PERF_REG_X86_R15 },
    } };
    // Enough for the frames of a test and of the test framework below it.
    constexpr std::uint64_t k_max_bytes = std::uint64_t{ 64 } * 1024;

    captured_stack captured;
    for(const auto& [greg, perf] : k_regs)
    {
        captured.regs[perf_slot_of(perf)] =
            static_cast<std::uint64_t>(context.uc_mcontext.gregs[greg]);
    }
    captured.stack_addr = captured.regs[k_perf_slot_rsp];

    pthread_attr_t attributes{};
    if(pthread_getattr_np(pthread_self(), &attributes) != 0)
    {
        return captured;
    }
    void*       stack_begin = nullptr;
    std::size_t stack_bytes = 0;
    const int   failed = pthread_attr_getstack(&attributes, &stack_begin, &stack_bytes);
    pthread_attr_destroy(&attributes);
    // A pointer holds an address of 64 bits on x86_64, so the number is the address.
    const auto end = reinterpret_cast<std::uint64_t>(stack_begin) + stack_bytes;
    if(failed != 0 || captured.stack_addr >= end)
    {
        return captured;
    }
    captured.stack.resize(std::min(k_max_bytes, end - captured.stack_addr));
    // The register holds the address of the thread's live stack.
    std::memcpy(captured.stack.data(), reinterpret_cast<const void*>(captured.stack_addr),
                captured.stack.size());
    return captured;
}

}  // namespace rocprofsys::services::callstack
