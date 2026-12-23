// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file perf_regs.hpp
 * @brief Which x86_64 registers a snapshot holds, and where.
 *
 * The registers are numbered as in <asm/perf_regs.h>. The signal handler copies them
 * from its ucontext into a packed array, in the order of these numbers.
 */

#include <bit>
#include <cstdint>

#include <asm/perf_regs.h>

namespace rocprofsys::services::callstack
{

/**
 * @brief The registers of a snapshot: all GPRs, RIP and FLAGS.
 *
 * The packed array holds them in the order of their bits, the lowest first.
 */
inline constexpr std::uint64_t k_perf_dwarf_regs_mask_x86_64 =
    (1ULL << PERF_REG_X86_AX) | (1ULL << PERF_REG_X86_BX) | (1ULL << PERF_REG_X86_CX) |
    (1ULL << PERF_REG_X86_DX) | (1ULL << PERF_REG_X86_SI) | (1ULL << PERF_REG_X86_DI) |
    (1ULL << PERF_REG_X86_BP) | (1ULL << PERF_REG_X86_SP) | (1ULL << PERF_REG_X86_IP) |
    (1ULL << PERF_REG_X86_FLAGS) | (1ULL << PERF_REG_X86_R8) | (1ULL << PERF_REG_X86_R9) |
    (1ULL << PERF_REG_X86_R10) | (1ULL << PERF_REG_X86_R11) | (1ULL << PERF_REG_X86_R12) |
    (1ULL << PERF_REG_X86_R13) | (1ULL << PERF_REG_X86_R14) | (1ULL << PERF_REG_X86_R15);

/** @brief Number of registers in a snapshot: the slots of the packed array. */
inline constexpr std::uint32_t k_perf_dwarf_n_regs_x86_64 =
    static_cast<std::uint32_t>(std::popcount(k_perf_dwarf_regs_mask_x86_64));

/** @brief Index of a PERF_REG_X86_* register in the packed snapshot array. */
constexpr std::uint32_t
perf_slot_of(unsigned reg) noexcept
{
    return static_cast<std::uint32_t>(
        std::popcount(k_perf_dwarf_regs_mask_x86_64 & ((1ULL << reg) - 1)));
}

/** @brief Slots of RIP and RSP in the packed array. */
inline constexpr std::uint32_t k_perf_slot_rip = perf_slot_of(PERF_REG_X86_IP);
inline constexpr std::uint32_t k_perf_slot_rsp = perf_slot_of(PERF_REG_X86_SP);

inline constexpr std::uint32_t k_expected_slot_rip  = 8;
inline constexpr std::uint32_t k_expected_reg_count = 18;

static_assert(k_perf_slot_rip == k_expected_slot_rip,
              "the slot of RIP is part of the stream format");
static_assert(k_perf_dwarf_n_regs_x86_64 == k_expected_reg_count,
              "the number of registers is part of the stream format");

}  // namespace rocprofsys::services::callstack
