// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file free_registers.h
/// @brief Free-register search over a RegisterSet of unavailable registers.
///
/// @details This is the allocation half of register selection, split from the
/// analysis half. It answers "where is a run of @p count registers none of which
/// appear in this set", and knows nothing about where the set came from: DBT and
/// DBI semantic lowerings pass a point liveness set from LivenessAnalysis, the
/// whole-kernel usage scan passes its global set, and the DBI trampoline builder
/// passes a set it assembles from callee clobbers and reserved envelope
/// registers.
///
/// The allocation *bound* is deliberately a parameter rather than a constant
/// chosen here.

#pragma once

#include "rocjitsu/isa/register_set.h"

#include "util/bit.h"
#include <bit>
#include <cassert>
#include <cstdint>
#include <optional>

namespace rocjitsu {

namespace free_register_detail {
std::optional<uint16_t> search_words(const RegisterSet &unavailable, RegClass cls, uint8_t count,
                                     size_t first, uint16_t base_alignment, uint32_t bound,
                                     uint64_t cpu_flags);
} // namespace free_register_detail

/// @brief Lowest base of @p count consecutive registers absent from @p unavailable.
///
/// @param unavailable Registers that must not be selected. Its meaning is the
///        caller's: live-at-a-point, used-anywhere, or reserved-by-the-caller.
/// @param cls Register class to search. Must be one RegisterSet models --
///        SGPR, VGPR, or ACC_VGPR. RegisterSet::intersects() answers false for
///        every other class, so searching one would report the whole space free.
/// @param count Number of consecutive registers required; must be non-zero. The
///        type is RegisterRef::width's, since the candidate run is tested as one
///        RegisterRef -- a wider run cannot be named and so cannot be searched
///        for.
/// @param search_start Lowest candidate base. Rounded up to @p base_alignment.
/// @param base_alignment Required tuple-base alignment; must be a non-zero power
///        of two. Host operands that name a register pair need an even base.
/// @param bound Exclusive upper limit: the whole run must satisfy
///        `base + count <= bound`.
/// @returns The lowest qualifying base, or nullopt when the bound leaves none.
[[nodiscard]] inline std::optional<uint16_t>
find_free_run(const RegisterSet &unavailable, RegClass cls, uint8_t count, uint16_t search_start,
              uint16_t base_alignment, uint32_t bound,
              uint64_t cpu_flags = resolve_host_cpu_flags()) {
  assert(count > 0 && "Must request at least one register");
  // util::align_up asserts this too, but only in a debug build of util. A
  // non-power-of-two would make align_up's mask arithmetic stop being a rounding.
  assert(std::has_single_bit(base_alignment) && "Register tuple alignment must be a power of two");
  // RegisterSet answers false for every class it does not model, so searching
  // one of those would find the entire space free and hand back base 0.
  assert((cls == RegClass::SGPR || cls == RegClass::VGPR || cls == RegClass::ACC_VGPR) &&
         "free-register search requires a class RegisterSet tracks");
  // The first candidate is usually free: retain that cheap inline range query.
  // Under register pressure, search whole words instead of constructing/testing
  // every candidate tuple. Keep legacy clipping for unusually wide caller bounds.
  const size_t first =
      util::align_up(static_cast<size_t>(search_start), static_cast<size_t>(base_alignment));
  if (first + count > bound) {
    return std::nullopt;
  }
  const auto words = unavailable.class_words(cls);
  const unsigned offset = first % 64;
  if (first / 64 < words.size() && count <= 64 - offset) {
    const uint64_t mask = (UINT64_MAX >> (64 - count)) << offset;
    if (!(words[first / 64] & mask)) {
      return static_cast<uint16_t>(first);
    }
  }
  return free_register_detail::search_words(unavailable, cls, count, first, base_alignment, bound,
                                            cpu_flags);
}

/// @brief Lowest single SGPR absent from @p unavailable, below @p bound.
[[nodiscard]] std::optional<uint16_t> find_free_sgpr(const RegisterSet &unavailable, uint32_t bound,
                                                     uint16_t search_start = 0,
                                                     uint64_t cpu_flags = resolve_host_cpu_flags());

/// @brief Lowest even-aligned SGPR pair absent from @p unavailable, below @p bound.
///
/// @details Even alignment is required for pair operations such as saving EXEC
/// with an s_mov_b64-style scalar move.
[[nodiscard]] std::optional<uint16_t>
find_free_sgpr_pair(const RegisterSet &unavailable, uint32_t bound, uint16_t search_start = 0,
                    uint64_t cpu_flags = resolve_host_cpu_flags());

} // namespace rocjitsu
