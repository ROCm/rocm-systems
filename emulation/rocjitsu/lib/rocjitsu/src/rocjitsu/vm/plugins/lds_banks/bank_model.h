// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file bank_model.h
/// @brief LDS bank-conflict cost of one DS instruction issue on gfx950 and gfx1250.
///
/// @details docs/plugins.md, "LDS Banks Plugin", describes the model and the
/// measurements it follows.

#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace rocjitsu::plugins::lds_banks {

enum class Target : uint8_t { Gfx950, Gfx1250 };

/// @brief Class of a DS atomic's decoded operation; its phases depend on the class.
enum class AtomicKind : uint8_t { None, Integer, CompareSwap, Float, PackedHalf };

struct DsIssue {
  std::string_view mnemonic;
  bool is_load = true;
  AtomicKind atomic = AtomicKind::None;
  uint32_t wave_size = 64;
  /// Lanes whose access to the first address set reaches LDS.
  uint64_t lane_mask = 0;
  /// Lanes whose access to the second address set reaches LDS.
  uint64_t secondary_lane_mask = 0;
  /// Bytes each lane requests through one address set.
  uint32_t bytes_per_lane = 0;
  std::span<const uint64_t> addresses;
  /// Second address set of a dual-address instruction; empty otherwise.
  std::span<const uint64_t> secondary_addresses;
  /// Bytes of each active lane's request that the LDS transfers within the
  /// workgroup's allocation, per address set; empty when every active lane
  /// transfers its whole request.
  std::span<const uint32_t> retained_bytes;
  std::span<const uint32_t> secondary_retained_bytes;
};

/// @brief Lanes that collide in one bank, in the phase with the most extra cycles.
struct ConflictExample {
  static constexpr int kMaxLanes = 8;
  uint32_t extra_cycles = 0;
  uint32_t phase = 0;
  uint32_t residue = 0; ///< Bank: dword address modulo the opcode's conflict period.
  uint32_t lane_count = 0;
  uint8_t lanes[kMaxLanes] = {};
  uint64_t addresses[kMaxLanes] = {};
};

class IssueCost {
public:
  uint32_t extra_cycles() const { return cycles - ideal_cycles; }

  uint32_t cycles = 0;
  uint32_t ideal_cycles = 0;
  uint32_t phases = 0;
  /// @brief No measurement covers the opcode, or the request's size and
  ///        alignment; the cost follows the closest measured request.
  bool inferred = false;
  /// @brief gfx950 only: some lane's address is not a multiple of its request
  ///        size, or of 4 for a 96-bit request. The gfx950 table was measured on
  ///        aligned requests.
  bool misaligned = false;
  /// @brief Atomic with several lanes on one dword. They serialize, a cost
  ///        the model omits.
  bool unmodelled = false;
  ConflictExample example;
};

IssueCost issue_cost(Target target, const DsIssue &issue);

} // namespace rocjitsu::plugins::lds_banks
