// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace rocjitsu {

/// The longest kernel function, in 32-bit words, that analyze_named_barriers() examines.
inline constexpr size_t kMaxNamedBarrierCodeWords = 1024;
/// The most waves per workgroup that analyze_named_barriers() examines.
inline constexpr unsigned kMaxNamedBarrierWaves = 16;
/// Named barrier IDs run from 1 to this value.
inline constexpr unsigned kMaxNamedBarrierId = 16;

/// @brief A barrier instruction of one wave of a workgroup.
struct NamedBarrierSite {
  /// The wave's index within its workgroup.
  unsigned wave;
  /// The instruction's address.
  uint64_t pc;
  /// The named barrier the instruction signals, leaves or waits on.
  unsigned barrier;
  bool operator==(const NamedBarrierSite &) const = default;
};

/// @brief The releases that each named wait of a dispatch requires in every legal wave
/// schedule.
/// @details Every workgroup of the dispatch shares the plan; wave indices are relative to the
/// workgroup. A wave's accesses that complete before a required release are ordered before the
/// wait. A wait with no required release from a wave acquires nothing from it, even when that
/// wave's signal completed the round that released the wait in this run.
struct NamedBarrierPlan {
  /// @brief One named S_BARRIER_WAIT and the releases it requires.
  struct Wait {
    NamedBarrierSite site;
    /// For each other wave the wait depends on, that wave's last S_BARRIER_SIGNAL or
    /// S_BARRIER_LEAVE that must execute before the wait can pass.
    std::vector<NamedBarrierSite> releases;
  };
  /// Every named wait on the analyzed paths, each listed once.
  std::vector<Wait> waits;
};

/// @brief Analyze the named barriers of a gfx1250 kernel across every legal wave schedule.
/// @details Decodes @p words, the kernel function loaded at @p entry, and follows each of
/// @p waves wave32 waves of a full one-dimensional workgroup from entry to S_ENDPGM. Branches
/// are resolved from each wave's workitem IDs and the immutable @p kernarg words. A branch on
/// other state is accepted only when both sides execute the same barrier instructions.
/// @p allocated is the number of named barriers allocated to the workgroup.
/// @returns Null when the kernel loops, uses an unsupported instruction or barrier pattern,
/// reads a named barrier's signal count, or exceeds an analysis bound. Such a dispatch keeps
/// the ordering of the rounds it executes.
std::shared_ptr<const NamedBarrierPlan> analyze_named_barriers(std::span<const uint32_t> words,
                                                               uint64_t entry, unsigned waves,
                                                               unsigned allocated,
                                                               std::span<const std::byte> kernarg);
} // namespace rocjitsu
