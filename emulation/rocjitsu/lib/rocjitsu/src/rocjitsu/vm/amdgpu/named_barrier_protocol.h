// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/generated/shared/operations.h"
#include "rocjitsu/vm/amdgpu/named_barrier_plan.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace rocjitsu {

/// @brief One barrier instruction on a wave's path.
struct NamedBarrierAction {
  /// S_BARRIER_INIT, S_BARRIER_JOIN, S_BARRIER_SIGNAL, S_BARRIER_WAIT or S_BARRIER_LEAVE.
  amdgpu::Operation op;
  /// The barrier operand: a named barrier ID, or -1 for the workgroup barrier. The analysis
  /// replaces the operand of a named WAIT or LEAVE with the barrier the wave has joined.
  int id;
  /// The member count INIT or SIGNAL assigns, or zero to keep the current one.
  unsigned count;
  /// The instruction's address.
  uint64_t pc;
  bool operator==(const NamedBarrierAction &) const = default;
};

/// The barrier instructions one wave executes from dispatch entry to S_ENDPGM.
using NamedBarrierPath = std::vector<NamedBarrierAction>;

/// @brief Derive the releases each named wait requires from every wave's barrier path.
/// @details The paths must divide into the same number of intervals, each ending at a full
/// workgroup rendezvous: a workgroup S_BARRIER_SIGNAL immediately followed by its
/// S_BARRIER_WAIT. Resolves each named WAIT and LEAVE in @p paths to the joined barrier.
/// @p allocated is the number of named barriers allocated to the workgroup.
/// @returns Null when the paths are unsupported or a bound is reached.
std::shared_ptr<const NamedBarrierPlan>
analyze_named_barrier_protocol(std::span<NamedBarrierPath> paths, unsigned allocated);

} // namespace rocjitsu
