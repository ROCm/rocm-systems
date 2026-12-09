// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/generated/shared/operations.h"
#include "rocjitsu/vm/amdgpu/named_barrier_plan.h"

namespace rocjitsu {

struct NamedBarrierAction {
  amdgpu::Operation op;
  int id;
  unsigned count;
  uint64_t pc;
  bool operator==(const NamedBarrierAction &) const = default;
};
using NamedBarrierPath = std::vector<NamedBarrierAction>;

// Paths start at dispatch entry. Resolves WAIT and LEAVE to the wave's joined ID in place.
std::shared_ptr<const NamedBarrierPlan>
analyze_named_barrier_protocol(std::span<NamedBarrierPath> paths, unsigned allocated);

} // namespace rocjitsu
