// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/isa/register_set.h"

#include <cstdint>
#include <optional>

namespace rocjitsu::amdgpu {

/// Register indices are relative to the wave's architectural register bank (e.g. ACC_VGPR 4 for
/// acc4). Masks describe affected lanes and overlapping bytes. For OppositeHalfTrans,
/// byte_mask denotes the consumer half (0x3 or 0xc). The producer wrote the other half.
/// Captured instructions own their encodings. Synthetic events may carry only a PC.
struct RegisterHazardObservation {
  enum class Dependency {
    MemoryResult,
    GdsSource,
    ExportSource,
    VmSource,
    ValuSource,
    ValuResult,
    OppositeHalfTrans,
  };
  Dependency dependency;
  uint64_t producer_pc;
  uint64_t consumer_pc;
  RegisterRef reg;
  uint64_t lane_mask;
  uint8_t byte_mask;
  bool write;
  WaitCounterKind counter;
  uint32_t required_wait;
  std::optional<InstructionSnapshot> producer_instruction;
  std::optional<InstructionSnapshot> consumer_instruction;
};

} // namespace rocjitsu::amdgpu
