// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/valu_operand_bytes.h"

namespace rocjitsu::cdna5 {

// LLVM's TransF16ToPartialVGPRWriteHazard on GFX12.5.
inline constexpr uint8_t kPartialTransValuDistance = 4;

inline uint8_t true16_destination_bytes(const Instruction &inst) {
  const auto *dst = inst.dst_operand(0);
  if (!dst || dst->size_bits() != 16 || !dst->is_vgpr()) {
    return 0;
  }
  const auto bytes = amdgpu::valu_operand_bytes(inst, *dst, 0);
  return bytes == 0x3 || bytes == 0xc ? bytes : 0;
}

} // namespace rocjitsu::cdna5
