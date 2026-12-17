// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/operand.h"

#include <cstdint>
#include <cstring>

namespace rocjitsu::amdgpu {

// GFX11/12 use true16 operand selection. A partial VALU destination
// also depends on the preserved half of a pending memory result.
constexpr bool has_wide_true16_dependencies(IsaFamily arch) {
  return arch == IsaFamily::Rdna3 || arch == IsaFamily::Rdna3_5 || arch == IsaFamily::Rdna4 ||
         arch == IsaFamily::Cdna5;
}

// RDNA4 packed/stochastic FP8 narrowing preserves bytes in its destination VGPR.
inline bool fp8_partial_destination(Operation op) {
  return op == Operation::V_CVT_PK_FP8_F32 || op == Operation::V_CVT_PK_BF8_F32 ||
         op == Operation::V_CVT_SR_FP8_F32 || op == Operation::V_CVT_SR_BF8_F32;
}

// VOP3 encodes the high-half select outside the decoded VGPR operand.
inline uint8_t valu_operand_bytes(const Instruction &inst, const Operand &op, int index) {
  // GFX11 and GFX12 share the VOP3 prefix and OPSEL layout.
  using rdna3::Vop3MachineInst;
  uint8_t mask = op.register_byte_mask();
  if (mask == 0xf && op.size_bits() == 16 && inst.raw_encoding() &&
      inst.size() >= static_cast<int>(sizeof(Vop3MachineInst)) &&
      (inst.encoding_id() >> 3) == (rdna3::encoding::kVop3 >> 3)) {
    Vop3MachineInst encoding;
    std::memcpy(&encoding, inst.raw_encoding(), sizeof(encoding));
    // A tied accumulator names VDST even when listed as a source.
    const int selector = &op == inst.dst_operand(0) ? 3 : index;
    mask = true16_source_byte_mask(vop3_opsel(encoding), selector);
  }
  return mask;
}

} // namespace rocjitsu::amdgpu
