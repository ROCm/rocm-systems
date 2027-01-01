// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_ISA_AMDGPU_SHARED_DIRECT_SCALAR_ACCESSES_H_
#define ROCJITSU_ISA_AMDGPU_SHARED_DIRECT_SCALAR_ACCESSES_H_

#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/encodings.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"

#include <cstdint>

namespace rocjitsu::amdgpu {

// These encoded operations name all ordinary SGPRs in their operand lists.
inline bool direct_scalar_accesses(const Instruction &inst, IsaFamily arch) {
  if (arch != IsaFamily::Cdna4 && arch != IsaFamily::Rdna3 && arch != IsaFamily::Rdna3_5 &&
      arch != IsaFamily::Rdna4 && arch != IsaFamily::Cdna5) {
    return false;
  }
  // A synthetic instruction can list every VGPR while hiding SGPRs.
  if (!inst.raw_encoding() || inst.amdgpu_operation() == Operation::Unknown) {
    return false;
  }
  if (inst.flags() & VALU) {
    // Sparse matrix operations can read a tied accumulator wider than
    // the listed VGPR result. Keep the detailed mixed-register check.
    if (inst.flags() & (MATRIX_OP | MATRIX_REGISTER_ACCESSES)) {
      return false;
    }
    // The remaining direct VALU families have no hidden SGPRs. READFIRSTLANE
    // names both registers and uses EXEC to select the source lane.
    return (inst.flags() & DIRECT_REGISTER_ACCESSES) ||
           inst.amdgpu_operation() == Operation::V_READFIRSTLANE_B32;
  }
  if (inst.flags() & SMEM) {
    return inst.flags() & SIMPLE_MEMORY_RESULT;
  }
  if (!(inst.flags() & SALU)) {
    return false;
  }
  // Ordinary SOP2 and SOPC instructions list all scalar operands except SCC.
  // A partial write may read the other half of its explicit destination.
  constexpr auto same_selectors = [](uint16_t sop2, uint16_t sopk, uint16_t sopc) {
    return sop2 == cdna5::encoding::kSop2 && sopk == cdna5::encoding::kSopk &&
           sopc == cdna5::encoding::kSopc;
  };
  static_assert(
      same_selectors(cdna4::encoding::kSop2, cdna4::encoding::kSopk, cdna4::encoding::kSopc));
  static_assert(
      same_selectors(rdna3::encoding::kSop2, rdna3::encoding::kSopk, rdna3::encoding::kSopc));
  static_assert(
      same_selectors(rdna3_5::encoding::kSop2, rdna3_5::encoding::kSopk, rdna3_5::encoding::kSopc));
  static_assert(
      same_selectors(rdna4::encoding::kSop2, rdna4::encoding::kSopk, rdna4::encoding::kSopc));
  const auto encoding = inst.encoding_id();
  if (encoding >= cdna5::encoding::kSop2 && encoding < cdna5::encoding::kSopk) {
    // CDNA4 also encodes a dynamic branch-stack push and exception return here.
    return !inst.writes_pc();
  }
  if (encoding == cdna5::encoding::kSopc) {
    // CDNA4 index-mode changes read and write a fieldless M0.
    return inst.amdgpu_operation() != Operation::S_SET_GPR_IDX_ON;
  }
  switch (inst.amdgpu_operation()) {
  // SIGNAL names its ID (including M0) explicitly. WAIT has an immediate ID.
  // INIT also reads M0 for the member count and needs the detailed check.
  case Operation::S_BARRIER_SIGNAL:
  case Operation::S_BARRIER_WAIT:
  case Operation::S_MOV_B32:
  case Operation::S_MOV_B64:
  case Operation::S_CMOV_B32:
  case Operation::S_CMOV_B64:
  case Operation::S_CBRANCH_SCC0:
  case Operation::S_CBRANCH_SCC1:
  case Operation::S_CBRANCH_VCCZ:
  case Operation::S_CBRANCH_VCCNZ:
  case Operation::S_CBRANCH_EXECZ:
  case Operation::S_CBRANCH_EXECNZ:
    return true;
  default:
    return false;
  }
}

} // namespace rocjitsu::amdgpu

#endif // ROCJITSU_ISA_AMDGPU_SHARED_DIRECT_SCALAR_ACCESSES_H_
