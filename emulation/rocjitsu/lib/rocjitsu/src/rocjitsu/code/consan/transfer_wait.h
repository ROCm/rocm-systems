// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/consan/contract.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/isa_family.h"

namespace rocjitsu::consan {

inline bool valid_tensor_groups(uint8_t d0, uint8_t d1, uint8_t d2, uint8_t d3,
                                uint32_t declared_sgprs) {
  const auto ordinary = [declared_sgprs](uint8_t base, unsigned size) {
    return base + size <= 106u && base + size <= declared_sgprs;
  };
  // CDNA5 ISA 10.11.1 requires VADDR2 and VADDR3 to use the same form.
  const bool short_form = d2 == amdgpu::kModernNullSelector && d3 == amdgpu::kModernNullSelector;
  return ordinary(d0, 4) && ordinary(d1, 8) && (short_form || (ordinary(d2, 4) && ordinary(d3, 4)));
}

inline std::array<uint32_t, 3> tensor_issue(AccessOrigin origin, uint8_t d0, uint8_t d1, uint8_t d2,
                                            uint8_t d3) {
  constexpr uint8_t null = amdgpu::kModernNullSelector;
  return cdna5::build_vimage(origin == AccessOrigin::TensorFromLds
                                 ? cdna5::kTensorStoreFromLdsVimage
                                 : cdna5::kTensorLoadToLdsVimage,
                             {.dim = 1,
                              .dmask = 1,
                              .vaddr4 = null,
                              .vaddr0 = d0,
                              .vaddr1 = d1,
                              .vaddr2 = d2,
                              .vaddr3 = d3});
}

// Use the same exact guest encoding during preparation and artifact verification.
inline bool is_transfer_drain(IsaFamily arch, uint32_t word, AccessOrigin origin) {
  if (is_tensor_transfer(origin)) {
    return arch == IsaFamily::Cdna5 && word == cdna5::build_sopp(cdna5::kSWaitTensorcntSopp)[0];
  }
  if (is_async_transfer(origin)) {
    return arch == IsaFamily::Cdna5 && word == cdna5::build_sopp(cdna5::kSWaitAsynccntSopp)[0];
  }
  static_assert(cdna3::build_sopp(cdna3::kSWaitcntSopp) == cdna4::build_sopp(cdna4::kSWaitcntSopp));
  return origin == AccessOrigin::DirectToLds &&
         (arch == IsaFamily::Cdna3 || arch == IsaFamily::Cdna4) &&
         (word & 0xffff0000u) == cdna4::build_sopp(cdna4::kSWaitcntSopp)[0] &&
         amdgpu::decode_gfx9_waitcnt(word).vmcnt == 0;
}

} // namespace rocjitsu::consan
