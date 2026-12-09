// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/isa_family.h"

namespace rocjitsu::consan {

// Use the same exact guest encoding during preparation and artifact verification.
inline bool is_transfer_drain(IsaFamily arch, uint32_t word) {
  if (arch == IsaFamily::Cdna5)
    return word == cdna5::build_sopp(cdna5::kSWaitAsynccntSopp)[0];
  static_assert(cdna3::build_sopp(cdna3::kSWaitcntSopp) == cdna4::build_sopp(cdna4::kSWaitcntSopp));
  return (arch == IsaFamily::Cdna3 || arch == IsaFamily::Cdna4) &&
         (word & 0xffff0000u) == cdna4::build_sopp(cdna4::kSWaitcntSopp)[0] &&
         amdgpu::decode_gfx9_waitcnt(word).vmcnt == 0;
}

} // namespace rocjitsu::consan
