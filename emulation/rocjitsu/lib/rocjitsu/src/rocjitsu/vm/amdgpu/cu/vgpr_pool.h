// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/target_registry.h"

#include <cstdint>

namespace rocjitsu::amdgpu {

/// Resolve the physical device identity for profiles with or without an explicit ISA target.
inline uint32_t vgpr_pool_target_version(rj_code_target_id_t target, uint32_t device_version) {
  if (target == ROCJITSU_CODE_TARGET_INVALID) {
    return device_version;
  }
  const auto *binding = default_isa_target_registry().find_target(target);
  return binding ? binding->gfx_target_version : 0;
}

/// @brief Return the GFX11 physical VGPR pool capacity for a wave32 SIMD.
///
/// @details Exact named targets take precedence. When no target is selected,
/// the KFD packed target version identifies a known GFX11 variant. A zero
/// result means that the hardware identity is unknown or outside GFX11; callers
/// should preserve their existing unrestricted behavior in that case.
///
/// gfx1100, gfx1101, and gfx1151 have 1536 VGPRs per SIMD. Other named RDNA3
/// and RDNA3.5 variants currently use the 1024 VGPR pool.
inline uint32_t vgpr_pool_capacity_wave32(rocjitsu::IsaFamily family, rj_code_target_id_t target,
                                          uint32_t gfx_target_version) {
  const auto version = vgpr_pool_target_version(target, gfx_target_version);
  switch (family) {
  case rocjitsu::IsaFamily::Rdna3:
    switch (version) {
    case 110000: // gfx1100
    case 110001: // gfx1101
      return 1536;
    case 110002: // gfx1102
    case 110003: // gfx1103
      return 1024;
    default:
      return 0;
    }
  case rocjitsu::IsaFamily::Rdna3_5:
    switch (version) {
    case 110501: // gfx1151
      return 1536;
    case 110500: // gfx1150
    case 110502: // gfx1152
    case 110503: // gfx1153
    case 110504: // gfx1154
      return 1024;
    default:
      return 0;
    }
  default:
    return 0;
  }
}

} // namespace rocjitsu::amdgpu
