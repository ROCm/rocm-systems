// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_vm_config.h"

namespace rocjitsu::amdgpu {

// GMC v9 uses translate-further at PDB0. Upper directories retain PDE_PTE,
// and the final level always describes a page.
constexpr bool is_leaf(uint32_t shift, uint64_t entry) {
  if (shift == 21) {
    return (entry & (uint64_t{1} << 56)) == 0;
  }
  return shift == 12 || (entry & (uint64_t{1} << 54)) != 0;
}

inline constexpr GfxVmConfig kGc9PageTable{
    .virtual_address_width = GfxVirtualAddressWidth::Bits48,
    .physical_address_width = GfxPhysicalAddressWidth::Bits48,
    .is_leaf = is_leaf,
    .mtype_shift = 57,
    .mtypes = {GfxPteMtype::NC, GfxPteMtype::RW, GfxPteMtype::CC, GfxPteMtype::UC},
    .gart_requires_system = false,
    .allows_snooped_peer = true};

} // namespace rocjitsu::amdgpu
