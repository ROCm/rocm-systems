// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_vm_config.h"

namespace rocjitsu::amdgpu {

constexpr GfxVmConfig page_table(GfxVirtualAddressWidth va, GfxPhysicalAddressWidth pa) {
  return {.virtual_address_width = va,
          .physical_address_width = pa,
          .is_leaf = [](uint32_t, uint64_t entry) { return (entry & (uint64_t{1} << 63)) != 0; },
          .mtype_shift = 54,
          .mtypes = {GfxPteMtype::NC, GfxPteMtype::CC, GfxPteMtype::RW, GfxPteMtype::UC},
          .gart_requires_system = true,
          .allows_snooped_peer = false};
}
inline constexpr auto kGc120PageTable =
    page_table(GfxVirtualAddressWidth::Bits48, GfxPhysicalAddressWidth::Bits48);
inline constexpr auto kGc121PageTable =
    page_table(GfxVirtualAddressWidth::Bits57, GfxPhysicalAddressWidth::Bits52);

} // namespace rocjitsu::amdgpu
