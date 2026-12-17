// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/gfx9/atom_bios.h"
#include "rocjitsu/vm/amdgpu/pci/gfx942/profile.h"

namespace rocjitsu {

IpDiscoverySpec gfx942_discovery_spec(const GpuDiscoveryTopology &topology) {
  auto spec = gfx9_discovery_spec(topology, kGc943Ip, kAtHub180Ip, kSdma442Ip, 6, 2);
  if (!spec.blocks.empty()) {
    spec.blocks.push_back(kSmuIo1303Ip.instance(0, {0, 0x16800, 0x16a00}));
  }
  return spec;
}

std::vector<std::byte> gfx942_boot_image() {
  return atom_image({.name = "rocjitsu-gfx942", .engine_clock = 210000, .memory_clock = 130000});
}

} // namespace rocjitsu
