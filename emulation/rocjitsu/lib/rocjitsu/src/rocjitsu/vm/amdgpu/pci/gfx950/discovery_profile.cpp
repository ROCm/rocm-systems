// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/gfx9/atom_bios.h"
#include "rocjitsu/vm/amdgpu/pci/gfx950/profile.h"

namespace rocjitsu {

IpDiscoverySpec gfx950_discovery_spec(const GpuDiscoveryTopology &topology) {
  return gfx9_discovery_spec(topology, kGc950Ip, kAtHub210Ip, kSdma445Ip, 12, 5);
}

std::vector<std::byte> gfx950_boot_image() {
  return atom_image({.name = "rocjitsu-gfx950", .engine_clock = 220000, .memory_clock = 160000});
}

} // namespace rocjitsu
