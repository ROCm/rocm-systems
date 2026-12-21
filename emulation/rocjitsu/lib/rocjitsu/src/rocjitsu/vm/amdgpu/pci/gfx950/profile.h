// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/gfx9/atom_bios.h"
#include "rocjitsu/vm/amdgpu/pci/gfx9/discovery_profile.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_generation_registry.h"

namespace rocjitsu {

[[nodiscard]] IpDiscoverySpec gfx950_discovery_spec(const GpuDiscoveryTopology &topology);

std::vector<std::byte> gfx950_boot_image();
inline constexpr auto kGfx950BootFirmware = boot_firmware(gfx950_boot_image);

inline constexpr IpBlockVersion kGc950Ip{IpHardwareId::Gc, 9, 5, 0};
inline constexpr IpBlockVersion kAtHub210Ip{IpHardwareId::AtHub, 2, 1, 0};
inline constexpr IpBlockVersion kSdma445Ip{IpHardwareId::Sdma0, 4, 4, 5};

inline constexpr uint32_t kGfx950TargetVersions[] = {90500};
inline constexpr GpuGenerationDescriptor kGfx950Generation = {
    .id = "gfx950",
    .gfx_target_versions = kGfx950TargetVersions,
    .discovery_factory = &gfx950_discovery_spec,
    .topology_defaults = gfx9_topology(9, 160),
    .pcie = {.max_link_speed = 5, .max_link_width = 16}};

} // namespace rocjitsu
