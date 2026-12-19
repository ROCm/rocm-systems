// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/gfx9/atom_bios.h"
#include "rocjitsu/vm/amdgpu/pci/gfx9/discovery_profile.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_generation_registry.h"

namespace rocjitsu {

[[nodiscard]] IpDiscoverySpec gfx942_discovery_spec(const GpuDiscoveryTopology &topology);

std::vector<std::byte> gfx942_boot_image();
inline constexpr auto kGfx942BootFirmware = boot_firmware(gfx942_boot_image);

inline constexpr IpBlockVersion kGc943Ip{IpHardwareId::Gc, 9, 4, 3};
inline constexpr IpBlockVersion kAtHub180Ip{IpHardwareId::AtHub, 1, 8, 0};
inline constexpr IpBlockVersion kSdma442Ip{IpHardwareId::Sdma0, 4, 4, 2};

inline constexpr IpBlockVersion kSmuIo1303Ip{IpHardwareId::SmuIo, 13, 0, 3};

inline constexpr uint32_t kGfx942TargetVersions[] = {90402};
inline constexpr GpuGenerationDescriptor kGfx942Generation = {
    .id = "gfx942",
    .gfx_target_versions = kGfx942TargetVersions,
    .discovery_factory = &gfx942_discovery_spec,
    .topology_defaults = gfx9_topology(10, 64),
    .pcie = {.max_link_speed = 5, .max_link_width = 16}};

} // namespace rocjitsu
