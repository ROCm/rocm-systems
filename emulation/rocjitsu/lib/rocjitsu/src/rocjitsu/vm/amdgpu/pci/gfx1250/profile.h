// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/gpu_generation_registry.h"

namespace rocjitsu {

[[nodiscard]] IpDiscoverySpec gfx1250_discovery_spec(const GpuDiscoveryTopology &topology);

inline constexpr IpBlockVersion kGc1210Ip{IpHardwareId::Gc, 12, 1, 0};
inline constexpr IpBlockVersion kAtHub410Ip{IpHardwareId::AtHub, 4, 1, 0};
inline constexpr IpBlockVersion kSdma710Ip{IpHardwareId::Sdma0, 7, 1, 0};

inline constexpr IpBlockVersion kSmuIo1508Ip{IpHardwareId::SmuIo, 15, 0, 8};
inline constexpr IpBlockVersion kMp11508Ip{IpHardwareId::Mp1, 15, 0, 8};

inline constexpr uint32_t kGfx1250TargetVersions[] = {120500};
inline constexpr GpuGenerationDescriptor kGfx1250Generation = {
    .id = "gfx1250",
    .gfx_target_versions = kGfx1250TargetVersions,
    .discovery_factory = &gfx1250_discovery_spec,
    .topology_defaults =
        {
            .graphics_instances = 1,
            .shader_engines = 2,
            .shader_arrays_per_engine = 2,
            .compute_units_per_shader_array = 8,
            .wavefront_size = 32,
            .max_waves_per_simd = 16,
            .max_scratch_slots_per_cu = 32,
            .lds_size_kb = 320,
        },
    .pcie = {.max_link_speed = 5, .max_link_width = 16}};

} // namespace rocjitsu
