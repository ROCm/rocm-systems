// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/ip_discovery_profile.h"

namespace rocjitsu {
constexpr GpuDiscoveryTopology gfx9_topology(uint32_t compute_units_per_shader_array,
                                             uint32_t lds_kb) {
  return {.graphics_instances = 1,
          .shader_engines = 4,
          .shader_arrays_per_engine = 1,
          .compute_units_per_shader_array = compute_units_per_shader_array,
          .wavefront_size = 64,
          .max_waves_per_simd = 8,
          .max_scratch_slots_per_cu = 32,
          .lds_size_kb = lds_kb,
          .l1_size_kb = 32,
          .l2_size_kb = 4096};
}

IpDiscoverySpec gfx9_discovery_spec(const GpuDiscoveryTopology &topology, IpBlockVersion gc,
                                    IpBlockVersion at_hub, IpBlockVersion sdma, uint8_t mp_revision,
                                    uint8_t io_revision);

} // namespace rocjitsu
