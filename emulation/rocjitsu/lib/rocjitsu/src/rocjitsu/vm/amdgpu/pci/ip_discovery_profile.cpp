// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/ip_discovery_profile.h"

namespace rocjitsu {

GraphicsDiscoveryInfo GpuDiscoveryTopology::graphics_info() const {
  return {
      .shader_engines = shader_engines,
      .compute_units_per_shader_array = compute_units_per_shader_array,
      .shader_arrays_per_engine = shader_arrays_per_engine,
      // One compatibility backend and shader complex per advertised array is
      // sufficient for compute and keeps the two driver divisors coherent.
      .render_backends_per_engine = shader_arrays_per_engine,
      .texture_channel_caches = 1,
      .wavefront_size = wavefront_size,
      .max_waves_per_simd = max_waves_per_simd,
      .max_scratch_slots_per_cu = max_scratch_slots_per_cu,
      .lds_size_kb = lds_size_kb,
      .shader_complexes_per_engine = shader_arrays_per_engine,
      .packers_per_shader_complex = 1,
  };
}

} // namespace rocjitsu
