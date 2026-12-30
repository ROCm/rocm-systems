// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file ip_discovery_profile.h
/// @brief The blocks a simulated GPU reports to a guest driver.
///
/// @details One place decides what the device says it contains, because two
/// places would eventually disagree: the device publishes this table into its
/// own memory, and the offline tool writes the same bytes to a file for a guest
/// booted with `amdgpu.discovery=2`. A guest that sees different hardware
/// depending on which path delivered the table would be worse than either.

#pragma once

#include "rocjitsu/vm/amdgpu/pci/ip_discovery.h"

#include <cstdint>

namespace rocjitsu {

/// @brief How much of the part the discovery table advertises.
///
/// @details GC instances form the driver's XCC mask. GC 12.1 derives two
/// SDMA engines per XCC. gfx942 and gfx950 publish each SDMA instance.
class GpuDiscoveryTopology {
public:
  /// @brief PCI currently exposes one XCC per GPU, independently of the
  /// number of compute dies used by the functional execution model.
  uint8_t graphics_instances = 0;
  uint32_t shader_engines = 0;
  uint32_t shader_arrays_per_engine = 0;
  uint32_t compute_units_per_shader_array = 0;
  uint32_t wavefront_size = 0;
  uint32_t max_waves_per_simd = 0;
  uint32_t max_scratch_slots_per_cu = 0;
  uint32_t lds_size_kb = 0;
  uint32_t l1_size_kb = 0;
  uint32_t l2_size_kb = 0;

  [[nodiscard]] GraphicsDiscoveryInfo graphics_info() const;
};

} // namespace rocjitsu
