// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_VM_GRAPHICS_GRAPHICS_STAGE_H_
#define ROCJITSU_VM_GRAPHICS_GRAPHICS_STAGE_H_

#include <array>
#include <cstdint>
#include <memory>

namespace rocjitsu::amdgpu {

class Wavefront;
class GsRegisters;

/// Inputs and export destinations shared by the waves of a graphics stage.
class GraphicsStage {
public:
  virtual ~GraphicsStage() = default;
  virtual std::shared_ptr<GsRegisters> gs_registers() const { return {}; }
  virtual void initialize(Wavefront &wave, uint32_t workgroup, uint32_t wave_index) = 0;
  virtual bool allocate_exports(Wavefront &, uint32_t, uint32_t) { return false; }
  /// Pixel validity accompanies exports even when no color components are enabled.
  virtual void export_mask(Wavefront &wave, uint64_t mask) = 0;
  /// Try to consume validated export sources after updating coverage. Returning
  /// false requests the ordinary observed reads and per-lane callbacks.
  virtual bool try_export_lanes(Wavefront &, uint32_t, uint32_t, const std::array<uint32_t, 4> &) {
    return false;
  }
  virtual void export_lane(Wavefront &wave, uint32_t lane, uint32_t target, uint32_t mask,
                           const std::array<uint32_t, 4> &values) = 0;
};

} // namespace rocjitsu::amdgpu

#endif
