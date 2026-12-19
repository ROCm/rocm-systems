// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "simdojo/sim/component.h"
#include "simdojo/sim/exec_mode.h"
#include "util/diagnostic.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace rocjitsu::amdgpu {

/// @brief One or two sibling CUs of a shader engine. A functional WGP
/// defines placement and LDS pairing. A clocked implementation can build
/// and drive its CUs while reusing the same placement and execution services.
class WorkgroupProcessor : public simdojo::CompositeComponent {
public:
  static constexpr uint32_t kMaxComputeUnits = 2;

  explicit WorkgroupProcessor(std::string name) : simdojo::CompositeComponent(std::move(name)) {}

  /// @brief Apply model-specific constraints in both validation and construction.
  virtual util::Result validate_compute_unit(const std::string &, uint32_t,
                                             const ComputeUnitCore::Config &,
                                             util::DiagnosticEmitter) const {
    return util::Result::success();
  }

  /// @brief Construct a validated CU. The loader adds it as the next child.
  virtual std::unique_ptr<ComputeUnitCore>
  make_compute_unit(std::string name, const ComputeUnitCore::Config &config, GpuMemory *memory,
                    L2Cache *l2, simdojo::ExecMode mode, util::DiagnosticEmitter emit_error) {
    return ComputeUnitCore::create(std::move(name), config, memory, l2, mode, emit_error);
  }
};

} // namespace rocjitsu::amdgpu
