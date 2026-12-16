// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file workgroup_processor.h
/// @brief WorkgroupProcessor: the compute units of a shader engine that share
/// an instruction cache, a scalar data cache and LDS.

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

class GpuMemory;
class L2Cache;

/// @brief A workgroup processor (WGP): one or two compute units of a shader
/// engine that share an instruction cache, a scalar data cache and LDS.
///
/// @details RDNA pairs its compute units in WGPs. A topology can declare that
/// level, shader engine > WGP > compute unit, with a "wgp" component, or place
/// compute units directly in the shader engine. The shader engine, its SPI and
/// the command processor see a WGP's compute units as the shader engine's own,
/// in declaration order. The SPI pairs a WGP's two compute units for WGP-mode
/// workgroups, which share their LDS, and never pairs compute units of
/// different WGPs.
///
/// The functional model executes each compute unit on its own, so its WGP
/// only groups them. A model of the resources the compute units share may
/// derive from WorkgroupProcessor. The configuration loader recognizes any
/// component that a component type's factory builds as a WGP by this class,
/// and builds the compute units it declares with make_compute_unit().
class WorkgroupProcessor : public simdojo::CompositeComponent {
public:
  /// The most compute units a WGP holds.
  static constexpr uint32_t kMaxComputeUnits = 2;

  explicit WorkgroupProcessor(std::string name) : simdojo::CompositeComponent(std::move(name)) {}

  /// @brief Build the compute unit @p name that the topology declares in this
  /// WGP, for the loader to add as its next child.
  /// @details The loader calls it in declaration order, with @p config parsed
  /// as for any other compute unit. A validation build calls no constructor;
  /// it adds placeholders instead. A derived WGP may build its own compute
  /// unit class.
  /// @param l2 The L2 the compute unit uses, or null if the topology declares
  /// it later; the loader then wires the result's L2 once it is built.
  /// @returns The compute unit, or null after diagnosing why it cannot be built.
  virtual std::unique_ptr<ComputeUnitCore>
  make_compute_unit(std::string name, const ComputeUnitCore::Config &config, GpuMemory *memory,
                    L2Cache *l2, simdojo::ExecMode mode, util::DiagnosticEmitter emit_error) {
    return ComputeUnitCore::create(std::move(name), config, memory, l2, mode, emit_error);
  }
};

} // namespace rocjitsu::amdgpu
