// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file wgp.h
/// @brief WGP: the compute units of a shader engine that share an
/// instruction cache, a scalar data cache and LDS.

#pragma once

#include "simdojo/sim/component.h"

#include <cstdint>
#include <string>
#include <utility>

namespace rocjitsu::amdgpu {

/// @brief A workgroup processor: one or two compute units of a shader engine
/// that share an instruction cache, a scalar data cache and LDS.
///
/// @details RDNA pairs its compute units in WGPs. A topology can declare that
/// level, shader engine > WGP > compute unit, or place compute units directly
/// in the shader engine. The shader engine, its SPI and the command processor
/// see a WGP's compute units as the shader engine's own, in declaration order.
/// The SPI pairs a WGP's two compute units for WGP-mode workgroups, which
/// share their LDS, and never pairs compute units of different WGPs.
///
/// The functional model executes each compute unit on its own, so its WGP
/// only groups them. A model of the resources the compute units share may
/// derive from Wgp, and a topology selects it with the WGP's "model" setting;
/// see config::register_wgp_model().
class Wgp : public simdojo::CompositeComponent {
public:
  /// The most compute units a WGP holds.
  static constexpr uint32_t kMaxComputeUnits = 2;

  explicit Wgp(std::string name) : simdojo::CompositeComponent(std::move(name)) {}
};

} // namespace rocjitsu::amdgpu
