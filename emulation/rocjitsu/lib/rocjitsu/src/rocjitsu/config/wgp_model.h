// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file wgp_model.h
/// @brief Selecting the implementation of a topology's WGPs.

#pragma once

#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/wgp.h"
#include "simdojo/sim/exec_mode.h"
#include "util/diagnostic.h"

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace rocjitsu {
namespace amdgpu {
class GpuMemory;
} // namespace amdgpu

namespace config {

/// @brief A topology component's settings, by key.
using WgpSettings = std::unordered_map<std::string, std::string>;

/// @brief One compute unit a WGP declares.
struct WgpComputeUnit {
  std::string name;                       ///< Its component name, ranges expanded.
  amdgpu::ComputeUnitCore::Config config; ///< Its parsed settings, launch overrides applied.
  WgpSettings settings;                   ///< Its settings as written, launch overrides applied.
};

/// @brief A WGP as the topology declares it.
struct WgpDeclaration {
  std::string path;                          ///< Full path the WGP will have, for diagnostics.
  std::string name;                          ///< Its component name, ranges expanded.
  WgpSettings settings;                      ///< Its settings, without "model".
  std::vector<WgpComputeUnit> compute_units; ///< In declaration order; one or two.
  simdojo::ExecMode mode = simdojo::ExecMode::FUNCTIONAL;
  rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Invalid;
  amdgpu::GpuMemory *memory = nullptr; ///< Shared GPU memory, when declared before it.
};

/// @brief An implementation of the "wgp" topology component.
///
/// @details A WGP declares its compute units as "compute_unit" children and
/// selects its implementation with its "model" setting. Without one, or with
/// "functional", the loader builds a plain amdgpu::Wgp and its compute units
/// as it builds any others, and the WGP takes no other settings. A registered
/// model instead builds the WGP and its compute units itself, from the
/// declaration, and owns the rest of the WGP's settings:
///
/// @code
///   {"name": "wgp0", "type": "wgp",
///    "config": [{"key": "model", "value": "<model>"}, {"key": "<setting>", ...}],
///    "children": [{"name": "cu[0:1]", "type": "compute_unit", "config": [...]}]}
/// @endcode
///
/// The loader parses each compute unit's settings as it would any other's,
/// launch overrides included, and wires the WGP's compute units into the
/// shader engine, its L2 and its command processor as its own. A model
/// therefore decides only how its compute units are built and driven.
struct WgpModel {
  /// @brief Check @p declaration as a full load would.
  /// @details Runs in both build modes, so validate_config() reports the
  /// same diagnostics as a full load. Must not build anything. The loader
  /// prefixes the diagnostic with the WGP's path.
  std::function<util::Result(const WgpDeclaration &declaration, util::DiagnosticEmitter emit_error)>
      validate;
  /// @brief Build the WGP and its compute units for a full load.
  /// @details Called only after validate() accepted @p declaration. The WGP
  /// must hold exactly the declared compute units, as compute units
  /// (amdgpu::ComputeUnitCore), named and ordered as declared; the loader
  /// rejects a null WGP or any other. A validation build does not call it: it
  /// builds a plain Wgp of placeholder compute units instead.
  std::function<std::unique_ptr<amdgpu::Wgp>(const WgpDeclaration &declaration)> build;
};

/// @brief Make @p model the implementation of WGPs whose "model" setting is @p name.
/// @details Register before loading any configuration; registration is not
/// synchronized with loading. Fails for an empty name, "functional", a model
/// without both callables, or a name already registered.
util::Result register_wgp_model(std::string name, WgpModel model,
                                util::DiagnosticEmitter emit_error = {});

} // namespace config
} // namespace rocjitsu
