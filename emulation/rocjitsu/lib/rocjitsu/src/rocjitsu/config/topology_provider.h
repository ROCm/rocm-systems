// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "simdojo/sim/component.h"
#include "simdojo/sim/exec_mode.h"
#include "util/diagnostic.h"

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace simdojo {
class Topology;
}

namespace rocjitsu::amdgpu {
class GpuMemory;
class Xcd;
} // namespace rocjitsu::amdgpu

namespace rocjitsu::config {

struct TopologyBuildResult;

using ComponentConfig = std::unordered_map<std::string, std::string>;
using ComponentConfigs = std::unordered_map<const simdojo::Component *, ComponentConfig>;
using ComponentResult = util::FailureOr<std::unique_ptr<simdojo::Component>>;

/// @brief Construction inputs borrowed for one factory invocation.
struct ComponentRequest {
  const std::string &name;
  const ComponentConfig &settings;
  simdojo::ExecMode mode;
  IsaFamily arch;
  rj_code_target_id_t target;
  amdgpu::GpuMemory *memory;
};

/// @brief Factory for a topology component type. Construction and validation
/// use the same factory. The CU factory remains owned by its enclosing WGP.
struct ComponentFactory {
  std::string_view type;
  ComponentResult (*create)(const ComponentRequest &, util::DiagnosticEmitter);
  /// Advertise WGP membership to thread allocation before components exist.
  bool workgroup_processor = false;
};

/// @brief Borrowed for the duration of configure(). Validation uses CU
/// placeholders and must not attach observers or open output files.
struct TopologyContext {
  const TopologyBuildResult &build;
  /// Effective nonempty settings of components other than CUs.
  const ComponentConfigs &component_configs;
  bool validation_only;

  /// @brief Also recognizes CU placeholders during validation.
  static bool is_compute_unit(const simdojo::Component &component);

  /// @brief Whether the XCD declares an L2, including during validation
  /// when no cache storage or coherence domain has been allocated.
  static bool has_l2_cache(const amdgpu::Xcd &xcd);
};

/// @brief Immutable component factories and optional wiring for one linked image.
/// The loader invokes configure only when a topology uses one of these types,
/// after building the tree and wiring the built-in components.
struct TopologyProvider {
  std::span<const ComponentFactory> components;
  util::Result (*configure)(const TopologyContext &, simdojo::ExecMode,
                            util::DiagnosticEmitter) = nullptr;

  /// Called on the frontend thread before an orderly VM stop. The topology
  /// is frozen while components may still be running or shutting down.
  /// Synchronize access, bound any wait, and ignore unrelated topologies.
  void (*drain)(const simdojo::Topology &) = nullptr;
};

/// @brief Define this function in the final image to supply additional types.
/// The descriptors and their names must have static lifetime. An image without
/// its own composition links the empty provider.
TopologyProvider linked_topology_provider();

/// @brief Publish completed work before asking the engine to stop.
inline void drain_topology(const simdojo::Topology &topology) {
  if (const auto drain = linked_topology_provider().drain) {
    drain(topology);
  }
}

} // namespace rocjitsu::config
