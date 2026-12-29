// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file xcd.h
/// @brief Accelerator Complex Die (XCD) containing shader engines and a command processor.

#pragma once

#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/gws_device.h"
#include "rocjitsu/vm/amdgpu/cu/shader_engine.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/diagnostic.h"
#include "util/result.h"

#include "simdojo/sim/component.h"
#include "simdojo/sim/exec_mode.h"

#include <cassert>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rocjitsu {
namespace amdgpu {

/// @brief Accelerator Complex Die containing shader engines and a command processor.
///
/// @details Mirrors the CDNA hardware hierarchy where each XCD is an independent
/// compute chiplet with its own command processor and shader engine array.
/// The command processor dispatches work to CUs across all shader engines.
class Xcd : public simdojo::CompositeComponent {
public:
  /// @brief Configuration for an Accelerator Complex Die (XCD).
  struct Config {
    uint32_t num_shader_engines;        ///< Number of shader engines in this XCD.
    ShaderEngine::Config shader_engine; ///< Config applied to each SE.
  };

  /// @brief Construct an XCD from configuration.
  /// @param name Human-readable name (e.g., "xcd0").
  /// @param config XCD configuration parameters.
  /// @param arch ISA architecture.
  /// @param memory Shared GPU memory for instruction fetch (not owned).
  /// @param exec_mode Execution mode for CU creation.
  /// @param emit_error Destination for failure diagnostics.
  /// @returns Null if a child configuration is rejected; emits the reason.
  static std::unique_ptr<Xcd>
  create(std::string name, const Config &config, rocjitsu::IsaFamily arch, GpuMemory *memory,
         simdojo::ExecMode exec_mode = simdojo::ExecMode::FUNCTIONAL,
         std::shared_ptr<DeviceCacheCoherence> coherence = std::make_shared<DeviceCacheCoherence>(),
         util::DiagnosticEmitter emit_error = {});

  /// @brief Construct an empty XCD (children added externally by the config loader).
  explicit Xcd(std::string name, simdojo::ExecMode exec_mode = simdojo::ExecMode::FUNCTIONAL)
      : simdojo::CompositeComponent(std::move(name)), exec_mode_(exec_mode) {
    set_weight(0);
  }

  /// @brief Set typed child pointers after the builder populates children.
  void set_command_processor(CommandProcessor *cp) { cp_ = cp; }
  void set_xcc_id(uint32_t id) {
    for (const auto &child : children()) {
      if (auto *cu = dynamic_cast<ComputeUnitCore *>(child.get())) {
        cu->set_xcc_id(id);
      }
    }
    for (auto *se : shader_engines_) {
      for (auto *cu : se->compute_units()) {
        cu->set_xcc_id(id);
      }
    }
  }
  void set_l2_cache(L2Cache *l2);
  /// @brief Rebind to a device-local coherence domain before use.
  /// @details A null domain fails without changing registration.
  /// @param emit_error Destination for failure diagnostics.
  util::Result set_coherence_domain(std::shared_ptr<DeviceCacheCoherence> coherence,
                                    util::DiagnosticEmitter emit_error = {});
  void add_shader_engine(ShaderEngine *se) { shader_engines_.push_back(se); }

  /// @brief Point every CU the command processor can dispatch to at this XCD's
  /// shared GWS store (see GwsDevice for the scheduling policy).
  /// @details Each CU takes a shared_ptr, so the store outlives every registered
  /// CU regardless of teardown order. Must be called after the CUs are attached to
  /// the command processor; the configured factory and the config loader both do so.
  /// Called during topology construction, before execution starts; every CU must
  /// accept the XCD's GWS store.
  void wire_gws_to_cus();

  /// @brief Replace this XCD's default GWS store with an externally owned one (the
  /// SoC's device-wide store, shared across every XCD; see GwsDevice).
  /// @details Rewires every CU to @p store. Idempotent and a no-op if @p store is
  /// null or already current; must be called after the CUs are attached.
  /// Preflights every CU and returns failure if an active CU would change
  /// stores, before updating any CU or the XCD owner. The caller serializes topology changes.
  /// @param emit_error Destination for failure diagnostics.
  util::Result adopt_gws_store(std::shared_ptr<GwsDevice> store,
                               util::DiagnosticEmitter emit_error = {});

  /// @brief Return the device-global GWS store this XCD's CUs share.
  const std::shared_ptr<GwsDevice> &gws_device() const { return gws_device_; }

  /// @brief Set flat-address-space aperture boundaries on all CUs via their SPIs.
  void set_apertures(uint64_t shared_base, uint64_t shared_limit, uint64_t private_base,
                     uint64_t private_limit, bool ptr32 = false) {
    for (auto *se : shader_engines_) {
      se->spi().set_apertures(shared_base, shared_limit, private_base, private_limit, ptr32);
    }
  }

  void set_vmid_apertures(uint32_t vmid, uint64_t shared_base, uint64_t shared_limit,
                          uint64_t private_base, uint64_t private_limit) {
    for (auto *se : shader_engines_) {
      se->spi().set_vmid_apertures(vmid, shared_base, shared_limit, private_base, private_limit);
    }
  }

  void clear_vmid_apertures() {
    for (auto *se : shader_engines_) {
      se->spi().clear_vmid_apertures();
    }
  }

  /// @brief Set the execution plugin group on CP and all CUs (shared ownership).
  void set_plugin_group(std::shared_ptr<ExecutionPluginGroup> pg) {
    if (cp_) {
      cp_->set_plugin_group(pg);
    }
    for (auto *se : shader_engines_) {
      se->set_plugin_group(pg);
    }
  }

  /// @brief Wire topology links between CP→CU and CU→L2.
  ///
  /// @details L2→HBM/fabric wiring is done by SoC::initialize() since the
  /// destination depends on the IOD topology.
  util::Result initialize(util::DiagnosticEmitter emit_error = {}) override;

  /// @brief Return the command processor.
  /// @returns Pointer to the command processor.
  CommandProcessor *command_processor() { return cp_; }
  /// @returns Const pointer to the command processor.
  const CommandProcessor *command_processor() const { return cp_; }

  /// @brief Return the number of shader engines.
  /// @returns Number of shader engines in this XCD.
  uint32_t num_shader_engines() const { return static_cast<uint32_t>(shader_engines_.size()); }

  /// @brief Access a shader engine by index.
  /// @param idx Zero-based shader engine index.
  /// @returns Pointer to the shader engine.
  ShaderEngine *shader_engine(uint32_t idx) {
    assert(idx < shader_engines_.size());
    return shader_engines_[idx];
  }
  /// @returns Const pointer to the shader engine.
  const ShaderEngine *shader_engine(uint32_t idx) const {
    assert(idx < shader_engines_.size());
    return shader_engines_[idx];
  }

  /// @brief Return all shader engines.
  /// @returns Const reference to the vector of shader engine pointers.
  const std::vector<ShaderEngine *> &shader_engines() const { return shader_engines_; }

  /// @brief Return the shared L2 cache component.
  /// @returns Pointer to the L2 cache.
  L2Cache *l2_cache() { return l2_cache_; }
  /// @returns Const pointer to the L2 cache.
  const L2Cache *l2_cache() const { return l2_cache_; }

private:
  util::Result configure(const Config &config, rocjitsu::IsaFamily arch, GpuMemory *memory,
                         simdojo::ExecMode exec_mode,
                         std::shared_ptr<DeviceCacheCoherence> coherence,
                         util::DiagnosticEmitter emit_error);

  simdojo::ExecMode exec_mode_;
  std::shared_ptr<DeviceCacheCoherence> coherence_ = std::make_shared<DeviceCacheCoherence>();
  /// Device-global GWS store shared by every CU of this XCD (see wire_gws_to_cus).
  /// A standalone default; an owning SoC replaces it with one device-wide store
  /// shared across all XCDs via adopt_gws_store (GWS is device-global).
  std::shared_ptr<GwsDevice> gws_device_ = std::make_shared<GwsDevice>();
  CommandProcessor *cp_ = nullptr;
  L2Cache *l2_cache_ = nullptr;
  std::vector<ShaderEngine *> shader_engines_;
};

} // namespace amdgpu
} // namespace rocjitsu
