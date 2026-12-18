// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file virtual_machine.h
/// @brief AMDGPU virtual machine modeling a complete SoC hierarchy.

#ifndef ROCJITSU_VM_VIRTUAL_MACHINE_H_
#define ROCJITSU_VM_VIRTUAL_MACHINE_H_

#include "rocjitsu/config/system_graph.h"
#include "rocjitsu/vm/soc.h"

#include "simdojo/sim/component.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace simdojo {
class Topology;
} // namespace simdojo

namespace rocjitsu {

class PeerMemoryFabric;

/// @brief AMDGPU virtual machine modeling a complete SoC hierarchy.
///
/// The VirtualMachine is a CompositeComponent representing the hardware
/// being modeled. It owns the SoC (which owns shader engines, compute
/// units, etc.) as a child component. The simulation infrastructure
/// (engine, topology, partitioning) is managed by SimulationEngine, which
/// owns the topology containing this VM as the root.
///
/// Fully event-driven: the VM is a structural container. Its descendants
/// (command processors) schedule and handle events through the engine.
/// The Driver injects external work as async events.
class SimulatedKfd;

class VirtualMachine : public simdojo::CompositeComponent {
public:
  struct Config {
    SoC::Config soc;
  };

  /// @brief Build the configured topology.
  /// @param emit_error Destination for failure diagnostics.
  /// @returns Null if a child configuration is rejected.
  static std::unique_ptr<VirtualMachine> create(const Config &config,
                                                util::DiagnosticEmitter emit_error = {});
  VirtualMachine(std::unique_ptr<SoC> soc, bool daemon_mode = false);
  VirtualMachine(std::vector<std::unique_ptr<SoC>> socs, std::vector<uint32_t> gpu_ids,
                 bool daemon_mode = false);
  ~VirtualMachine() override;

  VirtualMachine(const VirtualMachine &) = delete;
  VirtualMachine &operator=(const VirtualMachine &) = delete;
  VirtualMachine(VirtualMachine &&) = delete;
  VirtualMachine &operator=(VirtualMachine &&) = delete;

  SoC *soc() { return soc_; }
  const SoC *soc() const { return soc_; }
  /// @brief Access the Nth SoC (GPU), or nullptr if idx is out of range.
  SoC *soc(uint32_t idx) { return idx < socs_.size() ? socs_[idx] : nullptr; }
  const SoC *soc(uint32_t idx) const { return idx < socs_.size() ? socs_[idx] : nullptr; }
  /// @brief Number of SoCs (GPUs) in this VM. At least 1 for any constructed VM.
  uint32_t num_socs() const { return static_cast<uint32_t>(socs_.size()); }

  /// Report the installed CU policies once a frontend has initialized this VM.
  void log_arithmetic_policy() const;
  amdgpu::GpuMemory *memory() { return soc_->memory(); }
  const amdgpu::GpuMemory *memory() const { return soc_->memory(); }
  const Config &config() const { return config_; }

  SimulatedKfd *driver() { return driver_.get(); }
  PeerMemoryFabric *peer_memory_fabric() { return peer_memory_fabric_; }
  const PeerMemoryFabric *peer_memory_fabric() const { return peer_memory_fabric_; }
  const StatisticsSessionHandle &statistics() const { return statistics_; }
  util::Result initialize_statistics(const StatisticsConfig &config, std::string node,
                                     simdojo::ExecMode mode,
                                     util::DiagnosticEmitter emit_error = {});
  /// @brief Export statistics once after frontend, engine, and device producers stop.
  /// @details Allows process-exit export while runtime-held driver references remain.
  void finish_statistics();
  const config::SystemPeerRouteProjection &peer_routes() const { return peer_routes_; }

  /// Copy the selected node's executable route projection before LoadedConfig
  /// and its global SystemGraph are released. This does not enable peer access.
  /// Invalid cache domains emit a diagnostic and return failure.
  [[nodiscard]] util::Result install_peer_routes(config::SystemPeerRouteProjection routes,
                                                 simdojo::Topology &topology,
                                                 simdojo::ExecMode mode,
                                                 util::DiagnosticEmitter emit_error = {});

private:
  VirtualMachine();

  Config config_;
  StatisticsSessionHandle statistics_;
  bool statistics_finished_ = false;
  SoC *soc_ = nullptr;
  std::vector<SoC *> socs_;
  std::unique_ptr<SimulatedKfd> driver_;
  config::SystemPeerRouteProjection peer_routes_;
  PeerMemoryFabric *peer_memory_fabric_ = nullptr;
};

} // namespace rocjitsu

#endif // ROCJITSU_VM_VIRTUAL_MACHINE_H_
