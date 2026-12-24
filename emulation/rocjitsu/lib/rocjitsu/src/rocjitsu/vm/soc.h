// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file soc.h
/// @brief System-on-Chip container with XCDs, I/O Dies, and shared GPU memory.

#pragma once

#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/stats/statistics.h"
#include "rocjitsu/vm/amdgpu/compute_queue_binding_factory.h"
#include "rocjitsu/vm/amdgpu/cpu_dispatch_pool.h"
#include "rocjitsu/vm/amdgpu/cu/gws_device.h"
#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_memory_access.h"
#include "rocjitsu/vm/amdgpu/gpu_queue_registry.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/hbm_controller.h"
#include "rocjitsu/vm/amdgpu/iod.h"
#include "rocjitsu/vm/amdgpu/mes/mes_engine.h"
#include "rocjitsu/vm/amdgpu/sdma_queue_scheduler.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"

#include "simdojo/sim/component.h"
#include "simdojo/sim/exec_mode.h"

#include "util/diagnostic.h"
#include "util/result.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace simdojo {
class Topology;
} // namespace simdojo

namespace rocjitsu {
namespace kmd {
class KmdDeviceOps;
}

class ExecutionStatistics;

namespace test {
class SoCTestAccess;
}

/// @brief System-on-Chip container with XCDs, I/O Dies, and shared GPU memory.
///
/// Constructs the full GPU hierarchy (memory + IODs + XCDs + shader engines + CUs)
/// from a Config. When num_iods > 0, each IOD owns a memory-side cache and HBM
/// controller; XCDs are assigned to IODs in order. When num_iods == 0, XCDs
/// connect directly to a standalone HBM controller (simplified path).
///
/// Child components are owned via the CompositeComponent tree.
class SoC : public simdojo::CompositeComponent, private amdgpu::ComputeQueueBindingProvider {
public:
  /// @brief Configuration for an AMDGPU SoC.
  struct Config {
    rocjitsu::IsaFamily arch; ///< ISA architecture.
    uint32_t num_xcds;        ///< Number of Accelerator Complex Dies.
    uint32_t num_iods = 0;    ///< Number of I/O Dies (0 = no IOD modeling).
    amdgpu::Xcd::Config xcd;  ///< Config applied to each XCD.
    simdojo::ExecMode exec_mode = simdojo::ExecMode::FUNCTIONAL; ///< Execution mode.
    uint32_t scratch_slots_per_cu = 0; ///< Zero preserves the CU execution-slot default.
  };

  /// @brief Construct a named SoC from configuration.
  /// @param name Human-readable name (e.g., "mi300x").
  /// @param config SoC configuration parameters.
  /// @param emit_error Destination for failure diagnostics.
  /// @returns Null if a child configuration is rejected; emits the reason.
  static std::unique_ptr<SoC> create(std::string name, const Config &config,
                                     util::DiagnosticEmitter emit_error = {});

  /// @brief Construct an empty SoC (children added externally by the config loader).
  /// @param arch Architecture selecting ISA and SDMA packet semantics.
  explicit SoC(std::string name, amdgpu::GpuMemory *memory = nullptr,
               rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Invalid);
  ~SoC() override;

  /// @brief Release queue-owned GPU VM state while adopted child components live.
  /// @details VirtualMachine calls this before its flattened component children
  /// are destroyed. The operation is idempotent so a directly owned SoC can use
  /// the same path from its destructor.
  void release_vm_resources();

  /// Move the GPU component tree into a VM wrapper, retaining its traversal root.
  void move_components_to(simdojo::CompositeComponent &owner) {
    owner.adopt_children(*this);
    component_root_ = &owner;
  }

  /// Return this GPU's component tree, including components outside the XCD hierarchy.
  const simdojo::CompositeComponent &component_root() const { return *component_root_; }

  /// A linked factory can supply state that the built-in topology cannot restore.
  void mark_linked_topology() { uses_linked_topology_ = true; }
  bool uses_linked_topology() const { return uses_linked_topology_; }

  uint32_t gpu_id() const { return gpu_id_; }
  /// @brief Bind or clear statistics while producers and plugin callbacks are stopped.
  /// @details Existing wave-local plugin state must no longer be in use.
  void set_statistics(StatisticsSessionHandle session, uint32_t gpu_index);
  const StatisticsSessionHandle &statistics() const { return statistics_; }
  uint32_t statistics_gpu_index() const { return statistics_gpu_index_; }

  /// Snapshot pending work before a close that can reject preemption.
  bool has_pending_statistics_work(std::optional<uint32_t> process_id,
                                   std::optional<uint32_t> queue_id);
  /// @brief Preserve incomplete statistics before outstanding work is cancelled.
  void mark_statistics_incomplete_if_pending(std::optional<uint32_t> process_id = std::nullopt,
                                             std::optional<uint32_t> queue_id = std::nullopt);

  /// @brief Attach an XCD during topology construction, before its CUs can execute.
  /// @details A null pointer returns failure without changes. Failure diagnostics
  /// are discarded when the emitter is omitted.
  util::Result add_xcd(amdgpu::Xcd *xcd, util::DiagnosticEmitter emit_error = {});
  /// @brief Add an IOD, or return failure without changes for a null pointer.
  /// @details Failure diagnostics are discarded when the emitter is omitted.
  util::Result add_iod(amdgpu::Iod *iod, util::DiagnosticEmitter emit_error = {});

  /// @brief Set flat-address-space aperture boundaries on all CUs via the SPI hierarchy.
  void set_apertures(uint64_t shared_base, uint64_t shared_limit, uint64_t private_base,
                     uint64_t private_limit, bool ptr32 = false) {
    for (auto *xcd : xcds_) {
      xcd->set_apertures(shared_base, shared_limit, private_base, private_limit, ptr32);
    }
  }
  void set_vmid_apertures(uint32_t vmid, uint64_t shared_base, uint64_t shared_limit,
                          uint64_t private_base, uint64_t private_limit) {
    for (auto *xcd : xcds_) {
      xcd->set_vmid_apertures(vmid, shared_base, shared_limit, private_base, private_limit);
    }
  }
  void clear_vmid_apertures() {
    for (auto *xcd : xcds_) {
      xcd->clear_vmid_apertures();
    }
  }
  /// @brief Install legacy backing during configuration.
  /// @details A non-null backing cannot be replaced with a different object.
  /// Reusing the same pointer is idempotent and repairs the internal binding
  /// after an explicit VM reset when no queue or other address space remains.
  [[nodiscard]] bool set_memory(amdgpu::GpuMemory *memory); // Defined in soc.cpp.

  /// @brief Wire L2 → HBM backing store links (call after engine build).
  void wire_backing(simdojo::Topology &topo);
  /// @brief Select the architecture during serialized device assembly.
  /// @details Active copy queues prevent replacement. A page-table format
  /// change requires that only the internal identity space, if any, remains.
  /// Rejection leaves the architecture, SDMA dialect and VM policy unchanged.
  /// Failure diagnostics are discarded when the emitter is omitted.
  util::Result set_arch(rocjitsu::IsaFamily arch, util::DiagnosticEmitter emit_error = {});
  rocjitsu::IsaFamily arch() const { return arch_; }
  void set_exec_mode(simdojo::ExecMode mode) { exec_mode_ = mode; }
  simdojo::ExecMode exec_mode() const { return exec_mode_; }

  /// @brief Wire topology links between XCDs, IODs, and memory.
  /// @returns Failure with a diagnostic if cache maintenance has no backing memory.
  util::Result initialize(util::DiagnosticEmitter emit_error = {}) override;

  /// @brief Return the number of XCDs.
  /// @returns Number of Accelerator Complex Dies.
  uint32_t num_xcds() const { return static_cast<uint32_t>(xcds_.size()); }

  /// @brief Access an XCD by index.
  /// @param idx Zero-based XCD index.
  /// @returns Pointer to the XCD.
  amdgpu::Xcd *xcd(uint32_t idx) {
    assert(idx < xcds_.size());
    return xcds_[idx];
  }
  /// @returns Const pointer to the XCD.
  const amdgpu::Xcd *xcd(uint32_t idx) const {
    assert(idx < xcds_.size());
    return xcds_[idx];
  }

  /// @brief Return all XCDs.
  /// @returns Const reference to the vector of XCD pointers.
  const std::vector<amdgpu::Xcd *> &xcds() const { return xcds_; }

  /// @brief Pick the XCD command processor that will own a HW queue.
  ///
  /// @details The simulated-KFD frontend uses the process-local queue ordinal so
  /// equivalent queues from independent processes compete for the same XCD
  /// resources. The owner reads the queue's ring and holds each dispatch's
  /// completion signal. It is not the only XCD that runs the work: a queue
  /// marked for XCD fan-out spreads each dispatch over every XCD, and which XCD
  /// owns the queue does not change the workgroup-to-XCD mapping. PCI/MES queue
  /// placement is narrower while its discovery profile advertises one XCC.
  ///
  /// @returns Pointer to the selected CommandProcessor, or nullptr if no XCDs.
  amdgpu::CommandProcessor *assign_queue_owner_cp(uint32_t queue_ordinal) {
    if (xcds_.empty()) {
      return nullptr;
    }
    return xcds_[queue_xcd_id(queue_ordinal)]->command_processor();
  }

  /// @brief Return the XCD selected for a process-local queue ordinal.
  uint32_t queue_xcd_id(uint32_t queue_ordinal) const {
    assert(!xcds_.empty());
    return queue_ordinal % static_cast<uint32_t>(xcds_.size());
  }

  /// @brief Per-XCD histogram of workgroups placed by each XCD's command processor.
  ///
  /// @details Index i is the count for xcd(i). Each entry is that CP's lifetime
  /// running total, so this describes one grid only when it is the sole dispatch,
  /// as in the tests; otherwise diff a snapshot taken before the dispatch against
  /// one taken after. A single non-zero bucket means the work ran on one XCD.
  /// @returns One entry per XCD, in XCD index order.
  std::vector<uint64_t> dispatched_workgroups_per_xcd() const {
    std::vector<uint64_t> counts;
    counts.reserve(xcds_.size());
    for (const auto *xcd_ptr : xcds_) {
      const auto *cp = xcd_ptr->command_processor();
      counts.push_back(cp ? cp->dispatched_workgroups() : 0);
    }
    return counts;
  }

  /// @brief Apply a function to all XCD command processors.
  ///
  /// @details Used for broadcast operations (setting callbacks, flushing, etc.)
  /// that must reach every CP on the device.
  template <typename Fn> void for_each_cp(Fn &&fn) {
    for (auto *xcd_ptr : xcds_) {
      if (auto *cp = xcd_ptr->command_processor()) {
        fn(cp);
      }
    }
  }

  /// @brief Apply a function to every compute unit without exposing queue owners.
  template <typename Fn> void for_each_cu(Fn &&fn) {
    for_each_cp([&](amdgpu::CommandProcessor *cp) {
      for (auto *cu : cp->compute_units()) {
        fn(cu);
      }
    });
  }

  /// @brief Update every queue owner that scans a process doorbell page.
  void set_process_doorbell_base(uint32_t process_id, void *base) {
    for_each_cp([=](amdgpu::CommandProcessor *cp) { cp->set_doorbell_base(process_id, base); });
    sdma_queue_scheduler_.set_process_doorbell_base(process_id, base);
  }

  bool has_active_wfs_for_process(uint32_t process_id) const {
    for (auto *xcd_ptr : xcds_) {
      if (auto *cp = xcd_ptr->command_processor()) {
        for (auto *cu : cp->compute_units()) {
          if (cu->has_active_wfs_for_process(process_id)) {
            return true;
          }
        }
      }
    }
    return false;
  }

  /// @brief Return the number of I/O Dies.
  /// @returns Number of I/O Dies.
  uint32_t num_iods() const { return static_cast<uint32_t>(iods_.size()); }

  /// @brief Access an IOD by index.
  /// @param idx Zero-based IOD index.
  /// @returns Pointer to the IOD.
  amdgpu::Iod *iod(uint32_t idx) {
    assert(idx < iods_.size());
    return iods_[idx];
  }

  /// @brief Flush the entire cache hierarchy to GPU memory.
  ///
  /// Flushes all CU caches (L1 → L2), then flushes all IOD memory-side
  /// caches (MSC → HBM). After this call, all dirty data is visible in
  /// GpuMemory.
  void flush_all();

  /// @brief Return the GPU memory.
  /// @returns Pointer to the GPU memory.
  amdgpu::GpuMemory *memory() { return memory_; }
  /// @returns Const pointer to the GPU memory.
  const amdgpu::GpuMemory *memory() const { return memory_; }

  /// @brief Return the shared GPU address-space service.
  amdgpu::GpuVm &gpu_vm() { return gpu_vm_; }
  const amdgpu::GpuVm &gpu_vm() const { return gpu_vm_; }

  /// @brief Flat VM binding used by standalone/internal model queues.
  /// @details The binding is explicit-handle only and never claims numeric
  /// VMID routing, so a PCI/VFIO GART binding may independently own VMID 0.
  amdgpu::AddressSpaceHandle internal_address_space() const { return internal_address_space_; }

  const std::shared_ptr<amdgpu::DeviceCacheCoherence> &cache_coherence() const {
    return cache_coherence_;
  }

  /// @brief Return the SoC-owned SDMA queue scheduler.
  amdgpu::SdmaQueueScheduler &sdma_queue_scheduler() { return sdma_queue_scheduler_; }
  const amdgpu::SdmaQueueScheduler &sdma_queue_scheduler() const { return sdma_queue_scheduler_; }

  /// Install before the driver publishes topology or admits queues.
  void set_kmd_device_ops(std::shared_ptr<kmd::KmdDeviceOps> ops) {
    kmd_device_ops_ = std::move(ops);
  }
  const std::shared_ptr<kmd::KmdDeviceOps> &kmd_device_ops() const { return kmd_device_ops_; }

  /// @brief Return the shared GPU queue registry.
  amdgpu::GpuQueueRegistry &queue_registry() { return queue_registry_; }
  const amdgpu::GpuQueueRegistry &queue_registry() const { return queue_registry_; }

  /// @brief Prepare a register-programmed queue with the same placement policy as MES.
  using amdgpu::ComputeQueueBindingProvider::make_compute_request;

  /// @brief Obtain the MES engine for a SoC with a modeled firmware interface.
  /// @returns nullptr when the SoC has no supported MES interface.
  [[nodiscard]] amdgpu::MesEngine *mes_engine();

  /// @brief Return the device-global GWS store shared by every CU of every XCD.
  /// @details GWS resources are device-global (one small register set per GPU),
  /// and under XCD fan-out a single dispatch scatters its workgroups across XCDs,
  /// so the whole SoC shares one store rather than one per XCD (see GwsDevice).
  const std::shared_ptr<amdgpu::GwsDevice> &gws_device() const { return gws_device_; }

  /// @brief Set the execution plugin group and distribute to CPs/CUs.
  void set_plugin_group(std::shared_ptr<ExecutionPluginGroup> plugin_group);

  /// @brief Set the requested shared CPU pool width for functional CU execution.
  ///
  /// @details This controls host acceleration rather than modeled GPU
  /// resources or timing. The count includes the command-processor thread that
  /// calls the pool. The effective width is clamped to one plus the sum of
  /// CUs-1 across nonempty XCDs. One pool retains width-1 workers shared across
  /// the SoC. CPs can submit and execute concurrently; each submission uses its
  /// caller and at most min(width, active CUs)-1 workers, and joins only its own
  /// work. With E engine threads, the total engine/CU thread count is
  /// E + width - 1; fewer concurrent XCDs can leave some workers idle.
  void set_dispatch_threads(uint32_t threads);
  /// @returns The effective functional dispatch width after mode and CU-capacity clamps.
  uint32_t dispatch_threads() const { return dispatch_threads_; }
  /// @brief The widest dispatch a single command processor can use.
  ///
  /// @details A submission runs one command processor's compute units, so this
  /// is the most threads the pool can employ while submissions never overlap,
  /// as when one engine partition runs every command processor in turn.
  /// @returns The largest compute-unit count of any XCD, and at least one.
  uint32_t max_cp_dispatch_width() const;
  /// @brief Bound the dispatch width whatever is requested, now or later.
  ///
  /// @details Set before the width is requested, it keeps a pool wider than
  /// @p ceiling from ever being built. A pool already wider is rebuilt.
  /// @param[in] ceiling The most threads the pool may employ; at least one.
  void limit_dispatch_threads(uint32_t ceiling);

  const std::vector<amdgpu::ComputeUnitCore *> &all_cus();

  ExecutionPluginGroup &plugin_group() { return *plugin_group_; }

private:
  util::Result configure(const Config &config, util::DiagnosticEmitter emit_error);

  friend class test::SoCTestAccess;

  void apply_dispatch_threads();
  /// @brief Share the SoC-owned device-global GWS store across every XCD's CUs.
  void wire_gws_to_xcds();
  [[nodiscard]] bool install_internal_address_space(amdgpu::GpuMemory *memory);
  [[nodiscard]] std::optional<amdgpu::ComputeQueueBindingPlan>
  make_compute_plan(uint32_t ordinal, amdgpu::QueuePacketFormat format,
                    amdgpu::Pm4PacketCallbacks callbacks) override;

  const simdojo::CompositeComponent *component_root_ = this;
  bool uses_linked_topology_ = false;
  static inline std::atomic<uint32_t> next_gpu_id_{0};
  uint32_t gpu_id_ = next_gpu_id_++;
  rocjitsu::IsaFamily arch_ = rocjitsu::IsaFamily::Invalid;
  simdojo::ExecMode exec_mode_ = simdojo::ExecMode::FUNCTIONAL;
  std::shared_ptr<amdgpu::DeviceCacheCoherence> cache_coherence_ =
      std::make_shared<amdgpu::DeviceCacheCoherence>();
  amdgpu::GpuVm gpu_vm_;
  /// Device-global GWS store shared by every CU of every XCD (see gws_device()).
  std::shared_ptr<amdgpu::GwsDevice> gws_device_ = std::make_shared<amdgpu::GwsDevice>();
  std::shared_ptr<amdgpu::GpuMemoryPhysicalAccess> internal_memory_access_;
  amdgpu::AddressSpaceHandle internal_address_space_;
  std::shared_ptr<kmd::KmdDeviceOps> kmd_device_ops_;
  amdgpu::SdmaQueueScheduler sdma_queue_scheduler_;
  amdgpu::GpuQueueRegistry queue_registry_;
  std::unique_ptr<amdgpu::MesEngine> mes_engine_;
  std::vector<amdgpu::Xcd *> xcds_;
  std::vector<amdgpu::Iod *> iods_;
  amdgpu::GpuMemory *memory_ = nullptr;
  std::unique_ptr<amdgpu::HbmController> hbm_standalone_; ///< Used when num_iods == 0.
  std::unique_ptr<amdgpu::CpuDispatchPool> dispatch_pool_;
  uint32_t requested_dispatch_threads_ = 1;
  uint32_t dispatch_thread_limit_ = std::numeric_limits<uint32_t>::max();
  uint32_t dispatch_threads_ = 1;
  std::shared_ptr<ExecutionPluginGroup> plugin_group_;
  std::vector<amdgpu::ComputeUnitCore *> all_cus_cache_;
  bool vm_resources_released_ = false;
  StatisticsSessionHandle statistics_;
  uint32_t statistics_gpu_index_ = 0;
  // Owned by plugin_group_; finalized before VM statistics export on every GPU.
  ExecutionStatistics *execution_statistics_ = nullptr;
};

} // namespace rocjitsu
