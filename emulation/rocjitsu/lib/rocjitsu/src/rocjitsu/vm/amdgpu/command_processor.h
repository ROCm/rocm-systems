// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/// @file command_processor.h
/// @brief Command processor (CP) component.
///
/// @details Models a CP that works with the ROCm runtime to fetch
/// and process HSA AQL packets, or consume DRM PM4 compute submissions, and
/// dispatch work to compute units.
///
/// Architecture: the CP directly owns queue state and doorbell monitoring
/// (CP hardware functions). Four sub-blocks handle distinct pipeline stages:
///   - AqlPacketProcessor: AQL framing, classification, and dependency decoding
///   - PM4 packet processing: command-stream decoding and execution in pm4/
///   - CP dispatch admission: SPI+ADC WG iteration, CU resource check, WF creation
///   - CompletionTracker: per-dispatch WG counting, in-order signal retirement
///
/// @see <a
/// href="https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/conceptual/command-processor.html">ROCm
/// CP documentation</a>

#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/aql/aql_packet_processor.h"
#include "rocjitsu/vm/amdgpu/aql/aql_packet_types.h"
#include "rocjitsu/vm/amdgpu/completion_tracker.h"
#include "rocjitsu/vm/amdgpu/cpu_dispatch_pool.h"
#include "rocjitsu/vm/amdgpu/cu/cluster_lds_multicast.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/spi.h"
#include "rocjitsu/vm/amdgpu/cu/workgroup_key.h"
#include "rocjitsu/vm/amdgpu/dispatch_entry.h"
#include "rocjitsu/vm/amdgpu/interrupt_sink.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/pm4/pm4.h"
#include "rocjitsu/vm/amdgpu/pm4/pm4_packet_types.h"

#include "simdojo/sim/component.h"
#include "util/diagnostic.h"
#include "util/result.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "rocjitsu/base/rj_compiler.h"
#ifndef HSA_LARGE_MODEL
#define HSA_LARGE_MODEL 1
#endif
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/hsa.h"
RJ_DIAGNOSTIC_POP

namespace rocjitsu {
namespace amdgpu {

class GpuVm;
class GpuVmAccess;
class CommandProcessorCloseTestAccess;
enum class VmAccessOutcome : uint8_t;
enum class QueueReconfigureStatus : uint8_t;
enum class QueueSubmissionStatus : uint8_t;
enum class QueuePrepareCloseStatus : uint8_t;
struct AtomicLoadResult;
/// @brief PM4 queue configuration admitted by one CommandProcessor.
struct Pm4QueueConfig {
  AddressSpaceHandle address_space;
  uint64_t ring_base = 0;
  uint32_t ring_size_bytes = 0;
  uint64_t consumer_pointer_address = 0;
  std::optional<uint64_t> initial_consumer_cursor = std::nullopt;
  Pm4PacketCallbacks packet_callbacks{};
};

struct QueueReconfigureRequest;

/// @brief AMDGPU command processor that dispatches wavefronts to compute units.
///
/// @details Distributes AQL dispatch packets across the registered compute units in
/// round-robin order, materializing wavefronts in configured slots on first use.
///
/// Event-driven: the CP monitors registered AQL queue doorbells via a
/// polling thread. When new AQL packets are detected, it fetches them from the
/// ring buffer, parses the kernel descriptor, and dispatches wavefronts to CUs.
///
/// Completion signals fire per-dispatch when all workgroups retire (gem5 model),
/// not on global CU idle. Signals fire in per-queue submission order.
class CommandProcessor : public simdojo::Component {
public:
  explicit CommandProcessor(std::string name,
                            simdojo::ExecMode exec_mode = simdojo::ExecMode::FUNCTIONAL);
  ~CommandProcessor() override;

  /// @brief Attach the authoritative VM and optional flat binding used by
  /// standalone/internal queues that do not provide their own address space.
  /// @details Frontend-created queues always carry an explicit handle. The
  /// default exists only to give legacy model queues the same VM path; it does
  /// not participate in numeric VMID routing.
  void set_gpu_vm(GpuVm *gpu_vm, AddressSpaceHandle default_address_space = {});
  [[nodiscard]] AddressSpaceHandle default_address_space() const { return default_address_space_; }

  /// @brief Replace the GWS store across this CP's drained compute units.
  /// @details The caller serializes topology changes. Preflights every CU and
  /// returns failure if any active CU would change stores, before
  /// updating any CU or the CP's shared owner.
  /// @param emit_error Destination for failure diagnostics.
  util::Result set_gws_device(std::shared_ptr<GwsDevice> device,
                              util::DiagnosticEmitter emit_error = {}) {
    for (ComputeUnitCore *cu : cus_) {
      if (!cu->can_set_gws_device(device)) {
        return emit_error.emit() << "Cannot replace GWS store with active waves or workgroups";
      }
    }
    for (ComputeUnitCore *cu : cus_) {
      (void)cu->set_gws_device(device);
    }
    gws_device_ = std::move(device);
    return util::Result::success();
  }
  void add_l2_cache(L2Cache *l2) {
    // Idempotent: the config-driven builder and the Xcd full constructor may
    // both attempt to register the same L2. Avoid duplicate entries so cache
    // maintenance does not flush the same L2 twice.
    if (std::ranges::find(l2_caches_, l2) == l2_caches_.end()) {
      l2_caches_.push_back(l2);
    }
  }
  void set_packed_tid(bool enabled) { packed_tid_ = enabled; }
  bool packed_tid() const { return packed_tid_; }
  /// @brief Configure launch and packet behavior derived from the GPU architecture.
  void configure_for_arch(rocjitsu::IsaFamily arch);
  void set_shared_dispatch_pool(CpuDispatchPool *pool);
  void set_dispatch_threads(uint32_t threads);
  uint32_t dispatch_threads() const { return dispatch_threads_; }
  /// @brief Update doorbell_base for all queues belonging to a process.
  /// @details Called when the doorbell page is mmap'd after queue creation.
  void set_doorbell_base(uint32_t process_id, void *base);

  using ScratchBackingResolver = std::function<uint64_t(uint32_t process_id)>;
  void set_scratch_backing_resolver(ScratchBackingResolver cb) {
    scratch_resolver_ = std::move(cb);
  }

  using ScratchBackingAllocator =
      std::function<bool(uint32_t process_id, uint64_t gpu_va, size_t size)>;
  /// Ensure the requested pool is backed before each shard admits its first wave.
  /// Requests may repeat or overlap: preserve existing storage and mappings,
  /// including live spills, and allocate only missing ranges. Wave admission
  /// still validates the access permissions of each wave's slice afterward.
  void set_scratch_backing_allocator(ScratchBackingAllocator cb) {
    scratch_allocator_ = std::move(cb);
  }

  /// Returns the time to stamp now, in the GPU clock domain of gpu_timestamp()
  /// (hsa_clock.h) for this CP's architecture.
  using ProfilingClock = std::function<uint64_t()>;
  /// @brief Take dispatch profiling timestamps from @p clock instead of the host clock.
  ///
  /// @details An extension point for out-of-tree models, such as a timing model
  /// that reports simulated time. The clock supplies the start and end stamps of
  /// completion signals, which HIP events and profilers read, and the timestamps
  /// PM4 RELEASE_MEM and COPY_DATA write. Without one, these stamp gpu_timestamp().
  ///
  /// Threads: attach the clock before this CP's queues run and do not change it
  /// while they do. The CP calls it from the thread that runs the CP, which is its
  /// engine partition's thread, or the submitting thread while the CP has no
  /// engine. Calls from one CP never overlap. CPs of other partitions or engines
  /// call concurrently, so a clock shared between CPs must synchronize itself.
  ///
  /// Values: the CP writes them as returned; it does not rebase or clamp them,
  /// except that a completion signal's end stamp is at least its start + 1.
  /// - Return non-decreasing values on one CP. HIP and profilers report the
  ///   difference of two stamps as elapsed time.
  /// - Never return less than gpu_timestamp() read when the client that reads the
  ///   stamp initialized. ROCr translates stamps with clock samples taken from the
  ///   host clock (KFD get_clock_counters), and reports a dispatch whose stamps
  ///   precede its client's first sample as having zero start and end times. A
  ///   client samples before it creates queues, so a clock that never falls behind
  ///   the host clock reading taken when the stamped queue was created is safe,
  ///   including for a client that attaches long after the engine started.
  /// - A clock shared between CPs of several engines or VMs owns their common time
  ///   base. Starting or restarting one engine must not shift the stamps that
  ///   another engine's queues are measuring.
  void set_profiling_clock(ProfilingClock clock) { profiling_clock_ = std::move(clock); }

  /// @brief The timestamp a dispatch profiling stamp taken now records: the
  /// profiling clock's, or gpu_timestamp() without one.
  uint64_t profiling_timestamp() const;

  /// @brief Number of shader engines per XCC (array_count / simd_arrays_per_engine).
  /// Used as the divisor when publishing COMPUTE_TMPRING_SIZE.WAVES so that
  /// rocm-dbgapi's scratch_memory_region does not disable private access.
  void set_scratch_wave_divisor(uint32_t se_per_xcc) {
    scratch_wave_divisor_ = se_per_xcc == 0 ? 1 : se_per_xcc;
  }

  /// @brief Configure scratch-backed wave slots independently of CU execution slots.
  void set_scratch_slots_per_cu(uint32_t slots);

  /// @brief Tell this CP where its XCD sits among the SoC's XCDs.
  ///
  /// @details @p peers lists every XCD's command processor in XCD index order and
  /// includes this one at index @p rank. A dispatch on a fanned-out queue is split
  /// so that XCD i takes the grid chunks congruent to i modulo peers.size(); the
  /// rank is the XCD's own index, not its position relative to the queue's owner,
  /// so the workgroup-to-XCD mapping does not depend on which XCD a queue landed on.
  /// @param rank This CP's XCD index.
  /// @param peers All XCD command processors of the SoC, in XCD index order.
  void set_xcd_topology(uint32_t rank, std::vector<CommandProcessor *> peers);

  /// @brief Return the physical XCC rank, or nullopt before topology assignment.
  /// @details This is the rank from set_xcd_topology(), independent of scratch overrides.
  std::optional<uint32_t> xcc_id() const {
    return xcd_peers_.empty() ? std::nullopt : std::optional<uint32_t>(xcd_rank_);
  }

  [[nodiscard]] uint64_t register_pm4_queue(Pm4QueueConfig config);
  [[nodiscard]] QueuePrepareCloseStatus
  prepare_unregister_pm4_queue_registration(uint64_t registration_id) noexcept;
  [[nodiscard]] bool unregister_pm4_queue_registration(uint64_t registration_id) noexcept;
  [[nodiscard]] QueueReconfigureStatus
  update_pm4_queue_registration(uint64_t registration_id, const QueueReconfigureRequest &request);
  [[nodiscard]] QueueSubmissionStatus notify_pm4_queue_doorbell(uint64_t registration_id,
                                                                uint64_t producer_cursor);

  /// @brief Whether this CP currently owns any AQL or PM4 queue state.
  [[nodiscard]] bool has_registered_queues() const;

  /// @brief Whether an admitted AQL entry has workgroups left to launch or a signal to publish.
  [[nodiscard]] bool has_pending_aql_dispatch_work() const;

  /// @brief Whether submitted queue work prevents a complete statistics export.
  /// @details Includes unread rings, nested command streams and retained publications.
  /// An unreadable cursor is conservatively treated as pending work.
  [[nodiscard]] bool
  has_pending_statistics_work(std::optional<uint32_t> process_id = std::nullopt,
                              std::optional<uint32_t> queue_id = std::nullopt) const;

  /// @brief Compute queues whose root ring initially processes PM4.
  /// @details Test-only visibility for cross-layer teardown assertions.
  [[nodiscard]] size_t registered_pm4_queue_count_for_test() const;

  /// @brief Override this CP's scratch XCC layout in a standalone unit test.
  void set_scratch_xcc_layout_for_test(uint32_t xcc_id, uint32_t xcc_count);

  /// @brief Register a queue and return its CP-local lifetime identity.
  /// @details Invalid layout and VM capability publication failures return zero.
  /// Replicas do not repeat capability publication.
  uint64_t register_queue(ComputeQueueConfig queue);

  /// @brief Remove only the queue incarnation identified by @p registration_id.
  [[nodiscard]] bool unregister_queue_registration(uint64_t registration_id);

  /// @brief Gracefully remove one compute registration without losing publication state.
  /// @details Busy leaves the registration live so its owner thread can resume
  /// retryable cursor or completion publication. Faulted preserves terminal
  /// publication state for explicit force-cancel/reset handling.
  [[nodiscard]] QueuePrepareCloseStatus
  prepare_unregister_queue_registration(uint64_t registration_id) noexcept;

  /// @brief Stop pending execution once committed queue publication is complete.
  [[nodiscard]] QueuePrepareCloseStatus
  prepare_preempt_queue_registration(uint64_t registration_id) noexcept;

  /// @brief Remove one registration under the binding's close policy.
  [[nodiscard]] QueuePrepareCloseStatus
  prepare_close_queue_registration(uint64_t registration_id, QueueCloseMode mode) noexcept;

  /// @brief Register one DRM indirect-buffer submission queue.
  [[nodiscard]] bool register_drm_queue(ComputeQueueConfig config);
  /// @brief Cancel DRM work before its frontend revokes the process VM binding.
  void unregister_drm_queues(uint32_t process_id);
  void unregister_drm_queue(uint32_t queue_id, uint32_t process_id);
  /// @brief Enqueue a DRM submission; return false if its queue is missing, non-DRM, or faulted.
  [[nodiscard]] bool submit_pm4(uint32_t queue_id, uint32_t process_id, Pm4Submission submission);
  /// @brief Remove the queue currently identified by the legacy routing tuple.
  void unregister_queue(uint32_t queue_id, uint32_t process_id);
  void set_queue_cu_selection(uint32_t queue_id, uint32_t process_id,
                              const QueueCuSelection &enabled_cus);

  /// Select CUs for a live owner registration and its fanout replicas.
  [[nodiscard]] QueueCuSelectionStatus
  set_registered_queue_cu_selection(uint64_t registration_id, const QueueCuSelection &selection);

  /// @brief Enqueue a doorbell for a specific queue registration without waiting on execution.
  void notify_queue_doorbell(uint64_t registration_id, uint64_t value);

  /// @brief Take one XCD's share of a dispatch fanned out by a peer XCD.
  ///
  /// @details Thread-safe, and safe to call from another partition's thread while
  /// the caller holds its own CP's hw_queue_mutex_: the shard is parked in an inbox
  /// guarded by a leaf mutex and the CP is woken through the engine's cross-thread
  /// event queue rather than dispatched inline. The shard reaches the queue state
  /// when this CP next drains the inbox on its own thread.
  /// @param shard The share of the grid this XCD is to run.
  void accept_fanout_shard(DispatchEntry shard);
  [[nodiscard]] bool update_queue(uint32_t queue_id, uint32_t process_id, uint64_t ring_base_va,
                                  uint32_t ring_size, uint32_t queue_percentage);
  /// @brief Reconfigure a queue incarnation and propagate its state to fanout replicas.
  /// @details A fanout owner must be called without any CP queue mutex already held:
  /// peer propagation acquires peer locks after releasing the owner's mutation lock.
  /// Busy reflects entries/publications on the ring owner; replicas never access
  /// packet slots or publish its consumer pointer.
  [[nodiscard]] QueueReconfigureStatus
  reconfigure_queue_registration(uint64_t registration_id, const QueueReconfigureRequest &request);
  /// @brief Compatibility update returning true for Applied or Disabled.
  [[nodiscard]] bool update_queue_registration(uint64_t registration_id, uint64_t ring_base_va,
                                               uint32_t ring_size, uint32_t queue_percentage);
  void set_queue_debug_suspended(uint32_t queue_id, uint32_t process_id, bool suspended,
                                 bool resolve_exception = false);
  bool signal_queue_exception(uint32_t queue_id, uint32_t process_id, uint64_t status,
                              bool publish_interrupt = true);
  /// @brief Publish a prepared queue exception without entering any CU.
  /// @details The caller must first stop every queue replica with
  /// signal_queue_exception(..., false). This operation is safe to serialize
  /// under a driver status-publication mutex because it cannot flush CU
  /// notifications back into the driver. With wait_for_ack=false, success
  /// means the status and software event were published, not consumed by ROCr.
  bool publish_queue_exception(uint32_t queue_id, uint32_t process_id, uint64_t status,
                               bool wait_for_ack = true);

  void set_plugin_group(std::shared_ptr<ExecutionPluginGroup> pg) {
    plugin_group_ = pg ? pg : ExecutionPluginGroup::empty_group();
    if (completion_) {
      completion_->set_plugin_group(plugin_group_);
    }
  }

  void add_spi(ShaderProcessorInput *spi);

  /// @brief Attach a CU during topology construction, before execution starts.
  /// @details The CU must be compatible with the CP's GWS store.
  void add_compute_unit(ComputeUnitCore *cu) {
    assert((!gws_device_ || cu->can_set_gws_device(gws_device_)) &&
           "CU must accept the CP's GWS store during construction");
    auto port_id = static_cast<simdojo::PortID>(dispatch_ports_.size());
    auto port = std::make_unique<simdojo::Port>("req_" + cu->name(), port_id, this,
                                                simdojo::PortDirection::OUT,
                                                simdojo::PortProtocol::DISPATCH);
    dispatch_ports_.push_back(add_port(std::move(port)));
    cus_.push_back(cu);
    if (configured_scratch_slots_per_cu_ != 0) {
      cu->set_scratch_slots_per_cu(configured_scratch_slots_per_cu_);
    }
    scratch_shader_engine_count_ =
        std::max(scratch_shader_engine_count_, cu->shader_engine_id() + 1);
    scratch_waves_per_se_ =
        std::max(scratch_waves_per_se_, cu->scratch_scoreboard_base() + cu->scratch_slots_per_cu());
    set_cu_dispatch_driver(*cu);
    if (auto rank = xcc_id()) {
      cu->set_xcc_id(*rank);
    }
    cu->set_queue_fault_sink(&queue_fault_sink_);
    cu->set_cluster_operations(&cluster_operations_);
    cu->set_shader_engine_scratch_operations(&shader_engine_scratch_operations_);
    bind_retirement(*cu);
    cu->set_gpu_vm(gpu_vm_);
    // Forward the shared GWS store (like set_gpu_vm above) so a CU added after the
    // store was wired joins it too; null leaves the CU on its private default store.
    if (gws_device_) {
      cu->set_gws_device(gws_device_);
    }
    cu->set_on_idle([this]() { on_cu_idle(); });
    cu->set_on_pool_ready([this, cu]() { on_cu_pool_ready(cu); });
    on_cu_pool_ready(cu);
  }

  void startup() override;
  void shutdown() override;
  bool step() override;
  simdojo::Event *doorbell_event() { return &doorbell_event_; }

  /// @brief WG completion notification from CU refcount reaching zero.
  void notify_wg_complete(uint32_t dispatch_id, uint32_t wg_id,
                          ShaderProcessorInput *issuer = nullptr);

  /// @brief Cancel all replicas of a failed queue, then request engine exit.
  /// @details Thread-safe publication; callbacks and cancellation execute on
  /// each CP's engine partition after its current worker batch rejoins.
  /// Used by GWS failures. Exit is requested only after every replica
  /// acknowledges cancellation, so callers must not request it themselves.
  void notify_execution_failure(uint32_t queue_id, uint32_t process_id, std::string reason);

  /// @brief Terminate a dispatch after a CU observes a non-retryable VM fault.
  /// @details The caller must have released the CU wave-state lock. The owning
  /// queue and every fan-out replica are halted, resident work is cancelled,
  /// and normal dispatch completion is suppressed.
  void notify_dispatch_vm_fault(uint32_t queue_id, uint32_t process_id, uint64_t dispatch_id,
                                VmAccessOutcome outcome);

  /// @brief Fault a dispatch's queue without publishing successful completion.
  /// @details Called outside the CU wave-state lock. Cancels all outstanding
  /// dispatches, including earlier admitted work, and every fan-out replica.
  /// This method does not request engine exit or wait for peer cancellation.
  /// A fatal instruction caller requests exit before this notification;
  /// shutdown() then drains any peer cancellations still pending. Failure
  /// sources that require engine termination must request it themselves, or
  /// use notify_execution_failure() to wait for all replica acknowledgements.
  void notify_dispatch_failure(uint32_t queue_id, uint32_t process_id, uint64_t dispatch_id);

  void set_workgroup_id_offset(uint32_t offset) { workgroup_id_offset_ = offset; }

  [[nodiscard]] size_t dispatched_count() const { return total_dispatched_; }

  /// @brief Total workgroups this CP has placed on its own XCD's compute units.
  /// @details Distinct from dispatched_count(), which counts AQL packets. This is
  /// a lifetime running total, not a per-dispatch figure: to see how one grid was
  /// spread, snapshot every XCD's counter before the dispatch and diff afterwards.
  ///
  /// Atomic because the increment happens on the dispatch path under
  /// hw_queue_mutex_ while SoC::dispatched_workgroups_per_xcd() reads every XCD's
  /// counter without that lock. Relaxed ordering is enough: this is a cumulative
  /// statistic, not a synchronization point.
  [[nodiscard]] uint64_t dispatched_workgroups() const {
    return dispatched_workgroups_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] size_t next_cu_index() const { return next_cu_; }

  /// @brief Where this XCD places its next workgroups among its shader engines.
  struct ShaderEnginePlacement {
    size_t next_spi = 0; ///< SPI that receives the next workgroup or cluster.
    /// Per SPI, where its next cluster starts: an index into spi_visible_cus()
    /// of that SPI, or 0 if it has none.
    std::vector<size_t> cluster_cursors;
    /// Per SPI, the CU in its own order where its search for a CU for the next
    /// ordinary workgroup starts (ShaderProcessorInput::cu_cursor()).
    std::vector<size_t> cu_cursors;
    /// Per SPI, the WGP where its search for a WGP for the next WGP-mode
    /// workgroup starts (ShaderProcessorInput::wgp_cursor()).
    std::vector<size_t> wgp_cursors;
    /// Per SPI, the half, 0 or 1, of a WGP that its next WGP-mode workgroup
    /// tries first (ShaderProcessorInput::wgp_half_cursor()).
    std::vector<uint32_t> wgp_half_cursors;

    bool operator==(const ShaderEnginePlacement &) const = default;
  };

  /// @brief This XCD's shader-engine placement, for checkpointing.
  [[nodiscard]] ShaderEnginePlacement shader_engine_placement() const {
    ShaderEnginePlacement placement{.next_spi = next_spi_,
                                    .cluster_cursors = spi_cluster_cursors_,
                                    .cu_cursors = {},
                                    .wgp_cursors = {},
                                    .wgp_half_cursors = {}};
    for (const ShaderProcessorInput *spi : spis_) {
      placement.cu_cursors.push_back(spi->cu_cursor());
      placement.wgp_cursors.push_back(spi->wgp_cursor());
      placement.wgp_half_cursors.push_back(spi->wgp_half_cursor());
    }
    return placement;
  }

  /// @brief Restore a placement that shader_engine_placement() returned on
  /// the same topology, before any workgroup is placed.
  /// @returns false, changing nothing, if @p placement does not name an
  ///          existing SPI as the next one, and per SPI one cluster cursor that
  ///          names one of its CP-visible CUs, one CU cursor that names one of
  ///          its CUs, one WGP cursor that names one of its WGPs, and one WGP
  ///          half cursor of 0 or 1.
  bool restore_shader_engine_placement(const ShaderEnginePlacement &placement) {
    if (placement.cluster_cursors.size() != spis_.size() ||
        placement.cu_cursors.size() != spis_.size() ||
        placement.wgp_cursors.size() != spis_.size() ||
        placement.wgp_half_cursors.size() != spis_.size() ||
        (spis_.empty() ? placement.next_spi != 0 : placement.next_spi >= spis_.size())) {
      return false;
    }
    // An SPI without CUs or WGPs keeps its cursor at 0.
    const auto names_one_of = [](size_t cursor, size_t count) {
      return count == 0 ? cursor == 0 : cursor < count;
    };
    for (size_t i = 0; i < spis_.size(); ++i) {
      if (!names_one_of(placement.cluster_cursors[i], spi_visible_cus(i).size()) ||
          !names_one_of(placement.cu_cursors[i], spis_[i]->compute_units().size()) ||
          !names_one_of(placement.wgp_cursors[i], spis_[i]->wgp_count()) ||
          placement.wgp_half_cursors[i] > 1) {
        return false;
      }
    }
    next_spi_ = placement.next_spi;
    spi_cluster_cursors_ = placement.cluster_cursors;
    for (size_t i = 0; i < spis_.size(); ++i) {
      spis_[i]->set_cu_cursor(placement.cu_cursors[i]);
      spis_[i]->set_wgp_cursor(placement.wgp_cursors[i], placement.wgp_half_cursors[i]);
    }
    return true;
  }

  /// Return the next id after wiring this XCD into its SoC.
  [[nodiscard]] uint32_t next_dispatch_id_for_topology(uint32_t rank, uint32_t count) const {
    return dispatch_id_base_ == rank + 1 && dispatch_id_stride_ == count ? next_dispatch_id_
                                                                         : rank + 1;
  }

  /// Restore this XCD's sequence before queues can allocate new dispatch ids.
  bool restore_dispatch_id_sequence(uint32_t rank, uint32_t count, uint32_t next) {
    if (rank >= count || next < rank + 1 || (next - rank - 1) % count != 0) {
      return false;
    }
    dispatch_id_base_ = rank + 1;
    dispatch_id_stride_ = count;
    next_dispatch_id_ = next;
    return true;
  }

  /// @brief Number of entries (@p queue_id, @p process_id) accepted on this CP.
  ///
  /// @details Test-only. Acceptance is recorded at the queue's single ordered push
  /// site under this CP's queue mutex and read AFTER a run. Unlike queue depth, the
  /// count does not depend on whether a peer retires an earlier entry before the
  /// next one arrives.
  [[nodiscard]] size_t accepted_entry_count_for_test(uint32_t queue_id, uint32_t process_id) {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    const ComputeQueueRecord *queue_state = find_compute_queue(queue_id, process_id);
    return queue_state == nullptr ? 0 : queue_state->accepted_entries;
  }

  /// @brief Kinds of the first two entries accepted on this CP for the queue.
  /// @details Test-only. The order matches the queue's ordered push site.
  [[nodiscard]] std::array<DispatchPacketKind, 2>
  first_accepted_entry_kinds_for_test(uint32_t queue_id, uint32_t process_id) {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    const ComputeQueueRecord *queue_state = find_compute_queue(queue_id, process_id);
    return queue_state == nullptr ? std::array<DispatchPacketKind, 2>{}
                                  : queue_state->first_accepted_entry_kinds;
  }

  /// @brief Compute queues registered with this CP, including fan-out replicas.
  ///
  /// @details Test-only. Whether a queue is present here as an owner or as a
  /// replica is an internal placement detail, not something production code
  /// should branch on.
  [[nodiscard]] size_t registered_queue_count_for_test() const {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    return compute_queues_.size();
  }

  [[nodiscard]] std::optional<bool> queue_uses_kfd_abi_for_test(uint32_t queue_id,
                                                                uint32_t process_id) const {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    const std::vector<ComputeQueueRecord>::const_iterator queue =
        std::ranges::find_if(compute_queues_, [&](const ComputeQueueRecord &candidate) {
          return candidate.queue_id == queue_id && candidate.process_id == process_id;
        });
    return queue == compute_queues_.end() ? std::nullopt
                                          : std::optional<bool>(queue->uses_kfd_queue_abi);
  }

  /// @brief Address-space identity retained by one registered queue.
  /// @details Test-only. Numeric process ids remain routing metadata and cannot
  /// prove that queue fan-out preserved the generation-safe VM identity.
  [[nodiscard]] AddressSpaceHandle queue_address_space_for_test(uint32_t queue_id,
                                                                uint32_t process_id) const {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    const std::vector<ComputeQueueRecord>::const_iterator queue =
        std::ranges::find_if(compute_queues_, [&](const ComputeQueueRecord &candidate) {
          return candidate.queue_id == queue_id && candidate.process_id == process_id;
        });
    return queue == compute_queues_.end() ? AddressSpaceHandle{} : queue->address_space;
  }

  /// @brief Numeric identity namespace retained by a registered queue.
  [[nodiscard]] std::optional<ProcessIdentityKind>
  queue_process_identity_kind_for_test(uint32_t queue_id, uint32_t process_id) const {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    const auto queue = std::ranges::find_if(compute_queues_, [&](const ComputeQueueRecord &entry) {
      return entry.queue_id == queue_id && entry.process_id == process_id;
    });
    return queue == compute_queues_.end() ? std::nullopt
                                          : std::optional(queue->process_identity_kind);
  }

  /// @brief Address-space identity carried by the first accepted queue entry.
  /// @details Test-only. The bounded history in ComputeQueueRecord lets fan-out tests
  /// inspect an entry after it has retired without retaining production work.
  [[nodiscard]] AddressSpaceHandle first_accepted_address_space_for_test(uint32_t queue_id,
                                                                         uint32_t process_id) {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    const ComputeQueueRecord *queue_state = find_compute_queue(queue_id, process_id);
    return queue_state == nullptr ? AddressSpaceHandle{}
                                  : queue_state->first_accepted_address_space;
  }

  template <typename Fn> void with_queue_lock_for_test(Fn &&fn) {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    std::forward<Fn>(fn)();
  }

  void drain_doorbell_inbox_for_test() { drain_doorbell_inbox(); }

  [[nodiscard]] std::optional<uint64_t>
  queue_last_doorbell_for_test(uint64_t registration_id) const {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    const std::vector<ComputeQueueRecord>::const_iterator queue =
        std::ranges::find(compute_queues_, registration_id, &ComputeQueueRecord::registration_id);
    return queue == compute_queues_.end() ? std::nullopt
                                          : std::optional<uint64_t>(queue->last_doorbell);
  }

  /// @brief Host-accessible queues this CP polls, excluding fan-out replicas.
  ///
  /// @details Test-only, and the count form of polls_kfd_queues(): replication
  /// makes every CP hold a host-accessible queue, so this is what says whether a
  /// CP still has a ring of its own to read after another CP's queue is
  /// destroyed. Deliberately narrower than "queues this CP owns" -- a queue
  /// registered directly against this CP by a test is owned by it but is not
  /// host-accessible, so it is not counted here.
  [[nodiscard]] size_t polled_kfd_queue_count_for_test() const {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    size_t polled = 0;
    for (const ComputeQueueRecord &queue : compute_queues_) {
      polled +=
          (queue.doorbell_mode == QueueDoorbellMode::HostPolled && !queue.fanout_replica) ? 1 : 0;
    }
    return polled;
  }

  /// @brief Step a dispatch id within one XCD's residue class.
  ///
  /// @details Public and static only so the wrap can be pinned by a test: it is
  /// otherwise ~2^29 dispatches away, and the case that matters is a
  /// non-power-of-two XCD count, where running off the end of uint32_t would
  /// interleave the classes and let two XCDs mint the same id.
  /// @param current The id just handed out.
  /// @param base First id of this XCD's class, where the sequence restarts.
  /// @param stride Number of participating XCDs.
  /// @returns The next id in the same class.
  [[nodiscard]] static uint32_t step_dispatch_id(uint32_t current, uint32_t base, uint32_t stride) {
    if (current > std::numeric_limits<uint32_t>::max() - stride) {
      return base;
    }
    return current + stride;
  }

  const std::vector<simdojo::Port *> &dispatch_ports() const { return dispatch_ports_; }
  const std::vector<ComputeUnitCore *> &compute_units() const { return cus_; }

  /// @brief Exclusive bound on a shader engine's scratch scoreboard IDs: the
  /// extent of the CUs' fixed ID ranges (set_scratch_slots_per_cu()).
  uint32_t scratch_waves_per_se() const { return scratch_waves_per_se_; }

  /// @brief Return LDS targets selected by a cluster multicast mask.
  /// @details Resolve targets only after all cluster peers have been admitted.
  /// Dispatch plugin callbacks may run before cluster admission is complete.
  std::vector<ClusterLdsTarget> cluster_lds_targets(uint32_t dispatch_id, uint32_t wg_id,
                                                    uint32_t mcast_mask);

  /// @brief Test-only view of the doorbell monitor lifecycle flag.
  ///
  /// @details Exposes doorbell_running_ so a regression test can observe the
  /// monitor stopping after the last polled queue is destroyed and restarting
  /// when a new one registers. Polled, not host-accessible: the monitor stops as
  /// soon as this CP owns no ring of its own, which can leave host-accessible
  /// fan-out replicas registered behind it. Read under doorbell_thread_mutex_ so
  /// it never races monitor teardown or ensure_doorbell_monitor().
  [[nodiscard]] bool doorbell_monitor_running_for_test() {
    std::lock_guard<std::mutex> lock(doorbell_thread_mutex_);
    return doorbell_running_;
  }
  /// @brief Test-only check that teardown reaped the monitor's thread handle.
  [[nodiscard]] bool doorbell_monitor_joinable_for_test() {
    std::lock_guard<std::mutex> lock(doorbell_thread_mutex_);
    return doorbell_thread_.joinable();
  }

  /// @brief Test-only view of one queue's debugger suspension gate.
  [[nodiscard]] bool queue_debug_suspended_for_test(uint32_t queue_id, uint32_t process_id) {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    std::vector<ComputeQueueRecord>::iterator queue =
        std::ranges::find_if(compute_queues_, [&](const ComputeQueueRecord &candidate) {
          return candidate.queue_id == queue_id && candidate.process_id == process_id;
        });
    return queue != compute_queues_.end() && queue->debug_suspended;
  }

  [[nodiscard]] bool queue_runtime_suspended_for_test(uint32_t queue_id, uint32_t process_id) {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    std::vector<ComputeQueueRecord>::iterator queue =
        std::ranges::find_if(compute_queues_, [&](const ComputeQueueRecord &candidate) {
          return candidate.queue_id == queue_id && candidate.process_id == process_id;
        });
    return queue != compute_queues_.end() && queue->runtime_suspended;
  }

  [[nodiscard]] bool queue_faulted_for_test(uint32_t queue_id, uint32_t process_id) const {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    const std::vector<ComputeQueueRecord>::const_iterator queue =
        std::ranges::find_if(compute_queues_, [&](const ComputeQueueRecord &candidate) {
          return candidate.queue_id == queue_id && candidate.process_id == process_id;
        });
    return queue != compute_queues_.end() && queue->faulted;
  }

  [[nodiscard]] bool has_dispatch_for_test(uint32_t queue_id, uint32_t process_id,
                                           uint64_t dispatch_id) {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    const ComputeQueueRecord *state = find_compute_queue(queue_id, process_id);
    return state != nullptr &&
           std::ranges::any_of(state->entries, [dispatch_id](const DispatchEntry &entry) {
             return entry.dispatch_id == dispatch_id;
           });
  }

  /// @brief Whether a completed dispatch retained its scoped cache flush after a retry.
  /// @details Test-only. The queued entry and ordinary VM snapshot remain live while
  /// the blocked flush has not published the grid share or completion signal.
  [[nodiscard]] bool completion_flush_retry_pending_for_test(uint32_t queue_id,
                                                             uint32_t process_id) {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    const ComputeQueueRecord *state = find_compute_queue(queue_id, process_id);
    if (state == nullptr || !state->publication_retry_pending || state->entries.empty()) {
      return false;
    }
    const DispatchEntry &head = state->entries.front();
    return head.fully_completed() && !head.grid_share_published &&
           static_cast<bool>(head.completion_publication.flush_access);
  }

  void drain_fanout_inbox_for_test() {
    drain_dispatch_fault_inbox();
    drain_fanout_inbox();
  }

  [[nodiscard]] bool queue_exception_suspended_for_test(uint32_t queue_id, uint32_t process_id) {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    auto queue =
        std::find_if(compute_queues_.begin(), compute_queues_.end(), [&](const auto &candidate) {
          return candidate.queue_id == queue_id && candidate.process_id == process_id;
        });
    return queue != compute_queues_.end() && queue->exception_suspended;
  }

  /// @brief Test-only count of executed command-processor doorbell passes.
  [[nodiscard]] uint64_t doorbell_handle_count_for_test() const {
    return doorbell_handle_count_.load(std::memory_order_relaxed);
  }
  bool schedule_retry_event_for_test() { return schedule_retry_event(); }

  /// @brief Override the wall-clock ROCr acknowledgment deadline in timeout tests.
  void set_runtime_exception_ack_timeout_for_testing(std::chrono::milliseconds timeout) {
    std::lock_guard<std::recursive_mutex> lock(hw_queue_mutex_);
    runtime_exception_ack_timeout_ = timeout;
  }

private:
  friend class CommandProcessorCloseTestAccess;
  friend class CommandProcessorPlacementTestAccess;
  friend class CommandProcessorCacheTestAccess;

  class QueueRegistrationTransaction {
  public:
    explicit QueueRegistrationTransaction(CommandProcessor &owner);
    QueueRegistrationTransaction(const QueueRegistrationTransaction &) = delete;
    QueueRegistrationTransaction &operator=(const QueueRegistrationTransaction &) = delete;
    ~QueueRegistrationTransaction();

  private:
    CommandProcessor *owner_ = nullptr;
  };

  uint64_t register_queue(ComputeQueueConfig queue, bool fanout_replica);
  [[nodiscard]] QueuePrepareCloseStatus close_queue_registration(uint64_t registration_id,
                                                                 QueueCloseMode mode) noexcept;

  struct DispatchLaunchMetadata {
    std::array<uint32_t, 4> scratch_resource_descriptor{};
    uint64_t write_dispatch_id = 0;
  };

  struct KernelDescriptorReadResult {
    VmAccessOutcome outcome;
    rocjitsu::amdhsa::kernel_descriptor_t descriptor{};
  };

  class ClusterWorkgroupPlacement;
  class ClusterBarrierState;

  /// @brief Workgroup placement progress and any terminal local failure.
  struct DispatchWorkgroupResult {
    uint32_t dispatched = 0;
    VmAccessOutcome outcome;
  };

  /// @brief Initialize a wavefront's registers per the AMDHSA ABI.
  [[nodiscard]] VmAccessOutcome init_wavefront_regs(ComputeUnitCore *cu, Wavefront *wf,
                                                    const DispatchEntry &entry,
                                                    uint32_t global_wg_id, uint32_t wf_index_in_wg);

  void handle_doorbell(simdojo::Tick timestamp);

  /// @brief Re-arm a re-check of a queue stalled on an unsatisfied external wait
  /// (for example, a barrier or dependency signal).
  /// @details Runs on the engine thread. When a doorbell poll thread is monitoring
  /// this CP (host-accessible/KFD queues), it sets stall_pending_ so the poll thread
  /// re-nudges the idle engine at its 100us cadence. The poller coalesces those
  /// notifications and schedules them for the following tick so they cannot starve
  /// device work already queued there. Internal test queues have no poll thread and
  /// are driven by engine->run()/step(), so there the re-check must be kept alive by
  /// one engine-owned stall event at @p now plus the current backoff. A shorter
  /// deadline supersedes that event; repeated later requests are coalesced. Real
  /// doorbells remain independent so they can wake the CP immediately.
  void arm_stall_recheck(simdojo::Tick now);

  /// @brief Re-arm a re-check while this CP holds a shard whose grid is still
  /// running on another XCD.
  /// @details Caller MUST hold hw_queue_mutex_ and MUST be on this CP's own
  /// partition thread. No-op unless a queue head is a share this XCD has
  /// finished but the grid has not retired device-wide.
  void arm_grid_wait_recheck();

  /// @brief Fetch AQL packets from a single AQL queue.
  void fetch_from_queue(ComputeQueueRecord &queue, simdojo::Tick now);

  /// @brief Write back L2 and invalidate scalar, vector and instruction caches.
  /// @details Scalar and vector L1 are write-through and only need
  /// invalidation. A supplied address space limits L2 maintenance to its VMID;
  /// otherwise all L2 lines are published under their owning VMIDs. If the supplied
  /// address space cannot be looked up, returns Faulted without touching any cache.
  /// Otherwise, returns the first incomplete L2 outcome after visiting every L2
  /// and invalidating L1/I$.
  /// Successful writebacks remain published; failed dirty lines remain for retry.
  /// Requires hw_queue_mutex_ and joined CU workers. CU maintenance takes each
  /// CU's mutex to serialize with runtime snapshots, without delivering
  /// notifications that could re-enter the CP and invalidate queue or dispatch
  /// references.
  [[nodiscard]] VmAccessOutcome flush_gpu_caches(AddressSpaceHandle address_space = {});

  /// @brief Ask ROCr to provision scratch while leaving the head packet unconsumed.
  [[nodiscard]] AqlAdmissionResult request_dynamic_scratch(ComputeQueueRecord &queue,
                                                           const GpuVmAccess &transaction_access,
                                                           uint64_t packet_index, uint64_t status);

  /// @brief Advertise and maintain ROCr's amd_queue_v2_t scratch-reclaim contract.
  [[nodiscard]] VmAccessOutcome
  publish_async_scratch_capability(const ComputeQueueRecord &queue) const;
  [[nodiscard]] VmAccessOutcome record_async_scratch_use(const ComputeQueueRecord &queue,
                                                         const GpuVmAccess &access,
                                                         uint64_t packet_index,
                                                         bool alternate) const;

  /// @brief Invalidate the admitted AQL slot before publishing its consumer cursor.
  [[nodiscard]] VmAccessOutcome retire_aql_packet(ComputeQueueRecord &queue,
                                                  const DispatchEntry &entry);
  /// @brief Hold retirement until ROCr acknowledges a use-once scratch reclaim.
  [[nodiscard]] VmAccessOutcome gate_dispatch_retirement(ComputeQueueRecord &queue,
                                                         const DispatchEntry &entry);
  [[nodiscard]] VmAccessOutcome advance_scratch_reclaim(ComputeQueueRecord &queue,
                                                        const DispatchEntry &entry);

  /// @brief Build and admit one normalized AQL kernel-dispatch packet.
  /// @param packet_index Absolute AQL ring index for debugger correlation.
  [[nodiscard]] AqlAdmissionResult
  admit_kernel_dispatch(const hsa_kernel_dispatch_packet_t &packet, ComputeQueueRecord &queue,
                        const GpuVmAccess &transaction_access, uint64_t packet_address,
                        uint32_t ring_slot, uint64_t packet_index = 0,
                        ClusterDispatchShape cluster_shape = {});

  /// @brief Commit the typed action produced by AqlPacketProcessor.
  [[nodiscard]] AqlAdmissionResult admit_aql_packet(const AqlPacketProcessRequest &request,
                                                    AqlPreparedPacket prepared);

  [[nodiscard]] KernelDescriptorReadResult
  read_kernel_descriptor(const GpuVmAccess &transaction_access, uint64_t kernel_object) const;
  /// @brief Dispatch workgroups from an entry and preserve a local terminal fault.
  /// @details Resource reservations are rolled back before a non-complete outcome
  /// is returned. The caller must then fault the dispatch without retaining a
  /// reference into the queue entry container across that operation.
  [[nodiscard]] DispatchWorkgroupResult dispatch_workgroups(DispatchEntry &entry);
  /// @brief The compute units of SPI @p spi_index that this CP dispatches to,
  /// in the SPI's order.
  [[nodiscard]] std::vector<ComputeUnitCore *> spi_visible_cus(size_t spi_index) const;
  [[nodiscard]] bool execute_aql_pm4(ComputeQueueRecord &queue, DispatchEntry &entry,
                                     simdojo::Tick now);
  void cancel_queue_dispatches(const ComputeQueueRecord &queue);
  void reset_ordered_ids(const ComputeQueueRecord &queue);
  void fail_pm4_queue(ComputeQueueRecord &queue, Pm4DispatchState &qs);
  void complete_failed_queue(ComputeQueueRecord &queue);
  void drain_pending_queue_failures();
  void fetch_pm4(ComputeQueueRecord &queue, Pm4DispatchState &qs, simdojo::Tick now);
  util::Result dispatch_pm4(const ComputeQueueRecord &queue, Pm4DispatchState &qs,
                            const std::array<uint32_t, 4> &dimensions,
                            util::DiagnosticEmitter emit_error);
  void service_command_streams(simdojo::Tick now);
  void service_pm4_ring(ComputeQueueRecord &queue, simdojo::Tick now);

  /// @brief Split a dispatch across the SoC's XCDs, keeping this XCD's share.
  ///
  /// @details Narrows @p dp to this XCD's share and hands the remaining shares to
  /// the peer XCDs, all sharing one GridCompletion so the completion signal fires
  /// once. Does nothing when the SoC has a single XCD.
  ///
  /// Every XCD gets an entry even when the CU mask excludes it or the grid
  /// gives it no workgroups. An empty share keeps the replicas' queues in step with
  /// the owner's for the packets that are replicated, and barrier_satisfied()
  /// reads that ordering from the entries sitting ahead of a barrier'd packet;
  /// skipping the empty ones would leave a replica with a shorter prefix than the
  /// owner and let it start a barrier'd packet while a sibling was still running
  /// the one before it. Packets that run no shader are copied across as well, by
  /// replicate_non_kernel_entry(), so a replica's entry list is the owner's whole
  /// sequence rather than a subsequence of it.
  void fan_out_dispatch(DispatchEntry &dp, const DispatchLaunchMetadata &launch_metadata);
  /// @brief Test whether this XCD could hold one workgroup of @p entry, or one
  /// whole cluster within a single shader engine, if its CUs were idle.
  /// @details Considers only CUs that dispatch_may_use_cu() accepts, with their
  /// wave-slot, scratch-slot, LDS, and per-SIMD VGPR limits. The CUs of a
  /// shader engine that share its scratch IDs hold together no more waves than
  /// it has IDs below the dispatch's limit. A WGP-mode workgroup needs a WGP
  /// that ShaderProcessorInput::can_place_wgp_workgroups() accepts.
  [[nodiscard]] bool fits_when_idle(const DispatchEntry &entry) const;

  /// @brief Give every peer XCD a copy of a packet that runs no shader.
  ///
  /// @details A kernel dispatch is split across the XCDs, but a barrier or an IB
  /// has no workgroups to split -- what the peers need is the entry itself. The
  /// ordering barrier_satisfied() reads from the entries sitting ahead of a
  /// barrier'd packet is only device-wide if every XCD sees the same packets, so a
  /// replica that skipped these would hold a strict subsequence of the owner's list
  /// and could start a barrier'd packet while the owner still had an unretired one
  /// in front of its own copy.
  ///
  /// The copy carries no completion signal. A packet is owed exactly one, and the
  /// XCD that read it keeps that duty, exactly as it does for a kernel shard.
  void replicate_non_kernel_entry(const DispatchEntry &dp);

  void accept_fanout_shard(DispatchEntry shard, DispatchLaunchMetadata launch_metadata);

  /// @brief Move shards handed over by peer XCDs into their queue states.
  /// @details Runs on this CP's own thread, under hw_queue_mutex_. Kept separate
  /// from accept_fanout_shard() so that no CP ever takes a peer's hw_queue_mutex_.
  void drain_fanout_inbox();

  struct DispatchFaultNotification {
    uint32_t queue_id = 0;
    uint32_t process_id = 0;
    uint64_t dispatch_id = 0;
    std::function<void()> on_cancelled = {};
  };
  void accept_dispatch_fault(DispatchFaultNotification fault);
  void drain_dispatch_fault_inbox();

  /// @brief Schedule a doorbell on every XCD of the SoC, this one included.
  /// @details Used when a dispatch retires device-wide: the XCD holding the
  /// completion signal may be parked with nothing left to rouse it, and a peer may
  /// be parked behind a barrier bit this dispatch was blocking. Replicas run no
  /// doorbell poll thread of their own, so nothing else would re-examine them.
  void wake_all_xcds();

  /// @brief Allocate a dispatch id unique across every XCD of the SoC.
  ///
  /// @details Fan-out copies a dispatch id onto peer XCDs, and completion
  /// bookkeeping (notify_wg_complete, the cluster placement keys, the CU's
  /// per-workgroup refcounts) looks entries up by that id. If two XCDs could mint
  /// the same id, a peer holding a shard of one dispatch and an own dispatch with
  /// the same id would credit workgroup completions to whichever it found first.
  /// Seeding each CP at its XCD rank and stepping by the XCD count keeps the id
  /// spaces disjoint without a shared counter: each XCD owns one residue class
  /// modulo the XCD count.
  ///
  /// The wrap is explicit rather than left to the type. Letting the counter run
  /// off the end of uint32_t preserves disjointness only when the XCD count
  /// divides 2^32, and XcdShard deliberately accepts any count >= 1, so the two
  /// contracts would disagree for a non-power-of-two topology -- after the wrap
  /// the classes interleave and two XCDs mint the same id. Returning to the base
  /// of this XCD's own class keeps them disjoint for every count. It is ~2^29
  /// dispatches per XCD away in any case.
  uint32_t allocate_dispatch_id() {
    const uint32_t id = next_dispatch_id_;
    next_dispatch_id_ = step_dispatch_id(next_dispatch_id_, dispatch_id_base_, dispatch_id_stride_);
    return id;
  }

  /// @brief Locate the queue state for a (queue_id, process_id) pair.
  /// @returns Pointer into compute_queues_, or null when not registered. Caller
  /// must hold hw_queue_mutex_ and must not use the result across a registration
  /// change.
  ComputeQueueRecord *find_compute_queue(uint32_t queue_id, uint32_t process_id);

  void register_cluster_workgroup(const DispatchEntry &entry, uint32_t local_wg_id,
                                  uint32_t global_wg_id, ComputeUnitCore *cu, uint32_t lds_base);
  bool cluster_barrier_signal(Wavefront &wf, int32_t barrier_id);
  uint32_t cluster_barrier_state(const Wavefront &wf, int32_t barrier_id,
                                 uint32_t allocation_blocks) const;
  bool cluster_barrier_valid(const Wavefront &wf, int32_t barrier_id) const;
  bool find_valid_cluster_barrier_locked(const Wavefront &wf, int32_t barrier_id,
                                         ClusterWorkgroupPlacement *&placement,
                                         ClusterBarrierState *&barriers);
  bool find_valid_cluster_barrier_locked(const Wavefront &wf, int32_t barrier_id,
                                         const ClusterWorkgroupPlacement *&placement,
                                         const ClusterBarrierState *&barriers) const;
  void drain_pending_cluster_barrier_completions();
  void drain_pending_wg_completions();
  void mark_cluster_workgroup_complete(uint32_t dispatch_id, uint32_t wg_id);
  void erase_cluster_workgroup(uint32_t dispatch_id, uint32_t wg_id);
  void erase_cluster_workgroups(uint32_t dispatch_id);
  /// @brief Drain completed entries and preserve retry/terminal VM outcomes.
  /// @details Caller must hold @ref hw_queue_mutex_.
  /// @returns False when terminal state must stop this processing pass. A
  /// transient retry is recorded on only the affected ComputeQueueRecord so unrelated
  /// queues remain runnable.
  [[nodiscard]] bool drain_completions();
  /// @brief Cancel all outstanding work on the identified queue.
  /// @details A supplied failed_dispatch_id must be admitted or still in transit;
  /// otherwise a delayed fault is ignored so it cannot cancel a reused queue.
  /// std::nullopt skips this identity check. The ID does not limit cancellation
  /// to one dispatch: either accepted form cancels the queue's outstanding work.
  bool fault_queue_local(uint32_t queue_id, uint32_t process_id,
                         std::optional<uint32_t> failed_dispatch_id = std::nullopt);
  /// @brief Drop cluster LDS pins collected under cluster_placements_mutex_.
  /// @warning Must run with that lock released; it reaches the CUs' wave-state lock.
  void release_cluster_lds_pins(const std::vector<std::pair<ComputeUnitCore *, uint64_t>> &unpin);

  /// @brief Asynchronous Compute Engine (ACE): dispatch workgroups from all
  /// active queues to SPIs and run CUs to completion.
  bool ace_dispatch_all();

  /// @brief Process all queues: dispatch undispatched entries, handle non-kernel entries.
  /// @return Whether it completed a packet that stopped fetch_from_queue() while
  ///         packets may wait behind it (fetch_waits_on_blocking_packet).
  bool process_queues();

  /// @brief Whether this CP runs the functional quanta of its CUs in batches.
  /// @details A batch runs every CU due at a tick before any refill at that tick
  /// places workgroups on them. Several host dispatch threads run the batch on
  /// the dispatch pool. A CP with fan-out peers also batches at one dispatch
  /// thread, on its own engine thread: a peer's grid retirement wakes it from
  /// another partition, and serially driven CUs could see that wake between
  /// their quanta. So does a CP whose ISA has cluster barriers: a batch defers
  /// a cluster barrier's completion until it rejoins, so resolving it at once
  /// at one thread would let the barrier's waves resume, and free their slots,
  /// earlier than at two. Timing mode never batches.
  [[nodiscard]] bool batches_cu_quanta() const;
  /// @brief Give @p cu the driver batches_cu_quanta() and dispatch_threads_ select.
  /// @details Only several dispatch threads make the CU worker-owned. A CU batched
  /// at one thread keeps its capacity event, which a driver that replaces its
  /// pool-ready callback relies on.
  void set_cu_dispatch_driver(ComputeUnitCore &cu);
  /// @brief Move every CU to the driver batches_cu_quanta() now selects.
  /// @param was_batched batches_cu_quanta() before the change.
  void switch_cu_dispatch_drivers(bool was_batched);
  FunctionalQuantumResult run_active_cus_once(simdojo::Tick now);
  void prune_pooled_due_ticks();
  simdojo::Tick next_pooled_due_tick();
  void arm_dispatch_continuation(simdojo::Tick tick);
  void cancel_dispatch_continuation();

  /// @brief Called from a CU's on_idle callback. Queues a dispatch continuation
  /// at the current tick that refills the CUs with pending workgroups.
  void on_cu_idle();

  /// @brief Test whether a serially driven CU still has a quantum due this tick.
  /// @details A batch runs every CU due at a tick before it refills any of them.
  /// A capacity event or stall re-check under the serial driver defers its
  /// refill while this holds, so that placement sees every workgroup that
  /// retires at the tick.
  [[nodiscard]] bool serial_quantum_due_this_tick() const;

  /// @brief Wake the CP-owned functional driver after a batched CU becomes runnable.
  void on_cu_pool_ready(ComputeUnitCore *cu);

  /// @brief Queue scheduling: select next queue with undispatched entries.
  ComputeQueueRecord *schedule_next_queue();

  void handle_doorbell_sync(simdojo::Tick timestamp);

  /// @brief Check if barrier is satisfied for an entry.
  bool barrier_satisfied(const ComputeQueueRecord &qs, size_t idx) const;

  /// @brief Return total pending entries across all queues.
  size_t pending_entries() const {
    size_t total = 0;
    for (const auto &queue : compute_queues_) {
      total += queue.entries.size() + queue.dispatches.entries.size() +
               queue.commands.submissions.size();
    }
    return total;
  }

  /// @brief Whether any host-accessible queue is registered here, replicas included.
  ///
  /// @details Answers whether this CP's lifecycle is anchored by the VM-level
  /// primary, which a fan-out replica does anchor just as its owner does.
  bool has_kfd_queues() const {
    for (const auto &q : compute_queues_) {
      if (q.uses_kfd_queue_abi || q.doorbell_mode == QueueDoorbellMode::HostPolled) {
        return true;
      }
    }
    return false;
  }

  /// @brief Whether any queue here is one whose doorbell this CP actually polls.
  ///
  /// @details A fan-out replica is host-accessible but is never polled: its work
  /// arrives as dispatch shards from the XCD that owns the queue. Anything scoped
  /// to the doorbell monitor must ask this rather than has_kfd_queues(), or a CP
  /// left holding only replicas keeps a monitor alive for a ring it never reads.
  bool polls_kfd_queues() const {
    for (const auto &q : compute_queues_) {
      if (q.doorbell_mode == QueueDoorbellMode::HostPolled && !q.fanout_replica) {
        return true;
      }
    }
    return false;
  }

  GpuVm *gpu_vm_ = nullptr;
  AddressSpaceHandle default_address_space_;
  std::vector<ShaderProcessorInput *> spis_;
  std::vector<L2Cache *> l2_caches_;
  AqlPacketProcessor aql_packet_processor_;
  std::vector<ComputeQueueRecord> compute_queues_;
  std::unordered_map<uint32_t, DispatchLaunchMetadata> dispatch_launch_metadata_;
  std::vector<ComputeUnitCore *> cus_;
  std::vector<simdojo::Port *> dispatch_ports_;
  /// XCD/SoC store forwarded to every attached CU. Null on a standalone CP,
  /// whose CUs retain their private defaults.
  std::shared_ptr<GwsDevice> gws_device_;

  uint32_t xcd_rank_ = 0;
  // Every XCD's CP in XCD index order, including this one. Empty until the SoC
  // wires the topology, which leaves fan-out disabled. Raw pointers: the SoC owns
  // every XCD and destroys them together, so a peer outlives any use of it here,
  // including the cross-thread uses in accept_fanout_shard() and wake_all_xcds().
  std::vector<CommandProcessor *> xcd_peers_;

  // Shards handed over by peer XCDs, awaiting this CP's next pass. Guarded by a
  // leaf mutex, never hw_queue_mutex_: a peer appends here while holding its own
  // hw_queue_mutex_, so acquiring anything else under this one would reintroduce
  // the cross-CP lock cycle it exists to avoid.
  mutable std::mutex fanout_inbox_mutex_;
  std::vector<DispatchEntry> fanout_inbox_;
  std::unordered_map<uint32_t, DispatchLaunchMetadata> fanout_launch_metadata_inbox_;

  // Terminal faults cross XCDs through a leaf inbox just like fan-out shards.
  // A CU or peer never acquires another CP's queue mutex directly.
  std::mutex dispatch_fault_inbox_mutex_;
  std::vector<DispatchFaultNotification> dispatch_fault_inbox_;

  struct DoorbellNotification {
    uint64_t registration_id = 0;
    uint64_t value = 0;
  };
  mutable std::mutex doorbell_inbox_mutex_;
  std::vector<DoorbellNotification> doorbell_inbox_;
  uint64_t next_queue_registration_id_ = 1;
  size_t active_queue_registrations_ = 0;

  size_t next_cu_ = 0;
  /// SPI that receives the next workgroup; advances past each SPI that accepts one.
  size_t next_spi_ = 0;
  /// Per SPI, where the next cluster planned on it starts: an index into
  /// spi_visible_cus() of that SPI, or 0 if it has none.
  std::vector<size_t> spi_cluster_cursors_;
  size_t next_queue_idx_ = 0;
  // Almost always accessed under hw_queue_mutex_, but the teardown path in
  // handle_doorbell() must clear it AFTER unlocking (stop_doorbell_monitor() joins
  // the poll thread, which takes hw_queue_mutex_). Atomic so that lock-held reads in
  // register_queue() cannot data-race that one unlocked write. Only the internal
  // test-queue path (!has_kfd_queues()) ever sets it; KFD queues anchor the primary
  // at the VM level (rj_vm.cpp).
  std::atomic<bool> is_primary_ = false;
  uint32_t workgroup_id_offset_ = 0;
  bool packed_tid_ = false;
  // Whether the ISA has cluster barriers (gfx1250), which batches_cu_quanta()
  // must then resolve at the same point however many host threads run a CU.
  bool has_cluster_barriers_ = false;
  uint32_t next_dispatch_id_ = 1;
  // Step between successive dispatch ids from this CP. Set to the XCD count when
  // the SoC wires the topology so no two XCDs ever mint the same id.
  uint32_t dispatch_id_stride_ = 1;
  /// First id of this XCD's residue class; where allocate_dispatch_id() restarts.
  uint32_t dispatch_id_base_ = 1;
  size_t total_dispatched_ = 0;
  std::atomic<uint64_t> dispatched_workgroups_{0};
  simdojo::ExecMode exec_mode_ = simdojo::ExecMode::FUNCTIONAL;
  uint32_t dispatch_threads_ = 1;
  /// Protected by hw_queue_mutex_; true only while a CU batch runs.
  bool dispatch_workers_active_ = false;
  /// Queue registration IDs whose waves are cancelled but whose cache maintenance
  /// and submission callbacks must wait for the CU worker join. Protected by
  /// hw_queue_mutex_; queue_structure_mutex_ keeps their registrations alive.
  /// The normal batch drains these IDs before releasing the shared structure lock.
  /// If CpuDispatchPool::run() rethrows a host exception after joining, the handler
  /// unwinds before that drain. Close, a later queue failure, or shutdown must then
  /// finish the deferred work before releasing the queue's submission backing.
  std::vector<uint64_t> pending_queue_failures_;
  CpuDispatchPool *shared_dispatch_pool_ = nullptr;
  std::unique_ptr<CpuDispatchPool> local_dispatch_pool_;
  std::vector<ComputeUnitCore *> active_cu_scratch_;
  std::vector<FunctionalQuantumResult> quantum_result_scratch_;
  std::unordered_map<ComputeUnitCore *, simdojo::Tick> pooled_due_ticks_;

  void bind_retirement(ComputeUnitCore &cu);
  ComputeUnitCore::QueueFaultSink queue_fault_sink_;
  ComputeUnitCore::ClusterOperations cluster_operations_;
  ComputeUnitCore::ShaderEngineScratchOperations shader_engine_scratch_operations_;
  struct PendingWorkgroupCompletion {
    ShaderProcessorInput *issuer;
    uint32_t dispatch_id = 0;
    uint32_t wg_id = 0;
  };
  std::vector<PendingWorkgroupCompletion> pending_wg_completions_;

  struct PendingClusterBarrierCompletion {
    uint32_t dispatch_id = 0;
    uint8_t completion_bit = 0;
    uint64_t generation = 0; ///< The round that completed.
    std::vector<std::pair<ComputeUnitCore *, uint32_t>> peers;
  };
  /// Complete a cluster round on each peer workgroup and report it to plugins.
  void
  complete_cluster_barrier_round(uint32_t dispatch_id, uint8_t completion_bit, uint64_t generation,
                                 std::span<const std::pair<ComputeUnitCore *, uint32_t>> peers);
  std::vector<PendingClusterBarrierCompletion> pending_cluster_barrier_completions_;

  class ClusterWorkgroupPlacement {
  public:
    ComputeUnitCore *cu = nullptr;
    uint32_t lds_base = 0;
    uint64_t cluster_key = 0;
    uint32_t cluster_rank = 0;
    uint32_t cluster_size = 1;
    bool completed = false;
    std::vector<uint32_t> peer_wg_ids;
  };
  std::unordered_map<uint64_t, ClusterWorkgroupPlacement> cluster_wg_placements_;
  /// @brief Guards @ref cluster_wg_placements_ and @ref cluster_barriers_, not the
  /// queue state.
  /// @details A multicast LDS write resolves its peers from the CU's execute
  /// path, which already holds that CU's wave-state lock, while a dispatch takes
  /// hw_queue_mutex_ and then the wave-state lock. Sharing hw_queue_mutex_ here
  /// would close that cycle, so the map gets its own lock, ordered after both.
  /// Nothing may call into a CU while holding it -- see
  /// erase_cluster_workgroup(), which collects its LDS cleanup and runs it after
  /// the unlock.
  mutable std::recursive_mutex cluster_placements_mutex_;
  class ClusterBarrierState {
  public:
    uint32_t expected_member_count = 0;
    uint32_t member_count = 0;
    std::unordered_set<uint32_t> registered_workgroups;
    std::array<std::unordered_set<uint32_t>, 2> signaled_workgroups;
    /// The current round of the cluster barrier and cluster trap barrier.
    std::array<uint64_t, 2> generation{};
  };
  std::unordered_map<uint64_t, ClusterBarrierState> cluster_barriers_;

  /// Deferred to the dispatch continuation while serial_quantum_due_this_tick()
  /// holds.
  simdojo::Event doorbell_event_{this, simdojo::EventType::TIMER_CALLBACK};
  /// Raised when workgroups retire and free CU resources. Like a doorbell, and
  /// deferred the same way.
  simdojo::Event capacity_event_{this, simdojo::EventType::TIMER_CALLBACK};
  simdojo::Event dispatch_continuation_event_{this, simdojo::EventType::TIMER_CALLBACK};
  /// Doorbells deferred to the dispatch continuation and not yet served by a
  /// pass.
  uint32_t deferred_doorbells_ = 0;
  bool dispatch_continuation_pending_ = false;
  simdojo::Tick dispatch_continuation_tick_ = simdojo::kMaxTick;
  uintptr_t dispatch_continuation_generation_ = 0;
  // Guards changes to the shape of hw_queues_ and new_queue_states_. The
  // dispatch handler holds a shared lock while worker execution temporarily
  // releases hw_queue_mutex_, keeping its vector references stable.
  std::shared_mutex queue_structure_mutex_;
  mutable std::recursive_mutex hw_queue_mutex_;

  std::shared_ptr<ExecutionPluginGroup> plugin_group_ = ExecutionPluginGroup::empty_group();

  [[nodiscard]] std::optional<GpuVmAccess>
  snapshot_gpu_access(AddressSpaceHandle address_space) const;

  /// @brief Read a uint64 through the queue's lifetime-safe GPU address space.
  [[nodiscard]] AtomicLoadResult read_gpu_u64(AddressSpaceHandle address_space, uint64_t va) const;

  /// @brief Read through one already-captured address-space binding.
  [[nodiscard]] AtomicLoadResult read_gpu_u64(const GpuVmAccess &access, uint64_t va) const;

  /// @brief Read a uint32 through the queue's lifetime-safe GPU address space.
  [[nodiscard]] AtomicLoadResult read_gpu_u32(AddressSpaceHandle address_space, uint64_t va) const;

  /// @brief Read a uint32 through one already-captured address-space binding.
  [[nodiscard]] AtomicLoadResult read_gpu_u32(const GpuVmAccess &access, uint64_t va) const;

  /// @brief Read a block of bytes from GPU virtual address space into a buffer.
  [[nodiscard]] VmAccessOutcome read_gpu_block(AddressSpaceHandle address_space, uint64_t va,
                                               void *dst, size_t size) const;

  /// @brief Read through one already-captured address-space binding.
  [[nodiscard]] VmAccessOutcome read_gpu_block(const GpuVmAccess &access, uint64_t va, void *dst,
                                               size_t size) const;

  /// @brief Write a block of bytes to GPU virtual address space from a buffer.
  [[nodiscard]] VmAccessOutcome write_gpu_block(AddressSpaceHandle address_space, uint64_t va,
                                                const void *src, size_t size);

  /// @brief Write through one already-captured address-space binding.
  [[nodiscard]] VmAccessOutcome write_gpu_block(const GpuVmAccess &access, uint64_t va,
                                                const void *src, size_t size);

  void stop_doorbell_monitor();
  /// @brief Stop and join the monitor only when no polled queue remains.
  /// @details Polled rather than host-accessible: a CP left holding only fan-out
  /// replicas still has host-accessible queues registered, but no ring it reads,
  /// so its monitor must retire.
  /// @details Caller MUST NOT hold hw_queue_mutex_: this helper takes that mutex
  /// to recheck the queue set, then may join a poller that needs the same mutex to
  /// finish its current scan. Serializing the recheck with startup ensures a
  /// concurrently registered queue cannot be left without a polling thread.
  void stop_doorbell_monitor_if_idle();
  /// @brief Start the doorbell monitor if one is not already running.
  /// @details Serialized by doorbell_thread_mutex_. Caller MUST NOT hold
  /// hw_queue_mutex_ so lifecycle operations consistently acquire
  /// doorbell_thread_mutex_ before hw_queue_mutex_.
  /// Startup failures are fatal: registrations are already visible, and KFD
  /// must not recover with a live queue whose registration handle was lost.
  void ensure_doorbell_monitor() noexcept;
  bool scan_doorbells();
  bool schedule_retry_event();

  static constexpr std::chrono::milliseconds kRuntimeExceptionAckTimeout{1000};
  // Protected by hw_queue_mutex_; each publication snapshots its deadline.
  std::chrono::milliseconds runtime_exception_ack_timeout_ = kRuntimeExceptionAckTimeout;
  ScratchBackingResolver scratch_resolver_;
  ScratchBackingAllocator scratch_allocator_;
  /// Fixed while the CP's queues run; see set_profiling_clock().
  ProfilingClock profiling_clock_;
  uint32_t scratch_wave_divisor_ = 1;
  uint32_t scratch_shader_engine_count_ = 1;
  uint32_t scratch_waves_per_se_ = 1;
  uint32_t configured_scratch_slots_per_cu_ = 0;
  uint32_t scratch_xcc_id_ = 0;
  uint32_t scratch_xcc_count_ = 1;
  std::unique_ptr<CompletionTracker> completion_;

  std::atomic<bool> invalid_pending_{false};

  std::atomic<uint64_t> doorbell_handle_count_{0};
  /// @brief Ticks to wait before the next stall re-check, doubled on each idle
  /// re-check and reset to 1 whenever work arrives.
  /// @details Only the no-poll-thread path uses this; a CP that polls KFD queues
  /// re-checks on its poll thread's own cadence instead.
  simdojo::Tick stall_recheck_backoff_ = 1;
  static constexpr simdojo::Tick kMaxStallRecheckBackoff = 4096;
  // Owned by the CP's engine thread, unlike the external poller retry below.
  // The generation rejects superseded deadlines without duplicating live retries.
  bool stall_recheck_pending_ = false;
  simdojo::Tick stall_recheck_tick_ = simdojo::kMaxTick;
  uintptr_t stall_recheck_generation_ = 0;
  /// Like capacity_event_, deferred while serial_quantum_due_this_tick() holds.
  simdojo::Event stall_recheck_event_{this, simdojo::EventType::TIMER_CALLBACK};

  // Set when a queue stalls on a barrier or another unsatisfied dependency --
  // progress external to the current engine pass (a peer rank's kernel completion
  // arriving via the daemon, or a producer on another queue). Like
  // invalid_pending_, the doorbell poll thread re-nudges the engine at its 100us
  // cadence. retry_event_pending_ bounds that level-triggered wakeup stream to one
  // queued event while preserving immediate, uncoalesced real doorbells.
  std::atomic<bool> stall_pending_{false};
  std::atomic<bool> retry_event_pending_{false};
  simdojo::Event retry_event_{this, simdojo::EventType::TIMER_CALLBACK};

  void doorbell_poll_loop(std::stop_token stop);
  void drain_doorbell_inbox();

  // The doorbell monitor's lifecycle is serialized by its OWN mutex, deliberately
  // distinct from hw_queue_mutex_. Queue removal releases hw_queue_mutex_ before
  // stopping and joining the monitor, so an in-progress scan can finish. The
  // lifecycle path then rechecks the queue set while startup is excluded; this
  // keeps a concurrent registration from losing its monitor.
  std::mutex doorbell_thread_mutex_;
  // True while the lifecycle owns a running monitor.
  bool doorbell_running_ = false;
  std::jthread doorbell_thread_;
};

} // namespace amdgpu
} // namespace rocjitsu
