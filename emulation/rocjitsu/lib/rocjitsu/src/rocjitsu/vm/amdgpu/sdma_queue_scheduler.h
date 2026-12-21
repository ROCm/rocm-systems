// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file sdma_queue_scheduler.h
/// @brief SoC-owned asynchronous SDMA queue scheduler.

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_handles.h"
#include "rocjitsu/vm/amdgpu/gpu_queue_registry.h"
#include "rocjitsu/vm/amdgpu/sdma_packet_processor.h"
#include "rocjitsu/vm/amdgpu/sdma_ring_consumer.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <vector>

namespace rocjitsu::amdgpu {

class GpuVm;
class DeviceCacheCoherence;

/// @brief Minimal identity exposed to SDMA environment callback factories.
struct SdmaQueueContext {
  uint32_t process_id = 0;
  uint32_t queue_id = 0;
  uint32_t engine_id = 0;

  friend bool operator==(const SdmaQueueContext &, const SdmaQueueContext &) = default;
};

/// @brief Frontend-independent configuration consumed by the SDMA scheduler.
/// @details Generic queue-kind and packet-format validation belongs to the
/// binding factory. The scheduler accepts only already translated SDMA state.
struct SdmaQueueConfig {
  SdmaRingConfig ring;
  SdmaQueueContext context;
  /// Canonical producer cursor acquire-loaded after a host doorbell publication.
  uint64_t producer_pointer_address = 0;
  uint32_t doorbell_offset = 0;
  void *doorbell_base = nullptr;
  uint64_t last_doorbell = 0;
  bool host_accessible = false;
  bool initially_terminal = false;
  /// Direct VMID queues can resume a root wait from the hardware RPTR.
  bool restart_waits_on_preempt = false;
};

/// @brief Queue-consumer state published after an asynchronous service turn.
struct SdmaQueueProgress {
  uint64_t consumer_cursor = 0;
  bool terminal = false;
};

/// @brief Frontend observer for queue progress, separate from packet semantics.
/// @details Invoked without the scheduler mutex while the queue remains in an
/// active service turn. Detach therefore waits for an admitted observer to
/// return. Observers must not throw or synchronously detach their own queue.
using SdmaQueueProgressObserver = std::function<void(const SdmaQueueProgress &)>;

/// @brief Independently schedules and executes all SDMA queues for one SoC.
/// @details Frontends submit typed queue state and producer notifications. The
/// dedicated worker owns every SdmaRingConsumer and is the only thread that
/// executes SDMA packets. Queue removal is a synchronous quiescence barrier.
class SdmaQueueScheduler {
public:
  /// @brief Generation-safe identity for a scheduler-owned queue.
  class Handle {
  public:
    /// @brief Construct an invalid queue handle.
    Handle() = default;

    /// @brief Return whether this handle names a potentially valid generation.
    explicit operator bool() const { return generation_ != 0; }
    friend bool operator==(const Handle &, const Handle &) = default;

  private:
    friend class SdmaQueueScheduler;

    Handle(uint32_t slot, uint64_t generation) : slot_(slot), generation_(generation) {}

    uint32_t slot_ = 0;
    uint64_t generation_ = 0;
  };

  explicit SdmaQueueScheduler(GpuVm &gpu_vm, SdmaPacketDialect dialect = SdmaPacketDialect::Legacy);
  SdmaQueueScheduler(GpuVm &gpu_vm, std::shared_ptr<DeviceCacheCoherence> coherence,
                     SdmaPacketDialect dialect = SdmaPacketDialect::Legacy);
  ~SdmaQueueScheduler();

  SdmaQueueScheduler(const SdmaQueueScheduler &) = delete;
  SdmaQueueScheduler &operator=(const SdmaQueueScheduler &) = delete;
  SdmaQueueScheduler(SdmaQueueScheduler &&) = delete;
  SdmaQueueScheduler &operator=(SdmaQueueScheduler &&) = delete;

  [[nodiscard]] Handle attach(SdmaQueueConfig config, SdmaPacketCallbacks callbacks,
                              SdmaQueueProgressObserver progress_observer = {});
  [[nodiscard]] QueueReconfigureStatus update(Handle handle, uint64_t ring_base, uint32_t ring_size,
                                              uint32_t scheduling_percentage);
  /// @brief Retain a monotonic producer target for asynchronous service.
  /// @returns Accepted once retained, or Faulted for a stale/terminal queue;
  /// packet blocking is retried solely by the scheduler worker.
  [[nodiscard]] QueueSubmissionStatus notify(Handle handle, uint64_t producer_cursor);
  /// Preserve retry-critical packet state and capture the cursor for MES eviction.
  [[nodiscard]] QueuePrepareCloseStatus
  prepare_detach(Handle handle, QueueCloseMode mode = QueueCloseMode::Graceful,
                 QueuePreemptionState *preemption = nullptr) noexcept;
  /// @brief Force-cancel and detach during reset or frontend teardown.
  [[nodiscard]] bool detach(Handle handle) noexcept;

  /// @brief Update host doorbell mappings and exclude concurrent scans.
  void set_process_doorbell_base(uint32_t process_id, void *base);
  /// @brief Service one host-polled queue through a captured doorbell for tests.
  /// @details Scans the doorbell immediately, wakes the scheduler, and blocks on
  /// the scheduler condition until the captured producer cursor is consumed,
  /// the queue becomes invalid, or @p timeout expires.
  [[nodiscard]] bool
  synchronize_host_queue_for_test(uint32_t process_id, uint32_t queue_id,
                                  std::chrono::milliseconds timeout = std::chrono::seconds(5));
  /// @brief Drive one explicitly notified queue to its captured producer cursor.
  /// @details Runs @p service_dependencies between scheduler turns so a
  /// topology-free frontend test can apply callbacks that the worker marshals
  /// onto its owner thread. Returns false if the captured cursor does not
  /// complete within @p timeout, so a broken packet fails the calling test.
  [[nodiscard]] bool
  synchronize_queue_for_test(uint32_t process_id, uint32_t queue_id,
                             const std::function<void()> &service_dependencies = {},
                             std::chrono::milliseconds timeout = std::chrono::seconds(5));
  /// @brief Wait until a queue retains a packet that cannot yet retire.
  /// @details Samples scheduler-owned state only between service turns, giving
  /// tests a race-free boundary for exercising management of a busy queue.
  [[nodiscard]] bool wait_for_blocked_packet_for_test(uint32_t process_id, uint32_t queue_id,
                                                      std::chrono::milliseconds timeout);
  /// @brief Change packet decoding only when no queues are attached.
  [[nodiscard]] bool set_packet_dialect(SdmaPacketDialect dialect);
  /// @brief Stop and join the worker. Idempotent and safe with no queues.
  void shutdown() noexcept;

  /// @brief Return the number of queues currently owned by this scheduler.
  [[nodiscard]] std::size_t active_queues() const;
  /// @brief Whether submitted SDMA work would be lost by reset or teardown.
  /// @details Includes disabled queues, unpublished retirement, and host
  /// doorbells not yet scanned by the worker. Inspect before cancelling queues.
  [[nodiscard]] bool
  has_pending_statistics_work(std::optional<uint32_t> process_id = std::nullopt,
                              std::optional<uint32_t> queue_id = std::nullopt) const;
  /// @brief Return whether @p handle still names an attached queue.
  [[nodiscard]] bool contains(Handle handle) const;
  /// @brief Return the packet dialect used for newly attached queues.
  [[nodiscard]] SdmaPacketDialect packet_dialect() const;
  /// @brief Return this scheduler's device-scoped cache-coherence domain.
  const std::shared_ptr<DeviceCacheCoherence> &cache_coherence() const { return coherence_; }

private:
  friend class SdmaQueueSchedulerTestAccess;
  class QueueRecord;

  class Slot {
  public:
    uint64_t generation = 1;
    std::shared_ptr<QueueRecord> queue;
  };

  [[nodiscard]] std::shared_ptr<QueueRecord> find_locked(Handle handle) const;
  [[nodiscard]] std::shared_ptr<QueueRecord> find_locked(uint32_t process_id,
                                                         uint32_t queue_id) const;
  [[nodiscard]] Handle allocate_locked(std::shared_ptr<QueueRecord> queue);
  void ensure_worker_locked(decltype(&pthread_create) create_thread = &pthread_create);
  void worker_loop();
  void scan_host_doorbells_locked();
  [[nodiscard]] std::shared_ptr<QueueRecord> select_queue_locked();
  [[nodiscard]] std::optional<std::chrono::steady_clock::time_point>
  next_wake_deadline_locked() const;

  static constexpr std::size_t kPacketsPerTurn = 64;

  GpuVm &gpu_vm_;
  std::shared_ptr<DeviceCacheCoherence> coherence_;
  mutable std::mutex mutex_;
  std::condition_variable condition_;
  std::vector<Slot> slots_;
  std::vector<uint32_t> free_slots_;
  pthread_t worker_{};
  bool worker_started_ = false;
  SdmaPacketDialect dialect_;
  std::size_t next_slot_ = 0;
  bool shutting_down_ = false;
};

} // namespace rocjitsu::amdgpu
