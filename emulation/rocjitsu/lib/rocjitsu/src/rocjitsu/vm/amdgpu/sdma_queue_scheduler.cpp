// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/sdma_queue_scheduler.h"

#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/sdma_ring_consumer.h"
#include "util/log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace rocjitsu::amdgpu {
namespace {

using namespace std::chrono_literals;

constexpr std::chrono::microseconds kHostDoorbellPollInterval = 100us;
constexpr std::chrono::microseconds kRetryInterval = 100us;

uint64_t *host_doorbell_word(void *base, uint32_t offset) {
  if (base == nullptr) {
    return nullptr;
  }
  const uintptr_t base_address = reinterpret_cast<uintptr_t>(base);
  if (base_address > std::numeric_limits<uintptr_t>::max() - offset) {
    return nullptr;
  }
  const uintptr_t address = base_address + offset;
  if (address % alignof(uint64_t) != 0) {
    return nullptr;
  }
  return reinterpret_cast<uint64_t *>(address);
}

} // namespace

class SdmaQueueScheduler::QueueRecord {
public:
  QueueRecord(GpuVm &gpu_vm, SdmaQueueConfig config, GpuVmBindingLease retained_address_space,
              SdmaPacketDialect dialect, SdmaPacketCallbacks callbacks,
              SdmaQueueProgressObserver progress_observer)
      : address_space_lease_(std::move(retained_address_space)),
        producer_ingress_(callbacks.admit_memory_ingress),
        ring_consumer_(gpu_vm, std::move(config.ring), dialect, std::move(callbacks)),
        process_id_(config.context.process_id), queue_id_(config.context.queue_id),
        producer_pointer_address_(config.producer_pointer_address),
        doorbell_offset_(config.doorbell_offset), doorbell_base_(config.doorbell_base),
        producer_cursor_(ring_consumer_.config().initial_cursor.value_or(0)),
        reported_cursor_(ring_consumer_.config().initial_cursor.value_or(0)),
        last_doorbell_(config.last_doorbell), host_accessible_(config.host_accessible),
        terminal_(config.initially_terminal),
        restart_waits_on_preempt_(config.restart_waits_on_preempt),
        progress_observer_(std::move(progress_observer)) {}

  bool can_preempt() const {
    return !ring_consumer_.in_flight() ||
           (restart_waits_on_preempt_ && ring_consumer_.restartable_wait());
  }

private:
  friend class SdmaQueueScheduler;

  GpuVmBindingLease address_space_lease_;
  SdmaMemoryIngressHandler producer_ingress_;
  SdmaRingConsumer ring_consumer_;
  uint32_t process_id_ = 0;
  uint32_t queue_id_ = 0;
  uint64_t producer_pointer_address_ = 0;
  uint32_t doorbell_offset_ = 0;
  void *doorbell_base_ = nullptr;
  uint64_t producer_cursor_ = 0;
  uint64_t reported_cursor_ = 0;
  uint64_t last_doorbell_ = 0;
  uint64_t synchronized_cursor_ = 0;
  uint64_t completed_service_turns_ = 0;
  std::chrono::steady_clock::time_point retry_deadline_{};
  bool host_accessible_ = false;
  bool enabled_ = true;
  bool ready_ = false;
  bool retry_pending_ = false;
  bool service_active_ = false;
  // Prevent the worker from barging ahead while an update waits for an idle processor.
  uint32_t management_operations_ = 0;
  bool closing_ = false;
  bool terminal_ = false;
  bool restart_waits_on_preempt_ = false;
  // Management can request preemption while the worker owns the consumer.
  std::atomic<bool> direct_preempt_requested_{false};
  // Set by management only after service_active_ clears. The worker owns
  // this flag during a service turn just as it owns the consumer.
  bool notify_on_preemptible_ = false;
  SdmaQueueProgressObserver progress_observer_;
};

SdmaQueueScheduler::SdmaQueueScheduler(GpuVm &gpu_vm, SdmaPacketDialect dialect)
    : SdmaQueueScheduler(gpu_vm, std::make_shared<DeviceCacheCoherence>(), dialect) {}

SdmaQueueScheduler::SdmaQueueScheduler(GpuVm &gpu_vm,
                                       std::shared_ptr<DeviceCacheCoherence> coherence,
                                       SdmaPacketDialect dialect)
    : gpu_vm_(gpu_vm), coherence_(std::move(coherence)), dialect_(dialect) {
  assert(coherence_ && "SDMA queue scheduler requires a cache-coherence domain");
}

SdmaQueueScheduler::~SdmaQueueScheduler() { shutdown(); }

std::shared_ptr<SdmaQueueScheduler::QueueRecord>
SdmaQueueScheduler::find_locked(Handle handle) const {
  if (!handle || handle.slot_ >= slots_.size()) {
    return {};
  }
  const Slot &slot = slots_[handle.slot_];
  if (slot.generation != handle.generation_) {
    return {};
  }
  return slot.queue;
}

std::shared_ptr<SdmaQueueScheduler::QueueRecord>
SdmaQueueScheduler::find_locked(uint32_t process_id, uint32_t queue_id) const {
  for (const Slot &slot : slots_) {
    if (slot.queue && slot.queue->process_id_ == process_id && slot.queue->queue_id_ == queue_id) {
      return slot.queue;
    }
  }
  return {};
}

SdmaQueueScheduler::Handle SdmaQueueScheduler::allocate_locked(std::shared_ptr<QueueRecord> queue) {
  uint32_t slot_index = 0;
  if (free_slots_.empty()) {
    slot_index = static_cast<uint32_t>(slots_.size());
    slots_.push_back({});
  } else {
    slot_index = free_slots_.back();
    free_slots_.pop_back();
  }
  Slot &slot = slots_[slot_index];
  slot.queue = std::move(queue);
  return Handle(slot_index, slot.generation);
}

void SdmaQueueScheduler::ensure_worker_locked(decltype(&pthread_create) create_thread) {
  if (worker_started_) {
    return;
  }
  const int error = create_thread(
      &worker_, nullptr,
      [](void *state) -> void * {
        auto *scheduler = static_cast<SdmaQueueScheduler *>(state);
        scheduler->worker_loop();
        return nullptr;
      },
      this);
  if (error != 0) {
    util::Logger::warn("cannot start SDMA scheduler worker: ", std::strerror(error));
    std::abort();
  }
  worker_started_ = true;
}

SdmaQueueScheduler::Handle SdmaQueueScheduler::attach(SdmaQueueConfig config,
                                                      SdmaPacketCallbacks callbacks,
                                                      SdmaQueueProgressObserver progress_observer) {
  if (!valid_sdma_ring_config(config.ring)) {
    return {};
  }
  // A host-polled queue needs two indivisible publication words: the doorbell
  // bounds executable bytes, while the canonical producer pointer supplies the
  // release/acquire edge that makes those packet bytes visible.
  if (config.host_accessible &&
      (config.producer_pointer_address == 0 ||
       config.producer_pointer_address % alignof(uint64_t) != 0 ||
       config.doorbell_offset % alignof(uint64_t) != 0 ||
       (config.doorbell_base != nullptr &&
        host_doorbell_word(config.doorbell_base, config.doorbell_offset) == nullptr))) {
    return {};
  }

  std::lock_guard lock(mutex_);
  if (shutting_down_) {
    return {};
  }
  std::optional<GpuVmBindingLease> address_space_lease =
      gpu_vm_.retain_binding(config.ring.address_space);
  if (!address_space_lease) {
    return {};
  }
  std::shared_ptr<QueueRecord> queue =
      std::make_shared<QueueRecord>(gpu_vm_, std::move(config), std::move(*address_space_lease),
                                    dialect_, std::move(callbacks), std::move(progress_observer));
  ensure_worker_locked();
  const Handle handle = allocate_locked(std::move(queue));
  condition_.notify_all();
  return handle;
}

QueueReconfigureStatus SdmaQueueScheduler::update(Handle handle, uint64_t ring_base,
                                                  uint32_t ring_size,
                                                  uint32_t scheduling_percentage) {
  std::unique_lock lock(mutex_);
  std::shared_ptr<QueueRecord> queue = find_locked(handle);
  if (!queue || queue->closing_) {
    return QueueReconfigureStatus::Stale;
  }
  // Reserve the next idle interval before dropping the lock in wait().
  ++queue->management_operations_;
  condition_.wait(lock, [&queue]() { return queue->closing_ || !queue->service_active_; });

  QueueReconfigureStatus status = QueueReconfigureStatus::Stale;
  if (!queue->closing_) {
    if (ring_base == 0) {
      if (queue->ring_consumer_.in_flight()) {
        status = QueueReconfigureStatus::Busy;
      } else {
        queue->enabled_ = false;
        status = QueueReconfigureStatus::Disabled;
      }
    } else {
      SdmaRingConfig config = queue->ring_consumer_.config();
      const bool ring_changed = config.ring_base != ring_base || config.ring_bytes != ring_size;
      config.ring_base = ring_base;
      config.ring_bytes = ring_size;
      if (ring_changed) {
        config.initial_cursor.reset();
        config.pending_conditional_bytes = 0;
      }
      if (!valid_sdma_ring_config(config)) {
        status = QueueReconfigureStatus::Invalid;
      } else if (ring_changed) {
        status = queue->ring_consumer_.reconfigure(std::move(config))
                     ? QueueReconfigureStatus::Applied
                     : QueueReconfigureStatus::Busy;
      } else {
        status = QueueReconfigureStatus::Applied;
      }
      if (status == QueueReconfigureStatus::Applied && scheduling_percentage == 0 &&
          queue->ring_consumer_.in_flight()) {
        status = QueueReconfigureStatus::Busy;
      }
      if (status == QueueReconfigureStatus::Applied) {
        queue->enabled_ = scheduling_percentage != 0;
        if (queue->enabled_ &&
            (queue->retry_pending_ || queue->producer_cursor_ != queue->ring_consumer_.cursor())) {
          queue->ready_ = true;
        }
        if (!queue->enabled_) {
          status = QueueReconfigureStatus::Disabled;
        }
      }
    }
  }

  --queue->management_operations_;
  condition_.notify_all();
  return status;
}

QueueSubmissionStatus SdmaQueueScheduler::notify(Handle handle, uint64_t producer_cursor) {
  std::lock_guard lock(mutex_);
  std::shared_ptr<QueueRecord> queue = find_locked(handle);
  if (!queue || queue->closing_ || queue->terminal_ ||
      queue->direct_preempt_requested_.load(std::memory_order_relaxed)) {
    return QueueSubmissionStatus::Faulted;
  }

  queue->producer_cursor_ = std::max(queue->producer_cursor_, producer_cursor);
  queue->last_doorbell_ = producer_cursor;
  if (queue->enabled_) {
    queue->ready_ = true;
    queue->retry_pending_ = false;
  }
  condition_.notify_all();
  return QueueSubmissionStatus::Accepted;
}

bool SdmaQueueScheduler::detach(Handle handle) noexcept {
  return prepare_detach(handle, QueueCloseMode::ForceCancel) == QueuePrepareCloseStatus::Ready;
}

QueuePrepareCloseStatus
SdmaQueueScheduler::prepare_detach(Handle handle, QueueCloseMode mode,
                                   QueuePreemptionState *preemption) noexcept {
  std::shared_ptr<QueueRecord> queue;
  {
    std::unique_lock lock(mutex_);
    queue = find_locked(handle);
    if (!queue || queue->closing_) {
      return QueuePrepareCloseStatus::Faulted;
    }
    queue->closing_ = true;
    if (mode == QueueCloseMode::Preempt && queue->restart_waits_on_preempt_) {
      queue->direct_preempt_requested_.store(true, std::memory_order_relaxed);
    }
    queue->ready_ = false;
    queue->retry_pending_ = false;
    condition_.notify_all();
    condition_.wait(lock, [&queue]() { return !queue->service_active_; });

    const bool cancel = mode == QueueCloseMode::ForceCancel ||
                        (mode == QueueCloseMode::Destroy && queue->ring_consumer_.can_destroy());
    // A permanently failed direct RPTR writeback cannot be retried. KFD
    // saves the authoritative device cursor from the RLC registers.
    const bool preempt =
        mode == QueueCloseMode::Preempt &&
        (queue->can_preempt() || (queue->restart_waits_on_preempt_ && queue->terminal_));
    if (!cancel && !preempt && queue->ring_consumer_.in_flight()) {
      const QueuePrepareCloseStatus status =
          queue->terminal_ ? QueuePrepareCloseStatus::Faulted : QueuePrepareCloseStatus::Busy;
      queue->closing_ = false;
      if (status == QueuePrepareCloseStatus::Busy && queue->enabled_ && !queue->terminal_) {
        queue->notify_on_preemptible_ |= mode == QueueCloseMode::Preempt;
        queue->retry_pending_ = true;
        queue->retry_deadline_ = std::chrono::steady_clock::now();
      }
      condition_.notify_all();
      return status;
    }

    // The worker can retain a QueueRecord after publishing service_active_=false.
    // Cancel its deferred owner effect before detach reports completion.
    if (!cancel && preemption != nullptr) {
      *preemption = queue->ring_consumer_.preemption_state(queue->terminal_,
                                                           queue->restart_waits_on_preempt_);
    }
    if (cancel || (preempt && queue->ring_consumer_.in_flight())) {
      queue->ring_consumer_.cancel_in_flight();
    }

    Slot &slot = slots_[handle.slot_];
    slot.queue.reset();
    ++slot.generation;
    if (slot.generation == 0) {
      ++slot.generation;
    }
    free_slots_.push_back(handle.slot_);
    // Service is quiescent and the queue cannot be selected again. Worker or
    // management references may outlive detach, but must not keep the VM bound.
    queue->address_space_lease_ = {};
    condition_.notify_all();
  }
  return QueuePrepareCloseStatus::Ready;
}

void SdmaQueueScheduler::set_process_doorbell_base(uint32_t process_id, void *base) {
  std::lock_guard lock(mutex_);
  for (const Slot &slot : slots_) {
    if (!slot.queue || slot.queue->process_id_ != process_id || !slot.queue->host_accessible_) {
      continue;
    }
    slot.queue->doorbell_base_ = base;
  }
  condition_.notify_all();
}

bool SdmaQueueScheduler::synchronize_host_queue_for_test(uint32_t process_id, uint32_t queue_id,
                                                         std::chrono::milliseconds timeout) {
  const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + timeout;
  std::unique_lock lock(mutex_);
  scan_host_doorbells_locked();

  std::shared_ptr<QueueRecord> queue = find_locked(process_id, queue_id);
  if (!queue || queue->closing_ || queue->terminal_ || !queue->enabled_) {
    return false;
  }

  const uint64_t producer_cursor = queue->producer_cursor_;
  if (!queue->service_active_ && queue->ring_consumer_.cursor() < producer_cursor) {
    queue->ready_ = true;
  }
  condition_.notify_all();
  if (!condition_.wait_until(lock, deadline, [&queue, producer_cursor]() {
        return queue->closing_ || queue->terminal_ || !queue->enabled_ ||
               (!queue->service_active_ && queue->ring_consumer_.cursor() >= producer_cursor);
      })) {
    return false;
  }
  return !queue->closing_ && !queue->terminal_ && queue->enabled_ && !queue->service_active_ &&
         queue->ring_consumer_.cursor() >= producer_cursor;
}

bool SdmaQueueScheduler::synchronize_queue_for_test(
    uint32_t process_id, uint32_t queue_id, const std::function<void()> &service_dependencies,
    std::chrono::milliseconds timeout) {
  const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + timeout;
  uint64_t producer_cursor = 0;
  {
    const std::lock_guard lock(mutex_);
    const std::shared_ptr<QueueRecord> queue = find_locked(process_id, queue_id);
    if (!queue || queue->closing_ || queue->terminal_ || !queue->enabled_) {
      return false;
    }
    producer_cursor = queue->producer_cursor_;
  }

  while (true) {
    if (service_dependencies) {
      service_dependencies();
    }

    std::unique_lock lock(mutex_);
    const std::shared_ptr<QueueRecord> queue = find_locked(process_id, queue_id);
    if (!queue || queue->closing_ || queue->terminal_ || !queue->enabled_) {
      return false;
    }
    if (!queue->service_active_ && queue->ring_consumer_.cursor() >= producer_cursor) {
      return true;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }

    const uint64_t completed_service_turns = queue->completed_service_turns_;
    queue->ready_ = true;
    queue->retry_pending_ = false;
    condition_.notify_all();
    if (!condition_.wait_until(lock, deadline, [&queue, completed_service_turns]() {
          return queue->closing_ || queue->terminal_ || !queue->enabled_ ||
                 queue->completed_service_turns_ != completed_service_turns;
        })) {
      return false;
    }
  }
}

bool SdmaQueueScheduler::wait_for_blocked_packet_for_test(uint32_t process_id, uint32_t queue_id,
                                                          std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex_);
  for (const Slot &slot : slots_) {
    const std::shared_ptr<QueueRecord> &queue = slot.queue;
    if (!queue || queue->process_id_ != process_id || queue->queue_id_ != queue_id) {
      continue;
    }
    return condition_.wait_for(lock, timeout,
                               [&queue]() {
                                 return queue->closing_ || queue->terminal_ ||
                                        (!queue->service_active_ && queue->retry_pending_ &&
                                         queue->ring_consumer_.in_flight());
                               }) &&
           !queue->closing_ && !queue->terminal_;
  }
  return false;
}

bool SdmaQueueScheduler::set_packet_dialect(SdmaPacketDialect dialect) {
  std::lock_guard lock(mutex_);
  const bool has_queue =
      std::ranges::any_of(slots_, [](const Slot &slot) { return static_cast<bool>(slot.queue); });
  if (has_queue) {
    return false;
  }
  dialect_ = dialect;
  return true;
}

void SdmaQueueScheduler::shutdown() noexcept {
  pthread_t worker{};
  bool join_worker = false;
  {
    std::lock_guard lock(mutex_);
    if (shutting_down_ && !worker_started_) {
      return;
    }
    shutting_down_ = true;
    for (Slot &slot : slots_) {
      if (slot.queue) {
        slot.queue->closing_ = true;
      }
    }
    if (worker_started_) {
      worker = worker_;
      join_worker = true;
      worker_started_ = false;
    }
    condition_.notify_all();
  }
  if (join_worker) {
    const int error = pthread_join(worker, nullptr);
    if (error != 0) {
      util::Logger::warn("cannot join SDMA scheduler worker: ", std::strerror(error));
      std::abort();
    }
  }
  {
    std::lock_guard lock(mutex_);
    slots_.clear();
    free_slots_.clear();
    condition_.notify_all();
  }
}

std::size_t SdmaQueueScheduler::active_queues() const {
  std::lock_guard lock(mutex_);
  return static_cast<std::size_t>(std::ranges::count_if(
      slots_, [](const Slot &slot) { return static_cast<bool>(slot.queue); }));
}

bool SdmaQueueScheduler::contains(Handle handle) const {
  std::lock_guard lock(mutex_);
  return static_cast<bool>(find_locked(handle));
}

bool SdmaQueueScheduler::has_pending_statistics_work(std::optional<uint32_t> process_id,
                                                     std::optional<uint32_t> queue_id) const {
  std::lock_guard lock(mutex_);
  return std::ranges::any_of(slots_, [&](const Slot &slot) {
    const std::shared_ptr<QueueRecord> &queue = slot.queue;
    if (!queue || (process_id && queue->process_id_ != *process_id) ||
        (queue_id && queue->queue_id_ != *queue_id)) {
      return false;
    }
    // The worker accesses the consumer outside mutex_. Its active flag must
    // short-circuit the consumer reads below until that service turn finishes.
    if (queue->service_active_ || queue->terminal_ || queue->retry_pending_) {
      return true;
    }
    uint64_t producer = queue->producer_cursor_;
    if (queue->host_accessible_) {
      if (uint64_t *doorbell = host_doorbell_word(queue->doorbell_base_, queue->doorbell_offset_)) {
        const uint64_t announced =
            std::atomic_ref<uint64_t>(*doorbell).load(std::memory_order_acquire);
        if (announced != std::numeric_limits<uint64_t>::max()) {
          producer = std::max(producer, announced);
        }
      }
    }
    return queue->ring_consumer_.in_flight() || queue->ring_consumer_.publication_pending() ||
           producer > queue->ring_consumer_.cursor();
  });
}

SdmaPacketDialect SdmaQueueScheduler::packet_dialect() const {
  std::lock_guard lock(mutex_);
  return dialect_;
}

void SdmaQueueScheduler::scan_host_doorbells_locked() {
  for (Slot &slot : slots_) {
    std::shared_ptr<QueueRecord> &queue = slot.queue;
    if (!queue || queue->closing_ || queue->terminal_ || !queue->enabled_ ||
        !queue->host_accessible_ || queue->doorbell_base_ == nullptr) {
      continue;
    }
    uint64_t *doorbell = host_doorbell_word(queue->doorbell_base_, queue->doorbell_offset_);
    if (doorbell == nullptr) {
      continue;
    }
    const uint64_t value = std::atomic_ref<uint64_t>(*doorbell).load(std::memory_order_acquire);
    if (value == std::numeric_limits<uint64_t>::max() || value == queue->last_doorbell_) {
      continue;
    }
    queue->last_doorbell_ = value;
    if (value > queue->producer_cursor_) {
      queue->producer_cursor_ = value;
      queue->ready_ = true;
    }
  }
}

std::shared_ptr<SdmaQueueScheduler::QueueRecord> SdmaQueueScheduler::select_queue_locked() {
  if (slots_.empty()) {
    return {};
  }
  const std::size_t start = next_slot_ % slots_.size();
  const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
  for (std::size_t offset = 0; offset < slots_.size(); ++offset) {
    const std::size_t slot_index = (start + offset) % slots_.size();
    std::shared_ptr<QueueRecord> queue = slots_[slot_index].queue;
    if (!queue || queue->closing_ || queue->terminal_ || !queue->enabled_ ||
        queue->service_active_ || queue->management_operations_ != 0) {
      continue;
    }
    if (!queue->ready_ && !(queue->retry_pending_ && queue->retry_deadline_ <= now)) {
      continue;
    }
    queue->ready_ = false;
    queue->retry_pending_ = false;
    queue->service_active_ = true;
    next_slot_ = (slot_index + 1) % slots_.size();
    return queue;
  }
  return {};
}

std::optional<std::chrono::steady_clock::time_point>
SdmaQueueScheduler::next_wake_deadline_locked() const {
  std::optional<std::chrono::steady_clock::time_point> deadline;
  const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
  for (const Slot &slot : slots_) {
    const std::shared_ptr<QueueRecord> &queue = slot.queue;
    if (!queue || queue->closing_ || queue->terminal_ || !queue->enabled_) {
      continue;
    }
    if (queue->retry_pending_ && (!deadline || queue->retry_deadline_ < *deadline)) {
      deadline = queue->retry_deadline_;
    }
    if (queue->host_accessible_ && queue->doorbell_base_ != nullptr) {
      const std::chrono::steady_clock::time_point poll_deadline = now + kHostDoorbellPollInterval;
      if (!deadline || poll_deadline < *deadline) {
        deadline = poll_deadline;
      }
    }
  }
  return deadline;
}

void SdmaQueueScheduler::worker_loop() {
  while (true) {
    std::shared_ptr<QueueRecord> queue;
    uint64_t producer = 0;
    bool synchronize_publication = false;
    {
      std::unique_lock lock(mutex_);
      if (shutting_down_) {
        break;
      }
      scan_host_doorbells_locked();
      queue = select_queue_locked();
      if (!queue) {
        const std::optional<std::chrono::steady_clock::time_point> deadline =
            next_wake_deadline_locked();
        if (deadline) {
          condition_.wait_until(lock, *deadline);
        } else {
          condition_.wait(lock);
        }
        continue;
      }
      producer = queue->producer_cursor_;
      synchronize_publication = queue->host_accessible_ && queue->synchronized_cursor_ < producer;
    }

    SdmaRingStatus outcome = SdmaRingStatus::Faulted;
    bool publication_ready = true;
    if (synchronize_publication) {
      // The doorbell remains the execution bound. This acquire load exists only
      // to pair with the producer's release-store of its canonical write pointer.
      AtomicLoadResult write_pointer;
      if (queue->producer_ingress_) {
        const std::optional<GpuVmAccess> access =
            gpu_vm_.snapshot(queue->address_space_lease_.handle());
        if (!access) {
          write_pointer.outcome = VmAccessOutcome::Revoked;
        } else {
          const std::array spans{MemoryIngressSpan{queue->producer_pointer_address_,
                                                   sizeof(uint64_t), VmAccessKind::Read}};
          MemoryIngressAdmission admitted = queue->producer_ingress_(*access, spans);
          write_pointer =
              admitted.outcome == VmAccessOutcome::Complete
                  ? access->atomic_load(queue->producer_pointer_address_, sizeof(uint64_t))
                  : AtomicLoadResult{.outcome = admitted.outcome};
        }
      } else {
        write_pointer = gpu_vm_.atomic_load(queue->address_space_lease_.handle(),
                                            queue->producer_pointer_address_, sizeof(uint64_t));
      }
      if (write_pointer.outcome == VmAccessOutcome::Complete) {
        const std::lock_guard lock(mutex_);
        queue->synchronized_cursor_ = std::max(queue->synchronized_cursor_, producer);
      } else {
        publication_ready = false;
        outcome = write_pointer.outcome == VmAccessOutcome::Unavailable ? SdmaRingStatus::Blocked
                                                                        : SdmaRingStatus::Faulted;
      }
    }
    if (publication_ready) {
      outcome = queue->ring_consumer_.service(
          producer, kPacketsPerTurn,
          queue->restart_waits_on_preempt_ ? &queue->direct_preempt_requested_ : nullptr);
    }

    const bool terminal_outcome =
        outcome == SdmaRingStatus::Faulted || outcome == SdmaRingStatus::Malformed;
    const uint64_t consumer_cursor = queue->ring_consumer_.cursor();
    if (terminal_outcome) {
      // Publish terminal state before an observer can wake a producer. The
      // callback remains inside this service operation (service_active_ stays
      // true) but outside mutex_ so detach waits for it without risking
      // callback re-entrancy under the scheduler lock.
      std::lock_guard lock(mutex_);
      queue->terminal_ = true;
    }
    // A cursor can advance before its writeback succeeds. Wake an owner
    // waiting to preempt even if the retry only finished that writeback.
    const bool preemptible = queue->notify_on_preemptible_ && queue->can_preempt();
    if (preemptible) {
      queue->notify_on_preemptible_ = false;
    }
    if (queue->progress_observer_ &&
        (consumer_cursor != queue->reported_cursor_ || terminal_outcome || preemptible)) {
      queue->progress_observer_({.consumer_cursor = consumer_cursor, .terminal = terminal_outcome});
      queue->reported_cursor_ = consumer_cursor;
    }

    {
      std::lock_guard lock(mutex_);
      queue->service_active_ = false;
      ++queue->completed_service_turns_;
      if (preemptible && queue->restart_waits_on_preempt_) {
        queue->enabled_ = false;
        queue->ready_ = false;
        queue->retry_pending_ = false;
      } else if (!queue->closing_) {
        switch (outcome) {
        case SdmaRingStatus::Idle:
          if (queue->producer_cursor_ != producer) {
            queue->ready_ = true;
          }
          break;
        case SdmaRingStatus::Runnable:
          queue->ready_ = true;
          break;
        case SdmaRingStatus::Blocked:
          queue->retry_pending_ = true;
          queue->retry_deadline_ = std::chrono::steady_clock::now() + kRetryInterval;
          break;
        case SdmaRingStatus::Faulted:
        case SdmaRingStatus::Malformed:
          // Published before the progress observer above.
          break;
        }
      }
      condition_.notify_all();
    }
  }

  std::lock_guard lock(mutex_);
  for (Slot &slot : slots_) {
    if (slot.queue) {
      slot.queue->service_active_ = false;
    }
  }
  condition_.notify_all();
}

} // namespace rocjitsu::amdgpu
