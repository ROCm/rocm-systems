// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/gpu_queue_registry.h"

#include "rocjitsu/vm/amdgpu/gpu_vm.h"

#include <algorithm>
#include <cassert>
#include <memory>
#include <utility>

namespace rocjitsu::amdgpu {

GpuQueueRegistry::OperationLease::OperationLease(GpuQueueRegistry &registry,
                                                 std::shared_ptr<QueueRecord> queue)
    : registry_(&registry), queue_(std::move(queue)) {}

GpuQueueRegistry::OperationLease::OperationLease(OperationLease &&other) noexcept
    : registry_(std::exchange(other.registry_, nullptr)), queue_(std::move(other.queue_)) {}

GpuQueueRegistry::OperationLease &
GpuQueueRegistry::OperationLease::operator=(OperationLease &&other) noexcept {
  if (this == &other) {
    return *this;
  }
  release();
  registry_ = std::exchange(other.registry_, nullptr);
  queue_ = std::move(other.queue_);
  return *this;
}

GpuQueueRegistry::OperationLease::~OperationLease() { release(); }

void GpuQueueRegistry::OperationLease::release() {
  if (registry_ == nullptr) {
    return;
  }
  registry_->release_operation(queue_);
  registry_ = nullptr;
  queue_.reset();
}

GpuQueueRegistry::RegistrationTransaction::~RegistrationTransaction() {
  registry_.finish_registration(identity_);
}

GpuQueueRegistry::QueueRecord::~QueueRecord() { close_binding(); }

void GpuQueueRegistry::QueueRecord::close_binding() noexcept { binding.reset(); }

GpuQueueRegistry::~GpuQueueRegistry() { close_all(false); }

GpuQueueRegistry::RegistrationRollback::~RegistrationRollback() {
  if (!committed_) {
    (void)gpu_vm_.release_queue(address_space_);
  }
}

void GpuQueueRegistry::close_all(bool reopen_registration) {
  std::vector<std::shared_ptr<QueueRecord>> queues;
  {
    std::unique_lock lock(mutex_);
    condition_.wait(lock, [this]() { return !close_all_in_progress_; });
    close_all_in_progress_ = true;
    admission_open_ = false;
    ++admission_epoch_;
    if (admission_epoch_ == 0) {
      ++admission_epoch_;
    }
    condition_.wait(lock, [this]() { return active_registrations_ == 0 && active_closes_ == 0; });
    for (uint32_t index = 0; index < slots_.size(); ++index) {
      Slot &slot = slots_[index];
      if (!slot.queue) {
        continue;
      }
      slot.queue->state = QueueState::Closing;
      ++active_closes_;
      queues.push_back(slot.queue);
      slot.queue.reset();
      ++slot.generation;
      if (slot.generation == 0) {
        ++slot.generation;
      }
      free_slots_.push_back(index);
    }
    condition_.wait(lock, [&queues]() {
      return std::ranges::all_of(queues, [](const std::shared_ptr<QueueRecord> &queue) {
        return queue->active_operations == 0;
      });
    });
  }
  for (std::shared_ptr<QueueRecord> &queue : queues) {
    (void)close(std::move(queue));
  }
  {
    std::unique_lock lock(mutex_);
    condition_.wait(lock, [this]() { return active_closes_ == 0; });
    ++lifecycle_epoch_;
    if (lifecycle_epoch_ == 0) {
      ++lifecycle_epoch_;
    }
    admission_open_ = reopen_registration;
    close_all_in_progress_ = false;
    condition_.notify_all();
  }
}

QueueHandle GpuQueueRegistry::allocate_locked(std::shared_ptr<QueueRecord> queue) {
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
  return {.slot = slot_index, .generation = slot.generation};
}

std::shared_ptr<GpuQueueRegistry::QueueRecord>
GpuQueueRegistry::find_locked(QueueHandle handle) const {
  if (!handle || handle.slot >= slots_.size()) {
    return {};
  }
  const Slot &slot = slots_[handle.slot];
  if (slot.generation != handle.generation || !slot.queue ||
      slot.queue->state != QueueState::Open) {
    return {};
  }
  return slot.queue;
}

bool GpuQueueRegistry::identity_exists_locked(const QueueIdentity &identity) const {
  return std::ranges::any_of(slots_, [&identity](const Slot &slot) {
    return slot.queue != nullptr && slot.queue->state != QueueState::Dead &&
           slot.queue->identity.process_id == identity.process_id &&
           slot.queue->identity.queue_id == identity.queue_id;
  });
}

bool GpuQueueRegistry::identity_is_pending_locked(const QueueIdentity &identity) const {
  return pending_identities_.contains({identity.process_id, identity.queue_id});
}

GpuQueueRegistry::OperationLease GpuQueueRegistry::acquire_operation(QueueHandle handle) {
  std::lock_guard lock(mutex_);
  std::shared_ptr<QueueRecord> queue = find_locked(handle);
  if (!queue) {
    return {};
  }
  ++queue->active_operations;
  return OperationLease(*this, std::move(queue));
}

void GpuQueueRegistry::release_operation(const std::shared_ptr<QueueRecord> &queue) {
  std::lock_guard lock(mutex_);
  assert(queue->active_operations != 0);
  --queue->active_operations;
  condition_.notify_all();
}

void GpuQueueRegistry::close(std::shared_ptr<QueueRecord> queue, QueueHandle handle) {
  queue->close_binding();
  const bool released = gpu_vm_.release_queue(queue->identity.address_space);
  assert(released);
  (void)released;
  {
    std::lock_guard lock(mutex_);
    assert(queue->state == QueueState::Closing);
    assert(active_closes_ != 0);
    // Reserve the identity until the binding and its VM lease are gone.
    // close_all() already detached every slot with admission disabled.
    if (handle) {
      Slot &slot = slots_[handle.slot];
      assert(slot.generation == handle.generation);
      assert(slot.queue == queue);
      slot.queue.reset();
      ++slot.generation;
      if (slot.generation == 0) {
        ++slot.generation;
      }
      free_slots_.push_back(handle.slot);
    }
    queue->state = QueueState::Dead;
    --active_closes_;
    condition_.notify_all();
  }
}

void GpuQueueRegistry::finish_registration(std::pair<uint32_t, uint32_t> identity) {
  std::lock_guard lock(mutex_);
  assert(active_registrations_ != 0);
  const std::size_t erased = pending_identities_.erase(identity);
  assert(erased == 1);
  (void)erased;
  --active_registrations_;
  condition_.notify_all();
}

QueueHandle GpuQueueRegistry::register_queue(const QueueRegistrationRequest &request) {
  if (!request.binding_factory || !request.identity.address_space) {
    return {};
  }
  uint64_t admission_epoch = 0;
  {
    std::lock_guard lock(mutex_);
    if (!admission_open_ || identity_exists_locked(request.identity) ||
        identity_is_pending_locked(request.identity)) {
      return {};
    }
    pending_identities_.emplace(request.identity.process_id, request.identity.queue_id);
    admission_epoch = admission_epoch_;
    ++active_registrations_;
  }
  RegistrationTransaction transaction(*this, request.identity.process_id,
                                      request.identity.queue_id);
  const std::optional<AddressSpaceInfo> address_space =
      gpu_vm_.retain_queue_address_space(request.identity.address_space);
  if (!address_space) {
    return {};
  }

  RegistrationRollback rollback(gpu_vm_, request.identity.address_space);
  QueueBindingCreateResult bound = request.binding_factory->create_binding(request);
  if (!bound) {
    return {};
  }
  std::shared_ptr<QueueRecord> queue = std::make_shared<QueueRecord>(request.identity);
  queue->binding = std::move(bound.binding);

  QueueHandle handle;
  {
    std::lock_guard lock(mutex_);
    if (admission_open_ && admission_epoch_ == admission_epoch &&
        !identity_exists_locked(request.identity)) {
      handle = allocate_locked(queue);
    }
  }
  if (handle) {
    rollback.commit();
    return handle;
  }
  return {};
}

QueueReconfigureResult GpuQueueRegistry::reconfigure_queue(QueueHandle handle,
                                                           QueueReconfigureRequest request) {
  OperationLease queue = acquire_operation(handle);
  if (!queue) {
    return {};
  }
  std::lock_guard control(queue->control_mutex);
  return {.found = true, .status = queue->binding->reconfigure(request)};
}

QueueCuSelectionStatus GpuQueueRegistry::set_cu_mask(QueueHandle handle, const QueueCuMask &mask) {
  OperationLease queue = acquire_operation(handle);
  if (!queue) {
    return QueueCuSelectionStatus::Stale;
  }
  std::lock_guard control(queue->control_mutex);
  return queue->binding->set_cu_mask(mask);
}

QueueSubmissionResult GpuQueueRegistry::submit_producer(QueueHandle handle,
                                                        uint64_t producer_value) {
  OperationLease queue = acquire_operation(handle);
  if (!queue) {
    return {};
  }
  return {.found = true, .status = queue->binding->submit_producer(producer_value)};
}

QueueCloseResult GpuQueueRegistry::unregister_queue(QueueHandle handle, QueueCloseMode mode) {
  std::shared_ptr<QueueRecord> queue;
  {
    std::unique_lock lock(mutex_);
    // Preemption and forced removal fence any earlier close before the caller releases
    // queue memory. A graceful close may reopen the handle for us to cancel.
    condition_.wait(lock, [&]() {
      if (close_all_in_progress_) {
        return false;
      }
      if (mode == QueueCloseMode::Graceful || !handle || handle.slot >= slots_.size()) {
        return true;
      }
      const Slot &slot = slots_[handle.slot];
      return slot.generation != handle.generation || !slot.queue ||
             slot.queue->state != QueueState::Closing;
    });
    queue = find_locked(handle);
    if (!queue) {
      return {};
    }
    queue->state = QueueState::Closing;
    ++active_closes_;
    condition_.wait(lock, [&queue]() { return queue->active_operations == 0; });
  }

  QueuePreemptionState preemption;
  const QueuePrepareCloseStatus prepared =
      mode == QueueCloseMode::ForceCancel ? QueuePrepareCloseStatus::Ready
      : mode == QueueCloseMode::Destroy   ? queue->binding->prepare_destroy_close()
      : mode == QueueCloseMode::Preempt   ? queue->binding->prepare_preempt_close(preemption)
                                          : queue->binding->prepare_close();
  if (prepared != QueuePrepareCloseStatus::Ready) {
    std::lock_guard lock(mutex_);
    queue->state = QueueState::Open;
    --active_closes_;
    condition_.notify_all();
    return {.found = true,
            .status = prepared == QueuePrepareCloseStatus::Busy ? QueueCloseStatus::Busy
                                                                : QueueCloseStatus::Faulted};
  }

  close(std::move(queue), handle);
  return {.found = true, .status = QueueCloseStatus::Closed, .preemption = preemption};
}

void GpuQueueRegistry::close_all() { close_all(true); }

bool GpuQueueRegistry::contains(QueueHandle handle) const {
  std::lock_guard lock(mutex_);
  return find_locked(handle) != nullptr;
}

std::size_t GpuQueueRegistry::active_queues() const {
  std::lock_guard lock(mutex_);
  std::size_t count = 0;
  for (const Slot &slot : slots_) {
    count += slot.queue != nullptr;
  }
  return count;
}

uint64_t GpuQueueRegistry::lifecycle_epoch() const {
  std::lock_guard lock(mutex_);
  return lifecycle_epoch_;
}

bool GpuQueueRegistry::accepting_registrations_for_test() const {
  std::lock_guard lock(mutex_);
  return admission_open_;
}

} // namespace rocjitsu::amdgpu
