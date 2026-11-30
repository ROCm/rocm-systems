// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file events.cpp
/// @brief KFD event ioctl implementations for the simulated driver.
///
/// @details Implements the EventState methods that model KFD's event
/// lifecycle and the SimulatedKfd ioctl wrappers that delegate to them.

#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "util/log.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <optional>
#include <pthread.h>
#include <span>
#include <unistd.h>

namespace rocjitsu {

namespace {

constexpr uint64_t kUnsignaledEventSlot = UINT64_MAX;

void write_event_slot(void *page, size_t page_size, uint32_t event_id, uint64_t value) {
  if (!page || event_id >= page_size / sizeof(uint64_t)) {
    return;
  }
  auto *slots = static_cast<uint64_t *>(page);
  std::atomic_ref<uint64_t>(slots[event_id]).store(value, std::memory_order_release);
}

} // namespace

EventState::~EventState() {
  if (backing_fd_ >= 0) {
    libc_passthrough().close(backing_fd_);
  }
}

void EventState::adopt_page(void *ptr, size_t size) {
  assert(ptr && "adopt_page called with null pointer");
  assert(size > 0 && "adopt_page called with zero size");
  std::lock_guard<std::mutex> lock(mutex_);
  if (page_) {
    return;
  }
  page_ = ptr;
  page_size_ = size;
}

bool EventState::release_page(void *ptr) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (page_ != ptr) {
    return false;
  }
  page_ = nullptr;
  page_size_ = 0;
  return true;
}

std::optional<size_t> EventState::page_size_if_base(const void *ptr) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return page_ == ptr && page_size_ != 0 ? std::optional<size_t>(page_size_) : std::nullopt;
}

bool EventState::overlaps_page(const void *ptr, size_t size) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!ptr || size == 0 || !page_ || page_size_ == 0) {
    return false;
  }
  const auto address = reinterpret_cast<uintptr_t>(ptr);
  const auto page = reinterpret_cast<uintptr_t>(page_);
  return address <= page ? page - address < size : address - page < page_size_;
}

void EventState::activate_waiters(GpuEvent &event) {
  // KFD delivers a signal to every waiter registered for signals. In particular,
  // auto-reset clears the shared flag, not these per-wait activations: otherwise
  // legacy waits lose the wake, and wait-all forgets signals received earlier.
  for (auto *waiter : event.waiters) {
    if (waiter->listen_for_signals) {
      waiter->activated = true;
      waiter->cv->notify_one();
    }
  }
}

bool EventState::has_signal_waiters(const GpuEvent &event) {
  return std::any_of(event.waiters.begin(), event.waiters.end(),
                     [](const EventWaiter *waiter) { return waiter->listen_for_signals; });
}

void EventState::signal_event(GpuEvent &event) {
  event.signaled = !event.auto_reset || !has_signal_waiters(event);
  if (!(++event.event_age)) {
    event.event_age = 2;
  }
  activate_waiters(event);
}

void EventState::signal_interrupt(uint32_t event_id, bool signal_mailbox_updated) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!page_) {
    return;
  }
  auto *slots = static_cast<uint64_t *>(page_);
  auto event = events_.find(event_id);
  if (event != events_.end() && event->second.event_type == KFD_IOC_EVENT_SIGNAL &&
      event_id < page_size_ / sizeof(uint64_t)) {
    const uint64_t previous = std::atomic_ref<uint64_t>(slots[event_id])
                                  .exchange(kUnsignaledEventSlot, std::memory_order_acq_rel);
    if (!signal_mailbox_updated || previous != kUnsignaledEventSlot) {
      signal_event(event->second);
      return;
    }
  }
  // An absent, invalid, or unmarked context can still accompany other marked
  // mailboxes. KFD falls back to scanning those slots.
  for (auto &[id, pending] : events_) {
    if (pending.event_type != KFD_IOC_EVENT_SIGNAL || id >= page_size_ / sizeof(uint64_t)) {
      continue;
    }
    if (std::atomic_ref<uint64_t>(slots[id]).exchange(
            kUnsignaledEventSlot, std::memory_order_acq_rel) != kUnsignaledEventSlot) {
      signal_event(pending);
    }
  }
}

void EventState::notify_idle() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto &[id, event] : events_) {
    if (event.event_type == KFD_IOC_EVENT_SIGNAL) {
      signal_event(event);
    }
  }
}

bool EventState::signal_memory_fault(const MemoryFault &fault) {
  std::lock_guard<std::mutex> lock(mutex_);
  bool delivered = false;
  for (auto &[id, ev] : events_) {
    if (ev.event_type != KFD_IOC_EVENT_MEMORY) {
      continue;
    }
    // Memory-exception events have no GPU signal mailbox. WAIT_EVENTS carries
    // their fault payload to the runtime's parked handler thread.
    ev.fault = fault;
    ev.signaled = !ev.auto_reset || !has_signal_waiters(ev);
    activate_waiters(ev);
    delivered = true;
  }
  return delivered;
}

/// @brief Set the closing flag and wake all waiters across all events.
void EventState::notify_closing() {
  std::lock_guard<std::mutex> lock(mutex_);
  closing_.store(true, std::memory_order_release);
  for (auto &[id, ev] : events_) {
    for (auto *waiter : ev.waiters) {
      waiter->cv->notify_one();
    }
  }
}

/// @brief Write KFD_SIGNAL_EVENT_LIMIT to all event page slots.
void EventState::signal_page_shutdown() {
  // Hold mutex_ across the page_ read+write: release_page() (called from munmap)
  // clears page_/page_size_ under the SAME lock and then unmaps the mapping, so
  // without this an unmap could race in and leave us writing through a freed
  // pointer (and racing page_/page_size_). This is the same discipline the CP
  // interrupt path (signal_interrupt) uses to touch the mapping safely.
  std::lock_guard<std::mutex> lock(mutex_);
  if (!page_) {
    return;
  }
  auto *slots = static_cast<uint64_t *>(page_);
  size_t count = page_size_ / sizeof(uint64_t);
  for (size_t i = 0; i < count; ++i) {
    std::atomic_ref<uint64_t>(slots[i]).store(KFD_SIGNAL_EVENT_LIMIT, std::memory_order_release);
  }
}

/// @brief Release parked waiters without mutating any event or page state.
void EventState::begin_wait_cancel() {
  std::lock_guard<std::mutex> lock(mutex_);
  wait_cancelled_.store(true, std::memory_order_release);
  for (auto &[id, ev] : events_) {
    for (auto *waiter : ev.waiters) {
      waiter->cv->notify_one();
    }
  }
}

void EventState::reset() {
  closing_.store(false, std::memory_order_release);
  wait_cancelled_.store(false, std::memory_order_release);
}

bool EventState::is_closing() const { return closing_.load(std::memory_order_acquire); }

int EventState::ensure_backing(size_t length, const std::function<int(size_t)> &create_backing) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (backing_fd_ >= 0) {
    return backing_fd_;
  }
  backing_fd_ = create_backing(length);
  return backing_fd_;
}

int EventState::backing_fd() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return backing_fd_;
}

size_t EventState::waiter_count(uint32_t event_id) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = events_.find(event_id);
  return it == events_.end() ? 0 : it->second.waiters.size();
}

bool EventState::has_page() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return page_ != nullptr;
}

/// @brief Allocate a new KFD event and return its ID and slot index.
int EventState::create_event(void *arg, uint32_t gpu_id) {
  assert(arg && "create_event called with null arg");
  auto *args = static_cast<kfd_ioctl_create_event_args *>(arg);
  std::lock_guard<std::mutex> lock(mutex_);

  uint32_t max_slots = page_size_ > 0 ? static_cast<uint32_t>(page_size_ / sizeof(uint64_t))
                                      : KFD_SIGNAL_EVENT_LIMIT;
  if (next_event_id_ >= std::min(max_slots, static_cast<uint32_t>(KFD_SIGNAL_EVENT_LIMIT))) {
    return -ENOSPC;
  }

  GpuEvent ev{};
  ev.event_id = next_event_id_++;
  ev.event_type = args->event_type;
  ev.auto_reset = args->auto_reset != 0;
  ev.event_age = 1;

  events_[ev.event_id] = ev;
  write_event_slot(page_, page_size_, ev.event_id, kUnsignaledEventSlot);

  args->event_id = ev.event_id;
  args->event_trigger_data = ev.event_id;
  args->event_slot_index = ev.event_id;
  args->event_page_offset = KFD_MMAP_TYPE_EVENTS | kfd_mmap_gpu_id(gpu_id);

  util::Logger::cp([&](auto &os) {
    os << std::format("CREATE_EVENT: event_id={} type={} auto_reset={} gpu_id={}", ev.event_id,
                      ev.event_type, ev.auto_reset, gpu_id);
  });

  return 0;
}

/// @brief Destroy an event, wake its waiters, and mark its page slot.
int EventState::destroy_event(void *arg) {
  assert(arg && "destroy_event called with null arg");
  auto *args = static_cast<kfd_ioctl_destroy_event_args *>(arg);
  // The slot write stays UNDER mutex_ with the erase. release_page() (from munmap)
  // clears page_/page_size_ under this same lock and then unmaps; writing after
  // dropping it could store through a freed pointer, and would race page_/page_size_
  // besides. Same discipline as signal_interrupt()/signal_page_shutdown().
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = events_.find(args->event_id);
  if (it != events_.end()) {
    for (auto *waiter : it->second.waiters) {
      waiter->cv->notify_one();
    }
    events_.erase(it);
  }
  write_event_slot(page_, page_size_, args->event_id, kUnsignaledEventSlot);
  return 0;
}

/// @brief Advance the event age and deliver to waiting or future callers.
int EventState::set_event(void *arg) {
  assert(arg && "set_event called with null arg");
  auto *args = static_cast<kfd_ioctl_set_event_args *>(arg);
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = events_.find(args->event_id);
  if (it == events_.end()) {
    util::Logger::warn("SET_EVENT_MISS: event_id=", args->event_id,
                       " events_.size()=", events_.size());
    return -EINVAL;
  }
  signal_event(it->second);
  util::Logger::cp("SET_EVENT: event_id=", args->event_id, " age=", it->second.event_age,
                   " waiters=", it->second.waiters.size());
  return 0;
}

/// @brief Clear an event's signaled flag without revoking waiter activations.
int EventState::reset_event(void *arg) {
  assert(arg && "reset_event called with null arg");
  auto *args = static_cast<kfd_ioctl_reset_event_args *>(arg);
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = events_.find(args->event_id);
  if (it == events_.end()) {
    return -EINVAL;
  }
  it->second.signaled = false;
  return 0;
}

/// @brief Block until waited events satisfy the predicate, or timeout/close.
int EventState::wait_events(void *arg, uint32_t process_id) {
  assert(arg && "wait_events called with null arg");
  auto *args = static_cast<kfd_ioctl_wait_events_args *>(arg);
  auto *ev_data = reinterpret_cast<kfd_event_data *>(args->events_ptr);
  const bool wait_all = args->wait_for_all != 0;
  // A zero-event wait is vacuously satisfied, matching the kernel: with
  // num_events == 0, kfd_wait_on_events() allocates a zero-length waiter array
  // (kcalloc returns ZERO_SIZE_PTR, so no -ENOMEM), runs no init loop, and
  // test_event_condition() reports COMPLETE because activated_count == num_events
  // is 0 == 0 -- so the ioctl returns 0. Answering it here rather than falling into
  // the wait below is ALSO what keeps the teardown wake total: such a call
  // registers no condition variable for begin_wait_cancel() to notify, and (with
  // wait_for_all == 0) its readiness predicate would be false forever, so it must
  // never be allowed to block: it would hold the interposer's driver snapshot
  // forever, and the object could then never be destroyed.
  if (args->num_events == 0) {
    args->wait_result = KFD_IOC_WAIT_RESULT_COMPLETE;
    return 0;
  }
  util::Logger::cp([&](auto &os) {
    os << "WAIT_EVENTS: pid=" << process_id << " num=" << args->num_events
       << " timeout=" << args->timeout << " wait_all=" << wait_all;
    for (uint32_t i = 0; i < args->num_events && i < 4; ++i) {
      os << " ev[" << i << "]=" << ev_data[i].event_id
         << "(age=" << ev_data[i].signal_event_data.last_event_age << ")";
    }
  });

  auto satisfied = [](const GpuEvent &ev, const kfd_event_data &ed) -> bool {
    return ev.signaled ||
           (ev.event_type == KFD_IOC_EVENT_SIGNAL && ed.signal_event_data.last_event_age != 0 &&
            ev.event_age != ed.signal_event_data.last_event_age);
  };

  std::optional<std::condition_variable> my_cv(std::in_place);
  std::vector<EventWaiter> waiters(args->num_events);
  std::unique_lock<std::mutex> lock(mutex_);

  // A cancelled/closing call must not consume pending auto-reset signals.
  if (closing_) {
    return -EBADF;
  }
  if (wait_cancelled_) {
    args->wait_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    return 0;
  }

  class WaiterRegistration {
  public:
    WaiterRegistration(decltype(events_) &events, std::span<const kfd_event_data> requested,
                       std::span<EventWaiter> waiters)
        : events(events), requested(requested), waiters(waiters) {}

    decltype(events_) &events;
    std::span<const kfd_event_data> requested;
    std::span<EventWaiter> waiters;

    ~WaiterRegistration() { unlink(); }

    void unlink() {
      for (size_t i = 0; i < waiters.size(); ++i) {
        if (auto found = events.find(requested[i].event_id); found != events.end()) {
          std::erase(found->second.waiters, &waiters[i]);
        }
      }
      waiters = {};
    }
  } registration{events_, {ev_data, args->num_events}, waiters};

  for (uint32_t i = 0; i < args->num_events; ++i) {
    auto it = events_.find(ev_data[i].event_id);
    if (it == events_.end()) {
      continue;
    }
    auto &ev = it->second;
    const bool activated = satisfied(ev, ev_data[i]);
    waiters[i] = {&*my_cv, activated, !activated,
                  ev.event_type == KFD_IOC_EVENT_SIGNAL &&
                      ev_data[i].signal_event_data.last_event_age != 0};
    // Consume an already-pending auto-reset signal when this waiter takes it,
    // so a later legacy wait cannot steal it while a wait-all is still parked.
    if (ev.auto_reset) {
      ev.signaled = false;
    }
    // Even an initially satisfied entry must wake if its event is destroyed
    // while a wait-all call is still blocked on a different event.
    ev.waiters.push_back(&waiters[i]);
  }

  auto is_ready = [&]() -> bool {
    if (closing_ || wait_cancelled_) {
      return true;
    }
    bool all_satisfied = true;
    bool any_satisfied = false;
    for (uint32_t i = 0; i < args->num_events; ++i) {
      auto it = events_.find(ev_data[i].event_id);
      if (it == events_.end()) {
        return true;
      }
      if (waiters[i].activated) {
        any_satisfied = true;
      } else {
        all_satisfied = false;
      }
    }
    return wait_all ? all_satisfied : any_satisfied;
  };

  const bool is_poll = args->timeout == 0;
  if (!is_poll) {
    // The condition-variable wait reacquires the event mutex before native exit.
    struct WaitCleanup {
      WaiterRegistration &registration;
      std::unique_lock<std::mutex> &lock;
      std::vector<EventWaiter> &waiters;
      std::optional<std::condition_variable> &cv;
    } cleanup{registration, lock, waiters, my_cv};
    const auto release_wait = +[](void *argument) {
      auto &state = *static_cast<WaitCleanup *>(argument);
      const int saved_errno = errno;
      state.registration.unlink();
      state.lock.unlock();
      std::vector<EventWaiter>{}.swap(state.waiters);
      state.cv.reset();
      errno = saved_errno;
    };
    pthread_cleanup_push(release_wait, &cleanup);
    if (args->timeout == kWaitEventsInfiniteMs) {
      my_cv->wait(lock, is_ready);
    } else {
      my_cv->wait_for(lock, std::chrono::milliseconds(args->timeout), is_ready);
    }
    pthread_cleanup_pop(0);
  }

  if (closing_) {
    return -EBADF;
  }

  // Teardown released us early (begin_wait_cancel). Report a benign timeout rather
  // than -EBADF so the caller unwinds through the re-poll path it already has for a
  // timeout, instead of meeting an error it never sees from a healthy driver; the
  // fd itself is still open at this point, so -EBADF would also be a lie. This is a
  // ONE-WAY latch for this process's lifetime -- teardown is committed before
  // begin_local_shutdown() is called, and reset() only ever runs on a freshly created
  // KfdProcess, never on the reuse path -- so every later
  // wait on this process returns TIMEOUT too, which is what keeps a caller polling
  // rather than blocking while the driver goes away. Checked before the per-event
  // scan so the answer does not depend on events partially satisfied mid-cancel.
  if (wait_cancelled_) {
    args->wait_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    return 0;
  }

  bool any_ready = false;
  bool any_destroyed = false;
  bool all_ready = true;
  for (uint32_t i = 0; i < args->num_events; ++i) {
    any_destroyed |= !events_.contains(ev_data[i].event_id);
    any_ready |= waiters[i].activated;
    all_ready &= waiters[i].activated;
  }

  if (any_destroyed) {
    args->wait_result = KFD_IOC_WAIT_RESULT_FAIL;
  } else if (wait_all ? all_ready : any_ready) {
    args->wait_result = KFD_IOC_WAIT_RESULT_COMPLETE;
  } else {
    args->wait_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
  }

  // KFD copies event data only on completion. Advancing ages on a partial
  // wait-all timeout would make a retry forget signals it already observed.
  if (args->wait_result == KFD_IOC_WAIT_RESULT_COMPLETE) {
    for (uint32_t i = 0; i < args->num_events; ++i) {
      if (!waiters[i].activated) {
        continue;
      }
      auto &ev = events_.find(ev_data[i].event_id)->second;
      if (waiters[i].event_age_enabled) {
        ev_data[i].signal_event_data.last_event_age = ev.event_age;
      }
      if (ev.event_type == KFD_IOC_EVENT_MEMORY) {
        // The union member the runtime reads for this event type. Report the
        // address that faulted so the failure names its own cause.
        auto &exception = ev_data[i].memory_exception_data;
        exception = {};
        exception.va = ev.fault.va;
        exception.gpu_id = ev.fault.gpu_id;
        exception.failure.NotPresent = ev.fault.not_present ? 1u : 0u;
        exception.failure.ReadOnly = ev.fault.read_only ? 1u : 0u;
      }
    }
  }

  static thread_local uint32_t wait_log_counter = 0;
  if (args->wait_result == KFD_IOC_WAIT_RESULT_COMPLETE) {
    for (uint32_t i = 0; i < args->num_events && i < 4; ++i) {
      auto it = events_.find(ev_data[i].event_id);
      uint64_t age = (it != events_.end()) ? it->second.event_age : 999;
      util::Logger::cp([&](auto &os) {
        os << std::format("WAIT_COMPLETE: pid={} ev={} age={} poll_count={} is_poll={}", process_id,
                          ev_data[i].event_id, age, wait_log_counter, is_poll);
      });
    }
    wait_log_counter = 0;
  } else if (++wait_log_counter % 100 == 1) {
    for (uint32_t i = 0; i < args->num_events && i < 4; ++i) {
      auto it = events_.find(ev_data[i].event_id);
      uint64_t age = (it != events_.end()) ? it->second.event_age : 999;
      uint64_t caller_age = ev_data[i].signal_event_data.last_event_age;
      uint8_t etype = (it != events_.end()) ? it->second.event_type : 255;
      util::Logger::cp([&](auto &os) {
        os << std::format("WAIT_UNSATISFIED: pid={} ev={} age={} caller_age={} type={} result={} "
                          "poll_count={} wait_all={} num_events={} auto_reset={}",
                          process_id, ev_data[i].event_id, age, caller_age, (unsigned)etype,
                          args->wait_result, wait_log_counter, wait_all, args->num_events,
                          (it != events_.end()) ? it->second.auto_reset : false);
      });
    }
  }

  return 0;
}

/// @brief SimulatedKfd wrapper for CREATE_EVENT.
/// @details Resolves the dGPU event page from the allocation table before
///          delegating to EventState.
int SimulatedKfd::create_event_ioctl(KfdProcess &proc, void *arg) {
  auto *args = static_cast<kfd_ioctl_create_event_args *>(arg);
  if (args->event_page_offset != 0 && !proc.event_state_.has_page()) {
    uint64_t raw = static_cast<uint64_t>(args->event_page_offset);
    std::lock_guard<std::mutex> alock(proc.alloc_mutex_);
    auto it = proc.allocations_.find(raw >> 12);
    if (it == proc.allocations_.end() || !it->second.host_ptr) {
      it = proc.allocations_.find(raw);
    }
    if (it != proc.allocations_.end() && it->second.host_ptr) {
      util::Logger::vm("CREATE_EVENT: adopted event page handle=", it->first, " ptr=0x", std::hex,
                       reinterpret_cast<uintptr_t>(it->second.host_ptr), " size=", std::dec,
                       it->second.size);
      proc.event_state_.adopt_page(it->second.host_ptr, it->second.size);
    } else {
      util::Logger::vm("CREATE_EVENT: event_page_offset=0x", std::hex, raw,
                       " could not find valid allocation");
    }
  }
  return proc.event_state_.create_event(arg, gpu_id());
}

int SimulatedKfd::destroy_event_ioctl(KfdProcess &proc, void *arg) {
  return proc.event_state_.destroy_event(arg);
}

int SimulatedKfd::set_event_ioctl(KfdProcess &proc, void *arg) {
  auto *args = static_cast<kfd_ioctl_set_event_args *>(arg);
  util::Logger::cp("SET_EVENT_IOCTL: pid=", proc.process_id(), " event_id=", args->event_id);
  return proc.event_state_.set_event(arg);
}

int SimulatedKfd::reset_event_ioctl(KfdProcess &proc, void *arg) {
  return proc.event_state_.reset_event(arg);
}

int SimulatedKfd::wait_events_ioctl(KfdProcess &proc, void *arg) {
  return proc.event_state_.wait_events(arg, proc.process_id());
}

} // namespace rocjitsu
