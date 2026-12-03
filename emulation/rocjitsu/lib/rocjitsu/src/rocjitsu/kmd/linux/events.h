// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_KMD_LINUX_EVENTS_H_
#define ROCJITSU_KMD_LINUX_EVENTS_H_

/// @file events.h
/// @brief KFD event subsystem for the simulated driver.
///
/// @details Models the kernel's KFD event infrastructure: event creation,
/// signaling, reset, destruction, and blocking waits. Each event maintains a
/// per-event waiter list matching the kernel's wait_queue model — when an event
/// fires, only threads registered on that specific event are woken.
///
/// Signal events maintain an age counter starting at 1. Nonzero caller ages
/// detect a changed counter; age zero uses the legacy signaled flag. Each
/// registered waiter latches activation independently of the auto-reset flag.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

struct kfd_hsa_memory_exception_data;

namespace rocjitsu {

/// @brief A GPU memory violation, as the driver reports it to the runtime.
///
/// @details Mirrors the fields of kfd_hsa_memory_exception_data that this
/// driver can populate, without pulling the KFD uapi into every consumer of
/// this header. Hardware raises a VM fault; KFD turns it into an event of type
/// KFD_IOC_EVENT_MEMORY carrying the offending address, and the runtime decides
/// what to do about it. Modelling the report rather than inventing a policy is
/// what lets an invalid GPU access surface the same way it would on silicon.
struct MemoryFault {
  uint64_t va = 0;         ///< Faulting GPU virtual address.
  uint32_t gpu_id = 0;     ///< KFD gpu_id of the device that faulted.
  bool not_present = true; ///< Address has no mapping, or none the GPU may use.
  bool read_only = false;  ///< Write to a mapping that permits only reads.
  /// Neither bit set reports a refusal whose cause could not be established.
  /// The faulting address is exact unless the fault was forwarded by a debugger
  /// that had already discarded it, as KFD reports a NULL vm_fault_exc_data.
  bool imprecise = false;
};

/// @brief The payload KFD reports for @p fault in a memory event or exception query.
kfd_hsa_memory_exception_data to_kfd_memory_exception_data(const MemoryFault &fault);

/// @brief KFD event subsystem state.
///
/// @details Owns all event-related state for the simulated driver: the event
/// table, event page, and synchronization primitives. The SimulatedKfd
/// delegates event ioctls to this class and accesses the event page and backing descriptor
/// for mmap/munmap operations.
class EventState {
public:
  ~EventState();

  /// @brief Handle KFD CREATE_EVENT ioctl.
  /// @param arg Pointer to kfd_ioctl_create_event_args.
  /// @param gpu_id KFD gpu_id for the event page mmap offset.
  /// @returns 0 on success, -ENOSPC if event limit reached.
  int create_event(void *arg, uint32_t gpu_id);

  /// @brief Handle KFD DESTROY_EVENT ioctl.
  /// @param arg Pointer to kfd_ioctl_destroy_event_args.
  /// @details Wakes all waiters on the destroyed event and writes a sentinel
  ///          to its event page slot.
  /// @returns 0 unconditionally.
  int destroy_event(void *arg);

  /// @brief Handle KFD SET_EVENT ioctl.
  /// @param arg Pointer to kfd_ioctl_set_event_args.
  /// @details Increments event_age and activates all registered waiters.
  ///          CPU event state does not alter the GPU-written mailbox.
  /// @returns 0 on success, -EINVAL if event_id not found.
  int set_event(void *arg);

  /// @brief Handle KFD RESET_EVENT ioctl.
  /// @param arg Pointer to kfd_ioctl_reset_event_args.
  /// @details Clears signaled without changing the age or registered activations.
  /// @returns 0 on success, -EINVAL if event_id not found.
  int reset_event(void *arg);

  /// @brief Handle KFD WAIT_EVENTS ioctl.
  /// @param arg Pointer to kfd_ioctl_wait_events_args.
  /// @details Blocks the caller until waited-on signal events satisfy the
  ///          legacy/age predicate, respecting wait_for_all (AND vs OR semantics).
  ///          Registers per-event activation records sharing a call-local CV.
  /// @returns 0 on success, -EBADF if the driver is closing.
  int wait_events(void *arg, uint32_t process_id = 0);

  /// @brief Adopt a pre-allocated event page from the FMM allocator (dGPU path).
  /// @details Idempotent, subsequent calls after the first are no-ops.
  void adopt_page(void *ptr, size_t size);

  /// @brief If @p ptr is the adopted event page, clear page_/page_size_ and return true.
  /// @details Clears the fields under mutex_ so the CP interrupt thread (which
  /// reads page_/page_size_ under the same lock in signal_interrupt) can never race
  /// a concurrent munmap tearing the mapping down.
  [[nodiscard]] bool release_page(void *ptr);

  /// @brief Return the adopted page size only when @p ptr is its base.
  [[nodiscard]] std::optional<size_t> page_size_if_base(const void *ptr) const;

  /// @brief True if a CPU mapping would replace any part of the adopted page.
  /// @details Takes mutex_ so fixed mmap preflight sees the same page protected
  /// by signal_interrupt() and release_page().
  [[nodiscard]] bool overlaps_page(const void *ptr, size_t size) const;

  /// @brief Deliver a packet interrupt, acknowledging its GPU-written mailbox.
  /// @param signal_mailbox_updated Whether this interrupt requires a
  /// marked mailbox. GC 12.1 CP can signal directly by ID; other handlers require
  /// a marked named slot. An absent, invalid, or unmarked ID scans marked slots.
  void signal_interrupt(uint32_t event_id, bool signal_mailbox_updated);

  /// @brief Preserve the simulator's synthetic wake of signal waiters on queue idle.
  /// @details This notification is not a hardware interrupt with event context zero.
  void notify_idle();

  /// @brief Deliver a memory violation to this process's memory-exception event.
  /// @details Finds the process's KFD_IOC_EVENT_MEMORY event -- the runtime
  /// creates exactly one and parks a handler thread on it -- records @p fault as
  /// its payload for the next WAIT_EVENTS to collect, and activates its waiters.
  /// @returns false when the process registered no such event, in which case the
  ///          violation has nowhere to go and the caller should say so itself.
  bool signal_memory_fault(const MemoryFault &fault);

  /// @brief Wake all event waiters for driver shutdown.
  /// @details Sets the closing flag and notifies every registered waiter
  ///          across all events.
  void notify_closing();

  /// @brief Write sentinel values to all event page slots for shutdown.
  /// @details Writes KFD_SIGNAL_EVENT_LIMIT to every slot during shutdown.
  ///          Takes mutex_ so it cannot race a concurrent release_page()/munmap
  ///          tearing the mapping down.
  void signal_page_shutdown();

  /// @brief Non-destructively release parked waiters so their caller can unwind.
  /// @details The teardown-probe counterpart of notify_closing(): sets a
  ///          cancellation flag and wakes every registered waiter, so a blocking
  ///          WAIT_EVENTS returns a benign KFD_IOC_WAIT_RESULT_TIMEOUT (rc 0) and
  ///          drops the driver snapshot that would otherwise keep the object alive.
  ///          Mutates NO event, slot, or page state. A spurious TIMEOUT is a
  ///          legal KFD outcome every caller already re-polls on; -EBADF (which
  ///          notify_closing() causes) is not, which is why teardown probing must
  ///          use this and only real teardown may close. Idempotent.
  void begin_wait_cancel();

  /// @brief Reset closing state for driver re-open.
  void reset();

  /// @brief Check if the driver is shutting down.
  bool is_closing() const;

  /// @brief Return the stable event-page backing fd, creating it exactly once.
  /// @details The check-and-create runs under mutex_, so concurrent event-page
  /// mmaps cannot each build a backing and hand different fds to different callers
  /// — which would separate client mailbox writes from the driver acknowledgement.
  /// @param length Size to pass to @p create_backing.
  /// @param create_backing Builds the backing and returns its fd, or -1 on failure.
  ///        Called at most once per EventState, with mutex_ held.
  /// @returns The backing fd, or -1 if creation failed.
  int ensure_backing(size_t length, const std::function<int(size_t)> &create_backing);

  /// @brief The backing fd, or -1 if none has been created. Takes mutex_.
  [[nodiscard]] int backing_fd() const;

  /// @brief Number of waiters currently registered on @p event_id.
  /// @details Test seam for deterministically observing that a waiter has parked,
  /// so a test need not sleep and hope. Takes mutex_.
  [[nodiscard]] size_t waiter_count(uint32_t event_id) const;

  /// @brief True if an event page is currently adopted.
  /// @details Takes mutex_, so it cannot race a concurrent release_page()/munmap
  /// the way a direct read of the `page_` field can.
  [[nodiscard]] bool has_page() const;

private:
  int backing_fd_ = -1;  ///< Backing descriptor for the KFD signal event page.
  void *page_ = nullptr; ///< GPU-written event mailboxes, acknowledged by interrupts.
  size_t page_size_ = 0; ///< Size of the mapped event page in bytes.

  /// One WAIT_EVENTS entry. All fields are protected by mutex_; storage belongs
  /// to the wait call and outlives its registration in the event's waiter list.
  struct EventWaiter {
    std::condition_variable *cv = nullptr; ///< Shared by the entries of one wait call.
    bool activated = false;                ///< Latched independently of the shared signaled flag.
    // Initially satisfied entries only need destruction notifications. Keeping
    // them in the list must not consume a later signal intended for a new wait.
    bool listen_for_signals = false;
    bool event_age_enabled = false; ///< Caller opted in to signal-event age copyback.
  };

  /// @brief Internal event representation.
  struct GpuEvent {
    uint32_t event_id = 0;   ///< KFD event ID (1-based, matches slot index).
    uint32_t event_type = 0; ///< HSA event type (0 = signal, others = system).
    bool auto_reset = false; ///< Consume pending state when delivered to a waiter.
    bool signaled = false;   ///< Pending state for new waits, separate from waiter activation.
    uint64_t event_age = 1;  ///< Monotonic age counter (starts at 1, matching real KFD).
    /// Payload for the most recent violation on a memory-exception event.
    MemoryFault fault;
    std::vector<EventWaiter *> waiters; ///< Per-event waiter list (kernel wait_queue).
  };

  /// Latch activation before notification, with mutex_ held by the caller.
  static void activate_waiters(GpuEvent &event);
  static void signal_event(GpuEvent &event);
  static bool has_signal_waiters(const GpuEvent &event);

  mutable std::mutex mutex_;                      ///< Protects all mutable event state.
  std::unordered_map<uint32_t, GpuEvent> events_; ///< Event table keyed by event_id.
  uint32_t next_event_id_ = 1;                    ///< Next event ID to allocate.
  std::atomic<bool> closing_{false};              ///< Set by notify_closing() for shutdown.
  /// @brief Set by begin_wait_cancel() to release waiters without closing.
  std::atomic<bool> wait_cancelled_{false};
};

} // namespace rocjitsu

#endif // ROCJITSU_KMD_LINUX_EVENTS_H_
