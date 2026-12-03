// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/kmd/linux/gpu_alias_ingress.h"
#include "rocjitsu/kmd/linux/kfd_process.h"
#include "rocjitsu/kmd/linux/legacy_gpu_vm.h"
#include "rocjitsu/kmd/linux/linux_kfd.h"
#include "rocjitsu/kmd/linux/sysfs.h"
#include "rocjitsu/vm/amdgpu/cu/instruction_compute_unit_view.h"
#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/interrupt_sink.h"
#include "rocjitsu/vm/amdgpu/pm4/pm4.h"
#include "rocjitsu/vm/amdgpu/prepared_canonical_writeback.h"
#include "rocjitsu/vm/soc.h"

#include "simdojo/sim/simulation.h"

RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "uapi/linux/kfd_ioctl.h"
RJ_DIAGNOSTIC_POP

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <span>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocjitsu {

class PeerMemoryFabric;
class VirtualMachine;

namespace amdgpu {
class ComputeUnitCore;
class KfdInterruptTestAccess;
class KfdPreparedProviderTestAccess;
class Wavefront;
} // namespace amdgpu

namespace kmd {
struct CwsrWaveState;

namespace detail {

enum class TrapInterruptSite { Unknown, Profiling, QueueException };

enum class TrapInterruptAbi { Unsupported, PreGfx12, Gfx12 };

constexpr TrapInterruptAbi trap_interrupt_abi(rocjitsu::IsaFamily arch) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
  case rocjitsu::IsaFamily::Cdna2:
  case rocjitsu::IsaFamily::Cdna3:
  case rocjitsu::IsaFamily::Cdna4:
  case rocjitsu::IsaFamily::Rdna1:
  case rocjitsu::IsaFamily::Rdna2:
  case rocjitsu::IsaFamily::Rdna3:
  case rocjitsu::IsaFamily::Rdna3_5:
    return TrapInterruptAbi::PreGfx12;
  case rocjitsu::IsaFamily::Rdna4:
  case rocjitsu::IsaFamily::Cdna5:
    return TrapInterruptAbi::Gfx12;
  case rocjitsu::IsaFamily::Rv32i:
  case rocjitsu::IsaFamily::Rv64i:
  case rocjitsu::IsaFamily::Invalid:
    return TrapInterruptAbi::Unsupported;
  }
  return TrapInterruptAbi::Unsupported;
}

constexpr bool uses_pre_gfx12_trap_interrupt_sites(rocjitsu::IsaFamily arch) {
  return trap_interrupt_abi(arch) == TrapInterruptAbi::PreGfx12;
}

constexpr TrapInterruptSite classify_pre_gfx12_trap_interrupt_site(rocjitsu::IsaFamily arch,
                                                                   uint32_t payload_move,
                                                                   uint32_t delay) {
  constexpr uint32_t kSNop0 = 0xBF800000u;
  if (delay != kSNop0) {
    return TrapInterruptSite::Unknown;
  }

  uint32_t profiling_move = 0;
  uint32_t exception_move = 0;
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
  case rocjitsu::IsaFamily::Cdna2:
  case rocjitsu::IsaFamily::Cdna3:
  case rocjitsu::IsaFamily::Cdna4:
    profiling_move = 0xBEFC0073u;
    exception_move = 0xBEFC006Fu;
    break;
  case rocjitsu::IsaFamily::Rdna1:
  case rocjitsu::IsaFamily::Rdna2:
    profiling_move = 0xBEFC0373u;
    exception_move = 0xBEFC036Fu;
    break;
  case rocjitsu::IsaFamily::Rdna3:
  case rocjitsu::IsaFamily::Rdna3_5:
    profiling_move = 0xBEFD0073u;
    exception_move = 0xBEFD006Fu;
    break;
  default:
    return TrapInterruptSite::Unknown;
  }

  if (payload_move == profiling_move) {
    return TrapInterruptSite::Profiling;
  }
  if (payload_move == exception_move) {
    return TrapInterruptSite::QueueException;
  }
  return TrapInterruptSite::Unknown;
}

} // namespace detail
} // namespace kmd
/// @brief 128-bit IPC share handle key, matching the kernel's random handle.
struct IpcHandleKey {
  uint32_t words[4];
  bool operator==(const IpcHandleKey &) const = default;
};

struct IpcHandleKeyHash {
  size_t operator()(const IpcHandleKey &key) const {
    size_t hash_value = std::hash<uint32_t>{}(key.words[0]);
    for (int idx = 1; idx < 4; idx++) {
      hash_value ^= std::hash<uint32_t>{}(key.words[idx]) + 0x9e3779b9 + (hash_value << 6) +
                    (hash_value >> 2);
    }
    return hash_value;
  }
};

/// @brief Exported IPC object stored in the driver's global IPC store.
struct IpcObject {
  uint32_t share_handle[4];
  int backing_fd = -1;
  std::shared_ptr<GemObject> bo_state;
  std::shared_ptr<const KfdProcess::GpuBacking> backing_owner;
  uint64_t allocation_size = 0;
  uint32_t allocation_flags = 0;
  bool has_export_mapping_flags = false;
  uint32_t export_mapping_flags = 0;
  uint32_t source_gpu_id = 0;
  uint32_t source_process_id = 0;
  uint64_t source_alloc_handle = 0;
};

/// Serialize deferred peer writers by canonical backing line across retries.
/// The gate contains no VM or cache callbacks and can outlive its KFD owner
/// while an endpoint request releases its retained reservation.
class PeerCanonicalLineGate final : public std::enable_shared_from_this<PeerCanonicalLineGate> {
public:
  /// @brief Reserve every canonical L2 line touched by a backing byte range.
  /// @details Invalid ranges and lines already reserved return nullopt. The
  /// returned permit releases all reservations on reset or destruction, so
  /// callers retain it through deferred retries. Byte-disjoint spans in one
  /// cache line still conflict.
  [[nodiscard]] std::optional<amdgpu::MemoryIngressPermit>
  try_acquire(uint64_t backing_id, uint64_t offset, size_t size);
  /// @brief Observe whether the byte range touches a currently reserved line.
  /// @details This does not acquire or retain a reservation.
  [[nodiscard]] bool overlaps(uint64_t backing_id, uint64_t offset, size_t size) const;

private:
  using Key = std::pair<uint64_t, uint64_t>;
  void release(std::span<const Key> keys) noexcept;

  mutable std::mutex mutex_;
  std::set<Key> reserved_;
};

/// @brief Simulated kernel-mode driver that routes KFD ioctls to the simulator.
///
/// @details Per-process state (allocations, queues, events, doorbells) is held
/// in KfdProcess instances. The driver maintains a process table and resolves
/// the target process from a process_id parameter — matching the real kernel's
/// kfd_chardev_ioctl which resolves kfd_process from filp->private_data.
///
/// The local-mode virtual interface (open/close/ioctl/mmap/munmap) operates on
/// the process created by open(). The daemon uses the process_id-aware
/// overloads so each client thread identifies itself by connection, not by
/// shared mutable state.
class SimulatedKfd : public LinuxKfd {
  class LocalIngressCache;
  // Borrowed host-command owner; trivial TLS does not retain the library.
  inline static thread_local std::unique_ptr<LocalIngressCache> *scoped_ingress_cache_ = nullptr;
  static LocalIngressCache &thread_ingress_cache();

public:
  /// @brief Bound host-thread ingress caches to the current command.
  /// @details Simulation workers retain their caches outside this scope.
  class ScopedIngressCache {
  public:
    ScopedIngressCache();
    ~ScopedIngressCache();
    ScopedIngressCache(const ScopedIngressCache &) = delete;
    ScopedIngressCache &operator=(const ScopedIngressCache &) = delete;

  private:
    // Allocated only when this command enters the local memory fast path.
    std::unique_ptr<LocalIngressCache> cache_;
    // Borrowed enclosing scope, restored before releasing the current cache.
    std::unique_ptr<LocalIngressCache> *previous_;
  };

  /// Minimum backing descriptor requested when the process limit permits it.
  /// Shared with the interposer so its early table growth covers this range.
  static constexpr int kBackingFdMin = 4096;

  /// @brief Test seam invoked between procfs authorization and pidfd revalidation.
  using DebugIdentityValidationHook = std::function<void()>;

  [[nodiscard]] bool daemon_mode() const { return daemon_mode_; }

  SimulatedKfd(SoC &soc, bool daemon_mode = false,
               DebugIdentityValidationHook debug_identity_validation_hook = {});
  SimulatedKfd(std::vector<SoC *> socs, std::vector<uint32_t> gpu_ids, bool daemon_mode = false,
               DebugIdentityValidationHook debug_identity_validation_hook = {});
  ~SimulatedKfd() override;

  /// @brief Local-mode interface (interposer). Operates on the local process.
  /// @{
  int open() override;
  int close() override;

  /// @brief Add one open reference to the local process without re-opening.
  /// @details Used by the interposer when an existing KFD fd is duplicated
  /// (dup/dup2/dup3/fcntl F_DUPFD). Each live fd holds one reference so the
  /// process is torn down only when the last fd is closed, not the first.
  /// @retval true A reference was added.
  /// @retval false No local process to retain (e.g. it was already torn down, or
  ///         daemon/remote mode); the caller must NOT treat the fd as retained.
  [[nodiscard]] bool retain_local_open() override;

  /// @brief Change the debugger mask once, immediately before event publication.
  /// @details This test seam mutates only state protected by
  /// debug_sessions_mutex_. An arbitrary callback here could re-enter an ioctl
  /// while the compute unit's wave-state lock is held and manufacture a lock
  /// order that production event publication never takes.
  void set_debug_event_claim_mask_for_testing(uint64_t exception_mask);

  /// @brief Remove the debug session at the next event-publication boundary.
  /// @details One-shot test seam for detach racing trap completion after the
  /// event was initially assigned to the debugger.
  void detach_debug_event_claim_for_testing();

  /// @brief Exercise the CWSR-layout publication gate without constructing a wave.
  /// @details Used to drive concurrent unsupported-target checks under TSAN.
  [[nodiscard]] bool debug_stop_publishable_for_testing(uint32_t gpu_id) {
    return debug_stop_publishable(gpu_id);
  }

  /// @brief Override the runtime interrupt consumer for deterministic exception tests.
  void set_interrupt_callback_for_testing(amdgpu::InterruptSubscription::Callback callback) {
    interrupt_override_for_testing_ = amdgpu::InterruptSubscription(std::move(callback));
  }

  /// @brief Exercise queue-wide runtime exception fan-out without executing a trap handler.
  [[nodiscard]] bool signal_runtime_queue_exception_for_testing(uint32_t gpu_id, uint32_t queue_id,
                                                                uint32_t process_id,
                                                                uint64_t exception_mask) {
    return signal_runtime_queue_exception(gpu_id, queue_id, process_id, exception_mask);
  }

  /// @brief Number of per-queue exception publication locks currently in use.
  [[nodiscard]] size_t queue_exception_lock_count_for_testing() {
    std::lock_guard<std::mutex> lock(queue_exception_locks_mutex_);
    return queue_exception_locks_.size();
  }

  /// @brief Pause immediately before or after per-queue lock registry release.
  /// @details The boolean is false before the release and true after it. Tests
  /// install this hook before starting publishers and clear it after joining.
  void set_queue_exception_cleanup_hook_for_testing(std::function<void(bool)> hook) {
    queue_exception_cleanup_hook_for_testing_ = std::move(hook);
  }

  /// @brief Pause after a debugger-notifier write and before its state commit.
  void set_debug_notification_result_hook_for_testing(std::function<void(bool)> hook) {
    std::lock_guard<std::mutex> lock(debug_sessions_mutex_);
    debug_notification_result_hook_for_testing_ = std::move(hook);
  }

  /// @brief Run immediately before the bounded notification writer is created.
  void set_debug_notification_write_hook_for_testing(std::function<void()> hook) {
    std::lock_guard<std::mutex> lock(debug_sessions_mutex_);
    debug_notification_write_hook_for_testing_ = std::move(hook);
  }

  /// @brief Make clone3 fail with @p error so tests exercise the legacy clone fallback.
  void set_debug_notification_clone3_error_for_testing(std::optional<int> error) {
    std::lock_guard<std::mutex> lock(debug_sessions_mutex_);
    debug_notification_clone3_error_for_testing_ = error;
  }

  /// @brief Make legacy clone with CLONE_PIDFD fail so tests use no-pidfd fallback.
  void set_debug_notification_clone_pidfd_error_for_testing(std::optional<int> error) {
    std::lock_guard<std::mutex> lock(debug_sessions_mutex_);
    debug_notification_clone_pidfd_error_for_testing_ = error;
  }

  /// @brief Force timed-out writers through the asynchronous reap path in tests.
  void set_debug_notification_deferred_reap_for_testing(bool defer) {
    std::lock_guard<std::mutex> lock(debug_sessions_mutex_);
    debug_notification_deferred_reap_for_testing_ = defer;
  }

  /// @brief Pause GET_QUEUE_WAVE_STATE after its ownership snapshot, before materialization.
  void set_queue_wave_state_hook_for_testing(std::function<void()> hook) {
    queue_wave_state_hook_for_testing_ = std::move(hook);
  }

  /// @brief Run once at the start of the next debugger stop publication.
  /// @details Invoked unlocked on the publishing thread, before the stop takes
  /// the target's cwsr_publication_mutex_.
  void set_debug_stop_publication_hook_for_testing(std::function<void()> hook) {
    std::lock_guard<std::mutex> lock(cwsr_publication_hooks_mutex_);
    debug_stop_publication_hook_for_testing_ = std::move(hook);
  }

  /// @brief Run on SUSPEND_QUEUES, GET_QUEUE_WAVE_STATE and detach just before
  /// they take a process's cwsr_publication_mutex_.
  /// @details Invoked on the ioctl thread with queue_context_mutex_ held. Tests
  /// install it before starting those requests and clear it after joining them.
  void set_cwsr_publication_wait_hook_for_testing(std::function<void()> hook) {
    std::lock_guard<std::mutex> lock(cwsr_publication_hooks_mutex_);
    cwsr_publication_wait_hook_for_testing_ = std::move(hook);
  }

  /// @brief Pause after ROCr decides queue-exception delivery and before ownership resolves.
  void set_runtime_exception_result_hook_for_testing(std::function<void(bool)> hook) {
    runtime_exception_result_hook_for_testing_ = std::move(hook);
  }

  void set_process_passthrough_for_testing(uint32_t process_id, bool passthrough);

  /// @brief Inject an errno for debugger-notifier duplication.
  void set_debug_notifier_dup_error_for_testing(std::optional<int> error) {
    std::lock_guard<std::mutex> lock(debug_sessions_mutex_);
    debug_notifier_dup_error_for_testing_ = error;
  }

  /// @brief Replace a local session's notifier and generation without an ioctl boundary.
  /// @details Models a new debugger session while an old notification commit is paused;
  /// normal self-debug ioctls are serialized by KfdProcess::op_mutex_.
  int replace_debug_session_for_testing(pid_t target_pid, int dbg_fd, uint64_t exception_mask);

  /// @brief Publish a queue debug event without constructing a wave stop.
  /// @details This narrow seam exercises notifier transaction races and retained
  /// event re-notification through the same production helper.
  bool notify_debug_event_for_testing(uint32_t queue_id, uint64_t exception_mask,
                                      bool retain_on_rejection,
                                      bool reserve_runtime_on_rejection = false) {
    auto proc = find_process(local_process_id_);
    return proc && notify_debug_event(proc, queue_id, exception_mask, retain_on_rejection,
                                      reserve_runtime_on_rejection);
  }

  /// @brief Publish a process/device debug event without a runtime transition.
  /// @details This narrow seam exercises retained process-event notification
  /// and subscription races through the production retry helper.
  void raise_process_debug_event_for_testing(pid_t target_pid, uint64_t exception_mask) {
    raise_debug_event(target_pid, 0, exception_mask, /*invoke_result_hook=*/true);
  }

  /// @brief Wait until every VM fault queued before the call has been routed.
  /// @details Only waits. Delivery stays with the device-fault worker, a detach
  /// or a stop publication, so a lost wakeup surfaces as a timeout here instead
  /// of being hidden by a delivery on the caller's thread.
  /// @returns False if @p timeout expired first.
  bool wait_for_device_faults_delivered_for_testing(std::chrono::milliseconds timeout);
  /// @brief Run @p hook once inside the next device-fault delivery, after it
  /// has taken the queued faults and before it routes any of them.
  /// @details Runs on the delivering thread under the delivery lock, with no
  /// other driver lock held.
  void set_device_fault_delivery_hook_for_testing(std::function<void()> hook);
  /// @brief Make the session reaper treat @p target_pid's debugger as exited.
  /// @details One-shot. The reaper then releases the session exactly as it
  /// does for a debugger process that died.
  void expire_debugger_for_testing(pid_t target_pid);
  /// @brief Sessions the reaper has released for an exited debugger, counted
  /// once their release and device-fault drain have finished.
  uint64_t debugger_sessions_reaped_for_testing() const {
    return debugger_sessions_reaped_for_testing_.load(std::memory_order_acquire);
  }

  /// @brief Release the local process's parked event waiters so a blocking
  /// WAIT_EVENTS returns and drops its driver snapshot before teardown.
  /// @details Fires EventState::begin_wait_cancel() on the local process: waiters
  /// return a benign KFD_IOC_WAIT_RESULT_TIMEOUT and drop the driver snapshot that
  /// would otherwise keep the object alive. Mutates no process, event, or
  /// signal-page state — close() performs the destructive teardown. Idempotent.
  void begin_local_shutdown() override;

  int ioctl(unsigned long request, void *arg) override;
  void *mmap(void *addr, size_t length, int prot, int flags, off_t offset) override;
  int munmap(void *addr, size_t length) override;

  /// @brief Look up KFD mmap backing using the local process.
  [[nodiscard]] int get_mmap_backing(off_t offset) const;
  /// @}

  /// @brief Daemon-mode process lifecycle. Thread-safe for concurrent clients.
  /// @{

  /// @brief Atomically create a new process and return its ID.
  /// @details Unlike open(), which sets local_process_id_ (not thread-safe for
  /// concurrent daemon clients), this method returns the ID directly so the
  /// caller can associate it with a specific client connection.
  uint32_t open_process(pid_t client_pid = 0);
  void set_process_client_pid(uint32_t process_id, pid_t client_pid);

  /// @brief Binds one GPU's memory to this driver for fault reporting.
  /// @details Every GPU has its own GpuMemory, and the report has to name the
  /// device that faulted: the runtime maps gpu_id to a node and surfaces it, so
  /// a shared reporter that guessed would misattribute a fault from any device
  /// but the first.
  class GpuFaultReporter : public amdgpu::MemoryFaultReporter {
  public:
    GpuFaultReporter(SimulatedKfd *driver, uint32_t gpu_id, std::shared_ptr<KfdProcess> process)
        : driver_(driver), gpu_id_(gpu_id), process_(std::move(process)) {}

    void report_memory_fault(uint32_t vmid, uint64_t addr,
                             amdgpu::MemoryFaultCause cause) override {
      if (process_ != nullptr && process_->process_id() == vmid) {
        driver_->report_memory_fault(process_, addr, gpu_id_, cause);
      }
    }

  private:
    SimulatedKfd *driver_ = nullptr;
    uint32_t gpu_id_ = 0;
    std::shared_ptr<KfdProcess> process_;
  };

  /// @brief Deliver a GPU memory violation to the faulting process.
  /// @details Hardware raises a VM fault and KFD reports it as an event of type
  /// KFD_IOC_EVENT_MEMORY; the runtime parks a handler thread on that event and
  /// decides whether to abort. Emulating the report rather than choosing a
  /// policy here is what makes an invalid GPU access behave as it would on
  /// silicon. A process that registered no such event gets a warning instead,
  /// because the violation would otherwise vanish silently.
  void report_memory_fault(const std::shared_ptr<KfdProcess> &process, uint64_t addr,
                           uint32_t gpu_id, amdgpu::MemoryFaultCause cause);

  int ioctl(uint32_t process_id, unsigned long request, void *arg, int *target_mem_fd = nullptr,
            int target_proc_fd = -1);
  void *mmap(uint32_t process_id, void *addr, size_t length, int prot, int flags, off_t offset,
             const std::function<void()> &on_host_vma_change = {});
  int munmap(uint32_t process_id, void *addr, size_t length,
             const std::function<void()> &on_host_vma_change = {});
  /// @brief Serialize a libc host VMA change with local SVM policy updates.
  /// @details The callback holds host_mapping_lock only for the bare syscall.
  /// The grant publication runs after that lock is released.
  void run_host_vma_replacement(std::span<const std::pair<uint64_t, uint64_t>> ranges,
                                const std::function<bool()> &bare_mapping_change) override;
  void *mmap_observing_host_vma_change(void *addr, size_t length, int prot, int flags, off_t offset,
                                       const std::function<void()> &on_change) override;
  int munmap_observing_host_vma_change(void *addr, size_t length,
                                       const std::function<void()> &on_change) override;
  /// @brief Forget client VMA policy reported after a daemon-mode host change.
  int clear_host_svm_policy(uint32_t process_id, uint64_t address, uint64_t length,
                            uint64_t preserve_userptr_handle = 0);
  int close(uint32_t process_id);

  /// @brief Close every registered process, waking any parked event waiters.
  /// @details Daemon-teardown helper: iterates all live processes and closes each,
  /// including failed pending closes. Returns the first failed close while
  /// continuing other processes.
  int close_all_processes();

  /// @brief Look up backing for a process's KFD mmap offset.
  /// @details Returns a borrowed BO, doorbell, or event-page descriptor (memfd or socket token),
  /// or -1 when no backing is available.
  [[nodiscard]] int get_mmap_backing(uint32_t process_id, off_t offset) const;
  [[nodiscard]] int get_mmap_memfd(uint32_t process_id, off_t offset) const;
  [[nodiscard]] int get_mmap_memfd(off_t offset) const {
    return get_mmap_memfd(local_process_id_, offset);
  }
  /// @brief Duplicate a process backing descriptor while its KFD owner is locked.
  /// @details A disengaged result means no live backing. A contained -1 means
  /// duplication failed; the caller owns any nonnegative descriptor.
  [[nodiscard]] std::optional<int> dup_mmap_memfd(uint32_t process_id, off_t offset) const;
  /// @}

  bool setup_topology(const Sysfs::GpuInfo &gpu);
  bool setup_topology(const config::KfdDeviceConfig &dev, uint32_t num_xcc,
                      const config::PciDeviceConfig &pci = {});
  bool setup_topology(const std::vector<config::KfdDeviceConfig> &devs, uint32_t num_xcc,
                      Sysfs::PeerLinks peers = Sysfs::PeerLinks::LegacyXgmi,
                      bool strict_render_minor = false, const config::PciDeviceConfig &pci = {});
  /// @brief Whether render-node opens must match a configured minor exactly.
  /// @details False preserves the legacy single-GPU fallback that claims other
  /// render minors; manifests and multi-GPU sessions use exact matching.
  [[nodiscard]] bool strict_render_minor() const { return strict_render_minor_; }
  bool is_doorbell_range(const void *addr, size_t length) const override;

  /// @brief Perform an ordinary MAP_FIXED mmap while retiring replaced client doorbell views.
  /// @details The interposer routes non-KFD fixed mappings here so a successful replacement no
  /// longer remains protected or teardown-owned as a doorbell. The canonical backing and private
  /// command-processor alias are retained. A failed mmap restores the retired GPU mappings/views.
  void *replace_client_views(void *addr, const FixedMappingExtent &extent,
                             const std::function<void *()> &map) override;

  uint32_t gpu_id() const { return gpus_.empty() ? 0 : gpus_[0].gpu_id; }
  uint32_t num_gpus() const { return static_cast<uint32_t>(gpus_.size()); }
  const Sysfs::GpuInfo *gpu_info_at(uint32_t ordinal) const {
    return ordinal < gpu_infos_.size() ? &gpu_infos_[ordinal] : nullptr;
  }
  /// @brief KFD gpu_id of the device at @p index, for callers that must name one.
  uint32_t gpu_id_at(uint32_t index) const {
    return index < gpus_.size() ? gpus_[index].gpu_id : 0;
  }
  const Sysfs &topology() const { return topology_; }
  std::string topology_path() const override { return topology_.path(); }
  std::string drm_path() const override { return topology_.drm_path(); }
  [[nodiscard]] int fd() const override { return fd_.load(std::memory_order_acquire); }
  [[nodiscard]] uint32_t local_process_id() const { return local_process_id_; }

  /// @brief Forget the primary KFD fd number without touching the process.
  /// @details Used by the interposer when dup2/dup3 atomically overwrites the
  /// primary KFD fd number: the number no longer refers to this driver, so stop
  /// classifying it as the local primary (fd() must no longer match it). Only
  /// clears if @p fd matches the current primary, so a stale call is a no-op.
  /// @returns kClearedDropRef if @p fd matched and was cleared (the local primary
  ///          holds one counted open reference, so the caller drops it via
  ///          close()); kNotPrimary if it did not match (a concurrent overwrite
  ///          won the race), so the caller must not release a reference.
  /// @details Runs under process_mutex_ so the CAS on fd_ is serialized with
  /// open()'s fd creation/selection/return: a racing dup2 can no longer clear
  /// fd_ in the window between open() publishing it and open() returning it, so
  /// open() never hands back -1 or an already-overwritten descriptor. Lock-free
  /// readers (driver_fd()/kfd_backend_of()/is_kfd_primary()) still observe fd_
  /// atomically.
  [[nodiscard]] PrimaryInvalidation invalidate_primary_fd(int fd) override;

  /// @brief Open-reference count of the local process, or 0 if none is alive.
  /// @details Each live KFD fd (the primary plus every dup) holds one reference;
  /// the process is destroyed at zero. In the interposer's local VM this includes
  /// the VM's own bootstrap open (rj_vm_create), which is why teardown compares
  /// against a captured baseline rather than against zero.
  [[nodiscard]] uint32_t local_open_ref_count() const override;

  /// @brief Make the next private doorbell-monitor mmap fail with ENOMEM.
  /// @details One-shot test seam for verifying failure atomicity before a
  /// destructive client MAP_FIXED mapping.
  void fail_next_doorbell_monitor_mmap_for_testing() {
    fail_next_doorbell_monitor_mmap_.store(true, std::memory_order_release);
  }

  /// @brief Make the next owned mmap backing duplication fail with EMFILE.
  void fail_next_mmap_memfd_dup_for_testing() {
    fail_next_mmap_memfd_dup_.store(true, std::memory_order_release);
  }

  /// @brief Place the next private doorbell-monitor mmap at @p addr.
  /// @details Uses MAP_FIXED_NOREPLACE so this test seam never destroys an
  /// unexpected mapping while deterministically exercising alias relocation.
  void force_next_doorbell_monitor_mmap_at_for_testing(void *addr) {
    next_doorbell_monitor_mmap_addr_.store(addr, std::memory_order_release);
  }

  [[nodiscard]] bool owns_fd(int fd) const override;
  std::string redirect_sysfs_path(const char *path) const override;
  [[nodiscard]] bool handles_drm_render_minor(uint32_t minor) const override;
  [[nodiscard]] const Sysfs::GpuInfo *gpu_info_for_render_minor(uint32_t minor) const override;
  [[nodiscard]] int claim_fd(int real_fd);
  [[nodiscard]] bool owns_reserved_fd(int fd) const;

  /// @brief Derive PTE MTYPE from KFD allocation flags and simulator sharing policy.
  /// @details @p shared retains coherence across remapping without modifying the
  /// requested allocation flags. mapping_flags_for_handle encodes that policy as
  /// COHERENT for the interposer's GEM_VA path.
  static amdgpu::Mtype pte_mtype_for_flags(uint32_t alloc_flags, bool shared = false);
  /// Whether the selected render node executes the GFX10 ordered-append reset ABI.
  [[nodiscard]] bool supports_pm4_gds_wave_id_reset(uint32_t render_minor) const;
  /// @brief Submit compute IBs to the CP assigned to a DRM file/context/ring key.
  int submit_pm4(uint32_t render_minor, uint64_t queue_key, amdgpu::Pm4Submission submission);
  /// Cancel accepted work and release the queue owned by one DRM context/ring.
  void retire_pm4_queue(uint64_t queue_key);

  /// Publish the explicitly nonresident DRM reservations to texture fetches.
  void publish_prt_ranges(amdgpu::PrtRanges ranges);

  /// @brief Pin one local process VA writer across GEM preflight and mutation.
  /// @details The interposer holds this while it evicts old GEM ranges, installs
  /// their replacement, and commits its own range records. No alias permit may
  /// be waited for while this transaction or the interposer fd lock is held.
  class GemVaTransaction {
  public:
    explicit GemVaTransaction(std::shared_ptr<KfdProcess> process);
    GemVaTransaction(const GemVaTransaction &) = delete;
    GemVaTransaction &operator=(const GemVaTransaction &) = delete;

    [[nodiscard]] int preflight_map(uint64_t gpu_va, size_t size, uint64_t drm_file_id);
    [[nodiscard]] int map(uint64_t gpu_va, void *host_ptr, size_t size, uint32_t alloc_flags,
                          bool sealed_ram, uint64_t drm_file_id);
    [[nodiscard]] int map_backing(uint64_t gpu_va, std::shared_ptr<void> backing, size_t size,
                                  uint32_t alloc_flags, uint64_t drm_file_id);
    [[nodiscard]] bool unmap(uint64_t gpu_va, size_t size, uint64_t drm_file_id);
    void release_backing(void *host_ptr);

  private:
    std::shared_ptr<KfdProcess> process_;
    // Match the lock order of KFD allocation and grant updates.
    std::unique_lock<std::mutex> alloc_lock_;
    KfdProcess::PageTableTransaction transaction_;
  };

  [[nodiscard]] std::unique_ptr<GemVaTransaction> begin_gem_va_transaction();
  [[nodiscard]] std::unique_ptr<GemVaTransaction> begin_gem_va_transaction(uint32_t process_id);

  /// @brief Keep DRM BO state with the local allocations backed by the file @p st describes.
  /// @details A KFD allocation's BO, with its UMD metadata, outlives every GEM handle
  /// and dmabuf fd to it. The first state offered is shared by every allocation of
  /// that file and freed with the last of them.
  /// @returns The state those allocations keep, or @p state when no allocation uses the file.
  /// @note Called by the interposer's prime_import with its fd_mutex_ held. This takes
  /// process_mutex_ (find_process, released at once), then alloc_mutex_; the two are
  /// never nested. fd_mutex_ < process_mutex_ and fd_mutex_ < alloc_mutex_ are
  /// recorded here, not in the global ordering below. Retaining IPC state also
  /// follows alloc_mutex_ < ipc_mutex_, as allocation teardown does.
  [[nodiscard]] std::shared_ptr<GemObject> retain_bo_state(const struct stat &st,
                                                           std::shared_ptr<GemObject> state);

  /// @brief Look up a KfdProcess by ID. Returns nullptr if not found.
  std::shared_ptr<KfdProcess> find_process(uint32_t process_id) const;

  /// @brief Effective mapping flags for a local-process allocation @p handle, or 0.
  /// @brief Enable a real cacheable PTE and grant for one private peer fixture.
  /// @details Only a full, driver-owned VRAM allocation before its first MAP
  /// or export is eligible. The allocation's owner and requester share one
  /// process page table; the policy therefore applies to both GPUs. This is a
  /// read-only GPU fixture: owner-local GPU writes fault, and the caller must
  /// finish direct CPU or VM writes before the first peer cache fill. Imported
  /// uncached writes remain covered by fabric alias maintenance.
  [[nodiscard]] bool enable_cacheable_peer_allocation_for_testing(uint32_t process_id,
                                                                  uint64_t handle);

  /// @brief One retained local or canonical alias joined to its per-GPU VM identity.
  /// @details The record is observational. Effects still require a permit and
  /// a fresh raw-grant and VM recheck after the permit is acquired.
  class GpuAliasBinding {
  public:
    KfdProcess::GpuAliasRecord alias;
    amdgpu::VmCacheNamespace cache_namespace;
    uint64_t cache_identity = 0;
    uint32_t vmid = 0;
    amdgpu::MemoryIngressSpan span;
  };
  class GpuAliasJoin {
  public:
    amdgpu::VmAccessOutcome outcome = amdgpu::VmAccessOutcome::Complete;
    std::vector<GpuAliasBinding> aliases;
    std::shared_ptr<KfdProcess> process;
    std::shared_ptr<const KfdProcess::GpuAliasSnapshot> publication;
    std::shared_ptr<const KfdProcess::GpuAliasSnapshot> local_publication;
    amdgpu::AddressSpaceHandle address_space;
  };

  [[nodiscard]] GpuAliasJoin
  join_gpu_aliases(uint32_t process_id, uint32_t gpu_id, const amdgpu::GpuVmAccess &expected,
                   std::span<const amdgpu::MemoryIngressSpan> spans) const;
  [[nodiscard]] GpuAliasJoin
  join_gpu_aliases_for_peer_read(uint32_t process_id, uint32_t gpu_id,
                                 const amdgpu::GpuVmAccess &expected,
                                 std::span<const amdgpu::MemoryIngressSpan> spans) const;
  /// @brief Acquire all touched alias generations before CU or SDMA cache access.
  [[nodiscard]] amdgpu::MemoryIngressAdmission
  admit_gpu_alias_ingress(uint32_t process_id, uint32_t gpu_id, const amdgpu::GpuVmAccess &expected,
                          std::span<const amdgpu::MemoryIngressSpan> spans,
                          bool peer_cache_read = false);
  /// @brief Bypass broad COPY source maintenance for one exact private UC GTT view.
  [[nodiscard]] amdgpu::VmPrivateUcGttCopySourceAdmission
  admit_private_uc_gtt_copy_source(uint32_t process_id, uint32_t gpu_id,
                                   const amdgpu::GpuVmAccess &expected, uint64_t address,
                                   size_t size);
  /// @brief Probe or optionally fill one cacheable peer read under KFD authority.
  /// @details A null fill probes resident bytes. Installation requires current
  /// ingress, PTE, route, namespace and a live fill in the requester cache domain.
  [[nodiscard]] bool try_gpu_peer_cache_read(uint32_t process_id, uint32_t gpu_id,
                                             const amdgpu::GpuVmAccess &expected, uint64_t address,
                                             std::span<std::byte> bytes,
                                             const amdgpu::PendingCacheFill *pending_fill,
                                             amdgpu::ComputeUnitCore &cu, SoC &soc, bool scalar);
  /// @brief Prepare retained local or canonical dirty writeback before cache locks.
  /// @details The requested range is expanded to 128-byte cache lines. Every
  /// retained alias intersects that envelope and holds one shared counted
  /// ingress permit. Individual writes still require full entry coverage and
  /// matching resident tag identity before entering the exact VM effect gate.
  [[nodiscard]] amdgpu::PreparedCanonicalWriteback
  prepare_gpu_alias_writeback(uint32_t process_id, uint32_t gpu_id,
                              const amdgpu::GpuVmAccess &expected, uint64_t address, size_t size,
                              const GpuAliasIngressGate::DrainAuthority *authority = nullptr,
                              const GpuAliasIngressGate::EffectWindow *effect_window = nullptr);
  /// @brief Close and drain without running maintenance on the releasing thread.
  [[nodiscard]] bool close_gpu_alias_ingress(const KfdProcess::GpuAliasRecord &alias,
                                             GpuAliasIngressGate::OwnerPost owner_post,
                                             std::function<int()> drained) {
    return alias_ingress_gate_->close(GpuAliasIngressGate::key(alias), std::move(owner_post),
                                      std::move(drained));
  }
  [[nodiscard]] bool reopen_gpu_alias_ingress(const KfdProcess::GpuAliasRecord &alias) {
    return alias_ingress_gate_->reopen(GpuAliasIngressGate::key(alias));
  }
  /// @brief Fail the next canonical UNMAP grant publication after its PTE step.
  /// @details Exercises recovery of a closed generation without admitting new
  /// CU or SDMA work between failed and retried ioctls.
  void fail_next_alias_unmap_publish_for_testing() {
    fail_next_alias_unmap_publish_.store(true, std::memory_order_release);
  }
  /// @brief Fail one private GTT MAP before its grant-index publication.
  void fail_next_private_gtt_map_publish_for_testing() {
    fail_next_private_gtt_map_publish_.store(true, std::memory_order_release);
  }
  /// @brief Refuse one local UNMAP before prepared cache maintenance begins.
  void fail_next_local_unmap_writeback_for_testing() {
    fail_next_local_unmap_writeback_.store(true, std::memory_order_release);
  }
  /// @brief Refuse one local UNMAP after durable writeback, before retirement.
  void fail_next_local_unmap_retire_for_testing() {
    fail_next_local_unmap_retire_.store(true, std::memory_order_release);
  }
  /// @brief Refuse one active local-to-IPC promotion before cache maintenance.
  void fail_next_alias_export_writeback_for_testing() {
    fail_next_alias_export_writeback_.store(true, std::memory_order_release);
  }
  /// @brief Refuse one promotion after writeback and the PTE update, before grant publication.
  void fail_next_alias_export_publish_for_testing() {
    fail_next_alias_export_publish_.store(true, std::memory_order_release);
  }
  void fail_next_alias_close_writeback_for_testing() {
    fail_next_alias_close_writeback_.store(true, std::memory_order_release);
  }
  void fail_next_alias_close_prepare_for_testing() {
    fail_next_alias_close_prepare_.store(true, std::memory_order_release);
  }
  void fail_next_alias_close_retire_for_testing() {
    fail_next_alias_close_retire_.store(true, std::memory_order_release);
  }
  void fail_next_alias_mapping_writeback_for_testing() {
    fail_next_alias_mapping_writeback_.store(true, std::memory_order_release);
  }
  void fail_next_alias_mapping_retire_for_testing() {
    fail_next_alias_mapping_retire_.store(true, std::memory_order_release);
  }
  /// @brief Fail after publishing the CPU mmap, before replacing its GPU PTE.
  void fail_next_alias_mapping_after_host_map_for_testing() {
    fail_next_alias_mapping_after_host_map_.store(true, std::memory_order_release);
  }
  /// @brief Fail after removing the GPU PTE, before releasing its CPU mmap.
  void fail_next_alias_mapping_after_pte_unmap_for_testing() {
    fail_next_alias_mapping_after_pte_unmap_.store(true, std::memory_order_release);
  }
  void fail_next_alias_free_publish_for_testing() {
    fail_next_alias_free_publish_.store(true, std::memory_order_release);
  }
  void fail_next_alias_free_final_publish_for_testing() {
    fail_next_alias_free_final_publish_.store(true, std::memory_order_release);
  }
  [[nodiscard]] size_t tracked_alias_ingress_generations_for_testing() const {
    return alias_ingress_gate_->tracked_generation_count();
  }
  [[nodiscard]] std::optional<amdgpu::MemoryIngressPermit>
  hold_alias_ingress_for_testing(const KfdProcess::GpuAliasRecord &alias) {
    const std::array keys{GpuAliasIngressGate::key(alias)};
    return alias_ingress_gate_->try_acquire(keys);
  }
  [[nodiscard]] bool
  alias_ingress_closed_for_testing(const KfdProcess::GpuAliasRecord &alias) const {
    return alias_ingress_gate_->closed(GpuAliasIngressGate::key(alias));
  }
  [[nodiscard]] std::shared_lock<std::shared_mutex> hold_alias_publication_for_testing() const {
    return std::shared_lock(alias_publication_mutex_);
  }

  /// @brief KFD allocation flags for a local-process allocation @p handle, or 0.
  /// @details Locks the process alloc mutex internally, keeping lock discipline for
  /// per-process allocation state inside the driver. Used by the interposer to
  /// capture the GPU PTE MTYPE flags at EXPORT_DMABUF time (before the allocation
  /// may be freed). Includes sharing policy without changing the requested flags
  /// returned by the KFD ABI.
  uint32_t mapping_flags_for_handle(uint64_t handle) const;
  uint32_t mapping_flags_for_handle(uint32_t process_id, uint64_t handle) const;

  /// @brief Per-GPU device state (mirrors kfd_dev in the kernel).
  struct GpuDevice {
    bool supports_debugging() const;
    SoC *soc = nullptr;
    uint32_t gpu_id = 0;
    /// Legacy KFD binding factory layered over the frontend-neutral VM service.
    std::unique_ptr<amdgpu::LegacyGpuVmAdapter> legacy_vm;
    /// Reused across processes. The factory binds memory services to each queue's identity.
    std::shared_ptr<amdgpu::QueueBindingFactory> default_sdma_factory;
    /// SDMA and SQ interrupts require a marked event mailbox on every GPU.
    amdgpu::InterruptSubscription interrupt_subscription;
    /// CP completions follow the GC version's named-event mailbox rule.
    amdgpu::InterruptSubscription cp_interrupt_subscription;
    /// Software queue exceptions signal runtime events without GPU mailboxes.
    amdgpu::InterruptSubscription exception_event_subscription;
    bool cps_initialized = false;
    /// Whether the "no CWSR layout for this architecture" warning has been
    /// logged for this GPU. The check now runs per faulting access rather than
    /// once per stop, so the diagnostic is latched here -- per device, not per
    /// ordinal, because gpu_ordinal() reports 0 for an unknown id and would
    /// silence the real ordinal 0.
    bool cwsr_layout_warned = false;
    kfd_process_device_apertures apertures{};
  };

private:
  /// Close one allocation's COPY source gate before any grant, host-view, or
  /// export mutation, then wait without allocation or VM locks. The destructor
  /// publishes the current generations after the mutator has released its locks.
  class ScopedPrivateGttCopySourceMutation {
  public:
    ScopedPrivateGttCopySourceMutation(SimulatedKfd &driver, KfdProcess &process, uint64_t handle);
    ~ScopedPrivateGttCopySourceMutation();
    ScopedPrivateGttCopySourceMutation(const ScopedPrivateGttCopySourceMutation &) = delete;
    ScopedPrivateGttCopySourceMutation &
    operator=(const ScopedPrivateGttCopySourceMutation &) = delete;

  private:
    SimulatedKfd &driver_;
    KfdProcess &process_;
    uint64_t handle_;
    std::shared_ptr<PrivateGttCopySourceGate> gate_;
  };

  [[nodiscard]] std::shared_ptr<PrivateGttCopySourceGate>
  begin_private_gtt_copy_source_mutation(KfdProcess &process, uint64_t handle);
  void finish_private_gtt_copy_source_mutation(
      KfdProcess &process, uint64_t handle,
      const std::shared_ptr<PrivateGttCopySourceGate> &gate) noexcept;

  friend class VirtualMachine;
  friend class amdgpu::KfdInterruptTestAccess;
  friend class amdgpu::KfdPreparedProviderTestAccess;

  using CacheWritebackResolver =
      std::function<amdgpu::PreparedCanonicalWriteback(uint32_t, uint32_t, uint64_t, size_t)>;
  /// Resolve a dirty cache tag by its own process VMID and domain GPU.
  /// The weak callback drains before KFD teardown and retains no driver lock
  /// after returning the prepared grant and VM gate.
  [[nodiscard]] CacheWritebackResolver cache_writeback_resolver();
  [[nodiscard]] amdgpu::PreparedCanonicalWriteback prepare_gpu_alias_writeback_for_vmid(
      uint32_t gpu_id, uint32_t vmid, uint64_t address, size_t size,
      const GpuAliasIngressGate::DrainAuthority *authority = nullptr,
      const GpuAliasIngressGate::EffectWindow *effect_window = nullptr);
  [[nodiscard]] std::optional<amdgpu::CanonicalLineWitness>
  witness_gpu_alias_line_for_vmid(uint32_t gpu_id, uint32_t vmid, uint64_t line_address,
                                  size_t line_size, uint64_t cache_identity,
                                  uint64_t admission_generation,
                                  const GpuAliasIngressGate::EffectWindow *effect_window = nullptr);

  /// @brief Join aliases for cache writeback without local-only VM admission.
  /// @details Canonical peer routes are deferred by the legacy translator;
  /// preparation checks their full writable PTE span before retaining backing.
  [[nodiscard]] GpuAliasJoin join_gpu_aliases_for_writeback(
      uint32_t process_id, uint32_t gpu_id, const amdgpu::GpuVmAccess &expected,
      std::span<const amdgpu::MemoryIngressSpan> spans,
      const GpuAliasIngressGate::DrainAuthority *authority = nullptr) const;
  [[nodiscard]] GpuAliasJoin
  join_gpu_aliases_impl(uint32_t process_id, uint32_t gpu_id, const amdgpu::GpuVmAccess &expected,
                        std::span<const amdgpu::MemoryIngressSpan> spans, bool prepared_writeback,
                        bool peer_cache_read,
                        const GpuAliasIngressGate::DrainAuthority *authority = nullptr) const;

  [[nodiscard]] std::optional<amdgpu::MemoryIngressAdmission>
  try_local_gpu_alias_ingress(uint32_t process_id, uint32_t gpu_id,
                              const amdgpu::GpuVmAccess &expected,
                              std::span<const amdgpu::MemoryIngressSpan> spans);

  /// The VM owns this endpoint child and destroys KFD before its children.
  /// A binding snapshot may outlive KFD, so callbacks only lock this weak
  /// handle. Destruction clears the pointer under the same lock before the
  /// endpoint child can be destroyed.
  struct PeerEndpointAccess {
    std::mutex mutex;
    PeerMemoryFabric *endpoint = nullptr;
  };
  void attach_peer_memory_fabric(PeerMemoryFabric *endpoint) {
    std::lock_guard lock(peer_endpoint_access_->mutex);
    peer_endpoint_access_->endpoint = endpoint;
  }
  std::shared_ptr<PeerEndpointAccess> peer_endpoint_access_ =
      std::make_shared<PeerEndpointAccess>();

  struct CuIngressAccess {
    std::mutex mutex;
    std::condition_variable effects_drained;
    util::DistributedSharedMutex admission_mutex;
    SimulatedKfd *driver = nullptr;
    size_t active_effect_callbacks = 0;
    bool standalone_after_shutdown = false;
  };

  /// @brief A live effect's driver pin, alias publication lock, and ingress freeze.
  /// @details Destruction releases the freeze first, the publication lock next,
  /// and finally the driver pin. Cache leases must be released before this owner.
  class LivePeerEffectLease {
  public:
    LivePeerEffectLease(amdgpu::MemoryIngressPermit driver_pin,
                        std::unique_lock<std::shared_mutex> publication,
                        GpuAliasIngressGate::EffectWindow window)
        : driver_pin_(std::move(driver_pin)), publication_(std::move(publication)),
          window_(std::move(window)) {}

    [[nodiscard]] const GpuAliasIngressGate::EffectWindow &window() const { return window_; }

  private:
    amdgpu::MemoryIngressPermit driver_pin_;
    std::unique_lock<std::shared_mutex> publication_;
    GpuAliasIngressGate::EffectWindow window_;
  };

  class LivePeerAliasSelection {
  public:
    std::vector<amdgpu::DeviceCacheAliasScope> scopes;
    amdgpu::VmCacheNamespace requester_cache_namespace;
    std::shared_ptr<LivePeerEffectLease> lease;
  };

  [[nodiscard]] std::optional<LivePeerAliasSelection> try_select_live_peer_aliases(
      const KfdProcess::GpuAliasRecord &requester, const simdojo::RetainedMemoryRange &backing,
      amdgpu::MemoryIngressPermit driver_pin, bool allow_cacheable_aliases, bool &busy);

  std::shared_ptr<CuIngressAccess> cu_ingress_access_ = std::make_shared<CuIngressAccess>();
  std::shared_ptr<GpuAliasIngressGate> alias_ingress_gate_ =
      std::make_shared<GpuAliasIngressGate>();
  std::shared_ptr<PeerCanonicalLineGate> peer_line_gate_ =
      std::make_shared<PeerCanonicalLineGate>();
  std::atomic<bool> fail_next_alias_unmap_publish_{false};
  std::atomic<bool> fail_next_private_gtt_map_publish_{false};
  std::atomic<bool> fail_next_local_unmap_writeback_{false};
  std::atomic<bool> fail_next_local_unmap_retire_{false};
  std::atomic<bool> fail_next_alias_export_writeback_{false};
  std::atomic<bool> fail_next_alias_export_publish_{false};
  std::atomic<bool> fail_next_alias_free_publish_{false};
  std::atomic<bool> fail_next_alias_free_final_publish_{false};
  std::atomic<bool> fail_next_alias_close_prepare_{false};
  std::atomic<bool> fail_next_alias_close_writeback_{false};
  std::atomic<bool> fail_next_alias_close_retire_{false};
  std::atomic<bool> fail_next_alias_mapping_writeback_{false};
  std::atomic<bool> fail_next_alias_mapping_retire_{false};
  std::atomic<bool> fail_next_alias_mapping_after_host_map_{false};
  std::atomic<bool> fail_next_alias_mapping_after_pte_unmap_{false};

  struct PendingOrdinaryMapping {
    enum class Kind { Mmap, Munmap } kind;
    void *addr = nullptr;
    size_t length = 0;
    int prot = 0;
    int flags = 0;
    std::vector<KfdProcess::GpuAliasRecord> aliases;
    std::vector<GpuAliasIngressGate::Key> keys;
    // A map_pages exception can leave a prefix installed. Retry against the
    // retained CPU mapping instead of creating a second view of the BO.
    bool host_mapping_prepared = false;
    void *prepared_host_ptr = nullptr;
  };
  /// The per-process operation lock protects each value. This mutex only
  /// protects the table, which also lets process close find failed operations.
  std::mutex ordinary_mapping_mutex_;
  std::map<std::pair<uint64_t, uint64_t>, std::shared_ptr<PendingOrdinaryMapping>>
      pending_ordinary_mappings_;

  [[nodiscard]] std::shared_ptr<PendingOrdinaryMapping>
  begin_ordinary_mapping(KfdProcess &proc, uint64_t handle, PendingOrdinaryMapping::Kind kind,
                         void *addr, size_t length, int prot, int flags,
                         std::span<const KfdProcess::GpuAliasRecord> aliases,
                         std::span<const GpuAliasIngressGate::Key> keys, bool &retry);
  void finish_ordinary_mapping(const KfdProcess &proc, uint64_t handle);
  int run_ordinary_mapping_drain(KfdProcess &proc, uint64_t handle,
                                 const PendingOrdinaryMapping &pending, bool retry,
                                 const std::function<int()> &work);

  /// Resolve a multi-GPU DRM render minor through published node metadata.
  /// Before topology setup, retain the legacy ordinal fallback used by tests.
  [[nodiscard]] std::optional<uint32_t> gpu_ordinal_for_render_minor(uint32_t minor) const;
  /// @brief Publish one process to every GPU memory/VM service atomically.
  /// @details The caller holds process_mutex_. A failed address-space
  /// registration unwinds every memory and VM registration made for @p proc.
  [[nodiscard]] bool register_process_address_spaces(const std::shared_ptr<KfdProcess> &proc,
                                                     pid_t client_pid, bool passthrough);

  /// @brief Look up the local-mode process.
  std::shared_ptr<KfdProcess> find_local_process() const;

  /// @brief Look up a KfdProcess by its client (Linux) pid. Used by
  /// AMDKFD_IOC_DBG_TRAP to resolve the debug target, mirroring the kernel's
  /// kfd_lookup_process_by_pid().
  /// @param pid Client (Linux) pid of the target process.
  /// @return The matching KfdProcess, or nullptr if none matches.
  std::shared_ptr<KfdProcess> find_process_by_client_pid(pid_t pid) const;

  /// @brief Look up a GpuDevice by gpu_id. Returns nullptr if not found.
  GpuDevice *find_gpu(uint32_t gpu_id);
  const GpuDevice *find_gpu(uint32_t gpu_id) const;

  /// @brief Check a retiring batch against every live canonical grant.
  /// @pre The caller holds alias_publication_mutex_ exclusively.
  [[nodiscard]] bool
  has_exclusive_canonical_lines(std::span<const KfdProcess::GpuAliasRecord> aliases) const;

  /// @brief Select owner GPU domains for local-only retirement, all domains for canonical aliases.
  [[nodiscard]] util::FailureOr<std::vector<amdgpu::DeviceCacheDomain>>
  maintenance_domains_for_aliases(std::span<const KfdProcess::GpuAliasRecord> aliases) const;

  /// @brief Form an exact UC scope for a current canonical grant and VM.
  /// @pre The caller holds alias_publication_mutex_ exclusively.
  [[nodiscard]] std::optional<amdgpu::DeviceCacheAliasScope>
  scoped_canonical_alias(const KfdProcess &proc, const KfdProcess::GpuAliasRecord &alias,
                         bool allow_cacheable_aliases = false) const;

  /// @brief Wait for an unrelated publication writer or refuse this process's
  /// pending canonical retirement, including its pre-close-claim interval.
  [[nodiscard]] std::optional<std::shared_lock<std::shared_mutex>>
  acquire_alias_publication_reader(const KfdProcess &proc) const;

  /// @brief Get the ordinal (0-based index) for a gpu_id. Returns 0 if not found.
  uint32_t gpu_ordinal(uint32_t gpu_id) const {
    for (uint32_t i = 0; i < gpus_.size(); ++i) {
      if (gpus_[i].gpu_id == gpu_id) {
        return i;
      }
    }
    return 0;
  }

  /// @brief Withdraw GPU backing and release driver-owned allocation mappings.
  /// @details Caller holds proc.alloc_mutex_; caller-owned client views survive.
  void release_allocation_mappings(KfdProcess &proc, KfdProcess::GpuAllocation &alloc);
  KfdProcess::PageTableMutationResult
  map_to_gpu(KfdProcess &proc, uint64_t gpu_va, void *host_ptr, size_t size,
             amdgpu::Mtype mtype = amdgpu::Mtype::RW,
             KfdProcess::HostExtentOwner owner = KfdProcess::HostExtentOwner::Application,
             KfdProcess::PageTableTransaction *transaction = nullptr);
  KfdProcess::PageTableMutationResult
  unmap_from_gpu(KfdProcess &proc, uint64_t gpu_va, size_t size,
                 KfdProcess::PageTableTransaction *transaction = nullptr);

  /// @brief Export existing backing with its public mode and coherent sharing policy.
  /// @details Retains the policy for future mappings and imports as well as
  /// current PTEs. Returns the new fd or a negative errno; failure leaves the
  /// policy unchanged. Caller holds proc.alloc_mutex_.
  int share_allocation_locked(KfdProcess &proc, KfdProcess::GpuAllocation &alloc,
                              uint32_t &mapping_flags);
  /// @brief Duplicate the public backing while preserving an imported fd's mode.
  /// @returns A new fd or negative errno. Caller holds proc.alloc_mutex_.
  int retain_export_descriptor_locked(const KfdProcess::GpuAllocation &alloc);

  struct PendingDoorbellBacking;
  /// Prepare one process/GPU backing and private alias. The caller holds alloc_mutex_.
  /// Zero view_size requests queue admission before the first client mapping.
  int prepare_doorbell_backing(KfdProcess &proc, uint32_t gpu_id, size_t view_size,
                               void *fixed_target, PendingDoorbellBacking &pending);

  int dispatch_ioctl(KfdProcess &proc, unsigned long request, void *arg,
                     int *target_mem_fd = nullptr, int target_proc_fd = -1);
  void *dispatch_mmap(KfdProcess &proc, void *addr, size_t length, int prot, int flags,
                      off_t offset, const std::function<void()> &on_host_vma_change = {});
  int dispatch_munmap(KfdProcess &proc, void *addr, size_t length,
                      const std::function<void()> &on_host_vma_change = {});
  /// @pre The caller holds the process operation and allocation locks.
  void clear_host_svm_policy_after_change_locked(
      KfdProcess &proc, uint64_t address, uint64_t length,
      KfdProcess::PageTableTransaction *transaction = nullptr) noexcept;
  std::optional<int> dispatch_get_mmap_memfd(KfdProcess &proc, off_t offset, bool duplicate) const;

  int get_process_apertures_ioctl(void *arg) override;
  int acquire_vm_ioctl(void *arg) override;
  int get_available_memory_ioctl(void *arg) override;
  int set_memory_policy_ioctl(void *arg) override;
  int alloc_memory_ioctl(void *arg) override;
  int free_memory_ioctl(void *arg) override;
  int map_memory_ioctl(void *arg) override;
  int unmap_memory_ioctl(void *arg) override;
  int get_available_memory_ioctl(KfdProcess &proc, void *arg);
  int alloc_memory_ioctl(KfdProcess &proc, void *arg);
  int free_memory_ioctl(KfdProcess &proc, void *arg,
                        std::shared_ptr<const KfdProcess::GpuBacking> &retiring_backing);
  int map_memory_ioctl(KfdProcess &proc, void *arg);
  int unmap_memory_ioctl(KfdProcess &proc, void *arg);
  int create_queue_ioctl(KfdProcess &proc, void *arg);
  int update_queue_ioctl(KfdProcess &proc, void *arg);
  /// @brief Materialize stopped queue context and return XCC0 used sizes.
  int get_queue_wave_state_ioctl(KfdProcess &proc, void *arg);
  /// @brief Whether KFD allows GWS with debugging, assuming capable firmware.
  bool debugger_supports_gws(uint32_t gpu_id) const;
  int alloc_queue_gws_ioctl(KfdProcess &proc, void *arg);
  int set_cu_mask_ioctl(KfdProcess &proc, void *arg);
  int destroy_queue_ioctl(KfdProcess &proc, void *arg);
  int create_event_ioctl(KfdProcess &proc, void *arg);
  int set_memory_policy_ioctl(KfdProcess &proc, void *arg);
  int destroy_event_ioctl(KfdProcess &proc, void *arg);
  int set_event_ioctl(KfdProcess &proc, void *arg);
  int reset_event_ioctl(KfdProcess &proc, void *arg);
  int wait_events_ioctl(KfdProcess &proc, void *arg);
  int import_dmabuf_ioctl(KfdProcess &proc, void *arg);
  int export_dmabuf_ioctl(KfdProcess &proc, void *arg);
  int get_dmabuf_info_ioctl(void *arg);
  int ipc_export_handle_ioctl(KfdProcess &proc, void *arg, std::unique_lock<std::mutex> &op_lock);
  int promote_local_alias_for_ipc(KfdProcess &proc, uint64_t handle,
                                  const KfdProcess::GpuAliasRecord &alias,
                                  std::unique_lock<std::mutex> &op_lock);
  int ipc_import_handle_ioctl(KfdProcess &proc, void *arg,
                              std::shared_ptr<const KfdProcess::GpuBacking> &retiring_backing);
  int svm_ioctl(KfdProcess &proc, void *arg);
  int runtime_enable_ioctl(KfdProcess &proc, void *arg);
  int debug_trap_ioctl(KfdProcess &caller, void *arg, int *target_mem_fd, int target_proc_fd);
  void reap_exited_debug_sessions(std::stop_token stop);
  /// @brief Delivers VM faults queued by report_memory_fault() as they arrive.
  void run_device_fault_worker(std::stop_token stop);
  /// @brief Insert a session and mirror its generation for report_memory_fault().
  /// @details Every change to debug_sessions_ goes through these helpers, under
  /// debug_sessions_mutex_, so the mirror never names a session that is gone.
  std::unordered_map<pid_t, KfdProcess::DebugSession>::iterator
  add_debug_session(pid_t target_pid, KfdProcess::DebugSession &&session);
  std::unordered_map<pid_t, KfdProcess::DebugSession>::iterator
  erase_debug_session(std::unordered_map<pid_t, KfdProcess::DebugSession>::iterator session);
  void erase_debug_session(pid_t target_pid);
  /// @brief Erase a session whose target release_debuggee_state() is about to release.
  /// @details A DBG_TRAP_ENABLE for the same target waits until
  /// end_debug_session_release(), as KFD's ENABLE waits for the target mutex
  /// that kfd_dbg_trap_disable() runs under. Otherwise the old release could
  /// undo state, such as an accepted stop, that the new session already owns.
  std::unordered_map<pid_t, KfdProcess::DebugSession>::iterator erase_debug_session_for_release(
      std::unordered_map<pid_t, KfdProcess::DebugSession>::iterator session);
  void erase_debug_session_for_release(pid_t target_pid);
  void end_debug_session_release(pid_t target_pid);
  /// @brief Record @p generation as @p target_pid's current session, or none if 0.
  void mirror_debug_session_generation(pid_t target_pid, uint64_t generation);
  int debug_device_snapshot(pid_t target_pid, kfd_ioctl_dbg_trap_device_snapshot_args &args);
  int debug_queue_snapshot(KfdProcess *target, kfd_ioctl_dbg_trap_queue_snapshot_args &args);
  int debug_query_event(pid_t target_pid, KfdProcess *target_proc,
                        KfdProcess::DebugSession &session,
                        kfd_ioctl_dbg_trap_query_debug_event_args &args);
  int debug_query_exception_info(pid_t target_pid,
                                 kfd_ioctl_dbg_trap_query_exception_info_args &args);
  uint64_t source_exception_status(pid_t target_pid, uint32_t source_id, uint64_t clear_mask);
  void raise_debug_event(pid_t target_pid, uint32_t gpu_id, uint64_t exception_mask,
                         bool invoke_result_hook = false);
  int debug_query_device_exception_info(pid_t target_pid,
                                        kfd_ioctl_dbg_trap_query_exception_info_args &args);
  /// @brief Latch a device exception for an attached debugger, like kfd_dbg_ev_raise().
  /// @param session_generation The session that was current when the exception
  ///        was raised. A session that has since ended, or been replaced, gets
  ///        nothing, as KFD drains a disabled target's interrupts to the runtime.
  /// @param fault Data for EC_DEVICE_MEMORY_VIOLATION. Only the first is kept
  ///        until the debugger clears it, as KFD keeps vm_fault_exc_data.
  /// @returns True if a subscribed debugger was notified and now owns delivery
  ///          of the exception to the runtime. Never for a GPU that does not
  ///          advertise trap debugging, whose events rocdbgapi drops.
  bool raise_device_debug_event(pid_t target_pid, uint64_t session_generation, uint32_t gpu_id,
                                uint64_t exception_mask, const MemoryFault *fault = nullptr);
  /// @brief Signal the runtime's KFD_IOC_EVENT_MEMORY events with @p fault.
  void signal_runtime_memory_fault(KfdProcess &proc, const MemoryFault &fault);
  /// @brief Route VM faults queued by report_memory_fault() while a debug
  /// session may exist: to the subscribed session that was current when each
  /// was raised, otherwise to the runtime.
  /// @details Called with no CU, VM or debug-session lock held. A caller may
  /// hold queue_context_mutex_ and cwsr_publication_mutex_: delivery takes
  /// neither, and a full debugger notifier fails after a bounded wait.
  void deliver_pending_device_faults();
  /// @brief Report an EC_PROCESS_RUNTIME transition to the attached debugger.
  /// @param enabling True to block for the debugger's ack under the liveness
  ///        deadline. A disable transition is reported and returns immediately:
  ///        the ioctl is served on the daemon's connection thread for a client
  ///        that is already exiting, so parking it there parks the client.
  void runtime_debugger_handshake(pid_t target_pid, bool enabling);

  std::optional<amdgpu::ComputeUnitCore::TrapHandlerConfig>
  resolve_trap_handler(const amdgpu::Wavefront &wf, uint32_t gpu_ordinal);
  std::optional<uint32_t> wave_doorbell_id(const amdgpu::Wavefront &wave);
  bool on_wave_sendmsg(amdgpu::Wavefront &wf, uint32_t message, const amdgpu::InterruptSink &sink);
  void on_wave_trap_complete(amdgpu::Wavefront &wf);
  uint64_t debugger_queue_exception_mask(const std::shared_ptr<KfdProcess> &proc, uint32_t queue_id,
                                         uint64_t exception_mask,
                                         bool reserve_runtime_if_unclaimed = false);
  void reserve_runtime_queue_exception(const std::shared_ptr<KfdProcess> &proc, uint32_t queue_id,
                                       uint64_t exception_mask);
  void complete_runtime_queue_exception(uint32_t process_id, uint32_t queue_id,
                                        uint64_t exception_mask, bool delivered,
                                        bool retain_failure = true);
  int duplicate_debug_notifier(int fd);
  int retry_debug_notifications(pid_t target_pid, bool invoke_result_hook = false);
  bool signal_runtime_queue_exception(uint32_t gpu_id, uint32_t queue_id, uint32_t process_id,
                                      uint64_t exception_mask, bool wait_for_ack = true);

  bool on_wave_single_step_complete(amdgpu::Wavefront &wf);
  void apply_debug_event_publication_hook_for_testing(const std::shared_ptr<KfdProcess> &proc);
  /// @param expected_session_generation The session a claimed stop belongs to,
  ///        or 0 for whichever is current. Any other session is treated as none.
  [[nodiscard]] bool notify_debug_event(const std::shared_ptr<KfdProcess> &proc, uint32_t queue_id,
                                        uint64_t exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP),
                                        bool retain_on_rejection = true,
                                        bool reserve_runtime_on_rejection = false,
                                        uint64_t expected_session_generation = 0);
  /// @brief Transfer a wave exception to the runtime after releasing its CU lock.
  /// @details An unusable debugger image upgrades WaitForAcknowledgment to
  /// PublishOrFail: ROCr acknowledges only its first fatal report per queue,
  /// and a later failed delivery cannot leave an unpublished debugger stop.
  /// Explicit PublishAndCancel remains unchanged for dispatch cancellation.
  bool defer_wave_exception_to_runtime(
      amdgpu::Wavefront &wf, uint64_t exception_mask, bool suspend_while_pending,
      bool clear_debug_stop_on_success = false, bool runtime_already_reserved = false,
      bool runtime_failure_debuggable = true,
      amdgpu::QueueExceptionDeliveryPolicy delivery_policy =
          amdgpu::QueueExceptionDeliveryPolicy::WaitForAcknowledgment,
      bool retain_wave = true);
  /// @brief Publish a wave stop: serialize the queue, then wake the debugger.
  /// @param retain_on_rejection Whether a serialized stop whose notification
  ///        loses its subscription or notifier should remain in the queue's
  ///        exception status for a later debugger query.
  /// @param runtime_failure_debuggable Receives whether CWSR serialization
  ///        succeeded, so a later runtime-delivery failure can be exposed to a
  ///        debugger without publishing an unusable queue snapshot.
  /// @returns True if the CWSR record was written and the event raised. False
  /// can still mean that CWSR serialization succeeded and, when retention is
  /// enabled, that exception status was latched. The caller must undo the stop
  /// it claimed because no debugger was woken to resume it.
  /// @param expected_session_generation See notify_debug_event().
  [[nodiscard]] bool report_wave_stopped(const std::shared_ptr<KfdProcess> &proc, uint32_t queue_id,
                                         uint32_t gpu_id, uint64_t ctx_base, uint32_t ctx_size,
                                         uint64_t exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP),
                                         bool retain_on_rejection = true,
                                         bool *runtime_failure_debuggable = nullptr,
                                         uint64_t expected_session_generation = 0);
  /// @brief Publish a stop a CU queued under its wave-state lock
  /// (ComputeUnitCore::DebugStopHandler).
  /// @details Runs with no wave-state lock held, so serializing the queue can
  /// take every CU's lock without closing an AB-BA cycle with a peer CU whose
  /// wave stops at the same time. Reads the queue context afresh: the queue can
  /// be destroyed, and its id reused, after the claim. Holds the target's
  /// cwsr_publication_mutex_ from the ownership check through the notification,
  /// and leaves an image the debugger already owns untouched.
  bool publish_debug_stop(amdgpu::ComputeUnitCore &cu, const amdgpu::PendingDebugStop &stop,
                          bool &runtime_failure_debuggable);
  /// @brief Undo a stop no debugger accepted, under the claiming CU's wave-state lock.
  /// @param wave Null if queue teardown or a debugger resume took the wave
  ///        after the claim; only the runtime reservation is released then.
  void reject_debug_stop(amdgpu::Wavefront *wave, const amdgpu::PendingDebugStop &stop,
                         bool runtime_failure_debuggable);

  /// @brief Whether a wave stop on @p gpu_id could be published to a debugger.
  /// @details Checked *before* a handler claims a stop. The CWSR codec models
  /// the gfx9.4 record layout only (kmd/linux/cwsr.h), and serialization is the
  /// last step of reporting a stop -- by the time it can refuse, the wave is
  /// halted and the compute unit has been told the faulting access was handled.
  /// Asking first lets the handler decline the stop instead, which is a path
  /// every call site already supports. Shares its answer with
  /// gpu_advertises_trap_debug_support().
  /// @param gpu_id KFD GPU id of the queue whose wave would stop.
  bool debug_stop_publishable(uint32_t gpu_id);
  /// @brief Whether @p gpu_id can be debugged: its CWSR layout is modelled and
  /// it advertises HSA_CAP_TRAP_DEBUG_SUPPORT and
  /// HSA_CAP_TRAP_DEBUG_FIRMWARE_SUPPORTED, as sysfs and GET_DEVICE_SNAPSHOT
  /// report them.
  /// @details The one boundary for both wave-stop publication and holding a
  /// device fault. rocdbgapi drops device events from a GPU without both bits,
  /// so such a GPU's exceptions must never wait for a debugger to forward them.
  bool gpu_advertises_trap_debug_support(uint32_t gpu_id) const;
  int resume_debug_queues(KfdProcess *proc, uint32_t *queue_ids, uint32_t num_queues);
  void apply_cwsr_to_wave(amdgpu::Wavefront &wf, const kmd::CwsrWaveState &state,
                          rocjitsu::IsaFamily arch);

  /// @brief Address-watchpoint handler installed on every compute unit.
  /// @details Runs on the engine thread for each active-lane global-memory
  /// access. If the address matches one of the debugger's address watchpoints
  /// (compared under its mask, with a matching access mode), stops the wave with
  /// the corresponding TRAPSTS.addr_watch bit set and reports it. Returns true
  /// if the wave was stopped. @param addr post-translation global address;
  /// @param bytes access width; @param is_write store/atomic; @param is_atomic
  /// atomic read-modify-write.
  bool on_wave_watchpoint(amdgpu::Wavefront &wf, uint64_t addr, uint32_t bytes, bool is_write,
                          bool is_atomic);
  /// @brief Decode failures go to a publishable debugger stop first, then the runtime.
  bool on_wave_illegal_instruction(amdgpu::Wavefront &wf);
  /// @brief Report non-architectural execution failures as queue aborts without a trap.
  bool on_wave_execution_failure(amdgpu::Wavefront &wf);
  bool on_wave_alu_exception(amdgpu::Wavefront &wf, bool guest_handler);

  /// @brief Retain and report a memory fault to its debugger or runtime owner.
  /// @details Sets TRAPSTS.xnack_error and uses the issuing PC for XNACK mode.
  /// Returns true when an owner claims the wave; otherwise CU cancellation applies.
  /// @param issue_pc Address of the memory instruction that caused the fault.
  bool on_wave_memory_violation(amdgpu::Wavefront &wf, uint64_t issue_pc, uint64_t exception);

  /// @brief Toggle per-access debugger checks on every compute unit.
  void set_debug_active_on_all_cus(bool active);

  /// @brief Undo everything a debug session imposed on its inferior.
  /// @details Resumes waves the departing debugger left stopped, reopens the
  /// queue launch gates, clears per-queue exception status and queued debug
  /// events, and revokes target-memory routing. Explicit detach and debugger
  /// death must both run this, or a debugger that dies while a wave is stopped
  /// strands the inferior's GPU work forever.
  /// @param target_pid Client pid whose session has just been erased.
  /// @note Must be called with debug_sessions_mutex_ *unlocked*: it takes CU
  /// wave-state locks, and the engine thread takes those before
  /// debug_sessions_mutex_.
  /// @param target_proc The debuggee, resolved while the session still pinned
  /// its identity. Re-resolving by pid inside the release would race pid reuse:
  /// the reaper runs after the inferior may already have exited, and clearing
  /// exception status, queue gates, wave stop bits and memory routing on an
  /// innocent process that inherited the number is worse than leaking them.
  /// Callers that resolved a std::shared_ptr must keep it alive across the
  /// call; @p target_proc is borrowed, and may be nullptr when the debuggee has
  /// already gone (only the queued events are then purged).
  void release_debuggee_state(pid_t target_pid, KfdProcess *target_proc);

  /// @brief Revoke a process's target-memory routing on every GPU.
  void revoke_target_mem_routing(uint32_t process_id);

  /// @brief Turn per-access debugger checks back off once no session wants them.
  /// @note Takes debug_sessions_mutex_, so it must be called with that unlocked.
  void release_debug_checks_if_last_session();

  /// @brief Duplicate the authorized target-memory fd for lock-free I/O.
  UniqueDriverFd duplicate_debug_target_mem(pid_t target_pid) const;

  /// @brief Save a queue's stopped waves into its per-XCC CWSR areas.
  /// @param runtime_save Include runtime-suspended waves and flush their memory for a core.
  bool serialize_queue_debug_waves(uint32_t process_id, uint32_t queue_id, uint32_t gpu_id,
                                   uint64_t ctx_base, uint32_t ctx_size, bool runtime_save = false);

  /// @brief Stop the target's running waves and refresh their CWSR areas
  /// (KFD_IOC_DBG_TRAP_SUSPEND_QUEUES).
  int suspend_debug_queues(KfdProcess *proc, uint32_t *queue_ids, uint32_t num_queues,
                           uint64_t exception_mask);

  /// @brief Clear the CWSR area of any of the target's queues whose stopped waves
  /// have completed, so rocm-dbgapi prunes them cleanly instead of reading a
  /// stale wave against an advanced read_dispatch_id (KFD_IOC_DBG_TRAP_SUSPEND).
  void clear_completed_debug_queues(KfdProcess *proc, const uint32_t *queue_ids,
                                    uint32_t num_queues);
  /// @brief Compute the LDS/scratch/GPUVM apertures for a GPU ordinal.
  /// @details Shared by queue setup, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, and
  /// the debug device snapshot.
  kfd_process_device_apertures gpu_apertures(uint32_t ordinal) const;
  int set_xnack_mode_ioctl(KfdProcess &proc, void *arg);
  int get_tile_config_ioctl(void *arg);
  /// @brief Back scratch for test-registered queues without the KFD queue ABI.
  bool allocate_scratch_backing(uint32_t process_id, uint64_t gpu_va, size_t size);

  /// @brief Lazily create the pollable KFD event descriptor across racing opens.
  /// @details CAS-publishes fd_ so concurrent open()/open_process() callers agree
  /// on a single eventfd; losers close their own and adopt the winner's.
  /// @retval true fd_ holds a valid descriptor. @retval false eventfd failed.
  [[nodiscard]] bool ensure_fd_created();

  /// @brief One-time per-GPU CP setup: apertures + interrupt/scratch callbacks.
  /// @details Idempotent per GpuDevice via the cps_initialized flag. The caller
  /// MUST hold process_mutex_ so the check-and-set of cps_initialized is atomic
  /// against concurrent daemon opens that would otherwise both register callbacks.
  void init_command_processors_locked();
  std::shared_ptr<amdgpu::QueueBindingFactory> make_default_sdma_factory(const GpuDevice &gpu);

  std::vector<GpuDevice> gpus_;
  /// @brief Serializes each per-GPU unsupported-CWSR warning latch and log.
  std::mutex cwsr_layout_warning_mutex_;
  bool daemon_mode_ = false;
  std::atomic<int> fd_{-1};
  std::atomic<bool> fail_next_doorbell_monitor_mmap_{false};
  mutable std::atomic<bool> fail_next_mmap_memfd_dup_{false};
  std::atomic<void *> next_doorbell_monitor_mmap_addr_{nullptr};

  /// @brief Process table mapping process_id to KfdProcess.
  /// @details Protected by process_mutex_ for concurrent daemon access.
  ///
  /// Global lock ordering (acquire in this order; never the reverse).
  /// alias_publication_mutex_ precedes op_mutex_ and process_mutex_. The
  /// canonical retirement writers hold it exclusively through alias retirement;
  /// other canonical publication routes take its shared side before their
  /// process locks. Noncanonical UNMAP and FREE are classified under op_mutex_
  /// and do not enter the publication gate. The CP scratch allocator does not
  /// publish canonical backing grants.
  /// op_mutex_ (KfdProcess) is the outermost per-process ioctl lock after it.
  /// Under op_mutex_,
  /// process_mutex_ and alloc_mutex_ are independent siblings — they are NEVER
  /// held simultaneously (allocate_scratch_backing and close() both release
  /// process_mutex_ before taking alloc_mutex_):
  ///   op_mutex_ < process_mutex_
  ///   op_mutex_ (caller) < queue_context_mutex_ (target) < alloc_mutex_
  ///   queue_context_mutex_ < hw_queue_mutex_ < wave_state_mutex_ (context ioctls)
  ///   queue_context_mutex_ < cwsr_publication_mutex_ < {alloc_mutex_, hw_queue_mutex_,
  ///                            wave_state_mutex_, debug_sessions_mutex_}
  ///                                (CWSR image ownership; never under wave_state_mutex_)
  ///   cwsr_publication_mutex_ < device_fault_delivery_mutex_ < debug_sessions_mutex_
  ///                                (VM faults delivered before a stop is published)
  ///   debug_sessions_mutex_ < debug_session_generations_mutex_ (leaf)
  ///   pending_device_faults_mutex_ (leaf; taken under the VM's lock)
  ///   op_mutex_ < alloc_mutex_ < {ipc_mutex_, page_table_request_mutex_, owned_fds_mutex_}
  ///   page_table_request_mutex_ < page_table_mutex_
  ///   page_table_request_mutex_ < vmid_mutex_       (GpuMemory binding validation)
  ///   op_mutex_ < runtime_mutex_ < alloc_mutex_        (runtime_enable_ioctl)
  ///   op_mutex_ < debug_sessions_mutex_ < runtime_mutex_ (debug_trap_ioctl)
  ///   process_mutex_ < interrupt_mutex_                (open()/open_process())
  ///   hw_queue_mutex_ (CP) < scratch_backing_mutex_ (KfdProcess) < alloc_mutex_
  ///                                (allocate_scratch_backing; test-registered queues)
  /// The op_mutex_ in the debug rule is always the CALLER's, while runtime_mutex_
  /// may belong to a DIFFERENT process (the debug target resolved by client pid).
  /// debug_trap_ioctl holds only the caller's op_mutex_ and never acquires the
  /// target's op_mutex_, so a cross-process attach cannot deadlock.
  /// interrupt_mutex_ is a leaf: the CP interrupt callback takes it and only
  /// descends into EventState::mutex_, and close() takes it only after releasing
  /// process_mutex_, so there is no cycle.
  /// PM4 registration/enqueue takes pm4_mutex_ -> hw_queue_mutex_. Neither the
  /// engine nor code holding process_mutex_ acquires pm4_mutex_.
  /// The CP engine thread acquires hw_queue_mutex_ first, then reaches
  /// process_mutex_ (scratch resolver) or alloc_mutex_ (scratch allocator) through
  /// the callbacks — hw_queue_mutex_ -> process_mutex_ and, separately,
  /// hw_queue_mutex_ -> alloc_mutex_ (never both nested). To avoid an ABBA against
  /// that thread, an ioctl MUST NOT hold a per-process lock (alloc_mutex_) across a
  /// CommandProcessor call that takes hw_queue_mutex_ (e.g. register_queue) — build
  /// state under alloc_mutex_, release it, then call the CP.
  mutable std::shared_mutex alias_publication_mutex_;
  /// Includes queued writers, so a failed shared try-lock can distinguish
  /// contention from a spurious failure before waiting for a release.
  mutable std::atomic<uint32_t> alias_publication_writers_pending_{0};
  /// Wakes mmap/munmap readers after any canonical writer leaves the gate.
  mutable std::atomic<uint64_t> alias_publication_release_epoch_{0};
  /// Serializes last-close table transitions and retries across the writer wait.
  std::mutex close_mutex_;
  mutable std::mutex process_mutex_;

  /// @brief PM4 queue registry; nests outside CP queue locks, never inside process_mutex_.
  /// The engine does not acquire this mutex when completing a submission.
  std::mutex pm4_mutex_;
  std::unordered_map<uint64_t, std::pair<amdgpu::CommandProcessor *, uint32_t>> pm4_queues_;
  static constexpr uint32_t kPm4QueueIdBase = 0x80000000; ///< Separate from KFD queue IDs.
  uint32_t next_pm4_queue_id_ = kPm4QueueIdBase;
  std::unordered_map<uint32_t, std::shared_ptr<KfdProcess>> processes_;
  struct PendingClose {
    explicit PendingClose(std::shared_ptr<KfdProcess> owner) : process(std::move(owner)) {}
    std::mutex mutex;
    std::shared_ptr<KfdProcess> process;
    std::vector<KfdProcess::GpuAliasRecord> aliases;
    std::vector<GpuAliasIngressGate::Key> keys;
    bool started = false;
    bool maintenance_prepared = false;
    bool complete = false;
  };
  /// Last-close owners remain visible only to an exact drained writeback.
  /// Public process lookups still consult processes_ exclusively.
  std::unordered_map<uint32_t, std::shared_ptr<PendingClose>> pending_closes_;
  // Hardware-visible VMIDs/PASIDs share the SoC namespace even when tests or
  // an embedder attach more than one KFD frontend to that SoC. A per-driver
  // counter would let two live frontends publish the same numeric identity and
  // silently replace each other's memory binding.
  inline static std::atomic<uint32_t> next_process_id_{1};

  /// @brief Debugger sessions keyed by the target inferior's Linux pid.
  /// @details Decoupled from KfdProcess so a debugger (rocgdb) can enable a
  /// session on an inferior before the inferior opens /dev/kfd, mirroring the
  /// kernel creating the target kfd_process in the DBG_TRAP_ENABLE path.
  mutable std::mutex debug_sessions_mutex_;
  std::unordered_map<pid_t, KfdProcess::DebugSession> debug_sessions_;
  uint64_t next_debug_session_generation_ = 1;
  /// Targets whose debugger the reaper treats as exited; see expire_debugger_for_testing().
  std::unordered_set<pid_t> debuggers_expired_for_testing_;
  std::atomic<uint64_t> debugger_sessions_reaped_for_testing_{0};
  DebugIdentityValidationHook debug_identity_validation_hook_;
  std::optional<uint64_t> debug_event_claim_mask_for_testing_;
  bool debug_event_claim_detach_for_testing_ = false;
  /// Each debug session's generation, keyed like debug_sessions_. Read by
  /// report_memory_fault(), which runs under the VM's lock and so cannot take
  /// debug_sessions_mutex_. Leaf lock.
  std::mutex debug_session_generations_mutex_;
  std::unordered_map<pid_t, uint64_t> debug_session_generations_;
  /// Targets whose ended session is still being released, with the number of
  /// releases in flight. Under debug_sessions_mutex_.
  std::unordered_map<pid_t, unsigned> debug_sessions_releasing_;
  /// Notified under debug_sessions_mutex_ when a release finishes.
  std::condition_variable debug_session_released_cv_;
  /// A VM fault waiting for the device-fault worker; see report_memory_fault().
  struct PendingDeviceFault {
    std::weak_ptr<KfdProcess> process;
    uint32_t gpu_id = 0;
    /// The target's debug session when the fault was raised, or 0 for none.
    uint64_t session_generation = 0;
    MemoryFault fault;
  };
  /// Set once any debug session is enabled; VM faults are then delivered by
  /// the device-fault worker instead of from under the VM's lock.
  std::atomic<bool> debug_sessions_seen_{false};
  /// Serializes the worker with the deliveries made by a detach and by a stop
  /// publication, so a caller that returns has seen earlier faults routed.
  std::mutex device_fault_delivery_mutex_;
  /// Leaf lock: taken under the VM's lock when a fault is reported.
  std::mutex pending_device_faults_mutex_;
  std::vector<PendingDeviceFault> pending_device_faults_;
  uint64_t device_faults_enqueued_ = 0;
  uint64_t device_faults_delivered_ = 0;
  /// Wakes the worker; notified under pending_device_faults_mutex_.
  std::condition_variable_any device_faults_cv_;
  /// Signals device_faults_delivered_ changes to the test seam.
  std::condition_variable device_faults_delivered_cv_;
  std::function<void()> device_fault_delivery_hook_for_testing_;
  std::condition_variable_any debug_sessions_cv_;
  std::jthread debug_session_reaper_;

  /// @brief Pending non-queue debug exceptions per target and source.
  /// @details Queue exceptions live in QueueSnapshotInfo::exception_status,
  /// matching KFD's single authoritative status word. This table retains
  /// process (key 0) and device (key gpu_id) exception status for
  /// KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT.
  struct DebugProcessException {
    uint64_t mask = 0;
    std::vector<uint64_t> events;
    /// Held EC_DEVICE_MEMORY_VIOLATION data, kept like KFD's vm_fault_exc_data
    /// until QUERY_EXCEPTION_INFO clears it. A QUERY_DEBUG_EVENT clear removes
    /// only the status bit, so SEND_RUNTIME_EVENT can still forward the fault.
    std::optional<MemoryFault> memory_fault;
    /// The runtime's memory event for this device is held back for a
    /// subscribed debugger that has not forwarded it yet.
    bool held_from_runtime = false;
  };
  /// Installed on every CU; publishes debugger stops after the wave-state lock drops.
  const amdgpu::ComputeUnitCore::DebugStopHandler debug_stop_handler_{
      .publish =
          [this](amdgpu::ComputeUnitCore &cu, const amdgpu::PendingDebugStop &stop,
                 bool &runtime_failure_debuggable) {
            return publish_debug_stop(cu, stop, runtime_failure_debuggable);
          },
      .reject =
          [this](amdgpu::Wavefront *wave, const amdgpu::PendingDebugStop &stop,
                 bool runtime_failure_debuggable) {
            reject_debug_stop(wave, stop, runtime_failure_debuggable);
          }};
  mutable std::mutex debug_process_events_mutex_;
  std::unordered_map<pid_t, std::unordered_map<uint32_t, DebugProcessException>>
      debug_process_events_;
  /// Declared after the queue it waits on and the tables it routes into. It
  /// routes nothing until a fault is queued, which needs a constructed driver.
  /// The destructor joins it before closing processes.
  std::jthread device_fault_worker_;

  mutable std::mutex runtime_handshake_mutex_;
  std::condition_variable runtime_handshake_cv_;
  std::unordered_set<pid_t> runtime_acked_;
  /// @brief Targets whose debugger went away while RUNTIME_ENABLE was waiting.
  /// @details A detaching or dying debugger will never send the ack, so the
  /// teardown paths record the pid here and wake the waiter instead of leaving
  /// the inferior blocked until the safety deadline.
  std::unordered_set<pid_t> runtime_handshake_cancelled_;

  /// @brief Release any RUNTIME_ENABLE waiter for @p target_pid.
  void cancel_runtime_handshake(pid_t target_pid);

  /// @brief Interrupt dispatch: process_id → EventState*.
  /// @details Protected by interrupt_mutex_. Decoupled from process_mutex_
  /// to avoid ABBA deadlocks with hw_queue_mutex_ in the CP doorbell thread.
  mutable std::mutex interrupt_mutex_;
  struct QueueExceptionLock {
    std::mutex publication_mutex;
    uint32_t users = 0;
  };
  std::mutex queue_exception_locks_mutex_;
  std::unordered_map<uint64_t, std::shared_ptr<QueueExceptionLock>> queue_exception_locks_;
  std::function<void(bool)> queue_exception_cleanup_hook_for_testing_;
  std::function<void(bool)> debug_notification_result_hook_for_testing_;
  std::function<void()> debug_notification_write_hook_for_testing_;
  std::optional<int> debug_notification_clone3_error_for_testing_;
  std::optional<int> debug_notification_clone_pidfd_error_for_testing_;
  bool debug_notification_deferred_reap_for_testing_ = false;
  amdgpu::InterruptSubscription interrupt_override_for_testing_;
  std::function<void(bool)> runtime_exception_result_hook_for_testing_;
  std::function<void()> queue_wave_state_hook_for_testing_;
  std::mutex cwsr_publication_hooks_mutex_;
  std::function<void()> debug_stop_publication_hook_for_testing_;
  std::function<void()> cwsr_publication_wait_hook_for_testing_;
  /// @brief Run cwsr_publication_wait_hook_for_testing_, if one is installed.
  void run_cwsr_publication_wait_hook_for_testing();
  std::optional<int> debug_notifier_dup_error_for_testing_;
  std::unordered_map<uint32_t, EventState *> event_dispatch_;

  /// @brief Process ID for local-mode (interposer). Set once in open().
  /// @details Written under process_mutex_ in open(), then read lock-free from the
  /// ioctl/mmap/munmap/gem paths. Safe only under the local-mode contract: the app
  /// opens /dev/kfd before issuing any ioctl and never re-opens concurrently, so the
  /// single publishing write happens-before every read. Not for use outside that
  /// single-primary-fd local path.
  uint32_t local_process_id_ = 0;

  /// @brief Per-ordinal shift used on profiles with distinct aperture windows.
  static constexpr uint64_t kApertureStride = 0x10000000000ULL;

  /// @brief IPC handle store for cross-process memory sharing.
  /// @details Lock ordering: process_mutex_ < alloc_mutex_ < ipc_mutex_.
  mutable std::mutex ipc_mutex_;
  std::unordered_map<IpcHandleKey, IpcObject, IpcHandleKeyHash> ipc_store_;

  mutable std::mutex owned_fds_mutex_;
  std::unordered_set<int> owned_fds_;

  Sysfs topology_;

  /// @brief Per-GPU topology info captured at setup_topology, indexed to match
  /// gpus_. Feeds the AMDKFD_IOC_DBG_TRAP device snapshot.
  std::vector<Sysfs::GpuInfo> gpu_infos_;
  /// Ordinary peer discovery makes libhsakmt include peers in its default MAP.
  bool map_uncached_peers_ = false;
  /// Exact configured-minor matching; false permits legacy single-GPU fallback.
  bool strict_render_minor_ = false;

  static constexpr int kReservedFdCount = 256;
  int reserved_fd_base_ = 0;
  int next_reserved_fd_ = 0;

  void init_reserved_fd_range();
};

} // namespace rocjitsu
