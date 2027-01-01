// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file legacy_address_space.h
/// @brief AMDGPU VRAM memory with per-process VMID-based page table resolution.

#pragma once

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/kmd/linux/host_access_guard.h"
#include "rocjitsu/kmd/linux/host_mapping_lock.h"
#include "rocjitsu/kmd/linux/host_parking_lock.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/legacy_page_table.h"
#include "rocjitsu/vm/amdgpu/memory_transaction.h"
#include "rocjitsu/vm/amdgpu/raw_backing_write_gate.h"
#include "simdojo/components/sparse_memory.h"
#include "simdojo/sim/component.h"
#include "util/diagnostic.h"
#include "util/distributed_shared_mutex.h"
#include "util/log.h"
#include "util/unique_handle.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <utility>

#if defined(__SANITIZE_ADDRESS__)
#define RJ_GPU_MEMORY_WITH_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define RJ_GPU_MEMORY_WITH_ASAN 1
#endif
#endif

#if defined(RJ_GPU_MEMORY_WITH_ASAN)
#include <sanitizer/asan_interface.h>
#endif

#if defined(__SANITIZE_THREAD__)
#define RJ_GPU_MEMORY_WITH_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define RJ_GPU_MEMORY_WITH_TSAN 1
#endif
#endif

#if defined(RJ_GPU_MEMORY_WITH_TSAN)
#include <sanitizer/tsan_interface.h>
#endif

namespace rocjitsu {
namespace amdgpu {

class LegacyAddressSpaceTestAccess;
class LegacyAddressSpace;

static_assert(kLegacyPageShift == simdojo::SparseMemory::PAGE_SHIFT,
              "KFD and sparse-memory page shifts must match");
static_assert(kLegacyPageSize == simdojo::SparseMemory::PAGE_SIZE,
              "KFD and sparse-memory page sizes must match");

/// @brief Why an access was refused, mapped onto what the driver reports.
/// @details The KFD ABI separates a page that is not there from one that is
/// there but refuses the write, and the runtime reads the two fields
/// separately, so collapsing them would misstate the cause.
enum class MemoryFaultCause : uint8_t {
  NotPresent, ///< No mapping at the address, or it is inaccessible outright.
  ReadOnly,   ///< The page is readable, but rejected the write.
  /// @brief The simulator could not establish the mapping's protection.
  /// @details Not a property of the address at all: procfs could not be opened
  /// or read through. The access still fails closed, but reporting it as a
  /// protection violation would blame the workload for the simulator running
  /// out of descriptors, so it is raised with no failure cause set -- an
  /// imprecise violation -- and named distinctly in the log.
  Indeterminate,
};

/// @brief What the kernel's record says about storing through a host page.
/// @details Read-only and absent are kept apart because the runtime reads the
/// two failure bits separately. Collapsing them reports a stale page-table
/// entry whose backing was unmapped, or one aimed into a PROT_NONE
/// reservation, as a protection violation on memory that is not there at all.
enum class PageWritability : uint8_t {
  Writable,      ///< The mapping exists and permits writes.
  ReadOnly,      ///< The mapping exists and is readable, but refuses writes.
  Inaccessible,  ///< Nothing is mapped there, or the mapping permits neither.
  Indeterminate, ///< The record could not be consulted; nothing was learned.
};

/// @brief A violation waiting for its caller's translation locks to release.
struct PendingFault {
  bool armed = false;
  uint64_t addr = 0;
  uint32_t vmid = 0;
  MemoryFaultCause cause = MemoryFaultCause::NotPresent;
};

/// @brief Sink for GPU memory violations detected while translating an address.
///
/// @details Hardware answers an access it cannot translate with a VM fault, and
/// the driver turns that into an event the runtime can see. LegacyAddressSpace detects
/// the same condition but has no way to reach a process, so it hands the
/// violation to whoever is emulating the driver. Keeping this an interface
/// rather than a direct call is what stops the memory model depending on the
/// KFD emulation it is used by.
class MemoryFaultReporter {
public:
  virtual ~MemoryFaultReporter() = default;

  /// @brief Report that @p addr could not be serviced for @p vmid.
  ///
  /// @details Called from simulation threads, so implementations must be
  /// thread-safe. Each LegacyAddressSpace binds its own reporter, so the implementation
  /// knows which device faulted without being told; a shared reporter would
  /// have to guess, and would name the wrong one.
  ///
  /// Calling back into LegacyAddressSpace is permitted, and is why delivery is deferred
  /// at all: this runs from ~FaultDispatch, after the access that recorded the
  /// fault has released the VMID and page-table locks, so a reporter is free to
  /// take the driver locks that reach LegacyAddressSpace from the other direction. A
  /// reporter that could not do that would be unable to reach the driver, which
  /// is the only thing it exists to do.
  ///
  /// The one thing it must not do is perform an access that itself faults. The
  /// pending slot is cleared before this call, so a nested fault arms a fresh
  /// one and the nested guard delivers it -- to this same reporter, without
  /// bound.
  virtual void report_memory_fault(uint32_t vmid, uint64_t addr, MemoryFaultCause cause) = 0;
};

/// @brief The owned effect required for a compatibility data request.
enum class LegacyDeferredCandidate : uint8_t {
  None,                 ///< The request has no deferred backing effect.
  Peer,                 ///< Read or write through a peer backing owner.
  ControlledLocalWrite, ///< Write through the local backing owner under a token.
};

/// @brief A copied route classification for one compatibility data request.
struct LegacyDataRoute {
  VmDataRoute route = VmDataRoute::Local;
  // The first allocation boundary limits a synchronous or deferred step. A
  // local write with no proven extent cannot authorize a raw backing path.
  std::size_t first_extent_bytes = 0;
  LegacyDeferredCandidate candidate = LegacyDeferredCandidate::None;
  // Authorizes only the strict atomic path. Ordinary peer writes stay deferred.
  bool synchronous_peer_atomic = false;
};

/// @brief Complete frontend contribution to one legacy address-space binding.
class LegacyAddressSpaceRegistration {
public:
  LegacyPageTable *page_table = nullptr;
  util::DistributedSharedMutex *page_table_mutex = nullptr;
  const uint64_t *page_table_generation = nullptr;
  std::shared_ptr<util::DistributedSharedMutex> request_mutex;
  util::IntrusiveSharedPtr<const VmMutationEpoch> mutation_epoch{};
  /// Requires request_mutex so all users serialize policy-cache invalidations.
  std::shared_ptr<LegacyPageTableCacheState> page_table_cache_state{};
  std::shared_ptr<const PrtResidency> prt_residency{};
  pid_t client_pid = 0;
  int client_mem_fd = -1;
  bool passthrough = false;
  MemoryFaultReporter *fault_reporter = nullptr;
  /// Optional live per-device allocation policy for the compatibility binding.
  /// A span may be rejected even when its individual pages are admitted.
  /// Local/admitted classification must remain stable while request_mutex is
  /// held shared; callbacks must not acquire that mutex themselves.
  std::function<VmAccessAdmission(uint64_t, std::size_t, VmAccessKind)> access_admission = {};
  std::shared_ptr<const std::atomic<uint64_t>> local_grant_epoch = {};
  std::function<VmLocalGrant(uint64_t, std::size_t)> local_grant = {};
  /// Optional nonblocking permit across raw admission and backing mutation.
  std::shared_ptr<VmRawBackingWriteGate> raw_write_gate = {};
  /// Copied grant metadata; classification must not retain a backing owner.
  /// It follows the same request_mutex contract as access_admission.
  std::function<LegacyDataRoute(uint64_t, std::size_t, VmAccessKind)> data_route = {};
  /// Prepare one owned candidate chunk. Empty means the candidate must fault.
  /// @details The operation must retain write bytes and the VM effect gate until
  /// its owner event completes or proves revocation. ControlledLocalWrite is
  /// supplied only for writes; Peer may prepare reads or writes.
  std::function<std::unique_ptr<VmDeferredTransfer>(
      LegacyDeferredCandidate, uint64_t, std::size_t, std::span<const std::byte>, bool,
      const std::shared_ptr<VmTransferEffectGate> &, const GpuVmAccess &,
      std::shared_ptr<const LegacyAddressSpace>)>
      prepare_deferred_transfer = {};
};

/// @brief Why a block access ended, once a faulted address is distinguishable
/// from memory that is simply not backed yet.
///
/// @details Sparse backing is legitimate: GPU memory that has never been written
/// reads as zero and must keep doing so. A validated-inaccessible address is not
/// that, and conflating the two is what let an invalid transfer report success.
enum class AccessOutcome : uint8_t {
  Complete, ///< Every byte was serviced (mapped, client, or sparse backing).
  Faulted,  ///< At least one byte resolved to an address that does not exist.
};

/// @brief Why a copy between two GPU addresses ended.
enum class CopyOutcome : uint8_t {
  Complete,    ///< Every byte was copied.
  Unavailable, ///< An endpoint is not resolvable yet; the caller may retry.
  Faulted,     ///< An endpoint does not exist; retrying will never help.
};

/// @brief Progress and policy outcome for one ordinary compatibility transfer.
struct LegacyTransferStep {
  size_t completed_bytes = 0;
  CopyOutcome outcome = CopyOutcome::Faulted;
  bool policy_fault = false;
};

/// @brief AMDGPU address space with VMID-based per-process page table resolution.
///
/// @details Mirrors the GFXHUB's VMID register file. Each process registers its
/// page table via register_process(). A memory access's vmid parameter selects
/// the page table for VA-to-host translation. VMID zero remains the intentional
/// default for host, driver, and test callers. Wave-issued accesses must instead
/// bind the issuing wave's process ID through a wave-scoped memory API, matching
/// real hardware where the VMID travels with each request through the memory
/// hierarchy.
class LegacyAddressSpace {
  class PteCacheSet;
  // Borrowed command-local owner; trivial TLS does not retain the library.
  inline static thread_local std::unique_ptr<PteCacheSet> *scoped_pte_caches_ = nullptr;

public:
  static constexpr uint64_t PAGE_SHIFT = simdojo::SparseMemory::PAGE_SHIFT;
  static constexpr uint64_t PAGE_SIZE = simdojo::SparseMemory::PAGE_SIZE;
  static constexpr uint64_t PAGE_MASK = PAGE_SIZE - 1;

  /// @brief Bound host-command translations to the call instead of the host thread.
  /// @details Worker threads keep their persistent cache outside this scope.
  /// Nested commands restore the previous owner, including during unwinding.
  class ScopedPteCache {
  public:
    ScopedPteCache() : previous_(std::exchange(scoped_pte_caches_, &caches_)) {}
    ~ScopedPteCache() { scoped_pte_caches_ = previous_; }
    ScopedPteCache(const ScopedPteCache &) = delete;
    ScopedPteCache &operator=(const ScopedPteCache &) = delete;

  private:
    // Allocated only when this command translates mapped GPU memory.
    std::unique_ptr<PteCacheSet> caches_;
    // Borrowed enclosing command owner, or null for ordinary worker caching.
    std::unique_ptr<PteCacheSet> *previous_;
  };

  class PageTableRequestGuard {
  public:
    PageTableRequestGuard() = default;
    PageTableRequestGuard(PageTableRequestGuard &&) noexcept = default;
    PageTableRequestGuard &operator=(PageTableRequestGuard &&) noexcept = default;
    PageTableRequestGuard(const PageTableRequestGuard &) = delete;
    PageTableRequestGuard &operator=(const PageTableRequestGuard &) = delete;

    bool owns_lock() const { return lock_.owns_lock(); }
    bool cacheable() const { return owns_lock() && generation_ != nullptr; }
    uint64_t registry_generation() const {
      assert(owns_lock());
      return registry_generation_;
    }
    uint64_t page_table_generation() const {
      assert(cacheable());
      return *generation_;
    }
    void unlock() {
      if (owns_lock()) {
        lock_.unlock();
      }
    }

  private:
    friend class LegacyAddressSpace;

    explicit PageTableRequestGuard(util::DistributedSharedMutex &mutex) : lock_(mutex) {}
    PageTableRequestGuard(util::DistributedSharedMutex &mutex, std::try_to_lock_t)
        : lock_(mutex, std::try_to_lock) {}

    void bind(LegacyPageTable *page_table, util::DistributedSharedMutex *page_table_mutex,
              const uint64_t *generation, uint64_t registry_generation,
              const LegacyPageTableCacheState *policies) {
      page_table_ = page_table;
      page_table_mutex_ = page_table_mutex;
      generation_ = generation;
      registry_generation_ = registry_generation;
      policies_ = policies;
    }

    std::shared_ptr<util::DistributedSharedMutex> mutex_;
    std::shared_lock<util::DistributedSharedMutex> lock_;
    LegacyPageTable *page_table_ = nullptr;
    util::DistributedSharedMutex *page_table_mutex_ = nullptr;
    const uint64_t *generation_ = nullptr;
    uint64_t registry_generation_ = 0;
    const LegacyPageTableCacheState *policies_ = nullptr;
  };

  explicit LegacyAddressSpace(GpuMemory &backing)
      : backing_(&backing), transactions_(backing.transaction_policy()),
        instance_id_(next_instance_id_.fetch_add(1, std::memory_order_relaxed)) {
    rocjitsu::install_host_access_guard();
  }

  uint64_t instance_id() const { return instance_id_; }

  /// @brief Register a process's page table in the VMID table.
  /// @param generation Optional mutation counter used by translation caches.
  ///        Omitting it disables the per-thread fast path for this page table.
  /// @param request_mutex Optional lease that stabilizes batched page-table
  ///        lookups. Omitting it disables cross-chunk MTYPE reuse.
  /// @param page_table_cache_state Copied-policy admissions; requires request_mutex.
  /// @param emit_error Destination for failure diagnostics.
  /// @returns Failure with a diagnostic if a policy cache has no shared request mutex.
  /// A failed registration leaves any existing VMID registration unchanged.
  util::Result
  register_process(uint32_t pid, LegacyPageTable *pt, util::DistributedSharedMutex *mu,
                   const uint64_t *generation = nullptr,
                   std::shared_ptr<util::DistributedSharedMutex> request_mutex = {},
                   std::shared_ptr<LegacyPageTableCacheState> page_table_cache_state = {},
                   util::DiagnosticEmitter emit_error = {}) {
    if (page_table_cache_state && !request_mutex) {
      return emit_error.emit() << "cached page-table policies require a shared request mutex";
    }
    util::Logger::cp("VMID_REG pid=", pid, " mem=0x", std::hex, reinterpret_cast<uintptr_t>(this),
                     std::dec, " pt_size=", pt->size());
    update_vmid_registration(pid, [&](auto) {
      vmid_table_[pid] = {
          .page_table = pt,
          .mutex = mu,
          .client_pid = 0,
          .client_mem_fd = {},
          .generation = generation,
          .request_mutex = std::move(request_mutex),
          .page_table_cache_state = std::move(page_table_cache_state),
          .passthrough = false,
          .fault_reporter = nullptr,
      };
      return true;
    });
    return util::Result::success();
  }

  /// @brief Lock the expected request mutex and revalidate its registration.
  /// @pre Its owner must outlive the returned guard.
  PageTableRequestGuard borrow_page_table_request(uint32_t vmid,
                                                  util::DistributedSharedMutex &expected,
                                                  bool try_only = false) const {
    if (vmid == 0) {
      return {};
    }
    auto guard = try_only ? PageTableRequestGuard(expected, std::try_to_lock)
                          : PageTableRequestGuard(expected);
    if (!guard.owns_lock()) {
      return {};
    }
    std::shared_lock lock(vmid_mutex_);
    auto it = vmid_table_.find(vmid);
    if (it == vmid_table_.end() || it->second.request_mutex.get() != &expected) {
      return {};
    }
    guard.bind(it->second.page_table, it->second.mutex, it->second.generation,
               vmid_registry_generation_, it->second.page_table_cache_state.get());
    return guard;
  }

  /// @brief Stabilize a registered process's page table for one MTYPE lookup.
  /// @details Page-table mutations take the exclusive side of this lease before
  /// the ordinary page-table lock. Callers must release the lease before a
  /// backing-memory access, whose allocator metadata query may reenter KFD.
  PageTableRequestGuard acquire_page_table_request(
      uint32_t vmid, const std::shared_ptr<util::DistributedSharedMutex> &expected = {}) const {
    if (vmid == 0) {
      return {};
    }
    if (expected) {
      auto guard = borrow_page_table_request(vmid, *expected);
      if (guard.owns_lock()) {
        guard.mutex_ = expected;
      }
      return guard;
    }
    while (true) {
      std::shared_ptr<util::DistributedSharedMutex> request_mutex;
      {
        std::shared_lock lock(vmid_mutex_);
        auto it = vmid_table_.find(vmid);
        if (it == vmid_table_.end() || !it->second.request_mutex) {
          return {};
        }
        request_mutex = it->second.request_mutex;
      }

      auto guard = borrow_page_table_request(vmid, *request_mutex);
      if (guard.owns_lock()) {
        guard.mutex_ = std::move(request_mutex);
        return guard;
      }
    }
  }

  /// @brief Reacquire a previously discovered request lease and revalidate its
  /// VMID binding.
  /// @details The cached mutex avoids the initial VMID-table lookup on the hot
  /// path. The binding is still checked after locking because replacement can
  /// install a different page table while the lease is released.
  bool reacquire_page_table_request(uint32_t vmid, PageTableRequestGuard &guard) const {
    if (vmid == 0) {
      return false;
    }
    if (guard.mutex_) {
      guard.lock_.lock();
      std::shared_lock lock(vmid_mutex_);
      auto it = vmid_table_.find(vmid);
      if (it != vmid_table_.end() && it->second.request_mutex == guard.mutex_) {
        guard.bind(it->second.page_table, it->second.mutex, it->second.generation,
                   vmid_registry_generation_, it->second.page_table_cache_state.get());
        return true;
      }
      guard.lock_.unlock();
      guard = {};
    }
    guard = acquire_page_table_request(vmid);
    return guard.owns_lock();
  }

  /// @brief Unregister a process from the VMID table.
  void unregister_process(uint32_t pid) {
    util::Logger::cp("VMID_UNREG pid=", pid, " mem=0x", std::hex, reinterpret_cast<uintptr_t>(this),
                     std::dec);
    update_vmid_registration(pid, [&](auto it) {
      if (it == vmid_table_.end()) {
        return false;
      }
      vmid_table_.erase(it);
      return true;
    });
  }

  void set_process_client_pid(uint32_t pid, pid_t client_pid) {
    std::unique_lock lk(vmid_mutex_);
    auto it = vmid_table_.find(pid);
    if (it != vmid_table_.end()) {
      it->second.client_pid = client_pid;
    }
  }

  void set_process_mem_fd(uint32_t pid, int mem_fd) {
    std::unique_lock lk(vmid_mutex_);
    auto it = vmid_table_.find(pid);
    if (it == vmid_table_.end()) {
      return;
    }
    const int duplicate = mem_fd >= 0 ? ::fcntl(mem_fd, F_DUPFD_CLOEXEC, 0) : -1;
    it->second.client_mem_fd.reset(duplicate);
  }

  /// @brief Observes whether any access faulted while it is alive.
  /// @details Thread-local because an access is serviced on the thread that
  /// issued it, and because threading an out-parameter through every accessor
  /// would put the reporting concern in signatures with no use for it. Callers
  /// that must tell "not resolvable yet" from "will never resolve" -- the SDMA
  /// control addresses, which otherwise retry a permanent fault forever -- wrap
  /// the access in one of these.
  class FaultScope {
  public:
    FaultScope() : start_(thread_faults_.identity_faults) {}
    [[nodiscard]] bool observed() const { return thread_faults_.identity_faults != start_; }

  private:
    uint64_t start_;
  };

  /// @brief Enable passthrough for unmapped addresses (local/user-mode only).
  /// @details When true, addresses not found in the page table are treated as
  /// host pointers (GPU VA == host VA). This mirrors QEMU user-mode's identity
  /// mapping and is only valid when simulator and target share an address space.
  void set_process_passthrough(uint32_t vmid, bool passthrough) {
    std::unique_lock lock(vmid_mutex_);
    auto entry = vmid_table_.find(vmid);
    if (entry != vmid_table_.end()) {
      entry->second.passthrough = passthrough;
    }
  }

  /// @brief Route detected memory violations to @p reporter.
  /// @details Stored as a plain pointer load so the translation path pays
  /// nothing for it. The reporter must outlive every access; the driver owns it
  /// and clears it before teardown.
  void set_process_fault_reporter(uint32_t vmid, MemoryFaultReporter *reporter) {
    std::unique_lock lock(vmid_mutex_);
    auto entry = vmid_table_.find(vmid);
    if (entry != vmid_table_.end()) {
      entry->second.fault_reporter = reporter;
    }
  }

  /// @brief Publish a terminal VM-layer fault through the legacy driver seam.
  /// @details Used when the VM rejects a range before the compatibility
  /// backing is entered. Delivery follows the same deferred lock-order-safe
  /// path as faults detected by ordinary LegacyAddressSpace accesses.
  void report_vm_fault(uint32_t vmid, uint64_t addr,
                       MemoryFaultCause cause = MemoryFaultCause::NotPresent) const;

  /// @brief Return whether the page containing an address has a known mapping.
  /// @details Unlike resolve_host_ptr(), this deliberately ignores the current
  /// host accessibility of the requested byte. Callers use it to distinguish a
  /// known mapping whose live extent is clipped from a page that may not have
  /// been installed yet.
  ///
  /// This and its siblings (has_range_mapping(), is_mapped(),
  /// is_range_mapped(), is_fetchable()) therefore still answer true for a
  /// passthrough address whose host page with_page_mapping() would reject, so a
  /// gate here can admit an access that then resolves to nothing. That is
  /// deliberate: these predicates screen whole SDMA ranges, and validating them
  /// would cost one syscall per page across transfers measured in megabytes.
  /// The accesses themselves are validated, which is what stops the host being
  /// corrupted; reconciling the gates needs a mechanism that does not scale with
  /// range size. For allocation probes, has_host_backing() instead checks live
  /// extents without reporting faults; its argument order matches resolve_host_ptr().
  bool has_page_mapping(uint64_t addr, uint32_t vmid = 0) const {
    if (vmid == 0) {
      return passthrough_for_vmid(vmid) && addr < kUserSpaceLimit && addr != 0;
    }

    std::shared_lock vmid_lock(vmid_mutex_);
    auto vmid_entry = vmid_table_.find(vmid);
    if (vmid_entry == vmid_table_.end()) {
      return false;
    }

    auto &entry = vmid_entry->second;
    std::shared_lock page_table_lock(*entry.mutex);
    if (entry.page_table->contains(addr >> PAGE_SHIFT)) {
      return true;
    }
    return entry.passthrough && addr < kUserSpaceLimit && addr != 0;
  }

  /// @brief Return whether every page touched by an address range is known.
  /// @details This checks page-table presence rather than live host extents, so
  /// callers can retry a not-yet-installed range while still allowing a mapped
  /// page's deliberately clipped extent to produce bounded partial accesses.
  bool has_range_mapping(uint64_t addr, size_t size, uint32_t vmid = 0) const {
    return every_page(addr, size,
                      [&](uint64_t page_addr) { return has_page_mapping(page_addr, vmid); });
  }

  /// @brief Resolve a GPU VA range to its first borrowed host byte.
  /// @details The returned pointer is only valid while page-table remapping and
  /// process teardown are quiesced. Normal memory operations use an internal
  /// callback that keeps the page-table shared lock held through the copy.
  uint8_t *resolve_host_ptr(uint64_t addr, uint32_t vmid = 0, size_t size = 1) const {
    if (size == 0 || size - 1 > std::numeric_limits<uint64_t>::max() - addr) {
      return nullptr;
    }
    uint8_t *first_host_ptr = nullptr;
    bool contiguous = true;
    for_each_page_chunk(addr, size, [&](uint64_t ea, size_t offset, size_t chunk) {
      if (!contiguous) {
        return;
      }
      auto *host_ptr = translate(ea, vmid, chunk);
      if (!host_ptr || (first_host_ptr && host_ptr != first_host_ptr + offset)) {
        contiguous = false;
        return;
      }
      if (!first_host_ptr) {
        first_host_ptr = host_ptr;
      }
    });
    return contiguous ? first_host_ptr : nullptr;
  }

  /// @brief Check for host backing without reporting an absent range as a GPU fault.
  /// @details Allocation probes must accept valid local identity mappings as well
  /// as translated pages. The pages need not be contiguous in host memory. This
  /// is only a snapshot; actual accesses still validate and report failures.
  bool has_host_backing(uint64_t addr, uint32_t vmid, size_t size) const {
    if (size == 0 || size - 1 > std::numeric_limits<uint64_t>::max() - addr) {
      return false;
    }
    return for_each_page_chunk_until(addr, size, [&](uint64_t ea, size_t, size_t chunk) {
      return with_page_mapping(ea, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage page) {
        const size_t page_offset = ea & PAGE_MASK;
        if (pte) {
          return for_each_mapped_span(*pte, page_offset, chunk,
                                      [](size_t, uint8_t *, size_t, const LegacyHostExtent &) {}) ==
                 chunk;
        }
        return ea < kUserSpaceLimit && chunk <= kUserSpaceLimit - ea &&
               page.read_valid_pointer(page_offset, chunk) != nullptr;
      });
    });
  }

  /// @brief Check every byte of a mapped host extent for readable protection.
  /// @details Peer effect admission uses this before cache maintenance. Unlike
  /// has_host_backing(), a PROT_NONE application extent cannot pass this probe.
  bool has_readable_host_backing(uint64_t addr, uint32_t vmid, size_t size) const {
    if (size == 0 || size - 1 > std::numeric_limits<uint64_t>::max() - addr) {
      return false;
    }
    return for_each_page_chunk_until(addr, size, [&](uint64_t ea, size_t, size_t chunk) {
      return with_page_mapping(ea, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage) {
        if (!pte) {
          return false;
        }
        struct Span {
          size_t value_offset = 0;
          uint8_t *host_ptr = nullptr;
          size_t size = 0;
          const LegacyHostExtent *extent = nullptr;
        };
        std::vector<Span> spans;
        const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
        const size_t mapped_bytes =
            for_each_mapped_span(*pte, ea & PAGE_MASK, chunk,
                                 [&](size_t value_offset, uint8_t *host_ptr, size_t span_size,
                                     const LegacyHostExtent &extent) {
                                   spans.push_back({value_offset, host_ptr, span_size, &extent});
                                 });
        if (mapped_bytes != chunk) {
          return false;
        }
        std::ranges::sort(spans, {}, &Span::value_offset);
        size_t covered = 0;
        for (const Span &span : spans) {
          if (span.value_offset != covered ||
              addressable_prefix(span.host_ptr, span.size) != span.size) {
            return false;
          }
          if (span.extent->owner != LegacyHostExtentOwner::Driver &&
              span.extent->owner != LegacyHostExtentOwner::DriverSealedRam) {
            const PageWritability protection = host_range_writability(span.host_ptr, span.size);
            if (protection != PageWritability::Writable &&
                protection != PageWritability::ReadOnly) {
              return false;
            }
          }
          covered += span.size;
        }
        return covered == chunk;
      });
    });
  }

  /// @brief Check that every host-backed byte in a range may be modified.
  /// @details This is the non-mutating counterpart of the strict write and
  /// atomic paths. It observes the same sub-page extent boundaries and host
  /// protections, but does not report a GPU fault when used for provisioning.
  bool has_writable_host_backing(uint64_t addr, uint32_t vmid, size_t size) const {
    if (size == 0 || size - 1 > std::numeric_limits<uint64_t>::max() - addr) {
      return false;
    }
    return for_each_page_chunk_until(addr, size, [&](uint64_t ea, size_t, size_t chunk) {
      return with_page_mapping(ea, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage page) {
        const size_t page_offset = ea & PAGE_MASK;
        const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
        if (pte) {
          struct Span {
            size_t value_offset = 0;
            uint8_t *host_ptr = nullptr;
            size_t size = 0;
            const LegacyHostExtent *extent = nullptr;
          };
          std::vector<Span> spans;
          const size_t mapped_bytes =
              for_each_mapped_span(*pte, page_offset, chunk,
                                   [&](size_t value_offset, uint8_t *host_ptr, size_t span_size,
                                       const LegacyHostExtent &extent) {
                                     spans.push_back({value_offset, host_ptr, span_size, &extent});
                                   });
          if (mapped_bytes != chunk) {
            return false;
          }
          std::ranges::sort(spans, {}, &Span::value_offset);
          size_t covered = 0;
          for (const Span &span : spans) {
            if (span.value_offset != covered) {
              return false;
            }
            MemoryFaultCause cause = MemoryFaultCause::NotPresent;
            if (!extent_is_writable(*span.extent, span.host_ptr, span.size, cause)) {
              return false;
            }
            covered += span.size;
          }
          return covered == chunk;
        }
        if (ea >= kUserSpaceLimit || chunk > kUserSpaceLimit - ea) {
          return false;
        }
        uint8_t *target = page.read_valid_pointer(page_offset, chunk);
        return target != nullptr &&
               host_range_writability(target, chunk) == PageWritability::Writable;
      });
    });
  }

  /// Check an ordinary local VRAM instruction against one stable page table.
  /// Complex extents fall back to the general per-span translation path.
  bool local_ingress_mapped(std::span<const MemoryIngressSpan> spans, uint64_t begin, uint64_t end,
                            uint32_t vmid,
                            const std::shared_ptr<util::DistributedSharedMutex> &expected,
                            const std::shared_ptr<LegacyPageTableCacheState> &policies) const;

  /// @brief Return whether a GPU VA has a VMID page-table mapping.
  bool is_mapped(uint64_t addr, uint32_t vmid = 0) const {
    if (vmid == 0) {
      return passthrough_for_vmid(vmid);
    }
    std::shared_lock lk(vmid_mutex_);
    auto it = vmid_table_.find(vmid);
    if (it == vmid_table_.end()) {
      return false;
    }
    auto &entry = it->second;
    std::shared_lock pt_lk(*entry.mutex);
    return entry.page_table->contains(addr >> PAGE_SHIFT);
  }

  /// @brief Return whether every page touched by a range has a VMID mapping.
  /// @details The range-aware form of is_mapped(), with the same deliberate
  /// strictness: passthrough is ignored for vmid != 0. Use this rather than
  /// is_mapped() on a base address when the access is wider than a byte -- an
  /// access starting near the end of a mapped page can still run off it.
  /// A zero size, or a range that wraps the address space, is not mapped.
  bool is_range_mapped(uint64_t addr, size_t size, uint32_t vmid = 0) const {
    return every_page(addr, size, [&](uint64_t page_addr) { return is_mapped(page_addr, vmid); });
  }

  /// @brief Look up PTE MTYPE for a GPU VA in the given VMID's page table.
  /// @details This reads only the page-wide policy. It deliberately avoids the
  /// host-extent copy, addressability checks, and external allocator queries
  /// needed by accesses that expose backing storage.
  Mtype pte_mtype(uint64_t addr, uint32_t vmid = 0) const {
    if (vmid == 0) {
      return Mtype::RW;
    }
    std::shared_lock vmid_lock(vmid_mutex_);
    auto vmid_entry = vmid_table_.find(vmid);
    if (vmid_entry == vmid_table_.end()) {
      return Mtype::RW;
    }
    std::shared_lock page_table_lock(*vmid_entry->second.mutex);
    auto pte = vmid_entry->second.page_table->find(addr >> PAGE_SHIFT);
    return pte != vmid_entry->second.page_table->end() ? pte->second.mtype : Mtype::RW;
  }

  struct TranslationPolicy {
    std::size_t contiguous_bytes;
    Mtype mtype = Mtype::RW;
  };

  /// @brief Read one compatibility translation's extent bound and page policy.
  /// @details A sub-page KFD mapping must be exposed as a separate translation
  /// span so GpuVm can report the exact prefix completed before a later gap or
  /// inaccessible extent faults. Unknown and passthrough mappings retain the
  /// ordinary page boundary; the backing access performs their live check.
  TranslationPolicy translation_policy(uint64_t addr, uint32_t vmid = 0) const {
    const std::size_t page_offset = addr & PAGE_MASK;
    const std::size_t page_bytes = PAGE_SIZE - page_offset;
    TranslationPolicy policy{.contiguous_bytes = page_bytes};
    const bool resolved =
        with_page_mapping(addr, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage) {
          if (pte != nullptr) {
            policy = mapped_translation_policy(addr, *pte);
          }
          return true;
        });
    // A PTE without a host extent still contributes page policy. Ordinary
    // mapped accesses obtain both fields under the same page-table lease.
    if (!resolved) {
      policy.mtype = pte_mtype(addr, vmid);
    }
    return policy;
  }

  /// @brief Look up PTE MTYPE through an already validated request lease.
  Mtype pte_mtype(uint64_t addr, const PageTableRequestGuard &guard,
                  VmMtypeSnapshot *policy = nullptr,
                  const LegacyPageTableCacheState *policies = nullptr) const {
    assert(guard.owns_lock());
    assert(guard.page_table_ != nullptr && guard.page_table_mutex_ != nullptr);
    std::shared_lock page_table_lock(*guard.page_table_mutex_);
    auto pte = guard.page_table_->find(addr >> PAGE_SHIFT);
    const Mtype mtype = pte != guard.page_table_->end() ? pte->second.mtype : Mtype::RW;
    if (policy) {
      const auto *extent = pte != guard.page_table_->end() && pte->second.host_extents.size() == 1
                               ? &pte->second.host_extents.front()
                               : nullptr;
      policy->may_batch_private_ram =
          extent && extent->owner == LegacyHostExtentOwner::DriverSealedRam;
      policy->may_batch_private_uc = policy->may_batch_private_ram && mtype == Mtype::UC;
      policy->read_mapping_generation = 0;
      // Match the full-page coverage test in local_ingress_mapped(). The
      // compact field fits in the policy slot's padding. Larger generations
      // and sanitized mappings continue to use the ordinary probe.
      if (!kCheckAsanBacking && policies && policies == guard.policies_ && extent &&
          backs_full_page(*extent)) {
        const uint64_t generation = policies->generation();
        if (generation <= UINT32_MAX) {
          policy->read_mapping_generation = static_cast<uint32_t>(generation);
        }
      }
    }
    return mtype;
  }

  /// @brief Try a small mapped copy without fault publication or partial stores.
  /// @details Restrict the operation to one host extent and one host page.
  /// The mapping lease pins sealed driver RAM, which can copy directly. Other
  /// mappings keep guarded writes and staged reads: a write to one host page
  /// faults on its first store, and a refused read leaves its destination intact.
  bool try_copy_contiguous(uint64_t addr, void *bytes, size_t size, uint32_t vmid, bool into_memory,
                           const VmLocalGrantView *grant = nullptr) const {
    if (size == 0 || size > GpuVmAccess::kMaxContiguousBytes ||
        size > PAGE_SIZE - (addr & PAGE_MASK)) {
      return false;
    }
    return with_page_mapping(addr, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage) {
      if (!pte) {
        return false;
      }
      const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
      const LegacyHostExtent *extent = contiguous_extent(*pte, addr, size);
      // Grant publication can change while waiting for the mapping lease.
      if (!extent || (grant && !grant->covers(addr, size))) {
        return false;
      }
      uint8_t *host = extent->host_ptr + ((addr & PAGE_MASK) - extent->gpu_page_offset);
      std::array<uint8_t, GpuVmAccess::kMaxContiguousBytes> staging;
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
      void *host_page = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(host) &
                                                 ~static_cast<uintptr_t>(PAGE_MASK));
      __tsan_acquire(host_page);
#endif
      const bool copied = extent->owner == LegacyHostExtentOwner::DriverSealedRam
                              ? copy_backing_bytes<false>(addr, host, bytes, size, into_memory)
                              : copy_backing_bytes(addr, host, into_memory ? bytes : staging.data(),
                                                   size, into_memory);
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
      __tsan_release(host_page);
#endif
      if (copied && !into_memory && extent->owner != LegacyHostExtentOwner::DriverSealedRam) {
        std::memcpy(bytes, staging.data(), size);
      }
      return copied;
    });
  }

  // Pin the table and backing across a bounded run of complete read spans.
  size_t try_read_strided(const VmStridedRead &read, std::span<std::byte> dst, uint32_t vmid,
                          const std::shared_ptr<util::DistributedSharedMutex> &expected,
                          const VmLocalGrantView &grant) const;

  /// Ordered private stores with one live admission and no effects on refusal.
  /// The binding must retain expected beyond its enclosing VM-state lock.
  bool
  try_write_private_dwords(std::span<const VmRamDwordStore> stores, uint32_t vmid,
                           Mtype instruction_mtype, Mtype expected_mtype,
                           const std::shared_ptr<util::DistributedSharedMutex> &expected) const {
    if (!expected || stores.size() < 2 || stores.size() > VmRamDwordStore::kMaxBatch) {
      return false;
    }
    const uint64_t page = stores.front().address >> PAGE_SHIFT;
    for (const auto &[address, source] : stores) {
      if (!source || (address & 3) || (address >> PAGE_SHIFT) != page) {
        return false;
      }
    }
    // A request writer may need L2 maintenance. This optional store runs
    // under L2 locks and must decline before any effect if it would wait.
    auto request = borrow_page_table_request(vmid, *expected, /*try_only=*/true);
    if (!request.owns_lock()) {
      return false;
    }
    std::shared_lock page_table_lock(*request.page_table_mutex_);
    const auto it = request.page_table_->find(stores.front().address >> PAGE_SHIFT);
    if (it == request.page_table_->end() || it->second.host_extents.size() != 1 ||
        effective_mtype(instruction_mtype, it->second.mtype) != expected_mtype) {
      return false;
    }
    const auto &extent = it->second.host_extents.front();
    if (extent.owner != LegacyHostExtentOwner::DriverSealedRam || !extent.host_ptr) {
      return false;
    }
    const uintptr_t host = reinterpret_cast<uintptr_t>(extent.host_ptr);
    if (extent.host_backed_bytes > UINTPTR_MAX - host) {
      return false;
    }
    uintptr_t first = UINTPTR_MAX, last = 0;
    for (const auto &[address, source] : stores) {
      const size_t page_offset = address & PAGE_MASK;
      if (page_offset < extent.gpu_page_offset) {
        return false;
      }
      const size_t offset = page_offset - extent.gpu_page_offset;
      if (offset > extent.host_backed_bytes ||
          sizeof(uint32_t) > extent.host_backed_bytes - offset) {
        return false;
      }
      first = std::min(first, host + offset);
      last = std::max(last, host + offset + sizeof(uint32_t));
    }
    // Keep subsequent cache copies equivalent too: a store must not change a
    // source word that a later descriptor or cache update still needs to read.
    for (const auto &store : stores) {
      const uintptr_t source = reinterpret_cast<uintptr_t>(store.source);
      if (source > UINTPTR_MAX - sizeof(uint32_t) ||
          (source < last && first < source + sizeof(uint32_t))) {
        return false;
      }
    }
    const auto mapping = rocjitsu::host_mapping_lock().lock_shared();
    for (const auto &[address, source] : stores) {
      copy_backing_bytes<false>(address,
                                extent.host_ptr + (address & PAGE_MASK) - extent.gpu_page_offset,
                                const_cast<uint8_t *>(source), sizeof(uint32_t), true);
    }
    return true;
  }

  /// Read ordinary UC dwords in order under one copied PTE and mapping lease.
  [[nodiscard]] VmAccessOutcome
  try_read_local_uc_words(uint64_t address, std::span<uint32_t> dst, uint32_t vmid,
                          Mtype instruction_mtype, const VmLocalGrantView &grant,
                          const std::function<void(uint64_t)> &count_word) const;

  /// @brief Copy private UC RAM under one live admission without allocation.
  /// Exactly one extent is required: adjacent or overlapping extents can change
  /// original dword fault boundaries even when their host bytes are contiguous.
  /// The binding must retain expected beyond its enclosing VM-state lock.
  bool try_read_uncached_ram(uint64_t addr, std::span<std::byte> dst, uint32_t vmid,
                             const std::shared_ptr<util::DistributedSharedMutex> &expected) const {
    if (!expected || (addr & 3) || dst.empty() || (dst.size() & 3) ||
        dst.size() > PAGE_SIZE - (addr & PAGE_MASK)) {
      return false;
    }
    // As for private stores, never wait for a request writer under L2.
    auto request = borrow_page_table_request(vmid, *expected, /*try_only=*/true);
    if (!request.owns_lock()) {
      return false;
    }
    std::shared_lock page_table_lock(*request.page_table_mutex_);
    auto it = request.page_table_->find(addr >> PAGE_SHIFT);
    if (it == request.page_table_->end() || it->second.mtype != Mtype::UC ||
        it->second.host_extents.size() != 1) {
      return false;
    }
    const size_t offset = addr & PAGE_MASK;
    const auto *extent = host_extent_at(it->second, offset);
    if (!extent || !extent->host_ptr || extent->owner != LegacyHostExtentOwner::DriverSealedRam ||
        dst.size() > extent->host_backed_bytes - (offset - extent->gpu_page_offset)) {
      return false;
    }
    const auto *source = extent->host_ptr + offset - extent->gpu_page_offset;
    const uintptr_t source_begin = reinterpret_cast<uintptr_t>(source);
    const uintptr_t destination_begin = reinterpret_cast<uintptr_t>(dst.data());
    if (source_begin > UINTPTR_MAX - dst.size() || destination_begin > UINTPTR_MAX - dst.size() ||
        (source_begin < destination_begin + dst.size() &&
         destination_begin < source_begin + dst.size())) {
      return false;
    }
    const auto mapping = rocjitsu::host_mapping_lock().lock_shared();
    return copy_backing_bytes<false>(addr, const_cast<uint8_t *>(source), dst.data(), dst.size(),
                                     false);
  }

  uint32_t fetch32(uint64_t addr, uint32_t vmid = 0) const { return read32(addr, vmid); }

  bool is_fetchable(uint64_t addr, uint32_t vmid = 0) const {
    if (is_mapped(addr, vmid) || backing_->has_page(addr)) {
      return true;
    }
    uint8_t byte = 0;
    if (util::UniqueHandle mem_fd = duplicate_client_mem_fd(vmid); mem_fd.get() >= 0) {
      return pread(mem_fd.get(), &byte, sizeof(byte), static_cast<off_t>(addr)) == sizeof(byte);
    }
    pid_t pid = client_pid_for_vmid(vmid);
    if (pid <= 0) {
      return false;
    }
    iovec local{&byte, sizeof(byte)};
    iovec remote{reinterpret_cast<void *>(addr), sizeof(byte)};
    return process_vm_readv(pid, &local, 1, &remote, 1, 0) == sizeof(byte);
  }

  /// @brief Read a contiguous range from simulated GPU memory.
  /// @details Handles each page through mapped host memory, client memory, or
  /// sparse backing memory. Every path resolves a whole page chunk at a time,
  /// so a read costs one page-table walk and one page-stripe lock per page it
  /// touches rather than one per byte -- which is what makes this cheap enough
  /// for the I$ to fill a line through. A mapped access clipped by a host
  /// extent remains zero-filled and emits a VM diagnostic so a future
  /// strict-fault mode can reuse the same boundary detection.
  AccessOutcome read_block(uint64_t addr, std::span<uint8_t> dst, uint32_t vmid = 0) const {
    const FaultDispatch fault_dispatch(*this);
    if (!range_within_address_space(addr, dst.size())) {
      note_rejected_identity_access(addr, vmid);
      std::ranges::fill(dst, uint8_t{0});
      return AccessOutcome::Faulted;
    }
    size_t stopped_at = dst.size();
    const bool completed =
        for_each_page_chunk_until(addr, dst.size(), [&](uint64_t ea, size_t offset, size_t chunk) {
          const FaultScope chunk_faults;
          auto out = dst.subspan(offset, chunk);
          if (read_mapped(ea, out.data(), chunk, vmid)) {
            return true;
          }
          // A refused read has already zero-filled its own chunk. Substituting
          // sparse storage for it would hand back invented bytes as if they
          // were the address's contents, and reading on past the fault would
          // do the same for every page behind it.
          if (chunk_faults.observed()) {
            stopped_at = offset + chunk;
            return false;
          }
          // A registered client owns this address space, so its answer is the
          // only answer: substituting sparse storage for a transfer the kernel
          // refused hands back fabricated zeroes as if they were the address's
          // contents. Sparse remains the backing for GPU memory never written,
          // which is what an address with no client behind it is.
          if (vmid > 0 && has_client_backing(vmid)) {
            if (read_client_memory(ea, out.data(), chunk, vmid)) {
              return true;
            }
            note_rejected_identity_access(ea, vmid);
            stopped_at = offset;
            return false;
          }
          // The chunk is within one page, so this is a single sparse-page lock.
          backing_->read_block(ea, out);
          return true;
        });
    if (completed) {
      return AccessOutcome::Complete;
    }
    // The caller may ignore the outcome, so the bytes past the fault must still
    // be the documented zero rather than whatever it handed in.
    std::ranges::fill(dst.subspan(stopped_at), uint8_t{0});
    return AccessOutcome::Faulted;
  }

  /// @brief Read a span, refusing to return anything less than all of it.
  ///
  /// @details read_block() is deliberately forgiving: bytes with no backing
  /// read as zero, because unwritten GPU memory legitimately reads as zero. A
  /// caller that is reading a *record* rather than data cannot use that. A
  /// signal's event id fabricated from a clipped extent is not a harmless zero:
  /// it either suppresses the wakeup its owner is parked on or names a
  /// different event entirely. Page-table entries carry sub-page and disjoint
  /// extents by design, so a record can straddle the end of its backing.
  [[nodiscard]] AccessOutcome read_block_exact(uint64_t addr, std::span<uint8_t> dst,
                                               uint32_t vmid = 0) const {
    const FaultDispatch fault_dispatch(*this);
    const uint64_t clipped_before = thread_faults_.clipped_accesses;
    const AccessOutcome outcome = read_block(addr, dst, vmid);
    if (outcome == AccessOutcome::Faulted || thread_faults_.clipped_accesses == clipped_before) {
      return outcome;
    }
    note_rejected_identity_access(addr, vmid);
    std::ranges::fill(dst, uint8_t{0});
    return AccessOutcome::Faulted;
  }

  /// @brief Write a contiguous range to simulated GPU memory.
  /// @details Handles each page through mapped host memory, client memory, or
  /// sparse backing memory. A mapped access clipped by a host extent is dropped
  /// for the missing bytes and emits a VM diagnostic.
  AccessOutcome write_block(uint64_t addr, std::span<const uint8_t> src, uint32_t vmid = 0) {
    const FaultDispatch fault_dispatch(*this);
    if (!range_within_address_space(addr, src.size())) {
      note_rejected_identity_access(addr, vmid);
      return AccessOutcome::Faulted;
    }
    const bool completed =
        for_each_page_chunk_until(addr, src.size(), [&](uint64_t ea, size_t offset, size_t chunk) {
          const FaultScope chunk_faults;
          auto in = src.subspan(offset, chunk);
          if (write_mapped(ea, in.data(), chunk, vmid)) {
            return true;
          }
          // A refusal is not "nothing is mapped here, try elsewhere": the
          // address exists and may not be written. Falling through to the
          // client or to sparse would report a successful write of bytes
          // nobody can see, and continuing the walk would modify pages past
          // the one the engine should have stopped on.
          if (chunk_faults.observed()) {
            return false;
          }
          // As in read_block(): a client-owned address that the kernel refused
          // is a fault, not an invitation to write somewhere the client will
          // never look.
          if (vmid > 0 && has_client_backing(vmid)) {
            if (write_client_memory(ea, in.data(), chunk, vmid)) {
              return true;
            }
            note_rejected_identity_access(ea, vmid, MemoryFaultCause::Indeterminate);
            return false;
          }
          if (chunk_faults.observed()) {
            return false;
          }
          for (size_t i = 0; i < chunk; ++i) {
            backing_->write8(ea + i, in[i]);
          }
          return true;
        });
    return completed ? AccessOutcome::Complete : AccessOutcome::Faulted;
  }

  /// @brief Read only from backing owned by this address space.
  /// @details This is the typed compatibility-backend entry point for GpuVm.
  /// Unlike read_block(), it never substitutes sparse storage for an address
  /// that has no mapping yet. The destination is updated only after the whole
  /// request succeeds; clipped mappings and inaccessible host storage fail the
  /// request without exposing a partial read.
  [[nodiscard]] CopyOutcome read_block_strict(uint64_t addr, std::span<uint8_t> dst,
                                              uint32_t vmid = 0) const {
    const FaultDispatch fault_dispatch(*this);
    const FaultScope faults;
    if (!range_within_address_space(addr, dst.size())) {
      note_rejected_identity_access(addr, vmid);
      return CopyOutcome::Faulted;
    }

    std::vector<uint8_t> staged(dst.size());
    CopyOutcome outcome = CopyOutcome::Complete;
    const bool completed =
        for_each_page_chunk_until(addr, dst.size(), [&](uint64_t ea, size_t offset, size_t chunk) {
          auto out = std::span(staged).subspan(offset, chunk);
          if (copy_from_mapped(ea, out.data(), chunk, vmid)) {
            return true;
          }
          outcome = finish_strict_copy(ea, out.data(), chunk, vmid,
                                       /*into_memory=*/false, faults);
          return outcome == CopyOutcome::Complete;
        });
    if (!completed) {
      return outcome;
    }
    std::ranges::copy(staged, dst.begin());
    return CopyOutcome::Complete;
  }

  /// @brief Write only to backing owned by this address space.
  /// @details This is the write counterpart to read_block_strict(). It avoids
  /// sparse fallback and validates every host span in a page-bounded request
  /// before storing any byte, so a clipped mapping cannot report success after
  /// publishing only a prefix.
  [[nodiscard]] CopyOutcome write_block_strict(uint64_t addr, std::span<const uint8_t> src,
                                               uint32_t vmid = 0) {
    const FaultDispatch fault_dispatch(*this);
    const FaultScope faults;
    if (!range_within_address_space(addr, src.size())) {
      note_rejected_identity_access(addr, vmid);
      return CopyOutcome::Faulted;
    }

    CopyOutcome outcome = CopyOutcome::Complete;
    const bool completed =
        for_each_page_chunk_until(addr, src.size(), [&](uint64_t ea, size_t offset, size_t chunk) {
          auto in = src.subspan(offset, chunk);
          if (copy_to_mapped(ea, in.data(), chunk, vmid)) {
            return true;
          }
          outcome = finish_strict_copy(ea, const_cast<uint8_t *>(in.data()), chunk, vmid,
                                       /*into_memory=*/true, faults);
          return outcome == CopyOutcome::Complete;
        });
    return completed ? CopyOutcome::Complete : outcome;
  }

  /// @brief Translate policy and read the next page span under one admission.
  [[nodiscard]] LegacyTransferStep read_step(uint64_t addr, std::span<uint8_t> remaining,
                                             uint32_t vmid = 0) const {
    return transfer_step<false>(addr, remaining.data(), remaining.size(), vmid);
  }

  /// @brief Translate policy and write the next page span under one admission.
  [[nodiscard]] LegacyTransferStep write_step(uint64_t addr, std::span<const uint8_t> remaining,
                                              uint32_t vmid = 0) const {
    return transfer_step<true>(addr, const_cast<uint8_t *>(remaining.data()), remaining.size(),
                               vmid);
  }

  /// @brief Perform an atomic read-modify-write on resolved backing storage.
  /// @details Storage classification and the page-table shared lock remain
  /// stable through the callback. Mapped aliases rendezvous on a process-wide
  /// host-address stripe; unmapped sparse/client accesses use an address-space
  /// stripe instead. An access whose range is not wholly backed is refused, not
  /// clipped: the callback sees zeroes, no byte of the target is modified, and
  /// the refusal is raised as a fault so a caller that publishes on completion
  /// does not publish a torn value.
  /// @param addr GPU virtual address of the target.
  /// @param size Access size in bytes (4 or 8).
  /// @param fn Callback invoked with a pointer to the target bytes.
  /// @param vmid Process VMID used for address translation.
  template <typename F> void atomic_rmw(uint64_t addr, uint32_t size, F &&fn, uint32_t vmid = 0) {
    auto discarded = [&fn](uint8_t *bytes) { fn(bytes); };
    atomic_rmw_impl(addr, size, fn, discarded, vmid);
  }

  /// @brief Apply one indivisible mutation and report whether it reached backing.
  /// @details Unlike atomic_rmw(), a rejected access does not invoke the mutation.
  [[nodiscard]] CopyOutcome atomic_modify_strict(uint64_t addr, uint32_t size,
                                                 const std::function<void(uint8_t *)> &mutation,
                                                 uint32_t vmid) {
    return atomic_rmw_strict(addr, size, mutation, vmid);
  }

  /// @brief Apply atomic_modify_strict() to active lanes from @p next_lane upward.
  /// @param addresses At most 64 naturally aligned 4- or 8-byte operands.
  /// @details Consecutive lanes on mapped pages share one VMID lookup and one page-table
  /// lease; each lane is still an independent strict atomic under its own mapping lock and
  /// stripe lock. A lane on an unmapped page takes the ordinary single-lane path with no
  /// lease held. Stops at the first non-Complete lane, leaving @p next_lane at it.
  [[nodiscard]] CopyOutcome
  atomic_modify_strict_lanes(std::span<const uint64_t> addresses, uint64_t lane_mask, uint32_t size,
                             const std::function<void(uint32_t, uint8_t *)> &mutation,
                             uint32_t vmid, uint32_t &next_lane) {
    assert(addresses.size() <= 64 && "atomic batches contain at most 64 operands");
    assert((size == sizeof(uint32_t) || size == sizeof(uint64_t)) &&
           "strict atomics are 4 or 8 bytes");
    const FaultDispatch fault_dispatch(*this);
    const uint32_t lane_count = static_cast<uint32_t>(addresses.size());
    uint32_t lane = next_lane;
    const std::function<void(uint8_t *)> lane_mutation = [&](uint8_t *bytes) {
      mutation(lane, bytes);
    };
    while (lane < lane_count) {
      if (!(lane_mask & (1ULL << lane))) {
        ++lane;
        continue;
      }
      if (vmid != 0) {
        std::shared_lock vmid_lock(vmid_mutex_);
        const auto vmid_entry = vmid_table_.find(vmid);
        if (vmid_entry != vmid_table_.end()) {
          auto &entry = vmid_entry->second;
          std::shared_lock page_table_lock(*entry.mutex);
          for (; lane < lane_count; ++lane) {
            if (!(lane_mask & (1ULL << lane))) {
              continue;
            }
            const uint64_t addr = addresses[lane];
            assert((addr & (size - 1)) == 0 && "strict atomics must be naturally aligned");
            if ((addr & PAGE_MASK) + size > PAGE_SIZE) {
              next_lane = lane;
              return CopyOutcome::Unavailable;
            }
            const auto pte = entry.page_table->find(addr >> PAGE_SHIFT);
            if (pte == entry.page_table->end()) {
              break;
            }
            const CopyOutcome outcome =
                atomic_rmw_strict_mapped_page(pte->second, addr, size, lane_mutation, vmid);
            if (outcome != CopyOutcome::Complete) {
              next_lane = lane;
              return outcome;
            }
          }
        }
        if (lane >= lane_count) {
          break;
        }
      }
      // No page-table entry (or no VMID entry): the ordinary path decides, with
      // no lease held, since it takes its own.
      const CopyOutcome outcome = atomic_modify_strict(addresses[lane], size, lane_mutation, vmid);
      if (outcome != CopyOutcome::Complete) {
        next_lane = lane;
        return outcome;
      }
      ++lane;
    }
    next_lane = lane_count;
    return CopyOutcome::Complete;
  }

  /// @brief Load @p size bytes atomically, holding the mapping still across it.
  ///
  /// @details The command processor used to read its control words -- SDMA wait
  /// operands, poll operands, semaphores -- through a pointer from translate(),
  /// which proves the page readable and then hands the pointer back. Between
  /// that proof and the load the application may munmap or mprotect the page,
  /// and the load faults the simulator on memory the check said was there.
  ///
  /// This keeps the acquire ordering the wait protocol needs -- the load is
  /// still a single atomic on the resolved storage -- while the mapping lease is
  /// held across both the validation and the load, so the answer cannot go stale
  /// between them.
  ///
  /// @param[in] addr GPU virtual address of the operand.
  /// @param[in] size 2, 4, or 8; the operand must be naturally aligned.
  /// @param[out] value The loaded value, zero unless Complete is returned.
  /// @param[in] vmid Owning VMID.
  /// @retval Complete The value was read.
  /// @retval Unavailable Not resolvable yet; the caller may retry.
  /// @retval Faulted The address does not exist; retrying will never help.
  [[nodiscard]] CopyOutcome atomic_load(uint64_t addr, uint32_t size, uint64_t &value,
                                        uint32_t vmid) const {
    assert((size == sizeof(uint16_t) || size == sizeof(uint32_t) || size == sizeof(uint64_t)) &&
           "atomic control loads are 2, 4, or 8 bytes");
    assert((addr & (size - 1)) == 0 && "atomic control loads must be naturally aligned");
    value = 0;
    const FaultScope faults;
    const FaultDispatch fault_dispatch(*this);
    if ((addr & PAGE_MASK) + size > PAGE_SIZE) {
      return CopyOutcome::Unavailable; // Straddles a page, so not one atomic.
    }
    const bool loaded =
        with_page_mapping(addr, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage page) {
          const size_t page_offset = addr & PAGE_MASK;
          // Taken before either branch validates, and held through the load.
          const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
          uint8_t *target = nullptr;
          if (pte) {
            const auto *extent = host_extent_at(*pte, page_offset);
            if (!extent ||
                size > extent->host_backed_bytes - (page_offset - extent->gpu_page_offset)) {
              return false;
            }
            target = extent->host_ptr + (page_offset - extent->gpu_page_offset);
            if (addressable_prefix(target, size) != size) {
              return false;
            }
          } else {
            target = page.read_valid_pointer(page_offset, size);
            if (target == nullptr) {
              note_rejected_identity_access(addr, vmid);
              return false;
            }
          }
          std::lock_guard transaction_lock(
              backing_atomic_mutex(host_backing_key(reinterpret_cast<uintptr_t>(target))));
          if (size == sizeof(uint64_t)) {
            value = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t *>(target))
                        .load(std::memory_order_acquire);
          } else if (size == sizeof(uint32_t)) {
            value = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t *>(target))
                        .load(std::memory_order_acquire);
          } else {
            value = std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t *>(target))
                        .load(std::memory_order_acquire);
          }
          return true;
        });
    if (loaded) {
      return CopyOutcome::Complete;
    }
    // Same split the control paths already make: a fault is permanent and must
    // halt the queue, while an address that simply is not mapped yet is what a
    // wait exists to wait for. Under passthrough, the null page and addresses
    // outside user space cannot become mapped by waiting.
    if (!faults.observed() && passthrough_for_vmid(vmid) &&
        (addr < PAGE_SIZE || addr >= kUserSpaceLimit || size > kUserSpaceLimit - addr)) {
      note_rejected_identity_access(addr, vmid);
      return CopyOutcome::Faulted;
    }
    return faults.observed() ? CopyOutcome::Faulted : CopyOutcome::Unavailable;
  }

  /// @brief Store atomically only when this address space owns live backing.
  /// @details Unlike atomic_store(), this compatibility-backend operation never
  /// creates sparse storage for an absent mapping.
  [[nodiscard]] CopyOutcome atomic_store_strict(uint64_t addr, uint32_t size, uint64_t value,
                                                uint32_t vmid) {
    return atomic_rmw_strict(
        addr, size,
        [&](uint8_t *bytes) {
          if (size == sizeof(uint64_t)) {
            std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t *>(bytes))
                .store(value, std::memory_order_release);
          } else {
            std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t *>(bytes))
                .store(static_cast<uint32_t>(value), std::memory_order_release);
          }
        },
        vmid);
  }

  /// @brief Compare and exchange only against live address-space backing.
  [[nodiscard]] CopyOutcome atomic_compare_exchange_strict(uint64_t addr, uint32_t size,
                                                           uint64_t expected, uint64_t desired,
                                                           uint64_t &observed, bool &exchanged,
                                                           uint32_t vmid) {
    observed = 0;
    exchanged = false;
    const CopyOutcome outcome = atomic_rmw_strict(
        addr, size,
        [&](uint8_t *bytes) {
          if (size == sizeof(uint64_t)) {
            uint64_t candidate = expected;
            exchanged = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t *>(bytes))
                            .compare_exchange_strong(candidate, desired, std::memory_order_acq_rel,
                                                     std::memory_order_acquire);
            observed = exchanged ? expected : candidate;
          } else {
            uint32_t candidate = static_cast<uint32_t>(expected);
            exchanged =
                std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t *>(bytes))
                    .compare_exchange_strong(candidate, static_cast<uint32_t>(desired),
                                             std::memory_order_acq_rel, std::memory_order_acquire);
            observed = exchanged ? static_cast<uint32_t>(expected) : candidate;
          }
        },
        vmid);
    if (outcome != CopyOutcome::Complete) {
      observed = 0;
      exchanged = false;
    }
    return outcome;
  }

  /// @brief Store @p value atomically, reporting whether the address existed.
  ///
  /// @details The command processor used to publish fences, timestamps and
  /// queue pointers by storing through a pointer from translate(), which is
  /// proven readable and nothing more: a read-only destination crashed the
  /// process, and an unmap between the two redirected the store. Routing them
  /// here keeps the release ordering -- the store is still a single atomic on
  /// the resolved storage -- while the address is validated by the same path as
  /// every other access, and a bad one is reported rather than dereferenced.
  [[nodiscard]] AccessOutcome atomic_store(uint64_t addr, uint32_t size, uint64_t value,
                                           uint32_t vmid) {
    const FaultScope faults;
    atomic_rmw(
        addr, size,
        [&](uint8_t *bytes) {
          if (size == sizeof(uint64_t)) {
            std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t *>(bytes))
                .store(value, std::memory_order_release);
          } else {
            std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t *>(bytes))
                .store(static_cast<uint32_t>(value), std::memory_order_release);
          }
        },
        vmid);
    return faults.observed() ? AccessOutcome::Faulted : AccessOutcome::Complete;
  }

  /// @brief Perform one strong compare/exchange on resolved backing storage.
  /// @param[out] observed Value present when the operation linearized.
  /// @param[out] exchanged Whether @p desired replaced @p expected.
  [[nodiscard]] AccessOutcome atomic_compare_exchange(uint64_t addr, uint32_t size,
                                                      uint64_t expected, uint64_t desired,
                                                      uint64_t &observed, bool &exchanged,
                                                      uint32_t vmid) {
    assert((size == sizeof(uint32_t) || size == sizeof(uint64_t)) &&
           "atomic compare/exchange accesses are 4 or 8 bytes");
    assert((addr & (size - 1)) == 0 &&
           "atomic compare/exchange accesses must be naturally aligned");
    observed = 0;
    exchanged = false;
    const FaultScope faults;
    atomic_rmw(
        addr, size,
        [&](uint8_t *bytes) {
          if (size == sizeof(uint64_t)) {
            uint64_t candidate = expected;
            exchanged = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t *>(bytes))
                            .compare_exchange_strong(candidate, desired, std::memory_order_acq_rel,
                                                     std::memory_order_acquire);
            observed = exchanged ? expected : candidate;
          } else {
            uint32_t candidate = static_cast<uint32_t>(expected);
            exchanged =
                std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t *>(bytes))
                    .compare_exchange_strong(candidate, static_cast<uint32_t>(desired),
                                             std::memory_order_acq_rel, std::memory_order_acquire);
            observed = exchanged ? static_cast<uint32_t>(expected) : candidate;
          }
        },
        vmid);
    return faults.observed() ? AccessOutcome::Faulted : AccessOutcome::Complete;
  }

  /// @brief Subtract @p amount atomically, reporting whether the address existed.
  [[nodiscard]] AccessOutcome atomic_fetch_sub64(uint64_t addr, int64_t amount, uint32_t vmid) {
    const FaultScope faults;
    atomic_rmw(
        addr, sizeof(int64_t),
        [&](uint8_t *bytes) {
          std::atomic_ref<int64_t>(*reinterpret_cast<int64_t *>(bytes))
              .fetch_sub(amount, std::memory_order_release);
        },
        vmid);
    return faults.observed() ? AccessOutcome::Faulted : AccessOutcome::Complete;
  }

  /// @brief Add @p amount atomically, reporting whether the address existed.
  /// @details Unsigned because the operand is a raw 64-bit packet field: it may
  /// be any bit pattern, and reaching an addition by negating a signed value
  /// cannot express INT64_MIN -- negating it is undefined. Two's-complement
  /// wrap is the hardware behaviour anyway.
  [[nodiscard]] AccessOutcome atomic_fetch_add64(uint64_t addr, uint64_t amount, uint32_t vmid) {
    const FaultScope faults;
    atomic_rmw(
        addr, sizeof(uint64_t),
        [&](uint8_t *bytes) {
          std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t *>(bytes))
              .fetch_add(amount, std::memory_order_release);
        },
        vmid);
    return faults.observed() ? AccessOutcome::Faulted : AccessOutcome::Complete;
  }

  /// @brief Report whether a range a caller will walk itself is expressible.
  ///
  /// @details The block and copy entry points reject a range that runs past the
  /// end of the address space and report it, but a caller that resolves and
  /// walks a range on its own -- the SDMA fill, which never presents the whole
  /// span to one call -- would otherwise reject it silently. Routing that
  /// preflight here keeps one definition of a malformed range and one place
  /// that tells the process about it, so a queue never halts without saying why.
  [[nodiscard]] AccessOutcome check_range(uint64_t addr, size_t size, uint32_t vmid) {
    const FaultDispatch fault_dispatch(*this);
    if (range_within_address_space(addr, size)) {
      return AccessOutcome::Complete;
    }
    note_rejected_identity_access(addr, vmid);
    return AccessOutcome::Faulted;
  }

  /// @brief Copy a contiguous range between two VMID-scoped addresses.
  /// @details Unlike read_block()/write_block(), this does not fall back to
  /// sparse memory: an SDMA packet must remain pending when either endpoint is
  /// inaccessible. In daemon mode, pageable host pointers are accessed through
  /// process_vm_readv/process_vm_writev while GPU allocations use their mapped
  /// daemon backing. Transfers are split at both source and destination page
  /// boundaries so each chunk resolves within one page, and each read and write
  /// runs inside the page-table mapping callback: no host pointer outlives the
  /// lock that keeps its allocation alive, so a concurrent process teardown
  /// cannot unmap the storage mid-copy.
  CopyOutcome copy_block(uint64_t dst_addr, uint64_t src_addr, size_t len, uint32_t vmid = 0) {
    // Declared before the scope so it destructs last: this is the only access
    // entry point that arms faults at its own level -- the client fallbacks
    // below -- rather than inside a helper that dispatches for itself, so
    // without this a refusal would be left armed for some later, unrelated
    // access to deliver against the wrong address.
    const FaultDispatch fault_dispatch(*this);
    const FaultScope faults;
    // Reported against whichever endpoint is malformed: naming the other one
    // sends the runtime to a buffer that is perfectly valid.
    if (!range_within_address_space(src_addr, len)) {
      note_rejected_identity_access(src_addr, vmid);
      return CopyOutcome::Faulted;
    }
    if (!range_within_address_space(dst_addr, len)) {
      note_rejected_identity_access(dst_addr, vmid);
      return CopyOutcome::Faulted;
    }
    std::array<uint8_t, PAGE_SIZE> buffer{};
    size_t offset = 0;
    while (offset < len) {
      const uint64_t src_ea = src_addr + offset;
      const uint64_t dst_ea = dst_addr + offset;
      const size_t chunk = std::min(
          {len - offset, PAGE_SIZE - (src_ea & PAGE_MASK), PAGE_SIZE - (dst_ea & PAGE_MASK)});

      // An endpoint that is merely not mapped yet is worth waiting for, so it
      // stays Unavailable and the packet is retried. An endpoint a registered
      // client owns and the kernel refused is not: it will not become readable
      // later, and retrying it re-runs the same packet on every doorbell while
      // the queue never drains. That is a fault.
      if (!copy_from_mapped(src_ea, buffer.data(), chunk, vmid)) {
        if (vmid == 0 || !has_client_backing(vmid)) {
          return faults.observed() ? CopyOutcome::Faulted : CopyOutcome::Unavailable;
        }
        if (!read_client_memory(src_ea, buffer.data(), chunk, vmid)) {
          note_rejected_identity_access(src_ea, vmid);
          return CopyOutcome::Faulted;
        }
      }

      if (!copy_to_mapped(dst_ea, buffer.data(), chunk, vmid)) {
        if (vmid == 0 || !has_client_backing(vmid)) {
          return faults.observed() ? CopyOutcome::Faulted : CopyOutcome::Unavailable;
        }
        if (!write_client_memory(dst_ea, buffer.data(), chunk, vmid)) {
          // Indeterminate, as in write_block(): process_vm_writev reports the
          // same failure for a page that is absent, one that is mapped
          // read-only, and a process that has exited, so naming this NotPresent
          // would put a cause on the fault that nothing here established.
          note_rejected_identity_access(dst_ea, vmid, MemoryFaultCause::Indeterminate);
          return CopyOutcome::Faulted;
        }
      }

      offset += chunk;
    }
    return faults.observed() ? CopyOutcome::Faulted : CopyOutcome::Complete;
  }

  uint8_t *translate_debug(uint64_t addr, uint32_t vmid, size_t size = 1) const {
    return translate(addr, vmid, size);
  }

  /// @brief Find the contiguous host range containing a VMID-scoped GPU VA.
  /// @details KFD dispatches use per-process page tables. Kernel-symbol
  /// resolution needs a daemon-accessible host pointer range so it can scan
  /// backward from the kernel descriptor to the loaded ELF header. Sanitized
  /// builds release the VMID and page-table locks around allocator queries,
  /// then revalidate the registry generation and every contributing PTE.
  std::pair<uint64_t, uint64_t> find_host_range(uint64_t addr, uint32_t vmid) const {
    if (vmid == 0) {
      auto *host = translate(addr, vmid, 1);
      if (!host) {
        return {0, 0};
      }
      auto *page = host - (addr & PAGE_MASK);
      auto [range, size] = addressable_range_containing(page, PAGE_SIZE, host);
      return {reinterpret_cast<uint64_t>(range), size};
    }

#if defined(RJ_GPU_MEMORY_WITH_ASAN)
    size_t metadata_retries = 0;
#endif
    while (true) {
      std::shared_lock vmid_lock(vmid_mutex_);
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
      const uint64_t registry_generation = vmid_registry_generation_;
#endif
      auto vmid_entry = vmid_table_.find(vmid);
      if (vmid_entry == vmid_table_.end()) {
        return {0, 0};
      }

      auto &entry = vmid_entry->second;
      auto *page_table = entry.page_table;
      auto *page_table_mutex = entry.mutex;
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
      const uint64_t *generation_ptr = entry.generation;
#endif
      std::shared_lock page_table_lock(*page_table_mutex);
      const uint64_t page = addr >> PAGE_SHIFT;
      auto page_entry = page_table->find(page);
      if (page_entry == page_table->end()) {
        return {0, 0};
      }

      const size_t page_offset = addr & PAGE_MASK;
      const auto *current_extent = host_extent_at(page_entry->second, page_offset);
      if (!current_extent) {
        return {0, 0};
      }

      uint64_t first_page = page;
      const auto *first_extent = current_extent;
      uint8_t *first_host_byte = first_extent->host_ptr;
      while (first_page > 0 && first_extent->gpu_page_offset == 0) {
        auto previous_page_entry = page_table->find(first_page - 1);
        if (previous_page_entry == page_table->end()) {
          break;
        }
        const auto *previous_extent = host_extent_ending_at_page(previous_page_entry->second);
        if (!previous_extent ||
            previous_extent->host_ptr + previous_extent->host_backed_bytes != first_host_byte) {
          break;
        }
        --first_page;
        first_extent = previous_extent;
        first_host_byte = first_extent->host_ptr;
      }

      uint64_t last_page = page;
      const auto *last_extent = current_extent;
      while (last_extent->gpu_page_offset + last_extent->host_backed_bytes == PAGE_SIZE) {
        auto next_page_entry = page_table->find(last_page + 1);
        if (next_page_entry == page_table->end()) {
          break;
        }
        const auto *next_extent = host_extent_starting_at_page(next_page_entry->second);
        if (!next_extent ||
            next_extent->host_ptr != last_extent->host_ptr + last_extent->host_backed_bytes) {
          break;
        }
        ++last_page;
        last_extent = next_extent;
      }

      const uintptr_t first_host_address = reinterpret_cast<uintptr_t>(first_host_byte);
      const uintptr_t last_host_address = reinterpret_cast<uintptr_t>(last_extent->host_ptr);
      const uint64_t declared_range_size =
          last_host_address - first_host_address + last_extent->host_backed_bytes;
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
      auto *host_byte = current_extent->host_ptr + (page_offset - current_extent->gpu_page_offset);
      std::vector<std::pair<uint64_t, LegacyPageTableEntry>> pte_snapshot;
      pte_snapshot.reserve(last_page - first_page + 1);
      for (uint64_t snapshot_page = first_page;; ++snapshot_page) {
        pte_snapshot.emplace_back(snapshot_page, page_table->at(snapshot_page));
        if (snapshot_page == last_page) {
          break;
        }
      }

      page_table_lock.unlock();
      vmid_lock.unlock();
      run_asan_page_table_unlocked_hook();
      auto [range, range_size] =
          addressable_range_containing(first_host_byte, declared_range_size, host_byte);

      vmid_lock.lock();
      auto current_vmid_entry = vmid_table_.find(vmid);
      bool snapshot_valid = vmid_registry_generation_ == registry_generation &&
                            current_vmid_entry != vmid_table_.end() &&
                            current_vmid_entry->second.page_table == page_table &&
                            current_vmid_entry->second.mutex == page_table_mutex &&
                            current_vmid_entry->second.generation == generation_ptr;
      if (snapshot_valid) {
        page_table_lock.lock();
        for (const auto &[snapshot_page, snapshot_pte] : pte_snapshot) {
          auto current_pte = page_table->find(snapshot_page);
          if (current_pte == page_table->end() || current_pte->second != snapshot_pte) {
            snapshot_valid = false;
            break;
          }
        }
      }
      if (snapshot_valid) {
        return {reinterpret_cast<uint64_t>(range), range_size};
      }
      if (++metadata_retries >= kMaxMetadataRetries) {
        return {0, 0};
      }
#else
      auto [range, range_size] = addressable_range_containing(
          first_host_byte, declared_range_size,
          current_extent->host_ptr + (page_offset - current_extent->gpu_page_offset));
      return {reinterpret_cast<uint64_t>(range), range_size};
#endif
    }
  }

  std::string debug_page_table_info(uint32_t vmid, uint64_t page_key) const {
    std::shared_lock lk(vmid_mutex_);
    auto it = vmid_table_.find(vmid);
    if (it == vmid_table_.end()) {
      return "vmid_not_found";
    }
    auto &entry = it->second;
    std::shared_lock pt_lk(*entry.mutex);
    auto pt_it = entry.page_table->find(page_key);
    if (pt_it != entry.page_table->end()) {
      return "page_found";
    }
    std::string result = "page_missing pt_size=" + std::to_string(entry.page_table->size());
    uint64_t lo = std::numeric_limits<uint64_t>::max(), hi = 0;
    for (auto &[k, v] : *entry.page_table) {
      if (k < lo) {
        lo = k;
      }
      if (k > hi) {
        hi = k;
      }
    }
    result += " range=[0x" + std::format("{:x}", lo) + ",0x" + std::format("{:x}", hi) + "]";
    return result;
  }

  uint8_t read8(uint64_t addr, uint32_t vmid = 0) const {
    uint8_t val = 0;
    if (read_mapped(addr, &val, sizeof(val), vmid)) {
      return val;
    }
    if (vmid > 0 && read_client_memory(addr, &val, 1, vmid)) {
      return val;
    }
    return backing_->read8(addr);
  }

  uint16_t read16(uint64_t addr, uint32_t vmid = 0) const {
    uint16_t val = 0;
    if (read_mapped(addr, &val, sizeof(val), vmid)) {
      return val;
    }
    if (vmid > 0 && read_client_memory(addr, &val, 2, vmid)) {
      return val;
    }
    return backing_->read16(addr);
  }

  uint32_t read32(uint64_t addr, uint32_t vmid = 0) const {
    uint32_t val = 0;
    if (read_mapped(addr, &val, sizeof(val), vmid)) {
      return val;
    }
    if (vmid > 0 && read_client_memory(addr, &val, 4, vmid)) {
      return val;
    }
    return backing_->read32(addr);
  }

  uint64_t read64(uint64_t addr, uint32_t vmid = 0) const {
    uint64_t val = 0;
    if (read_mapped(addr, &val, sizeof(val), vmid)) {
      return val;
    }
    if (vmid > 0 && read_client_memory(addr, &val, 8, vmid)) {
      return val;
    }
    return backing_->read64(addr);
  }

  /// @brief Try to read a 64-bit location as ONE atomic acquire load.
  /// @details An AQL write pointer, a read pointer, a completion-signal value: the
  /// other side publishes these with a single atomic store. Copying them byte-wise
  /// can observe a half-updated value, and -- just as damaging -- leaves the reader
  /// with no happens-before edge to that store, so everything the store publishes
  /// (the packet a new write index makes visible) is read unsynchronized too.
  /// @returns false, writing nothing, when the eight bytes are not one aligned
  ///          mapped span; the caller keeps whatever slower path it already had,
  ///          since a split or unmapped range cannot be read atomically anyway.
  [[nodiscard]] bool try_read_u64_atomic(uint64_t addr, uint64_t *out, uint32_t vmid) const {
    constexpr size_t kLen = sizeof(uint64_t);
    if (addr % alignof(uint64_t) != 0 || (addr & PAGE_MASK) + kLen > PAGE_SIZE) {
      return false;
    }

    bool loaded = false;
    const bool mapped =
        with_page_mapping(addr, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage) {
          // Passthrough pages keep the addressability-checked copy.
          if (!pte) {
            return false;
          }
          uint8_t *whole = nullptr;
          size_t spans = 0;
          const size_t mapped_bytes =
              for_each_mapped_span(*pte, addr & PAGE_MASK, kLen,
                                   [&](size_t value_offset, uint8_t *host_ptr, size_t span_size,
                                       const LegacyHostExtent &) {
                                     ++spans;
                                     if (value_offset == 0 && span_size == kLen) {
                                       whole = host_ptr;
                                     }
                                   });
          if (mapped_bytes != kLen || spans != 1 || whole == nullptr ||
              reinterpret_cast<uintptr_t>(whole) % alignof(uint64_t) != 0) {
            return false;
          }
          *out = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t *>(whole))
                     .load(std::memory_order_acquire);
          loaded = true;
          return true;
        });
    return mapped && loaded;
  }

  void write8(uint64_t addr, uint8_t val, uint32_t vmid = 0) {
    if (write_mapped(addr, &val, sizeof(val), vmid)) {
      return;
    }
    if (vmid > 0 && write_client_memory(addr, &val, 1, vmid)) {
      return;
    }
    backing_->write8(addr, val);
  }

  void write16(uint64_t addr, uint16_t val, uint32_t vmid = 0) {
    if (write_mapped(addr, &val, sizeof(val), vmid)) {
      return;
    }
    if (vmid > 0 && write_client_memory(addr, &val, 2, vmid)) {
      return;
    }
    backing_->write16(addr, val);
  }

  void write32(uint64_t addr, uint32_t val, uint32_t vmid = 0) {
    if (write_mapped(addr, &val, sizeof(val), vmid)) {
      return;
    }
    if (vmid > 0 && write_client_memory(addr, &val, 4, vmid)) {
      return;
    }
    backing_->write32(addr, val);
  }

  void write64(uint64_t addr, uint64_t val, uint32_t vmid = 0) {
    if (write_mapped(addr, &val, sizeof(val), vmid)) {
      return;
    }
    if (vmid > 0 && write_client_memory(addr, &val, 8, vmid)) {
      return;
    }
    backing_->write64(addr, val);
  }

private:
  friend class GpuVm;
  friend class LegacyAddressSpaceTestAccess;

#if defined(RJ_GPU_MEMORY_WITH_ASAN)
  static constexpr bool kCheckAsanBacking = true;
#else
  static constexpr bool kCheckAsanBacking = false;
#endif

  void set_default_passthrough(bool passthrough) {
    std::unique_lock lock(vmid_mutex_);
    default_passthrough_ = passthrough;
  }

  bool register_address_space(uint32_t vmid, LegacyAddressSpaceRegistration registration) {
    if (registration.page_table == nullptr || registration.page_table_mutex == nullptr) {
      return false;
    }
    if (register_process(vmid, registration.page_table, registration.page_table_mutex,
                         registration.page_table_generation, std::move(registration.request_mutex),
                         std::move(registration.page_table_cache_state))
            .failed()) {
      return false;
    }
    set_process_client_pid(vmid, registration.client_pid);
    set_process_mem_fd(vmid, registration.client_mem_fd);
    set_process_passthrough(vmid, registration.passthrough);
    set_process_fault_reporter(vmid, registration.fault_reporter);
    return true;
  }

  bool unregister_address_space(uint32_t vmid) {
    std::shared_lock lock(vmid_mutex_);
    if (!vmid_table_.contains(vmid)) {
      return false;
    }
    lock.unlock();
    unregister_process(vmid);
    return true;
  }

  // Ordinary line transfers and atomics rendezvous on resolved host storage,
  // including GPU aliases and separate address-space bindings/XCDs. The atomic
  // prefix is historical: ordinary backing transfers use these stripes too.
  // Lock hashing must agree across devices and aliases even when their
  // transaction policies differ. A stripe may serialize independent transfers;
  // its size does not make a sequence of transfers one atomic observation.
  static constexpr unsigned kBackingAtomicGranuleShift = 7;
  static_assert((size_t{1} << kBackingAtomicGranuleShift) >= kMaxMemoryTransactionBytes);
  // Fold high address bits into the low stripe-index bits before masking.
  static constexpr unsigned kBackingAtomicHashFoldShift1 = 17;
  static constexpr unsigned kBackingAtomicHashFoldShift2 = 31;
  // Bound mutex storage while keeping collisions low for common GPU workloads.
  static constexpr size_t kBackingAtomicLockStripes = 4096;
  // Bound repeated allocator queries when one page is continuously remapped.
  static constexpr size_t kMaxMetadataRetries = 8;
  // The 64-bit golden-ratio hash constant scatters adjacent client PIDs.
  static constexpr uintptr_t kClientPidHashSalt = static_cast<uintptr_t>(0x9e3779b97f4a7c15ULL);
  static_assert((kBackingAtomicLockStripes & (kBackingAtomicLockStripes - 1)) == 0,
                "atomic lock stripe count must be a power of two");

  // Ordinary copies hold these briefly. Waiters can also park when an owner
  // takes a guarded host fault or allocates sparse backing. They park on the
  // stripe word itself rather than in the library's shared waiter buckets,
  // and release skips the wake syscall when its parked-waiter hint is zero.
  // A racing registration can miss that wake; bounded timed retries are
  // required for progress. Notification-only protocols elsewhere cannot
  // replace their ordering with this best-effort hint without timed retries.
  using BackingLock = HostParkingLock;
  static_assert(sizeof(BackingLock) == 2 * sizeof(uint32_t));

  // Cold stripes use one lock. If a reader contends, it enables separate
  // reader locks until the next write. Only the primary owner changes modes.
  class alignas(64) BackingStripeLock {
    static constexpr uint64_t kRowRegions = 64;

  public:
    static BackingStripeLock &at(size_t index) {
      static BackingStripeLock stripes[kBackingAtomicLockStripes];
      return stripes[index];
    }

    void lock() noexcept { lock_exclusive(UINTPTR_MAX); }

    bool try_lock() noexcept {
      if (!primary_.try_lock()) {
        return false;
      }
      if (drain_rows(/*wait=*/false, UINTPTR_MAX) && drain_readers(/*wait=*/false)) {
        return true;
      }
      primary_.unlock();
      return false;
    }

    void unlock() noexcept { primary_.unlock(); }

    [[nodiscard]] std::unique_lock<BackingLock> lock_copy(bool write, uintptr_t key = UINTPTR_MAX) {
      if (write) {
        lock_exclusive(key);
        return {primary_, std::adopt_lock};
      }
      if (sharing_.load(std::memory_order_relaxed)) {
        static std::atomic<unsigned> next{0};
        static thread_local const unsigned shard =
            next.fetch_add(1, std::memory_order_relaxed) % kReaderShards;
        std::unique_lock reader(reader_lock(shard));
        if (sharing_.load(std::memory_order_acquire)) {
          return reader;
        }
      }
      if (primary_.try_lock()) {
        return {primary_, std::adopt_lock};
      }
      return lock_contended_reader();
    }

    // A writer closes the stripe gate before inspecting these slots. A reader
    // claims its slot before inspecting the gate. Their seq_cst order ensures
    // at least one sees the other. The epoch lets a waiting writer ignore a
    // later reader of a different stripe that reuses the slot.
    class RowLease {
    public:
      RowLease() = default;
      RowLease(const RowLease &) = delete;
      RowLease &operator=(const RowLease &) = delete;
      ~RowLease() { release(); }

      bool try_admit(uintptr_t key) {
        const uint64_t region = row_region(key);
        const uint64_t tag = uint64_t{1} << region;
        if (held_tag_ != tag) {
          release();
          uint64_t idle = slot_.load(std::memory_order_relaxed);
          const uint64_t flags = (region << kRegionBit) | kReading;
          if ((idle & kReading) || !slot_.compare_exchange_strong(idle, idle | flags)) {
            return false;
          }
          held_tag_ = tag;
          next_ = idle + kEpochStep;
        }
        auto &stripe = at(backing_atomic_mutex_index(key));
        if (stripe.row_sharing_.load() & tag) {
          return true;
        }
        // A writer can own the primary while waiting for this slot.
        // Drop the lease before any blocking fallback.
        std::unique_lock primary(stripe.primary_, std::try_to_lock);
        if (!primary.owns_lock()) {
          release();
          return false;
        }
        // A previous primary owner may have opened other regions.
        const uint64_t open = stripe.row_sharing_.load(std::memory_order_relaxed);
        stripe.row_sharing_.store(open | tag);
        return true;
      }

      void release() {
        if (held_tag_) {
          if (slot_.exchange(next_) & kWaiting) {
            slot_.notify_all();
          }
          held_tag_ = 0;
        }
      }

      static bool drain(uint64_t closed, bool wait) {
        for (unsigned i = 0; i < kRowShards; ++i) {
          const uint64_t epoch = state(i).load();
          if (matches(epoch, closed)) {
            if (!wait) {
              return false;
            }
            drain_active(closed, i, epoch);
            break;
          }
        }
        return true;
      }

    private:
      // A slot can only admit transactions with the region bit it published.
      // To switch regions the reader releases its current epoch first.
      static bool matches(uint64_t epoch, uint64_t closed) {
        const uint64_t region = (epoch >> kRegionBit) & (kRowRegions - 1);
        return (epoch & kReading) && (closed & (uint64_t{1} << region));
      }

      // Capture all remaining epochs before waiting. Otherwise a busy
      // region can make us wait for one unrelated reader after another.
      RJ_NOINLINE static void drain_active(uint64_t closed, unsigned first, uint64_t epoch) {
        std::array<uint64_t, kRowShards> epochs;
        epochs[first] = epoch;
        for (unsigned i = first + 1; i < kRowShards; ++i) {
          epochs[i] = state(i).load();
        }
        for (unsigned i = first; i < kRowShards; ++i) {
          if (!matches(epochs[i], closed)) {
            continue;
          }
          auto &slot = state(i);
          const uint64_t waiting = epochs[i] | kWaiting;
          uint64_t old = slot.load();
          if ((old | kWaiting) != waiting) {
            continue;
          }
          if (!slot.compare_exchange_strong(old, waiting) && old != waiting) {
            continue;
          }
          slot.wait(waiting);
        }
      }

      static constexpr uint64_t kReading = 1;
      static constexpr uint64_t kWaiting = 2;
      static constexpr unsigned kRegionBit = 2;
      static constexpr uint64_t kEpochStep = kRowRegions << kRegionBit;

      static std::atomic<uint64_t> &state(unsigned shard) {
        struct alignas(64) Slot {
          std::atomic<uint64_t> state{0};
        };
        static Slot slots[kRowShards];
        return slots[shard].state;
      }

      static unsigned thread_shard() {
        static std::atomic<unsigned> next{0};
        static thread_local const unsigned shard =
            next.fetch_add(1, std::memory_order_relaxed) % kRowShards;
        return shard;
      }

      std::atomic<uint64_t> &slot_ = state(thread_shard());
      uint64_t held_tag_ = 0;
      uint64_t next_ = 0;
    };

  private:
    friend class LegacyAddressSpaceTestAccess;

    [[nodiscard]] std::unique_lock<BackingLock> lock_contended_reader() {
      std::unique_lock primary(primary_);
      // Publish earlier exclusive updates to readers entering on a shard.
      sharing_.store(true, std::memory_order_release);
      return primary;
    }

    bool drain_readers(bool wait) noexcept {
      if (!sharing_.load(std::memory_order_relaxed)) {
        return true;
      }
      sharing_.store(false, std::memory_order_relaxed);
      // Ownership of each shard waits for earlier readers. Its release
      // publishes the closed gate to later entrants, who must then either
      // take the primary lock or observe a subsequent reopening.
      for (unsigned i = 0; i < kReaderShards; ++i) {
        auto &reader = reader_lock(i);
        if (wait) {
          reader.lock();
        } else if (!reader.try_lock()) {
          sharing_.store(true, std::memory_order_release);
          return false;
        }
        reader.unlock();
      }
      return true;
    }

    // A cache line holds locks for adjacent stripes of one shard. Different
    // shards never modify the same line. Only at() constructs stripes.
    BackingStripeLock() = default;
    static constexpr unsigned kReaderShards = 32;
    static constexpr size_t kStripesPerLine = 64 / sizeof(BackingLock);
    static_assert(kBackingAtomicLockStripes % kStripesPerLine == 0);

    BackingLock &reader_lock(unsigned shard) {
      struct alignas(64) Line {
        BackingLock locks[kStripesPerLine];
      };
      static Line readers[kBackingAtomicLockStripes / kStripesPerLine][kReaderShards];
      const size_t stripe = static_cast<size_t>(this - &at(0));
      return readers[stripe / kStripesPerLine][shard].locks[stripe % kStripesPerLine];
    }

    static constexpr unsigned kRowShards = 64;

    // Canonical aliases of a backing granule always select the same bit.
    // Collisions serialize unrelated accesses. Using coarse regions keeps
    // runs of adjacent rows on one bit without tracking individual keys.
    static constexpr unsigned kRowRegionShift = 26;
    static_assert(kRowRegionShift >= kBackingAtomicGranuleShift);

    static constexpr uint64_t row_region(uintptr_t key) {
      // Resolved reads always have a real key, including the last byte
      // in the identity namespace. Only writers use the unknown sentinel.
      return (key >> kRowRegionShift) & (kRowRegions - 1);
    }

    static constexpr uint64_t row_region_tag(uintptr_t key) {
      return uint64_t{1} << row_region(key);
    }

    void lock_exclusive(uintptr_t key) noexcept {
      primary_.lock();
      drain_readers(/*wait=*/true);
      drain_rows(/*wait=*/true, key);
    }

    bool drain_rows(bool wait, uintptr_t key) noexcept {
      const uint64_t open = row_sharing_.load(std::memory_order_relaxed);
      const uint64_t tags = key == UINTPTR_MAX ? UINT64_MAX : row_region_tag(key);
      if (!(open & tags)) {
        return true;
      }
      // Keep publishing the untouched regions while draining this one.
      row_sharing_.store(open & ~tags);
      if (!RowLease::drain(open & tags, wait)) {
        row_sharing_.store(open);
        return false;
      }
      return true;
    }

    BackingLock primary_;
    std::atomic<bool> sharing_{false};
    std::atomic<uint64_t> row_sharing_{0};
  };

  static size_t backing_atomic_mutex_index(uintptr_t key) {
    key >>= kBackingAtomicGranuleShift;
    key ^= key >> kBackingAtomicHashFoldShift1;
    key ^= key >> kBackingAtomicHashFoldShift2;
    return key & (kBackingAtomicLockStripes - 1);
  }

  static BackingStripeLock &backing_atomic_mutex_at(size_t index) {
    return BackingStripeLock::at(index);
  }

  struct BackingKeyRange {
    uintptr_t begin = 0;
    uintptr_t end = 0;
    uintptr_t mask = UINTPTR_MAX;
    uintptr_t delta = 0;
  };

  // System V shmid 0 appears as a shared mapping with inode 0.
  static uintptr_t shared_backing_base(unsigned major, unsigned minor, uint64_t inode) {
    return (inode * 0x9e3779b97f4a7c15ULL ^ (uint64_t{major} << 32) ^ minor)
           << kBackingAtomicGranuleShift;
  }

  // The mapping lease pins both the address and the generation of the
  // identity used to synchronize it. The range cache is per host thread.
  static BackingKeyRange find_backing_key_range(uintptr_t address, uint64_t generation);

  static const BackingKeyRange &observed_backing_key_range(uintptr_t address, uint64_t generation) {
    struct Cache {
      uint64_t generation = 0;
      BackingKeyRange range;
    };
    static thread_local Cache cache;
    auto &range = cache.range;
    if (cache.generation != generation || address < range.begin || address >= range.end) {
      range = find_backing_key_range(address, generation);
      cache.generation = generation;
    }
    return range;
  }

  static uintptr_t host_backing_key(uintptr_t address) {
    const auto &mapping = rocjitsu::host_mapping_lock();
    // Embedders can create aliases through libc without taking our mapping
    // lock. Use one namespace based on in-page offsets in that mode.
    if (!mapping.mapping_changes_observed()) {
      return address & PAGE_MASK;
    }
    const auto &range = observed_backing_key_range(address, mapping.generation());
    return (address & range.mask) + range.delta;
  }

  struct BackingCopyStripes {
    size_t first, last;
    // A cross-granule transfer excludes all tags, even if its two
    // canonical keys happen to hash to the same lock stripe.
    uintptr_t single_granule_key = UINTPTR_MAX;
  };

  static BackingCopyStripes backing_copy_stripes(const uint8_t *host, size_t size,
                                                 const auto &backing_key) {
    const auto first = reinterpret_cast<uintptr_t>(host);
    const auto last = first + size - 1;
    const auto first_key = backing_key(first);
    const auto first_index = backing_atomic_mutex_index(first_key);
    // All key namespaces preserve the offset within a host granule.
    // Most transfers need only one stripe, including aligned full lines.
    if (((first ^ last) >> kBackingAtomicGranuleShift) == 0) {
      return {first_index, first_index, first_key};
    }
    // A transfer crossing host pages may reach two unrelated mappings.
    const auto last_key =
        ((first ^ last) & ~uintptr_t{PAGE_MASK}) == 0 ? first_key + size - 1 : backing_key(last);
    const auto last_index = backing_atomic_mutex_index(last_key);
    return {std::min(first_index, last_index), std::max(first_index, last_index)};
  }

  static BackingStripeLock &backing_atomic_mutex(uintptr_t key) {
    return backing_atomic_mutex_at(backing_atomic_mutex_index(key));
  }

  /// @brief Copy ordinary memory under the same resolved-storage locks as atomics.
  /// @details Bulk copies also preserve individual transactions, but not whole spans.
  /// A GPU-aligned transaction may map to two host stripes; acquire both stripes in
  /// index order, once each. Lock owners live outside with_host_access_guard so
  /// a recovered host fault releases them. One guard covers the entire span.
  template <bool Guarded = true>
  bool copy_backing_bytes(uint64_t address, uint8_t *host, void *local, size_t size,
                          bool into_memory) const {
    if (size == 0) {
      return true;
    }
    if (size == transactions_.chunk_size(address, size)) {
      // Overlap the host cache fill with stripe lookup and admission.
      // A guarded client read can still have an invalid host address.
      if (!into_memory) {
        __builtin_prefetch(host);
        if (size > 64) {
          __builtin_prefetch(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(host) + 64));
        }
      }
      const auto [first, last, key] = backing_copy_stripes(host, size, host_backing_key);
      auto first_lock = backing_atomic_mutex_at(first).lock_copy(into_memory, key);
      std::unique_lock<BackingLock> last_lock;
      if (last != first) {
        last_lock = backing_atomic_mutex_at(last).lock_copy(into_memory);
      }
      const auto copy = [&] {
        if (into_memory) {
          std::memcpy(host, local, size);
        } else {
          std::memcpy(local, host, size);
        }
      };
      if constexpr (Guarded) {
        return rocjitsu::with_host_access_guard(copy);
      }
      copy();
      return true;
    }
    return copy_backing_bulk<Guarded>(address, host, local, size, into_memory);
  }

  // Lock owners outlive a recovered host fault on the guarded copy path.
  void copy_backing_transactions(uint64_t address, uint8_t *host, void *local, size_t size,
                                 bool into_memory, std::unique_lock<BackingLock> &first_lock,
                                 std::unique_lock<BackingLock> &last_lock) const {
    // The caller's mapping lease keeps each identity range valid throughout
    // the copy. Apply its mask at each address so the fallback wraps at
    // host-page boundaries.
    const auto &mapping = rocjitsu::host_mapping_lock();
    const bool observed = mapping.mapping_changes_observed();
    const auto generation = mapping.generation();
    BackingKeyRange range{.end = observed ? 0 : UINTPTR_MAX, .mask = PAGE_MASK};
    const auto backing_key = [&](uintptr_t target) {
      if (target >= range.end && observed) {
        range = observed_backing_key_range(target, generation);
      }
      return (target & range.mask) + range.delta;
    };

    size_t copied = 0;
    while (copied < size) {
      const size_t chunk = transactions_.chunk_size(address + copied, size - copied);
      auto *target = host + copied;
      auto *value = static_cast<uint8_t *>(local) + copied;
      const auto [first, last, key] = backing_copy_stripes(target, chunk, backing_key);
      first_lock = backing_atomic_mutex_at(first).lock_copy(into_memory, key);
      if (last != first) {
        last_lock = backing_atomic_mutex_at(last).lock_copy(into_memory);
      }
      if (into_memory) {
        std::memcpy(target, value, chunk);
      } else {
        std::memcpy(value, target, chunk);
      }
      last_lock = {};
      first_lock.unlock();
      copied += chunk;
    }
  }

  template <bool Guarded>
  RJ_NOINLINE bool copy_backing_bulk(uint64_t address, uint8_t *host, void *local, size_t size,
                                     bool into_memory) const {
    std::unique_lock<BackingLock> first_lock;
    std::unique_lock<BackingLock> last_lock;
    const auto copy = [&] {
      copy_backing_transactions(address, host, local, size, into_memory, first_lock, last_lock);
    };
    if constexpr (Guarded) {
      return rocjitsu::with_host_access_guard(copy);
    }
    // Driver-sealed allocations are already pinned by the mapping lease.
    copy();
    return true;
  }

  /// @brief Apply one host-backed atomic, converting a protection fault into a refusal.
  /// @details A no-op compare/exchange probes the naturally aligned operand
  /// before invoking @p fn, so a refused strict operation cannot run a mutation
  /// with external side effects. Asking procfs whether the page is writable
  /// before every queue-pointer or completion-signal update is substantially
  /// more expensive than this extra atomic. The guarded access lets the host
  /// MMU answer the permission question while the mapping lock still prevents
  /// interposed mapping changes from racing the operation.
  template <typename F>
  [[nodiscard]] static bool atomic_rmw_mapped(uint8_t *target, uint32_t size, F &fn) {
    std::lock_guard lock(
        backing_atomic_mutex(host_backing_key(reinterpret_cast<uintptr_t>(target))));
    return rocjitsu::with_host_access_guard([&] {
      if (size == sizeof(uint64_t)) {
        std::atomic_ref atomic(*reinterpret_cast<uint64_t *>(target));
        uint64_t value = atomic.load(std::memory_order_relaxed);
        while (!atomic.compare_exchange_weak(value, value, std::memory_order_relaxed,
                                             std::memory_order_relaxed)) {
        }
      } else {
        std::atomic_ref atomic(*reinterpret_cast<uint32_t *>(target));
        uint32_t value = atomic.load(std::memory_order_relaxed);
        while (!atomic.compare_exchange_weak(value, value, std::memory_order_relaxed,
                                             std::memory_order_relaxed)) {
        }
      }
      fn(target);
    });
  }

  template <typename F, typename D>
  void atomic_rmw_impl(uint64_t addr, uint32_t size, F &fn, D &discarded, uint32_t vmid) {
    assert((size == 4 || size == 8) && (addr & PAGE_MASK) + size <= PAGE_SIZE);
    const FaultDispatch fault_dispatch(*this);

    if (vmid == 0) {
      atomic_rmw_unmapped(addr, size, 0, vmid, fn, discarded);
      return;
    }

    std::shared_lock vmid_lock(vmid_mutex_);
    auto vmid_entry = vmid_table_.find(vmid);
    if (vmid_entry == vmid_table_.end()) {
      atomic_rmw_unmapped(addr, size, 0, vmid, fn, discarded);
      return;
    }

    auto &entry = vmid_entry->second;
    std::shared_lock page_table_lock(*entry.mutex);
    const uint64_t page_key = addr >> PAGE_SHIFT;
    auto pte = entry.page_table->find(page_key);
    if (pte != entry.page_table->end()) {
      if (atomic_rmw_mapped_page(pte->second, addr & PAGE_MASK, size, fn, discarded, addr, vmid) ==
          AtomicPageOutcome::Clipped) {
        // The access was refused rather than clipped: nothing was modified, and
        // a caller that publishes on Complete must not publish this one.
        note_clipped_mapped_access("atomic", addr, size, vmid);
        note_rejected_identity_access(addr, vmid);
      }
      return;
    }

    atomic_rmw_unmapped(addr, size, entry.client_pid, vmid, fn, discarded);
  }

  template <typename F, typename D>
  void atomic_rmw_unmapped(uint64_t addr, uint32_t size, pid_t client_pid, uint32_t vmid, F &fn,
                           D &discarded) {
    auto *target = reinterpret_cast<uint8_t *>(addr);
    if (passthrough_for_vmid(vmid) && addr < kUserSpaceLimit && size <= kUserSpaceLimit - addr &&
        target != nullptr) {
      // The atomic is performed in place, on the real page, so it is a genuine
      // system-scope atomic: an application thread incrementing the same address
      // participates in it, which a read-modify-write split across two syscalls
      // could not offer -- both sides would read the same value and one update
      // would be lost. The HSA memory model requires that scope for
      // fine-grained system memory, so the alternative to doing it properly is
      // refusing to do it at all, not doing it approximately.
      //
      // Held across the modify so the mapping cannot be withdrawn or made
      // read-only in between. The interposer takes the same lock exclusively
      // around the application's mapping calls. A raw mapping syscall that
      // bypasses the interposer is handled by the host-access guard around the
      // atomic itself.
      auto mapping_lock = rocjitsu::host_mapping_lock().lock_shared();
      if (addressable_prefix(target, size) != size) {
        const PageWritability writability = host_range_writability(target, size);
        mapping_lock.unlock();
        note_rejected_identity_access(addr, vmid, fault_cause_for(writability));
        atomic_rmw_discarded(discarded);
        return;
      }
      if (atomic_rmw_mapped(target, size, fn)) {
        return;
      }
      mapping_lock.unlock();
      note_rejected_identity_access(addr, vmid, guarded_fault_cause());
      atomic_rmw_discarded(discarded);
      return;
    }
    atomic_rmw_fallback(addr, size, client_pid, vmid, fn, discarded);
  }

  /// @brief Perform an atomic with no host mapping to work against.
  ///
  /// @details Two unrelated situations reach here. A client process may own the
  /// bytes, in which case they are reached across the process boundary and the
  /// kernel says whether that worked. Or nothing owns them, in which case the
  /// simulator's own sparse store stands in -- a model of memory the GPU may
  /// scribble on that no one else observes.
  ///
  /// These must not be blended. Substituting sparse storage for a client access
  /// the kernel refused turns a fault into a successful atomic on invented
  /// memory: a queue read pointer or a completion signal appears to advance
  /// while the value the client actually reads never changes, which presents as
  /// a hang with no attribution. When a client owns the address, its answer is
  /// the only answer.
  template <typename F, typename D>
  void atomic_rmw_fallback(uint64_t addr, uint32_t size, pid_t client_pid, uint32_t vmid, F &fn,
                           D &discarded) {
    uintptr_t key = static_cast<uintptr_t>(addr ^ (addr >> 32));
    if (client_pid > 0) {
      key ^= static_cast<uintptr_t>(client_pid) * kClientPidHashSalt;
    } else {
      key ^= reinterpret_cast<uintptr_t>(this);
    }

    std::lock_guard lock(backing_atomic_mutex(key));
    // Aligned for the widest atomic a callback may form over it: atomic_ref
    // requires its referent to meet required_alignment, which a byte array does
    // not promise even where the stack happens to supply it.
    alignas(uint64_t) std::array<uint8_t, sizeof(uint64_t)> value{};
    if (client_pid > 0) {
      // An atomic cannot be carried out on memory belonging to another
      // process. A read-modify-write split across two syscalls loses a
      // concurrent client update, and even a blind store is no better: the
      // release store lands on the local buffer above rather than on the
      // client's object, and process_vm_writev() is not documented to be
      // atomic, so the client can observe a torn value with none of the
      // ordering that publication depends on. The HSA contract puts device
      // atomics on fine-grained system memory at system scope, so approximating
      // one is reporting a completion the client cannot rely on. Servicing this
      // properly needs shared storage or a client-side atomic protocol.
      note_rejected_identity_access(addr, vmid, MemoryFaultCause::Indeterminate);
      atomic_rmw_discarded(discarded);
      return;
    }

    for (uint32_t i = 0; i < size; ++i) {
      value[i] = backing_->read8(addr + i);
    }
    fn(value.data());
    for (uint32_t i = 0; i < size; ++i) {
      backing_->write8(addr + i, value[i]);
    }
  }

  /// @brief How an atomic against a page-table-backed page ended.
  enum class AtomicPageOutcome {
    Complete, ///< Every byte of the access landed on host storage.
    Clipped,  ///< Part of the access had no host backing and was discarded.
    Faulted,  ///< Host storage exists but may not be stored through.
  };

  /// @brief Perform an atomic against the host storage a PTE names.
  ///
  /// @details A page-table entry says where the bytes live, not what may be
  /// done to them. The host pages it names are the application's own mappings
  /// in local mode, so the application may have mapped or reprotected them
  /// read-only -- a queue read pointer mapped PROT_READ is the ordinary case --
  /// and an atomic stores in place by construction. Storing anyway is a host
  /// SIGSEGV inside the emulated command processor, attributed to nothing.
  ///
  /// The direct, naturally aligned case executes under the guarded host-access
  /// path, where a protection fault is converted into a GPU VM fault without a
  /// procfs scan. A split host extent still validates every destination before
  /// modifying any of them so the emulated atomic cannot publish a torn value.
  template <typename F, typename D>
  AtomicPageOutcome atomic_rmw_mapped_page(const LegacyPageTableEntry &pte, size_t page_offset,
                                           size_t size, F &fn, D &discarded, uint64_t addr,
                                           uint32_t vmid) const {
    auto mapping_lock = rocjitsu::host_mapping_lock().lock_shared();
    const auto *extent = host_extent_at(pte, page_offset);
    if (extent && size <= extent->host_backed_bytes - (page_offset - extent->gpu_page_offset)) {
      auto *target = extent->host_ptr + (page_offset - extent->gpu_page_offset);
      if (addressable_prefix(target, size) != size) {
        const PageWritability writability = host_range_writability(target, size);
        mapping_lock.unlock();
        note_rejected_identity_access(addr, vmid, fault_cause_for(writability));
        atomic_rmw_discarded(discarded);
        return AtomicPageOutcome::Faulted;
      }
      if (atomic_rmw_mapped(target, size, fn)) {
        return AtomicPageOutcome::Complete;
      }
      mapping_lock.unlock();
      note_rejected_identity_access(addr, vmid, guarded_fault_cause());
      atomic_rmw_discarded(discarded);
      return AtomicPageOutcome::Faulted;
    }

    struct AtomicSpan {
      size_t value_offset = 0;
      uint8_t *host_ptr = nullptr;
      size_t size = 0;
    };
    std::array<AtomicSpan, sizeof(uint64_t)> spans{};
    size_t span_count = 0;
    const size_t mapped_bytes = for_each_mapped_span(
        pte, page_offset, size,
        [&](size_t value_offset, uint8_t *host_ptr, size_t span_size, const LegacyHostExtent &) {
          assert(span_count < spans.size());
          spans[span_count++] = {value_offset, host_ptr, span_size};
        });
    // An atomic that covers bytes with no host backing is not an atomic over
    // its operand: applying it to the spans that happen to exist publishes a
    // partial fence, signal or queue pointer that the owner reads as whole.
    // Refuse the whole access and leave every span untouched.
    if (mapped_bytes != size) {
      atomic_rmw_discarded(discarded);
      return AtomicPageOutcome::Clipped;
    }

    // A partially backed access is still a store into every span it does
    // cover, so each one has to be writable before any of them is touched.
    for (size_t i = 0; i < span_count; ++i) {
      const auto writability = host_range_writability(spans[i].host_ptr, spans[i].size);
      if (writability == PageWritability::Writable) {
        continue;
      }
      mapping_lock.unlock();
      note_rejected_identity_access(addr, vmid, fault_cause_for(writability));
      atomic_rmw_discarded(discarded);
      return AtomicPageOutcome::Faulted;
    }

    std::array<size_t, sizeof(uint64_t)> lock_indices{};
    lock_indices.fill(kBackingAtomicLockStripes);
    for (size_t i = 0; i < span_count; ++i) {
      for (size_t byte = 0; byte < spans[i].size; ++byte) {
        const size_t index = backing_atomic_mutex_index(
            host_backing_key(reinterpret_cast<uintptr_t>(spans[i].host_ptr + byte)));
        if (std::ranges::find(lock_indices, index) != lock_indices.end()) {
          continue;
        }
        auto free_slot = std::ranges::find(lock_indices, kBackingAtomicLockStripes);
        if (free_slot == lock_indices.end()) {
          atomic_rmw_discarded(discarded);
          return AtomicPageOutcome::Clipped;
        }
        *free_slot = index;
      }
    }
    std::ranges::sort(lock_indices);
    std::array<std::unique_lock<BackingStripeLock>, sizeof(uint64_t)> locks;
    size_t lock_count = 0;
    while (lock_count < lock_indices.size() &&
           lock_indices[lock_count] != kBackingAtomicLockStripes) {
      const size_t i = lock_count++;
      locks[i] = std::unique_lock(backing_atomic_mutex_at(lock_indices[i]));
    }

    // Aligned for the widest atomic a callback may form over it: atomic_ref
    // requires its referent to meet required_alignment, which a byte array does
    // not promise even where the stack happens to supply it.
    alignas(uint64_t) std::array<uint8_t, sizeof(uint64_t)> value{};
    for (size_t i = 0; i < span_count; ++i) {
      std::memcpy(value.data() + spans[i].value_offset, spans[i].host_ptr, spans[i].size);
    }
    fn(value.data());
    for (size_t i = 0; i < span_count; ++i) {
      std::memcpy(spans[i].host_ptr, value.data() + spans[i].value_offset, spans[i].size);
    }
    // Refused above unless the whole range is backed, so reaching here means
    // every byte landed.
    return AtomicPageOutcome::Complete;
  }

  /// @brief Apply strict atomic completion and fault policy to an already-locked PTE.
  template <typename F>
  CopyOutcome atomic_rmw_strict_mapped_page(const LegacyPageTableEntry &pte, uint64_t addr,
                                            uint32_t size, F &fn, uint32_t vmid) {
    auto discarded = [](uint8_t *) {};
    switch (atomic_rmw_mapped_page(pte, addr & PAGE_MASK, size, fn, discarded, addr, vmid)) {
    case AtomicPageOutcome::Complete:
      return CopyOutcome::Complete;
    case AtomicPageOutcome::Clipped:
      note_clipped_mapped_access("atomic", addr, size, vmid);
      note_rejected_identity_access(addr, vmid);
      return CopyOutcome::Faulted;
    case AtomicPageOutcome::Faulted:
      return CopyOutcome::Faulted;
    }
    return CopyOutcome::Faulted;
  }

  /// @brief Perform an atomic without admitting the sparse-memory fallback.
  /// @details Compatibility VM bindings use this path because a missing PTE is
  /// an unavailable address-space mapping, not anonymous simulator storage.
  template <typename F>
  CopyOutcome atomic_rmw_strict(uint64_t addr, uint32_t size, F &&fn, uint32_t vmid) {
    assert((size == sizeof(uint32_t) || size == sizeof(uint64_t)) &&
           "strict atomics are 4 or 8 bytes");
    assert((addr & (size - 1)) == 0 && "strict atomics must be naturally aligned");
    const FaultDispatch fault_dispatch(*this);
    if ((addr & PAGE_MASK) + size > PAGE_SIZE) {
      return CopyOutcome::Unavailable;
    }

    auto apply_identity = [&](bool passthrough) -> CopyOutcome {
      if (!passthrough) {
        return CopyOutcome::Unavailable;
      }
      if (addr == 0 || addr >= kUserSpaceLimit || size > kUserSpaceLimit - addr) {
        note_rejected_identity_access(addr, vmid);
        return CopyOutcome::Faulted;
      }
      auto *target = reinterpret_cast<uint8_t *>(addr);

      auto mapping_lock = rocjitsu::host_mapping_lock().lock_shared();
      if (addressable_prefix(target, size) != size) {
        const PageWritability writability = host_range_writability(target, size);
        mapping_lock.unlock();
        note_rejected_identity_access(addr, vmid, fault_cause_for(writability));
        return CopyOutcome::Faulted;
      }
      if (atomic_rmw_mapped(target, size, fn)) {
        return CopyOutcome::Complete;
      }
      mapping_lock.unlock();
      note_rejected_identity_access(addr, vmid, guarded_fault_cause());
      return CopyOutcome::Faulted;
    };

    if (vmid == 0) {
      return apply_identity(passthrough_for_vmid(vmid));
    }

    std::shared_lock vmid_lock(vmid_mutex_);
    const auto vmid_entry = vmid_table_.find(vmid);
    if (vmid_entry == vmid_table_.end()) {
      return CopyOutcome::Unavailable;
    }

    auto &entry = vmid_entry->second;
    std::shared_lock page_table_lock(*entry.mutex);
    const auto pte = entry.page_table->find(addr >> PAGE_SHIFT);
    if (pte != entry.page_table->end()) {
      return atomic_rmw_strict_mapped_page(pte->second, addr, size, fn, vmid);
    }

    if (entry.client_pid > 0 || entry.client_mem_fd.get() >= 0) {
      note_rejected_identity_access(addr, vmid, MemoryFaultCause::Indeterminate);
      return CopyOutcome::Faulted;
    }
    return apply_identity(entry.passthrough);
  }

  template <typename F> static void atomic_rmw_discarded(F &fn) {
    // Aligned for the widest atomic a callback may form over it: atomic_ref
    // requires its referent to meet required_alignment, which a byte array does
    // not promise even where the stack happens to supply it.
    alignas(uint64_t) std::array<uint8_t, sizeof(uint64_t)> value{};
    fn(value.data());
  }

  template <typename F> static void for_each_page_chunk(uint64_t addr, size_t len, F &&fn) {
    size_t offset = 0;
    while (offset < len) {
      const uint64_t ea = addr + offset;
      const size_t chunk = std::min(len - offset, PAGE_SIZE - (ea & PAGE_MASK));
      fn(ea, offset, chunk);
      offset += chunk;
    }
  }

  /// @brief Whether [addr, addr+size) stays inside the address space.
  /// @details A range that wraps past the end is a malformed request, not one
  /// waiting on a mapping: the page walks below add offsets to @p addr without
  /// rechecking, so a wrapped range would resume at zero and modify unrelated
  /// low memory while reporting that it completed. An empty range trivially
  /// fits and stays a no-op.
  static bool range_within_address_space(uint64_t addr, size_t size) {
    return size == 0 || size - 1 <= std::numeric_limits<uint64_t>::max() - addr;
  }

  /// @brief Walk page chunks of [addr, addr+len), stopping when @p fn says so.
  /// @details Like for_each_page_chunk(), but the callback returns false to end
  /// the walk. A faulted access must not be followed by further accesses:
  /// hardware stops the engine at the fault, so a payload that spans a good
  /// page, a faulted one and another good one must leave the last page alone.
  /// @return True when every chunk was visited.
  template <typename F> static bool for_each_page_chunk_until(uint64_t addr, size_t len, F &&fn) {
    size_t offset = 0;
    while (offset < len) {
      const uint64_t ea = addr + offset;
      const size_t chunk = std::min(len - offset, PAGE_SIZE - (ea & PAGE_MASK));
      if (!fn(ea, offset, chunk)) {
        return false;
      }
      offset += chunk;
    }
    return true;
  }

  /// @brief Whether @p pred holds for every page touched by [addr, addr+size).
  /// @details Shared spine of has_range_mapping() and is_range_mapped(), which
  /// differ only in their per-page predicate. Unlike for_each_page_chunk() this
  /// stops at the first page that fails, so a large unmapped range costs one
  /// page-table walk rather than one per 4 KiB. A zero size, or a range that
  /// wraps the address space, satisfies nothing.
  template <typename Pred> static bool every_page(uint64_t addr, size_t size, Pred &&pred) {
    if (size == 0 || size - 1 > std::numeric_limits<uint64_t>::max() - addr) {
      return false;
    }
    size_t offset = 0;
    while (offset < size) {
      const uint64_t ea = addr + offset;
      if (!pred(ea)) {
        return false;
      }
      offset += std::min(size - offset, PAGE_SIZE - (ea & PAGE_MASK));
    }
    return true;
  }

  static constexpr uint64_t kUserSpaceLimit = 0x800000000000ULL;

  /// @brief A passthrough page, reachable only through a checked operation.
  ///
  /// @details The bare address of an identity page is the hazard this whole
  /// path exists to contain, so it is not handed out. A copy holds the mapping
  /// lease through a guarded memcpy: interposed mapping changes cannot race it,
  /// while a mapping change outside the interposer becomes a reported refusal
  /// instead of a host fault. Only a caller that must return a pointer to
  /// someone else asks for one and pays a separate probe to get it.
  class IdentityPage {
  public:
    explicit IdentityPage(uint8_t *page, const LegacyAddressSpace &owner)
        : page_(page), owner_(owner) {}

    [[nodiscard]] bool read(size_t offset, void *dst, size_t len) const {
      return transfer(offset, dst, len, /*to_page=*/false);
    }

    [[nodiscard]] bool write(size_t offset, const void *src, size_t len) const {
      return transfer(offset, const_cast<void *>(src), len, /*to_page=*/true);
    }

    /// @brief Validate the complete destination before publishing a strict write.
    [[nodiscard]] bool write_strict(size_t offset, const void *src, size_t len,
                                    MemoryFaultCause &cause) const {
      if (page_ == nullptr) {
        cause = MemoryFaultCause::NotPresent;
        return false;
      }
      auto *target = page_ + offset;
      const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
      const PageWritability writability = host_range_writability(target, len);
      if (writability != PageWritability::Writable || addressable_prefix(target, len) != len) {
        cause = fault_cause_for(writability);
        return false;
      }
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
      // Tests publish ownership of host-backed device memory at the HSA API
      // boundary. Consume that publication before the simulated device writes
      // the page, then publish completion below for the host-side acquire.
      __tsan_acquire(page_);
#endif
      if (!owner_.copy_backing_bytes(reinterpret_cast<uintptr_t>(target), target,
                                     const_cast<void *>(src), len, true)) {
        cause = guarded_fault_cause();
        return false;
      }
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
      __tsan_release(page_);
#endif
      return true;
    }

    /// @brief Return a pointer proven READABLE, or null.
    ///
    /// @details Readability is all the probe establishes, so storing through the
    /// result is not sound: a PROT_READ page satisfies it and then faults the
    /// host on the write. Every operation that modifies memory goes through
    /// read()/write() instead, where the kernel answers the permission question
    /// by performing the access, or -- for atomics, which must modify in place --
    /// through the writability check that precedes them. This exists only for
    /// translate(), whose callers need an address they can hold; those that then
    /// write through it, the direct SDMA stores and the completion signals,
    /// still carry that risk and want converting to the checked writes.
    [[nodiscard]] uint8_t *read_valid_pointer(size_t offset, size_t len) const {
      if (page_ == nullptr || !identity_page_is_accessible(page_)) {
        return nullptr;
      }
      auto *candidate = page_ + offset;
      return addressable_prefix(candidate, len) == len ? candidate : nullptr;
    }

    [[nodiscard]] bool valid() const { return page_ != nullptr; }

    /// @brief Classify a failed write: readable pages refused it on protection.
    [[nodiscard]] MemoryFaultCause write_refusal_cause() const {
      return identity_page_is_accessible(page_) ? MemoryFaultCause::ReadOnly
                                                : MemoryFaultCause::NotPresent;
    }

  private:
    bool transfer(size_t offset, void *local_bytes, size_t len, bool to_page) const {
      if (page_ == nullptr) {
        return false;
      }
      if (addressable_prefix(page_ + offset, len) != len) {
        return false; // Sanitized builds still veto poisoned bytes.
      }
      const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
      __tsan_acquire(page_);
#endif
      const bool moved = owner_.copy_backing_bytes(reinterpret_cast<uintptr_t>(page_ + offset),
                                                   page_ + offset, local_bytes, len, to_page);
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
      // Publish the device side of the synchronous HSA ownership handoff.
      if (moved) {
        __tsan_release(page_);
      }
#endif
      if (!moved && !to_page) {
        std::memset(local_bytes, 0, len);
      }
      return moved;
    }

    uint8_t *page_ = nullptr;
    const LegacyAddressSpace &owner_;
  };

  /// @brief Report whether the host page behind an identity translation exists.
  ///
  /// @details Passthrough answers a translation miss by reinterpreting the GPU
  /// address as a host address. That is sound only while the address really is
  /// one. An address invented by a defect elsewhere in the simulator is not, and
  /// dereferencing it costs a host SIGSEGV or -- worse -- silently lands on an
  /// unrelated live allocation. Neither outcome is attributable to the GPU
  /// access that caused it, which is the whole problem: this class turns other
  /// components' bugs into host crashes.
  ///
  /// Recovery-enabled builds probe through the guarded host-access path;
  /// otherwise consult host mapping metadata. This reports failure for a hole,
  /// for a PROT_NONE reservation --
  /// the shape the ROCm runtime leaves behind when it reserves a VA aperture,
  /// and the shape an unresolved GPU VA most often lands in -- and for an
  /// address never mapped at all. It also works when a container security
  /// policy refuses process_vm_readv() even for the calling process. mincore()
  /// and msync() are cheaper but both report PROT_NONE as mapped, which is
  /// precisely the case worth catching.
  ///
  /// Page granularity is deliberate: a VMA never splits mid-page, so one probe
  /// settles the whole page, and every identity span this class hands out is
  /// bounded to a single page by its caller. In an ASan build the page's first
  /// byte may be allocator metadata even when the requested bytes are live, so
  /// consult the VMA instead of treating that unrelated poison as an absent
  /// mapping. The caller still checks the requested range itself.
  static bool identity_page_is_accessible(const uint8_t *page) {
    if (page == nullptr) {
      return false;
    }
#if defined(RJ_GPU_MEMORY_WITH_TSAN) || defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
    // Without recovery, an availability probe must not dereference an unknown
    // page. TSan also requires a metadata-only probe: touching an application
    // byte races host initialization. Actual transfers use the configured
    // host-access policy.
    const PageWritability writability = host_page_writability(page);
    return writability == PageWritability::Writable || writability == PageWritability::ReadOnly;
#else
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
    if (addressable_prefix(page, 1) != 1) {
      const PageWritability writability = host_page_writability(page);
      return writability == PageWritability::Writable || writability == PageWritability::ReadOnly;
    }
#endif
    uint8_t probe = 0;
    return rocjitsu::with_host_access_guard([&] { std::memcpy(&probe, page, sizeof(probe)); });
#endif
  }

  /// @brief Report whether every host page under [ptr, ptr+size) is writable.
  /// @details An access never spans more than two pages here -- callers bound it
  /// to one GPU page -- but a host extent need not be page-aligned, so the last
  /// byte can sit in the next VMA, which may carry different protection.
  static PageWritability host_range_writability(const uint8_t *ptr, size_t size) {
    if (ptr == nullptr || size == 0) {
      return PageWritability::Inaccessible;
    }
    const auto first = reinterpret_cast<uintptr_t>(ptr) & ~static_cast<uintptr_t>(PAGE_MASK);
    const auto last =
        reinterpret_cast<uintptr_t>(ptr + size - 1) & ~static_cast<uintptr_t>(PAGE_MASK);
    // A definite refusal outranks an indeterminate one: knowing that any page
    // of the range may not be written settles the access regardless of what
    // could not be established about the rest.
    bool indeterminate = false;
    for (uintptr_t page = first; page <= last; page += PAGE_SIZE) {
      const auto writability = host_page_writability(reinterpret_cast<const uint8_t *>(page));
      if (writability == PageWritability::Writable) {
        continue;
      }
      // A definite refusal settles the access and carries the cause the
      // runtime will read, so the first one wins over a page nothing could be
      // established about.
      if (writability != PageWritability::Indeterminate) {
        return writability;
      }
      indeterminate = true;
    }
    return indeterminate ? PageWritability::Indeterminate : PageWritability::Writable;
  }

  /// @brief Whether a page-table extent may be dereferenced for @p writing.
  ///
  /// @details Driver extents are answered without a syscall. Their backing is a
  /// memfd the driver created, mapped read-write and still holds open, so no
  /// other party can change its protection or unmap it, and probing it would
  /// add a per-page cost to the path that moves the most bytes -- the SDMA
  /// block copies, measured in megabytes -- to re-derive a fact that is true by
  /// construction.
  ///
  /// Application extents are the caller's own pages, reached through USERPTR or
  /// by identity. The application may mprotect or munmap them while a transfer
  /// is in flight, so these are probed: readability by the same one-byte
  /// process_vm_readv the identity path uses, and writability by the protection
  /// the kernel reports, since there is no non-destructive write probe.
  ///
  /// @pre The caller holds rocjitsu::host_mapping_lock() shared across this and
  /// the access it authorises, so the answer cannot go stale in between.
  /// @param[out] cause Set only when the extent is refused.
  /// @brief Whether an in-place modification of @p extent may proceed.
  ///
  /// @details Split atomics and strict writes that can cross a host-page or
  /// extent boundary need this before modifying any span. Single-page writes
  /// and naturally aligned atomics let the guarded host access report a fault
  /// on the first store, avoiding this syscall on the normal path. Driver
  /// extents are answered without asking, for the reason given above.
  ///
  /// @pre The caller holds rocjitsu::host_mapping_lock() shared across this and
  /// the modification it authorises.
  [[nodiscard]] static bool extent_is_writable(const LegacyHostExtent &extent,
                                               const uint8_t *target, size_t size,
                                               MemoryFaultCause &cause) {
    if (extent.owner == LegacyHostExtentOwner::Driver ||
        extent.owner == LegacyHostExtentOwner::DriverSealedRam) {
      return true;
    }
    const auto writability = host_range_writability(target, size);
    if (writability == PageWritability::Writable) {
      return true;
    }
    cause = fault_cause_for(writability);
    return false;
  }

  /// @brief Classify a fault the access guard absorbed.
  /// @details Only reached when an access already faulted, so the cost of
  /// asking the kernel what the protection is here is paid once per violation
  /// rather than once per access.
  static MemoryFaultCause guarded_fault_cause() {
    const auto *address = static_cast<const uint8_t *>(rocjitsu::last_guarded_fault_address());
    if (address == nullptr) {
      return MemoryFaultCause::NotPresent;
    }
    return fault_cause_for(host_range_writability(address, 1));
  }

  /// @brief Translate a refused writability answer into the fault it reports.
  static MemoryFaultCause fault_cause_for(PageWritability writability) {
    switch (writability) {
    case PageWritability::ReadOnly:
      return MemoryFaultCause::ReadOnly;
    case PageWritability::Indeterminate:
      return MemoryFaultCause::Indeterminate;
    case PageWritability::Inaccessible:
    case PageWritability::Writable:
      break;
    }
    // Writable reaches here only when the store was refused for a reason the
    // protection did not explain -- a poisoned region under ASan -- which is
    // not a page the access may use either.
    return MemoryFaultCause::NotPresent;
  }

  /// @brief Report whether a host page is present and may be stored through.
  ///
  /// @details A strict operation split across host pages or extents must prove
  /// every destination writable before touching the first one. There is no
  /// non-destructive syscall that answers "is this writable", so ask the kernel
  /// for its own record of the mapping instead. Single-page writes and direct
  /// atomics avoid this cost by attempting the guarded operation and converting
  /// a host protection fault into a GPU VM fault.
  ///
  /// The answer is deliberately not cached. Dating a cache to a counter the
  /// interposer bumps only covers mapping changes the interposer sees, and an
  /// address recycled by a change it missed reads back the old protection --
  /// which is a silent store through a read-only pointer, exactly the fault
  /// this exists to prevent, now with no diagnostic. A cache is only safe once
  /// the protection is metadata the driver owns rather than something the
  /// kernel is asked about after the fact.
  ///
  /// The caller must hold rocjitsu::host_mapping_lock() shared across this call and
  /// the store it authorises. Without that the application could revoke the
  /// protection in between, and the answer would describe a mapping that no
  /// longer exists.
  ///
  /// Every syscall here is issued raw. rocjitsu interposes open() and close(),
  /// and those hooks take the interposer's descriptor lock -- which a DRM
  /// GEM_VA ioctl already holds when it calls into the page table this runs
  /// under. Reaching them from here would close that cycle:
  ///   this path:  page table lock -> close() -> descriptor lock
  ///   GEM_VA:     descriptor lock -> map_pages() -> page table lock
  /// Nothing about reading procfs wants the hooks, so it does not call them.
  static PageWritability host_page_writability(const uint8_t *page, uintptr_t *vma_end = nullptr);

  inline static std::atomic<bool> proc_maps_open_failure_for_test_{false};

  // The extent whose host storage backs the whole in-page GPU span within one
  // host page, or nullptr.
  static const LegacyHostExtent *contiguous_extent(const LegacyPageTableEntry &pte, uint64_t addr,
                                                   size_t size) {
    const size_t offset = addr & PAGE_MASK;
    const LegacyHostExtent *extent = host_extent_at(pte, offset);
    if (!extent || !extent->host_ptr ||
        size > extent->host_backed_bytes - (offset - extent->gpu_page_offset)) {
      return nullptr;
    }
    const uint8_t *host = extent->host_ptr + (offset - extent->gpu_page_offset);
    if (size > PAGE_SIZE - (reinterpret_cast<uintptr_t>(host) & PAGE_MASK) ||
        addressable_prefix(host, size) != size) {
      return nullptr;
    }
    return extent;
  }

  // All lock owners must outlive the host fault guard.
  class BackingReadLocks {
  public:
    BackingStripeLock::RowLease lease;
    std::unique_lock<BackingLock> first;
    std::unique_lock<BackingLock> last;
  };

  // A resolved span stays in one host page and backing identity range.
  void read_backing_span(uint64_t address, uint8_t *host, void *local, size_t size,
                         BackingReadLocks &locks) const {
    const uintptr_t key = host_backing_key(reinterpret_cast<uintptr_t>(host));
    constexpr size_t granule = size_t{1} << kBackingAtomicGranuleShift;
    auto *dst = static_cast<uint8_t *>(local);
    for (size_t off = 0; off < size;) {
      const size_t chunk = transactions_.chunk_size(address + off, size - off);
      const uintptr_t current = key + off;
      if (chunk > granule - (current % granule) || !locks.lease.try_admit(current)) {
        // A split transaction still takes both backing stripes in sorted order.
        locks.lease.release();
        copy_backing_transactions(address + off, host + off, dst + off, size - off, false,
                                  locks.first, locks.last);
        return;
      }
      if (chunk == kMaxMemoryTransactionBytes) {
        std::memcpy(dst + off, host + off, kMaxMemoryTransactionBytes);
      } else {
        std::memcpy(dst + off, host + off, chunk);
      }
      off += chunk;
    }
  }

  void copy_sealed_row(uint64_t address, uint8_t *host, void *local, size_t size,
                       BackingReadLocks &locks) const {
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
    void *host_page = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(host) &
                                               ~static_cast<uintptr_t>(PAGE_MASK));
    __tsan_acquire(host_page);
#endif
    read_backing_span(address, host, local, size, locks);
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
    __tsan_release(host_page);
#endif
  }

  struct ResolvedRead {
    uint64_t address;
    uint8_t *host;
    size_t offset;
    uint32_t bytes;
    bool sealed;
  };

  // Keep lock owners and the completed prefix outside the host fault guard.
  size_t copy_guarded_spans(const VmLocalGrantView &grant, std::span<const ResolvedRead> spans,
                            std::span<std::byte> dst, BackingReadLocks &locks) const {
    volatile size_t completed = 0;
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
    // The page acquired for the row in flight, kept in memory so that a
    // recovered fault can still release it.
    void *volatile acquired_page = nullptr;
#endif
    static_cast<void>(rocjitsu::with_host_access_guard([&] {
      std::array<uint8_t, GpuVmAccess::kMaxContiguousBytes> staging;
      for (const auto &span : spans) {
        if (!grant.covers(span.address, span.bytes)) {
          return;
        }
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
        void *host_page = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(span.host) &
                                                   ~static_cast<uintptr_t>(PAGE_MASK));
        acquired_page = host_page;
        __tsan_acquire(host_page);
#endif
        read_backing_span(span.address, span.host, staging.data(), span.bytes, locks);
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
        __tsan_release(host_page);
        acquired_page = nullptr;
#endif
        std::memcpy(dst.data() + span.offset, staging.data(), span.bytes);
        completed = completed + 1;
      }
    }));
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
    if (void *page = acquired_page) {
      __tsan_release(page);
    }
#endif
    return completed;
  }

  static size_t addressable_prefix(const uint8_t *ptr, size_t len) {
    if (ptr == nullptr) {
      return 0;
    }
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
    if (auto *poisoned = static_cast<const uint8_t *>(
            __asan_region_is_poisoned(const_cast<uint8_t *>(ptr), len))) {
      return static_cast<size_t>(poisoned - ptr);
    }
#endif
    return len;
  }

  static std::pair<uint8_t *, size_t> addressable_range_containing(uint8_t *base, size_t len,
                                                                   uint8_t *address) {
    if (base == nullptr || address < base || static_cast<size_t>(address - base) >= len) {
      return {nullptr, 0};
    }
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
    len = heap_allocation_bounded_length(base, len);
    if (static_cast<size_t>(address - base) >= len) {
      return {nullptr, 0};
    }
    if (__asan_address_is_poisoned(address)) {
      return {nullptr, 0};
    }
    auto *begin = address;
    constexpr size_t kBackwardProbeBytes = 4096;
    while (begin > base) {
      auto *chunk_begin = begin - std::min<size_t>(begin - base, kBackwardProbeBytes);
      if (__asan_region_is_poisoned(chunk_begin, begin - chunk_begin) == nullptr) {
        begin = chunk_begin;
        continue;
      }
      while (begin > chunk_begin && !__asan_address_is_poisoned(begin - 1)) {
        --begin;
      }
      break;
    }
    auto *limit = base + len;
    auto *end = address + addressable_prefix(address, limit - address);
    return {begin, static_cast<size_t>(end - begin)};
#else
    return {base, len};
#endif
  }

  template <typename F>
  static void for_each_bounded_addressable_span(uint8_t *base, size_t len, F &&fn) {
    if (base == nullptr || len == 0) {
      return;
    }
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
    size_t offset = 0;
    while (offset < len) {
      auto *poisoned =
          static_cast<uint8_t *>(__asan_region_is_poisoned(base + offset, len - offset));
      if (poisoned == nullptr) {
        fn(offset, len - offset);
        break;
      }
      const size_t poisoned_offset = poisoned - base;
      if (offset < poisoned_offset) {
        fn(offset, poisoned_offset - offset);
      }
      offset = poisoned_offset;
      while (offset < len && __asan_address_is_poisoned(base + offset)) {
        ++offset;
      }
    }
#else
    fn(0, len);
#endif
  }

  template <typename F> static void for_each_addressable_span(uint8_t *base, size_t len, F &&fn) {
    if (base == nullptr || len == 0) {
      return;
    }
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
    len = heap_allocation_bounded_length(base, len);
#endif
    for_each_bounded_addressable_span(base, len, std::forward<F>(fn));
  }

  static size_t heap_allocation_bounded_length([[maybe_unused]] uint8_t *base, size_t len) {
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
    // A fully addressable range cannot cross an ASan heap allocation boundary:
    // heap redzones are poisoned. Clean shadow also covers memory owned by
    // external allocators, where the declared mapping is the available bound.
    if (__asan_region_is_poisoned(base, len) == nullptr) {
      return len;
    }
    std::array<char, 1> name{};
    void *region_address = nullptr;
    size_t region_size = 0;
    const char *region_kind =
        __asan_locate_address(base, name.data(), name.size(), &region_address, &region_size);
    // GCC's ASan can report stack-variable metadata from the current thread for
    // an address on another thread's stack. Its global shadow remains accurate,
    // so only use allocator metadata to bound actual heap allocations.
    const auto base_address = reinterpret_cast<uintptr_t>(base);
    const auto region_begin = reinterpret_cast<uintptr_t>(region_address);
    if (region_kind != nullptr && std::strcmp(region_kind, "heap") == 0 &&
        region_address != nullptr && base_address >= region_begin &&
        base_address - region_begin < region_size) {
      return std::min(len, region_size - (base_address - region_begin));
    }
#endif
    return len;
  }

  class VmidEntry {
  public:
    LegacyPageTable *page_table = nullptr;
    util::DistributedSharedMutex *mutex = nullptr;
    pid_t client_pid = 0;
    /// Debugger-authorized /proc/<target>/mem fd, or empty.
    util::UniqueHandle client_mem_fd;
    const uint64_t *generation = nullptr;
    std::shared_ptr<util::DistributedSharedMutex> request_mutex;
    std::shared_ptr<LegacyPageTableCacheState> page_table_cache_state;
    bool passthrough = false;
    MemoryFaultReporter *fault_reporter = nullptr;
  };

  /// @brief Update a VMID binding while excluding an in-progress MTYPE lookup.
  /// @details The lease is acquired without holding vmid_mutex_, then the
  /// binding is revalidated under the exclusive VMID lock. This prevents a
  /// replacement or removal from overtaking an active lookup without
  /// introducing a lock-order cycle.
  template <typename F> void update_vmid_registration(uint32_t pid, F &&update) {
    while (true) {
      std::shared_ptr<util::DistributedSharedMutex> request_mutex;
      {
        std::shared_lock lock(vmid_mutex_);
        auto it = vmid_table_.find(pid);
        if (it != vmid_table_.end()) {
          request_mutex = it->second.request_mutex;
        }
      }

      std::unique_lock<util::DistributedSharedMutex> request_lock;
      if (request_mutex) {
        request_lock = std::unique_lock(*request_mutex);
      }

      std::unique_lock lock(vmid_mutex_);
      auto it = vmid_table_.find(pid);
      const auto current_request_mutex =
          it != vmid_table_.end() ? it->second.request_mutex : nullptr;
      if (current_request_mutex != request_mutex) {
        continue;
      }

      if (it != vmid_table_.end() && it->second.page_table_cache_state) {
        it->second.page_table_cache_state->invalidate_and_wait();
      }
      if (update(it)) {
        ++vmid_registry_generation_;
      }
      return;
    }
  }

  class PteReaderGuard {
  public:
    PteReaderGuard(const LegacyPageTableCacheState &state, uint64_t generation)
        : state_(state.try_acquire(generation) ? &state : nullptr) {}
    PteReaderGuard(const PteReaderGuard &) = delete;
    PteReaderGuard &operator=(const PteReaderGuard &) = delete;
    ~PteReaderGuard() {
      if (state_) {
        state_->release();
      }
    }
    explicit operator bool() const { return state_ != nullptr; }

  private:
    const LegacyPageTableCacheState *state_;
  };

  class PteCache {
  public:
    const LegacyAddressSpace *memory = nullptr;
    uint64_t memory_instance = 0;
    uint32_t vmid = 0;
    uint64_t registry_generation = 0;
    uint64_t page_key = 0;
    uint64_t generation = 0;
    bool found = false;
    LegacyPageTableEntry pte;
    LegacyPageTable *page_table = nullptr;
    util::DistributedSharedMutex *mutex = nullptr;
    const uint64_t *generation_ptr = nullptr;
    std::shared_ptr<LegacyPageTableCacheState> page_table_cache_state;
    uint64_t page_table_cache_generation = 0;
  };

  class PteCacheSet {
  public:
    struct Coverage {
      // Legacy memory instance whose PTEs established the mapping.
      uint64_t memory = 0;
      // Page-table policy generation under which the run was observed.
      uint64_t generation = 0;
      // First GPU byte covered by the run.
      uint64_t begin = 0;
      // Exclusive end of the covered GPU run.
      uint64_t end = 0;
      // Process address space containing the run.
      uint32_t vmid = 0;
      // Retains the policy epoch used to validate cached coverage.
      std::shared_ptr<LegacyPageTableCacheState> policies;
      // Driver-owned mappings have stable write permissions.
      bool driver_owned = false;
      // First host byte, or zero when the run is not contiguous on the host.
      uintptr_t host_begin = 0;
    };
    static constexpr size_t kEntryCount = 64;
    static_assert((kEntryCount & (kEntryCount - 1)) == 0);
    std::array<PteCache, kEntryCount> entries;
    // Local ingress coverage shares the PTE cache's command/worker lifetime.
    std::array<Coverage, 8> coverage_runs;
    // Round-robin replacement position in coverage_runs.
    unsigned next_coverage = 0;
    // The last admitted run usually supplies the following backing reads.
    unsigned current_coverage = 0;
  };

  /// @brief The command's PTE cache, or this worker thread's persistent cache.
  /// @details glibc carves static TLS out of every thread's stack, including
  /// application threads that never touch emulated memory, so the cache lives
  /// on the heap. A thread_local block per template instantiation once made
  /// glibc refuse a 64 KiB thread stack in any process that preloads rocJITsu.
  static PteCacheSet &thread_pte_caches() {
    if (scoped_pte_caches_) {
      if (!*scoped_pte_caches_) {
        *scoped_pte_caches_ = std::make_unique<PteCacheSet>();
      }
      return **scoped_pte_caches_;
    }
    thread_local std::unique_ptr<PteCacheSet> caches;
    if (!caches) {
      caches = std::make_unique<PteCacheSet>();
    }
    return *caches;
  }

#if defined(RJ_GPU_MEMORY_WITH_ASAN)
  /// @brief Test-only callback invoked while page-table and VMID locks are released.
  using AsanPageTableUnlockedHook = std::function<void()>;
#endif

  static bool backs_full_page(const LegacyHostExtent &extent) {
    return extent.host_ptr && extent.gpu_page_offset == 0 && extent.host_backed_bytes == PAGE_SIZE;
  }

  static const LegacyHostExtent *host_extent_at(const LegacyPageTableEntry &pte,
                                                size_t page_offset) {
    for (const auto &extent : pte.host_extents) {
      if (page_offset >= extent.gpu_page_offset &&
          page_offset - extent.gpu_page_offset < extent.host_backed_bytes) {
        return &extent;
      }
    }
    return nullptr;
  }

  static const LegacyHostExtent *host_extent_starting_at_page(const LegacyPageTableEntry &pte) {
    return !pte.host_extents.empty() && pte.host_extents.front().gpu_page_offset == 0
               ? &pte.host_extents.front()
               : nullptr;
  }

  static const LegacyHostExtent *host_extent_ending_at_page(const LegacyPageTableEntry &pte) {
    if (pte.host_extents.empty()) {
      return nullptr;
    }
    const auto &extent = pte.host_extents.back();
    return extent.gpu_page_offset + extent.host_backed_bytes == PAGE_SIZE ? &extent : nullptr;
  }

  template <typename F>
  static size_t for_each_mapped_span(const LegacyPageTableEntry &pte, size_t access_begin,
                                     size_t len, F &&fn) {
    const size_t access_end = access_begin + len;
    size_t mapped_bytes = 0;
    for (const auto &extent : pte.host_extents) {
      const size_t extent_begin = extent.gpu_page_offset;
      const size_t extent_end = extent_begin + extent.host_backed_bytes;
      const size_t overlap_begin = std::max(access_begin, extent_begin);
      const size_t overlap_end = std::min(access_end, extent_end);
      if (overlap_begin >= overlap_end) {
        continue;
      }
      auto *host_begin = extent.host_ptr + (overlap_begin - extent_begin);
      for_each_bounded_addressable_span(host_begin, overlap_end - overlap_begin,
                                        [&](size_t span_offset, size_t span_size) {
                                          mapped_bytes += span_size;
                                          fn(overlap_begin - access_begin + span_offset,
                                             host_begin + span_offset, span_size, extent);
                                        });
    }
    return mapped_bytes;
  }

  void note_clipped_mapped_access(const char *operation, uint64_t addr, size_t size,
                                  uint32_t vmid) const {
    ++thread_faults_.clipped_accesses;
    const uint64_t count = clipped_mapped_accesses_.fetch_add(1, std::memory_order_relaxed) + 1;
    util::Logger::vm("GPU memory ", operation, " clipped: addr=0x", std::hex, addr, std::dec,
                     " size=", size, " vmid=", vmid, " count=", count);
  }

  /// @brief Deliver any fault recorded during an access, after locks release.
  ///
  /// @details Reporting reaches the driver, which takes its process table lock;
  /// registering a process takes that lock and then this class's VMID lock. A
  /// translation miss discovers the fault while holding the VMID lock, so
  /// reporting from there would close the cycle -- a reopen racing an old
  /// process's faulting access would deadlock. Recording the fault and
  /// delivering it from a guard declared before the locks keeps the two orders
  /// from ever meeting.
  class FaultDispatch {
  public:
    explicit FaultDispatch(const LegacyAddressSpace &memory) : memory_(memory) {}
    FaultDispatch(const FaultDispatch &) = delete;
    FaultDispatch &operator=(const FaultDispatch &) = delete;
    ~FaultDispatch() {
      if (thread_faults_.pending.armed) [[unlikely]] {
        memory_.deliver_pending_fault();
      }
    }

  private:
    const LegacyAddressSpace &memory_;
  };

  RJ_NOINLINE void deliver_pending_fault() const {
    const PendingFault pending = thread_faults_.pending;
    thread_faults_.pending.armed = false;
    if (pending.vmid == 0) {
      return;
    }
    MemoryFaultReporter *reporter = nullptr;
    {
      std::shared_lock lock(vmid_mutex_);
      auto entry = vmid_table_.find(pending.vmid);
      if (entry != vmid_table_.end()) {
        reporter = entry->second.fault_reporter;
      }
    }
    if (reporter != nullptr) {
      reporter->report_memory_fault(pending.vmid, pending.addr, pending.cause);
    }
  }

  /// @brief Record a translation that resolved to an inaccessible identity page.
  /// @details Warn rather than trace: this always means the GPU address was
  /// never valid, and the access that follows reads zeros or is dropped. Left
  /// silent it would surface far away from its cause -- as wrong results, or as
  /// a wait on a completion signal that is never written.
  void note_rejected_identity_access(uint64_t addr, uint32_t vmid,
                                     MemoryFaultCause cause = MemoryFaultCause::NotPresent) const {
    ++thread_faults_.identity_faults;
    const uint64_t count = rejected_identity_accesses_.fetch_add(1, std::memory_order_relaxed) + 1;
    // One bad address is rarely reached once: a wave re-executing the access
    // that produced it, across every lane, turns an unconditional warning into
    // millions of identical lines that bury the first one. Report at powers of
    // two so the opening occurrence is immediate, later ones stay visible, and
    // the total stays logarithmic in the damage.
    if ((count & (count - 1)) == 0) {
      util::Logger::warn("GPU memory access rejected: address 0x", std::hex, addr, std::dec,
                         cause == MemoryFaultCause::ReadOnly ? " is not writable"
                         : cause == MemoryFaultCause::Indeterminate
                             ? " was refused for an undetermined reason"
                             : " has no host page",
                         " (vmid=", vmid, " count=", count, ")");
    }

    // Raise it as a fault against the owning process, the way hardware would --
    // but not from here, which may hold translation locks the driver's own
    // lock order runs against. Arm it for the guard to deliver. Arming is
    // unthrottled where the log is not: the runtime coalesces repeats on one
    // event, and suppressing them here would instead hide a later, different
    // fault. VMID zero is the host/driver/test entry point and owns no process,
    // so there is nobody to fault.
    if (vmid == 0) {
      return;
    }
    thread_faults_.pending = {true, addr, vmid, cause};
  }

  /// @brief Walk a VMID page table with a generation-keyed thread-local cache.
  /// @details A mapped-PTE callback runs while both VMID registration and the
  /// selected page table are shared-locked or a copied-PTE admission is held.
  /// Each admission ends when its callback returns. Miss callbacks and ASan allocator
  /// queries run without either lock. After an unlocked query, the VMID binding
  /// and exact PTE contents are revalidated before the bounded copy is published.
  /// Addressability checks in the mapped-span helpers remain the final guard
  /// against host-allocation reuse that preserves identical PTE contents.
  template <typename F>
  auto cached_walk(uint64_t addr, uint32_t vmid, PteCache &cache,
                   F &&fn) const -> std::invoke_result_t<F, const LegacyPageTableEntry *> {
    const uint64_t page_key = addr >> PAGE_SHIFT;

    // Cached PTEs are immutable copies. A two-check admission against the
    // retained process state lets a hit avoid both page-table reader locks;
    // mutation advances the generation before draining admitted readers. The
    // admission covers only this callback, never the surrounding quantum.
    if (cache.memory == this && cache.memory_instance == instance_id_ && cache.vmid == vmid &&
        cache.page_key == page_key && cache.found && cache.page_table_cache_state) {
      if (const PteReaderGuard guard{*cache.page_table_cache_state,
                                     cache.page_table_cache_generation}) {
        return fn(&cache.pte);
      }
    }

#if defined(RJ_GPU_MEMORY_WITH_ASAN)
    size_t metadata_retries = 0;
#endif
    bool allow_cache_hit = true;
    while (true) {
      std::shared_lock vmid_lock(vmid_mutex_);
      const uint64_t registry_generation = vmid_registry_generation_;
      const bool cached_table =
          cache.memory == this && cache.memory_instance == instance_id_ && cache.vmid == vmid &&
          cache.registry_generation == registry_generation && cache.page_table && cache.mutex;
      LegacyPageTable *page_table = cache.page_table;
      util::DistributedSharedMutex *page_table_mutex = cache.mutex;
      const uint64_t *generation_ptr = cache.generation_ptr;
      std::shared_ptr<LegacyPageTableCacheState> page_table_cache_state;
      if (!cached_table) {
        auto vmid_entry = vmid_table_.find(vmid);
        if (vmid_entry == vmid_table_.end()) {
          cache = {};
          vmid_lock.unlock();
          return fn(nullptr);
        }
        page_table = vmid_entry->second.page_table;
        page_table_mutex = vmid_entry->second.mutex;
        generation_ptr = vmid_entry->second.generation;
        page_table_cache_state = vmid_entry->second.page_table_cache_state;
      } else if constexpr (kCheckAsanBacking) {
        // Keep a separate owner across the unlocked allocator query below.
        page_table_cache_state = cache.page_table_cache_state;
      }

      std::shared_lock page_table_lock(*page_table_mutex);
      uint64_t generation = generation_ptr ? *generation_ptr : 0;
      auto publish_cache = [&](bool found) {
        // A refill under both locks can keep the registration and admission
        // state already owned by this slot.
        if (!cached_table || kCheckAsanBacking) {
          cache.memory = this;
          cache.memory_instance = instance_id_;
          cache.vmid = vmid;
          cache.registry_generation = registry_generation;
          cache.page_table = page_table;
          cache.mutex = page_table_mutex;
          cache.generation_ptr = generation_ptr;
          cache.page_table_cache_state = std::move(page_table_cache_state);
        }
        cache.page_key = page_key;
        cache.generation = generation;
        cache.found = found;
        cache.page_table_cache_generation =
            cache.page_table_cache_state ? cache.page_table_cache_state->generation() : 0;
      };
      const bool cached_page = allow_cache_hit && cached_table && generation_ptr &&
                               cache.generation == generation && cache.page_key == page_key;
      if (cached_page) {
        // A no-op mutation revokes admissions without changing the PTE. Renew
        // the copied entry's admission generation while both locks are held.
        publish_cache(cache.found);
        if (cache.found) {
          return fn(&cache.pte);
        }
        page_table_lock.unlock();
        vmid_lock.unlock();
        return fn(nullptr);
      }
      allow_cache_hit = false;

      auto it = page_table->find(page_key);
      if (it == page_table->end()) {
        cache.pte = {};
        publish_cache(false);
        // A miss exposes no page-table storage. Release this lock before a
        // passthrough callback performs any ASan allocator query.
        page_table_lock.unlock();
        vmid_lock.unlock();
        return fn(nullptr);
      }
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
      LegacyPageTableEntry candidate = it->second;
      const LegacyPageTableEntry raw_pte = candidate;
      // AMD's ASan address lookup may consult ROCr for device allocations.
      // Drop the page-table lock around that external query, then validate the
      // copied PTE before exposing its host pointers to the callback.
      page_table_lock.unlock();
      vmid_lock.unlock();
      run_asan_page_table_unlocked_hook();
      for (auto &extent : candidate.host_extents) {
        extent.host_backed_bytes =
            heap_allocation_bounded_length(extent.host_ptr, extent.host_backed_bytes);
      }

      vmid_lock.lock();
      if (vmid_registry_generation_ != registry_generation) {
        cache = {};
        if (++metadata_retries < kMaxMetadataRetries) {
          continue;
        }

        // Unrelated VMID churn consumes the same bounded retry budget as a
        // target remap. Re-resolve the target registration under its locks so
        // this access remains fail-closed without turning a live mapping into
        // a passthrough miss.
        auto current_vmid_entry = vmid_table_.find(vmid);
        if (current_vmid_entry == vmid_table_.end()) {
          vmid_lock.unlock();
          return fn(nullptr);
        }
        auto *current_page_table = current_vmid_entry->second.page_table;
        std::shared_lock current_page_table_lock(*current_vmid_entry->second.mutex);
        auto current_pte = current_page_table->find(page_key);
        if (current_pte == current_page_table->end()) {
          current_page_table_lock.unlock();
          vmid_lock.unlock();
          return fn(nullptr);
        }
        candidate = current_pte->second;
        for (auto &extent : candidate.host_extents) {
          extent.host_backed_bytes = 0;
        }
        return fn(&candidate);
      }
      page_table_lock.lock();
      const bool generation_unchanged = generation_ptr && *generation_ptr == generation;
      bool mapping_changed = !generation_unchanged;
      if (mapping_changed) {
        it = page_table->find(page_key);
        mapping_changed = it == page_table->end() || it->second != raw_pte;
      }
      if (mapping_changed) {
        if (++metadata_retries < kMaxMetadataRetries) {
          continue;
        }

        // Preserve mapped-page identity while preventing access through bounds
        // that could not be validated under continuous remapping.
        if (it == page_table->end()) {
          cache.pte = {};
          publish_cache(false);
          page_table_lock.unlock();
          vmid_lock.unlock();
          return fn(nullptr);
        }
        candidate = it->second;
        for (auto &extent : candidate.host_extents) {
          extent.host_backed_bytes = 0;
        }
        // Use the fail-closed bounds for this access only. Publishing this
        // synthetic PTE would make later accesses reuse zero-length extents
        // after remapping has stopped.
        cache = {};
        return fn(&candidate);
      }
      if (generation_ptr) {
        generation = *generation_ptr;
      }
      // Allocator bounds can change without a PTE mutation when a pool reuses
      // the same mapped page. Keep shortened bounds local to this access.
      if (candidate != raw_pte) {
        cache = {};
        return fn(&candidate);
      }
      cache.pte = std::move(candidate);
#else
      // Reuse the extent buffer. Finish any allocation before replacing the
      // old slot's policy or page identity.
      cache.pte.host_extents = it->second.host_extents;
      cache.pte.mtype = it->second.mtype;
#endif
      publish_cache(true);
      return fn(&cache.pte);
    }
  }

#if defined(RJ_GPU_MEMORY_WITH_ASAN)
  void run_asan_page_table_unlocked_hook() const {
    if (auto *hook = asan_page_table_unlocked_hook_.load(std::memory_order_acquire)) {
      (*hook)();
    }
  }
#endif

  /// @brief Resolve @p addr to either a page-table entry or an identity page.
  ///
  /// @details These two branches are the only places an identity host pointer is
  /// created, so validating here is what keeps every consumer honest --
  /// translate(), read_mapped(), write_mapped() and the span copies all inherit
  /// it, and find_host_range()'s VMID-zero range is
  /// exactly the page validated here. A page-table hit is left alone: those
  /// pointers address driver-owned memfd mappings and are valid by
  /// construction, so probing them would buy nothing and cost a syscall.
  template <typename F> bool with_page_mapping(uint64_t addr, uint32_t vmid, F &&fn) const {
    if (vmid == 0) {
      auto *page = reinterpret_cast<uint8_t *>(addr & ~PAGE_MASK);
      if (!passthrough_for_vmid(vmid) || addr >= kUserSpaceLimit || page == nullptr) {
        return false;
      }
      return fn(nullptr, IdentityPage(page, *this));
    }

    PteCacheSet &caches = thread_pte_caches();
    const uint64_t page = addr >> PAGE_SHIFT;
    const uint64_t cache_key =
        page ^ (page >> 6) ^ (page >> 12) ^ (static_cast<uint64_t>(vmid) * 0x9e3779b97f4a7c15ULL);
    PteCache &cache = caches.entries[cache_key & (PteCacheSet::kEntryCount - 1)];
    return cached_walk(addr, vmid, cache, [&](const LegacyPageTableEntry *pte) {
      if (pte) {
        if (pte->host_extents.empty()) {
          return false;
        }
        return fn(pte, IdentityPage(nullptr, *this));
      }
      if (passthrough_for_vmid(vmid) && addr < kUserSpaceLimit) {
        auto *page = reinterpret_cast<uint8_t *>(addr & ~PAGE_MASK);
        if (page == nullptr) {
          return false;
        }
        return fn(nullptr, IdentityPage(page, *this));
      }
      return false;
    });
  }

  bool read_mapped(uint64_t addr, void *dst, size_t len, uint32_t vmid) const {
    const FaultDispatch fault_dispatch(*this);
    if ((addr & PAGE_MASK) + len > PAGE_SIZE) {
      return false;
    }
    std::memset(dst, 0, len);
    return with_page_mapping(addr, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage page) {
      const size_t access_begin = addr & PAGE_MASK;
      if (pte) {
        // Held across the span walk and the copies for the same reason
        // copy_mapped_span() holds it: a USERPTR-backed extent belongs to
        // the application, which can revoke it, and the interposer takes
        // this exclusively around the syscalls that do.
        const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
        bool copied = true;
        const size_t mapped_bytes = for_each_mapped_span(
            *pte, access_begin, len,
            [&](size_t value_offset, uint8_t *host_ptr, size_t span_size,
                const LegacyHostExtent &) {
              if (copied) {
                copied = copy_backing_bytes(addr + value_offset, host_ptr,
                                            static_cast<uint8_t *>(dst) + value_offset, span_size,
                                            false);
              }
            });
        if (!copied) {
          // The destination was zeroed before the walk and whatever landed
          // before the fault is discarded with it: bytes read out of a page
          // that then vanished are not the memory the caller asked for.
          std::memset(dst, 0, len);
          note_rejected_identity_access(addr, vmid, guarded_fault_cause());
          return false;
        }
        if (mapped_bytes != len) {
          note_clipped_mapped_access("read", addr, len, vmid);
        }
        return true;
      }
      if (page.read(access_begin, dst, len)) {
        return true;
      }
      note_rejected_identity_access(addr, vmid);
      return false;
    });
  }

  bool write_mapped(uint64_t addr, const void *src, size_t len, uint32_t vmid) {
    const FaultDispatch fault_dispatch(*this);
    if ((addr & PAGE_MASK) + len > PAGE_SIZE) {
      return false;
    }
    return with_page_mapping(addr, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage page) {
      const size_t access_begin = addr & PAGE_MASK;
      if (pte) {
        // Held across the span walk and the copies for the same reason
        // copy_mapped_span() holds it: a USERPTR-backed extent belongs to
        // the application, which can revoke it, and the interposer takes
        // this exclusively around the syscalls that do.
        const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
        bool copied = true;
        const size_t mapped_bytes = for_each_mapped_span(
            *pte, access_begin, len,
            [&](size_t value_offset, uint8_t *host_ptr, size_t span_size,
                const LegacyHostExtent &) {
              if (copied) {
                copied = copy_backing_bytes(
                    addr + value_offset, host_ptr,
                    const_cast<uint8_t *>(static_cast<const uint8_t *>(src)) + value_offset,
                    span_size, true);
              }
            });
        if (!copied) {
          // Whatever preceded the faulting byte has already been stored,
          // which is what hardware does when a transfer walks into a page
          // that is not there. The access is reported as faulted rather
          // than as the prefix that happened to land.
          note_rejected_identity_access(addr, vmid, guarded_fault_cause());
          return false;
        }
        if (mapped_bytes != len) {
          note_clipped_mapped_access("write", addr, len, vmid);
        }
        return true;
      }
      if (page.write(access_begin, src, len)) {
        return true;
      }
      note_rejected_identity_access(addr, vmid, page.write_refusal_cause());
      return false;
    });
  }

  static TranslationPolicy mapped_translation_policy(uint64_t addr,
                                                     const LegacyPageTableEntry &pte) {
    const size_t offset = addr & PAGE_MASK;
    TranslationPolicy policy{.contiguous_bytes = PAGE_SIZE - offset, .mtype = pte.mtype};
    if (const LegacyHostExtent *extent = host_extent_at(pte, offset)) {
      policy.contiguous_bytes = std::min(
          policy.contiguous_bytes, extent->gpu_page_offset + extent->host_backed_bytes - offset);
    }
    return policy;
  }

  CopyOutcome finish_strict_copy(uint64_t addr, void *bytes, size_t size, uint32_t vmid,
                                 bool into_memory, const FaultScope &faults) const {
    if (faults.observed()) {
      return CopyOutcome::Faulted;
    }
    if (vmid > 0 && has_client_backing(vmid)) {
      if (into_memory ? write_client_memory(addr, bytes, size, vmid)
                      : read_client_memory(addr, bytes, size, vmid)) {
        return CopyOutcome::Complete;
      }
      if (!into_memory) {
        std::memset(bytes, 0, size);
      }
      note_rejected_identity_access(
          addr, vmid, into_memory ? MemoryFaultCause::Indeterminate : MemoryFaultCause::NotPresent);
      return CopyOutcome::Faulted;
    }
    if (has_page_mapping(addr, vmid)) {
      note_clipped_mapped_access(into_memory ? "write" : "read", addr, size, vmid);
      note_rejected_identity_access(addr, vmid);
      return CopyOutcome::Faulted;
    }
    if (passthrough_for_vmid(vmid) &&
        (addr == 0 || addr >= kUserSpaceLimit || size > kUserSpaceLimit - addr)) {
      note_rejected_identity_access(addr, vmid);
      return CopyOutcome::Faulted;
    }
    return CopyOutcome::Unavailable;
  }

  template <bool IntoMemory>
  LegacyTransferStep transfer_step(uint64_t addr, void *bytes, size_t remaining,
                                   uint32_t vmid) const {
    const FaultDispatch fault_dispatch(*this);
    const FaultScope faults;
    if (!range_within_address_space(addr, remaining)) {
      note_rejected_identity_access(addr, vmid);
      return {.outcome = CopyOutcome::Faulted};
    }
    if (remaining == 0) {
      return {.outcome = CopyOutcome::Complete};
    }
    const size_t chunk = std::min(remaining, PAGE_SIZE - (addr & PAGE_MASK));
    // Allocate staging before any mapping admission. A failed physical read
    // leaves its destination unchanged, including a guarded host-access fault.
    std::array<uint8_t, kMaxMemoryTransactionBytes> inline_staged;
    std::vector<uint8_t> large_staged;
    void *copy_bytes = bytes;
    if constexpr (!IntoMemory) {
      if (chunk <= inline_staged.size()) {
        copy_bytes = inline_staged.data();
      } else {
        large_staged.resize(chunk);
        copy_bytes = large_staged.data();
      }
    }
    bool policy_fault = false;
    const auto read_page = [&](uint8_t *host) {
      const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
      return addressable_prefix(host, chunk) == chunk &&
             copy_backing_span(addr, 0, host, copy_bytes, chunk, vmid, false);
    };
    const auto copy = [&] {
      if constexpr (!IntoMemory && !kCheckAsanBacking) {
        if (vmid != 0) {
          // Ingress remembers contiguous runs of complete pages. Pin their
          // copied PTE generation across the same guarded copy as a page hit.
          const auto &cache = thread_pte_caches();
          const auto &run = cache.coverage_runs[cache.current_coverage];
          if (run.memory == instance_id_ && run.vmid == vmid && run.host_begin &&
              run.begin <= addr && addr < run.end) {
            if (const PteReaderGuard guard{*run.policies, run.generation}) {
              return read_page(reinterpret_cast<uint8_t *>(run.host_begin + (addr - run.begin)));
            }
          }
        }
      }
      return with_page_mapping(addr, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage page) {
        if constexpr (!IntoMemory) {
          if (pte && pte->host_extents.size() == 1 && backs_full_page(pte->host_extents.front())) {
            return read_page(pte->host_extents.front().host_ptr + (addr & PAGE_MASK));
          }
        }
        // A sub-page extent is a hard translation boundary even when another
        // adjacent extent could satisfy the strict transport's coverage test.
        if (pte && mapped_translation_policy(addr, *pte).contiguous_bytes < chunk) {
          policy_fault = true;
          return false;
        }
        return copy_resolved_span(addr, copy_bytes, chunk, vmid, IntoMemory, pte, page);
      });
    };
    const bool copied = copy();
    if (policy_fault) {
      return {.outcome = CopyOutcome::Faulted, .policy_fault = true};
    }
    const CopyOutcome outcome =
        copied ? CopyOutcome::Complete
               : finish_strict_copy(addr, copy_bytes, chunk, vmid, IntoMemory, faults);
    if (outcome != CopyOutcome::Complete) {
      return {.outcome = outcome};
    }
    if constexpr (!IntoMemory) {
      std::memcpy(bytes, copy_bytes, chunk);
    }
    return {.completed_bytes = chunk, .outcome = CopyOutcome::Complete};
  }

  /// @brief Copy a page-bounded span in or out without exposing a bare pointer.
  ///
  /// @details A page-table span is memcpy'd from its extent. An identity span is
  /// moved by the kernel, so the check and the copy are the same operation and
  /// no unmap can slip between them.
  bool copy_mapped_span(uint64_t addr, void *bytes, size_t size, uint32_t vmid,
                        bool into_memory) const {
    const FaultDispatch fault_dispatch(*this);
    if (size == 0 || (addr & PAGE_MASK) + size > PAGE_SIZE) {
      return false;
    }
    return with_page_mapping(addr, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage page) {
      return copy_resolved_span(addr, bytes, size, vmid, into_memory, pte, page);
    });
  }

  // Both the mapped-PTE admission and host mapping lease cover this copy.
  bool copy_backing_span(uint64_t addr, size_t offset, uint8_t *host, void *bytes, size_t size,
                         uint32_t vmid, bool into_memory) const {
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
    constexpr uintptr_t kHostPageMask = PAGE_SIZE - 1;
    const uintptr_t begin =
        reinterpret_cast<uintptr_t>(host) & ~static_cast<uintptr_t>(kHostPageMask);
    const uintptr_t end =
        (reinterpret_cast<uintptr_t>(host) + size - 1) & ~static_cast<uintptr_t>(kHostPageMask);
    for (uintptr_t host_page = begin;; host_page += PAGE_SIZE) {
      __tsan_acquire(reinterpret_cast<void *>(host_page));
      if (host_page == end) {
        break;
      }
    }
#endif
    if (!copy_backing_bytes(addr + offset, host, static_cast<uint8_t *>(bytes) + offset, size,
                            into_memory)) {
      note_rejected_identity_access(addr, vmid, guarded_fault_cause());
      return false;
    }
#if defined(RJ_GPU_MEMORY_WITH_TSAN)
    for (uintptr_t host_page = begin;; host_page += PAGE_SIZE) {
      __tsan_release(reinterpret_cast<void *>(host_page));
      if (host_page == end) {
        break;
      }
    }
#endif
    return true;
  }

  // The caller owns the mapped-PTE admission. No pointer or guard escapes.
  bool copy_resolved_span(uint64_t addr, void *bytes, size_t size, uint32_t vmid, bool into_memory,
                          const LegacyPageTableEntry *pte, IdentityPage page) const {
    const size_t page_offset = addr & PAGE_MASK;
    if (pte) {
      // Collect and validate every extent before copying. A strict write may
      // span adjacent sub-page extents, but it must never publish the extents
      // before discovering a gap or a read-only destination.
      struct Span {
        size_t value_offset = 0;
        uint8_t *host_ptr = nullptr;
        size_t size = 0;
        const LegacyHostExtent *extent = nullptr;
      };
      // The ordinary one-extent transfer needs neither heap storage nor a sort.
      Span first_span;
      std::vector<Span> extra_spans;
      size_t span_count = 0;
      const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
      const size_t mapped_bytes = for_each_mapped_span(
          *pte, page_offset, size,
          [&](size_t value_offset, uint8_t *host_ptr, size_t span_size,
              const LegacyHostExtent &extent) {
            if (span_count++ == 0) {
              first_span = {value_offset, host_ptr, span_size, &extent};
            } else {
              if (extra_spans.empty()) {
                extra_spans.push_back(first_span);
              }
              extra_spans.push_back({value_offset, host_ptr, span_size, &extent});
            }
          });
      if (span_count == 0) {
        return false;
      }
      std::span<Span> spans =
          extra_spans.empty() ? std::span<Span>(&first_span, 1) : std::span<Span>(extra_spans);
      if (spans.size() > 1) {
        std::ranges::sort(spans, {}, &Span::value_offset);
      }
      size_t covered = 0;
      for (const Span &span : spans) {
        if (span.value_offset != covered) {
          return false;
        }
        covered += span.size;
      }
      if (mapped_bytes != size || covered != size) {
        return false;
      }
      // A write wholly contained in one host page cannot partially cross a
      // protection boundary: an unwritable page faults on its first store.
      // Let the guarded copy take that exceptional fault instead of scanning
      // /proc/self/maps before every ordinary GPU store. Multi-span and
      // cross-page strict writes still validate every destination first,
      // because a later fault there could otherwise leave an earlier span
      // modified even though this operation reports failure.
      bool write_can_fault_atomically = false;
      if (into_memory && spans.size() == 1) {
        const Span &span = spans.front();
        const uintptr_t first_page =
            reinterpret_cast<uintptr_t>(span.host_ptr) & ~static_cast<uintptr_t>(PAGE_MASK);
        const uintptr_t last_page = reinterpret_cast<uintptr_t>(span.host_ptr + span.size - 1) &
                                    ~static_cast<uintptr_t>(PAGE_MASK);
        write_can_fault_atomically = first_page == last_page;
        if (write_can_fault_atomically &&
            addressable_prefix(span.host_ptr, span.size) != span.size) {
          note_rejected_identity_access(addr, vmid, MemoryFaultCause::NotPresent);
          return false;
        }
      }
      if (into_memory && !write_can_fault_atomically) {
        for (const Span &span : spans) {
          MemoryFaultCause cause = MemoryFaultCause::NotPresent;
          if (!extent_is_writable(*span.extent, span.host_ptr, span.size, cause)) {
            note_rejected_identity_access(addr + span.value_offset, vmid, cause);
            return false;
          }
        }
      }
      for (const Span &span : spans) {
        if (!copy_backing_span(addr, span.value_offset, span.host_ptr, bytes, span.size, vmid,
                               into_memory)) {
          return false;
        }
      }
      return true;
    }
    if (addr >= kUserSpaceLimit || size > kUserSpaceLimit - addr) {
      return false;
    }
    MemoryFaultCause write_cause = MemoryFaultCause::NotPresent;
    const bool moved = into_memory ? page.write_strict(page_offset, bytes, size, write_cause)
                                   : page.read(page_offset, bytes, size);
    if (!moved) {
      note_rejected_identity_access(addr, vmid,
                                    into_memory ? write_cause : MemoryFaultCause::NotPresent);
    }
    return moved;
  }

  /// @brief Read a mapped span into @p dst without ever exposing a bare pointer.
  bool copy_from_mapped(uint64_t addr, void *dst, size_t size, uint32_t vmid) const {
    return copy_mapped_span(addr, dst, size, vmid, /*into_memory=*/false);
  }

  /// @brief Write @p src into a mapped span without ever exposing a bare pointer.
  bool copy_to_mapped(uint64_t addr, const void *src, size_t size, uint32_t vmid) const {
    return copy_mapped_span(addr, const_cast<void *>(src), size, vmid, /*into_memory=*/true);
  }

  uint8_t *translate(uint64_t addr, uint32_t vmid, size_t size) const {
    const FaultDispatch fault_dispatch(*this);
    if (size == 0 || (addr & PAGE_MASK) + size > PAGE_SIZE) {
      return nullptr;
    }
    uint8_t *host_ptr = nullptr;
    with_page_mapping(addr, vmid, [&](const LegacyPageTableEntry *pte, IdentityPage page) {
      const size_t page_offset = addr & PAGE_MASK;
      if (pte) {
        const auto *extent = host_extent_at(*pte, page_offset);
        if (extent && size <= extent->host_backed_bytes - (page_offset - extent->gpu_page_offset)) {
          auto *candidate = extent->host_ptr + (page_offset - extent->gpu_page_offset);
          if (addressable_prefix(candidate, size) == size) {
            host_ptr = candidate;
          }
        }
        // A page-table entry that cannot cover the span is not a mapping that
        // has yet to appear -- the mapping is here and it does not reach.
        // Sub-page and disjoint extents are supported, so this is reachable for
        // a control operand wider than its backing, and a caller that reads it
        // as "not ready" waits for a mapping that already arrived.
        if (host_ptr == nullptr) {
          note_rejected_identity_access(addr, vmid);
        }
        return host_ptr != nullptr;
      }
      if (addr >= kUserSpaceLimit || size > kUserSpaceLimit - addr) {
        return false;
      }
      // The one path that must surrender a bare pointer, so the probe is
      // explicit here rather than folded into an operation.
      host_ptr = page.read_valid_pointer(page_offset, size);
      if (host_ptr == nullptr) {
        note_rejected_identity_access(addr, vmid);
      }
      return host_ptr != nullptr;
    });
    return host_ptr;
  }

  /// @brief Whether another process, not sparse storage, owns this VMID's memory.
  /// @details Either conduit counts: the debugger-authorized /proc/<pid>/mem
  /// descriptor and the process_vm_readv() path both reach memory this
  /// simulator does not own, and a refusal from either is a real failure rather
  /// than a cue to fall back to storage the owner cannot see.
  bool has_client_backing(uint32_t vmid) const {
    std::shared_lock lk(vmid_mutex_);
    auto it = vmid_table_.find(vmid);
    return it != vmid_table_.end() &&
           (it->second.client_pid > 0 || it->second.client_mem_fd.get() >= 0);
  }

  bool passthrough_for_vmid(uint32_t vmid) const {
    std::shared_lock lock(vmid_mutex_);
    auto entry = vmid_table_.find(vmid);
    return entry != vmid_table_.end() ? entry->second.passthrough : default_passthrough_;
  }

  pid_t client_pid_for_vmid(uint32_t vmid) const {
    std::shared_lock lk(vmid_mutex_);
    auto it = vmid_table_.find(vmid);
    return (it != vmid_table_.end()) ? it->second.client_pid : 0;
  }

  util::UniqueHandle duplicate_client_mem_fd(uint32_t vmid) const {
    std::shared_lock lk(vmid_mutex_);
    auto it = vmid_table_.find(vmid);
    if (it == vmid_table_.end() || it->second.client_mem_fd.get() < 0) {
      return {};
    }
    return util::UniqueHandle(::fcntl(it->second.client_mem_fd.get(), F_DUPFD_CLOEXEC, 0));
  }

  bool read_client_memory(uint64_t addr, void *dst, size_t len, uint32_t vmid) const {
    // Prefer the debugger-authorized /proc/<pid>/mem fd when the debug session
    // transferred one. The daemon is not the debuggee's ptrace parent, so the
    // process_vm_readv() fallback below is refused (EPERM) for a target it did
    // not itself attach to.
    if (util::UniqueHandle mem_fd = duplicate_client_mem_fd(vmid); mem_fd.get() >= 0) {
      const ssize_t rc = pread(mem_fd.get(), dst, len, static_cast<off_t>(addr));
      if (rc == static_cast<ssize_t>(len)) {
        return true;
      }
    }
    return read_client_memory_for_pid(addr, dst, len, client_pid_for_vmid(vmid));
  }

  bool read_client_memory_for_pid(uint64_t addr, void *dst, size_t len, pid_t pid) const {
    if (pid <= 0) {
      return false;
    }
    if (pid == getpid()) {
      const auto mapping = rocjitsu::host_mapping_lock().lock_shared();
      const bool copied =
          copy_backing_bytes(addr, reinterpret_cast<uint8_t *>(addr), dst, len, false);
      if (!copied) {
        std::memset(dst, 0, len);
      }
      return copied;
    }
    iovec local{dst, len};
    iovec remote{reinterpret_cast<void *>(addr), len};
    ssize_t rc = process_vm_readv(pid, &local, 1, &remote, 1, 0);
    if (rc != static_cast<ssize_t>(len)) {
      util::Logger::warn("process_vm_readv failed: addr=0x", std::hex, addr, " pid=", std::dec, pid,
                         " rc=", rc, " errno=", errno);
      return false;
    }
    return true;
  }

  bool write_client_memory(uint64_t addr, const void *src, size_t len, uint32_t vmid) const {
    // See read_client_memory(): the authorized fd is the only path that works
    // for a debuggee the daemon did not ptrace-attach to itself.
    if (util::UniqueHandle mem_fd = duplicate_client_mem_fd(vmid); mem_fd.get() >= 0) {
      const ssize_t rc = pwrite(mem_fd.get(), src, len, static_cast<off_t>(addr));
      if (rc == static_cast<ssize_t>(len)) {
        return true;
      }
    }
    return write_client_memory_for_pid(addr, src, len, client_pid_for_vmid(vmid));
  }

  bool write_client_memory_for_pid(uint64_t addr, const void *src, size_t len, pid_t pid) const {
    if (pid <= 0) {
      return false;
    }
    if (pid == getpid()) {
      const auto mapping = rocjitsu::host_mapping_lock().lock_shared();
      return copy_backing_bytes(addr, reinterpret_cast<uint8_t *>(addr), const_cast<void *>(src),
                                len, true);
    }
    iovec local{const_cast<void *>(src), len};
    iovec remote{reinterpret_cast<void *>(addr), len};
    ssize_t rc = process_vm_writev(pid, &local, 1, &remote, 1, 0);
    if (rc != static_cast<ssize_t>(len)) {
      util::Logger::warn("process_vm_writev failed: addr=0x", std::hex, addr, " pid=", std::dec,
                         pid, " rc=", rc, " errno=", errno);
      return false;
    }
    return true;
  }

  GpuMemory *backing_ = nullptr;
  const MemoryTransactionPolicy transactions_;
  bool default_passthrough_ = false;
  // Every object lifetime needs a distinct token because the function-static
  // TLS caches can survive destruction on long-lived host threads.
  inline static std::atomic<uint64_t> next_instance_id_{1};
  const uint64_t instance_id_;
  mutable util::DistributedSharedMutex vmid_mutex_;
  std::unordered_map<uint32_t, VmidEntry> vmid_table_;
  // Version of VMID-to-page-table bindings, accessed only under vmid_mutex_.
  uint64_t vmid_registry_generation_ = 1;
#if defined(RJ_GPU_MEMORY_WITH_ASAN)
  /// @brief Private unit-test seam for deterministic unlocked-query coverage.
  /// @details The pointed-to callback must outlive every concurrent invocation.
  mutable std::atomic<AsanPageTableUnlockedHook *> asan_page_table_unlocked_hook_{nullptr};
#endif
  mutable std::atomic<uint64_t> clipped_mapped_accesses_{0};
  mutable std::atomic<uint64_t> rejected_identity_accesses_{0};
  // A transfer checks both fault counts and pending delivery. Keep them
  // together so those checks can share a thread-local address lookup.
  struct ThreadFaultState {
    uint64_t identity_faults;
    uint64_t clipped_accesses;
    PendingFault pending;
  };
  inline static constinit thread_local ThreadFaultState thread_faults_{};
};

inline void LegacyAddressSpace::report_vm_fault(uint32_t vmid, uint64_t addr,
                                                MemoryFaultCause cause) const {
  const FaultDispatch fault_dispatch(*this);
  note_rejected_identity_access(addr, vmid, cause);
}

} // namespace amdgpu
} // namespace rocjitsu

#undef RJ_GPU_MEMORY_WITH_ASAN
#undef RJ_GPU_MEMORY_WITH_TSAN
