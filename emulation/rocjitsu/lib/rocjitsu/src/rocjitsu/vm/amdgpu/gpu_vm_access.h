// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file gpu_vm_access.h
/// @brief Retained GPU VM access, transfer results and physical memory operations.

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_handles.h"
#include "rocjitsu/vm/amdgpu/mtype.h"
#include "rocjitsu/vm/amdgpu/prt_residency.h"
#include "rocjitsu/vm/amdgpu/vm_mutation_epoch.h"
#include "util/intrusive_shared_ptr.h"
#include "util/result.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocjitsu::amdgpu {

class GpuVm;
class GpuVmAccess;
class GpuVmAccessState;
struct PendingCacheFill;
class GpuVmTransferBatch;
class DeviceCacheMaintenanceLease;
struct CacheMaintenanceResult;
class VmTransferEffectGate;

/// @brief Acquire a move-only cache lease for one tokenized data step.
/// @details Acquisition runs without the VM state lock. A local backing step
/// keeps the lease through its effect; a deferred request releases it before
/// submission or polling.
using VmTransferMaintenance = std::function<util::FailureOr<CacheMaintenanceResult>()>;

/// @brief Cache immutable VM snapshots for one bounded execution quantum.
/// @details Nested guards share the outer cache. Borrowed objects remain alive
/// until the outer guard exits, but each operation independently checks and
/// leases its access state. Revoked entries are skipped on subsequent lookups.
class GpuVmAccessBatchGuard {
  class Cache;

public:
  /// @brief Bound synchronous execution caches to the call instead of its host thread.
  /// @details Engine workers keep their persistent cache outside this scope.
  class ScopedCache {
  public:
    ScopedCache();
    ~ScopedCache();
    ScopedCache(const ScopedCache &) = delete;
    ScopedCache &operator=(const ScopedCache &) = delete;

  private:
    // Lazily allocated snapshots used by this host call's execution batches.
    std::unique_ptr<Cache> cache_;
    // Borrowed enclosing scope, restored when this call returns.
    std::unique_ptr<Cache> *previous_;
  };

  GpuVmAccessBatchGuard();
  ~GpuVmAccessBatchGuard();

  [[nodiscard]] static bool active();

  GpuVmAccessBatchGuard(const GpuVmAccessBatchGuard &) = delete;
  GpuVmAccessBatchGuard &operator=(const GpuVmAccessBatchGuard &) = delete;
  GpuVmAccessBatchGuard(GpuVmAccessBatchGuard &&) = delete;
  GpuVmAccessBatchGuard &operator=(GpuVmAccessBatchGuard &&) = delete;

private:
  friend class GpuVm;

  static Cache &thread_cache();
  // Borrowed host-call cache owner, or null for ordinary engine-worker caching.
  inline static thread_local std::unique_ptr<Cache> *scoped_cache_ = nullptr;

  [[nodiscard]] static const GpuVmAccess *find_snapshot(const GpuVm *vm, AddressSpaceHandle handle);
  [[nodiscard]] static const GpuVmAccess *find_snapshot_vmid(const GpuVm *vm, uint32_t vmid);
  static void retain_snapshot(const GpuVm *vm, AddressSpaceHandle handle, const GpuVmAccess &access,
                              bool routed);
};

/// @brief Operation whose permissions must be checked by an address-space walk.
enum class VmAccessKind : uint8_t { Read, Write, Execute, Atomic };

/// @brief Whether a data request can use the local fast path.
enum class VmDataRoute : uint8_t { Local, Deferred, Faulted };

/// @brief Typed result shared by translation and physical-memory operations.
enum class VmAccessOutcome : uint8_t {
  Complete,    ///< The requested operation completed.
  Unavailable, ///< The transport/backing is temporarily unavailable; retry may succeed.
  Faulted,     ///< The mapping is absent or rejects the requested access.
  Malformed,   ///< The address, page-table encoding, or request is invalid.
  Revoked,     ///< This snapshot was retired; the owner must recapture or terminate.
};

/// @brief Identity of the transport session that admitted a page-table walk.
/// @details A deferred owner must reacquire a lease on this exact session
/// before revalidating a walk. This proves lifetime, not page-table publication
/// or cache coherence.
class MemoryPtEpoch {
public:
  uint64_t generation = 0;
  std::shared_ptr<const void> session_identity;

  [[nodiscard]] explicit operator bool() const { return static_cast<bool>(session_identity); }
  friend bool operator==(const MemoryPtEpoch &, const MemoryPtEpoch &) = default;
};

/// @brief Lifetime-safe namespace for virtually indexed cache entries.
/// @details A numeric VMID is routing metadata and may be reused. The
/// address-space generation and translation epoch distinguish later owners
/// and page-table roots.
class VmCacheNamespace {
public:
  AddressSpaceHandle address_space;
  uint64_t translation_epoch = 0;

  explicit operator bool() const { return address_space && translation_epoch != 0; }
  friend bool operator==(const VmCacheNamespace &, const VmCacheNamespace &) = default;
};

/// @brief Move-only lease that releases one memory-ingress count on every exit path.
class MemoryIngressPermit {
public:
  MemoryIngressPermit() = default;
  explicit MemoryIngressPermit(std::function<void()> release, MemoryPtEpoch pt_epoch = {})
      : release_(std::move(release)), pt_epoch_(std::move(pt_epoch)) {}
  MemoryIngressPermit(const MemoryIngressPermit &) = delete;
  MemoryIngressPermit &operator=(const MemoryIngressPermit &) = delete;
  MemoryIngressPermit(MemoryIngressPermit &&other) noexcept
      : release_(std::exchange(other.release_, {})), pt_epoch_(std::exchange(other.pt_epoch_, {})) {
  }
  MemoryIngressPermit &operator=(MemoryIngressPermit &&other) noexcept {
    if (this != &other) {
      reset();
      release_ = std::exchange(other.release_, {});
      pt_epoch_ = std::exchange(other.pt_epoch_, {});
    }
    return *this;
  }
  ~MemoryIngressPermit() { reset(); }

  void reset() {
    if (auto release = std::exchange(release_, {})) {
      release();
    }
    pt_epoch_ = {};
  }
  explicit operator bool() const { return static_cast<bool>(release_); }
  /// @brief Return the bound PT session, or an empty epoch when none was admitted.
  [[nodiscard]] MemoryPtEpoch pt_epoch() const { return pt_epoch_; }

private:
  std::function<void()> release_;
  MemoryPtEpoch pt_epoch_{};
};

/// @brief Result of admitting one local memory effect.
/// @details outcome decides whether the effect may proceed. A returned permit
/// keeps that admission alive through the effect; an empty permit does not
/// itself mean the request was refused.
struct MemoryIngressAdmission {
  VmAccessOutcome outcome = VmAccessOutcome::Complete;
  MemoryIngressPermit permit;
};

/// One virtual span admitted before a local GPU memory effect.
struct MemoryIngressSpan {
  uint64_t address = 0;
  size_t size = 0;
  VmAccessKind access = VmAccessKind::Read;
};

/// @brief Admit the remaining virtual span before one local backing step.
/// @details The span is a conservative upper bound on the local step. A
/// deferred route does not call this hook, and the permit is released before
/// any deferred request is submitted or polled.
using VmTransferIngress =
    std::function<MemoryIngressAdmission(uint64_t, std::size_t, VmAccessKind)>;

/// @brief Authority for one KFD SDMA COPY source read from private UC GTT.
/// @details A Complete result with no permit uses ordinary caller maintenance.
/// A permit certifies the entire requested local source span and is held only
/// through its synchronous read step. A closing source returns Unavailable or
/// Revoked so the caller cannot silently fall back to a stale host view.
struct VmPrivateUcGttCopySourceAdmission {
  VmAccessOutcome outcome = VmAccessOutcome::Complete;
  MemoryIngressPermit permit;
};
using VmPrivateUcGttCopySource =
    std::function<VmPrivateUcGttCopySourceAdmission(uint64_t, std::size_t)>;

/// @brief Live authorization for an architectural cache or backing request.
/// @details A nonzero generation distinguishes cache lines filled under an
/// earlier frontend mapping state, even when the VMID and virtual address match.
class VmAccessAdmission {
public:
  VmAccessOutcome outcome = VmAccessOutcome::Complete;
  uint64_t generation = 0;
  // A multi-grant request has no single generation suitable for a cache tag.
  bool cacheable = true;
  // Cache admission may succeed while a raw host-backing mutation is forbidden.
  bool direct_backing_write_allowed = true;
  explicit operator bool() const { return outcome == VmAccessOutcome::Complete; }
};

/// One ordinary local grant. All access kinds and subspans share its policy.
struct VmLocalGrant {
  uint64_t begin = 0;
  uint64_t end = 0;
  uint64_t generation = 0;
};

/// Copied local policy. The snapshot identified by identity() owns the counters
/// and must be live whenever covers() is called on a populated view.
class VmLocalGrantView {
public:
  VmLocalGrantView() = default;
  explicit operator bool() const { return end_ != 0; }
  uint64_t generation() const { return generation_; }
  uint64_t identity() const { return identity_; }

  [[gnu::always_inline]] bool covers(uint64_t address, size_t size) const {
    // An address past the end wraps remaining above end_, hence above length_.
    // An address before the start also leaves more than length_ bytes.
    const uint64_t remaining = end_ - address;
    return size && size <= remaining && remaining <= length_ &&
           publication_->load(std::memory_order_acquire) == epoch_ &&
           valid_->load(std::memory_order_acquire);
  }

private:
  friend class GpuVmAccess;
  VmLocalGrantView(VmLocalGrant grant, const std::atomic<uint64_t> &publication,
                   const std::atomic<bool> &valid, uint64_t epoch, uint64_t identity)
      : end_(grant.end), length_(grant.end - grant.begin), generation_(grant.generation),
        publication_(&publication), valid_(&valid), epoch_(epoch), identity_(identity) {}

  uint64_t end_ = 0;
  uint64_t length_ = 0;
  uint64_t generation_ = 0;
  const std::atomic<uint64_t> *publication_ = nullptr;
  const std::atomic<bool> *valid_ = nullptr;
  uint64_t epoch_ = 0;
  uint64_t identity_ = 0;
};

/// @brief Memory domain selected by a translation.
enum class VmMemoryDomain : uint8_t {
  System,
  Local,
  /// Transitional process-scoped address consumed only by a compatibility
  /// backing. It is not canonical physical identity and must not be shared
  /// across address spaces by a physical cache.
  Compatibility,
};

/// @brief Access permissions carried by a terminal translation.
class VmPermissions {
public:
  bool readable = false;
  bool writable = false;
  bool executable = false;

  [[nodiscard]] bool allows(VmAccessKind access) const {
    switch (access) {
    case VmAccessKind::Read:
      return readable;
    case VmAccessKind::Write:
      return writable;
    case VmAccessKind::Execute:
      return executable;
    case VmAccessKind::Atomic:
      return readable && writable;
    }
    return false;
  }
  friend bool operator==(const VmPermissions &, const VmPermissions &) = default;
};

/// @brief Exact memory-type field of a terminal GFX12 PTE.
/// @details The cache model currently treats NC and RW alike, but a peer
/// admission must still distinguish their raw encodings across a rewalk.
enum class Gfx12PteMtype : uint8_t { NC = 0, CC = 1, RW = 2, UC = 3 };

/// @brief One bounded virtual-to-physical translation.
class VmTranslation {
public:
  VmMemoryDomain domain = VmMemoryDomain::Local;
  uint64_t address = 0;
  uint64_t contiguous_bytes = 0;
  Mtype mtype = Mtype::RW;
  std::optional<Gfx12PteMtype> gfx12_pte_mtype = std::nullopt;
  VmPermissions permissions;
};

/// @brief Outcome and address metadata produced by one translation attempt.
class VmTranslationResult {
public:
  VmAccessOutcome outcome = VmAccessOutcome::Faulted;
  VmTranslation translation;

  explicit operator bool() const { return outcome == VmAccessOutcome::Complete; }
};

/// @brief Outcome of one complete physical request within a virtual transfer.
/// @details Failure advances no bytes and retains the physical transport's
/// no-effect guarantee. Only translation failures need the outer VM reporter;
/// a backing transport remains responsible for its own fault publication.
struct VmTransferStep {
  std::size_t completed_bytes = 0;
  VmAccessOutcome outcome = VmAccessOutcome::Faulted;
  bool report_translation_fault = false;
};

/// @brief Per-generation permit for a deferred backing effect.
/// @details An owner event enters immediately before its bounded memory effect.
/// Revocation closes entry and waits for effects that entered earlier to finish.
/// Submission and polling never hold this permit. Revocation drains permits
/// while the VM registry mutex is held, so an entered effect body must use
/// owned backing and must not synchronously call back into GpuVm.
class VmTransferEffectGate {
public:
  /// @brief One admitted effect that keeps revocation from finishing.
  /// @details Entry is nonblocking. A batch acquires every distinct gate
  /// before changing backing bytes and releases them after the whole batch.
  class Permit {
  public:
    Permit(const Permit &) = delete;
    Permit &operator=(const Permit &) = delete;
    Permit(Permit &&other) noexcept : gate_(std::exchange(other.gate_, nullptr)) {}
    Permit &operator=(Permit &&) = delete;
    ~Permit();

  private:
    friend class VmTransferEffectGate;
    explicit Permit(VmTransferEffectGate *gate) : gate_(gate) {}
    VmTransferEffectGate *gate_ = nullptr;
  };

  [[nodiscard]] std::optional<Permit> try_acquire() noexcept;

  template <typename Effect> [[nodiscard]] bool commit(Effect &&effect) {
    std::optional<Permit> permit = try_acquire();
    if (!permit) {
      return false;
    }
    std::invoke(std::forward<Effect>(effect));
    return true;
  }

  /// Close admission without waiting. A VFIO callback uses this while the
  /// protocol library holds its lock; the serving loop drains outside it.
  void close() noexcept;
  [[nodiscard]] bool drained() const noexcept;
  void revoke();

private:
  [[nodiscard]] bool enter() noexcept;
  void leave() noexcept;

  static constexpr uint64_t kRevoked = uint64_t{1} << 63;
  std::atomic<uint64_t> state_{0};
};

/// @brief Owner of cache maintenance for a deferred VM write.
/// @details A controlled-local endpoint prepares and proves selected alias
/// maintenance at effect time. Every other transfer retains caller maintenance
/// before submission.
enum class VmDeferredWriteMaintenance : uint8_t { Caller, ControlledLocalEndpoint };

/// @brief One owned request handed to an execution owner's event loop.
/// @details Preparation may retain backing leases and copy write data, but
/// must not send or affect memory. submit() queues owned work for the owner
/// event without waiting or executing the backing itself, and is called once
/// after the VM lock is released. poll() is nonblocking and may copy a completed
/// read into its supplied staging span; it leaves that span unchanged on other
/// outcomes.
/// reconcile_revocation() is a nonblocking proof query after the VM generation
/// is retired. Complete includes a retained read result even when the reply is
/// still in flight; Revoked proves the owner never entered the effect; and
/// Unavailable means the entered effect has not published its outcome yet.
/// Terminal deferred faults are published by GpuVmAccess at the retained
/// request address when this operation is retired.
/// cancel() is nonblocking, including when an owner event is still queued.
class VmDeferredTransfer {
public:
  virtual ~VmDeferredTransfer() = default;
  enum class CacheAllocation { Bypass, RequestFill };
  virtual void submit(CacheAllocation allocation = CacheAllocation::Bypass) = 0;
  [[nodiscard]] virtual VmAccessOutcome poll(std::span<std::byte> read_result) = 0;
  [[nodiscard]] virtual VmAccessOutcome reconcile_revocation(std::span<std::byte> read_result) = 0;
  /// Available after a successful cacheable read submitted with RequestFill.
  [[nodiscard]] virtual std::shared_ptr<const PendingCacheFill> pending_cache_fill() const {
    return {};
  }
  virtual void cancel() noexcept = 0;

private:
  friend class VmTransferToken;
  friend class GpuVmAccess;
  // Retry bookkeeping exists only for operations actually handed to an owner.
  std::vector<std::byte> read_result_;
  std::shared_ptr<GpuVmAccessState> state_;
  std::size_t total_bytes_ = 0;
  std::size_t offset_ = 0;
  uint64_t address_ = 0;
  VmAccessKind kind_ = VmAccessKind::Read;
  VmDeferredWriteMaintenance write_maintenance_ = VmDeferredWriteMaintenance::Caller;
  bool submitted_ = false;
};

/// @brief Move-only identity and storage for one outstanding VM request.
/// @details An owner keeps this token across Unavailable retries. The token
/// stages read results and advances transfer progress exactly once. Destroying
/// or resetting it cancels queued work without waiting for the owner event.
class VmTransferToken {
public:
  VmTransferToken() = default;
  VmTransferToken(
      std::unique_ptr<VmDeferredTransfer> operation, std::size_t bytes,
      VmDeferredWriteMaintenance write_maintenance = VmDeferredWriteMaintenance::Caller);
  ~VmTransferToken() {
    if (operation_) {
      operation_->cancel();
    }
  }
  VmTransferToken(const VmTransferToken &) = delete;
  VmTransferToken &operator=(const VmTransferToken &) = delete;
  VmTransferToken(VmTransferToken &&other) noexcept = default;
  VmTransferToken &operator=(VmTransferToken &&other) noexcept;

  [[nodiscard]] bool pending() const noexcept { return operation_ != nullptr; }
  void cancel() noexcept;

private:
  friend class GpuVmAccess;
  std::unique_ptr<VmDeferredTransfer> operation_;
};

/// @brief Result of one strong compare/exchange against physical backing.
///
/// @details The operation is indivisible with respect to every accessor of the
/// same backing.  It never fails spuriously: @ref exchanged is true exactly
/// when the observed value equalled the requested expected value and the
/// desired value was published.  Only naturally aligned 4- and 8-byte accesses
/// are valid.
struct AtomicCompareExchangeResult {
  VmAccessOutcome outcome = VmAccessOutcome::Faulted;
  uint64_t observed = 0;
  bool exchanged = false;
};

/// @brief Result of one indivisible 2-, 4-, or 8-byte backing load.
struct AtomicLoadResult {
  VmAccessOutcome outcome = VmAccessOutcome::Faulted;
  uint64_t value = 0;
};

/// @brief Contiguous GPU virtual-address envelope for private RAM admission.
struct VmRamRange {
  uint64_t address;
  std::size_t size;
};

/// @brief One selected DWORD copied into caller-owned storage outside guest RAM.
struct VmRamWordRead {
  uint64_t address;
  uint32_t *destination;
};

/// One or two disjoint contiguous private RAM spans, valid until destruction. The
/// caller must join all users before destruction and must not invoke arbitrary
/// callbacks while holding it. Admission never publishes a fault or mutates RAM.
class VmRamLease {
public:
  static constexpr std::size_t kMaxRanges = 2;
  virtual ~VmRamLease() = default;
  [[nodiscard]] virtual std::span<std::byte> bytes(std::size_t index = 0) const = 0;
};

/// Prepared without any operation locks, so allocation cannot reenter a pinned
/// address space. Implementations must acquire without allocation or callbacks.
class VmRamLeaseRequest : public VmRamLease {
public:
  [[nodiscard]] virtual bool try_acquire() = 0;
  virtual void release() = 0;
};

/// @brief One ordered DWORD store from caller-owned, non-guest source storage.
struct VmRamDwordStore {
  static constexpr std::size_t kMaxBatch = 32;
  uint64_t address;
  const uint8_t *source;
};

/// @brief Stable physical-memory transport used after address translation.
class PhysicalMemoryAccess {
public:
  using AtomicMutation = std::function<void(std::span<std::byte>)>;
  using AtomicLaneMutation = std::function<void(uint32_t, std::span<std::byte>)>;

  virtual ~PhysicalMemoryAccess() = default;

  /// A local cache may retain clean translated lines only when every ordinary
  /// local write is reported to the device coherence domain and host BAR writes
  /// have a modeled flush boundary. Other transports keep the direct VM path.
  [[nodiscard]] virtual bool supports_translated_local_cache() const { return false; }

  /// @brief Admit a live page-table walk before taking a VM state lease.
  /// @details Ordinary backings have no separate page-table lifetime lease. A
  /// PCI backing retains its transport session until the walk completes.
  [[nodiscard]] virtual MemoryIngressAdmission admit_pt_rewalk() const { return {}; }
  /// @brief Reenter the exact page-table epoch selected by deferred prepare.
  /// @details An unqualified backing cannot prove a supplied epoch and must
  /// reject it rather than silently admitting work in a different generation.
  [[nodiscard]] virtual MemoryIngressAdmission admit_pt_rewalk(const MemoryPtEpoch &) const {
    return {.outcome = VmAccessOutcome::Revoked, .permit = {}};
  }

  /// Prepare one translated System data step without copying backing bytes.
  /// Nullopt means ordinary synchronous storage. A rejected peer returns a
  /// terminal token, so it cannot fall through to the ordinary RAM path.
  [[nodiscard]] virtual std::optional<VmTransferToken>
  prepare_deferred_system_read(uint64_t, std::size_t, VmAccessKind,
                               const std::shared_ptr<VmTransferEffectGate> &) {
    return std::nullopt;
  }
  /// The tokenized GFX12 path supplies its exact executing snapshot, GPU VA,
  /// and the policy selected by the translation that produced this IOVA.
  /// Backings that do not use guest VM identity retain the original behavior.
  [[nodiscard]] virtual std::optional<VmTransferToken>
  prepare_deferred_system_read(uint64_t iova, std::size_t size, VmAccessKind access,
                               const std::shared_ptr<VmTransferEffectGate> &gate,
                               const GpuVmAccess &executing_access, uint64_t gpu_va,
                               const VmTranslation &selected_translation) {
    (void)executing_access;
    (void)gpu_va;
    (void)selected_translation;
    return prepare_deferred_system_read(iova, size, access, gate);
  }
  [[nodiscard]] virtual std::optional<VmTransferToken>
  prepare_deferred_system_read(uint64_t iova, std::size_t size, VmAccessKind access,
                               const std::shared_ptr<VmTransferEffectGate> &gate,
                               const GpuVmAccess &executing_access, uint64_t gpu_va,
                               const VmTranslation &selected_translation,
                               const std::optional<MemoryPtEpoch> &pt_epoch) {
    (void)pt_epoch;
    return prepare_deferred_system_read(iova, size, access, gate, executing_access, gpu_va,
                                        selected_translation);
  }
  [[nodiscard]] virtual std::optional<VmTransferToken>
  prepare_deferred_system_write(uint64_t, std::span<const std::byte>,
                                const std::shared_ptr<VmTransferEffectGate> &) {
    return std::nullopt;
  }
  [[nodiscard]] virtual std::optional<VmTransferToken>
  prepare_deferred_system_write(uint64_t iova, std::span<const std::byte> bytes,
                                const std::shared_ptr<VmTransferEffectGate> &gate,
                                const GpuVmAccess &executing_access, uint64_t gpu_va,
                                const VmTranslation &selected_translation) {
    (void)executing_access;
    (void)gpu_va;
    (void)selected_translation;
    return prepare_deferred_system_write(iova, bytes, gate);
  }
  [[nodiscard]] virtual std::optional<VmTransferToken>
  prepare_deferred_system_write(uint64_t iova, std::span<const std::byte> bytes,
                                const std::shared_ptr<VmTransferEffectGate> &gate,
                                const GpuVmAccess &executing_access, uint64_t gpu_va,
                                const VmTranslation &selected_translation,
                                const std::optional<MemoryPtEpoch> &pt_epoch) {
    (void)pt_epoch;
    return prepare_deferred_system_write(iova, bytes, gate, executing_access, gpu_va,
                                         selected_translation);
  }

  /// @brief Read one physical span as an indivisible transport request.
  /// @details A non-Complete result must leave @p bytes unmodified. Larger GPU
  /// virtual transfers may span several such requests and carry explicit
  /// progress in @ref GpuVmAccess so completed requests are never replayed.
  [[nodiscard]] virtual VmAccessOutcome read(VmMemoryDomain domain, uint64_t address,
                                             std::span<std::byte> bytes) = 0;

  /// @brief Read one physical span for a specific virtual-memory operation.
  /// @details Ordinary physical backings do not distinguish instruction fetch
  /// from data reads. Compatibility adapters may preserve a legacy fetch-only
  /// backing policy here without moving translation or VMID ownership into the
  /// backing store.
  [[nodiscard]] virtual VmAccessOutcome read_for_access(VmMemoryDomain domain, uint64_t address,
                                                        std::span<std::byte> bytes,
                                                        VmAccessKind access) {
    (void)access;
    return read(domain, address, bytes);
  }
  /// @brief Write one physical span as an indivisible transport request.
  /// @details A non-Complete result must not modify the backing store.
  [[nodiscard]] virtual VmAccessOutcome write(VmMemoryDomain domain, uint64_t address,
                                              std::span<const std::byte> bytes) = 0;

  /// @brief Attempt a batched copy with all-or-nothing refusal.
  /// @details A false result leaves the destination unchanged and reports no
  /// guest fault. Backings may decline spans they cannot service with this
  /// guarantee; callers retry smaller accesses. A successful copy is not atomic
  /// with respect to concurrent data accesses.
  [[nodiscard]] virtual bool try_read_contiguous(VmMemoryDomain domain, uint64_t address,
                                                 std::span<std::byte> bytes) {
    (void)domain;
    (void)address;
    (void)bytes;
    return false;
  }
  [[nodiscard]] virtual bool try_write_contiguous(VmMemoryDomain domain, uint64_t address,
                                                  std::span<const std::byte> bytes) {
    (void)domain;
    (void)address;
    (void)bytes;
    return false;
  }

  /// @brief Perform one acquire load from naturally aligned backing storage.
  /// @details Loads may be 2, 4, or 8 bytes. The 2-byte form is required by
  /// the AQL packet-header publication protocol.
  [[nodiscard]] virtual AtomicLoadResult atomic_load(VmMemoryDomain domain, uint64_t address,
                                                     uint32_t width) {
    (void)domain;
    (void)address;
    (void)width;
    return {};
  }

  /// @brief Perform one release store to naturally aligned backing storage.
  [[nodiscard]] virtual VmAccessOutcome atomic_store(VmMemoryDomain domain, uint64_t address,
                                                     uint32_t width, uint64_t value) {
    (void)domain;
    (void)address;
    (void)width;
    (void)value;
    return VmAccessOutcome::Faulted;
  }

  /// @brief Perform one non-spurious atomic compare/exchange on backing memory.
  ///
  /// @details Backings must not implement this as an unlocked read followed by
  /// a write.  The default rejects the operation so legacy backings remain
  /// source-compatible without silently claiming atomicity they cannot provide.
  [[nodiscard]] virtual AtomicCompareExchangeResult
  compare_exchange(VmMemoryDomain domain, uint64_t address, uint32_t width, uint64_t expected,
                   uint64_t desired) {
    (void)domain;
    (void)address;
    (void)width;
    (void)expected;
    (void)desired;
    return {};
  }

  /// @brief Apply one indivisible mutation to 4 or 8 bytes of backing storage.
  /// @details The callback is invoked exactly once only when the target can be
  /// serviced. Backings that cannot provide that guarantee reject the request.
  [[nodiscard]] virtual VmAccessOutcome atomic_modify(VmMemoryDomain domain, uint64_t address,
                                                      uint32_t width,
                                                      const AtomicMutation &mutation) {
    (void)domain;
    (void)address;
    (void)width;
    (void)mutation;
    return VmAccessOutcome::Faulted;
  }

  /// @brief Apply an indexed batch of independent atomic_modify() calls.
  /// Service the set bits of @p lane_mask from @p next_lane upward.
  /// @details Lane order and per-lane atomicity are those of atomic_modify(); an
  /// implementation may share lookups and admissions across lanes but must not
  /// retain any of them past the call. @p next_lane is the first unapplied lane on
  /// return: the failing lane, or the address count when every lane completed.
  /// @param addresses At most 64 translated addresses, all in @p domain.
  /// @param mutation Invoked as mutation(lane, bytes) once per serviced lane.
  [[nodiscard]] virtual VmAccessOutcome atomic_modify_lanes(VmMemoryDomain domain,
                                                            std::span<const uint64_t> addresses,
                                                            uint64_t lane_mask, uint32_t width,
                                                            const AtomicLaneMutation &mutation,
                                                            uint32_t &next_lane) {
    if (addresses.size() > 64) {
      return VmAccessOutcome::Malformed;
    }
    uint32_t lane = 0;
    const AtomicMutation lane_mutation = [&](std::span<std::byte> bytes) { mutation(lane, bytes); };
    for (lane = next_lane; lane < addresses.size(); ++lane) {
      if (!(lane_mask & (1ULL << lane))) {
        continue;
      }
      if (!mutation) {
        next_lane = lane;
        return VmAccessOutcome::Malformed;
      }
      const VmAccessOutcome outcome = atomic_modify(domain, addresses[lane], width, lane_mutation);
      if (outcome != VmAccessOutcome::Complete) {
        next_lane = lane;
        return outcome;
      }
    }
    next_lane = static_cast<uint32_t>(addresses.size());
    return VmAccessOutcome::Complete;
  }

  /// @brief Resolve a translated backing range to borrowed host storage.
  /// @details This optional debug/introspection capability returns nullptr when
  /// the backing is not directly host-addressable.
  [[nodiscard]] virtual std::byte *resolve_host_pointer(VmMemoryDomain domain, uint64_t address,
                                                        std::size_t size) const {
    (void)domain;
    (void)address;
    (void)size;
    return nullptr;
  }

  /// @brief Find the directly host-addressable range containing an address.
  /// @returns The host base and byte size, or {0, 0} when unavailable.
  [[nodiscard]] virtual std::pair<uint64_t, uint64_t> host_range(VmMemoryDomain domain,
                                                                 uint64_t address) const {
    (void)domain;
    (void)address;
    return {0, 0};
  }
};

/// @brief Copied page policy with an optional retained mutation token.
/// @details A translator may cache a range only when it invalidates the token
/// before every policy mutation. Capture the policy and token under the same
/// lease that excludes those mutations. No backing pointer is retained.
struct VmMtypeSnapshot {
  std::optional<Mtype> mtype;
  // A negative-only optimization hint. True still requires a live private-RAM
  // proof before copying; it never grants access or retains backing storage.
  bool may_batch_private_uc = false;
  bool may_batch_private_ram = false;
  uint64_t begin = 0;
  uint64_t size = 0;
  util::IntrusiveSharedPtr<const VmMutationEpoch> mutation_epoch{};
  uint64_t captured_epoch = 0;

  [[nodiscard]] bool unchanged(uint64_t address) const {
    return address >= begin && address - begin < size && mutation_epoch &&
           captured_epoch == mutation_epoch->value.load(std::memory_order_acquire);
  }
};

/// @brief Policy cache that does not retain the binding's backing.
/// @details Like an L1 cache, it requires externally serialized access.
class VmMtypeCache {
public:
  VmMtypeCache() = default;
  VmMtypeCache(const VmMtypeCache &other)
      : cache_identity_(other.cache_identity_),
        snapshots_(other.snapshots_ ? std::make_unique<Snapshots>(*other.snapshots_) : nullptr) {}
  VmMtypeCache &operator=(const VmMtypeCache &other) {
    if (this != &other) {
      VmMtypeCache copy(other);
      *this = std::move(copy);
    }
    return *this;
  }
  VmMtypeCache(VmMtypeCache &&) noexcept = default;
  VmMtypeCache &operator=(VmMtypeCache &&) noexcept = default;

  /// @brief Drop copied policies and their mutation tokens.
  /// @details Unused CUs retain neither a snapshot table nor work to clear
  /// during VM setup and teardown.
  void clear() noexcept {
    cache_identity_ = 0;
    snapshots_.reset();
  }

private:
  friend class GpuVmAccess;
  static constexpr std::size_t kSnapshotCount = 512;
  using Snapshots = std::array<VmMtypeSnapshot, kSnapshotCount>;
  // Interleaved lanes revisit short page runs in widely separated rows.
  // Offset each 128-page block by eight slots to separate those runs without
  // mirroring adjacent pages at block boundaries. Adding page >> 10 spreads
  // 4 MiB strides. Range and mutation-token checks validate every hit.
  [[nodiscard]] static std::size_t snapshot_index(uint64_t address) {
    const uint64_t page = address >> 12;
    return (page + ((page >> 7) << 3) + (page >> 10)) % kSnapshotCount;
  }
  uint64_t cache_identity_ = 0;
  std::unique_ptr<Snapshots> snapshots_;
};

/// @brief Stable metadata snapshot for one registered address space.
struct AddressSpaceInfo {
  uint32_t vmid = 0;
  uint64_t translation_epoch = 0;
  uint32_t queue_references = 0;
  /// True when the binding may use the compatibility virtual-address cache path.
  bool legacy_cache_compatible = false;
  /// True when a translator and physical backing are currently available.
  bool ready = false;
};

class GpuVmBindingState;

/// @brief Move-only ownership pin for a registered address-space binding.
/// @details Queue execution owners retain this lease for as long as they may
/// create new operation snapshots. Unregistration and reset fail while any
/// lease exists, closing the race between queue admission and VM teardown.
class GpuVmBindingLease {
public:
  GpuVmBindingLease() = default;
  GpuVmBindingLease(const GpuVmBindingLease &) = delete;
  GpuVmBindingLease &operator=(const GpuVmBindingLease &) = delete;
  GpuVmBindingLease(GpuVmBindingLease &&other) noexcept;
  GpuVmBindingLease &operator=(GpuVmBindingLease &&other) noexcept;
  ~GpuVmBindingLease();

  explicit operator bool() const { return state_ != nullptr; }
  [[nodiscard]] AddressSpaceHandle handle() const { return handle_; }
  [[nodiscard]] AddressSpaceInfo info() const { return info_; }

private:
  friend class GpuVm;

  GpuVmBindingLease(std::shared_ptr<GpuVmBindingState> state, AddressSpaceHandle handle,
                    AddressSpaceInfo info)
      : state_(std::move(state)), handle_(handle), info_(info) {}
  void release() noexcept;

  std::shared_ptr<GpuVmBindingState> state_;
  AddressSpaceHandle handle_;
  AddressSpaceInfo info_;
};

/// @brief Immutable view of one GPU address-space binding.
///
/// @details The registry lock selects an immutable translator/backing generation.
/// Ordinary snapshots share that generation's retirement state; each pinned
/// snapshot has independent retirement state and survives root replacement.
/// Access methods hold a shared revocation lease, allowing an in-flight access
/// to finish without mixing roots. Invalidation and unregistration revoke both
/// kinds of snapshot. An admitted kernel dispatch retains a pinned snapshot;
/// functional instruction fetch without one reuses an ordinary snapshot within
/// a quantum, checking is_current() before reuse.
/// Operations on a revoked snapshot report @ref VmAccessOutcome::Revoked,
/// never the retryable Unavailable outcome.
class GpuVmAccess {
public:
  /// @brief Share this exact VM state through a separate reference count.
  /// Copies retained by one worker then avoid contending with other workers.
  [[nodiscard]] GpuVmAccess share_for_worker() const;

  /// @brief Whether this snapshot's access state is still valid.
  /// @details Replacement, invalidation, and unregistration retire ordinary snapshots.
  /// Pinned snapshots remain valid across replacement until invalidation or unregistration.
  /// This check does not prevent concurrent retirement; access methods still validate the state.
  [[nodiscard]] bool is_current() const;

  [[nodiscard]] AddressSpaceInfo info() const { return info_; }
  /// @brief Whether invalidation, unregister, or reset permanently retired this snapshot.
  [[nodiscard]] bool revoked() const;
  /// @brief Process-unique identity of this immutable backing generation.
  /// @details Ordinary snapshots of one live generation share the identity;
  /// replacement, invalidation, or VMID reuse receives a different one.
  [[nodiscard]] uint64_t cache_identity() const {
    // A moved-from snapshot no longer owns the state or its grant counters.
    return access_state_ ? cache_identity_ : 0;
  }
  /// @brief Whether this binding's execute policy permits resident I$ hits
  /// without consulting live frontend grants.
  [[nodiscard]] bool execute_admission_is_fixed() const;
  /// Whether this snapshot belongs to the frontend that published the local grants.
  [[nodiscard]] bool uses_local_grants(const std::atomic<uint64_t> &publication) const;
  [[nodiscard]] bool local_ingress_mapped(std::span<const MemoryIngressSpan> spans, uint64_t begin,
                                          uint64_t end) const;
  /// Generation of a uniform local grant covering the entire span, including generation zero.
  [[nodiscard]] std::optional<uint64_t> local_grant_generation(uint64_t address, size_t size) const;
  [[nodiscard]] std::optional<VmAccessAdmission> local_admission(uint64_t address,
                                                                 size_t size) const {
    if (const auto generation = local_grant_generation(address, size)) {
      return VmAccessAdmission{.generation = *generation};
    }
    return std::nullopt;
  }
  [[nodiscard]] VmLocalGrantView local_grant_view(uint64_t address, size_t size) const;
  [[nodiscard]] bool supports_translated_local_cache() const;
  /// Saturating count of admitted cache writes and atomics under this root.
  /// Invalidation and pinned snapshots share the count; explicit root
  /// replacement starts a new count. Saturation is unsafe for recovery.
  [[nodiscard]] uint64_t cache_write_sequence() const;
  /// Whether two snapshots descend from one explicit VM root binding.
  /// Invalidation preserves the lineage; root replacement starts a new one.
  [[nodiscard]] bool same_root_lineage(const GpuVmAccess &other) const;
  /// @brief Whether this binding raises a VM fault event for its failed translations.
  /// @details Without a reporter, a terminal fault reaches no runtime event, so
  /// its issuer must notify the queue owner directly.
  [[nodiscard]] bool reports_faults() const;
  [[nodiscard]] VmCacheNamespace cache_namespace() const {
    return {.address_space = address_space_, .translation_epoch = info_.translation_epoch};
  }
  /// @brief Retain the exact generation gate for an already prepared effect.
  /// @details A caller must establish its own backing and frontend authority
  /// before taking cache locks. Gate entry then excludes VM retirement during
  /// the bounded effect without calling back into the VM registry.
  [[nodiscard]] std::shared_ptr<VmTransferEffectGate> retain_effect_gate() const;

  /// @brief Retain permission for one live page-table rewalk.
  /// @details Admission is acquired before the VM state lease; a closed PCI
  /// gate returns retryable Unavailable without reading the first PTE.
  [[nodiscard]] MemoryIngressAdmission admit_pt_rewalk() const;
  /// @brief Reenter the exact gate captured by a deferred PCI request.
  [[nodiscard]] MemoryIngressAdmission admit_pt_rewalk(const MemoryPtEpoch &expected) const;

  /// @brief Inspect one translated span without publishing an architectural fault.
  /// @details Intended for optional routing probes; a successful result does
  /// not authorize a cache hit, fill, or backing effect.
  [[nodiscard]] VmTranslationResult query_translation(uint64_t address, std::size_t size,
                                                      VmAccessKind access) const;
  [[nodiscard]] VmTranslationResult translate(uint64_t address, std::size_t size,
                                              VmAccessKind access) const;
  [[nodiscard]] std::shared_ptr<const PrtRanges> nonresident_prt_ranges() const;
  /// @brief Recheck a queued System step without publishing a second GPU fault.
  /// @details This validates the retained snapshot, selected memory type and
  /// all permission bits, IOVA, and complete span immediately before a deferred
  /// provider grants its effect. The VFIO owner must hold the PT permit it
  /// acquired before effect entry across this validation and the effect;
  /// acquiring again here could reject an already admitted entry after BEGIN.
  [[nodiscard]] VmAccessOutcome validate_deferred_system_span(uint64_t gpu_va, uint64_t iova,
                                                              std::size_t size, VmAccessKind access,
                                                              const VmTranslation &selected) const;
  /// @brief Classify a data route, optionally suppressing architectural fault
  /// reporting for maintenance probes that must fail closed and retry.
  [[nodiscard]] VmDataRoute classify_data_route(uint64_t address, std::size_t size,
                                                VmAccessKind access,
                                                bool report_fault = true) const;
  /// @brief Check live frontend policy without translating or touching backing.
  /// @details Terminal denial is reported to this binding's GPU fault sink.
  [[nodiscard]] VmAccessAdmission admit_access(uint64_t address, std::size_t size,
                                               VmAccessKind access, bool report_fault = true) const;
  /// @brief Compare dirty cache tags with the current write grant only.
  /// @details This query does not authorize a backing effect, report a GPU
  /// fault, or advance the cache-write sequence.
  [[nodiscard]] VmAccessAdmission query_cache_write_grant(uint64_t address, std::size_t size) const;
  /// @brief Query cache policy without exposing physical backing metadata.
  [[nodiscard]] std::optional<Mtype> query_mtype(uint64_t address) const;
  /// @brief Reuse a copied policy while its access state and mutation token are valid.
  [[nodiscard]] std::optional<Mtype> query_mtype(uint64_t address, VmMtypeCache &cache) const;
  /// Read a copied optimization hint without refreshing policy or invoking a
  /// translator. Uncertain/stale policy declines; true never grants access.
  [[nodiscard]] bool cached_private_uc_hint(uint64_t address, const VmMtypeCache &cache) const;
  /// @brief Query whether a complete virtual range currently permits an access.
  /// @details This side-effect-free query is for provisioning and routing decisions
  /// where an absent mapping is expected and must not be delivered as a GPU fault.
  /// It walks the same translation spans as probe() without accessing backing memory.
  [[nodiscard]] VmAccessOutcome query_access(uint64_t address, std::size_t size,
                                             VmAccessKind access) const;
  /// @brief Validate every translation span touched by a virtual range.
  /// @details Unlike translate(), this walks through page or segment boundaries
  /// and succeeds only when the complete range permits @p access. A terminal
  /// failure is reported to the address-space fault sink because this API models
  /// an attempted GPU access. It does not access the physical backing.
  [[nodiscard]] VmAccessOutcome probe(uint64_t address, std::size_t size,
                                      VmAccessKind access) const;
  [[nodiscard]] VmAccessOutcome read(uint64_t address, std::span<std::byte> bytes,
                                     VmAccessKind access = VmAccessKind::Read) const;
  /// @brief Resume a translated read at @p completed_bytes.
  /// @details Progress advances only after one physical request completes. The
  /// caller retains it across Unavailable results to avoid replaying prior pages.
  [[nodiscard]] VmAccessOutcome read(uint64_t address, std::span<std::byte> bytes,
                                     std::size_t &completed_bytes,
                                     VmAccessKind access = VmAccessKind::Read) const;
  /// @brief Resume a data read with a retained deferred-request identity.
  /// @details Setting @p allow_deferred false still permits synchronous spans,
  /// but rejects a deferred route before submission. If supplied, maintenance
  /// is acquired outside the VM lock for each local span and released before
  /// any deferred request is submitted or polled.
  [[nodiscard]] VmAccessOutcome read(uint64_t address, std::span<std::byte> bytes,
                                     std::size_t &completed_bytes, VmTransferToken &token,
                                     VmAccessKind access = VmAccessKind::Read,
                                     bool allow_deferred = true) const;
  [[nodiscard]] VmAccessOutcome read(uint64_t address, std::span<std::byte> bytes,
                                     std::size_t &completed_bytes, VmTransferToken &token,
                                     VmAccessKind access, bool allow_deferred,
                                     const VmTransferMaintenance &maintenance,
                                     const VmTransferIngress &ingress = {},
                                     const VmPrivateUcGttCopySource &copy_source = {}) const;
  /// Request optional cache placement for this CU read. A completed deferred
  /// step returns its fill alongside the bytes it contributed to this call.
  [[nodiscard]] VmAccessOutcome read_for_cache(uint64_t address, std::span<std::byte> bytes,
                                               std::size_t &completed_bytes, VmTransferToken &token,
                                               std::shared_ptr<const PendingCacheFill> &fill) const;
  [[nodiscard]] VmAccessOutcome write(uint64_t address, std::span<const std::byte> bytes) const;
  /// @brief Resume a translated write at @p completed_bytes.
  [[nodiscard]] VmAccessOutcome write(uint64_t address, std::span<const std::byte> bytes,
                                      std::size_t &completed_bytes) const;
  [[nodiscard]] VmAccessOutcome write(uint64_t address, std::span<const std::byte> bytes,
                                      std::size_t &completed_bytes, VmTransferToken &token,
                                      bool allow_deferred = true) const;
  [[nodiscard]] VmAccessOutcome write(uint64_t address, std::span<const std::byte> bytes,
                                      std::size_t &completed_bytes, VmTransferToken &token,
                                      bool allow_deferred, const VmTransferMaintenance &maintenance,
                                      const VmTransferIngress &ingress = {}) const;
  /// @brief Try one translated span with all-or-nothing refusal.
  /// @details Refusal leaves both bytes and backing untouched. It does not
  /// report a guest fault; the caller must issue its original smaller accesses.
  /// A successful copy is not atomic with respect to concurrent data accesses.
  [[nodiscard]] bool try_read_contiguous(uint64_t address, std::span<std::byte> bytes) const;
  /// Optional fault-free read from private UC RAM, with no allocation or callbacks.
  /// Refusal leaves the destination unchanged; issue original accesses afterward.
  [[nodiscard]] bool try_read_uncached_ram(uint64_t address, std::span<std::byte> bytes) const;
  /// Read a prefix of same-line UC words using ordinary backing transactions.
  /// count_word observes each attempted dword, including one that faults. The
  /// observer runs with backing leases held and must only update counters.
  /// On Complete, retry any unattempted suffix through the ordinary path.
  [[nodiscard]] VmAccessOutcome
  try_read_local_uc_words(const VmLocalGrantView &grant, uint64_t address, std::span<uint32_t> dst,
                          Mtype instruction_mtype,
                          const std::function<void(uint64_t)> &count_word) const;

  /// Negative-only immutable capability check, without locks or callbacks.
  [[nodiscard]] bool supports_ram_word_reads() const;
  /// Fault-free selected DWORD reads, without allocation. The caller supplies
  /// disjoint host destinations and an envelope containing every complete word.
  /// The admission pins mappings, not data; this is not an atomic RAM snapshot.
  [[nodiscard]] bool try_read_ram_words(VmRamRange envelope,
                                        std::span<const VmRamWordRead> words) const;
  /// A granted lease only proves access during its own lifetime.
  [[nodiscard]] bool supports_granted_ram_leases() const;
  /// Optional fault-free private RAM transaction. Refusal has no guest effects;
  /// callers must retain their original ordered access path as fallback.
  [[nodiscard]] std::unique_ptr<VmRamLease> try_lease_ram(uint64_t address, std::size_t size) const;
  [[nodiscard]] std::unique_ptr<VmRamLease> try_lease_ram(std::span<const VmRamRange> ranges) const;
  /// Allocate an unlocked private-RAM request. Acquire once at the original
  /// operation boundary; release ends all admissions without destroying storage.
  /// Failed acquisition releases its guards and has no guest effects. Destroy
  /// the request outside any caller-owned locks: destruction may deallocate.
  [[nodiscard]] std::unique_ptr<VmRamLeaseRequest>
  prepare_ram_lease(std::span<const VmRamRange> ranges) const;

  /// No-effect refusal; sources must not overlap the admitted guest destination.
  [[nodiscard]] bool try_write_private_dwords(std::span<const VmRamDwordStore> stores,
                                              Mtype instruction_mtype, Mtype expected_mtype) const;
  static constexpr size_t kMaxReadRows = 64;
  static constexpr size_t kMaxContiguousBytes = 256;
  /// Attempt one bounded run of complete rows from ordinary local memory.
  /// Returns the number of rows copied in order. The remaining destination
  /// bytes stay untouched and the caller retains exact element-level fallback.
  /// The caller supplies simulator-owned storage disjoint from guest memory.
  [[nodiscard]] size_t try_read_rows(uint64_t address, uint64_t stride, size_t row_bytes,
                                     std::span<std::byte> dst) const;
  /// Copied policy only; never refreshes metadata or authorizes a transfer.
  [[nodiscard]] std::optional<Mtype> cached_private_ram_mtype(uint64_t address,
                                                              const VmMtypeCache &cache) const;
  [[nodiscard]] bool try_write_contiguous(uint64_t address, std::span<const std::byte> bytes) const;
  [[nodiscard]] AtomicLoadResult atomic_load(uint64_t address, uint32_t width) const;
  [[nodiscard]] VmAccessOutcome atomic_store(uint64_t address, uint32_t width,
                                             uint64_t value) const;
  [[nodiscard]] AtomicCompareExchangeResult
  compare_exchange(uint64_t address, uint32_t width, uint64_t expected, uint64_t desired) const;
  [[nodiscard]] VmAccessOutcome
  atomic_modify(uint64_t address, uint32_t width,
                const PhysicalMemoryAccess::AtomicMutation &mutation) const;
  /// @brief Apply one atomic mutation per active lane under one revocation lease.
  /// @details Equivalent to calling atomic_modify() for each set bit of
  /// @p lane_mask from @p next_lane upward, in lane order, except that the
  /// shared revocation lease is taken once and one translated span is reused
  /// by every lane whose operand it covers. Every lane's backing mutation is
  /// still an independent atomic, and translation failures are reported per
  /// lane exactly as atomic_modify() reports them. On return @p next_lane is
  /// the first lane not yet applied: the address count when all completed, or
  /// the failing lane, so a retry resumes there. No translation outlives the call.
  /// @param lane_addresses At most 64 per-lane virtual operand addresses.
  /// @param mutation Invoked as mutation(lane, bytes) once per serviced lane.
  [[nodiscard]] VmAccessOutcome
  atomic_modify_lanes(std::span<const uint64_t> lane_addresses, uint64_t lane_mask, uint32_t width,
                      const PhysicalMemoryAccess::AtomicLaneMutation &mutation,
                      uint32_t &next_lane) const;
  [[nodiscard]] std::byte *resolve_host_pointer(uint64_t address, std::size_t size = 1) const;
  [[nodiscard]] std::pair<uint64_t, uint64_t> host_range(uint64_t address) const;

private:
  friend class GpuVm;

  GpuVmAccess(AddressSpaceHandle address_space, AddressSpaceInfo info,
              std::shared_ptr<GpuVmAccessState> access_state);

  friend class GpuVmTransferBatch;
  void report_terminal_fault(uint64_t address, VmAccessKind access, VmAccessOutcome outcome) const;
  [[nodiscard]] VmAccessOutcome probe_impl(uint64_t address, std::size_t size, VmAccessKind access,
                                           bool report_fault) const;
  template <typename Span>
  [[nodiscard]] VmAccessOutcome
  transfer_tokenized(uint64_t address, Span bytes, std::size_t &completed_bytes,
                     VmTransferToken &token, VmAccessKind access, bool allow_deferred,
                     const VmTransferMaintenance &maintenance, const VmTransferIngress &ingress,
                     const VmPrivateUcGttCopySource &copy_source,
                     GpuVmTransferBatch *batch = nullptr,
                     std::shared_ptr<const PendingCacheFill> *fill = nullptr) const;

  AddressSpaceHandle address_space_;
  AddressSpaceInfo info_;
  uint64_t cache_identity_;
  std::shared_ptr<GpuVmAccessState> access_state_;
};

/// @brief Shared snapshot storage with metadata isolated from reference-count updates.
using GpuVmAccessSnapshot = util::RefCountedCacheAligned<GpuVmAccess>;

} // namespace rocjitsu::amdgpu
