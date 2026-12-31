// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/kmd/linux/legacy_gpu_vm.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <unordered_map>

#if defined(__SANITIZE_ADDRESS__)
#define RJ_LEGACY_GPU_MEMORY_FIXTURE_WITH_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define RJ_LEGACY_GPU_MEMORY_FIXTURE_WITH_ASAN 1
#endif
#endif

namespace rocjitsu::amdgpu {

/// @brief Test-only access to legacy compatibility implementation details.
class LegacyAddressSpaceTestAccess {
public:
  static uintptr_t shared_backing_base(unsigned major, unsigned minor, uint64_t inode) {
    return LegacyAddressSpace::shared_backing_base(major, minor, inode);
  }

  static uintptr_t backing_key_for(const void *address) {
    const auto mapping = rocjitsu::host_mapping_lock().lock_shared();
    return LegacyAddressSpace::host_backing_key(reinterpret_cast<uintptr_t>(address));
  }

  static auto *backing_atomic_mutex_for(const void *address) {
    const auto mapping = rocjitsu::host_mapping_lock().lock_shared();
    return &LegacyAddressSpace::backing_atomic_mutex(
        LegacyAddressSpace::host_backing_key(reinterpret_cast<uintptr_t>(address)));
  }

  static auto lock_contended_reader(LegacyAddressSpace::BackingStripeLock &stripe) {
    return stripe.lock_contended_reader();
  }

  static uintptr_t colliding_row_region(uintptr_t key) {
    using Space = LegacyAddressSpace;
    // A real key equal to the full-drain sentinel shares its neighbors' tag.
    static_assert(Space::BackingStripeLock::row_region_tag(UINTPTR_MAX) ==
                  Space::BackingStripeLock::row_region_tag(UINTPTR_MAX - 1));
    const uintptr_t region = uintptr_t{1} << Space::BackingStripeLock::kRowRegionShift;
    for (size_t i = 0; i < Space::kBackingAtomicLockStripes; ++i) {
      const uintptr_t other = region + (i << Space::kBackingAtomicGranuleShift);
      if (Space::backing_atomic_mutex_index(other) == Space::backing_atomic_mutex_index(key) &&
          Space::BackingStripeLock::row_region_tag(other) !=
              Space::BackingStripeLock::row_region_tag(key)) {
        return other;
      }
    }
    return key;
  }

  static auto split_copy_stripes(const uint8_t *host, uintptr_t first, uintptr_t last) {
    return LegacyAddressSpace::backing_copy_stripes(host, 2, [=](uintptr_t target) {
      return target == reinterpret_cast<uintptr_t>(host) ? first : last;
    });
  }

  static constexpr bool kBatchesRows = !LegacyAddressSpace::kCheckAsanBacking;
  using RowLease = LegacyAddressSpace::BackingStripeLock::RowLease;

  static uint64_t rejected_identity_accesses(const LegacyAddressSpace &address_space) {
    return address_space.rejected_identity_accesses_.load(std::memory_order_relaxed);
  }

  static PageWritability page_writability(const uint8_t *page) {
    return LegacyAddressSpace::host_page_writability(page);
  }

  static void set_proc_maps_open_failure(bool fail) {
    LegacyAddressSpace::proc_maps_open_failure_for_test_.store(fail, std::memory_order_relaxed);
  }

  static void set_default_passthrough(LegacyAddressSpace &address_space, bool passthrough) {
    address_space.set_default_passthrough(passthrough);
  }

#if defined(RJ_LEGACY_GPU_MEMORY_FIXTURE_WITH_ASAN)
  static void set_page_table_unlocked_hook(LegacyAddressSpace &address_space,
                                           std::function<void()> *hook) {
    address_space.asan_page_table_unlocked_hook_.store(hook, std::memory_order_release);
  }

  static constexpr size_t metadata_retry_limit() { return LegacyAddressSpace::kMaxMetadataRetries; }
#endif
};

} // namespace rocjitsu::amdgpu

namespace rocjitsu::test {

class ScopedHostMappingObservation {
public:
  explicit ScopedHostMappingObservation(bool observed) : previous_(current()) {
    host_mapping_lock().set_mapping_changes_observed(observed);
  }

  ~ScopedHostMappingObservation() { host_mapping_lock().set_mapping_changes_observed(previous_); }

  ScopedHostMappingObservation(const ScopedHostMappingObservation &) = delete;
  ScopedHostMappingObservation &operator=(const ScopedHostMappingObservation &) = delete;

private:
  static bool current() {
    const auto mapping = host_mapping_lock().lock_shared();
    return host_mapping_lock().mapping_changes_observed();
  }

  bool previous_;
};

/// @brief Test-only owner that keeps legacy mappings under a real GpuVm.
class LegacyGpuMemoryFixture : public amdgpu::GpuMemory {
public:
  explicit LegacyGpuMemoryFixture(std::string name,
                                  amdgpu::MemoryTransactionPolicy transactions = {})
      : GpuMemory(std::move(name), transactions), direct_address_space_(*this),
        legacy_vm_(gpu_vm_, this) {}

  using GpuMemory::read32;
  using GpuMemory::write32;

  void
  register_process(uint32_t vmid, amdgpu::LegacyPageTable *page_table,
                   util::DistributedSharedMutex *page_table_mutex,
                   const uint64_t *page_table_generation = nullptr,
                   std::shared_ptr<util::DistributedSharedMutex> request_mutex = {},
                   util::IntrusiveSharedPtr<const amdgpu::VmMutationEpoch> mutation_epoch = {},
                   std::shared_ptr<amdgpu::LegacyPageTableCacheState> page_table_cache_state = {}) {
    unregister_process(vmid);
    const amdgpu::AddressSpaceHandle handle = legacy_vm_.register_address_space(
        vmid, {.page_table = page_table,
               .page_table_mutex = page_table_mutex,
               .page_table_generation = page_table_generation,
               .request_mutex = std::move(request_mutex),
               .mutation_epoch = std::move(mutation_epoch),
               .page_table_cache_state = std::move(page_table_cache_state),
               .client_pid = client_pids_[vmid],
               .client_mem_fd = -1,
               .passthrough = passthrough_,
               .fault_reporter = fault_reporter_});
    if (handle) {
      handles_[vmid] = handle;
      if (amdgpu::LegacyAddressSpace *address_space = legacy_vm_.address_space(vmid)) {
        amdgpu::LegacyAddressSpaceTestAccess::set_default_passthrough(*address_space, passthrough_);
      }
    }
  }

  void unregister_process(uint32_t vmid) {
    auto handle = handles_.find(vmid);
    if (handle == handles_.end()) {
      return;
    }
    (void)legacy_vm_.unregister_address_space(handle->second);
    handles_.erase(handle);
  }

  void set_process_client_pid(uint32_t vmid, pid_t client_pid) {
    client_pids_[vmid] = client_pid;
    auto handle = handles_.find(vmid);
    if (handle != handles_.end()) {
      (void)legacy_vm_.set_client_pid(handle->second, client_pid);
    }
  }

  void set_process_mem_fd(uint32_t vmid, int mem_fd) {
    auto handle = handles_.find(vmid);
    if (handle != handles_.end()) {
      (void)legacy_vm_.set_client_mem_fd(handle->second, mem_fd);
    }
  }

  void set_passthrough(bool passthrough) {
    passthrough_ = passthrough;
    amdgpu::LegacyAddressSpaceTestAccess::set_default_passthrough(direct_address_space_,
                                                                  passthrough);
    for (const auto &[vmid, handle] : handles_) {
      (void)legacy_vm_.set_passthrough(handle, passthrough);
      if (amdgpu::LegacyAddressSpace *address_space = legacy_vm_.address_space(vmid)) {
        amdgpu::LegacyAddressSpaceTestAccess::set_default_passthrough(*address_space, passthrough);
      }
    }
  }

  [[nodiscard]] bool passthrough() const { return passthrough_; }

  void set_memory_fault_reporter(amdgpu::MemoryFaultReporter *reporter) {
    fault_reporter_ = reporter;
    for (const auto &[vmid, handle] : handles_) {
      (void)vmid;
      (void)legacy_vm_.set_fault_reporter(handle, reporter);
    }
  }

  amdgpu::GpuVm &gpu_vm() { return gpu_vm_; }

  amdgpu::LegacyAddressSpace &legacy_address_space(uint32_t vmid = 0) {
    if (amdgpu::LegacyAddressSpace *address_space = legacy_vm_.address_space(vmid)) {
      return *address_space;
    }
    if (vmid == 0 && !handles_.empty()) {
      return *legacy_vm_.address_space(handles_.begin()->first);
    }
    return direct_address_space_;
  }
  const amdgpu::LegacyAddressSpace &legacy_address_space(uint32_t vmid = 0) const {
    if (const amdgpu::LegacyAddressSpace *address_space = legacy_vm_.address_space(vmid)) {
      return *address_space;
    }
    if (vmid == 0 && !handles_.empty()) {
      return *legacy_vm_.address_space(handles_.begin()->first);
    }
    return direct_address_space_;
  }

  operator amdgpu::LegacyAddressSpace &() { return legacy_address_space(); }
  operator const amdgpu::LegacyAddressSpace &() const { return legacy_address_space(); }

  uint8_t *resolve_host_ptr(uint64_t addr, uint32_t vmid = 0, size_t size = 1) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->resolve_host_ptr(addr, vmid, size);
  }

  bool has_host_backing(uint64_t addr, uint32_t vmid, size_t size) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->has_host_backing(addr, vmid, size);
  }

  uint8_t *translate_debug(uint64_t addr, uint32_t vmid, size_t size = 1) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->translate_debug(addr, vmid, size);
  }

  std::pair<uint64_t, uint64_t> find_host_range(uint64_t addr, uint32_t vmid) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->find_host_range(addr, vmid);
  }

  amdgpu::Mtype pte_mtype(uint64_t addr, uint32_t vmid = 0) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->pte_mtype(addr, vmid);
  }

  bool has_page_mapping(uint64_t addr, uint32_t vmid = 0) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->has_page_mapping(addr, vmid);
  }

  bool has_range_mapping(uint64_t addr, size_t size, uint32_t vmid = 0) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->has_range_mapping(addr, size, vmid);
  }

  bool is_mapped(uint64_t addr, uint32_t vmid = 0) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->is_mapped(addr, vmid);
  }

  bool is_range_mapped(uint64_t addr, size_t size, uint32_t vmid = 0) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->is_range_mapped(addr, size, vmid);
  }

  bool is_fetchable(uint64_t addr, uint32_t vmid = 0) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->is_fetchable(addr, vmid);
  }

  amdgpu::AccessOutcome check_range(uint64_t addr, size_t size, uint32_t vmid) {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->check_range(addr, size, vmid);
  }

  uint8_t read8(uint64_t addr, uint32_t vmid) const {
    const auto address_space = retain_legacy_address_space(vmid);
    uint8_t value = 0;
    (void)address_space->read_block(addr, std::span<uint8_t>(&value, 1), vmid);
    return value;
  }

  uint32_t read32(uint64_t addr, uint32_t vmid) const {
    const auto address_space = retain_legacy_address_space(vmid);
    uint32_t value = 0;
    (void)address_space->read_block(
        addr, std::span<uint8_t>(reinterpret_cast<uint8_t *>(&value), sizeof(value)), vmid);
    return value;
  }

  uint64_t read64(uint64_t addr, uint32_t vmid) const {
    const auto address_space = retain_legacy_address_space(vmid);
    uint64_t value = 0;
    (void)address_space->read_block(
        addr, std::span<uint8_t>(reinterpret_cast<uint8_t *>(&value), sizeof(value)), vmid);
    return value;
  }

  void write8(uint64_t addr, uint8_t value, uint32_t vmid) {
    const auto address_space = retain_legacy_address_space(vmid);
    (void)address_space->write_block(addr, std::span<const uint8_t>(&value, 1), vmid);
  }

  void write32(uint64_t addr, uint32_t value, uint32_t vmid) {
    const auto address_space = retain_legacy_address_space(vmid);
    (void)address_space->write_block(
        addr, std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(&value), sizeof(value)),
        vmid);
  }

  void write64(uint64_t addr, uint64_t value, uint32_t vmid) {
    const auto address_space = retain_legacy_address_space(vmid);
    (void)address_space->write_block(
        addr, std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(&value), sizeof(value)),
        vmid);
  }

  amdgpu::AccessOutcome read_block(uint64_t addr, std::span<uint8_t> bytes, uint32_t vmid) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->read_block(addr, bytes, vmid);
  }

  amdgpu::AccessOutcome write_block(uint64_t addr, std::span<const uint8_t> bytes, uint32_t vmid) {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->write_block(addr, bytes, vmid);
  }

  amdgpu::CopyOutcome copy_block(uint64_t destination, uint64_t source, size_t size,
                                 uint32_t vmid = 0) {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->copy_block(destination, source, size, vmid);
  }

  template <typename F>
  void atomic_rmw(uint64_t addr, uint32_t size, F &&mutation, uint32_t vmid = 0) {
    const auto address_space = retain_legacy_address_space(vmid);
    address_space->atomic_rmw(addr, size, std::forward<F>(mutation), vmid);
  }

  amdgpu::AccessOutcome atomic_fetch_add64(uint64_t addr, uint64_t amount, uint32_t vmid) {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->atomic_fetch_add64(addr, amount, vmid);
  }

  amdgpu::AccessOutcome atomic_fetch_sub64(uint64_t addr, int64_t amount, uint32_t vmid) {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->atomic_fetch_sub64(addr, amount, vmid);
  }

  amdgpu::CopyOutcome atomic_load(uint64_t addr, uint32_t size, uint64_t &value,
                                  uint32_t vmid) const {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->atomic_load(addr, size, value, vmid);
  }

  amdgpu::AccessOutcome atomic_store(uint64_t addr, uint32_t size, uint64_t value, uint32_t vmid) {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->atomic_store(addr, size, value, vmid);
  }

  amdgpu::AccessOutcome atomic_compare_exchange(uint64_t addr, uint32_t size, uint64_t expected,
                                                uint64_t desired, uint64_t &observed,
                                                bool &exchanged, uint32_t vmid) {
    const auto address_space = retain_legacy_address_space(vmid);
    return address_space->atomic_compare_exchange(addr, size, expected, desired, observed,
                                                  exchanged, vmid);
  }

  [[nodiscard]] uint64_t rejected_identity_accesses() const {
    return amdgpu::LegacyAddressSpaceTestAccess::rejected_identity_accesses(legacy_address_space());
  }

#if defined(RJ_LEGACY_GPU_MEMORY_FIXTURE_WITH_ASAN)
  void set_page_table_unlocked_hook(std::function<void()> *hook) {
    amdgpu::LegacyAddressSpaceTestAccess::set_page_table_unlocked_hook(legacy_address_space(),
                                                                       hook);
  }

  static constexpr size_t metadata_retry_limit() {
    return amdgpu::LegacyAddressSpaceTestAccess::metadata_retry_limit();
  }
#endif

private:
  std::shared_ptr<amdgpu::LegacyAddressSpace> retain_legacy_address_space(uint32_t vmid) {
    if (auto address_space = legacy_vm_.address_space_snapshot(vmid)) {
      return address_space;
    }
    if (vmid == 0 && !handles_.empty()) {
      return legacy_vm_.address_space_snapshot(handles_.begin()->first);
    }
    return std::shared_ptr<amdgpu::LegacyAddressSpace>(&direct_address_space_,
                                                       [](amdgpu::LegacyAddressSpace *) {});
  }

  std::shared_ptr<const amdgpu::LegacyAddressSpace>
  retain_legacy_address_space(uint32_t vmid) const {
    if (auto address_space = legacy_vm_.address_space_snapshot(vmid)) {
      return address_space;
    }
    if (vmid == 0 && !handles_.empty()) {
      return legacy_vm_.address_space_snapshot(handles_.begin()->first);
    }
    return std::shared_ptr<const amdgpu::LegacyAddressSpace>(
        &direct_address_space_, [](const amdgpu::LegacyAddressSpace *) {});
  }

  amdgpu::GpuVm gpu_vm_;
  amdgpu::LegacyAddressSpace direct_address_space_;
  amdgpu::LegacyGpuVmAdapter legacy_vm_;
  std::unordered_map<uint32_t, amdgpu::AddressSpaceHandle> handles_;
  std::unordered_map<uint32_t, pid_t> client_pids_;
  bool passthrough_ = false;
  amdgpu::MemoryFaultReporter *fault_reporter_ = nullptr;
};

} // namespace rocjitsu::test

#if defined(RJ_LEGACY_GPU_MEMORY_FIXTURE_WITH_ASAN)
#undef RJ_LEGACY_GPU_MEMORY_FIXTURE_WITH_ASAN
#endif
