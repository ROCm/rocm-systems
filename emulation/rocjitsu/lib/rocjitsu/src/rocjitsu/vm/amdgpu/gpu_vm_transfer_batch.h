// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"

namespace rocjitsu::amdgpu {

/// Consecutive synchronous accesses share a PT permit and one exclusive cache
/// boundary. A deferred owner takes its own locks after the batch releases both.
/// Only the byte count and token outlive this issue attempt.
class GpuVmTransferBatch {
public:
  /// Private transfers require instruction-owned buffers. Do not allocate or
  /// invoke callbacks between effects. The batch can hold mapping, page-table
  /// and raw write leases until refusal or destruction.
  GpuVmTransferBatch(const GpuVmAccess &access, DeviceCacheCoherence &coherence,
                     size_t &completed_bytes, VmTransferToken &token, bool allow_private = false);
  ~GpuVmTransferBatch();
  VmAccessOutcome read(uint64_t address, std::span<std::byte> bytes) {
    // Between effects the state lock is held only for a live private session.
    if (state_lock_.owns_lock() && try_read(address, bytes))
      return VmAccessOutcome::Complete;
    return read_slow(address, bytes);
  }

  VmAccessOutcome write(uint64_t address, std::span<const std::byte> bytes) {
    if (state_lock_.owns_lock() && grant_ && grant_.covers(address, bytes.size()) &&
        private_transfer_->try_write(address, bytes, grant_))
      return VmAccessOutcome::Complete;
    return write_slow(address, bytes);
  }

private:
  friend class GpuVmAccess;
  bool try_read(uint64_t address, std::span<std::byte> bytes) {
    // A live grant also proves the span is nonempty and cannot wrap.
    const bool allowed = grant_ ? grant_.covers(address, bytes.size())
                                : !bytes.empty() && bytes.size() - 1 <= UINT64_MAX - address;
    return allowed && private_transfer_->try_read(address, bytes);
  }
  VmAccessOutcome read_slow(uint64_t address, std::span<std::byte> bytes);
  VmAccessOutcome write_slow(uint64_t address, std::span<const std::byte> bytes);
  template <typename Byte> VmAccessOutcome transfer(uint64_t address, std::span<Byte> bytes);
  VmAccessOutcome acquire();
  void end_private();
  void release();

  const GpuVmAccess &access_;
  DeviceCacheCoherence &coherence_;
  size_t &completed_bytes_;
  VmTransferToken &token_;
  // Allocate before admission and destroy only after releasing every lock.
  std::unique_ptr<VmPrivateTransfer> private_transfer_;
  MemoryIngressPermit pt_permit_;
  std::optional<DeviceCacheCoherence::AtomicBoundary> boundary_;
  std::shared_lock<util::DistributedSharedMutex> state_lock_;
  VmLocalGrantView grant_;
  bool try_private_ = false;
};

} // namespace rocjitsu::amdgpu
