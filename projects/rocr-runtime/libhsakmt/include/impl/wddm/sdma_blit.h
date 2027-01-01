/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <cstdint>

#include "impl/wddm/status.h"
#include "impl/wddm/types.h"

namespace wsl {
namespace thunk {

class WDDMDevice;
class GpuMemory;
class SDMAQueue;

// A device-private SDMA engine the thunk submits its own copies through.
//
// Distinct from the SDMA queues created for ROCr: those are built around a ring the client
// supplies and the client drives them. This one owns its ring and runs to completion inside
// the call, so a thunk entry point can move data between two allocations without a client.
//
// Deliberately below ROCr's memory_lock_: a copy issued from a thunk memory entry point
// allocates its ring on first use, and doing that here cannot re-enter the caller's locks.
class SdmaBlit {
 public:
  explicit SdmaBlit(WDDMDevice* device) : device_(device) {}
  ~SdmaBlit();

  SdmaBlit(const SdmaBlit&) = delete;
  SdmaBlit& operator=(const SdmaBlit&) = delete;

  // Builds the ring and the queue. Safe to call repeatedly; only the first call does work.
  ErrorCode Init();

  // Copies Size bytes from Src to Dst. Neither has to carry a GPU address: an allocation
  // without one is mapped at a scratch VA for the duration of the copy. Returns once the
  // engine has retired the last packet.
  ErrorCode Copy(GpuMemory* dst, GpuMemory* src, uint64_t size);

 private:
  // Borrows a GPU address for an allocation that has none, and gives it back on scope exit.
  class ScratchVa {
   public:
    ScratchVa(GpuMemory* mem, uint64_t size) : mem_(mem), size_(size) {}
    ~ScratchVa();
    ErrorCode Acquire();
    uint64_t addr() const { return addr_; }

   private:
    GpuMemory* mem_;
    uint64_t size_;
    uint64_t addr_ = 0;
    bool mapped_ = false;
    bool owns_va_ = false;
  };

  // Blocks until the engine reports it has retired fence_id. False on timeout.
  bool WaitForFence(uint64_t fence_id);

  WDDMDevice* device_ = nullptr;
  GpuMemory* ring_ = nullptr;
  SDMAQueue* queue_ = nullptr;
  uint64_t ring_size_ = 0;
};

}  // namespace thunk
}  // namespace wsl
