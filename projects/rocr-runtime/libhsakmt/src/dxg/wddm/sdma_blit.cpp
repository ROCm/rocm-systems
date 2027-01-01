/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "impl/wddm/sdma_blit.h"

#include <atomic>
#include <cinttypes>
#include <algorithm>
#include <cstring>

#include "impl/wddm/gpu_memory.h"
#include "impl/wddm/device.h"
#include "impl/wddm/queue.h"
#include "util/utils.h"

namespace wsl {
namespace thunk {

namespace {

// SDMA linear copy, as defined by SDMA_PKT_COPY_LINEAR. Seven dwords: header, byte count,
// parameters, then the two 64-bit addresses. Spelled out here rather than shared with ROCr's
// sdma_registers.h, which the thunk must not include.
constexpr uint32_t kSdmaOpcodeCopy = 1;
constexpr uint32_t kSdmaSubopCopyLinear = 0;
constexpr uint32_t kCopyPacketDwords = 7;
constexpr uint32_t kCopyPacketBytes = kCopyPacketDwords * sizeof(uint32_t);

// COUNT is 1-based and 22 bits wide, so one packet moves at most 0x400000 bytes. Round down
// to a 32-byte multiple so a chunk boundary never splits a cache line.
constexpr uint64_t kMaxBytesPerPacket = 0x3fffe0;

// Ring sized to hold a long run of packets plus the submit epilogue. Power of two: the queue
// wraps the write index with a mask, not a modulo.
constexpr uint64_t kRingBytes = 64 * 1024;

void WriteCopyPacket(uint32_t* dw, uint64_t dst_va, uint64_t src_va, uint64_t bytes) {
  dw[0] = kSdmaOpcodeCopy | (kSdmaSubopCopyLinear << 8);
  dw[1] = static_cast<uint32_t>(bytes - 1);  // COUNT is 1-based
  dw[2] = 0;                                 // default scope and temporal hints
  dw[3] = static_cast<uint32_t>(src_va);
  dw[4] = static_cast<uint32_t>(src_va >> 32);
  dw[5] = static_cast<uint32_t>(dst_va);
  dw[6] = static_cast<uint32_t>(dst_va >> 32);
}

}  // namespace

// ================================================================================================
ErrorCode SdmaBlit::ScratchVa::Acquire() {
  // An allocation that already carries an address is reachable as it stands; borrowing a
  // second one would only risk disturbing the mapping the caller depends on.
  if (mem_->GpuAddress() != 0) {
    addr_ = mem_->GpuAddress();
    return ErrorCode::Success;
  }

  gpusize va = 0;
  const gpusize alignment = mem_->Alignment() != 0 ? mem_->Alignment() : 0x10000;
  auto code = dxg_runtime->ReserveGpuVirtualAddress(mem_->Domain(), 0, size_, &va, alignment,
                                                    false);
  if (code != ErrorCode::Success) {
    pr_err("[blit] could not reserve %" PRIu64 " bytes of scratch VA (code=%d)\n",
           static_cast<uint64_t>(size_), static_cast<int>(code));
    return code;
  }
  owns_va_ = true;
  addr_ = va;

  code = mem_->MapGpuVirtualAddress(va, size_, 0);
  if (code != ErrorCode::Success) {
    pr_err("[blit] could not map scratch VA %p (code=%d)\n", reinterpret_cast<void*>(va),
           static_cast<int>(code));
    return code;
  }
  mapped_ = true;

  code = mem_->MakeResident();
  if (code != ErrorCode::Success) {
    pr_err("[blit] could not make the copy operand resident (code=%d)\n",
           static_cast<int>(code));
    return code;
  }

  return ErrorCode::Success;
}

SdmaBlit::ScratchVa::~ScratchVa() {
  if (mapped_) mem_->UnmapGpuVirtualAddress(addr_, size_, 0);
  if (owns_va_) dxg_runtime->FreeGpuVirtualAddress(mem_->Domain(), addr_, size_);
}

// ================================================================================================
SdmaBlit::~SdmaBlit() {
  delete queue_;
  queue_ = nullptr;
  delete ring_;
  ring_ = nullptr;
}

ErrorCode SdmaBlit::Init() {
  if (queue_ != nullptr) return ErrorCode::Success;

  // The ring is read by the engine and written here, so it has to be a system allocation:
  // those carry one address that is both the CPU pointer and the GPU address.
  GpuMemoryCreateInfo create_info{};
  create_info.size = kRingBytes;
  create_info.domain = Wkmi::kSystem;
  create_info.flags.alloc_va = 1;

  GpuMemory* ring = nullptr;
  auto code = device_->CreateGpuMemory(create_info, &ring);
  if (code != ErrorCode::Success) {
    pr_err("[blit] ring allocation failed (code=%d)\n", static_cast<int>(code));
    return code;
  }
  if (ring->CpuAddress() == nullptr || ring->GpuAddress() == 0) {
    pr_err("[blit] ring is not addressable from both sides\n");
    delete ring;
    return ErrorCode::Unknown;
  }
  std::memset(ring->CpuAddress(), 0, kRingBytes);

  // Without a native user queue the legacy SWS path submits an IB instead. The blit is its
  // own queue's only producer, so both submit from this thread.
  const uint32_t engine = device_->GetSdmaEngine(0);
  const bool use_hws = device_->IsSdmaSupported() && device_->IsHwsEnabled(engine);

  auto* queue = new SDMAQueue(device_, ring->CpuAddress(), kRingBytes, engine, use_hws);
  if (queue->GetCmdbufAddr() == 0 || queue->syncobj == 0) {
    pr_err("[blit] SDMA queue creation failed\n");
    delete queue;
    delete ring;
    return ErrorCode::Unknown;
  }

  ring_ = ring;
  queue_ = queue;
  ring_size_ = kRingBytes;
  return ErrorCode::Success;
}

bool SdmaBlit::WaitForFence(uint64_t fence_id) {
  uint64_t value = fence_id;
  if (!device_->CpuWait(&queue_->syncobj, &value, 1, false)) {
    pr_err("[blit] wait for fence %" PRIu64 " failed\n", fence_id);
    return false;
  }
  return true;
}

ErrorCode SdmaBlit::Copy(GpuMemory* dst, GpuMemory* src, uint64_t size) {
  if (dst == nullptr || src == nullptr) return ErrorCode::InvalidateParams;
  if (size == 0) return ErrorCode::Success;

  auto code = Init();
  if (code != ErrorCode::Success) return code;

  ScratchVa src_va(src, size);
  code = src_va.Acquire();
  if (code != ErrorCode::Success) return code;

  ScratchVa dst_va(dst, size);
  code = dst_va.Acquire();
  if (code != ErrorCode::Success) return code;

  // Both operands may have just become resident, and the engine must not read pages a queued
  // paging operation has yet to place.
  if (!device_->WaitOnPagingFenceFromCpu()) {
    pr_err("[blit] paging fence wait failed before the copy\n");
    return ErrorCode::Unknown;
  }

  char* const ring_base = reinterpret_cast<char*>(ring_->CpuAddress());
  const bool native = queue_->IsNativeSdma();
  // Only native submission appends a progress fence to the span.
  const uint64_t epilogue = native ? SDMAQueue::kHwQueueEpilogueBytes : 0;
  const uint64_t packets_per_batch = (ring_size_ - epilogue) / kCopyPacketBytes;

  uint64_t offset = 0;
  while (offset < size) {
    // Fill the ring with as many chunks as it holds, then submit once and wait.
    uint64_t packets = 0;
    uint64_t probe = offset;
    while (probe < size && packets < packets_per_batch) {
      probe += std::min(size - probe, kMaxBytesPerPacket);
      packets++;
    }
    const uint64_t packet_bytes = packets * kCopyPacketBytes;
    const uint64_t batch_bytes = packet_bytes + epilogue;

    /* Native reads the ring at the write pointer and must not straddle the ring end, so skip
       the tail. Legacy submits an IB by address, so it rewrites from the base. */
    uint64_t* const wptr = queue_->GetRingWptr();
    uint64_t start = 0;
    if (native) {
      start = *wptr;
      if ((start % ring_size_) + batch_bytes > ring_size_)
        start += ring_size_ - (start % ring_size_);
    }

    char* out = ring_base + (start % ring_size_);
    for (uint64_t i = 0; i < packets; i++) {
      const uint64_t chunk = std::min(size - offset, kMaxBytesPerPacket);
      WriteCopyPacket(reinterpret_cast<uint32_t*>(out), dst_va.addr() + offset,
                      src_va.addr() + offset, chunk);
      out += kCopyPacketBytes;
      offset += chunk;
    }

    if (native) {
      const uint64_t end = start + batch_bytes;
      *wptr = end;
      if (!queue_->SubmitNative(start, end)) {
        pr_err("[blit] submit failed at offset %" PRIu64 " of %" PRIu64 "\n", offset, size);
        return ErrorCode::Unknown;
      }
      if (!WaitForFence(queue_->hwqueue_fence_id_)) return ErrorCode::Unknown;
    } else {
      queue_->PreparePacket(0, packet_bytes);
      std::atomic_thread_fence(std::memory_order_release);
      if (queue_->Submit() != HSA_STATUS_SUCCESS) {
        pr_err("[blit] IB submit failed at offset %" PRIu64 " of %" PRIu64 "\n", offset, size);
        return ErrorCode::Unknown;
      }
      queue_->WaitQueue();
    }
  }

  return ErrorCode::Success;
}

// ================================================================================================
SdmaBlit* WDDMDevice::Blit() {
  std::lock_guard<std::mutex> guard(blit_lock_);
  // One attempt only: a device that cannot build the queue will not start being able to, and
  // retrying per copy would pay the whole failed setup each time.
  if (blit_tried_) return blit_;
  blit_tried_ = true;

  auto* blit = new SdmaBlit(this);
  if (blit->Init() != ErrorCode::Success) {
    delete blit;
    return nullptr;
  }
  blit_ = blit;
  return blit_;
}

}  // namespace thunk
}  // namespace wsl
