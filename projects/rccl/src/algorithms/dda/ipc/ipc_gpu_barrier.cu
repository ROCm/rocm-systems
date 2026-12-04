/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Derived from Meta torchcomms comms/common/IpcGpuBarrier.cu.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include <cassert>
#include <memory>

#include "algorithms/dda/ipc/ipc_gpu_barrier.h"

#include "bitops.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"

#include <cuda_runtime.h>

namespace dda::common {

__host__ DeviceMailbox::DeviceMailbox(int nRanks, int nBlocks, void* flagsBuf)
  : nBlocks_(nBlocks), flags_(static_cast<FlagType*>(flagsBuf)) {
  assert(nRanks == NRANKS);
}

/* static */ __host__ std::pair<std::unique_ptr<DeviceBuffer>, DeviceMailbox> DeviceMailbox::mallocAndInit(
  int nRanks, int nBlocks) {
  assert(nRanks == NRANKS);
  /* HIP pools fine-grained buffers under its fragment-pool cutoff into one
   * exported chunk (ROCM-34219). After peers close one mailbox from that
   * chunk, hipIpcOpenMemHandle of a later mailbox in it returns
   * hipErrorInvalidDevicePointer. Pad to CUDA_IPC_MIN so each mailbox is its
   * own allocation, and drop the pad once ROCM-34219 is fixed. */
  size_t allocBytes = nRanks * nBlocks * sizeof(FlagType);
  ALIGN_SIZE(allocBytes, CUDA_IPC_MIN);
  auto flagBuf = std::make_unique<DeviceBuffer>(allocBytes);
  if (flagBuf == nullptr || flagBuf->get() == nullptr) {
    ERROR("DeviceMailbox::mallocAndInit: allocation failed");
    return {nullptr, DeviceMailbox{}};
  }
  cudaError_t err = cudaMemset(flagBuf->get(), 0, nRanks * nBlocks * sizeof(FlagType));
  if (err != cudaSuccess) {
    WARN("DeviceMailbox::mallocAndInit: cudaMemset failed (%s)", cudaGetErrorString(err));
    return {nullptr, DeviceMailbox{}};
  }
  DeviceMailbox mailbox{nRanks, nBlocks, static_cast<FlagType*>(flagBuf->get())};
  return {std::move(flagBuf), mailbox};
}

__host__ IpcGpuBarrier::IpcGpuBarrier(int nRanks, int nBlocks, int selfRank,
                                      const std::array<DeviceMailbox, NRANKS>& allMailboxes, DdaKernelParams params)
  : nBlocks_(nBlocks), selfRank_(selfRank), allMailboxes_(allMailboxes), params_(params) {
  assert(nRanks == NRANKS);
}

/* static */ __host__ std::pair<std::unique_ptr<IpcGpuBarrierResources>, IpcGpuBarrier> IpcGpuBarrier::mallocAndInit(
  int nRanks, int nBlocks, int selfRank, void* bootstrap, DdaKernelParams params) {
  assert(nRanks == NRANKS);
  auto selfAlloc = DeviceMailbox::mallocAndInit(nRanks, nBlocks);
  auto& selfMboxBuf = selfAlloc.first;
  auto& selfMbox = selfAlloc.second;

  auto memHandler = std::make_unique<ncclIpcMemHandler>(bootstrap, selfRank, nRanks);

  // Joins the exchange even without a mailbox, so the peers do not block in it.
  ncclResult_t result = selfMboxBuf ? memHandler->addSelfDeviceMemPtr(selfMboxBuf->get()) : ncclSuccess;
  if (result == ncclSuccess || result == ncclInProgress) {
    result = memHandler->exchangeMemPtrs();
  } else {
    (void)memHandler->exchangeMemPtrs();
  }
  if (!selfMboxBuf) {
    return {nullptr, IpcGpuBarrier{}};
  }
  if (result != ncclSuccess && result != ncclInProgress) {
    if (ncclDebugNoWarn == 0) {
      INFO(NCCL_ALL, "%s:%d -> %d", __FILE__, __LINE__, result);
    }
    return {nullptr, IpcGpuBarrier{}};
  }

  std::array<DeviceMailbox, NRANKS> allMailboxes;
  for (int i = 0; i < nRanks; i++) {
    if (i == selfRank) {
      allMailboxes[i] = selfMbox;
    } else {
      void* peerPtr = nullptr;
      result = memHandler->getPeerDeviceMemPtr(i, &peerPtr);

      if (result != ncclSuccess && result != ncclInProgress) {
        if (ncclDebugNoWarn == 0) {
          INFO(NCCL_ALL, "%s:%d -> %d", __FILE__, __LINE__, result);
        }
        return {nullptr, IpcGpuBarrier{}};
      }
      allMailboxes[i] = DeviceMailbox(nRanks, nBlocks, peerPtr);
    }
  }

  IpcGpuBarrier barrier(nRanks, nBlocks, selfRank, allMailboxes, params);

  auto resources = std::make_unique<IpcGpuBarrierResources>();
  resources->ipcMemHandler = std::move(memHandler);
  resources->selfMailboxBuf = std::move(selfMboxBuf);
  return {std::move(resources), barrier};
}

} // namespace dda::common
