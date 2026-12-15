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

namespace {

// A null-stream cudaMemset is not ordered before kernels on non-blocking streams. Fill on a private non-blocking
// stream and sync it, so the zeros land before ncclDdaIpcCommInit's ready gather lets any rank launch DDA.
cudaError_t zeroFillSynced(void* ptr, size_t bytes) {
  cudaStream_t stream = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  if (err != cudaSuccess) {
    return err;
  }
  err = cudaMemsetAsync(ptr, 0, bytes, stream);
  const cudaError_t syncErr = cudaStreamSynchronize(stream);
  const cudaError_t destroyErr = cudaStreamDestroy(stream);
  if (err == cudaSuccess) {
    err = syncErr;
  }
  return err != cudaSuccess ? err : destroyErr;
}

} // namespace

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
  if (flagBuf->get() == nullptr) {
    WARN("DeviceMailbox::mallocAndInit: allocation failed");
    return {nullptr, DeviceMailbox{}};
  }
  cudaError_t err = zeroFillSynced(flagBuf->get(), nRanks * nBlocks * sizeof(FlagType));
  if (err != cudaSuccess) {
    WARN("DeviceMailbox::mallocAndInit: zero fill failed (%s)", cudaGetErrorString(err));
    return {nullptr, DeviceMailbox{}};
  }
  DeviceMailbox mailbox{nRanks, nBlocks, static_cast<FlagType*>(flagBuf->get())};
  return {std::move(flagBuf), mailbox};
}

__host__ IpcGpuBarrier::IpcGpuBarrier(int nRanks, int nBlocks, int selfRank,
                                      const std::array<DeviceMailbox, NRANKS>& allMailboxes, DdaKernelParams params,
                                      FlagType* barrierCtl)
  : nBlocks_(nBlocks),
    selfRank_(selfRank),
    allMailboxes_(allMailboxes),
    params_(params),
    barrierCtl_(barrierCtl) {
  assert(nRanks == NRANKS);
}

/* static */ __host__ std::pair<std::unique_ptr<IpcGpuBarrierResources>, IpcGpuBarrier> IpcGpuBarrier::mallocAndInit(
  int nRanks, int nBlocks, int selfRank, void* bootstrap, DdaKernelParams params) {
  assert(nRanks == NRANKS);
  assert(nBlocks <= kIpcEpochMaxBlocks);
  auto selfAlloc = DeviceMailbox::mallocAndInit(nRanks, nBlocks);
  auto& selfMbox = selfAlloc.second;
  auto resources = std::make_unique<IpcGpuBarrierResources>();
  resources->selfMailboxBuf = std::move(selfAlloc.first);
  resources->ipcMemHandler = std::make_unique<ncclIpcMemHandler>(bootstrap, selfRank, nRanks);
  auto& selfMboxBuf = resources->selfMailboxBuf;
  auto& memHandler = resources->ipcMemHandler;

  ncclResult_t result = memHandler->addSelfDeviceMemPtr(selfMboxBuf ? selfMboxBuf->get() : nullptr);
  const ncclResult_t exchangeResult = memHandler->exchangeMemPtrs();
  if (result == ncclSuccess || result == ncclInProgress) {
    result = exchangeResult;
  }
  if (!selfMboxBuf || (result != ncclSuccess && result != ncclInProgress)) {
    if (ncclDebugNoWarn == 0) {
      INFO(NCCL_ALL, "%s:%d -> %d", __FILE__, __LINE__, result);
    }
    return {std::move(resources), IpcGpuBarrier{}};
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
        return {std::move(resources), IpcGpuBarrier{}};
      }
      allMailboxes[i] = DeviceMailbox(nRanks, nBlocks, peerPtr);
    }
  }

  // After the exchange, so a local failure here still lets every rank agree on ready = 0 in ncclDdaIpcCommInit.
  // A separate small allocation avoids stale writes from a revoked comm under a known runtime coherence issue.
  // Zeroed epochs make every block's first barrier post epoch 1 on every rank.
  auto ctlBuf = std::make_unique<DeviceBuffer>(kIpcBarrierCtlBytes);
  if (ctlBuf->get() == nullptr || zeroFillSynced(ctlBuf->get(), kIpcBarrierCtlBytes) != cudaSuccess) {
    WARN("IpcGpuBarrier::mallocAndInit: barrier control words allocation or zero fill failed");
    return {std::move(resources), IpcGpuBarrier{}};
  }

  IpcGpuBarrier barrier(nRanks, nBlocks, selfRank, allMailboxes, params, static_cast<FlagType*>(ctlBuf->get()));

  resources->barrierCtlBuf = std::move(ctlBuf);
  resources->initialized = true;
  return {std::move(resources), barrier};
}

} // namespace dda::common
