/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include <memory>
#include <vector>

#include "algorithms/dda/fabric/fabric_gpu_barrier.h"

#include "checks.h"
#include "debug.h"

#include <cuda_runtime.h>

namespace dda::common {

/* static */ __host__ std::pair<std::unique_ptr<FabricGpuBarrierResources>, FabricGpuBarrier>
FabricGpuBarrier::mallocAndInit(int nRanks, int nBlocks, int selfRank, void* bootstrap, struct ncclMemManager* manager,
                                DdaKernelParams params) {
  if (nRanks <= 0 || nRanks > kDdaMaxNranks || selfRank < 0 || selfRank >= nRanks || nBlocks <= 0) {
    WARN("FabricGpuBarrier::mallocAndInit: invalid geometry nRanks=%d, selfRank=%d, nBlocks=%d",
         nRanks, selfRank, nBlocks);
    return {nullptr, FabricGpuBarrier{}};
  }

  // Four regions (see FabricGpuBarrier): the toggle flags, the epoch flags, one epoch cell per block, and the
  // release flags.
  const size_t flagBytes =
    (3 * static_cast<size_t>(nRanks) * nBlocks + static_cast<size_t>(nBlocks)) * sizeof(FlagType);

  // This rank's flag buffer, shared with peers (VMM-backed when available).
  // Ranks agree on these local steps before the exchange, so none enters it alone.
  auto selfFlagBuf = std::make_unique<DeviceBuffer>(flagBytes, /*useVmm=*/true, manager);
  bool ok = true;
  cudaError_t err = cudaSuccess;
  if (selfFlagBuf == nullptr || selfFlagBuf->get() == nullptr) {
    ERROR("FabricGpuBarrier::mallocAndInit: flag buffer allocation failed");
    ok = false;
  } else if ((err = cudaMemset(selfFlagBuf->get(), 0, flagBytes)) != cudaSuccess) {
    WARN("FabricGpuBarrier::mallocAndInit: cudaMemset failed (%s)", cudaGetErrorString(err));
    ok = false;
  } else if (!selfFlagBuf->isVmm()) {
    // Fabric handle export requires a VMM (cuMem) allocation. If DeviceBuffer fell
    // back to a legacy allocation, the fabric path cannot proceed.
    WARN("FabricGpuBarrier::mallocAndInit: flag buffer is not VMM-backed; "
         "fabric handle exchange unavailable");
    ok = false;
  }

  bool allOk = false;
  ncclResult_t result = ncclFabricAllRanksOk(bootstrap, selfRank, nRanks, ok, &allOk);
  if (result != ncclSuccess || !allOk) {
    return {nullptr, FabricGpuBarrier{}};
  }

  auto memHandler = std::make_unique<ncclFabricMemHandler>(bootstrap, selfRank, nRanks, manager);

  result = memHandler->addSelfDeviceMem(selfFlagBuf->get(), selfFlagBuf->vmmHandle(), flagBytes);
  if (result != ncclSuccess && result != ncclInProgress) {
    if (ncclDebugNoWarn == 0) {
      INFO(NCCL_ALL, "%s:%d -> %d", __FILE__, __LINE__, result);
    }
    return {nullptr, FabricGpuBarrier{}};
  }
  result = memHandler->exchangeMemPtrs();
  if (result != ncclSuccess && result != ncclInProgress) {
    if (ncclDebugNoWarn == 0) {
      INFO(NCCL_ALL, "%s:%d -> %d", __FILE__, __LINE__, result);
    }
    return {nullptr, FabricGpuBarrier{}};
  }

  // Gather every rank's flag-buffer device pointer.
  std::vector<FlagType*> hostPeerFlags(nRanks, nullptr);
  for (int i = 0; i < nRanks; i++) {
    if (i == selfRank) {
      hostPeerFlags[i] = static_cast<FlagType*>(selfFlagBuf->get());
      continue;
    }
    void* peerPtr = nullptr;
    result = memHandler->getPeerDeviceMemPtr(i, &peerPtr);
    if (result != ncclSuccess && result != ncclInProgress) {
      if (ncclDebugNoWarn == 0) {
        INFO(NCCL_ALL, "%s:%d -> %d", __FILE__, __LINE__, result);
      }
      return {nullptr, FabricGpuBarrier{}};
    }
    hostPeerFlags[i] = static_cast<FlagType*>(peerPtr);
  }

  // Stage the pointer table into device memory so the barrier can index it.
  auto peerFlagsDev = std::make_unique<DeviceBuffer>(static_cast<size_t>(nRanks) * sizeof(FlagType*));
  if (peerFlagsDev == nullptr || peerFlagsDev->get() == nullptr) {
    ERROR("FabricGpuBarrier::mallocAndInit: peer pointer table allocation failed");
    return {nullptr, FabricGpuBarrier{}};
  }
  err = cudaMemcpy(peerFlagsDev->get(), hostPeerFlags.data(), static_cast<size_t>(nRanks) * sizeof(FlagType*),
                   cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    WARN("FabricGpuBarrier::mallocAndInit: cudaMemcpy(table) failed (%s)", cudaGetErrorString(err));
    return {nullptr, FabricGpuBarrier{}};
  }

  FabricGpuBarrier barrier(nBlocks, selfRank, nRanks, static_cast<FlagType**>(peerFlagsDev->get()), params);

  auto resources = std::make_unique<FabricGpuBarrierResources>();
  resources->fabricMemHandler = std::move(memHandler);
  resources->selfFlagBuf = std::move(selfFlagBuf);
  resources->peerFlagsDev = std::move(peerFlagsDev);
  return {std::move(resources), barrier};
}

} // namespace dda::common
