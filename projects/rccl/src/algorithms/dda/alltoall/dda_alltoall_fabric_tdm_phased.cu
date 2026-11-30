/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/alltoall/alltoall_dda_fabric_tdm_phased_launch.h"

#include "algorithms/dda/alltoall/alltoall_dda_fabric_tdm_phased.h"
#include "checks.h"
#include "debug.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <atomic>
#include <cstdint>

namespace dda::common {

namespace {

// The tile shape of dda_alltoall_fabric.cu's TDM pushes: 8 KiB, two per wave window.
constexpr int kPhasedTileBytes = kDdaA2ATdmTileBytes;
constexpr int kPhasedUnrollPeers = kDdaA2ATdmWindowBytes / kPhasedTileBytes;

} // namespace

// Same once-per-device opt-in as ddaAllToAllFabricTdmPrepare in dda_alltoall_fabric.cu, for this kernel.
// TODO: move this to ncclDdaFabricCommInit with that one, so it fails at init, not at launch.
ncclResult_t ddaAllToAllFabricTdmPhasedPrepare() {
  static std::atomic<uint64_t> doneDevs{0};
  int dev = 0;
  CUDACHECK(cudaGetDevice(&dev));
  // Devices past 64 are not cached and set the attribute on every call.
  const uint64_t devBit = dev < 64 ? uint64_t{1} << dev : 0;
  if (doneDevs.load(std::memory_order_acquire) & devBit) {
    return ncclSuccess;
  }
  int maxSmem = 0;
  CUDACHECK(cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  if (kDdaA2ATdmMaxSmemBytes > maxSmem) {
    return ncclInvalidUsage;
  }
  CUDACHECK(cudaFuncSetAttribute(&ddaAllToAllFabricTdmPushPeerPhased<kPhasedTileBytes, kPhasedUnrollPeers>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, kDdaA2ATdmMaxSmemBytes));
  doneDevs.fetch_or(devBit, std::memory_order_release);
  return ncclSuccess;
}

void ddaAllToAllFabricTdmPhasedLaunch(dim3 grid, dim3 block, int smemBytes, cudaStream_t stream, hipEvent_t stopEvent,
                                      uint8_t* const* scratch, uint8_t* recvbuff, const uint8_t* sendbuff,
                                      size_t bytesPerRank, int selfRank, int nRanks, int blocksPerPeer,
                                      unsigned pieces, unsigned drain, FabricGpuBarrier barrier, int groups) {
  hipExtLaunchKernelGGL((ddaAllToAllFabricTdmPushPeerPhased<kPhasedTileBytes, kPhasedUnrollPeers>), grid, block,
                        smemBytes, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0, scratch, recvbuff, sendbuff,
                        bytesPerRank, selfRank, nRanks, blocksPerPeer, pieces, drain, barrier, groups);
}

} // namespace dda::common
