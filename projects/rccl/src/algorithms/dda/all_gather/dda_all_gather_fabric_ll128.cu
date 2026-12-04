/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host launcher + eligibility for the LL128-protocol DDA fabric all-gather.
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/all_gather/dda_all_gather.h"

#include "algorithms/dda/all_gather/all_gather_dda_fabric_ll128.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h" // dda::common::kDdaMaxNranks
#include "rccl_common.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// Block size when neither a valid RCCL_DDA_LL128_AG_THREADS nor the arch table sets one.
constexpr unsigned kDdaLL128AGDefaultThreads = 512;
// Most peers per block when RCCL_DDA_LL128_AG_PEERS_PER_BLOCK sets none.
constexpr int kDdaLL128AGDefaultPeersPerBlock = 4;

RCCL_PARAM(DdaLL128AGThreads, "DDA_LL128_AG_THREADS", 0);
RCCL_PARAM(DdaLL128AGPeersPerBlock, "DDA_LL128_AG_PEERS_PER_BLOCK", 0);

namespace {

using dda::common::ddaBankSize;
using dda::common::ddaLL128AgSlotWords;
using dda::common::ddaLL128Slices;
using dda::common::kDdaLL128DataBytesPerSlice;
using dda::common::kDdaLL128Warp;
using dda::common::kDdaLL128WireWordsPerSlice;

// Slices one per-rank slot holds, derived from the scratch bank the host picked.
constexpr size_t ddaLL128AGSlotSlices(int nRanks, size_t scratchBytes) {
  return ddaLL128AgSlotWords(ddaBankSize(scratchBytes), nRanks) / (size_t)kDdaLL128WireWordsPerSlice;
}

// Payload the slot carries.
constexpr size_t ddaLL128AGMaxPerRankBytes(int nRanks, size_t scratchBytes) {
  return ddaLL128AGSlotSlices(nRanks, scratchBytes) * (size_t)kDdaLL128DataBytesPerSlice;
}

unsigned ddaLL128AGThreads(unsigned blockSize) {
  const int64_t UserInput = rcclParamDdaLL128AGThreads();
  if (UserInput >= kDdaLL128Warp && UserInput <= 1024 && (UserInput % kDdaLL128Warp) == 0) {
    return (unsigned)UserInput;
  }
  return blockSize;
}

// Most peers one block serves: a valid RCCL_DDA_LL128_AG_PEERS_PER_BLOCK, else the default.
int ddaLL128AGMaxPeersPerBlock() {
  const int64_t UserInput = rcclParamDdaLL128AGPeersPerBlock();
  if (UserInput >= 1 && UserInput <= dda::common::kDdaLL128AGFanout) {
    return (int)UserInput;
  }
  return kDdaLL128AGDefaultPeersPerBlock;
}

struct DdaAgLL128Geom {
  dim3 grid;
  dim3 block;
  int peersPerBlock;
};

// Single source of the launch geometry: grid.x splits the slices, a warp each, grid.y the peers into groups. The group
// size minimizes the slowest warp's loads, sends and polls, and a tie goes to the larger group, which loads less.
static inline DdaAgLL128Geom ddaAllGatherFabricLL128Geom(ncclComm* comm, size_t perRankBytes) {
  const size_t totalBytes = perRankBytes * (size_t)comm->nRanks;
  const int tuned = rcclDdaFabricAgLL128Threads(comm, totalBytes);
  const unsigned threads = ddaLL128AGThreads(tuned > 0 ? (unsigned)tuned : kDdaLL128AGDefaultThreads);
  const size_t warps = threads / (unsigned)kDdaLL128Warp;
  const size_t nPeers = comm->nRanks > 1 ? (size_t)(comm->nRanks - 1) : 1;
  // flatBlockId must stay within the device epoch array.
  const size_t budget =
    (size_t)std::max(1, std::min(rcclDdaFabricAgLL128Blocks(comm, totalBytes), comm->ddaLLEpochLen));
  const size_t slices = std::max<size_t>(1, ddaLL128Slices(perRankBytes));
  const size_t sliceBlocks = (slices + warps - 1) / warps;
  const size_t maxGroup = std::min(nPeers, (size_t)ddaLL128AGMaxPeersPerBlock());
  DdaAgLL128Geom geom{dim3(1), dim3(threads), 1};
  size_t bestWork = SIZE_MAX;
  for (size_t group = 1; group <= maxGroup; ++group) {
    const size_t nGroups = (nPeers + group - 1) / group;
    const size_t gridY = std::min(nGroups, budget);
    const size_t gridX = std::min(sliceBlocks, budget / gridY);
    // Groups a row takes in turn, and slices a warp takes in each.
    const size_t rounds = (nGroups + gridY - 1) / gridY;
    const size_t perWarp = (slices + gridX * warps - 1) / (gridX * warps);
    const size_t work = rounds * perWarp * (group + 1);
    if (work <= bestWork) {
      bestWork = work;
      geom = {dim3((unsigned)gridX, (unsigned)gridY), dim3(threads), (int)group};
    }
  }
  return geom;
}

template <typename T>
static ncclResult_t ncclAllGatherDdaFabricLL128Typed(
  const void* sendbuff, void* recvbuff,
  size_t sendcount, // per-rank element count of T (== bytes when T == int8_t)
  ncclComm* comm, cudaStream_t stream) {
  const int nRanks = comm->nRanks;
  const size_t perRankBytes = sendcount * sizeof(T);
  const size_t slices = ddaLL128Slices(perRankBytes);
  const size_t bankSize = ddaBankSize(comm->ddaScratchBytes);

  const DdaAgLL128Geom geom = ddaAllGatherFabricLL128Geom(comm, perRankBytes);
  const dim3 grid = geom.grid;
  const dim3 block = geom.block;
  const int peersPerBlock = geom.peersPerBlock;

  T** peers = reinterpret_cast<T**>(comm->ddaPeerPtrsDev);
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;

  INFO(NCCL_COLL,
       "DDA fabric AllGather LL128: nRanks=%d perRankBytes=%zu slices=%zu grid=%ux%u block=%u "
       "(warp-per-slice, peersPerBlock=%d, slotWords=%zu)",
       nRanks, perRankBytes, slices, grid.x, grid.y, block.x, peersPerBlock, ddaLL128AgSlotWords(bankSize, nRanks));

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  // NRANKS_CT 4/8: unrolled; 0: runtime fallback.
  switch (nRanks) {
  case 4:
    hipExtLaunchKernelGGL((dda::common::ddaAllGatherFabricLL128<T, 4>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          perRankBytes, comm->rank, nRanks, epochDev, epochLen, slices, bankSize, peersPerBlock,
                          params);
    break;
  case 8:
    hipExtLaunchKernelGGL((dda::common::ddaAllGatherFabricLL128<T, 8>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          perRankBytes, comm->rank, nRanks, epochDev, epochLen, slices, bankSize, peersPerBlock,
                          params);
    break;
  default:
    hipExtLaunchKernelGGL((dda::common::ddaAllGatherFabricLL128<T, 0>), grid, block, 0, stream, /*startEvent=*/nullptr,
                          stopEvent, /*flags=*/0, peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff),
                          perRankBytes, comm->rank, nRanks, epochDev, epochLen, slices, bankSize, peersPerBlock,
                          params);
    break;
  }

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

} // namespace

bool ncclAllGatherDdaFabricLL128Eligible(ncclComm* comm, const void* sendbuff, void* recvbuff, size_t sendcount,
                                         ncclDataType_t datatype) {
  (void)sendbuff;
  (void)recvbuff;
  if (comm == nullptr || comm->bootstrap == nullptr) {
    return false;
  }
  if (comm->ddaFabricMemHandler == nullptr || comm->ddaScratch == nullptr || comm->ddaPeerPtrsDev == nullptr) {
    return false;
  }
  if (comm->ddaLLEpochDev == nullptr || comm->ddaLLEpochLen < 1) {
    return false;
  }
  if (sendcount == 0) {
    return false;
  }
  if (comm->nRanks < 2 || comm->nRanks > dda::common::kDdaMaxNranks) {
    return false;
  }
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return false;
  }
  const size_t perRankBytes = sendcount * ncclTypeSize(datatype);
  if (perRankBytes % 16 != 0) {
    return false;
  }
  if ((reinterpret_cast<uintptr_t>(sendbuff) % 16) != 0 || (reinterpret_cast<uintptr_t>(recvbuff) % 16) != 0) {
    return false;
  }
  if (perRankBytes * (size_t)comm->nRanks > rcclDdaLL128Threshold(comm, ncclFuncAllGather)) {
    return false;
  }
  // Derived from the scratch allocation
  if (perRankBytes > ddaLL128AGMaxPerRankBytes(comm->nRanks, comm->ddaScratchBytes)) {
    return false;
  }

  return true;
}

uint32_t ncclAllGatherDdaFabricLL128Blocks(ncclComm* comm, size_t sendcount, ncclDataType_t datatype) {
  const dim3 grid = ddaAllGatherFabricLL128Geom(comm, sendcount * ncclTypeSize(datatype)).grid;
  return grid.x * grid.y;
}

ncclResult_t ncclAllGatherDdaFabricLL128(const void* sendbuff, void* recvbuff, size_t sendcount,
                                         ncclDataType_t datatype, ncclComm* comm, cudaStream_t stream) {
  if (!rcclDdaDatatypeSupported(comm, datatype)) {
    return ncclInvalidArgument;
  }
  // AllGather is a pure copy, so the payload moves as raw bytes: instantiate the
  // kernel once for int8_t and scale the count, like ncclAllGatherDdaFabricLL.
  const int typeSize = ncclTypeSize(datatype);
  return ncclAllGatherDdaFabricLL128Typed<int8_t>(sendbuff, recvbuff, sendcount * typeSize, comm, stream);
}
