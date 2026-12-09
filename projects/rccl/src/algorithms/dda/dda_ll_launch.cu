/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * The DDA LL kernel launches the fabric (gfx1250) and the single-node IPC (gfx942, gfx950) launchers share, and the
 * Broadcast LL geometry, the same on both transports. See dda_ll_launch.h.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/dda/dda_ll_launch.h"

#include "algorithms/dda/all_gather/all_gather_dda_ll.h"
#include "algorithms/dda/all_reduce/all_reduce_dda_ll.h"
#include "algorithms/dda/alltoall/alltoall_dda_ll.h"
#include "algorithms/dda/broadcast/broadcast_dda_ll.h"
#include "algorithms/dda/broadcast/dda_broadcast.h"
#include "algorithms/dda/reduce_scatter/reduce_scatter_dda_ll.h"
#include "checks.h"
#include "comm.h"
#include "rccl_common.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <cstddef>
#include <cstdint>

// Lowers the per-rank block budget (CU-derived); 0 keeps it.
RCCL_PARAM(DdaBcMaxBlocks, "DDA_BC_MAX_BLOCKS", 0);

// Tuned block size, and the fallback when the env override is out of range.
constexpr unsigned kDdaLLBcDefaultThreads = 256;

RCCL_PARAM(DdaLLBcThreads, "DDA_LL_BC_THREADS", kDdaLLBcDefaultThreads);

namespace {

constexpr size_t kDdaLLBcMaxChunks = 8;

// One packet per thread per chunk, at most kDdaLLBcMaxChunks chunks; above that each thread loops.
size_t ddaLLBcChunks(const ncclComm* comm, size_t bytes) {
  const size_t pkts = nccl_dda_detail::ddaLLBcThreads(comm);
  const size_t c = ((bytes >> 3) + pkts - 1) / pkts;
  return c < 1 ? 1 : (c > kDdaLLBcMaxChunks ? kDdaLLBcMaxChunks : c);
}

} // namespace

size_t ncclBroadcastDdaBlockBudget(const ncclComm* comm) {
  int64_t cap = comm->ddaFabricMaxBlocks > 0 ? comm->ddaFabricMaxBlocks : comm->cuCount;
  const int64_t env = rcclParamDdaBcMaxBlocks();
  if (env > 0 && env < cap) {
    cap = env;
  }
  return cap < 1 ? 1 : (size_t)cap;
}

namespace nccl_dda_detail {

ncclResult_t ddaAllGatherLLLaunch(const void* sendbuff, void* recvbuff, size_t perRankBytes, ncclComm* comm,
                                  const DdaLLLaunch& launch, cudaStream_t stream) {
  // AllGather is a pure copy, so the payload moves as raw bytes on one int8_t instance per rank count and kInPlace.
  using T = int8_t;
  const int nRanks = comm->nRanks;
  T** peers = reinterpret_cast<T**>(launch.region.peers);
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;
  const size_t bankSize = launch.region.bank;

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  // Every instance takes the same arguments; only NRANKS_CT and kInPlace differ.
  auto launchKernel = [&](auto kernel) {
    hipExtLaunchKernelGGL(kernel, launch.grid, launch.block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0,
                          peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff), perRankBytes, comm->rank,
                          nRanks, epochDev, epochLen, bankSize, params);
  };
  // In place (sendbuff is recvbuff's self slot), the kInPlace instance reads it through recvbuff (all_gather_dda_ll.h).
  const bool inPlace = static_cast<const char*>(recvbuff) + (size_t)comm->rank * perRankBytes == sendbuff;
  ddaLLPickInstance(nRanks, inPlace, [&](auto ranks, auto inPlaceCt) {
    launchKernel(dda::common::ddaAllGatherFabricLL<T, decltype(ranks)::value, decltype(inPlaceCt)::value>);
  });

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

ncclResult_t ddaAllToAllLLLaunch(const void* sendbuff, void* recvbuff, size_t perChunkBytes, ncclComm* comm,
                                 const DdaLLLaunch& launch, cudaStream_t stream) {
  // All-to-all moves raw bytes, so one int8_t instance per rank count and kInPlace serves every datatype.
  using T = int8_t;
  const int nRanks = comm->nRanks;
  T** peers = reinterpret_cast<T**>(launch.region.peers);
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;
  const size_t bankSize = launch.region.bank;

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  // Every instance takes the same arguments; only NRANKS_CT and kInPlace differ.
  auto launchKernel = [&](auto kernel) {
    hipExtLaunchKernelGGL(kernel, launch.grid, launch.block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0,
                          peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff), perChunkBytes, comm->rank,
                          nRanks, epochDev, epochLen, bankSize, params);
  };
  // In place, the kInPlace instance reads every chunk through recvbuff (alltoall_dda_ll.h).
  const bool inPlace = sendbuff == recvbuff;
  ddaLLPickInstance(nRanks, inPlace, [&](auto ranks, auto inPlaceCt) {
    launchKernel(dda::common::ddaAllToAllFabricLL<T, decltype(ranks)::value, decltype(inPlaceCt)::value>);
  });

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

template <typename T>
ncclResult_t ddaAllReduceLLLaunch(const void* sendbuff, void* recvbuff, size_t count, ncclComm* comm,
                                  const DdaLLLaunch& launch, cudaStream_t stream) {
  const int nRanks = comm->nRanks;
  // The LL region under the epoch counter every LL tier shares, so bank = flag & 1 never aliases.
  T** peers = reinterpret_cast<T**>(launch.region.peers);
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;
  const size_t bankSize = launch.region.bank;

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  // Every instance takes the same arguments; only NRANKS_CT and kInPlace differ.
  auto launchKernel = [&](auto kernel) {
    hipExtLaunchKernelGGL(kernel, launch.grid, launch.block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0,
                          peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff), count, comm->rank, nRanks,
                          epochDev, epochLen, bankSize, params);
  };
  // In place, the kInPlace instance reads its input through recvbuff (all_reduce_dda_ll.h).
  const bool inPlace = sendbuff == recvbuff;
  // NRANKS_CT 4/8: unrolled reduce loop; 0: runtime fallback (up to kDdaMaxNranks).
  ddaLLPickInstance(nRanks, inPlace, [&](auto ranks, auto inPlaceCt) {
    launchKernel(dda::common::ddaAllReduceFlatLL<T, decltype(ranks)::value, decltype(inPlaceCt)::value>);
  });

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

template <typename T>
ncclResult_t ddaReduceScatterLLLaunch(const void* sendbuff, void* recvbuff, size_t recvcount, ncclComm* comm,
                                      const DdaLLLaunch& launch, cudaStream_t stream) {
  const int nRanks = comm->nRanks;
  const size_t bytes = recvcount * sizeof(T); // per-rank shard bytes
  // The LL region; bank 1 starts at its bank size, matching the other LL tiers there.
  T** peers = reinterpret_cast<T**>(launch.region.peers);
  uint32_t* epochDev = comm->ddaLLEpochDev;
  const int epochLen = comm->ddaLLEpochLen;
  const size_t bankSize = launch.region.bank;

  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  // Every instance takes the same arguments; only NRANKS_CT and kInPlace differ.
  auto launchKernel = [&](auto kernel) {
    hipExtLaunchKernelGGL(kernel, launch.grid, launch.block, 0, stream, /*startEvent=*/nullptr, stopEvent, /*flags=*/0,
                          peers, static_cast<T*>(recvbuff), static_cast<const T*>(sendbuff), recvcount, comm->rank,
                          nRanks, epochDev, epochLen, bankSize, params);
  };
  // In place (recvbuff is sendbuff's self chunk), the kInPlace instance reads that chunk through recvbuff
  // (reduce_scatter_dda_ll.h).
  const bool inPlace = static_cast<const char*>(sendbuff) + (size_t)comm->rank * bytes == recvbuff;
  // NRANKS_CT 4/8: unrolled reduce loop; 0: runtime fallback.
  ddaLLPickInstance(nRanks, inPlace, [&](auto ranks, auto inPlaceCt) {
    launchKernel(dda::common::ddaReduceScatterFabricLL<T, decltype(ranks)::value, decltype(inPlaceCt)::value>);
  });

  CUDACHECK(cudaGetLastError());

  return ncclSuccess;
}

template ncclResult_t ddaAllReduceLLLaunch<float>(const void*, void*, size_t, ncclComm*, const DdaLLLaunch&,
                                                  cudaStream_t);
template ncclResult_t ddaAllReduceLLLaunch<half>(const void*, void*, size_t, ncclComm*, const DdaLLLaunch&,
                                                 cudaStream_t);
template ncclResult_t ddaAllReduceLLLaunch<bf16>(const void*, void*, size_t, ncclComm*, const DdaLLLaunch&,
                                                 cudaStream_t);
template ncclResult_t ddaAllReduceLLLaunch<dda::common::fp8e4m3>(const void*, void*, size_t, ncclComm*,
                                                                 const DdaLLLaunch&, cudaStream_t);
template ncclResult_t ddaAllReduceLLLaunch<dda::common::fp8e5m2>(const void*, void*, size_t, ncclComm*,
                                                                 const DdaLLLaunch&, cudaStream_t);

template ncclResult_t ddaReduceScatterLLLaunch<float>(const void*, void*, size_t, ncclComm*, const DdaLLLaunch&,
                                                      cudaStream_t);
template ncclResult_t ddaReduceScatterLLLaunch<half>(const void*, void*, size_t, ncclComm*, const DdaLLLaunch&,
                                                     cudaStream_t);
template ncclResult_t ddaReduceScatterLLLaunch<bf16>(const void*, void*, size_t, ncclComm*, const DdaLLLaunch&,
                                                     cudaStream_t);
template ncclResult_t ddaReduceScatterLLLaunch<dda::common::fp8e4m3>(const void*, void*, size_t, ncclComm*,
                                                                     const DdaLLLaunch&, cudaStream_t);
template ncclResult_t ddaReduceScatterLLLaunch<dda::common::fp8e5m2>(const void*, void*, size_t, ncclComm*,
                                                                     const DdaLLLaunch&, cudaStream_t);

ncclResult_t ddaBroadcastLLLaunch(const void* sendbuff, void* recvbuff, size_t bytes, int root, bool aligned,
                                  ncclComm* comm, const DdaLLLaunch& launch, cudaStream_t stream) {
  char* const* peers = reinterpret_cast<char* const*>(launch.region.peers);
  const dda::common::DdaKernelParams params{comm->abortFlagDev};
  const hipEvent_t stopEvent = rcclTakeAddonStopEvent(comm);
  if (aligned) {
    hipExtLaunchKernelGGL((dda::common::ddaBroadcastFabricLL<true>), launch.grid, launch.block, 0, stream,
                          /*startEvent=*/nullptr, stopEvent, /*flags=*/0, peers, static_cast<char*>(recvbuff),
                          static_cast<const char*>(sendbuff), bytes, comm->rank, comm->nRanks, root,
                          comm->ddaLLEpochDev, comm->ddaLLEpochLen, launch.region.bank, params);
  } else {
    hipExtLaunchKernelGGL((dda::common::ddaBroadcastFabricLL<false>), launch.grid, launch.block, 0, stream,
                          /*startEvent=*/nullptr, stopEvent, /*flags=*/0, peers, static_cast<char*>(recvbuff),
                          static_cast<const char*>(sendbuff), bytes, comm->rank, comm->nRanks, root,
                          comm->ddaLLEpochDev, comm->ddaLLEpochLen, launch.region.bank, params);
  }
  CUDACHECK(cudaGetLastError());
  return ncclSuccess;
}

unsigned ddaLLBcThreads(const ncclComm* comm) {
  const int64_t userInput = rcclParamDdaLLBcThreads();
  const int64_t warp = comm->WarpSize > 0 ? comm->WarpSize : 64;
  if (userInput >= warp && userInput <= kDdaBcMaxThreads && userInput % warp == 0) {
    return (unsigned)userInput;
  }
  return kDdaLLBcDefaultThreads;
}

dim3 ddaLLBcGrid(const ncclComm* comm, bool isRoot, size_t bytes) {
  const size_t budget = ncclBroadcastDdaBlockBudget(comm);
  const size_t chunks = ddaLLBcChunks(comm, bytes);
  if (isRoot) {
    const size_t peers = (size_t)(comm->nRanks - 1);
    const size_t perPeer = budget / peers < 1 ? 1 : budget / peers;
    return dim3((unsigned)peers, (unsigned)(chunks < perPeer ? chunks : perPeer));
  }
  return dim3((unsigned)(chunks < budget ? chunks : budget));
}

bool ddaLLBcAligned(const void* sendbuff, const void* recvbuff, bool isRoot) {
  // The aligned path moves user data in 4-byte words.
  const uintptr_t addrs =
    reinterpret_cast<uintptr_t>(recvbuff) | (isRoot ? reinterpret_cast<uintptr_t>(sendbuff) : 0);
  return addrs % sizeof(uint32_t) == 0;
}

} // namespace nccl_dda_detail
