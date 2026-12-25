/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include "algorithms/direct_a2a/all_reduce/direct_a2a_all_reduce.h"

#include "algorithms/dda/device/CollCommon.h"
#include "alloc.h"
#include "archinfo.h"
#include "bootstrap.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "param.h"

#include <cuda_runtime.h>
#include <hip/hip_ext.h>

#include <algorithm>
#include <cstddef>
#include <vector>

RCCL_PARAM(DirectA2aEnable, "DIRECT_A2A_ENABLE", 0);
RCCL_PARAM(DirectA2aOneShotThreshold, "DIRECT_A2A_ONESHOT_THRESHOLD",
           RCCL_DIRECT_A2A_DEFAULT_ONESHOT_THRESHOLD_BYTES);
// -1 (unset) selects the per-rank-count default.
RCCL_PARAM(DirectA2aMaxBytes, "DIRECT_A2A_MAX_BYTES", -1);
// RCCL_DIRECT_A2A_GRAPH=1 also takes DIRECT_A2A while a graph is being captured: its copy, grouped P2P and
// reduction are all stream-ordered on the captured stream, so they replay as captured.
RCCL_PARAM(DirectA2aGraph, "DIRECT_A2A_GRAPH", 0);

namespace {

constexpr int kDirectA2aThreads = 256;
constexpr int kDirectA2aMaxBlocks = 256;
constexpr size_t kDirectA2aMaxBytesCeiling = 1ULL << 25; // env cap 32 MiB
static_assert(RCCL_DIRECT_A2A_DEFAULT_ONESHOT_THRESHOLD_BYTES <= RCCL_DIRECT_A2A_MAX_BYTES,
              "DIRECT_A2A one-shot threshold must not exceed its maximum message size");
static_assert(RCCL_DIRECT_A2A_TWO_RANK_MAX_BYTES <= RCCL_DIRECT_A2A_MAX_BYTES,
              "DIRECT_A2A two-rank maximum must not exceed its global maximum message size");
static_assert(RCCL_DIRECT_A2A_THREE_RANK_MAX_BYTES <= RCCL_DIRECT_A2A_MAX_BYTES,
              "DIRECT_A2A three-rank maximum must not exceed its global maximum message size");
static_assert(RCCL_DIRECT_A2A_MAX_BYTES <= kDirectA2aMaxBytesCeiling,
              "DIRECT_A2A default maximum must not exceed the env ceiling");

size_t directA2aMaxBytes(int nRanks) {
  const int64_t configured = rcclParamDirectA2aMaxBytes();
  if (configured >= 0) return std::min<size_t>((size_t)configured, kDirectA2aMaxBytesCeiling);
  if (nRanks == 2) return RCCL_DIRECT_A2A_TWO_RANK_MAX_BYTES;
  if (nRanks == 3) return RCCL_DIRECT_A2A_THREE_RANK_MAX_BYTES;
  return RCCL_DIRECT_A2A_MAX_BYTES;
}

size_t directA2aOneShotThreshold(int nRanks) {
  // With two ranks, ReduceScatter + AllGather moves the same total bytes as
  // one-shot but adds a second P2P phase, so two-shot is never selected.
  if (nRanks == 2) return directA2aMaxBytes(nRanks);

  const int64_t configured = rcclParamDirectA2aOneShotThreshold();
  if (configured <= 0) return 0;
  return std::min<size_t>((size_t)configured, directA2aMaxBytes(nRanks));
}

// Sums the nRanks slots of scratch in rank order. With self != nullptr, rank selfRank's contribution is read from
// self (the caller's send buffer, which may alias recvbuff) instead of its scratch slot, so no copy into the slot
// is needed; each element is read before it is written by the same thread.
template <typename T>
__global__ void directA2aSumKernel(const T* __restrict__ scratch, const T* self, int selfRank, T* recvbuff,
                                   size_t count, int nRanks) {
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < count;
       idx += (size_t)gridDim.x * blockDim.x) {
    T sum = (self != nullptr && selfRank == 0) ? self[idx] : scratch[idx];
    for (int rank = 1; rank < nRanks; ++rank) {
      sum = sum + ((self != nullptr && rank == selfRank) ? self[idx] : scratch[(size_t)rank * count + idx]);
    }
    recvbuff[idx] = sum;
  }
}

// stopEvent, when not null, is recorded by the launch itself when the kernel completes.
template <typename T>
ncclResult_t launchDirectA2aSum(void* scratch, const void* self, int selfRank, void* recvbuff, size_t count,
                                int nRanks, cudaStream_t stream, hipEvent_t stopEvent) {
  int blocks = (int)dda::common::calcBlockCount(count, kDirectA2aThreads, kDirectA2aMaxBlocks);
  hipExtLaunchKernelGGL((directA2aSumKernel<T>), blocks, kDirectA2aThreads, 0, stream, nullptr, stopEvent, 0,
                        static_cast<const T*>(scratch), static_cast<const T*>(self), selfRank,
                        static_cast<T*>(recvbuff), count, nRanks);
  CUDACHECK(cudaGetLastError());
  return ncclSuccess;
}

ncclResult_t launchDirectA2aSumByType(void* scratch, const void* self, int selfRank, void* recvbuff, size_t count,
                                      int nRanks, ncclDataType_t datatype, cudaStream_t stream,
                                      hipEvent_t stopEvent) {
  switch (datatype) {
  case ncclFloat16:
    return launchDirectA2aSum<half>(scratch, self, selfRank, recvbuff, count, nRanks, stream, stopEvent);
  case ncclBfloat16:
    return launchDirectA2aSum<bf16>(scratch, self, selfRank, recvbuff, count, nRanks, stream, stopEvent);
  case ncclFloat32:
    return launchDirectA2aSum<float>(scratch, self, selfRank, recvbuff, count, nRanks, stream, stopEvent);
  default:
    return ncclInvalidArgument;
  }
}

ncclResult_t directA2aOneShot(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                              ncclComm* comm, cudaStream_t stream) {
  const size_t bytes = count * ncclTypeSize(datatype);
  ncclResult_t ret = ncclSuccess;

  rccl::Recorder::instance().skip(true);
  ret = ncclGroupStart();
  if (ret == ncclSuccess) {
    for (int peer = 0; peer < comm->nRanks && ret == ncclSuccess; ++peer) {
      if (peer == comm->rank) continue;
      ret = ncclSend(sendbuff, count, datatype, peer, comm, stream);
      if (ret == ncclSuccess) {
        void* peerSlot = static_cast<char*>(comm->directA2aScratch) + (size_t)peer * bytes;
        ret = ncclRecv(peerSlot, count, datatype, peer, comm, stream);
      }
    }
    ncclResult_t groupEndResult = ncclGroupEnd();
    if (ret == ncclSuccess) ret = groupEndResult;
  }
  rccl::Recorder::instance().skip(false);
  NCCLCHECK(ret);

  // The local contribution is read straight from sendbuff, so the one-shot path needs no copy into its slot. The
  // sum kernel is the last stream operation, so it carries the addon stop event instead of a separate record.
  return launchDirectA2aSumByType(comm->directA2aScratch, sendbuff, comm->rank, recvbuff, count, comm->nRanks,
                                  datatype, stream, rcclTakeAddonStopEvent(comm));
}

ncclResult_t directA2aTwoShot(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                              ncclComm* comm, cudaStream_t stream) {
  const size_t typeSize = ncclTypeSize(datatype);
  const size_t ownedCount = rcclDirectA2aChunkCount(count, comm->nRanks, comm->rank);
  const size_t ownedOffset = rcclDirectA2aChunkOffset(count, comm->nRanks, comm->rank);
  const size_t ownedBytes = ownedCount * typeSize;
  char* scratch = static_cast<char*>(comm->directA2aScratch);
  void* reducedShard = scratch + (size_t)comm->nRanks * ownedBytes;
  ncclResult_t ret = ncclSuccess;

  // ReduceScatter: every rank sends each peer the shard owned by that peer,
  // while receiving all contributions for its own shard into rank-indexed slots.
  void* selfSlot = scratch + (size_t)comm->rank * ownedBytes;
  const char* sendBytes = static_cast<const char*>(sendbuff);
  CUDACHECK(cudaMemcpyAsync(selfSlot, sendBytes + ownedOffset * typeSize, ownedBytes,
                            cudaMemcpyDeviceToDevice, stream));

  rccl::Recorder::instance().skip(true);
  ret = ncclGroupStart();
  if (ret == ncclSuccess) {
    for (int peer = 0; peer < comm->nRanks && ret == ncclSuccess; ++peer) {
      if (peer == comm->rank) continue;
      const size_t peerCount = rcclDirectA2aChunkCount(count, comm->nRanks, peer);
      const size_t peerOffset = rcclDirectA2aChunkOffset(count, comm->nRanks, peer);
      ret = ncclSend(sendBytes + peerOffset * typeSize, peerCount, datatype, peer, comm, stream);
      if (ret == ncclSuccess) {
        ret = ncclRecv(scratch + (size_t)peer * ownedBytes, ownedCount, datatype, peer, comm, stream);
      }
    }
    ncclResult_t groupEndResult = ncclGroupEnd();
    if (ret == ncclSuccess) ret = groupEndResult;
  }

  if (ret == ncclSuccess) {
    ret = launchDirectA2aSumByType(scratch, nullptr, 0, reducedShard, ownedCount, comm->nRanks, datatype, stream,
                                   /*stopEvent=*/nullptr);
  }

  // AllGather: publish the reduced local shard and place each peer's shard
  // directly into its final offset. Self is copied locally to avoid self P2P.
  if (ret == ncclSuccess) ret = ncclGroupStart();
  if (ret == ncclSuccess) {
    for (int peer = 0; peer < comm->nRanks && ret == ncclSuccess; ++peer) {
      if (peer == comm->rank) continue;
      const size_t peerCount = rcclDirectA2aChunkCount(count, comm->nRanks, peer);
      const size_t peerOffset = rcclDirectA2aChunkOffset(count, comm->nRanks, peer);
      ret = ncclSend(reducedShard, ownedCount, datatype, peer, comm, stream);
      if (ret == ncclSuccess) {
        ret = ncclRecv(static_cast<char*>(recvbuff) + peerOffset * typeSize, peerCount, datatype, peer, comm, stream);
      }
    }
    ncclResult_t groupEndResult = ncclGroupEnd();
    if (ret == ncclSuccess) ret = groupEndResult;
  }
  rccl::Recorder::instance().skip(false);
  NCCLCHECK(ret);

  CUDACHECK(cudaMemcpyAsync(static_cast<char*>(recvbuff) + ownedOffset * typeSize, reducedShard, ownedBytes,
                            cudaMemcpyDeviceToDevice, stream));
  return ncclSuccess;
}

} // namespace

size_t rcclDirectA2aChunkCount(size_t count, int nRanks, int chunk) {
  return count / (size_t)nRanks + ((size_t)chunk < count % (size_t)nRanks ? 1 : 0);
}

size_t rcclDirectA2aChunkOffset(size_t count, int nRanks, int chunk) {
  const size_t base = count / (size_t)nRanks;
  return (size_t)chunk * base + std::min<size_t>((size_t)chunk, count % (size_t)nRanks);
}

size_t rcclDirectA2aAllReduceScratchBytes(int nRanks) {
  if (nRanks <= 0) return 0;
  const size_t oneShotScratchBytes = (size_t)nRanks * directA2aOneShotThreshold(nRanks);
  // Byte-then-divide sizing can undershoot the eligibility gate's count-then-multiply
  // when nRanks does not divide the maximum; sizeof(double) covers that mismatch.
  const size_t maxTwoShotChunkBytes =
    (directA2aMaxBytes(nRanks) + (size_t)nRanks - 1) / (size_t)nRanks + sizeof(double);
  const size_t twoShotScratchBytes = ((size_t)nRanks + 1) * maxTwoShotChunkBytes;
  return std::max(oneShotScratchBytes, twoShotScratchBytes);
}

rcclDirectA2aLimits rcclDirectA2aLocalLimits(int nRanks) {
  rcclDirectA2aLimits limits{};
  limits.maxBytes = directA2aMaxBytes(nRanks);
  limits.oneShotBytes = directA2aOneShotThreshold(nRanks);
  limits.graph = rcclParamDirectA2aGraph() ? 1 : 0;
  return limits;
}

bool rcclDirectA2aAgree(const rcclDirectA2aLimits* proposals, int nRanks, rcclDirectA2aLimits* agreed) {
  bool same = true;
  *agreed = proposals[0];
  for (int r = 1; r < nRanks; ++r) {
    const rcclDirectA2aLimits& p = proposals[r];
    same &= p.maxBytes == proposals[0].maxBytes && p.oneShotBytes == proposals[0].oneShotBytes &&
            p.graph == proposals[0].graph;
    agreed->maxBytes = std::min(agreed->maxBytes, p.maxBytes);
    // Each rank's threshold is at most its own maximum, so the smallest threshold is at most the smallest maximum,
    // and with two ranks, where every threshold equals its maximum, the two stay equal.
    agreed->oneShotBytes = std::min(agreed->oneShotBytes, p.oneShotBytes);
    agreed->graph = agreed->graph && p.graph;
    agreed->ready = agreed->ready && p.ready;
  }
  return same;
}

ncclResult_t rcclDirectA2aAllReduceCommInit(ncclComm* comm) {
  // Only comm-wide fields may return before the gather below; a rank-local return would leave the peers blocked in it.
  if (comm == nullptr || comm->nRanks < RCCL_DIRECT_A2A_MIN_RANKS || comm->nRanks > RCCL_DIRECT_A2A_MAX_RANKS ||
      comm->nNodes != comm->nRanks || comm->minLocalRanks != 1 || comm->maxLocalRanks != 1) {
    return ncclSuccess;
  }

  const size_t scratchBytes = rcclDirectA2aAllReduceScratchBytes(comm->nRanks);
  // A rank without scratch takes the standard AllReduce and never matches the send/recv its peers post for
  // DIRECT_A2A, and ranks with different limits pick different paths or splits for the same call, so every rank
  // has to agree before any of them enables it. The env, arch and implicit launch order are rank-local, so they
  // only set what this rank proposes; the implicit order is final here (ncclParseCommConfig runs before this job)
  // and this path cannot take it, so a rank under it proposes not ready instead of leaving its peers mismatched.
  // The agreed limits are at most this rank's, so the scratch sized from its own still fits them.
  void* scratch = nullptr;
  std::vector<rcclDirectA2aLimits> proposals(comm->nRanks);
  rcclDirectA2aLimits& mine = proposals[comm->rank];
  mine = rcclDirectA2aLocalLimits(comm->nRanks);
  if (rcclParamDirectA2aEnable() && IsArchMatch(comm->archName, "gfx1151") &&
      comm->config.launchOrderImplicit != 1) {
    mine.ready = ncclCudaMalloc(&scratch, scratchBytes, comm->memManager) == ncclSuccess ? 1 : 0;
  }
  const bool localReady = mine.ready != 0;
  ncclResult_t res = bootstrapAllGather(comm->bootstrap, proposals.data(), sizeof(rcclDirectA2aLimits));
  rcclDirectA2aLimits agreed{};
  const bool same = res == ncclSuccess && rcclDirectA2aAgree(proposals.data(), comm->nRanks, &agreed);
  if (res != ncclSuccess || !agreed.ready) {
    if (scratch != nullptr) (void)ncclCudaFree(scratch, comm->memManager);
    NCCLCHECK(res);
    if (localReady) {
      INFO(NCCL_INIT, "DIRECT_A2A not enabled or scratch allocation failed on a peer rank; using standard AllReduce");
    }
    return ncclSuccess;
  }
  if (!same && comm->rank == 0) {
    WARN("RCCL_DIRECT_A2A_MAX_BYTES / RCCL_DIRECT_A2A_ONESHOT_THRESHOLD / RCCL_DIRECT_A2A_GRAPH differ between ranks; "
         "every rank uses maximum %zu, one-shot threshold %zu and graph %d. Set them the same on every rank.",
         (size_t)agreed.maxBytes, (size_t)agreed.oneShotBytes, (int)agreed.graph);
  }
  comm->directA2aScratch = scratch;
  comm->directA2aScratchBytes = scratchBytes;
  comm->directA2aMaxBytes = agreed.maxBytes;
  comm->directA2aOneShotBytes = agreed.oneShotBytes;
  comm->directA2aGraph = agreed.graph != 0;
  INFO(NCCL_INIT,
       "DIRECT_A2A standalone path initialized: rank=%d/%d scratchBytes=%zu maxBytes=%zu oneShotBytes=%zu graph=%d",
       comm->rank, comm->nRanks, scratchBytes, comm->directA2aMaxBytes, comm->directA2aOneShotBytes,
       (int)comm->directA2aGraph);
  return ncclSuccess;
}

ncclResult_t rcclDirectA2aAllReduceCommFini(ncclComm* comm) {
  if (comm != nullptr && comm->directA2aScratch != nullptr) {
    NCCLCHECK(ncclCudaFree(comm->directA2aScratch, comm->memManager));
    comm->directA2aScratch = nullptr;
    comm->directA2aScratchBytes = 0;
  }
  return ncclSuccess;
}

bool rcclDirectA2aAllReduceEligible(ncclComm* comm, size_t count, ncclDataType_t datatype, ncclRedOp_t op) {
  if (comm == nullptr || comm->bootstrap == nullptr || comm->directA2aScratch == nullptr) return false;
  // The standalone path launches its local reduction immediately after the
  // internal P2P group completes, which requires synchronous group completion.
  // allRanksBlocking, agreed at init, and not the rank-local config.blocking: a blocking rank taking this path
  // would post send/recv that a non-blocking peer, left on the standard AllReduce, never matches.
  if (!comm->allRanksBlocking) return false;
  if (!IsArchMatch(comm->archName, "gfx1151")) return false;
  if (comm->nRanks < RCCL_DIRECT_A2A_MIN_RANKS || comm->nRanks > RCCL_DIRECT_A2A_MAX_RANKS ||
      comm->nNodes != comm->nRanks || comm->minLocalRanks != 1 || comm->maxLocalRanks != 1) {
    return false;
  }
  if (count == 0 || op != ncclSum) return false;
  if (datatype != ncclFloat16 && datatype != ncclBfloat16 && datatype != ncclFloat32) return false;

  const size_t typeSize = ncclTypeSize(datatype);
  if (count > comm->directA2aMaxBytes / typeSize) return false;
  const size_t bytes = count * typeSize;
  if (bytes <= comm->directA2aOneShotBytes) {
    return (size_t)comm->nRanks * bytes <= comm->directA2aScratchBytes;
  }

  const size_t maxChunkCount = divUp(count, (size_t)comm->nRanks);
  const size_t maxChunkBytes = maxChunkCount * typeSize;
  return ((size_t)comm->nRanks + 1) * maxChunkBytes <= comm->directA2aScratchBytes;
}

ncclResult_t rcclDirectA2aAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                    ncclRedOp_t op, ncclComm* comm, cudaStream_t stream) {
  if (!rcclDirectA2aAllReduceEligible(comm, count, datatype, op)) return ncclInvalidUsage;

  const size_t bytes = count * ncclTypeSize(datatype);
  const bool oneShot = bytes <= comm->directA2aOneShotBytes;
  INFO(NCCL_COLL, "AllReduce: taking standalone DIRECT_A2A %s path: rank=%d/%d count=%zu datatype=%d bytes=%zu",
       oneShot ? "one-shot" : "two-shot", comm->rank, comm->nRanks, count, (int)datatype, bytes);
  if (oneShot) {
    return directA2aOneShot(sendbuff, recvbuff, count, datatype, comm, stream);
  }
  return directA2aTwoShot(sendbuff, recvbuff, count, datatype, comm, stream);
}
