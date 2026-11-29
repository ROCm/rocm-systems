/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * DenseLL AllReduce two-shot of the single-node IPC DDA path (CollCommon_densell.h), in one kernel: every rank pushes
 * shard p of its input to rank p's copies slots, folds its own shard with the peers' copies, pushes the reduced shard to
 * every peer's reduced slots and writes it out, then takes the peers' reduced shards. No barrier, no staging copy.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include <cstddef>
#include <cstdint>

#include "algorithms/dda/device/CollCommon_densell.h"

namespace dda::common {

// Bytes of shard `rank` of a `bytes` message cut into shards of shardBytes: the last shards are shorter, or empty.
__host__ __device__ constexpr size_t ddaDenseLLShardLen(size_t bytes, size_t shardBytes, int rank) {
  const size_t first = (size_t)rank * shardBytes;
  return first < bytes ? (bytes - first < shardBytes ? bytes - first : shardBytes) : (size_t)0;
}

// 1D grid over a shard's lines; a bank holds 2 * NRANKS slots: copies [0, NRANKS), reduced [NRANKS, 2 * NRANKS).
// Thread u handles line u of every shard in every phase, so in place no other thread touches the bytes it reads.
template <typename T, int NRANKS>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllReduceIpcDenseLL(void* const* __restrict__ llPeers, // ddaLLRegion bases, one a rank
                                         char* recvbuff, const char* sendbuff, size_t bytes, size_t shardBytes,
                                         int selfRank, uint32_t* __restrict__ epochDev, int epochLen, int clear,
                                         DdaKernelParams params) {
  const size_t nU = ddaDenseLLUnits(shardBytes);
  const size_t slotBytes = ddaDenseLLSlotUnits(2 * NRANKS) * kDdaDenseLLLineBytes;
  const uint32_t epoch = ddaGetLLEpochInc(epochDev, blockIdx.x, 1);
  const uint32_t flag = ddaDenseLLFlag(epoch);
  const size_t bankOff = (size_t)(epoch & 1u) * kDdaIpcDenseLLBankBytes;
  const size_t gtid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;

  char* peerBank[NRANKS - 1];
  size_t peerLen[NRANKS - 1];
#pragma unroll
  for (int r = 1; r < NRANKS; ++r) {
    const int peer = (selfRank + r) % NRANKS;
    peerBank[r - 1] = ddaDenseLLRegion(llPeers[peer]) + bankOff;
    peerLen[r - 1] = ddaDenseLLShardLen(bytes, shardBytes, peer);
  }
  // Phase 1: shard `peer` of the input into peer's copies slot selfRank.
  for (size_t u = gtid; u < nU; u += stride) {
    uint32_t p[NRANKS - 1][3];
#pragma unroll
    for (int r = 1; r < NRANKS; ++r) {
      const int peer = (selfRank + r) % NRANKS;
      ddaDenseLLLoadUser(sendbuff + (size_t)peer * shardBytes, u, peerLen[r - 1], p[r - 1]);
    }
#pragma unroll
    for (int r = 0; r < NRANKS - 1; ++r) {
      ddaDenseLLStoreLine(peerBank[r] + (size_t)selfRank * slotBytes + u * kDdaDenseLLLineBytes, p[r], flag);
    }
  }

  // Phase 2: fold the own shard with the copies, push it to every peer's reduced slot selfRank and write it out.
  char* mine = ddaDenseLLRegion(llPeers[selfRank]) + bankOff;
  const size_t selfLen = ddaDenseLLShardLen(bytes, shardBytes, selfRank);
  const char* selfIn = sendbuff + (size_t)selfRank * shardBytes;
  char* selfOut = recvbuff + (size_t)selfRank * shardBytes;
  bool ok = true;
  for (size_t u = gtid; u < nU; u += stride) {
    uint32_t acc[3];
    ddaDenseLLLoadUser(selfIn, u, selfLen, acc);
    char* line[NRANKS - 1];
#pragma unroll
    for (int r = 1; r < NRANKS; ++r) {
      const int peer = (selfRank + r) % NRANKS;
      line[r - 1] = mine + (size_t)peer * slotBytes + u * kDdaDenseLLLineBytes;
    }
    uint32_t p[NRANKS - 1][3];
    if (!ddaDenseLLPoll<NRANKS - 1>(line, flag, clear, params, p)) {
      ok = false;
      break;
    }
#pragma unroll
    for (int r = 0; r < NRANKS - 1; ++r) {
      ddaDenseLLAdd<T>(acc, p[r]);
    }
#pragma unroll
    for (int r = 0; r < NRANKS - 1; ++r) {
      ddaDenseLLStoreLine(peerBank[r] + (size_t)(NRANKS + selfRank) * slotBytes + u * kDdaDenseLLLineBytes, acc, flag);
    }
    if (selfLen > 0) {
      ddaDenseLLStoreUser(selfOut, u, selfLen, acc);
    }
  }

  // Phase 3: the peers' reduced shards into recvbuff.
  for (size_t u = gtid; ok && u < nU; u += stride) {
    char* line[NRANKS - 1];
#pragma unroll
    for (int r = 1; r < NRANKS; ++r) {
      const int peer = (selfRank + r) % NRANKS;
      line[r - 1] = mine + (size_t)(NRANKS + peer) * slotBytes + u * kDdaDenseLLLineBytes;
    }
    uint32_t p[NRANKS - 1][3];
    if (!ddaDenseLLPoll<NRANKS - 1>(line, flag, clear, params, p)) {
      break;
    }
#pragma unroll
    for (int r = 1; r < NRANKS; ++r) {
      const int peer = (selfRank + r) % NRANKS;
      if (peerLen[r - 1] > 0) {
        ddaDenseLLStoreUser(recvbuff + (size_t)peer * shardBytes, u, peerLen[r - 1], p[r - 1]);
      }
    }
  }

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, epoch);
}

} // namespace dda::common
