/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * DenseLL AllReduce two-phase of the single-node IPC DDA path (CollCommon_densell.h), in one kernel. Reduce-scatter
 * phase: every rank pushes shard p of its input to rank p's copies slots, folds its own shard with the peers' copies,
 * then pushes the reduced shard to every peer's reduced slots and writes it out. All-gather phase: it takes the peers'
 * reduced shards. No barrier, no staging copy. The kernel works on dwords, so it takes bytes, not a typed count.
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
  if (first >= bytes) {
    return 0;
  }
  return bytes - first < shardBytes ? bytes - first : shardBytes;
}

// 1D grid over a shard's lines; a bank holds 2 * NRANKS slots: copies [0, NRANKS), reduced [NRANKS, 2 * NRANKS).
// Thread t handles line t of every shard in every step, so in place no other thread touches the bytes it reads.
template <typename T, int NRANKS>
#if defined(USE_ROCM)
__launch_bounds__(512)
#endif
  __global__ void ddaAllReduceIpcDenseLL(void* const* __restrict__ llPeers, // ddaLLRegion bases, one a rank
                                         char* recvbuff, const char* sendbuff, size_t bytes, size_t shardBytes,
                                         int selfRank, uint32_t* __restrict__ epochDev, int epochLen,
                                         DdaKernelParams params) {
  const size_t nLines = ddaDenseLLLines(shardBytes);
  const size_t slotBytes = ddaDenseLLSlotLines(2 * NRANKS) * kDdaDenseLLLineBytes;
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
  // Reduce-scatter phase, push: shard `peer` of the input into peer's copies slot selfRank.
  for (size_t line = gtid; line < nLines; line += stride) {
    uint32_t payload[NRANKS - 1][3];
#pragma unroll
    for (int r = 1; r < NRANKS; ++r) {
      const int peer = (selfRank + r) % NRANKS;
      ddaDenseLLLoadUser(sendbuff + (size_t)peer * shardBytes, line, peerLen[r - 1], payload[r - 1]);
    }
#pragma unroll
    for (int r = 0; r < NRANKS - 1; ++r) {
      ddaDenseLLStoreLine(peerBank[r] + (size_t)selfRank * slotBytes + line * kDdaDenseLLLineBytes, payload[r], flag);
    }
  }

  // Reduce-scatter phase, fold: the own shard with the copies, pushed to every peer's reduced slot selfRank and out.
  char* mine = ddaDenseLLRegion(llPeers[selfRank]) + bankOff;
  const size_t selfLen = ddaDenseLLShardLen(bytes, shardBytes, selfRank);
  const char* selfIn = sendbuff + (size_t)selfRank * shardBytes;
  char* selfOut = recvbuff + (size_t)selfRank * shardBytes;
  bool ok = true;
  for (size_t line = gtid; line < nLines; line += stride) {
    uint32_t acc[3];
    ddaDenseLLLoadUser(selfIn, line, selfLen, acc);
    char* src[NRANKS - 1];
#pragma unroll
    for (int r = 1; r < NRANKS; ++r) {
      const int peer = (selfRank + r) % NRANKS;
      src[r - 1] = mine + (size_t)peer * slotBytes + line * kDdaDenseLLLineBytes;
    }
    uint32_t payload[NRANKS - 1][3];
    if (!ddaDenseLLPoll<NRANKS - 1>(src, flag, params, payload)) {
      ok = false;
      break;
    }
#pragma unroll
    for (int r = 0; r < NRANKS - 1; ++r) {
      ddaDenseLLAdd<T>(acc, payload[r]);
    }
#pragma unroll
    for (int r = 0; r < NRANKS - 1; ++r) {
      ddaDenseLLStoreLine(peerBank[r] + (size_t)(NRANKS + selfRank) * slotBytes + line * kDdaDenseLLLineBytes, acc,
                          flag);
    }
    if (selfLen > 0) {
      ddaDenseLLStoreUser(selfOut, line, selfLen, acc);
    }
  }

  // All-gather phase: the peers' reduced shards into recvbuff.
  for (size_t line = gtid; ok && line < nLines; line += stride) {
    char* src[NRANKS - 1];
#pragma unroll
    for (int r = 1; r < NRANKS; ++r) {
      const int peer = (selfRank + r) % NRANKS;
      src[r - 1] = mine + (size_t)(NRANKS + peer) * slotBytes + line * kDdaDenseLLLineBytes;
    }
    uint32_t payload[NRANKS - 1][3];
    if (!ddaDenseLLPoll<NRANKS - 1>(src, flag, params, payload)) {
      break;
    }
#pragma unroll
    for (int r = 1; r < NRANKS; ++r) {
      const int peer = (selfRank + r) % NRANKS;
      if (peerLen[r - 1] > 0) {
        ddaDenseLLStoreUser(recvbuff + (size_t)peer * shardBytes, line, peerLen[r - 1], payload[r - 1]);
      }
    }
  }

  ddaSetLLEpoch(epochDev, epochLen, blockIdx.x, gridDim.x, epoch);
}

} // namespace dda::common
