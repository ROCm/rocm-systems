/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * DenseLL wire of the single-node IPC DDA AllReduce. A 16 B line carries 12 payload bytes (dwords p0, p1, p2) in two
 * 8 B words, each with 6 data bytes and its own 16-bit flag, so a reader relies only on 8 B single-copy atomicity, as
 * for an LL word (one flag never guards more than its own 8 B word):
 *
 *   word 0 = p0 | (p1 & 0xFFFF) << 32 | flag << 48
 *   word 1 = p1 >> 16 | p2 << 16 | flag << 48
 *
 * The line is stored and loaded as one 16 B access, as an LL line is. DenseLL lines live in a region of their own
 * (kDdaIpcDenseLLRegionBytes, below the LL region; IPC init reserves it only on a comm where DenseLL can run,
 * nccl_dda_detail::ddaIpcPayloadBytes), zeroed at init; a reader zeroes each line it takes, so between
 * calls the region holds only zeros and the 16-bit flag cannot meet a line an earlier call left, however the epoch
 * wraps.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include <cstddef>
#include <cstdint>

#include "algorithms/dda/device/CollCommon.h"

namespace dda::common {

// Payload and wire bytes of one DenseLL line.
constexpr size_t kDdaDenseLLPayloadBytes = 12;
constexpr size_t kDdaDenseLLLineBytes = 16;
// The 16-bit flag counts LL epochs modulo this period; with the bank (epoch & 1) it recurs every 2 periods.
constexpr uint32_t kDdaDenseLLFlagPeriod = 0xFFFFu;

// The DenseLL region of the IPC scratch: two banks below the LL region (bank = LL epoch & 1), a 2 MiB AllReduce a bank.
constexpr size_t kDdaIpcDenseLLRegionBytes = (size_t)(12) * 1024 * 1024;
constexpr size_t kDdaIpcDenseLLBankBytes = kDdaIpcDenseLLRegionBytes / 2;

// Lines of `bytes` of payload; the last one may carry fewer than kDdaDenseLLPayloadBytes.
__host__ __device__ constexpr size_t ddaDenseLLLines(size_t bytes) {
  return (bytes + kDdaDenseLLPayloadBytes - 1) / kDdaDenseLLPayloadBytes;
}

// Lines of one slot of a bank cut into nSlots slots.
__host__ __device__ constexpr size_t ddaDenseLLSlotLines(int nSlots) {
  return kDdaIpcDenseLLBankBytes / kDdaDenseLLLineBytes / (size_t)(nSlots > 0 ? nSlots : 1);
}

// The 16-bit flag of LL epoch `epoch`: 1..kDdaDenseLLFlagPeriod, never 0, so a zeroed line is never taken.
__host__ __device__ constexpr uint32_t ddaDenseLLFlag(uint32_t epoch) {
  return epoch % kDdaDenseLLFlagPeriod + 1u;
}

// Line `line` of a user buffer of `bytes` (a multiple of 4): whole dwords, zeros past its end.
__device__ __forceinline__ void ddaDenseLLLoadUser(const char* buf, size_t line, size_t bytes,
                                                   uint32_t (&payload)[3]) {
  const size_t b0 = line * kDdaDenseLLPayloadBytes;
  const uint32_t* w = reinterpret_cast<const uint32_t*>(buf + b0);
  if (b0 + kDdaDenseLLPayloadBytes <= bytes) {
    payload[0] = w[0];
    payload[1] = w[1];
    payload[2] = w[2];
    return;
  }
  payload[0] = b0 + 4 <= bytes ? w[0] : 0u;
  payload[1] = b0 + 8 <= bytes ? w[1] : 0u;
  payload[2] = 0u;
}

// Stores line `line`'s payload into a user buffer of `bytes` (a multiple of 4), nothing past its end.
__device__ __forceinline__ void ddaDenseLLStoreUser(char* buf, size_t line, size_t bytes,
                                                    const uint32_t (&payload)[3]) {
  const size_t b0 = line * kDdaDenseLLPayloadBytes;
  uint32_t* w = reinterpret_cast<uint32_t*>(buf + b0);
  if (b0 + 4 <= bytes) {
    w[0] = payload[0];
  }
  if (b0 + 8 <= bytes) {
    w[1] = payload[1];
  }
  if (b0 + kDdaDenseLLPayloadBytes <= bytes) {
    w[2] = payload[2];
  }
}

// Writes one line: both self-flagged words in one 16 B store.
__device__ __forceinline__ void ddaDenseLLStoreLine(char* dst, const uint32_t (&payload)[3], uint32_t flag) {
  ddaLLStoreLineB128(reinterpret_cast<uint32_t*>(dst), payload[0], (payload[1] & 0xFFFFu) | (flag << 16),
                     (payload[1] >> 16) | (payload[2] << 16), (payload[2] >> 16) | (flag << 16));
}

// Payload of a line from its four dwords.
__device__ __forceinline__ void ddaDenseLLUnpack(uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
                                                 uint32_t (&payload)[3]) {
  payload[0] = d0;
  payload[1] = (d1 & 0xFFFFu) | (d2 << 16);
  payload[2] = (d2 >> 16) | (d3 << 16);
}

// Waits until both flags of every line in `lines` match, unpacks each into payload and zeroes it. A sweep issues the
// loads of every pending line before testing any flag (a done slot reloads the first pending line); one abort spin
// tick a sweep. Returns false if aborted.
//
// The zero store is not fenced: a peer rewrites this line only at the next call on this bank, after a full exchange
// (the other bank's DenseLL call, or any LL-epoch kernel) that needs data this rank sent after this kernel ended.
template <int kN>
__device__ __forceinline__ bool ddaDenseLLPoll(char* const (&lines)[kN], uint32_t flag, DdaKernelParams params,
                                               uint32_t (&payload)[kN][3]) {
  static_assert(kN > 0 && kN <= 32, "one mask bit per line");
  uint32_t pending = (kN == 32) ? 0xFFFFFFFFu : ((1u << kN) - 1u);
  int spins = 0;
  while (true) {
    char* first = lines[0];
#pragma unroll
    for (int i = kN - 1; i >= 0; --i) {
      first = ((pending >> i) & 1u) != 0 ? lines[i] : first;
    }
    uint32_t d[kN][4];
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      const char* src = ((pending >> i) & 1u) != 0 ? lines[i] : first;
      ddaLLLoadLineB128(reinterpret_cast<const uint32_t*>(src), d[i][0], d[i][1], d[i][2], d[i][3]);
    }
    // Keep every load above this point so the flag tests cannot sink one between them.
    asm volatile("" ::: "memory");
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      if (((pending >> i) & 1u) != 0 && (d[i][1] >> 16) == flag && (d[i][3] >> 16) == flag) {
        ddaDenseLLUnpack(d[i][0], d[i][1], d[i][2], d[i][3], payload[i]);
        ddaLLStoreLineB128(reinterpret_cast<uint32_t*>(lines[i]), 0u, 0u, 0u, 0u);
        pending &= ~(1u << i);
      }
    }
    if (pending == 0) {
      return true;
    }
    if (params.abortSpinTick(spins)) {
      return false;
    }
  }
}

// Folds the 3 payload dwords b into a in T, one dword at a time (f16 and bf16 two lanes a dword; no fp8).
template <typename T>
__device__ __forceinline__ void ddaDenseLLAdd(uint32_t (&a)[3], const uint32_t (&b)[3]) {
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    a[d] = vecElementAdd<T>(a[d], b[d]);
  }
}

// Rank r's DenseLL region from its LL region base (nccl_dda_detail::ddaLLRegion): the kDdaIpcDenseLLRegionBytes below.
__host__ __device__ inline char* ddaDenseLLRegion(void* llBase) {
  return static_cast<char*>(llBase) - kDdaIpcDenseLLRegionBytes;
}

} // namespace dda::common
