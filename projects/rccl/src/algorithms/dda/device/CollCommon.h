/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Derived from Meta torchcomms comms/common/algorithms/CollCommon.cuh.
 * C++17: replaced C++20 concepts with constexpr type trait + static_assert.
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <cstddef>
#include <type_traits>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
// Do NOT include <hip/hip_bfloat16.h> (the old header).  It defines
// _HIP_BFLOAT16_H_ which conflicts with the RCCL bf16 workaround in
// device.h on ROCm 6.x, causing a hard #error regardless of include order.
// amd_hip_bf16.h already provides __hip_bfloat16 without touching those macros.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_bf16.h>
#include "rccl_float8.h"
using bf16 = __hip_bfloat16;
#else
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;
#endif

#include "algorithms/dda/device/dda_kernel_params.h"
#include "bitops.h"
#include "nccl_device/rccl_ptr.h"

namespace dda::common {

// fp8 element tags. rccl_float8 / rccl_bfloat8 are different types in the host
// pass and the gfx942 device pass (FNUZ vs OCP), so a kernel templated on them
// would be registered under a name the gfx942 code object does not contain. The
// kernels are instantiated on these instead, and vecElementAdd resolves the
// device's encoding.
struct fp8e4m3 {
  uint8_t bits;
};
struct fp8e5m2 {
  uint8_t bits;
};
static_assert(sizeof(fp8e4m3) == 1 && sizeof(fp8e5m2) == 1, "fp8 tags must be one byte");

template <typename T>
inline constexpr bool is_fp8_v = std::is_same<T, fp8e4m3>::value || std::is_same<T, fp8e5m2>::value;

template <typename T>
inline constexpr bool is_supported_type_v = (std::is_same<T, float>::value || std::is_same<T, half>::value ||
                                             std::is_same<T, int8_t>::value || std::is_same<T, bf16>::value
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
                                             || std::is_same<T, __hip_bfloat16>::value ||
                                             std::is_same<T, fp8e4m3>::value || std::is_same<T, fp8e5m2>::value
#endif
);

// Adds the eight fp8 lanes of an 8-byte word with the pk8 add the core reduce
// kernels use (hadd8 / hadd8_b), so DDA rounds as they do. Only gfx1250 admits
// fp8 to DDA; other arches compile these kernels but never launch them.
template <typename T>
static inline __device__ uint64_t vecElementAddFp8x8(uint64_t a, uint64_t b) {
  static_assert(is_fp8_v<T>, "dda: vecElementAddFp8x8 takes an fp8 tag");
#if defined(RCCL_FP8_HAS_PK8)
  const auto x = __builtin_bit_cast(fp8x8_storage_t, a);
  const auto y = __builtin_bit_cast(fp8x8_storage_t, b);
  if constexpr (std::is_same<T, fp8e4m3>::value) {
    return __builtin_bit_cast(uint64_t, hadd8(x, y));
  } else {
    return __builtin_bit_cast(uint64_t, hadd8_b(x, y));
  }
#else
  __builtin_trap();
  return 0;
#endif
}

template <typename T>
static inline __device__ uint32_t vecElementAdd(const uint32_t& a, const uint32_t& b) {
  static_assert(is_supported_type_v<T>, "dda: unsupported element type");
  static_assert(!is_fp8_v<T>, "dda: fp8 adds eight lanes at a time; use vecElementAddFp8x8");
  if constexpr (std::is_same<T, float>::value) {
    const float* x = reinterpret_cast<const float*>(&a);
    const float* y = reinterpret_cast<const float*>(&b);
    float z = x[0] + y[0];
    return (reinterpret_cast<uint32_t*>(&z))[0];
  } else if constexpr (std::is_same<T, half>::value) {
    const __half* x = reinterpret_cast<const __half*>(&a);
    const __half* y = reinterpret_cast<const __half*>(&b);
    __half2 p = __halves2half2(x[0], x[1]);
    __half2 q = __halves2half2(y[0], y[1]);
    __half2 z = __hadd2(p, q);
    return (reinterpret_cast<uint32_t*>(&z))[0];
  } else if constexpr (std::is_same<T, bf16>::value) {
    const bf16* x = reinterpret_cast<const bf16*>(&a);
    const bf16* y = reinterpret_cast<const bf16*>(&b);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
    uint32_t out = 0;
    bf16* z = reinterpret_cast<bf16*>(&out);
    z[0] = x[0] + y[0];
    z[1] = x[1] + y[1];
    return out;
#else
    bf162 p = {x[0], x[1]};
    bf162 q = {y[0], y[1]};
    bf162 z = __hadd2(p, q);
    return (reinterpret_cast<uint32_t*>(&z))[0];
#endif
  }
  return 0;
}

template <typename T>
static inline __device__ uint4 vecElementAdd(const uint4& a, const uint4& b) {
  static_assert(is_supported_type_v<T>, "dda: unsupported element type");
  uint4 res{0, 0, 0, 0};
  if constexpr (is_fp8_v<T>) {
    const uint64_t lo = vecElementAddFp8x8<T>(((uint64_t)a.y << 32) | a.x, ((uint64_t)b.y << 32) | b.x);
    const uint64_t hi = vecElementAddFp8x8<T>(((uint64_t)a.w << 32) | a.z, ((uint64_t)b.w << 32) | b.z);
    res.x = (uint32_t)lo;
    res.y = (uint32_t)(lo >> 32);
    res.z = (uint32_t)hi;
    res.w = (uint32_t)(hi >> 32);
  } else {
    res.x = vecElementAdd<T>(a.x, b.x);
    res.y = vecElementAdd<T>(a.y, b.y);
    res.z = vecElementAdd<T>(a.z, b.z);
    res.w = vecElementAdd<T>(a.w, b.w);
  }
  return res;
}

// One 16 B line of a user buffer: a vector access when this rank's buffers are 16 B aligned (ddaPickAligned), else a
// copy at the element's alignment, which is correct at any address. The lines a thread moves are the same either way.
// The Simple kernels below keep their own vector access for kAligned and call these only for the unaligned instance.
template <bool kAligned, typename T>
static inline __device__ uint4 ddaUserLoadLine(const T* src) {
  if constexpr (kAligned) {
    return reinterpret_cast<const uint4*>(src)[0];
  } else {
    uint4 v;
    __builtin_memcpy(&v, src, sizeof(v));
    return v;
  }
}

template <bool kAligned, typename T>
static inline __device__ void ddaUserStoreLine(T* dst, const uint4& v) {
  if constexpr (kAligned) {
    *reinterpret_cast<uint4*>(dst) = v;
  } else {
    __builtin_memcpy(dst, &v, sizeof(v));
  }
}

// One 16 B-aligned line through a global (address_space(1)) pointer, so the compiler emits a global access, not a flat
// one. Only for scratch and aligned user buffers.
static inline __device__ uint4 ddaGlobalLoadLine(const void* src) {
  const v4u v = *(v4u_gptr)(src);
  return uint4{v[0], v[1], v[2], v[3]};
}

static inline __device__ void ddaGlobalStoreLine(void* dst, const uint4& v) {
  *(v4u_gptr)(dst) = v4u{v.x, v.y, v.z, v.w};
}

// kAligned: srcbuff is 16 B aligned (ddaUserLoadLine); destbuff always is.
template <typename T, bool kAligned = true>
static inline __device__ void copyFromSrcToDest(const T* __restrict__ srcbuff, T* __restrict__ destbuff,
                                                const size_t idxStart, const size_t idxEnd, const size_t idxStride) {
  static_assert(is_supported_type_v<T>, "dda: unsupported element type");
  for (size_t idx = idxStart; idx < idxEnd; idx += idxStride) {
    if constexpr (kAligned) {
      *reinterpret_cast<uint4*>(&destbuff[idx]) = reinterpret_cast<const uint4*>(&srcbuff[idx])[0];
    } else {
      *reinterpret_cast<uint4*>(&destbuff[idx]) = ddaUserLoadLine<false>(&srcbuff[idx]);
    }
  }
}

// Rounds an fp32 sum to bf16, to nearest even; NaN stays a quiet NaN.
static inline __device__ uint32_t ddaFloatToBf16Rne(float v) {
  const uint32_t x = __float_as_uint(v);
  if ((x & 0x7fffffffu) > 0x7f800000u) {
    return (x >> 16) | 0x40u;
  }
  return (x + 0x7fffu + ((x >> 16) & 1u)) >> 16;
}

// Sum of NRANKS lines of bf16 pairs in rank order, accumulated in fp32 and rounded once, so every rank gets the
// same bits.
template <int NRANKS>
static inline __device__ uint4 ddaSumBf16LinesFp32(const uint4 (&vals)[NRANKS]) {
  float f[8] = {};
#pragma unroll
  for (int r = 0; r < NRANKS; ++r) {
    const uint32_t w[4] = {vals[r].x, vals[r].y, vals[r].z, vals[r].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      f[2 * k] += __uint_as_float(w[k] << 16);
      f[2 * k + 1] += __uint_as_float(w[k] & 0xffff0000u);
    }
  }
  uint32_t o[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    o[k] = ddaFloatToBf16Rne(f[2 * k]) | (ddaFloatToBf16Rne(f[2 * k + 1]) << 16);
  }
  return uint4{o[0], o[1], o[2], o[3]};
}

// Unified reduce-scatter helper for both the IPC and fabric paths.
//   - NRANKS_CT > 0  : compile-time clique size; nRanks folds to a constant and
//                      the peer loop is fully unrolled (the IPC / fabric 4,8
//                      fast paths).
//   - NRANKS_CT == 0 : runtime fallback; nRanks comes from nRanksRuntime and the
//                      peer loop is partially unrolled 8-wide, covering any clique up to
//                      kDdaMaxNranks.
// kBatchPeers (NRANKS_CT > 0): every peer load issues before the first add, so the remote reads overlap; bf16 without
// acc then sums in fp32 and rounds once. kAligned: destbuff is 16 B aligned (ddaUserStoreLine).
template <typename T, int NRANKS_CT, bool hasAcc, bool kBatchPeers = false, bool kAligned = true>
static inline __device__ void reduceScatter(T* const* __restrict__ ipcbuffs, T* __restrict__ destbuff,
                                            const T* __restrict__ acc, int selfRank, int nRanksRuntime,
                                            const size_t idxStart, const size_t idxEnd, const size_t idxStride,
                                            int pattern) {
  static_assert(is_supported_type_v<T>, "dda: unsupported element type");
  static_assert(!kBatchPeers || NRANKS_CT > 0, "dda: batched peer loads need a compile-time rank count");
  static_assert(!kBatchPeers || NRANKS_CT <= 8, "dda: batched peer loads keep one line per peer in registers");
  const int nRanks = (NRANKS_CT > 0) ? NRANKS_CT : nRanksRuntime;
  constexpr int kUnroll = (NRANKS_CT > 0) ? NRANKS_CT : 8;
  for (size_t idx = idxStart; idx < idxEnd; idx += idxStride) {
    // pattern = 2 performs reduce (one-shot)
    // pattern = 1 performs reduce-scatter (two-shot)
    size_t srcIdx = (pattern == 2) ? idx : (idx + static_cast<size_t>(selfRank) * idxEnd);
    size_t destIdx = (pattern == 1) ? (idx + static_cast<size_t>(selfRank) * idxEnd) : idx;

    uint4 sum{0, 0, 0, 0};
    if constexpr (hasAcc) {
      sum = reinterpret_cast<const uint4*>(&acc[srcIdx])[0];
    }

    if constexpr (kBatchPeers) {
      uint4 vals[kUnroll];
#pragma unroll
      for (int r = 0; r < kUnroll; ++r) {
        vals[r] = reinterpret_cast<const uint4*>(&ipcbuffs[r][srcIdx])[0];
      }
      if constexpr (std::is_same<T, bf16>::value && !hasAcc) {
        sum = ddaSumBf16LinesFp32<kUnroll>(vals);
      } else {
#pragma unroll
        for (int r = 0; r < kUnroll; ++r) {
          sum = vecElementAdd<T>(sum, vals[r]);
        }
      }
      if constexpr (kAligned) {
        *reinterpret_cast<uint4*>(&destbuff[destIdx]) = sum;
      } else {
        ddaUserStoreLine<false>(&destbuff[destIdx], sum);
      }
      continue;
    }

    uint4 srcVals[2];
    *reinterpret_cast<uint4*>(&srcVals[0]) = reinterpret_cast<const uint4*>(&ipcbuffs[0][srcIdx])[0];
#pragma unroll kUnroll
    for (int r = 0; r < nRanks - 1; ++r) {
      *reinterpret_cast<uint4*>(&srcVals[(r + 1) & 1]) = reinterpret_cast<const uint4*>(&ipcbuffs[r + 1][srcIdx])[0];
      sum = vecElementAdd<T>(sum, srcVals[r & 1]);
    }
    sum = vecElementAdd<T>(sum, srcVals[(nRanks - 1) & 1]);

    if constexpr (kAligned) {
      *reinterpret_cast<uint4*>(&destbuff[destIdx]) = *reinterpret_cast<const uint4*>(&sum);
    } else {
      ddaUserStoreLine<false>(&destbuff[destIdx], sum);
    }
  }
}

// Unified all-gather helper for both the IPC and fabric paths. See reduceScatter
// above for the NRANKS_CT / nRanksRuntime / unroll and kBatchPeers semantics; batched,
// every peer load issues before the first store (gfx9 vmcnt also counts stores). kAligned as in reduceScatter.
template <typename T, int NRANKS_CT, bool kBatchPeers = false, bool kAligned = true>
static inline __device__ void allGather(T* const* __restrict__ ipcbuffs, T* __restrict__ destbuff, int selfRank,
                                        int nRanksRuntime, const size_t idxStart, const size_t idxEnd,
                                        const size_t idxStride, bool enable_offset) {
  static_assert(is_supported_type_v<T>, "dda: unsupported element type");
  static_assert(!kBatchPeers || NRANKS_CT > 0, "dda: batched peer loads need a compile-time rank count");
  const int nRanks = (NRANKS_CT > 0) ? NRANKS_CT : nRanksRuntime;
  constexpr int kUnroll = (NRANKS_CT > 0) ? NRANKS_CT : 8;
  for (size_t idx = idxStart; idx < idxEnd; idx += idxStride) {
    if constexpr (kBatchPeers) {
      uint4 vals[kUnroll];
#pragma unroll
      for (int r = 0; r < kUnroll; ++r) {
        const int srcRank = (selfRank + r) % kUnroll;
        const size_t srcIdx = enable_offset ? idx + static_cast<size_t>(srcRank) * idxEnd : idx;
        vals[r] = reinterpret_cast<const uint4*>(&ipcbuffs[srcRank][srcIdx])[0];
      }
#pragma unroll
      for (int r = 0; r < kUnroll; ++r) {
        const int srcRank = (selfRank + r) % kUnroll;
        if constexpr (kAligned) {
          *reinterpret_cast<uint4*>(&destbuff[idx + static_cast<size_t>(srcRank) * idxEnd]) = vals[r];
        } else {
          ddaUserStoreLine<false>(&destbuff[idx + static_cast<size_t>(srcRank) * idxEnd], vals[r]);
        }
      }
      continue;
    }
#pragma unroll kUnroll
    for (int r = 0; r < nRanks; ++r) {
      int srcRank = (selfRank + r) % nRanks;
      size_t destIdx = idx + static_cast<size_t>(srcRank) * idxEnd;
      size_t srcIdx;
      if (enable_offset) {
        srcIdx = destIdx;
      } else {
        srcIdx = idx;
      }
      if constexpr (kAligned) {
        *reinterpret_cast<uint4*>(&destbuff[destIdx]) = reinterpret_cast<const uint4*>(&ipcbuffs[srcRank][srcIdx])[0];
      } else {
        ddaUserStoreLine<false>(&destbuff[destIdx], reinterpret_cast<const uint4*>(&ipcbuffs[srcRank][srcIdx])[0]);
      }
    }
  }
}

// Copies NRANKS shards of count elements from src into stage at this thread's indices, every load issued before the
// stores: one round trip, not NRANKS (gfx9 vmcnt also counts stores). kAligned: src is 16 B aligned (ddaUserLoadLine).
// Accesses to stage, and to src when aligned, are global ones (ddaGlobalLoadLine).
template <typename T, int NRANKS, bool kAligned = true>
static inline __device__ void stageShards(const T* src, T* stage, size_t count, const size_t idxStart,
                                          const size_t idxStride) {
  for (size_t idx = idxStart; idx < count; idx += idxStride) {
    uint4 v[NRANKS];
#pragma unroll
    for (int s = 0; s < NRANKS; ++s) {
      if constexpr (kAligned) {
        v[s] = ddaGlobalLoadLine(&src[idx + static_cast<size_t>(s) * count]);
      } else {
        v[s] = ddaUserLoadLine<false>(&src[idx + static_cast<size_t>(s) * count]);
      }
    }
#pragma unroll
    for (int s = 0; s < NRANKS; ++s) {
      ddaGlobalStoreLine(&stage[idx + static_cast<size_t>(s) * count], v[s]);
    }
  }
}

// Returns size_t: at >= 64 GiB the thread and warp counts exceed uint32, so narrow only after clamping.
inline size_t divRoundUp(size_t a, size_t b) {
  size_t y = (a + b - 1) / b;
  if (y == 0) {
    y = 1;
  }
  return y;
}

// Block width of the DDA Simple kernels (getGridAndBlockDims).
constexpr uint32_t kDdaSimpleThreads = 512;

// True if per-rank data fits in one CUDA block (512 threads, 16-byte loads per thread).
// getGridAndBlockDims() uses it to size a single-block launch.
inline bool ddaAlltoAllSingleBlockGrid(size_t count, int typeSize) {
  const uint32_t elementsPerThread = 16 / typeSize;
  return count < elementsPerThread * kDdaSimpleThreads;
}

// True when both user buffers are 16-byte aligned. The IPC Simple and fabric LL128 launchers use it to pick each rank's
// user-buffer access (ddaPickAligned), never their eligibility, so every rank still decides alike.
inline bool ddaUserBuffers16ByteAligned(const void* sendbuff, const void* recvbuff) {
  return (reinterpret_cast<uintptr_t>(sendbuff) % 16) == 0 &&
         (reinterpret_cast<uintptr_t>(recvbuff) % 16) == 0;
}

// Picks this rank's aligned or any-address user-buffer instance; both use the same wire format.
template <typename Pick>
inline auto ddaPickAligned(bool aligned, Pick pick) {
  return aligned ? pick(std::true_type{}) : pick(std::false_type{});
}

// Calls pick(std::integral_constant<int, N>{}) for a kernel's NRANKS_CT: 4 and 8 unroll the peer loops, 0 is the
// runtime fallback.
template <typename Pick>
inline auto ddaPickRanksCt(int nRanks, Pick pick) {
  switch (nRanks) {
  case 4:
    return pick(std::integral_constant<int, 4>{});
  case 8:
    return pick(std::integral_constant<int, 8>{});
  default:
    return pick(std::integral_constant<int, 0>{});
  }
}

// Reduce-scatter IPC copies each shard inside the kernel at or below this size.
// Above it the host pre-copies the whole input into scratch. The cutoff is per
// shard, so a multi-rank total cannot stage twice, and it lives only here: the
// kernel takes a single copy-in-kernel flag and does not re-derive the size.
constexpr size_t kDdaRsIpcKernelCopyMaxBytes = 1ULL * 1024 * 1024;

enum class DdaRsIpcStaging {
  InKernel,    // kernel copies each shard from sendbuff
  HostPreCopy, // host cudaMemcpyAsync before launch
};

inline DdaRsIpcStaging ddaReduceScatterIpcStaging(size_t recvcount, int typeSize) {
  if (recvcount * static_cast<size_t>(typeSize) < kDdaRsIpcKernelCopyMaxBytes) {
    return DdaRsIpcStaging::InKernel;
  }
  return DdaRsIpcStaging::HostPreCopy;
}

// Per-peer bytes at or below which the AlltoAll IPC kernel stages sendbuff itself; above it the host pre-copies.
constexpr size_t kDdaA2aIpcKernelCopyMaxBytes = 512ULL * 1024;

enum class DdaA2aIpcStaging {
  InKernel,    // kernel copies sendbuff block by block
  HostPreCopy, // host cudaMemcpyAsync before launch
};

inline DdaA2aIpcStaging ddaAlltoAllIpcStaging(size_t count, int typeSize) {
  if (count * static_cast<size_t>(typeSize) <= kDdaA2aIpcKernelCopyMaxBytes) {
    return DdaA2aIpcStaging::InKernel;
  }
  return DdaA2aIpcStaging::HostPreCopy;
}

// True when the DDA IPC AllReduce tree kernel copies sendbuff itself.
// 0 keeps every tree on the host copy.
inline bool ddaAllReduceTreeIpcStagesInKernel(size_t bytes, size_t kernelCopyMaxBytes) {
  return bytes <= kernelCopyMaxBytes;
}

constexpr uint32_t calcBlockCount(size_t numThreads, size_t threadsPerBlock, size_t maxBlocks) {
  const auto uNumThreads = static_cast<uint64_t>(numThreads);
  const auto uThreadsPerBlock = static_cast<uint64_t>(threadsPerBlock);
  // Overflow safe variant of (a + b - 1) / b
  const uint64_t blocks = uNumThreads / uThreadsPerBlock + (uNumThreads % uThreadsPerBlock != 0);
  uint32_t y = static_cast<uint32_t>(std::min(blocks, maxBlocks));
  if (y == 0) {
    y = 1;
  }
  return y;
}

// DDA block widths come in 64-thread units: one wave64 or two wave32 waves, so no block ends in a partial wave.
constexpr uint32_t kDdaThreadGranule = 64;

// Blocks under a grid cap: `capBlocks` when set and lower, else `blocks`.
inline size_t ddaCapBlocks(size_t blocks, uint32_t capBlocks) {
  return (capBlocks > 0 && capBlocks < blocks) ? capBlocks : blocks;
}

// Block width under a grid cap: `capThreads` rounded down to whole granules, floored at one; kernels stride the grid.
inline uint32_t ddaCapThreads(uint32_t threads, uint32_t capThreads) {
  if (capThreads == 0 || threads <= capThreads) {
    return threads;
  }
  return std::max(capThreads / kDdaThreadGranule * kDdaThreadGranule, kDdaThreadGranule);
}

inline std::pair<dim3, dim3> getGridAndBlockDims(size_t count, int typeSize, size_t maxBlocks) {
  const uint32_t elementsPerThread = 16 / typeSize; // we do 16 Byte load in kernel

  const uint32_t elementsPerWarp = elementsPerThread * kDdaThreadGranule;

  dim3 threads(0, 1, 1);
  dim3 blocks(0, 1, 1);
  if (ddaAlltoAllSingleBlockGrid(count, typeSize)) {
    threads.x = static_cast<uint32_t>(divRoundUp(count, elementsPerWarp) * kDdaThreadGranule);
    blocks.x = 1;
  } else {
    auto warpsRequired = divRoundUp(count, elementsPerWarp);
    blocks.x = calcBlockCount(divRoundUp(count, elementsPerThread), kDdaSimpleThreads, maxBlocks);
    auto warpsPerBlock = divRoundUp(warpsRequired, blocks.x);
    threads.x = static_cast<uint32_t>(std::min<size_t>(kDdaSimpleThreads, warpsPerBlock * kDdaThreadGranule));
  }

  return std::make_pair(blocks, threads);
}

// Per-rank staging slot size in scratch bytes, fixed at compile time so the
// double-buffered layout is identical on every rank and call. The eligibility
// checks derive their per-message caps from it.
// Footprint = 2 banks * nRanks * (kDdaLLMaxBytes)
// example: 128 MiB at 16 MiB for 4 ranks
constexpr size_t kDdaLLMaxBytes = (size_t)(32) * 1024 * 1024;

// Scratch is double buffered under a single epoch counter, so a bank is half of
// it, floored to 128B so LL128 lines in bank 1 stay 128B-aligned. Every LL/LL128
// tier that derives its slot stride from the bank rather than a fixed constant
// puts bank 1 at the same byte offset, which is what stops one tier landing on
// flag words another is still polling.
constexpr size_t ddaBankSize(size_t bytes) {
  return (bytes / 2) / 128 * 128;
}

// Per-rank slot carved out of a bank, counted in whatever unit the protocol
// addresses the wire with -- 16B packets for LL, 8B words for LL128. `div` folds
// the unit size, the rank count, and the number of staging areas the tier puts
// in one bank (two for the two-shot tiers, which publish and then write back).
// `align` is the granule the slot has to be a whole number of, so a slot always
// begins on a boundary the protocol's accesses require.
//
// Kernel and eligibility both call this, so the size the host admits is exactly
// the geometry the kernel addresses.
constexpr size_t ddaLLSlotPkts(size_t bankSize, size_t div, size_t align) {
  const size_t slotUnits = bankSize / div;
  return (slotUnits / align) * align;
}

// Grid of peer columns that stays within totalBlockCap: past the cap a column serves
// several peers (DdaPeerColumns). Each column gets blocksWanted blocks, at most its
// share of the cap and at least one.
struct DdaPeerGrid {
  unsigned cols;
  unsigned blocksPerCol;
};
constexpr DdaPeerGrid ddaPeerGrid(int nPeers, size_t blocksWanted, size_t totalBlockCap) {
  const size_t cap = totalBlockCap < 1 ? 1 : totalBlockCap;
  const size_t peers = nPeers < 1 ? 1 : (size_t)nPeers;
  const size_t cols = peers < cap ? peers : cap;
  const size_t share = cap / cols;
  const size_t perCol = blocksWanted < share ? blocksWanted : share;
  return {(unsigned)cols, perCol < 1 ? 1u : (unsigned)perCol};
}

// Peers this block's column serves: blockIdx.x, blockIdx.x + gridDim.x, ... below nPeers.
// Issue every send before the first poll, or two columns can each wait on the other's send.
struct DdaPeerColumns {
  struct Iter {
    int x;
    int step;
    __device__ int operator*() const { return x; }
    __device__ Iter& operator++() {
      x += step;
      return *this;
    }
    __device__ bool operator!=(const Iter& end) const { return x < end.x; }
  };
  int nPeers;
  __device__ Iter begin() const { return {(int)blockIdx.x, (int)gridDim.x}; }
  __device__ Iter end() const { return {nPeers, 0}; }
};

// Peers staged in one pass. A runtime-sized array, or a runtime index into
// one, is placed in scratch. 8 covers rank counts 4 and 8 in a single pass.
constexpr int kDdaLLPeerBatch = 8;

// 16-byte LL line: two (4B data, 4B flag) pairs carrying 8B of payload.
union LLPacket16 {
  struct {
    uint32_t data0;
    uint32_t flag0;
    uint32_t data1;
    uint32_t flag1;
  };
  uint4 raw;
};
static_assert(sizeof(LLPacket16) == 16, "LLPacket16 must be exactly 16 bytes");

// Per-peer slot in 16-byte packets for an LL tier that keeps one staging area per rank in a bank,
// so bank 1 sits at the offset every DDA LL/LL128 tier uses. Kernel and eligibility both call this.
constexpr size_t ddaLLPeerSlotPkts(size_t bankSize, int nRanks) {
  return ddaLLSlotPkts(bankSize, sizeof(LLPacket16) * (size_t)nRanks, 16);
}

// Blocks per peer of a block-per-peer LL grid (grid.x = peer, grid.y = blocks per peer): one block
// per kDdaLLPeerPktsPerBlock packets, at most maxPerPeer, and at most the block budget's share per
// peer. The floor is one block per peer, so the grid fits totalBlockCap only when nRanks <= totalBlockCap.
constexpr size_t kDdaLLPeerPktsPerBlock = 256;
constexpr unsigned ddaLLBlocksPerPeer(size_t perPeerBytes, int nRanks, size_t maxPerPeer, size_t totalBlockCap) {
  const size_t nPk = perPeerBytes >> 3; // 8 payload bytes per packet
  const size_t share = totalBlockCap / (nRanks < 1 ? 1 : (size_t)nRanks);
  const size_t bpp = minval(divUp(nPk, kDdaLLPeerPktsPerBlock), maxPerPeer, share);
  return bpp < 1 ? 1u : (unsigned)bpp;
}

// Folds one packet's 8B payload (d0, d1) into the accumulator (acc0, acc1).
template <typename T>
__device__ __forceinline__ void ddaLLAddPayload(uint32_t& acc0, uint32_t& acc1, uint32_t d0, uint32_t d1) {
  if constexpr (is_fp8_v<T>) {
    const uint64_t sum = vecElementAddFp8x8<T>(((uint64_t)acc1 << 32) | acc0, ((uint64_t)d1 << 32) | d0);
    acc0 = (uint32_t)sum;
    acc1 = (uint32_t)(sum >> 32);
  } else {
    acc0 = vecElementAdd<T>(acc0, d0);
    acc1 = vecElementAdd<T>(acc1, d1);
  }
}

// One 16B line moves as a single 128-bit op so a reader never sees a flag word next to stale data. Without the b128
// builtins this is one vector store / nontemporal vector load, as Ring LL does (storeLLLine/loadLLLine).
__device__ __forceinline__ void ddaLLStoreLineB128(uint32_t* dst, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  const v4u v = {a0, a1, a2, a3};
#if RCCL_HAVE_SYS_B128
  RCCL_STORE_B128_SYS(dst, v);
#else
  *(v4u_gptr)dst = v;
#endif
  asm volatile("" ::: "memory");
}

__device__ __forceinline__ void ddaLLLoadLineB128(const uint32_t* src, uint32_t& o0, uint32_t& o1, uint32_t& o2,
                                                  uint32_t& o3) {
  asm volatile("" ::: "memory");
#if RCCL_HAVE_SYS_B128
  const v4u v = RCCL_LOAD_B128_SYS(src);
#else
  const v4u v = __builtin_nontemporal_load((v4u_gptr)src);
#endif
  o0 = v[0];
  o1 = v[1];
  o2 = v[2];
  o3 = v[3];
}

// Poll one 16B LL line until both flags match, or the comm abort flag is set.
// Returns false if the wait was aborted so the kernel can exit.
__device__ __forceinline__ bool ddaLLWaitLineFlags(const volatile LLPacket16* src, uint32_t flag,
                                                   DdaKernelParams params, uint32_t& d0, uint32_t& f0, uint32_t& d1,
                                                   uint32_t& f1) {
  const uint32_t* line = reinterpret_cast<const uint32_t*>(const_cast<const LLPacket16*>(src));
  int spins = 0;
  do {
    ddaLLLoadLineB128(line, d0, f0, d1, f1);
    if (f0 == flag && f1 == flag) return true;
  } while (!params.abortSpinTick(spins));
  return false;
}

// Lines one sweep of ddaLLWaitLineFlagsBatched polls at most: a 4- or 8-rank comm's peers fit one sweep.
constexpr int kDdaLLRecvBatch = 8;

// Sweep size for n lines known at compile time (0 < n <= kDdaLLRecvBatch), else kDdaLLRecvBatch.
constexpr int ddaLLRecvBatch(int n) {
  return n > 0 && n <= kDdaLLRecvBatch ? n : kDdaLLRecvBatch;
}

// Polled lines from which a waiting lane spins on one stale line between sweeps: with many loads per sweep the re-sweep
// crowds the CU memory path its remote stores also use; with few the extra sweep costs more than it saves.
constexpr int kDdaLLSpinOneMinLines = 5;

// Payload bytes one LL packet carries; the send buffer is read one packet per thread.
constexpr int kDdaLLPayloadBytes = 8;
static_assert(sizeof(LLPacket16) == 2 * kDdaLLPayloadBytes, "an LL line is payload plus one flag per 4B word");

// Bytes one global_prefetch pulls into L2: a 128B cache line.
constexpr int kDdaLLPrefetchLineBytes = 128;

// Consecutive threads whose packets share a prefetch line; one per group issues it, for any wave size.
constexpr int kDdaLLPrefetchThreadsPerLine = kDdaLLPrefetchLineBytes / kDdaLLPayloadBytes;
static_assert((kDdaLLPrefetchThreadsPerLine & (kDdaLLPrefetchThreadsPerLine - 1)) == 0, "thread group is a power of 2");

// L2-prefetches send packets first + k * step (k < count, below limit) before the LL epoch barrier; gfx1250 only.
__device__ __forceinline__ void ddaLLPrefetchSend(const void* sendbuff, size_t first, size_t step, int count,
                                                  size_t limit) {
#if (defined(__gfx1250__) || defined(__gfx1250_strict__)) && __has_builtin(__builtin_amdgcn_global_prefetch)
  if (threadIdx.x % kDdaLLPrefetchThreadsPerLine != 0) {
    return;
  }
  const char* base = reinterpret_cast<const char*>(sendbuff);
#pragma unroll 1
  for (int k = 0; k < count && first + (size_t)k * step < limit; ++k) {
    const char* pkt = base + (first + (size_t)k * step) * kDdaLLPayloadBytes;
    // th 1 also walks the page tables, so the first post-barrier read of the line does not.
    __builtin_amdgcn_global_prefetch((const __attribute__((address_space(1))) void*)pkt, 0x11);
  }
#else
  (void)sendbuff;
  (void)first;
  (void)step;
  (void)count;
  (void)limit;
#endif
}

// Spins on the first stale line alone until both its flags land, so a waiting lane keeps one load in flight, not kN.
// Returns false if aborted.
template <int kN>
__device__ __forceinline__ bool ddaLLSpinOneStale(const uint32_t* const (&line)[kN], const bool (&stale)[kN],
                                                  uint32_t flag, DdaKernelParams params, int& spins) {
  const uint32_t* wait = line[0];
  bool found = false;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    wait = stale[i] && !found ? line[i] : wait;
    found |= stale[i];
  }
  if (!found) {
    return true;
  }
  while (true) {
    uint32_t d0, f0, d1, f1;
    ddaLLLoadLineB128(wait, d0, f0, d1, f1);
    if (f0 == flag && f1 == flag) {
      return true;
    }
    if (params.abortSpinTick(spins)) {
      return false;
    }
  }
}

// Waits until both flags of every line selected by mask (per lane) match. Each sweep issues kN loads before testing
// any flag, so they share one wait (a load under a per-line branch would wait on its own); a slot outside mask reloads
// the first selected line, so only selected lines are read. Sweeps repeat until every selected line is fresh, one abort
// spin tick per sweep; with kDdaLLSpinOneMinLines or more selected lines a waiting lane spins on one stale line between
// sweeps. A single selected line is polled alone: there is no other load to share its wait, and a sweep would issue kN
// loads of it. d0/d1 of slots outside mask are overwritten. Returns false if aborted.
template <int kN>
__device__ __forceinline__ bool ddaLLWaitLineFlagsBatched(const uint32_t* const (&line)[kN], uint32_t mask,
                                                          uint32_t flag, DdaKernelParams params, uint32_t (&d0)[kN],
                                                          uint32_t (&d1)[kN]) {
  static_assert(kN > 0 && kN <= 32, "one mask bit per line");
  if (mask == 0) {
    return true;
  }
  const uint32_t* first = line[0];
#pragma unroll
  for (int i = kN - 1; i >= 0; --i) {
    first = ((mask >> i) & 1u) != 0 ? line[i] : first;
  }
  if (__builtin_popcount(mask) == 1) {
    uint32_t w0, f0, w1, f1;
    const auto* only = reinterpret_cast<const volatile LLPacket16*>(first);
    const bool ok = ddaLLWaitLineFlags(only, flag, params, w0, f0, w1, f1);
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      d0[i] = w0;
      d1[i] = w1;
    }
    return ok;
  }
  const uint32_t* src[kN];
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    src[i] = ((mask >> i) & 1u) != 0 ? line[i] : first;
  }
  const bool spinOne = __builtin_popcount(mask) >= kDdaLLSpinOneMinLines;
  int spins = 0;
  while (true) {
    uint32_t f0[kN], f1[kN];
#if RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS
    asm volatile("" ::: "memory");
    v4u got[kN];
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      got[i] = __builtin_amdgcn_global_load_b128((v4u_gptr)src[i], RCCL_SYSTEM_SYNCSCOPE);
    }
    // Keep every load above this point so the flag tests cannot sink one between them.
    asm volatile("" ::: "memory");
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      d0[i] = got[i][0];
      f0[i] = got[i][1];
      d1[i] = got[i][2];
      f1[i] = got[i][3];
    }
#else
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      ddaLLLoadLineB128(src[i], d0[i], f0[i], d1[i], f1[i]);
    }
    // Keep every load above this point so none sinks past the flag tests or out of the loop.
    asm volatile("" ::: "memory");
#endif
    bool stale = false;
    bool staleLine[kN];
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      staleLine[i] = ((mask >> i) & 1u) != 0 && ((f0[i] != flag) | (f1[i] != flag));
      stale |= staleLine[i];
    }
    if (!stale) {
      return true;
    }
    if (params.abortSpinTick(spins)) {
      return false;
    }
    if (spinOne && !ddaLLSpinOneStale(src, staleLine, flag, params, spins)) {
      return false;
    }
  }
}

// Workgroup barrier for LDS only: on gfx1250 __syncthreads() would also wait for every remote store in flight.
__device__ __forceinline__ void ddaLLSpreadLdsBarrier() {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
  __syncthreads();
#endif
}

// This block's next LL epoch flag. It adds no barrier, so the caller needs one before ddaSetLLEpoch rewrites the cell.
__device__ __forceinline__ uint32_t ddaNextLLEpoch(const uint32_t* __restrict__ epochDev, int flatBlockId,
                                                   uint32_t inc) {
  const uint32_t flag = epochDev[flatBlockId] + inc;
  return flag == 0u ? 2u : flag; // skip the 0 sentinel and keep bank parity
}

__device__ __forceinline__ uint32_t ddaGetLLEpochInc(const uint32_t* __restrict__ epochDev, int flatBlockId, uint32_t inc) {
  const uint32_t flag = ddaNextLLEpoch(epochDev, flatBlockId, inc);
  __syncthreads();
  return flag;
}

__device__ __forceinline__ void ddaSetLLEpoch(uint32_t* __restrict__ epochDev, int epochLen,
                                              int flatBlockId, int total, uint32_t flag) {
  // Bump every cell this block owns (cell e belongs to block e % total), split
  // across the block's threads. The barrier is what makes the flag read above
  // safe: thread 0 rewrites cell flatBlockId here, so every thread must have
  // read it first. Cells at or above `total` are never read this launch.
  for (int e = flatBlockId + (int)threadIdx.x * total;
       e < epochLen;
       e += total * (int)blockDim.x) {
    epochDev[e] = flag;
  }
}

// Copies `bytes` (a multiple of 16) from src to dst in 16-byte vectors, thread `gtid` of
// `gstride` threads taking every gstride-th vector, so the whole grid shares the copy.
__device__ __forceinline__ void ddaGridCopy16B(const void* src, void* dst, size_t bytes, size_t gtid, size_t gstride) {
  v4u_gptr s4 = (v4u_gptr)src;
  v4u_gptr d4 = (v4u_gptr)dst;
  const size_t nVec = bytes >> 4;
  for (size_t i = gtid; i < nVec; i += gstride) d4[i] = s4[i];
}

// Workgroup barrier for LDS only: on gfx1250 __syncthreads() would also wait for every remote store in flight.
__device__ __forceinline__ void ddaLdsBarrier() {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
  __syncthreads();
#endif
}

} // namespace dda::common
