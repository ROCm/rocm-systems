/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/* Group-cooperative memcpy shared by the PACK, DIRECT and PIPE kernels.
 * Host-compilable so tests/staging_memcpy_test.cc can exercise it; a host
 * build must define __host__, __device__ and __forceinline__ first. */

#ifndef NCCL_M2N_STAGING_MEMCPY_H_
#define NCCL_M2N_STAGING_MEMCPY_H_

#include <cstddef>
#include <cstdint>

/* Independent loads each thread issues before its stores; ilp=false keeps one load in flight. */
/* A native vector keeps the unrolled 16-byte loads ahead of the stores; the
 * HIP uint4 struct copy lets the compiler interleave them again. nvcc has no
 * vector_size, so it gets an aligned indexable struct. */
#if defined(__CUDACC__) && !defined(__HIP__)
struct alignas(16) StagingVec16 {
  uint32_t w[4];
  __host__ __device__ __forceinline__ uint32_t& operator[](int i) { return w[i]; }
  __host__ __device__ __forceinline__ uint32_t operator[](int i) const { return w[i]; }
};
#else
typedef uint32_t StagingVec16 __attribute__((vector_size(16)));
#endif

#ifndef STAGING_MEMCPY_UNROLL
#define STAGING_MEMCPY_UNROLL 4
#endif

template <typename W>
__host__ __device__ __forceinline__ void staging_copy_words(W* __restrict__ d, const W* __restrict__ s, size_t n,
                                                            size_t T, size_t t, bool ilp) {
  constexpr int U = STAGING_MEMCPY_UNROLL;
  size_t p = t;
  for (; ilp && p + (size_t)(U - 1) * T < n; p += (size_t)U * T) {
    W v[U];
#pragma unroll
    for (int u = 0; u < U; u++) v[u] = s[p + (size_t)u * T];
#pragma unroll
    for (int u = 0; u < U; u++) d[p + (size_t)u * T] = v[u];
  }
  for (; p < n; p += T) d[p] = s[p];
}

__host__ __device__ __forceinline__ uint32_t staging_funnel32(uint32_t lo, uint32_t hi, unsigned shift) {
  return (uint32_t)((((uint64_t)hi << 32) | lo) >> shift);
}

/* Bytes [4 * WS + shift / 8, +16) of the 32-byte pair a:b; shift is 0, 8, 16 or 24. */
template <int WS>
__host__ __device__ __forceinline__ StagingVec16 staging_shift16(StagingVec16 a, StagingVec16 b, unsigned shift) {
  const uint32_t w[8] = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
  StagingVec16 r;
  r[0] = staging_funnel32(w[WS], w[WS + 1], shift);
  r[1] = staging_funnel32(w[WS + 1], w[WS + 2], shift);
  r[2] = staging_funnel32(w[WS + 2], w[WS + 3], shift);
  r[3] = staging_funnel32(w[WS + 3], w[WS + 4], shift);
  return r;
}

/* d[p] is built from aligned granules s[p] and s[p + 1]. */
template <int WS>
__host__ __device__ __forceinline__ void staging_copy_vec16_shifted(StagingVec16* __restrict__ d,
                                                                    const StagingVec16* __restrict__ s, size_t n,
                                                                    unsigned shift, size_t T, size_t t, bool ilp) {
  constexpr int U = STAGING_MEMCPY_UNROLL;
  size_t p = t;
  for (; ilp && p + (size_t)(U - 1) * T < n; p += (size_t)U * T) {
    StagingVec16 lo[U], hi[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      lo[u] = s[p + (size_t)u * T];
      hi[u] = s[p + (size_t)u * T + 1];
    }
#pragma unroll
    for (int u = 0; u < U; u++) d[p + (size_t)u * T] = staging_shift16<WS>(lo[u], hi[u], shift);
  }
  for (; p < n; p += T) d[p] = staging_shift16<WS>(s[p], s[p + 1], shift);
}

// Alignment-aware memcpy: peels a head so dst is 16-byte aligned, then copies
// the body in 16-byte stores.  When src is not 16-byte aligned as well, each
// dst granule is built from two aligned src granules, so the body never falls
// back to narrower copies.  Reads never go past src + nbytes; the shifted body
// starts at the aligned granule holding src, so they may start up to 15 bytes
// before src.  dst and src must not overlap.
__host__ __device__ __forceinline__ void staging_memcpy(char* dst, const char* src, size_t nbytes,
                                                        int warp_group_threads, int thread_in_group, bool ilp = true) {
  const size_t T = (size_t)warp_group_threads;
  const size_t t = (size_t)thread_in_group;
  size_t head = (size_t)((16 - ((uintptr_t)dst & 15)) & 15);
  if (head > nbytes) head = nbytes;
  for (size_t b = t; b < head; b += T) {
    dst[b] = src[b];
  }
  dst += head;
  src += head;
  nbytes -= head;

  size_t n16 = nbytes / 16;
  StagingVec16* d = (StagingVec16*)dst;
  const unsigned k = (unsigned)((uintptr_t)src & 15);
  const StagingVec16* s = (const StagingVec16*)(src - k);
  /* Granule p of the shifted body reads s[p + 1]; keep that inside the source. */
  if (k != 0 && n16 > 0 && 16 * (n16 + 1) > k + nbytes) n16--;
  const unsigned shift = 8u * (k & 3u);
  switch (k >> 2) {
    case 0:
      if (k == 0) {
        staging_copy_words(d, s, n16, T, t, ilp);
      } else {
        staging_copy_vec16_shifted<0>(d, s, n16, shift, T, t, ilp);
      }
      break;
    case 1: staging_copy_vec16_shifted<1>(d, s, n16, shift, T, t, ilp); break;
    case 2: staging_copy_vec16_shifted<2>(d, s, n16, shift, T, t, ilp); break;
    default: staging_copy_vec16_shifted<3>(d, s, n16, shift, T, t, ilp); break;
  }
  for (size_t b = n16 * 16 + t; b < nbytes; b += T) {
    dst[b] = src[b];
  }
}

#endif /* NCCL_M2N_STAGING_MEMCPY_H_ */
