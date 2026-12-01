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

/* Independent loads each thread issues before its stores. */
/* A native vector keeps the unrolled 16-byte loads ahead of the stores; the
 * HIP uint4 struct copy lets the compiler interleave them again. */
typedef uint32_t StagingVec16 __attribute__((vector_size(16)));

#ifndef STAGING_MEMCPY_UNROLL
#define STAGING_MEMCPY_UNROLL 4
#endif

template <typename W>
__host__ __device__ __forceinline__ void staging_copy_words(W* __restrict__ d, const W* __restrict__ s, size_t n,
                                                            size_t T, size_t t) {
  constexpr int U = STAGING_MEMCPY_UNROLL;
  size_t p = t;
  for (; p + (size_t)(U - 1) * T < n; p += (size_t)U * T) {
    W v[U];
#pragma unroll
    for (int u = 0; u < U; u++) v[u] = s[p + (size_t)u * T];
#pragma unroll
    for (int u = 0; u < U; u++) d[p + (size_t)u * T] = v[u];
  }
  for (; p < n; p += T) d[p] = s[p];
}

/* d[p] is built from aligned words s[p] and s[p + 1]; shift is 8, 16 or 24. */
__host__ __device__ __forceinline__ void staging_copy_words_shifted(uint32_t* __restrict__ d,
                                                                   const uint32_t* __restrict__ s, size_t n,
                                                                   unsigned shift, size_t T, size_t t) {
  constexpr int U = STAGING_MEMCPY_UNROLL;
  size_t p = t;
  for (; p + (size_t)(U - 1) * T < n; p += (size_t)U * T) {
    uint32_t lo[U], hi[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      lo[u] = s[p + (size_t)u * T];
      hi[u] = s[p + (size_t)u * T + 1];
    }
#pragma unroll
    for (int u = 0; u < U; u++) d[p + (size_t)u * T] = (lo[u] >> shift) | (hi[u] << (32u - shift));
  }
  for (; p < n; p += T) d[p] = (s[p] >> shift) | (s[p + 1] << (32u - shift));
}

// Alignment-aware memcpy: peels a head so dst is aligned, then copies with the
// widest width the src/dst relative alignment allows.  When src and dst differ
// mod 4, dst words are built from two aligned src words, so the body never
// falls back to byte copies.  Reads may touch the rest of the last aligned
// 4-byte src word, never beyond it.  dst and src must not overlap.
__host__ __device__ __forceinline__ void staging_memcpy(char* dst, const char* src, size_t nbytes,
                                                        int warp_group_threads, int thread_in_group) {
  const size_t T = (size_t)warp_group_threads;
  const size_t t = (size_t)thread_in_group;
  const uintptr_t rel = (uintptr_t)src ^ (uintptr_t)dst;
  const uintptr_t dst_align = ((rel & 0xF) == 0) ? 16 : 4;
  size_t head = (size_t)((dst_align - ((uintptr_t)dst & (dst_align - 1))) & (dst_align - 1));
  if (head > nbytes) head = nbytes;
  for (size_t b = t; b < head; b += T) {
    dst[b] = src[b];
  }
  dst += head;
  src += head;
  nbytes -= head;

  size_t body = 0;
  if ((rel & 0xF) == 0) {
    body = nbytes / 16 * 16;
    staging_copy_words((StagingVec16*)dst, (const StagingVec16*)src, nbytes / 16, T, t);
  } else if ((rel & 0x3) == 0) {
    body = nbytes / 4 * 4;
    staging_copy_words((uint32_t*)dst, (const uint32_t*)src, nbytes / 4, T, t);
  } else {
    body = nbytes / 4 * 4;
    staging_copy_words_shifted((uint32_t*)dst, (const uint32_t*)((uintptr_t)src & ~(uintptr_t)0x3), nbytes / 4,
                               8u * (unsigned)((uintptr_t)src & 0x3), T, t);
  }
  for (size_t b = body + t; b < nbytes; b += T) {
    dst[b] = src[b];
  }
}

#endif /* NCCL_M2N_STAGING_MEMCPY_H_ */
