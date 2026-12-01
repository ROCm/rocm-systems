/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

/* Host-only coverage of staging_memcpy: no CUDA/NCCL/GTest dependency. Build
 * directly with
 * c++ -std=c++17 -fsanitize=address -I../src staging_memcpy_test.cc -o /tmp/staging_memcpy_test
 * or use the Make/CMake target staging_memcpy_test. Every thread of the group
 * is run in turn; source buffers end at the last allowed read granule, so an
 * over-read shows up under ASan. */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#define __host__
#define __device__
#define __forceinline__ inline

#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#include "staging_memcpy.h"

/* staging_memcpy may read the rest of the aligned src granule holding its last byte. */
static constexpr size_t kReadGranule = 16;
static constexpr size_t kGuard = 32;

static unsigned char pattern(size_t i) {
  return (unsigned char)(i * 131u + 7u);
}

static bool runCase(int threads, size_t srcOff, size_t dstOff, size_t n, bool ilp) {
  const size_t srcAlloc = (srcOff + n + kReadGranule - 1) / kReadGranule * kReadGranule;
  unsigned char* src = static_cast<unsigned char*>(::operator new(srcAlloc > 0 ? srcAlloc : 1, std::align_val_t(16)));
  for (size_t i = 0; i < srcAlloc; i++) src[i] = pattern(i);

  const size_t dstAlloc = kGuard + dstOff + n + kGuard;
  unsigned char* dst = static_cast<unsigned char*>(::operator new(dstAlloc, std::align_val_t(16)));
  std::memset(dst, 0xA5, dstAlloc);

  char* d = reinterpret_cast<char*>(dst + kGuard + dstOff);
  const char* s = reinterpret_cast<const char*>(src + srcOff);
  for (int t = 0; t < threads; t++) staging_memcpy(d, s, n, threads, t, ilp);

  bool ok = true;
  for (size_t i = 0; i < dstAlloc && ok; i++) {
    const size_t lo = kGuard + dstOff;
    const unsigned char want = (i >= lo && i < lo + n) ? pattern(srcOff + i - lo) : 0xA5;
    if (dst[i] != want) {
      std::fprintf(stderr, "mismatch: threads=%d ilp=%d src_off=%zu dst_off=%zu n=%zu at %zd\n", threads, (int)ilp,
                   srcOff, dstOff, n, (ptrdiff_t)i - (ptrdiff_t)lo);
      ok = false;
    }
  }
  ::operator delete(src, std::align_val_t(16));
  ::operator delete(dst, std::align_val_t(16));
  return ok;
}

int main() {
  const int threadCounts[] = {1, 3, 32, 64, 512};
  const bool ilpModes[] = {true, false};
  const size_t sizes[] = {0, 1, 3, 4, 15, 16, 17, 31, 63, 64, 65, 100, 255, 1000, 4099, 16386, 65541};
  int cases = 0;
  int failures = 0;
  for (int threads : threadCounts) {
    for (size_t srcOff = 0; srcOff < 16; srcOff++) {
      for (size_t dstOff = 0; dstOff < 16; dstOff++) {
        for (size_t n : sizes) {
          for (bool ilp : ilpModes) {
            cases++;
            if (!runCase(threads, srcOff, dstOff, n, ilp)) failures++;
          }
        }
      }
    }
  }
  std::printf("staging_memcpy_test: %d cases, %d failures\n", cases, failures);
  return failures == 0 ? 0 : 1;
}
