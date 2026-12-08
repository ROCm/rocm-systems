// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Exact stride prefixes across every runnable backend, including bounded tails.
#include "rj_array/rj_array.h"
#include <gtest/gtest.h>
#include <random>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
// Query once; explicitly enumerate tiers rather than iterating over flag words.
const std::vector<uint64_t> &levels() {
  static const auto result = [] {
    const uint64_t host = rj_cpu_init_flags() & RJ_CPU_LEVEL_MASK;
    std::vector<uint64_t> result{RJ_CPU_BASELINE};
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
    if (host >= RJ_CPU_X86_64_V3) {
      result.push_back(RJ_CPU_X86_64_V3);
    }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
    if (host >= RJ_CPU_X86_64_V4) {
      result.push_back(RJ_CPU_X86_64_V4);
    }
#endif
    (void)host;
    return result;
  }();
  return result;
}
} // namespace

TEST(Stride, ProgressionsMismatchesAndOverflow) {
  for (uint64_t cpu : levels()) {
    std::minstd_rand rng;
    SCOPED_TRACE(rj_cpu_name(cpu));
    EXPECT_EQ(rj_array_strided_prefix_u64(cpu, nullptr, 0, 1), 0);
    for (int count = 1; count <= 70; ++count) {
      SCOPED_TRACE(count);
      for (uint32_t stride : {1U, 4U, UINT32_MAX}) {
        std::vector<uint64_t> storage(count + 1);
        // One-word offset deliberately avoids imposing vector alignment.
        uint64_t *values = storage.data() + 1;
        uint64_t base = uint64_t(rng()) << 16;
        for (int i = 0; i < count; ++i) {
          values[i] = base + uint64_t(i) * stride;
        }
        EXPECT_EQ(rj_array_strided_prefix_u64(cpu, values, count, stride), count);
        if (count > 1) {
          for (int i = 0; i < count; ++i) {
            for (uint64_t bit : {UINT64_C(1), UINT64_C(1) << 32, UINT64_C(1) << 63}) {
              values[i] ^= bit;
              EXPECT_EQ(rj_array_strided_prefix_u64(cpu, values, count, stride), i == 0 ? 1 : i)
                  << i;
              values[i] ^= bit;
            }
          }
        }
        const uint64_t extent = uint64_t(count - 1) * stride;
        base = UINT64_MAX - extent;
        for (int i = 0; i < count; ++i) {
          values[i] = base + uint64_t(i) * stride;
        }
        EXPECT_EQ(rj_array_strided_prefix_u64(cpu, values, count, stride), count);
        if (count > 1) {
          for (int i = 0; i < count; ++i) {
            values[i] += 1;
          }
          EXPECT_EQ(rj_array_strided_prefix_u64(cpu, values, count, stride), count - 1);
        }
      }
    }
  }
}

#if defined(__linux__)
TEST(Stride, NoReadBeyondLogicalEnd) {
  const long page = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page, 0);
  void *mapping =
      mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  ASSERT_EQ(mprotect(static_cast<char *>(mapping) + page, page, PROT_NONE), 0);
  for (uint64_t cpu : levels()) {
    for (int count : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65}) {
      uint64_t *values = reinterpret_cast<uint64_t *>(static_cast<char *>(mapping) + page) - count;
      for (int i = 0; i < count; ++i) {
        values[i] = 0x12340000ULL + i * 16;
      }
      EXPECT_EQ(rj_array_strided_prefix_u64(cpu, values, count, 16), count) << count;
    }
  }
  EXPECT_EQ(munmap(mapping, page * 2), 0);
}
#endif

#if defined(RJ_ARRAY_TEST_WRAP)
namespace {
int calls[3];
}
extern "C" int __real_rj_array_stride_baseline(const uint64_t *, int, uint32_t);
extern "C" int __wrap_rj_array_stride_baseline(const uint64_t *p, int n, uint32_t s) {
  ++calls[0];
  return __real_rj_array_stride_baseline(p, n, s);
}
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
extern "C" int __real_rj_array_stride_x86_64_v3(const uint64_t *, int, uint32_t);
extern "C" int __wrap_rj_array_stride_x86_64_v3(const uint64_t *p, int n, uint32_t s) {
  ++calls[1];
  return __real_rj_array_stride_x86_64_v3(p, n, s);
}
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
extern "C" int __real_rj_array_stride_x86_64_v4(const uint64_t *, int, uint32_t);
extern "C" int __wrap_rj_array_stride_x86_64_v4(const uint64_t *p, int n, uint32_t s) {
  ++calls[2];
  return __real_rj_array_stride_x86_64_v4(p, n, s);
}
#endif
TEST(Stride, RequestedBackendsActuallyExecute) {
  uint64_t values[32];
  for (int i = 0; i < 32; ++i) {
    values[i] = uint64_t(i) * 4;
  }
  for (uint64_t cpu : levels()) {
    calls[0] = calls[1] = calls[2] = 0;
    EXPECT_EQ(rj_array_strided_prefix_u64(cpu, values, 32, 4), 32);
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(calls[i], uint64_t(i) == cpu ? 1 : 0);
    }
  }
  if ((rj_cpu_init_flags() & RJ_CPU_LEVEL_MASK) >= RJ_CPU_X86_64_ZEN4) {
    calls[0] = calls[1] = calls[2] = 0;
    EXPECT_EQ(rj_array_strided_prefix_u64(RJ_CPU_X86_64_ZEN4, values, 32, 4), 32);
    // There is deliberately one AVX-512 implementation, reused by higher tiers.
    EXPECT_EQ(calls[levels().back()], 1);
  }
}
#endif
