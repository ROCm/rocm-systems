// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Word-array population count across each runnable backend and bounded tail.
#include "cpu_levels.h"
#include "rj_array/rj_array.h"
#include <algorithm>
#include <bit>
#include <gtest/gtest.h>
#include <random>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

TEST(Count, ValuesAndTails) {
  for (uint64_t cpu : array_test::levels()) {
    std::minstd_rand rng;
    SCOPED_TRACE(rj_internal_cpu_name(cpu));
    EXPECT_EQ(rj_internal_array_count_bits_u64(cpu, nullptr, 0), 0);
    for (int n = 1; n <= 70; ++n) {
      SCOPED_TRACE(n);
      std::vector<uint64_t> words(n + 1);
      uint64_t expected = 0;
      for (int i = 1; i <= n; ++i) {
        // Sequence the draws and retain their upper bits across both compilers.
        for (int part = 0; part < 4; ++part) {
          words[i] = (words[i] << 16) | uint64_t(rng() >> 15);
        }
        expected += std::popcount(words[i]);
      }
      // Offset by one word: only natural alignment is promised.
      EXPECT_EQ(rj_internal_array_count_bits_u64(cpu, words.data() + 1, n), expected);
      std::fill(words.begin(), words.end(), UINT64_MAX);
      EXPECT_EQ(rj_internal_array_count_bits_u64(cpu, words.data() + 1, n), uint64_t(n) * 64);
      std::fill(words.begin(), words.end(), 0);
      EXPECT_EQ(rj_internal_array_count_bits_u64(cpu, words.data() + 1, n), 0);
      for (int i = 1; i <= n; ++i) {
        words[i] = uint64_t{1} << (i % 64);
        EXPECT_EQ(rj_internal_array_count_bits_u64(cpu, words.data() + 1, n), 1);
        words[i] = 0;
      }
    }
  }
}

#if defined(__linux__)
TEST(Count, NoReadBeyondLogicalEnd) {
  const long page = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page, 0);
  void *mapping =
      mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  ASSERT_EQ(mprotect(static_cast<char *>(mapping) + page, page, PROT_NONE), 0);
  for (uint64_t cpu : array_test::levels()) {
    for (int n : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 34, 35, 36, 63, 64, 65}) {
      auto *a = reinterpret_cast<uint64_t *>(static_cast<char *>(mapping) + page) - n;
      for (int i = 0; i < n; ++i) {
        a[i] = UINT64_MAX;
      }
      EXPECT_EQ(rj_internal_array_count_bits_u64(cpu, a, n), uint64_t(n) * 64);
    }
  }
  EXPECT_EQ(munmap(mapping, page * 2), 0);
}
#endif

#if defined(RJ_ARRAY_TEST_WRAP)
namespace {
int calls[4];
}
extern "C" uint64_t __real_rj_array_count_bits_baseline(const uint64_t *, int);
extern "C" uint64_t __wrap_rj_array_count_bits_baseline(const uint64_t *a, int n) {
  ++calls[0];
  return __real_rj_array_count_bits_baseline(a, n);
}
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
extern "C" uint64_t __real_rj_array_count_bits_x86_64_v3(const uint64_t *, int);
extern "C" uint64_t __wrap_rj_array_count_bits_x86_64_v3(const uint64_t *a, int n) {
  ++calls[1];
  return __real_rj_array_count_bits_x86_64_v3(a, n);
}
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_ZEN4)
extern "C" uint64_t __real_rj_array_count_bits_x86_64_zen4(const uint64_t *, int);
extern "C" uint64_t __wrap_rj_array_count_bits_x86_64_zen4(const uint64_t *a, int n) {
  ++calls[3];
  return __real_rj_array_count_bits_x86_64_zen4(a, n);
}
#endif
TEST(Count, RequestedBackendsActuallyExecute) {
  const uint64_t words[34]{};
  for (uint64_t cpu : array_test::levels()) {
    for (int &n : calls) {
      n = 0;
    }
    EXPECT_EQ(rj_internal_array_count_bits_u64(cpu, words, 34), 0);
    uint64_t expected = RJ_INTERNAL_CPU_BASELINE;
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
    if (cpu >= RJ_INTERNAL_CPU_X86_64_V3) {
      expected = RJ_INTERNAL_CPU_X86_64_V3;
    }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_ZEN4)
    if (cpu >= RJ_INTERNAL_CPU_X86_64_ZEN4) {
      expected = RJ_INTERNAL_CPU_X86_64_ZEN4;
    }
#endif
    for (int tier = 0; tier < 4; ++tier) {
      EXPECT_EQ(calls[tier], expected == uint64_t(tier));
    }
  }
}
#endif
