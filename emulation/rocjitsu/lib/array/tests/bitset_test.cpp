// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Fused scans and aligned-run search across every runnable CPU level.
#include "cpu_levels.h"
#include "rj_array/rj_array.h"
#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <random>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
// Draw high bits of the fully specified engine, independently of distributions.
uint64_t random_word(std::minstd_rand &rng) {
  uint64_t result = 0;
  for (int i = 0; i < 4; ++i) {
    result = (result << 16) | uint64_t(rng() >> 15);
  }
  return result;
}
// A deliberately simple bit-by-bit search serves as the integer reference.
int64_t reference_run(const uint64_t *words, int bits, int start, int length, int alignment) {
  for (int64_t base = (int64_t(start) + alignment - 1) & -int64_t(alignment); base + length <= bits;
       base += alignment) {
    bool free = true;
    for (int i = 0; i < length; ++i) {
      const int bit = static_cast<int>(base) + i;
      if (((words[bit / 64] >> (bit % 64)) & 1) != 0) {
        free = false;
        break;
      }
    }
    if (free) {
      return base;
    }
  }
  return -1;
}
} // namespace

TEST(ArrayBitset, FirstMatchingBit) {
  for (uint64_t cpu : array_test::levels()) {
    SCOPED_TRACE(rj_internal_cpu_name(cpu));
    EXPECT_EQ(rj_internal_array_first_intersection_u64(cpu, nullptr, nullptr, nullptr, 0), -1);
    EXPECT_EQ(rj_internal_array_first_difference_u64(cpu, nullptr, nullptr, 0), -1);
    // Earlier one-sided bits do not intersect. Excluding the first shared bit
    // must reveal the next one, even when later words also intersect.
    std::array<uint64_t, 9> left{}, right{}, excluded{};
    left[0] = 0b1101;
    right[0] = 0b1110;
    excluded[0] = 0b0100;
    left.back() = right.back() = 1;
    EXPECT_EQ(rj_internal_array_first_intersection_u64(cpu, left.data(), right.data(),
                                                       excluded.data(), 9),
              3);
    for (int count : {1, 3, 4, 7, 8, 9, 16, 34, 35, 36, 65}) {
      SCOPED_TRACE(count);
      // A single visible bit walks every lane and tail, after a zero/equal prefix.
      for (int bit = 0; bit < count * 64; ++bit) {
        std::vector<uint64_t> a(count + 2), b(count + 2), excluded(count + 2);
        a[1 + bit / 64] = b[1 + bit / 64] = 1ULL << (bit % 64);
        EXPECT_EQ(rj_internal_array_first_intersection_u64(cpu, a.data() + 1, b.data() + 1, nullptr,
                                                           count),
                  bit);
        EXPECT_EQ(rj_internal_array_first_difference_u64(cpu, a.data() + 1, b.data() + 1, count),
                  -1);
        EXPECT_EQ(
            rj_internal_array_first_difference_u64(cpu, a.data() + 1, excluded.data() + 1, count),
            bit);
        excluded = b;
        EXPECT_EQ(rj_internal_array_first_intersection_u64(cpu, a.data() + 1, b.data() + 1,
                                                           excluded.data() + 1, count),
                  -1);
      }
    }
  }
}

TEST(ArrayBitset, FreeRunMatchesBitReference) {
  for (uint64_t cpu : array_test::levels()) {
    SCOPED_TRACE(rj_internal_cpu_name(cpu));
    EXPECT_EQ(rj_internal_array_find_zero_run_u64(cpu, nullptr, 0, 0, 1, 1), -1);
    std::minstd_rand rng;
    for (int bits : {1, 63, 64, 65, 106, 128, 511, 1024}) {
      SCOPED_TRACE(bits);
      std::vector<uint64_t> words((bits + 63) / 64);
      for (int pattern = 0; pattern < 5; ++pattern) {
        for (auto &word : words) {
          const auto random = random_word(rng);
          word = random;
          if (pattern == 0) {
            word = 0;
          } else if (pattern == 1) {
            word = UINT64_MAX;
          } else if (pattern == 3) {
            const auto second = random_word(rng);
            const auto third = random_word(rng);
            word &= second & third;
          } else if (pattern == 4) {
            word = 0xaaaaaaaaaaaaaaaaULL;
          }
        }
        for (int length : {1, 2, 3, 4, 7, 16, 32, 63, 64, 65, 128, 255}) {
          for (int alignment : {1, 2, 4, 8, 16, 32, 64, 128, 1024}) {
            for (int start : {0, 1, 31, 63, bits / 2, bits, bits + 1}) {
              EXPECT_EQ(rj_internal_array_find_zero_run_u64(cpu, words.data(), bits, start, length,
                                                            alignment),
                        reference_run(words.data(), bits, start, length, alignment))
                  << "length=" << length << " alignment=" << alignment << " start=" << start;
            }
          }
        }
      }
      // A free run straddles every possible start, including word boundaries.
      for (int start = 0; start < bits; ++start) {
        const int length = std::min(67, bits - start);
        std::fill(words.begin(), words.end(), UINT64_MAX);
        for (int i = start; i < start + length; ++i) {
          words[i / 64] &= ~(1ULL << (i % 64));
        }
        EXPECT_EQ(rj_internal_array_find_zero_run_u64(cpu, words.data(), bits, 0, length, 1),
                  start);
      }
    }
  }
}

#if defined(__linux__)
TEST(ArrayBitset, NoPaddingReadsOrWrites) {
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  void *mapping =
      mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  ASSERT_EQ(mprotect(static_cast<char *>(mapping) + page, page, PROT_NONE), 0);
  for (uint64_t cpu : array_test::levels()) {
    for (int count : {1, 3, 4, 7, 8, 9, 34, 35, 36}) {
      auto *words = reinterpret_cast<uint64_t *>(static_cast<char *>(mapping) + page) - count;
      std::fill(words, words + count, UINT64_MAX);
      EXPECT_EQ(rj_internal_array_first_intersection_u64(cpu, words, words, words, count), -1);
      EXPECT_EQ(rj_internal_array_first_difference_u64(cpu, words, words, count), -1);
      EXPECT_EQ(rj_internal_array_find_zero_run_u64(cpu, words, count * 64 - 1, 0, 3, 1), -1);
    }
  }
  EXPECT_EQ(munmap(mapping, 2 * page), 0);
}
#endif

#if defined(RJ_ARRAY_TEST_WRAP)
namespace {
uint64_t selected;
}

#define WITNESS(name, level, params, args)                                                         \
  extern "C" int64_t __real_rj_array_##name params;                                                \
  extern "C" int64_t __wrap_rj_array_##name params {                                               \
    selected = level;                                                                              \
    return __real_rj_array_##name args;                                                            \
  }
#define WRAP_SEARCH(suffix, level)                                                                 \
  WITNESS(first_intersection_##suffix, level,                                                      \
          (const uint64_t *a, const uint64_t *b, const uint64_t *e, int n), (a, b, e, n))          \
  WITNESS(find_zero_run_##suffix, level,                                                           \
          (const uint64_t *a, int n, int start, int length, int alignment),                        \
          (a, n, start, length, alignment))
#define WRAP_DIFFERENCE(suffix, level)                                                             \
  WITNESS(first_difference_##suffix, level, (const uint64_t *a, const uint64_t *b, int n),         \
          (a, b, n))

WRAP_SEARCH(baseline, RJ_INTERNAL_CPU_BASELINE)
WRAP_DIFFERENCE(baseline, RJ_INTERNAL_CPU_BASELINE)
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
WRAP_SEARCH(x86_64_v3, RJ_INTERNAL_CPU_X86_64_V3)
WRAP_DIFFERENCE(x86_64_v3, RJ_INTERNAL_CPU_X86_64_V3)
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
WRAP_SEARCH(x86_64_v4, RJ_INTERNAL_CPU_X86_64_V4)
#endif
#undef WRAP_SEARCH
#undef WRAP_DIFFERENCE
#undef WITNESS

TEST(ArrayBitset, RequestedBackendsActuallyExecute) {
  const std::array<uint64_t, 9> words{3};
  for (uint64_t cpu : array_test::levels()) {
    SCOPED_TRACE(rj_internal_cpu_name(cpu));
    uint64_t difference = RJ_INTERNAL_CPU_BASELINE;
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
    difference = std::min(cpu, RJ_INTERNAL_CPU_X86_64_V3);
#endif
    uint64_t search = difference;
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
    if (cpu >= RJ_INTERNAL_CPU_X86_64_V4) {
      search = RJ_INTERNAL_CPU_X86_64_V4;
    }
#endif
    selected = UINT64_MAX;
    EXPECT_EQ(rj_internal_array_first_intersection_u64(cpu, words.data(), words.data(), nullptr, 9),
              0);
    EXPECT_EQ(selected, search);
    selected = UINT64_MAX;
    EXPECT_EQ(rj_internal_array_find_zero_run_u64(cpu, words.data(), 576, 0, 2, 2), 2);
    EXPECT_EQ(selected, search);
    selected = UINT64_MAX;
    EXPECT_EQ(rj_internal_array_first_difference_u64(cpu, words.data(), words.data(), 9), -1);
    EXPECT_EQ(selected, difference);
  }
}
#endif
