// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Whole-array dataflow, exact input/output aliases, natural alignment and bounded tails.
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

TEST(ArrayLiveness, TransferAndAliasing) {
  for (uint64_t cpu : array_test::levels()) {
    SCOPED_TRACE(rj_internal_cpu_name(cpu));
    for (int sources : {0, 3}) {
      EXPECT_FALSE(rj_internal_array_update_liveness_u64(cpu, nullptr, nullptr, nullptr, nullptr,
                                                         nullptr, sources, 0));
    }
    std::minstd_rand rng;
    for (int words : {1, 3, 4, 34, 35, 36, 65}) {
      SCOPED_TRACE(words);
      for (int sources : {0, 1, 2, 3, 4}) {
        SCOPED_TRACE(sources);
        // Exact aliases and a self-edge must observe the input before publication.
        for (int alias = 0; alias < 5; ++alias) {
          SCOPED_TRACE(alias);
          std::array<std::vector<uint64_t>, 8> arrays;
          for (auto &array : arrays) {
            array.resize(words + 2);
            for (auto &word : array) {
              for (int part = 0; part < 4; ++part) {
                word = (word << 16) | uint64_t(rng() >> 15);
              }
            }
          }
          const int k = alias == 3 ? 0 : 2;
          const int g = alias == 4 ? 1 : 3;
          const std::array<int, 4> indices = {alias == 1 ? 0 : alias == 2 ? 1 : 4, 5, 6, 7};
          const uint64_t *src[4];
          for (int s = 0; s < sources; ++s) {
            src[s] = arrays[indices[s]].data() + 1;
          }
          for (int repeat = 0; repeat < 2; ++repeat) {
            auto expected = arrays;
            bool changed = false;
            for (int i = 1; i <= words; ++i) {
              uint64_t out = 0;
              for (int s = 0; s < sources; ++s) {
                out |= arrays[indices[s]][i];
              }
              const uint64_t in = (out & ~arrays[k][i]) | arrays[g][i];
              changed |= in != arrays[0][i];
              expected[0][i] = in;
              expected[1][i] = out;
            }
            EXPECT_EQ(rj_internal_array_update_liveness_u64(
                          cpu, arrays[0].data() + 1, arrays[1].data() + 1, arrays[k].data() + 1,
                          arrays[g].data() + 1, sources == 0 ? nullptr : src, sources, words),
                      changed);
            // This also checks untouched inputs and the canaries bracketing each array.
            EXPECT_EQ(arrays, expected);
          }
        }
      }
    }
  }
}

TEST(ArrayLiveness, OutOnlyChangesArePublished) {
  for (uint64_t cpu : array_test::levels()) {
    std::array<uint64_t, 35> in{}, out{}, kill, gen{}, source{};
    kill.fill(UINT64_MAX);
    source[0] = 1; // Only an ordinary live-out word changes; the special-register word stays empty.
    const uint64_t *sources[] = {source.data()};
    EXPECT_FALSE(rj_internal_array_update_liveness_u64(cpu, in.data(), out.data(), kill.data(),
                                                       gen.data(), sources, 1, 35));
    EXPECT_EQ(out, source);
    EXPECT_EQ(in, gen);
    gen.back() = 1ULL << 63;
    EXPECT_TRUE(rj_internal_array_update_liveness_u64(cpu, in.data(), out.data(), kill.data(),
                                                      gen.data(), sources, 1, 35));
    EXPECT_EQ(in, gen);
    EXPECT_FALSE(rj_internal_array_update_liveness_u64(cpu, in.data(), out.data(), kill.data(),
                                                       gen.data(), sources, 1, 35));
  }
}

#if defined(__linux__)
TEST(ArrayLiveness, NoAccessBeyondLogicalEnd) {
  const long page = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page, 0);
  std::array<void *, 5> maps;
  for (void *&mapping : maps) {
    mapping = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mapping, MAP_FAILED);
    ASSERT_EQ(mprotect(static_cast<char *>(mapping) + page, page, PROT_NONE), 0);
  }
  for (uint64_t cpu : array_test::levels()) {
    for (int words : {1, 3, 34, 35, 36, 65}) {
      std::array<uint64_t *, 5> arrays;
      for (int j = 0; j < 5; ++j) {
        arrays[j] = reinterpret_cast<uint64_t *>(static_cast<char *>(maps[j]) + page) - words;
        std::fill_n(arrays[j], words, j == 4 ? UINT64_MAX : 0);
      }
      const uint64_t *sources[] = {arrays[4]};
      EXPECT_TRUE(rj_internal_array_update_liveness_u64(cpu, arrays[0], arrays[1], arrays[2],
                                                        arrays[3], sources, 1, words));
      EXPECT_TRUE(std::equal(arrays[0], arrays[0] + words, arrays[4]));
      EXPECT_TRUE(std::equal(arrays[1], arrays[1] + words, arrays[4]));
      EXPECT_FALSE(rj_internal_array_update_liveness_u64(cpu, arrays[0], arrays[1], arrays[2],
                                                         arrays[3], sources, 1, words));
    }
  }
  for (void *mapping : maps) {
    EXPECT_EQ(munmap(mapping, 2 * page), 0);
  }
}
#endif

#if defined(RJ_ARRAY_TEST_WRAP)
namespace {
int calls[3];
}
extern "C" bool __real_rj_array_update_liveness_baseline(uint64_t *, uint64_t *, const uint64_t *,
                                                         const uint64_t *, const uint64_t *const *,
                                                         int, int);
extern "C" bool __wrap_rj_array_update_liveness_baseline(uint64_t *in, uint64_t *out,
                                                         const uint64_t *kill, const uint64_t *gen,
                                                         const uint64_t *const *sources, int n,
                                                         int words) {
  ++calls[0];
  return __real_rj_array_update_liveness_baseline(in, out, kill, gen, sources, n, words);
}
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
extern "C" bool __real_rj_array_update_liveness_x86_64_v3(uint64_t *, uint64_t *, const uint64_t *,
                                                          const uint64_t *, const uint64_t *const *,
                                                          int);
extern "C" bool __wrap_rj_array_update_liveness_x86_64_v3(uint64_t *in, uint64_t *out,
                                                          const uint64_t *kill, const uint64_t *gen,
                                                          const uint64_t *const *sources, int n) {
  ++calls[1];
  return __real_rj_array_update_liveness_x86_64_v3(in, out, kill, gen, sources, n);
}
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
extern "C" bool __real_rj_array_update_liveness_x86_64_v4(uint64_t *, uint64_t *, const uint64_t *,
                                                          const uint64_t *, const uint64_t *const *,
                                                          int);
extern "C" bool __wrap_rj_array_update_liveness_x86_64_v4(uint64_t *in, uint64_t *out,
                                                          const uint64_t *kill, const uint64_t *gen,
                                                          const uint64_t *const *sources, int n) {
  ++calls[2];
  return __real_rj_array_update_liveness_x86_64_v4(in, out, kill, gen, sources, n);
}
#endif
TEST(ArrayLiveness, RequestedBackendsActuallyExecute) {
  for (uint64_t cpu : array_test::levels()) {
    for (int words : {34, 35, 36}) {
      // The generic length also verifies fallback on a host with the SIMD kernel.
      std::array<uint64_t, 36> generic_in{}, generic_out{}, generic_kill{}, generic_gen{};
      calls[0] = calls[1] = calls[2] = 0;
      EXPECT_FALSE(rj_internal_array_update_liveness_u64(cpu, generic_in.data(), generic_out.data(),
                                                         generic_kill.data(), generic_gen.data(),
                                                         nullptr, 0, words));
      int expected = 0;
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
      if (words == 35 && (cpu & RJ_INTERNAL_CPU_LEVEL_MASK) >= RJ_INTERNAL_CPU_X86_64_V3) {
        expected = 1;
      }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
      if (words == 35 && (cpu & RJ_INTERNAL_CPU_LEVEL_MASK) >= RJ_INTERNAL_CPU_X86_64_V4) {
        expected = 2;
      }
#endif
      for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(calls[i], i == expected ? 1 : 0);
      }
    }
  }
}
#endif
