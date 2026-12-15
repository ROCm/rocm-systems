// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Raw words, selected elements/bits and bounded accesses across every runnable tier.
#include "cpu_levels.h"
#include "rj_array/rj_array.h"
#include <array>
#include <gtest/gtest.h>
#include <random>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

TEST(Transport, WordsMasksAndAliasing) {
  for (uint64_t cpu : array_test::levels()) {
    std::minstd_rand rng;
    SCOPED_TRACE(rj_internal_cpu_name(cpu));
    rj_internal_array_copy_u32(cpu, nullptr, nullptr, 0, UINT32_MAX);
    rj_internal_array_copy_masked_u32(cpu, nullptr, nullptr, 0, UINT64_MAX, UINT32_MAX);
    for (int count = 0; count <= 70; ++count) {
      SCOPED_TRACE(count);
      std::vector<uint32_t> source(count + 2), initial(count + 2);
      for (int i = 0; i < count + 2; ++i) {
        const uint32_t high = uint32_t(rng()) >> 15;
        const uint32_t low = uint32_t(rng()) >> 15;
        source[i] = (high << 16) | low;
        initial[i] = ~source[i];
      }
      for (uint32_t bits : {UINT32_MAX, 0x00ff00ffU, 0U}) {
        auto output = initial, expected = initial;
        for (int i = 1; i <= count; ++i) {
          expected[i] = source[i] & bits;
        }
        rj_internal_array_copy_u32(cpu, output.data() + 1, source.data() + 1, count, bits);
        EXPECT_EQ(output, expected);
        auto alias = source;
        rj_internal_array_copy_u32(cpu, alias.data() + 1, alias.data() + 1, count, bits);
        for (int i = 1; i <= count; ++i) {
          EXPECT_EQ(alias[i], source[i] & bits);
        }
        EXPECT_EQ(alias.front(), source.front());
        EXPECT_EQ(alias.back(), source.back());
        if (count > 64) {
          continue;
        }
        const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
        const uint64_t last = count ? uint64_t{1} << (count - 1) : 0;
        for (uint64_t selected :
             {uint64_t{0}, full, full >> 1, last, uint64_t{0x5555555555555555ULL} & full}) {
          output = expected = initial;
          for (int i = 0; i < count; ++i) {
            if ((selected >> i) & 1) {
              expected[i + 1] = (initial[i + 1] & ~bits) | (source[i + 1] & bits);
            }
          }
          // High bits are deliberately set: they must not select an out-of-range element.
          rj_internal_array_copy_masked_u32(cpu, output.data() + 1, source.data() + 1, count,
                                            selected | ~full, bits);
          EXPECT_EQ(output, expected);
          alias = source;
          rj_internal_array_copy_masked_u32(cpu, alias.data() + 1, alias.data() + 1, count,
                                            selected | ~full, bits);
          EXPECT_EQ(alias, source);
          if (count == 32 || count == 64) {
            for (int source_offset : {0, 1}) {
              const int destination_offset = 1 - source_offset;
              auto overlap = source, ordered = source;
              for (int i = 0; i < count; ++i) {
                if ((selected >> i) & 1) {
                  auto &word = ordered[i + destination_offset];
                  word = (word & ~bits) | (ordered[i + source_offset] & bits);
                }
              }
              rj_internal_array_copy_masked_u32(cpu, overlap.data() + destination_offset,
                                                overlap.data() + source_offset, count, selected,
                                                bits);
              EXPECT_EQ(overlap, ordered);
            }
          }
        }
      }
    }
    // Float encodings are raw words here, including signaling NaNs and signed zero.
    const std::array<uint32_t, 8> encodings{0,           0x80000000U, 1,           0x7f800000U,
                                            0xff800000U, 0x7f800001U, 0x7fc12345U, 0xffffffffU};
    std::array<uint32_t, 8> output;
    rj_internal_array_copy_u32(cpu, output.data(), encodings.data(), output.size(), UINT32_MAX);
    EXPECT_EQ(output, encodings);
  }
}

#if defined(__linux__)
TEST(Transport, BoundsAndInactiveElements) {
  const long page = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page, 0);
  void *mapping =
      mmap(nullptr, page * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  auto *bytes = static_cast<char *>(mapping);
  ASSERT_EQ(mprotect(bytes + page, page, PROT_NONE), 0);
  ASSERT_EQ(mprotect(bytes + page * 3, page, PROT_NONE), 0);
  for (uint64_t cpu : array_test::levels()) {
    for (int count : {1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65}) {
      auto *source = reinterpret_cast<uint32_t *>(bytes + page) - count;
      auto *output = reinterpret_cast<uint32_t *>(bytes + page * 3) - count;
      for (int i = 0; i < count; ++i) {
        source[i] = 0xabcdef01U;
        output[i] = 0x12345678U;
      }
      rj_internal_array_copy_u32(cpu, output, source, count, UINT32_MAX);
      for (int i = 0; i < count; ++i) {
        EXPECT_EQ(output[i], source[i]);
      }
      if (count <= 64) {
        rj_internal_array_copy_masked_u32(cpu, output, source, count, UINT64_MAX, 0x00ff00ffU);
      }
    }
    // Only the last lane is readable. A SIMD load of inactive lower lanes would fault.
    auto *last = reinterpret_cast<uint32_t *>(bytes + 2 * page);
    *last = 0xabcdef01U;
    uint32_t destination[64]{};
    rj_internal_array_copy_masked_u32(cpu, destination, last - 63, 64, uint64_t{1} << 63,
                                      UINT32_MAX);
    EXPECT_EQ(destination[63], *last);
    EXPECT_EQ(destination[62], 0u);
    // All but the first element are inaccessible, not just unwritable.
    auto *source = reinterpret_cast<uint32_t *>(bytes + page) - 1;
    auto *output = reinterpret_cast<uint32_t *>(bytes + page * 3) - 1;
    for (uint32_t bits : {UINT32_MAX, 0x00ff00ffU}) {
      *source = 0xabcdef01U;
      *output = 0x12345678U;
      rj_internal_array_copy_masked_u32(cpu, output, source, 64, 1, bits);
      EXPECT_EQ(*output, (0x12345678U & ~bits) | (0xabcdef01U & bits));
    }
  }
  EXPECT_EQ(munmap(mapping, page * 4), 0);
}
#endif

#if defined(RJ_ARRAY_TEST_WRAP)
namespace {
int calls[2][3];
}
extern "C" void __real_rj_array_copy_u32_baseline(uint32_t *d, const uint32_t *s, int n,
                                                  uint32_t bits);
extern "C" void __wrap_rj_array_copy_u32_baseline(uint32_t *d, const uint32_t *s, int n,
                                                  uint32_t bits) {
  ++calls[0][0];
  __real_rj_array_copy_u32_baseline(d, s, n, bits);
}
extern "C" void __real_rj_array_copy_masked_u32_baseline(uint32_t *d, const uint32_t *s, int n,
                                                         uint64_t mask, uint32_t bits);
extern "C" void __wrap_rj_array_copy_masked_u32_baseline(uint32_t *d, const uint32_t *s, int n,
                                                         uint64_t mask, uint32_t bits) {
  ++calls[1][0];
  __real_rj_array_copy_masked_u32_baseline(d, s, n, mask, bits);
}
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
extern "C" void __real_rj_array_copy_u32_x86_64_v3(uint32_t *d, const uint32_t *s, int n,
                                                   uint32_t bits);
extern "C" void __wrap_rj_array_copy_u32_x86_64_v3(uint32_t *d, const uint32_t *s, int n,
                                                   uint32_t bits) {
  ++calls[0][1];
  __real_rj_array_copy_u32_x86_64_v3(d, s, n, bits);
}
extern "C" void __real_rj_array_copy_masked_u32_x86_64_v3(uint32_t *d, const uint32_t *s, int n,
                                                          uint64_t mask, uint32_t bits);
extern "C" void __wrap_rj_array_copy_masked_u32_x86_64_v3(uint32_t *d, const uint32_t *s, int n,
                                                          uint64_t mask, uint32_t bits) {
  ++calls[1][1];
  __real_rj_array_copy_masked_u32_x86_64_v3(d, s, n, mask, bits);
}
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
extern "C" void __real_rj_array_copy_u32_x86_64_v4(uint32_t *d, const uint32_t *s, int n,
                                                   uint32_t bits);
extern "C" void __wrap_rj_array_copy_u32_x86_64_v4(uint32_t *d, const uint32_t *s, int n,
                                                   uint32_t bits) {
  ++calls[0][2];
  __real_rj_array_copy_u32_x86_64_v4(d, s, n, bits);
}
extern "C" void __real_rj_array_copy_masked_u32_x86_64_v4(uint32_t *d, const uint32_t *s, int n,
                                                          uint64_t mask, uint32_t bits);
extern "C" void __wrap_rj_array_copy_masked_u32_x86_64_v4(uint32_t *d, const uint32_t *s, int n,
                                                          uint64_t mask, uint32_t bits) {
  ++calls[1][2];
  __real_rj_array_copy_masked_u32_x86_64_v4(d, s, n, mask, bits);
}
#endif
TEST(Transport, RequestedBackendsActuallyExecute) {
  uint32_t source[32]{}, output[32]{};
  for (uint64_t cpu : array_test::levels()) {
    for (auto &op : calls) {
      for (int &n : op) {
        n = 0;
      }
    }
    rj_internal_array_copy_u32(cpu, output, source, 32, UINT32_MAX);
    rj_internal_array_copy_masked_u32(cpu, output, source, 32, 0x55555555U, 0xff00ff00U);
    int expected = 0;
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
    if (cpu >= RJ_INTERNAL_CPU_X86_64_V3) {
      expected = 1;
    }
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
    if (cpu >= RJ_INTERNAL_CPU_X86_64_V4) {
      expected = 2;
    }
#endif
    for (int op = 0; op < 2; ++op) {
      for (int tier = 0; tier < 3; ++tier) {
        EXPECT_EQ(calls[op][tier], tier == expected);
      }
    }
  }
}
#endif
