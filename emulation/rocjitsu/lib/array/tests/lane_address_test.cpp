// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Per-lane address arithmetic, window filtering, guard-page bounds and dispatch witnesses.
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

namespace {

uint32_t interesting_u32(std::mt19937_64 &rng) {
  switch (rng() % 5) {
  case 0:
    return UINT32_MAX - static_cast<uint32_t>(rng() % 64);
  case 1:
    return static_cast<uint32_t>(rng() % 4096);
  case 2:
    return 0x7FFFFFFFU + static_cast<uint32_t>(rng() % 3) - 1;
  case 3:
    return 0x80000000U + static_cast<uint32_t>(rng() % 64);
  default:
    return static_cast<uint32_t>(rng());
  }
}

uint64_t interesting_u64(std::mt19937_64 &rng) {
  switch (rng() % 4) {
  case 0:
    return UINT64_MAX - (rng() % 4096);
  case 1:
    return 0x7FFF00000000ULL + (rng() % (uint64_t{1} << 33));
  case 2:
    return rng() % 64;
  default:
    return rng();
  }
}

} // namespace

TEST(LaneAddress, DifferentialAcrossCpuLevels) {
  for (uint64_t cpu : array_test::levels()) {
    std::mt19937_64 rng(42);
    SCOPED_TRACE(rj_internal_cpu_name(cpu));

    // Zero count or zero effective mask permits null pointers and does nothing.
    rj_internal_array_lane_addresses_u32(cpu, nullptr, nullptr, 0, UINT64_MAX, 0x1234ULL);
    rj_internal_array_lane_addresses_s32(cpu, nullptr, nullptr, 0, UINT64_MAX, 0x1234ULL, 4);
    rj_internal_array_lane_addresses_u64(cpu, nullptr, nullptr, nullptr, 0, UINT64_MAX, 0x1234ULL);
    EXPECT_EQ(rj_internal_array_lanes_in_window_u64(cpu, nullptr, 0, UINT64_MAX, UINT64_MAX, 0),
              0ULL);

    rj_internal_array_lane_addresses_u32(cpu, nullptr, nullptr, 32, 0, 0x1234ULL);
    rj_internal_array_lane_addresses_s32(cpu, nullptr, nullptr, 32, 0, 0x1234ULL, 4);
    rj_internal_array_lane_addresses_u64(cpu, nullptr, nullptr, nullptr, 32, 0, 0x1234ULL);
    EXPECT_EQ(rj_internal_array_lanes_in_window_u64(cpu, nullptr, 32, 0, UINT64_MAX, 0), 0ULL);

    // Mask bits exclusively >= count clip to zero effective mask.
    const uint64_t high_only = 0xFFFFFFFF00000000ULL;
    rj_internal_array_lane_addresses_u32(cpu, nullptr, nullptr, 32, high_only, 0x1234ULL);
    rj_internal_array_lane_addresses_s32(cpu, nullptr, nullptr, 32, high_only, 0x1234ULL, 4);
    rj_internal_array_lane_addresses_u64(cpu, nullptr, nullptr, nullptr, 32, high_only, 0x1234ULL);
    EXPECT_EQ(rj_internal_array_lanes_in_window_u64(cpu, nullptr, 32, high_only, UINT64_MAX, 0),
              0ULL);

    for (int count = 0; count <= 64; ++count) {
      SCOPED_TRACE(count);
      std::vector<uint32_t> lo(count + 2), hi(count + 2);
      std::vector<uint64_t> initial(count + 2);
      for (int i = 0; i < count + 2; ++i) {
        lo[i] = interesting_u32(rng);
        hi[i] = interesting_u32(rng);
        initial[i] = 0xA5A5A5A5A5A5A5A5ULL ^ (uint64_t(i) * 0x0101010101010101ULL);
      }

      const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
      const uint64_t last = count ? uint64_t{1} << (count - 1) : 0;
      const std::array<uint64_t, 9> masks{
          uint64_t{0},
          full,
          full >> 1,
          uint64_t{1} & full,
          last,
          0x5555555555555555ULL & full,
          0xAAAAAAAAAAAAAAAAULL & full,
          0xFFFFFFFF00000000ULL & full,
          rng() & full,
      };

      for (uint64_t selected : masks) {
        // Deliberately set out-of-range mask bits to ensure they are ignored.
        const uint64_t raw_mask = selected | ~full;
        const uint64_t bias = interesting_u64(rng);

        // u32
        {
          auto output = initial;
          auto expected = initial;
          for (int i = 0; i < count; ++i) {
            if ((selected >> i) & 1) {
              expected[i + 1] = bias + lo[i + 1];
            }
          }
          rj_internal_array_lane_addresses_u32(cpu, output.data() + 1, lo.data() + 1, count,
                                               raw_mask, bias);
          EXPECT_EQ(output, expected);
        }

        // s32 across unit, zero, power-of-two, non-power-of-two, and max scales
        for (uint32_t scale : {0U, 1U, 4U, 12U, uint32_t{INT32_MAX}}) {
          auto output = initial;
          auto expected = initial;
          for (int i = 0; i < count; ++i) {
            if ((selected >> i) & 1) {
              const int64_t off = static_cast<int64_t>(static_cast<int32_t>(lo[i + 1])) *
                                  static_cast<int64_t>(scale);
              expected[i + 1] = bias + static_cast<uint64_t>(off);
            }
          }
          rj_internal_array_lane_addresses_s32(cpu, output.data() + 1, lo.data() + 1, count,
                                               raw_mask, bias, scale);
          EXPECT_EQ(output, expected);
        }

        // u64 (disjoint lo/hi and aliased lo==hi)
        {
          auto output = initial;
          auto expected = initial;
          for (int i = 0; i < count; ++i) {
            if ((selected >> i) & 1) {
              expected[i + 1] = bias + ((uint64_t{hi[i + 1]} << 32) | lo[i + 1]);
            }
          }
          rj_internal_array_lane_addresses_u64(cpu, output.data() + 1, lo.data() + 1, hi.data() + 1,
                                               count, raw_mask, bias);
          EXPECT_EQ(output, expected);

          auto aliased_out = initial;
          auto aliased_exp = initial;
          for (int i = 0; i < count; ++i) {
            if ((selected >> i) & 1) {
              aliased_exp[i + 1] = bias + ((uint64_t{lo[i + 1]} << 32) | lo[i + 1]);
            }
          }
          rj_internal_array_lane_addresses_u64(cpu, aliased_out.data() + 1, lo.data() + 1,
                                               lo.data() + 1, count, raw_mask, bias);
          EXPECT_EQ(aliased_out, aliased_exp);
        }

        // lanes_in_window_u64 with exact boundary and wraparound cases
        std::vector<uint64_t> addrs(count + 2);
        const uint64_t base = count > 0 && (rng() % 3 == 0)
                                  ? UINT64_MAX - 1024ULL
                                  : (interesting_u64(rng) & ~uint64_t{0xFFFFFFFFULL});
        for (int i = 0; i < count + 2; ++i) {
          switch (i % 6) {
          case 0:
            addrs[i] = base; // lower boundary (inside)
            break;
          case 1:
            addrs[i] = base + 0xFFFFFFFFULL; // upper boundary (inside)
            break;
          case 2:
            addrs[i] = base + 0x100000000ULL; // one past upper boundary (outside)
            break;
          case 3:
            addrs[i] = base - 1ULL; // one below base (wraps, outside)
            break;
          case 4:
            addrs[i] = (base + (rng() & 0xFFFFFFFFULL)) | (uint64_t{rng() % 64} << 51);
            break;
          default:
            addrs[i] = interesting_u64(rng);
            break;
          }
        }
        for (uint64_t keep : {UINT64_MAX, ~(uint64_t{63} << 51)}) {
          uint64_t expected_hits = 0;
          for (int i = 0; i < count; ++i) {
            if (((selected >> i) & 1) && (((addrs[i + 1] & keep) - base) >> 32) == 0) {
              expected_hits |= uint64_t{1} << i;
            }
          }
          EXPECT_EQ(rj_internal_array_lanes_in_window_u64(cpu, addrs.data() + 1, count, raw_mask,
                                                          keep, base),
                    expected_hits);
        }
      }
    }
  }
}

#if defined(__linux__)
TEST(LaneAddress, BoundsAndInactiveElements) {
  const long page = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page, 0);
  void *mapping =
      mmap(nullptr, page * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  auto *bytes = static_cast<char *>(mapping);
  ASSERT_EQ(mprotect(bytes + page, page, PROT_NONE), 0);
  ASSERT_EQ(mprotect(bytes + page * 3, page, PROT_NONE), 0);

  for (uint64_t cpu : array_test::levels()) {
    SCOPED_TRACE(rj_internal_cpu_name(cpu));
    // Dense accesses ending right at a PROT_NONE guard page.
    for (int count : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64}) {
      auto *lo = reinterpret_cast<uint32_t *>(bytes + page) - count;
      auto *hi = reinterpret_cast<uint32_t *>(bytes + page) - count;
      auto *out = reinterpret_cast<uint64_t *>(bytes + page * 3) - count;
      for (int i = 0; i < count; ++i) {
        lo[i] = 0x80000000U + static_cast<uint32_t>(i);
        out[i] = 0xDEADBEEFDEADBEEFULL;
      }
      const uint64_t bias = 0x1000000000ULL;
      rj_internal_array_lane_addresses_u32(cpu, out, lo, count, UINT64_MAX, bias);
      for (int i = 0; i < count; ++i) {
        EXPECT_EQ(out[i], bias + lo[i]);
      }

      for (uint32_t scale : {1U, 4U}) {
        rj_internal_array_lane_addresses_s32(cpu, out, lo, count, UINT64_MAX, bias, scale);
        for (int i = 0; i < count; ++i) {
          const int64_t off =
              static_cast<int64_t>(static_cast<int32_t>(lo[i])) * static_cast<int64_t>(scale);
          EXPECT_EQ(out[i], bias + static_cast<uint64_t>(off));
        }
      }

      rj_internal_array_lane_addresses_u64(cpu, out, lo, hi, count, UINT64_MAX, bias);
      for (int i = 0; i < count; ++i) {
        EXPECT_EQ(out[i], bias + ((uint64_t{hi[i]} << 32) | lo[i]));
      }

      const uint64_t base = out[0] & ~uint64_t{0xFFFFFFFFULL};
      const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
      for (uint64_t keep : {UINT64_MAX, ~(uint64_t{63} << 51)}) {
        uint64_t expected_hits = 0;
        for (int i = 0; i < count; ++i) {
          if ((((out[i] & keep) - base) >> 32) == 0) {
            expected_hits |= uint64_t{1} << i;
          }
        }
        EXPECT_EQ(rj_internal_array_lanes_in_window_u64(cpu, out, count, UINT64_MAX, keep, base),
                  expected_hits & full);
      }
    }

    // Only the last lane (index 63) is mapped. Accessing lower lanes would fault.
    auto *last_u32 = reinterpret_cast<uint32_t *>(bytes + 2 * page);
    auto *last_u64 = reinterpret_cast<uint64_t *>(bytes + 2 * page + 64);
    *last_u32 = 0xFFFFFFFCU; // -4 as signed int32
    *last_u64 = 0x5555555555555555ULL;
    const uint64_t bit63 = uint64_t{1} << 63;

    rj_internal_array_lane_addresses_u32(cpu, last_u64 - 63, last_u32 - 63, 64, bit63, 0x100ULL);
    EXPECT_EQ(*last_u64, 0x100ULL + *last_u32);

    rj_internal_array_lane_addresses_s32(cpu, last_u64 - 63, last_u32 - 63, 64, bit63, 0x100ULL, 4);
    EXPECT_EQ(*last_u64, 0x100ULL - 16ULL);

    rj_internal_array_lane_addresses_u64(cpu, last_u64 - 63, last_u32 - 63, last_u32 - 63, 64,
                                         bit63, 0x100ULL);
    EXPECT_EQ(*last_u64, 0x100ULL + ((uint64_t{*last_u32} << 32) | *last_u32));

    *last_u64 = 0x200000001234ULL;
    EXPECT_EQ(rj_internal_array_lanes_in_window_u64(cpu, last_u64 - 63, 64, bit63, UINT64_MAX,
                                                    0x200000000000ULL),
              bit63);

    // Only the first lane (index 0) is mapped; lanes 1..63 lie in PROT_NONE.
    auto *first_u32 = reinterpret_cast<uint32_t *>(bytes + page) - 1;
    auto *first_u64 = reinterpret_cast<uint64_t *>(bytes + page * 3) - 1;
    *first_u32 = 0xFFFFFFF0U; // -16 as signed int32
    *first_u64 = 0xCAFEBABECAFEBABEULL;

    rj_internal_array_lane_addresses_u32(cpu, first_u64, first_u32, 64, 1, 0x200ULL);
    EXPECT_EQ(*first_u64, 0x200ULL + *first_u32);

    rj_internal_array_lane_addresses_s32(cpu, first_u64, first_u32, 64, 1, 0x200ULL, 1);
    EXPECT_EQ(*first_u64, 0x200ULL - 16ULL);

    rj_internal_array_lane_addresses_u64(cpu, first_u64, first_u32, first_u32, 64, 1, 0x200ULL);
    EXPECT_EQ(*first_u64, 0x200ULL + ((uint64_t{*first_u32} << 32) | *first_u32));

    *first_u64 = 0x300000000040ULL;
    EXPECT_EQ(rj_internal_array_lanes_in_window_u64(cpu, first_u64, 64, 1, ~(uint64_t{63} << 51),
                                                    0x300000000000ULL),
              1ULL);

    // Only the first two lanes (indices 0 and 1) are mapped; lanes 2..63 lie in PROT_NONE.
    // This bypasses single-lane shortcuts and catches any unmasked multi-lane read.
    auto *two_u32 = reinterpret_cast<uint32_t *>(bytes + page) - 2;
    auto *two_u64 = reinterpret_cast<uint64_t *>(bytes + page * 3) - 2;
    two_u32[0] = 0xFFFFFFF0U; // -16 as signed int32
    two_u32[1] = 0x00000024U; // +36 as signed int32
    two_u64[0] = 0xCAFEBABECAFEBABEULL;
    two_u64[1] = 0xDEADBEEFDEADBEEFULL;

    rj_internal_array_lane_addresses_u32(cpu, two_u64, two_u32, 64, 3, 0x200ULL);
    EXPECT_EQ(two_u64[0], 0x200ULL + two_u32[0]);
    EXPECT_EQ(two_u64[1], 0x200ULL + two_u32[1]);

    rj_internal_array_lane_addresses_s32(cpu, two_u64, two_u32, 64, 3, 0x200ULL, 4);
    EXPECT_EQ(two_u64[0], 0x200ULL - 64ULL);
    EXPECT_EQ(two_u64[1], 0x200ULL + 144ULL);

    rj_internal_array_lane_addresses_u64(cpu, two_u64, two_u32, two_u32, 64, 3, 0x200ULL);
    EXPECT_EQ(two_u64[0], 0x200ULL + ((uint64_t{two_u32[0]} << 32) | two_u32[0]));
    EXPECT_EQ(two_u64[1], 0x200ULL + ((uint64_t{two_u32[1]} << 32) | two_u32[1]));

    two_u64[0] = 0x300000000040ULL;
    two_u64[1] = 0x400000000040ULL;
    EXPECT_EQ(rj_internal_array_lanes_in_window_u64(cpu, two_u64, 64, 3, ~(uint64_t{63} << 51),
                                                    0x300000000000ULL),
              1ULL);
  }

  EXPECT_EQ(munmap(mapping, page * 4), 0);
}
#endif

#if defined(RJ_ARRAY_TEST_WRAP)
namespace {
int calls[4][3];
} // namespace

extern "C" {
void __real_rj_array_lane_addresses_u32_baseline(uint64_t *d, const uint32_t *o, int n,
                                                 uint64_t mask, uint64_t bias);
void __wrap_rj_array_lane_addresses_u32_baseline(uint64_t *d, const uint32_t *o, int n,
                                                 uint64_t mask, uint64_t bias) {
  ++calls[0][0];
  __real_rj_array_lane_addresses_u32_baseline(d, o, n, mask, bias);
}

void __real_rj_array_lane_addresses_s32_baseline(uint64_t *d, const uint32_t *o, int n,
                                                 uint64_t mask, uint64_t bias, uint32_t scale);
void __wrap_rj_array_lane_addresses_s32_baseline(uint64_t *d, const uint32_t *o, int n,
                                                 uint64_t mask, uint64_t bias, uint32_t scale) {
  ++calls[1][0];
  __real_rj_array_lane_addresses_s32_baseline(d, o, n, mask, bias, scale);
}

void __real_rj_array_lane_addresses_u64_baseline(uint64_t *d, const uint32_t *lo,
                                                 const uint32_t *hi, int n, uint64_t mask,
                                                 uint64_t bias);
void __wrap_rj_array_lane_addresses_u64_baseline(uint64_t *d, const uint32_t *lo,
                                                 const uint32_t *hi, int n, uint64_t mask,
                                                 uint64_t bias) {
  ++calls[2][0];
  __real_rj_array_lane_addresses_u64_baseline(d, lo, hi, n, mask, bias);
}

uint64_t __real_rj_array_lanes_in_window_u64_baseline(const uint64_t *a, int n, uint64_t mask,
                                                      uint64_t keep, uint64_t base);
uint64_t __wrap_rj_array_lanes_in_window_u64_baseline(const uint64_t *a, int n, uint64_t mask,
                                                      uint64_t keep, uint64_t base) {
  ++calls[3][0];
  return __real_rj_array_lanes_in_window_u64_baseline(a, n, mask, keep, base);
}

#if defined(RJ_ARRAY_HAVE_X86_64_V3)
void __real_rj_array_lane_addresses_u32_x86_64_v3(uint64_t *d, const uint32_t *o, int n,
                                                  uint64_t mask, uint64_t bias);
void __wrap_rj_array_lane_addresses_u32_x86_64_v3(uint64_t *d, const uint32_t *o, int n,
                                                  uint64_t mask, uint64_t bias) {
  ++calls[0][1];
  __real_rj_array_lane_addresses_u32_x86_64_v3(d, o, n, mask, bias);
}

void __real_rj_array_lane_addresses_s32_x86_64_v3(uint64_t *d, const uint32_t *o, int n,
                                                  uint64_t mask, uint64_t bias, uint32_t scale);
void __wrap_rj_array_lane_addresses_s32_x86_64_v3(uint64_t *d, const uint32_t *o, int n,
                                                  uint64_t mask, uint64_t bias, uint32_t scale) {
  ++calls[1][1];
  __real_rj_array_lane_addresses_s32_x86_64_v3(d, o, n, mask, bias, scale);
}

void __real_rj_array_lane_addresses_u64_x86_64_v3(uint64_t *d, const uint32_t *lo,
                                                  const uint32_t *hi, int n, uint64_t mask,
                                                  uint64_t bias);
void __wrap_rj_array_lane_addresses_u64_x86_64_v3(uint64_t *d, const uint32_t *lo,
                                                  const uint32_t *hi, int n, uint64_t mask,
                                                  uint64_t bias) {
  ++calls[2][1];
  __real_rj_array_lane_addresses_u64_x86_64_v3(d, lo, hi, n, mask, bias);
}

uint64_t __real_rj_array_lanes_in_window_u64_x86_64_v3(const uint64_t *a, int n, uint64_t mask,
                                                       uint64_t keep, uint64_t base);
uint64_t __wrap_rj_array_lanes_in_window_u64_x86_64_v3(const uint64_t *a, int n, uint64_t mask,
                                                       uint64_t keep, uint64_t base) {
  ++calls[3][1];
  return __real_rj_array_lanes_in_window_u64_x86_64_v3(a, n, mask, keep, base);
}
#endif

#if defined(RJ_ARRAY_HAVE_X86_64_V4)
void __real_rj_array_lane_addresses_u32_x86_64_v4(uint64_t *d, const uint32_t *o, int n,
                                                  uint64_t mask, uint64_t bias);
void __wrap_rj_array_lane_addresses_u32_x86_64_v4(uint64_t *d, const uint32_t *o, int n,
                                                  uint64_t mask, uint64_t bias) {
  ++calls[0][2];
  __real_rj_array_lane_addresses_u32_x86_64_v4(d, o, n, mask, bias);
}

void __real_rj_array_lane_addresses_s32_x86_64_v4(uint64_t *d, const uint32_t *o, int n,
                                                  uint64_t mask, uint64_t bias, uint32_t scale);
void __wrap_rj_array_lane_addresses_s32_x86_64_v4(uint64_t *d, const uint32_t *o, int n,
                                                  uint64_t mask, uint64_t bias, uint32_t scale) {
  ++calls[1][2];
  __real_rj_array_lane_addresses_s32_x86_64_v4(d, o, n, mask, bias, scale);
}

void __real_rj_array_lane_addresses_u64_x86_64_v4(uint64_t *d, const uint32_t *lo,
                                                  const uint32_t *hi, int n, uint64_t mask,
                                                  uint64_t bias);
void __wrap_rj_array_lane_addresses_u64_x86_64_v4(uint64_t *d, const uint32_t *lo,
                                                  const uint32_t *hi, int n, uint64_t mask,
                                                  uint64_t bias) {
  ++calls[2][2];
  __real_rj_array_lane_addresses_u64_x86_64_v4(d, lo, hi, n, mask, bias);
}

uint64_t __real_rj_array_lanes_in_window_u64_x86_64_v4(const uint64_t *a, int n, uint64_t mask,
                                                       uint64_t keep, uint64_t base);
uint64_t __wrap_rj_array_lanes_in_window_u64_x86_64_v4(const uint64_t *a, int n, uint64_t mask,
                                                       uint64_t keep, uint64_t base) {
  ++calls[3][2];
  return __real_rj_array_lanes_in_window_u64_x86_64_v4(a, n, mask, keep, base);
}
#endif
} // extern "C"

TEST(LaneAddress, RequestedBackendsActuallyExecute) {
  uint32_t lo[32]{}, hi[32]{};
  uint64_t out[32]{};
  for (uint64_t cpu : array_test::levels()) {
    SCOPED_TRACE(rj_internal_cpu_name(cpu));
    for (auto &op : calls) {
      for (int &n : op) {
        n = 0;
      }
    }
    rj_internal_array_lane_addresses_u32(cpu, out, lo, 32, UINT32_MAX, 0x1000ULL);
    rj_internal_array_lane_addresses_s32(cpu, out, lo, 32, 0x55555555U, 0x1000ULL, 4);
    rj_internal_array_lane_addresses_u64(cpu, out, lo, hi, 32, UINT32_MAX, 0x1000ULL);
    (void)rj_internal_array_lanes_in_window_u64(cpu, out, 32, UINT32_MAX, UINT64_MAX, 0x1000ULL);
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
    for (int op = 0; op < 4; ++op) {
      for (int tier = 0; tier < 3; ++tier) {
        EXPECT_EQ(calls[op][tier], tier == expected ? 1 : 0) << "op=" << op << " tier=" << tier;
      }
    }
  }
}
#endif
