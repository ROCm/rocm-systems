// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Lane-major writeback across all 14 formats, masks, flags, bounds, and tiers.
#include "cpu_levels.h"
#include "rj_array/rj_array.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <random>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

struct FormatInfo {
  uint32_t format;
  const char *name;
  int stride;
  int regs;
};

constexpr std::array<FormatInfo, 14> kAllFormats{{
    {RJ_INTERNAL_ARRAY_WB_B32, "b32", 4, 1},
    {RJ_INTERNAL_ARRAY_WB_B64, "b64", 8, 2},
    {RJ_INTERNAL_ARRAY_WB_B96, "b96", 12, 3},
    {RJ_INTERNAL_ARRAY_WB_B128, "b128", 16, 4},
    {RJ_INTERNAL_ARRAY_WB_U8, "u8", 1, 1},
    {RJ_INTERNAL_ARRAY_WB_I8, "i8", 1, 1},
    {RJ_INTERNAL_ARRAY_WB_U16, "u16", 2, 1},
    {RJ_INTERNAL_ARRAY_WB_I16, "i16", 2, 1},
    {RJ_INTERNAL_ARRAY_WB_D16_LO_U8, "d16_lo_u8", 1, 1},
    {RJ_INTERNAL_ARRAY_WB_D16_LO_I8, "d16_lo_i8", 1, 1},
    {RJ_INTERNAL_ARRAY_WB_D16_LO_B16, "d16_lo_b16", 2, 1},
    {RJ_INTERNAL_ARRAY_WB_D16_HI_U8, "d16_hi_u8", 1, 1},
    {RJ_INTERNAL_ARRAY_WB_D16_HI_I8, "d16_hi_i8", 1, 1},
    {RJ_INTERNAL_ARRAY_WB_D16_HI_B16, "d16_hi_b16", 2, 1},
}};

void reference_writeback(uint32_t format, uint32_t *const *dst, const uint8_t *src, int count,
                         uint64_t mask, uint32_t flags) {
  const bool zero_other = (flags & RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF) != 0;
  for (int l = 0; l < count; ++l) {
    if (!((mask >> l) & 1ULL)) {
      continue;
    }
    switch (format) {
    case RJ_INTERNAL_ARRAY_WB_B32:
      std::memcpy(&dst[0][l], src + l * 4, 4);
      break;
    case RJ_INTERNAL_ARRAY_WB_B64:
      std::memcpy(&dst[0][l], src + l * 8, 4);
      std::memcpy(&dst[1][l], src + l * 8 + 4, 4);
      break;
    case RJ_INTERNAL_ARRAY_WB_B96:
      std::memcpy(&dst[0][l], src + l * 12, 4);
      std::memcpy(&dst[1][l], src + l * 12 + 4, 4);
      std::memcpy(&dst[2][l], src + l * 12 + 8, 4);
      break;
    case RJ_INTERNAL_ARRAY_WB_B128:
      for (int r = 0; r < 4; ++r) {
        std::memcpy(&dst[r][l], src + l * 16 + r * 4, 4);
      }
      break;
    case RJ_INTERNAL_ARRAY_WB_U8:
      dst[0][l] = static_cast<uint32_t>(src[l]);
      break;
    case RJ_INTERNAL_ARRAY_WB_I8:
      dst[0][l] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(src[l])));
      break;
    case RJ_INTERNAL_ARRAY_WB_U16: {
      uint16_t x;
      std::memcpy(&x, src + l * 2, 2);
      dst[0][l] = static_cast<uint32_t>(x);
      break;
    }
    case RJ_INTERNAL_ARRAY_WB_I16: {
      uint16_t x;
      std::memcpy(&x, src + l * 2, 2);
      dst[0][l] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(x)));
      break;
    }
    case RJ_INTERNAL_ARRAY_WB_D16_LO_U8: {
      const uint32_t h = static_cast<uint32_t>(src[l]);
      dst[0][l] = zero_other ? h : ((dst[0][l] & 0xFFFF0000U) | h);
      break;
    }
    case RJ_INTERNAL_ARRAY_WB_D16_LO_I8: {
      const uint32_t h =
          static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(src[l]))) & 0xFFFFU;
      dst[0][l] = zero_other ? h : ((dst[0][l] & 0xFFFF0000U) | h);
      break;
    }
    case RJ_INTERNAL_ARRAY_WB_D16_LO_B16: {
      uint16_t x;
      std::memcpy(&x, src + l * 2, 2);
      dst[0][l] = zero_other ? static_cast<uint32_t>(x)
                             : ((dst[0][l] & 0xFFFF0000U) | static_cast<uint32_t>(x));
      break;
    }
    case RJ_INTERNAL_ARRAY_WB_D16_HI_U8: {
      const uint32_t h = static_cast<uint32_t>(src[l]) << 16;
      dst[0][l] = zero_other ? h : ((dst[0][l] & 0x0000FFFFU) | h);
      break;
    }
    case RJ_INTERNAL_ARRAY_WB_D16_HI_I8: {
      const uint32_t h = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(src[l])))
                         << 16;
      dst[0][l] = zero_other ? h : ((dst[0][l] & 0x0000FFFFU) | h);
      break;
    }
    case RJ_INTERNAL_ARRAY_WB_D16_HI_B16: {
      uint16_t x;
      std::memcpy(&x, src + l * 2, 2);
      const uint32_t h = static_cast<uint32_t>(x) << 16;
      dst[0][l] = zero_other ? h : ((dst[0][l] & 0x0000FFFFU) | h);
      break;
    }
    default:
      break;
    }
  }
}

} // namespace

TEST(Writeback, GathersUnalignedB128PayloadsInLaneOrder) {
  std::array<uint8_t, 1024> bytes;
  std::mt19937 rng(42);
  for (auto &byte : bytes) {
    byte = static_cast<uint8_t>(rng());
  }
  std::array<uint64_t, 64> offsets;
  for (auto &offset : offsets) {
    offset = rng() % (bytes.size() - 15);
  }
  offsets[0] = bytes.size() - 16;
  offsets[1] = offsets[2] = 1;
  for (uint64_t cpu : array_test::levels()) {
    SCOPED_TRACE(cpu);
    rj_internal_array_gather_b128(cpu, nullptr, nullptr, nullptr, 0);
    for (int count = 1; count <= 64; ++count) {
      SCOPED_TRACE(count);
      std::array<std::array<uint32_t, 66>, 4> words;
      std::array<uint32_t *, 4> dst;
      for (size_t r = 0; r < words.size(); ++r) {
        words[r].fill(0xfeed);
        dst[r] = words[r].data() + 1;
      }
      auto expected = words;
      for (int lane = 0; lane < count; ++lane) {
        for (size_t r = 0; r < words.size(); ++r) {
          std::memcpy(&expected[r][lane + 1], bytes.data() + offsets[lane] + r * 4, 4);
        }
      }
      rj_internal_array_gather_b128(cpu, dst.data(), bytes.data(), offsets.data(), count);
      EXPECT_EQ(words, expected);
    }
  }
}

TEST(Writeback, FormatsCountsMasksAndFlags) {
  for (uint64_t cpu : array_test::levels()) {
    std::mt19937_64 rng(0x77b1ac42ULL ^ cpu);
    SCOPED_TRACE(rj_internal_cpu_name(cpu));
    // Empty count or empty mask permits null pointers.
    for (const auto &info : kAllFormats) {
      rj_internal_array_writeback_lanes(cpu, info.format, nullptr, nullptr, 0, UINT64_MAX,
                                        RJ_INTERNAL_ARRAY_WB_FLAG_NONE);
      rj_internal_array_writeback_lanes(cpu, info.format, nullptr, nullptr, 64, 0,
                                        RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF);
      rj_internal_array_writeback_lanes(cpu, info.format, nullptr, nullptr, 16, UINT64_MAX << 16,
                                        RJ_INTERNAL_ARRAY_WB_FLAG_NONE);
    }

    for (const auto &info : kAllFormats) {
      SCOPED_TRACE(info.name);
      for (int count = 1; count <= 64; ++count) {
        const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
        const uint64_t last = uint64_t{1} << (count - 1);
        const uint64_t sparse2 = (uint64_t{1} | last) & full;
        const uint64_t sparse7 = 0x0101010101010101ULL & full;
        const uint64_t alt = 0x5555555555555555ULL & full;
        const uint64_t prefix48 = 0x0000FFFFFFFFFFFFULL & full;
        const uint64_t upper = full & ~uint64_t{0xFFFFULL};
        const uint64_t rand1 = rng() & full;
        const uint64_t rand2 = (rng() & rng()) & full;

        // Deliberately unaligned source (+3 bytes) and guarded destinations (+1 word).
        std::vector<uint8_t> source(static_cast<size_t>(count) * info.stride + 5);
        for (auto &b : source) {
          b = static_cast<uint8_t>(rng());
        }
        std::vector<uint32_t> initial(static_cast<size_t>(info.regs) * (count + 2));
        for (auto &w : initial) {
          w = static_cast<uint32_t>(rng());
        }

        for (uint32_t flags :
             {RJ_INTERNAL_ARRAY_WB_FLAG_NONE, RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF}) {
          for (uint64_t selected : {uint64_t{0}, full, uint64_t{1}, last, sparse2, sparse7, alt,
                                    prefix48, upper, rand1, rand2}) {
            std::vector<uint32_t> actual = initial;
            std::vector<uint32_t> expected = initial;
            uint32_t *actual_ptrs[4]{};
            uint32_t *expected_ptrs[4]{};
            for (int r = 0; r < info.regs; ++r) {
              actual_ptrs[r] = actual.data() + static_cast<size_t>(r) * (count + 2) + 1;
              expected_ptrs[r] = expected.data() + static_cast<size_t>(r) * (count + 2) + 1;
            }
            reference_writeback(info.format, expected_ptrs, source.data() + 3, count, selected,
                                flags);
            // Set high out-of-range mask bits to confirm they are ignored.
            rj_internal_array_writeback_lanes(cpu, info.format, actual_ptrs, source.data() + 3,
                                              count, selected | ~full, flags);
            ASSERT_EQ(actual, expected)
                << "count=" << count << " flags=" << flags << " mask=" << std::hex << selected;
          }
        }
      }
    }
  }
}

#if defined(__linux__)
TEST(Writeback, BoundsAndInactiveElements) {
  const long page = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page, 0);
  // Layout: [src_rw, guard0, dst0_rw, guard1, dst1_rw, guard2, dst2_rw, guard3, dst3_rw, guard4]
  // Plus a leading guard page before src_rw and dst*_rw for low-lane fault tests:
  // [guard_pre, rw0, guard0, rw1, guard1, rw2, guard2, rw3, guard3, rw4, guard4] = 11 pages.
  const size_t total_pages = 11;
  void *mapping = mmap(nullptr, static_cast<size_t>(page) * total_pages, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  auto *base = static_cast<uint8_t *>(mapping);
  for (size_t p = 0; p < total_pages; p += 2) {
    ASSERT_EQ(mprotect(base + p * static_cast<size_t>(page), static_cast<size_t>(page), PROT_NONE),
              0);
  }
  auto rw_page = [&](size_t idx) -> uint8_t * {
    return base + (2 * idx + 1) * static_cast<size_t>(page);
  };

  for (uint64_t cpu : array_test::levels()) {
    SCOPED_TRACE(rj_internal_cpu_name(cpu));
    for (const auto &info : kAllFormats) {
      SCOPED_TRACE(info.name);
      for (uint32_t flags :
           {RJ_INTERNAL_ARRAY_WB_FLAG_NONE, RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF}) {
        // 1. Right-edge exact bounds: source and every dst[r] end right at a PROT_NONE page.
        for (int count : {1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64}) {
          uint8_t *source = rw_page(0) + page - static_cast<size_t>(count) * info.stride;
          for (int b = 0; b < count * info.stride; ++b) {
            source[b] = static_cast<uint8_t>(0xA5U ^ (b * 17));
          }
          uint32_t *dst[4]{};
          std::array<std::vector<uint32_t>, 4> expected;
          uint32_t *exp_ptrs[4]{};
          for (int r = 0; r < info.regs; ++r) {
            dst[r] =
                reinterpret_cast<uint32_t *>(rw_page(static_cast<size_t>(r) + 1) + page) - count;
            expected[r].resize(static_cast<size_t>(count));
            for (int i = 0; i < count; ++i) {
              const uint32_t init = 0x13579BDFU ^ static_cast<uint32_t>((r << 8) + i);
              dst[r][i] = init;
              expected[r][i] = init;
            }
            exp_ptrs[r] = expected[r].data();
          }
          const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
          for (uint64_t mask : {full, full & uint64_t{0x5555555555555555ULL}}) {
            reference_writeback(info.format, exp_ptrs, source, count, mask, flags);
            rj_internal_array_writeback_lanes(cpu, info.format, dst, source, count, mask, flags);
            for (int r = 0; r < info.regs; ++r) {
              for (int i = 0; i < count; ++i) {
                ASSERT_EQ(dst[r][i], expected[r][i]);
              }
            }
          }
        }

        // 2. Only lanes 61..63 are mapped; lanes 0..60 sit in the leading PROT_NONE page.
        // Testing both 1 active lane (lane 63) and 3 active lanes (61..63) ensures both
        // sparse scalar and masked SIMD paths suppress faults on inactive lower lanes.
        for (uint64_t high_mask : {uint64_t{1} << 63, uint64_t{7} << 61}) {
          uint8_t *tail_src = rw_page(0);
          for (int b = 0; b < 3 * info.stride; ++b) {
            tail_src[b] = static_cast<uint8_t>(0x3CU + b);
          }
          uint32_t *dst[4]{};
          std::array<std::array<uint32_t, 3>, 4> expected{};
          uint32_t *exp_ptrs[4]{};
          for (int r = 0; r < info.regs; ++r) {
            auto *tail_dst = reinterpret_cast<uint32_t *>(rw_page(static_cast<size_t>(r) + 1));
            for (int j = 0; j < 3; ++j) {
              tail_dst[j] = 0xCAFEBABEU ^ static_cast<uint32_t>((r << 4) + j);
              expected[r][j] = tail_dst[j];
            }
            dst[r] = tail_dst - 61;
            exp_ptrs[r] = expected[r].data();
          }
          reference_writeback(info.format, exp_ptrs, tail_src, 3, high_mask >> 61, flags);
          rj_internal_array_writeback_lanes(cpu, info.format, dst, tail_src - 61 * info.stride, 64,
                                            high_mask, flags);
          for (int r = 0; r < info.regs; ++r) {
            for (int j = 0; j < 3; ++j) {
              ASSERT_EQ(dst[r][61 + j], expected[r][j]);
            }
          }
        }

        // 3. Only lanes 0..2 are mapped; lanes 3..63 sit in the trailing PROT_NONE page.
        for (uint64_t low_mask : {uint64_t{1}, uint64_t{7}}) {
          uint8_t *head_src = rw_page(0) + page - 3 * info.stride;
          for (int b = 0; b < 3 * info.stride; ++b) {
            head_src[b] = static_cast<uint8_t>(0x81U + b);
          }
          uint32_t *dst[4]{};
          std::array<std::array<uint32_t, 3>, 4> expected{};
          uint32_t *exp_ptrs[4]{};
          for (int r = 0; r < info.regs; ++r) {
            auto *head_dst =
                reinterpret_cast<uint32_t *>(rw_page(static_cast<size_t>(r) + 1) + page) - 3;
            for (int j = 0; j < 3; ++j) {
              head_dst[j] = 0xDEADBEEFU ^ static_cast<uint32_t>((r << 4) + j);
              expected[r][j] = head_dst[j];
            }
            dst[r] = head_dst;
            exp_ptrs[r] = expected[r].data();
          }
          reference_writeback(info.format, exp_ptrs, head_src, 3, low_mask, flags);
          rj_internal_array_writeback_lanes(cpu, info.format, dst, head_src, 64, low_mask, flags);
          for (int r = 0; r < info.regs; ++r) {
            for (int j = 0; j < 3; ++j) {
              ASSERT_EQ(dst[r][j], expected[r][j]);
            }
          }
        }
      }
    }
  }
  EXPECT_EQ(munmap(mapping, static_cast<size_t>(page) * total_pages), 0);
}
#endif

#if defined(RJ_ARRAY_TEST_WRAP)
namespace {
int calls[3];
}
extern "C" void __real_rj_array_writeback_lanes_baseline(uint32_t format, uint32_t *const *dst,
                                                         const uint8_t *src, int count,
                                                         uint64_t mask, uint32_t flags);
extern "C" void __wrap_rj_array_writeback_lanes_baseline(uint32_t format, uint32_t *const *dst,
                                                         const uint8_t *src, int count,
                                                         uint64_t mask, uint32_t flags) {
  ++calls[0];
  __real_rj_array_writeback_lanes_baseline(format, dst, src, count, mask, flags);
}
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
extern "C" void __real_rj_array_writeback_lanes_x86_64_v3(uint32_t format, uint32_t *const *dst,
                                                          const uint8_t *src, int count,
                                                          uint64_t mask, uint32_t flags);
extern "C" void __wrap_rj_array_writeback_lanes_x86_64_v3(uint32_t format, uint32_t *const *dst,
                                                          const uint8_t *src, int count,
                                                          uint64_t mask, uint32_t flags) {
  ++calls[1];
  __real_rj_array_writeback_lanes_x86_64_v3(format, dst, src, count, mask, flags);
}
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
extern "C" void __real_rj_array_writeback_lanes_x86_64_v4(uint32_t format, uint32_t *const *dst,
                                                          const uint8_t *src, int count,
                                                          uint64_t mask, uint32_t flags);
extern "C" void __wrap_rj_array_writeback_lanes_x86_64_v4(uint32_t format, uint32_t *const *dst,
                                                          const uint8_t *src, int count,
                                                          uint64_t mask, uint32_t flags) {
  ++calls[2];
  __real_rj_array_writeback_lanes_x86_64_v4(format, dst, src, count, mask, flags);
}
#endif

extern "C" void __real_rj_array_gather_b128_baseline(uint32_t *const *, const uint8_t *,
                                                     const uint64_t *, int);
extern "C" void __wrap_rj_array_gather_b128_baseline(uint32_t *const *dst, const uint8_t *src,
                                                     const uint64_t *offsets, int count) {
  ++calls[0];
  __real_rj_array_gather_b128_baseline(dst, src, offsets, count);
}
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
extern "C" void __real_rj_array_gather_b128_x86_64_v3(uint32_t *const *, const uint8_t *,
                                                      const uint64_t *, int);
extern "C" void __wrap_rj_array_gather_b128_x86_64_v3(uint32_t *const *dst, const uint8_t *src,
                                                      const uint64_t *offsets, int count) {
  ++calls[1];
  __real_rj_array_gather_b128_x86_64_v3(dst, src, offsets, count);
}
#endif

TEST(Writeback, GatherUsesTheRequestedCpuLevel) {
  uint8_t source[16]{};
  uint64_t offsets[32]{};
  uint32_t words[4][32];
  uint32_t *dst[] = {words[0], words[1], words[2], words[3]};
  for (uint64_t cpu : array_test::levels()) {
    SCOPED_TRACE(cpu);
    calls[0] = calls[1] = 0;
    rj_internal_array_gather_b128(cpu, dst, source, offsets, 32);
    int vector = 0;
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
    vector = cpu >= RJ_INTERNAL_CPU_X86_64_V3;
#endif
    EXPECT_EQ(calls[0], 1 - vector);
    EXPECT_EQ(calls[1], vector);
  }
}

TEST(Writeback, RequestedBackendsActuallyExecute) {
  uint8_t source[64 * 16]{};
  uint32_t reg0[64]{}, reg1[64]{}, reg2[64]{}, reg3[64]{};
  uint32_t *dst[4] = {reg0, reg1, reg2, reg3};
  const uint32_t formats[] = {RJ_INTERNAL_ARRAY_WB_B32, RJ_INTERNAL_ARRAY_WB_B64,
                              RJ_INTERNAL_ARRAY_WB_B96, RJ_INTERNAL_ARRAY_WB_B128,
                              RJ_INTERNAL_ARRAY_WB_U8,  RJ_INTERNAL_ARRAY_WB_D16_HI_B16};
  for (uint64_t cpu : array_test::levels()) {
    for (int &n : calls) {
      n = 0;
    }
    for (uint32_t fmt : formats) {
      rj_internal_array_writeback_lanes(cpu, fmt, dst, source, 64, UINT64_MAX,
                                        RJ_INTERNAL_ARRAY_WB_FLAG_NONE);
      rj_internal_array_writeback_lanes(cpu, fmt, dst, source, 32, 0x55555555ULL,
                                        RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF);
    }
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
    const int expected_calls = static_cast<int>(sizeof(formats) / sizeof(formats[0])) * 2;
    for (int tier = 0; tier < 3; ++tier) {
      EXPECT_EQ(calls[tier], tier == expected ? expected_calls : 0);
    }
  }
}
#endif
