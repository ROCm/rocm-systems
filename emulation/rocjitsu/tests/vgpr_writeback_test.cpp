// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/base/host_cpu.h"
#include "rocjitsu/vm/amdgpu/cu/vgpr_writeback.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <vector>

namespace {

namespace wb = rocjitsu::amdgpu::vgpr_writeback;

uint64_t random_exec(std::mt19937_64 &rng, uint32_t wave) {
  uint64_t exec = rng();
  switch (rng() % 7) {
  case 0:
    exec = ~uint64_t{0};
    break;
  case 1:
    exec = 0;
    break;
  case 2:
    exec = uint64_t{1} << (rng() % 64);
    break;
  case 3:
    exec = 0xFFFF'FFFF'FFFFull;
    break;
  case 4:
    exec &= rng() & rng();
    break;
  case 5:
    exec = 0;
    for (uint32_t n = 2 + rng() % 3; n; --n) {
      exec |= uint64_t{1} << (rng() % wave);
    }
    break;
  default:
    break;
  }
  return exec & wb::prefix(wave);
}

/// A copy of vector_complete()'s per-lane loop, for the lanes it writes: what
/// the routed path wrote for every load and returning atomic before the shared
/// writeback took them.
void reference_vector_complete(std::vector<uint32_t> &file, const std::vector<uint8_t> &response,
                               uint32_t wf_size, uint64_t lane_mask, uint32_t elem_size,
                               uint32_t num_elems, bool is_atomic, bool sign_extend, bool d16_hi,
                               bool d16_lo, bool sram_ecc) {
  const uint32_t stride = is_atomic ? elem_size : num_elems * elem_size;
  const uint32_t result_bytes = is_atomic ? elem_size : num_elems * elem_size;
  const uint32_t vgpr_count = std::max(1u, (result_bytes + 3u) / 4u);
  for (uint32_t lane = 0; lane < wf_size; ++lane) {
    if (!(lane_mask & (1ULL << lane))) {
      continue;
    }
    for (uint32_t i = 0; i < vgpr_count; ++i) {
      uint32_t val = 0;
      const uint32_t data_offset = lane * stride + i * 4;
      const uint32_t copy_size =
          is_atomic ? std::min(elem_size - i * 4, 4u) : std::min(elem_size, 4u);
      std::memcpy(&val, &response[data_offset], copy_size);
      if (sign_extend && i == 0 && elem_size < 4) {
        if (elem_size == 1) {
          val = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(val)));
        } else if (elem_size == 2) {
          val = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(val)));
        }
      }
      uint32_t &dword = file[(i + 1) * 64 + lane];
      if (copy_size <= 2 && (d16_hi || d16_lo)) {
        if (sram_ecc) {
          val = d16_hi ? val << 16 : val & 0xFFFF;
        } else {
          val = d16_hi ? (dword & 0xFFFF) | (val << 16) : (dword & 0xFFFF0000) | (val & 0xFFFF);
        }
      }
      dword = val;
    }
  }
}

// The routed path's run-time entry: for every element shape, extension and
// d16 flag a VectorMemState can carry, format_of() either declines it or
// write_back() leaves the register file the per-lane loop would.
TEST(VgprWritebackTest, RuntimeFormatsMatchTheRoutedPerLaneLoop) {
  std::mt19937_64 rng(0x51d0c0de);
  uint32_t taken = 0;
  for (const uint32_t elem_size : {1u, 2u, 3u, 4u, 8u, 12u, 16u}) {
    for (uint32_t num_elems = 1; num_elems <= 5; ++num_elems) {
      for (const bool is_atomic : {false, true}) {
        for (uint32_t flags = 0; flags < 8; ++flags) {
          const bool sign_extend = flags & 1, d16_hi = flags & 2, d16_lo = flags & 4;
          const uint32_t result_elems = is_atomic ? 1 : num_elems;
          const std::optional<wb::DstFormat> format =
              wb::format_of(elem_size, result_elems, sign_extend, d16_hi, d16_lo);
          const uint32_t stride = elem_size * result_elems;
          const uint32_t vgpr_count = std::max(1u, (stride + 3u) / 4u);
          if (!format) {
            const bool narrow = elem_size < 4;
            EXPECT_TRUE(stride > wb::kMaxStride || elem_size == 3 ||
                        (narrow && (result_elems > 1 || (d16_hi && d16_lo))))
                << "declined elem_size " << elem_size << " x" << result_elems;
            continue;
          }
          ++taken;
          ASSERT_EQ(wb::regs(*format), vgpr_count);
          for (int iteration = 0; iteration < 200; ++iteration) {
            const uint32_t wave = rng() % 2 ? 64 : 32;
            const bool sram_ecc = rng() % 2;
            const uint64_t lanes = random_exec(rng, wave);
            std::vector<uint8_t> response(size_t{wave} * stride);
            for (auto &b : response) {
              b = static_cast<uint8_t>(rng());
            }
            std::vector<uint32_t> before((vgpr_count + 2) * 64);
            for (auto &dword : before) {
              dword = static_cast<uint32_t>(rng());
            }
            std::vector<uint32_t> expected = before, actual = before;
            reference_vector_complete(expected, response, wave, lanes, elem_size, num_elems,
                                      is_atomic, sign_extend, d16_hi, d16_lo, sram_ecc);
            uint32_t *dst[4];
            for (uint32_t r = 0; r < vgpr_count; ++r) {
              dst[r] = actual.data() + (r + 1) * 64;
            }
            wb::write_back(rocjitsu::resolve_host_cpu_flags(), *format, dst, sram_ecc, wave, lanes,
                           response.data());
            ASSERT_EQ(actual, expected)
                << "elem_size " << elem_size << " x" << num_elems << (is_atomic ? " atomic" : "")
                << " flags " << flags << " wave " << wave << " iteration " << iteration;
          }
        }
      }
    }
  }
  // Whole dwords up to b128, loads and atomics, and every narrow form.
  EXPECT_GT(taken, 100u);
}

// The full-wave b32 single-memcpy fast path must match the per-lane reference
// and complementary partial-mask writes, while leaving surrounding VGPRs and
// multi-dword paths unaffected.
TEST(VgprWritebackTest, FullWaveB32FastPathMatchesPartialAndMultiDwordPaths) {
  std::mt19937_64 rng(0xb32f4570);
  constexpr wb::DstFormat kB32{.elem_size = 4, .num_elems = 1};
  for (const uint32_t wave : {32u, 64u}) {
    const uint64_t full = wb::prefix(wave);
    std::vector<uint8_t> response(size_t{wave} * 4);
    for (auto &b : response) {
      b = static_cast<uint8_t>(rng());
    }

    std::vector<uint32_t> before(3 * 64);
    for (auto &dword : before) {
      dword = static_cast<uint32_t>(rng());
    }

    std::vector<uint32_t> expected = before;
    reference_vector_complete(expected, response, wave, full, 4, 1, false, false, false, false,
                              false);

    std::vector<uint32_t> full_fast = before;
    uint32_t *fast_dst[1] = {full_fast.data() + 64};
    wb::write_back(rocjitsu::resolve_host_cpu_flags(), kB32, fast_dst, false, wave, full,
                   response.data());
    ASSERT_EQ(full_fast, expected) << "full-wave b32 fast path wave " << wave;

    // Complementary partial masks must assemble to the same register contents
    // as the full-wave fast path.
    for (const uint64_t split :
         {uint64_t{0x5555'5555'5555'5555ull}, uint64_t{0x0000'FFFF'0000'FFFFull},
          uint64_t{0x3ull} | (uint64_t{1} << (wave - 1))}) {
      const uint64_t part_a = split & full;
      const uint64_t part_b = (~split) & full;
      std::vector<uint32_t> stitched = before;
      uint32_t *stitched_dst[1] = {stitched.data() + 64};
      wb::write_back(rocjitsu::resolve_host_cpu_flags(), kB32, stitched_dst, false, wave, part_a,
                     response.data());
      wb::write_back(rocjitsu::resolve_host_cpu_flags(), kB32, stitched_dst, false, wave, part_b,
                     response.data());
      ASSERT_EQ(stitched, full_fast) << "stitched partial b32 wave " << wave;
    }

    // Full-wave multi-dword paths (b64, b96, b128) via write_back must also
    // match the routed per-lane reference.
    for (const uint8_t num_elems : {uint8_t{2}, uint8_t{3}, uint8_t{4}}) {
      const wb::DstFormat fmt{.elem_size = 4, .num_elems = num_elems};
      const uint32_t stride = 4u * num_elems;
      std::vector<uint8_t> multi_resp(size_t{wave} * stride);
      for (auto &b : multi_resp) {
        b = static_cast<uint8_t>(rng());
      }
      std::vector<uint32_t> multi_before((num_elems + 2) * 64);
      for (auto &dword : multi_before) {
        dword = static_cast<uint32_t>(rng());
      }
      std::vector<uint32_t> multi_expected = multi_before, multi_actual = multi_before;
      reference_vector_complete(multi_expected, multi_resp, wave, full, 4, num_elems, false, false,
                                false, false, false);
      uint32_t *multi_dst[4];
      for (uint32_t r = 0; r < num_elems; ++r) {
        multi_dst[r] = multi_actual.data() + (r + 1) * 64;
      }
      wb::write_back(rocjitsu::resolve_host_cpu_flags(), fmt, multi_dst, false, wave, full,
                     multi_resp.data());
      ASSERT_EQ(multi_actual, multi_expected) << "full-wave b" << (stride * 8) << " wave " << wave;
    }
  }
}

} // namespace
