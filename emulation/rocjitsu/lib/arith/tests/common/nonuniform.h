// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Per-lane-derived operands and rotating special values for lane-provenance checks.
//
// A backend that evaluates one lane, one 16-lane group, one packed half or one
// wave64 half and reuses the answer for the rest is only observable when the
// discarded lanes hold *different* operands. Generators here therefore derive
// every word from its (sample, register, lane) coordinate, give each 16-lane
// group and each wave64 half a different residue, and move special encodings to
// a different lane on every sample.

#pragma once

#include "common/registers.h"

#include <gtest/gtest.h>
#include <initializer_list>
#include <stddef.h>
#include <stdint.h>

namespace rocjitsu::arith::test {

// Mix a coordinate into a word whose every bit depends on all three inputs.
// No two (reg, lane) pairs of a sample collide, so a lane read from the wrong
// register, group or half changes the result.
constexpr uint32_t nonuniform_word(int sample, int reg, int lane) {
  uint32_t x = uint32_t(sample) * 0x9e3779b9U + uint32_t(reg) * 0x85ebca6bU +
               uint32_t(lane) * 0xc2b2ae35U + 0x27d4eb2fU;
  x ^= x >> 15;
  x *= 0x2545f491U;
  x ^= x >> 13;
  x *= 0x9e3779b1U;
  return x ^ (x >> 16);
}

// Rotate a special value to a different lane for every sample and operand, so
// no lane is permanently ordinary and none is permanently exceptional. The
// stride is coprime with 32 and 64, so a full sweep visits every lane.
constexpr int nonuniform_special_lane(int sample, int reg, int lanes) {
  return ((sample * 7 + reg * 13 + 1) % lanes + lanes) % lanes;
}

// Distinct FP32 encodings: both NaN classes with different payloads, both
// signed zeros, the smallest and largest subnormals, and both infinities.
inline constexpr uint32_t kNonuniformF32Specials[] = {
    0x7fc12345U, 0xffc0abcdU, 0x7f812345U, 0xff80def1U, 0x00000000U, 0x80000000U,
    0x00000001U, 0x807fffffU, 0x7f800000U, 0xff800000U, 0x00800000U, 0xff7fffffU};

// Distinct FP16 encodings in the same order as the FP32 table.
inline constexpr uint16_t kNonuniformF16Specials[] = {
    0x7e01, 0xfe23, 0x7c01, 0xfc45, 0x0000, 0x8000, 0x0001, 0x83ff, 0x7c00, 0xfc00, 0x0400, 0xfbff};

// Distinct BF16 encodings in the same order as the FP32 table.
inline constexpr uint16_t kNonuniformBf16Specials[] = {
    0x7fc1, 0xffc2, 0x7f81, 0xff83, 0x0000, 0x8000, 0x0001, 0x807f, 0x7f80, 0xff80, 0x0080, 0xff7f};

// E4M3FN (FP8) has NaN but no infinity; E5M2 (BF8) has both.
inline constexpr uint8_t kNonuniformFp8Specials[] = {0x7f, 0xff, 0x00, 0x80,
                                                     0x01, 0x81, 0x7e, 0xfe};
inline constexpr uint8_t kNonuniformBf8Specials[] = {0x7e, 0xfe, 0x7d, 0xfd,
                                                     0x00, 0x80, 0x7c, 0xfc};

// Pick one special per (sample, operand) so neighbouring lanes rarely agree.
template <typename T, size_t Count>
constexpr T nonuniform_special(const T (&table)[Count], int sample, int reg) {
  return table[size_t((sample * 5 + reg * 3) % int(Count))];
}

// Exec masks whose 16-lane groups all differ and whose wave64 halves differ.
// exec_mask_for_case covers full, empty and periodic masks; these cover the
// irregular patterns that no single 16- or 32-lane slice can reconstruct.
template <int Lanes> constexpr uint64_t nonuniform_exec_mask(int scenario) {
  constexpr uint64_t patterns[] = {0x0f3c5a96c3a5f00fULL, 0xfedcba9876543210ULL,
                                   0x13579bdf02468aceULL, 0x8001400220044008ULL};
  uint64_t mask = patterns[scenario & 3];
  return Lanes == 64 ? mask : mask & 0xffffffffULL;
}

// Check EXEC independently of lane isolation: masked active results must match
// full execution, while inactive destinations retain their original bits.
template <int Regs, int Lanes, typename Mask, typename Run>
void expect_exec_mask(const Registers<Regs, Lanes> &input, Mask exec_mask, Run run,
                      int destination) {
  auto full = input;
  auto masked = input;
  run(full, ~Mask(0));
  run(masked, exec_mask);
  for (int lane = 0; lane < Lanes; ++lane) {
    EXPECT_EQ(masked.v[destination][lane],
              (exec_mask >> lane) & 1 ? full.v[destination][lane] : input.v[destination][lane])
        << lane;
  }
}

// An elementwise instruction's destination lane depends on its own source lane
// only. Perturb one source lane at a time and require every other destination
// lane to stay bit-identical. A backend that evaluates one lane, one 16-lane
// group, one wave64 half and republishes that answer can alter
// destination lanes it must not touch, which is the shape of the gfx11 WMMA
// group regression. Destination registers must not overlap the sources.
template <int Regs, int Lanes, typename Run>
void expect_lane_isolation(const Registers<Regs, Lanes> &input, Run run,
                           std::initializer_list<int> sources, int destination,
                           int destination_count, int stride = 1) {
  auto base = input;
  run(base);
  for (int reg : sources) {
    for (int lane = 0; lane < Lanes; lane += stride) {
      auto probe = input;
      // Any word distinct from the original; the complement also moves the
      // sign, exponent and payload of every packed slot inside it.
      probe.v[reg][lane] = ~probe.v[reg][lane] ^ 0x5a5a5a5aU;
      run(probe);
      for (int d = destination; d < destination + destination_count; ++d) {
        for (int other = 0; other < Lanes; ++other) {
          if (other == lane) {
            continue;
          }
          ASSERT_EQ(probe.v[d][other], base.v[d][other])
              << "source register " << reg << " lane " << lane << " reached destination register "
              << d << " lane " << other;
        }
      }
    }
  }
}

} // namespace rocjitsu::arith::test
