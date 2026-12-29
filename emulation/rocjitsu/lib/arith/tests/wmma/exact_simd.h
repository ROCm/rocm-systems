// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Scalar/SIMD agreement checks for exact matrix arithmetic.

#pragma once

#include "common/cpu.h"
#include "common/floating_point.h"
#include "common/registers.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_wmma.h"
#include "rj_cpu/rj_cpu.h"
#include <bit>

#include <gtest/gtest.h>
#include <random>
#include <stdint.h>

namespace rocjitsu::arith::test {

// Differential coverage supplements the per-instruction rocjitsu goldens.
// The scalar path retains the inherited integer model unchanged. Compare raw
// bits (including NaN payloads), all source modifiers and preserved halfwords.
template <bool Bf16, int Lanes, bool Rdna3, bool Packed, typename Call>
void expect_wmma_exact_simd(Call call) {
  const auto levels = supported_cpu_levels();
  if (levels.size() < 2) {
    return;
  }
  std::minstd_rand random;
  constexpr uint32_t infinity = Bf16 ? 0x7f80 : 0x7c00;
  constexpr uint32_t fraction = Bf16 ? 0x7f : 0x3ff;
  constexpr uint32_t one = Bf16 ? 0x3f80 : 0x3c00;
  constexpr int dest_regs = !Rdna3 && Packed ? 128 / Lanes : 256 / Lanes;
  for (int trial = 0; trial < 258; ++trial) {
    const int sample = trial % 256;
    Registers<32, Lanes> input;
    int kind = (sample / 8) % 8;
    for (int reg = 0; reg < 32; ++reg) {
      for (int lane = 0; lane < Lanes; ++lane) {
        uint32_t raw = (uint32_t(random()) >> 15) | ((uint32_t(random()) >> 15) << 16);
        uint32_t word = 0;
        for (int shift : {0, 16}) {
          uint32_t half = (raw >> shift) & 0xffff;
          uint32_t magnitude = half & 0x7fff;
          if (kind == 0 || kind == 5) {
            magnitude = one | (magnitude & fraction);
          }
          if (kind == 1) {
            magnitude %= infinity; // Entire finite exponent range.
          }
          if (kind == 3) {
            magnitude &= fraction; // Subnormals, including signed zero.
          }
          if (kind == 4) {
            magnitude = 0;
          }
          if (kind == 6) {
            magnitude = one; // Opposing equal products exercise cancellation.
          }
          if (kind == 7) {
            magnitude = (lane % 2) ? infinity - 1 : fraction + 1;
          }
          // Neighbors of exponent boundaries stress normalization and carry
          // in the AVX2 packing, beyond arbitrary raw encodings.
          if (sample >= 128) {
            magnitude = (1 + (reg + lane) % (Bf16 ? 254 : 30)) * (fraction + 1) +
                        (sample + reg + lane) % 3 - 1;
          }
          word |= ((half & 0x8000) | magnitude) << shift;
        }
        if (reg >= 16 && !Packed) {
          word = raw;
          if (kind == 0 || kind == 5) {
            word = (raw & 0x807fffffU) | 0x3f800000U;
          }
          if (kind == 1) {
            word = (raw & 0x80000000U) | ((raw & 0x7fffffffU) % 0x7f800000U);
          }
          if (kind == 3) {
            word &= 0x807fffffU;
          }
          if (kind == 4) {
            word &= 0x80000000U;
          }
          if (kind == 6) {
            word = 0;
          }
          if (kind == 7) {
            word = lane % 2 ? 0x7f7fffffU : 0x00800000U;
          }
        }
        if (sample >= 128 && reg >= 16 && !Packed) {
          word = (raw & 0x80000000U) |
                 ((uint32_t(1 + (sample + reg + lane) % 254) << 23) + (sample + lane) % 3 - 1);
        }
        input.v[reg][lane] = word;
      }
    }
    const bool replicate = Rdna3 && sample % 4 == 0;
    if (kind == 5) {
      // Isolated special columns alongside ordinary finite columns, with both
      // signaling and quiet NaNs, infinity, and diagnostic payloads.
      int group_lane = Rdna3 && !replicate ? 16 * ((sample / 2) % (Lanes / 16)) : 0;
      input.v[8][group_lane + sample % 16] = infinity | (infinity << 16);
      input.v[9][group_lane + (sample + 3) % 16] = (infinity + 1) | ((infinity + fraction) << 16);
      input.v[16][group_lane + (sample + 5) % 16] = Packed ? infinity : 0x7f800001U;
    }
    if (trial >= 256) {
      // Keep B finite so an exceptional A reaches only its own row. Cover
      // either half at the edges of the tile, with and without infinity.
      const uint32_t high = trial == 256 ? infinity + 1 : infinity;
      input.v[0][0] = (infinity + fraction) | (one << 16);
      input.v[0][15] = one | (high << 16);
    }
    // Most gfx11 samples leave each 16-lane factor group independent; replicate
    // a subset so both replicated and non-replicated waves are checked.
    if constexpr (Rdna3) {
      if (replicate) {
        for (int reg = 0; reg < 16; ++reg) {
          for (int lane = 16; lane < Lanes; ++lane) {
            input.v[reg][lane] = input.v[reg][lane % 16];
          }
        }
      }
    }

    uint64_t instruction_flags = sample % 64;
    if constexpr (Packed && Rdna3) {
      if ((sample / 64) % 2) {
        instruction_flags |= RJ_INTERNAL_ARITH_WMMA_HIGH_C_D;
      }
    }
    uint64_t flags = sample % 2 ? RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                                : RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
    if ((sample / 64) % 2) {
      flags |= RJ_INTERNAL_ARITH_FP16_OVFL;
    }
    if (sample % 3 == 0) {
      flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
               RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_IEEE_MODE;
    }
    const int aliases[] = {0, 4, 8, 16, 24};
    int destination = aliases[sample % 5];
    auto expected = input;
    ASSERT_EQ(call(flags, instruction_flags, expected.v + destination, expected.v, expected.v + 8,
                   expected.v + 16),
              RJ_INTERNAL_ARITH_SUCCESS);
    for (uint64_t cpu : levels) {
      if (cpu == RJ_INTERNAL_CPU_BASELINE) {
        continue;
      }
      SCOPED_TRACE(::testing::Message() << sample << '/' << cpu << '/' << instruction_flags);
      auto actual = input;
      ASSERT_EQ(call(flags | cpu, instruction_flags, actual.v + destination, actual.v, actual.v + 8,
                     actual.v + 16),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int reg = destination; reg < destination + dest_regs; ++reg) {
        for (int lane = 0; lane < Lanes; ++lane) {
          ASSERT_EQ(actual.v[reg][lane], expected.v[reg][lane]) << reg << '/' << lane;
        }
      }
      actual.expect_preserved(input, destination, dest_regs);
    }
  }
}

} // namespace rocjitsu::arith::test
