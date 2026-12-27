// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Scalar FP fixtures, numeric comparisons, and semantics/status contracts.

#pragma once

#include "common/contracts.h"
#include "common/cpu.h"
#include "common/floating_point.h"
#include "common/half_reference.h"
#include "common/integer.h"
#include "common/semantics.h"
#include "rj_arith/detail/rj_arith_common.h"
#include <bit>

#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <span>
#include <stdint.h>

namespace rocjitsu::arith::test {
using ScalarFpCall = int (*)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t, uint32_t,
                             uint32_t *);
using ScalarFpReference = uint32_t (*)(uint32_t, uint32_t, uint32_t, bool);

// Check numerical results, aliases and separate numerical/FP-status rejection.
// Loose arithmetic uses wider mathematical references; integral rounding has
// exactly representable integer or signed-zero results.
template <bool Half, bool Conversion = false>
void check_scalar_fp(ScalarFpCall call, ScalarFpReference reference, bool exact = false,
                     int output_format = 0, bool report = true, bool reports_silent = false) {
  constexpr uint32_t inf = Half ? 0x7c00U : 0x7f800000U, quiet = Half ? 0x200U : 0x400000U;
  constexpr uint32_t sign = Half ? 0x8000U : 0x80000000U;
  for (auto cpu : supported_cpu_levels()) {
    for (auto semantics : semantics_modes()) {
      std::minstd_rand random;
      for (int sample = 0; sample < 128; ++sample) {
        uint32_t a = Half ? random_f16_bits(random) : random_f32_bits(random);
        uint32_t b = Half ? random_f16_bits(random) : random_f32_bits(random);
        uint32_t c = Half ? random_f16_bits(random) : random_f32_bits(random);
        const uint32_t edges[] = {0, sign, inf, inf | sign, inf | quiet | 1, inf | 1, 1, sign | 1};
        if (sample < 8) {
          a = edges[sample];
        }
        if (sample >= 8 && sample < 16) {
          b = edges[sample - 8];
        }
        if (Half) {
          a |= random_word(random) & 0xffff0000U;
          b |= random_word(random) & 0xffff0000U;
        }
        bool flush = sample % 3 == 0;
        uint64_t flags = cpu | semantics | (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0);
        int wanted =
            !exact && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
            : !exact && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT
                ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS
                : RJ_INTERNAL_ARITH_SUCCESS;
        SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << sample);
        uint32_t words[] = {123, c, 456}, status = 0x80000040U, expected_status = status;
        ASSERT_EQ(call(flags, 0, words + 1, a, b, c, &status), wanted);
        if (wanted) {
          EXPECT_EQ(words[1], c);
        } else {
          uint32_t expected = reference(a, b, c, flush);
          if (output_format == 1) {
            EXPECT_EQ(words[1], expected);
          } else if (Half || output_format == 2) {
            EXPECT_EQ(words[1] >> 16, 0U);
            expect_f32(std::bit_cast<uint32_t>(f16_value(uint16_t(words[1]))),
                       f16_value(uint16_t(expected)),
                       exact ? semantics : RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                       /*atol=*/0x1p-24f, /*rtol=*/1e-3f);
          } else {
            expect_f32(words[1], std::bit_cast<float>(expected),
                       exact ? semantics : RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                       /*atol=*/0x1p-149f, /*rtol=*/1.2e-7f);
          }
          if (!Conversion && exact && report && !reports_silent &&
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
            uint32_t magnitude = a & (sign - 1);
            if (magnitude > inf && !(magnitude & quiet)) {
              expected_status |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
            } else if (magnitude && !(magnitude & inf) && !flush) {
              expected_status |= RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
            }
          }
          // A separate alias call uses an identical snapshotted accumulator.
          uint32_t alias = c, alias_status = 0x80000040U;
          ASSERT_EQ(call(flags, 0, &alias, a, b, alias, &alias_status), RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(alias, words[1]);
          EXPECT_EQ(alias_status, status);
        }
        // Conversion causes have dedicated capture tests below;
        // this shared numerical reference only predicts single-input round status.
        if (semantics != RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS ||
            (report && !Conversion)) {
          EXPECT_EQ(status, expected_status);
        } else {
          EXPECT_EQ(status & 0x80000040U, 0x80000040U);
        }
        EXPECT_EQ(words[0], 123U);
        EXPECT_EQ(words[2], 456U);
      }
    }
  }
  uint32_t d = 123, status = 456;
  expect_invalid_flags(
      [&](auto flags, auto mode) {
        int error = call(flags, mode, &d, 0, 0, 0, &status);
        EXPECT_EQ(d, 123U);
        EXPECT_EQ(status, 456U);
        return error;
      },
      0);
}

// One gfx1201 SALU capture: MODE, operands (c is the accumulator or literal), result and
// the EXCP_FLAG_USER causes the instruction raised (cleared before, read after it).
struct ScalarCapture {
  uint32_t mode, a, b, c, d, causes;
};

// Translate captured MODE into the flags rocjitsu passes for one instruction. Input
// flushing follows the source format, output flushing the destination; only rounded
// results take the destination's rounding field and FP16_OVFL. Zero bits is an integer.
inline uint64_t scalar_capture_flags(uint32_t mode, int input_bits, int output_bits, bool rounded) {
  auto denorm = [&](int bits) { return bits == 32 ? (mode >> 4) & 3 : (mode >> 6) & 3; };
  uint64_t flags = 0;
  if (rounded) {
    flags |= uint64_t(output_bits == 32 ? mode & 3 : (mode >> 2) & 3) << 24;
  }
  if (input_bits && !(denorm(input_bits) & 1)) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
  }
  if (output_bits && !(denorm(output_bits) & 2)) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  }
  if (rounded && output_bits == 16 && (mode >> 23) & 1) {
    flags |= RJ_INTERNAL_ARITH_FP16_OVFL;
  }
  return flags;
}

using ScalarCaptureCall = int (*)(uint64_t, uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t *);

// Check captured results in every semantics mode that resolves to exact arithmetic, and
// the captured causes under any qualified explicit reporting mode.
// call(flags, d, a, b, c, status) receives d preloaded with c.
template <bool Reporting = false>
void check_scalar_captures(ScalarCaptureCall call, std::span<const ScalarCapture> captures,
                           int input_bits, int output_bits, bool rounded = true,
                           bool reports_silent = false) {
  for (auto cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (const auto &test : captures) {
        SCOPED_TRACE(::testing::Message()
                     << std::hex << cpu << '/' << semantics << " mode 0x" << test.mode << ": 0x"
                     << test.a << ", 0x" << test.b << ", 0x" << test.c);
        const uint64_t flags =
            cpu | semantics | scalar_capture_flags(test.mode, input_bits, output_bits, rounded);
        const bool requested =
            semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
        const bool rejected = requested && !Reporting && !reports_silent;
        const bool reports = !reports_silent && Reporting && requested;
        uint32_t d = test.c, fp_status = 0x80000000U;
        ASSERT_EQ(call(flags, &d, test.a, test.b, test.c, &fp_status),
                  rejected ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                           : RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(d, rejected ? test.c : test.d);
        if (reports) {
          EXPECT_EQ(fp_status, 0x80000000U | test.causes);
        } else {
          EXPECT_EQ(fp_status, 0x80000000U);
        }
      }
    }
  }
}

// Decode FP16/FP32 scalar bits, optionally flushing subnormal inputs.
template <bool Half> double scalar_fp_value(uint32_t bits, bool flush) {
  double value = Half ? half_value(uint16_t(bits)) : double(std::bit_cast<float>(bits));
  if (flush && std::abs(value) < (Half ? 0x1p-14 : 0x1p-126)) {
    value = std::copysign(0.0, value);
  }
  return value;
}

// Encode a scalar reference value as FP16 or FP32 bits.
template <bool Half> uint32_t scalar_fp_bits(double value) {
  return Half ? half_bits(value) : std::bit_cast<uint32_t>(float(value));
}
} // namespace rocjitsu::arith::test
