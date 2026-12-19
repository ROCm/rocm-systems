// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Conversion test inputs, call shapes, modifiers, aliasing, and preservation checks.

#pragma once

#include "common/contracts.h"
#include "common/cpu.h"
#include "common/dpp_reference.h"
#include "common/floating_point.h"
#include "common/integer.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <bit>
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <random>
#include <stdint.h>
#include <type_traits>
#include <vector>

namespace rocjitsu::arith::test {
// A/B/C each have two slots, followed by D. Edge encodings supplement arbitrary
// high-bit draws, so narrow formats, rounding ties and saturation are not rare.
template <int Lanes> Registers<8, Lanes> conversion_inputs(int source_width) {
  Registers<8, Lanes> input;
  std::minstd_rand random;
  const uint32_t edge32[] = {0,           0x80000000U, 1,           0x80000001U,
                             0x3f000000U, 0xbf000000U, 0x3fc00000U, 0xbfc00000U,
                             0x4b800001U, 0x01000001U, 0x4f000000U, 0xcf000000U,
                             0x7f800000U, 0xff800000U, 0x7fc12345U, 0x7f800123U};
  const uint16_t edge16[] = {0,      0x8000, 1,      0x8001, 0x03ff, 0x0400, 0x3800, 0xb800,
                             0x3e00, 0xbe00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e01, 0x7c01};
  const uint64_t edge64[] = {0,
                             0x8000000000000000ULL,
                             1,
                             0x8000000000000001ULL,
                             0x3fe0000000000000ULL,
                             0xbfe0000000000000ULL,
                             0x3ff8000000000000ULL,
                             0xbff8000000000000ULL,
                             0x3ff0000010000000ULL,
                             0x3ff0000010000001ULL,
                             0x41e0000000000000ULL,
                             0xc1e0000000000000ULL,
                             0x7ff0000000000000ULL,
                             0xfff0000000000000ULL,
                             0x7ff8123456789abcULL,
                             0x7ff0000000000123ULL};
  for (int reg = 0; reg < 8; ++reg) {
    for (int lane = 0; lane < Lanes; ++lane) {
      input.v[reg][lane] = random_word(random);
    }
  }
  // Rotate edge encodings between operands so exceptional values do not always
  // coincide, and place them in every 16-lane group rather than only the first.
  // Confining ties, NaNs and saturation to lanes 0-15 would let a backend whose
  // exceptional handling is right in one lane group pass the whole suite.
  for (int reg : {0, 2, 4}) {
    for (int lane = 0; lane < Lanes; ++lane) {
      if (lane >= 16 && lane % 16 >= 10) {
        continue;
      }
      int index = (lane + lane / 16 * 7 + reg * 3) % 16;
      if (source_width == 64) {
        input.v[reg][lane] = uint32_t(edge64[index]);
        input.v[reg + 1][lane] = uint32_t(edge64[index] >> 32);
      } else if (source_width == 16) {
        input.v[reg][lane] = edge16[index] | (uint32_t(edge16[(index + 5) % 16]) << 16);
      } else {
        input.v[reg][lane] = edge32[index];
      }
    }
  }
  return input;
}

// Enumerate individual/combined supported modifiers and optional DPP cases.
inline std::vector<uint64_t> conversion_modes(uint64_t supported, bool dpp) {
  std::vector<uint64_t> result{0};
  for (int bit = 0; bit < 32; ++bit) {
    if (supported & (1ULL << bit)) {
      result.push_back(1ULL << bit);
    }
  }
  if (supported) {
    result.push_back(supported);
  }
  if (dpp) {
    for (uint64_t routing : dpp_modes) {
      result.push_back(routing | supported);
    }
  }
  return result;
}

// Apply the gfx11 guest-policy gate on output scaling to the requested mode.
inline uint32_t conversion_effective_mode(uint64_t flags, uint32_t mode, bool gfx12) {
  if (!gfx12 && ((flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) ||
                 !(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS))) {
    mode &= ~RJ_INTERNAL_ARITH_ALU_OMOD_HALF;
  }
  return mode;
}

// The APIs differ only in operand count and presence of an FP-status output.
// Keep those call-shape details here, while family helpers specify support and
// independently compute the result.
template <typename Call, typename Mask, class... Sources>
int invoke_conversion(Call call, uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d,
                      uint32_t *status, Sources... sources) {
  if constexpr (std::is_invocable_v<Call, uint64_t, Mask, uint64_t, RegisterOperand<uint32_t>,
                                    decltype(RegisterOperand{sources})..., uint32_t *>) {
    return call(flags, exec_mask, mode, RegisterOperand{d}, RegisterOperand{sources}..., status);
  } else {
    return call(flags, exec_mask, mode, RegisterOperand{d}, RegisterOperand{sources}...);
  }
}

// IEEE mode is set as on the capture hardware. A may hold FP64 bits; B and C are passed only to
// multi-source conversions; D seeds the destination bits a conversion preserves. gfx1100 rows pass
// their own IEEE bit and instruction modifiers through expect_captured_conversion_gfx11.
template <int Operands, int OutputWords, typename Call>
void expect_captured_conversion_lane(Call call, uint64_t flags_without_cpu, uint64_t modifiers,
                                     uint64_t a, uint32_t b, uint32_t c, uint64_t d,
                                     uint64_t expected) {
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : hardware_semantics()) {
      SCOPED_TRACE(::testing::Message() << std::hex << cpu << '/' << semantics << '/' << a);
      Registers<8, 32> r;
      r.v[0][0] = uint32_t(a);
      r.v[1][0] = uint32_t(a >> 32);
      r.v[2][0] = b;
      r.v[4][0] = c;
      r.v[6][0] = uint32_t(d);
      r.v[7][0] = uint32_t(d >> 32);
      const uint32_t *const *sources[] = {r.v, r.v + 2, r.v + 4};
      const uint64_t flags = cpu | semantics | flags_without_cpu;
      int error;
      if constexpr (Operands == 1) {
        error =
            invoke_conversion(call, flags, uint32_t(1), modifiers, r.v + 6, nullptr, sources[0]);
      } else if constexpr (Operands == 2) {
        error = invoke_conversion(call, flags, uint32_t(1), modifiers, r.v + 6, nullptr, sources[0],
                                  sources[1]);
      } else {
        error = invoke_conversion(call, flags, uint32_t(1), modifiers, r.v + 6, nullptr, sources[0],
                                  sources[1], sources[2]);
      }
      ASSERT_EQ(error, RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[6][0] | (OutputWords == 2 ? uint64_t(r.v[7][0]) << 32 : uint64_t(0)), expected);
    }
  }
}

template <int Operands, int OutputWords, typename Call>
void expect_captured_conversion(Call call, uint64_t guest_flags, uint64_t a, uint32_t b, uint32_t c,
                                uint64_t d, uint64_t expected) {
  expect_captured_conversion_lane<Operands, OutputWords>(
      call, RJ_INTERNAL_ARITH_FP_IEEE_MODE | guest_flags, 0, a, b, c, d, expected);
}

// One captured gfx1100 lane. mode is the hardware MODE register as in CapturedGfx11: rounding
// in bits 3:0 (FP32 in 1:0, FP16/FP64 in 3:2), denormals in 7:4, DX10_CLAMP in bit 8, IEEE in
// bit 9 and FP16_OVFL in bit 23. Width selects the rounding and denormal fields of the operand
// format that rounds.
template <int Operands, int OutputWords, int Width, typename Call>
void expect_captured_conversion_gfx11(Call call, uint32_t mode, uint64_t modifiers, uint64_t a,
                                      uint32_t b, uint32_t c, uint64_t d, uint64_t expected) {
  constexpr int shift = Width == 32 ? 0 : 2;
  uint64_t flags = uint64_t((mode >> shift) & 3) << 24;
  if (!(mode & 0x100)) {
    flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  }
  if (!(mode & (0x10U << shift))) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
  }
  if (!(mode & (0x20U << shift))) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  }
  if (mode & 0x200) {
    flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;
  }
  if (mode & (1U << 23)) {
    flags |= RJ_INTERNAL_ARITH_FP16_OVFL;
  }
  expect_captured_conversion_lane<Operands, OutputWords>(call, flags, modifiers, a, b, c, d,
                                                         expected);
}

// The references and comparators depend on family policy, but their call
// signatures are common to every conversion. Share the scenario loop across them.
using ConversionReference =
    std::function<uint64_t(uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t)>;
using ConversionCompare = std::function<void(uint64_t, uint64_t, uint64_t, uint32_t)>;

// A narrow conversion shares this memory/semantics contract with widening and
// packing. References return one or two words; comparators own numeric rules.
// Exact entry points without a status parameter accept mode 3 only when status_free;
// status_noop_exact qualifies non-DPP mode-3 calls whose hardware leaves TRAPSTS unchanged.
// reports_status marks entry points that accumulate FP status in mode 3;
// reports_silent qualifies status-parameter entry points that accept mode 3 without reporting.
template <int Lanes, int Operands, int InputWords, int OutputWords, bool Dpp, typename Call>
void check_conversion(Call call, const Registers<8, Lanes> &input,
                      const ConversionReference &reference, const ConversionCompare &compare,
                      uint64_t modifiers, bool exact, uint64_t guest_flags = 0,
                      uint64_t separately_tested_modifiers = 0, bool status_free = true,
                      bool status_noop_exact = false, bool reports_status = false,
                      bool reports_silent = false, bool sample_dpp = Dpp,
                      uint64_t status_unsupported_modifiers = 0, bool dpp_status = true) {
  using Mask = WaveMask<Lanes>;
  using Source = const uint32_t *const *;
  constexpr bool status_parameter =
      Operands == 1 ? std::is_invocable_v<Call, uint64_t, Mask, uint64_t, RegisterOperand<uint32_t>,
                                          RegisterOperand<const uint32_t>, uint32_t *>
      : Operands == 2
          ? std::is_invocable_v<Call, uint64_t, Mask, uint64_t, RegisterOperand<uint32_t>,
                                RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>,
                                uint32_t *>
          : std::is_invocable_v<Call, uint64_t, Mask, uint64_t, RegisterOperand<uint32_t>,
                                RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>,
                                RegisterOperand<const uint32_t>, uint32_t *>;
  auto invoke = [&](uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d, Source a,
                    Source b, Source c, uint32_t *status) {
    if constexpr (Operands == 1) {
      return invoke_conversion(call, flags, exec_mask, mode, d, status, a);
    } else if constexpr (Operands == 2) {
      return invoke_conversion(call, flags, exec_mask, mode, d, status, a, b);
    } else {
      return invoke_conversion(call, flags, exec_mask, mode, d, status, a, b, c);
    }
  };
  expect_alu_invalid_flags<Dpp>(
      [&](uint64_t flags, uint64_t mode) {
        auto r = input;
        uint32_t status = 0x80000055U;
        int error = invoke(flags, ~Mask(0), mode, r.v + 6, r.v, r.v + 2, r.v + 4, &status);
        r.expect_preserved(input, 0, 0);
        EXPECT_EQ(status, 0x80000055U);
        EXPECT_EQ(invoke(flags, ~Mask(0), mode, nullptr, nullptr, nullptr, nullptr, &status),
                  RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
        return error;
      },
      modifiers | separately_tested_modifiers);
  auto modes = conversion_modes(modifiers, sample_dpp);
  auto cpu_levels = supported_cpu_levels();
  // Independent samples of guest policies and modifiers, plus a full-mask
  // scaling witness under every guest policy (RDNA3 gates OMOD on these bits).
  int count = 5 + int(modes.size()) + (guest_flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF ? 16 : 8);
  for (uint64_t cpu : cpu_levels) {
    for (uint64_t semantics : semantics_modes()) {
      for (int scenario = 0; scenario < count; ++scenario) {
        uint64_t mode = scenario < 5 ? 0
                        : scenario < 5 + int(modes.size())
                            ? modes[scenario - 5]
                            : (modifiers & RJ_INTERNAL_ARITH_ALU_OMOD_2);
        int guest =
            scenario >= 5 + int(modes.size()) ? scenario - 5 - int(modes.size()) : scenario % 8;
        if (guest >= 8) {
          mode |= modifiers &
                  RJ_INTERNAL_ARITH_ALU_CLAMP; // Exercise DX10 NaN preservation under CLAMP.
        }
        uint64_t policy = ((guest & 1 ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0) |
                           (guest & 2 ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0) |
                           (guest & 4 ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0) |
                           (guest & 8 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0)) &
                          guest_flags;
        uint64_t flags =
            cpu | semantics | policy | (scenario % 2 ? RJ_INTERNAL_ARITH_FP16_OVFL : 0);
        Mask exec_mask = exec_mask_for_case<Lanes>(scenario < 5                        ? scenario
                                                   : scenario >= 5 + int(modes.size()) ? 0
                                                   : scenario % 2                      ? 0
                                                                                       : 3);
        const bool dpp_mode = (mode & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16)) != 0;
        const bool status_supported =
            (reports_status && (dpp_status || !dpp_mode)) ||
            (status_noop_exact
                 ? (!dpp_mode && !(mode & status_unsupported_modifiers))
                 : ((!status_parameter || reports_silent) && (!exact || status_free)));
        int error =
            semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS &&
                    !status_supported
                ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
            : !exact && (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
                         semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS)
                ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS
                : RJ_INTERNAL_ARITH_SUCCESS;
        SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << scenario);
        // Whole-source aliases and, for wide destinations, overlapping D words.
        for (int alias = 0; alias < Operands + 1 + (OutputWords == 2); ++alias) {
          int offset = alias == 0 ? 6 : alias > Operands ? 0 : 2 * (alias - 1);
          bool repeated = alias > Operands;
          auto r = input;
          uint32_t *d[] = {r.v[offset], r.v[offset + (repeated ? 0 : 1)]};
          // A nonzero sentinel detects unwanted writes when FP status is unused or reporting is
          // rejected.
          uint32_t status = 0x80000055U;
          const bool reporting =
              reports_status &&
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
          uint32_t *status_ptr =
              reporting ||
                      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS ||
                      scenario % 2
                  ? &status
                  : nullptr;
          ASSERT_EQ(invoke(flags, exec_mask, mode, exec_mask ? d : nullptr,
                           exec_mask ? r.v : nullptr, exec_mask ? r.v + 2 : nullptr,
                           exec_mask ? r.v + 4 : nullptr, status_ptr),
                    error);
          if (!reporting || error || !exec_mask) {
            EXPECT_EQ(status, 0x80000055U);
          } else {
            EXPECT_EQ(status & 0xffffff80U, 0x80000000U);
            EXPECT_EQ(status & 0x80000055U, 0x80000055U);
          }
          if (error) {
            r.expect_preserved(input, 0, 0);
            continue;
          }
          r.expect_preserved(input, offset, repeated ? 1 : OutputWords);
          for (int lane = 0; lane < Lanes; ++lane) {
            int source = lane;
            bool write = mode & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16)
                             ? dpp_source(mode, exec_mask, lane, source)
                             : bool((exec_mask >> lane) & 1);
            if (!write) {
              for (int word = 0; word < (repeated ? 1 : OutputWords); ++word) {
                EXPECT_EQ(r.v[offset + word][lane], input.v[offset + word][lane]);
              }
              continue;
            }
            uint64_t a = source < 0 ? 0 : input.v[0][source];
            if constexpr (InputWords == 2) {
              if (source >= 0) {
                a |= uint64_t(input.v[1][source]) << 32;
              }
            }
            uint64_t want = reference(a, input.v[2][lane], input.v[4][lane], input.v[offset][lane],
                                      flags, uint32_t(mode));
            if (repeated) {
              // Only the high result survives; retain the family's NaN rules.
              compare((want & 0xffffffffULL) | (uint64_t(r.v[offset][lane]) << 32), want, flags,
                      uint32_t(mode));
            } else {
              uint64_t actual = r.v[offset][lane];
              if constexpr (OutputWords == 2) {
                actual |= uint64_t(r.v[offset + 1][lane]) << 32;
              }
              compare(actual, want, flags, uint32_t(mode));
            }
          }
        }
      }
    }
  }
}

// Compare raw conversion-result bits exactly.
inline void conversion_bits(uint64_t actual, uint64_t expected, uint64_t, uint32_t) {
  EXPECT_EQ(actual, expected);
}

// These conversions have an inherited correctly-rounded reference, hence zero
// tolerances for finite values. NaN payloads are unspecified in loose mode.
inline void conversion_float(uint64_t actual, uint64_t expected, int width) {
  double a =
      width == 64 ? std::bit_cast<double>(actual) : double(std::bit_cast<float>(uint32_t(actual)));
  double e = width == 64 ? std::bit_cast<double>(expected)
                         : double(std::bit_cast<float>(uint32_t(expected)));
  if (std::isnan(e)) {
    EXPECT_TRUE(std::isnan(a));
    EXPECT_NE(actual & (width == 64 ? 1ULL << 51 : 1ULL << 22), 0ULL);
  } else if (std::isinf(e)) {
    EXPECT_EQ(a, e);
  } else {
    constexpr double atol = 0, rtol = 0;
    EXPECT_LE(std::abs(a - e), atol + rtol * std::abs(e));
    if (e == 0) {
      EXPECT_EQ(std::signbit(a), std::signbit(e));
    }
  }
}
} // namespace rocjitsu::arith::test
