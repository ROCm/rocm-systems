// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Regression witnesses for the CDNA1/2 public API policy, independent of future gfx10 changes.
#include "rj_arith/detail/rj_arith_conversion.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <iterator>
#include <stdint.h>

namespace {
template <typename Call, typename Reference>
void check_policy(Call call, Reference reference, bool status_operand) {
  const uint32_t values[] = {0,          0x80000000, 1,          0x007fffff, 0x3f800000, 0x40000000,
                             0x7f800000, 0xff800000, 0x7fc12345, 0x7f812345, 0xffffffff};
  uint32_t input[2][64];
  uint32_t actual[2][64];
  uint32_t expected[2][64];
  const uint32_t *a[] = {input[0], input[1]};
  uint32_t *d[] = {actual[0], actual[1]};
  uint32_t *e[] = {expected[0], expected[1]};
  for (int word = 0; word < 2; ++word) {
    for (int lane = 0; lane < 64; ++lane) {
      input[word][lane] = values[(lane + word) % std::size(values)];
    }
  }
  for (uint64_t semantics :
       {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
    for (uint64_t mask : {uint64_t(0), uint64_t(0xa5a5a5a55a5a5a5a)}) {
      for (uint64_t controls :
           {uint64_t(0),
            uint64_t(RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                     RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS),
            uint64_t(1) << 63}) {
        for (int word = 0; word < 2; ++word) {
          std::fill_n(actual[word], 64, 0x12345678U);
          std::fill_n(expected[word], 64, 0x12345678U);
        }
        uint32_t status = 0x2468;
        uint32_t reference_status = status;
        uint64_t flags = semantics | controls;
        int result = call(flags, mask, d, a, &status);
        if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
          int expected_result = reference(RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | controls, mask, e, a,
                                          &reference_status);
          EXPECT_EQ(result, expected_result);
        } else {
          EXPECT_EQ(result,
                    semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS &&
                            status_operand
                        ? (controls >> 63 ? reference(flags, 0, nullptr, nullptr, nullptr)
                                          : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS)
                        : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
        }
        EXPECT_EQ(status, reference_status);
        for (int word = 0; word < 2; ++word) {
          EXPECT_TRUE(std::equal(actual[word], actual[word] + 64, expected[word]));
        }
      }
    }
  }
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_u8_f32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_u8_f32_w32_gfx9(flags, mask, 0, d, a, a, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_u8_f32_w32_gfx942(flags, mask, 0, d, a, a, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_u8_f32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_u8_f32_w64_gfx9(flags, mask, 0, d, a, a, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_u8_f32_w64_gfx942(flags, mask, 0, d, a, a, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f16_i16_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_i16_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_i16_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f16_i16_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_i16_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_i16_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f16_u16_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_u16_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_u16_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f16_u16_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_u16_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_u16_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_i16_f16_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i16_f16_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i16_f16_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_i16_f16_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i16_f16_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i16_f16_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_u16_f16_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u16_f16_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u16_f16_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_u16_f16_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u16_f16_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u16_f16_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f16_f32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_f32_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_f32_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f16_f32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_f32_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f16_f32_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f32_f16_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_f16_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_f16_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f32_f16_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_f16_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_f16_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f32_i32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_i32_w32_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_i32_w32(flags, mask, 0, d, a, nullptr);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f32_i32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_i32_w64_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_i32_w64(flags, mask, 0, d, a, nullptr);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f32_u32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_u32_w32_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_u32_w32(flags, mask, 0, d, a, nullptr);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f32_u32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_u32_w64_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_u32_w64(flags, mask, 0, d, a, nullptr);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_i32_f32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i32_f32_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i32_f32_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_i32_f32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i32_f32_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i32_f32_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_u32_f32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u32_f32_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u32_f32_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_u32_f32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u32_f32_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u32_f32_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_floor_i32_f32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_floor_i32_f32_w32(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_floor_i32_f32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_floor_i32_f32_w64(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_nearest_i32_f32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_nearest_i32_f32_w32(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_nearest_i32_f32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_nearest_i32_f32_w64(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f32_f64_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_f64_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_f64_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f32_f64_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_f64_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f32_f64_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f64_f32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_f32_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_f32_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f64_f32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_f32_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_f32_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f64_i32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_i32_w32_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_i32_w32(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f64_i32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_i32_w64_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_i32_w64(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f64_u32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_u32_w32_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_u32_w32(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_f64_u32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_u32_w64_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_f64_u32_w64(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_i32_f64_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i32_f64_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i32_f64_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_i32_f64_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i32_f64_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_i32_f64_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_u32_f64_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u32_f64_w32_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u32_f64_w32_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_u32_f64_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u32_f64_w64_gfx9(flags, mask, 0, d, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_u32_f64_w64_gfx942(flags, mask, 0, d, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_norm_i16_f16_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx942(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_norm_i16_f16_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx942(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_norm_u16_f16_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx942(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_norm_u16_f16_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx9(flags, mask, 0, d, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx942(flags, mask, 0, d, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_norm_i16_f16_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx9(flags, mask, 0, d, a, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx942(flags, mask, 0, d, a, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_norm_i16_f16_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx9(flags, mask, 0, d, a, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx942(flags, mask, 0, d, a, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_norm_u16_f16_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx9(flags, mask, 0, d, a, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx942(flags, mask, 0, d, a, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_norm_u16_f16_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx9(flags, mask, 0, d, a, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx942(flags, mask, 0, d, a, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_norm_i16_f32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx9(flags, mask, 0, d, a, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx942(flags, mask, 0, d, a, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_norm_i16_f32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx9(flags, mask, 0, d, a, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx942(flags, mask, 0, d, a, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_norm_u16_f32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx9(flags, mask, 0, d, a, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx942(flags, mask, 0, d, a, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_norm_u16_f32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx9(flags, mask, 0, d, a, a);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx942(flags, mask, 0, d, a, a);
      },
      false);
}
TEST(OlderCdnaConversionPolicy, v_pack_b32_f16_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_pack_b32_f16_w32_gfx9(flags, mask, 0, d, a, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_pack_b32_f16_w32_gfx942(flags, mask, 0, d, a, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_pack_b32_f16_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_pack_b32_f16_w64_gfx9(flags, mask, 0, d, a, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_pack_b32_f16_w64_gfx942(flags, mask, 0, d, a, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_rtz_f16_f32_w32_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx9(flags, mask, 0, d, a, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx942(flags, mask, 0, d, a, a, status);
      },
      true);
}
TEST(OlderCdnaConversionPolicy, v_cvt_pk_rtz_f16_f32_w64_gfx9) {
  check_policy(
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx9(flags, mask, 0, d, a, a, status);
      },
      [](uint64_t flags, uint64_t mask, uint32_t *const *d, const uint32_t *const *a,
         [[maybe_unused]] uint32_t *status) {
        return rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx942(flags, mask, 0, d, a, a, status);
      },
      true);
}

template <typename Call>
void check_invalid_modifier_before_status(Call call, uint64_t active_mask) {
  uint32_t input[64] = {};
  uint32_t output[64];
  const uint32_t *a[] = {input};
  uint32_t *d[] = {output};
  for (uint64_t mask : {uint64_t(0), active_mask}) {
    std::fill_n(output, 64, 0x12345678U);
    uint32_t status = 0x2468;
    EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, mask,
                   RJ_INTERNAL_ARITH_CVT_SDWA, d, a, a, &status),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(status, 0x2468U);
    for (uint32_t value : output) {
      EXPECT_EQ(value, 0x12345678U);
    }
  }
}

TEST(OlderCdnaConversionPolicy, InvalidPackedRtzModifierBeforeStatusW32) {
  check_invalid_modifier_before_status(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx9,
                                       0x80000001U);
}

TEST(OlderCdnaConversionPolicy, InvalidPackedRtzModifierBeforeStatusW64) {
  check_invalid_modifier_before_status(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx9,
                                       0x8000000180000001ULL);
}

template <typename Call> void check_pack_rejects_dx10_clamp_off(Call call, uint64_t active_mask) {
  uint32_t input[64] = {};
  uint32_t output[64];
  const uint32_t *a[] = {input};
  uint32_t *d[] = {output};
  for (uint64_t semantics :
       {uint64_t(RJ_INTERNAL_ARITH_SEMANTICS_LOOSE),
        uint64_t(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT),
        uint64_t(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS)}) {
    for (uint64_t mask : {uint64_t(0), active_mask}) {
      std::fill_n(output, 64, 0x12345678U);
      uint32_t status = 0x2468U;
      EXPECT_EQ(call(semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, mask, 0, d, a, a, &status),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      EXPECT_EQ(status, 0x2468U);
      for (uint32_t value : output) {
        EXPECT_EQ(value, 0x12345678U);
      }
    }
  }
}

TEST(OlderCdnaConversionPolicy, RejectsDx10ClampOffPackB32F16W32) {
  check_pack_rejects_dx10_clamp_off(rj_internal_arith_v_pack_b32_f16_w32_gfx9, 0x80000001U);
}

TEST(OlderCdnaConversionPolicy, RejectsDx10ClampOffPackB32F16W64) {
  check_pack_rejects_dx10_clamp_off(rj_internal_arith_v_pack_b32_f16_w64_gfx9,
                                    0x8000000180000001ULL);
}
} // namespace
