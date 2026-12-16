// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for legacy three-input FP min/max/median.

#include "common/cpu.h"
#include "common/registers.h"
#include "fp/reference.h"
#include "fp/selection_test.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMin3F16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 3>(
      rj_internal_arith_v_min3_f16_w32, [](double x, double y, double z) {
        return rocjitsu::arith::test::select_fp(
            rocjitsu::arith::test::select_fp(x, y, false, false), z, false, false);
      });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMin3F16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 3>(
      rj_internal_arith_v_min3_f16_w64, [](double x, double y, double z) {
        return rocjitsu::arith::test::select_fp(
            rocjitsu::arith::test::select_fp(x, y, false, false), z, false, false);
      });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMin3F32W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<32, 32, 3>(
      rj_internal_arith_v_min3_f32_w32, [](double x, double y, double z) {
        return rocjitsu::arith::test::select_fp(
            rocjitsu::arith::test::select_fp(x, y, false, false), z, false, false);
      });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMin3F32W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<32, 64, 3>(
      rj_internal_arith_v_min3_f32_w64, [](double x, double y, double z) {
        return rocjitsu::arith::test::select_fp(
            rocjitsu::arith::test::select_fp(x, y, false, false), z, false, false);
      });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMax3F16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 3>(
      rj_internal_arith_v_max3_f16_w32, [](double x, double y, double z) {
        return rocjitsu::arith::test::select_fp(rocjitsu::arith::test::select_fp(x, y, true, false),
                                                z, true, false);
      });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMax3F16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 3>(
      rj_internal_arith_v_max3_f16_w64, [](double x, double y, double z) {
        return rocjitsu::arith::test::select_fp(rocjitsu::arith::test::select_fp(x, y, true, false),
                                                z, true, false);
      });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMax3F32W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<32, 32, 3>(
      rj_internal_arith_v_max3_f32_w32, [](double x, double y, double z) {
        return rocjitsu::arith::test::select_fp(rocjitsu::arith::test::select_fp(x, y, true, false),
                                                z, true, false);
      });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMax3F32W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<32, 64, 3>(
      rj_internal_arith_v_max3_f32_w64, [](double x, double y, double z) {
        return rocjitsu::arith::test::select_fp(rocjitsu::arith::test::select_fp(x, y, true, false),
                                                z, true, false);
      });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMed3F16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 3>(
      rj_internal_arith_v_med3_f16_w32,
      [](double x, double y, double z) { return rocjitsu::arith::test::median_fp(x, y, z); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMed3F16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 3>(
      rj_internal_arith_v_med3_f16_w64,
      [](double x, double y, double z) { return rocjitsu::arith::test::median_fp(x, y, z); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMed3F32W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<32, 32, 3>(
      rj_internal_arith_v_med3_f32_w32,
      [](double x, double y, double z) { return rocjitsu::arith::test::median_fp(x, y, z); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpMed3F32W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<32, 64, 3>(
      rj_internal_arith_v_med3_f32_w64,
      [](double x, double y, double z) { return rocjitsu::arith::test::median_fp(x, y, z); });
}

// Inherited rocjitsu RDNA3 policy distinguishes -0 from +0 when selecting a median.
TEST(FpLegacyMedian, SignedZeroOrdering) {
  const struct {
    decltype(&rj_internal_arith_v_med3_f32_w32) call;
    uint32_t negative_zero, negative_one;
  } cases[] = {{rj_internal_arith_v_med3_f16_w32, 0x8000U, 0xbc00U},
               {rj_internal_arith_v_med3_f32_w32, 0x80000000U, 0xbf800000U}};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (const auto &sample : cases) {
      rocjitsu::arith::test::Registers<4, 32> r;
      for (int lane = 0; lane < 32; ++lane) {
        r.v[0][lane] = sample.negative_zero;
        r.v[1][lane] = sample.negative_one;
        r.v[2][lane] = 0;
        r.v[3][lane] = 0;
      }
      ASSERT_EQ(sample.call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 0xffffffffU, 0, r.v + 3, r.v,
                            r.v + 1, r.v + 2, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(r.v[3][lane], sample.negative_zero);
      }
    }
  }
}

// The inherited legacy FP16 model rounds OMOD overflow using the guest mode.
TEST(FpTernaryF16, GuestOmodRounding) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t rounding :
         {uint64_t(0), RJ_INTERNAL_ARITH_FP_ROUND_DOWN, RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
      Registers<4, 32> r;
      r.v[0][0] = r.v[1][0] = r.v[2][0] = 0x7bff;
      ASSERT_EQ(rj_internal_arith_v_min3_f16_w32(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE |
                        RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | rounding,
                    1, RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v + 3, r.v, r.v + 1, r.v + 2, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(read_fp(r.v + 3, 0, 16), rounding ? 0x7bffU : 0x7c00U);
    }
  }
}

// Selected cases from rocjitsu's median NaN tests; avoid an exhaustive encoding sweep.
TEST(FpLegacyMedian, NanSourcePriority) {
  using namespace rocjitsu::arith::test;
  const uint32_t cases[][4] = {{0x40000000, 0x3f800000, 0x7fc00003, 0x3f800000},
                               {0x7fc00001, 0x7fc00002, 0x7fc00003, 0x7fc00001},
                               {0x3f800000, 0x40000000, 0x7f800123, 0x7fc00123}};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (const auto &sample : cases) {
      Registers<4, 32> r;
      for (int reg = 0; reg < 3; ++reg) {
        r.v[reg][0] = sample[reg];
      }
      ASSERT_EQ(
          rj_internal_arith_v_med3_f32_w32(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                                               RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                           1, 0, r.v + 3, r.v, r.v + 1, r.v + 2, nullptr),
          RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], sample[3]);
    }
  }
}

// The second selection receives the actual first-stage result. IEEE=1 quiets
// sNaN in the legacy first stage, while IEEE=0 selects the finite subnormal.
TEST(SelectionRdnaStatus, CapturedFp32Intermediate) {
  std::array<uint32_t, 64> x{}, y{}, z{}, result{};
  const uint32_t *a = x.data(), *b = y.data(), *c = z.data();
  uint32_t *d = result.data();
  y[63] = 1;
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (auto sample : std::array<std::array<uint32_t, 3>, 3>{
             {{0x7fc00001, 1, 2}, {0x7f800001, 0, 3}, {0x7f800001, 1, 1}}}) {
      x[63] = sample[0];
      uint32_t causes = 0x100;
      ASSERT_EQ(rj_internal_arith_v_min3_f32_w64_gfx10(
                    cpu | semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                        (sample[1] ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0),
                    uint64_t(1) << 63, 0, &d, &a, &b, &c, &causes),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(causes, 0x100u | sample[2]);
      causes = 0x100;
      ASSERT_EQ(rj_internal_arith_v_min3_num_f32_w64_gfx12(cpu | semantics, uint64_t(1) << 63, 0,
                                                           &d, &a, &b, &c, &causes),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(causes, 0x100u | (x[63] == 0x7fc00001 ? 2u : 3u));
    }
  }
}

// gfx1201 MODE=0xf0, all denormals kept. These independent capture points
// distinguish the stage priorities, width, and the precedence of sNaN over OMOD.
TEST(FpRdnaTernaryStatus, CapturedStagePriorityAndScaling) {
  using Entry = decltype(&rj_internal_arith_v_max3_num_f16_w32_gfx12);
  struct Case {
    Entry entry;
    uint32_t x, y, z, modifiers, value, causes;
  };
  const Case cases[] = {
      {rj_internal_arith_v_maximum3_f16_w32_gfx12, 0x3c00, 1, 0x7c00, 0, 0x7c00, 2},
      {rj_internal_arith_v_maximum3_f32_w32_gfx12, 0x3f800000, 1, 0x7f800000, 0, 0x7f800000, 0},
      {rj_internal_arith_v_max3_num_f16_w32_gfx12, 0x7c01, 1, 0x3c00, 0, 0x3c00, 1},
      {rj_internal_arith_v_max3_num_f32_w32_gfx12, 0x7f800001, 1, 0x3f800000, 0, 0x3f800000, 3},
      {rj_internal_arith_v_max3_num_f16_w32_gfx12, 0x7bff, 1, 0x3c00, RJ_INTERNAL_ARITH_ALU_OMOD_2,
       0x7c00, 10},
      {rj_internal_arith_v_max3_num_f16_w32_gfx12, 0x7bff, 1, 0x7c01, RJ_INTERNAL_ARITH_ALU_OMOD_2,
       0x7c00, 3},
  };
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (const auto &row : cases) {
      uint32_t x[32]{}, y[32]{}, z[32]{}, result[32]{};
      x[17] = row.x;
      y[17] = row.y;
      z[17] = row.z;
      x[3] = 0x7f800001; // Inactive poison.
      const uint32_t *a = x, *b = y, *c = z;
      uint32_t *d = result, status = 0x40;
      ASSERT_EQ(row.entry(cpu | policy, 1U << 17, row.modifiers, &d, &a, &b, &c, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x40u | row.causes);
      EXPECT_EQ(result[17], row.value);
      EXPECT_EQ(result[3], 0u);
    }
  }
}

TEST(FpRdnaTernaryStatus, Wave64DppUsesRoutedFirstSourceInActiveRows) {
  // At lane 33, ROW_SHR:1 with FI reads lane 32 despite EXEC_LO=0 and lane 32 inactive.
  constexpr uint64_t route = RJ_INTERNAL_ARITH_DPP16 | RJ_INTERNAL_ARITH_DPP_FI |
                             (uint64_t{0x111} << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                             RJ_INTERNAL_ARITH_DPP_BANK_MASK;
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (unsigned rows : {1u, 4u}) {
      uint32_t x[64]{}, y[64]{}, z[64]{};
      x[32] = 0x7f800001;
      x[33] = 0xdeadbeef;
      y[33] = 0x3f800000;
      z[33] = 0x40000000;
      const uint32_t *a = x, *b = y, *c = z;
      uint32_t *d = x, causes = 0x40;
      ASSERT_EQ(rj_internal_arith_v_max3_num_f32_w64_gfx12(
                    cpu | semantics, uint64_t{1} << 33,
                    route | (uint64_t{rows} << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT), &d, &a, &b, &c,
                    &causes),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(x[33], rows == 4 ? 0x40000000u : 0xdeadbeefu);
      EXPECT_EQ(x[32], 0x7f800001u);
      EXPECT_EQ(causes, rows == 4 ? 0x41u : 0x40u);
    }
  }
}
