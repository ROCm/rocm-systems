// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx1250 dual slots retain ordinary arithmetic, with encoding-specific modifiers.

#include "common/cpu.h"
#include "common/integer.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_dual.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_integer.h"
#include "rj_arith/detail/rj_arith_register.h"

#include <functional>
#include <gtest/gtest.h>
#include <random>
#include <stdint.h>
#include <utility>

namespace {

// The ordinary instruction is the inherited model. Check forwarding, masked
// two-register writes, partial overlap and status without duplicating its oracle.
template <typename Dual, typename Ordinary>
void check(Dual dual, Ordinary ordinary,
           uint64_t supported_modifiers = RJ_INTERNAL_ARITH_ALU_NEG_A |
                                          RJ_INTERNAL_ARITH_ALU_NEG_B) {
  using namespace rocjitsu::arith::test;
  Registers<8, 32> input;
  std::minstd_rand random;
  for (int reg = 0; reg < 8; ++reg) {
    for (int lane = 0; lane < 32; ++lane) {
      input.v[reg][lane] = random_word(random);
    }
  }
  input.v[0][2] = 0x7fc12345U;
  input.v[2][3] = 0x7f800000U;
  input.v[0][0] = 1;
  input.v[1][0] = 0x7ff80000U;
  input.v[2][1] = 0;
  input.v[3][1] = 0x7ff00000U;
  for (auto cpu : supported_cpu_levels()) {
    for (auto semantics : semantics_modes()) {
      for (int aliasing_offset : {0, 1, 6}) {
        for (uint64_t modifiers : {uint64_t{0}, supported_modifiers}) {
          SCOPED_TRACE(::testing::Message()
                       << cpu << '/' << semantics << '/' << aliasing_offset << '/' << modifiers);
          auto actual = input, expected = input;
          uint32_t actual_status = 0x80000000U, expected_status = actual_status;
          const uint64_t flags = cpu | semantics;
          const uint32_t exec_mask = 0x55555555U;
          const int wanted =
              ordinary(flags, exec_mask, modifiers, RegisterOperand{expected.v + aliasing_offset},
                       RegisterOperand{expected.v}, RegisterOperand{expected.v + 2},
                       RegisterOperand{expected.v + 4}, &expected_status);
          EXPECT_EQ(dual(flags, exec_mask, modifiers, RegisterOperand{actual.v + aliasing_offset},
                         RegisterOperand{actual.v + 0}, RegisterOperand{actual.v + 2},
                         RegisterOperand{actual.v + 4}, &actual_status),
                    wanted);
          EXPECT_EQ(actual_status, expected_status);
          for (int reg = 0; reg < 8; ++reg) {
            for (int lane = 0; lane < 32; ++lane) {
              EXPECT_EQ(actual.v[reg][lane], expected.v[reg][lane]);
            }
          }
        }
      }
    }
  }
}

// Adapt the binary shape to the shared ternary forwarding check.
template <typename Function> auto binary(Function function) {
  return [function](auto flags, auto exec_mask, auto modifiers, auto d, auto a, auto b, auto,
                    auto state) { return function(flags, exec_mask, modifiers, d, a, b, state); };
}

// A gfx1250 dual ADD-family slot inherits only the gfx12 numerics, so the
// reference never touches status. Mode 3 is unavailable.
template <auto Numeric> auto numeric_slot() {
  return [](uint64_t flags, auto exec, auto mode, auto d, auto a, auto b, auto, auto) {
    if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
    return Numeric(flags, exec, mode, d, a, b, nullptr);
  };
}

// A gfx1250 dual FMA-family slot keeps the gfx12 model in mode 2, which the ordinary entry rejects.
template <typename Gfx12, typename Gfx1250> auto fma_slot(Gfx12 gfx12, Gfx1250 gfx1250) {
  return [gfx12, gfx1250](uint64_t flags, auto... args) {
    if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
      return gfx12(flags, args...);
    }
    return gfx1250(flags, args...);
  };
}

} // namespace

TEST(DualWideGfx1250, Add) {
  check(binary(rj_internal_arith_v_dual_add_f64_w32_gfx1250),
        numeric_slot<rj_internal_arith_v_add_f64_w32_gfx12>());
}

// CDNA5 does not report RDNA4 FP status (#15150 section 8). +inf + -inf raises INVALID through
// the gfx12 entry point, but the gfx1250 slot keeps the seeded flags and rejects mode 3. The
// NaN bits and the explicit mode 2 acceptance match the adapter before RDNA FP64 status.
TEST(DualWideGfx1250, AddKeepsStatusAndRejectsFpStatus) {
  using namespace rocjitsu::arith::test;
  for (auto cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics);
      uint32_t a_lo[32] = {}, a_hi[32] = {}, b_lo[32] = {}, b_hi[32] = {}, d_lo[32], d_hi[32];
      for (int lane = 0; lane < 32; ++lane) {
        d_lo[lane] = d_hi[lane] = 0xdeadbeefU;
      }
      a_hi[0] = 0x7ff00000U;
      b_hi[0] = 0xfff00000U;
      uint32_t *d[] = {d_lo, d_hi};
      const uint32_t *a[] = {a_lo, a_hi};
      const uint32_t *b[] = {b_lo, b_hi};
      uint32_t status = 0x10U;
      const bool reporting =
          semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      EXPECT_EQ(
          rj_internal_arith_v_dual_add_f64_w32_gfx1250(cpu | semantics, 1, 0, d, a, b, &status),
          reporting ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS : RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(d_lo[0], reporting ? 0xdeadbeefU : 0U);
      EXPECT_EQ(d_hi[0], reporting ? 0xdeadbeefU : 0xfff80000U);
      EXPECT_EQ(d_hi[1], 0xdeadbeefU);
      EXPECT_EQ(status, 0x10U);
    }
  }
}
TEST(DualWideGfx1250, Mul) {
  check(binary(rj_internal_arith_v_dual_mul_f64_w32_gfx1250),
        binary(rj_internal_arith_v_mul_f64_w32_gfx1250));
}
TEST(DualWideGfx1250, MinNum) {
  check(binary(rj_internal_arith_v_dual_min_num_f64_w32_gfx1250),
        binary(rj_internal_arith_v_min_num_f64_w32_gfx1250));
}
TEST(DualWideGfx1250, MaxNum) {
  check(binary(rj_internal_arith_v_dual_max_num_f64_w32_gfx1250),
        binary(rj_internal_arith_v_max_num_f64_w32_gfx1250));
}
TEST(DualWideGfx1250, Fma) {
  check(rj_internal_arith_v_dual_fma_f64_w32_gfx1250, rj_internal_arith_v_fma_f64_w32_gfx1250);
}

TEST(DualGfx1250, AddF32) {
  check(binary(rj_internal_arith_v_dual_add_f32_w32_gfx1250),
        numeric_slot<rj_internal_arith_v_add_f32_w32_gfx12>());
}

TEST(DualGfx1250, SubF32) {
  check(binary(rj_internal_arith_v_dual_sub_f32_w32_gfx1250),
        numeric_slot<rj_internal_arith_v_sub_f32_w32_gfx12>());
}

TEST(DualGfx1250, SubrevF32) {
  check(binary(rj_internal_arith_v_dual_subrev_f32_w32_gfx1250),
        numeric_slot<rj_internal_arith_v_subrev_f32_w32_gfx12>());
}

TEST(DualGfx1250, MulF32) {
  check(binary(rj_internal_arith_v_dual_mul_f32_w32_gfx1250),
        binary(rj_internal_arith_v_mul_f32_w32_gfx1250));
}

TEST(DualGfx1250, MulDx9ZeroF32) {
  check(binary(rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx1250),
        binary(rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx1250));
}

TEST(DualGfx1250, MinNumF32) {
  check(binary(rj_internal_arith_v_dual_min_num_f32_w32_gfx1250),
        binary(rj_internal_arith_v_min_num_f32_w32_gfx1250));
}

TEST(DualGfx1250, MaxNumF32) {
  check(binary(rj_internal_arith_v_dual_max_num_f32_w32_gfx1250),
        binary(rj_internal_arith_v_max_num_f32_w32_gfx1250));
}

// gfx1250 selection keeps the numeric-only CDNA5 policy: a signaling NaN beside 1.0
// selects 1.0 without raising INVALID, and explicit status reporting is refused.
TEST(DualGfx1250, NumericSelectionDoesNotReport) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 =
      int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
              RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>, uint32_t *);
  using Function = CaseCall32;
  const struct {
    Function function;
    bool wide;
  } cases[] = {
      {register_case<CaseCall32, rj_internal_arith_v_dual_min_num_f32_w32_gfx1250>, false},
      {register_case<CaseCall32, rj_internal_arith_v_dual_max_num_f32_w32_gfx1250>, false},
      {register_case<CaseCall32, rj_internal_arith_v_dual_min_num_f64_w32_gfx1250>, true},
      {register_case<CaseCall32, rj_internal_arith_v_dual_max_num_f64_w32_gfx1250>, true},
  };
  for (const auto &test : cases) {
    for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
      const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      SCOPED_TRACE(::testing::Message() << test.wide << '/' << cpu << '/' << semantics);
      uint32_t a[2][32] = {}, b[2][32] = {}, d[2][32] = {};
      // FP32 uses word 0 only; FP64 is {low, high}.
      a[0][0] = test.wide ? 1U : 0x7f800001U;
      a[1][0] = test.wide ? 0x7ff00000U : 0U;
      b[0][0] = test.wide ? 0U : 0x3f800000U;
      b[1][0] = test.wide ? 0x3ff00000U : 0U;
      d[0][0] = d[1][0] = 0xa5a5a5a5U;
      const uint32_t *source_a[] = {a[0], a[1]}, *source_b[] = {b[0], b[1]};
      uint32_t *destination[] = {d[0], d[1]};
      uint32_t status = 0x10U;
      const bool mode3 = semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      EXPECT_EQ(test.function(cpu | semantics, 1, 0, destination, source_a, source_b, &status),
                mode3 ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS : RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x10U);
      EXPECT_EQ(d[0][0], mode3 ? 0xa5a5a5a5U : test.wide ? 0U : 0x3f800000U);
      EXPECT_EQ(d[1][0], mode3 || !test.wide ? 0xa5a5a5a5U : 0x3ff00000U);
    }
  }
}

TEST(DualGfx1250, FmaF32) {
  check(rj_internal_arith_v_dual_fma_f32_w32_gfx1250,
        fma_slot(rj_internal_arith_v_fma_f32_w32_gfx12, rj_internal_arith_v_fma_f32_w32_gfx1250));
}

TEST(DualGfx1250, FmacF32) {
  auto adapt = [](auto function) {
    return [function](auto f, auto e, auto m, auto d, auto a, auto b, [[maybe_unused]] auto c,
                      auto state) { return function(f, e, m, d, a, b, state); };
  };
  check(adapt(rj_internal_arith_v_dual_fmac_f32_w32_gfx1250),
        adapt(fma_slot(rj_internal_arith_v_fmac_f32_w32_gfx12,
                       rj_internal_arith_v_fmac_f32_w32_gfx1250)));
}

TEST(DualGfx1250, SubNcU32) {
  auto adapt = [](auto function) {
    return [function](auto f, auto e, auto m, auto d, auto a, auto b, auto, auto) {
      return function(f, e, m, d, a, b);
    };
  };
  check(adapt(rj_internal_arith_v_dual_sub_nc_u32_w32), adapt(rj_internal_arith_v_sub_nc_u32_w32),
        0);
}

TEST(DualGfx1250, LshrrevB32) {
  auto adapt = [](auto function) {
    return [function](auto f, auto e, auto m, auto d, auto a, auto b, auto, auto) {
      return function(f, e, m, d, a, b);
    };
  };
  check(adapt(rj_internal_arith_v_dual_lshrrev_b32_w32), adapt(rj_internal_arith_v_lshrrev_b32_w32),
        0);
}

TEST(DualGfx1250, AshrrevI32) {
  auto adapt = [](auto function) {
    return [function](auto f, auto e, auto m, auto d, auto a, auto b, auto, auto) {
      return function(f, e, m, d, a, b);
    };
  };
  check(adapt(rj_internal_arith_v_dual_ashrrev_i32_w32), adapt(rj_internal_arith_v_ashrrev_i32_w32),
        0);
}

TEST(DualGfx1250, MinI32) {
  auto adapt = [](auto function) {
    return [function](auto f, auto e, auto m, auto d, auto a, auto b, auto, auto) {
      return function(f, e, m, d, a, b);
    };
  };
  check(adapt(rj_internal_arith_v_dual_min_i32_w32), adapt(rj_internal_arith_v_min_i32_w32), 0);
}

TEST(DualGfx1250, MaxI32) {
  auto adapt = [](auto function) {
    return [function](auto f, auto e, auto m, auto d, auto a, auto b, auto, auto) {
      return function(f, e, m, d, a, b);
    };
  };
  check(adapt(rj_internal_arith_v_dual_max_i32_w32), adapt(rj_internal_arith_v_max_i32_w32), 0);
}

TEST(DualGfx1250, Bitop2) {
  check([](auto f, auto e, auto m, auto d, auto a, auto b, auto,
           auto) { return rj_internal_arith_v_dual_bitop2_b32_w32(f, e, m, d, a, b); },
        [](auto f, auto e, auto m, auto d, auto a, auto b, auto, auto) {
          const uint32_t zero[32] = {};
          const uint32_t *c = zero;
          return rj_internal_arith_v_bitop3_b32_w32(f, e, m, d, a, b, c);
        },
        0x96);
}

TEST(DualGfx1250, Cndmask) {
  auto adapt = [](auto function) {
    return [function](auto f, auto e, auto m, auto d, auto a, auto b, auto, auto) {
      return function(f, e, m, d, a, b, 0xccccccccU);
    };
  };
  check(adapt(rj_internal_arith_v_dual_cndmask_b32_w32_gfx1250),
        adapt(rj_internal_arith_v_cndmask_b32_w32));
}

// Ordinary gfx1250 FMA entries reject mode 2 and mode 3 before writing; VOPD slots keep mode 2.
TEST(DualGfx1250, FmaStatusPolicyAndNumericModes) {
  using namespace rocjitsu::arith::test;
  Registers<4, 32> r;
  r.v[0][0] = 0;
  r.v[1][0] = 0x7f800000u;
  r.v[2][0] = 0;
  auto check = [&](auto call, bool dual) {
    for (auto flags : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                       RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      const bool strict = flags == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
      const int wanted = strict ? (dual ? RJ_INTERNAL_ARITH_SUCCESS
                                        : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS)
                                : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
      SCOPED_TRACE(::testing::Message() << flags << '/' << dual);
      uint32_t status = 0x80000010u;
      r.v[3][0] = 0x12345678u;
      EXPECT_EQ(call(flags, &status), wanted);
      EXPECT_EQ(r.v[3][0], wanted == RJ_INTERNAL_ARITH_SUCCESS ? 0xffc00000u : 0x12345678u);
      EXPECT_EQ(status, 0x80000010u);
    }
  };
  check(
      [&](auto f, auto s) {
        return rj_internal_arith_v_fma_f32_w32_gfx1250(f, 1, 0, r.v[3], r.v[0], r.v[1], r.v[2], s);
      },
      false);
  check(
      [&](auto f, auto s) {
        return rj_internal_arith_v_dual_fma_f32_w32_gfx1250(f, 1, 0, r.v[3], r.v[0], r.v[1], r.v[2],
                                                            s);
      },
      true);
  for (bool dual : {false, true}) {
    auto fmac = dual ? rj_internal_arith_v_dual_fmac_f32_w32_gfx1250
                     : rj_internal_arith_v_fmac_f32_w32_gfx1250;
    check([&](auto f, auto s) { return fmac(f, 1, 0, r.v[3], r.v[0], r.v[1], s); }, dual);
    auto fmaak = dual ? rj_internal_arith_v_dual_fmaak_f32_w32_gfx1250
                      : rj_internal_arith_v_fmaak_f32_w32_gfx1250;
    check([&](auto f, auto s) { return fmaak(f, 1, 0, r.v[3], r.v[0], r.v[1], 0, s); }, dual);
    auto fmamk = dual ? rj_internal_arith_v_dual_fmamk_f32_w32_gfx1250
                      : rj_internal_arith_v_fmamk_f32_w32_gfx1250;
    check([&](auto f, auto s) { return fmamk(f, 1, 0, r.v[3], r.v[0], 0x7f800000u, r.v[2], s); },
          dual);
  }
}

// Every ordinary gfx1250 FMA entry rejects modes 2 and 3 before touching the destination.
TEST(DualGfx1250, OrdinaryFmaRejectsStrictModes) {
  using namespace rocjitsu::arith::test;
  Registers<4, 64> r;
  r.v[0][0] = 0x40004000u;
  r.v[1][0] = 0x42004200u;
  r.v[2][0] = 0x3c003c00u;
  const uint32_t *a = r.v[0], *b = r.v[1], *c = r.v[2];
  uint32_t *d = r.v[3];
  const std::pair<const char *, std::function<int(uint64_t, uint32_t *)>> calls[] = {
      {"fma_f16_w32",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_fma_f16_w32_gfx1250(f, 1, 0, d, a, b, c, s);
       }},
      {"fma_f16_w64",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_fma_f16_w64_gfx1250(f, 1, 0, d, a, b, c, s);
       }},
      {"fma_f32_w32",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_fma_f32_w32_gfx1250(f, 1, 0, d, a, b, c, s);
       }},
      {"fma_f32_w64",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_fma_f32_w64_gfx1250(f, 1, 0, d, a, b, c, s);
       }},
      {"fmac_f32_w32",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_fmac_f32_w32_gfx1250(f, 1, 0, d, a, b, s);
       }},
      {"fmac_f32_w64",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_fmac_f32_w64_gfx1250(f, 1, 0, d, a, b, s);
       }},
      {"fmamk_f32_w32",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_fmamk_f32_w32_gfx1250(f, 1, 0, d, a, 0x40400000u, b, s);
       }},
      {"fmamk_f32_w64",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_fmamk_f32_w64_gfx1250(f, 1, 0, d, a, 0x40400000u, b, s);
       }},
      {"fmaak_f32_w32",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_fmaak_f32_w32_gfx1250(f, 1, 0, d, a, b, 0x3f800000u, s);
       }},
      {"fmaak_f32_w64",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_fmaak_f32_w64_gfx1250(f, 1, 0, d, a, b, 0x3f800000u, s);
       }},
      {"pk_fma_f16_w32",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_pk_fma_f16_w32_gfx1250(f, 1, 0, d, a, b, c, s);
       }},
      {"pk_fma_f16_w64",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_pk_fma_f16_w64_gfx1250(f, 1, 0, d, a, b, c, s);
       }},
      {"pk_fmac_f16_w32",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_pk_fmac_f16_w32_gfx1250(f, 1, 0, d, a, b, s);
       }},
      {"pk_fmac_f16_w64",
       [&](uint64_t f, uint32_t *s) {
         return rj_internal_arith_v_pk_fmac_f16_w64_gfx1250(f, 1, 0, d, a, b, s);
       }},
  };
  for (const auto &[name, call] : calls) {
    for (auto flags : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                       RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      SCOPED_TRACE(::testing::Message() << name << '/' << flags);
      uint32_t status = 0x80000010u;
      r.v[3][0] = 0x3c003c00u;
      EXPECT_EQ(call(flags, &status), flags == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT
                                          ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS
                                          : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      EXPECT_EQ(r.v[3][0], 0x3c003c00u);
      EXPECT_EQ(status, 0x80000010u);
    }
    uint32_t status = 0x80000010u;
    r.v[3][0] = 0x3c003c00u;
    EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, &status),
              RJ_INTERNAL_ARITH_SUCCESS)
        << name;
    EXPECT_NE(r.v[3][0], 0x3c003c00u) << name;
  }
}
