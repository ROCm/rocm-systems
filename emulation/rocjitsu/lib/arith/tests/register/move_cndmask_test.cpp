// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for whole-word and selected-halfword register moves.

#include "register/helpers.h"
#include "rj_arith/detail/rj_arith_register.h"
#include "rj_cpu/rj_cpu.h"

// Check register routing and preservation of unselected destination data.
TEST(RegisterVMovB32W32, Arithmetic) {
  rocjitsu::arith::test::check_register<32, true>(
      [](auto f, auto e, auto m, auto &r, int d, int) {
        return rj_internal_arith_v_mov_b32_w32(f, e, m, r.v[d], r.v[0]);
      },
      [](auto &out, const auto &in, auto e, auto m, int d, int) {
        for (int lane = 0; lane < 32; ++lane) {
          int source = lane;
          if (((m & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16))
                   ? rocjitsu::arith::test::dpp_source(m, e, lane, source)
                   : bool((e >> lane) & 1))) {
            out.v[d][lane] = rocjitsu::arith::test::moved_word(source < 0 ? 0 : in.v[0][source],
                                                               in.v[d][lane], m, false);
          }
        }
      },
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A);
}

// Check register routing and preservation of unselected destination data.
TEST(RegisterVCndmaskB32W32, Arithmetic) {
  rocjitsu::arith::test::check_register<32, true>(
      [](auto f, auto e, auto m, auto &r, int d, int s) {
        return rj_internal_arith_v_cndmask_b32_w32(
            f, e, m, r.v[d], r.v[0], r.v[1], rocjitsu::arith::test::exec_mask_for_case<32>(s + 2));
      },
      [](auto &out, const auto &in, auto e, auto m, int d, int s) {
        auto condition = rocjitsu::arith::test::exec_mask_for_case<32>(s + 2);
        for (int lane = 0; lane < 32; ++lane) {
          int source = lane;
          if (!((m & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16))
                    ? rocjitsu::arith::test::dpp_source(m, e, lane, source)
                    : bool((e >> lane) & 1))) {
            continue;
          }
          bool b = (condition >> lane) & 1;
          uint32_t word = b ? in.v[1][lane] : source < 0 ? 0 : in.v[0][source];
          uint64_t select = m & (RJ_INTERNAL_ARITH_ALU_HIGH_D);
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_NEG_B : RJ_INTERNAL_ARITH_ALU_NEG_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_NEG_A;
          }
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_ABS_B : RJ_INTERNAL_ARITH_ALU_ABS_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_ABS_A;
          }
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_HIGH_B : RJ_INTERNAL_ARITH_ALU_HIGH_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_HIGH_A;
          }
          out.v[d][lane] = rocjitsu::arith::test::moved_word(word, in.v[d][lane], select, false);
        }
      },
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_ABS_A |
          RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_CLAMP);
}

// Check register routing and preservation of unselected destination data.
TEST(RegisterVMovB16W32, Arithmetic) {
  rocjitsu::arith::test::check_register<32, true>(
      [](auto f, auto e, auto m, auto &r, int d, int) {
        return rj_internal_arith_v_mov_b16_w32(f, e, m, r.v[d], r.v[0]);
      },
      [](auto &out, const auto &in, auto e, auto m, int d, int) {
        for (int lane = 0; lane < 32; ++lane) {
          int source = lane;
          if (((m & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16))
                   ? rocjitsu::arith::test::dpp_source(m, e, lane, source)
                   : bool((e >> lane) & 1))) {
            out.v[d][lane] = rocjitsu::arith::test::moved_word(source < 0 ? 0 : in.v[0][source],
                                                               in.v[d][lane], m, true);
          }
        }
      },
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_HIGH_A |
          RJ_INTERNAL_ARITH_ALU_HIGH_D | RJ_INTERNAL_ARITH_ALU_OMOD_HALF |
          RJ_INTERNAL_ARITH_ALU_CLAMP);
}

// Check register routing and preservation of unselected destination data.
TEST(RegisterVCndmaskB16W32, Arithmetic) {
  rocjitsu::arith::test::check_register<32, true>(
      [](auto f, auto e, auto m, auto &r, int d, int s) {
        return rj_internal_arith_v_cndmask_b16_w32(
            f, e, m, r.v[d], r.v[0], r.v[1], rocjitsu::arith::test::exec_mask_for_case<32>(s + 2));
      },
      [](auto &out, const auto &in, auto e, auto m, int d, int s) {
        auto condition = rocjitsu::arith::test::exec_mask_for_case<32>(s + 2);
        for (int lane = 0; lane < 32; ++lane) {
          int source = lane;
          if (!((m & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16))
                    ? rocjitsu::arith::test::dpp_source(m, e, lane, source)
                    : bool((e >> lane) & 1))) {
            continue;
          }
          bool b = (condition >> lane) & 1;
          uint32_t word = b ? in.v[1][lane] : source < 0 ? 0 : in.v[0][source];
          uint64_t select = m & (RJ_INTERNAL_ARITH_ALU_HIGH_D);
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_NEG_B : RJ_INTERNAL_ARITH_ALU_NEG_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_NEG_A;
          }
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_ABS_B : RJ_INTERNAL_ARITH_ALU_ABS_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_ABS_A;
          }
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_HIGH_B : RJ_INTERNAL_ARITH_ALU_HIGH_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_HIGH_A;
          }
          out.v[d][lane] = rocjitsu::arith::test::moved_word(word, in.v[d][lane], select, true);
        }
      },
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_ABS_A |
          RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_HIGH_A |
          RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_D);
}

// Check register routing and preservation of unselected destination data.
TEST(RegisterVMovB32W64, Arithmetic) {
  rocjitsu::arith::test::check_register<64, true>(
      [](auto f, auto e, auto m, auto &r, int d, int) {
        return rj_internal_arith_v_mov_b32_w64(f, e, m, r.v[d], r.v[0]);
      },
      [](auto &out, const auto &in, auto e, auto m, int d, int) {
        for (int lane = 0; lane < 64; ++lane) {
          int source = lane;
          if (((m & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16))
                   ? rocjitsu::arith::test::dpp_source(m, e, lane, source)
                   : bool((e >> lane) & 1))) {
            out.v[d][lane] = rocjitsu::arith::test::moved_word(source < 0 ? 0 : in.v[0][source],
                                                               in.v[d][lane], m, false);
          }
        }
      },
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A);
}

// Each half-copy must preserve the other 32 destination lanes.
TEST(RegisterVMovB32W64, MovesOneHalf) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t mask : {uint64_t{UINT32_MAX}, uint64_t{UINT32_MAX} << 32}) {
      rocjitsu::arith::test::Registers<2, 64> regs;
      for (unsigned lane = 0; lane < 64; ++lane) {
        regs.v[0][lane] = lane;
        regs.v[1][lane] = 64 + lane;
      }
      ASSERT_EQ(rj_internal_arith_v_mov_b32_w64(cpu, mask, 0, regs.v[1], regs.v[0]),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (unsigned lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(regs.v[1][lane], ((mask >> lane) & 1) ? lane : 64 + lane);
      }
    }
  }
}

// Check register routing and preservation of unselected destination data.
TEST(RegisterVCndmaskB32W64, Arithmetic) {
  rocjitsu::arith::test::check_register<64, true>(
      [](auto f, auto e, auto m, auto &r, int d, int s) {
        return rj_internal_arith_v_cndmask_b32_w64(
            f, e, m, r.v[d], r.v[0], r.v[1], rocjitsu::arith::test::exec_mask_for_case<64>(s + 2));
      },
      [](auto &out, const auto &in, auto e, auto m, int d, int s) {
        auto condition = rocjitsu::arith::test::exec_mask_for_case<64>(s + 2);
        for (int lane = 0; lane < 64; ++lane) {
          int source = lane;
          if (!((m & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16))
                    ? rocjitsu::arith::test::dpp_source(m, e, lane, source)
                    : bool((e >> lane) & 1))) {
            continue;
          }
          bool b = (condition >> lane) & 1;
          uint32_t word = b ? in.v[1][lane] : source < 0 ? 0 : in.v[0][source];
          uint64_t select = m & (RJ_INTERNAL_ARITH_ALU_HIGH_D);
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_NEG_B : RJ_INTERNAL_ARITH_ALU_NEG_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_NEG_A;
          }
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_ABS_B : RJ_INTERNAL_ARITH_ALU_ABS_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_ABS_A;
          }
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_HIGH_B : RJ_INTERNAL_ARITH_ALU_HIGH_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_HIGH_A;
          }
          out.v[d][lane] = rocjitsu::arith::test::moved_word(word, in.v[d][lane], select, false);
        }
      },
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_ABS_A |
          RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_CLAMP);
}

// Check register routing and preservation of unselected destination data.
TEST(RegisterVMovB16W64, Arithmetic) {
  rocjitsu::arith::test::check_register<64, true>(
      [](auto f, auto e, auto m, auto &r, int d, int) {
        return rj_internal_arith_v_mov_b16_w64(f, e, m, r.v[d], r.v[0]);
      },
      [](auto &out, const auto &in, auto e, auto m, int d, int) {
        for (int lane = 0; lane < 64; ++lane) {
          int source = lane;
          if (((m & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16))
                   ? rocjitsu::arith::test::dpp_source(m, e, lane, source)
                   : bool((e >> lane) & 1))) {
            out.v[d][lane] = rocjitsu::arith::test::moved_word(source < 0 ? 0 : in.v[0][source],
                                                               in.v[d][lane], m, true);
          }
        }
      },
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_HIGH_A |
          RJ_INTERNAL_ARITH_ALU_HIGH_D | RJ_INTERNAL_ARITH_ALU_OMOD_HALF |
          RJ_INTERNAL_ARITH_ALU_CLAMP);
}

// Check register routing and preservation of unselected destination data.
TEST(RegisterVCndmaskB16W64, Arithmetic) {
  rocjitsu::arith::test::check_register<64, true>(
      [](auto f, auto e, auto m, auto &r, int d, int s) {
        return rj_internal_arith_v_cndmask_b16_w64(
            f, e, m, r.v[d], r.v[0], r.v[1], rocjitsu::arith::test::exec_mask_for_case<64>(s + 2));
      },
      [](auto &out, const auto &in, auto e, auto m, int d, int s) {
        auto condition = rocjitsu::arith::test::exec_mask_for_case<64>(s + 2);
        for (int lane = 0; lane < 64; ++lane) {
          int source = lane;
          if (!((m & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16))
                    ? rocjitsu::arith::test::dpp_source(m, e, lane, source)
                    : bool((e >> lane) & 1))) {
            continue;
          }
          bool b = (condition >> lane) & 1;
          uint32_t word = b ? in.v[1][lane] : source < 0 ? 0 : in.v[0][source];
          uint64_t select = m & (RJ_INTERNAL_ARITH_ALU_HIGH_D);
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_NEG_B : RJ_INTERNAL_ARITH_ALU_NEG_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_NEG_A;
          }
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_ABS_B : RJ_INTERNAL_ARITH_ALU_ABS_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_ABS_A;
          }
          if (m & (b ? RJ_INTERNAL_ARITH_ALU_HIGH_B : RJ_INTERNAL_ARITH_ALU_HIGH_A)) {
            select |= RJ_INTERNAL_ARITH_ALU_HIGH_A;
          }
          out.v[d][lane] = rocjitsu::arith::test::moved_word(word, in.v[d][lane], select, true);
        }
      },
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_ABS_A |
          RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_HIGH_A |
          RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_D);
}

TEST(RegisterVCndmaskB32W32, InPlaceAllOnes) {
  const uint64_t max_cpu = rj_internal_cpu_init_flags(nullptr) & RJ_INTERNAL_CPU_LEVEL_MASK;
  for (uint64_t cpu = RJ_INTERNAL_CPU_BASELINE; cpu <= max_cpu; ++cpu) {
    EXPECT_EQ(rj_internal_arith_v_cndmask_b32_inplace_ones_w32(cpu, 0, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    for (uint32_t mask : {0xffffffffu, 0x80001001u, 0x55555555u}) {
      uint32_t result[32];
      for (uint32_t lane = 0; lane < 32; ++lane) {
        result[lane] = 0x06a131e9u * lane;
      }
      ASSERT_EQ(rj_internal_arith_v_cndmask_b32_inplace_ones_w32(cpu, mask, result),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (uint32_t lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(result[lane], (mask >> lane & 1) ? UINT32_MAX : 0x06a131e9u * lane);
      }
    }
  }
}
