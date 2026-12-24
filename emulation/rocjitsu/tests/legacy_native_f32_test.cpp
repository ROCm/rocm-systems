// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Decoded older FP32 reciprocal/root bindings: output controls, aliases and masks.
#include "decode_test_util.h"
#include "fp_reference.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/execution_backend.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/target_registry.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "unary_binding.h"

#include <array>
#include <bit>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <random>

namespace rocjitsu::amdgpu {
namespace {
// Binding reference only: numerical models have independent public API goldens.
float reference(float value, int operation, bool quiet) {
  const rocjitsu::test::Unary32 calls[] = {
      rj_internal_arith_v_rcp_f32_w32, rj_internal_arith_v_rsq_f32_w32,
      rj_internal_arith_v_sqrt_f32_w32, rj_internal_arith_v_rcp_f32_w32};
  const uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                         (quiet ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0);
  return std::bit_cast<float>(uint32_t(rocjitsu::test::evaluate_unary32(
      calls[operation], flags, 0, std::bit_cast<uint32_t>(value))));
}

// Check every newly routed native F32 form across CPU paths, masks, guest controls and aliases.
TEST(LegacyNativeF32, Arithmetic) {
  struct Family {
    rocjitsu::IsaFamily arch;
    const IsaExecutionBackend *backend;
    std::array<uint16_t, 4> vop1, vop3;
  };
  const Family families[] = {
      {rocjitsu::IsaFamily::Cdna1,
       &cdna1::execution_backend(),
       {cdna1::kVRcpF32Vop1, cdna1::kVRsqF32Vop1, cdna1::kVSqrtF32Vop1, cdna1::kVRcpIflagF32Vop1},
       {cdna1::kVRcpF32Vop3, cdna1::kVRsqF32Vop3, cdna1::kVSqrtF32Vop3, cdna1::kVRcpIflagF32Vop3}},
      {rocjitsu::IsaFamily::Cdna2,
       &cdna2::execution_backend(),
       {cdna2::kVRcpF32Vop1, cdna2::kVRsqF32Vop1, cdna2::kVSqrtF32Vop1, cdna2::kVRcpIflagF32Vop1},
       {cdna2::kVRcpF32Vop3, cdna2::kVRsqF32Vop3, cdna2::kVSqrtF32Vop3, cdna2::kVRcpIflagF32Vop3}},
      {rocjitsu::IsaFamily::Rdna1,
       &rdna1::execution_backend(),
       {rdna1::kVRcpF32Vop1, rdna1::kVRsqF32Vop1, rdna1::kVSqrtF32Vop1, rdna1::kVRcpIflagF32Vop1},
       {rdna1::kVRcpF32Vop3, rdna1::kVRsqF32Vop3, rdna1::kVSqrtF32Vop3, rdna1::kVRcpIflagF32Vop3}},
      {rocjitsu::IsaFamily::Rdna2,
       &rdna2::execution_backend(),
       {rdna2::kVRcpF32Vop1, rdna2::kVRsqF32Vop1, rdna2::kVSqrtF32Vop1, rdna2::kVRcpIflagF32Vop1},
       {rdna2::kVRcpF32Vop3, rdna2::kVRsqF32Vop3, rdna2::kVSqrtF32Vop3, rdna2::kVRcpIflagF32Vop3}},
  };
  struct Scenario {
    bool vop3;
    uint32_t mode;
    unsigned omod = 0;
    bool negate = false, absolute = false, clamp = false, scalar = false, suppress = false;
    int extension = 0; // 1: SDWA high-half store; 2: DPP identity with row-zero writes suppressed.
  };
  const Scenario scenarios[] = {
      {false, 0},
      {false, 0x30},
      {false, 0x200},
      {true, 0},
      {true, 0x30},
      {true, 0xff},
      {true, 0, 2},
      {true, 0x20, 2},
      {true, 0x30, 2},
      {true, 0x230, 2},
      {true, 0x20, 3, true},
      {true, 0x20, 1, false, true, true},
      {true, 0x20, 1, false, false, true},
      {true, 0x120, 1, false, false, true},
      {true, 0, 0, false, false, false, true},
      {false, 0, 0, false, false, false, false, true},
      {false, 0x20, 0, false, false, false, false, false, 1},
      {false, 0x20, 0, false, false, false, false, false, 2},
  };
  constexpr uint32_t special[] = {0,           0x80000000U, 1,           0x80000001U,
                                  0x007fffffU, 0x00800000U, 0x7f7fffffU, 0x7f800000U,
                                  0xff800000U, 0x7f812345U, 0xffc12345U, 0x3fc00000U,
                                  0xc0800000U, 0xbfc00000U, 0x40000000U, 0x40800000U};
  std::minstd_rand random;
  std::array<uint32_t, 64> input;
  for (auto &bits : input) {
    const uint32_t high = random() >> 15;
    bits = (high << 16) | uint32_t(random() >> 15);
  }
  for (int lane = 0; lane < int(std::size(special)); ++lane) {
    input[lane] = special[lane];
  }
  for (const auto &family : families) {
    ScopedIsaExecutionBackend backend(family.backend);
    const bool cdna =
        family.arch == rocjitsu::IsaFamily::Cdna1 || family.arch == rocjitsu::IsaFamily::Cdna2;
    for (int lanes : {32, 64}) {
      if (cdna && lanes == 32) {
        continue;
      }
      for (auto semantics :
           {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
        // Only the GFX10 RCP, RSQ and RCP_IFLAG exports report status.
        if (cdna && semantics != ArithmeticSemantics::Loose) {
          continue;
        }
        ComputeUnitCore::Config config{};
        config.arch = family.arch;
        config.arithmetic = {semantics};
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 104;
        config.vgprs_per_wf = 8;
        config.lds_size_kb = 64;
        GpuMemory memory("native_memory");
        L2Cache cache("native_cache");
        auto cu = ComputeUnitCore::create("native", config, &memory, &cache);
        auto *wave = cu->dispatch_wf(0, 0, 104, 8, lanes);
        ASSERT_NE(wave, nullptr);
        auto decoder = Decoder::create(family.arch);
        const auto base = wave->vgpr_alloc().base;
        for (int operation = 0; operation < 4; ++operation) {
          for (const auto &sample : scenarios) {
            if ((sample.extension == 1 && semantics == ArithmeticSemantics::Loose) ||
                (operation == 2 && semantics != ArithmeticSemantics::Loose)) {
              continue;
            }
            for (int aliasing_offset : {0, 1, 3}) {
              SCOPED_TRACE(::testing::Message()
                           << family.arch << ':' << lanes << ':' << int(semantics) << ':'
                           << operation << ':' << sample.vop3 << ':' << sample.mode << ':'
                           << sample.omod << ':' << aliasing_offset);
              const uint64_t exec_mask = lanes == 64 ? 0x800000038000ffffULL : 0x8000ffffULL;
              wave->set_exec(exec_mask);
              wave->set_vgpr_write_mask(sample.suppress ? 0 : ~0ULL);
              wave->set_mode_raw(sample.mode);
              wave->set_trapsts(0x100);
              cu->write_sgpr(wave->sgpr_alloc().base, 0x40800000U);
              for (int lane = 0; lane < lanes; ++lane) {
                for (int reg = 0; reg < 8; ++reg) {
                  cu->write_vgpr(base + reg, lane, 0xdeadbeef);
                }
                cu->write_vgpr(base, lane, input[lane]);
              }
              const uint32_t source = sample.extension == 1   ? SRC_SDWA
                                      : sample.extension == 2 ? SRC_DPP
                                      : sample.scalar         ? 0
                                                              : 256;
              std::array<uint32_t, 2> words =
                  sample.vop3
                      ? std::array<uint32_t, 2>{(cdna ? 0xd0000000U : 0xd4000000U) |
                                                    (uint32_t(family.vop3[operation]) << 16) |
                                                    uint32_t(aliasing_offset) |
                                                    (sample.absolute ? 1U << 8 : 0) |
                                                    (sample.clamp ? 1U << 15 : 0),
                                                source | (sample.omod << 27) |
                                                    (sample.negate ? 1U << 29 : 0)}
                      : std::array<uint32_t, 2>{0x7e000000U | (uint32_t(aliasing_offset) << 17) |
                                                    (uint32_t(family.vop1[operation]) << 9) |
                                                    source,
                                                0};
              if (sample.extension == 1) {
                words[1] = (sdwa::WORD_1 << 8) | (sdwa::UNUSED_PRESERVE << 11) | (1U << 14) |
                           (sdwa::DWORD << 16);
              } else if (sample.extension == 2) {
                words[1] = (0xe4U << 8) | (0xfU << 24) | (2U << 28);
              }
              const uint64_t write_mask = sample.suppress         ? 0
                                          : sample.extension == 2 ? exec_mask & 0xffff0000ULL
                                                                  : exec_mask;
              std::unique_ptr<Instruction> instruction(decode_valid(*decoder, words.data()));
              ASSERT_NE(instruction, nullptr);
              ASSERT_TRUE(cu->execute_instruction(instruction.get(), *wave).succeeded());
              uint32_t causes = 0;
              const bool qualified = semantics == ArithmeticSemantics::BitExactStrictWithFpStatus;
              const rocjitsu::test::Unary32 gfx10_calls[] = {
                  rj_internal_arith_v_rcp_f32_w32_gfx10, rj_internal_arith_v_rsq_f32_w32_gfx10,
                  nullptr, rj_internal_arith_v_rcp_iflag_f32_w32_gfx10};
              const uint64_t flags =
                  RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                  ((sample.mode & 0x10) ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) |
                  ((sample.mode & 0x20) ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) |
                  ((sample.mode & 0x100) ? 0 : RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) |
                  ((sample.mode & 0x200) ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0);
              const uint64_t modifiers =
                  (sample.absolute ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0) |
                  (sample.negate ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0) |
                  (sample.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0) |
                  (sample.extension == 1 ? RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2
                                         : sample.omod * RJ_INTERNAL_ARITH_ALU_OMOD_2);
              for (int lane = 0; lane < lanes; ++lane) {
                uint32_t expected = aliasing_offset == 0 ? input[lane] : 0xdeadbeef;
                uint32_t raw = sample.scalar ? 0x40800000U : input[lane];
                const uint32_t unmodified = raw;
                if (sample.absolute) {
                  raw &= 0x7fffffffU;
                }
                if (sample.negate) {
                  raw ^= 0x80000000U;
                }
                if (qualified && (write_mask >> lane & 1)) {
                  expected = uint32_t(rocjitsu::test::evaluate_unary32(
                      gfx10_calls[operation], flags, modifiers, unmodified, &causes));
                  if (sample.extension == 1) {
                    const uint32_t old = aliasing_offset == 0 ? input[lane] : 0xdeadbeef;
                    expected = (expected << 16) | (old & 0xffffU);
                  }
                } else if (write_mask >> lane & 1) {
                  float value = reference(std::bit_cast<float>(raw), operation,
                                          operation == 3 || wave->ieee_mode());
                  // Older targets disable OMOD under IEEE or preserved output denormals.
                  const bool scale =
                      !wave->ieee_mode() && (operation != 3 || !(wave->fp_denorm_mode_f32() & 2));
                  const unsigned omod = scale ? (sample.extension == 1 ? 1 : sample.omod) : 0;
                  value = rocjitsu::test::finish_floating(value, {omod, 0, false, false});
                  if (sample.clamp) {
                    value = rocjitsu::test::clamp_floating(value, wave->dx10_clamp());
                  }
                  expected = std::bit_cast<uint32_t>(value);
                  if (sample.extension == 1) {
                    const uint32_t old = aliasing_offset == 0 ? input[lane] : 0xdeadbeef;
                    expected = (expected << 16) | (old & 0xffffU);
                  }
                }
                const uint32_t actual = cu->read_vgpr(base + aliasing_offset, lane);
                if (semantics == ArithmeticSemantics::Loose && (write_mask >> lane & 1) &&
                    sample.extension != 1) {
                  const float a = std::bit_cast<float>(actual), e = std::bit_cast<float>(expected);
                  if (std::isnan(e)) {
                    EXPECT_TRUE(std::isnan(a));
                  } else if (std::isinf(e)) {
                    EXPECT_EQ(a, e);
                  } else {
                    EXPECT_NEAR(a, e, 1e-6f + 1e-5f * std::abs(e));
                  }
                } else {
                  EXPECT_EQ(actual, expected) << "lane=" << lane;
                }
              }
              EXPECT_EQ(wave->trapsts(), 0x100U | causes);
            }
          }
        }
        wave->halt();
      }
    }
  }
}

// MODE=0xf0 preserves output denormals, where the gfx942 model drops OMOD. BestEffort must
// use the RDNA reciprocal: V_RCP_IFLAG_F32(2.0) mul:2 is 1.0 and TRAPSTS stays unchanged.
TEST(LegacyNativeF32, Gfx10RcpIflagBestEffortUsesRdnaModel) {
  const struct {
    rocjitsu::IsaFamily arch;
    const IsaExecutionBackend *backend;
    uint16_t vop3;
  } families[] = {
      {rocjitsu::IsaFamily::Rdna1, &rdna1::execution_backend(), rdna1::kVRcpIflagF32Vop3},
      {rocjitsu::IsaFamily::Rdna2, &rdna2::execution_backend(), rdna2::kVRcpIflagF32Vop3},
  };
  for (const auto &family : families) {
    ScopedIsaExecutionBackend backend(family.backend);
    for (int lanes : {32, 64}) {
      for (auto semantics : {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort}) {
        SCOPED_TRACE(::testing::Message() << family.arch << ':' << lanes << ':' << int(semantics));
        ComputeUnitCore::Config config{};
        config.arch = family.arch;
        config.arithmetic = {semantics};
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 104;
        config.vgprs_per_wf = 8;
        config.lds_size_kb = 64;
        GpuMemory memory("rcp_iflag_memory");
        L2Cache cache("rcp_iflag_cache");
        auto cu = ComputeUnitCore::create("rcp_iflag", config, &memory, &cache);
        auto *wave = cu->dispatch_wf(0, 0, 104, 8, lanes);
        ASSERT_NE(wave, nullptr);
        auto decoder = Decoder::create(family.arch);
        const auto base = wave->vgpr_alloc().base;
        wave->set_exec(1);
        wave->set_mode_raw(0xf0);
        wave->set_trapsts(0x100);
        cu->write_vgpr(base, 0, 0x40000000U);
        // v_rcp_iflag_f32_e64 v1, v0 mul:2
        const std::array<uint32_t, 2> words{0xd4000001U | (uint32_t(family.vop3) << 16),
                                            256U | (1U << 27)};
        std::unique_ptr<Instruction> instruction(decode_valid(*decoder, words.data()));
        ASSERT_NE(instruction, nullptr);
        ASSERT_TRUE(cu->execute_instruction(instruction.get(), *wave).succeeded());
        EXPECT_EQ(cu->read_vgpr(base + 1, 0),
                  semantics == ArithmeticSemantics::Loose ? 0x3f000000U : 0x3f800000U);
        EXPECT_EQ(wave->trapsts(), 0x100U);
      }
    }
  }
}

// Decoded CDNA1/CDNA2 FP32 SFUs route through _gfx908 in Loose and BitExactBestEffort:
// - v_rcp_iflag_f32_e64 mul:2 at MODE=0xf0 ignores OMOD (2.0 -> 0.5) and quiets sNaN
//   (0x7f800123 -> 0x7fc00123).
// - v_sin_f32_sdwa mul:2 at MODE=0x00 quiets sNaN (0x7f800001 -> 0x7fc00001) in both modes.
// - v_rcp/sqrt/exp/log_f32_sdwa mul:4 at MODE=0x00 uses the exact core before scaling in
//   BitExactBestEffort (3.0 -> 0x3faaaaaa for RCP) rather than falling back to Loose.
TEST(LegacyNativeF32, OlderCdnaPreservesInheritedBestEffortAndSdwaPolicy) {
  const struct {
    rocjitsu::IsaFamily arch;
    const IsaExecutionBackend *backend;
    uint16_t rcp_iflag_vop3;
    uint16_t sin_vop1, rcp_vop1, sqrt_vop1, exp_vop1, log_vop1;
  } families[] = {
      {rocjitsu::IsaFamily::Cdna1, &cdna1::execution_backend(), cdna1::kVRcpIflagF32Vop3,
       cdna1::kVSinF32Vop1, cdna1::kVRcpF32Vop1, cdna1::kVSqrtF32Vop1, cdna1::kVExpF32Vop1,
       cdna1::kVLogF32Vop1},
      {rocjitsu::IsaFamily::Cdna2, &cdna2::execution_backend(), cdna2::kVRcpIflagF32Vop3,
       cdna2::kVSinF32Vop1, cdna2::kVRcpF32Vop1, cdna2::kVSqrtF32Vop1, cdna2::kVExpF32Vop1,
       cdna2::kVLogF32Vop1},
  };
  for (const auto &family : families) {
    ScopedIsaExecutionBackend backend(family.backend);
    for (auto semantics : {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort}) {
      SCOPED_TRACE(::testing::Message() << family.arch << ':' << int(semantics));
      ComputeUnitCore::Config config{};
      config.arch = family.arch;
      config.arithmetic = {semantics};
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 104;
      config.vgprs_per_wf = 8;
      config.lds_size_kb = 64;
      GpuMemory memory("older_cdna_sfu_memory");
      L2Cache cache("older_cdna_sfu_cache");
      auto cu = ComputeUnitCore::create("older_cdna_sfu", config, &memory, &cache);
      auto *wave = cu->dispatch_wf(0, 0, 104, 8, 64);
      ASSERT_NE(wave, nullptr);
      auto decoder = Decoder::create(family.arch);
      const auto base = wave->vgpr_alloc().base;

      // 1. v_rcp_iflag_f32_e64 v1, v0 mul:2 at MODE=0xf0 (output denormals preserved).
      wave->set_exec(3ULL);
      wave->set_mode_raw(0x0f0U);
      wave->set_trapsts(0x100U);
      cu->write_vgpr(base, 0, 0x40000000U);
      cu->write_vgpr(base, 1, 0x7f800123U);
      const std::array<uint32_t, 2> iflag_words{
          0xd0000001U | (uint32_t(family.rcp_iflag_vop3) << 16), 256U | (1U << 27)};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, iflag_words.data()));
      ASSERT_NE(inst, nullptr);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wave).succeeded());
      EXPECT_EQ(cu->read_vgpr(base + 1, 0), 0x3f000000U);
      EXPECT_EQ(cu->read_vgpr(base + 1, 1), 0x7fc00123U);
      EXPECT_EQ(wave->trapsts(), 0x100U);

      // 2. v_sin_f32_sdwa v1, v0 mul:2 at MODE=0x00 quiets sNaN in both modes.
      wave->set_exec(1ULL);
      wave->set_mode_raw(0x000U);
      cu->write_vgpr(base, 0, 0x7f800001U);
      const std::array<uint32_t, 2> sin_sdwa{0x7e000000U | (1U << 17) |
                                                 (uint32_t(family.sin_vop1) << 9) | SRC_SDWA,
                                             (sdwa::DWORD << 8) | (1U << 14) | (sdwa::DWORD << 16)};
      inst.reset(decode_valid(*decoder, sin_sdwa.data()));
      ASSERT_NE(inst, nullptr);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wave).succeeded());
      EXPECT_EQ(cu->read_vgpr(base + 1, 0), 0x7fc00001U);

      // 3. v_{rcp,sqrt,exp,log}_f32_sdwa v1, v0 mul:4 at MODE=0x00 in BitExactBestEffort.
      if (semantics == ArithmeticSemantics::BitExactBestEffort) {
        const struct {
          uint16_t vop1;
          rocjitsu::test::Unary32 api;
          uint32_t input;
          uint32_t exact_pin;
        } sdwa_mul4[] = {
            {family.rcp_vop1, rj_internal_arith_v_rcp_f32_w32_gfx908, 0x40400000U, 0x3faaaaaaU},
            {family.sqrt_vop1, rj_internal_arith_v_sqrt_f32_w32_gfx908, 0x40400000U, 0U},
            {family.exp_vop1, rj_internal_arith_v_exp_f32_w32_gfx908, 0x3fc00000U, 0U},
            {family.log_vop1, rj_internal_arith_v_log_f32_w32_gfx908, 0x40400000U, 0U},
        };
        const uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                               RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                               RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                               RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
        const uint64_t mods = RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_4;
        for (const auto &c : sdwa_mul4) {
          cu->write_vgpr(base, 0, c.input);
          cu->write_vgpr(base + 1, 0, 0xdeadbeefU);
          const std::array<uint32_t, 2> words{
              0x7e000000U | (1U << 17) | (uint32_t(c.vop1) << 9) | SRC_SDWA,
              (sdwa::DWORD << 8) | (2U << 14) | (sdwa::DWORD << 16)};
          inst.reset(decode_valid(*decoder, words.data()));
          ASSERT_NE(inst, nullptr);
          ASSERT_TRUE(cu->execute_instruction(inst.get(), *wave).succeeded());
          const uint32_t want =
              uint32_t(rocjitsu::test::evaluate_unary32(c.api, flags, mods, c.input));
          if (c.exact_pin) {
            EXPECT_EQ(want, c.exact_pin);
          }
          EXPECT_EQ(cu->read_vgpr(base + 1, 0), want);
        }
      }
      wave->halt();
    }
  }
}
} // namespace
} // namespace rocjitsu::amdgpu
