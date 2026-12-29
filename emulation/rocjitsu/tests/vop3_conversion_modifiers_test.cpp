// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/data_types.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace {
using namespace rocjitsu;

TEST(CdnaVop3ConversionTest, NarrowingHonorsSourceModifiersAndDestinationSelection) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    const bool cdna5_target = arch == rocjitsu::IsaFamily::Cdna5;
    amdgpu::GpuMemory memory("narrowing_memory");
    amdgpu::L2Cache l2("narrowing_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = cdna5_target ? 106 : 102;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(test::initialize_compute_unit(cu, "narrowing_cu", cfg, &memory, &l2));
    auto decoder = Decoder::create(arch);
    auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(~uint64_t{0});
    const uint32_t vb = wf->vgpr_alloc().base;
    auto check = [&](uint32_t opcode, uint32_t src0, std::optional<uint32_t> src1, uint32_t abs,
                     uint32_t neg, uint32_t opsel, uint32_t expected) {
      SCOPED_TRACE(opcode);
      std::array<uint32_t, 2> words{
          (cdna5_target ? 0xd4000002u : 0xd0000002u) | (opcode << 16) | (abs << 8) | (opsel << 11),
          256u | ((src1 ? 257u : 128u) << 9) | (128u << 18) | (neg << 29)};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
        cu->write_vgpr(vb, lane, src0);
        cu->write_vgpr(vb + 1, lane, src1.value_or(0));
        cu->write_vgpr(vb + 2, lane, 0xa55af00d);
      }
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), expected);
    };

    constexpr auto one = std::bit_cast<uint32_t>(1.0f);
    constexpr auto minus_one = std::bit_cast<uint32_t>(-1.0f);
    // The FNUZ encoding of 1 is 0x40 in both formats on CDNA3.
    const bool fnuz = arch == rocjitsu::IsaFamily::Cdna3;
    check(cdna5_target ? cdna5::kVCvtPkFp8F32Vop3 : cdna3::kVCvtPkFp8F32Vop3, one, minus_one, 2, 1,
          0, fnuz ? 0xa55a40c0 : 0xa55a38b8);
    check(cdna5_target ? cdna5::kVCvtPkBf8F32Vop3 : cdna3::kVCvtPkBf8F32Vop3, one, minus_one, 2, 1,
          8, fnuz ? 0x40c0f00d : 0x3cbcf00d);
    check(cdna5_target ? cdna5::kVCvtSrFp8F32Vop3 : cdna3::kVCvtSrFp8F32Vop3, one, 0, 0, 1, 0,
          fnuz ? 0xa55af0c0 : 0xa55af0b8);
    check(cdna5_target ? cdna5::kVCvtSrBf8F32Vop3 : cdna3::kVCvtSrBf8F32Vop3, minus_one, 0, 1, 0, 0,
          fnuz ? 0xa55af040 : 0xa55af03c);
    if (arch == rocjitsu::IsaFamily::Cdna4) {
      check(cdna4::kVCvtPkF16F32Vop3, one, minus_one, 2, 1, 0, 0x3c00bc00);
      check(cdna4::kVCvtPkBf16F32Vop3, one, minus_one, 2, 1, 0, 0x3f80bf80);
      check(cdna4::kVCvtSrF16F32Vop3, minus_one, 0, 1, 0, 0, 0xa55a3c00);
      check(cdna4::kVCvtSrBf16F32Vop3, one, 0, 0, 1, 0, 0xa55abf80);
    } else if (cdna5_target) {
      // The same paired and stochastic forms on gfx1201 give these raw results.
      check(cdna5::kVCvtPkFp8F32Vop3, 0x7fc00000, 0, 0, 0, 0, 0xa55a00ff);
      check(cdna5::kVCvtPkBf8F32Vop3, 0x7f800001, 0, 0, 0, 0, 0xa55a00fe);
      check(cdna5::kVCvtSrFp8F32Vop3, 0x33000000, 0xffff0000, 0, 0, 0, 0xa55af001);
      check(cdna5::kVCvtSrBf8F32Vop3, 0x33000000, 0xffff0000, 0, 0, 0, 0xa55af001);
      // One SRC0 modifier applies to both halves of {-1, +1}.
      check(cdna5::kVCvtPkFp8F16Vop3, 0xbc003c00, std::nullopt, 0, 1, 0, 0xa55a38b8);
      check(cdna5::kVCvtPkBf8F16Vop3, 0xbc003c00, std::nullopt, 1, 0, 0, 0xa55a3c3c);
    }
    wf->halt();
  }
}

TEST(CdnaVop3ConversionTest, FixedRoundingConversionsAcceptMode3AndRejectDppSdwaMode3) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    amdgpu::GpuMemory memory("fixed_round_mode3_memory");
    amdgpu::L2Cache l2("fixed_round_mode3_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 102;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    cfg.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        test::initialize_compute_unit(cu, "fixed_round_mode3_cu", cfg, &memory, &l2));
    auto decoder = Decoder::create(arch);
    auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(~uint64_t{0});
    wf->set_mode_raw(0x0f0u); // DX10_CLAMP=0, IEEE=0, denorms preserved.
    const uint32_t vb = wf->vgpr_alloc().base;

    struct Case {
      uint16_t vop1_op;
      uint16_t vop3_op;
      uint32_t input;
      uint32_t expected_plain;
      uint32_t expected_neg;
    };
    const Case cases[] = {
        // -1.5f: RPI rounds half-up (-1.5 -> -1 = 0xffffffff); negated (+1.5 -> +2).
        {cdna3::kVCvtRpiI32F32Vop1, cdna3::kVCvtRpiI32F32Vop3, 0xbfc00000u, 0xffffffffu, 2u},
        // -1.5f: FLR floors (-1.5 -> -2 = 0xfffffffe); negated (+1.5 -> +1).
        {cdna3::kVCvtFlrI32F32Vop1, cdna3::kVCvtFlrI32F32Vop3, 0xbfc00000u, 0xfffffffeu, 1u},
        // Signaling NaN saturates by sign (+sNaN -> INT32_MAX, negated -sNaN -> INT32_MIN)
        // without raising TRAPSTS on MI300X/MI350X.
        {cdna3::kVCvtRpiI32F32Vop1, cdna3::kVCvtRpiI32F32Vop3, 0x7f800001u, 0x7fffffffu,
         0x80000000u},
        {cdna3::kVCvtFlrI32F32Vop1, cdna3::kVCvtFlrI32F32Vop3, 0x7f800001u, 0x7fffffffu,
         0x80000000u},
        // Unflushed FP32 subnormal (+2^-149 -> 0; negated -2^-149 rounds to 0 for RPI and
        // floors to -1 = 0xffffffff for FLR) leaves INPUT_DENORM clear in TRAPSTS.
        {cdna3::kVCvtRpiI32F32Vop1, cdna3::kVCvtRpiI32F32Vop3, 0x00000001u, 0u, 0u},
        {cdna3::kVCvtFlrI32F32Vop1, cdna3::kVCvtFlrI32F32Vop3, 0x00000001u, 0u, 0xffffffffu},
    };

    for (uint32_t initial_trapsts : {0u, 0x55u}) {
      SCOPED_TRACE(initial_trapsts);
      for (const auto &c : cases) {
        for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
          cu->write_vgpr(vb, lane, c.input);
          cu->write_vgpr(vb + 2, lane, 0xdeadbeefu);
        }
        wf->set_trapsts(initial_trapsts);

        // VOP1 register form succeeds in mode 3 and leaves TRAPSTS unchanged.
        const uint32_t vop1_word = 0x7e000100u | (2u << 17) | (uint32_t{c.vop1_op} << 9);
        std::unique_ptr<Instruction> vop1(decode_valid(*decoder, &vop1_word));
        ASSERT_NE(vop1, nullptr);
        ASSERT_TRUE(cu->execute_instruction(vop1.get(), *wf).succeeded());
        EXPECT_EQ(cu->read_vgpr(vb + 2, 0), c.expected_plain);
        EXPECT_EQ(wf->trapsts(), initial_trapsts);

        // VOP3 form with NEG_A succeeds in mode 3 and leaves TRAPSTS unchanged.
        const uint32_t vop3_words[] = {0xd0000002u | (uint32_t{c.vop3_op} << 16),
                                       256u | (1u << 29)};
        std::unique_ptr<Instruction> vop3(decode_valid(*decoder, vop3_words));
        ASSERT_NE(vop3, nullptr);
        ASSERT_TRUE(cu->execute_instruction(vop3.get(), *wf).succeeded());
        EXPECT_EQ(cu->read_vgpr(vb + 2, 0), c.expected_neg);
        EXPECT_EQ(wf->trapsts(), initial_trapsts);

        // Uncaptured DPP16 and SDWA forms reject mode 3 before modifying VDST or TRAPSTS.
        cu->write_vgpr(vb + 2, 0, 0xdeadbeefu);
        const uint32_t dpp_words[] = {0x7e0000fau | (2u << 17) | (uint32_t{c.vop1_op} << 9),
                                      0xff000000u | (0xe4u << 8)};
        std::unique_ptr<Instruction> dpp(decode_valid(*decoder, dpp_words));
        ASSERT_NE(dpp, nullptr);
        const auto dpp_res = cu->execute_instruction(dpp.get(), *wf);
        EXPECT_FALSE(dpp_res.succeeded());
        EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0xdeadbeefu);
        EXPECT_EQ(wf->trapsts(), initial_trapsts);

        const uint32_t sdwa_words[] = {0x7e0000f9u | (2u << 17) | (uint32_t{c.vop1_op} << 9),
                                       0x00060600u};
        std::unique_ptr<Instruction> sdwa(decode_valid(*decoder, sdwa_words));
        ASSERT_NE(sdwa, nullptr);
        const auto sdwa_res = cu->execute_instruction(sdwa.get(), *wf);
        EXPECT_FALSE(sdwa_res.succeeded());
        EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0xdeadbeefu);
        EXPECT_EQ(wf->trapsts(), initial_trapsts);
      }
    }
    wf->halt();

    // Verify that DPP16 and SDWA encodings remain accepted in numeric mode 2 (BitExactStrict).
    amdgpu::GpuMemory mem2("fixed_round_mode2_memory");
    amdgpu::L2Cache l22("fixed_round_mode2_l2");
    amdgpu::ComputeUnitCore::Config cfg2 = cfg;
    cfg2.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactStrict;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu2;
    ASSERT_NO_FATAL_FAILURE(
        test::initialize_compute_unit(cu2, "fixed_round_mode2_cu", cfg2, &mem2, &l22));
    auto *wf2 = cu2->dispatch_wf(0, 0, cfg2.sgprs_per_wf, cfg2.vgprs_per_wf);
    ASSERT_NE(wf2, nullptr);
    wf2->set_exec(~uint64_t{0});
    wf2->set_mode_raw(0x0f0u);
    const uint32_t vb2 = wf2->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < wf2->wf_size(); ++lane) {
      cu2->write_vgpr(vb2, lane, 0xbfc00000u); // -1.5f
      cu2->write_vgpr(vb2 + 2, lane, 0xdeadbeefu);
    }

    const uint32_t flr_dpp_words[] = {0x7e0000fau | (2u << 17) |
                                          (uint32_t{cdna3::kVCvtFlrI32F32Vop1} << 9),
                                      0xff000000u | (0xe4u << 8)};
    std::unique_ptr<Instruction> flr_dpp(decode_valid(*decoder, flr_dpp_words));
    ASSERT_NE(flr_dpp, nullptr);
    ASSERT_TRUE(cu2->execute_instruction(flr_dpp.get(), *wf2).succeeded());
    EXPECT_EQ(cu2->read_vgpr(vb2 + 2, 0), 0xfffffffeu);

    cu2->write_vgpr(vb2 + 2, 0, 0xdeadbeefu);
    const uint32_t rpi_sdwa_words[] = {
        0x7e0000f9u | (2u << 17) | (uint32_t{cdna3::kVCvtRpiI32F32Vop1} << 9), 0x00060600u};
    std::unique_ptr<Instruction> rpi_sdwa(decode_valid(*decoder, rpi_sdwa_words));
    ASSERT_NE(rpi_sdwa, nullptr);
    ASSERT_TRUE(cu2->execute_instruction(rpi_sdwa.get(), *wf2).succeeded());
    EXPECT_EQ(cu2->read_vgpr(vb2 + 2, 0), 0xffffffffu);
    wf2->halt();
  }
}

TEST(RdnaVop3ConversionTest, IntegerToFloatAppliesOutputModifiers) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna4}) {
    amdgpu::GpuMemory memory("conversion_memory");
    amdgpu::L2Cache l2("conversion_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 106;
    cfg.vgprs_per_wf = 256;
    cfg.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "conversion_cu", cfg, &memory, &l2));
    auto decoder = Decoder::create(arch);
    auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1);
    wf->set_mode_raw(0);
    const uint32_t vb = wf->vgpr_alloc().base;
    for (uint32_t opcode : {389u, 390u, 401u, 402u, 403u, 404u}) {
      for (uint32_t input : {1u, 0xffffffffu}) {
        cu->write_vgpr(vb, 0, input);
        for (uint32_t omod = 0; omod < 4; ++omod) {
          for (uint32_t clamp = 0; clamp < 2; ++clamp) {
            const uint32_t words[] = {0xd4000001u | (opcode << 16) | (clamp << 15),
                                      256u | (omod << 27)};
            std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
            ASSERT_NE(inst, nullptr);
            cu->write_vgpr(vb + 1, 1, 0xdeadbeefu);
            ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
            float expected = opcode == 389 ? static_cast<float>(static_cast<int32_t>(input))
                             : opcode == 390
                                 ? static_cast<float>(input)
                                 : static_cast<float>((input >> ((opcode - 401) * 8)) & 255);
            expected *= std::array{1.0f, 2.0f, 4.0f, 0.5f}[omod];
            if (clamp) {
              expected = std::clamp(expected, 0.0f, 1.0f);
            }
            EXPECT_EQ(cu->read_vgpr(vb + 1, 0), std::bit_cast<uint32_t>(expected))
                << "arch=" << arch << " opcode=" << opcode << " omod=" << omod
                << " clamp=" << clamp;
            EXPECT_EQ(cu->read_vgpr(vb + 1, 1), 0xdeadbeefu);
          }
        }
      }
    }
    wf->halt();
  }
}

TEST(RdnaVop3ConversionTest, FloatToHalfPreservesOverflowMode) {
  struct Case {
    float input;
    uint32_t normal;
    uint32_t saturated;
  };
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr Case cases[] = {
      {70000.0f, 0x7c00, 0x7bff},  {-70000.0f, 0xfc00, 0xfbff}, {65504.0f, 0x7bff, 0x7bff},
      {-65504.0f, 0xfbff, 0xfbff}, {1.0f, 0x3c00, 0x3c00},      {0.0f, 0, 0},
      {inf, 0x7c00, 0x7c00},       {-inf, 0xfc00, 0xfc00},
  };
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    amdgpu::GpuMemory memory("half_conversion_memory");
    amdgpu::L2Cache l2("half_conversion_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 106;
    cfg.vgprs_per_wf = 16;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "half_conversion_cu", cfg, &memory, &l2));
    auto decoder = Decoder::create(arch);
    auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wf, nullptr);
    const uint32_t vb = wf->vgpr_alloc().base;
    // v_cvt_f16_f32 v2, v0, with no source or output modifiers.
    const uint32_t words[] = {0xd58a0002, 0x00000100};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    for (bool fp16_ovfl : {false, true}) {
      wf->set_mode_raw(fp16_ovfl ? amdgpu::Wavefront::FP16_OVFL_BIT : 0u);
      for (uint64_t exec : {wf->wf_size() == 64 ? ~0ull : 0xffffffffull, 0x55ull}) {
        wf->set_exec(exec);
        for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
          cu->write_vgpr(vb, lane, std::bit_cast<uint32_t>(cases[lane % std::size(cases)].input));
          cu->write_vgpr(vb + 2, lane, 0xdeadbeef);
        }
        ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
        for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
          const auto &c = cases[lane % std::size(cases)];
          const uint32_t expected = exec & (1ull << lane)
                                        ? 0xdead0000u | (fp16_ovfl ? c.saturated : c.normal)
                                        : 0xdeadbeefu;
          EXPECT_EQ(cu->read_vgpr(vb + 2, lane), expected)
              << "arch=" << arch << " input=" << c.input << " fp16_ovfl=" << fp16_ovfl
              << " exec=" << exec << " lane=" << lane;
        }
      }
    }
    wf->halt();
  }
}

class Vop3ConversionModifierTest : public ::testing::TestWithParam<rocjitsu::IsaFamily> {
protected:
  bool gfx9() const {
    const auto arch = GetParam();
    return arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2 ||
           arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4;
  }
};

INSTANTIATE_TEST_SUITE_P(AllArchitectures, Vop3ConversionModifierTest,
                         ::testing::Values(rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                           rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                                           rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna1,
                                           rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
                                           rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5));

TEST_P(Vop3ConversionModifierTest, FloatToIntegerConversionAppliesSourceModifiers) {
  for (auto arch : {GetParam()}) {
    amdgpu::GpuMemory mem("cvt_modifier_mem");
    amdgpu::L2Cache l2("cvt_modifier_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = gfx9() ? 102 : 106;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "cvt_modifier", cfg, &mem, &l2));
    auto decoder = Decoder::create(arch);
    auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
    ASSERT_NE(wf, nullptr);
    const auto vb = wf->vgpr_alloc().base;
    for (uint32_t op :
         {gfx9() ? 327u : 391u, gfx9() ? 328u : 392u, gfx9() ? 332u : 396u, gfx9() ? 333u : 397u}) {
      for (uint32_t modifiers = 0; modifiers < 4; ++modifiers) {
        for (uint64_t exec : {wf->wf_size() == 64 ? ~0ull : 0xffffffffull, 0x55ull}) {
          wf->set_exec(exec);
          for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
            cu->write_vgpr(vb, lane, std::bit_cast<uint32_t>(-7.75f));
            cu->write_vgpr(vb + 2, lane, 0xdeadbeef);
          }
          // Truncating, nearest and floor conversions with independent ABS and NEG.
          std::array<uint32_t, 2> words{(gfx9() ? 0xd0000002u : 0xd4000002u) | (op << 16) |
                                            ((modifiers & 1) << 8),
                                        256u | ((modifiers >> 1) << 29)};
          std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
          ASSERT_NE(inst, nullptr);
          ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
          const bool positive = modifiers == 1 || modifiers == 2;
          const uint32_t expected = op == (gfx9() ? 332u : 396u)   ? (positive ? 8u : uint32_t(-8))
                                    : op == (gfx9() ? 333u : 397u) ? (positive ? 7u : uint32_t(-8))
                                    : positive                     ? 7u
                                    : (op == 391 || op == 327)     ? 0u
                                                                   : uint32_t(-7);
          for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
            EXPECT_EQ(cu->read_vgpr(vb + 2, lane), exec & (1ull << lane) ? expected : 0xdeadbeefu);
          }
        }
      }
    }
    wf->halt();
  }
}

TEST_P(Vop3ConversionModifierTest, FloatToDoubleConversionAppliesModifiers) {
  amdgpu::GpuMemory memory("cvt_f64_f32_modifier_mem");
  amdgpu::L2Cache l2("cvt_f64_f32_modifier_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "cvt_f64_f32_modifier", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  const uint32_t vb = wf->vgpr_alloc().base;
  constexpr uint64_t sentinel = 0xdeadbeefcafef00dull;

  // VOP3 V_CVT_F64_F32 is opcode 336 on GFX9 and 400 on later encodings.
  for (uint32_t source_modifiers = 0; source_modifiers < 4; ++source_modifiers) {
    for (uint32_t omod = 0; omod < 4; ++omod) {
      for (uint32_t clamp = 0; clamp < 2; ++clamp) {
        const std::array<uint32_t, 2> words{(gfx9() ? 0xd0000002u : 0xd4000002u) |
                                                ((gfx9() ? 336u : 400u) << 16) | (clamp << 15) |
                                                ((source_modifiers & 1u) << 8),
                                            256u | (omod << 27) | ((source_modifiers >> 1) << 29)};
        std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
        ASSERT_NE(inst, nullptr);

        for (uint64_t exec : {wf->wf_size() == 64 ? ~0ull : 0xffffffffull, 0x55ull}) {
          wf->set_exec(exec);
          for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
            cu->write_vgpr(vb, lane, std::bit_cast<uint32_t>(-7.75f));
            cu->write_vgpr(vb + 2, lane, static_cast<uint32_t>(sentinel));
            cu->write_vgpr(vb + 3, lane, static_cast<uint32_t>(sentinel >> 32));
          }

          ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
          const bool positive = source_modifiers == 1 || source_modifiers == 2;
          double expected_value = positive ? 7.75 : -7.75;
          expected_value *= std::array{1.0, 2.0, 4.0, 0.5}[omod];
          if (clamp) {
            expected_value = std::clamp(expected_value, 0.0, 1.0);
          }
          const uint64_t expected = std::bit_cast<uint64_t>(expected_value);
          for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
            const uint64_t actual = static_cast<uint64_t>(cu->read_vgpr(vb + 2, lane)) |
                                    (static_cast<uint64_t>(cu->read_vgpr(vb + 3, lane)) << 32);
            EXPECT_EQ(actual, exec & (1ull << lane) ? expected : sentinel)
                << "arch=" << GetParam() << " source_modifiers=" << source_modifiers
                << " omod=" << omod << " clamp=" << clamp << " exec=" << exec << " lane=" << lane;
          }
        }
      }
    }
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, NearestRoundsTiesUpWithoutRoundingAdjacentInputs) {
  struct Case {
    uint32_t bits;
    int32_t expected;
  };
  // Ties, adjacent representable values and NaNs match physical gfx1100/gfx1201.
  // A NaN saturates by its sign bit. The same rules are applied to RPI on
  // earlier RDNA and CDNA without hardware verification.
  constexpr Case cases[] = {
      {0xc0200001, -3},          {0xc0200000, -2},        {0xc01fffff, -2},
      {0xbfc00001, -2},          {0xbfc00000, -1},        {0xbfbfffff, -1},
      {0xbf000001, -1},          {0xbf000000, 0},         {0xbeffffff, 0},
      {0x3effffff, 0},           {0x3f000000, 1},         {0x3f000001, 1},
      {0x3fbfffff, 1},           {0x3fc00000, 2},         {0x3fc00001, 2},
      {0x401fffff, 2},           {0x40200000, 3},         {0x40200001, 3},
      {0x00000000, 0},           {0x80000000, 0},         {0x00000001, 0},
      {0x80000001, 0},           {0x4b000001, 8388609},   {0xcb000001, -8388609},
      {0x4b800000, 16777216},    {0xcb800000, -16777216}, {0x4effffff, 2147483520},
      {0xceffffff, -2147483520}, {0x4f000000, INT32_MAX}, {0xcf000000, INT32_MIN},
      {0x4f000001, INT32_MAX},   {0xcf000001, INT32_MIN}, {0x7f800000, INT32_MAX},
      {0xff800000, INT32_MIN},   {0x7fc00000, INT32_MAX}, {0xffc00000, INT32_MIN},
      {0x7f800001, INT32_MAX},
  };
  amdgpu::GpuMemory memory("nearest_memory");
  amdgpu::L2Cache l2("nearest_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "nearest", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(wf->wf_size() == 64 ? ~0ull : 0xffffffffull);
  const auto vb = wf->vgpr_alloc().base;
  for (bool vop3 : {false, true}) {
    const std::array<uint32_t, 2> words =
        vop3 ? std::array<uint32_t, 2>{(gfx9() ? 0xd0000002u : 0xd4000002u) |
                                           ((gfx9() ? 332u : 396u) << 16),
                                       256u}
             : std::array<uint32_t, 2>{0x7e041900u, 0u};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    for (size_t first = 0; first < std::size(cases); first += wf->wf_size()) {
      for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
        const auto &c = cases[(first + lane) % std::size(cases)];
        cu->write_vgpr(vb, lane, c.bits);
      }
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
        const auto &c = cases[(first + lane) % std::size(cases)];
        // ISA V_CVT_NEAREST_I32_F32 does not specify a NaN result.
        // gfx1100 and gfx1201 select the signed limit following the sign after
        // source modifiers, unlike ordinary CVT's NaN-to-zero.
        const bool signed_nan = (GetParam() == rocjitsu::IsaFamily::Rdna3 ||
                                 GetParam() == rocjitsu::IsaFamily::Rdna4) &&
                                (c.bits & 0x7fffffffu) > 0x7f800000u;
        const uint32_t expected = signed_nan ? (c.bits >> 31 ? 0x80000000u : 0x7fffffffu)
                                             : static_cast<uint32_t>(c.expected);
        EXPECT_EQ(cu->read_vgpr(vb + 2, lane), expected)
            << "arch=" << GetParam() << " input=" << c.bits << " vop3=" << vop3;
      }
    }
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, PackedRtzPreservesIndependentSourceModifiers) {
  struct Case {
    uint32_t input;
    uint16_t packed;
  };
  // Explicit RTZ results include discarded mantissa bits, signed zero,
  // a half subnormal, and finite overflow. The conversion ignores MODE rounding;
  // as on gfx1201, the subnormal flushes when MODE disables F16 output denormals.
  constexpr Case cases[] = {{0xbf803fff, 0xbc01}, {0x40490fdb, 0x4248}, {0x80000000, 0x8000},
                            {0x477fffff, 0x7bff}, {0xb3ffffff, 0x8001}, {0x3fffffff, 0x3fff},
                            {0xc0200000, 0xc100}, {0x3f000000, 0x3800}};
  amdgpu::GpuMemory memory("packed_rtz_memory");
  amdgpu::L2Cache l2("packed_rtz_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "packed_rtz", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
  ASSERT_NE(wf, nullptr);
  const auto vb = wf->vgpr_alloc().base;
  for (uint32_t abs_mask = 0; abs_mask < 4; ++abs_mask) {
    for (uint32_t neg_mask = 0; neg_mask < 4; ++neg_mask) {
      // GFX9 uses opcode 662; later encodings use opcode 303.
      const std::array<uint32_t, 2> words{(gfx9() ? 0xd0000002u : 0xd4000002u) |
                                              ((gfx9() ? 662u : 303u) << 16) | (abs_mask << 8),
                                          256u | (257u << 9) | (neg_mask << 29)};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      for (uint32_t mode : {0u, 0xfu, 0xf0u}) {
        wf->set_mode_raw(mode);
        const bool flush_f16 = (mode & 0x80u) == 0;
        for (uint64_t exec : {wf->wf_size() == 64 ? ~0ull : 0xffffffffull, 0x55ull}) {
          SCOPED_TRACE(testing::Message() << " abs_mask=" << abs_mask << " neg_mask=" << neg_mask
                                          << " mode=" << mode << " exec=" << exec);
          wf->set_exec(exec);
          for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
            cu->write_vgpr(vb, lane, cases[lane % std::size(cases)].input);
            cu->write_vgpr(vb + 1, lane, cases[(lane + 3) % std::size(cases)].input);
            cu->write_vgpr(vb + 2, lane, 0xdeadbeef);
          }
          ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
          for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
            uint32_t expected = 0;
            for (uint32_t src = 0; src < 2; ++src) {
              uint32_t half = cases[(lane + 3 * src) % std::size(cases)].packed;
              if (abs_mask & (1u << src)) {
                half &= 0x7fff;
              }
              if (neg_mask & (1u << src)) {
                half ^= 0x8000;
              }
              if (flush_f16 && (half & 0x7c00) == 0) {
                half &= 0x8000;
              }
              expected |= half << (16 * src);
            }
            EXPECT_EQ(cu->read_vgpr(vb + 2, lane), exec & (1ull << lane) ? expected : 0xdeadbeefu)
                << "lane=" << lane;
          }
        }
      }
    }
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, PackedRtzDppPermutesBeforeSourceModifiers) {
  if (gfx9() || GetParam() == rocjitsu::IsaFamily::Rdna1 ||
      GetParam() == rocjitsu::IsaFamily::Rdna2) {
    GTEST_SKIP() << "This DPP8 encoding is available on RDNA3/3.5/4 and CDNA5.";
  }
  amdgpu::GpuMemory memory("packed_rtz_dpp_memory");
  amdgpu::L2Cache l2("packed_rtz_dpp_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "packed_rtz_dpp", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
  ASSERT_NE(wf, nullptr);
  const auto vb = wf->vgpr_alloc().base;
  // LLVM gfx11_asm_vop3_dpp8_from_vop2.s encodes v5, |v1|, -v2
  // with source-0 lanes reversed within each group of eight.
  const uint32_t words[] = {0xd52f0105, 0x400204e9, 0x05397701};
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  wf->set_exec(wf->wf_size() == 64 ? ~0ull : 0xffffffffull);
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vb + 1, lane, std::bit_cast<uint32_t>(-(1.0f + (lane % 8) / 8.0f)));
    cu->write_vgpr(vb + 2, lane, std::bit_cast<uint32_t>(2.0f + (lane % 8) / 4.0f));
  }
  ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    const uint32_t lo = 0x3c00 + (7 - lane % 8) * 128;
    const uint32_t hi = 0xc000 + (lane % 8) * 128;
    EXPECT_EQ(cu->read_vgpr(vb + 5, lane), lo | (hi << 16)) << "lane=" << lane;
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, PackedNormalizedRoundsOnceAndSaturatesSymmetrically) {
  struct Case {
    uint32_t input;
    uint16_t unorm, snorm, unorm_negated = 0;
  };
  // Physical RDNA3/4 witnesses: false FP32 midpoint ties, signed saturation,
  // exact midpoints, infinities and NaN. Rounding ignores MODE.FP_ROUND. The
  // only subnormal source (0x33800000 as F16 0x0001) gives 0 with or without
  // the MODE.FP_DENORM flush tested below. GFX9 and RDNA1-2 F16 results reuse
  // these RDNA3/4 witnesses and are not verified on hardware.
  constexpr Case second_source{0x3f000000, 0x8000, 0x4000};
  constexpr Case f32_only_cases[] = {
      {0x37c000c0, 0x0001, 0x0001},         {0x386000e0, 0x0003, 0x0002},
      {0x38b000b0, 0x0005, 0x0003},         {0x38f000f0, 0x0007, 0x0004},
      {0xbf800080, 0x0000, 0x8001, 0xffff}, {0xbf7fff00, 0x0000, 0x8001, 0xfffe},
      {0xbf7ffb00, 0x0000, 0x8003, 0xfffa}, {0xbf7ff700, 0x0000, 0x8005, 0xfff6}};
  // These witnesses are exactly representable in FP16 and exercise both widths.
  constexpr Case exact_half_cases[] = {{0x3f002000, 0x801f, 0x400f},
                                       {0x3f004000, 0x803f, 0x401f},
                                       {0x3f006000, 0x805f, 0x402f},
                                       {0x3f008000, 0x807f, 0x403f},
                                       {0x00000000, 0x0000, 0x0000},
                                       {0x33800000, 0x0000, 0x0000},
                                       second_source,
                                       {0x3f800000, 0xffff, 0x7fff},
                                       {0x40000000, 0xffff, 0x7fff},
                                       {0x7f800000, 0xffff, 0x7fff},
                                       {0x7fc00000, 0x0000, 0x0000},
                                       {0xbf800000, 0x0000, 0x8001, 0xffff},
                                       {0xc0000000, 0x0000, 0x8001, 0xffff},
                                       {0xff800000, 0x0000, 0x8001, 0xffff}};
  amdgpu::GpuMemory memory("packed_normalized_memory");
  amdgpu::L2Cache l2("packed_normalized_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "packed_normalized", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
  ASSERT_NE(wf, nullptr);
  const auto vb = wf->vgpr_alloc().base;
  for (bool half : {false, true}) {
    const bool early_rdna =
        GetParam() == rocjitsu::IsaFamily::Rdna1 || GetParam() == rocjitsu::IsaFamily::Rdna2;
    std::vector<Case> cases(std::begin(exact_half_cases), std::end(exact_half_cases));
    if (!half) {
      cases.insert(cases.end(), std::begin(f32_only_cases), std::end(f32_only_cases));
    }
    for (bool signed_result : {false, true}) {
      // F16 uses opcode 665 on GFX9 and 786 elsewhere; F32 uses 660 on GFX9,
      // 872 on RDNA1/2, and 801 on later targets. The unsigned opcode follows
      // the signed one.
      const uint32_t opcode = (half && gfx9() ? 665
                               : half         ? 786
                               : gfx9()       ? 660
                               : early_rdna   ? 872
                                              : 801) +
                              !signed_result;
      for (uint32_t abs_mask = 0; abs_mask < 4; ++abs_mask) {
        for (uint32_t neg_mask = 0; neg_mask < 4; ++neg_mask) {
          const uint32_t words[] = {(gfx9() ? 0xd0000002u : 0xd4000002u) | (opcode << 16) |
                                        (abs_mask << 8),
                                    256u | (257u << 9) | (neg_mask << 29)};
          std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
          ASSERT_NE(inst, nullptr);
          for (uint32_t mode : {0u, 0xfu}) {
            wf->set_mode_raw(mode);
            for (uint64_t exec : {wf->wf_size() == 64 ? ~0ull : 0xffffffffull, 0x55ull}) {
              SCOPED_TRACE(testing::Message() << " half=" << half << " signed=" << signed_result
                                              << " abs_mask=" << abs_mask << " neg_mask="
                                              << neg_mask << " mode=" << mode << " exec=" << exec);
              wf->set_exec(exec);
              for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
                const auto &c = cases[lane % cases.size()];
                const uint32_t input =
                    half ? util::f32_to_f16(std::bit_cast<float>(c.input)) : c.input;
                cu->write_vgpr(vb, lane, input);
                cu->write_vgpr(vb + 1, lane,
                               half ? util::f32_to_f16(std::bit_cast<float>(second_source.input))
                                    : second_source.input);
                cu->write_vgpr(vb + 2, lane, 0xdeadbeef);
              }
              ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
              for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
                const auto &c = cases[lane % cases.size()];
                uint32_t expected = 0;
                for (uint32_t source = 0; source < 2; ++source) {
                  const auto &value = source == 0 ? c : second_source;
                  const bool negate =
                      static_cast<bool>((abs_mask & (1u << source)) && (value.input >> 31)) ^
                      static_cast<bool>(neg_mask & (1u << source));
                  const uint16_t packed =
                      signed_result ? static_cast<uint16_t>(
                                          negate ? -static_cast<int16_t>(value.snorm) : value.snorm)
                      : negate ? value.unorm_negated
                               : value.unorm;
                  expected |= static_cast<uint32_t>(packed) << (16 * source);
                }
                EXPECT_EQ(cu->read_vgpr(vb + 2, lane),
                          exec & (1ull << lane) ? expected : 0xdeadbeefu)
                    << "lane=" << lane << " input=" << c.input;
              }
            }
          }
        }
      }
    }
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, PackedNormalizedHalfReadsOpSelSelectedHalves) {
  // Each source holds 0.5 in one half and -1.0 in the other; OP_SEL[0] and
  // OP_SEL[1] pick the high half of src0 and src1 independently.
  constexpr uint16_t kHalf = 0x3800, kMinusOne = 0xbc00;
  amdgpu::GpuMemory memory("packed_normalized_opsel_memory");
  amdgpu::L2Cache l2("packed_normalized_opsel_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "packed_normalized_opsel", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
  ASSERT_NE(wf, nullptr);
  const auto vb = wf->vgpr_alloc().base;
  for (bool signed_result : {false, true}) {
    const uint32_t opcode = (gfx9() ? 665u : 786u) + !signed_result;
    const bool newer_rdna = GetParam() == rocjitsu::IsaFamily::Rdna3 ||
                            GetParam() == rocjitsu::IsaFamily::Rdna3_5 ||
                            GetParam() == rocjitsu::IsaFamily::Rdna4;
    for (uint32_t opsel : {0u, 1u, 2u, 3u, 8u, 9u, 10u, 11u}) {
      if ((opsel & 8u) && !newer_rdna) {
        continue;
      }
      SCOPED_TRACE(testing::Message() << " signed=" << signed_result << " opsel=" << opsel);
      const uint32_t words[] = {(gfx9() ? 0xd0000002u : 0xd4000002u) | (opcode << 16) |
                                    (opsel << 11),
                                256u | (257u << 9)};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
      ASSERT_NE(inst, nullptr);
      wf->set_exec(wf->wf_size() == 64 ? ~0ull : 0xffffffffull);
      for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
        cu->write_vgpr(vb, lane,
                       opsel & 1u ? (uint32_t{kHalf} << 16) | kMinusOne
                                  : (uint32_t{kMinusOne} << 16) | kHalf);
        // OP_SEL[3] duplicates src0 on gfx1100, gfx1151 and gfx1201.
        // Select -1 from src1 in that case to distinguish the two sources.
        const bool b_high = bool(opsel & 2u) != bool(opsel & 8u);
        cu->write_vgpr(vb + 1, lane,
                       b_high ? (uint32_t{kHalf} << 16) | kMinusOne
                              : (uint32_t{kMinusOne} << 16) | kHalf);
        cu->write_vgpr(vb + 2, lane, 0xdeadbeef);
      }
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      const uint32_t expected = signed_result ? 0x40004000u : 0x80008000u;
      for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
        EXPECT_EQ(cu->read_vgpr(vb + 2, lane), expected) << "lane=" << lane;
      }
    }
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, PackedNormalizedHalfFlushesSubnormalSourcesUnderMode) {
  struct Case {
    bool signed_result;
    uint32_t neg_mask;
    uint16_t src0, src1;
    uint32_t mode, expected;
  };
  // MODE[6] allows F16 input denormals. 0x30 allows only F32 denormals and
  // 0xc0 only F16/F64 ones, so reading the wrong MODE field changes the result.
  // 0x40 and 0x80 separate the input bit from the output bit. Source modifiers
  // precede the flush. gfx1100, gfx1151 and gfx1201 match these results.
  // CDNA1-5 and RDNA1/2 reuse them without hardware verification.
  constexpr Case cases[] = {
      {true, 0, 0x3c00, 0x83ff, 0x30, 0x00007fff},  {true, 0, 0x3c00, 0x83ff, 0xc0, 0xfffe7fff},
      {true, 0, 0x3c00, 0x83ff, 0x40, 0xfffe7fff},  {true, 0, 0x3c00, 0x83ff, 0x80, 0x00007fff},
      {true, 0, 0x3c00, 0x83ff, 0x00, 0x00007fff},  {true, 0, 0x3c00, 0x83ff, 0x0f, 0x00007fff},
      {true, 2, 0x0000, 0x83ff, 0x00, 0x00000000},  {true, 2, 0x0000, 0x83ff, 0xf0, 0x00020000},
      {false, 0, 0x3c00, 0x03ff, 0x30, 0x0000ffff}, {false, 0, 0x3c00, 0x03ff, 0xc0, 0x0004ffff},
      {false, 0, 0x3c00, 0x03ff, 0x40, 0x0004ffff}, {false, 0, 0x3c00, 0x03ff, 0x80, 0x0000ffff},
      {false, 1, 0x83ff, 0x3c00, 0x30, 0xffff0000}, {false, 1, 0x83ff, 0x3c00, 0xc0, 0xffff0004}};
  amdgpu::GpuMemory memory("packed_normalized_subnormal_memory");
  amdgpu::L2Cache l2("packed_normalized_subnormal_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(cu, "packed_normalized_subnormal",
                                                                  cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
  ASSERT_NE(wf, nullptr);
  const auto vb = wf->vgpr_alloc().base;
  for (const auto &c : cases) {
    SCOPED_TRACE(testing::Message()
                 << " signed=" << c.signed_result << " neg=" << c.neg_mask << " src0=" << c.src0
                 << " src1=" << c.src1 << " mode=" << c.mode);
    const uint32_t opcode = (gfx9() ? 665u : 786u) + !c.signed_result;
    const uint32_t words[] = {(gfx9() ? 0xd0000002u : 0xd4000002u) | (opcode << 16),
                              256u | (257u << 9) | (c.neg_mask << 29)};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    wf->set_mode_raw(c.mode);
    const uint64_t exec = 0x55ull;
    wf->set_exec(exec);
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      cu->write_vgpr(vb, lane, c.src0);
      cu->write_vgpr(vb + 1, lane, c.src1);
      cu->write_vgpr(vb + 2, lane, 0xdeadbeef);
    }
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      EXPECT_EQ(cu->read_vgpr(vb + 2, lane), exec & (1ull << lane) ? c.expected : 0xdeadbeefu)
          << "lane=" << lane;
    }
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, UnaryNormalizedHalfRoundsOnceAndAppliesModifiers) {
  struct Case {
    uint16_t input, unorm_magnitude, snorm_magnitude;
  };
  // Physical RDNA3/4 witnesses: exact halves, saturation, infinities and NaN.
  // For 0x3801, FP32 scaling creates a false midpoint: 32799.49951171875 -> 32799.5.
  constexpr Case cases[] = {
      {0x0000, 0, 0},           {0x0001, 0, 0},           {0x3800, 0x8000, 0x4000},
      {0x3801, 0x801f, 0x400f}, {0xb801, 0x801f, 0x400f}, {0x3c00, 0xffff, 0x7fff},
      {0xbc00, 0xffff, 0x7fff}, {0x3c01, 0xffff, 0x7fff}, {0xbc01, 0xffff, 0x7fff},
      {0x7c00, 0xffff, 0x7fff}, {0xfc00, 0xffff, 0x7fff}, {0x7e01, 0, 0}};
  const bool preserve_high = !gfx9();
  amdgpu::GpuMemory memory("unary_normalized_memory");
  amdgpu::L2Cache l2("unary_normalized_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "unary_normalized", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
  ASSERT_NE(wf, nullptr);
  const auto vb = wf->vgpr_alloc().base;
  for (bool vop3 : {false, true}) {
    for (bool signed_result : {false, true}) {
      // GFX9 uses VOP1 77 / VOP3 397; later encodings use VOP1 99 / VOP3 483.
      // The unsigned opcode follows the signed one.
      const uint32_t opcode =
          (vop3 ? (gfx9() ? 397u : 483u) : (gfx9() ? 77u : 99u)) + !signed_result;
      for (uint32_t modifiers = 0; modifiers < (vop3 ? 4u : 1u); ++modifiers) {
        const uint32_t abs_mask = modifiers & 1u;
        const uint32_t neg_mask = modifiers >> 1;
        const uint32_t words[] = {
            vop3 ? ((gfx9() ? 0xd0000002u : 0xd4000002u) | (opcode << 16) | (abs_mask << 8))
                 : (0x7e000100u | (2u << 17) | (opcode << 9)),
            256u | (neg_mask << 29)};
        std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
        ASSERT_NE(inst, nullptr);
        for (uint32_t mode : {0u, 0x5u, 0xau, 0xfu}) {
          wf->set_mode_raw(mode);
          for (uint64_t exec : {wf->wf_size() == 64 ? ~0ull : 0xffffffffull, 0x55ull}) {
            SCOPED_TRACE(testing::Message() << " vop3=" << vop3 << " signed=" << signed_result
                                            << " abs_mask=" << abs_mask << " neg_mask=" << neg_mask
                                            << " mode=" << mode << " exec=" << exec);
            wf->set_exec(exec);
            for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
              cu->write_vgpr(vb, lane, 0xdead0000u | cases[lane % std::size(cases)].input);
              cu->write_vgpr(vb + 2, lane, 0xabcd1234);
            }
            ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
            for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
              const auto &c = cases[lane % std::size(cases)];
              const bool negative = ((c.input & 0x8000) != 0 && !abs_mask) ^ (neg_mask != 0);
              const uint16_t low =
                  signed_result
                      ? static_cast<uint16_t>(negative ? -c.snorm_magnitude : c.snorm_magnitude)
                      : (negative ? 0 : c.unorm_magnitude);
              const uint32_t expected = low | (preserve_high ? 0xabcd0000u : 0);
              EXPECT_EQ(cu->read_vgpr(vb + 2, lane), exec & (1ull << lane) ? expected : 0xabcd1234u)
                  << "lane=" << lane << " input=" << c.input;
            }
          }
        }
      }
    }
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, FrexpExponentIsSignedIntegerWithoutOutputModifiers) {
  struct Case {
    uint16_t f16;
    uint64_t f64;
    int32_t f16_exponent, f64_exponent;
    bool subnormal = false;
  };
  // gfx1100/gfx1201 captures cover 1.0 and 0.25 for F16 (VOP1 and VOP3) and
  // 1.0 for F64 VOP3; gfx942/gfx950 captures show OMOD=2 leaves the exponent.
  // gfx1100/gfx1201 give exponent 0 for subnormal sources when MODE.FP_DENORM
  // flushes F16/F64 inputs.
  constexpr Case cases[] = {{0x3c00, 0x3ff0000000000000, 1, 1},
                            {0x3400, 0x3fd0000000000000, -1, -1},
                            {0xc000, 0xc008000000000000, 2, 2},
                            {0x7bff, 0x40effc0000000000, 16, 16},
                            {0x0000, 0x0000000000000000, 0, 0},
                            {0x0001, 0x0000000000000001, -23, -1073, true},
                            {0x83ff, 0x800fffffffffffff, -14, -1022, true}};
  const bool early_rdna =
      GetParam() == rocjitsu::IsaFamily::Rdna1 || GetParam() == rocjitsu::IsaFamily::Rdna2;
  const bool true16 = !gfx9() && !early_rdna;
  const bool preserve_high = !gfx9();
  amdgpu::GpuMemory memory("frexp_exponent_memory");
  amdgpu::L2Cache l2("frexp_exponent_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "frexp_exponent", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
  ASSERT_NE(wf, nullptr);
  const auto vb = wf->vgpr_alloc().base;
  for (bool f64 : {false, true}) {
    for (bool vop3 : {false, true}) {
      // GFX9 uses VOP1 67/48 and VOP3 387/368; later encodings use VOP1 90/60
      // and VOP3 474/444 for the F16/F64 forms.
      const uint32_t opcode = vop3 ? (gfx9() ? (f64 ? 368u : 387u) : (f64 ? 444u : 474u))
                                   : (gfx9() ? (f64 ? 48u : 67u) : (f64 ? 60u : 90u));
      // VOP3 OP_SEL[3] selects the F16 destination half on true16 targets.
      const uint32_t high_destinations = vop3 && !f64 && true16 ? 2u : 1u;
      for (uint32_t high = 0; high < high_destinations; ++high) {
        for (uint32_t modifiers = 0; modifiers < (vop3 ? 8u : 1u); ++modifiers) {
          const uint32_t omod = modifiers & 3u;
          const uint32_t clamp = modifiers >> 2;
          const uint32_t words[] = {vop3 ? ((gfx9() ? 0xd0000004u : 0xd4000004u) | (opcode << 16) |
                                            (clamp << 15) | (high << 14))
                                         : (0x7e000100u | (4u << 17) | (opcode << 9)),
                                    256u | (omod << 27)};
          std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
          ASSERT_NE(inst, nullptr);
          for (uint32_t mode : {0u, 0xf0u}) {
            wf->set_mode_raw(mode);
            for (uint64_t exec : {wf->wf_size() == 64 ? ~0ull : 0xffffffffull, 0x55ull}) {
              SCOPED_TRACE(testing::Message()
                           << " f64=" << f64 << " vop3=" << vop3 << " high=" << high << " omod="
                           << omod << " clamp=" << clamp << " mode=" << mode << " exec=" << exec);
              wf->set_exec(exec);
              for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
                const auto &c = cases[lane % std::size(cases)];
                cu->write_vgpr(vb, lane,
                               f64 ? static_cast<uint32_t>(c.f64) : (0xdead0000u | c.f16));
                cu->write_vgpr(vb + 1, lane, static_cast<uint32_t>(c.f64 >> 32));
                cu->write_vgpr(vb + 4, lane, 0xa5a5a5a5u);
              }
              ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
              for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
                const auto &c = cases[lane % std::size(cases)];
                const bool flushed = c.subnormal && !(mode & 0x40u);
                const int32_t exponent = flushed ? 0 : f64 ? c.f64_exponent : c.f16_exponent;
                const uint32_t half = static_cast<uint16_t>(exponent);
                const uint32_t expected = f64             ? static_cast<uint32_t>(exponent)
                                          : high          ? (half << 16) | 0xa5a5u
                                          : preserve_high ? 0xa5a50000u | half
                                                          : half;
                EXPECT_EQ(cu->read_vgpr(vb + 4, lane),
                          exec & (1ull << lane) ? expected : 0xa5a5a5a5u)
                    << "lane=" << lane << " exponent=" << exponent;
              }
            }
          }
        }
      }
    }
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, FrexpMantissaFlushesSubnormalSourcesUnderMode) {
  struct Case {
    uint16_t f16, f16_kept;
    uint64_t f64, f64_kept;
    bool subnormal;
  };
  // gfx1201 captures: a flushed subnormal gives a signed zero mantissa, a kept
  // one is normalized.
  constexpr Case cases[] = {{0x3c00, 0x3800, 0x3ff0000000000000, 0x3fe0000000000000, false},
                            {0x0001, 0x3800, 0x0000000000000001, 0x3fe0000000000000, true},
                            {0x83ff, 0xbbfe, 0x800fffffffffffff, 0xbfeffffffffffffe, true}};
  const bool preserve_high = !gfx9();
  amdgpu::GpuMemory memory("frexp_mantissa_memory");
  amdgpu::L2Cache l2("frexp_mantissa_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "frexp_mantissa", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
  ASSERT_NE(wf, nullptr);
  const auto vb = wf->vgpr_alloc().base;
  wf->set_exec(wf->wf_size() == 64 ? ~0ull : 0xffffffffull);
  for (bool f64 : {false, true}) {
    for (bool vop3 : {false, true}) {
      // GFX9 uses VOP1 66/49 and VOP3 386/369; later encodings use VOP1 89/61
      // and VOP3 473/445 for the F16/F64 forms.
      const uint32_t opcode = vop3 ? (gfx9() ? (f64 ? 369u : 386u) : (f64 ? 445u : 473u))
                                   : (gfx9() ? (f64 ? 49u : 66u) : (f64 ? 61u : 89u));
      const uint32_t words[] = {vop3 ? ((gfx9() ? 0xd0000004u : 0xd4000004u) | (opcode << 16))
                                     : (0x7e000100u | (4u << 17) | (opcode << 9)),
                                256u};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
      ASSERT_NE(inst, nullptr);
      for (uint32_t mode : {0u, 0xf0u}) {
        SCOPED_TRACE(testing::Message() << " f64=" << f64 << " vop3=" << vop3 << " mode=" << mode);
        wf->set_mode_raw(mode);
        for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
          const auto &c = cases[lane % std::size(cases)];
          cu->write_vgpr(vb, lane, f64 ? static_cast<uint32_t>(c.f64) : (0xdead0000u | c.f16));
          cu->write_vgpr(vb + 1, lane, static_cast<uint32_t>(c.f64 >> 32));
          cu->write_vgpr(vb + 4, lane, 0xa5a5a5a5u);
          cu->write_vgpr(vb + 5, lane, 0xa5a5a5a5u);
        }
        ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
        for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
          const auto &c = cases[lane % std::size(cases)];
          const bool flushed = c.subnormal && !(mode & 0x40u);
          if (f64) {
            const uint64_t expected = flushed ? c.f64 & 0x8000000000000000u : c.f64_kept;
            const uint64_t actual =
                cu->read_vgpr(vb + 4, lane) | (uint64_t{cu->read_vgpr(vb + 5, lane)} << 32);
            EXPECT_EQ(actual, expected) << "lane=" << lane;
          } else {
            const uint32_t half = flushed ? c.f16 & 0x8000u : c.f16_kept;
            EXPECT_EQ(cu->read_vgpr(vb + 4, lane), half | (preserve_high ? 0xa5a50000u : 0))
                << "lane=" << lane;
          }
        }
      }
    }
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, HalfToFloatAppliesOutputModifiers) {
  struct Case {
    uint16_t input;
    uint32_t mode, omod;
    bool clamp;
    uint32_t legacy, modern;
  };
  // Captured on gfx1100/gfx1201. OMOD uses the F32 output-denorm control,
  // while widening flushes half inputs using the F16 input-denorm control.
  constexpr Case cases[] = {
      {0x3400, 0, 1, false, 0x3f000000, 0x3f000000},
      {0x3400, 0, 2, false, 0x3f800000, 0x3f800000},
      {0x3400, 0, 3, false, 0x3e000000, 0x3e000000},
      {0x3400, 0x20, 1, false, 0x3e800000, 0x3f000000},
      {0x3400, 0x80, 1, false, 0x3f000000, 0x3f000000},
      {0x3400, 0x200, 1, false, 0x3e800000, 0x3f000000},
      {0x0001, 0x40, 1, false, 0x34000000, 0x34000000},
      {0x0001, 0x10, 1, false, 0, 0},
      {0x4000, 0, 0, true, 0x3f800000, 0x3f800000},
      {0xc000, 0, 0, true, 0, 0},
      {0x3800, 0, 2, true, 0x3f800000, 0x3f800000},
      {0x8000, 0, 1, false, 0, 0},
      {0x7c01, 0, 1, false, 0x7f802000, 0x7fc02000},
      {0x7c01, 0, 0, true, 0x7f802000, 0},
  };
  const bool modern =
      GetParam() == rocjitsu::IsaFamily::Rdna4 || GetParam() == rocjitsu::IsaFamily::Cdna5;
  amdgpu::GpuMemory memory("half_output_memory");
  amdgpu::L2Cache l2("half_output_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "half_output", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  const uint32_t vb = wf->vgpr_alloc().base;
  for (const auto &test : cases) {
    const uint32_t words[] = {(gfx9() ? 0xd14b0002u : 0xd58b0002u) | (uint32_t{test.clamp} << 15),
                              256u | (test.omod << 27)};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    wf->set_mode_raw(test.mode);
    for (uint64_t exec : {wf->wf_size() == 64 ? ~0ull : 0xffffffffull, 0x55ull}) {
      wf->set_exec(exec);
      for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
        cu->write_vgpr(vb, lane, test.input);
        cu->write_vgpr(vb + 2, lane, 0xdeadbeef);
      }
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
        EXPECT_EQ(cu->read_vgpr(vb + 2, lane),
                  exec & (1ull << lane) ? (modern ? test.modern : test.legacy) : 0xdeadbeefu)
            << "input=" << test.input << " mode=" << test.mode << " omod=" << test.omod
            << " clamp=" << test.clamp << " lane=" << lane;
      }
    }
  }
  wf->halt();
}

TEST_P(Vop3ConversionModifierTest, HalfInputConversionsApplyModifiersAndMode) {
  struct Case {
    uint16_t half;
    uint32_t widened;
    uint16_t unsigned_value, signed_positive, signed_negative;
  };
  // Raw outputs from physical gfx1100/gfx1201, including signaling NaNs.
  constexpr Case cases[] = {
      {0x0000, 0x00000000, 0, 0, 0},
      {0x0001, 0x33800000, 0, 0, 0},
      {0x03ff, 0x387fc000, 0, 0, 0},
      {0x0400, 0x38800000, 0, 0, 0},
      {0x3e00, 0x3fc00000, 1, 1, 0xffff},
      {0x47c0, 0x40f80000, 7, 7, 0xfff9},
      {0x77ff, 0x46ffe000, 32752, 32752, 0x8010},
      {0x7800, 0x47000000, 32768, 32767, 0x8000},
      {0x7bff, 0x477fe000, 65504, 32767, 0x8000},
      {0x7c00, 0x7f800000, 65535, 32767, 0x8000},
      {0x7c01, 0x7f802000, 0, 0, 0},
      {0x7e01, 0x7fc02000, 0, 0, 0},
  };
  const bool early_rdna =
      GetParam() == rocjitsu::IsaFamily::Rdna1 || GetParam() == rocjitsu::IsaFamily::Rdna2;
  const bool preserve_half = !gfx9();
  const bool always_quiet =
      GetParam() == rocjitsu::IsaFamily::Rdna4 || GetParam() == rocjitsu::IsaFamily::Cdna5;
  amdgpu::GpuMemory memory("half_input_memory");
  amdgpu::L2Cache l2("half_input_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = gfx9() ? 102 : 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "half_input", cfg, &memory, &l2));
  auto decoder = Decoder::create(GetParam());
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
  ASSERT_NE(wf, nullptr);
  const auto vb = wf->vgpr_alloc().base;
  for (bool vop3 : {false, true}) {
    for (uint32_t kind = 0; kind < 3; ++kind) {
      const bool floating = kind == 2;
      // Unsigned/signed VOP1 opcodes 59/60 on GFX9, 82/83 on later targets.
      const uint32_t vop1_op = floating ? 11u : (gfx9() ? 59u : 82u) + kind;
      const uint32_t opcode = vop1_op + (vop3 ? (gfx9() ? 320u : 384u) : 0u);
      for (uint32_t half = 0; half < (vop3 && !early_rdna && (floating || preserve_half) ? 2u : 1u);
           ++half) {
        for (uint32_t modifiers = 0; modifiers < (vop3 ? 4u : 1u); ++modifiers) {
          const uint32_t abs_mask = modifiers & 1u;
          const uint32_t neg_mask = modifiers >> 1;
          const uint32_t opsel = half | (!floating ? half << 3 : 0u);
          const uint32_t words[] = {vop3 ? ((gfx9() ? 0xd0000002u : 0xd4000002u) | (opcode << 16) |
                                            (abs_mask << 8) | (opsel << 11))
                                         : (0x7e000100u | (2u << 17) | (opcode << 9)),
                                    256u | (neg_mask << 29)};
          std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
          ASSERT_NE(inst, nullptr);
          for (uint32_t mode : {0u, 0x20fu, 0x40u, 0x24fu, 0x80u, 0x28fu, 0xc0u, 0x2cfu}) {
            wf->set_mode_raw(mode);
            for (uint64_t exec : {wf->wf_size() == 64 ? ~0ull : 0xffffffffull, 0x55ull}) {
              SCOPED_TRACE(testing::Message()
                           << " vop3=" << vop3 << " kind=" << kind << " half=" << half
                           << " abs_mask=" << abs_mask << " neg_mask=" << neg_mask
                           << " mode=" << mode << " exec=" << exec);
              wf->set_exec(exec);
              for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
                const uint32_t input =
                    cases[(lane / 2) % std::size(cases)].half | ((lane & 1u) << 15);
                cu->write_vgpr(vb, lane, half ? (input << 16) | 0xdead : input | 0xdead0000u);
                cu->write_vgpr(vb + 2, lane, 0xabcd1234u);
              }
              ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
              for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
                const auto &c = cases[(lane / 2) % std::size(cases)];
                const bool negative = ((lane & 1u) && !abs_mask) ^ (neg_mask != 0);
                uint32_t expected;
                if (floating) {
                  expected = c.widened;
                  if (!(mode & 0x40u) && c.half < 0x0400u) {
                    expected = 0;
                  }
                  if ((always_quiet || (mode & 0x200u)) && c.half > 0x7c00u) {
                    expected |= 0x00400000u;
                  }
                  expected |= negative ? 0x80000000u : 0;
                } else {
                  const uint32_t value = kind == 0
                                             ? (negative ? 0 : c.unsigned_value)
                                             : (negative ? c.signed_negative : c.signed_positive);
                  expected = preserve_half ? (half ? (value << 16) | 0x1234u : value | 0xabcd0000u)
                                           : value;
                }
                EXPECT_EQ(cu->read_vgpr(vb + 2, lane),
                          exec & (1ull << lane) ? expected : 0xabcd1234u)
                    << "lane=" << lane << " input=" << c.half;
              }
            }
          }
        }
      }
    }
  }
  wf->halt();
}
} // namespace
