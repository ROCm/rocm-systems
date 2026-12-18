// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file scalar_f16_constant_test.cpp
/// @brief Decoded scalar F16 source formatting and full-word destination controls.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/operand.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace {
using namespace rocjitsu;

TEST(ScalarF16ConstantTest, Rdna35MinFormatsNumericInlineFloats) {
  amdgpu::GpuMemory memory{"rdna35_scalar_f16"};
  amdgpu::L2Cache cache{"rdna35_scalar_f16_cache"};
  amdgpu::ComputeUnitCore::Config config{};
  // Keep bitwise and FP-status checks independent of the application default.
  config.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactBestEffort;
  config.arch = rocjitsu::IsaFamily::Rdna3_5;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 16;
  config.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "rdna35_scalar_f16", config, &memory, &cache));
  auto decoder = Decoder::create(config.arch);
  ASSERT_NE(decoder, nullptr);
  auto *wave = cu->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf);
  ASSERT_NE(wave, nullptr);
  wave->set_exec(0);
  util::FailureOr<uint32_t> encoding =
      build_sop2_encoding(config.arch, rdna3_5::kSMinF16Sop2, 4, 242, 244);
  ASSERT_TRUE(encoding.succeeded());
  const std::array<uint32_t, 2> words{encoding.value(), 0};
  std::unique_ptr<Instruction> instruction(decode_valid(*decoder, words.data()));
  ASSERT_NE(instruction, nullptr);
  cu->write_sgpr(wave->sgpr_alloc().base + 4, 0xDEADBEEFu);
  EXPECT_TRUE(cu->execute_instruction(instruction.get(), *wave).succeeded());
  EXPECT_EQ(cu->read_sgpr(wave->sgpr_alloc().base + 4), 0x00003C00u);
  wave->halt();
}

TEST(Rdna35ScalarFp, WaveModesAndExceptionsWithEmptyExec) {
  amdgpu::GpuMemory memory{"scalar_fp_memory"};
  amdgpu::L2Cache l2{"scalar_fp_l2"};
  amdgpu::ComputeUnitCore::Config config{};
  // FP causes are reported only in BitExactStrictWithFpStatus.
  config.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus;
  config.arch = rocjitsu::IsaFamily::Rdna3_5;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 16;
  config.lds_size_kb = 64;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "scalar_fp", config, &memory, &l2));
  auto decoder = Decoder::create(config.arch);
  ASSERT_NE(decoder, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0);
  const auto base = wf->sgpr_alloc().base;
  struct Case {
    const char *mnemonic;
    uint32_t word, mode, a, b, old_dst, expected_dst, expected_causes;
    bool expected_scc;
  };
  constexpr uint32_t ieee = 1u << 9, denorm = 0xf0u, sat = 1u << 23, sentinel = 0xdeadbeef;
  constexpr std::array cases{
      Case{"s_add_f32", 0xa0020100, ieee | 1, 0x3f800000, 0x33800000, 0, 0x3f800001, 32, false},
      Case{"s_add_f16", 0xa4820100, ieee | 4, 0x3c00, 0x1000, sentinel, 0x3c01, 32, false},
      Case{"s_cvt_f32_i32", 0xbe826400, ieee | 1, 0x1000001, 0, 0, 0x4b800001, 32, false},
      Case{"s_cmp_eq_f32", 0xbf420100, ieee, 1, 0, sentinel, sentinel, 0, true},
      Case{"s_cmp_eq_f16", 0xbf520100, ieee | denorm, 1, 0, sentinel, sentinel, 2, false},
      Case{"s_ceil_f32", 0xbe826000, ieee, 1, 0, 0, 0, 0, false},
      Case{"s_fmac_f16", 0xa7020100, ieee, 0x0561, 0x4df3, 0x46f2, 0x46f3, 32, false},
      Case{"s_mul_f16", 0xa6820100, ieee | sat, 0x7bff, 0x4000, 0, 0x7bff, 40, false},
      Case{"s_mul_f32", 0xa2020100, ieee, 0x7f800000, 0, 0, 0xffc00000, 1, false},
      Case{"s_mul_f32", 0xa2020100, ieee | (1u << 8), 0x7f800000, 0, 0, 0xffc00000, 0, false},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.mnemonic);
    // A prior sticky occurrence still produces fresh causes when the gate is open.
    for (uint32_t seed : {0x80u, 0xffu}) {
      wf->set_mode_raw(test.mode);
      wf->write_scc(false);
      wf->set_trapsts(seed);
      wf->clear_pending_alu_causes();
      cu->write_sgpr(base, test.a);
      cu->write_sgpr(base + 1, test.b);
      cu->write_sgpr(base + 2, test.old_dst);
      const std::array<uint32_t, 2> words{test.word, 0};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      ASSERT_EQ(std::string_view(inst->mnemonic()), test.mnemonic);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_sgpr(base + 2), test.expected_dst);
      EXPECT_EQ(wf->read_scc(), test.expected_scc);
      EXPECT_EQ(wf->trapsts(), seed | test.expected_causes);
      EXPECT_EQ(wf->pending_alu_causes(), test.expected_causes);
    }
  }
  wf->halt();
}

// On gfx1151, SALU and one active VALU lane give the same result bits and FP causes.
// Scalar FP16 zero-extends its result. True16 VALU retains the other half.
TEST(Rdna35ScalarFp, PairedScalarAndVectorResultsAndCauses) {
  using namespace rdna3_5;
  // A signaling NaN as FP32 or low FP16, and inexact when converted from I32/U32.
  constexpr uint32_t snan = 0x7f807c11;
  struct Pair {
    uint32_t scalar, vector;
    uint32_t input = snan;
  };
  // s16 <- s20, s22 and v0 <- v8, v16. S_CVT_HI_F32_F16 pairs with v8.h.
  constexpr uint16_t v8 = 256 + 8, v8_hi = v8 + 128;
  const auto unary = [](uint16_t scalar, uint16_t vector) {
    const bool high = scalar == kSCvtHiF32F16Sop1;
    return Pair{build_sop1(scalar, {.ssrc0 = 20, .sdst = 16})[0],
                build_vop1(vector, {.src0 = high ? v8_hi : v8})[0], high ? 0x7c017c11u : snan};
  };
  const auto binary = [](uint16_t scalar, uint16_t vector) {
    return Pair{build_sop2(scalar, {.ssrc0 = 20, .ssrc1 = 22, .sdst = 16})[0],
                build_vop2(vector, {.src0 = v8, .vsrc1 = 16})[0]};
  };

  for (int lanes : {32, 64}) {
    amdgpu::GpuMemory memory{"rdna35_scalar_pairs"};
    amdgpu::L2Cache l2{"rdna35_scalar_pairs"};
    amdgpu::ComputeUnitCore::Config config{};
    config.arch = IsaFamily::Rdna3_5;
    config.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 104;
    config.vgprs_per_wf = 24;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        test::initialize_compute_unit(cu, "scalar_pairs", config, &memory, &l2));
    auto decoder = Decoder::create(config.arch);
    ASSERT_NE(decoder, nullptr);
    auto *wf = cu->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf, lanes);
    ASSERT_NE(wf, nullptr);
    const auto s = wf->sgpr_alloc().base, v = wf->vgpr_alloc().base;
    wf->set_exec(1);

    enum Destination { Half, Word, Predicate };
    // Golden values and causes with IEEE and denormals enabled, measured on gfx1151.
    const auto check = [&](Pair op, Destination dst, uint32_t nan, uint32_t tiny,
                           uint32_t nan_cause = 1, uint32_t tiny_cause = 2) {
      constexpr uint32_t literal = 0x3f800000; // FMAAK/FMAMK
      auto scalar = decoder->decode_window(std::array{op.scalar, literal});
      auto vector = decoder->decode_window(std::array{op.vector, literal});
      ASSERT_TRUE(scalar.succeeded());
      ASSERT_TRUE(vector.succeeded());
      constexpr uint32_t denorm = 0x00010001; // Subnormal as FP32 and in both FP16 halves.
      const uint32_t keep = dst == Half ? 0xbeef0000 : 0;
      // Also pair legacy NaN handling and independent FP16/FP32 input flushing.
      for (uint32_t mode : {0x2f0u, 0x3f0u, 0x0f0u, 0x230u, 0x2c0u}) {
        for (uint32_t a : {op.input, denorm}) {
          SCOPED_TRACE(testing::Message() << scalar.value()->mnemonic() << " wave" << lanes
                                          << std::hex << " mode " << mode << " input " << a);
          constexpr uint32_t seed = 0x40;
          wf->set_mode_raw(mode);
          wf->set_trapsts(seed);
          cu->write_sgpr(s + 16, keep);
          cu->write_sgpr(s + 20, a);
          cu->write_sgpr(s + 22, 0);
          ASSERT_TRUE(cu->execute_instruction(scalar.value().get(), *wf).succeeded());
          const uint32_t result = dst == Predicate ? wf->read_scc() : cu->read_sgpr(s + 16);
          const uint32_t status = wf->trapsts();
          if (dst == Half) {
            EXPECT_EQ(result >> 16, 0U);
          }
          if (mode == 0x2f0 || mode == 0x3f0) {
            EXPECT_EQ(result, a == denorm ? tiny : nan);
            const auto cause = a == denorm ? tiny_cause : nan_cause;
            EXPECT_EQ(status, mode == 0x3f0 ? seed : seed | cause);
          }
          wf->set_trapsts(seed);
          cu->write_vgpr(v, 0, keep);
          cu->write_vgpr(v + 8, 0, a);
          cu->write_vgpr(v + 16, 0, 0);
          ASSERT_TRUE(cu->execute_instruction(vector.value().get(), *wf).succeeded());
          EXPECT_EQ(dst == Predicate ? wf->vcc() : cu->read_vgpr(v, 0), result | keep);
          EXPECT_EQ(wf->trapsts(), status);
        }
      }
    };

    constexpr uint32_t q16 = 0x7e11, q32 = 0x7fc07c11;
    check(binary(kSAddF16Sop2, kVAddF16Vop2), Half, q16, 1);
    check(binary(kSSubF16Sop2, kVSubF16Vop2), Half, q16, 1);
    check(binary(kSMulF16Sop2, kVMulF16Vop2), Half, q16, 0);
    check(binary(kSMinF16Sop2, kVMinF16Vop2), Half, q16, 0);
    check(binary(kSMaxF16Sop2, kVMaxF16Vop2), Half, q16, 1);
    check(binary(kSFmacF16Sop2, kVFmacF16Vop2), Half, q16, 0);
    check(unary(kSCeilF16Sop1, kVCeilF16Vop1), Half, q16, 0x3c00);
    check(unary(kSFloorF16Sop1, kVFloorF16Vop1), Half, q16, 0);
    check(unary(kSTruncF16Sop1, kVTruncF16Vop1), Half, q16, 0);
    check(unary(kSRndneF16Sop1, kVRndneF16Vop1), Half, q16, 0);
    check(binary(kSAddF32Sop2, kVAddF32Vop2), Word, q32, 0x10001);
    check(binary(kSSubF32Sop2, kVSubF32Vop2), Word, q32, 0x10001);
    check(binary(kSMulF32Sop2, kVMulF32Vop2), Word, q32, 0);
    check(binary(kSMinF32Sop2, kVMinF32Vop2), Word, q32, 0);
    check(binary(kSMaxF32Sop2, kVMaxF32Vop2), Word, q32, 0x10001);
    check(binary(kSFmacF32Sop2, kVFmacF32Vop2), Word, q32, 0);
    check(binary(kSFmaakF32Sop2, kVFmaakF32Vop2), Word, q32, 0x3f800000);
    check(binary(kSFmamkF32Sop2, kVFmamkF32Vop2), Word, q32, 0x10001);
    check(unary(kSCeilF32Sop1, kVCeilF32Vop1), Word, q32, 0x3f800000);
    check(unary(kSFloorF32Sop1, kVFloorF32Vop1), Word, q32, 0);
    check(unary(kSTruncF32Sop1, kVTruncF32Vop1), Word, q32, 0);
    check(unary(kSRndneF32Sop1, kVRndneF32Vop1), Word, q32, 0);
    check(unary(kSCvtF32I32Sop1, kVCvtF32I32Vop1), Word, 0x4eff00f8, 0x47800080, 32, 0);
    check(unary(kSCvtF32U32Sop1, kVCvtF32U32Vop1), Word, 0x4eff00f8, 0x47800080, 32, 0);
    check(unary(kSCvtI32F32Sop1, kVCvtI32F32Vop1), Word, 0, 0);
    check(unary(kSCvtU32F32Sop1, kVCvtU32F32Vop1), Word, 0, 0);
    check(unary(kSCvtF16F32Sop1, kVCvtF16F32Vop1), Half, 0x7e03, 0, 1, 0x32);
    check(unary(kSCvtF32F16Sop1, kVCvtF32F16Vop1), Word, 0x7fc22000, 0x33800000);
    check(unary(kSCvtHiF32F16Sop1, kVCvtF32F16Vop1), Word, 0x7fc02000, 0x33800000);
    check(binary(kSCvtPkRtzF16F32Sop2, kVCvtPkRtzF16F32Vop2), Word, 0x7e03, 0, 0, 0);

    // SOPC and VOPC share predicate bits LT=1, EQ=2, GT=4 and UNORDERED=8.
    for (bool half : {false, true}) {
      for (int p = 1; p <= 14; ++p) {
        auto sopc = (half ? kSCmpLtF16Sopc : kSCmpLtF32Sopc) + p - 1;
        auto vopc = (half ? kVCmpLtF16Vopc : kVCmpLtF32Vopc) + p - 1;
        check({build_sopc(sopc, {.ssrc0 = 20, .ssrc1 = 22})[0],
               build_vopc(vopc, {.src0 = v8, .vsrc1 = 16})[0]},
              Predicate, bool(p & 8), bool(p & 4));
      }
    }
    wf->halt();
  }
}

// Scalar arithmetic executes with empty EXEC and reads sources before an aliased SGPR write.
TEST(Rdna35ScalarFp, NanPolicyAndAliasing) {
  struct Case {
    uint32_t word, mode, a, b, expected, causes;
    bool half;
  };
  constexpr Case cases[] = {
      {0xa0020100, 0xf0, 0x7f800123, 0x3f800000, 0x7f800123, 1, false},
      {0xa0020100, 0x2f0, 0x7f800123, 0x3f800000, 0x7fc00123, 1, false},
      {0xa1020100, 0xf0, 0x7f800123, 0x3f800000, 0x3f800000, 1, false},
      {0xa1020100, 0x2f0, 0x7f800123, 0x3f800000, 0x7fc00123, 1, false},
      {0xbe826000, 0xf0, 0x7f800123, 0, 0x7f800123, 1, false},
      {0xbe826000, 0x2f0, 0x7f800123, 0, 0x7fc00123, 1, false},
      {0xbe826800, 0xf0, 0x7f812345, 0, 0x7e09, 1, true},
      {0xbe826800, 0x2f0, 0x7f812345, 0, 0x7e09, 1, true},
      {0xbe826a00, 0xf0, 0x7c11a55a, 0, 0x7f822000, 1, false},
      {0xbe826a00, 0x2f0, 0x7c11a55a, 0, 0x7fc22000, 1, false},
      // On gfx1151 S_CVT_HI_F32_F16 widens numeric inline FP16 constants.
      {0xbe826af2, 0x2f0, 0, 0, 0x3f800000, 0, false}, // 1.0
      {0xbe826af8, 0x2f0, 0, 0, 0x3e230000, 0, false}, // 1/(2*pi) as 0x3118
      {0xa4020100, 0xf0, 0x3f800001, 0x40000000, 0x40003c00, 0, false},
      {0xa0020100, 0x2f1, 0x3f800000, 0x33800000, 0x3f800001, 32, false},
  };
  for (int lanes : {32, 64}) {
    for (auto semantics : {amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus,
                           amdgpu::ArithmeticSemantics::Loose}) {
      amdgpu::GpuMemory memory("rdna35_scalar_policy");
      amdgpu::L2Cache cache("rdna35_scalar_policy");
      amdgpu::ComputeUnitCore::Config config{};
      config.arch = rocjitsu::IsaFamily::Rdna3_5;
      config.arithmetic = {semantics};
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 104;
      config.vgprs_per_wf = 8;
      config.lds_size_kb = 64;
      std::unique_ptr<amdgpu::ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          rocjitsu::test::initialize_compute_unit(cu, "scalar_policy", config, &memory, &cache));
      auto decoder = Decoder::create(config.arch);
      ASSERT_NE(decoder, nullptr);
      auto *wave = cu->dispatch_wf(0, 0, 104, 8, lanes);
      ASSERT_NE(wave, nullptr);
      const auto base = wave->sgpr_alloc().base;
      for (const auto &test : cases) {
        for (uint32_t aliasing_offset : {0U, 2U}) {
          SCOPED_TRACE(::testing::Message()
                       << std::hex << test.word << ':' << test.mode << ':' << lanes << ':'
                       << int(semantics) << ':' << aliasing_offset);
          wave->set_exec(0);
          wave->set_mode_raw(test.mode);
          wave->set_trapsts(0x100);
          wave->clear_pending_alu_causes();
          wave->write_scc(true);
          cu->write_sgpr(base, test.a);
          cu->write_sgpr(base + 1, test.b);
          cu->write_sgpr(base + 2, 0xdeadbeef);
          const std::array<uint32_t, 2> words{(test.word & ~0x7f0000U) | (aliasing_offset << 16),
                                              0};
          auto instruction = decoder->decode_window(words);
          ASSERT_TRUE(instruction.succeeded());
          ASSERT_TRUE(cu->execute_instruction(instruction.value().get(), *wave).succeeded());
          const uint32_t actual = cu->read_sgpr(base + aliasing_offset);
          const uint32_t magnitude = test.half ? 0x7fff : 0x7fffffff;
          const uint32_t infinity = test.half ? 0x7c00 : 0x7f800000;
          if (semantics == amdgpu::ArithmeticSemantics::Loose &&
              (test.expected & magnitude) > infinity) {
            EXPECT_GT(actual & magnitude, infinity);
          } else {
            EXPECT_EQ(actual, test.expected);
          }
          const uint32_t causes = semantics == amdgpu::ArithmeticSemantics::Loose ? 0 : test.causes;
          EXPECT_EQ(wave->trapsts(), 0x100U | causes);
          EXPECT_EQ(wave->pending_alu_causes(), causes);
          EXPECT_TRUE(wave->read_scc());
          EXPECT_EQ(wave->exec(), 0U);
        }
      }
    }
  }
}

struct ScalarF16Target {
  rocjitsu::IsaFamily arch;
  const char *name;
};

struct ScalarOperation {
  const char *mnemonic;
  uint16_t rdna4_opcode;
  uint16_t cdna5_opcode;
};

constexpr ScalarOperation kAdd{"s_add_f16", rdna4::kSAddF16Sop2, cdna5::kSAddF16Sop2};
constexpr ScalarOperation kConvertLow{"s_cvt_f32_f16", rdna4::kSCvtF32F16Sop1,
                                      cdna5::kSCvtF32F16Sop1};
constexpr ScalarOperation kConvertHigh{"s_cvt_hi_f32_f16", rdna4::kSCvtHiF32F16Sop1,
                                       cdna5::kSCvtHiF32F16Sop1};

class ScalarF16ConstantTest : public ::testing::TestWithParam<ScalarF16Target> {
protected:
  void SetUp() override {
    amdgpu::ComputeUnitCore::Config config{};
    // Keep bitwise and FP-status checks independent of the application default.
    config.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactBestEffort;
    config.arch = GetParam().arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 16;
    config.lds_size_kb = 64;
    ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(cu_, "scalar_f16_constants",
                                                                    config, &memory_, &cache_));
    decoder_ = Decoder::create(GetParam().arch);
    ASSERT_NE(decoder_, nullptr);
    wave_ = cu_->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf);
    ASSERT_NE(wave_, nullptr);
    wave_->set_exec(0);
  }

  void TearDown() override {
    if (wave_) {
      wave_->halt();
    }
  }

  uint16_t opcode(const ScalarOperation &operation) const {
    return GetParam().arch == rocjitsu::IsaFamily::Rdna4 ? operation.rdna4_opcode
                                                         : operation.cdna5_opcode;
  }

  void write_sgpr(uint32_t reg, uint32_t value) {
    cu_->write_sgpr(wave_->sgpr_alloc().base + reg, value);
  }

  void expect_execution(std::span<const uint32_t> words, uint32_t byte_count,
                        std::string_view mnemonic, uint32_t expected) {
    std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
    ASSERT_NE(instruction, nullptr);
    ASSERT_EQ(std::string_view(instruction->mnemonic()), mnemonic);
    ASSERT_EQ(instruction->size(), byte_count);
    write_sgpr(kDestination, 0xDEADBEEFu);
    write_sgpr(kDestination + 1, 0xA5A5A5A5u);
    ASSERT_TRUE(cu_->execute_instruction(instruction.get(), *wave_).succeeded());
    EXPECT_EQ(cu_->read_sgpr(wave_->sgpr_alloc().base + kDestination), expected);
    EXPECT_EQ(cu_->read_sgpr(wave_->sgpr_alloc().base + kDestination + 1), 0xA5A5A5A5u);
    EXPECT_EQ(wave_->exec(), 0u);
  }

  void expect_sop1(const ScalarOperation &operation, uint16_t source, uint32_t expected,
                   std::optional<uint32_t> literal = std::nullopt) {
    util::FailureOr<uint32_t> encoding =
        build_sop1_encoding(GetParam().arch, opcode(operation), kDestination, source);
    ASSERT_TRUE(encoding.succeeded());
    const std::array<uint32_t, 2> words{encoding.value(), literal.value_or(0)};
    ASSERT_NO_FATAL_FAILURE(
        expect_execution(words, literal ? 8u : 4u, operation.mnemonic, expected));
  }

  void expect_sop2(const ScalarOperation &operation, uint16_t source0, uint16_t source1,
                   uint32_t expected, std::optional<uint32_t> literal = std::nullopt) {
    util::FailureOr<uint32_t> encoding =
        build_sop2_encoding(GetParam().arch, opcode(operation), kDestination, source0, source1);
    ASSERT_TRUE(encoding.succeeded());
    const std::array<uint32_t, 2> words{encoding.value(), literal.value_or(0)};
    ASSERT_NO_FATAL_FAILURE(
        expect_execution(words, literal ? 8u : 4u, operation.mnemonic, expected));
  }

  void expect_pseudo(const ScalarOperation &operation, uint16_t source, uint32_t expected,
                     std::optional<uint32_t> literal = std::nullopt,
                     std::optional<uint32_t> raw_carrier = std::nullopt) {
    const std::array<uint32_t, 2> encoded =
        GetParam().arch == rocjitsu::IsaFamily::Rdna4
            ? rdna4::build_vop3(opcode(operation), {.vdst = kDestination,
                                                    .src0 = source,
                                                    .src1 = scalar_positive_inline_u32(0),
                                                    .src2 = scalar_positive_inline_u32(0)})
            : cdna5::build_vop3(opcode(operation), {.vdst = kDestination,
                                                    .src0 = source,
                                                    .src1 = scalar_positive_inline_u32(0),
                                                    .src2 = scalar_positive_inline_u32(0)});
    const std::array<uint32_t, 3> words{encoded[0], encoded[1], literal.value_or(0)};
    if (raw_carrier) {
      ScopedIsaExecutionBackend execution_backend_scope{
          GetParam().arch == rocjitsu::IsaFamily::Rdna4 ? &rdna4::execution_backend()
                                                        : &cdna5::execution_backend()};
      std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
      ASSERT_NE(instruction, nullptr);
      const Operand *operand = instruction->src_operand(0);
      ASSERT_NE(operand, nullptr);
      EXPECT_EQ(operand->lane_inline_float_format(), Operand::LaneInlineFloatFormat::F32);
      amdgpu::RegisterAccess regs(*wave_);
      EXPECT_EQ(regs.read_scalar(*operand), *raw_carrier);
      EXPECT_EQ(regs.read_lane(*operand, 0), *raw_carrier);
      std::array<uint32_t, 3> values{};
      regs.read_chunk(*operand, 0, values.size(), values.data());
      for (uint32_t value : values) {
        EXPECT_EQ(value, *raw_carrier);
      }
    }
    ASSERT_NO_FATAL_FAILURE(
        expect_execution(words, literal ? 12u : 8u, operation.mnemonic, expected));
  }

  static constexpr uint8_t kDestination = 4;
  amdgpu::GpuMemory memory_{"scalar_f16_constant_memory"};
  amdgpu::L2Cache cache_{"scalar_f16_constant_cache"};
  std::unique_ptr<amdgpu::ComputeUnitCore> cu_;
  std::unique_ptr<Decoder> decoder_;
  amdgpu::Wavefront *wave_ = nullptr;
};

INSTANTIATE_TEST_SUITE_P(Gfx12Targets, ScalarF16ConstantTest,
                         ::testing::Values(ScalarF16Target{rocjitsu::IsaFamily::Rdna4, "Gfx1201"},
                                           ScalarF16Target{rocjitsu::IsaFamily::Cdna5, "Gfx1250"}),
                         [](const ::testing::TestParamInfo<ScalarF16Target> &info) {
                           return std::string(info.param.name);
                         });

TEST_P(ScalarF16ConstantTest, AddFormatsOnlyNumericF16InlineFloatsAndClearsUpperBits) {
  ASSERT_NO_FATAL_FAILURE(expect_sop2(kAdd, 242, 242, 0x00004000u)); // 1.0 + 1.0
  ASSERT_NO_FATAL_FAILURE(expect_sop2(kAdd, 244, 243, 0x00003C00u)); // 2.0 + -1.0

  write_sgpr(0, 0xDEAD3C00u);
  write_sgpr(1, 0xBEEF4000u);
  ASSERT_NO_FATAL_FAILURE(expect_sop2(kAdd, 0, 1, 0x00004200u));   // low halves: 1.0 + 2.0
  ASSERT_NO_FATAL_FAILURE(expect_sop2(kAdd, 240, 0, 0x00003E00u)); // 0.5 + SGPR 1.0
  ASSERT_NO_FATAL_FAILURE(expect_sop2(kAdd, 255, 0, 0x00003E00u, 0x00003800u));
  // An integer inline 1 remains the bit pattern 0x0001, not the floating number 1.0.
  // Adding that tiny value to 1.0 rounds to 1.0, with or without input flushing.
  ASSERT_NO_FATAL_FAILURE(expect_sop2(kAdd, scalar_positive_inline_u32(1), 0, 0x00003C00u));
}

TEST_P(ScalarF16ConstantTest, LowAndHighConversionsUseNumericInlineFloats) {
  struct InlineCase {
    uint16_t source;
    uint32_t expected;
  };
  constexpr std::array kInlineCases{
      InlineCase{240, 0x3F000000u}, InlineCase{241, 0xBF000000u}, InlineCase{242, 0x3F800000u},
      InlineCase{243, 0xBF800000u}, InlineCase{244, 0x40000000u}, InlineCase{245, 0xC0000000u},
      InlineCase{246, 0x40800000u}, InlineCase{247, 0xC0800000u},
  };
  for (const InlineCase &test : kInlineCases) {
    SCOPED_TRACE(test.source);
    ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertLow, test.source, test.expected));
    // gfx1151 and gfx1201 both supply the numeric FP16 constant to HI.
    // The gfx1250 expectation still needs hardware confirmation.
    ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertHigh, test.source, test.expected));
  }
}

TEST_P(ScalarF16ConstantTest, ConversionsPreserveRegisterAndLiteralHalfSelection) {
  write_sgpr(0, 0x40003C00u); // low 1.0h, high 2.0h
  ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertLow, 0, 0x3F800000u));
  ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertHigh, 0, 0x40000000u));
  ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertLow, 255, 0x3F800000u, 0x00003C00u));
  ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertHigh, 255, 0u, 0x00003C00u));
  // Literal data equal to an inline selector is still literal data.
  ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertHigh, 255, 0u, 242u));
  ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertHigh, 255, 0x40000000u, 0x40003C00u));
  ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertHigh, scalar_positive_inline_u32(1), 0u));
  write_sgpr(0, 0x3C004000u); // low 2.0h, high 1.0h
  ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertLow, 0, 0x40000000u));
  ASSERT_NO_FATAL_FAILURE(expect_sop1(kConvertHigh, 0, 0x3F800000u));
}

TEST_P(ScalarF16ConstantTest, DelegationUsesTheEffectiveRegisterSource) {
  ScopedIsaExecutionBackend execution_backend_scope{GetParam().arch == rocjitsu::IsaFamily::Rdna4
                                                        ? &rdna4::execution_backend()
                                                        : &cdna5::execution_backend()};
  util::FailureOr<uint32_t> encoding =
      build_sop2_encoding(GetParam().arch, opcode(kAdd), kDestination, 242, 242);
  ASSERT_TRUE(encoding.succeeded());
  const std::array<uint32_t, 2> words{encoding.value(), 0u};
  std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
  ASSERT_NE(instruction, nullptr);
  std::unique_ptr<Operand> replacement;
  if (GetParam().arch == rocjitsu::IsaFamily::Rdna4) {
    replacement = std::make_unique<rdna4::Operand>(16, rdna4::OperandType::OPR_SSRC, 0);
  } else {
    replacement = std::make_unique<cdna5::Operand>(16, cdna5::OperandType::OPR_SSRC, 0);
  }
  write_sgpr(0, 0xDEAD4000u); // The delegated source is register half 2.0.
  write_sgpr(kDestination, 0xDEADBEEFu);
  const Operand *source = instruction->src_operand(0);
  ASSERT_NE(source, nullptr);
  // The decoded instruction owns mutable operands; its inspection API is const.
  ScopedOperandDelegate binding(*const_cast<Operand *>(source), replacement.get());
  ASSERT_TRUE(cu_->execute_instruction(instruction.get(), *wave_).succeeded());
  EXPECT_EQ(cu_->read_sgpr(wave_->sgpr_alloc().base + kDestination), 0x00004200u); // 2.0 + 1.0
  EXPECT_EQ(wave_->exec(), 0u);
}

TEST_P(ScalarF16ConstantTest, PseudoScalarF16WritesOnlyOneZeroPaddedScalarWord) {
  struct PseudoCase {
    ScalarOperation operation;
    uint32_t expected;
  };
  constexpr std::array kPseudoCases{
      PseudoCase{{"v_s_exp_f16", rdna4::kVSExpF16Vop3, cdna5::kVSExpF16Vop3}, 0x00004C00u},
      PseudoCase{{"v_s_log_f16", rdna4::kVSLogF16Vop3, cdna5::kVSLogF16Vop3}, 0x00004000u},
      PseudoCase{{"v_s_rcp_f16", rdna4::kVSRcpF16Vop3, cdna5::kVSRcpF16Vop3}, 0x00003400u},
      PseudoCase{{"v_s_rsq_f16", rdna4::kVSRsqF16Vop3, cdna5::kVSRsqF16Vop3}, 0x00003800u},
      PseudoCase{{"v_s_sqrt_f16", rdna4::kVSSqrtF16Vop3, cdna5::kVSSqrtF16Vop3}, 0x00004000u},
  };
  write_sgpr(0, 0x3C004400u); // low 4.0h; high 1.0h must not be consumed.
  for (const PseudoCase &test : kPseudoCases) {
    SCOPED_TRACE(test.operation.mnemonic);
    ASSERT_NO_FATAL_FAILURE(expect_pseudo(test.operation, 0, test.expected));
    ASSERT_NO_FATAL_FAILURE(expect_pseudo(test.operation, 255, test.expected, 0x00004400u));
  }
}

TEST_P(ScalarF16ConstantTest, PseudoScalarF16InlineFloatsRetainTheirRawCarrier) {
  if (GetParam().arch != rocjitsu::IsaFamily::Cdna5) {
    GTEST_SKIP() << "RDNA4 currently rejects these inline selectors";
  }
  struct PseudoCase {
    ScalarOperation operation;
    uint32_t zero_input;
    uint32_t negative_flushed;
    uint32_t negative_preserved;
  };
  constexpr std::array kPseudoCases{
      PseudoCase{{"v_s_exp_f16", rdna4::kVSExpF16Vop3, cdna5::kVSExpF16Vop3}, 0x3C00u, 0u, 0u},
      PseudoCase{
          {"v_s_log_f16", rdna4::kVSLogF16Vop3, cdna5::kVSLogF16Vop3}, 0xFC00u, 0x7E00u, 0x7E00u},
      PseudoCase{
          {"v_s_rcp_f16", rdna4::kVSRcpF16Vop3, cdna5::kVSRcpF16Vop3}, 0x7C00u, 0x8000u, 0x8174u},
      PseudoCase{
          {"v_s_rsq_f16", rdna4::kVSRsqF16Vop3, cdna5::kVSRsqF16Vop3}, 0x7C00u, 0x7E00u, 0x7E00u},
      PseudoCase{
          {"v_s_sqrt_f16", rdna4::kVSSqrtF16Vop3, cdna5::kVSSqrtF16Vop3}, 0u, 0x7E00u, 0x7E00u},
  };
  // gfx1201 measurements use the low half of the FP32 inline carrier, unlike
  // numeric scalar/VALU F16 sources. CDNA5 follows that measurement without
  // physical qualification. Selectors 240..247 have a zero low half; selector
  // 248 supplies negative finite half 0xF983. Its reciprocal is subnormal 0x8174
  // when preserved, or negative zero when flushed. Invalid domains give a quiet NaN.
  constexpr std::array<uint32_t, 9> kRawCarriers{0x3F000000u, 0xBF000000u, 0x3F800000u,
                                                 0xBF800000u, 0x40000000u, 0xC0000000u,
                                                 0x40800000u, 0xC0800000u, 0x3E22F983u};
  for (uint32_t denorm_mode : {0u, 3u}) {
    SCOPED_TRACE(denorm_mode);
    wave_->set_mode_raw(denorm_mode << 6);
    for (uint16_t source = 240; source <= 248; ++source) {
      SCOPED_TRACE(source);
      for (const PseudoCase &test : kPseudoCases) {
        SCOPED_TRACE(test.operation.mnemonic);
        const uint32_t negative_input =
            denorm_mode == 0 ? test.negative_flushed : test.negative_preserved;
        ASSERT_NO_FATAL_FAILURE(expect_pseudo(test.operation, source,
                                              source == 248 ? negative_input : test.zero_input,
                                              std::nullopt, kRawCarriers[source - 240]));
      }
    }
  }
}

TEST_P(ScalarF16ConstantTest, IntegerBitConsumersRetainTheFp32InlinePattern) {
  constexpr ScalarOperation kSext{"s_sext_i32_i16", rdna4::kSSextI32I16Sop1,
                                  cdna5::kSSextI32I16Sop1};
  ASSERT_NO_FATAL_FAILURE(expect_sop1(kSext, 242, 0u)); // low 16 of FP32 1.0 is zero.
  struct PackCase {
    ScalarOperation operation;
    uint32_t expected;
  };
  constexpr std::array kPackCases{
      PackCase{{"s_pack_ll_b32_b16", rdna4::kSPackLlB32B16Sop2, cdna5::kSPackLlB32B16Sop2}, 0u},
      PackCase{{"s_pack_lh_b32_b16", rdna4::kSPackLhB32B16Sop2, cdna5::kSPackLhB32B16Sop2},
               0x3F800000u},
      PackCase{{"s_pack_hh_b32_b16", rdna4::kSPackHhB32B16Sop2, cdna5::kSPackHhB32B16Sop2},
               0x3F803F80u},
      PackCase{{"s_pack_hl_b32_b16", rdna4::kSPackHlB32B16Sop2, cdna5::kSPackHlB32B16Sop2},
               0x00003F80u},
  };
  for (const PackCase &test : kPackCases) {
    SCOPED_TRACE(test.operation.mnemonic);
    ASSERT_NO_FATAL_FAILURE(expect_sop2(test.operation, 242, 242, test.expected));
  }
}
} // namespace
