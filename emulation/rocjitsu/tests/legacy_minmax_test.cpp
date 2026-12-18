// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file legacy_minmax_test.cpp
/// @brief Decoded legacy selection, MODE and architecture-specific NaN/zero rules.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/fp_mode.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/data_types.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <memory>

namespace rocjitsu {
namespace {
class LegacyMinMaxInstruction : public testing::TestWithParam<rocjitsu::IsaFamily> {
protected:
  void SetUp() override {
    amdgpu::ComputeUnitCore::Config config{};
    config.arch = GetParam();
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 256;
    config.lds_size_kb = 64;
    config.arithmetic = arithmetic_policy();
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu_, "minmax_cu", config, &memory_, &cache_));
    decoder_ = Decoder::create(config.arch);
    wave_ = cu_->dispatch_wf(0, 0, 106, 256);
    ASSERT_NE(wave_, nullptr);
    wave_->set_exec(~uint64_t{0});
  }

  virtual amdgpu::ArithmeticPolicy arithmetic_policy() const { return {}; }

  void TearDown() override {
    if (wave_) {
      wave_->halt();
    }
  }

  void put(unsigned reg, uint32_t value) {
    for (unsigned lane = 0; lane != wave_->wf_size(); ++lane) {
      cu_->write_vgpr(wave_->vgpr_alloc().base + reg, lane, value);
    }
  }

  void check(std::array<uint32_t, 2> words, uint32_t expected) {
    SCOPED_TRACE(testing::Message() << "encoded words=" << std::hex << words[0] << ":" << words[1]);
    put(4, 0xdeadbeef);
    std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
    ASSERT_NE(instruction, nullptr);
    SCOPED_TRACE(testing::Message() << instruction->mnemonic() << " words=" << std::hex << words[0]
                                    << ":" << words[1]);
    ASSERT_TRUE(cu_->execute_instruction(instruction.get(), *wave_).succeeded());
    for (unsigned lane = 0; lane != wave_->wf_size(); ++lane) {
      EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, lane),
                wave_->exec() & (uint64_t{1} << lane) ? expected : 0xdeadbeefu)
          << "lane=" << lane;
    }
  }

  static std::array<uint32_t, 2> vop3(uint32_t opcode, uint32_t opsel = 0, uint32_t omod = 0) {
    return {0xd0000004u | (opcode << 16) | (opsel << 11),
            256u | (257u << 9) | (258u << 18) | (omod << 27)};
  }

  amdgpu::GpuMemory memory_{"numeric_memory"};
  amdgpu::L2Cache cache_{"numeric_cache"};
  std::unique_ptr<amdgpu::ComputeUnitCore> cu_;
  std::unique_ptr<Decoder> decoder_;
  amdgpu::Wavefront *wave_ = nullptr;
};

TEST_P(LegacyMinMaxInstruction, MinMaxSignedZeroAndSignalingNanSelection) {
  for (bool ieee : {false, true}) {
    wave_->set_mode_raw(ieee ? amdgpu::Wavefront::IEEE_BIT : 0);
    for (bool reverse : {false, true}) {
      put(0, reverse ? 0 : 0x80000000);
      put(1, reverse ? 0x80000000 : 0);
      check({(10u << 25) | (4u << 17) | (1u << 9) | 256u, 0}, 0x80000000);
      check({(11u << 25) | (4u << 17) | (1u << 9) | 256u, 0}, 0);
      check(vop3(cdna4::kVMinF32Vop3), 0x80000000);
      check(vop3(cdna4::kVMaxF32Vop3), 0);
      put(0, reverse ? 0x3f800000 : 0x7f800123);
      put(1, reverse ? 0x7f800123 : 0x3f800000);
      check(vop3(cdna4::kVMinF32Vop3), ieee ? 0x7fc00123 : 0x3f800000);
      check(vop3(cdna4::kVMaxF32Vop3), ieee ? 0x7fc00123 : 0x3f800000);
    }
  }
}

TEST_P(LegacyMinMaxInstruction, MinimumMaximumPropagateNanPayload) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP() << "MINIMUM3/MAXIMUM3 starts with CDNA4";
  }
  for (unsigned nan_source = 0; nan_source != 3; ++nan_source) {
    put(0, 0x3f800000);
    put(1, 0x40000000);
    put(2, 0x40400000);
    put(nan_source, 0xff800123);
    check(vop3(cdna4::kVMinimum3F32Vop3), 0xffc00123);
    check(vop3(cdna4::kVMaximum3F32Vop3), 0xffc00123);
  }
}

class StrictFpStatusLegacyMinMaxInstruction : public LegacyMinMaxInstruction {
protected:
  amdgpu::ArithmeticPolicy arithmetic_policy() const override {
    return {amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus};
  }
};

TEST_P(StrictFpStatusLegacyMinMaxInstruction, StrictFpStatusAccumulatesCdna4Trapsts) {
  const auto arch = GetParam();
  // MODE = 0x2f0: IEEE=1, DX10_CLAMP=0, FP32/FP16_64 denormals allowed.
  wave_->set_mode_raw(0x2f0u);

  if (arch != rocjitsu::IsaFamily::Cdna3 && arch != rocjitsu::IsaFamily::Cdna4) {
    // CDNA1/CDNA2 profiles keep ternary selection mode 3 gated before writeback.
    put(0, 0x0001u);
    put(1, 0x3c00u);
    put(2, 0x4000u);
    put(4, 0xdeadbeefu);
    wave_->set_trapsts(0x80u);
    auto words = vop3(cdna4::kVMin3F16Vop3);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(cu_->execute_instruction(inst.get(), *wave_).failed());
    EXPECT_EQ(wave_->instruction_execution_error(),
              amdgpu::InstructionExecutionError::UnsupportedOperandValue);
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0), 0xdeadbeefu);
    EXPECT_EQ(wave_->trapsts(), 0x80u);
    return;
  }

  // CDNA3 (MI300X) and CDNA4 (MI350X) V_MIN3/MAX3/MED3_{F16,F32} accumulate TRAPSTS causes.
  put(0, 0x0001u);
  put(1, 0x3c00u);
  put(2, 0x4000u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMed3F16Vop3), 0xdead3c00u);
  EXPECT_EQ(wave_->trapsts(), 0x82u);

  // With IEEE=1 (MODE=0x2f0), stage-1 sNaN quiets to qNaN (losing to finite src2 in stage 2) and
  // suppresses first-pair INPUT_DENORM; with IEEE=0 (MODE=0x0f0), stage 1 selects the subnormal
  // so stage 2 sees two finite operands and raises INPUT_DENORM (0x83 vs 0x81).
  put(0, 0x7c01u);
  put(1, 0x0001u);
  put(2, 0x3c00u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMin3F16Vop3), 0xdead3c00u);
  EXPECT_EQ(wave_->trapsts(), 0x81u);
  wave_->set_mode_raw(0x0f0u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMin3F16Vop3), 0xdead0001u);
  EXPECT_EQ(wave_->trapsts(), 0x83u);
  wave_->set_mode_raw(0x2f0u);

  // Stage-2 sNaN in src2 quiets directly while preserving first-pair INPUT_DENORM.
  put(0, 0x0001u);
  put(1, 0x3c00u);
  put(2, 0x7c01u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMin3F16Vop3), 0xdead7e01u);
  EXPECT_EQ(wave_->trapsts(), 0x83u);

  // With mul:2 (omod=1) on three distinct sNaN payloads, CDNA3 and CDNA4 select the first sNaN
  // (0x7c01 unquieted) at IEEE=0, while at IEEE=1 stage 1 quiets 0x7c01 to 0x7e01 so stage 2
  // prioritizes sNaN 0x7c03 -> 0x7e03; TRAPSTS stays suppressed in both modes.
  put(0, 0x7c01u);
  put(1, 0x7c02u);
  put(2, 0x7c03u);
  wave_->set_mode_raw(0x0f0u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMin3F16Vop3, /*opsel=*/0, /*omod=*/1), 0xdead7c01u);
  EXPECT_EQ(wave_->trapsts(), 0x80u);
  wave_->set_mode_raw(0x2f0u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMin3F16Vop3, /*opsel=*/0, /*omod=*/1), 0xdead7e03u);
  EXPECT_EQ(wave_->trapsts(), 0x80u);

  put(0, 0x7f800001u);
  put(1, 0x00000001u);
  put(2, 0x3f800000u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMin3F32Vop3), 0x3f800000u);
  EXPECT_EQ(wave_->trapsts(), 0x81u);
  wave_->set_mode_raw(0x0f0u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMin3F32Vop3), 0x00000001u);
  EXPECT_EQ(wave_->trapsts(), 0x83u);
  wave_->set_mode_raw(0x2f0u);

  put(0, 0x00000001u);
  put(1, 0x3f800000u);
  put(2, 0x7f800001u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMin3F32Vop3), 0x7fc00001u);
  EXPECT_EQ(wave_->trapsts(), 0x83u);

  if (arch == rocjitsu::IsaFamily::Cdna4) {
    // CDNA4 V_MINIMUM3_F32 ignores mul:2 (omod=1) for both result and TRAPSTS, and does not gate
    // first-pair INPUT_DENORM on C.
    put(0, 0xbf000000u);
    put(1, 0x807fffffu);
    put(2, 0xff800042u);
    wave_->set_trapsts(0x80u);
    check(vop3(cdna4::kVMinimum3F32Vop3, /*opsel=*/0, /*omod=*/1), 0xffc00042u);
    EXPECT_EQ(wave_->trapsts(), 0x83u);
  }

  // MED3 suppresses INPUT_DENORM whenever any input is NaN (0x01 on MI350X, unlike MIN3/MAX3 0x03);
  // with IEEE=1 (MODE=0x2f0), sNaN in src2 quiets directly.
  put(0, 0x3c00u);
  put(1, 0x0001u);
  put(2, 0x7c01u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMed3F16Vop3), 0xdead7e01u);
  EXPECT_EQ(wave_->trapsts(), 0x81u);

  put(0, 0x3f800000u);
  put(1, 0x00000001u);
  put(2, 0x7f800001u);
  wave_->set_trapsts(0x80u);
  check(vop3(cdna4::kVMed3F32Vop3), 0x7fc00001u);
  EXPECT_EQ(wave_->trapsts(), 0x81u);

  // Uncaptured OMOD (div:2 omod=3 on CDNA3; mul:4 omod=2 on CDNA4) rejects mode 3 on
  // MIN3/MAX3/MED3 without modifying destination or TRAPSTS, while CDNA4 propagating V_MINIMUM3_F32
  // still ignores mul:4.
  const uint32_t uncaptured_omod = arch == rocjitsu::IsaFamily::Cdna3 ? 3u : 2u;
  for (uint32_t op : {cdna4::kVMin3F32Vop3, cdna4::kVMax3F32Vop3, cdna4::kVMed3F32Vop3,
                      cdna4::kVMin3F16Vop3, cdna4::kVMax3F16Vop3, cdna4::kVMed3F16Vop3}) {
    put(4, 0xdeadbeefu);
    wave_->set_trapsts(0x80u);
    auto words = vop3(op, /*opsel=*/0, uncaptured_omod);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(cu_->execute_instruction(inst.get(), *wave_).failed());
    EXPECT_EQ(wave_->instruction_execution_error(),
              amdgpu::InstructionExecutionError::UnsupportedOperandValue);
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0), 0xdeadbeefu);
    EXPECT_EQ(wave_->trapsts(), 0x80u);
  }
  if (arch == rocjitsu::IsaFamily::Cdna4) {
    wave_->set_trapsts(0x80u);
    check(vop3(cdna4::kVMinimum3F32Vop3, /*opsel=*/0, /*omod=*/2), 0x7fc00001u);
    EXPECT_EQ(wave_->trapsts(), 0x83u);
  }

  // CDNA3 and CDNA4 V_PK_MIN_F16 accumulate per-half TRAPSTS causes.
  put(0, 0x7c010001u);
  put(1, 0x3c003c00u);
  put(2, 0x40004000u);
  wave_->set_trapsts(0x80u);
  check(cdna4::build_vop3p(cdna4::kVPkMinF16Vop3p,
                           {.vdst = 4, .src0 = 256, .src1 = 257, .op_sel_hi = 3}),
        0x7e010001u);
  EXPECT_EQ(wave_->trapsts(), 0x83u);

  if (arch == rocjitsu::IsaFamily::Cdna4) {
    wave_->set_trapsts(0x80u);
    check(cdna4::build_vop3p(
              cdna4::kVPkMinimum3F16Vop3p,
              {.vdst = 4, .op_sel_hi_2 = 1, .src0 = 256, .src1 = 257, .src2 = 258, .op_sel_hi = 3}),
          0x7e010001u);
    EXPECT_EQ(wave_->trapsts(), 0x83u);

    // Exercise op_sel_hi_2 = 0 (C.low for both halves, ignoring C.high sNaN) vs op_sel_hi_2 = 1
    // (C.high sNaN selected for high half, raising INVALID).
    put(0, 0x3c003c00u);
    put(1, 0x40004000u);
    put(2, 0x7c014000u);
    wave_->set_trapsts(0x80u);
    check(cdna4::build_vop3p(
              cdna4::kVPkMinimum3F16Vop3p,
              {.vdst = 4, .op_sel_hi_2 = 0, .src0 = 256, .src1 = 257, .src2 = 258, .op_sel_hi = 3}),
          0x3c003c00u);
    EXPECT_EQ(wave_->trapsts(), 0x80u);

    wave_->set_trapsts(0x80u);
    check(cdna4::build_vop3p(
              cdna4::kVPkMinimum3F16Vop3p,
              {.vdst = 4, .op_sel_hi_2 = 1, .src0 = 256, .src1 = 257, .src2 = 258, .op_sel_hi = 3}),
          0x7e013c00u);
    EXPECT_EQ(wave_->trapsts(), 0x81u);
  }
}

TEST_P(StrictFpStatusLegacyMinMaxInstruction, Cdna3AndCdna4BinarySelectionClassAndF64WidenMode3) {
  const auto arch = GetParam();
  if (arch != rocjitsu::IsaFamily::Cdna3 && arch != rocjitsu::IsaFamily::Cdna4) {
    return;
  }

  // Binary selection accumulates INVALID + INPUT_DENORM at MODE=0x2f0 (DX10_CLAMP=0, IEEE=1),
  // and suppresses TRAPSTS at MODE=0x1f0 (DX10_CLAMP=1, IEEE=0; MI300X/MI350X captures).
  put(0, 0x7c01u);
  put(1, 0x0001u);
  wave_->set_mode_raw(0x2f0u);
  wave_->set_trapsts(0x80u);
  check({(cdna4::kVMinF16Vop2 << 25) | (4u << 17) | (1u << 9) | 256u, 0}, 0x7e01u);
  EXPECT_EQ(wave_->trapsts(), 0x81u);
  wave_->set_mode_raw(0x1f0u);
  wave_->set_trapsts(0x80u);
  check({(cdna4::kVMinF16Vop2 << 25) | (4u << 17) | (1u << 9) | 256u, 0}, 0x0001u);
  EXPECT_EQ(wave_->trapsts(), 0x80u);

  put(0, 0x00000001u);
  put(1, 0x3f800000u);
  wave_->set_mode_raw(0x2f0u);
  wave_->set_trapsts(0x80u);
  check({(cdna4::kVMinF32Vop2 << 25) | (4u << 17) | (1u << 9) | 256u, 0}, 0x00000001u);
  EXPECT_EQ(wave_->trapsts(), 0x82u);
  wave_->set_mode_raw(0x1f0u);
  wave_->set_trapsts(0x80u);
  check({(cdna4::kVMinF32Vop2 << 25) | (4u << 17) | (1u << 9) | 256u, 0}, 0x00000001u);
  EXPECT_EQ(wave_->trapsts(), 0x80u);

  // VOP2 SDWA and DPP16 binary selection remain gated in mode 3 before writeback.
  for (uint32_t src0_mod : {uint32_t{amdgpu::SRC_SDWA}, uint32_t{amdgpu::SRC_DPP}}) {
    put(4, 0xdeadbeefu);
    wave_->set_mode_raw(0x2f0u);
    wave_->set_trapsts(0x80u);
    const uint32_t mod_word = src0_mod == amdgpu::SRC_SDWA
                                  ? ((amdgpu::sdwa::DWORD << 8) | (amdgpu::sdwa::DWORD << 16) |
                                     (amdgpu::sdwa::DWORD << 24))
                                  : (0x0114u | (0xfu << 28) | (0xfu << 24));
    std::array<uint32_t, 2> words{(cdna4::kVMinF32Vop2 << 25) | (4u << 17) | (1u << 9) | src0_mod,
                                  mod_word};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(cu_->execute_instruction(inst.get(), *wave_).failed());
    EXPECT_EQ(wave_->instruction_execution_error(),
              amdgpu::InstructionExecutionError::UnsupportedOperandValue);
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0), 0xdeadbeefu);
    EXPECT_EQ(wave_->trapsts(), 0x80u);
  }

  // V_MIN_F64 mode 3 accumulates INPUT_DENORM at MODE=0x2f0 and suppresses at MODE=0x1f0.
  put(0, 1u);
  put(1, 0u);
  put(2, 0u);
  put(3, 0x3ff00000u);
  wave_->set_mode_raw(0x2f0u);
  wave_->set_trapsts(0x80u);
  {
    auto words = cdna4::build_vop3(cdna4::kVMinF64Vop3, {.vdst = 4, .src0 = 256, .src1 = 258});
    std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(cu_->execute_instruction(inst.get(), *wave_).succeeded());
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0), 1u);
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 5, 0), 0u);
    EXPECT_EQ(wave_->trapsts(), 0x82u);
  }

  // V_CMP_CLASS_F32 preserves sticky TRAPSTS (0x54, with INVALID bit 0 clear) even on sNaN
  // inputs; CDNA3 V_CMP_CLASS_F32 SDWA succeeds in mode 3 while CDNA4 V_CMP_CLASS_F32 SDWA rejects
  // mode 3.
  put(0, 0x7f800001u);
  put(1, 0x00000001u); // class bit 0 = sNaN
  wave_->set_mode_raw(0x2f0u);
  wave_->set_trapsts(0x54u);
  wave_->set_vcc_raw(0u);
  {
    std::array<uint32_t, 2> words{
        cdna4::build_vopc(cdna4::kVCmpClassF32Vopc, {.src0 = 256, .vsrc1 = 1})[0], 0u};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(cu_->execute_instruction(inst.get(), *wave_).succeeded());
    EXPECT_EQ(wave_->vcc(), ~uint64_t{0});
    EXPECT_EQ(wave_->trapsts(), 0x54u);
  }
  {
    wave_->set_vcc_raw(0x1234u);
    wave_->set_trapsts(0x54u);
    std::array<uint32_t, 2> sdwa_words{
        cdna4::build_vopc(cdna4::kVCmpClassF32Vopc, {.src0 = amdgpu::SRC_SDWA, .vsrc1 = 1})[0],
        (amdgpu::sdwa::DWORD << 16) | (amdgpu::sdwa::DWORD << 24)};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder_, sdwa_words.data()));
    ASSERT_NE(inst, nullptr);
    if (arch == rocjitsu::IsaFamily::Cdna3) {
      ASSERT_TRUE(cu_->execute_instruction(inst.get(), *wave_).succeeded());
      EXPECT_EQ(wave_->vcc(), ~uint64_t{0});
      EXPECT_EQ(wave_->trapsts(), 0x54u);
    } else {
      EXPECT_TRUE(cu_->execute_instruction(inst.get(), *wave_).failed());
      EXPECT_EQ(wave_->instruction_execution_error(),
                amdgpu::InstructionExecutionError::UnsupportedOperandValue);
      EXPECT_EQ(wave_->vcc(), 0x1234u);
      EXPECT_EQ(wave_->trapsts(), 0x54u);
    }
  }

  // V_CVT_F64_I32 and V_CVT_F64_U32 preserve sticky TRAPSTS (0x55) in mode 3.
  put(0, 0xffffffffu);
  for (bool is_unsigned : {false, true}) {
    put(4, 0xdeadbeefu);
    put(5, 0xdeadbeefu);
    wave_->set_trapsts(0x55u);
    std::array<uint32_t, 2> words{
        cdna4::build_vop1(is_unsigned ? cdna4::kVCvtF64U32Vop1 : cdna4::kVCvtF64I32Vop1,
                          {.src0 = 256, .vdst = 4})[0],
        0u};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(cu_->execute_instruction(inst.get(), *wave_).succeeded());
    const uint64_t expected = is_unsigned ? 0x41efffffffe00000ull : 0xbff0000000000000ull;
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0), uint32_t(expected));
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 5, 0), uint32_t(expected >> 32));
    EXPECT_EQ(wave_->trapsts(), 0x55u);
  }
}

TEST_P(LegacyMinMaxInstruction, DoubleSelectionPreservesEncodings) {
  constexpr uint64_t kNegativeZero = 0x8000000000000000ull;
  constexpr uint64_t kOne = 0x3ff0000000000000ull;
  constexpr uint64_t kSignaling = 0x7ff0000000000123ull;
  constexpr uint64_t kQuiet = 0x7ff8000000000123ull;
  // MI300A, MI300X and MI350X return the first of two quiet NaNs at either IEEE setting. gfx908
  // and gfx90a still call the inherited second-NaN model, though MI100 and MI210 also return the
  // first.
  const bool first_nan =
      GetParam() == rocjitsu::IsaFamily::Cdna3 || GetParam() == rocjitsu::IsaFamily::Cdna4;
  for (bool ieee : {false, true}) {
    for (uint32_t mode = 0; mode != 4; ++mode) {
      wave_->set_mode_raw(((mode ^ 1u) << 4) | (mode << 6) |
                          (ieee ? amdgpu::Wavefront::IEEE_BIT : 0));
      for (const auto &[a, b, minimum, maximum] : std::array<std::array<uint64_t, 4>, 6>{{
               {kNegativeZero, 0, kNegativeZero, 0},
               {0, 1, 0, mode & 1u},
               {kOne, kSignaling, ieee ? kQuiet : kOne, ieee ? kQuiet : kOne},
               {kSignaling, kOne, ieee ? kQuiet : kOne, ieee ? kQuiet : kOne},
               {kQuiet, kQuiet + 1, first_nan ? kQuiet : kQuiet + 1,
                first_nan ? kQuiet : kQuiet + 1},
               {kQuiet + 1, kQuiet, first_nan ? kQuiet + 1 : kQuiet,
                first_nan ? kQuiet + 1 : kQuiet},
           }}) {
        put(0, uint32_t(a));
        put(1, uint32_t(a >> 32));
        put(2, uint32_t(b));
        put(3, uint32_t(b >> 32));
        for (bool maximum_op : {false, true}) {
          const auto words =
              cdna4::build_vop3(maximum_op ? cdna4::kVMaxF64Vop3 : cdna4::kVMinF64Vop3,
                                {.vdst = 4, .src0 = 256, .src1 = 258});
          std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
          ASSERT_NE(inst, nullptr);
          ASSERT_TRUE(cu_->execute_instruction(inst.get(), *wave_).succeeded());
          const uint64_t expected = maximum_op ? maximum : minimum;
          for (uint32_t lane = 0; lane != wave_->wf_size(); ++lane) {
            EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, lane),
                      uint32_t(expected));
            EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 5, lane),
                      uint32_t(expected >> 32));
          }
        }
      }
    }
  }
}

TEST_P(LegacyMinMaxInstruction, MedianNanThirdSourceUsesMinimum) {
  // MI300X (CDNA3) and MI350X (CDNA4) MED3_F16 preserve the upper half.
  const uint32_t f16_hi =
      GetParam() == rocjitsu::IsaFamily::Cdna3 || GetParam() == rocjitsu::IsaFamily::Cdna4
          ? 0xdead0000u
          : 0u;
  for (bool ieee : {false, true}) {
    wave_->set_mode_raw(ieee ? amdgpu::Wavefront::IEEE_BIT : 0);
    put(0, 0x3f800000);
    put(1, 0x40000000);
    put(2, 0x7fc00123);
    check(vop3(cdna4::kVMed3F32Vop3), 0x3f800000);
    put(2, 0x7f800123);
    check(vop3(cdna4::kVMed3F32Vop3), ieee ? 0x7fc00123 : 0x3f800000);
    put(0, 0x3c00);
    put(1, 0x4000);
    put(2, 0x7e01);
    check(vop3(cdna4::kVMed3F16Vop3), f16_hi | 0x3c00);
    put(2, 0x7c01);
    check(vop3(cdna4::kVMed3F16Vop3), f16_hi | (ieee ? 0x7e01 : 0x3c00));
  }
}

TEST_P(LegacyMinMaxInstruction, PackedHalfMinMaxSelectNanPayloads) {
  const bool first_nan =
      GetParam() == rocjitsu::IsaFamily::Cdna3 || GetParam() == rocjitsu::IsaFamily::Cdna4;
  for (bool ieee : {false, true}) {
    wave_->set_mode_raw((3u << 6) | (ieee ? amdgpu::Wavefront::IEEE_BIT : 0));
    for (auto opcode : {cdna4::kVPkMinF16Vop3p, cdna4::kVPkMaxF16Vop3p}) {
      for (const auto &input : std::array<std::array<uint16_t, 6>, 4>{
               {{0x7e01, 0x7e02, 0x7e02, 0x7e01, 0x7e02, 0x7e01},
                {0x7e01, 0x7c02, 0x7c02, 0x7e01, 0x7e02, 0x7e02},
                {0x7c01, 0x3c00, 0x3c00, 0x3c00, 0x7e01, 0x7e01},
                {0x7c01, 0x7c02, 0x7c02, 0x7c01, 0x7e01, 0x7e01}}}) {
        put(0, uint32_t(input[0]) * 0x10001u);
        put(1, uint32_t(input[1]) * 0x10001u);
        check(cdna4::build_vop3p(opcode, {.vdst = 4, .src0 = 256, .src1 = 257, .op_sel_hi = 3}),
              uint32_t(input[(ieee ? 4 : 2) + first_nan]) * 0x10001u);
      }
    }
  }
}

// CDNA1-4, RDNA1/2 and RDNA3/3.5 each share the encodings used here.
class LegacySelectionPolicy : public LegacyMinMaxInstruction {
protected:
  bool cdna4() const { return GetParam() == rocjitsu::IsaFamily::Cdna4; }

  // MI300X (CDNA3) and MI350X (CDNA4) unpacked and packed MIN/MAX_F16 and MED3 follow the
  // RDNA/CDNA4 first-NaN and signed-zero rules.
  bool first_nan_selection() const { return cdna4() || GetParam() == rocjitsu::IsaFamily::Cdna3; }

  bool rdna12() const {
    return GetParam() == rocjitsu::IsaFamily::Rdna1 || GetParam() == rocjitsu::IsaFamily::Rdna2;
  }

  bool rdna() const {
    return rdna12() || GetParam() == rocjitsu::IsaFamily::Rdna3 ||
           GetParam() == rocjitsu::IsaFamily::Rdna3_5;
  }

  void check_vop3(uint32_t cdna_opcode, uint32_t rdna_opcode, uint32_t expected,
                  bool half = false) {
    if (half && (rdna() || (first_nan_selection() && cdna_opcode == cdna4::kVMed3F16Vop3))) {
      // RDNA half writes and CDNA3/CDNA4 MED3_F16 preserve the upper half.
      expected |= 0xdead0000u;
    }
    if (rdna12()) {
      // Binary min/max opcodes agree across RDNA; MED3 moved in RDNA3.
      static_assert(rdna2::kVMinF32Vop3 == rdna3::kVMinF32Vop3 &&
                    rdna2::kVMaxF32Vop3 == rdna3::kVMaxF32Vop3 &&
                    rdna2::kVMinF16Vop3 == rdna3::kVMinF16Vop3 &&
                    rdna2::kVMaxF16Vop3 == rdna3::kVMaxF16Vop3);
      if (rdna_opcode == rdna3::kVMed3F16Vop3) {
        rdna_opcode = rdna2::kVMed3F16Vop3;
      } else if (rdna_opcode == rdna3::kVMed3F32Vop3) {
        rdna_opcode = rdna2::kVMed3F32Vop3;
      }
      check(rdna2::build_vop3(rdna_opcode, {.vdst = 4, .src0 = 256, .src1 = 257, .src2 = 258}),
            expected);
      return;
    }
    check(rdna()
              ? rdna3::build_vop3(rdna_opcode, {.vdst = 4, .src0 = 256, .src1 = 257, .src2 = 258})
              : cdna4::build_vop3(cdna_opcode, {.vdst = 4, .src0 = 256, .src1 = 257, .src2 = 258}),
          expected);
  }
};

TEST_P(LegacySelectionPolicy, InputDenormalModeAcrossEncodings) {
  for (uint32_t mode = 0; mode != 4; ++mode) {
    const uint32_t half_mode = mode ^ 1u;
    wave_->set_mode_raw((mode << 4) | (half_mode << 6));
    SCOPED_TRACE(mode);
    for (bool maximum : {false, true}) {
      // Min(-denorm,+0) and max(+denorm,-0) expose input flushing separately
      // from output flushing, which unpacked selection does not apply.
      const uint32_t sign = maximum ? 0 : 0x80000000u;
      put(0, sign | 1u);
      put(1, sign ^ 0x80000000u);
      const uint32_t expected = sign | (mode & 1u);
      const uint32_t op = (rdna() ? rdna3::kVMinF32Vop2 : 10u) + maximum;
      check({(op << 25) | (4u << 17) | (1u << 9) | 256u, 0}, expected);
      check_vop3(maximum ? cdna4::kVMaxF32Vop3 : cdna4::kVMinF32Vop3,
                 maximum ? rdna3::kVMaxF32Vop3 : rdna3::kVMinF32Vop3, expected);
      if (rdna() && !rdna12()) {
        const uint32_t dual_op = maximum ? 10u : 11u;
        check({(0x32u << 26) | (dual_op << 22) | (8u << 17) | (1u << 9) | 256u,
               (4u << 24) | (2u << 17) | 259u},
              expected);
      }
      put(0, (sign >> 16) | 1u);
      put(1, (sign ^ 0x80000000u) >> 16);
      const uint32_t half_expected = (sign >> 16) | (half_mode & 1u);
      const uint32_t half_opcode = rdna() ? (maximum ? rdna3::kVMaxF16Vop2 : rdna3::kVMinF16Vop2)
                                          : (maximum ? cdna4::kVMaxF16Vop2 : cdna4::kVMinF16Vop2);
      check({(half_opcode << 25) | (4u << 17) | (1u << 9) | 256u, 0},
            half_expected | (rdna() ? 0xdead0000u : 0));
      check_vop3(maximum ? cdna4::kVMaxF16Vop3 : cdna4::kVMinF16Vop3,
                 maximum ? rdna3::kVMaxF16Vop3 : rdna3::kVMinF16Vop3, half_expected, true);
    }
  }
}

TEST_P(LegacySelectionPolicy, HalfVop2NanAndZeroSelection) {
  for (bool ieee : {false, true}) {
    wave_->set_mode_raw((3u << 6) | (ieee ? amdgpu::Wavefront::IEEE_BIT : 0));
    for (bool maximum : {false, true}) {
      const uint32_t opcode = rdna() ? (maximum ? rdna3::kVMaxF16Vop2 : rdna3::kVMinF16Vop2)
                                     : (maximum ? cdna4::kVMaxF16Vop2 : cdna4::kVMinF16Vop2);
      const auto select = [&](uint32_t expected) {
        check({(opcode << 25) | (4u << 17) | (1u << 9) | 256u, 0},
              (rdna() ? 0xdead0000u : 0) | expected);
      };
      // a, b, CDNA/RDNA non-IEEE results, CDNA/RDNA IEEE results.
      for (auto input : std::array<std::array<uint16_t, 6>, 6>{
               {{0x7e01, 0x7e02, 0x7e02, 0x7e01, 0x7e02, 0x7e01},
                {0x7e02, 0x7e01, 0x7e01, 0x7e02, 0x7e01, 0x7e02},
                {0x7e01, 0x7c02, 0x7c02, 0x7e01, 0x7e02, 0x7e02},
                {0x7c01, 0x3c00, 0x3c00, 0x3c00, 0x7e01, 0x7e01},
                {0x3c00, 0x7c01, 0x3c00, 0x3c00, 0x7e01, 0x7e01},
                {0x7c01, 0x7c02, 0x7c02, 0x7c01, 0x7e01, 0x7e01}}}) {
        SCOPED_TRACE(testing::Message() << std::hex << input[0] << ":" << input[1]);
        put(0, input[0]);
        put(1, input[1]);
        select(input[(ieee ? 4 : 2) + (rdna() || first_nan_selection())]);
      }
      for (bool reverse : {false, true}) {
        put(0, reverse ? 0 : 0x8000);
        put(1, reverse ? 0x8000 : 0);
        select(maximum ? 0 : 0x8000);
      }
    }
  }
}

TEST_P(LegacySelectionPolicy, PackedSelectionPreservesDenormalResults) {
  for (uint32_t mode = 0; mode != 4; ++mode) {
    wave_->set_mode_raw(mode << 6);
    SCOPED_TRACE(mode);
    for (bool clamp : {false, true}) {
      for (bool maximum : {false, true}) {
        // Opposite signs in the two halves expose sign preservation independently.
        put(0, 0x80010001u);
        put(1, maximum ? 0xbc00bc00u : 0x3c003c00u);
        const uint32_t expected =
            (clamp ? 0 : 0x80000000u) | ((mode & 1u) ? (clamp ? 1u : 0x00010001u) : 0);
        check(rdna() ? rdna3::build_vop3p(
                           maximum ? rdna3::kVPkMaxF16Vop3p : rdna3::kVPkMinF16Vop3p,
                           {.vdst = 4, .clamp = clamp, .src0 = 256, .src1 = 257, .op_sel_hi = 3})
                     : cdna4::build_vop3p(
                           maximum ? cdna4::kVPkMaxF16Vop3p : cdna4::kVPkMinF16Vop3p,
                           {.vdst = 4, .clamp = clamp, .src0 = 256, .src1 = 257, .op_sel_hi = 3}),
              expected);
      }
    }
  }
}

TEST_P(LegacySelectionPolicy, MedianNanSourceAndPayloadPriority) {
  for (bool half : {false, true}) {
    const uint32_t one = half ? 0x3c00 : 0x3f800000;
    const uint32_t two = half ? 0x4000 : 0x40000000;
    const uint32_t three = half ? 0x4200 : 0x40400000;
    const uint32_t signaling = half ? 0x7c01 : 0x7f800123;
    const uint32_t quiet = half ? 0x7e01 : 0x7fc00123;
    const auto median = [&](uint32_t expected) {
      check_vop3(half ? cdna4::kVMed3F16Vop3 : cdna4::kVMed3F32Vop3,
                 half ? rdna3::kVMed3F16Vop3 : rdna3::kVMed3F32Vop3, expected, half);
    };
    for (bool ieee : {false, true}) {
      wave_->set_mode_raw(ieee ? amdgpu::Wavefront::IEEE_BIT : 0);
      for (unsigned source = 0; source != 3; ++source) {
        SCOPED_TRACE(testing::Message()
                     << "half=" << half << " ieee=" << ieee << " source=" << source);
        put(0, one);
        put(1, two);
        put(2, three);
        put(source, quiet);
        median(source == 0 ? two : one);
        put(source, signaling);
        // MIN3 quiets a signaling NaN in the first pair before selecting
        // against src2. Only a signaling src2 survives the second selection.
        median(ieee ? (source == 2 ? quiet : three) : (source == 0 ? two : one));
      }
      put(0, quiet);
      put(1, quiet + 1);
      put(2, quiet + 2);
      median((rdna() || first_nan_selection()) ? quiet : quiet + 2);
    }
  }
}

TEST_P(LegacySelectionPolicy, MedianSignedZeroOrdering) {
  for (bool half : {false, true}) {
    const uint32_t negative_zero = half ? 0x8000 : 0x80000000;
    const uint32_t negative_one = half ? 0xbc00 : 0xbf800000;
    for (bool ieee : {false, true}) {
      wave_->set_mode_raw(ieee ? amdgpu::Wavefront::IEEE_BIT : 0);
      // gfx1010/gfx1030/gfx1100, MI300X and MI350X measurements distinguish these cases
      // from floating == in the manual's MAX3/source comparison. CDNA1/2 follow that
      // pseudocode.
      for (auto inputs :
           std::array<std::array<uint32_t, 3>, 5>{{{negative_zero, negative_one, 0},
                                                   {negative_zero, 0, negative_zero},
                                                   {negative_zero, negative_zero, 0},
                                                   {negative_zero, 0, negative_one},
                                                   {negative_one, negative_zero, 0}}}) {
        for (unsigned source = 0; source != 3; ++source) {
          put(source, inputs[source]);
        }
        check_vop3(half ? cdna4::kVMed3F16Vop3 : cdna4::kVMed3F32Vop3,
                   half ? rdna3::kVMed3F16Vop3 : rdna3::kVMed3F32Vop3,
                   (rdna() || first_nan_selection()) ? negative_zero : 0, half);
      }
    }
  }
}

TEST_P(LegacySelectionPolicy, PackedHalfNanPriorityAndClamp) {
  for (bool ieee : {false, true}) {
    wave_->set_mode_raw(ieee ? amdgpu::Wavefront::IEEE_BIT : 0);
    for (bool maximum : {false, true}) {
      for (bool clamp : {false, true}) {
        const auto packed = [&](uint32_t expected) {
          check(rdna() ? rdna3::build_vop3p(
                             maximum ? rdna3::kVPkMaxF16Vop3p : rdna3::kVPkMinF16Vop3p,
                             {.vdst = 4, .clamp = clamp, .src0 = 256, .src1 = 257, .op_sel_hi = 3})
                       : cdna4::build_vop3p(
                             maximum ? cdna4::kVPkMaxF16Vop3p : cdna4::kVPkMinF16Vop3p,
                             {.vdst = 4, .clamp = clamp, .src0 = 256, .src1 = 257, .op_sel_hi = 3}),
                expected);
        };
        put(0, 0x7e017e01);
        put(1, 0x7e027e02);
        packed((rdna() || first_nan_selection()) ? 0x7e017e01 : 0x7e027e02);
        put(0, 0x80008000);
        put(1, 0x80008000);
        packed(clamp ? 0 : 0x80008000);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Legacy, LegacySelectionPolicy,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4,
                                         rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                         rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5));

TEST(OlderFloatingSelection, OrdinaryRdnaQualificationAndCdnaRejectionBeforeWrites) {
  for (auto arch : {IsaFamily::Cdna1, IsaFamily::Cdna2, IsaFamily::Rdna1, IsaFamily::Rdna2,
                    IsaFamily::Rdna3_5}) {
    for (auto semantics : {amdgpu::ArithmeticSemantics::BitExactStrict,
                           amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus}) {
      amdgpu::GpuMemory memory("selection_qualification");
      amdgpu::L2Cache cache("selection_qualification");
      amdgpu::ComputeUnitCore::Config config{};
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 104;
      config.vgprs_per_wf = 16;
      config.lds_size_kb = 64;
      config.arithmetic.semantics = semantics;
      std::unique_ptr<amdgpu::ComputeUnitCore> cu;
      ASSERT_NO_FATAL_FAILURE(
          test::initialize_compute_unit(cu, "selection_qualification", config, &memory, &cache));
      auto decoder = Decoder::create(arch);
      auto *wave = cu->dispatch_wf(0, 0, 104, 16, 64);
      ASSERT_NE(wave, nullptr);
      const bool cdna = arch == IsaFamily::Cdna1 || arch == IsaFamily::Cdna2;
      const bool gfx11 = arch == IsaFamily::Rdna3_5;
      const auto encode = [&](uint16_t c, uint16_t g10, uint16_t g11) {
        if (cdna) {
          return cdna2::build_vop3(c, {.vdst = 4, .src0 = 256, .src1 = 258, .src2 = 260});
        }
        if (gfx11) {
          return rdna3_5::build_vop3(g11, {.vdst = 4, .src0 = 256, .src1 = 258, .src2 = 260});
        }
        return rdna2::build_vop3(g10, {.vdst = 4, .src0 = 256, .src1 = 258, .src2 = 260});
      };
      const auto base = wave->vgpr_alloc().base;
      // A and B are +0 in either width. V_MIN3_F32 uses D's old positive
      // sentinel as C, so an executed minimum always publishes +0.
      for (unsigned reg = 0; reg < 4; ++reg) {
        cu->write_vgpr(base + reg, 0, 0u);
      }
      constexpr uint32_t sentinel = 0x4eadbeefu;
      for (auto words :
           {std::array<uint32_t, 2>{
                (uint32_t(cdna ? 10 : 15) << 25) | (4u << 17) | (2u << 9) | 256u, 0},
            encode(cdna2::kVMinF32Vop3, rdna2::kVMinF32Vop3, rdna3_5::kVMinF32Vop3),
            encode(cdna2::kVMinF64Vop3, rdna2::kVMinF64Vop3, rdna3_5::kVMinF64Vop3),
            encode(cdna2::kVMin3F32Vop3, rdna2::kVMin3F32Vop3, rdna3_5::kVMin3F32Vop3)}) {
        auto instruction = decoder->decode_window(words);
        ASSERT_TRUE(instruction.succeeded());
        for (uint64_t exec_mask : {0ULL, 1ULL}) {
          wave->set_exec(exec_mask);
          cu->write_vgpr(base + 4, 0, sentinel);
          cu->write_vgpr(base + 5, 0, sentinel);
          const bool rejected = exec_mask != 0 && cdna;
          EXPECT_EQ(cu->execute_instruction(instruction.value().get(), *wave).failed(), rejected);
          const bool writes = exec_mask && !rejected;
          EXPECT_EQ(cu->read_vgpr_storage(base + 4, 0), writes ? 0u : sentinel);
          const bool wide = instruction.value()->dst_operand(0)->size_bits() == 64;
          EXPECT_EQ(cu->read_vgpr_storage(base + 5, 0), writes && wide ? 0u : sentinel);
        }
      }
      wave->halt();
    }
  }
}

TEST(OlderFloatingSelection, ControlsAliasesAndSdwa) {
  struct Architecture {
    rocjitsu::IsaFamily arch;
    bool cdna, gfx10;
  };
  for (const auto profile : {Architecture{rocjitsu::IsaFamily::Cdna1, true, false},
                             Architecture{rocjitsu::IsaFamily::Cdna2, true, false},
                             Architecture{rocjitsu::IsaFamily::Rdna1, false, true},
                             Architecture{rocjitsu::IsaFamily::Rdna2, false, true},
                             Architecture{rocjitsu::IsaFamily::Rdna3_5, false, false}}) {
    for (int lanes : {32, 64}) {
      if (profile.cdna && lanes == 32) {
        continue;
      }
      {
        amdgpu::GpuMemory memory("older_selection");
        amdgpu::L2Cache cache("older_selection");
        amdgpu::ComputeUnitCore::Config config{};
        config.arch = profile.arch;
        config.num_wf_slots = 1;
        config.sgprs_per_wf = 104;
        config.vgprs_per_wf = 16;
        config.lds_size_kb = 64;
        config.arithmetic.semantics = amdgpu::ArithmeticSemantics::Loose;
        std::unique_ptr<amdgpu::ComputeUnitCore> cu;
        ASSERT_NO_FATAL_FAILURE(
            test::initialize_compute_unit(cu, "older_selection", config, &memory, &cache));
        auto decoder = Decoder::create(profile.arch);
        auto *wave = cu->dispatch_wf(0, 0, 104, 16, lanes);
        ASSERT_NE(wave, nullptr);
        const auto base = wave->vgpr_alloc().base;
        const auto execute = [&](std::array<uint32_t, 2> words) {
          auto inst = decoder->decode_window(words);
          ASSERT_TRUE(inst.succeeded());
          ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wave).succeeded());
        };
        const auto encode = [&](uint32_t cdna, uint32_t gfx10, uint32_t gfx11, int destination,
                                int source_b, uint32_t omod = 0) {
          if (profile.cdna) {
            return cdna2::build_vop3(cdna, {.vdst = uint8_t(destination),
                                            .src0 = 256,
                                            .src1 = uint16_t(256 + source_b),
                                            .src2 = 260,
                                            .omod = uint8_t(omod)});
          }
          if (profile.gfx10) {
            return rdna2::build_vop3(gfx10, {.vdst = uint8_t(destination),
                                             .src0 = 256,
                                             .src1 = uint16_t(256 + source_b),
                                             .src2 = 260,
                                             .omod = uint8_t(omod)});
          }
          return rdna3_5::build_vop3(gfx11, {.vdst = uint8_t(destination),
                                             .src0 = 256,
                                             .src1 = uint16_t(256 + source_b),
                                             .src2 = 260,
                                             .omod = uint8_t(omod)});
        };
        struct Operation {
          uint16_t cdna, gfx10, gfx11;
          bool wide;
          uint64_t expected;
        };
        const Operation operations[] = {
            {cdna2::kVMinF32Vop3, rdna2::kVMinF32Vop3, rdna3_5::kVMinF32Vop3, false, 0x3e800000},
            {cdna2::kVMaxF32Vop3, rdna2::kVMaxF32Vop3, rdna3_5::kVMaxF32Vop3, false, 0x3f000000},
            {cdna2::kVMin3F32Vop3, rdna2::kVMin3F32Vop3, rdna3_5::kVMin3F32Vop3, false, 0x3e800000},
            {cdna2::kVMax3F32Vop3, rdna2::kVMax3F32Vop3, rdna3_5::kVMax3F32Vop3, false, 0x3f400000},
            {cdna2::kVMed3F32Vop3, rdna2::kVMed3F32Vop3, rdna3_5::kVMed3F32Vop3, false, 0x3f000000},
            {cdna2::kVMinF64Vop3, rdna2::kVMinF64Vop3, rdna3_5::kVMinF64Vop3, true,
             0x3fd0000000000000ULL},
            {cdna2::kVMaxF64Vop3, rdna2::kVMaxF64Vop3, rdna3_5::kVMaxF64Vop3, true,
             0x3fe0000000000000ULL},
        };
        for (const auto &op : operations) {
          SCOPED_TRACE(testing::Message() << profile.arch << '/' << lanes << '/' << op.cdna);
          for (int destination : {0, 6}) {
            for (bool suppress_omod : {false, true}) {
              // IEEE suppresses legacy OMOD; otherwise multiply the selection by two.
              wave->set_mode_raw(suppress_omod ? amdgpu::Wavefront::IEEE_BIT : 0);
              const uint64_t exec_mask = 1ULL | (1ULL << (lanes - 1));
              wave->set_exec(exec_mask);
              wave->set_trapsts(0x100);
              const uint64_t values[] = {op.wide ? 0x3fd0000000000000ULL : 0x3e800000ULL,
                                         op.wide ? 0x3fe0000000000000ULL : 0x3f000000ULL,
                                         op.wide ? 0x3fe8000000000000ULL : 0x3f400000ULL};
              for (int lane = 0; lane < lanes; ++lane) {
                for (int reg = 0; reg < 8; ++reg) {
                  cu->write_vgpr(base + reg, lane, 0xdeadbeef);
                }
                for (int operand = 0; operand < 3; ++operand) {
                  cu->write_vgpr(base + operand * 2, lane, uint32_t(values[operand]));
                  if (op.wide) {
                    cu->write_vgpr(base + operand * 2 + 1, lane, uint32_t(values[operand] >> 32));
                  }
                }
              }
              execute(encode(op.cdna, op.gfx10, op.gfx11, destination, 2, 1));
              const uint64_t expected =
                  op.expected + (suppress_omod ? 0 : (op.wide ? 1ULL << 52 : 1ULL << 23));
              for (int lane = 0; lane < lanes; ++lane) {
                const uint64_t before =
                    destination ? (op.wide ? 0xdeadbeefdeadbeefULL : 0xdeadbeefULL) : values[0];
                const uint64_t wanted = (exec_mask >> lane) & 1 ? expected : before;
                EXPECT_EQ(cu->read_vgpr_storage(base + destination, lane), uint32_t(wanted));
                if (op.wide) {
                  EXPECT_EQ(cu->read_vgpr_storage(base + destination + 1, lane),
                            uint32_t(wanted >> 32));
                }
              }
              EXPECT_EQ(wave->trapsts(), 0x100U);
            }
          }
        }
        if (profile.cdna || profile.gfx10) {
          // SDWA owns scaling and packed destination placement. Wave32 must not
          // call the Wave64 entry point or read/write a second, nonexistent half.
          for (int lane = 0; lane < lanes; ++lane) {
            cu->write_vgpr(base, lane, 0x3e800000);
            cu->write_vgpr(base + 1, lane, 0x3f000000);
            cu->write_vgpr(base + 6, lane, 0xdeadbeef);
          }
          wave->set_exec(1ULL << (lanes - 1));
          wave->set_mode_raw(0);
          const uint32_t opcode = profile.cdna ? cdna2::kVMinF32Vop2 : rdna2::kVMinF32Vop2;
          for (bool packed_destination : {false, true}) {
            for (int lane = 0; lane < lanes; ++lane) {
              cu->write_vgpr(base + 6, lane, 0xdeadbeef);
            }
            const uint32_t placement =
                packed_destination ? amdgpu::sdwa::WORD_1 : amdgpu::sdwa::DWORD;
            execute({(opcode << 25) | (6U << 17) | (1U << 9) | amdgpu::SRC_SDWA,
                     (placement << 8) | (amdgpu::sdwa::UNUSED_PRESERVE << 11) | (1U << 14) |
                         (amdgpu::sdwa::DWORD << 16) | (amdgpu::sdwa::DWORD << 24)});
            const uint32_t expected = packed_destination ? 0x0000beefU : 0x3f000000U;
            for (int lane = 0; lane < lanes; ++lane) {
              EXPECT_EQ(cu->read_vgpr_storage(base + 6, lane),
                        lane == lanes - 1 ? expected : 0xdeadbeefU);
            }
          }
        }
        wave->halt();
      }
    }
  }
}

using ScalarFloatMinMax = LegacyMinMaxInstruction;

TEST_P(ScalarFloatMinMax, HalfAndFloatUseArchitecturePolicy) {
  for (bool half : {false, true}) {
    for (bool ieee : {false, true}) {
      wave_->set_mode_raw(ieee ? amdgpu::Wavefront::IEEE_BIT : 0);
      for (bool maximum : {false, true}) {
        const uint32_t opcode = half ? (maximum ? rdna3_5::kSMaxF16Sop2 : rdna3_5::kSMinF16Sop2)
                                     : (maximum ? rdna3_5::kSMaxF32Sop2 : rdna3_5::kSMinF32Sop2);
        for (const auto &input : std::array<std::array<uint32_t, 4>, 7>{
                 {{0x80000000, 0, 0x80000000, 0},
                  {0x7fc02000, 0x3f800000, 0x3f800000, 0x3f800000},
                  {0x3f800000, 0x7fc02000, 0x3f800000, 0x3f800000},
                  {0x7fc02000, 0x7fc04000, 0x7fc02000, 0x7fc02000},
                  {0x7f802000, 0x3f800000, ieee ? 0x7fc02000u : 0x3f800000u,
                   ieee ? 0x7fc02000u : 0x3f800000u},
                  {0x3f800000, 0x7f802000, ieee ? 0x7fc02000u : 0x3f800000u,
                   ieee ? 0x7fc02000u : 0x3f800000u},
                  {0x7fc02000, 0x7f804000, ieee ? 0x7fc04000u : 0x7fc02000u,
                   ieee ? 0x7fc04000u : 0x7fc02000u}}}) {
          const auto bits = [half](uint32_t value) {
            return half ? uint32_t(util::f32_to_f16(std::bit_cast<float>(value))) : value;
          };
          cu_->write_sgpr(wave_->sgpr_alloc().base, bits(input[0]));
          cu_->write_sgpr(wave_->sgpr_alloc().base + 1, bits(input[1]));
          auto words = rdna3_5::build_sop2(opcode, {.ssrc0 = 0, .ssrc1 = 1, .sdst = 4});
          std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
          ASSERT_NE(inst, nullptr);
          ASSERT_TRUE(cu_->execute_instruction(inst.get(), *wave_).succeeded());
          EXPECT_EQ(cu_->read_sgpr(wave_->sgpr_alloc().base + 4), bits(input[maximum ? 3 : 2]));
        }
      }
    }
  }
}
INSTANTIATE_TEST_SUITE_P(Rdna35, ScalarFloatMinMax, testing::Values(rocjitsu::IsaFamily::Rdna3_5));

using RdnaMinMax = LegacyMinMaxInstruction;

TEST_P(RdnaMinMax, NanSelectionAcrossEncodings) {
  const auto arch = GetParam();
  const bool number = arch == rocjitsu::IsaFamily::Rdna4;
  const bool legacy = arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2;
  // RDNA1-3 hardware prefers src0 when both sources are NaN; RDNA4 *_NUM
  // also quiets the selected NaN. All cases run in both input orders.
  constexpr std::array<std::array<uint32_t, 2>, 5> inputs{{
      {0x7f800123u, 0x3f800000u},
      {0x7fc00123u, 0x7fc00456u},
      {0x7fc00123u, 0x7f800456u},
      {0x7f800123u, 0x7f800456u},
      {0x80000000u, 0u},
  }};
  for (bool ieee : {false, true}) {
    wave_->set_mode_raw(ieee ? amdgpu::Wavefront::IEEE_BIT : 0);
    for (const auto &input : inputs) {
      for (bool reverse : {false, true}) {
        const uint32_t a = input[reverse];
        const uint32_t b = input[!reverse];
        put(0, a);
        put(1, b);
        const bool nan_a = (a & 0x7fffffffu) > 0x7f800000u;
        const bool nan_b = (b & 0x7fffffffu) > 0x7f800000u;
        for (bool maximum : {false, true}) {
          uint32_t expected;
          if (!number && ieee && nan_a && !(a & 0x400000u)) {
            expected = a | 0x400000u;
          } else if (!number && ieee && nan_b && !(b & 0x400000u)) {
            expected = b | 0x400000u;
          } else if (nan_a && nan_b) {
            expected = number ? a | 0x400000u : a;
          } else if (nan_a) {
            expected = b;
          } else if (nan_b) {
            expected = a;
          } else {
            expected = maximum ? 0 : 0x80000000u;
          }
          const uint32_t op = (number ? rdna4::kVMinNumF32Vop2 : rdna3::kVMinF32Vop2) + maximum;
          check({(op << 25) | (4u << 17) | (1u << 9) | 256u, 0}, expected);
          check(number   ? rdna4::build_vop3(op + 256, {.vdst = 4, .src0 = 256, .src1 = 257})
                : legacy ? rdna2::build_vop3(op + 256, {.vdst = 4, .src0 = 256, .src1 = 257})
                         : rdna3::build_vop3(op + 256, {.vdst = 4, .src0 = 256, .src1 = 257}),
                expected);
          if (legacy) {
            continue; // Dual issue starts with RDNA3.
          }
          // VOPD X is MIN/MAX, Y is MOV. Destinations v4/v5 are disjoint.
          const uint32_t dual_op = maximum ? 10u : 11u;
          check({(0x32u << 26) | (dual_op << 22) | (8u << 17) | (1u << 9) | 256u,
                 (4u << 24) | (2u << 17) | 259u},
                expected);
        }
      }
    }
  }
}

TEST_P(RdnaMinMax, DoubleNanPayloadPriority) {
  const auto arch = GetParam();
  if (arch == rocjitsu::IsaFamily::Rdna4) {
    GTEST_SKIP() << "RDNA4 uses MIN_NUM/MAX_NUM rather than legacy selection";
  }
  const bool rdna12 = arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2;
  constexpr uint64_t kQuiet0 = 0x7ff8000000000000ull;
  constexpr uint64_t kQuiet1 = 0x7ff8000012345678ull;
  constexpr uint64_t kSignaling0 = 0x7ff0000000000001ull;
  constexpr uint64_t kSignaling1 = 0x7ff0000012345678ull;
  constexpr uint64_t kQuietBit = 0x0008000000000000ull;
  constexpr uint64_t kOne = 0x3ff0000000000000ull;
  for (bool ieee : {false, true}) {
    wave_->set_mode_raw(ieee ? amdgpu::Wavefront::IEEE_BIT : 0);
    for (const auto &[a, b, expected_non_ieee, expected_ieee] :
         std::array<std::array<uint64_t, 4>, 6>{{
             {kQuiet0, kQuiet1, kQuiet0, kQuiet0},
             {kQuiet1, kQuiet0, kQuiet1, kQuiet1},
             {kQuiet0, kSignaling1, kQuiet0, kSignaling1 | kQuietBit},
             {kSignaling0, kSignaling1, kSignaling0, kSignaling0 | kQuietBit},
             {kSignaling0, kOne, kOne, kSignaling0 | kQuietBit},
             {kOne, kSignaling0, kOne, kSignaling0 | kQuietBit},
         }}) {
      SCOPED_TRACE(testing::Message() << "ieee=" << ieee << " a=" << std::hex << a << " b=" << b);
      put(0, uint32_t(a));
      put(1, uint32_t(a >> 32));
      put(2, uint32_t(b));
      put(3, uint32_t(b >> 32));
      for (bool maximum : {false, true}) {
        put(4, 0xdeadbeefu);
        put(5, 0xdeadbeefu);
        const auto words =
            rdna12 ? rdna2::build_vop3(maximum ? rdna2::kVMaxF64Vop3 : rdna2::kVMinF64Vop3,
                                       {.vdst = 4, .src0 = 256, .src1 = 258})
                   : rdna3::build_vop3(maximum ? rdna3::kVMaxF64Vop3 : rdna3::kVMinF64Vop3,
                                       {.vdst = 4, .src0 = 256, .src1 = 258});
        std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
        ASSERT_NE(inst, nullptr);
        ASSERT_TRUE(cu_->execute_instruction(inst.get(), *wave_).succeeded());
        const uint64_t expected = ieee ? expected_ieee : expected_non_ieee;
        for (uint32_t lane = 0; lane != wave_->wf_size(); ++lane) {
          EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, lane), uint32_t(expected));
          EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 5, lane),
                    uint32_t(expected >> 32));
        }
      }
    }
  }
}

using PackedNumberSelection = LegacyMinMaxInstruction;

TEST_P(PackedNumberSelection, PreservesDenormalResults) {
  for (uint32_t mode = 0; mode != 4; ++mode) {
    wave_->set_mode_raw(mode << 6);
    SCOPED_TRACE(mode);
    for (bool clamp : {false, true}) {
      for (bool maximum : {false, true}) {
        put(0, 0x80010001u);
        put(1, maximum ? 0xbc00bc00u : 0x3c003c00u);
        check(rdna4::build_vop3p(
                  maximum ? rdna4::kVPkMaxNumF16Vop3p : rdna4::kVPkMinNumF16Vop3p,
                  {.vdst = 4, .clamp = clamp, .src0 = 256, .src1 = 257, .opsel_hi = 3}),
              (clamp ? 0 : 0x80000000u) | ((mode & 1u) ? (clamp ? 1u : 0x00010001u) : 0));
      }
    }
  }
}

TEST_P(PackedNumberSelection, SignalingNanUsesNumberSemantics) {
  for (bool ieee : {false, true}) {
    wave_->set_mode_raw(ieee ? amdgpu::Wavefront::IEEE_BIT : 0);
    for (auto opcode : {rdna4::kVPkMinNumF16Vop3p, rdna4::kVPkMaxNumF16Vop3p}) {
      // Different halves and payloads detect source/half selection mistakes.
      for (const auto &[first, second, expected] : std::array<std::array<uint32_t, 3>, 3>{{
               {0xfc027c01u, 0x7c04fc03u, 0xfe027e01u},
               {0xfc027c01u, 0x3c004000u, 0x3c004000u},
               {0x3c004000u, 0xfc027c01u, 0x3c004000u},
           }}) {
        SCOPED_TRACE(testing::Message() << "ieee=" << ieee << " opcode=" << opcode
                                        << " first=" << std::hex << first << " second=" << second);
        put(0, first);
        put(1, second);
        check(rdna4::build_vop3p(opcode, {.vdst = 4, .src0 = 256, .src1 = 257, .opsel_hi = 3}),
              expected);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Rdna4, PackedNumberSelection, testing::Values(rocjitsu::IsaFamily::Rdna4));

INSTANTIATE_TEST_SUITE_P(Rdna, RdnaMinMax,
                         testing::Values(rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                         rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                                         rocjitsu::IsaFamily::Rdna4));

INSTANTIATE_TEST_SUITE_P(Cdna, LegacyMinMaxInstruction,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4));

INSTANTIATE_TEST_SUITE_P(Cdna, StrictFpStatusLegacyMinMaxInstruction,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4));
} // namespace
} // namespace rocjitsu
