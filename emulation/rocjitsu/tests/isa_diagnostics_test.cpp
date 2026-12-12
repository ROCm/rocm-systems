// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cdna5_sim_test_common.h"
#include "compute_unit_test_util.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/ds_transpose.h"
#include "rocjitsu/isa/arch/amdgpu/shared/mma_exec.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/vm/amdgpu/cu/async_scoreboard.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/matrix_coexecution.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <memory>
#include <span>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;

class IsaDiagnosticsTest : public ::testing::TestWithParam<rocjitsu::IsaFamily> {
protected:
  void SetUp() override { ASSERT_NO_FATAL_FAILURE(create()); }

  void create(uint32_t wave_size = 0, unsigned helpers = 0, unsigned vgprs = 256) {
    ComputeUnitCore::Config config{};
    config.arch = GetParam();
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = vgprs;
    config.lds_size_kb = 64;
    config.async_resources = std::make_shared<matrix_coexecution::ExecutionResources>(helpers);
    wf = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "isa_test_cu", config, &memory, &l2));
    decoder = Decoder::create(GetParam());
    ASSERT_NE(decoder, nullptr);
    wf = cu->dispatch_wf(7, 0x100000, 106, vgprs, wave_size);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(~uint64_t{0});
    wf->debug_write_sgpr(0, 0x4000);
    wf->debug_write_sgpr(1, 0);
    wf->debug_write_sgpr(2, 0x1000);
    wf->debug_write_sgpr(3, 0);
  }

  bool gfx12() const {
    return GetParam() == rocjitsu::IsaFamily::Rdna4 || GetParam() == rocjitsu::IsaFamily::Cdna5;
  }

  bool vopd() const {
    return gfx12() || GetParam() == rocjitsu::IsaFamily::Rdna3 ||
           GetParam() == rocjitsu::IsaFamily::Rdna3_5;
  }

  std::array<uint32_t, 2> smem(int32_t immediate, bool buffer = false, uint16_t load_op = 0) {
    uint32_t bits = static_cast<uint32_t>(immediate);
    if (GetParam() == rocjitsu::IsaFamily::Cdna5) {
      return cdna5::build_smem(buffer ? 16 : load_op,
                               {.sdata = 16, .ioffset = bits & 0xffffff, .soffset = 4});
    }
    if (GetParam() == rocjitsu::IsaFamily::Rdna4) {
      return rdna4::build_smem(buffer ? 16 : load_op,
                               {.sdata = 16, .ioffset = bits & 0xffffff, .soffset = 4});
    }
    if (GetParam() == rocjitsu::IsaFamily::Rdna3) {
      return rdna3::build_smem(buffer ? 8 : load_op,
                               {.sdata = 16, .offset = bits & 0x1fffff, .soffset = 4});
    }
    if (GetParam() == rocjitsu::IsaFamily::Rdna3_5) {
      return rdna3_5::build_smem(buffer ? 8 : load_op,
                                 {.sdata = 16, .offset = bits & 0x1fffff, .soffset = 4});
    }
    if (GetParam() == rocjitsu::IsaFamily::Rdna1) {
      return rdna1::build_smem(buffer ? 8 : load_op,
                               {.sdata = 16, .offset = bits & 0x1fffff, .soffset = 4});
    }
    if (GetParam() == rocjitsu::IsaFamily::Rdna2) {
      return rdna2::build_smem(buffer ? 8 : load_op,
                               {.sdata = 16, .offset = bits & 0x1fffff, .soffset = 4});
    }
    if (GetParam() == rocjitsu::IsaFamily::Cdna1) {
      return cdna1::build_smem(
          buffer ? 8 : load_op,
          {.sdata = 16, .soffset_en = 1, .imm = 1, .offset = bits & 0x1fffff, .soffset = 4});
    }
    if (GetParam() == rocjitsu::IsaFamily::Cdna2) {
      return cdna2::build_smem(
          buffer ? 8 : load_op,
          {.sdata = 16, .soffset_en = 1, .imm = 1, .offset = bits & 0x1fffff, .soffset = 4});
    }
    return cdna4::build_smem(
        buffer ? 8 : load_op,
        {.sdata = 16, .soffset_en = 1, .imm = 1, .offset = bits & 0x1fffff, .soffset = 4});
  }

  std::array<uint32_t, 2> packed(uint16_t op, uint8_t neg, uint8_t neg_hi) {
    if (GetParam() == rocjitsu::IsaFamily::Cdna5) {
      return cdna5::build_vop3p(
          op, {.vdst = 64, .neg_hi = neg_hi, .src0 = 256, .src1 = 288, .src2 = 320, .neg = neg});
    }
    if (GetParam() == rocjitsu::IsaFamily::Rdna4) {
      return rdna4::build_vop3p(
          op, {.vdst = 64, .neg_hi = neg_hi, .src0 = 256, .src1 = 288, .src2 = 320, .neg = neg});
    }
    if (GetParam() == rocjitsu::IsaFamily::Rdna3_5) {
      return rdna3_5::build_vop3p(
          op, {.vdst = 64, .neg_hi = neg_hi, .src0 = 256, .src1 = 288, .src2 = 320, .neg = neg});
    }
    return rdna3::build_vop3p(
        op, {.vdst = 64, .neg_hi = neg_hi, .src0 = 256, .src1 = 288, .src2 = 320, .neg = neg});
  }

  void execute(std::span<const uint32_t> words, unsigned warnings, const char *mnemonic_prefix) {
    std::array<uint32_t, 4> padded{};
    std::ranges::copy(words, padded.begin());
    SCOPED_TRACE(std::format("encoding: {:#x} {:#x} {:#x}", padded[0], padded[1], padded[2]));
    auto decoded = decoder->decode(padded.data());
    ASSERT_TRUE(decoded.succeeded());
    std::unique_ptr<Instruction> inst = std::move(decoded.value());
    ASSERT_TRUE(inst->mnemonic().starts_with(mnemonic_prefix)) << inst->mnemonic();
    const uint64_t before = cu->isa_diagnostic_count();
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    EXPECT_EQ(cu->isa_diagnostic_count() - before, warnings);
  }

  GpuMemory memory{"isa_test_memory"};
  L2Cache l2{"isa_test_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  Wavefront *wf = nullptr;
};

TEST_P(IsaDiagnosticsTest, PackedWideningScaleSelectorAndRegisterOverlap) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna5) {
    GTEST_SKIP();
  }
  ASSERT_NO_FATAL_FAILURE(create(32, 0, 512));
  for (uint16_t op : {cdna5::kVCvtScalePk8F32Fp8Vop3, cdna5::kVCvtScalePk8F32Bf8Vop3,
                      cdna5::kVCvtScalePk8F32Fp4Vop3, cdna5::kVCvtScalePk16F32Fp6Vop3}) {
    const bool fp8 = op == cdna5::kVCvtScalePk8F32Fp8Vop3 || op == cdna5::kVCvtScalePk8F32Bf8Vop3;
    for (uint8_t sel = 0; sel < 16; ++sel) {
      execute(cdna5::build_vop3(op, {.vdst = 8, .opsel = sel, .src0 = 256, .src1 = 260}),
              fp8 && sel >= 12, "v_cvt_scale_");
    }
  }
  auto check = [&](uint8_t dst, uint16_t src, uint16_t scale, unsigned warnings) {
    execute(cdna5::build_vop3(cdna5::kVCvtScalePk16F32Fp6Vop3,
                              {.vdst = dst, .src0 = src, .src1 = scale}),
            warnings, "v_cvt_scale_");
  };
  check(8, 256 + 6, 0, 1);        // End of the data tuple overlaps v8.
  check(8, 256, 256 + 23, 1);     // Scale aliases the last destination.
  check(8, 256 + 5, 256 + 24, 0); // Both sources are adjacent.
  check(8, 256, 8, 0);            // s8 and v8 are distinct.
  wf->set_vgpr_msb_mode(1u << 2); // SRC1 in bank 1.
  check(8, 256, 256 + 8, 0);      // Same encoded index, different banks.
  check(252, 256 + 16, 256, 1);   // v[252:267] overlaps v256.
  wf->set_exec(0);
  check(252, 256 + 16, 256, 0);
}

TEST_P(IsaDiagnosticsTest, ScalarLoadOffsetBoundaryAndCdna5Exception) {
  wf->debug_write_sgpr(4, 0);
  execute(smem(-4), GetParam() == rocjitsu::IsaFamily::Cdna5 ? 0 : 1, "s_load_");
  execute(smem(0), 0, "s_load_");
  wf->debug_write_sgpr(4, 4);
  execute(smem(-4), 0, "s_load_");
  // Register offsets are unsigned; bit 31 is not a negative offset.
  wf->debug_write_sgpr(4, 0x80000000u);
  execute(smem(-4), 0, "s_load_");
}

TEST_P(IsaDiagnosticsTest, BufferImmediateRuleDependsOnArchitecture) {
  wf->debug_write_sgpr(4, 8);
  execute(smem(-4, true), gfx12() ? 1 : 0, "s_buffer_load_");
  execute(smem(0, true), 0, "s_buffer_load_");
  wf->debug_write_sgpr(4, 0);
  // RDNA3 specifies a MEMVIOL; CDNA3/4 buffer offsets are unqualified.
  execute(smem(-4, true), gfx12(), "s_buffer_load_");
  // A positive offset beyond the descriptor is a defined zero-fill load.
  execute(smem(0x2000, true), 0, "s_buffer_load_");
}

TEST_P(IsaDiagnosticsTest, ScalarLoadUnalignedOffsetBoundary) {
  for (auto [immediate, offset] : {std::pair{-1, 3u}, std::pair{-1, 1u}, std::pair{-3, 2u},
                                   std::pair{-3, 4u}, std::pair{-4, 3u}}) {
    wf->debug_write_sgpr(4, offset);
    execute(smem(immediate),
            GetParam() != rocjitsu::IsaFamily::Cdna5 &&
                immediate + static_cast<int64_t>(offset) < 0,
            "s_load_");
  }
}

TEST_P(IsaDiagnosticsTest, CdnaScalarStoreRuleExcludesBufferStores) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna1 && GetParam() != rocjitsu::IsaFamily::Cdna2 &&
      GetParam() != rocjitsu::IsaFamily::Cdna3 && GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  for (uint16_t op : std::array<uint16_t, 6>{16, 17, 18, 24, 25, 26}) {
    const bool buffer = op >= 24;
    wf->debug_write_sgpr(4, 0);
    execute(smem(-4, false, op), !buffer, buffer ? "s_buffer_store_" : "s_store_");
    wf->debug_write_sgpr(4, 4);
    execute(smem(-4, false, op), 0, buffer ? "s_buffer_store_" : "s_store_");
  }
}

TEST_P(IsaDiagnosticsTest, ScalarByteAndHalfwordOffsets) {
  if (!gfx12()) {
    GTEST_SKIP();
  }
  for (auto [op, size] : {std::pair{9u, 1u}, std::pair{11u, 2u}}) {
    wf->debug_write_sgpr(4, 0);
    execute(smem(-static_cast<int32_t>(size), false, op),
            GetParam() == rocjitsu::IsaFamily::Cdna5 ? 0 : 1, "s_load_");
    wf->debug_write_sgpr(4, size);
    execute(smem(-static_cast<int32_t>(size), false, op), 0, "s_load_");
  }
}

TEST_P(IsaDiagnosticsTest, CountsSuppressedReports) {
  for (unsigned i = 0; i < 20; ++i) {
    wf->report_undefined_behavior("test restriction");
  }
  EXPECT_EQ(cu->isa_diagnostic_count(), 20u);
}

TEST_P(IsaDiagnosticsTest, MfmaBroadcastBlockBoundary) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna3 && GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  // The 16x16x1 instruction processes four blocks; 16x16x4 processes one.
  for (auto [opcode, max_cbsz] : {std::pair{cdna4::kVMfmaF3216x16x14bF32Vop3pMfma, 2u},
                                  std::pair{cdna4::kVMfmaF3216x16x4F32Vop3pMfma, 0u},
                                  std::pair{cdna4::kVMfmaI3216x16x44bI8Vop3pMfma, 2u}}) {
    for (unsigned cbsz = 0; cbsz <= max_cbsz + 1; ++cbsz) {
      auto words = cdna4::build_vop3p_mfma(
          opcode,
          {.vdst = 32, .cbsz = static_cast<uint8_t>(cbsz), .src0 = 256, .src1 = 257, .src2 = 128});
      execute(words, cbsz > max_cbsz, "v_mfma_");
    }
  }
  for (uint16_t opcode :
       {cdna4::kVMfmaF3216x16x14bF32Vop3pMfma, cdna4::kVMfmaI3216x16x44bI8Vop3pMfma}) {
    const auto words = cdna4::build_vop3p_mfma(
        opcode, {.vdst = 32, .cbsz = 1, .abid = 2, .src0 = 256, .src1 = 257, .src2 = 128});
    execute(words, true, "v_mfma_");
  }
}

TEST_P(IsaDiagnosticsTest, BatchedMfmaBroadcastMatchesHardware) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna3 && GetParam() != rocjitsu::IsaFamily::Cdna4)
    GTEST_SKIP();
  // MI300X and MI355X select A lanes 4-7, 20-23, 36-39 and 52-55 for CBSZ=2, ABID=1.
  constexpr std::array<uint32_t, 16> first_rows = {5,  5,  5,  5,  21, 21, 21, 21,
                                                   37, 37, 37, 37, 53, 53, 53, 53};
  for (uint64_t exec : {~uint64_t{0}, uint64_t{1}, uint64_t{0}}) {
    wf->set_exec(exec);
    for (uint32_t lane = 0; lane < 64; ++lane) {
      wf->debug_write_vgpr(0, lane, std::bit_cast<uint32_t>(float(lane + 1)));
      wf->debug_write_vgpr(1, lane, std::bit_cast<uint32_t>(1.0f));
      for (uint32_t reg = 0; reg < 4; ++reg)
        wf->debug_write_vgpr(32 + reg, lane, 0xdeadbeef);
    }
    const std::array<uint32_t, 2> instruction =
        GetParam() == rocjitsu::IsaFamily::Cdna3
            ? cdna3::build_vop3p_mfma(
                  cdna3::kVMfmaF324x4x116bF32Vop3pMfma,
                  {.vdst = 32, .cbsz = 2, .abid = 1, .src0 = 256, .src1 = 257, .src2 = 128})
            : cdna4::build_vop3p_mfma(
                  cdna4::kVMfmaF324x4x116bF32Vop3pMfma,
                  {.vdst = 32, .cbsz = 2, .abid = 1, .src0 = 256, .src1 = 257, .src2 = 128});
    execute(instruction, 0, "v_mfma_f32_4x4x1");
    for (uint32_t lane = 0; lane < 64; ++lane) {
      for (uint32_t reg = 0; reg < 4; ++reg) {
        const uint32_t first = first_rows[lane / 4];
        EXPECT_EQ(wf->debug_read_vgpr(32 + reg, lane), std::bit_cast<uint32_t>(float(first + reg)));
      }
    }
  }
}

TEST_P(IsaDiagnosticsTest, Gfx950SingleBlockF16MfmaIgnoresBlgp) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  constexpr uint32_t half_pair_ones = 0x3c003c00;
  for (uint32_t lane = 0; lane < 64; ++lane) {
    wf->debug_write_vgpr(0, lane, half_pair_ones);
    wf->debug_write_vgpr(1, lane, half_pair_ones);
    // Broadcasting the low B half would make every result zero.
    const uint32_t b = lane < 32 ? 0 : half_pair_ones;
    wf->debug_write_vgpr(2, lane, b);
    wf->debug_write_vgpr(3, lane, b);
  }
  const auto words =
      cdna4::build_vop3p_mfma(cdna4::kVMfmaF3216x16x16F16Vop3pMfma,
                              {.vdst = 32, .src0 = 256, .src1 = 258, .src2 = 128, .blgp = 1});
  execute(words, 0, "v_mfma_f32_16x16x16_f16");
  for (uint32_t reg = 0; reg < 4; ++reg) {
    for (uint32_t lane = 0; lane < 64; ++lane) {
      EXPECT_EQ(wf->debug_read_vgpr(32 + reg, lane), std::bit_cast<uint32_t>(8.0f));
    }
  }
}

TEST_P(IsaDiagnosticsTest, ReservedMfmaBroadcastControlsStayInsideWave) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  EXPECT_EQ(permute_a_lane(63, 7, 7), 63u);
  EXPECT_LT(permute_a_lane(63, 2, 7), 64u);
}

TEST_P(IsaDiagnosticsTest, CrossRegionScalarPairsReportUndefinedBehavior) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  execute(cdna4::build_sop2(cdna4::kSCselectB64Sop2, {.ssrc0 = 128, .ssrc1 = 129, .sdst = 123}), 1,
          "s_cselect_b64");
  const std::array<uint32_t, 1> setpc{0xBE801D6Bu}; // vcc_hi cannot start a pair.
  execute(setpc, 1, "s_setpc_b64");
  EXPECT_FALSE(wf->is_halted());
  EXPECT_EQ(wf->instruction_execution_error(), InstructionExecutionError::None);
}

TEST_P(IsaDiagnosticsTest, MfmaF64IgnoresBroadcastFields) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna3 && GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  execute(cdna4::build_vop3p_mfma(cdna4::kVMfmaF6416x16x4F64Vop3pMfma,
                                  {.vdst = 32, .cbsz = 7, .src0 = 256, .src1 = 258, .src2 = 128}),
          0, "v_mfma_");
}

TEST_P(IsaDiagnosticsTest, MfmaFormatSelectorsAreNotBroadcastGroups) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  auto words = cdna4::build_vop3p_mfma(
      cdna4::kVMfmaF3216x16x128F8f6f4Vop3pMfma,
      {.vdst = 64, .cbsz = 4, .src0 = 256, .src1 = 288, .src2 = 128, .blgp = 4});
  execute(words, 0, "v_mfma_");
}

TEST_P(IsaDiagnosticsTest, TransposeLoadsRequireFullOrEmptyEffectiveExec) {
  if (!gfx12()) {
    GTEST_SKIP();
  }
  for (uint32_t wave_size : {32u, 64u}) {
    if (wave_size == 64 && GetParam() == rocjitsu::IsaFamily::Cdna5) {
      continue;
    }
    ASSERT_NO_FATAL_FAILURE(create(wave_size));
    ASSERT_NE(wf, nullptr);
    const uint64_t full = ~uint64_t{0} >> (64 - wave_size);
    std::vector<uint16_t> ops;
    if (GetParam() == rocjitsu::IsaFamily::Cdna5) {
      ops = {cdna5::kGlobalLoadTr16B128Vglobal, cdna5::kGlobalLoadTr8B64Vglobal,
             cdna5::kGlobalLoadTr4B64Vglobal, cdna5::kGlobalLoadTr6B96Vglobal};
    } else {
      ops = {rdna4::kGlobalLoadTrB128Vglobal, rdna4::kGlobalLoadTrB64Vglobal};
    }
    for (uint16_t op : ops) {
      const auto words = GetParam() == rocjitsu::IsaFamily::Cdna5
                             ? cdna5::build_vglobal(op, {.saddr = 0, .vdst = 16, .vaddr = 0})
                             : rdna4::build_vglobal(op, {.saddr = 0, .vdst = 16, .vaddr = 0});
      for (uint64_t exec : {uint64_t{0}, full, ~uint64_t{0}, uint64_t{1}, full >> 1}) {
        wf->set_exec(exec);
        execute(words, (exec & full) != 0 && (exec & full) != full, "global_load_tr");
      }
    }
  }
}

TEST_P(IsaDiagnosticsTest, Cdna4LdsTransposeLoadsRequireFullOrEmptyExec) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  for (uint16_t op : {cdna4::kDsReadB64TrB4Ds, cdna4::kDsReadB96TrB6Ds, cdna4::kDsReadB64TrB8Ds,
                      cdna4::kDsReadB64TrB16Ds}) {
    const auto words = cdna4::build_ds(op, {.addr = 0, .vdst = 16});
    for (uint64_t exec : {uint64_t{0}, ~uint64_t{0}, uint64_t{1}, ~uint64_t{1}}) {
      wf->set_exec(exec);
      execute(words, exec != 0 && exec != ~uint64_t{0}, "ds_read_");
    }
  }
  // Ordinary LDS reads have neither transpose restriction.
  wf->set_exec(1);
  execute(cdna4::build_ds(cdna4::kDsReadB64Ds, {.offset0 = 4, .addr = 0, .vdst = 16}), 0,
          "ds_read_b64");
}

TEST_P(IsaDiagnosticsTest, Cdna4LdsTransposeChecksCombinedAddressOnce) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  for (uint16_t op : {cdna4::kDsReadB64TrB4Ds, cdna4::kDsReadB64TrB8Ds, cdna4::kDsReadB64TrB16Ds}) {
    for (auto [address, offset, warnings] :
         {std::array{0u, 4u, 1u}, std::array{4u, 4u, 0u}, std::array{0u, 264u, 0u},
          std::array{4u, 256u, 1u}, std::array{0u, 8u, 0u}}) {
      for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
        wf->debug_write_vgpr(0, lane, lane * 64 + address);
      }
      execute(cdna4::build_ds(op, {.offset0 = static_cast<uint8_t>(offset),
                                   .offset1 = static_cast<uint8_t>(offset >> 8),
                                   .addr = 0,
                                   .vdst = 16}),
              warnings, "ds_read_b64_tr_");
    }
  }
}

TEST_P(IsaDiagnosticsTest, Cdna4LdsTransposeReportsLateActiveLaneAndIssuingLocation) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  wf->debug_write_vgpr(0, 63, 4);
  const auto words = cdna4::build_ds(cdna4::kDsReadB64TrB16Ds, {.addr = 0, .vdst = 16});
  testing::internal::CaptureStderr();
  execute(words, 1, "ds_read_b64_tr_b16");
  const std::string output = testing::internal::GetCapturedStderr();
  EXPECT_NE(output.find("isa_test_cu wg=7 wave=0 pc=0x100000:"), std::string::npos) << output;
  EXPECT_NE(output.find("8-byte-aligned address (lane 63 address=0x4)"), std::string::npos)
      << output;
  const auto first = output.find("isa-undefined:");
  ASSERT_NE(first, std::string::npos) << output;
  EXPECT_EQ(output.find("isa-undefined:", first + 1), std::string::npos) << output;

  // A disabled lane is not an address request. Only the partial-EXEC warning
  // remains, and an entirely empty EXEC is silent even with bad address data.
  wf->set_exec(~(uint64_t{1} << 63));
  execute(words, 1, "ds_read_b64_tr_b16");
  wf->set_exec(0);
  execute(words, 0, "ds_read_b64_tr_b16");
}

TEST_P(IsaDiagnosticsTest, Cdna4PackedB96RoundsAddressAfterAddingOffset) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    wf->debug_write_vgpr(0, lane, lane * 64 + (lane % 4) * 4);
  }
  const auto words =
      cdna4::build_ds(cdna4::kDsReadB96TrB6Ds, {.offset0 = 8, .addr = 0, .vdst = 17});
  std::array<uint32_t, 4> padded{};
  std::ranges::copy(words, padded.begin());
  auto decoded = decoder->decode(padded.data());
  ASSERT_TRUE(decoded.succeeded());
  auto inst = std::move(decoded.value());
  const uint64_t before = cu->isa_diagnostic_count();
  ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
  EXPECT_EQ(cu->isa_diagnostic_count(), before);
  const auto *data = inst->data_as<VectorMemState>();
  ASSERT_NE(data, nullptr);
  constexpr std::array<uint32_t, 4> rounded_offsets = {0, 0, 16, 16};
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    EXPECT_EQ(data->per_lane_addr[lane], wf->lds_base() + lane * 64 + rounded_offsets[lane % 4]);
  }
}

TEST_P(IsaDiagnosticsTest, Cdna4LdsTransposeWarningPreservesMemoryRequests) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    wf->debug_write_vgpr(0, lane, lane * 64);
  }
  struct Read {
    uint16_t opcode;
    TransposeKind transpose;
    uint32_t bytes;
  };
  for (Read read : {Read{cdna4::kDsReadB64TrB4Ds, TransposeKind::CDNA4_TR_B4, 8},
                    Read{cdna4::kDsReadB96TrB6Ds, TransposeKind::CDNA4_TR_B6, 12},
                    Read{cdna4::kDsReadB64TrB8Ds, TransposeKind::B64_TR_B8, 8},
                    Read{cdna4::kDsReadB64TrB16Ds, TransposeKind::B64_TR_B16, 8}}) {
    SCOPED_TRACE(read.opcode);
    const auto words = cdna4::build_ds(read.opcode, {.offset0 = 4, .addr = 0, .vdst = 16});
    std::array<uint32_t, 4> padded{};
    std::ranges::copy(words, padded.begin());
    auto decoded = decoder->decode(padded.data());
    ASSERT_TRUE(decoded.succeeded());
    auto inst = std::move(decoded.value());
    const uint64_t before = cu->isa_diagnostic_count();
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    EXPECT_EQ(cu->isa_diagnostic_count() - before, read.bytes == 8 ? 1u : 0u);
    const auto *data = inst->data_as<VectorMemState>();
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(static_cast<TransposeKind>(data->transpose), read.transpose);
    EXPECT_EQ(data->lane_mask, ~uint64_t{0});
    EXPECT_EQ(data->exec_mask, ~uint64_t{0});
    EXPECT_EQ(data->elem_size * data->num_elems, read.bytes);
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      EXPECT_EQ(data->per_lane_addr[lane],
                lane * 64 + (read.bytes == 8 ? 4u : 0u) + wf->lds_base());
    }
  }
}

TEST_P(IsaDiagnosticsTest, Cdna5LdsTransposeDoesNotInheritCdna4Restrictions) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna5) {
    GTEST_SKIP();
  }
  for (uint16_t op : {cdna5::kDsLoadTr4B64Vds, cdna5::kDsLoadTr6B96Vds, cdna5::kDsLoadTr8B64Vds,
                      cdna5::kDsLoadTr16B128Vds}) {
    for (uint64_t exec : {uint64_t{0}, uint64_t{1}, uint64_t{0xffffffff}}) {
      wf->set_exec(exec);
      execute(cdna5::build_vds(op, {.offset0 = 4, .addr = 0, .vdst = 16}), 0, "ds_load_tr");
    }
  }
}

TEST_P(IsaDiagnosticsTest, MigratedMfmaReportsItsIssuingPc) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna4) {
    GTEST_SKIP();
  }
  ASSERT_NO_FATAL_FAILURE(create(64, 2));
  const uint64_t pc = wf->pc;
  // Migrated MFMAs stay on the issuer, preserving each diagnostic PC.
  for (unsigned i = 0; i < 2; ++i) {
    const auto words = cdna4::build_vop3p_mfma(cdna4::kVMfmaF3216x16x32F16Vop3pMfma,
                                               {.vdst = static_cast<uint8_t>(64 + i * 16),
                                                .cbsz = 1,
                                                .src0 = 256,
                                                .src1 = 288,
                                                .src2 = 128});
    for (unsigned word = 0; word < 2; ++word) {
      memory.write32(pc + i * 8 + word * 4, words[word]);
    }
  }
  memory.write32(pc + 16, cdna4::build_sopp(cdna4::kSBranchSopp, {.simm16 = 0xffff})[0]);
  const auto submitted = async_execution::stats.mma;
  testing::internal::CaptureStderr();
  for (unsigned i = 0; i < 4 && wf->pc < pc + 16; ++i) {
    cu->step();
  }
  cu->step(); // Drain at the branch before inspecting the result.
  const std::string output = testing::internal::GetCapturedStderr();
  EXPECT_EQ(async_execution::stats.mma, submitted);
  EXPECT_EQ(cu->isa_diagnostic_count(), 2u);
  EXPECT_NE(output.find("pc=0x100000:"), std::string::npos) << output;
  EXPECT_NE(output.find("pc=0x100008:"), std::string::npos) << output;
  EXPECT_EQ(output.find("pc=0x100010:"), std::string::npos) << output;
}

TEST_P(IsaDiagnosticsTest, IuModifiersPreserveSignednessAndFloatModifiers) {
  if (!vopd()) {
    GTEST_SKIP();
  }
  ASSERT_NO_FATAL_FAILURE(create(32));
  const bool cdna5_target = GetParam() == rocjitsu::IsaFamily::Cdna5;
  const uint16_t wmma =
      cdna5_target ? cdna5::kVWmmaI3216x16x64Iu8Vop3p : rdna4::kVWmmaI3216x16x16Iu8Vop3p;
  const char *wmma_name = cdna5_target ? "v_wmma_i32_16x16x64_iu8" : "v_wmma_i32_16x16x16_iu8";
  for (const auto &[op, name] :
       {std::pair{rdna4::kVDot4I32Iu8Vop3p, "v_dot4_i32_iu8"},
        std::pair{rdna4::kVDot8I32Iu4Vop3p, "v_dot8_i32_iu4"}, std::pair{wmma, wmma_name}}) {
    // CDNA5's explicit undefined-modifier rule names DOT4 and WMMA, not DOT8.
    const bool qualified = !cdna5_target || op != cdna5::kVDot8I32Iu4Vop3p;
    for (uint8_t neg : {0, 1, 2, 3}) {
      execute(packed(op, neg, 0), 0, name);
    }
    execute(packed(op, 4, 0), qualified, name);
    for (uint8_t neg_hi : {1, 2, 4}) {
      execute(packed(op, 3, neg_hi), qualified, name);
    }
  }
  if (GetParam() == rocjitsu::IsaFamily::Rdna4) {
    execute(packed(rdna4::kVWmmaI3216x16x32Iu4Vop3p, 4, 4), 1, "v_wmma_i32_16x16x32_iu4");
    execute(packed(rdna4::kVSwmmacI3216x16x32Iu8Vop3p, 4, 4), 0, "v_swmmac_i32_16x16x32_iu8");
  }
  if (cdna5_target) {
    execute(packed(cdna5::kVSwmmacI3216x16x128Iu8Vop3p, 4, 4), 0, "v_swmmac_i32_16x16x128_iu8");
  }
  // Floating packed-math operands retain their defined sign modifiers.
  if (cdna5_target) {
    execute(packed(cdna5::kVPkAddF16Vop3p, 4, 4), 0, "v_pk_add_");
  } else {
    execute(packed(rdna4::kVDot2F32F16Vop3p, 4, 4), 0, "v_dot2_");
  }
  if (!cdna5_target) {
    execute(packed(rdna4::kVWmmaF3216x16x16F16Vop3p, 4, 4), 0, "v_wmma_");
  }
  wf->set_exec(0);
  execute(packed(wmma, 4, 0), 0, "v_wmma_");
}

TEST_P(IsaDiagnosticsTest, ScalarDataAlignmentHasNarrowTargetAndOperandScope) {
  if (!vopd()) {
    GTEST_SKIP();
  }
  const auto mov = [&](uint8_t dst, uint8_t src) {
    if (GetParam() == rocjitsu::IsaFamily::Cdna5) {
      return cdna5::build_sop1(cdna5::kSMovB64Sop1, {.ssrc0 = src, .sdst = dst});
    }
    if (GetParam() == rocjitsu::IsaFamily::Rdna4) {
      return rdna4::build_sop1(rdna4::kSMovB64Sop1, {.ssrc0 = src, .sdst = dst});
    }
    return rdna3::build_sop1(rdna3::kSMovB64Sop1, {.ssrc0 = src, .sdst = dst});
  };
  execute(mov(16, 2), 0, "s_mov_b64");
  execute(mov(17, 2), gfx12(), "s_mov_b64");
  execute(mov(16, 3), gfx12(), "s_mov_b64");
  execute(mov(16, 129), 0, "s_mov_b64"); // Odd inline constant is not a register.
  execute(mov(16, 126), 0, "s_mov_b64"); // EXEC has its own selector semantics.
}

TEST_P(IsaDiagnosticsTest, ScalarLoadTupleAndBufferDescriptorAlignment) {
  if (!gfx12()) {
    GTEST_SKIP();
  }
  const auto load = [&](uint16_t op, uint8_t dst, uint8_t base) {
    return GetParam() == rocjitsu::IsaFamily::Cdna5
               ? cdna5::build_smem(op, {.sbase = base, .sdata = dst, .soffset = 4})
               : rdna4::build_smem(op, {.sbase = base, .sdata = dst, .soffset = 4});
  };
  // B32, B64, B128, B256, B512, B96 have exact widths in both ISA families.
  for (uint16_t op = 0; op <= 5; ++op) {
    execute(load(op, 16, 0), 0, "s_load_");
    execute(load(op, 17, 0), op != 0, "s_load_");
    execute(load(op, 18, 0), op >= 2, "s_load_");
    execute(load(op, 124, 0), 0, "s_load_"); // NULL discards at any width.
    execute(load(op + 16, 16, 0), 0, "s_buffer_load_");
    execute(load(op + 16, 16, 1), 1, "s_buffer_load_");
  }
}

TEST_P(IsaDiagnosticsTest, PermlaneGroupWidthUsesScalarValueOnce) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna5) {
    GTEST_SKIP();
  }
  const auto idx_gen = [](uint16_t width_src) {
    return cdna5::build_vop3(cdna5::kVPermlaneIdxGenB32Vop3,
                             {.vdst = 16, .src0 = 256, .src1 = width_src});
  };
  for (uint16_t op :
       {cdna5::kVPermlaneBcastB32Vop3, cdna5::kVPermlaneUpB32Vop3, cdna5::kVPermlaneDownB32Vop3,
        cdna5::kVPermlaneXorB32Vop3, cdna5::kVPermlaneIdxGenB32Vop3}) {
    const auto words =
        op == cdna5::kVPermlaneIdxGenB32Vop3
            ? idx_gen(4)
            : cdna5::build_vop3(op, {.vdst = 16, .src0 = 256, .src1 = 128, .src2 = 4});
    for (uint32_t width : {1u, 2u, 16u, 32u, 64u, 0x80000000u}) {
      wf->debug_write_sgpr(4, width);
      execute(words, 0, "v_permlane_");
    }
    for (uint32_t width : {0u, 3u, 24u}) {
      wf->debug_write_sgpr(4, width);
      execute(words, 1, "v_permlane_");
    }
    wf->set_exec(0);
    execute(words, 0, "v_permlane_");
    wf->set_exec(~uint64_t{0});
  }
  execute(idx_gen(128 + 24), 1, "v_permlane_idx_gen"); // Inline width.
  const auto literal = idx_gen(255);
  execute(std::array{literal[0], literal[1], 128u}, 0, "v_permlane_idx_gen");
  const auto vgpr_width = idx_gen(256);
  EXPECT_TRUE(decoder->decode(vgpr_width.data()).failed()); // SRC1 requires a scalar source.
}

std::array<uint32_t, 3> vopd_pair(uint8_t x, uint8_t y, uint16_t x0, uint8_t x1, uint16_t y0,
                                  uint8_t y1) {
  // Use v64/v65 destinations, leaving source banks independent of destinations.
  return {(0x32u << 26) | (uint32_t{x} << 22) | (uint32_t{y} << 17) | (uint32_t{x1} << 9) | x0,
          (64u << 24) | (32u << 17) | (uint32_t{y1} << 9) | y0, 0x3f800000u};
}

TEST_P(IsaDiagnosticsTest, VopdBanksHonorSharedSourcesAndIgnoredPorts) {
  if (!vopd()) {
    GTEST_SKIP();
  }
  ASSERT_NO_FATAL_FAILURE(create(32));
  constexpr uint8_t mul = 3, mov = 8;
  execute(vopd_pair(mul, mul, 256, 1, 258, 2), 0, "v_dual_");
  execute(vopd_pair(mul, mul, 0, 1, 4, 2), 0, "v_dual_");
  execute(vopd_pair(mul, mul, 129, 1, 133, 2), 0, "v_dual_");
  execute(vopd_pair(mul, mul, 0, 1, 256, 2), 0, "v_dual_");
  execute(vopd_pair(mul, mul, 256, 1, 260, 2), 1, "v_dual_");
  execute(vopd_pair(mul, mul, 256, 1, 256, 2), !gfx12(), "v_dual_");
  execute(vopd_pair(mul, mul, 256, 1, 258, 5), 1, "v_dual_");
  execute(vopd_pair(mul, mul, 256, 1, 258, 1), !gfx12(), "v_dual_");
  // MOV ignores SRC1, and only GFX12 routes the second MOV through SRC2.
  execute(vopd_pair(mov, mov, 256, 1, 260, 5), !gfx12(), "v_dual_");
  execute(vopd_pair(mov, mul, 256, 1, 258, 5), 0, "v_dual_");
  wf->set_exec(0);
  execute(vopd_pair(mul, mul, 256, 1, 260, 2), 0, "v_dual_");
}

TEST_P(IsaDiagnosticsTest, VopdSrc2ParityAndScalarBudget) {
  if (!vopd()) {
    GTEST_SKIP();
  }
  ASSERT_NO_FATAL_FAILURE(create(32));
  constexpr uint8_t fmac = 0, fmaak = 1, fmamk = 2, mul = 3, mov = 8;
  // FMAMK's second VGPR uses SRC2, not SRC1.
  execute(vopd_pair(fmamk, mul, 256, 1, 258, 5), 0, "v_dual_");
  execute(vopd_pair(fmamk, fmamk, 256, 1, 258, 3), 1, "v_dual_");
  execute(vopd_pair(fmamk, fmamk, 256, 1, 258, 2), 0, "v_dual_");
  execute(vopd_pair(fmamk, fmamk, 256, 1, 258, 1), !gfx12(), "v_dual_");
  // CDNA5 does not establish the older implicit-accumulator SRC2 rule.
  execute(vopd_pair(fmamk, fmac, 256, 1, 258, 2), GetParam() != rocjitsu::IsaFamily::Cdna5,
          "v_dual_");
  execute(vopd_pair(fmaak, mul, 0, 1, 2, 2), 1, "v_dual_");
  execute(vopd_pair(fmaak, mul, 0, 1, 0, 2), 0, "v_dual_");
  execute(vopd_pair(mov, mov, 0, 1, 2, 2), 0, "v_dual_");
  execute(vopd_pair(fmaak, mul, 129, 1, 2, 2), 0, "v_dual_");
}

TEST_P(IsaDiagnosticsTest, VopdScalarBudgetQualifiesSpecialAndImplicitReads) {
  if (!vopd()) {
    GTEST_SKIP();
  }
  ASSERT_NO_FATAL_FAILURE(create(32));
  constexpr uint8_t fmaak = 1, mov = 8, cndmask = 9;
  for (uint16_t selector : {126, 127, 253}) {
    execute(vopd_pair(fmaak, mov, 0, 1, selector, 2), gfx12(), "v_dual_");
  }
  const bool implicit_vcc = GetParam() != rocjitsu::IsaFamily::Cdna5;
  execute(vopd_pair(cndmask, cndmask, 0, 1, 2, 2), implicit_vcc, "v_dual_");
  execute(vopd_pair(cndmask, cndmask, 0, 1, 0, 2), 0, "v_dual_");
  execute(vopd_pair(fmaak, cndmask, 106, 1, 106, 2), 0, "v_dual_");
  execute(vopd_pair(fmaak, cndmask, 107, 1, 107, 2), implicit_vcc, "v_dual_");
}

TEST_P(IsaDiagnosticsTest, VopdDependenciesRemainUnqualified) {
  if (!vopd()) {
    GTEST_SKIP();
  }
  ASSERT_NO_FATAL_FAILURE(create(32));
  // RDNA4's broad restriction conflicts with LLVM's single-cycle pairing rule.
  execute(vopd_pair(3, 3, 258, 1, 320, 2), 0, "v_dual_");
  // The reverse dependency reads the old value on every qualified target.
  execute(vopd_pair(3, 3, 321, 1, 258, 2), 0, "v_dual_");
}

TEST_P(IsaDiagnosticsTest, VopdRdna4CompilerAntidependencyRemainsSilent) {
  if (GetParam() != rocjitsu::IsaFamily::Rdna4) {
    GTEST_SKIP();
  }
  ASSERT_NO_FATAL_FAILURE(create(32));
  // The FP16 smoke emits MOV v10,v25 :: ADD v95,0,v10.
  const std::array<uint32_t, 2> words{0xca200119, 0x0a5e1480};
  execute(words, 0, "v_dual_mov_b32");
}

TEST_P(IsaDiagnosticsTest, Vopd3BanksRespectWidthAndExplicitScalarSelect) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna5) {
    GTEST_SKIP();
  }
  using test::cdna5::make_vopd3_pair;
  using test::cdna5::VopdOp;
  test::cdna5::VopdSlot x{VopdOp::FmaF32, 256, 1, 2, 64};
  test::cdna5::VopdSlot y{VopdOp::FmaF32, 256, 1, 2, 68};
  execute(make_vopd3_pair(x, y), 0, "v_dual_");
  y.src2 = 6;
  execute(make_vopd3_pair(x, y), 1, "v_dual_");
  y.src2 = 3;
  execute(make_vopd3_pair(x, y), 0, "v_dual_");
  x.op = VopdOp::FmaF64;
  execute(make_vopd3_pair(x, y), 1, "v_dual_"); // Same register, different widths.
  x = {VopdOp::CndmaskB32, 0, 1, 2, 64};
  y = {VopdOp::CndmaskB32, 3, 2, 2, 68};
  execute(make_vopd3_pair(x, y), 1, "v_dual_"); // Three explicit SGPR selectors.
  y.src0 = 0;
  execute(make_vopd3_pair(x, y), 0, "v_dual_");
}

TEST_P(IsaDiagnosticsTest, Vopd3F64SourcesCheckBothBanksOnEachPort) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna5) {
    GTEST_SKIP();
  }
  using test::cdna5::make_vopd3_pair;
  using test::cdna5::VopdOp;
  test::cdna5::VopdSlot x{VopdOp::FmaF64, 256, 4, 8, 64};
  const test::cdna5::VopdSlot legal_y{VopdOp::FmaF32, 258, 6, 10, 68};
  execute(make_vopd3_pair(x, legal_y), 0, "v_dual_");
  // Each F64 source occupies banks 0 and 1. Check one port at a time,
  // including overlapping registers and distinct registers in the same banks.
  for (uint8_t reg : {0, 1, 4, 5}) {
    auto y = legal_y;
    y.src0 = 256 + reg;
    execute(make_vopd3_pair(x, y), 1, "v_dual_");
    y = legal_y;
    y.src1 = 4 + reg;
    execute(make_vopd3_pair(x, y), 1, "v_dual_");
    y = legal_y;
    y.src2 = 8 + reg;
    execute(make_vopd3_pair(x, y), 1, "v_dual_");
  }
  // Both remaining banks are legal, including registers beyond the first four.
  for (uint8_t reg : {2, 3, 6, 7}) {
    const test::cdna5::VopdSlot y{VopdOp::FmaF32, static_cast<uint16_t>(256 + reg), reg, reg, 68};
    execute(make_vopd3_pair(x, y), 0, "v_dual_");
  }
  auto y = legal_y;
  y.src0 = 257;
  // SGPRs and inline constants do not occupy VGPR banks.
  for (uint16_t selector : {0, 128}) {
    x.src0 = selector;
    execute(make_vopd3_pair(x, y), 0, "v_dual_");
  }
}

TEST_P(IsaDiagnosticsTest, Vopd3MovesUseSeparatePortsWithSameBankSources) {
  if (GetParam() != rocjitsu::IsaFamily::Cdna5) {
    GTEST_SKIP();
  }
  // The small FP8 smoke emits MOV v32,v4 :: MOV v18,v24 in VOPD3 form.
  // Both sources use bank 0; Y still uses SRC2, as it does in VOPD.
  const std::array<uint32_t, 3> words{0xcf208104, 0x00000118, 0x12000020};
  execute(words, 0, "v_dual_mov_b32");
}

INSTANTIATE_TEST_SUITE_P(Architectures, IsaDiagnosticsTest,
                         ::testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                           rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4,
                                           rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                           rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                                           rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5));
} // namespace
