// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Calibrated gfx950 (MI350X) floating comparisons: DX10_CLAMP-gated TRAPSTS
// (INVALID + INPUT_DENORM, nonfinite denormal suppression, constant F/TRU,
// VOPC/VOP3 CLAMP/SDWA, CMPX VCC+EXEC commits, and BitExactStrictWithFpStatus mode 3),
// plus packed FP32 bridge TRAPSTS cause publication.

#include "rj_arith/detail/rj_arith_common.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_sdwa_ops.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_packed_f32_exec.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <array>
#include <bit>
#include <gtest/gtest.h>
#include <stdint.h>

namespace rocjitsu {
TEST(Gfx950ComparisonTest, MasksDx10ClampTrapstsAndBitExactStrictWithFpStatus) {
  struct Format {
    int bits;
    uint16_t equal, less, never, always, cmpx_eq, vopc_lt;
    uint64_t one, quiet, signaling, subnormal, inf;
  };
  constexpr Format cdna3_formats[] = {
      {16, cdna3::kVCmpEqF16Vop3, cdna3::kVCmpLtF16Vop3, cdna3::kVCmpFF16Vop3,
       cdna3::kVCmpTruF16Vop3, cdna3::kVCmpxEqF16Vop3, cdna3::kVCmpLtF16Vopc, 0x3c003c00ULL,
       0x7e013c00ULL, 0x7c013c00ULL, 0x00013c00ULL, 0x7c003c00ULL},
      {32, cdna3::kVCmpEqF32Vop3, cdna3::kVCmpLtF32Vop3, cdna3::kVCmpFF32Vop3,
       cdna3::kVCmpTruF32Vop3, cdna3::kVCmpxEqF32Vop3, cdna3::kVCmpLtF32Vopc, 0x3f800000ULL,
       0x7fc00001ULL, 0x7f800001ULL, 0x00000001ULL, 0x7f800000ULL},
      {64, cdna3::kVCmpEqF64Vop3, cdna3::kVCmpLtF64Vop3, cdna3::kVCmpFF64Vop3,
       cdna3::kVCmpTruF64Vop3, cdna3::kVCmpxEqF64Vop3, cdna3::kVCmpLtF64Vopc, 0x3ff0000000000000ULL,
       0x7ff8000000000001ULL, 0x7ff0000000000001ULL, 0x0000000000000001ULL, 0x7ff0000000000000ULL},
  };
  constexpr Format cdna4_formats[] = {
      {16, cdna4::kVCmpEqF16Vop3, cdna4::kVCmpLtF16Vop3, cdna4::kVCmpFF16Vop3,
       cdna4::kVCmpTruF16Vop3, cdna4::kVCmpxEqF16Vop3, cdna4::kVCmpLtF16Vopc, 0x3c003c00ULL,
       0x7e013c00ULL, 0x7c013c00ULL, 0x00013c00ULL, 0x7c003c00ULL},
      {32, cdna4::kVCmpEqF32Vop3, cdna4::kVCmpLtF32Vop3, cdna4::kVCmpFF32Vop3,
       cdna4::kVCmpTruF32Vop3, cdna4::kVCmpxEqF32Vop3, cdna4::kVCmpLtF32Vopc, 0x3f800000ULL,
       0x7fc00001ULL, 0x7f800001ULL, 0x00000001ULL, 0x7f800000ULL},
      {64, cdna4::kVCmpEqF64Vop3, cdna4::kVCmpLtF64Vop3, cdna4::kVCmpFF64Vop3,
       cdna4::kVCmpTruF64Vop3, cdna4::kVCmpxEqF64Vop3, cdna4::kVCmpLtF64Vopc, 0x3ff0000000000000ULL,
       0x7ff8000000000001ULL, 0x7ff0000000000001ULL, 0x0000000000000001ULL, 0x7ff0000000000000ULL},
  };

  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    const auto &formats = arch == rocjitsu::IsaFamily::Cdna3 ? cdna3_formats : cdna4_formats;
    for (auto semantics :
         {amdgpu::ArithmeticSemantics::Loose, amdgpu::ArithmeticSemantics::BitExactBestEffort,
          amdgpu::ArithmeticSemantics::BitExactStrict,
          amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus}) {
      amdgpu::GpuMemory memory("cdna_compare");
      amdgpu::L2Cache l2("cdna_compare");
      amdgpu::ComputeUnitCore::Config config{};
      config.arch = arch;
      config.arithmetic.semantics = semantics;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 104;
      config.vgprs_per_wf = 8;
      auto cu = amdgpu::ComputeUnitCore::create("gfx950_compare", config, &memory, &l2);
      auto decoder = Decoder::create(config.arch);
      ASSERT_NE(cu, nullptr);
      ASSERT_NE(decoder, nullptr);
      auto *wave = cu->dispatch_wf(0, 0, 104, 8, 64);
      ASSERT_NE(wave, nullptr);
      const auto base = wave->vgpr_alloc().base, scalar = wave->sgpr_alloc().base;

      for (const auto &f : formats) {
        SCOPED_TRACE(::testing::Message() << int(arch) << '/' << int(semantics) << '/' << f.bits);
        // Lane 0 and lane 63: sNaN vs 1.0 (lane 63 exercises upper-half Wave64 status accumulation)
        // Lane 1: qNaN vs 1.0
        // Lane 2: subnormal vs 1.0
        // Lane 3: subnormal vs +Inf (nonfinite suppresses INPUT_DENORM on MI300X and MI350X)
        // Lanes 4..62: 1.0 vs 1.0
        for (int lane = 0; lane < 64; ++lane) {
          const uint64_t av = (lane == 0 || lane == 63) ? f.signaling
                              : lane == 1               ? f.quiet
                              : lane <= 3               ? f.subnormal
                                                        : f.one;
          const uint64_t bv = lane == 3 ? f.inf : f.one;
          cu->write_vgpr(base, lane, uint32_t(av));
          cu->write_vgpr(base + 1, lane, uint32_t(av >> 32));
          cu->write_vgpr(base + 2, lane, uint32_t(bv));
          cu->write_vgpr(base + 3, lane, uint32_t(bv >> 32));
        }

        const bool reports_mode =
            semantics == amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus;

        // Modes covering IEEE (0x200), DX10_CLAMP (0x100), and denormal preserve/flush:
        // 0x2f0 (IEEE=1, DX10=0, preserve), 0x200 (IEEE=1, DX10=0, flush),
        // 0x0f0 (IEEE=0, DX10=0, preserve), 0x000 (IEEE=0, DX10=0, flush),
        // 0x1f0 (IEEE=0, DX10=1, preserve), 0x3f0 (IEEE=1, DX10=1, preserve).
        for (uint32_t mode_raw : {0x2f0U, 0x200U, 0x0f0U, 0x000U, 0x1f0U, 0x3f0U}) {
          const bool dx10_clamp = (mode_raw & amdgpu::Wavefront::DX10_CLAMP_BIT) != 0;
          const bool flush_in =
              f.bits == 32 ? ((mode_raw & 0x10U) == 0) : ((mode_raw & 0x40U) == 0);
          for (bool clamp : {false, true}) {
            for (uint16_t opcode : {f.equal, f.less, f.never, f.always, f.cmpx_eq}) {
              for (uint64_t exec_mask :
                   std::array<uint64_t, 7>{~0ULL, 1ULL, 2ULL, 4ULL, 8ULL, 1ULL << 63, 0ULL}) {
                wave->set_mode_raw(mode_raw);
                wave->set_exec(exec_mask);
                wave->set_trapsts(0x100);
                wave->clear_pending_alu_causes();
                wave->set_vcc_raw(~0ULL);
                cu->write_sgpr(scalar, 0xdeadbeef);
                cu->write_sgpr(scalar + 1, 0xa5a5a5a5);

                auto words =
                    arch == rocjitsu::IsaFamily::Cdna3
                        ? cdna3::build_vop3(opcode, {.vdst = 0,
                                                     .op_sel = uint8_t(f.bits == 16 ? 3 : 0),
                                                     .clamp = uint8_t(clamp),
                                                     .src0 = 256,
                                                     .src1 = 258})
                        : cdna4::build_vop3(opcode, {.vdst = 0,
                                                     .op_sel = uint8_t(f.bits == 16 ? 3 : 0),
                                                     .clamp = uint8_t(clamp),
                                                     .src0 = 256,
                                                     .src1 = 258});
                auto instruction = decoder->decode_window(words);
                ASSERT_TRUE(instruction.succeeded()) << opcode;
                ASSERT_TRUE(cu->execute_instruction(instruction.value().get(), *wave).succeeded());

                uint64_t expected = 0;
                if (opcode == f.always) {
                  expected = exec_mask;
                } else if (opcode == f.equal || opcode == f.cmpx_eq) {
                  expected = exec_mask & ~(0xfULL | (1ULL << 63));
                } else if (opcode == f.less) {
                  // Lanes 2 and 3 have subnormal (or +0 when flushed) < 1.0 / +Inf.
                  expected = exec_mask & 0xcULL;
                }
                const uint64_t actual =
                    uint64_t(cu->read_sgpr(scalar)) | (uint64_t(cu->read_sgpr(scalar + 1)) << 32);
                EXPECT_EQ(actual, expected);
                EXPECT_EQ(wave->exec(), opcode == f.cmpx_eq ? expected : exec_mask);
                EXPECT_EQ(wave->vcc(), ~0ULL);

                uint32_t expected_causes = 0;
                if (reports_mode && !dx10_clamp) {
                  if ((exec_mask & (1ULL | (1ULL << 63))) || (clamp && (exec_mask & 2ULL))) {
                    expected_causes |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
                  }
                  if (!flush_in && (exec_mask & 4ULL)) {
                    expected_causes |= RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
                  }
                  // Lane 3 (subnormal vs +Inf) must NOT raise INPUT_DENORM.
                }
                EXPECT_EQ(wave->trapsts(), 0x100U | expected_causes);
                EXPECT_EQ(wave->pending_alu_causes(), expected_causes);
              }
            }
          }
        }

        if (f.bits != 16) {
          const auto e32_words = arch == rocjitsu::IsaFamily::Cdna3
                                     ? cdna3::build_vopc(f.vopc_lt, {.src0 = 256, .vsrc1 = 2})
                                     : cdna4::build_vopc(f.vopc_lt, {.src0 = 256, .vsrc1 = 2});
          auto e32_inst = decoder->decode_window(e32_words);
          ASSERT_TRUE(e32_inst.succeeded());
          for (uint32_t mode_raw : {0x2f0U, 0x3f0U}) {
            const bool dx10_clamp = (mode_raw & amdgpu::Wavefront::DX10_CLAMP_BIT) != 0;
            wave->set_mode_raw(mode_raw);
            wave->set_exec(4ULL);
            wave->set_trapsts(0x80U);
            wave->clear_pending_alu_causes();
            wave->set_vcc_raw(~0ULL);
            ASSERT_TRUE(cu->execute_instruction(e32_inst.value().get(), *wave).succeeded());
            EXPECT_EQ(wave->vcc(), 4ULL);
            const uint32_t want_causes =
                (reports_mode && !dx10_clamp) ? RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM : 0U;
            EXPECT_EQ(wave->trapsts(), 0x80U | want_causes);
            EXPECT_EQ(wave->pending_alu_causes(), want_causes);
          }
        }

        if (f.bits != 64) {
          std::array<uint32_t, 2> words{};
          if (arch == rocjitsu::IsaFamily::Cdna3) {
            cdna3::VopcVopSdwaSdstEncMachineInst raw{};
            raw.src0 = amdgpu::SRC_SDWA;
            raw.vsrc1 = 2;
            raw.op = f.vopc_lt;
            raw.encoding = cdna3::encoding::kVopc >> 2;
            raw.vsrc0 = 0;
            raw.sdst = 4;
            raw.sd = 1;
            raw.src0_sel = f.bits == 16 ? amdgpu::sdwa::WORD_1 : amdgpu::sdwa::DWORD;
            raw.src0_abs = 1;
            raw.src1_sel = f.bits == 16 ? amdgpu::sdwa::WORD_1 : amdgpu::sdwa::DWORD;
            words = std::bit_cast<std::array<uint32_t, 2>>(raw);
          } else {
            cdna4::VopcVopSdwaSdstEncMachineInst raw{};
            raw.src0 = amdgpu::SRC_SDWA;
            raw.vsrc1 = 2;
            raw.op = f.vopc_lt;
            raw.encoding = cdna4::encoding::kVopc >> 2;
            raw.vsrc0 = 0;
            raw.sdst = 4;
            raw.sd = 1;
            raw.src0_sel = f.bits == 16 ? amdgpu::sdwa::WORD_1 : amdgpu::sdwa::DWORD;
            raw.src0_abs = 1;
            raw.src1_sel = f.bits == 16 ? amdgpu::sdwa::WORD_1 : amdgpu::sdwa::DWORD;
            words = std::bit_cast<std::array<uint32_t, 2>>(raw);
          }
          auto instruction = decoder->decode_window(words);
          ASSERT_TRUE(instruction.succeeded());
          for (uint32_t mode_raw : {0x3f0U, 0x1f0U, 0x2f0U, 0x0f0U, 0x000U}) {
            const bool dx10_clamp = (mode_raw & amdgpu::Wavefront::DX10_CLAMP_BIT) != 0;
            const bool flush_in =
                f.bits == 32 ? ((mode_raw & 0x10U) == 0) : ((mode_raw & 0x40U) == 0);
            wave->set_mode_raw(mode_raw);
            wave->set_exec(0xfULL);
            wave->set_trapsts(0x80U);
            wave->clear_pending_alu_causes();
            wave->set_vcc_raw(0x123456789abcdef0ULL);
            ASSERT_TRUE(cu->execute_instruction(instruction.value().get(), *wave).succeeded());
            const uint64_t actual =
                uint64_t(cu->read_sgpr(scalar + 4)) | (uint64_t(cu->read_sgpr(scalar + 5)) << 32);
            EXPECT_EQ(actual, 0xcULL);
            EXPECT_EQ(wave->vcc(), 0x123456789abcdef0ULL);
            uint32_t expected_causes = 0;
            if (reports_mode && !dx10_clamp) {
              expected_causes |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
              if (!flush_in) {
                expected_causes |= RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
              }
            }
            EXPECT_EQ(wave->trapsts(), 0x80U | expected_causes);
            EXPECT_EQ(wave->pending_alu_causes(), expected_causes);
          }
        }
      }
      wave->halt();
    }
  }
}

TEST(Gfx950ComparisonTest, PackedF32BridgeCommitsCausesAndRejectsCleanly) {
  amdgpu::GpuMemory memory("packed_f32_trapsts");
  amdgpu::L2Cache l2("packed_f32_trapsts");
  amdgpu::ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Cdna4;
  config.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 104;
  config.vgprs_per_wf = 8;
  auto cu = amdgpu::ComputeUnitCore::create("packed_f32_trapsts", config, &memory, &l2);
  auto decoder = Decoder::create(config.arch);
  ASSERT_NE(cu, nullptr);
  ASSERT_NE(decoder, nullptr);
  auto *wave = cu->dispatch_wf(0, 0, 104, 8, 64);
  ASSERT_NE(wave, nullptr);

  auto decoded = decoder->decode_window(
      cdna4::build_vop3p(cdna4::kVPkAddF32Vop3p, {.vdst = 4, .src0 = 256, .src1 = 258}));
  ASSERT_TRUE(decoded.succeeded());
  auto &inst = *decoded.value();
  ASSERT_EQ(inst.num_dst_operands(), decltype(inst.num_dst_operands()){1});
  ASSERT_GE(inst.num_src_operands(), decltype(inst.num_src_operands()){2});

  // Supplying a reporting callback verifies non-null causes pointer and TRAPSTS publication.
  wave->set_exec(1ULL);
  wave->set_trapsts(0x40U);
  wave->clear_pending_alu_causes();
  auto reporting_binary64 =
      +[](uint64_t, uint64_t mask, uint64_t, uint32_t *const *d, const uint32_t *const *,
          const uint32_t *const *, uint32_t *causes) -> int {
    if (!causes) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    if (mask & 1ULL) {
      d[0][0] = 0x3f800000U;
      d[1][0] = 0x40000000U;
      *causes |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
    }
    return RJ_INTERNAL_ARITH_SUCCESS;
  };
  amdgpu::arith::execute_packed_binary32(*wave, nullptr, reporting_binary64,
                                         wave->cu().arithmetic_flags(), 0, *inst.dst_operand(0),
                                         *inst.src_operand(0), *inst.src_operand(1), true);
  ASSERT_FALSE(wave->instruction_execution_failed());
  EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 4, 0), 0x3f800000U);
  EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 5, 0), 0x40000000U);
  const uint32_t expected_causes =
      RJ_INTERNAL_ARITH_EXCEPTION_INVALID | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
  EXPECT_EQ(wave->trapsts(), 0x40U | expected_causes);
  EXPECT_EQ(wave->pending_alu_causes(), expected_causes);

  // An error-returning callback rejects cleanly without altering TRAPSTS or pending causes.
  wave->set_trapsts(0x40U);
  wave->clear_pending_alu_causes();
  auto rejecting_binary64 =
      +[](uint64_t, uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *,
          const uint32_t *const *,
          uint32_t *) -> int { return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS; };
  amdgpu::arith::execute_packed_binary32(*wave, nullptr, rejecting_binary64,
                                         wave->cu().arithmetic_flags(), 0, *inst.dst_operand(0),
                                         *inst.src_operand(0), *inst.src_operand(1), true);
  EXPECT_TRUE(wave->instruction_execution_failed());
  EXPECT_EQ(wave->trapsts(), 0x40U);
  EXPECT_EQ(wave->pending_alu_causes(), 0U);

  // Decoded gfx950 V_PK_ADD_F32 now succeeds in BitExactStrictWithFpStatus and commits TRAPSTS.
  auto pk_decoded = decoder->decode_window(cdna4::build_vop3p(
      cdna4::kVPkAddF32Vop3p, {.vdst = 4, .src0 = 256, .src1 = 258, .op_sel_hi = 3}));
  ASSERT_TRUE(pk_decoded.succeeded());
  wave->clear_instruction_execution_error();
  wave->set_mode_raw(0x2f0U);
  wave->set_trapsts(0x40U);
  wave->clear_pending_alu_causes();
  cu->write_vgpr(wave->vgpr_alloc().base + 0, 0, 0x3f7fffffU);
  cu->write_vgpr(wave->vgpr_alloc().base + 1, 0, 0x7f800001U);
  cu->write_vgpr(wave->vgpr_alloc().base + 2, 0, 0x00800000U);
  cu->write_vgpr(wave->vgpr_alloc().base + 3, 0, 0x3f800000U);
  ASSERT_TRUE(cu->execute_instruction(pk_decoded.value().get(), *wave).succeeded());
  EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 4, 0), 0x3f7fffffU);
  EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 5, 0), 0x7fc00001U);
  EXPECT_EQ(wave->trapsts(), 0x40U | expected_causes);
  EXPECT_EQ(wave->pending_alu_causes(), expected_causes);
  wave->halt();
}
} // namespace rocjitsu
