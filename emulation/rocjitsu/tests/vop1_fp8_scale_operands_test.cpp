// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Decoded FP8 conversions accept equivalent immediate and register scale operands.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/execute_shared.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <string>

namespace {
using namespace rocjitsu;

constexpr uint32_t WF_SIZE = 64;
constexpr uint32_t SGPRS_PER_WF = 106;
constexpr uint32_t VGPRS_PER_WF = 256;
constexpr uint32_t DST_SENTINEL = 0xCAFEF00Du;
constexpr uint32_t kDstVgpr = 2;

// CDNA4 VOP3 ([31:26]=0x34): word0 = vdst[7:0] | op[25:16] | (0x34<<26);
// word1 = src0[8:0]. Unary, no modifiers exercised (the f8 cvt bodies read none).
void vop3_encode(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t words[2]) {
  words[0] = (vdst & 0xFF) | ((op & 0x3FF) << 16) | (0x34u << 26);
  words[1] = (src0 & 0x1FF);
}

struct Fixture {
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;

  Fixture() : gpu_mem("vop1_f8_mem"), l2("vop1_f8_l2") {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna4;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_vop1_f8", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
    wf = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  }

  // Lane k holds the byte (block * 64 + k) in the low 8 bits, plus high-bit
  // noise so the body's low-byte masking is exercised too.
  void seed_inputs(uint32_t block, uint64_t exec) {
    uint32_t vbase = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      uint32_t byte = (block * WF_SIZE + lane) & 0xFFu;
      uint32_t s0 = byte | 0xABCD'00u; // upper bytes must be ignored by the op
      cu->write_vgpr(vbase + 0, lane, s0);
      cu->write_vgpr(vbase + kDstVgpr, lane, DST_SENTINEL);
    }
    wf->set_exec(exec);
  }

  std::array<uint32_t, WF_SIZE> run(Instruction *inst, uint32_t block, uint64_t exec) {
    seed_inputs(block, exec);
    EXPECT_TRUE(cu->execute_instruction(inst, *wf).succeeded());
    std::array<uint32_t, WF_SIZE> out{};
    uint32_t vbase = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      out[lane] = cu->read_vgpr(vbase + kDstVgpr, lane);
    }
    return out;
  }
};

TEST(Cdna4CvtScaleTest, PackingWithUnitScaleMatchesRegisterScale) {
  Fixture fx;
  ASSERT_TRUE(fx.wf);
  const auto base = fx.wf->vgpr_alloc().base;
  const std::array<uint32_t, 16> inputs{0,          0x80000000, 1,          0x807fffff,
                                        0x00800000, 0x3f880000, 0xbf980000, 0x3a800000,
                                        0x43e00000, 0x47700000, 0x7f7fffff, 0x7f800000,
                                        0xff800000, 0x7f800001, 0xffc12345, 0x3b400000};
  for (const auto op : {cdna4::kVCvtScalef32PkFp8F32Vop3, cdna4::kVCvtScalef32PkBf8F32Vop3}) {
    for (unsigned high : {0u, 1u}) {
      uint32_t words[4]{};
      vop3_encode(op, 0, 256, words);
      words[0] |= high << 14;
      words[1] |= (257u << 9) | (242u << 18);
      std::unique_ptr<Instruction> fast(decode_valid(*fx.decoder, words));
      words[0] |= 4u;
      words[1] = 256u | (257u << 9) | (258u << 18);
      std::unique_ptr<Instruction> reference(decode_valid(*fx.decoder, words));
      ASSERT_TRUE(fast && reference);
      for (unsigned mode = 0; mode < 8; ++mode) {
        fx.wf->set_mode_raw(((mode & 3u) << 4) | ((mode & 4u) ? fx.wf->FP16_OVFL_BIT : 0u));
        fx.wf->set_exec(0x5555555555555555ULL);
        for (unsigned lane = 0; lane < WF_SIZE; ++lane) {
          const auto x = inputs[(lane / 2) % inputs.size()];
          fx.cu->write_vgpr(base, lane, x);
          fx.cu->write_vgpr(base + 4, lane, x);
          fx.cu->write_vgpr(base + 1, lane, inputs[(lane / 2 + 7) % inputs.size()]);
          fx.cu->write_vgpr(base + 2, lane, 0x3f800000u);
        }
        ASSERT_TRUE(fx.cu->execute_instruction(reference.get(), *fx.wf).succeeded());
        ASSERT_TRUE(fx.cu->execute_instruction(fast.get(), *fx.wf).succeeded());
        for (unsigned lane = 0; lane < WF_SIZE; ++lane) {
          EXPECT_EQ(fx.cu->read_vgpr(base, lane), fx.cu->read_vgpr(base + 4, lane)) << lane;
        }
      }
    }
  }
}

TEST(Cdna4CvtScaleTest, PackedInlineUnitScaleMatchesRegisterScaleForEveryByte) {
  Fixture fx;
  ASSERT_TRUE(fx.wf);
  const auto base = fx.wf->vgpr_alloc().base;
  for (const auto op : {cdna4::kVCvtScalef32PkF32Fp8Vop3, cdna4::kVCvtScalef32PkF32Bf8Vop3}) {
    for (unsigned high : {0u, 1u}) {
      uint32_t words[4]{};
      vop3_encode(op, 2, 256, words);
      words[0] |= high << 11;
      words[1] |= 242u << 9; // Inline 1.0.
      std::unique_ptr<Instruction> fast(decode_valid(*fx.decoder, words));
      words[0] = (words[0] & ~0xFFu) | 4u;
      words[1] = 256u | (257u << 9); // v1 holds the same E8M0 scale.
      std::unique_ptr<Instruction> reference(decode_valid(*fx.decoder, words));
      ASSERT_TRUE(fast && reference);
      for (uint32_t block = 0; block < 4; ++block) {
        for (auto mask : {UINT64_MAX, uint64_t{0x5a5a5a5a5a5a5a5a}}) {
          fx.wf->set_exec(mask);
          for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
            const uint32_t byte = block * WF_SIZE + lane;
            const auto packed = (byte * 0x01010101u) ^ 0xAA55FF00u;
            fx.cu->write_vgpr(base, lane, packed);
            fx.cu->write_vgpr(base + 1, lane, 0x3f800000u);
            for (unsigned reg = 2; reg <= 5; ++reg) {
              fx.cu->write_vgpr(base + reg, lane, DST_SENTINEL);
            }
          }
          ASSERT_TRUE(fx.cu->execute_instruction(fast.get(), *fx.wf).succeeded());
          ASSERT_TRUE(fx.cu->execute_instruction(reference.get(), *fx.wf).succeeded());
          for (unsigned word = 0; word < 2; ++word) {
            for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
              EXPECT_EQ(fx.cu->read_vgpr(base + 2 + word, lane),
                        (mask >> lane & 1) ? fx.cu->read_vgpr(base + 4 + word, lane)
                                           : DST_SENTINEL);
            }
          }
        }
      }
    }
  }
}

TEST(CdnaFp8WidenSdwaModifiersTest, AppliesGatedOmodClampAndRejectsSourceModifiersInStrictModes) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    const bool cdna3_target = arch == rocjitsu::IsaFamily::Cdna3;
    amdgpu::GpuMemory mem("fp8_sdwa_mod_mem");
    amdgpu::L2Cache l2("fp8_sdwa_mod_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = cdna3_target ? 102 : 106;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    cfg.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "cu_fp8_sdwa_mod", cfg, &mem, &l2));
    auto decoder = Decoder::create(arch);
    auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1ULL);
    const uint32_t vb = wf->vgpr_alloc().base;

    const uint16_t fp8_op = cdna3_target ? cdna3::kVCvtF32Fp8Vop1 : cdna4::kVCvtF32Fp8Vop1;
    const uint16_t bf8_op = cdna3_target ? cdna3::kVCvtF32Bf8Vop1 : cdna4::kVCvtF32Bf8Vop1;
    auto run_sdwa = [&](uint16_t op, uint32_t src_val, uint32_t mode_raw, uint32_t src0_sel,
                        uint32_t omod, uint32_t clamp, uint32_t src0_mods = 0) {
      cu->write_vgpr(vb + 0, 0, src_val);
      cu->write_vgpr(vb + 2, 0, DST_SENTINEL);
      wf->set_mode_raw(mode_raw);
      wf->set_trapsts(0x55u);
      const uint32_t words[2] = {0x7e0000f9u | (2u << 17) | (uint32_t{op} << 9),
                                 0u | (6u << 8) | (clamp << 13) | (omod << 14) | (src0_sel << 16) |
                                     (src0_mods << 19)};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
      EXPECT_NE(inst, nullptr);
      return cu->execute_instruction(inst.get(), *wf).succeeded();
    };

    // Byte 2 holds +2.0: 0x48 in FNUZ FP8 (cdna3), 0x40 in OCP FP8 (cdna4).
    const uint32_t plus_two_word = (cdna3_target ? 0x48u : 0x40u) << 16;
    if (cdna3_target) {
      // CDNA3 section 7.2 ignores SDWA destination modifiers (OMOD and CLAMP) on FP8/BF8 widening.
      ASSERT_TRUE(
          run_sdwa(fp8_op, plus_two_word, 0x000u, /*BYTE_2=*/2u, /*mul:2=*/1u, /*clamp=*/0u));
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x40000000u);
      EXPECT_EQ(wf->trapsts(), 0x55u);
      ASSERT_TRUE(
          run_sdwa(fp8_op, plus_two_word, 0x2f0u, /*BYTE_2=*/2u, /*mul:2=*/1u, /*clamp=*/1u));
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x40000000u);
      EXPECT_EQ(wf->trapsts(), 0x55u);
    } else {
      // MODE=0x000 (!IEEE, output denorms flushed): OMOD mul:2 scales 2.0 -> 4.0 (0x40800000).
      ASSERT_TRUE(
          run_sdwa(fp8_op, plus_two_word, 0x000u, /*BYTE_2=*/2u, /*mul:2=*/1u, /*clamp=*/0u));
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x40800000u);
      EXPECT_EQ(wf->trapsts(), 0x55u);
      // MODE=0x0f0 or 0x200: OMOD is gated off, keeping 2.0 (0x40000000); CLAMP clamps 2.0 -> 1.0.
      ASSERT_TRUE(run_sdwa(fp8_op, plus_two_word, 0x0f0u, 2u, 1u, 0u));
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x40000000u);
      ASSERT_TRUE(run_sdwa(fp8_op, plus_two_word, 0x2f0u, 2u, 1u, /*clamp=*/1u));
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x3f800000u);

      // OCP BF8 -0.0 (0x80) on cdna4: active OMOD flushes -0.0 -> +0.0; gated OMOD preserves -0.0.
      ASSERT_TRUE(run_sdwa(bf8_op, 0x80u, 0x000u, /*BYTE_0=*/0u, /*div:2=*/3u, 0u));
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x00000000u);
      ASSERT_TRUE(run_sdwa(bf8_op, 0x80u, 0x200u, 0u, 3u, 0u));
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x80000000u);

      // OCP FP8 NaN (0x7f): CLAMP maps NaN -> +0.0 iff DX10_CLAMP=1.
      ASSERT_TRUE(run_sdwa(fp8_op, 0x7fu, 0x3f0u, 0u, 0u, /*clamp=*/1u));
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x00000000u);
      ASSERT_TRUE(run_sdwa(fp8_op, 0x7fu, 0x2f0u, 0u, 0u, /*clamp=*/1u));
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0xffc00000u);
    }

    // Raw uncaptured SDWA source modifier bits (sext/neg/abs) reject strict mode without writes.
    EXPECT_FALSE(run_sdwa(fp8_op, plus_two_word, 0x000u, 2u, 0u, 0u, /*src0_neg=*/2u));
    EXPECT_EQ(cu->read_vgpr(vb + 2, 0), DST_SENTINEL);
    EXPECT_EQ(wf->trapsts(), 0x55u);
    wf->halt();
  }
}

} // namespace
