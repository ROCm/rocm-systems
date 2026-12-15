// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// RDNA3 signed, unsigned and normalized packing opcodes select different conversion rules.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/execute_shared.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>

namespace {
using namespace rocjitsu;

constexpr uint32_t WF_SIZE = 32; // RDNA3 wave32
constexpr uint32_t SGPRS_PER_WF = 106;
constexpr uint32_t VGPRS_PER_WF = 256;
constexpr uint32_t kDstVgpr = 4;
constexpr uint32_t DST_SENTINEL = 0xCDCDCDCDu;

// RDNA3 VOP3 opcodes (from rdna3/test_encodings.h: 0xD7060000 / 0xD7070000).
constexpr uint32_t kOpCvtPkI16F32 = 774;
constexpr uint32_t kOpCvtPkU16F32 = 775;
// Normalized i16 pack (rdna3/test_encodings.h: 0xD7210000).
constexpr uint32_t kOpCvtPkNormI16F32 = 801; // 0xD7210000 >> 16 & 0x3FF

// RDNA3 VOP3 (encoding[31:26]=0x35). word0 = vdst[7:0] | op[25:16] | enc[31:26];
// word1 = src0[8:0] | src1[17:9] | src2[26:18]. No modifiers used here.
constexpr void rdna3_vop3_encode(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t src1,
                                 uint32_t words[2]) {
  words[0] = (vdst & 0xFF) | ((op & 0x3FF) << 16) | (0x35u << 26);
  words[1] = (src0 & 0x1FF) | ((src1 & 0x1FF) << 9);
}

const std::array<float, 16> kInputs = {{
    0.0f,
    1.0f,
    100.5f,
    40000.0f,
    70000.0f,
    -5.0f,
    -40000.0f,
    32767.0f,
    32768.0f,
    65535.0f,
    65536.0f,
    12345.75f,
    255.5f,
    1000.0f,
    -1.0f,
    std::numeric_limits<float>::quiet_NaN(),
}};

struct Fixture {
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;

  Fixture() : gpu_mem("cvt_pk_f32_mem"), l2("cvt_pk_f32_l2") {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Rdna3;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_cvt_pk_f32", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3);
    wf = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  }

  float f0_for(uint32_t lane) const { return kInputs[lane % kInputs.size()]; }
  float f1_for(uint32_t lane) const { return kInputs[(lane + 7) % kInputs.size()]; }

  void seed(uint64_t exec) {
    uint32_t vb = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      cu->write_vgpr(vb + 0, lane, std::bit_cast<uint32_t>(f0_for(lane)));
      cu->write_vgpr(vb + 1, lane, std::bit_cast<uint32_t>(f1_for(lane)));
      cu->write_vgpr(vb + kDstVgpr, lane, DST_SENTINEL);
    }
    wf->set_exec(exec);
  }

  std::array<uint32_t, WF_SIZE> run(Instruction *inst, uint64_t exec) {
    seed(exec);
    EXPECT_TRUE(cu->execute_instruction(inst, *wf).succeeded());
    std::array<uint32_t, WF_SIZE> out{};
    uint32_t vb = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      out[lane] = cu->read_vgpr(vb + kDstVgpr, lane);
    }
    return out;
  }
};

TEST(Vop3CvtPkF32RdnaCorrectness, BugMarker_40000) {
  Fixture fx;
  ASSERT_NE(fx.cu, nullptr);
  uint32_t vb = fx.wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
    fx.cu->write_vgpr(vb + 0, lane, std::bit_cast<uint32_t>(40000.0f));
    fx.cu->write_vgpr(vb + 1, lane, std::bit_cast<uint32_t>(40000.0f));
    fx.cu->write_vgpr(vb + kDstVgpr, lane, DST_SENTINEL);
  }
  fx.wf->set_exec(0xFFFFFFFFULL);

  auto exec_op = [&](uint32_t opcode) -> uint32_t {
    uint32_t words[4] = {0u, 0u, 0u, 0u};
    rdna3_vop3_encode(opcode, kDstVgpr, 256, 257, words);
    Instruction *inst = decode_valid(*fx.decoder, words);
    EXPECT_NE(inst, nullptr);
    EXPECT_TRUE(fx.cu->execute_instruction(inst, *fx.wf).succeeded());
    uint32_t r = fx.cu->read_vgpr(vb + kDstVgpr, 0);
    delete inst;
    return r;
  };

  // u16: 40000 in both halves -> 0x9C40_9C40.
  EXPECT_EQ(exec_op(kOpCvtPkU16F32), 0x9C409C40u) << ": u16 must clamp to [0, 65535]";
  // i16: 40000 saturates to 32767 (0x7FFF) in both halves -> 0x7FFF_7FFF.
  EXPECT_EQ(exec_op(kOpCvtPkI16F32), 0x7FFF7FFFu) << ": i16 must clamp to [-32768, 32767]";
}

TEST(Vop3CvtPkF32RdnaCorrectness, NormI16_SignedMarker) {
  Fixture fx;
  ASSERT_NE(fx.cu, nullptr);
  uint32_t vb = fx.wf->vgpr_alloc().base;
  // lane 0: (+1.0, +1.0) -> both halves 0x7FFF; lane 1: (-1.0, -1.0) -> 0x8001.
  fx.cu->write_vgpr(vb + 0, 0, std::bit_cast<uint32_t>(1.0f));
  fx.cu->write_vgpr(vb + 1, 0, std::bit_cast<uint32_t>(1.0f));
  fx.cu->write_vgpr(vb + 0, 1, std::bit_cast<uint32_t>(-1.0f));
  fx.cu->write_vgpr(vb + 1, 1, std::bit_cast<uint32_t>(-1.0f));
  fx.cu->write_vgpr(vb + kDstVgpr, 0, DST_SENTINEL);
  fx.cu->write_vgpr(vb + kDstVgpr, 1, DST_SENTINEL);
  fx.wf->set_exec(0x3ULL);

  uint32_t words[4] = {0u, 0u, 0u, 0u};
  rdna3_vop3_encode(kOpCvtPkNormI16F32, kDstVgpr, 256, 257, words);
  Instruction *inst = decode_valid(*fx.decoder, words);
  ASSERT_NE(inst, nullptr);
  EXPECT_TRUE(fx.cu->execute_instruction(inst, *fx.wf).succeeded());
  const uint32_t lane0 = fx.cu->read_vgpr(vb + kDstVgpr, 0);
  const uint32_t lane1 = fx.cu->read_vgpr(vb + kDstVgpr, 1);
  delete inst;

  EXPECT_EQ(lane0, 0x7FFF7FFFu) << ": +1.0 must normalize to signed i16 max";
  EXPECT_EQ(lane1, 0x80018001u) << ": -1.0 must normalize to signed -32767";
}

TEST(Vop3CvtPkCdna3Mode3, ZeroTrapstsPackedConversionsSucceedInMode3) {
  amdgpu::GpuMemory gpu_mem("cvt_pk_cdna3_mode3_mem");
  amdgpu::L2Cache l2("cvt_pk_cdna3_mode3_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 102;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  cfg.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(
      rocjitsu::test::initialize_compute_unit(cu, "cu_cvt_pk_cdna3_mode3", cfg, &gpu_mem, &l2));
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);
  wf->set_mode_raw(0x0f0u); // DX10_CLAMP=0, IEEE=0, denorms preserved.
  const uint32_t vb = wf->vgpr_alloc().base;

  auto run_vop3 = [&](uint32_t op, uint32_t src0_val, uint32_t src1_val, uint32_t src2_val,
                      bool has_src2, uint32_t init_trapsts, uint32_t clamp = 0, uint32_t omod = 0) {
    cu->write_vgpr(vb + 0, 0, src0_val);
    cu->write_vgpr(vb + 1, 0, src1_val);
    cu->write_vgpr(vb + 2, 0, src2_val);
    cu->write_vgpr(vb + kDstVgpr, 0, has_src2 ? DST_SENTINEL : src2_val);
    wf->set_trapsts(init_trapsts);
    const uint32_t words[2] = {kDstVgpr | (clamp << 15) | (op << 16) | (0x34u << 26),
                               256u | (257u << 9) | ((has_src2 ? 258u : 0u) << 18) |
                                   ((omod & 0x3u) << 27)};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    EXPECT_NE(inst, nullptr);
    return cu->execute_instruction(inst.get(), *wf).succeeded();
  };

  for (uint32_t init_trapsts : {0u, 0x55u}) {
    SCOPED_TRACE(init_trapsts);
    wf->set_mode_raw(0x0f0u); // DX10_CLAMP=0, IEEE=0, denorms preserved.

    // V_CVT_PKRTZ_F16_F32: plain, clamp, and mul:2 succeed in mode 3; unmeasured mul:4 rejects.
    ASSERT_TRUE(run_vop3(cdna3::kVCvtPkrtzF16F32Vop3, 0x3f800000u, 0xc0000000u, DST_SENTINEL, false,
                         init_trapsts));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0xc0003c00u);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    ASSERT_TRUE(run_vop3(cdna3::kVCvtPkrtzF16F32Vop3, 0x3f800000u, 0xc0000000u, DST_SENTINEL, false,
                         init_trapsts, /*clamp=*/1));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0xc0003c00u);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    ASSERT_TRUE(run_vop3(cdna3::kVCvtPkrtzF16F32Vop3, 0x3f800000u, 0xc0000000u, DST_SENTINEL, false,
                         init_trapsts, /*clamp=*/0, /*omod=*/1));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0xc0003c00u);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    EXPECT_FALSE(run_vop3(cdna3::kVCvtPkrtzF16F32Vop3, 0x3f800000u, 0xc0000000u, DST_SENTINEL,
                          false, init_trapsts, /*clamp=*/0, /*omod=*/2));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), DST_SENTINEL);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    // V_CVT_PK_U8_F32: 1.5f at byte 1 into src2=0x11223344 (with vdst seeded to DST_SENTINEL) ->
    // 0x11220244; unmeasured VOP3 CLAMP rejects mode 3.
    ASSERT_TRUE(
        run_vop3(cdna3::kVCvtPkU8F32Vop3, 0x3fc00000u, 1u, 0x11223344u, true, init_trapsts));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0x11220244u);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    EXPECT_FALSE(run_vop3(cdna3::kVCvtPkU8F32Vop3, 0x3fc00000u, 1u, 0x11223344u, true, init_trapsts,
                          /*clamp=*/1));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), DST_SENTINEL);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    // V_CVT_PKACCUM_U8_F32: honors guest FP32 rounding and input-denormal flushing in mode 3;
    // VOP3 CLAMP rejects mode 3.
    ASSERT_TRUE(
        run_vop3(cdna3::kVCvtPkaccumU8F32Vop3, 0x3fc00000u, 1u, 0x11223344u, false, init_trapsts));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0x11220244u);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    wf->set_mode_raw(0x0f3u); // RTZ rounds 1.5f down to byte 1.
    ASSERT_TRUE(
        run_vop3(cdna3::kVCvtPkaccumU8F32Vop3, 0x3fc00000u, 1u, 0x11223344u, false, init_trapsts));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0x11220144u);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    wf->set_mode_raw(0x0f1u); // RTP with FP32 input denorms preserved rounds +2^-149 up to byte 1.
    ASSERT_TRUE(
        run_vop3(cdna3::kVCvtPkaccumU8F32Vop3, 0x00000001u, 1u, 0x11223344u, false, init_trapsts));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0x11220144u);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    wf->set_mode_raw(0x0e1u); // RTP with FP32 input denorms flushed packs byte 0.
    ASSERT_TRUE(
        run_vop3(cdna3::kVCvtPkaccumU8F32Vop3, 0x00000001u, 1u, 0x11223344u, false, init_trapsts));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0x11220044u);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    wf->set_mode_raw(0x0f0u);
    EXPECT_FALSE(run_vop3(cdna3::kVCvtPkaccumU8F32Vop3, 0x3fc00000u, 1u, 0x11223344u, false,
                          init_trapsts, /*clamp=*/1));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0x11223344u);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    // V_CVT_PKNORM_{I16,U16}_{F32,F16}: unmodified forms succeed in mode 3; unmeasured CLAMP
    // rejects mode 3.
    ASSERT_TRUE(run_vop3(cdna3::kVCvtPknormI16F32Vop3, 0x3f800000u, 0xbf800000u, DST_SENTINEL,
                         false, init_trapsts));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0x80017fffu);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    EXPECT_FALSE(run_vop3(cdna3::kVCvtPknormI16F32Vop3, 0x3f800000u, 0xbf800000u, DST_SENTINEL,
                          false, init_trapsts, /*clamp=*/1));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), DST_SENTINEL);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    ASSERT_TRUE(run_vop3(cdna3::kVCvtPknormU16F32Vop3, 0x3f800000u, 0xbf800000u, DST_SENTINEL,
                         false, init_trapsts));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0x0000ffffu);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    ASSERT_TRUE(run_vop3(cdna3::kVCvtPknormI16F16Vop3, 0x3c00u, 0xbc00u, DST_SENTINEL, false,
                         init_trapsts));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0x80017fffu);
    EXPECT_EQ(wf->trapsts(), init_trapsts);

    ASSERT_TRUE(run_vop3(cdna3::kVCvtPknormU16F16Vop3, 0x3c00u, 0xbc00u, DST_SENTINEL, false,
                         init_trapsts));
    EXPECT_EQ(cu->read_vgpr(vb + kDstVgpr, 0), 0x0000ffffu);
    EXPECT_EQ(wf->trapsts(), init_trapsts);
  }
  wf->halt();
}
} // namespace
