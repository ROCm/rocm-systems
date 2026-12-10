// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A VOP3 CMPX with an explicit scalar destination updates EXEC and preserves VCC.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/rj_code.h"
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

// VOP3 ([31:26]=0x34): word0 = vdst[7:0] | abs[10:8] | clamp[15] | op[25:16] |
// enc[31:26]; word1 = src0[8:0] | src1[17:9] | omod[28:27] | neg[31:29]. The
// compare result is a single bit, so omod/clamp are irrelevant and stay zero.
constexpr void vop3_cmp_encode(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t src1,
                               uint32_t abs, uint32_t neg, uint32_t words[2]) {
  words[0] = (vdst & 0xFF) | ((abs & 0x7) << 8) | ((op & 0x3FF) << 16) | (0x34u << 26);
  words[1] = (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) | ((neg & 0x7) << 29);
}

// Mixed f32 inputs covering every IEEE class plus equality / ordering /
// signed-zero edge pairs. f32 compares produce a single bit, so NaN payloads
// don't propagate — pairing a value with itself, with its negative, and with
// neighbouring normals fires every relation. The abs/neg modifiers act on the
// sign bit, so include both polarities of every value.
const std::array<uint32_t, 14> kF32 = {{
    0x00000000u, // +0
    0x80000000u, // -0
    0x3F800000u, // +1
    0xBF800000u, // -1
    0x40490FDBu, // +pi
    0xC0490FDBu, // -pi
    0x7F800000u, // +Inf
    0xFF800000u, // -Inf
    0x7FC00000u, // +qNaN
    0xFFA00000u, // -sNaN
    0x00000001u, // +denormal
    0x80000001u, // -denormal
    0x7F7FFFFFu, // +max
    0xFF7FFFFFu, // -max
}};

struct Fixture {
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;

  Fixture() : gpu_mem("vopc_vop3_fp32_mem"), l2("vopc_vop3_fp32_l2") {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna4;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_vopc_vop3_fp32", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
    wf = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  }

  void seed_inputs(uint32_t rot, uint64_t exec, uint64_t vcc_in) {
    uint32_t vb = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      cu->write_vgpr(vb + 0, lane, kF32[lane % kF32.size()]);
      cu->write_vgpr(vb + 1, lane, kF32[(lane + rot) % kF32.size()]);
    }
    wf->set_exec(exec);
    wf->set_vcc(vcc_in);
  }

  uint64_t run(Instruction *inst, uint32_t rot, uint64_t exec, uint64_t vcc_in) {
    seed_inputs(rot, exec, vcc_in);
    EXPECT_TRUE(cu->execute_instruction(inst, *wf).succeeded());
    return wf->vcc();
  }
};

TEST(VopcVop3Fp32Decoded, ScalarCmpxClassWritesExplicitSgprPairAndExec) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  ASSERT_NE(fx.decoder, nullptr);
  // v_cmpx_class_f32_e64 s[4:5], v0, v1
  uint32_t words[2];
  vop3_cmp_encode(17, 4, 256, 257, 0, 0, words);
  std::unique_ptr<Instruction> inst(decode_valid(*fx.decoder, words));
  ASSERT_NE(inst, nullptr);
  ASSERT_EQ(inst->mnemonic(), "v_cmpx_class_f32");
  constexpr uint64_t vcc = 0x12345678abcdef01ULL;
  constexpr uint64_t matching_lanes = (uint64_t{1} << 32) | 1u;
  fx.wf->set_vcc_raw(vcc);
  fx.wf->set_exec(matching_lanes | 2u);
  const auto vb = fx.wf->vgpr_alloc().base;
  const auto sb = fx.wf->sgpr_alloc().base;
  fx.cu->write_sgpr(sb + 4, 0xffffffffu);
  fx.cu->write_sgpr(sb + 5, 0xffffffffu);
  for (uint32_t lane : {0u, 1u, 32u}) {
    fx.cu->write_vgpr(vb, lane, lane == 1 ? 0u : 0x3f800000u);
    fx.cu->write_vgpr(vb + 1, lane, 0x100u); // positive normal
  }
  ASSERT_TRUE(fx.cu->execute_instruction(inst.get(), *fx.wf).succeeded());
  EXPECT_EQ(fx.cu->read_sgpr(sb + 4), 1u);
  EXPECT_EQ(fx.cu->read_sgpr(sb + 5), 1u);
  EXPECT_EQ(fx.wf->exec(), matching_lanes);
  EXPECT_EQ(fx.wf->vcc(), vcc);
}

} // namespace
