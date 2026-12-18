// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Packed integer operations apply sign modifiers to the selected source halves.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/rj_code.h"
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
constexpr uint32_t kDstVgpr = 6;
constexpr uint32_t DST_SENTINEL = 0xCDCDCDCDu;

// Inputs hand-picked to exercise low/high overflow independently, sign
// boundary on both halves, and shift-count-15 saturation.
const std::array<uint32_t, 14> kVals = {{
    0x00000000u,
    0x00010001u,
    0x0000FFFFu, // low all-ones, high zero
    0xFFFF0000u, // high all-ones, low zero
    0xFFFFFFFFu,
    0x80007FFFu, // signed extreme low INT16_MAX, high INT16_MIN
    0x7FFF8000u,
    0x12345678u,
    0xDEADBEEFu,
    0xCAFEBABEu,
    0xA5A5A5A5u,
    0x00050003u, // small shift counts
    0x000F000Eu,
    0x00080001u,
}};

struct Fixture {
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;

  explicit Fixture(rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna4)
      : gpu_mem("vop3p_pk_bin_int_mem"), l2("vop3p_pk_bin_int_l2") {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_vop3p_pk_bin_int", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    decoder = Decoder::create(arch);
    wf = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  }

  void seed_inputs(uint32_t rot, uint64_t exec) {
    uint32_t vb = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      cu->write_vgpr(vb + 0, lane, kVals[lane % kVals.size()]);
      cu->write_vgpr(vb + 1, lane, kVals[(lane + rot) % kVals.size()]);
      cu->write_vgpr(vb + 2, lane, kVals[(lane + 2 * rot) % kVals.size()]);
      cu->write_vgpr(vb + kDstVgpr, lane, DST_SENTINEL);
    }
    wf->set_exec(exec);
  }

  std::array<uint32_t, WF_SIZE> run(Instruction *inst, uint32_t rot, uint64_t exec) {
    seed_inputs(rot, exec);
    EXPECT_TRUE(cu->execute_instruction(inst, *wf).succeeded());
    std::array<uint32_t, WF_SIZE> out{};
    uint32_t vb = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      out[lane] = cu->read_vgpr(vb + kDstVgpr, lane);
    }
    return out;
  }
};

TEST(Vop3pPkBinaryIntDecoded, AppliesSignBitsAfterSelectingSourceHalves) {
  struct NegCase {
    uint32_t words[2];
    uint32_t expected;
  };
  // LLVM encodings for v6, v0, v1[, v2] on gfx1100, gfx1151, gfx1201 and gfx1250.
  constexpr NegCase cases[] = {
      {{0xcc00c206, 0x3c0a0300}, 0x7ffe8000}, // MAD_I16: negate low A and high B, clamp.
      {{0xcc004406, 0x9c0a0300}, 0x7ffe800f}, // MAD_I16: negate both halves of C.
      {{0xcc0a4a06, 0x32020300}, 0x80068003}, // ADD_U16: swap A's halves, negate low A and high B.
      {{0xcc0a4106, 0x12020300}, 0x80060007}, // ADD_U16: select low A twice and negate only high A.
      {{0xcc006006, 0x9c0a0300}, 0xfffe800d}, // MAD_I16: select high C twice and negate only low C.
  };
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    Fixture fx(arch);
    ASSERT_NE(fx.wf, nullptr);
    const uint32_t base = fx.wf->vgpr_alloc().base;
    fx.wf->set_exec(1);
    fx.cu->write_vgpr(base, 0, 0xffff0003);
    fx.cu->write_vgpr(base + 1, 0, 0x00030004);
    fx.cu->write_vgpr(base + 2, 0, 0x00010003);
    for (const NegCase &test_case : cases) {
      std::unique_ptr<Instruction> inst(decode_valid(*fx.decoder, test_case.words));
      ASSERT_NE(inst, nullptr);
      SCOPED_TRACE(inst->mnemonic());
      fx.cu->write_vgpr(base + kDstVgpr, 0, DST_SENTINEL);
      fx.cu->write_vgpr(base + kDstVgpr, 1, DST_SENTINEL);
      ASSERT_TRUE(fx.cu->execute_instruction(inst.get(), *fx.wf).succeeded());
      EXPECT_EQ(fx.cu->read_vgpr(base + kDstVgpr, 0), test_case.expected);
      EXPECT_EQ(fx.cu->read_vgpr(base + kDstVgpr, 1), DST_SENTINEL);
    }
  }
}

} // namespace
