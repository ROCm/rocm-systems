// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Decoded VOP3 INT WIDENING TERNARY execution with guest operands and execution masks.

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
constexpr uint32_t kDstVgpr = 6;
constexpr uint32_t DST_SENTINEL = 0xCDCDCDCDu;

constexpr void vop3_encode(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t src1, uint32_t src2,
                           uint32_t words[2], uint32_t op_sel = 0) {
  words[0] = (vdst & 0xFF) | ((op_sel & 0xFu) << 11) | ((op & 0x3FF) << 16) | (0x34u << 26);
  words[1] = (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) | ((src2 & 0x1FF) << 18);
}

constexpr uint32_t pack16(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

struct Case {
  const char *name;
  uint32_t opcode;
  bool ternary;
};

const std::array<Case, 17> kCases = {{
    {"v_mul_lo_u32_vop3", 645, false},
    {"v_mul_hi_u32_vop3", 646, false},
    {"v_mul_hi_i32_vop3", 647, false},
    {"v_xad_u32_vop3", 499, true},
    {"v_and_or_b32_vop3", 513, true},
    {"v_lshl_or_b32_vop3", 512, true},
    {"v_bfm_b32_vop3", 659, false},
    {"v_mad_i32_i24_vop3", 450, true},
    {"v_mad_u32_u24_vop3", 451, true},
    {"v_alignbit_b32_vop3", 462, true},
    {"v_alignbyte_b32_vop3", 463, true},
    // 16-bit multiply-add family: mixed-width (i32_i16/u32_u16) and 16-bit-wrap
    // (i16/u16, incl. _legacy twins).
    {"v_mad_i32_i16_vop3", 498, true},
    {"v_mad_u32_u16_vop3", 497, true},
    {"v_mad_i16_vop3", 517, true},
    {"v_mad_u16_vop3", 516, true},
    {"v_mad_legacy_i16_vop3", 492, true},
    {"v_mad_legacy_u16_vop3", 491, true},
}};

const std::array<uint32_t, 20> kVals = {{
    0x00000000u, 0x00000001u, 0x00000005u, 0x0000001Fu, 0x00000010u, 0x00000020u, 0x0000003Fu,
    0x00000040u, 0x007FFFFFu, 0x00800000u, 0x00FFFFFFu, 0x80000000u, 0x7FFFFFFFu, 0xFFFFFFFFu,
    0x12345678u, 0xDEADBEEFu, 0xCAFEBABEu, 0xA5A5A5A5u, 0x5A5A5A5Au, 0xF0F0F0F0u,
}};

struct Fixture {
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;

  Fixture() : gpu_mem("vop3_wide_tern_mem"), l2("vop3_wide_tern_l2") {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna4;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_vop3_wide_tern", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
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

void check_case(const Case &c, uint64_t exec) {
  // Runs one (case, rot) in the requested execute mode (fresh Fixture + decode
  // per run isolates VGPR state).
  auto execute = [&](uint32_t rot) -> std::array<uint32_t, WF_SIZE> {
    Fixture fx;
    if (::testing::Test::HasFatalFailure()) {
      return {};
    }
    EXPECT_NE(fx.cu, nullptr);
    EXPECT_NE(fx.wf, nullptr);
    uint32_t words[4] = {0u, 0u, 0u, 0u};
    vop3_encode(c.opcode, /*vdst=*/kDstVgpr, /*src0=*/256, /*src1=*/257,
                /*src2=*/(c.ternary ? 258u : 0u), words);
    Instruction *inst = decode_valid(*fx.decoder, words);
    EXPECT_NE(inst, nullptr) << c.name << " decode failed";
    auto out = fx.run(inst, rot, exec);
    delete inst;
    return out;
  };

  for (uint32_t rot = 0; rot < kVals.size(); ++rot) {
    const auto result = execute(rot);

    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      const bool active = (exec >> lane) & 1ULL;
      if (!active) {
        EXPECT_EQ(result[lane], DST_SENTINEL)
            << c.name << " rot=" << rot << ": clobbered inactive lane " << lane;
      }
    }
  }
}

void check_mad_u32_u16_opsel_high_halves(uint64_t exec) {
  constexpr uint32_t kOpSelSrc0Src1High = 0x3u;

  auto execute = [&]() -> std::array<uint32_t, WF_SIZE> {
    Fixture fx;
    if (::testing::Test::HasFatalFailure()) {
      return {};
    }
    EXPECT_NE(fx.cu, nullptr);
    EXPECT_NE(fx.wf, nullptr);
    const uint32_t vb = fx.wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      fx.cu->write_vgpr(vb + 0, lane,
                        pack16(static_cast<uint16_t>(lane + 2), static_cast<uint16_t>(lane + 7)));
      fx.cu->write_vgpr(vb + 1, lane,
                        pack16(static_cast<uint16_t>(lane + 3), static_cast<uint16_t>(lane + 11)));
      fx.cu->write_vgpr(vb + 2, lane, 0x12340000u + 1000u + lane);
      fx.cu->write_vgpr(vb + kDstVgpr, lane, DST_SENTINEL);
    }
    fx.wf->set_exec(exec);

    uint32_t words[4] = {0u, 0u, 0u, 0u};
    vop3_encode(/*op=*/497, /*vdst=*/kDstVgpr, /*src0=*/256, /*src1=*/257, /*src2=*/258, words,
                kOpSelSrc0Src1High);
    Instruction *inst = decode_valid(*fx.decoder, words);
    EXPECT_NE(inst, nullptr) << "v_mad_u32_u16_vop3 decode failed";
    EXPECT_TRUE(fx.cu->execute_instruction(inst, *fx.wf).succeeded());
    delete inst;

    std::array<uint32_t, WF_SIZE> out{};
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      out[lane] = fx.cu->read_vgpr(vb + kDstVgpr, lane);
    }
    return out;
  };

  const auto result = execute();
  for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
    const bool active = (exec >> lane) & 1ULL;
    if (!active) {
      EXPECT_EQ(result[lane], DST_SENTINEL) << "simd clobbered inactive lane " << lane;
      continue;
    }
    const uint32_t want = (lane + 7u) * (lane + 11u) + 0x12340000u + 1000u + lane;

    EXPECT_EQ(result[lane], want) << "simd lane " << lane;
  }
}

TEST(Vop3IntWideningTernarySimdCorrectness, FullExec) {
  for (const auto &c : kCases) {
    check_case(c, /*exec=*/~0ULL);
  }
}

TEST(Vop3IntWideningTernarySimdCorrectness, PartialExec) {
  for (const auto &c : kCases) {
    check_case(c, /*exec=*/0xA5A5'F0F0'1234'8001ULL);
  }
}

TEST(Vop3IntWideningTernarySimdCorrectness, MadU32U16_OpSelHighHalves) {
  check_mad_u32_u16_opsel_high_halves(/*exec=*/0xA5A5'F0F0'1234'8001ULL);
}
} // namespace
