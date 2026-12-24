// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A low-half MAC write on CDNA clears the upper half of the destination VGPR.

#include "arith_policy_test_util.h"
#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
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
constexpr uint32_t kAccVgpr = 4; // accumulator (vdst)

constexpr void vop3_encode(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t src1, uint32_t abs,
                           uint32_t neg, uint32_t omod, uint32_t clamp, uint32_t words[2]) {
  words[0] = (vdst & 0xFF) | ((abs & 0x7) << 8) | ((clamp & 0x1) << 15) | ((op & 0x3FF) << 16) |
             (0x34u << 26);
  words[1] = (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) | ((omod & 0x3) << 27) | ((neg & 0x7) << 29);
}

enum class Kind { F32, F16, F64 };

const std::array<uint32_t, 16> kF32 = {{
    0x3F800000u,
    0xBF800000u,
    0x40000000u,
    0xC0000000u,
    0x3FC00000u,
    0xBFC00000u,
    0x40400000u,
    0x40800000u,
    0x3F000000u,
    0xBF000000u,
    0x3E800000u,
    0xC0900000u,
    0x40000000u,
    0x40C00000u,
    0x41000000u,
    0xC1000000u,
}};
const std::array<uint32_t, 16> kF16 = {{
    0xDEAD3C00u,
    0xDEADBC00u,
    0xDEAD4000u,
    0xDEADC000u,
    0xDEAD4200u,
    0xDEADC200u,
    0xDEAD4400u,
    0xDEAD4500u,
    0xDEAD3800u,
    0xDEADB800u,
    0xDEAD3400u,
    0xDEADC480u,
    0xDEAD4000u,
    0xDEAD4600u,
    0xDEAD4800u,
    0xDEADC800u,
}};
const std::array<uint64_t, 16> kF64 = {{
    0x3FF0000000000000ull,
    0xBFF0000000000000ull,
    0x4000000000000000ull,
    0xC000000000000000ull,
    0x3FF8000000000000ull,
    0xBFF8000000000000ull,
    0x4008000000000000ull,
    0x4010000000000000ull,
    0x3FE0000000000000ull,
    0xBFE0000000000000ull,
    0x3FD0000000000000ull,
    0xC012000000000000ull,
    0x4000000000000000ull,
    0x4018000000000000ull,
    0x4020000000000000ull,
    0xC020000000000000ull,
}};

struct Fixture {
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;

  Fixture() : gpu_mem("vop3_fmac_mem"), l2("vop3_fmac_l2") {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna4;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_vop3_fmac", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
    wf = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  }

  void write64(uint32_t reg, uint32_t lane, uint64_t v) {
    cu->write_vgpr(reg, lane, static_cast<uint32_t>(v));
    cu->write_vgpr(reg + 1, lane, static_cast<uint32_t>(v >> 32));
  }

  void seed_inputs(Kind k, uint32_t rot, uint64_t exec) {
    uint32_t vb = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      if (k == Kind::F64) {
        write64(vb + 0, lane, kF64[lane % kF64.size()]);
        write64(vb + 2, lane, kF64[(lane + rot) % kF64.size()]);
        // Accumulator: distinct value (used as 3rd FMA arg + overwritten).
        write64(vb + kAccVgpr, lane, kF64[(lane + 2 * rot) % kF64.size()]);
      } else {
        const auto &v = (k == Kind::F32) ? kF32 : kF16;
        cu->write_vgpr(vb + 0, lane, v[lane % v.size()]);
        cu->write_vgpr(vb + 1, lane, v[(lane + rot) % v.size()]);
        cu->write_vgpr(vb + kAccVgpr, lane, v[(lane + 2 * rot) % v.size()]);
      }
    }
    wf->set_exec(exec);
  }

  std::array<uint64_t, WF_SIZE> run(Instruction *inst, Kind k, uint32_t rot, uint64_t exec) {
    seed_inputs(k, rot, exec);
    EXPECT_TRUE(cu->execute_instruction(inst, *wf).succeeded());
    std::array<uint64_t, WF_SIZE> out{};
    uint32_t vb = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      if (k == Kind::F64) {
        out[lane] = static_cast<uint64_t>(cu->read_vgpr(vb + kAccVgpr + 1, lane)) << 32 |
                    cu->read_vgpr(vb + kAccVgpr, lane);
      } else {
        out[lane] = cu->read_vgpr(vb + kAccVgpr, lane);
      }
    }
    return out;
  }
};

TEST(Vop3FmacDecoded, VMacF16LowDstZeroesHighHalf) {
  auto execute = []() -> std::array<uint64_t, WF_SIZE> {
    Fixture fx;
    if (::testing::Test::HasFatalFailure()) {
      return {};
    }
    uint32_t words[4] = {0u, 0u, 0u, 0u};
    vop3_encode(/*op=*/291, /*vdst=*/kAccVgpr, /*src0=*/256, /*src1=*/257, /*abs=*/0, /*neg=*/0,
                /*omod=*/0, /*clamp=*/0, words);
    Instruction *inst = decode_valid(*fx.decoder, words);
    EXPECT_NE(inst, nullptr) << "v_mac_f16_vop3 decode failed";
    auto out = fx.run(inst, Kind::F16, /*rot=*/0, /*exec=*/~0ULL);
    delete inst;
    return out;
  };

  const auto result = execute();
  for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
    EXPECT_EQ(result[lane] & 0xffff0000u, 0u)
        << "lane " << lane << ": low-half v_mac_f16_vop3 must clear stale high-half bits";
  }
}

TEST(Vop3FmacDecoded, Cdna4HalfMadAndMacAcceptMode3AndRejectDppMode3) {
  auto make_cu = [](amdgpu::ArithmeticSemantics semantics, amdgpu::GpuMemory &mem,
                    amdgpu::L2Cache &l2, std::unique_ptr<amdgpu::ComputeUnitCore> &cu) {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna4;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    cfg.arithmetic = capture_test_policy(semantics);
    rocjitsu::test::initialize_compute_unit(cu, "cu_cdna4_half_mad_mode3", cfg, &mem, &l2);
  };

  amdgpu::GpuMemory mem("cdna4_half_mad_mode3_mem");
  amdgpu::L2Cache l2("cdna4_half_mad_mode3_l2");
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(make_cu(amdgpu::ArithmeticSemantics::BitExactNanFpStatus, mem, l2, cu));
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  auto *wf = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);
  wf->set_mode_raw(0x0f0u); // DX10_CLAMP=0, IEEE=0, denorms preserved.
  const uint32_t vb = wf->vgpr_alloc().base;

  for (uint32_t init_trapsts : {0u, 0x40u, 0x55u}) {
    SCOPED_TRACE(init_trapsts);
    auto seed = [&](uint32_t a = 0xaaaa4000u, uint32_t b = 0xbbbb4200u, uint32_t c = 0xcccc3c00u) {
      // Default: 2.0h (0x4000) * 3.0h (0x4200) + 1.0h (0x3c00) = 7.0h (0x4700).
      cu->write_vgpr(vb + 0, 0, a);
      cu->write_vgpr(vb + 1, 0, b);
      cu->write_vgpr(vb + 2, 0, c);
      cu->write_vgpr(vb + kAccVgpr, 0, 0xdead0000u | (c & 0xffffu));
      wf->set_trapsts(init_trapsts);
    };

    // V_MAD_F16 (VOP3) succeeds in mode 3, preserves VDST[31:16], and leaves TRAPSTS unchanged
    // (including on 0 * Inf and sNaN when INVALID is initially clear).
    {
      seed();
      const uint32_t words[2] = {kAccVgpr | (uint32_t{cdna4::kVMadF16Vop3} << 16) | (0x34u << 26),
                                 256u | (257u << 9) | (258u << 18)};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
      ASSERT_NE(inst, nullptr);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + kAccVgpr, 0), 0xdead4700u);
      EXPECT_EQ(wf->trapsts(), init_trapsts);

      seed(0x0000u, 0x7c00u, 0x3c00u); // 0 * +Inf + 1 -> 0xfe00, TRAPSTS unchanged.
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + kAccVgpr, 0), 0xdeadfe00u);
      EXPECT_EQ(wf->trapsts(), init_trapsts);

      seed(0x7c01u, 0x3c00u, 0x0000u); // sNaN * 1 + 0 at IEEE=0 -> 0x7c01, TRAPSTS unchanged.
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + kAccVgpr, 0), 0xdead7c01u);
      EXPECT_EQ(wf->trapsts(), init_trapsts);
    }

    // V_MAD_LEGACY_F16 (VOP3) succeeds in mode 3, clears VDST[31:16], and preserves TRAPSTS.
    {
      seed();
      const uint32_t words[2] = {kAccVgpr | (uint32_t{cdna4::kVMadLegacyF16Vop3} << 16) |
                                     (0x34u << 26),
                                 256u | (257u << 9) | (258u << 18)};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
      ASSERT_NE(inst, nullptr);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + kAccVgpr, 0), 0x00004700u);
      EXPECT_EQ(wf->trapsts(), init_trapsts);
    }

    // V_MAC_F16 (VOP3 and VOP2 register) succeed in mode 3, clear VDST[31:16], and preserve
    // TRAPSTS.
    {
      seed();
      uint32_t words[2]{};
      vop3_encode(cdna4::kVMacF16Vop3, kAccVgpr, 256, 257, 0, 0, 0, 0, words);
      std::unique_ptr<Instruction> vop3(decode_valid(*decoder, words));
      ASSERT_NE(vop3, nullptr);
      ASSERT_TRUE(cu->execute_instruction(vop3.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + kAccVgpr, 0), 0x00004700u);
      EXPECT_EQ(wf->trapsts(), init_trapsts);

      seed(0x0000u, 0x7c00u, 0x3c00u); // 0 * +Inf + 1 -> 0x0000fe00, TRAPSTS unchanged.
      const uint32_t vop2_word =
          256u | (1u << 9) | (kAccVgpr << 17) | (uint32_t{cdna4::kVMacF16Vop2} << 25);
      std::unique_ptr<Instruction> vop2(decode_valid(*decoder, &vop2_word));
      ASSERT_NE(vop2, nullptr);
      ASSERT_TRUE(cu->execute_instruction(vop2.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + kAccVgpr, 0), 0x0000fe00u);
      EXPECT_EQ(wf->trapsts(), init_trapsts);
    }

    // V_MADMK_F16 and V_MADAK_F16 succeed in mode 3, clear VDST[31:16], and preserve TRAPSTS.
    {
      seed();
      // V_MADMK_F16 v4, v0, 0x4200 (3.0h), v2 (1.0h) -> 2*3 + 1 = 7.0h.
      const uint32_t madmk_words[2] = {256u | (2u << 9) | (kAccVgpr << 17) |
                                           (uint32_t{cdna4::kVMadmkF16Vop2} << 25),
                                       0x00004200u};
      std::unique_ptr<Instruction> madmk(decode_valid(*decoder, madmk_words));
      ASSERT_NE(madmk, nullptr);
      ASSERT_TRUE(cu->execute_instruction(madmk.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + kAccVgpr, 0), 0x00004700u);
      EXPECT_EQ(wf->trapsts(), init_trapsts);

      seed(0x0000u, 0x7c00u, 0x3c00u);
      // V_MADAK_F16 v4, v0 (0.0h), v1 (+Inf), 0x3c00 (1.0h) -> 0x0000fe00, TRAPSTS unchanged.
      const uint32_t madak_words[2] = {256u | (1u << 9) | (kAccVgpr << 17) |
                                           (uint32_t{cdna4::kVMadakF16Vop2} << 25),
                                       0x00003c00u};
      std::unique_ptr<Instruction> madak(decode_valid(*decoder, madak_words));
      ASSERT_NE(madak, nullptr);
      ASSERT_TRUE(cu->execute_instruction(madak.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + kAccVgpr, 0), 0x0000fe00u);
      EXPECT_EQ(wf->trapsts(), init_trapsts);
    }

    // Uncaptured V_MAC_F16 DPP16 rejects mode 3 without modifying VDST or TRAPSTS.
    {
      seed();
      const uint32_t dpp_words[2] = {0xfau | (1u << 9) | (kAccVgpr << 17) |
                                         (uint32_t{cdna4::kVMacF16Vop2} << 25),
                                     0xff000000u | (0xe4u << 8)};
      std::unique_ptr<Instruction> dpp(decode_valid(*decoder, dpp_words));
      ASSERT_NE(dpp, nullptr);
      EXPECT_FALSE(cu->execute_instruction(dpp.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + kAccVgpr, 0), 0xdead3c00u);
      EXPECT_EQ(wf->trapsts(), init_trapsts);
    }
  }
  wf->halt();

  // In mode 2, non-ROW_SHARE DPP16 succeeds while ROW_SHARE DPP16 remains rejected.
  amdgpu::GpuMemory mem2("cdna4_half_mad_mode2_mem");
  amdgpu::L2Cache l22("cdna4_half_mad_mode2_l2");
  std::unique_ptr<amdgpu::ComputeUnitCore> cu2;
  ASSERT_NO_FATAL_FAILURE(make_cu(amdgpu::ArithmeticSemantics::BitExactNan, mem2, l22, cu2));
  auto *wf2 = cu2->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  ASSERT_NE(wf2, nullptr);
  wf2->set_exec(1ULL);
  wf2->set_mode_raw(0x0f0u);
  const uint32_t vb2 = wf2->vgpr_alloc().base;
  cu2->write_vgpr(vb2 + 0, 0, 0xaaaa4000u);
  cu2->write_vgpr(vb2 + 1, 0, 0xbbbb4200u);
  cu2->write_vgpr(vb2 + kAccVgpr, 0, 0xdead3c00u);

  const uint32_t quad_words[2] = {0xfau | (1u << 9) | (kAccVgpr << 17) |
                                      (uint32_t{cdna4::kVMacF16Vop2} << 25),
                                  0xff000000u | (0xe4u << 8)};
  std::unique_ptr<Instruction> quad(decode_valid(*decoder, quad_words));
  ASSERT_NE(quad, nullptr);
  ASSERT_TRUE(cu2->execute_instruction(quad.get(), *wf2).succeeded());
  EXPECT_EQ(cu2->read_vgpr(vb2 + kAccVgpr, 0), 0x00004700u);

  cu2->write_vgpr(vb2 + kAccVgpr, 0, 0xdead3c00u);
  const uint32_t share_words[2] = {0xfau | (1u << 9) | (kAccVgpr << 17) |
                                       (uint32_t{cdna4::kVMacF16Vop2} << 25),
                                   0xff000000u | (0x150u << 8)}; // row_share:0
  std::unique_ptr<Instruction> share(decode_valid(*decoder, share_words));
  ASSERT_NE(share, nullptr);
  EXPECT_FALSE(cu2->execute_instruction(share.get(), *wf2).succeeded());
  EXPECT_EQ(cu2->read_vgpr(vb2 + kAccVgpr, 0), 0xdead3c00u);
  wf2->halt();
}
} // namespace
