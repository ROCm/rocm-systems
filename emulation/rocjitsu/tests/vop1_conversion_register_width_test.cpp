// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file vop1_conversion_register_width_test.cpp
/// @brief Mixed-width VOP1 conversions read or write both words of the F64 operand.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>

namespace {

using namespace rocjitsu;

[[maybe_unused]] constexpr uint32_t WF_SIZE = 64;
constexpr uint32_t SGPRS_PER_WF = 106;
constexpr uint32_t VGPRS_PER_WF = 256;

constexpr uint32_t vop1_encode(uint32_t op, uint32_t vdst, uint32_t src0) {
  return (0x3Fu << 25) | ((vdst & 0xFF) << 17) | ((op & 0xFF) << 9) | (src0 & 0x1FF);
}

struct Fixture {
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;

  Fixture() : gpu_mem("vop1_cvt_f64_scalar_mem"), l2("vop1_cvt_f64_scalar_l2") {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna4;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_vop1_cvt_f64_scalar", cfg, &gpu_mem, &l2);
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
  uint64_t read64(uint32_t reg, uint32_t lane) {
    return static_cast<uint64_t>(cu->read_vgpr(reg + 1, lane)) << 32 | cu->read_vgpr(reg, lane);
  }

  // Execute `op` once on lane 0 with src0 (v0[:v1]) seeded to `src_lo`/`src_hi`.
  // Returns the destination VGPR pair as a 64-bit value (32-bit dst uses the
  // low word). vdst = v2[:v3]; the dst pair is pre-stamped so a dropped high
  // word from a 32-bit write is visible.
  uint64_t run(uint32_t op, uint32_t src_lo, uint32_t src_hi) {
    uint32_t vb = wf->vgpr_alloc().base;
    wf->set_exec(~0ULL);
    write64(vb + 0, 0, (static_cast<uint64_t>(src_hi) << 32) | src_lo);
    write64(vb + 2, 0, 0xA5A5A5A5A5A5A5A5ull); // sentinel in dst pair
    uint32_t enc = vop1_encode(op, /*vdst=*/2, /*src0=*/256);
    uint32_t words[4] = {enc, 0u, 0u, 0u};
    Instruction *inst = decode_valid(*decoder, words);
    EXPECT_NE(inst, nullptr);
    EXPECT_TRUE(cu->execute_instruction(inst, *wf).succeeded());
    delete inst;
    return read64(vb + 2, 0);
  }
};

// --- f64 source -> 32-bit dest ------------------------------------------------

TEST(Vop1CvtF64Registers, F32FromF64_FullDoubleRead) {
  Fixture fx;
  ASSERT_NE(fx.cu, nullptr);
  // Doubles with nonzero high words; a low-word-only read would corrupt them.
  for (double d : {3.7, -3.7, 123456.789, -9.87654321e8, 1e-10, 2.5}) {
    uint64_t bits = std::bit_cast<uint64_t>(d);
    uint64_t got = fx.run(/*v_cvt_f32_f64=*/15, static_cast<uint32_t>(bits),
                          static_cast<uint32_t>(bits >> 32));
    uint32_t want = std::bit_cast<uint32_t>(static_cast<float>(d));
    EXPECT_EQ(static_cast<uint32_t>(got), want) << "v_cvt_f32_f64 of " << d;
  }
}

TEST(Vop1CvtF64Registers, I32FromF64_FullDoubleRead) {
  Fixture fx;
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  for (double d : {3.7, -3.7, 100.9, -100.9, 1e12, -1e12}) {
    uint64_t bits = std::bit_cast<uint64_t>(d);
    uint64_t got =
        fx.run(/*v_cvt_i32_f64=*/3, static_cast<uint32_t>(bits), static_cast<uint32_t>(bits >> 32));
    int32_t ref = std::isnan(d)       ? 0
                  : d >= 2147483648.0 ? INT32_MAX
                  : d < -2147483648.0 ? INT32_MIN
                                      : static_cast<int32_t>(d);
    EXPECT_EQ(static_cast<uint32_t>(got), static_cast<uint32_t>(ref)) << "v_cvt_i32_f64 of " << d;
  }
}

TEST(Vop1CvtF64Registers, U32FromF64_FullDoubleRead) {
  Fixture fx;
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  for (double d : {3.7, 100.9, 4.0e9, 1e12, -1.0}) {
    uint64_t bits = std::bit_cast<uint64_t>(d);
    uint64_t got = fx.run(/*v_cvt_u32_f64=*/21, static_cast<uint32_t>(bits),
                          static_cast<uint32_t>(bits >> 32));
    uint32_t ref = (std::isnan(d) || d < 0.0) ? 0u
                   : d >= 4294967296.0        ? UINT32_MAX
                                              : static_cast<uint32_t>(d);
    EXPECT_EQ(static_cast<uint32_t>(got), ref) << "v_cvt_u32_f64 of " << d;
  }
}

// --- 32-bit source -> f64 dest (high word must be written) --------------------

TEST(Vop1CvtF64Registers, F64FromF32_HighWordWritten) {
  Fixture fx;
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  for (float f : {3.7f, -3.7f, 123456.78f, -9.876e8f, 1e-10f, 2.5f}) {
    uint64_t got = fx.run(/*v_cvt_f64_f32=*/16, std::bit_cast<uint32_t>(f), 0u);
    uint64_t want = std::bit_cast<uint64_t>(static_cast<double>(f));
    EXPECT_EQ(got, want) << "v_cvt_f64_f32 of " << f;
  }
}

TEST(Vop1CvtF64Registers, F64FromI32_HighWordWritten) {
  Fixture fx;
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  for (int32_t i : {3, -3, 123456789, -987654321, INT32_MAX, INT32_MIN}) {
    uint64_t got = fx.run(/*v_cvt_f64_i32=*/4, static_cast<uint32_t>(i), 0u);
    uint64_t want = std::bit_cast<uint64_t>(static_cast<double>(i));
    EXPECT_EQ(got, want) << "v_cvt_f64_i32 of " << i;
  }
}

TEST(Vop1CvtF64Registers, F64FromU32_HighWordWritten) {
  Fixture fx;
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  for (uint32_t u : {3u, 123456789u, 0xFFFFFFFFu, 0x80000000u, 1u}) {
    uint64_t got = fx.run(/*v_cvt_f64_u32=*/22, u, 0u);
    uint64_t want = std::bit_cast<uint64_t>(static_cast<double>(u));
    EXPECT_EQ(got, want) << "v_cvt_f64_u32 of " << u;
  }
}

TEST(Vop1CvtF16IntAndNormMode3, Cdna3AndCdna4AccumulateDx10GatedTrapstsAndRejectDppSdwaClamp) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    amdgpu::GpuMemory mem("cvt16_mode3_mem");
    amdgpu::L2Cache l2("cvt16_mode3_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 102;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    cfg.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(test::initialize_compute_unit(cu, "cvt16_mode3_cu", cfg, &mem, &l2));
    auto decoder = Decoder::create(arch);
    auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(1ULL);
    const uint32_t vb = wf->vgpr_alloc().base;

    auto run_vop1 = [&](uint16_t op, uint32_t mode_raw, uint32_t src_val, uint32_t init_ts,
                        uint32_t want_dst, uint32_t want_ts) {
      wf->set_mode_raw(mode_raw);
      wf->set_trapsts(init_ts);
      cu->write_vgpr(vb + 0, 0, src_val);
      cu->write_vgpr(vb + 2, 0, 0xa5a55a5au);
      const uint32_t word = vop1_encode(op, /*vdst=*/2, /*src0=*/256);
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, &word));
      ASSERT_NE(inst, nullptr);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), want_dst);
      EXPECT_EQ(wf->trapsts(), want_ts);
    };

    // V_CVT_I16_F16: qNaN (0x7e00) sets INVALID (0x01) when DX10_CLAMP=0 (0x0f0), suppressed
    // when DX10_CLAMP=1 (0x1f0); low-half write zero-extends on CDNA3/4.
    run_vop1(cdna3::kVCvtI16F16Vop1, 0x0f0u, 0x00007e00u, 0x40u, 0u, 0x41u);
    run_vop1(cdna3::kVCvtI16F16Vop1, 0x1f0u, 0x00007e00u, 0x40u, 0u, 0x40u);

    // V_CVT_U16_F16: negative subnormal (-2^-24 = 0x8001) sets INVALID (0x01) and suppresses
    // INPUT_DENORM (0x02) when denorms are preserved (0x0f0), vs 0x00 when flushed (0x000).
    run_vop1(cdna3::kVCvtU16F16Vop1, 0x0f0u, 0x00008001u, 0u, 0u, 0x01u);
    run_vop1(cdna3::kVCvtU16F16Vop1, 0x000u, 0x00008001u, 0u, 0u, 0x00u);
    run_vop1(cdna3::kVCvtU16F16Vop1, 0x0f0u, 0x00000001u, 0u, 0u, 0x02u);

    // V_CVT_NORM_I16_F16 & V_CVT_NORM_U16_F16: qNaN (0x7e00) and +2.0 (0x4000) leave TRAPSTS
    // untouched, while sNaN (0x7c01) sets 0x01 and unflushed subnormal (0x0001) sets 0x02.
    run_vop1(cdna3::kVCvtNormI16F16Vop1, 0x0f0u, 0x00007e00u, 0x10u, 0u, 0x10u);
    run_vop1(cdna3::kVCvtNormI16F16Vop1, 0x0f0u, 0x00004000u, 0x10u, 0x00007fffu, 0x10u);
    run_vop1(cdna3::kVCvtNormU16F16Vop1, 0x0f0u, 0x00007c01u, 0x10u, 0u, 0x11u);
    run_vop1(cdna3::kVCvtNormU16F16Vop1, 0x0f0u, 0x00000001u, 0x10u, 0u, 0x12u);
    run_vop1(cdna3::kVCvtNormU16F16Vop1, 0x1f0u, 0x00007c01u, 0x10u, 0u, 0x10u);

    // VOP3 OPSEL high source + high destination preserves low 16 bits of VDST, reports
    // pending_alu_causes() on high-half writes even when the sticky bit is already set, and
    // isolates MODE[6] (FP_DENORM_16_64 input bit: 0x040 preserves vs 0x0b0 flushes).
    wf->set_mode_raw(0x0f0u);
    wf->set_trapsts(0u);
    wf->clear_pending_alu_causes();
    cu->write_vgpr(vb + 0, 0, 0x3c000001u); // high = +1.0, low = subnormal
    cu->write_vgpr(vb + 2, 0, 0x12345678u);
    const uint32_t vop3_ok[] = {
        0xd0000002u | (uint32_t{cdna3::kVCvtNormI16F16Vop3} << 16) | (9u << 11), 256u};
    std::unique_ptr<Instruction> inst_ok(decode_valid(*decoder, vop3_ok));
    ASSERT_NE(inst_ok, nullptr);
    ASSERT_TRUE(cu->execute_instruction(inst_ok.get(), *wf).succeeded());
    EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x7fff5678u);
    EXPECT_EQ(wf->trapsts(), 0u);
    EXPECT_EQ(wf->pending_alu_causes(), 0u);

    cu->write_vgpr(vb + 0, 0, 0x80013c00u); // high = -2^-24, low = +1.0
    for (const auto &[mode_raw, want_pending] :
         {std::pair{0x040u, 0x02u}, std::pair{0x0b0u, 0x00u}}) {
      cu->write_vgpr(vb + 2, 0, 0x12345678u);
      wf->set_mode_raw(mode_raw);
      wf->set_trapsts(0x42u);
      wf->clear_pending_alu_causes();
      ASSERT_TRUE(cu->execute_instruction(inst_ok.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x00005678u);
      EXPECT_EQ(wf->trapsts(), 0x42u);
      EXPECT_EQ(wf->pending_alu_causes(), want_pending);
    }

    const uint32_t vop3_u16_hi[] = {
        0xd0000002u | (uint32_t{cdna3::kVCvtU16F16Vop3} << 16) | (9u << 11), 256u};
    std::unique_ptr<Instruction> inst_u16_hi(decode_valid(*decoder, vop3_u16_hi));
    ASSERT_NE(inst_u16_hi, nullptr);
    for (const auto &[mode_raw, want_pending] :
         {std::pair{0x040u, 0x01u}, std::pair{0x0b0u, 0x00u}}) {
      cu->write_vgpr(vb + 2, 0, 0x12345678u);
      wf->set_mode_raw(mode_raw);
      wf->set_trapsts(0x41u);
      wf->clear_pending_alu_causes();
      ASSERT_TRUE(cu->execute_instruction(inst_u16_hi.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x00005678u);
      EXPECT_EQ(wf->trapsts(), 0x41u);
      EXPECT_EQ(wf->pending_alu_causes(), want_pending);
    }

    // Wave64 upper-half coverage: place the sole sNaN (0x7c01) in lane 63 while lanes 0..62 hold
    // +1.0 (0x3c00); active lane 63 raises INVALID, and masking lane 63 off leaves TRAPSTS clean.
    for (uint16_t vop1_op : {cdna3::kVCvtI16F16Vop1, cdna3::kVCvtNormI16F16Vop1}) {
      for (uint32_t lane = 0; lane < 63; ++lane) {
        cu->write_vgpr(vb + 0, lane, 0x00003c00u);
      }
      cu->write_vgpr(vb + 0, 63, 0x00007c01u);
      const uint32_t word = vop1_encode(vop1_op, /*vdst=*/2, /*src0=*/256);
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, &word));
      ASSERT_NE(inst, nullptr);

      wf->set_mode_raw(0x0f0u);
      wf->set_exec(~uint64_t{0});
      wf->set_trapsts(0x40u);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(wf->trapsts(), 0x41u);

      wf->set_exec((1ULL << 63) - 1ULL);
      wf->set_trapsts(0x40u);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      EXPECT_EQ(wf->trapsts(), 0x40u);
    }
    wf->set_exec(1ULL);

    // Uncaptured DPP16, SDWA, and VOP3 CLAMP/OMOD reject mode 3 cleanly without writing VDST or
    // TRAPSTS.
    for (uint16_t vop1_op : {cdna3::kVCvtI16F16Vop1, cdna3::kVCvtNormI16F16Vop1}) {
      wf->set_trapsts(0x55u);
      cu->write_vgpr(vb + 2, 0, 0xdeadbeefu);
      const uint32_t dpp_words[] = {0x7e0000fau | (2u << 17) | (uint32_t{vop1_op} << 9),
                                    0xff000000u | (0xe4u << 8)};
      std::unique_ptr<Instruction> dpp(decode_valid(*decoder, dpp_words));
      ASSERT_NE(dpp, nullptr);
      EXPECT_FALSE(cu->execute_instruction(dpp.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0xdeadbeefu);
      EXPECT_EQ(wf->trapsts(), 0x55u);

      const uint32_t sdwa_words[] = {0x7e0000f9u | (2u << 17) | (uint32_t{vop1_op} << 9),
                                     0x00060600u};
      std::unique_ptr<Instruction> sdwa(decode_valid(*decoder, sdwa_words));
      ASSERT_NE(sdwa, nullptr);
      EXPECT_FALSE(cu->execute_instruction(sdwa.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0xdeadbeefu);
      EXPECT_EQ(wf->trapsts(), 0x55u);
    }

    struct BadVop3 {
      uint16_t op;
      uint32_t clamp;
      uint32_t omod;
    };
    for (const BadVop3 bad :
         {BadVop3{cdna3::kVCvtI16F16Vop3, 1u, 0u}, BadVop3{cdna3::kVCvtNormI16F16Vop3, 1u, 0u},
          BadVop3{cdna3::kVCvtNormU16F16Vop3, 0u, 1u}}) {
      wf->set_mode_raw(0x0f0u);
      wf->set_trapsts(0x40u);
      cu->write_vgpr(vb + 0, 0, 0x00007c01u);
      cu->write_vgpr(vb + 2, 0, 0xdeadbeefu);
      const uint32_t bad_words[] = {0xd0000002u | (uint32_t{bad.op} << 16) | (bad.clamp << 15),
                                    256u | (bad.omod << 27)};
      std::unique_ptr<Instruction> bad_inst(decode_valid(*decoder, bad_words));
      ASSERT_NE(bad_inst, nullptr);
      EXPECT_FALSE(cu->execute_instruction(bad_inst.get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0xdeadbeefu);
      EXPECT_EQ(wf->trapsts(), 0x40u);
    }

    wf->halt();
  }
}

} // namespace
