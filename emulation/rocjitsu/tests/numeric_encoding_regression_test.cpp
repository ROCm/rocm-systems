// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/lds.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include <algorithm>
#include <iterator>

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <memory>

namespace rocjitsu {
namespace {
class NumericEncodingRegression : public testing::TestWithParam<rocjitsu::IsaFamily> {
protected:
  void SetUp() override {
    amdgpu::ComputeUnitCore::Config config{};
    // Keep bitwise and FP-status checks independent of the application default.
    config.arithmetic.semantics = amdgpu::ArithmeticSemantics::BitExactBestEffort;
    config.arch = GetParam();
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 256;
    config.lds_size_kb = 64;
    ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(cu_, "numeric_encoding", config,
                                                                    &memory_, &cache_));
    decoder_ = Decoder::create(config.arch);
    wave_ = cu_->dispatch_wf(0, 0, 106, 256);
    ASSERT_NE(wave_, nullptr);
    wave_->set_exec(~uint64_t{0});
  }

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

  void check(std::array<uint32_t, 2> words, uint32_t expected, uint32_t initial = 0xdeadbeefu) {
    SCOPED_TRACE(testing::Message() << "encoded words=" << std::hex << words[0] << ":" << words[1]);
    put(4, initial);
    std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
    ASSERT_NE(instruction, nullptr);
    SCOPED_TRACE(testing::Message() << instruction->mnemonic() << " words=" << std::hex << words[0]
                                    << ":" << words[1]);
    ASSERT_TRUE(cu_->execute_instruction(instruction.get(), *wave_).succeeded());
    for (unsigned lane = 0; lane != wave_->wf_size(); ++lane) {
      EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, lane),
                wave_->exec() & (uint64_t{1} << lane) ? expected : initial)
          << "lane=" << lane;
    }
  }

  static std::array<uint32_t, 2> vop1(uint32_t opcode) {
    return {0x7e000100u | (4u << 17) | (opcode << 9), 0};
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

using LiteralMadGenerationTest = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(Gfx90aAndGfx942, LiteralMadGenerationTest,
                         testing::Values(rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3));

TEST_P(LiteralMadGenerationTest, SameOpcodeRoundsDifferentlyAfterCancellation) {
  // (1 + 2^-23) * (1 - 2^-23) - 1 is zero with a rounded product, or -2^-46 fused.
  const uint32_t expected = GetParam() == rocjitsu::IsaFamily::Cdna2 ? 0 : 0xa8800000;
  wave_->set_mode_raw(0xf0);
  wave_->set_exec(0x8000000000000001ULL);
  put(0, 0x3f800001);
  put(1, 0x3f7ffffe);
  check({0x30080300, 0xbf800000}, expected); // gfx90a MADAK / gfx942 FMAAK
  put(1, 0xbf800000);
  check({0x2e080300, 0x3f7ffffe}, expected); // gfx90a MADMK / gfx942 FMAMK
}

class CdnaVectorRegression : public NumericEncodingRegression {
protected:
  void execute(std::array<uint32_t, 2> words) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder_, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(cu_->execute_instruction(inst.get(), *wave_).succeeded());
  }
};

INSTANTIATE_TEST_SUITE_P(Gfx90aGfx942AndGfx950, CdnaVectorRegression,
                         testing::Values(rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
                                         rocjitsu::IsaFamily::Cdna4));

using Cdna2VectorRegression = CdnaVectorRegression;

INSTANTIATE_TEST_SUITE_P(Gfx90a, Cdna2VectorRegression,
                         testing::Values(rocjitsu::IsaFamily::Cdna2));

TEST_P(Cdna2VectorRegression, IndexedDestinationsCannotCrossIntoAccumulators) {
  const auto read = [&](unsigned reg) {
    return cu_->read_vgpr_storage(wave_->vgpr_alloc().base + reg, 0);
  };
  constexpr uint32_t marker = 0xdeadbeef;
  constexpr uint64_t old_vcc = 0x123456789abcdef0ULL;
  put(0, 0xffffffff);
  put(256, marker); // a0 follows v255 in physical storage.
  cu_->write_sgpr(wave_->sgpr_alloc().base, 255);
  ASSERT_NO_FATAL_FAILURE(execute({0xbf110800, 0})); // s_set_gpr_idx_on s0, gpr_idx(DST)
  ASSERT_NO_FATAL_FAILURE(execute({0x7e020300, 0})); // v_mov_b32 v1, v0
  EXPECT_EQ(read(256), marker);
  wave_->set_vcc_raw(old_vcc);
  ASSERT_NO_FATAL_FAILURE(execute({0x32020100, 0})); // v_add_co_u32 v1, vcc, v0, v0
  EXPECT_EQ(read(256), marker);
  EXPECT_EQ(wave_->vcc(), old_vcc);
  put(2, marker);
  ASSERT_NO_FATAL_FAILURE(execute({0xbf110100, 0})); // The second V_SWAP output uses SRC0 indexing.
  ASSERT_NO_FATAL_FAILURE(execute({0x7e04a301, 0})); // v_swap_b32 v2, v1
  EXPECT_EQ(read(2), marker);
  EXPECT_EQ(read(0), 0xffffffffu);

  cu_->write_sgpr(wave_->sgpr_alloc().base, 2);
  ASSERT_NO_FATAL_FAILURE(execute({0xbf110900, 0})); // gpr_idx(SRC0,DST)
  put(257, marker);
  put(258, 0xfacefeed);
  ASSERT_NO_FATAL_FAILURE(execute({0x7e00a501, 0})); // v_accvgpr_mov_b32 a0, a1
  EXPECT_EQ(read(256), marker);
  EXPECT_EQ(read(258), 0xfacefeedu);

  put(0, 1);
  put(253, marker);
  put(254, marker);
  put(255, marker);
  cu_->write_sgpr(wave_->sgpr_alloc().base, 1);
  ASSERT_NO_FATAL_FAILURE(execute({0xbf110800, 0}));
  ASSERT_NO_FATAL_FAILURE(execute({0x7ffc0900, 0})); // v_cvt_f64_i32 v[254:255], v0
  EXPECT_EQ(read(255), marker);
  EXPECT_EQ(read(256), marker);
  ASSERT_NO_FATAL_FAILURE(execute({0xd3d500fc, 0x02020500})); // MFMA v[252:255], v0, v2, 0
  for (unsigned reg = 253; reg <= 256; ++reg) {
    EXPECT_EQ(read(reg), marker);
  }
  // The same encoded MFMA tuple is in range in the separate accumulator file.
  put(508, marker);
  put(2, 0);
  ASSERT_NO_FATAL_FAILURE(execute({0xd3d580fc, 0x02020500}));
  EXPECT_EQ(read(508), 0u);

  // At the highest valid VGPR pair the conversion must still write both words.
  cu_->write_sgpr(wave_->sgpr_alloc().base, 0);
  ASSERT_NO_FATAL_FAILURE(execute({0xbf110800, 0}));
  ASSERT_NO_FATAL_FAILURE(execute({0x7ffc0900, 0}));
  EXPECT_EQ(read(254), 0u);
  EXPECT_EQ(read(255), 0x3ff00000u);
}

TEST_P(CdnaVectorRegression, ValuHonorsBothRegisterQuotasAndAllDestinations) {
  wave_->halt();
  wave_ = cu_->dispatch_wf(0, 0, 16, 32);
  ASSERT_NE(wave_, nullptr);
  wave_->set_accum_offset(24); // v0-v23 plus a0-a7.
  constexpr uint32_t marker = 0xdeadbeef;
  const auto read = [&](unsigned reg) {
    return cu_->read_vgpr_storage(wave_->vgpr_alloc().base + reg, 0);
  };
  put(0, 1);
  put(1, marker);
  ASSERT_NO_FATAL_FAILURE(execute({0xd1191e01, 0x00020100})); // v_add_co_u32 v1, s[30:31], v0, v0
  EXPECT_EQ(read(1), marker);
  ASSERT_NO_FATAL_FAILURE(execute({0xd1190001, 0x00020100})); // s[0:1] is allocated.
  EXPECT_EQ(read(1), 2u);
  put(24, marker);
  ASSERT_NO_FATAL_FAILURE(execute({0x7e300300, 0})); // v_mov_b32 v24, v0
  EXPECT_EQ(read(24), marker);
  ASSERT_NO_FATAL_FAILURE(execute({0x7e020318, 0})); // v_mov_b32 v1, v24 reads v0.
  EXPECT_EQ(read(1), 1u);
  put(256 + 1, marker);
  put(256 + 12, marker);
  ASSERT_NO_FATAL_FAILURE(execute({0xd3d94001, 0x18000100})); // v_accvgpr_write_b32 a1, v0
  ASSERT_NO_FATAL_FAILURE(execute({0xd3d9400c, 0x18000100})); // v_accvgpr_write_b32 a12, v0
  EXPECT_EQ(read(256 + 1), 1u);
  EXPECT_EQ(read(256 + 12), marker);
  put(256 + 4, marker);
  put(256 + 8, marker);
  put(2, 0);
  // The four outputs at a[4:7] fit, those at a[8:11] do not.
  ASSERT_NO_FATAL_FAILURE(execute({0xd3c58004, 0x02020500}));
  ASSERT_NO_FATAL_FAILURE(execute({0xd3c58008, 0x02020500}));
  EXPECT_EQ(read(256 + 4), 0u);
  EXPECT_EQ(read(256 + 8), marker);

  put(0, 0x3f800000); // v0 and v1 are 1.0, stale v24 holds 2.0.
  put(1, 0x3f800000);
  put(24, 0x40000000);
  // v_mfma_f32_16x16x4f32 v[4:7], va, vb, 0. Both out-of-range inputs select v0.
  for (const auto source : {0x02020300u, 0x02020318u, 0x02023100u}) {
    put(4, marker);
    ASSERT_NO_FATAL_FAILURE(execute({0xd3c50004, source}));
    EXPECT_EQ(read(4), 0x40800000u);
  }
}

TEST_P(Cdna2VectorRegression, LegacyIntegerMadAndPackedSaturation) {
  put(0, 0xffff);
  put(1, 2);
  put(2, 0);
  wave_->set_exec(0x8000000000000001ULL);
  auto legacy = vop3(491);
  legacy[0] |= 1u << 15;
  check(legacy, 0x0000ffff);
  put(0, 0x7fff);
  legacy = vop3(492);
  legacy[0] |= 1u << 15;
  check(legacy, 0x00007fff);
  // V_PK_MUL_LO_U16 clamp and V_PK_SUB_U16 clamp use per-half saturation.
  put(0, 0x7fffffff);
  put(1, 0x08070605);
  check({0xd381c004, 0x18020300}, 0xffffffff);
  check({0xd38bc004, 0x18020300}, 0x77f8f9fa);
}

TEST_P(Cdna2VectorRegression, MadAndFmaUseDifferentDenormalAndZeroRules) {
  wave_->set_mode_raw(0xf0);
  put(0, 1); // Smallest positive F32 subnormal.
  put(1, 0x3f800000);
  put(2, 0);
  check(vop3(449), 0);
  check(vop3(459), 1);
  put(0, 0);
  put(1, 0x7f800000);
  put(2, 0x40400000);
  check(vop3(448), 0x40400000);
  // MI200's VOP3 OMOD enable still follows MODE even though MAD flushes its arithmetic.
  put(0, 0x3f800000);
  put(1, 0x40000000);
  put(2, 0x3f800000);
  check(vop3(449, 0, 1), 0x40400000);
  wave_->set_mode_raw(0);
  check(vop3(449, 0, 1), 0x40c00000);
  wave_->set_mode_raw(0xf0);
  // 1-2^-46 rounds to one before the subtraction; a fused operation keeps -2^-46.
  constexpr uint32_t x = 0x3f800001u, y = 0x3f7ffffeu, minus_one = 0xbf800000u;
  put(0, x);
  put(1, y);
  put(2, minus_one);
  check(vop3(449), 0);
  check(vop3(459), 0xa8800000);
  check({0x30080300u, minus_one}, 0); // MADAK v4,v0,v1,-1.
  put(1, minus_one);
  check({0x2e080300u, y}, 0); // MADMK v4,v0,y,v1.
  put(1, y);
  for (const auto &encoding : {std::array{0x2c080300u, 0u}, std::array{0xd1160004u, 0x00020300u}}) {
    put(4, minus_one);
    ASSERT_NO_FATAL_FAILURE(execute(encoding));
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0), 0u);
  }
}

TEST_P(Cdna2VectorRegression, HalfMadRetainsTheProductInF32) {
  // (256 + 2^-2) * (1 - 2^-10) - 256 = -2^-12 if fused, zero as separate half ops.
  wave_->set_mode_raw(0xf0);
  put(0, 0x5c01);
  put(1, 0x3bfe);
  put(2, 0xdc00);
  check(vop3(515), 0x8c00, 0);          // MAD_F16
  check(vop3(490), 0x8c00);             // MAD_LEGACY_F16
  check(vop3(518), 0x8c00, 0);          // FMA_F16
  check({0x4a080300u, 0xdc00}, 0x8c00); // MADAK_F16
  put(1, 0xdc00);
  check({0x48080300u, 0x3bfe}, 0x8c00); // MADMK_F16
  put(1, 0x3bfe);
  for (const auto &encoding : {std::array{0x46080300u, 0u}, std::array{0xd1230004u, 0x00020300u}}) {
    put(4, 0xdc00);
    ASSERT_NO_FATAL_FAILURE(execute(encoding));
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0), 0x8c00u);
  }
}

TEST_P(Cdna2VectorRegression, ClassCompareUsesExplicitDestinationAndExecuteMask) {
  constexpr uint64_t mask = 0x123456789abcdef0ULL;
  constexpr uint64_t old_vcc = 0xaabbccdd11223344ULL;
  put(0, 0x3f800000);
  put(1, 1u << 8); // Positive normal.
  wave_->set_exec(mask);
  wave_->set_vcc_raw(old_vcc);
  ASSERT_NO_FATAL_FAILURE(execute({0xd0110006u, 0x00020300u}));
  EXPECT_EQ(wave_->exec(), mask);
  EXPECT_EQ(wave_->vcc(), old_vcc);
  EXPECT_EQ(cu_->read_sgpr(wave_->sgpr_alloc().base + 6), uint32_t(mask));
  EXPECT_EQ(cu_->read_sgpr(wave_->sgpr_alloc().base + 7), uint32_t(mask >> 32));
  for (uint32_t word : {0x7e006a00u, 0xd1750000u}) {
    wave_->set_trapsts(0x9ff);
    ASSERT_NO_FATAL_FAILURE(execute({word, 0}));
    EXPECT_EQ(wave_->trapsts(), 0x980u);
  }
}

TEST_P(Cdna2VectorRegression, MatrixBroadcastUsesAdjacentBlocks) {
  // AMD's matrix instruction calculator (2ef91896) selects adjacent A blocks on gfx90a.
  // 4x4x1 F32, 16 blocks. In each pair of adjacent blocks, select the
  // first A block. All B entries are one, C is inline zero.
  for (unsigned lane = 0; lane < 64; ++lane) {
    cu_->write_vgpr(wave_->vgpr_alloc().base, lane, std::bit_cast<uint32_t>(float(lane / 4)));
  }
  put(1, 0x3f800000);
  ASSERT_NO_FATAL_FAILURE(execute({0xd3c20104, 0x02020300}));
  for (unsigned lane = 0; lane < 64; ++lane) {
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, lane),
              std::bit_cast<uint32_t>(float((lane / 4) & ~1u)));
  }
}

TEST_P(Cdna2VectorRegression, MatrixInlineMinusOneAndDenormals) {
  put(0, 0);
  put(1, 0);
  // V_MFMA_I32_16X16X16I8 with an integer -1 accumulator.
  ASSERT_NO_FATAL_FAILURE(execute({0xd3d50004, 0x03060300}));
  EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0), UINT32_MAX);

  // 16x16x4 F32, all A entries smallest subnormal, B = 1 and C = 0.
  put(0, 1);
  put(1, 0x3f800000);
  for (uint32_t mode : {0u, 0x30u}) {
    wave_->set_mode_raw(mode);
    ASSERT_NO_FATAL_FAILURE(execute({0xd3c50004, 0x02020300}));
    EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0), mode ? 4u : 0u);
  }
  // 16x16x4 F16, all packed A entries subnormal, both halves of B are 1.
  put(0, 0x00010001);
  put(1, 0x00010001);
  put(2, 0x3c003c00);
  put(3, 0x3c003c00);
  ASSERT_NO_FATAL_FAILURE(execute({0xd3c90004, 0x02020500}));
  EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0), 0u);
}

using LegacyMathRegression = NumericEncodingRegression;

TEST_P(LegacyMathRegression, LegacyMathDecodesAndExecutesBothForms) {
  const bool retired_sfu =
      GetParam() == rocjitsu::IsaFamily::Cdna3 || GetParam() == rocjitsu::IsaFamily::Cdna4;
  put(0, 0x3f800000);
  check(vop1(cdna4::kVExpLegacyF32Vop1), retired_sfu ? 0u : 0x40000000u);
  check(vop3(cdna4::kVExpLegacyF32Vop3), retired_sfu ? 0u : 0x40000000u);
  put(0, 0x40000000);
  check(vop1(cdna4::kVLogLegacyF32Vop1), retired_sfu ? 0u : 0x3f800000u);
  check(vop3(cdna4::kVLogLegacyF32Vop3), retired_sfu ? 0u : 0x3f800000u);
  wave_->set_mode_raw(3u << 4);
  put(0, 0xc3020000);
  check(vop1(cdna4::kVExpLegacyF32Vop1), retired_sfu ? 0x80000000u : 0u);
  check(vop3(cdna4::kVExpLegacyF32Vop3), retired_sfu ? 0x80000000u : 0u);
  put(0, 0xff800000);
  check(vop1(cdna4::kVExpLegacyF32Vop1), retired_sfu ? 0x80000000u : 0u);
  for (uint32_t zero : {0u, 0x80000000u}) {
    put(0, zero);
    check(vop1(cdna4::kVLogLegacyF32Vop1), retired_sfu ? zero : 0xff800000u);
    check(vop3(cdna4::kVLogLegacyF32Vop3), retired_sfu ? zero : 0xff800000u);
  }
}

// Both gfx950 (MI350X) and gfx1250 select B16 halves via OP_SEL[3:0] and preserve the
// unselected destination half; B32 writes the full 32-bit truth-table result.
TEST_P(NumericEncodingRegression, Bitop3TruthTableAndHalfPublication) {
  const bool is_cdna5 = GetParam() == rocjitsu::IsaFamily::Cdna5;
  constexpr uint32_t a = 0x1234abcdU, b = 0xff00aa55U, c = 0x55558888U;
  constexpr uint32_t initial = 0xa5a55a5aU;
  put(0, a);
  put(1, b);
  put(2, c);
  wave_->set_exec(0x3333333333333333ULL);
  auto select_half = [](uint32_t v, bool high) { return (v >> (high ? 16 : 0)) & 0xffffU; };
  for (bool half : {false, true}) {
    for (uint32_t table : {0x96U, 0xcaU}) {
      static constexpr uint8_t kOpsels[] = {0x0U, 0x1U, 0x2U, 0xdU, 0xfU};
      for (size_t opsel_idx = 0; opsel_idx < (half ? std::size(kOpsels) : 1U); ++opsel_idx) {
        const uint8_t opsel = kOpsels[opsel_idx];
        uint32_t result = 0;
        if (!half) {
          result = table == 0x96 ? a ^ b ^ c : (a & b) | (~a & c);
        } else {
          const uint32_t ha = select_half(a, (opsel & 1U) != 0);
          const uint32_t hb = select_half(b, (opsel & 2U) != 0);
          const uint32_t hc = select_half(c, (opsel & 4U) != 0);
          const uint32_t hres = (table == 0x96 ? ha ^ hb ^ hc : (ha & hb) | (~ha & hc)) & 0xffffU;
          result = (opsel & 8U) ? (initial & 0x0000ffffU) | (hres << 16)
                                : (initial & 0xffff0000U) | hres;
        }
        // Populate only encoding fields: ABS/NEG/OMOD encode the table, not source modifiers.
        auto encode = [&](auto inst, uint16_t op, uint32_t encoding) {
          inst.encoding = encoding;
          inst.op = op;
          inst.vdst = 4;
          if constexpr (requires { inst.op_sel = opsel; }) {
            inst.op_sel = opsel;
          } else {
            inst.opsel = opsel;
          }
          inst.src0 = 256;
          inst.src1 = 257;
          inst.src2 = 258;
          inst.omod = table >> 6;
          inst.abs = (table >> 3) & 7;
          inst.neg = table & 7;
          inst.clamp = 1;
          return std::bit_cast<std::array<uint32_t, 2>>(inst);
        };
        const auto words =
            is_cdna5 ? encode(cdna5::Vop3MachineInst{},
                              half ? cdna5::kVBitop3B16Vop3 : cdna5::kVBitop3B32Vop3, 0x35)
                     : encode(cdna4::Vop3MachineInst{},
                              half ? cdna4::kVBitop3B16Vop3 : cdna4::kVBitop3B32Vop3, 0x34);
        std::unique_ptr<Instruction> decoded(decode_valid(*decoder_, words.data()));
        ASSERT_NE(decoded, nullptr);
        ASSERT_NE(decoded->dst_operand(0), nullptr);
        EXPECT_EQ(decoded->dst_operand(0)->register_byte_mask(),
                  half ? ((opsel & 8U) ? 0xcU : 0x3U) : 0xfU);
        EXPECT_EQ(decoded->dst_operand(0)->preserve_unwritten_bytes(), half);
        wave_->set_trapsts(0x55U);
        check(words, result, initial);
        EXPECT_EQ(wave_->trapsts(), 0x55U);
      }
    }
  }
}

TEST_P(NumericEncodingRegression, PrngUsesFeedbackAndExecMask) {
  const bool is_cdna5 = GetParam() == rocjitsu::IsaFamily::Cdna5;
  constexpr std::array<std::array<uint32_t, 2>, 4> cases{{
      {0, 0},
      {1, 2},
      {0x80000000, 197},
      {0xffffffff, 0xffffff3b},
  }};
  for (uint64_t mask : {~uint64_t{0}, uint64_t{0x3333333333333333}}) {
    wave_->set_exec(mask);
    for (const auto &[input, expected] : cases) {
      put(0, input);
      wave_->set_trapsts(0x55U);
      check(vop1(is_cdna5 ? cdna5::kVPrngB32Vop1 : cdna4::kVPrngB32Vop1), expected);
      EXPECT_EQ(wave_->trapsts(), 0x55U);
      auto vop3_words = is_cdna5 ? cdna5::build_vop3(cdna5::kVPrngB32Vop3, {.vdst = 4, .src0 = 256})
                                 : vop3(cdna4::kVPrngB32Vop3);
      if (!is_cdna5) {
        auto inst = std::bit_cast<cdna4::Vop3MachineInst>(vop3_words);
        inst.clamp = 1;
        vop3_words = std::bit_cast<std::array<uint32_t, 2>>(inst);
      }
      check(vop3_words, expected);
      EXPECT_EQ(wave_->trapsts(), 0x55U);
    }
    if (!is_cdna5) {
      // MI350X qualifies V_PRNG_B32 across SDWA (BYTE_2) and DPP16 (quad_perm:[1,0,3,2])
      // without touching TRAPSTS.
      cdna4::Vop1VopSdwaMachineInst sdwa{};
      sdwa.encoding = 0x3f;
      sdwa.op = cdna4::kVPrngB32Vop1;
      sdwa.vdst = 4;
      sdwa.src0 = amdgpu::SRC_SDWA;
      sdwa.vsrc0 = 0;
      sdwa.dst_sel = amdgpu::sdwa::DWORD;
      sdwa.dst_unused = amdgpu::sdwa::UNUSED_PAD;
      sdwa.src0_sel = amdgpu::sdwa::BYTE_2;
      put(0, 0x12803456U);
      wave_->set_trapsts(0x55U);
      check(std::bit_cast<std::array<uint32_t, 2>>(sdwa), 0x00000100U);
      EXPECT_EQ(wave_->trapsts(), 0x55U);

      auto dpp = std::bit_cast<cdna4::Vop1VopDppMachineInst>(std::array{
          cdna4::build_vop1(cdna4::kVPrngB32Vop1, {.src0 = amdgpu::SRC_DPP, .vdst = 4})[0], 0u});
      dpp.vsrc0 = 0;
      dpp.dpp_ctrl = 0xb1; // quad_perm:[1,0,3,2].
      dpp.bank_mask = dpp.row_mask = 15;
      const auto words = std::bit_cast<std::array<uint32_t, 2>>(dpp);
      put(4, 0xdeadbeef);
      for (unsigned lane = 0; lane < wave_->wf_size(); ++lane) {
        cu_->write_vgpr(wave_->vgpr_alloc().base, lane, cases[lane % cases.size()][0]);
      }
      wave_->set_trapsts(0x55U);
      std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
      ASSERT_NE(instruction, nullptr);
      ASSERT_TRUE(cu_->execute_instruction(instruction.get(), *wave_).succeeded());
      EXPECT_EQ(wave_->trapsts(), 0x55U);
      for (unsigned lane = 0; lane < wave_->wf_size(); ++lane) {
        EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, lane),
                  mask & (uint64_t{1} << lane) ? cases[(lane ^ 1) % cases.size()][1] : 0xdeadbeefu)
            << "lane=" << lane;
      }
      continue;
    }

    // Distinct per-lane inputs distinguish source permutation from ignored DPP.
    // The partial EXEC mask keeps each selected source/destination pair active.
    auto dpp = std::bit_cast<cdna5::Vop1VopDpp16MachineInst>(std::array{
        cdna5::build_vop1(cdna5::kVPrngB32Vop1, {.src0 = amdgpu::SRC_DPP, .vdst = 4})[0], 0u});
    dpp.dpp_ctrl = 0xb1; // quad_perm:[1,0,3,2].
    dpp.bank_mask = dpp.row_mask = 15;
    auto dpp8 = std::bit_cast<cdna5::Vop1VopDpp8MachineInst>(std::array{
        cdna5::build_vop1(cdna5::kVPrngB32Vop1, {.src0 = amdgpu::SRC_DPP8_FI_0, .vdst = 4})[0],
        0u});
    dpp8.lane_sel_0 = 1;
    dpp8.lane_sel_1 = 0;
    dpp8.lane_sel_2 = 3;
    dpp8.lane_sel_3 = 2;
    dpp8.lane_sel_4 = 5;
    dpp8.lane_sel_5 = 4;
    dpp8.lane_sel_6 = 7;
    dpp8.lane_sel_7 = 6;
    for (const auto &words : {std::bit_cast<std::array<uint32_t, 2>>(dpp),
                              std::bit_cast<std::array<uint32_t, 2>>(dpp8)}) {
      put(4, 0xdeadbeef);
      for (unsigned lane = 0; lane < wave_->wf_size(); ++lane) {
        cu_->write_vgpr(wave_->vgpr_alloc().base, lane, cases[lane % cases.size()][0]);
      }
      std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
      ASSERT_NE(instruction, nullptr);
      ASSERT_TRUE(cu_->execute_instruction(instruction.get(), *wave_).succeeded());
      for (unsigned lane = 0; lane < wave_->wf_size(); ++lane) {
        EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, lane),
                  mask & (uint64_t{1} << lane) ? cases[(lane ^ 1) % cases.size()][1] : 0xdeadbeefu)
            << "lane=" << lane << " selector=" << (words[0] & 0x1ff);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Legacy, LegacyMathRegression,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4));

INSTANTIATE_TEST_SUITE_P(Cdna, NumericEncodingRegression,
                         testing::Values(rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5));

// Packed FMA and accumulator encodings share arithmetic but differ in operand and OMOD controls.
using OlderPackedFma = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(OlderProfiles, OlderPackedFma,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                         rocjitsu::IsaFamily::Rdna3_5));

TEST_P(OlderPackedFma, ArithmeticAndOperandControls) {
  const auto arch = GetParam();
  const bool cdna = arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2;
  for (unsigned width : {32U, 64U}) {
    if (cdna && width == 32) {
      continue;
    }
    wave_->halt();
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, width);
    ASSERT_NE(wave_, nullptr);
    const uint64_t exec_mask = 1ULL | (1ULL << (width - 1));
    wave_->set_exec(exec_mask);
    for (unsigned form : {0U, 1U, 2U}) {
      if (form == 2 && !cdna) {
        continue;
      }
      const uint32_t prefix = cdna ? 0xd3800000U : 0xcc000000U;
      const std::array<uint32_t, 2> words =
          form == 0   ? std::array<uint32_t, 2>{prefix | 0x000e4004U, 0x1c0a0300U}
          : form == 1 ? std::array<uint32_t, 2>{0x78080300U, 0U}
                      : std::array<uint32_t, 2>{0xd13c0004U, 0x00020300U};
      const auto execute = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t expected) {
        put(0, a);
        put(1, b);
        put(2, c);
        wave_->set_trapsts(0x20);
        check(words, expected, c);
        EXPECT_EQ(wave_->trapsts(), 0x20U);
      };
      wave_->set_mode_raw(0xc0);
      execute(0x40003c00, 0x44004200, 0x46004500, 0x4b004800); // {1*3+5, 2*4+6}.
      execute(0x3c013c01, 0x3bff3bff, 0xbc00bc00, 0x0ffe0ffe); // Fused cancellation.
      wave_->set_mode_raw(0xc4); // Upward rounding must reach each packed destination.
      execute(0x3c003c00, 0x3c003c00, 0x10001000, 0x3c013c01);
      wave_->set_mode_raw(0xc0);
      if (form == 0) {
        put(0, 0x40003c00);
        put(1, 0x44004200);
        put(2, 0x46004500);
        check({(words[0] | (1U << 11)) & ~(1U << 14), words[1]}, 0x4a804980);
        check({words[0] | (2U << 8), words[1] | (4U << 29)}, 0xc000c000);
        // The destination may overlap A; inputs must be acquired before either half is stored.
        const std::array<uint32_t, 2> aliased{words[0], (words[1] & ~0x1ffU) | 260U};
        check(aliased, 0x4b004800, 0x40003c00);
      } else if (form == 2) {
        put(0, 0x40003c00);
        put(1, 0x44004200);
        for (uint32_t mode : {0U, 0x200U}) {
          wave_->set_mode_raw(mode); // IEEE gates the encoded OMOD multiplier.
          check({words[0], words[1] | (1U << 27)}, mode ? 0x4b004800U : 0x4f004c00U, 0x46004500);
        }
      }
    }
  }
}

TEST_P(OlderPackedFma, StrictQualificationAndEmptyExec) {
  using amdgpu::ArithmeticSemantics;
  const auto arch = GetParam();
  const bool cdna = arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2;
  for (auto semantics :
       {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort,
        ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
    wave_->halt();
    cu_->restore_arithmetic_policy({semantics});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, 64);
    ASSERT_NE(wave_, nullptr);
    for (bool accumulate : {false, true}) {
      for (uint64_t exec_mask : {0ULL, 1ULL}) {
        put(0, 0x3c003c00);
        put(1, 0x40004000);
        put(2, 0x3c003c00);
        put(4, 0x3c003c00);
        wave_->set_exec(exec_mask);
        wave_->set_mode_raw(0xc0);
        const std::array<uint32_t, 2> words =
            accumulate ? std::array<uint32_t, 2>{0x78080300, 0}
                       : std::array<uint32_t, 2>{(cdna ? 0xd38e4004U : 0xcc0e4004U), 0x1c0a0300};
        std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
        ASSERT_NE(instruction, nullptr);
        const bool reject = exec_mask && cdna &&
                            (semantics == ArithmeticSemantics::BitExactStrictWithFpStatus ||
                             semantics == ArithmeticSemantics::BitExactStrict);
        EXPECT_EQ(cu_->execute_instruction(instruction.get(), *wave_).failed(), reject);
        EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0),
                  exec_mask && !reject ? 0x42004200U : 0x3c003c00U);
      }
    }
  }
}

// Retained CDNA users still narrow an FP32 intermediate after the shared-helper cleanup.
TEST_P(LegacyMathRegression, MixedHalfIntermediateGuestRounding) {
  put(0, 0x3f801000); // Halfway between FP16 1 and its next representable value.
  put(1, 0x3f800000);
  put(2, 0);
  wave_->set_exec(0x8000000000000001ULL);
  for (uint32_t rounding = 0; rounding < 4; ++rounding) {
    wave_->set_mode_raw(0xf0U | (rounding << 2));
    const uint32_t half = rounding == 1 ? 0x3c01 : 0x3c00;
    check({0xd3a10004, 0x040a0300}, 0xdead0000U | half);
    check({0xd3a20004, 0x040a0300}, (half << 16) | 0xbeefU);
  }
}

// Mixed Radeon FMA preserves each source format and the unselected result half.
using OlderRadeonMixed = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(OlderProfiles, OlderRadeonMixed,
                         testing::Values(rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                         rocjitsu::IsaFamily::Rdna3_5));

TEST_P(OlderRadeonMixed, ArithmeticAndSourceFormats) {
  for (unsigned width : {32U, 64U}) {
    wave_->halt();
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, width);
    ASSERT_NE(wave_, nullptr);
    wave_->set_exec(1ULL | (1ULL << (width - 1)));
    for (unsigned destination : {0U, 1U, 2U}) {
      const uint32_t opcode = 0xcc200004U | (destination << 16);
      const auto expected = [destination](uint32_t word, uint16_t half, uint32_t initial) {
        return destination == 0   ? word
               : destination == 1 ? (initial & 0xffff0000U) | half
                                  : (initial & 0xffffU) | (uint32_t(half) << 16);
      };
      wave_->set_mode_raw(0);
      for (bool alias : {false, true}) {
        for (bool high_and_negative : {false, true}) {
          put(0, 0x40003c00); // Two possible FP16 A values, 1 and 2.
          put(1, 0xc0400000); // ABS_B makes this 3.
          put(2, 0x40a00000); // FP32 addend 5.
          const uint32_t initial = alias ? 0x40003c00U : 0xdeadbeefU;
          const uint32_t word0 = opcode | (2U << 8) | (high_and_negative ? 1U << 11 : 0);
          const uint32_t word1 = (alias ? 260U : 256U) | (257U << 9) | (258U << 18) | (1U << 27) |
                                 (high_and_negative ? 1U << 29 : 0);
          check({word0, word1},
                expected(high_and_negative ? 0xbf800000U : 0x41000000U,
                         high_and_negative ? 0xbc00U : 0x4800U, initial),
                initial);
        }
      }
      // With both input denormal fields clear, the selected format flushes its input.
      put(0, 1);
      put(1, 0x4b800000); // FP16 A is the smallest subnormal.
      put(2, 0);
      check({opcode, 0x0c0a0300}, expected(0, 0, 0xdeadbeef));
      put(1, 0x7e800000); // Now A is FP32 subnormal in the same raw word.
      check({opcode, 0x040a0300}, expected(0, 0, 0xdeadbeef));
      wave_->set_mode_raw(destination ? 4 : 1); // Destination-specific upward rounding.
      put(0, 0x3f800000);
      put(1, 0x3f800000);
      put(2, destination ? 0x3a000000 : 0x33800000);
      check({opcode, 0x040a0300}, expected(0x3f800001, 0x3c01, 0xdeadbeef));
      // Use the library's established first-source NaN policy rather than host FMA ordering.
      put(0, 0x7fc12000);
      put(1, 0xffc24000);
      put(2, 0);
      check({opcode, 0x040a0300}, expected(0x7fc12000, 0x7e09, 0xdeadbeef));
    }
  }
}

TEST_P(OlderRadeonMixed, StrictQualificationAndEmptyExec) {
  using amdgpu::ArithmeticSemantics;
  for (auto semantics :
       {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort,
        ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
    wave_->halt();
    cu_->restore_arithmetic_policy({semantics});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, 64);
    ASSERT_NE(wave_, nullptr);
    for (uint64_t exec_mask : {0ULL, 1ULL}) {
      put(0, 0x3f800000);
      put(1, 0x40000000);
      put(2, 0x3f800000);
      put(4, 0xdeadbeef);
      wave_->set_exec(exec_mask);
      wave_->set_mode_raw(0xf0);
      wave_->set_trapsts(0x55);
      const std::array<uint32_t, 2> words{0xcc200004, 0x040a0300};
      std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
      ASSERT_NE(instruction, nullptr);
      ASSERT_TRUE(cu_->execute_instruction(instruction.get(), *wave_).succeeded());
      EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0),
                exec_mask ? 0x40400000U : 0xdeadbeefU);
      EXPECT_EQ(wave_->trapsts(), 0x55U);
    }
  }
}

// gfx1250 shares RDNA4's mixed-FMA values but not its exception-status qualification.
using Cdna5Mixed = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(Gfx1250, Cdna5Mixed, testing::Values(rocjitsu::IsaFamily::Cdna5));

// The decoded path chooses the entry point, so only it can witness the architecture split: RDNA4
// reaches the qualified _gfx12 mixed FMA while gfx1250 must reach the isolated _gfx1250 one and
// refuse an explicit FP-status request without writing the destination or EXCP state. Every other
// mode still executes and keeps the inherited RDNA4 value.
TEST_P(Cdna5Mixed, RejectsExplicitFpStatusWithoutDisturbingState) {
  using amdgpu::ArithmeticSemantics;
  for (uint16_t opcode :
       {cdna5::kVFmaMixF32Vop3p, cdna5::kVFmaMixloF16Vop3p, cdna5::kVFmaMixhiF16Vop3p}) {
    const uint32_t result = opcode == cdna5::kVFmaMixF32Vop3p     ? 0x40400000U
                            : opcode == cdna5::kVFmaMixloF16Vop3p ? 0xdead4200U
                                                                  : 0x4200beefU;
    for (auto semantics :
         {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort,
          ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
      wave_->halt();
      cu_->restore_arithmetic_policy({semantics});
      wave_ = cu_->dispatch_wf(0, 0, 106, 256);
      ASSERT_NE(wave_, nullptr);
      for (uint64_t exec_mask : {0ULL, 1ULL}) {
        SCOPED_TRACE(testing::Message() << "opcode=" << opcode << " semantics=" << int(semantics)
                                        << " exec=" << exec_mask);
        put(0, 0x3f800000);
        put(1, 0x40000000);
        put(2, 0x3f800000);
        put(4, 0xdeadbeef);
        wave_->set_exec(exec_mask);
        wave_->set_mode_raw(0xf0);
        wave_->set_trapsts(0x55);
        const auto words =
            cdna5::build_vop3p(opcode, {.vdst = 4, .src0 = 256, .src1 = 257, .src2 = 258});
        std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
        ASSERT_NE(instruction, nullptr);
        const bool reject =
            exec_mask && semantics == ArithmeticSemantics::BitExactStrictWithFpStatus;
        EXPECT_EQ(cu_->execute_instruction(instruction.get(), *wave_).failed(), reject);
        EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0),
                  exec_mask && !reject ? result : 0xdeadbeefU);
        EXPECT_EQ(wave_->trapsts(), 0x55U);
      }
    }
  }
}

// gfx90a MAD MIX retains an FP32 intermediate before optional half narrowing.
using Cdna2Mixed = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(Gfx90a, Cdna2Mixed, testing::Values(rocjitsu::IsaFamily::Cdna2));

TEST_P(Cdna2Mixed, ArithmeticAndPreservedStorage) {
  wave_->set_exec(0x8000000000000001ULL);
  for (unsigned output : {0U, 1U, 2U}) {
    const uint32_t opcode = 0xd3a00004U | (output << 16);
    const auto expected = [output](uint32_t word, uint16_t half, uint32_t initial) {
      return output == 0   ? word
             : output == 1 ? (initial & 0xffff0000U) | half
                           : (initial & 0xffffU) | (uint32_t(half) << 16);
    };
    for (bool alias : {false, true}) {
      wave_->set_mode_raw(0);
      put(0, 0x40003c00); // High FP16 A is two.
      put(1, 0xc0400000); // ABS_B selects three.
      put(2, 0x40a00000); // NEG_A makes -2 * 3 + 5 equal -1.
      const uint32_t initial = alias ? 0x40003c00U : 0xdeadbeefU;
      check({opcode | (1U << 11) | (2U << 8),
             (alias ? 260U : 256U) | (257U << 9) | (258U << 18) | (1U << 27) | (1U << 29)},
            expected(0xbf800000, 0xbc00, initial), initial);
    }
    // Unlike guest-controlled FMA, MAD MIX ignores FP32 rounding and denormals.
    put(0, 1);
    put(1, 0x7e800000); // Smallest FP32 * 2^126 = 2^-23, half encoding two.
    put(2, 0);
    wave_->set_mode_raw(0);
    check({opcode, 0x040a0300}, expected(0x34000000, 2, 0xdeadbeef));
    put(0, 0x3f800000);
    put(1, 0x3f800000);
    put(2, output ? 0x3a000000 : 0x33800000);
    wave_->set_mode_raw(1U | (1U << 2));
    check({opcode, 0x040a0300}, expected(0x3f800000, 0x3c01, 0xdeadbeef));
    // CLAMP precedes half narrowing, and preserves the unselected half.
    put(0, 0x40000000);
    put(2, 0);
    check({opcode | 0x8000U, 0x040a0300}, expected(0x3f800000, 0x3c00, 0xdeadbeef));
  }
}

TEST_P(Cdna2Mixed, SemanticsAndEmptyExec) {
  using amdgpu::ArithmeticSemantics;
  for (auto semantics :
       {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort,
        ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
    wave_->halt();
    cu_->restore_arithmetic_policy({semantics});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256);
    ASSERT_NE(wave_, nullptr);
    for (uint64_t exec_mask : {0ULL, 1ULL}) {
      put(0, 0x3f800000);
      put(1, 0x40000000);
      put(2, 0x3f800000);
      put(4, 0xdeadbeef);
      wave_->set_exec(exec_mask);
      wave_->set_mode_raw(0xf0);
      const std::array<uint32_t, 2> words{0xd3a00004, 0x040a0300};
      std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
      ASSERT_NE(instruction, nullptr);
      const bool reject =
          exec_mask && (semantics == ArithmeticSemantics::BitExactStrict ||
                        semantics == ArithmeticSemantics::BitExactStrictWithFpStatus);
      EXPECT_EQ(cu_->execute_instruction(instruction.get(), *wave_).failed(), reject);
      EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0),
                exec_mask && !reject ? 0x40400000U : 0xdeadbeefU);
    }
  }
}

// gfx908 MIX rounds to guest FP32 before independently rounded half output.
using Cdna1Mixed = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(Gfx908, Cdna1Mixed, testing::Values(rocjitsu::IsaFamily::Cdna1));

TEST_P(Cdna1Mixed, ArithmeticAndPreservedStorage) {
  wave_->set_exec(0x8000000000000001ULL);
  for (unsigned output : {0U, 1U, 2U}) {
    const uint32_t opcode = 0xd3a00004U | (output << 16);
    const auto expected = [output](uint32_t word, uint16_t half, uint32_t initial) {
      return output == 0   ? word
             : output == 1 ? (initial & 0xffff0000U) | half
                           : (initial & 0xffffU) | (uint32_t(half) << 16);
    };
    for (bool alias : {false, true}) {
      wave_->set_mode_raw(0);
      put(0, 0x40003c00); // High FP16 A is two.
      put(1, 0xc0400000); // ABS_B selects three.
      put(2, 0x40a00000); // NEG_A makes -2 * 3 + 5 equal -1.
      const uint32_t initial = alias ? 0x40003c00U : 0xdeadbeefU;
      check({opcode | (1U << 11) | (2U << 8),
             (alias ? 260U : 256U) | (257U << 9) | (258U << 18) | (1U << 27) | (1U << 29)},
            expected(0xbf800000, 0xbc00, initial), initial);
    }
    // Guest FP32 denormal controls apply to the intermediate.
    put(0, 1);
    put(1, 0x7e800000); // Smallest FP32 * 2^126 = 2^-23, half encoding two.
    put(2, 0);
    wave_->set_mode_raw(0);
    check({opcode, 0x040a0300}, expected(0, 0, 0xdeadbeef));
    put(0, 0x3f800000);
    put(1, 0x3f800000);
    put(2, output ? 0x3a000000 : 0x33800000);
    wave_->set_mode_raw(1U | (1U << 2));
    check({opcode, 0x040a0300}, expected(0x3f800001, 0x3c01, 0xdeadbeef));
    if (output) {
      // A tie in FP32 becomes a value above the FP16 midpoint only with ROUND32=up.
      put(0, 0x3f801000);
      put(2, 0x33800000);
      wave_->set_mode_raw(0);
      check({opcode, 0x040a0300}, expected(0, 0x3c00, 0xdeadbeef));
      wave_->set_mode_raw(1);
      check({opcode, 0x040a0300}, expected(0, 0x3c01, 0xdeadbeef));
    }
    // Half inputs survive independently of guest FP32 input flushing.
    put(0, 1);
    put(1, 0x4b800000);
    put(2, 0);
    wave_->set_mode_raw(0);
    check({opcode, 0x0c0a0300}, expected(0x3f800000, 0x3c00, 0xdeadbeef));
    // FP32 IEEE=0 preserves signaling; narrowing explicitly quiets the half result.
    put(0, 0x7f812345);
    put(1, 0x3f800000);
    check({opcode, 0x040a0300}, expected(0x7f812345, 0x7e09, 0xdeadbeef));
    // CLAMP precedes half narrowing, and preserves the unselected half.
    put(0, 0x40000000);
    put(2, 0);
    check({opcode | 0x8000U, 0x040a0300}, expected(0x3f800000, 0x3c00, 0xdeadbeef));
  }
}

TEST_P(Cdna1Mixed, SemanticsAndEmptyExec) {
  using amdgpu::ArithmeticSemantics;
  for (auto semantics :
       {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort,
        ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
    wave_->halt();
    cu_->restore_arithmetic_policy({semantics});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256);
    ASSERT_NE(wave_, nullptr);
    for (uint64_t exec_mask : {0ULL, 1ULL}) {
      put(0, 0x3f800000);
      put(1, 0x40000000);
      put(2, 0x3f800000);
      put(4, 0xdeadbeef);
      wave_->set_exec(exec_mask);
      wave_->set_mode_raw(0xf0);
      const std::array<uint32_t, 2> words{0xd3a00004, 0x040a0300};
      std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
      ASSERT_NE(instruction, nullptr);
      const bool reject =
          exec_mask && (semantics == ArithmeticSemantics::BitExactStrict ||
                        semantics == ArithmeticSemantics::BitExactStrictWithFpStatus);
      EXPECT_EQ(cu_->execute_instruction(instruction.get(), *wave_).failed(), reject);
      EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0),
                exec_mask && !reject ? 0x40400000U : 0xdeadbeefU);
    }
  }
}

using Rdna2NumericEncoding = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(Rdna2, Rdna2NumericEncoding, testing::Values(rocjitsu::IsaFamily::Rdna2));

TEST_P(LegacyMathRegression, UnsignedHalfwordProductClampFollowsTheVop3AndSdwaPolicy) {
  const bool saturates = GetParam() == rocjitsu::IsaFamily::Cdna3;
  put(0, 0xffff);
  put(1, 32);
  for (const uint32_t clamp : {0u, 1u}) {
    const uint32_t expected = clamp && saturates ? 0xffffu : 0xffe0u;
    check({0xd1290004u | (clamp << 15), 0x00020300}, expected, 0); // VOP3
    check({0x520802f9, 0x04040400u | (clamp << 13)}, expected, 0); // SDWA, WORD_0, PAD
  }
}

// LLVM's gfx1030 encoding selects each high source half and preserves D's low half.
TEST_P(Rdna2NumericEncoding, TernaryIntegerSelectionHonorsHighHalf) {
  put(0, 0x00030009);
  put(1, 0x00040002);
  put(2, 0x00050001);
  wave_->set_exec(1ULL | (1ULL << (wave_->wf_size() - 1)));
  check({0xd7527804U, 0x040a0300U}, 0x0003beefU);
}

TEST_P(Rdna2NumericEncoding, ClampWrapsUnsignedHalfwordProductsAndSaturatesDifferences) {
  put(0, 0xffff);
  put(1, 32);
  check({0xd7050004, 0x02020300}, 0xdeadffe0); // v_mul_lo_u16
  check({0xd7058004, 0x02020300}, 0xdeadffe0); // v_mul_lo_u16 clamp
  put(0, 0x8000ffff);
  put(1, 0x00030020);
  check({0xcc01c004, 0x18020300}, 0x8000ffe0); // v_pk_mul_lo_u16 clamp
  put(0, 0x7fffffff);
  put(1, 0x08070605);
  check({0xcc0bc004, 0x1a020300}, 0x77f8f9fa); // v_pk_sub_u16 clamp
  put(0, 0x00010001);
  check({0xcc0bc004, 0x1a020300}, 0);
}

TEST_P(Rdna2NumericEncoding, LegacyFmaAndSdwaRounding) {
  put(0, 0);
  put(1, 0x7f800000);
  put(2, 0x40400000);
  check({0xd5400004, 0x040a0300}, 0x40400000); // v_fma_legacy_f32 0*inf+3
  wave_->set_mode_raw(0);
  put(0, 0x7bff);
  put(1, 0x7bff);
  // v_add_f16_sdwa div:2 dst_sel:WORD_0 dst_unused:UNUSED_PAD; GFX10 rounds before OMOD.
  check({0x640802f9, 0x0404c400}, 0x7c00);
}

TEST_P(Rdna2NumericEncoding, HalfOverflowFollowsGuestRoundingBeforeSaturation) {
  // Add each magnitude to 65504, the largest finite half. Each mask names the
  // modes that overflow (nearest-even, up, down, zero) for either result sign.
  struct Case {
    uint16_t addend;
    uint8_t positive_overflow;
    uint8_t negative_overflow;
  };
  constexpr Case cases[] = {
      {0x0000, 0, 0},     // exact maximum
      {0x3c00, 0x2, 0x4}, // +1: below halfway
      {0x4c00, 0x3, 0x5}, // +16: nearest-even carries
      {0x4fc0, 0x3, 0x5}, // +31: inward rounding still fits
      {0x5000, 0xf, 0xf}, // +32: even truncation needs exponent 16
  };
  for (uint32_t width : {32u, 64u}) {
    wave_->halt();
    cu_->restore_arithmetic_policy({amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, width);
    ASSERT_NE(wave_, nullptr);
    wave_->set_exec(uint64_t{1} << (width - 1));
    for (uint32_t mode = 0; mode < 4; ++mode) {
      for (bool negative : {false, true}) {
        const uint16_t sign = negative ? 0x8000 : 0;
        put(0, sign | 0x7bff);
        for (const Case &c : cases) {
          put(1, sign | c.addend);
          const bool overflow =
              (negative ? c.negative_overflow : c.positive_overflow) & (1u << mode);
          const bool infinity = overflow && (mode == 0 || mode == (negative ? 2u : 1u));
          const uint32_t flags = (overflow ? 1u << 3 : 0u) | (c.addend ? 1u << 5 : 0u);
          for (bool saturate : {false, true}) {
            for (uint32_t dx10 : {0u, 1u << 8}) {
              wave_->set_mode_raw((mode << 2) | dx10 |
                                  (saturate ? amdgpu::Wavefront::FP16_OVFL_BIT : 0u));
              const uint16_t raw = sign | (infinity && !saturate ? 0x7c00 : 0x7bff);
              SCOPED_TRACE(testing::Message() << "width=" << width << " round=" << mode
                                              << " negative=" << negative << " addend=" << c.addend
                                              << " saturate=" << saturate << " dx10=" << dx10);
              for (uint32_t seed : {0u, 0x40u}) {
                wave_->set_trapsts(seed);
                check({0x64080300, 0}, 0xdead0000u | raw); // v_add_f16_e32 v4,v0,v1
                EXPECT_EQ(wave_->trapsts(), seed | (dx10 ? 0u : flags));
                // gfx1036 d5328004:02020300 clamps the result and preserves both status seeds.
                wave_->set_trapsts(seed);
                check({0xd5328004, 0x02020300}, 0xdead0000u | (negative ? 0u : 0x3c00u));
                EXPECT_EQ(wave_->trapsts(), seed);
              }
            }
          }
        }
      }
    }
  }
}

TEST_P(Rdna2NumericEncoding, HalfUnderflowUsesTininessAfterGuestRounding) {
  struct Case {
    uint16_t lhs, rhs;
    bool exact;
  };
  constexpr Case cases[] = {
      {0x0400, 0x3800, true},  // An exact subnormal product.
      {0x0575, 0x39dd, false}, // Above the unbounded-exponent rounding midpoint.
      {0x04c0, 0x3abc, false}, // Below it.
  };
  for (uint32_t mode = 0; mode < 4; ++mode) {
    wave_->set_mode_raw((3u << 6) | (mode << 2)); // Preserve input and output denormals.
    for (const Case &c : cases) {
      for (bool negative : {false, true}) {
        SCOPED_TRACE(testing::Message() << "round=" << mode << " negative=" << negative
                                        << " lhs=" << c.lhs << " rhs=" << c.rhs);
        const uint16_t sign = negative ? 0x8000 : 0;
        put(0, sign | c.lhs);
        put(1, c.rhs);
        const bool rounds_up = mode == 0 || mode == (negative ? 2u : 1u);
        const uint16_t magnitude = c.exact ? 0x0200 : rounds_up ? 0x0400 : 0x03ff;
        wave_->set_trapsts(0);
        check({0x6a080300, 0}, 0xdead0000u | sign | magnitude); // v_mul_f16_e32 v4,v0,v1
        EXPECT_EQ(wave_->trapsts(), 0u);
      }
    }
  }
  // An exact minimum subnormal times one separates MODE input and output flushing.
  put(0, 1);
  put(1, 0x3c00);
  for (uint32_t denorm = 0; denorm < 4; ++denorm) {
    wave_->set_mode_raw(denorm << 6);
    wave_->set_trapsts(0);
    check({0x6a080300, 0}, 0xdead0000u | (denorm == 3 ? 1u : 0u));
    EXPECT_EQ(wave_->trapsts(), 0u);
  }
}

TEST_P(Rdna2NumericEncoding, DirectLdsBroadcastUsesM0TypeAndWaveAllocation) {
  wave_->set_lds_base(256);
  wave_->set_lds_size(256);
  wave_->lds().write32(256 + 64, 0x7654ff80);
  for (const auto &[type, expected] : std::array<std::pair<uint32_t, uint32_t>, 5>{
           {{0, 0x80}, {1, 0xff80}, {2, 0x7654ff80}, {4, 0xffffff80}, {5, 0xffffff80}}}) {
    wave_->set_m0((type << 16) | 64);
    check({0x7e0802fe, 0}, expected); // v_mov_b32 v4,src_lds_direct
    const std::array<uint32_t, 2> words = {0xd7600000, 0x02010afe};
    std::unique_ptr<Instruction> lane_read(decode_valid(*decoder_, words.data()));
    ASSERT_NE(lane_read, nullptr);
    ASSERT_TRUE(cu_->execute_instruction(lane_read.get(), *wave_).succeeded());
    EXPECT_EQ(cu_->read_sgpr(wave_->sgpr_alloc().base), expected);
  }
  wave_->lds().write32(512, 0x12345678);
  wave_->set_m0((2u << 16) | 256);
  check({0x7e0802fe, 0}, 0);
}

TEST_P(Cdna2VectorRegression, HalfMadGuestModesAndMaskedWrites) {
  wave_->set_exec(1ULL | (1ULL << 63));
  for (uint32_t round = 0; round < 4; ++round) {
    // The Loose fallback rounds the FP32 intermediate to nearest.
    wave_->set_mode_raw(0xf0 | (round << 2));
    wave_->set_trapsts(0x80000000);
    put(0, 0x3c00);
    put(1, 0x3c00);
    put(2, 0x1000);
    check(vop3(515), 0x3c00, 0);
    EXPECT_EQ(wave_->trapsts(), 0x80000000U);
  }
  wave_->set_mode_raw(0xf0);
  put(0, 1);
  put(1, 0x3c00);
  put(2, 0);
  check(vop3(515), 1, 0);
}

// Exercise the migrated fused forms; gfx90a MAD/MAC deliberately stays separate.
using OlderHalfFma = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(OlderProfiles, OlderHalfFma,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                         rocjitsu::IsaFamily::Rdna3_5));

TEST_P(OlderHalfFma, FusedFormsGuestRoundingAndHalfWrites) {
  const auto arch = GetParam();
  const bool cdna = arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2;
  const bool gfx1150 = arch == rocjitsu::IsaFamily::Rdna3_5;
  const uint32_t prefix = cdna ? 0xd0000000U : 0xd4000000U;
  // VOP3 opcodes differ; VOP2 FMAC/FMA literal encodings agree across these Radeon profiles.
  const uint32_t fma_opcode = cdna ? 518 : gfx1150 ? 584 : 843;
  struct Form {
    std::array<uint32_t, 2> words;
    uint32_t b = 0x3c00, initial = 0xdeadbeef;
    bool clears_high = false;
  };
  const auto vop3_form = [&](uint32_t opcode, bool accumulate, bool clears_high) {
    return Form{{prefix | (opcode << 16) | 4, 256U | (257U << 9) | (accumulate ? 0 : 258U << 18)},
                0x3c00,
                accumulate ? 0xdead0001U : 0xdeadbeefU,
                clears_high};
  };
  std::vector<Form> forms = {vop3_form(fma_opcode, false, false)};
  if (cdna) {
    forms.push_back(vop3_form(494, false, true)); // FMA_LEGACY_F16
    if (arch == rocjitsu::IsaFamily::Cdna1) {
      forms.push_back(vop3_form(291, true, true)); // Fused MAC_F16 VOP3, unlike gfx90a.
      // MI100 clears VDST[31:16] for v_mac_f16_e32 as for the VOP3 form.
      forms.push_back({{(35U << 25) | (4U << 17) | (1U << 9) | 256U, 0},
                       0x3c00,
                       0xdead0001,
                       true}); // MAC_F16 VOP2
    }
  } else {
    forms.push_back(vop3_form(310, true, false)); // FMAC_F16 VOP3
    forms.push_back(
        {{(54U << 25) | (4U << 17) | (1U << 9) | 256U, 0}, 0x3c00, 0xdead0001}); // FMAC_F16 VOP2
    forms.push_back(
        {{(55U << 25) | (4U << 17) | (1U << 9) | 256U, 0x3c00}, 1}); // FMAMK_F16: A * literal + B
    forms.push_back({{(56U << 25) | (4U << 17) | (1U << 9) | 256U, 1}}); // FMAAK_F16
  }
  for (uint32_t width : {32u, 64u}) {
    if (cdna && width != 64) {
      continue;
    }
    wave_->halt();
    // CDNA native FMA has no qualified status model; Radeon forms report in mode 3.
    cu_->restore_arithmetic_policy({cdna
                                        ? amdgpu::ArithmeticSemantics::BitExactBestEffort
                                        : amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, width);
    ASSERT_NE(wave_, nullptr);
    wave_->set_exec(1ULL | (1ULL << (width - 1)));
    for (uint32_t rounding = 0; rounding < 4; ++rounding) {
      wave_->set_mode_raw(0xc0 | (rounding << 2)); // Preserve the tiny addend.
      put(0, 0x3c00);
      put(2, 1);
      for (const auto &form : forms) {
        put(1, form.b);
        wave_->set_trapsts(0x100);
        check(form.words,
              (form.clears_high ? 0 : 0xdead0000U) | (rounding == 1 ? 0x3c01U : 0x3c00U),
              form.initial);
        EXPECT_EQ(wave_->trapsts(), cdna ? 0x100U : 0x122U);
      }
    }
    // A tiny negative addend moves an exact midpoint down; FP32 MAD loses it.
    wave_->set_mode_raw(0xf0);
    put(0, 0x3e00);
    put(2, 0x8001);
    for (auto form : forms) {
      put(1, 0x3c01);
      const unsigned vop2 = form.words[0] >> 25;
      if (vop2 == 55) {
        form.words[1] = 0x3c01; // FMAMK's multiplier literal.
        put(1, 0x8001);
      } else if (vop2 == 56) {
        form.words[1] = 0x8001; // FMAAK's addend literal.
      }
      if (form.initial == 0xdead0001) {
        form.initial = 0xdead8001; // Accumulator forms read their addend from D.
      }
      check(form.words, (form.clears_high ? 0 : 0xdead0000U) | 0x3e01U, form.initial);
    }
    // High-half native FMA preserves the low half, including for IEEE-clear sNaNs.
    put(0, 0x3c000000);
    put(1, 0x3c000000);
    put(2, 0x7c010000);
    for (bool ieee : {false, true}) {
      wave_->set_mode_raw(0xc0 | (ieee ? 1U << 9 : 0));
      check({prefix | (fma_opcode << 16) | (15U << 11) | 4, 256U | (257U << 9) | (258U << 18)},
            (ieee ? 0x7e010000U : 0x7c010000U) | 0xbeefU);
    }
  }
}

// Qualification depends on active EXEC, rather than whether DPP permits stores.
TEST_P(OlderHalfFma, QualificationAndInactiveExec) {
  const auto arch = GetParam();
  const bool cdna = arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2;
  const uint32_t prefix = cdna ? 0xd0000000U : 0xd4000000U;
  const uint32_t fma_opcode = cdna ? 518 : arch == rocjitsu::IsaFamily::Rdna3_5 ? 584 : 843;
  using amdgpu::ArithmeticSemantics;
  for (auto semantics :
       {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort,
        ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
    wave_->halt();
    ASSERT_FALSE(cu_->has_active_wfs());
    cu_->restore_arithmetic_policy({semantics});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, 64);
    ASSERT_NE(wave_, nullptr);
    put(0, 0x3c00);
    put(1, 0x3c00);
    put(2, 0x3c00);
    const bool strict = semantics == ArithmeticSemantics::BitExactStrictWithFpStatus ||
                        semantics == ArithmeticSemantics::BitExactStrict;
    for (bool suppressed : {false, true}) {
      if (cdna && suppressed) {
        continue; // These CDNA native VOP3 forms have no DPP encoding.
      }
      const std::array<uint32_t, 2> words =
          suppressed
              ? std::array<uint32_t, 2>{(54U << 25) | (4U << 17) | (1U << 9) | amdgpu::SRC_DPP,
                                        0x0f000000U | (0x140U << 8)} // FMAC, row mask zero.
              : std::array<uint32_t, 2>{prefix | (fma_opcode << 16) | 4,
                                        256U | (257U << 9) | (258U << 18)};
      for (uint64_t exec_mask : {0ULL, 1ULL}) {
        wave_->set_exec(exec_mask);
        wave_->set_trapsts(0x100);
        put(4, 0xdeadbeef);
        std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
        ASSERT_NE(instruction, nullptr);
        const bool rejected = cdna && strict && exec_mask;
        EXPECT_EQ(cu_->execute_instruction(instruction.get(), *wave_).failed(), rejected);
        EXPECT_EQ(cu_->read_vgpr(wave_->vgpr_alloc().base + 4, 0),
                  exec_mask && !rejected && !suppressed ? 0xdead4000U : 0xdeadbeefU);
        EXPECT_EQ(wave_->trapsts(), 0x100U);
      }
    }
  }
}

class OlderIntegerDotRegression : public NumericEncodingRegression {
protected:
  // Encode DOT4 with D aliased to C and ordinary source-half packing.
  std::array<uint32_t, 2> packed(bool unsigned_inputs, bool clamp) {
    const auto arch = GetParam();
    if (arch == rocjitsu::IsaFamily::Cdna1) {
      return cdna1::build_vop3p(unsigned_inputs ? cdna1::kVDot4U32U8Vop3p : cdna1::kVDot4I32I8Vop3p,
                                {.vdst = 4,
                                 .clamp = uint8_t(clamp),
                                 .src0 = 256,
                                 .src1 = 257,
                                 .src2 = 260,
                                 .op_sel_hi = 3});
    }
    if (arch == rocjitsu::IsaFamily::Cdna2) {
      return cdna2::build_vop3p(unsigned_inputs ? cdna2::kVDot4U32U8Vop3p : cdna2::kVDot4I32I8Vop3p,
                                {.vdst = 4,
                                 .clamp = uint8_t(clamp),
                                 .src0 = 256,
                                 .src1 = 257,
                                 .src2 = 260,
                                 .op_sel_hi = 3});
    }
    if (arch == rocjitsu::IsaFamily::Rdna2) {
      return rdna2::build_vop3p(unsigned_inputs ? rdna2::kVDot4U32U8Vop3p : rdna2::kVDot4I32I8Vop3p,
                                {.vdst = 4,
                                 .clamp = uint8_t(clamp),
                                 .src0 = 256,
                                 .src1 = 257,
                                 .src2 = 260,
                                 .op_sel_hi = 3});
    }
    // In the gfx11-family IU8 encoding, NEG bits select signed factors.
    return rdna3_5::build_vop3p(unsigned_inputs ? rdna3_5::kVDot4U32U8Vop3p
                                                : rdna3_5::kVDot4I32Iu8Vop3p,
                                {.vdst = 4,
                                 .clamp = uint8_t(clamp),
                                 .src0 = 256,
                                 .src1 = 257,
                                 .src2 = 260,
                                 .op_sel_hi = 3,
                                 .neg = uint8_t(unsigned_inputs ? 0 : 3)});
  }
};

INSTANTIATE_TEST_SUITE_P(Older, OlderIntegerDotRegression,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3_5));

TEST_P(OlderIntegerDotRegression, SignedAndUnsignedSaturationWithAliasedAccumulator) {
  wave_->set_exec(1ULL | (1ULL << (wave_->wf_size() - 1)));
  wave_->set_trapsts(0x10);
  for (bool unsigned_inputs : {false, true}) {
    put(0, unsigned_inputs ? 0xffffffffU : 0x80808080U);
    put(1, unsigned_inputs ? 0xffffffffU : 0x80808080U);
    const uint32_t initial = unsigned_inputs ? 0xfffffff0U : 0x7fffffffU;
    for (bool clamp : {false, true}) {
      const uint32_t expected = unsigned_inputs ? (clamp ? 0xffffffffU : 0x0003f7f4U)
                                                : (clamp ? 0x7fffffffU : 0x8000ffffU);
      check(packed(unsigned_inputs, clamp), expected, initial);
    }
  }
  EXPECT_EQ(wave_->trapsts(), 0x10U);
}

using OlderAccumulatingIntegerDotRegression = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(Older, OlderAccumulatingIntegerDotRegression,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Rdna2));

TEST_P(OlderAccumulatingIntegerDotRegression, DotcWrapsTheOldDestination) {
  const auto arch = GetParam();
  wave_->set_exec(1ULL | (1ULL << (wave_->wf_size() - 1)));
  put(0, 0x80808080);
  put(1, 0x80808080);
  const auto words =
      arch == rocjitsu::IsaFamily::Cdna1
          ? cdna1::build_vop2(cdna1::kVDot4cI32I8Vop2, {.src0 = 256, .vsrc1 = 1, .vdst = 4})
      : arch == rocjitsu::IsaFamily::Cdna2
          ? cdna2::build_vop2(cdna2::kVDot4cI32I8Vop2, {.src0 = 256, .vsrc1 = 1, .vdst = 4})
          : rdna2::build_vop2(rdna2::kVDot4cI32I8Vop2, {.src0 = 256, .vsrc1 = 1, .vdst = 4});
  check({words[0], 0}, 0x8000ffff, 0x7fffffff);
}

using Gfx10ValuSources = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(Gfx10, Gfx10ValuSources,
                         testing::Values(rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2));

TEST_P(Gfx10ValuSources, StrictRdna1RejectsNondeterministicNullBeforeWriting) {
  using amdgpu::ArithmeticSemantics;
  for (auto policy : {ArithmeticSemantics::BitExactBestEffort, ArithmeticSemantics::BitExactStrict,
                      ArithmeticSemantics::BitExactStrictWithFpStatus}) {
    wave_->halt();
    cu_->restore_arithmetic_policy({policy});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, 64);
    ASSERT_NE(wave_, nullptr);
    const bool reject = GetParam() == rocjitsu::IsaFamily::Rdna1 &&
                        policy != ArithmeticSemantics::BitExactBestEffort;
    constexpr std::array<std::array<uint32_t, 2>, 3> moves = {{
        {0x7e08027d, 0},          // v_mov_b32_e32 v4, null
        {0xd5810004, 0x0000007d}, // v_mov_b32_e64 v4, null
        {0x7e0802f9, 0x0086067d}, // v_mov_b32_sdwa v4, null
    }};
    for (auto words : moves) {
      SCOPED_TRACE(words[0]);
      const auto decoded = decoder_->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      wave_->set_exec(0);
      put(4, 0xdeadbeef);
      wave_->set_trapsts(0x42);
      ASSERT_TRUE(cu_->execute_instruction(decoded.value().get(), *wave_).succeeded());
      wave_->set_exec(1ULL << 63);
      EXPECT_EQ(cu_->execute_instruction(decoded.value().get(), *wave_).failed(), reject);
      if (reject) {
        EXPECT_EQ(wave_->instruction_execution_error(),
                  amdgpu::InstructionExecutionError::UnsupportedOperandValue);
      }
      EXPECT_EQ(cu_->read_vgpr(wave_->vgpr_alloc().base + 4, 63), reject ? 0xdeadbeefu : 0u);
      EXPECT_EQ(cu_->read_vgpr(wave_->vgpr_alloc().base + 4, 0), 0xdeadbeefu);
      EXPECT_EQ(wave_->trapsts(), 0x42u);
    }
    // Inline zero, literal 125 and the unbiased SDWA VGPR 125 are valid.
    check({0x7e080280, 0}, 0);
    check({0x7e0802ff, 125}, 125);
    put(125, 0x1234);
    check({0x7e0802f9, 0x0006067d}, 0x1234);
    // WRITELANE consumes its input even with an empty EXEC mask.
    wave_->set_exec(0);
    auto write = decoder_->decode_window(std::array{0xd7610004u, 0x0001027du});
    ASSERT_TRUE(write.succeeded());
    EXPECT_EQ(cu_->execute_instruction(write.value().get(), *wave_).failed(), reject);
    EXPECT_EQ(cu_->read_vgpr(wave_->vgpr_alloc().base + 4, 1), reject ? 0xdeadbeefu : 0u);
    const std::array<uint32_t, 1> scalar = {0xbe90037d}; // s_mov_b32 s16, null
    auto decoded = decoder_->decode_window(scalar);
    ASSERT_TRUE(decoded.succeeded());
    cu_->write_sgpr(wave_->sgpr_alloc().base + 16, 0xbad);
    ASSERT_TRUE(cu_->execute_instruction(decoded.value().get(), *wave_).succeeded());
    EXPECT_EQ(cu_->read_sgpr(wave_->sgpr_alloc().base + 16), 0u);
  }
}

using Gfx10HalfArithmetic = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(Gfx10, Gfx10HalfArithmetic,
                         testing::Values(rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2));

TEST_P(Gfx10HalfArithmetic, QuietingTininessAndStickyCauses) {
  for (uint32_t width : {32u, 64u}) {
    wave_->halt();
    cu_->restore_arithmetic_policy({amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, width);
    ASSERT_NE(wave_, nullptr);
    wave_->set_exec(1ULL | (1ULL << (width - 1)));
    // Both gfx1010 and gfx1036 preserve the signaling payload with IEEE clear.
    wave_->set_mode_raw(0);
    wave_->set_trapsts(0x100);
    put(0, 0x7c01);
    put(1, 0x3c00);
    check({0xd5320004, 0x02020300}, 0xdead7c01);
    EXPECT_EQ(wave_->trapsts(), 0x101u);

    // Both GPUs flush this halfway product and raise UNDERFLOW and INEXACT.
    wave_->set_mode_raw(1u << 6); // Preserve inputs; flush subnormal outputs.
    wave_->set_trapsts(0x100);
    put(0, 0x0400);
    put(1, 0x3bff);
    check({0xd5350004, 0x02020300}, 0xdead0000);
    EXPECT_EQ(wave_->trapsts(), 0x130u);
  }
}

TEST_P(LegacyMathRegression, HalfAddKeepsTheInheritedScalingOrderAndNaNQuieting) {
  wave_->set_exec(0x8000000000000001ULL);
  wave_->set_mode_raw(0);
  put(0, 0x7bff);
  put(1, 0x7bff);
  const auto sdwa =
      cdna4::build_vop2(cdna4::kVAddF16Vop2, {.src0 = amdgpu::SRC_SDWA, .vsrc1 = 1, .vdst = 4});
  const bool cdna4_target = GetParam() == rocjitsu::IsaFamily::Cdna4;
  // WORD_0 sources/destination, zero-pad, and divide by two.
  check({sdwa[0], 0x0404c400}, cdna4_target ? 0x7c00 : 0x7bff, 0);
  check(vop3(cdna4::kVAddF16Vop3, 0, 3), cdna4_target ? 0x7c00 : 0x7bff, 0);
  put(0, 0x7c01);
  put(1, 0x3c00);
  check(vop3(cdna4::kVAddF16Vop3), cdna4_target ? 0x7c01 : 0x7e01, 0);
  if (cdna4_target) {
    wave_->set_mode_raw(1u << 9);
    check(vop3(cdna4::kVAddF16Vop3), 0x7e01, 0);
  }
}

using OlderPackedHalf = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(OlderProfiles, OlderPackedHalf,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                         rocjitsu::IsaFamily::Rdna3_5));

TEST_P(OlderPackedHalf, ArithmeticSelectorsAndAliasing) {
  const auto arch = GetParam();
  const bool cdna = arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2;
  const uint32_t prefix = cdna ? 0xd3800000U : 0xcc000000U;
  struct Case {
    uint32_t opcode, plain, selected, negated;
  };
  // All five profiles use these VOP3P opcodes; each result packs two distinct halves.
  constexpr Case cases[] = {{15, 0x46004400, 0x45004500, 0xc0004000},
                            {16, 0x48004200, 0x46004600, 0xc800c200},
                            {17, 0x40003c00, 0x40004000, 0xc400bc00},
                            {18, 0x44004200, 0x42004200, 0x40004200}};
  for (unsigned width : {32U, 64U}) {
    if (cdna && width == 32) {
      continue;
    }
    wave_->halt();
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, width);
    ASSERT_NE(wave_, nullptr);
    const uint64_t exec_mask = 1ULL | (1ULL << (width - 1));
    wave_->set_exec(exec_mask);
    wave_->set_mode_raw(0xc0); // Preserve half denormals; nearest rounding.
    for (const auto &test : cases) {
      for (unsigned variant : {0U, 1U, 2U}) {
        for (bool alias : {false, true}) {
          put(0, 0x40003c00);
          put(1, 0x44004200);
          put(4, alias ? 0x40003c00 : 0xdeadbeef);
          const uint32_t word0 = prefix | 4U | (test.opcode << 16) | (variant == 1 ? 1U << 11 : 0) |
                                 (variant == 2 ? 2U << 8 : 0);
          const uint32_t word1 = (alias ? 260U : 256U) | (257U << 9) |
                                 ((variant == 1 ? 1U : 3U) << 27) | (variant == 2 ? 1U << 29 : 0);
          std::array<uint32_t, 2> words{word0, word1};
          std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
          ASSERT_NE(instruction, nullptr);
          wave_->set_trapsts(0x20);
          ASSERT_TRUE(cu_->execute_instruction(instruction.get(), *wave_).succeeded());
          const uint32_t expected = variant == 0   ? test.plain
                                    : variant == 1 ? test.selected
                                                   : test.negated;
          for (unsigned lane = 0; lane < width; ++lane) {
            EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, lane),
                      exec_mask & (1ULL << lane) ? expected
                      : alias                    ? 0x40003c00U
                                                 : 0xdeadbeefU)
                << "opcode=" << test.opcode << " variant=" << variant << " lane=" << lane;
          }
          EXPECT_EQ(wave_->trapsts(), 0x20U);
        }
      }
    }
    // ADD rounds at the half destination, and MIN/MAX retain their target's NaN priority.
    put(0, 0x3c003c00);
    put(1, 0x10001000);        // Half an ULP at one.
    wave_->set_mode_raw(0xc4); // Round toward positive infinity.
    check({prefix | 0x000f0004U, 0x18020300}, 0x3c013c01);
    wave_->set_mode_raw(0xc0);
    put(0, 0x7e117e11);
    put(1, 0xfe22fe22);
    check({prefix | 0x00110004U, 0x18020300}, cdna ? 0xfe22fe22 : 0x7e117e11);
    // Inline 1.0 is narrowed into the low half only, rather than replicated.
    put(1, 0x40004000);
    check({prefix | 0x000f0004U, 0x180202f2}, 0x40004200);
  }
}

TEST_P(OlderPackedHalf, StrictQualificationAndEmptyExec) {
  using amdgpu::ArithmeticSemantics;
  const auto arch = GetParam();
  const bool cdna = arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2;
  const uint32_t prefix = cdna ? 0xd3800000U : 0xcc000000U;
  for (auto semantics :
       {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort,
        ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
    wave_->halt();
    cu_->restore_arithmetic_policy({semantics});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, 64);
    ASSERT_NE(wave_, nullptr);
    for (uint64_t exec_mask : {0ULL, 1ULL}) {
      put(0, 0x3c003c00);
      put(1, 0x40004000);
      put(4, 0xdeadbeef);
      wave_->set_exec(exec_mask);
      wave_->set_mode_raw(0xc0);
      std::array<uint32_t, 2> words{prefix | 0x000f0004U, 0x18020300};
      std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
      ASSERT_NE(instruction, nullptr);
      const bool reject = exec_mask && cdna &&
                          (semantics == ArithmeticSemantics::BitExactStrictWithFpStatus ||
                           semantics == ArithmeticSemantics::BitExactStrict);
      EXPECT_EQ(cu_->execute_instruction(instruction.get(), *wave_).failed(), reject);
      EXPECT_EQ(cu_->read_vgpr_storage(wave_->vgpr_alloc().base + 4, 0),
                exec_mask && !reject ? 0x42004200U : 0xdeadbeefU);
    }
  }
}

using OlderHalfSelection = NumericEncodingRegression;

INSTANTIATE_TEST_SUITE_P(OlderProfiles, OlderHalfSelection,
                         testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                         rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                         rocjitsu::IsaFamily::Rdna3_5));

TEST_P(OlderHalfSelection, SelectionAndHalfWrites) {
  struct Target {
    rocjitsu::IsaFamily arch;
    uint16_t vop2[2], vop3[7]; // MIN/MAX, then MIN3/MAX3/MED3/MINMAX/MAXMIN.
  };
  const Target targets[] = {
      {rocjitsu::IsaFamily::Cdna1,
       {cdna1::kVMinF16Vop2, cdna1::kVMaxF16Vop2},
       {cdna1::kVMinF16Vop3, cdna1::kVMaxF16Vop3, cdna1::kVMin3F16Vop3, cdna1::kVMax3F16Vop3,
        cdna1::kVMed3F16Vop3, 0, 0}},
      {rocjitsu::IsaFamily::Cdna2,
       {cdna2::kVMinF16Vop2, cdna2::kVMaxF16Vop2},
       {cdna2::kVMinF16Vop3, cdna2::kVMaxF16Vop3, cdna2::kVMin3F16Vop3, cdna2::kVMax3F16Vop3,
        cdna2::kVMed3F16Vop3, 0, 0}},
      {rocjitsu::IsaFamily::Rdna1,
       {rdna1::kVMinF16Vop2, rdna1::kVMaxF16Vop2},
       {rdna1::kVMinF16Vop3, rdna1::kVMaxF16Vop3, rdna1::kVMin3F16Vop3, rdna1::kVMax3F16Vop3,
        rdna1::kVMed3F16Vop3, 0, 0}},
      {rocjitsu::IsaFamily::Rdna2,
       {rdna2::kVMinF16Vop2, rdna2::kVMaxF16Vop2},
       {rdna2::kVMinF16Vop3, rdna2::kVMaxF16Vop3, rdna2::kVMin3F16Vop3, rdna2::kVMax3F16Vop3,
        rdna2::kVMed3F16Vop3, 0, 0}},
      {rocjitsu::IsaFamily::Rdna3_5,
       {rdna3_5::kVMinF16Vop2, rdna3_5::kVMaxF16Vop2},
       {rdna3_5::kVMinF16Vop3, rdna3_5::kVMaxF16Vop3, rdna3_5::kVMin3F16Vop3,
        rdna3_5::kVMax3F16Vop3, rdna3_5::kVMed3F16Vop3, rdna3_5::kVMinmaxF16Vop3,
        rdna3_5::kVMaxminF16Vop3}},
  };
  const auto arch = GetParam();
  const auto &target = *std::find_if(std::begin(targets), std::end(targets),
                                     [&](const auto &t) { return t.arch == arch; });
  const bool cdna = arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2;
  const bool gfx10 = arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2;
  const uint32_t prefix = cdna ? 0xd0000000U : 0xd4000000U;
  constexpr uint16_t finite[] = {0x3c00, 0x4000, 0x3c00, 0x4200, 0x4000, 0x4200, 0x4000};
  for (uint32_t width : {32U, 64U}) {
    if (cdna && width == 32) {
      continue;
    }
    wave_->halt();
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, width);
    ASSERT_NE(wave_, nullptr);
    wave_->set_exec(1ULL | (1ULL << (width - 1)));
    wave_->set_mode_raw(0xf0);
    for (bool nan : {false, true}) {
      for (int operation = 0; operation < 7; ++operation) {
        if (!target.vop3[operation]) {
          continue;
        }
        for (bool high : {false, true}) {
          if (high && gfx10 && operation < 2) {
            continue; // Promoted gfx10 binary encodings use low halves.
          }
          const uint16_t a = nan ? 0x7e01 : 0x3c00;
          put(0, nan ? 0x7e017e01 : 0x3c003c00);
          put(1, nan ? 0x7e027e02 : 0x40004000);
          put(2, nan ? 0x7e037e03 : 0x42004200);
          const uint32_t old_d = uint32_t(a) | (uint32_t(a) << 16);
          const uint32_t result =
              nan ? (cdna ? (operation < 2 ? 0x7e02 : 0x7e03) : 0x7e01) : finite[operation];
          // Alias A with D. Inactive lanes and the unselected destination half stay intact.
          const uint32_t opsel = high ? (operation < 2 ? 11 : 15) : 0;
          const auto expected =
              high ? (result << 16) | a : (cdna ? 0U : old_d & 0xffff0000U) | result;
          wave_->set_trapsts(0x80);
          check({prefix | (uint32_t(target.vop3[operation]) << 16) | (opsel << 11) | 4,
                 260U | (257U << 9) | (operation < 2 ? 0U : 258U << 18)},
                expected, old_d);
          EXPECT_EQ(wave_->trapsts(), 0x80U);
          if (operation < 2 && !high) {
            const uint32_t word =
                (uint32_t(target.vop2[operation]) << 25) | (4U << 17) | (1U << 9) | 260U;
            check({word, 0}, expected, old_d);
            if (cdna || gfx10) {
              // SDWA scales the rounded selection, then places its high destination word.
              wave_->set_mode_raw(0x40); // Preserve half inputs; flush outputs enables OMOD.
              const uint32_t control = 4U | (uint32_t(amdgpu::sdwa::WORD_1) << 8) |
                                       (uint32_t(amdgpu::sdwa::UNUSED_PRESERVE) << 11) |
                                       (1U << 14) | (uint32_t(amdgpu::sdwa::WORD_0) << 16) |
                                       (uint32_t(amdgpu::sdwa::WORD_0) << 24);
              const uint32_t scaled = nan ? result : (operation == 0 ? 0x4000U : 0x4400U);
              check({(word & ~0x1ffU) | amdgpu::SRC_SDWA, control}, (scaled << 16) | a, old_d);
              EXPECT_EQ(wave_->trapsts(), 0x80U);
              wave_->set_mode_raw(0xf0);
            }
          }
        }
      }
    }
  }
}

TEST_P(OlderHalfSelection, QualificationAndInactiveExec) {
  const auto arch = GetParam();
  const bool cdna = arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2;
  const uint32_t opcode = cdna                                 ? cdna1::kVMinF16Vop2
                          : arch == rocjitsu::IsaFamily::Rdna1 ? rdna1::kVMinF16Vop2
                          : arch == rocjitsu::IsaFamily::Rdna2 ? rdna2::kVMinF16Vop2
                                                               : rdna3_5::kVMinF16Vop2;
  using amdgpu::ArithmeticSemantics;
  for (auto semantics :
       {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExactBestEffort,
        ArithmeticSemantics::BitExactStrict, ArithmeticSemantics::BitExactStrictWithFpStatus}) {
    wave_->halt();
    cu_->restore_arithmetic_policy({semantics});
    wave_ = cu_->dispatch_wf(0, 0, 106, 256, 64);
    ASSERT_NE(wave_, nullptr);
    put(0, 0x3c00);
    put(1, 0x4000);
    for (bool suppressed : {false, true}) {
      const std::array words{(opcode << 25) | (4U << 17) | (1U << 9) |
                                 (suppressed ? uint32_t(amdgpu::SRC_DPP) : 256U),
                             suppressed ? 0x0f014000U : 0U}; // Row mask zero.
      for (uint64_t exec_mask : {0ULL, 1ULL}) {
        wave_->set_exec(exec_mask);
        put(4, 0xdeadbeef);
        std::unique_ptr<Instruction> instruction(decode_valid(*decoder_, words.data()));
        ASSERT_NE(instruction, nullptr);
        const bool rejected = exec_mask && cdna &&
                              (semantics == ArithmeticSemantics::BitExactStrictWithFpStatus ||
                               semantics == ArithmeticSemantics::BitExactStrict);
        EXPECT_EQ(cu_->execute_instruction(instruction.get(), *wave_).failed(), rejected);
        EXPECT_EQ(cu_->read_vgpr(wave_->vgpr_alloc().base + 4, 0),
                  exec_mask && !rejected && !suppressed ? (cdna ? 0x3c00U : 0xdead3c00U)
                                                        : 0xdeadbeefU);
      }
    }
  }
}
} // namespace
} // namespace rocjitsu
