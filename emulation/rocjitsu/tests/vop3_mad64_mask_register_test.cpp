// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Decoded 64-bit MAD writes a VGPR pair and the carry bits in the explicit scalar destination.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/isa_family.h"
#include "util/big_int.h"

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/execute_shared.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <array>
#include <bit>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <string>

namespace {
using namespace rocjitsu;

constexpr uint32_t SGPRS_PER_WF = 106;
constexpr uint32_t VGPRS_PER_WF = 256;
constexpr uint32_t kDstVgpr = 6; // v6:v7
constexpr uint64_t SDST_SENTINEL = 0xDEADBEEFCAFEF00DULL;

constexpr uint64_t dst_sentinel(uint32_t lane) {
  return (static_cast<uint64_t>(0xCAFE0000u | lane) << 32) | (0xBEEF0000u + lane);
}

std::array<uint32_t, 2> encode_mad64(rocjitsu::IsaFamily arch, bool is_signed, uint32_t sdst,
                                     uint32_t clamp = 0) {
  if (arch == rocjitsu::IsaFamily::Rdna4) {
    return rdna4::build_vop3_sdst_enc(is_signed ? rdna4::kVMadCoI64I32Vop3SdstEnc
                                                : rdna4::kVMadCoU64U32Vop3SdstEnc,
                                      {.vdst = kDstVgpr,
                                       .sdst = static_cast<uint8_t>(sdst),
                                       .clamp = static_cast<uint8_t>(clamp),
                                       .src0 = 256,
                                       .src1 = 258,
                                       .src2 = 260});
  }
  return cdna4::build_vop3_sdst_enc(is_signed ? cdna4::kVMadI64I32Vop3SdstEnc
                                              : cdna4::kVMadU64U32Vop3SdstEnc,
                                    {.vdst = kDstVgpr,
                                     .sdst = static_cast<uint8_t>(sdst),
                                     .clamp = static_cast<uint8_t>(clamp),
                                     .src0 = 256,
                                     .src1 = 258,
                                     .src2 = 260});
}

struct Fixture {
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;

  explicit Fixture(rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna4)
      : gpu_mem("vop3_shift64_mem"), l2("vop3_shift64_l2") {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_vop3_shift64", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    decoder = Decoder::create(arch);
    wf = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  }

  void write64(uint32_t reg, uint32_t lane, uint64_t v) {
    cu->write_vgpr(reg, lane, static_cast<uint32_t>(v));
    cu->write_vgpr(reg + 1, lane, static_cast<uint32_t>(v >> 32));
  }
  uint64_t read64(uint32_t reg, uint32_t lane) {
    return static_cast<uint64_t>(cu->read_vgpr(reg + 1, lane)) << 32 | cu->read_vgpr(reg, lane);
  }
  void write_sgpr64(uint32_t reg, uint64_t v) {
    cu->write_sgpr(reg, static_cast<uint32_t>(v));
    cu->write_sgpr(reg + 1, static_cast<uint32_t>(v >> 32));
  }
  uint64_t read_sgpr64(uint32_t reg) {
    return static_cast<uint64_t>(cu->read_sgpr(reg + 1)) << 32 | cu->read_sgpr(reg);
  }
};

struct Mad64Result {
  uint64_t value;
  bool carry;
};

template <typename Wide = util::int128_t>
Mad64Result expected_mad_i64_i32(uint32_t a, uint32_t b, uint64_t c) {
  int64_t lhs = static_cast<int64_t>(static_cast<int32_t>(a));
  int64_t rhs = static_cast<int64_t>(static_cast<int32_t>(b));
  int64_t product_signed = lhs * rhs;
  uint64_t product = static_cast<uint64_t>(product_signed);
  uint64_t value = product + c;
  // The 65-bit sum fits exactly in 128 bits. SDST receives its sign bit,
  // including for negative results that fit in 64 bits.
  const auto widen = [](int64_t v) {
    const auto bits = static_cast<uint64_t>(v);
    return v < 0 ? -Wide{uint64_t{0} - bits} : Wide{bits};
  };
  const auto wide = widen(product_signed) + widen(std::bit_cast<int64_t>(c));
  return {value, wide < Wide{}};
}

TEST(Vop3Shift64Decoded, SignedMadCarryIsBit64OfTheWidenedResult) {
  // CDNA3/4 specify a signed 65-bit result. These values were also measured
  // on native gfx1100 and gfx1201; a negative in-range result sets SDST,
  // whereas a positive sum overflowing signed 64 bits leaves SDST clear.
  struct Case {
    int32_t src0, src1;
    uint64_t src2, expected, expected_carry;
  };
  constexpr std::array cases{
      Case{3, -4, 0, 0xfffffffffffffff4, 1},
      Case{INT32_MAX, -1, 0, 0xffffffff80000001, 1},
      Case{INT32_MAX, INT32_MAX, 0, 0x3fffffff00000001, 0},
      Case{-1, 1, 0x8000000000000000, 0x7fffffffffffffff, 1},
      Case{1, 1, 0x7fffffffffffffff, 0x8000000000000000, 0},
      Case{1, 1, UINT64_MAX, 0, 0},
      Case{-1, 1, 1, 0, 0},
      Case{-1, 1, 0, UINT64_MAX, 1},
  };
  for (auto arch : {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(testing::Message() << "arch=" << arch);
    Fixture fx(arch);
    ASSERT_NE(fx.wf, nullptr);
    const uint32_t vb = fx.wf->vgpr_alloc().base;
    const uint32_t sb = fx.wf->sgpr_alloc().base;
    const auto words = encode_mad64(arch, true, sb);
    std::unique_ptr<Instruction> inst(decode_valid(*fx.decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    for (uint32_t lane = 0; lane < cases.size(); ++lane) {
      fx.cu->write_vgpr(vb, lane, cases[lane].src0);
      fx.cu->write_vgpr(vb + 2, lane, cases[lane].src1);
      fx.write64(vb + 4, lane, cases[lane].src2);
    }
    for (uint32_t lane = 0; lane < fx.wf->wf_size(); ++lane) {
      fx.write64(vb + kDstVgpr, lane, dst_sentinel(lane));
    }
    fx.wf->set_exec((1ULL << cases.size()) - 1);
    fx.write_sgpr64(sb, SDST_SENTINEL);
    ASSERT_TRUE(fx.cu->execute_instruction(inst.get(), *fx.wf).succeeded());
    const uint64_t mask = fx.wf->wf_size() == 32 ? fx.cu->read_sgpr(sb) : fx.read_sgpr64(sb);
    EXPECT_EQ(mask >> cases.size(), 0u);
    if (fx.wf->wf_size() == 32) {
      EXPECT_EQ(fx.cu->read_sgpr(sb + 1), SDST_SENTINEL >> 32);
    }
    for (uint32_t lane = cases.size(); lane < fx.wf->wf_size(); ++lane) {
      EXPECT_EQ(fx.read64(vb + kDstVgpr, lane), dst_sentinel(lane));
    }
    for (uint32_t lane = 0; lane < cases.size(); ++lane) {
      SCOPED_TRACE(testing::Message() << "lane=" << lane);
      EXPECT_EQ(fx.read64(vb + kDstVgpr, lane), cases[lane].expected);
      EXPECT_EQ((mask >> lane) & 1, cases[lane].expected_carry);
      const auto fallback = expected_mad_i64_i32<util::detail::fallback_int128_t>(
          cases[lane].src0, cases[lane].src1, cases[lane].src2);
      EXPECT_EQ(fallback.value, cases[lane].expected);
      EXPECT_EQ(fallback.carry, cases[lane].expected_carry);
    }
  }
}

TEST(Vop3Shift64Decoded, MadWide64ClampSaturatesAndPreservesCarry) {
  struct ClampCase {
    bool is_signed;
    uint32_t src0;
    uint32_t src1;
    uint64_t src2;
    uint64_t expected;
    uint64_t expected_carry;
  };
  // Signed saturation and SDST were measured on native gfx1100 and gfx1201.
  constexpr std::array kCases{
      ClampCase{false, UINT32_MAX, UINT32_MAX, UINT64_MAX, UINT64_MAX, 1},
      ClampCase{true, static_cast<uint32_t>(INT32_MIN), static_cast<uint32_t>(INT32_MAX),
                static_cast<uint64_t>(INT64_MIN), static_cast<uint64_t>(INT64_MIN), 1},
      ClampCase{true, static_cast<uint32_t>(INT32_MAX), static_cast<uint32_t>(INT32_MAX),
                static_cast<uint64_t>(INT64_MAX), static_cast<uint64_t>(INT64_MAX), 0},
  };
  for (const ClampCase &test : kCases) {
    for (auto arch : {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna4}) {
      SCOPED_TRACE(testing::Message() << "arch=" << arch);
      Fixture fx(arch);
      ASSERT_NE(fx.cu, nullptr);
      ASSERT_NE(fx.wf, nullptr);
      const uint32_t sb = fx.wf->sgpr_alloc().base;
      ASSERT_EQ(sb % 2u, 0u);
      const auto words = encode_mad64(arch, test.is_signed, sb, 1);
      std::unique_ptr<Instruction> inst(decode_valid(*fx.decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      const uint32_t vb = fx.wf->vgpr_alloc().base;
      fx.cu->write_vgpr(vb, 0, test.src0);
      fx.cu->write_vgpr(vb + 2, 0, test.src1);
      fx.write64(vb + 4, 0, test.src2);
      for (uint32_t lane = 0; lane < fx.wf->wf_size(); ++lane) {
        fx.write64(vb + kDstVgpr, lane, dst_sentinel(lane));
      }
      fx.write_sgpr64(sb, SDST_SENTINEL);
      fx.wf->set_exec(1u);
      EXPECT_TRUE(fx.cu->execute_instruction(inst.get(), *fx.wf).succeeded());
      EXPECT_EQ(fx.read64(vb + kDstVgpr, 0), test.expected) << "signed " << test.is_signed;
      const uint64_t mask = fx.wf->wf_size() == 32 ? fx.cu->read_sgpr(sb) : fx.read_sgpr64(sb);
      for (uint32_t lane = 1; lane < fx.wf->wf_size(); ++lane) {
        EXPECT_EQ(fx.read64(vb + kDstVgpr, lane), dst_sentinel(lane));
      }
      if (fx.wf->wf_size() == 32) {
        EXPECT_EQ(fx.cu->read_sgpr(sb + 1), SDST_SENTINEL >> 32);
      }
      EXPECT_EQ(mask, test.expected_carry) << "signed " << test.is_signed;
    }
  }
}

} // namespace
