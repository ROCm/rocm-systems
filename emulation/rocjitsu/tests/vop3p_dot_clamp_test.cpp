// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The guest architecture determines how the packed DOT4 instruction interprets CLAMP.

#include "arith_policy_test_util.h"
#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/execute_shared.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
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
constexpr uint32_t kDstVgpr = 6;
constexpr uint32_t DST_SENTINEL = 0xCDCDCDCDu;

// ---- integer dot products -------------------------------------------------

// Run one lane with CLAMP set unless told otherwise. A null `executed` requires success.
uint32_t run_integer_dot(rocjitsu::IsaFamily arch, uint32_t opcode, uint32_t src0_value,
                         uint32_t src1_value, uint32_t accumulator, uint32_t neg, bool clamp = true,
                         amdgpu::ArithmeticSemantics semantics = amdgpu::ArithmeticSemantics::Loose,
                         bool *executed = nullptr) {
  amdgpu::GpuMemory gpu_mem("vop3p_dot4_policy_mem");
  amdgpu::L2Cache l2("vop3p_dot4_policy_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = SGPRS_PER_WF;
  cfg.vgprs_per_wf = VGPRS_PER_WF;
  cfg.lds_size_kb = 64;
  cfg.arithmetic = capture_test_policy(semantics);
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  rocjitsu::test::initialize_compute_unit(cu, "cu_vop3p_dot4_policy", cfg, &gpu_mem, &l2);
  if (!cu) {
    return {};
  }
  auto decoder = Decoder::create(arch);
  amdgpu::Wavefront *wf = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  EXPECT_NE(wf, nullptr);

  // GFX11/GFX12/gfx1250 VOP3P layout. Sources 256..258 name v0..v2;
  // CLAMP is word0 bit 15 and NEG is word1 bits 29:31.
  const uint32_t encoding = arch == IsaFamily::Cdna4 ? (0x1a7u << 23) | (1u << 14) : 0xcc000000u;
  const uint32_t words[2] = {
      encoding | ((opcode & 0xFFu) << 16) | (clamp ? 1u << 15 : 0u) | kDstVgpr,
      256u | (257u << 9) | (258u << 18) | (3u << 27) | ((neg & 7u) << 29),
  };
  Instruction *inst = decode_valid(*decoder, words);
  EXPECT_NE(inst, nullptr);

  const uint32_t vb = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vb + 0, lane, src0_value);
    cu->write_vgpr(vb + 1, lane, src1_value);
    cu->write_vgpr(vb + 2, lane, accumulator);
    cu->write_vgpr(vb + kDstVgpr, lane, DST_SENTINEL);
  }
  wf->set_exec(1);
  const bool ok = cu->execute_instruction(inst, *wf).succeeded();
  if (executed) {
    *executed = ok;
  } else {
    EXPECT_TRUE(ok);
  }
  const uint32_t result = cu->read_vgpr(vb + kDstVgpr, 0);
  delete inst;
  return result;
}

TEST(Vop3pDotIntDecoded, Dot4ClampPolicyMatchesArchitecture) {
  constexpr uint32_t kUnsignedWrapped = 0x0003F704u;

  // v_dot4_u32_u8: 0xffffff00 + 4 * 255 * 255.
  EXPECT_EQ(
      run_integer_dot(rocjitsu::IsaFamily::Rdna3, 23, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFF00u, 0),
      std::numeric_limits<uint32_t>::max());
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  EXPECT_EQ(
      run_integer_dot(rocjitsu::IsaFamily::Rdna4, 23, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFF00u, 0),
      std::numeric_limits<uint32_t>::max());
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  EXPECT_EQ(
      run_integer_dot(rocjitsu::IsaFamily::Cdna5, 23, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFF00u, 0),
      kUnsignedWrapped);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  // v_dot4_i32_iu8 with both inputs signed: INT_MAX-10 + 4 * 127 * 127.
  EXPECT_EQ(
      run_integer_dot(rocjitsu::IsaFamily::Rdna3, 22, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7FFFFFF5u, 3),
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max()));
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  EXPECT_EQ(
      run_integer_dot(rocjitsu::IsaFamily::Rdna4, 22, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7FFFFFF5u, 3),
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max()));
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  // MI455X saturates IU8 with CLAMP too; no gfx1250 capture overflows U32_U8 above.
  EXPECT_EQ(
      run_integer_dot(rocjitsu::IsaFamily::Cdna5, 22, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7FFFFFF5u, 3),
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max()));
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
}

// No MI455X capture overflows v_dot4_u32_u8. The gpu0_valu row A = B = 0xffffffff, C = 0x7ffffff0
// (captured with CLAMP) returns 0x8003f7f4. Both strict modes refuse CLAMP and keep D; without
// CLAMP they wrap. Loose and best-effort still ignore CLAMP: C = 0xffffff00 wraps to 0x0003f704.
TEST(Vop3pDotIntDecoded, Cdna5Dot4U8StrictRefusesClamp) {
  using amdgpu::ArithmeticSemantics;
  struct Case {
    uint32_t accumulator, expected;
  };
  for (auto semantics :
       {ArithmeticSemantics::Loose, ArithmeticSemantics::BitExact, ArithmeticSemantics::BitExactNan,
        ArithmeticSemantics::BitExactNanFpStatus}) {
    const bool strict = semantics >= ArithmeticSemantics::BitExactNan;
    for (const auto [accumulator, expected] :
         {Case{0x7FFFFFF0u, 0x8003F7F4u}, Case{0xFFFFFF00u, 0x0003F704u}}) {
      for (bool clamp : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << int(semantics) << '/' << clamp << '/' << std::hex << accumulator);
        bool executed = false;
        const uint32_t result = run_integer_dot(IsaFamily::Cdna5, 23, 0xFFFFFFFFu, 0xFFFFFFFFu,
                                                accumulator, 0, clamp, semantics, &executed);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        EXPECT_EQ(executed, !(clamp && strict));
        EXPECT_EQ(result, executed ? expected : DST_SENTINEL);
      }
    }
  }
}

// Only two factors in B are nonzero. The low nibble, byte and halfword of A
// have different signed values, distinguishing all six CDNA4 encodings.
TEST(Vop3pDotIntDecoded, Cdna4OperandWidthAndSignedness) {
  struct Case {
    uint32_t opcode, expected;
  };
  for (const auto [opcode, expected] :
       {Case{40, 1000 - 113 * 3 + 2}, Case{41, 1000 + 143 * 3 + 2}, Case{42, 1000 - 3 + 2},
        Case{43, 1000 + 15 * 3 + 2}, Case{38, 1000 - 369 * 3 + 258},
        Case{39, 1000 + 65167 * 3 + 258}}) {
    EXPECT_EQ(run_integer_dot(IsaFamily::Cdna4, opcode, 0x0102fe8f, 0x00010003, 1000, 0), expected)
        << opcode;
  }
}

} // namespace
