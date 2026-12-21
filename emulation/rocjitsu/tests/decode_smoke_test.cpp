// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file decode_smoke_test.cpp
/// @brief Parameterized decode smoke test for all AMDGPU ISAs.
///
/// For each ISA we encode a known-good instruction word, call the generated
/// decoder, and assert:
///   1. Decoder::create() returns a non-null decoder.
///   2. decode() returns a non-null Instruction.
///   3. The decoded mnemonic matches the expected value.
///   4. The decoded instruction size in bytes is correct.
///
/// SOPP encoding:
///   bits[31:23] = 0x17F  (SOPP opcode base)
///   bits[22:16] = op     (per-instruction opcode field, 7 bits)
///   bits[15:0]  = simm16 (16-bit signed immediate, 0 here)
///
///   0xBF800000 = s_nop    (op = 0) — all AMDGPU ISAs
///   0xBF810000 = s_endpgm (op = 1) — CDNA1/2/3/4, RDNA1/2
///                                     (GFX9/10: op=1 is s_endpgm)
///   0xBFB00000 = s_endpgm (op = 48) — RDNA3/3.5/4
///                                     (GFX11/12: op=1 is s_setkill; s_endpgm moved to op=48)

#include "decode_test_util.h"
#include "gfx11_mimg_test_common.h"
#include "rocjitsu/code/analysis/def_use_chain.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop3.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vopd.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/vop3.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/vopd.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/vopd.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/sop2.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/vop3.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/vopd.h"
#include "rocjitsu/isa/arch/amdgpu/shared/gfx12_cache_flags.h"
#include "rocjitsu/isa/arch/amdgpu/shared/image_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/register_modifiers.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/except.h"

#include <gtest/gtest.h>

#include <array>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstdint>
#include <format>
#include <ios>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace rocjitsu;

// SOPP encodings.
// s_nop is op=0 on all AMDGPU ISAs.
// s_endpgm is op=1 on CDNA1-4 and RDNA1/2 (GFX9/GFX10).
// s_endpgm is op=48 on RDNA3/3.5/4 (GFX11/GFX12) — op=1 is s_setkill there.
constexpr uint32_t S_NOP = 0xBF800000u;          ///< s_nop    (SOPP op=0,  simm16=0)
constexpr uint32_t S_ENDPGM_GFX9 = 0xBF810000u;  ///< s_endpgm (SOPP op=1,  simm16=0): CDNA/RDNA1/2
constexpr uint32_t S_ENDPGM_GFX11 = 0xBFB00000u; ///< s_endpgm (SOPP op=48, simm16=0): RDNA3/3.5/4

constexpr uint32_t make_sopp(uint32_t op, uint32_t simm16) {
  return (0x17Fu << 23) | ((op & 0x7Fu) << 16) | (simm16 & 0xFFFFu);
}

constexpr uint32_t make_vop2(uint32_t op, uint32_t vdst, uint32_t vsrc1, uint32_t src0) {
  return ((op & 0x3Fu) << 25) | ((vdst & 0xFFu) << 17) | ((vsrc1 & 0xFFu) << 9) | (src0 & 0x1FFu);
}

constexpr uint32_t make_cdna1_sop1(uint32_t sdst, uint32_t ssrc0) {
  return 0xBE800000u | ((sdst & 0x7Fu) << 16) | (ssrc0 & 0xFFu);
}

TEST(DecodeSmokeTest, CdnaSpecialRegisterNamesFollowOperandWidth) {
  for (const auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                          rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    auto decoder = Decoder::create(arch);
    for (auto [word, spelling] : {std::pair{0xbe80016au, "s_mov_b64 s[0:1], vcc"},
                                  {0xbe80017eu, "s_mov_b64 s[0:1], exec"},
                                  {0xbeea017eu, "s_mov_b64 vcc, exec"},
                                  {0xbefe016au, "s_mov_b64 exec, vcc"},
                                  {0xbeea007eu, "s_mov_b32 vcc_lo, exec_lo"},
                                  {0xbefe006au, "s_mov_b32 exec_lo, vcc_lo"}}) {
      auto decoded = decoder->decode_window(std::span{&word, 1});
      ASSERT_TRUE(decoded.succeeded());
      EXPECT_EQ(decoded.value()->disassemble(), spelling);
    }
  }
}

TEST(OperandLayoutTest, GeneratedOperandsUse64Bytes) {
  EXPECT_EQ(sizeof(Instruction), 192u);
  EXPECT_EQ(sizeof(Operand), 32u);
  // Cover generator profiles with and without packed 16-bit state.
  EXPECT_EQ(sizeof(cdna4::Operand), 64u);
  EXPECT_EQ(sizeof(cdna5::Operand), 64u);
  EXPECT_EQ(sizeof(cdna5::VAddF32Vop3), 432u);
  EXPECT_EQ(sizeof(cdna5::Vopd), 864u);
}

TEST(OperandLayoutTest, DecodedVectorRegistersExcludeScalarAndLiteralSelectors) {
  auto check = []<typename Op, typename Type>() {
    for (int bits : {16, 32, 64, 128}) {
      for (int selector = 0; selector < 512; ++selector) {
        Op source(bits, Type::OPR_SRC, selector);
        if (selector < 256) {
          EXPECT_FALSE(source.decoded_vgpr()) << selector;
        } else {
          EXPECT_EQ(source.decoded_vgpr(),
                    (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(selector - 256),
                                 static_cast<uint8_t>(std::max(1, bits / 32))}));
        }
        Op literal(bits, Type::OPR_SIMM32, selector);
        EXPECT_FALSE(literal.decoded_vgpr());
      }
      for (int index = 0; index < 256; ++index) {
        Op destination(bits, Type::OPR_VGPR, index);
        EXPECT_EQ(destination.decoded_vgpr(),
                  (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(index),
                               static_cast<uint8_t>(std::max(1, bits / 32))}));
      }
    }
    Op fieldless(32, Type::OPR_VGPR, 4);
    fieldless.apply_fieldless_caps(false, false, false);
    EXPECT_FALSE(fieldless.decoded_vgpr());
  };
  check.operator()<cdna1::Operand, cdna1::OperandType>();
  check.operator()<cdna5::Operand, cdna5::OperandType>();
  check.operator()<rdna3::Operand, rdna3::OperandType>();
  check.operator()<rdna4::Operand, rdna4::OperandType>();
  for (int index = 0; index < 256; ++index) {
    cdna1::Operand accumulator(32, cdna1::OperandType::OPR_ACCVGPR, 768 + index);
    cdna4::Operand accumulator4(32, cdna4::OperandType::OPR_ACCVGPR, 512 + index);
    EXPECT_EQ(accumulator.decoded_vgpr(),
              (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(256 + index), 1}));
    EXPECT_EQ(accumulator4.decoded_vgpr(), accumulator.decoded_vgpr());
  }
  for (int index = 0; index < 256; ++index) {
    cdna5::Operand source(16, cdna5::OperandType::OPR_SRC, 256 + index, true, false);
    cdna5::Operand destination(16, cdna5::OperandType::OPR_VGPR, index, false, true);
    EXPECT_EQ(source.decoded_vgpr(),
              (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(index % 128), 1}));
    EXPECT_EQ(destination.decoded_vgpr(), source.decoded_vgpr());
  }
}

TEST(OperandLayoutTest, DecodedVectorIdentityCoversEverySelectorType) {
  auto check = []<typename Op, typename Type>(Type last_type) {
    for (int type = 0; type <= static_cast<int>(last_type); ++type) {
      for (int selector = 0; selector < 1024; ++selector) {
        Op operand(64, static_cast<Type>(type), selector);
        auto expected = operand.to_register_ref();
        if (expected && expected->cls == RegClass::ACC_VGPR) {
          expected->cls = RegClass::VGPR;
          expected->index += 256;
        }
        if (expected && expected->cls != RegClass::VGPR) {
          expected.reset();
        }
        ASSERT_EQ(operand.decoded_vgpr(), expected) << "type=" << type << " selector=" << selector;
      }
    }
  };
  check.operator()<cdna1::Operand>(cdna1::OperandType::OPR_WAITCNT);
  check.operator()<cdna4::Operand>(cdna4::OperandType::OPR_WAITCNT);
  check.operator()<cdna5::Operand>(cdna5::OperandType::OPR_WAIT_MEM_DS);
  check.operator()<rdna3::Operand>(rdna3::OperandType::OPR_WAITCNT_DEPCTR);
  check.operator()<rdna4::Operand>(rdna4::OperandType::OPR_WAITCNT);
}

// The VALU destination allocation check of GFX9 compute targets uses the decoded identity in
// place of the register reference. They must name the same register and width for every
// operand that has a width; a zero-width operand has no register reference.
TEST(OperandLayoutTest, DecodedVectorIdentityMatchesRegisterRefAtEveryWidth) {
  auto check = []<typename Op, typename Type>(Type last_type) {
    for (int bits : {8, 16, 32, 48, 64, 96, 128}) {
      for (int type = 0; type <= static_cast<int>(last_type); ++type) {
        for (int selector = 0; selector < 1024; ++selector) {
          Op operand(bits, static_cast<Type>(type), selector);
          auto expected = operand.to_register_ref();
          if (expected && expected->cls == RegClass::ACC_VGPR) {
            expected->cls = RegClass::VGPR;
            expected->index += 256;
          }
          if (expected && expected->cls != RegClass::VGPR) {
            expected.reset();
          }
          ASSERT_EQ(operand.decoded_vgpr(), expected)
              << "bits=" << bits << " type=" << type << " selector=" << selector;
        }
      }
    }
    for (int type = 0; type <= static_cast<int>(last_type); ++type) {
      for (int selector = 0; selector < 1024; ++selector) {
        Op zero_width(0, static_cast<Type>(type), selector);
        ASSERT_FALSE(zero_width.to_register_ref()) << "type=" << type << " selector=" << selector;
      }
    }
  };
  check.operator()<cdna1::Operand>(cdna1::OperandType::OPR_WAITCNT);
  check.operator()<cdna3::Operand>(cdna3::OperandType::OPR_WAITCNT);
  check.operator()<cdna4::Operand>(cdna4::OperandType::OPR_WAITCNT);
}

struct DecodeCase {
  rocjitsu::IsaFamily arch;
  const char *arch_name;
  uint32_t word;
  const char *expected_mnemonic;
  int expected_size_bytes;
};

class DecoderSmokeTest : public ::testing::TestWithParam<DecodeCase> {};

TEST(DecoderDiagnosticTest, ValidEncodingEmitsNothingAndKeepsLocation) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::vector<std::string> messages;
  auto collect = [&](std::string_view message) { messages.emplace_back(message); };

  DecodeResult decoded = decoder->decode(&S_NOP, 24, DecodeErrorEmitter(collect));

  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value()->src_loc(), 24u);
  EXPECT_TRUE(messages.empty());
}

TEST(DecoderDiagnosticTest, InvalidOpcodeEmitsExactlyOneDiagnostic) {
  constexpr uint32_t invalid_opcode = 0xffffffffu;
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::vector<std::string> messages;
  auto collect = [&](std::string_view message) { messages.emplace_back(message); };

  DecodeResult decoded = decoder->decode(&invalid_opcode, DecodeErrorEmitter(collect));

  EXPECT_TRUE(decoded.failed());
  ASSERT_EQ(messages.size(), 1u);
  EXPECT_EQ(messages.front(), "Invalid instruction opcode: FFFFFFFF");
}

TEST(DecoderDiagnosticTest, InvalidOperandEmitsExactlyOneDiagnostic) {
  constexpr auto words = cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 209, .vdst = 0});
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::vector<std::string> messages;
  auto collect = [&](std::string_view message) { messages.emplace_back(message); };

  DecodeResult decoded = decoder->decode(words.data(), DecodeErrorEmitter(collect));

  EXPECT_TRUE(decoded.failed());
  ASSERT_EQ(messages.size(), 1u);
  EXPECT_EQ(messages.front(), "invalid operand selector");
}

TEST(DecoderDiagnosticTest, NoOpEmitterStillRejectsInvalidOpcode) {
  constexpr uint32_t invalid_opcode = 0xffffffffu;
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);

  EXPECT_TRUE(decoder->decode(&invalid_opcode).failed());
}

TEST_P(DecoderSmokeTest, DecodesCorrectly) {
  const DecodeCase &tc = GetParam();

  auto decoder = Decoder::create(tc.arch);
  ASSERT_NE(decoder, nullptr) << "Decoder::create() returned nullptr for arch=" << tc.arch_name;

  std::unique_ptr<Instruction> inst(decode_valid(*decoder, &tc.word));
  ASSERT_NE(inst, nullptr) << "decode() returned nullptr for arch=" << tc.arch_name << " word=0x"
                           << std::hex << tc.word;

  EXPECT_EQ(inst->mnemonic(), tc.expected_mnemonic) << "Wrong mnemonic for arch=" << tc.arch_name;
  EXPECT_EQ(inst->size(), tc.expected_size_bytes) << "Wrong size for arch=" << tc.arch_name;
}

TEST(Gfx1250DecodeTest, DisassemblesDpp8Selectors) {
  const uint32_t words[] = {
      0x7E0040EAu, // v_fract_f32 with the DPP8FI source selector.
      0x000040CCu, // v204, dpp8:[0,0,1,0,0,0,0,0].
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->size(), 8);
  EXPECT_EQ(inst->mnemonic(), "v_fract_f32_e32");
  EXPECT_EQ(inst->disassemble(), "v_fract_f32_dpp v0, v204 dpp8:[0,0,1,0,0,0,0,0] fi:1");
}

// DPP16 bits 20-23 modify the encoded sources src0 and vsrc1, not the implicit accumulator.
TEST(DecoderSmokeTest, PackedFmacDpp16PrintsEncodedSourceModifiers) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    // v_pk_fmac_f16 v4, v2, v1 row_shr:1 fi:1 with one of bits 20-23 set.
    const char *const sources[] = {"-v2, v1", "|v2|, v1", "v2, -v1", "v2, |v1|"};
    for (uint32_t bit = 20; bit < 24; ++bit) {
      const uint32_t words[] = {0x780802FAu, 0xFF051102u | (1u << bit)};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
      ASSERT_NE(inst, nullptr);
      EXPECT_EQ(inst->disassemble(), std::string("v_pk_fmac_f16_dpp v4, v4, ") + sources[bit - 20] +
                                         " row_shr:1 row_mask:0xf bank_mask:0xf fi:1")
          << int(arch);
    }
  }
}

TEST(DecoderSmokeTest, Gfx1201DisassemblesDpp16Attributes) {
  const uint32_t words[] = {
      0xD6410800u,
      0x000002FAu, // v_mad_u16 with a DPP16 source.
      0xFF0D0104u, // v4, row_shl:1, full masks, bound_ctrl and fi.
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->size(), 12);
  EXPECT_EQ(inst->mnemonic(), "v_mad_u16");
  EXPECT_EQ(inst->disassemble(), "v_mad_u16_e64_dpp v0.l, v4.h, s1, s0 op_sel:[1,0,0,0] row_shl:1 "
                                 "row_mask:0xf bank_mask:0xf bound_ctrl:1 fi:1");
}

TEST(DecoderSmokeTest, Gfx950DisassemblesDpp16Attributes) {
  const uint32_t words[] = {
      0x000000FAu, // v_cndmask_b32 with a DPP16 source.
      0xFF08000Bu, // v11, quad_perm identity, full masks and bound_ctrl.
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->size(), 8);
  EXPECT_EQ(inst->mnemonic(), "v_cndmask_b32_e32");
  // CDNA4 models VCC as an implicit use, while LLVM also prints it as an
  // operand. This test intentionally covers the remaining textual fields.
  EXPECT_EQ(inst->disassemble(), "v_cndmask_b32_dpp v0, v11, v0 quad_perm:[0,0,0,0] row_mask:0xf "
                                 "bank_mask:0xf bound_ctrl:1");
}

TEST(DecoderSmokeTest, Gfx1201DppCndmaskUsesTrue16SuffixesWithoutOpSel) {
  const uint32_t words[] = {
      0xD65D5000u,
      0x01AA04FAu,
      0xFF010101u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "v_cndmask_b16");
  EXPECT_EQ(inst->disassemble(), "v_cndmask_b16_e64_dpp v0.h, v1.l, v2.h, vcc_lo row_shl:1 "
                                 "row_mask:0xf bank_mask:0xf");
}

TEST(DecoderSmokeTest, Gfx1201ClassifiesControlAndTranscendentalPredicates) {
  struct TestCase {
    uint32_t word;
    const char *mnemonic;
    bool writes_pc;
    bool terminates;
    bool transcendental;
    bool suspends;
  };
  constexpr TestCase cases[] = {
      {0xBE850087u, "s_mov_b32", false, false, false, false},
      {0xBFA00001u, "s_branch", true, false, false, false},
      {0xBE804800u, "s_setpc_b64", true, false, false, false},
      {0xBFB00000u, "s_endpgm", true, true, false, false},
      // Trap entry and return carry WRITES_PC, not a control-flow flag.
      {0xBF900000u, "s_trap", true, false, false, false},
      {0xBE804A00u, "s_rfe_b64", true, false, false, false},
      {0xBF830001u, "s_sleep", false, false, false, true},
      {0x7E0C6700u, "v_sqrt_f32", false, false, true, false},
      {0xD6800000u, "v_s_exp_f32", false, false, true, false},
      {0x4A040101u, "v_add_nc_u32", false, false, false, false},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.mnemonic);
    const uint32_t words[] = {test_case.word, 0, 0, 0};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(inst->mnemonic().starts_with(test_case.mnemonic));
    EXPECT_EQ(inst->writes_pc(), test_case.writes_pc);
    EXPECT_EQ(inst->is_program_terminator(), test_case.terminates);
    EXPECT_EQ(inst->is_transcendental(), test_case.transcendental);
    EXPECT_EQ(inst->suspends_wave(), test_case.suspends);
  }
}

TEST(DecoderSmokeTest, Gfx1201ClassifiesExecutionBlocks) {
  using amdgpu::ExecutionBlock;
  struct TestCase {
    std::array<uint32_t, 4> words;
    const char *mnemonic;
    ExecutionBlock block;
  };
  const TestCase cases[] = {
      {{0xBE850087u}, "s_mov_b32", ExecutionBlock::SALU},
      {{0xBFC00000u}, "s_wait_loadcnt", ExecutionBlock::SALU},
      {{0xBF94FFFFu}, "s_barrier_wait", ExecutionBlock::SALU},
      {{0x4A040101u}, "v_add_nc_u32", ExecutionBlock::VALU},
      {{0x7E0C6700u}, "v_sqrt_f32", ExecutionBlock::VALU},
      {{0xCA500501u, 0x00000903u}, "v_dual_cndmask_b32", ExecutionBlock::VALU},
      {{0xBFA00001u}, "s_branch", ExecutionBlock::BRANCH},
      {{0xBE804800u}, "s_setpc_b64", ExecutionBlock::BRANCH},
      {{0xBFB00000u}, "s_endpgm", ExecutionBlock::BRANCH},
      {{0xF40001C0u, 0xF8000000u}, "s_load_b32", ExecutionBlock::SMEM},
      // Scalar cache maintenance carries no memory-issue metadata.
      {{0xF4042000u, 0u}, "s_dcache_inv", ExecutionBlock::SMEM},
      {{0xEE050000u, 4u, 0u}, "global_load_b32", ExecutionBlock::VMEM},
      {{0xD8D80000u, 0x01000000u}, "ds_load_b32", ExecutionBlock::LDS},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.mnemonic);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, test_case.words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(inst->mnemonic().starts_with(test_case.mnemonic));
    EXPECT_EQ(inst->amdgpu_execution_block(), test_case.block);
  }
}

TEST(DecoderSmokeTest, Gfx1250ClassifiesTranscendentalAndSleepPredicates) {
  struct TestCase {
    uint32_t word;
    const char *mnemonic;
    bool transcendental;
    bool suspends;
  };
  constexpr TestCase cases[] = {
      {0x7E003D00u, "v_tanh_f32", true, false},
      {0x7E006700u, "v_sqrt_f32", true, false},
      // A unit classification, not the S_DELAY_ALU class, which tracks F64 as VALU.
      {0x7E005F00u, "v_rcp_f64", true, false},
      {0x7E000300u, "v_mov_b32", false, false},
      {0xBF840001u, "s_monitor_sleep", false, true},
      {0xBF830001u, "s_sleep", false, true},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.mnemonic);
    const uint32_t words[] = {test_case.word, 0, 0, 0};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(inst->mnemonic().starts_with(test_case.mnemonic));
    EXPECT_EQ(inst->is_transcendental(), test_case.transcendental);
    EXPECT_EQ(inst->suspends_wave(), test_case.suspends);
  }
}

TEST(DecoderSmokeTest, Gfx90aAccumulatorOnlySourcesRequireRegisters) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna2);
  ASSERT_NE(decoder, nullptr);
  const std::array move{0x7e02a502u};              // v_accvgpr_mov_b32 a1, a2
  const std::array read{0xd3d84002u, 0x1800010au}; // v_accvgpr_read_b32 v2, a10
  EXPECT_TRUE(decoder->decode_window(move).succeeded());
  EXPECT_TRUE(decoder->decode_window(read).succeeded());
  for (unsigned raw : {0u, 128u, 255u}) {
    const std::array invalid_move{0x7e02a400u | raw, 0u};
    const std::array invalid_read{0xd3d84002u, 0x18000000u | raw};
    EXPECT_TRUE(decoder->decode_window(invalid_move).failed()) << raw;
    EXPECT_TRUE(decoder->decode_window(invalid_read).failed()) << raw;
  }
}

TEST(DecoderSmokeTest, Gfx90aRejectsUnassignedImageAndFlatEncodings) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna2);
  ASSERT_NE(decoder, nullptr);
  // MIMG bit 0 is bit 7 of the opcode. FLAT bit 15:14 selects the segment,
  // with separate opcode tables for generic, scratch and global addresses.
  constexpr std::array valid = {
      std::array{0xf0000100u, 0x00020000u}, // image_load
      std::array{0xdd080000u, 0x00000000u}, // flat_atomic_add
      std::array{0xdd088000u, 0x007f0000u}, // global_atomic_add
      std::array{0xdc504000u, 0x007f0000u}, // scratch_load_dword
  };
  for (const auto &words : valid) {
    EXPECT_TRUE(decoder->decode_window(words).succeeded()) << std::hex << words[0];
  }
  constexpr std::array invalid = {
      std::array{0xf0000101u, 0x00020000u}, // unassigned MIMG opcode 128
      std::array{0xdd084000u, 0x007f0000u}, // scratch has no atomic_add
      std::array{0xdc50c000u, 0x007f0000u}, // reserved segment 3
  };
  for (const auto &words : invalid) {
    EXPECT_TRUE(decoder->decode_window(words).failed()) << std::hex << words[0];
  }
}

TEST(DecoderSmokeTest, Gfx942ClassifiesTimestampTrapAndDebugBranchBlocks) {
  using amdgpu::ExecutionBlock;
  struct TestCase {
    uint32_t word;
    const char *mnemonic;
    ExecutionBlock block;
    std::optional<int64_t> direct_offset = std::nullopt;
  };
  constexpr TestCase cases[] = {
      // SMEM-encoded and returned through the scalar memory path.
      {0xC0900000u, "s_memtime", ExecutionBlock::SMEM},
      {0xBF920000u, "s_trap", ExecutionBlock::BRANCH},
      {0xBE801F00u, "s_rfe_b64", ExecutionBlock::BRANCH},
      // STATUS.COND_DBG_SYS controls the signed PC-relative branch.
      {0xBF970001u, "s_cbranch_cdbgsys", ExecutionBlock::BRANCH, 4},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(decoder, nullptr);
  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.mnemonic);
    const uint32_t words[] = {test_case.word, 0, 0, 0};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(inst->mnemonic().starts_with(test_case.mnemonic));
    EXPECT_EQ(inst->amdgpu_execution_block(), test_case.block);
    EXPECT_EQ(inst->writes_pc(), test_case.block == ExecutionBlock::BRANCH);
    EXPECT_EQ(inst->is_branch(), test_case.direct_offset.has_value());
    EXPECT_EQ(inst->branch_offset_bytes(), test_case.direct_offset);
  }
}

TEST(DecoderSmokeTest, DppControlNamesFollowIsaDialect) {
  struct TestCase {
    rocjitsu::IsaFamily arch;
    uint32_t control;
    const char *expected_attribute;
  };
  constexpr TestCase cases[] = {
      {rocjitsu::IsaFamily::Cdna4, 0x142, "row_bcast:15"},
      {rocjitsu::IsaFamily::Cdna4, 0x150, "row_newbcast:0"},
      {rocjitsu::IsaFamily::Rdna4, 0x150, "row_share:0"},
      {rocjitsu::IsaFamily::Rdna4, 0x160, "row_xmask:0"},
  };

  for (const auto &tc : cases) {
    const uint32_t words[] = {
        0x7E0002FAu,
        0xFF000001u | (tc.control << 8),
    };
    auto decoder = Decoder::create(tc.arch);
    ASSERT_NE(decoder, nullptr);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    EXPECT_NE(inst->disassemble().find(tc.expected_attribute), std::string::npos)
        << inst->disassemble();
  }
}

TEST(DecoderSmokeTest, DppControlsReservedBySelectedIsaAreRejected) {
  struct TestCase {
    rocjitsu::IsaFamily arch;
    uint32_t control;
  };
  constexpr TestCase cases[] = {
      {rocjitsu::IsaFamily::Cdna4, 0x160},
      {rocjitsu::IsaFamily::Rdna4, 0x142},
  };

  for (const auto &tc : cases) {
    const uint32_t words[] = {
        0x7E0002FAu,
        0xFF000001u | (tc.control << 8),
    };
    auto decoder = Decoder::create(tc.arch);
    ASSERT_NE(decoder, nullptr);
    EXPECT_TRUE(decode_fails(*decoder, words));
  }
}

TEST(DecoderSmokeTest, Gfx1201DisassemblesVop3pAttributes) {
  const uint32_t words[] = {
      0xCC0FD3FFu,
      0x6A00D6FFu, // v_pk_add_f16 with all packed attributes set.
      0x0000FE0Bu,
      0,
  };

  for (const auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    const char *vcc_hi = arch == rocjitsu::IsaFamily::Cdna5 ? "VCC_HI" : "vcc_hi";
    EXPECT_EQ(inst->disassemble(),
              std::string("v_pk_add_f16 v255, 0xfe0b, ") + vcc_hi +
                  " op_sel:[0,1] op_sel_hi:[1,0] neg_lo:[1,1] neg_hi:[1,1] clamp");
  }
}

TEST(DecoderSmokeTest, Gfx1201NonPackedVop3pUsesZeroOpSelHiDefault) {
  const uint32_t words[] = {
      0xCC160000u,
      0x00000000u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "v_dot4_i32_iu8 v0, s0, s0, s0");
}

TEST(DecoderSmokeTest, Gfx950DisassemblesVop3pAttributes) {
  const uint32_t words[] = {
      0xD38F4805u,
      0x18020501u, // v_pk_add_f16 v5, v1, v2 op_sel:[1,0].
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "v_pk_add_f16 v5, v1, v2 op_sel:[1,0]");
}

TEST(DecoderSmokeTest, Gfx1201DisassemblesVop3Attributes) {
  const uint32_t words[] = {
      0xD648C300u,
      0x2C0E0501u, // v_fma_f16 with source, true16, clamp, and output modifiers.
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(),
            "v_fma_f16 v0.h, -|v1.l|, |v2.l|, v3.l op_sel:[0,0,0,1] clamp mul:2");
}

TEST(DecoderSmokeTest, Gfx1201CndmaskB16UsesTrue16SuffixesOnly) {
  const uint32_t words[] = {
      0xD65D5000u,
      0x01AA0501u, // v_cndmask_b16 v0.h, v1.l, v2.h, vcc_lo.
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "v_cndmask_b16 v0.h, v1.l, v2.h, vcc_lo");
}

TEST(DecoderSmokeTest, Gfx1201IgnoresReservedVop3OpSelBits) {
  const uint32_t words[] = {
      0xD6134800u,
      0x040E0501u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "v_fma_f32 v0, v1, v2, v3");
}

TEST(DecoderSmokeTest, Gfx950DisassemblesVop3Attributes) {
  const uint32_t words[] = {
      0xD1CB8300u,
      0x2C0E0501u, // v_fma_f32 with source, clamp, and output modifiers.
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "v_fma_f32 v0, -|v1|, |v2|, v3 clamp mul:2");
}

TEST(DecoderSmokeTest, Gfx950Vop3OpSelDoesNotAddHalfSuffixes) {
  const uint32_t words[] = {
      0xD2050805u,
      0x040E0501u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "v_mad_i16 v5, v1, v2, v3 op_sel:[1,0,0,0]");
}

TEST(DecoderSmokeTest, Gfx12CachePolicyUsesOperationKind) {
  struct TestCase {
    std::array<uint32_t, 3> words;
    const char *expected_disassembly;
  };
  constexpr TestCase cases[] = {
      {{{0xEE050000u, 0x001C0000u, 0x00000001u}},
       "global_load_b32 v0, v1, s[0:1] th:TH_LOAD_NT scope:SCOPE_SYS"},
      {{{0xEE068000u, 0x001C0000u, 0x00000001u}},
       "global_store_b32 v1, v0, s[0:1] th:TH_STORE_NT scope:SCOPE_SYS"},
      {{{0xEE0D4000u, 0x011C0000u, 0x00000001u}},
       "global_atomic_add_u32 v0, v1, v2, s[0:1] th:TH_ATOMIC_RETURN scope:SCOPE_SYS"},
  };

  for (const auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (const auto &tc : cases) {
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, tc.words.data()));
      ASSERT_NE(inst, nullptr);
      EXPECT_EQ(inst->disassemble(), tc.expected_disassembly);
    }
  }
}

TEST(DecoderSmokeTest, Gfx12VbufferAddressModifiersPrecedeCachePolicy) {
  constexpr uint32_t words[] = {
      0xC4050003u,
      0x409C1005u,
      0x00001001u,
  };

  for (const auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->disassemble(),
              "buffer_load_b32 v5, v1, s[8:11], s3 offen offset:16 th:TH_LOAD_NT scope:SCOPE_SYS");
  }
}

TEST(DecoderSmokeTest, Gfx1201ImageCachePolicyUsesOperationKind) {
  struct TestCase {
    std::array<uint32_t, 4> words;
    const char *expected_disassembly;
  };
  constexpr TestCase cases[] = {
      {{{0xD0400000u, 0x003C0000u, 0x00000000u, 0x00000000u}},
       "image_load v0, v0, s[0:7] th:TH_LOAD_BYPASS scope:SCOPE_SYS"},
      {{{0xD0418000u, 0x003C0000u, 0x00000000u, 0x00000000u}},
       "image_store v0, v0, s[0:7] th:TH_STORE_BYPASS scope:SCOPE_SYS"},
      {{{0xD0430000u, 0x003C0000u, 0x00000000u, 0x00000000u}},
       "image_atomic_add_uint v0, v0, s[0:7] th:TH_ATOMIC_NT_RETURN scope:SCOPE_SYS"},
      {{{0xE446C000u, 0x003C0000u, 0x00000000u, 0x00000000u}},
       "image_sample v0, v0, s[0:7], s[0:3] th:TH_LOAD_BYPASS scope:SCOPE_SYS"},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  for (const auto &tc : cases) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, tc.words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->disassemble(), tc.expected_disassembly);
  }
}

TEST(DecoderSmokeTest, Gfx1201SingleImageAddressUsesCanonicalRegisterSpelling) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  for (const auto &[dim, a16] :
       {std::pair{amdgpu::kImageDim1d, false}, std::pair{amdgpu::kImageDim2d, true}}) {
    for (const bool load : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "dim=" << unsigned{dim} << " a16=" << a16 << " load=" << load);
      const auto words = rdna4::build_vimage(
          load ? rdna4::kImageLoadVimage : rdna4::kImageStoreVimage,
          {.dim = dim, .a16 = a16, .dmask = 1, .vdata = 8, .vaddr0 = 4, .vaddr1 = 9});
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      EXPECT_EQ(inst->disassemble(),
                load ? "image_load v8, v4, s[0:7]" : "image_store v8, v4, s[0:7]");
    }
  }
}

TEST(DecoderSmokeTest, Gfx12SampleCompareGradientsGroupTrailingAddressWords) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  auto inst =
      decoder->decode_window(rdna4::build_vsample(rdna4::kImageSampleCDVsample, {.dim = 1,
                                                                                 .dmask = 1,
                                                                                 .vdata = 8,
                                                                                 .samp = 8,
                                                                                 .vaddr0 = 10,
                                                                                 .vaddr1 = 20,
                                                                                 .vaddr2 = 30,
                                                                                 .vaddr3 = 40}));
  ASSERT_TRUE(inst.succeeded());
  EXPECT_NE(inst.value()->disassemble().find("[v10, v20, v30, v[40:43]]"), std::string::npos)
      << inst.value()->disassemble();
}

TEST(DecoderSmokeTest, Gfx1201ImageDataWidthUsesMaskPackingAndStatus) {
  struct TestCase {
    const char *name;
    uint8_t opcode;
    bool store;
    bool vsample;
    bool gather;
    bool sampler;
  };
  const TestCase cases[] = {
      {"load", rdna4::kImageLoadVimage, false, false, false, false},
      {"store", rdna4::kImageStoreVimage, true, false, false, false},
      {"sample_lz", rdna4::kImageSampleLzVsample, false, true, false, true},
      {"gather4", rdna4::kImageGather4Vsample, false, true, true, true},
      {"msaa_load", rdna4::kImageMsaaLoadVsample, false, true, true, false},
      {"sample_cd_cl_g16", rdna4::kImageSampleCDClG16Vsample, false, true, false, true},
  };
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  for (uint8_t mask : {0, 1, 3, 5, 7, 15}) {
    for (uint8_t d16 : {0, 1}) {
      for (uint8_t tfe : {0, 1}) {
        for (uint8_t lwe : {0, 1}) {
          for (const auto &tc : cases) {
            SCOPED_TRACE(mask);
            SCOPED_TRACE(d16);
            SCOPED_TRACE(tfe);
            SCOPED_TRACE(tc.name);
            SCOPED_TRACE(lwe);
            // Gather selects one channel but always returns four texels.
            if (tc.gather && std::popcount(mask) != 1) {
              continue;
            }
            const auto words =
                tc.vsample
                    ? rdna4::build_vsample(
                          tc.opcode,
                          {.dim = 1, .tfe = tfe, .d16 = d16, .dmask = mask, .vdata = 8, .lwe = lwe})
                    : rdna4::build_vimage(
                          tc.opcode, {.dim = 1, .d16 = d16, .dmask = mask, .vdata = 8, .tfe = tfe});
            util::StringDiagnostic error;
            auto decoded = decoder->decode_window(words, 0, error.emitter());
            ASSERT_TRUE(decoded.succeeded()) << error.message();
            const auto *data =
                tc.store ? decoded.value()->src_operand(0) : decoded.value()->dst_operand(0);
            ASSERT_NE(data, nullptr);
            const unsigned components = tc.gather ? 4 : std::max(1, std::popcount(mask));
            const bool status = !tc.store && ((tfe && mask) || (tc.sampler && lwe));
            const unsigned registers = (d16 ? (components + 1) / 2 : components) + status;
            EXPECT_EQ(data->size_bits(), registers * 32);
            const auto reg = data->to_register_ref();
            ASSERT_TRUE(reg.has_value());
            EXPECT_EQ(reg->index, 8u);
            EXPECT_EQ(reg->width, registers);
          }
        }
      }
    }
  }
}

TEST(DecoderSmokeTest, MultiPixelImageLoadsRetainConservativeDataFootprint) {
  struct TestCase {
    rocjitsu::IsaFamily arch;
    uint16_t opcode;
  };
  const TestCase cases[] = {
      {rocjitsu::IsaFamily::Rdna1, rdna1::kImageLoadBy2Mimg},
      {rocjitsu::IsaFamily::Rdna1, rdna1::kImageLoadBy4Mimg},
      {rocjitsu::IsaFamily::Rdna2, rdna2::kImageLoadBy2Mimg},
      {rocjitsu::IsaFamily::Rdna2, rdna2::kImageLoadBy4Mimg},
  };
  for (const auto &tc : cases) {
    SCOPED_TRACE(static_cast<unsigned>(tc.arch));
    SCOPED_TRACE(tc.opcode);
    auto decoder = Decoder::create(tc.arch);
    for (uint8_t mask : {1, 5}) {
      for (uint8_t d16 : {0, 1}) {
        for (uint8_t tfe : {0, 1}) {
          SCOPED_TRACE(testing::Message()
                       << "dmask=" << +mask << " d16=" << +d16 << " tfe=" << +tfe);
          const auto words =
              tc.arch == rocjitsu::IsaFamily::Rdna1
                  ? rdna1::build_mimg(tc.opcode,
                                      {.dmask = mask, .tfe = tfe, .vdata = 8, .d16 = d16})
                  : rdna2::build_mimg(tc.opcode,
                                      {.dmask = mask, .tfe = tfe, .vdata = 8, .d16 = d16});
          auto inst = decoder->decode_window(words);
          ASSERT_TRUE(inst.succeeded());
          const auto width = static_cast<uint8_t>(4 + tfe);
          EXPECT_EQ(inst.value()->dst_operand(0)->size_bits(), width * 32);
          InstDefUse def_use(*inst.value(), 32);
          EXPECT_TRUE(def_use.defs.contains({RegClass::VGPR, 8, width}));
          EXPECT_FALSE(
              def_use.defs.contains({RegClass::VGPR, static_cast<uint16_t>(8 + width), 1}));
          EXPECT_TRUE(def_use.has_predicated_def);
        }
      }
    }
  }
}

TEST(DecoderSmokeTest, ImageAtomicsSeparatePayloadFromOptionalReturn) {
  constexpr uint8_t kDeviceScope = 2;
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Rdna1,
        rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
        rocjitsu::IsaFamily::Rdna4}) {
    for (bool compare_swap : {false, true}) {
      for (bool wide : {false, true}) {
        for (uint8_t return_control = 0;
             return_control < (arch == rocjitsu::IsaFamily::Rdna4 ? 8 : 2); ++return_control) {
          for (bool tfe : {false, true}) {
            const bool split = arch == rocjitsu::IsaFamily::Rdna4;
            const uint8_t th = split ? return_control : 0;
            const bool returns =
                split ? (th & amdgpu::GFX12_TH_ATOMIC_RETURN) != 0 : return_control != 0;
            if (tfe && !returns) {
              continue; // Qualify TFE status together with a returned value.
            }
            if (tfe && arch == rocjitsu::IsaFamily::Cdna2) {
              continue; // This encoding has no TFE field.
            }
            SCOPED_TRACE(static_cast<unsigned>(arch));
            SCOPED_TRACE(compare_swap);
            SCOPED_TRACE(wide);
            SCOPED_TRACE(return_control);
            SCOPED_TRACE(tfe);
            const unsigned result_words = wide ? 2 : 1;
            const unsigned payload_words = result_words * (compare_swap ? 2 : 1);
            const uint8_t mask = (1u << payload_words) - 1;
            std::vector<uint32_t> words;
            auto assign = [&](auto encoded) { words.assign(encoded.begin(), encoded.end()); };
            auto encode_mimg = [&](auto fields, auto builder, auto opcode) {
              fields.dmask = mask;
              if constexpr (requires { fields.tfe; }) {
                fields.tfe = tfe;
              }
              fields.glc = returns;
              fields.vdata = 8;
              assign(builder(opcode, fields));
            };
            if (arch == rocjitsu::IsaFamily::Cdna1) {
              encode_mimg(cdna1::MimgBuilderFields{}, cdna1::build_mimg,
                          compare_swap ? cdna1::kImageAtomicCmpswapMimg
                                       : cdna1::kImageAtomicAddMimg);
            } else if (arch == rocjitsu::IsaFamily::Cdna2) {
              encode_mimg(cdna2::MimgBuilderFields{}, cdna2::build_mimg,
                          compare_swap ? cdna2::kImageAtomicCmpswapMimg
                                       : cdna2::kImageAtomicAddMimg);
            } else if (arch == rocjitsu::IsaFamily::Rdna1) {
              encode_mimg(rdna1::MimgBuilderFields{}, rdna1::build_mimg,
                          compare_swap ? rdna1::kImageAtomicCmpswapMimg
                                       : rdna1::kImageAtomicAddMimg);
            } else if (arch == rocjitsu::IsaFamily::Rdna2) {
              encode_mimg(rdna2::MimgBuilderFields{}, rdna2::build_mimg,
                          compare_swap ? rdna2::kImageAtomicCmpswapMimg
                                       : rdna2::kImageAtomicAddMimg);
            } else if (arch == rocjitsu::IsaFamily::Rdna3) {
              encode_mimg(rdna3::MimgBuilderFields{}, rdna3::build_mimg,
                          compare_swap ? rdna3::kImageAtomicCmpswapMimg
                                       : rdna3::kImageAtomicAddMimg);
            } else if (arch == rocjitsu::IsaFamily::Rdna3_5) {
              rdna3_5::MimgBuilderFields fields{};
              fields.dim = 1;
              fields.nsa = 1;
              fields.dmask = mask;
              fields.glc = returns;
              fields.tfe = tfe;
              fields.vdata = 8;
              fields.vaddr = 20;
              assign(rdna3_5::build_mimg(compare_swap ? rdna3_5::kImageAtomicCmpswapMimg
                                                      : rdna3_5::kImageAtomicAddMimg,
                                         fields));
              words.push_back(21);
            } else {
              rdna4::VimageBuilderFields fields{};
              fields.dmask = mask;
              fields.tfe = tfe;
              fields.scope = kDeviceScope;
              fields.th = th;
              fields.vdata = 8;
              assign(rdna4::build_vimage(compare_swap ? rdna4::kImageAtomicCmpswapVimage
                                                      : rdna4::kImageAtomicAddUintVimage,
                                         fields));
            }
            auto decoder = Decoder::create(arch);
            util::StringDiagnostic error;
            auto decoded = decoder->decode_window(words, 0, error.emitter());
            ASSERT_TRUE(decoded.succeeded()) << error.message();
            const unsigned display_words = payload_words + tfe;
            const auto payload_name =
                display_words == 1 ? "v8" : "v[8:" + std::to_string(7 + display_words) + "]";
            const auto prefix =
                std::string(decoded.value()->mnemonic()) + " " + payload_name + ", ";
            EXPECT_TRUE(decoded.value()->disassemble().starts_with(prefix))
                << decoded.value()->disassemble();
            EXPECT_EQ(decoded.value()->disassemble().find(payload_name, prefix.size()),
                      std::string::npos)
                << decoded.value()->disassemble();
            if (arch == rocjitsu::IsaFamily::Rdna3_5) {
              EXPECT_NE(decoded.value()->disassemble().find("[v20, v21]"), std::string::npos)
                  << decoded.value()->disassemble();
            }
            InstDefUse def_use(*decoded.value(), 64);
            for (unsigned word = 0; word < 5; ++word) {
              const RegisterRef reg{RegClass::VGPR, static_cast<uint16_t>(8 + word), 1};
              EXPECT_EQ(def_use.uses.contains(reg), word < payload_words);
              EXPECT_EQ(def_use.defs.contains(reg), returns && word < result_words + tfe);
            }
          }
        }
      }
    }
  }
}

TEST(Cdna1DecodeTest, PackedImageLoadMasksThePayloadBeforeTfeStatus) {
  struct Case {
    uint8_t dmask;
    uint8_t tfe;
    std::vector<uint8_t> bytes;
  };
  const Case cases[] = {
      {1, 0, {0x3}},
      {1, 1, {0x3, 0xf}},
      {7, 0, {0xf, 0x3}},
      {7, 1, {0xf, 0x3, 0xf}},
  };
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna1);
  for (const auto &tc : cases) {
    SCOPED_TRACE(testing::Message() << "dmask=" << +tc.dmask << " tfe=" << +tc.tfe);
    const auto words = cdna1::build_mimg(cdna1::kImageLoadMimg,
                                         {.dmask = tc.dmask, .tfe = tc.tfe, .vdata = 8, .d16 = 1});
    auto inst = decoder->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    auto dst = inst.value()->dst_operand(0)->to_register_ref();
    ASSERT_TRUE(dst.has_value());
    amdgpu::RegisterModifiers modifiers{};
    inst.value()->amdgpu_register_modifiers(modifiers);
    std::vector<uint8_t> bytes;
    amdgpu::for_each_memory_result_range(*dst, modifiers, false,
                                         [&](RegisterRef range, uint8_t mask) {
                                           EXPECT_EQ(range.cls, RegClass::VGPR);
                                           EXPECT_EQ(range.index, 8 + bytes.size());
                                           bytes.insert(bytes.end(), range.width, mask);
                                         });
    EXPECT_EQ(bytes, tc.bytes);
  }
}

TEST(DecoderSmokeTest, LegacyImageLoadWidthsUseMaskPackingAndStatus) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Rdna1,
        rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    auto decoder = Decoder::create(arch);
    for (uint8_t mask : {1, 3, 9, 15}) {
      for (uint8_t d16 : {0, 1}) {
        for (uint8_t tfe : {0, 1}) {
          if (arch == rocjitsu::IsaFamily::Cdna2 && tfe) {
            continue; // This encoding has no TFE field.
          }
          SCOPED_TRACE(static_cast<unsigned>(arch));
          SCOPED_TRACE(mask);
          SCOPED_TRACE(d16);
          SCOPED_TRACE(tfe);
          auto encode = [&](auto fields, auto builder) {
            fields.dmask = mask;
            fields.d16 = d16;
            if constexpr (requires { fields.tfe; }) {
              fields.tfe = tfe;
            }
            fields.vdata = 8;
            return builder(0, fields); // IMAGE_LOAD
          };
          std::array<uint32_t, 2> words{};
          switch (arch) {
          case rocjitsu::IsaFamily::Cdna1:
            words = encode(cdna1::MimgBuilderFields{}, cdna1::build_mimg);
            break;
          case rocjitsu::IsaFamily::Cdna2:
            words = encode(cdna2::MimgBuilderFields{}, cdna2::build_mimg);
            break;
          case rocjitsu::IsaFamily::Rdna1:
            words = encode(rdna1::MimgBuilderFields{}, rdna1::build_mimg);
            break;
          case rocjitsu::IsaFamily::Rdna2:
            words = encode(rdna2::MimgBuilderFields{}, rdna2::build_mimg);
            break;
          case rocjitsu::IsaFamily::Rdna3:
            words = encode(rdna3::MimgBuilderFields{}, rdna3::build_mimg);
            break;
          case rocjitsu::IsaFamily::Rdna3_5:
            words = encode(rdna3_5::MimgBuilderFields{}, rdna3_5::build_mimg);
            break;
          default:
            FAIL() << "unexpected architecture";
          }
          util::StringDiagnostic error;
          auto decoded = decoder->decode_window(words, 0, error.emitter());
          ASSERT_TRUE(decoded.succeeded()) << error.message();
          const unsigned channels = std::popcount(mask);
          const unsigned registers = (d16 ? (channels + 1) / 2 : channels) + tfe;
          EXPECT_EQ(decoded.value()->dst_operand(0)->size_bits(), registers * 32);
        }
      }
    }
  }
}

TEST(DecoderSmokeTest, Gfx1201Dpp8MnemonicRequiresInstructionSupport) {
  const uint32_t words[] = {
      0xD5800000u,
      0x000000E9u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "v_nop");
  EXPECT_EQ(inst->size(), sizeof(words));
}

TEST(DecoderSmokeTest, Gfx1201DppSpellingAndTrue16HalvesMatchEncoding) {
  struct TestCase {
    std::array<uint32_t, 3> words;
    const char *expected_disassembly;
  };
  constexpr TestCase cases[] = {
      {{{0x640A04FAu, 0xFF003981u, 0}},
       "v_add_f16_dpp v5.l, v1.h, v2.l quad_perm:[1,2,3,0] row_mask:0xf bank_mask:0xf"},
      {{{0x7F1AD4FAu, 0xFF00398Cu, 0}},
       "v_cvt_i32_i16_dpp v141, v12.h quad_perm:[1,2,3,0] row_mask:0xf bank_mask:0xf"},
      {{{0x7C73F8FAu, 0xFF00391Fu, 0}},
       "v_cmp_lt_u16 v31.l, v124.h quad_perm:[1,2,3,0] row_mask:0xf bank_mask:0xf"},
      {{{0xD5320805u, 0x000204E9u, 0xFAC68801u}},
       "v_add_f16_e64_dpp v5.l, v1.h, v2.l op_sel:[1,0,0] "
       "dpp8:[0,1,2,3,4,5,6,7]"},
      {{{0xD5325005u, 0x000204E9u, 0xFAC68801u}},
       "v_add_f16_e64_dpp v5.h, v1.l, v2.h op_sel:[0,1,1] "
       "dpp8:[0,1,2,3,4,5,6,7]"},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  for (const auto &tc : cases) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, tc.words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->disassemble(), tc.expected_disassembly);
  }
}

TEST(DecoderSmokeTest, Gfx1201Vop3SdstRendersOutputModifiers) {
  struct TestCase {
    std::array<uint32_t, 2> words;
    const char *expected_disassembly;
  };
  constexpr TestCase cases[] = {
      {{{0xD7008000u, 0x02020501u}}, "v_add_co_u32 v0, s[0:1], v1, v2 clamp"},
      {{{0xD6FC6A00u, 0x0C0E0501u}}, "v_div_scale_f32 v0, vcc_lo, v1, v2, v3 mul:2"},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  for (const auto &tc : cases) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, tc.words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->disassemble(), tc.expected_disassembly);
  }
}

TEST(PackedTrue16DisassemblyTest, SwapOmitsTiedSourceOperands) {
  constexpr std::array architectures{
      rocjitsu::IsaFamily::Rdna3,
      rocjitsu::IsaFamily::Rdna3_5,
      rocjitsu::IsaFamily::Rdna4,
      rocjitsu::IsaFamily::Cdna5,
  };
  constexpr uint32_t words[] = {0x7E0ACD81u, 0u};

  for (auto arch : architectures) {
    SCOPED_TRACE(static_cast<int>(arch));
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->disassemble(), "v_swap_b16 v5.l, v1.h");
  }
}

// AMDGPU ISAs × 2 instructions.
// CDNA1/2/3/4 and RDNA1/2 share the GFX9/GFX10 s_endpgm encoding (op=1).
// RDNA3/3.5/4 use the GFX11/GFX12 encoding where s_endpgm moved to op=48.
INSTANTIATE_TEST_SUITE_P(
    AllIsas, DecoderSmokeTest,
    ::testing::Values(
        DecodeCase{rocjitsu::IsaFamily::Cdna1, "cdna1", S_NOP, "s_nop", 4},
        DecodeCase{rocjitsu::IsaFamily::Cdna1, "cdna1", S_ENDPGM_GFX9, "s_endpgm", 4},
        DecodeCase{rocjitsu::IsaFamily::Cdna2, "cdna2", S_NOP, "s_nop", 4},
        DecodeCase{rocjitsu::IsaFamily::Cdna2, "cdna2", S_ENDPGM_GFX9, "s_endpgm", 4},
        DecodeCase{rocjitsu::IsaFamily::Cdna3, "cdna3", S_NOP, "s_nop", 4},
        DecodeCase{rocjitsu::IsaFamily::Cdna3, "cdna3", S_ENDPGM_GFX9, "s_endpgm", 4},
        DecodeCase{rocjitsu::IsaFamily::Cdna4, "cdna4", S_NOP, "s_nop", 4},
        DecodeCase{rocjitsu::IsaFamily::Cdna4, "cdna4", S_ENDPGM_GFX9, "s_endpgm", 4},
        DecodeCase{rocjitsu::IsaFamily::Rdna1, "rdna1", S_NOP, "s_nop", 4},
        DecodeCase{rocjitsu::IsaFamily::Rdna1, "rdna1", S_ENDPGM_GFX9, "s_endpgm", 4},
        DecodeCase{rocjitsu::IsaFamily::Rdna2, "rdna2", S_NOP, "s_nop", 4},
        DecodeCase{rocjitsu::IsaFamily::Rdna2, "rdna2", S_ENDPGM_GFX9, "s_endpgm", 4},
        DecodeCase{rocjitsu::IsaFamily::Rdna3, "rdna3", S_NOP, "s_nop", 4},
        DecodeCase{rocjitsu::IsaFamily::Rdna3, "rdna3", S_ENDPGM_GFX11, "s_endpgm", 4},
        DecodeCase{rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", S_NOP, "s_nop", 4},
        DecodeCase{rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", S_ENDPGM_GFX11, "s_endpgm", 4},
        DecodeCase{rocjitsu::IsaFamily::Rdna4, "rdna4", S_NOP, "s_nop", 4},
        DecodeCase{rocjitsu::IsaFamily::Rdna4, "rdna4", S_ENDPGM_GFX11, "s_endpgm", 4},
        DecodeCase{rocjitsu::IsaFamily::Cdna5, "gfx1250", S_NOP, "s_nop", 4},
        DecodeCase{rocjitsu::IsaFamily::Cdna5, "gfx1250", S_ENDPGM_GFX11, "s_endpgm", 4}),
    [](const ::testing::TestParamInfo<DecodeCase> &info) {
      std::string name = info.param.arch_name;
      name += "_";
      name += info.param.expected_mnemonic;
      return name;
    });

TEST(Rdna2DecodeTest, DecodesSplitOpcodesAndPromotedRelativeMoves) {
  const struct {
    std::array<uint32_t, 2> words;
    std::string_view mnemonic;
    uint16_t opcode;
  } cases[] = {
      {{0xf0000f31, 0x00020105}, "image_msaa_load", 128},
      {{0xf0880101, 0x00000000}, "image_sample_d_g16", 162},
      {{0xf1989f01, 0x00010409}, "image_bvh_intersect_ray", 230},
      {{0xf19c9f01, 0x00000000}, "image_bvh64_intersect_ray", 231},
      {{0xe8a00000, 0x00200000}, "tbuffer_load_format_d16_x", 8},
      {{0xe2000000, 0x00000000}, "buffer_load_format_d16_x", 128},
      {{0xd5c30000, 0x00000100}, "v_movrels_b32", 451},
      {{0xd5c40000, 0x00000100}, "v_movrelsd_b32", 452},
      {{0xd5c80000, 0x00000100}, "v_movrelsd_2_b32", 456},
      {{0xf4980000, 0xfa000000}, "s_atc_probe", 38},
      {{0xf49c0000, 0xfa000000}, "s_atc_probe_buffer", 39},
  };
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna2);
  ASSERT_NE(decoder, nullptr);
  for (const auto &entry : cases) {
    SCOPED_TRACE(entry.mnemonic);
    auto decoded = decoder->decode_window(entry.words);
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value()->mnemonic(), entry.mnemonic);
    EXPECT_EQ(decoded.value()->opcode(), entry.opcode);
    EXPECT_EQ(decoded.value()->size(), 8);
  }
}

TEST(Rdna2DecodeTest, RejectsUnassignedSegmentsAndDppControls) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna2);
  ASSERT_NE(decoder, nullptr);
  EXPECT_TRUE(decoder->decode_window(std::array<uint32_t, 2>{0xdc20c000, 0x007d0000}).failed());
  EXPECT_TRUE(decoder->decode_window(std::array<uint32_t, 2>{0xdcc84000, 0x007d0000}).failed());
  EXPECT_TRUE(decoder->decode_window(std::array<uint32_t, 2>{0xdcc88000, 0x007d0000}).succeeded());
  for (unsigned ctrl : {0x130u, 0x134u, 0x138u, 0x13cu, 0x142u, 0x143u, 0x160u, 0x16fu}) {
    SCOPED_TRACE(ctrl);
    const std::array<uint32_t, 2> words{0x7e0202fa, 0xff000002 | (ctrl << 8)};
    EXPECT_EQ(decoder->decode_window(words).succeeded(), ctrl >= 0x160);
  }
}

TEST(Rdna2DecodeTest, DecodesInterpolationAttributeFieldsAndSourceModifiers) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna2);
  ASSERT_NE(decoder, nullptr);
  for (const auto &[word, attribute] : std::array<std::pair<uint32_t, std::string_view>, 3>{{
           {0x02020440, "v5, v2, attr0.y"},
           {0x02020480, "v5, v2, attr0.z"},
           {0x420204c0, "v5, -v2, attr0.w"},
       }}) {
    const std::array<uint32_t, 2> words{0xd6000005, word};
    auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_NE(decoded.value()->disassemble().find(attribute), std::string::npos);
  }
}

TEST(ScalarRegisterSelectorDecodeTest, Rdna1AndRdna2RejectReservedHole) {
  constexpr auto rdna1_lower =
      rdna1::build_vop3(rdna1::kVReadfirstlaneB32Vop3, {.vdst = 123, .src0 = 256});
  constexpr auto rdna1_hole =
      rdna1::build_vop3(rdna1::kVReadfirstlaneB32Vop3, {.vdst = 124, .src0 = 256});
  constexpr auto rdna1_upper =
      rdna1::build_vop3(rdna1::kVReadfirstlaneB32Vop3, {.vdst = 125, .src0 = 256});
  constexpr auto rdna2_lower =
      rdna2::build_vop3(rdna2::kVReadfirstlaneB32Vop3, {.vdst = 123, .src0 = 256});
  constexpr auto rdna2_hole =
      rdna2::build_vop3(rdna2::kVReadfirstlaneB32Vop3, {.vdst = 124, .src0 = 256});
  constexpr auto rdna2_upper =
      rdna2::build_vop3(rdna2::kVReadfirstlaneB32Vop3, {.vdst = 125, .src0 = 256});

  auto validate = [](rocjitsu::IsaFamily arch, const char *arch_name, const auto &lower,
                     const auto &hole, const auto &upper) {
    SCOPED_TRACE(arch_name);
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);

    for (const auto &[words, expected_selector] :
         {std::pair{&lower, 123}, std::pair{&upper, 125}}) {
      std::unique_ptr<Instruction> inst;
      inst.reset(decode_valid(*decoder, words->data()));
      ASSERT_NE(inst, nullptr);
      ASSERT_EQ(inst->num_dst_operands(), 1);
      ASSERT_NE(inst->dst_operand(0), nullptr);
      EXPECT_EQ(inst->dst_operand(0)->encoding_value(), expected_selector);
    }

    EXPECT_TRUE(decode_fails(*decoder, hole.data()));
  };

  validate(rocjitsu::IsaFamily::Rdna1, "rdna1", rdna1_lower, rdna1_hole, rdna1_upper);
  validate(rocjitsu::IsaFamily::Rdna2, "rdna2", rdna2_lower, rdna2_hole, rdna2_upper);
}

TEST(OperandSelectorDecodeTest, Cdna1SdstRejectsReservedHole) {
  constexpr uint32_t lower = make_cdna1_sop1(124, 0);
  constexpr uint32_t hole = make_cdna1_sop1(125, 0);
  constexpr uint32_t upper = make_cdna1_sop1(126, 0);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna1);
  ASSERT_NE(decoder, nullptr);
  for (const auto &[word, expected_selector] : {std::pair{lower, 124}, std::pair{upper, 126}}) {
    std::unique_ptr<Instruction> inst;
    inst.reset(decode_valid(*decoder, &word));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->num_dst_operands(), 1);
    ASSERT_NE(inst->dst_operand(0), nullptr);
    EXPECT_EQ(inst->dst_operand(0)->encoding_value(), expected_selector);
  }

  EXPECT_TRUE(decode_fails(*decoder, &hole));
}

TEST(OperandSelectorDecodeTest, Cdna1RestrictedScalarSourceRejectsLiteralSelector) {
  cdna1::Operand valid(32, cdna1::OperandType::OPR_SSRC_NOLIT, 253);
  EXPECT_TRUE(valid.validate_encoding().succeeded());

  cdna1::Operand invalid(32, cdna1::OperandType::OPR_SSRC_NOLIT, 255);
  EXPECT_TRUE(invalid.validate_encoding().failed());
}

TEST(OperandSelectorDecodeTest, DirectSourceAndSmemOffsetRejectReservedSelectors) {
  constexpr auto vop1 = cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 209, .vdst = 0});
  auto gfx1250_decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(gfx1250_decoder, nullptr);
  EXPECT_TRUE(decode_fails(*gfx1250_decoder, vop1.data()));

  constexpr auto smem =
      cdna1::build_smem(cdna1::kSLoadDwordSmem, {.soffset_en = 1, .soffset = 125});
  auto cdna1_decoder = Decoder::create(rocjitsu::IsaFamily::Cdna1);
  ASSERT_NE(cdna1_decoder, nullptr);
  EXPECT_TRUE(decode_fails(*cdna1_decoder, smem.data()));
}

TEST(OperandSelectorDecodeTest, RestrictedVectorAndLaneOperandsRejectLiteralMarkers) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);

  const auto expect_rejected = [&](const auto &encoding) {
    std::array<uint32_t, 4> words{};
    for (size_t i = 0; i < encoding.size(); ++i) {
      words[i] = encoding[i];
    }
    words[encoding.size()] = 7;
    words[encoding.size() + 1] = 0;
    EXPECT_TRUE(decode_fails(*decoder, words.data()));
  };

  for (const uint16_t marker : {uint16_t{254}, uint16_t{255}}) {
    expect_rejected(cdna5::build_vop3(cdna5::kVReadfirstlaneB32Vop3, {.src0 = marker}));
    expect_rejected(cdna5::build_vop3(cdna5::kVReadlaneB32Vop3, {.src0 = marker, .src1 = 128}));
    expect_rejected(cdna5::build_vop3(cdna5::kVReadlaneB32Vop3, {.src0 = 256, .src1 = marker}));
  }
}

TEST(OperandSelectorDecodeTest, Gfx1250WmmaSrc2ValidatesVgprOrInlineSelector) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);

  const auto words_for = [](uint16_t selector) {
    const auto encoding =
        cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
                           {.vdst = 0, .src0 = 256, .src1 = 256, .src2 = selector});
    return std::array<uint32_t, 4>{encoding[0], encoding[1], 0, 0};
  };

  for (const uint16_t selector : {uint16_t{208}, uint16_t{240}, uint16_t{248}, uint16_t{256}}) {
    SCOPED_TRACE(selector);
    const auto words = words_for(selector);
    std::unique_ptr<Instruction> inst;
    inst.reset(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->num_src_operands(), 3);
    ASSERT_NE(inst->src_operand(2), nullptr);
    EXPECT_EQ(inst->src_operand(2)->encoding_value(), selector);
    EXPECT_EQ(inst->size(), 2 * static_cast<int>(sizeof(uint32_t)));
  }

  for (const uint16_t selector :
       {uint16_t{209}, uint16_t{239}, uint16_t{249}, uint16_t{253}, uint16_t{255}}) {
    SCOPED_TRACE(selector);
    const auto words = words_for(selector);
    EXPECT_TRUE(decode_fails(*decoder, words.data()));
  }

  for (const uint16_t selector : {uint16_t{0}, uint16_t{8}, uint16_t{129}, uint16_t{256}}) {
    SCOPED_TRACE(selector);
    const auto encoding =
        cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p,
                           {.vdst = 0, .src0 = 256, .src1 = 256, .src2 = selector});
    const std::array<uint32_t, 4> words{encoding[0], encoding[1], 0, 0};
    std::unique_ptr<Instruction> inst;
    inst.reset(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_NE(inst->src_operand(2), nullptr);
    EXPECT_EQ(inst->src_operand(2)->encoding_value(), selector);
  }
}

TEST(OperandSelectorDecodeTest, Gfx1250AndRdna4ValidateBarrierIdSelectors) {
  auto validate = [](rocjitsu::IsaFamily arch, const char *arch_name, auto build,
                     uint8_t negative_max) {
    SCOPED_TRACE(arch_name);
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);

    const std::array<uint8_t, 5> valid = {125, 128, 159, 193, negative_max};
    for (const uint8_t selector : valid) {
      SCOPED_TRACE(static_cast<int>(selector));
      const auto words = build(selector);
      std::unique_ptr<Instruction> inst;
      inst.reset(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      ASSERT_EQ(inst->num_src_operands(), 1);
      ASSERT_NE(inst->src_operand(0), nullptr);
      EXPECT_EQ(inst->src_operand(0)->encoding_value(), selector);
    }

    for (const uint8_t selector : std::array<uint8_t, 4>{0, 126, 160, 192}) {
      SCOPED_TRACE(static_cast<int>(selector));
      const auto words = build(selector);
      EXPECT_TRUE(decode_fails(*decoder, words.data()));
    }

    for (const uint8_t marker : {uint8_t{254}, uint8_t{255}}) {
      SCOPED_TRACE(static_cast<int>(marker));
      const auto base = build(marker);
      const std::array<uint32_t, 3> words = {base[0], 7, 0};
      EXPECT_TRUE(decode_fails(*decoder, words.data()));
    }
  };

  validate(
      rocjitsu::IsaFamily::Cdna5, "cdna5",
      [](uint8_t selector) {
        return cdna5::build_sop1(cdna5::kSBarrierSignalIsfirstSop1, {.ssrc0 = selector});
      },
      196);
  validate(
      rocjitsu::IsaFamily::Rdna4, "rdna4",
      [](uint8_t selector) {
        return rdna4::build_sop1(rdna4::kSBarrierSignalIsfirstSop1, {.ssrc0 = selector});
      },
      194);
}

TEST(RawEncodingTest, PreservesScalarLiteralWordsAcrossAmdgpuIsas) {
  struct Case {
    rocjitsu::IsaFamily arch;
    const char *arch_name;
    uint32_t word;
  };
  constexpr uint32_t s_mov_b32_literal = 0xBE8000FFu;
  constexpr uint32_t rdna1_s_mov_b32_literal = 0xBE8003FFu;
  constexpr Case cases[] = {
      {rocjitsu::IsaFamily::Cdna1, "cdna1", s_mov_b32_literal},
      {rocjitsu::IsaFamily::Cdna2, "cdna2", s_mov_b32_literal},
      {rocjitsu::IsaFamily::Cdna3, "cdna3", s_mov_b32_literal},
      {rocjitsu::IsaFamily::Cdna4, "cdna4", s_mov_b32_literal},
      {rocjitsu::IsaFamily::Rdna1, "rdna1", rdna1_s_mov_b32_literal},
      {rocjitsu::IsaFamily::Rdna2, "rdna2", rdna1_s_mov_b32_literal},
      {rocjitsu::IsaFamily::Rdna3, "rdna3", s_mov_b32_literal},
      {rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", s_mov_b32_literal},
      {rocjitsu::IsaFamily::Rdna4, "rdna4", s_mov_b32_literal},
      {rocjitsu::IsaFamily::Cdna5, "gfx1250", s_mov_b32_literal},
  };

  for (const auto &tc : cases) {
    SCOPED_TRACE(tc.arch_name);
    const uint32_t words[] = {tc.word, 0x12345678u};
    auto decoder = Decoder::create(tc.arch);
    ASSERT_NE(decoder, nullptr) << tc.arch_name;
    std::unique_ptr<Instruction> inst;
    inst.reset(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr) << tc.arch_name;
    ASSERT_EQ(inst->size(), sizeof(words)) << tc.arch_name;
    ASSERT_NE(inst->raw_encoding(), nullptr) << tc.arch_name;
    EXPECT_EQ(inst->raw_encoding()[0], words[0]) << tc.arch_name;
    EXPECT_EQ(inst->raw_encoding()[1], words[1]) << tc.arch_name;
  }
}

TEST(SendmsgReturnDecodeTest, Rdna3Selector255DoesNotConsumeLiteral) {
  constexpr uint32_t word = 0xBE804CFFu; // s_sendmsg_rtn_b32 s0, 255
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3);
  ASSERT_NE(decoder, nullptr);

  std::unique_ptr<Instruction> inst(decode_valid(*decoder, &word));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "s_sendmsg_rtn_b32");
  EXPECT_EQ(inst->size(), sizeof(word));
  EXPECT_EQ(inst->src_operand(0)->name(), "255");
}

TEST(SendmsgReturnDecodeTest, Rdna35FormatsReturnMessageSelector) {
  constexpr uint32_t words[] = {
      0xBE804C00u, // s_sendmsg_rtn_b32 s0, sendmsg(0, 0, 0)
      0xBE804D80u, // s_sendmsg_rtn_b64 s[0:1], sendmsg(MSG_RTN_GET_DOORBELL)
  };
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3_5);
  ASSERT_NE(decoder, nullptr);

  std::unique_ptr<Instruction> b32(decode_valid(*decoder, &words[0]));
  ASSERT_NE(b32, nullptr);
  EXPECT_EQ(b32->disassemble(), "s_sendmsg_rtn_b32 s0, sendmsg(0, 0, 0)");

  std::unique_ptr<Instruction> b64(decode_valid(*decoder, &words[1]));
  ASSERT_NE(b64, nullptr);
  EXPECT_EQ(b64->disassemble(), "s_sendmsg_rtn_b64 s[0:1], sendmsg(MSG_RTN_GET_DOORBELL)");
}

TEST(Rdna35FuzzDecodeTest, EnforcesOperandAndAddressSegmentLimits) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3_5);
  auto rdna3_decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3);
  ASSERT_NE(decoder, nullptr);
  ASSERT_NE(rdna3_decoder, nullptr);
  // gfx115x permits an SGPR for the wide DPP source 1. gfx110x requires a VGPR.
  const std::array<uint32_t, 3> scalar_dpp{0xd5030000, 0x000006fa, 0xff00e401};
  EXPECT_TRUE(decoder->decode_window(scalar_dpp).succeeded());
  EXPECT_TRUE(rdna3_decoder->decode_window(scalar_dpp).failed());

  for (uint32_t segment = 0; segment < 4; ++segment) {
    const std::array<uint32_t, 2> load{0xdc500000u | (segment << 16), 0x007c0000u};
    const std::array<uint32_t, 2> atomic{0xdcd40000u | (segment << 16), 0x007c0000u};
    EXPECT_EQ(decoder->decode_window(load).succeeded(), segment != 3);
    EXPECT_EQ(decoder->decode_window(atomic).succeeded(), segment == 0 || segment == 2);
  }

  // DIV_FMAS reserves one scalar broadcast for its implicit VCC pair.
  for (const auto &[first, second, legal] : {std::tuple{0xd6370000u, 0x040c0200u, false},
                                             {0xd6380000u, 0x04180400u, false},
                                             {0xd6370000u, 0x040e0400u, true},
                                             {0xd6380000u, 0x041a0800u, true},
                                             {0xd6370000u, 0x040c026au, false},
                                             {0xd6380000u, 0x0418046au, true}}) {
    const std::array words{first, second};
    EXPECT_EQ(decoder->decode_window(words).succeeded(), legal);
  }

  // V_FMA_F32: three distinct SGPRs exceed the broadcast limit. Reusing
  // s1 in the third position, an inline constant, and a VGPR all fit.
  for (uint32_t src2 : {3u, 1u, 129u, 259u}) {
    const std::array<uint32_t, 2> words{0xd6130000u, 1u | (2u << 9) | (src2 << 18)};
    EXPECT_EQ(decoder->decode_window(words).succeeded(), src2 != 3);
  }
}

TEST(Rdna35FuzzDecodeTest, PreservesRoundTripSignificantSyntax) {
  struct TestCase {
    std::array<uint32_t, 3> words;
    int size;
    const char *disassembly;
  };
  constexpr TestCase cases[] = {
      {{0x060004fau, 0xff60e401u, 0u},
       8,
       "v_add_f32_dpp v0, |v1|, -v2 quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xf"},
      {{0x7e0066fau, 0xff20e401u, 0u},
       8,
       "v_sqrt_f32_dpp v0, |v1| quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xf"},
      {{0x7FE0CD74u, 0u, 0u}, 4, "v_swap_b16 v112.h, v116.l"},
      {{0xCC217FEEu, 0xBBBB00ECu, 0u},
       8,
       "v_fma_mixlo_f16 v238, -|src_shared_limit|, |v128|, -|src_private_limit| "
       "op_sel:[1,1,1] op_sel_hi:[1,1,1]"},
      {{0xCC200000u, 0x00E1FF00u, 0u}, 12, "v_fma_mix_f32 v0, v0, lit(0x0), s56"},
      {{0xCC200000u, 0x040E04FAu, 0xFF010101u},
       12,
       "v_fma_mix_f32_e64_dpp v0, v1, v2, v3 row_shl:1 row_mask:0xf bank_mask:0xf"},
      {{0xD9BE8102u, 0x03BFA100u, 0u},
       8,
       "ds_storexchg_2addr_stride64_rtn_b64 v[3:6], v0, v[161:162], v[191:192] "
       "offset0:2 offset1:129 gds"},
      {{0xF0701200u, 0x00010000u, 0u},
       8,
       "image_sample_d v0, v[0:2], s[4:11], s[0:3] dmask:0x2 "
       "dim:SQ_RSRC_IMG_1D slc"},
      {{0xF0000100u, 0x00000000u, 0u}, 8, "image_load v0, v0, s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_1D"},
      {{0xF003F380u, 0x00600000u, 0u},
       8,
       "image_load v[0:1], v0, s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_1D unorm glc slc dlc "
       "r128 a16 tfe lwe d16"},
      {{0xF0340100u, 0u, 0u}, 8, "image_atomic_sub v0, v0, s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_1D"},
      {{0xF1107F01u, 0u, 0u},
       12,
       "image_sample_c_d_cl v[0:3], [v0, v0, v0, v0, v0], s[0:7], s[0:3] "
       "dmask:0xf dim:SQ_RSRC_IMG_1D glc slc dlc"},
      {{0xCC0F4205u, 0x5A00FAF0u, 0u}, 8, "v_pk_add_f16 v5, 0.5, m0 neg_lo:[0,1] neg_hi:[0,1]"},
      {{0xCC0E0005u, 0x11A8F87Fu, 0u},
       8,
       "v_pk_fma_f16 v5, exec_hi, null, vcc_lo op_sel_hi:[0,1,0]"},
      {{0xCC1A4105u, 0x3BF4D4FDu, 0u},
       8,
       "v_dot2_f32_bf16 v5, src_scc, vcc_lo, src_scc neg_lo:[1,0,0] "
       "neg_hi:[1,0,0]"},
  };
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3_5);
  ASSERT_NE(decoder, nullptr);

  for (const auto &test : cases) {
    SCOPED_TRACE(test.disassembly);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, test.words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->size(), test.size) << test.disassembly;
    EXPECT_EQ(inst->disassemble(), test.disassembly);
    for (int word = 0; word < test.size / 4; ++word) {
      EXPECT_EQ(inst->raw_encoding()[word], test.words[word]) << test.disassembly;
    }
  }
}

TEST(RdnaMimgDecodeTest, Gfx10OpcodeHighBitAndReservedFlatSegments) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (const auto &[word, name] : std::array<std::pair<uint32_t, const char *>, 2>{
             {{0xf0880101, "image_sample_d_g16"}, {0xf0880100, "image_sample_d"}}}) {
      const std::array<uint32_t, 2> words{word, 0x00000400};
      auto decoded = decoder->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      EXPECT_EQ(decoded.value()->mnemonic(), name);
    }
    for (const uint32_t word : {0xdc20c000u, 0xdd084000u}) {
      const std::array<uint32_t, 2> words{word, 0x007d0000};
      EXPECT_TRUE(decoder->decode_window(words).failed());
    }
    const std::array<uint32_t, 2> bvh{0xf1989f01, 0};
    auto decoded = decoder->decode_window(bvh);
    if (arch == rocjitsu::IsaFamily::Rdna1) {
      EXPECT_TRUE(decoded.failed());
    } else {
      ASSERT_TRUE(decoded.succeeded());
      EXPECT_EQ(decoded.value()->mnemonic(), "image_bvh_intersect_ray");
    }
    const std::array<uint32_t, 2> interp{0xd6000004, 0x02020240};
    decoded = decoder->decode_window(interp);
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value()->disassemble(), "v_interp_p1_f32_e64 v4, v1, attr0.y");
    const std::array<uint32_t, 2> relative{0xd5c30002, 0x02010101};
    decoded = decoder->decode_window(relative);
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value()->mnemonic(), "v_movrels_b32");
  }
}

TEST(DecoderSmokeTest, InterpP2F16SelectsCoefficientAndDestinationHalvesIndependently) {
  for (const auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (bool coefficient_high : {false, true}) {
      for (bool destination_high : {false, true}) {
        const uint32_t opcode = arch == rocjitsu::IsaFamily::Cdna1 ? 0xd2770005u : 0xd75a0005u;
        const std::array<uint32_t, 2> words{opcode | (uint32_t(destination_high) << 14),
                                            0x440e0400u | (uint32_t(coefficient_high) << 8)};
        auto decoded = decoder->decode_window(words);
        ASSERT_TRUE(decoded.succeeded());
        const auto &inst = *decoded.value();
        std::string expected = "v_interp_p2_f16 v5, -v2, attr0.x, v3";
        if (coefficient_high) {
          expected += " high";
        }
        if (destination_high) {
          expected += " op_sel:[0,0,0,1]";
        }
        EXPECT_EQ(inst.disassemble(), expected);
        ASSERT_EQ(inst.num_dst_operands(), 1u);
        EXPECT_EQ(inst.dst_operand(0)->register_byte_mask(), destination_high ? 0xc : 0x3);
        EXPECT_TRUE(inst.dst_operand(0)->preserve_unwritten_bytes());
      }
    }
  }
}

TEST(RdnaMimgDecodeTest, NsaStorePreservesExtensionAndNextInstruction) {
  // RADV's image clear shader uses three nonconsecutive address registers.
  // Both GFX11 families encode them with one additional instruction DWORD.
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    std::array<uint32_t, 4> words{0xf0180f95, 0x00040402, 0x00000803, S_NOP};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->size(), 12);
    EXPECT_EQ(inst->mnemonic(), "image_store");
    words[2] = 0;
    EXPECT_EQ(inst->raw_encoding()[2], 0x803u);
    std::unique_ptr<Instruction> next(decode_valid(*decoder, words.data() + inst->size() / 4));
    ASSERT_NE(next, nullptr);
    EXPECT_EQ(next->mnemonic(), "s_nop");
    words[0] &= ~1u;
    inst.reset(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->size(), 8);
  }
}

TEST(RdnaMimgDecodeTest, Gfx10NsaDecodesCompleteAndRejectsTruncatedWindows) {
  for (const rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    std::unique_ptr<Decoder> decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    EXPECT_EQ(decoder->max_instruction_words(), 5u);
    for (const uint8_t nsa : std::array<uint8_t, 2>{2, 3}) {
      SCOPED_TRACE(testing::Message() << arch << ':' << nsa);
      const std::array<uint32_t, 2> base =
          arch == rocjitsu::IsaFamily::Rdna1
              ? rdna1::build_mimg(rdna1::kImageSampleDMimg, {.nsa = nsa, .dmask = 1})
              : rdna2::build_mimg(rdna2::kImageSampleDMimg, {.nsa = nsa, .dmask = 1});
      const std::array<uint32_t, 5> words{base[0], base[1], 0x04030201, 0x08070605, 0x0c0b0a09};
      const auto encoding = std::span(words).first(2 + nsa);
      DecodeResult decoded = decoder->decode_window(encoding);
      ASSERT_TRUE(decoded.succeeded());
      ASSERT_EQ(decoded.value()->size(), encoding.size_bytes());
      EXPECT_EQ(decoded.value()->mnemonic(), "image_sample_d");
      EXPECT_TRUE(std::ranges::equal(encoding,
                                     std::span(decoded.value()->raw_encoding(), encoding.size())));
      // Allocate exactly the short window so ASan also detects reads beyond it.
      for (size_t length = 1; length < encoding.size(); ++length) {
        const std::vector<uint32_t> truncated(encoding.begin(), encoding.begin() + length);
        EXPECT_TRUE(decoder->decode_window(truncated).failed()) << length;
      }
    }
  }
}

TEST(RdnaMimgDecodeTest, Gfx10R128SpellsEightResourceRegistersAndReadsFour) {
  struct Case {
    std::array<uint32_t, 2> words;
    const char *assembly;
  };
  // LLVM round-trips both encodings on gfx1010 and gfx1030.
  constexpr Case cases[] = {
      {{0xf0008100, 0x00020100}, "image_load v1, v0, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_1D r128"},
      {{0xf0808108, 0x00820100},
       "image_sample v1, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D r128"},
  };
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (const auto &test : cases) {
      SCOPED_TRACE(testing::Message() << arch << " " << test.assembly);
      auto decoded = decoder->decode_window(test.words);
      ASSERT_TRUE(decoded.succeeded());
      const auto &inst = *decoded.value();
      EXPECT_EQ(inst.disassemble(), test.assembly);
      ASSERT_GE(inst.num_src_operands(), 2);
      EXPECT_EQ(inst.src_operand(1)->size_bits(), 128);
      InstDefUse def_use(inst, 64);
      EXPECT_TRUE(def_use.uses.contains({RegClass::SGPR, 8, 4}));
      EXPECT_FALSE(def_use.uses.contains({RegClass::SGPR, 12, 1}));
    }
  }
}

TEST(RdnaMimgDecodeTest, BvhWidthsAndDependenciesIgnoreDimSizing) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (const bool bvh64 : {false, true}) {
      for (const bool a16 : {false, true}) {
        for (const bool nsa : {false, true}) {
          SCOPED_TRACE(testing::Message() << "bvh64=" << bvh64 << " a16=" << a16 << " nsa=" << nsa);
          const uint8_t vaddr_words = bvh64 ? (a16 ? 9 : 12) : (a16 ? 8 : 11);
          // Canonical NSA groups that collectively name the same contiguous
          // v[9:9+vaddr_words-1] control used by the non-NSA form.
          const uint32_t nsa_word =
              bvh64 ? (a16 ? 0x000f0c0b : 0x120f0c0b) : (a16 ? 0x000e0b0a : 0x110e0b0a);
          const test::Gfx11MimgEncoding mimg{
              .nsa = nsa, .a16 = a16, .vaddr = 9, .vdata = 4, .srsrc = 1, .nsa_word = nsa_word};
          util::StringDiagnostic error;
          auto decoded = [&]() -> DecodeResult {
            if (arch == rocjitsu::IsaFamily::Rdna3) {
              return test::decode_gfx11_mimg<rdna3::MimgBuilderFields>(
                  *decoder, rdna3::build_mimg,
                  bvh64 ? rdna3::kImageBvh64IntersectRayMimg : rdna3::kImageBvhIntersectRayMimg,
                  mimg, error.emitter());
            }
            return test::decode_gfx11_mimg<rdna3_5::MimgBuilderFields>(
                *decoder, rdna3_5::build_mimg,
                bvh64 ? rdna3_5::kImageBvh64IntersectRayMimg : rdna3_5::kImageBvhIntersectRayMimg,
                mimg, error.emitter());
          }();
          ASSERT_TRUE(decoded.succeeded()) << error.message();
          std::unique_ptr<Instruction> inst = std::move(decoded).value();
          ASSERT_NE(inst, nullptr);
          EXPECT_EQ(inst->size(), nsa ? 12 : 8);
          ASSERT_EQ(inst->num_src_operands(), 2);
          EXPECT_EQ(inst->src_operand(0)->size_bits(), vaddr_words * 32);

          InstDefUse def_use(*inst, 64);
          EXPECT_TRUE(def_use.uses.contains({RegClass::VGPR, 9, vaddr_words}));
          EXPECT_FALSE(
              def_use.uses.contains({RegClass::VGPR, static_cast<uint16_t>(9 + vaddr_words), 1}));
        }
      }
    }
  }
}

TEST(Rdna35MimgDecodeTest, PartialNsaUsesOneExtensionDword) {
  struct TestCase {
    std::array<uint32_t, 6> words;
    const char *disassembly;
  };
  constexpr TestCase cases[] = {
      {{{0xF0700F05u, 0x00000020u, 0x24232221u, S_NOP, 0u, 0u}},
       "image_sample_d v[0:3], [v32, v33, v34, v35, v[36:37]], s[0:7], s[0:3] "
       "dmask:0xf dim:SQ_RSRC_IMG_2D"},
      {{{0xF0700F09u, 0x00000020u, 0x24232221u, S_NOP, 0u, 0u}},
       "image_sample_d v[0:3], [v32, v33, v34, v35, v[36:40]], s[0:7], s[0:3] "
       "dmask:0xf dim:SQ_RSRC_IMG_3D"},
      {{{0xF1280F09u, 0x00000020u, 0x24232221u, S_NOP, 0u, 0u}},
       "image_sample_c_d_cl_o v[0:3], [v32, v33, v34, v35, v[36:43]], s[0:7], "
       "s[0:3] dmask:0xf dim:SQ_RSRC_IMG_3D"},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3_5);
  ASSERT_NE(decoder, nullptr);
  for (const auto &test : cases) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, test.words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->size(), 12);
    EXPECT_EQ(inst->disassemble(), test.disassembly);
    for (int word = 0; word < 3; ++word) {
      EXPECT_EQ(inst->raw_encoding()[word], test.words[word]);
    }

    std::unique_ptr<Instruction> next(decode_valid(*decoder, test.words.data() + 3));
    ASSERT_NE(next, nullptr);
    EXPECT_EQ(next->size(), 4);
    EXPECT_EQ(next->mnemonic(), "s_nop");
    EXPECT_EQ(next->raw_encoding()[0], S_NOP);
  }
}

TEST(Rdna35MimgDecodeTest, FixedFormWidthsDriveDefUse) {
  struct TestCase {
    std::array<uint32_t, 2> words;
    const char *disassembly;
    uint16_t vdata_base;
    uint16_t vaddr_base;
    uint8_t vaddr_words;
    uint16_t srsrc_base;
    uint8_t srsrc_words;
  };
  constexpr TestCase cases[] = {
      {{{0xF0600118u, 0x00020105u}},
       "image_msaa_load v[1:4], v[5:7], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_MSAA",
       1,
       5,
       3,
       8,
       8},
      {{{0xF0648F80u, 0x00010409u}},
       "image_bvh_intersect_ray v[4:7], v[9:19], s[4:7]",
       4,
       9,
       11,
       4,
       4},
      {{{0xF0658F80u, 0x00010409u}},
       "image_bvh_intersect_ray v[4:7], v[9:16], s[4:7] a16",
       4,
       9,
       8,
       4,
       4},
      {{{0xF0688F80u, 0x00010409u}},
       "image_bvh64_intersect_ray v[4:7], v[9:20], s[4:7]",
       4,
       9,
       12,
       4,
       4},
      {{{0xF0698F80u, 0x00010409u}},
       "image_bvh64_intersect_ray v[4:7], v[9:17], s[4:7] a16",
       4,
       9,
       9,
       4,
       4},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3_5);
  ASSERT_NE(decoder, nullptr);
  for (const auto &test : cases) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, test.words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->disassemble(), test.disassembly);
    ASSERT_EQ(inst->num_dst_operands(), 1);
    ASSERT_EQ(inst->num_src_operands(), 2);
    EXPECT_EQ(inst->dst_operand(0)->size_bits(), 128);
    EXPECT_EQ(inst->src_operand(0)->size_bits(), test.vaddr_words * 32);

    InstDefUse def_use(*inst, 64);
    EXPECT_TRUE(def_use.defs.contains({RegClass::VGPR, test.vdata_base, 4}));
    EXPECT_TRUE(def_use.uses.contains({RegClass::VGPR, test.vaddr_base, test.vaddr_words}));
    EXPECT_TRUE(def_use.uses.contains({RegClass::SGPR, test.srsrc_base, test.srsrc_words}));
  }
}

TEST(Rdna35MimgDecodeTest, FixedFormNsaUsesCanonicalGroups) {
  struct TestCase {
    std::array<uint32_t, 3> words;
    int vaddr_words;
    const char *disassembly;
  };
  constexpr TestCase cases[] = {
      {{{0xF060011Du, 0x000A0ACCu, 0x00130E0Bu}},
       4,
       "image_msaa_load v[10:13], [v204, v11, v14, v19], s[40:47] dmask:0x1 "
       "dim:SQ_RSRC_IMG_2D_MSAA_ARRAY"},
      {{{0xF0648F81u, 0x00032732u, 0x2F28142Eu}},
       11,
       "image_bvh_intersect_ray v[39:42], [v50, v46, v[20:22], v[40:42], "
       "v[47:49]], s[12:15]"},
      {{{0xF0658F81u, 0x00032732u, 0x0028142Eu}},
       8,
       "image_bvh_intersect_ray v[39:42], [v50, v46, v[20:22], v[40:42]], "
       "s[12:15] a16"},
      {{{0xF0688F81u, 0x00032732u, 0x2F28142Eu}},
       12,
       "image_bvh64_intersect_ray v[39:42], [v[50:51], v46, v[20:22], v[40:42], "
       "v[47:49]], s[12:15]"},
      {{{0xF0698F81u, 0x00032732u, 0x0028142Eu}},
       9,
       "image_bvh64_intersect_ray v[39:42], [v[50:51], v46, v[20:22], v[40:42]], "
       "s[12:15] a16"},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3_5);
  ASSERT_NE(decoder, nullptr);
  for (const auto &test : cases) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, test.words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->size(), 12);
    EXPECT_EQ(inst->dst_operand(0)->size_bits(), 128);
    EXPECT_EQ(inst->src_operand(0)->size_bits(), test.vaddr_words * 32);
    EXPECT_EQ(inst->disassemble(), test.disassembly);
  }
}

TEST(FieldlessOperandDecodeTest, SaveexecExposesInertExecAndSccOperands) {
  const uint32_t words[] = {
      0xBE802000u, // s_and_saveexec_b64 s[0:1], s[0:1]
      0x00000000u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);

  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  ASSERT_EQ(inst->mnemonic(), "s_and_saveexec_b64");
  ASSERT_EQ(inst->num_dst_operands(), 3);
  ASSERT_EQ(inst->num_src_operands(), 2);

  const Operand *sdst = inst->dst_operand(0);
  ASSERT_NE(sdst, nullptr);
  EXPECT_FALSE(sdst->is_fieldless());
  EXPECT_TRUE(sdst->to_register_ref().has_value());

  auto expect_inert_fieldless_operand = [](const Operand *op, int size_bits, int encoding_value) {
    ASSERT_NE(op, nullptr);
    EXPECT_TRUE(op->is_fieldless());
    EXPECT_EQ(op->size_bits(), size_bits);
    EXPECT_EQ(op->encoding_value(), encoding_value);
    EXPECT_FALSE(op->to_register_ref().has_value());
    // Inertness must span the register and bulk classification surface too, not
    // just def-use (to_register_ref): a fieldless operand must not inherit
    // VGPR behavior from its operand type by accident. The capability
    // flags applied at construction (apply_fieldless_caps) drive this.
    EXPECT_FALSE(op->is_vgpr());
    EXPECT_FALSE(op->supports_bulk_access());
    EXPECT_FALSE(op->reads_value());
    EXPECT_FALSE(op->is_writable());
  };

  expect_inert_fieldless_operand(inst->dst_operand(1), 64, 126); // EXEC write.
  expect_inert_fieldless_operand(inst->dst_operand(2), 1, 253);  // SCC write.
  expect_inert_fieldless_operand(inst->src_operand(1), 64, 126); // EXEC read.

  // The fieldless special operands are inert for ordinary register and bulk access
  // (asserted above), but each still reports its architectural special register
  // through to_special_reg_class() -- the special-effect counterpart of
  // to_register_ref(). The ordinary sdst carries no special class.
  EXPECT_EQ(sdst->to_special_reg_class(), std::nullopt);
  EXPECT_EQ(inst->dst_operand(1)->to_special_reg_class(), RegClass::EXEC);
  EXPECT_EQ(inst->dst_operand(2)->to_special_reg_class(), RegClass::SCC);
  EXPECT_EQ(inst->src_operand(1)->to_special_reg_class(), RegClass::EXEC);

  EXPECT_EQ(inst->disassemble(), "s_and_saveexec_b64 s[0:1], s[0:1]");
}

// A fieldless operand must not retain register and bulk behavior from its operand
// type by accident. Placeholder/metadata operands (the image `vaddr`, generated
// as OPR_VGPR with canonical value 0) must be inert across every register and bulk
// API -- is_vgpr()/supports_bulk_access()/to_register_ref(), the read/write accessors,
// and the bulk lane paths -- while value-bearing fieldless operands stay live.
TEST(FieldlessOperandDecodeTest, PlaceholderVaddrInertButSimm32StaysValueBearing) {
  ScopedIsaExecutionBackend execution_backend_scope{&rdna4::execution_backend()};

  // Control: a real (field-bearing) VGPR classifies and reads as a register,
  // and is a normal readable/writable operand.
  rdna4::Operand v0(128, rdna4::OperandType::OPR_VGPR, 0);
  EXPECT_TRUE(v0.is_vgpr());
  EXPECT_TRUE(v0.supports_bulk_access());
  EXPECT_TRUE(v0.to_register_ref().has_value());
  EXPECT_TRUE(v0.reads_value());
  EXPECT_TRUE(v0.is_writable());

  // Placeholder: the fieldless image address must be inert everywhere -- it is
  // not a decoded v0, and gfx12 NSA addressing a single Operand can't express.
  // The inert capability triple is what the generator emits for it.
  rdna4::Operand vaddr(128, rdna4::OperandType::OPR_VGPR, 0);
  vaddr.apply_fieldless_caps(/*reads_value=*/false, /*writable=*/false, /*is_vgpr=*/false);
  EXPECT_TRUE(vaddr.is_fieldless());
  EXPECT_FALSE(vaddr.is_vgpr());
  EXPECT_FALSE(vaddr.supports_bulk_access());
  EXPECT_FALSE(vaddr.to_register_ref().has_value());
  EXPECT_FALSE(vaddr.reads_value());
  EXPECT_FALSE(vaddr.is_writable());

  // Value-bearing literal: a fieldless inline literal is suppressed from
  // disasm/def-use (to_register_ref) and is not a write target, but it still
  // carries a value, so it stays readable and readable in bulk (immediate
  // broadcast). Note, this is what keeps FMA-K / S_SETREG_IMM32_B32 literals
  // live.
  rdna4::Operand simm(32, rdna4::OperandType::OPR_SIMM32, 0x1234);
  simm.apply_fieldless_caps(/*reads_value=*/true, /*writable=*/false, /*is_vgpr=*/false);
  EXPECT_TRUE(simm.is_fieldless());
  EXPECT_FALSE(simm.is_vgpr());
  EXPECT_TRUE(simm.supports_bulk_access());
  EXPECT_FALSE(simm.to_register_ref().has_value());
  EXPECT_TRUE(simm.reads_value());
  EXPECT_FALSE(simm.is_writable());

  // The same inertness must hold across the read/write and bulk lane paths:
  // a fieldless placeholder must not read or clobber a real register, while a
  // value-bearing fieldless literal must still read its value.
  amdgpu::GpuMemory gpu_mem("fieldless_io_mem");
  amdgpu::L2Cache l2("fieldless_io_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("fieldless_io", cfg, &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0xFFFFFFFFULL);

  const uint32_t vb = wf->vgpr_alloc().base;
  constexpr uint32_t kSeed = 0xC0FFEE00u;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vb + 0, lane, kSeed);
  }

  // Fieldless placeholder at encoding 0 (would resolve to v0 if not inert).
  rdna4::Operand vaddr32(32, rdna4::OperandType::OPR_VGPR, 0);
  vaddr32.apply_fieldless_caps(/*reads_value=*/false, /*writable=*/false, /*is_vgpr=*/false);

  // Value access now goes through the observed RegisterAccess facade (#8417);
  // the operand's own read/write hooks are private backend API.
  // Guarded reads return 0 (read_chunk fills 0, not a broadcast).
  EXPECT_EQ(amdgpu::RegisterAccess(*wf).read_scalar(vaddr32), 0u);
  EXPECT_EQ(amdgpu::RegisterAccess(*wf).read_lane(vaddr32, 0), 0u);
  std::array<uint32_t, 4> chunk{0x11u, 0x22u, 0x33u, 0x44u};
  amdgpu::RegisterAccess(*wf).read_chunk(vaddr32, 0, static_cast<uint32_t>(chunk.size()),
                                         chunk.data());
  for (uint32_t v : chunk) {
    EXPECT_EQ(v, 0u);
  }

  // Writes / chunk-writes leave the seeded register untouched.
  amdgpu::RegisterAccess(*wf).write_scalar(vaddr32, 0xBADBAD00u);
  amdgpu::RegisterAccess(*wf).write_lane(vaddr32, 0, 0xBADBAD01u);
  const std::array<uint32_t, 4> wvals{1u, 2u, 3u, 4u};
  amdgpu::RegisterAccess(*wf).write_chunk(vaddr32, 0, static_cast<uint32_t>(wvals.size()),
                                          wvals.data(), 0xFull);
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    EXPECT_EQ(cu->read_vgpr(vb + 0, lane), kSeed) << "lane " << lane;
  }

  // Control: an identical but field-bearing v0 DOES write, proving the guard
  // (not the fixture) is what makes the placeholder inert.
  rdna4::Operand real_v0(32, rdna4::OperandType::OPR_VGPR, 0);
  amdgpu::RegisterAccess(*wf).write_lane(real_v0, 0, 0x1234u);
  EXPECT_EQ(cu->read_vgpr(vb + 0, 0), 0x1234u);

  // Value-bearing fieldless literal still reads its carried value.
  EXPECT_EQ(amdgpu::RegisterAccess(*wf).read_scalar(simm), 0x1234u);
  EXPECT_EQ(amdgpu::RegisterAccess(*wf).read_lane(simm, 0), 0x1234u);
  // ...and its bulk lane path broadcasts the literal to every lane (the mirror
  // of the placeholder's zero-fill check above): a value-bearing fieldless
  // operand must stay live across the chunk path, not just read_scalar.
  std::array<uint32_t, 4> simm_chunk{0u, 0u, 0u, 0u};
  amdgpu::RegisterAccess(*wf).read_chunk(simm, 0, static_cast<uint32_t>(simm_chunk.size()),
                                         simm_chunk.data());
  for (uint32_t v : simm_chunk) {
    EXPECT_EQ(v, 0x1234u);
  }
}

std::unique_ptr<Instruction> decode_one(rocjitsu::IsaFamily arch,
                                        const std::array<uint32_t, 4> &words) {
  auto decoder = Decoder::create(arch);
  return std::unique_ptr<Instruction>(decoder ? decode_valid(*decoder, words.data()) : nullptr);
}

// A VALU destination an RDNA decoder reports as an SGPR pair is a lane mask.
// Those destinations are VOP3 and VOP3SD operands, so this decodes every VOP3
// opcode with zero register fields.
TEST(WaveMaskOperandDecodeTest, RdnaVop3SgprPairDestinationsAreWaveMasks) {
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(static_cast<int>(arch));
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    bool reached_compare = false;
    bool reached_carry_out = false;
    for (uint32_t opcode = 0; opcode < 1024; ++opcode) {
      // GFX10+ VOP3: encoding 53 in [31:26], opcode in [25:16].
      const std::array<uint32_t, 4> words{(53u << 26) | (opcode << 16)};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
      if (inst == nullptr) {
        continue;
      }
      for (int i = 0; i < inst->num_dst_operands(); ++i) {
        const Operand *op = inst->dst_operand(i);
        const std::optional<RegisterRef> ref = op != nullptr ? op->to_register_ref() : std::nullopt;
        if (!ref || ref->cls != RegClass::SGPR || ref->width < 2) {
          continue;
        }
        reached_compare |= inst->mnemonic() == "v_cmp_eq_u32";
        reached_carry_out |= inst->mnemonic() == "v_add_co_u32";
        EXPECT_TRUE(op->is_wave_mask())
            << inst->mnemonic() << " destination " << i << " is an unmarked SGPR pair";
      }
    }
    EXPECT_TRUE(reached_compare) << "the sweep never reached a VOP3 compare";
    EXPECT_TRUE(reached_carry_out) << "the sweep never reached a VOP3SD carry-out";
  }
}

// RDNA1/2 VOPC SDWA with sd=1 writes its compare result to an encoded SGPR pair,
// which the constructor marks. With sd=0 the destination stays VCC (EXEC for
// v_cmpx) and unmarked. v_cmpx has no SDWA sdst field, so only v_cmp checks
// sd=1.
TEST(WaveMaskOperandDecodeTest, Rdna1And2SdwaCompareDestinationFollowsSd) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (const bool sd : {false, true}) {
      SCOPED_TRACE(testing::Message() << static_cast<int>(arch) << " sd=" << sd);
      size_t checked = 0;
      for (uint32_t opcode = 0; opcode < 256; ++opcode) {
        // VOPC: encoding 0x3E in [31:25], opcode in [24:17], vsrc1 v2, src0 249
        // (SDWA). The SDWA dword: src0 v1, sdst s2 in [14:8], sd in [15], and
        // dword selects.
        const std::array<uint32_t, 4> words{(0x3Eu << 25) | (opcode << 17) | (2u << 9) | 249u,
                                            0x06060001u | (sd ? (1u << 15) | (2u << 8) : 0u)};
        std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
        if (inst == nullptr || !inst->mnemonic().ends_with("_sdwa")) {
          continue;
        }
        const bool cmpx = inst->mnemonic().starts_with("v_cmpx_");
        if (sd && cmpx) {
          continue;
        }
        ++checked;
        const Operand *dst = inst->dst_operand(0);
        ASSERT_NE(dst, nullptr) << inst->mnemonic();
        if (sd) {
          EXPECT_EQ(dst->to_register_ref(), (RegisterRef{RegClass::SGPR, 2, 2}))
              << inst->mnemonic();
          EXPECT_TRUE(dst->is_wave_mask()) << inst->mnemonic();
        } else {
          EXPECT_EQ(dst->to_special_reg_class(), cmpx ? RegClass::EXEC : RegClass::VCC)
              << inst->mnemonic();
          EXPECT_FALSE(dst->is_wave_mask()) << inst->mnemonic();
        }
      }
      EXPECT_GT(checked, 0u);
    }
  }
}

// gfx1250 declares a VOP3 compare destination at one SGPR, so its width does
// not show that it is a lane mask.
TEST(WaveMaskOperandDecodeTest, Gfx1250Vop3CompareDestinationIsWaveMask) {
  // v_cmp_eq_u32_e64 s53, 32, v4.
  std::unique_ptr<Instruction> inst =
      decode_one(rocjitsu::IsaFamily::Cdna5, {0xD44A0035u, 0x020208A0u});
  ASSERT_NE(inst, nullptr);
  ASSERT_EQ(inst->mnemonic(), "v_cmp_eq_u32");
  EXPECT_TRUE(inst->dst_operand(0)->is_wave_mask());
  EXPECT_FALSE(inst->src_operand(0)->is_wave_mask());
  EXPECT_FALSE(inst->src_operand(1)->is_wave_mask());
}

// The gfx1250 VOPD3 decoder declares a v_dual_cndmask_b32 selector, in either
// slot, as one SGPR, the Wave32 lane-mask width. Only that selector is marked,
// not the other slot's src2.
TEST(WaveMaskOperandDecodeTest, Gfx1250VopdCndmaskSelectorIsWaveMask) {
  constexpr uint32_t kCndmask = 9;
  constexpr uint32_t kFmac = 0;
  for (const bool x_slot : {true, false}) {
    SCOPED_TRACE(x_slot ? "X slot" : "Y slot");
    // The selector is s8. The v_dual_fmac_f32 src2 is v12 (X) or v14 (Y).
    const uint32_t opx = x_slot ? kCndmask : kFmac;
    const uint32_t opy = x_slot ? kFmac : kCndmask;
    std::unique_ptr<Instruction> inst =
        decode_one(rocjitsu::IsaFamily::Cdna5,
                   {0xcf000000u | (opx << 18) | (opy << 12) | 256u,
                    258u | (4u << 16) | ((x_slot ? 8u : 12u) << 24),
                    16u | (6u << 8) | ((x_slot ? 14u : 8u) << 16) | (18u << 24), 0u});
    ASSERT_NE(inst, nullptr);
    ASSERT_NE(inst->mnemonic().find("v_dual_cndmask_b32"), std::string_view::npos)
        << inst->mnemonic();
    int marked = 0;
    for (int i = 0; i < inst->num_src_operands(); ++i) {
      const Operand *op = inst->src_operand(i);
      if (op == nullptr || !op->is_wave_mask()) {
        continue;
      }
      ++marked;
      const std::optional<RegisterRef> ref = op->to_register_ref();
      ASSERT_TRUE(ref.has_value());
      EXPECT_EQ(*ref, (RegisterRef{RegClass::SGPR, 8, 1}));
    }
    EXPECT_EQ(marked, 1);
  }
}

// Only an encoded lane mask is marked. A fieldless VCC stays unmarked although
// the MR ISA gives it the same FMT_NUM_M64 format.
TEST(WaveMaskOperandDecodeTest, Rdna4MarksOnlyEncodedLaneMasks) {
  // v_cndmask_b32_e64 v0, v1, v2, s8.
  std::unique_ptr<Instruction> vop3 =
      decode_one(rocjitsu::IsaFamily::Rdna4, {0xd5010000u, 0x00220501u});
  ASSERT_NE(vop3, nullptr);
  ASSERT_EQ(vop3->mnemonic(), "v_cndmask_b32");
  EXPECT_FALSE(vop3->dst_operand(0)->is_wave_mask());
  EXPECT_FALSE(vop3->src_operand(0)->is_wave_mask());
  EXPECT_FALSE(vop3->src_operand(1)->is_wave_mask());
  EXPECT_EQ(vop3->src_operand(2)->to_register_ref(), (RegisterRef{RegClass::SGPR, 8, 2}));
  EXPECT_TRUE(vop3->src_operand(2)->is_wave_mask());

  // v_cmp_eq_u32_e32 vcc_lo, v1, v2 and v_cndmask_b32_e32 v0, v1, v2, vcc_lo.
  for (uint32_t word : {0x7c940501u, 0x02000501u}) {
    SCOPED_TRACE(testing::Message() << std::hex << word);
    std::unique_ptr<Instruction> inst = decode_one(rocjitsu::IsaFamily::Rdna4, {word});
    ASSERT_NE(inst, nullptr);
    int fieldless_vcc = 0;
    auto expect_unmarked = [&](const Operand *op) {
      if (op == nullptr || !op->is_fieldless() || op->to_special_reg_class() != RegClass::VCC) {
        return;
      }
      ++fieldless_vcc;
      EXPECT_FALSE(op->is_wave_mask());
    };
    for (int i = 0; i < inst->num_dst_operands(); ++i) {
      expect_unmarked(inst->dst_operand(i));
    }
    for (int i = 0; i < inst->num_src_operands(); ++i) {
      expect_unmarked(inst->src_operand(i));
    }
    EXPECT_EQ(fieldless_vcc, 1);
  }
}

TEST(Rdna4WaitcntDecodeSmokeTest, FormatsCompatWaitcntWithGfx11Layout) {
  constexpr uint32_t s_waitcnt_vmcnt1 = make_sopp(/*op=*/9, /*simm16=*/1u << 10);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);

  std::unique_ptr<Instruction> inst(decode_valid(*decoder, &s_waitcnt_vmcnt1));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "s_waitcnt");
  EXPECT_EQ(inst->disassemble(), "s_waitcnt vmcnt(1) expcnt(0) lgkmcnt(0)");
}

TEST(CdnaF16DeclaredLiteralDecodeTest, MasksExtensionToDeclaredOperandWidth) {
  struct Case {
    rocjitsu::IsaFamily arch;
    uint32_t opcode;
    const char *mnemonic;
  };
  constexpr Case cases[] = {
      {rocjitsu::IsaFamily::Cdna1, 36, "v_madmk_f16_e32"},
      {rocjitsu::IsaFamily::Cdna1, 37, "v_madak_f16_e32"},
      {rocjitsu::IsaFamily::Cdna2, 36, "v_madmk_f16_e32"},
      {rocjitsu::IsaFamily::Cdna2, 37, "v_madak_f16_e32"},
      {rocjitsu::IsaFamily::Cdna3, 36, "v_madmk_f16_e32"},
      {rocjitsu::IsaFamily::Cdna3, 37, "v_madak_f16_e32"},
  };

  for (const auto &tc : cases) {
    const uint32_t words[] = {
        make_vop2(tc.opcode, /*vdst=*/0, /*vsrc1=*/0, /*src0=*/256),
        0xDEAD3E00u,
    };
    auto decoder = Decoder::create(tc.arch);
    ASSERT_NE(decoder, nullptr);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->mnemonic(), tc.mnemonic);

    bool found_literal = false;
    for (uint8_t i = 0; i < inst->num_src_operands(); ++i) {
      const Operand *src = inst->src_operand(i);
      ASSERT_NE(src, nullptr);
      if (src->name() != "0x3e00") {
        continue;
      }
      found_literal = true;
      EXPECT_EQ(static_cast<uint32_t>(src->encoding_value()), 0x3E00u);
    }
    EXPECT_TRUE(found_literal) << tc.mnemonic;
    EXPECT_NE(inst->disassemble().find("0x3e00"), std::string::npos);
    EXPECT_EQ(inst->disassemble().find("0x-"), std::string::npos);
  }
}

TEST(LiteralDisassemblyTest, Simm32HexUsesUnsignedEncodingBits) {
  rdna4::Operand literal(32, rdna4::OperandType::OPR_SIMM32, static_cast<int>(0x80000000u));
  EXPECT_EQ(literal.name(), "0x80000000");
}

TEST(Rdna3Vop3LiteralDecodeTest, TrigPreopF64ClassifiesMixedWidthLiteralsPerOperand) {
  ScopedIsaExecutionBackend execution_backend_scope{&rdna3::execution_backend()};
  constexpr uint32_t literal = 0xaf123456u;

  amdgpu::GpuMemory gpu_mem("f64_literal_mem");
  amdgpu::L2Cache l2("f64_literal_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("f64_literal", cfg, &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  amdgpu::RegisterAccess regs(*wf);

  rdna3::Vop3InstLiteralMachineInst raw{};
  raw.vdst = 0;
  raw.src0 = 255;
  raw.src1 = 255;
  raw.simm32 = literal;

  rdna3::VTrigPreopF64Vop3 inst(reinterpret_cast<const rdna3::MachineInst *>(&raw));

  ASSERT_EQ(inst.num_src_operands(), 2);
  const Operand *src0 = inst.src_operand(0);
  const Operand *src1 = inst.src_operand(1);
  ASSERT_NE(src0, nullptr);
  ASSERT_NE(src1, nullptr);

  EXPECT_EQ(src0->size_bits(), 64);
  EXPECT_EQ(static_cast<uint32_t>(src0->encoding_value()), literal);
  EXPECT_FALSE(src0->literal64_value().has_value());
  EXPECT_EQ(regs.read_lane64(*src0, 0), 0xaf12345600000000ULL);

  EXPECT_EQ(src1->size_bits(), 32);
  EXPECT_FALSE(src1->literal64_value().has_value());
  EXPECT_EQ(static_cast<uint32_t>(src1->encoding_value()), literal);
}

TEST(Rdna4LiteralOperandTest, SignedI64SignExtendsWithoutClaimingLiteral64Encoding) {
  ScopedIsaExecutionBackend execution_backend_scope{&rdna4::execution_backend()};
  amdgpu::GpuMemory gpu_mem("signed_i64_literal_mem");
  amdgpu::L2Cache l2("signed_i64_literal_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("signed_i64_literal", cfg, &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);

  amdgpu::RegisterAccess regs(*wf);

  struct LiteralCase {
    uint32_t encoded;
    uint64_t signed_value;
  };
  constexpr std::array cases{
      LiteralCase{0x7fffffffu, 0x000000007fffffffULL},
      LiteralCase{0x80000000u, 0xffffffff80000000ULL},
      LiteralCase{0xffffffffu, 0xffffffffffffffffULL},
  };

  for (const auto &[literal, signed_value] : cases) {
    SCOPED_TRACE(::testing::Message() << "literal=" << literal);

    rdna4::Vop3InstLiteralMachineInst raw{};
    raw.vdst = 0;
    raw.src0 = 255;
    raw.src1 = 256;
    raw.simm32 = literal;

    rdna4::VCmpLtI64Vop3 signed_inst(reinterpret_cast<const rdna4::MachineInst *>(&raw));
    rdna4::VCmpLtU64Vop3 unsigned_inst(reinterpret_cast<const rdna4::MachineInst *>(&raw));

    const Operand *signed_src0 = signed_inst.src_operand(0);
    const Operand *unsigned_src0 = unsigned_inst.src_operand(0);
    ASSERT_NE(signed_src0, nullptr);
    ASSERT_NE(unsigned_src0, nullptr);

    EXPECT_EQ(signed_src0->name(), std::format("0x{:x}", literal));
    EXPECT_EQ(static_cast<uint32_t>(signed_src0->encoding_value()), literal);
    EXPECT_FALSE(signed_src0->literal64_value().has_value());
    EXPECT_EQ(regs.read_lane64(*signed_src0, 0), signed_value);

    EXPECT_EQ(static_cast<uint32_t>(unsigned_src0->encoding_value()), literal);
    EXPECT_FALSE(unsigned_src0->literal64_value().has_value());
    EXPECT_EQ(regs.read_lane64(*unsigned_src0, 0), static_cast<uint64_t>(literal));

    raw.src0 = 256;
    raw.src1 = 255;
    rdna4::VCmpLtI64Vop3 signed_src1_inst(reinterpret_cast<const rdna4::MachineInst *>(&raw));
    const Operand *signed_src1 = signed_src1_inst.src_operand(1);
    ASSERT_NE(signed_src1, nullptr);
    EXPECT_FALSE(signed_src1->literal64_value().has_value());
    EXPECT_EQ(regs.read_lane64(*signed_src1, 0), signed_value);

    rdna4::Sop2InstLiteralMachineInst scalar_raw{};
    scalar_raw.ssrc0 = 255;
    scalar_raw.ssrc1 = 128;
    scalar_raw.simm32 = literal;
    rdna4::SAshrI64Sop2 scalar_inst(reinterpret_cast<const rdna4::MachineInst *>(&scalar_raw));
    const Operand *scalar_src0 = scalar_inst.src_operand(0);
    ASSERT_NE(scalar_src0, nullptr);
    EXPECT_FALSE(scalar_src0->literal64_value().has_value());
    EXPECT_EQ(regs.read_scalar64(*scalar_src0), signed_value);
  }
}

TEST(Rdna4DecodeTest, SharedScalarOperandsKeepOpcodeAndInstanceIdentity) {
  rdna4::Sop2InstLiteralMachineInst raw{};
  raw.sdst = 3;
  raw.ssrc0 = 255;
  raw.ssrc1 = 4;
  raw.simm32 = 42;
  const auto *inst = reinterpret_cast<const rdna4::MachineInst *>(&raw);

  ScopedIsaExecutionBackend model_scope{nullptr};
  rdna4::SAddCoU32Sop2 model(inst);
  EXPECT_EQ(model.execute, nullptr);

  const auto &backend = rdna4::execution_backend();
  ScopedIsaExecutionBackend exec_scope{&backend};
  rdna4::SAddCoU32Sop2 add(inst);
  raw.simm32 = 43;
  rdna4::SSubCoU32Sop2 sub(inst);
  EXPECT_EQ(add.mnemonic(), "s_add_co_u32");
  EXPECT_EQ(sub.mnemonic(), "s_sub_co_u32");
  EXPECT_EQ(add.amdgpu_operation(), amdgpu::Operation::S_ADD_CO_U32);
  EXPECT_EQ(sub.amdgpu_operation(), amdgpu::Operation::S_SUB_CO_U32);
  using Id = rdna4::InstructionExecutionId;
  EXPECT_EQ(add.execute, backend.instruction_callbacks[static_cast<size_t>(Id::SAddCoU32Sop2)]);
  EXPECT_EQ(sub.execute, backend.instruction_callbacks[static_cast<size_t>(Id::SSubCoU32Sop2)]);
  EXPECT_NE(add.execute, sub.execute);
  EXPECT_EQ(add.dst_operand(0), &add.sdst);
  EXPECT_EQ(sub.dst_operand(1), &sub.scc);
  ASSERT_EQ(add.src_operand(0), &add.ssrc0);
  ASSERT_EQ(sub.src_operand(0), &sub.ssrc0);
  EXPECT_EQ(add.src_operand(0)->encoding_value(), 42);
  EXPECT_EQ(sub.src_operand(0)->encoding_value(), 43);
}

TEST(Rdna3DecodeTest, GlobalFlatAllOnesSaddrIsNull) {
  rdna3::FlatMachineInst encoding{};
  // Flat's primary decode ID includes three lower opcode/padding bits;
  // the machine encoding field holds the upper six bits.
  encoding.encoding = rdna3::encoding::kFlat >> 3;
  encoding.op = rdna3::kFlatLoadB64Flat;
  encoding.seg = 2;
  encoding.addr = 1;
  encoding.saddr = 0x7F;
  encoding.vdst = 2;
  const auto words = std::bit_cast<std::array<uint32_t, 2>>(encoding);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "global_load_b64");
  // vaddr + the fieldless OPR_GPUMEM memory operand (saddr is null, so it
  // is not added); gpumem is counted but currently carries no register.
  EXPECT_EQ(inst->num_src_operands(), 2);
  {
    int fieldless_srcs = 0;
    for (int i = 0; i < inst->num_src_operands(); ++i) {
      if (inst->src_operand(i)->is_fieldless()) {
        ++fieldless_srcs;
        EXPECT_FALSE(inst->src_operand(i)->to_register_ref());
      }
    }
    EXPECT_EQ(fieldless_srcs, 1);
  }

  InstDefUse def_use(*inst, 64);
  EXPECT_TRUE(def_use.uses.contains({RegClass::VGPR, 1, 2}));
  EXPECT_FALSE(def_use.uses.contains({RegClass::SGPR, 0x7F, 1}));
  EXPECT_FALSE(def_use.uses.contains({RegClass::SGPR, 0x7F, 2}));
}

struct VopdDecodeCase {
  rocjitsu::IsaFamily arch;
  const char *arch_name;
  const char *case_name;
  std::array<uint32_t, 3> words;
  int expected_size_bytes;
  const char *expected_mnemonic;
  const char *expected_disasm_substring;
};

constexpr uint16_t vopd_src0_vgpr(uint16_t reg) { return 256 + reg; }

constexpr std::array<uint32_t, 3>
make_vopdxy_pair(uint8_t opx, uint8_t opy, uint16_t srcx0 = vopd_src0_vgpr(1), uint8_t vsrcx1 = 2,
                 uint16_t srcy0 = vopd_src0_vgpr(3), uint8_t vsrcy1 = 4, uint8_t vdstx = 0,
                 uint8_t vdsty = 1, uint32_t literal = 0) {
  return {
      (0x32u << 26) | ((static_cast<uint32_t>(opx) & 0xFu) << 22) |
          ((static_cast<uint32_t>(opy) & 0x1Fu) << 17) | (static_cast<uint32_t>(vsrcx1) << 9) |
          (srcx0 & 0x1FFu),
      (static_cast<uint32_t>(vdstx) << 24) | (static_cast<uint32_t>(vdsty >> 1) << 17) |
          (static_cast<uint32_t>(vsrcy1) << 9) | (srcy0 & 0x1FFu),
      literal,
  };
}

TEST(InstructionDisassemblyTest, ConcurrentFormattingReturnsIndependentText) {
  const struct {
    rocjitsu::IsaFamily arch;
    std::array<uint32_t, 3> words;
    const char *expected;
  } cases[] = {
      {rocjitsu::IsaFamily::Cdna4, {S_NOP, 0, 0}, "s_nop 0"},
      {rocjitsu::IsaFamily::Rdna3,
       {0xC8D006FFu, 0x04020080u, 0x4F7FFFFEu},
       "v_dual_mul_f32 v4, 0x4f7ffffe, v3 :: v_dual_mov_b32 v3, 0"},
      {rocjitsu::IsaFamily::Rdna3_5,
       {0xC8D006FFu, 0x04020080u, 0x4F7FFFFEu},
       "v_dual_mul_f32 v4, 0x4f7ffffe, v3 :: v_dual_mov_b32 v3, 0"},
      {rocjitsu::IsaFamily::Rdna4,
       {0xC8D006FFu, 0x04020080u, 0x4F7FFFFEu},
       "v_dual_mul_f32 v4, 0x4f7ffffe, v3 :: v_dual_mov_b32 v3, 0"},
      {rocjitsu::IsaFamily::Cdna5,
       {0xCF455083u, 0x00000086u, 0x0A000001u},
       "v_dual_lshlrev_b32 v1, 3, v0 :: v_dual_lshrrev_b32 v10, 6, v0"},
  };
  for (const auto &tc : cases) {
    SCOPED_TRACE(tc.arch);
    auto decoder = Decoder::create(tc.arch);
    ASSERT_NE(decoder, nullptr);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, tc.words.data()));
    ASSERT_NE(inst, nullptr);

    constexpr size_t thread_count = 4;
    std::barrier start(thread_count);
    std::array<std::string, thread_count> text;
    std::vector<std::thread> threads;
    for (size_t i = 0; i < thread_count; ++i) {
      threads.emplace_back([&, i] {
        start.arrive_and_wait();
        for (int repeat = 0; repeat < 32; ++repeat) {
          text[i] = inst->disassemble();
          EXPECT_EQ(text[i], tc.expected);
        }
      });
    }
    for (auto &thread : threads) {
      thread.join();
    }

    text[0].clear();
    EXPECT_EQ(inst->disassemble(), tc.expected);
    inst.reset();
    decoder.reset();
    for (size_t i = 1; i < thread_count; ++i) {
      EXPECT_EQ(text[i], tc.expected);
    }
  }
}

class RdnaVopdDecodeSmokeTest : public ::testing::TestWithParam<VopdDecodeCase> {};

TEST_P(RdnaVopdDecodeSmokeTest, DecodesDualSlotForms) {
  const auto &tc = GetParam();
  auto decoder = Decoder::create(tc.arch);
  ASSERT_NE(decoder, nullptr) << tc.arch_name;

  std::unique_ptr<Instruction> inst(decode_valid(*decoder, tc.words.data()));
  ASSERT_NE(inst, nullptr) << tc.arch_name << " " << tc.case_name;
  EXPECT_EQ(inst->mnemonic(), tc.expected_mnemonic);
  EXPECT_EQ(inst->size(), tc.expected_size_bytes);

  std::string disasm = inst->disassemble();
  EXPECT_NE(disasm.find(tc.expected_disasm_substring), std::string::npos) << disasm;
}

INSTANTIATE_TEST_SUITE_P(
    RdnaVopd, RdnaVopdDecodeSmokeTest,
    ::testing::Values(
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna3, "rdna3", "vopdxy", make_vopdxy_pair(9, 8), 8,
                       "v_dual_cndmask_b32 :: v_dual_mov_b32", "v_dual_cndmask_b32"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna3,
                       "rdna3",
                       "literal",
                       {0xC8D006FFu, 0x04020080u, 0x4F7FFFFEu},
                       12,
                       "v_dual_mul_f32 :: v_dual_mov_b32",
                       "0x4f7ffffe"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna3, "rdna3", "max_min", make_vopdxy_pair(10, 11), 8,
                       "v_dual_max_f32 :: v_dual_min_f32", "v_dual_min_f32"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna3, "rdna3", "dot_and", make_vopdxy_pair(12, 18), 8,
                       "v_dual_dot2acc_f32_f16 :: v_dual_and_b32", "v_dual_and_b32"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna3, "rdna3", "dot_bf16_add",
                       make_vopdxy_pair(13, 16), 8, "v_dual_dot2acc_f32_bf16 :: v_dual_add_nc_u32",
                       "v_dual_dot2acc_f32_bf16"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", "vopdxy", make_vopdxy_pair(9, 8), 8,
                       "v_dual_cndmask_b32 :: v_dual_mov_b32", "v_dual_cndmask_b32"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna3_5,
                       "rdna3_5",
                       "literal",
                       {0xC8D006FFu, 0x04020080u, 0x4F7FFFFEu},
                       12,
                       "v_dual_mul_f32 :: v_dual_mov_b32",
                       "0x4f7ffffe"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", "max_min", make_vopdxy_pair(10, 11),
                       8, "v_dual_max_f32 :: v_dual_min_f32", "v_dual_min_f32"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", "dot_and", make_vopdxy_pair(12, 18),
                       8, "v_dual_dot2acc_f32_f16 :: v_dual_and_b32", "v_dual_and_b32"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", "dot_bf16_add",
                       make_vopdxy_pair(13, 16), 8, "v_dual_dot2acc_f32_bf16 :: v_dual_add_nc_u32",
                       "v_dual_dot2acc_f32_bf16"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna4, "rdna4", "vopdxy", make_vopdxy_pair(9, 8), 8,
                       "v_dual_cndmask_b32 :: v_dual_mov_b32", "v_dual_cndmask_b32"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna4,
                       "rdna4",
                       "literal",
                       {0xC8D006FFu, 0x04020080u, 0x4F7FFFFEu},
                       12,
                       "v_dual_mul_f32 :: v_dual_mov_b32",
                       "0x4f7ffffe"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna4, "rdna4", "max_min", make_vopdxy_pair(10, 11), 8,
                       "v_dual_max_num_f32 :: v_dual_min_num_f32", "v_dual_min_num_f32"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna4, "rdna4", "dot_and", make_vopdxy_pair(12, 18), 8,
                       "v_dual_dot2acc_f32_f16 :: v_dual_and_b32", "v_dual_and_b32"},
        VopdDecodeCase{rocjitsu::IsaFamily::Rdna4, "rdna4", "dot_bf16_add",
                       make_vopdxy_pair(13, 16), 8, "v_dual_dot2acc_f32_bf16 :: v_dual_add_nc_u32",
                       "v_dual_dot2acc_f32_bf16"}),
    [](const ::testing::TestParamInfo<VopdDecodeCase> &info) {
      std::string name = info.param.arch_name;
      name += "_";
      name += info.param.case_name;
      return name;
    });

struct InvalidVopdSlotCase {
  rocjitsu::IsaFamily arch;
  const char *arch_name;
  const char *case_name;
  std::array<uint32_t, 3> words;
};

class InvalidVopdSlotDecodeTest : public ::testing::TestWithParam<InvalidVopdSlotCase> {};

TEST_P(InvalidVopdSlotDecodeTest, RejectsOpcodeOutsideProfileSlot) {
  const auto &tc = GetParam();
  auto decoder = Decoder::create(tc.arch);
  ASSERT_NE(decoder, nullptr) << tc.arch_name;

  EXPECT_TRUE(decode_fails(*decoder, tc.words.data())) << tc.arch_name << " " << tc.case_name;
}

INSTANTIATE_TEST_SUITE_P(
    VopdSlotValidation, InvalidVopdSlotDecodeTest,
    ::testing::Values(InvalidVopdSlotCase{rocjitsu::IsaFamily::Rdna3, "rdna3", "invalid_x",
                                          make_vopdxy_pair(14, 8)},
                      InvalidVopdSlotCase{rocjitsu::IsaFamily::Rdna3, "rdna3", "invalid_y",
                                          make_vopdxy_pair(8, 14)},
                      InvalidVopdSlotCase{rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", "invalid_x",
                                          make_vopdxy_pair(14, 8)},
                      InvalidVopdSlotCase{rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", "invalid_y",
                                          make_vopdxy_pair(8, 14)},
                      InvalidVopdSlotCase{rocjitsu::IsaFamily::Rdna4, "rdna4", "invalid_x",
                                          make_vopdxy_pair(14, 8)},
                      InvalidVopdSlotCase{rocjitsu::IsaFamily::Rdna4, "rdna4", "invalid_y",
                                          make_vopdxy_pair(8, 14)},
                      InvalidVopdSlotCase{rocjitsu::IsaFamily::Cdna5, "gfx1250", "invalid_x",
                                          make_vopdxy_pair(12, 8)},
                      InvalidVopdSlotCase{rocjitsu::IsaFamily::Cdna5, "gfx1250",
                                          "invalid_y_defined_opcode", make_vopdxy_pair(8, 18)}),
    [](const ::testing::TestParamInfo<InvalidVopdSlotCase> &info) {
      std::string name = info.param.arch_name;
      name += "_";
      name += info.param.case_name;
      return name;
    });

struct InvalidVopdDecodeCase {
  rocjitsu::IsaFamily arch;
  const char *arch_name;
  std::array<uint32_t, 3> words;
};

class RdnaInvalidVopdDecodeSmokeTest : public ::testing::TestWithParam<InvalidVopdDecodeCase> {};

TEST_P(RdnaInvalidVopdDecodeSmokeTest, DoesNotClaimVopd3Encoding) {
  const auto &tc = GetParam();
  auto decoder = Decoder::create(tc.arch);
  ASSERT_NE(decoder, nullptr) << tc.arch_name;

  EXPECT_TRUE(decode_fails(*decoder, tc.words.data()))
      << tc.arch_name << " should reserve the 0xCF VOPD3 prefix";
}

INSTANTIATE_TEST_SUITE_P(
    RdnaVopd, RdnaInvalidVopdDecodeSmokeTest,
    ::testing::Values(
        InvalidVopdDecodeCase{
            rocjitsu::IsaFamily::Rdna3, "rdna3", {0xCF455083u, 0x00000086u, 0x0A000001u}},
        InvalidVopdDecodeCase{
            rocjitsu::IsaFamily::Rdna3_5, "rdna3_5", {0xCF455083u, 0x00000086u, 0x0A000001u}},
        InvalidVopdDecodeCase{
            rocjitsu::IsaFamily::Rdna4, "rdna4", {0xCF455083u, 0x00000086u, 0x0A000001u}}),
    [](const ::testing::TestParamInfo<InvalidVopdDecodeCase> &info) {
      return std::string(info.param.arch_name);
    });

struct RdnaVopdExecutionCase {
  rocjitsu::IsaFamily arch;
  const char *arch_name;
};

class RdnaVopdExecutionSmokeTest : public ::testing::TestWithParam<RdnaVopdExecutionCase> {};

TEST_P(RdnaVopdExecutionSmokeTest, HandlesWave64ExecutionAccordingToArchitecture) {
  const auto &tc = GetParam();
  const auto words = make_vopdxy_pair(9, 8);

  amdgpu::GpuMemory gpu_mem(std::string(tc.arch_name) + "_vopd_wave64_mem");
  amdgpu::L2Cache l2(std::string(tc.arch_name) + "_vopd_wave64_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = tc.arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(tc.arch_name) + "_vopd_wave64", cfg,
                                            &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf, 64);
  ASSERT_NE(wf, nullptr);

  auto decoder = Decoder::create(tc.arch);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);

  const auto result = cu->execute_instruction(inst.get(), *wf);
  if (tc.arch == rocjitsu::IsaFamily::Rdna4) {
    EXPECT_TRUE(result.failed());
    EXPECT_EQ(wf->instruction_execution_error(),
              amdgpu::InstructionExecutionError::InvalidInstructionEncoding);
  } else {
    // RDNA3 and RDNA3.5 explicitly skip VOPD when the wave is in wave64 mode.
    EXPECT_TRUE(result.succeeded());
    EXPECT_EQ(wf->instruction_execution_error(), amdgpu::InstructionExecutionError::None);
  }
}

TEST_P(RdnaVopdExecutionSmokeTest, PreservesFpRoundingAndDx9ZeroSemantics) {
  const auto &tc = GetParam();
  constexpr uint32_t kSrc0 = 0x3F800001u;
  constexpr uint32_t kSrc1 = 0x3F7FFFFFu;
  constexpr uint32_t kLiteralAddend = 0xBF800000u;
  constexpr uint32_t kQuietNan = 0x7FC00000u;
  constexpr uint32_t kPositiveZero = 0x00000000u;
  constexpr uint32_t kNegativeZero = 0x80000000u;
  constexpr uint32_t kFmaakOp = 1;
  constexpr uint32_t kMulDx9ZeroOp = 7;
  constexpr uint32_t kFmaDst = 4;
  constexpr uint32_t kDx9Dst = 5;
  constexpr uint64_t kExecMask = 0xFFFF'FFFFULL;

  const auto words = make_vopdxy_pair(kFmaakOp, kMulDx9ZeroOp, vopd_src0_vgpr(0), 1,
                                      vopd_src0_vgpr(2), 3, kFmaDst, kDx9Dst, kLiteralAddend);
  const uint32_t expected_fma =
      std::bit_cast<uint32_t>(std::fma(std::bit_cast<float>(kSrc0), std::bit_cast<float>(kSrc1),
                                       std::bit_cast<float>(kLiteralAddend)));
  ASSERT_EQ(expected_fma, 0x337FFFFEu);

  amdgpu::GpuMemory gpu_mem(std::string(tc.arch_name) + "_vopd_exec_mem");
  amdgpu::L2Cache l2(std::string(tc.arch_name) + "_vopd_exec_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = tc.arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;

  auto cu =
      amdgpu::ComputeUnitCore::create(std::string(tc.arch_name) + "_vopd_exec", cfg, &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(kExecMask);

  auto decoder = Decoder::create(tc.arch);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);

  const uint32_t vb = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vb + 0, lane, kSrc0);
    cu->write_vgpr(vb + 1, lane, kSrc1);
    cu->write_vgpr(vb + 2, lane, kQuietNan);
    cu->write_vgpr(vb + 3, lane, (lane & 1u) ? kNegativeZero : kPositiveZero);
    cu->write_vgpr(vb + kFmaDst, lane, 0xDEADBEEFu);
    cu->write_vgpr(vb + kDx9Dst, lane, 0xDEADBEEFu);
  }

  EXPECT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    EXPECT_EQ(cu->read_vgpr(vb + kFmaDst, lane), expected_fma) << tc.arch_name << " lane " << lane;
    EXPECT_EQ(cu->read_vgpr(vb + kDx9Dst, lane), kPositiveZero) << tc.arch_name << " lane " << lane;
  }
}

TEST_P(RdnaVopdExecutionSmokeTest, DualCndmaskConsumesVccLo) {
  const auto &tc = GetParam();
  constexpr std::array<uint32_t, 2> kWords = {
      0xCA521307u, // v_dual_cndmask_b32 v7, v7, v9 :: v_dual_cndmask_b32 v6, v6, v8
      0x07061106u,
  };
  constexpr uint32_t kXDst = 7;
  constexpr uint32_t kYDst = 6;
  constexpr uint32_t kXFalse = 0x10100000u;
  constexpr uint32_t kXTrue = 0x20200000u;
  constexpr uint32_t kYFalse = 0x30300000u;
  constexpr uint32_t kYTrue = 0x40400000u;
  constexpr uint64_t kVcc = 0xAAAA'AAAAu;
  constexpr uint64_t kExecMask = 0xFFFF'FFFFULL;

  amdgpu::GpuMemory gpu_mem(std::string(tc.arch_name) + "_vopd_cndmask_mem");
  amdgpu::L2Cache l2(std::string(tc.arch_name) + "_vopd_cndmask_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = tc.arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(tc.arch_name) + "_vopd_cndmask", cfg,
                                            &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(kExecMask);
  wf->set_vcc(kVcc);

  auto decoder = Decoder::create(tc.arch);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, kWords.data()));
  ASSERT_NE(inst, nullptr);

  const uint32_t vb = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vb + 7, lane, kXFalse | lane);
    cu->write_vgpr(vb + 9, lane, kXTrue | lane);
    cu->write_vgpr(vb + 6, lane, kYFalse | lane);
    cu->write_vgpr(vb + 8, lane, kYTrue | lane);
  }

  EXPECT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    const bool select_true = ((kVcc >> lane) & 1u) != 0;
    EXPECT_EQ(cu->read_vgpr(vb + kXDst, lane), (select_true ? kXTrue : kXFalse) | lane)
        << tc.arch_name << " lane " << lane;
    EXPECT_EQ(cu->read_vgpr(vb + kYDst, lane), (select_true ? kYTrue : kYFalse) | lane)
        << tc.arch_name << " lane " << lane;
  }
}

TEST_P(RdnaVopdExecutionSmokeTest, DualCndmaskAfterScalarVccMerge) {
  const auto &tc = GetParam();
  constexpr uint32_t kModulusMinusOne = 0xFF65CF7Au;
  constexpr uint32_t kLaneCount = 9;
  constexpr uint64_t kExecMask = (1ULL << kLaneCount) - 1;
  constexpr uint64_t kCorrectionMask = 0x1D8u;
  constexpr std::array<uint64_t, kLaneCount> kA = {
      0,
      1,
      2,
      4284862330ULL,
      4284862329ULL,
      1071215583ULL,
      2142431166ULL,
      3213646750ULL,
      4284862327ULL,
  };
  constexpr std::array<uint64_t, kLaneCount> kB = {
      0, 1, 2, 4284862330ULL, 4284862329ULL, 1071215588ULL, 2142431165ULL, 3213646748ULL, 4,
  };
  constexpr std::array<uint64_t, kLaneCount> kExpected = {
      0, 2, 4, 4284862329ULL, 4284862327ULL, 2142431171ULL, 0, 2142431167ULL, 0,
  };
  const std::array<std::array<uint32_t, 3>, 10> words = {{
      {0xBE8001FFu, kModulusMinusOne, 0u},     // s_mov_b64 s[0:1], 0xff65cf7a
      {0xD7006A06u, 0x02020D08u, 0u},          // v_add_co_u32 v6, vcc_lo, v8, v6
      {0x400E0F09u, 0u, 0u},                   // v_add_co_ci_u32_e32 v7, vcc_lo, v9, v7, vcc_lo
      {0xD4590000u, 0x02020C00u, 0u},          // v_cmp_lt_u64_e64 s0, s[0:1], v[6:7]
      {0xD7000108u, 0x02020CFFu, 0x009A3085u}, // v_add_co_u32 v8, s1, 0x9a3085, v6
      {0xD5207C09u, 0x00060EC1u, 0u},          // v_add_co_ci_u32_e64 v9, null, -1, v7, s1
      {0xD7000100u, 0x02020002u, 0u},          // v_add_co_u32 v0, s1, s2, v0
      {0x8C6A006Au, 0u, 0u},                   // s_or_b32 vcc_lo, vcc_lo, s0
      {0xD5207C01u, 0x00060203u, 0u},          // v_add_co_ci_u32_e64 v1, null, s3, v1, s1
      {0xCA521307u, 0x07061106u, 0u},          // v_dual_cndmask_b32 v7/v6
  }};

  amdgpu::GpuMemory gpu_mem(std::string(tc.arch_name) + "_vopd_vcc_merge_mem");
  amdgpu::L2Cache l2(std::string(tc.arch_name) + "_vopd_vcc_merge_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = tc.arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(tc.arch_name) + "_vopd_vcc_merge", cfg,
                                            &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(kExecMask);

  auto decoder = Decoder::create(tc.arch);
  ASSERT_NE(decoder, nullptr);
  const auto execute = [&](const std::array<uint32_t, 3> &inst_words) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, inst_words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
  };

  const uint32_t sb = wf->sgpr_alloc().base;
  const uint32_t vb = wf->vgpr_alloc().base;
  cu->write_sgpr(sb + 0, 0xAAAAAAAAu);
  cu->write_sgpr(sb + 1, 0xBBBBBBBBu);
  cu->write_sgpr(sb + 2, 0u);
  cu->write_sgpr(sb + 3, 0u);
  for (uint32_t lane = 0; lane < kLaneCount; ++lane) {
    cu->write_vgpr(vb + 0, lane, 0u);
    cu->write_vgpr(vb + 1, lane, 0u);
    cu->write_vgpr(vb + 6, lane, static_cast<uint32_t>(kA[lane]));
    cu->write_vgpr(vb + 7, lane, static_cast<uint32_t>(kA[lane] >> 32));
    cu->write_vgpr(vb + 8, lane, static_cast<uint32_t>(kB[lane]));
    cu->write_vgpr(vb + 9, lane, static_cast<uint32_t>(kB[lane] >> 32));
  }

  execute(words[0]);
  EXPECT_EQ(cu->read_sgpr(sb + 0), kModulusMinusOne);
  EXPECT_EQ(cu->read_sgpr(sb + 1), 0u);

  execute(words[1]);
  execute(words[2]);
  EXPECT_EQ(wf->vcc() & kExecMask, 0u);

  execute(words[3]);
  EXPECT_EQ(cu->read_sgpr(sb + 0) & kExecMask, kCorrectionMask);

  execute(words[4]);
  execute(words[5]);
  execute(words[6]);
  execute(words[7]);
  EXPECT_EQ(wf->vcc() & kExecMask, kCorrectionMask);
  execute(words[8]);
  EXPECT_EQ(wf->vcc() & kExecMask, kCorrectionMask);
  execute(words[9]);

  for (uint32_t lane = 0; lane < kLaneCount; ++lane) {
    uint64_t actual = static_cast<uint64_t>(cu->read_vgpr(vb + 6, lane)) |
                      (static_cast<uint64_t>(cu->read_vgpr(vb + 7, lane)) << 32);
    EXPECT_EQ(actual, kExpected[lane]) << tc.arch_name << " lane " << lane;
  }
}

TEST_P(RdnaVopdExecutionSmokeTest, DualCndmaskAfterScalarVccMergeViaCuStep) {
  const auto &tc = GetParam();
  constexpr uint32_t kModulusMinusOne = 0xFF65CF7Au;
  constexpr uint32_t kLaneCount = 9;
  constexpr uint64_t kExecMask = (1ULL << kLaneCount) - 1;
  constexpr uint64_t kCorrectionMask = 0x1D8u;
  constexpr std::array<uint64_t, kLaneCount> kA = {
      0,
      1,
      2,
      4284862330ULL,
      4284862329ULL,
      1071215583ULL,
      2142431166ULL,
      3213646750ULL,
      4284862327ULL,
  };
  constexpr std::array<uint64_t, kLaneCount> kB = {
      0, 1, 2, 4284862330ULL, 4284862329ULL, 1071215588ULL, 2142431165ULL, 3213646748ULL, 4,
  };
  constexpr std::array<uint64_t, kLaneCount> kExpected = {
      0, 2, 4, 4284862329ULL, 4284862327ULL, 2142431171ULL, 0, 2142431167ULL, 0,
  };
  constexpr std::array<uint32_t, 19> kWords = {
      0xBE8001FFu, kModulusMinusOne,              // s_mov_b64 s[0:1], 0xff65cf7a
      0xD7006A06u, 0x02020D08u,                   // v_add_co_u32 v6, vcc_lo, v8, v6
      0x400E0F09u,                                // v_add_co_ci_u32_e32 v7, vcc_lo, v9, v7, vcc_lo
      0xD4590000u, 0x02020C00u,                   // v_cmp_lt_u64_e64 s0, s[0:1], v[6:7]
      0xD7000108u, 0x02020CFFu,      0x009A3085u, // v_add_co_u32 v8, s1, 0x9a3085, v6
      0xD5207C09u, 0x00060EC1u,                   // v_add_co_ci_u32_e64 v9, null, -1, v7, s1
      0xD7000100u, 0x02020002u,                   // v_add_co_u32 v0, s1, s2, v0
      0x8C6A006Au,                                // s_or_b32 vcc_lo, vcc_lo, s0
      0xD5207C01u, 0x00060203u,                   // v_add_co_ci_u32_e64 v1, null, s3, v1, s1
      0xCA521307u, 0x07061106u,                   // v_dual_cndmask_b32 v7/v6
  };
  constexpr std::array<uint64_t, 10> kExpectedPc = {8, 16, 20, 28, 40, 48, 56, 60, 68, 76};

  amdgpu::GpuMemory gpu_mem(std::string(tc.arch_name) + "_vopd_vcc_merge_step_mem");
  amdgpu::L2Cache l2(std::string(tc.arch_name) + "_vopd_vcc_merge_step_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = tc.arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(tc.arch_name) + "_vopd_vcc_merge_step", cfg,
                                            &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(kExecMask);

  for (uint32_t i = 0; i < kWords.size(); ++i) {
    gpu_mem.write32(i * sizeof(uint32_t), kWords[i]);
  }

  const uint32_t sb = wf->sgpr_alloc().base;
  const uint32_t vb = wf->vgpr_alloc().base;
  cu->write_sgpr(sb + 0, 0xAAAAAAAAu);
  cu->write_sgpr(sb + 1, 0xBBBBBBBBu);
  cu->write_sgpr(sb + 2, 0u);
  cu->write_sgpr(sb + 3, 0u);
  for (uint32_t lane = 0; lane < kLaneCount; ++lane) {
    cu->write_vgpr(vb + 0, lane, 0u);
    cu->write_vgpr(vb + 1, lane, 0u);
    cu->write_vgpr(vb + 6, lane, static_cast<uint32_t>(kA[lane]));
    cu->write_vgpr(vb + 7, lane, static_cast<uint32_t>(kA[lane] >> 32));
    cu->write_vgpr(vb + 8, lane, static_cast<uint32_t>(kB[lane]));
    cu->write_vgpr(vb + 9, lane, static_cast<uint32_t>(kB[lane] >> 32));
  }

  for (uint32_t i = 0; i < kExpectedPc.size(); ++i) {
    cu->step();
    EXPECT_EQ(wf->pc, kExpectedPc[i]) << tc.arch_name << " step " << i;
    if (i == 0) {
      EXPECT_EQ(cu->read_sgpr(sb + 0), kModulusMinusOne);
      EXPECT_EQ(cu->read_sgpr(sb + 1), 0u);
    }
  }

  EXPECT_EQ(wf->vcc() & kExecMask, kCorrectionMask);
  for (uint32_t lane = 0; lane < kLaneCount; ++lane) {
    uint64_t actual = static_cast<uint64_t>(cu->read_vgpr(vb + 6, lane)) |
                      (static_cast<uint64_t>(cu->read_vgpr(vb + 7, lane)) << 32);
    EXPECT_EQ(actual, kExpected[lane]) << tc.arch_name << " lane " << lane;
  }
}

INSTANTIATE_TEST_SUITE_P(
    RdnaVopd, RdnaVopdExecutionSmokeTest,
    ::testing::Values(RdnaVopdExecutionCase{rocjitsu::IsaFamily::Rdna3, "rdna3"},
                      RdnaVopdExecutionCase{rocjitsu::IsaFamily::Rdna3_5, "rdna3_5"},
                      RdnaVopdExecutionCase{rocjitsu::IsaFamily::Rdna4, "rdna4"}),
    [](const ::testing::TestParamInfo<RdnaVopdExecutionCase> &info) {
      return std::string(info.param.arch_name);
    });

class VopdExecutionFailureTest : public ::testing::TestWithParam<RdnaVopdExecutionCase> {};

TEST_P(VopdExecutionFailureTest, UnsupportedSlotCommitsNeitherDestination) {
  const auto &tc = GetParam();
  amdgpu::GpuMemory gpu_mem("vopd_failure_mem");
  amdgpu::L2Cache l2("vopd_failure_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = tc.arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("vopd_failure", cfg, &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0x1000, cfg.sgprs_per_wf, cfg.vgprs_per_wf, 32);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(tc.arch);
  ASSERT_NE(decoder, nullptr);
  const uint32_t base = wf->vgpr_alloc().base;
  for (bool invalid_x : {false, true}) {
    SCOPED_TRACE(::testing::Message() << tc.arch_name << " invalid_x=" << invalid_x);
    const auto words = make_vopdxy_pair(invalid_x ? 14 : 8, invalid_x ? 8 : 14);
    EXPECT_TRUE(decode_fails(*decoder, words.data()));
    // Bypass decoder validation deliberately to exercise the execution fallback.
    const auto *backend = tc.arch == rocjitsu::IsaFamily::Rdna3     ? &rdna3::execution_backend()
                          : tc.arch == rocjitsu::IsaFamily::Rdna3_5 ? &rdna3_5::execution_backend()
                          : tc.arch == rocjitsu::IsaFamily::Rdna4   ? &rdna4::execution_backend()
                                                                    : &cdna5::execution_backend();
    ScopedIsaExecutionBackend execution_backend_scope{backend};
    const auto construct =
        [&]<typename Vopd, typename MachineInst>() -> std::unique_ptr<Instruction> {
      return std::make_unique<Vopd>(reinterpret_cast<const MachineInst *>(words.data()));
    };
    std::unique_ptr<Instruction> inst;
    switch (tc.arch) {
    case rocjitsu::IsaFamily::Rdna3:
      inst = construct.operator()<rdna3::Vopd, rdna3::MachineInst>();
      break;
    case rocjitsu::IsaFamily::Rdna3_5:
      inst = construct.operator()<rdna3_5::Vopd, rdna3_5::MachineInst>();
      break;
    case rocjitsu::IsaFamily::Rdna4:
      inst = construct.operator()<rdna4::Vopd, rdna4::MachineInst>();
      break;
    case rocjitsu::IsaFamily::Cdna5:
      inst = construct.operator()<cdna5::Vopd, cdna5::MachineInst>();
      break;
    default:
      FAIL() << "unexpected VOPD architecture";
    }
    ASSERT_NE(inst, nullptr);
    ASSERT_NE(inst->execute, nullptr);
    for (uint64_t exec : {uint64_t{0}, uint64_t{0xAAAA'AAAA}}) {
      wf->set_exec(exec);
      wf->set_vcc(0x87654321);
      wf->write_scc(1);
      for (uint32_t lane = 0; lane < 32; ++lane) {
        for (uint32_t reg = 0; reg < 5; ++reg) {
          cu->write_vgpr(base + reg, lane, 100u * reg + lane);
        }
      }
      wf->clear_instruction_execution_error();
      inst->execute(*inst, wf);
      EXPECT_EQ(wf->instruction_execution_error(),
                exec ? amdgpu::InstructionExecutionError::UnimplementedInstruction
                     : amdgpu::InstructionExecutionError::None);
      EXPECT_EQ(wf->exec(), exec);
      EXPECT_EQ(wf->vcc(), 0x87654321u);
      EXPECT_EQ(wf->read_scc(), 1u);
      EXPECT_EQ(wf->pc, 0x1000u);
      EXPECT_FALSE(wf->is_halted());
      for (uint32_t lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(cu->read_vgpr(base, lane), lane);
        EXPECT_EQ(cu->read_vgpr(base + 1, lane), 100u + lane);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllArchitectures, VopdExecutionFailureTest,
    ::testing::Values(RdnaVopdExecutionCase{rocjitsu::IsaFamily::Rdna3, "rdna3"},
                      RdnaVopdExecutionCase{rocjitsu::IsaFamily::Rdna3_5, "rdna3_5"},
                      RdnaVopdExecutionCase{rocjitsu::IsaFamily::Rdna4, "rdna4"},
                      RdnaVopdExecutionCase{rocjitsu::IsaFamily::Cdna5, "cdna5"}),
    [](const ::testing::TestParamInfo<RdnaVopdExecutionCase> &info) {
      return info.param.arch_name;
    });

void expect_sleep_yields_before_quantum_expires(rocjitsu::IsaFamily arch, uint32_t sleep_encoding) {
  constexpr uint64_t kCodeAddress = 0x2000;

  amdgpu::GpuMemory gpu_mem("functional_sleep_mem");
  amdgpu::L2Cache l2("functional_sleep_l2");
  gpu_mem.write32(kCodeAddress, sleep_encoding);
  gpu_mem.write32(kCodeAddress + sizeof(uint32_t), S_NOP);

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("functional_sleep_cu", cfg, &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, kCodeAddress, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);

  EXPECT_TRUE(cu->execute_quantum());
  EXPECT_EQ(wf->pc, kCodeAddress + sizeof(uint32_t));
}

TEST(FunctionalSchedulingTest, SleepYieldsBeforeQuantumExpires) {
  constexpr uint32_t kSleep = 0xBF8E0001u; // CDNA4 s_sleep 1
  expect_sleep_yields_before_quantum_expires(rocjitsu::IsaFamily::Cdna4, kSleep);
}

TEST(FunctionalSchedulingTest, SleepVarYieldsBeforeQuantumExpires) {
  constexpr uint32_t kSleepVar = 0xBE805800u; // RDNA4 s_sleep_var s0
  expect_sleep_yields_before_quantum_expires(rocjitsu::IsaFamily::Rdna4, kSleepVar);
}

TEST(FunctionalSchedulingTest, DebugActiveUsesFairQuantum) {
  constexpr uint64_t kCodeAddress = 0x3000;

  amdgpu::GpuMemory gpu_mem("functional_debug_mem");
  amdgpu::L2Cache l2("functional_debug_l2");
  for (uint32_t i = 0; i <= amdgpu::ComputeUnitCore::kDebugFunctionalQuantum; ++i) {
    gpu_mem.write32(kCodeAddress + i * sizeof(uint32_t), S_NOP);
  }
  gpu_mem.write32(kCodeAddress +
                      (amdgpu::ComputeUnitCore::kDebugFunctionalQuantum + 1) * sizeof(uint32_t),
                  S_ENDPGM_GFX9);

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("functional_debug_cu", cfg, &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, kCodeAddress, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);

  cu->set_debug_active(true);
  EXPECT_TRUE(cu->execute_quantum());
  EXPECT_EQ(wf->pc,
            kCodeAddress + amdgpu::ComputeUnitCore::kDebugFunctionalQuantum * sizeof(uint32_t));
  EXPECT_FALSE(wf->is_halted());
}

// ---------------------------------------------------------------------------
// MUBUF lds modifier test: verify that buffer_load_dword with the lds bit set
// (bit 16 of dword 0) produces a disassembly string containing " lds".
//
// MUBUF encoding (CDNA3/4):
//   dword 0: [31:26]=enc  [24:18]=op  [17]=nt  [16]=lds  [15]=sc1
//            [14]=sc0  [13]=idxen  [12]=offen  [11:0]=offset
//   dword 1: [31:24]=vdata  [20:16]=vaddr  [15:11]=srsrc  [10:8]=soffset
//
// buffer_load_dword without lds: {0xE0500000, 0x00000000}
// buffer_load_dword with    lds: {0xE0510000, 0x00000000}  (bit 16 set)
// ---------------------------------------------------------------------------

struct MubufLdsCase {
  rocjitsu::IsaFamily arch;
  const char *arch_name;
  uint32_t words[2];
  bool expect_lds;
};

class MubufLdsModifierTest : public ::testing::TestWithParam<MubufLdsCase> {};

TEST_P(MubufLdsModifierTest, LdsModifierInDisassembly) {
  const auto &tc = GetParam();
  auto decoder = Decoder::create(tc.arch);
  ASSERT_NE(decoder, nullptr);

  std::unique_ptr<Instruction> inst(decode_valid(*decoder, tc.words));
  ASSERT_NE(inst, nullptr) << "decode() returned nullptr for " << tc.arch_name;
  EXPECT_EQ(inst->mnemonic(), "buffer_load_dword");

  std::string disasm = inst->disassemble();
  if (tc.expect_lds) {
    EXPECT_NE(disasm.find(" lds"), std::string::npos)
        << "Expected ' lds' in disassembly: " << disasm;
  } else {
    EXPECT_EQ(disasm.find(" lds"), std::string::npos)
        << "Unexpected ' lds' in disassembly: " << disasm;
  }
}

INSTANTIATE_TEST_SUITE_P(
    MubufLds, MubufLdsModifierTest,
    ::testing::Values(
        // CDNA4: buffer_load_dword without lds
        MubufLdsCase{rocjitsu::IsaFamily::Cdna4, "cdna4", {0xE0500000u, 0x00000000u}, false},
        // CDNA4: buffer_load_dword with lds (bit 16 set)
        MubufLdsCase{rocjitsu::IsaFamily::Cdna4, "cdna4", {0xE0510000u, 0x00000000u}, true},
        // CDNA1: buffer_load_dword without lds (GFX9 MUBUF enc=0x38)
        MubufLdsCase{rocjitsu::IsaFamily::Cdna1, "cdna1", {0xE0500000u, 0x00000000u}, false},
        // CDNA1: buffer_load_dword with lds (bit 16 set)
        MubufLdsCase{rocjitsu::IsaFamily::Cdna1, "cdna1", {0xE0510000u, 0x00000000u}, true}),
    [](const ::testing::TestParamInfo<MubufLdsCase> &info) {
      std::string name = info.param.arch_name;
      name += info.param.expect_lds ? "_with_lds" : "_without_lds";
      return name;
    });

// SMEM IMM=0, SOE=0: OFFSET[6:0] is an SGPR and must decode as a register operand.
TEST(CdnaSmemDecodeTest, SgprOffsetFormExposesOffsetRegister) {
  const struct {
    uint32_t words[2];
    const char *text;
  } cases[] = {
      {{0xC0000101u, 0x00000005u}, "s_load_dword s4, s[2:3], s5"},
      {{0xC0140101u, 0x00000005u}, "s_scratch_load_dword s4, s[2:3], s5"},
  };
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                   rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr) << arch;
    for (const auto &tc : cases) {
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, tc.words));
      ASSERT_NE(inst, nullptr) << arch;
      EXPECT_EQ(inst->disassemble(), tc.text) << arch;

      InstDefUse def_use(*inst, 64);
      EXPECT_TRUE(def_use.uses.contains({RegClass::SGPR, 5, 1})) << arch << " " << tc.text;
    }
  }
}

TEST(Cdna3DecodeTest, DsRead2st64AccDestinationUsesAccumulatorRegisterClass) {
  const uint32_t words[] = {
      0xDA704746u,
      0x3E0000F3u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "ds_read2st64_b32");
  EXPECT_EQ(inst->disassemble(), "ds_read2st64_b32 acc[62:63], v243 offset0:70 offset1:71");

  InstDefUse def_use(*inst, 64);
  EXPECT_TRUE(def_use.defs.contains({RegClass::ACC_VGPR, 62, 2}));
  EXPECT_FALSE(def_use.defs.contains({RegClass::VGPR, 62, 2}));
  EXPECT_TRUE(def_use.uses.contains({RegClass::VGPR, 243, 1}));
}

TEST(Cdna2DecodeTest, MemoryDisassemblyPreservesInactiveAddressesAndModifiers) {
  struct Case {
    std::array<uint32_t, 2> words;
    std::string_view assembly;
    std::optional<RegisterRef> image_result = std::nullopt;
    bool conditional_status = false;
  };
  const Case cases[] = {
      {{0xdd089fff, 0x00660201}, "global_atomic_add v1, v2, flat_scratch offset:-1"},
      {{0xdd089fff, 0x006a0201}, "global_atomic_add v1, v2, vcc offset:-1"},
      {{0xf0820100, 0x00620501},
       "image_sample v5, v1, s[8:15], s[12:15] dmask:0x1 lwe",
       RegisterRef{RegClass::VGPR, 5, 2},
       true},
      {{0xf0800100, 0x00400400},
       "image_sample v4, v0, s[0:7], s[8:11] dmask:0x1",
       RegisterRef{RegClass::VGPR, 4, 1}},
      {{0xf0820100, 0x00400400},
       "image_sample v4, v0, s[0:7], s[8:11] dmask:0x1 lwe",
       RegisterRef{RegClass::VGPR, 4, 2},
       true},
      {{0xf0830300, 0x00400400},
       "image_sample acc[4:5], v0, s[0:7], s[8:11] dmask:0x3 lwe",
       RegisterRef{RegClass::ACC_VGPR, 4, 3},
       true},
      {{0xe0503000, 0x00010100}, "buffer_load_dword v1, v[0:1], s[4:7], s0 idxen offen"},
      {{0xe9783000, 0x00010100},
       "tbuffer_load_format_x v1, v[0:1], s[4:7], s0 format:47 idxen offen"},
      {{0xe104c000, 0x03010200}, "buffer_atomic_cmpswap v[2:3], off, s[4:7], s3 glc scc"},
      {{0xe9786000, 0x01610100},
       "tbuffer_load_format_x v1, v0, s[4:7], s1 format:47 idxen glc slc scc"},
      {{0xdc704000, 0x00040200}, "scratch_store_dword off, v2, s4"},
      {{0xde508000, 0x027f0002}, "global_load_dword v2, v[2:3], off scc"},
      {{0xdc50a000, 0x007f0002}, "global_load_dword v[2:3], off lds"},
      {{0xf202f180, 0x80020502},
       "image_load v5, v2, s[8:15] dmask:0x1 unorm glc slc scc a16 lwe da d16",
       RegisterRef{RegClass::VGPR, 5, 1}},
      {{0xf0489100, 0x00020501}, "image_atomic_add v5, v1, s[8:15] dmask:0x1 unorm a16"},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna2);
  ASSERT_NE(decoder, nullptr);
  for (const auto &test : cases) {
    SCOPED_TRACE(test.assembly);
    auto inst = decoder->decode_window(test.words);
    ASSERT_TRUE(inst.succeeded());
    EXPECT_EQ(inst.value()->disassemble(), test.assembly);
    if (test.image_result) {
      const auto result = *test.image_result;
      EXPECT_EQ(inst.value()->dst_operand(0)->size_bits(), result.width * 32);
      InstDefUse def_use(*inst.value(), 64);
      EXPECT_TRUE(def_use.defs.contains(result));
      const uint16_t end = result.index + result.width;
      EXPECT_FALSE(def_use.defs.contains({result.cls, end, 1}));
      if (test.conditional_status) {
        const RegisterRef status{result.cls, static_cast<uint16_t>(end - 1), 1};
        EXPECT_EQ(def_use.conditional_vgpr_def, status);
      } else {
        EXPECT_FALSE(def_use.conditional_vgpr_def.has_value());
      }
    }
  }
}

TEST(Cdna3DecodeTest, DsDisassemblyPreservesEncodedOffsets) {
  struct Case {
    uint32_t words[2];
    const char *expected;
  };
  const Case cases[] = {
      {{0xD83E0800u, 0x00000A45u}, "ds_write_b16 v69, v10 offset:2048"},
      {{0xD8F00800u, 0x22000022u}, "ds_read2st64_b64 v[34:37], v34 offset1:8"},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(decoder, nullptr);
  for (const Case &test : cases) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, test.words));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->disassemble(), test.expected);
  }
}

TEST(Cdna3DecodeTest, GlobalDisassemblySignExtendsSegmentOffset) {
  const uint32_t words[] = {
      0xDC489000u,
      0x567F0002u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "global_load_ushort v86, v[2:3] offset:-4096");
}

TEST(Cdna3DecodeTest, PkFmacF16AcceptsSdwaEncoding) {
  const uint32_t words[] = {
      0x796666F9u,
      0x66666666u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "v_pk_fmac_f16_sdwa");
  EXPECT_EQ(inst->size(), 8);
  EXPECT_EQ(inst->disassemble(),
            "v_pk_fmac_f16_sdwa v179, v179, v102, v51 clamp mul:2 dst_sel:DWORD "
            "dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD");
}

TEST(Cdna3DecodeTest, CompactAccumulatorMoveRejectsOrdinaryAndLiteralSources) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(decoder, nullptr);
  for (uint16_t src : {0, 128, 255, 256, 511}) {
    const auto words = cdna3::build_vop1(cdna3::kVAccvgprMovB32Vop1, {.src0 = src});
    EXPECT_EQ(decoder->decode_window(words, 0).succeeded(), src >= 256) << src;
  }
}

TEST(Cdna3DecodeTest, AccVgprMovesDoNotRenderPackedSourceModifiers) {
  const uint32_t words[] = {
      0xD3D9400Fu,
      0x18000080u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "v_accvgpr_write acc15, 0");
}

TEST(Cdna1DecodeTest, MfmaAccumulatorSourceHasCanonicalRegisterIdentity) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna1);
  ASSERT_NE(decoder, nullptr);
  for (uint16_t index : {0, 32, 252}) {
    const auto words = cdna1::build_vop3p_mfma(
        cdna1::kVMfmaF324x4x1f32Vop3pMfma,
        {.vdst = 64, .src0 = 256, .src1 = 272, .src2 = static_cast<uint16_t>(256 + index)});
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    const auto &source = *inst->src_operand(2);
    EXPECT_EQ(source.to_register_ref(), (RegisterRef{RegClass::ACC_VGPR, index, 4}));
    EXPECT_EQ(source.decoded_vgpr(),
              (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(256 + index), 4}));
    EXPECT_EQ(source.name(), std::format("acc[{}:{}]", index, index + 3));
    InstDefUse def_use(*inst, 64);
    EXPECT_TRUE(def_use.uses.contains({RegClass::ACC_VGPR, index, 4}));
    EXPECT_FALSE(def_use.uses.contains({RegClass::VGPR, index, 4}));
    EXPECT_TRUE(def_use.defs.contains({RegClass::ACC_VGPR, 64, 4}));
  }
}

TEST(Cdna1DecodeTest, MfmaAccumulatorCanonicalizationPreservesInlineConstants) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna1);
  ASSERT_NE(decoder, nullptr);
  for (uint16_t selector : {128, 192, 193, 208, 240, 248}) {
    const auto words =
        cdna1::build_vop3p_mfma(cdna1::kVMfmaF324x4x1f32Vop3pMfma,
                                {.vdst = 64, .src0 = 256, .src1 = 272, .src2 = selector});
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    const auto &source = *inst->src_operand(2);
    EXPECT_EQ(source.encoding_value(), selector);
    EXPECT_FALSE(source.to_register_ref());
    EXPECT_FALSE(source.decoded_vgpr());
  }
}

TEST(Cdna3DecodeTest, MfmaAccCdUsesAccumulatorRegisterClassForCAndD) {
  const uint32_t words[] = {
      0xD3E08088u,
      0x1E22A554u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "v_mfma_f32_32x32x8_bf16");
  EXPECT_EQ(inst->disassemble(),
            "v_mfma_f32_32x32x8_bf16 acc[136:151], acc[84:85], acc[82:83], acc[136:151]");

  InstDefUse def_use(*inst, 64);
  EXPECT_TRUE(def_use.defs.contains({RegClass::ACC_VGPR, 136, 16}));
  EXPECT_FALSE(def_use.defs.contains({RegClass::VGPR, 136, 16}));
  EXPECT_TRUE(def_use.uses.contains({RegClass::ACC_VGPR, 84, 2}));
  EXPECT_TRUE(def_use.uses.contains({RegClass::ACC_VGPR, 82, 2}));
  EXPECT_TRUE(def_use.uses.contains({RegClass::ACC_VGPR, 136, 16}));
  EXPECT_FALSE(def_use.uses.contains({RegClass::VGPR, 136, 16}));
}

TEST(Cdna1DecodeTest, MfmaReadsSelectedMultiplicandBanksAndAccumulatorTuple) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna1);
  ASSERT_NE(decoder, nullptr);
  for (unsigned banks = 0; banks < 4; ++banks) {
    SCOPED_TRACE(banks);
    const uint32_t words[] = {0xd3c50020, 0x05020900 | (banks << 27)};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    InstDefUse def_use(*inst, 64);
    EXPECT_TRUE(def_use.uses.contains({banks & 1 ? RegClass::ACC_VGPR : RegClass::VGPR, 0, 1}));
    EXPECT_TRUE(def_use.uses.contains({banks & 2 ? RegClass::ACC_VGPR : RegClass::VGPR, 4, 1}));
    EXPECT_TRUE(def_use.uses.contains({RegClass::ACC_VGPR, 64, 4}));
    EXPECT_TRUE(def_use.defs.contains({RegClass::ACC_VGPR, 32, 4}));
  }
}

TEST(Cdna3DecodeTest, MfmaAccBitsSelectIndependentMultiplicandBanks) {
  struct TestCase {
    uint32_t high_word;
    RegClass src0_class;
    RegClass src1_class;
  };
  constexpr TestCase cases[] = {
      {0x0E22A554u, RegClass::ACC_VGPR, RegClass::VGPR},
      {0x1622A554u, RegClass::VGPR, RegClass::ACC_VGPR},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(decoder, nullptr);
  for (const auto &tc : cases) {
    const uint32_t words[] = {0xD3E08088u, tc.high_word};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->mnemonic(), "v_mfma_f32_32x32x8_bf16");

    InstDefUse def_use(*inst, 64);
    EXPECT_TRUE(def_use.uses.contains({tc.src0_class, 84, 2})) << inst->disassemble();
    EXPECT_TRUE(def_use.uses.contains({tc.src1_class, 82, 2})) << inst->disassemble();
  }
}

TEST(Cdna3DecodeTest, MfmaAccCdPreservesInlineConstantSrc2) {
  const uint32_t words[] = {
      0xD3E08088u,
      0x1A02A554u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "v_mfma_f32_32x32x8_bf16");
  EXPECT_EQ(inst->disassemble(), "v_mfma_f32_32x32x8_bf16 acc[136:151], acc[84:85], acc[82:83], 0");
}

TEST(Cdna2DecodeTest, MemoryAccBitSelectsAccumulatorDestination) {
  struct TestCase {
    const char *mnemonic;
    std::array<uint32_t, 2> vgpr_words;
    std::array<uint32_t, 2> accvgpr_words;
    uint8_t width;
  };
  constexpr TestCase cases[] = {
      {"global_load_dword", {0xDC508000u, 0x057F0002u}, {0xDC508000u, 0x05FF0002u}, 1},
      {"scratch_load_dword", {0xDC504000u, 0x05020000u}, {0xDC504000u, 0x05820000u}, 1},
      {"image_load", {0xF0000100u, 0x00020502u}, {0xF0010100u, 0x00020502u}, 1},
      {"image_load", {0xF0000F00u, 0x00020502u}, {0xF0010F00u, 0x00020502u}, 4},
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna2);
  ASSERT_NE(decoder, nullptr);
  for (const auto &tc : cases) {
    std::unique_ptr<Instruction> vgpr_inst(decode_valid(*decoder, tc.vgpr_words.data()));
    ASSERT_NE(vgpr_inst, nullptr) << tc.mnemonic;
    ASSERT_EQ(vgpr_inst->mnemonic(), tc.mnemonic);
    const auto vgpr_dst = vgpr_inst->dst_operand(0)->to_register_ref();
    ASSERT_TRUE(vgpr_dst.has_value()) << vgpr_inst->disassemble();
    EXPECT_EQ(*vgpr_dst, (RegisterRef{RegClass::VGPR, 5, tc.width})) << vgpr_inst->disassemble();

    std::unique_ptr<Instruction> accvgpr_inst(decode_valid(*decoder, tc.accvgpr_words.data()));
    ASSERT_NE(accvgpr_inst, nullptr) << tc.mnemonic;
    ASSERT_EQ(accvgpr_inst->mnemonic(), tc.mnemonic);
    const auto accvgpr_dst = accvgpr_inst->dst_operand(0)->to_register_ref();
    ASSERT_TRUE(accvgpr_dst.has_value()) << accvgpr_inst->disassemble();
    EXPECT_EQ(*accvgpr_dst, (RegisterRef{RegClass::ACC_VGPR, 5, tc.width}))
        << accvgpr_inst->disassemble();
  }
}

TEST(Gfx1250DecodeTest, FmamkF64ConsumesThreeDwords) {
  const uint32_t words[] = {
      0x46040504u, // v_fmamk_f64 v[2:3], v[4:5], 0xc1f0000000000000, v[2:3]
      0x00000000u,
      0xC1F00000u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "v_fmamk_f64_e32");
  EXPECT_EQ(inst->size(), sizeof(words));

  const std::string disasm = inst->disassemble();
  EXPECT_NE(disasm.find("0xc1f0000000000000"), std::string::npos) << disasm;
}

TEST(Gfx1250DecodeTest, FmaakF64ConsumesThreeDwords) {
  const uint32_t words[] = {
      0x48040504u, // v_fmaak_f64 v[2:3], v[4:5], v[2:3], 0xc1f0000000000000
      0x00000000u,
      0xC1F00000u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "v_fmaak_f64_e32");
  EXPECT_EQ(inst->size(), sizeof(words));
  EXPECT_EQ(inst->disassemble(), "v_fmaak_f64_e32 v[2:3], v[4:5], v[2:3], 0xc1f0000000000000");
}

TEST(Gfx1250DecodeTest, Vop3True16DestinationUsesFullEightBitVgprIndex) {
  const uint32_t words[] = {
      0xD7620086u,
      0x02030CFFu,
      0x000000FFu,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "v_and_b16");
  EXPECT_EQ(inst->size(), sizeof(words));
  EXPECT_EQ(inst->disassemble(), "v_and_b16 v134.l, 0xff, v134.l");
}

TEST(Gfx1250DecodeTest, FlatVaddrWidthFollowsSaddrMode) {
  // LLVM disassembles these words as flat_load_b64 v[2:3], v1, s[6:7].
  const uint32_t saddr_words[] = {
      0xEC054006u,
      0x00000002u,
      0x00000001u,
  };
  // The same instruction with SADDR disabled uses a 64-bit vector address.
  const uint32_t vector_only_words[] = {
      0xEC05407Cu,
      0x00000002u,
      0x00000001u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);

  std::unique_ptr<Instruction> saddr_inst(decode_valid(*decoder, saddr_words));
  ASSERT_NE(saddr_inst, nullptr);
  EXPECT_EQ(saddr_inst->mnemonic(), "flat_load_b64");
  EXPECT_EQ(saddr_inst->disassemble(), "flat_load_b64 v[2:3], v1, s[6:7]");
  // vaddr + saddr + fieldless OPR_GPUMEM memory operand (counted but currently
  // to_register_ref() == nullopt).
  EXPECT_EQ(saddr_inst->num_src_operands(), 3);
  {
    int fieldless_srcs = 0;
    for (int i = 0; i < saddr_inst->num_src_operands(); ++i) {
      if (saddr_inst->src_operand(i)->is_fieldless()) {
        ++fieldless_srcs;
        EXPECT_FALSE(saddr_inst->src_operand(i)->to_register_ref());
      }
    }
    EXPECT_EQ(fieldless_srcs, 1);
  }
  InstDefUse saddr_def_use(*saddr_inst, 64);
  EXPECT_TRUE(saddr_def_use.uses.contains({RegClass::VGPR, 1, 1}));
  EXPECT_FALSE(saddr_def_use.uses.contains({RegClass::VGPR, 1, 2}));
  EXPECT_TRUE(saddr_def_use.uses.contains({RegClass::SGPR, 6, 2}));

  std::unique_ptr<Instruction> vector_only_inst(decode_valid(*decoder, vector_only_words));
  ASSERT_NE(vector_only_inst, nullptr);
  EXPECT_EQ(vector_only_inst->mnemonic(), "flat_load_b64");
  EXPECT_EQ(vector_only_inst->num_src_operands(), 2); // vaddr + gpumem
  InstDefUse vector_only_def_use(*vector_only_inst, 64);
  EXPECT_TRUE(vector_only_def_use.uses.contains({RegClass::VGPR, 1, 2}));
  EXPECT_FALSE(vector_only_def_use.uses.contains({RegClass::SGPR, 124, 1}));
  EXPECT_FALSE(vector_only_def_use.uses.contains({RegClass::SGPR, 124, 2}));
}

TEST(Gfx1250DecodeTest, GlobalVaddrWidthFollowsSaddrMode) {
  // LLVM disassembles these words as global_load_b64 v[2:3], v10, s[6:7].
  const uint32_t saddr_words[] = {
      0xEE054006u,
      0x00000002u,
      0x0000000Au,
  };
  // The same instruction with SADDR disabled uses a 64-bit vector address.
  const uint32_t vector_only_words[] = {
      0xEE05407Cu,
      0x00000002u,
      0x0000000Au,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);

  std::unique_ptr<Instruction> saddr_inst(decode_valid(*decoder, saddr_words));
  ASSERT_NE(saddr_inst, nullptr);
  EXPECT_EQ(saddr_inst->mnemonic(), "global_load_b64");
  EXPECT_EQ(saddr_inst->disassemble(), "global_load_b64 v[2:3], v10, s[6:7]");
  // vaddr + saddr + fieldless OPR_GPUMEM memory operand (counted but currently
  // to_register_ref() == nullopt).
  EXPECT_EQ(saddr_inst->num_src_operands(), 3);
  {
    int fieldless_srcs = 0;
    for (int i = 0; i < saddr_inst->num_src_operands(); ++i) {
      if (saddr_inst->src_operand(i)->is_fieldless()) {
        ++fieldless_srcs;
        EXPECT_FALSE(saddr_inst->src_operand(i)->to_register_ref());
      }
    }
    EXPECT_EQ(fieldless_srcs, 1);
  }
  InstDefUse saddr_def_use(*saddr_inst, 64);
  EXPECT_TRUE(saddr_def_use.uses.contains({RegClass::VGPR, 10, 1}));
  EXPECT_FALSE(saddr_def_use.uses.contains({RegClass::VGPR, 10, 2}));
  EXPECT_TRUE(saddr_def_use.uses.contains({RegClass::SGPR, 6, 2}));

  std::unique_ptr<Instruction> vector_only_inst(decode_valid(*decoder, vector_only_words));
  ASSERT_NE(vector_only_inst, nullptr);
  EXPECT_EQ(vector_only_inst->mnemonic(), "global_load_b64");
  EXPECT_EQ(vector_only_inst->num_src_operands(), 2); // vaddr + gpumem
  InstDefUse vector_only_def_use(*vector_only_inst, 64);
  EXPECT_TRUE(vector_only_def_use.uses.contains({RegClass::VGPR, 10, 2}));
  EXPECT_FALSE(vector_only_def_use.uses.contains({RegClass::SGPR, 124, 1}));
  EXPECT_FALSE(vector_only_def_use.uses.contains({RegClass::SGPR, 124, 2}));
}

TEST(Gfx1250DecodeTest, GlobalStoreUsesScalarOffsetVaddrWidth) {
  // LLVM disassembles these words as global_store_b64 v10, v[2:3], s[6:7].
  const uint32_t words[] = {
      0xEE06C006u,
      0x01000000u,
      0x0000000Au,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "global_store_b64");
  EXPECT_EQ(inst->disassemble(), "global_store_b64 v10, v[2:3], s[6:7]");
  InstDefUse def_use(*inst, 64);
  EXPECT_TRUE(def_use.uses.contains({RegClass::VGPR, 10, 1}));
  EXPECT_FALSE(def_use.uses.contains({RegClass::VGPR, 10, 2}));
}

TEST(Gfx1250DecodeTest, Vop3CompareWritesSingleScalarMaskRegister) {
  const uint32_t words[] = {
      0xD44C0002u, // v_cmp_gt_u32 s2, s5, v12
      0x02021805u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "v_cmp_gt_u32");
  EXPECT_EQ(inst->size(), sizeof(words));

  const std::string disasm = inst->disassemble();
  EXPECT_NE(disasm.find("s2"), std::string::npos) << disasm;
  EXPECT_EQ(disasm.find("s[2:3]"), std::string::npos) << disasm;

  InstDefUse def_use(*inst, 64);
  EXPECT_TRUE(def_use.defs.contains({RegClass::SGPR, 2, 1}));
  EXPECT_FALSE(def_use.defs.contains({RegClass::SGPR, 3, 1}));
}

TEST(Cdna4DecodeTest, FlatOpcodesRequireTheirDocumentedSegment) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  // LOAD_DWORD exists in all three segments. ATOMIC_ADD has no scratch form.
  for (unsigned segment = 0; segment < 4; ++segment) {
    SCOPED_TRACE(segment);
    const uint32_t load[] = {0xdc500000u | (segment << 14), 0x007f0000u};
    EXPECT_EQ(decode_fails(*decoder, load), segment == 3);
    const uint32_t atomic[] = {0xdd080000u | (segment << 14), 0x007f0000u};
    EXPECT_EQ(decode_fails(*decoder, atomic), segment == 1 || segment == 3);
  }
}

TEST(Cdna4DecodeTest, MfmaF8f6f4DecodesStandaloneVop3pSuffix) {
  const uint32_t words[] = {
      0xD3AD0024u,
      0x0492F572u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "v_mfma_f32_16x16x128_f8f6f4");
  EXPECT_EQ(inst->size(), sizeof(words));

  InstDefUse def_use(*inst, 64);
  EXPECT_TRUE(def_use.defs.contains({RegClass::VGPR, 36, 4}));
}

TEST(Cdna4DecodeTest, MfmaF8f6f4SourceWidthsFollowFormatSelectors) {
  struct FormatCase {
    uint32_t format;
    uint8_t register_count;
  };
  constexpr std::array cases = {
      FormatCase{0, 8}, // FP8
      FormatCase{2, 6}, // FP6
      FormatCase{4, 4}, // FP4
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);

  for (const auto &[format, register_count] : cases) {
    const uint32_t words[] = {
        0xD3AD0024u | (format << 8),
        0x00024100u | (format << 29),
    };
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->mnemonic(), "v_mfma_f32_16x16x128_f8f6f4");

    InstDefUse def_use(*inst, 64);
    EXPECT_TRUE(def_use.uses.contains({RegClass::VGPR, 0, register_count}));
    EXPECT_FALSE(
        def_use.uses.contains({RegClass::VGPR, 0, static_cast<uint8_t>(register_count + 1)}));
    EXPECT_TRUE(def_use.uses.contains({RegClass::VGPR, 32, register_count}));
    EXPECT_FALSE(
        def_use.uses.contains({RegClass::VGPR, 32, static_cast<uint8_t>(register_count + 1)}));
  }
}

TEST(Cdna4DecodeTest, MfmaScaleF8f6f4ConsumesVop3px2Prefix) {
  const uint32_t words[] = {
      0xD3AC0000u,
      0x0002C360u,
      0xD3AD0C40u,
      0x84822100u,
  };

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->mnemonic(), "v_mfma_scale_f32_16x16x128_f8f6f4");
  EXPECT_EQ(inst->size(), sizeof(words));
  EXPECT_EQ(inst->num_src_operands(), 5);
}

// v_accvgpr_read's 9-bit src0 field encodes accumulator N as 256 + N, which the
// decoder shifts into the OPR_SRC_ACCVGPR range [768, 1023]. A raw field below 256 is
// malformed and must be left unshifted; adding the shift pushes it into [512, 767],
// which vgpr_index() reads directly as an out-of-range physical VGPR. word[0] is fixed
// (opcode + vdst=v3); word[1]'s low bits carry src0 (base 0x18000000 | 256 reproduces
// the known-good "a0" encoding). CDNA3 and CDNA4 both generate the shift. Reverting
// its `>= 256` guard makes these malformed cases resolve to 512, 517, 640, and 767.
TEST(AccVgprSrcCanonicalizationTest, MalformedRawSrcBelow256StaysInUnifiedRange) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (uint32_t raw : {0u, 5u, 128u, 255u}) {
      const uint32_t words[] = {0xD3D84003u, 0x18000000u | raw};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
      ASSERT_NE(inst, nullptr);
      EXPECT_EQ(inst->mnemonic(), "v_accvgpr_read");
      ASSERT_EQ(inst->num_src_operands(), 1);
      const Operand *src0 = inst->src_operand(0);
      ASSERT_NE(src0, nullptr);
      EXPECT_EQ(src0->encoding_value(), static_cast<int>(raw))
          << "arch=" << arch << " raw src0 " << raw << " was canonicalized in place";
      EXPECT_LT(src0->encoding_value(), 512)
          << "arch=" << arch << " raw src0 " << raw << " escaped into [512, 767]";
    }
  }
}

// A legal accumulator field (256 + N) resolves to the unified AccVGPR index 256 + N.
TEST(AccVgprSrcCanonicalizationTest, LegalRawSrcResolvesToUnifiedAccIndex) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (uint32_t n : {0u, 1u, 63u}) {
      const uint32_t words[] = {0xD3D84003u, 0x18000000u | (256u + n)};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
      ASSERT_NE(inst, nullptr);
      EXPECT_EQ(inst->mnemonic(), "v_accvgpr_read");
      ASSERT_EQ(inst->num_src_operands(), 1);
      const Operand *src0 = inst->src_operand(0);
      ASSERT_NE(src0, nullptr);
      EXPECT_EQ(src0->unified_vgpr_index(), 256u + n);
    }
  }
}

TEST(Cdna4DecodeTest, RejectsVop3px2PrefixWithoutMfmaSuffix) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);

  const uint32_t unrelated_opcode[] = {
      0xD3AC0000u,
      0x00000000u,
      0xD3AC0000u,
      0x00000000u,
  };
  EXPECT_TRUE(decode_fails(*decoder, unrelated_opcode));

  const uint32_t wrong_encoding[] = {
      0xD3AC0000u,
      0x00000000u,
      0xD32D0000u,
      0x00000000u,
  };
  EXPECT_TRUE(decode_fails(*decoder, wrong_encoding));
}

} // namespace
