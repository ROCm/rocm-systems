// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "decode_test_util.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/amdhsa_metadata.h"
#include "rocjitsu/code/analysis/control_flow.h"
#include "rocjitsu/code/analysis/liveness.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/builders/smem_builders.h"
#include "rocjitsu/code/builders/spill_builders.h"
#include "rocjitsu/code/builders/vector_builders.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/code/patch/code_object_patcher.h"
#include "rocjitsu/code/patch/entry_prologue.h"
#include "rocjitsu/code/patch/kernarg_extension.h"
#include "rocjitsu/code/patch/probe_clobber.h"
#include "rocjitsu/code/patch/trampoline_builder.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/cdna3/sgpr_layout.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/arch/amdgpu/shared/vgpr_msb.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/register_set.h"
#include "rocjitsu/isa/target_registry.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"

#include "../amdgpu_elf_test_support.h"
#include "../amdhsa_metadata_test_util.h"
#include "../dbi/dbi_sim.h"
#include "../dbi_test_util.h"
#include "../instrumentor_test_access.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace {

using namespace rocjitsu::test;

//==============================================================================
// Synthetic Instruction subclass for fast validator unit tests.
//==============================================================================

class TestInstruction : public Instruction {
public:
  TestInstruction(std::string_view mnemonic, int size, uint64_t flags,
                  std::optional<int64_t> branch_delta, const uint32_t *raw_enc,
                  amdgpu::Operation operation = amdgpu::Operation::Unknown)
      : Instruction(mnemonic, nullptr), branch_delta_(branch_delta) {
    size_ = size;
    flags_ = flags;
    set_amdgpu_operation(operation);
    raw_encoding_ = raw_enc;
  }
  std::optional<int64_t> branch_offset_bytes() const override { return branch_delta_; }

private:
  std::optional<int64_t> branch_delta_;
};

std::vector<uint8_t> dummy_text(size_t size = 16) { return std::vector<uint8_t>(size, 0xCC); }

//==============================================================================
// Section 1: validate_anchor (synthetic)
//==============================================================================

TEST(Validator, AcceptsFourByteRelocatable) {
  static constexpr uint32_t kRaw = 0xDEADBEEFu;
  TestInstruction anchor("v_add_f32_e32", 4, /*flags=*/0, std::nullopt, &kRaw);
  auto text = dummy_text();
  InstrumentationPoint pt;

  std::string err;
  auto site =
      validate_anchor(anchor, /*anchor_offset=*/0, text, pt, rocjitsu::IsaFamily::Cdna4, &err);
  ASSERT_TRUE(site.has_value()) << err;
  EXPECT_EQ(site->original_size, 4u);
  EXPECT_EQ(site->original_bytes.size(), 4u);
  EXPECT_EQ(site->mnemonic, "v_add_f32_e32");
  EXPECT_EQ(site->anchor_offset, 0u);
}

TEST(Validator, AcceptsEightByteRelocatable) {
  static constexpr uint32_t kRaw[2] = {0xDEADBEEFu, 0xCAFEF00Du};
  TestInstruction anchor("buffer_load_dword", 8, /*flags=*/0, std::nullopt, kRaw);
  auto text = dummy_text();
  InstrumentationPoint pt;

  std::string err;
  auto site = validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err);
  ASSERT_TRUE(site.has_value()) << err;
  EXPECT_EQ(site->original_size, 8u);
  EXPECT_EQ(site->original_bytes.size(), 8u);
}

TEST(Validator, RejectsNonZeroFilterFlags) {
  static constexpr uint32_t kRaw = 0xDEADBEEFu;
  TestInstruction anchor("v_add_f32_e32", 4, 0, std::nullopt, &kRaw);
  auto text = dummy_text();
  InstrumentationPoint pt;
  pt.filter_flags = 1;
  std::string err;
  EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value());
  EXPECT_FALSE(err.empty());
}

TEST(Validator, RejectsControlFlowFlags) {
  static constexpr uint32_t kRaw = 0xCAFEBABEu;
  auto text = dummy_text();
  InstrumentationPoint pt;

  const std::array<std::pair<const char *, uint64_t>, 5> cases = {{
      {"BRANCH", BRANCH},
      {"COND_BRANCH", COND_BRANCH},
      {"INDIRECT_BRANCH", INDIRECT_BRANCH},
      {"INDIRECT_CALL", INDIRECT_CALL},
      {"PROGRAM_TERMINATOR", PROGRAM_TERMINATOR},
  }};
  for (auto [name, flag] : cases) {
    TestInstruction anchor("test_inst", 4, flag, std::nullopt, &kRaw);
    std::string err;
    EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value())
        << "flag " << name << " should be rejected";
    EXPECT_FALSE(err.empty());
  }
}

TEST(Validator, RejectsNonNullBranchOffsetBytes) {
  static constexpr uint32_t kRaw = 0xCAFEBABEu;
  TestInstruction anchor("s_cbranch_scc0", 4, /*flags=*/0, /*branch_delta=*/42, &kRaw);
  auto text = dummy_text();
  InstrumentationPoint pt;
  std::string err;
  EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value());
  EXPECT_FALSE(err.empty());
}

TEST(Validator, RejectsNullRawEncoding) {
  TestInstruction anchor("opaque", 4, /*flags=*/0, std::nullopt, /*raw_enc=*/nullptr);
  auto text = dummy_text();
  InstrumentationPoint pt;
  std::string err;
  EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value());
  EXPECT_FALSE(err.empty());
}

TEST(Validator, RejectsUnsupportedSize) {
  static constexpr uint32_t kRaw[4] = {};
  TestInstruction anchor("hypothetical_16byte", 16, 0, std::nullopt, kRaw);
  auto text = dummy_text();
  InstrumentationPoint pt;
  std::string err;
  EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value());
  EXPECT_FALSE(err.empty());
}

TEST(Validator, RejectsUnalignedOffset) {
  static constexpr uint32_t kRaw = 0xDEADBEEFu;
  TestInstruction anchor("v_add_f32_e32", 4, 0, std::nullopt, &kRaw);
  auto text = dummy_text();
  InstrumentationPoint pt;
  std::string err;
  EXPECT_FALSE(
      validate_anchor(anchor, /*anchor_offset=*/2, text, pt, rocjitsu::IsaFamily::Cdna4, &err)
          .has_value());
  EXPECT_FALSE(err.empty());
}

TEST(Validator, RejectsOutOfBoundsOffset) {
  static constexpr uint32_t kRaw[3] = {};
  for (const int size : {8, 12}) {
    SCOPED_TRACE(size);
    TestInstruction anchor("load", size, 0, std::nullopt, kRaw);
    const std::vector<uint8_t> text = dummy_text(size);
    std::string error;
    EXPECT_FALSE(validate_anchor(anchor, 4, text, {}, rocjitsu::IsaFamily::Rdna4, &error));
    EXPECT_NE(error.find("extends past end"), std::string::npos) << error;
  }
}

TEST(Validator, RejectsOffsetThatWouldOverflow) {
  // Pure predicate: huge offset must fail closed, not wrap the bounds check.
  static constexpr uint32_t kRaw = 0xDEADBEEFu;
  TestInstruction anchor("v_add_f32_e32", 4, 0, std::nullopt, &kRaw);
  auto text = dummy_text();
  // UINT64_MAX - 3 is dword aligned (UINT64_MAX = 2^64 - 1 ≡ 3 mod 4) and
  // anchor_offset + 4 would wrap to 0 with the old additive check.
  const uint64_t huge_offset = std::numeric_limits<uint64_t>::max() - 3;
  std::string err;
  EXPECT_FALSE(is_relocatable_anchor(anchor, huge_offset, text, rocjitsu::IsaFamily::Cdna4, &err));
  EXPECT_FALSE(err.empty());
}

TEST(Validator, RejectsReservedBlockBoundaryKinds) {
  static constexpr uint32_t kRaw = 0xDEADBEEFu;
  TestInstruction anchor("v_add_f32_e32", 4, 0, std::nullopt, &kRaw);
  const std::vector<uint8_t> text = dummy_text();

  for (const InstrumentationKind kind :
       {InstrumentationKind::BlockEntry, InstrumentationKind::BlockExit}) {
    const InstrumentationPoint pt = {.kind = kind, .probe_symbol = {}, .probe_args = {}};
    std::string err;
    EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value())
        << "reserved block boundary must be rejected";
    EXPECT_NE(err.find("kind must be BeforeInst, AfterInst, KernelEntry, or KernelExit"),
              std::string::npos);
  }
}

TEST(Validator, AfterInstRequiresACallableProbe) {
  constexpr uint32_t raw = 0xDEADBEEF;
  TestInstruction anchor("v_add_f32_e32", 4, 0, std::nullopt, &raw);
  const InstrumentationPoint point = {
      .kind = InstrumentationKind::AfterInst, .probe_symbol = {}, .probe_args = {}};
  std::string error;
  EXPECT_FALSE(validate_anchor(anchor, 0, dummy_text(), point, rocjitsu::IsaFamily::Cdna4, &error));
  EXPECT_NE(error.find("AfterInst requires a callable probe"), std::string::npos);
}

TEST(Validator, AfterInstRejectsBankSelectionAndMissingHwregOperands) {
  constexpr uint32_t raw = 0xDEADBEEF;
  const std::vector<uint8_t> text = dummy_text();
  for (const char *name : {"s_set_vgpr_msb", "s_setreg_b32", "s_setreg_imm32_b32"}) {
    TestInstruction anchor(name, 4, 0, std::nullopt, &raw);
    const InstrumentationPoint point = {.kind = InstrumentationKind::AfterInst,
                                        .probe_obj =
                                            reinterpret_cast<const AmdGpuCodeObject *>(0x1),
                                        .probe_symbol = "after",
                                        .probe_args = {}};
    std::string error;
    EXPECT_FALSE(validate_anchor(anchor, 0, text, point, rocjitsu::IsaFamily::Cdna5, &error));
    EXPECT_NE(error.find("bank selection"), std::string::npos);
  }
}

TEST(Validator, AfterInstRejectsEnablingGprIndexing) {
  const std::array<uint32_t, 1> words =
      cdna4::build_sopc(cdna4::kSSetGprIdxOnSopc, {.ssrc0 = 5, .ssrc1 = 8});
  const std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, words.data()));
  ASSERT_NE(anchor, nullptr);
  ASSERT_EQ(anchor->mnemonic(), "s_set_gpr_idx_on");
  const std::span<const uint8_t> text(reinterpret_cast<const uint8_t *>(words.data()),
                                      sizeof(words));
  for (const InstrumentationKind kind :
       {InstrumentationKind::BeforeInst, InstrumentationKind::AfterInst}) {
    const InstrumentationPoint point = {.kind = kind,
                                        .probe_obj =
                                            reinterpret_cast<const AmdGpuCodeObject *>(0x1),
                                        .probe_symbol = "after",
                                        .probe_args = {}};
    std::string error;
    EXPECT_EQ(
        validate_anchor(*anchor, 0, text, point, rocjitsu::IsaFamily::Cdna4, &error).has_value(),
        kind == InstrumentationKind::BeforeInst);
    if (kind == InstrumentationKind::AfterInst) {
      EXPECT_NE(error.find("GPR indexing"), std::string::npos);
    }
  }
}

TEST(Validator, AfterInstQualifiesGprIndexModeWritesByArchitectureSliceAndLiteral) {
  constexpr uint16_t kOtherHwreg = 2;
  constexpr uint16_t kModeBit26 = amdgpu::MODE_HWREG | (26u << 6);
  constexpr uint16_t kModeBit27 = amdgpu::MODE_HWREG | (27u << 6);
  constexpr uint16_t kModeBits26And27 = amdgpu::MODE_HWREG | (26u << 6) | (1u << 11);
  const InstrumentationPoint point = {.kind = InstrumentationKind::AfterInst,
                                      .probe_obj = reinterpret_cast<const AmdGpuCodeObject *>(0x1),
                                      .probe_symbol = "after",
                                      .probe_args = {}};
  for (const rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    const std::unique_ptr<Decoder> decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (const uint16_t hwreg : {kOtherHwreg, kModeBit26, kModeBit27, kModeBits26And27}) {
      for (const bool immediate : {false, true}) {
        for (const uint32_t literal : {0u, 1u, 2u}) {
          std::array<uint32_t, 2> words = {0, literal};
          if (arch == rocjitsu::IsaFamily::Cdna4) {
            words[0] =
                cdna4::build_sopk(immediate ? cdna4::kSSetregImm32B32Sopk : cdna4::kSSetregB32Sopk,
                                  {.simm16 = hwreg})[0];
          } else if (arch == rocjitsu::IsaFamily::Rdna4) {
            words[0] =
                rdna4::build_sopk(immediate ? rdna4::kSSetregImm32B32Sopk : rdna4::kSSetregB32Sopk,
                                  {.simm16 = hwreg})[0];
          } else {
            words[0] =
                cdna5::build_sopk(immediate ? cdna5::kSSetregImm32B32Sopk : cdna5::kSSetregB32Sopk,
                                  {.simm16 = hwreg})[0];
          }
          const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, words.data()));
          ASSERT_NE(anchor, nullptr);
          const std::span<const uint8_t> text(reinterpret_cast<const uint8_t *>(words.data()),
                                              sizeof(words));
          const bool overlaps = hwreg == kModeBit27 || hwreg == kModeBits26And27;
          const uint32_t enable_mask = hwreg == kModeBit27 ? 1u : 2u;
          const bool enables = arch == rocjitsu::IsaFamily::Cdna4 && overlaps &&
                               (!immediate || (literal & enable_mask) != 0);
          SCOPED_TRACE(::testing::Message() << arch << " hwreg=" << hwreg << " immediate="
                                            << immediate << " literal=" << literal);
          std::string error;
          // Disable gfx1250's unrelated full-MODE bank clobber to isolate indexing.
          EXPECT_EQ(validate_anchor(*anchor, 0, text, point, arch, &error, false).has_value(),
                    !enables)
              << error;
          if (enables) {
            EXPECT_NE(error.find("GPR indexing"), std::string::npos);
          }
        }
      }
    }
  }
}

TEST(Validator, AfterInstReadsTheModeLiteralAtTheExplicitOffset) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const uint32_t setreg = cdna4::build_sopk(cdna4::kSSetregImm32B32Sopk,
                                            {.simm16 = amdgpu::MODE_HWREG | (27u << 6)})[0];
  const std::unique_ptr<Decoder> decoder = Decoder::create(kArch);
  ASSERT_NE(decoder, nullptr);
  for (const uint32_t literal : {0u, 1u}) {
    const std::array<uint32_t, 4> words = {0, literal ^ 1u, setreg, literal};
    // Direct decoder calls default src_loc to zero even for this byte-8 anchor.
    const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, words.data() + 2));
    ASSERT_NE(anchor, nullptr);
    ASSERT_EQ(anchor->src_loc(), 0u);
    const std::span<const uint8_t> text(reinterpret_cast<const uint8_t *>(words.data()),
                                        sizeof(words));
    const InstrumentationPoint point = {.anchor_offset = 8,
                                        .kind = InstrumentationKind::AfterInst,
                                        .probe_obj =
                                            reinterpret_cast<const AmdGpuCodeObject *>(0x1),
                                        .probe_symbol = "after",
                                        .probe_args = {}};
    std::string error;
    EXPECT_EQ(validate_anchor(*anchor, 8, text, point, kArch, &error).has_value(), literal == 0)
        << error;
  }
}

TEST(Validator, AfterInstRejectsVskipEnable) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const std::unique_ptr<Decoder> decoder = Decoder::create(kArch);
  ASSERT_NE(decoder, nullptr);
  for (const bool setreg : {false, true}) {
    for (const uint32_t enabled : {0u, 1u}) {
      const std::array<uint32_t, 2> words = {
          setreg
              ? cdna4::build_sopk(cdna4::kSSetregImm32B32Sopk,
                                  {.simm16 = amdgpu::MODE_HWREG | (28u << 6)})[0]
              : cdna4::build_sopc(cdna4::kSSetvskipSopc,
                                  {.ssrc0 = static_cast<uint8_t>(128 + enabled), .ssrc1 = 128})[0],
          enabled};
      const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, words.data()));
      ASSERT_NE(anchor, nullptr);
      const std::span<const uint8_t> text(reinterpret_cast<const uint8_t *>(words.data()),
                                          sizeof(words));
      const InstrumentationPoint point = {.kind = InstrumentationKind::AfterInst,
                                          .probe_obj =
                                              reinterpret_cast<const AmdGpuCodeObject *>(0x1),
                                          .probe_symbol = "after",
                                          .probe_args = {}};
      std::string error;
      EXPECT_EQ(validate_anchor(*anchor, 0, text, point, kArch, &error).has_value(), enabled == 0)
          << error;
    }
  }
}

TEST(Validator, AfterInstRejectsHaltingAndAmbiguousDeallocationMessages) {
  for (const rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                                         rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    const std::unique_ptr<Decoder> decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (const bool halt : {false, true}) {
      for (const uint16_t message : {uint16_t{1}, uint16_t{3}, uint16_t{0x103}}) {
        const uint32_t word = rdna4::build_sopp(
            halt ? rdna4::kSSendmsghaltSopp : rdna4::kSSendmsgSopp, {.simm16 = message})[0];
        const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, &word));
        ASSERT_NE(anchor, nullptr);
        const std::span<const uint8_t> text(reinterpret_cast<const uint8_t *>(&word), sizeof(word));
        const InstrumentationPoint point = {.kind = InstrumentationKind::AfterInst,
                                            .probe_obj =
                                                reinterpret_cast<const AmdGpuCodeObject *>(0x1),
                                            .probe_symbol = "after",
                                            .probe_args = {}};
        std::string error;
        EXPECT_EQ(validate_anchor(*anchor, 0, text, point, arch, &error).has_value(), message == 1)
            << error;
      }
    }
  }
}

TEST(Validator, AfterInstRejectsDynamicVgprAllocation) {
  for (const rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    const std::unique_ptr<Decoder> decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (const uint8_t count : {uint8_t{128}, uint8_t{4}}) {
      const uint32_t word = rdna4::build_sop1(rdna4::kSAllocVgprSop1, {.ssrc0 = count})[0];
      const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, &word));
      ASSERT_NE(anchor, nullptr);
      const std::span<const uint8_t> text(reinterpret_cast<const uint8_t *>(&word), sizeof(word));
      const InstrumentationPoint point = {.kind = InstrumentationKind::AfterInst,
                                          .probe_obj =
                                              reinterpret_cast<const AmdGpuCodeObject *>(0x1),
                                          .probe_symbol = "after",
                                          .probe_args = {}};
      std::string error;
      EXPECT_FALSE(validate_anchor(*anchor, 0, text, point, arch, &error));
    }
  }
}

TEST(Validator, AfterInstRejectsUnprovenGprIndexModeWrites) {
  const InstrumentationPoint point = {.kind = InstrumentationKind::AfterInst,
                                      .probe_obj = reinterpret_cast<const AmdGpuCodeObject *>(0x1),
                                      .probe_symbol = "after",
                                      .probe_args = {}};
  const std::array<uint32_t, 2> words = {
      cdna4::build_sopk(cdna4::kSSetregImm32B32Sopk, {.simm16 = 1u | (27u << 6)})[0], 0};
  const std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, words.data()));
  ASSERT_NE(anchor, nullptr);
  const std::span<const uint8_t> missing_literal(reinterpret_cast<const uint8_t *>(words.data()),
                                                 sizeof(uint32_t));
  std::string error;
  EXPECT_FALSE(
      validate_anchor(*anchor, 0, missing_literal, point, rocjitsu::IsaFamily::Cdna4, &error));
  EXPECT_NE(error.find("GPR indexing"), std::string::npos);
  for (const auto &[name, operation] :
       {std::pair{"s_setreg_b32", amdgpu::Operation::S_SETREG_B32},
        {"s_setreg_imm32_b32", amdgpu::Operation::S_SETREG_IMM32_B32}}) {
    TestInstruction missing_hwreg(name, 4, 0, std::nullopt, words.data(), operation);
    error.clear();
    EXPECT_FALSE(validate_anchor(missing_hwreg, 0, missing_literal, point,
                                 rocjitsu::IsaFamily::Cdna4, &error));
    EXPECT_NE(error.find("GPR indexing"), std::string::npos);
  }
}

TEST(Validator, AfterInstRejectsVgprDeallocationOnSupportingArchitectures) {
  for (const rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    const std::unique_ptr<Decoder> decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (const uint16_t message : {uint16_t{1}, uint16_t{3}}) {
      const uint32_t word = arch == rocjitsu::IsaFamily::Cdna4
                                ? cdna4::build_sopp(cdna4::kSSendmsgSopp, {.simm16 = message})[0]
                                : rdna4::build_sopp(rdna4::kSSendmsgSopp, {.simm16 = message})[0];
      const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, &word));
      ASSERT_NE(anchor, nullptr);
      ASSERT_EQ(anchor->mnemonic(), "s_sendmsg");
      const std::span<const uint8_t> text(reinterpret_cast<const uint8_t *>(&word), sizeof(word));
      for (const InstrumentationKind kind :
           {InstrumentationKind::BeforeInst, InstrumentationKind::AfterInst}) {
        const InstrumentationPoint point = {.kind = kind,
                                            .probe_obj =
                                                reinterpret_cast<const AmdGpuCodeObject *>(0x1),
                                            .probe_symbol = "after",
                                            .probe_args = {}};
        const bool deallocates = arch != rocjitsu::IsaFamily::Cdna4 && message == 3 &&
                                 kind == InstrumentationKind::AfterInst;
        SCOPED_TRACE(::testing::Message()
                     << arch << " message=" << message << " kind=" << int(kind));
        std::string error;
        EXPECT_EQ(validate_anchor(*anchor, 0, text, point, arch, &error).has_value(), !deallocates);
        if (deallocates) {
          EXPECT_NE(error.find("deallocates VGPRs"), std::string::npos);
        }
      }
    }
  }
}

TEST(Validator, AfterInstQualifiesSetregByArchitectureHwregAndTargetCapability) {
  constexpr uint16_t kOtherHwreg = 2;
  constexpr uint16_t kModeBankBit = amdgpu::MODE_HWREG | (amdgpu::VGPR_MSB_MODE_SHIFT << 6);
  constexpr uint16_t kModeOutsideBankBit = amdgpu::MODE_HWREG | (25 << 6);
  const InstrumentationPoint point = {.kind = InstrumentationKind::AfterInst,
                                      .probe_obj = reinterpret_cast<const AmdGpuCodeObject *>(0x1),
                                      .probe_symbol = "after",
                                      .probe_args = {}};
  for (const rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    std::unique_ptr<Decoder> decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (const uint16_t hwreg : {kOtherHwreg, kModeBankBit, kModeOutsideBankBit}) {
      for (const bool immediate : {false, true}) {
        std::array<uint32_t, 2> words = {0, 1};
        if (arch == rocjitsu::IsaFamily::Cdna4) {
          words[0] =
              cdna4::build_sopk(immediate ? cdna4::kSSetregImm32B32Sopk : cdna4::kSSetregB32Sopk,
                                {.simm16 = hwreg})[0];
        } else if (arch == rocjitsu::IsaFamily::Rdna4) {
          words[0] =
              rdna4::build_sopk(immediate ? rdna4::kSSetregImm32B32Sopk : rdna4::kSSetregB32Sopk,
                                {.simm16 = hwreg})[0];
        } else {
          words[0] =
              cdna5::build_sopk(immediate ? cdna5::kSSetregImm32B32Sopk : cdna5::kSSetregB32Sopk,
                                {.simm16 = hwreg})[0];
        }
        const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, words.data()));
        ASSERT_NE(anchor, nullptr);
        const std::span<const uint8_t> text(reinterpret_cast<const uint8_t *>(words.data()),
                                            words.size() * sizeof(uint32_t));
        for (const bool fixup : {false, true}) {
          SCOPED_TRACE(::testing::Message() << arch << " hwreg=" << hwreg
                                            << " immediate=" << immediate << " fixup=" << fixup);
          const bool changes_bank = arch == rocjitsu::IsaFamily::Cdna5 && hwreg != kOtherHwreg &&
                                    (fixup || hwreg == kModeBankBit);
          std::string error;
          EXPECT_EQ(validate_anchor(*anchor, 0, text, point, arch, &error, fixup).has_value(),
                    !changes_bank)
              << error;
          if (changes_bank) {
            EXPECT_NE(error.find("bank selection"), std::string::npos);
          }
        }
      }
    }
  }
}

TEST(Validator, RejectsProbeObjWithoutSymbol) {
  static constexpr uint32_t kRaw = 0xDEADBEEFu;
  TestInstruction anchor("v_add_f32_e32", 4, 0, std::nullopt, &kRaw);
  auto text = dummy_text();
  InstrumentationPoint pt;
  static const AmdGpuCodeObject *kSentinel = reinterpret_cast<const AmdGpuCodeObject *>(0x1);
  pt.probe_obj = kSentinel; // symbol left empty

  std::string err;
  EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value());
  EXPECT_FALSE(err.empty());
}

TEST(Validator, RejectsProbeSymbolWithoutObj) {
  static constexpr uint32_t kRaw = 0xDEADBEEFu;
  TestInstruction anchor("v_add_f32_e32", 4, 0, std::nullopt, &kRaw);
  auto text = dummy_text();
  InstrumentationPoint pt;
  pt.probe_symbol = "my_probe"; // probe_obj left null

  std::string err;
  EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value());
  EXPECT_FALSE(err.empty());
}

TEST(Validator, AcceptsProbeObjWithSymbol) {
  static constexpr uint32_t kRaw = 0xDEADBEEFu;
  TestInstruction anchor("v_add_f32_e32", 4, 0, std::nullopt, &kRaw);
  auto text = dummy_text();
  InstrumentationPoint pt;
  static const AmdGpuCodeObject *kSentinel = reinterpret_cast<const AmdGpuCodeObject *>(0x1);
  pt.probe_obj = kSentinel;
  pt.probe_symbol = "my_probe";

  std::string err;
  EXPECT_TRUE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value())
      << err;
}

// The inline nop has no call envelope, so there is no mask to widen around one.
TEST(Validator, RejectsForceFullExecWithoutAProbe) {
  static constexpr uint32_t kRaw = 0xDEADBEEFu;
  TestInstruction anchor("v_add_f32_e32", 4, 0, std::nullopt, &kRaw);
  auto text = dummy_text();
  InstrumentationPoint pt;
  pt.force_full_exec = true;

  std::string err;
  EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value());
  EXPECT_NE(err.find("force_full_exec"), std::string::npos) << err;
}

TEST(Validator, RejectsPcRelativeOperationsIndependentlyOfDisplayName) {
  static constexpr uint32_t kRaw = 0xCAFEBABEu;
  auto text = dummy_text();
  InstrumentationPoint pt;

  struct Case {
    amdgpu::Operation operation;
    uint64_t flags;
  };
  constexpr Case kCases[] = {
      {amdgpu::Operation::S_GETPC_B64, READS_PC},  {amdgpu::Operation::S_CALL_B64, READS_PC},
      {amdgpu::Operation::S_SETPC_B64, 0},         {amdgpu::Operation::S_SWAPPC_B64, READS_PC},
      {amdgpu::Operation::S_GET_PC_I64, READS_PC}, {amdgpu::Operation::S_CALL_I64, READS_PC},
      {amdgpu::Operation::S_SET_PC_I64, 0},        {amdgpu::Operation::S_SWAP_PC_I64, READS_PC},
      {amdgpu::Operation::S_ADD_PC_I64, READS_PC}, {amdgpu::Operation::S_RFE_B64, 0},
      {amdgpu::Operation::S_RFE_I64, 0},           {amdgpu::Operation::S_RFE_RESTORE_B64, 0},
      {amdgpu::Operation::Unknown, READS_PC},
  };
  for (const Case &test_case : kCases) {
    TestInstruction anchor("arbitrary_display_name", 4, test_case.flags, std::nullopt, &kRaw,
                           test_case.operation);
    std::string err;
    EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Cdna4, &err).has_value())
        << "operation " << static_cast<unsigned>(test_case.operation) << " should be rejected";
    EXPECT_FALSE(err.empty());
  }
}

TEST(Validator, RejectsDecodedPcRelativePrefetches) {
  struct Case {
    rocjitsu::IsaFamily arch;
    std::array<uint32_t, 2> words;
  };
  const Case cases[] = {
      {rocjitsu::IsaFamily::Cdna5, cdna5::build_smem(cdna5::kSPrefetchInstPcRelSmem, {})},
      {rocjitsu::IsaFamily::Cdna5, cdna5::build_smem(cdna5::kSPrefetchDataPcRelSmem, {})},
      {rocjitsu::IsaFamily::Rdna4, rdna4::build_smem(rdna4::kSPrefetchInstPcRelSmem, {})},
      {rocjitsu::IsaFamily::Rdna4, rdna4::build_smem(rdna4::kSPrefetchDataPcRelSmem, {})},
  };
  for (const auto &test_case : cases) {
    SCOPED_TRACE(static_cast<int>(test_case.arch));
    auto decoder = Decoder::create(test_case.arch);
    ASSERT_NE(decoder, nullptr);
    auto decoded = decoder->decode(test_case.words.data());
    ASSERT_TRUE(decoded.succeeded());
    SCOPED_TRACE(decoded.value()->mnemonic());
    auto text = std::span(reinterpret_cast<const uint8_t *>(test_case.words.data()),
                          sizeof(test_case.words));
    std::string error;
    EXPECT_FALSE(is_relocatable_anchor(*decoded.value(), 0, text, test_case.arch, &error));
    EXPECT_FALSE(error.empty());
  }
}

TEST(Validator, RejectsSClauseAnchor) {
  static constexpr uint32_t kRaw = 0xBF850001u;
  TestInstruction anchor("s_clause", 4, /*flags=*/0, std::nullopt, &kRaw,
                         amdgpu::Operation::S_CLAUSE);
  auto text = dummy_text();
  InstrumentationPoint pt;

  std::string err;
  EXPECT_FALSE(validate_anchor(anchor, 0, text, pt, rocjitsu::IsaFamily::Rdna4, &err).has_value());
  EXPECT_NE(err.find("s_clause"), std::string::npos) << "error was: " << err;
}

// Reject a negative decoder size before the site records it as unsigned.
TEST(Validator, RejectsNegativeInstructionSize) {
  static constexpr uint32_t kRaw = 0xDEADBEEFu;
  TestInstruction anchor("v_add_f32_e32", /*size=*/-4, /*flags=*/0, std::nullopt, &kRaw);
  auto text = dummy_text();

  std::string err;
  EXPECT_FALSE(
      is_relocatable_anchor(anchor, /*anchor_offset=*/0, text, rocjitsu::IsaFamily::Cdna4, &err));
  EXPECT_NE(err.find("size must be 4, 8 or 12"), std::string::npos) << "error was: " << err;
}

//==============================================================================
// validate_inline_nop_plan
//
// This guardrail used to live in TrampolineBuilder. It now lives at the
// orchestrator boundary so the builder stays generic. Tests moved with it.
//==============================================================================

TEST(InlineNopGuardrail, RejectsNonCanonicalBody) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;

  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  static_assert(nop.succeeded());
  auto valid_plan = [&] {
    TrampolinePlan p;
    p.arch = kArch;
    p.anchor_offset = 0x100;
    p.original_size = 4;
    p.trampoline_offset = 0x200;
    p.return_target = 0x104;
    p.original_words.assign(1, 0xDEADBEEFu);
    p.before_items = {InlineAsmItem{{nop.value()}}};
    p.emit_original = true;
    return p;
  };

  // Sanity: the unmutated plan is accepted, so each sub-case below is
  // exercising exactly one guardrail dimension.
  ASSERT_TRUE(validate_inline_nop_plan(valid_plan()));

  // Extra before-item.
  {
    auto plan = valid_plan();
    plan.before_items.push_back(InlineAsmItem{{nop.value()}});
    std::string err;
    EXPECT_FALSE(validate_inline_nop_plan(plan, &err)) << "extra before-item must be rejected";
    EXPECT_FALSE(err.empty());
  }

  // Before-item that isn't s_nop 0.
  {
    auto plan = valid_plan();
    util::FailureOr<uint32_t> maybe_s_branch_10 = build_s_branch(0, kArch);
    ASSERT_TRUE(maybe_s_branch_10.succeeded());
    plan.before_items = {InlineAsmItem{{maybe_s_branch_10.value()}}};
    std::string err;
    EXPECT_FALSE(validate_inline_nop_plan(plan, &err))
        << "non-placeholder before-item must be rejected";
    EXPECT_FALSE(err.empty());
  }

  // Any after-item at all.
  {
    auto plan = valid_plan();
    plan.after_items.push_back(InlineAsmItem{{nop.value()}});
    std::string err;
    EXPECT_FALSE(validate_inline_nop_plan(plan, &err)) << "non-empty after_items must be rejected";
    EXPECT_FALSE(err.empty());
  }

  // emit_original = false.
  {
    auto plan = valid_plan();
    plan.emit_original = false;
    std::string err;
    EXPECT_FALSE(validate_inline_nop_plan(plan, &err)) << "emit_original = false must be rejected";
    EXPECT_FALSE(err.empty());
  }
}

//==============================================================================
// Section 2: make_trampoline_plan
//==============================================================================

TEST(MakeTrampolinePlan, UnsupportedArchitectureReturnsFailureWithoutThrowing) {
  ResolvedInstrumentationSite site;
  site.original_size = 4;
  site.original_bytes = {1, 2, 3, 4};
  std::string error;
  std::optional<TrampolinePlan> plan;
  plan = make_trampoline_plan(site, rocjitsu::IsaFamily::Rv32i, 0, &error);
  EXPECT_FALSE(plan.has_value());
  EXPECT_EQ(error, "Unimplemented instruction: s_nop for target architecture");
}

TEST(MakeTrampolinePlan, FillsCanonicalBodyAndCopiesSiteFields) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  ResolvedInstrumentationSite site;
  site.anchor_offset = 0x100;
  site.original_size = 8;
  site.original_bytes = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
  site.mnemonic = "buffer_load_dword";

  const uint64_t kTrampolineOffset = 0x400;
  std::optional<TrampolinePlan> maybe_plan = make_trampoline_plan(site, kArch, kTrampolineOffset);
  ASSERT_TRUE(maybe_plan.has_value());
  const TrampolinePlan &plan = *maybe_plan;

  EXPECT_EQ(plan.arch, kArch);
  EXPECT_EQ(plan.anchor_offset, 0x100u);
  EXPECT_EQ(plan.original_size, 8u);
  EXPECT_EQ(plan.trampoline_offset, kTrampolineOffset);
  EXPECT_EQ(plan.return_target, 0x108u);
  ASSERT_EQ(plan.original_words.size(), 2u);
  EXPECT_EQ(plan.original_words[0], 0x44332211u); // little-endian
  EXPECT_EQ(plan.original_words[1], 0x88776655u);
  ASSERT_EQ(plan.before_items.size(), 1u);
  ASSERT_EQ(plan.before_items[0].words.size(), 1u);
  util::FailureOr<uint32_t> maybe_s_nop = build_s_nop(0, kArch);
  ASSERT_TRUE(maybe_s_nop.succeeded());
  EXPECT_EQ(plan.before_items[0].words[0], maybe_s_nop.value());
  EXPECT_TRUE(plan.after_items.empty());
  EXPECT_TRUE(plan.emit_original);
}

//==============================================================================
// Section 3: Instrumentor integration tests (minimal in-memory gfx950/gfx1200 ELF)
//==============================================================================

// add_elf_name, align_up_for_test, make_gfx950_kernel_elf, make_gfx950_probe_elf,
// make_gfx1200_kernel_elf, make_gfx1200_probe_elf, section_words,
// patched_private_segment_size, and the kMov*/kProbe* opcode constants are shared
// via dbi_test_util.h (namespace rocjitsu::test). The make_gfx950_elf_with_*
// builders below are used only by this file.

// gfx950 ELF with a single .text of `text_size` bytes filled with `s_nop 0`
// words (so every dword-aligned offset is a valid anchor). Used for the
// forward-branch overflow test, which needs .text large enough that the
// trampoline (placed at text_size) is more than INT16_MAX dwords past offset
// 0.
// Build a minimal gfx950 ELF whose .text holds @p words verbatim. Lets a test
// embed a real multi-word instruction (e.g. an 8-byte SOP1 + literal) rather
// than only s_nop fillers.
std::vector<uint8_t>
make_gfx950_elf_with_text_words(const std::vector<uint32_t> &words,
                                uint32_t machine_flags = EF_AMDGPU_MACH_AMDGCN_GFX950) {
  const uint64_t text_offset = 0x100;
  const uint64_t text_size = words.size() * sizeof(uint32_t);
  const uint64_t rodata_size = 4;

  std::vector<uint8_t> shstrtab{'\0'};
  const uint32_t text_name = add_elf_name(shstrtab, ".text");
  const uint32_t rodata_name = add_elf_name(shstrtab, ".rodata");
  const uint32_t shstrtab_name = add_elf_name(shstrtab, ".shstrtab");

  const uint64_t rodata_offset = text_offset + text_size;
  const uint64_t shstrtab_offset = rodata_offset + rodata_size;
  const uint64_t shoff = align_up_for_test(shstrtab_offset + shstrtab.size(), 8);
  constexpr uint16_t section_count = 4;

  std::vector<uint8_t> image(shoff + section_count * sizeof(Elf64_Shdr), 0);

  Elf64_Ehdr ehdr{};
  std::memcpy(ehdr.e_ident, EI_MAGIC, EI_MAGIC_SIZE);
  ehdr.e_ident[EI_CLASS] = ELFCLASS64;
  ehdr.e_ident[EI_OSABI] = ELFOSABI_AMDGPU_HSA;
  ehdr.e_type = ET_REL;
  ehdr.e_machine = EM_AMDGPU;
  ehdr.e_version = 1;
  ehdr.e_shoff = shoff;
  ehdr.e_flags = machine_flags;
  ehdr.e_ehsize = sizeof(Elf64_Ehdr);
  ehdr.e_shentsize = sizeof(Elf64_Shdr);
  ehdr.e_shnum = section_count;
  ehdr.e_shstrndx = 3;
  std::memcpy(image.data(), &ehdr, sizeof(ehdr));

  std::memcpy(image.data() + text_offset, words.data(), text_size);

  const uint32_t rodata_word = 0xA5A55A5Au;
  std::memcpy(image.data() + rodata_offset, &rodata_word, sizeof(rodata_word));
  std::memcpy(image.data() + shstrtab_offset, shstrtab.data(), shstrtab.size());

  std::array<Elf64_Shdr, section_count> shdrs{};
  shdrs[1].sh_name = text_name;
  shdrs[1].sh_type = SHT_PROGBITS;
  shdrs[1].sh_flags = SHF_ALLOC | SHF_EXECINSTR;
  shdrs[1].sh_offset = text_offset;
  shdrs[1].sh_size = text_size;
  shdrs[1].sh_addralign = sizeof(uint32_t);

  shdrs[2].sh_name = rodata_name;
  shdrs[2].sh_type = SHT_PROGBITS;
  shdrs[2].sh_flags = SHF_ALLOC;
  shdrs[2].sh_offset = rodata_offset;
  shdrs[2].sh_size = rodata_size;
  shdrs[2].sh_addralign = sizeof(uint32_t);

  shdrs[3].sh_name = shstrtab_name;
  shdrs[3].sh_type = SHT_STRTAB;
  shdrs[3].sh_offset = shstrtab_offset;
  shdrs[3].sh_size = shstrtab.size();
  shdrs[3].sh_addralign = 1;

  std::memcpy(image.data() + shoff, shdrs.data(), shdrs.size() * sizeof(Elf64_Shdr));
  return image;
}

std::vector<uint8_t> make_gfx950_elf_with_nop_text(uint64_t text_size) {
  // Must be a multiple of 4 so the entire section is decodable as s_nop words.
  return make_gfx950_elf_with_text_words(
      std::vector<uint32_t>(text_size / sizeof(uint32_t), 0xBF800000u));
}

// gfx950 ELF with TWO `.text` sections (both SHF_ALLOC | SHF_EXECINSTR, both
// named ".text"). Used to verify the multi-text rejection path.
std::vector<uint8_t> make_gfx950_elf_with_two_text_sections() {
  constexpr uint64_t text1_offset = 0x100;
  constexpr uint64_t text1_size = 4;
  constexpr uint64_t text2_offset = text1_offset + text1_size;
  constexpr uint64_t text2_size = 4;
  constexpr uint64_t rodata_size = 4;

  std::vector<uint8_t> shstrtab{'\0'};
  const uint32_t text_name = add_elf_name(shstrtab, ".text");
  const uint32_t rodata_name = add_elf_name(shstrtab, ".rodata");
  const uint32_t shstrtab_name = add_elf_name(shstrtab, ".shstrtab");

  const uint64_t rodata_offset = text2_offset + text2_size;
  const uint64_t shstrtab_offset = rodata_offset + rodata_size;
  const uint64_t shoff = align_up_for_test(shstrtab_offset + shstrtab.size(), 8);
  constexpr uint16_t section_count = 5;

  std::vector<uint8_t> image(shoff + section_count * sizeof(Elf64_Shdr), 0);

  Elf64_Ehdr ehdr{};
  std::memcpy(ehdr.e_ident, EI_MAGIC, EI_MAGIC_SIZE);
  ehdr.e_ident[EI_CLASS] = ELFCLASS64;
  ehdr.e_ident[EI_OSABI] = ELFOSABI_AMDGPU_HSA;
  ehdr.e_type = ET_REL;
  ehdr.e_machine = EM_AMDGPU;
  ehdr.e_version = 1;
  ehdr.e_shoff = shoff;
  ehdr.e_flags = EF_AMDGPU_MACH_AMDGCN_GFX950;
  ehdr.e_ehsize = sizeof(Elf64_Ehdr);
  ehdr.e_shentsize = sizeof(Elf64_Shdr);
  ehdr.e_shnum = section_count;
  ehdr.e_shstrndx = 4;
  std::memcpy(image.data(), &ehdr, sizeof(ehdr));

  const uint32_t nop = 0xBF800000u;
  std::memcpy(image.data() + text1_offset, &nop, sizeof(nop));
  std::memcpy(image.data() + text2_offset, &nop, sizeof(nop));
  const uint32_t rodata_word = 0xA5A55A5Au;
  std::memcpy(image.data() + rodata_offset, &rodata_word, sizeof(rodata_word));
  std::memcpy(image.data() + shstrtab_offset, shstrtab.data(), shstrtab.size());

  std::array<Elf64_Shdr, section_count> shdrs{};
  shdrs[1].sh_name = text_name;
  shdrs[1].sh_type = SHT_PROGBITS;
  shdrs[1].sh_flags = SHF_ALLOC | SHF_EXECINSTR;
  shdrs[1].sh_offset = text1_offset;
  shdrs[1].sh_size = text1_size;
  shdrs[1].sh_addralign = sizeof(uint32_t);

  shdrs[2].sh_name = text_name; // also named ".text"
  shdrs[2].sh_type = SHT_PROGBITS;
  shdrs[2].sh_flags = SHF_ALLOC | SHF_EXECINSTR;
  shdrs[2].sh_offset = text2_offset;
  shdrs[2].sh_size = text2_size;
  shdrs[2].sh_addralign = sizeof(uint32_t);

  shdrs[3].sh_name = rodata_name;
  shdrs[3].sh_type = SHT_PROGBITS;
  shdrs[3].sh_flags = SHF_ALLOC;
  shdrs[3].sh_offset = rodata_offset;
  shdrs[3].sh_size = rodata_size;
  shdrs[3].sh_addralign = sizeof(uint32_t);

  shdrs[4].sh_name = shstrtab_name;
  shdrs[4].sh_type = SHT_STRTAB;
  shdrs[4].sh_offset = shstrtab_offset;
  shdrs[4].sh_size = shstrtab.size();
  shdrs[4].sh_addralign = 1;

  std::memcpy(image.data() + shoff, shdrs.data(), shdrs.size() * sizeof(Elf64_Shdr));
  return image;
}

// gfx950 ELF with .text containing two `s_nop 0` words (8 bytes total). The
// two-instruction layout lets tests verify that anchor resolution finds the second
// instruction at offset 4, not just the first at offset 0.
std::vector<uint8_t> make_gfx950_elf_with_two_nops() {
  return make_gfx950_elf_with_text_words({0xBF800000u, 0xBF800000u});
}

// Like make_gfx950_elf_with_two_nops() but with a discoverable `.kd` descriptor
// (nops at .text offsets 0 and 4). Probe calls require a discovered descriptor to
// bound SGPR selection, so probe-call tests use this variant. private_bytes is 0
// because these bodies clobber nothing live, so no site spills.
std::vector<uint8_t> make_gfx950_kernel_elf_with_two_nops() {
  return make_gfx950_kernel_elf({0xBF800000u, 0xBF800000u}, /*private_bytes=*/0);
}

TEST(Instrumentor, AddPointByOffsetResolvesValidatedSite) {
  auto image = make_gfx950_elf_with_two_nops();
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(/*anchor_offset=*/4);

  auto result = instrumentor.validate_points();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.sites.size(), 1u);
  EXPECT_EQ(result.sites[0].anchor_offset, 4u);
  EXPECT_EQ(result.sites[0].original_size, 4u);
  EXPECT_EQ(result.sites[0].original_bytes.size(), 4u);
  EXPECT_NE(result.sites[0].mnemonic.find("s_nop"), std::string::npos)
      << "mnemonic was: " << result.sites[0].mnemonic;
}

TEST(Instrumentor, ResolvesAnchorAtOffsetZero) {
  // Boundary: the first instruction starts at .text offset 0. Exercises the
  // offset→Instruction map's zero key alongside the offset-4 case above.
  auto image = make_gfx950_elf_with_two_nops();
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(/*anchor_offset=*/0);

  auto result = instrumentor.validate_points();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.sites.size(), 1u);
  EXPECT_EQ(result.sites[0].anchor_offset, 0u);
}

TEST(Instrumentor, RejectsAlignedOffsetPastLastInstruction) {
  // Aligned and looks plausible, but no instruction starts at offset 8 in a
  // 2-nop (8-byte) .text. The offset→Instruction map must miss rather than
  // extrapolate past its populated keys.
  auto image = make_gfx950_elf_with_two_nops();
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(/*anchor_offset=*/8);

  auto result = instrumentor.validate_points();
  EXPECT_TRUE(result.sites.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("no decoded instruction"), std::string::npos)
      << "error was: " << result.errors.front();
}

TEST(Instrumentor, OnlySkipsUnreachableRdna4FunctionAlignment) {
  constexpr auto arch = rocjitsu::IsaFamily::Rdna4;
  constexpr uint32_t end = build_s_endpgm(arch).value();
  constexpr uint32_t nop = build_s_nop(0, arch).value();
  constexpr uint32_t branch_into_gap = build_s_branch(0, arch).value();
  auto decode = [&](uint32_t first, uint32_t middle, size_t first_size) {
    auto image = test_support::make_minimal_amdgpu_elf_with_two_kernels_and_function_pointers(
        {first, middle, nop, end}, 2, {{0, first_size}, {2, 2}});
    const uint32_t mach = EF_AMDGPU_MACH_AMDGCN_GFX1201;
    std::memcpy(image.data() + offsetof(Elf64_Ehdr, e_flags), &mach, sizeof(mach));
    AmdGpuCodeObject object(image.data(), image.size());
    auto decoder = Decoder::create(arch);
    return BasicBlock::build(object, *decoder, arch).succeeded();
  };
  EXPECT_TRUE(decode(end, 0, 1));
  EXPECT_FALSE(decode(end, 0, 2)); // v_illegal inside the first function.
  EXPECT_FALSE(decode(nop, 0, 1)); // The first function falls through to v_illegal.
  EXPECT_FALSE(decode(branch_into_gap, 0, 1));
  EXPECT_FALSE(decode(end, 0xffffffffu, 1)); // Nonzero undecodable inter-function data.
}

TEST(Instrumentor, CallBeforeRdna4AlignmentRequiresANonReturningCallee) {
  constexpr auto arch = rocjitsu::IsaFamily::Rdna4;
  constexpr uint32_t end = build_s_endpgm(arch).value();
  constexpr uint32_t ret = build_s_setpc_b64(30, arch).value();
  auto decode = [&](const std::vector<uint32_t> &words, size_t gap) {
    auto image = test_support::make_minimal_amdgpu_elf_with_two_kernels_and_function_pointers(
        words, gap + 1, {{0, gap}, {gap + 1, 1}});
    const uint32_t mach = EF_AMDGPU_MACH_AMDGCN_GFX1201;
    std::memcpy(image.data() + offsetof(Elf64_Ehdr, e_flags), &mach, sizeof(mach));
    AmdGpuCodeObject object(image.data(), image.size());
    auto decoder = Decoder::create(arch);
    return BasicBlock::build(object, *decoder, arch).succeeded();
  };
  constexpr uint32_t call = build_s_call_b64(30, 1, arch).value();
  EXPECT_TRUE(decode({call, 0, end}, 1));
  EXPECT_FALSE(decode({call, 0, ret}, 1));
  constexpr uint32_t swap = build_s_swappc_b64(30, 8, arch).value();
  EXPECT_FALSE(decode({swap, 0, end}, 1)); // Unknown target.
  for (uint32_t callee : {end, ret}) {
    const std::vector<uint32_t> words = {build_s_getpc_b64(8, arch).value(),
                                         0xBF88FF9Eu, // s_wait_alu
                                         0xBE890F09u, // s_sext_i32_i16 s9, s9
                                         build_s_add_u32(8, 8, 255, arch).value(),
                                         36,
                                         0xBF88FF9Eu, // s_wait_alu
                                         0x8209FF09u,
                                         0, // s_add_co_ci_u32 s9, s9, lit(0)
                                         swap,
                                         0,
                                         callee};
    EXPECT_EQ(decode(words, 9), callee == end);
  }
}

TEST(Instrumentor, RejectsCodeObjectsUsingTheBranchStack) {
  // The anchor itself is an ordinary s_nop; the join elsewhere in .text is what
  // makes liveness unreliable for every site.
  auto image = make_gfx950_elf_with_text_words({
      0xBF800000u, // s_nop 0
      0xBE802E22u, // s_cbranch_join s34
      0xBF810000u, // s_endpgm
  });
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(/*anchor_offset=*/0);

  auto result = instrumentor.validate_points();
  EXPECT_TRUE(result.sites.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(
      result.errors.front().find("conditional branch stack (s_cbranch_join at .text offset 4)"),
      std::string::npos)
      << "error was: " << result.errors.front();
}

TEST(Instrumentor, RejectsOffsetInteriorToMultiWordInstruction) {
  // .text: [s_mov_b32 s0, 0xDEADBEEF (8 bytes)][s_nop 0]. Offset 4 lands in the
  // *interior* of the 8-byte instruction at offset 0, so no decoded instruction
  // starts there -- a distinct miss from the past-the-end case above. The
  // offset->Instruction map has keys 0 and 8 only.
  const std::vector<uint32_t> words = {0xBE8000FFu, 0xDEADBEEFu, 0xBF800000u};
  auto image = make_gfx950_elf_with_text_words(words);
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(/*anchor_offset=*/4);

  auto result = instrumentor.validate_points();
  EXPECT_TRUE(result.sites.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("no decoded instruction"), std::string::npos)
      << "error was: " << result.errors.front();
}

TEST(Instrumentor, UsesGfx12SClauseCountAndAcceptsFirstInstructionAfterRun) {
  const std::vector<uint32_t> words = {
      0xBF850A01u,              // s_clause 1, BREAK_SPAN=0xa: covers two instructions.
      0xF4002200u, 0xF8000020u, // s_load_b64 s[8:9], s[0:1], 0x20
      0xF4006000u, 0xF8000000u, // s_load_b256 s[0:7], s[0:1], 0x0
      0x06040F06u,              // v_add_f32_e32 v2, v6, v7
  };
  auto image = make_gfx950_elf_with_text_words(words, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor covered(obj, rocjitsu::IsaFamily::Rdna4);
  covered.add_point_by_offset(/*anchor_offset=*/12);

  auto covered_result = covered.validate_points();
  EXPECT_TRUE(covered_result.sites.empty());
  ASSERT_FALSE(covered_result.errors.empty());
  EXPECT_NE(covered_result.errors.front().find("inside an s_clause run"), std::string::npos)
      << "error was: " << covered_result.errors.front();

  Instrumentor after(obj, rocjitsu::IsaFamily::Rdna4);
  after.add_point_by_offset(/*anchor_offset=*/20);
  auto after_result = after.validate_points();
  EXPECT_TRUE(after_result.errors.empty())
      << (after_result.errors.empty() ? std::string{} : after_result.errors.front());
  ASSERT_EQ(after_result.sites.size(), 1u);
  EXPECT_EQ(after_result.sites.front().anchor_offset, 20u);
}

TEST(Instrumentor, CarriesSClauseCoverageAcrossBasicBlockBoundary) {
  const std::vector<uint32_t> words = {
      0xBF850001u,              // s_clause 1: covers the next two instructions.
      0xF4002200u, 0xF8000020u, // s_load_b64 s[8:9], s[0:1], 0x20
      0xF4006000u, 0xF8000000u, // s_load_b256 s[0:7], s[0:1], 0x0; branch target.
      0x06040F06u,              // v_add_f32_e32 v2, v6, v7
      0xBF82FFFCu,              // s_branch from 0x18 back to 0x0c.
  };
  auto image = make_gfx950_elf_with_text_words(words, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Rdna4);
  instrumentor.add_point_by_offset(/*anchor_offset=*/12);

  auto result = instrumentor.validate_points();
  EXPECT_TRUE(result.sites.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("inside an s_clause run"), std::string::npos)
      << "error was: " << result.errors.front();
}

TEST(Instrumentor, RejectsAvailableInstructionInTruncatedSClauseRun) {
  const std::vector<uint32_t> words = {
      0xBF85003Fu, // s_clause 63: claims 64 following instructions.
      0x06040F06u, // only one following instruction is present.
  };
  auto image = make_gfx950_elf_with_text_words(words, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Rdna4);
  instrumentor.add_point_by_offset(/*anchor_offset=*/4);
  auto result = instrumentor.validate_points();
  EXPECT_TRUE(result.sites.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("inside an s_clause run"), std::string::npos)
      << "error was: " << result.errors.front();
}

TEST(Instrumentor, PreservesOuterCoverageAcrossOverlappingSClauses) {
  const std::vector<uint32_t> words = {
      0xBF850003u, // s_clause 3: covers the next four instructions.
      0xBF850000u, // s_clause 0: covers only the next instruction.
      0x06040F06u, // v_add_f32_e32 v2, v6, v7
      0x06040F06u, // remains covered by the outer clause.
      0x06040F06u, // final instruction covered by the outer clause.
      0x06040F06u, // first instruction after both clauses.
  };
  auto image = make_gfx950_elf_with_text_words(words, EF_AMDGPU_MACH_AMDGCN_GFX1201);
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor covered(obj, rocjitsu::IsaFamily::Rdna4);
  covered.add_point_by_offset(/*anchor_offset=*/16);
  auto covered_result = covered.validate_points();
  EXPECT_TRUE(covered_result.sites.empty());
  ASSERT_FALSE(covered_result.errors.empty());
  EXPECT_NE(covered_result.errors.front().find("inside an s_clause run"), std::string::npos)
      << "error was: " << covered_result.errors.front();

  Instrumentor after(obj, rocjitsu::IsaFamily::Rdna4);
  after.add_point_by_offset(/*anchor_offset=*/20);
  auto after_result = after.validate_points();
  EXPECT_TRUE(after_result.errors.empty())
      << (after_result.errors.empty() ? std::string{} : after_result.errors.front());
  ASSERT_EQ(after_result.sites.size(), 1u);
  EXPECT_EQ(after_result.sites.front().anchor_offset, 20u);
}

TEST(Instrumentor, UnsupportedArchReportsErrorInsteadOfCrashing) {
  // The RISC-V decoder is available through the generic target registry, but
  // the AMDGPU Instrumentor must reject it explicitly rather than attempting
  // to decode an AMDGPU code object with the wrong ISA.
  auto image = make_gfx950_elf_with_two_nops();
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Rv64i);
  instrumentor.add_point_by_offset(/*anchor_offset=*/4);

  auto result = instrumentor.validate_points();
  EXPECT_TRUE(result.sites.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("does not support RISC-V"), std::string::npos)
      << "error was: " << result.errors.front();

  // patch() must surface the same error rather than crashing.
  Instrumentor instrumentor2(obj, rocjitsu::IsaFamily::Rv64i);
  instrumentor2.add_point_by_offset(/*anchor_offset=*/4);
  auto patched = instrumentor2.patch();
  EXPECT_TRUE(patched.elf_bytes.empty());
  ASSERT_FALSE(patched.errors.empty());
  EXPECT_NE(patched.errors.front().find("does not support RISC-V"), std::string::npos)
      << "error was: " << patched.errors.front();
}

//==============================================================================
// Section 4: Instrumentor::patch end-to-end
//
// The synthetic ELF places .text at file offset 0x100 with two s_nop 0
// instructions (size = 8 bytes total). Patching the second instruction at
// .text-relative offset 4 yields these expected layout values:
//   trampoline_offset  = patcher.text_size() = 8
//   return_target      = 4 + 4 = 8
//   forward_simm16     = (8 - (4 + 4)) / 4 = 0
//   return_branch_pc   = 8 + 4 + 4 = 16
//   return_simm16      = (8 - (16 + 4)) / 4 = -3
//==============================================================================

struct SourceTargetRow {
  rocjitsu::IsaFamily arch;
  uint32_t machine;
  const char *name;
};

class InstrumentorSourceTarget : public ::testing::TestWithParam<SourceTargetRow> {};

TEST_P(InstrumentorSourceTarget, OrdinaryPatchPreservesIdentityAndGuestReturn) {
  const SourceTargetRow &row = GetParam();
  const util::FailureOr<uint32_t> nop = build_s_nop(0, row.arch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(row.arch);
  ASSERT_TRUE(nop.succeeded());
  ASSERT_TRUE(end.succeeded());
  const std::vector<uint8_t> image =
      make_amdgpu_kernel_elf({nop.value(), end.value()}, 0, 3, row.machine);
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  Instrumentor instrumentor(source, row.arch);
  instrumentor.add_point_by_offset(0);
  const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.patches.size(), 1u);
  ASSERT_EQ(result.sites.size(), 1u);
  const AmdGpuCodeObject candidate(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(candidate.is_valid());
  EXPECT_EQ(candidate.target_id(), source.target_id());
  Elf64_Ehdr before = {}, after = {};
  std::memcpy(&before, image.data(), sizeof(before));
  std::memcpy(&after, result.elf_bytes.data(), sizeof(after));
  EXPECT_EQ(after.e_flags, before.e_flags);
  const std::vector<uint32_t> words = section_words(candidate, ".text");
  ASSERT_GT(words.size(), 2u);
  EXPECT_EQ(words[1], end.value());
  const InstrumentationPatch &patch = result.patches.front();
  const uint64_t guest = result.sites.front().guest_offset;
  const std::optional<int16_t> forward = compute_sopp_branch_simm16(0, patch.trampoline_offset);
  const std::optional<int16_t> back = compute_sopp_branch_simm16(guest + 4, 4);
  ASSERT_TRUE(forward);
  ASSERT_TRUE(back);
  const util::FailureOr<uint32_t> forward_word = build_s_branch(*forward, row.arch);
  const util::FailureOr<uint32_t> back_word = build_s_branch(*back, row.arch);
  ASSERT_TRUE(forward_word.succeeded());
  ASSERT_TRUE(back_word.succeeded());
  EXPECT_EQ(words[0], forward_word.value());
  EXPECT_EQ(words.at(guest / 4), nop.value());
  EXPECT_EQ(words.at(guest / 4 + 1), back_word.value());
  EXPECT_EQ(patch.return_target, 4u);
  const std::optional<uint64_t> entry = patched_entry_text_offset(candidate);
  ASSERT_TRUE(entry);
  EXPECT_EQ(*entry, 0u);
}

INSTANTIATE_TEST_SUITE_P(Providers, InstrumentorSourceTarget,
                         ::testing::Values(SourceTargetRow{.arch = rocjitsu::IsaFamily::Cdna1,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX908,
                                                           .name = "Gfx908"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Cdna2,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX90A,
                                                           .name = "Gfx90a"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Cdna3,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX940,
                                                           .name = "Gfx940"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Cdna3,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX941,
                                                           .name = "Gfx941"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Cdna3,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX942,
                                                           .name = "Gfx942"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Cdna4,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX950,
                                                           .name = "Gfx950"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Rdna1,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX1010,
                                                           .name = "Gfx1010"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Rdna2,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX1030,
                                                           .name = "Gfx1030"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Rdna3,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX1100,
                                                           .name = "Gfx1100"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Rdna3_5,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX1150,
                                                           .name = "Gfx1150"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Rdna4,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX1200,
                                                           .name = "Gfx1200"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Rdna4,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX1201,
                                                           .name = "Gfx1201"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Cdna5,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                           .name = "Gfx1250"},
                                           SourceTargetRow{.arch = rocjitsu::IsaFamily::Cdna5,
                                                           .machine = EF_AMDGPU_MACH_AMDGCN_GFX1251,
                                                           .name = "Gfx1251"}),
                         [](const ::testing::TestParamInfo<SourceTargetRow> &info) {
                           return info.param.name;
                         });

TEST(InstrumentorPatch, PreservesAdditionalExecutableSectionAndDescriptorMapping) {
  constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna4;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, arch);
  constexpr util::FailureOr<uint32_t> end = build_s_endpgm(arch);
  constexpr util::FailureOr<uint32_t> branch = build_s_branch(1, arch);
  static_assert(nop.succeeded());
  static_assert(end.succeeded());
  static_assert(branch.succeeded());
  std::vector<uint8_t> image =
      make_amdgpu_kernel_elf({nop.value(), end.value()}, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX950);
  const AmdGpuCodeObject original(image.data(), image.size());
  ASSERT_TRUE(original.is_valid());
  const std::vector<Elf64_Shdr> sections = CodeObjectPatcher(original).section_headers();
  const std::vector<Elf64_Shdr>::const_iterator data =
      std::ranges::find_if(sections, [](const Elf64_Shdr &candidate) {
        return candidate.sh_type == SHT_PROGBITS && (candidate.sh_flags & SHF_ALLOC) != 0 &&
               (candidate.sh_flags & SHF_EXECINSTR) == 0;
      });
  ASSERT_NE(data, sections.end());
  const size_t data_index = static_cast<size_t>(data - sections.begin());
  Elf64_Ehdr header = {};
  std::memcpy(&header, image.data(), sizeof(header));
  Elf64_Shdr rodata = *data;
  const size_t section_header = header.e_shoff + data_index * header.e_shentsize;
  rodata.sh_flags |= SHF_EXECINSTR;
  std::memcpy(image.data() + section_header, &rodata, sizeof(rodata));
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_EQ(source.text_sections().size(), 1u);
  ASSERT_EQ(source.allocated_executable_sections().size(), 2u);
  Instrumentor instrumentor(source, arch);
  instrumentor.add_point_by_offset(0);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  const AmdGpuCodeObject candidate(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(candidate.is_valid());
  ASSERT_EQ(candidate.allocated_executable_sections().size(), 2u);
  const CodeObjectPatcher patched(candidate);
  const std::vector<Elf64_Shdr> after_sections = patched.section_headers();
  ASSERT_LT(data_index, after_sections.size());
  const Elf64_Shdr &after = after_sections[data_index];
  EXPECT_EQ(after.sh_flags, rodata.sh_flags);
  EXPECT_EQ(after.sh_size, rodata.sh_size);
  auto expected = std::vector<uint8_t>(image.begin() + rodata.sh_offset,
                                       image.begin() + rodata.sh_offset + rodata.sh_size);
  amdhsa::kernel_descriptor_t descriptor = {};
  std::memcpy(&descriptor, expected.data(), sizeof(descriptor));
  // Layout growth moves the descriptor; only its relative entry field must change.
  descriptor.kernel_code_entry_byte_offset +=
      static_cast<int64_t>(rodata.sh_addr) - static_cast<int64_t>(after.sh_addr);
  std::memcpy(expected.data(), &descriptor, sizeof(descriptor));
  EXPECT_TRUE(
      std::equal(expected.begin(), expected.end(), result.elf_bytes.begin() + after.sh_offset));
  const std::optional<uint64_t> entry = patched_entry_text_offset(candidate);
  ASSERT_TRUE(entry);
  EXPECT_EQ(*entry, 0u);
  const std::vector<uint32_t> words = section_words(candidate, ".text");
  EXPECT_EQ(words.at(0), branch.value());
  EXPECT_EQ(words.at(1), end.value());
}

TEST(InstrumentorPatch, RejectsGfx908SourceFamilyOverride) {
  constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna1;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, arch);
  constexpr util::FailureOr<uint32_t> end = build_s_endpgm(arch);
  static_assert(nop.succeeded());
  static_assert(end.succeeded());
  const std::vector<uint8_t> image =
      make_amdgpu_kernel_elf({nop.value(), end.value()}, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX908);
  const AmdGpuCodeObject source(image.data(), image.size());
  Instrumentor instrumentor(source, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(0);
  const Instrumentor::ValidationResult resolved = instrumentor.validate_points();
  EXPECT_TRUE(resolved.sites.empty());
  ASSERT_FALSE(resolved.errors.empty());
  EXPECT_NE(resolved.errors.front().find("code-object target does not match"), std::string::npos);
  const InstrumentedCodeObject result = instrumentor.patch();
  EXPECT_FALSE(result.errors.empty());
  EXPECT_TRUE(result.elf_bytes.empty());
}

TEST(InstrumentorPatch, EmitsValidElfWithExpectedPatchSummary) {
  auto image = make_gfx950_elf_with_two_nops();
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(/*anchor_offset=*/4);

  auto result = instrumentor.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  EXPECT_FALSE(result.elf_bytes.empty());
  ASSERT_EQ(result.patches.size(), 1u);

  const auto &p = result.patches[0];
  EXPECT_EQ(p.anchor_offset, 4u);
  EXPECT_EQ(p.original_size, 4u);
  EXPECT_EQ(p.trampoline_offset, 8u);
  EXPECT_EQ(p.return_target, 8u);

  // Original bytes are s_nop 0 = 0xBF800000 little-endian.
  const std::vector<uint8_t> expected_original = {0x00, 0x00, 0x80, 0xBF};
  EXPECT_EQ(p.original_bytes, expected_original);

  // Patched anchor is build_s_branch(0, CDNA4).value(): branch from anchor to the
  // trampoline that starts immediately after .text.
  ASSERT_EQ(p.patched_anchor_bytes.size(), 4u);
  uint32_t patched_word = 0;
  std::memcpy(&patched_word, p.patched_anchor_bytes.data(), sizeof(patched_word));
  util::FailureOr<uint32_t> maybe_s_branch = build_s_branch(0, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_branch.succeeded());
  EXPECT_EQ(patched_word, maybe_s_branch.value());

  // Emitted ELF reparses cleanly.
  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  EXPECT_TRUE(patched.is_valid());
}

// 8-byte anchor end-to-end. .text is [s_nop 0][s_mov_b32 s0, 0xDEADBEEF]; the
// s_mov_b32 + literal at offset 4 is a real 8-byte instruction. This exercises
// the orchestrator paths the 4-byte nop fixtures never reach: offset_to_inst_
// advancing by 8, the 8-byte splice, the s_branch + s_nop 0 tail, and a
// reparse/decode of the relocated 8-byte original from the trampoline cave.
TEST(InstrumentorPatch, PatchesEightByteAnchorEndToEnd) {
  constexpr uint32_t kSMovLitWord0 = 0xBE8000FFu; // s_mov_b32 s0, <literal>
  constexpr uint32_t kSMovLitWord1 = 0xDEADBEEFu; // the 32-bit literal
  const std::vector<uint32_t> words = {0xBF800000u, kSMovLitWord0, kSMovLitWord1};
  auto image = make_gfx950_elf_with_text_words(words);
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(/*anchor_offset=*/4);

  auto result = instrumentor.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 1u);

  const auto &p = result.patches[0];
  // The decoder saw an 8-byte instruction and the orchestrator carried that
  // width through. Original .text is 3 words (12 bytes), so the trampoline cave
  // begins at offset 12.
  EXPECT_EQ(p.original_size, 8u);
  EXPECT_EQ(p.anchor_offset, 4u);
  EXPECT_EQ(p.trampoline_offset, 12u);
  EXPECT_EQ(p.return_target, 12u); // anchor_offset + original_size

  // Original 8 bytes captured verbatim.
  ASSERT_EQ(p.original_bytes.size(), 8u);
  std::array<uint32_t, 2> orig_words{};
  std::memcpy(orig_words.data(), p.original_bytes.data(), orig_words.size() * sizeof(uint32_t));
  EXPECT_EQ(orig_words[0], kSMovLitWord0);
  EXPECT_EQ(orig_words[1], kSMovLitWord1);

  // Patched anchor fills the full 8-byte slot: forward s_branch + s_nop 0 tail.
  // Forward simm16 = (trampoline_offset - (anchor_offset + 4)) / 4 = (12 - 8)/4 = 1.
  ASSERT_EQ(p.patched_anchor_bytes.size(), 8u);
  std::array<uint32_t, 2> patched_words{};
  std::memcpy(patched_words.data(), p.patched_anchor_bytes.data(),
              patched_words.size() * sizeof(uint32_t));
  util::FailureOr<uint32_t> maybe_s_branch_2 = build_s_branch(1, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_branch_2.succeeded());
  EXPECT_EQ(patched_words[0], maybe_s_branch_2.value());
  util::FailureOr<uint32_t> maybe_s_nop_2 = build_s_nop(0, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_nop_2.succeeded());
  EXPECT_EQ(patched_words[1], maybe_s_nop_2.value());

  // Reparse and decode out of the grown .text. The cave (tail of .text) for an
  // 8-byte anchor is [s_nop 0][orig word0][orig word1][s_branch return] = 16
  // bytes, ending at 28. CDNA4's code-end padding (s_nop 0 to a 64-byte line,
  // then 1,024 bytes) follows, so .text grows from 12 to 1,088 bytes.
  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  ASSERT_FALSE(patched.text_sections().empty());
  const Section *text = patched.text_sections().front();
  ASSERT_EQ(text->size(), 1088u);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  // Copy two words (8 bytes) so an 8-byte instruction has its literal available.
  auto decode_at = [&](uint64_t off) {
    std::array<rj_code_binary_inst_t, 2> w{};
    std::memcpy(w.data(), text->data() + off, w.size() * sizeof(rj_code_binary_inst_t));
    return std::unique_ptr<Instruction>(decode_valid(*decoder, w.data()));
  };

  // Patched anchor decodes as a forward s_branch.
  auto anchor = decode_at(4);
  ASSERT_NE(anchor, nullptr);
  EXPECT_NE(anchor->mnemonic().find("s_branch"), std::string_view::npos)
      << "mnemonic was: " << anchor->mnemonic();

  // Cave placeholder decodes as s_nop; the relocated original (cave offset 4 ->
  // .text offset 16) decodes back to the same 8-byte s_mov_b32.
  auto placeholder = decode_at(12);
  ASSERT_NE(placeholder, nullptr);
  EXPECT_NE(placeholder->mnemonic().find("s_nop"), std::string_view::npos)
      << "mnemonic was: " << placeholder->mnemonic();

  auto relocated = decode_at(16);
  ASSERT_NE(relocated, nullptr);
  EXPECT_EQ(relocated->size(), 8) << "relocated original must decode as an 8-byte instruction";
  EXPECT_NE(relocated->mnemonic().find("s_mov_b32"), std::string_view::npos)
      << "mnemonic was: " << relocated->mnemonic();
}

TEST(InstrumentorPatch, RejectsUnsupportedElfTableStridesBeforePatching) {
  enum class Table { SectionHeaders, ProgramHeaders, Symbols, DynamicSymbols, Rela, Rel };
  for (const auto table : {Table::SectionHeaders, Table::ProgramHeaders, Table::Symbols,
                           Table::DynamicSymbols, Table::Rela, Table::Rel}) {
    SCOPED_TRACE(static_cast<int>(table));
    auto image = make_gfx950_kernel_elf({kMovV3V2, 0xbf810000u}, /*private_bytes=*/64);
    Elf64_Ehdr header{};
    std::memcpy(&header, image.data(), sizeof(header));
    const uint64_t strided_offset = image.size();
    if (table == Table::SectionHeaders) {
      constexpr uint16_t kStride = 2 * sizeof(Elf64_Shdr);
      image.resize(image.size() + static_cast<size_t>(header.e_shnum) * kStride, 0);
      for (size_t index = 0; index < header.e_shnum; ++index) {
        std::memcpy(image.data() + strided_offset + index * kStride,
                    image.data() + header.e_shoff + index * sizeof(Elf64_Shdr), sizeof(Elf64_Shdr));
      }
      header.e_shoff = strided_offset;
      header.e_shentsize = kStride;
    } else if (table == Table::ProgramHeaders) {
      constexpr uint16_t kStride = 2 * sizeof(Elf64_Phdr);
      image.resize(image.size() + static_cast<size_t>(header.e_phnum) * kStride, 0);
      for (size_t index = 0; index < header.e_phnum; ++index) {
        std::memcpy(image.data() + strided_offset + index * kStride,
                    image.data() + header.e_phoff + index * sizeof(Elf64_Phdr), sizeof(Elf64_Phdr));
      }
      header.e_phoff = strided_offset;
      header.e_phentsize = kStride;
    } else if (table == Table::Rela || table == Table::Rel) {
      std::vector<Elf64_Shdr> sections(header.e_shnum);
      std::memcpy(sections.data(), image.data() + header.e_shoff,
                  sections.size() * sizeof(Elf64_Shdr));
      Elf64_Shdr relocations{};
      relocations.sh_type = table == Table::Rela ? SHT_RELA : SHT_REL;
      relocations.sh_offset = image.size();
      relocations.sh_entsize = 2 * (table == Table::Rela ? sizeof(Elf64_Rela) : sizeof(Elf64_Rel));
      relocations.sh_size = relocations.sh_entsize;
      image.resize(image.size() + relocations.sh_size, 0);
      sections.push_back(relocations);
      header.e_shoff = image.size();
      header.e_shnum = static_cast<uint16_t>(sections.size());
      image.resize(image.size() + sections.size() * sizeof(Elf64_Shdr));
      std::memcpy(image.data() + header.e_shoff, sections.data(),
                  sections.size() * sizeof(Elf64_Shdr));
    } else {
      std::vector<Elf64_Shdr> sections(header.e_shnum);
      std::memcpy(sections.data(), image.data() + header.e_shoff,
                  sections.size() * sizeof(Elf64_Shdr));
      const auto symbols = std::find_if(sections.begin(), sections.end(), [](const auto &section) {
        return section.sh_type == SHT_SYMTAB;
      });
      ASSERT_NE(symbols, sections.end());
      const uint64_t old_offset = symbols->sh_offset;
      const size_t count = symbols->sh_size / sizeof(Elf64_Sym);
      constexpr uint64_t kStride = 2 * sizeof(Elf64_Sym);
      image.resize(image.size() + count * kStride, 0);
      for (size_t index = 0; index < count; ++index) {
        std::memcpy(image.data() + strided_offset + index * kStride,
                    image.data() + old_offset + index * sizeof(Elf64_Sym), sizeof(Elf64_Sym));
      }
      symbols->sh_type = table == Table::DynamicSymbols ? SHT_DYNSYM : SHT_SYMTAB;
      symbols->sh_offset = strided_offset;
      symbols->sh_size = count * kStride;
      symbols->sh_entsize = kStride;
      std::memcpy(image.data() + header.e_shoff, sections.data(),
                  sections.size() * sizeof(Elf64_Shdr));
    }
    std::memcpy(image.data(), &header, sizeof(header));

    AmdGpuCodeObject obj(image.data(), image.size());
    EXPECT_FALSE(obj.is_valid());
    Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
    instrumentor.add_point_by_offset(0);
    const auto result = instrumentor.patch();
    EXPECT_TRUE(result.elf_bytes.empty());
    ASSERT_EQ(result.errors.size(), 1u);
    EXPECT_EQ(result.errors.front(), "cannot instrument an invalid code object");
  }
}

TEST(InstrumentorPatch, RejectsZeroQueuedPoints) {
  auto image = make_gfx950_elf_with_two_nops();
  AmdGpuCodeObject obj(image.data(), image.size());
  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  // No points queued.

  auto result = instrumentor.patch();
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_FALSE(result.errors.empty());
}

TEST(InstrumentorPatch, ValidationFailurePropagates) {
  auto image = make_gfx950_elf_with_two_nops();
  AmdGpuCodeObject obj(image.data(), image.size());
  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  // Unaligned offset — validator rejects.
  instrumentor.add_point_by_offset(/*anchor_offset=*/2);

  auto result = instrumentor.patch();
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_FALSE(result.errors.empty());
}

TEST(InstrumentorPatch, IsSingleCall) {
  auto image = make_gfx950_elf_with_two_nops();
  AmdGpuCodeObject obj(image.data(), image.size());
  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(4);

  auto first = instrumentor.patch();
  ASSERT_TRUE(first.errors.empty()) << first.errors.front();
  EXPECT_FALSE(first.elf_bytes.empty());

  auto second = instrumentor.patch();
  EXPECT_TRUE(second.elf_bytes.empty());
  EXPECT_FALSE(second.errors.empty());
}

// Pins the documented single-attempt semantics: any call (success or failure)
// burns the budget. A caller that hits a recoverable argument error must
// construct a new Instrumentor.
TEST(InstrumentorPatch, FailedFirstCallStillBurnsSingleAttemptBudget) {
  auto image = make_gfx950_elf_with_two_nops();
  AmdGpuCodeObject obj(image.data(), image.size());
  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  // First call: no queued points — fatal error.
  auto first = instrumentor.patch();
  ASSERT_FALSE(first.errors.empty()) << "first call must fail with zero points";

  // Try to recover by queueing a valid point and calling again.
  instrumentor.add_point_by_offset(4);
  auto second = instrumentor.patch();
  EXPECT_TRUE(second.elf_bytes.empty()) << "single-attempt budget must already be spent";
  EXPECT_FALSE(second.errors.empty());
}

TEST(InstrumentorPatch, RejectsMultiTextCodeObject) {
  auto image = make_gfx950_elf_with_two_text_sections();
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());
  // Precondition for the test to be meaningful: the loader actually produced
  // two .text sections.
  ASSERT_EQ(obj.text_sections().size(), 2u)
      << "fixture must yield multi-text; got " << obj.text_sections().size();

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(0);
  auto result = instrumentor.patch();
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_FALSE(result.errors.empty());
}

// Branch-range overflow at the orchestrator level. The trampoline is placed
// at .text_size; with anchor at offset 0 we need .text_size > 131072 to push
// forward_simm16 past INT16_MAX. .text_size = 131076 gives forward_simm16 =
// 32768 → overflow. The builder returns an error; Instrumentor::patch must
// surface it and emit no ELF.
TEST(InstrumentorPatch, BranchRangeOverflowPropagatesAsFatalError) {
  // 32769 × 4 = 131076 bytes of s_nop in .text.
  auto image = make_gfx950_elf_with_nop_text(/*text_size=*/131076);
  AmdGpuCodeObject obj(image.data(), image.size());
  ASSERT_TRUE(obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
  instrumentor.add_point_by_offset(/*anchor_offset=*/0);
  auto result = instrumentor.patch();

  EXPECT_TRUE(result.elf_bytes.empty()) << "overflow must not leak a half-built ELF";
  ASSERT_FALSE(result.errors.empty());
  // The builder's diagnostic mentions "forward branch ... exceeds s_branch simm16".
  EXPECT_NE(result.errors.front().find("forward"), std::string::npos)
      << "diagnostic must identify the forward branch; got: " << result.errors.front();
}

//==============================================================================
// Section 5: Patched ELF shape (reparse)
//
// Builds, instruments, and reparses once via TEST_F SetUp. Each test then
// asserts one structural property of the emitted ELF.
//==============================================================================

class InstrumentorPatchElfShape : public ::testing::Test {
protected:
  // places instrumentation points starting at anchor_offset = 4
  void Init(uint64_t num_elf_nops, uint64_t num_instrumentation_points) {
    // leaving anchor_offset = 0 empty, so will fail on num_elf_nops == num_instrumentation_points
    ASSERT_TRUE(num_elf_nops > num_instrumentation_points);
    num_elf_nops_ = num_elf_nops;
    num_points_ = num_instrumentation_points;

    image_ = make_gfx950_elf_with_nop_text(num_elf_nops * 4);
    AmdGpuCodeObject obj(image_.data(), image_.size());
    ASSERT_TRUE(obj.is_valid());

    Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
    for (uint64_t point = 0; point < num_instrumentation_points; ++point) {
      instrumentor.add_point_by_offset(/*anchor_offset=*/(point + 1) * 4);
    }

    result_ = instrumentor.patch();
    ASSERT_TRUE(result_.errors.empty())
        << (result_.errors.empty() ? std::string{} : result_.errors.front());
    ASSERT_FALSE(result_.elf_bytes.empty());

    patched_ =
        std::make_unique<AmdGpuCodeObject>(result_.elf_bytes.data(), result_.elf_bytes.size());
    ASSERT_TRUE(patched_->is_valid());
  }

  const Section *find_section(std::string_view name) const {
    for (const auto &s : patched_->all_sections()) {
      if (s->name() == name) {
        return s.get();
      }
    }
    return nullptr;
  }

  // Byte size of the original .text before instrumentation.
  uint64_t original_text_size() const { return num_elf_nops_ * sizeof(uint32_t); }
  // Byte size of the appended trampoline cave: 3 words per inline-nop site.
  uint64_t cave_size() const { return num_points_ * 3 * sizeof(uint32_t); }
  // .text after patching: the cave, then CDNA4's code-end padding (s_nop 0 to a
  // 64-byte line, then 1,024 bytes).
  uint64_t patched_text_size() const {
    return (original_text_size() + cave_size() + 63) / 64 * 64 + 1024;
  }

  // The trampoline cave lives at the tail of .text, immediately after the
  // original bytes. Reads it back as decoded words.
  std::vector<uint32_t> cave_words() const {
    const Section *text = find_section(".text");
    EXPECT_NE(text, nullptr);
    std::vector<uint32_t> words(cave_size() / sizeof(uint32_t));
    if (text != nullptr) {
      std::memcpy(words.data(), text->data() + original_text_size(), cave_size());
    }
    return words;
  }

  uint64_t num_elf_nops_ = 0;
  uint64_t num_points_ = 0;
  std::vector<uint8_t> image_;
  InstrumentedCodeObject result_;
  std::unique_ptr<AmdGpuCodeObject> patched_;
};

TEST_F(InstrumentorPatchElfShape, TrampolineCaveAppendedToText) {
  Init(2, 1);
  const Section *text = find_section(".text");
  ASSERT_NE(text, nullptr);
  EXPECT_EQ(text->size(), patched_text_size())
      << ".text must grow by exactly the appended trampoline cave and its padding";
}

TEST_F(InstrumentorPatchElfShape, TrampolineCaveAppendedToTextMultiple) {
  Init(100, 50);
  const Section *text = find_section(".text");
  ASSERT_NE(text, nullptr);
  EXPECT_EQ(text->size(), patched_text_size())
      << ".text must grow by exactly the appended trampoline cave and its padding";
}

TEST_F(InstrumentorPatchElfShape, TextRemainsExecutable) {
  Init(2, 1);
  // The cave is part of .text, so it inherits .text's executable flag
  const Section *text = find_section(".text");
  ASSERT_NE(text, nullptr);
  EXPECT_NE(text->flags() & SHF_EXECINSTR, 0u) << ".text must have SHF_EXECINSTR";
}

TEST_F(InstrumentorPatchElfShape, TextRemainsExecutableMultiple) {
  Init(100, 50);
  const Section *text = find_section(".text");
  ASSERT_NE(text, nullptr);
  EXPECT_NE(text->flags() & SHF_EXECINSTR, 0u) << ".text must have SHF_EXECINSTR";
}

TEST_F(InstrumentorPatchElfShape, TrampolineCaveContentsMatchExpectedWords) {
  Init(2, 1);
  // Body for the inline-nop smoke build with a 4-byte anchor:
  //   [placeholder s_nop 0, relocated original s_nop 0, return s_branch(-3)].
  // The cave's absolute offset is unchanged from the old separate-section
  // layout (still text_size()), so the branch math is identical.
  const std::vector<uint32_t> words = cave_words();
  ASSERT_EQ(words.size(), 3u);

  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  util::FailureOr<uint32_t> maybe_s_nop_3 = build_s_nop(0, kArch);
  ASSERT_TRUE(maybe_s_nop_3.succeeded());
  EXPECT_EQ(words[0], maybe_s_nop_3.value())
      << "trampoline body must start with the placeholder s_nop 0";
  EXPECT_EQ(words[1], 0xBF800000u) // original s_nop 0 from .text[4..8)
      << "trampoline body must contain the relocated original instruction unchanged";
  util::FailureOr<uint32_t> maybe_s_branch_3 = build_s_branch(-3, kArch);
  ASSERT_TRUE(maybe_s_branch_3.succeeded());
  EXPECT_EQ(words[2], maybe_s_branch_3.value())
      << "trampoline must end with s_branch back to anchor + original_size";
}

TEST_F(InstrumentorPatchElfShape, TrampolineCaveContentsMatchExpectedWordsMultiple) {
  Init(100, 50);
  const std::vector<uint32_t> words = cave_words();
  ASSERT_EQ(words.size(), 150u);

  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  for (uint64_t point = 0; point < 50; ++point) {
    util::FailureOr<uint32_t> maybe_s_nop_4 = build_s_nop(0, kArch);
    ASSERT_TRUE(maybe_s_nop_4.succeeded());
    EXPECT_EQ(words[point * 3], maybe_s_nop_4.value())
        << "trampoline body must start with the placeholder s_nop 0";
    EXPECT_EQ(words[point * 3 + 1], 0xBF800000u) // original s_nop 0 from .text)
        << "trampoline body must contain the relocated original instruction unchanged";
    util::FailureOr<uint32_t> maybe_s_branch_4 = build_s_branch(-101 - 2 * point, kArch);
    ASSERT_TRUE(maybe_s_branch_4.succeeded());
    EXPECT_EQ(words[point * 3 + 2], maybe_s_branch_4.value())
        << "trampoline must end with s_branch back to anchor + original_size";
  }
}

//==============================================================================
// Section 6: Patched code decoded back through the real Decoder
//
// Verifies that the bytes the orchestrator emits are recognized by the
// decoder as the instructions we intended, with the expected flags and
// branch-offset signs. Complements Section 5, which only checks
// byte-equality against the builder's output.
//==============================================================================

class InstrumentorPatchDecoded : public ::testing::Test {
protected:
  // places instrumentation points starting at anchor_offset = 4
  void Init(uint64_t num_elf_nops, uint64_t num_instrumentation_points) {
    // leaving anchor_offset = 0 empty, so will fail on num_elf_nops == num_instrumentation_points
    ASSERT_TRUE(num_elf_nops > num_instrumentation_points);
    num_elf_nops_ = num_elf_nops;
    num_points_ = num_instrumentation_points;

    image_ = make_gfx950_elf_with_nop_text(num_elf_nops * 4);
    AmdGpuCodeObject obj(image_.data(), image_.size());
    ASSERT_TRUE(obj.is_valid());

    Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna4);
    for (uint64_t point = 0; point < num_instrumentation_points; ++point) {
      instrumentor.add_point_by_offset(/*anchor_offset=*/(point + 1) * 4);
    }
    result_ = instrumentor.patch();
    ASSERT_TRUE(result_.errors.empty())
        << (result_.errors.empty() ? std::string{} : result_.errors.front());
    ASSERT_FALSE(result_.elf_bytes.empty());

    patched_ =
        std::make_unique<AmdGpuCodeObject>(result_.elf_bytes.data(), result_.elf_bytes.size());
    ASSERT_TRUE(patched_->is_valid());

    decoder_ = Decoder::create(rocjitsu::IsaFamily::Cdna4);
    ASSERT_NE(decoder_, nullptr);
  }

  const Section *find_section(std::string_view name) const {
    for (const auto &s : patched_->all_sections()) {
      if (s->name() == name) {
        return s.get();
      }
    }
    return nullptr;
  }

  std::unique_ptr<Instruction> decode_word(const Section *section, size_t byte_offset) {
    rj_code_binary_inst_t word = 0;
    std::memcpy(&word, section->data() + byte_offset, sizeof(word));
    return std::unique_ptr<Instruction>(decode_valid(*decoder_, &word));
  }

  // Byte size of the original .text before instrumentation. The trampoline cave
  // begins here, at the tail of the grown .text
  uint64_t original_text_size() const { return num_elf_nops_ * sizeof(uint32_t); }

  // Decode a word from the trampoline cave. @p cave_byte_offset is relative to
  // the start of the cave (== the old .rj_trampolines-relative offset).
  std::unique_ptr<Instruction> decode_cave_word(size_t cave_byte_offset) {
    const Section *text = find_section(".text");
    EXPECT_NE(text, nullptr);
    return decode_word(text, original_text_size() + cave_byte_offset);
  }

  uint64_t num_elf_nops_ = 0;
  uint64_t num_points_ = 0;
  std::vector<uint8_t> image_;
  InstrumentedCodeObject result_;
  std::unique_ptr<AmdGpuCodeObject> patched_;
  std::unique_ptr<Decoder> decoder_;
};

TEST_F(InstrumentorPatchDecoded, PatchedAnchorDecodesAsForwardSBranch) {
  Init(2, 1);
  const Section *text = find_section(".text");
  ASSERT_NE(text, nullptr);
  auto inst = decode_word(text, /*byte_offset=*/4);
  ASSERT_NE(inst, nullptr);

  EXPECT_NE(inst->mnemonic().find("s_branch"), std::string_view::npos)
      << "mnemonic was: " << inst->mnemonic();
  EXPECT_NE(inst->flags() & BRANCH, 0u) << "patched anchor must carry BRANCH flag";
  ASSERT_TRUE(inst->branch_offset_bytes().has_value())
      << "patched anchor must report a PC-relative branch offset";
  EXPECT_GE(*inst->branch_offset_bytes(), 0)
      << "forward branch offset must be non-negative; got " << *inst->branch_offset_bytes();
}

TEST_F(InstrumentorPatchDecoded, PatchedMultipleAnchorDecodesAsForwardSBranch) {
  Init(100, 50);
  const Section *text = find_section(".text");
  ASSERT_NE(text, nullptr);
  for (uint64_t point = 0; point < 50; ++point) {
    auto inst = decode_word(text, /*byte_offset=*/(point + 1) * 4);
    ASSERT_NE(inst, nullptr);

    EXPECT_NE(inst->mnemonic().find("s_branch"), std::string_view::npos)
        << "mnemonic was: " << inst->mnemonic();
    EXPECT_NE(inst->flags() & BRANCH, 0u) << "patched anchor must carry BRANCH flag";
    ASSERT_TRUE(inst->branch_offset_bytes().has_value())
        << "patched anchor must report a PC-relative branch offset";
    EXPECT_GE(*inst->branch_offset_bytes(), 0)
        << "forward branch offset must be non-negative; got " << *inst->branch_offset_bytes();
  }
}

TEST_F(InstrumentorPatchDecoded, UnpatchedTextInstructionIsUnchanged) {
  Init(2, 1);
  // The first s_nop at .text[0..4] was not the anchor. Decoder must still see
  // it as s_nop — proves the patcher did not accidentally touch it.
  const Section *text = find_section(".text");
  ASSERT_NE(text, nullptr);
  auto inst = decode_word(text, /*byte_offset=*/0);
  ASSERT_NE(inst, nullptr);
  EXPECT_NE(inst->mnemonic().find("s_nop"), std::string_view::npos)
      << "unpatched .text instruction must remain s_nop; got " << inst->mnemonic();
  EXPECT_EQ(inst->flags() & BRANCH, 0u);
  EXPECT_FALSE(inst->branch_offset_bytes().has_value());
}

TEST_F(InstrumentorPatchDecoded, UnpatchedMultipleTextInstructionIsUnchanged) {
  Init(100, 50);
  // The first s_nop at .text[0..4] was not the anchor. Decoder must still see
  // it as s_nop — proves the patcher did not accidentally touch it.
  const Section *text = find_section(".text");
  ASSERT_NE(text, nullptr);
  auto inst = decode_word(text, /*byte_offset=*/0);
  ASSERT_NE(inst, nullptr);
  EXPECT_NE(inst->mnemonic().find("s_nop"), std::string_view::npos)
      << "unpatched .text instruction must remain s_nop; got " << inst->mnemonic();
  EXPECT_EQ(inst->flags() & BRANCH, 0u);
  EXPECT_FALSE(inst->branch_offset_bytes().has_value());
  for (uint64_t point = 51; point < 100; ++point) {
    inst = decode_word(text, point * 4);
    ASSERT_NE(inst, nullptr);
    EXPECT_NE(inst->mnemonic().find("s_nop"), std::string_view::npos)
        << "unpatched .text instruction must remain s_nop; got " << inst->mnemonic();
    EXPECT_EQ(inst->flags() & BRANCH, 0u);
    EXPECT_FALSE(inst->branch_offset_bytes().has_value());
  }
}

TEST_F(InstrumentorPatchDecoded, TrampolinePlaceholderDecodesAsSNop) {
  Init(2, 1);
  auto inst = decode_cave_word(/*cave_byte_offset=*/0);
  ASSERT_NE(inst, nullptr);

  EXPECT_NE(inst->mnemonic().find("s_nop"), std::string_view::npos)
      << "mnemonic was: " << inst->mnemonic();
  EXPECT_EQ(inst->flags() & BRANCH, 0u) << "placeholder must not be marked as a branch";
  EXPECT_FALSE(inst->branch_offset_bytes().has_value())
      << "placeholder must not carry a branch offset";
}

TEST_F(InstrumentorPatchDecoded, TrampolinePlaceholderMultipleDecodesAsSNop) {
  Init(100, 50);
  for (uint64_t trampoline_count = 0; trampoline_count < 50; ++trampoline_count) {
    auto inst = decode_cave_word(/*cave_byte_offset=*/trampoline_count * 12);
    ASSERT_NE(inst, nullptr);

    EXPECT_NE(inst->mnemonic().find("s_nop"), std::string_view::npos)
        << "mnemonic was: " << inst->mnemonic();
    EXPECT_EQ(inst->flags() & BRANCH, 0u) << "placeholder must not be marked as a branch";
    EXPECT_FALSE(inst->branch_offset_bytes().has_value())
        << "placeholder must not carry a branch offset";
  }
}

TEST_F(InstrumentorPatchDecoded, RelocatedOriginalPreservesMnemonic) {
  Init(2, 1);
  // The original instruction at .text[4..8] was s_nop 0. After relocation it
  // lives in the trampoline body at cave offset 4. Decoded bytes must agree.
  auto relocated = decode_cave_word(/*cave_byte_offset=*/4);
  ASSERT_NE(relocated, nullptr);
  EXPECT_NE(relocated->mnemonic().find("s_nop"), std::string_view::npos)
      << "relocated original must decode to the same mnemonic as the source; got "
      << relocated->mnemonic();
}

TEST_F(InstrumentorPatchDecoded, RelocatedMultipleOriginalPreservesMnemonic) {
  Init(100, 50);
  // The original instruction at .text[4..8] was s_nop 0. After relocation it
  // lives in the trampoline body at cave offset 4. Decoded bytes must agree.
  for (uint64_t trampoline_count = 0; trampoline_count < 50; ++trampoline_count) {
    auto relocated = decode_cave_word(/*cave_byte_offset=*/trampoline_count * 12 + 4);
    ASSERT_NE(relocated, nullptr);
    EXPECT_NE(relocated->mnemonic().find("s_nop"), std::string_view::npos)
        << "relocated original must decode to the same mnemonic as the source; got "
        << relocated->mnemonic();
  }
}

TEST_F(InstrumentorPatchDecoded, TrampolineReturnDecodesAsBackwardSBranch) {
  Init(2, 1);
  auto inst = decode_cave_word(/*cave_byte_offset=*/8);
  ASSERT_NE(inst, nullptr);

  EXPECT_NE(inst->mnemonic().find("s_branch"), std::string_view::npos)
      << "mnemonic was: " << inst->mnemonic();
  EXPECT_NE(inst->flags() & BRANCH, 0u) << "return must carry BRANCH flag";
  ASSERT_TRUE(inst->branch_offset_bytes().has_value())
      << "return must report a PC-relative branch offset";
  EXPECT_LT(*inst->branch_offset_bytes(), 0)
      << "return branch offset must be negative; got " << *inst->branch_offset_bytes();
}

TEST_F(InstrumentorPatchDecoded, TrampolineMultipleReturnDecodesAsBackwardSBranch) {
  Init(100, 50);
  for (uint64_t trampoline_count = 0; trampoline_count < 50; ++trampoline_count) {
    auto inst = decode_cave_word(/*cave_byte_offset=*/trampoline_count * 12 + 8);
    ASSERT_NE(inst, nullptr);

    EXPECT_NE(inst->mnemonic().find("s_branch"), std::string_view::npos)
        << "mnemonic was: " << inst->mnemonic();
    EXPECT_NE(inst->flags() & BRANCH, 0u) << "return must carry BRANCH flag";
    ASSERT_TRUE(inst->branch_offset_bytes().has_value())
        << "return must report a PC-relative branch offset";
    EXPECT_LT(*inst->branch_offset_bytes(), 0)
        << "return branch offset must be negative; got " << *inst->branch_offset_bytes();
  }
}

// End-to-end behavioral check: decode the patched s_branch and the return
// s_branch, compute their actual landing addresses from the raw SOPP simm16,
// and assert they hit the expected .text-relative offsets. This pins the one
// promise PC01-A is fundamentally about — the round trip through the
// trampoline lands the program right back at anchor + original_size.
//
// SOPP semantics: target = branch_pc + 4 + simm16 * 4.
TEST_F(InstrumentorPatchDecoded, BranchesLandAtTheirIntendedTargets) {
  Init(2, 1);
  const Section *text = find_section(".text");
  ASSERT_NE(text, nullptr);

  auto sopp_target = [](uint64_t branch_pc, const uint32_t *word) -> uint64_t {
    const int16_t simm16 = static_cast<int16_t>(*word & 0xFFFFu);
    return branch_pc + 4 + static_cast<int64_t>(simm16) * 4;
  };

  // Forward branch lives at .text-relative offset 4 (the patched anchor). It
  // should land at the cave start == original_text_size() (== 8 in this fixture).
  auto fwd = decode_word(text, /*byte_offset=*/4);
  ASSERT_NE(fwd, nullptr);
  ASSERT_NE(fwd->raw_encoding(), nullptr);
  const uint64_t fwd_target = sopp_target(/*branch_pc=*/4, fwd->raw_encoding());
  EXPECT_EQ(fwd_target, original_text_size())
      << "forward branch must land at the trampoline cave start (= original_text_size())";

  // Return branch lives at cave-relative offset 8. In .text-relative coordinates
  // that is original_text_size() + 8 (= 16 in this fixture). It should land at
  // anchor_offset + original_size = 4 + 4 = 8.
  auto ret = decode_cave_word(/*cave_byte_offset=*/8);
  ASSERT_NE(ret, nullptr);
  ASSERT_NE(ret->raw_encoding(), nullptr);
  const uint64_t ret_pc = original_text_size() + 8;
  const uint64_t ret_target = sopp_target(ret_pc, ret->raw_encoding());
  EXPECT_EQ(ret_target, 8u) << "return branch must land at anchor + original_size";
}

TEST_F(InstrumentorPatchDecoded, BranchesMultipleLandAtTheirIntendedTargets) {
  Init(100, 50);
  const Section *text = find_section(".text");
  ASSERT_NE(text, nullptr);

  auto sopp_target = [](uint64_t branch_pc, const uint32_t *word) -> uint64_t {
    const int16_t simm16 = static_cast<int16_t>(*word & 0xFFFFu);
    return branch_pc + 4 + static_cast<int64_t>(simm16) * 4;
  };

  for (uint64_t point = 0; point < 50; ++point) {
    auto fwd = decode_word(text, /*byte_offset=*/(point + 1) * 4);
    ASSERT_NE(fwd, nullptr);
    ASSERT_NE(fwd->raw_encoding(), nullptr);
    const uint64_t fwd_target = sopp_target(/*branch_pc=*/(point + 1) * 4, fwd->raw_encoding());
    EXPECT_EQ(fwd_target, original_text_size() + point * 12)
        << "forward branch must land at its trampoline cave offset";
  }

  for (uint64_t point = 0; point < 50; ++point) {
    auto ret = decode_cave_word(/*cave_byte_offset=*/point * 12 + 8);
    ASSERT_NE(ret, nullptr);
    ASSERT_NE(ret->raw_encoding(), nullptr);
    const uint64_t ret_pc = original_text_size() + point * 12 + 8;
    const uint64_t ret_target = sopp_target(ret_pc, ret->raw_encoding());
    EXPECT_EQ(ret_target, (point + 2) * 4) << "return branch must land at anchor + original_size";
  }
}

//==============================================================================
// Spill formula and policy (orchestrator-owned).
//
// These exercise the live/clobber arithmetic and the current no-spill policy
// with explicitly-constructed register sets. The builder-envelope clobbers
// (link pair, target pair) are passed in directly here; their dead-register
// selection is deferred.
//==============================================================================

RegisterSet make_sgpr_set(std::initializer_list<uint16_t> indices) {
  RegisterSet set;
  for (uint16_t i : indices) {
    set.expand(RegisterRef{RegClass::SGPR, i, 1});
  }
  return set;
}

bool has_sgpr(const RegisterSet &set, uint16_t index) {
  return set.contains(RegisterRef{RegClass::SGPR, index, 1});
}

// instrument_clobbers = probe body clobbers | builder envelope clobbers. The
// builder set carries the link pair s[30:31] and a target pair s[8:9]; the
// probe body contributes s5. The union must contain all of them, and the
// callee summary must not be mutated to hold the envelope facts.
TEST(InstrumentorSpill, InstrumentationClobbersUnionProbeAndBuilder) {
  ProbeClobberSummary probe_summary;
  probe_summary.ordinary_clobbers.expand(RegisterRef{RegClass::SGPR, 5, 1});

  const RegisterSet builder_clobbers = make_sgpr_set({30, 31, 8, 9});
  const RegisterSet clobbers = compute_instrumentation_clobbers(probe_summary, builder_clobbers);

  EXPECT_TRUE(has_sgpr(clobbers, 5));  // from the probe body
  EXPECT_TRUE(has_sgpr(clobbers, 30)); // link pair
  EXPECT_TRUE(has_sgpr(clobbers, 31));
  EXPECT_TRUE(has_sgpr(clobbers, 8)); // target pair
  EXPECT_TRUE(has_sgpr(clobbers, 9));
  // The summary is callee-only; computing the union does not add envelope facts.
  EXPECT_FALSE(has_sgpr(probe_summary.ordinary_clobbers, 30));
  EXPECT_FALSE(has_sgpr(probe_summary.ordinary_clobbers, 8));
}

// spill_set = live_at_anchor & instrumentation_clobbers.
TEST(InstrumentorSpill, SpillSetIsLiveIntersectClobbers) {
  const RegisterSet live = make_sgpr_set({8, 30, 12});
  const RegisterSet clobbers = make_sgpr_set({8, 9, 30, 31});
  const RegisterSet spill = compute_spill_set(live, clobbers);
  EXPECT_TRUE(has_sgpr(spill, 8));
  EXPECT_TRUE(has_sgpr(spill, 30));
  EXPECT_FALSE(has_sgpr(spill, 12)); // live but not clobbered
  EXPECT_FALSE(has_sgpr(spill, 9));  // clobbered but not live
  EXPECT_FALSE(has_sgpr(spill, 31));
}

//==============================================================================
// Probe-call reserved registers
//
// What framework storage has to stay out of: nothing saves and restores it
// across a probe call.
//==============================================================================

namespace {

// A registry entry carrying only what compute_probe_reserved_registers reads.
ProbeCallable reserved_test_probe(std::string symbol) {
  ProbeCallable probe;
  probe.symbol = std::move(symbol);
  probe.abi = *derive_probe_abi(ProbeCallingConvention::AmdGpuFuncReturnS30S31);
  return probe;
}

ProbeClobberSummary summary_clobbering(std::initializer_list<uint16_t> sgprs) {
  ProbeClobberSummary summary;
  summary.ordinary_clobbers = make_sgpr_set(sgprs);
  return summary;
}

} // namespace

// The body's own writes plus the pair the convention returns through. The link
// pair is absent from the summary, since the envelope writes it, not the body.
TEST(InstrumentorProbeReserved, UnionsBodyClobbersAndTheLinkPair) {
  const std::vector<ProbeCallable> probes{reserved_test_probe("p")};
  const std::vector<ProbeClobberSummary> summaries{summary_clobbering({4, 5})};

  RegisterSet reserved;
  std::string err;
  ASSERT_TRUE(compute_probe_reserved_registers(probes, summaries, reserved, &err)) << err;
  EXPECT_TRUE(has_sgpr(reserved, 4));
  EXPECT_TRUE(has_sgpr(reserved, 5));
  EXPECT_TRUE(has_sgpr(reserved, 30));
  EXPECT_TRUE(has_sgpr(reserved, 31));
  EXPECT_FALSE(has_sgpr(reserved, 6));
}

// Unioned over every probe, not just the ones a given site calls: a pointer
// loaded at kernel entry passes through every probe call in between.
TEST(InstrumentorProbeReserved, CoversEveryProbeNotJustOne) {
  const std::vector<ProbeCallable> probes{reserved_test_probe("first"),
                                          reserved_test_probe("second")};
  const std::vector<ProbeClobberSummary> summaries{summary_clobbering({4}),
                                                   summary_clobbering({12})};

  RegisterSet reserved;
  std::string err;
  ASSERT_TRUE(compute_probe_reserved_registers(probes, summaries, reserved, &err)) << err;
  EXPECT_TRUE(has_sgpr(reserved, 4));
  EXPECT_TRUE(has_sgpr(reserved, 12));
}

// Nothing to avoid when the patch calls no probes.
TEST(InstrumentorProbeReserved, EmptyWithoutProbes) {
  RegisterSet reserved;
  std::string err;
  ASSERT_TRUE(compute_probe_reserved_registers({}, {}, reserved, &err)) << err;
  EXPECT_TRUE(reserved.none());
}

// The spans are indexed together, so a mismatch would pair one probe's ABI with
// another's clobbers.
TEST(InstrumentorProbeReserved, MismatchedSpansFail) {
  const std::vector<ProbeCallable> probes{reserved_test_probe("p")};
  RegisterSet reserved;
  std::string err;
  EXPECT_FALSE(compute_probe_reserved_registers(probes, {}, reserved, &err));
  EXPECT_NE(err.find("different sizes"), std::string::npos) << err;
}

// An ABI that did not come from derive_probe_abi names no pair worth reserving.
// Skipping it would under-reserve silently.
TEST(InstrumentorProbeReserved, UnusableAbiFails) {
  std::vector<ProbeCallable> probes{reserved_test_probe("p")};
  probes.front().abi.link_pair_base = 7; // odd base; no convention selects it
  const std::vector<ProbeClobberSummary> summaries{summary_clobbering({4})};

  RegisterSet reserved;
  std::string err;
  EXPECT_FALSE(compute_probe_reserved_registers(probes, summaries, reserved, &err));
  EXPECT_NE(err.find("unusable ABI"), std::string::npos) << err;
}

// Coarse SGPR-allocation gate for probe calls: a kernel must allocate through
// the fixed return-link pair s[link_base:link_base+1] to own it.
TEST(InstrumentorSgprGate, LinkPairFitsRequiresAllocationThroughPair) {
  // The link pair s[30:31] needs the kernel to allocate at least 32 SGPRs.
  EXPECT_FALSE(probe_link_pair_fits_in_kernel(/*kernel_sgpr_count=*/12, /*link_base=*/30));
  EXPECT_FALSE(probe_link_pair_fits_in_kernel(31, 30)); // owns s0..s30 only (s31 missing)
  EXPECT_TRUE(probe_link_pair_fits_in_kernel(32, 30));  // owns s0..s31
  EXPECT_TRUE(probe_link_pair_fits_in_kernel(64, 30));
  // The bound tracks link_base, not a hardcoded 32.
  EXPECT_FALSE(probe_link_pair_fits_in_kernel(9, 8));
  EXPECT_TRUE(probe_link_pair_fits_in_kernel(10, 8));
}

// Test that a builder's resource plan can feeds the Instrumentor's spill
// formula. The planner output flows straight into
// spill_set = live & (probe | builder) clobbers.
TEST(InstrumentorSpill, BuilderPlanFeedsSpillFormula) {
  // Create an empty probe_summary (has no clobbers)
  const ProbeClobberSummary probe_summary;

  TrampolinePlan plan;
  std::string err;
  // s5 live: the planner must avoid it; the rest are free.
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(
      plan, *derive_probe_abi(ProbeCallingConvention::AmdGpuFuncReturnS30S31), make_sgpr_set({5}),
      probe_summary.ordinary_clobbers, &err));

  const RegisterSet clobbers =
      compute_instrumentation_clobbers(probe_summary, plan.builder_clobbers);

  // A live value outside the envelope's registers does not spill.
  const RegisterSet spill_clear = compute_spill_set(make_sgpr_set({5}), clobbers);
  EXPECT_TRUE(spill_clear.none());

  // A live value that collides with the chosen target pair spills.
  const RegisterSet spill_hit = compute_spill_set(make_sgpr_set({plan.target_pair_base}), clobbers);
  EXPECT_TRUE(has_sgpr(spill_hit, plan.target_pair_base));
}

RegisterSet make_vgpr_set(std::initializer_list<uint16_t> indices) {
  RegisterSet set;
  for (uint16_t i : indices) {
    set.expand(RegisterRef{RegClass::VGPR, i, 1});
  }
  return set;
}

// plan_vgpr_spills reserves one slot per VGPR in for_each (ascending) order,
// starting at align_up(original_private_bytes, kDbiZoneAlignment).
TEST(InstrumentorSpill, PlanVgprSpillsReservesAscendingOffsets) {
  SpillManager spills(/*original_private_bytes=*/64, /*per_lane_scratch_limit=*/4096);
  std::vector<SpillSlot> out;
  std::string err;
  ASSERT_TRUE(
      plan_vgpr_spills(make_vgpr_set({5, 3}), spills, rocjitsu::IsaFamily::Cdna4, out, &err))
      << err;
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].reg, 3u);
  EXPECT_EQ(out[0].byte_offset, 64u);
  EXPECT_EQ(out[1].reg, 5u);
  EXPECT_EQ(out[1].byte_offset, 68u);
  EXPECT_EQ(spills.total_private_bytes(), 72u);
}

// An empty spill set succeeds with no reservations.
TEST(InstrumentorSpill, PlanVgprSpillsEmptyIsSuccess) {
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  std::string err;
  EXPECT_TRUE(plan_vgpr_spills(RegisterSet{}, spills, rocjitsu::IsaFamily::Cdna4, out, &err));
  EXPECT_TRUE(out.empty());
}

// A non-VGPR register in the spill set fails closed and is named; nothing reserved.
TEST(InstrumentorSpill, PlanVgprSpillsRejectsNonVgpr) {
  RegisterSet spill = make_vgpr_set({2});
  spill.expand(RegisterRef{RegClass::SGPR, 7, 1});
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  std::string err;
  EXPECT_FALSE(plan_vgpr_spills(spill, spills, rocjitsu::IsaFamily::Cdna4, out, &err));
  EXPECT_TRUE(out.empty());
  EXPECT_NE(err.find("s7"), std::string::npos);
}

// A special register (EXEC/SCC/...) in the spill set is named by its
// architectural name -- def/use surfaces special singletons, so a
// consumer that forgets to project them out must still get a readable diagnostic.
TEST(InstrumentorSpill, PlanVgprSpillsNamesSpecialRegisters) {
  RegisterSet spill;
  spill.expand(RegisterRef{RegClass::EXEC, 0, 1});
  spill.expand(RegisterRef{RegClass::SCC, 0, 1});
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  std::string err;
  EXPECT_FALSE(plan_vgpr_spills(spill, spills, rocjitsu::IsaFamily::Cdna4, out, &err));
  EXPECT_TRUE(out.empty());
  EXPECT_NE(err.find("exec"), std::string::npos) << err;
  EXPECT_NE(err.find("scc"), std::string::npos) << err;
  EXPECT_EQ(err.find('?'), std::string::npos) << err;
}

// An offset past the CDNA4 12-bit FLAT field fails even within the scratch limit.
TEST(InstrumentorSpill, PlanVgprSpillsFailsWhenOffsetExceedsField) {
  SpillManager spills(/*original_private_bytes=*/0x1000, /*per_lane_scratch_limit=*/0x4000);
  std::vector<SpillSlot> out;
  std::string err;
  EXPECT_FALSE(plan_vgpr_spills(make_vgpr_set({1}), spills, rocjitsu::IsaFamily::Cdna4, out, &err));
  EXPECT_TRUE(out.empty());
  EXPECT_NE(err.find("offset"), std::string::npos);
}

// Reserving past the per-lane scratch limit fails closed.
TEST(InstrumentorSpill, PlanVgprSpillsFailsPastScratchLimit) {
  SpillManager spills(/*original_private_bytes=*/0, /*per_lane_scratch_limit=*/4); // one slot
  std::vector<SpillSlot> out;
  std::string err;
  EXPECT_FALSE(
      plan_vgpr_spills(make_vgpr_set({1, 2}), spills, rocjitsu::IsaFamily::Cdna4, out, &err));
  EXPECT_TRUE(out.empty());
  EXPECT_NE(err.find("scratch limit"), std::string::npos);
}

// An arch with no scratch spill emitter fails closed.
TEST(InstrumentorSpill, PlanVgprSpillsRejectsUnsupportedArch) {
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  std::string err;
  EXPECT_FALSE(plan_vgpr_spills(make_vgpr_set({1}), spills, rocjitsu::IsaFamily::Cdna2, out, &err));
  EXPECT_TRUE(out.empty());
}

// RDNA4 uses the wide VSCRATCH offset and reserves normally.
TEST(InstrumentorSpill, PlanVgprSpillsRdna4) {
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  std::string err;
  ASSERT_TRUE(plan_vgpr_spills(make_vgpr_set({0}), spills, rocjitsu::IsaFamily::Rdna4, out, &err))
      << err;
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].reg, 0u);
  EXPECT_EQ(out[0].byte_offset, 0u);
}

// plan_sgpr_spills reserves a slot per SGPR and picks the lowest VGPR that is
// neither live nor already spilled as the bridge.
TEST(InstrumentorSpill, PlanSgprSpillsPicksLowestDeadBridge) {
  SpillManager spills(/*original_private_bytes=*/64, /*per_lane_scratch_limit=*/4096);
  std::vector<SpillSlot> out;
  uint16_t bridge = 0xFFFF;
  std::string err;
  // v0,v1,v2 live (v2 is also a VGPR spill -- a spilled reg is always live) -> the
  // lowest dead bridge is v3.
  const RegisterSet live = make_vgpr_set({0, 1, 2});
  const std::vector<SpillSlot> vgpr_spills{SpillSlot{RegClass::VGPR, 2, 0}};
  ASSERT_TRUE(plan_sgpr_spills(make_sgpr_set({7}), live, vgpr_spills, /*kernel_vgpr_count=*/8,
                               spills, rocjitsu::IsaFamily::Cdna4, out, bridge, &err))
      << err;
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].reg, 7u);
  EXPECT_EQ(out[0].byte_offset, 64u);
  EXPECT_EQ(bridge, 3u);
}

// When no VGPR is dead within the kernel's allocation, the bridge falls back to a
// spilled VGPR: its value is already saved to scratch, so it can be clobbered by the
// writelane and its own reload restores it.
TEST(InstrumentorSpill, PlanSgprSpillsReusesSpilledBridgeWhenNoneDead) {
  SpillManager spills(/*original_private_bytes=*/64, /*per_lane_scratch_limit=*/4096);
  std::vector<SpillSlot> out;
  uint16_t bridge = 0xFFFF;
  std::string err;
  // v0,v1 both live (no dead VGPR in [0,2)); v1 is a spill -> bridge reuses v1.
  const RegisterSet live = make_vgpr_set({0, 1});
  const std::vector<SpillSlot> vgpr_spills{SpillSlot{RegClass::VGPR, 1, 0}};
  ASSERT_TRUE(plan_sgpr_spills(make_sgpr_set({7}), live, vgpr_spills, /*kernel_vgpr_count=*/2,
                               spills, rocjitsu::IsaFamily::Cdna4, out, bridge, &err))
      << err;
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].reg, 7u);
  EXPECT_EQ(bridge, 1u);
}

// The bridge search is bounded by the kernel's allocated VGPR count: if every
// VGPR in [0, count) is live, no bridge exists and the spill fails closed.
TEST(InstrumentorSpill, PlanSgprSpillsFailsWhenNoBridgeWithinVgprCount) {
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  uint16_t bridge = 0xFFFF;
  std::string err;
  const RegisterSet live = make_vgpr_set({0, 1}); // both allocated VGPRs live.
  ASSERT_FALSE(plan_sgpr_spills(make_sgpr_set({7}), live, {}, /*kernel_vgpr_count=*/2, spills,
                                rocjitsu::IsaFamily::Cdna4, out, bridge, &err));
  EXPECT_TRUE(out.empty());
  EXPECT_NE(err.find("bridge VGPR"), std::string::npos) << "error was: " << err;
}

// A non-SGPR register in the spill set fails closed and is named.
TEST(InstrumentorSpill, PlanSgprSpillsRejectsNonSgpr) {
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  uint16_t bridge = 0xFFFF;
  std::string err;
  ASSERT_FALSE(plan_sgpr_spills(make_vgpr_set({2}), RegisterSet{}, {}, /*kernel_vgpr_count=*/8,
                                spills, rocjitsu::IsaFamily::Cdna4, out, bridge, &err));
  EXPECT_TRUE(out.empty());
  EXPECT_NE(err.find("v2"), std::string::npos) << "error was: " << err;
}

RegisterSet make_acc_set(std::initializer_list<uint16_t> indices) {
  RegisterSet set;
  for (uint16_t i : indices) {
    set.expand(RegisterRef{RegClass::ACC_VGPR, i, 1});
  }
  return set;
}

// plan_acc_spills reserves a slot per AccVGPR directly (no bridge) in ascending
// order, tagging each slot RegClass::ACC_VGPR so the emitter uses the `acc` bit.
TEST(InstrumentorSpill, PlanAccSpillsReservesSlots) {
  SpillManager spills(/*original_private_bytes=*/64, /*per_lane_scratch_limit=*/4096);
  std::vector<SpillSlot> out;
  std::string err;
  ASSERT_TRUE(plan_acc_spills(make_acc_set({5, 2}), /*acc_count=*/8, spills,
                              rocjitsu::IsaFamily::Cdna4, out, &err))
      << err;
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].cls, RegClass::ACC_VGPR);
  EXPECT_EQ(out[0].reg, 2u);
  EXPECT_EQ(out[0].byte_offset, 64u);
  EXPECT_EQ(out[1].reg, 5u);
  EXPECT_EQ(out[1].byte_offset, 68u);
}

// A non-AccVGPR register in the spill set fails closed and is named.
TEST(InstrumentorSpill, PlanAccSpillsRejectsNonAcc) {
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  std::string err;
  ASSERT_FALSE(plan_acc_spills(make_vgpr_set({2}), /*acc_count=*/8, spills,
                               rocjitsu::IsaFamily::Cdna4, out, &err));
  EXPECT_TRUE(out.empty());
  EXPECT_NE(err.find("v2"), std::string::npos) << "error was: " << err;
}

// An AccVGPR index at or past the kernel's allocated AGPR count fails closed
// before anything is reserved (never spill an AGPR the kernel didn't allocate).
TEST(InstrumentorSpill, PlanAccSpillsRejectsIndexPastAllocatedCount) {
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  std::string err;
  ASSERT_FALSE(plan_acc_spills(make_acc_set({8}), /*acc_count=*/8, spills,
                               rocjitsu::IsaFamily::Cdna4, out, &err));
  EXPECT_TRUE(out.empty());
  EXPECT_NE(err.find("acc8"), std::string::npos) << "error was: " << err;
}

// An arch with no scratch spill emitter fails closed.
TEST(InstrumentorSpill, PlanAccSpillsRejectsUnsupportedArch) {
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  std::string err;
  ASSERT_FALSE(plan_acc_spills(make_acc_set({1}), /*acc_count=*/8, spills,
                               rocjitsu::IsaFamily::Cdna2, out, &err));
  EXPECT_TRUE(out.empty());
}

// AccVGPR spilling is CDNA-only. RDNA4 has a scratch emitter (nonzero offset cap)
// but no AccVGPR file, so plan_acc_spills rejects it up front with a CDNA-only
// diagnostic instead of deferring the rejection to emission.
TEST(InstrumentorSpill, PlanAccSpillsRejectsNonCdnaArch) {
  SpillManager spills(0, 4096);
  std::vector<SpillSlot> out;
  std::string err;
  ASSERT_FALSE(plan_acc_spills(make_acc_set({0}), /*acc_count=*/8, spills,
                               rocjitsu::IsaFamily::Rdna4, out, &err));
  EXPECT_TRUE(out.empty());
  EXPECT_NE(err.find("CDNA"), std::string::npos) << "error was: " << err;
}

//==============================================================================
// Section 7: Instrumentor probe-call patch end-to-end
//
// Patches a 2-nop target with a call to a probe exported from a separate code
// object. The cave is laid out as [probe body][trampoline], so for a target
// whose .text is 8 bytes and a 1-word probe body:
//   probe_target_offset = cave_start    = text_size = 8
//   trampoline_offset   = 8 + 4 (body)  = 12
//   anchor at offset 4, return_target   = 4 + 4 = 8
//==============================================================================

struct CompiledCallProgram {
  std::vector<uint32_t> words;
  uint64_t anchor_offset = 0;
  uint64_t exit_offset = 0;
  size_t callee_word = 0;
  size_t return_word = 0;
};

enum class SavedLinkJoin { None, Preserve, Clobber };

CompiledCallProgram make_compiled_call_program(rocjitsu::IsaFamily arch, bool non_leaf,
                                               SavedLinkJoin join = SavedLinkJoin::None) {
  CompiledCallProgram program;
  const uint32_t ret = build_s_setpc_b64(30, arch).value();
  auto append_call = [&]() {
    const size_t start = program.words.size();
    program.words.insert(program.words.end(), {build_s_getpc_b64(8, arch).value(),
                                               build_s_add_u32(8, 8, 255, arch).value(), 0,
                                               build_s_addc_u32(9, 9, 128, arch).value(),
                                               build_s_swappc_b64(30, 8, arch).value()});
    return start;
  };
  const auto resolve_call = [&](size_t call, size_t target) {
    program.words[call + 2] = static_cast<uint32_t>((target - call - 1) * sizeof(uint32_t));
  };
  const size_t call = append_call();
  program.anchor_offset = program.words.size() * sizeof(uint32_t);
  program.words.push_back(build_s_nop(0, arch).value());
  program.exit_offset = program.words.size() * sizeof(uint32_t);
  program.words.push_back(build_s_endpgm(arch).value());
  program.callee_word = program.words.size();
  resolve_call(call, program.callee_word);
  if (non_leaf) {
    for (uint16_t half : {0, 1}) {
      const std::array<uint32_t, 2> save = build_v_writelane_b32(3, 30 + half, half, arch).value();
      program.words.insert(program.words.end(), save.begin(), save.end());
    }
    const size_t first_nested_call = append_call();
    const size_t second_nested_call = append_call();
    if (join != SavedLinkJoin::None) {
      // Both predecessors meet at the reads of the saved outer return pair.
      program.words.push_back(0xbf850001u); // s_cbranch_scc1 join
      program.words.push_back(join == SavedLinkJoin::Clobber
                                  ? build_v_mov_b32_src(3, 128, arch).value()
                                  : build_s_nop(0, arch).value());
    }
    for (uint16_t half : {0, 1}) {
      const std::array<uint32_t, 2> restore =
          build_v_readlane_b32(30 + half, 3, half, arch).value();
      program.words.insert(program.words.end(), restore.begin(), restore.end());
    }
    program.return_word = program.words.size();
    program.words.push_back(ret);
    resolve_call(first_nested_call, program.words.size());
    resolve_call(second_nested_call, program.words.size());
  } else {
    program.return_word = program.words.size();
  }
  program.words.push_back(ret);
  return program;
}

TEST(InstrumentorProbePatch, VskipProofSupportsCompiledLeafAndNonLeafCalls) {
  struct CallCase {
    bool non_leaf;
    SavedLinkJoin join = SavedLinkJoin::None;
  };
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    const uint32_t machine = arch == rocjitsu::IsaFamily::Cdna3 ? EF_AMDGPU_MACH_AMDGCN_GFX942
                                                                : EF_AMDGPU_MACH_AMDGCN_GFX950;
    const std::vector<uint8_t> probe =
        make_amdgpu_probe_elf("return_probe", {build_s_setpc_b64(30, arch).value()}, machine);
    const AmdGpuCodeObject probe_object(probe.data(), probe.size());
    for (CallCase test_case : {CallCase{.non_leaf = false}, CallCase{.non_leaf = true},
                               CallCase{.non_leaf = true, .join = SavedLinkJoin::Preserve}}) {
      const CompiledCallProgram program =
          make_compiled_call_program(arch, test_case.non_leaf, test_case.join);
      const std::vector<uint8_t> image =
          make_amdgpu_kernel_elf(program.words, 64, kCallableProbeGranulatedSgprCount, machine);
      const AmdGpuCodeObject object(image.data(), image.size());
      const std::unique_ptr<Decoder> decoder = Decoder::create(arch);
      const util::FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
          BasicBlock::build(object, *decoder, arch);
      ASSERT_TRUE(blocks.succeeded());
      size_t recovered_calls = 0;
      for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
        for (const BasicBlock::CallEdge &edge : block->call_edges()) {
          EXPECT_EQ(edge.kind, BasicBlock::CallEdgeKind::IndirectSwapPc);
          ++recovered_calls;
        }
      }
      ASSERT_EQ(recovered_calls, test_case.non_leaf ? 3u : 1u);
      for (InstrumentationKind kind :
           {InstrumentationKind::BeforeInst, InstrumentationKind::KernelExit}) {
        SCOPED_TRACE(::testing::Message() << "arch=" << arch << " non_leaf=" << test_case.non_leaf
                                          << " join=" << static_cast<int>(test_case.join)
                                          << " kind=" << static_cast<int>(kind));
        Instrumentor instrumentor(object, arch);
        instrumentor.add_point({.anchor_offset = kind == InstrumentationKind::KernelExit
                                                     ? program.exit_offset
                                                     : program.anchor_offset,
                                .kind = kind,
                                .probe_obj = &probe_object,
                                .probe_symbol = "return_probe",
                                .probe_args = {}});
        const Instrumentor::ValidationResult validated = instrumentor.validate_points();
        ASSERT_TRUE(validated.errors.empty()) << validated.errors.front();
        const InstrumentedCodeObject result = instrumentor.patch();
        EXPECT_TRUE(result.errors.empty()) << (result.errors.empty() ? "" : result.errors.front());
        EXPECT_FALSE(result.elf_bytes.empty());
        EXPECT_EQ(result.sites.size(), 1u);
        EXPECT_EQ(object.image_size(), image.size());
        EXPECT_EQ(std::memcmp(object.image_data(), image.data(), image.size()), 0);
      }
    }
  }
}

// The software prefix loads the same two dwords firmware supplies when it
// enters at +256; metadata must describe both valid dispatch paths.
std::vector<uint8_t> make_preload_kernel_elf(const std::vector<uint32_t> &words,
                                             rocjitsu::IsaFamily arch, uint32_t machine) {
  std::vector<uint8_t> image =
      make_amdgpu_kernel_elf(words, 64, kCallableProbeGranulatedSgprCount, machine, 0, 0, false,
                             false, false, false, false, true, 2 * sizeof(uint32_t));
  const AmdGpuCodeObject initial(image.data(), image.size());
  if (!initial.is_valid() || initial.text_sections().size() != 1) {
    return {};
  }
  const Section &text = *initial.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, text.sectionOffset(), text.size());
  if (kernels.size() != 1) {
    return {};
  }
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc2, amdhsa::COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 4);
  RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, 2);
  std::memcpy(image.data() + kernels.front().descriptor_file_offset, &descriptor,
              sizeof(descriptor));
  return with_descriptor_metadata(image, arch);
}

constexpr std::array kPreloadTargets = {std::pair{IsaFamily::Cdna2, EF_AMDGPU_MACH_AMDGCN_GFX90A},
                                        std::pair{IsaFamily::Cdna3, EF_AMDGPU_MACH_AMDGCN_GFX942},
                                        std::pair{IsaFamily::Cdna4, EF_AMDGPU_MACH_AMDGCN_GFX950}};

TEST(InstrumentorProbePatch, VskipProofSupportsPreloadFirmwareEntryInsideABlock) {
  constexpr uint64_t kFirmwareEntry = 256;
  for (const auto &[arch, machine] : kPreloadTargets) {
    const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(2, 0, 0, arch);
    const util::FailureOr<std::vector<uint32_t>> wait = build_wait_all_loads_complete(arch);
    const util::FailureOr<uint32_t> nop = build_s_nop(0, arch);
    ASSERT_TRUE(load.succeeded() && wait.succeeded() && nop.succeeded());
    const std::vector<uint8_t> probe_image =
        make_amdgpu_probe_elf("return_probe", {build_s_setpc_b64(30, arch).value()}, machine);
    const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
    const CompiledCallProgram call = make_compiled_call_program(arch, false);
    for (bool fallthrough : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "arch=" << static_cast<int>(arch) << " fallthrough=" << fallthrough);
      std::vector<uint32_t> words(load.value().begin(), load.value().end());
      words.insert(words.end(), wait.value().begin(), wait.value().end());
      const int16_t displacement =
          static_cast<int16_t>(kFirmwareEntry / sizeof(uint32_t) - words.size() - 1);
      words.push_back(fallthrough ? nop.value() : build_s_branch(displacement, arch).value());
      words.resize(kFirmwareEntry / sizeof(uint32_t), nop.value());
      words.insert(words.end(), call.words.begin(), call.words.end());
      const std::vector<uint8_t> image = make_preload_kernel_elf(words, arch, machine);
      ASSERT_FALSE(image.empty());
      const std::vector<uint8_t> pristine = image;
      const AmdGpuCodeObject source(image.data(), image.size());
      ASSERT_TRUE(source.is_valid());
      const std::unique_ptr<Decoder> decoder = Decoder::create(arch);
      ASSERT_NE(decoder, nullptr);
      const util::FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
          BasicBlock::build(source, *decoder, arch);
      ASSERT_TRUE(blocks.succeeded());
      const BasicBlock *firmware_block = nullptr;
      size_t recovered_calls = 0;
      for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
        if (block->start_offset() <= kFirmwareEntry && kFirmwareEntry < block->end_offset()) {
          firmware_block = block.get();
        }
        for (const BasicBlock::CallEdge &edge : block->call_edges()) {
          EXPECT_EQ(edge.kind, BasicBlock::CallEdgeKind::IndirectSwapPc);
          ++recovered_calls;
        }
      }
      ASSERT_NE(firmware_block, nullptr);
      EXPECT_EQ(firmware_block->start_offset() == kFirmwareEntry, !fallthrough);
      ASSERT_EQ(recovered_calls, 1u);
      Instrumentor instrumentor(source, arch);
      instrumentor.add_point({.anchor_offset = kFirmwareEntry + call.anchor_offset,
                              .kind = InstrumentationKind::BeforeInst,
                              .probe_obj = &probe,
                              .probe_symbol = "return_probe",
                              .probe_args = {}});
      const Instrumentor::ValidationResult validation = instrumentor.validate_points();
      ASSERT_TRUE(validation.errors.empty()) << validation.errors.front();
      const InstrumentedCodeObject result = instrumentor.patch();
      EXPECT_TRUE(result.errors.empty()) << (result.errors.empty() ? "" : result.errors.front());
      EXPECT_FALSE(result.elf_bytes.empty());
      EXPECT_EQ(result.sites.size(), 1u);
      ASSERT_EQ(source.image_size(), pristine.size());
      EXPECT_EQ(std::memcmp(source.image_data(), pristine.data(), pristine.size()), 0);
    }
  }
}

TEST(InstrumentorProbePatch, PreloadFirmwareEntryDoesNotInheritPrefixCallTarget) {
  constexpr uint64_t kFirmwareEntry = 256;
  constexpr size_t kBuilderWords = 4; // getpc, add + literal, addc
  for (const auto &[arch, machine] : kPreloadTargets) {
    SCOPED_TRACE(::testing::Message() << "arch=" << static_cast<int>(arch));
    const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(2, 0, 0, arch);
    const util::FailureOr<std::vector<uint32_t>> wait = build_wait_all_loads_complete(arch);
    const util::FailureOr<uint32_t> nop = build_s_nop(0, arch);
    ASSERT_TRUE(load.succeeded() && wait.succeeded() && nop.succeeded());
    const CompiledCallProgram call = make_compiled_call_program(arch, false);
    ASSERT_GT(call.words.size(), kBuilderWords);
    std::vector<uint32_t> words(load.value().begin(), load.value().end());
    words.insert(words.end(), wait.value().begin(), wait.value().end());
    const size_t builder_word = words.size();
    words.insert(words.end(), call.words.begin(), call.words.begin() + kBuilderWords);
    ASSERT_LT(words.size(), kFirmwareEntry / sizeof(uint32_t));
    words.resize(kFirmwareEntry / sizeof(uint32_t), nop.value());
    // The firmware can enter directly at this swappc, skipping the only
    // materialization of its target s[8:9]. Falling through the prefix is valid.
    words.insert(words.end(), call.words.begin() + kBuilderWords, call.words.end());
    const size_t callee_word = kFirmwareEntry / sizeof(uint32_t) + call.callee_word - kBuilderWords;
    words[builder_word + 2] =
        static_cast<uint32_t>((callee_word - builder_word - 1) * sizeof(uint32_t));
    const std::vector<uint8_t> image = make_preload_kernel_elf(words, arch, machine);
    ASSERT_FALSE(image.empty());
    const std::vector<uint8_t> pristine = image;
    const AmdGpuCodeObject source(image.data(), image.size());
    ASSERT_TRUE(source.is_valid());
    const std::unique_ptr<Decoder> decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    const std::array<uint64_t, 2> entries = {0, kFirmwareEntry};
    const std::array<uint64_t, 1> split_points = {kFirmwareEntry};
    for (bool entered_fresh : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "entered_fresh=" << entered_fresh);
      const std::span<const uint64_t> selected_entries =
          entered_fresh ? std::span<const uint64_t>(entries)
                        : std::span<const uint64_t>(entries).first(1);
      const util::FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
          BasicBlock::build_cfg(source, *decoder, arch,
                                {.decode_policy = BasicBlock::DecodePolicy::FullSection,
                                 .entries = selected_entries,
                                 .split_points = split_points});
      ASSERT_TRUE(blocks.succeeded());
      const BasicBlock *firmware_block = nullptr;
      size_t recovered_calls = 0;
      for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
        if (block->start_offset() == kFirmwareEntry) {
          firmware_block = block.get();
        }
        recovered_calls += block->call_edges().size();
      }
      ASSERT_NE(firmware_block, nullptr);
      // The fallthrough path still supplies a legitimate bounded target.
      // Fresh entry adds an unconstrained alternative; it cannot certify that
      // the known candidate is the complete target set.
      EXPECT_EQ(recovered_calls, 1u);
      const std::vector<IndirectCallFixup> &fixups = firmware_block->static_indirect_call_fixups();
      ASSERT_EQ(fixups.size(), 1u);
      EXPECT_EQ(fixups.front().source_call_offset, kFirmwareEntry);
      EXPECT_EQ(fixups.front().source_target_offset, callee_word * sizeof(uint32_t));
      EXPECT_EQ(fixups.front().source_incomplete, entered_fresh);
      if (entered_fresh) {
        EXPECT_EQ(firmware_block->successor_issue(),
                  BasicBlock::SuccessorIssue::IndirectControlFlow);
      }
    }
    const std::vector<uint8_t> probe_image =
        make_amdgpu_probe_elf("return_probe", {build_s_setpc_b64(30, arch).value()}, machine);
    const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
    const InstrumentationPoint point = {.anchor_offset = kFirmwareEntry + call.anchor_offset -
                                                         kBuilderWords * sizeof(uint32_t),
                                        .kind = InstrumentationKind::BeforeInst,
                                        .probe_obj = &probe,
                                        .probe_symbol = "return_probe",
                                        .probe_args = {}};
    const std::unique_ptr<Instruction> anchor(
        decode_valid(*decoder, words.data() + point.anchor_offset / sizeof(uint32_t)));
    ASSERT_NE(anchor, nullptr);
    const std::span<const uint8_t> text_bytes(reinterpret_cast<const uint8_t *>(words.data()),
                                              words.size() * sizeof(uint32_t));
    std::string anchor_error;
    ASSERT_TRUE(
        validate_anchor(*anchor, point.anchor_offset, text_bytes, point, arch, &anchor_error)
            .has_value())
        << anchor_error;
    Instrumentor instrumentor(source, arch);
    instrumentor.add_point(point);
    // Structural anchor admission succeeds. The fresh-entry call can reach
    // unknown code, so both query and emission must reject its unknown MODE
    // state. GPR indexing is checked before the independent VSKIP condition.
    constexpr std::string_view kUnknownState = "probe observation may inherit enabled GPR indexing";
    const Instrumentor::ValidationResult validation = instrumentor.validate_points();
    ASSERT_FALSE(validation.errors.empty());
    EXPECT_NE(validation.errors.front().find(kUnknownState), std::string::npos)
        << validation.errors.front();
    EXPECT_TRUE(validation.sites.empty());
    const InstrumentedCodeObject result = instrumentor.patch();
    ASSERT_FALSE(result.errors.empty());
    EXPECT_NE(result.errors.front().find(kUnknownState), std::string::npos)
        << result.errors.front();
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.sites.empty());
    ASSERT_EQ(source.image_size(), pristine.size());
    EXPECT_EQ(std::memcmp(source.image_data(), pristine.data(), pristine.size()), 0);
  }
}

TEST(InstrumentorProbePatch, PreloadFirmwareEntryMergesVskipEnabledBackedges) {
  constexpr uint64_t kFirmwareEntry = 256;
  for (const auto &[arch, machine] : kPreloadTargets) {
    const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(2, 0, 0, arch);
    const util::FailureOr<std::vector<uint32_t>> wait = build_wait_all_loads_complete(arch);
    const util::FailureOr<uint32_t> nop = build_s_nop(0, arch);
    ASSERT_TRUE(load.succeeded() && wait.succeeded() && nop.succeeded());
    const std::vector<uint8_t> probe_image =
        make_amdgpu_probe_elf("return_probe", {build_s_setpc_b64(30, arch).value()}, machine);
    const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
    for (bool loop : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "arch=" << static_cast<int>(arch) << " loop=" << loop);
      std::vector<uint32_t> words(load.value().begin(), load.value().end());
      words.insert(words.end(), wait.value().begin(), wait.value().end());
      words.resize(kFirmwareEntry / sizeof(uint32_t), nop.value());
      words.insert(words.end(), {nop.value(), 0xbf108081u,
                                 loop ? 0xbf88fffdu : nop.value(), // s_cbranch_execz +256
                                 0xbf108080u, build_s_endpgm(arch).value()});
      const std::vector<uint8_t> image = make_preload_kernel_elf(words, arch, machine);
      ASSERT_FALSE(image.empty());
      const AmdGpuCodeObject source(image.data(), image.size());
      ASSERT_TRUE(source.is_valid());
      Instrumentor instrumentor(source, arch);
      instrumentor.add_point({.anchor_offset = kFirmwareEntry,
                              .kind = InstrumentationKind::BeforeInst,
                              .probe_obj = &probe,
                              .probe_symbol = "return_probe",
                              .probe_args = {}});
      const InstrumentedCodeObject result = instrumentor.patch();
      if (loop) {
        ASSERT_FALSE(result.errors.empty());
        EXPECT_NE(result.errors.front().find("VSKIP"), std::string::npos) << result.errors.front();
        EXPECT_TRUE(result.elf_bytes.empty());
        EXPECT_TRUE(result.sites.empty());
      } else {
        ASSERT_TRUE(result.errors.empty()) << result.errors.front();
        EXPECT_FALSE(result.elf_bytes.empty());
        EXPECT_EQ(result.sites.size(), 1u);
      }
      ASSERT_EQ(source.image_size(), image.size());
      EXPECT_EQ(std::memcmp(source.image_data(), image.data(), image.size()), 0);
    }
  }
}

TEST(InstrumentorProbePatch, VskipProofRejectsEscapingOrModifiedCompiledCallReturns) {
  enum class Corruption {
    ExternalCall,
    ReturnLink,
    SavedLane,
    MixedLanes,
    BranchMerge,
    RecursiveCall,
    VskipWriter,
    GprIndexWriter,
    NonLeafVskipWriter
  };
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    const uint32_t machine = arch == rocjitsu::IsaFamily::Cdna3 ? EF_AMDGPU_MACH_AMDGCN_GFX942
                                                                : EF_AMDGPU_MACH_AMDGCN_GFX950;
    const std::vector<uint8_t> probe =
        make_amdgpu_probe_elf("return_probe", {build_s_setpc_b64(30, arch).value()}, machine);
    const AmdGpuCodeObject probe_object(probe.data(), probe.size());
    for (Corruption corruption :
         {Corruption::ExternalCall, Corruption::ReturnLink, Corruption::SavedLane,
          Corruption::MixedLanes, Corruption::BranchMerge, Corruption::RecursiveCall,
          Corruption::VskipWriter, Corruption::GprIndexWriter, Corruption::NonLeafVskipWriter}) {
      SCOPED_TRACE(::testing::Message()
                   << "arch=" << arch << " corruption=" << static_cast<int>(corruption));
      CompiledCallProgram program = make_compiled_call_program(
          arch,
          corruption == Corruption::SavedLane || corruption == Corruption::MixedLanes ||
              corruption == Corruption::BranchMerge || corruption == Corruption::GprIndexWriter ||
              corruption == Corruption::NonLeafVskipWriter,
          corruption == Corruption::BranchMerge ? SavedLinkJoin::Clobber : SavedLinkJoin::None);
      switch (corruption) {
      case Corruption::ExternalCall:
        program.words[2] = 0x10000;
        break;
      case Corruption::ReturnLink:
        program.words.insert(program.words.begin() + program.return_word,
                             build_s_mov_b32(30, 128, arch).value());
        break;
      case Corruption::SavedLane:
        // Both nested calls now execute a leaf that destroys the saved outer link.
        program.words.insert(program.words.end() - 1, build_v_mov_b32_src(3, 128, arch).value());
        break;
      case Corruption::MixedLanes: {
        // Saving the low half into both lanes does not preserve a return address.
        const std::array<uint32_t, 2> wrong_high = build_v_writelane_b32(3, 30, 1, arch).value();
        std::ranges::copy(wrong_high, program.words.begin() + program.callee_word + 2);
        break;
      }
      case Corruption::BranchMerge:
        break;
      case Corruption::RecursiveCall:
        // A syntactic return base case does not bound recursive call contexts.
        program.words.back() = 0xbf850006u; // s_cbranch_scc1 return
        program.words.insert(
            program.words.end(),
            {build_s_getpc_b64(8, arch).value(), build_s_add_u32(8, 8, 255, arch).value(),
             0xfffffff8u, build_s_addc_u32(9, 9, 255, arch).value(), 0xffffffffu,
             build_s_swappc_b64(30, 8, arch).value(), build_s_setpc_b64(30, arch).value()});
        break;
      case Corruption::VskipWriter:
        program.words.insert(program.words.begin() + program.callee_word, 0xbf108081u);
        break;
      case Corruption::NonLeafVskipWriter:
        // Leave the return-link saves and all nested targets intact. Their
        // vector lane transfers cannot prove a return when VSKIP may be set.
        program.words.insert(program.words.end() - 1, 0xbf108081u);
        break;
      case Corruption::GprIndexWriter: {
        const uint32_t writer =
            arch == rocjitsu::IsaFamily::Cdna3
                ? cdna3::build_sopc(cdna3::kSSetGprIdxOnSopc, {.ssrc0 = 5, .ssrc1 = 8})[0]
                : cdna4::build_sopc(cdna4::kSSetGprIdxOnSopc, {.ssrc0 = 5, .ssrc1 = 8})[0];
        // Keep both nested targets fixed and change only the final leaf body.
        program.words.insert(program.words.end() - 1, writer);
        break;
      }
      }
      const std::vector<uint8_t> image =
          make_amdgpu_kernel_elf(program.words, 64, kCallableProbeGranulatedSgprCount, machine);
      const AmdGpuCodeObject object(image.data(), image.size());
      if (corruption == Corruption::BranchMerge || corruption == Corruption::RecursiveCall ||
          corruption == Corruption::GprIndexWriter ||
          corruption == Corruption::NonLeafVskipWriter) {
        const std::unique_ptr<Decoder> decoder = Decoder::create(arch);
        const util::FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
            BasicBlock::build(object, *decoder, arch);
        ASSERT_TRUE(blocks.succeeded());
        size_t calls = 0;
        for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
          calls += block->call_edges().size();
        }
        ASSERT_EQ(calls, corruption == Corruption::RecursiveCall ? 2u : 3u);
      }
      Instrumentor instrumentor(object, arch);
      instrumentor.add_point({.anchor_offset = program.anchor_offset,
                              .kind = InstrumentationKind::BeforeInst,
                              .probe_obj = &probe_object,
                              .probe_symbol = "return_probe",
                              .probe_args = {}});
      const InstrumentedCodeObject result = instrumentor.patch();
      ASSERT_FALSE(result.errors.empty());
      const std::string_view expected = corruption == Corruption::VskipWriter
                                            ? "probe observation may inherit enabled VSKIP"
                                            : "probe observation may inherit enabled GPR indexing";
      EXPECT_NE(result.errors.front().find(expected), std::string::npos) << result.errors.front();
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_TRUE(result.sites.empty());
      EXPECT_EQ(object.image_size(), image.size());
      EXPECT_EQ(std::memcmp(object.image_data(), image.data(), image.size()), 0);
    }
  }
}

TEST(InstrumentorProbePatch, RejectsGfx1251ProbeForGfx1250Destination) {
  constexpr uint32_t kGfx1250Nop = 0xBF800000u;
  constexpr uint32_t kGfx1250SetPcS30 = 0xBE80481Eu;
  // Public LLVM gfx1251_asm_vop3p.s encoding for
  // v_pk_add_nc_u64 v[4:7], v[8:11], v[12:15].
  constexpr std::array<uint32_t, 2> kGfx1251OnlyInstruction{0xCC4C4004u, 0x1A021908u};

  auto target = make_amdgpu_kernel_elf({kGfx1250Nop, kGfx1250Nop}, /*private_bytes=*/0,
                                       /*granulated_sgpr_count=*/3, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  auto probe = make_amdgpu_probe_elf(
      "rj_gfx1251_probe",
      {kGfx1251OnlyInstruction[0], kGfx1251OnlyInstruction[1], kGfx1250SetPcS30},
      EF_AMDGPU_MACH_AMDGCN_GFX1251);
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());
  ASSERT_TRUE(obj.is_valid());
  ASSERT_TRUE(probe_obj.is_valid());

  Instrumentor instrumentor(obj, rocjitsu::IsaFamily::Cdna5);
  InstrumentationPoint point;
  point.anchor_offset = 4;
  point.probe_obj = &probe_obj;
  point.probe_symbol = "rj_gfx1251_probe";
  instrumentor.add_point(point);

  auto result = instrumentor.validate_points();
  EXPECT_TRUE(result.sites.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("concrete target"), std::string::npos)
      << "error was: " << result.errors.front();
}

TEST(InstrumentorProbePatch, Cdna3ReturnLinkMustBeOrdinaryInThePatchedAllocation) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  constexpr auto mach = EF_AMDGPU_MACH_AMDGCN_GFX942;
  const auto set_s8 = build_s_mov_b32(8, 133, arch);
  const auto end = build_s_endpgm(arch);
  const auto set_vcc = build_s_mov_b64(106, 128, arch);
  const auto ret = build_s_setpc_b64(30, arch);
  ASSERT_TRUE(set_s8.succeeded() && end.succeeded() && set_vcc.succeeded() && ret.succeeded());
  const auto probe = make_amdgpu_probe_elf("write_vcc", {set_vcc.value(), ret.value()}, mach);
  const AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  for (const auto &[count, grow] : {std::pair{32u, false}, {40u, false}, {32u, true}}) {
    SCOPED_TRACE(::testing::Message() << "count=" << count << " grow=" << grow);
    const auto target = test::with_descriptor_metadata(
        make_amdgpu_kernel_elf({set_s8.value(), test::kMovV3S8, end.value()}, 64, count / 8 - 1,
                               mach),
        arch);
    const AmdGpuCodeObject object(target.data(), target.size());
    ASSERT_EQ(object.min_kernel_sgpr_count(arch), count);
    InstrumentationOptions options;
    if (grow) {
      options.register_growth = OriginalRegisterCounts{
          ordinary_sgpr_bound(arch, count), descriptor_vgpr_granularity_for_wavefront(arch, 64)};
    }
    Instrumentor instrumentor(object, arch, options);
    InstrumentationPoint point;
    point.anchor_offset = 4;
    point.probe_obj = &probe_obj;
    point.probe_symbol = "write_vcc";
    instrumentor.add_point(point);
    const auto result = instrumentor.patch_with_debug_summaries();
    if (count == 32 && !grow) {
      ASSERT_FALSE(result.errors.empty());
      EXPECT_NE(result.errors.front().find("s[30:31] overlaps VCC or FLAT_SCRATCH"),
                std::string::npos);
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_TRUE(result.patches.empty());
    } else {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      ASSERT_EQ(result.patches.size(), 1u);
      const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
      const auto patched_count = patched.min_kernel_sgpr_count(arch);
      ASSERT_TRUE(patched_count.has_value());
      EXPECT_FALSE(cdna3::sgpr_pair_overlaps_vcc_or_flat_scratch(*patched_count, 30));
      if (!grow) {
        EXPECT_EQ(*patched_count, count);
      }
    }
  }
}

TEST(InstrumentorProbePatch, Cdna3ReturnLinkUsesEveryKernelThatCanReachTheSite) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  constexpr auto mach = EF_AMDGPU_MACH_AMDGCN_GFX942;
  const auto probe_return = build_s_setpc_b64(30, arch);
  const auto indirect = build_s_setpc_b64(0, arch);
  ASSERT_TRUE(probe_return.succeeded() && indirect.succeeded());
  const auto probe = make_amdgpu_probe_elf("return_probe", {probe_return.value()}, mach);
  const AmdGpuCodeObject probe_object(probe.data(), probe.size());
  struct Flow {
    std::vector<uint32_t> entry;
    std::string_view error;
  };
  constexpr std::string_view kAliasedLink = "overlaps VCC or FLAT_SCRATCH";
  constexpr std::string_view kUnprovenMode = "probe observation may inherit enabled GPR indexing";
  constexpr uint32_t call = 0xba840001u, ret = 0xbe801d04u, end = 0xbf810000u;
  const Flow paths[] = {
      {.entry = {0xbf800000u, end}, .error = ""},
      {.entry = {0xbf800000u, 0xbf82003eu}, .error = kAliasedLink}, // Branch to the other kernel.
      // Unproven MODE is rejected before per-site SGPR ownership is checked.
      {.entry = {0xbf800000u, indirect.value()}, .error = kUnprovenMode},
      {.entry = {call, end, ret}, .error = ""},
      // Both callee paths retain the link and return before the other kernel.
      {.entry = {call, end, 0xbf850001u, 0xbf800000u, ret}, .error = ""},
      // An opaque alternative still prevents bounding the first kernel's flow.
      {.entry = {call, end, 0xbf850001u, indirect.value(), ret}, .error = kUnprovenMode},
      {.entry = {call, end, 0xbe840080u, ret},
       .error = kUnprovenMode}, // Overwrite either link word.
      {.entry = {call, end, 0xbe850080u, ret}, .error = kUnprovenMode},
      {.entry = {0xbf850002u, call, end, ret}, .error = kUnprovenMode}, // Return without a call.
      // A direct branch from the kernel bypasses the call and enters the helper's join.
      {.entry = {0xbf850004u, call, end, 0xbf850001u, 0xbf800000u, ret}, .error = kUnprovenMode},
  };
  for (const auto &path : paths) {
    SCOPED_TRACE(testing::PrintToString(path.entry));
    std::vector<uint32_t> words(67, 0xbf800000u);
    std::ranges::copy(path.entry, words.begin());
    words.back() = 0xbf810000u;
    auto elf = make_amdgpu_two_kernel_elf(words, 0, 3, mach); // 32 requested SGPRs.
    const AmdGpuCodeObject image(elf.data(), elf.size());
    ASSERT_TRUE(image.is_valid());
    const auto *text = image.text_sections().front();
    auto kernels = scan_kernel_descriptors(elf, text->sectionOffset(), text->size());
    ASSERT_EQ(kernels.size(), 2u);
    auto &second = kernels.back();
    second.descriptor.kernel_code_entry_byte_offset += 256;
    RJ_AMDHSA_BITS_SET(second.descriptor.compute_pgm_rsrc1,
                       amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 4);
    std::memcpy(elf.data() + second.descriptor_file_offset, &second.descriptor,
                sizeof(second.descriptor));

    const AmdGpuCodeObject target(elf.data(), elf.size());
    Instrumentor instrumentor(target, arch);
    InstrumentationPoint point;
    point.anchor_offset = 260;
    point.probe_obj = &probe_object;
    point.probe_symbol = "return_probe";
    instrumentor.add_point(point);
    const auto result = instrumentor.patch_with_debug_summaries();
    if (path.error.empty()) {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_EQ(result.patches.size(), 1u);
    } else {
      ASSERT_FALSE(result.errors.empty());
      EXPECT_NE(result.errors.front().find(path.error), std::string::npos) << result.errors.front();
      EXPECT_TRUE(result.patches.empty());
    }
  }
}

TEST(InstrumentorProbePatch, Cdna3BeforeInstChecksBothPathsThroughReturningHelper) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna3;
  constexpr uint32_t kMach = EF_AMDGPU_MACH_AMDGCN_GFX942;
  constexpr uint32_t kNop = cdna3::build_sopp(cdna3::kSNopSopp)[0];
  constexpr uint32_t kEnd = cdna3::build_sopp(cdna3::kSEndpgmSopp)[0];
  constexpr uint32_t kSkip = cdna3::build_sopp(cdna3::kSCbranchScc1Sopp, {.simm16 = 1})[0];
  constexpr uint32_t kIndexOn =
      cdna3::build_sopc(cdna3::kSSetGprIdxOnSopc, {.ssrc0 = 5, .ssrc1 = 8})[0];
  constexpr uint32_t kClobberLink =
      cdna3::build_sop1(cdna3::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 5})[0];
  constexpr uint32_t kWrongReturn = build_s_setpc_b64(6, kArch).value();
  constexpr uint32_t kWriteVcc =
      cdna3::build_sop1(cdna3::kSMovB32Sop1, {.ssrc0 = 128, .sdst = amdgpu::kVccSelectorFirst})[0];
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("return_probe", {build_s_setpc_b64(30, kArch).value()}, kMach);
  const AmdGpuCodeObject probe(body.data(), body.size());
  struct Case {
    uint32_t fallthrough;
    uint8_t link = 4;
    uint32_t sgpr_count = 40;
    bool admitted = false;
  };
  const Case cases[] = {
      {.fallthrough = kNop, .admitted = true},
      {.fallthrough = kIndexOn},
      {.fallthrough = kClobberLink},
      {.fallthrough = kWrongReturn},
      // s[46:47] backs VCC in a 48-SGPR wave. In a 64-SGPR wave the same pair is ordinary.
      {.fallthrough = kWriteVcc, .link = 46, .sgpr_count = 48},
      {.fallthrough = kWriteVcc, .link = 46, .sgpr_count = 64, .admitted = true},
  };
  for (const Case &row : cases) {
    SCOPED_TRACE(testing::Message()
                 << row.fallthrough << " link=" << +row.link << " sgprs=" << row.sgpr_count);
    const uint32_t call = build_s_call_b64(row.link, 1, kArch).value();
    const uint32_t ret = build_s_setpc_b64(row.link, kArch).value();
    const std::vector<uint8_t> image = make_amdgpu_kernel_elf(
        {kNop, call, kEnd, kSkip, row.fallthrough, ret}, 0, row.sgpr_count / 8 - 1, kMach);
    const AmdGpuCodeObject target(image.data(), image.size());
    Instrumentor instrumentor(target, kArch);
    instrumentor.add_point({.anchor_offset = 0,
                            .kind = InstrumentationKind::BeforeInst,
                            .probe_obj = &probe,
                            .probe_symbol = "return_probe",
                            .probe_args = {}});
    const InstrumentedCodeObject result = instrumentor.patch();
    if (row.admitted) {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_EQ(result.sites.size(), 1u);
      EXPECT_FALSE(result.elf_bytes.empty());
    } else {
      ASSERT_EQ(result.errors.size(), 1u);
      EXPECT_NE(result.errors.front().find("may inherit enabled GPR indexing"), std::string::npos)
          << result.errors.front();
      EXPECT_TRUE(result.elf_bytes.empty());
    }
  }
}

TEST(InstrumentorProbePatch, Cdna3RegisterGrowthPreservesNumericGuestAliases) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  constexpr auto mach = EF_AMDGPU_MACH_AMDGCN_GFX942;
  const auto probe = test::make_amdgpu_probe_elf("growth", {0xbed00082u, 0xbe801d1eu}, mach);
  const AmdGpuCodeObject probe_obj(probe.data(), probe.size());
  // A 48-register wave backs FLAT_SCRATCH at s[42:43] and VCC at s[46:47].
  // The probe references s80, so register growth moves both pairs.
  for (unsigned reg : {40u, 42u, 43u, 44u, 46u, 47u}) {
    for (bool write : {false, true}) {
      const uint32_t mov = write ? 0xbe800081u | (reg << 16) : 0xbe820000u | reg;
      const auto image = test::with_resource_metadata(
          test::make_amdgpu_kernel_elf({mov, 0xbf800000u, 0xbe82006au, 0xbf810000u}, 64, 5, mach),
          {{"test_kernel", 0, 48, 4, 64}});
      const AmdGpuCodeObject target(image.data(), image.size());
      for (bool grow : {false, true}) {
        SCOPED_TRACE(testing::Message() << "s" << reg << " write " << write << " grow " << grow);
        InstrumentationOptions options;
        if (grow) {
          options.register_growth = OriginalRegisterCounts{48, 4};
        }
        Instrumentor patcher(target, arch, options);
        InstrumentationPoint point;
        point.anchor_offset = 4;
        point.probe_obj = &probe_obj;
        point.probe_symbol = "growth";
        patcher.add_point(point);
        const auto result = patcher.patch();
        if (grow && (reg == 42 || reg == 43 || reg == 46 || reg == 47)) {
          ASSERT_FALSE(result.errors.empty());
          EXPECT_NE(result.errors.front().find("numeric SGPR"), std::string::npos);
        } else {
          ASSERT_TRUE(result.errors.empty()) << result.errors.front();
          EXPECT_FALSE(result.elf_bytes.empty());
        }
      }
    }
  }
}

TEST(InstrumentorProbePatch, Cdna3ProbeBodyCannotWriteFlatScratchBacking) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  constexpr auto mach = EF_AMDGPU_MACH_AMDGCN_GFX942;
  const auto ret = build_s_setpc_b64(30, arch);
  ASSERT_TRUE(ret.succeeded());
  struct Case {
    uint32_t count;
    uint16_t dst;
    bool aliases;
  };
  for (const Case &c : {Case{48, 42, true}, Case{48, 43, true}, Case{48, 40, false},
                        Case{56, 42, false}, Case{56, 58, true}, Case{56, 59, true}}) {
    SCOPED_TRACE(::testing::Message() << c.count << " SGPRs, writing s" << c.dst);
    const auto write = build_s_mov_b32(c.dst, 128, arch);
    ASSERT_TRUE(write.succeeded());
    const auto probe = make_amdgpu_probe_elf("write_reg", {write.value(), ret.value()}, mach);
    const AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    const auto elf =
        make_amdgpu_kernel_elf({0xbf800000u, 0xbf800000u, 0xbf810000u}, 0, c.count / 8 - 1, mach);
    const AmdGpuCodeObject target(elf.data(), elf.size());
    Instrumentor patcher(target, arch);
    InstrumentationPoint point;
    point.anchor_offset = 4;
    point.probe_obj = &probe_obj;
    point.probe_symbol = "write_reg";
    patcher.add_point(point);
    const auto result = patcher.patch_with_debug_summaries();
    if (c.aliases) {
      EXPECT_TRUE(result.patches.empty());
      ASSERT_FALSE(result.errors.empty());
      EXPECT_NE(result.errors.front().find("probe body writes FLAT_SCRATCH"), std::string::npos);
    } else {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_EQ(result.patches.size(), 1u);
    }
  }
}

TEST(InstrumentorSpill, Cdna3SpecialPairOverlapIncludesBothHalves) {
  // A descriptor count of 24 rounds up to 32. FLAT_SCRATCH is s[26:27]
  // and VCC is s[30:31]. Include pairs touching either endpoint only.
  for (uint16_t first : {25, 26, 27, 29, 30, 31}) {
    EXPECT_TRUE(cdna3::sgpr_pair_overlaps_vcc_or_flat_scratch(24, first)) << first;
  }
  for (uint16_t first : {24, 28, 32}) {
    EXPECT_FALSE(cdna3::sgpr_pair_overlaps_vcc_or_flat_scratch(24, first)) << first;
  }
}

// Normal planning needs no spills for this probe, but emission must still reject
// RDNA2's unsupported boundary drain without publishing a partial patch or ELF.
TEST(InstrumentorProbePatch, RejectsNoSpillRdna2BoundaryDrainWithoutOutput) {
  constexpr auto arch = rocjitsu::IsaFamily::Rdna2;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, arch);
  static_assert(nop.succeeded());
  constexpr util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, arch);
  static_assert(setpc.succeeded());
  auto target = make_amdgpu_kernel_elf({nop.value(), nop.value()}, /*private_bytes=*/0,
                                       /*granulated_sgpr_count=*/3, EF_AMDGPU_MACH_AMDGCN_GFX1030);
  auto probe =
      make_amdgpu_probe_elf("rj_test_probe", {setpc.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1030);

  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());
  ASSERT_TRUE(obj.is_valid());
  ASSERT_TRUE(probe_obj.is_valid());

  Instrumentor instr(obj, arch);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  instr.add_point(pt);

  {
    const auto result = instr.patch_with_debug_summaries();
    ASSERT_EQ(result.errors.size(), 1u);
    EXPECT_EQ(result.errors.front(),
              "probe-call emission: boundary drain: Unimplemented instruction: "
              "all-loads wait for target architecture");
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.patches.empty());
  }
}

TEST(InstrumentorProbePatch, EmitsValidElfWithProbeMetadata) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());
  ASSERT_TRUE(obj.is_valid());
  ASSERT_TRUE(probe_obj.is_valid());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  EXPECT_FALSE(result.elf_bytes.empty());
  ASSERT_EQ(result.patches.size(), 1u);

  const auto &p = result.patches[0];
  EXPECT_TRUE(p.is_probe_call);
  EXPECT_EQ(p.probe_symbol, "rj_test_probe");
  EXPECT_EQ(p.anchor_offset, 4u);
  EXPECT_EQ(p.probe_target_offset, 8u); // cave_start == text_size.
  EXPECT_EQ(p.trampoline_offset, 12u);  // one-word probe body precedes it.
  EXPECT_EQ(p.return_target, 8u);
  EXPECT_EQ(p.link_pair_base, 30u);
  EXPECT_EQ(p.target_pair_base % 2u, 0u);

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  EXPECT_TRUE(patched.is_valid());
}

TEST(InstrumentorProbePatch, PatchedAnchorIsBranchToTrampoline) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 1u);

  // Forward branch from anchor (4) to trampoline (12): simm16 = (12-(4+4))/4 = 1.
  const auto &p = result.patches[0];
  ASSERT_EQ(p.patched_anchor_bytes.size(), 4u);
  uint32_t w = 0;
  std::memcpy(&w, p.patched_anchor_bytes.data(), sizeof(w));
  util::FailureOr<uint32_t> maybe_s_branch_5 = build_s_branch(1, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_branch_5.succeeded());
  EXPECT_EQ(w, maybe_s_branch_5.value());
}

TEST(InstrumentorProbePatch, CopiesProbeBodyOnceAndCallTargetsIt) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 1u);
  const auto &p = result.patches[0];

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  // The local-cave model grows .text in place. The appended region
  // [probe body][trampoline] lives at the tail of .text, starting at the
  // original text size (cave_start).
  const std::vector<uint32_t> text = section_words(patched, ".text");
  constexpr size_t kOriginalTextWords = 2; // make_gfx950_elf_with_two_nops(): 8 bytes.
  ASSERT_GT(text.size(), kOriginalTextWords);
  const std::vector<uint32_t> cave(text.begin() + kOriginalTextWords, text.end());
  ASSERT_FALSE(cave.empty());

  // The probe body is copied exactly once, at the front of the appended region.
  EXPECT_EQ(std::ranges::count(cave, kProbeSetpcS30S31), 1);
  EXPECT_EQ(cave.front(), kProbeSetpcS30S31);

  // The call is present, through the cc-derived link pair and chosen target pair.
  util::FailureOr<uint32_t> maybe_s_swappc_b64 =
      build_s_swappc_b64(p.link_pair_base, p.target_pair_base, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_swappc_b64.succeeded());
  const uint32_t swappc = maybe_s_swappc_b64.value();
  EXPECT_NE(std::ranges::find(cave, swappc), cave.end());

  // Re-derive the call target from the materialization delta and confirm it
  // lands on the copied body. s_getpc writes the VA of the next instruction; the
  // 64-bit add chain folds in (probe_target_offset - that VA).
  const size_t body_words = (p.trampoline_offset - p.probe_target_offset) / sizeof(uint32_t);
  util::FailureOr<uint32_t> maybe_s_getpc_b64 =
      build_s_getpc_b64(p.target_pair_base, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_getpc_b64.succeeded());
  const uint32_t getpc = maybe_s_getpc_b64.value();
  const auto getpc_it = std::ranges::find(cave.begin() + body_words, cave.end(), getpc);
  ASSERT_NE(getpc_it, cave.end());
  const size_t cave_idx = static_cast<size_t>(getpc_it - cave.begin());
  const size_t tramp_idx = cave_idx - body_words; // index within the trampoline.
  const uint64_t delta = (static_cast<uint64_t>(cave[cave_idx + 4]) << 32) | cave[cave_idx + 2];
  const uint64_t va_after_getpc = p.trampoline_offset + (tramp_idx + 1) * sizeof(uint32_t);
  EXPECT_EQ(va_after_getpc + delta, p.probe_target_offset); // wraps mod 2^64.
}

// Two points naming one symbol with different counts are describing one probe
// two ways. The framework cannot tell which count the body wants, so it refuses
// the second declaration instead of resolving a second probe.
TEST(InstrumentorProbePatch, PointsDisagreeingOnArgumentCountAreRejected) {
  auto target = make_gfx950_kernel_elf_with_two_nops(); // anchors at offsets 0 and 4.
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeMarkerMovS5, kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  for (uint64_t anchor : {uint64_t{0}, uint64_t{4}}) {
    InstrumentationPoint pt;
    pt.anchor_offset = anchor;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    if (anchor != 0) {
      pt.probe_args = {probe_arg_imm(0xAAAAAAAAu)};
    }
    instr.add_point(pt);
  }

  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("already declared with 0 argument dwords"),
            std::string::npos)
      << result.errors.front();
}

// Arity is not the only fact the probe owns. One point asking for a constant and
// another for the anchor mask disagree about what the body receives, and the
// body cannot arbitrate.
TEST(InstrumentorProbePatch, PointsDisagreeingOnArgumentSourceAreRejected) {
  auto target = make_gfx950_kernel_elf_with_two_nops(); // anchors at offsets 0 and 4.
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeMarkerMovS5, kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  for (uint64_t anchor : {uint64_t{0}, uint64_t{4}}) {
    InstrumentationPoint pt;
    pt.anchor_offset = anchor;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    pt.probe_args = anchor == 0 ? std::vector<ProbeArgValue>{probe_arg_imm(0xAAAAAAAAu)}
                                : std::vector<ProbeArgValue>{{ProbeArgSource::AnchorExecLo, 0}};
    instr.add_point(pt);
  }

  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("different argument sources"), std::string::npos)
      << result.errors.front();
}

// Mask policy is the same class of fact: which lanes the body runs on follows
// from what the body computes, so one probe cannot be masked at one point and
// full-exec at another.
TEST(InstrumentorProbePatch, PointsDisagreeingOnMaskPolicyAreRejected) {
  auto target = make_gfx950_kernel_elf_with_two_nops(); // anchors at offsets 0 and 4.
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeMarkerMovS5, kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  for (uint64_t anchor : {uint64_t{0}, uint64_t{4}}) {
    InstrumentationPoint pt;
    pt.anchor_offset = anchor;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    pt.force_full_exec = anchor != 0;
    instr.add_point(pt);
  }

  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("already declared with the anchor mask"), std::string::npos)
      << result.errors.front();
}

TEST(InstrumentorProbePatch, PointsAgreeingOnPolicyAndSourcesShareOneBody) {
  auto target = make_gfx950_kernel_elf_with_two_nops(); // anchors at offsets 0 and 4.
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeMarkerMovS5, kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  for (uint64_t anchor : {uint64_t{0}, uint64_t{4}}) {
    InstrumentationPoint pt;
    pt.anchor_offset = anchor;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    pt.probe_args = {{ProbeArgSource::AnchorExecLo, 0}, {ProbeArgSource::AnchorExecHi, 0}};
    pt.force_full_exec = true;
    instr.add_point(pt);
  }

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 2u);
  EXPECT_EQ(result.patches[0].probe_target_offset, result.patches[1].probe_target_offset);

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const std::vector<uint32_t> text = section_words(patched, ".text");
  constexpr size_t kOriginalTextWords = 2;
  ASSERT_GT(text.size(), kOriginalTextWords);
  const std::vector<uint32_t> cave(text.begin() + kOriginalTextWords, text.end());
  EXPECT_EQ(std::ranges::count(cave, kProbeMarkerMovS5), 1);
}

// An immediate's value is the one part of an argument the probe declaration
// deliberately excludes: the body reveals nothing about which constant it wants,
// and each trampoline materializes its own. Two sites agreeing on the source but
// not the payload are therefore one probe, not two.
TEST(InstrumentorProbePatch, PointsDifferingOnlyInImmediateValuesShareOneBody) {
  auto target = make_gfx950_kernel_elf_with_two_nops(); // anchors at offsets 0 and 4.
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeMarkerMovS5, kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  constexpr uint32_t kFirstValue = 0xAAAAAAAAu;
  constexpr uint32_t kSecondValue = 0xBBBBBBBBu;

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  for (uint64_t anchor : {uint64_t{0}, uint64_t{4}}) {
    InstrumentationPoint pt;
    pt.anchor_offset = anchor;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    pt.probe_args = {probe_arg_imm(anchor == 0 ? kFirstValue : kSecondValue)};
    instr.add_point(pt);
  }

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 2u);
  EXPECT_EQ(result.patches[0].probe_target_offset, result.patches[1].probe_target_offset);

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const std::vector<uint32_t> text = section_words(patched, ".text");
  constexpr size_t kOriginalTextWords = 2;
  ASSERT_GT(text.size(), kOriginalTextWords);
  const std::vector<uint32_t> cave(text.begin() + kOriginalTextWords, text.end());
  EXPECT_EQ(std::ranges::count(cave, kProbeMarkerMovS5), 1);
  // One shared body, but each trampoline still materializes its own constant.
  EXPECT_EQ(std::ranges::count(cave, kFirstValue), 1);
  EXPECT_EQ(std::ranges::count(cave, kSecondValue), 1);
}

// A Wave32 kernel's EXEC is one dword. Passing the high half would hand the
// probe a register the kernel's wave size gives no meaning, so the site is
// rejected rather than delivering it.
TEST(InstrumentorProbePatch, AnchorExecHighDwordOnAWave32KernelFailsClosed) {
  auto target = make_gfx1200_wave32_kernel_elf({0xBF800000u, 0xBF800000u}, /*private_bytes=*/0);
  util::FailureOr<uint32_t> maybe_s_setpc_b64 =
      build_s_setpc_b64(/*s[30:31]=*/30, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(maybe_s_setpc_b64.succeeded());
  auto probe = make_gfx1200_probe_elf("rj_test_probe", {maybe_s_setpc_b64.value()});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Rdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 0;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  pt.probe_args = {{ProbeArgSource::AnchorExecLo, 0}, {ProbeArgSource::AnchorExecHi, 0}};
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("Wave32"), std::string::npos) << result.errors.front();
}

// The same request on a Wave64 kernel is accepted: the gate is the wave size,
// not the source.
TEST(InstrumentorProbePatch, AnchorExecHighDwordOnAWave64KernelIsAccepted) {
  auto target = make_gfx1200_kernel_elf({0xBF800000u, 0xBF800000u}, /*private_bytes=*/0);
  util::FailureOr<uint32_t> maybe_s_setpc_b64_2 =
      build_s_setpc_b64(/*s[30:31]=*/30, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(maybe_s_setpc_b64_2.succeeded());
  auto probe = make_gfx1200_probe_elf("rj_test_probe", {maybe_s_setpc_b64_2.value()});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Rdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 0;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  pt.probe_args = {{ProbeArgSource::AnchorExecLo, 0}, {ProbeArgSource::AnchorExecHi, 0}};
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 1u);
}

namespace {

// gfx1200 `global_store_b32 v0, v1, s[2:3]`, 12 bytes, from
// `llvm-mc -triple=amdgcn -mcpu=gfx1200 -show-encoding`.
constexpr std::array<uint32_t, 3> kGfx12GlobalStoreV0V1S2{0xee068002u, 0x00800000u, 0x00000000u};

// gfx1200 `image_store v[0:3], [v4, v5, v6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D`,
// 12 bytes, from `llvm-mc -triple=amdgcn -mcpu=gfx1200 -show-encoding`.
constexpr std::array<uint32_t, 3> kGfx12ImageStoreV4V5V6{0xd3c18002u, 0x00001000u, 0x00060504u};

// The store, then a return. With @p define_base the body first writes the
// store's SGPR base pair, s[2:3].
std::vector<uint32_t> gfx12_store_probe_body(bool define_base) {
  constexpr util::FailureOr<uint32_t> mov =
      build_s_mov_b64(2, scalar_positive_inline_u32(0), rocjitsu::IsaFamily::Rdna4);
  static_assert(mov.succeeded());
  constexpr util::FailureOr<uint32_t> setpc =
      build_s_setpc_b64(/*s[30:31]=*/30, rocjitsu::IsaFamily::Rdna4);
  static_assert(setpc.succeeded());
  std::vector<uint32_t> body;
  if (define_base) {
    body.push_back(mov.value());
  }
  body.insert(body.end(), kGfx12GlobalStoreV0V1S2.begin(), kGfx12GlobalStoreV0V1S2.end());
  body.push_back(setpc.value());
  return body;
}

// Patch @p body into a Wave32 gfx1200 kernel, passing @p arg_dwords immediate
// arguments in v0 upward.
InstrumentedCodeObjectDebug patch_gfx12_probe(const std::vector<uint32_t> &body,
                                              size_t arg_dwords) {
  auto target = make_gfx1200_wave32_kernel_elf({0xBF800000u, 0xBF800000u}, /*private_bytes=*/0);
  auto probe = make_gfx1200_probe_elf("rj_test_probe", body);
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Rdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 0;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  pt.probe_args.assign(arg_dwords, probe_arg_imm(0));
  instr.add_point(pt);
  return instr.patch_with_debug_summaries();
}

} // namespace

// A probe built around a 12-byte RDNA4 store, with every input defined or
// passed, is admitted and copied into the patched .text word for word.
TEST(InstrumentorProbePatch, Rdna4TwelveByteStoreProbeIsCopiedWhole) {
  const std::vector<uint32_t> body = gfx12_store_probe_body(/*define_base=*/true);
  const auto result = patch_gfx12_probe(body, /*arg_dwords=*/2);
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.patches.size(), 1u);

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const std::vector<uint32_t> text = section_words(patched, ".text");
  const size_t first = result.patches[0].probe_target_offset / sizeof(uint32_t);
  ASSERT_LE(first + body.size(), text.size());
  EXPECT_TRUE(std::equal(body.begin(), body.end(), text.begin() + first));
}

// Without the definition, the store reads s[2:3] before anything writes it, and
// two argument dwords supply only v0 and v1.
TEST(InstrumentorProbePatch, Rdna4TwelveByteStoreProbeWithAnUndefinedBaseIsRefused) {
  const auto result =
      patch_gfx12_probe(gfx12_store_probe_body(/*define_base=*/false), /*arg_dwords=*/2);
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("reads s2, s3 before defining it"), std::string::npos)
      << result.errors.front();
}

// An RDNA4 image store whose address registers, v4..v6, nothing defines. Its
// decoder names no address register, and the four arguments supply the data
// registers v0..v3, so without the image check this probe would be admitted.
TEST(InstrumentorProbePatch, Rdna4ImageProbeIsRefused) {
  std::vector<uint32_t> body;
  for (const uint16_t sgpr : {8, 10, 12, 14}) { // s[8:15], the image descriptor
    util::FailureOr<uint32_t> maybe_s_mov_b64 =
        build_s_mov_b64(sgpr, scalar_positive_inline_u32(0), rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(maybe_s_mov_b64.succeeded());
    body.push_back(maybe_s_mov_b64.value());
  }
  body.insert(body.end(), kGfx12ImageStoreV4V5V6.begin(), kGfx12ImageStoreV4V5V6.end());
  util::FailureOr<uint32_t> maybe_s_setpc_b64_3 =
      build_s_setpc_b64(/*s[30:31]=*/30, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(maybe_s_setpc_b64_3.succeeded());
  body.push_back(maybe_s_setpc_b64_3.value());

  const auto result = patch_gfx12_probe(body, /*arg_dwords=*/4);
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("image instruction"), std::string::npos)
      << result.errors.front();
}

// The ABI fixes the argument VGPRs at v0 upward, so unlike the envelope's SGPR
// temps they cannot be re-picked to fit. The default fixture allocates 8 unified
// VGPRs with the AGPR window at v4, leaving v0..v3 ordinary, so a fifth argument
// would name a register that aliases an AGPR.
TEST(InstrumentorProbePatch, ArgumentsPastTheKernelVgprAllocationFailClosed) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 0;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  pt.probe_args.assign(5, probe_arg_imm(0));
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("v0..v4"), std::string::npos) << result.errors.front();
  EXPECT_NE(result.errors.front().find("only 4 ordinary VGPRs"), std::string::npos)
      << result.errors.front();
}

// Exactly filling the ordinary window is accepted: the gate is ownership, not a
// margin.
TEST(InstrumentorProbePatch, ArgumentsFillingTheOrdinaryVgprWindowAreAccepted) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 0;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  pt.probe_args = {probe_arg_imm(1), probe_arg_imm(2), probe_arg_imm(3), probe_arg_imm(4)};
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 1u);
}

// With more than one kernel there is no single VGPR allocation to bound the
// argument registers against, the same fail-closed shape as the SGPR bound. A
// zero-argument call is unaffected, which the sibling multi-kernel tests cover.
TEST(InstrumentorProbePatch, ArgumentsWithoutASingleKernelDescriptorFailClosed) {
  auto target = make_gfx950_two_kernel_elf({0xBF800000u, 0xBF800000u}, /*private_bytes=*/0);
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 0;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  pt.probe_args = {probe_arg_imm(1)};
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("bound VGPR selection"), std::string::npos)
      << result.errors.front();
}

// DBI analyzes kernels and probes at one wave size per code object, and kernels
// that mix Wave32 and Wave64 have none. Two Wave32 kernels are the control.
TEST(InstrumentorProbePatch, MixedWaveSizesFailClosed) {
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, rocjitsu::IsaFamily::Rdna4);
  static_assert(nop.succeeded());
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(rocjitsu::IsaFamily::Rdna4);
  static_assert(endpgm.succeeded());
  constexpr util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, rocjitsu::IsaFamily::Rdna4);
  static_assert(setpc.succeeded());

  for (const std::array<bool, 2> wave32 : {std::array{true, false}, std::array{true, true}}) {
    const bool mixed = !wave32[1];
    SCOPED_TRACE(mixed ? "mixed" : "both Wave32");
    auto target = make_amdgpu_two_kernel_elf({nop.value(), endpgm.value()},
                                             /*private_bytes=*/0, /*granulated_sgpr_count=*/3,
                                             EF_AMDGPU_MACH_AMDGCN_GFX1200, wave32);
    auto probe = make_gfx1200_probe_elf("rj_test_probe", {setpc.value()});
    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());

    Instrumentor instr(obj, rocjitsu::IsaFamily::Rdna4);
    InstrumentationPoint pt;
    pt.anchor_offset = 0;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    if (!mixed) {
      EXPECT_TRUE(result.errors.empty()) << result.errors.front();
      continue;
    }
    ASSERT_FALSE(result.errors.empty());
    EXPECT_NE(result.errors.front().find("mix Wave32 and Wave64"), std::string::npos)
        << result.errors.front();
  }
}

namespace {

// A probe-call point on @p target fails with @p error from both validate_points()
// and patch(), while an inline-nop point at the same anchor passes both.
void expect_only_probe_calls_refused(const std::vector<uint8_t> &target,
                                     const std::vector<uint8_t> &probe, rocjitsu::IsaFamily arch,
                                     uint64_t anchor_offset, std::string_view error) {
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());
  for (const bool validate : {true, false}) {
    SCOPED_TRACE(validate ? "validate_points" : "patch");
    Instrumentor probe_call(obj, arch);
    InstrumentationPoint pt;
    pt.anchor_offset = anchor_offset;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    probe_call.add_point(pt);
    const std::vector<std::string> errors =
        validate ? probe_call.validate_points().errors : probe_call.patch().errors;
    ASSERT_FALSE(errors.empty());
    EXPECT_NE(errors.front().find(error), std::string::npos) << errors.front();

    Instrumentor inline_nop(obj, arch);
    inline_nop.add_point_by_offset(anchor_offset);
    const std::vector<std::string> nop_errors =
        validate ? inline_nop.validate_points().errors : inline_nop.patch().errors;
    EXPECT_TRUE(nop_errors.empty()) << nop_errors.front();
  }
}

} // namespace

// Both gates refuse a probe call before its body is analyzed. Each probe here
// also reads s3 before defining it, and that must not be the error reported.
TEST(InstrumentorProbePatch, ProbeCallGatesPrecedeProbeAnalysis) {
  constexpr util::FailureOr<uint32_t> cdna4_mov = build_s_mov_b32(4, 3, rocjitsu::IsaFamily::Cdna4);
  static_assert(cdna4_mov.succeeded());
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, rocjitsu::IsaFamily::Rdna4);
  static_assert(nop.succeeded());
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(rocjitsu::IsaFamily::Rdna4);
  static_assert(endpgm.succeeded());
  constexpr util::FailureOr<uint32_t> rdna4_mov = build_s_mov_b32(4, 3, rocjitsu::IsaFamily::Rdna4);
  static_assert(rdna4_mov.succeeded());
  constexpr util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, rocjitsu::IsaFamily::Rdna4);
  static_assert(setpc.succeeded());

  expect_only_probe_calls_refused(
      make_gfx950_elf_with_two_nops(),
      make_gfx950_probe_elf("rj_test_probe", {cdna4_mov.value(), kProbeSetpcS30S31}),
      rocjitsu::IsaFamily::Cdna4, /*anchor_offset=*/4, "discovered kernel descriptor");
  expect_only_probe_calls_refused(
      make_amdgpu_two_kernel_elf({nop.value(), endpgm.value()},
                                 /*private_bytes=*/0, /*granulated_sgpr_count=*/3,
                                 EF_AMDGPU_MACH_AMDGCN_GFX1200, {true, false}),
      make_gfx1200_probe_elf("rj_test_probe", {rdna4_mov.value(), setpc.value()}),
      rocjitsu::IsaFamily::Rdna4, /*anchor_offset=*/0, "mix Wave32 and Wave64");
}

// A Wave32 compare into s2 writes only s2, so a probe that then reads s3 reads a
// register it never defined. The probe is analyzed at its kernel's wave size; at
// Wave64 the compare writes s[2:3] and the same probe is admitted.
TEST(InstrumentorProbePatch, ProbeReadingAboveAWave32CompareIsRefused) {
  constexpr util::FailureOr<uint32_t> setpc =
      build_s_setpc_b64(/*s[30:31]=*/30, rocjitsu::IsaFamily::Rdna4);
  static_assert(setpc.succeeded());
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, rocjitsu::IsaFamily::Rdna4);
  static_assert(nop.succeeded());

  const auto compare =
      rdna4::build_vop3(rdna4::kVCmpEqU32Vop3, {.vdst = 2, .src0 = 128, .src1 = 128});
  const std::vector<uint32_t> body = {
      compare[0],
      compare[1],
      rdna4::build_sop1(rdna4::kSMovB32Sop1, {.ssrc0 = 3, .sdst = 4})[0],
      setpc.value(),
  };
  const std::vector<uint32_t> text = {nop.value(), nop.value()};
  for (const bool wave32 : {true, false}) {
    SCOPED_TRACE(wave32 ? "Wave32" : "Wave64");
    auto target = wave32 ? make_gfx1200_wave32_kernel_elf(text, /*private_bytes=*/0)
                         : make_gfx1200_kernel_elf(text, /*private_bytes=*/0);
    auto probe = make_gfx1200_probe_elf("rj_test_probe", body);
    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());

    Instrumentor instr(obj, rocjitsu::IsaFamily::Rdna4);
    InstrumentationPoint pt;
    pt.anchor_offset = 0;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    if (!wave32) {
      EXPECT_TRUE(result.errors.empty()) << result.errors.front();
      continue;
    }
    ASSERT_FALSE(result.errors.empty());
    EXPECT_NE(result.errors.front().find("reads s3 before defining it"), std::string::npos)
        << result.errors.front();
  }
}

// The kernel holds s3 across the call and has no scratch to spill into. A probe
// comparing into s2 clobbers only s2 in Wave32, so nothing live needs a spill;
// in Wave64 it clobbers s[2:3] and the site is refused for want of scratch.
TEST(InstrumentorProbePatch, ProbeCompareClobbersTheSgprAboveOnlyInWave64) {
  constexpr util::FailureOr<uint32_t> mov =
      build_s_mov_b32(/*sdst=*/3, scalar_positive_inline_u32(42), rocjitsu::IsaFamily::Rdna4);
  static_assert(mov.succeeded());
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, rocjitsu::IsaFamily::Rdna4);
  static_assert(nop.succeeded());
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(rocjitsu::IsaFamily::Rdna4);
  static_assert(endpgm.succeeded());
  constexpr util::FailureOr<uint32_t> setpc =
      build_s_setpc_b64(/*s[30:31]=*/30, rocjitsu::IsaFamily::Rdna4);
  static_assert(setpc.succeeded());

  const std::vector<uint32_t> text = {
      mov.value(),
      nop.value(), // The anchor.
      rdna4::build_vop1(rdna4::kVMovB32Vop1, {.src0 = 3, .vdst = 3})[0],
      endpgm.value(),
  };
  const auto compare =
      rdna4::build_vop3(rdna4::kVCmpEqU32Vop3, {.vdst = 2, .src0 = 128, .src1 = 128});
  const std::vector<uint32_t> body = {compare[0], compare[1], setpc.value()};
  for (const bool wave32 : {true, false}) {
    SCOPED_TRACE(wave32 ? "Wave32" : "Wave64");
    auto target = wave32 ? make_gfx1200_wave32_kernel_elf(text, /*private_bytes=*/0)
                         : make_gfx1200_kernel_elf(text, /*private_bytes=*/0);
    auto probe = make_gfx1200_probe_elf("rj_test_probe", body);
    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());

    Instrumentor instr(obj, rocjitsu::IsaFamily::Rdna4);
    InstrumentationPoint pt;
    pt.anchor_offset = sizeof(uint32_t);
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    if (wave32) {
      EXPECT_TRUE(result.errors.empty()) << result.errors.front();
      continue;
    }
    ASSERT_FALSE(result.errors.empty());
    EXPECT_NE(result.errors.front().find("must spill live registers"), std::string::npos)
        << result.errors.front();
  }
}

//==============================================================================
// The DBI entry prologue
//
// A probe asking for the framework's entry storage makes the instrumentor place
// an entry-prologue stub that defines it in the cave and redirect the kernel
// descriptor to it. These cover the gates
// that refuse a kernel the prologue could not cover, plus the `.rocjitsu.kernarg`
// record the successful path declares.
//==============================================================================

namespace {

// A probe declaring one argument sourced from the framework's entry storage,
// which is what asks the instrumentor for a prologue. Patching one needs the
// patch gates skipped; these tests inspect the planned prologue and never
// dispatch it, so nothing needs the kernarg wrapper.
InstrumentationPoint log_buffer_point(const AmdGpuCodeObject &probe_obj, uint64_t anchor_offset) {
  InstrumentationPoint pt;
  pt.anchor_offset = anchor_offset;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  pt.probe_args = {{ProbeArgSource::LogBufferPtrLo, 0}};
  return pt;
}

// Not payload-aligned, so the wrapper offset is a value only this layout
// produces rather than a round number anything could.
constexpr uint32_t kTestKernargSize = 20;

// gfx950 kernel whose descriptor advertises a kernarg segment pointer, so the
// prologue's success path is reachable. Entry at .text offset 0.
std::vector<uint8_t> make_gfx950_kernarg_kernel_elf() {
  return test::with_descriptor_metadata(
      test::make_kernarg_kernel_elf({0xBF800000u, 0xBF800000u}, /*private_bytes=*/0,
                                    EF_AMDGPU_MACH_AMDGCN_GFX950, kTestKernargSize),
      rocjitsu::IsaFamily::Cdna4);
}

bool contains_words(const std::vector<uint32_t> &haystack, std::span<const uint32_t> needle) {
  return std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end()) !=
         haystack.end();
}

// The SGPR pair the prologue loaded into, recovered from the site that reads it.
// The argument v_mov names the pair, so the site and the prologue agreeing is
// what makes the pair meaningful rather than whatever the planner picked.
//
// This decodes *argument 0*, not "the storage pair": every argument lands in
// v[arg_vgpr_base + i] and arg_vgpr_base is 0, so matching vdst 0 finds whichever
// source the site declared first. Correct only for a point whose first argument
// is LogBufferPtrLo, which is every caller here. Put another source ahead of it
// and this silently returns that one's register instead, so the callers pass
// points built by log_buffer_point().
std::optional<uint16_t> storage_base_from_argument(const std::vector<uint32_t> &trampoline,
                                                   rocjitsu::IsaFamily arch) {
  for (uint16_t sgpr = 0; sgpr < REGISTER_SET_ALLOCATABLE_SGPRS; ++sgpr) {
    const auto mov = build_v_mov_b32_src(/*vdst=*/0, sgpr, arch);
    if (mov.failed()) {
      return std::nullopt;
    }
    if (std::find(trampoline.begin(), trampoline.end(), mov.value()) != trampoline.end()) {
      return sgpr;
    }
  }
  return std::nullopt;
}

// Five argument dwords: the buffer pointer, the Wave64 anchor mask, and a site
// immediate, one more than the kernarg fixture's default allocation leaves
// ordinary on CDNA.
std::vector<ProbeArgValue> five_log_buffer_args() {
  return {{ProbeArgSource::LogBufferPtrLo, 0},
          {ProbeArgSource::LogBufferPtrHi, 0},
          {ProbeArgSource::AnchorExecLo, 0},
          {ProbeArgSource::AnchorExecHi, 0},
          probe_arg_imm(0)};
}

InstrumentedCodeObjectDebug patch_five_log_buffer_args(const std::vector<uint8_t> &target) {
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt = log_buffer_point(probe_obj, /*anchor_offset=*/0);
  pt.probe_args = five_log_buffer_args();
  instr.add_point(pt);
  InstrumentorTestAccess::skip_patch_gates(instr);
  return instr.patch_with_debug_summaries();
}

} // namespace

// A kernarg kernel that declares a wider VGPR window admits the fifth argument:
// 16 unified VGPRs with the AGPR window at v8 leaves v0..v7 ordinary.
TEST(InstrumentorEntryPrologue, AWiderVgprAllocationAdmitsAFifthArgument) {
  namespace kd = rocjitsu::amdhsa;
  const std::vector<uint8_t> target = test::with_descriptor_metadata(
      test::make_kernarg_kernel_elf(
          {0xBF800000u, 0xBF800000u}, /*private_bytes=*/0, EF_AMDGPU_MACH_AMDGCN_GFX950,
          kTestKernargSize, /*wave32=*/false, /*granulated_sgpr_count=*/3, /*entry_text_offset=*/0,
          /*granulated_vgpr_count=*/1, /*accum_offset=*/1),
      rocjitsu::IsaFamily::Cdna4);

  // The patch outcome turns on the AGPR window alone, so check that the helper
  // wrote both fields.
  AmdGpuCodeObject obj(target.data(), target.size());
  ASSERT_TRUE(obj.is_valid());
  const Section *text = obj.text_sections().front();
  const auto kernels = scan_kernel_descriptors(target, text->sectionOffset(), text->size());
  ASSERT_EQ(kernels.size(), 1u);
  const kd::kernel_descriptor_t &desc = kernels.front().descriptor;
  EXPECT_EQ(RJ_AMDHSA_BITS_GET(desc.compute_pgm_rsrc1,
                               kd::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT),
            1u);
  EXPECT_EQ(RJ_AMDHSA_BITS_GET(desc.compute_pgm_rsrc3, kd::COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET),
            1u);

  const auto result = patch_five_log_buffer_args(target);
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  EXPECT_EQ(result.patches.size(), 1u);
}

// Control: the default allocation refuses the same point.
TEST(InstrumentorEntryPrologue, TheDefaultVgprAllocationRefusesAFifthArgument) {
  const auto result = patch_five_log_buffer_args(make_gfx950_kernarg_kernel_elf());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("v0..v4"), std::string::npos) << result.errors.front();
  EXPECT_NE(result.errors.front().find("only 4 ordinary VGPRs"), std::string::npos)
      << result.errors.front();
}

// The prologue loads its pointer out of the kernarg wrapper the CP delivers, so
// a kernel that never receives a kernarg pointer has nothing to load through.
TEST(InstrumentorEntryPrologue, KernelWithoutAKernargPointerFailsClosed) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/4));

  InstrumentorTestAccess::skip_patch_gates(instr);
  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("ENABLE_SGPR_KERNARG_SEGMENT_PTR"), std::string::npos)
      << result.errors.front();
  // The diagnostic names the probe that required a prologue. Without it the
  // rejection reads as unprompted, since nothing in the point asked for one.
  EXPECT_NE(result.errors.front().find("rj_test_probe"), std::string::npos)
      << result.errors.front();
}

TEST(InstrumentorEntryPrologue, NonzeroKernargDescriptorMustAgreeWithMetadataBeforePlanning) {
  const std::vector<uint8_t> body = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const uint32_t declared : {kTestKernargSize, kTestKernargSize + 8}) {
    SCOPED_TRACE(declared);
    std::vector<uint8_t> image = make_gfx950_kernarg_kernel_elf();
    const AmdGpuCodeObject before(image.data(), image.size());
    ASSERT_TRUE(before.is_valid());
    const Section *text = before.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(image, text->sectionOffset(), text->size());
    ASSERT_EQ(kernels.size(), 1u);
    amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
    descriptor.kernarg_size = declared;
    std::memcpy(image.data() + kernels.front().descriptor_file_offset, &descriptor,
                sizeof(descriptor));
    const std::vector<uint8_t> original = image;
    const AmdGpuCodeObject source(image.data(), image.size());
    Instrumentor instrumentor(source, rocjitsu::IsaFamily::Cdna4);
    instrumentor.add_point(log_buffer_point(probe, 4));
    // Isolate planning from resource metadata updates, which already reject
    // this mismatch during production wrapper emission.
    InstrumentorTestAccess::skip_patch_gates(instrumentor);
    const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
    EXPECT_EQ(image, original);
    if (declared == kTestKernargSize) {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_FALSE(result.elf_bytes.empty());
      EXPECT_EQ(result.patches.size(), 1u);
      continue;
    }
    ASSERT_FALSE(result.errors.empty());
    EXPECT_NE(result.errors.front().find("AMDHSA kernarg size disagrees with the descriptor"),
              std::string::npos)
        << result.errors.front();
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.entries.empty());
    EXPECT_TRUE(result.sites.empty());
    EXPECT_TRUE(result.patches.empty());
  }
}

// The prologue runs from a stub dispatch enters at, so the entry is an ordinary
// anchor: a point on it composes, running after the prologue.
TEST(InstrumentorEntryPrologue, PointOnTheKernelEntryComposesWithThePrologue) {
  auto target = make_gfx950_kernarg_kernel_elf(); // entry at .text offset 0.
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/0));

  InstrumentorTestAccess::skip_patch_gates(instr);
  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 1u);
  EXPECT_EQ(result.patches[0].anchor_offset, 0u);

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const auto stub = test::patched_entry_text_offset(patched);
  ASSERT_TRUE(stub.has_value());
  EXPECT_NE(*stub, 0u) << "dispatch still enters at the original entry, skipping the prologue";

  // The entry is spliced to the site's trampoline, and the stub branches to it.
  const std::vector<uint32_t> text = section_words(patched, ".text");
  ASSERT_LT(result.patches[0].trampoline_offset / sizeof(uint32_t), text.size());
  EXPECT_NE(text[0], 0xBF800000u) << "the point on the entry was not spliced";
  const uint64_t branch_pc = result.patches[0].trampoline_offset - sizeof(uint32_t);
  const auto back = compute_sopp_branch_simm16(branch_pc, /*target=*/0);
  ASSERT_TRUE(back.has_value());
  util::FailureOr<uint32_t> maybe_s_branch_6 = build_s_branch(*back, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_branch_6.succeeded());
  EXPECT_EQ(text[branch_pc / sizeof(uint32_t)], maybe_s_branch_6.value())
      << "the stub does not branch to the entry";
}

// The stub's s_branch back to the entry has to reach it, and the alignment
// padding ahead of the stub is what moves it out of range. With the entry at 0
// and a one-word probe body, the stub lands at the first 256-byte boundary past
// .text + 4: a .text of 130812 bytes puts it at 130816, from where its branch
// still reaches the entry; 130816 bytes pushes it to 131072, past the 128 KiB a
// backward s_branch covers. The site sits 8 bytes before the end of .text so its own forward
// branch stays in range and the stub's is the only one that can fail.
namespace {

InstrumentedCodeObjectDebug patch_kernel_of_size(uint64_t text_bytes) {
  std::vector<uint32_t> words(text_bytes / sizeof(uint32_t), 0xBF800000u);
  words.back() = 0xBF810000u;
  const std::vector<uint8_t> target = test::with_descriptor_metadata(
      test::make_kernarg_kernel_elf(words, /*private_bytes=*/0, EF_AMDGPU_MACH_AMDGCN_GFX950,
                                    kTestKernargSize),
      rocjitsu::IsaFamily::Cdna4);
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/text_bytes - 8));
  InstrumentorTestAccess::skip_patch_gates(instr);
  return instr.patch_with_debug_summaries();
}

} // namespace

TEST(InstrumentorEntryPrologue, StubAtTheEdgeOfBranchRangeIsAccepted) {
  auto result = patch_kernel_of_size(130812);
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());

  EXPECT_FALSE(result.trampoline_error);

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const auto stub = test::patched_entry_text_offset(patched);
  ASSERT_TRUE(stub.has_value());
  EXPECT_EQ(*stub, 130816u);
}

TEST(InstrumentorEntryPrologue, StubPaddedOutOfBranchRangeFailsClosed) {
  auto result = patch_kernel_of_size(130816);
  ASSERT_FALSE(result.errors.empty());
  EXPECT_EQ(result.trampoline_error, TrampolineBuildErrorCode::UnsupportedControlTransferRange);
  EXPECT_NE(result.errors.front().find("out of branch range of the kernel entry"),
            std::string::npos)
      << result.errors.front();
  EXPECT_NE(result.errors.front().find("rj_test_probe"), std::string::npos)
      << result.errors.front();
  EXPECT_TRUE(result.elf_bytes.empty()) << "a rejected patch still produced an ELF";
}

// The stub keeps the entry's residue modulo 256, not merely a 256-byte
// alignment, so an entry that is not at a residue of 0 lands the stub off one
// too. Hardware alignment then follows from the entry's own.
TEST(InstrumentorEntryPrologue, StubKeepsANonzeroEntryResidue) {
  constexpr uint64_t kEntry = 8;
  const std::vector<uint8_t> target = test::with_descriptor_metadata(
      test::make_kernarg_kernel_elf(
          {0xBF800000u, 0xBF800000u, 0xBF800000u, 0xBF800000u, 0xBF810000u}, /*private_bytes=*/0,
          EF_AMDGPU_MACH_AMDGCN_GFX950, kTestKernargSize, /*wave32=*/false,
          /*granulated_sgpr_count=*/3, kEntry),
      rocjitsu::IsaFamily::Cdna4);
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/12));

  InstrumentorTestAccess::skip_patch_gates(instr);
  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 1u);

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const auto stub = test::patched_entry_text_offset(patched);
  ASSERT_TRUE(stub.has_value());
  EXPECT_EQ(*stub % 256, kEntry);

  const std::vector<uint32_t> text = section_words(patched, ".text");
  EXPECT_EQ(text[kEntry / sizeof(uint32_t)], 0xBF800000u) << "the kernel entry was overwritten";
  const uint64_t branch_pc = result.patches[0].trampoline_offset - sizeof(uint32_t);
  const auto back = compute_sopp_branch_simm16(branch_pc, kEntry);
  ASSERT_TRUE(back.has_value());
  util::FailureOr<uint32_t> maybe_s_branch_7 = build_s_branch(*back, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_branch_7.succeeded());
  EXPECT_EQ(text[branch_pc / sizeof(uint32_t)], maybe_s_branch_7.value())
      << "the stub does not branch to the entry";
}

// Nothing is written over the entry, so an entry that could not be an anchor is
// no obstacle.
TEST(InstrumentorEntryPrologue, KernelEntryKeepsItsBytes) {
  util::FailureOr<uint32_t> maybe_s_branch_8 = build_s_branch(0, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_branch_8.succeeded());
  const uint32_t branch = maybe_s_branch_8.value();
  const std::vector<uint8_t> target = test::with_descriptor_metadata(
      test::make_kernarg_kernel_elf({branch, 0xBF800000u}, /*private_bytes=*/0,
                                    EF_AMDGPU_MACH_AMDGCN_GFX950, kTestKernargSize),
      rocjitsu::IsaFamily::Cdna4);
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/4));

  InstrumentorTestAccess::skip_patch_gates(instr);
  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const std::vector<uint32_t> text = section_words(patched, ".text");
  ASSERT_FALSE(text.empty());
  EXPECT_EQ(text[0], branch) << "the kernel entry was overwritten";
}

// Both patch entry points require an explicit runtime binding for the kernarg
// wrapper the prologue loads through; default options do not supply one.
TEST(InstrumentorEntryPrologue, PatchRefusesEntryStorageWithoutAWrapper) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  for (const bool with_summaries : {false, true}) {
    SCOPED_TRACE(with_summaries ? "patch_with_debug_summaries()" : "patch()");
    Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
    instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/4));

    const InstrumentedCodeObject result =
        with_summaries ? instr.patch_with_debug_summaries() : instr.patch();
    ASSERT_FALSE(result.errors.empty());
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_NE(result.errors.front().find("kernarg wrapper"), std::string::npos)
        << result.errors.front();
    EXPECT_NE(result.errors.front().find("CallerSuppliedWrapper"), std::string::npos)
        << result.errors.front();
    EXPECT_NE(result.errors.front().find("rj_test_probe"), std::string::npos)
        << result.errors.front();
  }
}

// Instrumentation does not support multi-kernel objects, so neither does the
// prologue. Rejected here rather than downstream at the argument-VGPR bound,
// which would reject it for a reason that reads as unrelated.
TEST(InstrumentorEntryPrologue, MultipleKernelsFailClosed) {
  auto target = make_gfx950_two_kernel_elf({0xBF800000u, 0xBF800000u}, /*private_bytes=*/0);
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/0));

  InstrumentorTestAccess::skip_patch_gates(instr);
  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("multi-kernel code object"), std::string::npos)
      << result.errors.front();
}

// Nothing asks for the storage, so no prologue is planned and no gate applies:
// the descriptor still enters at the original entry.
TEST(InstrumentorEntryPrologue, OrdinaryProbeCallLeavesTheEntryAlone) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  pt.probe_args = {probe_arg_imm(1)};
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const auto entry = test::patched_entry_text_offset(patched);
  ASSERT_TRUE(entry.has_value());
  EXPECT_EQ(*entry, 0u) << "the descriptor was redirected with no prologue to run";
}

// The cave is [probe bodies][s_nop padding][entry stub][trampolines], with the
// descriptor entering at the stub. This is what pins the stub's contents: both
// loads at the offsets the record declares, the restores, and the wait ordered
// between them.
TEST(InstrumentorEntryPrologue, CaveHoldsThePrologueBetweenTheProbeAndTheTrampoline) {
  auto target = make_gfx950_kernarg_kernel_elf();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/4));

  InstrumentorTestAccess::skip_patch_gates(instr);
  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 1u);
  const auto &p = result.patches[0];

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const std::vector<uint32_t> text = section_words(patched, ".text");

  // One probe body, one word long, at the front of the cave, then padding up to
  // the stub the descriptor now enters at, then the stub up to the site's
  // trampoline.
  const uint64_t probe_end = p.probe_target_offset + sizeof(uint32_t);
  const auto stub = test::patched_entry_text_offset(patched);
  ASSERT_TRUE(stub.has_value());
  ASSERT_GE(*stub, probe_end) << "the descriptor does not enter at a stub in the cave";
  ASSERT_GT(p.trampoline_offset, *stub) << "nothing lies between the stub and the trampoline";
  ASSERT_LE(p.trampoline_offset / sizeof(uint32_t), text.size());
  // The original entry is .text offset 0, and hardware takes the entry address
  // shifted right by 8, so the stub keeps the entry's 256-byte residue.
  EXPECT_EQ(*stub % 256, 0u) << "the stub is not at a launchable entry address";
  for (uint64_t off = probe_end; off < *stub; off += sizeof(uint32_t)) {
    EXPECT_EQ(text[off / sizeof(uint32_t)], 0xBF800000u) << "padding at " << off << " is not s_nop";
  }
  const std::vector<uint32_t> prologue(
      text.begin() + static_cast<ptrdiff_t>(*stub / sizeof(uint32_t)),
      text.begin() + static_cast<ptrdiff_t>(p.trampoline_offset / sizeof(uint32_t)));
  const std::vector<uint32_t> trampoline(
      text.begin() + static_cast<ptrdiff_t>(p.trampoline_offset / sizeof(uint32_t)), text.end());

  const auto storage_base = storage_base_from_argument(trampoline, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(storage_base.has_value()) << "the site reads no SGPR pair as its argument";

  // Offsets come from the layout function rather than being written out, because
  // the record round-trip already pins the layout to what a consumer rebuilds.
  const std::array<KernargExtensionPayloadLayout, 1> payloads{kDbiEntryPayloadLayout};
  const auto layout = make_kernarg_extension_layout(kTestKernargSize, payloads);
  ASSERT_TRUE(layout.has_value());

  // Both loads address through the kernarg pair at s[0:1], the only enabled
  // user SGPR in this descriptor.
  const auto load_payload_result = build_s_load_dwordx2(
      *storage_base, /*sbase=*/0, layout->payload_offsets.front(), rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(load_payload_result.succeeded());
  const auto load_payload = load_payload_result.value();
  const auto load_guest_ptr_result =
      build_s_load_dwordx2(static_cast<uint16_t>(*storage_base + 2), /*sbase=*/0,
                           layout->original_kernarg_pointer_offset, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(load_guest_ptr_result.succeeded());
  const auto load_guest_ptr = load_guest_ptr_result.value();
  EXPECT_TRUE(contains_words(prologue, load_payload))
      << "the prologue does not load the payload the record declares";
  EXPECT_TRUE(contains_words(prologue, load_guest_ptr));

  // The restore, without which the guest reads its kernargs through the wrapper.
  util::FailureOr<uint32_t> maybe_s_mov_b32 =
      build_s_mov_b32(0, static_cast<uint16_t>(*storage_base + 2), rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_mov_b32.succeeded());
  const uint32_t restore_lo = maybe_s_mov_b32.value();
  util::FailureOr<uint32_t> maybe_s_mov_b32_2 =
      build_s_mov_b32(1, static_cast<uint16_t>(*storage_base + 3), rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_mov_b32_2.succeeded());
  const uint32_t restore_hi = maybe_s_mov_b32_2.value();
  EXPECT_NE(std::find(prologue.begin(), prologue.end(), restore_lo), prologue.end());
  EXPECT_NE(std::find(prologue.begin(), prologue.end(), restore_hi), prologue.end());

  // The wait sits after both loads and before the restore. The second half is
  // the subtle one: the restore overwrites the SBASE the loads are still in
  // flight against, so a wait placed only ahead of the reads below it would be
  // too late. Both bounds are asserted, since either alone admits a placement
  // that would not work.
  const auto wait_result = build_wait_scalar_loads_complete(rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(wait_result.succeeded());
  const auto wait = wait_result.value();
  const auto wait_it = std::find(prologue.begin(), prologue.end(), wait);
  ASSERT_NE(wait_it, prologue.end()) << "the prologue does not wait for its loads";
  const auto guest_ptr_load_it =
      std::search(prologue.begin(), prologue.end(), load_guest_ptr.begin(), load_guest_ptr.end());
  ASSERT_NE(guest_ptr_load_it, prologue.end());
  EXPECT_LT(guest_ptr_load_it, wait_it) << "the wait runs before a load it is meant to cover";
  EXPECT_LT(wait_it, std::find(prologue.begin(), prologue.end(), restore_lo));

  // The stub ends by branching to the untouched original entry.
  EXPECT_EQ(text[0], 0xBF800000u) << "the kernel entry no longer holds its original s_nop";
  const uint64_t branch_pc = p.trampoline_offset - sizeof(uint32_t);
  const auto back = compute_sopp_branch_simm16(branch_pc, /*target=*/0);
  ASSERT_TRUE(back.has_value());
  util::FailureOr<uint32_t> maybe_s_branch_9 = build_s_branch(*back, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_branch_9.succeeded());
  EXPECT_EQ(prologue.back(), maybe_s_branch_9.value())
      << "the stub does not branch to the original entry";
}

namespace {

// The storage pair a patch chose, recovered through the site that reads it.
// nullopt when the patch failed, with the reason in @p error_out.
std::optional<uint16_t> patch_and_recover_storage(const std::vector<uint32_t> &probe_words,
                                                  std::string *error_out) {
  auto target = make_gfx950_kernarg_kernel_elf();
  auto probe = make_gfx950_probe_elf("rj_test_probe", probe_words);
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/4));

  InstrumentorTestAccess::skip_patch_gates(instr);
  auto result = instr.patch_with_debug_summaries();
  if (!result.errors.empty()) {
    *error_out = result.errors.front();
    return std::nullopt;
  }
  if (result.patches.size() != 1) {
    return std::nullopt;
  }

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  const std::vector<uint32_t> text = section_words(patched, ".text");
  const size_t first = result.patches[0].trampoline_offset / sizeof(uint32_t);
  if (first >= text.size()) {
    return std::nullopt;
  }
  return storage_base_from_argument(
      std::vector<uint32_t>(text.begin() + static_cast<ptrdiff_t>(first), text.end()),
      rocjitsu::IsaFamily::Cdna4);
}

// s_mov_b32 s<n>, 0. Inline constant 0 is scalar source code 128.
util::FailureOr<uint32_t> clobber_sgpr(uint16_t sgpr) {
  return build_s_mov_b32(sgpr, 128, rocjitsu::IsaFamily::Cdna4);
}

} // namespace

// Liveness cannot supply this: the prologue's write lives in the cave, so the
// pair reads dead at every anchor. A probe body writing the chosen pair would
// fail at its every site instead, since the clobber set is a property of the
// body rather than of the anchor.
TEST(InstrumentorEntryPrologue, StorageAvoidsWhatTheProbeBodyClobbers) {
  std::string err;
  const auto baseline = patch_and_recover_storage({kProbeSetpcS30S31}, &err);
  ASSERT_TRUE(baseline.has_value()) << err;
  const uint16_t low = *baseline;
  std::vector<uint32_t> clobbers;
  for (uint16_t offset = 0; offset < 4; ++offset) {
    util::FailureOr<uint32_t> clobber = clobber_sgpr(static_cast<uint16_t>(low + offset));
    ASSERT_TRUE(clobber.succeeded());
    clobbers.push_back(clobber.value());
  }
  clobbers.push_back(kProbeSetpcS30S31);

  // Clobber the run the planner just chose. It has to pick a different one.
  const auto moved = patch_and_recover_storage(clobbers, &err);
  ASSERT_TRUE(moved.has_value()) << err;
  EXPECT_NE(*moved, low);
  // Disjoint from the clobbered run, not merely shifted off its base.
  EXPECT_TRUE(*moved > low + 3 || *moved + 3 < low)
      << "storage s[" << *moved << ":" << *moved + 3 << "] overlaps the probe's clobbers s[" << low
      << ":" << low + 3 << "]";
}

// Runs are 4 SGPRs on an even base below s26, where the fixture's 32-SGPR
// CDNA allocation starts its special-register tail, so a clobber every fourth
// register from s3 leaves every candidate base blocked by a clobber. Failing
// closed is the only safe answer, since the alternative is storage a probe
// overwrites between the prologue and the site.
TEST(InstrumentorEntryPrologue, StorageExhaustedByProbeClobbersFailsClosed) {
  std::vector<uint32_t> body;
  for (uint16_t sgpr = 3; sgpr < 32; sgpr += 4) {
    util::FailureOr<uint32_t> clobber = clobber_sgpr(sgpr);
    ASSERT_TRUE(clobber.succeeded());
    body.push_back(clobber.value());
  }
  body.push_back(kProbeSetpcS30S31);

  std::string err;
  const auto storage = patch_and_recover_storage(body, &err);
  ASSERT_FALSE(storage.has_value()) << "storage was found where no aligned run fits";
  EXPECT_NE(err.find("no free run of"), std::string::npos) << err;
  // The kernel is not at fault, so the diagnostic has to name what asked for a
  // prologue. Otherwise the rejection reads as unprompted.
  EXPECT_NE(err.find("rj_test_probe"), std::string::npos) << err;
}

// The union is over every probe on the object, not only the ones passing the
// pointer on. The pair has to survive from entry to each later site, so a probe
// that never reads it can still destroy it.
TEST(InstrumentorEntryPrologue, StorageAvoidsAProbeThatDoesNotReadIt) {
  std::string err;
  const auto baseline = patch_and_recover_storage({kProbeSetpcS30S31}, &err);
  ASSERT_TRUE(baseline.has_value()) << err;
  const uint16_t low = *baseline;
  std::vector<uint32_t> clobbers;
  for (uint16_t offset = 0; offset < 4; ++offset) {
    util::FailureOr<uint32_t> clobber = clobber_sgpr(static_cast<uint16_t>(low + offset));
    ASSERT_TRUE(clobber.succeeded());
    clobbers.push_back(clobber.value());
  }
  clobbers.push_back(kProbeSetpcS30S31);

  // Three words, so the two probes get distinct sites.
  const std::vector<uint8_t> target = test::with_descriptor_metadata(
      test::make_kernarg_kernel_elf({0xBF800000u, 0xBF800000u, 0xBF800000u}, /*private_bytes=*/0,
                                    EF_AMDGPU_MACH_AMDGCN_GFX950, kTestKernargSize),
      rocjitsu::IsaFamily::Cdna4);
  auto reader = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  auto writer = make_gfx950_probe_elf("rj_test_writer", clobbers);
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject reader_obj(reader.data(), reader.size());
  AmdGpuCodeObject writer_obj(writer.data(), writer.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(reader_obj, /*anchor_offset=*/4));
  // No log-buffer argument: this probe never reads the storage, it only writes
  // over where the storage would otherwise go.
  InstrumentationPoint plain;
  plain.anchor_offset = 8;
  plain.probe_obj = &writer_obj;
  plain.probe_symbol = "rj_test_writer";
  instr.add_point(plain);

  InstrumentorTestAccess::skip_patch_gates(instr);
  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 2u);

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  const std::vector<uint32_t> text = section_words(patched, ".text");
  const auto &reader_patch =
      result.patches[0].anchor_offset == 4 ? result.patches[0] : result.patches[1];
  const size_t first = reader_patch.trampoline_offset / sizeof(uint32_t);
  ASSERT_LT(first, text.size());
  const auto storage = storage_base_from_argument(
      std::vector<uint32_t>(text.begin() + static_cast<ptrdiff_t>(first), text.end()),
      rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(storage.has_value());

  EXPECT_TRUE(*storage > low + 3 || *storage + 3 < low)
      << "storage s[" << *storage << ":" << *storage + 3
      << "] overlaps the clobbers of a probe that never reads it, s[" << low << ":" << low + 3
      << "]";
}

// A runtime builds its wrapper from the record alone, so the layout the record
// implies must be the one the prologue encoded as immediates.
TEST(InstrumentorKernargRecord, DeclaresTheWrapperThePrologueReadsFrom) {
  auto target = make_gfx950_kernarg_kernel_elf();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/4));

  InstrumentorTestAccess::skip_patch_gates(instr);
  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const std::vector<uint8_t> bytes =
      test::section_bytes(patched, kKernargExtensionMetadataSectionName);
  ASSERT_FALSE(bytes.empty()) << "no .rocjitsu.kernarg section was appended";

  const auto parsed = parse_kernarg_extension_metadata(bytes);
  ASSERT_TRUE(parsed.has_value());
  ASSERT_EQ(parsed->size(), 1u);
  const KernargExtensionMetadata &record = parsed->front();
  EXPECT_EQ(record.kernel_name, "test_kernel");
  EXPECT_EQ(record.variant_name, kDbiKernargVariantName);
  EXPECT_EQ(record.original_kernarg_size, kTestKernargSize);
  ASSERT_EQ(record.payloads.size(), 1u);
  EXPECT_EQ(record.payloads.front().name, kDbiEntryPayloadName);
  EXPECT_EQ(record.payloads.front().size, kDbiEntryPayloadLayout.size);
  EXPECT_EQ(record.payloads.front().alignment, kDbiEntryPayloadLayout.alignment);

  // Rebuild from the record's own sizes and alignments, as a consumer would.
  // This pins the record's *fields*, not the layout function: a producer that
  // wrote the wrapper size into original_kernarg_size, or the wrong payload
  // alignment, lands somewhere the prologue does not read from.
  const std::array<KernargExtensionPayloadLayout, 1> payloads{KernargExtensionPayloadLayout{
      .size = record.payloads.front().size, .alignment = record.payloads.front().alignment}};
  const auto rebuilt = make_kernarg_extension_layout(record.original_kernarg_size, payloads);
  ASSERT_TRUE(rebuilt.has_value());
  ASSERT_EQ(rebuilt->payload_offsets.size(), 1u);

  const Section *text = obj.text_sections().front();
  const auto kernels = scan_kernel_descriptors(
      {reinterpret_cast<const uint8_t *>(obj.image_data()), obj.image_size()},
      text->sectionOffset(), text->size());
  ASSERT_EQ(kernels.size(), 1u);
  const auto prologue = build_dbi_entry_prologue(
      kernels.front().descriptor, rocjitsu::IsaFamily::Cdna4, DbiEntryStorage{8, 10});
  ASSERT_TRUE(prologue.has_value());
  EXPECT_EQ(rebuilt->payload_offsets.front(), prologue->payload_byte_offset);
  EXPECT_EQ(rebuilt->original_kernarg_pointer_offset, prologue->original_kernarg_pointer_offset);
}

// The loader-side reader stops at the first section of this name, so a second
// record would be silently ignored. The fixture appends one directly rather than
// instrumenting twice, so the test isolates this check from whatever else a
// second pass over a patched object would run into first.
TEST(InstrumentorKernargRecord, UnspecifiedDescriptorUsesMetadataForItsWrapper) {
  std::vector<uint8_t> image = test::with_resource_metadata(
      test::make_kernarg_kernel_elf({0xbf800000u, 0xbf800000u, 0xbf810000u}, 0,
                                    EF_AMDGPU_MACH_AMDGCN_GFX950, kTestKernargSize, false, 4),
      {{"test_kernel", kTestKernargSize, 16, 4, 0}});
  const AmdGpuCodeObject before(image.data(), image.size());
  const Section *text = before.text_sections().front();
  std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, text->sectionOffset(), text->size());
  ASSERT_EQ(kernels.size(), 1u);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 0;
  std::memcpy(image.data() + kernels.front().descriptor_file_offset, &descriptor,
              sizeof(descriptor));
  const std::vector<uint8_t> original = image;
  const std::vector<uint8_t> body = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  const AmdGpuCodeObject source(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  Instrumentor instrumentor(source, rocjitsu::IsaFamily::Cdna4,
                            {.kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper,
                             .register_growth = std::nullopt});
  instrumentor.add_point(log_buffer_point(probe, 4));
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  const AmdGpuCodeObject prepared(result.elf_bytes.data(), result.elf_bytes.size());
  const std::optional<std::vector<KernargExtensionMetadata>> records =
      parse_kernarg_extension_metadata(
          test::section_bytes(prepared, kKernargExtensionMetadataSectionName));
  ASSERT_TRUE(records);
  ASSERT_EQ(records->size(), 1u);
  EXPECT_EQ(records->front().original_kernarg_size, kTestKernargSize);
  const std::array payloads{kDbiEntryPayloadLayout};
  const std::optional<KernargExtensionLayout> layout =
      make_kernarg_extension_layout(kTestKernargSize, payloads);
  ASSERT_TRUE(layout);
  EXPECT_EQ(result.resources.kernarg_bytes, layout->wrapper_size);
  const Section *prepared_text = prepared.text_sections().front();
  kernels = scan_kernel_descriptors(result.elf_bytes, prepared_text->sectionOffset(),
                                    prepared_text->size());
  ASSERT_EQ(kernels.size(), 1u);
  EXPECT_EQ(kernels.front().descriptor.kernarg_size, layout->wrapper_size);
  EXPECT_EQ(image, original);
}

TEST(InstrumentorKernargRecord, ObjectAlreadyDeclaringAKernargExtensionFailsClosed) {
  auto target = make_gfx950_kernarg_kernel_elf();
  AmdGpuCodeObject plain(target.data(), target.size());
  ASSERT_TRUE(plain.is_valid());

  CodeObjectPatcher patcher(plain);
  const std::vector<uint8_t> foreign_record(16, 0);
  ASSERT_TRUE(
      patcher.append_nonalloc_section(kKernargExtensionMetadataSectionName, foreign_record));
  const std::vector<uint8_t> with_record = patcher.emit();

  AmdGpuCodeObject obj(with_record.data(), with_record.size());
  ASSERT_TRUE(obj.is_valid());
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  instr.add_point(log_buffer_point(probe_obj, /*anchor_offset=*/4));

  InstrumentorTestAccess::skip_patch_gates(instr);
  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty()) << "a second kernarg record was appended";
  EXPECT_NE(result.errors.front().find("already carries"), std::string::npos)
      << result.errors.front();
}

// A record with no prologue would tell a runtime to build a wrapper the kernel
// never reads through.
TEST(InstrumentorKernargRecord, OrdinaryProbeCallDeclaresNothing) {
  auto target = make_gfx950_kernarg_kernel_elf();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  pt.probe_args = {probe_arg_imm(1)};
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  EXPECT_TRUE(test::section_bytes(patched, kKernargExtensionMetadataSectionName).empty());
}

TEST(InstrumentorKernargRecord, UnusedWrapperBindingRetainsTheOriginalKernargAbi) {
  const std::vector<uint8_t> target = make_gfx950_kernarg_kernel_elf();
  const std::vector<uint8_t> body = make_gfx950_probe_elf("plain", {kProbeSetpcS30S31});
  const AmdGpuCodeObject object(target.data(), target.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const InstrumentationKind kind :
       {InstrumentationKind::BeforeInst, InstrumentationKind::KernelEntry}) {
    SCOPED_TRACE(static_cast<int>(kind));
    InstrumentationOptions options;
    options.kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper;
    Instrumentor instrumentor(object, rocjitsu::IsaFamily::Cdna4, options);
    InstrumentationPoint point;
    point.anchor_offset = kind == InstrumentationKind::KernelEntry ? 0 : 4;
    point.kind = kind;
    point.probe_obj = &probe;
    point.probe_symbol = "plain";
    instrumentor.add_point(point);
    const InstrumentedCodeObject result = instrumentor.patch();
    ASSERT_TRUE(result.errors.empty()) << result.errors.front();
    const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(patched.is_valid());
    const Section *text = patched.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(result.elf_bytes, text->sectionOffset(), text->size());
    ASSERT_EQ(kernels.size(), 1u);
    EXPECT_EQ(kernels.front().descriptor.kernarg_size, kTestKernargSize);
    EXPECT_EQ(result.resources.kernarg_bytes, kTestKernargSize);
    EXPECT_TRUE(test::section_bytes(patched, kKernargExtensionMetadataSectionName).empty());
  }
}

// An inline nop has nowhere to put arguments.
TEST(InstrumentorProbePatch, RejectsArgumentsWithoutAProbe) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  AmdGpuCodeObject obj(target.data(), target.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 0;
  pt.probe_args = {probe_arg_imm(1)};
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("probe_args"), std::string::npos) << result.errors.front();
}

// More arguments than the ABI has registers for. Rejected before the count is
// narrowed to uint8_t, which would wrap a large request into a small in-range
// one.
TEST(InstrumentorProbePatch, RejectsMoreArgumentsThanFitInRegisters) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeMarkerMovS5, kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 0;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  pt.probe_args.assign(kMaxProbeArgVgprs + 1, probe_arg_imm(0));
  instr.add_point(pt);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("the limit is"), std::string::npos) << result.errors.front();
}

// Two anchors calling the SAME (probe_obj, symbol) share a single copied body:
// the body is emitted once and both trampolines target that one copy. Locks in
// the resolve_probe_index dedup so a regression that copies per site is caught.
TEST(InstrumentorProbePatch, TwoSitesSharingOneProbeCopyBodyOnce) {
  auto target = make_gfx950_kernel_elf_with_two_nops(); // anchors at offsets 0 and 4.
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeMarkerMovS5, kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  for (uint64_t anchor : {uint64_t{0}, uint64_t{4}}) {
    InstrumentationPoint pt;
    pt.anchor_offset = anchor;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);
  }

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 2u);

  // Both sites resolve to the same copied body at the same offset.
  EXPECT_EQ(result.patches[0].probe_target_offset, result.patches[1].probe_target_offset);

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const std::vector<uint32_t> text = section_words(patched, ".text");
  constexpr size_t kOriginalTextWords = 2; // make_gfx950_elf_with_two_nops(): 8 bytes.
  constexpr uint64_t kCaveStart = kOriginalTextWords * sizeof(uint32_t);
  ASSERT_GT(text.size(), kOriginalTextWords);
  const std::vector<uint32_t> cave(text.begin() + kOriginalTextWords, text.end());

  // Deduped: the body's marker appears exactly once across the appended region.
  EXPECT_EQ(std::ranges::count(cave, kProbeMarkerMovS5), 1);
  EXPECT_EQ(cave.front(), kProbeMarkerMovS5); // body sits ahead of both trampolines.

  // Each trampoline emits its own call and targets the shared body's offset.
  for (const auto &p : result.patches) {
    EXPECT_EQ(p.probe_target_offset, kCaveStart);
    util::FailureOr<uint32_t> maybe_s_swappc_b64_2 =
        build_s_swappc_b64(p.link_pair_base, p.target_pair_base, rocjitsu::IsaFamily::Cdna4);
    ASSERT_TRUE(maybe_s_swappc_b64_2.succeeded());
    const uint32_t swappc = maybe_s_swappc_b64_2.value();
    EXPECT_NE(std::ranges::find(cave, swappc), cave.end());
  }
}

// Two anchors calling DISTINCT probes: both bodies are copied once, in the order
// the probes were first requested, and each trampoline's probe_target_offset
// points at its own body. Catches ordering / wrong-body-target regressions.
TEST(InstrumentorProbePatch, TwoSitesDistinctProbesEachTargetsItsBody) {
  auto target = make_gfx950_kernel_elf_with_two_nops(); // anchors at offsets 0 and 4.
  // Distinguishable 2-word bodies: a unique leading marker then the return.
  auto probe_a = make_gfx950_probe_elf("rj_probe_a", {kProbeMarkerMovS5, kProbeSetpcS30S31});
  auto probe_b = make_gfx950_probe_elf("rj_probe_b", {kProbeMarkerMovS6, kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_a_obj(probe_a.data(), probe_a.size());
  AmdGpuCodeObject probe_b_obj(probe_b.data(), probe_b.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt_a;
  pt_a.anchor_offset = 0; // requested first -> body A laid out first.
  pt_a.probe_obj = &probe_a_obj;
  pt_a.probe_symbol = "rj_probe_a";
  instr.add_point(pt_a);
  InstrumentationPoint pt_b;
  pt_b.anchor_offset = 4;
  pt_b.probe_obj = &probe_b_obj;
  pt_b.probe_symbol = "rj_probe_b";
  instr.add_point(pt_b);

  auto result = instr.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty())
      << (result.errors.empty() ? std::string{} : result.errors.front());
  ASSERT_EQ(result.patches.size(), 2u);

  AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const std::vector<uint32_t> text = section_words(patched, ".text");
  constexpr size_t kOriginalTextWords = 2;
  constexpr uint64_t kCaveStart = kOriginalTextWords * sizeof(uint32_t);
  ASSERT_GT(text.size(), kOriginalTextWords);
  const std::vector<uint32_t> cave(text.begin() + kOriginalTextWords, text.end());

  // Each distinct body is copied exactly once.
  EXPECT_EQ(std::ranges::count(cave, kProbeMarkerMovS5), 1);
  EXPECT_EQ(std::ranges::count(cave, kProbeMarkerMovS6), 1);
  // ...and in request order: body A (marker mov s5) precedes body B (marker s6).
  const auto a_it = std::ranges::find(cave, kProbeMarkerMovS5);
  const auto b_it = std::ranges::find(cave, kProbeMarkerMovS6);
  ASSERT_NE(a_it, cave.end());
  ASSERT_NE(b_it, cave.end());
  EXPECT_LT(a_it, b_it);

  // Each patch's probe_target_offset points at the first word of its own body.
  auto marker_at = [&](uint64_t target_offset) -> uint32_t {
    const size_t idx = (target_offset - kCaveStart) / sizeof(uint32_t);
    return idx < cave.size() ? cave[idx] : 0u;
  };
  for (const auto &p : result.patches) {
    const uint32_t expected =
        p.probe_symbol == "rj_probe_a" ? kProbeMarkerMovS5 : kProbeMarkerMovS6;
    EXPECT_EQ(marker_at(p.probe_target_offset), expected)
        << "patch for " << p.probe_symbol << " targets the wrong body";
  }
  // The two bodies target different offsets.
  EXPECT_NE(result.patches[0].probe_target_offset, result.patches[1].probe_target_offset);
}

TEST(InstrumentorProbePatch, UnknownProbeSymbolFailsClosed) {
  auto target = make_gfx950_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "does_not_exist";
  instr.add_point(pt);

  auto result = instr.patch();
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_FALSE(result.errors.empty());
}

TEST(InstrumentorProbePatch, ProbeObjWithoutSymbolFailsClosed) {
  auto target = make_gfx950_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj; // symbol intentionally left empty
  instr.add_point(pt);

  auto result = instr.patch();
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_FALSE(result.errors.empty());
}

// A probe body that overwrites its own return-link pair (s30) before the closing
// s_setpc_b64 s[30:31] must be rejected: it would return through a corrupted PC.
// build_probe_callable accepts it (the final instruction is still the setpc), so
// the orchestrator's check_probe_link_pair is what fails closed.
TEST(InstrumentorProbePatch, ProbeClobberingLinkPairFailsClosed) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeMovS30_0, kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  instr.add_point(pt);

  auto result = instr.patch();
  EXPECT_TRUE(result.elf_bytes.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("return-link pair"), std::string::npos)
      << "error was: " << result.errors.front();
}

// A probe reading v31 without defining it wants workitem_id_x, which only the
// kernel's own entry prologue produces. Nothing in the instrumentation path
// supplies it, so the site is rejected rather than silently handed whatever the
// instrumented kernel left in v31.
TEST(InstrumentorProbePatch, ProbeWithImplicitLiveInFailsClosed) {
  auto target = make_gfx950_kernel_elf_with_two_nops();
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeMovV0FromV31, kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  instr.add_point(pt);

  auto result = instr.patch();
  EXPECT_TRUE(result.elf_bytes.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("v31"), std::string::npos)
      << "error was: " << result.errors.front();
  EXPECT_NE(result.errors.front().find("before defining it"), std::string::npos)
      << "error was: " << result.errors.front();
}

// A probe call needs the kernel's SGPR allocation to bound temp selection. On a
// descriptorless object that bound is unknown, so the call fails closed rather than
// fall back to the device-wide default (which could pick temps past the allocation).
TEST(InstrumentorProbePatch, DescriptorlessProbeCallFailsClosed) {
  auto target = make_gfx950_elf_with_two_nops(); // no `.kd` descriptor
  auto probe = make_gfx950_probe_elf("rj_test_probe", {kProbeSetpcS30S31});
  AmdGpuCodeObject obj(target.data(), target.size());
  AmdGpuCodeObject probe_obj(probe.data(), probe.size());

  Instrumentor instr(obj, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint pt;
  pt.anchor_offset = 4;
  pt.probe_obj = &probe_obj;
  pt.probe_symbol = "rj_test_probe";
  instr.add_point(pt);

  auto result = instr.patch();
  EXPECT_TRUE(result.elf_bytes.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("discovered kernel descriptor"), std::string::npos)
      << "error was: " << result.errors.front();
}

// Section 8: probe-call register spilling (end-to-end)

// True if `w` is a SOP1 s_mov (opcode `mov_op`) whose scalar source (save,
// as_src=true) or scalar destination (restore, as_src=false) is `operand`. Used
// to spot the special-state save/restore s_mov pair regardless of which dead SGPR
// temp the planner happened to pick.
[[nodiscard]] bool is_special_mov(uint32_t w, uint32_t mov_op, uint16_t operand, bool as_src) {
  if ((w >> 23) != kSop1EncodingPrefix) {
    return false;
  }
  if (((w >> 8) & 0xFFu) != mov_op) {
    return false;
  }
  const uint16_t field =
      as_src ? static_cast<uint16_t>(w & 0xFFu) : static_cast<uint16_t>((w >> 16) & 0x7Fu);
  return field == operand;
}

// True if `cave` holds a special-state s_mov as is_special_mov() defines it.
[[nodiscard]] bool cave_has_special_mov(const std::vector<uint32_t> &cave, uint32_t mov_op,
                                        uint16_t operand, bool as_src) {
  return std::ranges::any_of(
      cave, [&](uint32_t w) { return is_special_mov(w, mov_op, operand, as_src); });
}

// Anchors that read a register the envelope restores right before them. Same
// encoding on gfx942 and gfx950 (llvm-mc).
// global_load_dword v1, v0, s[8:9]: reads s[8:9] as saddr and v0 as the offset.
constexpr std::array<uint32_t, 2> kGlobalLoadV1V0S8 = {0xDC508000u, 0x01080000u};

// DBI probe-call spill path: static e2e over CDNA3 (gfx942), CDNA4 (gfx950), and
// RDNA4 (gfx1200). CDNA shares one GFX9 FLAT-scratch bracket on wave64; RDNA4 uses
// VSCRATCH on wave32. One base fixture drives the shared patch/extract flow -- the
// arch differs only in its {kernel, probe} ELF factory pair and the setpc word.
// Per-arch derived fixtures pin the arch; TEST_F names read <Arch>ProbeSpill.<Case>.

// The arch-varying inputs: the ISA enum plus its {kernel, probe} ELF factories.
struct SpillArch {
  rocjitsu::IsaFamily arch;
  std::vector<uint8_t> (*make_kernel)(const std::vector<uint32_t> &, uint32_t, uint32_t, uint32_t,
                                      uint32_t);
  std::vector<uint8_t> (*make_probe)(std::string_view, const std::vector<uint32_t> &);
};
inline SpillArch cdna3_probe_spill_arch() {
  return {rocjitsu::IsaFamily::Cdna3, &make_gfx942_kernel_elf, &make_gfx942_probe_elf};
}
inline SpillArch cdna4_probe_spill_arch() {
  return {rocjitsu::IsaFamily::Cdna4, &make_gfx950_kernel_elf, &make_gfx950_probe_elf};
}
inline SpillArch rdna4_probe_spill_arch() {
  return {rocjitsu::IsaFamily::Rdna4, &make_gfx1200_kernel_elf, &make_gfx1200_probe_elf};
}

class InstrProbeSpillBase : public ::testing::Test {
protected:
  explicit InstrProbeSpillBase(SpillArch a) : a_(a) {}
  rocjitsu::IsaFamily arch() const { return a_.arch; }
  void SetUp() override {
    util::FailureOr<uint32_t> endpgm_word = build_s_endpgm(a_.arch);
    ASSERT_TRUE(endpgm_word.succeeded());
    endpgm_word_ = endpgm_word.value();
    util::FailureOr<uint32_t> setpc_word = build_s_setpc_b64(/*s[30:31]=*/30, a_.arch);
    ASSERT_TRUE(setpc_word.succeeded());
    setpc_word_ = setpc_word.value();
    util::FailureOr<uint32_t> mov_b32_op = sop1_op_mov_b32(a_.arch);
    ASSERT_TRUE(mov_b32_op.succeeded());
    mov_b32_op_ = mov_b32_op.value();
    util::FailureOr<uint32_t> mov_b64_op = sop1_op_mov_b64(a_.arch);
    ASSERT_TRUE(mov_b64_op.succeeded());
    mov_b64_op_ = mov_b64_op.value();
    util::FailureOr<uint16_t> exec_lo = scalar_operand_exec_lo(a_.arch);
    ASSERT_TRUE(exec_lo.succeeded());
    exec_lo_ = exec_lo.value();
    util::FailureOr<uint16_t> vcc_lo = scalar_operand_vcc_lo(a_.arch);
    ASSERT_TRUE(vcc_lo.succeeded());
    vcc_lo_ = vcc_lo.value();
    util::FailureOr<uint16_t> m0 = scalar_operand_m0(a_.arch);
    ASSERT_TRUE(m0.succeeded());
    m0_ = m0.value();
  }
  uint32_t endpgm() const { return endpgm_word_; }
  uint32_t setpc() const { return setpc_word_; }

  // Cave (trampoline body appended after the original text) plus the patched
  // kernel's private_segment_fixed_size.
  struct Caved {
    std::vector<uint32_t> cave;
    uint32_t scratch = 0;
  };

  // Full probe-call patch: dispatch one point at offset 0 over `kernel_body` (the
  // original .text) with a probe of `probe_body`. Returns the cave (text past the
  // original words) and the patched scratch size; empty cave on failure.
  // granulated_vgpr_count / accum_offset shape the descriptor's VGPR/AccVGPR window
  // for AGPR tests; the defaults reproduce the historical CDNA shape.
  Caved patch_spill(const std::vector<uint32_t> &kernel_body,
                    const std::vector<uint32_t> &probe_body, uint32_t private_bytes,
                    uint32_t granulated_vgpr_count = 0, uint32_t accum_offset = 0) {
    std::vector<uint8_t> target =
        kernel_elf(kernel_body, private_bytes, granulated_vgpr_count, accum_offset);
    if (private_bytes != 0) {
      target = test::with_descriptor_metadata(target, a_.arch);
    }
    auto probe = a_.make_probe("rj_test_probe", probe_body);
    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    EXPECT_TRUE(obj.is_valid());
    EXPECT_TRUE(probe_obj.is_valid());

    Instrumentor instr(obj, a_.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = 0;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);

    auto result = instr.patch_with_debug_summaries();
    EXPECT_TRUE(result.errors.empty())
        << (result.errors.empty() ? std::string{} : result.errors.front());
    if (!result.errors.empty()) {
      return {};
    }
    EXPECT_EQ(result.patches.size(), 1u);
    EXPECT_TRUE(result.patches[0].is_probe_call);

    AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    EXPECT_TRUE(patched.is_valid());
    const std::vector<uint32_t> text = section_words(patched, ".text");
    if (text.size() <= kernel_body.size()) {
      return {};
    }
    return {std::vector<uint32_t>(text.begin() + kernel_body.size(), text.end()),
            patched_private_segment_size(patched)};
  }

  // Arch's single-kernel target ELF / probe ELF for this fixture's arch.
  std::vector<uint8_t> kernel_elf(const std::vector<uint32_t> &body, uint32_t private_bytes,
                                  uint32_t granulated_vgpr_count = 0, uint32_t accum_offset = 0) {
    const uint32_t granulated_sgpr_count =
        arch() == rocjitsu::IsaFamily::Cdna3 ? test::kCallableProbeGranulatedSgprCount : 3u;
    return a_.make_kernel(body, private_bytes, granulated_sgpr_count, granulated_vgpr_count,
                          accum_offset);
  }
  std::vector<uint8_t> probe_elf(const std::vector<uint32_t> &body) {
    return a_.make_probe("rj_test_probe", body);
  }

  // Fail-closed patch over prebuilt ELF bytes: returns the raw result for
  // empty-elf / error-substring checks (covers the two-kernel case too).
  InstrumentedCodeObject patch_expecting_result(const std::vector<uint8_t> &target,
                                                const std::vector<uint8_t> &probe) {
    AmdGpuCodeObject obj(target.data(), target.size());
    AmdGpuCodeObject probe_obj(probe.data(), probe.size());
    Instrumentor instr(obj, a_.arch);
    InstrumentationPoint pt;
    pt.anchor_offset = 0;
    pt.probe_obj = &probe_obj;
    pt.probe_symbol = "rj_test_probe";
    instr.add_point(pt);
    return instr.patch();
  }

  // Assert a fail-closed patch: empty ELF and an error mentioning `needle`.
  void expect_failure_containing(const InstrumentedCodeObject &r, std::string_view needle) {
    EXPECT_TRUE(r.elf_bytes.empty());
    ASSERT_FALSE(r.errors.empty());
    EXPECT_NE(r.errors.front().find(needle), std::string::npos)
        << "error was: " << r.errors.front();
  }

  // Patch a probe that clobbers one special register on a zero-scratch kernel
  // whose anchor (v_mov v3, v2) needs no spill, isolating the save/restore.
  // The compare's vsrc1 is v0, so the body defines v0 before reading it. A probe
  // that read v0 cold would be rejected as having an implicit live-in, which is
  // a different gate than the special-state preservation under test here.
  std::vector<uint32_t> patch_probe_clobbering(uint32_t probe_clobber_word) {
    Caved c = patch_spill({kMovV3V2, endpgm()}, {kMovV0Zero, probe_clobber_word, setpc()},
                          /*private_bytes=*/0);
    EXPECT_EQ(c.scratch, 0u) << "special-state preservation needs no scratch";
    return c.cave;
  }

  // The architecture-complete load drain opens the probe-call envelope, ahead of the
  // special-state saves and `first_spill_op` (the first store on the VGPR path, the
  // first writelane on the SGPR path), so a register whose producing load is still
  // pending is stored final-valued, not stale.
  void expect_drain_before_store(const std::vector<uint32_t> &cave,
                                 const std::vector<uint32_t> &first_spill_op) {
    const util::FailureOr<std::vector<uint32_t>> maybe_drain =
        build_wait_all_loads_complete(a_.arch);
    ASSERT_TRUE(maybe_drain.succeeded());
    const auto &drain = maybe_drain.value();
    auto op = std::ranges::search(cave, first_spill_op).begin();
    ASSERT_NE(op, cave.end());
    EXPECT_NE(std::ranges::search(std::ranges::subrange(cave.begin(), op), drain).begin(), op)
        << "no load drain before the first spill op";
  }

  // The matching drain is emitted immediately after the probe call returns, ahead of
  // any restoration, so a probe's own still-in-flight load cannot retire onto a just-
  // restored register -- on RDNA4 the per-fill s_wait_loadcnt misses a scalar s_load
  // (KMCNT). It sits after the prologue op (`first_spill_op`, before the call) and
  // before `first_fill_load` (the first epilogue scratch load), i.e. after the
  // s_swappc_b64 return.
  void expect_drain_after_return(const std::vector<uint32_t> &cave,
                                 const std::vector<uint32_t> &first_spill_op,
                                 const std::vector<uint32_t> &first_fill_load) {
    const util::FailureOr<std::vector<uint32_t>> maybe_drain =
        build_wait_all_loads_complete(a_.arch);
    ASSERT_TRUE(maybe_drain.succeeded());
    const auto &drain = maybe_drain.value();
    auto op = std::ranges::search(cave, first_spill_op).begin();
    ASSERT_NE(op, cave.end());
    auto fill = std::ranges::search(std::ranges::subrange(op, cave.end()), first_fill_load).begin();
    ASSERT_NE(fill, cave.end());
    EXPECT_NE(std::ranges::search(std::ranges::subrange(op, fill), drain).begin(), fill)
        << "no load drain after the call return, before the first spill fill";
  }

  // Assert v`vgpr`'s spill words are in `cave`: a scratch store (prologue) and load
  // (epilogue) at slot `off`. Checks the words appear, not their order or the
  // descriptor size -- callers assert the load wait, drain, and scratch growth.
  void expect_vgpr_spill_present(const std::vector<uint32_t> &cave, uint16_t vgpr, uint32_t off) {
    const util::FailureOr<std::vector<uint32_t>> maybe_store =
        build_scratch_store_dword(vgpr, off, a_.arch);
    ASSERT_TRUE(maybe_store.succeeded());
    const auto &store = maybe_store.value();
    const util::FailureOr<std::vector<uint32_t>> maybe_load =
        build_scratch_load_dword(vgpr, off, a_.arch);
    ASSERT_TRUE(maybe_load.succeeded());
    const auto &load = maybe_load.value();
    EXPECT_NE(std::ranges::search(cave, store).begin(), cave.end())
        << "missing store for v" << vgpr;
    EXPECT_NE(std::ranges::search(cave, load).begin(), cave.end()) << "missing load for v" << vgpr;
  }

  // Assert s`sgpr`'s spill words are in `cave`: writelane + scratch store (prologue)
  // and scratch load + readlane (epilogue), bridged through v0 at slot `off`. Checks
  // the words appear, not their order or the descriptor size -- callers assert the
  // load wait, drain, and scratch growth.
  void expect_sgpr_spill_present(const std::vector<uint32_t> &cave, uint16_t sgpr, uint32_t off) {
    const util::FailureOr<std::array<uint32_t, 2>> maybe_writelane =
        build_v_writelane_b32(/*bridge=*/0, sgpr, /*lane=*/0, a_.arch);
    ASSERT_TRUE(maybe_writelane.succeeded());
    const auto &writelane = maybe_writelane.value();
    const util::FailureOr<std::vector<uint32_t>> maybe_store =
        build_scratch_store_dword(/*bridge=*/0, off, a_.arch);
    ASSERT_TRUE(maybe_store.succeeded());
    const auto &store = maybe_store.value();
    const util::FailureOr<std::vector<uint32_t>> maybe_load =
        build_scratch_load_dword(/*bridge=*/0, off, a_.arch);
    ASSERT_TRUE(maybe_load.succeeded());
    const auto &load = maybe_load.value();
    const util::FailureOr<std::array<uint32_t, 2>> maybe_readlane =
        build_v_readlane_b32(sgpr, /*bridge=*/0, /*lane=*/0, a_.arch);
    ASSERT_TRUE(maybe_readlane.succeeded());
    const auto &readlane = maybe_readlane.value();
    EXPECT_NE(std::ranges::search(cave, writelane).begin(), cave.end())
        << "missing writelane for s" << sgpr;
    EXPECT_NE(std::ranges::search(cave, store).begin(), cave.end())
        << "missing store for s" << sgpr;
    EXPECT_NE(std::ranges::search(cave, load).begin(), cave.end()) << "missing load for s" << sgpr;
    EXPECT_NE(std::ranges::search(cave, readlane).begin(), cave.end())
        << "missing readlane for s" << sgpr;
  }

  // Assert AccVGPR acc`acc`'s spill words are in `cave`: a scratch store (prologue) and
  // load (epilogue) at slot `off`, both carrying the `acc` bit (a direct accumulator-file
  // spill, no bridge). Checks the words appear, not their order or the descriptor size.
  void expect_acc_spill_present(const std::vector<uint32_t> &cave, uint16_t acc, uint32_t off) {
    const util::FailureOr<std::vector<uint32_t>> maybe_store =
        build_scratch_store_dword(acc, off, a_.arch, nullptr, /*acc=*/true);
    ASSERT_TRUE(maybe_store.succeeded());
    const auto &store = maybe_store.value();
    const util::FailureOr<std::vector<uint32_t>> maybe_load =
        build_scratch_load_dword(acc, off, a_.arch, nullptr, /*acc=*/true);
    ASSERT_TRUE(maybe_load.succeeded());
    const auto &load = maybe_load.value();
    EXPECT_NE(std::ranges::search(cave, store).begin(), cave.end())
        << "missing store for acc" << acc;
    EXPECT_NE(std::ranges::search(cave, load).begin(), cave.end()) << "missing load for acc" << acc;
  }

  // Assert the standard single-VGPR spill in `caved`: v2 stored/reloaded at slot 64,
  // the reload guarded by a load wait, the boundary drain before the store and after
  // the call return, and the descriptor grown by one slot (64 -> 68).
  void expect_vgpr_spill(const Caved &caved) {
    const std::vector<uint32_t> &cave = caved.cave;
    expect_vgpr_spill_present(cave, /*vgpr=*/2, /*off=*/64);
    const util::FailureOr<uint32_t> maybe_wait_loads_complete = build_wait_loads_complete(a_.arch);
    ASSERT_TRUE(maybe_wait_loads_complete.succeeded());
    EXPECT_NE(std::ranges::find(cave, maybe_wait_loads_complete.value()), cave.end());
    const util::FailureOr<std::vector<uint32_t>> maybe_store =
        build_scratch_store_dword(/*vgpr=*/2, /*off=*/64, a_.arch);
    ASSERT_TRUE(maybe_store.succeeded());
    const auto &store = maybe_store.value();
    expect_drain_before_store(cave, store);
    const util::FailureOr<std::vector<uint32_t>> maybe_scratch_load_dword =
        build_scratch_load_dword(/*vgpr=*/2, /*off=*/64, a_.arch);
    ASSERT_TRUE(maybe_scratch_load_dword.succeeded());
    expect_drain_after_return(cave, store, maybe_scratch_load_dword.value());
    EXPECT_EQ(caved.scratch, 68u);
  }

  // Assert the standard single-SGPR spill in `caved`: s8 bridged through v0, stored/reloaded
  // at slot 64, the reload guarded by a load wait, the boundary drain before the first spill
  // op (the writelane) and after the call return, and the descriptor grown by one slot
  // (64 -> 68).
  void expect_sgpr_spill(const Caved &caved) {
    const std::vector<uint32_t> &cave = caved.cave;
    expect_sgpr_spill_present(cave, /*sgpr=*/8, /*off=*/64);
    const util::FailureOr<uint32_t> maybe_wait_loads_complete = build_wait_loads_complete(a_.arch);
    ASSERT_TRUE(maybe_wait_loads_complete.succeeded());
    EXPECT_NE(std::ranges::find(cave, maybe_wait_loads_complete.value()), cave.end());
    const util::FailureOr<std::array<uint32_t, 2>> maybe_writelane =
        build_v_writelane_b32(/*bridge=*/0, /*sgpr=*/8, /*lane=*/0, a_.arch);
    ASSERT_TRUE(maybe_writelane.succeeded());
    const auto &writelane = maybe_writelane.value();
    const std::vector<uint32_t> writelane_words{writelane.begin(), writelane.end()};
    expect_drain_before_store(cave, writelane_words);
    const util::FailureOr<std::vector<uint32_t>> maybe_scratch_load_dword =
        build_scratch_load_dword(/*bridge=*/0, /*off=*/64, a_.arch);
    ASSERT_TRUE(maybe_scratch_load_dword.succeeded());
    expect_drain_after_return(cave, writelane_words, maybe_scratch_load_dword.value());
    EXPECT_EQ(caved.scratch, 68u);
  }

  // Assert the standard single-AccVGPR spill in `caved`: acc0 stored/reloaded at slot 64
  // via the `acc` bit (no bridge), the prologue drain immediately before the store and the
  // boundary drain after the call return before the fill, and the descriptor grown by one
  // slot (64 -> 68). The positional drain checks matter because on CDNA the drain, load wait,
  // and store wait all encode as the same s_waitcnt 0, so a bare "an s_waitcnt 0 exists" search
  // would pass even with the store's guarding drain gone.
  void expect_acc_spill(const Caved &caved) {
    const std::vector<uint32_t> &cave = caved.cave;
    expect_acc_spill_present(cave, /*acc=*/0, /*off=*/64);
    const util::FailureOr<uint32_t> maybe_wait_loads_complete = build_wait_loads_complete(a_.arch);
    ASSERT_TRUE(maybe_wait_loads_complete.succeeded());
    EXPECT_NE(std::ranges::find(cave, maybe_wait_loads_complete.value()), cave.end());
    const util::FailureOr<std::vector<uint32_t>> maybe_store =
        build_scratch_store_dword(/*vdata=*/0, /*off=*/64, a_.arch, nullptr, /*acc=*/true);
    ASSERT_TRUE(maybe_store.succeeded());
    const auto &store = maybe_store.value();
    expect_drain_before_store(cave, store);
    const util::FailureOr<std::vector<uint32_t>> maybe_scratch_load_dword =
        build_scratch_load_dword(/*vdst=*/0, /*off=*/64, a_.arch, nullptr, /*acc=*/true);
    ASSERT_TRUE(maybe_scratch_load_dword.succeeded());
    expect_drain_after_return(cave, store, maybe_scratch_load_dword.value());
    EXPECT_EQ(caved.scratch, 68u);
  }

  // Assert an AccVGPR tuple spill in `caved`: acc0-3 each stored/reloaded straight to
  // scratch via the `acc` bit in acc order at slots 64/68/72/76, the reload guarded by a
  // load wait, and the descriptor grown to cover all four (64 -> 80). Used by the MFMA
  // acc_cd fixtures.
  void expect_acc_tuple_spill(const Caved &caved) {
    const std::vector<uint32_t> &cave = caved.cave;
    expect_acc_spill_present(cave, /*acc=*/0, /*off=*/64);
    expect_acc_spill_present(cave, /*acc=*/1, /*off=*/68);
    expect_acc_spill_present(cave, /*acc=*/2, /*off=*/72);
    expect_acc_spill_present(cave, /*acc=*/3, /*off=*/76);
    const util::FailureOr<uint32_t> maybe_wait_loads_complete = build_wait_loads_complete(a_.arch);
    ASSERT_TRUE(maybe_wait_loads_complete.succeeded());
    EXPECT_NE(std::ranges::find(cave, maybe_wait_loads_complete.value()), cave.end());
    EXPECT_EQ(caved.scratch, 80u);
  }

  // Assert the cave both saves and restores `operand` via an s_mov of `mov_op`.
  void expect_special_preserved(const std::vector<uint32_t> &cave, uint32_t mov_op,
                                uint16_t operand) {
    EXPECT_TRUE(cave_has_special_mov(cave, mov_op, operand, /*as_src=*/true))
        << "missing special-state save (s_mov tmp, <reg>)";
    EXPECT_TRUE(cave_has_special_mov(cave, mov_op, operand, /*as_src=*/false))
        << "missing special-state restore (s_mov <reg>, tmp)";
  }

  // A kernel with zero fixed scratch cannot be spilled into and fails closed.
  void expect_zero_scratch_fails_closed() {
    expect_failure_containing(
        patch_expecting_result(kernel_elf({kMovV3V2, endpgm()}, /*private_bytes=*/0),
                               probe_elf({kMovV2Zero, setpc()})),
        "fixed scratch");
  }

  // A probe that clobbers EXEC is preserved: s_mov_b64 tmp, exec (save) / s_mov_b64
  // exec, tmp (restore). On RDNA4 the save/restore stays wave64-shaped even on wave32
  // (width hardcoded to 2); EXEC_LO round-trips correctly.
  void expect_preserves_clobbered_exec() {
    util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(exec_lo_, /*inline 0=*/128, arch());
    ASSERT_TRUE(maybe_clobber.succeeded());
    const uint32_t clobber = maybe_clobber.value();
    const std::vector<uint32_t> cave = patch_probe_clobbering(clobber);
    ASSERT_FALSE(cave.empty());
    expect_special_preserved(cave, mov_b64_op_, exec_lo_);
  }

  // VCC is preserved the same way (64-bit pair).
  void expect_preserves_clobbered_vcc() {
    util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(vcc_lo_, /*inline 0=*/128, arch());
    ASSERT_TRUE(maybe_clobber.succeeded());
    const uint32_t clobber = maybe_clobber.value();
    const std::vector<uint32_t> cave = patch_probe_clobbering(clobber);
    ASSERT_FALSE(cave.empty());
    expect_special_preserved(cave, mov_b64_op_, vcc_lo_);
  }

  // M0 is preserved with a single 32-bit s_mov (m0 = 124 on CDNA4, 125 on RDNA4).
  void expect_preserves_clobbered_m0() {
    util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(m0_, /*inline 0=*/128, arch());
    ASSERT_TRUE(maybe_clobber.succeeded());
    const uint16_t m0 = m0_;
    const std::vector<uint32_t> cave = patch_probe_clobbering(maybe_clobber.value());
    ASSERT_FALSE(cave.empty());
    expect_special_preserved(cave, mov_b32_op_, m0);
  }

  // EXEC and VCC are preserved unconditionally, even when the probe body touches
  // neither explicitly. The clobber summary sees only explicit operands, so implicit
  // defs (v_cmp->VCC, v_cmpx->EXEC) would otherwise slip through; always saving both
  // closes that hole. Probe body here is a bare s_nop (no special-state operand).
  void expect_preserves_exec_and_vcc_unconditionally() {
    util::FailureOr<uint32_t> maybe_nop = build_s_nop(0, arch());
    ASSERT_TRUE(maybe_nop.succeeded());
    const std::vector<uint32_t> cave = patch_probe_clobbering(maybe_nop.value());
    ASSERT_FALSE(cave.empty());
    expect_special_preserved(cave, mov_b64_op_, exec_lo_);
    expect_special_preserved(cave, mov_b64_op_, vcc_lo_);
  }

  // Every probe-call envelope -- including a no-spill site -- opens with a load drain
  // and emits a matching drain right after the call returns, so a pre-anchor or
  // probe-issued asynchronous load cannot retire onto the saved/restored special
  // state. The probe body is a bare s_nop (no spill; special state still preserved).
  void expect_boundary_drains_at_no_spill_site() {
    util::FailureOr<uint32_t> maybe_nop = build_s_nop(0, arch());
    ASSERT_TRUE(maybe_nop.succeeded());
    const std::vector<uint32_t> cave = patch_probe_clobbering(maybe_nop.value());
    ASSERT_FALSE(cave.empty());
    const util::FailureOr<std::vector<uint32_t>> maybe_drain =
        build_wait_all_loads_complete(arch());
    ASSERT_TRUE(maybe_drain.succeeded());
    const auto &drain = maybe_drain.value();
    size_t count = 0;
    for (auto it = std::ranges::search(cave, drain).begin(); it != cave.end();
         it = std::ranges::search(std::ranges::subrange(it + drain.size(), cave.end()), drain)
                  .begin()) {
      ++count;
    }
    EXPECT_GE(count, 2u) << "a no-spill probe envelope must still be bracketed by boundary drains";
  }

  // FLAT_SCRATCH stays rejected (the spill store/load depend on it), failing closed.
  // gfx9 only (CDNA3, CDNA4): flat_scratch_lo/hi are writable operands (102/103) here;
  // gfx11+ removed them (OPR_SDST_SGPR_MAX=105, so dst 102 is the plain SGPR s102), so
  // the clobber is inexpressible via s_mov on RDNA4 -- no RDNA4 analog.
  void expect_rejects_clobbered_flat_scratch() {
    util::FailureOr<uint32_t> maybe_clobber =
        build_s_mov_b32(/*flat_scratch_lo=*/102, /*inline 0=*/128, arch());
    ASSERT_TRUE(maybe_clobber.succeeded());
    // FLAT_SCRATCH_LO is operand 102 on gfx9.
    const uint32_t clobber = maybe_clobber.value();
    expect_failure_containing(
        patch_expecting_result(kernel_elf({kMovV3V2, endpgm()}, /*private_bytes=*/0),
                               probe_elf({clobber, setpc()})),
        "FLAT_SCRATCH");
  }

  // The instructions a cave runs between a hazard's producer and the relocated
  // anchor, counted the way GFX9 hardware counts wait states: s_nop N supplies N+1,
  // any other instruction 1. `trace` names each instruction for failure messages.
  struct WaitGap {
    uint32_t wait_states = 0;
    uint32_t nops = 0;
    std::string trace;
  };

  // Gap between the last instruction before the relocated `anchor` for which
  // `is_producer(words)` holds and the anchor itself. Walks decoded instructions, so
  // a multi-word instruction counts once. nullopt (with a failure recorded if the
  // anchor is missing) when either end is not found.
  template <typename IsProducer>
  std::optional<WaitGap> wait_gap_before_anchor(const std::vector<uint32_t> &cave,
                                                std::span<const uint32_t> anchor,
                                                IsProducer is_producer) {
    const std::unique_ptr<Decoder> decoder = Decoder::create(a_.arch);
    if (decoder == nullptr) {
      ADD_FAILURE() << "no decoder for the fixture's arch";
      return std::nullopt;
    }
    std::optional<WaitGap> gap;
    for (size_t i = 0; i < cave.size();) {
      const std::span<const uint32_t> rest(cave.data() + i, cave.size() - i);
      if (rest.size() >= anchor.size() && std::ranges::equal(rest.first(anchor.size()), anchor)) {
        return gap;
      }
      DecodeResult decoded = decoder->decode_window(rest);
      if (decoded.failed()) {
        ADD_FAILURE() << "cave word " << i << " does not decode";
        return std::nullopt;
      }
      const std::unique_ptr<Instruction> inst = std::move(decoded).value();
      const size_t words = static_cast<size_t>(inst->size()) / sizeof(uint32_t);
      if (is_producer(rest.first(words))) {
        gap = WaitGap{};
      } else if (gap) {
        const bool is_nop = inst->mnemonic() == "s_nop";
        gap->wait_states += is_nop ? (rest.front() & 0xFFFFu) + 1 : 1;
        gap->nops += is_nop ? 1 : 0;
        gap->trace += "  " + std::string(inst->mnemonic()) + "\n";
      }
      i += words;
    }
    ADD_FAILURE() << "relocated anchor not found in the cave";
    return std::nullopt;
  }

  // Gap after the envelope's last v_readlane_b32 restoring s`sgpr`, whichever bridge
  // VGPR the planner picked.
  std::optional<WaitGap> sgpr_restore_gap(const std::vector<uint32_t> &cave,
                                          std::span<const uint32_t> anchor, uint16_t sgpr) {
    // The bridge is an ordinary VGPR, so the scan covers the ordinary VGPR file
    // (256 on both CDNA and RDNA).
    constexpr uint16_t kVgprFileSize = 256;
    return wait_gap_before_anchor(cave, anchor, [&](std::span<const uint32_t> words) {
      for (uint16_t bridge = 0; bridge < kVgprFileSize; ++bridge) {
        const util::FailureOr<std::array<uint32_t, 2>> readlane =
            build_v_readlane_b32(sgpr, bridge, /*lane=*/0, a_.arch);
        if (readlane.failed()) {
          ADD_FAILURE() << "could not build the SGPR restore instruction";
          return false;
        }
        if (std::ranges::equal(words, readlane.value())) {
          return true;
        }
      }
      return false;
    });
  }

  // Gap after the envelope's s_mov_b32 restoring M0.
  std::optional<WaitGap> m0_restore_gap(const std::vector<uint32_t> &cave,
                                        std::span<const uint32_t> anchor) {
    return wait_gap_before_anchor(cave, anchor, [&](std::span<const uint32_t> words) {
      return words.size() == 1 && is_special_mov(words.front(), mov_b32_op_, m0_, /*as_src=*/false);
    });
  }

  // s8 live at a global load that reads s[8:9] as saddr, and a probe that writes it:
  // s8 is the site's only spill, so only the EXEC and VCC restores follow its
  // v_readlane_b32, 2 of the 5 wait states the load needs. The envelope pads with
  // s_nop 2 and no further.
  void expect_sgpr_restore_padded_to_five() {
    util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(/*s8=*/8, /*inline 0=*/128, arch());
    ASSERT_TRUE(maybe_clobber.succeeded());
    const Caved caved = patch_spill({kGlobalLoadV1V0S8[0], kGlobalLoadV1V0S8[1], endpgm()},
                                    {maybe_clobber.value(), setpc()},
                                    /*private_bytes=*/64);
    const std::optional<WaitGap> gap = sgpr_restore_gap(caved.cave, kGlobalLoadV1V0S8, 8);
    ASSERT_TRUE(gap) << "no v_readlane_b32 restoring s8 before the anchor";
    EXPECT_EQ(gap->wait_states, 5u) << gap->trace;
    EXPECT_EQ(gap->nops, 1u) << gap->trace;
  }

  // Keep the unconditional M0-restore padding policy exercised with a fully
  // modeled direct M0 reader. The builder separately covers MOVRELS's concrete
  // hazard; generic Instrumentor admission cannot prove its displaced SGPR use.
  void expect_m0_restore_padded_to_one() {
    const util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(m0_, /*inline 0=*/128, arch());
    const util::FailureOr<uint32_t> reader = build_s_mov_b32(1, m0_, arch());
    ASSERT_TRUE(maybe_clobber.succeeded() && reader.succeeded());
    const Caved caved = patch_spill({reader.value(), endpgm()}, {maybe_clobber.value(), setpc()},
                                    /*private_bytes=*/0);
    const uint32_t word = reader.value();
    const std::optional<WaitGap> gap = m0_restore_gap(caved.cave, std::span(&word, 1));
    ASSERT_TRUE(gap) << "no s_mov_b32 restoring M0 before the anchor";
    EXPECT_EQ(gap->wait_states, 1u) << gap->trace;
    EXPECT_EQ(gap->nops, 1u) << gap->trace;
  }

  SpillArch a_;
  uint32_t endpgm_word_ = 0;
  uint32_t setpc_word_ = 0;
  uint32_t mov_b32_op_ = 0;
  uint32_t mov_b64_op_ = 0;
  uint16_t exec_lo_ = 0;
  uint16_t vcc_lo_ = 0;
  uint16_t m0_ = 0;
};

class Cdna3ProbeSpill : public InstrProbeSpillBase {
protected:
  Cdna3ProbeSpill() : InstrProbeSpillBase(cdna3_probe_spill_arch()) {}
};
class Cdna4ProbeSpill : public InstrProbeSpillBase {
protected:
  Cdna4ProbeSpill() : InstrProbeSpillBase(cdna4_probe_spill_arch()) {}
};
class Rdna4ProbeSpill : public InstrProbeSpillBase {
protected:
  Rdna4ProbeSpill() : InstrProbeSpillBase(rdna4_probe_spill_arch()) {}
};

TEST_F(Cdna3ProbeSpill, SpillsLiveClobberedVgpr) {
  expect_vgpr_spill(patch_spill({kMovV3V2, endpgm()}, {kMovV2Zero, setpc()}, 64));
}

TEST_F(Cdna4ProbeSpill, SpillsLiveClobberedVgpr) {
  expect_vgpr_spill(patch_spill({kMovV3V2, endpgm()}, {kMovV2Zero, setpc()}, 64));
}

// RDNA4 spills to VSCRATCH; additionally the STORECNT fence must sit after the store
// and before the reload, since s_wait_loadcnt does not order stores on RDNA4.
TEST_F(Rdna4ProbeSpill, SpillsLiveClobberedVgpr) {
  const Caved caved = patch_spill({kMovV3V2, endpgm()}, {kMovV2Zero, setpc()}, 64);
  expect_vgpr_spill(caved);

  const std::vector<uint32_t> &cave = caved.cave;
  const util::FailureOr<std::vector<uint32_t>> maybe_store =
      build_scratch_store_dword(2, 64, arch());
  ASSERT_TRUE(maybe_store.succeeded());
  const auto &store = maybe_store.value();
  const util::FailureOr<std::vector<uint32_t>> maybe_load = build_scratch_load_dword(2, 64, arch());
  ASSERT_TRUE(maybe_load.succeeded());
  const auto &load = maybe_load.value();
  const auto store_it = std::ranges::search(cave, store).begin();
  const auto load_it = std::ranges::search(cave, load).begin();
  const util::FailureOr<uint32_t> maybe_store_wait = build_wait_stores_complete(arch());
  ASSERT_TRUE(maybe_store_wait.succeeded());
  const uint32_t store_wait = maybe_store_wait.value();
  const auto store_wait_it = std::ranges::find(cave, store_wait);
  ASSERT_NE(store_wait_it, cave.end()) << "missing RDNA4 store-counter fence before the reload";
  EXPECT_LT(store_it, store_wait_it) << "store-counter fence must follow the store";
  EXPECT_LT(store_wait_it, load_it) << "store-counter fence must precede the reload";
}

TEST_F(Cdna3ProbeSpill, SpillsLiveClobberedSgpr) {
  util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(/*s8=*/8, /*inline 0=*/128, arch());
  ASSERT_TRUE(maybe_clobber.succeeded());
  expect_sgpr_spill(patch_spill({kMovV3S8, endpgm()}, {maybe_clobber.value(), setpc()}, 64));
}

TEST_F(Cdna4ProbeSpill, SpillsLiveClobberedSgpr) {
  util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(/*s8=*/8, /*inline 0=*/128, arch());
  ASSERT_TRUE(maybe_clobber.succeeded());
  expect_sgpr_spill(patch_spill({kMovV3S8, endpgm()}, {maybe_clobber.value(), setpc()}, 64));
}

TEST_F(Rdna4ProbeSpill, SpillsLiveClobberedSgpr) {
  util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(/*s8=*/8, /*inline 0=*/128, arch());
  ASSERT_TRUE(maybe_clobber.succeeded());
  expect_sgpr_spill(patch_spill({kMovV3S8, endpgm()}, {maybe_clobber.value(), setpc()}, 64));
}

// A live+clobbered AccVGPR spills straight to scratch via the `acc` bit -- no bridge
// VGPR, no writelane/readlane. AGPRs are CDNA-only, so there is no RDNA4 variant. Relies
// on the decoder tagging v_accvgpr_read (src) and v_accvgpr_write (dst) operands as
// ACC_VGPR so they reach the spill set.
TEST_F(Cdna3ProbeSpill, SpillsLiveClobberedAccVgpr) {
  expect_acc_spill(patch_spill({kAccReadV3A0Lo, kAccReadV3A0Hi, endpgm()},
                               {kAccWriteA0ZeroLo, kAccWriteA0ZeroHi, setpc()}, 64));
}

TEST_F(Cdna4ProbeSpill, SpillsLiveClobberedAccVgpr) {
  expect_acc_spill(patch_spill({kAccReadV3A0Lo, kAccReadV3A0Hi, endpgm()},
                               {kAccWriteA0ZeroLo, kAccWriteA0ZeroHi, setpc()}, 64));
}

// The AccVGPR window size is descriptor-derived: acc_count = kernel_vgpr_count -
// accum_base. With ACCUM_OFFSET=1 the accumulator base rises to v8 == the 8-VGPR
// allocation, so the window is empty and a probe clobbering live acc0 must fail
// closed -- even though the same kernel with ACCUM_OFFSET=0
// (Cdna4SpillsLiveClobberedAccVgpr) spills acc0 fine. Pins both sides of the
// descriptor-derived boundary end to end.
TEST_F(Cdna4ProbeSpill, RejectsAccVgprPastAccumOffsetWindow) {
  const InstrumentedCodeObject result = patch_expecting_result(
      kernel_elf({kAccReadV3A0Lo, kAccReadV3A0Hi, endpgm()}, /*private_bytes=*/64,
                 /*granulated_vgpr_count=*/0, /*accum_offset=*/1),
      probe_elf({kAccWriteA0ZeroLo, kAccWriteA0ZeroHi, setpc()}));
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("allocated count"), std::string::npos)
      << result.errors.front();
}

// AccVGPR liveness must be classified through an MFMA's single acc_cd operand, not only the
// one-lane v_accvgpr_read/write forms. v_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3],
// a[0:3] (acc_cd=1) reads and writes acc[0:3], so all four lanes are live at the anchor; a
// probe clobbering acc0..acc3 must spill the whole tuple. The default descriptor (8 VGPRs,
// accum_base=4) allocates exactly acc0-3 -> slots 64/68/72/76. AGPRs are CDNA-only, so no
// RDNA4 variant.
TEST_F(Cdna3ProbeSpill, SpillsMfmaAccVgprTupleLiveAcrossProbe) {
  expect_acc_tuple_spill(
      patch_spill({kMfmaF32_16x16x16F16_A0to3_Lo, kMfmaF32_16x16x16F16_A0to3_Hi, endpgm()},
                  {make_accvgpr_write_lo(0), kAccWriteA0ZeroHi, make_accvgpr_write_lo(1),
                   kAccWriteA0ZeroHi, make_accvgpr_write_lo(2), kAccWriteA0ZeroHi,
                   make_accvgpr_write_lo(3), kAccWriteA0ZeroHi, setpc()},
                  64));
}

TEST_F(Cdna4ProbeSpill, SpillsMfmaAccVgprTupleLiveAcrossProbe) {
  expect_acc_tuple_spill(
      patch_spill({kMfmaF32_16x16x16F16_A0to3_Lo, kMfmaF32_16x16x16F16_A0to3_Hi, endpgm()},
                  {make_accvgpr_write_lo(0), kAccWriteA0ZeroHi, make_accvgpr_write_lo(1),
                   kAccWriteA0ZeroHi, make_accvgpr_write_lo(2), kAccWriteA0ZeroHi,
                   make_accvgpr_write_lo(3), kAccWriteA0ZeroHi, setpc()},
                  64));
}

// A kernel with zero fixed scratch cannot be spilled into and fails closed.
TEST_F(Cdna3ProbeSpill, ZeroScratchFailsClosed) { expect_zero_scratch_fails_closed(); }
TEST_F(Cdna4ProbeSpill, ZeroScratchFailsClosed) { expect_zero_scratch_fails_closed(); }
TEST_F(Rdna4ProbeSpill, ZeroScratchFailsClosed) { expect_zero_scratch_fails_closed(); }

TEST_F(Cdna3ProbeSpill, PreservesClobberedExec) { expect_preserves_clobbered_exec(); }
TEST_F(Cdna4ProbeSpill, PreservesClobberedExec) { expect_preserves_clobbered_exec(); }
TEST_F(Rdna4ProbeSpill, PreservesClobberedExec) { expect_preserves_clobbered_exec(); }

TEST_F(Cdna3ProbeSpill, PreservesClobberedVcc) { expect_preserves_clobbered_vcc(); }
TEST_F(Cdna4ProbeSpill, PreservesClobberedVcc) { expect_preserves_clobbered_vcc(); }
TEST_F(Rdna4ProbeSpill, PreservesClobberedVcc) { expect_preserves_clobbered_vcc(); }

TEST_F(Cdna3ProbeSpill, PreservesClobberedM0) { expect_preserves_clobbered_m0(); }
TEST_F(Cdna4ProbeSpill, PreservesClobberedM0) { expect_preserves_clobbered_m0(); }
TEST_F(Rdna4ProbeSpill, PreservesClobberedM0) { expect_preserves_clobbered_m0(); }

TEST_F(Cdna3ProbeSpill, PreservesExecAndVccUnconditionally) {
  expect_preserves_exec_and_vcc_unconditionally();
}
TEST_F(Cdna4ProbeSpill, PreservesExecAndVccUnconditionally) {
  expect_preserves_exec_and_vcc_unconditionally();
}
TEST_F(Rdna4ProbeSpill, PreservesExecAndVccUnconditionally) {
  expect_preserves_exec_and_vcc_unconditionally();
}

TEST_F(Cdna3ProbeSpill, BoundaryDrainsAtNoSpillSite) { expect_boundary_drains_at_no_spill_site(); }
TEST_F(Cdna4ProbeSpill, BoundaryDrainsAtNoSpillSite) { expect_boundary_drains_at_no_spill_site(); }
TEST_F(Rdna4ProbeSpill, BoundaryDrainsAtNoSpillSite) { expect_boundary_drains_at_no_spill_site(); }

// Compare-based coverage: v_cmp writes VCC and v_cmpx writes EXEC. The always-on
// preservation brackets the call regardless of the summary, so VCC/EXEC round-trip
// even for a probe whose special-state write the summary might miss. The VOPC
// encodings are arch-specific single words, so each test passes its own.
TEST_F(Cdna3ProbeSpill, PreservesVccFromImplicitCompare) {
  const std::vector<uint32_t> cave =
      patch_probe_clobbering(/*v_cmp_eq_u32 vcc, 0, v0=*/0x7D940080u);
  ASSERT_FALSE(cave.empty());
  expect_special_preserved(cave, mov_b64_op_, vcc_lo_);
}

TEST_F(Cdna3ProbeSpill, PreservesExecFromImplicitCmpx) {
  const std::vector<uint32_t> cave = patch_probe_clobbering(/*v_cmpx_eq_u32 0, v0=*/0x7DB40080u);
  ASSERT_FALSE(cave.empty());
  expect_special_preserved(cave, mov_b64_op_, exec_lo_);
}

TEST_F(Cdna4ProbeSpill, PreservesVccFromImplicitCompare) {
  const std::vector<uint32_t> cave =
      patch_probe_clobbering(/*v_cmp_eq_u32 vcc, 0, v0=*/0x7D940080u);
  ASSERT_FALSE(cave.empty());
  expect_special_preserved(cave, mov_b64_op_, vcc_lo_);
}

TEST_F(Cdna4ProbeSpill, PreservesExecFromImplicitCmpx) {
  const std::vector<uint32_t> cave = patch_probe_clobbering(/*v_cmpx_eq_u32 0, v0=*/0x7DB40080u);
  ASSERT_FALSE(cave.empty());
  expect_special_preserved(cave, mov_b64_op_, exec_lo_);
}

TEST_F(Rdna4ProbeSpill, PreservesVccFromImplicitCompare) {
  const std::vector<uint32_t> cave =
      patch_probe_clobbering(/*v_cmp_eq_u32 vcc, 0, v0=*/0x7C940080u);
  ASSERT_FALSE(cave.empty());
  expect_special_preserved(cave, mov_b64_op_, vcc_lo_);
}

TEST_F(Rdna4ProbeSpill, PreservesExecFromImplicitCmpx) {
  const std::vector<uint32_t> cave = patch_probe_clobbering(/*v_cmpx_eq_u32 0, v0=*/0x7D940080u);
  ASSERT_FALSE(cave.empty());
  expect_special_preserved(cave, mov_b64_op_, exec_lo_);
}

TEST_F(Cdna3ProbeSpill, RejectsClobberedFlatScratch) { expect_rejects_clobbered_flat_scratch(); }
TEST_F(Cdna4ProbeSpill, RejectsClobberedFlatScratch) { expect_rejects_clobbered_flat_scratch(); }

// GFX9 (CDNA1-4) does not interlock a VALU write of an SGPR against a later
// vector-memory read of it (5 wait states, LLVM GCNHazardRecognizer::
// checkVMEMHazards), nor a SALU write of M0 against a later M0 reader (1,
// checkReadM0Hazards). The envelope restores SGPRs with v_readlane_b32 and M0 with
// s_mov_b32 just before the relocated anchor, so it pads with one s_nop covering
// whatever the instructions after the restore leave short. DbiSim models no wait
// states, so only the emitted sequence shows this.
TEST_F(Cdna3ProbeSpill, SgprRestorePadsToFiveWaitStates) { expect_sgpr_restore_padded_to_five(); }
TEST_F(Cdna4ProbeSpill, SgprRestorePadsToFiveWaitStates) { expect_sgpr_restore_padded_to_five(); }
TEST_F(Cdna3ProbeSpill, M0RestorePadsToOneWaitState) { expect_m0_restore_padded_to_one(); }
TEST_F(Cdna4ProbeSpill, M0RestorePadsToOneWaitState) { expect_m0_restore_padded_to_one(); }

// The pad counts instructions, not words: the probe also writes v0, the load's live
// offset, so one two-word scratch_load and its wait follow the readlane. With the
// EXEC and VCC restores that is 4, and s_nop 0 supplies the fifth.
TEST_F(Cdna4ProbeSpill, SgprRestoreCountsAReloadAsOneWaitState) {
  util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(/*s8=*/8, /*inline 0=*/128, arch());
  ASSERT_TRUE(maybe_clobber.succeeded());
  const Caved caved = patch_spill({kGlobalLoadV1V0S8[0], kGlobalLoadV1V0S8[1], endpgm()},
                                  {maybe_clobber.value(), kMovV0Zero, setpc()},
                                  /*private_bytes=*/64);
  const std::optional<WaitGap> gap = sgpr_restore_gap(caved.cave, kGlobalLoadV1V0S8, 8);
  ASSERT_TRUE(gap) << "no v_readlane_b32 restoring s8 before the anchor";
  EXPECT_EQ(gap->wait_states, 5u) << gap->trace;
  EXPECT_EQ(gap->nops, 1u) << gap->trace;
}

// AccVGPR reloads count the same way: the probe also writes acc0, which the guest
// reads after the anchor, so one acc-bit scratch_load and its wait follow the
// readlane, and s_nop 0 supplies the fifth wait state.
TEST_F(Cdna4ProbeSpill, SgprRestoreCountsAnAccVgprReloadAsOneWaitState) {
  util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(/*s8=*/8, /*inline 0=*/128, arch());
  ASSERT_TRUE(maybe_clobber.succeeded());
  const Caved caved = patch_spill(
      {kGlobalLoadV1V0S8[0], kGlobalLoadV1V0S8[1], kAccReadV3A0Lo, kAccReadV3A0Hi, endpgm()},
      {maybe_clobber.value(), kAccWriteA0ZeroLo, kAccWriteA0ZeroHi, setpc()},
      /*private_bytes=*/64);
  const std::optional<WaitGap> gap = sgpr_restore_gap(caved.cave, kGlobalLoadV1V0S8, 8);
  ASSERT_TRUE(gap) << "no v_readlane_b32 restoring s8 before the anchor";
  EXPECT_EQ(gap->wait_states, 5u) << gap->trace;
  EXPECT_EQ(gap->nops, 1u) << gap->trace;
}

// Two reloads (v0, and v2 which the guest reads after the anchor), their wait, and
// the EXEC and VCC restores already supply all 5, so no s_nop is emitted.
TEST_F(Cdna4ProbeSpill, SgprRestoreAfterTwoReloadsAddsNoNop) {
  util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(/*s8=*/8, /*inline 0=*/128, arch());
  ASSERT_TRUE(maybe_clobber.succeeded());
  const Caved caved = patch_spill({kGlobalLoadV1V0S8[0], kGlobalLoadV1V0S8[1], kMovV3V2, endpgm()},
                                  {maybe_clobber.value(), kMovV0Zero, kMovV2Zero, setpc()},
                                  /*private_bytes=*/64);
  const std::optional<WaitGap> gap = sgpr_restore_gap(caved.cave, kGlobalLoadV1V0S8, 8);
  ASSERT_TRUE(gap) << "no v_readlane_b32 restoring s8 before the anchor";
  EXPECT_EQ(gap->wait_states, 5u) << gap->trace;
  EXPECT_EQ(gap->nops, 0u) << gap->trace;
}

// One s_nop serves both restores, sized by the larger shortfall rather than their
// sum: the EXEC, VCC and M0 restores give the SGPR 3 of its 5, the M0 restore has
// none of its 1, so s_nop 1.
TEST_F(Cdna4ProbeSpill, SgprAndM0RestoresShareOneNop) {
  util::FailureOr<uint32_t> m0_clobber = build_s_mov_b32(m0_, /*inline 0=*/128, arch());
  ASSERT_TRUE(m0_clobber.succeeded());
  util::FailureOr<uint32_t> sgpr_clobber = build_s_mov_b32(/*s8=*/8, /*inline 0=*/128, arch());
  ASSERT_TRUE(sgpr_clobber.succeeded());
  const Caved caved = patch_spill({kGlobalLoadV1V0S8[0], kGlobalLoadV1V0S8[1], endpgm()},
                                  {sgpr_clobber.value(), m0_clobber.value(), setpc()},
                                  /*private_bytes=*/64);
  const std::optional<WaitGap> sgpr_gap = sgpr_restore_gap(caved.cave, kGlobalLoadV1V0S8, 8);
  ASSERT_TRUE(sgpr_gap) << "no v_readlane_b32 restoring s8 before the anchor";
  EXPECT_EQ(sgpr_gap->wait_states, 5u) << sgpr_gap->trace;
  EXPECT_EQ(sgpr_gap->nops, 1u) << sgpr_gap->trace;
  const std::optional<WaitGap> m0_gap = m0_restore_gap(caved.cave, kGlobalLoadV1V0S8);
  ASSERT_TRUE(m0_gap) << "no s_mov_b32 restoring M0 before the anchor";
  EXPECT_EQ(m0_gap->wait_states, 2u) << m0_gap->trace;
  EXPECT_EQ(m0_gap->nops, 1u) << m0_gap->trace;
}

// GFX9-style s_nop padding is omitted on RDNA4; the resume s_wait_alu covers
// the restored SGPR before the anchor's VALU read. Separate emitted-envelope
// tests pin the internal SALU guards and the final restore drain.
TEST_F(Rdna4ProbeSpill, SgprRestoreAddsNoNop) {
  util::FailureOr<uint32_t> maybe_clobber = build_s_mov_b32(/*s8=*/8, /*inline 0=*/128, arch());
  ASSERT_TRUE(maybe_clobber.succeeded());
  const Caved caved = patch_spill({kMovV3S8, endpgm()}, {maybe_clobber.value(), setpc()}, 64);
  const std::optional<WaitGap> gap = sgpr_restore_gap(caved.cave, std::span(&kMovV3S8, 1), 8);
  ASSERT_TRUE(gap) << "no v_readlane_b32 restoring s8 before the anchor";
  EXPECT_EQ(gap->nops, 0u) << gap->trace;
}

// A site that must spill on a code object with more than one kernel has no
// unambiguous descriptor to grow, so it fails closed (instrumentor.cpp:768).
TEST_F(Cdna4ProbeSpill, MultiKernelSpillFailsClosed) {
  auto target = make_gfx950_two_kernel_elf({kMovV3V2, endpgm()}, /*private_bytes=*/64);
  auto probe = probe_elf({kMovV2Zero, setpc()});
  AmdGpuCodeObject obj(target.data(), target.size());
  ASSERT_TRUE(obj.is_valid());
  const Section *text = obj.text_sections().front();
  ASSERT_EQ(scan_kernel_descriptors(
                {reinterpret_cast<const uint8_t *>(obj.image_data()), obj.image_size()},
                text->sectionOffset(), text->size())
                .size(),
            2u);

  expect_failure_containing(patch_expecting_result(target, probe), "single kernel");
}

// A site whose spill set contains a live+clobbered VGPR, SGPR, and AccVGPR spills all
// three in one bracket: the VGPR and AccVGPR straight to scratch, the SGPR bridged
// through v0. Allocation is VGPR -> SGPR -> ACC, so v2 -> slot 64, s8 -> 68, acc0 -> 72;
// the descriptor grows to cover all three -> 76.
TEST_F(Cdna4ProbeSpill, SpillsLiveClobberedVgprSgprAndAccVgpr) {
  // Anchor reads v2; the next two instructions read s8 then a0, so v2, s8, and acc0 are
  // all live at the anchor and all clobbered by the probe. Distinct readback dests
  // (v5/v6/v7) so the sim e2e can share this exact kernel shape.
  // 16 VGPRs with ACCUM_OFFSET=1 puts the accumulator window at v8-v15, so v2 and
  // the v5/v6/v7 dests are genuine ordinary VGPRs and acc0 sits in a nonempty
  // window (the SGPR bridge is then bounded to the ordinary prefix v0-v7).
  const Caved caved =
      patch_spill({kMovV5V2, kMovV6S8, kAccReadV7A0Lo, kAccReadV7A0Hi, endpgm()},
                  {kMovV2Zero, kMovS8Zero, kAccWriteA0ZeroLo, kAccWriteA0ZeroHi, setpc()}, 64,
                  /*granulated_vgpr_count=*/1, /*accum_offset=*/1);
  const std::vector<uint32_t> &cave = caved.cave;

  // VGPR v2 -> slot 64, straight to scratch.
  expect_vgpr_spill_present(cave, /*vgpr=*/2, /*off=*/64);
  // SGPR s8 -> slot 68, bridged through v0.
  expect_sgpr_spill_present(cave, /*sgpr=*/8, /*off=*/68);
  // AccVGPR acc0 -> slot 72, straight to scratch via the acc bit.
  expect_acc_spill_present(cave, /*acc=*/0, /*off=*/72);
  const util::FailureOr<uint32_t> maybe_wait_loads_complete = build_wait_loads_complete(arch());
  ASSERT_TRUE(maybe_wait_loads_complete.succeeded());
  EXPECT_NE(std::ranges::find(cave, maybe_wait_loads_complete.value()), cave.end());

  // Three 4-byte slots on top of the 16-aligned base: 64 -> 76.
  EXPECT_EQ(caved.scratch, 76u);
}

// End-to-end guard for the orchestrator-derived bridge bound. With the default CDNA4
// descriptor (kernel_vgpr_count=8, accum_base=4) v0-v3 are the entire ordinary-VGPR
// prefix; here all four are live at the anchor and s8 must spill. The bridge is bounded
// to min(kernel_vgpr_count, accum_base)=4, so no ordinary VGPR is free and the patch
// fails closed. A regression that used kernel_vgpr_count as the bound would pick v4,
// which aliases acc0 -- silently corrupting an AGPR outside acc_spills. Exercises the
// orchestrator's own accum_base computation, unlike a unit call given a clamped bound.
TEST_F(Cdna4ProbeSpill, SgprBridgeBoundedToOrdinaryVgprPrefix) {
  // Anchor (v_mov v5,v0) reads v0; the next three read v1,v2,v3 and then s8, so v0-v3
  // and s8 are all live at the anchor. v5/v6 are dead sinks, not spill candidates.
  const InstrumentedCodeObject result = patch_expecting_result(
      kernel_elf({kMovV5V0, kMovV5V1, kMovV5V2, kMovV5V3, kMovV6S8, endpgm()},
                 /*private_bytes=*/64),
      probe_elf({kMovS8Zero, setpc()}));
  expect_failure_containing(result, "bridge VGPR");
}

// Two live+clobbered SGPRs spill through a single shared bridge VGPR (v0), each to
// its own scratch slot (s8 -> 64, s9 -> 68); descriptor grows to cover both -> 72.
TEST_F(Cdna4ProbeSpill, SpillsMultipleLiveClobberedSgprs) {
  // Anchor reads s8; the next instruction reads s9, so both are live at the anchor.
  const Caved caved =
      patch_spill({kMovV3S8, kMovV4S9, endpgm()}, {kMovS8Zero, kMovS9Zero, setpc()}, 64);
  expect_sgpr_spill_present(caved.cave, /*sgpr=*/8, /*off=*/64);
  expect_sgpr_spill_present(caved.cave, /*sgpr=*/9, /*off=*/68);
  const util::FailureOr<uint32_t> maybe_wait_loads_complete = build_wait_loads_complete(arch());
  ASSERT_TRUE(maybe_wait_loads_complete.succeeded());
  EXPECT_NE(std::ranges::find(caved.cave, maybe_wait_loads_complete.value()), caved.cave.end());
  EXPECT_EQ(caved.scratch, 72u);
}

TEST(InstrumentorKernelBoundary, EntryAndAccessAtTheSameAnchorRunInDispatchOrder) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  static_assert(nop.succeeded());
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(kArch);
  static_assert(endpgm.succeeded());
  const std::vector<uint8_t> image = make_gfx950_kernel_elf({nop.value(), endpgm.value()}, 0);
  const std::vector<uint8_t> body = make_gfx950_probe_elf("boundary", {kProbeSetpcS30S31});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  Instrumentor instrumentor(object, kArch);
  Instrumentor debug_instrumentor(object, kArch);
  for (const auto &[kind, offset] : {std::pair{InstrumentationKind::KernelEntry, uint64_t{0}},
                                     std::pair{InstrumentationKind::BeforeInst, uint64_t{0}},
                                     std::pair{InstrumentationKind::KernelExit, uint64_t{4}}}) {
    InstrumentationPoint point;
    point.kind = kind;
    point.anchor_offset = offset;
    point.probe_obj = &probe;
    point.probe_symbol = "boundary";
    instrumentor.add_point(point);
    debug_instrumentor.add_point(point);
  }
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.sites.size(), 3u);
  const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  const std::vector<uint32_t> words = section_words(patched, ".text");
  const std::optional<uint64_t> entry = patched_entry_text_offset(patched);
  ASSERT_TRUE(entry);
  const auto target_of = [&](uint64_t offset) {
    return offset + 4 + int64_t{static_cast<int16_t>(words.at(offset / 4))} * 4;
  };
  EXPECT_EQ(target_of(*entry), result.sites[0].instrumentation_offset);
  const InstrumentedSite &entry_site = result.sites[0];
  EXPECT_EQ(entry_site.guest_size, 0u);
  EXPECT_EQ(target_of(entry_site.guest_offset), 0u);
  EXPECT_EQ(target_of(0), result.sites[1].instrumentation_offset);
  EXPECT_EQ(target_of(4), result.sites[2].instrumentation_offset);
  EXPECT_EQ(words.at(result.sites[2].guest_offset / 4), endpgm.value());
  EXPECT_EQ(result.sites[2].guest_offset + 4, code_end_offset(words, kArch));

  const InstrumentedCodeObjectDebug debug = debug_instrumentor.patch_with_debug_summaries();
  ASSERT_TRUE(debug.errors.empty()) << debug.errors.front();
  EXPECT_EQ(debug.elf_bytes, result.elf_bytes);
  ASSERT_EQ(debug.patches.size(), 3u);
  ASSERT_TRUE(debug.patches[0].return_target);
  EXPECT_EQ(debug.patches[0].return_target, 0u);
  EXPECT_EQ(debug.patches[1].return_target, 4u);
  EXPECT_FALSE(debug.patches[2].return_target);
}

TEST(InstrumentorKernelBoundary, RejectsIncorrectBoundaryOffsetsAndMissingProbes) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  static_assert(nop.succeeded());
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(kArch);
  static_assert(endpgm.succeeded());
  const std::vector<uint8_t> image = make_gfx950_kernel_elf({nop.value(), endpgm.value()}, 0);
  const std::vector<uint8_t> body = make_gfx950_probe_elf("boundary", {kProbeSetpcS30S31});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const InstrumentationKind kind :
       {InstrumentationKind::KernelEntry, InstrumentationKind::KernelExit}) {
    Instrumentor wrong_offset(object, kArch);
    InstrumentationPoint point;
    point.kind = kind;
    point.anchor_offset = kind == InstrumentationKind::KernelEntry ? 4 : 0;
    point.probe_obj = &probe;
    point.probe_symbol = "boundary";
    wrong_offset.add_point(point);
    const Instrumentor::ValidationResult validation = wrong_offset.validate_points();
    EXPECT_FALSE(validation.errors.empty());
    EXPECT_TRUE(validation.sites.empty());
    const InstrumentedCodeObject wrong = wrong_offset.patch();
    EXPECT_FALSE(wrong.errors.empty());
    EXPECT_TRUE(wrong.elf_bytes.empty());

    Instrumentor missing_probe(object, kArch);
    missing_probe.add_point_by_offset(0, kind);
    const InstrumentedCodeObject missing = missing_probe.patch();
    EXPECT_FALSE(missing.errors.empty());
    EXPECT_TRUE(missing.elf_bytes.empty());
  }
}

TEST(InstrumentorProbePatch, CallableSitesReplayAnEntireVflatInstructionOnce) {
  // Both GFX12 families encode these as three dwords. The nonzero offset lives
  // in the third word. The RMW count distinguishes replay from omission or duplication.
  constexpr std::array<uint32_t, 3> add = {0xec0d407cu, 0x01000000u, 0x00000400u};
  constexpr std::array<uint32_t, 3> store = {0xec06807cu, 0x01000000u, 0x00000800u};
  constexpr uint32_t address = 0x80000;
  struct Target {
    IsaFamily arch;
    uint32_t machine;
    std::string_view sim;
    uint32_t wave;
  };
  for (const Target target :
       {Target{IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201, "rdna4", 32},
        Target{IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201, "rdna4", 64},
        Target{IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250, "cdna5", 32}}) {
    SCOPED_TRACE(target.machine);
    SCOPED_TRACE(target.wave);
    const util::FailureOr<std::array<uint32_t, 2>> base =
        build_v_mov_b32_imm(0, address, target.arch);
    const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, target.arch);
    const util::FailureOr<uint32_t> end = build_s_endpgm(target.arch);
    const util::FailureOr<uint32_t> nop = build_s_nop(0, target.arch);
    ASSERT_TRUE(base.succeeded() && ret.succeeded() && end.succeeded() && nop.succeeded());
    const std::vector<uint32_t> original = {base.value()[0],
                                            base.value()[1],
                                            make_mov_vgpr_inline(1, 0),
                                            make_mov_vgpr_inline(2, 1),
                                            add[0],
                                            add[1],
                                            add[2],
                                            store[0],
                                            store[1],
                                            store[2],
                                            0xbfc10000u,
                                            0xbfc60000u,
                                            end.value()};
    constexpr uint32_t anchor = 16;
    const std::vector<uint8_t> image = test::with_resource_metadata(
        make_amdgpu_kernel_elf(original, 0, 3, target.machine, 3, 0, false, false, false, false,
                               target.wave == 32),
        {{"test_kernel", 0, 32, 8, 0}});
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    // Sample the counter in the callback, draining the guest RMW first for
    // AfterInst. The continuation's store also detects a clobbered guest v2.
    constexpr uint32_t wait_load = 0xbfc00000u, wait_store = 0xbfc10000u, wait_ds = 0xbfc60000u;
    const auto probe_base = build_v_mov_b32_imm(4, address, target.arch);
    ASSERT_TRUE(probe_base.succeeded());
    const std::vector<uint8_t> probe_image = make_amdgpu_probe_elf(
        "mark",
        {probe_base.value()[0], probe_base.value()[1], make_mov_vgpr_inline(5, 0), wait_store,
         wait_ds, wait_load, 0xec05007cu, 6u,
         0x00000404u, // flat_load_b32 v6, v[4:5] offset:4
         wait_load, wait_ds, store[0], 0x03000000u, 0x00000c04u, // store sample at offset:12
         wait_store, wait_ds, ret.value()},
        target.machine);
    const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
    const auto check_execution = [&](const std::vector<uint32_t> &code, uint32_t callback_value) {
      test::DbiSim sim;
      ASSERT_NO_FATAL_FAILURE(sim.initialize(target.sim, target.wave));
      if (target.wave == 32)
        sim.set_wave32_dispatch();
      const std::array<uint32_t, 4> initial = {0xfeedface, 7, 0, 0};
      const std::array<uint32_t, 4> expected = {0xfeedface, 7 + target.wave, 1, callback_value};
      sim.write_memory(
          address, std::span(reinterpret_cast<const uint8_t *>(initial.data()), sizeof(initial)));
      const std::optional<std::vector<uint8_t>> result =
          sim.run_and_read_memory(code, 0, address, sizeof(initial));
      ASSERT_TRUE(result);
      ASSERT_EQ(result->size(), sizeof(expected));
      std::array<uint32_t, 4> actual;
      std::memcpy(actual.data(), result->data(), sizeof(actual));
      EXPECT_EQ(actual, expected);
    };
    ASSERT_NO_FATAL_FAILURE(check_execution(original, 0));
    for (const InstrumentationKind kind :
         {InstrumentationKind::BeforeInst, InstrumentationKind::AfterInst}) {
      SCOPED_TRACE(static_cast<int>(kind));
      Instrumentor instrumentor(object, target.arch);
      instrumentor.add_point({.anchor_offset = anchor,
                              .kind = kind,
                              .probe_obj = &probe,
                              .probe_symbol = "mark",
                              .probe_args = {}});
      const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      ASSERT_EQ(result.sites.size(), 1u);
      ASSERT_EQ(result.patches.size(), 1u);
      const InstrumentedSite &site = result.sites.front();
      EXPECT_EQ(site.original_offset, anchor);
      EXPECT_EQ(site.original_size, 12u);
      ASSERT_EQ(site.guest_size, 12u);
      EXPECT_GT(site.instrumentation_size, 0u);
      if (kind == InstrumentationKind::BeforeInst)
        EXPECT_EQ(site.instrumentation_offset + site.instrumentation_size, site.guest_offset);
      else
        EXPECT_EQ(site.guest_offset + site.guest_size, site.instrumentation_offset);
      EXPECT_EQ(result.patches.front().return_target, anchor + site.original_size);
      const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
      ASSERT_TRUE(patched.is_valid());
      const std::vector<uint32_t> words = section_words(patched, ".text");
      ASSERT_EQ(site.guest_offset % 4, 0u);
      const size_t first = site.guest_offset / 4;
      ASSERT_GE(words.size(), first + add.size());
      EXPECT_TRUE(std::equal(add.begin(), add.end(), words.begin() + first));
      EXPECT_TRUE(std::equal(original.begin(), original.begin() + anchor / 4, words.begin()));
      EXPECT_EQ(words.at(anchor / 4 + 1), nop.value());
      EXPECT_EQ(words.at(anchor / 4 + 2), nop.value());
      EXPECT_TRUE(std::equal(original.begin() + anchor / 4 + 3, original.end(),
                             words.begin() + anchor / 4 + 3));
      ASSERT_NO_FATAL_FAILURE(
          check_execution(words, kind == InstrumentationKind::BeforeInst ? 7 : 7 + target.wave));
    }
  }
}

TEST(InstrumentorKernelBoundary, EntryDoesNotRelocateOrOverwriteATwelveByteInstruction) {
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(rocjitsu::IsaFamily::Rdna4);
  static_assert(endpgm.succeeded());
  constexpr util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, rocjitsu::IsaFamily::Rdna4);
  static_assert(setpc.succeeded());
  const std::vector<uint8_t> image =
      make_gfx1200_wave32_kernel_elf({kGfx12GlobalStoreV0V1S2[0], kGfx12GlobalStoreV0V1S2[1],
                                      kGfx12GlobalStoreV0V1S2[2], endpgm.value()},
                                     0);
  const std::vector<uint8_t> body = make_gfx1200_probe_elf("boundary", {setpc.value()});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  Instrumentor instrumentor(object, rocjitsu::IsaFamily::Rdna4);
  InstrumentationPoint point;
  point.kind = InstrumentationKind::KernelEntry;
  point.probe_obj = &probe;
  point.probe_symbol = "boundary";
  instrumentor.add_point(point);
  const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.sites.size(), 1u);
  ASSERT_EQ(result.patches.size(), 1u);
  ASSERT_TRUE(result.patches.front().return_target);
  EXPECT_EQ(result.patches.front().return_target, 0u);
  EXPECT_EQ(result.sites.front().guest_size, 0u);
  EXPECT_TRUE(result.patches.front().patched_anchor_bytes.empty());
  const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  const std::vector<uint32_t> words = section_words(patched, ".text");
  ASSERT_GE(words.size(), 4u);
  EXPECT_TRUE(
      std::equal(kGfx12GlobalStoreV0V1S2.begin(), kGfx12GlobalStoreV0V1S2.end(), words.begin()));
  const uint64_t branch_pc = result.sites.front().guest_offset;
  const std::optional<int16_t> branch = compute_sopp_branch_simm16(branch_pc, 0);
  ASSERT_TRUE(branch);
  const util::FailureOr<uint32_t> branch_word = build_s_branch(*branch, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(branch_word.succeeded());
  EXPECT_EQ(words.at(branch_pc / 4), branch_word.value());
}

// The entry stub sits after the probe bodies, near the end of the patched .text, so the
// compiler's launch prefetch, sized for the original entry, would run past the code from it. The
// patched descriptor prefetches from the stub's line to the end of the trampolines, rounded up to
// a line, which ends inside the code-end padding.
TEST(InstrumentorKernelBoundary, TheEntryStubPrefetchesOnlyThePatchedCode) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(kArch);
  constexpr util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, kArch);
  static_assert(nop.succeeded() && endpgm.succeeded() && setpc.succeeded());
  // 4,100 bytes of code, for which the compiler sets ceil(4100 / 128) = 33 lines.
  std::vector<uint32_t> kernel_words(1024, nop.value());
  kernel_words.push_back(endpgm.value());
  constexpr uint32_t kCompilerLines = 33;
  std::vector<uint8_t> image = make_gfx1200_wave32_kernel_elf(kernel_words, 0);
  {
    const AmdGpuCodeObject source(image.data(), image.size());
    const Section *text = source.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(image, text->sectionOffset(), text->size());
    ASSERT_EQ(kernels.size(), 1u);
    amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
    RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc3,
                       amdhsa::COMPUTE_PGM_RSRC3_GFX12_PLUS_INST_PREF_SIZE, kCompilerLines);
    std::memcpy(image.data() + kernels.front().descriptor_file_offset, &descriptor,
                sizeof(descriptor));
  }
  const std::vector<uint8_t> body = make_gfx1200_probe_elf("boundary", {setpc.value()});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  Instrumentor instrumentor(object, kArch);
  InstrumentationPoint point;
  point.kind = InstrumentationKind::KernelEntry;
  point.probe_obj = &probe;
  point.probe_symbol = "boundary";
  instrumentor.add_point(point);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();

  const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  const Section *text = patched.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(result.elf_bytes, text->sectionOffset(), text->size());
  ASSERT_EQ(kernels.size(), 1u);
  const uint64_t entry = kernels.front().entry_text_offset;
  const uint64_t code_end = code_end_offset(section_words(patched, ".text"), kArch);
  ASSERT_GE(entry, kernel_words.size() * sizeof(uint32_t)) << "the entry is the stub in the cave";
  ASSERT_LT(entry, code_end);
  const uint64_t entry_line = (text->vaddr() + entry) / 128 * 128;
  const uint64_t expected_lines = (text->vaddr() + code_end - entry_line + 127) / 128;
  ASSERT_LT(expected_lines, kCompilerLines);
  EXPECT_EQ(RJ_AMDHSA_BITS_GET(kernels.front().descriptor.compute_pgm_rsrc3,
                               amdhsa::COMPUTE_PGM_RSRC3_GFX12_PLUS_INST_PREF_SIZE),
            expected_lines);
}

TEST(InstrumentorResources, ScratchGrowthWithoutMetadataPublishesNothing) {
  const std::vector<uint8_t> image = make_gfx950_kernel_elf({kMovV3V2, 0xbf810000u}, 64);
  const std::vector<uint8_t> original = image;
  const std::vector<uint8_t> probe_image =
      make_gfx950_probe_elf("scratch", {kMovV2Zero, kProbeSetpcS30S31});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
  Instrumentor instrumentor(object, rocjitsu::IsaFamily::Cdna4);
  InstrumentationPoint point;
  point.probe_obj = &probe;
  point.probe_symbol = "scratch";
  instrumentor.add_point(point);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("metadata"), std::string::npos);
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_TRUE(result.sites.empty());
  EXPECT_EQ(image, original);
}

TEST(InstrumentorResources, ScratchGrowthAndWrapperShareMetadataPublication) {
  for (const DbiKernargBinding binding :
       {DbiKernargBinding::None, DbiKernargBinding::CallerSuppliedWrapper}) {
    for (const uint32_t original_private : {64u, 127u}) {
      SCOPED_TRACE(static_cast<int>(binding));
      SCOPED_TRACE(original_private);
      const bool narrow = original_private == 127;
      const std::vector<uint8_t> kernel_image = make_kernarg_kernel_elf(
          {kMovV3V2, 0xbf810000u}, original_private, EF_AMDGPU_MACH_AMDGCN_GFX950, 20);
      const std::vector<uint8_t> image =
          narrow ? test::with_resource_metadata_padding(
                       kernel_image, {{"test_kernel", 20, 32, 4, original_private}}, 0)
                 : test::with_resource_metadata(kernel_image,
                                                {{"test_kernel", 20, 32, 4, original_private}});
      const std::vector<uint8_t> original = image;
      const std::vector<uint8_t> probe_image =
          make_gfx950_probe_elf("scratch", {kMovV2Zero, kProbeSetpcS30S31});
      const AmdGpuCodeObject object(image.data(), image.size());
      const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
      const InstrumentationOptions options{.kernarg_binding = binding,
                                           .register_growth = std::nullopt};
      Instrumentor instrumentor(object, rocjitsu::IsaFamily::Cdna4, options);
      InstrumentationPoint point;
      point.probe_obj = &probe;
      point.probe_symbol = "scratch";
      if (binding == DbiKernargBinding::CallerSuppliedWrapper) {
        point.probe_args = {{ProbeArgSource::LogBufferPtrLo}, {ProbeArgSource::LogBufferPtrHi}};
      }
      instrumentor.add_point(point);
      const InstrumentedCodeObject result = instrumentor.patch();
      Instrumentor debug_instrumentor(object, rocjitsu::IsaFamily::Cdna4, options);
      debug_instrumentor.add_point(point);
      const InstrumentedCodeObjectDebug debug = debug_instrumentor.patch_with_debug_summaries();
      EXPECT_EQ(debug.errors, result.errors);
      EXPECT_EQ(debug.elf_bytes, result.elf_bytes);
      if (narrow) {
        ASSERT_FALSE(result.errors.empty());
        EXPECT_NE(result.errors.front().find("wider"), std::string::npos);
        EXPECT_TRUE(result.elf_bytes.empty());
        EXPECT_TRUE(result.sites.empty());
      } else {
        ASSERT_TRUE(result.errors.empty()) << result.errors.front();
        const AmdGpuCodeObject output(result.elf_bytes.data(), result.elf_bytes.size());
        ASSERT_EQ(output.text_sections().size(), 1u);
        const Section &text = *output.text_sections().front();
        const std::vector<KernelDescriptorInfo> kernels =
            scan_kernel_descriptors(result.elf_bytes, text.sectionOffset(), text.size());
        ASSERT_EQ(kernels.size(), 1u);
        const FailureOr<amdhsa::MetadataDocument> metadata =
            amdhsa::MetadataDocument::parse(result.elf_bytes);
        ASSERT_TRUE(metadata.succeeded());
        const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
        ASSERT_NE(entries, nullptr);
        ASSERT_EQ(entries->array.size(), 1u);
        const amdhsa::MetadataValue &entry = entries->array.front();
        EXPECT_GT(kernels.front().descriptor.private_segment_fixed_size, original_private);
        EXPECT_EQ(entry.integer_field(".private_segment_fixed_size"),
                  kernels.front().descriptor.private_segment_fixed_size);
        EXPECT_EQ(entry.integer_field(".kernarg_segment_size"),
                  kernels.front().descriptor.kernarg_size);
        EXPECT_EQ(kernels.front().descriptor.kernarg_size,
                  binding == DbiKernargBinding::CallerSuppliedWrapper ? 40u : 20u);
      }
      EXPECT_EQ(image, original);
    }
  }
}

TEST(InstrumentorKernelBoundary, EntryStubComposesWithCheckedOrdinaryAndExitEdits) {
  constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna4;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, arch);
  constexpr util::FailureOr<uint32_t> end = build_s_endpgm(arch);
  constexpr util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, arch);
  static_assert(nop.succeeded());
  static_assert(end.succeeded());
  static_assert(setpc.succeeded());
  const std::vector<uint8_t> image =
      make_gfx1200_wave32_kernel_elf({kGfx12GlobalStoreV0V1S2[0], kGfx12GlobalStoreV0V1S2[1],
                                      kGfx12GlobalStoreV0V1S2[2], nop.value(), end.value()},
                                     0);
  const std::vector<uint8_t> body = make_gfx1200_probe_elf("boundary", {setpc.value()});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  Instrumentor instrumentor(object, arch);
  for (const auto &[kind, offset] : {std::pair{InstrumentationKind::KernelEntry, uint64_t{0}},
                                     std::pair{InstrumentationKind::BeforeInst, uint64_t{12}},
                                     std::pair{InstrumentationKind::KernelExit, uint64_t{16}}}) {
    InstrumentationPoint point = {.anchor_offset = offset,
                                  .kind = kind,
                                  .probe_obj = &probe,
                                  .probe_symbol = "boundary",
                                  .probe_args = {}};
    instrumentor.add_point(point);
  }
  const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.sites.size(), 3u);
  EXPECT_TRUE(result.patches.front().patched_anchor_bytes.empty());
  const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  const std::vector<uint32_t> words = section_words(patched, ".text");
  ASSERT_GE(words.size(), 5u);
  EXPECT_TRUE(
      std::equal(kGfx12GlobalStoreV0V1S2.begin(), kGfx12GlobalStoreV0V1S2.end(), words.begin()));
  const std::optional<uint64_t> entry = patched_entry_text_offset(patched);
  ASSERT_TRUE(entry);
  const auto target_of = [&](uint64_t offset) {
    return offset + 4 + int64_t{static_cast<int16_t>(words.at(offset / 4))} * 4;
  };
  EXPECT_EQ(target_of(*entry), result.sites[0].instrumentation_offset);
  EXPECT_EQ(target_of(result.sites[0].guest_offset), 0u);
  EXPECT_EQ(target_of(12), result.sites[1].instrumentation_offset);
  EXPECT_EQ(target_of(16), result.sites[2].instrumentation_offset);
  EXPECT_EQ(words.at(result.sites[2].guest_offset / 4), end.value());
}

TEST(InstrumentorResources, ExplicitPoliciesRequireTheirMetadataInputs) {
  const std::vector<uint8_t> image = make_gfx950_kernel_elf_with_two_nops();
  const AmdGpuCodeObject object(image.data(), image.size());
  for (const InstrumentationOptions &options :
       {InstrumentationOptions{.preservation = GuestStatePreservation::DeclaredRegisters,
                               .register_growth = std::nullopt},
        InstrumentationOptions{.register_growth = OriginalRegisterCounts{32, 4}}}) {
    Instrumentor instrumentor(object, rocjitsu::IsaFamily::Cdna4, options);
    instrumentor.add_point_by_offset(0);
    const InstrumentedCodeObject result = instrumentor.patch();
    EXPECT_FALSE(result.errors.empty());
    EXPECT_TRUE(result.elf_bytes.empty());
  }
}

TEST(InstrumentorResources, MissingMetadataPublishesNoPartialImageOrSites) {
  const std::vector<uint8_t> image = make_gfx950_kernel_elf_with_two_nops();
  const AmdGpuCodeObject object(image.data(), image.size());
  const std::vector<uint8_t> body = make_gfx950_probe_elf("return", {kProbeSetpcS30S31});
  const AmdGpuCodeObject probe(body.data(), body.size());
  InstrumentationOptions options;
  options.register_growth = OriginalRegisterCounts{32, 4};
  Instrumentor instrumentor(object, rocjitsu::IsaFamily::Cdna4, options);
  InstrumentationPoint point;
  point.probe_obj = &probe;
  point.probe_symbol = "return";
  instrumentor.add_point(point);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("AMDHSA metadata"), std::string::npos);
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_TRUE(result.sites.empty());
  EXPECT_EQ(image.front(), 0x7f);
}

TEST(InstrumentorResources, RegisterBackupsExhaustTheRegisterFileBeforeImagePublication) {
  const std::vector<uint8_t> image = make_gfx950_kernel_elf_with_two_nops();
  const AmdGpuCodeObject object(image.data(), image.size());
  const std::vector<uint8_t> body = make_gfx950_probe_elf("return", {kProbeSetpcS30S31});
  const AmdGpuCodeObject probe(body.data(), body.size());
  InstrumentationOptions options;
  options.preservation = GuestStatePreservation::DeclaredRegisters;
  options.register_growth =
      OriginalRegisterCounts{static_cast<uint32_t>(REGISTER_SET_ALLOCATABLE_SGPRS), 4};
  Instrumentor instrumentor(object, rocjitsu::IsaFamily::Cdna4, options);
  InstrumentationPoint point;
  point.probe_obj = &probe;
  point.probe_symbol = "return";
  instrumentor.add_point(point);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("register preservation exceeds the bounded register file"),
            std::string::npos);
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_TRUE(result.sites.empty());
}

TEST(InstrumentorResources, OddSgprCountsLeaveBothEntrySnapshotsOutsideRegisterBackups) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  static_assert(nop.succeeded());
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(kArch);
  static_assert(endpgm.succeeded());
  for (const uint32_t original_sgprs : {34u, 35u}) {
    SCOPED_TRACE(original_sgprs);
    const std::vector<uint8_t> image = test::with_resource_metadata(
        make_kernarg_kernel_elf({nop.value(), endpgm.value()}, 0, EF_AMDGPU_MACH_AMDGCN_GFX950,
                                kTestKernargSize, false, 5),
        {{"test_kernel", kTestKernargSize, original_sgprs, 4, 0}});
    const std::vector<uint8_t> body = make_gfx950_probe_elf("snapshots", {kProbeSetpcS30S31});
    const AmdGpuCodeObject object(image.data(), image.size());
    const AmdGpuCodeObject probe(body.data(), body.size());
    InstrumentationOptions options;
    options.kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper;
    options.preservation = GuestStatePreservation::DeclaredRegisters;
    options.register_growth = OriginalRegisterCounts{original_sgprs, 4};
    Instrumentor instrumentor(object, kArch, options);
    InstrumentationPoint point;
    point.kind = InstrumentationKind::KernelEntry;
    point.probe_obj = &probe;
    point.probe_symbol = "snapshots";
    point.probe_args = {{.source = ProbeArgSource::EntryVgprLane0, .register_index = 0},
                        {.source = ProbeArgSource::EntryVgprLane0, .register_index = 1}};
    instrumentor.add_point(point);
    const InstrumentedCodeObject result = instrumentor.patch();
    ASSERT_TRUE(result.errors.empty()) << result.errors.front();
    ASSERT_FALSE(result.elf_bytes.empty());
    EXPECT_EQ(result.sites.size(), 1u);
  }
}

TEST(InstrumentorProbePatch, GprIndexingProofIncludesClearsJoinsBackedgesAndUnknownRoots) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint32_t kNop = cdna4::build_sopp(cdna4::kSNopSopp)[0];
  constexpr uint32_t kEnd = cdna4::build_sopp(cdna4::kSEndpgmSopp)[0];
  constexpr uint32_t kOn = cdna4::build_sopc(cdna4::kSSetGprIdxOnSopc, {.ssrc0 = 5, .ssrc1 = 8})[0];
  constexpr uint32_t kOff = cdna4::build_sopp(cdna4::kSSetGprIdxOffSopp)[0];
  struct Case {
    std::vector<uint32_t> words;
    uint64_t anchor_offset;
    bool admitted;
  };
  const std::vector<Case> cases = {
      {.words = {kEnd, kNop, cdna4::build_sopp(cdna4::kSBranchSopp, {.simm16 = 0xfffe})[0]},
       .anchor_offset = 4,
       .admitted = false},
      {.words = {kOn, kOff, kNop, kEnd}, .anchor_offset = 8, .admitted = true},
      {.words = {kOn, kNop, kOff, kEnd}, .anchor_offset = 4, .admitted = false},
      {.words = {kOn, kOff, kEnd}, .anchor_offset = 4, .admitted = true},
      {.words = {kNop, kNop, kOn,
                 cdna4::build_sopp(cdna4::kSCbranchScc1Sopp, {.simm16 = 0xfffd})[0], kOff, kEnd},
       .anchor_offset = 4,
       .admitted = false},
  };
  const std::vector<uint8_t> body = make_gfx950_probe_elf("mode", {kProbeSetpcS30S31});
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const Case &test_case : cases) {
    const std::vector<uint8_t> image = make_gfx950_kernel_elf(test_case.words, 64);
    const AmdGpuCodeObject object(image.data(), image.size());
    Instrumentor instrumentor(object, kArch);
    const InstrumentationPoint point = {.anchor_offset = test_case.anchor_offset,
                                        .kind = InstrumentationKind::AfterInst,
                                        .probe_obj = &probe,
                                        .probe_symbol = "mode",
                                        .probe_args = {}};
    instrumentor.add_point(point);
    const Instrumentor::ValidationResult result = instrumentor.validate_points();
    EXPECT_EQ(result.errors.empty(), test_case.admitted);
  }
  for (const bool clears : {false, true}) {
    const std::vector<uint32_t> words = {
        cdna4::build_sopp(cdna4::kSCbranchScc1Sopp, {.simm16 = 2})[0],
        kNop,
        cdna4::build_sopp(cdna4::kSBranchSopp, {.simm16 = 2})[0],
        kOn,
        clears ? kOff : kNop,
        kNop,
        kOff,
        kEnd};
    const std::vector<uint8_t> image = make_gfx950_kernel_elf(words, 64);
    const AmdGpuCodeObject object(image.data(), image.size());
    Instrumentor instrumentor(object, kArch);
    const InstrumentationPoint point = {.anchor_offset = 20,
                                        .kind = InstrumentationKind::AfterInst,
                                        .probe_obj = &probe,
                                        .probe_symbol = "mode",
                                        .probe_args = {}};
    instrumentor.add_point(point);
    EXPECT_EQ(instrumentor.validate_points().errors.empty(), clears);
  }
}

TEST(InstrumentorProbePatch, CallableStateAnalysisIsSharedAcrossPointsAndResolutionPasses) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint32_t kNop = cdna4::build_sopp(cdna4::kSNopSopp)[0];
  constexpr uint32_t kEnd = cdna4::build_sopp(cdna4::kSEndpgmSopp)[0];
  // VSKIP exercises observation-state caching without incomplete VGPR uses.
  constexpr uint32_t kOn =
      cdna4::build_sopc(cdna4::kSSetvskipSopc, {.ssrc0 = 129, .ssrc1 = 128})[0];
  constexpr uint32_t kOff =
      cdna4::build_sopc(cdna4::kSSetvskipSopc, {.ssrc0 = 128, .ssrc1 = 128})[0];
  const std::vector<uint8_t> image = make_gfx950_kernel_elf({kOn, kNop, kOff, kNop, kEnd}, 64);
  const std::vector<uint8_t> body = make_gfx950_probe_elf("shared_state", {kProbeSetpcS30S31});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  Instrumentor instrumentor(object, kArch);
  instrumentor.add_point({.anchor_offset = 0,
                          .kind = InstrumentationKind::BeforeInst,
                          .probe_obj = &probe,
                          .probe_symbol = "shared_state",
                          .probe_args = {}});
  const Instrumentor::ValidationResult first = instrumentor.validate_points();
  ASSERT_TRUE(first.errors.empty()) << first.errors.front();
  ASSERT_EQ(first.sites.size(), 1u);
  const void *analysis = InstrumentorTestAccess::callable_state_analysis(instrumentor);
  ASSERT_NE(analysis, nullptr);
  for (const uint64_t offset : {8u, 12u, 16u}) {
    instrumentor.add_point({.anchor_offset = offset,
                            .kind = offset == 8    ? InstrumentationKind::AfterInst
                                    : offset == 16 ? InstrumentationKind::KernelExit
                                                   : InstrumentationKind::BeforeInst,
                            .probe_obj = &probe,
                            .probe_symbol = "shared_state",
                            .probe_args = {}});
  }
  const Instrumentor::ValidationResult batch = instrumentor.validate_points();
  ASSERT_TRUE(batch.errors.empty()) << batch.errors.front();
  ASSERT_EQ(batch.sites.size(), 4u);
  EXPECT_EQ(InstrumentorTestAccess::callable_state_analysis(instrumentor), analysis);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  EXPECT_EQ(result.sites.size(), 4u);
  EXPECT_FALSE(result.elf_bytes.empty());
  EXPECT_EQ(InstrumentorTestAccess::callable_state_analysis(instrumentor), analysis);

  // Before the clear is unsafe even though AfterInst at that same clear is safe.
  for (const uint64_t offset : {4u, 8u}) {
    Instrumentor rejected(object, kArch);
    rejected.add_point({.anchor_offset = offset,
                        .kind = InstrumentationKind::BeforeInst,
                        .probe_obj = &probe,
                        .probe_symbol = "shared_state",
                        .probe_args = {}});
    const Instrumentor::ValidationResult invalid = rejected.validate_points();
    ASSERT_EQ(invalid.errors.size(), 1u);
    EXPECT_NE(invalid.errors.front().find("VSKIP"), std::string::npos);
    EXPECT_TRUE(invalid.sites.empty());
  }
}

TEST(InstrumentorProbePatch, AfterInstProvesModePreservationAcrossResolvedCalls) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint32_t kNop = cdna4::build_sopp(cdna4::kSNopSopp)[0];
  constexpr uint32_t kEnd = cdna4::build_sopp(cdna4::kSEndpgmSopp)[0];
  constexpr uint32_t kCall = cdna4::build_sopk(cdna4::kSCallB64Sopk, {.simm16 = 2, .sdst = 4})[0];
  constexpr util::FailureOr<uint32_t> ret = build_s_setpc_b64(4, kArch);
  static_assert(ret.succeeded());
  const std::vector<uint8_t> body = make_gfx950_probe_elf("callee_mode", {kProbeSetpcS30S31});
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const bool enables : {false, true}) {
    const uint32_t callee =
        enables ? cdna4::build_sopc(cdna4::kSSetGprIdxOnSopc, {.ssrc0 = 5, .ssrc1 = 8})[0] : kNop;
    const std::vector<uint8_t> image =
        make_gfx950_kernel_elf({kCall, kNop, kEnd, callee, ret.value()}, 64);
    const AmdGpuCodeObject object(image.data(), image.size());
    Instrumentor instrumentor(object, kArch);
    const InstrumentationPoint point = {.anchor_offset = 4,
                                        .kind = InstrumentationKind::AfterInst,
                                        .probe_obj = &probe,
                                        .probe_symbol = "callee_mode",
                                        .probe_args = {}};
    instrumentor.add_point(point);
    const Instrumentor::ValidationResult result = instrumentor.validate_points();
    EXPECT_EQ(result.errors.empty(), !enables);
  }
}

TEST(InstrumentorProbePatch, CallableSitesRejectModeStateFromIncompleteControlFlow) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr util::FailureOr<uint32_t> jump = build_s_setpc_b64(4, kArch);
  static_assert(jump.succeeded());
  const std::vector<uint8_t> body = make_gfx950_probe_elf("unknown_mode", {kProbeSetpcS30S31});
  const AmdGpuCodeObject probe(body.data(), body.size());
  const std::array<uint32_t, 3> writes = {
      cdna4::build_sopc(cdna4::kSSetGprIdxOnSopc, {.ssrc0 = 5, .ssrc1 = 8})[0],
      cdna4::build_sopc(cdna4::kSSetvskipSopc, {.ssrc0 = 129, .ssrc1 = 128})[0],
      cdna4::build_sopp(cdna4::kSNopSopp)[0]};
  for (const uint32_t enable : writes) {
    const std::vector<uint8_t> image = make_gfx950_kernel_elf(
        {cdna4::build_sopp(cdna4::kSCbranchScc1Sopp, {.simm16 = 2})[0], enable, jump.value(),
         cdna4::build_sopp(cdna4::kSNopSopp)[0], cdna4::build_sopp(cdna4::kSEndpgmSopp)[0]},
        64);
    const AmdGpuCodeObject object(image.data(), image.size());
    for (const InstrumentationKind kind :
         {InstrumentationKind::BeforeInst, InstrumentationKind::AfterInst,
          InstrumentationKind::KernelExit}) {
      SCOPED_TRACE(enable);
      SCOPED_TRACE(static_cast<int>(kind));
      Instrumentor instrumentor(object, kArch);
      instrumentor.add_point({.anchor_offset = kind == InstrumentationKind::KernelExit ? 16u : 12u,
                              .kind = kind,
                              .probe_obj = &probe,
                              .probe_symbol = "unknown_mode",
                              .probe_args = {}});
      const InstrumentedCodeObject result = instrumentor.patch();
      EXPECT_EQ(result.errors.size(), 1u);
      if (!result.errors.empty()) {
        EXPECT_NE(result.errors.front().find("may inherit enabled"), std::string::npos)
            << result.errors.front();
      }
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_TRUE(result.sites.empty());
    }
    Instrumentor entry(object, kArch);
    entry.add_point({.kind = InstrumentationKind::KernelEntry,
                     .probe_obj = &probe,
                     .probe_symbol = "unknown_mode",
                     .probe_args = {}});
    const Instrumentor::ValidationResult dispatch = entry.validate_points();
    EXPECT_TRUE(dispatch.errors.empty())
        << (dispatch.errors.empty() ? "" : dispatch.errors.front());
    EXPECT_EQ(dispatch.sites.size(), 1u);
  }
}

TEST(InstrumentorProbePatch, BeforeInstRetainsBoundedFallthroughModeProof) {
  const std::vector<uint8_t> image =
      make_gfx950_kernel_elf({cdna4::build_sopp(cdna4::kSNopSopp)[0]}, 64);
  const AmdGpuCodeObject object(image.data(), image.size());
  const std::vector<uint8_t> body = make_gfx950_probe_elf("fallthrough", {kProbeSetpcS30S31});
  const AmdGpuCodeObject probe(body.data(), body.size());
  // Falling off the text cannot introduce an incoming path to this earlier
  // observation. AfterInst retains its existing stricter completeness rule.
  for (const InstrumentationKind kind :
       {InstrumentationKind::BeforeInst, InstrumentationKind::AfterInst}) {
    Instrumentor instrumentor(object, rocjitsu::IsaFamily::Cdna4);
    instrumentor.add_point(
        {.kind = kind, .probe_obj = &probe, .probe_symbol = "fallthrough", .probe_args = {}});
    const Instrumentor::ValidationResult result = instrumentor.validate_points();
    EXPECT_EQ(result.errors.empty(), kind == InstrumentationKind::BeforeInst);
  }
}

TEST(InstrumentorProbePatch, CallableModeProofBoundsHiddenEntryReturns) {
  for (const uint32_t flags : {EF_AMDGPU_MACH_AMDGCN_GFX942, EF_AMDGPU_MACH_AMDGCN_GFX950}) {
    const rocjitsu::IsaFamily arch = flags == EF_AMDGPU_MACH_AMDGCN_GFX942
                                         ? rocjitsu::IsaFamily::Cdna3
                                         : rocjitsu::IsaFamily::Cdna4;
    const util::FailureOr<uint32_t> nop = build_s_nop(0, arch);
    const util::FailureOr<uint32_t> call = build_s_call_b64(4, 1, arch);
    const util::FailureOr<uint32_t> end = build_s_endpgm(arch);
    const util::FailureOr<uint32_t> low = build_s_add_u32(4, 4, 255, arch);
    const util::FailureOr<uint32_t> high = build_s_addc_u32(5, 5, 193, arch);
    const util::FailureOr<uint32_t> ret = build_s_setpc_b64(4, arch);
    const util::FailureOr<uint32_t> probe_ret = build_s_setpc_b64(30, arch);
    ASSERT_TRUE(nop.succeeded() && call.succeeded() && end.succeeded() && low.succeeded() &&
                high.succeeded() && ret.succeeded() && probe_ret.succeeded());
    const std::array<uint32_t, 3> writes = {
        nop.value(), cdna4::build_sopc(cdna4::kSSetGprIdxOnSopc, {.ssrc0 = 5, .ssrc1 = 8})[0],
        cdna4::build_sopc(cdna4::kSSetvskipSopc, {.ssrc0 = 129, .ssrc1 = 128})[0]};
    const std::vector<uint8_t> body =
        make_amdgpu_probe_elf("closed_mode", {probe_ret.value()}, flags);
    const AmdGpuCodeObject probe(body.data(), body.size());
    for (const uint32_t write : writes) {
      SCOPED_TRACE(flags);
      SCOPED_TRACE(write);
      // The helper returns to descriptor entry rather than the continuation.
      // Its bounded edge is safe for MODE only if the whole text preserves it.
      const std::vector<uint8_t> image =
          make_amdgpu_kernel_elf({nop.value(), call.value(), end.value(), write, low.value(),
                                  static_cast<uint32_t>(-8), high.value(), ret.value()},
                                 64, 3, flags);
      const AmdGpuCodeObject object(image.data(), image.size());
      for (const InstrumentationKind kind :
           {InstrumentationKind::BeforeInst, InstrumentationKind::AfterInst}) {
        Instrumentor instrumentor(object, arch);
        instrumentor.add_point(
            {.kind = kind, .probe_obj = &probe, .probe_symbol = "closed_mode", .probe_args = {}});
        const Instrumentor::ValidationResult result = instrumentor.validate_points();
        const bool admitted = write == nop.value() && kind == InstrumentationKind::BeforeInst;
        EXPECT_EQ(result.errors.empty(), admitted)
            << (result.errors.empty() ? "" : result.errors.front());
      }
    }
  }
}

TEST(InstrumentorProbePatch, ComputedReentryMustBeBoundedForEveryCaller) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint32_t kNop = build_s_nop(0, kArch).value();
  constexpr uint32_t kBranch = cdna4::build_sopp(cdna4::kSCbranchScc1Sopp, {.simm16 = 2})[0];
  constexpr uint32_t kEarlyCall = build_s_call_b64(4, 3, kArch).value();
  constexpr uint32_t kLateCall = build_s_call_b64(4, 1, kArch).value();
  constexpr uint32_t kEnd = build_s_endpgm(kArch).value();
  constexpr uint32_t kLow = build_s_add_u32(4, 4, 255, kArch).value();
  constexpr uint32_t kHigh = build_s_addc_u32(5, 5, 193, kArch).value();
  constexpr uint32_t kReturn = build_s_setpc_b64(4, kArch).value();
  const std::vector<uint8_t> body = make_gfx950_probe_elf("observe", {kProbeSetpcS30S31});
  const AmdGpuCodeObject probe(body.data(), body.size());

  // Both calls target byte 24 and save their continuation in s[4:5]. The
  // helper subtracts 20. The later call returns to the descriptor entry at
  // byte 0, but the earlier call returns eight bytes before the text.
  for (const bool early_call : {false, true}) {
    SCOPED_TRACE(early_call);
    const std::vector<uint8_t> image =
        make_gfx950_kernel_elf({kNop, kBranch, early_call ? kEarlyCall : kEnd, kEnd, kLateCall,
                                kEnd, kLow, static_cast<uint32_t>(-20), kHigh, kReturn},
                               64);
    const AmdGpuCodeObject object(image.data(), image.size());
    Instrumentor instrumentor(object, kArch);
    instrumentor.add_point({.kind = InstrumentationKind::BeforeInst,
                            .probe_obj = &probe,
                            .probe_symbol = "observe",
                            .probe_args = {}});
    const Instrumentor::ValidationResult validation = instrumentor.validate_points();
    if (early_call) {
      ASSERT_EQ(validation.errors.size(), 1u);
      EXPECT_NE(validation.errors.front().find("may inherit enabled GPR indexing"),
                std::string::npos)
          << validation.errors.front();
      EXPECT_TRUE(validation.sites.empty());
    } else {
      ASSERT_TRUE(validation.errors.empty()) << validation.errors.front();
      EXPECT_EQ(validation.sites.size(), 1u);
    }
  }
}

TEST(InstrumentorProbePatch, Cdna3ComputedReentryRequiresAnUnchangedReturnLink) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna3;
  constexpr uint32_t kNop = build_s_nop(0, kArch).value();
  constexpr uint32_t kCall = build_s_call_b64(46, 1, kArch).value();
  constexpr uint32_t kEnd = build_s_endpgm(kArch).value();
  constexpr uint32_t kWriteVcc =
      build_s_add_u32(amdgpu::kVccSelectorFirst, 46, 128 + 8, kArch).value();
  constexpr uint32_t kAddLow = build_s_add_u32(46, 46, 255, kArch).value();
  constexpr uint32_t kAddHigh = build_s_addc_u32(47, 47, 193, kArch).value();
  constexpr uint32_t kReturn = build_s_setpc_b64(46, kArch).value();
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "observe", {build_s_setpc_b64(30, kArch).value()}, EF_AMDGPU_MACH_AMDGCN_GFX942);
  const AmdGpuCodeObject probe(body.data(), body.size());

  // The call saves PC=8. Subtracting 8 returns to the descriptor entry unless the
  // prefix first adds 8 to the link through VCC, in which case it returns to s_endpgm.
  for (const uint32_t sgprs : {48u, 64u}) {
    for (const uint32_t prefix : {kNop, kWriteVcc}) {
      SCOPED_TRACE(testing::Message() << "sgprs=" << sgprs << " prefix=" << prefix);
      const std::vector<uint8_t> image = test::make_gfx942_kernel_elf(
          {kNop, kCall, kEnd, prefix, kAddLow, static_cast<uint32_t>(-8), kAddHigh, kReturn}, 64,
          sgprs / 8 - 1);
      const AmdGpuCodeObject object(image.data(), image.size());
      Instrumentor instrumentor(object, kArch);
      instrumentor.add_point({.kind = InstrumentationKind::BeforeInst,
                              .probe_obj = &probe,
                              .probe_symbol = "observe",
                              .probe_args = {}});
      const bool admitted = prefix == kNop || sgprs == 64;
      const InstrumentedCodeObject result = instrumentor.patch();
      EXPECT_EQ(result.errors.empty(), admitted)
          << (result.errors.empty() ? "" : result.errors.front());
      EXPECT_EQ(result.sites.size(), admitted ? 1u : 0u);
      EXPECT_EQ(result.elf_bytes.empty(), !admitted);
    }
  }
}

void enable_dynamic_vgprs(std::vector<uint8_t> &image, rocjitsu::IsaFamily arch) {
  const AmdGpuCodeObject original(image.data(), image.size());
  ASSERT_TRUE(original.is_valid());
  ASSERT_EQ(original.rodata_sections().size(), 1u);
  const uint64_t offset = original.rodata_sections().front()->sectionOffset();
  amdhsa::kernel_descriptor_t descriptor = {};
  std::memcpy(&descriptor, image.data() + offset, sizeof(descriptor));
  // LLVM AMDHSAKernelDescriptor.h: gfx120 RSRC2 bit 6; gfx125 RSRC3 bit 17.
  if (arch == rocjitsu::IsaFamily::Rdna4) {
    descriptor.compute_pgm_rsrc2 |= 1u << 6;
  } else {
    descriptor.compute_pgm_rsrc3 |= 1u << 17;
  }
  std::memcpy(image.data() + offset, &descriptor, sizeof(descriptor));
}

TEST(InstrumentorProbePatch, CallableSitesRejectUnprovenDynamicVgprsAtDispatch) {
  struct Case {
    InstrumentationKind kind;
    uint64_t offset;
    bool uses_v40;
  };
  const Case placements[] = {
      {.kind = InstrumentationKind::AfterInst, .offset = 0, .uses_v40 = false},
      {.kind = InstrumentationKind::BeforeInst, .offset = 4, .uses_v40 = false},
      {.kind = InstrumentationKind::BeforeInst, .offset = 4, .uses_v40 = true},
      {.kind = InstrumentationKind::KernelEntry, .offset = 0, .uses_v40 = true},
      {.kind = InstrumentationKind::KernelExit, .offset = 8, .uses_v40 = true},
  };
  for (const uint32_t flags : {EF_AMDGPU_MACH_AMDGCN_GFX1200, EF_AMDGPU_MACH_AMDGCN_GFX1201,
                               EF_AMDGPU_MACH_AMDGCN_GFX1250}) {
    SCOPED_TRACE(flags);
    const rocjitsu::IsaFamily arch = arch_for_elf_mach(flags);
    const util::FailureOr<uint32_t> read_v7 = build_v_mov_b32_src(2, 256 + 7, arch);
    const util::FailureOr<uint32_t> read_v40 = build_v_mov_b32_src(3, 256 + 40, arch);
    const util::FailureOr<uint32_t> end = build_s_endpgm(arch);
    const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, arch);
    ASSERT_TRUE(read_v7.succeeded() && read_v40.succeeded() && end.succeeded() && ret.succeeded());
    const std::vector<uint8_t> low_image =
        make_amdgpu_probe_elf("clobber_v7", {test::make_mov_vgpr_inline(7, 5), ret.value()}, flags);
    const AmdGpuCodeObject low_probe(low_image.data(), low_image.size());
    const uint32_t write_v40 = test::make_mov_vgpr_inline(40, 5);
    const std::vector<uint8_t> high_image =
        make_amdgpu_probe_elf("use_v40", {write_v40, read_v40.value(), ret.value()}, flags);
    const AmdGpuCodeObject high_probe(high_image.data(), high_image.size());
    for (const bool dynamic : {false, true}) {
      SCOPED_TRACE(dynamic);
      // Same 32-VGPR descriptor count, same guest and probes, no s_alloc_vgpr.
      std::vector<uint8_t> image = test::with_resource_metadata(
          make_amdgpu_kernel_elf({test::make_mov_vgpr_inline(7, 9), read_v7.value(), end.value()},
                                 64, 3, flags, arch == rocjitsu::IsaFamily::Rdna4 ? 3 : 1, 0, false,
                                 false, false, false, true),
          {{"test_kernel", 0, 32, 32, 0}});
      if (dynamic) {
        ASSERT_NO_FATAL_FAILURE(enable_dynamic_vgprs(image, arch));
      }
      const AmdGpuCodeObject object(image.data(), image.size());
      for (const Case &placement : placements) {
        SCOPED_TRACE(testing::Message()
                     << static_cast<int>(placement.kind) << " uses_v40=" << placement.uses_v40);
        Instrumentor instrumentor(
            object, arch, {.register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 32}});
        instrumentor.add_point({.anchor_offset = placement.offset,
                                .kind = placement.kind,
                                .probe_obj = placement.uses_v40 ? &high_probe : &low_probe,
                                .probe_symbol = placement.uses_v40 ? "use_v40" : "clobber_v7",
                                .probe_args = {}});
        const Instrumentor::ValidationResult validation = instrumentor.validate_points();
        EXPECT_EQ(validation.errors.empty(), !dynamic);
        EXPECT_EQ(validation.sites.size(), dynamic ? 0u : 1u);
        const InstrumentedCodeObject result = instrumentor.patch();
        if (dynamic) {
          EXPECT_TRUE(result.elf_bytes.empty());
          EXPECT_TRUE(result.sites.empty());
          EXPECT_FALSE(result.errors.empty());
          if (!result.errors.empty()) {
            EXPECT_NE(result.errors.front().find("VGPR allocation"), std::string::npos)
                << result.errors.front();
          }
          continue;
        }
        ASSERT_TRUE(result.errors.empty()) << result.errors.front();
        ASSERT_EQ(result.sites.size(), 1u);
        const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
        const std::vector<uint32_t> words = section_words(patched, ".text");
        if (placement.uses_v40) {
          const std::array<uint32_t, 3> probe_body = {write_v40, read_v40.value(), ret.value()};
          EXPECT_FALSE(std::ranges::search(words, probe_body).empty());
          EXPECT_EQ(result.resources.vgprs, 48u);
          continue;
        }
        // The guest reads v7 at byte 4. Both adjacent observation points must save it.
        const InstrumentedSite &site = result.sites.front();
        const size_t begin = site.instrumentation_offset / sizeof(uint32_t);
        const size_t size = site.instrumentation_size / sizeof(uint32_t);
        ASSERT_LE(begin, words.size());
        ASSERT_LE(size, words.size() - begin);
        const std::span<const uint32_t> envelope = std::span(words).subspan(begin, size);
        const util::FailureOr<uint32_t> save = build_v_mov_b32_src(32, 256 + 7, arch);
        const util::FailureOr<uint32_t> restore = build_v_mov_b32_src(7, 256 + 32, arch);
        ASSERT_TRUE(save.succeeded() && restore.succeeded());
        const std::span<const uint32_t>::iterator saved = std::ranges::find(envelope, save.value());
        ASSERT_NE(saved, envelope.end());
        EXPECT_NE(std::find(saved + 1, envelope.end(), restore.value()), envelope.end());
        EXPECT_EQ(result.resources.vgprs, arch == rocjitsu::IsaFamily::Rdna4 ? 40u : 48u);
      }
    }
  }
}

TEST(InstrumentorProbePatch, DynamicVgprDispatchRejectsNoBarrierLdsProbePlan) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  constexpr uint32_t kMach = EF_AMDGPU_MACH_AMDGCN_GFX1250;
  constexpr std::array<uint32_t, 2> kStore =
      cdna5::build_vds(cdna5::kDsStoreB32Vds, {.addr = 0, .data0 = 7});
  constexpr uint32_t kEnd = build_s_endpgm(kArch).value();
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "observe", {test::make_mov_vgpr_inline(7, 5), build_s_setpc_b64(30, kArch).value()}, kMach);
  const AmdGpuCodeObject probe(body.data(), body.size());
  // ConSan queues entry, access and exit callbacks in a kernel with no barrier.
  const std::array sites = {std::pair{InstrumentationKind::KernelEntry, 0u},
                            std::pair{InstrumentationKind::BeforeInst, 4u},
                            std::pair{InstrumentationKind::KernelExit, 12u}};
  for (const bool dynamic : {false, true}) {
    SCOPED_TRACE(dynamic);
    std::vector<uint8_t> image = test::with_resource_metadata(
        make_kernarg_kernel_elf({test::make_mov_vgpr_inline(7, 9), kStore[0], kStore[1], kEnd}, 0,
                                kMach, kTestKernargSize, true, 3, 0, 1),
        {{"test_kernel", kTestKernargSize, 32, 32, 0}});
    if (dynamic) {
      ASSERT_NO_FATAL_FAILURE(enable_dynamic_vgprs(image, kArch));
    }
    const AmdGpuCodeObject object(image.data(), image.size());
    Instrumentor instrumentor(
        object, kArch,
        {.kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper,
         .preservation = GuestStatePreservation::DeclaredRegisters,
         .register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 32}});
    for (const auto &[kind, offset] : sites) {
      instrumentor.add_point({.anchor_offset = offset,
                              .kind = kind,
                              .probe_obj = &probe,
                              .probe_symbol = "observe",
                              .probe_args = {{.source = ProbeArgSource::LogBufferPtrLo},
                                             {.source = ProbeArgSource::LogBufferPtrHi}},
                              .force_full_exec = true});
    }
    const InstrumentedCodeObject result = instrumentor.patch();
    if (dynamic) {
      ASSERT_FALSE(result.errors.empty());
      EXPECT_NE(result.errors.front().find("VGPR allocation"), std::string::npos)
          << result.errors.front();
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_TRUE(result.sites.empty());
    } else {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      ASSERT_EQ(result.sites.size(), sites.size());
      for (size_t i = 0; i < sites.size(); ++i) {
        EXPECT_EQ(result.sites[i].kind, sites[i].first);
        EXPECT_EQ(result.sites[i].original_offset, sites[i].second);
      }
      EXPECT_GT(result.resources.vgprs, 32u);
      const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
      const std::vector<uint32_t> words = section_words(patched, ".text");
      const size_t access = result.sites[1].guest_offset / sizeof(uint32_t);
      ASSERT_LT(access + 1, words.size());
      EXPECT_EQ(words[access], kStore[0]);
      EXPECT_EQ(words[access + 1], kStore[1]);
    }
  }
}

TEST(InstrumentorProbePatch, CallableSitesCheckDynamicVgprOwnersOfSharedCode) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  constexpr uint32_t kMach = EF_AMDGPU_MACH_AMDGCN_GFX1200;
  constexpr uint32_t kNop = rdna4::build_sopp(rdna4::kSNopSopp)[0];
  constexpr uint32_t kEnd = rdna4::build_sopp(rdna4::kSEndpgmSopp)[0];
  const std::vector<uint8_t> probe_image = make_amdgpu_probe_elf(
      "marker", {test::make_mov_vgpr_inline(7, 5), build_s_setpc_b64(30, kArch).value()}, kMach);
  const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
  constexpr uint32_t kBranchToStaticEntry =
      rdna4::build_sopp(rdna4::kSBranchSopp, {.simm16 = 63})[0];
  constexpr uint32_t kUnresolved = build_s_setpc_b64(8, kArch).value();
  // The dynamic kernel can end independently, branch to the static kernel at
  // byte 256, or jump to an unknown address that could reach that kernel.
  for (const uint32_t transfer : {kEnd, kBranchToStaticEntry, kUnresolved}) {
    SCOPED_TRACE(transfer);
    std::vector<uint32_t> words(66, kNop);
    words[0] = transfer;
    words.back() = kEnd;
    std::vector<uint8_t> image = make_amdgpu_two_kernel_elf(words, 0, 3, kMach, {true, true});
    ASSERT_NO_FATAL_FAILURE(enable_dynamic_vgprs(image, kArch));
    const AmdGpuCodeObject original(image.data(), image.size());
    ASSERT_EQ(original.text_sections().size(), 1u);
    const Section &text = *original.text_sections().front();
    std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(image, text.sectionOffset(), text.size());
    ASSERT_EQ(kernels.size(), 2u);
    KernelDescriptorInfo &second = kernels.back();
    second.descriptor.kernel_code_entry_byte_offset += 256;
    std::memcpy(image.data() + second.descriptor_file_offset, &second.descriptor,
                sizeof(second.descriptor));
    const AmdGpuCodeObject object(image.data(), image.size());
    for (const InstrumentationKind kind :
         {InstrumentationKind::BeforeInst, InstrumentationKind::AfterInst,
          InstrumentationKind::KernelExit}) {
      SCOPED_TRACE(static_cast<int>(kind));
      Instrumentor instrumentor(object, kArch);
      instrumentor.add_point(
          {.anchor_offset = kind == InstrumentationKind::KernelExit ? 260u : 256u,
           .kind = kind,
           .probe_obj = &probe,
           .probe_symbol = "marker",
           .probe_args = {}});
      const bool admitted = transfer == kEnd;
      const Instrumentor::ValidationResult validation = instrumentor.validate_points();
      EXPECT_EQ(validation.sites.size(), admitted ? 1u : 0u);
      EXPECT_EQ(validation.errors.empty(), admitted);
      const InstrumentedCodeObject result = instrumentor.patch();
      EXPECT_EQ(result.errors.empty(), admitted)
          << (result.errors.empty() ? "" : result.errors.front());
      EXPECT_EQ(result.sites.size(), admitted ? 1u : 0u);
      EXPECT_EQ(result.elf_bytes.empty(), !admitted);
    }
  }
}

TEST(InstrumentorProbePatch, KernelEntryChecksDispatchVgprStorageDespiteGuestBackedge) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  constexpr uint32_t kNop = build_s_nop(0, kArch).value();
  constexpr uint32_t kGetPc = build_s_getpc_b64(8, kArch).value();
  constexpr uint32_t kAddLow = build_s_add_u32(8, 8, 255, kArch).value();
  constexpr uint32_t kAddHigh = build_s_addc_u32(9, 9, 193, kArch).value();
  constexpr uint32_t kExitIfExecZero =
      rdna4::build_sopp(rdna4::kSCbranchExeczSopp, {.simm16 = 1})[0];
  constexpr uint32_t kJump = build_s_setpc_b64(8, kArch).value();
  constexpr uint32_t kEnd = build_s_endpgm(kArch).value();
  const std::vector<uint8_t> body =
      make_gfx1200_probe_elf("entry_storage", {build_s_setpc_b64(30, kArch).value()});
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const bool dynamic : {false, true}) {
    SCOPED_TRACE(dynamic);
    // s_getpc returns byte 8. The conditional splits the computed jump from its
    // address calculation, leaving the backedge to byte 0 unresolved by the CFG.
    std::vector<uint8_t> image = make_amdgpu_kernel_elf(
        {kNop, kGetPc, kAddLow, static_cast<uint32_t>(-8), kAddHigh, kExitIfExecZero, kJump, kEnd},
        0, 3, EF_AMDGPU_MACH_AMDGCN_GFX1200, 3, 0, false, false, false, false, true);
    if (dynamic) {
      ASSERT_NO_FATAL_FAILURE(enable_dynamic_vgprs(image, kArch));
    }
    const AmdGpuCodeObject object(image.data(), image.size());
    for (const InstrumentationKind kind :
         {InstrumentationKind::KernelEntry, InstrumentationKind::BeforeInst}) {
      SCOPED_TRACE(static_cast<int>(kind));
      Instrumentor instrumentor(object, kArch);
      instrumentor.add_point(
          {.kind = kind, .probe_obj = &probe, .probe_symbol = "entry_storage", .probe_args = {}});
      const bool admitted = kind == InstrumentationKind::KernelEntry && !dynamic;
      const Instrumentor::ValidationResult validation = instrumentor.validate_points();
      EXPECT_EQ(validation.errors.empty(), admitted);
      const InstrumentedCodeObject result = instrumentor.patch();
      EXPECT_EQ(result.errors.empty(), admitted)
          << (result.errors.empty() ? "" : result.errors.front());
      EXPECT_EQ(result.sites.size(), admitted ? 1u : 0u);
      EXPECT_EQ(result.elf_bytes.empty(), !admitted);
      if (admitted && result.errors.empty()) {
        const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
        const std::optional<uint64_t> entry = test::patched_entry_text_offset(patched);
        ASSERT_TRUE(entry.has_value());
        EXPECT_NE(*entry, 0u);
        const std::vector<uint32_t> words = section_words(patched, ".text");
        ASSERT_GT(words.size(), 6u);
        EXPECT_EQ(words[0], kNop);
        EXPECT_EQ(words[6], kJump);
      }
    }
  }
}

TEST(InstrumentorProbePatch, AfterInstRejectsAllocationWithDynamicDescriptors) {
  for (const uint32_t flags : {EF_AMDGPU_MACH_AMDGCN_GFX1200, EF_AMDGPU_MACH_AMDGCN_GFX1250}) {
    const rocjitsu::IsaFamily arch = flags == EF_AMDGPU_MACH_AMDGCN_GFX1200
                                         ? rocjitsu::IsaFamily::Rdna4
                                         : rocjitsu::IsaFamily::Cdna5;
    for (const uint8_t count : {uint8_t{128}, uint8_t{4}}) {
      std::vector<uint8_t> image = make_amdgpu_kernel_elf(
          {rdna4::build_sop1(rdna4::kSAllocVgprSop1, {.ssrc0 = count})[0],
           rdna4::build_sopp(rdna4::kSNopSopp)[0], rdna4::build_sopp(rdna4::kSEndpgmSopp)[0]},
          64, 3, flags, 3, 0, false, false, false, false, true);
      ASSERT_NO_FATAL_FAILURE(enable_dynamic_vgprs(image, arch));
      const AmdGpuCodeObject object(image.data(), image.size());
      const util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, arch);
      ASSERT_TRUE(setpc.succeeded());
      const std::vector<uint8_t> body = make_amdgpu_probe_elf(
          "allocation", {test::make_mov_vgpr_inline(3, 5), setpc.value()}, flags);
      const AmdGpuCodeObject probe(body.data(), body.size());
      for (const uint64_t anchor_offset : {0u, 4u}) {
        SCOPED_TRACE(anchor_offset);
        Instrumentor instrumentor(object, arch);
        const InstrumentationPoint point = {.anchor_offset = anchor_offset,
                                            .kind = InstrumentationKind::AfterInst,
                                            .probe_obj = &probe,
                                            .probe_symbol = "allocation",
                                            .probe_args = {}};
        instrumentor.add_point(point);
        const InstrumentedCodeObject result = instrumentor.patch();
        ASSERT_EQ(result.errors.size(), 1u);
        EXPECT_NE(result.errors.front().find("VGPR allocation"), std::string::npos);
        EXPECT_TRUE(result.elf_bytes.empty());
      }
    }
  }
}

TEST(InstrumentorProbePatch, CallableSitesRejectReleasedStorageAtTheObservationPoint) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  constexpr uint32_t kNop = rdna4::build_sopp(rdna4::kSNopSopp)[0];
  constexpr uint32_t kWait = rdna4::build_sopp(rdna4::kSWaitStorecntSopp)[0];
  constexpr uint32_t kEnd = rdna4::build_sopp(rdna4::kSEndpgmSopp)[0];
  constexpr util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, kArch);
  static_assert(setpc.succeeded());
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "released", {test::make_mov_vgpr_inline(3, 5), setpc.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1200);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const uint16_t message : {1u, 3u}) {
    const uint32_t send = rdna4::build_sopp(rdna4::kSSendmsgSopp, {.simm16 = message})[0];
    const std::vector<uint8_t> image =
        make_amdgpu_kernel_elf({kNop, send, kWait, kEnd}, 64, 3, EF_AMDGPU_MACH_AMDGCN_GFX1200, 3,
                               0, false, false, false, false, true);
    const AmdGpuCodeObject object(image.data(), image.size());
    for (const InstrumentationKind kind :
         {InstrumentationKind::BeforeInst, InstrumentationKind::AfterInst,
          InstrumentationKind::KernelExit}) {
      for (const bool before_release : {false, true}) {
        if (before_release && kind == InstrumentationKind::KernelExit) {
          continue;
        }
        SCOPED_TRACE(message);
        SCOPED_TRACE(static_cast<int>(kind));
        SCOPED_TRACE(before_release);
        Instrumentor instrumentor(object, kArch);
        const InstrumentationPoint point = {.anchor_offset =
                                                before_release                            ? 0u
                                                : kind == InstrumentationKind::KernelExit ? 12u
                                                                                          : 8u,
                                            .kind = kind,
                                            .probe_obj = &probe,
                                            .probe_symbol = "released",
                                            .probe_args = {}};
        instrumentor.add_point(point);
        const InstrumentedCodeObject result = instrumentor.patch();
        const bool admitted = before_release || message != 3;
        ASSERT_EQ(result.errors.empty(), admitted)
            << (result.errors.empty() ? "" : result.errors.front());
        if (admitted) {
          EXPECT_FALSE(result.elf_bytes.empty());
        } else {
          EXPECT_NE(result.errors.front().find("VGPR allocation"), std::string::npos);
          EXPECT_TRUE(result.elf_bytes.empty());
          EXPECT_TRUE(result.sites.empty());
        }
      }
    }
  }
}

TEST(InstrumentorKernelBoundary, TerminalDeallocationBundlePreservesAdjacencyAndEntrySafety) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  constexpr uint32_t kMach = EF_AMDGPU_MACH_AMDGCN_GFX1250;
  constexpr uint32_t kNop = build_s_nop(0, kArch).value();
  constexpr uint32_t kEnd = build_s_endpgm(kArch).value();
  constexpr uint32_t kRelease = cdna5::build_sopp(cdna5::kSSendmsgSopp, {.simm16 = 3})[0];
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "terminal", {test::make_mov_vgpr_inline(7, 5), build_s_setpc_b64(30, kArch).value()}, kMach);
  const AmdGpuCodeObject probe(body.data(), body.size());
  struct Case {
    std::vector<uint32_t> words;
    uint64_t anchor = 0;
    bool admitted = false;
    std::string_view rejection = {};
  };
  const std::array cases = {
      Case{.words = {kNop, kRelease, kEnd}, .anchor = 4, .admitted = true},
      Case{.words = {build_s_branch(0, kArch).value(), kRelease, kEnd},
           .anchor = 4,
           .admitted = true},
      // A reference to the second instruction must not enter patched padding.
      Case{.words = {cdna5::build_sopp(cdna5::kSCbranchScc1Sopp, {.simm16 = 1})[0], kRelease, kEnd},
           .anchor = 4,
           .rejection = "branch reference enters"},
      Case{.words = {kNop, kRelease, kNop, kEnd},
           .anchor = 4,
           .rejection = "adjacent canonical s_endpgm"},
      // An earlier release makes storage unavailable before the callback.
      Case{.words = {kRelease, kNop, kRelease, kEnd}, .anchor = 8, .rejection = "VGPR allocation"},
  };
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.anchor);
    SCOPED_TRACE(test_case.words.front());
    const std::vector<uint8_t> image = test::with_resource_metadata(
        make_kernarg_kernel_elf(test_case.words, 0, kMach, kTestKernargSize, true, 3, 0, 1),
        {{"test_kernel", kTestKernargSize, 32, 32, 0}});
    const AmdGpuCodeObject object(image.data(), image.size());
    Instrumentor instrumentor(
        object, kArch,
        {.preservation = GuestStatePreservation::DeclaredRegisters,
         .register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 32}});
    instrumentor.add_point({.anchor_offset = test_case.anchor,
                            .kind = InstrumentationKind::KernelExit,
                            .probe_obj = &probe,
                            .probe_symbol = "terminal",
                            .probe_args = {}});
    const InstrumentedCodeObject result = instrumentor.patch();
    ASSERT_EQ(result.errors.empty(), test_case.admitted)
        << (result.errors.empty() ? "" : result.errors.front());
    if (!test_case.admitted) {
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_TRUE(result.sites.empty());
      EXPECT_NE(result.errors.front().find(test_case.rejection), std::string::npos)
          << result.errors.front();
      continue;
    }
    ASSERT_EQ(result.sites.size(), 1u);
    const InstrumentedSite &site = result.sites.front();
    EXPECT_EQ(site.original_size, 8u);
    EXPECT_EQ(site.guest_size, 8u);
    const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
    const std::vector<uint32_t> words = section_words(patched, ".text");
    EXPECT_EQ(words.at(site.guest_offset / 4), kRelease);
    EXPECT_EQ(words.at(site.guest_offset / 4 + 1), kEnd);
  }
}

TEST(InstrumentorProbePatch, KernelEntryUsesDispatchModeStateDespiteGuestBackedges) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint32_t kNop = cdna4::build_sopp(cdna4::kSNopSopp)[0];
  constexpr uint32_t kEnd = cdna4::build_sopp(cdna4::kSEndpgmSopp)[0];
  constexpr uint32_t kBack = cdna4::build_sopp(cdna4::kSCbranchScc1Sopp, {.simm16 = 0xfffc})[0];
  const std::vector<uint8_t> body = make_gfx950_probe_elf("entry_mode", {kProbeSetpcS30S31});
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const bool vskip : {false, true}) {
    const uint32_t enable =
        vskip ? cdna4::build_sopc(cdna4::kSSetvskipSopc, {.ssrc0 = 129, .ssrc1 = 128})[0]
              : cdna4::build_sopc(cdna4::kSSetGprIdxOnSopc, {.ssrc0 = 5, .ssrc1 = 8})[0];
    const uint32_t disable =
        vskip ? cdna4::build_sopc(cdna4::kSSetvskipSopc, {.ssrc0 = 128, .ssrc1 = 128})[0]
              : cdna4::build_sopp(cdna4::kSSetGprIdxOffSopp)[0];
    for (const bool clears : {false, true}) {
      const std::vector<uint8_t> image =
          make_gfx950_kernel_elf({kNop, enable, clears ? disable : kNop, kBack, kEnd}, 64);
      const AmdGpuCodeObject object(image.data(), image.size());
      for (const InstrumentationKind kind :
           {InstrumentationKind::KernelEntry, InstrumentationKind::BeforeInst,
            InstrumentationKind::AfterInst}) {
        SCOPED_TRACE(vskip);
        SCOPED_TRACE(clears);
        SCOPED_TRACE(static_cast<int>(kind));
        Instrumentor instrumentor(object, kArch);
        const InstrumentationPoint point = {
            .kind = kind, .probe_obj = &probe, .probe_symbol = "entry_mode", .probe_args = {}};
        instrumentor.add_point(point);
        const InstrumentedCodeObject result = instrumentor.patch();
        const bool admitted = kind == InstrumentationKind::KernelEntry ||
                              (clears && (vskip || kind != InstrumentationKind::AfterInst));
        ASSERT_EQ(result.errors.empty(), admitted)
            << (result.errors.empty() ? "" : result.errors.front());
        if (!admitted) {
          EXPECT_TRUE(result.elf_bytes.empty());
          if (!vskip && clears && kind == InstrumentationKind::AfterInst) {
            EXPECT_NE(result.errors.front().find("complete physical VGPR usage"),
                      std::string::npos);
          }
          continue;
        }
        ASSERT_FALSE(result.elf_bytes.empty());
        if (kind == InstrumentationKind::KernelEntry) {
          const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
          const std::optional<uint64_t> entry = test::patched_entry_text_offset(patched);
          ASSERT_TRUE(entry.has_value());
          EXPECT_NE(*entry, 0u);
          const std::vector<uint32_t> words = section_words(patched, ".text");
          ASSERT_GT(words.size(), 3u);
          EXPECT_EQ(words[0], kNop);
          EXPECT_EQ(words[3], kBack);
        }
      }
    }
  }
}

TEST(InstrumentorProbePatch, CallableRejectsProbeBodiesWithUnprovenValuCompletion) {
  const std::array<uint32_t, 2> mfma = cdna4::build_vop3p_mfma(
      cdna4::kVMfmaF6416x16x4F64Vop3pMfma, {.vdst = 0, .src0 = 272, .src1 = 274, .src2 = 256});
  const std::array<uint32_t, 2> wmma =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32F16Vop3p,
                         {.vdst = 0, .src0 = 272, .src1 = 280, .src2 = 256, .opsel_hi = 3});
  const std::array<uint32_t, 2> prefix =
      cdna5::build_vop3p(0x35, {.src0 = 128, .src1 = 128, .src2 = 128});
  const std::array<uint32_t, 2> block_prefix =
      cdna5::build_vop3p(0x3a, {.src0 = 128, .src1 = 128, .src2 = 128});
  std::array<uint32_t, 2> scaled =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128F8f6f4Vop3p,
                         {.vdst = 0, .opsel = 4, .src0 = 272, .src1 = 280, .src2 = 256});
  scaled[0] |= 1u << 14;
  EXPECT_EQ(prefix, (std::array<uint32_t, 2>{0xcc350000u, 0x02010080u}));
  EXPECT_EQ(block_prefix, (std::array<uint32_t, 2>{0xcc3a0000u, 0x02010080u}));
  EXPECT_EQ(scaled, (std::array<uint32_t, 2>{0xcc336000u, 0x04023110u}));
  struct Case {
    rocjitsu::IsaFamily arch;
    uint32_t flags;
    std::vector<uint32_t> producer;
  };
  const std::array<Case, 6> cases = {{
      {.arch = rocjitsu::IsaFamily::Cdna3,
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX942,
       .producer = {mfma[0], mfma[1]}},
      {.arch = rocjitsu::IsaFamily::Cdna4,
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX950,
       .producer = {mfma[0], mfma[1]}},
      {.arch = rocjitsu::IsaFamily::Cdna5,
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX1250,
       .producer = {wmma[0], wmma[1]}},
      {.arch = rocjitsu::IsaFamily::Cdna5,
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX1251,
       .producer = {wmma[0], wmma[1]}},
      {.arch = rocjitsu::IsaFamily::Cdna5,
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX1250,
       .producer = {prefix[0], prefix[1], scaled[0], scaled[1]}},
      {.arch = rocjitsu::IsaFamily::Cdna5,
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX1251,
       .producer = {block_prefix[0], block_prefix[1], scaled[0], scaled[1]}},
  }};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.flags);
    SCOPED_TRACE(test_case.producer.front());
    const util::FailureOr<uint32_t> anchor = build_v_mov_b32_src(0, 135, test_case.arch);
    const util::FailureOr<uint32_t> consume = build_v_mov_b32_src(8, 256, test_case.arch);
    const util::FailureOr<uint32_t> end = build_s_endpgm(test_case.arch);
    const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, test_case.arch);
    ASSERT_TRUE(anchor.succeeded() && consume.succeeded() && end.succeeded() && ret.succeeded());
    const bool wave32 = test_case.arch == rocjitsu::IsaFamily::Cdna5;
    const std::vector<uint8_t> image = test::with_resource_metadata(
        make_amdgpu_kernel_elf({anchor.value(), consume.value(), end.value()}, 64, 3,
                               test_case.flags, wave32 ? 1 : 3, 0, false, false, false, false,
                               wave32),
        {{"test_kernel", 0, 32, 32, 0}});
    const AmdGpuCodeObject object(image.data(), image.size());
    std::vector<uint32_t> probe_words;
    // Every matrix input is defined inside the probe. Rejection must
    // protect completion at return, rather than diagnose a cold live-in.
    for (uint16_t vgpr = 0; vgpr < 32; ++vgpr) {
      const util::FailureOr<uint32_t> initialize = build_v_mov_b32_src(vgpr, 128, test_case.arch);
      ASSERT_TRUE(initialize.succeeded());
      probe_words.push_back(initialize.value());
    }
    probe_words.insert(probe_words.end(), test_case.producer.begin(), test_case.producer.end());
    probe_words.push_back(ret.value());
    const std::vector<uint8_t> body =
        make_amdgpu_probe_elf("pending_probe", probe_words, test_case.flags);
    const AmdGpuCodeObject probe(body.data(), body.size());
    Instrumentor instrumentor(
        object, test_case.arch,
        {.register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 32}});
    instrumentor.add_point({.kind = InstrumentationKind::AfterInst,
                            .probe_obj = &probe,
                            .probe_symbol = "pending_probe",
                            .probe_args = {},
                            .force_full_exec = true});
    const InstrumentedCodeObject result = instrumentor.patch();
    EXPECT_EQ(result.errors.size(), 1u);
    if (result.errors.empty()) {
      continue;
    }
    EXPECT_NE(result.errors.front().find("completion"), std::string::npos) << result.errors.front();
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.sites.empty());
  }
}

// The arguments and probe body do not affect the object-wide hazard gate.
// Keep the instruction-family inventory separate from the scalar-site modes.
void expect_hazard_patch(rocjitsu::IsaFamily arch, uint32_t flags, std::vector<uint32_t> guest,
                         InstrumentationPoint point, bool admitted, std::string_view reason,
                         std::vector<uint32_t> probe_words = {}) {
  const util::FailureOr<uint32_t> end = build_s_endpgm(arch);
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, arch);
  ASSERT_TRUE(end.succeeded() && ret.succeeded());
  guest.push_back(end.value());
  probe_words.push_back(ret.value());
  const bool wave32 = arch == rocjitsu::IsaFamily::Cdna5 || arch == rocjitsu::IsaFamily::Rdna4;
  const uint32_t granulated_sgpr_count =
      arch == rocjitsu::IsaFamily::Cdna3 ? test::kCallableProbeGranulatedSgprCount : 3u;
  const uint32_t sgpr_count = (granulated_sgpr_count + 1) * 8;
  const std::vector<uint8_t> image = test::with_resource_metadata(
      make_amdgpu_kernel_elf(guest, 64, granulated_sgpr_count, flags, 7, wave32 ? 0 : 7, false,
                             false, false, false, wave32),
      {{"test_kernel", 0, sgpr_count, wave32 ? 64u : 32u, 0}});
  const std::vector<uint8_t> body = make_amdgpu_probe_elf("hazard_probe", probe_words, flags);
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  Instrumentor instrumentor(object, arch);
  point.probe_obj = &probe;
  point.probe_symbol = "hazard_probe";
  instrumentor.add_point(point);
  const InstrumentedCodeObject result = instrumentor.patch();
  EXPECT_EQ(result.errors.empty(), admitted)
      << (result.errors.empty() ? "" : result.errors.front());
  EXPECT_EQ(result.elf_bytes.empty(), !admitted);
  EXPECT_EQ(result.sites.size(), admitted ? 1u : 0u);
  if (!admitted) {
    ASSERT_EQ(result.errors.size(), 1u);
    EXPECT_NE(result.errors.front().find(reason), std::string::npos) << result.errors.front();
  }
}

TEST(InstrumentorProbePatch, AfterInstRequiresCompleteVgprUsageForModeLiteralsAndRelativeAccesses) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint32_t kNop = cdna4::build_sopp(cdna4::kSNopSopp)[0];
  constexpr uint16_t kIndexingBit = amdgpu::MODE_HWREG | (27u << 6);
  const uint32_t write =
      cdna4::build_sopk(cdna4::kSSetregImm32B32Sopk, {.simm16 = kIndexingBit})[0];
  // The literal is after the observation point and at a nonzero text offset.
  // A clear-only write is complete; enabling indexing hides physical uses.
  for (const uint32_t literal : {0u, 1u}) {
    SCOPED_TRACE(literal);
    expect_hazard_patch(
        kArch, EF_AMDGPU_MACH_AMDGCN_GFX950, {kNop, write, literal},
        {.kind = InstrumentationKind::AfterInst, .probe_symbol = {}, .probe_args = {}},
        literal == 0, "complete physical VGPR usage");
  }
  const uint32_t relative = rdna4::build_vop1(rdna4::kVMovrelsB32Vop1, {.src0 = 256, .vdst = 3})[0];
  expect_hazard_patch(
      rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1200,
      {rdna4::build_sopp(rdna4::kSNopSopp)[0], relative},
      {.kind = InstrumentationKind::AfterInst, .probe_symbol = {}, .probe_args = {}}, false,
      "complete physical VGPR usage");
}

TEST(InstrumentorProbePatch, AfterInstRejectsMfmaAnchorsAndPendingScalarDependencies) {
  struct Case {
    uint32_t flags;
    rocjitsu::IsaFamily arch;
    std::array<uint32_t, 2> words;
    uint16_t result;
  };
  const std::array<Case, 3> cases = {{
      {.flags = EF_AMDGPU_MACH_AMDGCN_GFX950,
       .arch = rocjitsu::IsaFamily::Cdna4,
       .words = cdna4::build_vop3p_mfma(cdna4::kVMfmaF6416x16x4F64Vop3pMfma,
                                        {.vdst = 8, .src0 = 256, .src1 = 258, .src2 = 264}),
       .result = 8},
      {.flags = EF_AMDGPU_MACH_AMDGCN_GFX942,
       .arch = rocjitsu::IsaFamily::Cdna3,
       .words = cdna4::build_vop3p_mfma(cdna4::kVMfmaF3232x32x8F16Vop3pMfma,
                                        {.vdst = 0, .src0 = 272, .src1 = 274, .src2 = 256}),
       .result = 0},
      {.flags = EF_AMDGPU_MACH_AMDGCN_GFX950,
       .arch = rocjitsu::IsaFamily::Cdna4,
       .words = cdna4::build_vop3p_mfma(cdna4::kVSmfmacF3216x16x64Bf16Vop3pMfma,
                                        {.vdst = 0, .src0 = 272, .src1 = 274, .src2 = 256}),
       .result = 0},
  }};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.flags);
    const std::unique_ptr<Decoder> decoder = Decoder::create(test_case.arch);
    ASSERT_NE(decoder, nullptr);
    const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, test_case.words.data()));
    ASSERT_TRUE(anchor && anchor->is_mfma());
    const std::vector<ProbeArgValue> args = test_case.flags == EF_AMDGPU_MACH_AMDGCN_GFX942
                                                ? std::vector<ProbeArgValue>{}
                                                : std::vector{probe_arg_vgpr(test_case.result)};
    expect_hazard_patch(
        test_case.arch, test_case.flags, {test_case.words[0], test_case.words[1]},
        {.kind = InstrumentationKind::AfterInst, .probe_symbol = {}, .probe_args = args}, false,
        "MFMA", {test::make_mov_vgpr_inline(0, 5)});
  }
  // A scalar observation still inherits the producer's dependencies; its guest
  // spacing remains after the callback. Exercise no, constant, and result args
  // once each, plus matching producer-free admission controls.
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna3;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  static_assert(nop.succeeded());
  const util::FailureOr<uint32_t> consume = build_v_mov_b32_src(5, 256, kArch);
  ASSERT_TRUE(consume.succeeded());
  for (const std::vector<ProbeArgValue> &args :
       {std::vector<ProbeArgValue>{}, std::vector{probe_arg_imm(1)},
        std::vector{probe_arg_vgpr(0)}}) {
    SCOPED_TRACE(args.empty() ? -1 : static_cast<int>(args.front().source));
    for (const bool producer : {false, true}) {
      SCOPED_TRACE(producer);
      const std::array<uint32_t, 2> prefix =
          producer ? cases[1].words : std::array{nop.value(), nop.value()};
      std::vector<uint32_t> guest = {prefix[0], prefix[1], nop.value()};
      guest.insert(guest.end(), 20, nop.value());
      guest.push_back(consume.value());
      expect_hazard_patch(kArch, EF_AMDGPU_MACH_AMDGCN_GFX942, guest,
                          {.anchor_offset = 8,
                           .kind = InstrumentationKind::AfterInst,
                           .probe_symbol = {},
                           .probe_args = args},
                          !producer, "MFMA");
    }
  }
}

TEST(InstrumentorProbePatch, OptInCdna5SpacingProtectsKnownProducersAndRejectsUnknownMatrix) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  constexpr uint32_t kMach = EF_AMDGPU_MACH_AMDGCN_GFX1250;
  const std::array<uint32_t, 2> dense =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32F16Vop3p,
                         {.vdst = 8, .src0 = 272, .src1 = 280, .src2 = 264, .opsel_hi = 3});
  const std::array<uint32_t, 2> unknown =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32Bf16Vop3p,
                         {.vdst = 8, .src0 = 272, .src1 = 280, .src2 = 264, .opsel_hi = 3});
  const uint32_t nop = build_s_nop(0, kArch).value();
  const uint32_t end = build_s_endpgm(kArch).value();
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "spaced", {build_v_mov_b32_src(8, 256, kArch).value(), build_s_setpc_b64(30, kArch).value()},
      kMach);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const bool supported : {false, true}) {
    const std::array<uint32_t, 2> producer = supported ? dense : unknown;
    for (const bool enabled : {false, true}) {
      SCOPED_TRACE(supported);
      SCOPED_TRACE(enabled);
      const std::vector<uint8_t> image = test::with_resource_metadata(
          make_amdgpu_kernel_elf({producer[0], producer[1], nop, end}, 0, 3, kMach, 3, 0, false,
                                 false, false, false, true),
          {{"test_kernel", 0, 32, 64, 0}});
      const AmdGpuCodeObject object(image.data(), image.size());
      Instrumentor instrumentor(
          object, kArch,
          {.preservation = GuestStatePreservation::DeclaredRegisters,
           .register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 64},
           .cdna5_spacing = enabled ? Cdna5CallableSpacing::ConservativeKnownProducers
                                    : Cdna5CallableSpacing::Default});
      instrumentor.add_point({.anchor_offset = 8,
                              .kind = InstrumentationKind::AfterInst,
                              .probe_obj = &probe,
                              .probe_symbol = "spaced",
                              .probe_args = {probe_arg_vgpr(8)}});
      const InstrumentedCodeObject result = instrumentor.patch();
      const bool admitted = enabled && supported;
      ASSERT_EQ(result.errors.empty(), admitted)
          << (result.errors.empty() ? "" : result.errors.front());
      ASSERT_EQ(result.sites.size(), admitted ? 1u : 0u);
      if (enabled && !supported) {
        EXPECT_NE(result.errors.front().find("unknown matrix producer"), std::string::npos);
      }
      if (admitted) {
        const InstrumentedSite &site = result.sites.front();
        EXPECT_EQ(site.instrumentation_offset, site.guest_offset + 4);
        const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
        const std::vector<uint32_t> words = section_words(patched, ".text");
        const std::span<const uint32_t> envelope(words.data() + site.instrumentation_offset / 4,
                                                 site.instrumentation_size / 4);
        const uint32_t vector_nop = cdna5::build_vop1(cdna5::kVNopVop1)[0];
        EXPECT_EQ(std::ranges::count(envelope, vector_nop), 8);
      }
    }
  }
}

std::vector<uint8_t> callable_capability_kernel(std::span<const uint32_t> producer) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  std::vector<uint32_t> words = {build_s_nop(0, kArch).value()};
  words.insert(words.end(), producer.begin(), producer.end());
  // Keep the original guest independent of envelope placement. Packed permutes
  // have their required VALU follower; dense WMMA has its four coexecution slots.
  words.insert(words.end(), 4, cdna5::build_vop1(cdna5::kVNopVop1)[0]);
  words.push_back(build_s_endpgm(kArch).value());
  return test::with_resource_metadata(make_kernarg_kernel_elf(words, 0,
                                                              EF_AMDGPU_MACH_AMDGCN_GFX1250,
                                                              kTestKernargSize, true, 3, 0, 3),
                                      {{"test_kernel", kTestKernargSize, 32, 64, 0}});
}

InstrumentationOptions callable_capability_options(const KernelDescriptorInfo &kernel,
                                                   bool explicit_entry) {
  if (explicit_entry)
    return {.register_growth = std::nullopt,
            .entries = {{.descriptor_file_offset = kernel.descriptor_file_offset,
                         .preservation = GuestStatePreservation::DeclaredRegisters,
                         .register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 64},
                         .cdna5_spacing = Cdna5CallableSpacing::ConservativeKnownProducers}}};
  return {.preservation = GuestStatePreservation::DeclaredRegisters,
          .register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 64},
          .cdna5_spacing = Cdna5CallableSpacing::ConservativeKnownProducers};
}

struct Fp32BoundaryFixture {
  std::vector<uint32_t> words;
  uint64_t first_wmma_offset;
  uint64_t interior_offset;
  uint64_t second_wmma_offset;
};

Fp32BoundaryFixture fp32_boundary_fixture(uint8_t reuse) {
  constexpr IsaFamily arch = IsaFamily::Cdna5;
  Fp32BoundaryFixture fixture;
  fixture.words.push_back(build_s_nop(0, arch).value());
  for (uint16_t reg = 8; reg < 16; ++reg)
    fixture.words.push_back(build_v_mov_b32_src(reg, 128, arch).value());
  for (const uint16_t reg : {16, 17, 24, 25})
    fixture.words.push_back(build_v_mov_b32_src(reg, 242, arch).value()); // Float 1.0.
  const auto append_wmma = [&](uint8_t controls) {
    const std::array<uint32_t, 2> words =
        cdna5::build_vop3p(cdna5::kVWmmaF3216x16x4F32Vop3p,
                           {.vdst = 8,
                            .opsel = static_cast<uint8_t>((controls & 1) ? 4 : 0),
                            .opsel_hi_2 = static_cast<uint8_t>((controls & 2) ? 1 : 0),
                            .src0 = 272,
                            .src1 = 280,
                            .src2 = 264,
                            .opsel_hi = 3});
    fixture.words.insert(fixture.words.end(), words.begin(), words.end());
  };
  fixture.first_wmma_offset = fixture.words.size() * sizeof(uint32_t);
  append_wmma(0);
  fixture.interior_offset = fixture.words.size() * sizeof(uint32_t);
  fixture.words.push_back(build_s_nop(0, arch).value());
  fixture.second_wmma_offset = fixture.words.size() * sizeof(uint32_t);
  // Reused A/B values and their producer stay untouched between both WMMAs.
  append_wmma(reuse);
  fixture.words.push_back(cdna5::build_vop1(cdna5::kVNopVop1)[0]);
  fixture.words.push_back(build_s_endpgm(arch).value());
  return fixture;
}

TEST(InstrumentorCallableCapability, Fp32WmmaBoundariesKeepReuseSequencesAndGuestRegisters) {
  constexpr IsaFamily arch = IsaFamily::Cdna5;
  constexpr uint32_t machine = EF_AMDGPU_MACH_AMDGCN_GFX1250;
  std::vector<uint32_t> probe_words;
  for (uint16_t reg = 8; reg < 18; ++reg)
    probe_words.push_back(build_v_mov_b32_src(reg, 128, arch).value());
  for (const uint16_t reg : {24, 25})
    probe_words.push_back(build_v_mov_b32_src(reg, 128, arch).value());
  probe_words.push_back(build_s_setpc_b64(30, arch).value());
  const std::vector<uint8_t> body = make_amdgpu_probe_elf("fp32_boundary", probe_words, machine);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const uint8_t reuse : {0, 1, 2, 3}) {
    SCOPED_TRACE(reuse);
    const Fp32BoundaryFixture fixture = fp32_boundary_fixture(reuse);
    const std::vector<uint8_t> image = test::with_resource_metadata(
        make_kernarg_kernel_elf(fixture.words, 0, machine, kTestKernargSize, true, 3, 0, 3),
        {{"test_kernel", kTestKernargSize, 32, 64, 0}});
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    const Section &text = *object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(image, text.sectionOffset(), text.size());
    ASSERT_EQ(kernels.size(), 1u);
    for (const bool explicit_entry : {false, true}) {
      for (const InstrumentationKind kind :
           {InstrumentationKind::KernelEntry, InstrumentationKind::KernelExit}) {
        SCOPED_TRACE(explicit_entry);
        SCOPED_TRACE(static_cast<unsigned>(kind));
        Instrumentor instrumentor(object, arch,
                                  callable_capability_options(kernels.front(), explicit_entry));
        instrumentor.add_point(
            {.anchor_offset = kind == InstrumentationKind::KernelEntry
                                  ? 0
                                  : fixture.words.size() * sizeof(uint32_t) - sizeof(uint32_t),
             .kind = kind,
             .probe_obj = &probe,
             .probe_symbol = "fp32_boundary",
             .probe_args = kind == InstrumentationKind::KernelExit ? std::vector{probe_arg_vgpr(8)}
                                                                   : std::vector<ProbeArgValue>{}});
        const Instrumentor::ValidationResult validation = instrumentor.validate_points();
        ASSERT_TRUE(validation.errors.empty()) << validation.errors.front();
        EXPECT_FALSE(validation.callable_capability_error);
        ASSERT_EQ(validation.sites.size(), 1u);
        const InstrumentedCodeObject result = instrumentor.patch();
        ASSERT_TRUE(result.errors.empty()) << result.errors.front();
        EXPECT_FALSE(result.callable_capability_error);
        ASSERT_EQ(result.sites.size(), 1u);
        ASSERT_FALSE(result.elf_bytes.empty());
        const AmdGpuCodeObject prepared(result.elf_bytes.data(), result.elf_bytes.size());
        const std::vector<uint32_t> words = section_words(prepared, ".text");
        for (const uint64_t offset : {fixture.first_wmma_offset, fixture.second_wmma_offset}) {
          ASSERT_GE(words.size() * sizeof(uint32_t), offset + 2 * sizeof(uint32_t));
          EXPECT_EQ(std::memcmp(words.data() + offset / sizeof(uint32_t),
                                fixture.words.data() + offset / sizeof(uint32_t),
                                2 * sizeof(uint32_t)),
                    0);
        }
        const InstrumentedSite &site = result.sites.front();
        ASSERT_LE(site.instrumentation_offset + site.instrumentation_size,
                  words.size() * sizeof(uint32_t));
        const std::span<const uint32_t> envelope(words.data() +
                                                     site.instrumentation_offset / sizeof(uint32_t),
                                                 site.instrumentation_size / sizeof(uint32_t));
        EXPECT_EQ(std::ranges::count(envelope, cdna5::build_vop1(cdna5::kVNopVop1)[0]), 8);

        // The simulator checks represented VGPR preservation, not hardware
        // source-cache coherence. Boundary placement leaves reuse uninterrupted.
        const Section &prepared_text = *prepared.text_sections().front();
        const std::vector<KernelDescriptorInfo> prepared_kernels = scan_kernel_descriptors(
            result.elf_bytes, prepared_text.sectionOffset(), prepared_text.size());
        ASSERT_EQ(prepared_kernels.size(), 1u);
        test::DbiSim sim;
        ASSERT_NO_FATAL_FAILURE(sim.initialize("cdna5", 32));
        sim.set_wave32_dispatch();
        sim.set_entry_offset(prepared_kernels.front().entry_text_offset);
        const std::vector<std::vector<uint32_t>> values =
            sim.run_and_read_vgprs(words, 0, {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 25});
        ASSERT_EQ(values.size(), 12u);
        for (size_t index = 0; index < values.size(); ++index) {
          ASSERT_EQ(values[index].size(), 32u);
          for (const uint32_t value : values[index])
            EXPECT_EQ(value, index < 8 ? 0x41000000u : 0x3f800000u); // D=8, A/B=1.
        }
      }
    }
  }
}

TEST(InstrumentorCallableCapability,
     Fp32WmmaInteriorCallbacksKeepAdmissionGuardsAndPublishNothing) {
  constexpr IsaFamily arch = IsaFamily::Cdna5;
  constexpr uint32_t machine = EF_AMDGPU_MACH_AMDGCN_GFX1250;
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("fp32_interior", {build_s_setpc_b64(30, arch).value()}, machine);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const uint8_t reuse : {0, 1, 2, 3}) {
    SCOPED_TRACE(reuse);
    const Fp32BoundaryFixture fixture = fp32_boundary_fixture(reuse);
    const std::vector<uint8_t> image = test::with_resource_metadata(
        make_kernarg_kernel_elf(fixture.words, 0, machine, kTestKernargSize, true, 3, 0, 3),
        {{"test_kernel", kTestKernargSize, 32, 64, 0}});
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    const Section &text = *object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(image, text.sectionOffset(), text.size());
    ASSERT_EQ(kernels.size(), 1u);
    for (const bool explicit_entry : {false, true}) {
      for (const InstrumentationKind kind :
           {InstrumentationKind::BeforeInst, InstrumentationKind::AfterInst}) {
        for (const uint64_t anchor : {fixture.first_wmma_offset, fixture.interior_offset}) {
          SCOPED_TRACE(explicit_entry);
          SCOPED_TRACE(static_cast<unsigned>(kind));
          SCOPED_TRACE(anchor);
          Instrumentor instrumentor(object, arch,
                                    callable_capability_options(kernels.front(), explicit_entry));
          instrumentor.add_point({.kind = InstrumentationKind::KernelEntry,
                                  .probe_obj = &probe,
                                  .probe_symbol = "fp32_interior",
                                  .probe_args = {}});
          instrumentor.add_point({.anchor_offset = anchor,
                                  .kind = kind,
                                  .probe_obj = &probe,
                                  .probe_symbol = "fp32_interior",
                                  .probe_args = {}});
          // Direct AfterInst still fails in the existing anchor validator,
          // before the object-wide typed callable-capability qualification.
          const bool direct_after =
              kind == InstrumentationKind::AfterInst && anchor == fixture.first_wmma_offset;
          const std::string_view diagnostic = direct_after
                                                  ? "AfterInst requires proven VALU spacing for "
                                                    "CDNA5 matrix or transcendental anchors"
                                                  : "CDNA5 FP32 WMMA callable preservation "
                                                    "requires kernel boundary instrumentation";
          const std::optional<CallableCapabilityError> capability =
              direct_after ? std::nullopt
                           : std::optional{CallableCapabilityError::UnsupportedSpacing};
          const Instrumentor::ValidationResult validation = instrumentor.validate_points();
          ASSERT_EQ(validation.errors.size(), 1u);
          EXPECT_EQ(validation.callable_capability_error, capability);
          EXPECT_NE(validation.errors.front().find(diagnostic), std::string::npos);
          EXPECT_TRUE(validation.sites.empty());
          const InstrumentedCodeObject result = instrumentor.patch();
          ASSERT_EQ(result.errors.size(), 1u);
          EXPECT_EQ(result.callable_capability_error, capability);
          EXPECT_NE(result.errors.front().find(diagnostic), std::string::npos);
          EXPECT_TRUE(result.elf_bytes.empty());
          EXPECT_TRUE(result.sites.empty());
          EXPECT_TRUE(result.entries.empty());
        }
      }
    }
  }
}

TEST(InstrumentorCallableCapability, KnownProducerControlsRetainSuccessfulAdmission) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const std::array<uint32_t, 2> dense =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32F16Vop3p,
                         {.vdst = 8, .src0 = 272, .src1 = 280, .src2 = 264, .opsel_hi = 3});
  const uint32_t nop = build_s_nop(0, kArch).value();
  const std::array<std::array<uint32_t, 2>, 2> producers = {dense, std::array{nop, nop}};
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "capability", {build_s_setpc_b64(30, kArch).value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const std::array<uint32_t, 2> &producer : producers) {
    const std::vector<uint8_t> image = callable_capability_kernel(producer);
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    const Section &text = *object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(image, text.sectionOffset(), text.size());
    ASSERT_EQ(kernels.size(), 1u);
    for (const bool explicit_entry : {false, true}) {
      for (const bool validate_only : {false, true}) {
        SCOPED_TRACE(producer.front());
        SCOPED_TRACE(explicit_entry);
        SCOPED_TRACE(validate_only);
        Instrumentor instrumentor(object, kArch,
                                  callable_capability_options(kernels.front(), explicit_entry));
        instrumentor.add_point({.anchor_offset = 28,
                                .kind = InstrumentationKind::KernelExit,
                                .probe_obj = &probe,
                                .probe_symbol = "capability",
                                .probe_args = {}});
        if (validate_only) {
          const Instrumentor::ValidationResult result = instrumentor.validate_points();
          ASSERT_TRUE(result.errors.empty()) << result.errors.front();
          EXPECT_FALSE(result.callable_capability_error);
          EXPECT_EQ(result.sites.size(), 1u);
        } else {
          const InstrumentedCodeObject result = instrumentor.patch();
          ASSERT_TRUE(result.errors.empty()) << result.errors.front();
          EXPECT_FALSE(result.callable_capability_error);
          EXPECT_FALSE(result.elf_bytes.empty());
          EXPECT_EQ(result.sites.size(), 1u);
        }
      }
    }
  }
}

TEST(InstrumentorCallableCapability, ProducerAndSpacingFailuresRemainTypedAcrossEntryPaths) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  struct Case {
    std::array<uint32_t, 2> words;
    CallableCapabilityError error;
    std::string_view diagnostic;
  };
  const std::array cases = {
      Case{.words = cdna5::build_vop3p(
               cdna5::kVWmmaF3216x16x32Bf16Vop3p,
               {.vdst = 8, .src0 = 272, .src1 = 280, .src2 = 264, .opsel_hi = 3}),
           .error = CallableCapabilityError::UnsupportedProducer,
           .diagnostic = "unknown matrix producer"},
      Case{.words = cdna5::build_vop3(cdna5::kVPermPk16B4U4Vop3,
                                      {.vdst = 8, .src0 = 256, .src1 = 258, .src2 = 260}),
           .error = CallableCapabilityError::UnsupportedSpacing,
           .diagnostic = "packed permute adjacency"},
  };
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "capability", {build_s_setpc_b64(30, kArch).value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const Case &test_case : cases) {
    const std::vector<uint8_t> image = callable_capability_kernel(test_case.words);
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    const Section &text = *object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(image, text.sectionOffset(), text.size());
    ASSERT_EQ(kernels.size(), 1u);
    for (const bool explicit_entry : {false, true}) {
      for (const bool validate_only : {false, true}) {
        SCOPED_TRACE(test_case.diagnostic);
        SCOPED_TRACE(explicit_entry);
        SCOPED_TRACE(validate_only);
        Instrumentor instrumentor(object, kArch,
                                  callable_capability_options(kernels.front(), explicit_entry));
        instrumentor.add_point({.anchor_offset = 28,
                                .kind = InstrumentationKind::KernelExit,
                                .probe_obj = &probe,
                                .probe_symbol = "capability",
                                .probe_args = {}});
        if (validate_only) {
          const Instrumentor::ValidationResult result = instrumentor.validate_points();
          ASSERT_EQ(result.errors.size(), 1u);
          EXPECT_EQ(result.callable_capability_error, test_case.error);
          EXPECT_NE(result.errors.front().find(test_case.diagnostic), std::string::npos);
          EXPECT_TRUE(result.sites.empty());
        } else {
          const InstrumentedCodeObject result = instrumentor.patch();
          ASSERT_EQ(result.errors.size(), 1u);
          EXPECT_EQ(result.callable_capability_error, test_case.error);
          EXPECT_NE(result.errors.front().find(test_case.diagnostic), std::string::npos);
          EXPECT_TRUE(result.elf_bytes.empty());
          EXPECT_TRUE(result.sites.empty());
          EXPECT_TRUE(result.entries.empty());
        }
      }
    }
  }
}

TEST(InstrumentorCallableCapability, MixedInvalidProbeOrAbiFailuresStayFatalInEitherPointOrder) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const std::array<uint32_t, 2> producer =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32Bf16Vop3p,
                         {.vdst = 8, .src0 = 272, .src1 = 280, .src2 = 264, .opsel_hi = 3});
  const std::vector<uint8_t> image = callable_capability_kernel(producer);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, text.sectionOffset(), text.size());
  ASSERT_EQ(kernels.size(), 1u);
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "capability", {build_s_setpc_b64(30, kArch).value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const std::vector<uint8_t> invalid_body = make_amdgpu_probe_elf(
      "invalid",
      {build_v_mov_b32_src(1, 256 + 7, kArch).value(), build_s_setpc_b64(30, kArch).value()},
      EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  const AmdGpuCodeObject invalid_probe(invalid_body.data(), invalid_body.size());
  for (const bool explicit_entry : {false, true}) {
    for (const bool invalid_abi : {false, true}) {
      for (const bool reverse : {false, true}) {
        for (const bool validate_only : {false, true}) {
          SCOPED_TRACE(explicit_entry);
          SCOPED_TRACE(invalid_abi);
          SCOPED_TRACE(reverse);
          SCOPED_TRACE(validate_only);
          Instrumentor instrumentor(object, kArch,
                                    callable_capability_options(kernels.front(), explicit_entry));
          InstrumentationPoint invalid = {.anchor_offset = 0,
                                          .kind = InstrumentationKind::KernelEntry,
                                          .probe_obj = &invalid_probe,
                                          .probe_symbol = "invalid",
                                          .probe_args = {}};
          if (invalid_abi)
            invalid.probe_args.assign(kMaxProbeArgVgprs + 1, probe_arg_imm(0));
          const InstrumentationPoint capability = {.anchor_offset = 28,
                                                   .kind = InstrumentationKind::KernelExit,
                                                   .probe_obj = &probe,
                                                   .probe_symbol = "capability",
                                                   .probe_args = {}};
          if (reverse) {
            instrumentor.add_point(capability);
            instrumentor.add_point(invalid);
          } else {
            instrumentor.add_point(invalid);
            instrumentor.add_point(capability);
          }
          const std::string_view fatal = invalid_abi ? "the limit is" : "reads v7 before defining";
          if (validate_only) {
            const Instrumentor::ValidationResult result = instrumentor.validate_points();
            ASSERT_EQ(result.errors.size(), 2u);
            EXPECT_FALSE(result.callable_capability_error);
            EXPECT_TRUE(result.sites.empty());
            EXPECT_TRUE(std::ranges::any_of(result.errors, [&](const std::string &error) {
              return error.find(fatal) != std::string::npos;
            }));
            EXPECT_TRUE(std::ranges::any_of(result.errors, [](const std::string &error) {
              return error.find("unknown matrix producer") != std::string::npos;
            }));
          } else {
            const InstrumentedCodeObject result = instrumentor.patch();
            ASSERT_EQ(result.errors.size(), 2u);
            EXPECT_FALSE(result.callable_capability_error);
            EXPECT_FALSE(result.trampoline_error);
            EXPECT_TRUE(result.elf_bytes.empty());
            EXPECT_TRUE(result.sites.empty());
            EXPECT_TRUE(result.entries.empty());
            EXPECT_TRUE(std::ranges::any_of(result.errors, [&](const std::string &error) {
              return error.find(fatal) != std::string::npos;
            }));
            EXPECT_TRUE(std::ranges::any_of(result.errors, [](const std::string &error) {
              return error.find("unknown matrix producer") != std::string::npos;
            }));
          }
        }
      }
    }
  }
}

TEST(InstrumentorCallableCapability, InvalidCallbackAtCapabilitySiteRemainsFatal) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const std::array<uint32_t, 2> producer =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32Bf16Vop3p,
                         {.vdst = 8, .src0 = 272, .src1 = 280, .src2 = 264, .opsel_hi = 3});
  const std::array<uint32_t, 2> callback_producer =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32F16Vop3p,
                         {.vdst = 8, .src0 = 272, .src1 = 280, .src2 = 264, .opsel_hi = 3});
  const std::vector<uint8_t> image = callable_capability_kernel(producer);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, text.sectionOffset(), text.size());
  ASSERT_EQ(kernels.size(), 1u);
  const uint32_t ret = build_s_setpc_b64(30, kArch).value();
  enum class InvalidCallback { LiveIn, ArgumentLimit, Producer };
  struct Case {
    InvalidCallback kind;
    std::vector<uint32_t> body;
    std::string_view diagnostic;
  };
  const std::array cases = {
      Case{.kind = InvalidCallback::LiveIn,
           .body = {build_v_mov_b32_src(1, 256 + 7, kArch).value(), ret},
           .diagnostic = "reads v7 before defining"},
      Case{.kind = InvalidCallback::ArgumentLimit, .body = {ret}, .diagnostic = "the limit is"},
      Case{.kind = InvalidCallback::Producer,
           .body = {callback_producer[0], callback_producer[1], ret},
           .diagnostic = "completion"},
  };
  for (const Case &test_case : cases) {
    const std::vector<uint8_t> body =
        make_amdgpu_probe_elf("invalid", test_case.body, EF_AMDGPU_MACH_AMDGCN_GFX1250);
    const AmdGpuCodeObject probe(body.data(), body.size());
    for (const bool explicit_entry : {false, true}) {
      for (const bool validate_only : {false, true}) {
        SCOPED_TRACE(test_case.diagnostic);
        SCOPED_TRACE(explicit_entry);
        SCOPED_TRACE(validate_only);
        Instrumentor instrumentor(object, kArch,
                                  callable_capability_options(kernels.front(), explicit_entry));
        InstrumentationPoint point = {.anchor_offset = 28,
                                      .kind = InstrumentationKind::KernelExit,
                                      .probe_obj = &probe,
                                      .probe_symbol = "invalid",
                                      .probe_args = {}};
        if (test_case.kind == InvalidCallback::ArgumentLimit)
          point.probe_args.assign(kMaxProbeArgVgprs + 1, probe_arg_imm(0));
        instrumentor.add_point(point);
        if (validate_only) {
          const Instrumentor::ValidationResult result = instrumentor.validate_points();
          ASSERT_EQ(result.errors.size(), 1u);
          EXPECT_FALSE(result.callable_capability_error);
          EXPECT_NE(result.errors.front().find(test_case.diagnostic), std::string::npos)
              << result.errors.front();
          EXPECT_TRUE(result.sites.empty());
        } else {
          const InstrumentedCodeObject result = instrumentor.patch();
          ASSERT_EQ(result.errors.size(), 1u);
          EXPECT_FALSE(result.callable_capability_error);
          EXPECT_NE(result.errors.front().find(test_case.diagnostic), std::string::npos)
              << result.errors.front();
          EXPECT_FALSE(result.trampoline_error);
          EXPECT_TRUE(result.elf_bytes.empty());
          EXPECT_TRUE(result.sites.empty());
          EXPECT_TRUE(result.entries.empty());
        }
      }
    }
  }
}

TEST(InstrumentorProbePatch, AfterInstRejectsCdna5AnchorsAndPendingValuDependencies) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const std::array<uint32_t, 2> dense =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32F16Vop3p,
                         {.vdst = 8, .src0 = 272, .src1 = 280, .src2 = 264, .opsel_hi = 3});
  const std::array<uint32_t, 2> sparse = cdna5::build_vop3p(
      cdna5::kVSwmmacF3216x16x64F16Vop3p, {.vdst = 8, .src0 = 272, .src1 = 280, .src2 = 288});
  const std::array<uint32_t, 2> exp_e64 =
      cdna5::build_vop3(cdna5::kVExpF32Vop3, {.vdst = 8, .src0 = 265});
  struct Family {
    std::vector<uint32_t> words;
    std::string_view mnemonic;
    bool matrix = false;
    uint32_t flags = EF_AMDGPU_MACH_AMDGCN_GFX1250;
  };
  const std::array<Family, 5> families = {{
      {.words = {dense[0], dense[1]}, .mnemonic = "v_wmma_f32_16x16x32_f16", .matrix = true},
      {.words = {sparse[0], sparse[1]},
       .mnemonic = "v_swmmac_f32_16x16x64_f16",
       .matrix = true,
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX1251},
      {.words = {cdna5::build_vop1(cdna5::kVExpF32Vop1, {.src0 = 265, .vdst = 8})[0]},
       .mnemonic = "v_exp_f32_e32"},
      {.words = {exp_e64[0], exp_e64[1]},
       .mnemonic = "v_exp_f32",
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX1251},
      {.words = {cdna5::build_vop1(cdna5::kVRcpF64Vop1, {.src0 = 266, .vdst = 8})[0]},
       .mnemonic = "v_rcp_f64_e32"},
  }};
  const util::FailureOr<uint32_t> read_argument = build_v_mov_b32_src(1, 256, kArch);
  ASSERT_TRUE(read_argument.succeeded());
  for (size_t family = 0; family < families.size(); ++family) {
    const Family &test_case = families[family];
    SCOPED_TRACE(test_case.mnemonic);
    const std::unique_ptr<Decoder> decoder = Decoder::create(kArch);
    ASSERT_NE(decoder, nullptr);
    const std::unique_ptr<Instruction> anchor(decode_valid(*decoder, test_case.words.data()));
    ASSERT_NE(anchor, nullptr);
    ASSERT_EQ(anchor->mnemonic(), test_case.mnemonic);
    ASSERT_FALSE(anchor->is_mfma());
    ASSERT_EQ((anchor->flags() & MATRIX_REGISTER_ACCESSES) != 0, test_case.matrix);
    ASSERT_EQ(anchor->is_transcendental(), !test_case.matrix);
    for (const InstrumentationKind kind :
         {InstrumentationKind::AfterInst, InstrumentationKind::BeforeInst}) {
      if (kind == InstrumentationKind::BeforeInst && family > 1) {
        continue;
      }
      SCOPED_TRACE(static_cast<int>(kind));
      expect_hazard_patch(kArch, test_case.flags, test_case.words,
                          {.kind = kind, .probe_symbol = {}, .probe_args = {probe_arg_vgpr(8)}},
                          kind == InstrumentationKind::BeforeInst, "VALU spacing",
                          {read_argument.value()});
    }
  }
  const uint32_t nop = cdna5::build_sopp(cdna5::kSNopSopp)[0];
  const uint32_t end = cdna5::build_sopp(cdna5::kSEndpgmSopp)[0];
  const uint32_t exp = cdna5::build_vop1(cdna5::kVExpF32Vop1, {.src0 = 256, .vdst = 8})[0];
  const uint32_t vector_nop = cdna5::build_vop1(cdna5::kVNopVop1)[0];
  const uint32_t consume = cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 264, .vdst = 10})[0];
  const util::FailureOr<uint32_t> scalar = build_s_mov_b32(4, scalar_positive_inline_u32(7), kArch);
  ASSERT_TRUE(scalar.succeeded());
  struct Site {
    std::string_view name;
    std::vector<uint32_t> words;
    uint64_t offset = 0;
    std::vector<ProbeArgValue> args = {};
    uint32_t flags = EF_AMDGPU_MACH_AMDGCN_GFX1250;
  };
  const std::array<Site, 5> sites = {{
      {.name = "pending source overwritten by constant argument",
       .words = {exp, scalar.value(), vector_nop, consume},
       .offset = 4,
       .args = {probe_arg_imm(1)}},
      {.name = "pending result after scalar nop",
       .words = {exp, nop, vector_nop, consume},
       .offset = 4,
       .args = {probe_arg_vgpr(8)},
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX1251},
      {.name = "pending matrix after scalar nop",
       .words = {dense[0], dense[1], nop, consume},
       .offset = 8},
      {.name = "later producer excluded by object-wide profile",
       .words = {nop, exp, vector_nop},
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX1251},
      {.name = "unreachable producer excluded by object-wide profile", .words = {nop, end, exp}},
  }};
  for (const Site &test_case : sites) {
    SCOPED_TRACE(test_case.name);
    expect_hazard_patch(kArch, test_case.flags, test_case.words,
                        {.anchor_offset = test_case.offset,
                         .kind = InstrumentationKind::AfterInst,
                         .probe_symbol = {},
                         .probe_args = test_case.args},
                        false, "VALU spacing");
  }
}

TEST(InstrumentorProbePatch, AfterInstRejectsCdna5PermuteFamilies) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  struct Family {
    uint16_t opcode;
    std::string_view mnemonic;
  };
  const std::array<Family, 3> families = {{
      {.opcode = cdna5::kVPermPk16B4U4Vop3, .mnemonic = "v_perm_pk16_b4_u4"},
      {.opcode = cdna5::kVPermPk16B6U4Vop3, .mnemonic = "v_perm_pk16_b6_u4"},
      {.opcode = cdna5::kVPermPk16B8U4Vop3, .mnemonic = "v_perm_pk16_b8_u4"},
  }};
  const util::FailureOr<uint32_t> follower = build_v_mov_b32_src(12, 264, kArch);
  ASSERT_TRUE(follower.succeeded());
  for (const Family &family : families) {
    SCOPED_TRACE(family.mnemonic);
    const std::array<uint32_t, 2> permute =
        cdna5::build_vop3(family.opcode, {.vdst = 8, .src0 = 256, .src1 = 258, .src2 = 260});
    const std::unique_ptr<Decoder> decoder = Decoder::create(kArch);
    ASSERT_NE(decoder, nullptr);
    const std::unique_ptr<Instruction> decoded(decode_valid(*decoder, permute.data()));
    ASSERT_NE(decoded, nullptr);
    ASSERT_EQ(decoded->mnemonic(), family.mnemonic);
    ASSERT_EQ(decoded->size(), 8);
    ASSERT_FALSE(decoded->is_transcendental());
    ASSERT_EQ(decoded->flags() & MATRIX_REGISTER_ACCESSES, 0u);
    expect_hazard_patch(
        kArch, EF_AMDGPU_MACH_AMDGCN_GFX1250, {permute[0], permute[1], follower.value()},
        {.kind = InstrumentationKind::AfterInst, .probe_symbol = {}, .probe_args = {}}, false,
        "adjacency");
  }
}

TEST(InstrumentorProbePatch, AfterInstRejectsCdna5PermuteAdjacencyAtEitherAnchor) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const std::array<uint32_t, 2> permute = cdna5::build_vop3(
      cdna5::kVPermPk16B4U4Vop3, {.vdst = 8, .src0 = 256, .src1 = 258, .src2 = 260});
  const std::array<uint32_t, 2> ordinary_permute =
      cdna5::build_vop3(cdna5::kVPermB32Vop3, {.vdst = 8, .src0 = 256, .src1 = 258, .src2 = 260});
  const util::FailureOr<uint32_t> follower = build_v_mov_b32_src(12, 264, kArch);
  ASSERT_TRUE(follower.succeeded());
  for (const uint32_t flags : {EF_AMDGPU_MACH_AMDGCN_GFX1250, EF_AMDGPU_MACH_AMDGCN_GFX1251}) {
    SCOPED_TRACE(flags);
    // Relocating the permute puts the scalar drain next; patching its safe
    // follower instead leaves the permute followed by the injected s_branch.
    for (const uint64_t offset : {0u, 8u}) {
      SCOPED_TRACE(offset);
      expect_hazard_patch(kArch, flags, {permute[0], permute[1], follower.value()},
                          {.anchor_offset = offset,
                           .kind = InstrumentationKind::AfterInst,
                           .probe_symbol = {},
                           .probe_args = {}},
                          false, "adjacency");
    }
    expect_hazard_patch(kArch, flags, {ordinary_permute[0], ordinary_permute[1], follower.value()},
                        {.anchor_offset = 8,
                         .kind = InstrumentationKind::AfterInst,
                         .probe_symbol = {},
                         .probe_args = {}},
                        true, {});
  }
}

TEST(InstrumentorProbePatch, AfterInstRejectsPendingScaledWmmaDependenciesAtScalarSites) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const uint32_t nop = cdna5::build_sopp(cdna5::kSNopSopp)[0];
  const uint32_t vector_nop = cdna5::build_vop1(cdna5::kVNopVop1)[0];
  const uint32_t consume = cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 272, .vdst = 60})[0];
  struct Case {
    uint16_t opcode;
    uint8_t format;
    std::string_view shape;
  };
  const std::array<Case, 4> cases = {{
      {.opcode = cdna5::kVWmmaF3216x16x128F8f6f4Vop3p, .format = 0, .shape = "16x16x128_f8f6f4"},
      {.opcode = cdna5::kVWmmaF3216x16x128F8f6f4Vop3p, .format = 2, .shape = "16x16x128_f8f6f4"},
      {.opcode = cdna5::kVWmmaF3216x16x128F8f6f4Vop3p, .format = 4, .shape = "16x16x128_f8f6f4"},
      {.opcode = cdna5::kVWmmaF3232x16x128F4Vop3p, .format = 4, .shape = "32x16x128_f4"},
  }};
  for (const bool scale16 : {false, true}) {
    const std::array<uint32_t, 2> prefix =
        cdna5::build_vop3p(scale16 ? 0x3a : 0x35, {.src0 = 128, .src1 = 128, .src2 = 128});
    for (const Case &test_case : cases) {
      SCOPED_TRACE(scale16);
      SCOPED_TRACE(test_case.format);
      SCOPED_TRACE(test_case.shape);
      std::array<uint32_t, 2> matrix = cdna5::build_vop3p(
          test_case.opcode, {.vdst = 16,
                             .opsel = test_case.format,
                             .src0 = 256,
                             .src1 = 288,
                             .src2 = 128,
                             .opsel_hi = static_cast<uint8_t>(test_case.format & 3)});
      matrix[0] |= static_cast<uint32_t>(test_case.format >> 2) << 14;
      const std::array<uint32_t, 4> pair = {prefix[0], prefix[1], matrix[0], matrix[1]};
      const std::unique_ptr<Decoder> decoder = Decoder::create(kArch);
      ASSERT_NE(decoder, nullptr);
      const DecodeResult decoded = decoder->decode_window(pair, 0);
      ASSERT_TRUE(decoded.succeeded());
      ASSERT_EQ(decoded.value()->size(), 16);
      ASSERT_EQ(decoded.value()->mnemonic(),
                std::string(scale16 ? "v_wmma_scale16_f32_" : "v_wmma_scale_f32_") +
                    std::string(test_case.shape));
      std::vector<uint32_t> guest(pair.begin(), pair.end());
      guest.push_back(nop);
      guest.insert(guest.end(), 16, vector_nop);
      guest.push_back(consume);
      expect_hazard_patch(
          kArch, scale16 ? EF_AMDGPU_MACH_AMDGCN_GFX1251 : EF_AMDGPU_MACH_AMDGCN_GFX1250, guest,
          {.anchor_offset = 16,
           .kind = InstrumentationKind::AfterInst,
           .probe_symbol = {},
           .probe_args = {test_case.format == 2 ? probe_arg_vgpr(16) : probe_arg_imm(1)}},
          false, "VALU spacing");
    }
  }
}

TEST(InstrumentorProbePatch, Gfx1100TransResultsAreDrainedBeforeCallableReads) {
  // LLVM llvm-mc -mcpu=gfx1100 -show-encoding accepts this numeric wait as
  // [0xff, 0x0f, 0x88, 0xbf]. The guest's wait deliberately remains beyond the
  // callback, so it cannot establish readiness for the envelope's earlier read.
  constexpr uint32_t kGfx1100VdstWait = 0xbf880fffu;
  struct Target {
    rocjitsu::IsaFamily arch;
    uint32_t flags;
    uint32_t sqrt;
  };
  const std::array<Target, 2> targets = {{
      {.arch = rocjitsu::IsaFamily::Rdna3,
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX1100,
       .sqrt = rdna3::build_vop1(rdna3::kVSqrtF32Vop1, {.src0 = 265, .vdst = 8})[0]},
      {.arch = rocjitsu::IsaFamily::Rdna4,
       .flags = EF_AMDGPU_MACH_AMDGCN_GFX1200,
       .sqrt = rdna4::build_vop1(rdna4::kVSqrtF32Vop1, {.src0 = 265, .vdst = 8})[0]},
  }};
  struct Placement {
    InstrumentationKind kind;
    uint64_t offset;
    bool constant_argument = false;
  };
  const std::array<Placement, 5> placements = {{
      {.kind = InstrumentationKind::AfterInst, .offset = 0},
      {.kind = InstrumentationKind::AfterInst, .offset = 4},
      {.kind = InstrumentationKind::BeforeInst, .offset = 4},
      {.kind = InstrumentationKind::KernelExit, .offset = 8},
      {.kind = InstrumentationKind::AfterInst, .offset = 4, .constant_argument = true},
  }};
  for (const Target &target : targets) {
    SCOPED_TRACE(target.flags);
    const util::FailureOr<uint32_t> nop = build_s_nop(0, target.arch);
    const util::FailureOr<uint32_t> end = build_s_endpgm(target.arch);
    const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, target.arch);
    const util::FailureOr<uint32_t> consume = build_v_mov_b32_src(10, 264, target.arch);
    const util::FailureOr<uint32_t> read_argument = build_v_mov_b32_src(1, 256, target.arch);
    const util::FailureOr<uint32_t> clobber = build_v_mov_b32_src(8, 128, target.arch);
    ASSERT_TRUE(nop.succeeded() && end.succeeded() && ret.succeeded() && consume.succeeded() &&
                read_argument.succeeded() && clobber.succeeded());
    for (const Placement &placement : placements) {
      SCOPED_TRACE(static_cast<int>(placement.kind));
      SCOPED_TRACE(placement.offset);
      std::vector<uint32_t> guest = {target.sqrt, nop.value()};
      if (placement.kind != InstrumentationKind::KernelExit) {
        // RDNA4's different dependency machinery is an unaffected control.
        guest.push_back(target.arch == rocjitsu::IsaFamily::Rdna3 ? kGfx1100VdstWait : nop.value());
        guest.push_back(consume.value());
      }
      guest.push_back(end.value());
      const std::vector<uint8_t> image =
          test::with_resource_metadata(make_amdgpu_kernel_elf(guest, 64, 3, target.flags, 3, 0,
                                                              false, false, false, false, true),
                                       {{"test_kernel", 0, 32, 32, 0}});
      const AmdGpuCodeObject object(image.data(), image.size());
      ASSERT_TRUE(object.is_valid());
      const bool constant_argument = placement.constant_argument;
      SCOPED_TRACE(constant_argument);
      std::vector<uint32_t> probe_words;
      if (constant_argument) {
        probe_words.push_back(clobber.value());
      }
      probe_words.push_back(read_argument.value());
      probe_words.push_back(ret.value());
      const std::vector<uint8_t> body =
          make_amdgpu_probe_elf("trans_result", probe_words, target.flags);
      const AmdGpuCodeObject probe(body.data(), body.size());
      InstrumentationOptions options;
      if (constant_argument) {
        // RDNA3 has no scratch spill emitter. Request the established
        // register-growth path so preserving v8 itself reads the pending
        // result before the constant argument is materialized.
        options.register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 32};
      }
      Instrumentor instrumentor(object, target.arch, options);
      instrumentor.add_point(
          {.anchor_offset = placement.offset,
           .kind = placement.kind,
           .probe_obj = &probe,
           .probe_symbol = "trans_result",
           .probe_args = {constant_argument ? probe_arg_imm(1) : probe_arg_vgpr(8)}});
      const InstrumentedCodeObject result = instrumentor.patch();
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      ASSERT_EQ(result.sites.size(), 1u);
      const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
      ASSERT_TRUE(patched.is_valid());
      const std::vector<uint32_t> words = section_words(patched, ".text");
      const InstrumentedSite &site = result.sites.front();
      const size_t begin = site.instrumentation_offset / sizeof(uint32_t);
      const size_t size = site.instrumentation_size / sizeof(uint32_t);
      ASSERT_LE(begin, words.size());
      ASSERT_LE(size, words.size() - begin);
      const std::span<const uint32_t> envelope =
          std::span<const uint32_t>(words).subspan(begin, size);
      const util::FailureOr<uint32_t> first_read =
          build_v_mov_b32_src(constant_argument ? 32 : 0, 264, target.arch);
      ASSERT_TRUE(first_read.succeeded());
      const std::span<const uint32_t>::iterator read =
          std::ranges::find(envelope, first_read.value());
      ASSERT_NE(read, envelope.end())
          << "missing " << (constant_argument ? "v8 preservation copy" : "v8 argument copy");
      if (target.arch == rocjitsu::IsaFamily::Rdna3) {
        EXPECT_NE(std::find(envelope.begin(), read, kGfx1100VdstWait), read)
            << "pending TRANS result is read before a va_vdst(0) wait";
      } else {
        EXPECT_EQ(std::ranges::count(envelope, kGfx1100VdstWait), 0);
      }
      if (constant_argument) {
        // The backup occupies v32; Wave32 allocates in groups of eight, so
        // the returned count, descriptor, and metadata must all report 40.
        EXPECT_EQ(result.resources.vgprs, 40u);
        EXPECT_EQ(patched_private_segment_size(patched), 64u);
        ASSERT_EQ(patched.text_sections().size(), 1u);
        const Section &text = *patched.text_sections().front();
        const std::vector<KernelDescriptorInfo> kernels =
            scan_kernel_descriptors(result.elf_bytes, text.sectionOffset(), text.size());
        ASSERT_EQ(kernels.size(), 1u);
        EXPECT_EQ(RJ_AMDHSA_BITS_GET(kernels.front().descriptor.compute_pgm_rsrc1,
                                     amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT),
                  4u);
        const FailureOr<amdhsa::MetadataDocument> metadata =
            amdhsa::MetadataDocument::parse(result.elf_bytes);
        ASSERT_TRUE(metadata.succeeded());
        const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
        ASSERT_NE(entries, nullptr);
        ASSERT_EQ(entries->array.size(), 1u);
        EXPECT_EQ(entries->array.front().integer_field(".vgpr_count"), 40u);
      }
    }
  }
}

TEST(InstrumentorProbePatch, AfterInstValuSpacingGuardPreservesUnaffectedAdmission) {
  struct Case {
    uint32_t flags;
    rocjitsu::IsaFamily arch;
    uint32_t anchor;
  };
  const std::array<Case, 3> cases = {{
      {.flags = EF_AMDGPU_MACH_AMDGCN_GFX1250,
       .arch = rocjitsu::IsaFamily::Cdna5,
       .anchor = cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 265, .vdst = 8})[0]},
      {.flags = EF_AMDGPU_MACH_AMDGCN_GFX1251,
       .arch = rocjitsu::IsaFamily::Cdna5,
       .anchor = cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 265, .vdst = 8})[0]},
      {.flags = EF_AMDGPU_MACH_AMDGCN_GFX1200,
       .arch = rocjitsu::IsaFamily::Rdna4,
       .anchor = rdna4::build_vop1(rdna4::kVExpF32Vop1, {.src0 = 265, .vdst = 8})[0]},
  }};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.flags);
    const util::FailureOr<uint32_t> read_argument = build_v_mov_b32_src(1, 256, test_case.arch);
    ASSERT_TRUE(read_argument.succeeded());
    expect_hazard_patch(test_case.arch, test_case.flags, {test_case.anchor},
                        {.kind = InstrumentationKind::AfterInst,
                         .probe_symbol = {},
                         .probe_args = {probe_arg_vgpr(8)}},
                        true, {}, {read_argument.value()});
  }
}

TEST(InstrumentorProbePatch, StorageProofIncludesJoinsBackedgesAndUnprovenCalls) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  constexpr uint32_t kNop = rdna4::build_sopp(rdna4::kSNopSopp)[0];
  constexpr uint32_t kEnd = rdna4::build_sopp(rdna4::kSEndpgmSopp)[0];
  constexpr uint32_t kRelease = rdna4::build_sopp(rdna4::kSSendmsgSopp, {.simm16 = 3})[0];
  constexpr util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  static_assert(ret.succeeded());
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "storage", {test::make_mov_vgpr_inline(3, 5), ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1200);
  const AmdGpuCodeObject probe(body.data(), body.size());
  struct Case {
    std::vector<uint32_t> words;
    uint64_t anchor_offset;
    bool admitted;
  };
  const std::vector<Case> cases = {
      {.words = {rdna4::build_sopp(rdna4::kSCbranchScc1Sopp, {.simm16 = 1})[0], kRelease, kNop,
                 kEnd},
       .anchor_offset = 8,
       .admitted = false},
      {.words = {kNop, kRelease, rdna4::build_sopp(rdna4::kSCbranchScc1Sopp, {.simm16 = 0xfffd})[0],
                 kEnd},
       .anchor_offset = 0,
       .admitted = false},
      {.words = {rdna4::build_sopp(rdna4::kSBranchSopp, {.simm16 = 1})[0], kRelease, kNop, kEnd},
       .anchor_offset = 8,
       .admitted = true},
      {.words = {kRelease, rdna4::build_sop1(rdna4::kSAllocVgprSop1, {.ssrc0 = 132})[0], kNop,
                 kEnd},
       .anchor_offset = 8,
       .admitted = false},
  };
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.anchor_offset);
    const std::vector<uint8_t> image =
        make_amdgpu_kernel_elf(test_case.words, 64, 3, EF_AMDGPU_MACH_AMDGCN_GFX1200, 3, 0, false,
                               false, false, false, true);
    const AmdGpuCodeObject object(image.data(), image.size());
    Instrumentor instrumentor(object, kArch);
    const InstrumentationPoint point = {.anchor_offset = test_case.anchor_offset,
                                        .kind = InstrumentationKind::AfterInst,
                                        .probe_obj = &probe,
                                        .probe_symbol = "storage",
                                        .probe_args = {}};
    instrumentor.add_point(point);
    const InstrumentedCodeObject result = instrumentor.patch();
    EXPECT_EQ(result.errors.empty(), test_case.admitted)
        << (result.errors.empty() ? "" : result.errors.front());
    EXPECT_EQ(result.elf_bytes.empty(), !test_case.admitted);
  }
  constexpr util::FailureOr<uint32_t> return_helper = build_s_setpc_b64(4, kArch);
  constexpr util::FailureOr<uint32_t> call = build_s_call_b64(4, 2, kArch);
  static_assert(return_helper.succeeded() && call.succeeded());
  for (const bool releases : {false, true}) {
    const std::vector<uint8_t> image = make_amdgpu_kernel_elf(
        {call.value(), kNop, kEnd, releases ? kRelease : kNop, return_helper.value()}, 64, 3,
        EF_AMDGPU_MACH_AMDGCN_GFX1200, 3, 0, false, false, false, false, true);
    const AmdGpuCodeObject object(image.data(), image.size());
    Instrumentor instrumentor(object, kArch);
    const InstrumentationPoint point = {.anchor_offset = 4,
                                        .kind = InstrumentationKind::AfterInst,
                                        .probe_obj = &probe,
                                        .probe_symbol = "storage",
                                        .probe_args = {}};
    instrumentor.add_point(point);
    const InstrumentedCodeObject result = instrumentor.patch();
    EXPECT_EQ(result.errors.empty(), !releases)
        << (result.errors.empty() ? "" : result.errors.front());
  }
}

TEST(InstrumentorProbePatch, StorageProofBoundsRewrittenReturnsAndRejectsUnknownTransfers) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  constexpr uint32_t kNop = rdna4::build_sopp(rdna4::kSNopSopp)[0];
  constexpr uint32_t kEnd = rdna4::build_sopp(rdna4::kSEndpgmSopp)[0];
  constexpr util::FailureOr<uint32_t> call = build_s_call_b64(4, 1, kArch);
  constexpr util::FailureOr<uint32_t> unknown_call = build_s_swappc_b64(4, 6, kArch);
  constexpr util::FailureOr<uint32_t> low = build_s_add_u32(4, 4, 255, kArch);
  constexpr util::FailureOr<uint32_t> high = build_s_addc_u32(5, 5, 193, kArch);
  constexpr util::FailureOr<uint32_t> bad_high = build_s_addc_u32(5, 5, 128, kArch);
  constexpr util::FailureOr<uint32_t> clobber = build_s_mov_b32(4, 128, kArch);
  constexpr util::FailureOr<uint32_t> ret = build_s_setpc_b64(4, kArch);
  constexpr util::FailureOr<uint32_t> probe_ret = build_s_setpc_b64(30, kArch);
  constexpr util::FailureOr<uint32_t> getpc = build_s_getpc_b64(4, kArch);
  static_assert(call.succeeded() && unknown_call.succeeded() && low.succeeded() &&
                high.succeeded() && bad_high.succeeded() && clobber.succeeded() &&
                ret.succeeded() && probe_ret.succeeded() && getpc.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("bounded_return", {probe_ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1200);
  const AmdGpuCodeObject probe(body.data(), body.size());
  struct Case {
    int32_t delta = -8;
    bool releases = false;
    bool wrong_high = false;
    bool clobbers_link = false;
    bool unknown = false;
    bool from_getpc = false;
    bool falls_off = false;
    bool admitted = false;
  };
  const std::array<Case, 9> cases = {{
      {.admitted = true},
      {.delta = -9},
      {.releases = true},
      {.wrong_high = true},
      {.clobbers_link = true},
      {.unknown = true},
      {.from_getpc = true, .admitted = true},
      {.delta = -9, .from_getpc = true},
      {.falls_off = true},
  }};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.delta);
    SCOPED_TRACE(test_case.releases);
    SCOPED_TRACE(test_case.wrong_high);
    SCOPED_TRACE(test_case.clobbers_link);
    SCOPED_TRACE(test_case.unknown);
    SCOPED_TRACE(test_case.from_getpc);
    SCOPED_TRACE(test_case.falls_off);
    std::vector<uint32_t> words = {
        test_case.releases ? rdna4::build_sopp(rdna4::kSSendmsgSopp, {.simm16 = 3})[0] : kNop,
        test_case.unknown ? unknown_call.value() : call.value(), kEnd};
    if (test_case.from_getpc) {
      words = {kNop, getpc.value()};
    }
    if (test_case.clobbers_link) {
      words.push_back(clobber.value());
    }
    words.insert(words.end(),
                 {low.value(), static_cast<uint32_t>(test_case.delta),
                  test_case.wrong_high ? bad_high.value() : high.value(), ret.value()});
    if (test_case.falls_off) {
      std::vector<uint32_t> open_text = {
          rdna4::build_sopp(rdna4::kSCbranchScc1Sopp, {.simm16 = 7})[0],
          kNop,
          call.value(),
          kEnd,
          low.value(),
          static_cast<uint32_t>(-12),
          high.value(),
          ret.value(),
          kNop};
      words.swap(open_text);
    }
    const std::vector<uint8_t> image = make_amdgpu_kernel_elf(
        words, 64, 3, EF_AMDGPU_MACH_AMDGCN_GFX1200, 3, 0, false, false, false, false, true);
    const AmdGpuCodeObject object(image.data(), image.size());
    Instrumentor instrumentor(object, kArch);
    const InstrumentationPoint point = {.anchor_offset = test_case.falls_off ? 4u : 0u,
                                        .kind = InstrumentationKind::BeforeInst,
                                        .probe_obj = &probe,
                                        .probe_symbol = "bounded_return",
                                        .probe_args = {}};
    instrumentor.add_point(point);
    const InstrumentedCodeObject result = instrumentor.patch();
    EXPECT_EQ(result.errors.empty(), test_case.admitted)
        << (result.errors.empty() ? "" : result.errors.front());
    EXPECT_EQ(result.elf_bytes.empty(), !test_case.admitted);
  }

  // A hidden return into another helper does not establish that helper's link.
  // The first conditional path skips the call that would initialize s[6:7].
  constexpr util::FailureOr<uint32_t> call_b = build_s_call_b64(6, 1, kArch);
  constexpr util::FailureOr<uint32_t> return_b = build_s_setpc_b64(6, kArch);
  static_assert(call_b.succeeded() && return_b.succeeded());
  const std::vector<uint8_t> foreign_image = make_amdgpu_kernel_elf(
      {rdna4::build_sopp(rdna4::kSCbranchScc1Sopp, {.simm16 = 1})[0], call_b.value(),
       rdna4::build_sopp(rdna4::kSBranchSopp, {.simm16 = 1})[0], return_b.value(), kNop,
       call.value(), kEnd, low.value(), static_cast<uint32_t>(-12), high.value(), ret.value()},
      64, 3, EF_AMDGPU_MACH_AMDGCN_GFX1200, 3, 0, false, false, false, false, true);
  const AmdGpuCodeObject foreign_object(foreign_image.data(), foreign_image.size());
  Instrumentor foreign_instrumentor(foreign_object, kArch);
  const InstrumentationPoint foreign_point = {.anchor_offset = 16,
                                              .kind = InstrumentationKind::BeforeInst,
                                              .probe_obj = &probe,
                                              .probe_symbol = "bounded_return",
                                              .probe_args = {}};
  foreign_instrumentor.add_point(foreign_point);
  const InstrumentedCodeObject foreign_result = foreign_instrumentor.patch();
  EXPECT_FALSE(foreign_result.errors.empty());
  EXPECT_TRUE(foreign_result.elf_bytes.empty());
}

TEST(InstrumentorProbePatch, AfterInstUsesTheConcreteTargetsModeWriteCapability) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(kArch);
  constexpr util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, kArch);
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  static_assert(endpgm.succeeded() && setpc.succeeded() && nop.succeeded());
  // This write misses MODE[19:12]. gfx1250 still changes VGPR bank selection;
  // gfx1251 preserves it. Exercise target discovery and forwarding, not just
  // validate_anchor() with a capability supplied directly by the test.
  constexpr uint16_t kModeBit25 = amdgpu::MODE_HWREG | (25u << 6);
  const std::array<uint32_t, 1> write =
      cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk, {.simm16 = kModeBit25});
  for (const uint32_t e_flags : {EF_AMDGPU_MACH_AMDGCN_GFX1250, EF_AMDGPU_MACH_AMDGCN_GFX1251}) {
    SCOPED_TRACE(e_flags);
    const std::vector<uint8_t> image =
        make_amdgpu_kernel_elf({write[0], 0, endpgm.value()}, 0, 3, e_flags);
    const std::vector<uint8_t> body = make_amdgpu_probe_elf("after_mode", {setpc.value()}, e_flags);
    const AmdGpuCodeObject object(image.data(), image.size());
    const AmdGpuCodeObject probe(body.data(), body.size());
    Instrumentor instrumentor(object, kArch);
    const InstrumentationPoint point = {.kind = InstrumentationKind::AfterInst,
                                        .probe_obj = &probe,
                                        .probe_symbol = "after_mode",
                                        .probe_args = {}};
    instrumentor.add_point(point);
    const Instrumentor::ValidationResult result = instrumentor.validate_points();
    if (e_flags == EF_AMDGPU_MACH_AMDGCN_GFX1251) {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_EQ(result.sites.size(), 1u);
    } else {
      ASSERT_EQ(result.errors.size(), 1u);
      EXPECT_NE(result.errors.front().find("bank selection"), std::string::npos);
      EXPECT_TRUE(result.sites.empty());
    }
  }
}

TEST(InstrumentorProbePatch, AfterInstUsesConcreteTargetBankStateAtALaterSite) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(kArch);
  constexpr util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, kArch);
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  static_assert(endpgm.succeeded() && setpc.succeeded() && nop.succeeded());
  constexpr uint16_t kModeBit25 = amdgpu::MODE_HWREG | (25u << 6);
  const std::array<uint32_t, 1> write =
      cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk, {.simm16 = kModeBit25});
  for (const uint32_t e_flags : {EF_AMDGPU_MACH_AMDGCN_GFX1250, EF_AMDGPU_MACH_AMDGCN_GFX1251}) {
    SCOPED_TRACE(e_flags);
    const std::vector<uint8_t> image =
        make_amdgpu_kernel_elf({write[0], 0x1000, nop.value(), endpgm.value()}, 0, 3, e_flags);
    const std::vector<uint8_t> body = make_amdgpu_probe_elf("after_mode", {setpc.value()}, e_flags);
    const AmdGpuCodeObject object(image.data(), image.size());
    const AmdGpuCodeObject probe(body.data(), body.size());
    Instrumentor instrumentor(object, kArch);
    const InstrumentationPoint point = {.anchor_offset = 8,
                                        .kind = InstrumentationKind::AfterInst,
                                        .probe_obj = &probe,
                                        .probe_symbol = "after_mode",
                                        .probe_args = {}};
    instrumentor.add_point(point);
    const Instrumentor::ValidationResult result = instrumentor.validate_points();
    if (e_flags == EF_AMDGPU_MACH_AMDGCN_GFX1251) {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_EQ(result.sites.size(), 1u);
    } else {
      ASSERT_FALSE(result.errors.empty());
      EXPECT_NE(result.errors.front().find("VGPR_MSB"), std::string::npos);
      EXPECT_TRUE(result.sites.empty());
    }
  }
}

TEST(InstrumentorProbePatch, Gfx1250RequiresProvenZeroBanksAndBankPreservingProbeBodies) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  constexpr util::FailureOr<uint32_t> setpc = build_s_setpc_b64(30, kArch);
  static_assert(setpc.succeeded());
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  static_assert(nop.succeeded());
  constexpr util::FailureOr<uint32_t> endpgm = build_s_endpgm(kArch);
  static_assert(endpgm.succeeded());
  for (const uint16_t bank : {0, 1}) {
    for (const bool probe_changes_bank : {false, true}) {
      const std::array<uint32_t, 1> select_bank =
          cdna5::build_sopp(cdna5::kSSetVgprMsbSopp, {.simm16 = bank});
      const std::vector<uint8_t> image = make_amdgpu_kernel_elf(
          {select_bank[0], nop.value(), endpgm.value()}, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX1250);
      std::vector<uint32_t> probe_words;
      if (probe_changes_bank) {
        probe_words.push_back(select_bank[0]);
      }
      probe_words.push_back(setpc.value());
      const std::vector<uint8_t> body =
          make_amdgpu_probe_elf("banked", probe_words, EF_AMDGPU_MACH_AMDGCN_GFX1250);
      const AmdGpuCodeObject object(image.data(), image.size());
      const AmdGpuCodeObject probe(body.data(), body.size());
      Instrumentor instrumentor(object, kArch);
      InstrumentationPoint point;
      point.anchor_offset = 4;
      point.probe_obj = &probe;
      point.probe_symbol = "banked";
      instrumentor.add_point(point);
      const Instrumentor::ValidationResult result = instrumentor.validate_points();
      if (bank == 0 && !probe_changes_bank) {
        ASSERT_TRUE(result.errors.empty()) << result.errors.front();
        EXPECT_EQ(result.sites.size(), 1u);
      } else {
        ASSERT_FALSE(result.errors.empty());
        EXPECT_TRUE(result.sites.empty());
        EXPECT_NE(result.errors.front().find(probe_changes_bank ? "bank state" : "VGPR_MSB"),
                  std::string::npos)
            << result.errors.front();
      }
    }
  }
}

struct RelativeSgprTarget {
  rocjitsu::IsaFamily arch;
  uint32_t machine;
  std::span<const uint16_t> opcodes;
  bool wave32;
};

constexpr std::array<uint16_t, 4> kCdna4RelativeSgprOpcodes = {
    cdna4::kSMovrelsB32Sop1, cdna4::kSMovrelsB64Sop1, cdna4::kSMovreldB32Sop1,
    cdna4::kSMovreldB64Sop1};
constexpr std::array<uint16_t, 5> kRdna4RelativeSgprOpcodes = {
    rdna4::kSMovrelsB32Sop1, rdna4::kSMovrelsB64Sop1, rdna4::kSMovreldB32Sop1,
    rdna4::kSMovreldB64Sop1, rdna4::kSMovrelsd2B32Sop1};
constexpr std::array<uint16_t, 5> kCdna5RelativeSgprOpcodes = {
    cdna5::kSMovrelsB32Sop1, cdna5::kSMovrelsB64Sop1, cdna5::kSMovreldB32Sop1,
    cdna5::kSMovreldB64Sop1, cdna5::kSMovrelsd2B32Sop1};
constexpr std::array<RelativeSgprTarget, 3> kRelativeSgprTargets = {{
    {.arch = rocjitsu::IsaFamily::Cdna4,
     .machine = EF_AMDGPU_MACH_AMDGCN_GFX950,
     .opcodes = kCdna4RelativeSgprOpcodes,
     .wave32 = false},
    {.arch = rocjitsu::IsaFamily::Rdna4,
     .machine = EF_AMDGPU_MACH_AMDGCN_GFX1200,
     .opcodes = kRdna4RelativeSgprOpcodes,
     .wave32 = true},
    {.arch = rocjitsu::IsaFamily::Cdna5,
     .machine = EF_AMDGPU_MACH_AMDGCN_GFX1250,
     .opcodes = kCdna5RelativeSgprOpcodes,
     .wave32 = true},
}};

struct RelativeSgprProbeAnchor {
  InstrumentationKind kind;
  uint64_t offset;
};

constexpr std::array<RelativeSgprProbeAnchor, 4> kRelativeSgprProbeAnchors = {{
    {.kind = InstrumentationKind::BeforeInst, .offset = 0},
    {.kind = InstrumentationKind::BeforeInst, .offset = 4},
    {.kind = InstrumentationKind::KernelEntry, .offset = 0},
    {.kind = InstrumentationKind::KernelExit, .offset = 8},
}};

TEST(Instrumentor, RejectsCallableProbesWithRelativeSgprAccess) {
  for (const RelativeSgprTarget &target : kRelativeSgprTargets) {
    const util::FailureOr<uint32_t> nop = build_s_nop(0, target.arch);
    const util::FailureOr<uint32_t> end = build_s_endpgm(target.arch);
    const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, target.arch);
    ASSERT_TRUE(nop.succeeded() && end.succeeded() && ret.succeeded());
    const std::vector<uint8_t> probe_image =
        test::make_amdgpu_probe_elf("relative_guest_probe", {ret.value()}, target.machine);
    const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
    ASSERT_TRUE(probe.is_valid());
    for (const uint16_t opcode : target.opcodes) {
      SCOPED_TRACE(::testing::Message() << "arch=" << target.arch << " opcode=" << opcode);
      const util::FailureOr<uint32_t> relative = build_sop1_encoding(target.arch, opcode, 10, 0);
      ASSERT_TRUE(relative.succeeded());
      const std::vector<uint8_t> image = test::make_amdgpu_kernel_elf(
          {nop.value(), relative.value(), end.value()}, 0, 3, target.machine, 0, 0, false, false,
          false, false, target.wave32);
      const AmdGpuCodeObject source(image.data(), image.size());
      ASSERT_TRUE(source.is_valid());
      for (const RelativeSgprProbeAnchor &point : kRelativeSgprProbeAnchors) {
        SCOPED_TRACE(::testing::Message()
                     << "kind=" << static_cast<int>(point.kind) << " offset=" << point.offset);
        Instrumentor instrumentor(source, target.arch);
        instrumentor.add_point({.anchor_offset = point.offset,
                                .kind = point.kind,
                                .probe_obj = &probe,
                                .probe_symbol = "relative_guest_probe",
                                .probe_args = {}});
        const Instrumentor::ValidationResult validation = instrumentor.validate_points();
        EXPECT_FALSE(validation.errors.empty());
        EXPECT_TRUE(validation.sites.empty());
        if (!validation.errors.empty()) {
          EXPECT_NE(validation.errors.front().find("relative SGPR access"), std::string::npos)
              << validation.errors.front();
        }
        const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
        EXPECT_FALSE(result.errors.empty());
        EXPECT_TRUE(result.elf_bytes.empty());
        EXPECT_TRUE(result.sites.empty());
        EXPECT_TRUE(result.patches.empty());
        if (!result.errors.empty()) {
          EXPECT_NE(result.errors.front().find("relative SGPR access"), std::string::npos)
              << result.errors.front();
        }
        EXPECT_EQ(std::memcmp(source.image_data(), image.data(), image.size()), 0);
      }
    }
  }
}

void expect_relative_sgpr_scope_probe_admission(const std::vector<uint8_t> &image,
                                                bool has_relative_access,
                                                std::optional<uint64_t> other_kernel_entry = {}) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const std::vector<uint8_t> original = image;
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(ret.succeeded());
  // No arguments or clobbers that could require a spill or an entry prologue.
  const std::vector<uint8_t> probe_image =
      test::make_gfx950_probe_elf("relative_scope_probe", {ret.value()});
  const AmdGpuCodeObject source(image.data(), image.size());
  const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
  ASSERT_TRUE(source.is_valid() && probe.is_valid());
  std::unique_ptr<Decoder> decoder = Decoder::create(kArch);
  ASSERT_NE(decoder, nullptr);
  auto expect_reachable_relative_access = [&](uint64_t entry, bool expected) {
    SCOPED_TRACE(entry);
    const std::array<uint64_t, 1> entries = {entry};
    auto blocks = BasicBlock::build_reachable(source, *decoder, kArch, entries);
    ASSERT_TRUE(blocks.succeeded());
    ASSERT_FALSE(blocks.value().empty());
    std::vector<BasicBlock *> scope;
    for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
      scope.push_back(block.get());
    }
    EXPECT_EQ(accesses_sgprs_indirectly_via_movrel(KernelBlockScope(scope)), expected);
  };
  ASSERT_NO_FATAL_FAILURE(expect_reachable_relative_access(0, false));
  if (other_kernel_entry) {
    ASSERT_NO_FATAL_FAILURE(
        expect_reachable_relative_access(*other_kernel_entry, has_relative_access));
  }
  Instrumentor instrumentor(source, kArch);
  instrumentor.add_point({.anchor_offset = 0,
                          .probe_obj = &probe,
                          .probe_symbol = "relative_scope_probe",
                          .probe_args = {}});
  const Instrumentor::ValidationResult validation = instrumentor.validate_points();
  const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
  if (has_relative_access) {
    EXPECT_TRUE(validation.sites.empty());
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.sites.empty());
    EXPECT_TRUE(result.patches.empty());
    ASSERT_FALSE(validation.errors.empty());
    EXPECT_NE(validation.errors.front().find("relative SGPR access"), std::string::npos)
        << validation.errors.front();
    ASSERT_FALSE(result.errors.empty());
    EXPECT_NE(result.errors.front().find("relative SGPR access"), std::string::npos)
        << result.errors.front();
  } else {
    ASSERT_TRUE(validation.errors.empty()) << validation.errors.front();
    EXPECT_EQ(validation.sites.size(), 1u);
    ASSERT_TRUE(result.errors.empty()) << result.errors.front();
    EXPECT_FALSE(result.elf_bytes.empty());
    EXPECT_EQ(result.sites.size(), 1u);
    ASSERT_EQ(result.patches.size(), 1u);
    EXPECT_TRUE(result.patches.front().is_probe_call);
  }
  ASSERT_EQ(source.image_size(), original.size());
  EXPECT_EQ(std::memcmp(source.image_data(), original.data(), original.size()), 0);
}

TEST(Instrumentor, RejectsCallableProbeWithRelativeSgprAccessOnlyInUnreachableBlock) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> skip = build_s_branch(1, kArch);
  const util::FailureOr<uint32_t> relative =
      build_sop1_encoding(kArch, cdna4::kSMovrelsB32Sop1, 10, 0);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(nop.succeeded() && skip.succeeded() && relative.succeeded() && end.succeeded());
  for (const bool has_relative_access : {false, true}) {
    SCOPED_TRACE(has_relative_access);
    // Probe the nop at 0. The branch at 4 skips the block at 8 and goes to
    // s_endpgm at 12, so the sole MOVREL is unreachable from the kernel entry.
    const std::vector<uint8_t> image = test::make_gfx950_kernel_elf(
        {nop.value(), skip.value(), has_relative_access ? relative.value() : nop.value(),
         end.value()},
        0);
    ASSERT_NO_FATAL_FAILURE(expect_relative_sgpr_scope_probe_admission(image, has_relative_access));
  }
}

TEST(Instrumentor, RejectsCallableProbeWithRelativeSgprAccessOnlyInAnotherKernel) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> relative =
      build_sop1_encoding(kArch, cdna4::kSMovrelsB32Sop1, 10, 0);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(nop.succeeded() && relative.succeeded() && end.succeeded());
  for (const bool has_relative_access : {false, true}) {
    SCOPED_TRACE(has_relative_access);
    // Kernel 0 contains only nop/endpgm; MOVREL belongs only to kernel 1.
    constexpr uint64_t kSecondEntry = 8;
    std::vector<uint8_t> image = test::make_gfx950_two_kernel_elf(
        {nop.value(), end.value(), has_relative_access ? relative.value() : nop.value(),
         end.value()},
        0);
    const AmdGpuCodeObject initial(image.data(), image.size());
    ASSERT_TRUE(initial.is_valid());
    ASSERT_EQ(initial.text_sections().size(), 1u);
    const Section *text = initial.text_sections().front();
    const auto kernels = scan_kernel_descriptors(image, text->sectionOffset(), text->size());
    ASSERT_EQ(kernels.size(), 2u);
    ASSERT_EQ(kernels[0].entry_text_offset, 0u);
    ASSERT_EQ(kernels[1].entry_text_offset, 0u);
    // The shared helper initially points both descriptors at 0. Give the second
    // descriptor its own entry without changing fixtures used by other tests.
    amdhsa::kernel_descriptor_t second = kernels[1].descriptor;
    second.kernel_code_entry_byte_offset += static_cast<int64_t>(kSecondEntry);
    std::memcpy(image.data() + kernels[1].descriptor_file_offset, &second, sizeof(second));
    const auto distinct_kernels =
        scan_kernel_descriptors(image, text->sectionOffset(), text->size());
    ASSERT_EQ(distinct_kernels.size(), 2u);
    ASSERT_EQ(distinct_kernels[0].entry_text_offset, 0u);
    ASSERT_EQ(distinct_kernels[1].entry_text_offset, kSecondEntry);
    ASSERT_NO_FATAL_FAILURE(
        expect_relative_sgpr_scope_probe_admission(image, has_relative_access, kSecondEntry));
  }
}

TEST(Instrumentor, InlineNopDoesNotRequireRelativeSgprLiveness) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(nop.succeeded() && end.succeeded());
  for (const uint16_t opcode : kCdna4RelativeSgprOpcodes) {
    SCOPED_TRACE(opcode);
    const util::FailureOr<uint32_t> relative = build_sop1_encoding(kArch, opcode, 10, 0);
    ASSERT_TRUE(relative.succeeded());
    const std::vector<uint8_t> image =
        test::make_gfx950_kernel_elf({nop.value(), relative.value(), end.value()}, 0);
    const AmdGpuCodeObject source(image.data(), image.size());
    for (const uint64_t anchor : {0u, 4u}) {
      Instrumentor instrumentor(source, kArch);
      instrumentor.add_point_by_offset(anchor);
      const InstrumentedCodeObject result = instrumentor.patch();
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_FALSE(result.elf_bytes.empty());
      EXPECT_EQ(result.sites.size(), 1u);
    }
  }
}

TEST(Instrumentor, RelativeSgprGuestRejectsMixedProbeBatchAtomically) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> relative =
      build_sop1_encoding(kArch, cdna4::kSMovrelsB32Sop1, 10, 0);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(nop.succeeded() && relative.succeeded() && end.succeeded() && ret.succeeded());
  const std::vector<uint8_t> image =
      test::make_gfx950_kernel_elf({nop.value(), nop.value(), relative.value(), end.value()}, 0);
  const std::vector<uint8_t> probe_image =
      test::make_gfx950_probe_elf("relative_guest_probe", {ret.value()});
  const AmdGpuCodeObject source(image.data(), image.size());
  const AmdGpuCodeObject probe(probe_image.data(), probe_image.size());
  ASSERT_TRUE(source.is_valid() && probe.is_valid());
  Instrumentor instrumentor(source, kArch);
  instrumentor.add_point_by_offset(0);
  instrumentor.add_point({.anchor_offset = 4,
                          .probe_obj = &probe,
                          .probe_symbol = "relative_guest_probe",
                          .probe_args = {}});
  const Instrumentor::ValidationResult validation = instrumentor.validate_points();
  EXPECT_FALSE(validation.errors.empty());
  EXPECT_TRUE(validation.sites.empty());
  const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
  EXPECT_FALSE(result.errors.empty());
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_TRUE(result.sites.empty());
  EXPECT_TRUE(result.patches.empty());
  EXPECT_EQ(std::memcmp(source.image_data(), image.data(), image.size()), 0);
}

TEST(Instrumentor, RegisterGrowthStillRejectsRelativeSgprAccess) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const util::FailureOr<uint32_t> relative =
      build_sop1_encoding(kArch, cdna4::kSMovreldB32Sop1, 10, 0);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(relative.succeeded() && end.succeeded());
  const std::vector<uint8_t> image =
      test::make_gfx950_kernel_elf({relative.value(), end.value()}, 0);
  const AmdGpuCodeObject source(image.data(), image.size());
  Instrumentor instrumentor(source, kArch,
                            {.register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 8}});
  instrumentor.add_point_by_offset(0);
  const InstrumentedCodeObject result = instrumentor.patch();
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_TRUE(result.sites.empty());
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("enumerable register uses"), std::string::npos)
      << result.errors.front();
}

std::vector<uint8_t> make_disjoint_entry_growth_image(bool second_metadata = true) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  constexpr util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  static_assert(nop.succeeded() && end.succeeded());
  std::vector<uint32_t> words(67, nop.value());
  const util::FailureOr<uint32_t> sibling_register = build_v_mov_b32_src(16, 128, kArch);
  if (sibling_register.failed()) {
    return {};
  }
  words[2] = end.value();
  words[64] = sibling_register.value();
  words[66] = end.value();
  std::vector<uint8_t> image =
      make_amdgpu_two_kernel_elf(words, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX1250, {true, true});
  const AmdGpuCodeObject source(image.data(), image.size());
  const Section *text = source.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, text->sectionOffset(), text->size());
  if (kernels.size() != 2) {
    return {};
  }
  for (size_t index = 0; index < kernels.size(); ++index) {
    amdhsa::kernel_descriptor_t descriptor = kernels[index].descriptor;
    descriptor.kernel_code_entry_byte_offset += index * 256;
    descriptor.kernarg_size = index == 0 ? 16 : 32;
    descriptor.group_segment_fixed_size = index == 0 ? 8 : 256;
    RJ_AMDHSA_BITS_SET(descriptor.kernel_code_properties,
                       amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
    RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc2, amdhsa::COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);
    RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc1,
                       amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                       index == 0 ? 0 : 1);
    std::memcpy(image.data() + kernels[index].descriptor_file_offset, &descriptor,
                sizeof(descriptor));
  }
  if (second_metadata) {
    return with_resource_metadata(
        image, {{"test_kernel0", 16, 16, 8, 0}, {"test_kernel1", 32, 32, 24, 0}});
  }
  return with_resource_metadata(image, {{"test_kernel0", 16, 16, 8, 0}});
}

std::vector<KernelDescriptorInfo> entry_growth_kernels(const std::vector<uint8_t> &image) {
  const AmdGpuCodeObject object(image.data(), image.size());
  if (!object.is_valid() || object.text_sections().size() != 1) {
    return {};
  }
  const Section *text = object.text_sections().front();
  return scan_kernel_descriptors(image, text->sectionOffset(), text->size());
}

EntryInstrumentationOptions entry_growth_request(const KernelDescriptorInfo &kernel, size_t index) {
  return {.descriptor_file_offset = kernel.descriptor_file_offset,
          .kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper,
          .preservation = GuestStatePreservation::DeclaredRegisters,
          .register_growth = OriginalRegisterCounts{.sgprs = index == 0 ? 16u : 32u,
                                                    .vgprs = index == 0 ? 8u : 24u}};
}

void add_entry_growth_points(Instrumentor &instrumentor, const AmdGpuCodeObject &probe,
                             uint64_t entry) {
  for (const std::pair<InstrumentationKind, uint64_t> &point :
       {std::pair{InstrumentationKind::KernelEntry, entry},
        std::pair{InstrumentationKind::BeforeInst, entry + 4},
        std::pair{InstrumentationKind::KernelExit, entry + 8}}) {
    instrumentor.add_point({.anchor_offset = point.second,
                            .kind = point.first,
                            .probe_obj = &probe,
                            .probe_symbol = "entry_growth_probe",
                            .probe_args = {{.source = ProbeArgSource::LogBufferPtrLo},
                                           {.source = ProbeArgSource::LogBufferPtrHi}}});
  }
}

std::vector<uint8_t> make_disjoint_entry_image_with_external_native(uint64_t flags, uint32_t type,
                                                                    bool export_descriptor) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const std::vector<uint8_t> original = make_disjoint_entry_growth_image();
  const AmdGpuCodeObject source(original.data(), original.size());
  const Section *text = source.text_sections().front();
  const uint64_t native_address = text->vaddr() - 256;
  const std::optional<int16_t> displacement =
      compute_sopp_branch_simm16(native_address, text->vaddr());
  if (!displacement) {
    return {};
  }
  const FailureOr<uint32_t> branch = build_s_branch(*displacement, kArch);
  if (branch.failed()) {
    return {};
  }
  std::vector<uint8_t> native_bytes(128, 0);
  std::memcpy(native_bytes.data(), &branch.value(), sizeof(uint32_t));
  amdhsa::kernel_descriptor_t native_descriptor = {};
  native_descriptor.kernel_code_entry_byte_offset = -64;
  std::memcpy(native_bytes.data() + 64, &native_descriptor, sizeof(native_descriptor));
  CodeObjectPatcher patcher(source);
  if (!patcher.append_nonalloc_section(".native", native_bytes)) {
    return {};
  }
  std::vector<uint8_t> image = patcher.emit();
  const AmdGpuCodeObject appended(image.data(), image.size());
  std::vector<Elf64_Shdr> sections = CodeObjectPatcher(appended).section_headers();
  const Section *native = nullptr;
  for (const std::unique_ptr<Section> &section : appended.all_sections()) {
    if (section->name() == ".native") {
      native = section.get();
    }
  }
  if (native == nullptr || !native->sectionHeaderIndex()) {
    return {};
  }
  const size_t native_index = *native->sectionHeaderIndex();
  Elf64_Shdr &native_section = sections[native_index];
  native_section.sh_flags = flags;
  native_section.sh_type = type;
  native_section.sh_addr = native_address;

  if (export_descriptor) {
    const std::vector<Elf64_Shdr>::iterator symbol_table =
        std::ranges::find(sections, SHT_SYMTAB, &Elf64_Shdr::sh_type);
    if (symbol_table == sections.end() || symbol_table->sh_link >= sections.size()) {
      return {};
    }
    Elf64_Shdr &strings = sections[symbol_table->sh_link];
    std::vector<uint8_t> names(image.begin() + strings.sh_offset,
                               image.begin() + strings.sh_offset + strings.sh_size);
    const uint32_t name = add_elf_name(names, "native_kernel.kd");
    std::vector<Elf64_Sym> symbols(symbol_table->sh_size / sizeof(Elf64_Sym));
    std::memcpy(symbols.data(), image.data() + symbol_table->sh_offset,
                symbols.size() * sizeof(Elf64_Sym));
    symbols.push_back({.st_name = name,
                       .st_info = elf_symbol_info(kElfSymbolBindGlobal, kElfSymbolTypeObject),
                       .st_other = 0,
                       .st_shndx = static_cast<uint16_t>(native_index),
                       .st_value = native_address + 64,
                       .st_size = sizeof(native_descriptor)});
    strings.sh_offset = image.size();
    strings.sh_size = names.size();
    image.insert(image.end(), names.begin(), names.end());
    symbol_table->sh_offset = align_up_for_test(image.size(), alignof(Elf64_Sym));
    symbol_table->sh_size = symbols.size() * sizeof(Elf64_Sym);
    image.resize(symbol_table->sh_offset + symbol_table->sh_size);
    std::memcpy(image.data() + symbol_table->sh_offset, symbols.data(), symbol_table->sh_size);
  }

  Elf64_Ehdr header = {};
  std::memcpy(&header, image.data(), sizeof(header));
  // The two-kernel fixture leaves room for a third PT_LOAD before .text.
  const uint64_t program_offset = header.e_phoff + header.e_phnum * header.e_phentsize;
  if (program_offset + sizeof(Elf64_Phdr) > text->sectionOffset()) {
    return {};
  }
  if ((flags & SHF_ALLOC) != 0) {
    const Elf64_Phdr program = {.p_type = PT_LOAD,
                                .p_flags =
                                    static_cast<uint32_t>(4 | ((flags & SHF_EXECINSTR) != 0)),
                                .p_offset = native_section.sh_offset,
                                .p_vaddr = native_address,
                                .p_paddr = native_address,
                                .p_filesz = type == SHT_NOBITS ? 0 : native_section.sh_size,
                                .p_memsz = native_section.sh_size,
                                .p_align = 1};
    // Keep LOADs ordered by address, as ROCr derives its allocation from
    // the first and last LOAD rather than the minimum/maximum extents.
    std::memmove(image.data() + header.e_phoff + header.e_phentsize, image.data() + header.e_phoff,
                 header.e_phnum * header.e_phentsize);
    std::memcpy(image.data() + header.e_phoff, &program, sizeof(program));
    ++header.e_phnum;
  }
  std::memcpy(image.data() + header.e_shoff, sections.data(), sections.size() * sizeof(Elf64_Shdr));
  std::memcpy(image.data(), &header, sizeof(header));
  return image;
}

TEST(InstrumentorDisjointEntries, RejectsAllocatedExecutableCodeOutsideSelectedText) {
  constexpr uint64_t kExecutable = SHF_ALLOC | SHF_EXECINSTR;
  for (const bool export_descriptor : {false, true}) {
    for (const uint64_t flags : {uint64_t{SHF_ALLOC}, uint64_t{SHF_EXECINSTR}, kExecutable}) {
      SCOPED_TRACE(export_descriptor);
      SCOPED_TRACE(flags);
      // An exported native kernel always requires allocated executable bytes.
      if (export_descriptor && flags != kExecutable) {
        continue;
      }
      const std::vector<uint8_t> image =
          make_disjoint_entry_image_with_external_native(flags, SHT_PROGBITS, export_descriptor);
      const AmdGpuCodeObject source(image.data(), image.size());
      ASSERT_TRUE(source.is_valid());
      ASSERT_EQ(source.text_sections().size(), 1u);
      const Section *text = source.text_sections().front();
      const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
      ASSERT_EQ(kernels.size(), 2u);
      ASSERT_EQ(source.allocated_executable_sections().size(), flags == kExecutable ? 2u : 1u);
      const Section *native = nullptr;
      for (const std::unique_ptr<Section> &section : source.all_sections()) {
        if (section->name() == ".native") {
          native = section.get();
        }
      }
      ASSERT_NE(native, nullptr);
      ASSERT_LT(native->vaddr() + native->size(), text->vaddr());
      uint32_t word = 0;
      std::memcpy(&word, native->data(), sizeof(word));
      const int64_t target =
          static_cast<int64_t>(native->vaddr()) + 4 + int64_t{static_cast<int16_t>(word)} * 4;
      EXPECT_EQ(target, text->vaddr());
      if (export_descriptor) {
        const std::vector<KernelDescriptorInfo> native_kernels =
            scan_kernel_descriptors(image, native->sectionOffset(), native->size());
        ASSERT_EQ(native_kernels.size(), 1u);
        EXPECT_EQ(native_kernels.front().kernel_name, "native_kernel");
        EXPECT_EQ(native_kernels.front().entry_text_offset, 0u);
      }
      InstrumentationOptions options;
      for (size_t index = 0; index < kernels.size(); ++index) {
        options.entries.push_back(entry_growth_request(kernels[index], index));
      }
      Instrumentor instrumentor(source, rocjitsu::IsaFamily::Cdna5, options);
      instrumentor.add_point_by_offset(4);
      instrumentor.add_point_by_offset(260);
      const Instrumentor::ValidationResult validation = instrumentor.validate_points();
      const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
      if (flags != kExecutable) {
        ASSERT_TRUE(validation.errors.empty());
        ASSERT_TRUE(result.errors.empty()) << result.errors.front();
        EXPECT_FALSE(result.elf_bytes.empty());
        EXPECT_EQ(result.entries.size(), 2u);
        continue;
      }
      const std::string expected =
          "entry requests require .text to be the sole allocated executable section";
      EXPECT_EQ(validation.errors, std::vector<std::string>{expected});
      EXPECT_TRUE(validation.sites.empty());
      EXPECT_EQ(result.errors, std::vector<std::string>{expected});
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_TRUE(result.entries.empty());
      EXPECT_TRUE(result.sites.empty());
      EXPECT_TRUE(result.patches.empty());
      EXPECT_EQ(std::memcmp(source.image_data(), image.data(), image.size()), 0);
    }
  }
}

TEST(InstrumentorDisjointEntries, SoleExecutableSectionMustBeSelectedTextAndMaterialized) {
  for (const bool native_nobits : {false, true}) {
    SCOPED_TRACE(native_nobits);
    std::vector<uint8_t> image = make_disjoint_entry_image_with_external_native(
        SHF_ALLOC | SHF_EXECINSTR, native_nobits ? SHT_NOBITS : SHT_PROGBITS, false);
    const AmdGpuCodeObject original(image.data(), image.size());
    ASSERT_TRUE(original.is_valid());
    if (!native_nobits) {
      // Keep exactly one allocated executable section, but make it .native
      // rather than .text. A count-only admission check would accept this.
      const Section *text = original.text_sections().front();
      ASSERT_TRUE(text->sectionHeaderIndex());
      Elf64_Ehdr header = {};
      std::memcpy(&header, image.data(), sizeof(header));
      const uint64_t offset = header.e_shoff + *text->sectionHeaderIndex() * header.e_shentsize;
      Elf64_Shdr section = {};
      std::memcpy(&section, image.data() + offset, sizeof(section));
      section.sh_flags &= ~SHF_EXECINSTR;
      std::memcpy(image.data() + offset, &section, sizeof(section));
    }
    const AmdGpuCodeObject source(image.data(), image.size());
    ASSERT_TRUE(source.is_valid());
    ASSERT_EQ(source.text_sections().size(), 1u);
    ASSERT_EQ(source.allocated_executable_sections().size(), native_nobits ? 2u : 1u);
    const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
    ASSERT_EQ(kernels.size(), 2u);
    InstrumentationOptions options;
    for (size_t index = 0; index < kernels.size(); ++index) {
      options.entries.push_back(entry_growth_request(kernels[index], index));
    }
    Instrumentor instrumentor(source, rocjitsu::IsaFamily::Cdna5, options);
    instrumentor.add_point_by_offset(4);
    instrumentor.add_point_by_offset(260);
    const Instrumentor::ValidationResult validation = instrumentor.validate_points();
    const InstrumentedCodeObject result = instrumentor.patch();
    const std::string expected =
        "entry requests require .text to be the sole allocated executable section";
    EXPECT_EQ(validation.errors, std::vector<std::string>{expected});
    EXPECT_TRUE(validation.sites.empty());
    EXPECT_EQ(result.errors, std::vector<std::string>{expected});
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.entries.empty());
    EXPECT_TRUE(result.sites.empty());
  }
}

TEST(InstrumentorDisjointEntries, ValidationPreservesInterleavedEntryAndOrdinaryPointOrder) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_order_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  const std::vector<uint8_t> image = make_disjoint_entry_growth_image();
  const AmdGpuCodeObject source(image.data(), image.size());
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  InstrumentationOptions options;
  for (size_t index = 0; index < kernels.size(); ++index) {
    options.entries.push_back(entry_growth_request(kernels[index], index));
  }
  Instrumentor instrumentor(source, kArch, options);
  instrumentor.add_point({.anchor_offset = 0,
                          .kind = InstrumentationKind::KernelEntry,
                          .probe_obj = &probe,
                          .probe_symbol = "entry_order_probe",
                          .probe_args = {}});
  instrumentor.add_point_by_offset(256);
  instrumentor.add_point_by_offset(0);
  const Instrumentor::ValidationResult validation = instrumentor.validate_points();
  ASSERT_TRUE(validation.errors.empty()) << validation.errors.front();
  ASSERT_EQ(validation.sites.size(), 3u);
  EXPECT_EQ(validation.sites[0].kind, InstrumentationKind::KernelEntry);
  EXPECT_EQ(validation.sites[0].anchor_offset, 0u);
  EXPECT_EQ(validation.sites[1].kind, InstrumentationKind::BeforeInst);
  EXPECT_EQ(validation.sites[1].anchor_offset, 256u);
  EXPECT_EQ(validation.sites[2].kind, InstrumentationKind::BeforeInst);
  EXPECT_EQ(validation.sites[2].anchor_offset, 0u);
}

TEST(InstrumentorDisjointEntries, ReplacementCannotInvalidateOriginalEntryOwnership) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const FailureOr<uint32_t> end = build_s_endpgm(kArch);
  const FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(nop.succeeded() && end.succeeded() && ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  const AmdGpuCodeObject probe(body.data(), body.size());
  // Deleting A's terminator creates a fallthrough into native B. Ownership
  // established from the original image cannot justify this replacement.
  std::vector<uint8_t> image = make_amdgpu_two_kernel_elf(
      {nop.value(), end.value(), nop.value(), end.value()}, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX950);
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  amdhsa::kernel_descriptor_t native = kernels[1].descriptor;
  native.kernel_code_entry_byte_offset += 8;
  std::memcpy(image.data() + kernels[1].descriptor_file_offset, &native, sizeof(native));
  const AmdGpuCodeObject source(image.data(), image.size());
  Instrumentor instrumentor(
      source, kArch,
      {.register_growth = std::nullopt,
       .entries = {{.descriptor_file_offset = kernels[0].descriptor_file_offset,
                    .register_growth = std::nullopt}}});
  instrumentor.add_point({.anchor_offset = 0,
                          .kind = InstrumentationKind::KernelEntry,
                          .probe_obj = &probe,
                          .probe_symbol = "entry_probe",
                          .probe_args = {}});
  std::vector<uint8_t> expected_bytes(sizeof(uint32_t));
  std::memcpy(expected_bytes.data(), &end.value(), expected_bytes.size());
  instrumentor.add_point({.anchor_offset = 4,
                          .kind = InstrumentationKind::ReplaceWithInst,
                          .probe_symbol = {},
                          .probe_args = {},
                          .replacement = InstructionReplacement{.expected_bytes = expected_bytes,
                                                                .replacement_bytes = {}}});
  const Instrumentor::ValidationResult validation = instrumentor.validate_points();
  const InstrumentedCodeObject result = instrumentor.patch();
  const std::vector<std::string> expected = {
      "explicit entry requests do not admit instruction replacement"};
  EXPECT_EQ(validation.errors, expected);
  EXPECT_TRUE(validation.sites.empty());
  EXPECT_EQ(result.errors, expected);
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_TRUE(result.entries.empty());
  EXPECT_TRUE(result.sites.empty());
}

TEST(InstrumentorDisjointEntries, NativeKernargPreloadCannotHideAForeignFirmwareEntry) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  const util::FailureOr<uint32_t> branch = build_s_branch(-128, kArch);
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(nop.succeeded() && end.succeeded() && branch.succeeded() && ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_growth_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const bool preload : {false, true}) {
    SCOPED_TRACE(preload);
    std::vector<uint32_t> words(129, nop.value());
    words[1] = end.value();
    words[64] = end.value();
    words[128] = branch.value();
    std::vector<uint8_t> image =
        make_amdgpu_two_kernel_elf(words, 0, 7, EF_AMDGPU_MACH_AMDGCN_GFX950);
    const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
    ASSERT_EQ(kernels.size(), 2u);
    for (size_t index = 0; index < kernels.size(); ++index) {
      amdhsa::kernel_descriptor_t descriptor = kernels[index].descriptor;
      descriptor.kernel_code_entry_byte_offset += index * 256;
      descriptor.kernarg_size = 16;
      RJ_AMDHSA_BITS_SET(descriptor.kernel_code_properties,
                         amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
      RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc2, amdhsa::COMPUTE_PGM_RSRC2_USER_SGPR_COUNT,
                         2);
      if (index == 1 && preload) {
        RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, 1);
      }
      std::memcpy(image.data() + kernels[index].descriptor_file_offset, &descriptor,
                  sizeof(descriptor));
    }
    image = with_resource_metadata(
        image, {{"test_kernel0", 16, 64, 8, 0}, {"test_kernel1", 16, 64, 8, 0}});
    const AmdGpuCodeObject source(image.data(), image.size());
    Instrumentor instrumentor(
        source, kArch,
        {.register_growth = std::nullopt,
         .entries = {{.descriptor_file_offset = kernels[0].descriptor_file_offset,
                      .kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper,
                      .register_growth = std::nullopt}}});
    instrumentor.add_point({.anchor_offset = 4,
                            .kind = InstrumentationKind::KernelExit,
                            .probe_obj = &probe,
                            .probe_symbol = "entry_growth_probe",
                            .probe_args = {{.source = ProbeArgSource::LogBufferPtrLo},
                                           {.source = ProbeArgSource::LogBufferPtrHi}}});
    const InstrumentedCodeObject result = instrumentor.patch();
    if (preload) {
      ASSERT_FALSE(result.errors.empty());
      EXPECT_NE(result.errors.front().find("preload"), std::string::npos);
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_TRUE(result.sites.empty());
      EXPECT_TRUE(result.entries.empty());
    } else {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_FALSE(result.elf_bytes.empty());
    }
  }
}

TEST(InstrumentorDisjointEntries, CdnaGrowthRejectsAllMovedNumericSgprAliases) {
  for (const rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    const FailureOr<uint32_t> nop = build_s_nop(0, arch);
    const FailureOr<uint32_t> end = build_s_endpgm(arch);
    const FailureOr<uint32_t> ret = build_s_setpc_b64(30, arch);
    ASSERT_TRUE(nop.succeeded() && end.succeeded() && ret.succeeded());
    const uint32_t mach = elf_mach_for_arch(arch);
    const std::vector<uint8_t> body = make_amdgpu_probe_elf("alias_probe", {ret.value()}, mach);
    const AmdGpuCodeObject probe(body.data(), body.size());
    // A 32-SGPR physical allocation aliases FLAT_SCRATCH, XNACK_MASK and
    // VCC to s[26:31]. Exercise both dwords of all three pairs.
    for (const uint16_t source_register : {2, 26, 27, 28, 29, 30, 31}) {
      SCOPED_TRACE(source_register);
      const FailureOr<uint32_t> read = build_v_mov_b32_src(0, source_register, arch);
      ASSERT_TRUE(read.succeeded());
      const std::vector<uint8_t> image = with_resource_metadata(
          make_amdgpu_kernel_elf({read.value(), nop.value(), end.value()}, 0, 3, mach, 0, 1),
          {{"test_kernel", 0, 32, 8, 0}});
      const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
      ASSERT_EQ(kernels.size(), 1u);
      const AmdGpuCodeObject source(image.data(), image.size());
      Instrumentor instrumentor(
          source, arch,
          {.register_growth = std::nullopt,
           .entries = {{.descriptor_file_offset = kernels.front().descriptor_file_offset,
                        .preservation = GuestStatePreservation::DeclaredRegisters,
                        .register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 8}}}});
      instrumentor.add_point({.anchor_offset = 4,
                              .probe_obj = &probe,
                              .probe_symbol = "alias_probe",
                              .probe_args = {}});
      const InstrumentedCodeObject result = instrumentor.patch();
      if (source_register != 2) {
        if (result.errors.empty()) {
          ADD_FAILURE() << "numeric SGPR alias was accepted";
          continue;
        }
        EXPECT_NE(result.errors.front().find("numeric SGPR alias"), std::string::npos)
            << result.errors.front();
        EXPECT_TRUE(result.elf_bytes.empty());
        EXPECT_TRUE(result.sites.empty());
        EXPECT_TRUE(result.entries.empty());
      } else {
        ASSERT_TRUE(result.errors.empty()) << result.errors.front();
        ASSERT_EQ(result.entries.size(), 1u);
        const InstrumentationResources &resources = result.entries.front().resources;
        EXPECT_GT(resources.sgprs, 32u);
        const std::vector<KernelDescriptorInfo> updated = entry_growth_kernels(result.elf_bytes);
        ASSERT_EQ(updated.size(), 1u);
        const amdhsa::kernel_descriptor_t &descriptor = updated.front().descriptor;
        // Decode the actual emitted descriptor, independently of the metadata.
        EXPECT_EQ(RJ_AMDHSA_BITS_GET(descriptor.compute_pgm_rsrc1,
                                     amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT),
                  resources.vgprs / 8 - 1);
        EXPECT_EQ(RJ_AMDHSA_BITS_GET(descriptor.compute_pgm_rsrc1,
                                     amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT),
                  (resources.sgprs + 6 + 7) / 8 - 1);
        EXPECT_EQ(RJ_AMDHSA_BITS_GET(descriptor.compute_pgm_rsrc3,
                                     amdhsa::COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET),
                  resources.vgprs / 4 - 1);
      }
    }
  }
}

TEST(InstrumentorDisjointEntries, RejectsWeakAndAliasedDescriptorSymbolsBeforeDeduplication) {
  for (const unsigned scenario : {0u, 1u, 2u, 3u}) {
    SCOPED_TRACE(scenario);
    std::vector<uint8_t> image = make_disjoint_entry_growth_image();
    const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
    ASSERT_EQ(kernels.size(), 2u);
    Elf64_Ehdr header = {};
    std::memcpy(&header, image.data(), sizeof(header));
    std::vector<Elf64_Shdr> sections(header.e_shnum);
    std::memcpy(sections.data(), image.data() + header.e_shoff,
                sections.size() * sizeof(Elf64_Shdr));
    const std::vector<Elf64_Shdr>::iterator symtab =
        std::ranges::find(sections, SHT_SYMTAB, &Elf64_Shdr::sh_type);
    ASSERT_NE(symtab, sections.end());
    std::vector<Elf64_Sym> symbols(symtab->sh_size / sizeof(Elf64_Sym));
    std::memcpy(symbols.data(), image.data() + symtab->sh_offset,
                symbols.size() * sizeof(Elf64_Sym));
    ASSERT_EQ(symbols.size(), 3u);
    if (scenario == 0) {
      // Native B is dispatchable but invisible to the legacy descriptor scan.
      symbols[2].st_info = elf_symbol_info(kElfSymbolBindWeak, kElfSymbolTypeObject);
    } else if (scenario == 1) {
      // Two exported names resolve to one descriptor, but have separate metadata.
      symbols[2].st_value = symbols[1].st_value;
    }
    if (scenario < 2) {
      std::memcpy(image.data() + symtab->sh_offset, symbols.data(),
                  symbols.size() * sizeof(Elf64_Sym));
    } else {
      // Duplicate definitions across .symtab/.dynsym are legal only when the
      // name and descriptor location agree. Scenario 3 hides B's alias solely
      // in .dynsym, after the original descriptors have already been scanned.
      if (scenario == 3) {
        symbols[2].st_value = symbols[1].st_value;
      }
      Elf64_Shdr dynsym = *symtab;
      dynsym.sh_type = SHT_DYNSYM;
      dynsym.sh_offset = image.size();
      image.resize(image.size() + symbols.size() * sizeof(Elf64_Sym));
      std::memcpy(image.data() + dynsym.sh_offset, symbols.data(),
                  symbols.size() * sizeof(Elf64_Sym));
      sections.push_back(dynsym);
      header.e_shoff = image.size();
      header.e_shnum = sections.size();
      image.resize(image.size() + sections.size() * sizeof(Elf64_Shdr));
      std::memcpy(image.data() + header.e_shoff, sections.data(),
                  sections.size() * sizeof(Elf64_Shdr));
      std::memcpy(image.data(), &header, sizeof(header));
    }
    const AmdGpuCodeObject source(image.data(), image.size());
    ASSERT_TRUE(source.is_valid());
    InstrumentationOptions options;
    options.entries.push_back(entry_growth_request(kernels[0], 0));
    Instrumentor instrumentor(source, rocjitsu::IsaFamily::Cdna5, options);
    instrumentor.add_point_by_offset(4);
    const Instrumentor::ValidationResult validation = instrumentor.validate_points();
    const InstrumentedCodeObject result = instrumentor.patch();
    if (scenario == 2) {
      EXPECT_TRUE(validation.errors.empty());
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_FALSE(result.elf_bytes.empty());
      continue;
    }
    const std::string expected = scenario == 0 ? "weak kernel descriptor" : "descriptor aliases";
    if (validation.errors.empty() || result.errors.empty()) {
      ADD_FAILURE() << "expected rejection: " << expected;
      continue;
    }
    EXPECT_NE(validation.errors.front().find(expected), std::string::npos)
        << validation.errors.front();
    EXPECT_TRUE(validation.sites.empty());
    ASSERT_FALSE(result.errors.empty());
    EXPECT_NE(result.errors.front().find(expected), std::string::npos) << result.errors.front();
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.sites.empty());
    EXPECT_TRUE(result.entries.empty());
  }
}

TEST(InstrumentorDisjointEntries, EntryOnlyRequestAcceptsNativeAbortTrapAsPathTerminator) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const FailureOr<uint32_t> end = build_s_endpgm(kArch);
  const FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  const FailureOr<uint32_t> dead_branch = build_s_branch(-5, kArch);
  ASSERT_TRUE(nop.succeeded() && end.succeeded() && ret.succeeded() && dead_branch.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  const AmdGpuCodeObject probe(body.data(), body.size());
  struct NativeTrapCase {
    uint16_t trap_id;
    bool branch_after_trap;
  };
  const std::array cases = {NativeTrapCase{.trap_id = 1, .branch_after_trap = false},
                            NativeTrapCase{.trap_id = 2, .branch_after_trap = false},
                            NativeTrapCase{.trap_id = 2, .branch_after_trap = true},
                            NativeTrapCase{.trap_id = 3, .branch_after_trap = false}};
  for (const NativeTrapCase test_case : cases) {
    SCOPED_TRACE(test_case.trap_id);
    SCOPED_TRACE(test_case.branch_after_trap);
    const FailureOr<uint32_t> trap = build_s_trap(kArch, test_case.trap_id);
    ASSERT_TRUE(trap.succeeded());
    const std::unique_ptr<Decoder> decoder = Decoder::create(kArch);
    ASSERT_NE(decoder, nullptr);
    const std::unique_ptr<Instruction> decoded(decode_valid(*decoder, &trap.value()));
    ASSERT_NE(decoded, nullptr);
    EXPECT_NE(decoded->flags() & WRITES_PC, 0u);
    EXPECT_FALSE(decoded->branch_offset_bytes());
    EXPECT_EQ(is_program_path_terminator(*decoded), test_case.trap_id == 2);

    // A occupies [0, 8), and native B starts at 8. Only abort trap 2
    // makes the branch at 16 unreachable, so it cannot connect B to A.
    const std::vector<uint32_t> words = {nop.value(), end.value(), nop.value(), trap.value(),
                                         test_case.branch_after_trap ? dead_branch.value()
                                                                     : end.value()};
    std::vector<uint8_t> image =
        make_amdgpu_two_kernel_elf(words, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX950);
    std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
    ASSERT_EQ(kernels.size(), 2u);
    amdhsa::kernel_descriptor_t native = kernels[1].descriptor;
    native.kernel_code_entry_byte_offset += 8;
    std::memcpy(image.data() + kernels[1].descriptor_file_offset, &native, sizeof(native));
    const AmdGpuCodeObject source(image.data(), image.size());
    Instrumentor instrumentor(
        source, kArch,
        {.register_growth = std::nullopt,
         .entries = {{.descriptor_file_offset = kernels[0].descriptor_file_offset,
                      .register_growth = std::nullopt}}});
    instrumentor.add_point({.anchor_offset = 0,
                            .kind = InstrumentationKind::KernelEntry,
                            .probe_obj = &probe,
                            .probe_symbol = "entry_probe",
                            .probe_args = {}});
    const Instrumentor::ValidationResult validation = instrumentor.validate_points();
    const InstrumentedCodeObject result = instrumentor.patch();
    if (test_case.trap_id != 2) {
      const std::vector<std::string> expected = {
          "disjoint entry requests do not admit an unknown branch target"};
      EXPECT_EQ(validation.errors, expected);
      EXPECT_TRUE(validation.sites.empty());
      EXPECT_EQ(result.errors, expected);
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_TRUE(result.entries.empty());
      EXPECT_TRUE(result.sites.empty());
      continue;
    }
    ASSERT_TRUE(validation.errors.empty()) << validation.errors.front();
    ASSERT_EQ(validation.sites.size(), 1u);
    ASSERT_TRUE(result.errors.empty()) << result.errors.front();
    ASSERT_FALSE(result.elf_bytes.empty());
    ASSERT_EQ(result.entries.size(), 1u);
    EXPECT_EQ(result.entries.front().original_descriptor_offset, kernels[0].descriptor_file_offset);
    EXPECT_NE(result.entries.front().prepared_entry_offset, 0u);
    const std::vector<KernelDescriptorInfo> updated = entry_growth_kernels(result.elf_bytes);
    ASSERT_EQ(updated.size(), 2u);
    EXPECT_EQ(updated[1].entry_text_offset, 8u);
    EXPECT_EQ(updated[1].descriptor.compute_pgm_rsrc1, native.compute_pgm_rsrc1);
    const AmdGpuCodeObject prepared(result.elf_bytes.data(), result.elf_bytes.size());
    const Section *prepared_text = prepared.text_sections().front();
    EXPECT_GT(prepared_text->size(), words.size() * sizeof(uint32_t));
    EXPECT_EQ(std::memcmp(prepared_text->data() + 8, words.data() + 2, 3 * sizeof(uint32_t)), 0);
  }
}

TEST(InstrumentorDisjointEntries, EntryOnlyRequestRejectsNativeDebugBranchesIntoSelectedEntry) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const FailureOr<uint32_t> end = build_s_endpgm(kArch);
  const FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(nop.succeeded() && end.succeeded() && ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  const AmdGpuCodeObject probe(body.data(), body.size());
  // gfx950 SOPP debug branch encodings; all target A from native B at offset 8.
  for (const uint32_t opcode : {0u, 0xbf970000u, 0xbf980000u, 0xbf990000u, 0xbf9a0000u}) {
    SCOPED_TRACE(opcode);
    const uint32_t instruction = opcode == 0 ? nop.value() : opcode | uint16_t(-3);
    if (opcode != 0) {
      std::unique_ptr<Decoder> decoder = Decoder::create(kArch);
      ASSERT_NE(decoder, nullptr);
      std::unique_ptr<Instruction> decoded(decode_valid(*decoder, &instruction));
      ASSERT_NE(decoded, nullptr);
      EXPECT_TRUE(decoded->mnemonic().starts_with("s_cbranch_cdbg"));
      EXPECT_NE(decoded->flags() & COND_BRANCH, 0u);
      ASSERT_TRUE(decoded->branch_offset_bytes());
      EXPECT_EQ(*decoded->branch_offset_bytes(), -12);
    }
    std::vector<uint8_t> image = make_amdgpu_two_kernel_elf(
        {nop.value(), end.value(), instruction, end.value()}, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX950);
    std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
    ASSERT_EQ(kernels.size(), 2u);
    amdhsa::kernel_descriptor_t native = kernels[1].descriptor;
    native.kernel_code_entry_byte_offset += 8;
    std::memcpy(image.data() + kernels[1].descriptor_file_offset, &native, sizeof(native));
    const AmdGpuCodeObject source(image.data(), image.size());
    Instrumentor instrumentor(
        source, kArch,
        {.register_growth = std::nullopt,
         .entries = {{.descriptor_file_offset = kernels[0].descriptor_file_offset,
                      .register_growth = std::nullopt}}});
    instrumentor.add_point({.anchor_offset = 0,
                            .kind = InstrumentationKind::KernelEntry,
                            .probe_obj = &probe,
                            .probe_symbol = "entry_probe",
                            .probe_args = {}});
    const InstrumentedCodeObject result = instrumentor.patch();
    if (opcode == 0) {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_FALSE(result.elf_bytes.empty());
      continue;
    }
    if (result.errors.empty()) {
      ADD_FAILURE() << "native debug branch into the selected entry was accepted";
      continue;
    }
    ASSERT_EQ(result.errors.size(), 1u);
    EXPECT_EQ(result.errors.front(), "entry requests require complete disjoint kernel scopes");
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.entries.empty());
    EXPECT_TRUE(result.sites.empty());
  }
}

TEST(InstrumentorDisjointEntries, SelectingEitherEntryPreservesTheNativeSibling) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_growth_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  const std::vector<uint8_t> image = make_disjoint_entry_growth_image();
  const AmdGpuCodeObject source(image.data(), image.size());
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  for (const size_t selected : {0u, 1u}) {
    SCOPED_TRACE(selected);
    InstrumentationOptions options;
    options.entries.push_back(entry_growth_request(kernels[selected], selected));
    Instrumentor instrumentor(source, kArch, options);
    add_entry_growth_points(instrumentor, probe, kernels[selected].entry_text_offset);
    const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty()) << result.errors.front();
    ASSERT_EQ(result.entries.size(), 1u);
    EXPECT_EQ(result.resources.sgprs, 0u);
    EXPECT_EQ(result.resources.vgprs, 0u);
    EXPECT_EQ(result.resources.kernarg_bytes, 0u);
    EXPECT_EQ(result.entries.front().original_descriptor_offset,
              kernels[selected].descriptor_file_offset);
    EXPECT_EQ(result.entries.front().sites.size(), 3u);
    const std::vector<KernelDescriptorInfo> updated = entry_growth_kernels(result.elf_bytes);
    ASSERT_EQ(updated.size(), 2u);
    const size_t native = 1 - selected;
    EXPECT_EQ(updated[native].entry_text_offset, kernels[native].entry_text_offset);
    EXPECT_EQ(updated[native].descriptor.kernarg_size, kernels[native].descriptor.kernarg_size);
    EXPECT_EQ(updated[native].descriptor.compute_pgm_rsrc1,
              kernels[native].descriptor.compute_pgm_rsrc1);
    EXPECT_EQ(updated[native].descriptor.compute_pgm_rsrc2,
              kernels[native].descriptor.compute_pgm_rsrc2);
    EXPECT_EQ(updated[native].descriptor.kernel_code_properties,
              kernels[native].descriptor.kernel_code_properties);
    EXPECT_EQ(updated[native].descriptor.group_segment_fixed_size,
              kernels[native].descriptor.group_segment_fixed_size);
    EXPECT_EQ(updated[native].descriptor.private_segment_fixed_size, 0u);
    const AmdGpuCodeObject prepared(result.elf_bytes.data(), result.elf_bytes.size());
    const Section *prepared_text = prepared.text_sections().front();
    const Section *original_text = source.text_sections().front();
    EXPECT_EQ(std::memcmp(prepared_text->data() + kernels[native].entry_text_offset,
                          original_text->data() + kernels[native].entry_text_offset, 12),
              0);
    const std::optional<std::vector<KernargExtensionMetadata>> extensions =
        parse_kernarg_extension_metadata(
            section_bytes(prepared, kKernargExtensionMetadataSectionName));
    ASSERT_TRUE(extensions);
    ASSERT_EQ(extensions->size(), 1u);
    EXPECT_EQ(extensions->front().kernel_name, kernels[selected].kernel_name);
    EXPECT_EQ(extensions->front().original_kernarg_size, kernels[selected].descriptor.kernarg_size);
  }
}

TEST(InstrumentorDisjointEntries, BothSelectedEntriesHaveIndependentBootstrapResourcesAndMaps) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_growth_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  std::vector<uint8_t> image = make_disjoint_entry_growth_image();
  // More launch prefetch than the patched code has after either stub.
  constexpr uint32_t kCompilerLines = 107;
  for (const KernelDescriptorInfo &kernel : entry_growth_kernels(image)) {
    amdhsa::kernel_descriptor_t descriptor = kernel.descriptor;
    RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc3,
                       amdhsa::COMPUTE_PGM_RSRC3_GFX12_PLUS_INST_PREF_SIZE, kCompilerLines);
    std::memcpy(image.data() + kernel.descriptor_file_offset, &descriptor, sizeof(descriptor));
  }
  const std::vector<uint8_t> original = image;
  const AmdGpuCodeObject source(image.data(), image.size());
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  InstrumentationOptions options;
  // Caller order does not control source identity or final result order.
  options.entries.push_back(entry_growth_request(kernels[1], 1));
  options.entries.push_back(entry_growth_request(kernels[0], 0));
  Instrumentor instrumentor(source, kArch, options);
  add_entry_growth_points(instrumentor, probe, 256);
  add_entry_growth_points(instrumentor, probe, 0);
  const Instrumentor::ValidationResult validation = instrumentor.validate_points();
  ASSERT_TRUE(validation.errors.empty()) << validation.errors.front();
  ASSERT_EQ(validation.sites.size(), 6u);
  EXPECT_EQ(validation.sites.front().anchor_offset, 256u);
  EXPECT_EQ(validation.sites.at(3).anchor_offset, 0u);
  const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.entries.size(), 2u);
  EXPECT_EQ(result.resources.sgprs, 0u);
  EXPECT_EQ(result.resources.vgprs, 0u);
  EXPECT_EQ(result.resources.kernarg_bytes, 0u);
  ASSERT_EQ(result.sites.size(), 6u);
  const std::vector<KernelDescriptorInfo> updated = entry_growth_kernels(result.elf_bytes);
  ASSERT_EQ(updated.size(), 2u);
  EXPECT_NE(result.entries[0].prepared_entry_offset, result.entries[1].prepared_entry_offset);
  const AmdGpuCodeObject prepared(result.elf_bytes.data(), result.elf_bytes.size());
  const std::vector<uint32_t> code = section_words(prepared, ".text");
  // Both caves end with gfx1250's code-end padding: s_code_end to a 128-byte
  // line, then three more lines.
  EXPECT_GE(code.size() * sizeof(uint32_t) - code_end_offset(code, kArch), 384u);
  // The later cave follows the earlier stub, so each stub prefetches to the end of the last cave.
  const uint64_t text_vaddr = prepared.text_sections().front()->vaddr();
  const uint64_t code_end = text_vaddr + code_end_offset(code, kArch);
  const FailureOr<amdhsa::MetadataDocument> metadata =
      amdhsa::MetadataDocument::parse(result.elf_bytes);
  ASSERT_TRUE(metadata.succeeded());
  const amdhsa::MetadataValue *metadata_entries = metadata.value().root().field("amdhsa.kernels");
  ASSERT_NE(metadata_entries, nullptr);
  ASSERT_EQ(metadata_entries->array.size(), 2u);
  for (size_t index = 0; index < result.entries.size(); ++index) {
    const InstrumentedEntry &entry = result.entries[index];
    EXPECT_EQ(entry.original_descriptor_offset, kernels[index].descriptor_file_offset);
    EXPECT_EQ(entry.prepared_descriptor_offset, updated[index].descriptor_file_offset);
    EXPECT_EQ(entry.prepared_entry_offset, updated[index].entry_text_offset);
    EXPECT_EQ(entry.resources.kernarg_bytes, index == 0 ? 32u : 48u);
    EXPECT_EQ(updated[index].descriptor.kernarg_size, entry.resources.kernarg_bytes);
    const uint64_t entry_line = (text_vaddr + entry.prepared_entry_offset) / 128 * 128;
    const uint64_t expected_lines = (code_end - entry_line + 127) / 128;
    ASSERT_LT(expected_lines, kCompilerLines);
    EXPECT_EQ(RJ_AMDHSA_BITS_GET(updated[index].descriptor.compute_pgm_rsrc3,
                                 amdhsa::COMPUTE_PGM_RSRC3_GFX12_PLUS_INST_PREF_SIZE),
              expected_lines);
    EXPECT_GT(entry.resources.sgprs, index == 0 ? 16u : 32u);
    EXPECT_GE(entry.resources.vgprs, index == 0 ? 8u : 24u);
    EXPECT_EQ(metadata_entries->array[index].integer_field(".sgpr_count"), entry.resources.sgprs);
    EXPECT_EQ(metadata_entries->array[index].integer_field(".vgpr_count"), entry.resources.vgprs);
    EXPECT_EQ(metadata_entries->array[index].integer_field(".kernarg_segment_size"),
              entry.resources.kernarg_bytes);
    ASSERT_EQ(entry.sites.size(), 3u);
    // The callback resumes its own untouched entry; a second kernel's entry
    // cannot become an accidental continuation of this trampoline.
    const InstrumentedSite &callback = entry.sites.front();
    const int64_t callback_return =
        static_cast<int64_t>(callback.guest_offset) + 4 +
        int64_t{static_cast<int16_t>(code.at(callback.guest_offset / 4))} * 4;
    EXPECT_EQ(callback_return, static_cast<int64_t>(entry.original_entry_offset));
    for (const InstrumentedSite &site : entry.sites) {
      EXPECT_GE(site.original_offset, index * 256u);
      EXPECT_LT(site.original_offset, index * 256u + 12u);
      EXPECT_EQ(site.original_size, sizeof(uint32_t));
      EXPECT_GE(site.instrumentation_offset, 268u);
      EXPECT_NE(site.instrumentation_size, 0u);
    }
  }
  for (const InstrumentedSite &site : result.sites) {
    EXPECT_EQ(site.original_size, sizeof(uint32_t));
  }
  EXPECT_NE(result.entries[0].resources.sgprs, result.entries[1].resources.sgprs);
  const std::optional<std::vector<KernargExtensionMetadata>> extensions =
      parse_kernarg_extension_metadata(
          section_bytes(prepared, kKernargExtensionMetadataSectionName));
  ASSERT_TRUE(extensions);
  ASSERT_EQ(extensions->size(), 2u);
  EXPECT_EQ(extensions->at(0).original_kernarg_size, 16u);
  EXPECT_EQ(extensions->at(1).original_kernarg_size, 32u);
  EXPECT_EQ(std::memcmp(source.image_data(), original.data(), original.size()), 0);

  // A fork shares the original reference facts, but builds a fresh entry batch.
  TextEditError fork_error;
  FailureOr<std::unique_ptr<Instrumentor>> forked = instrumentor.fork(fork_error);
  ASSERT_TRUE(forked.succeeded()) << fork_error.message;
  add_entry_growth_points(*forked.value(), probe, 256);
  add_entry_growth_points(*forked.value(), probe, 0);
  const InstrumentedCodeObject forked_result = forked.value()->patch();
  ASSERT_TRUE(forked_result.errors.empty()) << forked_result.errors.front();
  EXPECT_EQ(forked_result.elf_bytes, result.elf_bytes);
  ASSERT_EQ(forked_result.sites.size(), result.sites.size());
  for (const InstrumentedSite &site : forked_result.sites) {
    EXPECT_EQ(site.original_size, sizeof(uint32_t));
  }
}

TEST(InstrumentorDisjointEntries, UnspecifiedKernargSizesUseEachOriginalEntryMetadata) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_growth_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const bool second_metadata : {true, false}) {
    SCOPED_TRACE(second_metadata);
    std::vector<uint8_t> image = make_disjoint_entry_growth_image(second_metadata);
    const std::vector<KernelDescriptorInfo> original_kernels = entry_growth_kernels(image);
    ASSERT_EQ(original_kernels.size(), 2u);
    for (const KernelDescriptorInfo &kernel : original_kernels) {
      amdhsa::kernel_descriptor_t descriptor = kernel.descriptor;
      descriptor.kernarg_size = 0;
      std::memcpy(image.data() + kernel.descriptor_file_offset, &descriptor, sizeof(descriptor));
    }
    const std::vector<uint8_t> original = image;
    const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
    const AmdGpuCodeObject source(image.data(), image.size());
    InstrumentationOptions options;
    for (size_t index = 0; index < kernels.size(); ++index)
      options.entries.push_back(entry_growth_request(kernels[index], index));
    Instrumentor instrumentor(source, kArch, options);
    add_entry_growth_points(instrumentor, probe, kernels[0].entry_text_offset);
    add_entry_growth_points(instrumentor, probe, kernels[1].entry_text_offset);
    const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
    EXPECT_EQ(image, original);
    if (!second_metadata) {
      EXPECT_FALSE(result.errors.empty());
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_TRUE(result.entries.empty());
      EXPECT_TRUE(result.sites.empty());
      EXPECT_TRUE(result.patches.empty());
      continue;
    }
    ASSERT_TRUE(result.errors.empty()) << result.errors.front();
    ASSERT_EQ(result.entries.size(), 2u);
    const AmdGpuCodeObject prepared(result.elf_bytes.data(), result.elf_bytes.size());
    const std::optional<std::vector<KernargExtensionMetadata>> records =
        parse_kernarg_extension_metadata(
            test::section_bytes(prepared, kKernargExtensionMetadataSectionName));
    ASSERT_TRUE(records);
    ASSERT_EQ(records->size(), 2u);
    const std::vector<KernelDescriptorInfo> updated = entry_growth_kernels(result.elf_bytes);
    ASSERT_EQ(updated.size(), 2u);
    for (size_t index = 0; index < kernels.size(); ++index) {
      const uint32_t effective = index == 0 ? 16 : 32;
      const std::array payloads{kDbiEntryPayloadLayout};
      const std::optional<KernargExtensionLayout> layout =
          make_kernarg_extension_layout(effective, payloads);
      ASSERT_TRUE(layout);
      EXPECT_EQ(records->at(index).original_kernarg_size, effective);
      EXPECT_EQ(result.entries[index].resources.kernarg_bytes, layout->wrapper_size);
      EXPECT_EQ(updated[index].descriptor.kernarg_size, layout->wrapper_size);
      EXPECT_EQ(kernels[index].descriptor.kernarg_size, 0u);
    }
  }
}

TEST(InstrumentorDisjointEntries, Gfx1250RestoresSelectedPreloadsAndKeepsNativePreloads) {
  constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna5;
  std::vector<uint8_t> image = make_disjoint_entry_growth_image();
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  for (const KernelDescriptorInfo &kernel : kernels) {
    amdhsa::kernel_descriptor_t descriptor = kernel.descriptor;
    set_kernel_descriptor_user_sgpr_count(arch, descriptor, 4);
    RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, 2);
    descriptor.compute_pgm_rsrc2 |= amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y |
                                    amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z;
    std::memcpy(image.data() + kernel.descriptor_file_offset, &descriptor, sizeof(descriptor));
  }
  const std::vector<uint8_t> original = image;
  const std::vector<KernelDescriptorInfo> source_kernels = entry_growth_kernels(image);
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, arch);
  ASSERT_TRUE(ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_growth_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject source(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  InstrumentationOptions options;
  options.entries.push_back(entry_growth_request(source_kernels[0], 0));
  Instrumentor instrumentor(source, arch, options);
  add_entry_growth_points(instrumentor, probe, 0);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  const std::vector<KernelDescriptorInfo> updated = entry_growth_kernels(result.elf_bytes);
  ASSERT_EQ(updated.size(), 2u);
  EXPECT_EQ(kernarg_preload_length(updated[0].descriptor), 0u);
  EXPECT_EQ(kernel_descriptor_user_sgpr_count(arch, updated[0].descriptor), 2u);
  EXPECT_EQ(kernarg_preload_length(updated[1].descriptor), 2u);
  EXPECT_EQ(kernel_descriptor_user_sgpr_count(arch, updated[1].descriptor), 4u);
  EXPECT_EQ(updated[1].entry_text_offset, source_kernels[1].entry_text_offset);
  amdhsa::kernel_descriptor_t expected = source_kernels[1].descriptor;
  expected.kernel_code_entry_byte_offset = updated[1].descriptor.kernel_code_entry_byte_offset;
  EXPECT_EQ(std::memcmp(&expected, &updated[1].descriptor, sizeof(expected)), 0);
  EXPECT_EQ(image, original);
}

class PreloadTtmp7SeedPlugin final : public ExecutionPlugin {
public:
  static constexpr uint32_t kSeed = 0x12340056;
  explicit PreloadTtmp7SeedPlugin(uint64_t entry_pc)
      : ExecutionPlugin("preload_ttmp7_seed"), entry_pc_(entry_pc) {}
  void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &,
                                        amdgpu::Wavefront &wave) override {
    if (pc == entry_pc_ && wave.wg_id() == 2) {
      wave.set_ttmp(7, kSeed);
      ++mutations_;
    }
  }
  uint32_t mutations() const { return mutations_; }

private:
  uint64_t entry_pc_;
  uint32_t mutations_ = 0;
};

TEST(InstrumentorEntryPrologue,
     Gfx1250SoftwarePreloadReadsOriginalArgumentsAndPreservesTtmpInputs) {
  constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna5;
  std::vector<uint32_t> words;
  for (uint16_t index = 0; index < 26; ++index) {
    const util::FailureOr<uint32_t> move = build_v_mov_b32_src(32 + index, 2 + index, arch);
    ASSERT_TRUE(move.succeeded());
    words.push_back(move.value());
  }
  const util::FailureOr<uint32_t> yz_before =
      build_v_mov_b32_src(58, amdgpu::kTtmpSelectorFirst + 7, arch);
  const util::FailureOr<uint32_t> nop = build_s_nop(0, arch);
  const util::FailureOr<uint32_t> yz_after =
      build_v_mov_b32_src(59, amdgpu::kTtmpSelectorFirst + 7, arch);
  const util::FailureOr<uint32_t> x = build_v_mov_b32_src(62, amdgpu::kTtmpSelectorFirst + 9, arch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(arch);
  ASSERT_TRUE(yz_before.succeeded() && nop.succeeded() && yz_after.succeeded() && x.succeeded() &&
              end.succeeded());
  words.push_back(yz_before.value());
  const uint64_t before_offset = words.size() * sizeof(uint32_t);
  words.insert(words.end(), {nop.value(), yz_after.value(), x.value(), end.value()});
  std::vector<uint8_t> image =
      test::make_kernarg_kernel_elf(words, 0, EF_AMDGPU_MACH_AMDGCN_GFX1250, 176, true, 3, 0, 3);
  std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 1u);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 0;
  set_kernel_descriptor_user_sgpr_count(arch, descriptor, 28);
  RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, 26);
  descriptor.compute_pgm_rsrc2 |= amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X |
                                  amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y |
                                  amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z;
  std::memcpy(image.data() + kernels.front().descriptor_file_offset, &descriptor,
              sizeof(descriptor));
  image = with_resource_metadata(image, {{"test_kernel", 176, 32, 64, 0}});
  const std::vector<uint8_t> original = image;
  kernels = entry_growth_kernels(image);
  const util::FailureOr<uint32_t> capture = build_v_mov_b32_src(60, 259, arch);
  const util::FailureOr<uint32_t> capture_x = build_v_mov_b32_src(61, 258, arch);
  const util::FailureOr<uint32_t> clobber = build_s_mov_b32(2, 128, arch);
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, arch);
  ASSERT_TRUE(capture.succeeded() && capture_x.succeeded() && clobber.succeeded() &&
              ret.succeeded());
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "preload_probe", {capture.value(), capture_x.value(), clobber.value(), ret.value()},
      EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject source(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  InstrumentationOptions options;
  options.entries.push_back({.descriptor_file_offset = kernels.front().descriptor_file_offset,
                             .kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper,
                             .preservation = GuestStatePreservation::LiveRegisters,
                             .register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 64}});
  Instrumentor instrumentor(source, arch, options);
  for (const std::pair<InstrumentationKind, uint64_t> &point :
       {std::pair{InstrumentationKind::KernelEntry, uint64_t{0}},
        {InstrumentationKind::BeforeInst, before_offset},
        {InstrumentationKind::KernelExit, uint64_t{words.size() * 4 - 4}}})
    instrumentor.add_point(
        {.anchor_offset = point.second,
         .kind = point.first,
         .probe_obj = &probe,
         .probe_symbol = "preload_probe",
         .probe_args = {{.source = ProbeArgSource::LogBufferPtrLo},
                        {.source = ProbeArgSource::LogBufferPtrHi},
                        {.source = ProbeArgSource::EntryTtmp, .register_index = 9},
                        {.source = ProbeArgSource::EntrySgpr, .register_index = 2}}});
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.entries.size(), 1u);
  const std::vector<KernelDescriptorInfo> updated = entry_growth_kernels(result.elf_bytes);
  ASSERT_EQ(updated.size(), 1u);
  EXPECT_EQ(updated.front().descriptor.kernarg_preload, 0u);
  EXPECT_EQ(kernel_descriptor_user_sgpr_count(arch, updated.front().descriptor), 2u);
  EXPECT_EQ(image, original);
  const AmdGpuCodeObject prepared(result.elf_bytes.data(), result.elf_bytes.size());
  const std::vector<uint32_t> code = section_words(prepared, ".text");
  std::vector<uint32_t> arguments(44);
  for (uint32_t index = 0; index < arguments.size(); ++index)
    arguments[index] = 0x12340000u + index;
  const std::array payloads{kDbiEntryPayloadLayout};
  const std::optional<KernargExtensionLayout> layout = make_kernarg_extension_layout(176, payloads);
  ASSERT_TRUE(layout);
  std::vector<uint8_t> wrapper(layout->wrapper_size);
  const uint64_t original_pointer = 0x80000;
  const uint64_t context = 0x90000;
  const KernargExtensionPayloadWrite payload = {.data = &context, .size = sizeof(context)};
  // Distinct prefix bytes prove that the stub reloads through the original pointer.
  const std::vector<uint8_t> shadow(176, 0xee);
  ASSERT_TRUE(write_kernarg_extension_wrapper(wrapper, *layout, shadow.data(), original_pointer,
                                              std::span{&payload, 1}));
  test::DbiSim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize("cdna5", 32));
  sim.set_wave32_dispatch();
  sim.set_workgroup_count_x(3);
  sim.set_kernarg(std::move(wrapper)); // Matches the prepared two-user-SGPR/preload-zero protocol.
  sim.set_entry_offset(result.entries.front().prepared_entry_offset);
  auto seed = std::make_unique<PreloadTtmp7SeedPlugin>(
      test::DbiSim::KERNEL_ADDR + sizeof(amdhsa::kernel_descriptor_t) +
      result.entries.front().prepared_entry_offset);
  PreloadTtmp7SeedPlugin *seed_observer = seed.get();
  ASSERT_TRUE(sim.add_plugin(std::move(seed)));
  sim.write_memory(original_pointer, {reinterpret_cast<const uint8_t *>(arguments.data()),
                                      arguments.size() * sizeof(uint32_t)});
  std::vector<uint32_t> observed;
  for (uint32_t index = 0; index < 26; ++index)
    observed.push_back(32 + index);
  observed.insert(observed.end(), {58, 59, 60, 61, 62});
  const std::vector<std::vector<uint32_t>> values = sim.run_and_read_vgprs(code, 0, observed, 2);
  ASSERT_EQ(values.size(), observed.size());
  EXPECT_EQ(seed_observer->mutations(), 1u);
  for (size_t index = 0; index < values.size(); ++index) {
    ASSERT_EQ(values[index].size(), 32u);
    const uint32_t expected = index < 26    ? arguments[index]
                              : index < 28  ? PreloadTtmp7SeedPlugin::kSeed
                              : index == 28 ? arguments[0]
                                            : 2u;
    for (const uint32_t value : values[index])
      EXPECT_EQ(value, expected);
  }
}

TEST(InstrumentorDisjointEntries, LastEntryMetadataFailurePublishesNoPartialBatch) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_growth_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  const std::vector<uint8_t> image = make_disjoint_entry_growth_image(false);
  const AmdGpuCodeObject source(image.data(), image.size());
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  InstrumentationOptions options;
  for (size_t index = 0; index < kernels.size(); ++index) {
    options.entries.push_back(entry_growth_request(kernels[index], index));
  }
  Instrumentor instrumentor(source, kArch, options);
  add_entry_growth_points(instrumentor, probe, 0);
  add_entry_growth_points(instrumentor, probe, 256);
  const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_NE(result.errors.front().find("missing AMDHSA metadata"), std::string::npos);
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_TRUE(result.entries.empty());
  EXPECT_TRUE(result.sites.empty());
  EXPECT_TRUE(result.patches.empty());
}

TEST(InstrumentorDisjointEntries, DuplicateUnknownAndUnselectedOwnersFailClosed) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const std::vector<uint8_t> image = make_disjoint_entry_growth_image();
  const AmdGpuCodeObject source(image.data(), image.size());
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  for (const unsigned scenario : {0u, 1u, 2u, 3u}) {
    SCOPED_TRACE(scenario);
    InstrumentationOptions options;
    options.entries.push_back(entry_growth_request(kernels[0], 0));
    if (scenario == 0) {
      options.entries.push_back(options.entries.front());
    }
    if (scenario == 1) {
      options.entries.front().descriptor_file_offset += 1;
    }
    if (scenario == 3) {
      options.register_growth = OriginalRegisterCounts{.sgprs = 16, .vgprs = 8};
    }
    Instrumentor instrumentor(source, kArch, options);
    instrumentor.add_point_by_offset(scenario == 2 ? 256 : 0);
    const InstrumentedCodeObject result = instrumentor.patch();
    const std::array<std::string_view, 4> expected = {
        "entry request has an unknown or duplicate original descriptor",
        "entry request has an unknown or duplicate original descriptor",
        "instrumentation point has no unique selected entry owner",
        "explicit entry requests cannot be combined with legacy options"};
    ASSERT_EQ(result.errors.size(), 1u);
    EXPECT_EQ(result.errors.front(), expected[scenario]);
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.entries.empty());
    EXPECT_TRUE(result.sites.empty());
  }
}

TEST(InstrumentorDisjointEntries, AliasedEntriesAndCrossEntryBranchesAreRejected) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  for (const unsigned scenario : {0u, 1u, 2u, 3u}) {
    SCOPED_TRACE(scenario);
    std::vector<uint8_t> image = make_disjoint_entry_growth_image();
    std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
    ASSERT_EQ(kernels.size(), 2u);
    if (scenario == 0) {
      amdhsa::kernel_descriptor_t second = kernels[1].descriptor;
      second.kernel_code_entry_byte_offset -= 256;
      std::memcpy(image.data() + kernels[1].descriptor_file_offset, &second, sizeof(second));
    } else {
      // Include an unselected B transferring into selected A. Native scopes
      // need the same complete proof as the scope that owns the patch points.
      const util::FailureOr<uint32_t> branch =
          scenario == 3 ? build_s_setpc_b64(4, kArch)
                        : build_s_branch(scenario == 1 ? 63 : -65, kArch);
      ASSERT_TRUE(branch.succeeded());
      const AmdGpuCodeObject before(image.data(), image.size());
      const uint64_t instruction = scenario == 1 ? 0 : 256;
      std::memcpy(image.data() + before.text_sections().front()->sectionOffset() + instruction,
                  &branch.value(), sizeof(uint32_t));
    }
    const AmdGpuCodeObject source(image.data(), image.size());
    InstrumentationOptions options;
    options.entries.push_back(entry_growth_request(kernels[0], 0));
    Instrumentor instrumentor(source, kArch, options);
    instrumentor.add_point_by_offset(4);
    const InstrumentedCodeObject result = instrumentor.patch();
    const std::string_view expected =
        scenario == 0 ? "entry requests require distinct descriptors, entries and names"
                      : "entry requests require complete disjoint kernel scopes";
    ASSERT_EQ(result.errors.size(), 1u);
    EXPECT_EQ(result.errors.front(), expected);
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.entries.empty());
  }
}

TEST(InstrumentorDisjointEntries, NativeTextTailFallthroughCannotEnterAppendedCode) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  static_assert(nop.succeeded());
  ASSERT_TRUE(ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("entry_growth_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const bool unterminated : {false, true}) {
    SCOPED_TRACE(unterminated);
    std::vector<uint8_t> image = make_disjoint_entry_growth_image();
    const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
    ASSERT_EQ(kernels.size(), 2u);
    const AmdGpuCodeObject before(image.data(), image.size());
    const Section *text = before.text_sections().front();
    ASSERT_EQ(text->size(), kernels[1].entry_text_offset + 12);
    if (unterminated) {
      // A stays closed. Native B now consists only of three S_NOPs at the
      // exact .text tail, so appended probe code would become its fallthrough.
      const uint64_t last_word = text->sectionOffset() + text->size() - sizeof(uint32_t);
      std::memcpy(image.data() + last_word, &nop.value(), sizeof(uint32_t));
    }
    const AmdGpuCodeObject source(image.data(), image.size());
    if (unterminated) {
      std::unique_ptr<Decoder> decoder = Decoder::create(kArch);
      ASSERT_NE(decoder, nullptr);
      const std::array<uint64_t, 1> entries = {kernels[1].entry_text_offset};
      const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
          BasicBlock::build_reachable(source, *decoder, kArch, entries);
      ASSERT_TRUE(blocks.succeeded());
      ASSERT_EQ(blocks.value().size(), 1u);
      EXPECT_TRUE(blocks.value().front()->has_implicit_terminator());
      EXPECT_EQ(blocks.value().front()->successor_issue(), BasicBlock::SuccessorIssue::None);
    }
    InstrumentationOptions options;
    options.entries.push_back(entry_growth_request(kernels[0], 0));
    Instrumentor instrumentor(source, kArch, options);
    add_entry_growth_points(instrumentor, probe, kernels[0].entry_text_offset);
    const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
    if (!unterminated) {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      ASSERT_FALSE(result.elf_bytes.empty());
      const AmdGpuCodeObject prepared(result.elf_bytes.data(), result.elf_bytes.size());
      EXPECT_GT(prepared.text_sections().front()->size(), text->size());
      continue;
    }
    ASSERT_EQ(result.errors.size(), 1u);
    EXPECT_EQ(result.errors.front(), "entry requests require complete disjoint kernel scopes");
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.entries.empty());
    EXPECT_TRUE(result.sites.empty());
    EXPECT_TRUE(result.patches.empty());
  }
}

TEST(InstrumentorDisjointEntries, SimulatorEntryStorageRemainsSpecificAfterGuestClobbersKernargs) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const util::FailureOr<uint32_t> clobber_lo = build_s_mov_b32(0, 128, kArch);
  const util::FailureOr<uint32_t> clobber_hi = build_s_mov_b32(1, 128, kArch);
  const util::FailureOr<uint32_t> publish_lo = build_v_mov_b32_src(2, 256, kArch);
  const util::FailureOr<uint32_t> publish_hi = build_v_mov_b32_src(3, 257, kArch);
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(clobber_lo.succeeded() && clobber_hi.succeeded() && publish_lo.succeeded() &&
              publish_hi.succeeded() && ret.succeeded());
  std::vector<uint8_t> image = make_disjoint_entry_growth_image();
  const AmdGpuCodeObject before(image.data(), image.size());
  const uint64_t text_offset = before.text_sections().front()->sectionOffset();
  for (const uint64_t entry : {0u, 256u}) {
    std::memcpy(image.data() + text_offset + entry, &clobber_lo.value(), sizeof(uint32_t));
    std::memcpy(image.data() + text_offset + entry + 4, &clobber_hi.value(), sizeof(uint32_t));
  }
  const AmdGpuCodeObject source(image.data(), image.size());
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "entry_growth_probe", {publish_lo.value(), publish_hi.value(), ret.value()},
      EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  InstrumentationOptions options;
  for (size_t index = 0; index < kernels.size(); ++index) {
    EntryInstrumentationOptions request = entry_growth_request(kernels[index], index);
    request.preservation = GuestStatePreservation::LiveRegisters;
    options.entries.push_back(request);
  }
  Instrumentor instrumentor(source, kArch, options);
  for (const uint64_t entry : {0u, 256u}) {
    instrumentor.add_point({.anchor_offset = entry + 8,
                            .kind = InstrumentationKind::KernelExit,
                            .probe_obj = &probe,
                            .probe_symbol = "entry_growth_probe",
                            .probe_args = {{.source = ProbeArgSource::LogBufferPtrLo},
                                           {.source = ProbeArgSource::LogBufferPtrHi}}});
  }
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.entries.size(), 2u);
  const AmdGpuCodeObject prepared(result.elf_bytes.data(), result.elf_bytes.size());
  const std::vector<uint32_t> code = section_words(prepared, ".text");
  const std::array<uint64_t, 2> pointers = {0x123456785555AAA0ull, 0xCAFEBABE11223340ull};
  // DbiSim owns one dispatch; separate instances check B/A/B entry execution.
  // This does not replace the controlled-HSA one-load integration test.
  for (const size_t index : {1u, 0u, 1u}) {
    SCOPED_TRACE(index);
    const std::array<KernargExtensionPayloadLayout, 1> payloads{kDbiEntryPayloadLayout};
    const std::optional<KernargExtensionLayout> layout =
        make_kernarg_extension_layout(kernels[index].descriptor.kernarg_size, payloads);
    ASSERT_TRUE(layout);
    const std::vector<uint8_t> arguments(kernels[index].descriptor.kernarg_size, 0x5a);
    std::vector<uint8_t> wrapper(layout->wrapper_size);
    const KernargExtensionPayloadWrite payload = {.data = &pointers[index],
                                                  .size = sizeof(uint64_t)};
    ASSERT_TRUE(write_kernarg_extension_wrapper(wrapper, *layout, arguments.data(),
                                                0x100000 + index * 0x1000, std::span{&payload, 1}));
    test::DbiSim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize("cdna5", 32));
    sim.set_wave32_dispatch();
    sim.set_kernarg(std::move(wrapper));
    sim.set_entry_offset(result.entries[index].prepared_entry_offset);
    const std::vector<std::vector<uint32_t>> registers = sim.run_and_read_vgprs(code, 0, {2, 3});
    ASSERT_EQ(registers.size(), 2u);
    ASSERT_EQ(registers[0].size(), 32u);
    ASSERT_EQ(registers[1].size(), 32u);
    for (size_t lane = 0; lane < 32; ++lane) {
      EXPECT_EQ(registers[0][lane], static_cast<uint32_t>(pointers[index]));
      EXPECT_EQ(registers[1][lane], static_cast<uint32_t>(pointers[index] >> 32));
    }
  }
}

TEST(InstrumentorResources, EntrySnapshotsWithGrowthRespectOriginalOrdinaryRegisterBounds) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(nop.succeeded() && end.succeeded());
  // The metadata includes the six special SGPR slots and the accumulator
  // window. Neither supplies ordinary entry values, even when DBI grows the
  // allocation: s33/v3 are the last ordinary sources, while s34/v4 are not.
  const std::vector<uint8_t> image = test::with_resource_metadata(
      make_kernarg_kernel_elf({nop.value(), end.value()}, 0, EF_AMDGPU_MACH_AMDGCN_GFX950,
                              kTestKernargSize, false, /*granulated_sgpr_count=*/4),
      {{"test_kernel", kTestKernargSize, 40, 8, 0}});
  const std::vector<uint8_t> body = make_gfx950_probe_elf("snapshots", {kProbeSetpcS30S31});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const bool grow : {false, true}) {
    SCOPED_TRACE(grow);
    for (const ProbeArgValue source :
         {ProbeArgValue{.source = ProbeArgSource::EntrySgpr, .register_index = 33},
          ProbeArgValue{.source = ProbeArgSource::EntrySgpr, .register_index = 34},
          ProbeArgValue{.source = ProbeArgSource::EntryVgprLane0, .register_index = 3},
          ProbeArgValue{.source = ProbeArgSource::EntryVgprLane0, .register_index = 4}}) {
      SCOPED_TRACE(static_cast<int>(source.source));
      SCOPED_TRACE(source.register_index);
      InstrumentationOptions options;
      options.kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper;
      if (grow) {
        options.register_growth = OriginalRegisterCounts{.sgprs = 40, .vgprs = 8};
      }
      Instrumentor instrumentor(object, kArch, options);
      InstrumentationPoint point;
      point.probe_obj = &probe;
      point.probe_symbol = "snapshots";
      point.probe_args = {source};
      instrumentor.add_point(point);
      const InstrumentedCodeObject result = instrumentor.patch();
      if (source.register_index == 33 || source.register_index == 3) {
        ASSERT_TRUE(result.errors.empty()) << result.errors.front();
        EXPECT_FALSE(result.elf_bytes.empty());
      } else {
        EXPECT_FALSE(result.errors.empty());
        EXPECT_TRUE(result.elf_bytes.empty());
        EXPECT_TRUE(result.sites.empty());
        if (!result.errors.empty()) {
          EXPECT_NE(result.errors.front().find("entry"), std::string::npos)
              << result.errors.front();
        }
      }
    }
  }
}

TEST(InstrumentorResources, EntrySgprSnapshotIncludesEnabledInputsBeyondUsedRegisters) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(nop.succeeded() && end.succeeded());
  std::vector<uint8_t> image = test::with_resource_metadata(
      make_kernarg_kernel_elf({nop.value(), end.value()}, 0, EF_AMDGPU_MACH_AMDGCN_GFX950,
                              kTestKernargSize),
      {{"test_kernel", kTestKernargSize, 4, 4, 0}});
  const AmdGpuCodeObject original(image.data(), image.size());
  const Section *text = original.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, text->sectionOffset(), text->size());
  ASSERT_EQ(kernels.size(), 1u);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  set_kernel_descriptor_user_sgpr_count(kArch, descriptor, 16);
  descriptor.compute_pgm_rsrc2 |= amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X;
  std::memcpy(image.data() + kernels.front().descriptor_file_offset, &descriptor,
              sizeof(descriptor));
  const std::vector<uint8_t> body = make_gfx950_probe_elf("snapshots", {kProbeSetpcS30S31});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const uint16_t source : {16, 17}) {
    SCOPED_TRACE(source);
    InstrumentationOptions options;
    options.kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper;
    // Metadata can count only used registers while CP still initializes s16.
    options.register_growth = OriginalRegisterCounts{4, 4};
    Instrumentor instrumentor(object, kArch, options);
    InstrumentationPoint point;
    point.probe_obj = &probe;
    point.probe_symbol = "snapshots";
    point.probe_args = {{.source = ProbeArgSource::EntrySgpr, .register_index = source}};
    instrumentor.add_point(point);
    const InstrumentedCodeObject result = instrumentor.patch();
    if (source == 16) {
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_FALSE(result.elf_bytes.empty());
      const FailureOr<amdhsa::MetadataDocument> metadata =
          amdhsa::MetadataDocument::parse(result.elf_bytes);
      ASSERT_TRUE(metadata.succeeded());
      const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
      ASSERT_NE(entries, nullptr);
      ASSERT_EQ(entries->array.size(), 1u);
      EXPECT_EQ(entries->array[0].integer_field(".kernarg_segment_size"),
                result.resources.kernarg_bytes);
      EXPECT_EQ(entries->array[0].integer_field(".sgpr_count"), result.resources.sgprs);
      EXPECT_EQ(entries->array[0].integer_field(".vgpr_count"), result.resources.vgprs);
      EXPECT_EQ(entries->array[0].integer_field(".private_segment_fixed_size"), 0u);
    } else {
      ASSERT_FALSE(result.errors.empty());
      EXPECT_TRUE(result.elf_bytes.empty());
      EXPECT_NE(result.errors.front().find("entry SGPR capture"), std::string::npos);
    }
  }
}

TEST(InstrumentorResources, EntrySnapshotsRejectUndeclaredSourcesAndThirdValue) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(nop.succeeded() && end.succeeded());
  const std::vector<uint8_t> image = test::with_resource_metadata(
      make_kernarg_kernel_elf({nop.value(), end.value()}, 0, EF_AMDGPU_MACH_AMDGCN_GFX950,
                              kTestKernargSize, false, 5),
      {{"test_kernel", kTestKernargSize, 34, 4, 0}});
  const std::vector<uint8_t> body = make_gfx950_probe_elf("snapshots", {kProbeSetpcS30S31});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const std::vector<ProbeArgValue> &args :
       {std::vector<ProbeArgValue>{{.source = ProbeArgSource::EntrySgpr, .register_index = 34}},
        std::vector<ProbeArgValue>{
            {.source = ProbeArgSource::EntrySgpr, .register_index = UINT16_MAX}},
        std::vector<ProbeArgValue>{{.source = ProbeArgSource::EntryTtmp, .register_index = 16}},
        std::vector<ProbeArgValue>{
            {.source = ProbeArgSource::EntryTtmp, .register_index = UINT16_MAX}},
        std::vector<ProbeArgValue>{{.source = ProbeArgSource::EntryVgprLane0, .register_index = 4}},
        std::vector<ProbeArgValue>{
            {.source = ProbeArgSource::EntrySgpr, .register_index = 2},
            {.source = ProbeArgSource::EntryVgprLane0, .register_index = 0},
            {.source = ProbeArgSource::EntryVgprLane0, .register_index = 1}}}) {
    InstrumentationOptions options;
    options.kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper;
    options.register_growth = OriginalRegisterCounts{34, 4};
    Instrumentor instrumentor(object, kArch, options);
    InstrumentationPoint point;
    point.probe_obj = &probe;
    point.probe_symbol = "snapshots";
    point.probe_args = args;
    instrumentor.add_point(point);
    const InstrumentedCodeObject result = instrumentor.patch();
    ASSERT_FALSE(result.errors.empty());
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_NE(result.errors.front().find("entry"), std::string::npos) << result.errors.front();
  }
}

TEST(InstrumentorResources, EntryTtmpSnapshotsRejectPrivilegedSourcesOnGfx950) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(nop.succeeded() && end.succeeded());
  const std::vector<uint8_t> image = test::with_resource_metadata(
      make_kernarg_kernel_elf({nop.value(), end.value()}, 0, EF_AMDGPU_MACH_AMDGCN_GFX950,
                              kTestKernargSize),
      {{"test_kernel", kTestKernargSize, 4, 4, 0}});
  const std::vector<uint8_t> body = make_gfx950_probe_elf("snapshots", {kProbeSetpcS30S31});
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  InstrumentationOptions options;
  options.kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper;
  options.register_growth = OriginalRegisterCounts{4, 4};
  Instrumentor instrumentor(object, kArch, options);
  InstrumentationPoint point;
  point.probe_obj = &probe;
  point.probe_symbol = "snapshots";
  point.probe_args = {{.source = ProbeArgSource::EntryTtmp, .register_index = 8}};
  instrumentor.add_point(point);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_FALSE(result.errors.empty());
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_NE(result.errors.front().find("unprivileged TTMP reads"), std::string::npos)
      << result.errors.front();
}

TEST(InstrumentorResources, EntryTtmpSnapshotsUseTrapTemporaryIndices) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  const util::FailureOr<uint32_t> ret = build_s_setpc_b64(30, kArch);
  ASSERT_TRUE(nop.succeeded() && end.succeeded() && ret.succeeded());
  const std::vector<uint8_t> image = test::with_resource_metadata(
      make_kernarg_kernel_elf({nop.value(), end.value()}, 0, EF_AMDGPU_MACH_AMDGCN_GFX1250,
                              kTestKernargSize, true),
      {{"test_kernel", kTestKernargSize, 4, 4, 0}});
  const std::vector<uint8_t> body =
      test::make_amdgpu_probe_elf("snapshots", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject object(image.data(), image.size());
  const AmdGpuCodeObject probe(body.data(), body.size());
  InstrumentationOptions options;
  options.kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper;
  options.register_growth = OriginalRegisterCounts{4, 4};
  Instrumentor instrumentor(object, kArch, options);
  InstrumentationPoint point;
  point.probe_obj = &probe;
  point.probe_symbol = "snapshots";
  // The ordinary SGPR allocation does not bound trap-temporary indices.
  point.probe_args = {{.source = ProbeArgSource::EntryTtmp, .register_index = 15}};
  instrumentor.add_point(point);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  EXPECT_FALSE(result.elf_bytes.empty());

  const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  const std::optional<uint64_t> entry = test::patched_entry_text_offset(patched);
  ASSERT_TRUE(entry);
  const std::vector<uint32_t> words = section_words(patched, ".text");
  const std::unique_ptr<Decoder> decoder = Decoder::create(kArch);
  ASSERT_NE(decoder, nullptr);
  size_t captures = 0;
  for (size_t offset = *entry / sizeof(uint32_t); offset < words.size();) {
    DecodeResult decoded = decoder->decode_window(std::span(words).subspan(offset));
    ASSERT_TRUE(decoded.succeeded());
    const std::unique_ptr<Instruction> instruction = std::move(decoded).value();
    if (instruction->mnemonic() == "s_branch") {
      break;
    }
    const Operand *source = instruction->src_operand(0);
    const std::optional<RegisterRef> source_register =
        source != nullptr ? source->to_register_ref() : std::nullopt;
    if (instruction->mnemonic() == "s_mov_b32" && source_register &&
        source_register->cls == RegClass::TTMP) {
      EXPECT_EQ(source_register->index, 15u);
      EXPECT_EQ(source_register->width, 1u);
      EXPECT_EQ(source->encoding_value(), amdgpu::kTtmpSelectorFirst + 15);
      ++captures;
    }
    offset += instruction->size() / sizeof(uint32_t);
  }
  EXPECT_EQ(captures, 1u);
}

std::vector<uint32_t> boundary_pc_flow_words() {
  const auto sop1 = [](uint16_t op, uint8_t dst, uint8_t src) {
    return cdna5::build_sop1(op, {.ssrc0 = src, .sdst = dst})[0];
  };
  const auto sop2 = [](uint16_t op, uint8_t dst, uint8_t a, uint8_t b) {
    return cdna5::build_sop2(op, {.ssrc0 = a, .ssrc1 = b, .sdst = dst})[0];
  };
  return {
      cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 135, .vdst = 20})[0], // 0: v20=7.
      sop1(cdna5::kSGetPcI64Sop1, 12, 0),                                   // 4: leaf64.
      sop2(cdna5::kSAddCoI32Sop2, 8, 255, 132),
      52,
      sop2(cdna5::kSAddCoU32Sop2, 12, 12, 8),
      sop2(cdna5::kSAddCoCiU32Sop2, 13, 13, 128),
      sop1(cdna5::kSSwapPcI64Sop1, 24, 12), // 24: first call.
      sop1(cdna5::kSSwapPcI64Sop1, 24, 12), // 28: same target reused.
      sop1(cdna5::kSGetPcI64Sop1, 16, 0),   // 32: exit60.
      sop2(cdna5::kSAddCoI32Sop2, 10, 255, 132),
      20,
      sop2(cdna5::kSAddCoU32Sop2, 16, 16, 10),
      sop2(cdna5::kSAddCoCiU32Sop2, 17, 17, 128),
      sop1(cdna5::kSSetPcI64Sop1, 0, 16),                                   // 52: long jump.
      cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 128, .vdst = 20})[0], // 56: skipped.
      cdna5::build_sopp(cdna5::kSEndpgmSopp)[0],                            // 60: true exit.
      cdna5::build_vop2(cdna5::kVAddNcU32Vop2,
                        {.src0 = 131, .vsrc1 = 20, .vdst = 20})[0], // 64: leaf adds3.
      sop1(cdna5::kSSetPcI64Sop1, 0, 24),                           // 68: leaf return.
  };
}

std::vector<uint8_t> boundary_pc_flow_image(std::vector<uint32_t> words = boundary_pc_flow_words(),
                                            bool shared_leaf = false) {
  words.resize(64, cdna5::build_sopp(cdna5::kSNopSopp)[0]);
  words.push_back(cdna5::build_sopp(cdna5::kSEndpgmSopp)[0]);
  if (shared_leaf) {
    words[3] = 500; // A's get-PC at4 targets the common leaf at512.
    words[16] = cdna5::build_sopp(cdna5::kSNopSopp)[0];
    words[17] = cdna5::build_sopp(cdna5::kSNopSopp)[0];
    words.resize(128, cdna5::build_sopp(cdna5::kSNopSopp)[0]);
    const std::vector<uint32_t> first = boundary_pc_flow_words();
    std::copy(first.begin() + 1, first.begin() + 7, words.begin() + 64);
    words[66] = 248; // B's get-PC at256 also targets512.
    words[70] = cdna5::build_sopp(cdna5::kSEndpgmSopp)[0];
    words.push_back(first[16]);
    words.push_back(first[17]);
  }
  std::vector<uint8_t> image =
      make_amdgpu_two_kernel_elf(words, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX1250, {true, true});
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  if (kernels.size() != 2)
    return {};
  for (size_t index = 0; index < kernels.size(); ++index) {
    amdhsa::kernel_descriptor_t descriptor = kernels[index].descriptor;
    descriptor.kernel_code_entry_byte_offset += index * 256;
    descriptor.kernarg_size = 16;
    RJ_AMDHSA_BITS_SET(descriptor.kernel_code_properties,
                       amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
    set_kernel_descriptor_user_sgpr_count(IsaFamily::Cdna5, descriptor, 2);
    RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc1,
                       amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, 1);
    std::memcpy(image.data() + kernels[index].descriptor_file_offset, &descriptor,
                sizeof(descriptor));
  }
  return with_resource_metadata(image,
                                {{"test_kernel0", 16, 32, 32, 0}, {"test_kernel1", 16, 32, 32, 0}});
}

EntryInstrumentationOptions boundary_pc_request(const KernelDescriptorInfo &kernel) {
  return {.descriptor_file_offset = kernel.descriptor_file_offset,
          .kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper,
          .preservation = GuestStatePreservation::DeclaredRegisters,
          .register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 32}};
}

void add_boundary_pc_points(Instrumentor &instrumentor, const AmdGpuCodeObject &probe,
                            uint64_t entry, uint64_t exit) {
  for (const std::pair<InstrumentationKind, uint64_t> &point :
       {std::pair{InstrumentationKind::KernelEntry, entry},
        {InstrumentationKind::KernelExit, exit}})
    instrumentor.add_point({.anchor_offset = point.second,
                            .kind = point.first,
                            .probe_obj = &probe,
                            .probe_symbol = "boundary_probe",
                            .probe_args = {{.source = ProbeArgSource::LogBufferPtrLo},
                                           {.source = ProbeArgSource::LogBufferPtrHi}}});
}

TEST(InstrumentorDisjointEntries, LeafReloadInvalidatesComputedExitUntilRebuilt) {
  constexpr IsaFamily arch = IsaFamily::Cdna5;
  const FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(16, 0, 0, arch);
  const FailureOr<uint32_t> wait = build_wait_scalar_loads_complete(arch);
  const FailureOr<uint32_t> ret = build_s_setpc_b64(30, arch);
  ASSERT_TRUE(load.succeeded() && wait.succeeded() && ret.succeeded());
  const std::vector<uint8_t> body =
      make_amdgpu_probe_elf("boundary_probe", {ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const bool rebuild : {false, true}) {
    SCOPED_TRACE(rebuild);
    std::vector<uint32_t> words = boundary_pc_flow_words();
    if (!rebuild) {
      // Move the exit builder ahead of both calls. The jump at +52 still targets
      // +60 according to discovery, but the leaf now supplies its actual address.
      std::rotate(words.begin() + 6, words.begin() + 8, words.begin() + 13);
      words[8] = 28; // get-PC at +24 gives 28 + (28 + 4) = 60.
    }
    // Replace the leaf's add with a kernarg reload into s[16:17], keeping its return.
    words[16] = load.value()[0];
    words.insert(words.begin() + 17, {load.value()[1], wait.value()});
    const std::vector<uint8_t> image = boundary_pc_flow_image(std::move(words));
    const AmdGpuCodeObject source(image.data(), image.size());
    const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
    ASSERT_EQ(kernels.size(), 2u);
    InstrumentationOptions options;
    options.entries.push_back(boundary_pc_request(kernels[0]));
    Instrumentor instrumentor(source, arch, options);
    add_boundary_pc_points(instrumentor, probe, 0, 60);
    const Instrumentor::ValidationResult validation = instrumentor.validate_points();
    const InstrumentedCodeObject result = instrumentor.patch();
    if (rebuild) {
      ASSERT_TRUE(validation.errors.empty()) << validation.errors.front();
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_EQ(validation.sites.size(), 2u);
      EXPECT_EQ(result.sites.size(), 2u);
    } else {
      EXPECT_EQ(validation.errors, (std::vector<std::string>{
                                       "entry requests require complete disjoint kernel scopes"}));
      EXPECT_EQ(result.errors, validation.errors);
      EXPECT_TRUE(validation.sites.empty());
      EXPECT_TRUE(result.sites.empty());
      EXPECT_TRUE(result.elf_bytes.empty());
    }
  }
}

TEST(InstrumentorDisjointEntries, ClosedPcAndCallFreeEntriesValidateAndPatchIndependently) {
  constexpr IsaFamily arch = IsaFamily::Cdna5;
  const std::vector<uint8_t> image = boundary_pc_flow_image();
  const AmdGpuCodeObject source(image.data(), image.size());
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  const FailureOr<uint32_t> clobber = build_v_mov_b32_src(20, 128, arch);
  const FailureOr<uint32_t> ret = build_s_setpc_b64(30, arch);
  ASSERT_TRUE(clobber.succeeded() && ret.succeeded());
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "boundary_probe", {clobber.value(), ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  // The call-free kernel consists of just s_endpgm, so both kinds share offset 256.
  constexpr std::array<uint64_t, 2> exits = {60, 256};
  for (const std::vector<size_t> &selected :
       {std::vector<size_t>{0}, std::vector<size_t>{1}, std::vector<size_t>{0, 1}}) {
    SCOPED_TRACE(::testing::PrintToString(selected));
    InstrumentationOptions options;
    for (const size_t index : selected)
      options.entries.push_back(boundary_pc_request(kernels[index]));
    Instrumentor instrumentor(source, arch, options);
    for (const size_t index : selected)
      add_boundary_pc_points(instrumentor, probe, kernels[index].entry_text_offset, exits[index]);
    const Instrumentor::ValidationResult validation = instrumentor.validate_points();
    const InstrumentedCodeObject result = instrumentor.patch();
    ASSERT_TRUE(validation.errors.empty()) << validation.errors.front();
    ASSERT_TRUE(result.errors.empty()) << result.errors.front();
    ASSERT_EQ(validation.sites.size(), 2 * selected.size());
    ASSERT_EQ(result.entries.size(), selected.size());
    ASSERT_EQ(result.sites.size(), 2 * selected.size());
    for (size_t position = 0; position < selected.size(); ++position) {
      const size_t index = selected[position];
      const InstrumentedEntry &entry = result.entries[position];
      EXPECT_EQ(entry.original_descriptor_offset, kernels[index].descriptor_file_offset);
      ASSERT_EQ(entry.sites.size(), 2u);
      const uint64_t start = kernels[index].entry_text_offset;
      EXPECT_EQ(validation.sites[2 * position].kind, InstrumentationKind::KernelEntry);
      EXPECT_EQ(validation.sites[2 * position].anchor_offset, start);
      EXPECT_EQ(validation.sites[2 * position + 1].kind, InstrumentationKind::KernelExit);
      EXPECT_EQ(validation.sites[2 * position + 1].anchor_offset, exits[index]);
      EXPECT_EQ(entry.sites[0].kind, InstrumentationKind::KernelEntry);
      EXPECT_EQ(entry.sites[0].original_offset, start);
      EXPECT_EQ(entry.sites[1].kind, InstrumentationKind::KernelExit);
      EXPECT_EQ(entry.sites[1].original_offset, exits[index]);
    }
  }
}

class BoundaryPcTrace final : public ExecutionPlugin {
public:
  BoundaryPcTrace(uint64_t probe_offset, std::vector<uint64_t> &visits)
      : ExecutionPlugin("boundary_pc_trace"), probe_offset_(probe_offset), visits_(visits) {}

  bool requires_serial_hot_hooks() const override { return true; }
  void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &,
                                        amdgpu::Wavefront &) override {
    const uint64_t offset = pc - test::DbiSim::KERNEL_ADDR - sizeof(amdhsa::kernel_descriptor_t);
    if (offset == probe_offset_ || offset == 0 || offset == 60)
      visits_.push_back(offset);
  }

private:
  uint64_t probe_offset_;
  std::vector<uint64_t> &visits_;
};

TEST(InstrumentorDisjointEntries, ClosedPcBoundaryCallbacksKeepTargetsAndNumericalReturns) {
  constexpr IsaFamily arch = IsaFamily::Cdna5;
  const std::vector<uint8_t> image = boundary_pc_flow_image();
  ASSERT_FALSE(image.empty());
  const std::vector<uint8_t> original = image;
  const AmdGpuCodeObject source(image.data(), image.size());
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  test::DbiSim original_sim;
  ASSERT_NO_FATAL_FAILURE(original_sim.initialize("cdna5", 32));
  original_sim.set_wave32_dispatch();
  original_sim.set_kernarg(std::vector<uint8_t>(16));
  const std::vector<uint32_t> original_values =
      original_sim.run_and_read_vgpr(section_words(source, ".text"), 0, 20);
  ASSERT_EQ(original_values.size(), 32u);
  for (const uint32_t value : original_values)
    ASSERT_EQ(value, 13u);
  const FailureOr<uint32_t> clobber = build_v_mov_b32_src(20, 128, arch);
  const FailureOr<uint32_t> ret = build_s_setpc_b64(30, arch);
  ASSERT_TRUE(clobber.succeeded() && ret.succeeded());
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "boundary_probe", {clobber.value(), ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  InstrumentationOptions options;
  options.entries.push_back(boundary_pc_request(kernels[0]));
  Instrumentor instrumentor(source, arch, options);
  add_boundary_pc_points(instrumentor, probe, 0, 60);
  const InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.entries.size(), 1u);
  ASSERT_EQ(result.sites.size(), 2u);
  ASSERT_EQ(result.patches.size(), 2u);
  const uint64_t probe_offset = result.patches.front().probe_target_offset;
  ASSERT_EQ(result.patches.back().probe_target_offset, probe_offset);
  const AmdGpuCodeObject prepared(result.elf_bytes.data(), result.elf_bytes.size());
  const Section &old_text = *source.text_sections().front();
  const Section &new_text = *prepared.text_sections().front();
  EXPECT_EQ(new_text.vaddr(), old_text.vaddr());
  EXPECT_EQ(std::memcmp(new_text.data(), old_text.data(), 60), 0);
  EXPECT_EQ(std::memcmp(new_text.data() + 64, old_text.data() + 64, old_text.size() - 64), 0);
  const std::vector<KernelDescriptorInfo> updated = entry_growth_kernels(result.elf_bytes);
  ASSERT_EQ(updated.size(), 2u);
  EXPECT_EQ(updated[1].entry_text_offset, 256u);
  amdhsa::kernel_descriptor_t native = kernels[1].descriptor;
  native.kernel_code_entry_byte_offset = updated[1].descriptor.kernel_code_entry_byte_offset;
  EXPECT_EQ(std::memcmp(&native, &updated[1].descriptor, sizeof(native)), 0);
  EXPECT_EQ(image, original);
  const std::array payloads{kDbiEntryPayloadLayout};
  const std::optional<KernargExtensionLayout> layout = make_kernarg_extension_layout(16, payloads);
  ASSERT_TRUE(layout);
  std::vector<uint8_t> wrapper(layout->wrapper_size);
  const std::array<uint8_t, 16> arguments{};
  const uint64_t context = 0x90000;
  const KernargExtensionPayloadWrite payload = {.data = &context, .size = sizeof(context)};
  ASSERT_TRUE(write_kernarg_extension_wrapper(wrapper, *layout, arguments.data(), 0x80000,
                                              std::span{&payload, 1}));
  std::vector<uint64_t> visits;
  test::DbiSim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize("cdna5", 32));
  ASSERT_TRUE(sim.add_plugin(std::make_unique<BoundaryPcTrace>(probe_offset, visits)));
  sim.set_wave32_dispatch();
  sim.set_kernarg(std::move(wrapper));
  sim.set_entry_offset(result.entries.front().prepared_entry_offset);
  const std::vector<uint32_t> values =
      sim.run_and_read_vgpr(section_words(prepared, ".text"), 0, 20);
  EXPECT_EQ(visits, (std::vector<uint64_t>{probe_offset, 0, 60, probe_offset}));
  ASSERT_EQ(values.size(), 32u);
  for (const uint32_t value : values)
    EXPECT_EQ(value, 13u);
}

TEST(InstrumentorDisjointEntries, ClosedPcOwnersDeriveBoundaryOnlyInstrumentation) {
  const std::vector<uint8_t> image = boundary_pc_flow_image();
  ASSERT_FALSE(image.empty());
  const AmdGpuCodeObject source(image.data(), image.size());
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  for (const InstrumentationKind kind :
       {InstrumentationKind::BeforeInst, InstrumentationKind::AfterInst}) {
    SCOPED_TRACE(static_cast<unsigned>(kind));
    Instrumentor instrumentor(
        source, IsaFamily::Cdna5,
        {.register_growth = std::nullopt,
         .entries = {{.descriptor_file_offset = kernels[0].descriptor_file_offset,
                      .register_growth = std::nullopt}}});
    instrumentor.add_point(
        {.anchor_offset = 0, .kind = kind, .probe_symbol = {}, .probe_args = {}});
    const InstrumentedCodeObject result = instrumentor.patch();
    ASSERT_EQ(result.errors.size(), 1u);
    EXPECT_NE(result.errors.front().find("boundary callbacks only"), std::string::npos);
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.entries.empty());
    EXPECT_TRUE(result.sites.empty());
  }
}

TEST(InstrumentorDisjointEntries, ClosedPcLeavesCannotBeSharedWithANativeOwner) {
  const std::vector<uint8_t> image = boundary_pc_flow_image(boundary_pc_flow_words(), true);
  ASSERT_FALSE(image.empty());
  const AmdGpuCodeObject source(image.data(), image.size());
  const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
  ASSERT_EQ(kernels.size(), 2u);
  Instrumentor instrumentor(
      source, IsaFamily::Cdna5,
      {.register_growth = std::nullopt,
       .entries = {{.descriptor_file_offset = kernels[0].descriptor_file_offset,
                    .register_growth = std::nullopt}}});
  instrumentor.add_point({.anchor_offset = 0,
                          .kind = InstrumentationKind::KernelEntry,
                          .probe_symbol = {},
                          .probe_args = {}});
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_EQ(result.errors.size(), 1u);
  EXPECT_EQ(result.errors.front(), "entry requests require complete disjoint kernel scopes");
  EXPECT_TRUE(result.elf_bytes.empty());
  EXPECT_TRUE(result.entries.empty());
}

TEST(InstrumentorDisjointEntries, QualifiedPcCallsRetainNonzeroAndAmbiguousBankRefusals) {
  constexpr IsaFamily arch = IsaFamily::Cdna5;
  const FailureOr<uint32_t> ret = build_s_setpc_b64(30, arch);
  const FailureOr<uint32_t> clobber = build_v_mov_b32_src(20, 128, arch);
  ASSERT_TRUE(ret.succeeded() && clobber.succeeded());
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "bank_probe", {clobber.value(), ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  for (const bool ambiguous : {false, true}) {
    SCOPED_TRACE(ambiguous);
    std::vector<uint8_t> image = boundary_pc_flow_image();
    ASSERT_FALSE(image.empty());
    const AmdGpuCodeObject before(image.data(), image.size());
    const size_t text = before.text_sections().front()->sectionOffset();
    const uint32_t bank = cdna5::build_sopp(cdna5::kSSetVgprMsbSopp, {.simm16 = 1})[0];
    const uint32_t leaf_return = cdna5::build_sop1(cdna5::kSSetPcI64Sop1, {.ssrc0 = 24})[0];
    if (ambiguous) {
      // One returning path keeps bank0; the other returns with SRC0 bank1.
      const uint32_t branch = cdna5::build_sopp(cdna5::kSCbranchScc1Sopp, {.simm16 = 3})[0];
      std::memcpy(image.data() + text + 64, &branch, 4);
      std::memcpy(image.data() + text + 68, &bank, 4);
      std::memcpy(image.data() + text + 72, &leaf_return, 4);
      std::memcpy(image.data() + text + 80, &leaf_return, 4);
    } else {
      std::memcpy(image.data() + text + 64, &bank, 4);
    }
    const AmdGpuCodeObject source(image.data(), image.size());
    const std::vector<KernelDescriptorInfo> kernels = entry_growth_kernels(image);
    ASSERT_EQ(kernels.size(), 2u);
    InstrumentationOptions options;
    options.entries.push_back(
        {.descriptor_file_offset = kernels[0].descriptor_file_offset,
         .kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper,
         .preservation = GuestStatePreservation::DeclaredRegisters,
         .register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 32}});
    Instrumentor instrumentor(source, arch, options);
    instrumentor.add_point({.anchor_offset = 60,
                            .kind = InstrumentationKind::KernelExit,
                            .probe_obj = &probe,
                            .probe_symbol = "bank_probe",
                            .probe_args = {{.source = ProbeArgSource::LogBufferPtrLo},
                                           {.source = ProbeArgSource::LogBufferPtrHi}}});
    const InstrumentedCodeObject result = instrumentor.patch();
    ASSERT_EQ(result.errors.size(), 1u);
    if (ambiguous) {
      EXPECT_EQ(result.errors.front(),
                "gfx1250 probe bodies are not analyzable: MODE.VGPR_MSB at the instrumentation "
                "site is unknown, so encoded vector operands do not identify physical VGPRs");
    } else {
      EXPECT_EQ(result.errors.front(),
                "gfx1250 probe bodies are not analyzable: MODE.VGPR_MSB at the instrumentation "
                "site is unknown, so encoded vector operands do not identify physical VGPRs");
    }
    EXPECT_TRUE(result.elf_bytes.empty());
    EXPECT_TRUE(result.entries.empty());
  }
}

TEST(InstrumentorDisjointEntries, LegacyCallPathStillNeedsItsOriginalBankAdmission) {
  constexpr IsaFamily arch = IsaFamily::Cdna5;
  const std::vector<uint8_t> image = with_resource_metadata(
      test::make_kernarg_kernel_elf(boundary_pc_flow_words(), 0, EF_AMDGPU_MACH_AMDGCN_GFX1250, 16,
                                    true, 3, 0, 1),
      {{"test_kernel", 16, 32, 32, 0}});
  const AmdGpuCodeObject source(image.data(), image.size());
  const FailureOr<uint32_t> ret = build_s_setpc_b64(30, arch);
  const FailureOr<uint32_t> clobber = build_v_mov_b32_src(20, 128, arch);
  ASSERT_TRUE(ret.succeeded() && clobber.succeeded());
  const std::vector<uint8_t> body = make_amdgpu_probe_elf(
      "legacy_bank_probe", {clobber.value(), ret.value()}, EF_AMDGPU_MACH_AMDGCN_GFX1250);
  const AmdGpuCodeObject probe(body.data(), body.size());
  Instrumentor instrumentor(source, arch,
                            {.kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper,
                             .preservation = GuestStatePreservation::DeclaredRegisters,
                             .register_growth = OriginalRegisterCounts{.sgprs = 32, .vgprs = 32}});
  instrumentor.add_point({.anchor_offset = 60,
                          .kind = InstrumentationKind::KernelExit,
                          .probe_obj = &probe,
                          .probe_symbol = "legacy_bank_probe",
                          .probe_args = {{.source = ProbeArgSource::LogBufferPtrLo},
                                         {.source = ProbeArgSource::LogBufferPtrHi}}});
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_EQ(result.errors.size(), 1u);
  EXPECT_NE(result.errors.front().find("MODE.VGPR_MSB"), std::string::npos)
      << result.errors.front();
  EXPECT_TRUE(result.elf_bytes.empty());
}

} // namespace
} // namespace rocjitsu
