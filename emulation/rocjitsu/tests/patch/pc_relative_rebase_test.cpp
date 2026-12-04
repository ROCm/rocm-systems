// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// patch() grows .text, which moves every allocated section after it. A getpc chain that addresses
// such data has no ELF relocation, so patch() rewrites its literals.

#include "../amdgpu_elf_test_support.h"
#include "../amdhsa_metadata_test_util.h"
#include "../dbi_test_util.h"
#include "../elf_test_support.h"
#include "../instrumentor_test_access.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/builders/smem_builders.h"
#include "rocjitsu/code/patch/instrumentor.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

namespace rocjitsu {
namespace {

constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
// make_amdgpu_kernel_elf places .text here and .rodata one load alignment past its end.
constexpr uint64_t kTextVaddr = 0x1100;
constexpr uint64_t kLoadAlign = 0x1000;
constexpr uint64_t kLowLiteral = 8;
constexpr uint64_t kHighLiteral = 16;
constexpr uint64_t kLoad = 20;
constexpr uint16_t kLiteralOperand = 255;

[[nodiscard]] std::optional<uint64_t> section_vaddr(const AmdGpuCodeObject &object,
                                                    std::string_view name) {
  for (const std::unique_ptr<Section> &section : object.all_sections()) {
    if (section->name() == name) {
      return section->vaddr();
    }
  }
  return std::nullopt;
}

[[nodiscard]] uint32_t text_word(const AmdGpuCodeObject &object, uint64_t offset) {
  uint32_t word = 0;
  std::memcpy(&word, object.text_sections().front()->data() + offset, sizeof(word));
  return word;
}

// getpc s[4:5]; s_add_u32 s4, lo; s_addc_u32 s5, hi; s_load_dwordx2 s[6:7], s[4:5]; s_endpgm.
// The chain addresses the start of .rodata, so the delta is computed from the source layout.
[[nodiscard]] std::vector<uint8_t> make_rodata_chain_kernel() {
  const util::FailureOr<uint32_t> getpc = build_s_getpc_b64(4, kArch);
  const util::FailureOr<uint32_t> low = build_s_add_u32(4, 4, kLiteralOperand, kArch);
  const util::FailureOr<uint32_t> high = build_s_addc_u32(5, 5, kLiteralOperand, kArch);
  const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(6, 4, 0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  EXPECT_TRUE(getpc.succeeded() && low.succeeded() && high.succeeded() && load.succeeded() &&
              end.succeeded());
  constexpr uint64_t kTextSize = 8 * sizeof(uint32_t);
  const uint64_t delta = (kTextVaddr + kTextSize + kLoadAlign) - (kTextVaddr + sizeof(uint32_t));
  const std::vector<uint32_t> words = {getpc.value(),
                                       low.value(),
                                       static_cast<uint32_t>(delta),
                                       high.value(),
                                       static_cast<uint32_t>(delta >> 32),
                                       load.value()[0],
                                       load.value()[1],
                                       end.value()};
  return test::with_descriptor_metadata(
      test::make_amdgpu_kernel_elf(words, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX950), kArch);
}

TEST(PcRelativeRebase, FindsTheDataChainsItCanRebase) {
  const std::vector<uint8_t> image = make_rodata_chain_kernel();
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  Instrumentor instrumentor(source, kArch);
  const PcDataReferences &found = InstrumentorTestAccess::pc_data_references(instrumentor);
  ASSERT_EQ(found.references.size(), 1u);
  const PcDataReferences::Reference &reference = found.references.front();
  EXPECT_EQ(reference.getpc_offset, 0u);
  EXPECT_EQ(reference.target_vaddr, section_vaddr(source, ".rodata"));
  EXPECT_EQ(reference.literals.form, PcLiteralForm::SplitAdd);
  EXPECT_EQ(reference.literals.low_offset, kLowLiteral);
  EXPECT_EQ(reference.literals.high_offset, kHighLiteral);
}

TEST(PcRelativeRebase, ForksOfAColdSeedShareOneAnalysis) {
  const std::vector<uint8_t> image = make_rodata_chain_kernel();
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  Instrumentor seed(source, kArch);
  TextEditError error;
  FailureOr<std::unique_ptr<Instrumentor>> first = seed.fork(error);
  ASSERT_TRUE(first.succeeded()) << error.message;
  FailureOr<std::unique_ptr<Instrumentor>> second = seed.fork(error);
  ASSERT_TRUE(second.succeeded()) << error.message;
  const PcDataReferences *shared = &InstrumentorTestAccess::pc_data_references(*first.value());
  EXPECT_EQ(&InstrumentorTestAccess::pc_data_references(*second.value()), shared);
  EXPECT_EQ(&InstrumentorTestAccess::pc_data_references(seed), shared);
}

// RDNA4 linkers zero-fill the alignment between sized functions. The zero word sits between the two
// functions, or else inside the second, which builds a .rodata address with
// getpc; s_add_co_u32 lo; s_add_co_ci_u32 hi.
[[nodiscard]] std::vector<uint8_t> make_rdna4_chain_after_zero_word(bool between_functions) {
  constexpr rocjitsu::IsaFamily kRdna4 = rocjitsu::IsaFamily::Rdna4;
  const uint32_t getpc = build_s_getpc_b64(4, kRdna4).value();
  const uint32_t low = build_s_add_u32(4, 4, kLiteralOperand, kRdna4).value();
  const uint32_t high = build_s_addc_u32(5, 5, kLiteralOperand, kRdna4).value();
  const uint32_t end = build_s_endpgm(kRdna4).value();
  // The helper places .rodata one load alignment past the 8-byte-aligned end of .text.
  constexpr uint64_t kTextSize = 9 * sizeof(uint32_t);
  constexpr uint64_t kGetpcNext = kTextVaddr + 3 * sizeof(uint32_t);
  const uint64_t delta = ((kTextVaddr + kTextSize + 7) & ~uint64_t{7}) + kLoadAlign - kGetpcNext;
  const std::vector<uint32_t> words =
      between_functions ? std::vector<uint32_t>{end,
                                                0,
                                                getpc,
                                                low,
                                                static_cast<uint32_t>(delta),
                                                high,
                                                static_cast<uint32_t>(delta >> 32),
                                                end,
                                                end}
                        : std::vector<uint32_t>{end,
                                                end,
                                                getpc,
                                                low,
                                                static_cast<uint32_t>(delta),
                                                high,
                                                static_cast<uint32_t>(delta >> 32),
                                                0,
                                                end};
  std::vector<uint8_t> image =
      test_support::make_minimal_amdgpu_elf_with_two_kernels_and_function_pointers(
          words, 2,
          {{.offset_word = 0, .words = 1}, {.offset_word = 2, .words = words.size() - 2}});
  Elf64_Ehdr header = test_support::read_elf_struct_for_test<Elf64_Ehdr>(image, 0);
  header.e_flags = EF_AMDGPU_MACH_AMDGCN_GFX1201;
  test_support::write_elf_struct_for_test(image, 0, header);
  return image;
}

TEST(PcRelativeRebase, FindsDataChainsPastRdna4FunctionAlignment) {
  const std::vector<uint8_t> image = make_rdna4_chain_after_zero_word(/*between_functions=*/true);
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  Instrumentor instrumentor(source, rocjitsu::IsaFamily::Rdna4);
  const PcDataReferences &found = InstrumentorTestAccess::pc_data_references(instrumentor);
  EXPECT_TRUE(found.decoded);
  ASSERT_EQ(found.references.size(), 1u);
  EXPECT_EQ(found.references.front().getpc_offset, 8u);
  EXPECT_EQ(found.references.front().target_vaddr, section_vaddr(source, ".rodata"));
}

TEST(PcRelativeRebase, KnowsNothingAboutATextThatDoesNotDecode) {
  // A zero word inside a function is not alignment, and RDNA4 does not decode it.
  const std::vector<uint8_t> image = make_rdna4_chain_after_zero_word(/*between_functions=*/false);
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  Instrumentor instrumentor(source, rocjitsu::IsaFamily::Rdna4);
  const PcDataReferences &found = InstrumentorTestAccess::pc_data_references(instrumentor);
  EXPECT_FALSE(found.decoded);
  EXPECT_TRUE(found.references.empty());
}

TEST(PcRelativeRebase, SkipsDataChainsWithoutAHighLiteral) {
  // The same chain with an inline-zero high half: its high half has no literal to rewrite.
  const util::FailureOr<uint32_t> getpc = build_s_getpc_b64(4, kArch);
  const util::FailureOr<uint32_t> low = build_s_add_u32(4, 4, kLiteralOperand, kArch);
  const util::FailureOr<uint32_t> high = build_s_addc_u32(5, 5, 128, kArch);
  const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(6, 4, 0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(getpc.succeeded() && low.succeeded() && high.succeeded() && load.succeeded() &&
              end.succeeded());
  constexpr uint64_t kTextSize = 7 * sizeof(uint32_t);
  constexpr uint64_t kDelta = kTextSize + kLoadAlign - sizeof(uint32_t);
  const std::vector<uint8_t> image = test::with_descriptor_metadata(
      test::make_amdgpu_kernel_elf({getpc.value(), low.value(), static_cast<uint32_t>(kDelta),
                                    high.value(), load.value()[0], load.value()[1], end.value()},
                                   0, 3, EF_AMDGPU_MACH_AMDGCN_GFX950),
      kArch);
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  Instrumentor instrumentor(source, kArch);
  EXPECT_TRUE(InstrumentorTestAccess::pc_data_references(instrumentor).references.empty());
}

struct PatchedChain {
  uint64_t expected_delta = 0;
  uint32_t low = 0;
  uint32_t high = 0;
};

// Patch one probe-less point at @p anchor and read the chain's literals where they execute: in
// place, or in the trampoline copy when the point displaces the instruction holding them.
void patch_chain(uint64_t anchor, bool skip_rebase, PatchedChain &out) {
  const std::vector<uint8_t> image = make_rodata_chain_kernel();
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  const std::optional<uint64_t> source_rodata = section_vaddr(source, ".rodata");
  ASSERT_TRUE(source_rodata.has_value());

  Instrumentor instrumentor(source, kArch);
  if (skip_rebase) {
    InstrumentorTestAccess::skip_pc_relative_rebase(instrumentor);
  }
  instrumentor.add_point_by_offset(anchor);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  ASSERT_EQ(result.sites.size(), 1u);
  const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  const std::optional<uint64_t> rodata = section_vaddr(patched, ".rodata");
  ASSERT_TRUE(rodata.has_value());
  ASSERT_GT(*rodata, *source_rodata) << "the fixture must move .rodata";

  const auto executing = [&](uint64_t literal) {
    const InstrumentedSite &site = result.sites.front();
    return literal >= anchor && literal < anchor + site.original_size
               ? site.guest_offset + (literal - anchor)
               : literal;
  };
  out.expected_delta = *rodata - (kTextVaddr + sizeof(uint32_t));
  out.low = text_word(patched, executing(kLowLiteral));
  out.high = text_word(patched, executing(kHighLiteral));
}

TEST(PcRelativeRebase, RewritesADataChainWhereverItsLiteralsExecute) {
  // At the load nothing moves; at the low add or the high addc the anchor's copy holds the literal.
  for (const uint64_t anchor : {kLoad, uint64_t{4}, uint64_t{12}}) {
    SCOPED_TRACE(anchor);
    PatchedChain chain;
    ASSERT_NO_FATAL_FAILURE(patch_chain(anchor, /*skip_rebase=*/false, chain));
    EXPECT_EQ(chain.low, static_cast<uint32_t>(chain.expected_delta));
    EXPECT_EQ(chain.high, static_cast<uint32_t>(chain.expected_delta >> 32));
  }
}

TEST(PcRelativeRebase, WithoutTheRebaseTheChainKeepsItsSourceDelta) {
  PatchedChain chain;
  ASSERT_NO_FATAL_FAILURE(patch_chain(kLoad, /*skip_rebase=*/true, chain));
  constexpr uint64_t kSourceDelta = 8 * sizeof(uint32_t) + kLoadAlign - sizeof(uint32_t);
  EXPECT_EQ(chain.low, static_cast<uint32_t>(kSourceDelta));
  EXPECT_NE(chain.low, static_cast<uint32_t>(chain.expected_delta));
}

TEST(PcRelativeRebase, LeavesACodeChainAlone) {
  // getpc; s_add_u32 lo; s_addc_u32 hi; s_setpc to the s_endpgm after it.
  const util::FailureOr<uint32_t> getpc = build_s_getpc_b64(4, kArch);
  const util::FailureOr<uint32_t> low = build_s_add_u32(4, 4, kLiteralOperand, kArch);
  const util::FailureOr<uint32_t> high = build_s_addc_u32(5, 5, kLiteralOperand, kArch);
  const util::FailureOr<uint32_t> jump = build_s_setpc_b64(4, kArch);
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(getpc.succeeded() && low.succeeded() && high.succeeded() && jump.succeeded() &&
              nop.succeeded() && end.succeeded());
  const std::vector<uint32_t> words = {getpc.value(), low.value(), 0x14,       high.value(), 0,
                                       jump.value(),  nop.value(), end.value()};
  const std::vector<uint8_t> image = test::with_descriptor_metadata(
      test::make_amdgpu_kernel_elf(words, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX950), kArch);
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  Instrumentor instrumentor(source, kArch);
  instrumentor.add_point_by_offset(24);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.errors.empty()) << result.errors.front();
  const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
  ASSERT_TRUE(patched.is_valid());
  EXPECT_EQ(text_word(patched, kLowLiteral), 0x14u);
  EXPECT_EQ(text_word(patched, kHighLiteral), 0u);
}

} // namespace
} // namespace rocjitsu
