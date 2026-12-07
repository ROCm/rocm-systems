// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// patch() grows .text, which moves every allocated section after it. A getpc chain that addresses
// such data has no ELF relocation, so patch() rewrites its literals, and refuses a getpc it can
// neither rewrite nor leave alone.

#include "../amdgpu_elf_test_support.h"
#include "../amdhsa_metadata_test_util.h"
#include "../dbi_test_util.h"
#include "../elf_test_support.h"
#include "../instrumentor_test_access.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/builders/smem_builders.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/code/patch/instrumentor.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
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

// Moves .rodata, which holds the kernel descriptor, from after .text to below it, so that growing
// .text moves no storage. The descriptor's entry offset and symbol move with it.
void move_rodata_below_text(std::vector<uint8_t> &image) {
  constexpr uint64_t kShift = 2 * kLoadAlign;
  const auto header = test_support::read_elf_struct_for_test<Elf64_Ehdr>(image, 0);
  std::vector<Elf64_Shdr> sections =
      test_support::read_elf_array_for_test<Elf64_Shdr>(image, header.e_shoff, header.e_shnum);
  Elf64_Shdr &rodata = sections[2];
  rodata.sh_addr -= kShift;
  test_support::write_elf_struct_for_test(image, header.e_shoff + 2 * sizeof(Elf64_Shdr), rodata);
  const auto text_load = test_support::read_elf_struct_for_test<Elf64_Phdr>(image, header.e_phoff);
  auto data_load = test_support::read_elf_struct_for_test<Elf64_Phdr>(
      image, header.e_phoff + sizeof(Elf64_Phdr));
  data_load.p_vaddr -= kShift;
  data_load.p_paddr -= kShift;
  // Keep the LOADs in address order, as ROCr requires.
  test_support::write_elf_struct_for_test(image, header.e_phoff, data_load);
  test_support::write_elf_struct_for_test(image, header.e_phoff + sizeof(Elf64_Phdr), text_load);
  auto descriptor =
      test_support::read_elf_struct_for_test<amdhsa::kernel_descriptor_t>(image, rodata.sh_offset);
  descriptor.kernel_code_entry_byte_offset += kShift;
  test_support::write_elf_struct_for_test(image, rodata.sh_offset, descriptor);
  const uint64_t symbol_offset = sections[3].sh_offset + sizeof(Elf64_Sym);
  auto symbol = test_support::read_elf_struct_for_test<Elf64_Sym>(image, symbol_offset);
  symbol.st_value = rodata.sh_addr;
  test_support::write_elf_struct_for_test(image, symbol_offset, symbol);
}

constexpr uint64_t kInlineHighAddc = 12;
constexpr uint64_t kInlineHighLoad = 16;
constexpr uint16_t kInlineZero = 128;

// getpc s[4:5]; s_add_u32 s4, lo; s_addc_u32 s5, 0; s_load_dwordx2 s[6:7], s[4:5]; s_endpgm. The
// addc takes an inline zero, so only the low literal can be rewritten.
[[nodiscard]] std::vector<uint8_t> make_inline_high_chain_kernel() {
  const util::FailureOr<uint32_t> getpc = build_s_getpc_b64(4, kArch);
  const util::FailureOr<uint32_t> low = build_s_add_u32(4, 4, kLiteralOperand, kArch);
  const util::FailureOr<uint32_t> high = build_s_addc_u32(5, 5, kInlineZero, kArch);
  const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(6, 4, 0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  EXPECT_TRUE(getpc.succeeded() && low.succeeded() && high.succeeded() && load.succeeded() &&
              end.succeeded());
  constexpr uint64_t kTextSize = 7 * sizeof(uint32_t);
  constexpr uint64_t kDelta = kTextSize + kLoadAlign - sizeof(uint32_t);
  return test::with_descriptor_metadata(
      test::make_amdgpu_kernel_elf({getpc.value(), low.value(), static_cast<uint32_t>(kDelta),
                                    high.value(), load.value()[0], load.value()[1], end.value()},
                                   0, 3, EF_AMDGPU_MACH_AMDGCN_GFX950),
      kArch);
}

TEST(PcRelativeRebase, FindsADataChainWhoseAddcTakesAnInlineZero) {
  const std::vector<uint8_t> image = make_inline_high_chain_kernel();
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  Instrumentor instrumentor(source, kArch);
  const PcDataReferences &found = InstrumentorTestAccess::pc_data_references(instrumentor);
  EXPECT_TRUE(found.unsupported.empty());
  ASSERT_EQ(found.references.size(), 1u);
  const PcDataReferences::Reference &reference = found.references.front();
  EXPECT_EQ(reference.target_vaddr, section_vaddr(source, ".rodata"));
  EXPECT_EQ(reference.literals.form, PcLiteralForm::SplitAdd);
  EXPECT_EQ(reference.literals.low_offset, kLowLiteral);
  EXPECT_FALSE(reference.literals.high_offset.has_value());
  EXPECT_EQ(reference.fixed_high_half, 0u);
}

constexpr uint64_t kSgprLoad = 28;

// getpc s[4:5]; s_mov_b32 s8, lo; s_mov_b32 s9, hi; s_add_u32 s4, s4, s8; s_addc_u32 s5, s5, s9;
// s_load_dwordx2 s[6:7], s[4:5]; s_endpgm reaches .rodata through adds discovery cannot evaluate.
[[nodiscard]] std::vector<uint8_t> make_sgpr_delta_chain_kernel(bool rodata_below_text) {
  const util::FailureOr<uint32_t> getpc = build_s_getpc_b64(4, kArch);
  const util::FailureOr<uint32_t> low_delta = build_s_mov_b32(8, kLiteralOperand, kArch);
  const util::FailureOr<uint32_t> high_delta = build_s_mov_b32(9, kLiteralOperand, kArch);
  const util::FailureOr<uint32_t> low = build_s_add_u32(4, 4, 8, kArch);
  const util::FailureOr<uint32_t> high = build_s_addc_u32(5, 5, 9, kArch);
  const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(6, 4, 0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  EXPECT_TRUE(getpc.succeeded() && low_delta.succeeded() && high_delta.succeeded() &&
              low.succeeded() && high.succeeded() && load.succeeded() && end.succeeded());
  constexpr uint64_t kTextSize = 10 * sizeof(uint32_t);
  constexpr uint64_t kDelta = kTextSize + kLoadAlign - sizeof(uint32_t);
  std::vector<uint8_t> image = test::make_amdgpu_kernel_elf(
      {getpc.value(), low_delta.value(), static_cast<uint32_t>(kDelta), high_delta.value(), 0,
       low.value(), high.value(), load.value()[0], load.value()[1], end.value()},
      0, 3, EF_AMDGPU_MACH_AMDGCN_GFX950);
  if (rodata_below_text) {
    move_rodata_below_text(image);
  }
  return test::with_descriptor_metadata(image, kArch);
}

TEST(PcRelativeRebase, RefusesAGetpcItCannotRebaseOnlyWhenStorageMoves) {
  for (const bool rodata_below_text : {false, true}) {
    SCOPED_TRACE(rodata_below_text);
    const std::vector<uint8_t> image = make_sgpr_delta_chain_kernel(rodata_below_text);
    const AmdGpuCodeObject source(image.data(), image.size());
    ASSERT_TRUE(source.is_valid());
    Instrumentor instrumentor(source, kArch);
    instrumentor.add_point_by_offset(kSgprLoad);
    const Instrumentor::ValidationResult validation = instrumentor.validate_points();
    const InstrumentedCodeObject result = instrumentor.patch();
    if (rodata_below_text) {
      EXPECT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_FALSE(result.refusal.has_value());
      continue;
    }
    ASSERT_TRUE(validation.refusal.has_value());
    EXPECT_EQ(validation.refusal->code, PatchRefusalCode::UnsupportedPcRelativeAddress);
    ASSERT_TRUE(result.refusal.has_value());
    EXPECT_EQ(result.refusal->code, PatchRefusalCode::UnsupportedPcRelativeAddress);
    EXPECT_EQ(result.refusal->offset, 0u);
    EXPECT_EQ(result.errors, std::vector<std::string>{result.refusal->message});
    EXPECT_TRUE(result.elf_bytes.empty());
  }
}

TEST(PcRelativeRebase, RefusesAJumpWhoseHighHalfIsInlineMinusOne) {
  // getpc at 4 returns 8; the add of -8 and the inline -1 high half jump back to byte 0, a form
  // discovery does not follow.
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> getpc = build_s_getpc_b64(4, kArch);
  const util::FailureOr<uint32_t> low = build_s_add_u32(4, 4, kLiteralOperand, kArch);
  const util::FailureOr<uint32_t> high = build_s_addc_u32(5, 5, 193, kArch);
  const util::FailureOr<uint32_t> jump = build_s_setpc_b64(4, kArch);
  ASSERT_TRUE(nop.succeeded() && getpc.succeeded() && low.succeeded() && high.succeeded() &&
              jump.succeeded());
  const std::vector<uint8_t> image = test::with_descriptor_metadata(
      test::make_amdgpu_kernel_elf(
          {nop.value(), getpc.value(), low.value(), 0xfffffff8u, high.value(), jump.value()}, 0, 3,
          EF_AMDGPU_MACH_AMDGCN_GFX950),
      kArch);
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  Instrumentor instrumentor(source, kArch);
  instrumentor.add_point_by_offset(0);
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(result.refusal.has_value());
  EXPECT_EQ(result.refusal->offset, 4u);
}

// A kernel whose raw PC from the getpc at 0 becomes a .rodata address outside the getpc's block
// or through a load displacement, and an s_nop at `nop` to instrument.
struct EscapingPcKernel {
  std::vector<uint8_t> image;
  uint64_t nop = 0;
};

[[nodiscard]] std::vector<EscapingPcKernel> make_escaping_pc_kernels() {
  const util::FailureOr<uint32_t> getpc = build_s_getpc_b64(4, kArch);
  const util::FailureOr<uint32_t> branch = build_s_branch(0, kArch);
  const util::FailureOr<uint32_t> low = build_s_add_u32(4, 4, kLiteralOperand, kArch);
  const util::FailureOr<uint32_t> high = build_s_addc_u32(5, 5, kLiteralOperand, kArch);
  const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(6, 4, 0, kArch);
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  EXPECT_TRUE(getpc.succeeded() && branch.succeeded() && low.succeeded() && high.succeeded() &&
              load.succeeded() && nop.succeeded() && end.succeeded());
  // getpc; s_branch to the next instruction; s_add_u32 lo; s_addc_u32 hi; s_load; s_nop; s_endpgm.
  constexpr uint64_t kSplitTextSize = 10 * sizeof(uint32_t);
  constexpr uint64_t kSplitDelta = kSplitTextSize + kLoadAlign - sizeof(uint32_t);
  // getpc; s_load_dwordx2 s[6:7], s[4:5], displacement; s_nop; s_endpgm.
  constexpr uint64_t kDisplacedTextSize = 5 * sizeof(uint32_t);
  const util::FailureOr<std::array<uint32_t, 2>> displaced = build_s_load_dwordx2(
      6, 4, static_cast<uint32_t>(kDisplacedTextSize + kLoadAlign - sizeof(uint32_t)), kArch);
  EXPECT_TRUE(displaced.succeeded());
  const auto kernel = [](const std::vector<uint32_t> &words) {
    return test::with_descriptor_metadata(
        test::make_amdgpu_kernel_elf(words, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX950), kArch);
  };
  return {{.image = kernel({getpc.value(), branch.value(), low.value(),
                            static_cast<uint32_t>(kSplitDelta), high.value(), 0, load.value()[0],
                            load.value()[1], nop.value(), end.value()}),
           .nop = 32},
          {.image = kernel({getpc.value(), displaced.value()[0], displaced.value()[1], nop.value(),
                            end.value()}),
           .nop = 12}};
}

TEST(PcRelativeRebase, RefusesARawPcThatBecomesDataOutsideItsChain) {
  for (const EscapingPcKernel &kernel : make_escaping_pc_kernels()) {
    SCOPED_TRACE(kernel.nop);
    const AmdGpuCodeObject source(kernel.image.data(), kernel.image.size());
    ASSERT_TRUE(source.is_valid());
    Instrumentor instrumentor(source, kArch);
    instrumentor.add_point_by_offset(kernel.nop);
    const InstrumentedCodeObject result = instrumentor.patch();
    ASSERT_TRUE(result.refusal.has_value());
    EXPECT_EQ(result.refusal->code, PatchRefusalCode::UnsupportedPcRelativeAddress);
    EXPECT_EQ(result.refusal->offset, 0u);
    EXPECT_TRUE(result.elf_bytes.empty());
  }
}

TEST(PcRelativeRebase, ExplicitEntriesCarryTheRefusal) {
  const std::vector<uint8_t> image = make_sgpr_delta_chain_kernel(/*rodata_below_text=*/false);
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  const Section &text = *source.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, text.sectionOffset(), text.size());
  ASSERT_EQ(kernels.size(), 1u);
  Instrumentor instrumentor(
      source, kArch,
      {.register_growth = std::nullopt,
       .entries = {{.descriptor_file_offset = kernels.front().descriptor_file_offset,
                    .register_growth = std::nullopt}}});
  instrumentor.add_point_by_offset(kSgprLoad);
  const Instrumentor::ValidationResult validation = instrumentor.validate_points();
  const InstrumentedCodeObject result = instrumentor.patch();
  ASSERT_TRUE(validation.refusal.has_value());
  ASSERT_TRUE(result.refusal.has_value());
  EXPECT_EQ(result.refusal->code, PatchRefusalCode::UnsupportedPcRelativeAddress);
  EXPECT_TRUE(result.elf_bytes.empty());
}

struct Deletion {
  uint64_t offset = 0;
  size_t size = 0;
};

// Delete each instruction in @p deletions with a replacement and patch.
[[nodiscard]] InstrumentedCodeObject patch_deletions(const AmdGpuCodeObject &source,
                                                     std::span<const Deletion> deletions) {
  const auto *text = reinterpret_cast<const uint8_t *>(source.text_sections().front()->data());
  Instrumentor instrumentor(source, kArch);
  for (const Deletion &deletion : deletions) {
    instrumentor.add_point({.anchor_offset = deletion.offset,
                            .kind = InstrumentationKind::ReplaceWithInst,
                            .probe_symbol = {},
                            .probe_args = {},
                            .replacement = InstructionReplacement{
                                .expected_bytes = std::vector<uint8_t>(
                                    text + deletion.offset, text + deletion.offset + deletion.size),
                                .replacement_bytes = {}}});
  }
  return instrumentor.patch();
}

TEST(PcRelativeRebase, RefusesAReplacementThatRemovesADataLiteral) {
  const std::vector<uint8_t> image = make_rodata_chain_kernel();
  const AmdGpuCodeObject source(image.data(), image.size());
  ASSERT_TRUE(source.is_valid());
  // The s_addc_u32 at 12 holds the high literal.
  constexpr std::array<Deletion, 1> kHighAdd = {{{.offset = 12, .size = 8}}};
  const InstrumentedCodeObject result = patch_deletions(source, kHighAdd);
  ASSERT_TRUE(result.refusal.has_value());
  EXPECT_EQ(result.refusal->code, PatchRefusalCode::ReplacedPcRelativeLiteral);
  EXPECT_EQ(result.refusal->offset, 12u);
  EXPECT_EQ(result.errors, std::vector<std::string>{result.refusal->message});
  EXPECT_TRUE(result.elf_bytes.empty());
}

TEST(PcRelativeRebase, IgnoresTheChainOfAGetpcAReplacementRemoves) {
  // Without its getpc a chain builds no PC-relative address: the unrebasable chain is not refused,
  // removing a literal is not refused, and the rebasable chain keeps its source literals.
  constexpr std::array<Deletion, 1> kGetpc = {{{.offset = 0, .size = 4}}};
  constexpr std::array<Deletion, 2> kGetpcAndLowAdd = {
      {{.offset = 0, .size = 4}, {.offset = 4, .size = 8}}};
  for (const bool rebasable : {false, true}) {
    for (const std::span<const Deletion> deletions :
         {std::span<const Deletion>(kGetpc), std::span<const Deletion>(kGetpcAndLowAdd)}) {
      SCOPED_TRACE(rebasable);
      SCOPED_TRACE(deletions.size());
      const std::vector<uint8_t> image = rebasable ? make_rodata_chain_kernel()
                                                   : make_sgpr_delta_chain_kernel(
                                                         /*rodata_below_text=*/false);
      const AmdGpuCodeObject source(image.data(), image.size());
      ASSERT_TRUE(source.is_valid());
      const InstrumentedCodeObject result = patch_deletions(source, deletions);
      ASSERT_TRUE(result.errors.empty()) << result.errors.front();
      EXPECT_FALSE(result.refusal.has_value());
      const AmdGpuCodeObject patched(result.elf_bytes.data(), result.elf_bytes.size());
      ASSERT_TRUE(patched.is_valid());
      ASSERT_GT(section_vaddr(patched, ".rodata"), section_vaddr(source, ".rodata"));
      if (rebasable) {
        EXPECT_EQ(text_word(patched, kHighLiteral), text_word(source, kHighLiteral));
      }
      if (deletions.size() == 1) {
        EXPECT_EQ(text_word(patched, kLowLiteral), text_word(source, kLowLiteral));
      }
    }
  }
}

TEST(PcRelativeRebase, ReplacementRefusesARawPcThatBecomesDataOutsideItsChain) {
  for (const EscapingPcKernel &kernel : make_escaping_pc_kernels()) {
    SCOPED_TRACE(kernel.nop);
    const AmdGpuCodeObject source(kernel.image.data(), kernel.image.size());
    ASSERT_TRUE(source.is_valid());
    const std::array<Deletion, 1> nop = {{{.offset = kernel.nop, .size = sizeof(uint32_t)}}};
    const InstrumentedCodeObject result = patch_deletions(source, nop);
    ASSERT_TRUE(result.refusal.has_value());
    EXPECT_EQ(result.refusal->code, PatchRefusalCode::UnsupportedPcRelativeAddress);
    EXPECT_EQ(result.refusal->offset, 0u);
    EXPECT_TRUE(result.elf_bytes.empty());
  }
}

struct PatchedChain {
  uint64_t expected_delta = 0;
  uint32_t low = 0;
  uint32_t high = 0;
};

// Patch one probe-less point at @p anchor of @p image and read the chain's low literal and the word
// at @p high_word where they execute: in place, or in the trampoline copy when the point displaces
// the instruction holding them.
void patch_chain(const std::vector<uint8_t> &image, uint64_t anchor, uint64_t high_word,
                 bool skip_rebase, PatchedChain &out) {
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
  out.high = text_word(patched, executing(high_word));
}

TEST(PcRelativeRebase, RewritesADataChainWhereverItsLiteralsExecute) {
  // At the load nothing moves; at the low add or the high addc the anchor's copy holds the literal.
  for (const uint64_t anchor : {kLoad, uint64_t{4}, uint64_t{12}}) {
    SCOPED_TRACE(anchor);
    PatchedChain chain;
    ASSERT_NO_FATAL_FAILURE(patch_chain(make_rodata_chain_kernel(), anchor, kHighLiteral,
                                        /*skip_rebase=*/false, chain));
    EXPECT_EQ(chain.low, static_cast<uint32_t>(chain.expected_delta));
    EXPECT_EQ(chain.high, static_cast<uint32_t>(chain.expected_delta >> 32));
  }
}

TEST(PcRelativeRebase, RewritesOnlyTheLowLiteralUnderAnInlineZeroHighHalf) {
  // At the load nothing moves; at the low add or the addc the anchor's copy holds the word.
  const util::FailureOr<uint32_t> addc = build_s_addc_u32(5, 5, kInlineZero, kArch);
  ASSERT_TRUE(addc.succeeded());
  for (const uint64_t anchor : {kInlineHighLoad, uint64_t{4}, kInlineHighAddc}) {
    SCOPED_TRACE(anchor);
    PatchedChain chain;
    ASSERT_NO_FATAL_FAILURE(patch_chain(make_inline_high_chain_kernel(), anchor, kInlineHighAddc,
                                        /*skip_rebase=*/false, chain));
    ASSERT_EQ(chain.expected_delta >> 32, 0u);
    EXPECT_EQ(chain.low, static_cast<uint32_t>(chain.expected_delta));
    EXPECT_EQ(chain.high, addc.value());
  }
}

TEST(PcRelativeRebase, WithoutTheRebaseTheChainKeepsItsSourceDelta) {
  PatchedChain chain;
  ASSERT_NO_FATAL_FAILURE(
      patch_chain(make_rodata_chain_kernel(), kLoad, kHighLiteral, /*skip_rebase=*/true, chain));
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
