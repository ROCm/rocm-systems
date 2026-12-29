// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file gfx1250_b0_to_a0_library_test.cpp
/// @brief Tests the fixed-profile gfx1250 B0-to-A0 private shared-library interface.

#include "../data_only_code_object.h"
#include "../test_paths.h"
#include "rocjitsu/code/dbt/gfx1250_b0_to_a0_diagnostics.h"
#include "rocjitsu/code/dbt/gfx1250_b0_to_a0_library.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "support/gfx1250_test_code_object.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CapturedDiagnostic {
  std::string severity;
  std::string kind;
  bool has_guest_offset = false;
  uint64_t guest_offset = 0;
  std::string mnemonic;
  std::string message;
  bool required_work = false;
};

void capture_diagnostic(const rocjitsu::Gfx1250B0ToA0DiagnosticView *diagnostic, void *user_data) {
  auto *captured = static_cast<std::vector<CapturedDiagnostic> *>(user_data);
  captured->push_back(
      {diagnostic->severity != nullptr ? diagnostic->severity : "",
       diagnostic->kind != nullptr ? diagnostic->kind : "", diagnostic->has_guest_offset != 0,
       diagnostic->guest_offset, diagnostic->mnemonic != nullptr ? diagnostic->mnemonic : "",
       diagnostic->message != nullptr ? diagnostic->message : "", diagnostic->required_work != 0});
}

#ifdef KERNEL_DIR
uint64_t source_identity(const std::vector<uint8_t> &bytes) {
  constexpr uint64_t kOffsetBasis = 14695981039346656037ULL;
  constexpr uint64_t kPrime = 1099511628211ULL;
  uint64_t identity = kOffsetBasis;
  for (uint8_t byte : bytes) {
    identity ^= byte;
    identity *= kPrime;
  }
  return identity;
}
#endif

TEST(Gfx1250B0ToA0Library, InternalErrorsTakePrecedenceOverInputRejection) {
  rocjitsu::TranslationDiagnostic internal;
  internal.severity = rocjitsu::DiagnosticSeverity::Error;
  internal.kind = rocjitsu::DiagnosticKind::InternalError;
  rocjitsu::TranslationDiagnostic skipped;
  skipped.kind = rocjitsu::DiagnosticKind::KernelSkipped;
  rocjitsu::TranslationDiagnostic rejected;
  rejected.severity = rocjitsu::DiagnosticSeverity::Error;
  rejected.kind = rocjitsu::DiagnosticKind::ExpandFailed;
  for (const std::vector<rocjitsu::TranslationDiagnostic> &diagnostics :
       {std::vector{internal}, std::vector{internal, skipped}, std::vector{skipped, internal}}) {
    EXPECT_EQ(rocjitsu::gfx1250_b0_to_a0_translation_status(diagnostics, true, false),
              ROCJITSU_STATUS_ERROR);
  }
  EXPECT_EQ(rocjitsu::gfx1250_b0_to_a0_translation_status({rejected}, true, false),
            ROCJITSU_STATUS_INVALID_CODE_OBJECT);
}

// The HotSwap hook loads what this returns, so a module that holds only device globals must come
// back unchanged, with .text empty or, under lld --gc-sections, absent.
TEST(Gfx1250B0ToA0Library, ReturnsADataOnlyObjectUnchangedWithAWarning) {
  for (const bool empty_text : {true, false}) {
    SCOPED_TRACE(empty_text ? "empty .text" : "no .text");
    const std::vector<uint8_t> source = rocjitsu::test_support::make_data_only_code_object(
        rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1250, empty_text);
    std::vector<uint8_t> output;
    rocjitsu::Gfx1250B0ToA0TranslationInfo info{};
    std::vector<CapturedDiagnostic> diagnostics;

    EXPECT_EQ(rocjitsu::translate_gfx1250_b0_to_a0(source, output, info, capture_diagnostic,
                                                   &diagnostics),
              ROCJITSU_STATUS_SUCCESS);
    EXPECT_EQ(output, source);
    EXPECT_TRUE(std::ranges::any_of(diagnostics, [](const CapturedDiagnostic &item) {
      return item.severity == "warning" && item.kind == "translator-data-only";
    }));
  }
}

// ROCr starts a kernel wherever its descriptor's entry points, whatever the section flags, and
// loads an STT_OBJECT named `*.kd` or any STT_AMDGPU_HSA_KERNEL symbol as a descriptor. A kernel
// whose code is not in executable .text is an unsupported layout, not data to pass through.
TEST(Gfx1250B0ToA0Library, RefusesAKernelWhoseCodeIsNotInAnExecutableSection) {
  struct Layout {
    std::string_view name;
    bool rename_text;
    uint64_t text_flags;
    bool empty_text;
    uint8_t descriptor_type;
    uint32_t symbol_table_type;
  };
  constexpr uint64_t kData = rocjitsu::SHF_ALLOC;
  constexpr uint64_t kCode = rocjitsu::SHF_ALLOC | rocjitsu::SHF_EXECINSTR;
  constexpr uint8_t kObject = rocjitsu::kElfSymbolTypeObject;
  constexpr uint8_t kHsaKernel = rocjitsu::kElfSymbolTypeAmdGpuHsaKernel;
  // Renaming .text and dropping SHF_EXECINSTR is what
  // `llvm-objcopy --rename-section .text=.payload,alloc,data` does. In every layout the executable
  // LOAD and the descriptor still point at the kernel's bytes. ROCr reads a dynamic symbol table
  // too.
  const std::array layouts = {
      Layout{"renamed .text", true, kData, false, kObject, rocjitsu::SHT_DYNSYM},
      Layout{"renamed .text, STT_AMDGPU_HSA_KERNEL descriptor", true, kData, false, kHsaKernel,
             rocjitsu::SHT_SYMTAB},
      Layout{"non-executable .text, STT_AMDGPU_HSA_KERNEL descriptor", false, kData, false,
             kHsaKernel, rocjitsu::SHT_SYMTAB},
      Layout{"empty .text, STT_AMDGPU_HSA_KERNEL descriptor", false, kCode, true, kHsaKernel,
             rocjitsu::SHT_SYMTAB},
  };
  constexpr uint32_t kEndpgm = 0xBFB00000u;
  const std::array<uint32_t, 1> text = {kEndpgm};
  for (const Layout &layout : layouts) {
    SCOPED_TRACE(layout.name);
    std::vector<uint8_t> source = rocjitsu::test_support::make_gfx1250_code_object(text);
    rocjitsu::Elf64_Ehdr header{};
    std::memcpy(&header, source.data(), sizeof(header));
    std::vector<rocjitsu::Elf64_Shdr> sections(header.e_shnum);
    std::memcpy(sections.data(), source.data() + header.e_shoff,
                sections.size() * sizeof(rocjitsu::Elf64_Shdr));
    if (layout.rename_text) {
      sections[1].sh_name = sections[2].sh_name;
    }
    sections[1].sh_flags = layout.text_flags;
    if (layout.empty_text) {
      sections[1].sh_size = 0;
    }
    ASSERT_EQ(sections[3].sh_type, rocjitsu::SHT_SYMTAB);
    sections[3].sh_type = layout.symbol_table_type;
    std::memcpy(source.data() + header.e_shoff, sections.data(),
                sections.size() * sizeof(rocjitsu::Elf64_Shdr));
    rocjitsu::Elf64_Sym descriptor{};
    const size_t descriptor_offset = sections[3].sh_offset + sizeof(rocjitsu::Elf64_Sym);
    std::memcpy(&descriptor, source.data() + descriptor_offset, sizeof(descriptor));
    descriptor.st_info =
        rocjitsu::elf_symbol_info(rocjitsu::kElfSymbolBindGlobal, layout.descriptor_type);
    std::memcpy(source.data() + descriptor_offset, &descriptor, sizeof(descriptor));
    std::vector<uint8_t> output;
    rocjitsu::Gfx1250B0ToA0TranslationInfo info{};
    std::vector<CapturedDiagnostic> diagnostics;

    EXPECT_EQ(rocjitsu::translate_gfx1250_b0_to_a0(source, output, info, capture_diagnostic,
                                                   &diagnostics),
              ROCJITSU_STATUS_INVALID_CODE_OBJECT);
    EXPECT_TRUE(output.empty());
    EXPECT_TRUE(std::ranges::any_of(diagnostics, [](const CapturedDiagnostic &item) {
      return item.severity == "error" &&
             item.message.find("not rewritable: the code object does not have exactly one "
                               "allocated executable section named .text, or that .text is "
                               "empty") != std::string::npos;
    }));
  }
}

TEST(Gfx1250B0ToA0Library, RejectsEmptyInputAndClearsOutputs) {
  std::vector<uint8_t> output{1};
  rocjitsu::Gfx1250B0ToA0TranslationInfo info{1, 1};
  EXPECT_EQ(rocjitsu::translate_gfx1250_b0_to_a0({}, output, info),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_TRUE(output.empty());
  EXPECT_EQ(info.source_code_object_id, 0u);
  EXPECT_EQ(info.changed_instruction_count, 0u);

  constexpr std::array<uint8_t, 64> kNotElf = {'N', 'O', 'T', 'E', 'L', 'F'};
  EXPECT_EQ(rocjitsu::translate_gfx1250_b0_to_a0(kNotElf, output, info, nullptr, nullptr),
            ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  EXPECT_TRUE(output.empty());
  EXPECT_NE(info.source_code_object_id, 0u);
  EXPECT_EQ(info.changed_instruction_count, 0u);
}

TEST(Gfx1250B0ToA0Library, ReportsInvalidCodeObjectDiagnostic) {
  constexpr std::array<uint8_t, 64> kNotElf = {'N', 'O', 'T', 'E', 'L', 'F'};
  std::vector<uint8_t> output;
  rocjitsu::Gfx1250B0ToA0TranslationInfo info{};
  std::vector<CapturedDiagnostic> diagnostics;

  EXPECT_EQ(
      rocjitsu::translate_gfx1250_b0_to_a0(kNotElf, output, info, capture_diagnostic, &diagnostics),
      ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  ASSERT_FALSE(diagnostics.empty());
  const auto matching = std::ranges::find_if(diagnostics, [](const auto &item) {
    return item.severity == "error" && item.kind == "input-invalid-code-object" &&
           item.message.find("valid gfx1250") != std::string::npos;
  });
  EXPECT_NE(matching, diagnostics.end());
}

// This fixture covers the rule-refused path (`translator-expand-failed`): a
// rule exists for v_cvt_pk_fp8_f32 but declines the DPP operand form.
//
// The sibling `translator-expand-missing` kind -- classified as needing an
// expansion with no rule registered at all -- has no end-to-end gfx1250 fixture
// because no gfx1250 mnemonic can currently reach it. Every branch of
// requires_b0_to_a0_expansion() has a matching entry in
// semantic_expand_rules_gfx1250_b0_to_a0(), and the operand-driven
// flat-scratch-base path answers Success or Failed but never NotHandled.
//
// It is still covered on both sides of that gap: the translator behavior by
// BinaryTranslatorE2E.ExpandLegalizationWithoutSemanticRuleFails (cdna4-to-cdna3,
// tests/dbt/translate_test.cpp), where an Expand legalization without a rule is
// reachable, and the reported kind and its required-work field by
// FansOutRequiredWorkAsCallbackViews below and
// HsaHotswapHookTest.RendersRequiredWorkDiagnostic, both of which feed a
// synthetic diagnostic straight through the reporting seam. Add a fixture here
// if a gfx1250 mnemonic is ever classified fail-closed ahead of its rule.
TEST(Gfx1250B0ToA0Library, ReportsTranslatorDiagnostics) {
  rocjitsu::cdna5::Vop3VopDpp16MachineInst dpp{};
  dpp.vdst = 30;
  dpp.clamp = 1;
  dpp.op = rocjitsu::cdna5::kVCvtPkFp8F32Vop3;
  dpp.encoding = 0x35;
  dpp.src0 = 250;
  dpp.src1 = 256 + 2;
  dpp.vsrc0 = 22;
  dpp.fi = 1;
  dpp.bank_mask = 0xf;
  dpp.row_mask = 0xf;
  std::array<uint32_t, 3> conversion{};
  std::memcpy(conversion.data(), &dpp, sizeof(dpp));
  constexpr uint32_t kEndpgm = 0xBFB00000u;
  const std::array<uint32_t, 4> text = {conversion[0], conversion[1], conversion[2], kEndpgm};
  const auto source = rocjitsu::test_support::make_gfx1250_code_object(text);
  std::vector<uint8_t> output;
  rocjitsu::Gfx1250B0ToA0TranslationInfo info{};
  std::vector<CapturedDiagnostic> diagnostics;

  EXPECT_EQ(
      rocjitsu::translate_gfx1250_b0_to_a0(source, output, info, capture_diagnostic, &diagnostics),
      ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  EXPECT_TRUE(output.empty());
  ASSERT_FALSE(diagnostics.empty());

  const auto primary = std::ranges::find_if(diagnostics, [](const auto &item) {
    return !item.required_work && item.severity == "error" &&
           item.kind == "translator-expand-failed";
  });
  ASSERT_NE(primary, diagnostics.end());
  EXPECT_TRUE(primary->has_guest_offset);
  EXPECT_EQ(primary->guest_offset, 0u);
  EXPECT_EQ(primary->mnemonic, "v_cvt_pk_fp8_f32");
  EXPECT_NE(primary->message.find("does not support DPP"), std::string::npos);
}

// The diagnostic above carries no required work. This one does, so it covers
// the fan-out through the private translation entry point rather than the emit helper
// exercised by FansOutRequiredWorkAsCallbackViews.
TEST(Gfx1250B0ToA0Library, ReportsTranslatorExpandFailedAndRequiredWork) {
  constexpr auto conversion =
      rocjitsu::cdna5::build_sop1(rocjitsu::cdna5::kSBarrierSignalIsfirstSop1, {.ssrc0 = 195});
  constexpr uint32_t kEndpgm = 0xBFB00000u;
  const std::array<uint32_t, 2> text = {conversion[0], kEndpgm};
  const auto source = rocjitsu::test_support::make_gfx1250_code_object(text);
  std::vector<uint8_t> output;
  rocjitsu::Gfx1250B0ToA0TranslationInfo info{};
  std::vector<CapturedDiagnostic> diagnostics;

  EXPECT_EQ(
      rocjitsu::translate_gfx1250_b0_to_a0(source, output, info, capture_diagnostic, &diagnostics),
      ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  EXPECT_TRUE(output.empty());
  ASSERT_FALSE(diagnostics.empty());

  const auto primary = std::ranges::find_if(diagnostics, [](const auto &item) {
    return !item.required_work && item.severity == "error" &&
           item.kind == "translator-expand-failed";
  });
  ASSERT_NE(primary, diagnostics.end());
  EXPECT_TRUE(primary->has_guest_offset);
  EXPECT_EQ(primary->guest_offset, 0u);
  EXPECT_EQ(primary->mnemonic, "s_barrier_signal_isfirst");

  const auto required = std::ranges::find_if(diagnostics, [](const auto &item) {
    return item.required_work && item.kind == "translator-expand-failed";
  });
  ASSERT_NE(required, diagnostics.end());
  EXPECT_TRUE(required->has_guest_offset);
  EXPECT_EQ(required->guest_offset, 0u);
  EXPECT_EQ(required->mnemonic, "s_barrier_signal_isfirst");
  EXPECT_NE(required->message.find("different barrier id"), std::string::npos);
}

TEST(Gfx1250B0ToA0Library, PreservesLivenessContractDiagnostic) {
  const std::vector<rocjitsu::TranslationDiagnostic> source = {{
      .severity = rocjitsu::DiagnosticSeverity::Error,
      .kind = rocjitsu::DiagnosticKind::InternalError,
      .guest_offset = std::nullopt,
      .output_offset = std::nullopt,
      .mnemonic = "",
      .message = "liveness query from a rule marked liveness-free",
      .required_work = {},
  }};
  std::vector<CapturedDiagnostic> captured;

  rocjitsu::emit_gfx1250_b0_to_a0_diagnostics(capture_diagnostic, &captured, source);

  ASSERT_EQ(captured.size(), 1u);
  EXPECT_EQ(captured[0].severity, "error");
  EXPECT_EQ(captured[0].kind, "translation-exception");
  EXPECT_EQ(captured[0].message, source[0].message);
}

TEST(Gfx1250B0ToA0Library, FansOutRequiredWorkAsCallbackViews) {
  const std::vector<rocjitsu::TranslationDiagnostic> source = {{
      .severity = rocjitsu::DiagnosticSeverity::Error,
      .kind = rocjitsu::DiagnosticKind::ExpandMissing,
      .guest_offset = 8,
      .output_offset = std::nullopt,
      .mnemonic = "v_test",
      .message = "primary diagnostic",
      .required_work = {"first required step", "second required step"},
  }};
  std::vector<CapturedDiagnostic> captured;

  rocjitsu::emit_gfx1250_b0_to_a0_diagnostics(capture_diagnostic, &captured, source);

  ASSERT_EQ(captured.size(), 3u);
  EXPECT_FALSE(captured[0].required_work);
  EXPECT_EQ(captured[0].kind, "translator-expand-missing");
  EXPECT_EQ(captured[0].message, "primary diagnostic");
  for (size_t index = 1; index < captured.size(); ++index) {
    EXPECT_TRUE(captured[index].required_work);
    EXPECT_EQ(captured[index].severity, captured[0].severity);
    EXPECT_EQ(captured[index].kind, captured[0].kind);
    EXPECT_EQ(captured[index].has_guest_offset, captured[0].has_guest_offset);
    EXPECT_EQ(captured[index].guest_offset, captured[0].guest_offset);
    EXPECT_EQ(captured[index].mnemonic, captured[0].mnemonic);
  }
  EXPECT_EQ(captured[1].message, "first required step");
  EXPECT_EQ(captured[2].message, "second required step");
}

// Diagnostics are not only a failure channel. A translation can succeed and
// still have something to report -- here a family passed through unchanged
// because its A0 handling is not implemented yet -- and reporting only on the
// undispatchable path would drop it. That gap is what someone triaging a
// misbehaving kernel reads these diagnostics for, so it has to reach the
// callback on the success path too.
TEST(Gfx1250B0ToA0Library, ReportsDeferredFamilyDiagnosticOnSuccessfulTranslation) {
  constexpr auto deferred =
      rocjitsu::cdna5::build_sopp(rocjitsu::cdna5::kSMonitorSleepSopp, {.simm16 = 1});
  constexpr uint32_t kEndpgm = 0xBFB00000u;
  const std::array<uint32_t, 3> text = {deferred[0], deferred[0], kEndpgm};
  const auto source = rocjitsu::test_support::make_gfx1250_code_object(text);
  std::vector<uint8_t> output;
  rocjitsu::Gfx1250B0ToA0TranslationInfo info{};
  std::vector<CapturedDiagnostic> diagnostics;

  ASSERT_EQ(
      rocjitsu::translate_gfx1250_b0_to_a0(source, output, info, capture_diagnostic, &diagnostics),
      ROCJITSU_STATUS_SUCCESS);
  EXPECT_FALSE(output.empty());

  const auto reported = std::ranges::find_if(diagnostics, [](const auto &item) {
    return item.severity == "warning" && item.kind == "translator-legalization" &&
           item.mnemonic == "s_monitor_sleep";
  });
  ASSERT_NE(reported, diagnostics.end())
      << "a successful translation must still report the pass-through gap";
  EXPECT_NE(reported->message.find("not yet implemented"), std::string::npos);

  // Two instructions, one report: the gap is a property of the mnemonic.
  const auto count = std::ranges::count_if(
      diagnostics, [](const auto &item) { return item.mnemonic == "s_monitor_sleep"; });
  EXPECT_EQ(count, 1);
}

#ifdef KERNEL_DIR
TEST(Gfx1250B0ToA0Library, TranslatesRealGfx1250CodeObject) {
  const auto path = rocjitsu::test::kernel_hsaco_path("relocation_function_table_dispatch_gfx1250");
  std::ifstream input(path, std::ios::binary);
  ASSERT_TRUE(input) << path;
  const std::vector<uint8_t> source((std::istreambuf_iterator<char>(input)),
                                    std::istreambuf_iterator<char>());
  ASSERT_GE(source.size(), 4u);

  std::vector<uint8_t> output;
  rocjitsu::Gfx1250B0ToA0TranslationInfo info{};
  ASSERT_EQ(rocjitsu::translate_gfx1250_b0_to_a0(source, output, info, nullptr, nullptr),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_FALSE(output.empty());
  EXPECT_EQ(info.source_code_object_id, source_identity(source));
  EXPECT_GT(info.changed_instruction_count, 0u);
  constexpr std::array<uint8_t, 4> kElfMagic = {0x7f, 'E', 'L', 'F'};
  ASSERT_GE(output.size(), kElfMagic.size());
  EXPECT_TRUE(std::ranges::equal(kElfMagic, std::span(output).first(kElfMagic.size())));
}
#endif

} // namespace
