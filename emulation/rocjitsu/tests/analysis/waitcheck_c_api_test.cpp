// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "../tools/waitcheck_fixture.h"
#include "rocjitsu/analysis/rj_waitcheck.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/isa/isa_family.h"

#include <gtest/gtest.h>

#include <elf.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr size_t kPathSearchIncompleteEnd =
    offsetof(rj_experimental_waitcheck_diagnostic_t, path_search_incomplete) + sizeof(uint32_t);

struct OwnedDiagnostic {
  size_t struct_size = 0;
  uint32_t abi_version = 0;
  bool has_kernel = false;
  std::string kernel_name;
  uint64_t kernel_entry_offset = 0;
  rj_experimental_waitcheck_diagnostic_code_t code =
      ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_UNKNOWN;
  rj_experimental_waitcheck_counter_t counter = ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_INVALID;
  rj_experimental_waitcheck_access_t access = ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_INVALID;
  rj_experimental_waitcheck_register_t reg{};
  std::string section_name;
  uint64_t section_offset = 0;
  uint64_t producer_section_offset = 0;
  std::string instruction;
  std::string producer_instruction;
  uint32_t required_count = 0;
  std::string message;
  bool path_search_incomplete = false;
};

struct OwnedCounterParityDiagnostic {
  size_t struct_size = 0;
  uint32_t abi_version = 0;
  rj_experimental_waitcheck_counter_parity_kind_t kind =
      ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_UNKNOWN;
  bool has_kernel = false;
  std::string kernel_name;
  uint64_t kernel_entry_offset = 0;
  rj_experimental_waitcheck_counter_t counter = ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_INVALID;
  uint32_t emitted_count = 0;
  uint32_t required_count = 0;
  bool has_required_dependency = false;
  rj_experimental_waitcheck_access_t access = ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_INVALID;
  rj_experimental_waitcheck_register_t reg{};
  std::string section_name;
  uint64_t wait_section_offset = 0;
  std::string wait_instruction;
  uint64_t consumer_section_offset = 0;
  std::string consumer_instruction;
  uint64_t producer_section_offset = 0;
  std::string producer_instruction;
  std::string message;
};

struct CallbackState {
  std::vector<OwnedDiagnostic> diagnostics;
  std::vector<OwnedCounterParityDiagnostic> counter_parity_diagnostics;
  std::vector<std::string> errors;
};

void capture_diagnostic(const rj_experimental_waitcheck_diagnostic_t *diagnostic, void *user_data) {
  auto &state = *static_cast<CallbackState *>(user_data);
  state.diagnostics.push_back(OwnedDiagnostic{
      .struct_size = diagnostic->struct_size,
      .abi_version = diagnostic->abi_version,
      .has_kernel = diagnostic->has_kernel != 0,
      .kernel_name = diagnostic->kernel_name ? diagnostic->kernel_name : "",
      .kernel_entry_offset = diagnostic->kernel_entry_offset,
      .code = diagnostic->code,
      .counter = diagnostic->counter,
      .access = diagnostic->access,
      .reg = diagnostic->reg,
      .section_name = diagnostic->section_name,
      .section_offset = diagnostic->section_offset,
      .producer_section_offset = diagnostic->producer_section_offset,
      .instruction = diagnostic->instruction,
      .producer_instruction = diagnostic->producer_instruction,
      .required_count = diagnostic->required_count,
      .message = diagnostic->message,
      .path_search_incomplete = diagnostic->struct_size >= kPathSearchIncompleteEnd &&
                                diagnostic->path_search_incomplete != 0,
  });
}

void capture_counter_parity(const rj_experimental_waitcheck_counter_parity_diagnostic_t *diagnostic,
                            void *user_data) {
  auto &state = *static_cast<CallbackState *>(user_data);
  state.counter_parity_diagnostics.push_back(OwnedCounterParityDiagnostic{
      .struct_size = diagnostic->struct_size,
      .abi_version = diagnostic->abi_version,
      .kind = diagnostic->kind,
      .has_kernel = diagnostic->has_kernel != 0,
      .kernel_name = diagnostic->kernel_name ? diagnostic->kernel_name : "",
      .kernel_entry_offset = diagnostic->kernel_entry_offset,
      .counter = diagnostic->counter,
      .emitted_count = diagnostic->emitted_count,
      .required_count = diagnostic->required_count,
      .has_required_dependency = diagnostic->has_required_dependency != 0,
      .access = diagnostic->access,
      .reg = diagnostic->reg,
      .section_name = diagnostic->section_name,
      .wait_section_offset = diagnostic->wait_section_offset,
      .wait_instruction = diagnostic->wait_instruction,
      .consumer_section_offset = diagnostic->consumer_section_offset,
      .consumer_instruction = diagnostic->consumer_instruction,
      .producer_section_offset = diagnostic->producer_section_offset,
      .producer_instruction =
          diagnostic->producer_instruction ? diagnostic->producer_instruction : "",
      .message = diagnostic->message,
  });
}

void capture_error(const char *message, void *user_data) {
  static_cast<CallbackState *>(user_data)->errors.emplace_back(message);
}

[[nodiscard]] rj_experimental_waitcheck_options_t callback_options(CallbackState &state) {
  rj_experimental_waitcheck_options_t options;
  EXPECT_EQ(rj_experimental_waitcheck_options_init(&options, sizeof(options)),
            ROCJITSU_STATUS_SUCCESS);
  options.diagnostic_callback = capture_diagnostic;
  options.error_callback = capture_error;
  options.user_data = &state;
  return options;
}

[[nodiscard]] rj_experimental_waitcheck_result_t initialized_result() {
  rj_experimental_waitcheck_result_t result;
  EXPECT_EQ(rj_experimental_waitcheck_result_init(&result, sizeof(result)),
            ROCJITSU_STATUS_SUCCESS);
  return result;
}

TEST(WaitcheckCApiTest, DefaultOptionsReportEveryDiagnosticWithoutStoppingEarly) {
  rj_experimental_waitcheck_options_t options{};
  ASSERT_EQ(rj_experimental_waitcheck_options_init(&options, sizeof(options)),
            ROCJITSU_STATUS_SUCCESS);

  EXPECT_EQ(options.struct_size, sizeof(options));
  EXPECT_EQ(options.abi_version, ROCJITSU_EXPERIMENTAL_WAITCHECK_ABI_VERSION);
  EXPECT_EQ(options.max_diagnostics, std::numeric_limits<size_t>::max());
  EXPECT_EQ(options.max_reachability_cache_bytes, 0u);
  EXPECT_EQ(options.stop_after_first_diagnostic, 0u);
  EXPECT_EQ(options.diagnostic_callback, nullptr);
  EXPECT_EQ(options.error_callback, nullptr);
  EXPECT_EQ(options.user_data, nullptr);
  EXPECT_EQ(options.check_counter_parity, 0u);
  EXPECT_EQ(options.max_counter_parity_diagnostics, std::numeric_limits<size_t>::max());
  EXPECT_EQ(options.counter_parity_callback, nullptr);
  EXPECT_EQ(options.fallback_wavefront_size, 0u);

  EXPECT_EQ(rj_experimental_waitcheck_options_init(nullptr, sizeof(options)),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
}

TEST(WaitcheckCApiTest, SymbolLessCodeObjectsRemainUnsupportedWithWaveSizeOverride) {
  auto load = std::bit_cast<rocjitsu::rdna4::SmemMachineInst>(
      std::array<uint32_t, 2>{0xF4000000u, 0xF8000000u});
  load.sdata = 3;
  load.sbase = 16;
  std::vector<uint32_t> program;
  rocjitsu::waitcheck_test::append_inst(program, load);
  program.insert(program.end(), {0xD6FC0205u, 0x00201208u, 0xBFB00000u});
  const auto image = rocjitsu::waitcheck_test::make_gfx_symbol_less_code_object(
      program, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1201);

  const auto analyze = [&](uint32_t wave_size, size_t options_size) {
    CallbackState state;
    auto options = callback_options(state);
    options.fallback_wavefront_size = wave_size;
    options.struct_size = options_size;
    auto result = initialized_result();
    EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
              ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  };
  analyze(0, sizeof(rj_experimental_waitcheck_options_t));
  analyze(32, sizeof(rj_experimental_waitcheck_options_t));
  analyze(64, sizeof(rj_experimental_waitcheck_options_t));
  analyze(64, offsetof(rj_experimental_waitcheck_options_t, fallback_wavefront_size));

  CallbackState invalid_state;
  auto invalid_options = callback_options(invalid_state);
  auto result = initialized_result();
  const auto clean = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  ASSERT_EQ(rj_experimental_waitcheck_analyze(clean.data(), clean.size(), nullptr, &result),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_EQ(result.passed, 1u);
  invalid_options.fallback_wavefront_size = 16;
  EXPECT_EQ(
      rj_experimental_waitcheck_analyze(image.data(), image.size(), &invalid_options, &result),
      ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(result.passed, 0u);
  EXPECT_EQ(result.instructions_analyzed, 0u);
  EXPECT_EQ(result.target, ROCJITSU_CODE_TARGET_INVALID);
}

TEST(WaitcheckCApiTest, ReportsGfx950CounterParityWithoutChangingPassStatus) {
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"strong_wait",
        {0xE0501000u, 0x80000008u, // buffer_load_dword v0, v8, s[0:3] offen
         0xE05D1000u, 0x80100008u, // buffer_load_dwordx4 ... lds
         0xBF8C0F70u,              // s_waitcnt vmcnt(0); vmcnt(1) is sufficient
         0x7E020300u,              // v_mov_b32 v1, v0
         0xBF810000u}}},           // s_endpgm
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  CallbackState state;
  rj_experimental_waitcheck_options_t options = callback_options(state);
  options.check_counter_parity = 1;
  options.counter_parity_callback = capture_counter_parity;
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.target, ROCJITSU_CODE_TARGET_GFX950);
  EXPECT_EQ(result.passed, 1u);
  EXPECT_EQ(result.diagnostics_observed, 0u);
  EXPECT_EQ(result.counter_parity_wait_groups, 1u);
  EXPECT_EQ(result.counter_parity_fields_checked, 1u);
  EXPECT_EQ(result.counter_parity_exact, 0u);
  EXPECT_EQ(result.counter_underaccounting_observed, 1u);
  EXPECT_EQ(result.counter_unmodeled_wait_observed, 0u);
  EXPECT_EQ(result.counter_parity_indeterminate_groups, 0u);
  EXPECT_EQ(result.counter_parity_diagnostics_reported, 1u);
  EXPECT_EQ(result.counter_parity_diagnostics_truncated, 0u);
  EXPECT_EQ(result.counter_parity_evaluated, 1u);
  ASSERT_EQ(state.counter_parity_diagnostics.size(), 1u);
  EXPECT_TRUE(state.diagnostics.empty());
  EXPECT_TRUE(state.errors.empty());

  const auto &diagnostic = state.counter_parity_diagnostics.front();
  EXPECT_EQ(diagnostic.struct_size, sizeof(rj_experimental_waitcheck_counter_parity_diagnostic_t));
  EXPECT_EQ(diagnostic.abi_version, ROCJITSU_EXPERIMENTAL_WAITCHECK_ABI_VERSION);
  EXPECT_EQ(diagnostic.kind,
            ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_MODELED_UNDERACCOUNTING);
  EXPECT_STREQ(rj_experimental_waitcheck_counter_parity_kind_name(diagnostic.kind),
               "modeled-counter-underaccounting");
  EXPECT_TRUE(diagnostic.has_kernel);
  EXPECT_EQ(diagnostic.kernel_name, "strong_wait");
  EXPECT_EQ(diagnostic.kernel_entry_offset, 0u);
  EXPECT_EQ(diagnostic.counter, ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_LOAD);
  EXPECT_EQ(diagnostic.emitted_count, 0u);
  EXPECT_EQ(diagnostic.required_count, 1u);
  EXPECT_TRUE(diagnostic.has_required_dependency);
  EXPECT_EQ(diagnostic.access, ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_USE);
  EXPECT_EQ(diagnostic.reg.register_class, ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_VGPR);
  EXPECT_EQ(diagnostic.reg.index, 0u);
  EXPECT_EQ(diagnostic.reg.width, 1u);
  EXPECT_EQ(diagnostic.section_name, ".text");
  EXPECT_EQ(diagnostic.wait_section_offset, 16u);
  EXPECT_EQ(diagnostic.consumer_section_offset, 20u);
  EXPECT_EQ(diagnostic.producer_section_offset, 0u);
  EXPECT_FALSE(diagnostic.wait_instruction.empty());
  EXPECT_FALSE(diagnostic.consumer_instruction.empty());
  EXPECT_FALSE(diagnostic.producer_instruction.empty());
}

TEST(WaitcheckCApiTest, ReportsSplitCounterAuditOnlyWhenRequested) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  rj_experimental_waitcheck_options_t options{};
  ASSERT_EQ(rj_experimental_waitcheck_options_init(&options, sizeof(options)),
            ROCJITSU_STATUS_SUCCESS);
  options.check_counter_parity = 1;
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.target, ROCJITSU_CODE_TARGET_GFX1200);
  EXPECT_EQ(result.counter_parity_evaluated, 1u);
  EXPECT_EQ(result.counter_parity_wait_groups, 1u);
  EXPECT_EQ(result.counter_parity_fields_checked, 1u);
  EXPECT_EQ(result.counter_parity_exact, 1u);

  options.check_counter_parity = 0;
  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.counter_parity_evaluated, 0u);
  EXPECT_EQ(result.counter_parity_fields_checked, 0u);
}

TEST(WaitcheckCApiTest, ReportsStructuredDiagnosticFromHazardousBuffer) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  CallbackState state;
  const rj_experimental_waitcheck_options_t options = callback_options(state);
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.passed, 0u);
  EXPECT_EQ(result.struct_size, sizeof(result));
  EXPECT_EQ(result.abi_version, ROCJITSU_EXPERIMENTAL_WAITCHECK_ABI_VERSION);
  EXPECT_EQ(result.target, ROCJITSU_CODE_TARGET_GFX1200);
  EXPECT_STREQ(rj_experimental_waitcheck_target_name(result.target), "gfx1200");
  EXPECT_GT(result.instructions_analyzed, 0u);
  EXPECT_EQ(result.kernels_discovered, 1u);
  EXPECT_EQ(result.kernels_analyzed, 1u);
  EXPECT_EQ(result.diagnostics_observed, 1u);
  EXPECT_EQ(result.diagnostics_reported, 1u);
  EXPECT_EQ(result.diagnostics_truncated, 0u);
  EXPECT_EQ(result.stopped_early, 0u);
  ASSERT_EQ(state.diagnostics.size(), 1u);
  EXPECT_TRUE(state.errors.empty());

  const OwnedDiagnostic &diagnostic = state.diagnostics.front();
  EXPECT_EQ(diagnostic.struct_size, sizeof(rj_experimental_waitcheck_diagnostic_t));
  EXPECT_EQ(diagnostic.abi_version, ROCJITSU_EXPERIMENTAL_WAITCHECK_ABI_VERSION);
  EXPECT_TRUE(diagnostic.has_kernel);
  EXPECT_EQ(diagnostic.kernel_name, "waitcheck");
  EXPECT_EQ(diagnostic.kernel_entry_offset, 0u);
  EXPECT_EQ(diagnostic.code, ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_WAIT_COUNTER);
  EXPECT_STREQ(rj_experimental_waitcheck_diagnostic_code_name(diagnostic.code), "wait-counter");
  EXPECT_EQ(diagnostic.counter, ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_LOAD);
  EXPECT_EQ(diagnostic.access, ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_USE);
  EXPECT_EQ(diagnostic.reg.register_class, ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_VGPR);
  EXPECT_EQ(diagnostic.reg.index, 0u);
  EXPECT_EQ(diagnostic.reg.width, 1u);
  EXPECT_EQ(diagnostic.section_name, ".text");
  EXPECT_GT(diagnostic.section_offset, diagnostic.producer_section_offset);
  EXPECT_FALSE(diagnostic.instruction.empty());
  EXPECT_FALSE(diagnostic.producer_instruction.empty());
  EXPECT_EQ(diagnostic.required_count, 0u);
  EXPECT_NE(diagnostic.message.find("missing s_wait_loadcnt"), std::string::npos);
  EXPECT_FALSE(diagnostic.path_search_incomplete);
}

TEST(WaitcheckCApiTest, MarksDiagnosticsWhosePathSearchIsInconclusive) {
  // The original ABI version 1 diagnostic ended with code and its tail
  // padding. A field inside that size would read padding from older libraries.
  constexpr size_t v1_end = offsetof(rj_experimental_waitcheck_diagnostic_t, code) +
                            sizeof(rj_experimental_waitcheck_diagnostic_code_t);
  constexpr size_t v1_size = (v1_end + alignof(rj_experimental_waitcheck_diagnostic_t) - 1) /
                             alignof(rj_experimental_waitcheck_diagnostic_t) *
                             alignof(rj_experimental_waitcheck_diagnostic_t);
  static_assert(offsetof(rj_experimental_waitcheck_diagnostic_t, path_search_incomplete) >=
                v1_size);

  // When s4 != 1 the load issues and the drain is skipped. Bit 0 of s7
  // decides whether the read executes, and the path search does not model
  // that, so the diagnostic is reported and marked.
  const auto image = rocjitsu::waitcheck_test::make_gfx942_code_object({
      0xbf068104u,              // s_cmp_eq_u32 s4, 1
      0xbf850002u,              // s_cbranch_scc1 +2
      0xe0501000u, 0x80040002u, // buffer_load_dword v0, v2, s[16:19], 0 offen
      0xbf108007u,              // s_setvskip s7, 0
      0xbf068104u,              // s_cmp_eq_u32 s4, 1
      0xbf840001u,              // s_cbranch_scc0 +1
      0xbf8c0f70u,              // s_waitcnt vmcnt(0)
      0x7e020300u,              // v_mov_b32 v1, v0
      0xbf810000u,              // s_endpgm
  });
  CallbackState state;
  const rj_experimental_waitcheck_options_t options = callback_options(state);
  rj_experimental_waitcheck_result_t result = initialized_result();
  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.passed, 0u);
  ASSERT_EQ(state.diagnostics.size(), 1u);
  const OwnedDiagnostic &diagnostic = state.diagnostics.front();
  EXPECT_GE(diagnostic.struct_size, kPathSearchIncompleteEnd);
  EXPECT_EQ(diagnostic.reg.index, 0u);
  EXPECT_TRUE(diagnostic.path_search_incomplete);
}

TEST(WaitcheckCApiTest, ReportsControlTransferHazardsThroughDedicatedAccess) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_code_object(
      {rocjitsu::waitcheck_test::v_add_f32_e32_word(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0),
       rocjitsu::build_s_mov_b32(/*sdst=*/2, /*ssrc0=*/128, rocjitsu::IsaFamily::Rdna4).value(),
       rocjitsu::build_s_setpc_b64(/*ssrc0=*/8, rocjitsu::IsaFamily::Rdna4).value()});
  CallbackState state;
  const rj_experimental_waitcheck_options_t options = callback_options(state);
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  EXPECT_EQ(result.target, ROCJITSU_CODE_TARGET_GFX1201);
  EXPECT_EQ(result.instructions_analyzed, 3u);
  EXPECT_EQ(result.passed, 0u);
  ASSERT_EQ(state.diagnostics.size(), 1u);

  const OwnedDiagnostic &diagnostic = state.diagnostics.front();
  EXPECT_EQ(diagnostic.code, ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_SGPR_DEPCTR);
  EXPECT_EQ(diagnostic.counter, ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_DEPCTR);
  EXPECT_EQ(diagnostic.access, ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_CONTROL_TRANSFER);
  EXPECT_EQ(diagnostic.reg.register_class, ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_SGPR);
  EXPECT_EQ(diagnostic.reg.index, 2u);
  EXPECT_NE(diagnostic.instruction.find("s_setpc_b64"), std::string::npos);
  EXPECT_NE(diagnostic.message.find("control transfer"), std::string::npos);
  ASSERT_EQ(state.errors.size(), 1u);
  EXPECT_NE(state.errors.front().find("incomplete control flow"), std::string::npos);
}

TEST(WaitcheckCApiTest, DiagnosticCodesAndNames) {
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_UNKNOWN == 0);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_WAIT_COUNTER == 1);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_SGPR_DEPCTR == 2);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_ASYNC_BARRIER_PRE_WAIT == 3);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_ASYNC_BARRIER_POST_WAIT == 4);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_VA_VDST == 5);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_USE == 0);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_DEF == 1);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_MEMORY_ORDER == 2);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_PROGRAM_END == 3);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_CONTROL_TRANSFER == 4);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_INVALID == 5);

  EXPECT_STREQ(rj_experimental_waitcheck_diagnostic_code_name(
                   ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_UNKNOWN),
               "unknown");
  EXPECT_STREQ(rj_experimental_waitcheck_diagnostic_code_name(
                   ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_WAIT_COUNTER),
               "wait-counter");
  EXPECT_STREQ(rj_experimental_waitcheck_diagnostic_code_name(
                   ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_SGPR_DEPCTR),
               "sgpr-depctr");
  EXPECT_STREQ(rj_experimental_waitcheck_diagnostic_code_name(
                   ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_ASYNC_BARRIER_PRE_WAIT),
               "async-barrier-pre-wait");
  EXPECT_STREQ(rj_experimental_waitcheck_diagnostic_code_name(
                   ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_ASYNC_BARRIER_POST_WAIT),
               "async-barrier-post-wait");
  EXPECT_STREQ(rj_experimental_waitcheck_diagnostic_code_name(
                   ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_VA_VDST),
               "va-vdst");
  EXPECT_STREQ(rj_experimental_waitcheck_diagnostic_code_name(
                   static_cast<rj_experimental_waitcheck_diagnostic_code_t>(1234)),
               "unknown");

  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_UNKNOWN == 0);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_MODELED_UNDERACCOUNTING == 1);
  static_assert(ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_UNMODELED_EMITTED_WAIT == 2);
  EXPECT_STREQ(rj_experimental_waitcheck_counter_parity_kind_name(
                   ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_UNKNOWN),
               "unknown");
  EXPECT_STREQ(rj_experimental_waitcheck_counter_parity_kind_name(
                   ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_MODELED_UNDERACCOUNTING),
               "modeled-counter-underaccounting");
  EXPECT_STREQ(rj_experimental_waitcheck_counter_parity_kind_name(
                   ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_UNMODELED_EMITTED_WAIT),
               "unmodeled-emitted-wait");
  EXPECT_STREQ(rj_experimental_waitcheck_counter_parity_kind_name(
                   static_cast<rj_experimental_waitcheck_counter_parity_kind_t>(1234)),
               "unknown");
}

TEST(WaitcheckCApiTest, SupportsRdna35Targets) {
  for (const auto &[image, expected_target, expected_name] :
       std::array{std::tuple{rocjitsu::waitcheck_test::make_gfx1150_missing_wait_code_object(),
                             ROCJITSU_CODE_TARGET_GFX1150, "gfx1150"},
                  std::tuple{rocjitsu::waitcheck_test::make_gfx1151_missing_wait_code_object(),
                             ROCJITSU_CODE_TARGET_GFX1151, "gfx1151"}}) {
    CallbackState state;
    const rj_experimental_waitcheck_options_t options = callback_options(state);
    rj_experimental_waitcheck_result_t result = initialized_result();

    ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
              ROCJITSU_STATUS_SUCCESS);
    EXPECT_EQ(result.target, expected_target);
    EXPECT_STREQ(rj_experimental_waitcheck_target_name(result.target), expected_name);
    EXPECT_EQ(result.passed, 0u);
    ASSERT_EQ(state.diagnostics.size(), 1u);
    EXPECT_EQ(state.diagnostics[0].code, ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_WAIT_COUNTER);
  }
}

TEST(WaitcheckCApiTest, LegacyScalarMemoryUsesLgkmcntSlot) {
  const auto image = rocjitsu::waitcheck_test::make_gfx942_code_object(
      {0xC0020100u, 0x00000000u, 0xBE880004u, 0xBF810000u});
  CallbackState state;
  const rj_experimental_waitcheck_options_t options = callback_options(state);
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.target, ROCJITSU_CODE_TARGET_GFX942);
  EXPECT_EQ(result.passed, 0u);
  ASSERT_EQ(state.diagnostics.size(), 1u);
  EXPECT_EQ(state.diagnostics[0].counter, ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_DS);
  EXPECT_NE(state.diagnostics[0].message.find("lgkmcnt"), std::string::npos);
}

TEST(WaitcheckCApiTest, ReportsDistinctGfx1251Target) {
  const auto image = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xBFB00000U}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1251);
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.target, ROCJITSU_CODE_TARGET_GFX1251);
  EXPECT_STREQ(rj_experimental_waitcheck_target_name(result.target), "gfx1251");
  EXPECT_EQ(result.passed, 1u);
}

TEST(WaitcheckCApiTest, CleanBufferPassesWithNullOptions) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.passed, 1u);
  EXPECT_EQ(result.diagnostics_observed, 0u);
  EXPECT_EQ(result.diagnostics_reported, 0u);
}

TEST(WaitcheckCApiTest, HazardsStillFailWithoutDiagnosticCallback) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.passed, 0u);
  EXPECT_EQ(result.diagnostics_observed, 1u);
  EXPECT_EQ(result.diagnostics_reported, 0u);
  EXPECT_EQ(result.diagnostics_truncated, 1u);
}

TEST(WaitcheckCApiTest, SelectsOneKernelByTextEntryOffset) {
  std::vector<uint32_t> hazardous;
  rocjitsu::waitcheck_test::append_inst(hazardous, rocjitsu::waitcheck_test::global_load_b32(0));
  rocjitsu::waitcheck_test::append_inst(hazardous, rocjitsu::waitcheck_test::v_mov_b32(1, 0));
  hazardous.push_back(0xBFB00000U); // s_endpgm
  const std::vector<uint32_t> clean{0xBFB00000U};
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"hazardous", hazardous}, {"clean", clean}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1200);

  CallbackState state;
  rj_experimental_waitcheck_options_t options = callback_options(state);
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze_kernel(
                image.data(), image.size(), hazardous.size() * sizeof(uint32_t), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.passed, 1u);
  EXPECT_EQ(result.kernels_discovered, 2u);
  EXPECT_EQ(result.kernels_analyzed, 1u);
  EXPECT_EQ(result.diagnostics_observed, 0u);
  EXPECT_TRUE(state.diagnostics.empty());
  EXPECT_TRUE(state.errors.empty());

  ASSERT_EQ(
      rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0, &options, &result),
      ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.passed, 0u);
  EXPECT_EQ(result.kernels_analyzed, 1u);
  EXPECT_EQ(result.diagnostics_observed, 1u);
  ASSERT_EQ(state.diagnostics.size(), 1u);
  EXPECT_EQ(state.diagnostics.front().kernel_name, "hazardous");
  EXPECT_EQ(state.diagnostics.front().kernel_entry_offset, 0u);
}

TEST(WaitcheckCApiTest, LoaderWritesCanChangeExecAndKernelDescriptors) {
  // The zero literal in s_mov_b32 exec_lo skips the export. A loader
  // write can enable lanes and make the next EXEC write require expcnt(0).
  std::vector<uint32_t> words{0xbefe00ff, 0, 0xf8000001, 0, 0xbefe0081, 0xbfb00000};
  const auto make_object = [&] {
    return rocjitsu::waitcheck_test::make_gfx_code_object(
        words, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1100, /*wave32=*/true);
  };
  const auto original = make_object();
  auto result = initialized_result();
  ASSERT_EQ(rj_experimental_waitcheck_analyze(original.data(), original.size(), nullptr, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.passed, 1u);
  words[1] = 1;
  const auto active = make_object();
  ASSERT_EQ(rj_experimental_waitcheck_analyze(active.data(), active.size(), nullptr, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.diagnostics_observed, 1u);

  for (uint32_t target : {1u, 2u}) {
    auto image = original;
    image.resize(image.size() + sizeof(Elf64_Shdr) + sizeof(Elf64_Rela));
    auto *header = reinterpret_cast<Elf64_Ehdr *>(image.data());
    auto *sections = reinterpret_cast<Elf64_Shdr *>(image.data() + header->e_shoff);
    auto &relocs = sections[header->e_shnum++];
    relocs.sh_type = SHT_RELA;
    relocs.sh_link = 3;
    relocs.sh_offset = image.size() - sizeof(Elf64_Rela);
    relocs.sh_size = relocs.sh_entsize = sizeof(Elf64_Rela);
    Elf64_Rela write{};
    write.r_offset = sections[target].sh_addr + (target == 1 ? 4 : 16);
    write.r_info = ELF64_R_INFO(2, rocjitsu::R_AMDGPU_ABS32_LO);
    std::memcpy(image.data() + relocs.sh_offset, &write, sizeof(write));

    CallbackState state;
    auto options = callback_options(state);
    EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
              ROCJITSU_STATUS_INVALID_CODE_OBJECT);
    EXPECT_EQ(result.passed, 0u);
    EXPECT_EQ(result.instructions_analyzed, 0u);
    ASSERT_EQ(state.errors.size(), 1u);
    EXPECT_NE(state.errors.front().find("dynamic relocation"), std::string::npos);
    EXPECT_EQ(
        rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0, nullptr, &result),
        ROCJITSU_STATUS_INVALID_CODE_OBJECT);

    // One wide write can also overlap the first word from outside the range.
    write.r_info = ELF64_R_INFO(2, rocjitsu::R_AMDGPU_ABS64);
    write.r_offset = sections[target].sh_addr - 4;
    std::memcpy(image.data() + relocs.sh_offset, &write, sizeof(write));
    EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
              ROCJITSU_STATUS_INVALID_CODE_OBJECT);

    // ROCr skips retained relocations that name an explicit target section.
    relocs.sh_info = target;
    ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
              ROCJITSU_STATUS_SUCCESS);
    EXPECT_EQ(result.passed, 1u);
    // A dynamic write to data after the descriptor does not affect analysis.
    relocs.sh_info = 0;
    write.r_offset = sections[2].sh_addr + sections[2].sh_size;
    std::memcpy(image.data() + relocs.sh_offset, &write, sizeof(write));
    ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
              ROCJITSU_STATUS_SUCCESS);
    EXPECT_EQ(result.passed, 1u);
  }
}

TEST(WaitcheckCApiTest, LoaderWriteOutsideTextPreventsScopedRecovery) {
  for (auto type : {SHT_PROGBITS, SHT_NOBITS}) {
    auto image = rocjitsu::waitcheck_test::make_gfx950_shared_wait_code_object();
    image.resize(image.size() + 2 * sizeof(Elf64_Shdr) + sizeof(Elf64_Rela));
    auto *header = reinterpret_cast<Elf64_Ehdr *>(image.data());
    auto *sections = reinterpret_cast<Elf64_Shdr *>(image.data() + header->e_shoff);
    auto *loads = reinterpret_cast<Elf64_Phdr *>(image.data() + header->e_phoff);
    auto &code = sections[header->e_shnum++];
    code.sh_type = type;
    code.sh_flags = SHF_ALLOC | SHF_EXECINSTR;
    code.sh_addr = loads[0].p_vaddr + loads[0].p_memsz;
    code.sh_offset = loads[0].p_offset + loads[0].p_filesz;
    code.sh_size = 4;
    loads[0].p_memsz += code.sh_size;
    if (type == SHT_PROGBITS) {
      loads[0].p_filesz += code.sh_size;
    }

    auto &relocs = sections[header->e_shnum++];
    relocs.sh_type = SHT_RELA;
    relocs.sh_link = 3;
    relocs.sh_offset = image.size() - sizeof(Elf64_Rela);
    relocs.sh_size = relocs.sh_entsize = sizeof(Elf64_Rela);
    const Elf64_Rela write{code.sh_addr, ELF64_R_INFO(2, rocjitsu::R_AMDGPU_ABS32_LO), 0};
    std::memcpy(image.data() + relocs.sh_offset, &write, sizeof(write));
    CallbackState state;
    auto options = callback_options(state);
    auto result = initialized_result();
    EXPECT_EQ(
        rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0, &options, &result),
        ROCJITSU_STATUS_INVALID_CODE_OBJECT);
    ASSERT_EQ(state.errors.size(), 1u);
    EXPECT_NE(state.errors.front().find("dynamic relocation"), std::string::npos);
    EXPECT_EQ(result.instructions_analyzed, 0u);
  }
}

TEST(WaitcheckCApiTest, UnindexedCallerPreventsWeakeningASharedWait) {
  auto image = rocjitsu::waitcheck_test::make_gfx950_shared_wait_code_object();
  CallbackState state;
  auto options = callback_options(state);
  options.check_counter_parity = 1;
  options.counter_parity_callback = capture_counter_parity;
  auto result = initialized_result();
  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.counter_parity_exact, 1u);

  const auto *header = reinterpret_cast<const Elf64_Ehdr *>(image.data());
  const auto *sections = reinterpret_cast<const Elf64_Shdr *>(image.data() + header->e_shoff);
  auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + sections[3].sh_offset);
  symbols[1].st_size = 0;
  EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  EXPECT_EQ(result.counter_parity_wait_groups, 1u);
  EXPECT_EQ(result.counter_parity_indeterminate_groups, 1u);
  EXPECT_EQ(result.counter_parity_fields_checked, 0u);
  EXPECT_EQ(result.counter_parity_exact, 0u);
  EXPECT_EQ(result.counter_underaccounting_observed, 0u);
  EXPECT_EQ(result.counter_unmodeled_wait_observed, 0u);
  EXPECT_EQ(result.counter_parity_diagnostics_reported, 0u);
  EXPECT_EQ(result.counter_parity_diagnostics_truncated, 0u);
  EXPECT_TRUE(state.counter_parity_diagnostics.empty());

  const auto partial = rocjitsu::waitcheck_test::make_gfx1201_unindexed_kernel_code_object(true);
  EXPECT_EQ(rj_experimental_waitcheck_analyze(partial.data(), partial.size(), &options, &result),
            ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  ASSERT_EQ(state.diagnostics.size(), 1u);
  EXPECT_EQ(state.diagnostics.front().kernel_name, "sibling");
}

TEST(WaitcheckCApiTest, InterruptedParityIncludesIndeterminateBlockBoundaries) {
  // The branches split vmcnt(0), vmcnt(1), vmcnt(0) across three blocks.
  // The first two groups cannot be separated from the following wait.
  const std::vector<uint32_t> split{0xbf850002, 0xbf860002, 0xbf8c0f70, 0xbf8c0f71,
                                    0xbf8c0f70, 0x7e020300, 0xbf810000};
  const auto target = rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950;
  const auto complete = rocjitsu::waitcheck_test::make_gfx_code_object(split, target);
  auto result = initialized_result();
  CallbackState state;
  auto options = callback_options(state);
  options.check_counter_parity = 1;
  options.counter_parity_callback = capture_counter_parity;
  ASSERT_EQ(rj_experimental_waitcheck_analyze(complete.data(), complete.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.counter_parity_wait_groups, 3u);
  EXPECT_EQ(result.counter_parity_indeterminate_groups, 2u);
  EXPECT_EQ(result.counter_parity_fields_checked, 1u);

  for (bool stop : {false, true}) {
    state = {};
    const std::vector<uint32_t> invalid{0xffffffff, 0xffffffff};
    const std::vector<uint32_t> hazard{0xe0501000, 0x80000008, 0x7e020300, 0xbf810000};
    const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
        {{"split", split}, {"second", stop ? hazard : invalid}}, target);
    options.stop_after_first_diagnostic = stop;
    EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
              stop ? ROCJITSU_STATUS_SUCCESS : ROCJITSU_STATUS_INVALID_CODE_OBJECT);
    EXPECT_EQ(result.stopped_early, stop);
    EXPECT_EQ(result.counter_parity_wait_groups, 3u);
    EXPECT_EQ(result.counter_parity_indeterminate_groups, 3u);
    EXPECT_EQ(result.counter_parity_fields_checked, 0u);
    EXPECT_TRUE(state.counter_parity_diagnostics.empty());
  }
}

TEST(WaitcheckCApiTest, RejectsPartialInventoryButCanSelectIndexedSibling) {
  using rocjitsu::waitcheck_test::DescriptorFault;
  for (auto fault : {DescriptorFault::EntryOutsideText, DescriptorFault::Unsized}) {
    const auto image =
        rocjitsu::waitcheck_test::make_gfx1201_unindexed_kernel_code_object(false, fault);
    CallbackState state;
    auto options = callback_options(state);
    auto result = initialized_result();
    EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
              ROCJITSU_STATUS_INVALID_CODE_OBJECT);
    EXPECT_EQ(result.passed, 0u);
    EXPECT_EQ(result.kernels_discovered, 2u);
    EXPECT_EQ(result.kernels_analyzed, 1u);
    ASSERT_EQ(state.errors.size(), 1u);
    EXPECT_NE(state.errors.front().find("unindexed.kd"), std::string::npos);

    result = initialized_result();
    ASSERT_EQ(
        rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0, nullptr, &result),
        ROCJITSU_STATUS_SUCCESS);
    EXPECT_EQ(result.passed, 1u);
    EXPECT_EQ(result.kernels_analyzed, 1u);
  }
}

TEST(WaitcheckCApiTest, UnsizedAliasAtIndexedDescriptorAddressIsCovered) {
  auto image = rocjitsu::waitcheck_test::make_gfx1201_unindexed_kernel_code_object(
      false, rocjitsu::waitcheck_test::DescriptorFault::Unsized);
  const auto *header = reinterpret_cast<const Elf64_Ehdr *>(image.data());
  const auto *sections = reinterpret_cast<const Elf64_Shdr *>(image.data() + header->e_shoff);
  auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + sections[3].sh_offset);
  symbols[3].st_value = symbols[1].st_value;
  auto result = initialized_result();
  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.passed, 1u);
  EXPECT_EQ(result.kernels_discovered, 1u);
  EXPECT_EQ(result.kernels_analyzed, 1u);
}

TEST(WaitcheckCApiTest, SelectedKernelIgnoresUnrelatedExecutableSection) {
  auto image = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  auto *header = reinterpret_cast<Elf64_Ehdr *>(image.data());
  auto *sections = reinterpret_cast<Elf64_Shdr *>(image.data() + header->e_shoff);
  sections[2].sh_flags |= SHF_EXECINSTR;

  auto result = initialized_result();
  EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
            ROCJITSU_STATUS_INVALID_CODE_OBJECT);

  result = initialized_result();
  ASSERT_EQ(
      rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0, nullptr, &result),
      ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.passed, 1u);
  EXPECT_EQ(result.kernels_discovered, 1u);
  EXPECT_EQ(result.kernels_analyzed, 1u);
}

TEST(WaitcheckCApiTest, FunctionEntryRequiresExplicitWaveSizeWithoutDescriptor) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_function_only_padded_code_object();
  auto result = initialized_result();

  CallbackState state;
  auto options = callback_options(state);
  EXPECT_EQ(
      rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0x10, &options, &result),
      ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  EXPECT_EQ(result.instructions_analyzed, 0u);
  EXPECT_EQ(result.diagnostics_observed, 0u);
  EXPECT_TRUE(state.diagnostics.empty());
  state.errors.clear();

  options.fallback_wavefront_size = 32;
  result = initialized_result();
  ASSERT_EQ(
      rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0x10, &options, &result),
      ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  EXPECT_EQ(result.passed, 0u);
  EXPECT_EQ(result.diagnostics_observed, 1u);
  ASSERT_EQ(state.diagnostics.size(), 1u);
  EXPECT_FALSE(state.diagnostics.front().has_kernel);
  ASSERT_EQ(state.errors.size(), 1u);
  EXPECT_NE(state.errors.front().find("no VGPR allocation"), std::string::npos);
}

TEST(WaitcheckCApiTest, SelectedEntryDoesNotIgnoreUnindexedAliases) {
  for (bool same_wave : {false, true}) {
    const auto image =
        rocjitsu::waitcheck_test::make_gfx1201_unindexed_alias_code_object(same_wave);
    CallbackState state;
    auto options = callback_options(state);
    auto result = initialized_result();
    EXPECT_EQ(
        rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0, &options, &result),
        ROCJITSU_STATUS_INVALID_CODE_OBJECT);
    EXPECT_EQ(result.passed, 0u);
    EXPECT_EQ(result.kernels_discovered, 2u);
    EXPECT_EQ(result.kernels_analyzed, 1u);
    ASSERT_EQ(state.errors.size(), 1u);
    EXPECT_NE(state.errors.front().find("alias.kd"), std::string::npos);
  }
}

TEST(WaitcheckCApiTest, SelectedEntryRequiresEnoughBytesToExcludeUnindexedDescriptor) {
  auto image = rocjitsu::waitcheck_test::make_gfx1201_unindexed_kernel_code_object(
      false, rocjitsu::waitcheck_test::DescriptorFault::Unsized);
  const auto *header = reinterpret_cast<const Elf64_Ehdr *>(image.data());
  auto *sections = reinterpret_cast<Elf64_Shdr *>(image.data() + header->e_shoff);
  sections[2].sh_size = 64;
  auto result = initialized_result();
  EXPECT_EQ(
      rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0, nullptr, &result),
      ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  EXPECT_EQ(result.passed, 0u);
}

TEST(WaitcheckCApiTest, SharedEntryChecksBothWaveModes) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_shared_entry_code_object();
  CallbackState state;
  auto options = callback_options(state);
  auto result = initialized_result();
  ASSERT_EQ(
      rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0, &options, &result),
      ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.kernels_analyzed, 2u);
  EXPECT_EQ(result.passed, 0u);
  ASSERT_EQ(state.diagnostics.size(), 1u);
  EXPECT_EQ(state.diagnostics.front().kernel_name, "wave64");
  EXPECT_EQ(state.diagnostics.front().access, ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_DEF);
  EXPECT_EQ(state.diagnostics.front().reg.index, 3u);
}

TEST(WaitcheckCApiTest, UnmodeledWaitIsSeparateFromModeledCounterFindings) {
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"wait", {0xbfc00000u, 0xbfb00000u}}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1200);
  CallbackState state;
  auto options = callback_options(state);
  options.check_counter_parity = 1;
  auto result = initialized_result();
  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.counter_underaccounting_observed, 0u);
  EXPECT_EQ(result.counter_unmodeled_wait_observed, 1u);
  EXPECT_EQ(result.passed, 1u);

  options.counter_parity_callback = capture_counter_parity;
  options.max_counter_parity_diagnostics = 0;
  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.counter_unmodeled_wait_observed, 1u);
  EXPECT_EQ(result.counter_parity_diagnostics_reported, 0u);
  EXPECT_EQ(result.counter_parity_diagnostics_truncated, 1u);
  EXPECT_TRUE(state.counter_parity_diagnostics.empty());
}

TEST(WaitcheckCApiTest, DiagnosticLimitReportsTruncationAndPreservesFailure) {
  std::vector<uint32_t> hazardous;
  rocjitsu::waitcheck_test::append_inst(hazardous, rocjitsu::waitcheck_test::global_load_b32(0));
  rocjitsu::waitcheck_test::append_inst(hazardous, rocjitsu::waitcheck_test::v_mov_b32(1, 0));
  hazardous.push_back(0xBFB00000U); // s_endpgm
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first", hazardous}, {"second", hazardous}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1200);
  CallbackState state;
  rj_experimental_waitcheck_options_t options = callback_options(state);
  options.max_diagnostics = 1;
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.passed, 0u);
  EXPECT_EQ(result.kernels_discovered, 2u);
  EXPECT_EQ(result.kernels_analyzed, 2u);
  EXPECT_EQ(result.diagnostics_observed, 2u);
  EXPECT_EQ(result.diagnostics_reported, 1u);
  EXPECT_EQ(result.diagnostics_truncated, 1u);
  EXPECT_EQ(state.diagnostics.size(), 1u);
}

TEST(WaitcheckCApiTest, StorageCapDoesNotLimitObservedCount) {
  const auto image = rocjitsu::waitcheck_test::make_diagnostic_count_code_object(80);
  for (size_t cap : {0u, 1u, 32u, 80u, 100u}) {
    SCOPED_TRACE(cap);
    CallbackState state;
    rj_experimental_waitcheck_options_t options = callback_options(state);
    options.max_diagnostics = cap;
    rj_experimental_waitcheck_result_t result = initialized_result();
    ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
              ROCJITSU_STATUS_SUCCESS);
    EXPECT_EQ(result.diagnostics_observed, 80u);
    EXPECT_EQ(result.diagnostics_reported, std::min(cap, size_t{80}));
    EXPECT_EQ(result.diagnostics_truncated, cap < 80);
    EXPECT_EQ(state.diagnostics.size(), std::min(cap, size_t{80}));
    EXPECT_EQ(result.stopped_early, 0u);
    EXPECT_EQ(result.instructions_analyzed, 241u);
    EXPECT_EQ(result.memory_events_tracked, 80u);
  }
}

TEST(WaitcheckCApiTest, StopAfterFirstStillStopsWithZeroStorage) {
  const auto image = rocjitsu::waitcheck_test::make_diagnostic_count_code_object(80);
  CallbackState state;
  rj_experimental_waitcheck_options_t options = callback_options(state);
  options.max_diagnostics = 0;
  options.stop_after_first_diagnostic = 1;
  rj_experimental_waitcheck_result_t result = initialized_result();
  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.diagnostics_observed, 1u);
  EXPECT_EQ(result.diagnostics_reported, 0u);
  EXPECT_TRUE(state.diagnostics.empty());
  EXPECT_EQ(result.stopped_early, 1u);
  EXPECT_EQ(result.diagnostics_truncated, 1u);
  EXPECT_LT(result.instructions_analyzed, 241u);
}

TEST(WaitcheckCApiTest, StopAfterFirstLimitsDependenciesOfOneInstruction) {
  using namespace rocjitsu::waitcheck_test;
  std::vector<uint32_t> words;
  for (uint32_t dst : {0u, 1u}) {
    auto load = global_load_b32(dst);
    load.vaddr = 2; // Keep the address in bounds for the smaller dispatch descriptor.
    append_inst(words, load);
  }
  const auto use_offset = words.size() * sizeof(uint32_t);
  words.push_back(v_add_f32_e32_word(3, 256, 1)); // v_add_f32 v3, v0, v1
  words.push_back(0xbfb00000);                    // s_endpgm
  const auto image = make_gfx1201_code_object(words);
  for (bool stop : {false, true}) {
    for (size_t cap : {0u, 2u}) {
      CallbackState state;
      auto options = callback_options(state);
      options.max_diagnostics = cap;
      options.stop_after_first_diagnostic = stop;
      auto result = initialized_result();
      ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
                ROCJITSU_STATUS_SUCCESS);
      const size_t observed = stop ? 1 : 2;
      EXPECT_EQ(result.diagnostics_observed, observed);
      EXPECT_EQ(result.diagnostics_reported, std::min(cap, observed));
      EXPECT_EQ(state.diagnostics.size(), std::min(cap, observed));
      for (const auto &diagnostic : state.diagnostics) {
        EXPECT_EQ(diagnostic.section_offset, use_offset);
        EXPECT_EQ(diagnostic.counter, ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_LOAD);
      }
      EXPECT_EQ(result.stopped_early, stop);
      EXPECT_EQ(result.diagnostics_truncated, stop || cap == 0);
    }
  }
}

TEST(WaitcheckCApiTest, LaterDecodeFailurePreservesEarlierDiagnosticsAndCounts) {
  constexpr uint32_t end = 0xbf810000;
  const auto indirect = rocjitsu::build_s_setpc_b64(6, rocjitsu::IsaFamily::Cdna4).value();
  for (uint32_t tail : {end, indirect}) {
    const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
        {{"first", {0xc0020100u, 0, 0xbe850004u, tail}}, // Load s4, then use it without waiting.
         {"second", {0xffffffffu, 0xffffffffu}}},        // Undecodable entry.
        rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
    for (size_t cap : {0u, 1u}) {
      CallbackState state;
      auto options = callback_options(state);
      options.max_diagnostics = cap;
      auto result = initialized_result();
      ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
                ROCJITSU_STATUS_INVALID_CODE_OBJECT);
      EXPECT_EQ(result.target, ROCJITSU_CODE_TARGET_GFX950);
      EXPECT_EQ(result.passed, 0u);
      EXPECT_EQ(result.stopped_early, 0u);
      EXPECT_EQ(result.kernels_discovered, 2u);
      EXPECT_EQ(result.kernels_analyzed, unsigned(tail == end));
      EXPECT_EQ(result.instructions_analyzed, 3u);
      EXPECT_EQ(result.memory_events_tracked, 1u);
      EXPECT_EQ(result.diagnostics_observed, 1u);
      EXPECT_EQ(result.diagnostics_reported, cap);
      EXPECT_EQ(result.diagnostics_truncated, cap == 0);
      ASSERT_EQ(state.diagnostics.size(), cap);
      if (cap) {
        EXPECT_EQ(state.diagnostics.front().kernel_name, "first");
        EXPECT_EQ(state.diagnostics.front().section_offset, 8u);
        EXPECT_EQ(state.diagnostics.front().reg.index, 4u);
      }
      ASSERT_EQ(state.errors.size(), 1u);
      EXPECT_NE(state.errors.front().find("decode failed"), std::string::npos);
    }
  }
}

TEST(WaitcheckCApiTest, AttributesWholeObjectDiagnosticsToEachKernel) {
  std::vector<uint32_t> hazardous;
  rocjitsu::waitcheck_test::append_inst(hazardous, rocjitsu::waitcheck_test::global_load_b32(0));
  rocjitsu::waitcheck_test::append_inst(hazardous, rocjitsu::waitcheck_test::v_mov_b32(1, 0));
  hazardous.push_back(0xBFB00000U); // s_endpgm
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first", hazardous}, {"second", hazardous}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1200);
  CallbackState state;
  const rj_experimental_waitcheck_options_t options = callback_options(state);
  rj_experimental_waitcheck_result_t result = initialized_result();

  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_EQ(state.diagnostics.size(), 2u);
  EXPECT_EQ(state.diagnostics[0].kernel_name, "first");
  EXPECT_EQ(state.diagnostics[0].kernel_entry_offset, 0u);
  EXPECT_EQ(state.diagnostics[1].kernel_name, "second");
  EXPECT_EQ(state.diagnostics[1].kernel_entry_offset, hazardous.size() * sizeof(uint32_t));
}

TEST(WaitcheckCApiTest, SizedStructuresPreserveCallerExtensions) {
  struct ExtendedOptions {
    rj_experimental_waitcheck_options_t value;
    std::array<uint8_t, 32> extension;
  } options;
  std::memset(&options, 0xa5, sizeof(options));
  ASSERT_EQ(rj_experimental_waitcheck_options_init(&options.value, sizeof(options)),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(options.value.struct_size, sizeof(options));
  EXPECT_TRUE(std::ranges::all_of(options.extension, [](uint8_t byte) { return byte == 0; }));
  options.extension.fill(0xa5);

  struct ExtendedResult {
    rj_experimental_waitcheck_result_t value;
    std::array<uint8_t, 32> extension;
  } result;
  std::memset(&result, 0x5a, sizeof(result));
  ASSERT_EQ(rj_experimental_waitcheck_result_init(&result.value, sizeof(result)),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(result.value.struct_size, sizeof(result));
  EXPECT_TRUE(std::ranges::all_of(result.extension, [](uint8_t byte) { return byte == 0; }));
  result.extension.fill(0x5a);

  const auto image = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  ASSERT_EQ(
      rj_experimental_waitcheck_analyze(image.data(), image.size(), &options.value, &result.value),
      ROCJITSU_STATUS_SUCCESS);
  EXPECT_TRUE(std::ranges::all_of(options.extension, [](uint8_t byte) { return byte == 0xa5; }));
  EXPECT_TRUE(std::ranges::all_of(result.extension, [](uint8_t byte) { return byte == 0x5a; }));
}

TEST(WaitcheckCApiTest, RejectsTruncatedCallbackPointer) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  rj_experimental_waitcheck_options_t options{};
  auto result = initialized_result();
  constexpr size_t kSplit =
      offsetof(rj_experimental_waitcheck_options_t, counter_parity_callback) + 1;
  EXPECT_EQ(rj_experimental_waitcheck_options_init(&options, kSplit),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  ASSERT_EQ(rj_experimental_waitcheck_options_init(&options, sizeof(options)),
            ROCJITSU_STATUS_SUCCESS);
  options.struct_size = kSplit;
  EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
}

TEST(WaitcheckCApiTest, RejectsUninitializedOrWrongVersionStructures) {
  rj_experimental_waitcheck_options_t options{};
  rj_experimental_waitcheck_result_t result{};
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();

  EXPECT_EQ(rj_experimental_waitcheck_options_init(
                &options, offsetof(rj_experimental_waitcheck_options_t, user_data)),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(rj_experimental_waitcheck_result_init(
                &result, offsetof(rj_experimental_waitcheck_result_t, stopped_early)),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
            ROCJITSU_STATUS_INVALID_ARGUMENT);

  ASSERT_EQ(rj_experimental_waitcheck_options_init(&options, sizeof(options)),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_EQ(rj_experimental_waitcheck_result_init(&result, sizeof(result)),
            ROCJITSU_STATUS_SUCCESS);
  options.abi_version = ROCJITSU_EXPERIMENTAL_WAITCHECK_ABI_VERSION + 1;
  EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &result),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
}

TEST(WaitcheckCApiTest, RetainsInferredTargetWhenTargetIsUnsupported) {
  const auto image = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xBFB00000U}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX90A);
  rj_experimental_waitcheck_result_t result = initialized_result();

  EXPECT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
            ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  EXPECT_EQ(result.target, ROCJITSU_CODE_TARGET_GFX90A);
  EXPECT_STREQ(rj_experimental_waitcheck_target_name(result.target), "gfx90a");
  EXPECT_STREQ(rj_experimental_waitcheck_target_name(ROCJITSU_CODE_TARGET_INVALID), "unknown");
  EXPECT_STREQ(rj_experimental_waitcheck_target_name(static_cast<rj_code_target_id_t>(1234)),
               "unknown");
}

TEST(WaitcheckCApiTest, CanAnalyzeAnotherImageInADiagnosticCallback) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  auto inner = initialized_result();
  rj_experimental_waitcheck_options_t options{};
  ASSERT_EQ(rj_experimental_waitcheck_options_init(&options, sizeof(options)),
            ROCJITSU_STATUS_SUCCESS);
  options.user_data = &inner;
  options.diagnostic_callback = [](const rj_experimental_waitcheck_diagnostic_t *diagnostic,
                                   void *data) {
    const std::string message = diagnostic->message;
    const auto clean = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
    EXPECT_EQ(
        rj_experimental_waitcheck_analyze(clean.data(), clean.size(), nullptr,
                                          static_cast<rj_experimental_waitcheck_result_t *>(data)),
        ROCJITSU_STATUS_SUCCESS);
    EXPECT_EQ(message, diagnostic->message);
  };

  auto outer = initialized_result();
  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), &options, &outer),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(outer.diagnostics_observed, 1u);
  EXPECT_EQ(outer.passed, 0u);
  EXPECT_EQ(inner.passed, 1u);
}

TEST(WaitcheckCApiTest, RejectsInvalidElfHeadersBeforeCountingCoverage) {
  constexpr auto target = rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950;
  const std::vector<uint32_t> words{0xc0020100, 0, 0xbf8cc07f, 0xbf810000}; // Load, wait, end.
  for (bool descriptor : {false, true}) {
    const auto image = descriptor ? rocjitsu::waitcheck_test::make_gfx_code_object(words, target)
                                  : rocjitsu::waitcheck_test::make_gfx_function_only_code_object(
                                        {{"entry", words}}, target);
    auto control = initialized_result();
    ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &control),
              descriptor ? ROCJITSU_STATUS_SUCCESS : ROCJITSU_STATUS_INVALID_CODE_OBJECT);
    ASSERT_GT(control.instructions_analyzed, 0u);
    const auto check = [&](auto mutate) {
      auto bytes = image;
      Elf64_Ehdr header;
      std::memcpy(&header, bytes.data(), sizeof(header));
      mutate(header);
      std::memcpy(bytes.data(), &header, sizeof(header));
      for (bool selected : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << descriptor << '/' << selected << '/' << header.e_machine << '/'
                     << header.e_type << '/' << unsigned(header.e_ident[EI_DATA]));
        auto result = initialized_result();
        const auto status =
            selected
                ? rj_experimental_waitcheck_analyze_kernel(bytes.data(), bytes.size(), 0, nullptr,
                                                           &result)
                : rj_experimental_waitcheck_analyze(bytes.data(), bytes.size(), nullptr, &result);
        EXPECT_EQ(status, ROCJITSU_STATUS_INVALID_CODE_OBJECT);
        EXPECT_EQ(result.passed, 0u);
        EXPECT_EQ(result.kernels_discovered, 0u);
        EXPECT_EQ(result.kernels_analyzed, 0u);
        EXPECT_EQ(result.instructions_analyzed, 0u);
      }
    };
    check([](Elf64_Ehdr &h) { h.e_machine = EM_X86_64; });
    check([](Elf64_Ehdr &h) { h.e_type = ET_NONE; });
    check([](Elf64_Ehdr &h) { h.e_type = ET_CORE; });
    check([](Elf64_Ehdr &h) { h.e_ident[EI_DATA] = ELFDATA2MSB; });
  }
}

TEST(WaitcheckCApiTest, RejectsTextOrDescriptorBytesDifferentFromTheLoadedImage) {
  // s_load_dword s4, s[0:1], 0; s_mov_b32 s5, s4; s_endpgm
  const auto image = rocjitsu::waitcheck_test::make_gfx_code_object(
      {0xc0020100, 0, 0xbe850004, 0xbf810000}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX950);
  auto result = initialized_result();
  ASSERT_EQ(rj_experimental_waitcheck_analyze(image.data(), image.size(), nullptr, &result),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_EQ(result.diagnostics_observed, 1u);
  Elf64_Ehdr header;
  std::memcpy(&header, image.data(), sizeof(header));
  for (size_t index : {1u, 2u}) {
    SCOPED_TRACE(index);
    auto redirected = image;
    const auto offset = header.e_shoff + index * sizeof(Elf64_Shdr);
    Elf64_Shdr section;
    std::memcpy(&section, image.data() + offset, sizeof(section));
    const auto *bytes = image.data() + section.sh_offset;
    section.sh_offset = image.size();
    redirected.insert(redirected.end(), bytes, bytes + section.sh_size);
    std::memcpy(redirected.data() + offset, &section, sizeof(section));
    // Only the section table sees the new copy. PT_LOAD still maps the hazard.
    auto *copy = redirected.data() + section.sh_offset;
    if (index == 1) {
      const uint32_t nop = 0xbf800000;
      std::memcpy(copy + 8, &nop, sizeof(nop));
    } else {
      int64_t entry;
      std::memcpy(&entry, copy + 16, sizeof(entry));
      entry += 12; // Dispatch to s_endpgm.
      std::memcpy(copy + 16, &entry, sizeof(entry));
    }
    EXPECT_EQ(
        rj_experimental_waitcheck_analyze(redirected.data(), redirected.size(), nullptr, &result),
        ROCJITSU_STATUS_INVALID_CODE_OBJECT);
    EXPECT_EQ(result.passed, 0u);
    EXPECT_EQ(result.kernels_analyzed, 0u);
    EXPECT_EQ(rj_experimental_waitcheck_analyze_kernel(redirected.data(), redirected.size(), 0,
                                                       nullptr, &result),
              ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  }
}

TEST(WaitcheckCApiTest, RejectsMalformedBufferAndUnknownKernelOffset) {
  const uint8_t malformed[] = {0x7f, 'E', 'L', 'F'};
  CallbackState state;
  rj_experimental_waitcheck_options_t options = callback_options(state);
  rj_experimental_waitcheck_result_t result = initialized_result();

  EXPECT_EQ(rj_experimental_waitcheck_analyze(malformed, sizeof(malformed), &options, &result),
            ROCJITSU_STATUS_INVALID_CODE_OBJECT);
  ASSERT_EQ(state.errors.size(), 1u);
  EXPECT_NE(state.errors.back().find("valid AMDGPU HSA code object"), std::string::npos);

  const auto image = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  EXPECT_EQ(rj_experimental_waitcheck_analyze_kernel(image.data(), image.size(), 0x12345678,
                                                     &options, &result),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  ASSERT_EQ(state.errors.size(), 2u);
  EXPECT_NE(state.errors.back().find("kernel entry offset"), std::string::npos);
}

TEST(WaitcheckCApiTest, RejectsMissingRequiredArguments) {
  rj_experimental_waitcheck_result_t result = initialized_result();
  EXPECT_EQ(rj_experimental_waitcheck_analyze(nullptr, 1, nullptr, &result),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  const uint8_t byte = 0;
  EXPECT_EQ(rj_experimental_waitcheck_analyze(&byte, 0, nullptr, &result),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(rj_experimental_waitcheck_analyze(&byte, 1, nullptr, nullptr),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
}

} // namespace
