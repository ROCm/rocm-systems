// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "multiplexer_fuzz_core.h"

#include "code_object_fuzz_core.h"
#include "concurrent_dispatch_fuzz_core.h"
#include "decode_fuzz_core.h"
#include "execution_fuzz_core.h"
#include "waitcheck_fuzz_core.h"

#include "rocjitsu/code/analysis/waitcheck.h"
#include "rocjitsu/isa/decoder.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu::multiplexer_fuzz {
namespace {

util::FailureOr<uint64_t> focused_work_units(FuzzTarget target, std::span<const uint8_t> payload) {
  switch (target) {
  case FuzzTarget::Decode: {
    const util::FailureOr<std::unique_ptr<Decoder>> decoder =
        decode_fuzz::create_decoder("gfx1250");
    EXPECT_TRUE(decoder.succeeded());
    if (decoder.failed()) {
      return util::Result::failure();
    }
    const util::FailureOr<decode_fuzz::DecodeRecord> record =
        decode_fuzz::decode_window(*decoder.value(), payload);
    EXPECT_TRUE(record.succeeded());
    if (record.failed()) {
      return util::Result::failure();
    }
    return record.value().valid;
  }
  case FuzzTarget::Execution: {
    const util::FailureOr<std::shared_ptr<amdgpu::matrix_coexecution::ExecutionResources>>
        maybe_resources = execution_fuzz::make_async_execution_resources(1);
    EXPECT_TRUE(maybe_resources.succeeded());
    if (maybe_resources.failed()) {
      return util::Result::failure();
    }
    const auto resources = maybe_resources.value();
    const util::FailureOr<execution_fuzz::RunStats> maybe_stats =
        execution_fuzz::run_input(payload, std::nullopt, resources);
    EXPECT_TRUE(maybe_stats.succeeded());
    if (maybe_stats.failed()) {
      return util::Result::failure();
    }
    const execution_fuzz::RunStats stats = maybe_stats.value();
    return stats.executed;
  }
  case FuzzTarget::CodeObject: {
    const util::FailureOr<code_object_fuzz::RunStats> result = code_object_fuzz::run_input(payload);
    EXPECT_TRUE(result.succeeded());
    if (result.failed()) {
      return util::Result::failure();
    }
    const code_object_fuzz::RunStats &stats = result.value();
    return stats.code_objects_valid + stats.executables_valid;
  }
  case FuzzTarget::ConcurrentDispatch:
    return concurrent_dispatch_fuzz::run_input(payload).value().instructions;
  case FuzzTarget::Waitcheck: {
    const auto result = waitcheck_fuzz::run_input(payload);
    if (result.failed()) {
      return util::Result::failure();
    }
    const auto &report = result.value();
    EXPECT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.kernels_analyzed, 1u);
    return report.instructions_analyzed;
  }
  }
  return util::Result::failure();
}

TEST(MultiplexerFuzzTest, RegistryHasEveryFocusedHarnessInStableOrder) {
  const std::span<const TargetDescriptor> registered = targets();
  ASSERT_EQ(registered.size(), 5u);
  EXPECT_EQ(registered[0].id, FuzzTarget::Decode);
  EXPECT_EQ(registered[0].name, "decode");
  EXPECT_EQ(registered[1].id, FuzzTarget::Execution);
  EXPECT_EQ(registered[1].name, "execution");
  EXPECT_EQ(registered[2].id, FuzzTarget::CodeObject);
  EXPECT_EQ(registered[2].name, "code-object");
  EXPECT_EQ(registered[3].id, FuzzTarget::ConcurrentDispatch);
  EXPECT_EQ(registered[3].name, "concurrent-dispatch");
  EXPECT_EQ(registered[4].id, FuzzTarget::Waitcheck);
  EXPECT_EQ(registered[4].name, "waitcheck");
}

TEST(MultiplexerFuzzTest, SelectorIdsRemainStableAsTargetsAreAdded) {
  EXPECT_EQ(selected_target(0), FuzzTarget::Decode);
  EXPECT_EQ(selected_target(1), FuzzTarget::Execution);
  EXPECT_EQ(selected_target(2), FuzzTarget::CodeObject);
  EXPECT_EQ(selected_target(3), FuzzTarget::ConcurrentDispatch);
  EXPECT_EQ(selected_target(4), FuzzTarget::Waitcheck);
  for (unsigned selector = 5; selector <= std::numeric_limits<uint8_t>::max(); ++selector) {
    EXPECT_FALSE(selected_target(static_cast<uint8_t>(selector)));
  }
}

TEST(MultiplexerFuzzTest, StructuredSeedsReachEveryHarness) {
  const util::FailureOr<std::vector<std::vector<uint8_t>>> maybe_seeds = seed_corpus();
  ASSERT_TRUE(maybe_seeds.succeeded());
  const std::vector<std::vector<uint8_t>> seeds = maybe_seeds.value();
  ASSERT_EQ(seeds.size(), 15u);
  std::array<uint64_t, 5> seeds_per_target{};
  std::array<bool, 5> target_did_work{};
  for (std::size_t index = 0; index < seeds.size(); ++index) {
    SCOPED_TRACE(index);
    const util::FailureOr<std::optional<DispatchResult>> maybe_result = run_input(seeds[index]);
    ASSERT_TRUE(maybe_result.succeeded());
    const std::optional<DispatchResult> result = maybe_result.value();
    ASSERT_TRUE(result);
    const std::span<const uint8_t> payload(seeds[index].data() + 1, seeds[index].size() - 1);
    const util::FailureOr<uint64_t> maybe_focused = focused_work_units(result->target, payload);
    ASSERT_TRUE(maybe_focused.succeeded());
    EXPECT_EQ(result->work_units, maybe_focused.value());
    const std::size_t target_index = static_cast<std::size_t>(result->target);
    ++seeds_per_target[target_index];
    target_did_work[target_index] |= result->work_units != 0;
  }
  EXPECT_EQ(seeds_per_target, (std::array<uint64_t, 5>{1, 2, 4, 1, 7}));
  EXPECT_EQ(target_did_work, (std::array<bool, 5>{true, true, true, true, true}));
}

TEST(MultiplexerFuzzTest, ExecutionWorkUnitsCountMigratedInstructionsOnce) {
  const util::FailureOr<std::vector<std::vector<uint8_t>>> maybe_input = seed_corpus();
  ASSERT_TRUE(maybe_input.succeeded());
  const std::vector<uint8_t> input = maybe_input.value()[1];
  ASSERT_EQ(input.front(), static_cast<uint8_t>(FuzzTarget::Execution));
  const std::span<const uint8_t> payload(input.data() + 1, input.size() - 1);
  const util::FailureOr<std::shared_ptr<amdgpu::matrix_coexecution::ExecutionResources>>
      maybe_resources = execution_fuzz::make_async_execution_resources(1);
  ASSERT_TRUE(maybe_resources.succeeded());
  const auto resources = maybe_resources.value();
  const util::FailureOr<execution_fuzz::RunStats> maybe_focused =
      execution_fuzz::run_input(payload, std::nullopt, resources);
  ASSERT_TRUE(maybe_focused.succeeded());
  const execution_fuzz::RunStats focused = maybe_focused.value();
  ASSERT_EQ(focused.executed, 6u);
  // All matrix operations now execute on the issuer.
  ASSERT_EQ(focused.async_executed, 0u);
  const util::FailureOr<std::optional<DispatchResult>> maybe_dispatched = run_input(input);
  ASSERT_TRUE(maybe_dispatched.succeeded());
  const std::optional<DispatchResult> dispatched = maybe_dispatched.value();
  ASSERT_TRUE(dispatched);
  EXPECT_EQ(dispatched->work_units, 6u);
}

TEST(MultiplexerFuzzTest, ConcurrentDispatchWorkUnitsCountExecutedInstructions) {
  const util::FailureOr<std::vector<std::vector<uint8_t>>> maybe_seeds = seed_corpus();
  ASSERT_TRUE(maybe_seeds.succeeded());
  const auto &seeds = maybe_seeds.value();
  const auto seed = std::ranges::find_if(seeds, [](const auto &input) {
    return !input.empty() && input.front() == static_cast<uint8_t>(FuzzTarget::ConcurrentDispatch);
  });
  ASSERT_NE(seed, seeds.end());
  const auto &input = *seed;
  const std::span<const uint8_t> payload(input.data() + 1, input.size() - 1);
  const concurrent_dispatch_fuzz::RunStats focused =
      concurrent_dispatch_fuzz::run_input(payload).value();
  const util::FailureOr<std::optional<DispatchResult>> maybe_dispatched = run_input(input);
  ASSERT_TRUE(maybe_dispatched.succeeded());
  const std::optional<DispatchResult> dispatched = maybe_dispatched.value();
  ASSERT_TRUE(dispatched);
  EXPECT_GT(focused.instructions, 0u);
  EXPECT_EQ(dispatched->work_units, focused.instructions);
}

TEST(MultiplexerFuzzTest, WaitcheckDistinguishesMissingWeakAndSufficientWaits) {
  const auto seeds = waitcheck_fuzz::seed_corpus();
  ASSERT_GE(seeds.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    SCOPED_TRACE(i);
    const auto result = waitcheck_fuzz::run_input(seeds[i]);
    ASSERT_TRUE(result.succeeded());
    const auto &report = result.value();
    EXPECT_EQ(report.diagnostics_observed, i == 2 ? 0u : 1u);
    EXPECT_EQ(report.counter_parity_wait_groups, i == 0 ? 0u : 1u);
    EXPECT_EQ(report.counter_parity_exact, i == 2 ? 1u : 0u);
  }
}

// Omit the static warnings so only hazards reached by the selector's
// simulated path can cause replay to fail.
void expect_runtime_hazard(std::vector<uint8_t> payload, const char *consumer) {
  payload.insert(payload.begin(), static_cast<uint8_t>(FuzzTarget::Waitcheck));
  util::StringDiagnostic diagnostic;
  const auto replay = run_input(payload, diagnostic.emitter(),
                                [](const WaitcheckImage &image, const WaitcheckOptions &options) {
                                  auto report = image.analyze(options);
                                  report.diagnostics.clear();
                                  report.diagnostics_observed = 0;
                                  return report;
                                });
  if (!consumer) {
    EXPECT_TRUE(replay.succeeded()) << diagnostic.message();
    return;
  }
  EXPECT_TRUE(replay.failed());
  EXPECT_NE(diagnostic.message().find("runtime requires"), std::string::npos);
  EXPECT_NE(diagnostic.message().find(consumer), std::string::npos) << diagnostic.message();
}

TEST(MultiplexerFuzzTest, WaitcheckTracksHazardsAcrossJoinsAndBackedges) {
  auto seeds = waitcheck_fuzz::seed_corpus();
  ASSERT_GE(seeds.size(), 5u);
  for (const auto index : {3u, 4u}) {
    SCOPED_TRACE(index);
    auto &payload = seeds[index];
    const auto result = waitcheck_fuzz::run_input(payload);
    ASSERT_TRUE(result.succeeded());
    const auto &report = result.value();
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    EXPECT_EQ(report.instructions_analyzed, 5u);
    ASSERT_EQ(report.diagnostics.size(), 1u);
    const auto &hazard = report.diagnostics.front();
    EXPECT_EQ(hazard.counter, WaitCounterKind::Load);
    EXPECT_EQ(hazard.producer_section_offset, index == 3 ? 0u : 4u);
    EXPECT_EQ(hazard.section_offset, index == 3 ? 20u : 0u);

    if (index == 4) {
      expect_runtime_hazard(payload, "at .text+0 ");
    }

    // Both branches are at word 3. Target their fallthrough wait to
    // remove the unguarded path to the join or the loop-carried hazard.
    constexpr auto branch = execution_fuzz::kHeaderSize + 3 * sizeof(uint32_t);
    payload[branch] = payload[branch + 1] = 0;
    const auto guarded = waitcheck_fuzz::run_input(payload);
    ASSERT_TRUE(guarded.succeeded());
    EXPECT_TRUE(guarded.value().passed()) << guarded.value().analysis_error;
    EXPECT_EQ(guarded.value().instructions_analyzed, 5u);
  }
}

TEST(MultiplexerFuzzTest, WaitcheckPropagatesCalleeWaitBackToCaller) {
  auto seeds = waitcheck_fuzz::seed_corpus();
  ASSERT_GE(seeds.size(), 6u);
  auto &payload = seeds[5];
  const auto guarded = waitcheck_fuzz::run_input(payload);
  ASSERT_TRUE(guarded.succeeded());
  EXPECT_TRUE(guarded.value().passed()) << guarded.value().analysis_error;
  EXPECT_EQ(guarded.value().instructions_analyzed, 6u);

  // Change the helper's vmcnt(0) to vmcnt(1). The caller reads the
  // outstanding load immediately after returning from s_call_b64.
  payload[execution_fuzz::kHeaderSize + 5 * sizeof(uint32_t) + 1] |= 4;
  const auto weak = waitcheck_fuzz::run_input(payload);
  ASSERT_TRUE(weak.succeeded());
  ASSERT_TRUE(weak.value().supported && weak.value().complete);
  ASSERT_EQ(weak.value().diagnostics.size(), 1u);
  EXPECT_EQ(weak.value().diagnostics.front().producer_section_offset, 0u);
  EXPECT_EQ(weak.value().diagnostics.front().section_offset, 12u);
  expect_runtime_hazard(payload, "at .text+12 ");
}

TEST(MultiplexerFuzzTest, RuntimeWaitOnlyOnTheUnguardedPath) {
  const auto seeds = waitcheck_fuzz::seed_corpus();
  ASSERT_GE(seeds.size(), 4u);
  const auto code = std::span(seeds[3]).subspan(execution_fuzz::kHeaderSize);
  for (const bool scc : {false, true}) {
    const auto observed =
        execution_fuzz::observe_waits(execution_fuzz::FuzzTarget::Gfx1250, code, 32, scc);
    ASSERT_TRUE(observed.succeeded());
    EXPECT_EQ(observed.value().empty(), scc);
    auto payload = seeds[3];
    payload[1] = scc ? waitcheck_fuzz::kInitialSccBit : 0;
    expect_runtime_hazard(payload, scc ? nullptr : "at .text+20 ");
    const auto result = waitcheck_fuzz::run_input(payload);
    ASSERT_TRUE(result.succeeded());
    EXPECT_EQ(result.value().diagnostics_observed, 1u);
  }
}

TEST(MultiplexerFuzzTest, StaticThresholdMustCoverTheObservedCounterAtTheConsumer) {
  const auto seeds = waitcheck_fuzz::seed_corpus();
  ASSERT_GE(seeds.size(), 7u);
  const auto code = std::span(seeds[6]).subspan(execution_fuzz::kHeaderSize);
  const auto observed =
      execution_fuzz::observe_waits(execution_fuzz::FuzzTarget::Gfx1100, code, 64, false);
  ASSERT_TRUE(observed.succeeded());
  const auto &waits = observed.value();
  ASSERT_FALSE(waits.empty());
  EXPECT_EQ(waits.front().producer_offset, 0u);
  EXPECT_EQ(waits.front().consumer_offset, 16u);
  EXPECT_EQ(waits.front().counter, WaitCounterKind::Load);
  EXPECT_EQ(waits.front().required_count, 1u);

  auto result = waitcheck_fuzz::run_input(seeds[6]);
  ASSERT_TRUE(result.succeeded());
  auto &hazards = result.value().diagnostics;
  constexpr auto model = amdgpu::WaitcntModel::LegacyVscnt;
  ASSERT_EQ(hazards.size(), 1u);
  EXPECT_EQ(hazards[0].required_count, 1u);
  EXPECT_TRUE(waitcheck_fuzz::check_waits(model, hazards, waits).succeeded());
  hazards[0].required_count = 2;
  EXPECT_TRUE(waitcheck_fuzz::check_waits(model, hazards, waits).failed());
  hazards.push_back(hazards.front());
  hazards[1].required_count = 0;
  EXPECT_TRUE(waitcheck_fuzz::check_waits(model, hazards, waits).succeeded());
  hazards[1].section_offset = 8;
  EXPECT_TRUE(waitcheck_fuzz::check_waits(model, hazards, waits).failed());
  hazards[1].section_offset = 16;
  hazards[1].counter = WaitCounterKind::Ds;
  EXPECT_TRUE(waitcheck_fuzz::check_waits(model, hazards, waits).failed());
  EXPECT_TRUE(waitcheck_fuzz::check_waits(model, {}, waits).failed());
}

TEST(MultiplexerFuzzTest, WaitcheckSelectorRejectsAWeakerStaticThreshold) {
  auto input = waitcheck_fuzz::seed_corpus().front();
  input.insert(input.begin(), static_cast<uint8_t>(FuzzTarget::Waitcheck));
  ASSERT_TRUE(run_input(input).succeeded());
  // Keep the instructions and the runtime scoreboard unchanged. Weaken the
  // analyzer's answer so this check does not depend on an unfixed defect.
  util::StringDiagnostic diagnostic;
  const auto result = run_input(input, diagnostic.emitter(),
                                [](const WaitcheckImage &image, const WaitcheckOptions &options) {
                                  auto report = image.analyze(options);
                                  for (auto &hazard : report.diagnostics) {
                                    ++hazard.required_count;
                                  }
                                  return report;
                                });
  EXPECT_TRUE(result.failed());
  EXPECT_NE(diagnostic.message().find("runtime requires vmcnt <= 0 at .text+8"), std::string::npos);
  EXPECT_NE(diagnostic.message().find("static threshold 1"), std::string::npos);
}

TEST(MultiplexerFuzzTest, DefaultModeThresholdMustAlsoCoverTheRuntimeWait) {
  auto input = waitcheck_fuzz::seed_corpus()[1];
  input.insert(input.begin(), static_cast<uint8_t>(FuzzTarget::Waitcheck));
  util::StringDiagnostic diagnostic;
  const auto result = run_input(input, diagnostic.emitter(),
                                [](const WaitcheckImage &image, const WaitcheckOptions &options) {
                                  auto report = image.analyze(options);
                                  if (!options.check_counter_parity) {
                                    for (auto &hazard : report.diagnostics) {
                                      ++hazard.required_count;
                                    }
                                  }
                                  return report;
                                });
  EXPECT_TRUE(result.failed());
  EXPECT_NE(diagnostic.message().find("runtime requires vmcnt <= 0 at .text+12"),
            std::string::npos);
  EXPECT_NE(diagnostic.message().find("static threshold 1"), std::string::npos);
}

TEST(MultiplexerFuzzTest, WaitcheckRejectsAtomicWritesToAnalyzedInstructions) {
  // gfx942: s_mov_b32 s0, 0x10010; s_atomic_inc_x2 s[0:1], s[0:1], 0 glc.
  // A successful atomic would zero the s_nop and s_endpgm, introducing a
  // read of the atomic's pending s0 result that is absent from the program.
  const std::vector<uint8_t> payload{2, 0, 0xff, 0,    0x80, 0xbe, 0x10, 0,   1,
                                     0, 0, 0,    0xaf, 0xc2, 0,    0,    0,   0,
                                     0, 0, 0x80, 0xbf, 0,    0,    0x81, 0xbf};
  const auto report = waitcheck_fuzz::run_input(payload);
  ASSERT_TRUE(report.succeeded());
  EXPECT_TRUE(report.value().passed());
  EXPECT_EQ(report.value().instructions_analyzed, 4u);
}

TEST(MultiplexerFuzzTest, WaitcheckDecodesOnlyReachableInstructions) {
  const auto check = [](std::span<const uint8_t> input, uint64_t expected) {
    const auto result = run_input(input);
    ASSERT_TRUE(result.succeeded());
    ASSERT_TRUE(result.value());
    EXPECT_EQ(result.value()->target, FuzzTarget::Waitcheck);
    EXPECT_EQ(result.value()->work_units, expected);
  };
  // gfx942: s_nop 0 followed by a truncated two-word buffer load.
  std::vector<uint8_t> input{4, 2, 0, 0, 0, 0x80, 0xbf, 0, 0x10, 0x50, 0xe0};
  for (std::size_t size = 1; size <= input.size(); ++size) {
    check(std::span(input).first(size), size < 7 || size == input.size() ? 0u : 1u);
  }
  input.resize(7);
  input[1] = 0xf2; // High bits do not affect target selection.
  check(input, 1);
  input[1] = 0xff; // Unassigned GPU.
  check(input, 0);
  input[1] = static_cast<uint8_t>(execution_fuzz::FuzzTarget::Gfx908);
  check(input, 0);

  // gfx1100 wave64: s_branch skips an invalid encoding and reaches s_endpgm.
  input = {4, 6, 1, 1, 0, 0xa0, 0xbf, 0xff, 0xff, 0xff, 0xff, 0, 0, 0xb0, 0xbf};
  input.resize(1 + execution_fuzz::kHeaderSize + waitcheck_fuzz::kMaxProgramSize);
  check(input, 2);
  input.push_back(0);
  check(input, 0);
  input.pop_back();
  input[3] = 0x7f; // A branch outside .text must not be certified.
  const auto outside = waitcheck_fuzz::run_input(std::span(input).subspan(1));
  ASSERT_TRUE(outside.succeeded());
  EXPECT_FALSE(outside.value().passed());
}

TEST(MultiplexerFuzzTest, PreservesFocusedPayloadSizeContracts) {
  constexpr uint32_t kSNop = 0xBF800000u;
  for (const std::size_t payload_size : {15u, 16u, 17u}) {
    std::vector<uint8_t> input(payload_size + 1, 0);
    input.front() = static_cast<uint8_t>(FuzzTarget::Decode);
    for (unsigned byte = 0; byte < sizeof(kSNop); ++byte) {
      input[1 + byte] = static_cast<uint8_t>(kSNop >> (8 * byte));
    }
    const util::FailureOr<std::optional<DispatchResult>> maybe_result = run_input(input);
    ASSERT_TRUE(maybe_result.succeeded());
    const std::optional<DispatchResult> result = maybe_result.value();
    ASSERT_TRUE(result);
    if (payload_size == decode_fuzz::kWindowSize) {
      EXPECT_GT(result->work_units, 0u);
    } else {
      EXPECT_EQ(result->work_units, 0u);
    }
  }

  const util::FailureOr<std::optional<DispatchResult>> maybe_empty_execution =
      run_input(std::array<uint8_t, 1>{static_cast<uint8_t>(FuzzTarget::Execution)});
  ASSERT_TRUE(maybe_empty_execution.succeeded());
  const std::optional<DispatchResult> empty_execution = maybe_empty_execution.value();
  ASSERT_TRUE(empty_execution);
  EXPECT_EQ(empty_execution->work_units, 0u);

  const util::FailureOr<std::vector<uint8_t>> maybe_maximum_execution =
      execution_fuzz::random_input(17, execution_fuzz::kMaxInputSize,
                                   execution_fuzz::FuzzTarget::Gfx1250);
  ASSERT_TRUE(maybe_maximum_execution.succeeded());
  std::vector<uint8_t> maximum_execution = maybe_maximum_execution.value();
  maximum_execution.insert(maximum_execution.begin(), static_cast<uint8_t>(FuzzTarget::Execution));
  const util::FailureOr<std::optional<DispatchResult>> maybe_maximum_result =
      run_input(maximum_execution);
  ASSERT_TRUE(maybe_maximum_result.succeeded());
  const std::optional<DispatchResult> maximum_result = maybe_maximum_result.value();
  ASSERT_TRUE(maximum_result);
  EXPECT_GT(maximum_result->work_units, 0u);

  std::vector<uint8_t> oversized_execution(execution_fuzz::kMaxInputSize + 2, 0);
  oversized_execution.front() = static_cast<uint8_t>(FuzzTarget::Execution);
  const util::FailureOr<std::optional<DispatchResult>> maybe_oversized_result =
      run_input(oversized_execution);
  ASSERT_TRUE(maybe_oversized_result.succeeded());
  const std::optional<DispatchResult> oversized_result = maybe_oversized_result.value();
  ASSERT_TRUE(oversized_result);
  EXPECT_EQ(oversized_result->work_units, 0u);

  std::vector<uint8_t> maximum_concurrent(concurrent_dispatch_fuzz::kMaxInputSize + 1, 0);
  maximum_concurrent.front() = static_cast<uint8_t>(FuzzTarget::ConcurrentDispatch);
  maximum_concurrent[1] = static_cast<uint8_t>(execution_fuzz::FuzzTarget::Gfx908);
  for (std::size_t offset = 1 + concurrent_dispatch_fuzz::kHeaderSize;
       offset < maximum_concurrent.size(); offset += sizeof(kSNop)) {
    for (unsigned byte = 0; byte < sizeof(kSNop); ++byte) {
      maximum_concurrent[offset + byte] = static_cast<uint8_t>(kSNop >> (8 * byte));
    }
  }
  const util::FailureOr<std::optional<DispatchResult>> maybe_maximum_concurrent_result =
      run_input(maximum_concurrent);
  ASSERT_TRUE(maybe_maximum_concurrent_result.succeeded());
  const std::optional<DispatchResult> maximum_concurrent_result =
      maybe_maximum_concurrent_result.value();
  ASSERT_TRUE(maximum_concurrent_result);
  EXPECT_GT(maximum_concurrent_result->work_units, 0u);

  maximum_concurrent.push_back(0xff);
  const util::FailureOr<std::optional<DispatchResult>> maybe_oversized_concurrent_result =
      run_input(maximum_concurrent);
  ASSERT_TRUE(maybe_oversized_concurrent_result.succeeded());
  const std::optional<DispatchResult> oversized_concurrent_result =
      maybe_oversized_concurrent_result.value();
  ASSERT_TRUE(oversized_concurrent_result);
  EXPECT_EQ(oversized_concurrent_result->work_units, 0u);
}

TEST(MultiplexerFuzzTest, UnassignedSelectorIsAnOrdinaryNoOp) {
  const util::FailureOr<std::optional<DispatchResult>> maybe_dispatch =
      run_input(std::array<uint8_t, 1>{0xff});
  ASSERT_TRUE(maybe_dispatch.succeeded());
  EXPECT_FALSE(maybe_dispatch.value());
}

TEST(MultiplexerFuzzTest, RejectsMissingSelectorAndOversizedInput) {
  util::StringDiagnostic missing;
  EXPECT_TRUE(run_input({}, missing.emitter()).failed());
  EXPECT_FALSE(missing.message().empty());
  const std::vector<uint8_t> oversized(kMaxInputSize + 1, 0);
  util::StringDiagnostic large;
  EXPECT_TRUE(run_input(oversized, large.emitter()).failed());
  EXPECT_FALSE(large.message().empty());
}

} // namespace
} // namespace rocjitsu::multiplexer_fuzz
