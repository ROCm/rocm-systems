// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/fault_injection/barrier_participant_count.h"

#include "barrier_fixture.h"
#include "barrier_oracle.h"
#include "rocjitsu/code/patch/fault_injection/barrier_id_scope.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace rocjitsu {
namespace {

const std::vector<uint32_t> kRun = {0xbefd00ffu, 0x000c0001u, 0xbe80517du, 0xbe805281u,
                                    0xbe804e81u, 0xbf940001u, 0xbf950000u, 0xbfb00000u};

// Derive the entire guest and its extent from the pristine fixture, independent of the plan.
bool matches_count(const FaultMutationContext &context, std::span<const uint8_t> image,
                   const test::DropTargetRow &row, uint32_t count) {
  const Section &source = *context.source().text_sections().front();
  const auto *bytes = reinterpret_cast<const uint8_t *>(source.data());
  test::ExpectedReplacement edit = {.offset = 0,
                                    .expected = std::vector<uint8_t>(bytes, bytes + 8),
                                    .replacement = std::vector<uint8_t>(bytes, bytes + 8)};
  uint32_t literal = 0;
  std::memcpy(&literal, bytes + 4, 4);
  literal = (literal & ~0x003f0000u) | (count << 16);
  std::memcpy(edit.replacement.data() + 4, &literal, 4);
  const std::optional<std::vector<uint8_t>> expected =
      test::expected_replacement_image(context.source(), std::span(&edit, 1), row.arch);
  if (!expected || !std::ranges::equal(*expected, image)) {
    return false;
  }
  const FaultMutationContext mutant(image);
  if (!mutant.source().is_valid() || mutant.source().text_sections().size() != 1 ||
      !test::descriptors_preserved(context, mutant)) {
    return false;
  }
  const Section &text = *mutant.source().text_sections().front();
  const uint64_t cave = source.size();
  std::unique_ptr<Decoder> decoder = Decoder::create(default_isa_target_registry(), row.target);
  if (!decoder || cave + 12 > text.size() || !test::branch_reaches(*decoder, text, 0, cave) ||
      !test::branch_reaches(*decoder, text, cave + 8, 8)) {
    return false;
  }
  std::array<uint32_t, 2> words = {};
  std::memcpy(words.data(), reinterpret_cast<const uint8_t *>(text.data()) + cave, 8);
  const DecodeResult mov = decoder->decode_window(words, cave);
  return mov.succeeded() && mov.value()->mnemonic() == "s_mov_b32" && mov.value()->size() == 8 &&
         words[0] == 0xbefd00ffu && words[1] == literal;
}

TEST(BarrierParticipantCount, ReplacesFullMovAndPreservesSiblingAndLifecycle) {
  for (const test::DropTargetRow &row : test::kDropRows) {
    if (row.arch != IsaFamily::Cdna5) {
      continue;
    }
    SCOPED_TRACE(row.name);
    const std::vector<uint8_t> image = test::make_barrier_elf_for_target(row, kRun, true);
    const FaultMutationContext context(image);
    FaultMutationError error;
    const FailureOr<BarrierCountPlan> plan =
        plan_barrier_participant_count(context, "test_kernel0", 16, 8, error);
    ASSERT_TRUE(plan.succeeded()) << error.message;
    EXPECT_EQ(plan.value().kind(), FaultMutationKind::BarrierParticipantCount);
    EXPECT_EQ(plan.value().owner().entry, "test_kernel0");
    const std::string_view warning = plan.value().warning();
    EXPECT_NE(warning.find("descriptor allocation"), std::string_view::npos);
    EXPECT_NE(warning.find("multi-wave workgroups"), std::string_view::npos);
    EXPECT_NE(warning.find("wave participation"), std::string_view::npos);
    EXPECT_NE(warning.find("initialize the ID before the first signal"), std::string_view::npos);
    EXPECT_NE(warning.find("late s_barrier_init clears earlier signals"), std::string_view::npos);
    EXPECT_NE(warning.find("original kernel completes under the same conditions"),
              std::string_view::npos);
    EXPECT_NE(warning.find("Later M0 readers"), std::string_view::npos);
    EXPECT_NE(warning.find("may hang"), std::string_view::npos);
    const NamedBarrierLifecycle &run = plan.value().lifecycle();
    ASSERT_TRUE(run.count_setup);
    EXPECT_EQ(run.count_setup->count, 12u);
    EXPECT_EQ(run.count_setup->mov.bytes.size(), 8u);
    EXPECT_EQ(run.pair.barrier_id, 1);
    EXPECT_EQ(run.leave.offset, 24u);
    const FailureOr<BarrierCountResult> result =
        apply_barrier_participant_count(context, plan.value(), error);
    ASSERT_TRUE(result.succeeded()) << error.message;
    EXPECT_EQ(result.value().plan.warning(), warning);
    EXPECT_EQ(result.value().logical_mutation_count, 1u);
    EXPECT_EQ(result.value().physical_edit_count, 1u);
    ASSERT_TRUE(matches_count(context, result.value().image, row, 8));
    const FaultMutationContext mutant(result.value().image);
    const Section &text = *mutant.source().text_sections().front();
    const uint64_t cave = context.source().text_sections().front()->size();
    // Splice, padding, init, leave, sibling, opcode, ID, count, reserved bit and return.
    for (const uint64_t offset :
         std::array<uint64_t, 10>{0, 4, 8, 24, 256, cave, cave + 4, cave + 6, cave + 7, cave + 8}) {
      std::vector<uint8_t> corrupt = result.value().image;
      corrupt[text.sectionOffset() + offset] ^= 1u;
      EXPECT_FALSE(matches_count(context, corrupt, row, 8));
    }
    const FaultMutationContext other(image);
    EXPECT_TRUE(apply_barrier_participant_count(other, plan.value(), error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
    EXPECT_TRUE(plan_barrier_participant_count(context, "test_kernel1", 16, 8, error).failed());
    EXPECT_TRUE(
        discover_drop_barriers(context, "test_kernel0", error, DropProfile::Named).failed());
    EXPECT_TRUE(discover_barrier_id_scope(context, "test_kernel0", error, BarrierIdProfile::Named)
                    .failed());
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  }
}

TEST(BarrierParticipantCount, CopiedPlanExpiresWithItsOriginalContext) {
  const std::vector<uint8_t> image = test::make_barrier_elf_for_target(test::kDropRows[4], kRun);
  FaultMutationError error;
  std::optional<BarrierCountPlan> saved;
  {
    const FaultMutationContext source(image);
    const FailureOr<BarrierCountPlan> plan =
        plan_barrier_participant_count(source, "test_kernel", 16, 8, error);
    ASSERT_TRUE(plan.succeeded()) << error.message;
    saved = plan.value();
    ASSERT_TRUE(apply_barrier_participant_count(source, *saved, error).succeeded())
        << error.message;
  }
  const FaultMutationContext fresh(image);
  EXPECT_TRUE(apply_barrier_participant_count(fresh, *saved, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
  EXPECT_TRUE(std::ranges::equal(fresh.image(), image));
}

TEST(BarrierParticipantCount, RequiresExactSignalAndDifferentSixBitCount) {
  const test::DropTargetRow &row = test::kDropRows[4];
  const FaultMutationContext context(test::make_barrier_elf_for_target(row, kRun));
  FaultMutationError error;
  for (uint32_t count : {0u, 12u, 64u, UINT32_MAX}) {
    EXPECT_TRUE(plan_barrier_participant_count(context, "test_kernel", 16, count, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::InvalidParameters);
  }
  for (uint64_t exact : {0u, 4u, 8u, 12u, 17u, 20u, 24u}) {
    EXPECT_TRUE(plan_barrier_participant_count(context, "test_kernel", exact, 8, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
  }
  EXPECT_TRUE(
      plan_barrier_participant_count(context, "test_kernel", std::nullopt, 8, error).failed());
  EXPECT_TRUE(
      plan_barrier_participant_count(context, "test_kernel", 16, std::nullopt, error).failed());
  EXPECT_TRUE(
      plan_barrier_participant_count(context, "test_kernel", 16, std::nullopt, error, 3).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
  EXPECT_TRUE(plan_barrier_participant_count(context, "test_kernel", 16, 8, error, 0).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
  for (uint32_t count : {1u, 63u}) {
    const FaultMutationContext edge(test::make_barrier_elf_for_target(
        row, {0xbefd00ffu, ((64 - count) << 16) | 16u, 0xbe80517du, 0xbe805290u, 0xbe805290u,
              0xbe804e90u, 0xbf940010u, 0xbf950000u, 0xbfb00000u}));
    const FailureOr<BarrierCountPlan> plan =
        plan_barrier_participant_count(edge, "test_kernel", 20, count, error);
    ASSERT_TRUE(plan.succeeded()) << error.message;
    EXPECT_EQ(plan.value().lifecycle().joins.size(), 2u);
    const FailureOr<BarrierCountResult> result =
        apply_barrier_participant_count(edge, plan.value(), error);
    ASSERT_TRUE(result.succeeded()) << error.message;
    EXPECT_TRUE(matches_count(edge, result.value().image, row, count));
  }
}

TEST(BarrierParticipantCount, RejectsUnprovenSetupOrIncompleteRun) {
  const test::DropTargetRow &row = test::kDropRows[4];
  FaultMutationError error;
  auto reject = [&](const std::vector<uint32_t> &words) {
    const std::vector<uint8_t> image = test::make_barrier_elf_for_target(row, words);
    const FaultMutationContext context(image);
    EXPECT_TRUE(discover_barrier_participant_count(context, "test_kernel", error).failed());
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  };
  reject({0xbe805181u, 0xbe805281u, 0xbe804e81u, 0xbf940001u, 0xbf950000u, 0xbfb00000u});
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
  // Truncating the count to six bits would turn 0x004c0001 into a valid count of 12.
  for (uint32_t literal :
       {1u, 0x00400001u, 0x004c0001u, 0xc0000u, 0xc0011u, 0xc0041u, 0x800c0001u}) {
    SCOPED_TRACE(literal);
    std::vector<uint32_t> words = kRun;
    words[1] = literal;
    reject(words);
    EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
  }
  for (size_t index = 2; index <= 6; ++index) {
    SCOPED_TRACE(index);
    std::vector<uint32_t> words = kRun;
    words.erase(words.begin() + index);
    reject(words);
    words = kRun;
    ++words[index];
    reject(words);
    if (index <= 4) {
      words = kRun;
      words[index] |= 0x10000u;
      reject(words);
    }
  }
  std::vector<uint32_t> words = kRun;
  words[0] = 0xbe8000ffu; // literal to s0
  reject(words);
  words = kRun;
  words.erase(words.begin() + 1);
  words[0] = 0xbefd0000u; // dynamic s0 to M0
  reject(words);
  words = kRun;
  words.insert(words.begin() + 2, 0xbefd0081u); // clobber
  reject(words);
  words = kRun;
  words.insert(words.begin(), 0xbfa10002u); // conditional branch bypassing setup
  reject(words);
  words = kRun;
  words.insert(words.begin(), {test::checked_encoding(build_s_branch(2, row.arch)), 0xbf850001u,
                               0xbf800000u}); // skipped clause covers MOV
  reject(words);
  words = kRun;
  words.insert(words.end() - 1, {0xbe805181u, 0xbe805281u, 0xbe804e81u, 0xbf940001u, 0xbf950000u});
  reject(words);
  // CDNA5 is wave32 even when older producers omit the descriptor bit.
  test::DropTargetRow legacy = row;
  legacy.wave_size = 64; // fixture clears the bit
  const FaultMutationContext implicit32(test::make_barrier_elf_for_target(legacy, kRun));
  EXPECT_TRUE(discover_barrier_participant_count(implicit32, "test_kernel", error).succeeded());
  const FaultMutationContext wave64(test::make_barrier_elf_for_target(test::kDropRows[1], kRun));
  EXPECT_TRUE(discover_barrier_participant_count(wave64, "test_kernel", error).failed());
}

TEST(BarrierParticipantCount, OutOfRangeBranchLeavesPristineSourceReusable) {
  std::vector<uint32_t> words = kRun;
  words.pop_back();
  words.resize(32769, 0xbf800000u);
  words.insert(words.end(), kRun.begin(), kRun.end());
  const std::vector<uint8_t> image = test::make_barrier_elf_for_target(test::kDropRows[4], words);
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<BarrierCountPlan> first =
      plan_barrier_participant_count(context, "test_kernel", 16, 8, error);
  ASSERT_TRUE(first.succeeded()) << error.message;
  EXPECT_TRUE(apply_barrier_participant_count(context, first.value(), error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::ValidationFailure);
  EXPECT_TRUE(std::ranges::equal(context.image(), image));
  const FailureOr<BarrierCountPlan> second =
      plan_barrier_participant_count(context, "test_kernel", 32769 * 4 + 16, 8, error);
  ASSERT_TRUE(second.succeeded()) << error.message;
  EXPECT_TRUE(apply_barrier_participant_count(context, second.value(), error).succeeded())
      << error.message;
  EXPECT_TRUE(std::ranges::equal(context.image(), image));
}
} // namespace
} // namespace rocjitsu
