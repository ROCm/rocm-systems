// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/fault_injection/barrier_id_scope.h"

#include "barrier_fixture.h"
#include "barrier_oracle.h"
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

constexpr uint32_t kEnd = 0xbfb00000u;
using test::kSignal;
using test::kWait;

// Build both expected guests directly from pristine fields, independent of the
// plan. Check all bytes, then decode each source branch, guest and continuation.
bool matches_pair(const FaultMutationContext &context, std::span<const uint8_t> image,
                  const test::DropTargetRow &row, int32_t id) {
  const Section &source = *context.source().text_sections().front();
  const auto *bytes = reinterpret_cast<const uint8_t *>(source.data());
  std::vector<test::ExpectedReplacement> edits;
  for (const uint64_t offset : {0u, 12u}) {
    uint32_t word = 0;
    std::memcpy(&word, bytes + offset, sizeof(word));
    word = offset == 0 ? (word & 0xffffff00u) | static_cast<uint32_t>(0xc0 - id)
                       : (word & 0xffff0000u) | static_cast<uint16_t>(id);
    std::vector<uint8_t> guest(sizeof(word));
    std::memcpy(guest.data(), &word, sizeof(word));
    edits.push_back({.offset = offset,
                     .expected = std::vector<uint8_t>(bytes + offset, bytes + offset + 4),
                     .replacement = std::move(guest)});
  }
  const std::optional<std::vector<uint8_t>> expected =
      test::expected_replacement_image(context.source(), edits, row.arch);
  if (!expected || !std::ranges::equal(*expected, image)) {
    return false;
  }
  const FaultMutationContext mutant(image);
  if (!mutant.source().is_valid() || mutant.source().text_sections().size() != 1 ||
      !test::descriptors_preserved(context, mutant)) {
    return false;
  }
  const Section &text = *mutant.source().text_sections().front();
  std::unique_ptr<Decoder> decoder = Decoder::create(default_isa_target_registry(), row.target);
  uint64_t cave = source.size();
  for (const test::ExpectedReplacement &edit : edits) {
    if (!decoder || cave + 8 > text.size() ||
        !test::branch_reaches(*decoder, text, edit.offset, cave) ||
        !test::branch_reaches(*decoder, text, cave + 4, edit.offset + 4)) {
      return false;
    }
    uint32_t word = 0;
    std::memcpy(&word, reinterpret_cast<const uint8_t *>(text.data()) + cave, sizeof(word));
    const DecodeResult decoded = decoder->decode_window(std::span(&word, 1), cave);
    if (decoded.failed() || decoded.value()->size() != 4 || !decoded.value()->src_operand(0)) {
      return false;
    }
    const Operand &operand = *decoded.value()->src_operand(0);
    if (edit.offset == 0) {
      if (decoded.value()->mnemonic() != "s_barrier_signal" ||
          operand.const_value() != static_cast<uint64_t>(id)) {
        return false;
      }
    } else if (decoded.value()->mnemonic() != "s_barrier_wait" ||
               static_cast<int16_t>(operand.encoding_value()) != id) {
      return false;
    }
    cave += 8;
  }
  return true;
}

TEST(BarrierIdScope, EveryBuiltinTransitionPreservesSiblingsAndInterveningInstructions) {
  for (const test::DropTargetRow &row : test::kDropRows) {
    if (!row.split) {
      continue;
    }
    SCOPED_TRACE(row.name);
    const uint32_t nop = test::checked_encoding(build_s_nop(0, row.arch));
    const int32_t limit = row.arch == IsaFamily::Rdna4 ? -2 : -4;
    for (int32_t source = -1; source >= limit; source -= 2) {
      SCOPED_TRACE(source);
      const std::vector<uint8_t> image =
          test::make_barrier_elf_for_target(row,
                                            {source == -1 ? kSignal : 0xbe804ec3u, nop, nop,
                                             source == -1 ? kWait : 0xbf94fffdu, kEnd},
                                            true);
      const FaultMutationContext context(image);
      FaultMutationError error;
      for (int32_t id = -1; id >= -4; --id) {
        SCOPED_TRACE(id);
        const FailureOr<BarrierIdPlan> plan =
            plan_barrier_id_scope(context, "test_kernel0", 0, id, error);
        if (id < limit || id == source) {
          EXPECT_TRUE(plan.failed());
          EXPECT_EQ(error.code, FaultMutationErrorCode::InvalidParameters);
          continue;
        }
        ASSERT_TRUE(plan.succeeded()) << error.message;
        EXPECT_EQ(plan.value().owner().entry, "test_kernel0");
        EXPECT_EQ(plan.value().barrier().barrier_id, source);
        EXPECT_EQ(plan.value().barrier().scope,
                  source == -1 ? StaticBarrierScope::Workgroup : StaticBarrierScope::Cluster);
        EXPECT_EQ(plan.value().destination().id, id);
        EXPECT_EQ(plan.value().destination().scope,
                  id >= -2 ? StaticBarrierScope::Workgroup : StaticBarrierScope::Cluster);
        EXPECT_EQ(plan.value().trap_only(), id == -2 || id == -4);
        std::vector<std::string_view> warnings;
        if (id == -2 || id == -4) {
          warnings.push_back(kTrapBarrierWarning);
        }
        if (source == -3 || id == -3) {
          warnings.push_back(kClusterBarrierAssumption);
        }
        EXPECT_EQ(plan.value().warnings(), warnings);
        const FailureOr<BarrierIdResult> result =
            apply_barrier_id_scope(context, plan.value(), error);
        ASSERT_TRUE(result.succeeded()) << error.message;
        EXPECT_EQ(result.value().plan.warnings(), warnings);
        EXPECT_EQ(result.value().logical_mutation_count, 1u);
        EXPECT_EQ(result.value().physical_edit_count, 2u);
        ASSERT_TRUE(matches_pair(context, result.value().image, row, id));
        const FailureOr<BarrierIdResult> replay =
            apply_barrier_id_scope(context, plan.value(), error);
        ASSERT_TRUE(replay.succeeded()) << error.message;
        EXPECT_EQ(replay.value().image, result.value().image);
        const FaultMutationContext mutant(result.value().image);
        const Section &text = *mutant.source().text_sections().front();
        const uint64_t cave = context.source().text_sections().front()->size();
        for (const uint64_t offset :
             std::array<uint64_t, 6>{4, cave, cave + 2, cave + 4, cave + 8, cave + 12}) {
          std::vector<uint8_t> corrupt = result.value().image;
          corrupt[text.sectionOffset() + offset] ^= 1;
          EXPECT_FALSE(matches_pair(context, corrupt, row, id));
        }
      }
      EXPECT_TRUE(std::ranges::equal(context.image(), image));
    }
  }
}

TEST(BarrierIdScope, ExactSecondPairPreservesTheFirstAndProjectsBothGuestWords) {
  const FaultMutationContext context(test::make_barrier_elf_for_target(
      test::kDropRows[2], {kSignal, kWait, kSignal, kWait, kEnd}));
  FaultMutationError error;
  const FailureOr<BarrierIdPlan> plan = plan_barrier_id_scope(context, "test_kernel", 8, -2, error);
  ASSERT_TRUE(plan.succeeded()) << error.message;
  EXPECT_EQ(plan.value().kind(), FaultMutationKind::BarrierIdScope);
  const std::array<uint32_t, 2> guests = {0xbe804ec2u, 0xbf94fffeu};
  EXPECT_EQ(plan.value().replacement_words(), guests);
  const FailureOr<BarrierIdResult> result = apply_barrier_id_scope(context, plan.value(), error);
  ASSERT_TRUE(result.succeeded()) << error.message;
  const std::array<test::ExpectedReplacement, 2> edits = {
      test::ExpectedReplacement{.offset = 8,
                                .expected = {0xc1, 0x4e, 0x80, 0xbe},
                                .replacement = {0xc2, 0x4e, 0x80, 0xbe}},
      test::ExpectedReplacement{.offset = 12,
                                .expected = {0xff, 0xff, 0x94, 0xbf},
                                .replacement = {0xfe, 0xff, 0x94, 0xbf}}};
  const std::optional<std::vector<uint8_t>> expected =
      test::expected_replacement_image(context.source(), edits, IsaFamily::Rdna4);
  ASSERT_TRUE(expected);
  EXPECT_EQ(result.value().image, *expected);
}

TEST(BarrierIdScope, RejectsFullSingletonFamilies) {
  for (const test::DropTargetRow &row : test::kDropRows) {
    if (!row.split) {
      const FaultMutationContext context(
          test::make_barrier_elf_for_target(row, test::make_barrier_words(row)));
      FaultMutationError error;
      EXPECT_TRUE(discover_barrier_id_scope(context, "test_kernel", error).failed());
      EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
    }
  }
}

TEST(BarrierIdScope, RequiresExactLiveSourceAndDifferentKnownDestination) {
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(test::kDropRows[2], {kSignal, kWait, kEnd}, true);
  const FaultMutationContext context(image);
  FaultMutationError error;
  EXPECT_TRUE(plan_barrier_id_scope(context, "test_kernel0", std::nullopt, -2, error).failed());
  EXPECT_TRUE(plan_barrier_id_scope(context, "test_kernel0", 0, std::nullopt, error).failed());
  EXPECT_TRUE(plan_barrier_id_scope(context, "test_kernel1", 0, -2, error).failed());
  for (const int32_t id : {0, 1, -5, INT32_MIN, INT32_MAX}) {
    EXPECT_TRUE(plan_barrier_id_scope(context, "test_kernel0", 0, id, error).failed());
  }
  for (const uint64_t offset : {1u, 4u, 8u, 256u}) {
    EXPECT_TRUE(plan_barrier_id_scope(context, "test_kernel0", offset, -2, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::InvalidParameters);
    EXPECT_EQ(error.offset, offset);
  }
  BarrierIdPlan stale;
  EXPECT_TRUE(apply_barrier_id_scope(context, stale, error).failed());
  {
    const FaultMutationContext other(image);
    const FailureOr<BarrierIdPlan> selected =
        plan_barrier_id_scope(other, "test_kernel0", 0, -2, error);
    ASSERT_TRUE(selected.succeeded()) << error.message;
    stale = selected.value();
    EXPECT_TRUE(apply_barrier_id_scope(context, stale, error).failed());
  }
  EXPECT_TRUE(apply_barrier_id_scope(context, stale, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
}

TEST(BarrierIdScope, ReportsNoncanonicalSignalOffsetAfterValidPair) {
  const FaultMutationContext context(test::make_barrier_elf_for_target(
      test::kDropRows[4], {kSignal, kWait, 0xbe814ec1u, kWait, kEnd}));
  FaultMutationError error;
  EXPECT_TRUE(plan_barrier_id_scope(context, "test_kernel", 8, -2, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
  EXPECT_EQ(error.offset, 8u);
}

TEST(BarrierIdScope, RejectsAliasesTrapSourcesDynamicLiteralAndIncompletePairs) {
  for (const std::vector<uint32_t> &words :
       std::vector<std::vector<uint32_t>>{{0xbe814ec1u, kWait, kEnd},
                                          {0xbe804e7du, kWait, kEnd},
                                          {0xbe804effu, 0xffffffffu, kWait, kEnd},
                                          {0xbe804ec2u, 0xbf94fffeu, kEnd},
                                          {0xbe804ec4u, 0xbf94fffcu, kEnd},
                                          {kSignal, 0xbf94fffdu, kEnd},
                                          {kSignal, kEnd},
                                          {kWait, kSignal, kEnd},
                                          {kSignal, kSignal, kWait, kEnd},
                                          {kSignal, kWait, kSignal, kEnd}}) {
    SCOPED_TRACE(testing::PrintToString(words));
    const FaultMutationContext context(
        test::make_barrier_elf_for_target(test::kDropRows[4], words));
    FaultMutationError error;
    EXPECT_TRUE(plan_barrier_id_scope(context, "test_kernel", 0, -3, error).failed());
  }
}

TEST(BarrierIdScope, LateWaitReturnFailureNeverPublishesTheSignal) {
  const std::vector<uint8_t> image = test::make_out_of_range_second_member_elf();
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<BarrierIdPlan> plan = plan_barrier_id_scope(context, "test_kernel", 0, -2, error);
  ASSERT_TRUE(plan.succeeded()) << error.message;
  for (int attempt = 0; attempt < 2; ++attempt) {
    EXPECT_TRUE(apply_barrier_id_scope(context, plan.value(), error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::ValidationFailure);
    EXPECT_NE(error.message.find("return branch exceeds s_branch simm16"), std::string::npos);
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  }
}

} // namespace
} // namespace rocjitsu
