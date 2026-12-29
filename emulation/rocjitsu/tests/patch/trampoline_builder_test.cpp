// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/trampoline_builder.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/builders/spill_builders.h"
#include "rocjitsu/code/builders/vector_builders.h"
#include "rocjitsu/code/patch/probe_callable.h"
#include "rocjitsu/code/rj_code.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace rocjitsu {
namespace {

uint32_t word_at(const std::vector<uint8_t> &bytes, size_t byte_off) {
  uint32_t w = 0;
  std::memcpy(&w, bytes.data() + byte_off, sizeof(w));
  return w;
}

int16_t decode_sopp_simm16(uint32_t word) { return static_cast<int16_t>(word & 0xFFFFu); }

uint64_t resolve_sopp_target(uint64_t branch_pc, uint32_t branch_word) {
  return branch_pc + 4 + static_cast<int64_t>(decode_sopp_simm16(branch_word)) * 4;
}

TrampolinePlan make_omitted_original_plan(rocjitsu::IsaFamily arch,
                                          const std::vector<uint32_t> &original,
                                          uint64_t anchor = 0x100, uint64_t trampoline = 0x200) {
  TrampolinePlan plan;
  plan.arch = arch;
  plan.anchor_offset = anchor;
  plan.original_size = static_cast<uint32_t>(original.size() * sizeof(uint32_t));
  plan.trampoline_offset = trampoline;
  plan.return_target = anchor + plan.original_size;
  plan.original_words = original;
  plan.emit_original = false;
  return plan;
}

//==============================================================================
// Permanent contract: byte layout, branch math, arch honoring
//
// These tests describe what TrampolineBuilder::build() must always produce
// from a valid plan.
//==============================================================================

TEST(TrampolineBuilder, DistinguishesBranchCapacityFromMalformedCoordinates) {
  const TrampolinePlan original = make_omitted_original_plan(IsaFamily::Cdna4, {0xbe800080u});
  std::string message;
  TrampolineBuildErrorCode code = TrampolineBuildErrorCode::None;
  TrampolinePlan plan = original;
  plan.trampoline_offset = 0x40000;
  EXPECT_FALSE(TrampolineBuilder::build(plan, &message, &code));
  EXPECT_EQ(code, TrampolineBuildErrorCode::UnsupportedControlTransferRange);
  plan.patch_anchor = false;
  EXPECT_FALSE(TrampolineBuilder::build(plan, &message, &code));
  EXPECT_EQ(code, TrampolineBuildErrorCode::UnsupportedControlTransferRange);
  plan = original;
  plan.anchor_offset += 2;
  EXPECT_FALSE(TrampolineBuilder::build(plan, &message, &code));
  EXPECT_EQ(code, TrampolineBuildErrorCode::InvalidPlan);
  plan = original;
  plan.return_target += 2;
  EXPECT_FALSE(TrampolineBuilder::build(plan, &message, &code));
  EXPECT_EQ(code, TrampolineBuildErrorCode::InvalidPlan);
  plan = original;
  plan.patch_anchor = false;
  plan.trampoline_offset = UINT64_MAX - 3;
  EXPECT_FALSE(TrampolineBuilder::build(plan, &message, &code));
  EXPECT_EQ(code, TrampolineBuildErrorCode::InvalidPlan);
  plan = original;
  plan.original_words.clear();
  EXPECT_FALSE(TrampolineBuilder::build(plan, &message, &code));
  EXPECT_EQ(code, TrampolineBuildErrorCode::InvalidPlan);
  EXPECT_TRUE(TrampolineBuilder::build(original, &message, &code));
  EXPECT_EQ(code, TrampolineBuildErrorCode::None);
  EXPECT_FALSE(TrampolineBuilder::emit_probe_call(original, &message, &code));
  EXPECT_EQ(code, TrampolineBuildErrorCode::InvalidPlan);
}

TEST(TrampolineBuilder, Emits4ByteRelocationAnchorPatch) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint64_t kAnchor = 0x100;
  constexpr uint64_t kTrampoline = 0x200;
  constexpr uint32_t kOriginalWord = 0xDEADBEEFu;

  TrampolinePlan plan;
  plan.arch = kArch;
  plan.anchor_offset = kAnchor;
  plan.original_size = 4;
  plan.trampoline_offset = kTrampoline;
  plan.return_target = kAnchor + 4;
  plan.original_words.assign(1, kOriginalWord);
  util::FailureOr<uint32_t> maybe_nop = build_s_nop(0, kArch);
  ASSERT_TRUE(maybe_nop.succeeded());
  const uint32_t nop = maybe_nop.value();
  plan.before_items = {InlineAsmItem{{nop}}};
  plan.emit_original = true;

  auto bytes = TrampolineBuilder::build(plan);
  ASSERT_TRUE(bytes.has_value());

  // Patched anchor is one s_branch covering the forward delta.
  // forward_simm16 = (0x200 - (0x100 + 4)) / 4 = 63.
  ASSERT_EQ(bytes->patched_anchor_bytes.size(), 4u);
  util::FailureOr<uint32_t> forward_branch = build_s_branch(63, kArch);
  ASSERT_TRUE(forward_branch.succeeded());
  EXPECT_EQ(word_at(bytes->patched_anchor_bytes, 0), forward_branch.value());

  // Trampoline: [before s_nop, original word, return s_branch].
  // return_branch_offset = 0x200 + 4 + 4 = 0x208.
  // return_simm16 = (0x104 - (0x208 + 4)) / 4 = -66.
  ASSERT_EQ(bytes->trampoline_words.size(), 3u);
  EXPECT_EQ(bytes->trampoline_words[0], nop);
  EXPECT_EQ(bytes->trampoline_words[1], kOriginalWord);
  util::FailureOr<uint32_t> return_branch = build_s_branch(-66, kArch);
  ASSERT_TRUE(return_branch.succeeded());
  EXPECT_EQ(bytes->trampoline_words[2], return_branch.value());
}

TEST(TrampolineBuilder, Emits8ByteRelocationAnchorPatchWithNopTail) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint64_t kAnchor = 0x100;
  constexpr uint64_t kTrampoline = 0x200;
  constexpr uint32_t kW0 = 0xAAAA1111u;
  constexpr uint32_t kW1 = 0xBBBB2222u;

  TrampolinePlan plan;
  plan.arch = kArch;
  plan.anchor_offset = kAnchor;
  plan.original_size = 8;
  plan.trampoline_offset = kTrampoline;
  plan.return_target = kAnchor + 8;
  plan.original_words = {kW0, kW1};
  util::FailureOr<uint32_t> maybe_nop = build_s_nop(0, kArch);
  ASSERT_TRUE(maybe_nop.succeeded());
  const uint32_t nop = maybe_nop.value();
  plan.before_items = {InlineAsmItem{{nop}}};
  plan.emit_original = true;

  auto bytes = TrampolineBuilder::build(plan);
  ASSERT_TRUE(bytes.has_value());

  // Patched anchor is s_branch + s_nop 0 tail (preserves the 8-byte slot).
  ASSERT_EQ(bytes->patched_anchor_bytes.size(), 8u);
  util::FailureOr<uint32_t> forward_branch = build_s_branch(63, kArch);
  ASSERT_TRUE(forward_branch.succeeded());
  EXPECT_EQ(word_at(bytes->patched_anchor_bytes, 0), forward_branch.value());
  EXPECT_EQ(word_at(bytes->patched_anchor_bytes, 4), nop);

  // Trampoline: [before s_nop, w0, w1, return s_branch].
  // return_branch_offset = 0x200 + 4 + 8 = 0x20C.
  // return_simm16 = (0x108 - (0x20C + 4)) / 4 = -66.
  ASSERT_EQ(bytes->trampoline_words.size(), 4u);
  EXPECT_EQ(bytes->trampoline_words[0], nop);
  EXPECT_EQ(bytes->trampoline_words[1], kW0);
  EXPECT_EQ(bytes->trampoline_words[2], kW1);
  util::FailureOr<uint32_t> return_branch = build_s_branch(-66, kArch);
  ASSERT_TRUE(return_branch.succeeded());
  EXPECT_EQ(bytes->trampoline_words[3], return_branch.value());
}

TEST(TrampolineBuilder, OmittedOriginalEmptyBodySplicesCompleteInstructionExtents) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  constexpr uint64_t kAnchor = 0x100;
  constexpr uint64_t kTrampoline = 0x200;
  const util::FailureOr<uint32_t> forward_branch = build_s_branch(63, kArch);
  ASSERT_TRUE(forward_branch.succeeded());
  const util::FailureOr<uint32_t> branch_opcode = build_s_branch(0, kArch);
  ASSERT_TRUE(branch_opcode.succeeded());
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  ASSERT_TRUE(nop.succeeded());
  // Complete RDNA4 instructions: scalar move, literal move, and global store.
  const std::vector<std::vector<uint32_t>> originals = {
      {0xbe800080u}, {0xbe8000ffu, 0x12345678u}, {0xee068002u, 0x00800000u, 0}};
  for (const std::vector<uint32_t> &original : originals) {
    const uint32_t original_size = static_cast<uint32_t>(original.size() * sizeof(uint32_t));
    SCOPED_TRACE(original_size);
    const TrampolinePlan plan = make_omitted_original_plan(kArch, original, kAnchor, kTrampoline);
    std::string error;
    const std::optional<TrampolineBytes> bytes = TrampolineBuilder::build(plan, &error);
    ASSERT_TRUE(bytes) << error;
    ASSERT_EQ(bytes->patched_anchor_bytes.size(), original_size);
    EXPECT_EQ(word_at(bytes->patched_anchor_bytes, 0), forward_branch.value());
    EXPECT_EQ(resolve_sopp_target(kAnchor, word_at(bytes->patched_anchor_bytes, 0)), kTrampoline);
    for (uint32_t offset = sizeof(uint32_t); offset < original_size; offset += sizeof(uint32_t)) {
      EXPECT_EQ(word_at(bytes->patched_anchor_bytes, offset), nop.value());
    }
    // An empty replacement contains only the branch past the complete original.
    ASSERT_EQ(bytes->trampoline_words.size(), 1u);
    EXPECT_EQ(bytes->trampoline_words.front() & 0xffff0000u, branch_opcode.value());
    EXPECT_EQ(resolve_sopp_target(kTrampoline, bytes->trampoline_words.front()),
              plan.return_target);
    EXPECT_EQ(bytes->original_byte_offset, 0u);
  }
}

TEST(TrampolineBuilder, OmittedOriginalReplacementBodyContainsNoReplayedGuestWords) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  constexpr uint64_t kAnchor = 0x100;
  constexpr uint64_t kTrampoline = 0x200;
  const util::FailureOr<uint32_t> padding = build_s_nop(0, kArch);
  ASSERT_TRUE(padding.succeeded());
  const util::FailureOr<uint32_t> branch_opcode = build_s_branch(0, kArch);
  ASSERT_TRUE(branch_opcode.succeeded());
  const std::vector<std::vector<uint32_t>> originals = {
      {0xbe800080u}, {0xbe8000ffu, 0x12345678u}, {0xee068002u, 0x00800000u, 0}};
  for (const std::vector<uint32_t> &original : originals) {
    for (const uint32_t replacement_words : {1u, 2u, 3u, 4u}) {
      SCOPED_TRACE(original.size());
      SCOPED_TRACE(replacement_words);
      std::vector<uint32_t> replacement;
      for (uint32_t index = 0; index < replacement_words; ++index) {
        const util::FailureOr<uint32_t> nop = build_s_nop(index + 1, kArch);
        ASSERT_TRUE(nop.succeeded());
        replacement.push_back(nop.value());
      }
      const uint32_t original_size = static_cast<uint32_t>(original.size() * sizeof(uint32_t));
      TrampolinePlan plan = make_omitted_original_plan(kArch, original, kAnchor, kTrampoline);
      plan.after_items = {InlineAsmItem{.words = replacement}};
      std::string error;
      const std::optional<TrampolineBytes> bytes = TrampolineBuilder::build(plan, &error);
      ASSERT_TRUE(bytes) << error;
      ASSERT_EQ(bytes->patched_anchor_bytes.size(), original_size);
      EXPECT_EQ(resolve_sopp_target(kAnchor, word_at(bytes->patched_anchor_bytes, 0)), kTrampoline);
      for (uint32_t offset = sizeof(uint32_t); offset < original_size; offset += sizeof(uint32_t)) {
        EXPECT_EQ(word_at(bytes->patched_anchor_bytes, offset), padding.value());
      }
      ASSERT_EQ(bytes->trampoline_words.size(), replacement.size() + 1);
      EXPECT_TRUE(
          std::equal(replacement.begin(), replacement.end(), bytes->trampoline_words.begin()));
      EXPECT_EQ(bytes->original_byte_offset, 0u);
      const uint64_t return_pc = kTrampoline + replacement.size() * sizeof(uint32_t);
      EXPECT_EQ(bytes->trampoline_words.back() & 0xffff0000u, branch_opcode.value());
      EXPECT_EQ(resolve_sopp_target(return_pc, bytes->trampoline_words.back()), plan.return_target);
      for (const uint32_t original_word : original) {
        EXPECT_EQ(std::ranges::find(bytes->trampoline_words, original_word),
                  bytes->trampoline_words.end());
      }
    }
  }
}

TEST(TrampolineBuilder, OmittedOriginalRejectsMalformedAnchorExtentsAndWords) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  for (const uint32_t original_size : {0u, 2u, 6u, 16u}) {
    SCOPED_TRACE(original_size);
    TrampolinePlan plan =
        make_omitted_original_plan(kArch, std::vector<uint32_t>(original_size / 4));
    plan.original_size = original_size;
    plan.return_target = plan.anchor_offset + original_size;
    std::string error;
    EXPECT_FALSE(TrampolineBuilder::build(plan, &error));
    EXPECT_NE(error.find("original_size"), std::string::npos) << error;
  }
  TrampolinePlan mismatch = make_omitted_original_plan(kArch, {0xee068002u, 0x00800000u});
  mismatch.original_size = 12;
  mismatch.return_target = mismatch.anchor_offset + mismatch.original_size;
  std::string error;
  EXPECT_FALSE(TrampolineBuilder::build(mismatch, &error));
  EXPECT_NE(error.find("original_words"), std::string::npos) << error;
}

TEST(TrampolineBuilder, OmittedOriginalChecksBothBranchRangesForTwelveByteAnchors) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kArch);
  ASSERT_TRUE(nop.succeeded());
  for (const bool forward_overflow : {false, true}) {
    SCOPED_TRACE(forward_overflow);
    TrampolinePlan plan = make_omitted_original_plan(
        kArch, {0xee068002u, 0x00800000u, 0}, 0, 4 + (32767ull + (forward_overflow ? 1 : 0)) * 4);
    plan.after_items = {InlineAsmItem{.words = std::vector<uint32_t>(4, nop.value())}};
    std::string error;
    EXPECT_FALSE(TrampolineBuilder::build(plan, &error));
    EXPECT_NE(error.find(forward_overflow ? "forward" : "return"), std::string::npos) << error;
  }
}

TEST(TrampolineBuilder, ReplayRejectsOversizedInstructionsWithOrWithoutAnAnchorSplice) {
  for (const bool patch_anchor : {false, true}) {
    SCOPED_TRACE(patch_anchor);
    TrampolinePlan plan =
        make_omitted_original_plan(rocjitsu::IsaFamily::Rdna4, std::vector<uint32_t>(4));
    plan.emit_original = true;
    plan.patch_anchor = patch_anchor;
    std::string error;
    EXPECT_FALSE(TrampolineBuilder::build(plan, &error));
    EXPECT_NE(error.find("original_size"), std::string::npos) << error;
  }
}

TEST(TrampolineBuilder, OmittedOriginalEntryWithoutAnchorSpliceKeepsTwelveByteSupport) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  const util::FailureOr<uint32_t> maybe_nop = build_s_nop(1, kArch);
  ASSERT_TRUE(maybe_nop.succeeded());
  const uint32_t nop = maybe_nop.value();
  TrampolinePlan plan = make_omitted_original_plan(kArch, {0xee068002u, 0x00800000u, 0});
  plan.return_target = plan.anchor_offset;
  plan.before_items = {InlineAsmItem{.words = {nop}}};
  plan.patch_anchor = false;
  std::string error;
  const std::optional<TrampolineBytes> bytes = TrampolineBuilder::build(plan, &error);
  ASSERT_TRUE(bytes) << error;
  EXPECT_TRUE(bytes->patched_anchor_bytes.empty());
  ASSERT_EQ(bytes->trampoline_words.size(), 2u);
  EXPECT_EQ(bytes->trampoline_words.front(), nop);
  EXPECT_EQ(resolve_sopp_target(0x204, bytes->trampoline_words.back()), plan.return_target);
}

// build_s_branch uses opcode 32 on RDNA3/3.5/4 and opcode 2 on CDNA1-4. If the
// builder hard-coded one of those, this test would catch it.
TEST(TrampolineBuilder, RespectsTargetArchForBranchEncoding) {
  constexpr rocjitsu::IsaFamily kRdna = rocjitsu::IsaFamily::Rdna4;
  constexpr rocjitsu::IsaFamily kCdna = rocjitsu::IsaFamily::Cdna4;

  TrampolinePlan plan;
  plan.arch = kRdna;
  plan.anchor_offset = 0x100;
  plan.original_size = 4;
  plan.trampoline_offset = 0x200;
  plan.return_target = 0x104;
  plan.original_words.assign(1, 0xCAFEF00Du);
  util::FailureOr<uint32_t> maybe_s_nop_7 = build_s_nop(0, kRdna);
  ASSERT_TRUE(maybe_s_nop_7.succeeded());
  plan.before_items = {InlineAsmItem{{maybe_s_nop_7.value()}}};
  plan.emit_original = true;

  auto bytes = TrampolineBuilder::build(plan);
  ASSERT_TRUE(bytes.has_value());
  util::FailureOr<uint32_t> maybe_s_branch_5 = build_s_branch(63, kRdna);
  ASSERT_TRUE(maybe_s_branch_5.succeeded());
  EXPECT_EQ(word_at(bytes->patched_anchor_bytes, 0), maybe_s_branch_5.value());
  util::FailureOr<uint32_t> maybe_s_branch_6 = build_s_branch(63, kCdna);
  ASSERT_TRUE(maybe_s_branch_6.succeeded());
  EXPECT_NE(word_at(bytes->patched_anchor_bytes, 0), maybe_s_branch_6.value())
      << "Builder must use plan.arch, not a hard-coded opcode";
  util::FailureOr<uint32_t> maybe_s_branch_7 = build_s_branch(-66, kRdna);
  ASSERT_TRUE(maybe_s_branch_7.succeeded());
  EXPECT_EQ(bytes->trampoline_words.back(), maybe_s_branch_7.value());
}

TEST(TrampolineBuilder, ForwardBranchOverflowFails) {
  // forward_simm16 = (trampoline - (anchor + 4)) / 4. Place trampoline one
  // dword past the positive INT16 limit so the forward branch cannot fit.
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr int64_t kJustOver = (static_cast<int64_t>(std::numeric_limits<int16_t>::max()) + 1) * 4;
  constexpr uint64_t kAnchor = 0x100;
  const uint64_t kTrampoline = kAnchor + 4 + static_cast<uint64_t>(kJustOver);

  TrampolinePlan plan;
  plan.arch = kArch;
  plan.anchor_offset = kAnchor;
  plan.original_size = 4;
  plan.trampoline_offset = kTrampoline;
  plan.return_target = kAnchor + 4;
  plan.original_words.assign(1, 0xDEADBEEFu);
  util::FailureOr<uint32_t> maybe_s_nop_8 = build_s_nop(0, kArch);
  ASSERT_TRUE(maybe_s_nop_8.succeeded());
  plan.before_items = {InlineAsmItem{{maybe_s_nop_8.value()}}};
  plan.emit_original = true;

  std::string err;
  EXPECT_FALSE(TrampolineBuilder::build(plan, &err).has_value());
  EXPECT_FALSE(err.empty()) << "Builder must explain the rejection";
  EXPECT_NE(err.find("forward"), std::string::npos)
      << "Diagnostic must identify the forward branch, got: " << err;
}

// original_size and original_words.size()*4 must agree. The builder rejects
// inconsistent plans rather than silently using one or the other.
TEST(TrampolineBuilder, RejectsOriginalWordsSizeMismatch) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  TrampolinePlan plan;
  plan.arch = kArch;
  plan.anchor_offset = 0x100;
  plan.original_size = 8; // expects 2 words ...
  plan.trampoline_offset = 0x200;
  plan.return_target = 0x108;
  plan.original_words.assign(1, 0xDEADBEEFu); // ... but only one provided.
  util::FailureOr<uint32_t> maybe_s_nop_9 = build_s_nop(0, kArch);
  ASSERT_TRUE(maybe_s_nop_9.succeeded());
  plan.before_items = {InlineAsmItem{{maybe_s_nop_9.value()}}};
  plan.emit_original = true;

  std::string err;
  EXPECT_FALSE(TrampolineBuilder::build(plan, &err).has_value());
  EXPECT_FALSE(err.empty()) << "Builder must explain the mismatch";
}

// arch defaults to rocjitsu::IsaFamily::Invalid; a caller who forgets to set it
// must be rejected loudly rather than silently emitting a wrong-ISA encoding.
TEST(TrampolineBuilder, RejectsUnsetArch) {
  TrampolinePlan plan; // arch left at its rocjitsu::IsaFamily::Invalid default.
  plan.anchor_offset = 0x100;
  plan.original_size = 4;
  plan.trampoline_offset = 0x200;
  plan.return_target = 0x104;
  plan.original_words.assign(1, 0xDEADBEEFu);
  plan.emit_original = true;

  std::string err;
  EXPECT_FALSE(TrampolineBuilder::build(plan, &err).has_value());
  EXPECT_NE(err.find("arch"), std::string::npos)
      << "Diagnostic must identify the unset arch, got: " << err;
}

TEST(TrampolineBuilder, ReturnBranchOverflowFails) {
  // With forward_simm16 = INT16_MAX = 32767 (just in range) and
  // original_size = 4, the return branch needs simm16 = -32770 (one past
  // INT16_MIN). Asymmetric layout — trampoline placed exactly at the forward
  // limit forces the return out of range.
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint64_t kAnchor = 0;
  constexpr uint64_t kTrampoline = 4 + 32767ull * 4;

  TrampolinePlan plan;
  plan.arch = kArch;
  plan.anchor_offset = kAnchor;
  plan.original_size = 4;
  plan.trampoline_offset = kTrampoline;
  plan.return_target = kAnchor + 4;
  plan.original_words.assign(1, 0xDEADBEEFu);
  util::FailureOr<uint32_t> maybe_s_nop_10 = build_s_nop(0, kArch);
  ASSERT_TRUE(maybe_s_nop_10.succeeded());
  plan.before_items = {InlineAsmItem{{maybe_s_nop_10.value()}}};
  plan.emit_original = true;

  std::string err;
  EXPECT_FALSE(TrampolineBuilder::build(plan, &err).has_value());
  EXPECT_FALSE(err.empty());
  EXPECT_NE(err.find("return"), std::string::npos)
      << "Diagnostic must identify the return branch, got: " << err;
}

// Decode each emitted s_branch back through SOPP semantics and confirm it
// lands at the plan-specified target. Pins the negative-immediate path:
// build_s_branch packs a signed int16 into a uint16 field, and a wrong
// sign-extension on decode would not be caught by the byte-equality
// assertions in the earlier tests.
TEST(TrampolineBuilder, EncodedBranchesRoundTripToPlanCoordinates) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint64_t kAnchor = 0x100;
  constexpr uint64_t kTrampoline = 0x200;

  TrampolinePlan plan;
  plan.arch = kArch;
  plan.anchor_offset = kAnchor;
  plan.original_size = 4;
  plan.trampoline_offset = kTrampoline;
  plan.return_target = kAnchor + 4;
  plan.original_words.assign(1, 0xDEADBEEFu);
  util::FailureOr<uint32_t> maybe_s_nop_11 = build_s_nop(0, kArch);
  ASSERT_TRUE(maybe_s_nop_11.succeeded());
  plan.before_items = {InlineAsmItem{{maybe_s_nop_11.value()}}};
  plan.emit_original = true;

  auto bytes = TrampolineBuilder::build(plan);
  ASSERT_TRUE(bytes.has_value());

  // Forward: the anchor word decodes to the trampoline offset.
  const uint32_t fwd_word = word_at(bytes->patched_anchor_bytes, 0);
  EXPECT_EQ(resolve_sopp_target(kAnchor, fwd_word), kTrampoline);

  // Return: the last trampoline word (negative immediate) decodes back to
  // return_target. This is the only assertion in the file that exercises the
  // negative-immediate sign-extension path semantically rather than by byte
  // equality against build_s_branch(-66, ...).value().
  const uint64_t ret_pc = kTrampoline + (bytes->trampoline_words.size() - 1) * sizeof(uint32_t);
  EXPECT_EQ(resolve_sopp_target(ret_pc, bytes->trampoline_words.back()), plan.return_target);
}

// Under the inline-nop smoke body (1 nop + 1-2 original words = 8-12 bytes
// between forward and return branches), the asymmetry forces a layout where
// forward = INT16_MAX implies return = -32770 and vice versa. Positive-limit
// success cases at the builder level are therefore not constructible without
// pathological return_target divergence; the math-level positive-limit cases
// are covered by ComputeSoppBranchSimm16.MaxPositiveSimm16 in
// instruction_builder_test.cpp.

TEST(TrampolineBuilder, ForwardSimm16AtNegativeLimitSucceeds) {
  // Trampoline placed before the anchor so the forward branch goes backward.
  // forward_simm16 = (trampoline - (anchor + 4)) / 4 = INT16_MIN = -32768
  //   → trampoline = anchor + 4 + (-32768)*4
  //   With anchor = 131068, trampoline = 0.
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint64_t kTrampoline = 0;
  constexpr uint64_t kAnchor = 131068;

  TrampolinePlan plan;
  plan.arch = kArch;
  plan.anchor_offset = kAnchor;
  plan.original_size = 4;
  plan.trampoline_offset = kTrampoline;
  plan.return_target = kAnchor + 4;
  plan.original_words.assign(1, 0xDEADBEEFu);
  util::FailureOr<uint32_t> maybe_s_nop_12 = build_s_nop(0, kArch);
  ASSERT_TRUE(maybe_s_nop_12.succeeded());
  plan.before_items = {InlineAsmItem{{maybe_s_nop_12.value()}}};
  plan.emit_original = true;

  auto bytes = TrampolineBuilder::build(plan);
  ASSERT_TRUE(bytes.has_value());
  util::FailureOr<uint32_t> maybe_s_branch_8 =
      build_s_branch(std::numeric_limits<int16_t>::min(), kArch);
  ASSERT_TRUE(maybe_s_branch_8.succeeded());
  EXPECT_EQ(word_at(bytes->patched_anchor_bytes, 0), maybe_s_branch_8.value());
}

TEST(TrampolineBuilder, ReturnSimm16AtNegativeLimitSucceeds) {
  // Trampoline placed far ahead of the anchor so the return branch goes
  // backward at exactly INT16_MIN.
  //   return_branch_pc = trampoline + 4 + original_size
  //   return_simm16    = (return_target - return_branch_pc - 4) / 4 = -32768
  //   With anchor = 0, original_size = 4, return_target = 4:
  //     trampoline + 8 + 4 = 4 + 131072  →  trampoline = 131064
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint64_t kAnchor = 0;
  constexpr uint64_t kTrampoline = 131064;

  TrampolinePlan plan;
  plan.arch = kArch;
  plan.anchor_offset = kAnchor;
  plan.original_size = 4;
  plan.trampoline_offset = kTrampoline;
  plan.return_target = kAnchor + 4;
  plan.original_words.assign(1, 0xDEADBEEFu);
  util::FailureOr<uint32_t> maybe_s_nop_13 = build_s_nop(0, kArch);
  ASSERT_TRUE(maybe_s_nop_13.succeeded());
  plan.before_items = {InlineAsmItem{{maybe_s_nop_13.value()}}};
  plan.emit_original = true;

  auto bytes = TrampolineBuilder::build(plan);
  ASSERT_TRUE(bytes.has_value());
  util::FailureOr<uint32_t> maybe_s_branch_9 =
      build_s_branch(std::numeric_limits<int16_t>::min(), kArch);
  ASSERT_TRUE(maybe_s_branch_9.succeeded());
  EXPECT_EQ(bytes->trampoline_words.back(), maybe_s_branch_9.value());
}

// NOTE: the inline-nop guardrail used to live in TrampolineBuilder and was
// tested here. It has been moved to the orchestrator boundary as
// validate_inline_nop_plan() in instrumentor.h, and the test moved with it
// (see InlineNopGuardrail.* in instrumentor_test.cpp). The builder is now
// generic and accepts any well-formed plan; milestone-scoped restrictions
// are the orchestrator's responsibility.

//==============================================================================
// Probe-call resource planning (plan_probe_call)
//
// Resource selection only: which envelope registers, how many envelope words.
// No layout, no bytes. Exercised here on synthetic RegisterSets.
//==============================================================================

// The only verified convention today; its link pair is s[30:31].
constexpr ProbeAbi kProbeAbi = *derive_probe_abi(ProbeCallingConvention::AmdGpuFuncReturnS30S31);

RegisterSet make_sgpr_set(std::initializer_list<uint16_t> indices) {
  RegisterSet set;
  for (uint16_t i : indices) {
    set.expand(RegisterRef{RegClass::SGPR, i, 1});
  }
  return set;
}

// All allocatable SGPRs marked live, except the listed indices left dead.
RegisterSet all_sgprs_live_except(std::initializer_list<uint16_t> dead) {
  RegisterSet set;
  for (uint16_t i = 0; i < REGISTER_SET_ALLOCATABLE_SGPRS; ++i) {
    set.expand(RegisterRef{RegClass::SGPR, i, 1});
  }
  for (uint16_t i : dead) {
    set.erase(RegisterRef{RegClass::SGPR, i, 1});
  }
  return set;
}

bool has_sgpr(const RegisterSet &set, uint16_t index) {
  return set.contains(RegisterRef{RegClass::SGPR, index, 1});
}

// A live link pair s[30:31] fails closed without an explicit register backup.
TEST(TrampolineBuilderPlan, LiveLinkPairFails) {
  TrampolinePlan plan;
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, make_sgpr_set({30}),
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("s[30:31]"), std::string::npos);
  EXPECT_FALSE(plan.is_probe_call); // plan left unmodified on failure.
}

// No dead even SGPR pair (everything live but the excluded link pair) fails and
// names the target resource.
TEST(TrampolineBuilderPlan, NoDeadTargetPairFails) {
  TrampolinePlan plan;
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, all_sgprs_live_except({30, 31}),
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("target"), std::string::npos);
}

// A target pair is available but nothing else is, so the SCC temp search fails
// and names the SCC resource.
TEST(TrampolineBuilderPlan, NoSccTempFails) {
  TrampolinePlan plan;
  std::string err;
  // s[0:1] is a dead even pair (the target); s30/s31 are the reserved link pair;
  // every other SGPR is live, so no SCC temp remains.
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi,
                                                  all_sgprs_live_except({0, 1, 30, 31}),
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("SCC"), std::string::npos);
}

// Mirror of NoSccTempFails with SCC preservation disabled: no SCC temp is
// needed, so the same register-starved kernel that fails closed above now plans
// successfully and reserves only the link + target pairs. Guards the regression
// where the SCC temp was searched/reserved even when preserve_scc was false.
TEST(TrampolineBuilderPlan, NoSccPreserveSkipsSccTemp) {
  TrampolinePlan plan;
  plan.preserve_scc = false;
  std::string err;
  // Same dead set as NoSccTempFails: only the link pair s[30:31] and the target
  // pair s[0:1] are dead; nothing remains for an SCC temp.
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi,
                                                 all_sgprs_live_except({0, 1, 30, 31}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  EXPECT_TRUE(plan.is_probe_call);
  // builder_clobbers = {link pair} | {target pair} only -- no SCC temp reserved
  EXPECT_TRUE(has_sgpr(plan.builder_clobbers, 30));
  EXPECT_TRUE(has_sgpr(plan.builder_clobbers, 31));
  EXPECT_TRUE(has_sgpr(plan.builder_clobbers, plan.target_pair_base));
  EXPECT_TRUE(has_sgpr(plan.builder_clobbers, plan.target_pair_base + 1));
  EXPECT_EQ(plan.builder_clobbers.size(), 4u);
}

// Envelope temps must not be selected past the kernel's own SGPR allocation. A
// 32-SGPR kernel owns s0..s31; the link pair s[30:31] fits, but with s0..s29 live
// only the link pair remains dead within the allocation. Under the kernel_sgpr_count
// cap the target-pair search fails closed instead of reaching for s32:33 (dead in
// the conservative 102-SGPR scan but absent from this kernel).
TEST(TrampolineBuilderPlan, TempPastKernelAllocationFailsClosed) {
  RegisterSet live;
  for (uint16_t i = 0; i < 30; ++i) {
    live.expand(RegisterRef{RegClass::SGPR, i, 1});
  }

  TrampolinePlan plan;
  plan.kernel_sgpr_count = 32; // kernel owns s0..s31 only.
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, live,
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("target"), std::string::npos);
  EXPECT_FALSE(plan.is_probe_call); // plan left unmodified on failure.
}

// Companion: the same register-starved anchor plans successfully under the default
// (conservative) bound, placing the target pair above the 32-SGPR line -- the exact
// out-of-allocation pick the cap above prevents.
TEST(TrampolineBuilderPlan, TempAboveKernelLineAllowedWithoutCap) {
  RegisterSet live;
  for (uint16_t i = 0; i < 30; ++i) {
    live.expand(RegisterRef{RegClass::SGPR, i, 1});
  }

  TrampolinePlan plan; // default kernel_sgpr_count = REGISTER_SET_ALLOCATABLE_SGPRS.
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, live,
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  EXPECT_GE(plan.target_pair_base, 32u); // absent from a 32-SGPR kernel.
}

// Happy path: dead resources selected, distinct, and reported as builder clobbers.
TEST(TrampolineBuilderPlan, SelectsDeadResourcesAndReportsClobbers) {
  TrampolinePlan plan;
  std::string err;
  // s4 live; everything else dead. Target pair and SCC temp must avoid s4 and the
  // link pair s[30:31].
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err));
  EXPECT_TRUE(plan.is_probe_call);
  EXPECT_EQ(plan.link_pair_base, 30u);

  // Target pair: even-aligned, not live, not the link pair.
  EXPECT_EQ(plan.target_pair_base % 2u, 0u);
  EXPECT_FALSE(has_sgpr(make_sgpr_set({4}), plan.target_pair_base));
  EXPECT_NE(plan.target_pair_base, 30u);

  // SCC temp: not live, not the link pair, outside the target pair.
  EXPECT_NE(plan.scc_temp, 4u);
  EXPECT_NE(plan.scc_temp, 30u);
  EXPECT_NE(plan.scc_temp, 31u);
  EXPECT_NE(plan.scc_temp, plan.target_pair_base);
  EXPECT_NE(plan.scc_temp, plan.target_pair_base + 1);

  // builder_clobbers = {link pair} | {target pair} | {scc temp}.
  EXPECT_TRUE(has_sgpr(plan.builder_clobbers, 30));
  EXPECT_TRUE(has_sgpr(plan.builder_clobbers, 31));
  EXPECT_TRUE(has_sgpr(plan.builder_clobbers, plan.target_pair_base));
  EXPECT_TRUE(has_sgpr(plan.builder_clobbers, plan.target_pair_base + 1));
  EXPECT_TRUE(has_sgpr(plan.builder_clobbers, plan.scc_temp));
}

// The SCC temp lives across the call, so it must avoid the probe body clobbers
// even when those registers are dead at the anchor. The target pair, consumed
// before the call, may overlap them.
TEST(TrampolineBuilderPlan, SccTempAvoidsProbeBodyClobbers) {
  TrampolinePlan plan;
  std::string err;
  // Dead SGPRs are {0,1,2,3,4}: the target pair takes s[0:1], and {2,3} are
  // probe-clobbered. The SCC temp must skip the dead-but-clobbered {2,3} and land
  // on s4, the only dead SGPR that survives the call.
  RegisterSet live = all_sgprs_live_except({0, 1, 2, 3, 4, 30, 31});
  RegisterSet probe_clobbers = make_sgpr_set({2, 3});
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, live, probe_clobbers, &err));
  EXPECT_EQ(plan.target_pair_base, 0u);
  EXPECT_EQ(plan.scc_temp, 4u);
}

// Word count is derived from the chosen envelope: getpc(1) + add/addc with
// literals(4) + swappc(1) = 6, plus SCC save/restore(2) when preserving SCC.
TEST(TrampolineBuilderPlan, PlannedEnvelopeWordCountReflectsEnvelope) {
  TrampolinePlan with_scc;
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(with_scc, kProbeAbi, make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err));
  EXPECT_TRUE(with_scc.preserve_scc);
  EXPECT_EQ(with_scc.planned_envelope_word_count, 8u);

  TrampolinePlan no_scc;
  no_scc.preserve_scc = false;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(no_scc, kProbeAbi, make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err));
  EXPECT_EQ(no_scc.planned_envelope_word_count, 6u);
}

// An ABI that never came out of derive_probe_abi() names no link pair worth
// trusting, so planning fails closed. Both disqualifiers are exercised: the
// planner must consult the whole predicate, not just the convention.
TEST(TrampolineBuilderPlan, DefaultConstructedAbiFails) {
  TrampolinePlan plan;
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, ProbeAbi{},
                                                  /*live_at_anchor=*/{}, /*probe_body_clobbers=*/{},
                                                  &err));
  EXPECT_NE(err.find("probe ABI"), std::string::npos);
  EXPECT_FALSE(plan.is_probe_call);
}

TEST(TrampolineBuilderPlan, OddLinkPairBaseFails) {
  TrampolinePlan plan;
  std::string err;
  const ProbeAbi odd{.cc = ProbeCallingConvention::AmdGpuFuncReturnS30S31, .link_pair_base = 31};
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, odd, /*live_at_anchor=*/{},
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("probe ABI"), std::string::npos);
  EXPECT_FALSE(plan.is_probe_call);
}

// Well-formed in isolation -- recognized convention, even pair -- but not the
// pair that convention names, so the call would return through a register the
// body never reads.
TEST(TrampolineBuilderPlan, LinkPairBaseTheConventionDoesNotChooseFails) {
  TrampolinePlan plan;
  std::string err;
  const ProbeAbi wrong{.cc = ProbeCallingConvention::AmdGpuFuncReturnS30S31, .link_pair_base = 40};
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, wrong, /*live_at_anchor=*/{},
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("probe ABI"), std::string::npos);
  EXPECT_FALSE(plan.is_probe_call);
}

// The ABI for a call passing @p n argument dwords.
ProbeAbi arg_abi(uint8_t n) {
  return *derive_probe_abi(ProbeCallingConvention::AmdGpuFuncReturnS30S31, n);
}

RegisterSet make_vgpr_set(std::initializer_list<uint16_t> indices) {
  RegisterSet set;
  for (uint16_t i : indices) {
    set.expand(RegisterRef{RegClass::VGPR, i, 1});
  }
  return set;
}

TEST(TrampolineBuilderPlan, GuestArgumentsCaptureBeforeArgumentDestinations) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Rdna4;
  plan.kernel_vgpr_count = 8;
  plan.probe_args = {probe_arg_imm(99), probe_arg_vgpr(0)};
  std::string error;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(2), {}, {}, &error)) << error;
  EXPECT_EQ(plan.argument_moves, (std::vector<ProbeArgumentMove>{{1, 0}}));
  EXPECT_FALSE(plan.argument_copy_temp);
}

TEST(TrampolineBuilderPlan, GuestArgumentCyclesUseAnOwnedDeadTemporary) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Rdna4;
  plan.kernel_vgpr_count = 8;
  plan.probe_args = {probe_arg_vgpr(1), probe_arg_vgpr(0)};
  std::string error;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(2), make_vgpr_set({2}), {}, &error))
      << error;
  ASSERT_EQ(plan.argument_copy_temp, 3u);
  std::array<uint32_t, 8> registers{10, 20, 30, 40};
  for (const ProbeArgumentMove &move : plan.argument_moves) {
    registers[move.destination] = registers[move.source];
  }
  EXPECT_EQ(registers[0], 20u);
  EXPECT_EQ(registers[1], 10u);
  EXPECT_EQ(registers[2], 30u);
}

TEST(TrampolineBuilderPlan, GuestArgumentCycleWithoutTemporaryFails) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Rdna4;
  plan.kernel_vgpr_count = 2;
  plan.probe_args = {probe_arg_vgpr(1), probe_arg_vgpr(0)};
  std::string error;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, arg_abi(2), {}, {}, &error));
  EXPECT_NE(error.find("copy cycle"), std::string::npos);
  EXPECT_FALSE(plan.is_probe_call);
}

TEST(TrampolineBuilderPlan, GuestArgumentOutsideAllocationFails) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Rdna4;
  plan.kernel_vgpr_count = 4;
  plan.probe_args = {probe_arg_vgpr(4)};
  std::string error;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), {}, {}, &error));
  EXPECT_NE(error.find("allocation"), std::string::npos);
}

// Each argument costs a v_mov_b32 plus its literal word, and passing any
// argument at all opens the full-mask window (three EXEC toggles) so the writes
// define every lane. Both components are in the count the orchestrator sizes the
// trampoline from and the emit-time drift guard checks against.
TEST(TrampolineBuilderPlan, ArgumentsAddTwoWordsEachPlusTheFullMaskWindow) {
  TrampolinePlan none;
  none.arch = rocjitsu::IsaFamily::Cdna2;
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(none, arg_abi(0), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;

  TrampolinePlan three;
  three.arch = rocjitsu::IsaFamily::Cdna2;
  three.probe_args = {probe_arg_imm(1), probe_arg_imm(2), probe_arg_imm(3)};
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(three, arg_abi(3), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  constexpr uint32_t kArgWords = 3 * 2;
  constexpr uint32_t kExecToggles = 3;
  constexpr uint32_t kExecSaveRestore = 2; // the EXEC temp's s_mov pair
  EXPECT_EQ(three.planned_envelope_word_count,
            none.planned_envelope_word_count + kArgWords + kExecToggles + kExecSaveRestore);
}

// An EXEC-sourced argument reads a register rather than a literal, so its
// v_mov_b32 has no trailing word and the argument costs one word, not two.
TEST(TrampolineBuilderPlan, AnchorExecArgumentsCostOneWordEach) {
  TrampolinePlan immediates;
  immediates.arch = rocjitsu::IsaFamily::Cdna2;
  immediates.probe_args = {probe_arg_imm(1), probe_arg_imm(2)};
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(immediates, arg_abi(2), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;

  TrampolinePlan mask;
  mask.arch = rocjitsu::IsaFamily::Cdna2;
  mask.probe_args = {{ProbeArgSource::AnchorExecLo, 0}, {ProbeArgSource::AnchorExecHi, 0}};
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(mask, arg_abi(2), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  // Same window, same register reservations; only the two literal words differ.
  EXPECT_EQ(mask.planned_envelope_word_count, immediates.planned_envelope_word_count - 2);
}

// A log-buffer argument reads the entry-storage pair, so like an EXEC-sourced
// one its v_mov_b32 carries no literal and costs a single word.
TEST(TrampolineBuilderPlan, LogBufferArgumentsCostOneWordEach) {
  TrampolinePlan immediates;
  immediates.arch = rocjitsu::IsaFamily::Cdna2;
  immediates.probe_args = {probe_arg_imm(1), probe_arg_imm(2)};
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(immediates, arg_abi(2), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;

  TrampolinePlan pointer;
  pointer.arch = rocjitsu::IsaFamily::Cdna2;
  pointer.entry_storage_base = 10;
  pointer.probe_args = {{ProbeArgSource::LogBufferPtrLo, 0}, {ProbeArgSource::LogBufferPtrHi, 0}};
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(pointer, arg_abi(2), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  EXPECT_EQ(pointer.planned_envelope_word_count, immediates.planned_envelope_word_count - 2);
}

// The pair carries a value produced once at kernel entry and read at arbitrary
// later sites, so nothing in the envelope may land on it. Liveness cannot say
// so: the prologue's write lives in the cave, which leaves the pair reading dead
// at every anchor. With only s4 live the target pair would otherwise be s[0:1],
// which is what makes this observable rather than accidental.
TEST(TrampolineBuilderPlan, EnvelopeTempsAvoidTheEntryStoragePair) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Cdna2;
  plan.entry_storage_base = 0;
  plan.preserve_exec = true;
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(0), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;

  const RegisterRef storage{RegClass::SGPR, 0, 2};
  EXPECT_NE(plan.target_pair_base, 0u);
  EXPECT_FALSE(plan.builder_clobbers.contains(storage));
  EXPECT_NE(plan.scc_temp, 0u);
  EXPECT_NE(plan.scc_temp, 1u);
  for (const SpecialStateSlot &s : plan.special_state_saves) {
    EXPECT_NE(s.temp_base, 0u);
    EXPECT_NE(s.temp_base, 1u);
  }
}

// Keeping the envelope off the pair is not enough: the probe body runs with the
// pointer still in it. A body that writes the pair destroys the value for every
// site after this one, and nothing brackets it, so the site is rejected.
TEST(TrampolineBuilderPlan, ProbeBodyClobberingEntryStorageFails) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Cdna2;
  plan.entry_storage_base = 10;
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, arg_abi(0), make_sgpr_set({4}),
                                                  make_sgpr_set({11}), &err));
  EXPECT_NE(err.find("entry-storage pair"), std::string::npos) << err;
  EXPECT_FALSE(plan.is_probe_call);
}

// Both lanes must sit inside the range the temps are drawn from; a pair at
// or past the bound is one the exclusion cannot keep the envelope away from.
TEST(TrampolineBuilderPlan, EntryStoragePairPastTheKernelAllocationFails) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Cdna2;
  plan.kernel_sgpr_count = 16;
  plan.entry_storage_base = 15;
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, arg_abi(0), make_sgpr_set({4}),
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("entry-storage pair"), std::string::npos) << err;
  EXPECT_FALSE(plan.is_probe_call);
}

// A 32-SGPR kernel with s0..s17 live and the entry-storage pair at s[18:19],
// passing the pointer with SCC, EXEC and VCC preserved. The target pair, SCC
// temp and EXEC save take s[20:21], s22 and s[24:25], so the VCC save is next in
// line at s[26:27].
TrampolinePlan entry_storage_crowded_plan(rocjitsu::IsaFamily arch) {
  TrampolinePlan plan;
  plan.arch = arch;
  plan.kernel_sgpr_count = 32;
  plan.entry_storage_base = 18;
  plan.probe_args = {{ProbeArgSource::LogBufferPtrLo, 0}};
  plan.preserve_scc = true;
  plan.preserve_exec = true;
  plan.preserve_vcc = true;
  return plan;
}

RegisterSet sgprs_below(uint16_t count) {
  RegisterSet live;
  for (uint16_t i = 0; i < count; ++i) {
    live.expand(RegisterRef{RegClass::SGPR, i, 1});
  }
  return live;
}

// On CDNA s[26:27] holds FLAT_SCRATCH, so the VCC save has no room left.
TEST(TrampolineBuilderPlan, EnvelopeTempsStayBelowTheCdnaSpecialRegisterTail) {
  TrampolinePlan plan = entry_storage_crowded_plan(rocjitsu::IsaFamily::Cdna4);
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), sgprs_below(18),
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("VCC preservation temp"), std::string::npos) << err;
  EXPECT_FALSE(plan.is_probe_call);
}

// RDNA keeps VCC outside the SGPR file, so the same site saves VCC in s[26:27].
TEST(TrampolineBuilderPlan, RdnaEnvelopeTempsUseTheWholeAllocation) {
  TrampolinePlan plan = entry_storage_crowded_plan(rocjitsu::IsaFamily::Rdna4);
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), sgprs_below(18),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  util::FailureOr<uint16_t> maybe_scalar_operand_vcc_lo = scalar_operand_vcc_lo(plan.arch);
  ASSERT_TRUE(maybe_scalar_operand_vcc_lo.succeeded());
  const uint16_t vcc_lo = maybe_scalar_operand_vcc_lo.value();
  const auto saved =
      std::ranges::find_if(plan.special_state_saves,
                           [&](const SpecialStateSlot &slot) { return slot.operand == vcc_lo; });
  ASSERT_NE(saved, plan.special_state_saves.end());
  EXPECT_EQ(saved->temp_base, 26u);
}

// A kernel with no entry prologue has no pair to read, so the argument names a
// value the framework cannot produce at this site.
TEST(TrampolineBuilderPlan, LogBufferArgumentWithoutEntryStorageFails) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Cdna2;
  plan.probe_args = {{ProbeArgSource::LogBufferPtrLo, 0}};
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), make_sgpr_set({4}),
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("no entry-storage pair"), std::string::npos) << err;
  EXPECT_FALSE(plan.is_probe_call);
}

// A full-exec site opens the full-mask window even with nothing to spill and no
// arguments, since the probe itself runs inside it. Two toggles rather than
// three: the widen, and the re-widen guarding the (here empty) epilogue against
// a probe that narrowed EXEC. The anchor-mask restore before the call is what
// disappears.
TEST(TrampolineBuilderPlan, FullExecOpensTheWindowAndCostsTwoToggles) {
  TrampolinePlan masked;
  masked.arch = rocjitsu::IsaFamily::Cdna2;
  masked.preserve_exec = false;
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(masked, arg_abi(0), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;

  TrampolinePlan full;
  full.arch = rocjitsu::IsaFamily::Cdna2;
  full.preserve_exec = false;
  full.force_full_exec = true;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(full, arg_abi(0), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;

  util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo = scalar_operand_exec_lo(full.arch);
  ASSERT_TRUE(maybe_scalar_operand_exec_lo.succeeded());
  const uint16_t exec_lo = maybe_scalar_operand_exec_lo.value();
  EXPECT_TRUE(std::ranges::any_of(full.special_state_saves,
                                  [&](const SpecialStateSlot &s) { return s.operand == exec_lo; }));
  constexpr uint32_t kExecToggles = 2;
  constexpr uint32_t kExecSaveRestore = 2; // the EXEC temp's s_mov pair
  EXPECT_EQ(full.planned_envelope_word_count,
            masked.planned_envelope_word_count + kExecToggles + kExecSaveRestore);
}

// A site that already opened the window for its spills or arguments saves the
// one toggle the anchor-mask restore cost.
TEST(TrampolineBuilderPlan, FullExecDropsOneToggleFromAnArgumentSite) {
  TrampolinePlan masked;
  masked.arch = rocjitsu::IsaFamily::Cdna2;
  masked.probe_args = {probe_arg_imm(1)};
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(masked, arg_abi(1), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;

  TrampolinePlan full;
  full.arch = rocjitsu::IsaFamily::Cdna2;
  full.probe_args = {probe_arg_imm(1)};
  full.force_full_exec = true;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(full, arg_abi(1), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  EXPECT_EQ(full.planned_envelope_word_count, masked.planned_envelope_word_count - 1);
}

// The envelope writes the argument VGPRs, so they are builder clobbers and the
// orchestrator's spill set picks them up when they are live.
TEST(TrampolineBuilderPlan, ArgumentVgprsAreBuilderClobbers) {
  TrampolinePlan plan;
  // An argument-passing plan reserves the EXEC temp, which resolves a per-arch
  // operand code, so unlike a bare no-argument plan it is not arch-agnostic.
  plan.arch = rocjitsu::IsaFamily::Cdna2;
  plan.probe_args = {probe_arg_imm(7), probe_arg_imm(8)};
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(2), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  EXPECT_EQ(plan.arg_vgpr_base, 0u);
  EXPECT_TRUE(plan.builder_clobbers.contains(RegisterRef{RegClass::VGPR, 0, 2}));
  EXPECT_FALSE(plan.builder_clobbers.contains(RegisterRef{RegClass::VGPR, 2, 1}));
}

// Passing arguments opens the full-mask window so every lane's copy is defined,
// which needs the EXEC temp to restore the anchor mask from. Reserved whether or
// not the site spills: a probe reading an argument through an EXEC-independent
// op would otherwise see the guest's value in the inactive lanes.
TEST(TrampolineBuilderPlan, PassingArgumentsReservesTheExecSave) {
  auto exec_saved = [](const TrampolinePlan &plan) {
    util::FailureOr<uint16_t> exec = scalar_operand_exec_lo(plan.arch);
    if (exec.failed()) {
      return false;
    }
    for (const SpecialStateSlot &s : plan.special_state_saves) {
      if (s.operand == exec.value()) {
        return true;
      }
    }
    return false;
  };

  std::string err;
  TrampolinePlan no_args;
  no_args.arch = rocjitsu::IsaFamily::Cdna2;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(no_args, arg_abi(0), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  EXPECT_FALSE(exec_saved(no_args)) << "a no-argument, no-spill site needs no EXEC temp";

  // Nothing live, nothing the probe clobbers -- the site still opens the window.
  TrampolinePlan dead_arg;
  dead_arg.arch = rocjitsu::IsaFamily::Cdna2;
  dead_arg.probe_args = {probe_arg_imm(1)};
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(dead_arg, arg_abi(1), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  EXPECT_TRUE(exec_saved(dead_arg));

  TrampolinePlan live_arg;
  live_arg.arch = rocjitsu::IsaFamily::Cdna2;
  live_arg.probe_args = {probe_arg_imm(1)};
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(live_arg, arg_abi(1), make_vgpr_set({0}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  EXPECT_TRUE(exec_saved(live_arg));
}

// The orchestrator derives the values and the count from one request, so a
// disagreement means a direct caller built the two independently.
TEST(TrampolineBuilderPlan, ArgumentCountDisagreeingWithTheAbiFails) {
  TrampolinePlan plan;
  plan.probe_args = {probe_arg_imm(1), probe_arg_imm(2)};
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), /*live_at_anchor=*/{},
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("ABI declares"), std::string::npos) << err;
  EXPECT_FALSE(plan.is_probe_call);

  // And the other direction: values missing for a declared argument.
  TrampolinePlan fewer;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(fewer, arg_abi(1), /*live_at_anchor=*/{},
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_FALSE(fewer.is_probe_call);
}

// A source outside the declared set would be counted as one word here and
// emitted as the EXEC high dword there, so the plan and the envelope would agree
// on a call neither was asked for. Rejected instead of decoded by fallthrough.
TEST(TrampolineBuilderPlan, UndeclaredArgumentSourceFails) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Cdna2;
  plan.probe_args = {{static_cast<ProbeArgSource>(99), 0}};
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), make_sgpr_set({4}),
                                                  /*probe_body_clobbers=*/{}, &err));
  EXPECT_NE(err.find("not a declared ProbeArgSource"), std::string::npos) << err;
  EXPECT_FALSE(plan.is_probe_call);
}

//==============================================================================
// Probe-call emission (emit_probe_call)
//
// Plans, then lowers, a probe call and checks the emitted trampoline words:
// the target-address materialization, the call through the cc-derived link
// pair, the single relocated original, and the return branch.
//==============================================================================

// SOP1 field decoders (matching pack_sop1 in instruction_builder.h).
uint16_t decode_sop1_op(uint32_t word) { return static_cast<uint16_t>((word >> 8) & 0xFFu); }
uint16_t decode_sop1_sdst(uint32_t word) { return static_cast<uint16_t>((word >> 16) & 0x7Fu); }
uint16_t decode_sop1_ssrc0(uint32_t word) { return static_cast<uint16_t>(word & 0xFFu); }

// A valid probe-call plan over a gfx90a/CDNA2 layout. Resources are planned with
// only s4 live so the envelope picks low, dead SGPRs.
TrampolinePlan make_probe_plan(rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna2,
                               bool preserve_m0 = false) {
  TrampolinePlan plan;
  plan.arch = arch;
  plan.preserve_m0 = preserve_m0;
  plan.anchor_offset = 0x1000;
  plan.original_size = 4;
  plan.original_words.assign(1, 0xDEADBEEFu);
  plan.trampoline_offset = 0x2000;
  plan.return_target = plan.anchor_offset + plan.original_size;
  plan.probe_target_offset = 0x3000;
  std::string err;
  EXPECT_TRUE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  return plan;
}

TEST(TrampolineBuilderEmit, AnchorSgprReadsTheGuestScalarWithoutEntryStorage) {
  TrampolinePlan plan = make_probe_plan(rocjitsu::IsaFamily::Cdna5);
  plan.probe_args = {probe_arg_sgpr(4)};
  std::string diagnostic;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), {}, {}, &diagnostic))
      << diagnostic;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &diagnostic);
  ASSERT_TRUE(bytes.has_value()) << diagnostic;
  const auto move = build_v_mov_b32_src(0, 4, plan.arch);
  ASSERT_TRUE(move.succeeded());
  EXPECT_EQ(std::ranges::count(bytes->trampoline_words, move.value()), 1);
  EXPECT_TRUE(plan.entry_register_captures.empty());

  plan.entry_storage_base = 4;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), {}, {}, &diagnostic));
  plan.entry_storage_base.reset();
  plan.probe_args = {probe_arg_sgpr(127)};
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), {}, {}, &diagnostic));
  EXPECT_NE(diagnostic.find("ordinary SGPR allocation"), std::string::npos);
}

TEST(TrampolineBuilderEmit, RejectsAnchorSgprsOverwrittenBeforeArgumentCapture) {
  TrampolinePlan plan = make_probe_plan(rocjitsu::IsaFamily::Cdna5);
  plan.probe_args = {probe_arg_sgpr(12)};
  plan.entry_storage_base = 20;
  plan.entry_register_captures = {{.source_index = 0, .sgpr = 22, .source_class = RegClass::VGPR}};
  plan.register_saves = {{.cls = RegClass::SGPR, .source = 30, .destination = 40}};
  std::string diagnostic;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), {}, {}, &diagnostic))
      << diagnostic;
  ASSERT_EQ(plan.special_state_saves.size(), 1u);
  const SpecialStateSlot &exec = plan.special_state_saves.front();
  ASSERT_EQ(exec.width, 2u);

  // The link register is still a guest value when arguments are copied.
  plan.probe_args = {probe_arg_sgpr(30)};
  ASSERT_TRUE(TrampolineBuilder::emit_probe_call(plan, &diagnostic).has_value()) << diagnostic;
  const std::array<uint16_t, 6> overwritten = {
      exec.temp_base, static_cast<uint16_t>(exec.temp_base + 1), 20, 21, 22, 40};
  for (const uint16_t source : overwritten) {
    SCOPED_TRACE(source);
    plan.probe_args = {probe_arg_sgpr(source)};
    EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan, &diagnostic).has_value());
    EXPECT_NE(diagnostic.find("anchor SGPR overwritten before argument capture"),
              std::string::npos);
  }
  plan.probe_args = {probe_arg_sgpr(127)};
  EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan, &diagnostic).has_value());
  EXPECT_NE(diagnostic.find("invalid anchor SGPR"), std::string::npos);
}

TEST(TrampolineBuilderEmit, OmittedOriginalProbePreservesReplacementAfterRestoredEnvelope) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  const util::FailureOr<uint32_t> move = build_s_mov_b32(8, 128, kArch);
  ASSERT_TRUE(move.succeeded());
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(end.succeeded());
  const util::FailureOr<uint32_t> nop = build_s_nop(3, kArch);
  ASSERT_TRUE(nop.succeeded());
  const util::FailureOr<uint32_t> branch_opcode = build_s_branch(0, kArch);
  ASSERT_TRUE(branch_opcode.succeeded());
  const std::vector<std::vector<uint32_t>> originals = {
      {0xbe800080u}, {0xbe8000ffu, 0x12345678u}, {0xee068002u, 0x00800000u, 0}};
  for (const std::vector<uint32_t> &original : originals) {
    for (const bool terminal : {false, true}) {
      for (const bool after_original : {false, true}) {
        SCOPED_TRACE(original.size());
        SCOPED_TRACE(terminal);
        SCOPED_TRACE(after_original);
        TrampolinePlan plan = make_probe_plan(kArch);
        plan.original_size = static_cast<uint32_t>(original.size() * sizeof(uint32_t));
        plan.original_words = original;
        plan.return_target = plan.anchor_offset + plan.original_size;
        plan.emit_original = false;
        plan.probe_after_original = after_original;
        plan.returns_to_kernel = !terminal;
        const std::vector<uint32_t> replacement = {move.value(),
                                                   terminal ? end.value() : nop.value()};
        plan.after_items = {InlineAsmItem{.words = replacement}};
        TrampolinePlan envelope = plan;
        envelope.after_items.clear();
        envelope.returns_to_kernel = false;
        std::string error;
        const std::optional<TrampolineBytes> envelope_bytes =
            TrampolineBuilder::emit_probe_call(envelope, &error);
        ASSERT_TRUE(envelope_bytes) << error;
        const std::optional<TrampolineBytes> bytes =
            TrampolineBuilder::emit_probe_call(plan, &error);
        ASSERT_TRUE(bytes) << error;
        const std::vector<uint32_t> &envelope_words = envelope_bytes->trampoline_words;
        const std::vector<uint32_t> &words = bytes->trampoline_words;
        ASSERT_EQ(words.size(), envelope_words.size() + replacement.size() + (terminal ? 0 : 1));
        EXPECT_TRUE(std::equal(envelope_words.begin(), envelope_words.end(), words.begin()));
        const util::FailureOr<uint32_t> call =
            build_s_swappc_b64(plan.link_pair_base, plan.target_pair_base, kArch);
        ASSERT_TRUE(call.succeeded());
        EXPECT_NE(std::ranges::find(envelope_words, call.value()), envelope_words.end());
        EXPECT_TRUE(std::equal(replacement.begin(), replacement.end(),
                               words.begin() + envelope_words.size()));
        const uint32_t envelope_size =
            static_cast<uint32_t>(envelope_words.size() * sizeof(uint32_t));
        EXPECT_EQ(bytes->original_byte_offset, envelope_size);
        EXPECT_EQ(bytes->call_envelope_byte_offset, 0u);
        EXPECT_EQ(bytes->call_envelope_byte_size, envelope_size);
        EXPECT_EQ(envelope_bytes->call_envelope_byte_offset, 0u);
        EXPECT_EQ(envelope_bytes->call_envelope_byte_size, envelope_size);
        EXPECT_EQ(bytes->patched_anchor_bytes.size(), plan.original_size);
        EXPECT_EQ(std::search(words.begin(), words.end(), original.begin(), original.end()),
                  words.end());
        if (terminal) {
          EXPECT_EQ(words.back(), end.value());
        } else {
          const uint64_t return_pc = plan.trampoline_offset + (words.size() - 1) * sizeof(uint32_t);
          EXPECT_EQ(words.back() & 0xffff0000u, branch_opcode.value());
          EXPECT_EQ(resolve_sopp_target(return_pc, words.back()), plan.return_target);
        }
      }
    }
  }
}

// Emission screens the sources too rather than trusting that planning did: the
// two entry points are separately callable, so a plan can reach the emitter
// without this builder having produced it.
TEST(TrampolineBuilderEmit, UndeclaredArgumentSourceFails) {
  TrampolinePlan plan = make_probe_plan();
  plan.probe_args = {{ProbeArgSource::AnchorExecLo, 0}};
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;

  plan.probe_args[0].source = static_cast<ProbeArgSource>(99);
  EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan, &err).has_value());
  EXPECT_NE(err.find("not a declared ProbeArgSource"), std::string::npos) << err;
}

TEST(TrampolineBuilderEmit, ProbeCallRejectsUnsupportedSpillBuildersWithoutOutput) {
  for (const auto cls : {RegClass::VGPR, RegClass::SGPR, RegClass::ACC_VGPR}) {
    TrampolinePlan plan;
    plan.is_probe_call = true;
    plan.arch = rocjitsu::IsaFamily::Cdna2;
    if (cls == RegClass::VGPR) {
      plan.vgpr_spills.push_back({cls, 0, 0});
    } else if (cls == RegClass::SGPR) {
      plan.sgpr_spills.push_back({cls, 0, 0});
    } else {
      plan.acc_spills.push_back({cls, 0, 0});
    }
    std::string error;
    {
      const auto bytes = TrampolineBuilder::emit_probe_call(plan, &error);
      EXPECT_FALSE(bytes.has_value());
    }
    EXPECT_EQ(error, cls == RegClass::SGPR ? "probe-call emission: spill bracket: Unimplemented "
                                             "instruction: v_writelane_b32 for target architecture"
                                           : "probe-call emission: spill bracket: Unimplemented "
                                             "instruction: scratch_store for target architecture");
  }

  // A valid VGPR store is already in the local bracket when the AccVGPR store
  // rejects RDNA4. None of that partial bracket may escape as trampoline bytes.
  TrampolinePlan plan;
  plan.is_probe_call = true;
  plan.arch = rocjitsu::IsaFamily::Rdna4;
  plan.vgpr_spills.push_back({RegClass::VGPR, 0, 0});
  plan.acc_spills.push_back({RegClass::ACC_VGPR, 0, 4});
  std::string error;
  {
    const auto bytes = TrampolineBuilder::emit_probe_call(plan, &error);
    EXPECT_FALSE(bytes.has_value());
  }
  EXPECT_EQ(error, "probe-call emission: spill bracket: Unimplemented instruction: scratch_store "
                   "of an AccVGPR on an arch without them");
}

TEST(TrampolineBuilderEmit, ProbeCallRejectsUnsupportedBoundaryDrainWithoutOutput) {
  TrampolinePlan plan;
  plan.is_probe_call = true;
  plan.arch = rocjitsu::IsaFamily::Invalid;
  std::string error;
  {
    const auto bytes = TrampolineBuilder::emit_probe_call(plan, &error);
    EXPECT_FALSE(bytes.has_value());
  }
  EXPECT_EQ(error, "probe-call emission: boundary drain: Unimplemented instruction: all-loads wait "
                   "for target architecture");
}

// A separately constructed plan can name the literal source code instead of
// an SGPR. The failed vector builder must stop emission without returning bytes.
TEST(TrampolineBuilderEmit, LiteralArgumentSourceFailurePropagates) {
  for (const ProbeArgSource source :
       {ProbeArgSource::LogBufferPtrLo, ProbeArgSource::LogBufferPtrHi}) {
    SCOPED_TRACE(static_cast<int>(source));
    TrampolinePlan plan = make_probe_plan();
    plan.entry_storage_base = 20;
    plan.probe_args = {{source, 0}};
    std::string err;
    ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), make_sgpr_set({4}),
                                                   /*probe_body_clobbers=*/{}, &err))
        << err;
    const bool high = source == ProbeArgSource::LogBufferPtrHi;
    plan.entry_storage_base = kVectorSrcLiteral - (high ? 1 : 0);
    EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan, &err).has_value());
    const std::string source_name = high ? "LogBufferPtrHi" : "LogBufferPtrLo";
    EXPECT_EQ(err, "probe-call emission: argument 0 (" + source_name +
                       "): v_mov_b32 from a literal needs build_v_mov_b32_imm");
    EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan).has_value());
  }
}

TEST(TrampolineBuilderEmit, EntrySnapshotArgumentSourceFailurePropagates) {
  for (const ProbeArgSource source :
       {ProbeArgSource::EntrySgpr, ProbeArgSource::EntryVgprLane0, ProbeArgSource::EntryTtmp}) {
    SCOPED_TRACE(static_cast<int>(source));
    TrampolinePlan plan =
        make_probe_plan(source == ProbeArgSource::EntryTtmp ? rocjitsu::IsaFamily::Cdna5
                                                            : rocjitsu::IsaFamily::Cdna2);
    plan.entry_storage_base = 20;
    plan.entry_register_captures = {
        {.source_index = 0,
         .sgpr = 22,
         .source_class = source == ProbeArgSource::EntrySgpr   ? RegClass::SGPR
                         : source == ProbeArgSource::EntryTtmp ? RegClass::TTMP
                                                               : RegClass::VGPR}};
    plan.probe_args = {{source, 0}};
    std::string error;
    ASSERT_TRUE(
        TrampolineBuilder::plan_probe_call(plan, arg_abi(1), make_sgpr_set({4}), {}, &error))
        << error;
    plan.entry_register_captures.front().sgpr = kVectorSrcLiteral;
    EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan, &error).has_value());
    const std::string source_name = source == ProbeArgSource::EntrySgpr   ? "EntrySgpr"
                                    : source == ProbeArgSource::EntryTtmp ? "EntryTtmp"
                                                                          : "EntryVgprLane0";
    EXPECT_EQ(error, "probe-call emission: argument 0 (" + source_name +
                         "): v_mov_b32 from a literal needs build_v_mov_b32_imm");
    EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan).has_value());
  }
}

TEST(TrampolineBuilderPlan, RejectsInvalidAndDuplicateEntryTtmpCaptures) {
  for (const std::vector<EntryRegisterCapture> &captures :
       {std::vector<EntryRegisterCapture>{{16, 22, RegClass::TTMP}},
        std::vector<EntryRegisterCapture>{{9, 22, RegClass::TTMP}, {9, 23, RegClass::TTMP}}}) {
    TrampolinePlan plan = make_probe_plan(rocjitsu::IsaFamily::Cdna5);
    plan.entry_storage_base = 20;
    plan.entry_register_captures = captures;
    plan.probe_args = {{.source = ProbeArgSource::EntryTtmp, .register_index = 9}};
    std::string error;
    EXPECT_FALSE(
        TrampolineBuilder::plan_probe_call(plan, arg_abi(1), make_sgpr_set({4}), {}, &error));
    EXPECT_EQ(error, "entry register capture is outside the framework-owned register run");
  }
}

TEST(TrampolineBuilderPlan, RejectsEntryTtmpCapturesWithoutUnprivilegedReads) {
  for (const rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
        rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
        rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    SCOPED_TRACE(static_cast<int>(arch));
    TrampolinePlan plan = make_probe_plan(arch);
    plan.entry_storage_base = 20;
    plan.entry_register_captures = {
        {.source_index = 9, .sgpr = 22, .source_class = RegClass::TTMP}};
    plan.probe_args = {{.source = ProbeArgSource::EntryTtmp, .register_index = 9}};
    std::string error;
    EXPECT_FALSE(
        TrampolineBuilder::plan_probe_call(plan, arg_abi(1), make_sgpr_set({4}), {}, &error));
    EXPECT_NE(error.find("unprivileged TTMP reads"), std::string::npos) << error;
  }
}

TEST(TrampolineBuilderPlan, EntryTtmpCapturesSupportUserReadableTargets) {
  for (const rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<int>(arch));
    TrampolinePlan plan = make_probe_plan(arch);
    plan.entry_storage_base = 20;
    plan.entry_register_captures = {
        {.source_index = 15, .sgpr = 22, .source_class = RegClass::TTMP}};
    plan.probe_args = {{.source = ProbeArgSource::EntryTtmp, .register_index = 15}};
    std::string error;
    ASSERT_TRUE(
        TrampolineBuilder::plan_probe_call(plan, arg_abi(1), make_sgpr_set({4}), {}, &error))
        << error;
    EXPECT_TRUE(TrampolineBuilder::emit_probe_call(plan, &error).has_value()) << error;
  }
}

// The envelope materializes the target address with getpc + add + addc.
TEST(TrampolineBuilderEmit, ContainsTargetMaterialization) {
  const TrampolinePlan plan = make_probe_plan();
  std::string err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  const std::vector<uint32_t> &w = bytes->trampoline_words;
  // A boundary load drain opens the envelope, then preserve_scc default:
  // [drain, cselect, getpc, add (2 words), addc (2 words), swappc, drain, cmp_lg,
  // original, branch].
  const util::FailureOr<std::vector<uint32_t>> maybe_wait_all_loads_complete =
      build_wait_all_loads_complete(plan.arch);
  ASSERT_TRUE(maybe_wait_all_loads_complete.succeeded());
  const size_t d = maybe_wait_all_loads_complete.value().size();
  util::FailureOr<uint32_t> maybe_s_getpc_b64 = build_s_getpc_b64(plan.target_pair_base, plan.arch);
  ASSERT_TRUE(maybe_s_getpc_b64.succeeded());
  EXPECT_EQ(w[d + 1], maybe_s_getpc_b64.value());
  util::FailureOr<uint32_t> maybe_s_add_u32 =
      build_s_add_u32(plan.target_pair_base, plan.target_pair_base, 0xFF, plan.arch);
  ASSERT_TRUE(maybe_s_add_u32.succeeded());
  EXPECT_EQ(w[d + 2], maybe_s_add_u32.value());
  util::FailureOr<uint32_t> maybe_s_addc_u32 =
      build_s_addc_u32(plan.target_pair_base + 1, plan.target_pair_base + 1, 0xFF, plan.arch);
  ASSERT_TRUE(maybe_s_addc_u32.succeeded());
  EXPECT_EQ(w[d + 4], maybe_s_addc_u32.value());
}

// The envelope calls the probe via s_swappc_b64 through the cc-derived link pair,
// from the chosen target pair.
TEST(TrampolineBuilderEmit, SwappcUsesCcLinkPairAndTargetPair) {
  const TrampolinePlan plan = make_probe_plan();
  std::string err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  // The swappc precedes the post-return drain and SCC restore, which precede the
  // relocated original. A boundary drain opens the envelope, shifting swappc by d.
  const std::vector<uint32_t> &w = bytes->trampoline_words;
  const util::FailureOr<std::vector<uint32_t>> maybe_wait_all_loads_complete =
      build_wait_all_loads_complete(plan.arch);
  ASSERT_TRUE(maybe_wait_all_loads_complete.succeeded());
  const size_t d = maybe_wait_all_loads_complete.value().size();
  const uint32_t swappc = w[d + 6];
  util::FailureOr<uint32_t> maybe_sop1_op_swappc_b64 = sop1_op_swappc_b64(plan.arch);
  ASSERT_TRUE(maybe_sop1_op_swappc_b64.succeeded());
  EXPECT_EQ(decode_sop1_op(swappc), maybe_sop1_op_swappc_b64.value());

  // sdst is the link pair; it must equal the pair the ABI names, the same pair
  // the probe's s_setpc_b64 returns through.
  EXPECT_EQ(decode_sop1_sdst(swappc), kProbeAbi.link_pair_base);
  EXPECT_EQ(decode_sop1_sdst(swappc), plan.link_pair_base);
  // ssrc0 is the materialized target pair.
  EXPECT_EQ(decode_sop1_ssrc0(swappc), plan.target_pair_base);
}

// Arguments are materialized in declaration order from the ABI's base VGPR, and
// inside the full-mask window: after the `exec, -1` widen and immediately before
// the anchor-EXEC restore. That is what defines the argument in every lane
// rather than only the lanes active at the anchor. Emitting them after the
// restore -- the obvious "just before the call" position -- would leave the
// inactive lanes holding whatever the guest left there.
TEST(TrampolineBuilderEmit, Cdna5SpacingPrecedesRegisterBackupsAndArguments) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  constexpr uint32_t kVectorNop = cdna5::build_vop1(cdna5::kVNopVop1)[0];
  for (const bool arguments : {false, true}) {
    SCOPED_TRACE(arguments);
    TrampolinePlan plain = make_probe_plan(kArch);
    plain.force_full_exec = true;
    plain.register_saves = {{.cls = RegClass::VGPR, .source = 8, .destination = 40}};
    if (arguments) {
      plain.probe_args = {probe_arg_vgpr(8), probe_arg_imm(123)};
    }
    TrampolinePlan spaced = plain;
    spaced.cdna5_valu_spacing = true;
    std::string error;
    const ProbeAbi abi = arg_abi(static_cast<uint8_t>(plain.probe_args.size()));
    ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plain, abi, make_sgpr_set({4}), {}, &error))
        << error;
    ASSERT_TRUE(TrampolineBuilder::plan_probe_call(spaced, abi, make_sgpr_set({4}), {}, &error))
        << error;
    EXPECT_EQ(spaced.planned_envelope_word_count, plain.planned_envelope_word_count + 8);
    const std::optional<TrampolineBytes> emitted =
        TrampolineBuilder::emit_probe_call(spaced, &error);
    ASSERT_TRUE(emitted) << error;
    const std::vector<uint32_t> &words = emitted->trampoline_words;
    const uint32_t widen = build_s_mov_b64(scalar_operand_exec_lo(kArch).value(),
                                           scalar_inline_neg_one(kArch).value(), kArch)
                               .value();
    const std::vector<uint32_t>::const_iterator first = std::ranges::find(words, widen);
    ASSERT_NE(first, words.end());
    ASSERT_GE(words.end() - first, 10);
    for (size_t index = 1; index <= 8; ++index) {
      EXPECT_EQ(first[index], kVectorNop);
    }
    EXPECT_EQ(first[9], build_v_mov_b32_src(40, 256 + 8, kArch).value());
  }
  TrampolinePlan wrong_target = make_probe_plan(rocjitsu::IsaFamily::Cdna4);
  wrong_target.cdna5_valu_spacing = true;
  std::string error;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(wrong_target, arg_abi(0), {}, {}, &error));
  EXPECT_NE(error.find("requires a CDNA5 target"), std::string::npos);
}

TEST(TrampolineBuilderEmit, MaterializesArgumentsInsideTheFullMaskWindow) {
  TrampolinePlan plan = make_probe_plan();
  plan.probe_args = {probe_arg_imm(0xAAAA0000u), probe_arg_imm(0xBBBB1111u)};
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(2), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  const std::vector<uint32_t> &w = bytes->trampoline_words;
  util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo_3 = scalar_operand_exec_lo(plan.arch);
  ASSERT_TRUE(maybe_scalar_operand_exec_lo_3.succeeded());
  const uint16_t exec_lo = maybe_scalar_operand_exec_lo_3.value();
  util::FailureOr<uint16_t> maybe_scalar_inline_neg_one = scalar_inline_neg_one(plan.arch);
  ASSERT_TRUE(maybe_scalar_inline_neg_one.succeeded());
  util::FailureOr<uint32_t> maybe_s_mov_b64 =
      build_s_mov_b64(exec_lo, maybe_scalar_inline_neg_one.value(), plan.arch);
  ASSERT_TRUE(maybe_s_mov_b64.succeeded());
  const uint32_t widen = maybe_s_mov_b64.value();
  const auto widen_at = std::ranges::find(w, widen);
  ASSERT_NE(widen_at, w.end()) << "no full-mask widen; an argument site must open the window";

  // The anchor-mask restore closing the window is the next EXEC write after it.
  util::FailureOr<uint32_t> maybe_sop1_op_mov_b64 = sop1_op_mov_b64(plan.arch);
  ASSERT_TRUE(maybe_sop1_op_mov_b64.succeeded());
  const auto restore_at = std::ranges::find_if(widen_at + 1, w.end(), [&](uint32_t word) {
    return decode_sop1_op(word) == maybe_sop1_op_mov_b64.value() &&
           decode_sop1_sdst(word) == exec_lo;
  });
  ASSERT_NE(restore_at, w.end());

  // Two arguments, two words each, ending where the window closes.
  const auto args_begin = restore_at - 4;
  ASSERT_GT(args_begin - widen_at, 0) << "argument writes must fall inside the window";
  const auto maybe_arg0 = build_v_mov_b32_imm(0, 0xAAAA0000u, plan.arch);
  ASSERT_TRUE(maybe_arg0.succeeded());
  const auto arg0 = maybe_arg0.value();
  const auto maybe_arg1 = build_v_mov_b32_imm(1, 0xBBBB1111u, plan.arch);
  ASSERT_TRUE(maybe_arg1.succeeded());
  const auto arg1 = maybe_arg1.value();
  EXPECT_EQ(args_begin[0], arg0[0]);
  EXPECT_EQ(args_begin[1], arg0[1]);
  EXPECT_EQ(args_begin[2], arg1[0]);
  EXPECT_EQ(args_begin[3], arg1[1]);

  // And still before the call.
  util::FailureOr<uint32_t> maybe_sop1_op_swappc_b64_2 = sop1_op_swappc_b64(plan.arch);
  ASSERT_TRUE(maybe_sop1_op_swappc_b64_2.succeeded());
  const auto swappc = std::ranges::find_if(w, [&](uint32_t word) {
    return decode_sop1_op(word) == maybe_sop1_op_swappc_b64_2.value() &&
           decode_sop1_sdst(word) == plan.link_pair_base;
  });
  ASSERT_NE(swappc, w.end());
  EXPECT_LT(restore_at - w.begin(), swappc - w.begin());
}

// The mask argument reads the saved anchor EXEC pair, not `exec`. By the time
// the argument writes run, the widen above has already overwritten `exec` with
// -1, so sourcing the live register would hand every probe the same all-ones
// value instead of the mask the guest was running under.
TEST(TrampolineBuilderEmit, AnchorExecArgumentsReadTheSavedPair) {
  TrampolinePlan plan = make_probe_plan();
  plan.probe_args = {{ProbeArgSource::AnchorExecLo, 0}, {ProbeArgSource::AnchorExecHi, 0}};
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(2), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo_4 = scalar_operand_exec_lo(plan.arch);
  ASSERT_TRUE(maybe_scalar_operand_exec_lo_4.succeeded());
  const uint16_t exec_lo = maybe_scalar_operand_exec_lo_4.value();
  const auto saved = std::ranges::find_if(
      plan.special_state_saves, [&](const SpecialStateSlot &s) { return s.operand == exec_lo; });
  ASSERT_NE(saved, plan.special_state_saves.end());

  // Both halves come from the temp pair, in declaration order into v0 and v1.
  const std::vector<uint32_t> &w = bytes->trampoline_words;
  const auto maybe_lo = build_v_mov_b32_src(0, saved->temp_base, plan.arch);
  ASSERT_TRUE(maybe_lo.succeeded());
  const uint32_t lo = maybe_lo.value();
  const auto maybe_hi =
      build_v_mov_b32_src(1, static_cast<uint16_t>(saved->temp_base + 1), plan.arch);
  ASSERT_TRUE(maybe_hi.succeeded());
  const uint32_t hi = maybe_hi.value();
  const auto lo_at = std::ranges::find(w, lo);
  ASSERT_NE(lo_at, w.end());
  ASSERT_NE(lo_at + 1, w.end());
  EXPECT_EQ(lo_at[1], hi);

  // Nothing reads the live EXEC register into a VGPR.
  const auto exec_mov = build_v_mov_b32_src(0, exec_lo, plan.arch);
  ASSERT_TRUE(exec_mov.succeeded());
  EXPECT_EQ(std::ranges::count(w, exec_mov.value()), 0);
}

// Both halves of the pointer come straight out of the entry-storage pair the
// prologue loaded, in declaration order into the ABI's argument VGPRs.
TEST(TrampolineBuilderEmit, LogBufferArgumentsReadTheEntryStoragePair) {
  TrampolinePlan plan = make_probe_plan();
  plan.entry_storage_base = 20;
  plan.probe_args = {{ProbeArgSource::LogBufferPtrLo, 0}, {ProbeArgSource::LogBufferPtrHi, 0}};
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(2), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  const std::vector<uint32_t> &w = bytes->trampoline_words;
  const auto maybe_lo = build_v_mov_b32_src(0, 20, plan.arch);
  ASSERT_TRUE(maybe_lo.succeeded());
  const uint32_t lo = maybe_lo.value();
  const auto maybe_hi = build_v_mov_b32_src(1, 21, plan.arch);
  ASSERT_TRUE(maybe_hi.succeeded());
  const uint32_t hi = maybe_hi.value();
  const auto lo_at = std::find(w.begin(), w.end(), lo);
  ASSERT_NE(lo_at, w.end());
  ASSERT_NE(lo_at + 1, w.end());
  EXPECT_EQ(lo_at[1], hi);
}

// Emission screens the combination too rather than inheriting planning's
// rejection: the two entry points are separately callable.
TEST(TrampolineBuilderEmit, LogBufferArgumentWithoutEntryStorageFails) {
  TrampolinePlan plan = make_probe_plan();
  plan.entry_storage_base = 20;
  plan.probe_args = {{ProbeArgSource::LogBufferPtrLo, 0}};
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;

  plan.entry_storage_base.reset();
  EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan, &err).has_value());
  EXPECT_NE(err.find("no entry-storage pair"), std::string::npos) << err;
}

// Under force_full_exec the call is reached with EXEC still -1: no anchor-mask
// restore stands between the widen and the s_swappc. That is the whole mechanism,
// so it is asserted on the emitted words rather than inferred from the count.
TEST(TrampolineBuilderEmit, FullExecReachesTheCallWithTheWindowOpen) {
  TrampolinePlan plan = make_probe_plan();
  plan.force_full_exec = true;
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(0), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  const std::vector<uint32_t> &w = bytes->trampoline_words;
  util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo_5 = scalar_operand_exec_lo(plan.arch);
  ASSERT_TRUE(maybe_scalar_operand_exec_lo_5.succeeded());
  const uint16_t exec_lo = maybe_scalar_operand_exec_lo_5.value();
  util::FailureOr<uint16_t> maybe_scalar_inline_neg_one_2 = scalar_inline_neg_one(plan.arch);
  ASSERT_TRUE(maybe_scalar_inline_neg_one_2.succeeded());
  util::FailureOr<uint32_t> maybe_s_mov_b64_2 =
      build_s_mov_b64(exec_lo, maybe_scalar_inline_neg_one_2.value(), plan.arch);
  ASSERT_TRUE(maybe_s_mov_b64_2.succeeded());
  const uint32_t widen = maybe_s_mov_b64_2.value();
  const auto widen_at = std::ranges::find(w, widen);
  ASSERT_NE(widen_at, w.end());
  util::FailureOr<uint32_t> maybe_sop1_op_swappc_b64_3 = sop1_op_swappc_b64(plan.arch);
  ASSERT_TRUE(maybe_sop1_op_swappc_b64_3.succeeded());
  const auto swappc = std::ranges::find_if(w, [&](uint32_t word) {
    return decode_sop1_op(word) == maybe_sop1_op_swappc_b64_3.value() &&
           decode_sop1_sdst(word) == plan.link_pair_base;
  });
  ASSERT_NE(swappc, w.end());
  ASSERT_LT(widen_at - w.begin(), swappc - w.begin());

  // No EXEC write of any kind between the widen and the call.
  util::FailureOr<uint32_t> maybe_sop1_op_mov_b64_2 = sop1_op_mov_b64(plan.arch);
  ASSERT_TRUE(maybe_sop1_op_mov_b64_2.succeeded());
  const auto between = std::ranges::find_if(widen_at + 1, swappc, [&](uint32_t word) {
    return decode_sop1_op(word) == maybe_sop1_op_mov_b64_2.value() &&
           decode_sop1_sdst(word) == exec_lo;
  });
  EXPECT_EQ(between, swappc) << "the anchor mask must not be restored before a full-exec call";
}

// The same plan without the policy restores the anchor mask first, which is what
// makes the test above a statement about force_full_exec rather than about the
// envelope in general.
TEST(TrampolineBuilderEmit, WithoutFullExecTheAnchorMaskIsRestoredBeforeTheCall) {
  TrampolinePlan plan = make_probe_plan();
  plan.probe_args = {probe_arg_imm(1)};
  std::string err;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(1), make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err))
      << err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  const std::vector<uint32_t> &w = bytes->trampoline_words;
  util::FailureOr<uint16_t> maybe_scalar_operand_exec_lo_6 = scalar_operand_exec_lo(plan.arch);
  ASSERT_TRUE(maybe_scalar_operand_exec_lo_6.succeeded());
  const uint16_t exec_lo = maybe_scalar_operand_exec_lo_6.value();
  const auto saved = std::ranges::find_if(
      plan.special_state_saves, [&](const SpecialStateSlot &s) { return s.operand == exec_lo; });
  ASSERT_NE(saved, plan.special_state_saves.end());
  util::FailureOr<uint32_t> maybe_s_mov_b64_3 =
      build_s_mov_b64(exec_lo, saved->temp_base, plan.arch);
  ASSERT_TRUE(maybe_s_mov_b64_3.succeeded());
  const uint32_t restore = maybe_s_mov_b64_3.value();
  util::FailureOr<uint32_t> maybe_sop1_op_swappc_b64_4 = sop1_op_swappc_b64(plan.arch);
  ASSERT_TRUE(maybe_sop1_op_swappc_b64_4.succeeded());
  const auto swappc = std::ranges::find_if(w, [&](uint32_t word) {
    return decode_sop1_op(word) == maybe_sop1_op_swappc_b64_4.value() &&
           decode_sop1_sdst(word) == plan.link_pair_base;
  });
  ASSERT_NE(swappc, w.end());
  EXPECT_NE(std::ranges::find(w.begin(), swappc, restore), swappc);
}

// A call passing nothing emits no argument words at all -- the v0 write that a
// zero-width register range would produce would corrupt the guest's v0.
TEST(TrampolineBuilderEmit, NoArgumentsEmitsNoArgumentWords) {
  const TrampolinePlan plan = make_probe_plan();
  std::string err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  const std::vector<uint32_t> &w = bytes->trampoline_words;
  const auto maybe_v_mov_v0 = build_v_mov_b32_imm(0, 0, plan.arch);
  ASSERT_TRUE(maybe_v_mov_v0.succeeded());
  const uint32_t v_mov_v0 = maybe_v_mov_v0.value()[0];
  EXPECT_EQ(std::ranges::count(w, v_mov_v0), 0);
}

// The relocated original appears exactly once, after the call.
TEST(TrampolineBuilderEmit, OriginalAppearsOnceAfterCall) {
  const TrampolinePlan plan = make_probe_plan();
  std::string err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  const std::vector<uint32_t> &w = bytes->trampoline_words;
  const auto first = std::ranges::find(w, plan.original_words[0]);
  ASSERT_NE(first, w.end());
  // Exactly one occurrence.
  EXPECT_EQ(std::ranges::count(w, plan.original_words[0]), 1);
  // It sits after the whole envelope: the arch-agnostic planned_envelope_word_count
  // plus the two boundary drains (envelope entry and immediately after the call).
  const util::FailureOr<std::vector<uint32_t>> maybe_wait_all_loads_complete =
      build_wait_all_loads_complete(plan.arch);
  ASSERT_TRUE(maybe_wait_all_loads_complete.succeeded());
  const size_t d = maybe_wait_all_loads_complete.value().size();
  const size_t original_index = static_cast<size_t>(first - w.begin());
  EXPECT_EQ(original_index, plan.planned_envelope_word_count + 2 * d);
}

// CDNA2 is GFX9 too, so a restored M0 is spaced from the relocated original by the
// s_nop 0 an M0 reader there needs. The pad sits between the M0 restore, the
// envelope's last instruction, and the original.
TEST(TrampolineBuilderEmit, Cdna2M0RestoreIsPaddedBeforeTheOriginal) {
  const TrampolinePlan plan = make_probe_plan(rocjitsu::IsaFamily::Cdna2, /*preserve_m0=*/true);
  std::string err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  const std::vector<uint32_t> &w = bytes->trampoline_words;
  const auto original = std::ranges::find(w, plan.original_words[0]);
  ASSERT_NE(original, w.end());
  const size_t index = static_cast<size_t>(original - w.begin());
  ASSERT_GE(index, 2u);
  util::FailureOr<uint32_t> maybe_s_nop_4 = build_s_nop(0, plan.arch);
  ASSERT_TRUE(maybe_s_nop_4.succeeded());
  EXPECT_EQ(w[index - 1], maybe_s_nop_4.value());
  util::FailureOr<uint32_t> maybe_sop1_op_mov_b32 = sop1_op_mov_b32(plan.arch);
  ASSERT_TRUE(maybe_sop1_op_mov_b32.succeeded());
  EXPECT_EQ(decode_sop1_op(w[index - 2]), maybe_sop1_op_mov_b32.value());
  util::FailureOr<uint16_t> maybe_scalar_operand_m0 = scalar_operand_m0(plan.arch);
  ASSERT_TRUE(maybe_scalar_operand_m0.succeeded());
  EXPECT_EQ(decode_sop1_sdst(w[index - 2]), maybe_scalar_operand_m0.value());
}

// The caller knows M0=0, so s2 is the MOVRELS source in its supplied live set.
// Keep this concrete reader hazard covered without claiming that the generic
// Instrumentor can prove an unknown M0-displaced register alias.
TEST(TrampolineBuilderEmit, MovrelsM0RestorePadsToOneWaitState) {
  constexpr uint32_t kMovrelsS1S2 = 0xbe812a02u;
  for (const rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    TrampolinePlan plan = {.arch = arch,
                           .anchor_offset = 0x1000,
                           .original_size = 4,
                           .trampoline_offset = 0x2000,
                           .return_target = 0x1004,
                           .original_words = {kMovrelsS1S2},
                           .before_items = {},
                           .after_items = {},
                           .probe_args = {},
                           .argument_moves = {},
                           .argument_copy_temp = std::nullopt,
                           .entry_storage_base = std::nullopt,
                           .entry_register_captures = {},
                           .register_saves = {},
                           .preserve_m0 = true,
                           .special_state_saves = {},
                           .builder_clobbers = {},
                           .probe_target_offset = 0x3000,
                           .vgpr_spills = {},
                           .sgpr_spills = {},
                           .acc_spills = {}};
    std::string error;
    ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, make_sgpr_set({2}),
                                                   /*probe_body_clobbers=*/{}, &error))
        << error;
    const std::optional<TrampolineBytes> bytes = TrampolineBuilder::emit_probe_call(plan, &error);
    ASSERT_TRUE(bytes) << error;
    const std::vector<uint32_t> &words = bytes->trampoline_words;
    const size_t original = bytes->original_byte_offset / sizeof(uint32_t);
    ASSERT_GE(original, 2u);
    ASSERT_LT(original, words.size());
    EXPECT_EQ(words[original], kMovrelsS1S2);
    const util::FailureOr<uint32_t> nop = build_s_nop(0, arch);
    const util::FailureOr<uint32_t> mov = sop1_op_mov_b32(arch);
    const util::FailureOr<uint16_t> m0 = scalar_operand_m0(arch);
    ASSERT_TRUE(nop.succeeded() && mov.succeeded() && m0.succeeded());
    EXPECT_EQ(words[original - 1], nop.value());
    EXPECT_EQ(decode_sop1_op(words[original - 2]), mov.value());
    EXPECT_EQ(decode_sop1_sdst(words[original - 2]), m0.value());
  }
}

// The return branch (trailing word) targets anchor + original_size.
TEST(TrampolineBuilderEmit, ReturnBranchTargetsAnchorPlusOriginalSize) {
  const TrampolinePlan plan = make_probe_plan();
  std::string err;
  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  const std::vector<uint32_t> &w = bytes->trampoline_words;
  const uint32_t return_branch = w.back();
  const uint64_t return_branch_pc = plan.trampoline_offset + (w.size() - 1) * sizeof(uint32_t);
  EXPECT_EQ(resolve_sopp_target(return_branch_pc, return_branch),
            plan.anchor_offset + plan.original_size);
}

// Dropping SCC preservation removes the cselect/cmp_lg pair (6 envelope words).
TEST(TrampolineBuilderEmit, NoSccPreserveShrinksEnvelope) {
  TrampolinePlan plan = make_probe_plan();
  // Re-plan without SCC preservation so planned_envelope_word_count is consistent.
  std::string err;
  plan.preserve_scc = false;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, make_sgpr_set({4}),
                                                 /*probe_body_clobbers=*/{}, &err));
  ASSERT_EQ(plan.planned_envelope_word_count, 6u);

  const auto bytes = TrampolineBuilder::emit_probe_call(plan, &err);
  ASSERT_TRUE(bytes.has_value()) << err;

  // A boundary drain opens the envelope, so getpc is at index d; swappc is the last
  // envelope word before the post-return drain.
  const std::vector<uint32_t> &w = bytes->trampoline_words;
  const util::FailureOr<std::vector<uint32_t>> maybe_wait_all_loads_complete =
      build_wait_all_loads_complete(plan.arch);
  ASSERT_TRUE(maybe_wait_all_loads_complete.succeeded());
  const size_t d = maybe_wait_all_loads_complete.value().size();
  util::FailureOr<uint32_t> maybe_sop1_op_getpc_b64 = sop1_op_getpc_b64(plan.arch);
  ASSERT_TRUE(maybe_sop1_op_getpc_b64.succeeded());
  EXPECT_EQ(decode_sop1_op(w[d]), maybe_sop1_op_getpc_b64.value());
  util::FailureOr<uint32_t> maybe_sop1_op_swappc_b64_5 = sop1_op_swappc_b64(plan.arch);
  ASSERT_TRUE(maybe_sop1_op_swappc_b64_5.succeeded());
  EXPECT_EQ(decode_sop1_op(w[d + 5]), maybe_sop1_op_swappc_b64_5.value());
  // Envelope (6) + two boundary drains (2*d) + original (1) + return branch (1).
  EXPECT_EQ(w.size(), plan.planned_envelope_word_count + 2 * d + 1u + 1u);
}

// A plan that was never planned as a probe call cannot be emitted.
TEST(TrampolineBuilderEmit, RejectsNonProbeCallPlan) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Cdna2;
  plan.original_size = 4;
  plan.original_words.assign(1, 0xDEADBEEFu);
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan, &err).has_value());
  EXPECT_NE(err.find("not a probe call"), std::string::npos);
}

// A planned word count that disagrees with the synthesized envelope fails closed.
TEST(TrampolineBuilderEmit, DetectsPlannedEnvelopeWordCountDrift) {
  TrampolinePlan plan = make_probe_plan();
  plan.planned_envelope_word_count += 1; // Tamper after planning.
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan, &err).has_value());
  EXPECT_NE(err.find("planned_envelope_word_count"), std::string::npos);
}

// The forward (anchor -> trampoline) and return branch ranges are still checked
// via build(): an out-of-range trampoline placement is reported, not emitted.
TEST(TrampolineBuilderEmit, ForwardBranchRangeFailureReported) {
  TrampolinePlan plan = make_probe_plan();
  // Push the trampoline far past the anchor so the forward s_branch overflows.
  plan.trampoline_offset = plan.anchor_offset + (static_cast<uint64_t>(0x10000) * 4);
  std::string err;
  EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan, &err).has_value());
  EXPECT_NE(err.find("forward branch"), std::string::npos);
}

TEST(TrampolineBuilder, UnsupportedArchitectureReturnsFailureWithoutPublishingBytes) {
  TrampolinePlan plan;
  plan.arch = rocjitsu::IsaFamily::Rv32i;
  plan.original_size = 4;
  plan.original_words = {0xDEADBEEFu};
  plan.anchor_offset = 0x100;
  plan.trampoline_offset = 0x200;
  plan.return_target = 0x104;
  std::string error;
  std::optional<TrampolineBytes> bytes;
  bytes = TrampolineBuilder::build(plan, &error);
  EXPECT_FALSE(bytes.has_value());
  EXPECT_EQ(error, "Unimplemented instruction: s_branch for target architecture");
  EXPECT_EQ(plan.original_words, std::vector<uint32_t>{0xDEADBEEFu});
}

TEST(TrampolineBuilderPlan, UnsupportedSpecialOperandsLeaveReservationsUnpublished) {
  for (unsigned special = 0; special < 3; ++special) {
    TrampolinePlan plan;
    plan.arch = rocjitsu::IsaFamily::Rv32i;
    plan.preserve_exec = special == 0;
    plan.preserve_vcc = special == 1;
    plan.preserve_m0 = special == 2;
    std::string error;
    bool planned = true;
    planned = TrampolineBuilder::plan_probe_call(plan, kProbeAbi, {}, {}, &error);
    EXPECT_FALSE(planned);
    EXPECT_FALSE(plan.is_probe_call);
    EXPECT_TRUE(plan.special_state_saves.empty());
    EXPECT_EQ(plan.planned_envelope_word_count, 0u);
    EXPECT_EQ(error.find("probe-call resource planning: "), 0u) << error;
    EXPECT_NE(error.find(special == 0   ? "EXEC_LO"
                         : special == 1 ? "VCC_LO"
                                        : "M0"),
              std::string::npos)
        << error;
  }
}

TEST(TrampolineBuilderEmit, OversizedScalarDestinationsReturnFailuresWithoutThrowing) {
  for (unsigned field = 0; field < 4; ++field) {
    TrampolinePlan plan = make_probe_plan();
    ASSERT_TRUE(plan.is_probe_call);
    const char *instruction = nullptr;
    switch (field) {
    case 0:
      plan.target_pair_base = 128;
      instruction = "s_getpc_b64";
      break;
    case 1:
      plan.link_pair_base = 128;
      instruction = "s_swappc_b64";
      break;
    case 2:
      plan.special_state_saves.push_back({106, 128, 2});
      instruction = "s_mov_b64";
      break;
    case 3:
      plan.scc_temp = 128;
      instruction = "s_cselect_b32";
      break;
    }
    std::string error;
    std::optional<TrampolineBytes> bytes;
    bytes = TrampolineBuilder::emit_probe_call(plan, &error);
    EXPECT_FALSE(bytes.has_value());
    EXPECT_EQ(error,
              "probe-call emission: " + std::string(instruction) + " encoding field out of range");
  }
}

TEST(TrampolineBuilderPlan, RegisterCopiesPreserveALiveReturnLinkWithoutScratch) {
  TrampolinePlan plan = make_probe_plan();
  plan.register_saves = {
      {RegClass::SGPR, 30, 40}, {RegClass::SGPR, 31, 41}, {RegClass::VGPR, 0, 16}};
  RegisterSet live = make_sgpr_set({30, 31});
  live.expand({RegClass::VGPR, 0, 1});
  std::string error;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, live, {}, &error)) << error;
  const std::optional<TrampolineBytes> bytes = TrampolineBuilder::emit_probe_call(plan, &error);
  ASSERT_TRUE(bytes) << error;
  const std::vector<uint32_t> &words = bytes->trampoline_words;
  const util::FailureOr<uint32_t> call_word =
      build_s_swappc_b64(30, plan.target_pair_base, plan.arch);
  ASSERT_TRUE(call_word.succeeded());
  const std::vector<uint32_t>::const_iterator call = std::ranges::find(words, call_word.value());
  ASSERT_NE(call, words.end());
  for (const RegisterSave &save : plan.register_saves) {
    uint32_t store;
    uint32_t restore;
    if (save.cls == RegClass::SGPR) {
      const util::FailureOr<uint32_t> store_word =
          build_s_mov_b32(save.destination, save.source, plan.arch);
      ASSERT_TRUE(store_word.succeeded());
      store = store_word.value();
      const util::FailureOr<uint32_t> restore_word =
          build_s_mov_b32(save.source, save.destination, plan.arch);
      ASSERT_TRUE(restore_word.succeeded());
      restore = restore_word.value();
    } else {
      const util::FailureOr<uint32_t> save_word =
          build_v_mov_b32_src(save.destination, 256 + save.source, plan.arch);
      const util::FailureOr<uint32_t> restore_word =
          build_v_mov_b32_src(save.source, 256 + save.destination, plan.arch);
      ASSERT_TRUE(save_word.succeeded());
      ASSERT_TRUE(restore_word.succeeded());
      store = save_word.value();
      restore = restore_word.value();
    }
    EXPECT_NE(std::find(words.begin(), call, store), call);
    EXPECT_NE(std::find(call, words.end(), restore), words.end());
    EXPECT_TRUE(plan.builder_clobbers.contains({save.cls, save.destination, 1}));
  }
  EXPECT_TRUE(plan.vgpr_spills.empty());
  EXPECT_TRUE(plan.sgpr_spills.empty());
}

TEST(TrampolineBuilderPlan, RegisterCopiesRejectOverlapsAndUnavailableDestinations) {
  const std::vector<std::vector<RegisterSave>> invalid{
      {{RegClass::SGPR, 0, 1}, {RegClass::SGPR, 2, 1}},
      {{RegClass::SGPR, 0, 1}, {RegClass::SGPR, 1, 2}},
      {{RegClass::SGPR, 0, 0}},
      {{RegClass::SGPR, 0, 102}},
      {{RegClass::VGPR, 0, 256}},
      {{RegClass::ACC_VGPR, 0, 16}},
      {{RegClass::SGPR, 0, 30}},
      {{RegClass::SGPR, 0, 4}},
      {{RegClass::SGPR, 0, 5}}};
  for (const std::vector<RegisterSave> &saves : invalid) {
    TrampolinePlan plan = make_probe_plan();
    plan.register_saves = saves;
    std::string error;
    EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, make_sgpr_set({4}),
                                                    make_sgpr_set({5}), &error));
    EXPECT_FALSE(error.empty());
  }
  TrampolinePlan plan = make_probe_plan();
  plan.probe_args = {probe_arg_imm(17)};
  plan.register_saves = {{RegClass::VGPR, 1, 0}};
  const std::optional<ProbeAbi> argument_abi =
      derive_probe_abi(ProbeCallingConvention::AmdGpuFuncReturnS30S31, 1);
  std::string error;
  EXPECT_FALSE(TrampolineBuilder::plan_probe_call(plan, *argument_abi, {}, {}, &error));
}

TEST(TrampolineBuilderEmit, RejectsABackupTamperedToOverlapTheArgumentBlock) {
  TrampolinePlan plan = make_probe_plan();
  plan.probe_args = {probe_arg_imm(17)};
  plan.register_saves = {{RegClass::VGPR, 1, 16}};
  const std::optional<ProbeAbi> argument_abi =
      derive_probe_abi(ProbeCallingConvention::AmdGpuFuncReturnS30S31, 1);
  std::string error;
  ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, *argument_abi, {}, {}, &error)) << error;
  plan.register_saves.front().destination = 0;
  EXPECT_FALSE(TrampolineBuilder::emit_probe_call(plan, &error));
  EXPECT_NE(error.find("preservation destination"), std::string::npos);
}

TEST(TrampolineBuilderEmit, Rdna4GuardsTargetWritesAndPreservesGetpcRelativeAddress) {
  for (const bool after : {false, true}) {
    for (const uint32_t original_bytes : {4u, 8u}) {
      SCOPED_TRACE(after);
      SCOPED_TRACE(original_bytes);
      TrampolinePlan plan = make_probe_plan(rocjitsu::IsaFamily::Rdna4);
      plan.probe_after_original = after;
      plan.original_size = original_bytes;
      const util::FailureOr<uint32_t> move = build_v_mov_b32_src(0, 128, plan.arch);
      ASSERT_TRUE(move.succeeded());
      plan.original_words = {move.value()};
      if (original_bytes == 8) {
        const util::FailureOr<std::array<uint32_t, 2>> literal =
            build_v_mov_b32_imm(0, 0x12345678, plan.arch);
        ASSERT_TRUE(literal.succeeded());
        plan.original_words.assign(literal.value().begin(), literal.value().end());
      }
      plan.return_target = plan.anchor_offset + original_bytes;
      std::string error;
      const std::optional<TrampolineBytes> bytes = TrampolineBuilder::emit_probe_call(plan, &error);
      ASSERT_TRUE(bytes) << error;
      const std::vector<uint32_t> &words = bytes->trampoline_words;
      const util::FailureOr<uint32_t> getpc_word =
          build_s_getpc_b64(plan.target_pair_base, plan.arch);
      ASSERT_TRUE(getpc_word.succeeded());
      const std::vector<uint32_t>::const_iterator getpc =
          std::ranges::find(words, getpc_word.value());
      ASSERT_NE(getpc, words.end());
      ASSERT_GE(words.end() - getpc, 8);
      const util::FailureOr<uint32_t> guard =
          build_sopp_encoding(plan.arch, rdna4::kSWaitAluSopp, 0xfffe);
      ASSERT_TRUE(guard.succeeded());
      EXPECT_EQ(getpc[1], guard.value());
      const util::FailureOr<uint32_t> add_low =
          build_s_add_u32(plan.target_pair_base, plan.target_pair_base, 0xff, plan.arch);
      ASSERT_TRUE(add_low.succeeded());
      EXPECT_EQ(getpc[2], add_low.value());
      const util::FailureOr<uint32_t> add_high =
          build_s_addc_u32(plan.target_pair_base + 1, plan.target_pair_base + 1, 0xff, plan.arch);
      ASSERT_TRUE(add_high.succeeded());
      EXPECT_EQ(getpc[4], add_high.value());
      EXPECT_EQ(getpc[6], guard.value());
      const util::FailureOr<uint32_t> call_word =
          build_s_swappc_b64(plan.link_pair_base, plan.target_pair_base, plan.arch);
      ASSERT_TRUE(call_word.succeeded());
      EXPECT_EQ(getpc[7], call_word.value());
      const uint64_t pc = plan.trampoline_offset + 4 * (getpc - words.begin() + 1);
      const uint64_t delta = uint64_t{getpc[3]} | (uint64_t{getpc[5]} << 32);
      EXPECT_EQ(pc + delta, plan.probe_target_offset);
      EXPECT_EQ(plan.planned_envelope_word_count, 10u);
      const util::FailureOr<std::vector<uint32_t>> drain = build_wait_all_loads_complete(plan.arch);
      ASSERT_TRUE(drain.succeeded());
      ASSERT_EQ(words.size(), plan.planned_envelope_word_count + 2 * (drain.value().size() + 1) +
                                  original_bytes / 4 + 2);
      ASSERT_EQ(bytes->original_byte_offset, after ? 0u : 4 * (words.size() - 1) - original_bytes);
      EXPECT_EQ(bytes->call_envelope_byte_offset, after ? original_bytes : 0u);
      EXPECT_EQ(bytes->call_envelope_byte_size, 4 * (words.size() - 1) - original_bytes);
      const uint32_t getpc_offset = 4 * (getpc - words.begin());
      EXPECT_GE(getpc_offset, bytes->call_envelope_byte_offset);
      EXPECT_LT(getpc_offset, bytes->call_envelope_byte_offset + bytes->call_envelope_byte_size);
      EXPECT_TRUE(std::equal(plan.original_words.begin(), plan.original_words.end(),
                             words.begin() + bytes->original_byte_offset / 4));
      ASSERT_EQ(bytes->patched_anchor_bytes.size(), original_bytes);
      const std::optional<int16_t> forward_delta =
          compute_sopp_branch_simm16(plan.anchor_offset, plan.trampoline_offset);
      ASSERT_TRUE(forward_delta);
      const util::FailureOr<uint32_t> forward_branch = build_s_branch(*forward_delta, plan.arch);
      ASSERT_TRUE(forward_branch.succeeded());
      const uint32_t anchor_word = word_at(bytes->patched_anchor_bytes, 0);
      EXPECT_EQ(anchor_word, forward_branch.value());
      EXPECT_EQ(resolve_sopp_target(plan.anchor_offset, anchor_word), plan.trampoline_offset);
      const uint64_t return_pc = plan.trampoline_offset + 4 * (words.size() - 1);
      EXPECT_EQ(resolve_sopp_target(return_pc, words.back()), plan.return_target);
    }
  }
}

TEST(TrampolineBuilderEmit, PostPlacementWithoutOriginalKeepsTheLayoutAndProbeTarget) {
  for (const bool returns_to_kernel : {false, true}) {
    SCOPED_TRACE(returns_to_kernel);
    TrampolinePlan plan = make_probe_plan(rocjitsu::IsaFamily::Rdna4);
    plan.emit_original = false;
    plan.probe_after_original = true;
    plan.patch_anchor = false;
    plan.return_target = plan.anchor_offset;
    plan.returns_to_kernel = returns_to_kernel;

    std::string error;
    const std::optional<TrampolineBytes> bytes = TrampolineBuilder::emit_probe_call(plan, &error);
    ASSERT_TRUE(bytes) << error;
    const std::vector<uint32_t> &words = bytes->trampoline_words;
    const util::FailureOr<uint32_t> getpc_word =
        build_s_getpc_b64(plan.target_pair_base, plan.arch);
    ASSERT_TRUE(getpc_word.succeeded());
    const std::vector<uint32_t>::const_iterator getpc =
        std::ranges::find(words, getpc_word.value());
    ASSERT_NE(getpc, words.end());
    ASSERT_GE(words.end() - getpc, 8);
    const uint64_t pc = plan.trampoline_offset + sizeof(uint32_t) * (getpc - words.begin() + 1);
    const uint64_t delta =
        static_cast<uint64_t>(getpc[3]) | (static_cast<uint64_t>(getpc[5]) << 32);
    EXPECT_EQ(pc + delta, plan.probe_target_offset);
    EXPECT_TRUE(bytes->patched_anchor_bytes.empty());
    EXPECT_EQ(bytes->call_envelope_byte_offset, 0u);
    const uint32_t envelope_size =
        sizeof(uint32_t) * (words.size() - (returns_to_kernel ? 1u : 0u));
    EXPECT_EQ(bytes->call_envelope_byte_size, envelope_size);
    EXPECT_EQ(bytes->original_byte_offset, bytes->call_envelope_byte_size);
    if (returns_to_kernel) {
      const uint64_t return_pc = plan.trampoline_offset + envelope_size;
      EXPECT_EQ(resolve_sopp_target(return_pc, words.back()), plan.return_target);
    }

    plan.probe_after_original = false;
    const std::optional<TrampolineBytes> before = TrampolineBuilder::emit_probe_call(plan, &error);
    ASSERT_TRUE(before) << error;
    EXPECT_EQ(bytes->trampoline_words, before->trampoline_words);
    EXPECT_EQ(bytes->patched_anchor_bytes, before->patched_anchor_bytes);
    EXPECT_EQ(bytes->original_byte_offset, before->original_byte_offset);
    EXPECT_EQ(bytes->call_envelope_byte_offset, before->call_envelope_byte_offset);
    EXPECT_EQ(bytes->call_envelope_byte_size, before->call_envelope_byte_size);
  }
}

TEST(TrampolineBuilderEmit, Rdna4GuardsScalarSavesBeforeArgumentReads) {
  for (const bool full_exec : {false, true}) {
    TrampolinePlan plan = make_probe_plan(rocjitsu::IsaFamily::Rdna4);
    plan.probe_args = {{ProbeArgSource::AnchorExecLo}, {ProbeArgSource::AnchorExecHi}};
    plan.force_full_exec = full_exec;
    plan.register_saves = {{RegClass::SGPR, 8, 40}};
    std::string error;
    ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, arg_abi(2), make_sgpr_set({8}),
                                                   make_sgpr_set({8}), &error))
        << error;
    const std::optional<TrampolineBytes> bytes = TrampolineBuilder::emit_probe_call(plan, &error);
    ASSERT_TRUE(bytes) << error;
    const util::FailureOr<uint16_t> exec_operand = scalar_operand_exec_lo(plan.arch);
    ASSERT_TRUE(exec_operand.succeeded());
    const std::vector<SpecialStateSlot>::const_iterator exec =
        std::ranges::find_if(plan.special_state_saves, [&](const SpecialStateSlot &save) {
          return save.operand == exec_operand.value();
        });
    ASSERT_NE(exec, plan.special_state_saves.end());
    const std::vector<uint32_t> &words = bytes->trampoline_words;
    const util::FailureOr<uint32_t> save_word = build_s_mov_b32(40, 8, plan.arch);
    ASSERT_TRUE(save_word.succeeded());
    const std::vector<uint32_t>::const_iterator save = std::ranges::find(words, save_word.value());
    const util::FailureOr<uint32_t> argument_move =
        build_v_mov_b32_src(plan.arg_vgpr_base, exec->temp_base, plan.arch);
    ASSERT_TRUE(argument_move.succeeded());
    const std::vector<uint32_t>::const_iterator read =
        std::ranges::find(words, argument_move.value());
    ASSERT_NE(save, words.end());
    ASSERT_NE(read, words.end());
    ASSERT_LT(save, read);
    const util::FailureOr<uint32_t> guard =
        build_sopp_encoding(plan.arch, rdna4::kSWaitAluSopp, 0xfffe);
    ASSERT_TRUE(guard.succeeded());
    EXPECT_NE(std::find(save + 1, read, guard.value()), read);
    EXPECT_EQ(std::ranges::count(words, guard.value()), 3);
    TrampolinePlan cdna = plan;
    cdna.arch = rocjitsu::IsaFamily::Cdna4;
    ASSERT_TRUE(TrampolineBuilder::plan_probe_call(cdna, arg_abi(2), make_sgpr_set({8}),
                                                   make_sgpr_set({8}), &error))
        << error;
    EXPECT_EQ(plan.planned_envelope_word_count, cdna.planned_envelope_word_count + 3);
  }
}

TEST(TrampolineBuilderEmit, Rdna3WaitsForValuDestinationsAtBothCallBoundaries) {
  // Immediate 0x0fff waits for VA_VDST=0 and disables the other counters.
  constexpr uint32_t kWaitVaVdst = 0xbf880fffu;
  for (const bool saves_vgpr : {false, true}) {
    SCOPED_TRACE(saves_vgpr);
    TrampolinePlan plan = make_probe_plan(rocjitsu::IsaFamily::Rdna3);
    RegisterSet live;
    if (saves_vgpr) {
      live.expand({RegClass::VGPR, 8, 1});
      plan.register_saves = {{.cls = RegClass::VGPR, .source = 8, .destination = 16}};
    }
    std::string error;
    ASSERT_TRUE(TrampolineBuilder::plan_probe_call(plan, kProbeAbi, live, live, &error)) << error;
    const std::optional<TrampolineBytes> bytes = TrampolineBuilder::emit_probe_call(plan, &error);
    ASSERT_TRUE(bytes) << error;
    const std::vector<uint32_t> &words = bytes->trampoline_words;
    ASSERT_GE(words.size(), 2u);
    EXPECT_EQ(words[1], kWaitVaVdst);
    EXPECT_EQ(std::ranges::count(words, kWaitVaVdst), 2);

    const util::FailureOr<uint32_t> call_word =
        build_s_swappc_b64(30, plan.target_pair_base, plan.arch);
    ASSERT_TRUE(call_word.succeeded());
    const std::vector<uint32_t>::const_iterator call = std::ranges::find(words, call_word.value());
    ASSERT_NE(call, words.end());
    ASSERT_GT(words.end() - call, 2);
    EXPECT_EQ(*(call + 2), kWaitVaVdst);

    if (saves_vgpr) {
      const util::FailureOr<uint32_t> save_word = build_v_mov_b32_src(16, 256 + 8, plan.arch);
      const util::FailureOr<uint32_t> restore_word = build_v_mov_b32_src(8, 256 + 16, plan.arch);
      ASSERT_TRUE(save_word.succeeded());
      ASSERT_TRUE(restore_word.succeeded());
      const std::vector<uint32_t>::const_iterator save =
          std::ranges::find(words, save_word.value());
      const std::vector<uint32_t>::const_iterator restore =
          std::ranges::find(words, restore_word.value());
      ASSERT_NE(save, words.end());
      ASSERT_NE(restore, words.end());
      EXPECT_LT(words.begin() + 1, save);
      EXPECT_LT(save, call);
      EXPECT_LT(call + 2, restore);
    }
  }
}

TEST(TrampolineBuilderEmit, Rdna4OrdersScalarStateAcrossTheCallAndGuestResume) {
  const TrampolinePlan plan = make_probe_plan(rocjitsu::IsaFamily::Rdna4, true);
  std::string error;
  const std::optional<TrampolineBytes> bytes = TrampolineBuilder::emit_probe_call(plan, &error);
  ASSERT_TRUE(bytes) << error;
  const std::vector<uint32_t> &words = bytes->trampoline_words;
  const util::FailureOr<uint32_t> wait =
      build_sopp_encoding(plan.arch, rdna4::kSWaitAluSopp, 0xf1fc);
  ASSERT_TRUE(wait.succeeded());
  const util::FailureOr<std::vector<uint32_t>> drain = build_wait_all_loads_complete(plan.arch);
  ASSERT_TRUE(drain.succeeded());
  const size_t loads = drain.value().size();
  ASSERT_GT(words.size(), loads);
  EXPECT_EQ(words[loads], wait.value());
  const util::FailureOr<uint32_t> call_word =
      build_s_swappc_b64(30, plan.target_pair_base, plan.arch);
  ASSERT_TRUE(call_word.succeeded());
  const std::vector<uint32_t>::const_iterator call = std::ranges::find(words, call_word.value());
  ASSERT_NE(call, words.end());
  ASSERT_LT(call + loads + 1, words.end());
  EXPECT_EQ(*(call + loads + 1), wait.value());
  const std::vector<uint32_t>::const_iterator original =
      std::ranges::find(words, plan.original_words.front());
  ASSERT_NE(original, words.end());
  ASSERT_NE(original, words.begin());
  EXPECT_EQ(*(original - 1), wait.value());
}

} // namespace
} // namespace rocjitsu
