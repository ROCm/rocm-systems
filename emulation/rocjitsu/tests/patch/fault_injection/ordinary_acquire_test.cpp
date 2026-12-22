// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "ordinary_fixture.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/kernel_scope.h"
#include "rocjitsu/code/patch/fault_injection/ordinary_acquire.h"
#include "rocjitsu/code/relocation_function_table.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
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

class FaultOrdinaryAcquire : public ::testing::TestWithParam<test::OrdinaryTargetCase> {};

// Compare literal source bytes and decode them independently of the acquire
// qualifier. An inventory offset/mnemonic must identify a real instruction.
bool source_instruction_matches(const FaultMutationContext &context, uint64_t offset,
                                std::span<const uint32_t> expected, std::string_view form) {
  if (context.source().text_sections().size() != 1) {
    return false;
  }
  const Section &text = *context.source().text_sections().front();
  if (offset > text.size() || expected.size_bytes() > text.size() - offset) {
    return false;
  }
  std::vector<uint32_t> actual(expected.size());
  std::memcpy(actual.data(), reinterpret_cast<const uint8_t *>(text.data()) + offset,
              expected.size_bytes());
  if (!std::ranges::equal(actual, expected)) {
    return false;
  }
  std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), context.source().target_id());
  if (!decoder) {
    return false;
  }
  const DecodeResult decoded = decoder->decode_window(actual, offset);
  if (decoded.failed() || decoded.value()->mnemonic() != form ||
      decoded.value()->size() != static_cast<int>(expected.size_bytes())) {
    return false;
  }
  if (form == "global_load_b32") {
    return decoded.value()->src_operand(0) && decoded.value()->dst_operand(0) &&
           decoded.value()->src_operand(0)->decoded_vgpr() &&
           decoded.value()->dst_operand(0)->decoded_vgpr() &&
           decoded.value()->src_operand(0)->encoding_value() ==
               static_cast<int>(expected[2] & 0xffu) &&
           decoded.value()->dst_operand(0)->encoding_value() ==
               static_cast<int>(expected[1] & 0xffu);
  }
  return true;
}

bool has_function_range(const AmdGpuCodeObject &source, uint64_t entry, uint64_t size) {
  return std::ranges::any_of(discover_text_function_symbol_ranges(source),
                             [&](const TextFunctionSymbolRange &range) {
                               return range.start_offset == entry && range.size == size;
                             });
}

TEST_P(FaultOrdinaryAcquire, SameBlockKeepsExactLoadWaitCacheAndMatchingScopes) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const bool cdna5 = fixture.arch == IsaFamily::Cdna5;
  const uint64_t function_size = cdna5 ? 40 : 36;
  for (uint32_t scope : {2u, 3u}) {
    SCOPED_TRACE(scope);
    const std::vector<uint8_t> image = test::make_ordinary_elf(fixture, scope, -4, true);
    ASSERT_FALSE(image.empty());
    const FaultMutationContext context(image);
    ASSERT_EQ(context.source().target_id(), fixture.target);
    ASSERT_TRUE(has_function_range(context.source(), 0, function_size));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    ASSERT_EQ(found.value().sites().size(), 1u);
    const OrdinaryAcquireSite &site = found.value().sites().front();
    EXPECT_EQ(site.offset, 0u);
    EXPECT_EQ(site.instruction_size, 12u);
    EXPECT_EQ(site.form, "global_load_b32");
    EXPECT_EQ(site.profile, fixture.arch == IsaFamily::Cdna5
                                ? OrdinaryAcquireProfile::Cdna5GlobalB32
                                : OrdinaryAcquireProfile::Rdna4GlobalB32);
    EXPECT_EQ(site.byte_offset, -4);
    EXPECT_EQ(site.raw_scope, scope);
    EXPECT_EQ(site.path, OrdinaryAcquirePath::SameBlock);
    EXPECT_EQ(site.container_entry, 0u);
    EXPECT_EQ(site.container_size, function_size);
    EXPECT_EQ(site.container_name, "test_kernel");
    ASSERT_EQ(site.cache_members.size(), 1u);
    EXPECT_EQ(site.cache_members.front().offset, 20u);
    EXPECT_EQ(site.cache_members.front().instruction_size, 12u);
    EXPECT_EQ(site.cache_members.front().form, "global_inv");
    ASSERT_EQ(site.wait_members.size(), cdna5 ? 2u : 1u);
    EXPECT_EQ(site.wait_members.front().offset, 12u);
    EXPECT_EQ(site.wait_members.front().instruction_size, 4u);
    EXPECT_EQ(site.wait_members.front().form, "s_wait_loadcnt");
    ASSERT_EQ(site.affected_owners.size(), 1u);
    EXPECT_EQ(site.affected_owners.front().entry, "test_kernel");
    EXPECT_TRUE(source_instruction_matches(context, 0, test::ordinary_load_words(scope, -4),
                                           "global_load_b32"));
    EXPECT_TRUE(
        source_instruction_matches(context, 20, test::ordinary_cache_words(scope), "global_inv"));
    const std::array<uint32_t, 1> wait = {test::kOrdinaryWaitLoadZero};
    EXPECT_TRUE(source_instruction_matches(context, 12, wait, "s_wait_loadcnt"));
    if (cdna5) {
      EXPECT_EQ(site.wait_members.back().offset, 32u);
      EXPECT_TRUE(source_instruction_matches(context, 32, wait, "s_wait_loadcnt"));
    }
    const FailureOr<OrdinaryAcquireSelection> selected =
        select_ordinary_acquire(found.value(), {}, error);
    ASSERT_TRUE(selected.succeeded()) << error.message;
    ASSERT_NE(selected.value().owner(), nullptr);
    EXPECT_EQ(selected.value().owner()->entry, "test_kernel");
    const FailureOr<OrdinaryAcquireSelection> exact = select_ordinary_acquire(
        found.value(), {.exact = selected.value(), .ordinal = SIZE_MAX}, error);
    ASSERT_TRUE(exact.succeeded()) << error.message;
    EXPECT_EQ(exact.value().site(), site);
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  }
}

TEST_P(FaultOrdinaryAcquire, OriginalMalformedAndUnqualifiedShapesNeverBecomeRawLoadSites) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const std::array<uint32_t, 3> load = test::ordinary_load_words();
  const std::array<uint32_t, 3> store = {0xee068004u, (2u << 18) | (7u << 23), 10u};
  const auto shape = [&](std::span<const uint32_t> access, std::span<const uint32_t> middle,
                         bool cache = true) {
    std::vector<uint32_t> words(access.begin(), access.end());
    words.insert(words.end(), middle.begin(), middle.end());
    if (cache) {
      words.insert(words.end(), test::kOrdinaryAcquireCache.begin(),
                   test::kOrdinaryAcquireCache.end());
      test::append_ordinary_invalidate_wait(words, fixture.arch);
    }
    return words;
  };
  const std::array<uint32_t, 1> wait = {test::kOrdinaryWaitLoadZero};
  const std::array<uint32_t, 4> intervening_store = {test::kOrdinaryWaitLoadZero, store[0],
                                                     store[1], store[2]};
  const std::array<uint32_t, 2> barrier = {test::kOrdinaryWaitLoadZero, 0xbf940000u};
  const std::array<uint32_t, 2> explicit_branch = {test::kOrdinaryWaitLoadZero, 0xbfa00000u};
  std::array<uint32_t, 3> malformed = load;
  malformed[0] |= 1u << 8;
  std::vector<std::vector<uint32_t>> rejected = {
      shape(load, {}),
      shape(load, wait, false),
      shape(load, intervening_store),
      shape(load, barrier),
      shape(load, explicit_branch),
      shape(test::ordinary_load_words(0), wait),
      shape(test::ordinary_load_words(1), wait),
      shape(malformed, wait),
      shape(store, wait),
  };
  // Exercise every reserved-padding region in the common modern raw form.
  for (const auto &[word_index, bit] :
       std::array<std::pair<size_t, uint32_t>, 3>{{{0, 22}, {1, 8}, {1, 31}}}) {
    std::array<uint32_t, 3> padded = load;
    padded[word_index] |= 1u << bit;
    rejected.push_back(shape(padded, wait));
  }
  for (size_t index = 0; index < rejected.size(); ++index) {
    SCOPED_TRACE(index);
    const std::vector<uint8_t> image = test::make_ordinary_words_elf(fixture, rejected[index]);
    const FaultMutationContext context(image);
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    // A malformed encoding can fail structural source admission before the
    // qualifier runs; either result must expose no qualified acquire load.
    if (found.succeeded()) {
      EXPECT_TRUE(found.value().sites().empty());
    }
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  }
}

TEST_P(FaultOrdinaryAcquire, LaterCacheDoesNotMakeTheFirstExactAssociationAmbiguous) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const FaultMutationContext context(test::make_ordinary_elf(fixture, 2, 0, false, true));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_EQ(found.value().sites().size(), 1u);
  ASSERT_EQ(found.value().sites().front().cache_members.size(), 1u);
  EXPECT_EQ(found.value().sites().front().cache_members.front().offset, 16u);
  const uint64_t second_cache_offset = fixture.arch == IsaFamily::Cdna5 ? 32 : 28;
  EXPECT_TRUE(source_instruction_matches(context, second_cache_offset, test::kOrdinaryAcquireCache,
                                         "global_inv"));
}

TEST_P(FaultOrdinaryAcquire, CacheAdmissionOrderAndAmbiguousContainersKeepOriginalBoundaries) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const uint64_t function_size = fixture.arch == IsaFamily::Cdna5 ? 36 : 32;
  const std::array<uint32_t, 3> load = test::ordinary_load_words();
  {
    SCOPED_TRACE("invalid native cache padding is rejected");
    const std::array<uint32_t, 3> padded_cache = {
        test::kOrdinaryAcquireCache[0] | (1u << 8) | (1u << 22),
        test::kOrdinaryAcquireCache[1] | (1u << 8) | (1u << 31), test::kOrdinaryAcquireCache[2]};
    std::vector<uint32_t> words(load.begin(), load.end());
    words.push_back(test::kOrdinaryWaitLoadZero);
    words.insert(words.end(), padded_cache.begin(), padded_cache.end());
    test::append_ordinary_invalidate_wait(words, fixture.arch);
    const std::vector<uint8_t> image = test::make_ordinary_words_elf(fixture, std::move(words));
    const FaultMutationContext context(image);
    ASSERT_TRUE(source_instruction_matches(context, 0, load, "global_load_b32"));
    ASSERT_TRUE(source_instruction_matches(context, 16, padded_cache, "global_inv"));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    EXPECT_TRUE(found.value().sites().empty());
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  }
  {
    SCOPED_TRACE("first single-cache metadata suppresses a later global_inv");
    // s_dcache_inv is a valid acquire association in the prototype, but its
    // ordinary mutation flag is false. A later global_inv cannot rescue it.
    constexpr std::array<uint32_t, 2> scalar_cache = {0xf4042000u, 0u};
    std::vector<uint32_t> words(load.begin(), load.end());
    words.push_back(test::kOrdinaryWaitLoadZero);
    words.insert(words.end(), scalar_cache.begin(), scalar_cache.end());
    words.push_back(test::kOrdinaryWaitLoadZero);
    words.insert(words.end(), test::kOrdinaryAcquireCache.begin(),
                 test::kOrdinaryAcquireCache.end());
    test::append_ordinary_invalidate_wait(words, fixture.arch);
    const std::vector<uint8_t> image = test::make_ordinary_words_elf(fixture, std::move(words));
    const FaultMutationContext context(image);
    ASSERT_TRUE(source_instruction_matches(context, 0, load, "global_load_b32"));
    ASSERT_TRUE(source_instruction_matches(context, 16, scalar_cache, "s_dcache_inv"));
    ASSERT_TRUE(source_instruction_matches(context, 28, test::kOrdinaryAcquireCache, "global_inv"));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    EXPECT_TRUE(found.value().sites().empty());
    EXPECT_TRUE(select_ordinary_acquire(found.value(), {}, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  }
  {
    SCOPED_TRACE("cache before load is not an acquire association");
    std::vector<uint32_t> words(test::kOrdinaryAcquireCache.begin(),
                                test::kOrdinaryAcquireCache.end());
    words.insert(words.end(), load.begin(), load.end());
    words.push_back(test::kOrdinaryWaitLoadZero);
    const std::vector<uint8_t> image = test::make_ordinary_words_elf(fixture, std::move(words));
    const FaultMutationContext context(image);
    ASSERT_TRUE(source_instruction_matches(context, 0, test::kOrdinaryAcquireCache, "global_inv"));
    ASSERT_TRUE(source_instruction_matches(context, 12, load, "global_load_b32"));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    EXPECT_TRUE(found.value().sites().empty());
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  }
  for (uint64_t alias_size : {4u, 8u, 28u}) {
    SCOPED_TRACE("overlapping explicit function extents are ambiguous");
    SCOPED_TRACE(alias_size);
    std::vector<uint8_t> image = test::make_ordinary_elf(fixture);
    ASSERT_TRUE(test::add_ordinary_function_symbol(image, 0, alias_size, "overlapping_alias"));
    const FaultMutationContext context(image);
    ASSERT_TRUE(has_function_range(context.source(), 0, function_size));
    ASSERT_TRUE(has_function_range(context.source(), 0, alias_size));
    ASSERT_TRUE(source_instruction_matches(context, 0, load, "global_load_b32"));
    ASSERT_TRUE(source_instruction_matches(context, 16, test::kOrdinaryAcquireCache, "global_inv"));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    EXPECT_TRUE(found.value().sites().empty());
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  }
  {
    SCOPED_TRACE("identical-bound aliases retain the actual container");
    std::vector<uint8_t> image = test::make_ordinary_elf(fixture);
    ASSERT_TRUE(test::add_ordinary_function_symbol(image, 0, function_size, "same_extent_alias"));
    const FaultMutationContext context(image);
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    ASSERT_EQ(found.value().sites().size(), 1u);
    EXPECT_EQ(found.value().sites().front().container_entry, 0u);
    EXPECT_EQ(found.value().sites().front().container_size, function_size);
    EXPECT_EQ(found.value().sites().front().container_name, "test_kernel");
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  }
}

TEST_P(FaultOrdinaryAcquire, ExactFallthroughCanJoinAnAdditionalCachePredecessor) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const bool cdna5 = fixture.arch == IsaFamily::Cdna5;
  const FaultMutationContext context(test::make_ordinary_fallthrough_elf(fixture));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_EQ(found.value().sites().size(), 1u);
  const OrdinaryAcquireSite &site = found.value().sites().front();
  EXPECT_EQ(site.offset, 4u);
  EXPECT_EQ(site.path, OrdinaryAcquirePath::ExactFallthroughJoin);
  ASSERT_EQ(site.cache_members.size(), 1u);
  EXPECT_EQ(site.cache_members.front().offset, 24u);
  ASSERT_EQ(site.wait_members.size(), cdna5 ? 2u : 1u);
  EXPECT_EQ(site.wait_members.front().offset, 16u);
  if (cdna5) {
    EXPECT_EQ(site.wait_members.back().offset, 36u);
  }
}

TEST_P(FaultOrdinaryAcquire, OriginalPollingLoopAndBoundedAddressBookkeepingAreRetained) {
  const bool cdna5 = GetParam().arch == IsaFamily::Cdna5;
  for (uint32_t prefix_words : {0u, 32u}) {
    SCOPED_TRACE(prefix_words);
    const FaultMutationContext context(test::make_ordinary_poll_elf(GetParam(), prefix_words));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    ASSERT_EQ(found.value().sites().size(), 1u);
    const OrdinaryAcquireSite &site = found.value().sites().front();
    EXPECT_EQ(site.offset, prefix_words * 4);
    EXPECT_EQ(site.path, OrdinaryAcquirePath::ExactSelfLoopExit);
    ASSERT_EQ(site.cache_members.size(), 1u);
    EXPECT_EQ(site.cache_members.front().offset, prefix_words * 4 + 40);
    ASSERT_EQ(site.wait_members.size(), cdna5 ? 2u : 1u);
    EXPECT_EQ(site.wait_members.front().offset, prefix_words * 4 + 12);
    if (cdna5) {
      EXPECT_EQ(site.wait_members.back().offset, prefix_words * 4 + 52);
    }
  }
  for (const std::vector<uint8_t> &image : {test::make_ordinary_poll_elf(GetParam(), 33),
                                            test::make_ordinary_poll_elf(GetParam(), 0, true)}) {
    const FaultMutationContext context(image);
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    EXPECT_TRUE(found.value().sites().empty());
  }
  // A wait in the polling-loop prefix does not witness the required wait
  // after the load. Replace the post-load wait with a nop independently.
  std::vector<uint8_t> prefix_wait = test::make_ordinary_poll_elf(GetParam(), 1);
  const AmdGpuCodeObject layout(prefix_wait.data(), prefix_wait.size());
  ASSERT_TRUE(layout.is_valid());
  const size_t text_file = layout.text_sections().front()->sectionOffset();
  const uint32_t wait = test::kOrdinaryWaitLoadZero;
  const uint32_t nop = build_s_nop(0, GetParam().arch).value();
  std::memcpy(prefix_wait.data() + text_file, &wait, sizeof(wait));
  std::memcpy(prefix_wait.data() + text_file + 16, &nop, sizeof(nop));
  const FaultMutationContext prefix_context(prefix_wait);
  FaultMutationError prefix_error;
  const FailureOr<OrdinaryAcquireInventory> prefix_found =
      discover_ordinary_acquires(prefix_context, "test_kernel", prefix_error);
  ASSERT_TRUE(prefix_found.succeeded()) << prefix_error.message;
  EXPECT_TRUE(prefix_found.value().sites().empty());
}

void check_polling_exit_wait(bool keep_body_wait,
                             const std::vector<OrdinaryAcquireMember> &expected_waits) {
  const std::span<const test::OrdinaryTargetCase> fixtures = test::kOrdinaryTargetCases;
  const std::span<const test::OrdinaryTargetCase>::iterator fixture =
      std::ranges::find_if(fixtures, [](const test::OrdinaryTargetCase &target) {
        return target.target == ROCJITSU_CODE_TARGET_GFX1201 && target.wave == 64;
      });
  ASSERT_NE(fixture, fixtures.end());
  std::vector<uint8_t> image = test::make_ordinary_poll_elf(*fixture);
  const AmdGpuCodeObject layout(image.data(), image.size());
  ASSERT_TRUE(layout.is_valid());
  ASSERT_EQ(layout.text_sections().size(), 1u);
  const Section &text = *layout.text_sections().front();
  ASSERT_GE(text.size(), 52u);
  uint8_t *code = image.data() + text.sectionOffset();
  if (!keep_body_wait) {
    const uint32_t nop = build_s_nop(0, fixture->arch).value();
    std::memcpy(code + 12, &nop, sizeof(nop));
    // The exit wait comes too late for the loop condition to read the load result in v1.
    const uint32_t compare_v0 = 0x7c9a0080u; // v_cmp_ne_u32_e32 vcc, 0, v0
    std::memcpy(code + 16, &compare_v0, sizeof(compare_v0));
  }
  const uint32_t exit_wait = test::kOrdinaryWaitLoadZero;
  std::memcpy(code + 24, &exit_wait, sizeof(exit_wait));

  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_EQ(found.value().sites().size(), 1u);
  const OrdinaryAcquireSite &site = found.value().sites().front();
  EXPECT_EQ(site.offset, 0u);
  EXPECT_EQ(site.instruction_size, 12u);
  EXPECT_EQ(site.form, "global_load_b32");
  EXPECT_EQ(site.raw_scope, 2u);
  EXPECT_EQ(site.path, OrdinaryAcquirePath::ExactSelfLoopExit);
  EXPECT_EQ(site.container_name, "test_kernel");
  ASSERT_EQ(site.affected_owners.size(), 1u);
  EXPECT_EQ(site.affected_owners.front().entry, "test_kernel");
  const std::vector<OrdinaryAcquireMember> expected_cache = {{40, 12, "global_inv"}};
  EXPECT_EQ(site.cache_members, expected_cache);
  EXPECT_EQ(site.wait_members, expected_waits);
}

TEST(FaultOrdinaryAcquirePolling, ExitWaitAloneQualifiesTheLoopLoad) {
  check_polling_exit_wait(false, {{24, 4, "s_wait_loadcnt"}});
}

TEST(FaultOrdinaryAcquirePolling, BodyAndExitWaitsAreRecordedInPathOrder) {
  check_polling_exit_wait(true, {{12, 4, "s_wait_loadcnt"}, {24, 4, "s_wait_loadcnt"}});
}

TEST_P(FaultOrdinaryAcquire, WaitAndGapBoundsMatchTheOriginalQualifier) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  for (size_t nops : {15u, 16u}) {
    const std::array<uint32_t, 3> load = test::ordinary_load_words();
    std::vector<uint32_t> words(load.begin(), load.end());
    words.push_back(test::kOrdinaryWaitLoadZero);
    words.insert(words.end(), nops, build_s_nop(0, fixture.arch).value());
    words.insert(words.end(), test::kOrdinaryAcquireCache.begin(),
                 test::kOrdinaryAcquireCache.end());
    test::append_ordinary_invalidate_wait(words, fixture.arch);
    const FaultMutationContext context(test::make_ordinary_words_elf(fixture, std::move(words)));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    EXPECT_EQ(found.value().sites().size(), nops == 15 ? 1u : 0u);
  }
  // ALU dependency waits do not guarantee completion of the global load.
  std::vector<uint32_t> words = test::ordinary_acquire_words(fixture.arch);
  words[3] = 0xbf88ff9eu; // s_wait_alu
  const FaultMutationContext context(test::make_ordinary_words_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  EXPECT_TRUE(found.value().sites().empty());
}

TEST_P(FaultOrdinaryAcquire, InvalidateScopeFollowsTargetCoverageAndUsesNativeEncoding) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  for (uint32_t load_scope : {2u, 3u}) {
    const uint32_t minimum_cache_scope = fixture.arch == IsaFamily::Cdna5 ? 1 : load_scope;
    for (uint32_t cache_scope : {0u, 1u, 2u, 3u}) {
      SCOPED_TRACE(load_scope);
      SCOPED_TRACE(cache_scope);
      const std::array<uint32_t, 3> load = test::ordinary_load_words(load_scope);
      const std::array<uint32_t, 3> cache = test::ordinary_cache_words(cache_scope);
      std::vector<uint32_t> words(load.begin(), load.end());
      words.push_back(test::kOrdinaryWaitLoadZero);
      words.insert(words.end(), cache.begin(), cache.end());
      test::append_ordinary_invalidate_wait(words, fixture.arch);
      const FaultMutationContext context(test::make_ordinary_words_elf(fixture, words));
      ASSERT_TRUE(source_instruction_matches(context, 16, cache, "global_inv"));
      FaultMutationError error;
      const FailureOr<OrdinaryAcquireInventory> found =
          discover_ordinary_acquires(context, "test_kernel", error);
      ASSERT_TRUE(found.succeeded()) << error.message;
      EXPECT_EQ(found.value().sites().size(), cache_scope >= minimum_cache_scope ? 1u : 0u);
    }
  }
  // The old fixture decoded as global_inv but was not a native cache encoding.
  std::vector<uint32_t> words = test::ordinary_acquire_words(fixture.arch);
  words[4] = 0xee0ac000u;
  const FaultMutationContext context(test::make_ordinary_words_elf(GetParam(), words));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  EXPECT_TRUE(found.value().sites().empty());
}

TEST_P(FaultOrdinaryAcquire, ShaderEngineInvalidateQualifiesOnlyOnCdna5) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  for (uint32_t load_scope : {2u, 3u}) {
    SCOPED_TRACE(load_scope);
    const std::array<uint32_t, 3> load = test::ordinary_load_words(load_scope);
    const std::array<uint32_t, 3> cache = test::ordinary_cache_words(1);
    std::vector<uint32_t> words(load.begin(), load.end());
    words.push_back(test::kOrdinaryWaitLoadZero);
    words.insert(words.end(), cache.begin(), cache.end());
    words.push_back(test::kOrdinaryWaitLoadZero);
    const FaultMutationContext context(test::make_ordinary_words_elf(fixture, words));
    ASSERT_TRUE(source_instruction_matches(context, 0, load, "global_load_b32"));
    ASSERT_TRUE(source_instruction_matches(context, 16, cache, "global_inv"));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    // GFX12.5 allows SE invalidate for Device/System acquire when MTYPE NC is
    // unused. gfx1250 and gfx1251 do not use NC. RDNA4 still needs coverage.
    EXPECT_EQ(found.value().sites().size(), fixture.arch == IsaFamily::Cdna5 ? 1u : 0u);
    if (!found.value().sites().empty()) {
      EXPECT_EQ(found.value().sites().front().raw_scope, load_scope);
      EXPECT_EQ(found.value().sites().front().cache_members.front().offset, 16u);
    }
  }
}

TEST_P(FaultOrdinaryAcquire, Cdna5RequiresInvalidateCompletionBeforeFollowingMemory) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const bool cdna5 = fixture.arch == IsaFamily::Cdna5;
  const std::array<uint32_t, 3> load = test::ordinary_load_words();
  // Load into a different register from a different address after the invalidate.
  constexpr std::array<uint32_t, 3> following_load = {0xee050006u, 0x00080008u, 12u};
  struct TrailingSequence {
    std::vector<uint32_t> words;
    std::optional<OrdinaryAcquireMember> completion;
  };
  const uint32_t nop = build_s_nop(0, fixture.arch).value();
  std::vector<uint32_t> at_bound(16, nop);
  at_bound.push_back(test::kOrdinaryWaitLoadZero);
  std::vector<uint32_t> beyond_bound(17, nop);
  beyond_bound.push_back(test::kOrdinaryWaitLoadZero);
  const std::array<TrailingSequence, 8> trailing_sequences = {{
      {.words = {}, .completion = std::nullopt},
      // LOADcnt 1 can leave the invalidate outstanding. DSCNT 0 cannot wait for it.
      {.words = {0xbfc00001u}, .completion = std::nullopt},
      {.words = {0xbfc60000u}, .completion = std::nullopt},
      {.words = {0xbfa00000u, test::kOrdinaryWaitLoadZero}, .completion = std::nullopt},
      {.words = {test::kOrdinaryDelay, test::kOrdinaryWaitLoadZero},
       .completion =
           OrdinaryAcquireMember{.offset = 32, .instruction_size = 4, .form = "s_wait_loadcnt"}},
      {.words = {0xbfc80001u},
       .completion = OrdinaryAcquireMember{.offset = 28,
                                           .instruction_size = 4,
                                           .form = "s_wait_loadcnt_dscnt"}},
      {.words = std::move(at_bound),
       .completion =
           OrdinaryAcquireMember{.offset = 92, .instruction_size = 4, .form = "s_wait_loadcnt"}},
      {.words = std::move(beyond_bound), .completion = std::nullopt},
  }};
  for (size_t index = 0; index < trailing_sequences.size(); ++index) {
    SCOPED_TRACE(index);
    const TrailingSequence &suffix = trailing_sequences[index];
    std::vector<uint32_t> words(load.begin(), load.end());
    words.push_back(test::kOrdinaryWaitLoadZero);
    words.insert(words.end(), test::kOrdinaryAcquireCache.begin(),
                 test::kOrdinaryAcquireCache.end());
    words.insert(words.end(), suffix.words.begin(), suffix.words.end());
    const uint64_t next_load_offset = 28 + suffix.words.size() * sizeof(uint32_t);
    words.insert(words.end(), following_load.begin(), following_load.end());
    words.push_back(test::kOrdinaryWaitLoadZero);
    const FaultMutationContext context(test::make_ordinary_words_elf(fixture, words));
    ASSERT_TRUE(
        source_instruction_matches(context, next_load_offset, following_load, "global_load_b32"));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    const bool qualified = !cdna5 || suffix.completion.has_value();
    EXPECT_EQ(found.value().sites().size(), qualified ? 1u : 0u);
    if (!found.value().sites().empty() && qualified) {
      const OrdinaryAcquireSite &site = found.value().sites().front();
      EXPECT_EQ(site.offset, 0u);
      ASSERT_EQ(site.wait_members.size(), cdna5 ? 2u : 1u);
      EXPECT_EQ(site.wait_members.front().offset, 12u);
      if (cdna5) {
        const OrdinaryAcquireMember &expected = *suffix.completion;
        EXPECT_EQ(site.wait_members.back(), expected);
        const std::array<uint32_t, 1> wait = {
            suffix.words[(expected.offset - 28) / sizeof(uint32_t)]};
        EXPECT_TRUE(source_instruction_matches(context, expected.offset, wait, expected.form));
      }
    }
  }
}

TEST_P(FaultOrdinaryAcquire, IncompleteCdna5InvalidateDoesNotTakeFirstOrdinal) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const bool cdna5 = fixture.arch == IsaFamily::Cdna5;
  const std::array<uint32_t, 3> first_load = test::ordinary_load_words();
  const std::array<uint32_t, 3> second_load = test::ordinary_load_words(2, 4);
  std::vector<uint32_t> words(first_load.begin(), first_load.end());
  words.push_back(test::kOrdinaryWaitLoadZero);
  words.insert(words.end(), test::kOrdinaryAcquireCache.begin(), test::kOrdinaryAcquireCache.end());
  words.insert(words.end(), second_load.begin(), second_load.end());
  words.push_back(test::kOrdinaryWaitLoadZero);
  words.insert(words.end(), test::kOrdinaryAcquireCache.begin(), test::kOrdinaryAcquireCache.end());
  words.push_back(test::kOrdinaryWaitLoadZero);
  const FaultMutationContext context(test::make_ordinary_words_elf(fixture, words));
  ASSERT_TRUE(source_instruction_matches(context, 0, first_load, "global_load_b32"));
  ASSERT_TRUE(source_instruction_matches(context, 28, second_load, "global_load_b32"));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  EXPECT_EQ(found.value().sites().size(), cdna5 ? 1u : 2u);
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(found.value(), {}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  const OrdinaryAcquireSite &site = selected.value().site();
  EXPECT_EQ(site.offset, cdna5 ? 28u : 0u);
  EXPECT_EQ(site.byte_offset, cdna5 ? 4 : 0);
  ASSERT_EQ(site.wait_members.size(), cdna5 ? 2u : 1u);
  EXPECT_EQ(site.wait_members.front().offset, cdna5 ? 40u : 12u);
  if (cdna5) {
    EXPECT_EQ(site.wait_members.back().offset, 56u);
    const std::array<uint32_t, 1> wait = {test::kOrdinaryWaitLoadZero};
    EXPECT_TRUE(source_instruction_matches(context, 56, wait, "s_wait_loadcnt"));
  }
}

TEST_P(FaultOrdinaryAcquire, InvalidateCompletionCanFollowAnExactFallthrough) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const bool cdna5 = fixture.arch == IsaFamily::Cdna5;
  // The entry's skip branch makes the final wait a separate block leader.
  std::vector<uint32_t> words{test::ordinary_vccz_branch(7, fixture.arch)};
  const std::vector<uint32_t> acquire = test::ordinary_acquire_words(fixture.arch);
  words.insert(words.end(), acquire.begin(), acquire.end());
  if (!cdna5) {
    words.push_back(test::kOrdinaryWaitLoadZero);
  }
  words.push_back(build_s_endpgm(fixture.arch).value());
  ASSERT_EQ(words.size() * sizeof(uint32_t), 40u);
  for (bool split_completion : {false, true}) {
    if (split_completion && !cdna5) {
      continue;
    }
    SCOPED_TRACE(split_completion);
    std::vector<uint8_t> image = test::make_amdgpu_kernel_elf(
        words, 0, 3, fixture.machine, 3, 0, false, false, false, false, fixture.wave == 32);
    image[EI_DATA] = ELFDATA2LSB;
    image[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V5;
    ASSERT_TRUE(
        test::add_ordinary_function_symbol(image, 0, split_completion ? 32 : 40, "test_kernel"));
    if (split_completion) {
      ASSERT_TRUE(test::add_ordinary_function_symbol(image, 32, 8, "completion_helper"));
    }
    const FaultMutationContext context(image);
    ASSERT_TRUE(has_function_range(context.source(), 0, split_completion ? 32 : 40));
    if (split_completion) {
      ASSERT_TRUE(has_function_range(context.source(), 32, 8));
    }
    const std::array<uint32_t, 1> wait = {test::kOrdinaryWaitLoadZero};
    ASSERT_TRUE(source_instruction_matches(context, 32, wait, "s_wait_loadcnt"));
    const std::shared_ptr<const AmdGpuCodeObject> ownership_source =
        std::make_shared<AmdGpuCodeObject>(image.data(), image.size());
    std::string ownership_error;
    const FailureOr<KernelOwnership> ownership =
        KernelOwnership::build(ownership_source, fixture.target, ownership_error);
    ASSERT_TRUE(ownership.succeeded()) << ownership_error;
    const std::optional<std::span<const KernelExecutionOwner>> cache_owners =
        ownership.value().owners_at(20);
    const std::optional<std::span<const KernelExecutionOwner>> wait_owners =
        ownership.value().owners_at(32);
    ASSERT_TRUE(cache_owners);
    ASSERT_TRUE(wait_owners);
    ASSERT_EQ(cache_owners->size(), 1u);
    ASSERT_EQ(wait_owners->size(), 1u);
    EXPECT_EQ(cache_owners->front(), wait_owners->front());
    const std::optional<KernelOwnerFlow> flow = ownership.value().owner_flow(0);
    ASSERT_TRUE(flow);
    const std::span<BasicBlock *const>::iterator block =
        std::ranges::find(flow->blocks, 4u, &BasicBlock::start_offset);
    ASSERT_NE(block, flow->blocks.end());
    ASSERT_EQ((*block)->end_offset(), 32u);
    ASSERT_FALSE((*block)->has_terminator());
    ASSERT_EQ((*block)->successors().size(), 1u);
    EXPECT_EQ((*block)->successors().front()->start_offset(), 32u);

    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    ASSERT_EQ(found.value().sites().size(), split_completion ? 0u : 1u);
    if (split_completion) {
      continue;
    }
    const OrdinaryAcquireSite &site = found.value().sites().front();
    EXPECT_EQ(site.offset, 4u);
    ASSERT_EQ(site.wait_members.size(), cdna5 ? 2u : 1u);
    EXPECT_EQ(site.wait_members.front().offset, 16u);
    EXPECT_EQ(site.wait_members.back().offset, cdna5 ? 32u : 16u);
  }
}

TEST_P(FaultOrdinaryAcquire, OnlyLoadCompletionWaitsBecomeAcquireMembers) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const bool cdna5 = fixture.arch == IsaFamily::Cdna5;
  // llvm-mc literals: loadcnt, dscnt, ALU, and combined loadcnt/dscnt waits.
  for (uint32_t wait : {0xbfc00000u, 0xbfc00001u, 0xbfc60000u, 0xbf88ff9eu, 0xbfc80000u,
                        0xbfc80001u, 0xbfc80100u}) {
    SCOPED_TRACE(wait);
    std::vector<uint32_t> words = test::ordinary_acquire_words(fixture.arch);
    words[3] = wait;
    const FaultMutationContext context(test::make_ordinary_words_elf(fixture, words));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    const bool completes_load = wait == 0xbfc00000u || wait == 0xbfc80000u || wait == 0xbfc80001u;
    ASSERT_EQ(found.value().sites().size(), completes_load ? 1u : 0u);
    if (completes_load) {
      const OrdinaryAcquireSite &site = found.value().sites().front();
      ASSERT_EQ(site.wait_members.size(), cdna5 ? 2u : 1u);
      EXPECT_EQ(site.wait_members.front().offset, 12u);
      if (cdna5) {
        EXPECT_EQ(site.wait_members.back().offset, 28u);
      }
    }
  }
  std::vector<uint32_t> words = test::ordinary_acquire_words(fixture.arch);
  words.insert(words.begin() + 3, 0xbfc60000u);
  const FaultMutationContext context(test::make_ordinary_words_elf(fixture, words));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_EQ(found.value().sites().size(), 1u);
  const OrdinaryAcquireSite &site = found.value().sites().front();
  ASSERT_EQ(site.wait_members.size(), cdna5 ? 2u : 1u);
  EXPECT_EQ(site.wait_members.front().offset, 16u);
  if (cdna5) {
    EXPECT_EQ(site.wait_members.back().offset, 32u);
  }
}

TEST_P(FaultOrdinaryAcquire, IncompleteAcquiresDoNotShiftQualifiedOrdinals) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  std::vector<uint32_t> words = test::ordinary_acquire_words(fixture.arch);
  // Device load followed by an invalidate narrower than the target requires.
  words[5] = fixture.arch == IsaFamily::Cdna5 ? 0 : 1u << 18;
  std::vector<uint32_t> outstanding = test::ordinary_acquire_words(fixture.arch);
  outstanding[3] = 0xbfc00001u;
  words.insert(words.end(), outstanding.begin(), outstanding.end());
  const uint64_t expected_offset = words.size() * sizeof(uint32_t);
  const std::vector<uint32_t> qualified = test::ordinary_acquire_words(fixture.arch);
  words.insert(words.end(), qualified.begin(), qualified.end());
  const FaultMutationContext context(test::make_ordinary_words_elf(fixture, words));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_EQ(found.value().sites().size(), 1u);
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(found.value(), {}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  EXPECT_EQ(selected.value().site().offset, expected_offset);
}

TEST_P(FaultOrdinaryAcquire, OrdinalsCountOnlyQualifiedLoadsAndExactNeverFallsBack) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const uint64_t sequence_size = fixture.arch == IsaFamily::Cdna5 ? 32 : 28;
  std::vector<uint32_t> words;
  for (uint32_t scope : {0u, 2u, 3u}) {
    const std::vector<uint32_t> sequence = test::ordinary_acquire_words(fixture.arch, scope);
    words.insert(words.end(), sequence.begin(), sequence.end());
  }
  const FaultMutationContext context(test::make_ordinary_words_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_EQ(found.value().sites().size(), 2u);
  for (size_t ordinal : {0u, 1u}) {
    const FailureOr<OrdinaryAcquireSelection> selected =
        select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = ordinal}, error);
    ASSERT_TRUE(selected.succeeded()) << error.message;
    EXPECT_EQ(selected.value().site().offset, sequence_size * (ordinal + 1));
    const FailureOr<OrdinaryAcquireSelection> exact = select_ordinary_acquire(
        found.value(), {.exact = selected.value(), .ordinal = SIZE_MAX}, error);
    ASSERT_TRUE(exact.succeeded()) << error.message;
    EXPECT_EQ(exact.value().site(), selected.value().site());
  }
  EXPECT_TRUE(select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 2}, error)
                  .failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::OrdinalOutOfRange);
  EXPECT_TRUE(select_ordinary_acquire(found.value(),
                                      {.exact = OrdinaryAcquireSelection{}, .ordinal = 0}, error)
                  .failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
  EXPECT_TRUE(discover_ordinary_acquires(context, "test_", error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
}

TEST_P(FaultOrdinaryAcquire, InterveningDecodedMemoryLoadDoesNotTakeFirstOrdinal) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const bool cdna5 = fixture.arch == IsaFamily::Cdna5;
  // TheRock llvm-mc confirms both literal encodings. The model decoder sets
  // their AMDGPU memory kind even without the legacy is_memory_op() flag.
  constexpr std::array<uint32_t, 3> tensor_load = {0xd0710001, 0x7c000000, 0x7c7c0c00};
  constexpr std::array<uint32_t, 3> image_load = {0xe4460006, 0x00001001, 0x00070605};
  const std::array<uint32_t, 3> &memory = cdna5 ? tensor_load : image_load;
  const std::string_view mnemonic = cdna5 ? "tensor_load_to_lds" : "image_msaa_load";
  const std::vector<uint32_t> first = test::ordinary_acquire_words(fixture.arch);
  const std::vector<uint32_t> second = test::ordinary_acquire_words(fixture.arch, 2, 4);
  const std::array<uint32_t, 3> nops = {build_s_nop(0, fixture.arch).value(),
                                        build_s_nop(0, fixture.arch).value(),
                                        build_s_nop(0, fixture.arch).value()};
  const uint64_t second_offset = cdna5 ? 44 : 40;
  for (uint64_t memory_offset : {16u, 28u}) {
    if (!cdna5 && memory_offset == 28) {
      continue;
    }
    SCOPED_TRACE(memory_offset);
    const std::unique_ptr<Decoder> decoder =
        Decoder::create(default_isa_target_registry(), fixture.target);
    ASSERT_NE(decoder, nullptr);
    const DecodeResult decoded = decoder->decode_window(memory, memory_offset);
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_EQ(decoded.value()->mnemonic(), mnemonic);
    EXPECT_EQ(decoded.value()->amdgpu_memory_kind(), amdgpu::MemoryKind::Load);
    for (bool has_memory : {false, true}) {
      SCOPED_TRACE(has_memory);
      const std::array<uint32_t, 3> &middle = has_memory ? memory : nops;
      std::vector<uint32_t> words = first;
      words.insert(words.begin() + memory_offset / sizeof(uint32_t), middle.begin(), middle.end());
      words.insert(words.end(), second.begin(), second.end());
      const FaultMutationContext context(test::make_ordinary_words_elf(fixture, std::move(words)));
      if (has_memory) {
        ASSERT_TRUE(source_instruction_matches(context, memory_offset, middle, mnemonic));
      } else {
        for (size_t index = 0; index < nops.size(); ++index) {
          ASSERT_TRUE(source_instruction_matches(context, memory_offset + index * sizeof(uint32_t),
                                                 std::span(nops).subspan(index, 1), "s_nop"));
        }
      }
      ASSERT_TRUE(source_instruction_matches(context, second_offset,
                                             test::ordinary_load_words(2, 4), "global_load_b32"));
      FaultMutationError error;
      const FailureOr<OrdinaryAcquireInventory> found =
          discover_ordinary_acquires(context, "test_kernel", error);
      ASSERT_TRUE(found.succeeded()) << error.message;
      EXPECT_EQ(found.value().sites().size(), has_memory ? 1u : 2u);
      const FailureOr<OrdinaryAcquireSelection> selected =
          select_ordinary_acquire(found.value(), {}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      EXPECT_EQ(selected.value().site().offset, has_memory ? second_offset : 0);
      EXPECT_EQ(selected.value().site().byte_offset, has_memory ? 4 : 0);
    }
  }
}

TEST_P(FaultOrdinaryAcquire, OnlyCallsInsideTheAcquirePathDisqualifyTheLoad) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const bool cdna5 = fixture.arch == IsaFamily::Cdna5;
  const uint32_t nop = build_s_nop(0, fixture.arch).value();
  const uint32_t end = build_s_endpgm(fixture.arch).value();
  const uint32_t ret = build_s_setpc_b64(30, fixture.arch).value();
  const std::vector<uint32_t> first = test::ordinary_acquire_words(fixture.arch);
  const std::vector<uint32_t> second = test::ordinary_acquire_words(fixture.arch, 2, 4);
  const uint64_t second_offset = cdna5 ? 40 : 36;
  struct CallPlacement {
    uint64_t offset;
    uint32_t preceding_word;
    bool interrupts_acquire;
  };
  const uint64_t after_acquire = cdna5 ? 36 : 32;
  const std::array<CallPlacement, 4> placements = {{
      {.offset = after_acquire, .preceding_word = nop, .interrupts_acquire = false},
      {.offset = after_acquire,
       .preceding_word = build_s_branch(0, fixture.arch).value(),
       .interrupts_acquire = false},
      {.offset = 20, .preceding_word = nop, .interrupts_acquire = true},
      {.offset = 32, .preceding_word = nop, .interrupts_acquire = true},
  }};
  for (size_t index = 0; index < (cdna5 ? placements.size() : 3u); ++index) {
    SCOPED_TRACE(index);
    const CallPlacement &placement = placements[index];
    std::vector<uint32_t> words = first;
    const size_t call_word = placement.offset / sizeof(uint32_t);
    words.insert(words.begin() + call_word - 1, {placement.preceding_word, 0});
    words.insert(words.end(), second.begin(), second.end());
    words.push_back(end);
    const uint64_t helper_offset = words.size() * sizeof(uint32_t);
    const int16_t displacement = static_cast<int16_t>(words.size() - call_word - 1);
    const uint32_t call = build_s_call_b64(30, displacement, fixture.arch).value();
    words[call_word] = call;
    words.push_back(ret);
    std::vector<uint8_t> image = test::make_amdgpu_kernel_elf(
        words, 0, 3, fixture.machine, 3, 0, false, false, false, false, fixture.wave == 32);
    image[EI_DATA] = ELFDATA2LSB;
    image[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V5;
    ASSERT_TRUE(test::add_ordinary_function_symbol(image, 0, helper_offset, "test_kernel"));
    ASSERT_TRUE(test::add_ordinary_function_symbol(image, helper_offset, 4, "returning_helper"));
    const FaultMutationContext context(image);
    const std::array<uint32_t, 1> call_words = {call};
    const std::string_view call_form = cdna5 ? "s_call_i64" : "s_call_b64";
    ASSERT_TRUE(source_instruction_matches(context, placement.offset, call_words, call_form));
    ASSERT_TRUE(source_instruction_matches(context, second_offset, test::ordinary_load_words(2, 4),
                                           "global_load_b32"));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    EXPECT_EQ(found.value().sites().size(), placement.interrupts_acquire ? 1u : 2u);
    const FailureOr<OrdinaryAcquireSelection> selected =
        select_ordinary_acquire(found.value(), {}, error);
    ASSERT_TRUE(selected.succeeded()) << error.message;
    EXPECT_EQ(selected.value().site().offset, placement.interrupts_acquire ? second_offset : 0);
    EXPECT_EQ(selected.value().site().byte_offset, placement.interrupts_acquire ? 4 : 0);
  }
}

TEST_P(FaultOrdinaryAcquire, UnknownSharedKernelReportsDescriptorNames) {
  const FaultMutationContext context(test::make_shared_ordinary_elf(GetParam()));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel0", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_EQ(found.value().sites().size(), 1u);
  ASSERT_EQ(found.value().sites().front().affected_owners.size(), 2u);

  EXPECT_TRUE(discover_ordinary_acquires(context, "test_kernel", error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
  EXPECT_NE(error.message.find("test_kernel0"), std::string::npos) << error.message;
  EXPECT_NE(error.message.find("test_kernel1"), std::string::npos) << error.message;
}

TEST_P(FaultOrdinaryAcquire, GenuineSharedHelperContainerKeepsBothOwnersAndExactIdentity) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const uint64_t function_size = fixture.arch == IsaFamily::Cdna5 ? 36 : 32;
  const std::vector<uint8_t> image = test::make_shared_ordinary_elf(fixture);
  ASSERT_FALSE(image.empty());
  const FaultMutationContext context(image);
  ASSERT_TRUE(has_function_range(context.source(), 512, function_size));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> first =
      discover_ordinary_acquires(context, "test_kernel0", error);
  ASSERT_TRUE(first.succeeded()) << error.message;
  const FailureOr<OrdinaryAcquireInventory> second =
      discover_ordinary_acquires(context, "test_kernel1", error);
  ASSERT_TRUE(second.succeeded()) << error.message;
  ASSERT_EQ(first.value().sites().size(), 1u);
  ASSERT_EQ(second.value().sites().size(), 1u);
  const OrdinaryAcquireSite &site = first.value().sites().front();
  EXPECT_EQ(site.offset, 512u);
  EXPECT_EQ(site.container_entry, 512u);
  EXPECT_EQ(site.container_size, function_size);
  EXPECT_EQ(site.container_name, "function@512");
  ASSERT_EQ(site.cache_members.size(), 1u);
  EXPECT_EQ(site.cache_members.front().offset, 528u);
  ASSERT_EQ(site.affected_owners.size(), 2u);
  EXPECT_EQ(site.affected_owners[0].entry, "test_kernel0");
  EXPECT_EQ(site.affected_owners[1].entry, "test_kernel1");
  EXPECT_EQ(site, second.value().sites().front());
  EXPECT_TRUE(
      source_instruction_matches(context, 512, test::ordinary_load_words(), "global_load_b32"));
  EXPECT_TRUE(source_instruction_matches(context, 528, test::kOrdinaryAcquireCache, "global_inv"));
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(first.value(), {}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  const FailureOr<OrdinaryAcquireSelection> other = select_ordinary_acquire(
      second.value(), {.exact = selected.value(), .ordinal = SIZE_MAX}, error);
  ASSERT_TRUE(other.succeeded()) << error.message;
  ASSERT_NE(other.value().owner(), nullptr);
  EXPECT_EQ(other.value().owner()->entry, "test_kernel1");
  EXPECT_TRUE(std::ranges::equal(context.image(), image));
}

TEST_P(FaultOrdinaryAcquire, ZeroSizedKernelAndSharedHelperKeepOriginalAcquireQualification) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const uint64_t function_size = fixture.arch == IsaFamily::Cdna5 ? 36 : 32;
  for (bool shared : {false, true}) {
    SCOPED_TRACE(shared);
    std::vector<uint8_t> image =
        shared ? test::make_shared_ordinary_elf(fixture) : test::make_ordinary_elf(fixture);
    const uint64_t entry = shared ? 512 : 0;
    ASSERT_TRUE(test::zero_ordinary_function_size(image, entry));
    const FaultMutationContext context(image);
    EXPECT_FALSE(has_function_range(context.source(), entry, function_size));
    const std::vector<TextFunctionSymbolExtent> extents =
        discover_text_function_symbol_extents(context.source());
    const auto extent =
        std::ranges::find_if(extents, [&](const TextFunctionSymbolExtent &candidate) {
          return candidate.range.start_offset == entry && candidate.range.size == function_size;
        });
    ASSERT_NE(extent, extents.end());
    EXPECT_TRUE(extent->inferred_from_zero);
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, shared ? "test_kernel0" : "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    ASSERT_EQ(found.value().sites().size(), 1u);
    const OrdinaryAcquireSite &site = found.value().sites().front();
    EXPECT_EQ(site.offset, entry);
    EXPECT_EQ(site.container_entry, entry);
    EXPECT_EQ(site.container_size, function_size);
    EXPECT_EQ(site.container_name, shared ? "function@512" : "test_kernel");
    ASSERT_EQ(site.cache_members.size(), 1u);
    EXPECT_EQ(site.cache_members.front().offset, entry + 16);
    EXPECT_EQ(site.affected_owners.size(), shared ? 2u : 1u);
    if (shared) {
      const FailureOr<OrdinaryAcquireInventory> other =
          discover_ordinary_acquires(context, "test_kernel1", error);
      ASSERT_TRUE(other.succeeded()) << error.message;
      ASSERT_EQ(other.value().sites().size(), 1u);
      EXPECT_EQ(other.value().sites().front(), site);
      const FailureOr<OrdinaryAcquireSelection> selected =
          select_ordinary_acquire(found.value(), {}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      EXPECT_TRUE(select_ordinary_acquire(other.value(),
                                          {.exact = selected.value(), .ordinal = SIZE_MAX}, error)
                      .succeeded())
          << error.message;
    }
    EXPECT_TRUE(std::ranges::equal(context.image(), image));
  }
}

TEST_P(FaultOrdinaryAcquire, UnrelatedOwnerAndEndpointOwnerMismatchCannotQualifySharedLoad) {
  const FaultMutationContext context(test::make_shared_ordinary_elf(GetParam(), false));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> owner =
      discover_ordinary_acquires(context, "test_kernel0", error);
  ASSERT_TRUE(owner.succeeded()) << error.message;
  ASSERT_EQ(owner.value().sites().size(), 1u);
  const FailureOr<OrdinaryAcquireInventory> unrelated =
      discover_ordinary_acquires(context, "test_kernel1", error);
  ASSERT_TRUE(unrelated.succeeded()) << error.message;
  EXPECT_TRUE(unrelated.value().sites().empty());
  EXPECT_TRUE(select_ordinary_acquire(unrelated.value(), {}, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(owner.value(), {}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  EXPECT_TRUE(
      select_ordinary_acquire(unrelated.value(), {.exact = selected.value(), .ordinal = 0}, error)
          .failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);

  const FaultMutationContext mismatch(test::make_shared_ordinary_elf(GetParam(), true, true));
  const FailureOr<OrdinaryAcquireInventory> mismatched =
      discover_ordinary_acquires(mismatch, "test_kernel0", error);
  ASSERT_TRUE(mismatched.succeeded()) << error.message;
  EXPECT_TRUE(mismatched.value().sites().empty());
}

TEST(FaultOrdinaryAcquireIdentity, SnapshotForeignContextAndExpiredMetadataAreIndependent) {
  std::vector<uint8_t> input = test::make_ordinary_elf(test::kOrdinaryTargetCases.front());
  const std::vector<uint8_t> pristine = input;
  const FaultMutationContext context(input), foreign(input);
  input[0] = 0;
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  const FailureOr<OrdinaryAcquireInventory> foreign_found =
      discover_ordinary_acquires(foreign, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_TRUE(foreign_found.succeeded()) << error.message;
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(found.value(), {}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  EXPECT_TRUE(select_ordinary_acquire(foreign_found.value(),
                                      {.exact = selected.value(), .ordinal = 0}, error)
                  .failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
  EXPECT_TRUE(std::ranges::equal(context.image(), pristine));

  std::optional<OrdinaryAcquireInventory> expired_inventory;
  std::optional<OrdinaryAcquireSelection> expired_selection;
  {
    const FaultMutationContext temporary(
        test::make_shared_ordinary_elf(test::kOrdinaryTargetCases.front()));
    const FailureOr<OrdinaryAcquireInventory> inventory =
        discover_ordinary_acquires(temporary, "test_kernel0", error);
    ASSERT_TRUE(inventory.succeeded()) << error.message;
    const FailureOr<OrdinaryAcquireSelection> exact =
        select_ordinary_acquire(inventory.value(), {}, error);
    ASSERT_TRUE(exact.succeeded()) << error.message;
    expired_inventory = inventory.value();
    expired_selection = exact.value();
  }
  EXPECT_EQ(expired_inventory->sites().front().form, "global_load_b32");
  EXPECT_EQ(expired_selection->site().container_name, "function@512");
  EXPECT_EQ(expired_selection->site().cache_members.front().form, "global_inv");
  EXPECT_TRUE(select_ordinary_acquire(*expired_inventory, {}, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
}

TEST(FaultOrdinaryAcquireIdentity,
     TargetsWithoutAnAcquireProfileAndDefaultInventoryFailExplicitly) {
  std::vector<uint8_t> image = test::make_amdgpu_kernel_elf(
      {build_s_endpgm(IsaFamily::Cdna2).value()}, 0, 3, EF_AMDGPU_MACH_AMDGCN_GFX90A);
  image[EI_DATA] = ELFDATA2LSB;
  image[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V5;
  const FaultMutationContext context(image);
  FaultMutationError error;
  EXPECT_TRUE(discover_ordinary_acquires(context, "test_kernel", error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedTarget);
  EXPECT_TRUE(select_ordinary_acquire({}, {}, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
}

TEST_P(FaultOrdinaryAcquire, ExactFallthroughCanCrossAFunctionBoundaryBeforeInvalidate) {
  const test::OrdinaryTargetCase &fixture = GetParam();
  const bool cdna5 = fixture.arch == IsaFamily::Cdna5;
  const uint32_t nop = build_s_nop(0, fixture.arch).value();
  const std::array<uint32_t, 3> load = test::ordinary_load_words();
  const std::vector<uint32_t> later_acquire = test::ordinary_acquire_words(fixture.arch, 2, 4);
  const uint64_t later_load_offset = cdna5 ? 44 : 40;
  const uint64_t text_end = cdna5 ? 80 : 72;
  constexpr uint64_t kBranchOffset = 20;
  constexpr uint64_t kBoundaryOffset = 24;
  // The entry branch makes byte 24 a block leader. Both fallthrough cases
  // have identical instructions and differ only in function symbols.
  std::vector<uint32_t> fallthrough_words{test::ordinary_vccz_branch(5, fixture.arch)};
  fallthrough_words.insert(fallthrough_words.end(), load.begin(), load.end());
  fallthrough_words.insert(fallthrough_words.end(),
                           {test::kOrdinaryWaitLoadZero, test::kOrdinaryDelay, nop});
  fallthrough_words.insert(fallthrough_words.end(), test::kOrdinaryAcquireCache.begin(),
                           test::kOrdinaryAcquireCache.end());
  test::append_ordinary_invalidate_wait(fallthrough_words, fixture.arch);
  fallthrough_words.insert(fallthrough_words.end(), later_acquire.begin(), later_acquire.end());
  fallthrough_words.push_back(build_s_endpgm(fixture.arch).value());
  ASSERT_EQ(fallthrough_words.size() * sizeof(uint32_t), text_end);
  std::vector<uint32_t> branch_words = fallthrough_words;
  branch_words[kBranchOffset / sizeof(uint32_t)] = build_s_branch(0, fixture.arch).value();

  struct TestLayout {
    std::string_view name;
    bool fallthrough;
    bool split_functions;
  };
  constexpr std::array<TestLayout, 3> layouts = {{
      {.name = "single extent fallthrough", .fallthrough = true, .split_functions = false},
      {.name = "split extent fallthrough", .fallthrough = true, .split_functions = true},
      {.name = "split extent explicit branch", .fallthrough = false, .split_functions = true},
  }};
  for (const TestLayout &layout : layouts) {
    SCOPED_TRACE(layout.name);
    const std::vector<uint32_t> &words = layout.fallthrough ? fallthrough_words : branch_words;
    std::vector<uint8_t> image = test::make_amdgpu_kernel_elf(
        words, 0, 3, fixture.machine, 3, 0, false, false, false, false, fixture.wave == 32);
    image[EI_DATA] = ELFDATA2LSB;
    image[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V5;
    const uint64_t load_extent_size = layout.split_functions ? kBoundaryOffset : text_end;
    ASSERT_TRUE(test::add_ordinary_function_symbol(image, 0, load_extent_size, "test_kernel"));
    if (layout.split_functions) {
      ASSERT_TRUE(test::add_ordinary_function_symbol(image, kBoundaryOffset,
                                                     text_end - kBoundaryOffset, "cache_helper"));
    }

    const std::shared_ptr<const AmdGpuCodeObject> ownership_source =
        std::make_shared<AmdGpuCodeObject>(image.data(), image.size());
    std::string ownership_error;
    const FailureOr<KernelOwnership> ownership =
        KernelOwnership::build(ownership_source, fixture.target, ownership_error);
    ASSERT_TRUE(ownership.succeeded()) << ownership_error;
    const std::optional<std::span<const KernelExecutionOwner>> load_owners =
        ownership.value().owners_at(4);
    const std::optional<std::span<const KernelExecutionOwner>> cache_owners =
        ownership.value().owners_at(28);
    ASSERT_TRUE(load_owners);
    ASSERT_TRUE(cache_owners);
    ASSERT_EQ(load_owners->size(), 1u);
    ASSERT_EQ(cache_owners->size(), 1u);
    EXPECT_EQ(load_owners->front(), cache_owners->front());

    const FaultMutationContext context(image);
    ASSERT_TRUE(has_function_range(context.source(), 0, load_extent_size));
    if (layout.split_functions) {
      ASSERT_TRUE(
          has_function_range(context.source(), kBoundaryOffset, text_end - kBoundaryOffset));
    }
    ASSERT_TRUE(source_instruction_matches(context, 4, load, "global_load_b32"));
    ASSERT_TRUE(source_instruction_matches(context, 24, std::span(&nop, 1), "s_nop"));
    ASSERT_TRUE(source_instruction_matches(context, 28, test::kOrdinaryAcquireCache, "global_inv"));
    ASSERT_TRUE(source_instruction_matches(context, later_load_offset,
                                           test::ordinary_load_words(2, 4), "global_load_b32"));

    const std::optional<KernelOwnerFlow> flow = ownership.value().owner_flow(0);
    ASSERT_TRUE(flow);
    const std::span<BasicBlock *const>::iterator block =
        std::ranges::find(flow->blocks, 4u, &BasicBlock::start_offset);
    ASSERT_NE(block, flow->blocks.end());
    ASSERT_EQ((*block)->end_offset(), kBoundaryOffset);
    ASSERT_EQ((*block)->has_terminator(), !layout.fallthrough);
    ASSERT_EQ((*block)->successors().size(), 1u);
    EXPECT_EQ((*block)->successors().front()->start_offset(), kBoundaryOffset);
    if (!layout.fallthrough) {
      EXPECT_EQ((*block)->terminator()->mnemonic(), "s_branch");
      EXPECT_EQ((*block)->terminator()->src_loc(), kBranchOffset);
    }

    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    EXPECT_EQ(found.value().sites().size(), layout.fallthrough ? 2u : 1u);
    const FailureOr<OrdinaryAcquireSelection> selected =
        select_ordinary_acquire(found.value(), {}, error);
    ASSERT_TRUE(selected.succeeded()) << error.message;
    const OrdinaryAcquireSite &site = selected.value().site();
    ASSERT_EQ(site.offset, layout.fallthrough ? 4u : later_load_offset);
    if (!layout.fallthrough) {
      continue;
    }
    EXPECT_EQ(site.path, OrdinaryAcquirePath::ExactFallthroughJoin);
    EXPECT_EQ(site.container_entry, 0u);
    EXPECT_EQ(site.container_size, load_extent_size);
    EXPECT_EQ(site.container_name, "test_kernel");
    ASSERT_EQ(site.affected_owners.size(), 1u);
    EXPECT_EQ(site.affected_owners.front().entry, "test_kernel");
    ASSERT_EQ(site.cache_members.size(), 1u);
    EXPECT_EQ(site.cache_members.front().offset, 28u);
    ASSERT_EQ(site.wait_members.size(), cdna5 ? 2u : 1u);
    EXPECT_EQ(site.wait_members.front().offset, 16u);
    if (cdna5) {
      EXPECT_EQ(site.wait_members.back().offset, 40u);
    }
    const FailureOr<OrdinaryAcquireSelection> later =
        select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 1}, error);
    ASSERT_TRUE(later.succeeded()) << error.message;
    EXPECT_EQ(later.value().site().offset, later_load_offset);
    const FailureOr<OrdinaryAcquireSelection> exact =
        select_ordinary_acquire(found.value(), {.exact = selected.value(), .ordinal = 1}, error);
    ASSERT_TRUE(exact.succeeded()) << error.message;
    EXPECT_EQ(exact.value().site(), site);
  }
}

INSTANTIATE_TEST_SUITE_P(Targets, FaultOrdinaryAcquire,
                         ::testing::ValuesIn(test::kOrdinaryTargetCases),
                         [](const ::testing::TestParamInfo<test::OrdinaryTargetCase> &info) {
                           return info.param.name;
                         });

} // namespace
} // namespace rocjitsu
