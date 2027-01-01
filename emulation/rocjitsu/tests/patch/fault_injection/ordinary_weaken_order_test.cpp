// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "barrier_oracle.h"
#include "legacy_ordinary_fixture.h"
#include "ordinary_fixture.h"
#include "rdna3_ordinary_fixture.h"
#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/patch/fault_injection/ordinary_weaken_order.h"
#include "rocjitsu/code/patch/fault_injection/ordinary_wrong_address.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace {

struct ExpectedInstruction {
  uint64_t offset = 0;
  uint32_t size = 0;
  std::string_view form;
};

struct ExpectedNopExtent {
  uint64_t offset = 0;
  uint32_t size = 0;
};

struct IndependentOrdinaryOrderOracle {
  ExpectedInstruction load;
  std::vector<ExpectedInstruction> preserved_waits;
  std::vector<ExpectedNopExtent> replaced_extents;
};

// Independent exact-ELF oracle driven purely by fixture-derived expectations
// (never reading cache_members/wait_members/offset from the SUT's discovery).
testing::AssertionResult matches_ordinary_order_oracle(const FaultMutationContext &source,
                                                       const IndependentOrdinaryOrderOracle &spec,
                                                       IsaFamily arch,
                                                       std::span<const uint8_t> mutant) {
  const FailureOr<uint32_t> nop_word = build_s_nop(0, arch);
  if (nop_word.failed()) {
    return testing::AssertionFailure() << "failed to encode s_nop 0 for arch";
  }
  const uint32_t nop = nop_word.value();
  std::vector<uint8_t> nop_bytes(sizeof(nop));
  std::memcpy(nop_bytes.data(), &nop, sizeof(nop));

  const Section &text = *source.source().text_sections().front();
  const auto *text_bytes = reinterpret_cast<const uint8_t *>(text.data());
  std::vector<test::ExpectedReplacement> edits;
  edits.reserve(spec.replaced_extents.size());
  for (const ExpectedNopExtent &extent : spec.replaced_extents) {
    if (extent.size == 0 || extent.size % sizeof(uint32_t) != 0 ||
        extent.offset + extent.size > text.size()) {
      return testing::AssertionFailure() << "invalid expected NOP extent at " << extent.offset;
    }
    edits.push_back(
        {.offset = extent.offset,
         .expected = {text_bytes + extent.offset, text_bytes + extent.offset + extent.size},
         .replacement = nop_bytes});
  }
  const std::optional<std::vector<uint8_t>> expected =
      test::expected_replacement_image(source.source(), edits, arch);
  if (!expected) {
    return testing::AssertionFailure() << "failed to build independent replacement oracle ELF";
  }
  if (!std::ranges::equal(*expected, mutant)) {
    return testing::AssertionFailure()
           << "mutant ELF differs from the independent ReplaceWithInst NOP oracle";
  }

  const FaultMutationContext mutant_context(mutant);
  const AmdGpuCodeObject &parsed = mutant_context.source();
  if (!parsed.is_valid() || parsed.target_id() != source.source().target_id() ||
      parsed.text_sections().size() != 1) {
    return testing::AssertionFailure() << "mutant ELF failed to parse or changed target";
  }
  if (!test::descriptors_preserved(source, mutant_context)) {
    return testing::AssertionFailure() << "mutant ELF did not preserve kernel descriptors";
  }
  const Section &mutant_text = *parsed.text_sections().front();
  std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), source.source().target_id());
  if (!decoder) {
    return testing::AssertionFailure() << "missing concrete decoder";
  }
  const std::span<const uint32_t> words(reinterpret_cast<const uint32_t *>(mutant_text.data()),
                                        mutant_text.size() / sizeof(uint32_t));
  const DecodeResult decoded_load =
      decoder->decode_window(words.subspan(spec.load.offset / sizeof(uint32_t)), spec.load.offset);
  if (decoded_load.failed() ||
      static_cast<uint32_t>(decoded_load.value()->size()) != spec.load.size ||
      decoded_load.value()->mnemonic() != spec.load.form) {
    return testing::AssertionFailure() << "acquire load was altered";
  }
  for (const ExpectedInstruction &wait : spec.preserved_waits) {
    const DecodeResult decoded_wait =
        decoder->decode_window(words.subspan(wait.offset / sizeof(uint32_t)), wait.offset);
    if (decoded_wait.failed() || static_cast<uint32_t>(decoded_wait.value()->size()) != wait.size ||
        decoded_wait.value()->mnemonic() != wait.form) {
      return testing::AssertionFailure() << "wait member at " << wait.offset << " was altered";
    }
  }
  uint64_t cave_offset = text.size();
  for (const ExpectedNopExtent &extent : spec.replaced_extents) {
    if (!test::branch_reaches(*decoder, mutant_text, extent.offset, cave_offset)) {
      return testing::AssertionFailure() << "cache slot at " << extent.offset
                                         << " does not branch to trampoline " << cave_offset;
    }
    const DecodeResult decoded_nop =
        decoder->decode_window(words.subspan(cave_offset / sizeof(uint32_t)), cave_offset);
    if (decoded_nop.failed() || decoded_nop.value()->size() != 4 ||
        decoded_nop.value()->mnemonic() != "s_nop") {
      return testing::AssertionFailure()
             << "trampoline body at " << cave_offset << " did not decode to s_nop";
    }
    if (!test::branch_reaches(*decoder, mutant_text, cave_offset + 4,
                              extent.offset + extent.size)) {
      return testing::AssertionFailure() << "trampoline at " << cave_offset
                                         << " does not return to " << (extent.offset + extent.size);
    }
    cave_offset += 8;
  }
  return testing::AssertionSuccess();
}

TEST(FaultOrdinaryWeakenOrder, CapabilitiesMatchTenTargetWaveRowsAcrossFourProfiles) {
  const std::vector<OrdinaryWeakenOrderCapability> capabilities =
      ordinary_weaken_order_capabilities();
  EXPECT_EQ(capabilities.size(), 10u);
  for (const test::OrdinaryTargetCase &fixture : test::kOrdinaryTargetCases) {
    const OrdinaryAcquireProfile profile = fixture.arch == IsaFamily::Cdna5
                                               ? OrdinaryAcquireProfile::Cdna5GlobalB32
                                               : OrdinaryAcquireProfile::Rdna4GlobalB32;
    EXPECT_TRUE(std::ranges::any_of(capabilities, [&](const OrdinaryWeakenOrderCapability &row) {
      return row.target == fixture.target && row.wave_size == fixture.wave &&
             row.profile == profile;
    })) << fixture.name;
  }
  for (const test::OrdinaryTargetCase &fixture : test::kCdna34OrdinaryCases) {
    EXPECT_TRUE(std::ranges::any_of(capabilities, [&](const OrdinaryWeakenOrderCapability &row) {
      return row.target == fixture.target && row.wave_size == fixture.wave &&
             row.profile == OrdinaryAcquireProfile::Cdna34GlobalDword;
    })) << fixture.name;
  }
  for (const test::OrdinaryTargetCase &fixture : test::kRdna3OrdinaryCases) {
    EXPECT_TRUE(std::ranges::any_of(capabilities, [&](const OrdinaryWeakenOrderCapability &row) {
      return row.target == fixture.target && row.wave_size == fixture.wave &&
             row.profile == OrdinaryAcquireProfile::Rdna3GlobalB32Pair;
    })) << fixture.name;
  }
}

TEST(FaultOrdinaryWeakenOrder, ModernTargetsReplaceOnlyGlobalInvAndPreserveLoadAndWaits) {
  for (const test::OrdinaryTargetCase &fixture : test::kOrdinaryTargetCases) {
    SCOPED_TRACE(fixture.name);
    for (const uint32_t scope : {2u, 3u}) {
      SCOPED_TRACE(scope);
      const std::vector<uint8_t> image = test::make_ordinary_elf(fixture, scope);
      const FaultMutationContext context(image);
      FaultMutationError error;
      const FailureOr<OrdinaryAcquireInventory> found =
          discover_ordinary_acquires(context, "test_kernel", error);
      ASSERT_TRUE(found.succeeded()) << error.message;
      ASSERT_EQ(found.value().sites().size(), 1u);
      const OrdinaryAcquireSite &site = found.value().sites().front();
      EXPECT_TRUE(site.cache_boundary_exclusive);
      ASSERT_EQ(site.cache_members.size(), 1u);
      EXPECT_EQ(site.cache_members.front().offset, 16u);
      EXPECT_EQ(site.cache_members.front().instruction_size, 12u);
      EXPECT_EQ(site.cache_members.front().form, "global_inv");

      const FailureOr<OrdinaryAcquireSelection> selected =
          select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      const FailureOr<OrdinaryWeakenOrderResult> mutant =
          apply_ordinary_weaken_order(context, selected.value(), error);
      ASSERT_TRUE(mutant.succeeded()) << error.message;
      EXPECT_EQ(mutant.value().logical_mutation_count, 1u);
      EXPECT_EQ(mutant.value().physical_edit_count, 1u);

      IndependentOrdinaryOrderOracle expected = {
          .load = {.offset = 0, .size = 12, .form = "global_load_b32"},
          .preserved_waits = {{.offset = 12, .size = 4, .form = "s_wait_loadcnt"}},
          .replaced_extents = {{.offset = 16, .size = 12}},
      };
      if (fixture.arch == IsaFamily::Cdna5) {
        expected.preserved_waits.push_back({.offset = 28, .size = 4, .form = "s_wait_loadcnt"});
      }
      EXPECT_TRUE(
          matches_ordinary_order_oracle(context, expected, fixture.arch, mutant.value().image));
      EXPECT_EQ(std::vector<uint8_t>(context.image().begin(), context.image().end()), image);
    }
  }
}

TEST(FaultOrdinaryWeakenOrder, PrototypeGfx1201OracleAndNonNativeGuard) {
  // Direct native equivalent of fault_ordinary_test.cpp:697 on gfx1201 wave64:
  // [0..12) global_load_b32, [12..16) s_wait_loadcnt 0, [16..28) global_inv, [28..32) s_endpgm.
  const test::OrdinaryTargetCase gfx1201_w64 = test::kOrdinaryTargetCases[3];
  ASSERT_STREQ(gfx1201_w64.name, "Gfx1201Wave64");
  const std::vector<uint8_t> native_image = test::make_ordinary_elf(gfx1201_w64);
  const FaultMutationContext native_context(native_image);
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(native_context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_EQ(found.value().sites().size(), 1u);
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  const FailureOr<OrdinaryWeakenOrderResult> mutant =
      apply_ordinary_weaken_order(native_context, selected.value(), error);
  ASSERT_TRUE(mutant.succeeded()) << error.message;

  const IndependentOrdinaryOrderOracle expected = {
      .load = {.offset = 0, .size = 12, .form = "global_load_b32"},
      .preserved_waits = {{.offset = 12, .size = 4, .form = "s_wait_loadcnt"}},
      .replaced_extents = {{.offset = 16, .size = 12}},
  };
  EXPECT_TRUE(matches_ordinary_order_oracle(native_context, expected, IsaFamily::Rdna4,
                                            mutant.value().image));

  // Oracle corruption control: replacing the wrong member (e.g. wait instead of cache) via
  // ReplaceWithInst must fail the independent oracle.
  const Section &text = *native_context.source().text_sections().front();
  const auto *text_bytes = reinterpret_cast<const uint8_t *>(text.data());
  const uint32_t nop = build_s_nop(0, IsaFamily::Rdna4).value();
  std::vector<uint8_t> nop_bytes(sizeof(nop));
  std::memcpy(nop_bytes.data(), &nop, sizeof(nop));
  const test::ExpectedReplacement wrong_wait_edit = {
      .offset = 12u, .expected = {text_bytes + 12u, text_bytes + 16u}, .replacement = nop_bytes};
  const std::optional<std::vector<uint8_t>> wrong_member_mutant = test::expected_replacement_image(
      native_context.source(), std::span(&wrong_wait_edit, 1), IsaFamily::Rdna4);
  ASSERT_TRUE(wrong_member_mutant.has_value());
  EXPECT_FALSE(matches_ordinary_order_oracle(native_context, expected, IsaFamily::Rdna4,
                                             *wrong_member_mutant));

  // Retain the native encoding guard: prototype handwritten global_inv word0=0xee0ac000 is
  // rejected.
  std::vector<uint32_t> non_native_words = test::ordinary_acquire_words(IsaFamily::Rdna4);
  non_native_words[4] = 0xee0ac000u;
  const FaultMutationContext non_native_context(
      test::make_ordinary_words_elf(gfx1201_w64, std::move(non_native_words)));
  const FailureOr<OrdinaryAcquireInventory> non_native_found =
      discover_ordinary_acquires(non_native_context, "test_kernel", error);
  ASSERT_TRUE(non_native_found.succeeded()) << error.message;
  EXPECT_TRUE(non_native_found.value().sites().empty());
  EXPECT_TRUE(select_ordinary_acquire(non_native_found.value(),
                                      {.exact = std::nullopt, .ordinal = 0}, error)
                  .failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
}

TEST(FaultOrdinaryWeakenOrder, RejectsSharedFallthroughBoundaryWhileKeepingOrdinaryWrongAddress) {
  // make_ordinary_fallthrough_elf has an entry skip branch reaching the acquire cache
  // without executing the selected load. 009 keeps discovery and address mutation
  // compatibility; 011 must reject mutating the shared cache boundary.
  for (const test::OrdinaryTargetCase &fixture :
       {test::kOrdinaryTargetCases[0], test::kOrdinaryTargetCases[3]}) {
    SCOPED_TRACE(fixture.name);
    const FaultMutationContext context(test::make_ordinary_fallthrough_elf(fixture));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    ASSERT_EQ(found.value().sites().size(), 1u);
    EXPECT_EQ(found.value().sites()[0].path, OrdinaryAcquirePath::ExactFallthroughJoin);
    EXPECT_FALSE(found.value().sites()[0].cache_boundary_exclusive);

    const FailureOr<OrdinaryAcquireSelection> selected =
        select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(selected.succeeded()) << error.message;

    // 009 OrdinaryWrongAddress remains supported on this shared-join fixture.
    EXPECT_TRUE(apply_ordinary_wrong_address(context, selected.value(), 4, error).succeeded())
        << error.message;

    // 011 OrdinaryWeakenOrder fails closed on the shared cache boundary.
    EXPECT_TRUE(apply_ordinary_weaken_order(context, selected.value(), error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
  }
}

void expect_address_only(const test::OrdinaryTargetCase &fixture, std::vector<uint32_t> words,
                         uint64_t load_offset) {
  SCOPED_TRACE(fixture.name);
  const FaultMutationContext context(test::make_ordinary_words_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> shared =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(shared.succeeded()) << error.message;
  ASSERT_EQ(shared.value().sites().size(), 1u);
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(shared.value(), {}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  ASSERT_EQ(selected.value().site().offset, load_offset);
  EXPECT_FALSE(selected.value().site().cache_boundary_exclusive);
  EXPECT_TRUE(apply_ordinary_wrong_address(context, selected.value(), 4, error).succeeded())
      << error.message;

  const FailureOr<OrdinaryAcquireInventory> order =
      discover_ordinary_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(order.succeeded()) << error.message;
  EXPECT_TRUE(order.value().sites().empty());
  // A handle from shared discovery must go through the same eligibility check.
  EXPECT_TRUE(apply_ordinary_weaken_order(context, selected.value(), error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
}

TEST(FaultOrdinaryWeakenOrder, RejectsCoveringInvalidateBeforePayloadRead) {
  for (const test::OrdinaryTargetCase &fixture : test::kOrdinaryTargetCases) {
    expect_address_only(fixture, test::ordinary_acquire_words(fixture.arch, 2, 0, false, true), 0);

    std::vector<uint32_t> words = test::ordinary_acquire_words(fixture.arch);
    words.push_back(test::kOrdinaryWaitLoadZero);
    // A wider invalidate also covers the load. CDNA5 only needs SE scope.
    const std::array<uint32_t, 3> cache =
        test::ordinary_cache_words(fixture.arch == IsaFamily::Cdna5 ? 1 : 3);
    words.insert(words.end(), cache.begin(), cache.end());
    test::append_ordinary_invalidate_wait(words, fixture.arch);
    const std::array<uint32_t, 3> payload = test::ordinary_load_words(0, 8);
    words.insert(words.end(), payload.begin(), payload.end());
    expect_address_only(fixture, std::move(words), 0);
  }
  for (const test::OrdinaryTargetCase &fixture : test::kCdna34OrdinaryCases) {
    std::vector<uint32_t> words = test::cdna34_ordinary_words();
    // A seq_cst fence can put BUFFER_WBL2 SC1 and a wait between the invalidates.
    words.insert(words.end(), {0xe0a08000u, 0, test::kCdna34OrdinaryWait});
    words.insert(words.end(), test::kCdna34OrdinaryCache.begin(), test::kCdna34OrdinaryCache.end());
    const std::array<uint32_t, 2> payload = test::cdna34_ordinary_load(8);
    words.insert(words.end(), payload.begin(), payload.end());
    expect_address_only(fixture, std::move(words), 0);
  }
  for (const test::OrdinaryTargetCase &fixture : test::kRdna3OrdinaryCases) {
    std::vector<uint32_t> words = test::rdna3_ordinary_words();
    words.insert(words.end(), {test::kRdna3OrdinaryCache[0], 0, test::kRdna3OrdinaryWait,
                               test::kRdna3OrdinaryCache[2], 0});
    expect_address_only(fixture, std::move(words), 0);
  }
}

TEST(FaultOrdinaryWeakenOrder, RejectsTwoScopedLoadsSharingOneInvalidate) {
  for (const test::OrdinaryTargetCase &fixture : test::kCdna34OrdinaryCases) {
    std::vector<uint32_t> words = test::cdna34_ordinary_words();
    const std::array<uint32_t, 2> first = test::cdna34_ordinary_load(0);
    words.insert(words.begin(), first.begin(), first.end());
    expect_address_only(fixture, std::move(words), 8);
  }
  for (const test::OrdinaryTargetCase &fixture : test::kRdna3OrdinaryCases) {
    std::vector<uint32_t> words = test::rdna3_ordinary_words();
    const std::array<uint32_t, 2> first = test::rdna3_ordinary_load(0);
    words.insert(words.begin(), first.begin(), first.end());
    expect_address_only(fixture, std::move(words), 8);
  }
  for (const test::OrdinaryTargetCase &fixture : test::kOrdinaryTargetCases) {
    const std::array<uint32_t, 3> first = test::ordinary_load_words();
    std::vector<uint32_t> words(first.begin(), first.end());
    words.push_back(test::kOrdinaryWaitLoadZero);
    words.push_back(test::kOrdinaryDelay);
    // The first load has completed and supplies v7 to the second address.
    std::vector<uint32_t> second = test::ordinary_acquire_words(fixture.arch, 2, 4);
    second[2] = (4u << 8) | 7u;
    words.insert(words.end(), second.begin(), second.end());
    expect_address_only(fixture, std::move(words), 20);
  }
}

TEST(FaultOrdinaryWeakenOrder, NarrowerInvalidateAndUnscopedLoadRemainIndependent) {
  const test::OrdinaryTargetCase &fixture = test::kOrdinaryTargetCases[3];
  const std::array<uint32_t, 3> unscoped = test::ordinary_load_words(0);
  std::vector<uint32_t> words(unscoped.begin(), unscoped.end());
  const std::vector<uint32_t> acquire = test::ordinary_acquire_words(fixture.arch, 3, 4);
  words.insert(words.end(), acquire.begin(), acquire.end());
  // On RDNA4 a device invalidate cannot replace the system invalidate.
  words.insert(words.end(), test::kOrdinaryAcquireCache.begin(), test::kOrdinaryAcquireCache.end());
  const FaultMutationContext context(test::make_ordinary_words_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> order =
      discover_ordinary_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(order.succeeded()) << error.message;
  ASSERT_EQ(order.value().sites().size(), 1u);
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(order.value(), {}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  const FailureOr<OrdinaryWeakenOrderResult> mutant =
      apply_ordinary_weaken_order(context, selected.value(), error);
  ASSERT_TRUE(mutant.succeeded()) << error.message;
  const IndependentOrdinaryOrderOracle expected = {
      .load = {.offset = 12, .size = 12, .form = "global_load_b32"},
      .preserved_waits = {{.offset = 24, .size = 4, .form = "s_wait_loadcnt"}},
      .replaced_extents = {{.offset = 28, .size = 12}},
  };
  EXPECT_TRUE(matches_ordinary_order_oracle(context, expected, fixture.arch, mutant.value().image));
}

TEST(FaultOrdinaryWeakenOrder, PreservesPollingLoopDelayAndUnrelatedCache) {
  for (const test::OrdinaryTargetCase &fixture :
       {test::kOrdinaryTargetCases[0], test::kOrdinaryTargetCases[3]}) {
    SCOPED_TRACE(fixture.name);

    // 1. Exclusive self-loop polling exit: load at 0, wait at 12, global_inv at 40.
    {
      const FaultMutationContext context(test::make_ordinary_poll_elf(fixture));
      FaultMutationError error;
      const FailureOr<OrdinaryAcquireInventory> found =
          discover_ordinary_acquires(context, "test_kernel", error);
      ASSERT_TRUE(found.succeeded()) << error.message;
      ASSERT_EQ(found.value().sites().size(), 1u);
      EXPECT_TRUE(found.value().sites()[0].cache_boundary_exclusive);
      const FailureOr<OrdinaryAcquireSelection> selected =
          select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      const FailureOr<OrdinaryWeakenOrderResult> mutant =
          apply_ordinary_weaken_order(context, selected.value(), error);
      ASSERT_TRUE(mutant.succeeded()) << error.message;
      const IndependentOrdinaryOrderOracle expected = {
          .load = {.offset = 0, .size = 12, .form = "global_load_b32"},
          .preserved_waits = {{.offset = 12, .size = 4, .form = "s_wait_loadcnt"}},
          .replaced_extents = {{.offset = 40, .size = 12}},
      };
      EXPECT_TRUE(
          matches_ordinary_order_oracle(context, expected, fixture.arch, mutant.value().image));
    }

    // 2. Intervening delay between load wait and cache: load at 0, wait at 12, global_inv at 20.
    {
      const FaultMutationContext context(test::make_ordinary_elf(fixture, 2, 0, true, false));
      FaultMutationError error;
      const FailureOr<OrdinaryAcquireInventory> found =
          discover_ordinary_acquires(context, "test_kernel", error);
      ASSERT_TRUE(found.succeeded()) << error.message;
      const FailureOr<OrdinaryAcquireSelection> selected =
          select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      const FailureOr<OrdinaryWeakenOrderResult> mutant =
          apply_ordinary_weaken_order(context, selected.value(), error);
      ASSERT_TRUE(mutant.succeeded()) << error.message;
      const IndependentOrdinaryOrderOracle expected = {
          .load = {.offset = 0, .size = 12, .form = "global_load_b32"},
          .preserved_waits = {{.offset = 12, .size = 4, .form = "s_wait_loadcnt"}},
          .replaced_extents = {{.offset = 20, .size = 12}},
      };
      EXPECT_TRUE(
          matches_ordinary_order_oracle(context, expected, fixture.arch, mutant.value().image));
    }

    // 3. A later invalidate after the payload read cannot order that read.
    {
      std::vector<uint32_t> words = test::ordinary_acquire_words(fixture.arch);
      const std::array<uint32_t, 3> payload = test::ordinary_load_words(0, 8);
      words.insert(words.end(), payload.begin(), payload.end());
      words.push_back(test::kOrdinaryWaitLoadZero);
      words.insert(words.end(), test::kOrdinaryAcquireCache.begin(),
                   test::kOrdinaryAcquireCache.end());
      test::append_ordinary_invalidate_wait(words, fixture.arch);
      const FaultMutationContext context(test::make_ordinary_words_elf(fixture, std::move(words)));
      FaultMutationError error;
      const FailureOr<OrdinaryAcquireInventory> found =
          discover_ordinary_acquires(context, "test_kernel", error);
      ASSERT_TRUE(found.succeeded()) << error.message;
      const FailureOr<OrdinaryAcquireSelection> selected =
          select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      const FailureOr<OrdinaryWeakenOrderResult> mutant =
          apply_ordinary_weaken_order(context, selected.value(), error);
      ASSERT_TRUE(mutant.succeeded()) << error.message;
      const IndependentOrdinaryOrderOracle expected = {
          .load = {.offset = 0, .size = 12, .form = "global_load_b32"},
          .preserved_waits = {{.offset = 12, .size = 4, .form = "s_wait_loadcnt"}},
          .replaced_extents = {{.offset = 16, .size = 12}},
      };
      EXPECT_TRUE(
          matches_ordinary_order_oracle(context, expected, fixture.arch, mutant.value().image));
    }

    // 4. Two qualified acquires in one kernel: mutating ordinal 1 preserves ordinal 0's cache
    // and load, and exact selection takes precedence over ordinal 0.
    std::vector<uint32_t> two_acquires = test::ordinary_acquire_words(fixture.arch);
    const uint64_t second_offset = two_acquires.size() * sizeof(uint32_t);
    const std::vector<uint32_t> second = test::ordinary_acquire_words(fixture.arch, 3, 4);
    two_acquires.insert(two_acquires.end(), second.begin(), second.end());
    const FaultMutationContext context(
        test::make_ordinary_words_elf(fixture, std::move(two_acquires)));
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    ASSERT_EQ(found.value().sites().size(), 2u);
    EXPECT_EQ(found.value().sites()[1].offset, second_offset);
    EXPECT_TRUE(found.value().sites()[0].cache_boundary_exclusive);
    EXPECT_TRUE(found.value().sites()[1].cache_boundary_exclusive);
    const FailureOr<OrdinaryAcquireSelection> second_sel =
        select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 1}, error);
    ASSERT_TRUE(second_sel.succeeded()) << error.message;
    const FailureOr<OrdinaryAcquireSelection> exact_sel =
        select_ordinary_acquire(found.value(), {.exact = second_sel.value(), .ordinal = 0}, error);
    ASSERT_TRUE(exact_sel.succeeded()) << error.message;
    EXPECT_EQ(exact_sel.value().site().offset, second_offset);
    const FailureOr<OrdinaryWeakenOrderResult> mutant =
        apply_ordinary_weaken_order(context, exact_sel.value(), error);
    ASSERT_TRUE(mutant.succeeded()) << error.message;
    const IndependentOrdinaryOrderOracle expected_second = {
        .load = {.offset = second_offset, .size = 12, .form = "global_load_b32"},
        .preserved_waits = {{.offset = second_offset + 12, .size = 4, .form = "s_wait_loadcnt"}},
        .replaced_extents = {{.offset = second_offset + 16, .size = 12}},
    };
    EXPECT_TRUE(matches_ordinary_order_oracle(context, expected_second, fixture.arch,
                                              mutant.value().image));
  }
}

TEST(FaultOrdinaryWeakenOrder, Cdna34AndRdna3PairReplaceCompleteCacheBoundaries) {
  for (const test::OrdinaryTargetCase &fixture : test::kCdna34OrdinaryCases) {
    SCOPED_TRACE(fixture.name);
    for (const bool modifiers : {false, true}) {
      const FaultMutationContext context(test::make_cdna34_ordinary_elf(fixture, 4, modifiers));
      FaultMutationError error;
      const FailureOr<OrdinaryAcquireInventory> found =
          discover_ordinary_acquires(context, "test_kernel", error);
      ASSERT_TRUE(found.succeeded()) << error.message;
      ASSERT_EQ(found.value().sites().size(), 1u);
      const FailureOr<OrdinaryAcquireSelection> selected =
          select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      const FailureOr<OrdinaryWeakenOrderResult> mutant =
          apply_ordinary_weaken_order(context, selected.value(), error);
      ASSERT_TRUE(mutant.succeeded()) << error.message;
      EXPECT_EQ(mutant.value().logical_mutation_count, 1u);
      EXPECT_EQ(mutant.value().physical_edit_count, 1u);
      const IndependentOrdinaryOrderOracle expected = {
          .load = {.offset = 0, .size = 8, .form = "global_load_dword"},
          .preserved_waits = {{.offset = 8, .size = 4, .form = "s_waitcnt"}},
          .replaced_extents = {{.offset = 12, .size = 8}},
      };
      EXPECT_TRUE(
          matches_ordinary_order_oracle(context, expected, fixture.arch, mutant.value().image));
    }
  }

  for (const test::OrdinaryTargetCase &fixture : test::kRdna3OrdinaryCases) {
    SCOPED_TRACE(fixture.name);
    for (const size_t pair_waits : {size_t{0}, size_t{1}}) {
      SCOPED_TRACE(pair_waits);
      const FaultMutationContext context(
          test::make_rdna3_ordinary_elf(fixture, 4, true, pair_waits));
      FaultMutationError error;
      const FailureOr<OrdinaryAcquireInventory> found =
          discover_ordinary_acquires(context, "test_kernel", error);
      ASSERT_TRUE(found.succeeded()) << error.message;
      ASSERT_EQ(found.value().sites().size(), 1u);
      const FailureOr<OrdinaryAcquireSelection> selected =
          select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      const FailureOr<OrdinaryWeakenOrderResult> mutant =
          apply_ordinary_weaken_order(context, selected.value(), error);
      ASSERT_TRUE(mutant.succeeded()) << error.message;
      EXPECT_EQ(mutant.value().logical_mutation_count, 1u);
      EXPECT_EQ(mutant.value().physical_edit_count, 2u);
      const uint64_t second_cache_offset = 20u + 4u * pair_waits;
      const IndependentOrdinaryOrderOracle expected = {
          .load = {.offset = 0, .size = 8, .form = "global_load_b32"},
          .preserved_waits = {{.offset = 8, .size = 4, .form = "s_waitcnt"}},
          .replaced_extents = {{.offset = 12, .size = 8},
                               {.offset = second_cache_offset, .size = 8}},
      };
      EXPECT_TRUE(
          matches_ordinary_order_oracle(context, expected, fixture.arch, mutant.value().image));

      // Oracle corruption control: mutating only the first pair member must fail the oracle.
      const Section &text = *context.source().text_sections().front();
      const auto *text_bytes = reinterpret_cast<const uint8_t *>(text.data());
      const uint32_t nop = build_s_nop(0, fixture.arch).value();
      std::vector<uint8_t> nop_bytes(sizeof(nop));
      std::memcpy(nop_bytes.data(), &nop, sizeof(nop));
      const test::ExpectedReplacement first_only_edit = {
          .offset = 12u,
          .expected = {text_bytes + 12u, text_bytes + 20u},
          .replacement = nop_bytes};
      const std::optional<std::vector<uint8_t>> partial_pair = test::expected_replacement_image(
          context.source(), std::span(&first_only_edit, 1), fixture.arch);
      ASSERT_TRUE(partial_pair.has_value());
      EXPECT_FALSE(matches_ordinary_order_oracle(context, expected, fixture.arch, *partial_pair));
    }
  }
}

TEST(FaultOrdinaryWeakenOrder, Rdna3PairLateMemberFailurePublishesNoPartialMutant) {
  // Unreachable branch after s_endpgm targets the interior (offset 24) of the SECOND
  // pair member buffer_gl0_inv [20..28), while buffer_gl1_inv [12..20) is valid.
  // Discovery succeeds on the reachable CFG; apply must reject the whole 2-edit batch
  // without publishing a partial mutant.
  const test::OrdinaryTargetCase &fixture = test::kRdna3OrdinaryCases[0];
  std::vector<uint32_t> words = test::rdna3_ordinary_words(4, false, 0);
  ASSERT_EQ(words.size(), 7u);                           // [0..28)
  words.push_back(build_s_endpgm(fixture.arch).value()); // [28..32)
  const FailureOr<uint32_t> interior_branch = build_s_branch(-3, fixture.arch);
  ASSERT_TRUE(interior_branch.succeeded());
  words.push_back(interior_branch.value()); // [32..36), target = 36 - 12 = 24
  const std::vector<uint8_t> image = test::make_ordinary_words_elf(fixture, std::move(words));
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_EQ(found.value().sites().size(), 1u);
  ASSERT_EQ(found.value().sites()[0].cache_members.size(), 2u);
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  const FailureOr<OrdinaryWeakenOrderResult> applied =
      apply_ordinary_weaken_order(context, selected.value(), error);
  EXPECT_TRUE(applied.failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
  EXPECT_EQ(std::vector<uint8_t>(context.image().begin(), context.image().end()), image);
}

TEST(FaultOrdinaryWeakenOrder, SharedHelperPreservesAllAffectedOwners) {
  const test::OrdinaryTargetCase &modern = test::kOrdinaryTargetCases[3];
  const FaultMutationContext modern_shared(test::make_shared_ordinary_elf(modern));
  for (const std::string_view owner : {"test_kernel0", "test_kernel1"}) {
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(modern_shared, owner, error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    ASSERT_EQ(found.value().sites().size(), 1u);
    EXPECT_EQ(found.value().sites().front().affected_owners.size(), 2u);
    const FailureOr<OrdinaryAcquireSelection> selected =
        select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(selected.succeeded()) << error.message;
    const FailureOr<OrdinaryWeakenOrderResult> mutant =
        apply_ordinary_weaken_order(modern_shared, selected.value(), error);
    ASSERT_TRUE(mutant.succeeded()) << error.message;
    const IndependentOrdinaryOrderOracle expected = {
        .load = {.offset = 512, .size = 12, .form = "global_load_b32"},
        .preserved_waits = {{.offset = 524, .size = 4, .form = "s_wait_loadcnt"}},
        .replaced_extents = {{.offset = 528, .size = 12}},
    };
    EXPECT_TRUE(
        matches_ordinary_order_oracle(modern_shared, expected, modern.arch, mutant.value().image));
  }

  const test::OrdinaryTargetCase &rdna3 = test::kRdna3OrdinaryCases[0];
  const FaultMutationContext legacy_shared(
      test::make_legacy_ordinary_shared_elf(rdna3, test::rdna3_ordinary_words(), 12));
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(legacy_shared, "test_kernel0", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  ASSERT_EQ(found.value().sites().size(), 1u);
  EXPECT_EQ(found.value().sites().front().affected_owners.size(), 2u);
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  const FailureOr<OrdinaryWeakenOrderResult> mutant =
      apply_ordinary_weaken_order(legacy_shared, selected.value(), error);
  ASSERT_TRUE(mutant.succeeded()) << error.message;
  EXPECT_EQ(mutant.value().physical_edit_count, 2u);
  const IndependentOrdinaryOrderOracle expected_rdna3 = {
      .load = {.offset = 512, .size = 8, .form = "global_load_b32"},
      .preserved_waits = {{.offset = 520, .size = 4, .form = "s_waitcnt"}},
      .replaced_extents = {{.offset = 524, .size = 8}, {.offset = 532, .size = 8}},
  };
  EXPECT_TRUE(matches_ordinary_order_oracle(legacy_shared, expected_rdna3, rdna3.arch,
                                            mutant.value().image));
}

TEST(FaultOrdinaryWeakenOrder, RejectsUnqualifiedShapesForeignExpiredAndOutOfRange) {
  const test::OrdinaryTargetCase &fixture = test::kOrdinaryTargetCases[3];
  const std::vector<uint8_t> valid_image = test::make_ordinary_elf(fixture);
  const FaultMutationContext source(valid_image);
  const FaultMutationContext foreign(valid_image);
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(source, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  const FailureOr<OrdinaryAcquireSelection> valid_sel =
      select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(valid_sel.succeeded()) << error.message;

  // Empty/default selection rejected with BadIdentity.
  EXPECT_TRUE(apply_ordinary_weaken_order(source, OrdinaryAcquireSelection{}, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);

  // Foreign context with identical bytes rejected with BadIdentity.
  EXPECT_TRUE(apply_ordinary_weaken_order(foreign, valid_sel.value(), error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);

  // Expired context selection rejected with BadIdentity.
  std::optional<OrdinaryAcquireSelection> expired;
  {
    const FaultMutationContext transient(valid_image);
    const FailureOr<OrdinaryAcquireInventory> transient_found =
        discover_ordinary_acquires(transient, "test_kernel", error);
    ASSERT_TRUE(transient_found.succeeded()) << error.message;
    const FailureOr<OrdinaryAcquireSelection> transient_sel = select_ordinary_acquire(
        transient_found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(transient_sel.succeeded()) << error.message;
    expired = transient_sel.value();
  }
  EXPECT_TRUE(apply_ordinary_weaken_order(source, *expired, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);

  // Ordinal out of range rejected.
  EXPECT_TRUE(select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 1}, error)
                  .failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::OrdinalOutOfRange);

  // Unqualified shapes (wave scope, missing cache, missing wait, isolated global_inv, store,
  // clause-wrapped cache, s_dcache_inv) produce zero candidates.
  const std::array<uint32_t, 3> load = test::ordinary_load_words(2);
  const std::array<uint32_t, 3> store = {0xee068002u, 0x00880000u, 0};
  const std::vector<std::vector<uint32_t>> rejected_programs = {
      // Wave-scope load (scope=0)
      test::ordinary_acquire_words(fixture.arch, 0),
      // Missing cache boundary
      {load[0], load[1], load[2], test::kOrdinaryWaitLoadZero},
      // Missing load wait
      {load[0], load[1], load[2], test::kOrdinaryAcquireCache[0], test::kOrdinaryAcquireCache[1],
       test::kOrdinaryAcquireCache[2]},
      // Isolated global_inv without load
      {test::kOrdinaryAcquireCache[0], test::kOrdinaryAcquireCache[1],
       test::kOrdinaryAcquireCache[2]},
      // Store instead of acquire load
      {store[0], store[1], store[2], test::kOrdinaryWaitLoadZero, test::kOrdinaryAcquireCache[0],
       test::kOrdinaryAcquireCache[1], test::kOrdinaryAcquireCache[2]},
      // Cache instruction inside s_clause 0
      {load[0], load[1], load[2], test::kOrdinaryWaitLoadZero, 0xbf850000u,
       test::kOrdinaryAcquireCache[0], test::kOrdinaryAcquireCache[1],
       test::kOrdinaryAcquireCache[2]},
      // Scalar cache invalidate (s_dcache_inv) instead of global_inv (prototype negative)
      {load[0], load[1], load[2], test::kOrdinaryWaitLoadZero, 0xf4042000u, 0x00000000u},
  };
  for (size_t index = 0; index < rejected_programs.size(); ++index) {
    SCOPED_TRACE(index);
    const FaultMutationContext bad_context(
        test::make_ordinary_words_elf(fixture, rejected_programs[index]));
    const FailureOr<OrdinaryAcquireInventory> bad_found =
        discover_ordinary_acquires(bad_context, "test_kernel", error);
    ASSERT_TRUE(bad_found.succeeded()) << error.message;
    EXPECT_TRUE(bad_found.value().sites().empty());
  }

  // Mismatched affected owners between load and cache (second owner enters cache only) is rejected.
  const FaultMutationContext owner_mismatch(test::make_shared_ordinary_elf(fixture, true, true));
  const FailureOr<OrdinaryAcquireInventory> mismatch_found =
      discover_ordinary_acquires(owner_mismatch, "test_kernel0", error);
  ASSERT_TRUE(mismatch_found.succeeded()) << error.message;
  EXPECT_TRUE(mismatch_found.value().sites().empty());
}

TEST(FaultOrdinaryWeakenOrder, DoesNotChangeOrdinaryWrongAddressBehavior) {
  // Verify 009 and 011 share discovery and produce independent mutants from one context.
  const test::OrdinaryTargetCase &fixture = test::kOrdinaryTargetCases[3];
  const std::vector<uint8_t> image = test::make_ordinary_elf(fixture);
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> found =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(found.succeeded()) << error.message;
  const FailureOr<OrdinaryAcquireSelection> selected =
      select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;

  const FailureOr<OrdinaryWeakenOrderResult> order_mutant =
      apply_ordinary_weaken_order(context, selected.value(), error);
  ASSERT_TRUE(order_mutant.succeeded()) << error.message;
  const FailureOr<OrdinaryWrongAddressResult> addr_mutant =
      apply_ordinary_wrong_address(context, selected.value(), 4, error);
  ASSERT_TRUE(addr_mutant.succeeded()) << error.message;
  EXPECT_NE(order_mutant.value().image, addr_mutant.value().image);
  const IndependentOrdinaryOrderOracle expected = {
      .load = {.offset = 0, .size = 12, .form = "global_load_b32"},
      .preserved_waits = {{.offset = 12, .size = 4, .form = "s_wait_loadcnt"}},
      .replaced_extents = {{.offset = 16, .size = 12}},
  };
  EXPECT_TRUE(
      matches_ordinary_order_oracle(context, expected, fixture.arch, order_mutant.value().image));
}

TEST(FaultOrdinaryWeakenOrder, RejectsBoundaryEnteredViaCallEdgeOrPreloadRootInKernelOwnerFlow) {
  // 1. Call-edge bypass: single kernel `test_kernel` calls offset 512 (load + wait falling
  // through to global_inv at 528) AND ALSO has a second s_call_b64 directly targeting offset 528.
  // Offset 528's only ordinary CFG predecessor is [512..528) and it is not a descriptor entry,
  // so ONLY KernelOwnerFlow call/return edges expose the bypass path.
  const test::OrdinaryTargetCase &fixture = test::kOrdinaryTargetCases[3]; // gfx1201 wave64
  const uint32_t nop = build_s_nop(0, fixture.arch).value();
  const uint32_t end = build_s_endpgm(fixture.arch).value();
  {
    std::vector<uint32_t> words(128, nop);
    // [0..4): s_cbranch_vccz +2 -> jumps to offset 12 (direct call to cache boundary 528)
    words[0] = test::ordinary_vccz_branch(2, fixture.arch);
    // [4..8): s_call_b64 s[30:31], 512
    words[1] = build_s_call_b64(30, (512 - 4 - 4) / 4, fixture.arch).value();
    // [8..12): s_endpgm
    words[2] = end;
    // [12..16): s_call_b64 s[30:31], 528 (enters cache boundary directly, bypassing load at 512)
    words[3] = build_s_call_b64(30, (528 - 12 - 4) / 4, fixture.arch).value();
    // [16..20): s_endpgm
    words[4] = end;

    // [512..540): global_load_b32 [512..524), s_wait_loadcnt 0 [524..528), global_inv [528..540)
    // [540..544): s_setpc_b64 s[30:31]
    const std::vector<uint32_t> body = test::ordinary_acquire_words(fixture.arch);
    ASSERT_EQ(body.size(), 7u);
    words.insert(words.end(), body.begin(), body.end());
    words.push_back(build_s_setpc_b64(30, fixture.arch).value());

    const std::vector<uint8_t> image = test::make_ordinary_words_elf(fixture, std::move(words));
    const FaultMutationContext context(image);
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> shared_inv =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(shared_inv.succeeded()) << error.message;
    ASSERT_EQ(shared_inv.value().sites().size(), 1u);
    const OrdinaryAcquireSite &site = shared_inv.value().sites().front();
    EXPECT_EQ(site.offset, 512u);
    EXPECT_EQ(site.path, OrdinaryAcquirePath::ExactFallthroughJoin);
    EXPECT_FALSE(site.cache_boundary_exclusive);

    const FailureOr<OrdinaryAcquireSelection> shared_sel =
        select_ordinary_acquire(shared_inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(shared_sel.succeeded()) << error.message;
    EXPECT_TRUE(apply_ordinary_wrong_address(context, shared_sel.value(), 4, error).succeeded())
        << error.message;

    const FailureOr<OrdinaryAcquireInventory> order_inv =
        discover_ordinary_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(order_inv.succeeded()) << error.message;
    EXPECT_TRUE(order_inv.value().sites().empty());

    const FailureOr<OrdinaryWeakenOrderResult> applied =
        apply_ordinary_weaken_order(context, shared_sel.value(), error);
    EXPECT_TRUE(applied.failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
    EXPECT_EQ(std::vector<uint8_t>(context.image().begin(), context.image().end()), image);
  }

  // 2. Additional hardware root (kernarg_preload) bypass on CDNA4 (gfx950): firmware root is
  // offset 0 and the second hardware root in KernelOwnerFlow::roots is offset 256. Placing
  // global_load_dword at 244 and s_waitcnt vmcnt(0) at 252 falling straight through to
  // buffer_inv at 256 leaves offset 256 with a single CFG predecessor and no call edges, so
  // ONLY flow.roots exposes the bypass.
  {
    const test::OrdinaryTargetCase &cdna4 = test::kCdna34OrdinaryCases[0]; // gfx950 wave64
    const uint32_t cdna4_nop = build_s_nop(0, cdna4.arch).value();
    std::vector<uint32_t> words(61, cdna4_nop); // [0..244)
    const std::vector<uint32_t> acquire = test::cdna34_ordinary_words(4, false);
    ASSERT_EQ(acquire.size(), 5u);
    // acquire[0..2) = global_load_dword [244..252), acquire[2] = s_waitcnt vmcnt(0) [252..256),
    // acquire[3..5) = buffer_inv sc1 [256..264).
    words.insert(words.end(), acquire.begin(), acquire.end());
    std::vector<uint8_t> image = test::make_ordinary_words_elf(cdna4, std::move(words));
    const AmdGpuCodeObject parsed(image.data(), image.size());
    const Section &text = *parsed.text_sections().front();
    const std::vector<KernelDescriptorInfo> descriptors = scan_kernel_descriptors(
        image, text.sectionOffset(), text.size(), text.sectionHeaderIndex());
    ASSERT_EQ(descriptors.size(), 1u);
    amdhsa::kernel_descriptor_t descriptor = descriptors[0].descriptor;
    RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, 1);
    std::memcpy(image.data() + descriptors[0].descriptor_file_offset, &descriptor,
                sizeof(descriptor));

    const FaultMutationContext context(image);
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> shared_inv =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(shared_inv.succeeded()) << error.message;
    ASSERT_EQ(shared_inv.value().sites().size(), 1u);
    const OrdinaryAcquireSite &site = shared_inv.value().sites().front();
    EXPECT_EQ(site.offset, 244u);
    EXPECT_EQ(site.path, OrdinaryAcquirePath::ExactFallthroughJoin);
    EXPECT_FALSE(site.cache_boundary_exclusive);

    const FailureOr<OrdinaryAcquireInventory> order_inv =
        discover_ordinary_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(order_inv.succeeded()) << error.message;
    EXPECT_TRUE(order_inv.value().sites().empty());

    const FailureOr<OrdinaryAcquireSelection> shared_sel =
        select_ordinary_acquire(shared_inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(shared_sel.succeeded()) << error.message;
    const FailureOr<OrdinaryWeakenOrderResult> applied =
        apply_ordinary_weaken_order(context, shared_sel.value(), error);
    EXPECT_TRUE(applied.failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
    EXPECT_EQ(std::vector<uint8_t>(context.image().begin(), context.image().end()), image);
  }
}

TEST(FaultOrdinaryWeakenOrder, QualifiedOrdinalsExcludeRejectedCandidatesWhilePreserving009) {
  // Kernel with two 009-qualified acquire loads:
  // - Load 0 at offset 4: shared fallthrough boundary (admitted by 009 as ordinal 0, rejected by
  //   011 because offset 24 has a bypassing predecessor from offset 0).
  // - Load 1 at offset 36: same-block exclusive acquire (admitted by 009 as ordinal 1, and
  //   admitted by 011 as ordinal 0 so Load 0 never masks Load 1).
  const test::OrdinaryTargetCase &fixture = test::kOrdinaryTargetCases[3]; // gfx1201 wave64
  std::vector<uint32_t> words{test::ordinary_vccz_branch(5, fixture.arch)};
  const std::array<uint32_t, 3> load0 = test::ordinary_load_words();
  words.insert(words.end(), load0.begin(), load0.end());
  words.push_back(test::kOrdinaryWaitLoadZero);
  words.push_back(test::kOrdinaryDelay);
  words.insert(words.end(), test::kOrdinaryAcquireCache.begin(), test::kOrdinaryAcquireCache.end());
  const uint64_t second_load_offset = words.size() * sizeof(uint32_t);
  ASSERT_EQ(second_load_offset, 36u);
  const std::vector<uint32_t> second_acquire = test::ordinary_acquire_words(fixture.arch, 2, 4);
  words.insert(words.end(), second_acquire.begin(), second_acquire.end());

  const FaultMutationContext context(test::make_ordinary_words_elf(fixture, std::move(words)));
  FaultMutationError error;

  // 009 keeps both sites at ordinals 0 (offset 4) and 1 (offset 36).
  const FailureOr<OrdinaryAcquireInventory> shared_inv =
      discover_ordinary_acquires(context, "test_kernel", error);
  ASSERT_TRUE(shared_inv.succeeded()) << error.message;
  ASSERT_EQ(shared_inv.value().sites().size(), 2u);
  EXPECT_EQ(shared_inv.value().sites()[0].offset, 4u);
  EXPECT_FALSE(shared_inv.value().sites()[0].cache_boundary_exclusive);
  EXPECT_EQ(shared_inv.value().sites()[1].offset, 36u);
  EXPECT_TRUE(shared_inv.value().sites()[1].cache_boundary_exclusive);

  const FailureOr<OrdinaryAcquireSelection> rejected_sel =
      select_ordinary_acquire(shared_inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(rejected_sel.succeeded()) << error.message;
  EXPECT_TRUE(apply_ordinary_wrong_address(context, rejected_sel.value(), 4, error).succeeded())
      << error.message;

  // 011 forms ordinals after its own admission: ordinal 0 is offset 36 (Load 1).
  const FailureOr<OrdinaryAcquireInventory> order_inv =
      discover_ordinary_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(order_inv.succeeded()) << error.message;
  ASSERT_EQ(order_inv.value().sites().size(), 1u);
  EXPECT_EQ(order_inv.value().sites()[0].offset, 36u);

  // Exact handle for rejected Load 0 fails closed without falling back to ordinal 0 (Load 1).
  EXPECT_TRUE(select_ordinary_acquire(order_inv.value(),
                                      {.exact = rejected_sel.value(), .ordinal = 0}, error)
                  .failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);

  // Selecting 011 ordinal 0 mutates Load 1's cache at [52..64) while preserving Load 0's cache.
  const FailureOr<OrdinaryAcquireSelection> order_sel =
      select_ordinary_acquire(order_inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(order_sel.succeeded()) << error.message;
  EXPECT_EQ(order_sel.value().site().offset, 36u);
  const FailureOr<OrdinaryWeakenOrderResult> mutant =
      apply_ordinary_weaken_order(context, order_sel.value(), error);
  ASSERT_TRUE(mutant.succeeded()) << error.message;
  const IndependentOrdinaryOrderOracle expected = {
      .load = {.offset = 36, .size = 12, .form = "global_load_b32"},
      .preserved_waits = {{.offset = 48, .size = 4, .form = "s_wait_loadcnt"}},
      .replaced_extents = {{.offset = 52, .size = 12}},
  };
  EXPECT_TRUE(matches_ordinary_order_oracle(context, expected, fixture.arch, mutant.value().image));
}

} // namespace
} // namespace rocjitsu
