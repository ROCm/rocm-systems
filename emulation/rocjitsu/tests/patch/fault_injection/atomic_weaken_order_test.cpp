// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "atomic_fixture.h"
#include "barrier_oracle.h"
#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/patch/fault_injection/atomic_weaken_order.h"
#include "rocjitsu/code/patch/fault_injection/atomic_wrong_address.h"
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
#include <utility>
#include <vector>

namespace rocjitsu {
namespace {

constexpr std::array<uint32_t, 3> kNativeGlobalWbDev = {0xee0b007cu, 2u << 18, 0};
constexpr std::array<uint32_t, 3> kNativeGlobalInvDev = {0xee0ac07cu, 2u << 18, 0};
constexpr uint32_t kWaitLoadZero = 0xbfc00000u;       // s_wait_loadcnt 0
constexpr uint32_t kWaitStoreZero = 0xbfc10000u;      // s_wait_storecnt 0
constexpr uint32_t kWaitStoreDscntZero = 0xbfc90000u; // s_wait_storecnt_dscnt 0
constexpr uint32_t kWaitLoadDscntZero = 0xbfc80000u;  // s_wait_loadcnt_dscnt 0
constexpr uint32_t kWaitStoreOne = 0xbfc10001u;       // s_wait_storecnt 1
constexpr uint32_t kWaitAluDepctr = 0xbf88ff9eu;      // s_wait_alu
constexpr std::array<uint32_t, 2> kDsAddU32 = {0xd8000000u, 0x00000000u};
constexpr std::array<uint32_t, 3> kGlobalAtomicAndNoReturn = {0xee0f0006u, 0x00880000u,
                                                              0x00000000u};
constexpr std::array<uint32_t, 3> kGlobalAtomicAndReturn = {0xee0f0006u, 0x00980000u, 0x00000000u};
constexpr std::array<uint32_t, 3> kBufferAtomicAddReturn = {
    0xc40d4000u, 1u | (4u << 9u) | (2u << 18u) | (1u << 20u), 2u};

const test::AtomicTargetCase &gfx1201_case(uint32_t wave) {
  return wave == 32 ? test::kAtomicTargetCases[2] : test::kAtomicTargetCases[3];
}

// Independent byte-for-byte ReplaceWithInst ELF oracle plus re-decode of the
// atomic instruction (verifying data opcode, TH/return, scope, and offset are
// untouched), descriptor preservation, and trampoline NOP/return verification.
testing::AssertionResult matches_atomic_order_oracle(const FaultMutationContext &source,
                                                     const AtomicOrderSite &site,
                                                     std::span<const AtomicOrderMember> removed,
                                                     IsaFamily arch,
                                                     std::span<const uint8_t> mutant) {
  const FailureOr<uint32_t> nop_word = build_s_nop(0, arch);
  if (nop_word.failed()) {
    return testing::AssertionFailure() << "failed to encode s_nop 0";
  }
  const uint32_t nop = nop_word.value();
  std::vector<uint8_t> nop_bytes(sizeof(nop));
  std::memcpy(nop_bytes.data(), &nop, sizeof(nop));

  const Section &text = *source.source().text_sections().front();
  const auto *text_bytes = reinterpret_cast<const uint8_t *>(text.data());
  std::vector<test::ExpectedReplacement> edits;
  edits.reserve(removed.size());
  for (const AtomicOrderMember &member : removed) {
    if (member.instruction_size == 0 || member.instruction_size % sizeof(uint32_t) != 0 ||
        member.offset + member.instruction_size > text.size()) {
      return testing::AssertionFailure() << "invalid removed member extent at " << member.offset;
    }
    edits.push_back({.offset = member.offset,
                     .expected = {text_bytes + member.offset,
                                  text_bytes + member.offset + member.instruction_size},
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
  const DecodeResult decoded_atomic =
      decoder->decode_window(words.subspan(site.offset / sizeof(uint32_t)), site.offset);
  if (decoded_atomic.failed() ||
      static_cast<uint32_t>(decoded_atomic.value()->size()) != site.instruction_size ||
      decoded_atomic.value()->mnemonic() != site.form) {
    return testing::AssertionFailure() << "atomic instruction at " << site.offset << " changed";
  }
  uint64_t cave_offset = text.size();
  for (const AtomicOrderMember &member : removed) {
    if (!test::branch_reaches(*decoder, mutant_text, member.offset, cave_offset)) {
      return testing::AssertionFailure() << "boundary slot at " << member.offset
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
                              member.offset + member.instruction_size)) {
      return testing::AssertionFailure()
             << "trampoline at " << cave_offset << " does not return to "
             << (member.offset + member.instruction_size);
    }
    cave_offset += 8;
  }
  return testing::AssertionSuccess();
}

void expect_no_order_edge(const test::AtomicTargetCase &fixture, std::vector<uint32_t> words,
                          AtomicOrderEdge edge, size_t ordinal = 0) {
  const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> inventory =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(inventory.succeeded()) << error.message;
  const FailureOr<AtomicOrderSelection> selected = select_atomic_weaken_order(
      inventory.value(), {.exact = std::nullopt, .ordinal = ordinal}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  EXPECT_FALSE(selected.value().site().order_supported);
  EXPECT_TRUE(apply_atomic_weaken_order(context, selected.value(), edge, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
}

void expect_acquire_only(const test::AtomicTargetCase &fixture, std::vector<uint32_t> words,
                         uint64_t invalidate_offset) {
  const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> inventory =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(inventory.succeeded()) << error.message;
  ASSERT_EQ(inventory.value().sites().size(), 1u);
  const AtomicOrderSite &site = inventory.value().sites().front();
  EXPECT_TRUE(site.release_members.empty());
  ASSERT_EQ(site.acquire_members.size(), 1u);
  EXPECT_EQ(site.acquire_members.front().offset, invalidate_offset);
  EXPECT_EQ(site.acquire_members.front().form, "global_inv");
  const FailureOr<AtomicOrderSelection> selected =
      select_atomic_weaken_order(inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  EXPECT_TRUE(apply_atomic_weaken_order(context, selected.value(), AtomicOrderEdge::Release, error)
                  .failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
  const FailureOr<AtomicOrderResult> result =
      apply_atomic_weaken_order(context, selected.value(), AtomicOrderEdge::Any, error);
  ASSERT_TRUE(result.succeeded()) << error.message;
  EXPECT_EQ(result.value().applied_edge, AtomicOrderEdge::Acquire);
  EXPECT_TRUE(matches_atomic_order_oracle(context, site, site.acquire_members, fixture.arch,
                                          result.value().image));
}

TEST(FaultAtomicWeakenOrder, AdjacentInvalidateCannotCompleteReturningFlatCas) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  const std::array<uint32_t, 3> cas =
      test::atomic_test_words(fixture, test::AtomicTestForm::FlatCas, 8);
  expect_no_order_edge(fixture,
                       {cas[0], cas[1], cas[2], kNativeGlobalInvDev[0], kNativeGlobalInvDev[1],
                        kNativeGlobalInvDev[2]},
                       AtomicOrderEdge::Acquire);
}

TEST(FaultAtomicWeakenOrder, RequiresInvalidateCoveringAtomicScope) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  for (const uint8_t scope : {2, 3}) {
    SCOPED_TRACE(static_cast<int>(scope));
    const std::array<uint32_t, 3> atomic = rdna4::build_vglobal(
        rdna4::kGlobalAtomicAddU32Vglobal, {.saddr = amdgpu::kModernNullSelector,
                                            .vdst = 6,
                                            .scope = scope,
                                            .th = 1,
                                            .vsrc = 4,
                                            .vaddr = 2});
    // A following acquire fence may cover only SE for DEV, or DEV for SYS.
    expect_no_order_edge(
        fixture,
        {atomic[0], atomic[1], atomic[2], kWaitLoadZero, 0xee0ac07cu, (scope - 1u) << 18, 0},
        AtomicOrderEdge::Acquire);
    expect_acquire_only(
        fixture, {atomic[0], atomic[1], atomic[2], kWaitLoadZero, 0xee0ac07cu, 3u << 18, 0}, 16);
  }
}

TEST(FaultAtomicWeakenOrder, ImageLoadInterruptsAcquireAndLimitsRedundantInvalidation) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  const std::array<uint32_t, 3> atomic =
      test::atomic_test_words(fixture, test::AtomicTestForm::GlobalAdd);
  // image_msaa_load has MemoryKind::Load but lacks the generic memory-op flag.
  constexpr std::array<uint32_t, 3> image = {0xe4460006u, 0x00001001u, 0x00070605u};
  const std::array<uint32_t, 3> &inv = kNativeGlobalInvDev;
  expect_no_order_edge(fixture,
                       {atomic[0], atomic[1], atomic[2], kWaitLoadZero, image[0], image[1],
                        image[2], inv[0], inv[1], inv[2]},
                       AtomicOrderEdge::Acquire);
  for (const size_t gap : {0u, 17u}) {
    SCOPED_TRACE(gap);
    std::vector<uint32_t> words = {atomic[0], atomic[1], atomic[2], kWaitLoadZero,
                                   inv[0],    inv[1],    inv[2]};
    words.insert(words.end(), gap, build_s_nop(0, fixture.arch).value());
    words.insert(words.end(), inv.begin(), inv.end());
    expect_no_order_edge(fixture, std::move(words), AtomicOrderEdge::Acquire);
  }
  expect_acquire_only(fixture,
                      {atomic[0], atomic[1], atomic[2], kWaitLoadZero, inv[0], inv[1], inv[2],
                       image[0], image[1], image[2], kWaitLoadZero, inv[0], inv[1], inv[2]},
                      16);
}

TEST(FaultAtomicWeakenOrder, RejectsCallBypassButAcceptsExclusivePollingExit) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  const std::array<uint32_t, 3> atomic =
      test::atomic_test_words(fixture, test::AtomicTestForm::GlobalAdd);
  const std::array<uint32_t, 3> &inv = kNativeGlobalInvDev;
  const uint32_t compare = rdna4::build_vopc(rdna4::kVCmpEqU32Vopc, {.src0 = 128, .vsrc1 = 6})[0];
  // Compare the completed result in v6 with zero and branch back six words.
  const std::vector<uint32_t> poll = {atomic[0], atomic[1],   atomic[2],   kWaitLoadZero,
                                      compare,   0xbfa4fffau, inv[0],      inv[1],
                                      inv[2],    0xee05007cu, 0x00080008u, 0x00000002u};
  expect_acquire_only(fixture, poll, 24);

  for (const bool polling : {false, true}) {
    SCOPED_TRACE(polling);
    // Both calls belong to test_kernel. The second enters directly at global_inv
    // despite the cache block having just one ordinary CFG predecessor.
    const uint32_t cache = polling ? 536 : 528;
    std::vector<uint32_t> words(128, build_s_nop(0, fixture.arch).value());
    words[0] = 0xbfa30002u; // s_cbranch_vccz to the second call at 12
    words[1] = build_s_call_b64(30, (512 - 8) / 4, fixture.arch).value();
    words[2] = build_s_endpgm(fixture.arch).value();
    words[3] = build_s_call_b64(30, (cache - 16) / 4, fixture.arch).value();
    words[4] = words[2];
    words.insert(words.end(), poll.begin(), poll.begin() + (polling ? 6 : 4));
    words.insert(words.end(), inv.begin(), inv.end());
    words.push_back(build_s_setpc_b64(30, fixture.arch).value());
    expect_no_order_edge(fixture, std::move(words), AtomicOrderEdge::Acquire);
  }
}

TEST(FaultAtomicWeakenOrder, SystemReleaseNeedsWritebackThenStoreDrain) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  const std::array<uint32_t, 3> atomic =
      rdna4::build_vglobal(rdna4::kGlobalAtomicAddU32Vglobal, {.saddr = amdgpu::kModernNullSelector,
                                                               .vdst = 6,
                                                               .scope = 3,
                                                               .th = 1,
                                                               .vsrc = 4,
                                                               .vaddr = 2});
  constexpr std::array<uint32_t, 3> wb = {0xee0b007cu, 3u << 18, 0};
  const std::vector<std::vector<uint32_t>> insufficient = {
      {wb[0], wb[1], wb[2]},
      {kWaitStoreZero},
      {kWaitStoreZero, wb[0], wb[1], wb[2]},
      {wb[0], wb[1], wb[2], kWaitStoreOne},
      {wb[0], 2u << 18, wb[2], kWaitStoreZero}};
  for (std::vector<uint32_t> prefix : insufficient) {
    SCOPED_TRACE(testing::PrintToString(prefix));
    prefix.insert(prefix.end(), atomic.begin(), atomic.end());
    expect_no_order_edge(fixture, std::move(prefix), AtomicOrderEdge::Release);
  }
  expect_no_order_edge(fixture,
                       {kNativeGlobalWbDev[0], kNativeGlobalWbDev[1], kNativeGlobalWbDev[2],
                        kBufferAtomicAddReturn[0], kBufferAtomicAddReturn[1],
                        kBufferAtomicAddReturn[2]},
                       AtomicOrderEdge::Release);
  const FaultMutationContext context(test::make_atomic_sequence_elf(
      fixture, {wb[0], wb[1], wb[2], kWaitStoreZero, atomic[0], atomic[1], atomic[2]}));
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> inventory =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(inventory.succeeded()) << error.message;
  const FailureOr<AtomicOrderSelection> selected =
      select_atomic_weaken_order(inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  const AtomicOrderSite &site = selected.value().site();
  ASSERT_EQ(site.release_members.size(), 2u);
  EXPECT_EQ(site.release_members[0].offset, 0u);
  EXPECT_EQ(site.release_members[1].offset, 12u);
  const FailureOr<AtomicOrderResult> result =
      apply_atomic_weaken_order(context, selected.value(), AtomicOrderEdge::Release, error);
  ASSERT_TRUE(result.succeeded()) << error.message;
  EXPECT_TRUE(matches_atomic_order_oracle(context, site, site.release_members, fixture.arch,
                                          result.value().image));
}

TEST(FaultAtomicWeakenOrder, DoesNotClaimCompletionOfPreviousNoReturnAtomic) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  // CU-mode workgroup acq_rel followed by an agent monotonic add at another address.
  const std::array<uint32_t, 3> first = rdna4::build_vglobal(
      rdna4::kGlobalAtomicAddU32Vglobal,
      {.saddr = amdgpu::kModernNullSelector, .scope = 0, .vsrc = 4, .vaddr = 2});
  const std::array<uint32_t, 3> second = rdna4::build_vglobal(
      rdna4::kGlobalAtomicAddU32Vglobal,
      {.saddr = amdgpu::kModernNullSelector, .scope = 2, .vsrc = 4, .vaddr = 6});
  expect_no_order_edge(
      fixture, {first[0], first[1], first[2], kWaitStoreZero, second[0], second[1], second[2]},
      AtomicOrderEdge::Release, 1);
}

TEST(FaultAtomicWeakenOrder, SurvivingPublicationWaitForcesAcquireFallback) {
  for (const uint32_t wave : {32u, 64u}) {
    SCOPED_TRACE(wave);
    const test::AtomicTargetCase &fixture = gfx1201_case(wave);
    const std::array<uint32_t, 3> atomic = rdna4::build_vglobal(
        rdna4::kGlobalAtomicAddU32Vglobal, {.saddr = amdgpu::kModernNullSelector,
                                            .vdst = 5,
                                            .scope = 2,
                                            .th = 1,
                                            .vsrc = 4,
                                            .vaddr = 2});
    const std::array<uint32_t, 3> &inv = kNativeGlobalInvDev;
    // ConSan publication.s: the retained load/DS wait completes ds_store_b32 v7, v8.
    const std::array<uint32_t, 2> store =
        rdna4::build_vds(rdna4::kDsStoreB32Vds, {.addr = 7, .data0 = 8});
    expect_acquire_only(fixture,
                        {store[0], store[1], 0x7e080281u, kWaitStoreZero, kWaitLoadDscntZero,
                         atomic[0], atomic[1], atomic[2], kWaitLoadZero, inv[0], inv[1], inv[2]},
                        36);
    for (const uint32_t spacer :
         {build_s_nop(0, fixture.arch).value(), build_s_mov_b32(8, 128, fixture.arch).value()}) {
      SCOPED_TRACE(spacer);
      expect_acquire_only(fixture,
                          {0xee06807cu, 0x04000000u, 0x00000002u, kWaitStoreZero, spacer,
                           kWaitStoreZero, atomic[0], atomic[1], atomic[2], kWaitLoadZero, inv[0],
                           inv[1], inv[2]},
                          40);
    }
  }
}

TEST(FaultAtomicWeakenOrder, CapabilitiesCoverAdmittedTargetsWavesAndVmemFamilies) {
  const std::vector<AtomicOrderCapability> capabilities = atomic_weaken_order_capabilities();
  EXPECT_EQ(capabilities.size(), 17u);
  const auto has_row = [&](rj_code_target_id_t target, uint32_t wave, std::string_view family) {
    return std::ranges::any_of(capabilities, [&](const AtomicOrderCapability &row) {
      return row.target == target && row.wave_size == wave && row.family == family;
    });
  };
  for (const uint32_t wave : {32u, 64u}) {
    for (const std::string_view family : {"flat_atomic", "global_atomic", "buffer_atomic"}) {
      EXPECT_TRUE(has_row(ROCJITSU_CODE_TARGET_GFX1201, wave, family)) << wave << " " << family;
    }
  }
  for (const std::string_view family : {"flat_atomic", "global_atomic", "buffer_atomic"}) {
    EXPECT_TRUE(has_row(ROCJITSU_CODE_TARGET_GFX1250, 32u, family)) << family;
  }
  for (const rj_code_target_id_t target :
       {ROCJITSU_CODE_TARGET_GFX950, ROCJITSU_CODE_TARGET_GFX942}) {
    for (const std::string_view family : {"flat_atomic", "global_atomic"}) {
      EXPECT_TRUE(has_row(target, 64u, family)) << family;
    }
  }
  for (const uint32_t wave : {32u, 64u}) {
    for (const std::string_view family : {"flat_atomic", "global_atomic"}) {
      EXPECT_TRUE(has_row(ROCJITSU_CODE_TARGET_GFX1100, wave, family)) << wave << " " << family;
    }
  }
}

TEST(FaultAtomicWeakenOrder, SelectsExplicitReleaseAcquireAndAnyEdgesPreservingOppositeAndTh) {
  for (const uint32_t wave : {32u, 64u}) {
    SCOPED_TRACE(wave);
    const test::AtomicTargetCase &fixture = gfx1201_case(wave);
    const std::array<uint32_t, 3> flat_rel =
        test::atomic_test_words(fixture, test::AtomicTestForm::FlatAdd, 4);
    const std::array<uint32_t, 3> flat_acq =
        test::atomic_test_words(fixture, test::AtomicTestForm::FlatCas, 8);
    // The DEV release waits for stores. The returning FLAT CAS must complete
    // both its global and LDS paths before the invalidate.
    std::vector<uint32_t> words;
    words.push_back(kWaitStoreZero);
    words.insert(words.end(), flat_rel.begin(), flat_rel.end());
    words.insert(words.end(), flat_acq.begin(), flat_acq.end());
    words.push_back(kWaitLoadDscntZero);
    words.insert(words.end(), kNativeGlobalInvDev.begin(), kNativeGlobalInvDev.end());

    const std::vector<uint8_t> image = test::make_atomic_sequence_elf(fixture, std::move(words));
    const FaultMutationContext context(image);
    FaultMutationError error;
    const FailureOr<AtomicOrderInventory> inventory =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inventory.succeeded()) << error.message;
    ASSERT_EQ(inventory.value().sites().size(), 2u);

    const AtomicOrderSite &site0 = inventory.value().sites()[0];
    const AtomicOrderSite &site1 = inventory.value().sites()[1];
    EXPECT_EQ(site0.offset, 4u);
    EXPECT_TRUE(site0.order_supported);
    ASSERT_EQ(site0.release_members.size(), 1u);
    EXPECT_EQ(site0.release_members[0].offset, 0u);
    EXPECT_EQ(site0.release_members[0].form, "s_wait_storecnt");
    EXPECT_TRUE(site0.acquire_members.empty());

    EXPECT_EQ(site1.offset, 16u);
    EXPECT_EQ(site1.form, "flat_atomic_cmpswap_b32");
    EXPECT_TRUE(site1.order_supported);
    EXPECT_TRUE(site1.release_members.empty());
    ASSERT_EQ(site1.acquire_members.size(), 1u);
    EXPECT_EQ(site1.acquire_members[0].offset, 32u);
    EXPECT_EQ(site1.acquire_members[0].form, "global_inv");

    const FailureOr<AtomicOrderSelection> sel0 =
        select_atomic_weaken_order(inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    const FailureOr<AtomicOrderSelection> sel1 =
        select_atomic_weaken_order(inventory.value(), {.exact = std::nullopt, .ordinal = 1}, error);
    ASSERT_TRUE(sel0.succeeded() && sel1.succeeded());

    // Exact handle takes precedence over ordinal 0.
    const FailureOr<AtomicOrderSelection> exact_sel1 =
        select_atomic_weaken_order(inventory.value(), {.exact = sel1.value(), .ordinal = 0}, error);
    ASSERT_TRUE(exact_sel1.succeeded());
    EXPECT_EQ(exact_sel1.value().site().offset, 16u);

    // Explicit Release on site 0 removes the store wait only.
    const FailureOr<AtomicOrderResult> rel_result =
        apply_atomic_weaken_order(context, sel0.value(), AtomicOrderEdge::Release, error);
    ASSERT_TRUE(rel_result.succeeded()) << error.message;
    EXPECT_EQ(rel_result.value().applied_edge, AtomicOrderEdge::Release);
    EXPECT_EQ(rel_result.value().physical_edit_count, 1u);
    EXPECT_TRUE(matches_atomic_order_oracle(context, site0, site0.release_members, fixture.arch,
                                            rel_result.value().image));

    // Explicit Acquire on site 0 fails closed (absent edge).
    EXPECT_TRUE(
        apply_atomic_weaken_order(context, sel0.value(), AtomicOrderEdge::Acquire, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);

    // Explicit Acquire and Any on site 1 (returning CAS) remove global_inv only, keeping CAS/TH.
    for (const AtomicOrderEdge edge : {AtomicOrderEdge::Acquire, AtomicOrderEdge::Any}) {
      const FailureOr<AtomicOrderResult> acq_result =
          apply_atomic_weaken_order(context, exact_sel1.value(), edge, error);
      ASSERT_TRUE(acq_result.succeeded()) << error.message;
      EXPECT_EQ(acq_result.value().applied_edge, AtomicOrderEdge::Acquire);
      EXPECT_EQ(acq_result.value().physical_edit_count, 1u);
      EXPECT_TRUE(matches_atomic_order_oracle(context, site1, site1.acquire_members, fixture.arch,
                                              acq_result.value().image));
    }

    // Explicit Release on site 1 fails closed.
    EXPECT_TRUE(
        apply_atomic_weaken_order(context, sel1.value(), AtomicOrderEdge::Release, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
  }
}

TEST(FaultAtomicWeakenOrder, AcqRelAtomicSelectsReleaseForAnyAndPreservesOppositeEdge) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  // global_wb + s_wait_storecnt 0 + global_atomic_and_b32 (returning) + s_wait_loadcnt 0 +
  // global_inv.
  std::vector<uint32_t> words;
  words.insert(words.end(), kNativeGlobalWbDev.begin(), kNativeGlobalWbDev.end());
  words.push_back(kWaitStoreZero);
  words.insert(words.end(), kGlobalAtomicAndReturn.begin(), kGlobalAtomicAndReturn.end());
  words.push_back(kWaitLoadZero);
  words.insert(words.end(), kNativeGlobalInvDev.begin(), kNativeGlobalInvDev.end());

  const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> inventory =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(inventory.succeeded()) << error.message;
  ASSERT_EQ(inventory.value().sites().size(), 1u);
  const AtomicOrderSite &site = inventory.value().sites().front();
  ASSERT_EQ(site.release_members.size(), 2u);
  EXPECT_EQ(site.release_members[0].form, "global_wb");
  EXPECT_EQ(site.release_members[1].form, "s_wait_storecnt");
  ASSERT_EQ(site.acquire_members.size(), 1u);
  EXPECT_EQ(site.acquire_members[0].form, "global_inv");

  const FailureOr<AtomicOrderSelection> sel =
      select_atomic_weaken_order(inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(sel.succeeded());

  // Any selects the complete Release boundary (both global_wb and s_wait_storecnt 0) atomically,
  // preserving the atomic, s_wait_loadcnt 0, and global_inv.
  const FailureOr<AtomicOrderResult> any_result =
      apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Any, error);
  ASSERT_TRUE(any_result.succeeded()) << error.message;
  EXPECT_EQ(any_result.value().applied_edge, AtomicOrderEdge::Release);
  EXPECT_EQ(any_result.value().logical_mutation_count, 1u);
  EXPECT_EQ(any_result.value().physical_edit_count, 2u);
  EXPECT_TRUE(matches_atomic_order_oracle(context, site, site.release_members, fixture.arch,
                                          any_result.value().image));

  // Acquire removes only global_inv, preserving global_wb, s_wait_storecnt 0, atomic, and load
  // wait.
  const FailureOr<AtomicOrderResult> acq_result =
      apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Acquire, error);
  ASSERT_TRUE(acq_result.succeeded()) << error.message;
  EXPECT_EQ(acq_result.value().applied_edge, AtomicOrderEdge::Acquire);
  EXPECT_EQ(acq_result.value().physical_edit_count, 1u);
  EXPECT_TRUE(matches_atomic_order_oracle(context, site, site.acquire_members, fixture.arch,
                                          acq_result.value().image));
}

TEST(FaultAtomicWeakenOrder, NoReturnReleaseWaitAndWaitAluAndBufferAtomic) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);

  // 1) No-return global_atomic_and_b32 preceded by s_wait_storecnt_dscnt 0.
  {
    std::vector<uint32_t> words = {kWaitStoreDscntZero};
    words.insert(words.end(), kGlobalAtomicAndNoReturn.begin(), kGlobalAtomicAndNoReturn.end());
    const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
    FaultMutationError error;
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    ASSERT_EQ(inv.value().sites()[0].release_members.size(), 1u);
    EXPECT_EQ(inv.value().sites()[0].release_members[0].offset, 0u);
    EXPECT_EQ(inv.value().sites()[0].release_members[0].form, "s_wait_storecnt_dscnt");
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    const FailureOr<AtomicOrderResult> res =
        apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Any, error);
    ASSERT_TRUE(res.succeeded()) << error.message;
    EXPECT_TRUE(matches_atomic_order_oracle(context, inv.value().sites()[0],
                                            inv.value().sites()[0].release_members, fixture.arch,
                                            res.value().image));
  }

  // 2) s_wait_storecnt 0 followed by s_wait_alu before global_atomic_and_b32:
  // removes only s_wait_storecnt 0 and preserves s_wait_alu!
  {
    std::vector<uint32_t> words = {kWaitStoreZero, kWaitAluDepctr};
    words.insert(words.end(), kGlobalAtomicAndReturn.begin(), kGlobalAtomicAndReturn.end());
    const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
    FaultMutationError error;
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    ASSERT_EQ(inv.value().sites()[0].release_members.size(), 1u);
    EXPECT_EQ(inv.value().sites()[0].release_members[0].offset, 0u);
    EXPECT_EQ(inv.value().sites()[0].release_members[0].form, "s_wait_storecnt");
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    const FailureOr<AtomicOrderResult> res =
        apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Release, error);
    ASSERT_TRUE(res.succeeded()) << error.message;
    EXPECT_TRUE(matches_atomic_order_oracle(context, inv.value().sites()[0],
                                            inv.value().sites()[0].release_members, fixture.arch,
                                            res.value().image));
  }

  // 3) Returning DEV buffer_atomic_add_u32 preceded by a store drain.
  {
    std::vector<uint32_t> words = {kWaitStoreZero};
    words.insert(words.end(), kBufferAtomicAddReturn.begin(), kBufferAtomicAddReturn.end());
    const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
    FaultMutationError error;
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_EQ(inv.value().sites()[0].form, "buffer_atomic_add_u32");
    ASSERT_EQ(inv.value().sites()[0].release_members.size(), 1u);
    EXPECT_EQ(inv.value().sites()[0].release_members[0].form, "s_wait_storecnt");
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    const FailureOr<AtomicOrderResult> res =
        apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Any, error);
    ASSERT_TRUE(res.succeeded()) << error.message;
    EXPECT_TRUE(matches_atomic_order_oracle(context, inv.value().sites()[0],
                                            inv.value().sites()[0].release_members, fixture.arch,
                                            res.value().image));
  }
}

TEST(FaultAtomicWeakenOrder, DsKeepsSourceOrdinalAndFailsClosedPlusControls) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  const std::array<uint32_t, 3> flat_add =
      test::atomic_test_words(fixture, test::AtomicTestForm::FlatAdd, 0);

  // DS atomic at ordinal 0 keeps its source ordinal (matching AtomicWrongAddress) and fails closed
  // with UnsupportedForm; the ordered flat atomic remains ordinal 1.
  std::vector<uint32_t> words(kDsAddU32.begin(), kDsAddU32.end());
  words.insert(words.end(), kNativeGlobalWbDev.begin(), kNativeGlobalWbDev.end());
  words.push_back(kWaitStoreZero);
  words.insert(words.end(), flat_add.begin(), flat_add.end());
  const std::vector<uint8_t> image = test::make_atomic_sequence_elf(fixture, std::move(words));
  const FaultMutationContext context(image);
  const FaultMutationContext foreign(image);
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> order_inv =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(order_inv.succeeded()) << error.message;
  const FailureOr<AtomicInventory> addr_inv =
      discover_atomic_wrong_address(context, "test_kernel", error);
  ASSERT_TRUE(addr_inv.succeeded()) << error.message;
  ASSERT_EQ(order_inv.value().sites().size(), 2u);
  ASSERT_EQ(addr_inv.value().sites().size(), 2u);
  EXPECT_EQ(order_inv.value().sites()[0].offset, addr_inv.value().sites()[0].offset);
  EXPECT_EQ(order_inv.value().sites()[1].offset, addr_inv.value().sites()[1].offset);
  EXPECT_FALSE(order_inv.value().sites()[0].order_supported);
  EXPECT_TRUE(order_inv.value().sites()[1].order_supported);

  const FailureOr<AtomicOrderSelection> ds_sel =
      select_atomic_weaken_order(order_inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(ds_sel.succeeded());
  EXPECT_TRUE(
      apply_atomic_weaken_order(context, ds_sel.value(), AtomicOrderEdge::Any, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);

  // Foreign, empty, and expired selections fail with BadIdentity.
  const FailureOr<AtomicOrderSelection> valid_sel =
      select_atomic_weaken_order(order_inv.value(), {.exact = std::nullopt, .ordinal = 1}, error);
  ASSERT_TRUE(valid_sel.succeeded());
  EXPECT_TRUE(
      apply_atomic_weaken_order(foreign, valid_sel.value(), AtomicOrderEdge::Any, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
  EXPECT_TRUE(
      apply_atomic_weaken_order(context, AtomicOrderSelection{}, AtomicOrderEdge::Any, error)
          .failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);

  // Rejects non-native global_wb/global_inv, non-zero store wait, intervening s_nop without wait,
  // and unordered returning atomic (TH is not an ordering bit).
  const uint32_t nop = build_s_nop(0, fixture.arch).value();
  const std::vector<std::vector<uint32_t>> rejected_boundaries = {
      // Unordered returning flat atomic (TH=1 alone is NOT an ordering boundary)
      {flat_add[0], flat_add[1], flat_add[2]},
      // Non-native handwritten global_wb (saddr=0, scope=0)
      {0xee0b0000u, 0, 0, flat_add[0], flat_add[1], flat_add[2]},
      // Non-native handwritten global_inv (saddr=0, scope=0)
      {flat_add[0], flat_add[1], flat_add[2], 0xee0ac000u, 0, 0},
      // Correct scope and completion isolate the non-native SADDR field.
      {0xee0b0000u, 2u << 18, 0, kWaitStoreZero, flat_add[0], flat_add[1], flat_add[2]},
      {flat_add[0], flat_add[1], flat_add[2], kWaitLoadDscntZero, 0xee0ac000u, 2u << 18, 0},
      // Non-zero s_wait_storecnt 1 before atomic
      {kWaitStoreOne, kGlobalAtomicAndNoReturn[0], kGlobalAtomicAndNoReturn[1],
       kGlobalAtomicAndNoReturn[2]},
      // Intervening s_nop between global_wb and atomic breaks release association
      {kNativeGlobalWbDev[0], kNativeGlobalWbDev[1], kNativeGlobalWbDev[2], nop, flat_add[0],
       flat_add[1], flat_add[2]},
      // Intervening s_nop without wait between atomic and global_inv breaks acquire association
      {flat_add[0], flat_add[1], flat_add[2], nop, kNativeGlobalInvDev[0], kNativeGlobalInvDev[1],
       kNativeGlobalInvDev[2]},
  };
  for (size_t index = 0; index < rejected_boundaries.size(); ++index) {
    SCOPED_TRACE(index);
    const FaultMutationContext bad_ctx(
        test::make_atomic_sequence_elf(fixture, rejected_boundaries[index]));
    const FailureOr<AtomicOrderInventory> bad_inv =
        discover_atomic_weaken_order(bad_ctx, "test_kernel", error);
    ASSERT_TRUE(bad_inv.succeeded()) << error.message;
    ASSERT_EQ(bad_inv.value().sites().size(), 1u);
    EXPECT_FALSE(bad_inv.value().sites()[0].order_supported);
    const FailureOr<AtomicOrderSelection> bad_sel =
        select_atomic_weaken_order(bad_inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(bad_sel.succeeded());
    EXPECT_TRUE(
        apply_atomic_weaken_order(bad_ctx, bad_sel.value(), AtomicOrderEdge::Any, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
  }
}

TEST(FaultAtomicWeakenOrder, RejectsSharedJoinAcquireBoundary) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  const std::array<uint32_t, 3> atomic =
      test::atomic_test_words(fixture, test::AtomicTestForm::GlobalAdd, 0);
  // [0..4)   s_cbranch_scc0 +5 -> 24 (atomic path)
  // [4..16)  global_load_b32 v8, v[2:3], off scope:SCOPE_DEV
  // [16..20) s_wait_loadcnt 0
  // [20..24) s_branch +4 -> 40 (shared join)
  // [24..36) global_atomic_add_u32
  // [36..40) s_wait_loadcnt 0 (falls through to 40)
  // [40..52) global_inv scope:SCOPE_DEV (shared by ordinary load and atomic)
  std::vector<uint32_t> words = {
      0xbfa10005u,
      0xee05007cu,
      0x00080008u,
      0x00000002u,
      kWaitLoadZero,
      0xbfa00004u,
      atomic[0],
      atomic[1],
      atomic[2],
      kWaitLoadZero,
      kNativeGlobalInvDev[0],
      kNativeGlobalInvDev[1],
      kNativeGlobalInvDev[2],
  };
  const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> inv =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(inv.succeeded()) << error.message;
  ASSERT_EQ(inv.value().sites().size(), 1u);
  EXPECT_EQ(inv.value().sites()[0].offset, 24u);
  EXPECT_FALSE(inv.value().sites()[0].order_supported);
  EXPECT_TRUE(inv.value().sites()[0].acquire_members.empty());
  const FailureOr<AtomicOrderSelection> sel =
      select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(sel.succeeded());
  EXPECT_TRUE(
      apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Acquire, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
}

TEST(FaultAtomicWeakenOrder, RemovesAllRedundantStoreWaitsInReleaseSuffix) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  const std::array<uint32_t, 3> flat =
      test::atomic_test_words(fixture, test::AtomicTestForm::FlatAdd, 0);
  // [0..12)  global_store_b32 v[2:3], v8, off
  // [12..16) s_wait_storecnt 0
  // [16..20) s_wait_storecnt_dscnt 0
  // [20..32) flat_atomic_add_u32
  std::vector<uint32_t> words = {
      0xee06807cu,         0x04000000u, 0x00000002u, kWaitStoreZero,
      kWaitStoreDscntZero, flat[0],     flat[1],     flat[2],
  };
  const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> inv =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(inv.succeeded()) << error.message;
  ASSERT_EQ(inv.value().sites().size(), 1u);
  const AtomicOrderSite &site = inv.value().sites()[0];
  ASSERT_EQ(site.release_members.size(), 2u);
  EXPECT_EQ(site.release_members[0].offset, 12u);
  EXPECT_EQ(site.release_members[0].form, "s_wait_storecnt");
  EXPECT_EQ(site.release_members[1].offset, 16u);
  EXPECT_EQ(site.release_members[1].form, "s_wait_storecnt_dscnt");

  const FailureOr<AtomicOrderSelection> sel =
      select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(sel.succeeded());
  const FailureOr<AtomicOrderResult> result =
      apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Release, error);
  ASSERT_TRUE(result.succeeded()) << error.message;
  EXPECT_EQ(result.value().physical_edit_count, 2u);
  EXPECT_TRUE(matches_atomic_order_oracle(context, site, site.release_members, fixture.arch,
                                          result.value().image));

  // Verify no surviving wait remains between global_store_b32 [0..12) and the atomic [20..32):
  // both wait slots now splice to s_nop trampolines verified by matches_atomic_order_oracle().
  const AmdGpuCodeObject mutant_elf(result.value().image.data(), result.value().image.size());
  ASSERT_TRUE(mutant_elf.is_valid());
  const Section &text = *mutant_elf.text_sections().front();
  std::unique_ptr<Decoder> decoder = Decoder::create(default_isa_target_registry(), fixture.target);
  ASSERT_NE(decoder, nullptr);
  const std::span<const uint32_t> mutant_words(reinterpret_cast<const uint32_t *>(text.data()),
                                               text.size() / sizeof(uint32_t));
  for (uint64_t offset = 12; offset < 20;) {
    const DecodeResult decoded = decoder->decode_window(mutant_words.subspan(offset / 4), offset);
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value()->mnemonic(), "s_branch");
    offset += static_cast<uint64_t>(decoded.value()->size());
  }
}

TEST(FaultAtomicWeakenOrder, CombinedReleaseWaitGuardsPendingLdsRegisterResults) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  const std::array<uint32_t, 3> atomic =
      test::atomic_test_words(fixture, test::AtomicTestForm::GlobalAdd, 0);
  constexpr std::array<uint32_t, 2> kDsLoadB32 = {0xd8d80000u, 0x08000000u};
  constexpr std::array<uint32_t, 2> kDsStoreB32 = {0xd8340000u, 0x00080000u};
  constexpr uint32_t kWaitDscntZero = 0xbfc60000u; // s_wait_dscnt 0
  const uint32_t nop = build_s_nop(0, fixture.arch).value();
  FaultMutationError error;

  // 1. Same-block pending ds_load_b32 before s_wait_storecnt_dscnt 0 must be rejected.
  {
    const FaultMutationContext ctx(
        test::make_atomic_sequence_elf(fixture, {kDsLoadB32[0], kDsLoadB32[1], kWaitStoreDscntZero,
                                                 atomic[0], atomic[1], atomic[2]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(ctx, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_TRUE(inv.value().sites()[0].release_members.empty());
  }

  // 2. Incoming CFG predecessor with pending ds_load_b32 before s_wait_storecnt_dscnt 0 must be
  // rejected.
  {
    const FaultMutationContext ctx(test::make_atomic_sequence_elf(
        fixture, {kDsLoadB32[0], kDsLoadB32[1], 0xbfa10001u, nop, kWaitStoreDscntZero, atomic[0],
                  atomic[1], atomic[2]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(ctx, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_TRUE(inv.value().sites()[0].release_members.empty());
  }

  // 3. ds_store_b32 writes LDS memory (no register destination), so s_wait_storecnt_dscnt 0
  // remains admitted for LDS publication weakening.
  {
    const FaultMutationContext ctx(test::make_atomic_sequence_elf(
        fixture,
        {kDsStoreB32[0], kDsStoreB32[1], kWaitStoreDscntZero, atomic[0], atomic[1], atomic[2]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(ctx, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    ASSERT_EQ(inv.value().sites()[0].release_members.size(), 1u);
    EXPECT_EQ(inv.value().sites()[0].release_members[0].offset, 8u);
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    const FailureOr<AtomicOrderResult> res =
        apply_atomic_weaken_order(ctx, sel.value(), AtomicOrderEdge::Release, error);
    ASSERT_TRUE(res.succeeded()) << error.message;
    EXPECT_TRUE(matches_atomic_order_oracle(ctx, inv.value().sites()[0],
                                            inv.value().sites()[0].release_members, fixture.arch,
                                            res.value().image));
  }

  // 4. An earlier s_wait_dscnt 0 drains ds_load_b32 and stays intact, so removing
  // s_wait_storecnt_dscnt 0 preserves register readiness.
  {
    const FaultMutationContext ctx(test::make_atomic_sequence_elf(
        fixture, {kDsLoadB32[0], kDsLoadB32[1], kWaitDscntZero, kWaitStoreDscntZero, atomic[0],
                  atomic[1], atomic[2]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(ctx, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    ASSERT_EQ(inv.value().sites()[0].release_members.size(), 1u);
    EXPECT_EQ(inv.value().sites()[0].release_members[0].offset, 12u);
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    const FailureOr<AtomicOrderResult> res =
        apply_atomic_weaken_order(ctx, sel.value(), AtomicOrderEdge::Release, error);
    ASSERT_TRUE(res.succeeded()) << error.message;
    EXPECT_TRUE(matches_atomic_order_oracle(ctx, inv.value().sites()[0],
                                            inv.value().sites()[0].release_members, fixture.arch,
                                            res.value().image));
  }

  // 5. Finite nonzero DSCNT constraint (s_wait_storecnt_dscnt storecnt=0, dscnt=1) must also
  // guard pending ds_load_b32, while ds_store_b32 (no register result) remains admitted.
  constexpr uint32_t kWaitStoreZeroDscntOne = 0xbfc90001u;
  {
    const FaultMutationContext ctx(test::make_atomic_sequence_elf(
        fixture,
        {kDsLoadB32[0], kDsLoadB32[1], kWaitStoreZeroDscntOne, atomic[0], atomic[1], atomic[2]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(ctx, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_TRUE(inv.value().sites()[0].release_members.empty());
  }
  {
    const FaultMutationContext ctx(test::make_atomic_sequence_elf(
        fixture,
        {kDsStoreB32[0], kDsStoreB32[1], kWaitStoreZeroDscntOne, atomic[0], atomic[1], atomic[2]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(ctx, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    ASSERT_EQ(inv.value().sites()[0].release_members.size(), 1u);
  }
}

TEST(FaultAtomicWeakenOrder, RejectsUnrelatedOrIncompleteWaitAsAcquireEvidence) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  const std::array<uint32_t, 3> global_atomic =
      test::atomic_test_words(fixture, test::AtomicTestForm::GlobalAdd, 0);
  const std::array<uint32_t, 3> flat_atomic =
      test::atomic_test_words(fixture, test::AtomicTestForm::FlatAdd, 0);
  constexpr uint32_t kWaitKmcntZero = 0xbfc70000u; // s_wait_kmcnt 0
  constexpr uint32_t kWaitLoadOne = 0xbfc00001u;   // s_wait_loadcnt 1
  constexpr uint32_t kWaitDscntZero = 0xbfc60000u; // s_wait_dscnt 0
  FaultMutationError error;

  // 1. Returning global_atomic_add_u32 completes on LOADCNT; unrelated or nonzero waits
  // between the atomic and global_inv must not qualify as acquire evidence.
  for (const uint32_t unrelated_wait :
       {kWaitKmcntZero, kWaitAluDepctr, kWaitStoreZero, kWaitDscntZero, kWaitLoadOne}) {
    SCOPED_TRACE(unrelated_wait);
    const FaultMutationContext ctx(test::make_atomic_sequence_elf(
        fixture, {global_atomic[0], global_atomic[1], global_atomic[2], unrelated_wait,
                  kNativeGlobalInvDev[0], kNativeGlobalInvDev[1], kNativeGlobalInvDev[2]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(ctx, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_TRUE(inv.value().sites()[0].acquire_members.empty());
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    EXPECT_TRUE(
        apply_atomic_weaken_order(ctx, sel.value(), AtomicOrderEdge::Acquire, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
  }

  // 2. Returning flat_atomic_add_u32 requires BOTH LOADCNT and DSCNT completion:
  // loadcnt-only or dscnt-only waits are incomplete and must be rejected.
  for (const uint32_t partial_flat_wait : {kWaitLoadZero, kWaitDscntZero, kWaitKmcntZero}) {
    SCOPED_TRACE(partial_flat_wait);
    const FaultMutationContext ctx(test::make_atomic_sequence_elf(
        fixture, {flat_atomic[0], flat_atomic[1], flat_atomic[2], partial_flat_wait,
                  kNativeGlobalInvDev[0], kNativeGlobalInvDev[1], kNativeGlobalInvDev[2]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(ctx, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_TRUE(inv.value().sites()[0].acquire_members.empty());
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    EXPECT_TRUE(
        apply_atomic_weaken_order(ctx, sel.value(), AtomicOrderEdge::Acquire, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
  }

  // 3. Positive FLAT controls: combined s_wait_loadcnt_dscnt 0 OR split s_wait_loadcnt 0 +
  // s_wait_dscnt 0 satisfy both VMEM and DS obligations and admit global_inv.
  for (const std::vector<uint32_t> &complete_waits :
       std::vector<std::vector<uint32_t>>{{kWaitLoadDscntZero}, {kWaitLoadZero, kWaitDscntZero}}) {
    std::vector<uint32_t> words = {flat_atomic[0], flat_atomic[1], flat_atomic[2]};
    words.insert(words.end(), complete_waits.begin(), complete_waits.end());
    words.insert(words.end(), kNativeGlobalInvDev.begin(), kNativeGlobalInvDev.end());
    const FaultMutationContext ctx(test::make_atomic_sequence_elf(fixture, std::move(words)));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(ctx, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_TRUE(inv.value().sites()[0].order_supported);
    ASSERT_EQ(inv.value().sites()[0].acquire_members.size(), 1u);
    EXPECT_EQ(inv.value().sites()[0].acquire_members[0].form, "global_inv");
  }
}

TEST(FaultAtomicWeakenOrder, RejectsReleaseSuffixWhenRetainedWaitMaintainsBoundary) {
  const test::AtomicTargetCase &fixture = gfx1201_case(64);
  const std::array<uint32_t, 3> flat =
      test::atomic_test_words(fixture, test::AtomicTestForm::FlatAdd, 0);
  constexpr uint32_t kWaitIdle = 0xbf8a0000u;           // s_wait_idle
  constexpr uint32_t kRdna4CompatWaitcnt = 0xbf890000u; // s_waitcnt (RDNA4 idle alias)
  constexpr uint32_t kWaitKmcntZero = 0xbfc70000u;      // s_wait_kmcnt 0 (housekeeping wait)
  const std::vector<std::vector<uint32_t>> rejected_sequences = {
      {kWaitStoreZero, kWaitIdle, flat[0], flat[1], flat[2]},
      {kWaitIdle, kWaitStoreZero, flat[0], flat[1], flat[2]},
      {kNativeGlobalWbDev[0], kNativeGlobalWbDev[1], kNativeGlobalWbDev[2], kWaitIdle, flat[0],
       flat[1], flat[2]},
      {kRdna4CompatWaitcnt, kWaitStoreZero, flat[0], flat[1], flat[2]},
      {kWaitIdle, kNativeGlobalWbDev[0], kNativeGlobalWbDev[1], kNativeGlobalWbDev[2],
       kWaitStoreZero, flat[0], flat[1], flat[2]},
      {kNativeGlobalWbDev[0], kNativeGlobalWbDev[1], kNativeGlobalWbDev[2], kNativeGlobalWbDev[0],
       kNativeGlobalWbDev[1], kNativeGlobalWbDev[2], flat[0], flat[1], flat[2]},
      // Non-adjacent equivalent release boundaries separated by a housekeeping wait (s_wait_kmcnt 0
      // or s_wait_alu) before global_wb must also be rejected.
      {kWaitIdle, kWaitKmcntZero, kNativeGlobalWbDev[0], kNativeGlobalWbDev[1],
       kNativeGlobalWbDev[2], kWaitStoreZero, flat[0], flat[1], flat[2]},
      {kNativeGlobalWbDev[0], kNativeGlobalWbDev[1], kNativeGlobalWbDev[2], kWaitKmcntZero,
       kNativeGlobalWbDev[0], kNativeGlobalWbDev[1], kNativeGlobalWbDev[2], kWaitStoreZero, flat[0],
       flat[1], flat[2]},
      {kWaitStoreZero, kWaitAluDepctr, kNativeGlobalWbDev[0], kNativeGlobalWbDev[1],
       kNativeGlobalWbDev[2], kWaitStoreZero, flat[0], flat[1], flat[2]},
  };
  FaultMutationError error;
  for (size_t index = 0; index < rejected_sequences.size(); ++index) {
    SCOPED_TRACE(index);
    const FaultMutationContext ctx(
        test::make_atomic_sequence_elf(fixture, rejected_sequences[index]));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(ctx, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_TRUE(inv.value().sites()[0].release_members.empty());
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    EXPECT_TRUE(
        apply_atomic_weaken_order(ctx, sel.value(), AtomicOrderEdge::Release, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
  }
}

} // namespace
} // namespace rocjitsu
