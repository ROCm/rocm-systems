// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "atomic_fixture.h"
#include "atomic_legacy_fixture.h"
#include "barrier_oracle.h"
#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/code/patch/fault_injection/atomic_weaken_order.h"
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

// CDNA3/CDNA4 (gfx942/gfx950) native encodings from amdclang++ / llvm-mc.
constexpr std::array<uint32_t, 2> kCdnaBufferWbl2Sc1 = {0xe0a08000u, 0x00000000u};
constexpr std::array<uint32_t, 2> kCdnaBufferWbl2NoSc1 = {0xe0a00000u, 0x00000000u};
constexpr std::array<uint32_t, 2> kCdnaBufferInvSc1 = {0xe0a48000u, 0x00000000u};
constexpr std::array<uint32_t, 2> kCdnaBufferInvNoSc1 = {0xe0a40000u, 0x00000000u};
constexpr uint32_t kCdnaWaitVmcntLgkmcntZero = 0xbf8c0070u;    // s_waitcnt vmcnt(0) lgkmcnt(0)
constexpr uint32_t kCdnaWaitVmcntZero = 0xbf8c0f70u;           // s_waitcnt vmcnt(0)
constexpr uint32_t kCdnaWaitLgkmcntZero = 0xbf8cc07fu;         // s_waitcnt lgkmcnt(0)
constexpr uint32_t kCdnaWaitVmcntOne = 0xbf8c0f71u;            // s_waitcnt vmcnt(1)
constexpr uint32_t kCdnaWaitVmcntOneLgkmcntZero = 0xbf8c0071u; // s_waitcnt vmcnt(1) lgkmcnt(0)

// RDNA3 (gfx1100) native encodings from amdclang++ / llvm-mc.
constexpr uint32_t kRdna3WaitVscntNullZero = 0xbc7c0000u; // s_waitcnt_vscnt null, 0
constexpr uint32_t kRdna3WaitVscntNullOne = 0xbc7c0001u;  // s_waitcnt_vscnt null, 1
constexpr uint32_t kRdna3WaitVscntSgprZero = 0xbc000000u; // s_waitcnt_vscnt s0, 0
constexpr uint32_t kRdna3WaitVmcntZero = 0xbf8903f7u;     // s_waitcnt vmcnt(0)
constexpr uint32_t kRdna3WaitLgkmcntZero = 0xbf89fc07u;   // s_waitcnt lgkmcnt(0)
constexpr uint32_t kRdna3ClauseOne = 0xbf850001u;         // s_clause 0x1
constexpr std::array<uint32_t, 2> kRdna3BufferGl1Inv = {0xe0b00000u, 0x00000000u};
constexpr std::array<uint32_t, 2> kRdna3BufferGl0Inv = {0xe0ac0000u, 0x00000000u};

// CDNA5 (gfx1250) native encodings from amdclang++ / llvm-mc.
constexpr std::array<uint32_t, 3> kCdna5GlobalWbDev = {0xee0b007cu, 2u << 18, 0};
constexpr std::array<uint32_t, 3> kCdna5GlobalInvDev = {0xee0ac07cu, 2u << 18, 0};
constexpr std::array<uint32_t, 3> kCdna5GlobalInvSe = {0xee0ac07cu, 1u << 18, 0};
constexpr uint32_t kCdna5WaitLoadZero = 0xbfc00000u;  // s_wait_loadcnt 0
constexpr uint32_t kCdna5WaitStoreZero = 0xbfc10000u; // s_wait_storecnt 0
constexpr uint32_t kCdna5WaitKmcntZero = 0xbfc70000u; // s_wait_kmcnt 0
constexpr std::array<uint32_t, 2> kCdna5DsAddU32 = {0xd8000000u, 0x00000000u};

// Independent byte-for-byte ReplaceWithInst ELF oracle plus re-decode of the
// atomic instruction, descriptor preservation, and trampoline NOP/return checks.
testing::AssertionResult matches_profile_order_oracle(const FaultMutationContext &source,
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

void set_descriptor_wave32(std::vector<uint8_t> &image, bool wave32) {
  const AmdGpuCodeObject source(image.data(), image.size());
  const Section &text = *source.text_sections().front();
  const std::vector<KernelDescriptorInfo> descriptors =
      scan_kernel_descriptors(image, text.sectionOffset(), text.size(), text.sectionHeaderIndex());
  ASSERT_EQ(descriptors.size(), 1u);
  amdhsa::kernel_descriptor_t descriptor = descriptors.front().descriptor;
  RJ_AMDHSA_BITS_SET(descriptor.kernel_code_properties,
                     amdhsa::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, wave32 ? 1u : 0u);
  std::memcpy(image.data() + descriptors.front().descriptor_file_offset, &descriptor,
              sizeof(descriptor));
}

TEST(FaultAtomicWeakenOrderProfiles, Cdna34CombinedWaitReleaseAndAcquireSequences) {
  // Verify both gfx950 (CDNA4) and gfx942 (CDNA3) on FLAT and GLOBAL LDS-publication
  // compiler sequences: buffer_wbl2 sc1; s_waitcnt vmcnt(0) lgkmcnt(0); atomic; s_waitcnt vmcnt(0);
  // buffer_inv sc1. Release/Any replaces BOTH buffer_wbl2 sc1 and the complete combined s_waitcnt.
  for (const size_t case_index : {0u, 1u}) {
    const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[case_index];
    for (const test::LegacyAtomicForm form :
         {test::LegacyAtomicForm::FlatAdd, test::LegacyAtomicForm::GlobalAdd,
          test::LegacyAtomicForm::GlobalCas}) {
      SCOPED_TRACE(std::string(fixture.name) + "_" + test::legacy_atomic_mnemonic(fixture, form));
      const std::array<uint32_t, 2> atomic = test::legacy_atomic_words(fixture, form, 4, true);
      const uint32_t acquire_wait =
          form == test::LegacyAtomicForm::FlatAdd ? kCdnaWaitVmcntLgkmcntZero : kCdnaWaitVmcntZero;
      std::vector<uint32_t> words = {
          kCdnaBufferWbl2Sc1[0],
          kCdnaBufferWbl2Sc1[1],
          kCdnaWaitVmcntLgkmcntZero,
          atomic[0],
          atomic[1],
          acquire_wait,
          kCdnaBufferInvSc1[0],
          kCdnaBufferInvSc1[1],
      };
      const std::vector<uint8_t> image =
          test::make_legacy_atomic_sequence_elf(fixture, std::move(words));
      const FaultMutationContext context(image);
      FaultMutationError error;
      const FailureOr<AtomicOrderInventory> inventory =
          discover_atomic_weaken_order(context, "test_kernel", error);
      ASSERT_TRUE(inventory.succeeded()) << error.message;
      ASSERT_EQ(inventory.value().sites().size(), 1u);

      const AtomicOrderSite &site = inventory.value().sites().front();
      EXPECT_EQ(site.offset, 12u);
      EXPECT_TRUE(site.order_supported);
      ASSERT_EQ(site.release_members.size(), 2u);
      EXPECT_EQ(site.release_members[0].offset, 0u);
      EXPECT_EQ(site.release_members[0].instruction_size, 8u);
      EXPECT_EQ(site.release_members[0].form, "buffer_wbl2");
      EXPECT_EQ(site.release_members[1].offset, 8u);
      EXPECT_EQ(site.release_members[1].instruction_size, 4u);
      EXPECT_EQ(site.release_members[1].form, "s_waitcnt");
      ASSERT_EQ(site.acquire_members.size(), 1u);
      EXPECT_EQ(site.acquire_members[0].offset, 24u);
      EXPECT_EQ(site.acquire_members[0].instruction_size, 8u);
      EXPECT_EQ(site.acquire_members[0].form, "buffer_inv");

      const FailureOr<AtomicOrderSelection> sel = select_atomic_weaken_order(
          inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(sel.succeeded()) << error.message;

      for (const AtomicOrderEdge edge : {AtomicOrderEdge::Release, AtomicOrderEdge::Any}) {
        const FailureOr<AtomicOrderResult> rel =
            apply_atomic_weaken_order(context, sel.value(), edge, error);
        ASSERT_TRUE(rel.succeeded()) << error.message;
        EXPECT_EQ(rel.value().applied_edge, AtomicOrderEdge::Release);
        EXPECT_EQ(rel.value().logical_mutation_count, 1u);
        EXPECT_EQ(rel.value().physical_edit_count, 2u);
        EXPECT_TRUE(matches_profile_order_oracle(context, site, site.release_members, fixture.arch,
                                                 rel.value().image));
      }

      const FailureOr<AtomicOrderResult> acq =
          apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Acquire, error);
      ASSERT_TRUE(acq.succeeded()) << error.message;
      EXPECT_EQ(acq.value().applied_edge, AtomicOrderEdge::Acquire);
      EXPECT_EQ(acq.value().logical_mutation_count, 1u);
      EXPECT_EQ(acq.value().physical_edit_count, 1u);
      EXPECT_TRUE(matches_profile_order_oracle(context, site, site.acquire_members, fixture.arch,
                                               acq.value().image));
    }
  }
}

TEST(FaultAtomicWeakenOrderProfiles, Cdna34GlobalSequencePreservesVmcntOnlyWait) {
  // When the preceding wait is vmcnt(0)-only (does not drain lgkmcnt), CDNA3/CDNA4
  // release removes ONLY buffer_wbl2 sc1 and preserves s_waitcnt vmcnt(0).
  for (const size_t case_index : {0u, 1u}) {
    const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[case_index];
    SCOPED_TRACE(fixture.name);
    const std::array<uint32_t, 2> atomic =
        test::legacy_atomic_words(fixture, test::LegacyAtomicForm::GlobalAdd, 0, false);
    std::vector<uint32_t> words = {
        kCdnaBufferWbl2Sc1[0], kCdnaBufferWbl2Sc1[1], kCdnaWaitVmcntZero,   atomic[0], atomic[1],
        kCdnaWaitVmcntZero,    kCdnaBufferInvSc1[0],  kCdnaBufferInvSc1[1],
    };
    const FaultMutationContext context(
        test::make_legacy_atomic_sequence_elf(fixture, std::move(words)));
    FaultMutationError error;
    const FailureOr<AtomicOrderInventory> inventory =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inventory.succeeded()) << error.message;
    ASSERT_EQ(inventory.value().sites().size(), 1u);
    const AtomicOrderSite &site = inventory.value().sites().front();
    ASSERT_EQ(site.release_members.size(), 1u);
    EXPECT_EQ(site.release_members[0].offset, 0u);
    EXPECT_EQ(site.release_members[0].form, "buffer_wbl2");
    ASSERT_EQ(site.acquire_members.size(), 1u);
    EXPECT_EQ(site.acquire_members[0].offset, 24u);
    EXPECT_EQ(site.acquire_members[0].form, "buffer_inv");

    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    const FailureOr<AtomicOrderResult> rel =
        apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Release, error);
    ASSERT_TRUE(rel.succeeded()) << error.message;
    EXPECT_EQ(rel.value().physical_edit_count, 1u);
    EXPECT_TRUE(matches_profile_order_oracle(context, site, site.release_members, fixture.arch,
                                             rel.value().image));

    // Also verify LDS-only release (s_waitcnt lgkmcnt(0) without buffer_wbl2).
    const std::array<uint32_t, 2> flat_atomic =
        test::legacy_atomic_words(fixture, test::LegacyAtomicForm::FlatAdd, 0, true);
    const FaultMutationContext lds_only(test::make_legacy_atomic_sequence_elf(
        fixture, {kCdnaWaitLgkmcntZero, flat_atomic[0], flat_atomic[1]}));
    const FailureOr<AtomicOrderInventory> lds_inv =
        discover_atomic_weaken_order(lds_only, "test_kernel", error);
    ASSERT_TRUE(lds_inv.succeeded()) << error.message;
    ASSERT_EQ(lds_inv.value().sites().size(), 1u);
    ASSERT_EQ(lds_inv.value().sites()[0].release_members.size(), 1u);
    EXPECT_EQ(lds_inv.value().sites()[0].release_members[0].form, "s_waitcnt");
    const FailureOr<AtomicOrderSelection> lds_sel =
        select_atomic_weaken_order(lds_inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(lds_sel.succeeded());
    const FailureOr<AtomicOrderResult> lds_rel =
        apply_atomic_weaken_order(lds_only, lds_sel.value(), AtomicOrderEdge::Release, error);
    ASSERT_TRUE(lds_rel.succeeded()) << error.message;
    EXPECT_TRUE(matches_profile_order_oracle(lds_only, lds_inv.value().sites()[0],
                                             lds_inv.value().sites()[0].release_members,
                                             fixture.arch, lds_rel.value().image));
  }
}

TEST(FaultAtomicWeakenOrderProfiles,
     Cdna34RejectsUnscopedCacheNonZeroWaitUnsupportedFormsWrongWaveAndStaleIdentity) {
  const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[0]; // gfx950 wave64
  const std::array<uint32_t, 2> global_atomic =
      test::legacy_atomic_words(fixture, test::LegacyAtomicForm::GlobalAdd, 0, true);
  FaultMutationError error;

  // 1. buffer_wbl2 / buffer_inv without sc1 are rejected.
  {
    const FaultMutationContext context(test::make_legacy_atomic_sequence_elf(
        fixture,
        {kCdnaBufferWbl2NoSc1[0], kCdnaBufferWbl2NoSc1[1], kCdnaWaitVmcntZero, global_atomic[0],
         global_atomic[1], kCdnaWaitVmcntZero, kCdnaBufferInvNoSc1[0], kCdnaBufferInvNoSc1[1]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_TRUE(inv.value().sites()[0].release_members.empty());
    EXPECT_TRUE(inv.value().sites()[0].acquire_members.empty());
  }

  // 2. Non-zero wait (vmcnt(1)) rejects the release suffix even when preceded by buffer_wbl2 sc1.
  {
    const FaultMutationContext context(test::make_legacy_atomic_sequence_elf(
        fixture, {kCdnaBufferWbl2Sc1[0], kCdnaBufferWbl2Sc1[1], kCdnaWaitVmcntOne, global_atomic[0],
                  global_atomic[1]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_TRUE(inv.value().sites()[0].release_members.empty());
  }

  // 3. buffer_atomic and ds atomics stay listed at source ordinals and fail closed on apply.
  {
    const std::array<uint32_t, 2> ds = test::legacy_wide_ds_atomic_words(fixture);
    const std::array<uint32_t, 2> buf =
        test::legacy_atomic_words(fixture, test::LegacyAtomicForm::BufferAdd, 0, true);
    const FaultMutationContext context(test::make_legacy_atomic_sequence_elf(
        fixture, {kCdnaBufferWbl2Sc1[0], kCdnaBufferWbl2Sc1[1], kCdnaWaitVmcntZero, ds[0], ds[1],
                  kCdnaBufferWbl2Sc1[0], kCdnaBufferWbl2Sc1[1], kCdnaWaitVmcntZero, buf[0], buf[1],
                  kCdnaBufferWbl2Sc1[0], kCdnaBufferWbl2Sc1[1], kCdnaWaitVmcntZero,
                  global_atomic[0], global_atomic[1]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 3u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_FALSE(inv.value().sites()[1].order_supported);
    EXPECT_TRUE(inv.value().sites()[2].order_supported);
    for (const size_t unsupported_ordinal : {0u, 1u}) {
      const FailureOr<AtomicOrderSelection> sel = select_atomic_weaken_order(
          inv.value(), {.exact = std::nullopt, .ordinal = unsupported_ordinal}, error);
      ASSERT_TRUE(sel.succeeded());
      EXPECT_TRUE(
          apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Any, error).failed());
      EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
    }
  }

  // 4. Wave32 descriptor is rejected on CDNA4/CDNA3.
  {
    std::vector<uint8_t> wrong_wave = test::make_legacy_atomic_sequence_elf(
        fixture, {kCdnaBufferWbl2Sc1[0], kCdnaBufferWbl2Sc1[1], kCdnaWaitVmcntZero,
                  global_atomic[0], global_atomic[1]});
    set_descriptor_wave32(wrong_wave, true);
    const FaultMutationContext context(wrong_wave);
    EXPECT_TRUE(discover_atomic_weaken_order(context, "test_kernel", error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
  }

  // 5. Stale identity: a selection whose second release member
  // (s_waitcnt at offset 8) differs in another context fails closed with BadIdentity.
  {
    std::vector<uint8_t> image = test::make_legacy_atomic_sequence_elf(
        fixture, {kCdnaBufferWbl2Sc1[0], kCdnaBufferWbl2Sc1[1], kCdnaWaitVmcntLgkmcntZero,
                  global_atomic[0], global_atomic[1]});
    const FaultMutationContext context(image);
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites()[0].release_members.size(), 2u);
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    std::vector<uint8_t> drifted_image = image;
    const uint64_t text_offset = context.source().text_sections().front()->sectionOffset();
    drifted_image[text_offset + 8] ^= 0x01u;
    const FaultMutationContext drifted_context(drifted_image);
    EXPECT_TRUE(
        apply_atomic_weaken_order(drifted_context, sel.value(), AtomicOrderEdge::Release, error)
            .failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
  }
}

TEST(FaultAtomicWeakenOrderProfiles,
     Rdna3RemovesVscntReleaseAcrossLeadingClauseOnlyForFirstAtomic) {
  for (const size_t case_index : {2u, 3u}) {
    const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[case_index];
    SCOPED_TRACE(fixture.name);
    const std::array<uint32_t, 2> flat0 =
        test::legacy_atomic_words(fixture, test::LegacyAtomicForm::FlatAdd, 0, true);
    const std::array<uint32_t, 2> flat1 =
        test::legacy_atomic_words(fixture, test::LegacyAtomicForm::FlatAdd, 4, true);
    // [0..4) s_waitcnt_vscnt null, 0
    // [4..8) s_waitcnt lgkmcnt(0)
    // [8..12) s_clause 1
    // [12..20) flat_atomic_add_u32 (first in clause -> qualifies for release)
    // [20..28) flat_atomic_add_u32 (second in clause -> must NOT inherit release wait)
    std::vector<uint32_t> words = {
        kRdna3WaitVscntNullZero,
        kRdna3WaitLgkmcntZero,
        kRdna3ClauseOne,
        flat0[0],
        flat0[1],
        flat1[0],
        flat1[1],
    };
    const FaultMutationContext context(
        test::make_legacy_atomic_sequence_elf(fixture, std::move(words)));
    FaultMutationError error;
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 2u);

    const AtomicOrderSite &site0 = inv.value().sites()[0];
    const AtomicOrderSite &site1 = inv.value().sites()[1];
    EXPECT_EQ(site0.offset, 12u);
    EXPECT_TRUE(site0.order_supported);
    ASSERT_EQ(site0.release_members.size(), 1u);
    EXPECT_EQ(site0.release_members[0].offset, 0u);
    EXPECT_EQ(site0.release_members[0].instruction_size, 4u);
    EXPECT_EQ(site0.release_members[0].form, "s_waitcnt_vscnt");
    EXPECT_TRUE(site0.acquire_members.empty());

    EXPECT_EQ(site1.offset, 20u);
    EXPECT_FALSE(site1.order_supported);
    EXPECT_TRUE(site1.release_members.empty());
    EXPECT_TRUE(site1.acquire_members.empty());

    const FailureOr<AtomicOrderSelection> sel0 =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    const FailureOr<AtomicOrderSelection> sel1 =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 1}, error);
    ASSERT_TRUE(sel0.succeeded() && sel1.succeeded());

    // Release and Any on ordinal 0 replace ONLY s_waitcnt_vscnt null, 0, preserving
    // s_waitcnt lgkmcnt(0), s_clause 1, and both atomics.
    for (const AtomicOrderEdge edge : {AtomicOrderEdge::Release, AtomicOrderEdge::Any}) {
      const FailureOr<AtomicOrderResult> res =
          apply_atomic_weaken_order(context, sel0.value(), edge, error);
      ASSERT_TRUE(res.succeeded()) << error.message;
      EXPECT_EQ(res.value().applied_edge, AtomicOrderEdge::Release);
      EXPECT_EQ(res.value().physical_edit_count, 1u);
      EXPECT_TRUE(matches_profile_order_oracle(context, site0, site0.release_members, fixture.arch,
                                               res.value().image));
    }

    // Ordinal 1 has no release boundary and fails closed.
    EXPECT_TRUE(
        apply_atomic_weaken_order(context, sel1.value(), AtomicOrderEdge::Release, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
  }
}

TEST(FaultAtomicWeakenOrderProfiles, Rdna3LdsPublicationRemovesOnlyLgkmWait) {
  // ConSan publication.s issues ds_store_b32 v7, v8 before setting up the atomic operands.
  constexpr std::array<uint32_t, 2> store = {0xd8340000u, 0x00000807u};
  constexpr std::array<uint32_t, 2> load = {0xd8d80000u, 0x09000007u}; // ds_load_b32 v9, v7
  for (const size_t case_index : {2u, 3u}) {
    const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[case_index];
    SCOPED_TRACE(fixture.name);
    const std::array<uint32_t, 2> atomic =
        test::legacy_atomic_words(fixture, test::LegacyAtomicForm::GlobalAdd, 0, true);
    FaultMutationError error;
    for (const bool include_vs : {false, true}) {
      SCOPED_TRACE(include_vs);
      std::vector<uint32_t> words = {store[0], store[1], 0x7e000280u, 0x7e020281u};
      if (include_vs) {
        words.push_back(kRdna3WaitVscntNullZero);
      }
      words.insert(words.end(), {kRdna3WaitLgkmcntZero, atomic[0], atomic[1], kRdna3WaitVmcntZero,
                                 kRdna3BufferGl1Inv[0], kRdna3BufferGl1Inv[1],
                                 kRdna3BufferGl0Inv[0], kRdna3BufferGl0Inv[1]});
      const FaultMutationContext context(
          test::make_legacy_atomic_sequence_elf(fixture, std::move(words)));
      const FailureOr<AtomicOrderInventory> inventory =
          discover_atomic_weaken_order(context, "test_kernel", error);
      ASSERT_TRUE(inventory.succeeded()) << error.message;
      const FailureOr<AtomicOrderSelection> selected = select_atomic_weaken_order(
          inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      const AtomicOrderSite &site = selected.value().site();
      ASSERT_EQ(site.release_members.size(), 1u);
      EXPECT_EQ(site.release_members.front().offset, include_vs ? 20u : 16u);
      EXPECT_EQ(site.release_members.front().form, "s_waitcnt");
      EXPECT_EQ(site.acquire_members.size(), 2u);
      for (const AtomicOrderEdge edge : {AtomicOrderEdge::Release, AtomicOrderEdge::Any}) {
        const FailureOr<AtomicOrderResult> result =
            apply_atomic_weaken_order(context, selected.value(), edge, error);
        ASSERT_TRUE(result.succeeded()) << error.message;
        EXPECT_EQ(result.value().applied_edge, AtomicOrderEdge::Release);
        EXPECT_EQ(result.value().physical_edit_count, 1u);
        EXPECT_TRUE(matches_profile_order_oracle(context, site, site.release_members, fixture.arch,
                                                 result.value().image));
      }
    }

    // VS alone cannot order the LDS store. A pending DS load still needs its LGKM drain.
    const std::vector<std::vector<uint32_t>> rejected = {
        {store[0], store[1], kRdna3WaitVscntNullZero, atomic[0], atomic[1]},
        {store[0], store[1], load[0], load[1], kRdna3WaitVscntNullZero, kRdna3WaitLgkmcntZero,
         atomic[0], atomic[1]},
        {load[0], load[1], store[0], store[1], kRdna3WaitVscntNullZero, kRdna3WaitLgkmcntZero,
         atomic[0], atomic[1]}};
    for (const std::vector<uint32_t> &words : rejected) {
      SCOPED_TRACE(testing::PrintToString(words));
      const FaultMutationContext context(test::make_legacy_atomic_sequence_elf(fixture, words));
      const FailureOr<AtomicOrderInventory> inventory =
          discover_atomic_weaken_order(context, "test_kernel", error);
      ASSERT_TRUE(inventory.succeeded()) << error.message;
      ASSERT_EQ(inventory.value().sites().size(), 1u);
      EXPECT_TRUE(inventory.value().sites().front().release_members.empty());
    }
  }
}

TEST(FaultAtomicWeakenOrderProfiles, Rdna3PairLateMemberFailurePublishesNoPartialMutant) {
  const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[2];
  const std::array<uint32_t, 2> atomic =
      test::legacy_atomic_words(fixture, test::LegacyAtomicForm::GlobalAdd, 0, true);
  // The unreachable branch at 32 targets byte 24 inside buffer_gl0_inv [20, 28).
  // Only full-text replacement validation sees the reference to the second member.
  const FailureOr<uint32_t> branch = build_s_branch(-3, fixture.arch);
  ASSERT_TRUE(branch.succeeded());
  const std::vector<uint8_t> image = test::make_legacy_atomic_sequence_elf(
      fixture, {atomic[0], atomic[1], kRdna3WaitVmcntZero, kRdna3BufferGl1Inv[0],
                kRdna3BufferGl1Inv[1], kRdna3BufferGl0Inv[0], kRdna3BufferGl0Inv[1],
                build_s_endpgm(fixture.arch).value(), branch.value()});
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> inventory =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(inventory.succeeded()) << error.message;
  const FailureOr<AtomicOrderSelection> selected =
      select_atomic_weaken_order(inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(selected.succeeded()) << error.message;
  const AtomicOrderSite &site = selected.value().site();
  ASSERT_EQ(site.acquire_members.size(), 2u);
  EXPECT_EQ(site.acquire_members[0].offset, 12u);
  EXPECT_EQ(site.acquire_members[1].offset, 20u);
  EXPECT_TRUE(apply_atomic_weaken_order(context, selected.value(), AtomicOrderEdge::Acquire, error)
                  .failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm) << error.message;
  EXPECT_EQ(error.offset, 24u);
  EXPECT_TRUE(std::ranges::equal(context.image(), image));
}

TEST(FaultAtomicWeakenOrderProfiles, Rdna3RemovesPairedAcquireCacheAtomicallyAndPreservesWaits) {
  for (const size_t case_index : {2u, 3u}) {
    const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[case_index];
    for (const bool wait_between_pair : {false, true}) {
      SCOPED_TRACE(std::string(fixture.name) + (wait_between_pair ? "_wait_between" : "_adjacent"));
      const std::array<uint32_t, 2> global_atomic =
          test::legacy_atomic_words(fixture, test::LegacyAtomicForm::GlobalAdd, 4, true);
      std::vector<uint32_t> words = {
          kRdna3WaitVscntNullZero, global_atomic[0],      global_atomic[1],
          kRdna3WaitVmcntZero,     kRdna3BufferGl1Inv[0], kRdna3BufferGl1Inv[1],
      };
      if (wait_between_pair) {
        words.push_back(kRdna3WaitVmcntZero);
      }
      words.push_back(kRdna3BufferGl0Inv[0]);
      words.push_back(kRdna3BufferGl0Inv[1]);

      const FaultMutationContext context(
          test::make_legacy_atomic_sequence_elf(fixture, std::move(words)));
      FaultMutationError error;
      const FailureOr<AtomicOrderInventory> inv =
          discover_atomic_weaken_order(context, "test_kernel", error);
      ASSERT_TRUE(inv.succeeded()) << error.message;
      ASSERT_EQ(inv.value().sites().size(), 1u);
      const AtomicOrderSite &site = inv.value().sites().front();
      EXPECT_EQ(site.offset, 4u);
      ASSERT_EQ(site.release_members.size(), 1u);
      EXPECT_EQ(site.release_members[0].offset, 0u);
      EXPECT_EQ(site.release_members[0].form, "s_waitcnt_vscnt");
      ASSERT_EQ(site.acquire_members.size(), 2u);
      EXPECT_EQ(site.acquire_members[0].offset, 16u);
      EXPECT_EQ(site.acquire_members[0].form, "buffer_gl1_inv");
      EXPECT_EQ(site.acquire_members[1].offset, wait_between_pair ? 28u : 24u);
      EXPECT_EQ(site.acquire_members[1].form, "buffer_gl0_inv");

      const FailureOr<AtomicOrderSelection> sel =
          select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(sel.succeeded());

      // Acquire replaces BOTH buffer_gl1_inv and buffer_gl0_inv atomically (2 physical edits, 1
      // logical mutation), preserving s_waitcnt vmcnt(0), any intervening wait, and release wait.
      const FailureOr<AtomicOrderResult> acq =
          apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Acquire, error);
      ASSERT_TRUE(acq.succeeded()) << error.message;
      EXPECT_EQ(acq.value().applied_edge, AtomicOrderEdge::Acquire);
      EXPECT_EQ(acq.value().logical_mutation_count, 1u);
      EXPECT_EQ(acq.value().physical_edit_count, 2u);
      EXPECT_TRUE(matches_profile_order_oracle(context, site, site.acquire_members, fixture.arch,
                                               acq.value().image));

      // Release removes ONLY s_waitcnt_vscnt null, 0 and preserves the paired acquire cache.
      const FailureOr<AtomicOrderResult> rel =
          apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Release, error);
      ASSERT_TRUE(rel.succeeded()) << error.message;
      EXPECT_EQ(rel.value().applied_edge, AtomicOrderEdge::Release);
      EXPECT_EQ(rel.value().physical_edit_count, 1u);
      EXPECT_TRUE(matches_profile_order_oracle(context, site, site.release_members, fixture.arch,
                                               rel.value().image));
    }
  }
}

TEST(FaultAtomicWeakenOrderProfiles,
     Rdna3RejectsIncompletePairNonZeroVscntUnsupportedFormsAndStaleIdentity) {
  const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[2]; // gfx1100 wave32
  const std::array<uint32_t, 2> global_atomic =
      test::legacy_atomic_words(fixture, test::LegacyAtomicForm::GlobalAdd, 0, true);
  FaultMutationError error;

  // 1. Incomplete single buffer_gl1_inv (missing buffer_gl0_inv) is rejected.
  {
    const FaultMutationContext context(test::make_legacy_atomic_sequence_elf(
        fixture, {global_atomic[0], global_atomic[1], kRdna3WaitVmcntZero, kRdna3BufferGl1Inv[0],
                  kRdna3BufferGl1Inv[1]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    EXPECT_TRUE(inv.value().sites()[0].acquire_members.empty());
  }

  // 2. Inverted order (buffer_gl0_inv before buffer_gl1_inv) is rejected.
  {
    const FaultMutationContext context(test::make_legacy_atomic_sequence_elf(
        fixture, {global_atomic[0], global_atomic[1], kRdna3WaitVmcntZero, kRdna3BufferGl0Inv[0],
                  kRdna3BufferGl0Inv[1], kRdna3BufferGl1Inv[0], kRdna3BufferGl1Inv[1]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    EXPECT_TRUE(inv.value().sites()[0].acquire_members.empty());
  }

  // 3. Non-zero s_waitcnt_vscnt null, 1 does not qualify; non-null s_waitcnt_vscnt s0, 0
  // is rejected as an invalid RDNA3 encoding during discovery.
  {
    const FaultMutationContext context(test::make_legacy_atomic_sequence_elf(
        fixture, {kRdna3WaitVscntNullOne, global_atomic[0], global_atomic[1]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    EXPECT_TRUE(inv.value().sites()[0].release_members.empty());
  }
  {
    const FaultMutationContext context(test::make_legacy_atomic_sequence_elf(
        fixture, {kRdna3WaitVscntSgprZero, global_atomic[0], global_atomic[1]}));
    EXPECT_TRUE(discover_atomic_weaken_order(context, "test_kernel", error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
  }

  // 4. buffer_atomic and ds atomics stay listed at source ordinals and fail closed on apply.
  {
    const std::array<uint32_t, 2> ds = test::legacy_wide_ds_atomic_words(fixture);
    const std::array<uint32_t, 2> buf =
        test::legacy_atomic_words(fixture, test::LegacyAtomicForm::BufferAdd, 0, true);
    const FaultMutationContext context(test::make_legacy_atomic_sequence_elf(
        fixture, {kRdna3WaitVscntNullZero, ds[0], ds[1], kRdna3WaitVscntNullZero, buf[0], buf[1],
                  kRdna3WaitVscntNullZero, global_atomic[0], global_atomic[1]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 3u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_FALSE(inv.value().sites()[1].order_supported);
    EXPECT_TRUE(inv.value().sites()[2].order_supported);
    for (const size_t unsupported_ordinal : {0u, 1u}) {
      const FailureOr<AtomicOrderSelection> sel = select_atomic_weaken_order(
          inv.value(), {.exact = std::nullopt, .ordinal = unsupported_ordinal}, error);
      ASSERT_TRUE(sel.succeeded());
      EXPECT_TRUE(
          apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Any, error).failed());
      EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);
    }
  }

  // 5. Stale identity: when the second pair member (buffer_gl0_inv at
  // offset 20) differs in another context, apply fails closed with BadIdentity.
  {
    std::vector<uint8_t> image = test::make_legacy_atomic_sequence_elf(
        fixture, {global_atomic[0], global_atomic[1], kRdna3WaitVmcntZero, kRdna3BufferGl1Inv[0],
                  kRdna3BufferGl1Inv[1], kRdna3BufferGl0Inv[0], kRdna3BufferGl0Inv[1]});
    const FaultMutationContext context(image);
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites()[0].acquire_members.size(), 2u);
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    std::vector<uint8_t> drifted_image = image;
    const uint64_t text_offset = context.source().text_sections().front()->sectionOffset();
    drifted_image[text_offset + 20] ^= 0x01u;
    const FaultMutationContext drifted_context(drifted_image);
    EXPECT_TRUE(
        apply_atomic_weaken_order(drifted_context, sel.value(), AtomicOrderEdge::Acquire, error)
            .failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::BadIdentity);
  }
}

TEST(FaultAtomicWeakenOrderProfiles,
     Rdna3RejectsAcquirePairWhenSecondMemberExceedsProofBoundOrWaitIsUnrelated) {
  const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[2]; // gfx1100 wave32
  const std::array<uint32_t, 2> global_atomic =
      test::legacy_atomic_words(fixture, test::LegacyAtomicForm::GlobalAdd, 0, true);
  FaultMutationError error;

  // 1. First member (buffer_gl1_inv) sits at atomic_end + 60 (within the 64-byte bound),
  //    but adjacent second member (buffer_gl0_inv) sits at atomic_end + 68 (> 64 bytes).
  {
    std::vector<uint32_t> words = {global_atomic[0], global_atomic[1]};
    for (int i = 0; i < 15; ++i) {
      words.push_back(kRdna3WaitVmcntZero);
    }
    words.push_back(kRdna3BufferGl1Inv[0]);
    words.push_back(kRdna3BufferGl1Inv[1]);
    words.push_back(kRdna3BufferGl0Inv[0]);
    words.push_back(kRdna3BufferGl0Inv[1]);
    const FaultMutationContext context(
        test::make_legacy_atomic_sequence_elf(fixture, std::move(words)));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_TRUE(inv.value().sites()[0].acquire_members.empty());
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    EXPECT_TRUE(
        apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Acquire, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
  }

  // 2. First member (buffer_gl1_inv) sits at atomic_end + 4 (within the 64-byte bound),
  //    but intervening waits push second member (buffer_gl0_inv) to atomic_end + 68 (> 64 bytes).
  {
    std::vector<uint32_t> words = {global_atomic[0], global_atomic[1], kRdna3WaitVmcntZero,
                                   kRdna3BufferGl1Inv[0], kRdna3BufferGl1Inv[1]};
    for (int i = 0; i < 14; ++i) {
      words.push_back(kRdna3WaitVmcntZero);
    }
    words.push_back(kRdna3BufferGl0Inv[0]);
    words.push_back(kRdna3BufferGl0Inv[1]);
    const FaultMutationContext context(
        test::make_legacy_atomic_sequence_elf(fixture, std::move(words)));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_TRUE(inv.value().sites()[0].acquire_members.empty());
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded());
    EXPECT_TRUE(
        apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Acquire, error).failed());
    EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
  }

  // 3. Positive boundary control: second member starts at exactly atomic_end + 64 (within bound).
  {
    std::vector<uint32_t> words = {global_atomic[0], global_atomic[1]};
    for (int i = 0; i < 14; ++i) {
      words.push_back(kRdna3WaitVmcntZero);
    }
    words.push_back(kRdna3BufferGl1Inv[0]);
    words.push_back(kRdna3BufferGl1Inv[1]);
    words.push_back(kRdna3BufferGl0Inv[0]);
    words.push_back(kRdna3BufferGl0Inv[1]);
    const FaultMutationContext context(
        test::make_legacy_atomic_sequence_elf(fixture, std::move(words)));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_TRUE(inv.value().sites()[0].order_supported);
    ASSERT_EQ(inv.value().sites()[0].acquire_members.size(), 2u);
    EXPECT_EQ(inv.value().sites()[0].acquire_members[0].offset, 64u);
    EXPECT_EQ(inv.value().sites()[0].acquire_members[1].offset, 72u);
  }

  // 4. Unrelated wait (s_waitcnt lgkmcnt(0)) does not complete global_atomic_add_u32 (vmcnt).
  {
    const FaultMutationContext context(test::make_legacy_atomic_sequence_elf(
        fixture, {global_atomic[0], global_atomic[1], kRdna3WaitLgkmcntZero, kRdna3BufferGl1Inv[0],
                  kRdna3BufferGl1Inv[1], kRdna3BufferGl0Inv[0], kRdna3BufferGl0Inv[1]}));
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    ASSERT_EQ(inv.value().sites().size(), 1u);
    EXPECT_FALSE(inv.value().sites()[0].order_supported);
    EXPECT_TRUE(inv.value().sites()[0].acquire_members.empty());
  }
}

TEST(FaultAtomicWeakenOrderProfiles, Cdna34WritebackRequiresSubsequentVmcntZero) {
  constexpr std::array<uint32_t, 2> store = {0xdc708040u, 0x00020100u}; // global_store_dword
  for (const size_t case_index : {0u, 1u}) {
    const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[case_index];
    SCOPED_TRACE(fixture.name);
    const std::array<uint32_t, 2> atomic =
        test::legacy_atomic_words(fixture, test::LegacyAtomicForm::GlobalAdd);
    // The first VM wait completes the store. Only a later VM drain can complete WBL2.
    const std::vector<std::vector<uint32_t>> insufficient = {
        {}, {kCdnaWaitVmcntOne}, {kCdnaWaitLgkmcntZero}, {kCdnaWaitVmcntOneLgkmcntZero}};
    for (const std::vector<uint32_t> &suffix : insufficient) {
      SCOPED_TRACE(testing::PrintToString(suffix));
      std::vector<uint32_t> words = {store[0], store[1], kCdnaWaitVmcntZero, kCdnaBufferWbl2Sc1[0],
                                     kCdnaBufferWbl2Sc1[1]};
      words.insert(words.end(), suffix.begin(), suffix.end());
      words.insert(words.end(), {atomic[0], atomic[1], kCdnaWaitVmcntZero, kCdnaBufferInvSc1[0],
                                 kCdnaBufferInvSc1[1]});
      const FaultMutationContext context(
          test::make_legacy_atomic_sequence_elf(fixture, std::move(words)));
      FaultMutationError error;
      const FailureOr<AtomicOrderInventory> inventory =
          discover_atomic_weaken_order(context, "test_kernel", error);
      ASSERT_TRUE(inventory.succeeded()) << error.message;
      const FailureOr<AtomicOrderSelection> selected = select_atomic_weaken_order(
          inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      const AtomicOrderSite &site = selected.value().site();
      EXPECT_TRUE(site.release_members.empty());
      ASSERT_EQ(site.acquire_members.size(), 1u);
      EXPECT_TRUE(
          apply_atomic_weaken_order(context, selected.value(), AtomicOrderEdge::Release, error)
              .failed());
      EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
      const FailureOr<AtomicOrderResult> result =
          apply_atomic_weaken_order(context, selected.value(), AtomicOrderEdge::Any, error);
      ASSERT_TRUE(result.succeeded()) << error.message;
      EXPECT_EQ(result.value().applied_edge, AtomicOrderEdge::Acquire);
      EXPECT_TRUE(matches_profile_order_oracle(context, site, site.acquire_members, fixture.arch,
                                               result.value().image));
    }
  }
}

struct Cdna5CompletionCase {
  std::vector<uint32_t> words;
  bool complete = false;
};

TEST(FaultAtomicWeakenOrderProfiles, Cdna5RequiresInvalidateCompletionBeforePayloadLoad) {
  const test::AtomicTargetCase &fixture = test::kAtomicTargetCases[0];
  const std::array<uint32_t, 3> atomic =
      test::atomic_test_words(fixture, test::AtomicTestForm::GlobalAdd);
  const std::array<uint32_t, 3> load = cdna5::build_vglobal(
      cdna5::kGlobalLoadB32Vglobal, {.saddr = amdgpu::kModernNullSelector, .vdst = 8, .vaddr = 2});
  // The fixture appends a final load wait, too late to order the payload read.
  constexpr uint32_t kLoadZeroDsOne = 0xbfc80001u;
  const std::array<Cdna5CompletionCase, 5> suffixes = {{
      {.words = {}},
      {.words = {kCdna5WaitKmcntZero}},
      {.words = {kCdna5WaitLoadZero + 1}},
      {.words = {kCdna5WaitLoadZero}, .complete = true},
      {.words = {kLoadZeroDsOne}, .complete = true},
  }};
  for (const Cdna5CompletionCase &suffix : suffixes) {
    SCOPED_TRACE(testing::PrintToString(suffix.words));
    std::vector<uint32_t> words = {atomic[0],
                                   atomic[1],
                                   atomic[2],
                                   kCdna5WaitLoadZero,
                                   kCdna5GlobalInvDev[0],
                                   kCdna5GlobalInvDev[1],
                                   kCdna5GlobalInvDev[2]};
    words.insert(words.end(), suffix.words.begin(), suffix.words.end());
    words.insert(words.end(), load.begin(), load.end());
    const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
    FaultMutationError error;
    const FailureOr<AtomicOrderInventory> inventory =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inventory.succeeded()) << error.message;
    const FailureOr<AtomicOrderSelection> selected =
        select_atomic_weaken_order(inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(selected.succeeded()) << error.message;
    const AtomicOrderSite &site = selected.value().site();
    const FailureOr<AtomicOrderResult> result =
        apply_atomic_weaken_order(context, selected.value(), AtomicOrderEdge::Acquire, error);
    if (!suffix.complete) {
      EXPECT_TRUE(site.acquire_members.empty());
      EXPECT_TRUE(result.failed());
      EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
      continue;
    }
    ASSERT_EQ(site.acquire_members.size(), 1u);
    EXPECT_EQ(site.acquire_members.front().offset, 16u);
    ASSERT_TRUE(result.succeeded()) << error.message;
    EXPECT_TRUE(matches_profile_order_oracle(context, site, site.acquire_members, fixture.arch,
                                             result.value().image));
  }
}

TEST(FaultAtomicWeakenOrderProfiles, Cdna5PreservesProducerWaitAndRequiresWritebackDrain) {
  const test::AtomicTargetCase &fixture = test::kAtomicTargetCases[0];
  const std::array<uint32_t, 3> store = cdna5::build_vglobal(
      cdna5::kGlobalStoreB32Vglobal, {.saddr = amdgpu::kModernNullSelector, .vsrc = 4, .vaddr = 2});
  for (const uint8_t scope : {2, 3}) {
    SCOPED_TRACE(static_cast<int>(scope));
    const std::array<uint32_t, 3> atomic = cdna5::build_vglobal(
        cdna5::kGlobalAtomicAddU32Vglobal, {.saddr = amdgpu::kModernNullSelector,
                                            .vdst = 6,
                                            .scope = scope,
                                            .th = 1,
                                            .vsrc = 4,
                                            .vaddr = 2});
    const uint32_t wb = kCdna5GlobalWbDev[0];
    const uint32_t wb_scope = static_cast<uint32_t>(scope) << 18;
    const std::array<Cdna5CompletionCase, 4> prefixes = {{
        {.words = {wb, wb_scope, 0}},
        {.words = {kCdna5WaitStoreZero, wb, wb_scope, 0}},
        {.words = {kCdna5WaitStoreZero, wb, wb_scope, 0, kCdna5WaitStoreZero + 1}},
        {.words = {kCdna5WaitStoreZero, wb, wb_scope, 0, kCdna5WaitStoreZero}, .complete = true},
    }};
    for (const Cdna5CompletionCase &prefix : prefixes) {
      SCOPED_TRACE(testing::PrintToString(prefix.words));
      std::vector<uint32_t> words(store.begin(), store.end());
      words.insert(words.end(), prefix.words.begin(), prefix.words.end());
      words.insert(words.end(), atomic.begin(), atomic.end());
      const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
      FaultMutationError error;
      const FailureOr<AtomicOrderInventory> inventory =
          discover_atomic_weaken_order(context, "test_kernel", error);
      ASSERT_TRUE(inventory.succeeded()) << error.message;
      const FailureOr<AtomicOrderSelection> selected = select_atomic_weaken_order(
          inventory.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(selected.succeeded()) << error.message;
      const AtomicOrderSite &site = selected.value().site();
      const FailureOr<AtomicOrderResult> result =
          apply_atomic_weaken_order(context, selected.value(), AtomicOrderEdge::Release, error);
      if (!prefix.complete) {
        EXPECT_TRUE(site.release_members.empty());
        EXPECT_TRUE(result.failed());
        EXPECT_EQ(error.code, FaultMutationErrorCode::NoCandidates);
        continue;
      }
      ASSERT_EQ(site.release_members.size(), 2u);
      EXPECT_EQ(site.release_members[0].offset, 16u);
      EXPECT_EQ(site.release_members[1].offset, 28u);
      ASSERT_TRUE(result.succeeded()) << error.message;
      EXPECT_TRUE(matches_profile_order_oracle(context, site, site.release_members, fixture.arch,
                                               result.value().image));
    }
  }
}

TEST(FaultAtomicWeakenOrderProfiles, Cdna5CompilerSequencePreservesKmcntAndTrailingLoadWait) {
  const test::AtomicTargetCase &fixture = test::kAtomicTargetCases[0]; // gfx1250 wave32
  const std::array<uint32_t, 3> atomic =
      test::atomic_test_words(fixture, test::AtomicTestForm::GlobalAdd, 4);
  // Real amdclang++ gfx1250 compiler sequence:
  // global_wb scope:SCOPE_DEV; s_wait_storecnt 0; s_wait_kmcnt 0; global_atomic_add_u32;
  // s_wait_loadcnt 0; global_inv scope:SCOPE_DEV; s_wait_loadcnt 0.
  std::vector<uint32_t> words = {
      kCdna5GlobalWbDev[0],
      kCdna5GlobalWbDev[1],
      kCdna5GlobalWbDev[2],
      kCdna5WaitStoreZero,
      kCdna5WaitKmcntZero,
      atomic[0],
      atomic[1],
      atomic[2],
      kCdna5WaitLoadZero,
      kCdna5GlobalInvDev[0],
      kCdna5GlobalInvDev[1],
      kCdna5GlobalInvDev[2],
      kCdna5WaitLoadZero,
  };
  const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> inv =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(inv.succeeded()) << error.message;
  ASSERT_EQ(inv.value().sites().size(), 1u);
  const AtomicOrderSite &site = inv.value().sites().front();
  EXPECT_EQ(site.offset, 20u);
  EXPECT_TRUE(site.order_supported);
  ASSERT_EQ(site.release_members.size(), 2u);
  EXPECT_EQ(site.release_members[0].offset, 0u);
  EXPECT_EQ(site.release_members[0].form, "global_wb");
  EXPECT_EQ(site.release_members[1].offset, 12u);
  EXPECT_EQ(site.release_members[1].form, "s_wait_storecnt");
  ASSERT_EQ(site.acquire_members.size(), 1u);
  EXPECT_EQ(site.acquire_members[0].offset, 36u);
  EXPECT_EQ(site.acquire_members[0].form, "global_inv");

  const FailureOr<AtomicOrderSelection> sel =
      select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(sel.succeeded());

  // Release/Any removes global_wb + s_wait_storecnt 0, preserving s_wait_kmcnt 0 and acquire.
  for (const AtomicOrderEdge edge : {AtomicOrderEdge::Release, AtomicOrderEdge::Any}) {
    const FailureOr<AtomicOrderResult> rel =
        apply_atomic_weaken_order(context, sel.value(), edge, error);
    ASSERT_TRUE(rel.succeeded()) << error.message;
    EXPECT_EQ(rel.value().applied_edge, AtomicOrderEdge::Release);
    EXPECT_EQ(rel.value().physical_edit_count, 2u);
    EXPECT_TRUE(matches_profile_order_oracle(context, site, site.release_members, fixture.arch,
                                             rel.value().image));
  }

  // Acquire removes ONLY global_inv, preserving both s_wait_loadcnt 0 instructions.
  const FailureOr<AtomicOrderResult> acq =
      apply_atomic_weaken_order(context, sel.value(), AtomicOrderEdge::Acquire, error);
  ASSERT_TRUE(acq.succeeded()) << error.message;
  EXPECT_EQ(acq.value().applied_edge, AtomicOrderEdge::Acquire);
  EXPECT_EQ(acq.value().physical_edit_count, 1u);
  EXPECT_TRUE(matches_profile_order_oracle(context, site, site.acquire_members, fixture.arch,
                                           acq.value().image));
}

TEST(FaultAtomicWeakenOrderProfiles,
     Cdna5SupportsBufferAtomicAndSeScopeInvalidateAndRejectsDsAndUnadmittedSibling) {
  const test::AtomicTargetCase &fixture = test::kAtomicTargetCases[0]; // gfx1250 wave32
  const std::array<uint32_t, 3> buffer_atomic =
      cdna5::build_vbuffer(cdna5::kBufferAtomicAddU32Vbuffer,
                           {.vdata = 6, .rsrc = 4, .scope = 2, .th = 1, .offen = 1, .vaddr = 2});
  std::vector<uint32_t> words = {
      kCdna5DsAddU32[0],    kCdna5DsAddU32[1],   kCdna5GlobalWbDev[0], kCdna5GlobalWbDev[1],
      kCdna5GlobalWbDev[2], kCdna5WaitStoreZero, buffer_atomic[0],     buffer_atomic[1],
      buffer_atomic[2],     kCdna5WaitLoadZero,  kCdna5GlobalInvSe[0], kCdna5GlobalInvSe[1],
      kCdna5GlobalInvSe[2],
  };
  const FaultMutationContext context(test::make_atomic_sequence_elf(fixture, std::move(words)));
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> inv =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(inv.succeeded()) << error.message;
  ASSERT_EQ(inv.value().sites().size(), 2u);
  EXPECT_FALSE(inv.value().sites()[0].order_supported);
  EXPECT_TRUE(inv.value().sites()[1].order_supported);
  ASSERT_EQ(inv.value().sites()[1].release_members.size(), 2u);
  EXPECT_EQ(inv.value().sites()[1].release_members[0].form, "global_wb");
  EXPECT_EQ(inv.value().sites()[1].release_members[1].form, "s_wait_storecnt");
  ASSERT_EQ(inv.value().sites()[1].acquire_members.size(), 1u);

  const FailureOr<AtomicOrderSelection> ds_sel =
      select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(ds_sel.succeeded());
  EXPECT_TRUE(
      apply_atomic_weaken_order(context, ds_sel.value(), AtomicOrderEdge::Any, error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedForm);

  const FailureOr<AtomicOrderSelection> buf_sel =
      select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 1}, error);
  ASSERT_TRUE(buf_sel.succeeded());
  const FailureOr<AtomicOrderResult> acq =
      apply_atomic_weaken_order(context, buf_sel.value(), AtomicOrderEdge::Acquire, error);
  ASSERT_TRUE(acq.succeeded()) << error.message;
  EXPECT_TRUE(matches_profile_order_oracle(context, inv.value().sites()[1],
                                           inv.value().sites()[1].acquire_members, fixture.arch,
                                           acq.value().image));

  // Unadmitted sibling target gfx1251 fails closed with UnsupportedTarget (no cross-target
  // admission merely because ISA family enum matches Cdna5).
  const test::AtomicTargetCase &gfx1251 = test::kAtomicTargetCases[1];
  const FaultMutationContext unadmitted_ctx(test::make_atomic_sequence_elf(
      gfx1251, {kCdna5GlobalWbDev[0], kCdna5GlobalWbDev[1], kCdna5GlobalWbDev[2], buffer_atomic[0],
                buffer_atomic[1], buffer_atomic[2]}));
  EXPECT_TRUE(discover_atomic_weaken_order(unadmitted_ctx, "test_kernel", error).failed());
  EXPECT_EQ(error.code, FaultMutationErrorCode::UnsupportedTarget);
}

TEST(FaultAtomicWeakenOrderProfiles,
     Cdna34PendingRegisterGuardsRejectScalarTimestampTypedAndNonzeroVmcnt) {
  constexpr std::array<uint32_t, 2> kSMemrealtime = {0xc0940000u, 0x00000000u};
  constexpr std::array<uint32_t, 2> kSLoadDword = {0xc0020104u, 0x00000000u};
  constexpr std::array<uint32_t, 2> kSStoreDword = {0xc0420104u, 0x00000000u};
  constexpr std::array<uint32_t, 2> kSBufferAtomicSwapGlc = {0xc1030104u, 0x00000000u};
  constexpr std::array<uint32_t, 2> kTbufferLoadFormatX = {0xea200000u, 0x80020200u};
  constexpr std::array<uint32_t, 2> kDsWriteB32 = {0xd81a0000u, 0x00000100u};
  constexpr std::array<uint32_t, 2> kGlobalLoadDword = {0xdc508000u, 0x027f0000u};

  for (const size_t case_index : {0u, 1u}) {
    const test::LegacyAtomicTargetCase &fixture = test::kLegacyAtomicTargetCases[case_index];
    SCOPED_TRACE(fixture.name);
    const std::array<uint32_t, 2> global_atomic =
        test::legacy_atomic_words(fixture, test::LegacyAtomicForm::GlobalAdd, 0, true);
    FaultMutationError error;

    // 1. Pending scalar timestamp (s_memrealtime), scalar load (s_load_dword), and returning
    // s_buffer_atomic_swap glc must keep their lgkmcnt(0) wait.
    for (const std::array<uint32_t, 2> &producer :
         {kSMemrealtime, kSLoadDword, kSBufferAtomicSwapGlc}) {
      const FaultMutationContext ctx(test::make_legacy_atomic_sequence_elf(
          fixture,
          {producer[0], producer[1], kCdnaWaitLgkmcntZero, global_atomic[0], global_atomic[1]}));
      const FailureOr<AtomicOrderInventory> inv =
          discover_atomic_weaken_order(ctx, "test_kernel", error);
      ASSERT_TRUE(inv.succeeded()) << error.message;
      const size_t expected_sites = producer == kSBufferAtomicSwapGlc ? 2u : 1u;
      ASSERT_EQ(inv.value().sites().size(), expected_sites);
      const AtomicOrderSite &target_site = inv.value().sites().back();
      EXPECT_EQ(target_site.offset, 12u);
      EXPECT_FALSE(target_site.order_supported);
      EXPECT_TRUE(target_site.release_members.empty());
    }

    // 2. Control: an earlier retained lgkmcnt(0) wait drains s_memrealtime before a subsequent
    // ds_write_b32 + lgkmcnt(0) publication boundary, so the second wait remains removable.
    {
      const FaultMutationContext ctx(test::make_legacy_atomic_sequence_elf(
          fixture, {kSMemrealtime[0], kSMemrealtime[1], kCdnaWaitLgkmcntZero, kDsWriteB32[0],
                    kDsWriteB32[1], kCdnaWaitLgkmcntZero, global_atomic[0], global_atomic[1]}));
      const FailureOr<AtomicOrderInventory> inv =
          discover_atomic_weaken_order(ctx, "test_kernel", error);
      ASSERT_TRUE(inv.succeeded()) << error.message;
      ASSERT_EQ(inv.value().sites().size(), 1u);
      ASSERT_EQ(inv.value().sites()[0].release_members.size(), 1u);
      EXPECT_EQ(inv.value().sites()[0].release_members[0].offset, 20u);
      const FailureOr<AtomicOrderSelection> sel =
          select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
      ASSERT_TRUE(sel.succeeded());
      const FailureOr<AtomicOrderResult> rel =
          apply_atomic_weaken_order(ctx, sel.value(), AtomicOrderEdge::Release, error);
      ASSERT_TRUE(rel.succeeded()) << error.message;
      EXPECT_TRUE(matches_profile_order_oracle(ctx, inv.value().sites()[0],
                                               inv.value().sites()[0].release_members, fixture.arch,
                                               rel.value().image));
    }

    // 3. Control: s_store_dword writes memory (no register destination), so lgkmcnt(0) stays
    // removable.
    {
      const FaultMutationContext ctx(test::make_legacy_atomic_sequence_elf(
          fixture, {kSStoreDword[0], kSStoreDword[1], kCdnaWaitLgkmcntZero, global_atomic[0],
                    global_atomic[1]}));
      const FailureOr<AtomicOrderInventory> inv =
          discover_atomic_weaken_order(ctx, "test_kernel", error);
      ASSERT_TRUE(inv.succeeded()) << error.message;
      ASSERT_EQ(inv.value().sites().size(), 1u);
      ASSERT_EQ(inv.value().sites()[0].release_members.size(), 1u);
    }

    // 4. Pending typed-buffer load (tbuffer_load_format_x) must protect combined vmcnt(0)
    // lgkmcnt(0) wait.
    {
      const FaultMutationContext ctx(test::make_legacy_atomic_sequence_elf(
          fixture,
          {kTbufferLoadFormatX[0], kTbufferLoadFormatX[1], kCdnaBufferWbl2Sc1[0],
           kCdnaBufferWbl2Sc1[1], kCdnaWaitVmcntLgkmcntZero, global_atomic[0], global_atomic[1]}));
      const FailureOr<AtomicOrderInventory> inv =
          discover_atomic_weaken_order(ctx, "test_kernel", error);
      ASSERT_TRUE(inv.succeeded()) << error.message;
      ASSERT_EQ(inv.value().sites().size(), 1u);
      EXPECT_FALSE(inv.value().sites()[0].order_supported);
      EXPECT_TRUE(inv.value().sites()[0].release_members.empty());
    }

    // 5. Finite nonzero vmcnt(1) lgkmcnt(0) must protect pending VMEM loads, whereas max-counter
    // lgkmcnt(0)-only does not constrain VMCNT and remains admitted for LDS publication.
    {
      const FaultMutationContext nonzero_ctx(test::make_legacy_atomic_sequence_elf(
          fixture, {kDsWriteB32[0], kDsWriteB32[1], kGlobalLoadDword[0], kGlobalLoadDword[1],
                    kGlobalLoadDword[0], kGlobalLoadDword[1], kCdnaWaitVmcntOneLgkmcntZero,
                    global_atomic[0], global_atomic[1]}));
      const FailureOr<AtomicOrderInventory> nonzero_inv =
          discover_atomic_weaken_order(nonzero_ctx, "test_kernel", error);
      ASSERT_TRUE(nonzero_inv.succeeded()) << error.message;
      ASSERT_EQ(nonzero_inv.value().sites().size(), 1u);
      EXPECT_FALSE(nonzero_inv.value().sites()[0].order_supported);
      EXPECT_TRUE(nonzero_inv.value().sites()[0].release_members.empty());

      const FaultMutationContext lds_only_ctx(test::make_legacy_atomic_sequence_elf(
          fixture, {kDsWriteB32[0], kDsWriteB32[1], kGlobalLoadDword[0], kGlobalLoadDword[1],
                    kCdnaWaitLgkmcntZero, global_atomic[0], global_atomic[1]}));
      const FailureOr<AtomicOrderInventory> lds_only_inv =
          discover_atomic_weaken_order(lds_only_ctx, "test_kernel", error);
      ASSERT_TRUE(lds_only_inv.succeeded()) << error.message;
      ASSERT_EQ(lds_only_inv.value().sites().size(), 1u);
      ASSERT_EQ(lds_only_inv.value().sites()[0].release_members.size(), 1u);
    }
  }
}

} // namespace
} // namespace rocjitsu
