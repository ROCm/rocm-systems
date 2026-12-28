// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "../../data_only_code_object.h"
#include "../../rewritable_test_util.h"
#include "rocjitsu/isa/isa_family.h"
#include "target_fixture.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/consan/encoding.h"
#include "rocjitsu/code/consan/image/artifact.h"
#include "rocjitsu/code/consan/transfer_wait.h"
#include "rocjitsu/code/patch/code_object_patcher.h"
#include "rocjitsu/code/patch/consan/local_helper.h"
#include "rocjitsu/code/patch/consan/tensor_layout.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"

#include "../../dbi_test_util.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <utility>

namespace rocjitsu::consan {
namespace {

constexpr const TargetProfile &kTarget = kNativeLdsTargets[2];

TEST(ConSanInput, DirectToLdsRequiresBoundedAnchorAndOriginalCompletion) {
  const auto path = test::target_fixture_path({"gfx950", 64}, "direct_lds_correct");
  if (path.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const auto image = test::read_fixture(path);
  const TargetProfile &target = *target_profile(950);
  InputError error;
  const auto input = build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(input.succeeded()) << error.message;
  ASSERT_GE(input.value().accesses.size(), 2u);
  const auto &b32 = input.value().accesses[0];
  const auto &b128 = input.value().accesses[1];
  ASSERT_EQ(b32.origin, AccessOrigin::DirectToLds);
  ASSERT_EQ(b128.origin, AccessOrigin::DirectToLds);
  EXPECT_EQ(b32.immediate_bytes, 0); // Original M0 literal has bit 18 set.
  EXPECT_EQ(b128.immediate_bytes, 256);
  EXPECT_EQ(b32.original_completion_wait, b128.original_completion_wait);
  const auto artifact = prepare(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  const auto encoded = encode_manifest(artifact.value().manifest);
  ASSERT_TRUE(encoded.succeeded());
  const auto decoded = decode_manifest(encoded.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), artifact.value().manifest);
  Manifest manifest = decoded.value();
  ASSERT_EQ(manifest.barriers.size(), 1u);
  BarrierFacts &barrier = manifest.barriers.front();
  SiteFacts &transfer = manifest.sites.front();
  const uint64_t completion_wait = transfer.original_completion_wait;
  transfer.original_completion_wait = barrier.original_signal;
  EXPECT_TRUE(validate_manifest(manifest).failed());

  // A barrier proved by dataflow has no adjacent drain PC to compare against.
  barrier.drain_proof = BarrierDrainProof::NoOutstandingLds;
  barrier.original_drain = 0;
  transfer.original_completion_wait = completion_wait;
  EXPECT_TRUE(validate_manifest(manifest).succeeded());
  transfer.original_completion_wait = barrier.original_signal;
  EXPECT_TRUE(validate_manifest(manifest).failed());
  ASSERT_GE(b32.original_offset, 16u);
  const auto mutation = [&](uint64_t pc, uint32_t replacement, InputErrorCode code) {
    std::vector<uint8_t> bytes = image;
    const uint64_t offset = input.value().text_file_offset + pc;
    ASSERT_LE(offset + sizeof(replacement), bytes.size());
    std::memcpy(bytes.data() + offset, &replacement, sizeof(replacement));
    SCOPED_TRACE(::testing::Message() << "word " << std::hex << replacement << " at " << pc);
    EXPECT_TRUE(build_input_program(bytes, target, "lds_producer_consumer", error).failed());
    EXPECT_EQ(error.code, code) << error.message;
  };
  mutation(b32.original_offset - 8, 0x10000, InputErrorCode::UnsupportedAccess);
  mutation(b128.original_offset - 8, 272,
           InputErrorCode::UnsupportedAccess); // Last lane exceeds LDS.
  mutation(b128.original_offset - 8, 255, InputErrorCode::UnsupportedAccess);
  mutation(b128.original_offset - 8, 128, InputErrorCode::UnsupportedSynchronization);
  mutation(b128.original_offset - 12, 0xbe8c00ff, InputErrorCode::UnsupportedAccess); // Writes s12.
  // Replacing the NOP with a fresh constant M0 write leaves no wait state.
  mutation(b32.original_offset - 4,
           cdna4::build_sop1(cdna4::kSMovB32Sop1,
                             {.ssrc0 = cdna4::OPR_SSRC_POS_INT_MIN, .sdst = cdna4::OPR_SDST_M0})[0],
           InputErrorCode::UnsupportedAccess);
  // Even a valid NOP cannot certify a definition which a predecessor can skip.
  mutation(b32.original_offset - 16, cdna4::build_sopp(cdna4::kSCbranchScc1Sopp, {.simm16 = 2})[0],
           InputErrorCode::UnsupportedAccess);
  uint32_t issue;
  std::memcpy(&issue, image.data() + input.value().text_file_offset + b32.original_offset, 4);
  mutation(b32.original_offset, issue | 4u, InputErrorCode::UnsupportedAccess);
  mutation(b32.original_completion_wait, 0xbf800000,
           InputErrorCode::UnsupportedSynchronization); // nop
  mutation(b32.original_completion_wait, 0xbf8c0f71,
           InputErrorCode::UnsupportedSynchronization); // vmcnt(1)
  mutation(b32.original_completion_wait, 0xbf8cc07f,
           InputErrorCode::UnsupportedSynchronization); // lgkmcnt(0)
}

TEST(ConSanInput, Gfx942DirectToLdsMasksM0To16BitsAndAdmitsOnlyDword) {
  const auto path = test::target_fixture_path({"gfx942", 64}, "direct_lds_correct");
  if (path.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const auto image = test::read_fixture(path);
  const TargetProfile &target = *target_profile(942);
  InputError error;
  const auto input = build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(input.succeeded()) << error.message;
  ASSERT_EQ(input.value().accesses.size(), 2u);
  const auto &site = input.value().accesses.front();
  ASSERT_EQ(site.origin, AccessOrigin::DirectToLds);
  EXPECT_EQ(site.width, 4u);
  EXPECT_EQ(site.immediate_bytes, 0); // The fixture writes M0 bit 16.
  const auto prepared = prepare(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(prepared.succeeded()) << error.message;
  auto manifest = prepared.value().manifest;
  manifest.sites.front().width = 16;
  EXPECT_TRUE(validate_manifest(manifest).failed());

  // CDNA3 limits buffer loads to LDS to one dword of payload per lane.
  // Exercise raw DWORDX4 bytes independently of assembler validation.
  const uint64_t pc = input.value().text_file_offset + site.original_offset;
  std::vector<uint8_t> wide = image;
  constexpr auto words =
      cdna3::build_mubuf(cdna3::kBufferLoadDwordx4Mubuf,
                         {.offen = 1, .lds = 1, .vaddr = 2, .srsrc = 1, .soffset = 128});
  ASSERT_LE(pc + sizeof(words), wide.size());
  std::memcpy(wide.data() + pc, words.data(), sizeof(words));
  EXPECT_TRUE(build_input_program(wide, target, "lds_producer_consumer", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::DecodeFailure);
  EXPECT_NE(error.message.find("buffer_load_dwordx4 does not support LDS"), std::string::npos);

  // Keeping the same high bit but adding four bytes pushes lane 63 past
  // the fixed 256-byte allocation, despite the first 63 lanes fitting.
  std::vector<uint8_t> overrun = image;
  constexpr uint32_t past_end = 0x10004;
  ASSERT_GE(site.original_offset, 8u);
  std::memcpy(overrun.data() + pc - 8, &past_end, sizeof(past_end));
  EXPECT_TRUE(build_input_program(overrun, target, "lds_producer_consumer", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedAccess);
  EXPECT_EQ(error.text_offset, site.original_offset);
}

void check_async_transfer(std::string_view fixture, size_t first_transfer, AccessOrigin origin,
                          AccessKind access) {
  const std::filesystem::path path = test::target_fixture_path({"gfx1250", 32}, fixture);
  if (path.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const std::vector<uint8_t> image = test::read_fixture(path);
  const TargetProfile &target = *target_profile(1250);
  InputError error;
  const FailureOr<InputProgram> input =
      build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(input.succeeded()) << error.message;
  ASSERT_EQ(input.value().accesses.size(), 8u);
  constexpr std::array<uint32_t, 4> widths = {1, 4, 8, 16};
  const FailureOr<PreparedArtifact> artifact =
      prepare(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(artifact.value().manifest);
  ASSERT_TRUE(encoded.succeeded());
  const FailureOr<Manifest> decoded = decode_manifest(encoded.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), artifact.value().manifest);
  const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
  ASSERT_TRUE(prepared.is_valid());
  ASSERT_EQ(prepared.text_sections().size(), 1u);
  const Section &text = *prepared.text_sections().front();
  ASSERT_EQ(decoded.value().sites.size(), 8u);
  ASSERT_EQ(decoded.value().barriers.size(), 1u);
  // In each fixture the peer accesses occupy the other four sites.
  EXPECT_EQ(std::ranges::count(decoded.value().sites, origin, &SiteFacts::origin), 4);
  for (size_t i = 0; i < widths.size(); ++i) {
    const NativeLdsAccess &site = input.value().accesses[first_transfer + i];
    EXPECT_EQ(site.origin, origin);
    EXPECT_EQ(site.kind, access);
    EXPECT_EQ(site.width, widths[i]);
    EXPECT_EQ(site.guest_size, 12u);
    EXPECT_EQ(site.address_vgpr, 2u); // The global address is a separate operand.
    EXPECT_EQ(site.original_completion_wait, site.original_offset + 12);
    const SiteFacts &saved = decoded.value().sites[first_transfer + i];
    EXPECT_EQ(saved.prepared_guest_size, 12u);
    EXPECT_NE(saved.prepared_guest_offset, saved.original_offset);
    EXPECT_EQ(std::memcmp(image.data() + input.value().text_file_offset + saved.original_offset,
                          artifact.value().image.data() + text.sectionOffset() +
                              saved.prepared_guest_offset,
                          12),
              0);
  }

  const NativeLdsAccess &first = input.value().accesses[first_transfer];
  const auto reject_word = [&](uint64_t pc, uint32_t word, InputErrorCode code) {
    std::vector<uint8_t> changed = image;
    std::memcpy(changed.data() + input.value().text_file_offset + pc, &word, sizeof(word));
    EXPECT_TRUE(build_input_program(changed, target, "lds_producer_consumer", error).failed());
    EXPECT_EQ(error.code, code) << error.message;
  };
  // Preserve VADDR in the low byte of the third dword and set IOFFSET to one.
  reject_word(first.original_offset + 8, (1u << 8) | 3u, InputErrorCode::UnsupportedAccess);
  for (const uint32_t other :
       {cdna5::build_sopp(cdna5::kSNopSopp)[0], cdna5::build_sopp(cdna5::kSWaitDscntSopp)[0],
        cdna5::build_sopp(cdna5::kSWaitAsynccntSopp, {.simm16 = 1})[0]}) {
    reject_word(first.original_completion_wait, other, InputErrorCode::UnsupportedSynchronization);
  }
  Manifest malformed = decoded.value();
  // A plausible aligned PC past the issue still has to name the real ASYNC
  // drain in both executable images. Here it points to the next address setup.
  malformed.sites[first_transfer].original_completion_wait += 4;
  EXPECT_TRUE(validate_manifest(malformed).succeeded());
  util::StringDiagnostic image_error;
  EXPECT_TRUE(
      verify_artifact_images(malformed, image, artifact.value().image, image_error.emitter())
          .failed());
  EXPECT_EQ(image_error.message(), "LDS transfer completion does not map to the original drain");
  malformed = decoded.value();
  malformed.sites[first_transfer].access =
      access == AccessKind::Read ? AccessKind::Write : AccessKind::Read;
  EXPECT_TRUE(validate_manifest(malformed).failed());
  malformed = decoded.value();
  malformed.sites[first_transfer].original_completion_wait =
      malformed.barriers.front().original_wait;
  EXPECT_TRUE(validate_manifest(malformed).failed());
  malformed = decoded.value();
  BarrierFacts &barrier = malformed.barriers.front();
  barrier.drain_proof = BarrierDrainProof::NoOutstandingLds;
  barrier.original_drain = 0;
  EXPECT_TRUE(validate_manifest(malformed).succeeded());
  malformed.sites.front().original_completion_wait = barrier.original_signal;
  EXPECT_TRUE(validate_manifest(malformed).failed());
}

TEST(ConSanInput, AsyncToLdsUsesVdstAndRequiresOriginalAsyncDrain) {
  check_async_transfer("async_to_lds_correct", 0, AccessOrigin::AsyncToLds, AccessKind::Write);
}

void check_tensor_transfer(bool store) {
  const std::filesystem::path path = test::target_fixture_path(
      {"gfx1250", 32}, store ? "tensor_store_b16_overlap" : "tensor_load_b8_overlap");
  if (path.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const std::vector<uint8_t> original = test::read_fixture(path);
  const TargetProfile &target = *target_profile(1250);
  InputError error;
  const FailureOr<InputProgram> input =
      build_input_program(original, target, "lds_producer_consumer", error);
  ASSERT_TRUE(input.succeeded()) << error.message;
  const AccessOrigin origin = store ? AccessOrigin::TensorFromLds : AccessOrigin::TensorToLds;
  const auto found = std::ranges::find(input.value().accesses, origin, &NativeLdsAccess::origin);
  ASSERT_NE(found, input.value().accesses.end());
  const NativeLdsAccess &transfer = *found;
  EXPECT_EQ(transfer.kind, store ? AccessKind::Read : AccessKind::Write);
  EXPECT_EQ(transfer.width, 0u);
  EXPECT_EQ(transfer.guest_size, 12u);
  const uint64_t text = input.value().text_file_offset;
  // A group must fit in both the guest's declared allocation and the ISA's
  // ordinary SGPR file. The optional groups must both be present or both NULL.
  for (const std::array<uint8_t, 4> groups : {std::array<uint8_t, 4>{124, 8, 124, 124},
                                              {0, 124, 124, 124},
                                              {0, 8, 0, 124},
                                              {0, 8, 124, 0},
                                              {0, 8, 16, 0},
                                              {0, 8, 0, 105}}) {
    const std::array<uint32_t, 3> malformed =
        tensor_issue(origin, groups[0], groups[1], groups[2], groups[3]);
    std::vector<uint8_t> changed = original;
    std::memcpy(changed.data() + text + transfer.original_offset, malformed.data(), 12);
    EXPECT_TRUE(build_input_program(changed, target, "lds_producer_consumer", error).failed());
    EXPECT_TRUE(error.message.find("invalid operand selector") != std::string::npos ||
                error.message.find("valid descriptor register groups") != std::string::npos)
        << error.message;
  }
  if (store) {
    // A prepared probe also drains DS. Check producer readiness in the original
    // image so its successful output cannot be attributed to instrumentation.
    ASSERT_NE(found, input.value().accesses.begin());
    const NativeLdsAccess &producer = *std::prev(found);
    ASSERT_EQ(producer.origin, AccessOrigin::Native);
    ASSERT_EQ(producer.kind, AccessKind::Write);
    const uint64_t drain = producer.original_offset + producer.guest_size;
    ASSERT_LT(drain, transfer.original_offset);
    uint32_t word;
    std::memcpy(&word, original.data() + text + drain, sizeof(word));
    ASSERT_EQ(word, cdna5::build_sopp(cdna5::kSWaitDscntSopp)[0]);
  }
  const auto reject = [&](uint64_t offset, uint32_t word, std::string_view reason) {
    SCOPED_TRACE(::testing::Message() << "patch " << std::hex << word << " at " << offset);
    std::vector<uint8_t> changed = original;
    std::memcpy(changed.data() + text + offset, &word, sizeof(word));
    // The site selector omits this transfer. Completion still requires proof.
    const FailureOr<PreparedArtifact> out =
        prepare(changed, target, "lds_producer_consumer", error, FlatPolicy::Likely,
                {2, (transfer.site + 1) % 2});
    EXPECT_TRUE(out.failed());
    EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization) << error.message;
    EXPECT_NE(error.message.find(reason), std::string::npos) << error.message;
  };
  for (const uint32_t wait :
       {cdna5::build_sopp(cdna5::kSNopSopp)[0], cdna5::build_sopp(cdna5::kSWaitAsynccntSopp)[0],
        cdna5::build_sopp(cdna5::kSWaitTensorcntSopp, {.simm16 = 1})[0]}) {
    reject(transfer.original_completion_wait, wait, "original zero counter wait");
  }

  // Stores ignore the multicast bits. Both directions require bit 18 clear.
  std::optional<uint64_t> mask_pc;
  std::optional<uint64_t> pair_move_pc;
  for (uint64_t pc = input.value().kernel.entry_text_offset; pc < transfer.original_offset;
       pc += 4) {
    uint32_t word;
    std::memcpy(&word, original.data() + text + pc, 4);
    if (word == (store ? 0x30001u : 0x30000u)) {
      ASSERT_FALSE(mask_pc);
      mask_pc = pc;
    }
    if (word == cdna5::build_sop1(cdna5::kSMovB64Sop1, {.ssrc0 = 128, .sdst = 14})[0]) {
      pair_move_pc = pc;
    }
  }
  ASSERT_TRUE(mask_pc);
  reject(*mask_pc, 0x70000, "atomic-barrier");
  if (!store) {
    reject(*mask_pc, 0x30001, "multicast");
  }
  // A pair move after that proof overwrites both s8 (D1[0]) and s9.
  ASSERT_TRUE(pair_move_pc);
  ASSERT_GT(*pair_move_pc, *mask_pc);
  reject(*pair_move_pc, cdna5::build_sop1(cdna5::kSMovB64Sop1, {.ssrc0 = 6, .sdst = 8})[0],
         "atomic-barrier");

  const FailureOr<PreparedArtifact> artifact =
      prepare(original, target, "lds_producer_consumer", error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  const AmdGpuCodeObject object(artifact.value().image.data(), artifact.value().image.size());
  ASSERT_TRUE(object.is_valid());
  const SiteFacts &site = artifact.value().manifest.sites[transfer.site];
  const Section &prepared_text = *object.text_sections().front();
  EXPECT_EQ(std::memcmp(prepared_text.data() + site.prepared_guest_offset,
                        original.data() + text + site.original_offset, 12),
            0);
  EXPECT_EQ(std::memcmp(prepared_text.data() + site.original_completion_wait,
                        original.data() + text + site.original_completion_wait, 4),
            0);
  // Even matching guest and relocated bytes cannot qualify a singly NULL
  // encoding. Update the image identities so replay reaches the ISA check.
  for (const bool null_d2 : {false, true}) {
    const std::array<uint32_t, 3> issue =
        tensor_issue(origin, 0, 8, null_d2 ? 124 : 0, null_d2 ? 0 : 124);
    std::vector<uint8_t> guest = original;
    std::vector<uint8_t> relocated = artifact.value().image;
    std::memcpy(guest.data() + text + site.original_offset, issue.data(), sizeof(issue));
    std::memcpy(relocated.data() + prepared_text.sectionOffset() + site.prepared_guest_offset,
                issue.data(), sizeof(issue));
    Manifest manifest = artifact.value().manifest;
    manifest.original.sha256 = digest(guest);
    manifest.prepared.sha256 = digest(relocated);
    util::StringDiagnostic invalid_groups;
    EXPECT_TRUE(
        verify_artifact_images(manifest, guest, relocated, invalid_groups.emitter()).failed());
    EXPECT_NE(invalid_groups.message().find("invalid descriptor register groups"),
              std::string::npos)
        << invalid_groups.message();
  }
  const uint64_t next = site.prepared_guest_offset + site.prepared_guest_size;
  const int64_t displacement =
      static_cast<int64_t>(site.original_offset + 12) - static_cast<int64_t>(next + 4);
  ASSERT_EQ(displacement % 4, 0);
  ASSERT_GE(displacement / 4, INT16_MIN);
  ASSERT_LE(displacement / 4, INT16_MAX);
  const FailureOr<uint32_t> continuation =
      build_s_branch(static_cast<int16_t>(displacement / 4), target.arch);
  ASSERT_TRUE(continuation.succeeded());
  uint32_t actual;
  std::memcpy(&actual, prepared_text.data() + next, sizeof(actual));
  EXPECT_EQ(actual, continuation.value());
  // A plausible ASYNC site cannot certify itself with the saved tensor drain.
  Manifest malformed = artifact.value().manifest;
  malformed.sites[transfer.site].origin =
      store ? AccessOrigin::AsyncFromLds : AccessOrigin::AsyncToLds;
  malformed.sites[transfer.site].width = 4;
  ASSERT_TRUE(validate_manifest(malformed).succeeded());
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(
      verify_artifact_images(malformed, original, artifact.value().image, diagnostic.emitter())
          .failed());
  // Load and store use the same TENSORcnt but encode opposite LDS accesses.
  malformed = artifact.value().manifest;
  malformed.sites[transfer.site].origin =
      store ? AccessOrigin::TensorToLds : AccessOrigin::TensorFromLds;
  malformed.sites[transfer.site].access = store ? AccessKind::Write : AccessKind::Read;
  ASSERT_TRUE(validate_manifest(malformed).succeeded());
  EXPECT_TRUE(
      verify_artifact_images(malformed, original, artifact.value().image, diagnostic.emitter())
          .failed());
}

TEST(ConSanInput, TensorPipelineRequiresDistinctGuestTransferAndWorkgroupDrains) {
  const auto path = test::target_fixture_path({"gfx1250", 32}, "tensor_pipeline_full");
  if (path.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const auto image = test::read_fixture(path);
  const TargetProfile &target = *target_profile(1250);
  InputError error;
  const auto input = build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(input.succeeded()) << error.message;
  const auto artifact = prepare(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  const Manifest &manifest = artifact.value().manifest;
  ASSERT_EQ(manifest.sites.size(), 4u);
  ASSERT_EQ(manifest.barriers.size(), 2u);
  const uint64_t text = input.value().text_file_offset;
  const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
  ASSERT_TRUE(prepared.is_valid());
  const char *rewritten = prepared.text_sections().front()->data();
  const auto reject = [&](uint64_t offset, uint32_t word, std::string_view reason) {
    std::vector<uint8_t> changed = image;
    std::memcpy(changed.data() + text + offset, &word, sizeof(word));
    EXPECT_TRUE(prepare(changed, target, "lds_producer_consumer", error).failed());
    EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization) << error.message;
    EXPECT_NE(error.message.find(reason), std::string::npos) << error.message;
  };
  const uint32_t ds_wait = cdna5::build_sopp(cdna5::kSWaitDscntSopp)[0];
  const uint32_t tensor_wait = cdna5::build_sopp(cdna5::kSWaitTensorcntSopp)[0];
  const uint32_t nop = cdna5::build_sopp(cdna5::kSNopSopp)[0];
  const SiteFacts &load = manifest.sites.front();
  const SiteFacts &store = manifest.sites.back();
  ASSERT_EQ(load.origin, AccessOrigin::TensorToLds);
  ASSERT_EQ(store.origin, AccessOrigin::TensorFromLds);
  EXPECT_LT(load.original_completion_wait, manifest.barriers.front().original_drain);
  EXPECT_GT(store.original_offset, manifest.barriers.back().original_wait);
  for (const SiteFacts *site : {&load, &store}) {
    ASSERT_EQ(site->prepared_guest_size, 12u);
    EXPECT_EQ(std::memcmp(rewritten + site->prepared_guest_offset,
                          image.data() + text + site->original_offset, 12),
              0);
    EXPECT_EQ(std::memcmp(image.data() + text + site->original_completion_wait, &tensor_wait, 4),
              0);
    EXPECT_EQ(std::memcmp(rewritten + site->original_completion_wait, &tensor_wait, 4), 0);
    reject(site->original_completion_wait, nop, "original zero counter wait");
    reject(site->original_completion_wait, ds_wait, "original zero counter wait");
    // Each issue immediately follows the literal control word for D1[0].
    const uint64_t control = site->original_offset - 4;
    const uint32_t dword_elements = 2u << 16;
    ASSERT_EQ(std::memcmp(image.data() + text + control, &dword_elements, 4), 0);
    reject(control, dword_elements | (1u << 18), "atomic-barrier");
    if (site->origin == AccessOrigin::TensorToLds) {
      reject(control, dword_elements | 1, "multicast");
    }
  }
  for (const BarrierFacts &group : manifest.barriers) {
    ASSERT_EQ(group.drain_proof, BarrierDrainProof::AdjacentZeroWait);
    EXPECT_EQ(std::memcmp(image.data() + text + group.original_drain, &ds_wait, 4), 0);
    EXPECT_EQ(std::memcmp(rewritten + group.original_drain, &ds_wait, 4), 0);
  }

  // Only the tensor DMA precedes A, and its own wait has already completed it.
  std::vector<uint8_t> changed = image;
  ASSERT_TRUE(
      wire::write_u32(changed, text + manifest.barriers.front().original_drain, tensor_wait));
  const FailureOr<PreparedArtifact> dataflow =
      prepare(changed, target, "lds_producer_consumer", error);
  ASSERT_TRUE(dataflow.succeeded()) << error.message;
  ASSERT_EQ(dataflow.value().manifest.barriers.size(), 2u);
  EXPECT_EQ(dataflow.value().manifest.barriers.front().drain_proof,
            BarrierDrainProof::NoOutstandingLds);
  EXPECT_EQ(dataflow.value().manifest.barriers.front().original_drain, 0u);
  EXPECT_EQ(dataflow.value().manifest.sites.front().original_completion_wait,
            load.original_completion_wait);

  // B's DS wait is the one that completes wave 1's LDS store.
  reject(manifest.barriers.back().original_drain, tensor_wait, "no outstanding original LDS");
}

TEST(ConSanInput, TensorDescriptorRankFiveMasksInteriorAxesAndTracksExactExtent) {
  TensorFields fields{};
  fields.descriptor = 1;
  fields.base = 16;
  fields.control = 2u << 16; // B32
  fields.bounds_low = 2u << 16;
  fields.bounds_middle = 6u << 16;
  fields.bounds_tile = 3u << 16;
  fields.tile = 2u << 16; // The second axis has a positive bound and a zero tile.
  fields.d2[0] = 1;
  fields.d2[1] = 2;
  fields.d2[3] = 2u << 16;
  fields.d3[1] = 2u << 16;
  fields.d3[2] = 2u << 16;
  fields.store = true;
  const TensorLayout layout = tensor_layout(fields, 96);
  EXPECT_EQ(layout.status, wire::kTensorSampled);
  ASSERT_EQ(layout.elements, 24u);
  // Enumerate the guest's four active axes in descriptor order. Addresses
  // 96..111 belong to masked coordinates at the end of this store tile.
  unsigned linear = 0;
  for (unsigned outer = 0; outer < 2; ++outer) {
    for (unsigned plane = 0; plane < 2; ++plane) {
      for (unsigned row = 0; row < 2; ++row) {
        for (unsigned column = 0; column < 3; ++column, ++linear) {
          EXPECT_EQ(tensor_store_sample(fields, layout, linear), row < 1 && column < 2);
          EXPECT_EQ(tensor_byte(layout, linear, 0), 4u * linear);
        }
      }
    }
  }
  EXPECT_EQ(tensor_layout(fields, 95).status, wire::kTensorOutOfBounds);
  fields.store = false;
  EXPECT_EQ(tensor_layout(fields, 96).status, wire::kTensorOutOfBounds);
  EXPECT_EQ(tensor_layout(fields, 112).status, wire::kTensorSampled);
  fields.bounds_middle = 0;
  EXPECT_EQ(tensor_layout(fields, 0).status, 0u);
}

TEST(ConSanInput, TensorGatherAndScatterDecodeBothIndexGroupsAtBothWidths) {
  for (const bool wide : {false, true}) {
    TensorFields fields{};
    fields.descriptor = wide ? 0xc0000001u : 0x80000001u;
    fields.bounds_low = 1u << 16;
    fields.bounds_middle = 2u << 16;
    fields.bounds_tile = 2u << 16;
    fields.tile = wide ? 8 : 16;
    fields.store = true;
    for (unsigned row = 0; row < fields.tile; ++row) {
      const unsigned index = row % 3 == 0 ? (wide ? 0x10001u : 5u) : 1u;
      const unsigned word = wide ? row : row / 2;
      unsigned *group = word < 4 ? fields.d2 : fields.d3;
      group[word % 4] |= index << (wide ? 0 : (row % 2) * 16);
    }
    const TensorLayout layout = tensor_layout(fields, 32);
    ASSERT_EQ(layout.status, wire::kTensorSampled);
    for (unsigned row = 0; row < fields.tile; ++row) {
      EXPECT_EQ(tensor_store_sample(fields, layout, 2 * row), row % 3 != 0);
      EXPECT_FALSE(tensor_store_sample(fields, layout, 2 * row + 1));
    }
    fields.store = false;
    EXPECT_EQ(tensor_layout(fields, 2 * fields.tile).status, wire::kTensorSampled);
  }
}

TEST(ConSanInput, TensorDescriptorEmptyInvalidOverflowAndIterationAlias) {
  TensorFields fields{};
  fields.descriptor = 1;
  fields.control = 1u << 19;
  fields.bounds_low = 3u << 16;
  fields.bounds_middle = 2u << 16;
  fields.bounds_tile = 3u << 16;
  fields.tile = 2;
  fields.d2[3] = 1u << 16;
  fields.d3[2] = 0xffff0000;
  fields.alias = true;
  TensorLayout layout = tensor_layout(fields, 6);
  EXPECT_EQ(layout.status, wire::kTensorSampled);
  EXPECT_EQ(layout.iterations, 2u);
  EXPECT_EQ(tensor_byte(layout, 5, 1), 5u);
  fields.d2[1] = ~0u;
  EXPECT_EQ(tensor_layout(fields, ~0u).status, wire::kTensorOutOfBounds);
  fields.d2[1] = 0;
  fields.alias = false;
  EXPECT_EQ(tensor_layout(fields, ~0u).status, wire::kTensorUnsupportedLayout);
  fields.descriptor = 0;
  EXPECT_EQ(tensor_layout(fields, 0).status, 0u);
  fields.descriptor = 3;
  EXPECT_EQ(tensor_layout(fields, 0).status, wire::kTensorUnsupportedLayout);
  fields.descriptor = 1;
  fields.control = 0;
  fields.bounds_tile = 0xffff0000;
  fields.tile = ~0u;
  fields.d2[3] = 0xffff0000;
  EXPECT_EQ(tensor_layout(fields, ~0u).status, wire::kTensorUnsupportedLayout);
  fields.bounds_tile = 0;
  EXPECT_EQ(tensor_layout(fields, 0).status, 0u);
  fields.descriptor = 0xc0000001u;
  fields.tile = 9;
  EXPECT_EQ(tensor_layout(fields, 0).status, wire::kTensorUnsupportedLayout);
  fields.descriptor = 0x80000001u;
  fields.tile = 17;
  EXPECT_EQ(tensor_layout(fields, 0).status, wire::kTensorUnsupportedLayout);
}

TEST(ConSanInput, TensorIteratedLoadRestartsPaddingAtEachTile) {
  // Match the simulator regression for #14661. Load two 3x1 B32 tiles with
  // one dword of padding per two and a five-element LDS increment.
  constexpr unsigned kLdsBytes = 2048;
  const TensorFields fields = {.descriptor = 1,
                               .base = 2012,
                               .control = (2u << 16) | (1u << 19) | (1u << 20),
                               .bounds_low = 3u << 16,
                               .bounds_middle = 2u << 16,
                               .bounds_tile = 3u << 16,
                               .tile = 1,
                               .d2 = {0, 5, 3, 1u << 16},
                               .d3 = {},
                               .store = false,
                               .alias = false};
  const TensorLayout layout = tensor_layout(fields, kLdsBytes);
  EXPECT_EQ(layout.status, wire::kTensorSampled);
  constexpr std::array<std::array<unsigned, 3>, 2> kExpected = {
      {{2012, 2016, 2024}, {2032, 2036, 2044}}};
  ASSERT_EQ(layout.elements, kExpected.front().size());
  ASSERT_EQ(layout.iterations, kExpected.size());
  for (unsigned iteration = 0; iteration < layout.iterations; ++iteration) {
    for (unsigned element = 0; element < layout.elements; ++element) {
      EXPECT_EQ(fields.base + tensor_byte(layout, element, iteration),
                kExpected[iteration][element])
          << "iteration " << iteration << ", element " << element;
    }
  }
  EXPECT_EQ(tensor_layout(fields, kLdsBytes - 1).status, wire::kTensorOutOfBounds);
}

TEST(ConSanInput, TensorLoadRequiresOriginalTensorDrainAndOrdinaryCompletionBeforeSampling) {
  check_tensor_transfer(false);
}

TEST(ConSanInput, TensorStoreUsesOriginalProducerAndTensorDrains) { check_tensor_transfer(true); }

TEST(ConSanInput, AsyncFromLdsUsesVsrcAndRequiresOriginalAsyncDrain) {
  check_async_transfer("async_from_lds_correct", 4, AccessOrigin::AsyncFromLds, AccessKind::Read);
}

TEST(ConSanInput, UniformStoreProofRequiresTwoLocalBroadcastsCoveringActiveLanes) {
  const std::filesystem::path fixture =
      test::target_fixture_path({"gfx1250", 32}, "width-flat-load-backward");
  if (fixture.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const std::vector<uint8_t> image = test::read_fixture(fixture);
  const TargetProfile &target = *target_profile(1250);
  InputError error;
  const FailureOr<InputProgram> baseline =
      build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(baseline.succeeded()) << error.message;
  const size_t entry =
      baseline.value().text_file_offset + baseline.value().kernel.entry_text_offset;
  const auto candidate = [&](std::initializer_list<uint32_t> setup) {
    std::vector<uint32_t> words(setup);
    const std::array<uint32_t, 2> store =
        cdna5::build_vds(cdna5::kDsStoreB32Vds, {.offset0 = 4, .addr = 1, .data0 = 2});
    words.insert(words.end(), store.begin(), store.end());
    words.push_back(cdna5::build_sopp(cdna5::kSEndpgmSopp)[0]);
    std::vector<uint8_t> bytes = image;
    if (entry + words.size() * sizeof(uint32_t) > bytes.size()) {
      return std::vector<uint8_t>{};
    }
    std::memcpy(bytes.data() + entry, words.data(), words.size() * sizeof(uint32_t));
    return bytes;
  };
  const auto check = [&](std::initializer_list<uint32_t> setup, UniformStoreProof expected) {
    const std::vector<uint8_t> bytes = candidate(setup);
    const FailureOr<InputProgram> program =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(program.succeeded()) << error.message;
    ASSERT_EQ(program.value().accesses.size(), 1u);
    EXPECT_EQ(program.value().accesses.front().uniform_store_proof, expected);
  };
  const auto move = [](uint8_t destination, uint16_t source) {
    return cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = source, .vdst = destination})[0];
  };
  const auto set_exec = [](uint8_t source) {
    return cdna5::build_sop1(cdna5::kSMovB32Sop1,
                             {.ssrc0 = source, .sdst = cdna5::OPR_SDST_EXEC_LO})[0];
  };
  constexpr uint32_t address = move(1, cdna5::OPR_SSRC_POS_INT_MIN);
  constexpr uint32_t data = move(2, 4); // s4
  constexpr uint32_t partial = set_exec(cdna5::OPR_SSRC_POS_INT_MIN + 3);
  constexpr uint32_t narrow = cdna5::build_sop1(cdna5::kSAndSaveExecB32Sop1,
                                                {.ssrc0 = cdna5::OPR_SSRC_VCC_LO, .sdst = 8})[0];
  constexpr uint32_t branch = cdna5::build_sopp(cdna5::kSCbranchScc1Sopp, {.simm16 = 1})[0];
  constexpr UniformStoreProof proved = UniformStoreProof::BlockLocalBroadcast;
  constexpr UniformStoreProof unknown = UniformStoreProof::None;
  check({partial, address, data}, proved);
  check({address, data, narrow}, proved);
  check({partial, address, data, set_exec(cdna5::OPR_SSRC_NEG_INT_MIN)}, unknown);
  check({move(1, cdna5::OPR_SRC_VGPR_MIN), data}, unknown);
  check({address, move(2, cdna5::OPR_SRC_VGPR_MIN)}, unknown);
  check({address, data, move(1, cdna5::OPR_SRC_VGPR_MIN)}, unknown);
  // v_mov_b32_dpp v2, v2 row_shr:1 row_mask:1 bank_mask:1
  check({address, data, move(2, amdgpu::SRC_DPP), 0x11011102}, unknown);
  check({address, branch, data}, unknown); // branch can skip the data definition
  const std::vector<uint8_t> banked =
      candidate({cdna5::build_sopp(cdna5::kSSetVgprMsbSopp, {.simm16 = 1})[0], address, data});
  EXPECT_TRUE(build_input_program(banked, target, "lds_producer_consumer", error).failed());
}

TEST(ConSanInput, MultiwordProofRequiresEveryWordOfTheDecodedStoreTuple) {
  const std::filesystem::path fixture =
      test::target_fixture_path({"gfx1250", 32}, "width-flat-load-backward");
  if (fixture.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const std::vector<uint8_t> image = test::read_fixture(fixture);
  const TargetProfile &target = *target_profile(1250);
  InputError error;
  const FailureOr<InputProgram> baseline =
      build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(baseline.succeeded()) << error.message;
  const size_t entry =
      baseline.value().text_file_offset + baseline.value().kernel.entry_text_offset;
  const auto move = [](uint8_t dst, uint16_t src) {
    return cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = src, .vdst = dst})[0];
  };
  constexpr uint8_t address = 1;
  constexpr uint8_t data = 2;
  const auto check = [&](uint16_t opcode, uint8_t words, std::initializer_list<uint32_t> clobber,
                         UniformStoreProof expected, uint8_t address_reg = 1) {
    // Distinct SGPR broadcasts model a four-word packed value at B128.
    std::vector<uint32_t> code = {move(address_reg, cdna5::OPR_SRC_POS_INT_MIN)};
    for (uint8_t i = 0; i < words; ++i) {
      code.push_back(move(data + i, 4 + i));
    }
    code.insert(code.end(), clobber);
    const std::array<uint32_t, 2> store =
        cdna5::build_vds(opcode, {.addr = address_reg, .data0 = data});
    code.insert(code.end(), store.begin(), store.end());
    code.push_back(cdna5::build_sopp(cdna5::kSEndpgmSopp)[0]);
    std::vector<uint8_t> candidate = image;
    ASSERT_LE(entry + code.size() * sizeof(uint32_t), candidate.size());
    std::memcpy(candidate.data() + entry, code.data(), code.size() * sizeof(uint32_t));
    const FailureOr<InputProgram> input =
        build_input_program(candidate, target, "lds_producer_consumer", error);
    ASSERT_TRUE(input.succeeded()) << error.message;
    ASSERT_FALSE(input.value().accesses.empty());
    const NativeLdsAccess &site = input.value().accesses.back();
    EXPECT_EQ(site.width, words * 4u);
    EXPECT_EQ(site.uniform_store_proof, expected);
  };
  constexpr UniformStoreProof proved = UniformStoreProof::BlockLocalBroadcast;
  constexpr UniformStoreProof unknown = UniformStoreProof::None;
  constexpr std::array forms = {cdna5::kDsStoreB64Vds, cdna5::kDsStoreB96Vds,
                                cdna5::kDsStoreB128Vds};
  for (uint8_t i = 0; i < forms.size(); ++i) {
    const uint8_t words = i + 2;
    SCOPED_TRACE(::testing::Message() << "B" << words * 32);
    check(forms[i], words, {}, proved);
    check(forms[i], words, {}, proved, data + words - 1); // ADDR aliases the high word.
    for (uint8_t reg = address; reg < data + words; ++reg) {
      check(forms[i], words, {move(reg, cdna5::OPR_SRC_VGPR_MIN)}, unknown);
    }

    // The B64 load writes a pair. Cover partial overlaps at both boundaries
    // and an adjacent pair immediately past DATA0 (including the B96 case).
    for (uint8_t dst : {uint8_t{address - 1}, uint8_t(data + words - 1), uint8_t(data + words)}) {
      const std::array<uint32_t, 2> overwrite =
          cdna5::build_vds(cdna5::kDsLoadB64Vds, {.addr = address, .vdst = dst});
      check(forms[i], words, {overwrite[0], overwrite[1]}, dst == data + words ? proved : unknown);
    }
  }
}

TEST(ConSanInput, SubwordProofFollowsSelectedBytesAcrossD16LoadsAndByteShifts) {
  const std::filesystem::path fixture =
      test::target_fixture_path({"gfx1250", 32}, "width-flat-load-backward");
  if (fixture.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const std::vector<uint8_t> image = test::read_fixture(fixture);
  const TargetProfile &target = *target_profile(1250);
  InputError error;
  const FailureOr<InputProgram> baseline =
      build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(baseline.succeeded()) << error.message;
  const size_t entry =
      baseline.value().text_file_offset + baseline.value().kernel.entry_text_offset;
  constexpr uint8_t addr = 1;
  constexpr uint8_t data = 2;
  constexpr uint32_t broadcast_addr =
      cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = cdna5::OPR_SRC_POS_INT_MIN, .vdst = addr})[0];
  constexpr uint32_t broadcast_data =
      cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 4, .vdst = data})[0];
  const auto shift = [](uint16_t opcode, uint8_t amount, uint8_t dst = 2) {
    return cdna5::build_vop2(opcode,
                             {.src0 = static_cast<uint16_t>(cdna5::OPR_SRC_POS_INT_MIN + amount),
                              .vsrc1 = data,
                              .vdst = dst})[0];
  };
  const auto check = [&](uint16_t load_opcode, std::initializer_list<uint32_t> setup,
                         uint16_t store_opcode, bool proved, uint8_t address = 1,
                         uint8_t payload = 2) {
    std::vector<uint32_t> code = {broadcast_addr, broadcast_data};
    const std::array<uint32_t, 2> load =
        cdna5::build_vds(load_opcode, {.addr = addr, .vdst = data});
    code.insert(code.end(), load.begin(), load.end());
    code.push_back(cdna5::build_sopp(cdna5::kSWaitDscntSopp, {.simm16 = 0})[0]);
    code.insert(code.end(), setup);
    const std::array<uint32_t, 2> store =
        cdna5::build_vds(store_opcode, {.addr = address, .data0 = payload});
    code.insert(code.end(), store.begin(), store.end());
    code.push_back(cdna5::build_sopp(cdna5::kSEndpgmSopp)[0]);
    std::vector<uint8_t> candidate = image;
    ASSERT_LE(entry + code.size() * sizeof(uint32_t), candidate.size());
    std::memcpy(candidate.data() + entry, code.data(), code.size() * sizeof(uint32_t));
    const FailureOr<InputProgram> input =
        build_input_program(candidate, target, "lds_producer_consumer", error);
    ASSERT_TRUE(input.succeeded()) << error.message;
    ASSERT_EQ(input.value().accesses.size(), 2u);
    EXPECT_EQ(input.value().accesses.back().uniform_store_proof,
              proved ? UniformStoreProof::BlockLocalBroadcast : UniformStoreProof::None);
  };
  constexpr uint16_t load_high = cdna5::kDsLoadU16D16HiVds;
  constexpr uint16_t load_low = cdna5::kDsLoadU16D16Vds;
  constexpr uint16_t store_byte = cdna5::kDsStoreB8Vds;
  constexpr uint16_t store_half = cdna5::kDsStoreB16Vds;
  constexpr uint16_t store_byte_high = cdna5::kDsStoreB8D16HiVds;
  constexpr uint16_t store_half_high = cdna5::kDsStoreB16D16HiVds;
  constexpr uint32_t left = shift(cdna5::kVLshlrevB32Vop2, 8);
  constexpr uint32_t right = shift(cdna5::kVLshrrevB32Vop2, 8);
  // Loading the high half leaves bytes 0 and 1 uniform. Shifting by a byte
  // moves exactly one of these into the selected half of each store below.
  check(load_high, {right}, store_byte, true);
  check(load_high, {right}, store_half, false);
  check(load_high, {left}, store_byte_high, true);
  check(load_high, {left}, store_half_high, false);
  check(load_low, {left}, store_byte_high, false);
  check(load_low, {right}, store_byte, false);
  check(load_high, {shift(cdna5::kVLshrrevB32Vop2, 7)}, store_byte, false);
  check(load_high, {shift(cdna5::kVLshrrevB32Vop2, 8, 3)}, store_byte, true, addr, 3);
  check(load_high, {}, cdna5::kDsStoreB32Vds, false);
  // A half-uniform ADDR is insufficient, even when its selected data is proved.
  check(load_high, {}, store_half, false, data, data);
  // A later whole-word write or EXEC expansion invalidates every byte.
  constexpr uint32_t varying =
      cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = cdna5::OPR_SRC_VGPR_MIN, .vdst = data})[0];
  constexpr uint32_t set_exec =
      cdna5::build_sop1(cdna5::kSMovB32Sop1,
                        {.ssrc0 = cdna5::OPR_SSRC_NEG_INT_MIN, .sdst = cdna5::OPR_SDST_EXEC_LO})[0];
  check(load_high, {right, varying}, store_byte, false);
  check(load_high, {right, set_exec}, store_byte, false);
}

TEST(ConSanInput, Wave64UniformStoreRequiresTheSameExecBitsAndVgprBank) {
  const std::filesystem::path fixture =
      test::target_fixture_path({"gfx950", 64}, "width-flat-load-overlap");
  if (fixture.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const std::vector<uint8_t> image = test::read_fixture(fixture);
  const TargetProfile &target = *target_profile(950);
  InputError error;
  const FailureOr<InputProgram> baseline =
      build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(baseline.succeeded()) << error.message;
  const size_t entry =
      baseline.value().text_file_offset + baseline.value().kernel.entry_text_offset;
  constexpr uint32_t address = cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 4, .vdst = 1})[0];
  constexpr uint32_t data =
      cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = cdna4::OPR_SRC_POS_INT_MIN, .vdst = 2})[0];
  const auto check = [&](uint32_t update, std::optional<UniformStoreProof> expected,
                         uint8_t accumulator = 0) {
    const std::array<uint32_t, 2> store =
        cdna4::build_ds(cdna4::kDsWriteB32Ds, {.acc = accumulator, .addr = 1, .data0 = 2});
    const std::array words = {address,  data,     update,
                              store[0], store[1], cdna4::build_sopp(cdna4::kSEndpgmSopp)[0]};
    std::vector<uint8_t> bytes = image;
    ASSERT_LE(entry + sizeof(words), bytes.size());
    std::memcpy(bytes.data() + entry, words.data(), sizeof(words));
    const FailureOr<InputProgram> input =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_EQ(input.succeeded(), expected.has_value()) << error.message;
    if (expected) {
      ASSERT_EQ(input.value().accesses.size(), 1u);
      EXPECT_EQ(input.value().accesses[0].uniform_store_proof, *expected);
    }
  };
  constexpr uint8_t lo = cdna4::OPR_SSRC_EXEC_LO;
  constexpr uint8_t hi = cdna4::OPR_SSRC_EXEC_HI;
  constexpr UniformStoreProof proved = UniformStoreProof::BlockLocalBroadcast;
  constexpr UniformStoreProof unknown = UniformStoreProof::None;
  check(cdna4::build_sop1(cdna4::kSAndSaveExecB64Sop1, {.ssrc0 = 2, .sdst = 8})[0], proved);
  check(cdna4::build_sop2(cdna4::kSAndB64Sop2, {.ssrc0 = lo, .ssrc1 = 2, .sdst = lo})[0], proved);
  check(cdna4::build_sop2(cdna4::kSAndB32Sop2, {.ssrc0 = 2, .ssrc1 = hi, .sdst = hi})[0], proved);
  check(cdna4::build_sop2(cdna4::kSAndB32Sop2, {.ssrc0 = lo, .ssrc1 = 2, .sdst = hi})[0], unknown);
  check(cdna4::build_sop1(cdna4::kSMovB32Sop1, {.ssrc0 = 2, .sdst = hi})[0], unknown);
  check(cdna4::build_sop1(cdna4::kSMovB64Sop1, {.ssrc0 = 8, .sdst = lo})[0], unknown);
  check(cdna4::build_sopc(cdna4::kSSetGprIdxOnSopc, {.ssrc0 = 5, .ssrc1 = 8})[0], std::nullopt);
  check(cdna4::build_sopp(cdna4::kSNopSopp)[0], std::nullopt, 1);
}

TEST(ConSanInput, GroupFlatNeedsAnUnclobberedApertureOnEveryIncomingPathAndActiveLane) {
  const std::filesystem::path fixture =
      test::target_fixture_path({"gfx950", 64}, "width-flat-load-overlap");
  if (fixture.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const std::vector<uint8_t> image = test::read_fixture(fixture);
  ASSERT_FALSE(image.empty());
  const auto &target = *target_profile(950);
  InputError error;
  const auto baseline = build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(baseline.succeeded()) << error.message;
  const size_t entry =
      baseline.value().text_file_offset + baseline.value().kernel.entry_text_offset;
  constexpr uint32_t shared = 0xbe8401eb;  // s_mov_b64 s[4:5], src_shared_base
  constexpr uint32_t copy = 0x7e060205;    // v_mov_b32_e32 v3, s5
  constexpr uint32_t clobber = 0x7e060280; // v_mov_b32_e32 v3, 0
  constexpr uint32_t narrow = 0xbe88206a;  // s_and_saveexec_b64 s[8:9], vcc
  constexpr uint32_t restore = 0xbefe0108; // s_mov_b64 exec, s[8:9]
  constexpr uint32_t select = 0x85050705;  // s_cselect_b32 s5, s5, s7
  const auto check = [&](std::initializer_list<uint32_t> setup, bool admitted,
                         FlatAssumption premise = FlatAssumption::None) {
    auto candidate = image;
    std::vector<uint32_t> words(setup);
    words.insert(words.end(), {0xdc500000, 0x02000002, 0xbf810000}); // FLAT load then endpgm
    ASSERT_LE(entry + words.size() * 4, candidate.size());
    std::memcpy(candidate.data() + entry, words.data(), words.size() * 4);
    const auto input = build_input_program(candidate, target, "lds_producer_consumer", error);
    ASSERT_EQ(input.succeeded(), admitted) << error.message;
    if (admitted) {
      ASSERT_EQ(input.value().accesses.size(), 1u);
      EXPECT_EQ(input.value().accesses.front().origin, AccessOrigin::GroupFlat);
      EXPECT_EQ(input.value().accesses.front().assumption, premise);
      if (premise == FlatAssumption::SelectedSharedHigh) {
        EXPECT_TRUE(build_input_program(candidate, target, "lds_producer_consumer", error, {},
                                        FlatPolicy::Strict)
                        .failed());
        EXPECT_EQ(error.code, InputErrorCode::UnsupportedAccess);
      }
    } else {
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedAccess);
    }
  };
  // An extended literal carries its numeric payload in the decoded operand.
  // Even the two aperture selector values must behave like an unknown pointer.
  constexpr uint32_t literal = 0xbe8401ff; // s_mov_b64 s[4:5], literal32
  for (const uint32_t value : {235u, 237u, 239u}) {
    SCOPED_TRACE(value);
    const std::array<uint32_t, 10> words = {
        shared,    copy,  0xdc500000, 0x02000002,             // observed shared load
        literal,   value, copy,       0xdc500000, 0x02000002, // excluded load from the literal
        0xbf810000};
    auto candidate = image;
    ASSERT_LE(entry + sizeof(words), candidate.size());
    std::memcpy(candidate.data() + entry, words.data(), sizeof(words));
    const auto result = prepare(candidate, target, "lds_producer_consumer", error);
    ASSERT_TRUE(result.succeeded()) << error.message;
    const auto &manifest = result.value().manifest;
    ASSERT_EQ(manifest.sites.size(), 1u);
    ASSERT_EQ(manifest.flat_exclusions.size(), 1u);
    const auto &exclusion = manifest.flat_exclusions.front();
    EXPECT_EQ(exclusion.original_offset, baseline.value().kernel.entry_text_offset + 28);
    EXPECT_EQ(exclusion.reason, FlatExclusionReason::Unresolved);
  }
  check({shared, narrow, copy}, true);
  check({shared, copy, narrow}, true);
  check({shared, narrow, copy, restore}, false);
  check({shared, copy, clobber}, false);
  check({0xbe8401ed, copy}, false);                  // src_private_base, with the same low VGPR
  check({0xbe840100, copy}, false);                  // kernarg (global) pointer
  check({copy}, false);                              // no high-word definition
  check({shared, copy, 0xbf840001, clobber}, false); // conditional branch bypasses the clobber
  check({shared, 0xbe8601eb, select, copy}, true);   // both high words are shared
  check({shared, select, copy}, true, FlatAssumption::SelectedSharedHigh);
  constexpr uint32_t shared_or_zero = 0x85058005; // s_cselect_b32 s5, s5, 0
  constexpr uint32_t zero_or_shared = 0x85050580; // s_cselect_b32 s5, 0, s5
  check({shared, shared_or_zero, copy}, true, FlatAssumption::SelectedSharedHigh);
  check({shared, zero_or_shared, copy}, true, FlatAssumption::SelectedSharedHigh);
  check({shared_or_zero, copy}, false);             // no shared input
  check({0xbe8401ed, shared_or_zero, copy}, false); // private high or zero
  check({shared, 0x85058105, copy}, false);         // shared high or inline one
  check({shared, 0x8505ff05, 0, copy}, false);      // shared high or extended literal zero
  check({shared, 0x8505ff05, 128, copy}, false);    // payload matches the inline selector
  check({select, copy}, false);                     // neither high word is known shared
  check({shared, 0xbe8601ed, select, copy}, false); // known private alternative in s7
  check({shared, 0xbe860100, select, copy}, false); // known kernarg high in s7
  check({shared, select, narrow, copy, restore}, false);
  check({shared, select, copy, clobber}, false);
}

TEST(ConSanInput, StrictRejectsConditionalOnlyImageAndRevalidatesTheSavedPolicy) {
  const std::filesystem::path fixture =
      test::target_fixture_path({"gfx950", 64}, "width-flat-load-likely");
  if (fixture.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  auto image = test::read_fixture(fixture);
  const auto &target = *target_profile(950);
  InputError error;
  const auto mixed = build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(mixed.succeeded()) << error.message;
  ASSERT_EQ(mixed.value().accesses.size(), 2u);
  ASSERT_EQ(mixed.value().accesses[0].origin, AccessOrigin::Native);
  const auto offset = mixed.value().text_file_offset + mixed.value().accesses[0].original_offset;
  constexpr std::array<uint32_t, 2> nops = {0xbf800000, 0xbf800000};
  ASSERT_LE(offset + sizeof(nops), image.size());
  std::memcpy(image.data() + offset, nops.data(), sizeof(nops));
  auto likely = prepare(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(likely.succeeded()) << error.message;
  ASSERT_EQ(likely.value().manifest.sites.size(), 1u);
  EXPECT_EQ(likely.value().manifest.sites.front().assumption, FlatAssumption::SelectedSharedHigh);
  likely.value().manifest.options = mvp_options_digest(FlatPolicy::Strict);
  EXPECT_TRUE(validate_prepared(image, likely.value(), error).failed());
  EXPECT_TRUE(prepare(image, target, "lds_producer_consumer", error, FlatPolicy::Strict).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedAccess);
  EXPECT_NE(error.message.find("no observed LDS sites"), std::string::npos);
}

TEST(ConSanInput, ScalarFlatAppliesTheSitePolicyToTheAllocatedScalarPair) {
  const std::filesystem::path fixture =
      test::target_fixture_path({"gfx1250", 32}, "width-flat-load-backward");
  if (fixture.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const std::vector<uint8_t> image = test::read_fixture(fixture);
  const auto &target = *target_profile(1250);
  InputError error;
  const auto valid = build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(valid.succeeded()) << error.message;
  const auto &program = valid.value();
  ASSERT_EQ(program.accesses.size(), 2u);
  const auto &flat = program.accesses.back();
  EXPECT_EQ(flat.scalar_base, 4u);
  EXPECT_TRUE(flat.scaled_vector_offset);
  EXPECT_EQ(flat.immediate_bytes, -4);
  const size_t anchor = program.text_file_offset + flat.original_offset;
  for (const uint8_t selector : {3, 100, 124}) {
    auto invalid = image;
    // Odd and unallocated register pairs cannot form an ordinary base.
    // A null SADDR cannot scale the unmodified VGPR-pair address.
    invalid[anchor] = selector;
    EXPECT_TRUE(build_input_program(invalid, target, "lds_producer_consumer", error).failed());
  }
  const size_t entry = program.text_file_offset + program.kernel.entry_text_offset;
  const uint32_t shared_pair = 0xbe8401eb; // s_mov_b64 s[4:5], src_shared_base
  auto global_image = image;
  bool found = false;
  for (size_t pos = entry; pos + 4 <= anchor; pos += 4) {
    if (std::memcmp(image.data() + pos, &shared_pair, 4) == 0) {
      global_image[pos] = 0; // s[0:1], the global kernarg pointer
      found = true;
      break;
    }
  }
  ASSERT_TRUE(found);
  const auto global = prepare(global_image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(global.succeeded()) << error.message;
  ASSERT_EQ(global.value().manifest.sites.size(), 1u);
  ASSERT_EQ(global.value().manifest.flat_exclusions.size(), 1u);
  EXPECT_EQ(global.value().manifest.flat_exclusions.front().reason, FlatExclusionReason::NonGroup);

  auto selected = image;
  // Replace the final vector displacement setup with s_cselect_b32 s5, s5, s7.
  // One arm retains the shared high word; the other has no aperture provenance.
  const uint32_t select = 0x98050705;
  std::memcpy(selected.data() + anchor - 4, &select, 4);
  const auto likely = prepare(selected, target, "lds_producer_consumer", error);
  ASSERT_TRUE(likely.succeeded()) << error.message;
  ASSERT_EQ(likely.value().manifest.sites.size(), 2u);
  EXPECT_EQ(likely.value().manifest.sites.back().assumption, FlatAssumption::SelectedSharedHigh);
  const auto strict = prepare(selected, target, "lds_producer_consumer", error, FlatPolicy::Strict);
  ASSERT_TRUE(strict.succeeded()) << error.message;
  ASSERT_EQ(strict.value().manifest.sites.size(), 1u);
  ASSERT_EQ(strict.value().manifest.flat_exclusions.size(), 1u);
  EXPECT_EQ(strict.value().manifest.flat_exclusions.front().reason, FlatExclusionReason::Strict);
}

TEST(ConSanInput, IdenticalFlatOpcodesKeepTheirSharedAndNonGroupMappings) {
  const std::filesystem::path fixture =
      test::target_fixture_path({"gfx950", 64}, "width-flat-load-overlap");
  if (fixture.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  std::vector<uint8_t> image = test::read_fixture(fixture);
  const auto &target = *target_profile(950);
  InputError error;
  const auto baseline = build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(baseline.succeeded()) << error.message;
  const std::array<uint32_t, 10> words = {
      0xbe8401ed, 0x85050105,                         // select private high s5 or kernarg high s1
      0x7e060205, 0xdc500ffc, 0x02000002,             // non-group pointer, load +4092
      0xbe8401eb, 0x7e060205, 0xdc500ffc, 0x02000002, // shared-base pointer, identical operation
      0xbf810000};
  const size_t entry =
      baseline.value().text_file_offset + baseline.value().kernel.entry_text_offset;
  ASSERT_LE(entry + sizeof(words), image.size());
  std::memcpy(image.data() + entry, words.data(), sizeof(words));
  const auto result = prepare(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(result.succeeded()) << error.message;
  ASSERT_EQ(result.value().manifest.sites.size(), 1u);
  EXPECT_EQ(result.value().manifest.sites.front().origin, AccessOrigin::GroupFlat);
  EXPECT_EQ(result.value().manifest.sites.front().original_offset,
            baseline.value().kernel.entry_text_offset + 28);
  ASSERT_EQ(result.value().manifest.flat_exclusions.size(), 1u);
  EXPECT_EQ(result.value().manifest.flat_exclusions.front().reason, FlatExclusionReason::NonGroup);
  EXPECT_TRUE(validate_prepared(image, result.value(), error).succeeded()) << error.message;
}

TEST(ConSanInput, GroupFlatChecksBothAddressWordsAndTheCompleteValueTuple) {
  const std::unique_ptr<Decoder> decoder = Decoder::create(IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  const auto check = [&](uint16_t opcode, cdna4::FlatBuilderFields fields) {
    const DecodeResult decoded = decoder->decode_window(cdna4::build_flat(opcode, fields));
    ASSERT_TRUE(decoded.succeeded());
    InputError error;
    std::vector<NativeLdsAccess> sites;
    EXPECT_TRUE(classify_lds_race_instruction(*decoded.value(), IsaFamily::Cdna4, 8, sites, error)
                    .failed());
    EXPECT_EQ(error.code, InputErrorCode::UnsupportedAccess);
    EXPECT_EQ(error.message, "FLAT operands exceed allocation");
    EXPECT_TRUE(sites.empty());
  };
  check(cdna4::kFlatLoadShortD16HiFlat, {.addr = 7, .vdst = 0});
  check(cdna4::kFlatLoadShortD16Flat, {.addr = 0, .vdst = 8});
  check(cdna4::kFlatStoreShortD16HiFlat, {.addr = 0, .data = 8});
  check(cdna4::kFlatLoadDwordx2Flat, {.addr = 0, .vdst = 7});
  check(cdna4::kFlatStoreDwordx2Flat, {.addr = 0, .data = 7});
  check(cdna4::kFlatLoadDwordx4Flat, {.addr = 0, .vdst = 5});
  check(cdna4::kFlatStoreDwordx4Flat, {.addr = 0, .data = 5});
}

TEST(ConSanInput, CallableProbeInsideLocalHelperInheritsTheCallersMode) {
  for (const test::TargetMode mode : {test::TargetMode{"gfx950", 64}, {"gfx1250", 32}}) {
    SCOPED_TRACE(mode.target);
    const auto &profile = *target_profile(mode.target);
    const std::filesystem::path fixture = test::target_fixture_path(mode, "width-flat-load-helper");
    if (fixture.empty()) {
      GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
    }
    auto image = test::read_fixture(fixture);
    ASSERT_FALSE(image.empty());
    InputError error;
    const auto input = build_input_program(image, profile, "lds_producer_consumer", error);
    ASSERT_TRUE(input.succeeded()) << error.message;
    ASSERT_EQ(input.value().accesses.size(), 2u);
    ASSERT_EQ(input.value().accesses.back().assumption, FlatAssumption::HelperLoadAt);
    const uint64_t guest_pc = input.value().accesses.back().original_offset;
    const auto ret = build_s_setpc_b64(30, profile.arch);
    ASSERT_TRUE(ret.succeeded());
    const auto body =
        ::rocjitsu::test::make_amdgpu_probe_elf("observe", {ret.value()}, profile.elf_machine);
    const AmdGpuCodeObject probe(body.data(), body.size());

    // Replace the scalar-to-vector move in the caller with a mode change of
    // the same size. The helper has no ordinary CFG predecessor to expose it.
    const auto file = input.value().text_file_offset;
    std::optional<uint64_t> move;
    for (uint64_t offset = input.value().kernel.entry_text_offset; offset < guest_pc; offset += 4) {
      if (wire::read_u32(image, file + offset) == 0x7e0a0204u) { // v_mov_b32_e32 v5, s4
        ASSERT_FALSE(move);
        move = file + offset;
      }
    }
    ASSERT_TRUE(move);
    for (const bool unsafe : {false, true}) {
      if (unsafe) {
        wire::write_u32(image, *move,
                        profile.arch == IsaFamily::Cdna4
                            ? 0xbf110104u   // s_set_gpr_idx_on s4, gpr_idx(SRC0)
                            : 0xbf860001u); // s_set_vgpr_msb 1
      }
      const AmdGpuCodeObject object(image.data(), image.size());
      Instrumentor instrumentor(object, profile.arch);
      instrumentor.add_point({.anchor_offset = guest_pc,
                              .kind = InstrumentationKind::BeforeInst,
                              .probe_obj = &probe,
                              .probe_symbol = "observe",
                              .probe_args = {}});
      const auto sites = instrumentor.validate_points();
      EXPECT_EQ(sites.errors.empty(), !unsafe)
          << (sites.errors.empty() ? "" : sites.errors.front());
    }
  }
}

TEST(ConSanInput, DirectLocalHelperRequiresTheTerminalApiOperationAndMatchingReturn) {
  const auto &profile = *target_profile("gfx950");
  const test::TargetMode mode{"gfx950", 64};
  for (std::string_view control : {"lookalike", "other", "width", "earlier", "wrong", "private",
                                   "global", "alias", "badreturn", "clobber"}) {
    SCOPED_TRACE(control);
    const std::filesystem::path fixture =
        test::target_fixture_path(mode, "width-flat-load-helper" + std::string(control));
    if (fixture.empty()) {
      GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
    }
    const auto image = test::read_fixture(fixture);
    ASSERT_FALSE(image.empty());
    InputError error;
    if (control == "width") {
      const AmdGpuCodeObject object(image.data(), image.size());
      auto decoder = Decoder::create(default_isa_target_registry(), profile.public_id);
      const std::array<uint64_t, 1> entries{0};
      const auto blocks = BasicBlock::build_reachable(object, *decoder, profile.arch, entries);
      ASSERT_TRUE(blocks.succeeded());
      std::vector<BasicBlock *> scope;
      for (auto &block : blocks.value()) {
        scope.push_back(block.get());
      }
      const auto helper = qualify_local_helper(object, scope, mode.wave_size, error);
      ASSERT_TRUE(helper.succeeded()) << error.message;
      EXPECT_EQ(helper.value().api, AccessKind::Read);
      EXPECT_EQ(helper.value().terminal_access, nullptr);
    }
    const auto artifact = prepare(image, profile, "lds_producer_consumer", error);
    if (control == "alias" || control == "badreturn" || control == "clobber") {
      EXPECT_TRUE(artifact.failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedFlow) << error.message;
      continue;
    }
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    ASSERT_TRUE(validate_prepared(image, artifact.value(), error).succeeded()) << error.message;
    const auto &manifest = artifact.value().manifest;
    ASSERT_EQ(manifest.flat_exclusions.size(), 1u);
    EXPECT_EQ(manifest.flat_exclusions.front().assumption, FlatAssumption::None);
    EXPECT_EQ(manifest.flat_exclusions.front().reason, control == "global" || control == "private"
                                                           ? FlatExclusionReason::NonGroup
                                                           : FlatExclusionReason::Unresolved);
    if (control == "earlier") {
      ASSERT_EQ(manifest.sites.size(), 2u);
      EXPECT_EQ(manifest.sites.back().assumption, FlatAssumption::HelperLoadAt);
      EXPECT_GT(manifest.sites.back().original_offset,
                manifest.flat_exclusions.front().original_offset);
    } else {
      ASSERT_EQ(manifest.sites.size(), 1u);
      EXPECT_EQ(manifest.sites.front().origin, AccessOrigin::Native);
    }
  }
}

TEST(ConSanInput, HelperStoreMustPrecedeItsLaterObservedCallerSiteInSourceOrder) {
  constexpr test::TargetMode mode = {.target = "gfx950", .wave_size = 64};
  const TargetProfile &profile = *target_profile(mode.target);
  InputError error;
  const std::filesystem::path fixture = test::target_fixture_path(mode, "width-flat-store-helper");
  if (fixture.empty()) {
    GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
  }
  const std::vector<uint8_t> placed_before = test::read_fixture(fixture);
  ASSERT_FALSE(placed_before.empty());
  const FailureOr<PreparedArtifact> accepted =
      prepare(placed_before, profile, "lds_producer_consumer", error);
  ASSERT_TRUE(accepted.succeeded()) << error.message;
  ASSERT_EQ(accepted.value().manifest.sites.size(), 2u);
  EXPECT_EQ(accepted.value().manifest.sites.front().assumption, FlatAssumption::HelperStoreAt);

  const std::vector<uint8_t> placed_after =
      test::read_fixture(test::target_fixture_path(mode, "width-flat-store-helper-after-caller"));
  ASSERT_FALSE(placed_after.empty());
  EXPECT_TRUE(prepare(placed_after, profile, "lds_producer_consumer", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedFlow);
  EXPECT_EQ(error.message, "MVP requires increasing LDS access order along every CFG path");
}

TEST(ConSanInput, LocalHelperAndCallerBarrierMustFollowTheirSourcePcOrder) {
  for (const test::TargetMode mode : {test::TargetMode{"gfx950", 64}, {"gfx1250", 32}}) {
    SCOPED_TRACE(mode.target);
    const TargetProfile &profile = *target_profile(mode.target);
    for (const bool load : {true, false}) {
      SCOPED_TRACE(load);
      const std::filesystem::path fixture = test::target_fixture_path(
          mode, load ? "width-flat-load-helperordered" : "width-flat-store-helperordered");
      if (fixture.empty()) {
        GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
      }
      InputError error;
      const std::vector<uint8_t> ordered = test::read_fixture(fixture);
      ASSERT_FALSE(ordered.empty());
      const FailureOr<PreparedArtifact> accepted =
          prepare(ordered, profile, "lds_producer_consumer", error);
      ASSERT_TRUE(accepted.succeeded()) << error.message;
      const Manifest &manifest = accepted.value().manifest;
      ASSERT_EQ(manifest.barriers.size(), 1u);
      ASSERT_EQ(manifest.sites.size(), 2u);
      EXPECT_LT(manifest.sites.front().original_offset, manifest.barriers.front().original_wait);
      EXPECT_LT(manifest.barriers.front().original_wait, manifest.sites.back().original_offset);
      EXPECT_EQ(load ? manifest.sites.back().assumption : manifest.sites.front().assumption,
                load ? FlatAssumption::HelperLoadAt : FlatAssumption::HelperStoreAt);

      const std::vector<uint8_t> crossed = test::read_fixture(
          test::target_fixture_path(mode, load ? "width-flat-load-helper-barrier-after-call"
                                               : "width-flat-store-helper-barrier-before-call"));
      ASSERT_FALSE(crossed.empty());
      EXPECT_TRUE(prepare(crossed, profile, "lds_producer_consumer", error).failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedFlow) << error.message;
      EXPECT_EQ(error.message,
                "observed LDS accesses and barrier completions must follow source PC order");
    }
  }
}

TEST(ConSanInput, CallerBarrierRequiresDrainingFlatStoreInLocalHelper) {
  for (const test::TargetMode mode : {test::TargetMode{"gfx950", 64}, {"gfx1250", 32}}) {
    SCOPED_TRACE(mode.target);
    const TargetProfile &profile = *target_profile(mode.target);
    const std::filesystem::path fixture =
        test::target_fixture_path(mode, "width-flat-store-helperordered");
    if (fixture.empty()) {
      GTEST_SKIP() << "AMD assembler/linker fixtures unavailable";
    }
    std::vector<uint8_t> image = test::read_fixture(fixture);
    ASSERT_FALSE(image.empty());

    InputError error;
    const FailureOr<InputProgram> input =
        build_input_program(image, profile, "lds_producer_consumer", error);
    ASSERT_TRUE(input.succeeded()) << error.message;
    ASSERT_EQ(input.value().barriers.size(), 1u);
    const BarrierFacts &barrier = input.value().barriers.front();
    ASSERT_EQ(barrier.drain_proof, BarrierDrainProof::AdjacentZeroWait);
    const FailureOr<uint32_t> nop = build_s_nop(0, profile.arch);
    ASSERT_TRUE(nop.succeeded());
    ASSERT_TRUE(wire::write_u32(image, input.value().text_file_offset + barrier.original_drain,
                                nop.value()));

    for (const FlatPolicy policy : {FlatPolicy::Likely, FlatPolicy::Strict}) {
      EXPECT_TRUE(
          build_input_program(image, profile, "lds_producer_consumer", error, {}, policy).failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization) << error.message;
      EXPECT_EQ(error.text_offset, barrier.original_signal);
    }
  }
}

TEST(ConSanInput, AtomicAddRequiresQualifiedLdsFormAndAllocatedOperands) {
  const auto decoder = Decoder::create(IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  const auto check = [&](uint16_t opcode, cdna4::DsBuilderFields fields, InputErrorCode expected) {
    const DecodeResult decoded = decoder->decode_window(cdna4::build_ds(opcode, fields));
    ASSERT_TRUE(decoded.succeeded());
    std::vector<NativeLdsAccess> sites;
    InputError error;
    EXPECT_TRUE(classify_lds_race_instruction(*decoded.value(), IsaFamily::Cdna4, 8, sites, error)
                    .failed());
    EXPECT_EQ(error.code, expected);
    EXPECT_TRUE(sites.empty());
  };
  check(cdna4::kDsAddU32Ds, {.gds = 1, .addr = 3, .data0 = 7},
        InputErrorCode::UnsupportedSynchronization);
  check(cdna4::kDsAddRtnU32Ds, {.addr = 3, .data0 = 7, .vdst = 2},
        InputErrorCode::UnsupportedSynchronization);
  check(cdna4::kDsAddU32Ds, {.acc = 1, .addr = 3, .data0 = 7}, InputErrorCode::UnsupportedAccess);
  check(cdna4::kDsAddU32Ds, {.addr = 3, .data0 = 8}, InputErrorCode::UnsupportedAccess);
  check(cdna4::kDsAddU64Ds, {.addr = 3, .data0 = 7}, InputErrorCode::UnsupportedAccess);
  check(cdna4::kDsCmpstRtnB32Ds, {.addr = 3, .data0 = 7, .data1 = 8, .vdst = 3},
        InputErrorCode::UnsupportedAccess);
  check(cdna4::kDsCmpstRtnB32Ds, {.addr = 3, .data0 = 7, .data1 = 2, .vdst = 8},
        InputErrorCode::UnsupportedAccess);
}

TEST(ConSanInput, Gfx1100UsesConcreteModelOnlyDecoder) {
  const IsaTargetRegistry &registry = default_isa_target_registry();
  ASSERT_TRUE(registry.ok()) << registry.error();
  const IsaTargetDescriptor *provider = registry.find(ROCJITSU_CODE_TARGET_GFX1100);
  ASSERT_NE(provider, nullptr);
  EXPECT_EQ(provider, registry.find("gfx1100"));
  EXPECT_EQ(provider->family, rocjitsu::IsaFamily::Rdna3);
  EXPECT_FALSE(provider->supports_execution);

  const IsaTargetBinding *binding = registry.find_target(ROCJITSU_CODE_TARGET_GFX1100);
  ASSERT_NE(binding, nullptr);
  EXPECT_EQ(binding, registry.find_target_by_code_object_id("gfx1100"));
  EXPECT_EQ(binding, registry.find_target_by_elf_machine(EF_AMDGPU_MACH_AMDGCN_GFX1100));
  EXPECT_EQ(binding->gfx_target_version, 110000u);
  EXPECT_FALSE(binding->capabilities.execution_implemented);

  std::unique_ptr<Decoder> decoder = Decoder::create(registry, ROCJITSU_CODE_TARGET_GFX1100);
  ASSERT_NE(decoder, nullptr);
  constexpr std::array<uint32_t, 1> kNop = {0xbf800000u};
  const DecodeResult decoded = decoder->decode_window(kNop);
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value()->mnemonic(), "s_nop");
  EXPECT_EQ(decoded.value()->execute, nullptr);
}

// An object with no code has nothing to instrument, which the refusal names apart from an invalid
// image.
TEST(ConSanInput, RefusesAnObjectWithNoCodeAsNothingToRewrite) {
  for (const bool empty_text : {true, false}) {
    SCOPED_TRACE(empty_text ? "empty .text" : "no .text");
    const std::vector<uint8_t> image =
        test_support::make_data_only_code_object(kTarget.elf_machine, empty_text);
    InputError error;
    EXPECT_TRUE(build_input_program(image, kTarget, "target", error).failed());
    EXPECT_EQ(error.code, InputErrorCode::NothingToRewrite);
    EXPECT_EQ(error.message, elf_assumption_message(ElfAssumption::ContainsCode));
    InputError prepared;
    EXPECT_TRUE(prepare_image_best_effort(image, kTarget, {}, prepared).failed());
    EXPECT_EQ(prepared.code, InputErrorCode::NothingToRewrite);
    EXPECT_EQ(prepared.message, elf_assumption_message(ElfAssumption::ContainsCode));
  }
}

TEST(ConSanInput, Gfx1100RequiresConcreteIdentityBeforeImageValidation) {
  const TargetProfile *profile = target_profile("gfx1100");
  ASSERT_NE(profile, nullptr);
  EXPECT_EQ(profile->public_id, ROCJITSU_CODE_TARGET_GFX1100);

  // An empty image distinguishes target admission from later ELF validation.
  InputError error;
  EXPECT_TRUE(build_input_program({}, *profile, "kernel", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::InvalidImage);

  TargetProfile selected = *profile;
  selected.public_id = ROCJITSU_CODE_TARGET_INVALID;
  EXPECT_TRUE(build_input_program({}, selected, "kernel", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedTarget);
}

TEST(ConSanInput, TruncatedImageAndWrongSelectedTargetHaveDistinctErrors) {
  InputError error;
  EXPECT_TRUE(build_input_program({}, kTarget, "kernel", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::InvalidImage);
  EXPECT_TRUE(build_input_program({},
                                  TargetProfile{.id = 1150,
                                                .name = "gfx1150",
                                                .arch = rocjitsu::IsaFamily::Invalid,
                                                .public_id = ROCJITSU_CODE_TARGET_INVALID,
                                                .elf_machine = 0,
                                                .default_wave_size = 0,
                                                .wave64 = false},
                                  "kernel", error)
                  .failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedTarget);
}

TEST(ConSanInput, MissingEntryAndAdditionalKernelHaveDistinctDiagnostics) {
  std::vector<uint8_t> image = rocjitsu::test::make_gfx950_two_kernel_elf({0xbf810000u}, 0);
  image[EI_DATA] = ELFDATA2LSB;
  image[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V5;
  const TargetProfile &target = *target_profile("gfx950");
  InputError error;
  EXPECT_TRUE(build_input_program(image, target, "missing_kernel", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedEntry);
  EXPECT_EQ(error.message, "requested kernel entry 'missing_kernel' was not found");
  EXPECT_TRUE(build_input_program(image, target, "test_kernel0", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedEntry);
  EXPECT_EQ(error.message, "ConSan requires a single-kernel code object; found 2 kernels");
}

// Admission refuses an image that breaks an ELF layout assumption before any analysis. Here a
// second allocated section is marked executable (ElfAssumption::OneExecutableText).
TEST(ConSanInput, RejectsAnImageWithASecondExecutableSection) {
  const test::TargetMode mode{.target = "gfx950", .wave_size = 64};
  const TargetProfile &target = *target_profile(mode.target);
  std::vector<uint8_t> image = test::read_fixture(test::target_fixture_path(mode, "group-1"));
  ASSERT_FALSE(image.empty());
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  bool marked = false;
  for (size_t index = 1; index < header.e_shnum && !marked; ++index) {
    const uint64_t offset = header.e_shoff + index * sizeof(Elf64_Shdr);
    Elf64_Shdr section{};
    std::memcpy(&section, image.data() + offset, sizeof(section));
    if (section.sh_type == SHT_PROGBITS && section.sh_size != 0 &&
        (section.sh_flags & (SHF_ALLOC | SHF_EXECINSTR)) == SHF_ALLOC) {
      section.sh_flags |= SHF_EXECINSTR;
      std::memcpy(image.data() + offset, &section, sizeof(section));
      marked = true;
    }
  }
  ASSERT_TRUE(marked);
  InputError error;
  EXPECT_TRUE(build_image_entry_program(image, target, "lds_producer_consumer", error, {},
                                        FlatPolicy::Likely, ScopeKind::ExecutionTrace)
                  .failed());
  EXPECT_EQ(error.code, InputErrorCode::InvalidImage);
  EXPECT_EQ(error.message, elf_assumption_message(ElfAssumption::OneExecutableText));
}

TEST(ConSanInputTrace, RejectsVgprOnlyMfmaAndSmfmacWithoutProvenSpacing) {
  for (const test::TargetMode mode : {test::TargetMode{.target = "gfx942", .wave_size = 64},
                                      test::TargetMode{.target = "gfx950", .wave_size = 64}}) {
    SCOPED_TRACE(mode.target);
    const TargetProfile &target = *target_profile(mode.target);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, "group-1"));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<InputProgram> control =
        build_image_entry_program(original, target, "lds_producer_consumer", error, {},
                                  FlatPolicy::Likely, ScopeKind::ExecutionTrace);
    ASSERT_TRUE(control.succeeded()) << error.message;
    ASSERT_EQ(kernel_descriptor_user_sgpr_count(target.arch, control.value().kernel.descriptor),
              15u);
    ASSERT_NE(RJ_AMDHSA_BITS_GET(control.value().kernel.descriptor.compute_pgm_rsrc2,
                                 amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X),
              0u);
    const uint16_t sparse_opcode = target.arch == IsaFamily::Cdna3
                                       ? cdna4::kVSmfmacF3216x16x32F16Vop3pMfma
                                       : cdna4::kVSmfmacF3216x16x64Bf16Vop3pMfma;
    for (const uint16_t opcode : {cdna4::kVMfmaF3216x16x16F16Vop3pMfma, sparse_opcode}) {
      SCOPED_TRACE(opcode);
      const std::array<uint32_t, 2> words =
          cdna4::build_vop3p_mfma(opcode, {.vdst = 0, .src0 = 256, .src1 = 256, .src2 = 256});
      const std::unique_ptr<Decoder> decoder =
          Decoder::create(default_isa_target_registry(), target.public_id);
      ASSERT_NE(decoder, nullptr);
      const DecodeResult decoded = decoder->decode_window(words);
      ASSERT_TRUE(decoded.succeeded());
      ASSERT_TRUE(decoded.value()->is_mfma());
      for (int index = 0; index < decoded.value()->num_src_operands(); ++index) {
        const std::optional<RegisterRef> reg =
            decoded.value()->src_operand(index)->to_register_ref();
        if (reg) {
          ASSERT_NE(reg->cls, RegClass::ACC_VGPR);
          if (reg->cls == RegClass::VGPR) {
            ASSERT_LE(reg->index + reg->width, control.value().original_vgprs);
          }
        }
      }
      for (int index = 0; index < decoded.value()->num_dst_operands(); ++index) {
        const std::optional<RegisterRef> reg =
            decoded.value()->dst_operand(index)->to_register_ref();
        ASSERT_TRUE(reg.has_value());
        ASSERT_EQ(reg->cls, RegClass::VGPR);
        ASSERT_LE(reg->index + reg->width, control.value().original_vgprs);
      }
      std::vector<uint8_t> image = original;
      const size_t entry =
          control.value().text_file_offset + control.value().kernel.entry_text_offset;
      const std::array<uint32_t, 3> body = {words[0], words[1], 0xbf810000u};
      ASSERT_LE(entry + sizeof(body), image.size());
      std::memcpy(image.data() + entry, body.data(), sizeof(body));
      EXPECT_TRUE(build_image_entry_program(image, target, "lds_producer_consumer", error, {},
                                            FlatPolicy::Likely, ScopeKind::ExecutionTrace)
                      .failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedInstruction) << error.message;
      EXPECT_EQ(error.text_offset, control.value().kernel.entry_text_offset);
      EXPECT_EQ(error.message, "execution tracing requires proven MFMA/SMFMAC register spacing");
      const std::array<std::string_view, 1> entries = {"lds_producer_consumer"};
      const FailureOr<PreparationResult> preparation = prepare_image_best_effort(
          image, target, entries, error, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
      ASSERT_TRUE(preparation.succeeded()) << error.message;
      ASSERT_EQ(preparation.value().entries.size(), 1u);
      EXPECT_FALSE(preparation.value().entries.front().instrumented);
      EXPECT_EQ(preparation.value().entries.front().reason.code,
                InputErrorCode::UnsupportedInstruction);
      EXPECT_FALSE(preparation.value().artifact);
    }
  }
}

#ifdef CONSAN_MULTI_ENTRY_FIXTURE
TEST(ConSanInputImage, QualifiesDistinctEntriesWithoutExtractingTheirImage) {
  std::ifstream file(CONSAN_MULTI_ENTRY_FIXTURE, std::ios::binary);
  const std::vector<uint8_t> image = {std::istreambuf_iterator<char>(file),
                                      std::istreambuf_iterator<char>()};
  ASSERT_FALSE(image.empty());
  const TargetProfile &target = *target_profile("gfx1250");
  InputError error;
  const FailureOr<InputProgram> first = build_image_entry_program(image, target, "mk_a", error);
  ASSERT_TRUE(first.succeeded()) << error.message;
  const FailureOr<InputProgram> second = build_image_entry_program(image, target, "mk_b", error);
  ASSERT_TRUE(second.succeeded()) << error.message;
  EXPECT_EQ(first.value().image, image);
  EXPECT_EQ(second.value().image, image);
  EXPECT_NE(first.value().kernel.descriptor_file_offset,
            second.value().kernel.descriptor_file_offset);
  EXPECT_EQ(first.value().original_sgprs, 16u);
  EXPECT_EQ(second.value().original_sgprs, 32u);
  EXPECT_EQ(first.value().kernel.descriptor.kernarg_size, 16u);
  EXPECT_EQ(second.value().kernel.descriptor.kernarg_size, 32u);
  EXPECT_EQ(first.value().accesses.size(), 2u);
  EXPECT_EQ(second.value().accesses.size(), 2u);
  EXPECT_NE(first.value().accesses[0].original_offset, second.value().accesses[0].original_offset);
}

TEST(ConSanInputImage, SelectingOneEntryDoesNotAdmitALocalHelperInAMultiKernelImage) {
  std::ifstream file(CONSAN_MULTI_ENTRY_LOCAL_HELPER_FIXTURE, std::ios::binary);
  const std::vector<uint8_t> image = {std::istreambuf_iterator<char>(file),
                                      std::istreambuf_iterator<char>()};
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 1> entries = {"mk_a"};
  InputError error;
  ASSERT_FALSE(image.empty());
  EXPECT_TRUE(prepare_image(image, target, entries, error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedFlow) << error.message;
  EXPECT_EQ(error.message, "LDS helper calls require a single-kernel code object");
}

TEST(ConSanInputImage, SelectedFlowCannotEnterASiblingKernel) {
  std::ifstream file(CONSAN_MULTI_ENTRY_FIXTURE, std::ios::binary);
  std::vector<uint8_t> image = {std::istreambuf_iterator<char>(file),
                                std::istreambuf_iterator<char>()};
  const TargetProfile &target = *target_profile("gfx1250");
  InputError error;
  const FailureOr<InputProgram> first = build_image_entry_program(image, target, "mk_a", error);
  const FailureOr<InputProgram> second = build_image_entry_program(image, target, "mk_b", error);
  ASSERT_TRUE(first.succeeded());
  ASSERT_TRUE(second.succeeded());
  const int16_t displacement = static_cast<int16_t>(
      (second.value().kernel.entry_text_offset - first.value().kernel.entry_text_offset - 4) / 4);
  const util::FailureOr<uint32_t> branch = build_s_branch(displacement, IsaFamily::Cdna5);
  ASSERT_TRUE(branch.succeeded());
  const uint32_t word = branch.value();
  std::memcpy(image.data() + first.value().text_file_offset +
                  first.value().kernel.entry_text_offset,
              &word, sizeof(word));
  EXPECT_TRUE(build_image_entry_program(image, target, "mk_a", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedFlow);
  EXPECT_EQ(error.message, "selected control flow enters another kernel");
}
#endif

class ConSanInputFixture : public ::testing::Test {
protected:
  void SetUp() override {
#ifndef CONSAN_FIXTURE_DIR
    GTEST_SKIP() << "gfx1100 assembler/linker fixtures unavailable";
#else
    image_ = load("race");
    ASSERT_FALSE(image_.empty());
    const FailureOr<InputProgram> baseline = inspect(image_);
    ASSERT_TRUE(baseline.succeeded()) << error_.message;
    descriptor_offset_ = baseline.value().kernel.descriptor_file_offset;
    text_offset_ = baseline.value().text_file_offset;
#endif
  }

  static std::vector<uint8_t> load(std::string_view name) {
#ifdef CONSAN_FIXTURE_DIR
    std::ifstream file(std::string(CONSAN_FIXTURE_DIR) + "/" + std::string(name) + ".hsaco",
                       std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
#else
    (void)name;
    return {};
#endif
  }

  FailureOr<InputProgram> inspect(std::span<const uint8_t> bytes,
                                  std::string_view entry = "lds_producer_consumer") {
    return build_input_program(bytes, kTarget, entry, error_);
  }

  void expect_value_operand(const InputProgram &program, const NativeLdsAccess &access,
                            uint16_t expected) {
    std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3);
    ASSERT_NE(decoder, nullptr);
    std::array<uint32_t, 2> words{};
    ASSERT_LE(program.text_file_offset + access.original_offset + sizeof(words),
              program.image.size());
    std::memcpy(words.data(),
                program.image.data() + program.text_file_offset + access.original_offset,
                sizeof(words));
    const DecodeResult decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_EQ(decoded.value()->size(), 8u);
    const Operand *operand = access.kind == AccessKind::Read ? decoded.value()->dst_operand(0)
                                                             : decoded.value()->src_operand(1);
    const std::optional<RegisterRef> reg = operand->decoded_vgpr();
    ASSERT_TRUE(reg.has_value());
    EXPECT_EQ(reg->index, expected);
  }

  template <typename Mutate> void mutate_descriptor(Mutate mutate) {
    rocjitsu::amdhsa::kernel_descriptor_t descriptor;
    ASSERT_LE(descriptor_offset_ + sizeof(descriptor), image_.size());
    std::memcpy(&descriptor, image_.data() + descriptor_offset_, sizeof(descriptor));
    mutate(descriptor);
    std::memcpy(image_.data() + descriptor_offset_, &descriptor, sizeof(descriptor));
  }

  void put_word(size_t file_offset, uint32_t word) {
    ASSERT_LE(file_offset + sizeof(word), image_.size());
    std::memcpy(image_.data() + file_offset, &word, sizeof(word));
  }

  void make_instruction_detour(uint64_t anchor, bool returns_to_anchor,
                               std::vector<uint8_t> &image) {
    const AmdGpuCodeObject source(image_.data(), image_.size());
    const Section &text = *source.text_sections().front();
    const std::span<const uint32_t> source_words(reinterpret_cast<const uint32_t *>(text.data()),
                                                 text.size() / sizeof(uint32_t));
    std::unique_ptr<Decoder> decoder =
        Decoder::create(default_isa_target_registry(), kTarget.public_id);
    ASSERT_NE(decoder, nullptr);
    ASSERT_LT(anchor / 4, source_words.size());
    const DecodeResult first = decoder->decode_window(source_words.subspan(anchor / 4), anchor);
    ASSERT_TRUE(first.succeeded());
    ASSERT_FALSE(first.value()->branch_offset_bytes());
    ASSERT_EQ(first.value()->flags() & (INDIRECT_BRANCH | INDIRECT_CALL | PROGRAM_TERMINATOR), 0u);
    const uint32_t first_size = first.value()->size();
    ASSERT_GE(first_size, 4u);
    ASSERT_LT(anchor + first_size, text.size());
    const uint64_t cave = text.size();
    const std::optional<int16_t> forward = compute_sopp_branch_simm16(anchor, cave);
    const uint64_t continuation = returns_to_anchor ? anchor : anchor + first_size;
    const std::optional<int16_t> backward =
        compute_sopp_branch_simm16(cave + first_size, continuation);
    ASSERT_TRUE(forward);
    ASSERT_TRUE(backward);
    std::vector<uint8_t> patched(text.data(), text.data() + text.size());
    patched.insert(patched.end(), text.data() + anchor, text.data() + anchor + first_size);
    const util::FailureOr<uint32_t> maybe_return_branch = build_s_branch(*backward, kTarget.arch);
    ASSERT_TRUE(maybe_return_branch.succeeded());
    const uint32_t return_branch = maybe_return_branch.value();
    const uint8_t *return_bytes = reinterpret_cast<const uint8_t *>(&return_branch);
    patched.insert(patched.end(), return_bytes, return_bytes + sizeof(return_branch));
    const util::FailureOr<uint32_t> maybe_anchor_branch = build_s_branch(*forward, kTarget.arch);
    ASSERT_TRUE(maybe_anchor_branch.succeeded());
    const uint32_t anchor_branch = maybe_anchor_branch.value();
    std::memcpy(patched.data() + anchor, &anchor_branch, sizeof(anchor_branch));
    const util::FailureOr<uint32_t> maybe_nop = build_s_nop(0, kTarget.arch);
    ASSERT_TRUE(maybe_nop.succeeded());
    const uint32_t nop = maybe_nop.value();
    for (uint32_t offset = sizeof(uint32_t); offset < first_size; offset += sizeof(uint32_t)) {
      std::memcpy(patched.data() + anchor + offset, &nop, sizeof(nop));
    }
    CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(source);
    ASSERT_TRUE(patcher.replace_text(patched));
    image = std::move(patcher).emit();
  }

  void make_entry_detour(bool returns_to_entry, std::vector<uint8_t> &image) {
    const FailureOr<InputProgram> pristine = inspect(image_);
    ASSERT_TRUE(pristine.succeeded()) << error_.message;
    make_instruction_detour(pristine.value().kernel.entry_text_offset, returns_to_entry, image);
  }

  InputError error_;
  std::vector<uint8_t> image_;
  size_t descriptor_offset_ = 0;
  size_t text_offset_ = 0;
};

TEST_F(ConSanInputFixture, DecoderFindsTheTwoPhysicalSitesAndRuntimeOperands) {
  const FailureOr<InputProgram> program = inspect(image_);
  ASSERT_TRUE(program.succeeded()) << error_.message;
  ASSERT_EQ(program.value().accesses.size(), 2u);
  const NativeLdsAccess &write = program.value().accesses[0];
  const NativeLdsAccess &read = program.value().accesses[1];
  EXPECT_EQ(write.site, 0u);
  EXPECT_EQ(read.site, 1u);
  EXPECT_LT(write.original_offset, read.original_offset);
  EXPECT_EQ(write.kind, AccessKind::Write);
  EXPECT_EQ(read.kind, AccessKind::Read);
  EXPECT_EQ(write.address_vgpr, 1u);
  expect_value_operand(program.value(), write, 2);
  EXPECT_EQ(read.address_vgpr, 1u);
  expect_value_operand(program.value(), read, 3);
  EXPECT_EQ(write.immediate_bytes, 0u);
  EXPECT_EQ(program.value().identity.sha256, digest(image_));
  EXPECT_EQ(program.value().original_vgprs, 8u);
  EXPECT_EQ(program.value().image, image_);
}

TEST_F(ConSanInputFixture, ReplacementMutantReceivesFreshInputAnalysis) {
  const std::vector<uint8_t> pristine_image = image_;
  std::vector<uint8_t> mutant;
  Digest pristine_digest = {};
  NativeLdsAccess original_read = {};
  uint32_t pristine_sgprs = 0;
  uint32_t pristine_vgprs = 0;
  uint64_t pristine_entry = 0;
  {
    const FailureOr<InputProgram> original =
        build_input_program(pristine_image, kTarget, "lds_producer_consumer", error_);
    ASSERT_TRUE(original.succeeded()) << error_.message;
    ASSERT_EQ(original.value().accesses.size(), 2u);
    const NativeLdsAccess &write = original.value().accesses[0];
    original_read = original.value().accesses[1];
    ASSERT_EQ(write.kind, AccessKind::Write);
    ASSERT_EQ(original_read.kind, AccessKind::Read);
    pristine_digest = original.value().identity.sha256;
    pristine_sgprs = original.value().original_sgprs;
    pristine_vgprs = original.value().original_vgprs;
    pristine_entry = original.value().kernel.entry_text_offset;

    const AmdGpuCodeObject source(original.value().image.data(), original.value().image.size());
    ASSERT_TRUE(source.is_valid());
    const uint64_t write_file_offset = original.value().text_file_offset + write.original_offset;
    std::array<uint32_t, 2> words = {};
    ASSERT_LE(write_file_offset + sizeof(words), original.value().image.size());
    std::memcpy(words.data(), original.value().image.data() + write_file_offset, sizeof(words));
    std::unique_ptr<Decoder> decoder =
        Decoder::create(default_isa_target_registry(), kTarget.public_id);
    ASSERT_NE(decoder, nullptr);
    const DecodeResult decoded = decoder->decode_window(words, write.original_offset);
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_EQ(decoded.value()->size(), 8u);

    const util::FailureOr<uint32_t> maybe_nop = build_s_nop(0, kTarget.arch);
    ASSERT_TRUE(maybe_nop.succeeded());
    const uint32_t nop = maybe_nop.value();
    const std::array<uint32_t, 2> nops = {nop, nop};
    InstructionReplacement replacement = {.expected_bytes = std::vector<uint8_t>(sizeof(words)),
                                          .replacement_bytes = std::vector<uint8_t>(sizeof(nops))};
    std::memcpy(replacement.expected_bytes.data(), words.data(), sizeof(words));
    std::memcpy(replacement.replacement_bytes.data(), nops.data(), sizeof(nops));
    Instrumentor instrumentor(source, kTarget.arch);
    instrumentor.add_point({.anchor_offset = write.original_offset,
                            .kind = InstrumentationKind::ReplaceWithInst,
                            .probe_symbol = {},
                            .probe_args = {},
                            .replacement = std::move(replacement)});
    InstrumentedCodeObjectDebug result = instrumentor.patch_with_debug_summaries();
    ASSERT_TRUE(result.errors.empty()) << result.errors.front();
    ASSERT_EQ(result.sites.size(), 1u);
    ASSERT_EQ(result.patches.size(), 1u);
    const InstrumentedSite &site = result.sites.front();
    EXPECT_EQ(site.kind, InstrumentationKind::ReplaceWithInst);
    EXPECT_EQ(site.original_offset, write.original_offset);
    EXPECT_EQ(site.original_size, 8u);
    EXPECT_EQ(site.guest_size, sizeof(nops));
    EXPECT_EQ(site.instrumentation_size, 0u);
    const AmdGpuCodeObject emitted(result.elf_bytes.data(), result.elf_bytes.size());
    ASSERT_TRUE(emitted.is_valid());
    EXPECT_EQ(emitted.target_id(), source.target_id());
    const Section &source_text = *source.text_sections().front();
    const Section &emitted_text = *emitted.text_sections().front();
    ASSERT_GT(emitted_text.size(), source_text.size());
    const std::span<const uint32_t> emitted_words(
        reinterpret_cast<const uint32_t *>(emitted_text.data()), emitted_text.size() / 4);
    const DecodeResult forward = decoder->decode_window(
        emitted_words.subspan(write.original_offset / 4), write.original_offset);
    ASSERT_TRUE(forward.succeeded());
    ASSERT_EQ(forward.value()->mnemonic(), "s_branch");
    ASSERT_TRUE(forward.value()->branch_offset_bytes());
    const int64_t destination = static_cast<int64_t>(write.original_offset) +
                                forward.value()->size() + *forward.value()->branch_offset_bytes();
    ASSERT_GE(destination, 0);
    const uint64_t replacement_offset = static_cast<uint64_t>(destination);
    ASSERT_GE(replacement_offset, source_text.size());
    ASSERT_LE(replacement_offset + sizeof(nops) + 4, emitted_text.size());
    EXPECT_EQ(site.guest_offset, replacement_offset);
    EXPECT_EQ(site.instrumentation_offset, replacement_offset);
    EXPECT_EQ(result.patches.front().trampoline_offset, replacement_offset);
    EXPECT_EQ(emitted_words[write.original_offset / 4 + 1], nop);
    EXPECT_EQ(std::memcmp(emitted_text.data() + replacement_offset, nops.data(), sizeof(nops)), 0);
    for (size_t index = 0; index < nops.size(); ++index) {
      const uint64_t offset = replacement_offset + index * sizeof(uint32_t);
      const DecodeResult replaced =
          decoder->decode_window(emitted_words.subspan(offset / 4), offset);
      ASSERT_TRUE(replaced.succeeded());
      EXPECT_EQ(replaced.value()->mnemonic(), "s_nop");
      EXPECT_EQ(replaced.value()->size(), 4u);
    }
    const uint64_t return_offset = replacement_offset + sizeof(nops);
    const DecodeResult returned =
        decoder->decode_window(emitted_words.subspan(return_offset / 4), return_offset);
    ASSERT_TRUE(returned.succeeded());
    ASSERT_EQ(returned.value()->mnemonic(), "s_branch");
    ASSERT_TRUE(returned.value()->branch_offset_bytes());
    EXPECT_EQ(static_cast<int64_t>(return_offset) + returned.value()->size() +
                  *returned.value()->branch_offset_bytes(),
              static_cast<int64_t>(write.original_offset + sizeof(words)));
    EXPECT_EQ(std::memcmp(source_text.data(), emitted_text.data(), write.original_offset), 0);
    const uint64_t unchanged = write.original_offset + sizeof(words);
    EXPECT_EQ(std::memcmp(source_text.data() + unchanged, emitted_text.data() + unchanged,
                          source_text.size() - unchanged),
              0);
    EXPECT_EQ(original.value().image, pristine_image);
    EXPECT_EQ(std::memcmp(source.image_data(), pristine_image.data(), pristine_image.size()), 0);
    mutant = std::move(result.elf_bytes);
  }

  // The original program, decoder, code object, and Instrumentor are gone. ConSan
  // must discover the remaining read from the mutant's bytes and new identity.
  const FailureOr<InputProgram> fresh =
      build_input_program(mutant, kTarget, "lds_producer_consumer", error_);
  ASSERT_TRUE(fresh.succeeded()) << error_.message;
  ASSERT_EQ(fresh.value().accesses.size(), 1u);
  const NativeLdsAccess &remaining = fresh.value().accesses.front();
  EXPECT_EQ(remaining.site, 0u);
  EXPECT_EQ(remaining.kind, AccessKind::Read);
  EXPECT_EQ(remaining.original_offset, original_read.original_offset);
  EXPECT_EQ(remaining.address_vgpr, original_read.address_vgpr);
  EXPECT_EQ(remaining.immediate_bytes, original_read.immediate_bytes);
  expect_value_operand(fresh.value(), remaining, 3);
  EXPECT_NE(fresh.value().identity.sha256, pristine_digest);
  EXPECT_EQ(fresh.value().identity.sha256, digest(mutant));
  EXPECT_GT(fresh.value().identity.bytes, pristine_image.size());
  EXPECT_EQ(fresh.value().image, mutant);
  EXPECT_EQ(fresh.value().original_sgprs, pristine_sgprs);
  EXPECT_EQ(fresh.value().original_vgprs, pristine_vgprs);
  EXPECT_EQ(fresh.value().kernel.entry_text_offset, pristine_entry);
  EXPECT_EQ(image_, pristine_image);
}

TEST_F(ConSanInputFixture, TemporaryProfileAndNameDoNotEscapeInputConstruction) {
  const FailureOr<InputProgram> program = [&] {
    std::string name = "gfx1100";
    TargetProfile local = kTarget;
    local.name = name;
    return build_input_program(image_, TargetProfile(local), "lds_producer_consumer", error_);
  }();
  ASSERT_TRUE(program.succeeded()) << error_.message;
  ASSERT_EQ(program.value().target, &kTarget);
  EXPECT_EQ(program.value().target->name, "gfx1100");
  EXPECT_EQ(program.value().wave_size, 32u);
}

TEST_F(ConSanInputFixture, InconsistentTypedProfilesCannotBypassTargetAdmission) {
  std::array<TargetProfile, 7> invalid;
  invalid.fill(kTarget);
  invalid[0].id = 1150;
  invalid[1].name = "gfx1201";
  invalid[2].arch = rocjitsu::IsaFamily::Invalid;
  invalid[3].public_id = ROCJITSU_CODE_TARGET_GFX1201;
  invalid[4].elf_machine ^= 1;
  invalid[5].default_wave_size = 0;
  invalid[6].wave64 = false;
  for (const TargetProfile &profile : invalid) {
    EXPECT_TRUE(build_input_program(image_, profile, "lds_producer_consumer", error_).failed());
    EXPECT_EQ(error_.code, InputErrorCode::UnsupportedTarget);
  }
}

TEST_F(ConSanInputFixture, CompanionSitesDoNotDependOnFixtureNamesOrInstructionOffsets) {
  for (const std::string_view name : {"disjoint", "read_read", "alias", "immediate"}) {
    const FailureOr<InputProgram> program = inspect(load(name));
    ASSERT_TRUE(program.succeeded()) << name << ": " << error_.message;
    ASSERT_EQ(program.value().accesses.size(), 2u) << name;
    for (const NativeLdsAccess &access : program.value().accesses) {
      EXPECT_LE(access.original_offset + 8, program.value().text_bytes);
    }
    if (name == "read_read") {
      EXPECT_EQ(program.value().accesses[0].kind, AccessKind::Read);
    }
    if (name == "alias") {
      expect_value_operand(program.value(), program.value().accesses[1],
                           program.value().accesses[1].address_vgpr);
    }
    if (name == "immediate") {
      EXPECT_EQ(program.value().accesses[0].immediate_bytes, 4u);
    }
  }
  const FailureOr<InputProgram> race = inspect(load("race"));
  const FailureOr<InputProgram> disjoint = inspect(load("disjoint"));
  ASSERT_TRUE(race.succeeded());
  ASSERT_TRUE(disjoint.succeeded());
  EXPECT_NE(race.value().accesses[0].original_offset, disjoint.value().accesses[0].original_offset);
}

TEST_F(ConSanInputFixture, CollisionAndSingleLaneShareOnePhysicalStoreSite) {
  for (const std::string_view name : {"collision", "single_lane"}) {
    const FailureOr<InputProgram> program = inspect(load(name));
    ASSERT_TRUE(program.succeeded()) << error_.message;
    ASSERT_EQ(program.value().accesses.size(), 1u);
    EXPECT_EQ(program.value().accesses[0].kind, AccessKind::Write);
  }
}

TEST_F(ConSanInputFixture, BarrierAndExcludedAccessCannotBecomeNoSyncFacts) {
  EXPECT_TRUE(inspect(load("barrier")).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedSynchronization);
  EXPECT_TRUE(error_.text_offset.has_value());
  const FailureOr<InputProgram> ordinary = inspect(image_);
  ASSERT_TRUE(ordinary.succeeded());
  ASSERT_FALSE(ordinary.value().accesses.empty());
  const size_t offset = text_offset_ + ordinary.value().accesses.front().original_offset;
  const std::array<uint32_t, 2> gds = rdna3::build_ds(rdna3::kDsStoreB32Ds, {.gds = 1});
  ASSERT_LE(offset + sizeof(gds), image_.size());
  std::memcpy(image_.data() + offset, gds.data(), sizeof(gds));
  EXPECT_TRUE(inspect(image_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedAccess);
  EXPECT_TRUE(error_.text_offset.has_value());
}

TEST_F(ConSanInputFixture, GenericContextBootstrapUsesOwnedRegistersAndWrapperOffsets) {
  const FailureOr<InputProgram> program = inspect(image_);
  ASSERT_TRUE(program.succeeded()) << error_.message;
  const std::optional<DbiEntryProloguePlan> planned = test::bootstrap_plan(program.value());
  ASSERT_TRUE(planned);
  const DbiEntryProloguePlan &plan = *planned;
  EXPECT_GE(plan.storage.persistent_base, 16u);
  EXPECT_EQ(plan.storage.entry_temp_base, plan.storage.persistent_base + 2);
  EXPECT_EQ(plan.prologue.payload_byte_offset, 24u);
  EXPECT_EQ(plan.prologue.original_kernarg_pointer_offset, 16u);
  std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3);
  ASSERT_NE(decoder, nullptr);
  std::vector<std::string_view> names;
  for (size_t offset = 0; offset < plan.prologue.words.size();) {
    DecodeResult decoded = decoder->decode_window(std::span(plan.prologue.words).subspan(offset));
    ASSERT_TRUE(decoded.succeeded());
    names.push_back(decoded.value()->mnemonic());
    offset += decoded.value()->size() / 4;
  }
  EXPECT_EQ(names, (std::vector<std::string_view>{"s_load_b64", "s_load_b64", "s_waitcnt",
                                                  "s_mov_b32", "s_mov_b32"}));
}

TEST_F(ConSanInputFixture, WrongEntryTargetAbiAndEndianAreRejected) {
  EXPECT_TRUE(inspect(image_, "not_the_selected_entry").failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
  image_[EI_ABIVERSION] = 0xff;
  EXPECT_TRUE(inspect(image_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedTarget);
  image_[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V5;
  image_[EI_DATA] = 2;
  EXPECT_TRUE(inspect(image_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::InvalidImage);
}

TEST_F(ConSanInputFixture, ConcreteV6UsesTheExistingEntryAndMetadataContract) {
  image_[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V6;
  const FailureOr<InputProgram> program = inspect(image_);
  ASSERT_TRUE(program.succeeded()) << error_.message;
  EXPECT_EQ(program.value().code_object_abi, 6u);
}

TEST_F(ConSanInputFixture, LdsValueOperandsRemainBoundedWithoutRetainingTheirIndices) {
  const FailureOr<InputProgram> program = inspect(image_);
  ASSERT_TRUE(program.succeeded()) << error_.message;
  const uint8_t outside = static_cast<uint8_t>(program.value().original_vgprs);
  for (const NativeLdsAccess &access : program.value().accesses) {
    const std::vector<uint8_t> saved = image_;
    const std::array<uint32_t, 2> words =
        access.kind == AccessKind::Read
            ? rdna3::build_ds(rdna3::kDsLoadB32Ds,
                              {.addr = static_cast<uint8_t>(access.address_vgpr), .vdst = outside})
            : rdna3::build_ds(
                  rdna3::kDsStoreB32Ds,
                  {.addr = static_cast<uint8_t>(access.address_vgpr), .data0 = outside});
    std::memcpy(image_.data() + text_offset_ + access.original_offset, words.data(), sizeof(words));
    EXPECT_TRUE(inspect(image_).failed());
    EXPECT_EQ(error_.code, InputErrorCode::UnsupportedAccess);
    EXPECT_EQ(error_.message, "LDS operands exceed allocation");
    EXPECT_EQ(error_.text_offset, access.original_offset);
    image_ = saved;
  }
}

TEST_F(ConSanInputFixture, PrivateFrameAndMissingKernargCannotUseBootstrap) {
  const std::vector<uint8_t> original = image_;
  mutate_descriptor([](auto &descriptor) { descriptor.private_segment_fixed_size = 4; });
  EXPECT_TRUE(inspect(image_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
  image_ = original;
  mutate_descriptor([](auto &descriptor) { descriptor.kernel_code_properties = 0; });
  EXPECT_TRUE(inspect(image_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
}

TEST_F(ConSanInputFixture, AcyclicBackwardEdgeIsAccepted) {
  const std::vector<uint8_t> pristine = image_;
  const FailureOr<InputProgram> original = inspect(image_);
  ASSERT_TRUE(original.succeeded()) << error_.message;
  std::vector<uint8_t> detour;
  make_entry_detour(false, detour);
  ASSERT_FALSE(detour.empty());
  const FailureOr<InputProgram> program = inspect(detour);
  ASSERT_TRUE(program.succeeded()) << error_.message;
  ASSERT_EQ(program.value().accesses.size(), original.value().accesses.size());
  for (size_t index = 0; index < program.value().accesses.size(); ++index) {
    const NativeLdsAccess &actual = program.value().accesses[index];
    const NativeLdsAccess &expected = original.value().accesses[index];
    EXPECT_EQ(actual.original_offset, expected.original_offset);
    EXPECT_EQ(actual.kind, expected.kind);
    EXPECT_EQ(actual.address_vgpr, expected.address_vgpr);
    EXPECT_EQ(actual.immediate_bytes, expected.immediate_bytes);
  }
  EXPECT_EQ(program.value().identity.sha256, digest(detour));
  EXPECT_NE(program.value().identity.sha256, original.value().identity.sha256);
  EXPECT_EQ(image_, pristine);
}

TEST_F(ConSanInputFixture, AcyclicBackwardLdsAccessOrderFailsClosed) {
  const std::vector<uint8_t> pristine = image_;
  const FailureOr<InputProgram> original = inspect(image_);
  ASSERT_TRUE(original.succeeded()) << error_.message;
  ASSERT_EQ(original.value().accesses.size(), 2u);
  const NativeLdsAccess &write = original.value().accesses[0];
  const NativeLdsAccess &read = original.value().accesses[1];
  ASSERT_EQ(write.kind, AccessKind::Write);
  ASSERT_EQ(read.kind, AccessKind::Read);
  ASSERT_LT(write.original_offset, read.original_offset);
  std::vector<uint8_t> detour;
  // Move the write to the cave, then return after its original source extent.
  // This graph is acyclic, but executes the high-PC write before a low-PC read.
  ASSERT_NO_FATAL_FAILURE(make_instruction_detour(write.original_offset, false, detour));
  ASSERT_FALSE(detour.empty());
  const AmdGpuCodeObject output(detour.data(), detour.size());
  ASSERT_TRUE(output.is_valid());
  const Section &text = *output.text_sections().front();
  const uint64_t cave = original.value().text_bytes;
  ASSERT_LE(cave + 12, text.size());
  EXPECT_EQ(std::memcmp(text.data() + cave,
                        pristine.data() + original.value().text_file_offset + write.original_offset,
                        8),
            0);
  EXPECT_TRUE(inspect(detour).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedFlow);
  EXPECT_NE(error_.message.find("LDS access order"), std::string::npos);
  EXPECT_EQ(error_.text_offset, read.original_offset);
  EXPECT_EQ(image_, pristine);
}

TEST_F(ConSanInputFixture, LdsAccessOrderAtAJoinIncludesEveryPredecessor) {
  const std::vector<uint8_t> pristine = image_;
  const FailureOr<InputProgram> original = inspect(image_);
  ASSERT_TRUE(original.succeeded()) << error_.message;
  ASSERT_EQ(original.value().accesses.size(), 2u);
  ASSERT_EQ(original.value().accesses[0].kind, AccessKind::Write);
  ASSERT_EQ(original.value().accesses[1].kind, AccessKind::Read);
  ASSERT_EQ(kTarget.arch, IsaFamily::Rdna3);
  const AmdGpuCodeObject source(image_.data(), image_.size());
  const Section &text = *source.text_sections().front();
  const uint64_t entry = original.value().kernel.entry_text_offset;
  ASSERT_EQ(entry % 4, 0u);
  const util::FailureOr<uint32_t> conditional =
      build_sopp_encoding(kTarget.arch, rdna3::kSCbranchScc1Sopp, 9);
  ASSERT_TRUE(conditional.succeeded());
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kTarget.arch);
  const util::FailureOr<uint32_t> low_branch = build_s_branch(0, kTarget.arch);
  const util::FailureOr<uint32_t> join_branch = build_s_branch(1, kTarget.arch);
  const util::FailureOr<uint32_t> backward_branch = build_s_branch(-7, kTarget.arch);
  const util::FailureOr<uint32_t> terminator = build_s_endpgm(kTarget.arch);
  ASSERT_TRUE(nop.succeeded());
  ASSERT_TRUE(low_branch.succeeded());
  ASSERT_TRUE(join_branch.succeeded());
  ASSERT_TRUE(backward_branch.succeeded());
  ASSERT_TRUE(terminator.succeeded());
  for (const bool high_access : {false, true}) {
    SCOPED_TRACE(high_access);
    // Relative layout: branch at 0 chooses low write at 8 or high arm at 40.
    // Both arms join at read 24. The high arm's backward edge is harmless only
    // when that arm has no LDS access; the low arm's write 8 cannot erase it.
    std::vector<uint32_t> words(std::max(text.size() / 4, entry / 4 + 13), nop.value());
    const size_t first = entry / 4;
    words[first] = conditional.value();
    words[first + 1] = low_branch.value();
    const uint64_t write = original.value().accesses[0].original_offset;
    const uint64_t read = original.value().accesses[1].original_offset;
    ASSERT_LE(write + 8, text.size());
    ASSERT_LE(read + 8, text.size());
    std::memcpy(words.data() + first + 2, text.data() + write, 8);
    words[first + 4] = join_branch.value();
    std::memcpy(words.data() + first + 6, text.data() + read, 8);
    words[first + 8] = terminator.value();
    if (high_access) {
      std::memcpy(words.data() + first + 10, text.data() + write, 8);
    }
    words[first + 12] = backward_branch.value();
    CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(source);
    ASSERT_TRUE(patcher.replace_text(
        {reinterpret_cast<const uint8_t *>(words.data()), words.size() * sizeof(uint32_t)}));
    const std::vector<uint8_t> joined = std::move(patcher).emit();
    const FailureOr<InputProgram> program = inspect(joined);
    if (high_access) {
      EXPECT_TRUE(program.failed());
      EXPECT_EQ(error_.code, InputErrorCode::UnsupportedFlow);
      EXPECT_NE(error_.message.find("LDS access order"), std::string::npos);
      EXPECT_EQ(error_.text_offset, entry + 24);
    } else {
      ASSERT_TRUE(program.succeeded()) << error_.message;
      ASSERT_EQ(program.value().accesses.size(), 2u);
      EXPECT_EQ(program.value().accesses[0].original_offset, entry + 8);
      EXPECT_EQ(program.value().accesses[1].original_offset, entry + 24);
    }
  }
  EXPECT_EQ(image_, pristine);
}

TEST_F(ConSanInputFixture, MutuallyExclusiveArmsReceiveSourceOrderedSiteIds) {
  const std::vector<uint8_t> pristine = image_;
  const FailureOr<InputProgram> original = inspect(image_);
  ASSERT_TRUE(original.succeeded()) << error_.message;
  ASSERT_EQ(original.value().accesses.size(), 2u);
  ASSERT_EQ(original.value().accesses[0].kind, AccessKind::Write);
  ASSERT_EQ(original.value().accesses[1].kind, AccessKind::Read);
  const AmdGpuCodeObject source(image_.data(), image_.size());
  const Section &text = *source.text_sections().front();
  const uint64_t entry = original.value().kernel.entry_text_offset;
  ASSERT_EQ(entry, 0u);
  const util::FailureOr<uint32_t> conditional =
      build_sopp_encoding(kTarget.arch, rdna3::kSCbranchScc1Sopp, 9);
  const util::FailureOr<uint32_t> nop = build_s_nop(0, kTarget.arch);
  const util::FailureOr<uint32_t> terminator = build_s_endpgm(kTarget.arch);
  ASSERT_TRUE(conditional.succeeded());
  ASSERT_TRUE(nop.succeeded());
  ASSERT_TRUE(terminator.succeeded());
  // Taken arm: read at +40, then terminate. Fallthrough: write at +8,
  // then terminate. The topological walk visits the high-PC arm first.
  std::vector<uint32_t> words(std::max(text.size() / 4, size_t{13}), nop.value());
  words[0] = conditional.value();
  for (size_t index = 0; index < 2; ++index) {
    const uint64_t offset = original.value().accesses[index].original_offset;
    ASSERT_LE(offset + 8, text.size());
    std::memcpy(words.data() + (index == 0 ? 2 : 10), text.data() + offset, 8);
  }
  words[4] = terminator.value();
  words[12] = terminator.value();
  CodeObjectPatcher patcher = rocjitsu::test_support::rewritable_patcher(source);
  ASSERT_TRUE(patcher.replace_text(
      {reinterpret_cast<const uint8_t *>(words.data()), words.size() * sizeof(uint32_t)}));
  const std::vector<uint8_t> branched = std::move(patcher).emit();
  const FailureOr<PreparedArtifact> prepared =
      prepare(branched, kTarget, "lds_producer_consumer", error_);
  ASSERT_TRUE(prepared.succeeded()) << error_.message;
  const Manifest &manifest = prepared.value().manifest;
  ASSERT_EQ(manifest.sites.size(), 2u);
  EXPECT_EQ(manifest.sites[0].id, 0u);
  EXPECT_EQ(manifest.sites[0].original_offset, 8u);
  EXPECT_EQ(manifest.sites[0].access, AccessKind::Write);
  EXPECT_EQ(manifest.sites[1].id, 1u);
  EXPECT_EQ(manifest.sites[1].original_offset, 40u);
  EXPECT_EQ(manifest.sites[1].access, AccessKind::Read);
  EXPECT_TRUE(validate_prepared(branched, prepared.value(), error_).succeeded()) << error_.message;
  EXPECT_EQ(image_, pristine);
}

TEST_F(ConSanInputFixture, MultiBlockCycleFailsClosed) {
  const std::vector<uint8_t> pristine = image_;
  std::vector<uint8_t> cycle;
  make_entry_detour(true, cycle);
  ASSERT_FALSE(cycle.empty());
  EXPECT_TRUE(inspect(cycle).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedFlow);
  EXPECT_EQ(image_, pristine);
}

TEST_F(ConSanInputFixture, BackedgeFailsClosed) {
  // Replace the original entry with an unconditional self-loop. No GPU executes
  // this input; it tests the production preparation admission gate.
  constexpr util::FailureOr<uint32_t> branch = build_s_branch(-1, rocjitsu::IsaFamily::Rdna3);
  static_assert(branch.succeeded());
  put_word(text_offset_, branch.value());
  EXPECT_TRUE(inspect(image_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedFlow);
}

TEST_F(ConSanInputFixture, TextImageAndInstructionBudgetsAreEnforced) {
  InputLimits limits;
  limits.image_bytes = image_.size() - 1;
  EXPECT_TRUE(
      build_input_program(image_, kTarget, "lds_producer_consumer", error_, limits).failed());
  EXPECT_EQ(error_.code, InputErrorCode::ResourceLimit);
  limits = {};
  limits.text_bytes = 1;
  EXPECT_TRUE(
      build_input_program(image_, kTarget, "lds_producer_consumer", error_, limits).failed());
  EXPECT_EQ(error_.code, InputErrorCode::ResourceLimit);
  limits = {};
  limits.instructions = 1;
  EXPECT_TRUE(
      build_input_program(image_, kTarget, "lds_producer_consumer", error_, limits).failed());
  EXPECT_EQ(error_.code, InputErrorCode::ResourceLimit);
}

} // namespace
} // namespace rocjitsu::consan
