// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/isa_family.h"
#include "target_fixture.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/amdhsa_metadata.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/consan/encoding.h"
#include "rocjitsu/code/consan/image/artifact.h"
#include "rocjitsu/code/patch/consan/prepare.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"
#include "util/diagnostic.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>

namespace rocjitsu::consan {
namespace {

class ConSanTargetStatic : public ::testing::TestWithParam<test::TargetMode> {};

TEST_P(ConSanTargetStatic, LdsAbsenceProofCoversNativeCodeWithoutReplacingTraceProbes) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  const std::vector<uint8_t> original =
      test::read_fixture(test::target_fixture_path(mode, "native-2"));
  ASSERT_FALSE(original.empty());
  const AmdGpuCodeObject object(original.data(), original.size());
  ASSERT_TRUE(object.is_valid());
  ASSERT_EQ(object.text_sections().size(), 1u);
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(original, text.sectionOffset(), text.size());
  ASSERT_EQ(kernels.size(), 1u);
  // A nonzero allocation does not imply that reachable code accesses LDS.
  ASSERT_GT(kernels.front().descriptor.group_segment_fixed_size, 0u);
  const FailureOr<uint32_t> move = build_s_mov_b32(4, 128, target.arch);
  const FailureOr<uint32_t> end = build_s_endpgm(target.arch);
  ASSERT_TRUE(move.succeeded());
  ASSERT_TRUE(end.succeeded());
  const std::array<uint32_t, 2> body = {move.value(), end.value()};
  const size_t entry_offset = text.sectionOffset() + kernels.front().entry_text_offset;
  ASSERT_LE(entry_offset + sizeof(body), original.size());
  std::vector<uint8_t> image = original;
  std::memcpy(image.data() + entry_offset, body.data(), sizeof(body));
  const std::vector<uint8_t> expected = image;
  const std::array<std::string_view, 1> entries = {"lds_producer_consumer"};
  InputError error;
  const FailureOr<PreparationResult> result =
      prepare_image_best_effort(image, target, entries, error);
  ASSERT_TRUE(result.succeeded()) << error.message;
  EXPECT_EQ(image, expected);
  EXPECT_EQ(result.value().original.sha256, digest(expected));
  EXPECT_EQ(result.value().original.bytes, expected.size());
  EXPECT_EQ(result.value().inventory_entries, 1u);
  EXPECT_FALSE(result.value().artifact);
  ASSERT_EQ(result.value().entries.size(), 1u);
  const EntryPreparation &entry = result.value().entries.front();
  EXPECT_EQ(entry.key, kernels.front().descriptor_file_offset);
  EXPECT_FALSE(entry.instrumented);
  EXPECT_EQ(entry.stage, PreparationStage::Applicability);
  EXPECT_EQ(entry.reason.code, InputErrorCode::None);
  ASSERT_TRUE(entry.no_probes_needed);
  EXPECT_EQ(entry.no_probes_needed->scope, ScopeKind::NativeLdsNoSynchronization);
  EXPECT_EQ(entry.no_probes_needed->instruction_count, 2u);
  EXPECT_EQ(entry.no_probes_needed->code_bytes, sizeof(body));
  const std::string report = render_preparation_report(result.value());
  EXPECT_NE(report.find("\"outcome\":\"native_only\""), std::string::npos);
  EXPECT_NE(report.find("\"inventory_entries\":1,\"not_requested\":0"), std::string::npos);
  EXPECT_NE(report.find("\"requested\":1,\"instrumented\":0,\"no_probes_needed\":1,\"blocked\":0"),
            std::string::npos);
  EXPECT_NE(report.find("\"requested_coverage\":\"complete\""), std::string::npos);

  const FailureOr<PreparationResult> trace = prepare_image_best_effort(
      image, target, entries, error, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(trace.succeeded()) << error.message;
  ASSERT_TRUE(trace.value().artifact);
  ASSERT_EQ(trace.value().entries.size(), 1u);
  EXPECT_TRUE(trace.value().entries.front().instrumented);
  EXPECT_FALSE(trace.value().entries.front().no_probes_needed);
  const Manifest *manifest = selected_manifest(trace.value().artifact->facts, entry.key);
  ASSERT_NE(manifest, nullptr);
  EXPECT_EQ(manifest->boundaries.size(), 2u);
  EXPECT_EQ(image, expected);
}

TEST_P(ConSanTargetStatic, CallableArtifactsPreserveStaticSitesAndPrivateFrameAdmission) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  for (const std::string_view fixture :
       {"race", "disjoint", "read_read", "collision", "single_lane", "alias", "immediate",
        "four_ranges", "exhausted", "empty", "branched", "native-14"}) {
    SCOPED_TRACE(fixture);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, fixture));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<PreparedArtifact> called =
        prepare(original, target, "lds_producer_consumer", error);
    ASSERT_TRUE(called.succeeded()) << error.message;
    const FailureOr<InputProgram> input =
        build_input_program(original, target, "lds_producer_consumer", error);
    ASSERT_TRUE(input.succeeded());
    const std::vector<SiteFacts> &sites = called.value().manifest.sites;
    ASSERT_EQ(sites.size(), input.value().accesses.size());
    for (size_t index = 0; index < sites.size(); ++index) {
      const NativeLdsAccess &access = input.value().accesses[index];
      EXPECT_EQ(sites[index].id, access.site);
      EXPECT_EQ(sites[index].original_offset, access.original_offset);
      EXPECT_EQ(sites[index].access, access.kind);
      EXPECT_EQ(sites[index].first_slot, access.site * kAddressGroupsPerSite);
    }
    AmdGpuCodeObject image(called.value().image.data(), called.value().image.size());
    const Section *text = image.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(called.value().image, text->sectionOffset(), text->size());
    ASSERT_EQ(kernels.size(), 1u);
    std::vector<uint32_t> words(text->size() / sizeof(uint32_t));
    std::memcpy(words.data(), text->data(), text->size());
    std::unique_ptr<Decoder> decoder =
        Decoder::create(default_isa_target_registry(), target.public_id);
    ASSERT_TRUE(decoder);
    size_t calls = 0;
    for (size_t cursor = 0; cursor < words.size();) {
      FailureOr<std::unique_ptr<Instruction>> instruction =
          decoder->decode_window(std::span(words).subspan(cursor), cursor * 4);
      ASSERT_TRUE(instruction.succeeded());
      calls += (instruction.value()->flags() & INDIRECT_CALL) != 0;
      cursor += instruction.value()->size() / sizeof(uint32_t);
    }
    EXPECT_EQ(calls, sites.size() + input.value().exit_offsets.size() + 1);
    EXPECT_EQ(kernels.front().descriptor.private_segment_fixed_size, 0u);
    EXPECT_EQ(kernels.front().descriptor.group_segment_fixed_size,
              input.value().kernel.descriptor.group_segment_fixed_size);
    PreparedArtifact corrupted = called.value();
    corrupted.image[text->sectionOffset() + sites.front().probe_offset] ^= 1;
    corrupted.manifest.prepared.sha256 = digest(corrupted.image);
    EXPECT_TRUE(validate_prepared(original, corrupted, error).failed());
  }
}

TEST_P(ConSanTargetStatic, TraceUsesQualifiedTargetWaveAndOriginalWorkgroupIdentity) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  ASSERT_TRUE(supports_execution_trace(target, mode.wave_size));
  const std::vector<uint8_t> original =
      test::read_fixture(test::target_fixture_path(mode, "group-1"));
  ASSERT_FALSE(original.empty());
  const std::array<std::string_view, 1> entries = {"lds_producer_consumer"};
  InputError error;
  const FailureOr<PreparedImageArtifact> artifact = prepare_image(
      original, target, entries, error, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  ASSERT_EQ(artifact.value().facts.entries.size(), 1u);
  const Manifest &manifest = *artifact.value().facts.entries.front().selected;
  EXPECT_EQ(manifest.target, target.id);
  EXPECT_EQ(manifest.wave_size, mode.wave_size);
  EXPECT_TRUE(manifest.sites.empty());
  EXPECT_EQ(manifest.boundaries.size(), 2u);
  EXPECT_EQ(manifest.entry.workgroup_id_scalar,
            mode.target == std::string_view("gfx1201") || mode.target == std::string_view("gfx1250")
                ? kWorkgroupIdTtmp9Selector
                : 15u);
  EXPECT_TRUE(validate_image_facts(artifact.value().facts).succeeded());
}

TEST_P(ConSanTargetStatic, DualAccessesOwnOneBaseAndTwoStaticElementIndices) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  for (const uint32_t width : {4u, 8u}) {
    for (const std::string_view spacing : {"normal", "stride64"}) {
      const std::string name =
          "width-dual-b" + std::to_string(width * 8) + "-" + std::string(spacing) + "-values";
      SCOPED_TRACE(name);
      const std::vector<uint8_t> original =
          test::read_fixture(test::target_fixture_path(mode, name));
      ASSERT_FALSE(original.empty());
      InputError error;
      const FailureOr<InputProgram> input =
          build_input_program(original, target, "lds_producer_consumer", error);
      ASSERT_TRUE(input.succeeded()) << error.message;
      ASSERT_EQ(input.value().accesses.size(), 2u);
      EXPECT_EQ(input.value().accesses[0].kind, AccessKind::Write);
      EXPECT_EQ(input.value().accesses[1].kind, AccessKind::Read);
      for (const NativeLdsAccess &access : input.value().accesses) {
        EXPECT_EQ(access.width, width);
        EXPECT_EQ(access.immediate_bytes, 0u);
        EXPECT_EQ(access.lds_ranges.shape,
                  spacing == "normal" ? LdsRangeShape::Dual : LdsRangeShape::DualStride64);
        EXPECT_EQ(access.lds_ranges.offset0, 3u);
        EXPECT_EQ(access.lds_ranges.offset1, 5u);
      }
      const FailureOr<PreparedArtifact> artifact =
          prepare(original, target, "lds_producer_consumer", error);
      ASSERT_TRUE(artifact.succeeded()) << error.message;
      ASSERT_EQ(artifact.value().manifest.sites.size(), 2u);
      for (size_t index = 0; index < input.value().accesses.size(); ++index) {
        const SiteFacts &site = artifact.value().manifest.sites[index];
        EXPECT_EQ(site.lds_ranges, input.value().accesses[index].lds_ranges);
        EXPECT_EQ(site.width, width);
        EXPECT_EQ(site.original_offset, input.value().accesses[index].original_offset);
      }
      PreparedArtifact changed = artifact.value();
      ++changed.manifest.sites[0].lds_ranges.offset1;
      EXPECT_TRUE(validate_prepared(original, changed, error).failed());
      EXPECT_EQ(error.message, "prepared bytes/facts do not match the canonical preservation plan");
    }
  }
}

TEST(ConSanNativeWidthsStatic, AdmitGfx1250B64WithExactWidths) {
  const std::vector<uint8_t> original =
      test::read_fixture(test::target_fixture_path({"gfx1250", 32}, "native-9"));
  ASSERT_FALSE(original.empty());
  InputError error;
  const FailureOr<PreparedArtifact> artifact =
      prepare(original, *target_profile("gfx1250"), "lds_producer_consumer", error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  ASSERT_EQ(artifact.value().manifest.sites.size(), 2u);
  EXPECT_EQ(artifact.value().manifest.sites[0].width, 8u);
  EXPECT_EQ(artifact.value().manifest.sites[1].width, 4u);
}

TEST(ConSanNativeWidthsStatic, TransposeMappingsRequireTheDecodedFormAndLegalRegisterTuple) {
  for (const test::TargetMode mode :
       {test::TargetMode{"gfx950", 64}, test::TargetMode{"gfx1250", 32}}) {
    const TargetProfile &target = *target_profile(mode.target);
    const bool cdna4 = mode.wave_size == 64;
    for (const auto &[bits, shape] : std::array{std::pair{4u, LdsRangeShape::Transpose4},
                                                std::pair{6u, LdsRangeShape::Transpose6},
                                                std::pair{8u, LdsRangeShape::Transpose8},
                                                std::pair{16u, LdsRangeShape::Transpose16}}) {
      SCOPED_TRACE(mode.target);
      SCOPED_TRACE(bits);
      const uint32_t width = bits == 6 ? 12 : bits == 16 && !cdna4 ? 16 : 8;
      const auto original = test::read_fixture(
          test::target_fixture_path(mode, "width-transpose-" + std::to_string(bits) + "-full"));
      InputError error;
      const auto input = build_input_program(original, target, "lds_producer_consumer", error);
      ASSERT_TRUE(input.succeeded()) << error.message;
      ASSERT_EQ(input.value().accesses.size(), 2u);
      const auto &access = input.value().accesses[1];
      EXPECT_EQ(access.address_vgpr, 8);
      EXPECT_EQ(access.immediate_bytes, 2048);
      EXPECT_EQ(access.width, width);
      EXPECT_EQ(access.kind, AccessKind::Read);
      EXPECT_EQ(access.lds_ranges.shape, shape);
      auto artifact = prepare(original, target, "lds_producer_consumer", error);
      ASSERT_TRUE(artifact.succeeded()) << error.message;
      ASSERT_TRUE(validate_prepared(original, artifact.value(), error).succeeded())
          << error.message;
      artifact.value().manifest.sites[1].lds_ranges.shape = LdsRangeShape::Single;
      EXPECT_TRUE(validate_prepared(original, artifact.value(), error).failed());

      auto changed = original;
      const size_t vdst = input.value().text_file_offset + access.original_offset + 7;
      ASSERT_EQ(changed.at(vdst), 8);
      changed[vdst] = 255;
      EXPECT_TRUE(build_input_program(changed, target, "lds_producer_consumer", error).failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedAccess);
      changed[vdst] = 9;
      auto odd = build_input_program(changed, target, "lds_producer_consumer", error);
      EXPECT_EQ(odd.failed(), cdna4 && width == 8) << error.message;
    }
  }
}

TEST_P(ConSanTargetStatic, QualifySingleRangeFormsWithExactDataWidths) {
  const test::TargetMode mode = GetParam();
  for (const auto &[name, width] :
       std::array<std::pair<const char *, uint32_t>, 7>{{{"u16", 2},
                                                         {"i16", 2},
                                                         {"b64", 8},
                                                         {"b96", 12},
                                                         {"b96-alias-high", 12},
                                                         {"b128", 16},
                                                         {"b128-alias", 16}}}) {
    SCOPED_TRACE(name);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, "width-" + std::string(name)));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<PreparedArtifact> artifact =
        prepare(original, *target_profile(mode.target), "lds_producer_consumer", error);
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    ASSERT_EQ(artifact.value().manifest.sites.size(), 2u);
    for (const SiteFacts &site : artifact.value().manifest.sites) {
      EXPECT_EQ(site.width, width);
    }
    EXPECT_TRUE(validate_prepared(original, artifact.value(), error).succeeded()) << error.message;
  }
  for (const char *name : {"u8", "i8-alias-high"}) {
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, "width-" + std::string(name)));
    InputError error;
    const FailureOr<PreparedArtifact> artifact =
        prepare(original, *target_profile(mode.target), "lds_producer_consumer", error);
    ASSERT_TRUE(artifact.succeeded()) << name << ": " << error.message;
    const std::vector<SiteFacts> &sites = artifact.value().manifest.sites;
    ASSERT_EQ(sites.size(), 4u);
    for (size_t index = 0; index < sites.size(); ++index) {
      EXPECT_EQ(sites[index].width, index == 1 || index == 2 ? 1u : 4u);
      EXPECT_EQ(sites[index].access, index < 2 ? AccessKind::Write : AccessKind::Read);
    }
  }
  const std::vector<uint8_t> d16 =
      test::read_fixture(test::target_fixture_path(mode, "width-d16-overlap"));
  InputError error;
  const FailureOr<PreparedArtifact> artifact =
      prepare(d16, *target_profile(mode.target), "lds_producer_consumer", error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  const std::array<unsigned, 9> widths{1, 2, 1, 1, 1, 1, 2, 2, 4};
  const std::vector<SiteFacts> &sites = artifact.value().manifest.sites;
  ASSERT_EQ(sites.size(), widths.size());
  for (size_t index = 0; index < widths.size(); ++index) {
    EXPECT_EQ(sites[index].width, widths[index]);
    EXPECT_EQ(sites[index].access, index < 2 || index == 8 ? AccessKind::Write : AccessKind::Read);
  }
}

TEST_P(ConSanTargetStatic, QualifiedBarriersPreserveOriginalOperations) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  const bool split =
      target.arch == rocjitsu::IsaFamily::Rdna4 || target.arch == rocjitsu::IsaFamily::Cdna5;
  for (const char *fixture : {"native-15", "native-16", "native-20", "native-21", "native-24"}) {
    SCOPED_TRACE(fixture);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, fixture));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<PreparedArtifact> artifact =
        prepare(original, target, "lds_producer_consumer", error);
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    EXPECT_EQ(artifact.value().manifest.scope, ScopeKind::NativeLdsWorkgroupBarrier);
    EXPECT_EQ(artifact.value().manifest.sites.size(),
              std::string_view(fixture) == "native-24" ? 3u : 2u);
    EXPECT_EQ(artifact.value().manifest.barriers.size(),
              std::string_view(fixture) == "native-24" ? 2u : 1u);
    util::StringDiagnostic contract_error;
    const FailureOr<std::vector<uint8_t>> encoded =
        encode_manifest(artifact.value().manifest, contract_error.emitter());
    ASSERT_TRUE(encoded.succeeded()) << contract_error.message();
    const FailureOr<Manifest> decoded = decode_manifest(encoded.value(), contract_error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << contract_error.message();
    EXPECT_EQ(decoded.value(), artifact.value().manifest);
    for (const BarrierFacts &barrier : artifact.value().manifest.barriers) {
      EXPECT_EQ(barrier.completion_probe, barrier.prepared_wait + 4);
      if (split) {
        // Only the completing wait moves to the AfterInst trampoline.
        EXPECT_EQ(barrier.prepared_signal, barrier.original_signal);
        EXPECT_NE(barrier.prepared_wait - barrier.prepared_signal,
                  barrier.original_wait - barrier.original_signal);
      } else {
        // The single legacy barrier both signals and completes the group.
        EXPECT_EQ(barrier.original_signal, barrier.original_wait);
        EXPECT_EQ(barrier.prepared_signal, barrier.prepared_wait);
        EXPECT_NE(barrier.prepared_wait, barrier.original_wait);
      }
    }
    EXPECT_TRUE(validate_prepared(original, artifact.value(), error).succeeded()) << error.message;
  }
}

TEST_P(ConSanTargetStatic, BarrierFactsRequireQualifiedMappingsScopeAndLaunch) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  const std::vector<uint8_t> original =
      test::read_fixture(test::target_fixture_path(mode, "native-15"));
  ASSERT_FALSE(original.empty());
  InputError error;
  const FailureOr<PreparedArtifact> artifact =
      prepare(original, target, "lds_producer_consumer", error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  const Manifest &manifest = artifact.value().manifest;
  util::StringDiagnostic contract_error;
  EXPECT_TRUE(plan_launch(manifest, {{mode.wave_size, 1, 1}, {mode.wave_size, 1, 1}}, 128, 0,
                          contract_error.emitter())
                  .failed());
  EXPECT_EQ(contract_error.message(), "barrier profile requires at least two waves per workgroup");
  Manifest invalid = manifest;
  invalid.barriers.front().original_signal += 4;
  EXPECT_TRUE(validate_manifest(invalid).failed());
  invalid = manifest;
  invalid.scope = ScopeKind::NativeLdsNoSynchronization;
  EXPECT_TRUE(validate_manifest(invalid).failed());
  invalid = manifest;
  const bool split =
      target.arch == rocjitsu::IsaFamily::Rdna4 || target.arch == rocjitsu::IsaFamily::Cdna5;
  invalid.target = split ? 1100 : 1201;
  EXPECT_TRUE(validate_manifest(invalid).failed());
}

TEST_P(ConSanTargetStatic, RejectMismatchedMissingDrainAndNonconvergentGroups) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  for (const char *fixture : {"native-17", "native-18", "native-19", "native-22", "native-23"}) {
    SCOPED_TRACE(fixture);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, fixture));
    ASSERT_FALSE(original.empty());
    InputError error;
    EXPECT_TRUE(prepare(original, target, "lds_producer_consumer", error).failed());
    EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization) << error.message;
  }
}

TEST_P(ConSanTargetStatic, OriginalLdsDrainProofFollowsCfgJoinsAndLoopBackedges) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  for (const uint32_t fixture : {43u, 44u, 45u, 46u}) {
    SCOPED_TRACE(fixture);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, "native-" + std::to_string(fixture)));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<InputProgram> input =
        build_input_program(original, target, "lds_producer_consumer", error);
    if (fixture == 44 || fixture == 46) {
      EXPECT_TRUE(input.failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization) << error.message;
      continue;
    }
    ASSERT_TRUE(input.succeeded()) << error.message;
    ASSERT_EQ(input.value().barriers.size(), 1u);
    EXPECT_EQ(input.value().barriers.front().drain_proof, BarrierDrainProof::NoOutstandingLds);
    EXPECT_EQ(input.value().barriers.front().original_drain, 0u);
    EXPECT_EQ(input.value().repeated, fixture == 45);
    const FailureOr<PreparedArtifact> artifact =
        prepare(original, target, "lds_producer_consumer", error);
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    EXPECT_TRUE(validate_prepared(original, artifact.value(), error).succeeded()) << error.message;
    const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(artifact.value().manifest);
    ASSERT_TRUE(encoded.succeeded());
    const FailureOr<Manifest> decoded = decode_manifest(encoded.value());
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value(), artifact.value().manifest);
    Manifest invalid = artifact.value().manifest;
    invalid.barriers.front().drain_proof = static_cast<BarrierDrainProof>(2);
    EXPECT_TRUE(validate_manifest(invalid).failed());
    invalid = artifact.value().manifest;
    invalid.barriers.front().original_drain = 4;
    EXPECT_TRUE(validate_manifest(invalid).failed());
  }
}

TEST(ConSanTerminalExit, ReplaysAdjacentDeallocationAndEndpgmAfterCallback) {
  const test::TargetMode mode = {.target = "gfx1250", .wave_size = 32};
  const TargetProfile &target = *target_profile(mode.target);
  const std::vector<uint8_t> original =
      test::read_fixture(test::target_fixture_path(mode, "native-47"));
  ASSERT_FALSE(original.empty());
  InputError error;
  const FailureOr<InputProgram> input =
      build_input_program(original, target, "lds_producer_consumer", error);
  ASSERT_TRUE(input.succeeded()) << error.message;
  ASSERT_EQ(input.value().terminal_exits.size(), 1u);
  const InputProgram::TerminalExit &terminal = input.value().terminal_exits.front();
  EXPECT_EQ(terminal.original_exit, terminal.deallocation + 4);
  const FailureOr<PreparedArtifact> artifact =
      prepare(original, target, "lds_producer_consumer", error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  EXPECT_TRUE(validate_prepared(original, artifact.value(), error).succeeded()) << error.message;
  const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
  const Section &text = *prepared.text_sections().front();
  const uint8_t *pair = original.data() + input.value().text_file_offset + terminal.deallocation;
  size_t copies = 0;
  for (size_t offset = 0; offset + 8 <= text.size(); offset += 4)
    copies += std::memcmp(text.data() + offset, pair, 8) == 0;
  EXPECT_EQ(copies, 1u);
  const std::vector<uint8_t> invalid =
      test::read_fixture(test::target_fixture_path(mode, "native-48"));
  ASSERT_FALSE(invalid.empty());
  EXPECT_TRUE(build_input_program(invalid, target, "lds_producer_consumer", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedFlow) << error.message;
}

TEST(ConSanTraceMatrix, UnsupportedCdna5ProducersRemainNativeBeforeLowering) {
  const test::TargetMode mode = {.target = "gfx1250", .wave_size = 32};
  const TargetProfile &target = *target_profile(mode.target);
  const std::array<std::string_view, 1> entries = {"lds_producer_consumer"};
  const std::vector<uint8_t> known =
      test::read_fixture(test::target_fixture_path(mode, "native-49"));
  ASSERT_FALSE(known.empty());
  InputError error;
  const FailureOr<InputProgram> input = build_image_entry_program(
      known, target, entries.front(), error, {}, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(input.succeeded()) << error.message;
  const auto expect_native = [&](std::span<const uint8_t> original) {
    EXPECT_TRUE(build_image_entry_program(original, target, entries.front(), error, {},
                                          FlatPolicy::Likely, ScopeKind::ExecutionTrace)
                    .failed());
    EXPECT_EQ(error.code, InputErrorCode::UnsupportedInstruction) << error.message;
    const FailureOr<PreparationResult> preparation = prepare_image_best_effort(
        original, target, entries, error, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
    ASSERT_TRUE(preparation.succeeded()) << error.message;
    ASSERT_EQ(preparation.value().entries.size(), 1u);
    EXPECT_FALSE(preparation.value().entries.front().instrumented);
    EXPECT_EQ(preparation.value().entries.front().reason.code,
              InputErrorCode::UnsupportedInstruction);
    EXPECT_FALSE(preparation.value().artifact);
  };
  const std::vector<uint8_t> unknown =
      test::read_fixture(test::target_fixture_path(mode, "native-50"));
  ASSERT_FALSE(unknown.empty());
  expect_native(unknown);
  const size_t entry = input.value().text_file_offset + input.value().kernel.entry_text_offset;
  for (const uint16_t opcode :
       {cdna5::kVPermPk16B4U4Vop3, cdna5::kVPermPk16B6U4Vop3, cdna5::kVPermPk16B8U4Vop3}) {
    SCOPED_TRACE(opcode);
    const std::array<uint32_t, 2> words =
        cdna5::build_vop3(opcode, {.vdst = 8, .src0 = 256, .src1 = 258, .src2 = 260});
    const std::unique_ptr<Decoder> decoder = Decoder::create(target.arch);
    ASSERT_NE(decoder, nullptr);
    const DecodeResult decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_FALSE(decoded.value()->is_transcendental());
    std::vector<uint8_t> original = known;
    const std::array<uint32_t, 4> body = {words[0], words[1],
                                          cdna5::build_vop1(cdna5::kVNopVop1)[0],
                                          cdna5::build_sopp(cdna5::kSEndpgmSopp)[0]};
    ASSERT_LE(entry + sizeof(body), original.size());
    std::memcpy(original.data() + entry, body.data(), sizeof(body));
    expect_native(original);
  }
  const std::array<uint32_t, 1> trans =
      cdna5::build_vop1(cdna5::kVExpF32Vop1, {.src0 = 256, .vdst = 8});
  const std::unique_ptr<Decoder> decoder = Decoder::create(target.arch);
  ASSERT_NE(decoder, nullptr);
  const DecodeResult decoded = decoder->decode_window(trans);
  ASSERT_TRUE(decoded.succeeded());
  ASSERT_TRUE(decoded.value()->is_transcendental());
  std::vector<uint8_t> original = known;
  ASSERT_EQ(decoded.value()->size(), 4);
  const std::array<uint32_t, 2> body = {trans[0], cdna5::build_sopp(cdna5::kSEndpgmSopp)[0]};
  std::memcpy(original.data() + entry, body.data(), sizeof(body));
  EXPECT_TRUE(
      prepare_image(original, target, entries, error, FlatPolicy::Likely, ScopeKind::ExecutionTrace)
          .succeeded())
      << error.message;
}

#ifdef CONSAN_MULTI_ENTRY_UNKNOWN_MATRIX_FIXTURE
TEST(ConSanTraceMatrix, UnsupportedUnselectedSiblingRemainsAnOwningNativeSkip) {
  const std::vector<uint8_t> original =
      test::read_fixture(CONSAN_MULTI_ENTRY_UNKNOWN_MATRIX_FIXTURE);
  ASSERT_FALSE(original.empty());
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 1> entries = {"mk_a"};
  InputError error;
  ASSERT_TRUE(build_image_entry_program(original, target, entries.front(), error, {},
                                        FlatPolicy::Likely, ScopeKind::ExecutionTrace)
                  .succeeded())
      << error.message;
  EXPECT_TRUE(
      prepare_image(original, target, entries, error, FlatPolicy::Likely, ScopeKind::ExecutionTrace)
          .failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedInstruction) << error.message;
  EXPECT_EQ(error.recovery, InputErrorRecovery::NativeCallableCapability);
  const FailureOr<PreparationResult> preparation = prepare_image_best_effort(
      original, target, entries, error, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(preparation.succeeded()) << error.message;
  EXPECT_FALSE(preparation.value().artifact);
  ASSERT_EQ(preparation.value().entries.size(), 1u);
  EXPECT_FALSE(preparation.value().entries.front().instrumented);
  EXPECT_EQ(preparation.value().entries.front().reason.code,
            InputErrorCode::UnsupportedInstruction);
  EXPECT_EQ(preparation.value().entries.front().reason.recovery,
            InputErrorRecovery::NativeCallableCapability);
  EXPECT_EQ(error.recovery, InputErrorRecovery::None);
  error = preparation.value().entries.front().reason;
  EXPECT_TRUE(build_image_entry_program({}, target, entries.front(), error, {}, FlatPolicy::Likely,
                                        ScopeKind::ExecutionTrace)
                  .failed());
  EXPECT_EQ(error.recovery, InputErrorRecovery::None);
}
#endif

TEST(ConSanTraceMatrix, KnownProducerUsesSpacedBoundariesAndUnknownMatrixIsRejected) {
  const test::TargetMode mode = {.target = "gfx1250", .wave_size = 32};
  const TargetProfile &target = *target_profile(mode.target);
  const std::array<std::string_view, 1> entries = {"lds_producer_consumer"};
  for (const uint32_t fixture : {49u, 50u}) {
    SCOPED_TRACE(fixture);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, "native-" + std::to_string(fixture)));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<PreparedImageArtifact> artifact = prepare_image(
        original, target, entries, error, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
    if (fixture == 50) {
      EXPECT_TRUE(artifact.failed());
      EXPECT_NE(error.message.find("unknown matrix producer"), std::string::npos) << error.message;
      continue;
    }
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    ASSERT_EQ(artifact.value().facts.entries.size(), 1u);
    const Manifest &manifest = *artifact.value().facts.entries.front().selected;
    ASSERT_EQ(manifest.boundaries.size(), 2u);
    EXPECT_TRUE(manifest.sites.empty());
    const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
    const Section &text = *prepared.text_sections().front();
    const uint32_t vector_nop = cdna5::build_vop1(cdna5::kVNopVop1)[0];
    for (const BoundaryFacts &boundary : manifest.boundaries) {
      size_t count = 0;
      for (uint64_t offset = boundary.probe_offset;
           offset < boundary.probe_offset + boundary.probe_size; offset += 4) {
        uint32_t word = 0;
        std::memcpy(&word, text.data() + offset, 4);
        count += word == vector_nop;
      }
      EXPECT_EQ(count, 8u);
    }
  }
}

TEST(ConSanTraceMatrix, Fp32WmmaAndCompatibleOperandReuseUseSpacedTraceBoundaries) {
  const test::TargetMode mode = {.target = "gfx1250", .wave_size = 32};
  const TargetProfile &target = *target_profile(mode.target);
  const std::array<std::string_view, 1> entries = {"lds_producer_consumer"};
  const std::vector<uint8_t> fixture =
      test::read_fixture(test::target_fixture_path(mode, "native-49"));
  ASSERT_FALSE(fixture.empty());
  InputError error;
  const FailureOr<InputProgram> input = build_image_entry_program(
      fixture, target, entries.front(), error, {}, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(input.succeeded()) << error.message;
  ASSERT_EQ(input.value().code_object_abi, 5u);
  ASSERT_EQ(input.value().text_bytes % sizeof(uint32_t), 0u);
  std::vector<uint32_t> original_words(input.value().text_bytes / sizeof(uint32_t));
  std::memcpy(original_words.data(), fixture.data() + input.value().text_file_offset,
              input.value().text_bytes);
  const std::unique_ptr<Decoder> decoder = Decoder::create(target.arch);
  ASSERT_NE(decoder, nullptr);
  size_t producer_word = input.value().kernel.entry_text_offset / sizeof(uint32_t);
  for (; producer_word < original_words.size();) {
    const DecodeResult decoded =
        decoder->decode_window(std::span(original_words).subspan(producer_word));
    ASSERT_TRUE(decoded.succeeded());
    if (decoded.value()->amdgpu_operation() == amdgpu::Operation::V_WMMA_F32_16X16X32_F16) {
      break;
    }
    ASSERT_EQ(decoded.value()->flags() & PROGRAM_TERMINATOR, 0u);
    producer_word += decoded.value()->size() / sizeof(uint32_t);
  }
  ASSERT_LT(producer_word, original_words.size());
  const uint64_t producer_offset = producer_word * sizeof(uint32_t);
  const uint64_t producer_file_offset = input.value().text_file_offset + producer_offset;
  const uint32_t vector_nop = cdna5::build_vop1(cdna5::kVNopVop1)[0];
  const std::array<uint32_t, 2> first =
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x4F32Vop3p,
                         {.vdst = 8, .src0 = 272, .src1 = 280, .src2 = 264, .opsel_hi = 3});
  const DecodeResult decoded_first = decoder->decode_window(first);
  ASSERT_TRUE(decoded_first.succeeded());
  ASSERT_EQ(decoded_first.value()->amdgpu_operation(), amdgpu::Operation::V_WMMA_F32_16X16X4_F32);

  struct Case {
    std::string_view name;
    bool pair;
    uint8_t reuse;
  };
  const std::array<Case, 5> cases = {{{.name = "ordinary", .pair = false, .reuse = 0},
                                      {.name = "pair-no-reuse", .pair = true, .reuse = 0},
                                      {.name = "pair-a-reuse", .pair = true, .reuse = 1},
                                      {.name = "pair-b-reuse", .pair = true, .reuse = 2},
                                      {.name = "pair-ab-reuse", .pair = true, .reuse = 3}}};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.name);
    std::vector<uint32_t> body(first.begin(), first.end());
    if (test_case.pair) {
      // The first WMMA seeds the reuse state with these same A/B operands.
      // native-49 initializes every register in v[8:31] before this point.
      const std::array<uint32_t, 2> second =
          cdna5::build_vop3p(cdna5::kVWmmaF3216x16x4F32Vop3p,
                             {.vdst = 8,
                              .opsel = static_cast<uint8_t>((test_case.reuse & 1u) << 2),
                              .opsel_hi_2 = static_cast<uint8_t>((test_case.reuse >> 1) & 1u),
                              .src0 = 272,
                              .src1 = 280,
                              .src2 = 264,
                              .opsel_hi = 3});
      const DecodeResult decoded_second = decoder->decode_window(second);
      ASSERT_TRUE(decoded_second.succeeded());
      ASSERT_EQ(decoded_second.value()->amdgpu_operation(),
                amdgpu::Operation::V_WMMA_F32_16X16X4_F32);
      body.insert(body.end(), second.begin(), second.end());
    }
    const size_t producer_bytes = body.size() * sizeof(uint32_t);
    // End the guest after independent VALUs instead of retaining unrelated LDS work.
    body.insert(body.end(), 8, vector_nop);
    body.push_back(cdna5::build_sopp(cdna5::kSEndpgmSopp)[0]);
    ASSERT_EQ(input.value().exit_offsets.size(), 1u);
    ASSERT_LE(producer_offset + body.size() * sizeof(uint32_t),
              input.value().exit_offsets.front() + sizeof(uint32_t));
    std::vector<uint8_t> original = fixture;
    std::memcpy(original.data() + producer_file_offset, body.data(),
                body.size() * sizeof(uint32_t));
    const std::vector<uint8_t> expected = original;
    const FailureOr<InputProgram> qualified =
        build_image_entry_program(original, target, entries.front(), error, {}, FlatPolicy::Likely,
                                  ScopeKind::ExecutionTrace);
    ASSERT_TRUE(qualified.succeeded()) << error.message;
    EXPECT_EQ(qualified.value().scope, ScopeKind::ExecutionTrace);
    const FailureOr<PreparedImageArtifact> artifact = prepare_image(
        original, target, entries, error, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    EXPECT_EQ(original, expected);
    EXPECT_EQ(artifact.value().facts.original.sha256, digest(expected));
    ASSERT_EQ(artifact.value().facts.entries.size(), 1u);
    const ImageEntryFacts &entry = artifact.value().facts.entries.front();
    EXPECT_EQ(entry.disposition, EntryDisposition::Selected);
    ASSERT_TRUE(entry.selected.has_value());
    const Manifest &manifest = *entry.selected;
    EXPECT_EQ(manifest.scope, ScopeKind::ExecutionTrace);
    ASSERT_EQ(manifest.boundaries.size(), 2u);
    EXPECT_EQ(manifest.boundaries.front().kind, BoundaryKind::Entry);
    EXPECT_EQ(manifest.boundaries.back().kind, BoundaryKind::Exit);
    EXPECT_TRUE(manifest.sites.empty());
    const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
    ASSERT_TRUE(prepared.is_valid());
    ASSERT_EQ(prepared.text_sections().size(), 1u);
    const Section &text = *prepared.text_sections().front();
    ASSERT_LE(producer_offset + producer_bytes, text.size());
    EXPECT_EQ(std::memcmp(text.data() + producer_offset, body.data(), producer_bytes), 0);
    EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image)
                    .succeeded());

    for (const BoundaryFacts &boundary : manifest.boundaries) {
      SCOPED_TRACE(static_cast<uint32_t>(boundary.kind));
      ASSERT_LE(boundary.probe_offset + boundary.probe_size, text.size());
      ASSERT_EQ(boundary.probe_size % sizeof(uint32_t), 0u);
      std::vector<uint32_t> envelope(boundary.probe_size / sizeof(uint32_t));
      std::memcpy(envelope.data(), text.data() + boundary.probe_offset, boundary.probe_size);
      size_t nops = 0;
      bool saw_vgpr_access = false;
      for (size_t cursor = 0; cursor < envelope.size();) {
        const DecodeResult decoded = decoder->decode_window(std::span(envelope).subspan(cursor));
        ASSERT_TRUE(decoded.succeeded());
        const Instruction &instruction = *decoded.value();
        if (instruction.size() == 4 && envelope[cursor] == vector_nop) {
          ++nops;
        }
        bool accesses_vgpr = false;
        for (int index = 0; index < instruction.num_src_operands(); ++index) {
          accesses_vgpr |= instruction.src_operand(index)->is_vgpr();
        }
        for (int index = 0; index < instruction.num_dst_operands(); ++index) {
          accesses_vgpr |= instruction.dst_operand(index)->is_vgpr();
        }
        RegisterSet implicit;
        instruction.implicit_uses(implicit);
        instruction.implicit_defs(implicit);
        implicit.for_each_ordinary(
            [&](RegisterRef reg) { accesses_vgpr |= reg.cls == RegClass::VGPR; });
        if (accesses_vgpr) {
          EXPECT_EQ(nops, 8u);
          saw_vgpr_access = true;
        }
        cursor += instruction.size() / sizeof(uint32_t);
      }
      EXPECT_TRUE(saw_vgpr_access);
      EXPECT_EQ(nops, 8u);
    }
  }
}

TEST_P(ConSanTargetStatic, OriginalDrainMustWaitForAllPriorLds) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  const bool split =
      target.arch == rocjitsu::IsaFamily::Rdna4 || target.arch == rocjitsu::IsaFamily::Cdna5;
  const std::vector<uint8_t> original =
      test::read_fixture(test::target_fixture_path(mode, "native-15"));
  ASSERT_FALSE(original.empty());
  InputError error;
  const FailureOr<InputProgram> input =
      build_input_program(original, target, "lds_producer_consumer", error);
  ASSERT_TRUE(input.succeeded()) << error.message;
  ASSERT_EQ(input.value().barriers.size(), 1u);
  const BarrierFacts &barrier = input.value().barriers.front();
  const uint64_t drain_offset = input.value().text_file_offset + barrier.original_drain;
  const uint32_t drain = *wire::read_u32(original, drain_offset);
  // The split DS counter is the immediate. Legacy LGKM starts at bit four on
  // RDNA3 and bit eight on CDNA3/4; increasing that threshold leaves LDS pending.
  const uint32_t pending =
      split ? 1u : (target.arch == rocjitsu::IsaFamily::Rdna3 ? 1u << 4 : 1u << 8);
  std::vector<uint8_t> changed = original;
  ASSERT_TRUE(wire::write_u32(changed, drain_offset, drain | pending));
  EXPECT_TRUE(build_input_program(changed, target, "lds_producer_consumer", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization) << error.message;
  EXPECT_EQ(error.text_offset, barrier.original_signal);
  if (!split) {
    // Waiting for every counter is stronger than waiting only for LGKM.
    changed = original;
    ASSERT_TRUE(wire::write_u32(changed, drain_offset, drain & 0xffff0000u));
    EXPECT_TRUE(prepare(changed, target, "lds_producer_consumer", error).succeeded())
        << error.message;
  }
}

TEST(ConSanBarrierStatic, CombinedDrainsRequireZeroDsThreshold) {
  for (const test::TargetMode mode : {test::TargetMode{.target = "gfx1201", .wave_size = 32},
                                      {.target = "gfx1201", .wave_size = 64},
                                      {.target = "gfx1250", .wave_size = 32}}) {
    SCOPED_TRACE(mode.target);
    SCOPED_TRACE(mode.wave_size);
    const TargetProfile &target = *target_profile(mode.target);
    const bool rdna = target.arch == rocjitsu::IsaFamily::Rdna4;
    for (const char *fixture : {"native-15", "native-27"}) {
      SCOPED_TRACE(fixture);
      const std::vector<uint8_t> original =
          test::read_fixture(test::target_fixture_path(mode, fixture));
      ASSERT_FALSE(original.empty());
      InputError error;
      const FailureOr<InputProgram> input =
          build_input_program(original, target, "lds_producer_consumer", error);
      ASSERT_TRUE(input.succeeded()) << error.message;
      for (const uint32_t opcode :
           {rdna ? rdna4::kSWaitLoadcntDscntSopp : cdna5::kSWaitLoadcntDscntSopp,
            rdna ? rdna4::kSWaitStorecntDscntSopp : cdna5::kSWaitStorecntDscntSopp}) {
        SCOPED_TRACE(opcode);
        for (const uint32_t other_threshold : {0u, 3u, 63u}) {
          for (const uint32_t ds_threshold : {0u, 1u, 63u}) {
            SCOPED_TRACE(other_threshold);
            SCOPED_TRACE(ds_threshold);
            std::vector<uint8_t> changed = original;
            const FailureOr<uint32_t> drain =
                build_sopp_encoding(target.arch, opcode, (other_threshold << 8) | ds_threshold);
            ASSERT_TRUE(drain.succeeded());
            for (const BarrierFacts &barrier : input.value().barriers) {
              ASSERT_TRUE(wire::write_u32(
                  changed, input.value().text_file_offset + barrier.original_drain, drain.value()));
            }
            const FailureOr<InputProgram> qualified =
                build_input_program(changed, target, "lds_producer_consumer", error);
            if (ds_threshold != 0) {
              EXPECT_TRUE(qualified.failed());
              EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization) << error.message;
              continue;
            }
            EXPECT_TRUE(qualified.succeeded()) << error.message;
            if (qualified.failed()) {
              continue;
            }
            EXPECT_EQ(qualified.value().repeated, input.value().repeated);
            const FailureOr<PreparedArtifact> artifact =
                prepare(changed, target, "lds_producer_consumer", error);
            ASSERT_TRUE(artifact.succeeded()) << error.message;
            EXPECT_TRUE(validate_prepared(changed, artifact.value(), error).succeeded())
                << error.message;
          }
        }
      }
      std::vector<uint8_t> missing_ds = original;
      const FailureOr<uint32_t> store_only = build_sopp_encoding(
          target.arch, rdna ? rdna4::kSWaitStorecntSopp : cdna5::kSWaitStorecntSopp, 0);
      ASSERT_TRUE(store_only.succeeded());
      for (const BarrierFacts &barrier : input.value().barriers) {
        ASSERT_TRUE(wire::write_u32(missing_ds,
                                    input.value().text_file_offset + barrier.original_drain,
                                    store_only.value()));
      }
      EXPECT_TRUE(build_input_program(missing_ds, target, "lds_producer_consumer", error).failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization) << error.message;
    }
  }
}

TEST_P(ConSanTargetStatic, MaximumWorkgroupMustPermitTwoWavesBeforePreparation) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  for (const uint32_t maximum : {mode.wave_size - 1, mode.wave_size, mode.wave_size + 1}) {
    SCOPED_TRACE(maximum);
    const std::string fixture = "native-barrier-max" + std::to_string(maximum);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, fixture));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<InputProgram> input =
        build_input_program(original, target, "lds_producer_consumer", error);
    if (maximum <= mode.wave_size) {
      EXPECT_TRUE(input.failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedEntry) << error.message;
      EXPECT_TRUE(prepare(original, target, "lds_producer_consumer", error).failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedEntry) << error.message;
    } else {
      ASSERT_TRUE(input.succeeded()) << error.message;
      EXPECT_EQ(input.value().maximum_workgroup_size, maximum);
      const FailureOr<PreparedArtifact> artifact =
          prepare(original, target, "lds_producer_consumer", error);
      ASSERT_TRUE(artifact.succeeded()) << error.message;
      EXPECT_EQ(artifact.value().manifest.entry.maximum_workgroup_size, maximum);
      EXPECT_TRUE(plan_launch(artifact.value().manifest, {{maximum, 1, 1}, {maximum, 1, 1}}, 128, 0)
                      .succeeded());
    }
  }
  // The minimum only belongs to barrier scope: one-wave no-sync kernels remain valid.
  const std::vector<uint8_t> no_barrier = test::read_fixture(
      test::target_fixture_path(mode, "native-no-barrier-max" + std::to_string(mode.wave_size)));
  ASSERT_FALSE(no_barrier.empty());
  InputError error;
  EXPECT_TRUE(prepare(no_barrier, target, "lds_producer_consumer", error).succeeded())
      << error.message;
}

TEST(ConSanBarrierStatic, RejectUnmatchedSignalAndWaitOperations) {
  const std::vector<uint8_t> original =
      test::read_fixture(test::target_fixture_path({"gfx1250", 32}, "native-15"));
  ASSERT_FALSE(original.empty());
  const TargetProfile &target = *target_profile("gfx1250");
  InputError error;
  const FailureOr<InputProgram> baseline =
      build_input_program(original, target, "lds_producer_consumer", error);
  ASSERT_TRUE(baseline.succeeded()) << error.message;
  ASSERT_EQ(baseline.value().barriers.size(), 1u);
  const BarrierFacts &barrier = baseline.value().barriers.front();
  const uint64_t text = baseline.value().text_file_offset;
  const uint32_t wait = *wire::read_u32(original, text + barrier.original_wait);
  const FailureOr<uint32_t> nop = build_s_nop(0, target.arch);
  ASSERT_TRUE(nop.succeeded());
  struct Mutation {
    const char *name;
    uint64_t offset;
    uint32_t word;
  };
  const std::array<Mutation, 3> mutations = {{
      {.name = "signal without wait", .offset = barrier.original_wait, .word = nop.value()},
      {.name = "wait without signal", .offset = barrier.original_signal, .word = nop.value()},
      // Replace the scalar EXEC restore immediately after the valid pair;
      // every other instruction and its original offset remain unchanged.
      {.name = "extra wait after pair", .offset = barrier.original_wait + 4, .word = wait},
  }};
  for (const Mutation &mutation : mutations) {
    SCOPED_TRACE(mutation.name);
    std::vector<uint8_t> changed = original;
    ASSERT_TRUE(wire::write_u32(changed, text + mutation.offset, mutation.word));
    EXPECT_TRUE(build_input_program(changed, target, "lds_producer_consumer", error).failed());
    EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization) << error.message;
  }
}

TEST(ConSanBarrierStatic, DiagnoseInterveningBarrierWithoutMemoryOperations) {
  const std::vector<uint8_t> original =
      test::read_fixture(test::target_fixture_path({"gfx1250", 32}, "native-21"));
  ASSERT_FALSE(original.empty());
  const TargetProfile &target = *target_profile("gfx1250");
  InputError error;
  const FailureOr<InputProgram> baseline =
      build_input_program(original, target, "lds_producer_consumer", error);
  ASSERT_TRUE(baseline.succeeded()) << error.message;
  ASSERT_EQ(baseline.value().barriers.size(), 1u);
  const BarrierFacts &barrier = baseline.value().barriers.front();
  ASSERT_GT(barrier.original_wait, barrier.original_signal + 4);
  // Replace the scalar comparison between signal and wait, preserving the
  // original group and every instruction offset without introducing memory.
  const uint32_t signal =
      cdna5::build_sop1(cdna5::kSBarrierSignalSop1, {.ssrc0 = cdna5::OPR_SSRC_M0})[0];
  std::vector<uint8_t> changed = original;
  ASSERT_TRUE(wire::write_u32(
      changed, baseline.value().text_file_offset + barrier.original_wait - 4, signal));
  EXPECT_TRUE(prepare(changed, target, "lds_producer_consumer", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization);
  EXPECT_EQ(error.text_offset, barrier.original_signal);
  EXPECT_NE(error.message.find("without intervening memory operations or barriers"),
            std::string::npos)
      << error.message;
}

TEST_P(ConSanTargetStatic, LoopLaneSelectorsAvoidScalarReadModifyReadHazards) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  const std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), target.public_id);
  ASSERT_TRUE(decoder);
  for (const char *fixture : {"native-27", "native-32", "native-42"}) {
    SCOPED_TRACE(fixture);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, fixture));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<InputProgram> input =
        build_input_program(original, target, "lds_producer_consumer", error);
    ASSERT_TRUE(input.succeeded()) << error.message;
    const AmdGpuCodeObject object(original.data(), original.size());
    const std::array entries{input.value().kernel.entry_text_offset};
    const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
        BasicBlock::build_reachable(object, *decoder, target.arch, entries);
    ASSERT_TRUE(blocks.succeeded());
    uint32_t vector_selectors = 0;
    for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
      for (const Instruction &instruction : block->instructions()) {
        if (instruction.mnemonic() != "v_cmp_eq_u32_e32") {
          continue;
        }
        const Operand *selector = instruction.src_operand(0);
        ASSERT_NE(selector, nullptr);
        // RDNA4 requires an explicit wait when SALU rewrites an SGPR pair
        // previously read by VALU. Keep both rotating selectors in VGPRs.
        const std::optional<RegisterRef> source = selector->to_register_ref();
        EXPECT_FALSE(source && source->cls == RegClass::SGPR);
        if (selector->decoded_vgpr()) {
          ++vector_selectors;
        }
      }
    }
    EXPECT_EQ(vector_selectors, 2u);
  }
}

TEST(ConSanInputImage, SingleKernelLocalCallsUseTheQualifiedManifestUnderBothPolicies) {
  constexpr std::array<std::string_view, 1> selected = {"lds_producer_consumer"};
  const TargetProfile &target = *target_profile("gfx950");
  for (const char *name : {"width-flat-load-helper", "width-flat-load-helperlookalike"}) {
    SCOPED_TRACE(name);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path({"gfx950", 64}, name));
    ASSERT_FALSE(original.empty());
    for (FlatPolicy policy : {FlatPolicy::Likely, FlatPolicy::Strict}) {
      SCOPED_TRACE(static_cast<unsigned>(policy));
      InputError error;
      const FailureOr<PreparedArtifact> single =
          prepare(original, target, selected[0], error, policy);
      ASSERT_TRUE(single.succeeded()) << error.message;
      const FailureOr<PreparedImageArtifact> image =
          prepare_image(original, target, selected, error, policy);
      ASSERT_TRUE(image.succeeded()) << error.message;
      EXPECT_EQ(image.value().image, single.value().image);
      EXPECT_EQ(image.value().facts, single_entry_image_facts(single.value().manifest, 16, 16));
    }
  }
}

TEST(ConSanInput, GroupFlatRechecksTheApertureOnABarrierLoopBackedge) {
  std::vector<uint8_t> image =
      test::read_fixture(test::target_fixture_path({"gfx950", 64}, "width-flat-load-overlap"));
  const TargetProfile &target = *target_profile(950);
  InputError error;
  const FailureOr<InputProgram> baseline =
      build_input_program(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(baseline.succeeded()) << error.message;
  const uint64_t entry = baseline.value().kernel.entry_text_offset;
  const size_t start = baseline.value().text_file_offset + entry;
  constexpr std::array<uint32_t, 13> loop = {
      0xbe8a0082,             // s_mov_b32 s10, 2
      0x7e040280,             // v_mov_b32_e32 v2, 0
      0xbe8401eb,             // setup: s_mov_b64 s[4:5], src_shared_base
      0x7e060205,             // v_mov_b32_e32 v3, s5
      0xdc500000, 0x04000002, // load: flat_load_dword v4, v[2:3]
      0x7e060201,             // v_mov_b32_e32 v3, s1 (kernarg high word for next iteration)
      0xbf8c0000,             // s_waitcnt 0
      0xbf8a0000,             // s_barrier
      0x808a810a,             // s_sub_u32 s10, s10, 1
      0xbf06800a,             // s_cmp_eq_u32 s10, 0
      0xbf84fff6,             // s_cbranch_scc0 setup
      0xbf810000};            // s_endpgm
  ASSERT_LE(start + sizeof(loop), image.size());
  std::memcpy(image.data() + start, loop.data(), sizeof(loop));

  const FailureOr<PreparedArtifact> repeated =
      prepare(image, target, "lds_producer_consumer", error);
  ASSERT_TRUE(repeated.succeeded()) << error.message;
  EXPECT_EQ(repeated.value().manifest.scope, ScopeKind::NativeLdsWorkgroupBarrierLoop);
  ASSERT_EQ(repeated.value().manifest.sites.size(), 1u);
  EXPECT_EQ(repeated.value().manifest.sites[0].origin, AccessOrigin::GroupFlat);
  EXPECT_EQ(repeated.value().manifest.sites[0].original_offset, entry + 16);

  // Branch straight to the load on the second iteration. Only the first
  // iteration reaches it with a shared pointer.
  wire::write_u32(image, start + 44, 0xbf84fff8); // s_cbranch_scc0 load
  EXPECT_TRUE(prepare(image, target, "lds_producer_consumer", error).failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedAccess) << error.message;
}

TEST_P(ConSanTargetStatic, PreserveRealLoopBackedgesAndRejectMultipleBlockCycles) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  for (const char *name :
       {"native-25", "native-26", "native-27", "native-30", "native-31", "native-42"}) {
    SCOPED_TRACE(name);
    std::vector<uint8_t> original = test::read_fixture(test::target_fixture_path(mode, name));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<InputProgram> input =
        build_input_program(original, target, "lds_producer_consumer", error);
    ASSERT_TRUE(input.succeeded()) << error.message;
    ASSERT_TRUE(input.value().repeated);
    const AmdGpuCodeObject object(original.data(), original.size());
    const std::unique_ptr<Decoder> decoder =
        Decoder::create(default_isa_target_registry(), target.public_id);
    ASSERT_TRUE(decoder);
    const std::array entries{input.value().kernel.entry_text_offset};
    const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
        BasicBlock::build_reachable(object, *decoder, target.arch, entries);
    ASSERT_TRUE(blocks.succeeded());
    const Instruction *backedge = nullptr;
    for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
      for (const Instruction &instruction : block->instructions()) {
        const std::optional<int64_t> branch = instruction.branch_offset_bytes();
        if (branch && *branch <= -static_cast<int64_t>(instruction.size())) {
          ASSERT_EQ(backedge, nullptr);
          backedge = &instruction;
        }
      }
    }
    ASSERT_NE(backedge, nullptr);
    const FailureOr<PreparedArtifact> artifact =
        prepare(original, target, "lds_producer_consumer", error);
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    EXPECT_EQ(artifact.value().manifest.scope, ScopeKind::NativeLdsWorkgroupBarrierLoop);
    EXPECT_TRUE(validate_prepared(original, artifact.value(), error).succeeded()) << error.message;
    const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
    const Section &prepared_text = *prepared.text_sections().front();
    EXPECT_EQ(
        wire::read_u32(artifact.value().image, prepared_text.sectionOffset() + backedge->src_loc()),
        backedge->raw_encoding()[0]);
    // Redirect the real conditional backedge to the preheader. The resulting
    // multi-block cycle is outside the currently admitted single-block shape.
    const int64_t delta = (static_cast<int64_t>(input.value().kernel.entry_text_offset) -
                           static_cast<int64_t>(backedge->src_loc()) - 4) /
                          4;
    wire::write_u32(original, input.value().text_file_offset + backedge->src_loc(),
                    (backedge->raw_encoding()[0] & 0xffff0000u) | static_cast<uint16_t>(delta));
    EXPECT_TRUE(prepare(original, target, "lds_producer_consumer", error).failed());
    EXPECT_EQ(error.code, InputErrorCode::UnsupportedFlow) << error.message;
  }
}

TEST_P(ConSanTargetStatic, EquivalentMetadataEnvironmentsPreserveTargetAndAbiValidation) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  std::vector<uint8_t> original_text;
  for (const std::string_view fixture :
       {"native-1", "native-unknown-environment", "native-versioned-architecture"}) {
    SCOPED_TRACE(fixture);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, fixture));
    InputError error;
    const FailureOr<InputProgram> input =
        build_input_program(original, target, "lds_producer_consumer", error);
    ASSERT_TRUE(input.succeeded()) << error.message;
    const std::span<const uint8_t> text =
        std::span(original).subspan(input.value().text_file_offset, input.value().text_bytes);
    if (original_text.empty()) {
      original_text.assign(text.begin(), text.end());
    } else {
      EXPECT_TRUE(std::ranges::equal(original_text, text));
    }
    const FailureOr<PreparedArtifact> prepared =
        prepare(original, target, "lds_producer_consumer", error);
    ASSERT_TRUE(prepared.succeeded()) << error.message;
    util::StringDiagnostic image_error;
    ASSERT_TRUE(verify_artifact_images(prepared.value().manifest, original, prepared.value().image,
                                       image_error.emitter())
                    .succeeded())
        << image_error.message();
    if (fixture != "native-unknown-environment") {
      continue;
    }

    const std::string expected = std::string("amdgcn-amd-amdhsa-unknown-") + mode.target;
    std::vector<std::string> invalid;
    for (const std::pair<std::string_view, std::string_view> replacement :
         {std::pair{"amdgcn", "xmdgcn"},
          {"amd", "xyz"},
          {"amdhsa", "amdxsa"},
          {"unknown", "invalid"}}) {
      std::string changed = expected;
      changed.replace(changed.find(replacement.first), replacement.first.size(),
                      replacement.second);
      // Keep the MessagePack length and ELF note framing intact.
      changed.resize(expected.size(), ' ');
      invalid.push_back(std::move(changed));
    }
    invalid.push_back(std::string("amdgcn-amd-amdhsa-unknown-") + (target.id == 942   ? "gfx950"
                                                                   : target.id == 950 ? "gfx942"
                                                                   : target.id == 1100
                                                                       ? "gfx1201"
                                                                       : "gfx1100"));
    invalid.push_back(std::string("amdgcn-amd-amdhsa--") + mode.target + ":xnack+");
    invalid.push_back(std::string("amdgcn-amd-amdhsa--") + mode.target + ":xnack-");
    invalid.push_back(expected.substr(0, expected.size() - 1) + '\0');
    for (const std::string &changed : invalid) {
      SCOPED_TRACE(changed);
      ASSERT_EQ(changed.size(), expected.size());
      for (const bool prepared_image : {false, true}) {
        std::vector<uint8_t> image = prepared_image ? prepared.value().image : original;
        const std::vector<uint8_t>::iterator position =
            std::search(image.begin(), image.end(), expected.begin(), expected.end());
        ASSERT_NE(position, image.end());
        ASSERT_EQ(
            std::search(position + expected.size(), image.end(), expected.begin(), expected.end()),
            image.end());
        std::copy(changed.begin(), changed.end(), position);
        if (prepared_image) {
          Manifest manifest = prepared.value().manifest;
          manifest.prepared.sha256 = digest(image);
          ASSERT_TRUE(match_images(manifest, original, image).succeeded());
          EXPECT_TRUE(
              verify_artifact_images(manifest, original, image, image_error.emitter()).failed());
        } else {
          EXPECT_TRUE(build_input_program(image, target, "lds_producer_consumer", error).failed());
          EXPECT_NE(error.message.find("metadata"), std::string::npos);
        }
      }
    }
  }
}

TEST_P(ConSanTargetStatic, PreparedCdnaDescriptorMustAllocateItsDeclaredOrdinarySgprs) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  if (target.id != 942 && target.id != 950) {
    return;
  }
  const std::vector<uint8_t> original =
      test::read_fixture(test::target_fixture_path(mode, "native-1"));
  InputError error;
  FailureOr<PreparedArtifact> prepared = prepare(original, target, "lds_producer_consumer", error);
  ASSERT_TRUE(prepared.succeeded()) << error.message;
  PreparedArtifact &artifact = prepared.value();
  const uint64_t offset = artifact.manifest.entry.prepared_descriptor_offset + 48;
  const uint32_t resource = *wire::read_u32(artifact.image, offset);
  const uint32_t required = artifact.manifest.entry.prepared_sgprs;
  namespace kd = rocjitsu::amdhsa;
  // Test every hardware allocation granule, including rounded allocations that
  // exceed the exact metadata count. Rehash so identity checks cannot mask this.
  for (uint32_t granules = 1; granules <= 16; ++granules) {
    uint32_t changed = resource;
    RJ_AMDHSA_BITS_SET(changed, kd::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                       granules - 1);
    ASSERT_TRUE(wire::write_u32(artifact.image, offset, changed));
    artifact.manifest.prepared.sha256 = digest(artifact.image);
    util::StringDiagnostic image_error;
    ASSERT_TRUE(match_images(artifact.manifest, original, artifact.image).succeeded());
    EXPECT_EQ(
        verify_artifact_images(artifact.manifest, original, artifact.image, image_error.emitter())
            .succeeded(),
        granules * 8 >= required + 6) // Six ABI special-register tail slots.
        << "granules=" << granules << ": " << image_error.message();
  }
}

TEST_P(ConSanTargetStatic, UnreachableEntryOrDenseSitesFailBeforeArtifactPublication) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  for (const auto fixture : {"native-distant-entry", "native-dense-sites"}) {
    SCOPED_TRACE(fixture);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, fixture));
    ASSERT_FALSE(original.empty());
    InputError error;
    ASSERT_TRUE(build_input_program(original, target, "lds_producer_consumer", error).succeeded())
        << error.message;
    EXPECT_TRUE(prepare(original, target, "lds_producer_consumer", error).failed());
    EXPECT_EQ(error.code, InputErrorCode::ResourceLimit);
    EXPECT_NE(error.message.find("branch"), std::string::npos) << error.message;
    const std::string_view reason = std::string_view(fixture) == "native-distant-entry"
                                        ? "entry-prologue stub is out of branch range"
                                        : "return branch exceeds s_branch simm16";
    EXPECT_NE(error.message.find(reason), std::string::npos) << error.message;
  }
}

TEST_P(ConSanTargetStatic, AssemblyLoweringPreservesConcreteIdentityAndLoadableImages) {
  const test::TargetMode mode = GetParam();
  const TargetProfile *target = target_profile(mode.target);
  ASSERT_NE(target, nullptr);
  for (const uint32_t fixture : {1u, 2u, 3u, 4u, 6u, 11u, 12u, 13u, 14u}) {
    SCOPED_TRACE(mode.target + std::string(" native-") + std::to_string(fixture));
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, "native-" + std::to_string(fixture)));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<InputProgram> input =
        build_input_program(original, *target_profile(mode.target), "lds_producer_consumer", error);
    ASSERT_TRUE(input.succeeded()) << error.message;
    EXPECT_EQ(input.value().wave_size, mode.wave_size);
    ASSERT_FALSE(input.value().accesses.empty());
    const FailureOr<PreparedArtifact> prepared =
        prepare(original, *target_profile(mode.target), "lds_producer_consumer", error);
    ASSERT_TRUE(prepared.succeeded()) << error.message;
    EXPECT_EQ(prepared.value().manifest.target, target->id);
    EXPECT_EQ(prepared.value().manifest.wave_size, mode.wave_size);
    util::StringDiagnostic image_error;
    EXPECT_TRUE(verify_artifact_images(prepared.value().manifest, original, prepared.value().image,
                                       image_error.emitter())
                    .succeeded())
        << image_error.message();
    const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(prepared.value().manifest);
    ASSERT_TRUE(encoded.succeeded());
    const FailureOr<Manifest> decoded = decode_manifest(encoded.value());
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value(), prepared.value().manifest);
  }
}

TEST_P(ConSanTargetStatic, WorkgroupXyzPreservesDescriptorAndRejectsOtherInputModes) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  constexpr std::string_view entry = "lds_producer_consumer";
  namespace kd = rocjitsu::amdhsa;
  for (const unsigned version : {4u, 5u, 6u}) {
    for (const bool packed : {false, true}) {
      const std::string name = test::xyz_fixture_name(packed, version);
      SCOPED_TRACE(name);
      const std::vector<uint8_t> original =
          test::read_fixture(test::target_fixture_path(mode, name));
      InputError error;
      const FailureOr<InputProgram> input = build_input_program(original, target, entry, error);
      ASSERT_TRUE(input.succeeded()) << error.message;
      EXPECT_EQ(input.value().code_object_abi, version);
      const KernelDescriptorInfo &kernel = input.value().kernel;
      const uint32_t rsrc2 = kernel.descriptor.compute_pgm_rsrc2;
      EXPECT_EQ(RJ_AMDHSA_BITS_GET(rsrc2, kd::COMPUTE_PGM_RSRC2_ENABLE_VGPR_WORKITEM_ID),
                packed ? 2u : 0u);
      constexpr uint32_t xyz = kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X |
                               kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y |
                               kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z;
      EXPECT_EQ(rsrc2 & xyz, xyz);
      const FailureOr<PreparedArtifact> prepared = prepare(original, target, entry, error);
      ASSERT_TRUE(prepared.succeeded()) << error.message;
      const std::vector<uint8_t> &image = prepared.value().image;
      AmdGpuCodeObject object(image.data(), image.size());
      ASSERT_TRUE(object.is_valid());
      ASSERT_EQ(object.text_sections().size(), 1u);
      const Section &text = *object.text_sections().front();
      const std::vector<KernelDescriptorInfo> kernels = scan_kernel_descriptors(
          image, text.sectionOffset(), text.size(), text.sectionHeaderIndex());
      ASSERT_EQ(kernels.size(), 1u);
      EXPECT_EQ(kernels.front().descriptor.compute_pgm_rsrc2, rsrc2);
      EXPECT_EQ(kernels.front().descriptor.kernel_code_properties,
                kernel.descriptor.kernel_code_properties);

      const FailureOr<InputProgram> trace = build_image_entry_program(
          original, target, entry, error, {}, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
      if (target.id == 1250 && !packed) {
        ASSERT_TRUE(trace.succeeded()) << error.message;
        EXPECT_EQ(trace.value().scope, ScopeKind::ExecutionTrace);
      } else {
        EXPECT_TRUE(trace.failed());
        EXPECT_EQ(error.code, InputErrorCode::UnsupportedEntry);
      }

      const auto expect_rejected = [&](const kd::kernel_descriptor_t &descriptor) {
        std::vector<uint8_t> changed = original;
        std::memcpy(changed.data() + kernel.descriptor_file_offset, &descriptor,
                    sizeof(descriptor));
        EXPECT_TRUE(build_input_program(changed, target, entry, error).failed());
        EXPECT_EQ(error.code, InputErrorCode::UnsupportedEntry) << error.message;
      };
      for (const uint32_t toggle :
           {uint32_t{3} << kd::COMPUTE_PGM_RSRC2_ENABLE_VGPR_WORKITEM_ID_SHIFT,
            uint32_t{1} << kd::COMPUTE_PGM_RSRC2_ENABLE_VGPR_WORKITEM_ID_SHIFT,
            uint32_t{kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X},
            uint32_t{kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y},
            uint32_t{kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z},
            uint32_t{kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO}}) {
        kd::kernel_descriptor_t descriptor = kernel.descriptor;
        descriptor.compute_pgm_rsrc2 ^= toggle;
        expect_rejected(descriptor);
      }
      if (target.id == 1100 && mode.wave_size == 32) {
        kd::kernel_descriptor_t descriptor = kernel.descriptor;
        set_kernel_descriptor_user_sgpr_count(target.arch, descriptor, 12);
        expect_rejected(descriptor);
        EXPECT_EQ(error.message, "gfx1100 wave32 requires input SGPR padding");
      }
      const FailureOr<kd::MetadataDocument> metadata = kd::MetadataDocument::parse(original);
      ASSERT_TRUE(metadata.succeeded());
      const kd::MetadataValue *metadata_version = metadata.value().root().field("amdhsa.version");
      ASSERT_NE(metadata_version, nullptr);
      ASSERT_EQ(metadata_version->array.size(), 2u);
      const kd::MetadataValue &minor = metadata_version->array[1];
      ASSERT_EQ(minor.kind, kd::MetadataValue::Kind::Integer);
      ASSERT_EQ(minor.integer_bytes, 0u);
      const size_t payload_offset = metadata.value().payload().data() - original.data();

      // The assembler no longer emits V3. Keep the synthetic image's ELF ABI
      // and metadata version consistent so a missing XYZ guard admits it.
      std::vector<uint8_t> v3 = original;
      v3[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V3;
      v3[payload_offset + minor.offset] = 0;
      const FailureOr<kd::MetadataDocument> v3_metadata = kd::MetadataDocument::parse(v3);
      ASSERT_TRUE(v3_metadata.succeeded());
      ASSERT_TRUE(kd::inspect_code_object_version(v3, v3_metadata.value().root()).succeeded());
      ASSERT_TRUE(build_input_program(v3, target, entry, error).failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedEntry);
      EXPECT_EQ(error.message, "unsupported workitem or workgroup entry inputs");
    }
  }
}

TEST_P(ConSanTargetStatic, GdsAndAccumulatorAliasingAreRejectedAtTheirActualBoundaries) {
  const test::TargetMode mode = GetParam();
  const TargetProfile *target = target_profile(mode.target);
  std::vector<uint8_t> original = test::read_fixture(test::target_fixture_path(mode, "native-1"));
  InputError error;
  const FailureOr<InputProgram> input =
      build_input_program(original, *target_profile(mode.target), "lds_producer_consumer", error);
  ASSERT_TRUE(input.succeeded()) << error.message;
  if (target->arch == rocjitsu::IsaFamily::Cdna3 || target->arch == rocjitsu::IsaFamily::Cdna4 ||
      target->arch == rocjitsu::IsaFamily::Rdna3) {
    const uint64_t offset =
        input.value().text_file_offset + input.value().accesses[0].original_offset;
    std::vector<uint8_t> gds = original;
    const uint32_t word = *wire::read_u32(gds, offset);
    ASSERT_TRUE(wire::write_u32(
        gds, offset, word | (1u << (mode.wave_size == 64 && target->id < 1000 ? 16 : 17))));
    EXPECT_TRUE(
        build_input_program(gds, *target_profile(mode.target), "lds_producer_consumer", error)
            .failed());
    EXPECT_EQ(error.code, InputErrorCode::UnsupportedAccess) << error.message;
  }
  if (target->id != 942 && target->id != 950) {
    return;
  }
  FailureOr<PreparedArtifact> prepared =
      prepare(original, *target_profile(mode.target), "lds_producer_consumer", error);
  ASSERT_TRUE(prepared.succeeded()) << error.message;
  PreparedArtifact &artifact = prepared.value();
  AmdGpuCodeObject image(artifact.image.data(), artifact.image.size());
  const Section &text = *image.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels = scan_kernel_descriptors(
      artifact.image, text.sectionOffset(), text.size(), text.sectionHeaderIndex());
  ASSERT_EQ(kernels.size(), 1u);
  rocjitsu::amdhsa::kernel_descriptor_t descriptor = kernels[0].descriptor;
  namespace kd = rocjitsu::amdhsa;
  EXPECT_EQ(
      (RJ_AMDHSA_BITS_GET(descriptor.compute_pgm_rsrc3, kd::COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET) +
       1) *
          4,
      artifact.manifest.entry.prepared_vgprs);
  RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc3, kd::COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET, 0);
  std::memcpy(artifact.image.data() + kernels[0].descriptor_file_offset, &descriptor,
              sizeof(descriptor));
  artifact.manifest.prepared.sha256 = digest(artifact.image);
  util::StringDiagnostic image_error;
  EXPECT_TRUE(
      verify_artifact_images(artifact.manifest, original, artifact.image, image_error.emitter())
          .failed());
}

TEST_P(ConSanTargetStatic, HipWorkloadsMustContainQualifiedNativeLdsSites) {
  const test::TargetMode mode = GetParam();
  for (const uint32_t fixture : {1u, 2u, 3u}) {
    SCOPED_TRACE(mode.target + std::string(" HIP-") + std::to_string(fixture));
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, "hip-" + std::to_string(fixture)));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<InputProgram> input =
        build_input_program(original, *target_profile(mode.target), "lds_producer_consumer", error);
    // gfx1250 now qualifies its ordinary prefetch too, and must satisfy the
    // same read/write inventory and final preservation checks as every target.
    ASSERT_TRUE(input.succeeded()) << error.message;
    EXPECT_EQ(input.value().wave_size, mode.wave_size);
    ASSERT_FALSE(input.value().accesses.empty());
    uint32_t reads = 0, writes = 0;
    for (const NativeLdsAccess &site : input.value().accesses) {
      (site.kind == AccessKind::Read ? reads : writes)++;
    }
    EXPECT_GT(reads, 0u);
    EXPECT_EQ(writes != 0, fixture != 3);
    const FailureOr<PreparedArtifact> prepared =
        prepare(original, *target_profile(mode.target), "lds_producer_consumer", error);
    ASSERT_TRUE(prepared.succeeded()) << error.message;
    EXPECT_TRUE(validate_prepared(original, prepared.value(), error).succeeded()) << error.message;
  }
}

TEST(ConSanBoundedStatic, BindOriginalWorkgroupInputAndRejectForgedIdentityFacts) {
  for (const test::TargetMode mode : test::kTargetModes) {
    for (const char *fixture : {"native-2", "native-no-workgroup-id"}) {
      SCOPED_TRACE(mode.target);
      SCOPED_TRACE(mode.wave_size);
      SCOPED_TRACE(fixture);
      const TargetProfile &target = *target_profile(mode.target);
      const std::vector<uint8_t> original =
          test::read_fixture(test::target_fixture_path(mode, fixture));
      ASSERT_FALSE(original.empty());
      InputError error;
      const FailureOr<PreparedArtifact> artifact =
          prepare(original, target, "lds_producer_consumer", error);
      ASSERT_TRUE(artifact.succeeded()) << error.message;
      const bool identity = std::string_view(fixture) == "native-2";
      const bool ttmp =
          target.arch == rocjitsu::IsaFamily::Rdna4 || target.arch == rocjitsu::IsaFamily::Cdna5;
      const uint32_t selector = ttmp ? 117u : 15u;
      EXPECT_EQ(artifact.value().manifest.entry.workgroup_id_scalar,
                identity ? selector : UINT32_MAX);
      util::StringDiagnostic contract_error;
      const uint32_t threads = 2 * mode.wave_size + 1;
      EXPECT_EQ(plan_launch(artifact.value().manifest, {{4 * threads, 1, 1}, {threads, 1, 1}}, 8, 0)
                    .succeeded(),
                identity);
      EXPECT_TRUE(plan_launch(artifact.value().manifest, {{threads, 1, 1}, {threads, 1, 1}}, 8, 0)
                      .succeeded());
      Manifest forged = artifact.value().manifest;
      forged.entry.workgroup_id_scalar = identity ? UINT32_MAX : selector;
      ASSERT_TRUE(match_images(forged, original, artifact.value().image).succeeded());
      EXPECT_TRUE(
          verify_artifact_images(forged, original, artifact.value().image, contract_error.emitter())
              .failed());
      EXPECT_EQ(contract_error.message(),
                "artifact workgroup-X input differs from its binding facts");
    }
  }
}

TEST_P(ConSanTargetStatic, BoundedWorkgroupFixturesRetainQualifiedLdsSites) {
  const test::TargetMode mode = GetParam();
  const TargetProfile &target = *target_profile(mode.target);
  for (const char *fixture : {"group-1", "group-3", "group-4", "group-6"}) {
    SCOPED_TRACE(fixture);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, fixture));
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<PreparedArtifact> artifact =
        prepare(original, target, "lds_producer_consumer", error);
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    ASSERT_EQ(artifact.value().manifest.sites.size(), 2u);
    EXPECT_TRUE(artifact.value().manifest.barriers.empty());
    EXPECT_EQ(artifact.value().manifest.sites[0].access,
              std::string_view(fixture) == "group-4" ? AccessKind::Read : AccessKind::Write);
    EXPECT_EQ(artifact.value().manifest.sites[1].access, AccessKind::Read);
    const uint32_t threads = 2 * mode.wave_size + 1;
    const FailureOr<LaunchLayout> layout =
        plan_launch(artifact.value().manifest, {{16 * threads, 1, 1}, {threads, 1, 1}}, 128, 0);
    ASSERT_TRUE(layout.succeeded());
    EXPECT_EQ(layout.value().waves_per_workgroup, 3u);
    EXPECT_EQ(layout.value().wave_count, 48u);
    EXPECT_TRUE(verify_artifact_images(artifact.value().manifest, original, artifact.value().image)
                    .succeeded());
  }
}

INSTANTIATE_TEST_SUITE_P(ConSanTargets, ConSanTargetStatic, ::testing::ValuesIn(test::kTargetModes),
                         [](const auto &info) {
                           return std::string(info.param.target) + "Wave" +
                                  std::to_string(info.param.wave_size);
                         });

} // namespace
} // namespace rocjitsu::consan
