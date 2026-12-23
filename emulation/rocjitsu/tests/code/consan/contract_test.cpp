// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/consan/contract.h"
#include "rocjitsu/code/consan/encoding.h"
#include "rocjitsu/code/consan/target.h"
#include "rocjitsu/code/patch/kernarg_extension.h"
#include "util/diagnostic.h"
#include "util/sha256.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <string>

namespace rocjitsu::consan {
namespace {

std::string hex(const Digest &digest_bytes) {
  constexpr std::string_view kDigits = "0123456789abcdef";
  std::string result;
  for (uint8_t byte : digest_bytes) {
    result += kDigits[byte >> 4];
    result += kDigits[byte & 15];
  }
  return result;
}

TEST(ConSanDigest, OptionsIdentityNamesTheLaneBankRule) {
  EXPECT_NE(kMvpOptions.find("loop-lane-bank=ctz-mod-quota;"), std::string_view::npos);
  EXPECT_EQ(hex(mvp_options_digest()),
            "d73474949e2c1a640f8b7a5b438d4544004c7a6b99fce7e71cb3f961a76e078f");
}

TEST(ConSanDigest, LdsProfilesRetainFlatPoliciesAndTraceHasItsOwnIdentity) {
  for (const FlatPolicy policy : {FlatPolicy::Likely, FlatPolicy::Strict}) {
    for (const ScopeKind scope :
         {ScopeKind::NativeLdsNoSynchronization, ScopeKind::NativeLdsWorkgroupBarrier,
          ScopeKind::NativeLdsWorkgroupBarrierLoop}) {
      EXPECT_EQ(profile_options_digest(scope, policy), mvp_options_digest(policy));
      EXPECT_EQ(saved_flat_policy(profile_options_digest(scope, policy)), policy);
    }
    const Digest trace = profile_options_digest(ScopeKind::ExecutionTrace, policy);
    EXPECT_NE(trace, mvp_options_digest(policy));
    EXPECT_EQ(saved_flat_policy(trace), std::nullopt);
    EXPECT_EQ(trace, profile_options_digest(ScopeKind::ExecutionTrace));
  }
}

TEST(ConSanDigest, KnownAnswersIncludePaddingAndMultipleBlocks) {
  const std::array<std::pair<std::string_view, std::string_view>, 4> answers = {{
      {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
      {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
      {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
       "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
      {"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
       "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
       "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"},
  }};
  for (const auto &[input, expected] : answers) {
    util::Sha256 hash;
    hash.update(input);
    EXPECT_EQ(hex(hash.finish()), expected) << input;
  }
}

TEST(ConSanDigest, MillionBytesAndIncrementalUnalignedChunks) {
  const std::string input(1000000, 'a');
  util::Sha256 hash;
  for (size_t offset = 0; offset < input.size();) {
    const size_t count = std::min(size_t{73}, input.size() - offset);
    hash.update(input.data() + offset, count);
    offset += count;
  }
  EXPECT_EQ(hex(hash.finish()), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  EXPECT_EQ(hex(digest({reinterpret_cast<const uint8_t *>(input.data()), input.size()})),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

// Synthetic static facts exercise the new handoff only. These bytes are not a
// prepared ELF, and no test here claims compiler or GPU execution coverage.
Manifest example() {
  Manifest manifest;
  manifest.original = {.sha256 = digest(std::array<uint8_t, 256>{}), .bytes = 256};
  manifest.prepared = {.sha256 = digest(std::array<uint8_t, 1024>{}), .bytes = 1024};
  manifest.options = mvp_options_digest();
  manifest.target = 1100;
  manifest.wave_size = 32;
  manifest.code_object_abi = 5;
  manifest.original_text_bytes = 128;
  manifest.prepared_text_bytes = 768;
  manifest.entry = {.id = 0,
                    .name = "lds_producer_consumer",
                    .original_descriptor_offset = 128,
                    .prepared_descriptor_offset = 800,
                    .original_entry_offset = 0,
                    .prepared_entry_offset = 512,
                    .original_kernarg_bytes = 16,
                    .kernarg_alignment = 8,
                    .original_group_bytes = 8,
                    .prepared_group_bytes = 8,
                    .prepared_sgprs = 40,
                    .prepared_vgprs = 16};
  manifest.sites = {{.id = 0,
                     .analysis = AnalysisKind::LdsRaceDetection,
                     .access = AccessKind::Write,
                     .width = 4,
                     .original_offset = 0,
                     .original_size = 8,
                     .prepared_guest_offset = 32,
                     .prepared_guest_size = 8,
                     .probe_offset = 64,
                     .probe_size = 64,
                     .first_slot = 0},
                    {.id = 1,
                     .analysis = AnalysisKind::LdsRaceDetection,
                     .access = AccessKind::Read,
                     .width = 4,
                     .original_offset = 16,
                     .original_size = 8,
                     .prepared_guest_offset = 256,
                     .prepared_guest_size = 8,
                     .probe_offset = 288,
                     .probe_size = 64,
                     .first_slot = 4}};
  return manifest;
}

Manifest barrier_example(const TargetProfile &target, uint32_t wave_size, ScopeKind scope) {
  Manifest manifest = example();
  manifest.target = target.id;
  manifest.wave_size = wave_size;
  manifest.scope = scope;
  manifest.entry.workgroup_id_scalar = target.id == 1201 || target.id == 1250 ? 117 : 15;
  manifest.sites.back().original_offset = 64;
  const bool split = target.id == 1201 || target.id == 1250;
  manifest.barriers = {{.original_drain = 8,
                        .original_signal = 12,
                        .original_wait = split ? 16u : 12u,
                        .prepared_signal = 400,
                        .prepared_wait = split ? 404u : 400u,
                        .completion_probe = split ? 408u : 404u,
                        .probe_size = 64}};
  return manifest;
}

Manifest publication_example() {
  Manifest manifest = example();
  manifest.target = 1250;
  manifest.scope = ScopeKind::DevicePublication;
  manifest.original_text_bytes = 160;
  manifest.entry.original_descriptor_offset = 192;
  manifest.entry.workgroup_id_scalar = kWorkgroupIdTtmp9Selector;
  manifest.sites.resize(1);
  manifest.sites.front().original_offset = 32;
  manifest.publication = PublicationFacts{.atomic_offset = 100};
  return manifest;
}

TEST(ConSanBoundedLaunch, FourCompleteGroupsKeepAllPartialWaves) {
  Manifest manifest = example();
  manifest.target = 1250;
  manifest.entry.workgroup_id_scalar = 117;
  util::StringDiagnostic error;
  const FailureOr<LaunchLayout> layout =
      plan_launch(manifest, {{260, 1, 1}, {65, 1, 1}}, 8, 0, error.emitter());
  ASSERT_TRUE(layout.succeeded()) << error.message();
  EXPECT_EQ(layout.value().wave_count, 12u);
  EXPECT_EQ(layout.value().report_bytes, 64u + 12u * 576u);
}

TEST(ConSanBoundedLaunch, AllNativeTargetsKeepBoundedWorkgroupRowsAndAdmission) {
  for (const TargetProfile &target : kNativeLdsTargets) {
    for (const uint32_t wave_size : {32u, 64u}) {
      if (!supports_wave(target, wave_size)) {
        continue;
      }
      SCOPED_TRACE(target.name);
      SCOPED_TRACE(wave_size);
      Manifest manifest = example();
      manifest.target = target.id;
      manifest.wave_size = wave_size;
      manifest.entry.workgroup_id_scalar = target.id == 1201 || target.id == 1250 ? 117 : 15;
      for (const uint32_t groups : {1u, 4u, 16u}) {
        for (const uint32_t threads : {2 * wave_size, 2 * wave_size + 1}) {
          SCOPED_TRACE(groups);
          SCOPED_TRACE(threads);
          const uint32_t waves = (threads + wave_size - 1) / wave_size;
          const LaunchDimensions dimensions = {{groups * threads, 1, 1}, {threads, 1, 1}};
          util::StringDiagnostic error;
          const FailureOr<LaunchLayout> layout =
              plan_launch(manifest, dimensions, 8, 0, error.emitter());
          ASSERT_TRUE(layout.succeeded()) << error.message();
          EXPECT_EQ(layout.value().workgroup_count, groups);
          EXPECT_EQ(layout.value().waves_per_workgroup, waves);
          EXPECT_EQ(layout.value().wave_count, groups * waves);
          EXPECT_EQ(layout.value().report_bytes, 64u + groups * waves * 576u);
          const FailureOr<TransportImage> transport =
              initialize_transport(manifest, dimensions, 8, 0, 1, 0x10000, error.emitter());
          ASSERT_TRUE(transport.succeeded()) << error.message();
          for (uint32_t row = 0; row < groups * waves; ++row) {
            const size_t offset = kReportHeaderBytes + row * layout.value().row_stride;
            EXPECT_EQ(wire::read_u32(transport.value().report, offset + wire::kRowWorkgroupX),
                      row / waves);
            EXPECT_EQ(wire::read_u32(transport.value().report, offset + wire::kRowWave),
                      row % waves);
          }
        }
      }
      util::StringDiagnostic error;
      EXPECT_TRUE(
          plan_launch(manifest, {{17 * wave_size, 1, 1}, {wave_size, 1, 1}}, 8, 0, error.emitter())
              .failed());
      EXPECT_EQ(
          error.message(),
          "multi-workgroup profile requires at most 16 groups and original workgroup-X input");
      manifest.entry.workgroup_id_scalar = UINT32_MAX;
      EXPECT_TRUE(plan_launch(manifest, {{wave_size, 1, 1}, {wave_size, 1, 1}}, 8, 0).succeeded());
      EXPECT_TRUE(
          plan_launch(manifest, {{4 * wave_size, 1, 1}, {wave_size, 1, 1}}, 8, 0, error.emitter())
              .failed());
      EXPECT_EQ(
          error.message(),
          "multi-workgroup profile requires at most 16 groups and original workgroup-X input");
    }
  }
}

TEST(ConSanBoundedLaunch, ValidateAllRowsDimensionsIdentityAndBudgetsBeforeAllocation) {
  Manifest manifest = example();
  manifest.target = 1250;
  manifest.entry.workgroup_id_scalar = 117;
  util::StringDiagnostic error;
  for (const uint32_t groups : {1u, 4u, 16u}) {
    const LaunchDimensions dimensions{{65 * groups, 1, 1}, {65, 1, 1}};
    const FailureOr<LaunchLayout> layout = plan_launch(manifest, dimensions, 8, 0, error.emitter());
    ASSERT_TRUE(layout.succeeded()) << error.message();
    EXPECT_EQ(layout.value().workgroup_count, groups);
    EXPECT_EQ(layout.value().waves_per_workgroup, 3u);
    EXPECT_EQ(layout.value().wave_count, 3 * groups);
    const FailureOr<TransportImage> transport =
        initialize_transport(manifest, dimensions, 8, 0, 1, 0x10000, error.emitter());
    ASSERT_TRUE(transport.succeeded()) << error.message();
    for (uint32_t row = 0; row < 3 * groups; ++row) {
      const size_t offset = kReportHeaderBytes + row * layout.value().row_stride;
      EXPECT_EQ(wire::read_u32(transport.value().report, offset + wire::kRowWave), row % 3);
      EXPECT_EQ(wire::read_u32(transport.value().report, offset + wire::kRowWorkgroupX), row / 3);
      EXPECT_EQ(wire::read_u32(transport.value().report, offset + wire::kRowStatus), 0u);
    }
    ContractLimits limits;
    limits.report_bytes = layout.value().report_bytes;
    EXPECT_TRUE(plan_launch(manifest, dimensions, 8, 0, error.emitter(), limits).succeeded());
    --limits.report_bytes;
    EXPECT_TRUE(plan_launch(manifest, dimensions, 8, 0, error.emitter(), limits).failed());
    EXPECT_EQ(error.message(), "report or wrapper extent exceeds budget");
  }
  for (const LaunchDimensions dimensions : {LaunchDimensions{{0, 1, 1}, {65, 1, 1}},
                                            {{65, 1, 1}, {0, 1, 1}},
                                            {{65 * 17, 1, 1}, {65, 1, 1}},
                                            {{261, 1, 1}, {65, 1, 1}},
                                            {{260, 2, 1}, {65, 1, 1}},
                                            {{260, 1, 2}, {65, 1, 1}},
                                            {{260, 1, 1}, {65, 2, 1}},
                                            {{260, 1, 1}, {65, 1, 2}},
                                            {{UINT32_MAX, 1, 1}, {65, 1, 1}},
                                            {{UINT32_MAX, 1, 1}, {UINT32_MAX, 1, 1}},
                                            {{1025, 1, 1}, {1025, 1, 1}}}) {
    EXPECT_TRUE(plan_launch(manifest, dimensions, 8, 0, error.emitter()).failed());
    EXPECT_EQ(
        error.message(),
        dimensions.grid[0] == 65 * 17 && dimensions.workgroup[0] == 65
            ? "multi-workgroup profile requires at most 16 groups and original workgroup-X input"
            : "capture requires complete bounded 1D workgroups and no private segment");
  }
  manifest.entry.workgroup_id_scalar = UINT32_MAX;
  EXPECT_TRUE(plan_launch(manifest, {{65, 1, 1}, {65, 1, 1}}, 8, 0).succeeded());
  EXPECT_TRUE(plan_launch(manifest, {{260, 1, 1}, {65, 1, 1}}, 8, 0, error.emitter()).failed());
  EXPECT_EQ(error.message(),
            "multi-workgroup profile requires at most 16 groups and original workgroup-X input");
  manifest.entry.workgroup_id_scalar = 117;
  manifest.target = 1201;
  EXPECT_TRUE(plan_launch(manifest, {{260, 1, 1}, {65, 1, 1}}, 8, 0, error.emitter()).succeeded());
}

TEST(ConSanBoundedLaunch, DefaultReportCapNeverReducesQuotasOrSamplesWorkgroups) {
  Manifest manifest = example();
  manifest.target = 1250;
  manifest.entry.workgroup_id_scalar = 117;
  manifest.original.bytes = 65536;
  manifest.original_text_bytes = 16384;
  manifest.entry.original_descriptor_offset = 32768;
  manifest.prepared.bytes = 1048576;
  manifest.prepared_text_bytes = 262144;
  manifest.entry.prepared_descriptor_offset = 524288;
  manifest.sites.clear();
  for (uint32_t site = 0; site < 1024; ++site) {
    manifest.sites.push_back({.id = site,
                              .analysis = AnalysisKind::LdsRaceDetection,
                              .width = 4,
                              .original_offset = uint64_t{site} * 8,
                              .original_size = 8,
                              .prepared_guest_offset = uint64_t{site} * 128,
                              .prepared_guest_size = 8,
                              .probe_offset = uint64_t{site} * 128 + 16,
                              .probe_size = 64,
                              .first_slot = site * kAddressGroupsPerSite});
  }
  ASSERT_TRUE(validate_manifest(manifest).succeeded());
  util::StringDiagnostic error;
  EXPECT_TRUE(plan_launch(manifest, {{16384, 1, 1}, {1024, 1, 1}}, 8, 0, error.emitter()).failed());
  EXPECT_EQ(error.message(), "report or wrapper extent exceeds budget");
  EXPECT_EQ(manifest.sites.size(), 1024u);
  EXPECT_EQ(kAddressGroupsPerSite, 4u);
}

TEST(ConSanBoundedLaunch, ProbeRowOffsetsCannotWrapWhenSoftwareBudgetsAreRaised) {
  Manifest manifest = example();
  manifest.target = 1250;
  manifest.entry.workgroup_id_scalar = 117;
  manifest.original.bytes = 2 * 1024 * 1024;
  manifest.original_text_bytes = 1024 * 1024;
  manifest.entry.original_descriptor_offset = 1024 * 1024;
  manifest.prepared.bytes = 32 * 1024 * 1024;
  manifest.prepared_text_bytes = 16 * 1024 * 1024;
  manifest.entry.prepared_descriptor_offset = 24 * 1024 * 1024;
  manifest.sites.clear();
  for (uint32_t site = 0; site < 65536; ++site) {
    manifest.sites.push_back({.id = site,
                              .analysis = AnalysisKind::LdsRaceDetection,
                              .width = 4,
                              .original_offset = uint64_t{site} * 8,
                              .original_size = 8,
                              .prepared_guest_offset = uint64_t{site} * 128,
                              .prepared_guest_size = 8,
                              .probe_offset = uint64_t{site} * 128 + 16,
                              .probe_size = 64,
                              .first_slot = site * kAddressGroupsPerSite});
  }
  ASSERT_TRUE(validate_manifest(manifest).succeeded());
  ContractLimits limits;
  limits.report_bytes = UINT64_MAX;
  util::StringDiagnostic error;
  EXPECT_TRUE(
      plan_launch(manifest, {{16384, 1, 1}, {1024, 1, 1}}, 8, 0, error.emitter(), limits).failed());
  EXPECT_EQ(error.message(), "report or wrapper extent exceeds budget");
}

Manifest trace_example() {
  Manifest manifest = example();
  manifest.scope = ScopeKind::ExecutionTrace;
  manifest.options = profile_options_digest(manifest.scope);
  manifest.target = 1250;
  manifest.entry.workgroup_id_scalar = kWorkgroupIdTtmp9Selector;
  manifest.entry.original_group_bytes = manifest.entry.prepared_group_bytes = 0;
  manifest.sites.clear();
  manifest.boundaries = {{.kind = BoundaryKind::Entry,
                          .original_offset = 0,
                          .prepared_guest_offset = 512,
                          .prepared_guest_size = 0,
                          .probe_offset = 64,
                          .probe_size = 64},
                         {.kind = BoundaryKind::Exit,
                          .original_offset = 64,
                          .prepared_guest_offset = 640,
                          .prepared_guest_size = 4,
                          .probe_offset = 288,
                          .probe_size = 64}};
  return manifest;
}

TEST(ConSanDualRangeContract, RoundTripPreservesElementIndicesAndRejectsInvalidRecipes) {
  for (const LdsRangeShape shape : {LdsRangeShape::Dual, LdsRangeShape::DualStride64}) {
    for (const uint32_t width : {4u, 8u}) {
      Manifest manifest = example();
      manifest.sites[0].width = width;
      manifest.sites[0].lds_ranges = {.shape = shape, .offset0 = 255, .offset1 = 3};
      const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest);
      ASSERT_TRUE(encoded.succeeded());
      const FailureOr<Manifest> decoded = decode_manifest(encoded.value());
      ASSERT_TRUE(decoded.succeeded());
      EXPECT_EQ(decoded.value(), manifest);
      EXPECT_EQ(decoded.value().sites[0].lds_ranges.byte_offset(0, width),
                255u * width * (shape == LdsRangeShape::DualStride64 ? 64u : 1u));
    }
  }
  Manifest manifest = example();
  manifest.sites[0].lds_ranges = {.shape = LdsRangeShape::Single, .offset1 = 1};
  EXPECT_TRUE(encode_manifest(manifest).failed());
  manifest.sites[0].lds_ranges = {.shape = static_cast<LdsRangeShape>(0xff)};
  EXPECT_TRUE(encode_manifest(manifest).failed());
  manifest.sites[0].lds_ranges = {.shape = LdsRangeShape::Dual};
  for (const uint32_t width : {2u, 16u}) {
    manifest.sites[0].width = width;
    EXPECT_TRUE(encode_manifest(manifest).failed());
  }
}

TEST(ConSanExecutionTraceContract, OwnsBoundaryFactsAndPlansEveryWorkgroupRow) {
  const Manifest manifest = trace_example();
  EXPECT_NE(manifest.options, mvp_options_digest());
  const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest);
  ASSERT_TRUE(encoded.succeeded());
  const FailureOr<Manifest> decoded = decode_manifest(encoded.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), manifest);
  const LaunchDimensions dimensions = {.grid = {512, 1, 1}, .workgroup = {32, 1, 1}};
  const FailureOr<LaunchLayout> layout = plan_launch(manifest, dimensions, 0, 0);
  ASSERT_TRUE(layout.succeeded());
  EXPECT_EQ(layout.value().wave_count, 16u);
  EXPECT_EQ(layout.value().row_stride, kRowHeaderBytes);
  EXPECT_EQ(layout.value().report_bytes, kReportHeaderBytes + 16u * kRowHeaderBytes);
  const FailureOr<TransportImage> transport =
      initialize_transport(manifest, dimensions, 0, 0, 17, 0x10000);
  ASSERT_TRUE(transport.succeeded());
  for (uint32_t row = 0; row < 16; ++row) {
    const size_t offset = kReportHeaderBytes + row * kRowHeaderBytes;
    EXPECT_EQ(wire::read_u32(transport.value().report, offset + wire::kRowStatus), 0u);
    EXPECT_EQ(wire::read_u32(transport.value().report, offset + wire::kTraceRowEntries), 0u);
    EXPECT_EQ(wire::read_u32(transport.value().report, offset + wire::kTraceRowExits), 0u);
  }
}

TEST(ConSanExecutionTraceContract, TargetCapabilitiesBoundTraceWaveModes) {
  for (const TargetProfile &target : kNativeLdsTargets) {
    for (const uint32_t wave : {32u, 64u}) {
      SCOPED_TRACE(target.name);
      SCOPED_TRACE(wave);
      Manifest manifest = trace_example();
      manifest.target = target.id;
      manifest.wave_size = wave;
      manifest.entry.workgroup_id_scalar =
          target.id == 1201 || target.id == 1250 ? kWorkgroupIdTtmp9Selector : 15u;
      EXPECT_EQ(validate_manifest(manifest).succeeded(), supports_execution_trace(target, wave));
    }
    TargetProfile disabled = target;
    disabled.execution_trace = false;
    EXPECT_FALSE(supports_execution_trace(disabled, target.default_wave_size));
  }
}

TEST(ConSanExecutionTraceContract, ProfilesAndBoundaryMappingsCannotBeInterchanged) {
  Manifest manifest = trace_example();
  manifest.options = mvp_options_digest();
  EXPECT_TRUE(validate_manifest(manifest).failed());
  manifest = trace_example();
  manifest.sites = example().sites;
  EXPECT_TRUE(validate_manifest(manifest).failed());
  manifest = trace_example();
  manifest.flat_exclusions = {
      {.original_offset = 32, .original_size = 12, .reason = FlatExclusionReason::Unresolved}};
  EXPECT_TRUE(validate_manifest(manifest).failed());
  manifest = trace_example();
  manifest.boundaries.erase(manifest.boundaries.begin());
  EXPECT_TRUE(validate_manifest(manifest).failed());
  manifest = trace_example();
  manifest.boundaries.push_back(manifest.boundaries.back());
  EXPECT_TRUE(validate_manifest(manifest).failed());
  manifest = trace_example();
  manifest.boundaries.back().probe_offset = manifest.prepared_text_bytes;
  EXPECT_TRUE(validate_manifest(manifest).failed());
  manifest = example();
  manifest.boundaries = trace_example().boundaries;
  EXPECT_TRUE(validate_manifest(manifest).failed());
}

TEST(ConSanExecutionTraceContract, RejectsAddressGroupQuotaOverride) {
  Manifest manifest = trace_example();
  manifest.address_groups_per_site = 8;
  util::StringDiagnostic error;
  EXPECT_TRUE(encode_manifest(manifest, error.emitter()).failed());
  EXPECT_EQ(error.message(), "execution trace does not support an address group quota override");
}

TEST(ConSanExecutionTraceContract, BoundsCompleteWorkgroupsAndTheExactReportBudget) {
  const Manifest manifest = trace_example();
  const LaunchDimensions largest = {.grid = {512 * 64, 1, 1}, .workgroup = {64, 1, 1}};
  const FailureOr<LaunchLayout> layout = plan_launch(manifest, largest, 0, 0);
  ASSERT_TRUE(layout.succeeded());
  EXPECT_EQ(layout.value().wave_count, 1024u);
  EXPECT_EQ(layout.value().report_bytes, 65600u);
  ContractLimits limits;
  limits.report_bytes = layout.value().report_bytes;
  EXPECT_TRUE(plan_launch(manifest, largest, 0, 0, {}, limits).succeeded());
  --limits.report_bytes;
  EXPECT_TRUE(plan_launch(manifest, largest, 0, 0, {}, limits).failed());
  for (const LaunchDimensions dimensions :
       {LaunchDimensions{{513 * 64, 1, 1}, {64, 1, 1}}, LaunchDimensions{{65, 1, 1}, {64, 1, 1}},
        LaunchDimensions{{32, 2, 1}, {32, 2, 1}}, LaunchDimensions{}}) {
    EXPECT_TRUE(plan_launch(manifest, dimensions, 0, 0).failed());
  }
  EXPECT_TRUE(plan_launch(example(), largest, 8, 0).failed());
}

class ConSanContract : public ::testing::Test {
protected:
  void SetUp() override {
    const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(example(), error_.emitter());
    ASSERT_TRUE(encoded.succeeded()) << error_.message();
    bytes_ = encoded.value();
  }

  static constexpr size_t kHeader = 64;
  static constexpr size_t kEntry = kHeader + 144;

  void put32(size_t offset, uint32_t value) {
    ASSERT_LE(offset + 4, bytes_.size());
    for (size_t index = 0; index < 4; ++index) {
      bytes_[offset + index] = static_cast<uint8_t>(value >> (index * 8));
    }
  }

  void rehash() {
    const Digest checksum = digest(std::span<const uint8_t>(bytes_).subspan(kHeader));
    std::copy(checksum.begin(), checksum.end(), bytes_.begin() + 32);
  }

  void reframe() {
    const uint64_t payload_bytes = bytes_.size() - kHeader;
    put32(24, static_cast<uint32_t>(payload_bytes));
    put32(28, static_cast<uint32_t>(payload_bytes >> 32));
    rehash();
  }

  size_t quota_offset() const { return kEntry + 92 + example().entry.name.size(); }
  size_t count_offset() const { return quota_offset() + 4; }
  size_t site_offset() const { return count_offset() + 4; }

  util::StringDiagnostic error_;
  std::vector<uint8_t> bytes_;
};

TEST_F(ConSanContract, UnspecifiedSiteAnalysisCannotBecomeValidFacts) {
  Manifest manifest = example();
  const SiteFacts unspecified;
  EXPECT_EQ(unspecified.analysis, AnalysisKind::Invalid);
  manifest.sites.front().analysis = unspecified.analysis;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid site identity, mapping or address group");
  EXPECT_TRUE(encode_manifest(manifest, error_.emitter()).failed());
}

TEST_F(ConSanContract, OwningFactsRoundTripIsCanonicalAndLittleEndian) {
  const Manifest original = example();
  const FailureOr<Manifest> decoded = decode_manifest(bytes_, error_.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error_.message();
  EXPECT_EQ(decoded.value(), original);
  const FailureOr<std::vector<uint8_t>> reencoded = encode_manifest(decoded.value());
  ASSERT_TRUE(reencoded.succeeded());
  EXPECT_EQ(reencoded.value(), bytes_);
  EXPECT_EQ(bytes_.size(), 64u + 144u + 92u + original.entry.name.size() + 8u + 2u * 68u + 8u);
  // gfx1100 is encoded as the integer 1100, after the two image identities
  // and the options digest. This also pins the independently specified layout.
  EXPECT_EQ(bytes_[64 + 112], 0x4c);
  EXPECT_EQ(bytes_[64 + 113], 0x04);
  EXPECT_EQ(bytes_[64 + 114], 0);
  EXPECT_EQ(wire::read_u32(bytes_, quota_offset()), original.address_groups_per_site);
  bytes_.assign(bytes_.size(), 0xa5);
  EXPECT_EQ(decoded.value(), original);
}

TEST_F(ConSanContract, SemanticCodeObjectVersionsRoundTripWithoutElfAbiBytes) {
  for (const uint32_t abi : {3u, 4u, 5u, 6u}) {
    SCOPED_TRACE(abi);
    Manifest manifest = example();
    manifest.code_object_abi = abi;
    const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
    ASSERT_TRUE(encoded.succeeded()) << error_.message();
    const FailureOr<Manifest> decoded = decode_manifest(encoded.value(), error_.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error_.message();
    EXPECT_EQ(decoded.value(), manifest);
    EXPECT_EQ(decoded.value().code_object_abi, abi);
  }
  for (const uint32_t abi : {0u, 2u, 7u, UINT32_MAX}) {
    SCOPED_TRACE(abi);
    Manifest manifest = example();
    manifest.code_object_abi = abi;
    EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
    EXPECT_TRUE(encode_manifest(manifest, error_.emitter()).failed());
    // Two image identities, options, target and wave precede the ABI field.
    put32(kHeader + 120, abi);
    rehash();
    EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  }
}

TEST_F(ConSanContract, RequiredWorkgroupShapeSurvivesEncodingAndConstrainsLaunches) {
  Manifest manifest = example();
  manifest.entry.required_workgroup_size = {64, 1, 1};
  const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
  ASSERT_TRUE(encoded.succeeded()) << error_.message();
  const FailureOr<Manifest> decoded = decode_manifest(encoded.value(), error_.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error_.message();
  EXPECT_EQ(decoded.value(), manifest);
  EXPECT_TRUE(plan_launch(decoded.value(), {{64, 1, 1}, {64, 1, 1}}, 8, 0).succeeded());
  EXPECT_TRUE(plan_launch(decoded.value(), {{32, 1, 1}, {32, 1, 1}}, 8, 0).failed());
  for (const std::array<uint32_t, 3> shape :
       {std::array<uint32_t, 3>{0, 1, 1}, {64, 64, 1}, {UINT32_MAX, 2, 1}}) {
    manifest.entry.required_workgroup_size = shape;
    EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
    EXPECT_TRUE(encode_manifest(manifest, error_.emitter()).failed());
  }
}

TEST_F(ConSanContract, PublicationWorkgroupMetadataMustPermitOneCompleteTwoWaveGroup) {
  for (const uint32_t wave_size : {32u, 64u}) {
    SCOPED_TRACE(wave_size);
    Manifest manifest = publication_example();
    manifest.wave_size = wave_size;
    if (wave_size == 64) {
      manifest.target = 1201;
      manifest.publication->version = 1;
    }
    const uint32_t threads = 2 * wave_size;
    manifest.entry.maximum_workgroup_size = threads;
    const std::array<uint32_t, 3> workgroup = {threads, 1, 1};
    const LaunchDimensions launch = {.grid = workgroup, .workgroup = workgroup};
    for (const std::array<uint32_t, 3> &shape : {std::array<uint32_t, 3>{}, workgroup}) {
      manifest.entry.required_workgroup_size = shape;
      const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
      ASSERT_TRUE(encoded.succeeded()) << error_.message();
      const FailureOr<Manifest> decoded = decode_manifest(encoded.value(), error_.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error_.message();
      EXPECT_EQ(decoded.value(), manifest);
      const FailureOr<LaunchLayout> layout = plan_launch(decoded.value(), launch, 8, 0);
      ASSERT_TRUE(layout.succeeded());
      EXPECT_EQ(layout.value().wave_count, 2u);
    }

    manifest.entry.required_workgroup_size = {};
    EXPECT_TRUE(plan_launch(manifest, {{wave_size, 1, 1}, {wave_size, 1, 1}}, 8, 0).failed());
    EXPECT_TRUE(plan_launch(manifest, {{2 * threads, 1, 1}, workgroup}, 8, 0).failed());
    const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
    ASSERT_TRUE(encoded.succeeded()) << error_.message();

    struct Case {
      uint32_t maximum;
      std::array<uint32_t, 3> required;
    };
    const std::string wrong_geometry = "device publication requires metadata permitting a " +
                                       std::to_string(threads) + "x1x1 workgroup";
    for (const Case &test : {Case{.maximum = wave_size, .required = {}},
                             Case{.maximum = 2 * threads, .required = {2 * threads, 1, 1}},
                             Case{.maximum = threads, .required = {wave_size, 2, 1}}}) {
      SCOPED_TRACE(test.maximum);
      manifest.entry.maximum_workgroup_size = test.maximum;
      manifest.entry.required_workgroup_size = test.required;
      EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
      EXPECT_EQ(error_.message(), wrong_geometry);
      EXPECT_TRUE(encode_manifest(manifest, error_.emitter()).failed());
      bytes_ = encoded.value();
      put32(quota_offset() - 5 * sizeof(uint32_t), test.maximum);
      for (size_t axis = 0; axis < test.required.size(); ++axis) {
        put32(quota_offset() - (3 - axis) * sizeof(uint32_t), test.required[axis]);
      }
      rehash();
      EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
      EXPECT_EQ(error_.message(), wrong_geometry);
    }
  }
}

TEST_F(ConSanContract, PublicationRejectsTransferIssuedBeforeTheAtomicAndCompletedAfterIt) {
  Manifest manifest = publication_example();
  const FailureOr<std::vector<uint8_t>> native = encode_manifest(manifest, error_.emitter());
  ASSERT_TRUE(native.succeeded()) << error_.message();
  ASSERT_TRUE(decode_manifest(native.value(), error_.emitter()).succeeded()) << error_.message();

  SiteFacts &site = manifest.sites.front();
  site.origin = AccessOrigin::AsyncToLds;
  site.original_size = site.prepared_guest_size = 12;
  site.original_completion_wait = 140;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "device publication requires native LDS sites");
  EXPECT_TRUE(encode_manifest(manifest, error_.emitter()).failed());

  const uint64_t atomic_offset = manifest.publication->atomic_offset;
  manifest.scope = ScopeKind::NativeLdsNoSynchronization;
  manifest.publication.reset();
  const FailureOr<std::vector<uint8_t>> ordinary = encode_manifest(manifest, error_.emitter());
  ASSERT_TRUE(ordinary.succeeded()) << error_.message();
  bytes_ = ordinary.value();
  put32(kHeader + 124, static_cast<uint32_t>(ScopeKind::DevicePublication));
  const size_t table = bytes_.size();
  bytes_.resize(table + 12);
  ASSERT_TRUE(wire::write_u64(bytes_, table, atomic_offset));
  reframe();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "device publication requires native LDS sites");
}

TEST_F(ConSanContract, CheckedPublicationStoreRangeMustCoverAB32) {
  Manifest manifest = publication_example();
  PublicationFacts &publication = *manifest.publication;
  publication.possible_stores = {140};
  for (uint32_t version : {kPublicationProofVersion, kPublicationOutcomeProofVersion}) {
    SCOPED_TRACE(version);
    publication.version = version;
    publication.store_base_argument = 8;
    publication.store_extent = 4;
    const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
    ASSERT_TRUE(encoded.succeeded()) << error_.message();
    const FailureOr<Manifest> decoded = decode_manifest(encoded.value(), error_.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error_.message();
    EXPECT_EQ(decoded.value(), manifest);

    // The extent is followed by the single store PC.
    const size_t extent_offset = encoded.value().size() - sizeof(uint64_t) - sizeof(uint32_t);
    ASSERT_EQ(wire::read_u32(encoded.value(), extent_offset), 4u);
    for (uint32_t extent : {1u, 2u, 3u}) {
      SCOPED_TRACE(extent);
      publication.store_extent = extent;
      EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
      EXPECT_EQ(error_.message(), "invalid publication store bounds");
      EXPECT_TRUE(encode_manifest(manifest, error_.emitter()).failed());

      bytes_ = encoded.value();
      put32(extent_offset, extent);
      rehash();
      EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
      EXPECT_EQ(error_.message(), "invalid publication store bounds");
    }

    publication.store_extent = 0;
    publication.store_base_argument = 0;
    EXPECT_TRUE(encode_manifest(manifest, error_.emitter()).succeeded()) << error_.message();
  }

  // Version 1 bounds are never trusted by replay. Keep their existing decoding.
  publication.version = 1;
  publication.store_extent = 1;
  publication.store_base_argument = 8;
  const FailureOr<std::vector<uint8_t>> legacy = encode_manifest(manifest, error_.emitter());
  ASSERT_TRUE(legacy.succeeded()) << error_.message();
  const FailureOr<Manifest> legacy_decoded = decode_manifest(legacy.value(), error_.emitter());
  ASSERT_TRUE(legacy_decoded.succeeded()) << error_.message();
  EXPECT_EQ(legacy_decoded.value(), manifest);
}

TEST_F(ConSanContract, EveryTruncatedPrefixAndTrailingBytesAreRejected) {
  for (size_t size = 0; size < bytes_.size(); ++size) {
    EXPECT_TRUE(decode_manifest(std::span<const uint8_t>(bytes_).first(size)).failed()) << size;
  }
  bytes_.push_back(0);
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid static-facts framing");
}

TEST_F(ConSanContract, WrongContractAndDigestAreDistinctFailures) {
  bytes_[8] ^= 1;
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "producer contract mismatch");
  bytes_[8] ^= 1;
  bytes_.back() ^= 1;
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "static-facts digest mismatch");
}

TEST_F(ConSanContract, TruncatedPayloadsWithValidFramingStillFailAtTheFactsReader) {
  const std::vector<uint8_t> saved = bytes_;
  for (size_t size = kHeader; size < saved.size(); ++size) {
    bytes_.assign(saved.begin(), saved.begin() + size);
    reframe();
    EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed()) << size;
    EXPECT_EQ(error_.message(), size < site_offset() ? "truncated or oversized static facts"
                                                     : "site count disagrees with extent")
        << size;
  }
}

TEST_F(ConSanContract, EnvelopeLengthsCannotWrapAndMagicIsRequired) {
  const std::vector<uint8_t> saved = bytes_;
  put32(24, std::numeric_limits<uint32_t>::max());
  put32(28, std::numeric_limits<uint32_t>::max());
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid static-facts framing");
  bytes_ = saved;
  bytes_[0] ^= 1;
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid static-facts framing");
}

TEST_F(ConSanContract, MetadataBudgetIsInclusiveAndCheckedBeforeParsing) {
  ContractLimits limits;
  limits.metadata_bytes = bytes_.size();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter(), limits).succeeded());
  EXPECT_TRUE(encode_manifest(example(), error_.emitter(), limits).succeeded());
  --limits.metadata_bytes;
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter(), limits).failed());
  EXPECT_EQ(error_.message(), "static facts exceed metadata budget");
  EXPECT_TRUE(encode_manifest(example(), error_.emitter(), limits).failed());
  EXPECT_EQ(error_.message(), "static facts exceed metadata budget");
}

TEST_F(ConSanContract, CountAndStringLengthsCannotCauseUnboundedAllocation) {
  put32(count_offset(), std::numeric_limits<uint32_t>::max());
  rehash();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "site count exceeds budget");
  put32(count_offset(), 1);
  rehash();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "boundary count disagrees with extent");
  put32(kEntry + 4, std::numeric_limits<uint32_t>::max());
  rehash();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
}

TEST_F(ConSanContract, SampledTablesRejectChecksumValidTruncationAndEnforceSharedSiteBudget) {
  Manifest facts = example();
  facts.site_selection = {.stride = 2, .offset = 0};
  facts.excluded_sites = {{.original_offset = facts.sites.back().original_offset,
                           .original_size = facts.sites.back().original_size}};
  facts.sites.pop_back();
  const FailureOr<std::vector<uint8_t>> sampled = encode_manifest(facts, error_.emitter());
  ASSERT_TRUE(sampled.succeeded()) << error_.message();

  // Four u32 fields (tag, stride, offset, count), then one offset/size pair.
  const size_t table = sampled.value().size() - (4 * 4 + 8 + 4);
  for (size_t size = table + 4; size < sampled.value().size(); ++size) {
    SCOPED_TRACE(size - table);
    bytes_ = sampled.value();
    bytes_.resize(size);
    reframe();
    EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
    EXPECT_EQ(error_.message(), "invalid static selection extent");
  }

  // Use the full table so only the site budget, rather than truncation, fails.
  ContractLimits limits;
  limits.sites = 1;
  EXPECT_TRUE(decode_manifest(sampled.value(), error_.emitter(), limits).failed());
  EXPECT_EQ(error_.message(), "invalid static selection extent");
  limits.sites = 2;
  const FailureOr<Manifest> decoded = decode_manifest(sampled.value(), error_.emitter(), limits);
  ASSERT_TRUE(decoded.succeeded()) << error_.message();
  EXPECT_EQ(decoded.value(), facts);

  facts.flat_exclusions = {{32, 8, FlatExclusionReason::Unresolved}};
  const FailureOr<std::vector<uint8_t>> combined = encode_manifest(facts, error_.emitter());
  ASSERT_TRUE(combined.succeeded()) << error_.message();
  EXPECT_TRUE(decode_manifest(combined.value(), error_.emitter(), limits).failed());
  EXPECT_EQ(error_.message(), "invalid FLAT exclusion table");
  limits.sites = 3;
  const FailureOr<Manifest> both = decode_manifest(combined.value(), error_.emitter(), limits);
  ASSERT_TRUE(both.succeeded()) << error_.message();
  EXPECT_EQ(both.value(), facts);

  bytes_ = combined.value();
  bytes_.pop_back();
  reframe();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter(), limits).failed());
  EXPECT_EQ(error_.message(), "invalid FLAT exclusion table");
}

TEST_F(ConSanContract, ValidChecksumDoesNotBypassRequiredMappings) {
  // A prepared guest size of zero is missing; offset zero itself is legal.
  put32(site_offset() + 48, 0);
  rehash();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid site identity, mapping or address group");
}

TEST_F(ConSanContract, BarrierFormsRoundTripAcrossEveryNativeTargetWaveAndScope) {
  for (const TargetProfile &target : kNativeLdsTargets) {
    for (const uint32_t wave_size : {32u, 64u}) {
      for (const ScopeKind scope :
           {ScopeKind::NativeLdsWorkgroupBarrier, ScopeKind::NativeLdsWorkgroupBarrierLoop}) {
        SCOPED_TRACE(target.name);
        SCOPED_TRACE(wave_size);
        SCOPED_TRACE(static_cast<uint32_t>(scope));
        Manifest manifest = barrier_example(target, wave_size, scope);
        if (!supports_wave(target, wave_size)) {
          EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
          EXPECT_EQ(error_.message(), "empty image or unsupported target, ABI, scope or options");
          continue;
        }
        const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
        ASSERT_TRUE(encoded.succeeded()) << error_.message();
        const FailureOr<Manifest> decoded = decode_manifest(encoded.value(), error_.emitter());
        ASSERT_TRUE(decoded.succeeded()) << error_.message();
        EXPECT_EQ(decoded.value(), manifest);
        for (const uint32_t threads : {2 * wave_size, 2 * wave_size + 1}) {
          for (const uint32_t groups : {1u, 4u}) {
            SCOPED_TRACE(threads);
            SCOPED_TRACE(groups);
            const LaunchDimensions dimensions = {{groups * threads, 1, 1}, {threads, 1, 1}};
            const FailureOr<LaunchLayout> layout =
                plan_launch(decoded.value(), dimensions, 8, 0, error_.emitter());
            ASSERT_TRUE(layout.succeeded()) << error_.message();
            const uint32_t waves = (threads + wave_size - 1) / wave_size;
            EXPECT_EQ(layout.value().workgroup_count, groups);
            EXPECT_EQ(layout.value().waves_per_workgroup, waves);
            EXPECT_EQ(layout.value().wave_count, groups * waves);
            EXPECT_EQ(layout.value().row_stride, report_row_bytes(manifest.sites.size(), true));
          }
        }
        EXPECT_TRUE(
            plan_launch(manifest, {{wave_size, 1, 1}, {wave_size, 1, 1}}, 8, 0, error_.emitter())
                .failed());
        EXPECT_EQ(error_.message(), "barrier profile requires at least two waves per workgroup");
      }
    }
  }
}

TEST_F(ConSanContract, BarrierGroupsCanEndExactlyAtTheOriginalTextBoundary) {
  for (const TargetProfile &target : kNativeLdsTargets) {
    for (const uint32_t wave_size : {32u, 64u}) {
      if (!supports_wave(target, wave_size)) {
        continue;
      }
      SCOPED_TRACE(target.name);
      SCOPED_TRACE(wave_size);
      Manifest manifest =
          barrier_example(target, wave_size, ScopeKind::NativeLdsWorkgroupBarrierLoop);
      BarrierFacts &barrier = manifest.barriers.front();
      const bool split = target.id == 1201 || target.id == 1250;
      barrier.original_drain = manifest.original_text_bytes - (split ? 12 : 8);
      barrier.original_signal = barrier.original_drain + 4;
      barrier.original_wait = manifest.original_text_bytes - 4;
      const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
      ASSERT_TRUE(encoded.succeeded()) << error_.message();
      const FailureOr<Manifest> decoded = decode_manifest(encoded.value(), error_.emitter());
      ASSERT_TRUE(decoded.succeeded()) << error_.message();
      EXPECT_EQ(decoded.value(), manifest);
    }
  }
}

TEST_F(ConSanContract, TransferCompletionCanShareOnlyALegacyBarrierDrain) {
  for (const auto origin : {AccessOrigin::TensorToLds, AccessOrigin::TensorFromLds,
                            AccessOrigin::AsyncToLds, AccessOrigin::DirectToLds}) {
    SCOPED_TRACE(static_cast<unsigned>(origin));
    const bool legacy = origin == AccessOrigin::DirectToLds;
    Manifest manifest = barrier_example(*target_profile(legacy ? 950 : 1250), legacy ? 64 : 32,
                                        ScopeKind::NativeLdsWorkgroupBarrier);
    BarrierFacts &group = manifest.barriers.front();
    group.original_drain = 16;
    group.original_signal = 20;
    group.original_wait = legacy ? 20 : 24;
    SiteFacts &site = manifest.sites.front();
    site.origin = origin;
    site.access = origin == AccessOrigin::TensorFromLds ? AccessKind::Read : AccessKind::Write;
    site.width = is_tensor_transfer(origin) ? 0 : 4;
    site.original_size = site.prepared_guest_size = legacy ? 8 : 12;
    site.original_completion_wait = 12;
    ASSERT_TRUE(validate_manifest(manifest, error_.emitter()).succeeded()) << error_.message();
    site.original_completion_wait = group.original_drain;
    EXPECT_EQ(validate_manifest(manifest, error_.emitter()).succeeded(), legacy);
    if (!legacy) {
      EXPECT_EQ(error_.message(), "transfer and split barrier require distinct original drains");
    }
  }
}

TEST_F(ConSanContract, RejectsBarrierFormMismatchesInTypedAndRehashedEncodedFacts) {
  for (const TargetProfile &target : kNativeLdsTargets) {
    for (const uint32_t wave_size : {32u, 64u}) {
      if (!supports_wave(target, wave_size)) {
        continue;
      }
      SCOPED_TRACE(target.name);
      SCOPED_TRACE(wave_size);
      const Manifest manifest =
          barrier_example(target, wave_size, ScopeKind::NativeLdsWorkgroupBarrierLoop);
      const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
      ASSERT_TRUE(encoded.succeeded()) << error_.message();
      const bool split = target.id == 1201 || target.id == 1250;
      constexpr std::array<const char *, 5> kChanges = {
          "original completion form", "prepared completion form", "drain adjacency",
          "dynamic barrier identity", "completion probe placement"};
      for (uint32_t change = 0; change < kChanges.size(); ++change) {
        SCOPED_TRACE(kChanges[change]);
        Manifest invalid = manifest;
        BarrierFacts &barrier = invalid.barriers.front();
        switch (change) {
        case 0:
          barrier.original_wait = split ? barrier.original_signal : barrier.original_signal + 4;
          break;
        case 1:
          barrier.prepared_wait = split ? barrier.prepared_signal : barrier.prepared_signal + 4;
          barrier.completion_probe = barrier.prepared_wait + 4;
          break;
        case 2:
          barrier.original_signal += 4;
          barrier.original_wait += 4;
          break;
        case 3:
          barrier.identity = 0;
          break;
        case 4:
          barrier.completion_probe += 4;
          break;
        }
        EXPECT_TRUE(validate_manifest(invalid, error_.emitter()).failed());
        EXPECT_EQ(error_.message(), "invalid fixed barrier qualification or mapping");
        EXPECT_TRUE(encode_manifest(invalid, error_.emitter()).failed());
        EXPECT_EQ(error_.message(), "invalid fixed barrier qualification or mapping");
        bytes_ = encoded.value();
        constexpr size_t kBarrierBytes = 6 * sizeof(uint64_t) + 3 * sizeof(uint32_t);
        const size_t offset = bytes_.size() - kBarrierBytes - sizeof(uint32_t);
        const std::array<uint64_t, 6> fields = {barrier.original_drain, barrier.original_signal,
                                                barrier.original_wait,  barrier.prepared_signal,
                                                barrier.prepared_wait,  barrier.completion_probe};
        for (size_t index = 0; index < fields.size(); ++index) {
          ASSERT_TRUE(wire::write_u64(bytes_, offset + index * sizeof(uint64_t), fields[index]));
        }
        put32(offset + 52, barrier.identity);
        rehash();
        EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
        EXPECT_EQ(error_.message(), "invalid fixed barrier qualification or mapping");
      }
    }
  }
}

TEST_F(ConSanContract, LegacyBarrierAliasDoesNotPermitOverlappingPreparedGroups) {
  for (const TargetProfile &target : kNativeLdsTargets) {
    if (target.id == 1201 || target.id == 1250) {
      continue;
    }
    for (const uint32_t wave_size : {32u, 64u}) {
      if (!supports_wave(target, wave_size)) {
        continue;
      }
      SCOPED_TRACE(target.name);
      SCOPED_TRACE(wave_size);
      Manifest manifest = barrier_example(target, wave_size, ScopeKind::NativeLdsWorkgroupBarrier);
      manifest.barriers = {{.original_drain = 8,
                            .original_signal = 12,
                            .original_wait = 12,
                            .prepared_signal = 128,
                            .prepared_wait = 128,
                            .completion_probe = 132,
                            .probe_size = 8},
                           {.original_drain = 32,
                            .original_signal = 36,
                            .original_wait = 36,
                            .prepared_signal = 144,
                            .prepared_wait = 144,
                            .completion_probe = 148,
                            .probe_size = 8}};
      const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
      ASSERT_TRUE(encoded.succeeded()) << error_.message();
      for (const uint64_t wait : {128u, 132u, 136u, 140u}) {
        SCOPED_TRACE(wait);
        const bool overlaps = wait < 140;
        Manifest changed = manifest;
        BarrierFacts &barrier = changed.barriers.back();
        barrier.prepared_signal = wait;
        barrier.prepared_wait = wait;
        barrier.completion_probe = wait + 4;
        EXPECT_EQ(validate_manifest(changed, error_.emitter()).failed(), overlaps);
        EXPECT_EQ(encode_manifest(changed, error_.emitter()).failed(), overlaps);
        bytes_ = encoded.value();
        constexpr size_t kBarrierBytes = 6 * sizeof(uint64_t) + 3 * sizeof(uint32_t);
        const size_t offset = bytes_.size() - kBarrierBytes - sizeof(uint32_t);
        ASSERT_TRUE(wire::write_u64(bytes_, offset + 24, wait));
        ASSERT_TRUE(wire::write_u64(bytes_, offset + 32, wait));
        ASSERT_TRUE(wire::write_u64(bytes_, offset + 40, wait + 4));
        rehash();
        EXPECT_EQ(decode_manifest(bytes_, error_.emitter()).failed(), overlaps);
        if (overlaps) {
          EXPECT_EQ(error_.message(), "duplicate or overlapping prepared mapping");
        }
      }
    }
  }
}

TEST_F(ConSanContract, RejectsOverlappingPreparedBarrierMappings) {
  Manifest manifest = example();
  manifest.target = 1250;
  manifest.scope = ScopeKind::NativeLdsWorkgroupBarrier;
  manifest.sites.back().original_offset = 64;
  manifest.barriers = {{.original_drain = 8,
                        .original_signal = 12,
                        .original_wait = 16,
                        .prepared_signal = 128,
                        .prepared_wait = 132,
                        .completion_probe = 136,
                        .probe_size = 8},
                       {.original_drain = 32,
                        .original_signal = 36,
                        .original_wait = 40,
                        .prepared_signal = 144,
                        .prepared_wait = 164,
                        .completion_probe = 168,
                        .probe_size = 8}};
  // B1's signal starts exactly where B0's completion probe ends: adjacency
  // is legal, but sharing any instruction or probe bytes is not.
  ASSERT_TRUE(validate_manifest(manifest, error_.emitter()).succeeded()) << error_.message();
  const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
  ASSERT_TRUE(encoded.succeeded()) << error_.message();
  ASSERT_TRUE(decode_manifest(encoded.value(), error_.emitter()).succeeded()) << error_.message();

  struct Overlap {
    const char *name;
    uint64_t signal;
    uint64_t wait;
  };
  constexpr std::array<Overlap, 5> kOverlaps = {{
      {.name = "shared signal", .signal = 128, .wait = 164},
      {.name = "shared wait and callback", .signal = 144, .wait = 132},
      {.name = "shared signal, wait and callback", .signal = 128, .wait = 132},
      {.name = "signal inside another callback", .signal = 140, .wait = 164},
      {.name = "signal inside its own callback", .signal = 168, .wait = 164},
  }};
  for (const Overlap &overlap : kOverlaps) {
    SCOPED_TRACE(overlap.name);
    Manifest invalid = manifest;
    invalid.barriers.back().prepared_signal = overlap.signal;
    invalid.barriers.back().prepared_wait = overlap.wait;
    invalid.barriers.back().completion_probe = overlap.wait + 4;
    EXPECT_TRUE(validate_manifest(invalid, error_.emitter()).failed());
    EXPECT_EQ(error_.message(), "duplicate or overlapping prepared mapping");
    EXPECT_TRUE(encode_manifest(invalid, error_.emitter()).failed());
    EXPECT_EQ(error_.message(), "duplicate or overlapping prepared mapping");

    // Mutate the last encoded barrier directly, so the encoder cannot hide
    // a missing decoder check. Keep framing and checksum valid.
    bytes_ = encoded.value();
    constexpr size_t kBarrierBytes = 6 * sizeof(uint64_t) + 3 * sizeof(uint32_t);
    const size_t barrier = bytes_.size() - kBarrierBytes - sizeof(uint32_t);
    wire::write_u64(bytes_, barrier + 24, overlap.signal);
    wire::write_u64(bytes_, barrier + 32, overlap.wait);
    wire::write_u64(bytes_, barrier + 40, overlap.wait + 4);
    rehash();
    EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
    EXPECT_EQ(error_.message(), "duplicate or overlapping prepared mapping");
  }
}

TEST_F(ConSanContract, RejectsBarrierCallbacksOverlappingAccessEnvelopes) {
  Manifest manifest = example();
  manifest.target = 1250;
  manifest.scope = ScopeKind::NativeLdsWorkgroupBarrier;
  manifest.sites.back().original_offset = 64;
  manifest.barriers = {{.original_drain = 8,
                        .original_signal = 12,
                        .original_wait = 16,
                        .prepared_signal = 400,
                        .prepared_wait = 404,
                        .completion_probe = 408,
                        .probe_size = 64}};
  const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
  ASSERT_TRUE(encoded.succeeded()) << error_.message();

  struct Mapping {
    const char *name;
    uint64_t wait;
    uint32_t probe_size;
    bool overlaps;
  };
  constexpr std::array<Mapping, 5> kMappings = {{
      {.name = "identical access callback", .wait = 60, .probe_size = 64, .overlaps = true},
      {.name = "partial overlap at start", .wait = 44, .probe_size = 64, .overlaps = true},
      {.name = "partial overlap at end", .wait = 92, .probe_size = 64, .overlaps = true},
      {.name = "contained callback", .wait = 76, .probe_size = 16, .overlaps = true},
      {.name = "adjacent wait and callback", .wait = 128, .probe_size = 64, .overlaps = false},
  }};
  for (const Mapping &mapping : kMappings) {
    SCOPED_TRACE(mapping.name);
    Manifest changed = manifest;
    changed.barriers.front().prepared_wait = mapping.wait;
    changed.barriers.front().completion_probe = mapping.wait + 4;
    changed.barriers.front().probe_size = mapping.probe_size;
    EXPECT_EQ(validate_manifest(changed, error_.emitter()).failed(), mapping.overlaps);
    EXPECT_EQ(encode_manifest(changed, error_.emitter()).failed(), mapping.overlaps);

    // Independently exercise decoding with valid framing and checksum.
    bytes_ = encoded.value();
    constexpr size_t kBarrierBytes = 6 * sizeof(uint64_t) + 3 * sizeof(uint32_t);
    const size_t barrier = bytes_.size() - kBarrierBytes - sizeof(uint32_t);
    ASSERT_TRUE(wire::write_u64(bytes_, barrier + 32, mapping.wait));
    ASSERT_TRUE(wire::write_u64(bytes_, barrier + 40, mapping.wait + 4));
    put32(barrier + 48, mapping.probe_size);
    rehash();
    EXPECT_EQ(decode_manifest(bytes_, error_.emitter()).failed(), mapping.overlaps);
    if (mapping.overlaps) {
      EXPECT_EQ(error_.message(), "duplicate or overlapping prepared mapping");
    }
  }
}

TEST_F(ConSanContract, BarrierMaximumWorkgroupMustPermitTwoWaves) {
  for (const TargetProfile &target : kNativeLdsTargets) {
    for (const uint32_t wave_size : {32u, 64u}) {
      if (!supports_wave(target, wave_size)) {
        continue;
      }
      SCOPED_TRACE(target.name);
      SCOPED_TRACE(wave_size);
      Manifest manifest = barrier_example(target, wave_size, ScopeKind::NativeLdsWorkgroupBarrier);
      manifest.entry.maximum_workgroup_size = wave_size + 1;
      const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
      ASSERT_TRUE(encoded.succeeded()) << error_.message();
      ASSERT_TRUE(decode_manifest(encoded.value(), error_.emitter()).succeeded())
          << error_.message();
      const LaunchDimensions dimensions = {{wave_size + 1, 1, 1}, {wave_size + 1, 1, 1}};
      EXPECT_TRUE(plan_launch(manifest, dimensions, 8, 0, error_.emitter()).succeeded());

      for (const uint32_t maximum : {1u, wave_size - 1, wave_size}) {
        SCOPED_TRACE(maximum);
        manifest.entry.maximum_workgroup_size = maximum;
        EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
        EXPECT_EQ(error_.message(),
                  "barrier profile requires a maximum workgroup size permitting two waves");
        EXPECT_TRUE(encode_manifest(manifest, error_.emitter()).failed());
        bytes_ = encoded.value();
        // Workgroup source and three required dimensions follow the maximum.
        put32(quota_offset() - 5 * sizeof(uint32_t), maximum);
        rehash();
        EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
        EXPECT_EQ(error_.message(),
                  "barrier profile requires a maximum workgroup size permitting two waves");
      }
      Manifest no_barrier = example();
      no_barrier.target = target.id;
      no_barrier.wave_size = wave_size;
      no_barrier.entry.maximum_workgroup_size = wave_size;
      EXPECT_TRUE(validate_manifest(no_barrier, error_.emitter()).succeeded()) << error_.message();
    }
  }
}

TEST_F(ConSanContract, BarrierJournalCapacityIsInclusiveForTypedAndEncodedFacts) {
  Manifest manifest = example();
  manifest.target = 1250;
  manifest.scope = ScopeKind::NativeLdsWorkgroupBarrier;
  manifest.original.bytes = 4096;
  manifest.prepared.bytes = 8192;
  manifest.original_text_bytes = 2048;
  manifest.prepared_text_bytes = 4096;
  manifest.entry.original_descriptor_offset = 2048;
  manifest.entry.prepared_descriptor_offset = 4096;
  const auto barrier_at = [](uint32_t group) {
    const uint64_t original = 64 + uint64_t{group} * 16;
    const uint64_t prepared = 1024 + uint64_t{group} * 32;
    return BarrierFacts{.original_drain = original,
                        .original_signal = original + 4,
                        .original_wait = original + 8,
                        .prepared_signal = prepared,
                        .prepared_wait = prepared + 4,
                        .completion_probe = prepared + 8,
                        .probe_size = 8};
  };
  for (uint32_t group = 0; group < kSyncCapacity; ++group) {
    manifest.barriers.push_back(barrier_at(group));
  }
  ASSERT_TRUE(validate_manifest(manifest, error_.emitter()).succeeded()) << error_.message();
  const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest, error_.emitter());
  ASSERT_TRUE(encoded.succeeded()) << error_.message();
  const FailureOr<Manifest> decoded = decode_manifest(encoded.value(), error_.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error_.message();
  EXPECT_EQ(decoded.value(), manifest);

  const BarrierFacts extra = barrier_at(kSyncCapacity);
  manifest.barriers.push_back(extra);
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "image, site or name budget exceeded");
  EXPECT_TRUE(encode_manifest(manifest, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "image, site or name budget exceeded");

  // Supply all seventeen well-formed records, not just an excessive count:
  // an extent or checksum error must not mask the decoder's capacity guard.
  bytes_ = encoded.value();
  constexpr size_t kBarrierBytes = 6 * sizeof(uint64_t) + 3 * sizeof(uint32_t);
  const size_t count = bytes_.size() - kSyncCapacity * kBarrierBytes - 2 * sizeof(uint32_t);
  const size_t tail = bytes_.size() - sizeof(uint32_t);
  bytes_.insert(bytes_.end() - sizeof(uint32_t), kBarrierBytes, 0);
  put32(count, kSyncCapacity + 1);
  const std::array<uint64_t, 6> offsets = {extra.original_drain, extra.original_signal,
                                           extra.original_wait,  extra.prepared_signal,
                                           extra.prepared_wait,  extra.completion_probe};
  for (size_t index = 0; index < offsets.size(); ++index) {
    ASSERT_TRUE(wire::write_u64(bytes_, tail + index * sizeof(uint64_t), offsets[index]));
  }
  put32(tail + 48, extra.probe_size);
  put32(tail + 52, extra.identity);
  reframe();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  // The diagnostic identifies the count check before parsing the records;
  // typed validation would instead report an image, site or name budget failure.
  EXPECT_EQ(error_.message(), "barrier count disagrees with extent");
}

TEST_F(ConSanContract, DuplicateIdentityAndInvalidOwnersAreRejectedAfterChecksum) {
  put32(site_offset() + 68, 0);
  rehash();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid site identity, mapping or address group");
  put32(site_offset() + 68, 1);
  put32(site_offset() + 4, 1);
  rehash();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid site identity, mapping or address group");
}

TEST_F(ConSanContract, UnknownAnalysisRecordAccessAndScopeNeverDecodeAsEmpty) {
  // Recompute the checksum so an unset on-wire analysis reaches validation.
  const std::vector<uint8_t> original = bytes_;
  put32(site_offset() + 8, 0);
  rehash();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid site identity, mapping or address group");
  bytes_ = original;
  for (size_t offset :
       {site_offset() + 8, site_offset() + 12, site_offset() + 20, size_t{kHeader + 124}}) {
    const std::vector<uint8_t> saved = bytes_;
    put32(offset, 99);
    rehash();
    EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed()) << offset;
    EXPECT_EQ(error_.message(), offset == kHeader + 124
                                    ? "empty image or unsupported target, ABI, scope or options"
                                    : "invalid site identity, mapping or address group");
    bytes_ = saved;
  }
}

TEST_F(ConSanContract, OutOfBoundsAndWrappingPhysicalMappingsFail) {
  Manifest manifest = example();
  manifest.entry.original_descriptor_offset = std::numeric_limits<uint64_t>::max() - 8;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  manifest = example();
  manifest.sites[0].probe_offset = std::numeric_limits<uint64_t>::max() - 3;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  manifest = example();
  manifest.sites[0].original_offset = 124;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
}

TEST_F(ConSanContract, GuestMappingsAndReservationsMustBeUnambiguous) {
  Manifest manifest = example();
  manifest.sites[1].prepared_guest_offset = manifest.sites[0].prepared_guest_offset;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  manifest = example();
  manifest.sites[1].probe_offset = manifest.sites[0].probe_offset;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  manifest = example();
  manifest.sites[0].probe_offset = manifest.sites[0].prepared_guest_offset + 4;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  manifest = example();
  manifest.sites[1].first_slot = 0;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  manifest = example();
  manifest.sites.clear();
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
}

TEST_F(ConSanContract, GroupFlatOriginSurvivesRoundTripOnlyInItsProvenProfile) {
  Manifest manifest = example();
  manifest.target = 950;
  manifest.wave_size = 64;
  SiteFacts &site = manifest.sites.back();
  site.origin = AccessOrigin::GroupFlat;
  const auto bytes = encode_manifest(manifest, error_.emitter());
  ASSERT_TRUE(bytes.succeeded()) << error_.message();
  const auto decoded = decode_manifest(bytes.value(), error_.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error_.message();
  EXPECT_EQ(decoded.value(), manifest);
  site.origin = static_cast<AccessOrigin>(2);
  EXPECT_TRUE(validate_manifest(manifest).failed());
  site.origin = AccessOrigin::GroupFlat;
  for (uint32_t width : {2u, 8u, 16u}) {
    site.width = width;
    EXPECT_TRUE(validate_manifest(manifest).succeeded()) << width;
  }
  for (uint32_t width : {1u, 12u}) {
    site.width = width;
    EXPECT_TRUE(validate_manifest(manifest).failed()) << width;
  }
  // The original proven-only Group-FLAT profile admitted only B32.
  manifest.options = {
      0x25, 0x93, 0xec, 0xdd, 0x1d, 0x63, 0x27, 0x5d, 0x64, 0xc9, 0xad,
      0xf3, 0x23, 0x63, 0x16, 0x27, 0x38, 0x1e, 0x43, 0xcf, 0x2b, 0x21,
      0xc2, 0xe1, 0xcc, 0x3e, 0x59, 0x39, 0x03, 0x03, 0x79, 0xf6,
  };
  for (uint32_t width : {2u, 8u, 16u}) {
    site.width = width;
    EXPECT_TRUE(validate_manifest(manifest).failed()) << width;
  }
  site.width = 4;
  EXPECT_TRUE(validate_manifest(manifest).succeeded());
  manifest.options = {
      0x9d, 0x20, 0x4e, 0x58, 0xc8, 0xf7, 0x59, 0x94, 0x98, 0xf9, 0x43,
      0xf5, 0x88, 0x81, 0x05, 0x51, 0x49, 0x7b, 0x7c, 0xed, 0xc3, 0xa9,
      0x22, 0xd4, 0x08, 0x2a, 0x48, 0x51, 0x1b, 0x62, 0x88, 0x2e,
  };
  EXPECT_TRUE(validate_manifest(manifest).failed());
  site.origin = AccessOrigin::Native;
  site.access = AccessKind::Atomic;
  EXPECT_TRUE(validate_manifest(manifest).succeeded());
}

TEST_F(ConSanContract, UniformStoreProofUsesPreviouslyZeroBitsOfItsOwnSite) {
  Manifest facts = example();
  facts.target = 1250;
  const FailureOr<std::vector<uint8_t>> legacy = encode_manifest(facts);
  ASSERT_TRUE(legacy.succeeded());
  EXPECT_EQ(legacy.value()[site_offset() + 19], 0);
  facts.sites[0].uniform_store_proof = UniformStoreProof::BlockLocalBroadcast;
  const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(facts);
  ASSERT_TRUE(encoded.succeeded());
  EXPECT_EQ(encoded.value().size(), legacy.value().size());
  EXPECT_EQ(encoded.value()[site_offset() + 19], 0x10);
  const FailureOr<Manifest> decoded = decode_manifest(encoded.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), facts);

  bytes_ = encoded.value();
  put32(site_offset() + 16, 2u << 28);
  rehash();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid uniform store proof for site");
  for (FlatPolicy policy : {FlatPolicy::Strict, FlatPolicy::Likely}) {
    util::Sha256 previous;
    previous.update(kMvpOptions);
    previous.update(policy == FlatPolicy::Strict ? "strict" : "likely");
    facts.options = previous.finish();
    EXPECT_EQ(saved_flat_policy(facts.options), policy);
    EXPECT_TRUE(validate_manifest(facts).failed());
    facts.sites[0].uniform_store_proof = UniformStoreProof::None;
    EXPECT_TRUE(encode_manifest(facts).succeeded());
    facts.sites[0].uniform_store_proof = UniformStoreProof::BlockLocalBroadcast;
  }
  facts.options = mvp_options_digest();
  for (const TargetProfile &target : kNativeLdsTargets) {
    facts.target = target.id;
    for (uint32_t wave : {32u, 64u}) {
      facts.wave_size = wave;
      for (uint32_t width : {1u, 2u, 4u, 8u, 12u, 16u}) {
        facts.sites[0].width = width;
        EXPECT_EQ(validate_manifest(facts).succeeded(), supports_wave(target, wave))
            << target.name << " wave" << wave << " width " << width;
      }
    }
  }
  facts.target = 1250;
  facts.wave_size = 32;
  SiteFacts &site = facts.sites[0];
  for (uint32_t width : {0u, 3u, 20u}) {
    site.width = width;
    EXPECT_TRUE(validate_manifest(facts).failed());
  }
  site.width = 8;
  for (LdsRangeShape shape :
       {LdsRangeShape::Dual, LdsRangeShape::DualStride64, LdsRangeShape::Transpose4}) {
    site.lds_ranges.shape = shape;
    EXPECT_TRUE(validate_manifest(facts).failed());
  }
  site.lds_ranges.shape = LdsRangeShape::Single;
  for (AccessKind role : {AccessKind::Read, AccessKind::Atomic}) {
    site.access = role;
    EXPECT_TRUE(validate_manifest(facts).failed());
  }
  site.access = AccessKind::Write;
  site.origin = AccessOrigin::GroupFlat;
  site.original_size = site.prepared_guest_size = 12;
  EXPECT_TRUE(validate_manifest(facts).failed());
  site.uniform_store_proof = UniformStoreProof::None;
  EXPECT_TRUE(validate_manifest(facts).succeeded());
}

TEST_F(ConSanContract, UnsignedHelperPremisesRequireMatchingFourByteReadsOrWrites) {
  Manifest facts = example();
  SiteFacts &site = facts.sites[1];
  site.origin = AccessOrigin::GroupFlat;
  for (const AccessKind access : {AccessKind::Read, AccessKind::Write}) {
    site.access = access;
    site.width = 4;
    site.assumption =
        access == AccessKind::Read ? FlatAssumption::HelperLoadAt : FlatAssumption::HelperStoreAt;
    EXPECT_TRUE(validate_manifest(facts).succeeded());
    site.width = 8;
    EXPECT_TRUE(validate_manifest(facts).failed());
    site.width = 4;
    site.access = access == AccessKind::Read ? AccessKind::Write : AccessKind::Read;
    EXPECT_TRUE(validate_manifest(facts).failed());
  }
}

TEST_F(ConSanContract, OnlyLikelyCanRetainConditionalSitesAndStrictPersistsItsReason) {
  Manifest facts = example();
  SiteFacts &site = facts.sites[1];
  site.origin = AccessOrigin::GroupFlat;
  site.assumption = FlatAssumption::SelectedSharedHigh;
  facts.flat_exclusions = {{32, 8, FlatExclusionReason::Unresolved},
                           {48, 8, FlatExclusionReason::NonGroup}};
  ASSERT_EQ(saved_flat_policy(facts.options), FlatPolicy::Likely);
  const auto likely = encode_manifest(facts, error_.emitter());
  ASSERT_TRUE(likely.succeeded()) << error_.message();
  ASSERT_EQ(decode_manifest(likely.value()).value(), facts);
  site.origin = AccessOrigin::Native;
  EXPECT_TRUE(validate_manifest(facts).failed());
  site.origin = AccessOrigin::GroupFlat;
  facts.options = mvp_options_digest(FlatPolicy::Strict);
  EXPECT_TRUE(validate_manifest(facts).failed());
  site.assumption = FlatAssumption::None;
  facts.flat_exclusions[0] = {32, 8, FlatExclusionReason::Strict,
                              FlatAssumption::SelectedSharedHigh};
  const auto strict = encode_manifest(facts, error_.emitter());
  ASSERT_TRUE(strict.succeeded()) << error_.message();
  ASSERT_EQ(decode_manifest(strict.value()).value(), facts);
  facts.flat_exclusions[0].assumption = FlatAssumption::None;
  EXPECT_TRUE(validate_manifest(facts).failed());
  facts.flat_exclusions[0].assumption = FlatAssumption::SelectedSharedHigh;
  facts.flat_exclusions[1].original_offset = 32;
  EXPECT_TRUE(validate_manifest(facts).failed());
  facts.flat_exclusions[1].original_offset = 48;
  facts.flat_exclusions[0].original_offset = 16;
  EXPECT_TRUE(validate_manifest(facts).failed());
  facts.flat_exclusions[0].original_offset = 32;
  facts.flat_exclusions[0].original_size = 12;
  EXPECT_TRUE(validate_manifest(facts).failed());
  facts.flat_exclusions[0].original_size = 8;
  facts.options = mvp_options_digest();
  EXPECT_TRUE(validate_manifest(facts).failed());
}

TEST_F(ConSanContract, FlatExclusionTrailerCannotBeReinterpretedAsTraceBoundaries) {
  Manifest facts = example();
  facts.flat_exclusions = {
      {.original_offset = 32, .original_size = 8, .reason = FlatExclusionReason::Unresolved}};
  const size_t trailer_offset = bytes_.size();
  const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(facts, error_.emitter());
  ASSERT_TRUE(encoded.succeeded()) << error_.message();
  bytes_ = encoded.value();
  const FailureOr<Manifest> decoded = decode_manifest(bytes_, error_.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error_.message();
  EXPECT_EQ(decoded.value(), facts);

  ContractLimits limits;
  limits.sites = static_cast<uint32_t>(facts.sites.size() + facts.flat_exclusions.size());
  limits.metadata_bytes = bytes_.size();
  EXPECT_TRUE(encode_manifest(facts, error_.emitter(), limits).succeeded());
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter(), limits).succeeded());
  --limits.sites;
  EXPECT_TRUE(encode_manifest(facts, error_.emitter(), limits).failed());
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter(), limits).failed());
  ++limits.sites;
  --limits.metadata_bytes;
  EXPECT_TRUE(encode_manifest(facts, error_.emitter(), limits).failed());
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter(), limits).failed());

  // A nonzero boundary count cannot consume the optional LDS-only trailer.
  put32(trailer_offset - 4, 1);
  rehash();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "boundary count disagrees with extent");
  put32(trailer_offset - 4, 0);
  // The maximum u32 is now reserved for the sampling table.
  for (const uint32_t count : {0u, std::numeric_limits<uint32_t>::max() - 1}) {
    put32(trailer_offset, count);
    rehash();
    EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
    EXPECT_EQ(error_.message(), "invalid FLAT exclusion table");
  }
}

TEST_F(ConSanContract, AtomicAccessRequiresASingleDwordOrQwordOnSupportedWaves) {
  Manifest manifest = example();
  SiteFacts &site = manifest.sites.front();
  site.access = AccessKind::Atomic;
  for (const TargetProfile &target : kNativeLdsTargets) {
    for (const uint32_t wave : {32u, 64u}) {
      manifest.target = target.id;
      manifest.wave_size = wave;
      for (const uint32_t width : {4u, 8u}) {
        site.width = width;
        EXPECT_EQ(validate_manifest(manifest).succeeded(), supports_wave(target, wave))
            << target.name << " wave" << wave << " width " << width;
      }
    }
  }
  manifest.target = 950;
  manifest.wave_size = 64;
  for (const uint32_t width : {1u, 2u, 12u, 16u}) {
    site.width = width;
    EXPECT_TRUE(validate_manifest(manifest).failed()) << width;
  }
  site.width = 8;
  site.lds_ranges.shape = LdsRangeShape::Dual;
  EXPECT_TRUE(validate_manifest(manifest).failed());
}

TEST_F(ConSanContract, UnsupportedTargetAbiAndOptionsAreRejected) {
  Manifest manifest = example();
  manifest.target = 1150;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  manifest = example();
  manifest.wave_size = 16;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  manifest = example();
  manifest.code_object_abi = 7;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
  manifest = example();
  manifest.options[0] ^= 1;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter()).failed());
}

TEST_F(ConSanContract, EntryPresenceResourcesAndImageBudgetsAreChecked) {
  Manifest manifest = example();
  manifest.entry.kernarg_alignment = 3;
  EXPECT_TRUE(validate_manifest(manifest).failed());
  manifest = example();
  manifest.entry.name = std::string("kernel\0alias", 12);
  EXPECT_TRUE(validate_manifest(manifest).failed());
  manifest = example();
  manifest.entry.prepared_vgprs = 257;
  EXPECT_TRUE(validate_manifest(manifest).failed());
  manifest = example();
  manifest.entry.prepared_group_bytes = 4;
  EXPECT_TRUE(validate_manifest(manifest).failed());
  manifest = example();
  ContractLimits limits;
  limits.image_bytes = manifest.prepared.bytes - 1;
  EXPECT_TRUE(validate_manifest(manifest, error_.emitter(), limits).failed());
  EXPECT_EQ(error_.message(), "image, site or name budget exceeded");
}

TEST_F(ConSanContract, ExactImageMatchingChecksBothSizeAndDigest) {
  std::array<uint8_t, 256> original{};
  std::array<uint8_t, 1024> prepared{};
  const Manifest manifest = example();
  EXPECT_TRUE(match_images(manifest, original, prepared, error_.emitter()).succeeded());
  original[1] = 1;
  EXPECT_TRUE(match_images(manifest, original, prepared, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "exact code-object identity mismatch");
  original[1] = 0;
  prepared[1] = 1;
  EXPECT_TRUE(match_images(manifest, original, prepared, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "exact code-object identity mismatch");
  prepared[1] = 0;
  EXPECT_TRUE(
      match_images(manifest, std::span(original).first(255), prepared, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "exact code-object identity mismatch");
}

constexpr LaunchDimensions kLaunch{.grid = {64, 1, 1}, .workgroup = {64, 1, 1}};

TEST_F(ConSanContract, TwoChecksShareOneStaticReservationPerAccessSite) {
  const FailureOr<LaunchLayout> layout = plan_launch(example(), kLaunch, 8, 0, error_.emitter());
  ASSERT_TRUE(layout.succeeded()) << error_.message();
  EXPECT_EQ(layout.value(), (LaunchLayout{.wrapper_bytes = 32,
                                          .original_pointer_offset = 16,
                                          .context_pointer_offset = 24,
                                          .row_stride = 576,
                                          .report_bytes = 1216,
                                          .group_bytes = 8,
                                          .private_bytes = 0,
                                          .wave_count = 2,
                                          .workgroup_count = 1,
                                          .waves_per_workgroup = 2}));
  Manifest manifest = example();
  manifest.sites.pop_back();
  const FailureOr<LaunchLayout> single = plan_launch(manifest, kLaunch, 8, 0);
  ASSERT_TRUE(single.succeeded());
  EXPECT_EQ(layout.value().report_bytes - single.value().report_bytes,
            2u * 4u * kAccessRecordBytes);
}

TEST_F(ConSanContract, WrapperPreservesIndependentWireLayoutAndOriginalArguments) {
  struct ExpectedLayout {
    uint32_t original_bytes;
    uint32_t original_pointer;
    uint32_t context_pointer;
    uint32_t wrapper_bytes;
  };
  constexpr std::array cases = {
      ExpectedLayout{1, 8, 16, 24},   ExpectedLayout{8, 8, 16, 24},
      ExpectedLayout{16, 16, 24, 32}, ExpectedLayout{17, 24, 32, 40},
      ExpectedLayout{64, 64, 72, 80}, ExpectedLayout{65536, 65536, 65544, 65552}};
  for (const ExpectedLayout &expected : cases) {
    Manifest manifest = example();
    manifest.entry.original_kernarg_bytes = expected.original_bytes;
    const FailureOr<LaunchLayout> planned = plan_launch(manifest, kLaunch, 8, 0);
    ASSERT_TRUE(planned.succeeded());
    EXPECT_EQ(planned.value().wrapper_bytes, expected.wrapper_bytes);
    EXPECT_EQ(planned.value().original_pointer_offset, expected.original_pointer);
    EXPECT_EQ(planned.value().context_pointer_offset, expected.context_pointer);
    const std::optional<KernargExtensionLayout> generic =
        make_kernarg_extension_layout(expected.original_bytes, kContextPointerPayloads);
    ASSERT_TRUE(generic);
    std::vector<uint8_t> wrapper(expected.wrapper_bytes, 0xff);
    std::vector<uint8_t> original(expected.original_bytes, 0xa5);
    const std::array<uint8_t, 8> pointer = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::array<KernargExtensionPayloadWrite, 1> writes = {
        {{.data = pointer.data(), .size = 8}}};
    ASSERT_TRUE(
        write_kernarg_extension_wrapper(wrapper, *generic, original.data(), 0x1234, writes));
    std::vector<uint8_t> expected_bytes(expected.wrapper_bytes);
    std::copy(original.begin(), original.end(), expected_bytes.begin());
    expected_bytes[expected.original_pointer] = 0x34;
    expected_bytes[expected.original_pointer + 1] = 0x12;
    std::copy(pointer.begin(), pointer.end(), expected_bytes.begin() + expected.context_pointer);
    EXPECT_EQ(wrapper, expected_bytes);
  }
}

TEST_F(ConSanContract, GeometryAndDynamicPrivateRequirementsAreExplicit) {
  for (const LaunchDimensions &dimensions :
       {LaunchDimensions{.grid = {128, 1, 1}, .workgroup = {64, 1, 1}},
        LaunchDimensions{.grid = {32, 2, 1}, .workgroup = {32, 2, 1}},
        LaunchDimensions{.grid = {64, 1, 1}, .workgroup = {32, 1, 1}}, LaunchDimensions{}}) {
    EXPECT_TRUE(plan_launch(example(), dimensions, 8, 0, error_.emitter()).failed());
    EXPECT_EQ(
        error_.message(),
        dimensions.grid[0] == 128 || dimensions.grid[0] == 64
            ? "multi-workgroup profile requires at most 16 groups and original workgroup-X input"
            : "capture requires complete bounded 1D workgroups and no private segment");
  }
  EXPECT_TRUE(plan_launch(example(), kLaunch, 8, 4, error_.emitter()).failed());
  EXPECT_EQ(error_.message(),
            "capture requires complete bounded 1D workgroups and no private segment");
}

TEST_F(ConSanContract, AddressQuotaControlsAdmissionOfWireLayoutAndExactReportBudget) {
  Manifest manifest = example();
  manifest.address_groups_per_site = 8;
  EXPECT_TRUE(encode_manifest(manifest).failed());
  manifest.sites[1].first_slot = 8;
  const FailureOr<std::vector<uint8_t>> bytes = encode_manifest(manifest);
  ASSERT_TRUE(bytes.succeeded());
  const FailureOr<Manifest> decoded = decode_manifest(bytes.value(), error_.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error_.message();
  EXPECT_EQ(decoded.value(), manifest);
  ContractLimits limits;
  limits.report_bytes = 2240;
  const FailureOr<LaunchLayout> layout =
      plan_launch(manifest, kLaunch, 8, 0, error_.emitter(), limits);
  ASSERT_TRUE(layout.succeeded()) << error_.message();
  EXPECT_EQ(layout.value().report_bytes, 2240u);
  --limits.report_bytes;
  EXPECT_TRUE(plan_launch(manifest, kLaunch, 8, 0, error_.emitter(), limits).failed());
  // Replace only the quota inside a valid four-slot manifest and reseal it.
  put32(quota_offset(), 8);
  rehash();
  EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid site identity, mapping or address group");
}

TEST_F(ConSanContract, InvalidWireQuotaIsRejectedBeforeReportLayout) {
  for (uint32_t quota : {0u, 5u, 64u}) {
    SCOPED_TRACE(quota);
    put32(quota_offset(), quota);
    rehash();
    EXPECT_TRUE(decode_manifest(bytes_, error_.emitter()).failed());
    EXPECT_EQ(error_.message(),
              "address groups per site must be a power of two up to the wave size");
  }
}

TEST_F(ConSanContract, ReportBudgetAndWrapperOverflowFailBeforeSubmission) {
  ContractLimits limits;
  limits.report_bytes = 1216;
  EXPECT_TRUE(plan_launch(example(), kLaunch, 8, 0, error_.emitter(), limits).succeeded());
  --limits.report_bytes;
  EXPECT_TRUE(plan_launch(example(), kLaunch, 8, 0, error_.emitter(), limits).failed());
  EXPECT_EQ(error_.message(), "report or wrapper extent exceeds budget");
  Manifest manifest = example();
  manifest.entry.original_kernarg_bytes = std::numeric_limits<uint32_t>::max();
  EXPECT_TRUE(encode_manifest(manifest, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "wrapper exceeds descriptor size field");
  EXPECT_TRUE(plan_launch(manifest, kLaunch, 8, 0, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "wrapper exceeds descriptor size field");
}

TEST_F(ConSanContract, SegmentMinimaPreserveOriginalPacketExtents) {
  const FailureOr<LaunchLayout> larger = plan_launch(example(), kLaunch, 128, 0);
  ASSERT_TRUE(larger.succeeded());
  EXPECT_EQ(larger.value().group_bytes, 128);
  const FailureOr<LaunchLayout> smaller = plan_launch(example(), kLaunch, 0, 0);
  ASSERT_TRUE(smaller.succeeded());
  EXPECT_EQ(smaller.value().group_bytes, 8);
  EXPECT_TRUE(plan_launch(example(), kLaunch, 65537, 0).failed());
}

TEST_F(ConSanContract, TargetWaveFactsRoundTripAndRowsFollowActualGeometry) {
  for (const TargetProfile &target : kNativeLdsTargets) {
    for (const uint32_t wave_size : {32u, 64u}) {
      Manifest manifest = example();
      manifest.target = target.id;
      manifest.wave_size = wave_size;
      manifest.entry.workgroup_id_scalar = target.id == 1250 || target.id == 1201 ? 117 : 15;
      if (!supports_wave(target, wave_size)) {
        EXPECT_TRUE(validate_manifest(manifest).failed());
        continue;
      }
      const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(manifest);
      ASSERT_TRUE(encoded.succeeded());
      const FailureOr<Manifest> decoded = decode_manifest(encoded.value());
      ASSERT_TRUE(decoded.succeeded());
      EXPECT_EQ(decoded.value(), manifest);
      for (const uint32_t threads : {1u, wave_size, wave_size * 3, wave_size * 3 + 1, 1024u}) {
        const LaunchDimensions dimensions{{threads, 1, 1}, {threads, 1, 1}};
        const FailureOr<LaunchLayout> layout = plan_launch(manifest, dimensions, 8, 0);
        ASSERT_TRUE(layout.succeeded());
        const uint32_t waves = (threads + wave_size - 1) / wave_size;
        EXPECT_EQ(layout.value().wave_count, waves);
        EXPECT_EQ(layout.value().report_bytes,
                  kReportHeaderBytes + waves * layout.value().row_stride);
        const FailureOr<TransportImage> transport =
            initialize_transport(manifest, dimensions, 8, 0, 17, 0x10000);
        ASSERT_TRUE(transport.succeeded());
        EXPECT_EQ(wire::read_u32(transport.value().report, wire::kReportRows), waves);
        EXPECT_EQ(wire::read_u32(transport.value().context, wire::kContextWorkgroup), threads);
        const size_t last_row = kReportHeaderBytes + (waves - 1) * layout.value().row_stride;
        EXPECT_EQ(wire::read_u32(transport.value().report, last_row + wire::kRowWave), waves - 1);
        EXPECT_EQ(wire::read_u32(transport.value().report, last_row + wire::kRowStatus), 0u);
      }
      manifest.entry.maximum_workgroup_size = wave_size;
      EXPECT_TRUE(
          plan_launch(manifest, {{wave_size + 1, 1, 1}, {wave_size + 1, 1, 1}}, 8, 0).failed());
    }
  }
}

TEST_F(ConSanContract, OldProducerCannotBeDecodedAsTheNewMaskLayout) {
  FailureOr<std::vector<uint8_t>> bytes = encode_manifest(example());
  ASSERT_TRUE(bytes.succeeded());
  constexpr std::array<uint8_t, 16> old = {0x48, 0x9b, 0x15, 0x5f, 0x6c, 0x1a, 0x40, 0xf8,
                                           0xa3, 0x07, 0x8e, 0x2d, 0x73, 0xb6, 0x09, 0xc4};
  std::copy(old.begin(), old.end(), bytes.value().begin() + 8);
  EXPECT_TRUE(decode_manifest(bytes.value(), error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "producer contract mismatch");
}

} // namespace
} // namespace rocjitsu::consan
