// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "capture_fixture.h"
#include "rocjitsu/code/consan/encoding.h"
#include "util/diagnostic.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>

namespace rocjitsu::consan {
namespace {

TEST(ConSanTraceCapture, SavesMultiWorkgroupEvidenceWithoutClaimingSignalForwarding) {
  CaptureHeader header = test::trace_capture_header();
  ASSERT_EQ(header.execution_conditions, kApplicationExecutionConditions);
  const Manifest &facts = test::manifest(header);
  CapturedExecution execution =
      test::execution(facts, 1, 1, {{512, 1, 1}, {32, 1, 1}}, ExecutionMode::Application);
  EXPECT_EQ(execution.completion, kCompletionVisible);
  CaptureEncoder encoder;
  const FailureOr<std::vector<uint8_t>> prefix = encoder.start(header);
  ASSERT_TRUE(prefix.succeeded());
  const FailureOr<std::vector<uint8_t>> frame = encoder.append(execution);
  ASSERT_TRUE(frame.succeeded());
  const FailureOr<std::vector<uint8_t>> end = encoder.finish();
  ASSERT_TRUE(end.succeeded());
  std::vector<uint8_t> bytes = prefix.value();
  bytes.insert(bytes.end(), frame.value().begin(), frame.value().end());
  bytes.insert(bytes.end(), end.value().begin(), end.value().end());
  const FailureOr<Capture> captured = decode_capture(bytes);
  ASSERT_TRUE(captured.succeeded());
  EXPECT_EQ(captured.value().header, header);
  EXPECT_EQ(captured.value().executions[0].report, execution.report);
  EXPECT_TRUE(
      validate_captured_execution(facts, execution, ExecutionMode::Application).succeeded());
  execution.completion = kCompletionVisibleForwarded;
  EXPECT_TRUE(validate_captured_execution(facts, execution, ExecutionMode::Application).failed());
  execution.completion = kCompletionVisible;
  header.execution_conditions = kControlledExecutionConditions;
  CaptureEncoder wrong_conditions;
  ASSERT_TRUE(wrong_conditions.start(header).succeeded());
  EXPECT_TRUE(wrong_conditions.append(execution).failed());
}

TEST(ConSanCaptureTransport, CompletionEvidenceMustMatchTheDeclaredExecutionMode) {
  for (const ExecutionMode mode : {ExecutionMode::Controlled, ExecutionMode::Application}) {
    SCOPED_TRACE(static_cast<int>(mode));
    CaptureHeader header = test::capture_header();
    header.execution_conditions = capture_execution_conditions(mode);
    EXPECT_EQ(capture_execution_mode(header.execution_conditions), mode);
    const Manifest &facts = test::manifest(header);
    CapturedExecution execution = test::execution(facts, 1, 1, {{64, 1, 1}, {64, 1, 1}}, mode);
    CaptureEncoder encoder;
    const FailureOr<std::vector<uint8_t>> prefix = encoder.start(header);
    ASSERT_TRUE(prefix.succeeded());
    const FailureOr<std::vector<uint8_t>> frame = encoder.append(execution);
    ASSERT_TRUE(frame.succeeded());
    const FailureOr<std::vector<uint8_t>> end = encoder.finish();
    ASSERT_TRUE(end.succeeded());
    std::vector<uint8_t> bytes = prefix.value();
    bytes.insert(bytes.end(), frame.value().begin(), frame.value().end());
    bytes.insert(bytes.end(), end.value().begin(), end.value().end());
    const FailureOr<Capture> decoded = decode_capture(bytes);
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value().header.execution_conditions, capture_execution_conditions(mode));
    EXPECT_EQ(decoded.value().executions.front().completion, completion_evidence(mode));

    const ExecutionMode other =
        mode == ExecutionMode::Controlled ? ExecutionMode::Application : ExecutionMode::Controlled;
    execution.completion = completion_evidence(other);
    EXPECT_TRUE(validate_captured_execution(facts, execution, mode).failed());
    const size_t payload = prefix.value().size() + 48;
    wire::write_u32(bytes, payload + 48, execution.completion);
    const uint64_t payload_bytes = *wire::read_u64(bytes, prefix.value().size() + 8);
    const Digest frame_checksum = digest(std::span(bytes).subspan(payload, payload_bytes));
    std::copy(frame_checksum.begin(), frame_checksum.end(),
              bytes.begin() + prefix.value().size() + 16);
    const Digest checksum = digest(std::span(bytes).first(bytes.size() - 32));
    std::copy(checksum.begin(), checksum.end(), bytes.end() - 32);
    EXPECT_TRUE(decode_capture(bytes).failed());
  }
  const ExecutionMode unknown = static_cast<ExecutionMode>(99);
  EXPECT_EQ(capture_execution_conditions(unknown), 0u);
  EXPECT_EQ(completion_evidence(unknown), 0u);
  EXPECT_FALSE(capture_execution_mode(0).has_value());
  EXPECT_FALSE(capture_execution_mode(31).has_value());
}

class ConSanCapture : public ::testing::Test {
protected:
  void SetUp() override {
    header_ = test::capture_header();
    CaptureEncoder encoder;
    FailureOr<std::vector<uint8_t>> prefix = encoder.start(header_, error_.emitter());
    ASSERT_TRUE(prefix.succeeded()) << error_.message();
    FailureOr<std::vector<uint8_t>> frame =
        encoder.append(test::execution(test::manifest(header_), 1), error_.emitter());
    ASSERT_TRUE(frame.succeeded()) << error_.message();
    FailureOr<std::vector<uint8_t>> end = encoder.finish(error_.emitter());
    ASSERT_TRUE(end.succeeded());
    bytes_ = prefix.value();
    frame_offset_ = bytes_.size();
    bytes_.insert(bytes_.end(), frame.value().begin(), frame.value().end());
    bytes_.insert(bytes_.end(), end.value().begin(), end.value().end());
    ASSERT_TRUE(decode_capture(bytes_, error_.emitter()).succeeded()) << error_.message();
  }

  void reseal(bool frame = false) {
    if (frame) {
      const size_t size = *wire::read_u64(bytes_, frame_offset_ + 8);
      const Digest checksum = digest(std::span(bytes_).subspan(frame_offset_ + 48, size));
      std::copy(checksum.begin(), checksum.end(), bytes_.begin() + frame_offset_ + 16);
    }
    const Digest checksum = digest(std::span(bytes_).first(bytes_.size() - 32));
    std::copy(checksum.begin(), checksum.end(), bytes_.end() - 32);
  }

  CaptureHeader header_;
  util::StringDiagnostic error_;
  std::vector<uint8_t> bytes_;
  size_t frame_offset_ = 0;
};

TEST_F(ConSanCapture, CompleteContainerOwnsFactsArgumentsContextAndRawBytes) {
  FailureOr<Capture> decoded = decode_capture(bytes_, error_.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error_.message();
  ASSERT_EQ(decoded.value().executions.size(), 1u);
  EXPECT_EQ(decoded.value().header, header_);
  const CapturedExecution original = test::execution(test::manifest(header_), 1);
  std::ranges::fill(bytes_, 0xcd);
  const CapturedExecution &execution = decoded.value().executions.front();
  EXPECT_EQ(execution.serial, 1u);
  EXPECT_EQ(execution.context, original.context);
  EXPECT_EQ(execution.report, original.report);
  EXPECT_EQ(execution.arguments, original.arguments);
  EXPECT_EQ(test::manifest(decoded.value().header).entry.name, "synthetic_codec_fixture");
}

TEST_F(ConSanCapture, NarrowReportCannotBeAttachedToEightSlotFacts) {
  const CapturedExecution narrow = test::execution(test::manifest(header_), 1);
  Manifest &manifest = test::manifest(header_);
  manifest.address_groups_per_site = 8;
  manifest.sites[1].first_slot = 8;
  test::refresh_image(header_);
  CaptureEncoder encoder;
  ASSERT_TRUE(encoder.start(header_, error_.emitter()).succeeded()) << error_.message();
  EXPECT_TRUE(encoder.append(narrow, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid execution ownership, extent or completion");
  EXPECT_TRUE(encoder.append(test::execution(manifest, 1), error_.emitter()).succeeded())
      << error_.message();
}

TEST_F(ConSanCapture, EveryTruncatedPrefixAndTrailingBytesLackACompleteContainer) {
  for (size_t length = 0; length < bytes_.size(); ++length) {
    EXPECT_TRUE(decode_capture(std::span(bytes_).first(length)).failed()) << length;
  }
  bytes_.push_back(0);
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter()).failed());
}

TEST_F(ConSanCapture, WrongContractChecksumAndMissingFactsAreDistinctFailures) {
  const std::vector<uint8_t> saved = bytes_;
  bytes_[8] ^= 1;
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "capture producer contract mismatch");
  bytes_ = saved;
  bytes_[frame_offset_ + 48] ^= 1;
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("checksum"), std::string::npos);
  bytes_ = saved;
  wire::write_u64(bytes_, 40, 0);
  reseal();
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "invalid image-facts framing");
}

TEST_F(ConSanCapture, ValidChecksumsDoNotBypassExecutionIdentityAndVisibility) {
  const std::vector<uint8_t> saved = bytes_;
  for (const auto &[field, value] : std::array<std::pair<size_t, uint32_t>, 4>{
           {{48, 0}, {72, 2}, {72 + wire::kContextGrid, 128}, {56, UINT32_MAX}}}) {
    bytes_ = saved;
    wire::write_u32(bytes_, frame_offset_ + 48 + field, value);
    reseal(true);
    EXPECT_TRUE(decode_capture(bytes_, error_.emitter()).failed()) << field;
    EXPECT_EQ(error_.message().find("checksum"), std::string::npos) << error_.message();
  }
}

TEST_F(ConSanCapture, ValidContainerPreservesMalformedRowsForIndependentDiagnosis) {
  CaptureEncoder encoder;
  const FailureOr<std::vector<uint8_t>> prefix = encoder.start(header_);
  CapturedExecution execution = test::execution(test::manifest(header_), 1);
  wire::write_u32(execution.report, kReportHeaderBytes + wire::kRowStatus, UINT32_MAX);
  const FailureOr<std::vector<uint8_t>> frame = encoder.append(execution, error_.emitter());
  ASSERT_TRUE(frame.succeeded()) << error_.message();
  const FailureOr<std::vector<uint8_t>> end = encoder.finish();
  ASSERT_TRUE(end.succeeded());
  std::vector<uint8_t> bytes = prefix.value();
  bytes.insert(bytes.end(), frame.value().begin(), frame.value().end());
  bytes.insert(bytes.end(), end.value().begin(), end.value().end());
  const FailureOr<Capture> decoded = decode_capture(bytes, error_.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error_.message();
  EXPECT_EQ(decoded.value().executions[0].report, execution.report);
}

TEST_F(ConSanCapture, EndMembershipBoundsAndReservedFieldsAreCheckedBeyondTheChecksum) {
  const std::vector<uint8_t> saved = bytes_;
  wire::write_u64(bytes_, bytes_.size() - 64 + 8, 2);
  reseal();
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("membership"), std::string::npos);
  bytes_ = saved;
  wire::write_u64(bytes_, frame_offset_ + 8, UINT64_MAX);
  reseal();
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("truncated execution"), std::string::npos);
  bytes_ = saved;
  bytes_[frame_offset_ + 48 + 52] = 1;
  reseal(true);
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("reserved"), std::string::npos);
}

TEST_F(ConSanCapture, BudgetsAreInclusiveAndCountsCannotTriggerUnboundedAllocation) {
  CaptureLimits limits;
  limits.file_bytes = bytes_.size();
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter(), limits).succeeded());
  --limits.file_bytes;
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter(), limits).failed());
  EXPECT_EQ(error_.message(), "capture file budget exceeded");
  limits = {};
  limits.executions = 0;
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter(), limits).failed());
  EXPECT_EQ(error_.message(), "capture execution count exceeds budget");
  limits = {};
  limits.argument_bytes = 15;
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter(), limits).failed());
  EXPECT_EQ(error_.message(), "execution payload exceeds budget");
}

TEST_F(ConSanCapture, UnsupportedExecutionConditionsRemainRejectedBeyondChecksums) {
  const std::vector<uint8_t> saved = bytes_;
  for (const uint32_t unsupported : {0u, 14u, 13u, 11u, 7u, 31u}) {
    CaptureEncoder encoder;
    CaptureHeader header = header_;
    header.execution_conditions = unsupported;
    EXPECT_TRUE(encoder.start(header, error_.emitter()).failed());
    bytes_ = saved;
    wire::write_u32(bytes_, 48, unsupported);
    wire::write_u32(bytes_, bytes_.size() - 64 + 16, unsupported);
    reseal();
    EXPECT_TRUE(decode_capture(bytes_, error_.emitter()).failed());
    EXPECT_EQ(error_.message(), "unsupported run execution conditions or missing identity");
    EXPECT_EQ(error_.message().find("checksum"), std::string::npos);
  }
}

TEST_F(ConSanCapture, EncoderRequiresOrderedUniqueExecutionsAndIncreasingStorageGenerations) {
  CaptureEncoder encoder;
  EXPECT_TRUE(encoder.finish(error_.emitter()).failed());
  EXPECT_TRUE(
      encoder.append(test::execution(test::manifest(header_), 1), error_.emitter()).failed());
  CaptureHeader invalid = header_;
  invalid.execution_conditions = 0;
  EXPECT_TRUE(encoder.start(invalid, error_.emitter()).failed());
  EXPECT_TRUE(encoder.start(header_, error_.emitter()).succeeded());
  EXPECT_TRUE(encoder.start(header_, error_.emitter()).failed());
  EXPECT_TRUE(
      encoder.append(test::execution(test::manifest(header_), 2), error_.emitter()).failed());
  EXPECT_TRUE(
      encoder.append(test::execution(test::manifest(header_), 1), error_.emitter()).succeeded());
  EXPECT_TRUE(
      encoder.append(test::execution(test::manifest(header_), 1), error_.emitter()).failed());
  EXPECT_TRUE(
      encoder.append(test::execution(test::manifest(header_), 2), error_.emitter()).failed());
  EXPECT_TRUE(
      encoder.append(test::execution(test::manifest(header_), 2, 2), error_.emitter()).succeeded());
  EXPECT_TRUE(encoder.finish(error_.emitter()).succeeded());
  EXPECT_TRUE(encoder.finish(error_.emitter()).failed());
  EXPECT_TRUE(
      encoder.append(test::execution(test::manifest(header_), 3, 3), error_.emitter()).failed());
}

TEST_F(ConSanCapture, DecoderRejectsUnknownEntryKeyEvenWithValidChecksums) {
  wire::write_u64(bytes_, frame_offset_ + 48 + 136, 999);
  reseal(true);
  EXPECT_TRUE(decode_capture(bytes_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "unknown or native capture entry key");
  EXPECT_NE(error_.message().find("entry key"), std::string::npos);
}

TEST(ConSanMultiEntryCapture, NativeBindingCannotAcquireSelectedObservationFrames) {
  CaptureHeader header = test::multi_entry_header();
  ImageEntryFacts &native = header.image.entries.back();
  native.disposition = EntryDisposition::Native;
  native.selected.reset();
  native.binding.prepared_sgprs = native.original_sgprs;
  native.binding.prepared_vgprs = native.original_vgprs;
  native.native_code = {{.original_offset = native.binding.original_entry_offset,
                         .prepared_offset = native.binding.prepared_entry_offset,
                         .bytes = 4}};
  const std::array<EntryKey, 1> keys = {128};
  header.image.selection_profile = selection_profile_digest(keys);
  CaptureEncoder encoder;
  util::StringDiagnostic error;
  ASSERT_TRUE(encoder.start(header, error.emitter()).succeeded()) << error.message();
  CapturedExecution execution = test::execution(test::manifest(header), 1);
  execution.entry_key = native.key;
  EXPECT_TRUE(encoder.append(execution, error.emitter()).failed());
  EXPECT_EQ(error.message(), "unknown or native capture entry key");
}

TEST(ConSanMultiEntryCapture, HeaderOwnsDifferentFactsAcrossOneImageAndRepeatedReportSlot) {
  CaptureHeader header = test::multi_entry_header();
  const ImageFacts expected = header.image;
  CaptureEncoder encoder;
  util::StringDiagnostic error;
  const FailureOr<std::vector<uint8_t>> prefix = encoder.start(header, error.emitter());
  ASSERT_TRUE(prefix.succeeded()) << error.message();
  std::vector<uint8_t> bytes = prefix.value();
  const std::array<EntryKey, 3> keys = {128, 192, 128};
  for (uint32_t index = 0; index < keys.size(); ++index) {
    const Manifest *facts = selected_manifest(header.image, keys[index]);
    ASSERT_NE(facts, nullptr);
    const CapturedExecution execution = test::execution(*facts, index + 1, index + 1);
    const FailureOr<std::vector<uint8_t>> frame = encoder.append(execution, error.emitter());
    ASSERT_TRUE(frame.succeeded()) << error.message();
    bytes.insert(bytes.end(), frame.value().begin(), frame.value().end());
  }
  const FailureOr<std::vector<uint8_t>> end = encoder.finish(error.emitter());
  ASSERT_TRUE(end.succeeded()) << error.message();
  bytes.insert(bytes.end(), end.value().begin(), end.value().end());
  header.image.entries.clear();
  const FailureOr<Capture> decoded = decode_capture(bytes, error.emitter());
  ASSERT_TRUE(decoded.succeeded()) << error.message();
  EXPECT_EQ(decoded.value().header.image, expected);
  ASSERT_EQ(decoded.value().executions.size(), 3u);
  for (uint32_t index = 0; index < keys.size(); ++index) {
    const CapturedExecution &execution = decoded.value().executions[index];
    EXPECT_EQ(execution.entry_key, keys[index]);
    EXPECT_EQ(execution.arguments.size(), index == 1 ? 32u : 16u);
    EXPECT_EQ(execution.storage_generation, index + 1);
  }
}

TEST(ConSanMultiEntryCapture, UnknownKeyAndWrongEntryExtentsCannotBorrowSiblingFacts) {
  const CaptureHeader header = test::multi_entry_header();
  util::StringDiagnostic error;
  CaptureEncoder encoder;
  ASSERT_TRUE(encoder.start(header, error.emitter()).succeeded()) << error.message();
  CapturedExecution execution = test::execution(test::manifest(header), 1);
  execution.entry_key = 999;
  EXPECT_TRUE(encoder.append(execution, error.emitter()).failed());
  EXPECT_EQ(error.message(), "unknown or native capture entry key");
  execution.entry_key = 192;
  EXPECT_TRUE(encoder.append(execution, error.emitter()).failed());
  EXPECT_EQ(error.message().find("checksum"), std::string::npos);
  execution.entry_key = 128;
  EXPECT_TRUE(encoder.append(execution, error.emitter()).succeeded()) << error.message();
}

} // namespace
} // namespace rocjitsu::consan
