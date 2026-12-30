// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Covers the addc-base adapter behind amdsmi_get_cper_json(); no GPU required.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "addc/lib_c.h"
#include "amd_smi/impl/amd_smi_addc.h"
#include "amd_smi/impl/amd_smi_addc_testing.h"
#include "amd_smi/impl/amd_smi_cper.h"
#include "test_fixture_utils.h"

namespace {

constexpr size_t kCperHeaderSize = 128;
constexpr size_t kSectionDescriptorSize = 72;
constexpr size_t kBodyOffset = (kCperHeaderSize + kSectionDescriptorSize);

// Offsets inside the CPER header and section descriptor that addc reads.
constexpr size_t kHeaderSectionCountOffset = 10;
constexpr size_t kHeaderRecordLengthOffset = 20;
constexpr size_t kHeaderSignatureEndOffset = 6;
constexpr size_t kDescriptorBodyLengthOffset = 4;
constexpr size_t kDescriptorRevisionOffset = 8;
constexpr size_t kDescriptorFlagsOffset = 10;
constexpr size_t kDescriptorPlatformOffset = 20;
constexpr size_t kDescriptorFruOffset = 52;

constexpr uint32_t kCperSignature = 0x52455043;  // "CPER", little endian
constexpr uint32_t kSignatureEnd = 0xFFFFFFFF;
constexpr uint16_t kAmdVendorId = 0x1022;

auto put_u16(std::vector<uint8_t>* bytes, size_t offset, uint16_t value) -> void {
  (*bytes)[offset] = static_cast<uint8_t>(value);
  (*bytes)[offset + 1] = static_cast<uint8_t>(value >> 8);
}

auto put_u32(std::vector<uint8_t>* bytes, size_t offset, uint32_t value) -> void {
  for (size_t i = 0; i < sizeof(value); ++i) {
    (*bytes)[offset + i] = static_cast<uint8_t>(value >> (8 * i));
  }
}

// One section that addc accepts but reports no event for.
auto make_record_without_events() -> std::vector<uint8_t> {
  const auto size = (kBodyOffset + 1);
  auto bytes = std::vector<uint8_t>(size, 0);
  put_u32(&bytes, 0, kCperSignature);
  put_u32(&bytes, kHeaderSignatureEndOffset, kSignatureEnd);
  put_u16(&bytes, kHeaderSectionCountOffset, 1);
  put_u32(&bytes, kHeaderRecordLengthOffset, static_cast<uint32_t>(size));
  put_u32(&bytes, kCperHeaderSize, static_cast<uint32_t>(kBodyOffset));
  put_u32(&bytes, (kCperHeaderSize + kDescriptorBodyLengthOffset), 1);
  return bytes;
}

// One AMD section that addc decodes as a Venice MPx trace log: it yields
// kTraceLogAfid with the FRU text below.
constexpr int kTraceLogAfid = 25764;
constexpr char kTraceLogFru[] = "TEST_FRU";
auto make_record_with_trace_log_event() -> std::vector<uint8_t> {
  constexpr size_t kBodySize = 16;
  const auto size = (kBodyOffset + kBodySize);
  auto bytes = std::vector<uint8_t>(size, 0);
  put_u32(&bytes, 0, kCperSignature);
  put_u32(&bytes, kHeaderSignatureEndOffset, kSignatureEnd);
  put_u16(&bytes, kHeaderSectionCountOffset, 1);
  put_u32(&bytes, kHeaderRecordLengthOffset, static_cast<uint32_t>(size));
  put_u32(&bytes, kCperHeaderSize, static_cast<uint32_t>(kBodyOffset));
  put_u32(&bytes, (kCperHeaderSize + kDescriptorBodyLengthOffset),
          static_cast<uint32_t>(kBodySize));
  put_u16(&bytes, (kCperHeaderSize + kDescriptorRevisionOffset), 0x3100);
  bytes[kCperHeaderSize + kDescriptorFlagsOffset] = 0x2;
  put_u16(&bytes, (kCperHeaderSize + kDescriptorPlatformOffset), kAmdVendorId);
  std::memcpy(&bytes[kCperHeaderSize + kDescriptorFruOffset], kTraceLogFru,
              (sizeof(kTraceLogFru) - 1));
  return bytes;
}

// A whole header with a valid signature but no sections, which addc refuses.
auto make_record_without_sections() -> std::vector<uint8_t> {
  auto bytes = std::vector<uint8_t>(kCperHeaderSize, 0);
  put_u32(&bytes, 0, kCperSignature);
  put_u32(&bytes, kHeaderSignatureEndOffset, kSignatureEnd);
  put_u32(&bytes, kHeaderRecordLengthOffset, static_cast<uint32_t>(kCperHeaderSize));
  return bytes;
}

// Two sections whose bodies overlap. Tolerant parsing moves the second offset and
// reports the repair; strict parsing rejects the record.
auto make_record_needing_repair() -> std::vector<uint8_t> {
  constexpr size_t kSectionCount = 2;
  constexpr size_t kOverlappingBodyLength = 4;
  const auto first_body = (kCperHeaderSize + (kSectionCount * kSectionDescriptorSize));
  const auto size = (first_body + (2 * kOverlappingBodyLength));
  auto bytes = std::vector<uint8_t>(size, 0);
  put_u32(&bytes, 0, kCperSignature);
  put_u32(&bytes, kHeaderSignatureEndOffset, kSignatureEnd);
  put_u16(&bytes, kHeaderSectionCountOffset, static_cast<uint16_t>(kSectionCount));
  put_u32(&bytes, kHeaderRecordLengthOffset, static_cast<uint32_t>(size));
  for (size_t i = 0; i < kSectionCount; ++i) {
    const auto descriptor = (kCperHeaderSize + (i * kSectionDescriptorSize));
    put_u32(&bytes, descriptor, static_cast<uint32_t>(first_body));
    put_u32(&bytes, (descriptor + kDescriptorBodyLengthOffset),
            static_cast<uint32_t>(kOverlappingBodyLength));
  }
  return bytes;
}

// AMD GPU section types, in the mixed-endian byte order CPER stores GUIDs.
constexpr uint8_t kCrashdumpGuidBytes[16] = {0x78, 0x0c, 0xac, 0x32, 0x23, 0x26, 0xf6, 0x48,
                                             0xb0, 0xd0, 0x73, 0x65, 0x72, 0x5f, 0xd6, 0xae};

constexpr uint8_t kMi300RevisionMajor = 0x22;
constexpr uint64_t kOneErrorInfoOneContext = ((uint64_t{1} << 2) | (uint64_t{1} << 8));
constexpr uint16_t kAcaRegisterContext = 1;

// Registers whose fields land at distinct indices, so a decoder that reads them from
// the wrong place gives a different AFID.
constexpr uint64_t kFatalRegisters[] = {0xB400000000000000ULL, 0x0000000000001234ULL,
                                        0x0096000000000000ULL, 0x000000000000ABCDULL};

// [header][descriptor][pad][section]: one AMD GPU section of the given type and size.
// A pad of one byte puts the section at an odd offset.
auto make_gpu_record(const uint8_t (&guid)[16], size_t section_size, size_t pad = 0)
    -> std::vector<uint8_t> {
  const auto section_offset = (kBodyOffset + pad);
  const auto size = (section_offset + section_size);
  auto bytes = std::vector<uint8_t>(size, 0);
  put_u32(&bytes, 0, kCperSignature);
  put_u32(&bytes, kHeaderSignatureEndOffset, kSignatureEnd);
  put_u16(&bytes, kHeaderSectionCountOffset, 1);
  put_u32(&bytes, kHeaderRecordLengthOffset, static_cast<uint32_t>(size));
  auto* descriptor = reinterpret_cast<cper_sec_desc*>(&bytes[kCperHeaderSize]);
  descriptor->sec_offset = static_cast<uint32_t>(section_offset);
  descriptor->sec_length = static_cast<uint32_t>(section_size);
  descriptor->revision_major = kMi300RevisionMajor;
  std::memcpy(&descriptor->sec_type, guid, sizeof(guid));
  return bytes;
}

auto make_mi300_crashdump_record(size_t pad = 0, size_t section_size = sizeof(cper_sec_crashdump))
    -> std::vector<uint8_t> {
  auto bytes = make_gpu_record(kCrashdumpGuidBytes, section_size, pad);
  auto* section = reinterpret_cast<cper_sec_crashdump*>(&bytes[kBodyOffset + pad]);
  section->reserved1 = kOneErrorInfoOneContext;
  section->data.reg_ctx_type = kAcaRegisterContext;
  section->data.reg_arr_size = static_cast<uint16_t>(sizeof(section->data.dump.fatal_err));
  static_assert(sizeof(kFatalRegisters) == sizeof(section->data.dump.fatal_err));
  // A section cut short of fatal_err holds only part of the registers.
  const auto dump_offset =
      (offsetof(cper_sec_crashdump, data) + offsetof(cper_sec_crashdump_data, dump));
  std::memcpy(&section->data.dump.fatal_err, kFatalRegisters,
              std::min(sizeof(kFatalRegisters), (section_size - dump_offset)));
  return bytes;
}

}  // namespace

TEST(GpuUnit, AddcReportSizeQueryReturnsRequiredBytes) {
  const auto record = make_record_without_events();
  auto required = uint32_t{0};
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &required),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_GT(required, 0u);
}

TEST(GpuUnit, AddcReportTooSmallBufferReportsRequiredSize) {
  const auto record = make_record_without_events();
  auto required = uint32_t{0};
  ASSERT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &required),
            AMDSMI_STATUS_SUCCESS);

  auto buffer = std::string(required, 'x');
  auto size = (required - 1);
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), buffer.data(), &size),
            AMDSMI_STATUS_INSUFFICIENT_SIZE);
  EXPECT_EQ(size, required);
}

TEST(GpuUnit, AddcReportExactBufferHoldsTerminatedJson) {
  const auto record = make_record_without_events();
  auto size = uint32_t{0};
  ASSERT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
            AMDSMI_STATUS_SUCCESS);

  auto buffer = std::string(size, 'x');
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), buffer.data(), &size),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(buffer[0], '{');
  EXPECT_EQ(buffer[size - 1], '\0');
  EXPECT_NE(buffer.find("schema_version"), std::string::npos);
}

TEST(GpuUnit, AddcReportRejectsRecordThatNeedsRepair) {
  const auto record = make_record_needing_repair();
  auto size = uint32_t{0};
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
            AMDSMI_STATUS_UNEXPECTED_DATA);
}

// A fatal record as amdgpu_cper_entry_fill_fatal_section() writes it: the section ends after
// fatal_err, and its valid-bits word, which counts the register contexts, stays zero.
auto make_amdgpu_fatal_record(size_t pad = 0) -> std::vector<uint8_t> {
  constexpr size_t kAmdgpuFatalSectionSize = 0xB0;
  auto record = make_mi300_crashdump_record(pad, kAmdgpuFatalSectionSize);
  reinterpret_cast<cper_sec_crashdump*>(&record[kBodyOffset + pad])->reserved1 = 0;
  return record;
}

TEST(GpuUnit, AddcReportDecodesFatalRecordAsAmdgpuWritesIt) {
  for (const auto pad : {size_t{0}, size_t{1}}) {
    SCOPED_TRACE(pad);
    const auto record = make_amdgpu_fatal_record(pad);
    const auto original = record;
    auto size = uint32_t{0};
    ASSERT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
              AMDSMI_STATUS_SUCCESS);
    auto text = std::string(size, 'x');
    ASSERT_EQ(cper_get_report_json(record.data(), record.size(), text.data(), &size),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_TRUE(std::regex_search(text, std::regex{R"("afid":\s*\[\s*28\s*\])"})) << text;
    EXPECT_EQ(record, original);
  }
}

// Only the exact shape amdgpu writes gets its count filled in.
TEST(GpuUnit, AddcReportRejectsOtherFatalSectionsWithoutACount) {
  auto other_context = make_amdgpu_fatal_record();
  reinterpret_cast<cper_sec_crashdump*>(&other_context[kBodyOffset])->data.reg_ctx_type = 9;
  auto fewer_registers = make_amdgpu_fatal_record();
  reinterpret_cast<cper_sec_crashdump*>(&fewer_registers[kBodyOffset])->data.reg_arr_size = 24;
  auto longer_section = make_mi300_crashdump_record();
  reinterpret_cast<cper_sec_crashdump*>(&longer_section[kBodyOffset])->reserved1 = 0;
  for (const auto& record : {other_context, fewer_registers, longer_section}) {
    auto size = uint32_t{0};
    EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
              AMDSMI_STATUS_UNEXPECTED_DATA);
  }
}

TEST(GpuUnit, AddcReportRejectsRecordAddcCannotParse) {
  const auto record = make_record_without_sections();
  auto size = uint32_t{0};
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
            AMDSMI_STATUS_UNEXPECTED_DATA);
}

TEST(GpuUnit, AddcReportRejectsBufferSmallerThanHeader) {
  const auto record = make_record_without_events();
  auto size = uint32_t{0};
  EXPECT_EQ(cper_get_report_json(record.data(), (kCperHeaderSize - 1), nullptr, &size),
            AMDSMI_STATUS_UNEXPECTED_SIZE);
}

TEST(GpuUnit, AddcReportRejectsNullOrEmptyArguments) {
  const auto record = make_record_without_events();
  auto size = uint32_t{0};
  EXPECT_EQ(cper_get_report_json(nullptr, record.size(), nullptr, &size), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(cper_get_report_json(record.data(), 0, nullptr, &size), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, nullptr),
            AMDSMI_STATUS_INVAL);
}

TEST(GpuUnit, AddcReportRejectsRecordLengthBelowHeader) {
  auto record = make_record_without_events();
  put_u32(&record, kHeaderRecordLengthOffset, static_cast<uint32_t>(kCperHeaderSize - 1));
  auto size = uint32_t{0};
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
            AMDSMI_STATUS_UNEXPECTED_SIZE);
}

TEST(GpuUnit, AddcReportRejectsRecordLengthPastBuffer) {
  auto record = make_record_without_events();
  put_u32(&record, kHeaderRecordLengthOffset, static_cast<uint32_t>(record.size() + 1));
  auto size = uint32_t{0};
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
            AMDSMI_STATUS_UNEXPECTED_SIZE);
}

// A buffer larger than needed still reports the size of the text, not its own capacity.
TEST(GpuUnit, AddcReportSizeIsTheTextSizeForALargerBuffer) {
  const auto record = make_record_without_events();
  auto required = uint32_t{0};
  ASSERT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &required),
            AMDSMI_STATUS_SUCCESS);

  auto buffer = std::string((2 * static_cast<size_t>(required)), 'x');
  auto size = static_cast<uint32_t>(buffer.size());
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), buffer.data(), &size),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(size, required);
}

// The report carries the events themselves, not just a schema header.
TEST(GpuUnit, AddcReportContainsTheDecodedEvent) {
  const auto record = make_record_with_trace_log_event();
  auto size = uint32_t{0};
  ASSERT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
            AMDSMI_STATUS_SUCCESS);
  auto buffer = std::string(size, '\0');
  ASSERT_EQ(cper_get_report_json(record.data(), record.size(), buffer.data(), &size),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_NE(buffer.find(std::to_string(kTraceLogAfid)), std::string::npos);
  EXPECT_NE(buffer.find(kTraceLogFru), std::string::npos);
}

TEST(GpuUnit, AddcReportIgnoresBytesBeyondTheRecord) {
  auto record = make_record_with_trace_log_event();
  record.resize((record.size() + kCperHeaderSize), 0xAB);
  auto size = uint32_t{0};
  ASSERT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
            AMDSMI_STATUS_SUCCESS);
  auto buffer = std::string(size, '\0');
  ASSERT_EQ(cper_get_report_json(record.data(), record.size(), buffer.data(), &size),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_NE(buffer.find(std::to_string(kTraceLogAfid)), std::string::npos);
}

// Real addc never reaches the adapter's defensive paths, so these swap its entry points through
// the test seam.
namespace {

class ScopedAddcApi_t {
 public:
  explicit ScopedAddcApi_t(const AddcApi_t* api) { addc_set_api_for_testing(api); }
  ~ScopedAddcApi_t() { addc_set_api_for_testing(nullptr); }
  ScopedAddcApi_t(const ScopedAddcApi_t&) = delete;
  auto operator=(const ScopedAddcApi_t&) -> ScopedAddcApi_t& = delete;
};

// One past the last status addc defines.
constexpr auto kUnknownAddcStatus = static_cast<addc_status_t>(ADDC_STATUS_IO_ERROR + 1);

auto g_fake_context_storage = int{0};
auto g_fake_status = ADDC_STATUS_SUCCESS;

auto fake_no_context() -> addc_context_t* { return nullptr; }

auto fake_context() -> addc_context_t* {
  return reinterpret_cast<addc_context_t*>(&g_fake_context_storage);
}

auto fake_json_with_status(addc_context_t*, const uint8_t*, size_t, const char*, char*, size_t*,
                           addc_error_info_t*) -> addc_status_t {
  return g_fake_status;
}

auto fake_json_throws_bad_alloc(addc_context_t*, const uint8_t*, size_t, const char*, char*,
                                size_t*, addc_error_info_t*) -> addc_status_t {
  throw std::bad_alloc{};
}

auto fake_json_throws_runtime_error(addc_context_t*, const uint8_t*, size_t, const char*, char*,
                                    size_t*, addc_error_info_t*) -> addc_status_t {
  throw std::runtime_error{"addc failure"};
}

auto fake_json_throws_non_exception(addc_context_t*, const uint8_t*, size_t, const char*, char*,
                                    size_t*, addc_error_info_t*) -> addc_status_t {
  throw 0;
}

auto fake_json_larger_than_uint32(addc_context_t*, const uint8_t*, size_t, const char*, char*,
                                  size_t* json_size, addc_error_info_t*) -> addc_status_t {
  *json_size = (size_t{std::numeric_limits<uint32_t>::max()} + 1);
  return ADDC_STATUS_SUCCESS;
}

// Records the capacity the adapter hands to addc, then answers like a size query.
constexpr size_t kFakeReportSize = 3;
auto g_seen_capacity = size_t{0};
auto fake_json_recording_capacity(addc_context_t*, const uint8_t*, size_t, const char*, char*,
                                  size_t* json_size, addc_error_info_t*) -> addc_status_t {
  g_seen_capacity = *json_size;
  *json_size = kFakeReportSize;
  return ADDC_STATUS_SUCCESS;
}

// Maps each addc status to the amdsmi status the public API documents.
const std::array<std::pair<addc_status_t, amdsmi_status_t>, 8> kStatusMap = {{
    {ADDC_STATUS_INVALID_ARGUMENT, AMDSMI_STATUS_INVAL},
    {ADDC_STATUS_PARSE_ERROR, AMDSMI_STATUS_UNEXPECTED_DATA},
    {ADDC_STATUS_DECODE_ERROR, AMDSMI_STATUS_UNEXPECTED_DATA},
    {ADDC_STATUS_OUT_OF_RESOURCES, AMDSMI_STATUS_OUT_OF_RESOURCES},
    {ADDC_STATUS_INTERNAL_ERROR, AMDSMI_STATUS_INTERNAL_EXCEPTION},
    {ADDC_STATUS_UNSUPPORTED, AMDSMI_STATUS_NOT_SUPPORTED},
    {ADDC_STATUS_IO_ERROR, AMDSMI_STATUS_IO},
    {kUnknownAddcStatus, AMDSMI_STATUS_UNKNOWN_ERROR},
}};

}  // namespace

TEST(GpuUnit, AddcReportOutOfResourcesWithoutAContext) {
  const auto api = AddcApi_t{fake_no_context, addc_cper_get_summary_ex, addc_cper_decode_json_ex};
  const auto scoped_api = ScopedAddcApi_t{&api};
  const auto record = make_record_without_events();
  auto json_size = uint32_t{0};
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &json_size),
            AMDSMI_STATUS_OUT_OF_RESOURCES);
}

TEST(GpuUnit, AddcReportMapsAnExceptionFromAddcToAStatus) {
  using DecodeJson_t = decltype(AddcApi_t::decode_json);
  const std::array<std::pair<DecodeJson_t, amdsmi_status_t>, 3> cases = {{
      {fake_json_throws_bad_alloc, AMDSMI_STATUS_OUT_OF_RESOURCES},
      {fake_json_throws_runtime_error, AMDSMI_STATUS_INTERNAL_EXCEPTION},
      {fake_json_throws_non_exception, AMDSMI_STATUS_INTERNAL_EXCEPTION},
  }};
  const auto record = make_record_without_events();
  for (const auto& [decode_json, expected] : cases) {
    const auto api = AddcApi_t{fake_context, addc_cper_get_summary_ex, decode_json};
    const auto scoped_api = ScopedAddcApi_t{&api};
    auto json_size = uint32_t{0};
    EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &json_size), expected);
  }
}

TEST(GpuUnit, AddcReportMapEveryAddcStatus) {
  const auto api = AddcApi_t{fake_context, addc_cper_get_summary_ex, fake_json_with_status};
  const auto scoped_api = ScopedAddcApi_t{&api};
  const auto record = make_record_without_events();
  for (const auto& [addc_status, expected] : kStatusMap) {
    SCOPED_TRACE(static_cast<int>(addc_status));
    g_fake_status = addc_status;
    auto json_size = uint32_t{0};
    EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &json_size), expected);
  }
}

TEST(GpuUnit, AddcReportRejectsASizeThatDoesNotFitUint32) {
  if constexpr (sizeof(size_t) <= sizeof(uint32_t)) {
    GTEST_SKIP() << "size_t cannot exceed uint32_t here";
  }
  const auto api = AddcApi_t{fake_context, addc_cper_get_summary_ex, fake_json_larger_than_uint32};
  const auto scoped_api = ScopedAddcApi_t{&api};
  const auto record = make_record_without_events();
  auto json_size = uint32_t{0};
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &json_size),
            AMDSMI_STATUS_OUT_OF_RESOURCES);
  EXPECT_EQ(json_size, 0u);
}

// A size query passes no buffer, so whatever the caller left in *json_size is not a capacity.
TEST(GpuUnit, AddcReportSizeQueryIgnoresTheInputSize) {
  const auto record = make_record_without_events();
  auto required = uint32_t{0};
  ASSERT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &required),
            AMDSMI_STATUS_SUCCESS);
  auto size = std::numeric_limits<uint32_t>::max();
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(size, required);
}

TEST(GpuUnit, AddcReportSizeQueryPassesNoCapacityToAddc) {
  const auto api = AddcApi_t{fake_context, addc_cper_get_summary_ex, fake_json_recording_capacity};
  const auto scoped_api = ScopedAddcApi_t{&api};
  const auto record = make_record_without_events();
  g_seen_capacity = 1;
  auto size = std::numeric_limits<uint32_t>::max();
  EXPECT_EQ(cper_get_report_json(record.data(), record.size(), nullptr, &size),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(g_seen_capacity, 0u);
  EXPECT_EQ(size, kFakeReportSize);
}

// The public wrappers need an initialized library. Decoding a record needs no hardware, so
// ScopedAmdsmiInit initializes it without GPU discovery and nothing here skips without a GPU.

TEST(GpuUnit, AddcPublicJsonSizeQueryThenFill) {
  ScopedAmdsmiInit init;
  auto record = make_mi300_crashdump_record();
  auto* bytes = reinterpret_cast<char*>(record.data());
  const auto size = static_cast<uint32_t>(record.size());
  auto json_size = uint32_t{0};
  ASSERT_EQ(amdsmi_get_cper_json(bytes, size, nullptr, &json_size), AMDSMI_STATUS_SUCCESS);
  ASSERT_GT(json_size, 1u);
  // A non-NUL sentinel, so a fill call that writes nothing cannot pass.
  auto json = std::string(json_size, 'x');
  EXPECT_EQ(amdsmi_get_cper_json(bytes, size, json.data(), &json_size), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(json_size, json.size());
  EXPECT_EQ(json.back(), '\0');
  const auto text = std::string(json.c_str());
  EXPECT_EQ(text.size() + 1, json.size());
  EXPECT_EQ(text.rfind("{", 0), 0u) << text;
  // The report names its schema and carries the record's one event, AFID 28.
  EXPECT_TRUE(
      std::regex_search(text, std::regex{R"("schema_version":\s*"[0-9]+\.[0-9]+\.[0-9]+")"}))
      << text;
  EXPECT_TRUE(std::regex_search(text, std::regex{R"("events":\s*\[)"})) << text;
  EXPECT_TRUE(std::regex_search(text, std::regex{R"("afid":\s*\[\s*28\s*\])"})) << text;
}
