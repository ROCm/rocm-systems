// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests for the KFD SMI event messages reported by the public
// amdsmi_get_gpu_event_notification(). Each test registers a synthetic GPU and runs the same public
// flow as the functional events test (init, set mask, get, stop) against a fake /dev/kfd and KFD
// event stream (ScopedFakeKfdEventStream), queuing a kernel event line between the mask and get
// calls. Each payload is built with the kernel's own KFD_EVENT_FMT_* macros (kfd_event_formats.h),
// so a parser format that drifts from them (wrong base, width, or spacing) fails here instead of
// printing stale stack values. Three more tests compare that header, the event and trigger enums,
// and the SMI ioctl definitions in rocm_smi's kfd_ioctl.h with the kernel's upstream master, so a
// kernel change is caught too. Two more check that every event and format the kernel defines is
// handled and that no value the kernel sends is dropped from the message. The rest make the fake
// kernel fail the init, mask and stop calls, or serve two GPUs, to check how the library reports
// and recovers.
// The upstream comparisons use test_upstream_drift_utils.h: if upstream cannot be fetched, they are
// not run and a message says why (for example a 429 rate limit). The header comes from
// git.kernel.org, then from GitHub. The newest upstream commit that changed it is printed with each
// comparison, next to the commit last verified (kKfdIoctlUpstream). The two local headers are read
// from kfd_headers/ next to the test binary, where the tests package installs them, and from the
// source tree when the tests run from the build directory.
//
// See docs/design/faking-external-interfaces.md for the fake-device pattern.
//
// Environment:
//   AMDSMI_KFD_IOCTL_MAINLINE_FILE=<path> read upstream's kfd_ioctl.h from a local file

#include "kfd_event_formats.h"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "amd_smi/impl/amd_smi_utils.h"
#include "rocm_smi/kfd_ioctl.h"
#include "rocm_smi/rocm_smi_evt_notif.h"
#include "rocm_smi/rocm_smi_utils.h"
#include "test_base.h"
#include "test_common.h"
#include "test_fixture_utils.h"
#include "test_upstream_drift_utils.h"

namespace {

using amd::smi::testing::CollapseSpaces;
using amd::smi::testing::DescribeEnumDifferences;
using amd::smi::testing::EnumValues;
using amd::smi::testing::ExtractDefine;
using amd::smi::testing::ExtractStruct;
using amd::smi::testing::FetchResult;
using amd::smi::testing::FetchUpstream;
using amd::smi::testing::JoinContinuedLines;
using amd::smi::testing::ParseEnum;
using amd::smi::testing::RegisterFakeKfdVersion;
using amd::smi::testing::ReportUnableToVerify;
using amd::smi::testing::ScopedFakeIoctl;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::UpstreamRecord;
using amd::smi::testing::UpstreamSource;

// Builds a payload with the kernel's own KFD_EVENT_FMT_* macro; the macro stringifies the call.
#define KFD_PAYLOAD(call) \
  KfdPayload { Payload(call), #call, __FILE__, __LINE__ }

// A macro call that expands to a format followed by its arguments, reduced to the format.
#define KFD_FIRST_ARG_(first, ...) first
#define KFD_FIRST_ARG(...) KFD_FIRST_ARG_(__VA_ARGS__)

// `event` is the suffix shared by AMDSMI_EVT_NOTIF_<event> and KFD_SMI_EVENT_<event>, `format` the
// suffix of KFD_EVENT_FMT_<format>, and `args` any arguments with the right count for the macro.
#define KFD_EVENT_ROW(event, format, args, unreported)                          \
  {AMDSMI_EVT_NOTIF_##event, "KFD_SMI_EVENT_" #event, "KFD_EVENT_FMT_" #format, \
   KFD_FIRST_ARG(KFD_EVENT_FMT_##format args), unreported}

// A payload plus the source text that built it and where, for verbose and failure output.
struct KfdPayload {
  std::string text;
  const char* built_with;
  const char* file = "";
  int line = 0;
};

// A synthetic GPU with a fake KFD event stream.
class FakeGpuWithKfdEvents {
 public:
  FakeGpuWithKfdEvents() : gpu_(tree_), stream_(gpu_.index()) {}

  amdsmi_processor_handle handle() const { return gpu_.handle(); }
  uint32_t index() const { return gpu_.index(); }
  const FakeGpu& gpu() const { return gpu_; }
  ScopedFakeKfdEventStream& stream() { return stream_; }

 private:
  ScopedAmdsmiInit smi_init_;
  FakeSysfsTree tree_;
  FakeGpu gpu_;
  ScopedFakeKfdEventStream stream_;
};

// Every kernel event the library reports, with the kernel's format for its line. The formats are
// the committed KFD_EVENT_FMT_* macros, so one that changes upstream changes the line the tests
// send; KFD_EVENT_FMT__MatchesMainlineKernelHeader checks the macros against upstream.
struct EventFormat {
  amdsmi_evt_notification_type_t event;
  const char* kernel_event;  // its entry in enum kfd_smi_event
  const char* format_name;   // its macro in kfd_event_formats.h
  const char* format;        // that macro's printf format
  int unreported;            // values in the line that the library leaves out on purpose
};

// A kernel line with a sample value for every conversion in `format`, and how many there are.
struct SampleLine {
  std::string text;
  int values = 0;
};

constexpr size_t kPayloadBufferSize = 256;  // larger than any message the tests build

// Lines that identify kfd_ioctl.h, present in every kernel since it was added (v3.19). Only a fetch
// with none of them is rejected, so renaming one upstream does not hide a change.
constexpr const char* kKfdIoctlExpectedText[] = {
    "#define KFD_IOCTL_H_INCLUDED",  // the include guard, near the top
    "AMDKFD_COMMAND_END",            // the last ioctl number, near the bottom
};

// kfd_event_formats.h matched this upstream file for its KFD_EVENT_FMT_* macros, and rocm_smi's
// kfd_ioctl.h for the SMI event enums and ioctl definitions. Update last_verified_commit and the
// two dates when both copies are refreshed from upstream.
constexpr UpstreamSource kKfdIoctlUpstream = {
    "kfd_ioctl.h",
    "https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git"
    "/plain/include/uapi/linux/kfd_ioctl.h",
    "https://raw.githubusercontent.com/torvalds/linux/master/include/uapi/linux/kfd_ioctl.h",
    "https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git"
    "/atom/include/uapi/linux/kfd_ioctl.h",
    "AMDSMI_KFD_IOCTL_MAINLINE_FILE",
    "5b1541c7b0dae224bec29c626ca31a0c31b57d6b",
    "2026-08-12",
    "2026-12-02",
    kKfdIoctlExpectedText,
    std::size(kKfdIoctlExpectedText),
};

// Where the tests package installs the two local headers, relative to the test binary.
constexpr const char* kInstalledHeadersDir = "kfd_headers";

// The enums whose numbers the library relies on: the event ids and the trigger values.
constexpr const char* kKfdEnums[] = {"kfd_smi_event", "KFD_MIGRATE_TRIGGERS",
                                     "KFD_QUEUE_EVICTION_TRIGGERS", "KFD_SVM_UNMAP_TRIGGERS"};

// The library's copy of kfd_ioctl.h, relative to this test directory.
constexpr const char* kTestDirectory = "/tests/amd_smi_test/";
constexpr const char* kLibraryKfdHeader = "/rocm_smi/include/rocm_smi/kfd_ioctl.h";

// What the library's SMI event ioctl calls are built from.
constexpr const char* kSmiIoctlDefines[] = {
    "AMDKFD_IOCTL_BASE",     "AMDKFD_IOR",
    "AMDKFD_IOWR",           "AMDKFD_IOC_GET_VERSION",
    "AMDKFD_IOC_SMI_EVENTS", "KFD_SMI_EVENT_MASK_FROM_INDEX",
    "KFD_SMI_EVENT_MSG_SIZE"};
constexpr const char* kSmiIoctlStructs[] = {"kfd_ioctl_get_version_args",
                                            "kfd_ioctl_smi_events_args"};

// GPU_POST_RESET sends the reset cause too but reports only the sequence number, on purpose.
const EventFormat kEventFormats[] = {
    KFD_EVENT_ROW(VMFAULT, VMFAULT, (0, 0), 0),
    KFD_EVENT_ROW(THERMAL_THROTTLE, THERMAL_THROTTLING, (0, 0), 0),
    KFD_EVENT_ROW(GPU_PRE_RESET, UPDATE_GPU_RESET, (0, 0), 0),
    KFD_EVENT_ROW(GPU_POST_RESET, UPDATE_GPU_RESET, (0, 0), 1),
    KFD_EVENT_ROW(MIGRATE_START, MIGRATE_START, (0, 0, 0, 0, 0, 0, 0, 0, 0), 0),
    KFD_EVENT_ROW(MIGRATE_END, MIGRATE_END, (0, 0, 0, 0, 0, 0, 0, 0), 0),
    KFD_EVENT_ROW(PAGE_FAULT_START, PAGEFAULT_START, (0, 0, 0, 0, 0), 0),
    KFD_EVENT_ROW(PAGE_FAULT_END, PAGEFAULT_END, (0, 0, 0, 0, 0), 0),
    KFD_EVENT_ROW(QUEUE_EVICTION, QUEUE_EVICTION, (0, 0, 0, 0), 0),
    KFD_EVENT_ROW(QUEUE_RESTORE, QUEUE_RESTORE, (0, 0, 0, 0), 0),
    KFD_EVENT_ROW(UNMAP_FROM_GPU, UNMAP_FROM_GPU, (0, 0, 0, 0, 0, 0), 0),
    KFD_EVENT_ROW(PROCESS_START, PROCESS, (0, 0), 0),
    KFD_EVENT_ROW(PROCESS_END, PROCESS, (0, 0), 0),
};

// What FormatEvtNotifMessage() reports for an event number it has no case for.
constexpr const char* kUnknownEventMessage = "Unknown event received";

// The reader strips the trailing newline before handing the payload to the parser.
__attribute__((format(printf, 1, 2))) std::string Payload(const char* fmt, ...) {
  char buf[kPayloadBufferSize];
  va_list args;
  va_start(args, fmt);
  vsnprintf(buf, sizeof(buf), fmt, args);
  va_end(args);
  std::string out(buf);
  if (!out.empty() && out.back() == '\n') {
    out.pop_back();
  }
  return out;
}

// kfd_event_formats.h sits next to this source file.
std::string CommittedHeaderPath() {
  const std::string source = __FILE__;
  return FindTestDataFile(kInstalledHeadersDir, "kfd_event_formats.h",
                          source.substr(0, source.find_last_of('/') + 1) + "kfd_event_formats.h");
}

// KFD_EVENT_FMT_* name -> definition, with continuation lines joined and whitespace collapsed so
// reformatting the header does not read as drift.
std::map<std::string, std::string> ExtractFormats(const std::string& text) {
  const std::string kDefine = "#define KFD_EVENT_FMT_";
  std::map<std::string, std::string> formats;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    const size_t start = line.find_first_not_of(" \t");
    if (start == std::string::npos || line.compare(start, kDefine.size(), kDefine) != 0) {
      continue;
    }
    const std::string def = CollapseSpaces(JoinContinuedLines(in, line.substr(start)));
    const size_t name_begin = std::string("#define ").size();
    const size_t paren = def.find('(', name_begin);
    if (paren != std::string::npos) {
      formats[def.substr(name_begin, paren - name_begin)] = def;
    }
  }
  return formats;
}

std::string LibraryKfdHeaderPath() {
  const std::string source = __FILE__;
  return FindTestDataFile(kInstalledHeadersDir, "kfd_ioctl.h",
                          source.substr(0, source.find(kTestDirectory)) + kLibraryKfdHeader);
}

// What to do when an upstream drift test fails; `what_to_copy` names the file to refresh.
std::string KfdRefreshSteps(const std::string& what_to_copy) {
  return amd::smi::testing::UpstreamRefreshSteps(
      kKfdIoctlUpstream, what_to_copy,
      "  3. Handle each new or changed event and field in FormatEvtNotifMessage() "
      "(rocm_smi/src/rocm_smi_evt_notif.cc), the kEventFormats table in this file and the "
      "AMDSMI_EVT_NOTIF_* values in include/amd_smi/amdsmi.h. "
      "GpuUnit.KFD_EVENT_FMT__EveryKernel* name what is missing.\n"
      "  4. Rerun amdsmitst --gtest_filter='GpuUnit.KFD_EVENT_FMT__*'.");
}

// The upstream header was fetched, so the missing piece is the local copy; say so.
std::string LocalFileMissingReason(const std::string& path, const FetchResult& upstream) {
  return "upstream was fetched (" + upstream.source + ") but " + path +
         " could not be read; the tests package installs it in " + kInstalledHeadersDir +
         "/ next to the test binary, and runs from the build directory use the source tree";
}

// Fetches upstream and reads the committed copy at `path`. When either is missing, reports why
// `what` cannot be compared and returns false.
bool LoadForComparison(const std::string& what, const std::string& path,
                       const FetchResult** upstream, std::string* copy) {
  *upstream = &FetchUpstream(kKfdIoctlUpstream);
  if (!(*upstream)->unable_reason.empty()) {
    ReportUnableToVerify(kKfdIoctlUpstream, what, (*upstream)->unable_reason);
    return false;
  }
  *copy = ReadTextFile(path);
  if (copy->empty()) {
    ReportUnableToVerify(kKfdIoctlUpstream, what, LocalFileMissingReason(path, **upstream));
    return false;
  }
  return true;
}

// Every event type, as the functional events test selects them.
constexpr uint64_t AllEventsMask() {
  uint64_t mask = 0;
  for (int event = AMDSMI_EVT_NOTIF_FIRST; event <= AMDSMI_EVT_NOTIF_LAST; ++event) {
    mask |= AMDSMI_EVENT_MASK_FROM_INDEX(event);
  }
  return mask;
}

amdsmi_status_t InitEventNotification(const FakeGpu& gpu,
                                      amdsmi_status_t expected = AMDSMI_STATUS_SUCCESS) {
  DISPLAY_AMDSMI_API("amdsmi_init_gpu_event_notification", "card=" + gpu.card(), IsVerbose());
  const amdsmi_status_t ret = amdsmi_init_gpu_event_notification(gpu.handle());
  DISPLAY_AMDSMI_STATUS(IsVerbose(), __FILE__, __LINE__, ret, expected);
  return ret;
}

amdsmi_status_t StopEventNotification(const FakeGpu& gpu) {
  DISPLAY_AMDSMI_API("amdsmi_stop_gpu_event_notification", "card=" + gpu.card(), IsVerbose());
  const amdsmi_status_t ret = amdsmi_stop_gpu_event_notification(gpu.handle());
  DISPLAY_AMDSMI_STATUS(IsVerbose(), __FILE__, __LINE__, ret, AMDSMI_STATUS_SUCCESS);
  return ret;
}

amdsmi_status_t SetEventMask(const FakeGpu& gpu, uint64_t mask,
                             amdsmi_status_t expected = AMDSMI_STATUS_SUCCESS) {
  std::ostringstream desc;
  desc << "card=" << gpu.card() << ", mask=0x" << std::hex << mask;
  DISPLAY_AMDSMI_API("amdsmi_set_gpu_event_notification_mask", desc.str(), IsVerbose());
  const amdsmi_status_t ret = amdsmi_set_gpu_event_notification_mask(gpu.handle(), mask);
  DISPLAY_AMDSMI_STATUS(IsVerbose(), __FILE__, __LINE__, ret, expected);
  return ret;
}

amdsmi_status_t InitEventNotification(FakeGpuWithKfdEvents& gpu,
                                      amdsmi_status_t expected = AMDSMI_STATUS_SUCCESS) {
  return InitEventNotification(gpu.gpu(), expected);
}

amdsmi_status_t StopEventNotification(FakeGpuWithKfdEvents& gpu) {
  return StopEventNotification(gpu.gpu());
}

amdsmi_status_t SetEventMask(FakeGpuWithKfdEvents& gpu, uint64_t mask,
                             amdsmi_status_t expected = AMDSMI_STATUS_SUCCESS) {
  return SetEventMask(gpu.gpu(), mask, expected);
}

// Reads the queued events without waiting, since they are already queued.
amdsmi_status_t GetEvents(uint32_t capacity, std::vector<amdsmi_evt_notification_data_t>* data,
                          uint32_t* num_elem, amdsmi_status_t expected) {
  constexpr int kNoWaitMs = 0;
  data->assign(capacity, amdsmi_evt_notification_data_t{});
  *num_elem = capacity;
  DISPLAY_AMDSMI_API(
      "amdsmi_get_gpu_event_notification",
      "timeout_ms=" + std::to_string(kNoWaitMs) + ", num_elem=" + std::to_string(capacity),
      IsVerbose());
  const amdsmi_status_t ret = amdsmi_get_gpu_event_notification(kNoWaitMs, num_elem, data->data());
  DISPLAY_AMDSMI_STATUS(IsVerbose(), __FILE__, __LINE__, ret, expected);
  return ret;
}

// Selects every event with amdsmi_set_gpu_event_notification_mask(), as a real caller must (the
// kernel sends nothing until then), queues `payload` as kernel event number `event` on a synthetic
// GPU's fake KFD event stream, and reads it back through amdsmi_get_gpu_event_notification().
// Checks the event, the GPU handle and that the reported message equals `expected`. With verbose
// output on, prints what is verified, how, the APIs called and their status, and whether the
// message matched.
void ExpectEvtMessage(const char* what, uint32_t event, const KfdPayload& payload,
                      const std::string& expected) {
  ::testing::ScopedTrace trace(payload.file, payload.line, what);
  constexpr uint32_t kBufferSize = 4;  // room for more than the one event queued

  FakeGpuWithKfdEvents gpu;
  if (IsVerbose()) {
    std::cout << "\t### " << what << "\n"
              << "\t      built with               : " << payload.built_with << "\n"
              << "\t      kernel line (input)      : " << payload.text << " (event " << event << ")"
              << std::endl;
  }
  ASSERT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(SetEventMask(gpu, AllEventsMask()), AMDSMI_STATUS_SUCCESS);
  gpu.stream().Write(event, payload.text);

  uint32_t num_elem = 0;
  std::vector<amdsmi_evt_notification_data_t> data;
  ASSERT_EQ(GetEvents(kBufferSize, &data, &num_elem, AMDSMI_STATUS_SUCCESS), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_elem, 1u);
  // An unknown event number is reported as it came, so it is no valid event type. Copy the bytes:
  // loading it as the enum is undefined behavior, which UBSan reports.
  static_assert(sizeof(amdsmi_evt_notification_type_t) == sizeof(uint32_t), "read as a uint32_t");
  uint32_t reported_event = 0;
  std::memcpy(&reported_event, &data[0].event, sizeof(reported_event));
  EXPECT_EQ(reported_event, event);
  EXPECT_EQ(data[0].processor_handle, gpu.handle());
  const std::string actual = data[0].message;
  if (IsVerbose()) {
    std::cout << "\t      library message (output) : " << actual << "\n"
              << "\t      test requires            : " << expected << "\n"
              << "\t===> " << (actual == expected ? "VERIFIED" : "MISMATCH") << std::endl;
  }
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
}

SampleLine MakeSampleLine(const std::string& format) {
  constexpr const char* kFlagsWidthAndLength = "0123456789.-+ #lhzjt";
  constexpr const char* kSupportedConversions = "dxucs";
  SampleLine line;
  for (size_t i = 0; i < format.size(); ++i) {
    if (format[i] != '%') {
      line.text += format[i];
      continue;
    }
    size_t end = i + 1;
    while (end < format.size() && std::strchr(kFlagsWidthAndLength, format[end]) != nullptr) {
      ++end;
    }
    const char conversion = end < format.size() ? format[end] : '\0';
    if (conversion == '%') {
      line.text += '%';
    } else if (conversion == '\0' || std::strchr(kSupportedConversions, conversion) == nullptr) {
      ADD_FAILURE() << "Format \"" << format << "\" uses a conversion this test does not build";
      return line;
    } else {
      line.text += conversion == 's' ? "name" : (conversion == 'c' ? "R" : "1");
      ++line.values;
    }
    i = end;
  }
  while (!line.text.empty() && line.text.back() == '\n') {
    line.text.pop_back();
  }
  return line;
}

// The library reports "label: value" fields separated by two spaces.
std::vector<std::string> SplitFields(const std::string& message) {
  constexpr const char* kSeparator = "  ";
  std::vector<std::string> fields;
  size_t start = 0;
  for (;;) {
    const size_t end = message.find(kSeparator, start);
    fields.push_back(message.substr(start, end == std::string::npos ? end : end - start));
    if (end == std::string::npos) {
      return fields;
    }
    start = end + std::strlen(kSeparator);
  }
}

int CountReportedFields(const std::string& message) {
  const std::vector<std::string> fields = SplitFields(message);
  return static_cast<int>(std::count_if(fields.begin(), fields.end(), [](const std::string& field) {
    return field.find(':') != std::string::npos;
  }));
}

// Queues `payload` as `event` on a GPU that has init and the mask done, reads it back through
// amdsmi_get_gpu_event_notification() and returns the message the library reports.
std::string ReadReportedMessage(FakeGpuWithKfdEvents& gpu, uint32_t event,
                                const std::string& payload) {
  constexpr uint32_t kBufferSize = 4;  // room for more than the one event queued
  gpu.stream().Write(event, payload);
  uint32_t num_elem = 0;
  std::vector<amdsmi_evt_notification_data_t> data;
  if (GetEvents(kBufferSize, &data, &num_elem, AMDSMI_STATUS_SUCCESS) != AMDSMI_STATUS_SUCCESS ||
      num_elem != 1u) {
    ADD_FAILURE() << "Expected one event for event number " << event << ", got " << num_elem;
    return "";
  }
  return data[0].message;
}

const EventFormat* FindEventFormat(const std::string& kernel_event) {
  const auto row =
      std::find_if(std::begin(kEventFormats), std::end(kEventFormats),
                   [&](const EventFormat& r) { return kernel_event == r.kernel_event; });
  return row == std::end(kEventFormats) ? nullptr : &*row;
}

size_t OpenFdCount() {
  return static_cast<size_t>(
      std::distance(std::filesystem::directory_iterator("/proc/self/fd"), {}));
}

// How many descriptors init and stop leave open, net, on a healthy kernel (the library closes the
// event stream the fake hands it, so this is not zero).
long HealthyFdChange() {
  FakeGpuWithKfdEvents gpu;
  const size_t before = OpenFdCount();
  InitEventNotification(gpu);
  StopEventNotification(gpu);
  return static_cast<long>(OpenFdCount()) - static_cast<long>(before);
}

// Layers a misbehaving kernel over the healthy fake and checks that init reports `expected`. Then,
// with the kernel healthy again, checks that init succeeds and that the failed attempt left no
// descriptor open, such as /dev/kfd.
void ExpectInitFailsThenRecovers(const char* what,
                                 const std::function<void(ScopedFakeIoctl&)>& break_kernel,
                                 amdsmi_status_t expected) {
  const long healthy_change = HealthyFdChange();
  FakeGpuWithKfdEvents gpu;
  const size_t fds_before = OpenFdCount();
  if (IsVerbose()) {
    std::cout << "\t### " << what << std::endl;
  }
  {
    ScopedFakeIoctl broken_kernel;
    break_kernel(broken_kernel);
    EXPECT_EQ(InitEventNotification(gpu, expected), expected) << what;
  }
  ASSERT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS) << what << ", then healthy";
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(static_cast<long>(OpenFdCount()) - static_cast<long>(fds_before), healthy_change)
      << what << ": the failed init left a descriptor open";
}

}  // namespace

// The tests below pass each value to the kernel's macro with its parameter name in a comment
// (/*pid=*/...). The kernel sends most numbers in hex and the library reports some of them in
// decimal, so a test notes both forms where they differ. Addresses and sizes are wider than 32
// bits, so reading them into a 32-bit field would cut them.
//
// Keep these in step with FormatEvtNotifMessage() in rocm_smi_evt_notif.cc. For each event add a
// test for a full line and, when older kernels send fewer fields, one for the older line.

TEST(GpuUnit, KFD_EVENT_FMT__GpuPreResetReportsSequenceAndCause) {
  // Sequence number: sent as 0x1f, reported as 31.
  ExpectEvtMessage("GPU_PRE_RESET: reset sequence number (hex) and reset cause text",
                   AMDSMI_EVT_NOTIF_GPU_PRE_RESET,
                   KFD_PAYLOAD(KFD_EVENT_FMT_UPDATE_GPU_RESET(/*reset_seq_num=*/0x1fu,
                                                              /*reset_cause=*/"GPU hang")),
                   "reset sequence number: 31  reset cause: GPU hang");
}

TEST(GpuUnit, KFD_EVENT_FMT__GpuPreResetWithEmptyCause) {
  ExpectEvtMessage("GPU_PRE_RESET: an empty reset cause still reports the sequence number",
                   AMDSMI_EVT_NOTIF_GPU_PRE_RESET,
                   KFD_PAYLOAD(KFD_EVENT_FMT_UPDATE_GPU_RESET(/*reset_seq_num=*/0x1fu,
                                                              /*reset_cause=*/"")),
                   "reset sequence number: 31  reset cause: ");
}

TEST(GpuUnit, KFD_EVENT_FMT__GpuPostResetReportsOnlySequence) {
  ExpectEvtMessage("GPU_POST_RESET: only the reset sequence number is reported",
                   AMDSMI_EVT_NOTIF_GPU_POST_RESET,
                   KFD_PAYLOAD(KFD_EVENT_FMT_UPDATE_GPU_RESET(/*reset_seq_num=*/0x1fu,
                                                              /*reset_cause=*/"GPU hang")),
                   "reset sequence number: 31");
}

TEST(GpuUnit, KFD_EVENT_FMT__ThermalThrottle) {
  ExpectEvtMessage("THERMAL_THROTTLE: 64-bit hex bitmask and counter",
                   AMDSMI_EVT_NOTIF_THERMAL_THROTTLE,
                   KFD_PAYLOAD(KFD_EVENT_FMT_THERMAL_THROTTLING(/*bitmask=*/0xdeadbeefcafeULL,
                                                                /*counter=*/0x10ULL)),
                   "bitmask: 0xdeadbeefcafe  counter: 0x10");
}

TEST(GpuUnit, KFD_EVENT_FMT__VmFault) {
  // Pid: sent as 0x1a2b, reported as 6699.
  ExpectEvtMessage("VMFAULT: pid (hex) and task name", AMDSMI_EVT_NOTIF_VMFAULT,
                   KFD_PAYLOAD(KFD_EVENT_FMT_VMFAULT(/*pid=*/0x1a2bu, /*task_name=*/"myapp")),
                   "PID: 6699  task name: myapp");
}

TEST(GpuUnit, KFD_EVENT_FMT__VmFaultWithEmptyTaskName) {
  ExpectEvtMessage("VMFAULT: a process with an empty name reports an empty task name, not N/A",
                   AMDSMI_EVT_NOTIF_VMFAULT,
                   KFD_PAYLOAD(KFD_EVENT_FMT_VMFAULT(/*pid=*/0x1a2bu, /*task_name=*/"")),
                   "PID: 6699  task name: ");
}

TEST(GpuUnit, KFD_EVENT_FMT__VmFaultTaskNameWithSpace) {
  ExpectEvtMessage("VMFAULT: a task name with a space is reported whole, not cut at the space",
                   AMDSMI_EVT_NOTIF_VMFAULT,
                   KFD_PAYLOAD(KFD_EVENT_FMT_VMFAULT(/*pid=*/0x1a2bu, /*task_name=*/"Web Content")),
                   "PID: 6699  task name: Web Content");
}

TEST(GpuUnit, KFD_EVENT_FMT__MigrateStart) {
  // Start 0x7f12abcd1234 and size 0x200001000 (8 GiB + 4 KiB) are both wider than 32 bits. The
  // trigger is the enum value the kernel sends, here 3 (KFD_MIGRATE_TRIGGER_TTM_EVICTION).
  ExpectEvtMessage(
      "MIGRATE_START: 64-bit hex start and size (not decimal, not truncated to 32 bits), "
      "from/to and locations",
      AMDSMI_EVT_NOTIF_MIGRATE_START,
      KFD_PAYLOAD(KFD_EVENT_FMT_MIGRATE_START(
          /*ns=*/123456789012LL, /*pid=*/4321, /*start=*/0x7f12abcd1234UL, /*size=*/0x200001000UL,
          /*from=*/1u, /*to=*/2u, /*prefetch_loc=*/0xau, /*preferred_loc=*/0xbu,
          /*trigger=*/KFD_MIGRATE_TRIGGER_TTM_EVICTION)),
      "ns: 123456789012  pid: 4321  start: 0x7f12abcd1234  size: 0x200001000  from: 0x1  to: 0x2"
      "  prefetch_loc: 0xa  preferred_loc: 0xb  migrate_trigger: 3");
}

TEST(GpuUnit, KFD_EVENT_FMT__MigrateEndReportsNegativeErrorCode) {
  // The trigger is 2 (KFD_MIGRATE_TRIGGER_PAGEFAULT_CPU). The error code is a negative errno, -12
  // (ENOMEM), so reading it as unsigned would print a huge number.
  ExpectEvtMessage(
      "MIGRATE_END: 64-bit hex start and size, and a negative error_code reported as signed",
      AMDSMI_EVT_NOTIF_MIGRATE_END,
      KFD_PAYLOAD(KFD_EVENT_FMT_MIGRATE_END(
          /*ns=*/5LL, /*pid=*/77, /*start=*/0xabcdef012345UL, /*size=*/0x100000010UL, /*from=*/3u,
          /*to=*/0u, /*trigger=*/KFD_MIGRATE_TRIGGER_PAGEFAULT_CPU, /*error_code=*/-12)),
      "ns: 5  pid: 77  start: 0xabcdef012345  size: 0x100000010  from: 0x3  to: 0x0"
      "  migrate_trigger: 2  error_code: -12");
}

TEST(GpuUnit, KFD_EVENT_FMT__PageFaultStart) {
  ExpectEvtMessage(
      "PAGE_FAULT_START: 64-bit hex fault address, node and read/write flag",
      AMDSMI_EVT_NOTIF_PAGE_FAULT_START,
      KFD_PAYLOAD(KFD_EVENT_FMT_PAGEFAULT_START(/*ns=*/9LL, /*pid=*/100,
                                                /*addr=*/0x7ffd12345678UL, /*node=*/0xab12u,
                                                /*rw=*/'W')),
      "ns: 9  pid: 100  addr: 0x7ffd12345678  node: 0xab12  rw: W");
}

TEST(GpuUnit, KFD_EVENT_FMT__PageFaultEnd) {
  ExpectEvtMessage(
      "PAGE_FAULT_END: 64-bit hex fault address, node and the migrate_update flag (label "
      "spelled migrate_update)",
      AMDSMI_EVT_NOTIF_PAGE_FAULT_END,
      KFD_PAYLOAD(KFD_EVENT_FMT_PAGEFAULT_END(/*ns=*/9LL, /*pid=*/100, /*addr=*/0x7ffd12345678UL,
                                              /*node=*/0xab12u, /*migrate_update=*/'M')),
      "ns: 9  pid: 100  addr: 0x7ffd12345678  node: 0xab12  migrate_update: M");
}

TEST(GpuUnit, KFD_EVENT_FMT__QueueEviction) {
  // The trigger is 3 (KFD_QUEUE_EVICTION_TRIGGER_SUSPEND), what a GPU reset reports.
  ExpectEvtMessage("QUEUE_EVICTION: pid, node and trigger are parsed, not left uninitialized",
                   AMDSMI_EVT_NOTIF_QUEUE_EVICTION,
                   KFD_PAYLOAD(KFD_EVENT_FMT_QUEUE_EVICTION(
                       /*ns=*/42LL, /*pid=*/2057, /*node=*/0xabcu,
                       /*evict_trigger=*/KFD_QUEUE_EVICTION_TRIGGER_SUSPEND)),
                   "ns: 42  pid: 2057  node: 0xabc  evict_trigger: 3");
}

TEST(GpuUnit, KFD_EVENT_FMT__QueueRestore) {
  ExpectEvtMessage(
      "QUEUE_RESTORE: pid, node and rescheduled flag are parsed, not left uninitialized",
      AMDSMI_EVT_NOTIF_QUEUE_RESTORE,
      KFD_PAYLOAD(KFD_EVENT_FMT_QUEUE_RESTORE(/*ns=*/42LL, /*pid=*/2057, /*node=*/0xabcu,
                                              /*rescheduled=*/'R')),
      "ns: 42  pid: 2057  node: 0xabc  rescheduled: R");
}

TEST(GpuUnit, KFD_EVENT_FMT__UnmapFromGpu) {
  // Size 0x1deadbeef is wider than 32 bits. The trigger is 2
  // (KFD_SVM_UNMAP_TRIGGER_UNMAP_FROM_CPU).
  ExpectEvtMessage(
      "UNMAP_FROM_GPU: 64-bit hex address and size, node and unmap trigger",
      AMDSMI_EVT_NOTIF_UNMAP_FROM_GPU,
      KFD_PAYLOAD(KFD_EVENT_FMT_UNMAP_FROM_GPU(
          /*ns=*/7LL, /*pid=*/8, /*addr=*/0x123456789abUL, /*size=*/0x1deadbeefUL, /*node=*/0xfu,
          /*unmap_trigger=*/KFD_SVM_UNMAP_TRIGGER_UNMAP_FROM_CPU)),
      "ns: 7  pid: 8  addr: 0x123456789ab  size: 0x1deadbeef  node: 0xf  unmap_trigger: 2");
}

TEST(GpuUnit, KFD_EVENT_FMT__ProcessStartAndEnd) {
  // Pid: sent as 0x3039, reported as 12345.
  ExpectEvtMessage("PROCESS_START: pid (hex) and task name", AMDSMI_EVT_NOTIF_PROCESS_START,
                   KFD_PAYLOAD(KFD_EVENT_FMT_PROCESS(/*pid=*/0x3039u, /*task_name=*/"bash")),
                   "PID: 12345  task: bash");
  ExpectEvtMessage("PROCESS_END: pid (hex) and task name", AMDSMI_EVT_NOTIF_PROCESS_END,
                   KFD_PAYLOAD(KFD_EVENT_FMT_PROCESS(/*pid=*/0x3039u, /*task_name=*/"bash")),
                   "PID: 12345  task: bash");
}

TEST(GpuUnit, KFD_EVENT_FMT__ProcessTaskNameWithSpace) {
  ExpectEvtMessage("PROCESS_START: a task name with a space is reported whole",
                   AMDSMI_EVT_NOTIF_PROCESS_START,
                   KFD_PAYLOAD(KFD_EVENT_FMT_PROCESS(/*pid=*/0x3039u, /*task_name=*/"Web Content")),
                   "PID: 12345  task: Web Content");
  ExpectEvtMessage("PROCESS_END: a task name with a space is reported whole",
                   AMDSMI_EVT_NOTIF_PROCESS_END,
                   KFD_PAYLOAD(KFD_EVENT_FMT_PROCESS(/*pid=*/0x3039u, /*task_name=*/"Web Content")),
                   "PID: 12345  task: Web Content");
}

// The kernel prints a task name or reset cause with %s after a single separator. Text that is
// empty or starts with spaces must come back as sent, and the number before it must survive.
TEST(GpuUnit, KFD_EVENT_FMT__FreeTextIsReportedExactly) {
  for (const char* text : {"", "  lead", "Web Content"}) {
    const std::string label = std::string(" with text [") + text + "]";
    ExpectEvtMessage(("VMFAULT" + label).c_str(), AMDSMI_EVT_NOTIF_VMFAULT,
                     KFD_PAYLOAD(KFD_EVENT_FMT_VMFAULT(/*pid=*/0x1a2bu, text)),
                     std::string("PID: 6699  task name: ") + text);
    ExpectEvtMessage(("GPU_PRE_RESET" + label).c_str(), AMDSMI_EVT_NOTIF_GPU_PRE_RESET,
                     KFD_PAYLOAD(KFD_EVENT_FMT_UPDATE_GPU_RESET(/*reset_seq_num=*/0x1fu, text)),
                     std::string("reset sequence number: 31  reset cause: ") + text);
    ExpectEvtMessage(("PROCESS_START" + label).c_str(), AMDSMI_EVT_NOTIF_PROCESS_START,
                     KFD_PAYLOAD(KFD_EVENT_FMT_PROCESS(/*pid=*/0x3039u, text)),
                     std::string("PID: 12345  task: ") + text);
    ExpectEvtMessage(("PROCESS_END" + label).c_str(), AMDSMI_EVT_NOTIF_PROCESS_END,
                     KFD_PAYLOAD(KFD_EVENT_FMT_PROCESS(/*pid=*/0x3039u, text)),
                     std::string("PID: 12345  task: ") + text);
  }
}

// Literal payloads, not built from kfd_event_formats.h, so they also catch a wrong macro there.
// Modelled on a GPU reset run on a Navi 21 host, with the values copied by hand; node 0x56c7 is
// the KFD gpu_id of that host's second GPU. Kernel line layouts:
//   QUEUE_EVICTION  "<ns> -<pid> <node hex> <trigger>"
//   GPU_PRE_RESET / GPU_POST_RESET  "<reset sequence hex> <cause>"
TEST(GpuUnit, KFD_EVENT_FMT__LiteralPayloads) {
  ExpectEvtMessage("QUEUE_EVICTION: ns, pid, node (hex) and trigger, as seen in a reset run",
                   AMDSMI_EVT_NOTIF_QUEUE_EVICTION,
                   {"510812858298103 -999198 56c7 3", "literal, modelled on a Navi 21 reset run"},
                   "ns: 510812858298103  pid: 999198  node: 0x56c7  evict_trigger: 3");
  ExpectEvtMessage("GPU_PRE_RESET: sequence number with an empty cause",
                   AMDSMI_EVT_NOTIF_GPU_PRE_RESET,
                   {"2 ", "literal, modelled on a Navi 21 reset run"},
                   "reset sequence number: 2  reset cause: ");
  ExpectEvtMessage("GPU_POST_RESET: the same sequence number", AMDSMI_EVT_NOTIF_GPU_POST_RESET,
                   {"2 ", "literal, modelled on a Navi 21 reset run"}, "reset sequence number: 2");
}

// Older kernels (checked against the 5.18 tree and the amdgpu 6.7.0 DKMS driver) send a prefix of
// the current layout for two events. The fields they omit read as N/A instead of stray stack
// values.
//   MIGRATE_END    "<ns> -<pid> @<start>(<size>) <from>-><to> <trigger>"      (no error_code)
//   QUEUE_RESTORE  "<ns> -<pid> <node>"                                      (no rescheduled)
TEST(GpuUnit, KFD_EVENT_FMT__OlderKernelLayoutsReportNotAvailable) {
  ExpectEvtMessage("MIGRATE_END: a kernel without error_code reports it as N/A",
                   AMDSMI_EVT_NOTIF_MIGRATE_END,
                   {"123 -45 @7f1234567000(200000) 1->2 3", "literal, older kernel layout"},
                   "ns: 123  pid: 45  start: 0x7f1234567000  size: 0x200000  from: 0x1  to: 0x2  "
                   "migrate_trigger: 3  error_code: N/A");
  ExpectEvtMessage("QUEUE_RESTORE: a kernel without the rescheduled flag reports it as N/A",
                   AMDSMI_EVT_NOTIF_QUEUE_RESTORE, {"42 -2057 abc", "literal, older kernel layout"},
                   "ns: 42  pid: 2057  node: 0xabc  rescheduled: N/A");
}

// A line shorter than any known layout keeps the fields it does have and reports the rest as N/A.
TEST(GpuUnit, KFD_EVENT_FMT__ShortOrUnparsablePayloadsReportNotAvailable) {
  ExpectEvtMessage("QUEUE_EVICTION: a line cut after the pid keeps ns and pid",
                   AMDSMI_EVT_NOTIF_QUEUE_EVICTION, {"42 -7", "literal, truncated line"},
                   "ns: 42  pid: 7  node: N/A  evict_trigger: N/A");
  ExpectEvtMessage("VMFAULT: an empty payload reports the pid as N/A and an empty task name",
                   AMDSMI_EVT_NOTIF_VMFAULT, {"", "literal, empty payload"},
                   "PID: N/A  task name: ");
  ExpectEvtMessage("MIGRATE_START: text that is not a payload reports every field as N/A",
                   AMDSMI_EVT_NOTIF_MIGRATE_START, {"not a payload", "literal, unparsable text"},
                   "ns: N/A  pid: N/A  start: N/A  size: N/A  from: N/A  to: N/A  "
                   "prefetch_loc: N/A  preferred_loc: N/A  migrate_trigger: N/A");
}

// What this checks, offline: which lines FormatEvtNotifMessage() reports as a parse error, which
// rsmi_event_notification_get() logs. amd-smi supports older kernels, so a line an older kernel
// sends is valid: the trailing fields it leaves out read N/A and it is not an error. Only a line
// with fewer fields than every kernel that sends the event is an error.
//   MIGRATE_END    no error_code on v6.0 to v6.12 (added in v6.13)
//   QUEUE_RESTORE  no rescheduled on v6.0 to v6.11; v6.12 to v6.18 send it as a NUL byte, so the
//                  line ends after the node and a space (fixed by kernel commit 969faea4e9d0)
// It calls the parser directly: a parse error changes only the log, not what the public API
// returns, so the API has nothing to check it by.
// How a mismatch shows: the test FAILS, names the line and says which rule it breaks.
TEST(GpuUnit, KFD_EVENT_FMT__OnlyTruncatedLinesAreParseErrors) {
  constexpr const char* kKeepOlderKernelsValid =
      "amd-smi supports older kernels: their lines stay valid and the fields they leave out read "
      "N/A. Keep MarkRemainingOptional() before this field in FormatEvtNotifMessage(). A field a "
      "newer kernel appends goes after MarkRemainingOptional() too; do not make an older kernel's "
      "line an error.";
  constexpr const char* kTruncatedIsAnError =
      "No kernel that sends this event sends this line, so it must be logged as a parse error. "
      "Only fields an older kernel leaves out may follow MarkRemainingOptional().";

  struct Case {
    uint32_t event;
    const char* line;
    const char* expected_error;  // empty when the line is valid
    const char* rule;
  };
  const Case cases[] = {
      {AMDSMI_EVT_NOTIF_MIGRATE_END, "123 -45 @7f1234567000(200000) 1->2 3", "",
       kKeepOlderKernelsValid},
      {AMDSMI_EVT_NOTIF_QUEUE_RESTORE, "42 -2057 abc", "", kKeepOlderKernelsValid},
      {AMDSMI_EVT_NOTIF_QUEUE_RESTORE, "42 -2057 abc ", "", kKeepOlderKernelsValid},
      {AMDSMI_EVT_NOTIF_MIGRATE_END, "123 -45 @7f1234567000(200000) 1->2",
       "line has 6 of 7 required fields; missing migrate_trigger", kTruncatedIsAnError},
      {AMDSMI_EVT_NOTIF_QUEUE_RESTORE, "42 -2057", "line has 2 of 3 required fields; missing node",
       kTruncatedIsAnError},
      {AMDSMI_EVT_NOTIF_QUEUE_EVICTION, "42 -7",
       "line has 2 of 4 required fields; missing node, evict_trigger", kTruncatedIsAnError},
      {AMDSMI_EVT_NOTIF_VMFAULT, "", "no data after the event number; missing required fields PID",
       kTruncatedIsAnError},
      {AMDSMI_EVT_NOTIF_MIGRATE_START, "not a payload",
       "line does not match the MIGRATE_START format; missing required fields ns, pid, start, "
       "size, from, to, prefetch_loc, preferred_loc, migrate_trigger",
       kTruncatedIsAnError},
  };
  for (const Case& c : cases) {
    EXPECT_EQ(amd::smi::FormatEvtNotifMessage(c.event, c.line).parse_error, c.expected_error)
        << "event " << c.event << ", line \"" << c.line << "\": " << c.rule;
  }
  // The log names the event the line came from.
  EXPECT_EQ(amd::smi::FormatEvtNotifMessage(AMDSMI_EVT_NOTIF_QUEUE_EVICTION, "42 -7").event_name,
            "QUEUE_EVICTION");

  // A full line from the current kernel is never an error.
  for (const EventFormat& row : kEventFormats) {
    const SampleLine line = MakeSampleLine(row.format);
    EXPECT_EQ(amd::smi::FormatEvtNotifMessage(row.event, line.text).parse_error, "")
        << row.kernel_event << ", line \"" << line.text
        << "\": a full line from the current kernel must not be an error.";
  }
}

// Event 0 and 99 have no bit in the mask and the kernel never sends them; the fake passes them
// through so the library's handling can be checked.
TEST(GpuUnit, KFD_EVENT_FMT__NoneAndUnknownEvents) {
  ExpectEvtMessage("NONE: reports its fixed text", AMDSMI_EVT_NOTIF_NONE,
                   {"", "no kernel format (empty payload)"}, "Event type None received");
  ExpectEvtMessage("unknown event number: reports a fixed text", 99,
                   {"anything", "no kernel format (event number 99)"}, "Unknown event received");
}

// The kernel starts with an empty mask and queues only the events the mask selects.
TEST(GpuUnit, KFD_EVENT_FMT__OnlyEventsInTheMaskAreReported) {
  constexpr uint32_t kBufferSize = 4;
  const std::string process = KFD_PAYLOAD(KFD_EVENT_FMT_PROCESS(/*pid=*/0x3039u, "bash")).text;
  const std::string vmfault = KFD_PAYLOAD(KFD_EVENT_FMT_VMFAULT(/*pid=*/0x1a2bu, "myapp")).text;

  FakeGpuWithKfdEvents gpu;
  ASSERT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
  gpu.stream().Write(AMDSMI_EVT_NOTIF_PROCESS_START, process);  // no mask set yet
  ASSERT_EQ(SetEventMask(gpu, AMDSMI_EVENT_MASK_FROM_INDEX(AMDSMI_EVT_NOTIF_VMFAULT)),
            AMDSMI_STATUS_SUCCESS);
  gpu.stream().Write(AMDSMI_EVT_NOTIF_PROCESS_START, process);  // not in the mask
  gpu.stream().Write(AMDSMI_EVT_NOTIF_VMFAULT, vmfault);

  uint32_t num_elem = 0;
  std::vector<amdsmi_evt_notification_data_t> data;
  ASSERT_EQ(GetEvents(kBufferSize, &data, &num_elem, AMDSMI_STATUS_SUCCESS), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_elem, 1u);
  EXPECT_EQ(data[0].event, AMDSMI_EVT_NOTIF_VMFAULT);
  EXPECT_STREQ(data[0].message, "PID: 6699  task name: myapp");

  // Everything queued has been read, so a second read finds nothing.
  EXPECT_EQ(GetEvents(kBufferSize, &data, &num_elem, AMDSMI_STATUS_NO_DATA), AMDSMI_STATUS_NO_DATA);
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, KFD_EVENT_FMT__MatchesMainlineKernelHeader) {
  const std::string what = "kfd_event_formats.h";
  const std::string committed_path = CommittedHeaderPath();
  const FetchResult* fetched = nullptr;
  std::string committed_text;
  if (!LoadForComparison(what, committed_path, &fetched, &committed_text)) {
    return;
  }
  const FetchResult& upstream = *fetched;
  const auto mainline = ExtractFormats(upstream.text);
  ASSERT_FALSE(mainline.empty()) << "Fetched " << kKfdIoctlUpstream.url
                                 << " but it defines no KFD_EVENT_FMT_* macros; the "
                                 << "layouts may have moved or been renamed upstream.";

  const auto committed = ExtractFormats(committed_text);
  if (committed.empty()) {
    ReportUnableToVerify(kKfdIoctlUpstream, what, LocalFileMissingReason(committed_path, upstream));
    return;
  }

  std::ostringstream diff;
  std::ostringstream detail;  // one line per macro, printed in verbose mode
  size_t identical = 0;
  for (const auto& [name, def] : committed) {
    const auto it = mainline.find(name);
    if (it == mainline.end()) {
      diff << "  removed upstream: " << name << "\n";
    } else if (it->second != def) {
      diff << "  changed: " << name << "\n    kfd_event_formats.h: " << def
           << "\n    upstream:            " << it->second << "\n";
    } else {
      ++identical;
    }
    detail << "\t      " << name << ": "
           << (it == mainline.end() ? "removed upstream"
                                    : (it->second != def ? "CHANGED" : "identical"))
           << "\n";
  }
  for (const auto& entry : mainline) {
    if (committed.find(entry.first) == committed.end()) {
      diff << "  added upstream: " << entry.first << "\n";
      detail << "\t      " << entry.first << ": ADDED upstream\n";
    }
  }
  if (IsVerbose()) {
    std::cout << "\t### drift check: kfd_event_formats.h vs " << upstream.source << "\n"
              << "\t      " << UpstreamRecord(kKfdIoctlUpstream, upstream) << "\n"
              << detail.str() << "\t      " << identical << " of " << committed.size()
              << " KFD_EVENT_FMT_* macros identical (whitespace and line breaks ignored)\n"
              << "\t===> " << (diff.str().empty() ? "VERIFIED" : "MISMATCH") << std::endl;
  }

  EXPECT_TRUE(diff.str().empty()) << "kfd_event_formats.h differs from " << kKfdIoctlUpstream.url
                                  << ":\n"
                                  << diff.str()
                                  << KfdRefreshSteps(
                                         "Copy the changed KFD_EVENT_FMT_* macros into "
                                         "tests/amd_smi_test/unit/gpu/kfd_event_formats.h.");
}

// What this checks: the event numbers and trigger values in rocm_smi's kfd_ioctl.h (the enums in
// kKfdEnums) against the same enums in the Linux kernel's master kfd_ioctl.h.
// How a mismatch shows: the test FAILS and lists each entry as "added upstream" (a new event or
// trigger the library does not know), "removed upstream" or "changed" (a different number). It is
// UNVERIFIED, and passes, only when the kernel header cannot be downloaded.
TEST(GpuUnit, KFD_EVENT_FMT__EnumsMatchMainlineKernelHeader) {
  const std::string what = "the event and trigger enums in rocm_smi's kfd_ioctl.h";
  const std::string library_path = LibraryKfdHeaderPath();
  const FetchResult* fetched = nullptr;
  std::string library_text;
  if (!LoadForComparison(what, library_path, &fetched, &library_text)) {
    return;
  }
  const FetchResult& upstream = *fetched;

  if (IsVerbose()) {
    std::cout << "\t### drift check: the event and trigger enums in rocm_smi's kfd_ioctl.h\n"
              << "\t      " << UpstreamRecord(kKfdIoctlUpstream, upstream) << std::endl;
  }
  std::ostringstream all_differences;
  for (const char* name : kKfdEnums) {
    const EnumValues kernel = ParseEnum(upstream.text, name);
    const EnumValues library = ParseEnum(library_text, name);
    ASSERT_FALSE(kernel.empty()) << "Fetched " << kKfdIoctlUpstream.url << " but found no enum "
                                 << name << "; it may have been renamed upstream.";
    ASSERT_FALSE(library.empty()) << "Found no enum " << name << " in " << library_path;

    const std::string differences = DescribeEnumDifferences(library, kernel);
    if (IsVerbose()) {
      std::cout << "\t### enum " << name << ": " << library.size() << " entries here, "
                << kernel.size() << " upstream (" << upstream.source << ")\n"
                << "\t===> " << (differences.empty() ? "VERIFIED" : "MISMATCH") << std::endl;
    }
    if (!differences.empty()) {
      all_differences << "enum " << name << ":\n" << differences;
    }
  }

  EXPECT_TRUE(all_differences.str().empty())
      << "rocm_smi's kfd_ioctl.h differs from " << kKfdIoctlUpstream.url << ":\n"
      << all_differences.str()
      << KfdRefreshSteps(
             "Copy the changed enums (kfd_smi_event and the trigger enums) into "
             "rocm_smi/include/rocm_smi/kfd_ioctl.h.");
}

// What this checks, offline: rocm_smi's kfd_ioctl.h contains every line in kKfdIoctlExpectedText,
// which the drift checks use to tell the kernel header from a proxy or login page. How a mismatch
// shows: the test FAILS and names the missing line, so the list is updated when the copy is
// refreshed.
TEST(GpuUnit, KFD_EVENT_FMT__CommittedHeaderHasEveryExpectedText) {
  const std::string library_path = LibraryKfdHeaderPath();
  const std::string text = ReadTextFile(library_path);
  ASSERT_FALSE(text.empty()) << library_path << " is missing or empty";
  for (const char* expected : kKfdIoctlExpectedText) {
    EXPECT_NE(text.find(expected), std::string::npos)
        << library_path << " does not contain \"" << expected
        << "\". If upstream renamed it, update kKfdIoctlExpectedText to a line that still "
           "identifies kfd_ioctl.h.";
  }
}

// What this checks: the definitions the library's SMI event ioctls are built from, in rocm_smi's
// kfd_ioctl.h (kSmiIoctlDefines and kSmiIoctlStructs: the request numbers for
// AMDKFD_IOC_GET_VERSION and AMDKFD_IOC_SMI_EVENTS, their two argument structs, the event message
// size and the event mask macro), against the Linux kernel's master kfd_ioctl.h. Comments and
// whitespace are ignored. KFD_IOCTL_MINOR_VERSION is not compared: the library's copy is older and
// the library only needs minor version 3 or later. How a mismatch shows: the test FAILS and prints
// the library and upstream text of each changed definition. It is UNVERIFIED, and passes, only when
// the kernel header cannot be downloaded.
TEST(GpuUnit, KFD_EVENT_FMT__SmiIoctlMatchesMainlineKernelHeader) {
  const std::string what = "the SMI event ioctl definitions in rocm_smi's kfd_ioctl.h";
  const std::string library_path = LibraryKfdHeaderPath();
  const FetchResult* fetched = nullptr;
  std::string library_text;
  if (!LoadForComparison(what, library_path, &fetched, &library_text)) {
    return;
  }
  const FetchResult& upstream = *fetched;

  std::ostringstream differences;
  size_t checked = 0;
  const auto compare = [&](const std::string& item, const std::string& library,
                           const std::string& kernel) {
    EXPECT_FALSE(library.empty()) << item << " is not defined in " << library_path;
    ++checked;
    const char* verdict = "identical";
    if (kernel.empty()) {
      differences << "  removed upstream: " << item << "\n";
      verdict = "removed upstream";
    } else if (kernel != library) {
      differences << "  changed: " << item << "\n    here:     " << library
                  << "\n    upstream: " << kernel << "\n";
      verdict = "CHANGED";
    }
    if (IsVerbose()) {
      std::cout << "\t      " << item << ": " << verdict << "\n";
    }
  };
  if (IsVerbose()) {
    std::cout << "\t### drift check: " << what << " vs " << upstream.source << "\n"
              << "\t      " << UpstreamRecord(kKfdIoctlUpstream, upstream) << "\n";
  }
  for (const char* name : kSmiIoctlDefines) {
    compare(name, ExtractDefine(library_text, name), ExtractDefine(upstream.text, name));
  }
  for (const char* name : kSmiIoctlStructs) {
    compare(std::string("struct ") + name, ExtractStruct(library_text, name),
            ExtractStruct(upstream.text, name));
  }
  if (IsVerbose()) {
    std::cout << "\t      " << checked
              << " definitions compared (comments and whitespace ignored)\n"
              << "\t===> " << (differences.str().empty() ? "VERIFIED" : "MISMATCH") << std::endl;
  }

  EXPECT_TRUE(differences.str().empty())
      << "rocm_smi's kfd_ioctl.h differs from " << kKfdIoctlUpstream.url << ":\n"
      << differences.str()
      << KfdRefreshSteps(
             "Copy the changed definitions into rocm_smi/include/rocm_smi/kfd_ioctl.h, and check "
             "how rsmi_event_notification_init() and check_evt_notif_support() in "
             "rocm_smi/src/rocm_smi.cc use them.");
}

// What this checks: for every event, every value the kernel puts on its line reaches the message.
// The line is built from the event's KFD_EVENT_FMT_* format with a sample value for each
// conversion, so it follows the format if it grows a field. A line that carries more values than
// the message reports means the library's parser stops short, as it would for a field a newer
// kernel appends; the parser reads only the fields it knows and ignores the rest. A line the
// parser could not read would show as N/A.
// How a mismatch shows: the test FAILS and names the event, the line sent and the message.
TEST(GpuUnit, KFD_EVENT_FMT__EveryKernelValueIsReported) {
  FakeGpuWithKfdEvents gpu;
  ASSERT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(SetEventMask(gpu, AllEventsMask()), AMDSMI_STATUS_SUCCESS);
  for (const EventFormat& row : kEventFormats) {
    ::testing::ScopedTrace trace(__FILE__, __LINE__, row.kernel_event);
    const SampleLine line = MakeSampleLine(row.format);
    const std::string message = ReadReportedMessage(gpu, row.event, line.text);
    const int reported = CountReportedFields(message);
    const int required = line.values - row.unreported;
    if (IsVerbose()) {
      std::cout << "\t### " << row.kernel_event << " (" << row.format_name << ")\n"
                << "\t      kernel line (input)      : " << line.text << "\n"
                << "\t      library message (output) : " << message << "\n"
                << "\t      values in line           : " << line.values << ", left out on purpose "
                << row.unreported << "\n"
                << "\t      fields reported          : " << reported << ", test requires "
                << required << "\n"
                << "\t===> "
                << (reported == required && message.find("N/A") == std::string::npos ? "VERIFIED"
                                                                                     : "MISMATCH")
                << std::endl;
    }
    EXPECT_EQ(reported, required) << row.kernel_event << ": the kernel line \"" << line.text
                                  << "\" has " << line.values << " values but the message \""
                                  << message << "\" reports " << reported
                                  << ". Parse the missing values in FormatEvtNotifMessage().";
    EXPECT_EQ(message.find("N/A"), std::string::npos)
        << row.kernel_event << ": a full kernel line \"" << line.text << "\" produced N/A in \""
        << message << "\"";
  }
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
}

// What this checks, offline: nothing the kernel defines is left without a parser case. Every event
// in the library's kfd_ioctl.h (except NONE and ALL_PROCESS, which are not events) and every
// KFD_EVENT_FMT_* macro in kfd_event_formats.h has an entry in kEventFormats, every public event
// has one, and the library reports none of them as "Unknown event received".
// How a mismatch shows: the test FAILS and names the event or macro with no entry.
TEST(GpuUnit, KFD_EVENT_FMT__EveryKernelEventAndFormatIsHandled) {
  const std::string library_path = LibraryKfdHeaderPath();
  const EnumValues events = ParseEnum(ReadTextFile(library_path), "kfd_smi_event");
  ASSERT_FALSE(events.empty()) << "Found no enum kfd_smi_event in " << library_path;
  const std::string formats_path = CommittedHeaderPath();
  const auto formats = ExtractFormats(ReadTextFile(formats_path));
  ASSERT_FALSE(formats.empty()) << "Found no KFD_EVENT_FMT_* macros in " << formats_path;

  constexpr const char* kHowToAdd =
      ": add an entry to kEventFormats and a case to FormatEvtNotifMessage()";
  for (const auto& [name, value] : events) {
    if (name == "KFD_SMI_EVENT_NONE" || name == "KFD_SMI_EVENT_ALL_PROCESS") {
      continue;  // not events
    }
    const EventFormat* row = FindEventFormat(name);
    if (row == nullptr) {
      ADD_FAILURE() << name << " = " << value << " is in " << library_path
                    << " but is not in kEventFormats" << kHowToAdd;
      continue;
    }
    EXPECT_EQ(static_cast<long>(row->event), value)
        << name << " has a different number in amdsmi.h and " << library_path;
  }
  for (const EventFormat& row : kEventFormats) {
    EXPECT_NE(events.find(row.kernel_event), events.end())
        << row.kernel_event << " is in kEventFormats but not in " << library_path;
  }
  for (int event = AMDSMI_EVT_NOTIF_FIRST; event <= AMDSMI_EVT_NOTIF_LAST; ++event) {
    EXPECT_TRUE(std::any_of(std::begin(kEventFormats), std::end(kEventFormats),
                            [&](const EventFormat& row) { return row.event == event; }))
        << "Event number " << event << " is in amdsmi.h but not in kEventFormats" << kHowToAdd;
  }
  for (const auto& entry : formats) {
    EXPECT_TRUE(std::any_of(std::begin(kEventFormats), std::end(kEventFormats),
                            [&](const EventFormat& row) { return entry.first == row.format_name; }))
        << entry.first << " is in " << formats_path << " but no event in kEventFormats uses it"
        << kHowToAdd;
  }

  FakeGpuWithKfdEvents gpu;
  ASSERT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(SetEventMask(gpu, AllEventsMask()), AMDSMI_STATUS_SUCCESS);
  for (const EventFormat& row : kEventFormats) {
    ::testing::ScopedTrace trace(__FILE__, __LINE__, row.kernel_event);
    const std::string message =
        ReadReportedMessage(gpu, row.event, MakeSampleLine(row.format).text);
    EXPECT_NE(message, kUnknownEventMessage)
        << row.kernel_event << " has no case in FormatEvtNotifMessage()";
  }
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
}

// The library needs KFD ioctl minor version 3 or later for SMI events.
TEST(GpuUnit, KFD_EVENT_FMT__InitRequiresKfdMinorVersion3) {
  ExpectInitFailsThenRecovers(
      "kernel reports KFD version 1.2",
      [](ScopedFakeIoctl& kernel) { RegisterFakeKfdVersion(kernel, 1, 2); },
      AMDSMI_STATUS_NOT_SUPPORTED);

  FakeGpuWithKfdEvents gpu;
  ScopedFakeIoctl kernel;
  RegisterFakeKfdVersion(kernel, 1, 3);
  EXPECT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS) << "kernel reports KFD version 1.3";
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, KFD_EVENT_FMT__InitWhenKfdVersionQueryFails) {
  ExpectInitFailsThenRecovers(
      "the KFD version ioctl fails",
      [](ScopedFakeIoctl& kernel) { kernel.RegisterFailure(AMDKFD_IOC_GET_VERSION, EIO); },
      AMDSMI_STATUS_NOT_SUPPORTED);
}

// The status follows the errno the kernel sets when it refuses to open the event stream.
TEST(GpuUnit, KFD_EVENT_FMT__InitMapsSmiEventsIoctlErrors) {
  const std::pair<int, amdsmi_status_t> kCases[] = {
      {EPERM, AMDSMI_STATUS_NOT_SUPPORTED},
      {EACCES, AMDSMI_STATUS_NO_PERM},
      {EINVAL, AMDSMI_STATUS_INVAL},
  };
  for (const auto& [error, expected] : kCases) {
    ExpectInitFailsThenRecovers(
        std::strerror(error),
        [error = error](ScopedFakeIoctl& kernel) {
          kernel.RegisterFailure(AMDKFD_IOC_SMI_EVENTS, error);
        },
        expected);
  }
}

TEST(GpuUnit, KFD_EVENT_FMT__InitWhenKernelReturnsNoEventStream) {
  ExpectInitFailsThenRecovers(
      "the SMI events ioctl succeeds but returns no file descriptor",
      [](ScopedFakeIoctl& kernel) {
        kernel.RegisterHandler<kfd_ioctl_smi_events_args>(AMDKFD_IOC_SMI_EVENTS, [](auto& args) {
          args.anon_fd = 0;
          return 0;
        });
      },
      AMDSMI_STATUS_NO_DATA);
}

TEST(GpuUnit, KFD_EVENT_FMT__InitWithoutKfdDeviceReportsFileError) {
  FakeGpuWithKfdEvents gpu;
  {
    ScopedOverride<std::string> missing_device(amd::smi::test_hooks::KfdDevicePath,
                                               amd::smi::test_hooks::SetKfdDevicePath,
                                               "/nonexistent/amdsmi_test_kfd");
    EXPECT_EQ(InitEventNotification(gpu, AMDSMI_STATUS_FILE_ERROR), AMDSMI_STATUS_FILE_ERROR);
  }
  ASSERT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS) << "with /dev/kfd back";
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, KFD_EVENT_FMT__InitWhenEventStreamDescriptorIsInvalid) {
  ExpectInitFailsThenRecovers(
      "the SMI events ioctl returns a file descriptor that is not open",
      [](ScopedFakeIoctl& kernel) {
        kernel.RegisterHandler<kfd_ioctl_smi_events_args>(AMDKFD_IOC_SMI_EVENTS, [](auto& args) {
          // Not a number the library's own open() of /dev/kfd could have been given.
          args.anon_fd = std::numeric_limits<int>::max();
          return 0;
        });
      },
      AMDSMI_STATUS_FILE_ERROR);
}

TEST(GpuUnit, KFD_EVENT_FMT__SetMaskWhenWriteToEventStreamFails) {
  FakeGpuWithKfdEvents gpu;
  int pipe_ends[2];
  ASSERT_EQ(pipe2(pipe_ends, O_CLOEXEC), 0);
  {
    ScopedFakeIoctl kernel;
    kernel.RegisterHandler<kfd_ioctl_smi_events_args>(
        AMDKFD_IOC_SMI_EVENTS, [&pipe_ends](auto& args) {
          args.anon_fd = static_cast<uint32_t>(pipe_ends[0]);
          return 0;
        });
    EXPECT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
  }
  // The library's end of a pipe is read-only, so writing the mask to it fails with EBADF.
  EXPECT_EQ(SetEventMask(gpu, AllEventsMask(), AMDSMI_STATUS_FILE_ERROR), AMDSMI_STATUS_FILE_ERROR);
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);  // closes pipe_ends[0]
  close(pipe_ends[1]);
}

TEST(GpuUnit, KFD_EVENT_FMT__MaskBeforeInitIsRejectedAndStopIsRepeatable) {
  FakeGpuWithKfdEvents gpu;
  EXPECT_EQ(SetEventMask(gpu, AllEventsMask(), AMDSMI_STATUS_NOT_INIT), AMDSMI_STATUS_NOT_INIT);
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS) << "nothing to stop yet";
  ASSERT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS) << "a second stop";
}

// The library opens /dev/kfd once for all GPUs and closes it when the last one stops. A second
// GPU therefore starts without asking for the KFD version again, keeps working after the first
// stops, and the next init after the last stop asks again.
TEST(GpuUnit, KFD_EVENT_FMT__TwoGpusShareOneKfdHandle) {
  constexpr uint32_t kBufferSize = 4;
  FakeGpuWithKfdEvents first;
  ASSERT_EQ(InitEventNotification(first), AMDSMI_STATUS_SUCCESS);

  // Created after the first init, so the second stream's fake kernel serves only the second GPU.
  FakeSysfsTree second_tree;
  FakeGpu second(second_tree, "card1");
  ScopedFakeKfdEventStream second_stream(second.index());
  ASSERT_EQ(InitEventNotification(second), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(second_stream.VersionQueryCount(), 0) << "the second GPU reuses the open /dev/kfd";

  ASSERT_EQ(StopEventNotification(first), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(SetEventMask(second, AllEventsMask()), AMDSMI_STATUS_SUCCESS);
  second_stream.Write(
      AMDSMI_EVT_NOTIF_VMFAULT,
      KFD_PAYLOAD(KFD_EVENT_FMT_VMFAULT(/*pid=*/0x1a2bu, /*task_name=*/"myapp")).text);
  uint32_t num_elem = 0;
  std::vector<amdsmi_evt_notification_data_t> data;
  ASSERT_EQ(GetEvents(kBufferSize, &data, &num_elem, AMDSMI_STATUS_SUCCESS), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_elem, 1u);
  EXPECT_EQ(data[0].processor_handle, second.handle());
  EXPECT_STREQ(data[0].message, "PID: 6699  task name: myapp");

  ASSERT_EQ(StopEventNotification(second), AMDSMI_STATUS_SUCCESS);
  ScopedFakeKfdEventStream third_stream(first.index());
  ASSERT_EQ(InitEventNotification(first), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(third_stream.VersionQueryCount(), 1) << "/dev/kfd was closed when the last GPU stopped";
  EXPECT_EQ(StopEventNotification(first), AMDSMI_STATUS_SUCCESS);
}

// The longest message, from MIGRATE_START with every value at its maximum, fits the message buffer.
TEST(GpuUnit, KFD_EVENT_FMT__LongestMessageIsNotTruncated) {
  const std::string expected =
      "ns: 9223372036854775807  pid: 2147483647  start: 0xffffffffffffffff"
      "  size: 0xffffffffffffffff  from: 0xffffffff  to: 0xffffffff  prefetch_loc: 0xffffffff"
      "  preferred_loc: 0xffffffff  migrate_trigger: 2147483647";
  EXPECT_LT(expected.size(), static_cast<size_t>(AMDSMI_MAX_STRING_LENGTH));
  ExpectEvtMessage(
      "MIGRATE_START: every value at its maximum", AMDSMI_EVT_NOTIF_MIGRATE_START,
      KFD_PAYLOAD(KFD_EVENT_FMT_MIGRATE_START(
          /*ns=*/std::numeric_limits<long long>::max(), /*pid=*/std::numeric_limits<int>::max(),
          /*start=*/std::numeric_limits<unsigned long>::max(),
          /*size=*/std::numeric_limits<unsigned long>::max(),
          /*from=*/std::numeric_limits<unsigned>::max(),
          /*to=*/std::numeric_limits<unsigned>::max(),
          /*prefetch_loc=*/std::numeric_limits<unsigned>::max(),
          /*preferred_loc=*/std::numeric_limits<unsigned>::max(),
          /*trigger=*/std::numeric_limits<int>::max())),
      expected);
}

// amdsmi_cli/subcommands/event.py splits a message at each two-space gap, then on the first ": ",
// and silently drops a piece without one, so every field must have that shape. The exception is
// free text (task name, task, reset cause), which takes the rest of the message; that is covered
// by the CLI's test_cli_event_thread_model.py.
TEST(GpuUnit, KFD_EVENT_FMT__MessageFieldsParseAsLabelAndValueInTheCli) {
  FakeGpuWithKfdEvents gpu;
  ASSERT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(SetEventMask(gpu, AllEventsMask()), AMDSMI_STATUS_SUCCESS);
  for (const EventFormat& row : kEventFormats) {
    ::testing::ScopedTrace trace(__FILE__, __LINE__, row.kernel_event);
    const std::string message =
        ReadReportedMessage(gpu, row.event, MakeSampleLine(row.format).text);
    for (const std::string& field : SplitFields(message)) {
      if (field.empty()) {
        continue;  // the CLI skips these
      }
      const size_t separator = field.find(": ");
      EXPECT_TRUE(separator != std::string::npos && separator > 0)
          << row.kernel_event << ": field \"" << field << "\" in \"" << message
          << "\" has no label and \": \" before its value, so the CLI would drop it";
    }
  }
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
}

// The CLI takes the rest of the message for these labels, as free text can hold two spaces. Keep
// the set equal to _FREE_TEXT_LABELS in amdsmi_cli/subcommands/event.py, which
// test_cli_event_thread_model.py checks against the same set.
TEST(GpuUnit, KFD_EVENT_FMT__FreeTextLabelsAreTheOnesTheCliKnows) {
  const std::set<std::string> kCliFreeTextLabels = {"task name", "task", "reset cause"};
  FakeGpuWithKfdEvents gpu;
  ASSERT_EQ(InitEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(SetEventMask(gpu, AllEventsMask()), AMDSMI_STATUS_SUCCESS);
  std::set<std::string> reported;
  for (const EventFormat& row : kEventFormats) {
    // A text value is reported only when nothing in the line is left out, and it comes last.
    if (std::strstr(row.format, "%s") == nullptr || row.unreported != 0) {
      continue;
    }
    ::testing::ScopedTrace trace(__FILE__, __LINE__, row.kernel_event);
    const std::string message =
        ReadReportedMessage(gpu, row.event, MakeSampleLine(row.format).text);
    const std::string last_field = SplitFields(message).back();
    reported.insert(last_field.substr(0, last_field.find(": ")));
  }
  EXPECT_EQ(reported, kCliFreeTextLabels);
  EXPECT_EQ(StopEventNotification(gpu), AMDSMI_STATUS_SUCCESS);
}
