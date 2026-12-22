/*
 * =============================================================================
 *   ROC Runtime Conformance Release License
 * =============================================================================
 * The University of Illinois/NCSA
 * Open Source License (NCSA)
 *
 * Copyright (c) 2026, Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Developed by:
 *
 *                 AMD Research and AMD ROC Software Development
 *
 *                 Advanced Micro Devices, Inc.
 *
 *                 www.amd.com
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 *  - Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimers.
 *  - Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimers in
 *    the documentation and/or other materials provided with the distribution.
 *  - Neither the names of <Name of Development Group, Name of Institution>,
 *    nor the names of its contributors may be used to endorse or promote
 *    products derived from this Software without specific prior written
 *    permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 *
 */

// Hardware-free tests for the messages that rsmi_event_notification_get()
// makes of KFD event records. A non-blocking pipe stands in for the KFD event
// stream of a fake GPU. Each test writes records in the format the kernel uses
// (the KFD_EVENT_FMT_* macros in the kernel's uapi/linux/kfd_ioctl.h) and
// checks the messages.

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_main.h"

namespace {

// Field values in the types the kernel prints. The pid is not negative (the
// record's '-' is a separator). Addresses and sizes are page numbers printed
// with %lx, so these use more than 32 bits.
constexpr long long kNs = 3450227315794812LL;
constexpr int kPid = 85668;
constexpr unsigned int kNode = 0xaadd;
constexpr unsigned long kAddress = 0x7f12abcd34UL;
constexpr unsigned long kSize = 0x10000a79eUL;
constexpr size_t kPayloadSize = 96;  // KFD_SMI_EVENT_MSG_SIZE
// rocm_smi names a device's shared-memory mutex after its directory.
constexpr char kFakeGpuDir[] = "rsmitst_evt_gpu";

// The part of a message that fits in rsmi_evt_notification_data_t::message.
std::string Visible(const std::string& message) {
  return message.substr(0, MAX_EVENT_NOTIFICATION_MSG_SIZE - 1);
}

bool AnyEventStreamOpen() {
  for (const auto& dev : amd::smi::RocmSMI::getInstance().devices()) {
    if (dev->evt_notif_anon_fd() != -1) {
      return true;
    }
  }
  return false;
}

// A fake GPU added to rocm_smi's device list whose event stream is a
// non-blocking pipe.
class FakeEventGpu {
 public:
  FakeEventGpu() : index_(amd::smi::RocmSMI::getInstance().devices().size()) {
    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices.push_back(
        std::make_shared<amd::smi::Device>(std::string("/nonexistent/") + kFakeGpuDir, nullptr));
    int fds[2];
    if (pipe2(fds, O_CLOEXEC | O_NONBLOCK) != 0) {
      return;
    }
    write_fd_ = fds[1];
    stream_ = fdopen(fds[0], "r");
    if (stream_ == nullptr) {
      close(fds[0]);
      return;
    }
    devices[index_]->set_evt_notif_anon_fd(fds[0]);
    devices[index_]->set_evt_notif_anon_file_ptr(stream_);
  }
  ~FakeEventGpu() {
    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    if (stream_ != nullptr) {
      devices[index_]->set_evt_notif_anon_file_ptr(nullptr);
      devices[index_]->set_evt_notif_anon_fd(-1);
      fclose(stream_);
    }
    if (write_fd_ >= 0) {
      close(write_fd_);
    }
    devices.resize(index_);
    shm_unlink((std::string("/rocm_smi_") + kFakeGpuDir).c_str());
  }
  FakeEventGpu(const FakeEventGpu&) = delete;
  FakeEventGpu& operator=(const FakeEventGpu&) = delete;

  bool ok() const { return stream_ != nullptr; }
  bool Write(const std::string& record) const {
    return write(write_fd_, record.data(), record.size()) == static_cast<ssize_t>(record.size());
  }

 private:
  const size_t index_;
  FILE* stream_ = nullptr;
  int write_fd_ = -1;
};

// Writes records of `event` with these payloads (as kfd_smi_event_add() does:
// the event number in hex, a space, then the payload) to a fake GPU's stream
// and returns the messages that rocm_smi makes of them, or what went wrong
// instead.
std::vector<std::string> MessagesFor(rsmi_evt_notification_type_t event,
                                     const std::vector<std::string>& payloads) {
  FakeEventGpu gpu;
  char prefix[16];
  snprintf(prefix, sizeof(prefix), "%x ", static_cast<unsigned int>(event));
  if (!gpu.ok()) {
    return {"<could not set up the fake event stream>"};
  }
  for (const std::string& payload : payloads) {
    if (!gpu.Write(prefix + payload)) {
      return {"<could not set up the fake event stream>"};
    }
  }
  // One element more than there are records, to see an extra event. The bytes
  // are not 0, so that a message without its terminating NUL shows.
  std::vector<rsmi_evt_notification_data_t> data(payloads.size() + 1);
  memset(data.data(), 'X', data.size() * sizeof(data[0]));
  uint32_t num_elem = static_cast<uint32_t>(data.size());
  const rsmi_status_t status = rsmi_event_notification_get(0, &num_elem, data.data());
  if (status != RSMI_STATUS_SUCCESS) {
    return {"<status " + std::to_string(status) + ">"};
  }
  std::vector<std::string> messages;
  for (uint32_t i = 0; i < num_elem; ++i) {
    const char* message = data[i].message;
    messages.push_back(data[i].event == event
                           ? std::string(message, strnlen(message, sizeof(data[i].message)))
                           : "<event of type " + std::to_string(data[i].event) + ">");
  }
  return messages;
}

std::string MessageFor(rsmi_evt_notification_type_t event, const std::string& payload) {
  const std::vector<std::string> messages = MessagesFor(event, {payload});
  return messages.size() == 1 ? messages[0] : "<" + std::to_string(messages.size()) + " events>";
}

}  // namespace

TEST(RsmiEventNotificationMessage, MigrateStart) {
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%lx) %x->%x %x:%x %d\n", kNs, kPid, kAddress,
           kSize, 0x1U, kNode, 0xbeefU, 0xffffffffU, 1);
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_MIGRATE_START, payload),
            Visible("nd: 3450227315794812  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e"
                    "  from: 0x1  to: 0xaadd  prefetch_loc: 0xbeef  preferred_loc: 0xffffffff"
                    "  migrate_trigger: 1"));

  // prefetch_loc and preferred_loc are visible only when the fields before them
  // are short; migrate_trigger never is.
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_MIGRATE_START, "1 -2 @3(4) 5->6 7:8 9\n"),
            Visible("nd: 1  pid: 2  start: 0x3  size: 0x4  from: 0x5  to: 0x6  prefetch_loc: 0x7"
                    "  preferred_loc: 0x8  migrate_trigger: 9"));
}

TEST(RsmiEventNotificationMessage, MigrateEnd) {
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%lx) %x->%x %d %d\n", kNs, kPid, kAddress,
           kSize, kNode, 0U, 3, -12);  // error code -ENOMEM
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_MIGRATE_END, payload),
            Visible("nd: 3450227315794812  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e"
                    "  from: 0xaadd  to: 0x0  migrate_trigger: 3  error_code: -12"));

  // The error code is visible only when the fields before it are short.
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_MIGRATE_END, "1 -2 @3(4) 5->6 7 -12\n"),
            "nd: 1  pid: 2  start: 0x3  size: 0x4  from: 0x5  to: 0x6  migrate_trigger: 7"
            "  error_code: -12");
}

TEST(RsmiEventNotificationMessage, PageFaultStart) {
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%x) %c\n", kNs, kPid, kAddress, kNode, 'W');
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_PAGE_FAULT_START, payload),
            "ns: 3450227315794812  pid: 85668  addr: 0x7f12abcd34  node: 0xaadd  rw: W");
}

TEST(RsmiEventNotificationMessage, PageFaultEnd) {
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%x) %c\n", kNs, kPid, kAddress, kNode, 'M');
  EXPECT_EQ(
      MessageFor(RSMI_EVT_NOTIF_EVENT_PAGE_FAULT_END, payload),
      "ns: 3450227315794812  pid: 85668  addr: 0x7f12abcd34  node: 0xaadd  migrate_udpate: M");
}

TEST(RsmiEventNotificationMessage, QueueEviction) {
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d %x %d\n", kNs, kPid, kNode, 2);
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_QUEUE_EVICTION, payload),
            "ns: 3450227315794812  pid: 85668  node: 0xaadd  evict_trigger: 2");
}

TEST(RsmiEventNotificationMessage, QueueRestore) {
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d %x %c\n", kNs, kPid, kNode, 'R');
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_QUEUE_RESTORE, payload),
            "ns: 3450227315794812  pid: 85668  node: 0xaadd  rescheduled: R");

  // amdgpu 6.16.15 (DKMS) writes a NUL character for a restore that was not
  // rescheduled; the upstream kernel writes '0'.
  const int size = snprintf(payload, sizeof(payload), "%lld -%d %x %c\n", kNs, kPid, kNode, '\0');
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_QUEUE_RESTORE, std::string(payload, size)),
            "ns: 3450227315794812  pid: 85668  node: 0xaadd  rescheduled: ");
}

TEST(RsmiEventNotificationMessage, UnmapFromGpu) {
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%lx) %x %d\n", kNs, kPid, kAddress, kSize,
           kNode, 2);
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_UNMAP_FROM_GPU, payload),
            Visible("ns: 3450227315794812  pid: 85668  addr: 0x7f12abcd34  size: 0x10000a79e"
                    "  node: 0xaadd  unmap_trigger: 2"));
}

// KFD_EVENT_FMT_PROCESS: the pid in hex, then the task name, which may contain
// spaces.
TEST(RsmiEventNotificationMessage, ProcessStartAndEnd) {
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%x %s\n", kPid, "hold");
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_PROCESS_START, payload), "PID: 85668  task: hold");
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_PROCESS_END, payload), "PID: 85668  task: hold");
  snprintf(payload, sizeof(payload), "%x %s\n", kPid, "Web Content");
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_PROCESS_END, payload), "PID: 85668  task: Web Content");
  // A record without a task name.
  EXPECT_EQ(MessageFor(RSMI_EVT_NOTIF_EVENT_PROCESS_START, "14ea4\n"), "PID:UNKNOWN  task:UNKNOWN");
}

// A record that ends after the timestamp gives 0 for the fields it lacks, not
// the values of the complete record before it.
TEST(RsmiEventNotificationMessage, IncompleteRecord) {
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  const struct {
    rsmi_evt_notification_type_t event;
    const char* complete_payload;
    const char* complete_message;
    const char* incomplete_message;
  } kCases[] = {
      {RSMI_EVT_NOTIF_EVENT_MIGRATE_START, "1 -85668 @7f12abcd34(10000a79e) 1->2 3:4 1\n",
       "nd: 1  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e  from: 0x1  to: 0x2"
       "  prefetch_loc: 0x3  preferred_loc: 0x4  migrate_trigger: 1",
       "nd: 2  pid: 0  start: 0x0  size: 0x0  from: 0x0  to: 0x0  prefetch_loc: 0x0"
       "  preferred_loc: 0x0  migrate_trigger: 0"},
      {RSMI_EVT_NOTIF_EVENT_MIGRATE_END, "1 -85668 @7f12abcd34(10000a79e) 2->1 3 -12\n",
       "nd: 1  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e  from: 0x2  to: 0x1"
       "  migrate_trigger: 3  error_code: -12",
       "nd: 2  pid: 0  start: 0x0  size: 0x0  from: 0x0  to: 0x0  migrate_trigger: 0"
       "  error_code: 0"},
      {RSMI_EVT_NOTIF_EVENT_PAGE_FAULT_START, "1 -85668 @7f12abcd34(5) W\n",
       "ns: 1  pid: 85668  addr: 0x7f12abcd34  node: 0x5  rw: W",
       "ns: 2  pid: 0  addr: 0x0  node: 0x0  rw: "},
      {RSMI_EVT_NOTIF_EVENT_PAGE_FAULT_END, "1 -85668 @7f12abcd34(5) M\n",
       "ns: 1  pid: 85668  addr: 0x7f12abcd34  node: 0x5  migrate_udpate: M",
       "ns: 2  pid: 0  addr: 0x0  node: 0x0  migrate_udpate: "},
      {RSMI_EVT_NOTIF_EVENT_QUEUE_EVICTION, "1 -85668 5 2\n",
       "ns: 1  pid: 85668  node: 0x5  evict_trigger: 2",
       "ns: 2  pid: 0  node: 0x0  evict_trigger: 0"},
      {RSMI_EVT_NOTIF_EVENT_QUEUE_RESTORE, "1 -85668 5 R\n",
       "ns: 1  pid: 85668  node: 0x5  rescheduled: R", "ns: 2  pid: 0  node: 0x0  rescheduled: "},
      {RSMI_EVT_NOTIF_EVENT_UNMAP_FROM_GPU, "1 -85668 @7f12abcd34(10000a79e) 5 2\n",
       "ns: 1  pid: 85668  addr: 0x7f12abcd34  size: 0x10000a79e  node: 0x5  unmap_trigger: 2",
       "ns: 2  pid: 0  addr: 0x0  size: 0x0  node: 0x0  unmap_trigger: 0"},
  };
  for (const auto& c : kCases) {
    EXPECT_EQ(
        MessagesFor(c.event, {c.complete_payload, "2\n"}),
        (std::vector<std::string>{Visible(c.complete_message), Visible(c.incomplete_message)}))
        << "event " << c.event;
  }
}

// A record that has only the event number gives 0 for every field, not the
// values of the record before it.
TEST(RsmiEventNotificationMessage, RecordWithoutPayload) {
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  EXPECT_EQ(MessagesFor(RSMI_EVT_NOTIF_EVENT_QUEUE_EVICTION, {"1 -85668 5 2\n", "\n"}),
            (std::vector<std::string>{"ns: 1  pid: 85668  node: 0x5  evict_trigger: 2",
                                      "ns: 0  pid: 0  node: 0x0  evict_trigger: 0"}));
}
