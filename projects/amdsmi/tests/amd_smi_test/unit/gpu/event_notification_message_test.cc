// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests for the messages that amdsmi_get_gpu_event_notification()
// makes of KFD event records. A non-blocking pipe stands in for the KFD event
// stream of a fake GPU. Each test writes one record in the format the kernel
// uses (the KFD_EVENT_FMT_* macros in the kernel's uapi/linux/kfd_ioctl.h) and
// checks the message.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_main.h"
#include "test_fixture_utils.h"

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

bool AnyEventStreamOpen() {
  for (const auto& dev : amd::smi::RocmSMI::getInstance().devices()) {
    if (dev->evt_notif_anon_fd() != -1) {
      return true;
    }
  }
  return false;
}

// A fake GPU registered with amd-smi whose event stream is a non-blocking pipe.
class FakeEventGpu {
 public:
  explicit FakeEventGpu(const std::string& card)
      : rocm_device_(tree_.root() + "/" + card),
        gpu_device_(rocm_device_.index(), card, amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {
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
    amd::smi::Device& dev = device();
    dev.set_evt_notif_anon_fd(fds[0]);
    dev.set_evt_notif_anon_file_ptr(stream_);
  }
  ~FakeEventGpu() {
    if (stream_ != nullptr) {
      amd::smi::Device& dev = device();
      dev.set_evt_notif_anon_file_ptr(nullptr);
      dev.set_evt_notif_anon_fd(-1);
      fclose(stream_);
    }
    if (write_fd_ >= 0) {
      close(write_fd_);
    }
  }
  FakeEventGpu(const FakeEventGpu&) = delete;
  FakeEventGpu& operator=(const FakeEventGpu&) = delete;

  bool ok() const { return stream_ != nullptr; }
  bool Write(const std::string& record) const {
    return write(write_fd_, record.data(), record.size()) == static_cast<ssize_t>(record.size());
  }

 private:
  amd::smi::Device& device() const {
    return *amd::smi::RocmSMI::getInstance().devices()[rocm_device_.index()];
  }

  FakeSysfsTree tree_;
  ScopedRocmSmiDevice rocm_device_;
  amd::smi::AMDSmiDrm drm_;
  amd::smi::AMDSmiGPUDevice gpu_device_;
  amd::smi::testing::ScopedProcessorRegistration registration_;
  FILE* stream_ = nullptr;
  int write_fd_ = -1;
};

// Writes records of `event` with these payloads (as kfd_smi_event_add() does:
// the event number in hex, a space, then the payload) to a fake GPU's stream
// and returns the messages that amd-smi makes of them, or what went wrong
// instead.
std::vector<std::string> MessagesFor(amdsmi_evt_notification_type_t event,
                                     const std::vector<std::string>& payloads) {
  FakeEventGpu gpu("card_evt0");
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
  // One element more than there are records, to see an extra event.
  std::vector<amdsmi_evt_notification_data_t> data(payloads.size() + 1);
  uint32_t num_elem = static_cast<uint32_t>(data.size());
  const amdsmi_status_t status = amdsmi_get_gpu_event_notification(0, &num_elem, data.data());
  if (status != AMDSMI_STATUS_SUCCESS) {
    return {"<status " + std::to_string(status) + ">"};
  }
  std::vector<std::string> messages;
  for (uint32_t i = 0; i < num_elem; ++i) {
    messages.push_back(data[i].event == event
                           ? std::string(data[i].message)
                           : "<event of type " + std::to_string(data[i].event) + ">");
  }
  return messages;
}

std::string MessageFor(amdsmi_evt_notification_type_t event, const std::string& payload) {
  const std::vector<std::string> messages = MessagesFor(event, {payload});
  return messages.size() == 1 ? messages[0] : "<" + std::to_string(messages.size()) + " events>";
}

}  // namespace

TEST(GpuUnit, EventNotificationMessageOfMigrateStart) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%lx) %x->%x %x:%x %d\n", kNs, kPid, kAddress,
           kSize, 0x1U, kNode, 0xbeefU, 0xffffffffU, 1);
  EXPECT_EQ(MessageFor(AMDSMI_EVT_NOTIF_MIGRATE_START, payload),
            "nd: 3450227315794812  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e  from: 0x1"
            "  to: 0xaadd  prefetch_loc: 0xbeef  preferred_loc: 0xffffffff  migrate_trigger: 1");
}

TEST(GpuUnit, EventNotificationMessageOfMigrateEnd) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%lx) %x->%x %d %d\n", kNs, kPid, kAddress,
           kSize, kNode, 0U, 3, -12);  // error code -ENOMEM
  EXPECT_EQ(MessageFor(AMDSMI_EVT_NOTIF_MIGRATE_END, payload),
            "nd: 3450227315794812  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e  from: 0xaadd"
            "  to: 0x0  migrate_trigger: 3  error_code: -12");

  // A migration that succeeded.
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%lx) %x->%x %d %d\n", kNs, kPid, kAddress,
           kSize, kNode, 0U, 3, 0);
  EXPECT_EQ(MessageFor(AMDSMI_EVT_NOTIF_MIGRATE_END, payload),
            "nd: 3450227315794812  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e  from: 0xaadd"
            "  to: 0x0  migrate_trigger: 3  error_code: 0");

  // Linux 6.8 writes no error code, so the message has none.
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%lx) %x->%x %d\n", kNs, kPid, kAddress, kSize,
           kNode, 0U, 3);
  EXPECT_EQ(MessageFor(AMDSMI_EVT_NOTIF_MIGRATE_END, payload),
            "nd: 3450227315794812  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e  from: 0xaadd"
            "  to: 0x0  migrate_trigger: 3");
}

TEST(GpuUnit, EventNotificationMessageOfPageFaultStart) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%x) %c\n", kNs, kPid, kAddress, kNode, 'W');
  EXPECT_EQ(MessageFor(AMDSMI_EVT_NOTIF_PAGE_FAULT_START, payload),
            "ns: 3450227315794812  pid: 85668  addr: 0x7f12abcd34  node: 0xaadd  rw: W");
}

TEST(GpuUnit, EventNotificationMessageOfPageFaultEnd) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%x) %c\n", kNs, kPid, kAddress, kNode, 'M');
  EXPECT_EQ(
      MessageFor(AMDSMI_EVT_NOTIF_PAGE_FAULT_END, payload),
      "ns: 3450227315794812  pid: 85668  addr: 0x7f12abcd34  node: 0xaadd  migrate_udpate: M");
}

TEST(GpuUnit, EventNotificationMessageOfQueueEviction) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d %x %d\n", kNs, kPid, kNode, 2);
  EXPECT_EQ(MessageFor(AMDSMI_EVT_NOTIF_QUEUE_EVICTION, payload),
            "ns: 3450227315794812  pid: 85668  node: 0xaadd  evict_trigger: 2");
}

TEST(GpuUnit, EventNotificationMessageOfQueueRestore) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d %x %c\n", kNs, kPid, kNode, 'R');
  EXPECT_EQ(MessageFor(AMDSMI_EVT_NOTIF_QUEUE_RESTORE, payload),
            "ns: 3450227315794812  pid: 85668  node: 0xaadd  rescheduled: R");

  // amdgpu 6.16.15 (DKMS) writes a NUL character for a restore that was not
  // rescheduled; the upstream kernel writes '0'.
  const int size = snprintf(payload, sizeof(payload), "%lld -%d %x %c\n", kNs, kPid, kNode, '\0');
  EXPECT_EQ(MessageFor(AMDSMI_EVT_NOTIF_QUEUE_RESTORE, std::string(payload, size)),
            "ns: 3450227315794812  pid: 85668  node: 0xaadd  rescheduled: ");

  // Linux 6.8 ends the record of a restore that was not rescheduled after the node.
  snprintf(payload, sizeof(payload), "%lld -%d %x\n", kNs, kPid, kNode);
  EXPECT_EQ(MessageFor(AMDSMI_EVT_NOTIF_QUEUE_RESTORE, payload),
            "ns: 3450227315794812  pid: 85668  node: 0xaadd  rescheduled: ");
}

TEST(GpuUnit, EventNotificationMessageOfUnmapFromGpu) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  char payload[kPayloadSize];
  snprintf(payload, sizeof(payload), "%lld -%d @%lx(%lx) %x %d\n", kNs, kPid, kAddress, kSize,
           kNode, 2);
  EXPECT_EQ(MessageFor(AMDSMI_EVT_NOTIF_UNMAP_FROM_GPU, payload),
            "ns: 3450227315794812  pid: 85668  addr: 0x7f12abcd34  size: 0x10000a79e  node: 0xaadd"
            "  unmap_trigger: 2");
}

// A record that ends after the timestamp, or before a field that every kernel
// writes, gives its text as it came: not 0 for the fields it lacks, and not the
// values of the complete record before it.
TEST(GpuUnit, EventNotificationMessageOfIncompleteRecord) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  const struct {
    amdsmi_evt_notification_type_t event;
    const char* complete_payload;
    const char* complete_message;
    // Without its last field, which older kernels do not write; nullptr: an
    // incomplete record.
    const char* cut_message;
  } kCases[] = {
      {AMDSMI_EVT_NOTIF_MIGRATE_START, "1 -85668 @7f12abcd34(10000a79e) 1->2 3:4 1\n",
       "nd: 1  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e  from: 0x1  to: 0x2"
       "  prefetch_loc: 0x3  preferred_loc: 0x4  migrate_trigger: 1",
       nullptr},
      {AMDSMI_EVT_NOTIF_MIGRATE_END, "1 -85668 @7f12abcd34(10000a79e) 2->1 3 -12\n",
       "nd: 1  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e  from: 0x2  to: 0x1"
       "  migrate_trigger: 3  error_code: -12",
       "nd: 1  pid: 85668  start: 0x7f12abcd34  size: 0x10000a79e  from: 0x2  to: 0x1"
       "  migrate_trigger: 3"},
      {AMDSMI_EVT_NOTIF_PAGE_FAULT_START, "1 -85668 @7f12abcd34(5) W\n",
       "ns: 1  pid: 85668  addr: 0x7f12abcd34  node: 0x5  rw: W", nullptr},
      {AMDSMI_EVT_NOTIF_PAGE_FAULT_END, "1 -85668 @7f12abcd34(5) M\n",
       "ns: 1  pid: 85668  addr: 0x7f12abcd34  node: 0x5  migrate_udpate: M", nullptr},
      {AMDSMI_EVT_NOTIF_QUEUE_EVICTION, "1 -85668 5 2\n",
       "ns: 1  pid: 85668  node: 0x5  evict_trigger: 2", nullptr},
      {AMDSMI_EVT_NOTIF_QUEUE_RESTORE, "1 -85668 5 R\n",
       "ns: 1  pid: 85668  node: 0x5  rescheduled: R",
       "ns: 1  pid: 85668  node: 0x5  rescheduled: "},
      {AMDSMI_EVT_NOTIF_UNMAP_FROM_GPU, "1 -85668 @7f12abcd34(10000a79e) 5 2\n",
       "ns: 1  pid: 85668  addr: 0x7f12abcd34  size: 0x10000a79e  node: 0x5  unmap_trigger: 2",
       nullptr},
  };
  for (const auto& c : kCases) {
    // The complete record without its last field and, where older kernels do not
    // write that field, without its last two.
    std::string cut = c.complete_payload;
    cut.erase(cut.find_last_of(' '));
    std::vector<std::string> payloads = {c.complete_payload, "2\n", cut + "\n"};
    std::vector<std::string> messages = {c.complete_message, "incomplete record: 2"};
    if (c.cut_message == nullptr) {
      messages.push_back("incomplete record: " + cut);
    } else {
      messages.push_back(c.cut_message);
      cut.erase(cut.find_last_of(' '));
      payloads.push_back(cut + "\n");
      messages.push_back("incomplete record: " + cut);
    }
    EXPECT_EQ(MessagesFor(c.event, payloads), messages) << "event " << c.event;
  }
}
