// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Pins the SMN loop-back count: N entries must yield exactly N passes,
// and a zero count must not re-enter the loop past the end of the image.

#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_main.h"
#include "test_fixture_utils.h"

namespace amd::smi {
int present_reg_state(const char* fname, rsmi_reg_type_t reg_type, rsmi_name_value_t** kv,
                      uint32_t* kvnum);
}  // namespace amd::smi

namespace {

// Mirrors xgmi_regs[]: 8B header, 8B instance header, then 16B per SMN entry.
std::string WriteXgmiImage(uint16_t num_smn_regs) {
  const size_t size = 16 + static_cast<size_t>(num_smn_regs) * 16;
  std::vector<uint8_t> buf(size, 0);

  const uint16_t structure_size = static_cast<uint16_t>(size);
  std::memcpy(&buf[0], &structure_size, sizeof(structure_size));
  buf[5] = 1;  // num_instances
  std::memcpy(&buf[12], &num_smn_regs, sizeof(num_smn_regs));

  for (uint16_t i = 0; i < num_smn_regs; ++i) {
    const size_t offset = 16 + static_cast<size_t>(i) * 16;
    const uint64_t addr = static_cast<uint64_t>(i) + 1;
    const uint32_t value = static_cast<uint32_t>(i) * 10;
    std::memcpy(&buf[offset], &addr, sizeof(addr));
    std::memcpy(&buf[offset + 8], &value, sizeof(value));
  }

  char path[] = "/tmp/amdsmi_xgmi_regs_XXXXXX";
  const int fd = mkstemp(path);
  EXPECT_GE(fd, 0);
  EXPECT_EQ(write(fd, buf.data(), size), static_cast<ssize_t>(size));
  close(fd);
  return std::string(path);
}

// 6 header fields + 4 instance-header fields + 3 fields per SMN entry.
uint32_t ExpectedPairs(uint16_t num_smn_regs) {
  return 10U + 3U * static_cast<uint32_t>(num_smn_regs);
}

void ExpectSmnPasses(uint16_t num_smn_regs) {
  const std::string path = WriteXgmiImage(num_smn_regs);
  rsmi_name_value_t* kv = nullptr;
  uint32_t kvnum = 0;

  EXPECT_EQ(amd::smi::present_reg_state(path.c_str(), RSMI_REG_XGMI, &kv, &kvnum), 0);
  EXPECT_EQ(kvnum, ExpectedPairs(num_smn_regs));

  free(kv);
  remove(path.c_str());
}

// Zero entries is the case that regressed: the loop-back test ran before
// the counter reached zero, so it re-read past the end of the image.

// Header plus one instance header per instance, no SMN entries.
std::string WriteXgmiInstancesOnly(uint8_t num_instances) {
  const size_t size = 8 + static_cast<size_t>(num_instances) * 8;
  std::vector<uint8_t> buf(size, 0);
  const uint16_t structure_size = static_cast<uint16_t>(size);
  std::memcpy(&buf[0], &structure_size, sizeof(structure_size));
  buf[5] = num_instances;
  char path[] = "/tmp/amdsmi_xgmi_multi_XXXXXX";
  const int fd = mkstemp(path);
  EXPECT_GE(fd, 0);
  EXPECT_EQ(write(fd, buf.data(), size), static_cast<ssize_t>(size));
  close(fd);
  return std::string(path);
}

// The skip-SMN path must stop on the last instance; it previously
// looped back and read an instance header past the end of the image.
TEST(GpuUnit, BinaryParserXgmiTwoInstancesZeroSmnRegs) {
  const std::string path = WriteXgmiInstancesOnly(2);
  rsmi_name_value_t* kv = nullptr;
  uint32_t kvnum = 0;
  EXPECT_EQ(amd::smi::present_reg_state(path.c_str(), RSMI_REG_XGMI, &kv, &kvnum), 0);
  EXPECT_EQ(kvnum, 14U);
  free(kv);
  remove(path.c_str());
}

TEST(GpuUnit, BinaryParserXgmiZeroSmnRegs) { ExpectSmnPasses(0); }

TEST(GpuUnit, BinaryParserXgmiOneSmnReg) { ExpectSmnPasses(1); }

TEST(GpuUnit, BinaryParserXgmiTwoSmnRegs) { ExpectSmnPasses(2); }

TEST(GpuUnit, BinaryParserXgmiThreeSmnRegs) { ExpectSmnPasses(3); }

}  // namespace

TEST(GpuUnit, EventNotificationMalformedPayloadIsReported) {
  std::unique_ptr<FILE, decltype(&fclose)> stream(tmpfile(), &fclose);
  ASSERT_NE(stream, nullptr);
  ASSERT_GT(fprintf(stream.get(), "%x invalid\n", RSMI_EVT_NOTIF_VMFAULT), 0);
  rewind(stream.get());

  ScopedRocmSmiDevice fake("card0");
  auto& device = amd::smi::RocmSMI::getInstance().devices()[fake.index()];
  device->set_evt_notif_anon_fd(fileno(stream.get()));
  device->set_evt_notif_anon_file_ptr(stream.get());

  rsmi_evt_notification_data_t event{};
  uint32_t count = 1;
  ASSERT_EQ(rsmi_event_notification_get(0, &count, &event), RSMI_STATUS_SUCCESS);
  ASSERT_EQ(count, 1u);
  EXPECT_EQ(event.event, RSMI_EVT_NOTIF_VMFAULT);
  EXPECT_STREQ(event.message, "Invalid event payload");
}

TEST(GpuUnit, EventNotificationIncompletePayloadsAreReported) {
  constexpr std::array event_types{
      RSMI_EVT_NOTIF_THERMAL_THROTTLE,     RSMI_EVT_NOTIF_GPU_PRE_RESET,
      RSMI_EVT_NOTIF_GPU_POST_RESET,       RSMI_EVT_NOTIF_EVENT_MIGRATE_START,
      RSMI_EVT_NOTIF_EVENT_MIGRATE_END,    RSMI_EVT_NOTIF_EVENT_PAGE_FAULT_START,
      RSMI_EVT_NOTIF_EVENT_PAGE_FAULT_END, RSMI_EVT_NOTIF_EVENT_QUEUE_EVICTION,
      RSMI_EVT_NOTIF_EVENT_QUEUE_RESTORE,  RSMI_EVT_NOTIF_EVENT_UNMAP_FROM_GPU,
  };
  constexpr std::array<const char*, event_types.size()> partial_payloads{
      "1:",         "a",     "invalid", "1 -2 @3(4) 5->6 7:8", "1 -2 @3(4) 5->6 7", "1 -2 @3(4)",
      "1 -2 @3(4)", "1-2 3", "1-2 3",   "1 -2 @3(4) 5",
  };
  std::unique_ptr<FILE, decltype(&fclose)> stream(tmpfile(), &fclose);
  ASSERT_NE(stream, nullptr);
  for (size_t index = 0; index < event_types.size(); ++index) {
    const char* payload = event_types[index] == RSMI_EVT_NOTIF_GPU_POST_RESET ? "invalid" : "1";
    ASSERT_GT(fprintf(stream.get(), "%x %s\n", event_types[index], payload), 0);
    ASSERT_GT(fprintf(stream.get(), "%x %s\n", event_types[index], partial_payloads[index]), 0);
  }
  rewind(stream.get());

  ScopedRocmSmiDevice fake("card0");
  auto& device = amd::smi::RocmSMI::getInstance().devices()[fake.index()];
  device->set_evt_notif_anon_fd(fileno(stream.get()));
  device->set_evt_notif_anon_file_ptr(stream.get());

  std::array<rsmi_evt_notification_data_t, event_types.size() * 2> events{};
  uint32_t count = events.size();
  ASSERT_EQ(rsmi_event_notification_get(0, &count, events.data()), RSMI_STATUS_SUCCESS);
  ASSERT_EQ(count, events.size());
  for (size_t index = 0; index < events.size(); ++index) {
    SCOPED_TRACE(event_types[index / 2]);
    EXPECT_EQ(events[index].event, event_types[index / 2]);
    EXPECT_STREQ(events[index].message, "Invalid event payload");
  }
}

TEST(GpuUnit, EventNotificationCompletePayloadsPreserveOutput) {
  struct EventCase {
    rsmi_evt_notification_type_t type;
    const char* payload;
    const char* expected;
  };
  constexpr std::array cases{
      EventCase{RSMI_EVT_NOTIF_VMFAULT, "1:task", "PID: 1  task name: task"},
      EventCase{RSMI_EVT_NOTIF_THERMAL_THROTTLE, "1:2", "bitmask: 0x1  counter: 0x2"},
      EventCase{RSMI_EVT_NOTIF_GPU_PRE_RESET, "a cause",
                "reset sequence number: 10  reset cause: cause"},
      EventCase{RSMI_EVT_NOTIF_GPU_POST_RESET, "a", "reset sequence number: 10"},
      EventCase{RSMI_EVT_NOTIF_EVENT_MIGRATE_START, "1 -2 @3(4) 5->6 7:8 9",
                "nd: 1  pid: 2  start: 0x3  size: 0x4  from: 0x5  to: 0x6  prefetch_loc: 0x7  "
                "preferred_loc: 0x8  migrate_trigger: 9"},
      EventCase{RSMI_EVT_NOTIF_EVENT_MIGRATE_END, "1 -2 @3(4) 5->6 7 8",
                "nd: 1  pid: 2  start: 0x3  size: 0x4  from: 0x5  to: 0x6  migrate_trigger: 7  "
                "error_code: 8"},
      EventCase{RSMI_EVT_NOTIF_EVENT_PAGE_FAULT_START, "1 -2 @3(4) R",
                "ns: 1  pid: 2  addr: 0x3  node: 0x4  rw: R"},
      EventCase{RSMI_EVT_NOTIF_EVENT_PAGE_FAULT_END, "1 -2 @3(4) M",
                "ns: 1  pid: 2  addr: 0x3  node: 0x4  migrate_udpate: M"},
      EventCase{RSMI_EVT_NOTIF_EVENT_QUEUE_EVICTION, "1-2 3 4",
                "ns: 1  pid: 2  node: 0x3  evict_trigger: 4"},
      EventCase{RSMI_EVT_NOTIF_EVENT_QUEUE_RESTORE, "1-2 3 R",
                "ns: 1  pid: 2  node: 0x3  rescheduled: R"},
      EventCase{RSMI_EVT_NOTIF_EVENT_UNMAP_FROM_GPU, "1 -2 @3(4) 5 6",
                "ns: 1  pid: 2  addr: 0x3  size: 0x4  node: 0x5  unmap_trigger: 6"},
  };
  std::unique_ptr<FILE, decltype(&fclose)> stream(tmpfile(), &fclose);
  ASSERT_NE(stream, nullptr);
  for (const auto& event_case : cases) {
    ASSERT_GT(fprintf(stream.get(), "%x %s\n", event_case.type, event_case.payload), 0);
  }
  rewind(stream.get());

  ScopedRocmSmiDevice fake("card0");
  auto& device = amd::smi::RocmSMI::getInstance().devices()[fake.index()];
  device->set_evt_notif_anon_fd(fileno(stream.get()));
  device->set_evt_notif_anon_file_ptr(stream.get());

  std::array<rsmi_evt_notification_data_t, cases.size()> events{};
  uint32_t count = events.size();
  ASSERT_EQ(rsmi_event_notification_get(0, &count, events.data()), RSMI_STATUS_SUCCESS);
  ASSERT_EQ(count, events.size());
  for (size_t index = 0; index < events.size(); ++index) {
    SCOPED_TRACE(cases[index].type);
    EXPECT_EQ(events[index].event, cases[index].type);
    EXPECT_STREQ(events[index].message, cases[index].expected);
  }
}
