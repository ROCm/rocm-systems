// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests for amdsmi_get_gpu_event_notification(). A non-blocking
// pipe stands in for the KFD event stream of a fake GPU: like that stream, a
// read of the empty pipe fails with EAGAIN.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_main.h"
#include "test_fixture_utils.h"

namespace {

// A read that waits out this timeout cannot pass for one that returns at once.
constexpr int kLongTimeoutMs = 5000;
constexpr int64_t kNoWaitLimitMs = kLongTimeoutMs / 2;
constexpr int kShortTimeoutMs = 300;
constexpr uint32_t kBufferEvents = 4;
constexpr uint32_t kPid = 0x1234;
constexpr auto kWriteDelay = std::chrono::milliseconds(200);

bool AnyEventStreamOpen() {
  for (const auto& dev : amd::smi::RocmSMI::getInstance().devices()) {
    if (dev->evt_notif_anon_fd() != -1) {
      return true;
    }
  }
  return false;
}

// A KFD event record: "<event id> <payload>\n" with the numbers in hex.
std::string Record(amdsmi_evt_notification_type_t event) {
  std::ostringstream line;
  line << std::hex << event << ' ' << kPid << " rocminfo\n";
  return line.str();
}

// A fake GPU registered with amd-smi. Its event stream is a non-blocking pipe
// that Write() feeds or, with Stream::kUnreadable, a directory, whose reads fail
// with EISDIR.
class FakeEventGpu {
 public:
  enum class Stream { kPipe, kUnreadable };

  FakeEventGpu(const std::string& card, Stream stream)
      : rocm_device_(tree_.root() + "/" + card),
        gpu_device_(rocm_device_.index(), card, amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {
    int read_fd = -1;
    if (stream == Stream::kPipe) {
      int fds[2];
      if (pipe2(fds, O_CLOEXEC | O_NONBLOCK) != 0) {
        return;
      }
      read_fd = fds[0];
      write_fd_ = fds[1];
    } else {
      read_fd = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
      if (read_fd < 0) {
        return;
      }
    }
    stream_ = fdopen(read_fd, "r");
    if (stream_ == nullptr) {
      close(read_fd);
      return;
    }
    amd::smi::Device& dev = device();
    dev.set_evt_notif_anon_fd(read_fd);
    dev.set_evt_notif_anon_file_ptr(stream_);
  }
  ~FakeEventGpu() {
    if (stream_ != nullptr) {
      amd::smi::Device& dev = device();
      dev.set_evt_notif_anon_file_ptr(nullptr);
      dev.set_evt_notif_anon_fd(-1);
      fclose(stream_);
    }
    CloseWriter();
  }
  FakeEventGpu(const FakeEventGpu&) = delete;
  FakeEventGpu& operator=(const FakeEventGpu&) = delete;

  bool ok() const { return stream_ != nullptr; }
  amdsmi_processor_handle handle() const { return registration_.handle(); }
  bool Write(const std::string& records) const {
    return write(write_fd_, records.data(), records.size()) == static_cast<ssize_t>(records.size());
  }
  // The stream then reaches end of file once it is drained.
  void CloseWriter() {
    if (write_fd_ >= 0) {
      close(write_fd_);
      write_fd_ = -1;
    }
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

struct EventRead {
  amdsmi_status_t status;
  std::vector<amdsmi_evt_notification_data_t> events;  // empty unless status is SUCCESS
  int64_t elapsed_ms;
};

EventRead ReadEvents(int timeout_ms, uint32_t buffer_events) {
  EventRead read{AMDSMI_STATUS_UNKNOWN_ERROR,
                 std::vector<amdsmi_evt_notification_data_t>(buffer_events), 0};
  uint32_t num_elem = buffer_events;
  const auto start = std::chrono::steady_clock::now();
  read.status = amdsmi_get_gpu_event_notification(timeout_ms, &num_elem, read.events.data());
  read.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - start)
                        .count();
  read.events.resize(read.status == AMDSMI_STATUS_SUCCESS ? num_elem : 0);
  return read;
}

}  // namespace

TEST(GpuUnit, EventNotificationGetReturnsWaitingEventsWithoutWaiting) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  FakeEventGpu gpu("card_evt0", FakeEventGpu::Stream::kPipe);
  ASSERT_TRUE(gpu.ok());
  ASSERT_TRUE(
      gpu.Write(Record(AMDSMI_EVT_NOTIF_PROCESS_START) + Record(AMDSMI_EVT_NOTIF_PROCESS_END)));

  // The first read fills its one-event buffer; the second gets the event left over.
  const EventRead first = ReadEvents(kLongTimeoutMs, 1);
  ASSERT_EQ(first.status, AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(first.events.size(), 1U);
  EXPECT_EQ(first.events[0].event, AMDSMI_EVT_NOTIF_PROCESS_START);
  EXPECT_EQ(first.events[0].processor_handle, gpu.handle());
  EXPECT_LT(first.elapsed_ms, kNoWaitLimitMs);

  const EventRead second = ReadEvents(kLongTimeoutMs, kBufferEvents);
  ASSERT_EQ(second.status, AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(second.events.size(), 1U);
  EXPECT_EQ(second.events[0].event, AMDSMI_EVT_NOTIF_PROCESS_END);
  EXPECT_LT(second.elapsed_ms, kNoWaitLimitMs) << "the waiting event was held until the timeout";
}

TEST(GpuUnit, EventNotificationGetWaitsForNewEvents) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  FakeEventGpu gpu("card_evt0", FakeEventGpu::Stream::kPipe);
  ASSERT_TRUE(gpu.ok());

  std::thread writer([&gpu] {
    std::this_thread::sleep_for(kWriteDelay);
    EXPECT_TRUE(gpu.Write(Record(AMDSMI_EVT_NOTIF_PROCESS_START)));
  });
  const EventRead read = ReadEvents(kLongTimeoutMs, kBufferEvents);
  writer.join();

  ASSERT_EQ(read.status, AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(read.events.size(), 1U);
  EXPECT_EQ(read.events[0].event, AMDSMI_EVT_NOTIF_PROCESS_START);

  // With nothing arriving, the call waits out its timeout.
  const EventRead quiet = ReadEvents(kShortTimeoutMs, kBufferEvents);
  EXPECT_EQ(quiet.status, AMDSMI_STATUS_NO_DATA);
  EXPECT_GE(quiet.elapsed_ms, kShortTimeoutMs - 50);
}

TEST(GpuUnit, EventNotificationGetStatusIgnoresEarlierErrno) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  FakeSysfsTree tree;
  ScopedRocmSmiDevice no_stream(tree.root() + "/card_evt1");  // a GPU without an event stream
  for (const int earlier_errno : {0, ENOENT}) {
    errno = earlier_errno;
    const EventRead read = ReadEvents(kLongTimeoutMs, kBufferEvents);
    EXPECT_EQ(read.status, AMDSMI_STATUS_NO_DATA)
        << "no stream open, errno before the call: " << earlier_errno;
    EXPECT_LT(read.elapsed_ms, kNoWaitLimitMs) << "no stream open: nothing to wait for";
  }

  // A read that ends at end of file sets no errno either.
  FakeEventGpu gpu("card_evt0", FakeEventGpu::Stream::kPipe);
  ASSERT_TRUE(gpu.ok());
  EXPECT_EQ(ReadEvents(0, kBufferEvents).status, AMDSMI_STATUS_NO_DATA);  // read fails: EAGAIN
  gpu.CloseWriter();
  errno = ENOENT;
  EXPECT_EQ(ReadEvents(0, kBufferEvents).status, AMDSMI_STATUS_NO_DATA) << "stream at end of file";
}

TEST(GpuUnit, EventNotificationGetReportsReadErrorOfAnEarlierStream) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  FakeEventGpu unreadable("card_evt0", FakeEventGpu::Stream::kUnreadable);
  FakeEventGpu gpu("card_evt1", FakeEventGpu::Stream::kPipe);
  ASSERT_TRUE(unreadable.ok());
  ASSERT_TRUE(gpu.ok());
  ASSERT_TRUE(gpu.Write(Record(AMDSMI_EVT_NOTIF_PROCESS_START)));

  // The failing stream does not stop the read of the stream after it.
  const EventRead first = ReadEvents(kLongTimeoutMs, kBufferEvents);
  ASSERT_EQ(first.status, AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(first.events.size(), 1U);
  EXPECT_EQ(first.events[0].processor_handle, gpu.handle());

  // With no event waiting, the later stream's empty read does not hide the
  // error, which is returned without a wait.
  const EventRead second = ReadEvents(kLongTimeoutMs, kBufferEvents);
  EXPECT_EQ(second.status, AMDSMI_STATUS_FILE_ERROR);
  EXPECT_LT(second.elapsed_ms, kNoWaitLimitMs);
}

TEST(GpuUnit, EventNotificationGetReturnsEventsReadBeforeAReadError) {
  ScopedAmdsmiInit init;
  if (AnyEventStreamOpen()) {
    GTEST_SKIP() << "another device has event notification enabled";
  }
  FakeEventGpu gpu("card_evt0", FakeEventGpu::Stream::kPipe);
  FakeEventGpu unreadable("card_evt1", FakeEventGpu::Stream::kUnreadable);
  ASSERT_TRUE(gpu.ok());
  ASSERT_TRUE(unreadable.ok());
  ASSERT_TRUE(gpu.Write(Record(AMDSMI_EVT_NOTIF_PROCESS_START)));

  const EventRead read = ReadEvents(0, kBufferEvents);
  ASSERT_EQ(read.status, AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(read.events.size(), 1U);
  EXPECT_EQ(read.events[0].processor_handle, gpu.handle());
  // Once no event is waiting, the read error is returned.
  EXPECT_EQ(ReadEvents(0, kBufferEvents).status, AMDSMI_STATUS_FILE_ERROR);
}
