// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_gpu_device_uuid() must report lengths through uuid_length: the
// required buffer size when the caller's buffer is too small, and the length
// of the UUID string on success. The too-small path needs no GPU; the success
// path is skipped when no GPU is present.

#include <gtest/gtest.h>

#include <cstring>
#include <initializer_list>
#include <vector>

#include "amd_smi/amdsmi.h"

namespace {

class AmdSmiSession {
 public:
  AmdSmiSession() : status_(amdsmi_init(AMDSMI_INIT_AMD_GPUS)) {
    if (status_ == AMDSMI_STATUS_DRIVER_NOT_LOADED) status_ = amdsmi_init(0);
  }
  ~AmdSmiSession() {
    if (status_ == AMDSMI_STATUS_SUCCESS) amdsmi_shut_down();
  }
  AmdSmiSession(const AmdSmiSession&) = delete;
  AmdSmiSession& operator=(const AmdSmiSession&) = delete;

  amdsmi_status_t status() const { return status_; }

 private:
  amdsmi_status_t status_;
};

std::vector<amdsmi_processor_handle> GpuHandles() {
  std::vector<amdsmi_processor_handle> handles;
  uint32_t socket_count = 0;
  if (amdsmi_get_socket_handles(&socket_count, nullptr) != AMDSMI_STATUS_SUCCESS) return handles;
  std::vector<amdsmi_socket_handle> sockets(socket_count);
  if (amdsmi_get_socket_handles(&socket_count, sockets.data()) != AMDSMI_STATUS_SUCCESS) {
    return handles;
  }
  for (auto socket : sockets) {
    uint32_t count = 0;
    if (amdsmi_get_processor_handles(socket, &count, nullptr) != AMDSMI_STATUS_SUCCESS) continue;
    std::vector<amdsmi_processor_handle> procs(count);
    if (amdsmi_get_processor_handles(socket, &count, procs.data()) != AMDSMI_STATUS_SUCCESS) {
      continue;
    }
    for (auto proc : procs) {
      processor_type_t type = AMDSMI_PROCESSOR_TYPE_UNKNOWN;
      if (amdsmi_get_processor_type(proc, &type) != AMDSMI_STATUS_SUCCESS) continue;
      if (type == AMDSMI_PROCESSOR_TYPE_AMD_GPU) handles.push_back(proc);
    }
  }
  return handles;
}

TEST(GpuUnit, DeviceUuidNullArgumentsAreInvalid) {
  AmdSmiSession session;
  ASSERT_EQ(session.status(), AMDSMI_STATUS_SUCCESS);

  int placeholder = 0;
  auto handle = reinterpret_cast<amdsmi_processor_handle>(&placeholder);
  char uuid[AMDSMI_GPU_UUID_SIZE] = {};
  unsigned int length = sizeof(uuid);
  EXPECT_EQ(amdsmi_get_gpu_device_uuid(handle, nullptr, uuid), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_gpu_device_uuid(handle, &length, nullptr), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(length, sizeof(uuid)) << "uuid_length written on a null uuid buffer";
}

// The size check runs before the handle is resolved, so a placeholder handle
// exercises it on a machine without a GPU.
TEST(GpuUnit, DeviceUuidTooSmallBufferReportsRequiredSize) {
  AmdSmiSession session;
  ASSERT_EQ(session.status(), AMDSMI_STATUS_SUCCESS);

  auto handles = GpuHandles();
  int placeholder = 0;
  if (handles.empty()) handles.push_back(reinterpret_cast<amdsmi_processor_handle>(&placeholder));

  for (auto handle : handles) {
    for (unsigned int in : {0U, 5U, 36U, 37U}) {
      char uuid[AMDSMI_GPU_UUID_SIZE] = {};
      unsigned int length = in;
      EXPECT_EQ(amdsmi_get_gpu_device_uuid(handle, &length, uuid), AMDSMI_STATUS_INSUFFICIENT_SIZE)
          << "buffer of " << in << " bytes not reported as too small";
      EXPECT_EQ(length, static_cast<unsigned int>(AMDSMI_GPU_UUID_SIZE))
          << "required size not reported for a buffer of " << in << " bytes";
    }
  }
}

TEST(GpuUnit, DeviceUuidReportsStringLength) {
  AmdSmiSession session;
  ASSERT_EQ(session.status(), AMDSMI_STATUS_SUCCESS);

  const auto handles = GpuHandles();
  if (handles.empty()) GTEST_SKIP() << "no GPU present";

  for (auto handle : handles) {
    for (unsigned int in : {static_cast<unsigned int>(AMDSMI_GPU_UUID_SIZE), 64U, 1000U}) {
      std::vector<char> uuid(1024, '\0');
      unsigned int length = in;
      const amdsmi_status_t status = amdsmi_get_gpu_device_uuid(handle, &length, uuid.data());
      if (status == AMDSMI_STATUS_NOT_SUPPORTED) continue;
      ASSERT_EQ(status, AMDSMI_STATUS_SUCCESS);
      EXPECT_EQ(length, strlen(uuid.data()))
          << "uuid_length echoes the input " << in << " instead of the UUID length";
      EXPECT_EQ(length, 36U) << "uuid: " << uuid.data();
    }
  }
}

}  // namespace
