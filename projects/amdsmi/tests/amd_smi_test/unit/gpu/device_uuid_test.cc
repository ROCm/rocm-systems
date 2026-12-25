// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests for the uuid_length parameter of amdsmi_get_gpu_device_uuid(): on success it
// is the length of the uuid string, and for a buffer that is too small it is the size the buffer
// must have. A fake sysfs tree provides the device id and the unique id the UUID is built from.

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <string>

#include "amd_smi/amdsmi.h"
#include "test_fixture_utils.h"

namespace {

constexpr uint32_t kNode = 1;
constexpr uint32_t kCard = 0;
constexpr uint64_t kGpuId = 4242;
constexpr uint64_t kUniqueId = 0xa5e89a6a7b50be00ULL;
constexpr char kSentinel = 'x';

// The WSL backend ignores the fake KFD tree, so a test built on it cannot run there.
#define SKIP_ON_WSL()                                                           \
  do {                                                                          \
    if (access("/dev/dxg", F_OK) == 0) GTEST_SKIP() << "WSL: fake tree unused"; \
  } while (0)

struct Result {
  amdsmi_status_t status;
  unsigned int length;
  char uuid[1100];
};

// Calls amdsmi_get_gpu_device_uuid() for a GPU the library discovered over a fake KFD and DRM
// tree, with @p length as the input size.
Result Query(unsigned int length) {
  FakeSysfsTree tree;
  WriteGpuNode(tree, kNode, kCard, kGpuId, /*hive_id=*/0, kUniqueId);
  tree.WriteFile("card" + std::to_string(kCard) + "/device/device", "0x7551\n");
  FakeKfdTopology topology(tree);

  Result result{};
  std::memset(result.uuid, kSentinel, sizeof(result.uuid) - 1);
  result.length = length;
  result.status = amdsmi_get_gpu_device_uuid(topology.handle(kNode), &result.length, result.uuid);
  return result;
}

}  // namespace

// On success uuid_length is the length of the string, not the size the caller passed in.
TEST(GpuUnit, DeviceUuidLengthIsTheStringLength) {
  SKIP_ON_WSL();
  const unsigned int sizes[] = {AMDSMI_GPU_UUID_SIZE, 64u, 1000u};
  for (unsigned int in : sizes) {
    SCOPED_TRACE(in);
    Result r = Query(in);
    ASSERT_EQ(r.status, AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(r.length, std::strlen(r.uuid));
    EXPECT_GT(r.length, 0u);
  }
}

// A buffer that is too small is reported with the size it must have, and is left alone.
TEST(GpuUnit, DeviceUuidTooSmallBufferReportsTheRequiredSize) {
  SKIP_ON_WSL();
  const unsigned int sizes[] = {0u, 5u, AMDSMI_GPU_UUID_SIZE - 1};
  for (unsigned int in : sizes) {
    SCOPED_TRACE(in);
    Result r = Query(in);
    EXPECT_EQ(r.status, AMDSMI_STATUS_INSUFFICIENT_SIZE);
    EXPECT_EQ(r.length, static_cast<unsigned int>(AMDSMI_GPU_UUID_SIZE));
    EXPECT_EQ(r.uuid[0], kSentinel);
  }
}

// The size a too-small call reports is enough for the next call to succeed.
TEST(GpuUnit, DeviceUuidRequiredSizeIsEnough) {
  SKIP_ON_WSL();
  Result small = Query(1);
  ASSERT_EQ(small.status, AMDSMI_STATUS_INSUFFICIENT_SIZE);
  Result retry = Query(small.length);
  EXPECT_EQ(retry.status, AMDSMI_STATUS_SUCCESS);
}

// A null length or buffer is still an invalid argument.
TEST(GpuUnit, DeviceUuidNullArgumentsAreInval) {
  ScopedAmdsmiInit smi_init;
  char uuid[AMDSMI_GPU_UUID_SIZE];
  unsigned int length = AMDSMI_GPU_UUID_SIZE;
  EXPECT_EQ(amdsmi_get_gpu_device_uuid(nullptr, nullptr, uuid), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_get_gpu_device_uuid(nullptr, &length, nullptr), AMDSMI_STATUS_INVAL);
}
