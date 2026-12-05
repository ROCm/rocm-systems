// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Buffer-size contract of the string getters amdsmi_get_gpu_vram_vendor() and
// amdsmi_get_socket_info(): len == 0 is AMDSMI_STATUS_INVAL, and a buffer too
// small for the whole string gets a NUL-terminated prefix and
// AMDSMI_STATUS_INSUFFICIENT_SIZE, as amdsmi_get_gpu_vendor_name() does. A
// SUCCESS with a cut string (e.g. "SAMSUN") hides the truncation from the caller.
// Runs on a fake sysfs tree and a synthetic socket: no GPU required.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_socket.h"
#include "amd_smi/impl/amd_smi_system.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiSocket;
using amd::smi::AMDSmiSystem;

constexpr char kVramVendor[] = "SAMSUNG";  // amdsmi_get_gpu_vram_info() upper-cases the sysfs value
constexpr char kSocketId[] = "0000:03:00.0";
constexpr size_t kBufSize = 64;
constexpr char kFill = 'X';

// A GPU whose mem_info_vram_vendor reads "samsung", reachable through the public API.
class FakeVramVendorDevice {
 public:
  FakeVramVendorDevice()
      : device_(tree_.root() + "/card0"),
        gpu_device_(device_.index(), "card0", amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {
    tree_.WriteFile("card0/device/mem_info_vram_vendor", "samsung\n");
  }

  amdsmi_processor_handle handle() const { return registration_.handle(); }

 private:
  ScopedAmdsmiInit init_;
  FakeSysfsTree tree_;
  ScopedRocmSmiDevice device_;
  amd::smi::AMDSmiDrm drm_;
  amd::smi::AMDSmiGPUDevice gpu_device_;
  amd::smi::testing::ScopedProcessorRegistration registration_;
};

// A socket registered with AMDSmiSystem for the life of the object.
class FakeSocket {
 public:
  FakeSocket() : socket_(kSocketId) {
    AMDSmiSystem::getInstance().get_sockets().push_back(&socket_);
  }
  ~FakeSocket() {
    auto& sockets = AMDSmiSystem::getInstance().get_sockets();
    sockets.erase(std::remove(sockets.begin(), sockets.end(), &socket_), sockets.end());
  }
  FakeSocket(const FakeSocket&) = delete;
  FakeSocket& operator=(const FakeSocket&) = delete;

  amdsmi_socket_handle handle() { return reinterpret_cast<amdsmi_socket_handle>(&socket_); }

 private:
  ScopedAmdsmiInit init_;
  AMDSmiSocket socket_;
};

std::vector<char> FilledBuffer() { return std::vector<char>(kBufSize, kFill); }

}  // namespace

TEST(GpuUnit, VramVendorFitsExactly) {
  FakeVramVendorDevice fake;
  auto buf = FilledBuffer();
  const uint32_t len = sizeof(kVramVendor);  // string plus its NUL
  EXPECT_EQ(amdsmi_get_gpu_vram_vendor(fake.handle(), buf.data(), len), AMDSMI_STATUS_SUCCESS);
  EXPECT_STREQ(buf.data(), kVramVendor);
}

TEST(GpuUnit, VramVendorZeroLengthIsInval) {
  FakeVramVendorDevice fake;
  auto buf = FilledBuffer();
  EXPECT_EQ(amdsmi_get_gpu_vram_vendor(fake.handle(), buf.data(), 0), AMDSMI_STATUS_INVAL)
      << "len=0 must be rejected, not reported as SUCCESS with nothing written";
  EXPECT_EQ(buf[0], kFill) << "len=0 must not write to the buffer";
}

TEST(GpuUnit, VramVendorShortBufferIsInsufficientSize) {
  FakeVramVendorDevice fake;
  for (uint32_t len : {1U, 4U, static_cast<uint32_t>(sizeof(kVramVendor) - 1)}) {
    auto buf = FilledBuffer();
    EXPECT_EQ(amdsmi_get_gpu_vram_vendor(fake.handle(), buf.data(), len),
              AMDSMI_STATUS_INSUFFICIENT_SIZE)
        << "truncated VRAM vendor reported as SUCCESS, len=" << len;
    EXPECT_EQ(std::string(buf.data()), std::string(kVramVendor, len - 1))
        << "expected a NUL-terminated prefix, len=" << len;
    EXPECT_EQ(buf[len], kFill) << "wrote past len=" << len;
  }
}

TEST(GpuUnit, SocketInfoFitsExactly) {
  FakeSocket socket;
  auto buf = FilledBuffer();
  EXPECT_EQ(amdsmi_get_socket_info(socket.handle(), sizeof(kSocketId), buf.data()),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_STREQ(buf.data(), kSocketId);
}

TEST(GpuUnit, SocketInfoZeroLengthIsInval) {
  FakeSocket socket;
  auto buf = FilledBuffer();
  EXPECT_EQ(amdsmi_get_socket_info(socket.handle(), 0, buf.data()), AMDSMI_STATUS_INVAL)
      << "len=0 must be rejected, not reported as SUCCESS with nothing written";
  EXPECT_EQ(buf[0], kFill) << "len=0 must not write to the buffer";
}

TEST(GpuUnit, SocketInfoShortBufferIsInsufficientSize) {
  FakeSocket socket;
  for (size_t len : {size_t{1}, size_t{4}, sizeof(kSocketId) - 1}) {
    auto buf = FilledBuffer();
    EXPECT_EQ(amdsmi_get_socket_info(socket.handle(), len, buf.data()),
              AMDSMI_STATUS_INSUFFICIENT_SIZE)
        << "truncated socket id reported as SUCCESS, len=" << len;
    EXPECT_EQ(std::string(buf.data()), std::string(kSocketId, len - 1))
        << "expected a NUL-terminated prefix, len=" << len;
    EXPECT_EQ(buf[len], kFill) << "wrote past len=" << len;
  }
}
