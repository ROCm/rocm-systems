// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_gpu_vram_vendor() buffer-size contract, on a fake sysfs GPU (no hardware needed).

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "test_fixture_utils.h"

namespace {

constexpr char kVramVendor[] = "SAMSUNG";  // amdsmi_get_gpu_vram_info() upper-cases the sysfs value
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

// The trailing NUL keeps buf.data() a C string when a getter fails before writing.
std::vector<char> FilledBuffer() {
  std::vector<char> buf(kBufSize, kFill);
  buf.back() = '\0';
  return buf;
}

}  // namespace

TEST(GpuUnit, VramVendorFitsExactly) {
  FakeVramVendorDevice fake;
  auto buf = FilledBuffer();
  const uint32_t len = sizeof(kVramVendor);  // string plus its NUL
  EXPECT_EQ(amdsmi_get_gpu_vram_vendor(fake.handle(), buf.data(), len), AMDSMI_STATUS_SUCCESS);
  EXPECT_STREQ(buf.data(), kVramVendor);
}

TEST(GpuUnit, VramVendorZeroLengthIsInsufficientSize) {
  FakeVramVendorDevice fake;
  auto buf = FilledBuffer();
  EXPECT_EQ(amdsmi_get_gpu_vram_vendor(fake.handle(), buf.data(), 0),
            AMDSMI_STATUS_INSUFFICIENT_SIZE)
      << "expected AMDSMI_STATUS_INSUFFICIENT_SIZE: len=0 leaves the buffer unterminated";
  EXPECT_EQ(buf[0], kFill) << "len=0 must not write to the buffer";
}

TEST(GpuUnit, VramVendorShortLenTruncates) {
  FakeVramVendorDevice fake;
  for (uint32_t len : {1U, 4U, static_cast<uint32_t>(sizeof(kVramVendor) - 1)}) {
    auto buf = FilledBuffer();
    EXPECT_EQ(amdsmi_get_gpu_vram_vendor(fake.handle(), buf.data(), len), AMDSMI_STATUS_SUCCESS)
        << "expected AMDSMI_STATUS_SUCCESS: a short len is a requested truncation, len=" << len;
    EXPECT_EQ(std::string(buf.data()), std::string(kVramVendor, len - 1))
        << "expected a NUL-terminated prefix, len=" << len;
    EXPECT_EQ(buf[len], kFill) << "wrote past len=" << len;
  }
}
