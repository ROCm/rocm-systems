// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_set_gpu_fan_speed() on the legacy hwmon interface. amdgpu removes the
// write bits of pwm1 on a GPU whose fan the host cannot control, and a write to
// it is refused with EACCES even for root. The fixture is a fake sysfs tree, so
// this runs on any host.

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <cstdint>
#include <memory>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_main.h"
#include "rocm_smi/rocm_smi_monitor.h"
#include "test_fixture_utils.h"

namespace {

constexpr char kHwmonDir[] = "card0/device/hwmon/hwmon0/";
constexpr uint64_t kNewSpeed = 128;

// A fake GPU with the hwmon fan files only (no gpu_od node), fan in automatic mode. ROCm SMI is
// not initialized here, so its cached euid stays 0 and the root-only setter runs unprivileged.
class FakeHwmonFanDevice {
 public:
  explicit FakeHwmonFanDevice(mode_t pwm_mode)
      : device_(tree_.root() + "/card0"),
        gpu_device_(device_.index(), "card0", amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {
    tree_.WriteFile(Path("pwm1"), "0\n");
    tree_.WriteFile(Path("pwm1_max"), "255\n");
    tree_.WriteFile(Path("pwm1_enable"), "2\n");
    tree_.SetPermissions(Path("pwm1"), pwm_mode);

    const std::string hwmon = tree_.root() + "/card0/device/hwmon/hwmon0";
    amd::smi::RocmSMI::getInstance().devices()[device_.index()]->set_monitor(
        std::make_shared<amd::smi::Monitor>(hwmon, nullptr));
  }

  amdsmi_processor_handle handle() const { return registration_.handle(); }
  std::string Read(const std::string& name) const { return tree_.ReadFile(Path(name)); }

 private:
  static std::string Path(const std::string& name) { return std::string(kHwmonDir) + name; }

  ScopedAmdsmiInit init_;
  FakeSysfsTree tree_;
  ScopedRocmSmiDevice device_;
  amd::smi::AMDSmiDrm drm_;
  amd::smi::AMDSmiGPUDevice gpu_device_;
  amd::smi::testing::ScopedProcessorRegistration registration_;
};

}  // namespace

// A read-only pwm1 is reported as not supported, and the fan stays in automatic mode.
TEST(GpuUnit, FanSpeedSetReadOnlyPwmIsNotSupported) {
  FakeHwmonFanDevice fake(S_IRUSR | S_IRGRP | S_IROTH);

  EXPECT_EQ(amdsmi_set_gpu_fan_speed(fake.handle(), 0, kNewSpeed), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(fake.Read("pwm1_enable"), "2") << "the fan was switched to manual mode";
  EXPECT_EQ(fake.Read("pwm1"), "0");
}

TEST(GpuUnit, FanSpeedSetWritablePwmSetsManualModeAndSpeed) {
  FakeHwmonFanDevice fake(S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH);

  ASSERT_EQ(amdsmi_set_gpu_fan_speed(fake.handle(), 0, kNewSpeed), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(fake.Read("pwm1_enable"), "1");
  EXPECT_EQ(fake.Read("pwm1"), std::to_string(kNewSpeed));
}
