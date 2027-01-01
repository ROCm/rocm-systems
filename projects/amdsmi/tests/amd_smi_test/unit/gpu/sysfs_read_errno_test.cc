// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A sysfs node can open and then refuse the read: amdgpu answers EOPNOTSUPP on
// a hwmon sensor the board does not have. These tests check that the errno of
// such a read reaches the caller. No GPU is needed: a symlink to /proc/self/mem
// opens for any user, root included, and its read fails with EIO.

#include <gtest/gtest.h>

#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_common.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_main.h"
#include "rocm_smi/rocm_smi_monitor.h"
#include "rocm_smi/rocm_smi_utils.h"
#include "test_fixture_utils.h"

namespace {

namespace fs = std::filesystem;

constexpr char kFailingReadSource[] = "/proc/self/mem";

// Adds a file to `tree` that opens but fails every read, and returns its path.
std::string WriteUnreadableFile(const FakeSysfsTree& tree, const std::string& relative_path) {
  if (tree.root().empty()) return {};  // mkdtemp() failed; do not write into the cwd.
  const fs::path path = fs::path(tree.root()) / relative_path;
  fs::create_directories(path.parent_path());
  fs::create_symlink(kFailingReadSource, path);
  return path.string();
}

// A fake GPU with one hwmon temperature sensor, labelled edge, whose temp1_input cannot be read.
// Registered with RocmSMI and AMDSmiSystem for the life of the object.
class FakeGpuWithUnreadableEdgeTemp {
 public:
  FakeGpuWithUnreadableEdgeTemp()
      : device_(tree_.root() + "/card0"),
        gpu_device_(device_.index(), "card0", amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {
    tree_.WriteFile("card0/device/hwmon/hwmon0/temp1_label", "edge\n");
    WriteUnreadableFile(tree_, "card0/device/hwmon/hwmon0/temp1_input");

    auto monitor =
        std::make_shared<amd::smi::Monitor>(tree_.root() + "/card0/device/hwmon/hwmon0", nullptr);
    monitor->setTempSensorLabelMap();
    amd::smi::RocmSMI::getInstance().devices()[device_.index()]->set_monitor(monitor);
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

}  // namespace

TEST(GpuUnit, ReadSysfsStrReturnsErrnoOfFailedRead) {
  FakeSysfsTree tree;
  const std::string path = WriteUnreadableFile(tree, "node");

  std::string value;
  EXPECT_EQ(amd::smi::ReadSysfsStr(path, &value), EIO);
}

// An empty node is not a failed read, even with a stale errno on entry.
TEST(GpuUnit, ReadSysfsStrReadsEmptyFileAsEmptyString) {
  FakeSysfsTree tree;
  tree.WriteFile("node", "");

  std::string value = "unset";
  errno = EIO;
  EXPECT_EQ(amd::smi::ReadSysfsStr(tree.root() + "/node", &value), 0);
  EXPECT_TRUE(value.empty());
}

// The getter reports the status for the errno of the read, not UNEXPECTED_DATA.
TEST(GpuUnit, TempMetricReportsErrnoOfFailedSensorRead) {
  FakeGpuWithUnreadableEdgeTemp fake;

  int64_t temperature = 0;
  const amdsmi_status_t status = amdsmi_get_temp_metric(fake.handle(), AMDSMI_TEMPERATURE_TYPE_EDGE,
                                                        AMDSMI_TEMP_CURRENT, &temperature);
  EXPECT_EQ(status, amd::smi::rsmi_to_amdsmi_status(amd::smi::ErrnoToRsmiStatus(EIO)));
  EXPECT_NE(status, AMDSMI_STATUS_UNEXPECTED_DATA);
}

// EOPNOTSUPP, the errno amdgpu answers for a sensor the board lacks, cannot be
// produced on a plain file, so its status is checked on its own.
TEST(GpuUnit, UnsupportedSysfsReadErrnoMapsToNotSupported) {
  EXPECT_EQ(amd::smi::ErrnoToRsmiStatus(EOPNOTSUPP), RSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(amd::smi::rsmi_to_amdsmi_status(RSMI_STATUS_NOT_SUPPORTED),
            AMDSMI_STATUS_NOT_SUPPORTED);
}
