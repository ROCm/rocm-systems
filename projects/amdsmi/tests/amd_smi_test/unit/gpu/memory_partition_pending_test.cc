// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_gpu_memory_partition_config() on a synthetic GPU whose current_memory_partition
// file the test writes: no GPU required.

#include <gtest/gtest.h>

#include <cstring>
#include <stdexcept>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::testing::RunAsUnprivilegedUser;
using amd::smi::testing::ScopedProcessorRegistration;

constexpr auto kCard = "card_nps";
constexpr auto kCurrentFile = "card_nps/device/current_memory_partition";

// The directory of the fake tree. Throws, which fails the test, when the fixture has none: the
// card's paths would then start at /.
const std::string& RootOf(const FakeSysfsTree& tree) {
  if (tree.root().empty()) {
    throw std::runtime_error("the fixture has no temp directory");
  }
  return tree.root();
}

// A GPU registered so that the public API accepts its handle.
class FakeGpu {
 public:
  FakeGpu()
      : rocm_device_(RootOf(sysfs_) + "/" + kCard),
        gpu_device_(rocm_device_.index(), kCard, amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {}

  // What the driver's current_memory_partition shows.
  void WriteCurrentFile(const std::string& content) { sysfs_.WriteFile(kCurrentFile, content); }

  void MakeCurrentFileUnreadable() { sysfs_.SetPermissions(kCurrentFile, 0000); }

  amdsmi_status_t GetConfig(amdsmi_memory_partition_config_t* config) const {
    return amdsmi_get_gpu_memory_partition_config(registration_.handle(), config);
  }

 private:
  FakeSysfsTree sysfs_;
  ScopedRocmSmiDevice rocm_device_;
  AMDSmiDrm drm_;
  AMDSmiGPUDevice gpu_device_;
  ScopedProcessorRegistration registration_;
};

}  // namespace

TEST(GpuUnit, MemoryPartitionConfigReportsAPendingDriverReload) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  gpu.WriteCurrentFile("NPS1\nP: NPS2 A: D\n");

  amdsmi_memory_partition_config_t config;
  ASSERT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_NPS1);
  EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_NPS2);
  EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD);
}

// Each known mode is read as the active and as the pending one, and a change to a lower mode
// keeps its mode and action like a change to a higher one.
TEST(GpuUnit, MemoryPartitionConfigReportsAPendingSystemReboot) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  struct Change {
    const char* content;
    amdsmi_memory_partition_type_t active;
    amdsmi_memory_partition_type_t pending;
  };
  for (const Change& change :
       {Change{"NPS1\nP: NPS8 A: S\n", AMDSMI_MEMORY_PARTITION_NPS1, AMDSMI_MEMORY_PARTITION_NPS8},
        Change{"NPS8\nP: NPS4 A: S\n", AMDSMI_MEMORY_PARTITION_NPS8, AMDSMI_MEMORY_PARTITION_NPS4},
        Change{"NPS4\nP: NPS2 A: S\n", AMDSMI_MEMORY_PARTITION_NPS4, AMDSMI_MEMORY_PARTITION_NPS2},
        Change{"NPS2\nP: NPS1 A: S\n", AMDSMI_MEMORY_PARTITION_NPS2,
               AMDSMI_MEMORY_PARTITION_NPS1}}) {
    SCOPED_TRACE(change.content);
    gpu.WriteCurrentFile(change.content);

    amdsmi_memory_partition_config_t config;
    ASSERT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(config.mp_mode, change.active);
    EXPECT_EQ(config.pending_mp_mode, change.pending);
    EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_SYSTEM_REBOOT);
  }
}

// Tokens may be separated by any blanks, and fields after the action are not amd-smi's to read.
TEST(GpuUnit, MemoryPartitionConfigReadsThePendingLineByItsTokens) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  for (const char* content : {"NPS1\nP:\tNPS2\tA:\tD\n", "NPS1\nP: NPS2 A: D T: 30\n",
                              "NPS1\n  P:  NPS2  A:  D", "NPS1 extra\nP: NPS2 A: D\n"}) {
    SCOPED_TRACE(content);
    gpu.WriteCurrentFile(content);

    amdsmi_memory_partition_config_t config;
    ASSERT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_NPS1);
    EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_NPS2);
    EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD);
  }
}

TEST(GpuUnit, MemoryPartitionConfigReadsThePendingChangeFromTheSecondLine) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  for (const char* content : {"NPS1\nP: NPS2 A: D\nP: NPS4 A: S\n", "NPS1\nP: NPS2 A: D\n\n\n"}) {
    SCOPED_TRACE(content);
    gpu.WriteCurrentFile(content);

    amdsmi_memory_partition_config_t config;
    ASSERT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_NPS1);
    EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_NPS2);
    EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD);
  }

  gpu.WriteCurrentFile("NPS1\n\nP: NPS2 A: D\n");
  amdsmi_memory_partition_config_t config;
  ASSERT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_NPS1);
  EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}

// The driver has no way to say that nothing is pending, so a pending mode that is the active
// one is not read as that, whatever follows it.
TEST(GpuUnit, MemoryPartitionConfigReportsUnknownForAPendingModeThatIsTheActiveOne) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  for (const char* content :
       {"NPS2\nP: NPS2 A: D\n", "NPS2\nP: NPS2 A: S\n", "NPS2\nP: NPS2 A: X\n", "NPS2\nP: NPS2\n",
        "NPS2\textra\nP: NPS2 A: S\n"}) {
    SCOPED_TRACE(content);
    gpu.WriteCurrentFile(content);

    amdsmi_memory_partition_config_t config;
    ASSERT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_NPS2);
    EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
    EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
  }
}

// An action the library does not know must not hide that a change is pending. The action is
// one upper case letter, and its tag comes right after the mode.
TEST(GpuUnit, MemoryPartitionConfigKeepsThePendingModeOfAnUnknownAction) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  for (const char* content :
       {"NPS1\nP: NPS2 A: X\n", "NPS1\nP: NPS2 A: d\n", "NPS1\nP: NPS2 A: s\n",
        "NPS1\nP: NPS2 a: D\n", "NPS1\nP: NPS2\n", "NPS1\nP: NPS2 A: DEFER\n",
        "NPS1\nP: NPS2 A: SOFT\n", "NPS1\nP: NPS2 A:extra D\n", "NPS1\nP: NPS2 T: 30 A: D\n",
        "NPS1\nP: NPS2 A:\n"}) {
    SCOPED_TRACE(content);
    gpu.WriteCurrentFile(content);

    amdsmi_memory_partition_config_t config;
    ASSERT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_NPS1);
    EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_NPS2);
    EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
  }
}

// The driver knows modes amd-smi has no name for, such as NPS3. A token that only starts like
// a known mode, or writes its number another way, is not that mode.
TEST(GpuUnit, MemoryPartitionConfigKeepsTheActionOfAnUnknownPendingMode) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  for (const char* content :
       {"NPS1\nP: NPS3 A: S\n", "NPS1\nP: NPS16 A: S\n", "NPS1\nP: NPS22 A: S\n",
        "NPS1\nP: NPS2X A: S\n", "NPS1\nP: NPS02 A: S\n"}) {
    SCOPED_TRACE(content);
    gpu.WriteCurrentFile(content);

    amdsmi_memory_partition_config_t config;
    ASSERT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_NPS1);
    EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
    EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_SYSTEM_REBOOT);
  }
}

// A second line that is not the pending line says nothing: not even that nothing is pending.
TEST(GpuUnit, MemoryPartitionConfigReportsUnknownForAnUnrecognizedSecondLine) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  for (const char* content :
       {"NPS1\np: NPS2 a: d\n", "NPS1\nX: NPS2 A: D\n", "NPS1\nP:NPS2 A:D\n", "NPS1\nNPS2\n",
        "NPS1\nP:extra NPS2 A: D\n", "NPS1\nT: 30 P: NPS2 A: D\n", "NPS1\nP:\n"}) {
    SCOPED_TRACE(content);
    gpu.WriteCurrentFile(content);

    amdsmi_memory_partition_config_t config;
    ASSERT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_NPS1);
    EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
    EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
  }
}

// The driver prints UNKNOWN for a mode it cannot name, and knows NPS3 and NPS6.
// An empty file or a blank first line also gives no active mode.
TEST(GpuUnit, MemoryPartitionConfigRejectsAnActiveModeItCannotName) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  for (const char* content : {"UNKNOWN\n", "NPS3\nP: NPS1 A: D\n", "NPS2X\n", "NPS22\n", "NPS02\n",
                              "\n", "", "\nNPS2\n"}) {
    SCOPED_TRACE(content);
    gpu.WriteCurrentFile(content);

    // What the caller's buffer held must not survive the failure.
    amdsmi_memory_partition_config_t config;
    std::memset(&config, 0xFF, sizeof(config));
    EXPECT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_UNEXPECTED_DATA);
    EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
    EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
    EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
  }
}

// A driver that does not print the pending line says nothing: that is not "nothing pending".
TEST(GpuUnit, MemoryPartitionConfigReportsUnknownWithoutAPendingLine) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  gpu.WriteCurrentFile("NPS1\n");

  amdsmi_memory_partition_config_t config;
  ASSERT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_NPS1);
  EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}

// A GPU without memory partitions, or a secondary partition, has no file.
TEST(GpuUnit, MemoryPartitionConfigIsNotSupportedWithoutTheFile) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;

  amdsmi_memory_partition_config_t config;
  std::memset(&config, 0xFF, sizeof(config));
  EXPECT_EQ(gpu.GetConfig(&config), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}

// A file the caller may not read is there: that is not "not supported". Root would read it
// anyway, so the call runs as an unprivileged user.
TEST(GpuUnit, MemoryPartitionConfigIsNoPermForAnUnreadableFile) {
  ScopedAmdsmiInit smi_init;
  FakeGpu gpu;
  gpu.WriteCurrentFile("NPS1\nP: NPS2 A: D\n");
  gpu.MakeCurrentFileUnreadable();

  // Checked where the call runs: a failure in a forked child comes back as UNKNOWN_ERROR.
  auto get_config = [&gpu] {
    amdsmi_memory_partition_config_t config;
    std::memset(&config, 0xFF, sizeof(config));
    const amdsmi_status_t status = gpu.GetConfig(&config);
    EXPECT_EQ(config.mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
    EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
    EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
    return status;
  };
  EXPECT_EQ(RunAsUnprivilegedUser(get_config), AMDSMI_STATUS_NO_PERM);
}
