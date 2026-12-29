// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests for amdsmi_get_gpu_memory_partition_config()'s pending-state fields at the
// AMDSMI public-API layer, on top of the pure parser (memory_partition_pending_parse_test.cc) and
// the rocm_smi-layer sysfs read (memory_partition_pending_read_test.cc). RSMI and AMDSMI memory
// partition enums have different numeric values for NPS4/NPS8 (RSMI_MEMORY_PARTITION_NPS4 == 3,
// AMDSMI_MEMORY_PARTITION_NPS4 == 4; RSMI's NPS8 == 4, AMDSMI's == 8), so the string-based
// remapping in amd_smi.cc is the one place a wrong value would land undetected without a test
// exercising the full call path.

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "rocm_smi/rocm_smi.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::testing::ScopedProcessorRegistration;

constexpr char kCard[] = "card_memory_partition_pending_config";

// amdsmi_get_gpu_memory_partition_config()'s result for a fake card whose current_memory_partition
// sysfs file holds `current_file_content`. Caller must hold a ScopedAmdsmiInit.
amdsmi_memory_partition_config_t ReadConfig(const std::string& current_file_content) {
  FakeSysfsTree tree;
  tree.WriteFile(std::string(kCard) + "/device/current_memory_partition", current_file_content);
  ScopedRocmSmiDevice rocm_device(tree.root() + "/" + kCard);
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), kCard, amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  amdsmi_memory_partition_config_t config{};
  EXPECT_EQ(amdsmi_get_gpu_memory_partition_config(registration.handle(), &config),
            AMDSMI_STATUS_SUCCESS);
  return config;
}

}  // namespace

// Every NPS mode and action maps from the RSMI-layer sysfs string to its own AMDSMI enum value.
TEST(GpuUnit, MemoryPartitionConfigPendingModeAndActionMapToAmdsmiEnums) {
  ScopedAmdsmiInit smi_init;
  const struct {
    const char* active_mode_str;
    const char* pending_mode_str;
    const char* action_code;
    amdsmi_memory_partition_type_t expected_mode;
    amdsmi_memory_partition_pending_action_t expected_action;
  } cases[] = {
      {"NPS2", "NPS1", "D", AMDSMI_MEMORY_PARTITION_NPS1,
       AMDSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD},
      {"NPS1", "NPS2", "D", AMDSMI_MEMORY_PARTITION_NPS2,
       AMDSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD},
      {"NPS1", "NPS4", "S", AMDSMI_MEMORY_PARTITION_NPS4,
       AMDSMI_MEMORY_PARTITION_PENDING_ACTION_SYSTEM_REBOOT},
      {"NPS1", "NPS8", "S", AMDSMI_MEMORY_PARTITION_NPS8,
       AMDSMI_MEMORY_PARTITION_PENDING_ACTION_SYSTEM_REBOOT},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(std::string("pending ") + c.pending_mode_str + " A: " + c.action_code);
    std::string content = std::string(c.active_mode_str) + "\nP: " + c.pending_mode_str +
                          " A: " + c.action_code + "\n";
    amdsmi_memory_partition_config_t config = ReadConfig(content);
    EXPECT_EQ(config.pending_mp_mode, c.expected_mode);
    EXPECT_EQ(config.pending_action, c.expected_action);
  }
}

// No second sysfs line -- the driver doesn't report pending state: the mode is UNKNOWN and
// the action is the reload such a driver needs, not left stale from a previous call.
TEST(GpuUnit, MemoryPartitionConfigNoPendingLineReportsDriverReload) {
  ScopedAmdsmiInit smi_init;
  amdsmi_memory_partition_config_t config = ReadConfig("NPS1\n");
  EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD);
}

TEST(GpuUnit, MemoryPartitionConfigNoneLineReportsNothingPending) {
  ScopedAmdsmiInit smi_init;
  amdsmi_memory_partition_config_t config = ReadConfig("NPS1\nP: NONE\n");
  EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_NONE);
}

// A malformed second line is UNEXPECTED_DATA at the parser layer
// (memory_partition_pending_parse_test.cc), but the getter must still succeed overall and
// report UNKNOWN rather than failing the whole call (which would also lose the
// caps and current mode that `partition --memory` depends on).
TEST(GpuUnit, MemoryPartitionConfigMalformedSecondLineStillSucceedsWithUnknown) {
  ScopedAmdsmiInit smi_init;
  amdsmi_memory_partition_config_t config = ReadConfig("NPS1\ngarbage\n");
  EXPECT_EQ(config.pending_mp_mode, AMDSMI_MEMORY_PARTITION_UNKNOWN);
  EXPECT_EQ(config.pending_action, AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN);
}
