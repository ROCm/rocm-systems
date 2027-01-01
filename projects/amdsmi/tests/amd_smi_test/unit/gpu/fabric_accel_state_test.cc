// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The sysfs ualink/accel_state strings, read through the public fabric info API
// from a fake sysfs tree. No GPU required.

#include <gtest/gtest.h>

#include <string>
#include <utility>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::test_hooks::SetSysfsDrmRoot;
using amd::smi::test_hooks::SysfsDrmRoot;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::ScopedProcessorRegistration;

TEST(GpuUnit, FabricAccelStateDistinguishesPpodFromVpodConfigured) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  ScopedOverride<std::string> root_guard(SysfsDrmRoot, SetSysfsDrmRoot, tree.root());
  ScopedRocmSmiDevice rocm_device(tree.root() + "/rocm_smi_backing");
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), "card0", amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  const std::pair<const char*, amdsmi_fabric_accelerator_vpod_state_t> cases[] = {
      {"configured", AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_PPOD_CONFIGURED},
      {"ppod_configured", AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_PPOD_CONFIGURED},
      {"vpod_configured", AMDSMI_FABRIC_ACCELERATOR_VPOD_STATE_VPOD_CONFIGURED},
  };
  for (const auto& [sysfs_value, expected_state] : cases) {
    SCOPED_TRACE(sysfs_value);
    tree.WriteFile("card0/device/ualink/accel_state", std::string(sysfs_value) + "\n");

    amdsmi_fabric_info_t info{};
    ASSERT_EQ(amdsmi_get_gpu_fabric_info(registration.handle(), &info), AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(info.fabric_info.v1.accel_state, expected_state);
  }
}

}  // namespace
