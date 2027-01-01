// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Fabric telemetry status when no UALoE session is open: a permission denial
// from ualoe_open() is reported as NO_PERM, every other failure (and a GPU with
// no IFoE function) as NOT_SUPPORTED. No GPU or IFoE hardware required.

#include <gtest/gtest.h>

#include <cerrno>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiGPUDevice;

TEST(GpuUnit, FabricOpenPermissionErrorsMapToNoPerm) {
  EXPECT_EQ(AMDSmiGPUDevice::ualoe_open_error_to_status(EACCES), AMDSMI_STATUS_NO_PERM)
      << "EACCES opening the root-only IFoE device must surface as NO_PERM";
  EXPECT_EQ(AMDSmiGPUDevice::ualoe_open_error_to_status(EPERM), AMDSMI_STATUS_NO_PERM)
      << "EPERM from the IFoE driver must surface as NO_PERM";
}

TEST(GpuUnit, FabricOpenOtherErrorsMapToNotSupported) {
  for (int open_errno : {ENODEV, ENOENT, ENOMEM, EPROTO, EINVAL, ETIMEDOUT}) {
    EXPECT_EQ(AMDSmiGPUDevice::ualoe_open_error_to_status(open_errno), AMDSMI_STATUS_NOT_SUPPORTED)
        << "errno " << open_errno << " means the fabric is unavailable, not a permission issue";
  }
}

// A registered GPU with no IFoE function never opens a session: all three
// telemetry calls report NOT_SUPPORTED, not NO_PERM.
TEST(GpuUnit, FabricTelemetryWithoutIfoeIsNotSupported) {
  ScopedAmdsmiInit init;
  FakeSysfsTree tree;

  ScopedRocmSmiDevice rocm_device(tree.root() + "/card0");
  amd::smi::AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), "card0", amdsmi_bdf_t{}, drm);
  amd::smi::testing::ScopedProcessorRegistration registration(&gpu_device);

  ASSERT_FALSE(gpu_device.has_ifoe_related_bdf()) << "test needs a GPU with no IFoE function";
  EXPECT_EQ(gpu_device.get_ualoe_status(), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(gpu_device.get_ualoe_handle(), -1);

  const uint32_t mask = AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_UALOE;
  amdsmi_fabric_telemetry_t* telemetry = nullptr;
  EXPECT_EQ(amdsmi_alloc_fabric_telemetry(registration.handle(), mask, &telemetry),
            AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(telemetry, nullptr);

  amdsmi_fabric_telemetry_t dummy = {};
  EXPECT_EQ(amdsmi_get_fabric_telemetry_data(registration.handle(), &dummy),
            AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(amdsmi_free_fabric_telemetry(registration.handle(), &dummy),
            AMDSMI_STATUS_NOT_SUPPORTED);
}

}  // namespace
