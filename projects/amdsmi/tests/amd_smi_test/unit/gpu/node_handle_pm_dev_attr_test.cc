// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Unit tests for the pm_dev_attr gating in amdsmi_get_node_handle(),
// exercising the real public API with a synthetic GPU device and a
// temporary sysfs tree -- no GPU required. See
// docs/design/faking-external-interfaces.md for the fixture pattern.
//
// Newer ASICs mark the node power manager via the pm_dev_attr NODE_MANAGER
// bit instead of the OAM-0 convention. The synthetic device reports no OAM
// ID, so SUCCESS here can only come from the pm_dev_attr path -- the OAM-0
// fallback alone would return NOT_SUPPORTED.

#include <gtest/gtest.h>

#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "test_common.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::test_hooks::SetSysfsDrmRoot;
using amd::smi::test_hooks::SysfsDrmRoot;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::ScopedProcessorRegistration;

// Calls amdsmi_get_node_handle() against a synthetic device whose
// pm_dev_attr file holds `pm_dev_attr_content`. The NPM board files are
// always present so only the pm_dev_attr gate can cause a failure.
amdsmi_status_t GetNodeHandleStatus(const std::string& pm_dev_attr_content,
                                    amdsmi_node_handle* node_handle) {
  ScopedAmdsmiInit smi_init;
  FakeSysfsTree tree;
  const std::string gpu_path = "card_test_node_gate";

  tree.WriteFile(gpu_path + "/device/pm_dev_attr", pm_dev_attr_content);
  tree.WriteFile(gpu_path + "/device/board/npm_status", "1\n");

  // The guard restores the previous root on scope exit.
  ScopedOverride<std::string> root_guard(SysfsDrmRoot, SetSysfsDrmRoot, tree.root());

  // Supplies the renderD<N> link amdsmi_get_node_handle() resolves
  // the device path through, plus the drm_render_minor identifiers.
  ScopedRocmSmiDevice rocm_device(tree.root() + "/" + gpu_path);
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), gpu_path, amdsmi_bdf_t{}, drm);

  // Public API handle validation requires a registered processor.
  ScopedProcessorRegistration registration(&gpu_device);

  const bool verbose = GetTestVerbosity() >= TestBase::VERBOSE_STANDARD;
  DISPLAY_AMDSMI_API("amdsmi_get_node_handle", "card=" + gpu_path, verbose);
  amdsmi_status_t status = amdsmi_get_node_handle(registration.handle(), node_handle);
  DISPLAY_AMDSMI_STATUS(verbose, __FILE__, __LINE__, status, AMDSMI_STATUS_SUCCESS);
  return status;
}

// A device whose pm_dev_attr lacks the NODE_MANAGER bit must be rejected
// even though its NPM board files exist.
TEST(GpuUnit, NodeHandlePmDevAttrWithoutNodeManagerBitIsNotSupported) {
  amdsmi_node_handle node_handle = nullptr;
  EXPECT_EQ(GetNodeHandleStatus("0x2\n", &node_handle), AMDSMI_STATUS_NOT_SUPPORTED);
  EXPECT_EQ(node_handle, nullptr);
}

// The NODE_MANAGER bit alone selects the device: the synthetic device has
// no OAM ID, so this SUCCESS proves the pm_dev_attr path is taken instead
// of the OAM-0 fallback.
TEST(GpuUnit, NodeHandlePmDevAttrNodeManagerBitSucceeds) {
  amdsmi_node_handle node_handle = nullptr;
  EXPECT_EQ(GetNodeHandleStatus("0x3\n", &node_handle), AMDSMI_STATUS_SUCCESS);
  EXPECT_NE(node_handle, nullptr);
}

// A pm_dev_attr that exists but cannot be parsed is a driver problem, not
// an older ASIC: it must surface as FILE_ERROR rather than silently fall
// back to the legacy OAM-0 heuristic.
TEST(GpuUnit, NodeHandlePmDevAttrUnparsableIsFileError) {
  amdsmi_node_handle node_handle = nullptr;
  EXPECT_EQ(GetNodeHandleStatus("garbage\n", &node_handle), AMDSMI_STATUS_FILE_ERROR);
  EXPECT_EQ(node_handle, nullptr);
}

}  // namespace
