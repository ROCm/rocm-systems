// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests for the card form factor. The driver writes "type : <cem|oam|eam|unknown>"
// to <card>/device/board_info; rsmi_dev_pcie_slot_type_get() maps it and amdsmi_get_pcie_info()
// reports it as pcie_static.slot_type. Fake sysfs trees stand in for the driver's files.

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_gpu_metrics.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiDrm;
using amd::smi::AMDSmiGPUDevice;
using amd::smi::test_hooks::SetSysfsDrmRoot;
using amd::smi::test_hooks::SysfsDrmRoot;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::ScopedProcessorRegistration;

constexpr char kCard[] = "card_slot_type";

// The slot type rsmi_dev_pcie_slot_type_get() reads from a fake card's board_info.
rsmi_status_t ReadSlotType(const std::string& board_info, rsmi_pcie_slot_type_t* type) {
  FakeSysfsTree tree;
  tree.WriteFile(std::string(kCard) + "/device/board_info", board_info);
  ScopedRocmSmiDevice device(tree.root() + "/" + kCard);
  return rsmi_dev_pcie_slot_type_get(device.index(), type);
}

// The slot type amdsmi_get_pcie_info() reports for a fake GPU; nullptr = no board_info file.
amdsmi_card_form_factor_t PcieInfoSlotType(const char* board_info) {
  FakeSysfsTree tree;
  tree.WriteFile(std::string(kCard) + "/device/max_link_width", "16\n");
  tree.WriteFile(std::string(kCard) + "/device/max_link_speed", "32.0 GT/s PCIe\n");
  if (board_info != nullptr) {
    tree.WriteFile(std::string(kCard) + "/device/board_info", board_info);
  }
  // The call also reads gpu_metrics; a valid, otherwise-zero v1.0 table lets it succeed.
  amd::smi::AMDGpuMetrics_v10_t metrics{};
  metrics.m_common_header.m_structure_size = static_cast<uint16_t>(sizeof(metrics));
  metrics.m_common_header.m_format_revision = 1;
  metrics.m_common_header.m_content_revision = 0;
  tree.WriteFile(std::string(kCard) + "/device/gpu_metrics",
                 std::string(reinterpret_cast<const char*>(&metrics), sizeof(metrics)));

  ScopedOverride<std::string> root_guard(SysfsDrmRoot, SetSysfsDrmRoot, tree.root());
  ScopedRocmSmiDevice rocm_device(tree.root() + "/" + kCard);
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), kCard, amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  amdsmi_pcie_info_t info{};
  EXPECT_EQ(amdsmi_get_pcie_info(registration.handle(), &info), AMDSMI_STATUS_SUCCESS);
  return info.pcie_static.slot_type;
}

}  // namespace

// Each board type the driver reports maps to its own value, and any other type to UNKNOWN.
TEST(GpuUnit, PcieSlotTypeFollowsBoardInfo) {
  const struct {
    const char* board_info;
    rsmi_pcie_slot_type_t expected;
  } cases[] = {
      {"type : oam\n", RSMI_PCIE_SLOT_OAM},
      {"type : cem\n", RSMI_PCIE_SLOT_CEM},
      {"type : eam\n", RSMI_PCIE_SLOT_EAM},
      {"type : unknown\n", RSMI_PCIE_SLOT_UNKNOWN},
      {"type : not_a_board\n", RSMI_PCIE_SLOT_UNKNOWN},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.board_info);
    // PCIE is the one value no case expects, so a stale or unwritten result fails.
    rsmi_pcie_slot_type_t type = RSMI_PCIE_SLOT_PCIE;
    EXPECT_EQ(ReadSlotType(c.board_info, &type), RSMI_STATUS_SUCCESS);
    EXPECT_EQ(type, c.expected);
  }
}

// Without board_info there is no board type to report.
TEST(GpuUnit, PcieSlotTypeWithoutBoardInfoIsNotSupported) {
  FakeSysfsTree tree;
  // Any file creates the card's device directory; board_info is the one left out.
  tree.WriteFile(std::string(kCard) + "/device/vendor", "0x1002\n");
  ScopedRocmSmiDevice device(tree.root() + "/" + kCard);
  rsmi_pcie_slot_type_t type = RSMI_PCIE_SLOT_PCIE;
  EXPECT_EQ(rsmi_dev_pcie_slot_type_get(device.index(), &type), RSMI_STATUS_NOT_SUPPORTED);
}

// The public API reports every board type, UNKNOWN for a type it does not know, and PCIE when
// there is no board_info file.
TEST(GpuUnit, PcieInfoReportsTheBoardFormFactor) {
  ScopedAmdsmiInit smi_init;
  const struct {
    const char* board_info;
    amdsmi_card_form_factor_t expected;
  } cases[] = {
      {"type : eam\n", AMDSMI_CARD_FORM_FACTOR_EAM},
      {"type : oam\n", AMDSMI_CARD_FORM_FACTOR_OAM},
      {"type : cem\n", AMDSMI_CARD_FORM_FACTOR_CEM},
      {"type : unknown\n", AMDSMI_CARD_FORM_FACTOR_UNKNOWN},
      {"type : not_a_board\n", AMDSMI_CARD_FORM_FACTOR_UNKNOWN},
      {nullptr, AMDSMI_CARD_FORM_FACTOR_PCIE},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.board_info != nullptr ? c.board_info : "no board_info");
    EXPECT_EQ(PcieInfoSlotType(c.board_info), c.expected);
  }
}
