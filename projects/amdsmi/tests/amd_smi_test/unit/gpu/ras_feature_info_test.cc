// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_gpu_ras_feature_info() must write every byte of its output. Runs the public API on a
// fake sysfs tree with the output prefilled with 0x00 and 0xFF, and checks that ras_info and
// needs_reboot come from ras/features and ras/schema, not from the caller's buffer. No GPU
// required.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_drm.h"
#include "amd_smi/impl/amd_smi_gpu_device.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "test_common.h"
#include "test_fixture_utils.h"

namespace {

namespace test_hooks = amd::smi::test_hooks;

constexpr unsigned char kPrefills[] = {0x00, 0xFF};
constexpr char kVersionLine[] = "table version: 0x10000\n";
constexpr uint32_t kVersion = 0x10000;

// A fake GPU whose ras/ files are the ones the API reads, registered with RocmSMI and AMDSmiSystem
// for the life of the object.
class FakeRasDevice {
 public:
  FakeRasDevice()
      : root_guard_(test_hooks::SysfsDrmRoot, test_hooks::SetSysfsDrmRoot, tree_.root()),
        device_(tree_.root() + "/card0"),
        gpu_device_(device_.index(), "card0", amdsmi_bdf_t{}, drm_),
        registration_(&gpu_device_) {}

  void WriteRas(const std::string& file, const std::string& content) {
    tree_.WriteFile("card0/device/ras/" + file, content);
  }

  amdsmi_processor_handle handle() const { return registration_.handle(); }

 private:
  ScopedAmdsmiInit init_;
  FakeSysfsTree tree_;
  amd::smi::testing::ScopedOverride<std::string> root_guard_;
  ScopedRocmSmiDevice device_;
  amd::smi::AMDSmiDrm drm_;
  amd::smi::AMDSmiGPUDevice gpu_device_;
  amd::smi::testing::ScopedProcessorRegistration registration_;
};

amdsmi_status_t CallRasFeatureInfo(amdsmi_processor_handle handle, amdsmi_ras_feature_t* info,
                                   amdsmi_status_t expected) {
  const bool verbose = GetTestVerbosity() >= TestBase::VERBOSE_STANDARD;
  DISPLAY_AMDSMI_API("amdsmi_get_gpu_ras_feature_info", "", verbose);
  amdsmi_status_t status = amdsmi_get_gpu_ras_feature_info(handle, info);
  DISPLAY_AMDSMI_STATUS(verbose, __FILE__, __LINE__, status, expected);
  return status;
}

struct RasCase {
  const char* features;
  const char* schema;
  uint32_t schema_flag;
  bool dram_ecc;
  bool sram_ecc;
  bool poisoning;
};

// Every byte of a successful result is checked, for both prefills.
void ExpectRasFeatureInfo(const RasCase& c) {
  SCOPED_TRACE(::testing::Message() << "features " << c.features << ", schema " << c.schema);
  FakeRasDevice fake;
  fake.WriteRas("version", kVersionLine);
  fake.WriteRas("schema", std::string("schema: ") + c.schema + "\n");
  fake.WriteRas("features", std::string("feature mask: ") + c.features + "\n");

  amdsmi_ras_feature_t expected;
  std::memset(&expected, 0, sizeof(expected));
  expected.ras_eeprom_version = kVersion;
  expected.ecc_correction_schema_flag = c.schema_flag;
  expected.ras_info.dram_ecc = c.dram_ecc;
  expected.ras_info.sram_ecc = c.sram_ecc;
  expected.ras_info.poisoning = c.poisoning;

  for (unsigned char prefill : kPrefills) {
    SCOPED_TRACE(::testing::Message() << "prefill 0x" << std::hex << static_cast<int>(prefill));
    amdsmi_ras_feature_t info;
    std::memset(&info, prefill, sizeof(info));

    ASSERT_EQ(CallRasFeatureInfo(fake.handle(), &info, AMDSMI_STATUS_SUCCESS),
              AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(info.ras_eeprom_version, kVersion);
    EXPECT_EQ(info.ecc_correction_schema_flag, c.schema_flag);
    EXPECT_EQ(info.ras_info.dram_ecc == 1, c.dram_ecc);
    EXPECT_EQ(info.ras_info.sram_ecc == 1, c.sram_ecc);
    EXPECT_EQ(info.ras_info.poisoning == 1, c.poisoning);
    EXPECT_EQ(info.ras_info.rsvd, 0u);
    EXPECT_EQ(std::memcmp(&info, &expected, sizeof(info)), 0)
        << "needs_reboot or a padding byte kept the prefill";
  }
}

// A failed call leaves the caller's buffer as it was.
void ExpectFailureLeavesOutputUntouched(const FakeRasDevice& fake, amdsmi_status_t expected) {
  for (unsigned char prefill : kPrefills) {
    SCOPED_TRACE(::testing::Message() << "prefill 0x" << std::hex << static_cast<int>(prefill));
    amdsmi_ras_feature_t info;
    amdsmi_ras_feature_t untouched;
    std::memset(&info, prefill, sizeof(info));
    std::memset(&untouched, prefill, sizeof(untouched));

    EXPECT_EQ(CallRasFeatureInfo(fake.handle(), &info, expected), expected);
    EXPECT_EQ(std::memcmp(&info, &untouched, sizeof(info)), 0);
  }
}

// Values of a Radeon AI PRO R9700 (Navi48): memory ECC on (UMC and DF), no SRAM ECC, no poison.
TEST(GpuUnit, RasFeatureInfoMemoryEccOnlyReportsDramEcc) {
  ExpectRasFeatureInfo({"0x101", "0x7", 0x7, true, false, false});
}

// amdgpu reports schema 0x8 when poison mode is supported.
TEST(GpuUnit, RasFeatureInfoAllBlocksWithPoisonReportsEveryFlag) {
  ExpectRasFeatureInfo({"0x1abf877", "0x8", 0x8, true, true, true});
}

// The poison bit counts when the other schema bits are set with it.
TEST(GpuUnit, RasFeatureInfoPoisonWithOtherSchemaBitsReportsPoisoning) {
  ExpectRasFeatureInfo({"0x101", "0xf", 0xf, true, false, true});
}

TEST(GpuUnit, RasFeatureInfoSramBlocksOnlyReportsSramEcc) {
  ExpectRasFeatureInfo({"0x6", "0x7", 0x7, false, true, false});
}

// DF alone is neither the memory controller nor an SRAM ECC block.
TEST(GpuUnit, RasFeatureInfoDfBlockOnlyReportsNoEcc) {
  ExpectRasFeatureInfo({"0x100", "0x7", 0x7, false, false, false});
}

TEST(GpuUnit, RasFeatureInfoNoBlocksEnabledReportsNoEcc) {
  ExpectRasFeatureInfo({"0x0", "0x7", 0x7, false, false, false});
}

// Bits 31:29 of the mask are the socket ID on a multi-GPU host, not RAS blocks.
TEST(GpuUnit, RasFeatureInfoSocketIdBitsAreNotSramEcc) {
  ExpectRasFeatureInfo({"0xe0000101", "0x7", 0x7, true, false, false});
}

// Bit 28 is the highest block below the socket ID bits.
TEST(GpuUnit, RasFeatureInfoHighestBlockBelowSocketIdReportsSramEcc) {
  ExpectRasFeatureInfo({"0x10000000", "0x7", 0x7, false, true, false});
}

// Values of the second GPU of an MI300A: SDMA, GFX and MMHUB with socket ID 2.
TEST(GpuUnit, RasFeatureInfoSocketIdBitsKeepSramEccOfRealBlocks) {
  ExpectRasFeatureInfo({"0x4000000e", "0x8", 0x8, false, true, true});
}

TEST(GpuUnit, RasFeatureInfoMissingFeatureMaskIsNotSupported) {
  FakeRasDevice fake;
  fake.WriteRas("version", kVersionLine);
  fake.WriteRas("schema", "schema: 0x7\n");

  ExpectFailureLeavesOutputUntouched(fake, AMDSMI_STATUS_NOT_SUPPORTED);
}

TEST(GpuUnit, RasFeatureInfoUnparsableFeatureMaskFails) {
  FakeRasDevice fake;
  fake.WriteRas("version", kVersionLine);
  fake.WriteRas("schema", "schema: 0x7\n");
  fake.WriteRas("features", "feature mask: garbage\n");

  ExpectFailureLeavesOutputUntouched(fake, AMDSMI_STATUS_API_FAILED);
}

TEST(GpuUnit, RasFeatureInfoNullOutputIsInvalid) {
  FakeRasDevice fake;

  EXPECT_EQ(CallRasFeatureInfo(fake.handle(), nullptr, AMDSMI_STATUS_INVAL), AMDSMI_STATUS_INVAL);
}

}  // namespace
