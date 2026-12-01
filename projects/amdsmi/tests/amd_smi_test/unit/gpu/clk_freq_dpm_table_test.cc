// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Unit tests for pp_dpm_* frequency-table parsing, driving the real public API
// against temporary sysfs files -- no GPU required. See
// docs/design/faking-external-interfaces.md for the fixture pattern.

#include <gtest/gtest.h>

#include <cstdint>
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

// Renoir/Vangogh append the live clock with no "<index>:" prefix when it
// matches no table entry. Counting it as a level shifts every parsed field.
constexpr const char* kFclkWithIndexLessLine =
    "2: 400Mhz \n"
    "3: 1067Mhz \n"
    "   1066Mhz *\n";

constexpr const char* kSclkWellFormed =
    "0: 200Mhz \n"
    "1: 400Mhz *\n"
    "2: 2000Mhz \n";

amdsmi_status_t ReadClkFreq(const std::string& gpu_path, const std::string& attr,
                            const std::string& contents, amdsmi_clk_type_t clk_type,
                            amdsmi_frequencies_t* out) {
  FakeSysfsTree tree;
  tree.WriteFile(gpu_path + "/device/" + attr, contents);

  ScopedOverride<std::string> root_guard(SysfsDrmRoot, SetSysfsDrmRoot, tree.root());

  ScopedRocmSmiDevice rocm_device(tree.root() + "/" + gpu_path);
  AMDSmiDrm drm;
  AMDSmiGPUDevice gpu_device(rocm_device.index(), gpu_path, amdsmi_bdf_t{}, drm);
  ScopedProcessorRegistration registration(&gpu_device);

  return amdsmi_get_clk_freq(registration.handle(), clk_type, out);
}

// The appended current-clock line is telemetry, not a selectable level: it must
// not be counted, and must not break parsing of the levels that precede it.
TEST(GpuUnit, ClkFreqIgnoresIndexLessCurrentLine) {
  ScopedAmdsmiInit smi_init;
  amdsmi_frequencies_t freqs{};

  amdsmi_status_t status = ReadClkFreq("card_test_fclk", "pp_dpm_fclk",
                                       kFclkWithIndexLessLine, AMDSMI_CLK_TYPE_DF, &freqs);

  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(freqs.num_supported, 2u);
  EXPECT_EQ(freqs.frequency[0], 400000000u);
  EXPECT_EQ(freqs.frequency[1], 1067000000u);

  // No remaining line carries '*', so no level is current.
  EXPECT_EQ(freqs.current, UINT32_MAX);
}

// A table whose current level is marked normally must be unaffected.
TEST(GpuUnit, ClkFreqParsesWellFormedTable) {
  ScopedAmdsmiInit smi_init;
  amdsmi_frequencies_t freqs{};

  amdsmi_status_t status = ReadClkFreq("card_test_sclk", "pp_dpm_sclk", kSclkWellFormed,
                                       AMDSMI_CLK_TYPE_SYS, &freqs);

  EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(freqs.num_supported, 3u);
  EXPECT_EQ(freqs.current, 1u);
  EXPECT_EQ(freqs.frequency[freqs.current], 400000000u);
}

}  // namespace
