// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// num_profiles must count the profiles reported in available_profiles, for
// every pp_power_profile_mode layout the driver prints.
#include <gtest/gtest.h>

#include <bitset>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_main.h"

namespace fs = std::filesystem;

namespace {

const rsmi_bit_field_t kAllKnownProfiles =
    RSMI_PWR_PROF_PRST_CUSTOM_MASK | RSMI_PWR_PROF_PRST_VIDEO_MASK |
    RSMI_PWR_PROF_PRST_POWER_SAVING_MASK | RSMI_PWR_PROF_PRST_COMPUTE_MASK |
    RSMI_PWR_PROF_PRST_VR_MASK | RSMI_PWR_PROF_PRST_3D_FULL_SCR_MASK |
    RSMI_PWR_PROF_PRST_BOOTUP_DEFAULT;

// One line per profile.
const char kOneLinePerProfile[] =
    R"(NUM        MODE_NAME BUSY_SET_POINT FPS USE_RLC_BUSY MIN_ACTIVE_LEVEL
  0 BOOTUP_DEFAULT :             70  60          0              0
  1 3D_FULL_SCREEN :             70  60          1              3
  2   POWER_SAVING :             90  60          0              0
  3          VIDEO*:             70  60          0              0
  4             VR :             70  90          0              0
  5        COMPUTE :             30  60          0              6
  6         CUSTOM :              0   0          0              0
)";

// Navi21 layout: a profile line followed by three clock lines.
const char kThreeClockLinesPerProfile[] =
    R"(PROFILE_INDEX(NAME) CLOCK_TYPE(NAME) FPS MinFreqType MinActiveFreqType MinActiveFreq BoosterFreqType BoosterFreq PD_Data_limit_c PD_Data_error_coeff PD_Data_error_rate_coeff
 0 BOOTUP_DEFAULT :
                    0(       GFXCLK)       0       5       1       0       4     800 4587520  -65536       0
                    1(       SOCCLK)       0       5       1       0       1       0 3276800  -65536   -6553
                    2(       MEMCLK)       0       5       1       0       4     800  327680  -65536       0
 1 3D_FULL_SCREEN :
                    0(       GFXCLK)       0       5       0    1600       4     650 5242880   -3276       0
                    1(       SOCCLK)       0       5       1       0       1       0  655360  -65536   -6553
                    2(       MEMCLK)       0       5       4     850       4     800  327680  -65536       0
 2   POWER_SAVING :
                    0(       GFXCLK)       0       5       1       0       3       0 5898240  -65536       0
                    1(       SOCCLK)       0       5       1       0       1       0 3407872  -65536   -6553
                    2(       MEMCLK)       0       5       1       0       3       0 1966080  -65536       0
 3          VIDEO :
                    0(       GFXCLK)       0       5       1       0       4     500 4587520  -65536       0
                    1(       SOCCLK)       0       5       1       0       1       0 3473408  -65536   -6553
                    2(       MEMCLK)       0       5       1       0       4     500 1966080  -65536       0
 4             VR :
                    0(       GFXCLK)       0       5       4    1000       1       0 3276800       0       0
                    1(       SOCCLK)       0       5       1       0       1       0  655360  -65536   -6553
                    2(       MEMCLK)       0       5       1       0       4     800  327680  -65536       0
 5        COMPUTE*:
                    0(       GFXCLK)       0       5       1       0       4     800 4587520  -65536       0
                    1(       SOCCLK)       0       5       1       0       1       0 3276800  -65536   -6553
                    2(       MEMCLK)       0       5       1       0       4     800  327680  -65536       0
 6         CUSTOM :
                    0(       GFXCLK)       0       5       1       0       4     800 4587520  -65536       0
                    1(       SOCCLK)       0       5       1       0       1       0 3276800  -65536   -6553
                    2(       MEMCLK)       0       5       1       0       4     800  327680  -65536       0
)";

// Navi48 layout: two clock lines per profile, plus WINDOW_3D, which has no
// preset mask.
const char kTwoClockLinesPerProfile[] =
    R"(PROFILE_INDEX(NAME) CLOCK_TYPE(NAME) FPS MinActiveFreqType MinActiveFreq BoosterFreqType BoosterFreq PD_Data_limit_c PD_Data_error_coeff PD_Data_error_rate_coeff
 0 BOOTUP_DEFAULT*:
                    0(       GFXCLK)       0       1       0       4     800 4587520  -65536       0
                    1(         FCLK)       0       3       0       1       0 5898240   -6553   -6553
 1 3D_FULL_SCREEN :
                    0(       GFXCLK)       0       1       0       1       0 5570560    -655   -6553
                    1(         FCLK)       0       1       0       1       0 5898240   -6553   -6553
 2   POWER_SAVING :
                    0(       GFXCLK)       0       1       0       3       0 5898240  -65536       0
                    1(         FCLK)       0       1       0       1       0 5898240  -65536   -6553
 3          VIDEO :
                    0(       GFXCLK)       0       1       0       4     500 4587520  -65536       0
                    1(         FCLK)       0       1       0       1       0 5898240   -6553   -6553
 4             VR :
                    0(       GFXCLK)       0       4     600       1       0 4587520  -16384       0
                    1(         FCLK)       0       1       0       1       0 5898240   -6553   -6553
 5        COMPUTE :
                    0(       GFXCLK)       0       4     600       1       0 4587520  -16384       0
                    1(         FCLK)       0       1       0       1       0 5898240   -6553   -6553
 6         CUSTOM :
                    0(       GFXCLK)       0       1       0       4     800 4587520  -65536       0
                    1(         FCLK)       0       3       0       1       0 5898240   -6553   -6553
 7      WINDOW_3D :
                    0(       GFXCLK)       0       1       0       1       0 5570560    -655   -6553
                    1(         FCLK)       0       3       0       1       0 5898240   -6553   -6553
)";

// Appends a Device whose pp_power_profile_mode holds the given text to the live
// amd::smi::RocmSMI::devices() vector for the lifetime of the test.
class ScopedFakePowerProfileDevice {
 public:
  explicit ScopedFakePowerProfileDevice(const std::string& profile_mode) {
    root_ = fs::temp_directory_path() / fs::path("amdsmi_power_profile_presets_faketree_" +
                                                 std::to_string(reinterpret_cast<uintptr_t>(this)));
    fs::create_directories(root_ / "device");
    std::ofstream(root_ / "device" / "pp_power_profile_mode") << profile_mode;

    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices.push_back(std::make_shared<amd::smi::Device>(root_.string(), nullptr));
    dv_ind_ = static_cast<uint32_t>(devices.size() - 1);
  }

  ~ScopedFakePowerProfileDevice() {
    amd::smi::RocmSMI::getInstance().devices().pop_back();
    std::error_code ec;
    fs::remove_all(root_, ec);
  }

  uint32_t dv_ind() const { return dv_ind_; }

 private:
  fs::path root_;
  uint32_t dv_ind_;
};

void ExpectSevenProfiles(const std::string& profile_mode,
                         rsmi_power_profile_preset_masks_t expected_current) {
  ScopedFakePowerProfileDevice fake(profile_mode);

  rsmi_power_profile_status_t status = {};
  ASSERT_EQ(rsmi_dev_power_profile_presets_get(fake.dv_ind(), 0, &status), RSMI_STATUS_SUCCESS);
  EXPECT_EQ(status.available_profiles, kAllKnownProfiles);
  EXPECT_EQ(status.current, expected_current);
  EXPECT_EQ(status.num_profiles, 7u);
  EXPECT_EQ(status.num_profiles, std::bitset<64>(status.available_profiles).count());
}

}  // namespace

TEST(GpuUnit, PowerProfilePresetsFakeTreeCountsOneLinePerProfile) {
  ExpectSevenProfiles(kOneLinePerProfile, RSMI_PWR_PROF_PRST_VIDEO_MASK);
}

TEST(GpuUnit, PowerProfilePresetsFakeTreeCountsProfilesNotClockLines) {
  ExpectSevenProfiles(kThreeClockLinesPerProfile, RSMI_PWR_PROF_PRST_COMPUTE_MASK);
  ExpectSevenProfiles(kTwoClockLinesPerProfile, RSMI_PWR_PROF_PRST_BOOTUP_DEFAULT);
}
