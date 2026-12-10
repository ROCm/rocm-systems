// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Resolving one profile_name to its slot index must not
// depend on any OTHER profile's field content being readable, and the
// is_configured probe (which does read field content) must only ever run
// for writable custom slots. enumerate_profiles() (used by
// resolve_ampp_profile_dir(), the shared prefix of
// activate/configure/fields_get) only reads each profile's directory name
// and "name" file -- it does not touch field content at all, so a broken
// field file in one profile cannot break activating/configuring/resolving
// a different, healthy profile. See
// ampp_uncommitted_custom_slot_faketree_test.cc for the probe's own
// EIO-vs-committed behavior, and ampp_node_scoped_field_faketree_test.cc
// for the fake-Device-tree technique this mirrors.
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_ampp.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_main.h"

namespace fs = std::filesystem;

namespace {

void WriteFile(const fs::path& path, const std::string& contents) {
  fs::create_directories(path.parent_path());
  std::ofstream ofs(path);
  ofs << contents;
}

// Builds a fake app_modes/ tree with profile_0 (non-writable) and profile_5
// (the one writable custom slot, per the mask below), each with a readable
// ppt0_limit field, and appends a Device pointed at it to the live
// amd::smi::RocmSMI::devices() vector for the lifetime of the test.
class ScopedFakeAmppDevice {
 public:
  ScopedFakeAmppDevice() {
    root_ = fs::temp_directory_path() / fs::path("amdsmi_ampp_resolution_isolation_faketree_" +
                                                 std::to_string(reinterpret_cast<uintptr_t>(this)));

    WriteFile(root_ / "device" / "xgmi_physical_id", "0");
    WriteFile(root_ / "device" / "app_modes" / "active_profile", "0");
    WriteFile(root_ / "device" / "app_modes" / "config" / "writable_profile_mask", "0x20");
    WriteFile(profile_field(0, "ppt0_limit"), "2500 W");
    WriteFile(profile_field(5, "ppt0_limit"), "0 W");

    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices.push_back(std::make_shared<amd::smi::Device>(root_.string(), nullptr));
    dv_ind_ = static_cast<uint32_t>(devices.size() - 1);
  }

  ~ScopedFakeAmppDevice() {
    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices.pop_back();
    std::error_code ec;
    fs::remove_all(root_, ec);
  }

  uint32_t dv_ind() const { return dv_ind_; }

  fs::path profile_field(uint32_t index, const std::string& field) const {
    return root_ / "device" / "app_modes" / ("profile_" + std::to_string(index)) / field;
  }

 private:
  fs::path root_;
  uint32_t dv_ind_;
};

}  // namespace

TEST(GpuUnit, AmppFakeTreeUnreadableFieldInOneProfileDoesNotBlockResolvingAnother) {
  if (geteuid() == 0) {
    GTEST_SKIP() << "Running as root: permission bits on profile_5's field file would not "
                    "actually deny the read, so this fixture can't exercise the scenario.";
  }

  ScopedFakeAmppDevice fake;
  chmod(fake.profile_field(5, "ppt0_limit").c_str(), 0);

  // profile_5's field file is unreadable, but resolving and activating the
  // unrelated, healthy profile_0 must still succeed: resolve_ampp_profile_
  // dir() only reads directory names and "name" files, never field content.
  EXPECT_EQ(rsmi_dev_ampp_profile_activate(fake.dv_ind(), "profile_0"), RSMI_STATUS_SUCCESS);

  uint32_t num_fields = 0;
  EXPECT_EQ(rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_0", &num_fields, nullptr),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_fields, 1u);
}

TEST(GpuUnit, AmppFakeTreeNonWritableProfileIsAlwaysConfiguredEvenWithUnreadableField) {
  if (geteuid() == 0) {
    GTEST_SKIP() << "Running as root: permission bits on profile_0's field file would not "
                    "actually deny the read, so this fixture can't exercise the scenario.";
  }

  ScopedFakeAmppDevice fake;
  chmod(fake.profile_field(0, "ppt0_limit").c_str(), 0);

  // profile_0 is not in writable_profile_mask (0x20 == only slot 5), so the
  // is_configured probe must never run for it -- its field being unreadable
  // must not change is_configured away from true.
  uint32_t num_profiles = 2;
  rsmi_ampp_profile_t profiles[2];
  ASSERT_EQ(rsmi_dev_ampp_profiles_get(fake.dv_ind(), nullptr, &num_profiles, profiles),
            RSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_profiles, 2u);

  auto profile_0 = std::find_if(std::begin(profiles), std::end(profiles),
                                [](const rsmi_ampp_profile_t& p) { return p.index == 0; });
  ASSERT_NE(profile_0, std::end(profiles));
  EXPECT_TRUE(profile_0->is_configured);
}

TEST(GpuUnit, AmppFakeTreeNameFileWhitespaceIsStripped) {
  ScopedFakeAmppDevice fake;
  WriteFile(fake.profile_field(0, "name"), " \t\f\vDefault\v\f\t \r\n");

  uint32_t num_profiles = 2;
  rsmi_ampp_profile_t profiles[2];
  ASSERT_EQ(rsmi_dev_ampp_profiles_get(fake.dv_ind(), nullptr, &num_profiles, profiles),
            RSMI_STATUS_SUCCESS);
  EXPECT_STREQ(profiles[0].name, "Default");
}
