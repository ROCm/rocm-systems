// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free, end-to-end regression guard for AMPP readable-profile-name
// resolution (rocm_smi_ampp.cc): unlike ampp_profile_display_name_test.cc
// (which exercises the pure name-resolution helper directly), these tests
// fabricate a real app_modes/ tree -- including profile_N/name files -- and
// drive it through the public rsmi_dev_ampp_* entry points, mirroring the
// ScopedFakeAmppDevice approach in ampp_node_scoped_field_faketree_test.cc.
//
// This is the only coverage for: profile_N/name actually being read off
// disk, display names surfacing through rsmi_dev_ampp_profiles_get(),
// resolve_ampp_profile_dir() accepting a readable name (and still accepting
// the profile_N directory name) for activate/fields, duplicate/missing
// names falling back to the directory name end-to-end, and "name" being
// excluded from both field enumeration and the configured/unconfigured
// determination.
#include <gtest/gtest.h>

#include <cstdio>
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

std::string ReadFile(const fs::path& path) {
  std::ifstream ifs(path);
  std::string line;
  std::getline(ifs, line);
  return line;
}

// Builds an app_modes/ tree mirroring the mock-sysfs fixture used for manual
// repro of this defect:
//   profile_0/name = "Default"               (unique)
//   profile_1/name = profile_2/name = "Custom_1" (duplicate -> fallback)
//   profile_3/ has no "name" file             (missing -> fallback)
// and appends a Device pointed at it to the live devices() vector, same
// lifetime discipline as ScopedFakeAmppDevice in
// ampp_node_scoped_field_faketree_test.cc.
class ScopedFakeAmppNameTree {
 public:
  ScopedFakeAmppNameTree() {
    root_ = fs::temp_directory_path() / fs::path("amdsmi_ampp_name_faketree_" +
                                                 std::to_string(reinterpret_cast<uintptr_t>(this)));
    const fs::path app_modes = root_ / "device" / "app_modes";

    WriteFile(app_modes / "active_profile", "0");
    WriteFile(app_modes / "config" / "writable_profile_mask", "0xe");
    WriteFile(app_modes / "config" / "profile", "");
    WriteFile(app_modes / "config" / "commit", "");

    WriteFile(app_modes / "profile_0" / "name", "Default");
    WriteFile(app_modes / "profile_0" / "gfxclk", "1000 MHz");

    WriteFile(app_modes / "profile_1" / "name", "Custom_1");
    WriteFile(app_modes / "profile_1" / "gfxclk", "1200 MHz");

    WriteFile(app_modes / "profile_2" / "name", "Custom_1");
    WriteFile(app_modes / "profile_2" / "gfxclk", "900 MHz");

    // profile_3 has no "name" file at all, but is otherwise configured.
    WriteFile(app_modes / "profile_3" / "gfxclk", "1100 MHz");

    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices.push_back(std::make_shared<amd::smi::Device>(root_.string(), nullptr));
    dv_ind_ = static_cast<uint32_t>(devices.size() - 1);
  }

  ~ScopedFakeAmppNameTree() {
    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices.pop_back();
    std::error_code ec;
    fs::remove_all(root_, ec);
  }

  uint32_t dv_ind() const { return dv_ind_; }

  std::string ReadActiveProfile() const {
    return ReadFile(root_ / "device" / "app_modes" / "active_profile");
  }

 private:
  fs::path root_;
  uint32_t dv_ind_;
};

std::vector<rsmi_ampp_profile_t> GetProfiles(uint32_t dv_ind) {
  uint32_t num_profiles = 0;
  if (rsmi_dev_ampp_profiles_get(dv_ind, nullptr, &num_profiles, nullptr) != RSMI_STATUS_SUCCESS) {
    return {};
  }
  std::vector<rsmi_ampp_profile_t> profiles(num_profiles);
  if (rsmi_dev_ampp_profiles_get(dv_ind, nullptr, &num_profiles, profiles.data()) !=
      RSMI_STATUS_SUCCESS) {
    return {};
  }
  return profiles;
}

const rsmi_ampp_profile_t* FindByIndex(const std::vector<rsmi_ampp_profile_t>& profiles,
                                       uint32_t index) {
  for (const auto& p : profiles) {
    if (p.index == index) return &p;
  }
  return nullptr;
}

}  // namespace

TEST(GpuUnit, AmppFakeTreeUniqueRawNameIsDisplayed) {
  ScopedFakeAmppNameTree fake;
  std::vector<rsmi_ampp_profile_t> profiles = GetProfiles(fake.dv_ind());
  const rsmi_ampp_profile_t* p0 = FindByIndex(profiles, 0);
  ASSERT_NE(p0, nullptr);
  EXPECT_STREQ(p0->name, "Default");
}

TEST(GpuUnit, AmppFakeTreeDuplicateRawNamesFallBackToDirectoryNames) {
  ScopedFakeAmppNameTree fake;
  std::vector<rsmi_ampp_profile_t> profiles = GetProfiles(fake.dv_ind());
  const rsmi_ampp_profile_t* p1 = FindByIndex(profiles, 1);
  const rsmi_ampp_profile_t* p2 = FindByIndex(profiles, 2);
  ASSERT_NE(p1, nullptr);
  ASSERT_NE(p2, nullptr);
  EXPECT_STREQ(p1->name, "profile_1");
  EXPECT_STREQ(p2->name, "profile_2");
}

TEST(GpuUnit, AmppFakeTreeMissingRawNameFallsBackToDirectoryName) {
  ScopedFakeAmppNameTree fake;
  std::vector<rsmi_ampp_profile_t> profiles = GetProfiles(fake.dv_ind());
  const rsmi_ampp_profile_t* p3 = FindByIndex(profiles, 3);
  ASSERT_NE(p3, nullptr);
  EXPECT_STREQ(p3->name, "profile_3");
}

TEST(GpuUnit, AmppFakeTreeNameFileExcludedFromConfiguredDetermination) {
  // profile_0 has both "name" and "gfxclk" -- it is configured because of
  // gfxclk, not merely because "name" exists.
  ScopedFakeAmppNameTree fake;
  std::vector<rsmi_ampp_profile_t> profiles = GetProfiles(fake.dv_ind());
  const rsmi_ampp_profile_t* p0 = FindByIndex(profiles, 0);
  ASSERT_NE(p0, nullptr);
  EXPECT_TRUE(p0->is_configured);
}

TEST(GpuUnit, AmppFakeTreeNameFileExcludedFromFieldEnumeration) {
  ScopedFakeAmppNameTree fake;
  uint32_t num_fields = 0;
  ASSERT_EQ(rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_0", &num_fields, nullptr),
            RSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_fields, 1u);

  std::vector<rsmi_ampp_field_t> fields(num_fields);
  ASSERT_EQ(rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_0", &num_fields, fields.data()),
            RSMI_STATUS_SUCCESS);
  EXPECT_STREQ(fields[0].name, "gfxclk");
}

TEST(GpuUnit, AmppFakeTreeFieldsGetAcceptsReadableNameAsWellAsDirectoryName) {
  ScopedFakeAmppNameTree fake;
  uint32_t num_fields_by_readable_name = 0;
  ASSERT_EQ(
      rsmi_dev_ampp_fields_get(fake.dv_ind(), "Default", &num_fields_by_readable_name, nullptr),
      RSMI_STATUS_SUCCESS);

  uint32_t num_fields_by_dir_name = 0;
  ASSERT_EQ(rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_0", &num_fields_by_dir_name, nullptr),
            RSMI_STATUS_SUCCESS);

  EXPECT_EQ(num_fields_by_readable_name, num_fields_by_dir_name);
}

TEST(GpuUnit, AmppFakeTreeActivateAcceptsReadableName) {
  ScopedFakeAmppNameTree fake;
  ASSERT_EQ(fake.ReadActiveProfile(), "0");
  EXPECT_EQ(rsmi_dev_ampp_profile_activate(fake.dv_ind(), "Default"), RSMI_STATUS_SUCCESS);
  EXPECT_EQ(fake.ReadActiveProfile(), "0");
}

TEST(GpuUnit, AmppFakeTreeActivateStillAcceptsDirectoryNameFallback) {
  // profile_3's name is missing, so its valid activate/configure argument is
  // its directory name, not a readable name.
  ScopedFakeAmppNameTree fake;
  EXPECT_EQ(rsmi_dev_ampp_profile_activate(fake.dv_ind(), "profile_3"), RSMI_STATUS_SUCCESS);
  EXPECT_EQ(fake.ReadActiveProfile(), "3");
}

TEST(GpuUnit, AmppFakeTreeActivateRejectsAmbiguousDuplicateName) {
  // Neither profile_1 nor profile_2 resolves to the readable name
  // "Custom_1" once it is duplicated -- both fall back to their directory
  // names, so "Custom_1" must not resolve to either slot.
  ScopedFakeAmppNameTree fake;
  EXPECT_EQ(rsmi_dev_ampp_profile_activate(fake.dv_ind(), "Custom_1"), RSMI_STATUS_INVALID_ARGS);
}
