// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free regression guard: a writable custom slot's field *files*
// always exist once its profile_N/ directory is published, regardless of
// whether a recipe has ever actually been committed to it -- so
// rsmi_dev_ampp_fields_get()/_profiles_get() must not infer "configured"
// from file presence alone, and must not gate field readability on
// app_modes/active_profile either (confirmed against real hardware: a
// committed slot's fields stay readable after switching away from it). A
// genuine -EIO from an uncommitted slot can't be simulated with a regular
// file in a fake tree -- that specific errno branch is covered directly,
// without any filesystem I/O, by amd::smi::is_ampp_uncommitted_slot_errno()
// (see rocm_smi_ampp.h). This file locks in the two structurally simulable
// cases -- a slot with real, readable field content, and a slot with zero
// field files (the pre-existing "never configured" case) -- plus a third
// guard: an errno other than EIO (simulated here with chmod 0 -> EACCES)
// must propagate as a real failure, not be swallowed as "never committed."
// All three are independent of active_profile. See
// ampp_node_scoped_field_faketree_test.cc for the fake-Device-tree
// technique this mirrors.
#include <gtest/gtest.h>
#include <unistd.h>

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

// Builds a fake app_modes/ tree with a writable custom slot (profile_5) and
// appends a Device pointed at it to the live amd::smi::RocmSMI::devices()
// vector for the lifetime of the test. No active_profile file is created
// unless the caller writes one itself -- deliberately, to prove the field
// read path does not depend on it.
class ScopedFakeAmppDevice {
 public:
  ScopedFakeAmppDevice() {
    root_ = fs::temp_directory_path() / fs::path("amdsmi_ampp_uncommitted_slot_faketree_" +
                                                 std::to_string(reinterpret_cast<uintptr_t>(this)));

    WriteFile(root_ / "device" / "xgmi_physical_id", "0");
    WriteFile(root_ / "device" / "app_modes" / "config" / "writable_profile_mask", "0x20");
    fs::create_directories(root_ / "device" / "app_modes" / "profile_5");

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
  fs::path profile_5_dir() const { return root_ / "device" / "app_modes" / "profile_5"; }

 private:
  fs::path root_;
  uint32_t dv_ind_;
};

}  // namespace

TEST(GpuUnit, AmppFakeTreeCommittedWritableSlotReadsFieldsWithNoActiveProfileFile) {
  ScopedFakeAmppDevice fake;
  WriteFile(fake.profile_5_dir() / "ppt0_limit", "1800 W");
  // Deliberately no app_modes/active_profile file at all -- the read path
  // must not need it.

  uint32_t num_fields = 0;
  ASSERT_EQ(rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_5", &num_fields, nullptr),
            RSMI_STATUS_SUCCESS);
  ASSERT_EQ(num_fields, 1u);

  rsmi_ampp_field_t field{};
  ASSERT_EQ(rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_5", &num_fields, &field),
            RSMI_STATUS_SUCCESS);
  EXPECT_STREQ(field.name, "ppt0_limit");
  EXPECT_EQ(field.value, 1800);
}

TEST(GpuUnit, AmppFakeTreeNeverConfiguredWritableSlotReturnsNoData) {
  ScopedFakeAmppDevice fake;
  // profile_5/ has no field files at all (only its directory exists) --
  // the pre-existing "never configured" case, unrelated to active_profile.

  uint32_t num_fields = 5;
  rsmi_ampp_field_t fields[5];
  EXPECT_EQ(rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_5", &num_fields, fields),
            RSMI_STATUS_NO_DATA);
  EXPECT_EQ(num_fields, 0u);
}

TEST(GpuUnit, AmppFakeTreeUnreadableFieldOnWritableSlotIsAHardFailureNotUncommitted) {
  if (geteuid() == 0) {
    GTEST_SKIP() << "chmod 0 has no effect on file permissions for root";
  }
  ScopedFakeAmppDevice fake;
  WriteFile(fake.profile_5_dir() / "ppt0_limit", "1800 W");
  chmod((fake.profile_5_dir() / "ppt0_limit").c_str(), 0);

  // EACCES is not EIO -- is_ampp_uncommitted_slot_errno() must not treat it
  // as "never committed," so probe_slot_configured() must propagate the
  // real failure instead of silently reporting NO_DATA.
  uint32_t num_fields = 1;
  rsmi_ampp_field_t field{};
  EXPECT_EQ(rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_5", &num_fields, &field),
            RSMI_STATUS_PERMISSION);
}
