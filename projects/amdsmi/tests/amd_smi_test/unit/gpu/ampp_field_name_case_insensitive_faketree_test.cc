// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware-free tests for case-insensitive AMPP field-name
// matching in rsmi_dev_ampp_profile_configure() (rocm_smi_ampp.cc): real
// driver field names are a fixed, lowercase string per generation (e.g.
// "ppt0_limit"), but amd-smi's own human-readable renderer displays them
// uppercased (AMDSMILogger._capitalize_keys()), which does not reflect
// what the driver actually calls them on disk -- so a caller typing the
// displayed casing back in must still resolve correctly, and must still
// write through the canonical (real) file name, not whatever case they
// typed. Mirrors the ScopedFakeAmppDevice approach in
// ampp_node_scoped_field_faketree_test.cc.
#include <gtest/gtest.h>

#include <clocale>
#include <cstdlib>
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

constexpr auto kRequireLocaleTestsEnv = "AMDSMI_REQUIRE_LOCALE_TESTS";

// Switches LC_CTYPE for the scope of one test. Skips are the caller's job: the
// locale is only installed where it was generated (e.g. localedef).
class ScopedCtypeLocale {
 public:
  explicit ScopedCtypeLocale(const char* name) {
    const char* previous = std::setlocale(LC_CTYPE, nullptr);
    previous_ = (previous != nullptr) ? previous : "C";
    is_active_ = (std::setlocale(LC_CTYPE, name) != nullptr);
  }
  ~ScopedCtypeLocale() { std::setlocale(LC_CTYPE, previous_.c_str()); }
  ScopedCtypeLocale(const ScopedCtypeLocale&) = delete;
  ScopedCtypeLocale& operator=(const ScopedCtypeLocale&) = delete;
  bool is_active() const { return is_active_; }

 private:
  std::string previous_;
  bool is_active_ = false;
};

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

// profile_1 is the one writable custom slot (bit 1 of the mask below), with
// one node-scoped field ("node_power_limit") and one ordinary field
// ("ppt0_limit") staged under config/, both in the real driver's lowercase.
class ScopedFakeAmppCaseDevice {
 public:
  explicit ScopedFakeAmppCaseDevice(uint16_t xgmi_physical_id) {
    root_ = fs::temp_directory_path() / fs::path("amdsmi_ampp_case_faketree_" +
                                                 std::to_string(reinterpret_cast<uintptr_t>(this)));
    const fs::path app_modes = root_ / "device" / "app_modes";

    WriteFile(root_ / "device" / "xgmi_physical_id", std::to_string(xgmi_physical_id));

    WriteFile(app_modes / "config" / "writable_profile_mask", "0x2");
    WriteFile(app_modes / "config" / "profile", "");
    WriteFile(app_modes / "config" / "commit", "");
    WriteFile(app_modes / "config" / "ppt0_limit", "");
    WriteFile(app_modes / "config" / "node_power_limit", "");

    WriteFile(app_modes / "profile_1" / "ppt0_limit", "200 W");
    WriteFile(app_modes / "profile_1" / "node_power_limit", "100 W");

    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices.push_back(std::make_shared<amd::smi::Device>(root_.string(), nullptr));
    dv_ind_ = static_cast<uint32_t>(devices.size() - 1);
  }

  ~ScopedFakeAmppCaseDevice() {
    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices.pop_back();
    std::error_code ec;
    fs::remove_all(root_, ec);
  }

  uint32_t dv_ind() const { return dv_ind_; }

  std::string ReadStagedField(const std::string& canonical_name) const {
    return ReadFile(root_ / "device" / "app_modes" / "config" / canonical_name);
  }

  void AddStageableField(const std::string& name) const {
    WriteFile(root_ / "device" / "app_modes" / "config" / name, "");
  }

  bool StagedFieldWithNameExists(const std::string& name) const {
    std::error_code ec;
    return fs::exists(root_ / "device" / "app_modes" / "config" / name, ec);
  }

 private:
  fs::path root_;
  uint32_t dv_ind_;
};

rsmi_ampp_field_t MakeField(const char* name, int64_t value) {
  rsmi_ampp_field_t field{};
  std::snprintf(field.name, sizeof(field.name), "%s", name);
  field.value = value;
  return field;
}

}  // namespace

TEST(GpuUnit, AmppCaseInsensitiveUppercaseFieldNameResolvesAndWritesCanonicalPath) {
  ScopedFakeAmppCaseDevice fake(/*xgmi_physical_id=*/0);
  rsmi_ampp_field_t field = MakeField("PPT0_LIMIT", 2000);

  EXPECT_EQ(rsmi_dev_ampp_profile_configure(fake.dv_ind(), "profile_1", &field, 1),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(fake.ReadStagedField("ppt0_limit"), "2000");
  EXPECT_FALSE(fake.StagedFieldWithNameExists("PPT0_LIMIT"));
}

TEST(GpuUnit, AmppCaseInsensitiveMixedCaseFieldNameResolves) {
  ScopedFakeAmppCaseDevice fake(/*xgmi_physical_id=*/0);
  rsmi_ampp_field_t field = MakeField("Ppt0_Limit", 2100);

  EXPECT_EQ(rsmi_dev_ampp_profile_configure(fake.dv_ind(), "profile_1", &field, 1),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(fake.ReadStagedField("ppt0_limit"), "2100");
}

TEST(GpuUnit, AmppCaseInsensitiveUnknownFieldNameStillRejected) {
  ScopedFakeAmppCaseDevice fake(/*xgmi_physical_id=*/0);
  rsmi_ampp_field_t field = MakeField("TOTALLY_BOGUS_FIELD", 1);

  EXPECT_EQ(rsmi_dev_ampp_profile_configure(fake.dv_ind(), "profile_1", &field, 1),
            RSMI_STATUS_INVALID_ARGS);
}

TEST(GpuUnit, AmppCaseInsensitiveControlFileNameStillRejectedRegardlessOfCase) {
  ScopedFakeAmppCaseDevice fake(/*xgmi_physical_id=*/0);
  rsmi_ampp_field_t field = MakeField("WRITABLE_PROFILE_MASK", 1);

  EXPECT_EQ(rsmi_dev_ampp_profile_configure(fake.dv_ind(), "profile_1", &field, 1),
            RSMI_STATUS_INVALID_ARGS);
}

// The critical risk a naive case-insensitive match would introduce: the
// primary-GPU gate on a node_-scoped field (see
// ampp_node_scoped_field_faketree_test.cc) must key off the canonical,
// always-lowercase name -- not the caller's input -- or an uppercase-typed
// node_-scoped field would silently bypass it on a non-primary GPU.
TEST(GpuUnit, AmppCaseInsensitiveNodeScopedFieldGateStillAppliesWhenUppercased) {
  ScopedFakeAmppCaseDevice fake(/*xgmi_physical_id=*/3);
  rsmi_ampp_field_t field = MakeField("NODE_POWER_LIMIT", 42);

  EXPECT_EQ(rsmi_dev_ampp_profile_configure(fake.dv_ind(), "profile_1", &field, 1),
            RSMI_STATUS_INVALID_ARGS);
}

TEST(GpuUnit, AmppCaseInsensitiveNodeScopedFieldUppercasedSucceedsOnPrimaryGpu) {
  ScopedFakeAmppCaseDevice fake(/*xgmi_physical_id=*/0);
  rsmi_ampp_field_t field = MakeField("NODE_POWER_LIMIT", 42);

  EXPECT_EQ(rsmi_dev_ampp_profile_configure(fake.dv_ind(), "profile_1", &field, 1),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(fake.ReadStagedField("node_power_limit"), "42");
}

// With both "PPT0_Limit" and "ppt0_limit" staged, an exact-case request must
// not be redirected to the case-variant that happens to sort first.
TEST(GpuUnit, AmppCaseInsensitiveExactCaseMatchWinsOverCaseVariant) {
  ScopedFakeAmppCaseDevice fake(/*xgmi_physical_id=*/0);
  fake.AddStageableField("PPT0_Limit");
  rsmi_ampp_field_t field = MakeField("ppt0_limit", 2000);

  EXPECT_EQ(rsmi_dev_ampp_profile_configure(fake.dv_ind(), "profile_1", &field, 1),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(fake.ReadStagedField("ppt0_limit"), "2000");
  EXPECT_EQ(fake.ReadStagedField("PPT0_Limit"), "");
}

// tolower('I') is 0xFD in tr_TR.ISO-8859-9, so a locale-aware compare would
// reject "PPT0_LIMIT" against "ppt0_limit".
TEST(GpuUnit, AmppCaseInsensitiveMatchIsLocaleIndependent) {
  ScopedCtypeLocale locale("tr_TR.ISO-8859-9");
  if (!locale.is_active()) {
    if (std::getenv(kRequireLocaleTestsEnv) != nullptr) {
      FAIL() << "tr_TR.ISO-8859-9 locale not installed";
    }
    GTEST_SKIP() << "tr_TR.ISO-8859-9 locale not installed";
  }
  ScopedFakeAmppCaseDevice fake(/*xgmi_physical_id=*/0);
  rsmi_ampp_field_t field = MakeField("PPT0_LIMIT", 2000);

  EXPECT_EQ(rsmi_dev_ampp_profile_configure(fake.dv_ind(), "profile_1", &field, 1),
            RSMI_STATUS_SUCCESS);
  EXPECT_EQ(fake.ReadStagedField("ppt0_limit"), "2000");
}
