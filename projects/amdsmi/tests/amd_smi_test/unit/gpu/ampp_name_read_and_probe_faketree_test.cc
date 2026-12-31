// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/**
 * Hardware-free tests for AMPP behavior the other fake-tree tests leave
 * unpinned: a failing profile_N/name read degrades only that slot, the
 * is_configured probe skips node_ fields on a non-primary GPU, and a failing
 * field in one profile does not block another. A symlink to /proc/self/mem
 * injects EIO: open() succeeds and read() fails for any user, root included.
 */
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_main.h"

namespace fs = std::filesystem;

namespace {

constexpr auto kPrimaryXgmiPhysicalId = uint16_t{0};
constexpr auto kNonPrimaryXgmiPhysicalId = uint16_t{3};

// writable_profile_mask values, one bit per writable slot index.
constexpr auto kMaskSlot1 = "0x2";
constexpr auto kMaskSlots1And2 = "0x6";
constexpr auto kMaskSlot3 = "0x8";

constexpr auto kNameFile = "name";
constexpr auto kGfxclkField = "gfxclk";
constexpr auto kPpt0LimitField = "ppt0_limit";
constexpr auto kNodePowerLimitField = "node_power_limit";

constexpr auto kEioSource = "/proc/self/mem";
/** open() fails with EACCES for a non-root user and read() with EINVAL for root, never EIO. */
constexpr auto kNonEioFailureSource = "/proc/self/clear_refs";

auto write_file(const fs::path& path, const std::string& contents) -> void {
  fs::create_directories(path.parent_path());
  auto ofs = std::ofstream{path};
  ofs << contents;
}

auto write_failing_file(const fs::path& path, const char* source) -> void {
  fs::create_directories(path.parent_path());
  fs::create_symlink(source, path);
}

auto profile_dir_name(uint32_t index) -> std::string {
  return ("profile_" + std::to_string(index));
}

class ScopedFakeAmppDevice_t {
 public:
  ScopedFakeAmppDevice_t(uint16_t xgmi_physical_id, const std::string& writable_mask) {
    m_root =
        fs::temp_directory_path() /
        fs::path("amdsmi_ampp_probe_faketree_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
    write_file(m_root / "device" / "xgmi_physical_id", std::to_string(xgmi_physical_id));
    write_file(app_modes() / "active_profile", "0");
    write_file(app_modes() / "config" / "writable_profile_mask", writable_mask);

    auto& devices = amd::smi::RocmSMI::getInstance().devices();
    devices.push_back(std::make_shared<amd::smi::Device>(m_root.string(), nullptr));
    m_dv_ind = static_cast<uint32_t>(devices.size() - 1);
  }

  ~ScopedFakeAmppDevice_t() {
    amd::smi::RocmSMI::getInstance().devices().pop_back();
    auto ec = std::error_code{};
    fs::remove_all(m_root, ec);
  }

  ScopedFakeAmppDevice_t(const ScopedFakeAmppDevice_t&) = delete;
  auto operator=(const ScopedFakeAmppDevice_t&) -> ScopedFakeAmppDevice_t& = delete;

  auto dv_ind() const -> uint32_t { return m_dv_ind; }
  auto app_modes() const -> fs::path { return (m_root / "device" / "app_modes"); }
  auto profile_path(uint32_t index, const std::string& file) const -> fs::path {
    return (app_modes() / profile_dir_name(index) / file);
  }

  auto read_active_profile() const -> std::string {
    auto ifs = std::ifstream{app_modes() / "active_profile"};
    auto line = std::string{};
    std::getline(ifs, line);
    return line;
  }

 private:
  fs::path m_root;
  uint32_t m_dv_ind = 0;
};

auto get_profiles(uint32_t dv_ind, rsmi_status_t* status) -> std::vector<rsmi_ampp_profile_t> {
  auto count = uint32_t{0};
  *status = rsmi_dev_ampp_profiles_get(dv_ind, nullptr, &count, nullptr);
  if (*status != RSMI_STATUS_SUCCESS) {
    return {};
  }
  auto profiles = std::vector<rsmi_ampp_profile_t>(count);
  *status = rsmi_dev_ampp_profiles_get(dv_ind, nullptr, &count, profiles.data());
  return profiles;
}

}  // namespace

TEST(GpuUnit, AmppFakeTreeFailingNameReadDegradesOnlyThatSlot) {
  constexpr auto kExpectedProfiles = size_t{3};
  auto fake = ScopedFakeAmppDevice_t{kPrimaryXgmiPhysicalId, kMaskSlots1And2};
  write_file(fake.profile_path(0, kNameFile), "Default");
  write_file(fake.profile_path(0, kGfxclkField), "1000 MHz");
  write_failing_file(fake.profile_path(1, kNameFile), kEioSource);
  write_file(fake.profile_path(1, kGfxclkField), "1200 MHz");
  fs::create_directories(fake.profile_path(2, kNameFile));  // read() fails with EISDIR
  write_file(fake.profile_path(2, kGfxclkField), "900 MHz");

  auto status = rsmi_status_t{RSMI_STATUS_UNKNOWN_ERROR};
  const auto profiles = get_profiles(fake.dv_ind(), &status);

  ASSERT_EQ(status, RSMI_STATUS_SUCCESS);
  ASSERT_EQ(profiles.size(), kExpectedProfiles);
  EXPECT_STREQ(profiles[0].name, "Default");
  EXPECT_STREQ(profiles[1].name, "profile_1");
  EXPECT_STREQ(profiles[2].name, "profile_2");
  EXPECT_EQ(rsmi_dev_ampp_profile_activate(fake.dv_ind(), "Default"), RSMI_STATUS_SUCCESS);
}

/**
 * The probe reads the first sorted field. node_power_limit sorts before
 * ppt0_limit but is hidden on a non-primary GPU, so the probe must skip it.
 */
TEST(GpuUnit, AmppFakeTreeEioOnNodeScopedFieldDoesNotUnconfigureNonPrimarySlot) {
  auto fake = ScopedFakeAmppDevice_t{kNonPrimaryXgmiPhysicalId, kMaskSlot1};
  write_failing_file(fake.profile_path(1, kNodePowerLimitField), kEioSource);
  write_file(fake.profile_path(1, kPpt0LimitField), "200 W");

  auto status = rsmi_status_t{RSMI_STATUS_UNKNOWN_ERROR};
  const auto profiles = get_profiles(fake.dv_ind(), &status);
  auto num_fields = uint32_t{0};
  const auto fields_status =
      rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_1", &num_fields, nullptr);

  ASSERT_EQ(status, RSMI_STATUS_SUCCESS);
  ASSERT_EQ(profiles.size(), size_t{1});
  EXPECT_TRUE(profiles[0].is_configured);
  EXPECT_EQ(fields_status, RSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_fields, 1u);
}

TEST(GpuUnit, AmppFakeTreeEioFieldOnWritableSlotMakesFieldsGetReturnNoData) {
  auto fake = ScopedFakeAmppDevice_t{kPrimaryXgmiPhysicalId, kMaskSlot1};
  write_failing_file(fake.profile_path(1, kGfxclkField), kEioSource);

  auto num_fields = uint32_t{7};
  const auto status = rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_1", &num_fields, nullptr);

  EXPECT_EQ(status, RSMI_STATUS_NO_DATA);
  EXPECT_EQ(num_fields, 0u);
}

TEST(GpuUnit, AmppFakeTreeNonEioReadFailureFailsProfilesGetInsteadOfReportingUnconfigured) {
  auto fake = ScopedFakeAmppDevice_t{kPrimaryXgmiPhysicalId, kMaskSlot1};
  write_failing_file(fake.profile_path(1, kPpt0LimitField), kNonEioFailureSource);

  auto status = rsmi_status_t{RSMI_STATUS_SUCCESS};
  get_profiles(fake.dv_ind(), &status);

  EXPECT_NE(status, RSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, AmppFakeTreeEioFieldOnNonWritableProfileStaysConfigured) {
  auto fake = ScopedFakeAmppDevice_t{kPrimaryXgmiPhysicalId, kMaskSlot1};
  write_failing_file(fake.profile_path(0, kGfxclkField), kEioSource);

  auto status = rsmi_status_t{RSMI_STATUS_UNKNOWN_ERROR};
  const auto profiles = get_profiles(fake.dv_ind(), &status);

  ASSERT_EQ(status, RSMI_STATUS_SUCCESS);
  ASSERT_EQ(profiles.size(), size_t{1});
  EXPECT_TRUE(profiles[0].is_configured);
}

TEST(GpuUnit, AmppFakeTreeNonEioFieldFailureInOtherProfileDoesNotBlockActivate) {
  auto fake = ScopedFakeAmppDevice_t{kPrimaryXgmiPhysicalId, kMaskSlot1};
  write_file(fake.profile_path(0, kNameFile), "Default");
  write_file(fake.profile_path(0, kGfxclkField), "1000 MHz");
  write_failing_file(fake.profile_path(1, kPpt0LimitField), kNonEioFailureSource);

  EXPECT_EQ(rsmi_dev_ampp_profile_activate(fake.dv_ind(), "Default"), RSMI_STATUS_SUCCESS);
}

TEST(GpuUnit, AmppFakeTreeNonWritableProfileWithNoFieldsIsInvalidArgs) {
  auto fake = ScopedFakeAmppDevice_t{kPrimaryXgmiPhysicalId, kMaskSlot1};
  fs::create_directories(fake.app_modes() / profile_dir_name(0));

  auto num_fields = uint32_t{0};
  const auto status = rsmi_dev_ampp_fields_get(fake.dv_ind(), "profile_0", &num_fields, nullptr);

  EXPECT_EQ(status, RSMI_STATUS_INVALID_ARGS);
}

TEST(GpuUnit, AmppFakeTreeProfileNameWithNoDirectoryIsInvalidArgs) {
  auto fake = ScopedFakeAmppDevice_t{kPrimaryXgmiPhysicalId, kMaskSlot1};
  write_file(fake.profile_path(0, kGfxclkField), "1000 MHz");

  EXPECT_EQ(rsmi_dev_ampp_profile_activate(fake.dv_ind(), "profile_99"), RSMI_STATUS_INVALID_ARGS);
  EXPECT_EQ(fake.read_active_profile(), "0");
}

/**
 * Slot 3 is neither the current active_profile ("0") nor reachable through the
 * literal profile_<N> shortcut, so only a correct name match yields "3".
 */
TEST(GpuUnit, AmppFakeTreeActivateByReadableNameWritesThatSlotsIndex) {
  auto fake = ScopedFakeAmppDevice_t{kPrimaryXgmiPhysicalId, kMaskSlot3};
  write_file(fake.profile_path(0, kGfxclkField), "1000 MHz");
  write_file(fake.profile_path(3, kNameFile), "Eco");
  write_file(fake.profile_path(3, kGfxclkField), "800 MHz");
  ASSERT_EQ(fake.read_active_profile(), "0");

  const auto status = rsmi_dev_ampp_profile_activate(fake.dv_ind(), "Eco");

  EXPECT_EQ(status, RSMI_STATUS_SUCCESS);
  EXPECT_EQ(fake.read_active_profile(), "3");
}

/**
 * parse_profile_index() accepts leading zeros, so profile_7 must reach a driver
 * directory named profile_007 the same way profile_007 does.
 */
TEST(GpuUnit, AmppFakeTreeNumericProfileNameResolvesZeroPaddedDirectory) {
  constexpr auto kPaddedDirName = "profile_007";
  constexpr auto kNumericName = "profile_7";
  auto fake = ScopedFakeAmppDevice_t{kPrimaryXgmiPhysicalId, kMaskSlot1};
  write_file(fake.app_modes() / kPaddedDirName / kGfxclkField, "1000 MHz");

  auto num_fields = uint32_t{0};
  const auto status = rsmi_dev_ampp_fields_get(fake.dv_ind(), kNumericName, &num_fields, nullptr);

  EXPECT_EQ(status, RSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_fields, 1u);
}
