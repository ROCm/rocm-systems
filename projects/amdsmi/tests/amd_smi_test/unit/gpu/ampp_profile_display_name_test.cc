// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Regression coverage for the AMPP profile display-name resolution logic
// (rocm_smi_ampp.cc): the raw name read from profile_N/name is preferred,
// falling back to the profile_N directory name when the raw name is
// missing or duplicated across profiles. Pure string logic -- no
// sysfs, root, or mock-sysfs overlay required -- mirroring
// ampp_writable_slot_mask_parse_test.cc's coverage of the sibling pure
// helper in the same file.
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "rocm_smi/rocm_smi_ampp.h"

namespace {

using amd::smi::resolve_ampp_profile_display_names;

TEST(GpuUnit, AmppProfileDisplayNameUniqueRawNameIsUsed) {
  std::vector<std::string> dirs{"profile_0"};
  std::vector<std::string> raw_names{"Default"};
  EXPECT_EQ(resolve_ampp_profile_display_names(dirs, raw_names),
            (std::vector<std::string>{"Default"}));
}

TEST(GpuUnit, AmppProfileDisplayNameMissingNameFallsBackToDirectoryName) {
  std::vector<std::string> dirs{"profile_3"};
  std::vector<std::string> raw_names{""};
  EXPECT_EQ(resolve_ampp_profile_display_names(dirs, raw_names),
            (std::vector<std::string>{"profile_3"}));
}

TEST(GpuUnit, AmppProfileDisplayNameDuplicateNamesFallBackToDirectoryNames) {
  // profile_1 and profile_2 both report raw name "Custom_1" -- both must
  // fall back, not just the second one seen.
  std::vector<std::string> dirs{"profile_1", "profile_2"};
  std::vector<std::string> raw_names{"Custom_1", "Custom_1"};
  EXPECT_EQ(resolve_ampp_profile_display_names(dirs, raw_names),
            (std::vector<std::string>{"profile_1", "profile_2"}));
}

TEST(GpuUnit, AmppProfileDisplayNameMixedUniqueMissingAndDuplicateNames) {
  // Mirrors the mock-sysfs fixture used for manual repro: profile_0 has a
  // unique name, profile_1/profile_2 duplicate "Custom_1", profile_3 has no
  // name file, and profile_5 has a unique complex name.
  std::vector<std::string> dirs{"profile_0", "profile_1", "profile_2", "profile_3", "profile_5"};
  std::vector<std::string> raw_names{"Default", "Custom_1", "Custom_1", "",
                                     "max_efficiency__prefill"};
  EXPECT_EQ(resolve_ampp_profile_display_names(dirs, raw_names),
            (std::vector<std::string>{"Default", "profile_1", "profile_2", "profile_3",
                                      "max_efficiency__prefill"}));
}

TEST(GpuUnit, AmppProfileDisplayNameEmptyInputReturnsEmptyOutput) {
  EXPECT_TRUE(resolve_ampp_profile_display_names({}, {}).empty());
}

TEST(GpuUnit, AmppProfileDisplayNameMatchingProfileNPatternIsRejected) {
  // A raw name shaped like "profile_<N>" (e.g. "profile_9") is never usable
  // as a display name, even with no real profile_9 directory in this set --
  // otherwise it could later collide with a real profile_9 slot, or be
  // mistaken for one by resolve_ampp_profile_dir()'s directory-name fast
  // path.
  std::vector<std::string> dirs{"profile_0"};
  std::vector<std::string> raw_names{"profile_9"};
  EXPECT_EQ(resolve_ampp_profile_display_names(dirs, raw_names),
            (std::vector<std::string>{"profile_0"}));
}

TEST(GpuUnit, AmppProfileDisplayNameUnsafeRawNameFallsBackToDirectoryName) {
  // A raw name containing a control character (here, an embedded ESC) is
  // rejected by is_safe_ampp_profile_name() and falls back the same way a
  // missing or duplicate name does -- see ampp_profile_name_safety_test.cc
  // for is_safe_ampp_profile_name()'s own exhaustive coverage.
  std::vector<std::string> dirs{"profile_6"};
  std::vector<std::string> raw_names{std::string("Custom\x1B_2")};
  EXPECT_EQ(resolve_ampp_profile_display_names(dirs, raw_names),
            (std::vector<std::string>{"profile_6"}));
}

TEST(GpuUnit, AmppProfileDisplayNameRawNameCollidingWithAnotherProfilesDirectoryNameFallsBack) {
  // profile_2's raw name is "profile_9" -- unique among raw_names, but
  // it collides with the real profile_9's directory name. profile_9 itself
  // has no name file, so it falls back to its own directory name
  // "profile_9". Without excluding this collision, both profiles would
  // report different display names ("profile_9" via raw name vs.
  // "profile_9" via fallback) that resolve_ampp_profile_dir could not tell
  // apart -- a write targeting "profile_9" must always mean the real
  // profile_9, never profile_2.
  std::vector<std::string> dirs{"profile_2", "profile_9"};
  std::vector<std::string> raw_names{"profile_9", ""};
  EXPECT_EQ(resolve_ampp_profile_display_names(dirs, raw_names),
            (std::vector<std::string>{"profile_2", "profile_9"}));
}

}  // namespace
