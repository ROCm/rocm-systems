// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Regression coverage for amd::smi::is_safe_ampp_profile_name(), which
// decides whether a driver-provided raw profile name is safe to surface
// verbatim as a display name, or whether resolve_ampp_profile_display_
// names() must fall back to the profile_N directory name instead. Pure
// logic -- no filesystem I/O -- so it can be unit-tested directly with
// adversarial input.
#include <gtest/gtest.h>

#include <string>

#include "rocm_smi/rocm_smi_ampp.h"

namespace {

using amd::smi::is_safe_ampp_profile_name;

constexpr size_t kMaxBytes = 16;

TEST(GpuUnit, AmppProfileNameSafetyPlainAsciiIsSafe) {
  EXPECT_TRUE(is_safe_ampp_profile_name("Custom_1", kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyEmptyIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name("", kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyDashIsSafe) {
  EXPECT_TRUE(is_safe_ampp_profile_name("max-efficiency", kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyDigitsOnlyIsSafe) {
  EXPECT_TRUE(is_safe_ampp_profile_name("12345", kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyEmbeddedSpaceIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name("Balanced Mode", kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyEmbeddedPunctuationIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name("Custom.1", kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyMultibyteUtf8IsUnsafe) {
  // Allowlist-only: non-ASCII is rejected outright, regardless of whether
  // it would decode as well-formed UTF-8.
  EXPECT_FALSE(is_safe_ampp_profile_name("abc\xC3\xA9", kMaxBytes));  // "abcé"
}

TEST(GpuUnit, AmppProfileNameSafetyStrayContinuationByteIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name("\x80", kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyEmbeddedEscIsUnsafe) {
  // Adjacent string literals ("ab\x1B" "cd") terminate the hex escape --
  // "ab\x1Bcd" would instead parse as the single out-of-range escape \x1Bcd.
  EXPECT_FALSE(is_safe_ampp_profile_name(std::string("ab\x1B"
                                                     "cd"),
                                         kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyEmbeddedVerticalTabIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name(std::string("ab\x0B"
                                                     "cd"),
                                         kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyEmbeddedFormFeedIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name(std::string("ab\x0C"
                                                     "cd"),
                                         kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyEmbeddedDelIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name(std::string("ab\x7F"
                                                     "cd"),
                                         kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyEmbeddedTabIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name(std::string("ab\tcd"), kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyExactlyAtBoundaryIsSafe) {
  // kMaxBytes - 1 bytes, leaving room for the NUL terminator.
  EXPECT_TRUE(is_safe_ampp_profile_name(std::string(kMaxBytes - 1, 'a'), kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyAtMaxBytesIsUnsafe) {
  // No room left for a NUL terminator in a char[kMaxBytes] buffer.
  EXPECT_FALSE(is_safe_ampp_profile_name(std::string(kMaxBytes, 'a'), kMaxBytes));
}

}  // namespace
