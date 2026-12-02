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

TEST(GpuUnit, AmppProfileNameSafetyValidTwoByteUtf8IsSafe) {
  EXPECT_TRUE(is_safe_ampp_profile_name("abc\xC3\xA9", kMaxBytes));  // "abcé"
}

TEST(GpuUnit, AmppProfileNameSafetyValidThreeByteUtf8IsSafe) {
  EXPECT_TRUE(is_safe_ampp_profile_name("\xE4\xB8\xAD", kMaxBytes));  // "中"
}

TEST(GpuUnit, AmppProfileNameSafetyValidFourByteUtf8IsSafe) {
  EXPECT_TRUE(is_safe_ampp_profile_name("\xF0\x9F\x98\x80", kMaxBytes));  // U+1F600
}

TEST(GpuUnit, AmppProfileNameSafetyOverlongTwoByteIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name("\xC0\x80", kMaxBytes));  // overlong NUL
}

TEST(GpuUnit, AmppProfileNameSafetyOverlongThreeByteIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name("\xE0\x80\x80", kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetySurrogateHalfIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name("\xED\xA0\x80", kMaxBytes));  // U+D800
}

TEST(GpuUnit, AmppProfileNameSafetyBeyondMaxCodepointIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name("\xF5\x80\x80\x80", kMaxBytes));
}

TEST(GpuUnit, AmppProfileNameSafetyTruncatedMultibyteSequenceIsUnsafe) {
  EXPECT_FALSE(is_safe_ampp_profile_name("ab\xC3", kMaxBytes));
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
