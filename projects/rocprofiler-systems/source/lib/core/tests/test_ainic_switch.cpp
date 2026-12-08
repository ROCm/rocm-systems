// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/config.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <optional>
#include <string_view>

using rocprofsys::config::resolve_ainic_switch;
using ::testing::HasSubstr;
using ::testing::Optional;

namespace
{
// An empty setting is one the user did not set.
constexpr std::optional<bool>             k_switch_unset   = std::nullopt;
constexpr std::optional<bool>             k_switch_on      = true;
constexpr std::optional<bool>             k_switch_off     = false;
constexpr std::optional<std::string_view> k_nic_list_unset = std::nullopt;
}  // namespace

TEST(ainic_switch, nothing_set_leaves_sampling_off)
{
    const auto result = resolve_ainic_switch(k_switch_unset, k_nic_list_unset);

    EXPECT_FALSE(result.enabled);
    EXPECT_FALSE(result.warning.has_value());
}

TEST(ainic_switch, nic_list_turns_sampling_on)
{
    const auto result = resolve_ainic_switch(k_switch_unset, "enp229s0");

    EXPECT_TRUE(result.enabled);
    EXPECT_FALSE(result.warning.has_value());
}

TEST(ainic_switch, nic_list_none_keeps_sampling_off)
{
    const auto result = resolve_ainic_switch(k_switch_unset, "none");

    EXPECT_FALSE(result.enabled);
    EXPECT_FALSE(result.warning.has_value());
}

TEST(ainic_switch, nic_list_off_in_any_case_keeps_sampling_off)
{
    const auto result = resolve_ainic_switch(k_switch_unset, " Off ");

    EXPECT_FALSE(result.enabled);
    EXPECT_FALSE(result.warning.has_value());
}

TEST(ainic_switch, switch_on_samples_every_nic_by_default)
{
    const auto result = resolve_ainic_switch(k_switch_on, k_nic_list_unset);

    EXPECT_TRUE(result.enabled);
    EXPECT_FALSE(result.warning.has_value());
}

TEST(ainic_switch, switch_on_with_nic_list_samples)
{
    const auto result = resolve_ainic_switch(k_switch_on, "enp229s0");

    EXPECT_TRUE(result.enabled);
    EXPECT_FALSE(result.warning.has_value());
}

TEST(ainic_switch, switch_off_overrides_nic_list_with_warning)
{
    const auto result = resolve_ainic_switch(k_switch_off, "enp229s0");

    EXPECT_FALSE(result.enabled);
    EXPECT_THAT(result.warning,
                Optional(HasSubstr("ROCPROFSYS_USE_AINIC=OFF, so "
                                   "ROCPROFSYS_SAMPLING_AINICS=enp229s0 is ignored")));
}

TEST(ainic_switch, switch_off_without_nic_list_gives_no_warning)
{
    const auto result = resolve_ainic_switch(k_switch_off, k_nic_list_unset);

    EXPECT_FALSE(result.enabled);
    EXPECT_FALSE(result.warning.has_value());
}

TEST(ainic_switch, switch_off_with_nic_list_none_gives_no_warning)
{
    const auto result = resolve_ainic_switch(k_switch_off, "none");

    EXPECT_FALSE(result.enabled);
    EXPECT_FALSE(result.warning.has_value());
}

TEST(ainic_switch, switch_on_with_nic_list_none_warns_and_stays_off)
{
    const auto result = resolve_ainic_switch(k_switch_on, "none");

    EXPECT_FALSE(result.enabled);
    EXPECT_THAT(result.warning,
                Optional(HasSubstr("ROCPROFSYS_USE_AINIC=ON, but "
                                   "ROCPROFSYS_SAMPLING_AINICS=none selects no AI NIC")));
}
