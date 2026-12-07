// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/common_utils.hpp"

#include <gtest/gtest.h>

#include <map>
#include <string>

using rocprofsys::common_utils::collect_resolved_settings;
using settings_t = std::map<std::string, std::string>;

TEST(collect_resolved_settings, keeps_a_setting_the_launcher_wrote)
{
    auto const settings =
        collect_resolved_settings({ "ROCPROFSYS_TRACE=true" }, { "ROCPROFSYS_TRACE" });

    EXPECT_EQ(settings, (settings_t{ { "ROCPROFSYS_TRACE", "true" } }));
}

TEST(collect_resolved_settings, omits_a_setting_the_launcher_did_not_write)
{
    auto const settings = collect_resolved_settings(
        { "ROCPROFSYS_TRACE=true", "ROCPROFSYS_PROFILE=true" }, { "ROCPROFSYS_TRACE" });

    EXPECT_EQ(settings, (settings_t{ { "ROCPROFSYS_TRACE", "true" } }));
}

TEST(collect_resolved_settings, omits_a_written_variable_outside_the_rocprofsys_namespace)
{
    auto const settings =
        collect_resolved_settings({ "ROCPROFSYS_TRACE=true", "LD_PRELOAD=libdl.so" },
                                  { "ROCPROFSYS_TRACE", "LD_PRELOAD" });

    EXPECT_EQ(settings, (settings_t{ { "ROCPROFSYS_TRACE", "true" } }));
}
