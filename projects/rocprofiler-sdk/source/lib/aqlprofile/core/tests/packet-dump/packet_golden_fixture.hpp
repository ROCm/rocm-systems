// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <string>

namespace aqlprofile
{
namespace packet_dump
{
class aqlprofile_packet_golden_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Installed tests run without the build tree: the fixtures are installed next to the
        // test binary, and the dumps go to a temporary directory.
        const char* fixture_root_path = std::getenv(fixture_root_path_env);
        fixture_root_path_ =
            fixture_root_path != nullptr
                ? std::filesystem::path{fixture_root_path}
                : std::filesystem::read_symlink("/proc/self/exe").parent_path() / "fixtures";
        ASSERT_TRUE(std::filesystem::is_directory(fixture_root_path_)) << fixture_root_path_;

        const char* packet_dump_path = std::getenv(packet_dump_path_env);
        packet_dump_path_ = packet_dump_path != nullptr ? std::filesystem::path{packet_dump_path}
                                                        : std::filesystem::temp_directory_path() /
                                                              "aqlprofile-packet-dumps";
    }

    void select_fixture(const std::string& gfx)
    {
        const std::filesystem::path fixture_path = fixture_root_path_ / gfx;
        ASSERT_TRUE(std::filesystem::is_directory(fixture_path)) << fixture_path;
        ASSERT_EQ(::setenv(ip_discovery_path_env, fixture_path.c_str(), 1), 0);
    }

    static constexpr const char* ip_discovery_path_env =
        "AQLPROFILE_INTERNAL_CUSTOM_IP_DISCOVERY_PATH";
    static constexpr const char* fixture_root_path_env = "AQLPROFILE_PACKET_FIXTURE_PATH";
    static constexpr const char* packet_dump_path_env  = "AQLPROFILE_PACKET_DUMP_PATH";

    std::filesystem::path fixture_root_path_{};
    std::filesystem::path packet_dump_path_{};
};

}  // namespace packet_dump
}  // namespace aqlprofile
