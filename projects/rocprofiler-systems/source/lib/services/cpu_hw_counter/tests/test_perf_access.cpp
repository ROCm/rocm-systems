// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/cpu_hw_counter/perf_access.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

namespace rocprofsys::services::cpu_hw_counter::tests
{
namespace
{
constexpr std::uint64_t k_no_caps       = 0;
constexpr std::uint64_t k_sys_admin     = std::uint64_t{ 1 } << k_cap_sys_admin_bit;
constexpr std::uint64_t k_perfmon       = std::uint64_t{ 1 } << k_cap_perfmon_bit;
constexpr std::uint64_t k_unrelated_cap = std::uint64_t{ 1 } << 12;  // CAP_NET_ADMIN
constexpr int           k_restricted    = k_max_unprivileged_paranoid + 1;

// A file in the temp directory that is removed with the fixture.
class perf_access_files_interface : public ::testing::Test
{
protected:
    void TearDown() override
    {
        std::error_code ignored;
        std::filesystem::remove(m_path, ignored);
    }

    std::filesystem::path write(const std::string& content)
    {
        m_path = std::filesystem::temp_directory_path() / "rocprofsys-test-perf-access";
        std::ofstream{ m_path } << content;
        return m_path;
    }

    std::filesystem::path m_path;
};

TEST(cpu_hw_perf_access, low_paranoid_needs_no_capability)
{
    EXPECT_TRUE(may_open_perf_events(k_max_unprivileged_paranoid, k_no_caps));
    EXPECT_TRUE(may_open_perf_events(-1, k_no_caps));
}

TEST(cpu_hw_perf_access, high_paranoid_without_capability_is_refused)
{
    EXPECT_FALSE(may_open_perf_events(k_restricted, k_no_caps));
    EXPECT_FALSE(may_open_perf_events(k_restricted, k_unrelated_cap));
}

TEST(cpu_hw_perf_access, either_perf_capability_allows_high_paranoid)
{
    EXPECT_TRUE(may_open_perf_events(k_restricted, k_perfmon));
    EXPECT_TRUE(may_open_perf_events(k_restricted, k_sys_admin));
}

TEST_F(perf_access_files_interface, paranoid_is_read_from_the_file)
{
    EXPECT_EQ(read_perf_event_paranoid(write("3\n")), 3);
}

TEST_F(perf_access_files_interface, paranoid_of_a_missing_or_garbled_file_is_unknown)
{
    EXPECT_FALSE(read_perf_event_paranoid("/nonexistent/perf_event_paranoid"));
    EXPECT_FALSE(read_perf_event_paranoid(write("not a number\n")));
}

TEST_F(perf_access_files_interface, effective_capabilities_are_read_from_the_cap_eff_line)
{
    const auto path = write("Name:\tapp\nCapPrm:\t0000000000000000\n"
                            "CapEff:\t0000004000000000\nCapBnd:\tffffffffffffffff\n");

    EXPECT_EQ(read_effective_capabilities(path), k_perfmon);
}

TEST_F(perf_access_files_interface,
       a_status_file_without_cap_eff_has_unknown_capabilities)
{
    EXPECT_FALSE(read_effective_capabilities(write("Name:\tapp\nCapPrm:\t0\n")));
    EXPECT_FALSE(read_effective_capabilities(write("CapEff:\tnot-hex\n")));
    EXPECT_FALSE(read_effective_capabilities("/nonexistent/status"));
}

}  // namespace
}  // namespace rocprofsys::services::cpu_hw_counter::tests
