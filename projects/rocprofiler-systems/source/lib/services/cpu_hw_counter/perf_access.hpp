// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace rocprofsys::services::cpu_hw_counter
{

/// @brief Highest perf_event_paranoid value that still lets a process count its own
/// events without a capability.
inline constexpr int k_max_unprivileged_paranoid = 2;

/// @brief Capability bit numbers of the kernel ABI. The CAP_* macros come from the
/// host's headers, which may predate CAP_PERFMON.
inline constexpr unsigned k_cap_sys_admin_bit = 21;
inline constexpr unsigned k_cap_perfmon_bit   = 38;  // linux 5.8+

inline constexpr std::string_view k_paranoid_path =
    "/proc/sys/kernel/perf_event_paranoid";
inline constexpr std::string_view k_status_path = "/proc/self/status";

/// @brief Whether perf_event_open is allowed to count the process's own events: the
/// sysctl is low enough, or the process holds CAP_PERFMON or CAP_SYS_ADMIN.
[[nodiscard]] constexpr bool
may_open_perf_events(int paranoid, std::uint64_t effective_caps) noexcept
{
    constexpr std::uint64_t k_perf_caps = (std::uint64_t{ 1 } << k_cap_sys_admin_bit) |
                                          (std::uint64_t{ 1 } << k_cap_perfmon_bit);
    return paranoid <= k_max_unprivileged_paranoid || (effective_caps & k_perf_caps) != 0;
}

/// @brief The perf_event_paranoid value in @p path; nullopt if it cannot be read.
[[nodiscard]] inline std::optional<int>
read_perf_event_paranoid(const std::filesystem::path& path)
{
    std::ifstream file{ path };
    int           value = 0;
    if(file >> value)
    {
        return value;
    }
    return std::nullopt;
}

/// @brief The effective capability mask (the CapEff line) of a /proc/<pid>/status file
/// at @p path; nullopt if it cannot be read or has no such line.
[[nodiscard]] inline std::optional<std::uint64_t>
read_effective_capabilities(const std::filesystem::path& path)
{
    constexpr std::string_view k_key = "CapEff:";
    constexpr int              k_hex = 16;

    std::ifstream file{ path };
    std::string   line;
    while(std::getline(file, line))
    {
        if(!std::string_view{ line }.starts_with(k_key))
        {
            continue;
        }
        const auto  digits = line.find_first_not_of(" \t", k_key.size());
        const char* first =
            line.data() + (digits == std::string::npos ? line.size() : digits);
        const char*   last = line.data() + line.size();
        std::uint64_t mask = 0;
        if(std::from_chars(first, last, mask, k_hex).ec == std::errc{})
        {
            return mask;
        }
        return std::nullopt;
    }
    return std::nullopt;
}

}  // namespace rocprofsys::services::cpu_hw_counter
