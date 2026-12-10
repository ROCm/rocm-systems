// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/string_utility.hpp"

#include <fmt/format.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <system_error>
#include <vector>

namespace rocprofsys::backends::procfs
{
/// Directory holding one entry per thread of this process.
inline constexpr std::string_view k_task_directory = "/proc/self/task";
// proc(5): starttime is field 22 of stat. Fields 1 (pid) and 2 (comm) end at the last
// ')', so 19 fields (state .. itrealvalue) lie between that ')' and starttime.
inline constexpr int k_stat_fields_between_comm_and_start_time = 19;

/**
 * @brief Extract the start time (field 22, clock ticks since boot) from the content of
 *        a /proc/<pid>/task/<tid>/stat file.
 *
 * @param stat_line Raw stat content. The comm field may contain spaces and ')'.
 * @return The start time, or std::nullopt when the line is truncated at or before
 *         field 22 or the field is not an unsigned number.
 */
[[nodiscard]] inline std::optional<std::uint64_t>
parse_stat_start_ticks(std::string_view stat_line)
{
    const auto comm_end = stat_line.rfind(')');
    if(comm_end == std::string_view::npos)
    {
        return std::nullopt;
    }

    auto             remaining = stat_line.substr(comm_end + 1);
    std::string_view field;
    // The field must be followed by a space: a line cut inside the number would
    // otherwise parse as a smaller, wrong value.
    for(int i = 0; i <= k_stat_fields_between_comm_and_start_time; ++i)
    {
        remaining            = utility::string::ltrim(remaining);
        const auto field_end = remaining.find(' ');
        if(field_end == std::string_view::npos)
        {
            return std::nullopt;
        }
        field     = remaining.substr(0, field_end);
        remaining = remaining.substr(field_end);
    }

    const auto start_ticks = utility::string::safe_from_chars<std::uint64_t>(field);
    if(!start_ticks.is_ok())
    {
        return std::nullopt;
    }
    return start_ticks.value();
}

/// Backend for the threads of this process as the kernel lists them in
/// /proc/self/task.
struct task_backend
{
    /**
     * @brief List the thread ids of this process.
     * @return The tids, or std::nullopt when /proc/self/task cannot be opened or read
     *         to the end; a partial listing is never returned.
     */
    [[nodiscard]] static std::optional<std::vector<pid_t>> list_tids()
    {
        std::error_code                     error;
        std::filesystem::directory_iterator entry{ k_task_directory, error };
        if(error)
        {
            return std::nullopt;
        }

        std::vector<pid_t> tids;
        for(const std::filesystem::directory_iterator end; entry != end;
            entry.increment(error))
        {
            const auto tid = utility::string::safe_from_chars<pid_t>(
                entry->path().filename().string());
            if(tid.is_ok())
            {
                tids.push_back(tid.value());
            }
        }
        if(error)
        {
            return std::nullopt;
        }
        return tids;
    }

    /**
     * @brief Read the start time of a thread of this process. Together with the tid it
     *        identifies a thread even after the kernel reuses the tid.
     * @param tid Linux thread id.
     * @return Start time in clock ticks since boot, or std::nullopt when the thread is
     *         gone or its stat file cannot be read or parsed.
     */
    [[nodiscard]] static std::optional<std::uint64_t> read_start_ticks(pid_t tid)
    {
        return parse_stat_start_ticks(read_task_file(tid, "stat"));
    }

    /**
     * @brief Read the name of a thread of this process.
     * @param tid Linux thread id.
     * @return The name without its trailing newline, or an empty string when the
     *         thread is gone or its comm file cannot be read.
     */
    [[nodiscard]] static std::string read_comm(pid_t tid)
    {
        auto comm = read_task_file(tid, "comm");
        if(comm.ends_with('\n'))
        {
            comm.pop_back();
        }
        return comm;
    }

private:
    // Whole content of /proc/self/task/<tid>/<name>, empty when it cannot be read.
    [[nodiscard]] static std::string read_task_file(pid_t tid, std::string_view name)
    {
        std::ifstream file{ fmt::format("{}/{}/{}", k_task_directory, tid, name) };
        return { std::istreambuf_iterator<char>{ file },
                 std::istreambuf_iterator<char>{} };
    }
};
}  // namespace rocprofsys::backends::procfs
