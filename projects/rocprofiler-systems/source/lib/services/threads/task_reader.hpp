// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/string_utility.hpp"
#include "services/threads/internal_thread_list.hpp"

#include <fmt/format.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::services::threads
{
/**
 * @brief Reads the threads of this process from /proc/self/task.
 *
 * @tparam Posix Provides static `list_directory(path)` and `read_file(path)`, both
 *         returning std::nullopt on failure.
 */
template <typename Posix>
class task_reader
{
public:
    /// Directory holding one entry per thread of this process.
    static constexpr std::string_view k_task_directory = "/proc/self/task";

    /**
     * @brief List the thread ids of this process.
     * @return The tids, or std::nullopt when /proc/self/task cannot be listed; a
     *         partial listing is never returned.
     */
    [[nodiscard]] static std::optional<std::vector<pid_type>> list_tids()
    {
        const auto names = Posix::list_directory(k_task_directory);
        if(!names.has_value())
        {
            return std::nullopt;
        }

        std::vector<pid_type> tids;
        for(const auto& name : *names)
        {
            const auto tid = utility::string::safe_from_chars<pid_type>(name);
            if(tid.is_ok())
            {
                tids.push_back(tid.value());
            }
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
    [[nodiscard]] static std::optional<std::uint64_t> read_start_ticks(pid_type tid)
    {
        const auto stat = read_task_file(tid, "stat");
        if(!stat.has_value())
        {
            return std::nullopt;
        }
        return parse_start_ticks(*stat);
    }

    /**
     * @brief Read the name of a thread of this process.
     * @param tid Linux thread id.
     * @return The name without its trailing newline, or an empty string when the
     *         thread is gone or its comm file cannot be read.
     */
    [[nodiscard]] static std::string read_comm(pid_type tid)
    {
        auto comm = read_task_file(tid, "comm").value_or(std::string{});
        if(comm.ends_with('\n'))
        {
            comm.pop_back();
        }
        return comm;
    }

private:
    // proc(5): starttime is field 22 of stat. Fields 1 (pid) and 2 (comm) end at the
    // last ')', so 19 fields (state .. itrealvalue) lie between that ')' and starttime.
    static constexpr int k_stat_fields_between_comm_and_start_time = 19;

    [[nodiscard]] static std::optional<std::string> read_task_file(pid_type         tid,
                                                                   std::string_view name)
    {
        return Posix::read_file(fmt::format("{}/{}/{}", k_task_directory, tid, name));
    }

    // The comm field may contain spaces and ')'. nullopt when the line is truncated at
    // or before field 22 or the field is not an unsigned number.
    [[nodiscard]] static std::optional<std::uint64_t> parse_start_ticks(
        std::string_view stat_line)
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
};
}  // namespace rocprofsys::services::threads
