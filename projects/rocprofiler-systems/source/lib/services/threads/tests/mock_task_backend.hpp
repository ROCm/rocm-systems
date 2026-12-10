// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <sys/types.h>
#include <vector>

namespace rocprofsys::services::threads::tests
{
/// Scripted stand-in for the static-function task backend. A tid without a scripted
/// start-tick entry makes read_start_ticks throw, so an unexpected read fails the test.
struct mock_task_backend
{
    static inline std::optional<std::vector<pid_t>>             listing;
    static inline std::map<pid_t, std::optional<std::uint64_t>> start_ticks;
    static inline std::map<pid_t, std::string>                  names;
    static inline std::function<void()>                         on_list;

    static void reset()
    {
        listing.reset();
        start_ticks.clear();
        names.clear();
        on_list = nullptr;
    }

    static std::optional<std::vector<pid_t>> list_tids()
    {
        if(on_list)
        {
            on_list();
        }
        return listing;
    }

    static std::optional<std::uint64_t> read_start_ticks(pid_t tid)
    {
        return start_ticks.at(tid);
    }

    static std::string read_comm(pid_t tid) { return names.at(tid); }
};
}  // namespace rocprofsys::services::threads::tests
