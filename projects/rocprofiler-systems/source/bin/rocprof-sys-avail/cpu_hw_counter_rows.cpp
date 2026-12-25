// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cpu_hw_counter_rows.hpp"

#include "backends/papi/types.hpp"

#include <timemory/backends/hardware_counters.hpp>

#include <regex>
#include <string>
#include <vector>

namespace rocprofsys::avail
{
namespace
{
bool
is_overflow_event(const std::string& name)
{
    static const std::regex k_pattern{
        "^(perf::|)PERF_COUNT_(HW|SW|HW_CACHE)_([A-Z_]+)(|:[A-Z]+)$",
        std::regex_constants::optimize
    };
    return std::regex_match(name, k_pattern);
}

// Most native events have no short description, and their title is then the name again.
std::string
summary_of(const backends::papi::event_info& event)
{
    if(event.title != event.name || event.description.empty())
    {
        return event.title;
    }
    return event.description.substr(0, event.description.find(". "));
}
}  // namespace

std::vector<tim::hardware_counters::info>
make_cpu_hw_counter_rows(const std::vector<backends::papi::event_info>& events)
{
    std::vector<tim::hardware_counters::info> rows;
    rows.reserve(events.size());
    for(const auto& event : events)
    {
        const std::string tag = is_overflow_event(event.name) ? " (overflow event)" : "";
        rows.emplace_back(true, tim::hardware_counters::api::papi, 0, 0, event.name,
                          std::string{}, summary_of(event) + tag,
                          event.description + tag);
    }
    return rows;
}
}  // namespace rocprofsys::avail
