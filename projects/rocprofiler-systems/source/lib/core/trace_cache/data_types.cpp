// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/data_types.hpp"

#include "core/agent_manager.hpp"
#include "core/config.hpp"
#include "logger/debug.hpp"

#include <algorithm>
#include <utility>

namespace rocprofsys::trace_cache::data
{
namespace
{
template <typename Predicate>
[[nodiscard]] enabled_formats_t
filter_formats(const std::vector<format_t>& src, Predicate&& pred)
{
    std::vector<format_t> kept;
    kept.reserve(src.size());
    for(const auto& fmt : src)
    {
        if(fmt.enabled && pred(fmt))
        {
            kept.push_back(fmt);
        }
    }
    return enabled_formats_t{ std::move(kept) };
}

template <typename Predicate>
[[nodiscard]] std::string
join_names(const std::vector<format_t>& formats, Predicate&& pred)
{
    std::string out;
    for(const auto& fmt : formats)
    {
        if(!fmt.enabled || !pred(fmt))
        {
            continue;
        }
        if(!out.empty())
        {
            out += ", ";
        }
        out += fmt.name;
    }
    return out;
}

constexpr auto any_format      = [](const format_t&) { return true; };
constexpr auto parallel_pred   = [](const format_t& f) { return f.process_parallel; };
constexpr auto sequential_pred = [](const format_t& f) { return !f.process_parallel; };

bool
is_enabled(const std::vector<format_t>& formats, format_kind kind)
{
    auto const found = std::ranges::find(formats, kind, &format_t::kind);
    return found != formats.end() && found->enabled;
}
}  // namespace

enabled_formats_t::enabled_formats_t()
: formats{ { .kind             = format_kind::rocpd,
             .process_parallel = true,
             .enabled          = get_use_rocpd(),
             .name             = "rocpd" },
           { .kind             = format_kind::perfetto,
             .process_parallel = true,
             .enabled          = get_use_perfetto(),
             .name             = "perfetto" },
           { .kind             = format_kind::unified_memory,
             .process_parallel = false,
             .enabled          = get_use_unified_memory_profiling(),
             .name             = "unified_memory" },
           { .kind             = format_kind::wall_clock,
             .process_parallel = true,
             .enabled          = get_use_timemory(),
             .name             = "wall_clock" },
           { .kind             = format_kind::sampling_cpu_clock,
             .process_parallel = true,
             .enabled          = get_use_timemory() && get_use_callstack_sampling(),
             .name             = "sampling_cpu_clock" } }
{}

enabled_formats_t::enabled_formats_t(std::vector<format_t> _formats) noexcept
: formats(std::move(_formats))
{}

void
enabled_formats_t::print() const
{
    if(std::ranges::none_of(formats, [](const auto& f) { return f.enabled; }))
    {
        return;
    }

    LOG_INFO("Generating [{}] format(s) with collected data from trace cache. "
             "This may take a while..",
             names().c_str());

    if(has_parallel_formats())
    {
        LOG_INFO("  - Using parallel processing for: {}",
                 join_names(formats, parallel_pred));
    }

    if(has_sequential_formats())
    {
        LOG_INFO("  - Using sequential processing for: {}",
                 join_names(formats, sequential_pred));
    }
}

bool
enabled_formats_t::has_parallel_formats() const
{
    return std::ranges::any_of(
        formats, [](const auto& f) { return f.enabled && f.process_parallel; });
}

bool
enabled_formats_t::has_sequential_formats() const
{
    return std::ranges::any_of(
        formats, [](const auto& f) { return f.enabled && !f.process_parallel; });
}

enabled_formats_t
enabled_formats_t::get_parallel_formats() const
{
    return filter_formats(formats, parallel_pred);
}

enabled_formats_t
enabled_formats_t::get_sequential_formats() const
{
    return filter_formats(formats, sequential_pred);
}

bool
enabled_formats_t::is_rocpd_enabled() const
{
    return is_enabled(formats, format_kind::rocpd);
}

bool
enabled_formats_t::is_perfetto_enabled() const
{
    return is_enabled(formats, format_kind::perfetto);
}

bool
enabled_formats_t::is_unified_memory_enabled() const
{
    return is_enabled(formats, format_kind::unified_memory);
}

bool
enabled_formats_t::is_wall_clock_enabled() const
{
    return is_enabled(formats, format_kind::wall_clock);
}

bool
enabled_formats_t::is_sampling_cpu_clock_enabled() const
{
    return is_enabled(formats, format_kind::sampling_cpu_clock);
}

std::string
enabled_formats_t::names() const
{
    return join_names(formats, any_format);
}

processor_config_t::processor_config_t(
    pid_t pid, pid_t ppid, std::shared_ptr<metadata_registry> metadata_registry_ptr,
    std::shared_ptr<agent_manager> agent_manager_ptr)
: _pid(pid)
, _ppid(ppid)
, _metadata_registry(std::move(metadata_registry_ptr))
, _agent_manager(std::move(agent_manager_ptr))
{}

}  // namespace rocprofsys::trace_cache::data
