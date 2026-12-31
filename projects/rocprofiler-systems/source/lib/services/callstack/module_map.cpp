// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/module_map.hpp"
#include "services/callstack/records.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

namespace rocprofsys::services::callstack
{

void
module_map::apply(const maps_init_record& rec)
{
    ++m_version;
    for(const auto& mod : rec.modules)
    {
        add_module(mod, rec.timestamp_ns);
    }
}

void
module_map::apply(const maps_delta_record& rec)
{
    ++m_version;
    if(rec.operation == maps_delta_record::op::add)
    {
        add_module(rec.module, rec.timestamp_ns);
        return;
    }
    remove_module(rec.module, rec.timestamp_ns);
}

void
module_map::add_module(const module_info& mod, std::uint64_t load_ts)
{
    interval entry;
    entry.mod.base_va     = mod.base_va;
    entry.mod.size        = mod.size;
    entry.mod.file_offset = mod.file_offset;
    entry.mod.path        = mod.path;
    entry.load_ts         = load_ts;
    m_max_size            = std::max(m_max_size, mod.size);

    const auto pos =
        std::ranges::upper_bound(m_intervals, mod.base_va, {},
                                 [](const interval& other) { return other.mod.base_va; });
    m_intervals.insert(pos, std::move(entry));
    m_event_timestamps.insert(std::ranges::upper_bound(m_event_timestamps, load_ts),
                              load_ts);
}

void
module_map::remove_module(const module_info& mod, std::uint64_t unload_ts)
{
    // Intervals sharing a base_va stay in insertion order, so the last
    // open match is the most recent load at that address.
    const auto last =
        std::ranges::upper_bound(m_intervals, mod.base_va, {},
                                 [](const interval& other) { return other.mod.base_va; });
    const std::reverse_iterator rbegin{ last };
    const auto                  found =
        std::ranges::find_if(rbegin, m_intervals.rend(), [&](const interval& entry) {
            return entry.mod.base_va == mod.base_va && !entry.unload_ts.has_value() &&
                   entry.mod.path == mod.path;
        });
    if(found == m_intervals.rend())
    {
        return;
    }
    found->unload_ts = unload_ts;
    m_event_timestamps.insert(std::ranges::upper_bound(m_event_timestamps, unload_ts),
                              unload_ts);
}

std::optional<module_map::module_ref>
module_map::resolve(std::uint64_t instruction_pointer, std::uint64_t timestamp_ns) const
{
    const auto last =
        std::ranges::upper_bound(m_intervals, instruction_pointer, {},
                                 [](const interval& entry) { return entry.mod.base_va; });
    for(auto entry = last; entry != m_intervals.begin();)
    {
        --entry;
        const std::uint64_t offset = instruction_pointer - entry->mod.base_va;
        if(offset >= m_max_size)
        {
            break;
        }
        if(offset >= entry->mod.size || timestamp_ns < entry->load_ts)
        {
            continue;
        }
        if(entry->unload_ts.has_value() && timestamp_ns >= *entry->unload_ts)
        {
            continue;
        }
        return entry->mod;
    }
    return std::nullopt;
}

std::vector<module_map::module_ref>
module_map::loaded_at(std::uint64_t timestamp_ns) const
{
    std::vector<module_ref> loaded;
    for(const auto& entry : m_intervals)
    {
        if(timestamp_ns >= entry.load_ts &&
           (!entry.unload_ts.has_value() || timestamp_ns < *entry.unload_ts))
        {
            loaded.push_back(entry.mod);
        }
    }
    return loaded;
}

module_map::set_id
module_map::set_id_at(std::uint64_t timestamp_ns) const
{
    const auto later = std::ranges::upper_bound(m_event_timestamps, timestamp_ns);
    return { m_version, static_cast<std::size_t>(later - m_event_timestamps.begin()) };
}

}  // namespace rocprofsys::services::callstack
