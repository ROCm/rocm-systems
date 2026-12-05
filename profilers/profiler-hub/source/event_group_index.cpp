// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "event_group_index.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace profiler_hub
{
namespace
{

bool
member_less(const event_group_member_t& lhs, const event_group_member_t& rhs)
{
    return std::tie(lhs.source_index,
                    lhs.group_id,
                    lhs.event.start,
                    lhs.event.type,
                    lhs.event.id) < std::tie(rhs.source_index,
                                             rhs.group_id,
                                             rhs.event.start,
                                             rhs.event.type,
                                             rhs.event.id);
}

bool
same_row(const event_group_member_t& lhs, const event_group_member_t& rhs)
{
    return lhs.source_index == rhs.source_index && lhs.group_id == rhs.group_id &&
           lhs.event.type == rhs.event.type && lhs.event.id == rhs.event.id;
}

uint32_t
to_count(size_t size)
{
    if(size > std::numeric_limits<uint32_t>::max())
    {
        throw std::length_error{ "result has more elements than the C API can report" };
    }
    return static_cast<uint32_t>(size);
}

}  // namespace

void
event_group_index::expect(uint32_t        source_index,
                          ph_event_type_t type,
                          uint64_t        id,
                          uint64_t        group_id)
{
    const auto slot = static_cast<size_t>(type);
    if(group_id == 0 || slot >= k_type_slots) return;
    if(m_slots.size() <= source_index) m_slots.resize(source_index + 1);
    auto& by_id = m_slots[source_index][slot];
    if(by_id.contains(id)) return;
    by_id.emplace(id, m_pending.size());
    pending_t pending;
    pending.member.group_id     = group_id;
    pending.member.source_index = source_index;
    pending.member.event.id     = id;
    pending.member.event.type   = type;
    m_pending.push_back(pending);
}

void
event_group_index::place(uint32_t          source_index,
                         uint32_t          track_id,
                         uint32_t          rank,
                         const ph_event_t* events,
                         size_t            count)
{
    if(events == nullptr || source_index >= m_slots.size()) return;
    const auto& by_type = m_slots[source_index];
    for(size_t index = 0; index < count; ++index)
    {
        const ph_event_t& event = events[index];
        const auto        slot  = static_cast<size_t>(event.type);
        if(slot >= k_type_slots) continue;
        const auto found = by_type[slot].find(event.id);
        if(found == by_type[slot].end()) continue;
        pending_t& pending = m_pending[found->second];
        if(pending.placed && pending.rank <= rank) continue;
        pending.member.event          = event;
        pending.member.event.track_id = track_id;
        pending.rank                  = rank;
        pending.placed                = true;
    }
}

void
event_group_index::finish()
{
    std::vector<event_group_member_t> members;
    members.reserve(m_pending.size());
    for(const pending_t& pending : m_pending)
    {
        if(pending.placed) members.push_back(pending.member);
    }
    m_pending = {};
    m_slots   = {};
    assign(std::move(members));
}

void
event_group_index::assign(std::vector<event_group_member_t> members)
{
    std::sort(members.begin(), members.end(), member_less);
    members.erase(std::unique(members.begin(), members.end(), same_row), members.end());

    m_members.clear();
    m_members.reserve(members.size());
    for(size_t first = 0; first < members.size();)
    {
        size_t last = first + 1;
        while(last < members.size() &&
              members[last].source_index == members[first].source_index &&
              members[last].group_id == members[first].group_id)
        {
            ++last;
        }
        if(last - first > 1)
        {
            m_members.insert(m_members.end(),
                             members.begin() + static_cast<std::ptrdiff_t>(first),
                             members.begin() + static_cast<std::ptrdiff_t>(last));
        }
        first = last;
    }
    m_members.shrink_to_fit();
    build_groups();
}

void
event_group_index::build_groups()
{
    m_groups.clear();
    for(size_t first = 0; first < m_members.size();)
    {
        size_t last = first + 1;
        while(last < m_members.size() &&
              m_members[last].source_index == m_members[first].source_index &&
              m_members[last].group_id == m_members[first].group_id)
        {
            ++last;
        }
        m_groups.push_back(group_span_t{ first, last - first });
        first = last;
    }
}

event_group_result_t
event_group_index::select(const event_group_selection_t& selection) const
{
    const auto in_window = [&selection](const ph_event_t& event) {
        if(!selection.window.has_value()) return true;
        return event.start <= selection.window->second &&
               event.end >= selection.window->first;
    };
    using event_key_t = std::tuple<uint32_t, uint32_t, uint64_t>;
    std::vector<event_key_t> events;
    events.reserve(selection.events.size());
    for(const auto& key : selection.events)
    {
        events.emplace_back(key.source_index, static_cast<uint32_t>(key.type), key.id);
    }
    std::sort(events.begin(), events.end());
    std::vector<uint32_t> tracks = selection.tracks;
    std::sort(tracks.begin(), tracks.end());
    std::vector<uint32_t> types = selection.event_types;
    std::sort(types.begin(), types.end());

    const auto listed = [](const std::vector<uint32_t>& values, uint32_t value) {
        return values.empty() || std::binary_search(values.begin(), values.end(), value);
    };
    const auto requested = [&](const event_group_member_t& member) {
        if(!events.empty())
        {
            return std::binary_search(
                events.begin(),
                events.end(),
                event_key_t{ member.source_index,
                             static_cast<uint32_t>(member.event.type),
                             member.event.id });
        }
        return in_window(member.event) && listed(tracks, member.event.track_id) &&
               listed(types, static_cast<uint32_t>(member.event.type));
    };

    std::vector<size_t> chosen;
    for(size_t group = 0; group < m_groups.size(); ++group)
    {
        const group_span_t& span = m_groups[group];
        for(size_t index = span.first; index < span.first + span.count; ++index)
        {
            if(requested(m_members[index]))
            {
                chosen.push_back(group);
                break;
            }
        }
    }

    std::sort(chosen.begin(), chosen.end(), [this](size_t lhs, size_t rhs) {
        const event_group_member_t& left  = m_members[m_groups[lhs].first];
        const event_group_member_t& right = m_members[m_groups[rhs].first];
        return std::tie(left.event.start, left.source_index, left.group_id) <
               std::tie(right.event.start, right.source_index, right.group_id);
    });

    event_group_result_t result;
    result.matched_group_count = to_count(chosen.size());
    if(selection.max_groups != 0 && chosen.size() > selection.max_groups)
    {
        chosen.resize(selection.max_groups);
    }

    result.groups.reserve(chosen.size());
    for(const size_t group : chosen)
    {
        const group_span_t& span        = m_groups[group];
        const auto          group_index = to_count(result.groups.size());
        result.groups.push_back(
            ph_event_group_t{ .group_id     = m_members[span.first].group_id,
                              .source_index = m_members[span.first].source_index,
                              .member_count = to_count(span.count),
                              .first_member = to_count(result.members.size()) });
        for(size_t index = span.first; index < span.first + span.count; ++index)
        {
            const event_group_member_t& member = m_members[index];
            uint32_t                    flags  = 0;
            if(index == span.first) flags |= PH_EVENT_GROUP_MEMBER_SOURCE;
            if(in_window(member.event)) flags |= PH_EVENT_GROUP_MEMBER_IN_WINDOW;
            if(requested(member)) flags |= PH_EVENT_GROUP_MEMBER_REQUESTED;
            result.members.push_back(ph_event_group_member_t{
                .event = member.event, .group_index = group_index, .flags = flags });
        }
    }
    return result;
}

}  // namespace profiler_hub
