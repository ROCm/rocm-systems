// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "profiler-hub/c/profiler_hub_types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace profiler_hub
{

/** One member of a group. event is placed the way its track row is. */
struct event_group_member_t
{
    uint64_t   group_id{};
    uint32_t   source_index{};
    ph_event_t event{};
};

/** Which groups a request returns. See ph_event_group_filter_t. */
struct event_group_selection_t
{
    struct event_key_t
    {
        uint32_t        source_index{};
        ph_event_type_t type{};
        uint64_t        id{};
    };

    std::optional<std::pair<uint64_t, uint64_t>> window;
    std::vector<uint32_t>                        tracks;
    std::vector<uint32_t>                        event_types;
    std::vector<event_key_t>                     events;
    uint32_t                                     max_groups{};
};

/** Storage behind one ph_event_group_list_t. */
struct event_group_result_t
{
    std::vector<ph_event_group_t>        groups;
    std::vector<ph_event_group_member_t> members;
    uint32_t                             matched_group_count{};
};

/**
 * Complete groups of related events for every source of a context. Members
 * are kept in source, group id, start, type, and id order, so each group is
 * one run and its first member is the source.
 *
 * Built while the trace is read: expect() records each row that shares a
 * group id, place() fills it from the track row that holds it, and finish()
 * drops rows that are on no track and groups left with one member. assign()
 * takes members that were built elsewhere, such as the track cache or a
 * database read. Not safe to build from several threads; select() is safe to
 * call from several threads once built.
 */
class event_group_index
{
public:
    void expect(uint32_t        source_index,
                ph_event_type_t type,
                uint64_t        id,
                uint64_t        group_id);

    /**
     * Fills the expected rows among @p events from track @p track_id. A row on
     * several tracks keeps the track with the lowest @p rank.
     */
    void place(uint32_t          source_index,
               uint32_t          track_id,
               uint32_t          rank,
               const ph_event_t* events,
               size_t            count);

    void finish();
    void assign(std::vector<event_group_member_t> members);

    [[nodiscard]] const std::vector<event_group_member_t>& members() const
    {
        return m_members;
    }
    [[nodiscard]] size_t group_count() const { return m_groups.size(); }

    [[nodiscard]] event_group_result_t select(
        const event_group_selection_t& selection) const;

private:
    // Indexed by ph_event_type_t. Only duration types are used.
    static constexpr size_t k_type_slots = PH_EVENT_TYPE_HIP_EVENT + 1;

    struct pending_t
    {
        event_group_member_t member;
        uint32_t             rank{};
        bool                 placed{ false };
    };

    struct group_span_t
    {
        size_t first{};
        size_t count{};
    };

    void build_groups();

    std::vector<pending_t>                                                      m_pending;
    std::vector<std::array<std::unordered_map<uint64_t, size_t>, k_type_slots>> m_slots;
    std::vector<event_group_member_t>                                           m_members;
    std::vector<group_span_t>                                                   m_groups;
};

}  // namespace profiler_hub
