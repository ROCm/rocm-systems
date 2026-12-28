// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <vector>

namespace profiler_hub
{

/**
 * Assigns each event the lowest level that is free when it starts. Events must
 * be added in non-decreasing start order. An event that starts exactly when
 * another ends does not overlap it. Levels count from 1.
 */
class depth_tracker
{
public:
    /** The event one level below another when that one started. */
    struct parent_t
    {
        std::size_t index;  ///< How many events were added before it.
        std::size_t end;
    };

    struct placement_t
    {
        std::size_t             level;
        std::optional<parent_t> parent;  ///< Empty on level 1.
    };

    /** Same as place(), without the parent. */
    std::size_t add(std::size_t start, std::size_t end)
    {
        return place(start, end).level;
    }

    /**
     * Adds the next event of the track.
     * @return the lowest level free at @p start, and the event on the level below.
     *         Level 1 means nothing on this track overlaps the event.
     */
    placement_t place(std::size_t start, std::size_t end)
    {
        std::size_t             level = 0;
        std::optional<parent_t> parent;
        auto                    it = m_active.begin();
        while(it != m_active.end())
        {
            if(start >= it->end)
            {
                it = m_active.erase(it);
                continue;
            }
            if(end >= it->start)
            {
                // A higher level is occupied while this one is free.
                if(level < it->level)
                {
                    break;
                }
                level  = it->level + 1;
                parent = parent_t{ it->index, it->end };
            }
            ++it;
        }

        m_active.push_back(active_event{ start, end, level, m_added++ });
        std::sort(m_active.begin(),
                  m_active.end(),
                  [](const active_event& lhs, const active_event& rhs) {
                      return lhs.level < rhs.level;
                  });

        const std::size_t depth = level + 1;
        m_depth                 = std::max(m_depth, depth);
        return placement_t{ depth, parent };
    }

    /** The largest level assigned since construction or the last reset(); 0 if none. */
    [[nodiscard]] std::size_t depth() const noexcept { return m_depth; }

    void reset()
    {
        m_active.clear();
        m_depth = 0;
        m_added = 0;
    }

private:
    struct active_event
    {
        std::size_t start;
        std::size_t end;
        std::size_t level;
        std::size_t index;
    };

    std::vector<active_event> m_active;
    std::size_t               m_depth{};
    std::size_t               m_added{};
};

}  // namespace profiler_hub
