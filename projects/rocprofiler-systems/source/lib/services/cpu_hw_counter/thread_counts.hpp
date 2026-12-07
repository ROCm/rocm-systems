// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/cpu_hw_counter/types.hpp"

#include <cstddef>
#include <cstdint>

namespace rocprofsys::services::cpu_hw_counter
{

/**
 * @brief One thread's counts with every stopped or paused interval left out.
 *
 * The owning thread feeds it the raw counts it reads while collection runs, with the
 * running epoch (a new one starts at every start or resume). The first counts of a new
 * epoch absorb everything since the previous read, so no delta spans a time collection
 * was off; the error is at most the time between two reads. Only the owning thread
 * touches it; update() is async-signal-safe.
 */
class thread_counts
{
public:
    /// @brief Epoch meaning "collection is not running"; running epochs start at 1.
    static constexpr std::uint64_t k_no_epoch = 0;

    /**
     * @brief Counts start at zero from @p raw, the thread's counts when it registered.
     * @param running_epoch epoch collection runs in, or k_no_epoch if it is stopped or
     *        paused; counting then starts at the first read of the next epoch.
     */
    void restart(const counter_values& raw, std::uint64_t running_epoch) noexcept
    {
        m_last_raw = raw;
        m_offset   = raw;
        m_epoch    = running_epoch;
    }

    /// @brief Counts at @p raw, read during @p running_epoch.
    [[nodiscard]] counter_values update(const counter_values& raw,
                                        std::uint64_t         running_epoch) noexcept
    {
        if(running_epoch != m_epoch)
        {
            for(std::size_t i = 0; i < raw.size(); ++i)
            {
                m_offset[i] += raw[i] - m_last_raw[i];
            }
            m_epoch = running_epoch;
        }
        m_last_raw = raw;
        return last();
    }

    /// @brief Counts at the latest update() or restart().
    [[nodiscard]] counter_values last() const noexcept
    {
        counter_values counts = {};
        for(std::size_t i = 0; i < counts.size(); ++i)
        {
            counts[i] = m_last_raw[i] - m_offset[i];
        }
        return counts;
    }

private:
    counter_values m_last_raw = {};
    counter_values m_offset   = {};
    std::uint64_t  m_epoch    = k_no_epoch;
};

}  // namespace rocprofsys::services::cpu_hw_counter
