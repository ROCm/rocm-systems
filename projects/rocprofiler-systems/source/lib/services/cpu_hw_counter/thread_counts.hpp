// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace rocprofsys::services::cpu_hw_counter
{

/// @brief One thread's counts with every stopped or paused interval left out.
///
/// The service feeds it the raw counts it reads while collection runs, with the running
/// epoch (a new one starts at every start/resume). The first counts of a new epoch absorb
/// everything since the previous read, so no delta spans a time collection was off; the
/// error is at most the time between two reads. Each event has a value_kind (counter
/// unless the kinds-taking restart says otherwise) that decides what its count is: see
/// that restart. The service touches it only under its mutex; update() is
/// async-signal-safe (no allocation, no lock).
class thread_counts
{
public:
    /// @brief Epoch value meaning "collection is not running"; running epochs start at 1.
    static constexpr std::uint64_t k_no_epoch = 0;

    /// @brief Starts counts at zero from @p raw, the thread's counts when it registered.
    /// @param raw           Raw counts at registration.
    /// @param running_epoch Epoch collection is running in, or @c k_no_epoch if it is
    ///                      stopped or paused; then counting starts at the first read of
    ///                      the next epoch.
    void restart(const backends::papi::counter_values& raw,
                 std::uint64_t                         running_epoch) noexcept
    {
        m_last_raw = raw;
        m_offset   = raw;
        m_epoch    = running_epoch;
        m_kinds.fill(backends::papi::value_kind::counter);
    }

    /// @brief Starts counts of events with the given kinds from @p raw, the first read of
    /// a source that was just started.
    ///
    /// A counter counts from zero (the source zeroed it at its start, e.g. network
    /// counters), an absolute value from @p raw (the source's running total, e.g. process
    /// I/O counters), and a gauge (e.g. a temperature) is reported as read, never offset.
    /// @param raw           First raw counts of the source.
    /// @param running_epoch Epoch collection is running in, or @c k_no_epoch.
    /// @param kinds         Kind of each event in order; entries past kinds.size() are
    ///                      counters.
    void restart(const backends::papi::counter_values& raw, std::uint64_t running_epoch,
                 std::span<const backends::papi::value_kind> kinds) noexcept
    {
        m_last_raw = raw;
        m_offset   = {};
        m_epoch    = running_epoch;
        m_kinds.fill(backends::papi::value_kind::counter);
        for(std::size_t index = 0; index < kinds.size() && index < m_kinds.size();
            ++index)
        {
            m_kinds[index] = kinds[index];
            if(kinds[index] == backends::papi::value_kind::absolute)
            {
                m_offset[index] = raw[index];
            }
        }
    }

    /// @brief Counts at @p raw, read during @p running_epoch (epochs start at 1).
    /// @return The counts with every stopped or paused interval left out.
    [[nodiscard]] backends::papi::counter_values update(
        const backends::papi::counter_values& raw, std::uint64_t running_epoch) noexcept
    {
        if(running_epoch != m_epoch)
        {
            accumulate_delta(raw);
            m_epoch = running_epoch;
        }
        m_last_raw = raw;
        return last();
    }

private:
    // Counts at the latest update (or restart).
    [[nodiscard]] backends::papi::counter_values last() const noexcept
    {
        backends::papi::counter_values counts = {};
        for(std::size_t index = 0; index < counts.size(); ++index)
        {
            counts[index] = m_kinds[index] == backends::papi::value_kind::gauge
                                ? m_last_raw[index]
                                : m_last_raw[index] - m_offset[index];
        }
        return counts;
    }

    // Folds the change since the previous raw sample into the offsets (gauges carry no
    // offset).
    void accumulate_delta(const backends::papi::counter_values& raw) noexcept
    {
        for(std::size_t index = 0; index < raw.size(); ++index)
        {
            if(m_kinds[index] != backends::papi::value_kind::gauge)
            {
                m_offset[index] += raw[index] - m_last_raw[index];
            }
        }
    }

    backends::papi::counter_values m_last_raw = {};
    backends::papi::counter_values m_offset   = {};
    std::uint64_t                  m_epoch    = k_no_epoch;
    // value_kind::counter is 0
    std::array<backends::papi::value_kind, backends::papi::k_max_events> m_kinds = {};
};

}  // namespace rocprofsys::services::cpu_hw_counter
