// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/threads/internal_thread_list.hpp"
#include "services/threads/task_reader.hpp"
#include "services/threads/thread_observer_interface.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace rocprofsys::services::threads
{
/**
 * @brief Compares successive listings of this process's threads and reports the
 *        differences to an observer.
 *
 * @tparam Posix Backend for `task_reader`.
 *
 * Not thread-safe; one owner calls it from one thread.
 */
template <typename Posix>
class thread_watcher
{
public:
    /**
     * @brief List the threads and report changes since the previous scan.
     *
     * Calls on_thread_exited for every exited thread, then on_thread_started for every
     * started thread (both in TID order), then on_scan_complete once. A TID whose start
     * ticks changed is reported as exited and then started. A TID whose start ticks
     * are unreadable on either side is never treated as recycled.
     *
     * @return false when the listing failed; the observer is not called and the
     *         remembered state is unchanged.
     */
    [[nodiscard("false means the listing failed and nothing was reported")]] bool scan(
        thread_observer_interface& observer)
    {
        const auto listed = task_reader<Posix>::list_tids();
        if(!listed.has_value())
        {
            return false;
        }

        known_threads current;
        for(const auto tid : *listed)
        {
            current.emplace(tid, task_reader<Posix>::read_start_ticks(tid));
        }

        for(const auto& [tid, ticks] : m_known)
        {
            if(is_missing_or_recycled(tid, ticks, current))
            {
                observer.on_thread_exited({ .tid = tid, .start_ticks = ticks });
            }
        }
        for(const auto& [tid, ticks] : current)
        {
            if(is_missing_or_recycled(tid, ticks, m_known))
            {
                observer.on_thread_started({ .tid = tid, .start_ticks = ticks });
            }
        }

        std::vector<pid_type> live_tids;
        live_tids.reserve(current.size());
        for(const auto& entry : current)
        {
            live_tids.push_back(entry.first);
        }
        observer.on_scan_complete(live_tids);

        m_known = std::move(current);
        return true;
    }

    /// Forgets the remembered listing; the next scan reports every thread as started.
    void reset() noexcept { m_known.clear(); }

private:
    using known_threads = std::map<pid_type, std::optional<std::uint64_t>>;

    // True when `tid` is absent from `other` or present with different readable ticks.
    [[nodiscard("the result decides what is reported")]] static bool
    is_missing_or_recycled(pid_type tid, const std::optional<std::uint64_t>& ticks,
                           const known_threads& other)
    {
        const auto found = other.find(tid);
        if(found == other.end())
        {
            return true;
        }
        return ticks.has_value() && found->second.has_value() && *ticks != *found->second;
    }

    known_threads m_known;
};
}  // namespace rocprofsys::services::threads
