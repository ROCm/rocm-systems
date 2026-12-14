// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/threads/internal_thread_list.hpp"

#include <cstdint>
#include <optional>
#include <span>

namespace rocprofsys::services::threads
{
/// One thread as a listing reports it.
struct thread_entry
{
    pid_type                     tid;
    std::optional<std::uint64_t> start_ticks;
};

/// Receives the changes a thread_watcher finds in one scan. thread_monitor (logging and
/// pruning the internal list) is the only implementation today; the cpu-snap sampler
/// becomes a second one in a follow-up change, attaching and detaching per thread in
/// the two thread callbacks.
class thread_observer_interface
{
public:
    virtual ~thread_observer_interface() = default;

    /// A thread that was not in the previous listing, or a recycled TID.
    virtual void on_thread_started(const thread_entry& entry) = 0;

    /// A thread that is no longer listed, or a recycled TID. The entry carries the
    /// start ticks remembered from the previous listing.
    virtual void on_thread_exited(const thread_entry& entry) = 0;

    /// Called once at the end of every successful scan with all listed TIDs.
    virtual void on_scan_complete(std::span<const pid_type> live_tids) = 0;

protected:
    thread_observer_interface()                                            = default;
    thread_observer_interface(const thread_observer_interface&)            = default;
    thread_observer_interface& operator=(const thread_observer_interface&) = default;
    thread_observer_interface(thread_observer_interface&&)                 = default;
    thread_observer_interface& operator=(thread_observer_interface&&)      = default;
};
}  // namespace rocprofsys::services::threads
