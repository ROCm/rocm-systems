// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/spin_mutex.hpp"
#include "core/state.hpp"
#include "services/threads/types.hpp"

#include <unordered_set>

namespace rocprofsys::services::threads
{
class thread_registry;

/**
 * @brief Thread-safe set of system TIDs of internal threads, which are never sampled.
 *
 * A plain set behind a leaf lock: it makes no decision. thread_registry is the only
 * writer; it decides what may be added or removed and serialises both lists.
 */
class internal_thread_list
{
public:
    /// True when @p tid is listed. The list only records what a thread is; the caller
    /// decides what to do with it.
    [[nodiscard("the membership result must be used")]] bool contains(pid_type tid) const;

    /// The listed TIDs, unordered. For diagnostics.
    [[nodiscard("the snapshot is the whole point")]] std::unordered_set<pid_type>
    snapshot() const;

private:
    friend class thread_registry;

    /// Marks @p tid as never-sampled. Idempotent.
    void add(pid_type tid);

    /// Forgets @p tid. No-op if it is not in the list.
    void remove(pid_type tid);

    /// Fork child only: re-initializes the lock and clears the set.
    void reset_after_fork() noexcept;

    mutable common::spin_mutex   m_mutex;
    std::unordered_set<pid_type> m_tids;
};

/// Sets the calling thread state to Internal for the lifetime of the object. Does not
/// register the thread in any list.
class internal_thread_scope
{
public:
    internal_thread_scope();
    ~internal_thread_scope() = default;

    internal_thread_scope(const internal_thread_scope&)            = delete;
    internal_thread_scope& operator=(const internal_thread_scope&) = delete;
    internal_thread_scope(internal_thread_scope&&)                 = delete;
    internal_thread_scope& operator=(internal_thread_scope&&)      = delete;

private:
    state::thread::scoped_guard m_state;
};
}  // namespace rocprofsys::services::threads
