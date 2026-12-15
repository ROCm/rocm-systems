// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/spin_mutex.hpp"
#include "services/threads/types.hpp"

#include <unordered_set>

namespace rocprofsys::services::threads
{
/**
 * @brief Thread-safe set of system TIDs of application threads.
 *
 * A plain set behind a leaf lock: it makes no decision. thread_registry decides what
 * may be added or removed and serialises both lists.
 */
class application_thread_list
{
public:
    /// Inserts @p tid. Returns false when it was already listed.
    bool add(pid_type tid);

    /// Erases @p tid. Returns false when it was not listed.
    bool remove(pid_type tid);

    /// True when @p tid is listed.
    [[nodiscard("the membership result must be used")]] bool contains(pid_type tid) const;

    /// Fork child only: re-initializes the lock and clears the set.
    void reset_after_fork() noexcept;

    /// The listed TIDs, unordered.
    [[nodiscard("the snapshot is the whole point")]] std::unordered_set<pid_type>
    snapshot() const;

private:
    mutable common::spin_mutex   m_mutex;
    std::unordered_set<pid_type> m_tids;
};
}  // namespace rocprofsys::services::threads
