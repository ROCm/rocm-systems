// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/spin_mutex.hpp"
#include "services/threads/thread_subscriber_interface.hpp"
#include "services/threads/types.hpp"

#include <string>
#include <unordered_set>
#include <vector>

namespace rocprofsys::services::threads
{
/**
 * @brief The set of live threads, split into application and internal.
 *
 * Invariant: a TID is in at most one of the two lists. One lock serialises both, so a
 * check and the following change are atomic. A double add (to either list) or a remove
 * of an unknown TID throws std::logic_error; both are programming errors.
 *
 * Subscribers are told about application threads only, on the calling thread and outside
 * the registry lock: register_thread after the TID is listed, unregister_thread before it
 * is removed.
 */
class thread_registry
{
public:
    /**
     * @brief Lists @p tid as @p kind; an application TID is then published.
     * @throws std::logic_error when @p tid is already in either list.
     */
    void add_thread(pid_type tid, thread_kind kind);

    /**
     * @brief Unpublishes an application @p tid, then removes it from its list.
     * @throws std::logic_error when @p tid is in neither list.
     */
    void remove_thread(pid_type tid);

    /// True when @p tid is in either list.
    [[nodiscard("the membership result must be used")]] bool contains(pid_type tid) const;

    /// True when @p tid is in the internal list.
    [[nodiscard("the membership result must be used")]] bool is_internal(
        pid_type tid) const;

    /**
     * @brief Adds @p subscriber for the registry's life, then calls its register_thread
     * for every application thread already listed, in TID order, on the calling thread.
     *
     * Must not run while another thread is being added or removed: such a thread can be
     * missed or reported twice. @p subscriber must outlive the registry.
     */
    void subscribe(thread_subscriber_interface& subscriber);

    /**
     * @brief Fork child only: rebuilds both lists and keeps only @p forking_tid.
     *
     * The sets are rebuilt, never read, because a thread that no longer exists may have
     * left them torn. @p forking_tid is re-added with the kind it was added with on its
     * own thread; when none is recorded both lists stay empty. Subscribers are kept and
     * are not called.
     */
    void reset_after_fork(pid_type forking_tid) noexcept;

    /// Readable listing of both sets, for logs and test failures.
    [[nodiscard("the dump is the whole point")]] std::string dump() const;

private:
    std::vector<thread_subscriber_interface*> subscribers_snapshot() const;

    mutable common::spin_mutex                m_mutex;
    std::unordered_set<pid_type>              m_internal;
    std::unordered_set<pid_type>              m_application;
    std::vector<thread_subscriber_interface*> m_subscribers;
};

/// Process-wide registry, never destroyed.
[[nodiscard("the registry is the whole point")]] thread_registry&
get_thread_registry();
}  // namespace rocprofsys::services::threads
