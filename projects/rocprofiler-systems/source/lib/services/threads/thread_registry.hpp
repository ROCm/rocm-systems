// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/spin_mutex.hpp"
#include "services/threads/thread_subscriber_interface.hpp"
#include "services/threads/types.hpp"

#include <memory>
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
 * A second lock makes each add, remove and subscribe, including its subscriber calls,
 * one step relative to the others. A subscriber call must therefore not call add_thread,
 * remove_thread or subscribe.
 *
 * Subscribers are told about application threads only, on the calling thread and outside
 * the list lock: register_thread after the TID is listed, unregister_thread before it
 * is removed. The registry does not own them: one that no longer exists is dropped, and
 * one that exists is kept alive for the duration of a call.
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

    /**
     * @brief Lists the main thread of the process as application unless already listed.
     *
     * May be called from any thread; subscribers are then told on that thread.
     */
    void register_main_thread();

    /// True when @p tid is in either list.
    [[nodiscard("the membership result must be used")]] bool contains(pid_type tid) const;

    /// True when @p tid is in the internal list.
    [[nodiscard("the membership result must be used")]] bool is_internal(
        pid_type tid) const;

    /**
     * @brief Adds @p subscriber for as long as it exists, then calls its register_thread
     * for every application thread already listed, in TID order, on the calling thread.
     *
     * Safe while other threads are added or removed: each listed thread is reported once,
     * and its removal waits for the report.
     * @throws std::bad_weak_ptr when @p subscriber no longer exists.
     */
    void subscribe(std::weak_ptr<thread_subscriber_interface> subscriber);

    /**
     * @brief Fork child only: rebuilds both lists and keeps only @p forking_tid.
     *
     * The sets are rebuilt, never read, because a thread that no longer exists may have
     * left them torn. @p forking_tid is re-added with the kind it was added with on its
     * own thread; when none is recorded both lists stay empty. Subscribers are dropped
     * and not called: they hold state of the parent that the child must not touch.
     */
    void reset_after_fork(pid_type forking_tid) noexcept;

    /// Readable listing of both sets, for logs and test failures.
    [[nodiscard("the dump is the whole point")]] std::string dump() const;

private:
    // The subscribers that still exist, kept alive by the result; drops the others.
    std::vector<std::shared_ptr<thread_subscriber_interface>> live_subscribers();

    // Held across a list change and its subscriber calls; taken before m_mutex.
    common::spin_mutex                                      m_publish_mutex;
    mutable common::spin_mutex                              m_mutex;
    std::unordered_set<pid_type>                            m_internal;
    std::unordered_set<pid_type>                            m_application;
    std::vector<std::weak_ptr<thread_subscriber_interface>> m_subscribers;
};

/// Process-wide registry, never destroyed.
[[nodiscard("the registry is the whole point")]] thread_registry&
get_thread_registry();
}  // namespace rocprofsys::services::threads
