// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/posix/backend.hpp"
#include "common/spin_mutex.hpp"
#include "core/state.hpp"

#include <mutex>
#include <shared_mutex>
#include <span>
#include <unordered_set>

namespace rocprofsys::services::threads
{
using pid_type = backends::posix::backend::pid_type;

/// Holds the creation gate shared; the thread is in state Internal for the whole life
/// of the scope. Held by a creator of an internal thread from before the real
/// pthread_create until the child's TID is added. Many creators may hold it at once.
class [[nodiscard("the scope releases the gate when destroyed")]] creation_scope
{
public:
    explicit creation_scope(std::shared_mutex& gate);

private:
    state::thread::scoped_guard         m_state;
    std::shared_lock<std::shared_mutex> m_lock;
};

/// Holds the creation gate exclusive; the thread is in state Internal for the whole
/// life of the scope, also when the gate is not owned.
class [[nodiscard("the scope releases the gate when destroyed")]] rescan_scope
{
public:
    /// Blocks while any creation_scope lives.
    explicit rescan_scope(std::shared_mutex& gate);

    /// Does not block; owns_lock() is false when a creation is in flight.
    /// Not used in production yet: the monitor takes the blocking form. Kept for a
    /// rescanner that must skip a pass instead of waiting for creations.
    rescan_scope(std::shared_mutex& gate, std::try_to_lock_t);

    /// True when the scope owns the gate. Only meaningful for the try_to_lock form.
    [[nodiscard("ownership decides whether the rescan may proceed")]] bool owns_lock()
        const noexcept;

private:
    state::thread::scoped_guard         m_state;
    std::unique_lock<std::shared_mutex> m_lock;
};

/**
 * @brief Thread-safe set of system TIDs that must never be sampled.
 *
 * Two locks with separate jobs: `m_gate` orders creation of internal threads (shared)
 * against a sampler rescan (exclusive); `m_mutex` is a leaf lock protecting the set, so
 * `add()`, `remove()`, `contains()` and `prune_exited()` never wait on the gate.
 */
class internal_thread_list
{
public:
    /// Marks @p tid as never-sampled. Idempotent. Never touches the gate.
    void add(pid_type tid);

    /// Forgets @p tid. No-op if it is not in the list.
    void remove(pid_type tid);

    /// True when @p tid is in the list. Production readers today: thread_monitor (to
    /// classify a started thread) and pthread_create_gotcha (to classify a creator).
    /// Neither sampler consults it yet; that is a follow-up change. The list only
    /// records what a thread is; the caller decides what to do with it.
    [[nodiscard("the membership result must be used")]] bool contains(pid_type tid) const;

    /// Removes every listed TID that is not in @p live_tids. Other TIDs are untouched.
    void prune_exited(std::span<const pid_type> live_tids);

    /// Takes the gate shared. See creation_scope.
    [[nodiscard("the scope releases the gate when destroyed")]] creation_scope
    begin_creation() const;

    /// Takes the gate exclusive, blocking. See rescan_scope.
    [[nodiscard("the scope releases the gate when destroyed")]] rescan_scope
    begin_rescan() const;

    /// Non-blocking begin_rescan(). The scope does not own the gate when a creation
    /// is in flight. Not used in production yet; see rescan_scope.
    [[nodiscard("the scope releases the gate when destroyed")]] rescan_scope
    try_begin_rescan() const;

    /// Fork child only: re-initializes both locks and clears the set.
    void reset_after_fork() noexcept;

private:
    mutable std::shared_mutex    m_gate;
    mutable common::spin_mutex   m_mutex;
    std::unordered_set<pid_type> m_tids;
};

/// Process-wide list, never destroyed.
[[nodiscard("the list is the whole point")]] internal_thread_list&
get_internal_thread_list();

/// Marks the calling thread as internal for the lifetime of the object: its thread
/// state is Internal and its TID is in @p list.
class internal_thread_scope
{
public:
    explicit internal_thread_scope(internal_thread_list& list);
    ~internal_thread_scope();

    internal_thread_scope(const internal_thread_scope&)            = delete;
    internal_thread_scope& operator=(const internal_thread_scope&) = delete;
    internal_thread_scope(internal_thread_scope&&)                 = delete;
    internal_thread_scope& operator=(internal_thread_scope&&)      = delete;

private:
    state::thread::scoped_guard m_state;
    internal_thread_list*       m_list;
    pid_type                    m_tid;
};

/// Registers the calling thread in a list for its lifetime. Does not change the thread
/// state. Normal exit removes the entry; other exit paths are covered by
/// internal_thread_list::prune_exited().
class scoped_internal_thread
{
public:
    explicit scoped_internal_thread(internal_thread_list& list);
    ~scoped_internal_thread();

    scoped_internal_thread(const scoped_internal_thread&)            = delete;
    scoped_internal_thread& operator=(const scoped_internal_thread&) = delete;
    scoped_internal_thread(scoped_internal_thread&& other) noexcept;
    scoped_internal_thread& operator=(scoped_internal_thread&&) = delete;

private:
    internal_thread_list* m_list;  // non-owning; null after move
    pid_type              m_tid;
};
}  // namespace rocprofsys::services::threads
