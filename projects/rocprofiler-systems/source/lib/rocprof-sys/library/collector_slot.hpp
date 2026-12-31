// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/collection/fork_gate.hpp"

#include <memory>
#include <mutex>
#include <utility>

namespace rocprofsys::process_sampler
{
/** Holds the process's current collector: it can be replaced, but not while a fork is
 * in progress, and a replacement starts paused when a pause is pending.
 *
 * Template parameter Bundle must have a collector() method that returns an object with
 * pause(), resume(), before_fork(), and after_fork() methods.
 */
template <typename Bundle>
class collector_slot
{
public:
    collector_slot() = default;

    collector_slot(const collector_slot&)            = delete;
    collector_slot& operator=(const collector_slot&) = delete;
    collector_slot(collector_slot&&)                 = delete;
    collector_slot& operator=(collector_slot&&)      = delete;

    ~collector_slot() = default;

    /** Replace the current bundle with the next one and return the previous one. The
     * previous bundle is destroyed after the lock is released. Waits while a fork is
     * in progress. If a pause is pending and the new bundle is non-null, it is
     * immediately paused.
     */
    std::unique_ptr<Bundle> replace(std::unique_ptr<Bundle> next)
    {
        const collection::fork_gate::poll_pass pass{
            m_gate, collection::fork_gate::poll_pass::k_wait
        };

        std::unique_ptr<Bundle> previous;
        {
            const std::lock_guard lock(m_collector_mutex);
            previous = std::exchange(m_bundle, std::move(next));

            if(m_paused && m_bundle)
            {
                m_bundle->collector().pause();
            }
        }

        return previous;
    }

    /** Set pause flag and pause the current collector if it exists. */
    void pause()
    {
        const std::lock_guard lock(m_collector_mutex);
        m_paused = true;
        if(m_bundle)
        {
            m_bundle->collector().pause();
        }
    }

    /** Clear pause flag and resume the current collector if it exists. */
    void resume()
    {
        const std::lock_guard lock(m_collector_mutex);
        m_paused = false;
        if(m_bundle)
        {
            m_bundle->collector().resume();
        }
    }

    /** Count a fork and wait until no replacement is in progress. The collector's
     * before_fork() is called outside any lock. */
    void before_fork()
    {
        m_gate.begin_fork();

        Bundle* bundle = nullptr;
        {
            const std::lock_guard lock(m_collector_mutex);
            bundle = m_bundle.get();
        }
        if(bundle != nullptr)
        {
            bundle->collector().before_fork();
        }
    }

    /** Call after_fork() on the current collector outside any lock, then uncount
     * the fork. */
    void after_fork()
    {
        Bundle* bundle = nullptr;
        {
            const std::lock_guard lock(m_collector_mutex);
            bundle = m_bundle.get();
        }
        if(bundle != nullptr)
        {
            bundle->collector().after_fork();
        }

        m_gate.end_fork();
    }

    /** Return a pointer to the current bundle. The pointer remains valid as long as
     * replace() is not called, which the owner guarantees by calling it only from its
     * serialized lifecycle code. */
    [[nodiscard]] Bundle* get()
    {
        const std::lock_guard lock(m_collector_mutex);
        return m_bundle.get();
    }

private:
    std::mutex              m_collector_mutex;
    std::unique_ptr<Bundle> m_bundle;
    collection::fork_gate   m_gate;
    bool                    m_paused = false;
};
}  // namespace rocprofsys::process_sampler
