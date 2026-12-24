// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/posix/backend.hpp"
#include "logger/debug.hpp"
#include "services/threads/thread_registry.hpp"
#include "services/threads/types.hpp"

namespace rocprofsys::services::threads
{
/**
 * @brief Registers the calling thread as @p kind for the lifetime of the object.
 *
 * A throwing add_thread leaves nothing registered; the destructor removes the thread on
 * every exit path of the scope.
 *
 * Registers in every process state. The destructor does nothing on a thread other than
 * the one that registered (forked child).
 */
class scoped_thread_registration
{
public:
    scoped_thread_registration(thread_registry& registry, thread_kind kind)
    : m_registry{ registry }
    , m_tid{ backends::posix::backend::current_tid() }
    {
        m_registry.add_thread(m_tid, kind);
        LOG_DEBUG("Thread {} registered as {}", m_tid,
                  kind == thread_kind::application ? "application" : "internal");
    }

    ~scoped_thread_registration()
    {
        // reset_after_fork keeps the child's tid; removing the parent's would throw here.
        if(backends::posix::backend::current_tid() != m_tid)
        {
            return;
        }
        m_registry.remove_thread(m_tid);
        LOG_DEBUG("Thread {} unregistered", m_tid);
    }

    scoped_thread_registration(const scoped_thread_registration&)            = delete;
    scoped_thread_registration& operator=(const scoped_thread_registration&) = delete;
    scoped_thread_registration(scoped_thread_registration&&)                 = delete;
    scoped_thread_registration& operator=(scoped_thread_registration&&)      = delete;

private:
    thread_registry& m_registry;
    pid_type         m_tid;
};
}  // namespace rocprofsys::services::threads
