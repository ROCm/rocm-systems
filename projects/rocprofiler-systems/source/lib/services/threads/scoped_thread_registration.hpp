// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/posix/backend.hpp"
#include "core/state.hpp"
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
 * After the process is Finalized the scope does nothing: threads that start or exit after
 * Finalized are not registered or removed, because the state globals it uses are no
 * longer valid.
 */
class scoped_thread_registration
{
public:
    scoped_thread_registration(thread_registry& registry, thread_kind kind)
    : m_registry{ is_registry_usable() ? &registry : nullptr }
    , m_tid{ backends::posix::backend::current_tid() }
    {
        if(m_registry == nullptr)
        {
            return;
        }
        m_registry->add_thread(m_tid, kind);
        if(is_registry_usable())
        {
            LOG_DEBUG("Thread {} registered as {}", m_tid,
                      kind == thread_kind::application ? "application" : "internal");
        }
    }

    ~scoped_thread_registration()
    {
        if(m_registry == nullptr || !is_registry_usable())
        {
            return;
        }
        m_registry->remove_thread(m_tid);
        if(is_registry_usable())
        {
            LOG_DEBUG("Thread {} unregistered", m_tid);
        }
    }

    scoped_thread_registration(const scoped_thread_registration&)            = delete;
    scoped_thread_registration& operator=(const scoped_thread_registration&) = delete;
    scoped_thread_registration(scoped_thread_registration&&)                 = delete;
    scoped_thread_registration& operator=(scoped_thread_registration&&)      = delete;

private:
    // After finalization the statics behind state::thread::scoped and the logger are
    // destroyed.
    static bool is_registry_usable() noexcept
    {
        return state::process::get() < state::process::Finalized;
    }

    thread_registry* m_registry;
    pid_type         m_tid;
};
}  // namespace rocprofsys::services::threads
