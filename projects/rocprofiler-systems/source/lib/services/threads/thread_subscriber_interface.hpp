// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/threads/types.hpp"

namespace rocprofsys::services::threads
{
/**
 * @brief Told which application threads to start and stop working on.
 *
 * Both calls run on the target thread itself, after its TID is in the application list
 * (register_thread) and before it is removed (unregister_thread, the thread is still
 * alive). They run outside the list lock, only for application threads: internal
 * threads are never published. They must not add, remove or subscribe on the registry.
 * Implementations must be cheap and must not create threads; an adapter that needs
 * another thread owns the hop (for example by queueing to its own worker). Threads
 * already listed when the subscriber is added are told through register_thread on the
 * subscribing thread (thread_registry::subscribe).
 */
class thread_subscriber_interface
{
public:
    virtual ~thread_subscriber_interface() = default;

    /**
     * @brief The calling thread became an application thread.
     * @param tid System TID of the calling thread.
     * @note An exception from this call is not caught: it leaves the registering
     *       thread's start path, so only a fatal failure may throw.
     */
    virtual void register_thread(pid_type tid) = 0;

    /**
     * @brief The calling thread is about to leave the application list.
     * @param tid System TID. Called only for a TID that register_thread was called for.
     */
    virtual void unregister_thread(pid_type tid) noexcept = 0;

protected:
    thread_subscriber_interface()                                              = default;
    thread_subscriber_interface(const thread_subscriber_interface&)            = default;
    thread_subscriber_interface& operator=(const thread_subscriber_interface&) = default;
    thread_subscriber_interface(thread_subscriber_interface&&)                 = default;
    thread_subscriber_interface& operator=(thread_subscriber_interface&&)      = default;
};
}  // namespace rocprofsys::services::threads
