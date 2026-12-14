// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/threads/internal_thread_list.hpp"

namespace rocprofsys::services::threads
{
/**
 * @brief Told which application threads to start and stop working on.
 *
 * thread_monitor calls it from its own thread, never from the target thread, and only
 * for application threads: threads of the internal thread list are never published.
 * Both calls run while the monitor holds the rescan gate, so an implementation must not
 * create threads. No production code implements it yet; the CPU hardware counter service
 * is the first planned implementer.
 */
class thread_subscriber_interface
{
public:
    virtual ~thread_subscriber_interface() = default;

    /**
     * @brief An application thread that was not in the previous listing.
     * @param tid System TID. The thread may already be gone when this is called.
     * @note An exception from this call is not caught: it leaves thread_monitor::run_once
     *       and the monitor thread, so only a fatal failure may throw.
     */
    virtual void register_thread(pid_type tid) = 0;

    /**
     * @brief An application thread that is no longer listed.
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
