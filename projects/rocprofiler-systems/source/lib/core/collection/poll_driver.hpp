// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/collection/fork_gate.hpp"
#include "core/collection/poll_loop.hpp"
#include "core/collection/source_options.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <thread>

namespace rocprofsys::collection
{
/** The lifecycle of a source that polls: one thread that calls `poll` every interval,
 * and the pause, fork and duration rules around each call. A polling source holds one
 * as a member and forwards its source_interface calls to it. */
class poll_driver
{
public:
    /** Reads the devices and writes their samples. A throw ends the polling. */
    using poll_fn = std::function<void(std::uint64_t timeline_ns)>;

    /** @param name the source's name: thread name and log lines
     * @param poll called on the poll thread only */
    poll_driver(std::string name, source_options options, poll_fn poll);

    /** Starts the poll thread; it runs options.on_thread_start first, inside a fork pass
     * that waits for a fork in progress (a child forked meanwhile would inherit any
     * lock it holds). The duration counts from here.
     * @throws std::invalid_argument when the interval <= 0 */
    void start();

    void pause() noexcept;
    void resume() noexcept;

    /** Waits for the poll in progress; ticks are skipped until after_fork(). On the poll
     * thread itself (a poll that forks) it does not wait for its own poll. Nests. */
    void before_fork();
    void after_fork();

    /** Stops the poll thread.
     * @return false when called on the poll thread itself: poll() is still on the
     * stack, so the caller must not drop what it uses */
    [[nodiscard]] bool stop();

    /** One tick; public so it can be tested without a thread.
     * Order: duration over -> end; poll timestamp is read first, then fork and pause
     * flags are checked. sample_collector::pause() sets the pause time after all sources
     * are paused, so a tick that saw "not paused" has a timestamp before the pause gap.
     * @return false to end the loop */
    [[nodiscard]] bool tick(std::uint64_t timeline_ns);

private:
    void init_thread();

    std::string       m_name;
    source_options    m_options;
    poll_fn           m_poll;
    fork_gate         m_gate;
    std::atomic<bool> m_paused{ false };
    /** Timeline ns; set by start(). */
    std::uint64_t m_deadline_ns = std::numeric_limits<std::uint64_t>::max();
    /** Set at poll-thread start. */
    std::atomic<std::thread::id> m_poll_thread;
    /** Last member: its thread uses the members above. */
    poll_loop m_poll_loop;
};
}  // namespace rocprofsys::collection
