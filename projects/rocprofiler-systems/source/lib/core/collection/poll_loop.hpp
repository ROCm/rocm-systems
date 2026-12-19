// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <latch>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

namespace rocprofsys::collection
{
/** Longest interval kept; a longer one is clamped to it so the tick arithmetic cannot
 * overflow (about 73 years). */
inline constexpr std::chrono::nanoseconds k_max_poll_interval =
    std::chrono::nanoseconds::max() / 4;

/** The first point of the grid `start + n * interval` after `now`, for a tick that was
 * due at `due` (`now >= due`). Missed ticks are skipped, so a slow callback does not
 * make the grid drift. */
[[nodiscard]] constexpr std::chrono::steady_clock::time_point
next_tick(std::chrono::steady_clock::time_point due,
          std::chrono::steady_clock::time_point now,
          std::chrono::nanoseconds              interval) noexcept
{
    return due + interval * ((now - due) / interval + 1);
}

/** Owns one thread that calls one callback every interval until stopped, and schedules
 * the next tick. */
class poll_loop
{
public:
    /** Gets the timeline time (ns) of the tick. @return false to end the loop (the
     * thread exits). */
    using callback = std::function<bool(std::uint64_t timeline_ns)>;
    /** Runs once on the new thread before its first tick; a throw ends the loop. */
    using thread_start = std::function<void()>;

    /** @param name used in the one log line written when the callback throws */
    explicit poll_loop(std::string name);
    ~poll_loop();

    poll_loop(const poll_loop&)            = delete;
    poll_loop& operator=(const poll_loop&) = delete;
    poll_loop(poll_loop&&)                 = delete;
    poll_loop& operator=(poll_loop&&)      = delete;

    /** Starts the thread; on_start (may be empty) runs on it first, then the first tick
     * is immediate. An interval above k_max_poll_interval is clamped to it. Once per
     * poll_loop; not thread-safe against another start() or stop().
     * @throws std::logic_error on a second call
     * @throws std::invalid_argument when interval <= 0 */
    void start(std::chrono::nanoseconds interval, callback func,
               thread_start on_start = {});

    /** request_stop + join; no-op if not started. Called on the thread itself (a
     * callback that finalizes): request_stop + detach, no join. */
    void stop();

private:
    void run(const std::stop_token& token, std::chrono::nanoseconds interval);

    /** Calls func(). A throw is logged. @return func()'s result; false when it threw */
    template <typename Fn>
    [[nodiscard]] bool guarded(Fn&& func) const noexcept;

    /** Logs that the loop ended; never throws. */
    void log_stopped(std::string_view reason) const noexcept;

    std::string  m_name;
    callback     m_callback;
    thread_start m_on_start;
    bool         m_started = false;
    /** Synchronizes the thread start: the new thread waits on this before running
     * on_start and the first tick, ensuring start() has assigned m_thread. This
     * prevents a data race if a callback calls stop() on its own thread. */
    std::latch m_ready{ 1 };
    /** Last member: the thread uses the members above. */
    std::jthread m_thread;
};
}  // namespace rocprofsys::collection
