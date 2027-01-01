// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file signal_capture.hpp
 * @brief Timer + signal call-stack capture.
 *
 * Arms one per-thread POSIX timer (timer_create with SIGEV_THREAD_ID) that
 * delivers a realtime signal to the target tid. A single process-wide signal
 * handler captures, async-signal-safely, the interrupted register state plus a
 * bounded copy of the user stack into a preallocated per-thread lock-free ring,
 * and wakes the worker via an eventfd when the ring is a quarter full. The worker drains
 * the rings off-handler.
 *
 * Clock: each timer measures the CPU time of its thread, in user and kernel mode. A
 * thread that sleeps or waits gets no signal, so its system call is not interrupted. The
 * kernel checks these timers once per scheduler tick (1 / CONFIG_HZ), so a thread gets
 * at most CONFIG_HZ samples per second, and a sample can be late. Each sample has the
 * CPU time since the previous one (snapshot::cpu_time_ns), read from the clock of the
 * thread. The handler stamps the samples with CLOCK_BOOTTIME.
 *
 * x86_64.
 */

#include "services/callstack/ring_table.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/snapshot_ring.hpp"
#include "services/callstack/streaming_pipeline.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include <sys/types.h>

namespace rocprofsys::services::callstack
{

/** @brief Lowest sample frequency in Hz: a technical limit, so that the period in
 * nanoseconds fits into 64 bits. */
inline constexpr double k_min_sample_freq_hz = 1.0e-9;

/**
 * @brief Period of the sample timers.
 *
 * Rounded up, so that it is never 0: that would turn a timer off without an error.
 *
 * @param freq_hz Finite sample frequency in Hz, at least k_min_sample_freq_hz.
 * @return 1 / freq_hz, rounded up to whole nanoseconds.
 */
[[nodiscard]] inline std::chrono::nanoseconds
timer_period(double freq_hz) noexcept
{
    constexpr double k_ns_per_second = 1.0e9;
    return std::chrono::nanoseconds{ static_cast<std::chrono::nanoseconds::rep>(
        std::ceil(k_ns_per_second / freq_hz)) };
}

/**
 * @brief Captures call stacks with per-thread timers + a signal handler.
 *
 * Owns one timer and one snapshot ring per attached tid, and the eventfd the
 * handler posts to wake wait().
 *
 * @note Not movable/copyable: it owns the rings that the handler reaches by raw
 *       pointer through the ring table, and kernel timer handles.
 */
class signal_capture
{
public:
    /**
     * @brief Installs the signal handler; samples nothing until attach_tid().
     *
     * The destructor restores the previous disposition of the signal.
     *
     * @param freq_hz Per-thread sample frequency in Hz, see timer_period().
     * @throws std::system_error If the eventfd cannot be created, the signal
     *         handler cannot be installed, or the application already installed its own
     *         handler (or SIG_IGN) for the capture signal (EBUSY).
     * @throws std::logic_error If another signal_capture is already active
     *         (the process-wide handler routes to one of them at a time).
     */
    explicit signal_capture(double freq_hz);

    ~signal_capture();

    signal_capture(const signal_capture&)            = delete;
    signal_capture& operator=(const signal_capture&) = delete;
    signal_capture(signal_capture&&)                 = delete;
    signal_capture& operator=(signal_capture&&)      = delete;

    /**
     * @brief Create and arm a per-thread timer + snapshot ring for @p tid.
     *
     * No-op if @p tid is already attached.
     *
     * @param tid       Linux thread id to attach.
     * @param stack_end First address above the thread's stack: a copy ends there. 0 if
     *                  unknown: then it ends at the first page that cannot be read.
     * @throws std::system_error on timer_create failure other than the thread
     *         having already exited (silent no-op).
     * @throws std::runtime_error when the ring table has no free slot
     *         for @p tid. Nothing is armed or tracked in either case.
     */
    void attach_tid(pid_t tid, std::uint64_t stack_end);

    /**
     * @brief Drain the ring of @p tid into @p pipeline, then delete its timer and
     *        retire the ring. No-op for a thread that is not attached.
     * @param tid Linux thread id to detach.
     * @param pipeline Takes the samples that the ring still holds, and its lost count.
     * @throws Whatever the sink of @p pipeline throws; @p tid then stays attached.
     */
    void detach_tid(pid_t tid, streaming_pipeline& pipeline);

    /**
     * @brief Block up to @p timeout_ms for the handler to post a wake.
     *
     * Blocks on the wake eventfd via poll(). The handler posts it only when a
     * thread's ring crosses a quarter of its capacity, so a ring that fills
     * more slowly is collected by the caller's timeout: poll at a period well
     * below the time a ring takes to fill. Returns promptly so the worker drains and
     * can shut down cleanly.
     *
     * @param timeout_ms Max time to block, ms. 0 polls, -1 blocks forever.
     * @return 1 if woken (data likely pending), 0 on timeout / EINTR, -1 on error.
     */
    [[nodiscard]] int wait(int timeout_ms) noexcept;

    /** @brief Writes 1 to the wake eventfd that wait() polls. */
    void wake() noexcept;

    /**
     * @brief Drain every per-thread ring once into @p pipeline.
     *
     * Writes each snapshot, after the modules loaded up to its time. Per-ring lost
     * (overflow) deltas are forwarded via pipeline.on_lost.
     */
    void drain_into(streaming_pipeline& pipeline);

    /** @brief Disarm every per-thread timer (best-effort); rings stay allocated. */
    void disable_all() noexcept;

    /** @brief Re-arm every per-thread timer at the configured frequency. No sample has
     * the CPU time that a thread used while its timer was off. */
    void enable_all() noexcept;

    /**
     * @brief Disarm + delete every timer and retire every ring.
     *
     * Waits for handlers still inside a retired ring before freeing it. The
     * object stays usable afterwards: a later attach_tid arms again and the
     * handler resumes waking wait().
     */
    void close_all() noexcept;

    /**
     * @brief Drop the parent's timers and rings in a forked child.
     *
     * Deletes no timer: a child does not inherit them. Safe to call only in the child
     * of a fork().
     */
    void on_child_fork() noexcept;

    /**
     * @brief Whether @p tid is currently attached.
     * @note Reads m_timers directly; call only from the sampler worker thread
     *       (the map's sole mutator), never concurrently with it.
     */
    [[nodiscard]] bool is_tracked(pid_t tid) const noexcept
    {
        return m_timers.contains(tid);
    }

private:
    /** Per-attached-tid state (handler reads the ring*). */
    struct thread_state
    {
        timer_t                        timer{};
        std::unique_ptr<snapshot_ring> ring;
        ring_table::ticket             ticket;
        std::uint64_t                  forwarded_lost = 0;
        // Last snapshot written for the thread; made on the first one.
        std::unique_ptr<snapshot_window> window;
    };

    /** Arm the timer of @p tid at the configured frequency. Its next sample counts the
     * CPU time from here on. */
    void arm_timer(pid_t tid, const thread_state& thread) const noexcept;

    std::chrono::nanoseconds                m_period;
    int                                     m_wake_fd = -1;
    bool                                    m_armed   = true;
    std::unordered_map<pid_t, thread_state> m_timers;

    // Part of attach_tid(): allocates the thread's ring and publishes it in the ring
    // table. Throws with nothing published.
    static void publish_ring(thread_state& thread, std::uint64_t stack_end);

    // Part of attach_tid(): creates the timer that signals @p tid. When that fails it
    // retires the ring, and returns false for a thread that has ended, else throws.
    [[nodiscard]] bool create_timer(pid_t tid, thread_state& thread);

    // Part of drain_into(): writes the snapshots of one ring. @p modules_known_at is the
    // time up to which the stream's module list is complete.
    static void drain_ring(pid_t tid, thread_state& thread, streaming_pipeline& pipeline,
                           std::uint64_t& modules_known_at);

    // Part of drain_into(): passes on the samples that the ring lost since the last call.
    static void forward_lost(thread_state& thread, streaming_pipeline& pipeline) noexcept;

    /** A detached thread's ring, kept until no handler can still be writing to it. */
    struct retired_ring
    {
        std::unique_ptr<snapshot_ring> ring;
        ring_table::ticket             ticket;
    };

    /** Make @p ticket invalid for the handler and park its ring for reclaiming. */
    void retire_ring(ring_table::ticket             ticket,
                     std::unique_ptr<snapshot_ring> ring) noexcept;

    /** Free every retired ring that no handler is inside any more. */
    void reclaim_retired() noexcept;

    std::vector<retired_ring> m_retired;
};

}  // namespace rocprofsys::services::callstack
