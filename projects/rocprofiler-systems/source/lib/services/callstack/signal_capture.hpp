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
 * and wakes the worker via an eventfd when the ring fills up. The worker drains
 * the rings off-handler.
 *
 * Clock: the timers run on CLOCK_MONOTONIC (wall time), so a sampled thread is
 * interrupted at the sample rate even while it sleeps. A blocking host syscall
 * (poll, epoll_wait, nanosleep, ...) in such a thread returns EINTR once per
 * tick, because SA_RESTART does not cover them; hosts must retry on EINTR (as
 * robust code does anyway). The handler stamps the samples with
 * CLOCK_BOOTTIME.
 *
 * drain_into runs the off-handler unwind over the snapshot's saved GPRs
 * + stack copy + stack base and emits the full innermost-first frame chain; a
 * snapshot whose unwind yields nothing falls back to a single leaf-IP frame so
 * no sample is dropped.
 *
 * Declarations only; the async-signal-safety-critical bodies (the handler, the
 * timer arming, the ucontext access) live in signal_capture.cpp.
 *
 * x86_64.
 */

#include "services/callstack/dwarf_unwinder.hpp"
#include "services/callstack/ring_table.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/snapshot_ring.hpp"
#include "services/callstack/streaming_pipeline.hpp"
#include "services/callstack/unwind_mode.hpp"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include <sys/types.h>
#include <time.h>

namespace rocprofsys::services::callstack
{

/**
 * @brief Captures call stacks with per-thread timers + a signal handler.
 *
 * Owns one timer and one snapshot ring per attached tid, and the eventfd the
 * handler posts to wake wait(). The process-wide signal handler is installed once
 * on first construction.
 *
 * @note Not movable/copyable: it owns the per-tid ring registry the handler
 *       reads by raw pointer, and kernel timer handles.
 */
class signal_capture
{
public:
    /**
     * @brief Installs the signal handler; samples nothing until attach_tid().
     *
     * Installs the process-wide signal handler, opens the wake eventfd, and
     * registers this object as the active sink the handler publishes into. The
     * previous disposition of the signal is restored by the destructor.
     *
     * @param freq_hz Per-thread sample frequency in Hz, > 0. Timer period = 1 / freq_hz.
     * @throws std::system_error If the eventfd cannot be created, the signal
     *         handler cannot be installed, or the host already installed its own
     *         handler (or SIG_IGN) for the capture signal (EBUSY).
     * @throws std::logic_error If another signal_capture is already active
     *         (the process-wide handler routes to one of them at a time).
     */
    explicit signal_capture(std::uint32_t freq_hz);

    ~signal_capture();

    signal_capture(const signal_capture&)            = delete;
    signal_capture& operator=(const signal_capture&) = delete;
    signal_capture(signal_capture&&)                 = delete;
    signal_capture& operator=(signal_capture&&)      = delete;

    /**
     * @brief Create and arm a per-thread timer + snapshot ring for @p tid.
     *
     * Allocates the per-thread ring (off the signal path), publishes it into the
     * handler-readable registry, then creates a timer with SIGEV_THREAD_ID
     * targeting @p tid and arms it at the configured frequency. No-op if @p tid is
     * already attached.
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
     * @brief Disarm and delete the timer for @p tid and retire its ring.
     * @param tid Linux thread id to detach.
     */
    void detach_tid(pid_t tid) noexcept;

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
     * For each snapshot runs the off-handler unwind over the retained GPRs + stack copy
     * and emits the full innermost-first frame chain. When the unwind yields zero frames
     * (for example a truncated stack copy), falls back to a single leaf-IP frame so no
     * sample is dropped. Per-ring lost (overflow) deltas are forwarded via
     * pipeline.on_lost.
     *
     * @param pipeline  Concrete per-sample sink owned by the driver.
     * @param unwinder  Sampler-owned unwinder; unused with unwind_mode::snapshot.
     * @param mode      Whether the samples are unwound here, written as raw
     *                  snapshots, or both.
     */
    void drain_into(streaming_pipeline& pipeline, dwarf_unwinder* unwinder,
                    unwind_mode mode);

    /** @brief Disarm every per-thread timer (best-effort); rings stay allocated. */
    void disable_all() noexcept;

    /** @brief Re-arm every per-thread timer at the configured frequency. */
    void enable_all() noexcept;

    /**
     * @brief Disarm + delete every timer, retire every ring, drop the registry.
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
     * @param tid Linux thread id to query.
     * @return True if a timer is armed for @p tid.
     * @note Reads m_timers directly; call only from the sampler worker thread
     *       (the map's sole mutator), never concurrently with it.
     */
    [[nodiscard]] bool is_tracked(pid_t tid) const noexcept
    {
        return m_timers.contains(tid);
    }

private:
    /** Unwind @p snap and pass its frames to @p pipeline. */
    void unwind_into(streaming_pipeline& pipeline, dwarf_unwinder& unwinder, pid_t tid,
                     const snapshot& snap);

    /** Arm @p timer at the configured frequency. */
    void arm_timer(timer_t timer) const noexcept;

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

    std::uint32_t                           m_freq_hz;
    int                                     m_wake_fd = -1;
    bool                                    m_armed   = true;
    std::unordered_map<pid_t, thread_state> m_timers;

    // Reused per-drain scratch for unwind() output; avoids a per-sample
    // allocation on the drain hot path.
    std::vector<std::uint64_t> m_frame_buf;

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
