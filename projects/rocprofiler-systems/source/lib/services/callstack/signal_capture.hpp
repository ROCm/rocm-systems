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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include <sys/types.h>
#include <time.h>

#include <cpu_snap/sampling/streaming_pipeline.hpp>
#include <cpu_snap/sampling/triggers/i_trigger.hpp>
#include <cpu_snap/sampling/triggers/signal/snapshot.hpp>
#include <cpu_snap/sampling/unwind/unwinder.hpp>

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
 *       reads by raw pointer, and kernel timer handles. The sampler owns it
 *       through a std::unique_ptr<i_trigger> and never moves the object.
 */
class signal_capture : public ::cpu_snap::sampling::triggers::i_trigger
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

    ~signal_capture() override;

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
     * @param tid Linux thread id to attach.
     * @throws std::system_error on timer_create failure other than the thread
     *         having already exited (silent no-op).
     * @throws std::runtime_error when the handler-readable tid table has no room
     *         for @p tid. Nothing is armed or tracked in either case.
     */
    void attach_tid(pid_t tid) override;

    /**
     * @brief Disarm and delete the timer for @p tid and retire its ring.
     * @param tid Linux thread id to detach.
     */
    void detach_tid(pid_t tid) noexcept override;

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
    [[nodiscard]] int wait(int timeout_ms) noexcept override;

    /** @brief Writes 1 to the wake eventfd that wait() polls. */
    void wake() noexcept override;

    /**
     * @brief Drain every per-thread ring once into @p pipeline.
     *
     * std::visits @p unw exactly once, then for each snapshot runs the
     * off-handler unwind over the retained GPRs + stack copy and emits the
     * full innermost-first frame chain. When the unwind yields zero frames (for
     * example a truncated stack copy), falls back to a single leaf-IP frame so no
     * sample is dropped. Per-ring lost (overflow) deltas are forwarded via
     * pipeline.on_lost.
     *
     * @param pipeline  Concrete per-sample sink owned by the driver.
     * @param unw       Sampler-owned unwinder.
     */
    void drain_into(::cpu_snap::sampling::internal::streaming_pipeline& pipeline,
                    ::cpu_snap::sampling::unwind::unwinder&             unw) override;

    /** @brief Disarm every per-thread timer (best-effort); rings stay allocated. */
    void disable_all() noexcept override;

    /** @brief Re-arm every per-thread timer at the configured frequency. */
    void enable_all() noexcept override;

    /**
     * @brief Disarm + delete every timer, retire every ring, drop the registry.
     *
     * Waits for handlers still inside a retired ring before freeing it. The
     * object stays usable afterwards: a later attach_tid arms again and the
     * handler resumes waking wait().
     *
     * In a forked child the object only holds the parent's state: close_all()
     * just drops it, and the process-wide registry is reset so a new one can be
     * constructed there.
     */
    void close_all() noexcept override;

    /**
     * @brief Whether @p tid is currently attached.
     * @param tid Linux thread id to query.
     * @return True if a timer is armed for @p tid.
     * @note Reads m_timers directly; call only from the sampler worker thread
     *       (the map's sole mutator), never concurrently with it.
     */
    [[nodiscard]] bool is_tracked(pid_t tid) const noexcept override
    {
        return m_timers.contains(tid);
    }

private:
    /** Arm @p timer at the configured frequency. */
    void arm_timer(timer_t timer) const noexcept;

    /** Per-attached-tid state (handler reads the ring*). */
    struct thread_state
    {
        timer_t                                                                timer{};
        std::unique_ptr<::cpu_snap::sampling::triggers::signal::snapshot_ring> ring;
        std::uint64_t forwarded_lost = 0;
    };

    std::uint32_t                           m_freq_hz;
    int                                     m_wake_fd    = -1;
    unsigned                                m_fork_epoch = 0;
    bool                                    m_armed      = true;
    std::unordered_map<pid_t, thread_state> m_timers;

    // Reused per-drain scratch for unwind() output; avoids a per-sample
    // allocation on the drain hot path.
    std::vector<std::uint64_t> m_frame_buf;

    /** A detached thread's ring, kept until no handler can still be writing to it. */
    struct retired_ring
    {
        std::unique_ptr<::cpu_snap::sampling::triggers::signal::snapshot_ring> ring;
        pid_t                                                                  tid;
        std::size_t                                                            slot;
    };

    /** Whether a fork happened since construction; the object then only holds the
     * parent's state. */
    [[nodiscard]] bool stale() const noexcept;

    /** Unpublish @p tid's ring from the handler table and park it for reclaiming. */
    void retire_ring(
        pid_t tid, std::unique_ptr<::cpu_snap::sampling::triggers::signal::snapshot_ring>
                       ring) noexcept;

    /** Free every retired ring whose table slot no handler is inside any more. */
    void reclaim_retired() noexcept;

    std::vector<retired_ring> m_retired;
};

}  // namespace rocprofsys::services::callstack
