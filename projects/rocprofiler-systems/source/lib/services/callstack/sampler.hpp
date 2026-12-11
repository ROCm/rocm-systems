// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file sampler.hpp
 * @brief Online CPU stack recorder for ALL threads of the current process.
 *
 *   * One POSIX timer per tid in /proc/self/task; its signal handler copies
 *     the registers and the top of the stack into a per-thread ring.
 *   * One internal worker thread drains all rings, unwinds each snapshot
 *     with libdwfl and streams the frame chains, encoded on the wire
 *     format, to a host-supplied sink (see config::streaming).
 *   * Periodic rescan of /proc/self/task picks up new threads.
 *
 * This class is the HOT PATH. It does NO symbol resolution, NO
 * user-facing filtering, and NO user callbacks during sampling.
 * All work is fixed-cost decode + encode.
 *
 * Concurrency
 *   * The worker thread is the only caller into the sink. Readers of
 *     sink-owned state MUST call stop() first; the join in stop()
 *     synchronises-with subsequent reads.
 *   * Stats counters use std::atomic with relaxed ordering.
 *
 * The sampler owns the signal trigger (triggers::i_trigger, via unique_ptr),
 * the DWARF unwinder the trigger drains against, and the streaming_pipeline
 * (the per-sample sink).
 */

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <variant>

#include <sys/types.h>

#include <cpu_snap/core/types.hpp>
#include <cpu_snap/sampling/logger.hpp>
#include <cpu_snap/sampling/streaming_pipeline.hpp>
#include <cpu_snap/sampling/thread_tracker.hpp>
#include <cpu_snap/sampling/triggers/i_trigger.hpp>
#include <cpu_snap/sampling/unwind/unwinder.hpp>

namespace rocprofsys::callstack
{

inline constexpr std::string_view k_cpu_snap_display_name =
    "experimental call-stack sampler";

/**
 * @brief Per-thread CPU stack recorder.
 *
 * Arms one signal timer per existing tid in /proc/self/task, drains
 * the snapshot rings on an internal worker thread, and rescans for
 * newly spawned threads.
 *
 * @note The instance is the HOT PATH. It performs no symbol resolution,
 *       no user-facing filtering, and invokes no callbacks during
 *       sampling.
 * @note A streaming sink is mandatory (see config::streaming::sink).
 */
class sampler
{
public:
    /**
     * @brief Signal/timer-backend attribute options.
     *
     * The backend arms one per-thread wall-time timer (SIGEV_THREAD_ID) delivering
     * a realtime signal; the handler snapshots regs + a bounded stack copy into a
     * preallocated per-thread ring, and the worker runs an off-handler DWARF unwind
     * to emit the full frame chain. Sampling is wall-time per thread (see
     * signal/backend.hpp for why the clock is not per-thread CPU-time).
     */
    struct signal_attr_options
    {
        /** Target per-thread sample rate in Hertz. Timer period = 1 / freq. */
        std::uint32_t sample_freq_hz = 0;
    };

    /**
     * @brief Thread-attach behavior.
     *
     * Controls which tids the recorder attaches to.
     */
    struct thread_attach_options
    {
        /**
         * Tids for which this returns true are never attached, and are detached
         * if already tracked. Called from the sampler's worker thread (and from
         * start()); may be empty.
         */
        std::function<bool(pid_t)> is_excluded;

        /**
         * Called before every thread listing + attach pass (start() and each
         * rescan); the returned object is held until the pass ends. Lets the
         * embedder block thread registration while the sampler decides which
         * tids to attach. May be empty.
         */
        std::function<std::shared_ptr<void>()> rescan_guard;
    };

    /**
     * @brief Streaming-pipeline options.
     */
    struct streaming_options
    {
        /**
         * Mandatory streaming sink. The recorder routes every sample
         * through cpu_snap::sampling::internal::streaming_pipeline -> sink
         * (host owns persistence and any memory bound).
         */
        ::cpu_snap::core::sink_fn sink;
    };

    /**
     * @brief Recorder configuration.
     *
     * Passed by value to sampler at construction. Designated init recommended.
     */
    struct config
    {
        thread_attach_options threads{};
        streaming_options     streaming{};
        signal_attr_options   signal{};

        /**
         * Log sink for the thread tracker's warnings (empty = not logged); see
         * cpu-snap's logger.hpp for the threading contract. Never called per sample
         * or from a signal handler. The sampler itself logs with LOG_*.
         */
        ::cpu_snap::sampling::log_sink logger{};
    };

    /**
     * @brief Construct the recorder.
     *
     * Validates @p cfg. Does not arm any timer yet.
     *
     * @param cfg Configuration (see sampler::config).
     * @throws std::invalid_argument When signal.sample_freq_hz is zero.
     */
    explicit sampler(config cfg);

    /**
     * @brief Destructor.
     *
     * Stops the recorder if still running and removes this instance
     * from the fork-handler registry.
     */
    ~sampler();

    sampler(const sampler&)            = delete;
    sampler& operator=(const sampler&) = delete;
    sampler(sampler&&)                 = delete;
    sampler& operator=(sampler&&)      = delete;

    /**
     * @brief Tear down child-side state after fork().
     *
     * Called in the forked child through internal::fork_registry once
     * the sampler is started.
     *
     * @note Closes inherited fds, unmaps inherited rings, detaches the
     *       (gone) worker thread handle. Safe to call only from the
     *       child of a fork().
     */
    void on_child_fork() noexcept;

    /**
     * @brief Start the recorder.
     *
     * Arms one signal timer per existing thread, spawns
     * the internal worker thread, and arms the rescan loop. Idempotent
     * (re-entry is a no-op).
     *
     * @throws cpu_snap::environment_error On a timer, signal or eventfd
     *         failure, or when /proc/self/task cannot be enumerated.
     * @throws cpu_snap::resource_error When a backend capacity is exhausted
     *         (e.g. the signal backend's tid table is full). On either, the
     *         recorder is rolled back to its pre-start state first: every
     *         attached thread is released and nothing more is written to
     *         the sink.
     */
    void start();

    /**
     * @brief Temporarily disable sample firing on every per-tid timer.
     *
     * The worker thread keeps running so there is no create/join cost,
     * but no new samples are taken until resume().
     * Idempotent; no-op when not running.
     */
    void pause() noexcept;

    /**
     * @brief Re-enable sample firing after pause().
     *
     * Idempotent; no-op when not running.
     */
    void resume() noexcept;

    /**
     * @brief Whether the recorder is paused.
     * @return True if the recorder is currently paused.
     */
    [[nodiscard]] bool is_paused() const noexcept
    {
        return m_paused.load(std::memory_order_acquire);
    }

    /**
     * @brief Stop the recorder.
     *
     * Disarms every timer, joins the worker thread, performs one final
     * drain, flushes the streaming pipeline, and releases all rings.
     * Idempotent.
     */
    void stop();

    // ----- stats (callable any time) ---------------------------------------

    /**
     * @brief Total samples the worker drained (including dropped).
     * @return Cumulative sample count.
     */
    [[nodiscard]] std::size_t total_samples() const noexcept
    {
        return m_total.load(std::memory_order_relaxed);
    }

    /**
     * @brief Samples lost to a full signal ring.
     * @return Cumulative lost-sample count.
     */
    [[nodiscard]] std::size_t lost_samples() const noexcept
    {
        return m_lost.load(std::memory_order_relaxed);
    }

    /**
     * @brief Number of currently-attached tids, or peak after stop().
     * @return Live tid count while running, peak after stop().
     */
    [[nodiscard]] std::size_t tracked_threads() const noexcept
    {
        const std::lock_guard<std::mutex> lk(m_state_mutex);
        const auto                        live = m_backend->tracked_tids();
        return live != 0 ? live : m_peak_tracked.load(std::memory_order_relaxed);
    }

    /**
     * @brief Internal failures swallowed by the streaming pipeline.
     *
     * Counts streaming-mode errors (bad_alloc, frame_trie cap) that the
     * pipeline absorbs to keep the recorder alive. Distinct from
     * lost_samples(), which only counts samples lost to a full signal ring.
     *
     * The final value of the last run stays readable after stop().
     *
     * @return Cumulative internal-error count, or 0 when not in streaming mode.
     */
    [[nodiscard]] std::uint64_t streaming_internal_errors() const noexcept
    {
        const std::lock_guard<std::mutex> lk(m_state_mutex);
        return m_streaming ? m_streaming->internal_errors()
                           : m_final_stream_stats.internal_errors;
    }

    /**
     * @brief Samples dropped by the streaming pipeline.
     *
     * Counts samples the pipeline discarded itself (frame_trie cap, internal
     * error). Cumulative for the run and still readable after stop().
     *
     * @return Cumulative dropped-sample count, or 0 when not in streaming mode
     *         or never started.
     */
    [[nodiscard]] std::uint64_t streaming_dropped_samples() const noexcept
    {
        const std::lock_guard<std::mutex> lk(m_state_mutex);
        return m_streaming ? m_streaming->dropped_samples()
                           : m_final_stream_stats.dropped_samples;
    }

    /**
     * @brief Samples whose DWARF unwind read stack memory outside the
     *        captured snapshot window.
     *
     * Those words come from the sampled process's live memory, which may
     * differ from the memory at sample time, so a high count relative to
     * total_samples() means parts of the stacks may be stale.
     * Cumulative for the sampler's lifetime and still readable after stop().
     * Counted over every sampled thread, so one thread with a deep stack (even
     * an idle one) raises it.
     *
     * @return Cumulative count.
     */
    [[nodiscard]] std::uint64_t unwinder_live_stack_samples() const noexcept
    {
        const auto* dwarf =
            std::get_if<::cpu_snap::sampling::unwind::dwarf_unwinder>(&m_unwinder);
        return dwarf != nullptr ? dwarf->live_stack_read_samples() : 0;
    }

    /**
     * @brief Rescan rounds or per-thread attaches that failed.
     *
     * A failed attach (fd/mmap/timer exhaustion, ...) skips that thread and is
     * retried on the next rescan; a failed /proc/self/task listing skips the
     * whole round. The worker keeps running in both cases.
     *
     * @return Cumulative failure count.
     */
    [[nodiscard]] std::uint64_t rescan_failures() const noexcept
    {
        return m_rescan_failures.load(std::memory_order_relaxed);
    }

    /**
     * @brief Whether the worker thread terminated on an unexpected exception.
     *
     * Once true, no more samples are drained until stop().
     *
     * @return True if the worker died.
     */
    [[nodiscard]] bool worker_failed() const noexcept
    {
        return m_worker_failed.load(std::memory_order_acquire);
    }

private:
    /**
     * Drain the backend once into m_streaming.
     *
     * The stat counters are bumped inside streaming_pipeline (a concrete
     * sink), and the backend's per-sample loop calls it directly, so
     * per-sample dispatch stays inlinable - no std::function thunk on the
     * hot path.
     */
    void drain_once();

    ::cpu_snap::sampling::internal::streaming_pipeline::config build_streaming_config();

    void                                rescan_threads();
    [[nodiscard]] pid_t                 excluded_tid() const noexcept;
    [[nodiscard]] std::shared_ptr<void> hold_rescan_guard() const;
    void                                rollback_start() noexcept;

    // ----- worker thread (hot path; no allocations per sample) -------------
    void worker_loop() noexcept;

    config                                                            m_cfg;
    ::cpu_snap::sampling::unwind::unwinder                            m_unwinder{};
    std::unique_ptr<::cpu_snap::sampling::triggers::i_trigger>        m_backend;
    std::optional<::cpu_snap::sampling::internal::streaming_pipeline> m_streaming;
    ::cpu_snap::sampling::internal::streaming_pipeline::stats m_final_stream_stats{};
    std::thread                                               m_worker;
    std::atomic<bool>                                         m_running{ false };
    std::atomic<bool>                                         m_paused{ false };
    std::atomic<bool>                                         m_shutdown{ false };
    std::atomic<std::size_t>                                  m_total{ 0 };
    std::atomic<std::size_t>                                  m_lost{ 0 };
    std::atomic<std::size_t>                                  m_peak_tracked{ 0 };
    std::atomic<pid_t>                                        m_worker_tid{ -1 };
    std::atomic<std::uint64_t>                                m_rescan_failures{ 0 };
    std::atomic<bool>                                         m_worker_failed{ false };
    // Guards m_backend topology, m_streaming lifetime and m_threads
    // between the worker's rescan and caller-thread pause/resume/stats/stop.
    mutable std::mutex                                            m_state_mutex;
    std::optional<::cpu_snap::sampling::internal::thread_tracker> m_threads;
};

}  // namespace rocprofsys::callstack
