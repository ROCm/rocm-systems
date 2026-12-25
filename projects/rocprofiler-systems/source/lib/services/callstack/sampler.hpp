// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file sampler.hpp
 * @brief CPU stack sampler for the application threads of the current process.
 *
 *   * One POSIX timer per application thread that the thread registry publishes;
 *     its signal handler copies the registers and the top of the stack into a
 *     per-thread ring.
 *   * One internal worker thread drains all rings and streams the raw
 *     snapshots, encoded on the wire format, to the sink of config::sink. The
 *     stacks are unwound in post-processing.
 *   * The worker attaches and detaches threads as the registry starts and ends
 *     them.
 *
 * This class is the HOT PATH. It does NO unwinding, NO symbol resolution and NO
 * user-facing filtering. All work is fixed-cost encode.
 *
 * Concurrency
 *   * The sink is called by the worker thread, and by stop() after it joined the
 *     worker. Readers of sink-owned state MUST call stop() first; the join in
 *     stop() synchronises-with subsequent reads.
 *   * Stats counters use std::atomic with relaxed ordering.
 *
 * The sampler owns the signal_capture and the streaming_pipeline (the per-sample
 * sink).
 */

#include "common/spin_mutex.hpp"
#include "services/callstack/signal_capture.hpp"
#include "services/callstack/streaming_pipeline.hpp"
#include "services/callstack/types.hpp"
#include "services/threads/thread_subscriber_interface.hpp"
#include "services/threads/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace rocprofsys::services::callstack
{

/**
 * @brief Per-thread CPU stack sampler.
 *
 * A subscriber of the thread registry: arms one signal timer per application
 * thread the registry publishes, and releases it when the thread ends. Drains
 * the snapshot rings on an internal worker thread.
 *
 * @note The instance is the HOT PATH. It performs no symbol resolution and no
 *       user-facing filtering.
 */
class sampler : public threads::thread_subscriber_interface
{
public:
    /**
     * @brief Sampler configuration.
     *
     * Passed by value to sampler at construction. Every member is required.
     */
    struct config
    {
        /**
         * Target per-thread sample rate in Hertz, at least k_min_sample_freq_hz; see
         * timer_period(). Each thread's timer measures wall time.
         */
        double sample_freq_hz = 0.0;

        /**
         * Streaming sink. The sampler passes every sample through
         * streaming_pipeline to it. The caller stores the data and bounds its
         * memory.
         */
        sink_fn sink;

        /** Registers each thread to sample, see on_attach_fn. */
        on_attach_fn on_attach;
    };

    /**
     * @brief Construct the sampler.
     *
     * Validates @p cfg. Does not arm any timer yet.
     *
     * @param cfg Configuration (see sampler::config).
     * @throws std::invalid_argument When sample_freq_hz is not finite or is below
     *         k_min_sample_freq_hz.
     * @throws std::system_error, std::logic_error As signal_capture::signal_capture().
     */
    explicit sampler(config cfg);

    /**
     * @brief Destructor.
     *
     * Stops the sampler if still running.
     */
    ~sampler();

    sampler(const sampler&)            = delete;
    sampler& operator=(const sampler&) = delete;
    sampler(sampler&&)                 = delete;
    sampler& operator=(sampler&&)      = delete;

    /**
     * @brief Tear down child-side state after fork().
     *
     * To be called in the forked child, whether the sampler runs or not.
     *
     * @note Drops the inherited timers and rings, the queued thread requests and the
     *       handle of the (gone) worker thread. Safe to call only from the child of a
     *       fork().
     */
    void on_child_fork() noexcept;

    /**
     * @brief Start the sampler.
     *
     * Spawns the internal worker thread. From then on the thread registry's
     * callbacks attach and detach threads. Idempotent (re-entry is a no-op).
     *
     * @throws std::system_error When the worker thread cannot be created. The
     *         sampler is rolled back to its pre-start state first: every
     *         attached thread is released and nothing more is written to
     *         the sink.
     */
    void start();

    /**
     * @brief Temporarily disable sample firing on every thread's timer.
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
     * @brief Whether the sampler is paused.
     * @return True if the sampler is currently paused.
     */
    [[nodiscard]] bool is_paused() const noexcept
    {
        return m_paused.load(std::memory_order_acquire);
    }

    /**
     * @brief Stop the sampler.
     *
     * Disarms every timer, joins the worker thread, performs one final
     * drain, flushes the streaming pipeline, and releases all rings.
     * Idempotent.
     *
     * @throws Whatever the sink throws. When the final drain throws, the run is
     *         released all the same and nothing more is written to the sink.
     */
    void stop();

    /**
     * @brief Queues an attach of @p tid; the worker arms its timer on its next turn.
     *
     * Called by the thread registry on the new thread itself. Only the main thread can
     * be reported by another one, when the profiler attaches to a running process.
     * Ignored while the sampler is not running.
     *
     * @param tid System TID of the thread to sample.
     */
    void register_thread(threads::pid_type tid) override;

    /**
     * @brief Queues a detach of @p tid; the worker drains the thread's ring and
     *        releases its timer after its next drain.
     *
     * Called by the thread registry on the ending thread itself. Ignored while the
     * sampler is not running. A std::bad_alloc from the queue ends the process.
     *
     * @param tid System TID of the calling thread.
     */
    void unregister_thread(threads::pid_type tid) noexcept override;

    // ----- stats (callable any time) ---------------------------------------
    // Each counts the current run, or the last one after stop(); start() resets them.

    /**
     * @brief Total samples the worker drained.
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
     * @brief Threads that got a timer during the run.
     *
     * Each thread counts once, also after it ended and was detached. Threads whose
     * attach failed are in failed_attaches() instead.
     *
     * @return Count for the current or last run.
     */
    [[nodiscard]] std::uint64_t attached_threads() const noexcept
    {
        return m_attached_threads.load(std::memory_order_relaxed);
    }

    /**
     * @brief Internal failures swallowed by the streaming pipeline.
     *
     * Counts errors (a failed first module list) that the pipeline
     * absorbs to keep the sampler alive. Distinct from
     * lost_samples(), which only counts samples lost to a full signal ring.
     *
     * The final value of the last run stays readable after stop().
     *
     * @return Cumulative internal-error count, 0 before the first start().
     */
    [[nodiscard]] std::uint64_t streaming_internal_errors() const noexcept
    {
        const std::lock_guard<std::mutex> lock(m_state_mutex);
        return m_streaming ? m_streaming->internal_errors()
                           : m_final_stream_stats.internal_errors;
    }

    /**
     * @brief Threads whose timer could not be created.
     *
     * A failed attach (no memory for the ring, a full ring table, a failed
     * timer_create()) leaves that thread unsampled; it is not retried. A thread that
     * ended before its attach is not a failure. The worker logs the first failure and
     * keeps running.
     *
     * @return Cumulative failure count.
     */
    [[nodiscard]] std::uint64_t failed_attaches() const noexcept
    {
        return m_failed_attaches.load(std::memory_order_relaxed);
    }

    /**
     * @brief Whether the worker thread stopped on an exception.
     *
     * Once true, no more samples are drained until stop().
     *
     * @return True if the worker died.
     */
    [[nodiscard]] bool worker_failed() const noexcept
    {
        return m_worker_failed.load(std::memory_order_acquire);
    }

    /// The pipeline's counters of the last run. Call after stop().
    [[nodiscard]] streaming_pipeline::stats final_stream_stats() const noexcept
    {
        return m_final_stream_stats;
    }

private:
    /**
     * Drain m_capture once into m_streaming.
     *
     * The stat counters are bumped inside streaming_pipeline (a concrete
     * sink), and signal_capture's per-sample loop calls it directly, so
     * per-sample dispatch stays inlinable - no std::function thunk on the
     * hot path.
     */
    void drain_once();

    /// m_streaming of the running sampler.
    [[nodiscard]] streaming_pipeline& open_stream();

    // Part of stop(): drops the requests that the worker has not applied.
    void discard_requests() noexcept;

    // Part of stop(), under m_state_mutex: finalizes or abandons m_streaming and keeps
    // its counters.
    void end_stream(bool worker_failed);

    streaming_pipeline::config build_streaming_config();

    void rollback_start() noexcept;

    enum class request_kind
    {
        attach,
        detach,
    };

    /// A thread start or end, queued by the registry's callbacks for the worker.
    struct thread_request
    {
        threads::pid_type tid  = 0;
        request_kind      kind = request_kind::attach;
        // Attach only: see signal_capture::attach_tid().
        std::uint64_t stack_end = 0;
    };

    void push_request(const thread_request& request);

    // Worker only: applies the queued requests after a drain. A detach drains the
    // thread's ring once more, for the samples that arrived since.
    void apply_thread_requests();
    void attach_thread(const thread_request& request);
    void on_attach_failure(threads::pid_type tid, const std::exception& error);

    // ----- worker thread (hot path; no allocations per sample) -------------
    void worker_loop() noexcept;

    config                            m_cfg;
    signal_capture                    m_capture;
    std::optional<streaming_pipeline> m_streaming;
    streaming_pipeline::stats         m_final_stream_stats{};
    std::thread                       m_worker;
    std::atomic<bool>                 m_running{ false };
    std::atomic<bool>                 m_paused{ false };
    std::atomic<bool>                 m_shutdown{ false };
    std::atomic<std::size_t>          m_total{ 0 };
    std::atomic<std::size_t>          m_lost{ 0 };
    std::atomic<std::uint64_t>        m_attached_threads{ 0 };
    std::atomic<std::uint64_t>        m_failed_attaches{ 0 };
    std::atomic<bool>                 m_worker_failed{ false };
    // Worker only: the first failed attach is logged, the others are only counted.
    bool m_attach_failure_logged = false;
    // Guards m_capture topology and m_streaming lifetime between the worker's
    // attaches and detaches and caller-thread pause/resume/stats/stop.
    mutable std::mutex m_state_mutex;
    // Guards m_requests and the m_running check of the registry's callbacks.
    common::spin_mutex          m_requests_mutex;
    std::vector<thread_request> m_requests;
};

}  // namespace rocprofsys::services::callstack
