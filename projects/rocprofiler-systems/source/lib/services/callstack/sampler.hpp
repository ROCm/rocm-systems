// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file sampler.hpp
 * @brief Online CPU stack recorder for the application threads of the current process.
 *
 *   * One POSIX timer per application thread that the thread registry publishes;
 *     its signal handler copies the registers and the top of the stack into a
 *     per-thread ring.
 *   * One internal worker thread drains all rings, unwinds each snapshot
 *     with libdwfl and streams the frame chains, encoded on the wire
 *     format, to a host-supplied sink (see config::sink).
 *   * The worker attaches and detaches threads as the registry starts and ends
 *     them.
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

#include "common/spin_mutex.hpp"
#include "services/callstack/display_name.hpp"
#include "services/threads/thread_subscriber_interface.hpp"
#include "services/threads/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <variant>
#include <vector>

#include <sys/types.h>

#include <cpu_snap/core/types.hpp>
#include <cpu_snap/sampling/streaming_pipeline.hpp>
#include <cpu_snap/sampling/triggers/i_trigger.hpp>
#include <cpu_snap/sampling/unwind/unwinder.hpp>

namespace rocprofsys::services::callstack
{

/**
 * @brief Per-thread CPU stack recorder.
 *
 * A subscriber of the thread registry: arms one signal timer per application
 * thread the registry publishes, and releases it when the thread ends. Drains
 * the snapshot rings on an internal worker thread.
 *
 * @note The instance is the HOT PATH. It performs no symbol resolution,
 *       no user-facing filtering, and invokes no callbacks during
 *       sampling.
 */
class sampler : public threads::thread_subscriber_interface
{
public:
    /**
     * @brief Recorder configuration.
     *
     * Passed by value to sampler at construction. Every member is required.
     */
    struct config
    {
        /**
         * Target per-thread sample rate in Hertz; timer period = 1 / freq. Each
         * thread's timer measures wall time (see signal/backend.hpp for why not
         * per-thread CPU time).
         */
        std::uint32_t sample_freq_hz = 0;

        /**
         * Streaming sink. The recorder routes every sample through
         * cpu_snap::sampling::internal::streaming_pipeline -> sink (host owns
         * persistence and any memory bound).
         */
        ::cpu_snap::core::sink_fn sink;
    };

    /**
     * @brief Construct the recorder.
     *
     * Validates @p cfg. Does not arm any timer yet.
     *
     * @param cfg Configuration (see sampler::config).
     * @throws std::invalid_argument When sample_freq_hz is zero.
     */
    explicit sampler(config cfg);

    /**
     * @brief Destructor.
     *
     * Stops the recorder if still running.
     */
    ~sampler();

    sampler(const sampler&)            = delete;
    sampler& operator=(const sampler&) = delete;
    sampler(sampler&&)                 = delete;
    sampler& operator=(sampler&&)      = delete;

    /**
     * @brief Tear down child-side state after fork().
     *
     * The host calls it in the forked child, after the signal backend's own
     * pthread_atfork(child) handler, whether the recorder runs or not.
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
     * @throws std::system_error On a timer, signal or eventfd failure.
     * @throws std::runtime_error When /proc/self/task cannot be enumerated, or
     *         a backend capacity is exhausted (e.g. the signal backend's tid
     *         table is full). On either, the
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

    /**
     * @brief Queues an attach of @p tid; the worker arms its timer on its next turn.
     *
     * Called by the thread registry on the new thread itself. Ignored while the
     * recorder is not running.
     *
     * @param tid System TID of the calling thread.
     */
    void register_thread(threads::pid_type tid) override;

    /**
     * @brief Queues a detach of @p tid; the worker releases its timer after its next
     *        drain.
     *
     * Called by the thread registry on the ending thread itself. Ignored while the
     * recorder is not running. A std::bad_alloc from the queue ends the process.
     *
     * @param tid System TID of the calling thread.
     */
    void unregister_thread(threads::pid_type tid) noexcept override;

    // ----- stats (callable any time) ---------------------------------------
    // Each counts the current run, or the last one after stop(); start() resets them.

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
     * Counted over every sampled thread, so one thread with a deep stack (even
     * an idle one) raises it.
     *
     * @return Count for the current or last run.
     */
    [[nodiscard]] std::uint64_t unwinder_live_stack_samples() const noexcept
    {
        return unwinder_live_stack_total() -
               m_live_stack_samples_at_start.load(std::memory_order_relaxed);
    }

    /**
     * @brief Threads whose timer could not be created.
     *
     * A failed attach (fd/mmap/timer exhaustion, a full tid table) leaves that
     * thread unsampled; it is not retried. A thread that ended before its attach is
     * not a failure. The worker logs the first failure and keeps running.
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

    void rollback_start() noexcept;

    // The unwinder's count since construction; it cannot be reset.
    [[nodiscard]] std::uint64_t unwinder_live_stack_total() const noexcept
    {
        const auto* dwarf =
            std::get_if<::cpu_snap::sampling::unwind::dwarf_unwinder>(&m_unwinder);
        return dwarf != nullptr ? dwarf->live_stack_read_samples() : 0;
    }

    enum class request_kind
    {
        attach,
        detach,
    };

    /// A thread start or end, queued by the registry's callbacks for the worker.
    struct thread_request
    {
        pid_t        tid  = 0;
        request_kind kind = request_kind::attach;
    };

    void push_request(pid_t tid, request_kind kind);

    // Worker only: applies the queued requests after a drain, so a detach never loses
    // the samples already in the thread's ring.
    void apply_thread_requests();
    void attach_thread(pid_t tid);
    void on_attach_failure(pid_t tid, const std::exception& error);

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
    std::atomic<std::uint64_t>                                m_attached_threads{ 0 };
    std::atomic<std::uint64_t>                                m_failed_attaches{ 0 };
    std::atomic<bool>                                         m_worker_failed{ false };
    // unwinder_live_stack_total() when the current run started.
    std::atomic<std::uint64_t> m_live_stack_samples_at_start{ 0 };
    // Worker only: the first failed attach is logged, the others are only counted.
    bool m_attach_failure_logged = false;
    // Guards m_backend topology and m_streaming lifetime between the worker's
    // attaches and detaches and caller-thread pause/resume/stats/stop.
    mutable std::mutex m_state_mutex;
    // Guards m_requests and the m_running check of the registry's callbacks.
    common::spin_mutex          m_requests_mutex;
    std::vector<thread_request> m_requests;
};

}  // namespace rocprofsys::services::callstack
