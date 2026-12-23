// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file streaming_pipeline.hpp
 * @brief Facade that composes the v1 sampling collector pipeline.
 *
 * A snapshot_encoder turns each raw snapshot into a record, a chunk_framer
 * emits framed chunks via the host sink, and a dl_module_watcher tells which
 * modules are loaded.
 *
 * The contract is:
 *   * A sink throw propagates out of on_snapshot() / poll_modules() /
 *     finalize(); after it the caller must write nothing more (abandon()).
 *   * The caller polls the modules before it writes a snapshot, so a
 *     forward-replay reader knows the modules a snapshot needs.
 */

#include "services/callstack/chunk_framer.hpp"
#include "services/callstack/clock_kind.hpp"
#include "services/callstack/dl_module_watcher.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <sys/types.h>

namespace rocprofsys::services::callstack
{

/**
 * @brief Single-thread streaming pipeline that turns raw snapshots into the
 *        v1 wire byte-stream and feeds it to a host sink.
 *
 * Owns one snapshot_encoder, one chunk_framer, one dl_module_watcher; the host
 * only sees the sink callback + the on_* methods.
 *
 * Lifetime:
 *   1. Construct with a non-null sink in config.
 *   2. Construction emits an initial MAPS_INIT.
 *   3. Drive on_snapshot / poll_modules / on_lost from the collector
 *      worker thread, one call at a time (never reentrant).
 *   4. Call finalize() to emit the last MAPS_DELTA records and flush
 *      any partial chunk, or abandon() to write nothing more.
 *      Destruction writes nothing.
 *
 * @note Instances are NOT thread-safe. The hot path is single-threaded.
 */
class streaming_pipeline
{
public:
    /** @brief Construction parameters for the pipeline. */
    struct config
    {
        /** Output sink the framer flushes 1 MiB chunks into. Required. */
        sink_fn sink;
        /** Soft flush threshold in bytes forwarded to chunk_framer. */
        std::uint32_t chunk_bytes = k_default_chunk_bytes;
        /** Replaces the dl_iterate_phdr module walk; tests only. */
        dl_module_watcher::iterator_fn module_iterator_for_tests;
        /** Optional cumulative received-sample counter (relaxed); must outlive the
         * pipeline. */
        std::atomic<std::size_t>* total_counter = nullptr;
        /** Optional cumulative lost-sample counter (relaxed); must outlive the pipeline.
         */
        std::atomic<std::size_t>* lost_counter = nullptr;
        /** Clock of the module record timestamps. */
        clock_kind clock = clock_kind::monotonic;
    };

    /**
     * @brief Construct a pipeline that emits via @p cfg.sink.
     * @param cfg Pipeline configuration.
     * @throws std::invalid_argument if @p cfg.sink is null, or if any
     *         underlying component constructor throws (e.g. chunk_bytes
     *         below chunk_framer's minimum).
     */
    explicit streaming_pipeline(config cfg);

    ~streaming_pipeline();

    streaming_pipeline(const streaming_pipeline&)            = delete;
    streaming_pipeline& operator=(const streaming_pipeline&) = delete;
    streaming_pipeline(streaming_pipeline&&)                 = delete;
    streaming_pipeline& operator=(streaming_pipeline&&)      = delete;

    /**
     * @brief Write one raw snapshot, for unwinding in post-processing.
     *
     * The module list in the stream must be up to date at the snapshot's time: see
     * poll_modules().
     *
     * @param tid      Linux thread id of the sampled thread.
     * @param previous The thread's window; an empty one makes this a full record.
     * @param now      The snapshot.
     * @throws Whatever the sink throws.
     */
    void on_snapshot(pid_t tid, snapshot_window& previous,
                     const callstack::snapshot& now);

    /**
     * @brief Write the modules loaded or unloaded since the last poll.
     * @return Time up to which the stream's module list is complete.
     * @throws Whatever the sink throws.
     */
    std::uint64_t poll_modules();

    /**
     * @brief Count samples lost before they reached the pipeline.
     *
     * Emits no record; the sampler's run summary reports the count.
     * @param lost_count Number of samples reported lost by the kernel.
     */
    void on_lost(std::uint64_t lost_count) noexcept;

    /**
     * @brief Final drain.
     *
     * Polls dl_module_watcher one last time, then flushes the framer. Safe to call
     * multiple times; subsequent calls are no-ops.
     * @throws Whatever the sink throws.
     */
    void finalize();

    /**
     * @brief Mark the pipeline finished without emitting anything.
     *
     * For a pipeline whose sink must no longer be written to (e.g. the
     * forked child of a process that owns the sink). Later finalize() and
     * destruction are no-ops and any partially buffered chunk is dropped.
     */
    void abandon() noexcept;

    /** @brief Aggregate kernel-reported lost-sample count seen so far. */
    [[nodiscard]] std::uint64_t lost_total() const noexcept;

    /** @brief Failures the pipeline absorbs: a failed first module snapshot. */
    [[nodiscard]] std::uint64_t internal_errors() const noexcept;

    /** @brief Failure counters that outlive the pipeline. */
    struct stats
    {
        std::uint64_t internal_errors = 0;
        // Snapshot records and the bytes of all of them, headers included.
        std::uint64_t full_snapshots   = 0;
        std::uint64_t delta_snapshots  = 0;
        std::uint64_t repeat_snapshots = 0;
        std::uint64_t snapshot_bytes   = 0;
    };

    /** @brief Current internal_errors() and the snapshot counters in one value. */
    [[nodiscard]] stats snapshot() const noexcept;

private:
    config            m_cfg;
    chunk_framer      m_framer;
    dl_module_watcher m_maps;
    snapshot_encoder  m_encoder;

    // written by the drain thread, readable from any thread
    std::atomic<std::uint64_t> m_lost_total{ 0 };
    std::atomic<std::uint64_t> m_internal_errors{ 0 };
    std::atomic<std::uint64_t> m_full_snapshots{ 0 };
    std::atomic<std::uint64_t> m_delta_snapshots{ 0 };
    std::atomic<std::uint64_t> m_repeat_snapshots{ 0 };
    std::atomic<std::uint64_t> m_snapshot_bytes{ 0 };
    bool                       m_finalized = false;
};

}  // namespace rocprofsys::services::callstack
