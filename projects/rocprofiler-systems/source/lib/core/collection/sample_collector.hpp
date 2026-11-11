// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/collection/fork_gate.hpp"
#include "core/collection/sink_interface.hpp"
#include "core/collection/source_interface.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace rocprofsys::collection
{
/**
 * Owns the sources of one sampler: connects, starts, pauses and stops them, keeps a
 * failing source from affecting the others, and writes the pause gap.
 *
 * Caller contract:
 * - add_source(), start(), stop() and the destructor are called by one thread at a time
 *   (the owner serializes them).
 * - pause() and resume() may be called from any thread at any time, also concurrently
 *   with the calls above; they only take a short internal lock and never wait for a
 *   source's read or for connect().
 * - before_fork() and after_fork() may be called from any thread, also from a thread of
 *   a source (a read that forks).
 * - A source added while paused starts paused.
 * - The pause gap is written once per pause, at resume() or at stop() while paused, as
 *   [pause time, resume or stop time].
 */
class sample_collector
{
public:
    explicit sample_collector(sink_interface& out);
    /** stop(); catches everything. */
    ~sample_collector();

    sample_collector(const sample_collector&)            = delete;
    sample_collector& operator=(const sample_collector&) = delete;
    sample_collector(sample_collector&&)                 = delete;
    sample_collector& operator=(sample_collector&&)      = delete;

    /** Queues a source; start() connects and starts it. Waits for a fork in progress.
     * @throws std::invalid_argument when source is null
     * @throws std::logic_error after stop() */
    void add_source(std::unique_ptr<source_interface> source);
    /** Connects and starts every source added since the last start(). connect() and
     * start() run inside a fork pass that waits for a fork in progress. A source that
     * throws is disabled and logged; the others are not affected. */
    void start();
    void pause();
    void resume();
    /** Before fork(): returns when no source reads or writes and no connect() runs;
     * none begins until after_fork(). Nests; several threads may fork. */
    void before_fork();
    /** After fork() in the parent. */
    void after_fork();
    /** Terminal: stop() of every source that was connected is called at most once,
     * even if it throws. */
    void stop();

private:
    enum class state : std::uint8_t
    {
        created,
        running,
        failed,
        stopped
    };

    struct entry
    {
        std::unique_ptr<source_interface> source;
        state                             status = state::created;
    };

    /** Caller holds m_mutex. Marks the collector and every entry stopped.
     * @return the entries that were running or failed (they still need stopping) */
    [[nodiscard]] std::vector<entry*> take_active();

    /** Connects and starts one source outside the lock. @return its new status */
    [[nodiscard]] state launch(entry& item);

    /** Every source added so far. Entries are never removed, so the pointers stay
     * valid after the lock is released. */
    [[nodiscard]] std::vector<source_interface*> sources();

    /** Calls func(); an exception is logged once with the source name and `step`.
     * @return false when func() threw */
    template <typename Fn>
    [[nodiscard]] static bool guarded(const source_interface& source,
                                      std::string_view step, Fn&& func);

    sink_interface& m_sink;
    /** Covers what the collector itself calls on a source outside a read: connect(),
     * start(), and the growth of m_entries, which must not change between
     * before_fork() and after_fork(). Each source guards its own reads. */
    fork_gate m_gate;
    /** Guards m_entries (the vector and every status), m_paused, m_paused_at and
     * m_stopped. */
    std::mutex                          m_mutex;
    std::vector<std::unique_ptr<entry>> m_entries;
    std::uint64_t                       m_paused_at = 0;
    bool                                m_paused    = false;
    bool                                m_stopped   = false;
};
}  // namespace rocprofsys::collection
