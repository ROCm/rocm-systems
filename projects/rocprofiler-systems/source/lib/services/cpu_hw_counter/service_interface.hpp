// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"
#include "services/cpu_hw_counter/types.hpp"
#include "services/threads/thread_subscriber_interface.hpp"

#include <sys/types.h>

#include <string>
#include <vector>

namespace rocprofsys::services::cpu_hw_counter
{

/**
 * @brief Counts CPU hardware events of every registered thread, read by one reading
 * thread. The counters are attached to each thread from outside, so the reading thread
 * is not the counted one.
 *
 * Lifecycle:
 * - configure() once, before any thread registers;
 * - start(), stop(), pause() and resume(), from any thread, switch collection for all
 *   threads; counts leave out the time collection was stopped or paused;
 * - register_thread() and unregister_thread() may be called from any thread, including
 *   the counted thread itself. The service is a subscriber of the thread registry
 *   (services/threads), which calls them: register_thread() when an application thread
 *   starts (or, at subscribe(), for the threads already listed), unregister_thread() on
 *   the exiting thread before it exits. Subscribe after configure(). A registered tid
 *   is taken as alive until unregister_thread();
 * - read() is called by the one reading thread.
 *
 * After the service is abandoned (in a forked child), every method that would use the
 * counter library throws std::logic_error before using it.
 */
class service_interface : public threads::thread_subscriber_interface
{
public:
    service_interface()                                    = default;
    service_interface(const service_interface&)            = delete;
    service_interface& operator=(const service_interface&) = delete;
    ~service_interface() override                          = default;

    /// @brief Events counted by every thread; empty until configure(), and when none
    /// of the configured events is per-thread. Not to be called concurrently with
    /// configure().
    [[nodiscard]] virtual const std::vector<backends::papi::event_info>& events()
        const = 0;

    /**
     * @brief Sets the counted events, exactly as given.
     *
     * The service decides which events are counted per thread (events()) and which for
     * the whole process (a service with such events also implements
     * process_service_interface).
     *
     * @param events Event names, as listed by probe_interface::probe().
     * @param mode With multiplexing::on, the per-thread events of one thread are
     *             counted in turns and every count is an estimate; process events are
     *             never multiplexed.
     * @throws std::invalid_argument if the events cannot be counted together here.
     * @throws std::logic_error once counting has begun in any thread, or after the
     *         service is abandoned.
     */
    virtual void configure(const std::vector<std::string>& events,
                           backends::papi::multiplexing    mode) = 0;

    /// @brief Turns collection on for all threads.
    /// @throws std::logic_error before configure().
    virtual void start() = 0;

    /// @brief Turns collection off for all threads until start(); every thread keeps
    /// its counters.
    virtual void stop() noexcept = 0;

    /// @brief While collection runs: turns it off until resume().
    virtual void pause() noexcept = 0;

    /// @brief After pause(): turns collection back on.
    virtual void resume() noexcept = 0;

    /**
     * @brief Starts counting thread @p tid. Valid from any thread, including @p tid.
     *
     * When no room is left for another thread (ROCPROFSYS_MAX_THREADS) or the counters
     * cannot be attached, the thread is still registered: its rows have
     * row_status::not_counted, and one warning per cause is logged.
     *
     * @throws std::logic_error before configure(), when events() is empty, when @p tid
     *         is already registered, or after the service is abandoned.
     */
    void register_thread(pid_t tid) override = 0;

    /**
     * @brief Stops counting thread @p tid and releases its counters. Valid from any
     * thread, including @p tid, which must still be alive.
     *
     * A not_counted thread has no counters to release. The final counts are not
     * returned; read() reports them while the thread is registered. An unknown @p tid,
     * or a call after the service is abandoned, is a contract violation: it throws
     * std::logic_error, which in this noexcept function calls std::terminate.
     */
    void unregister_thread(pid_t tid) noexcept override = 0;

    /**
     * @brief Reads every registered thread: one row per thread in registration order,
     * values in events() order. Not async-signal-safe.
     *
     * A row's status comes from the counter library's read result: row_status::ok, or
     * row_status::read_failed for a thread whose counters could not be read.
     *
     * @param rows Replaced by the rows of this read.
     * @return false, with @p rows cleared, while collection is stopped or paused.
     * @throws std::logic_error after the service is abandoned; any other error
     *         propagates.
     */
    [[nodiscard]] virtual bool read(std::vector<thread_row>& rows) = 0;
};

}  // namespace rocprofsys::services::cpu_hw_counter
