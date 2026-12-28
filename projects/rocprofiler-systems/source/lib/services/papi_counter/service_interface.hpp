// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"
#include "services/papi_counter/types.hpp"

#include <string>
#include <vector>

namespace rocprofsys::services::papi_counter
{

/**
 * @brief Counts CPU hardware events, some for every counted thread and some for the whole
 * process (e.g. network interface counters), for the one thread that polls them.
 *
 * configure() comes first, once. Both reads return totals as the counter library reports
 * them; the reader turns them into changes over time as event_info::value says. With
 * multiplexing a total is an estimate and can be lower than an earlier one.
 *
 * After abandon(), every method that would use the counter library throws
 * std::logic_error before using it.
 */
class service_interface
{
public:
    service_interface()                                    = default;
    service_interface(const service_interface&)            = delete;
    service_interface& operator=(const service_interface&) = delete;
    virtual ~service_interface()                           = default;

    /**
     * @brief Sets the counted events, exactly as given.
     *
     * The service decides which events are counted per thread (thread_events()) and which
     * for the whole process (process_events()).
     *
     * @param events Event names, as listed by probe_interface::probe().
     * @param mode With multiplexing::on, the per-thread events of one thread are
     *             counted in turns and every count is an estimate; process events are
     *             never multiplexed.
     * @throws std::invalid_argument if the events cannot be counted together here.
     * @throws std::runtime_error if the counter library fails.
     * @throws std::logic_error once a thread was registered or the process-wide counters
     *         were read, or after abandon().
     */
    virtual void configure(const std::vector<std::string>& events,
                           backends::papi::multiplexing    mode) = 0;

    /// @brief Events counted by every thread; empty until configure(), and when none
    /// of the configured events is per-thread. Not to be called concurrently with
    /// configure().
    [[nodiscard]] virtual const std::vector<backends::papi::event_info>& thread_events()
        const = 0;

    /// @brief Events counted for the whole process; empty until configure(), and when
    /// none of the configured events is process-wide. Not to be called concurrently
    /// with configure().
    [[nodiscard]] virtual const std::vector<backends::papi::event_info>& process_events()
        const = 0;

    /**
     * @brief Reads every counted thread. Not async-signal-safe.
     *
     * A registered thread has a row from the first read after its registration, and its
     * counts start when that read attaches its counters. A counted thread that was
     * unregistered gets one last row in the next read; one that was registered and
     * unregistered between two reads gets none.
     *
     * A row is row_status::ok, row_status::read_failed for a thread whose counters could
     * not be read, or row_status::not_counted for a thread without counters.
     *
     * @return The last rows of unregistered threads, then one row per registered thread
     *         in registration order, so of two threads with one tid the older comes
     *         first. Totals are in thread_events() order.
     * @throws std::logic_error after abandon().
     */
    [[nodiscard]] virtual std::vector<thread_row> read_threads() = 0;

    /**
     * @brief Reads the process-wide events. Not async-signal-safe.
     *
     * The first call creates the counters. Each counter group (one per counter-library
     * component) holds at most backends::papi::k_max_events events. Every call must come
     * from one thread; the service never registers it with, or unregisters it from, the
     * counter library, so that thread may also be a counted thread.
     *
     * @return One total per event in process_events() order; empty when there are no
     *         process-wide events.
     * @throws std::runtime_error if the counters cannot be created or read; the next call
     *         tries again.
     * @throws std::logic_error after abandon().
     */
    [[nodiscard]] virtual std::vector<long long> read_process() = 0;

    /**
     * @brief Destroys the process-wide counters, from any thread. The next
     * read_process() creates new ones, so its totals do not continue the earlier ones.
     * Does nothing without process-wide counters.
     *
     * A call after abandon() is a contract violation: it throws std::logic_error, which
     * in this noexcept function calls std::terminate.
     */
    virtual void release_process_counters() noexcept = 0;

    /**
     * @brief Destroys the counters of every counted thread, from any thread. The
     * threads stay registered: the next read_threads() attaches new counters, which
     * start from zero. Unregistered threads get no last row.
     *
     * A call after abandon() is a contract violation, as for
     * release_process_counters().
     */
    virtual void release_thread_counters() noexcept = 0;

    /// @brief For a service inherited by a forked child: the counter library's state
    /// belongs to the parent and must not be touched from there. The destructor then
    /// makes no counter-library call and takes no lock.
    virtual void abandon() noexcept = 0;
};

}  // namespace rocprofsys::services::papi_counter
