// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"

#include <vector>

namespace rocprofsys::services::cpu_hw_counter
{

/**
 * @brief Reads the process-wide events of a counting service (e.g. network interface
 * counters), for the one thread that polls them.
 *
 * The events are set by the service's configure() and collection is switched by its
 * start(), stop(), pause() and resume(); counts leave out the time collection was
 * stopped or paused. Process events are never multiplexed.
 */
class process_service_interface
{
public:
    process_service_interface()                                            = default;
    process_service_interface(const process_service_interface&)            = delete;
    process_service_interface& operator=(const process_service_interface&) = delete;
    virtual ~process_service_interface()                                   = default;

    /// @brief Events counted for the whole process; empty until configure(), and when
    /// none of the configured events is process-wide. Not to be called concurrently
    /// with configure().
    [[nodiscard]] virtual const std::vector<backends::papi::event_info>& process_events()
        const = 0;

    /**
     * @brief Counts of the process-wide events while collection ran, since the first
     * call, in process_events() order. Not async-signal-safe.
     *
     * @p values is resized to process_events().size(); entry i belongs to
     * process_events()[i] and is counted as its value_kind says. Each counter group
     * (one per counter-library component) holds at most backends::papi::k_max_events
     * events. The first call creates the counters in the calling thread. Every call must
     * come from that one thread, and that thread must stay registered with the counter
     * library until release_process_counters().
     *
     * @return false, with @p values cleared, while collection is stopped or paused, or
     *         when there are no process-wide events.
     * @throws std::runtime_error if the counters cannot be created or read.
     * @throws std::logic_error after the service is abandoned.
     */
    [[nodiscard]] virtual bool read_process(std::vector<long long>& values) = 0;

    /**
     * @brief Ends the reading thread's use of the process-wide events: destroys their
     * counters and unregisters the calling thread from the counter library, which must
     * be the thread that called read_process(). The next read_process() counts from
     * its first read again. Does nothing without process-wide counters.
     *
     * A call after the service is abandoned is a contract violation: it throws
     * std::logic_error, which in this noexcept function calls std::terminate.
     */
    virtual void release_process_counters() noexcept = 0;
};

}  // namespace rocprofsys::services::cpu_hw_counter
