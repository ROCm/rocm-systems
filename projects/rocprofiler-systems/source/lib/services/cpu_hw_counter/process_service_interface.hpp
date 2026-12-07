// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/cpu_hw_counter/types.hpp"

#include <vector>

namespace rocprofsys::services::cpu_hw_counter
{

/**
 * @brief Reads the process-wide events of a counting service (e.g. network interface
 * counters), for the one thread that polls them, such as a process sampler.
 *
 * The events are set by the service's configure() and collection is switched by its
 * start(), stop(), pause() and resume(); counts leave out the time collection was
 * stopped or paused.
 */
class process_service_interface
{
public:
    process_service_interface()                                            = default;
    process_service_interface(const process_service_interface&)            = delete;
    process_service_interface& operator=(const process_service_interface&) = delete;
    process_service_interface(process_service_interface&&)                 = delete;
    process_service_interface& operator=(process_service_interface&&)      = delete;
    virtual ~process_service_interface()                                   = default;

    /// @brief Events counted for the whole process; empty until configure(), and when
    /// none of the configured events is process-wide. Not to be called concurrently
    /// with configure().
    [[nodiscard]] virtual const std::vector<event_info>& process_events() const = 0;

    /**
     * @brief Counts of the process-wide events while collection ran, since the first
     * call, in process_events() order.
     * The first call creates the counters in the calling thread. Every call must come
     * from that one thread, and that thread must stay registered with the counter
     * library (for PAPI: no PAPI_unregister_thread) for as long as the service lives.
     * Not async-signal-safe.
     * @return false while collection is stopped or paused, when there are no
     *         process-wide events, or if the counters cannot be created or read.
     */
    [[nodiscard]] virtual bool read_process(counter_values& values) noexcept = 0;
};

}  // namespace rocprofsys::services::cpu_hw_counter
