// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/cpu_hw_counter/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace rocprofsys::services::cpu_hw_counter
{

/// @brief Returned by register_thread(); valid in the thread that registered until it
/// passes it to unregister_thread().
enum class counting_handle : std::int64_t
{
};

/**
 * @brief Counts CPU hardware events of every registered thread, each in that thread (no
 * other thread can read or stop a thread's counters).
 *
 * Lifecycle:
 * - configure() once, before any thread registers;
 * - start(), stop(), pause() and resume(), from any thread, switch collection for all
 *   threads; counts leave out the time collection was stopped or paused;
 * - each counting thread calls register_thread(), read() any number of times, and
 *   unregister_thread(), all from itself. It unregisters before it exits and before
 *   the service is destroyed.
 */
class service_interface
{
public:
    service_interface()                                    = default;
    service_interface(const service_interface&)            = delete;
    service_interface& operator=(const service_interface&) = delete;
    service_interface(service_interface&&)                 = delete;
    service_interface& operator=(service_interface&&)      = delete;
    virtual ~service_interface()                           = default;

    /// @brief Events counted by every thread; empty until configure(), and when none of
    /// the configured events is per-thread. Not to be called concurrently with
    /// configure().
    [[nodiscard]] virtual const std::vector<event_info>& events() const = 0;

    /**
     * @brief Sets the counted events, exactly as given.
     * The service decides which are counted per thread (events()) and which for the
     * whole process (a service that has such events also implements
     * process_service_interface).
     * @throws std::invalid_argument for no events, more than k_max_events, a repeated
     *         name, a name that cannot be counted here, or events that cannot be
     *         counted together.
     * @throws std::logic_error once counting has begun in any thread.
     * @throws std::runtime_error if the counter library fails.
     */
    virtual void configure(const std::vector<std::string>& events) = 0;

    /// @brief Turns collection on for all threads.
    /// @throws std::logic_error before configure().
    virtual void start() = 0;
    /// @brief Turns collection off for all threads.
    virtual void stop() noexcept = 0;
    /// @brief While collection runs: turns it off until resume().
    virtual void pause() noexcept = 0;
    /// @brief After pause(): turns collection back on.
    virtual void resume() noexcept = 0;

    /**
     * @brief Creates and starts the calling thread's counters.
     * @throws std::logic_error before configure() or when events() is empty.
     * @throws std::runtime_error if the thread is already registered, there is no room
     *         for another thread, or the counter library fails.
     */
    [[nodiscard]] virtual counting_handle register_thread() = 0;

    /**
     * @brief Counts of the calling thread while collection ran, in events() order.
     * Async-signal-safe, so it may run in a sampling signal handler: no allocation,
     * no lock, no exception. @p handle must be the calling thread's.
     * @return false while collection is stopped or paused, or if the read fails.
     */
    [[nodiscard]] virtual bool read(counting_handle handle,
                                    counter_values& values) noexcept = 0;

    /**
     * @brief Destroys the calling thread's counters and returns its final counts.
     * The handle is invalid afterwards, also when this throws.
     * @throws std::logic_error for a handle no thread holds.
     * @throws std::runtime_error if the counter library fails.
     */
    [[nodiscard]] virtual counter_values unregister_thread(counting_handle handle) = 0;
};

}  // namespace rocprofsys::services::cpu_hw_counter
