// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <string>

namespace rocprofsys::backends::papi
{

/// @brief Most events one event set may count. PAPI_read writes one value per event,
/// so a larger set would overflow @c counter_values.
inline constexpr std::size_t k_max_events = 12;

/// @brief Counts in event order; entries at index >= the event count are unspecified.
/// @c long @c long because that is what PAPI_read writes.
using counter_values = std::array<long long, k_max_events>;

/// @brief Presets are portable across CPUs; natives are named by the CPU's own PMU.
enum class event_kind
{
    preset,
    native,
};

/// @brief Whether the events of one set share the CPU's counters in turns. With it on,
/// a set can hold more events than the CPU has counters, and every count is an estimate
/// scaled from the share of time its event was counted.
enum class multiplexing
{
    off,
    on,
};

/// @brief Who an event is counted for: each thread on its own (CPU counters), or the
/// whole process at once (e.g. network interface counters).
enum class event_scope
{
    thread,
    process,
};

/// @brief How the raw value of an event behaves, which decides how a consumer turns it
/// into counts that leave out the time collection was stopped or paused.
enum class value_kind
{
    counter,   ///< Monotonically increasing since an arbitrary start; counts are
               ///< differences
    absolute,  ///< Running total since an earlier moment; counts are measured from the
               ///< first read
    gauge,     ///< Momentary level (e.g. a temperature); reported as read, never offset
};

/// @brief One event that can be counted, as the user sees it.
struct event_info
{
    std::string name;         ///< Exact string @c backend accepts
    std::string title;        ///< Short description, or name if there is none
    std::string description;  ///< Long description; empty if there is none
    event_kind  kind  = event_kind::preset;
    event_scope scope = event_scope::thread;
    value_kind  value = value_kind::counter;

    bool operator==(const event_info&) const = default;
};

/// @brief A PAPI component whose events @c backend does not offer, and why not.
struct component_status
{
    std::string name;
    std::string reason;    ///< PAPI's own text, or the rule that excludes the component
    int         code = 0;  ///< PAPI's initialization error code; 0 if PAPI enabled it

    bool operator==(const component_status&) const = default;
};

}  // namespace rocprofsys::backends::papi
