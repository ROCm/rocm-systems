// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"

#include <array>
#include <cstddef>

namespace rocprofsys::services::cpu_hw_counter
{

/// @brief Most events one thread can count at a time.
inline constexpr std::size_t k_max_events = 12;

/// @brief Counts of the service's events() or process_events(), in the same order;
/// entries past their size are unspecified.
using counter_values = std::array<long long, k_max_events>;

/// @brief Whether the per-thread events of a thread share the CPU's counters in turns.
/// With it on, more events can be counted than the CPU has counters, and every count is
/// an estimate scaled from the share of time its event was counted: counts can be off,
/// and a count derived from two events can even decrease.
using backends::papi::multiplexing;

/// @brief Who an event is counted for: each registered thread on its own (CPU
/// counters), or the whole process at once (e.g. network interface counters).
using backends::papi::event_scope;

/// @brief One event that can be counted, as the user sees it.
using backends::papi::event_info;

}  // namespace rocprofsys::services::cpu_hw_counter
