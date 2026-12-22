// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"

#include <sys/types.h>

#include <cstdint>

namespace rocprofsys::services::cpu_hw_counter
{

/// @brief Outcome of reading one registered thread's counters in a read of all threads.
enum class row_status
{
    ok,           ///< The values are current
    read_failed,  ///< The read failed; the values are zeros, never stale counts
    not_counted,  ///< The thread is registered, but no counters are attached to it
                  ///< (no room for another thread, or the counters could not be
                  ///< attached); the values are zeros
};

/// @brief Counts of one registered thread in a read of all threads.
struct thread_row
{
    pid_t tid = 0;
    /// Set at registration, never reused: tells apart two threads with one tid.
    std::uint64_t                  incarnation = 0;
    row_status                     status      = row_status::ok;
    backends::papi::counter_values values      = {};  ///< In thread_events() order
};

}  // namespace rocprofsys::services::cpu_hw_counter
