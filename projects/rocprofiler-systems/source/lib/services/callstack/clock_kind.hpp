// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file clock_kind.hpp
 * @brief Selector of a POSIX clock for timestamps.
 */

#include <cstdint>

namespace rocprofsys::services::callstack
{

/**
 * @brief Clocks that the module records can be stamped with. The sampler uses
 *        boottime, the clock of the sample timestamps.
 */
enum class clock_kind : std::uint8_t
{
    /** CLOCK_MONOTONIC: not adjusted by wall-time steps, stops during system suspend. */
    monotonic,
    /** CLOCK_BOOTTIME: like monotonic but keeps counting during system suspend. */
    boottime,
    /** CLOCK_REALTIME: Unix-epoch nanoseconds; can jump when the system time is set. */
    wallclock,
};

}  // namespace rocprofsys::services::callstack
