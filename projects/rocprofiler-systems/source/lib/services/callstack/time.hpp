// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file time.hpp
 * @brief Wall-clock time helpers shared across the call-stack pipeline.
 */

#include "services/callstack/clock_kind.hpp"

#include <cstdint>

#include <time.h>

namespace rocprofsys::services::callstack
{

/** @return The POSIX clock id that implements @p kind. */
[[nodiscard]] constexpr clockid_t
clock_id_of(clock_kind kind) noexcept
{
    switch(kind)
    {
        case clock_kind::boottime: return CLOCK_BOOTTIME;
        case clock_kind::wallclock: return CLOCK_REALTIME;
        case clock_kind::monotonic: break;
    }
    return CLOCK_MONOTONIC;
}

/** @return Current reading of the clock selected by @p kind, in nanoseconds.
 * Async-signal-safe. */
[[nodiscard]] inline std::uint64_t
clock_now_ns(clock_kind kind) noexcept
{
    constexpr std::uint64_t k_ns_per_sec = 1'000'000'000ULL;
    timespec                now{};
    ::clock_gettime(clock_id_of(kind), &now);
    return static_cast<std::uint64_t>(now.tv_sec) * k_ns_per_sec +
           static_cast<std::uint64_t>(now.tv_nsec);
}

}  // namespace rocprofsys::services::callstack
