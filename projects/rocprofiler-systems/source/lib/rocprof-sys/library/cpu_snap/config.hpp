// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/callstack/sampler.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace rocprofsys::cpu_snap
{
/**
 * @brief Where the call stacks are unwound: ROCPROFSYS_EXP_UNWIND_MODE.
 *
 * Temporary, for the experiment "unwinding in post-processing"; not a setting.
 *
 * @throws std::invalid_argument For a value other than runtime, snapshot and both.
 */
[[nodiscard]] inline services::callstack::unwind_mode
get_unwind_mode()
{
    using services::callstack::unwind_mode;

    const char* const value = std::getenv("ROCPROFSYS_EXP_UNWIND_MODE");
    const auto        name  = std::string_view{ value != nullptr ? value : "runtime" };
    if(name == "runtime")
    {
        return unwind_mode::runtime;
    }
    if(name == "snapshot")
    {
        return unwind_mode::snapshot;
    }
    if(name == "both")
    {
        return unwind_mode::both;
    }
    throw std::invalid_argument("ROCPROFSYS_EXP_UNWIND_MODE is \"" + std::string{ name } +
                                "\", not runtime, snapshot or both");
}

/// rocprof-sys setting values the cpu-snap sampler is built from.
struct sampler_settings
{
    bool   cputime = false;
    double freq_hz = 0.0;
};

/**
 * @brief cpu-snap configuration for @p settings, without the sink.
 *
 * Samples wall time with the signal trigger: per-thread POSIX timers and a real-time
 * signal.
 *
 * @throws std::logic_error When CPU time is requested: configure_settings() rejects
 *         that for the cpu-snap engine.
 */
[[nodiscard]] inline services::callstack::sampler::config
make_sampler_config(const sampler_settings& settings)
{
    if(settings.cputime)
    {
        throw std::logic_error("make_sampler_config: CPU-time sampling is requested; "
                               "configure_settings() should have rejected this");
    }

    auto cfg           = services::callstack::sampler::config{};
    cfg.sample_freq_hz = static_cast<std::uint32_t>(std::lround(settings.freq_hz));
    cfg.mode           = get_unwind_mode();
    return cfg;
}
}  // namespace rocprofsys::cpu_snap
