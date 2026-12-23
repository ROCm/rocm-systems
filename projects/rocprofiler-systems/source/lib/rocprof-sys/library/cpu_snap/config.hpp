// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "services/callstack/sampler.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace rocprofsys::cpu_snap
{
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
    return cfg;
}
}  // namespace rocprofsys::cpu_snap
