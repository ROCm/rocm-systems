// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/backend.hpp"
#include "backends/papi/wrapper.hpp"
#include "services/cpu_hw_counter/papi_service.hpp"
#include "services/cpu_hw_counter/types.hpp"

#include <cstddef>

namespace rocprofsys::services::cpu_hw_counter
{

/// @brief The real PAPI backend and the service built on it, used by the profiler
/// library and by rocprof-sys-avail. The service keeps a reference to the backend, so
/// the backend is declared first and destroyed last.
struct cpu_hw_counters
{
    using wrapper_t = backends::papi::wrapper;

    static constexpr std::size_t k_probe_only_threads = 1;

    /// @brief For listing events only (probe()); no thread is meant to count.
    cpu_hw_counters()
    : cpu_hw_counters{ k_probe_only_threads, multiplexing::off }
    {}

    cpu_hw_counters(std::size_t max_threads, multiplexing mode)
    : service{ papi, max_threads, mode }
    {}

    backends::papi::backend<wrapper_t> papi;
    papi_service<wrapper_t>            service;
};

}  // namespace rocprofsys::services::cpu_hw_counter
