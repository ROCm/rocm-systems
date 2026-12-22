// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/agent.hpp"
#include "core/collection/source_interface.hpp"
#include "core/collection/source_options.hpp"

#include <memory>
#include <vector>

namespace rocprofsys::services::papi_counter
{
class service_interface;
class process_service_interface;
}  // namespace rocprofsys::services::papi_counter

namespace rocprofsys
{
/**
 * The sources (pollers) that exist at setup(): CPU always; GPU (AMD SMI) and NIC when
 * ROCPROFSYS_USE_AMD_SMI and built; hipFile when ROCPROFSYS_USE_HIPFILE and built.
 * Providers are created here; a provider that fails to start is logged once and its
 * pollers are left out.
 * @param options given to every source
 * @param cpu_thread_counters per-thread CPU HW counters; null when there is no counter
 *        service (no events configured, PAPI failed, or built without PAPI)
 * @param cpu_process_counters process-wide counters of the same service; null together
 *        with @p cpu_thread_counters
 */
[[nodiscard]] std::vector<std::unique_ptr<collection::source_interface>>
make_default_sources(
    const collection::source_options&                                 options,
    const std::shared_ptr<services::papi_counter::service_interface>& cpu_thread_counters,
    const std::shared_ptr<services::papi_counter::process_service_interface>&
        cpu_process_counters);

/**
 * The GPU hardware counter source. SDK counter contexts can only be created while the
 * SDK is configured (tool_init), so this is called from there.
 * @return null when no counter is configured, the SDK is older than 6.0, or setup failed
 */
[[nodiscard]] std::unique_ptr<collection::source_interface>
make_gpu_perf_counter_source(const std::vector<std::shared_ptr<agent>>& gpu_agents,
                             const collection::source_options&          options);
}  // namespace rocprofsys
