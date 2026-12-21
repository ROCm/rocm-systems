// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/agent.hpp"
#include "library/pmc/readers/gpu_perf_counter/types.hpp"

#include <memory>
#include <utility>
#include <vector>

namespace rocprofsys::pmc
{

/** @brief The configured counters; those without :device= are broadcast to every GPU
 * agent.
 *
 * Order: the explicit counters, then name by name, each over all agents.
 *
 * @param settings The GPU perf counter settings with explicit counters and
 *                 broadcast names.
 * @param gpu_agents The GPU agents to broadcast counters to.
 * @return A vector of counter definitions with broadcast counters expanded.
 */
[[nodiscard]] inline std::vector<pmc::readers::gpu_perf_counter::counter_definition>
broadcast_counters(pmc::readers::gpu_perf_counter::gpu_perf_counter_settings settings,
                   const std::vector<std::shared_ptr<agent>>&                gpu_agents)
{
    auto counters = std::move(settings.explicit_counters);
    for(const auto& name : settings.broadcast_names)
    {
        for(const auto& gpu_agent : gpu_agents)
        {
            counters.push_back(
                { .name = name, .device_index = gpu_agent->device_type_index });
        }
    }
    return counters;
}

}  // namespace rocprofsys::pmc
