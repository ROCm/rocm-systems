// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/pmc/broadcast_counters.hpp"

#include "core/agent.hpp"
#include "library/pmc/readers/gpu_perf_counter/types.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

namespace rocprofsys::pmc
{
namespace
{
using readers::gpu_perf_counter::counter_definition;
using readers::gpu_perf_counter::gpu_perf_counter_settings;

std::vector<std::shared_ptr<agent>>
make_gpu_agents(std::initializer_list<std::size_t> device_indices)
{
    std::vector<std::shared_ptr<agent>> agents;
    for(const auto index : device_indices)
    {
        auto gpu               = std::make_shared<agent>();
        gpu->device_type_index = index;
        agents.push_back(std::move(gpu));
    }
    return agents;
}

TEST(broadcast_counters, no_settings_gives_no_counters)
{
    const auto counters =
        broadcast_counters(gpu_perf_counter_settings{}, make_gpu_agents({ 0, 3 }));

    EXPECT_TRUE(counters.empty());
}

TEST(broadcast_counters, explicit_counters_are_kept_as_given)
{
    const counter_definition explicit_counter{ .name = "counter_a", .device_index = 5 };
    const gpu_perf_counter_settings settings{ .explicit_counters = { explicit_counter },
                                              .broadcast_names   = {} };

    const auto counters = broadcast_counters(settings, make_gpu_agents({ 0, 3 }));

    ASSERT_EQ(counters.size(), 1U);
    EXPECT_EQ(counters.front(), explicit_counter);
}

TEST(broadcast_counters,
     a_broadcast_name_is_repeated_for_every_agent_with_its_device_index)
{
    const gpu_perf_counter_settings settings{ .explicit_counters = {},
                                              .broadcast_names   = { "pmc_a" } };

    const auto counters = broadcast_counters(settings, make_gpu_agents({ 0, 3 }));

    const std::vector<counter_definition> expected{
        { .name = "pmc_a", .device_index = 0 }, { .name = "pmc_a", .device_index = 3 }
    };
    EXPECT_EQ(counters, expected);
}

TEST(broadcast_counters, explicit_counters_come_before_broadcast_ones)
{
    const gpu_perf_counter_settings settings{
        .explicit_counters = { { .name = "explicit", .device_index = 7 } },
        .broadcast_names   = { "broadcast" }
    };

    const auto counters = broadcast_counters(settings, make_gpu_agents({ 0 }));

    const std::vector<counter_definition> expected{
        { .name = "explicit", .device_index = 7 },
        { .name = "broadcast", .device_index = 0 }
    };
    EXPECT_EQ(counters, expected);
}

TEST(broadcast_counters, several_names_are_grouped_name_by_name)
{
    const gpu_perf_counter_settings settings{ .explicit_counters = {},
                                              .broadcast_names   = { "pmc_a", "pmc_b" } };

    const auto counters = broadcast_counters(settings, make_gpu_agents({ 0, 3 }));

    const std::vector<counter_definition> expected{
        { .name = "pmc_a", .device_index = 0 },
        { .name = "pmc_a", .device_index = 3 },
        { .name = "pmc_b", .device_index = 0 },
        { .name = "pmc_b", .device_index = 3 }
    };
    EXPECT_EQ(counters, expected);
}

TEST(broadcast_counters, a_broadcast_name_with_no_agents_gives_nothing)
{
    const gpu_perf_counter_settings settings{ .explicit_counters = {},
                                              .broadcast_names   = { "pmc_a" } };

    const auto counters = broadcast_counters(settings, {});

    EXPECT_TRUE(counters.empty());
}
}  // namespace
}  // namespace rocprofsys::pmc
