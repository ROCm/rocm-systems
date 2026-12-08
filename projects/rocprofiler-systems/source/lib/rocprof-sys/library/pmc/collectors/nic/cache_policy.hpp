// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/agent.hpp"
#include "core/categories.hpp"
#include "core/trace_cache/cache_manager.hpp"
#include "core/trace_cache/cacheable.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "library/pmc/collectors/nic/counter_selection.hpp"
#include "library/pmc/collectors/nic/sample.hpp"
#include "library/pmc/collectors/nic/types.hpp"

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <vector>

namespace rocprofsys::pmc::collectors::nic
{

/**
 * @brief The trace cache of the process, where NIC metadata and samples go.
 */
struct trace_cache_sink
{
    [[nodiscard]] static trace_cache::metadata_registry& metadata()
    {
        return trace_cache::get_metadata_registry();
    }

    static void store(const port_sample& sample)
    {
        trace_cache::get_buffer_storage().store(sample);
    }
};

/**
 * @brief Output policy for NIC samples: one pmc_info row and one track per counter.
 *
 * @tparam Sink Where the metadata and the samples go
 */
template <typename Sink>
struct basic_cache_policy
{
    static void initialize_category_metadata()
    {
        Sink::metadata().add_string(trait::name<category::amd_smi_nic>::value);
    }

    /// Tracks are per counter, so initialize_pmc_metadata() registers them with the
    /// counters' rows.
    static void initialize_tracks_metadata() {}

    /**
     * @brief Register one pmc_info row and one track per counter of a NIC.
     *
     * @param agent_type_index Type index of the NIC's agent (agent::device_type_index)
     * @param counters The NIC's counters; each id becomes its row's event_code, which is
     *                 how processors resolve the samples
     */
    static void initialize_pmc_metadata(std::size_t              agent_type_index,
                                        std::span<const counter> counters)
    {
        auto& registry = Sink::metadata();
        for(const auto& item : counters)
        {
            const auto row = make_pmc_info(agent_type_index, item);
            registry.ensure_track(track_name(agent_type_index, row.symbol), std::nullopt);
            registry.add_pmc_info(row);
        }
    }

    /**
     * @brief Store a NIC's port samples.
     *
     * A sample without entries is not a measurement: its port's read failed, or the
     * collector is paused.
     */
    static void store_sample(
        [[maybe_unused]] std::size_t              device_id,
        [[maybe_unused]] const std::string&       device_name,
        [[maybe_unused]] const counter_selection& enabled_metrics_cfg,
        [[maybe_unused]] const counter_selection& supported_metrics,
        const std::vector<port_sample>& samples, [[maybe_unused]] std::uint64_t timestamp)
    {
        for(const auto& sample :
            samples | std::views::filter([](const port_sample& candidate) {
                return !candidate.entries.empty();
            }))
        {
            Sink::store(sample);
        }
    }

private:
    [[nodiscard]] static trace_cache::info::pmc make_pmc_info(
        std::size_t agent_type_index, const counter& item)
    {
        const auto extdata = nlohmann::json{ { "rdma_dev", item.port.rdma_device },
                                             { "rdma_port", item.port.port_number },
                                             { "netdev", item.port.netdev } };
        return { .type             = agent_type::nic,
                 .agent_type_index = agent_type_index,
                 .target_arch      = "NIC",
                 .event_code       = item.id,
                 .instance_id      = 0,
                 .name        = fmt::format("{}[port={}]", item.name, item.port.index),
                 .symbol      = fmt::format("{} {}", item.port.netdev, item.name),
                 .description = "RDMA port hardware counter",
                 .long_description = "",
                 .component        = "",
                 .units            = item.name.ends_with("_bytes") ? "bytes" : "count",
                 .value_type       = rocprofsys::trace_cache::k_absolute,
                 .block            = "",
                 .expression       = "",
                 .is_constant      = 0,
                 .is_derived       = 0,
                 .extdata          = extdata.dump() };
    }
};

/**
 * @brief Output policy for NIC samples, writing to the process's trace cache.
 */
using cache_policy = basic_cache_policy<trace_cache_sink>;

}  // namespace rocprofsys::pmc::collectors::nic
