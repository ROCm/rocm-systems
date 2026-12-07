// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/trace_cache/cache_type_traits.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "library/pmc/collectors/nic/types.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace rocprofsys::pmc::collectors::nic
{

/**
 * @brief NIC RDMA sample type for trace cache.
 *
 * This struct represents a sample of NIC RDMA metrics collected by the PMC.
 */
struct sample
{
    static constexpr trace_cache::type_identifier_t type_identifier{
        trace_cache::type_identifier_t::ainic_pmc_sample
    };

    sample() = default;
    sample(enabled_metrics _settings, std::uint32_t _device_id, std::string _device_name,
           std::uint64_t _timestamp, metrics _metric_values)
    : enabled_metric(_settings)
    , device_id(_device_id)
    , device_name(std::move(_device_name))
    , timestamp(_timestamp)
    , metric_values(_metric_values)
    {}

    enabled_metrics enabled_metric;
    std::uint32_t   device_id;
    std::string     device_name;
    std::uint64_t   timestamp;
    metrics         metric_values;

    template <typename Archive>
    void serialize(Archive& archive)
    {
        archive(enabled_metric, device_id, device_name, timestamp, metric_values);
    }
};

/**
 * @brief The selected counters of one RDMA port, at the time of that port's read.
 */
struct port_sample
{
    // NOLINTNEXTLINE(readability-identifier-naming): the trace cache reads this name
    static constexpr trace_cache::type_identifier_t type_identifier{
        trace_cache::type_identifier_t::nic_pmc_sample
    };

    std::uint32_t              device_id = 0;  ///< the NIC agent's device_type_index
    std::uint64_t              timestamp = 0;  ///< when this port's read returned
    std::vector<counter_value> entries;

    template <typename Archive>
    void serialize(Archive& archive)
    {
        archive(device_id, timestamp, entries);
    }
};

/**
 * @brief Perfetto and ROCpd track of one NIC counter.
 *
 * @param agent_type_index The NIC agent's device_type_index
 * @param symbol The counter's pmc_info symbol, "<netdev> <counter>"
 */
[[nodiscard]] inline std::string
track_name(std::size_t agent_type_index, std::string_view symbol)
{
    return fmt::format("NIC [{}] {} (S)", agent_type_index, symbol);
}

}  // namespace rocprofsys::pmc::collectors::nic

namespace rocprofsys::trace_cache::type_traits
{

// counter_value has no padding (see its static_assert), so its bytes are the format.
template <>
struct explicitly_raw<pmc::collectors::nic::counter_value> : std::true_type
{};

}  // namespace rocprofsys::trace_cache::type_traits

namespace rocprofsys::trace_cache
{

/// @brief AINIC PMC sample type alias
using ainic_pmc_sample = pmc::collectors::nic::sample;

/// @brief NIC RDMA port sample type alias
using nic_pmc_sample = pmc::collectors::nic::port_sample;

}  // namespace rocprofsys::trace_cache
