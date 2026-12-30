// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/amd_smi/nic_types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rocprofsys::pmc::readers::nic
{

// Data types are owned by the backend layer (the producer); re-exported here so
// pmc consumers keep their existing pmc::readers::nic::* spellings.
namespace backend = ::rocprofsys::backends::amd_smi::nic;

using backend::asic_info;
using backend::pci_address;
using backend::port_info;
using backend::rdma_info;
using backend::rdma_port;
using backend::stat_view;

/**
 * @brief One counter of one RDMA port read.
 */
struct counter_value
{
    std::uint64_t counter_id = 0;  ///< per NIC; the event_code of the counter's pmc_info
    std::uint64_t value      = 0;
};

/**
 * @brief The selected counters of one RDMA port read.
 */
struct port_sample
{
    std::vector<counter_value> entries;
};

/**
 * @brief One counter that a NIC samples.
 */
struct counter
{
    std::uint64_t id = 0;  ///< dense per NIC: in port order, then in name order
    std::string   name;
    rdma_port     port;
};

/**
 * @brief Whether discovery found something to sample on a NIC, or why not.
 */
enum class discovery_outcome : std::uint8_t
{
    sampled,               ///< at least one counter is selected
    no_pci_address,        ///< its agent could not be told apart from another NIC's
    no_rdma_port,          ///< no RDMA driver, or not an RDMA NIC
    no_rdma_counters,      ///< no port read reported a counter
    no_selected_counters,  ///< ROCPROFSYS_AINIC_METRICS selects none of its counters
};

/**
 * @brief What discovering a NIC found.
 */
struct discovery_result
{
    discovery_outcome        outcome = discovery_outcome::sampled;
    std::string              error;  ///< AMD SMI's message, if listing ports failed
    std::vector<std::string> counter_names;  ///< every counter its ports report, sorted
    std::size_t unsampled_ports = 0;  ///< RDMA ports left out because AMD SMI is too old
};

}  // namespace rocprofsys::pmc::readers::nic
