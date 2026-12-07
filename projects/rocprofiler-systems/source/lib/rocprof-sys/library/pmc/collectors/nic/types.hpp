// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/amd_smi/nic_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace rocprofsys::pmc::collectors::nic
{

// Data types are owned by the backend layer (the producer); re-exported here so
// pmc consumers keep their existing pmc::collectors::nic::* spellings.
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

static_assert(sizeof(counter_value) == 2 * sizeof(std::uint64_t),
              "counter_value is cached as raw bytes and must not have padding");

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
};

/**
 * @brief Bitfield union for selecting which NIC RDMA metrics to collect.
 *
 * Bit positions (for value access):
 *   - rx_rdma_ucast_bytes = 0      Received unicast bytes
 *   - tx_rdma_ucast_bytes = 1      Transmitted unicast bytes
 *   - rx_rdma_ucast_pkts = 2       Received unicast packets
 *   - tx_rdma_ucast_pkts = 3       Transmitted unicast packets
 *   - rx_rdma_cnp_pkts = 4         Received CNP (congestion) packets
 *   - tx_rdma_cnp_pkts = 5         Transmitted CNP packets
 *   - tx_rdma_ack_timeout = 6      Local ACK timeout errors
 *   - resp_tx_pkt_seq_err = 7      Responder has detected a packet sequence error and
 * issued a NAK
 *   - req_rx_pkt_seq_err = 8       Requester has detected a sequence error via a NAK
 *   - req_rx_impl_nak_seq_err = 9  Requester has received an ACK out of sequence
 */
union enabled_metrics
{
    struct
    {
        std::uint32_t rx_rdma_ucast_bytes     : 1;
        std::uint32_t tx_rdma_ucast_bytes     : 1;
        std::uint32_t rx_rdma_ucast_pkts      : 1;
        std::uint32_t tx_rdma_ucast_pkts      : 1;
        std::uint32_t rx_rdma_cnp_pkts        : 1;
        std::uint32_t tx_rdma_cnp_pkts        : 1;
        std::uint32_t tx_rdma_ack_timeout     : 1;
        std::uint32_t resp_tx_pkt_seq_err     : 1;
        std::uint32_t req_rx_pkt_seq_err      : 1;
        std::uint32_t req_rx_impl_nak_seq_err : 1;
    } bits;
    std::uint32_t value = 0;

    template <typename Archive>
    void serialize(Archive& archive)
    {
        archive(value);
    }
};

// Bit-mask for all NIC RDMA metrics enabled
inline constexpr std::uint32_t NIC_METRICS_COUNT = 10;
inline constexpr std::uint32_t ALL_NIC_METRICS   = (1 << NIC_METRICS_COUNT) - 1;
/**
 * @brief Container for NIC RDMA metrics.
 *
 * These metrics are collected per-port from the NIC and represent
 * cumulative counters for RDMA traffic statistics.
 */
struct metrics
{
    std::uint64_t rx_rdma_ucast_bytes     = 0;
    std::uint64_t tx_rdma_ucast_bytes     = 0;
    std::uint64_t rx_rdma_ucast_pkts      = 0;
    std::uint64_t tx_rdma_ucast_pkts      = 0;
    std::uint64_t rx_rdma_cnp_pkts        = 0;
    std::uint64_t tx_rdma_cnp_pkts        = 0;
    std::uint64_t tx_rdma_ack_timeout     = 0;
    std::uint64_t resp_tx_pkt_seq_err     = 0;
    std::uint64_t req_rx_pkt_seq_err      = 0;
    std::uint64_t req_rx_impl_nak_seq_err = 0;

    template <typename Archive>
    void serialize(Archive& archive)
    {
        archive(rx_rdma_ucast_bytes, tx_rdma_ucast_bytes, rx_rdma_ucast_pkts,
                tx_rdma_ucast_pkts, rx_rdma_cnp_pkts, tx_rdma_cnp_pkts,
                tx_rdma_ack_timeout, resp_tx_pkt_seq_err, req_rx_pkt_seq_err,
                req_rx_impl_nak_seq_err);
    }
};

}  // namespace rocprofsys::pmc::collectors::nic
