// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/pci_bdf.hpp"
#include "library/pmc/readers/nic/types.hpp"
#include "logger/debug.hpp"

#include <fmt/format.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace rocprofsys::pmc::readers::nic
{

// Contract the NIC collector requires of its backend (the data producer).
template <typename Backend>
concept nic_backend_contract =
    requires(const Backend& const_backend, Backend& backend, std::uint32_t port) {
        { const_backend.get_nic_asic_info() } -> std::same_as<asic_info>;
        { const_backend.get_nic_pci_address() } -> std::same_as<pci_address>;
        { const_backend.get_nic_port_info() } -> std::same_as<port_info>;
        { const_backend.get_nic_rdma_info() } -> std::same_as<rdma_info>;
        {
            backend.read_nic_rdma_port_statistics(port)
        } -> std::same_as<std::span<const stat_view>>;
    };

/**
 * @brief NIC device wrapper for collecting RDMA statistics.
 *
 * Wraps a NIC backend and provides methods to query RDMA port statistics
 * including bytes, packets, and CNP metrics. Has zero AMD SMI dependency.
 *
 * Construction reads only what identifies the NIC. discover() reads the device
 * itself, so it is called only for NICs that pass the NIC filter.
 *
 * @tparam Backend The NIC backend type (nic_backend or mock_nic_backend)
 */
template <nic_backend_contract Backend>
class device
{
public:
    using backend_type = Backend;

    /**
     * @brief Construct a NIC device wrapper and read the NIC's identity.
     *
     * Reads the product and vendor names, the first netdev and the PCI address.
     *
     * @param backend Shared pointer to the backend instance (owns the handle)
     * @param logical_index Device index for identification
     */
    device(std::shared_ptr<Backend> backend, size_t logical_index)
    : m_backend{ std::move(backend) }
    , m_index{ logical_index }
    {
        read_identity();
        m_display_name = make_display_name();
    }

    /**
     * @brief Read the RDMA information and the counters of the first RDMA port.
     *
     * @return true if the NIC can be sampled
     */
    [[nodiscard]] bool discover()
    {
        if(!m_pci_address)
        {
            // Without its PCI address the NIC's agent cannot be told apart across PMC
            // re-setups, so the NIC is not sampled. AMD SMI answers from data cached at
            // init, so this is unexpected for a NIC the user asked for.
            LOG_WARNING("NIC device [{}] ({}): PCI address unavailable; NIC not sampled",
                        m_index, m_display_name);
            return false;
        }

        try
        {
            auto const rdma   = m_backend->get_nic_rdma_info();
            m_rdma_port_count = rdma.ports.size();
        } catch(const std::runtime_error& e)
        {
            LOG_DEBUG("NIC device [{}]: {}", m_index, e.what());
            return false;
        }

        if(m_rdma_port_count == 0)
        {
            LOG_DEBUG("NIC device [{}] has no RDMA ports", m_index);
            return false;
        }

        try
        {
            if(m_backend->read_nic_rdma_port_statistics(0).empty())
            {
                LOG_DEBUG("NIC device [{}] has no RDMA statistics available", m_index);
                return false;
            }
        } catch(const std::runtime_error& e)
        {
            LOG_DEBUG("NIC device [{}]: {}", m_index, e.what());
            return false;
        }

        m_supported_metrics.value = ALL_NIC_METRICS;

        LOG_DEBUG("NIC device [{}] ({}) initialized with {} RDMA port(s)", m_index,
                  m_device_name, m_rdma_port_count);

        return true;
    }

    [[nodiscard]] enabled_metrics get_supported_metrics() const noexcept
    {
        return m_supported_metrics;
    }

    [[nodiscard]] size_t get_index() const noexcept { return m_index; }

    /// The netdev, which is what ROCPROFSYS_SAMPLING_AINICS matches against. Empty
    /// when AMD SMI could not report it.
    [[nodiscard]] const std::string& get_name() const noexcept { return m_device_name; }

    /// What names this NIC to a reader: its netdev, or its PCI address when AMD SMI
    /// reports no netdev.
    [[nodiscard]] const std::string& get_display_name() const noexcept
    {
        return m_display_name;
    }

    [[nodiscard]] std::uint16_t get_device_id() const noexcept { return m_device_id; }

    [[nodiscard]] const std::string& get_vendor_name() const noexcept
    {
        return m_vendor_name;
    }

    /**
     * @brief PCI address that, with get_index(), identifies this NIC's agent.
     *
     * @throws std::bad_optional_access if AMD SMI could not report it; such a NIC is
     *         never discovered.
     */
    [[nodiscard]] pci_address get_pci_address() const { return m_pci_address.value(); }

    /// Record the NIC's agent, whose type index names the NIC in trace data.
    void bind_agent(std::size_t agent_type_index) noexcept
    {
        m_agent_type_index = agent_type_index;
    }

    /**
     * @brief Type index of the NIC's agent, which is what its tracks are named by.
     *
     * @throws std::logic_error before bind_agent()
     */
    [[nodiscard]] std::size_t get_agent_type_index() const
    {
        if(!m_agent_type_index)
        {
            throw std::logic_error(fmt::format("NIC device [{}] has no agent", m_index));
        }
        return *m_agent_type_index;
    }

    /**
     * @brief Collect current NIC RDMA metrics.
     *
     * Reads the first RDMA port once and copies the counters that @c metrics has a
     * field for.
     *
     * @return Collected metrics (zeros if query fails)
     */
    [[nodiscard]] metrics get_nic_metrics()
    {
        if(m_rdma_port_count == 0)
        {
            return {};
        }

        try
        {
            return to_metrics(m_backend->read_nic_rdma_port_statistics(0));
        } catch(const std::runtime_error& e)
        {
            LOG_DEBUG("NIC device [{}] metrics query failed: {}", m_index, e.what());
            return {};
        }
    }

private:
    // Counters that metrics has no field for are ignored.
    [[nodiscard]] static metrics to_metrics(std::span<const stat_view> stats)
    {
        static const std::unordered_map<std::string_view, std::uint64_t metrics::*>
            k_metric_fields = { { "rx_rdma_ucast_bytes", &metrics::rx_rdma_ucast_bytes },
                                { "tx_rdma_ucast_bytes", &metrics::tx_rdma_ucast_bytes },
                                { "rx_rdma_ucast_pkts", &metrics::rx_rdma_ucast_pkts },
                                { "tx_rdma_ucast_pkts", &metrics::tx_rdma_ucast_pkts },
                                { "rx_rdma_cnp_pkts", &metrics::rx_rdma_cnp_pkts },
                                { "tx_rdma_cnp_pkts", &metrics::tx_rdma_cnp_pkts },
                                { "tx_rdma_ack_timeout", &metrics::tx_rdma_ack_timeout },
                                { "resp_tx_pkt_seq_err", &metrics::resp_tx_pkt_seq_err },
                                { "req_rx_pkt_seq_err", &metrics::req_rx_pkt_seq_err },
                                { "req_rx_impl_nak_seq_err",
                                  &metrics::req_rx_impl_nak_seq_err } };

        metrics nic_metrics{};
        for(const auto& stat : stats)
        {
            if(auto const field = k_metric_fields.find(stat.name);
               field != k_metric_fields.end())
            {
                nic_metrics.*field->second = stat.value;
            }
        }
        return nic_metrics;
    }

    // AMD SMI answers these from data cached at initialization, so reading them for
    // every NIC, before the NIC filter applies, does not touch the device.
    void read_identity()
    {
        try
        {
            auto const asic = m_backend->get_nic_asic_info();
            m_vendor_name   = asic.vendor_name;
            m_device_id     = asic.device_id;
        } catch(const std::runtime_error& e)
        {
            LOG_DEBUG("NIC device [{}]: {}", m_index, e.what());
        }

        try
        {
            auto const port = m_backend->get_nic_port_info();
            m_device_name   = port.device_name;
        } catch(const std::runtime_error& e)
        {
            LOG_DEBUG("NIC device [{}]: {}", m_index, e.what());
        }

        try
        {
            m_pci_address = m_backend->get_nic_pci_address();
        } catch(const std::runtime_error& e)
        {
            // discover() warns, so that a NIC the user did not select is passed over
            // quietly.
            LOG_DEBUG("NIC device [{}]: {}", m_index, e.what());
        }
    }

    // The netdev names the NIC, because it is the string the user passes to
    // ROCPROFSYS_SAMPLING_AINICS. The PCI address stands in when AMD SMI reports no
    // netdev, and the AMD SMI index when it reports neither, so a NIC is never nameless.
    [[nodiscard]] std::string make_display_name() const
    {
        if(!m_device_name.empty())
        {
            return m_device_name;
        }
        if(m_pci_address)
        {
            return common::format_pci_bdf_from_location_id(m_pci_address->domain,
                                                           m_pci_address->location_id);
        }
        return fmt::format("AMD SMI index {}", m_index);
    }

    std::shared_ptr<Backend>   m_backend;
    enabled_metrics            m_supported_metrics;
    const size_t               m_index;
    std::string                m_device_name;
    std::string                m_display_name;
    std::string                m_vendor_name;
    std::uint16_t              m_device_id = 0;
    std::optional<pci_address> m_pci_address;
    std::size_t                m_rdma_port_count = 0;
    std::optional<std::size_t> m_agent_type_index;
};

}  // namespace rocprofsys::pmc::readers::nic
