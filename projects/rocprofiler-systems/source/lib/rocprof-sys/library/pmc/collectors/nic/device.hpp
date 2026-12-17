// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/clocks.hpp"
#include "common/pci_bdf.hpp"
#include "library/pmc/collectors/nic/counter_selection.hpp"
#include "library/pmc/collectors/nic/sample.hpp"
#include "library/pmc/collectors/nic/types.hpp"
#include "logger/debug.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::pmc::collectors::nic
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

// Contract of the clock that stamps each port read.
template <typename Clock>
concept nic_clock_contract = requires {
    { Clock::now_ns() } -> std::same_as<std::uint64_t>;
};

/**
 * @brief The trace timeline's clock, which stamps NIC samples outside of tests.
 */
struct timeline_clock
{
    [[nodiscard]] static std::uint64_t now_ns() noexcept
    {
        return clocks::timeline::now_ns();
    }
};

/**
 * @brief NIC device wrapper for sampling RDMA port counters.
 *
 * Wraps a NIC backend and has zero AMD SMI dependency. Construction reads only what
 * identifies the NIC. discover() reads the device itself, so it is called only for
 * NICs that pass the NIC filter.
 *
 * @tparam Backend The NIC backend type (nic_backend or mock_nic_backend)
 * @tparam Clock   Stamps each port read
 */
template <nic_backend_contract Backend, nic_clock_contract Clock = timeline_clock>
class device
{
public:
    using backend_type = Backend;

    /**
     * @brief Construct a NIC device wrapper and read the NIC's identity.
     *
     * Reads the vendor name and PCI device id, the first netdev and the PCI address,
     * then builds the name messages give this NIC.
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
        m_label        = make_label();
    }

    /**
     * @brief Find the counters to sample: those of each port that @p selection selects.
     *
     * Lists the RDMA ports once and reads each of the first @p max_ports ports once. A
     * port whose read fails is left out with a warning. Counter ids are dense, in port
     * order and then name order, so the same NIC and selection always get the same ids.
     */
    [[nodiscard]] discovery_result discover(const counter_selection& selection,
                                            std::size_t              max_ports)
    {
        if(!m_pci_address)
        {
            return { .outcome = discovery_outcome::no_pci_address };
        }

        std::vector<rdma_port> rdma_ports;
        try
        {
            rdma_ports = m_backend->get_nic_rdma_info().ports;
        } catch(const std::runtime_error& e)
        {
            return { .outcome = discovery_outcome::no_rdma_port, .error = e.what() };
        }
        if(rdma_ports.empty())
        {
            return { .outcome = discovery_outcome::no_rdma_port };
        }
        rdma_ports.resize(std::min(rdma_ports.size(), max_ports));

        auto             ports = read_counter_names(std::move(rdma_ports));
        discovery_result result{ .counter_names = unique_counter_names(ports) };
        m_ports = select_counters(std::move(ports), selection);
        m_samples.resize(m_ports.size());

        if(result.counter_names.empty())
        {
            result.outcome = discovery_outcome::no_rdma_counters;
        }
        else if(m_ports.empty())
        {
            result.outcome = discovery_outcome::no_selected_counters;
        }
        return result;
    }

    /**
     * @brief Record the NIC's agent, whose type index names the NIC in trace data.
     *
     * From here on the NIC's messages carry that index, the one its tracks show.
     */
    void bind_agent(std::size_t agent_type_index)
    {
        m_agent_type_index = agent_type_index;
        m_label            = make_label();
    }

    /**
     * @brief Type index of the NIC's agent.
     *
     * @throws std::logic_error before bind_agent()
     */
    [[nodiscard]] std::size_t get_agent_type_index() const
    {
        if(!m_agent_type_index)
        {
            throw std::logic_error(fmt::format("{} has no agent", m_label));
        }
        return *m_agent_type_index;
    }

    /**
     * @brief The counters discover() selected, in id order.
     */
    [[nodiscard]] std::vector<counter> get_counters() const
    {
        std::vector<counter> counters;
        for(const auto& port : m_ports)
        {
            auto selected = port.counters | std::views::filter(&known_counter::selected) |
                            std::views::transform([&port](const known_counter& known) {
                                return counter{ .id   = known.id,
                                                .name = known.name,
                                                .port = port.port };
                            });
            counters.insert(counters.end(), selected.begin(), selected.end());
        }
        return counters;
    }

    /**
     * @brief Read each port once; one sample per port.
     *
     * Each sample is stamped when its port's read returns. A port whose read fails gets
     * a sample with no entries, which stores nothing, and its failure is logged once.
     *
     * @throws std::runtime_error when every port read fails
     * @throws std::logic_error before bind_agent()
     */
    [[nodiscard]] const std::vector<port_sample>& sample_ports()
    {
        const auto  agent_index  = static_cast<std::uint32_t>(get_agent_type_index());
        std::size_t failed_reads = 0;
        for(std::size_t i = 0; i < m_ports.size(); ++i)
        {
            m_samples[i].device_id = agent_index;
            if(!read_port(m_ports[i], m_samples[i]))
            {
                ++failed_reads;
            }
        }
        if(failed_reads == m_ports.size())
        {
            throw std::runtime_error(
                fmt::format("{}: every RDMA port read failed", m_label));
        }
        return m_samples;
    }

    [[nodiscard]] size_t get_index() const noexcept { return m_index; }

    /// The netdev, which is what ROCPROFSYS_SAMPLING_AINICS matches against. Empty
    /// when AMD SMI could not report it.
    [[nodiscard]] const std::string& get_name() const noexcept { return m_device_name; }

    /// What names this NIC in a list of NICs: its netdev, or the best identity AMD SMI
    /// gave for it.
    [[nodiscard]] const std::string& get_display_name() const noexcept
    {
        return m_display_name;
    }

    /// How a message about this one NIC names it: "NIC [<track index>] (<netdev>)"
    /// once the agent is bound, "NIC device <netdev>" before that.
    [[nodiscard]] const std::string& describe() const noexcept { return m_label; }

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

private:
    // A counter that its port reported at discovery.
    struct known_counter
    {
        std::string   name;
        bool          selected = false;
        std::uint64_t id       = 0;  ///< valid when selected
    };

    struct sampled_port
    {
        rdma_port                  port;
        std::vector<known_counter> counters;  ///< sorted by name, searched on every read
        bool                       failure_reported = false;
    };

    // Reads each port once, for the names of its counters. A port whose read fails is
    // left out.
    [[nodiscard]] std::vector<sampled_port> read_counter_names(
        std::vector<rdma_port> rdma_ports)
    {
        std::vector<sampled_port> ports;
        ports.reserve(rdma_ports.size());
        for(auto& rdma : rdma_ports)
        {
            std::span<const stat_view> stats;
            try
            {
                stats = m_backend->read_nic_rdma_port_statistics(rdma.index);
            } catch(const std::runtime_error& e)
            {
                LOG_WARNING("{}: RDMA port {} is not sampled: {}", m_label, rdma.index,
                            e.what());
                continue;
            }
            auto names = stats | std::views::transform([](const stat_view& stat) {
                             return known_counter{ .name = std::string{ stat.name } };
                         });

            std::vector<known_counter> counters(names.begin(), names.end());
            std::ranges::sort(counters, {}, &known_counter::name);
            ports.push_back({ .port = std::move(rdma), .counters = std::move(counters) });
        }
        return ports;
    }

    [[nodiscard]] static std::vector<std::string> unique_counter_names(
        const std::vector<sampled_port>& ports)
    {
        std::vector<std::string> names;
        for(const auto& port : ports)
        {
            auto port_names = port.counters | std::views::transform(&known_counter::name);
            names.insert(names.end(), port_names.begin(), port_names.end());
        }
        std::ranges::sort(names);
        const auto duplicates = std::ranges::unique(names);
        names.erase(duplicates.begin(), duplicates.end());
        return names;
    }

    // Gives each selected counter its id, and drops the ports that have none: they are
    // never read again.
    [[nodiscard]] static std::vector<sampled_port> select_counters(
        std::vector<sampled_port> ports, const counter_selection& selection)
    {
        std::uint64_t next_id = 0;
        for(auto& port : ports)
        {
            for(auto& known :
                port.counters |
                    std::views::filter([&selection](const known_counter& item) {
                        return selection.selects(item.name);
                    }))
            {
                known.selected = true;
                known.id       = next_id++;
            }
        }
        std::erase_if(ports, [](const sampled_port& port) {
            return std::ranges::none_of(port.counters, &known_counter::selected);
        });
        return ports;
    }

    // Fills @p sample with the selected counters of one read of @p port. False, with no
    // entries, when the read fails.
    bool read_port(sampled_port& port, port_sample& sample)
    {
        sample.entries.clear();
        std::span<const stat_view> stats;
        try
        {
            stats = m_backend->read_nic_rdma_port_statistics(port.port.index);
        } catch(const std::runtime_error& e)
        {
            if(!std::exchange(port.failure_reported, true))
            {
                LOG_WARNING("{}: reading RDMA port {} failed, so the port has gaps in "
                            "its samples: {}",
                            m_label, port.port.index, e.what());
            }
            return false;
        }
        sample.timestamp = Clock::now_ns();
        for(const auto& stat : stats)
        {
            if(const auto sampled_id = counter_id(port, stat.name))
            {
                sample.entries.push_back(
                    { .counter_id = *sampled_id, .value = stat.value });
            }
        }
        return true;
    }

    // The id of a counter of @p port, or nullopt when it is not sampled. A counter the
    // port did not report at discovery logs one warning, then counts as not selected:
    // its pmc_info was never registered.
    [[nodiscard]] std::optional<std::uint64_t> counter_id(sampled_port&    port,
                                                          std::string_view counter_name)
    {
        const auto found = std::ranges::lower_bound(port.counters, counter_name, {},
                                                    &known_counter::name);
        if(found != port.counters.end() && found->name == counter_name)
        {
            return found->selected ? std::optional{ found->id } : std::nullopt;
        }
        LOG_WARNING("{}: RDMA port {} reports counter '{}', which it did not report at "
                    "discovery; the counter is not sampled",
                    m_label, port.port.index, counter_name);
        port.counters.insert(found, known_counter{ .name = std::string{ counter_name } });
        return std::nullopt;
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
            LOG_DEBUG("NIC device {}: {}", make_display_name(), e.what());
        }

        try
        {
            auto const port = m_backend->get_nic_port_info();
            m_device_name   = port.device_name;
        } catch(const std::runtime_error& e)
        {
            LOG_DEBUG("NIC device {}: {}", make_display_name(), e.what());
        }

        try
        {
            m_pci_address = m_backend->get_nic_pci_address();
        } catch(const std::runtime_error& e)
        {
            // Without its PCI address the NIC's agent cannot be told apart across PMC
            // re-setups, so the NIC is not sampled. AMD SMI answers from data cached at
            // init, so this is unexpected even when every NIC is selected.
            LOG_WARNING("NIC device {}: PCI address unavailable ({}); NIC not sampled",
                        make_display_name(), e.what());
        }
    }

    // The netdev names the NIC, because it is the string the user passes to
    // ROCPROFSYS_SAMPLING_AINICS. The fallbacks name the NIC in full rather than by a
    // bare "[k]", which everywhere else means the index of its tracks.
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

    [[nodiscard]] std::string make_label() const
    {
        return m_agent_type_index
                   ? fmt::format("NIC [{}] ({})", *m_agent_type_index, m_display_name)
                   : fmt::format("NIC device {}", m_display_name);
    }

    std::shared_ptr<Backend>   m_backend;
    const size_t               m_index;
    std::string                m_device_name;
    std::string                m_display_name;
    std::string                m_label;
    std::string                m_vendor_name;
    std::uint16_t              m_device_id = 0;
    std::optional<pci_address> m_pci_address;
    std::optional<std::size_t> m_agent_type_index;
    std::vector<sampled_port>  m_ports;    ///< the ports that have a selected counter
    std::vector<port_sample>   m_samples;  ///< one per port of m_ports, reused
};

}  // namespace rocprofsys::pmc::collectors::nic
