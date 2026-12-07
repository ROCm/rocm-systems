// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/env_vars.hpp"
#include "common/version.hpp"
#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "library/pmc/collectors/nic/counter_selection.hpp"
#include "library/pmc/collectors/nic/sample.hpp"
#include "library/pmc/collectors/nic/types.hpp"
#include "library/pmc/common/types.hpp"
#include "logger/debug.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

namespace rocprofsys::pmc::collectors::nic
{

using ::rocprofsys::pmc::device_selection_mode;
using ::rocprofsys::pmc::device_type;
using ::rocprofsys::pmc::nic_device_filter;

/**
 * @brief Traits type for NIC collector configuration.
 *
 * Defines types, constants, and customization points for the base collector template
 * to work with NIC devices via AMD SMI.
 *
 * @note This traits class bridges the NIC-specific requirements to the base::collector:
 * - Name-based device filtering (vs GPU's index-based filtering)
 * - Counters discovered per NIC and selected by name pattern
 * - Agent registration during device enumeration
 *
 * @tparam BackendProvider Device provider type.
 * @tparam DeviceType      Concrete device type; exposes @c backend_type so traits
 *                         stay decoupled from the AMD SMI backend headers.
 */
template <typename BackendProvider, typename DeviceType>
struct nic_traits
{
    using metrics_t         = std::vector<port_sample>;
    using enabled_metrics_t = counter_selection;
    using backend_t         = DeviceType::backend_type;
    using device_t          = DeviceType;
    using device_ptr_t      = std::shared_ptr<device_t>;
    using container_t       = std::vector<device_ptr_t>;

    static constexpr const char* device_name = "NIC";
    struct device_entry
    {
        device_ptr_t device;
        // Required by base::collector; discover() has already applied the selection.
        enabled_metrics_t supported_metrics;
    };

    template <typename Settings>
    [[nodiscard]] static nic_device_filter get_device_filter()
    {
        return Settings::get_nic_device_filter();
    }

    template <typename Settings>
    [[nodiscard]] static enabled_metrics_t get_enabled_metrics()
    {
        return Settings::get_nic_enabled_metrics();
    }

    template <typename Cache>
    static void init_pmc_metadata(const device_ptr_t& device)
    {
        Cache::initialize_pmc_metadata(device->get_agent_type_index(),
                                       device->get_counters());
    }

    [[nodiscard]] static const metrics_t& get_metrics(
        const device_ptr_t& device, [[maybe_unused]] const enabled_metrics_t& enabled,
        [[maybe_unused]] std::uint64_t timestamp)
    {
        return device->sample_ports();
    }

    template <typename Settings, typename Provider>
    [[nodiscard]] static std::vector<device_entry> enumerate_devices(
        std::shared_ptr<Provider> provider)
    {
        const auto filter = get_device_filter<Settings>();
        if(filter.mode == device_selection_mode::none)
        {
            LOG_DEBUG("{} sampling disabled via configuration", device_name);
            return {};
        }

        const auto selection = get_enabled_metrics<Settings>();
        if(selection.selects_nothing())
        {
            LOG_WARNING("{} selects no NIC counter, so no NIC is sampled",
                        env_vars::AINIC_METRICS);
            return {};
        }

        auto devices = provider->template get_nic_devices<device_t>();
        LOG_DEBUG("Discovered {} NIC device(s) via AMD SMI", devices.size());
        report_missing_nics(filter, devices);
        if(devices.empty())
        {
            return {};
        }

        auto entries = discover_devices(devices, filter, selection,
                                        max_rdma_ports(provider->get_version()));
        register_nic_agents(entries);
        return entries;
    }

    static void register_nic_agents(const std::vector<device_entry>& entries)
    {
        auto& manager = get_agent_manager_instance();
        for(const auto& entry : entries)
        {
            auto& device = *entry.device;
            if(const auto registered = find_registered_agent(device))
            {
                LOG_DEBUG("NIC device [{}] ({}) keeps agent {}", device.get_index(),
                          device.get_name(), registered->device_type_index);
                device.bind_agent(registered->device_type_index);
                continue;
            }

            // The NIC type index this agent receives from insert_agent().
            const auto node_id = static_cast<std::uint32_t>(
                manager.get_agents_by_type(agent_type::nic).size());
            const auto logical_id = static_cast<std::int32_t>(node_id);
            const auto address    = device.get_pci_address();
            // The netdev fills every field a product name would: AMD SMI reads the NIC's
            // product name from PCI VPD, which only root may open, and the netdev is what
            // the user knows the NIC by. The rocprofiler-sdk names CPU agents the same
            // way, copying their name into their product name.
            agent nic_agent{ .type                 = agent_type::nic,
                             .device_id            = device.get_device_id(),
                             .node_id              = node_id,
                             .logical_node_id      = logical_id,
                             .logical_node_type_id = logical_id,
                             .name                 = device.get_display_name(),
                             .model_name           = device.get_display_name(),
                             .vendor_name          = device.get_vendor_name(),
                             .product_name         = device.get_display_name(),
                             .location_id          = address.location_id,
                             .domain               = address.domain };
            manager.insert_agent(nic_agent);
            device.bind_agent(nic_agent.device_type_index);
        }
    }

private:
    [[nodiscard]] static std::vector<device_entry> discover_devices(
        container_t& devices, const nic_device_filter& filter,
        const counter_selection& selection, std::size_t max_ports)
    {
        std::vector<device_entry> entries;
        std::vector<std::string>  counter_names;
        for(auto& device : devices)
        {
            if(!is_selected(filter, *device))
            {
                LOG_DEBUG("NIC device [{}] ({}) excluded by {}", device->get_index(),
                          device->get_name(), env_vars::SAMPLING_AINICS);
                continue;
            }

            auto result = device->discover(selection, max_ports);
            counter_names.insert(counter_names.end(), result.counter_names.begin(),
                                 result.counter_names.end());
            if(result.outcome != discovery_outcome::sampled)
            {
                report_skipped_nic(*device, result, filter.mode);
                continue;
            }

            LOG_INFO("NIC device [{}] ({}) enabled for PMC sampling with {} counter(s)",
                     device->get_index(), device->get_name(),
                     device->get_counters().size());
            entries.push_back(device_entry{ std::move(device), {} });
        }
        warn_unmatched_entries(selection, std::move(counter_names));
        return entries;
    }

    [[nodiscard]] static bool is_selected(const nic_device_filter& filter,
                                          const device_t&          device)
    {
        switch(filter.mode)
        {
            case device_selection_mode::all: return true;
            case device_selection_mode::none: return false;
            case device_selection_mode::specific:
                return filter.names.contains(device.get_name());
            default:
                throw std::logic_error(fmt::format("device_selection_mode {} not handled",
                                                   static_cast<int>(filter.mode)));
        }
    }

    // AMD SMI 27.3.0 is the first version whose RDMA port index runs across all the
    // RDMA devices of a NIC. Before it, both meanings of the index shipped as 27.2.0
    // (ROCm/rocm-systems#12724), so only port 0 is read correctly by every version.
    [[nodiscard]] static std::size_t max_rdma_ports(const pmc::version& lib_version)
    {
        constexpr common::version k_flat_port_index_version{ .major = 27,
                                                             .minor = 3,
                                                             .patch = 0 };
        const auto&               numbers = lib_version.numeric_representation;
        const common::version     runtime{ .major = numbers.major,
                                           .minor = numbers.minor,
                                           .patch = numbers.release };
        if(runtime >= k_flat_port_index_version)
        {
            return std::numeric_limits<std::size_t>::max();
        }
        LOG_INFO("AMD SMI {}.{}.{} is older than 27.3.0, so only RDMA port 0 of each NIC "
                 "is sampled",
                 runtime.major, runtime.minor, runtime.patch);
        return 1;
    }

    // A NIC the user named that AMD SMI does not report is an error. Profiling continues
    // without it, as it does for the GPU and CPU selections.
    static void report_missing_nics(const nic_device_filter& filter,
                                    const container_t&       devices)
    {
        if(filter.mode != device_selection_mode::specific)
        {
            return;
        }
        auto netdevs = devices | std::views::transform(
                                     [](const device_ptr_t& device) -> std::string {
                                         return device->get_name();
                                     });
        const std::set<std::string> available(netdevs.begin(), netdevs.end());
        for(const auto& requested :
            filter.names | std::views::filter([&available](const std::string& name) {
                return !available.contains(name);
            }))
        {
            LOG_ERROR(
                "Requested NIC '{}' is not sampled: not found. Available NICs: [{}]",
                requested, fmt::join(available, ", "));
        }
    }

    // A NIC the user named gets one error with the reason. Under "all", a NIC without
    // RDMA is normal, and a missing PCI address was warned about when the device was
    // built; a NIC with counters but none selected is a warning, because the user's
    // counter list probably names another driver's counters.
    static void report_skipped_nic(const device_t& device, const discovery_result& result,
                                   device_selection_mode mode)
    {
        const auto reason = skip_reason(result);
        if(mode == device_selection_mode::specific)
        {
            LOG_ERROR("Requested NIC '{}' is not sampled: {}", device.get_name(), reason);
        }
        else if(result.outcome == discovery_outcome::no_selected_counters)
        {
            LOG_WARNING("NIC device [{}] ({}) is not sampled: {}", device.get_index(),
                        device.get_name(), reason);
        }
        else
        {
            LOG_DEBUG("NIC device [{}] ({}) is not sampled: {}", device.get_index(),
                      device.get_name(), reason);
        }
    }

    [[nodiscard]] static std::string skip_reason(const discovery_result& result)
    {
        switch(result.outcome)
        {
            case discovery_outcome::no_pci_address: return "no PCI address";
            case discovery_outcome::no_rdma_port:
                return result.error.empty()
                           ? std::string{ "no RDMA port" }
                           : fmt::format("no RDMA port ({})", result.error);
            case discovery_outcome::no_rdma_counters: return "no RDMA counters";
            case discovery_outcome::no_selected_counters:
                return fmt::format("{} selects none of its counters: [{}]",
                                   env_vars::AINIC_METRICS,
                                   fmt::join(result.counter_names, ", "));
            default:
                throw std::logic_error(
                    fmt::format("discovery_outcome {} is not a reason to skip a NIC",
                                static_cast<int>(result.outcome)));
        }
    }

    // One counter list is meant to work across drivers, so an entry that no NIC of this
    // host reports is a warning.
    static void warn_unmatched_entries(const counter_selection& selection,
                                       std::vector<std::string> counter_names)
    {
        if(counter_names.empty())
        {
            return;
        }
        std::ranges::sort(counter_names);
        const auto duplicates = std::ranges::unique(counter_names);
        counter_names.erase(duplicates.begin(), duplicates.end());

        const auto unmatched = selection.unmatched_entries(counter_names);
        if(!unmatched.empty())
        {
            LOG_WARNING(
                "{} entries [{}] match no counter of the selected NICs. Available "
                "counters: [{}]",
                env_vars::AINIC_METRICS, fmt::join(unmatched, ", "),
                fmt::join(counter_names, ", "));
        }
    }

    // Each PMC re-setup, which follows any fork, enumerates the same NICs again. A NIC
    // keeps its agent when its PCI address matches, which is the NIC's identity and is
    // always known, since a NIC without one is never sampled. The agent's device id
    // cannot help: it is the PCI device id, which two identical NICs share.
    [[nodiscard]] static std::shared_ptr<const agent> find_registered_agent(
        const device_t& device)
    {
        const auto address = device.get_pci_address();
        const auto agents =
            get_agent_manager_instance().get_agents_by_type(agent_type::nic);
        const auto found = std::ranges::find_if(agents, [&](const auto& candidate) {
            return candidate->domain == address.domain &&
                   candidate->location_id == address.location_id;
        });
        return found == agents.end() ? nullptr : *found;
    }
};

}  // namespace rocprofsys::pmc::collectors::nic
