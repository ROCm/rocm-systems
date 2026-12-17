// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "library/pmc/collectors/nic/device.hpp"
#include "library/pmc/collectors/nic/types.hpp"
#include "library/pmc/common/types.hpp"
#include "logger/debug.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <stdexcept>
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
 * - Device context storage for NIC-specific API signatures (device_name, product_name)
 * - Agent registration during device enumeration
 *
 * @tparam BackendProvider Device provider type.
 * @tparam DeviceType      Concrete device type; exposes @c backend_type so traits
 *                         stay decoupled from the AMD SMI backend headers.
 */
template <typename BackendProvider, typename DeviceType>
struct nic_traits
{
    using metrics_t         = pmc::collectors::nic::metrics;
    using enabled_metrics_t = pmc::collectors::nic::enabled_metrics;
    using backend_t         = DeviceType::backend_type;
    using device_t          = DeviceType;
    using device_ptr_t      = std::shared_ptr<device_t>;
    using container_t       = std::vector<device_ptr_t>;

    static constexpr const char* device_name = "NIC";
    struct device_entry
    {
        device_ptr_t      device;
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
        const auto registered = find_registered_agent(*device);
        if(!registered)
        {
            throw std::logic_error(
                fmt::format("NIC device [{}] ({}) has no registered agent",
                            device->get_index(), device->get_name()));
        }
        Cache::initialize_pmc_metadata(registered->device_type_index,
                                       device->get_display_name());
    }

    [[nodiscard]] static metrics_t get_metrics(
        const device_ptr_t& device, [[maybe_unused]] const enabled_metrics_t& enabled,
        [[maybe_unused]] std::uint64_t timestamp)
    {
        return device->get_nic_metrics();
    }

    template <typename Settings, typename Provider>
    [[nodiscard]] static std::vector<device_entry> enumerate_devices(
        std::shared_ptr<Provider> provider)
    {
        std::vector<device_entry> entries;
        auto                      filter = get_device_filter<Settings>();

        if(filter.mode == device_selection_mode::none)
        {
            LOG_DEBUG("{} sampling disabled via configuration", device_name);
            return entries;
        }

        auto devices = provider->template get_nic_devices<device_t>();

        LOG_DEBUG("Discovered {} AI NIC device(s) via AMD SMI", devices.size());

        std::set<std::string> available_names;
        for(const auto& device : devices)
        {
            available_names.insert(device->get_name());
        }

        for(auto& device : devices)
        {
            bool should_include = false;
            switch(filter.mode)
            {
                case device_selection_mode::all: should_include = true; break;
                // Unreachable (early return above), kept for switch exhaustiveness
                case device_selection_mode::none: should_include = false; break;
                case device_selection_mode::specific:
                    should_include = filter.names.count(device->get_name()) > 0;
                    break;
            }

            if(should_include)
            {
                if(!device->is_supported())
                {
                    // Warn only when the user explicitly requested this device; under
                    // ALL an unsupported (e.g. non-RDMA) NIC is expected, not an error.
                    if(filter.mode == device_selection_mode::specific)
                    {
                        LOG_WARNING("Requested NIC device [{}] ({}) has no supported "
                                    "RDMA metrics, skipping",
                                    device->get_index(), device->get_name());
                    }
                    else
                    {
                        LOG_DEBUG("NIC device [{}] ({}) has no supported RDMA metrics, "
                                  "skipping",
                                  device->get_index(), device->get_name());
                    }
                    continue;
                }
                LOG_INFO("NIC device [{}] ({}) enabled for AI NIC PMC sampling",
                         device->get_index(), device->get_name());
                auto const supported = device->get_supported_metrics();
                entries.push_back(device_entry{ std::move(device), supported });
            }
            else
            {
                LOG_DEBUG(
                    "NIC device [{}] ({}) excluded by ROCPROFSYS_SAMPLING_AINICS filter",
                    device->get_index(), device->get_name());
            }
        }

        warn_invalid_names(filter, available_names);
        register_nic_agents(entries);

        return entries;
    }

    static void warn_invalid_names(const nic_device_filter&     filter,
                                   const std::set<std::string>& available_names)
    {
        if(filter.mode != device_selection_mode::specific)
        {
            return;
        }
        if(available_names.empty())
        {
            LOG_WARNING("No AI NIC devices were discovered.");
            return;
        }
        for(const auto& requested : filter.names)
        {
            if(!available_names.contains(requested))
            {
                LOG_WARNING("Requested AI NIC device '{}' not found. "
                            "Available device(s): [{}]",
                            requested, fmt::join(available_names, ", "));
            }
        }
    }

    static void register_nic_agents(const std::vector<device_entry>& entries)
    {
        auto& manager = get_agent_manager_instance();
        for(const auto& entry : entries)
        {
            const auto& device = *entry.device;
            if(const auto registered = find_registered_agent(device))
            {
                LOG_DEBUG("NIC device [{}] ({}) keeps agent {}", device.get_index(),
                          device.get_name(), registered->device_type_index);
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
        }
    }

private:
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
