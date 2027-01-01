// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/env_vars.hpp"
#include "common/version.hpp"
#include "core/agent.hpp"
#include "core/agent_manager.hpp"
#include "library/pmc/common/types.hpp"
#include "library/pmc/readers/nic/counter_selection.hpp"
#include "library/pmc/readers/nic/types.hpp"
#include "logger/debug.hpp"

#include <algorithm>
#include <atomic>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

namespace rocprofsys::pmc::readers::nic
{

using ::rocprofsys::pmc::device_selection_mode;
using ::rocprofsys::pmc::device_type;
using ::rocprofsys::pmc::nic_device_filter;

/**
 * @brief Emits the NIC discovery report once per process.
 *
 * enumerate_devices() runs again whenever the process sampler is set up again, which a
 * new profiler session does, but AMD SMI takes its NIC list at initialization and the
 * counter selection comes from the environment, so every later run would repeat the
 * same report word for word.
 */
struct report_once_per_process
{
    [[nodiscard]] static bool should_report() noexcept
    {
        static std::atomic<bool> s_reported{ false };
        return !s_reported.exchange(true);
    }
};

/**
 * @brief Traits type for NIC collector configuration.
 *
 * Holds what the NIC poller needs that is specific to NICs:
 * - Name-based device filtering (vs GPU's index-based filtering)
 * - Counters discovered per NIC and selected by name pattern
 * - Agent registration during device enumeration
 *
 * @tparam BackendProvider Device provider type.
 * @tparam DeviceType      Concrete device type.
 * @tparam ReportPolicy    Decides whether an enumeration emits its discovery report.
 */
template <typename BackendProvider, typename DeviceType,
          typename ReportPolicy = report_once_per_process>
struct nic_traits
{
    using enabled_metrics_t = counter_selection;
    using device_t          = DeviceType;
    using device_ptr_t      = std::shared_ptr<device_t>;
    using container_t       = std::vector<device_ptr_t>;

    static constexpr const char* device_name = "NIC";
    struct device_entry
    {
        device_ptr_t device;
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

        const auto       selection = get_enabled_metrics<Settings>();
        discovery_report report;
        if(selection.selects_nothing())
        {
            // Reported, not logged here, so that a run says it once however many times
            // the PMC sources are set up.
            report.selects_no_counter =
                fmt::format("{} selects no NIC counter, so no NIC is sampled",
                            env_vars::AINIC_METRICS);
            emit_report(report, {}, selection);
            return {};
        }

        auto devices = provider->template get_nic_devices<device_t>();
        LOG_DEBUG("Discovered {} NIC device(s) via AMD SMI", devices.size());

        const auto& version = provider->get_version();
        report.old_amd_smi  = old_amd_smi_note(version);
        collect_missing_nics(filter, devices, report);
        auto entries = discover_devices(
            devices, filter,
            { .selection = selection, .max_ports = max_rdma_ports(version) }, report);
        register_nic_agents(entries);
        emit_report(report, entries, selection);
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
                device.bind_agent(registered->device_type_index);
                LOG_DEBUG("{} keeps its agent across the PMC re-setup",
                          device.describe());
                continue;
            }

            // The NIC type index this agent receives from insert_agent().
            const auto node_id = static_cast<std::uint32_t>(
                manager.get_agents_by_type(agent_type::nic).size());
            const auto logical_id = static_cast<std::int32_t>(node_id);
            const auto address    = device.get_pci_address();
            // The netdev names the agent in every field a user sees: it is what the
            // user knows the NIC by, and what ROCPROFSYS_SAMPLING_AINICS matches. AMD
            // SMI reads a NIC's marketing name from its PCI VPD node, which only root
            // may open, so there is no vendor model name to record.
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
    // Why a skipped NIC is worth a message, which decides both its severity and the
    // words that name it.
    enum class skip_notice : std::uint8_t
    {
        requested,  ///< the user named this NIC, so not sampling it is an error
        unmatched,  ///< the counter list matched none of its counters: a warning
        routine,    ///< a NIC without RDMA under "all": expected, so debug only
    };

    // Groups the NICs that one message covers. The counter set is part of the key
    // because a single ROCPROFSYS_AINIC_METRICS value can target several drivers, so
    // NICs that report different counters each explain themselves, while NICs that
    // report the same counters share one message.
    struct skip_key
    {
        skip_notice              notice = skip_notice::routine;
        std::string              reason;
        std::vector<std::string> counter_names;  ///< what the NIC reports, for debug

        auto operator<=>(const skip_key&) const = default;
    };

    // What one enumeration learned about the NICs it did not sample, collected so the
    // messages can be grouped and emitted once, after every agent has bound.
    struct discovery_report
    {
        std::set<std::string>                        available;  ///< NICs by netdev
        std::vector<std::string>                     missing;    ///< named, not found
        std::vector<std::string>                     excluded;   ///< not selected
        std::map<skip_key, std::vector<std::string>> skipped;
        std::vector<std::string> counter_names;   ///< reported by the selected NICs
        std::vector<std::string> partly_sampled;  ///< sampled, but not on every port
        std::string              old_amd_smi;     ///< why ports were left out, if they
                                                  ///< were
        std::string selects_no_counter;           ///< why no NIC is sampled, if none is
    };

    // What every selected NIC is asked to discover.
    struct discovery_request
    {
        const counter_selection& selection;
        std::size_t              max_ports = 0;  ///< RDMA ports AMD SMI indexes reliably
    };

    [[nodiscard]] static std::vector<device_entry> discover_devices(
        container_t& devices, const nic_device_filter& filter,
        const discovery_request& request, discovery_report& report)
    {
        std::vector<device_entry> entries;
        for(auto& device : devices)
        {
            if(!is_selected(filter, *device))
            {
                report.excluded.push_back(device->get_display_name());
                continue;
            }

            auto result = device->discover(request.selection, request.max_ports);
            report.counter_names.insert(report.counter_names.end(),
                                        result.counter_names.begin(),
                                        result.counter_names.end());
            if(result.outcome != discovery_outcome::sampled)
            {
                skip_key key{ .notice        = notice_for(filter.mode, result.outcome),
                              .reason        = skip_reason(result),
                              .counter_names = std::move(result.counter_names) };
                report.skipped[std::move(key)].push_back(device->get_display_name());
                continue;
            }
            if(result.unsampled_ports > 0)
            {
                report.partly_sampled.push_back(device->get_display_name());
            }
            entries.push_back(device_entry{ std::move(device) });
        }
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
        return 1;
    }

    // The text of the version note, so the report can give it next to the NICs it cost
    // ports.
    [[nodiscard]] static std::string old_amd_smi_note(const pmc::version& lib_version)
    {
        const auto& numbers = lib_version.numeric_representation;
        return fmt::format("AMD SMI {}.{}.{} is older than 27.3.0, so only RDMA port 0 "
                           "of each NIC is sampled",
                           numbers.major, numbers.minor, numbers.release);
    }

    // Lists the NICs the user can name, which is every NIC that has a netdev, and the
    // names they gave that match none of them.
    static void collect_missing_nics(const nic_device_filter& filter,
                                     const container_t& devices, discovery_report& report)
    {
        if(filter.mode != device_selection_mode::specific)
        {
            return;
        }
        for(const auto& device : devices)
        {
            // A NIC without a netdev cannot be named in the setting, so it is not
            // offered as an alternative.
            if(!device->get_name().empty())
            {
                report.available.insert(device->get_name());
            }
        }
        auto missing =
            filter.names | std::views::filter([&report](const std::string& name) {
                return !report.available.contains(name);
            });
        report.missing.assign(missing.begin(), missing.end());
    }

    /**
     * @brief Emit the discovery report, which @c ReportPolicy limits to once per run.
     *
     * Runs after register_nic_agents(), so a sampled NIC is named by the index its
     * tracks carry.
     */
    static void emit_report(const discovery_report&          report,
                            const std::vector<device_entry>& entries,
                            const counter_selection&         selection)
    {
        if(!ReportPolicy::should_report())
        {
            return;
        }
        if(!report.selects_no_counter.empty())
        {
            LOG_WARNING("{}", report.selects_no_counter);
            return;
        }
        report_missing_nics(report);
        report_skipped_nics(report);
        report_excluded_nics(report);
        report_partly_sampled_nics(report);
        warn_unmatched_entries(selection, report.counter_names);
        for(const auto& entry : entries)
        {
            LOG_INFO("{} is enabled for PMC sampling with {} counter(s)",
                     entry.device->describe(), entry.device->get_counters().size());
        }
    }

    // A NIC the user named that AMD SMI does not report is an error. Profiling continues
    // without it, as it does for the GPU and CPU selections.
    static void report_missing_nics(const discovery_report& report)
    {
        if(report.missing.empty())
        {
            return;
        }
        LOG_ERROR("{} {} not sampled: not found. Available NICs: [{}]",
                  name_nics("Requested NIC", report.missing),
                  is_or_are(report.missing.size()), fmt::join(report.available, ", "));
    }

    static void report_skipped_nics(const discovery_report& report)
    {
        for(const auto& [key, names] : report.skipped)
        {
            switch(key.notice)
            {
                case skip_notice::requested:
                    LOG_ERROR("{} {} not sampled: {}", name_nics("Requested NIC", names),
                              is_or_are(names.size()), key.reason);
                    break;
                case skip_notice::unmatched:
                    LOG_WARNING("{} {} not sampled: {}", name_nics("NIC device", names),
                                is_or_are(names.size()), key.reason);
                    break;
                case skip_notice::routine:
                    LOG_DEBUG("{} {} not sampled: {}", name_nics("NIC device", names),
                              is_or_are(names.size()), key.reason);
                    break;
                default:
                    throw std::logic_error(fmt::format("skip_notice {} not handled",
                                                       static_cast<int>(key.notice)));
            }
            if(!key.counter_names.empty())
            {
                LOG_DEBUG("Counters reported by {}: [{}]", name_nics("NIC device", names),
                          fmt::join(key.counter_names, ", "));
            }
        }
    }

    // Every port of a multi-port NIC carries its own traffic, so a NIC sampled on one
    // port tells only part of its story. The user is told, because the remedy is to
    // upgrade AMD SMI.
    static void report_partly_sampled_nics(const discovery_report& report)
    {
        if(report.partly_sampled.empty())
        {
            return;
        }
        LOG_WARNING("{} {} sampled on RDMA port 0 only: {}",
                    name_nics("NIC device", report.partly_sampled),
                    is_or_are(report.partly_sampled.size()), report.old_amd_smi);
    }

    static void report_excluded_nics(const discovery_report& report)
    {
        if(report.excluded.empty())
        {
            return;
        }
        LOG_DEBUG("{} {} not selected by {}", name_nics("NIC device", report.excluded),
                  is_or_are(report.excluded.size()), env_vars::SAMPLING_AINICS);
    }

    // A NIC the user named is an error whatever the reason. Under "all", a NIC whose
    // counters the list matches none of probably means the list names another driver's
    // counters, while a NIC without RDMA is simply not an RDMA NIC.
    [[nodiscard]] static skip_notice notice_for(device_selection_mode mode,
                                                discovery_outcome     outcome)
    {
        if(mode == device_selection_mode::specific)
        {
            return skip_notice::requested;
        }
        return outcome == discovery_outcome::no_selected_counters ? skip_notice::unmatched
                                                                  : skip_notice::routine;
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
                return fmt::format("{} matched none of the {} counter{} reported",
                                   env_vars::AINIC_METRICS, result.counter_names.size(),
                                   result.counter_names.size() == 1 ? "" : "s");
            default:
                throw std::logic_error(
                    fmt::format("discovery_outcome {} is not a reason to skip a NIC",
                                static_cast<int>(result.outcome)));
        }
    }

    // One counter list is meant to work across drivers, so an entry that no NIC of this
    // host reports is a warning. The counters themselves are a debug detail.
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
        if(unmatched.empty())
        {
            return;
        }
        LOG_WARNING("{} entries [{}] match no counter of the selected NICs",
                    env_vars::AINIC_METRICS, fmt::join(unmatched, ", "));
        LOG_DEBUG("Counters reported by the selected NICs: [{}]",
                  fmt::join(counter_names, ", "));
    }

    // "NIC device enp0" for one NIC, "NIC devices [enp0, enp1]" for several, so one
    // message covers a group without reading as if it were about a single NIC.
    [[nodiscard]] static std::string name_nics(std::string_view                noun,
                                               const std::vector<std::string>& names)
    {
        return names.size() == 1 ? fmt::format("{} {}", noun, names.front())
                                 : fmt::format("{}s [{}]", noun, fmt::join(names, ", "));
    }

    [[nodiscard]] static constexpr std::string_view is_or_are(std::size_t count) noexcept
    {
        return count == 1 ? "is" : "are";
    }

    // Each PMC re-setup enumerates the same NICs again. A NIC
    // keeps its agent when its PCI address matches, which is the NIC's identity and is
    // always known, since a NIC without one is never discovered. The agent's device id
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

}  // namespace rocprofsys::pmc::readers::nic
