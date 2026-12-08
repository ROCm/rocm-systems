// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/agent.hpp"
#include "core/categories.hpp"
#include "core/collection/counter_schema.hpp"
#include "core/collection/poll_driver.hpp"
#include "core/collection/sink_interface.hpp"
#include "core/collection/source_interface.hpp"
#include "core/collection/source_options.hpp"
#include "library/pmc/pollers/sample_stream.hpp"
#include "library/pmc/readers/nic/nic_traits.hpp"
#include "library/pmc/readers/nic/types.hpp"
#include "logger/debug.hpp"
#include "policies/pmc/device_policy.hpp"
#include "policies/pmc/settings_policy.hpp"
#include "rocprofiler-systems/categories.h"

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::pmc::pollers
{
/** Polls the AI NICs through AMD SMI: one sample per NIC with the counters its RDMA
 * ports report and ROCPROFSYS_AINIC_METRICS selects. The counters are named by the
 * driver, so the columns are discovered per NIC rather than listed in a catalog. The
 * provider is shared with the GPU poller. */
template <typename Provider, typename Device, typename Settings>
class nic_smi final : public collection::source_interface
{
    using traits_t = pmc::readers::nic::nic_traits<Provider, Device>;

    static_assert(policies::pmc::nic_device<Device>);
    static_assert(policies::pmc::nic_settings<Settings>);

public:
    /** @param provider the AMD SMI provider, or null */
    nic_smi(std::shared_ptr<Provider> provider, collection::source_options options)
    : m_provider(std::move(provider))
    , m_driver("nic_smi", std::move(options),
               [this](std::uint64_t timeline_ns) { poll(timeline_ns); })
    {}

    [[nodiscard]] std::string_view name() const noexcept override { return "nic_smi"; }

    [[nodiscard]] bool connect(collection::sink_interface& out) override
    {
        m_sink = &out;
        if(!m_provider)
        {
            return false;
        }
        for(auto& entry : traits_t::template enumerate_devices<Settings>(m_provider))
        {
            add_nic(std::move(entry), out);
        }
        LOG_INFO("Enabled {} NIC devices for AMD SMI sampling", m_nics.size());
        if(m_nics.empty())
        {
            release();
            return false;
        }
        return true;
    }

    void start() override { m_driver.start(); }
    void pause() override { m_driver.pause(); }
    void resume() override { m_driver.resume(); }
    void before_fork() override { m_driver.before_fork(); }
    void after_fork() override { m_driver.after_fork(); }

    void stop() override
    {
        if(m_driver.stop())
        {
            release();
        }
    }

    /** One poll: reads every device that has not failed and writes one sample per
     * device that answered. Called by the poll thread; public so it can be tested
     * without one. */
    void poll(std::uint64_t timeline_ns)
    {
        poll_streams(m_nics, timeline_ns, *m_sink,
                     [](nic_stream& nic) { return fill_sample(nic); });
    }

private:
    /** Drops the devices and the provider. */
    void release()
    {
        m_nics.clear();
        m_provider.reset();
    }

    /** One NIC and the sample it writes. */
    struct nic_stream
    {
        /** The device. */
        traits_t::device_entry entry;
        /** Its sample. */
        sample_stream samples;
    };

    /** The column of one counter of the NIC whose agent type index is `agent_index`. */
    [[nodiscard]] static collection::column_spec make_column(
        const pmc::readers::nic::counter& counter, std::size_t agent_index)
    {
        // The counter name repeats across the ports of a multi-port NIC, so the port
        // index is what tells one port's column from another's.
        const auto pmc = fmt::format("{}[port={}]", counter.name, counter.port.index);
        const auto track =
            fmt::format("NIC [{}] {} {} (S)", agent_index, counter.port.netdev, pmc);
        return { .symbol      = fmt::format("{} {}", counter.port.netdev, counter.name),
                 .description = "RDMA port hardware counter",
                 .unit        = counter.name.ends_with("_bytes") ? "bytes" : "count",
                 .pmc_name    = pmc,
                 .perfetto_track_name = track,
                 .rocpd_track_name    = track,
                 .category_id         = ROCPROFSYS_CATEGORY_AMD_SMI_AINIC };
    }

    /** Builds and registers the schema of one NIC; a NIC without counters is skipped.
     * The schema names the NIC by its agent, not by its place among the NICs found: an
     * enumeration that finds a different set would renumber the places, while the agent
     * a NIC keeps is the one its earlier tracks were named after. */
    void add_nic(traits_t::device_entry entry, collection::sink_interface& out)
    {
        nic_stream stream{ .entry = std::move(entry), .samples = {} };
        const auto agent_index = stream.entry.device->get_agent_type_index();

        collection::counter_schema description{
            .agent       = agent_type::nic,
            .agent_index = static_cast<std::uint32_t>(agent_index),
            .target_arch = "NIC",
            .event_category =
                std::string{ category_info(ROCPROFSYS_CATEGORY_AMD_SMI_AINIC).name },
            .columns = {}
        };
        // The device numbers its counters 0, 1, 2 ... in the order it reports them, so
        // a counter's id is its column.
        for(const auto& counter : stream.entry.device->get_counters())
        {
            description.columns.push_back(make_column(counter, agent_index));
        }
        if(description.columns.empty())
        {
            LOG_DEBUG("{} has no selected counter, not sampled",
                      stream.entry.device->describe());
            return;
        }
        stream.samples.open(description, out, name(), agent_index);
        m_nics.push_back(std::move(stream));
    }

    /** Reads every RDMA port of the NIC into its sample. A port whose read failed
     * contributes no entry, so its columns stay k_no_value for that sample.
     * @return false when no port answered, so that the poll writes no sample */
    [[nodiscard]] static bool fill_sample(nic_stream& stream)
    {
        std::ranges::fill(stream.samples.values, collection::k_no_value);
        const auto& ports = stream.entry.device->sample_ports();
        for(const auto& port : ports)
        {
            for(const auto& entry : port.entries)
            {
                stream.samples.values[entry.counter_id] =
                    static_cast<double>(entry.value);
            }
        }
        return std::ranges::any_of(
            ports, [](const auto& port) { return !port.entries.empty(); });
    }

    /** The AMD SMI provider; null after release(). */
    std::shared_ptr<Provider> m_provider;
    /** NICs with at least one counter. */
    std::vector<nic_stream> m_nics;
    /** Set by connect(). */
    collection::sink_interface* m_sink = nullptr;
    /** Last member: its thread uses the members above. */
    collection::poll_driver m_driver;
};
}  // namespace rocprofsys::pmc::pollers
