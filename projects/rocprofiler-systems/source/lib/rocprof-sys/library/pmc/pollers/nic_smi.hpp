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
#include "library/pmc/pollers/catalog/nic_smi.hpp"
#include "library/pmc/pollers/sample_stream.hpp"
#include "library/pmc/readers/nic/nic_traits.hpp"
#include "logger/debug.hpp"
#include "policies/pmc/device_policy.hpp"
#include "policies/pmc/settings_policy.hpp"
#include "rocprofiler-systems/categories.h"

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
/** Polls the AI NICs through AMD SMI: one sample per NIC with its enabled and supported
 * RDMA counters. The provider is shared with the GPU poller. */
template <typename Provider, typename Device, typename Settings>
class nic_smi final : public collection::source_interface
{
    using traits_t  = pmc::readers::nic::nic_traits<Provider, Device>;
    using enabled_t = catalog::nic_smi::enabled_t;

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
        m_enabled    = traits_t::template get_enabled_metrics<Settings>();
        auto entries = traits_t::template enumerate_devices<Settings>(m_provider);
        for(auto& entry : entries)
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
     * device. Called by the poll thread; public so it can be tested without one. */
    void poll(std::uint64_t timeline_ns)
    {
        poll_streams(m_nics, timeline_ns, *m_sink, [](nic_stream& nic) {
            fill_sample(nic);
            return true;
        });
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
        /** The device and its supported metrics. */
        traits_t::device_entry entry;
        /** Its sample. */
        sample_stream samples;
        /** One metric spec per column, in column order. */
        std::vector<const catalog::nic_smi::metric_spec_t*> metrics;
    };

    /** Builds and registers the schema of one NIC; a NIC without columns is skipped.
     * The schema names the NIC by its agent, not by its place in `entries`: an
     * enumeration that finds a different set of NICs would renumber the places, while
     * the agent a NIC keeps is the same one its earlier tracks were named after. */
    void add_nic(traits_t::device_entry entry, collection::sink_interface& out)
    {
        nic_stream stream{ .entry = std::move(entry), .samples = {}, .metrics = {} };
        enabled_t  effective{};
        effective.value      = m_enabled.value & stream.entry.supported_metrics.value;
        const auto smi_index = stream.entry.device->get_index();

        collection::counter_schema description{
            .agent = agent_type::nic,
            .agent_index =
                static_cast<std::uint32_t>(stream.entry.device->get_agent_type_index()),
            .target_arch = "NIC",
            .event_category =
                std::string{ category_info(ROCPROFSYS_CATEGORY_AMD_SMI_AINIC).name },
            .columns = {}
        };
        for(const auto& metric : catalog::nic_smi::k_metrics)
        {
            if(metric.enabled(effective))
            {
                description.columns.push_back(
                    catalog::nic_smi::make_column(metric, smi_index));
                stream.metrics.push_back(&metric);
            }
        }
        if(description.columns.empty())
        {
            LOG_DEBUG("NIC device {} has no enabled metric, not sampled", smi_index);
            return;
        }
        stream.samples.open(description, out, name(), smi_index);
        m_nics.push_back(std::move(stream));
    }

    /** Reads the NIC into its sample. */
    static void fill_sample(nic_stream& stream)
    {
        const auto reading = stream.entry.device->get_nic_metrics();
        std::ranges::transform(stream.metrics, stream.samples.values.begin(),
                               [&reading](const catalog::nic_smi::metric_spec_t* metric) {
                                   return metric->read(reading, 0, 0);
                               });
    }

    /** The AMD SMI provider; null after release(). */
    std::shared_ptr<Provider> m_provider;
    /** The metrics the settings enable. */
    enabled_t m_enabled{};
    /** NICs with at least one column. */
    std::vector<nic_stream> m_nics;
    /** Set by connect(). */
    collection::sink_interface* m_sink = nullptr;
    /** Last member: its thread uses the members above. */
    collection::poll_driver m_driver;
};
}  // namespace rocprofsys::pmc::pollers
