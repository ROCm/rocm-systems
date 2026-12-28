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
#include "library/pmc/pollers/catalog/gpu_smi.hpp"
#include "library/pmc/pollers/sample_stream.hpp"
#include "library/pmc/readers/gpu/gpu_traits.hpp"
#include "logger/debug.hpp"
#include "policies/pmc/device_policy.hpp"
#include "policies/pmc/settings_policy.hpp"
#include "rocprofiler-systems/categories.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::pmc::pollers
{
/** Polls the GPUs through AMD SMI: one sample per GPU. A value the GPU does not report is
 * k_no_value. The provider is shared with the NIC poller. */
template <typename Provider, typename Device, typename Settings>
class gpu_smi final : public collection::source_interface
{
    using traits_t  = pmc::readers::gpu::gpu_traits<Provider, Device>;
    using enabled_t = catalog::gpu_smi::enabled_t;

    static_assert(policies::pmc::gpu_smi_device<Device, enabled_t>);
    static_assert(policies::pmc::gpu_smi_settings<Settings>);

public:
    /** @param provider the AMD SMI provider, or null */
    gpu_smi(std::shared_ptr<Provider> provider, collection::source_options options)
    : m_provider(std::move(provider))
    , m_driver("gpu_smi", std::move(options),
               [this](std::uint64_t timeline_ns) { poll(timeline_ns); })
    {}

    [[nodiscard]] std::string_view name() const noexcept override { return "gpu_smi"; }

    [[nodiscard]] bool connect(collection::sink_interface& out) override
    {
        m_sink = &out;
        if(!m_provider)
        {
            return false;
        }
        m_enabled = traits_t::template get_enabled_metrics<Settings>();
        for(auto& entry : traits_t::template enumerate_devices<Settings>(m_provider))
        {
            add_device(std::move(entry), out);
        }
        LOG_INFO("Enabled {} GPU devices for AMD SMI sampling", m_devices.size());
        if(m_devices.empty())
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
        poll_streams(m_devices, timeline_ns, *m_sink,
                     [this, timeline_ns](device_stream& device) {
                         fill_sample(device, timeline_ns);
                         return true;
                     });
    }

private:
    /** Drops the devices and the provider. */
    void release()
    {
        m_devices.clear();
        m_provider.reset();
    }

    /** One GPU and the sample it writes. */
    struct device_stream
    {
        /** The device and its supported metrics. */
        traits_t::device_entry entry;
        /** Its sample. */
        sample_stream samples;
        /** One per column, in column order. */
        std::vector<catalog::gpu_smi::reader> readers;
    };

    /** Builds and registers the schema of one GPU; a GPU without columns is skipped. */
    void add_device(traits_t::device_entry entry, collection::sink_interface& out)
    {
        device_stream stream{ .entry = std::move(entry), .samples = {}, .readers = {} };
        enabled_t     effective{};
        effective.value = m_enabled.value & stream.entry.supported_metrics.value;
        const auto device_id =
            static_cast<std::uint32_t>(stream.entry.device->get_index());

        collection::counter_schema description{
            .agent       = agent_type::gpu,
            .agent_index = device_id,
            .target_arch = "GPU",
            .event_category =
                std::string{ category_info(ROCPROFSYS_CATEGORY_AMD_SMI).name },
            .columns = {}
        };
        for(const auto& metric : catalog::gpu_smi::k_scalar_metrics)
        {
            if(metric.enabled(effective))
            {
                add_column(description, stream, metric, { .read = metric.read });
            }
        }
        for(const auto& metric : catalog::gpu_smi::k_array_metrics)
        {
            if(metric.enabled(effective))
            {
                add_supported_elements(description, stream, metric);
            }
        }
        if(description.columns.empty())
        {
            LOG_DEBUG("GPU device {} has no enabled metric, not sampled", device_id);
            return;
        }
        stream.samples.open(description, out, name(), device_id);
        m_devices.push_back(std::move(stream));
    }

    /** Adds a column per element of `metric` that the device reported at its init
     * reading. */
    static void add_supported_elements(collection::counter_schema&            description,
                                       device_stream&                         stream,
                                       const catalog::gpu_smi::metric_spec_t& metric)
    {
        const auto& support = stream.entry.device->support_reading();
        for(std::size_t index = 0; index < metric.outer * metric.inner; ++index)
        {
            const catalog::gpu_smi::reader item{ .read  = metric.read,
                                                 .outer = index / metric.inner,
                                                 .inner = index % metric.inner };
            if(!std::isnan(item.read(support, item.outer, item.inner)))
            {
                add_column(description, stream, metric, item);
            }
        }
    }

    /** Adds the column of one element and its reader. */
    static void add_column(collection::counter_schema& description, device_stream& stream,
                           const catalog::gpu_smi::metric_spec_t& metric,
                           const catalog::gpu_smi::reader&        item)
    {
        description.columns.push_back(catalog::gpu_smi::make_column(
            metric, description.agent_index, item.outer, item.inner));
        stream.readers.push_back(item);
    }

    /** Reads the GPU into its sample. */
    void fill_sample(device_stream& stream, std::uint64_t timeline_ns) const
    {
        const auto reading = stream.entry.device->get_metrics(m_enabled, timeline_ns);
        std::ranges::transform(stream.readers, stream.samples.values.begin(),
                               [&reading](const catalog::gpu_smi::reader& item) {
                                   return item.read(reading, item.outer, item.inner);
                               });
    }

    /** The AMD SMI provider; null after release(). */
    std::shared_ptr<Provider> m_provider;
    /** The metrics the settings enable. */
    enabled_t m_enabled{};
    /** GPUs with at least one column. */
    std::vector<device_stream> m_devices;
    /** Set by connect(). */
    collection::sink_interface* m_sink = nullptr;
    /** Last member: its thread uses the members above. */
    collection::poll_driver m_driver;
};
}  // namespace rocprofsys::pmc::pollers
