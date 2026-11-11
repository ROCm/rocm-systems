// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/agent.hpp"
#include "core/categories.hpp"
#include "core/collection/poll_driver.hpp"
#include "core/collection/sink_interface.hpp"
#include "core/collection/source_interface.hpp"
#include "core/collection/source_options.hpp"
#include "core/counter_schema.hpp"
#include "library/pmc/collectors/hipfile/hipfile_traits.hpp"
#include "library/pmc/collectors/hipfile/types.hpp"
#include "library/pmc/pollers/sample_stream.hpp"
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
/** Polls the hipFile I/O statistics of each GPU: one sample per GPU. A poll where hipFile
 * cannot be queried (the target did no hipFile I/O yet) writes no sample: that is not a
 * measurement of zero. release() shuts the provider down. */
template <typename Provider, typename Device, typename Settings>
class hipfile final : public collection::source_interface
{
    using traits_t  = pmc::collectors::hipfile::hipfile_traits<Provider, Device>;
    using enabled_t = pmc::collectors::hipfile::enabled_metrics;
    using metric_t  = pmc::collectors::hipfile::metric_desc;

    static_assert(policies::pmc::hipfile_device<Device, enabled_t>);
    static_assert(policies::pmc::hipfile_settings<Settings>);
    static_assert(policies::pmc::stoppable_provider<Provider>);

public:
    /** @param provider the hipFile provider, or null */
    hipfile(std::shared_ptr<Provider> provider, collection::source_options options)
    : m_provider(std::move(provider))
    , m_driver("hipfile", std::move(options),
               [this](std::uint64_t timeline_ns) { poll(timeline_ns); })
    {}

    [[nodiscard]] std::string_view name() const noexcept override { return "hipfile"; }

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
            add_gpu(std::move(entry), out);
        }
        LOG_INFO("Enabled {} GPU devices for hipFile sampling", m_gpus.size());
        if(m_gpus.empty())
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
        poll_streams(m_gpus, timeline_ns, *m_sink, [this, timeline_ns](gpu_stream& gpu) {
            return fill_sample(gpu, timeline_ns);
        });
    }

private:
    /** Drops the devices and the provider. */
    void release()
    {
        m_gpus.clear();
        if(m_provider)
        {
            m_provider->shutdown();
            m_provider.reset();
        }
    }

    /** One GPU and the sample it writes. */
    struct gpu_stream
    {
        /** The device and its supported metrics. */
        traits_t::device_entry entry;
        /** Its sample. */
        sample_stream samples;
        /** One METRIC_TABLE entry per column, in column order. */
        std::vector<const metric_t*> metrics;
    };

    /** The column of `metric` on GPU `gpu_index`. */
    [[nodiscard]] static collection::column_spec make_column(const metric_t& metric,
                                                             std::size_t     gpu_index)
    {
        namespace hipfile_metrics = pmc::collectors::hipfile;
        const auto track          = hipfile_metrics::track_name(gpu_index, metric.suffix);
        return { .symbol = metric.suffix,
                 .description =
                     std::string{
                         category_info(ROCPROFSYS_CATEGORY_HIPFILE).description },
                 .unit                = metric.unit,
                 .pmc_name            = hipfile_metrics::pmc_name(metric.suffix),
                 .perfetto_track_name = track,
                 .rocpd_track_name    = track,
                 .category_id         = ROCPROFSYS_CATEGORY_HIPFILE };
    }

    /** Builds and registers the schema of one GPU; a GPU without columns is skipped. */
    void add_gpu(traits_t::device_entry entry, collection::sink_interface& out)
    {
        gpu_stream stream{ .entry = std::move(entry), .samples = {}, .metrics = {} };
        const auto effective = m_enabled.value & stream.entry.supported_metrics.value;
        const auto gpu_index = stream.entry.device->get_index();

        collection::schema description{
            .agent       = agent_type::gpu,
            .agent_index = static_cast<std::uint32_t>(gpu_index),
            .target_arch = "GPU",
            .event_category =
                std::string{ category_info(ROCPROFSYS_CATEGORY_HIPFILE).name },
            .columns = {}
        };
        for(const auto& metric : pmc::collectors::hipfile::METRIC_TABLE)
        {
            if((effective & (1U << metric.bit)) != 0U)
            {
                description.columns.push_back(make_column(metric, gpu_index));
                stream.metrics.push_back(&metric);
            }
        }
        if(description.columns.empty())
        {
            LOG_DEBUG("hipFile GPU {} has no enabled metric, not sampled", gpu_index);
            return;
        }
        stream.samples.open(description, out, name(), gpu_index);
        m_gpus.push_back(std::move(stream));
    }

    /** Reads the GPU into its sample. @return false when hipFile could not be queried (no
     * sample) */
    [[nodiscard]] bool fill_sample(gpu_stream& stream, std::uint64_t timeline_ns) const
    {
        const auto reading = stream.entry.device->get_metrics(m_enabled, timeline_ns);
        if(reading.query_failed)
        {
            return false;
        }
        std::ranges::transform(
            stream.metrics, stream.samples.values.begin(),
            [&reading](const metric_t* metric) { return metric->value(reading); });
        return true;
    }

    /** The hipFile provider; null after release(). */
    std::shared_ptr<Provider> m_provider;
    /** The metrics the settings enable. */
    enabled_t m_enabled{};
    /** GPUs with at least one column. */
    std::vector<gpu_stream> m_gpus;
    /** Set by connect(). */
    collection::sink_interface* m_sink = nullptr;
    /** Last member: its thread uses the members above. */
    collection::poll_driver m_driver;
};
}  // namespace rocprofsys::pmc::pollers
