// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"
#include "core/agent.hpp"
#include "core/categories.hpp"
#include "core/collection/counter_schema.hpp"
#include "core/collection/poll_driver.hpp"
#include "core/collection/sink_interface.hpp"
#include "core/collection/source_interface.hpp"
#include "core/collection/source_options.hpp"
#include "library/pmc/pollers/sample_stream.hpp"
#include "rocprofiler-systems/categories.h"
#include "services/papi_counter/types.hpp"

#include <fmt/format.h>
#include <sys/types.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocprofsys::pmc::pollers
{
/** Polls the CPU HW counter service: one sample with the process-wide events and one
 * sample per counted thread. */
template <typename Service>
class cpu_hw_counter final : public collection::source_interface
{
public:
    /** @param service the configured counter service, not null */
    cpu_hw_counter(std::shared_ptr<Service> service, collection::source_options options)
    : m_service(std::move(service))
    , m_driver("cpu_hw", std::move(options),
               [this](std::uint64_t timeline_ns) { poll(timeline_ns); })
    {}

    [[nodiscard]] std::string_view name() const noexcept override { return "cpu_hw"; }

    [[nodiscard]] bool connect(collection::sink_interface& out) override
    {
        m_sink                     = &out;
        m_thread_events            = m_service->events();
        const auto& process_events = m_service->process_events();
        if(!process_events.empty())
        {
            m_samples.open(make_schema(process_events,
                                       ROCPROFSYS_CATEGORY_PROCESS_SAMPLING, "CPU", ""),
                           out, name(), 0);
        }
        return !process_events.empty() || !m_thread_events.empty();
    }

    void start() override
    {
        m_service->start();
        m_driver.start();
    }

    void pause() override
    {
        m_driver.pause();
        m_service->pause();
    }

    void resume() override
    {
        m_service->resume();
        m_driver.resume();
    }

    void before_fork() override { m_driver.before_fork(); }
    void after_fork() override { m_driver.after_fork(); }

    /** The service outlives the source: it is only stopped. */
    void stop() override
    {
        // On the poll thread the read in progress may hold the service's lock
        if(m_driver.stop())
        {
            m_service->stop();
            m_service->release_process_counters();
        }
    }

    /** One poll, writing nothing while the service does not count. A read that throws
     * disables the process-wide or the per-thread part, whichever it was. Public so it
     * can be tested without a thread. */
    void poll(std::uint64_t timeline_ns)
    {
        if(!m_samples.values.empty())
        {
            poll_process(timeline_ns);
        }
        if(!m_thread_events.empty())
        {
            poll_threads(timeline_ns);
        }
    }

private:
    /** The stream of the thread that holds a tid now. */
    struct thread_stream
    {
        /** Of the thread row; the service numbers from 1. */
        std::uint64_t incarnation = 0;
        /** How many threads with this tid have been written. */
        std::uint32_t generation = 0;
        sample_stream samples;
    };

    void poll_process(std::uint64_t timeline_ns)
    {
        const bool has_sample = m_samples.read([this] {
            if(!m_service->read_process(m_counts))
            {
                return false;
            }
            std::ranges::transform(
                m_counts, m_samples.values.begin(),
                [](long long count) { return static_cast<double>(count); });
            return true;
        });
        if(has_sample)
        {
            m_sink->write_sample(m_samples.schema, timeline_ns, m_samples.values);
        }
    }

    /** A row that is not ok holds zeros, not counts, so it is not written. */
    void poll_threads(std::uint64_t timeline_ns)
    {
        if(!m_thread_reader.read([this] { return m_service->read(m_rows); }))
        {
            return;
        }
        for(const auto& row : m_rows)
        {
            if(row.status != services::papi_counter::row_status::ok)
            {
                continue;
            }
            auto& samples = stream_of(row).samples;
            std::ranges::transform(std::span{ row.values }.first(samples.values.size()),
                                   samples.values.begin(), [](long long count) {
                                       return static_cast<double>(count);
                                   });
            m_sink->write_sample(samples.schema, timeline_ns, samples.values);
        }
    }

    /** Registers a schema on the first row of a thread. A reused tid gets new track
     * names. Exited threads keep one map entry per tid and cost nothing per poll. */
    [[nodiscard]] thread_stream& stream_of(const services::papi_counter::thread_row& row)
    {
        auto& thread = m_threads[row.tid];
        if(thread.incarnation != row.incarnation)
        {
            thread.incarnation = row.incarnation;
            const auto suffix =
                ++thread.generation == 1
                    ? fmt::format(" [{}]", row.tid)
                    : fmt::format(" [{} #{}]", row.tid, thread.generation);
            thread.samples.open(make_schema(m_thread_events,
                                            ROCPROFSYS_CATEGORY_THREAD_HARDWARE_COUNTER,
                                            "Thread", suffix),
                                *m_sink, name(), 0);
        }
        return thread;
    }

    /** One column per event; `suffix` tells the threads' tracks apart. */
    [[nodiscard]] static collection::counter_schema make_schema(
        const std::vector<backends::papi::event_info>& events, std::uint32_t category,
        std::string_view prefix, std::string_view suffix)
    {
        collection::counter_schema description{
            .agent          = agent_type::cpu,
            .agent_index    = 0,
            .target_arch    = "CPU",
            .event_category = std::string{ category_info(category).name },
            .columns        = {}
        };
        for(const auto& event : events)
        {
            const bool is_gauge = event.value == backends::papi::value_kind::gauge;
            description.columns.push_back(
                { .symbol = event.name,
                  .description =
                      event.description.empty() ? event.title : event.description,
                  .unit     = is_gauge ? "" : "count",
                  .pmc_name = event.name,
                  .perfetto_track_name =
                      fmt::format("{} {}{} (S)", prefix, event.name, suffix),
                  .rocpd_track_name = fmt::format("{}{}", event.name, suffix),
                  .category_id      = category });
        }
        return description;
    }

    /** Shared with the rest of the program. */
    std::shared_ptr<Service> m_service;
    /** The one sample of the process-wide events. */
    sample_stream m_samples;
    /** Reused read buffer. */
    std::vector<long long> m_counts;
    /** The per-thread events, copied by connect(). */
    std::vector<backends::papi::event_info> m_thread_events;
    /** Never opened: only disables the per-thread part after a failed read. */
    sample_stream m_thread_reader{ .source = "cpu_hw threads" };
    /** Reused read buffer. */
    std::vector<services::papi_counter::thread_row> m_rows;
    std::unordered_map<pid_t, thread_stream>        m_threads;
    /** Set by connect(). */
    collection::sink_interface* m_sink = nullptr;
    /** Last member: its thread uses the members above. */
    collection::poll_driver m_driver;
};
}  // namespace rocprofsys::pmc::pollers
