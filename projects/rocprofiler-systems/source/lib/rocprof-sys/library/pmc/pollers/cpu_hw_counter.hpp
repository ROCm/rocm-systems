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
#include "services/papi_counter/service_interface.hpp"
#include "services/papi_counter/types.hpp"

#include <fmt/format.h>
#include <sys/types.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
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
 * sample per counted thread. The service returns totals; a counter is written as its
 * growth since the previous poll, a gauge as read. The first poll after start() and after
 * resume() only sets baselines and writes nothing, so no sample holds the time before or
 * the pause. A thread that appears later is measured from zero. */
class cpu_hw_counter final : public collection::source_interface
{
public:
    /** @param service the configured counter service, not null */
    cpu_hw_counter(std::shared_ptr<services::papi_counter::service_interface> service,
                   collection::source_options                                 options)
    : m_service(std::move(service))
    , m_driver("cpu_hw", std::move(options),
               [this](std::uint64_t timeline_ns) { poll(timeline_ns); })
    {}

    [[nodiscard]] std::string_view name() const noexcept override { return "cpu_hw"; }

    [[nodiscard]] bool connect(collection::sink_interface& out) override
    {
        m_sink           = &out;
        m_thread_events  = m_service->thread_events();
        m_process_events = m_service->process_events();
        if(!m_process_events.empty())
        {
            m_samples.open(make_schema(m_process_events,
                                       ROCPROFSYS_CATEGORY_PROCESS_SAMPLING, "CPU", ""),
                           out, name(), 0);
        }
        return !m_process_events.empty() || !m_thread_events.empty();
    }

    void start() override { m_driver.start(); }
    void pause() override { m_driver.pause(); }

    /** Takes no lock: a read in progress is not waited for. */
    void resume() override
    {
        m_resumes.fetch_add(1);
        m_driver.resume();
    }

    void before_fork() override { m_driver.before_fork(); }
    void after_fork() override { m_driver.after_fork(); }

    /** The service outlives the source; only its process-wide counters are released. */
    void stop() override
    {
        // On the poll thread the read in progress may hold the service's lock
        if(m_driver.stop())
        {
            m_service->release_process_counters();
            m_process_highest.clear();
        }
    }

    /** One poll. A read that throws disables the process-wide or the per-thread part,
     * whichever it was. Public so it can be tested without a thread. */
    void poll(std::uint64_t timeline_ns)
    {
        const auto resumes = m_resumes.load();
        if(!m_process_events.empty())
        {
            poll_process(timeline_ns);
        }
        if(!m_thread_events.empty())
        {
            poll_threads(timeline_ns, resumes);
        }
        m_polled_resumes = resumes;
    }

private:
    /** What is known of the thread that holds a tid now. */
    struct thread_history
    {
        /** Of the thread row; the service numbers from 1. */
        std::uint64_t incarnation = 0;
        /** How many threads with this tid have been written. */
        std::uint32_t generation = 0;
        /** m_resumes when `highest` was last updated. */
        std::uint64_t resumes = 0;
        /** Highest total seen of each event; zeros for a new thread. */
        std::vector<long long> highest;
        /** Opened by the first written row. */
        sample_stream samples;
    };

    void poll_process(std::uint64_t timeline_ns)
    {
        std::vector<long long> totals;
        if(!m_samples.read([this, &totals] {
               totals = m_service->read_process();
               return true;
           }))
        {
            return;
        }
        // Checked after the read, so a resume() during it is seen
        const bool is_baseline =
            m_process_highest.empty() || m_resumes.load() != m_polled_resumes;
        to_deltas(m_process_events, totals, m_process_highest, m_samples.values);
        if(!is_baseline)
        {
            m_sink->write_sample(m_samples.schema, timeline_ns, m_samples.values);
        }
    }

    /** A row that is not ok holds zeros, not counts, so it is skipped. */
    void poll_threads(std::uint64_t timeline_ns, std::uint64_t resumes)
    {
        std::vector<services::papi_counter::thread_row> rows;
        if(!m_thread_reader.read([this, &rows] {
               rows = m_service->read_threads();
               return true;
           }))
        {
            return;
        }
        for(const auto& row : rows)
        {
            auto& thread = history_of(row);
            if(row.status != services::papi_counter::row_status::ok)
            {
                continue;
            }
            const bool is_baseline = thread.resumes != m_resumes.load();
            thread.resumes         = resumes;
            if(thread.samples.values.empty())
            {
                open_tracks(thread, row.tid);
            }
            to_deltas(m_thread_events, row.values, thread.highest, thread.samples.values);
            if(!is_baseline)
            {
                m_sink->write_sample(thread.samples.schema, timeline_ns,
                                     thread.samples.values);
            }
        }
    }

    /** Exited threads keep one map entry per tid and cost nothing per poll. */
    [[nodiscard]] thread_history& history_of(
        const services::papi_counter::thread_row& row)
    {
        auto& thread = m_threads[row.tid];
        if(thread.incarnation != row.incarnation)
        {
            thread.incarnation = row.incarnation;
            // A thread that appears in a baseline poll may have counted before start()
            // or during the pause
            thread.resumes = m_polled_resumes;
            thread.highest.clear();
            thread.samples.values.clear();
        }
        return thread;
    }

    /** A reused tid gets new track names. */
    void open_tracks(thread_history& thread, pid_t tid)
    {
        const auto suffix = ++thread.generation == 1
                                ? fmt::format(" [{}]", tid)
                                : fmt::format(" [{} #{}]", tid, thread.generation);
        thread.samples.open(make_schema(m_thread_events,
                                        ROCPROFSYS_CATEGORY_THREAD_HARDWARE_COUNTER,
                                        "Thread", suffix),
                            *m_sink, name(), 0);
    }

    /** Writes one value per event into `values` and raises `highest` (zeros when empty).
     * A total can be lower than an earlier one (multiplexing), so a counter's growth is
     * measured from the highest total. */
    static void to_deltas(const std::vector<backends::papi::event_info>& events,
                          std::span<const long long>                     totals,
                          std::vector<long long>& highest, std::vector<double>& values)
    {
        highest.resize(events.size());
        for(std::size_t i = 0; i < events.size(); ++i)
        {
            if(events[i].value == backends::papi::value_kind::gauge)
            {
                values[i] = static_cast<double>(totals[i]);
                continue;
            }
            values[i]  = static_cast<double>(std::max(0LL, totals[i] - highest[i]));
            highest[i] = std::max(highest[i], totals[i]);
        }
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
    std::shared_ptr<services::papi_counter::service_interface> m_service;
    /** The events, copied by connect(). */
    std::vector<backends::papi::event_info> m_process_events;
    std::vector<backends::papi::event_info> m_thread_events;
    /** The one sample of the process-wide events. */
    sample_stream m_samples;
    /** Empty until the first read, which is only a baseline. */
    std::vector<long long> m_process_highest;
    /** Never opened: only disables the per-thread part after a failed read. */
    sample_stream m_thread_reader{ .values = {}, .source = "cpu_hw threads" };
    std::unordered_map<pid_t, thread_history> m_threads;
    /** Set by connect(). */
    collection::sink_interface* m_sink = nullptr;
    /** Number of resume() calls. */
    std::atomic<std::uint64_t> m_resumes{ 0 };
    /** m_resumes when the last poll began; the initial value never equals it, so the
     * first poll is a baseline like the first one after resume(). */
    std::uint64_t m_polled_resumes = std::numeric_limits<std::uint64_t>::max();
    /** Last member: its thread uses the members above. */
    collection::poll_driver m_driver;
};
}  // namespace rocprofsys::pmc::pollers
