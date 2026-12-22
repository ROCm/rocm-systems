// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/process_sampler.hpp"

#include "core/collection/sample_collector.hpp"
#include "core/collection/source_interface.hpp"
#include "core/collection/source_options.hpp"
#include "core/config.hpp"
#include "core/state.hpp"
#include "core/trace_cache/cache_manager.hpp"
#include "core/trace_cache/collection_sink.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "library/collector_slot.hpp"
#include "library/runtime.hpp"
#include "library/source_factory.hpp"
#include "logger/debug.hpp"
#include "services/papi_counter/service_interface.hpp"

#include <fmt/format.h>
#include <timemory/process/threading.hpp>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::process_sampler
{
namespace
{
using sink_t = trace_cache::collection_sink<trace_cache::buffer_storage_t,
                                            trace_cache::metadata_registry>;

/** Set by init_poll_thread(): shutdown() and post_process() must not stop or destroy the
 * collector from one of its own poll threads (a source library that calls exit()). */
thread_local bool g_is_poll_thread = false;

void
init_poll_thread(std::string_view source)
{
    g_is_poll_thread = true;
    state::thread::push(state::thread::Internal);
    // thread_info reads timemory's id offset; no project-owned naming facility exists
    threading::offset_this_id(true);
    threading::set_thread_name(fmt::format("omni.{}", source).c_str());
}

/** Members are destroyed in reverse: the collector (stops its sources, which join their
 * threads and release the providers) before the sink. */
class collector_bundle
{
public:
    collector_bundle()
    : m_sink(trace_cache::get_buffer_storage(), trace_cache::get_metadata_registry())
    , m_collector(m_sink)
    {}

    [[nodiscard]] collection::sample_collector& collector() noexcept
    {
        return m_collector;
    }

private:
    sink_t                       m_sink;
    collection::sample_collector m_collector;
};

/** How long sampling runs; max when no duration is configured. */
[[nodiscard]] std::chrono::nanoseconds
sampling_duration()
{
    auto duration = config::get_process_sampling_duration();
    if(duration < 0.0)
    {
        duration = config::get_sampling_duration();
    }
    if(duration <= 0.0)
    {
        return std::chrono::nanoseconds::max();
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>{ duration });
}

/** Manages process lifecycle and queued sources before setup(). Owns the collector slot.
 */
class sampler_host
{
public:
    void add_source(std::unique_ptr<collection::source_interface> source)
    {
        const std::lock_guard lock(m_mutex);
        auto*                 bundle = m_collector_slot.get();
        if(!bundle)
        {
            m_pending.push_back(std::move(source));
            return;
        }
        if(m_state.load() == state::process::Finalized)
        {
            LOG_DEBUG("Source not added: the background sampler is shut down.");
            return;
        }
        bundle->collector().add_source(std::move(source));
        if(m_state.load() == state::process::Active)
        {
            ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);
            // A poll thread registers as internal only if its creator is Internal.
            const auto thread_state_guard =
                state::thread::scoped(state::thread::Internal);
            bundle->collector().start();
        }
    }

    void set_cpu_hw_counters(
        std::shared_ptr<services::papi_counter::service_interface> service)
    {
        const std::lock_guard lock(m_mutex);
        m_cpu_hw_counters = std::move(service);
    }

    /** Forked child only. Takes no lock: m_mutex may be held by a thread that does not
     * exist there. */
    void abandon_cpu_hw_counters() noexcept
    {
        if(m_cpu_hw_counters)
        {
            m_cpu_hw_counters->abandon();
        }
    }

    void setup()
    {
        const std::lock_guard lock(m_mutex);
        if(auto* current = m_collector_slot.get())
        {
            // Stopped while still reachable, so a fork meanwhile still finds its sources
            current->collector().stop();
        }
        m_collector_slot.replace(nullptr);
        m_state.store(state::process::PreInit);

        auto next = std::make_unique<collector_bundle>();
        for(auto& source : make_default_sources(make_source_options(), m_cpu_hw_counters))
        {
            next->collector().add_source(std::move(source));
        }
        for(auto& source : std::exchange(m_pending, {}))
        {
            next->collector().add_source(std::move(source));
        }
        m_collector_slot.replace(std::move(next));
    }

    void start()
    {
        const std::lock_guard lock(m_mutex);
        auto*                 bundle = m_collector_slot.get();
        if(bundle == nullptr || m_state.load() != state::process::PreInit)
        {
            return;
        }
        ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);
        const auto thread_state_guard = state::thread::scoped(state::thread::Internal);
        bundle->collector().start();
        m_state.store(state::process::Active);
    }

    void shutdown()
    {
        if(g_is_poll_thread)
        {
            // No thread can be joined from here and m_mutex may be held by a thread
            // that waits for this one. Every source is told to be quiet for good: the
            // polls in flight are waited for, so finalize does not run under them, and
            // no new one starts. The pointer is used outside the lock: a poll
            // of another source may be inside a fork hook that needs it.
            m_state.store(state::process::Finalized);
            if(auto* bundle = m_collector_slot.get())
            {
                bundle->collector().before_fork();
            }
            return;
        }
        const std::lock_guard lock(m_mutex);
        m_state.store(state::process::Finalized);
        if(auto* bundle = m_collector_slot.get())
        {
            bundle->collector().stop();
        }
    }

    void post_process()
    {
        if(g_is_poll_thread)
        {
            return;
        }
        const std::lock_guard lock(m_mutex);
        m_collector_slot.replace(nullptr);
    }

    void pause() { m_collector_slot.pause(); }

    void resume() { m_collector_slot.resume(); }

    void before_fork() { m_collector_slot.before_fork(); }

    void after_fork() { m_collector_slot.after_fork(); }

private:
    /** Lifecycle: setup, start, shutdown, add_source, post_process,
     * set_cpu_hw_counters. */
    std::mutex m_mutex;
    /** PreInit: set up, not started. Active: started. Finalized: shut down. */
    std::atomic<state::process::State> m_state{ state::process::PreInit };
    std::vector<std::unique_ptr<collection::source_interface>> m_pending;
    collector_slot<collector_bundle>                           m_collector_slot;
    std::shared_ptr<services::papi_counter::service_interface> m_cpu_hw_counters;
};

/** Never destroyed: finalize can run from atexit() after the static destructors. */
sampler_host*&
instance_slot()
{
    static sampler_host* s_state = std::make_unique<sampler_host>().release();
    return s_state;
}

sampler_host&
instance()
{
    return *instance_slot();
}
}  // namespace

collection::source_options
make_source_options()
{
    return { .interval = std::chrono::duration_cast<std::chrono::nanoseconds>(
                 std::chrono::duration<double>{ 1.0 / get_process_sampling_freq() }),
             .duration        = sampling_duration(),
             .on_thread_start = &init_poll_thread };
}

void
add_source(std::unique_ptr<collection::source_interface> source)
{
    instance().add_source(std::move(source));
}

void
set_cpu_hw_counters(std::shared_ptr<services::papi_counter::service_interface> service)
{
    instance().set_cpu_hw_counters(std::move(service));
}

void
setup()
{
    if(!get_use_process_sampling())
    {
        LOG_DEBUG("Background sampler is disabled...");
        return;
    }
    LOG_DEBUG("Background process sampling polling at an interval of {:.2f} seconds...",
              1.0 / get_process_sampling_freq());

    instance().setup();
}

void
start()
{
    instance().start();
}

void
shutdown()
{
    instance().shutdown();
}

void
post_process()
{
    instance().post_process();
}

void
pause()
{
    instance().pause();
}

void
resume()
{
    instance().resume();
}

void
before_fork()
{
    instance().before_fork();
}

void
after_fork()
{
    instance().after_fork();
}

void
postfork_child()
{
    // The old state is leaked on purpose: its threads, mutexes and providers belong to
    // threads that do not exist in the child.
    instance_slot()->abandon_cpu_hw_counters();
    instance_slot() = std::make_unique<sampler_host>().release();
}
}  // namespace rocprofsys::process_sampler
