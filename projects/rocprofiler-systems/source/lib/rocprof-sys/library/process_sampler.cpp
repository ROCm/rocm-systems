// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/process_sampler.hpp"

#include "common/clocks.hpp"
#include "core/collection/sample_collector.hpp"
#include "core/collection/source_interface.hpp"
#include "core/collection/source_options.hpp"
#include "core/config.hpp"
#include "core/state.hpp"
#include "core/trace_cache/cache_manager.hpp"
#include "core/trace_cache/collection_sink.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "library/runtime.hpp"
#include "library/source_factory.hpp"
#include "logger/debug.hpp"

#include <fmt/format.h>
#include <timemory/process/threading.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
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
    // thread_info reads timemory's id offset; no project-owned naming facility exists
    threading::offset_this_id(true);
    threading::set_thread_name(fmt::format("omni.{}", source).c_str());
    state::thread::push(state::thread::Internal);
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

/** The process-wide sampler, its lifecycle and the sources queued before setup(). */
class sampler_host
{
public:
    void add_source(std::unique_ptr<collection::source_interface> source)
    {
        const std::lock_guard lock(m_mutex);
        if(!m_sampler)
        {
            m_pending.push_back(std::move(source));
            return;
        }
        if(m_state.load() == state::process::Finalized)
        {
            LOG_DEBUG("Source not added: the background sampler is shut down.");
            return;
        }
        m_sampler->collector().add_source(std::move(source));
        if(m_state.load() == state::process::Active)
        {
            ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);
            m_sampler->collector().start();
        }
    }

    void setup()
    {
        const std::lock_guard lock(m_mutex);
        if(m_sampler)
        {
            // Stopped while still reachable, so a fork meanwhile still finds its sources
            m_sampler->collector().stop();
        }
        take_sampler().reset();
        m_state.store(state::process::PreInit);

        auto next = std::make_unique<collector_bundle>();
        for(auto& source : make_default_sources(make_source_options()))
        {
            next->collector().add_source(std::move(source));
        }
        for(auto& source : std::exchange(m_pending, {}))
        {
            next->collector().add_source(std::move(source));
        }
        install(std::move(next));
    }

    void start()
    {
        const std::lock_guard lock(m_mutex);
        if(!m_sampler || m_state.load() != state::process::PreInit)
        {
            return;
        }
        ROCPROFSYS_SCOPED_SAMPLING_ON_CHILD_THREADS(false);
        m_sampler->collector().start();
        m_state.store(state::process::Active);
    }

    void shutdown()
    {
        if(g_is_poll_thread)
        {
            // No thread can be joined from here and m_mutex may be held by a thread
            // that waits for this one. Every source is told to be quiet for good: the
            // polls in flight are waited for, so finalize does not run under them, and
            // no new one starts. The pointer is used without m_swap_mutex held: a poll
            // of another source may be inside a fork hook that needs it.
            m_state.store(state::process::Finalized);
            if(auto* sampler = current_sampler())
            {
                sampler->collector().before_fork();
            }
            return;
        }
        const std::lock_guard lock(m_mutex);
        m_state.store(state::process::Finalized);
        if(m_sampler)
        {
            m_sampler->collector().stop();
        }
    }

    void post_process()
    {
        if(g_is_poll_thread)
        {
            return;
        }
        const std::lock_guard lock(m_mutex);
        take_sampler().reset();
    }

    void pause()
    {
        const std::lock_guard lock(m_swap_mutex);
        m_paused = true;
        if(m_sampler)
        {
            m_sampler->collector().pause();
        }
    }

    void resume()
    {
        const std::lock_guard lock(m_swap_mutex);
        m_paused = false;
        if(m_sampler)
        {
            m_sampler->collector().resume();
        }
    }

    /** Before fork(). The sampler cannot be replaced or destroyed until after_fork(). */
    void before_fork()
    {
        collector_bundle* sampler = nullptr;
        {
            const std::lock_guard lock(m_swap_mutex);
            ++m_forks;
            sampler = m_sampler.get();
        }
        if(sampler != nullptr)
        {
            sampler->collector().before_fork();
        }
    }

    void after_fork()
    {
        if(auto* sampler = current_sampler())
        {
            sampler->collector().after_fork();
        }
        {
            const std::lock_guard lock(m_swap_mutex);
            --m_forks;
        }
        m_no_fork.notify_all();
    }

private:
    [[nodiscard]] collector_bundle* current_sampler()
    {
        const std::lock_guard lock(m_swap_mutex);
        return m_sampler.get();
    }

    /** Caller holds m_mutex. Waits for a fork in progress. The returned sampler is
     * stopped and destroyed by the caller outside m_swap_mutex, so pause() and resume()
     * never wait for it. */
    [[nodiscard]] std::unique_ptr<collector_bundle> take_sampler()
    {
        std::unique_lock lock(m_swap_mutex);
        m_no_fork.wait(lock, [this] { return m_forks == 0; });
        return std::exchange(m_sampler, nullptr);
    }

    /** Caller holds m_mutex. Waits for a fork in progress. A sampler installed while
     * paused starts paused. */
    void install(std::unique_ptr<collector_bundle> next)
    {
        std::unique_lock lock(m_swap_mutex);
        m_no_fork.wait(lock, [this] { return m_forks == 0; });
        m_sampler = std::move(next);
        if(m_paused)
        {
            m_sampler->collector().pause();
        }
    }

    /** Lifecycle: setup, start, shutdown, add_source, post_process. */
    std::mutex m_mutex;
    /** Short: m_sampler (written with m_mutex held too), m_paused and m_forks. */
    std::mutex              m_swap_mutex;
    std::condition_variable m_no_fork;
    /** PreInit: set up, not started. Active: started. Finalized: shut down. */
    std::atomic<state::process::State> m_state{ state::process::PreInit };
    bool                               m_paused = false;
    /** Forks between before_fork() and after_fork(). */
    int                                                        m_forks = 0;
    std::vector<std::unique_ptr<collection::source_interface>> m_pending;
    std::unique_ptr<collector_bundle>                          m_sampler;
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
block()
{
    instance().before_fork();
}

void
unblock()
{
    instance().after_fork();
}

void
postfork_child()
{
    // The old state is leaked on purpose: its threads, mutexes and providers belong to
    // threads that do not exist in the child.
    instance_slot() = std::make_unique<sampler_host>().release();
}
}  // namespace rocprofsys::process_sampler
