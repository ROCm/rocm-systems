// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/backend.hpp"
#include "backends/papi/types.hpp"
#include "core/state.hpp"
#include "logger/debug.hpp"
#include "policies/papi_wrapper_policy.hpp"
#include "services/cpu_hw_counter/probe_interface.hpp"
#include "services/cpu_hw_counter/process_service_interface.hpp"
#include "services/cpu_hw_counter/service_interface.hpp"
#include "services/cpu_hw_counter/thread_counts.hpp"
#include "services/cpu_hw_counter/types.hpp"

#include <fmt/format.h>
#include <sys/types.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::services::cpu_hw_counter
{

/**
 * @brief Counts the CPU events of registered threads with PAPI: one event set attached
 * to each thread (PAPI_attach), all read by the one reading thread; and the process-wide
 * events, one event set per counter-library component, created by that reading thread.
 * No worker thread: counts are taken only when read() or read_process() is called.
 *
 * One mutex serializes every PAPI call (also PAPI's initialization, shutdown and the
 * probe) and every change of the tables; while it is held the calling thread is in the
 * state::thread::Internal state. Every public method may be called from any thread,
 * except read() and read_process(), which belong to the one reading thread.
 *
 * A thread that cannot be counted (no room for another one, or the counters could not
 * be attached to it) is still registered, with row_status::not_counted; each of the two
 * causes is logged once per service.
 *
 * @tparam Wrapper raw PAPI policy (@c backends::papi::wrapper, or a fake in tests).
 */
template <policies::papi_wrapper_policy Wrapper>
class papi_service final
: public service_interface
, public process_service_interface
, public probe_interface
{
public:
    /// @brief Initializes PAPI (see backends::papi::backend).
    /// @throws std::runtime_error if PAPI cannot be initialized.
    papi_service()
    : m_backend{ make_backend() }
    {}

    /// @brief Releases the process-wide counters, then those of every registered thread,
    /// then PAPI shuts down if this service initialized it. An abandoned service makes no
    /// PAPI call and takes no lock.
    ~papi_service() override
    {
        if(m_abandoned)
        {
            m_backend.abandon();
            return;
        }
        // Held until the backend member, destroyed after this body, has shut PAPI down.
        m_teardown_lock.emplace(m_mutex);
        release_process_counters_locked();
        for(const auto& counted : m_threads)
        {
            if(counted.event_set)
            {
                m_backend.release_attached_set(*counted.event_set);
            }
        }
    }

    papi_service(const papi_service&)            = delete;
    papi_service& operator=(const papi_service&) = delete;
    papi_service(papi_service&&)                 = delete;
    papi_service& operator=(papi_service&&)      = delete;

    /**
     * @brief For a service inherited by a forked child: PAPI state of the parent must
     * not be touched from there. Afterwards every method that would call PAPI throws
     * std::logic_error before calling it, and the destructor makes no PAPI call and
     * takes no lock.
     */
    void abandon() noexcept { m_abandoned = true; }

    [[nodiscard]] std::vector<backends::papi::event_info> probe() const override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        return m_backend.countable_events();
    }

    [[nodiscard]] std::vector<backends::papi::component_status> unavailable_components()
        const override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        return m_backend.unavailable_components();
    }

    [[nodiscard]] const std::vector<backends::papi::event_info>& events() const override
    {
        return m_events;
    }

    [[nodiscard]] const std::vector<backends::papi::event_info>& process_events()
        const override
    {
        return m_process_events;
    }

    void configure(const std::vector<std::string>& events,
                   backends::papi::multiplexing    mode) override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        if(m_counting_begun)
        {
            throw std::logic_error("configure() after counting has begun");
        }
        std::vector<backends::papi::event_info> thread_events;
        std::vector<std::string>                thread_names;
        std::vector<backends::papi::event_info> process_events;
        std::vector<std::string>                process_names;
        for(auto& info : m_backend.validate_set(events, mode))
        {
            const bool is_thread = info.scope == backends::papi::event_scope::thread;
            (is_thread ? thread_names : process_names).push_back(info.name);
            (is_thread ? thread_events : process_events).push_back(std::move(info));
        }
        m_process_plans  = m_backend.plan_process_sets(process_names);
        m_events         = std::move(thread_events);
        m_event_names    = std::move(thread_names);
        m_process_events = std::move(process_events);
        m_mode           = mode;
        m_is_configured  = true;
    }

    void start() override
    {
        const internal_lock lock{ m_mutex };
        if(!m_is_configured)
        {
            throw std::logic_error("start() before configure()");
        }
        m_counting_begun = true;
        if(m_state == collection_state::stopped)
        {
            m_running_epoch = ++m_epoch_count;
        }
        m_state = collection_state::running;
    }

    void stop() noexcept override
    {
        const internal_lock lock{ m_mutex };
        m_state         = collection_state::stopped;
        m_running_epoch = thread_counts::k_no_epoch;
    }

    void pause() noexcept override
    {
        const internal_lock lock{ m_mutex };
        if(m_state == collection_state::running)
        {
            m_state         = collection_state::paused;
            m_running_epoch = thread_counts::k_no_epoch;
        }
    }

    void resume() noexcept override
    {
        const internal_lock lock{ m_mutex };
        if(m_state == collection_state::paused)
        {
            m_state         = collection_state::running;
            m_running_epoch = ++m_epoch_count;
        }
    }

    void register_thread(pid_t tid) override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        if(m_events.empty())
        {
            throw std::logic_error("register_thread() without configured thread events");
        }
        if(find_thread(tid) != m_threads.end())
        {
            throw std::logic_error(
                fmt::format("register_thread({}): already registered", tid));
        }
        m_counting_begun = true;
        if(std::ranges::count_if(m_threads, &counted_thread::has_counters) >=
           ROCPROFSYS_MAX_THREADS)
        {
            add_not_counted(
                tid, m_capacity_warned,
                fmt::format("capacity of {} threads reached", ROCPROFSYS_MAX_THREADS));
            return;
        }
        add_attached(tid);
    }

    void unregister_thread(pid_t tid) noexcept override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        const auto          counted = find_registered(tid);
        if(counted->event_set)
        {
            m_backend.release_attached_set(*counted->event_set);
        }
        m_threads.erase(counted);
    }

    [[nodiscard]] bool read(std::vector<thread_row>& rows) override
    {
        throw_if_abandoned();
        rows.clear();
        const internal_lock lock{ m_mutex };
        if(m_state != collection_state::running)
        {
            return false;
        }
        rows.reserve(m_threads.size());
        for(auto& counted : m_threads)
        {
            rows.push_back(read_thread(counted));
        }
        return true;
    }

    [[nodiscard]] bool read_process(std::vector<long long>& values) override
    {
        throw_if_abandoned();
        values.clear();
        const internal_lock lock{ m_mutex };
        if(m_state != collection_state::running || m_process_events.empty())
        {
            return false;
        }
        if(m_process_sets.empty())
        {
            create_process_sets();
        }
        read_process_sets(values);
        return true;
    }

    void release_process_counters() noexcept override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        release_process_counters_locked();
    }

private:
    enum class collection_state
    {
        stopped,
        running,
        paused,
    };

    // The service mutex, held in the Internal thread state: pushed before locking,
    // popped after unlocking.
    class internal_lock
    {
    public:
        explicit internal_lock(std::mutex& mutex)
        : m_lock{ mutex }
        {}
        ~internal_lock() = default;

        internal_lock(const internal_lock&)            = delete;
        internal_lock& operator=(const internal_lock&) = delete;
        internal_lock(internal_lock&&)                 = delete;
        internal_lock& operator=(internal_lock&&)      = delete;

    private:
        state::thread::scoped_guard m_state =
            state::thread::scoped(state::thread::Internal);
        std::lock_guard<std::mutex> m_lock;
    };

    struct counted_thread
    {
        pid_t              tid = 0;
        std::optional<int> event_set;  // none: not_counted
        thread_counts      counts;

        [[nodiscard]] bool has_counters() const noexcept { return event_set.has_value(); }
    };

    // One event set of the process-wide events of one PAPI component.
    struct process_set
    {
        int                                     event_set = 0;
        std::vector<std::size_t>                positions;  // in m_process_events
        std::vector<backends::papi::value_kind> kinds;
        thread_counts                           counts;
    };

    using process_set_plan = backends::papi::backend<Wrapper>::process_set_plan;

    // PAPI initializes under the mutex, like every later PAPI call.
    [[nodiscard]] backends::papi::backend<Wrapper> make_backend()
    {
        const internal_lock lock{ m_mutex };
        return backends::papi::backend<Wrapper>{};
    }

    void throw_if_abandoned() const
    {
        if(m_abandoned)
        {
            throw std::logic_error("CPU HW counter service used after abandon()");
        }
    }

    [[nodiscard]] auto find_thread(pid_t tid)
    {
        return std::ranges::find(m_threads, tid, &counted_thread::tid);
    }

    [[nodiscard]] auto find_registered(pid_t tid)
    {
        const auto counted = find_thread(tid);
        if(counted == m_threads.end())
        {
            throw std::logic_error(
                fmt::format("unregister_thread({}): not registered", tid));
        }
        return counted;
    }

    // Held under m_mutex. Registers tid with its own attached event set, or as
    // not_counted if the backend cannot count it.
    void add_attached(pid_t tid)
    {
        std::optional<int> event_set;
        try
        {
            event_set = m_backend.start_attached_set(tid, m_event_names, m_mode);
        } catch(const std::runtime_error& error)
        {
            add_unattached(tid, error.what());
            return;
        }
        if(!event_set)
        {
            add_unattached(tid, "the thread is gone");
            return;
        }
        backends::papi::counter_values raw = {};
        const int status                   = m_backend.read_attached_set(*event_set, raw);
        if(status != Wrapper::k_ok)
        {
            m_backend.release_attached_set(*event_set);
            add_unattached(tid, fmt::format("first read failed with status {}", status));
            return;
        }
        thread_counts counts;
        counts.restart(raw, m_running_epoch);
        m_threads.push_back({ .tid = tid, .event_set = event_set, .counts = counts });
    }

    void add_unattached(pid_t tid, std::string_view reason)
    {
        add_not_counted(tid, m_backend_warned,
                        fmt::format("counters could not be attached: {}", reason));
    }

    // Held under m_mutex. The first thread of each cause is logged.
    void add_not_counted(pid_t tid, bool& is_cause_warned, std::string_view reason)
    {
        m_threads.push_back({ .tid = tid, .event_set = std::nullopt, .counts = {} });
        if(!std::exchange(is_cause_warned, true))
        {
            LOG_WARNING("CPU HW counters: thread {} is not counted: {}", tid, reason);
        }
    }

    // Held under m_mutex. A failed read has zeros, never counts from an earlier read.
    [[nodiscard]] thread_row read_thread(counted_thread& counted) const
    {
        thread_row row{ .tid = counted.tid, .status = row_status::not_counted };
        if(!counted.event_set)
        {
            return row;
        }
        backends::papi::counter_values raw = {};
        if(m_backend.read_attached_set(*counted.event_set, raw) != Wrapper::k_ok)
        {
            row.status = row_status::read_failed;
            return row;
        }
        row.status = row_status::ok;
        row.values = counted.counts.update(raw, m_running_epoch);
        return row;
    }

    // Held under m_mutex. Creates and starts the process-wide sets; nothing is left
    // behind if one cannot be. The calling thread is never registered with or
    // unregistered from PAPI: unregistering would free every event set attached to its
    // tid, and PAPI reuses the freed index for the next set.
    void create_process_sets()
    {
        try
        {
            for(const auto& plan : m_process_plans)
            {
                m_process_sets.push_back(start_process_set(plan));
            }
        } catch(...)
        {
            release_process_counters_locked();
            throw;
        }
    }

    [[nodiscard]] process_set start_process_set(const process_set_plan& plan)
    {
        const int   event_set = m_backend.start_process_set(plan.names);
        process_set created{
            .event_set = event_set, .positions = plan.positions, .kinds = {}, .counts = {}
        };
        for(const auto position : plan.positions)
        {
            created.kinds.push_back(m_process_events[position].value);
        }
        backends::papi::counter_values raw = {};
        if(!m_backend.read(event_set, raw))
        {
            m_backend.release_process_set(event_set);
            throw std::runtime_error(fmt::format(
                "PAPI_read failed for the new process-wide event set {}", event_set));
        }
        created.counts.restart(raw, m_running_epoch, created.kinds);
        return created;
    }

    // Held under m_mutex. Fills values in process_events() order.
    void read_process_sets(std::vector<long long>& values)
    {
        values.assign(m_process_events.size(), 0);
        for(auto& set : m_process_sets)
        {
            backends::papi::counter_values raw = {};
            if(!m_backend.read(set.event_set, raw))
            {
                values.clear();
                throw std::runtime_error(fmt::format(
                    "PAPI_read failed for the process-wide event set {}", set.event_set));
            }
            const auto counts = set.counts.update(raw, m_running_epoch);
            for(std::size_t index = 0; index < set.positions.size(); ++index)
            {
                values[set.positions[index]] = counts[index];
            }
        }
    }

    // Held under m_mutex.
    void release_process_counters_locked() noexcept
    {
        for(const auto& set : m_process_sets)
        {
            m_backend.release_process_set(set.event_set);
        }
        m_process_sets.clear();
    }

    // Declaration order matters: the teardown lock outlives the backend (see the
    // destructor), the mutex outlives both.
    mutable std::mutex                      m_mutex;
    std::optional<internal_lock>            m_teardown_lock;
    backends::papi::backend<Wrapper>        m_backend;
    std::vector<backends::papi::event_info> m_events;
    std::vector<std::string>                m_event_names;
    std::vector<counted_thread>             m_threads;  // in registration order
    std::vector<backends::papi::event_info> m_process_events;
    std::vector<process_set_plan>           m_process_plans;
    std::vector<process_set>                m_process_sets;  // empty until the first read
    backends::papi::multiplexing            m_mode  = backends::papi::multiplexing::off;
    collection_state                        m_state = collection_state::stopped;
    std::uint64_t                           m_epoch_count     = 0;
    std::uint64_t                           m_running_epoch   = thread_counts::k_no_epoch;
    bool                                    m_is_configured   = false;
    bool                                    m_counting_begun  = false;
    bool                                    m_abandoned       = false;
    bool                                    m_capacity_warned = false;
    bool                                    m_backend_warned  = false;
};

}  // namespace rocprofsys::services::cpu_hw_counter
