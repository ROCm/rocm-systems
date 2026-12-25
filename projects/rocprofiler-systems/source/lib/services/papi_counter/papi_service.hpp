// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/backend.hpp"
#include "backends/papi/types.hpp"
#include "core/state.hpp"
#include "logger/debug.hpp"
#include "policies/papi_wrapper_policy.hpp"
#include "policies/thread_id_policy.hpp"
#include "services/papi_counter/probe_interface.hpp"
#include "services/papi_counter/service_interface.hpp"
#include "services/papi_counter/types.hpp"
#include "services/threads/thread_subscriber_interface.hpp"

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
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocprofsys::services::papi_counter
{

/**
 * @brief Counts the CPU events of registered threads with PAPI: one event set attached
 * to each thread (PAPI_attach), all read by the one reading thread; and the process-wide
 * events, one event set per counter-library component, created by that reading thread.
 * No worker thread: counts are taken only when read_threads() or read_process() is
 * called.
 *
 * The service mutex serializes every PAPI call (also PAPI's initialization, shutdown
 * and the probe). Every public method may be called from any thread, except
 * read_threads() and read_process(), which belong to the one reading thread.
 *
 * Threads are registered by the thread registry (services/threads), which the service
 * subscribes to after configure(). register_thread() and unregister_thread() only queue
 * the tid under a second mutex that is never held across a PAPI call, so a thread does
 * not wait for a read to start or exit; read_threads() attaches and releases the
 * counters. While either mutex is held the calling thread is in the
 * state::thread::Internal state.
 *
 * A thread that cannot be counted (no room for another one, or the counters could not
 * be attached to it) has rows with row_status::not_counted; each of the two causes is
 * logged once per service.
 *
 * @tparam Wrapper raw PAPI policy (@c backends::papi::wrapper, or a fake in tests).
 * @tparam Posix gives the thread id PAPI keys its per-thread state by.
 */
template <policies::papi_wrapper_policy Wrapper, policies::thread_id_policy Posix>
class papi_service final
: public service_interface
, public probe_interface
, public threads::thread_subscriber_interface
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
                m_backend.release_set(*counted.event_set);
            }
        }
    }

    papi_service(const papi_service&)            = delete;
    papi_service& operator=(const papi_service&) = delete;
    papi_service(papi_service&&)                 = delete;
    papi_service& operator=(papi_service&&)      = delete;

    void abandon() noexcept override { m_abandoned = true; }

    void release_thread_counters() noexcept override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        for(const auto& counted : m_threads)
        {
            if(counted.event_set)
            {
                m_backend.release_set(*counted.event_set);
            }
        }
        const internal_lock         pending{ m_pending_mutex };
        std::vector<pending_thread> again;
        for(const auto& counted : m_threads)
        {
            const auto found = m_registered.find(counted.tid);
            if(found != m_registered.end() && found->second == counted.incarnation)
            {
                again.push_back(
                    { .tid = counted.tid, .incarnation = counted.incarnation });
            }
        }
        // Older than every queued registration, so they go first
        m_to_attach.insert(m_to_attach.begin(), again.begin(), again.end());
        m_threads.clear();
        m_to_release.clear();  // nothing is left to release
    }

    [[nodiscard]] std::vector<backends::papi::event_info> probe() const override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        return m_backend.countable_events();
    }

    [[nodiscard]] std::vector<std::string> countable(
        const std::vector<std::string>& events) const override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        return m_backend.countable(events);
    }

    [[nodiscard]] std::vector<backends::papi::component_status> unavailable_components()
        const override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        return m_backend.unavailable_components();
    }

    [[nodiscard]] const std::vector<backends::papi::event_info>& thread_events()
        const override
    {
        return m_thread_events;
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
        {
            const internal_lock pending{ m_pending_mutex };
            throw_if_counting_begun();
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
        auto process_plans = m_backend.plan_process_sets(process_names);
        // A thread may have registered during the PAPI calls above.
        const internal_lock pending{ m_pending_mutex };
        throw_if_counting_begun();
        m_process_plans  = std::move(process_plans);
        m_thread_events  = std::move(thread_events);
        m_event_names    = std::move(thread_names);
        m_process_events = std::move(process_events);
        m_mode           = mode;
    }

    /**
     * @brief Queues thread @p tid for counting: the next read_threads() attaches its
     * counters. Valid from any thread, including @p tid. Makes no PAPI call.
     *
     * @throws std::logic_error before configure(), when thread_events() is empty, when
     *         @p tid is already registered, or after abandon().
     */
    void register_thread(pid_t tid) override
    {
        throw_if_abandoned();
        const internal_lock pending{ m_pending_mutex };
        if(m_thread_events.empty())
        {
            throw std::logic_error("register_thread() without configured thread events");
        }
        if(!m_registered.try_emplace(tid, m_registration_count + 1).second)
        {
            throw std::logic_error(
                fmt::format("register_thread({}): already registered", tid));
        }
        m_counting_begun = true;
        m_to_attach.push_back({ .tid = tid, .incarnation = ++m_registration_count });
    }

    /**
     * @brief Stops counting thread @p tid. Valid from any thread, including @p tid.
     * Makes no PAPI call.
     *
     * If counters are attached, the next read_threads() returns the thread's last row
     * and releases them. An unknown @p tid, or a call after abandon(), is a contract
     * violation: it throws std::logic_error, which in this noexcept function calls
     * std::terminate.
     */
    void unregister_thread(pid_t tid) noexcept override
    {
        throw_if_abandoned();
        const internal_lock pending{ m_pending_mutex };
        erase_registered(tid);
        const auto is_tid = [tid](const pending_thread& thread) {
            return thread.tid == tid;
        };
        if(std::erase_if(m_to_attach, is_tid) == 0)
        {
            m_to_release.push_back(tid);
        }
    }

    [[nodiscard]] std::vector<thread_row> read_threads() override
    {
        throw_if_abandoned();
        const internal_lock         lock{ m_mutex };
        std::vector<pid_t>          retired;
        std::vector<pending_thread> added;
        {
            const internal_lock pending{ m_pending_mutex };
            retired.swap(m_to_release);
            added.swap(m_to_attach);
        }
        std::vector<thread_row> rows;
        rows.reserve(retired.size() + m_threads.size() + added.size());
        // Nothing may throw between attaching a set and storing it.
        m_threads.reserve(m_threads.size() + added.size());
        // Releases come first: an added thread may reuse a retired tid.
        for(const pid_t tid : retired)
        {
            release_retired(tid, rows);
        }
        for(const auto& thread : added)
        {
            add_thread(thread);
        }
        for(const auto& counted : m_threads)
        {
            rows.push_back(read_thread(counted));
        }
        return rows;
    }

    [[nodiscard]] std::vector<long long> read_process() override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        if(m_process_events.empty())
        {
            return {};
        }
        {
            const internal_lock pending{ m_pending_mutex };
            m_counting_begun = true;
        }
        if(m_process_sets.empty())
        {
            create_process_sets();
        }
        return read_process_sets();
    }

    void release_process_counters() noexcept override
    {
        throw_if_abandoned();
        const internal_lock lock{ m_mutex };
        release_process_counters_locked();
    }

private:
    // A mutex of the service, held in the Internal thread state: pushed before locking,
    // popped after unlocking. Lock order: m_mutex, then m_pending_mutex.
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
        std::uint64_t      incarnation = 0;

        [[nodiscard]] bool has_counters() const noexcept { return event_set.has_value(); }
    };

    // A registered thread that read_threads() has not attached yet.
    struct pending_thread
    {
        pid_t         tid         = 0;
        std::uint64_t incarnation = 0;
    };

    // One event set of the process-wide events of one PAPI component.
    struct process_set
    {
        int                      event_set = 0;
        std::vector<std::size_t> positions;  // in m_process_events
    };

    using process_set_plan = backends::papi::backend<Wrapper, Posix>::process_set_plan;

    // PAPI initializes under the mutex, like every later PAPI call.
    [[nodiscard]] backends::papi::backend<Wrapper, Posix> make_backend()
    {
        const internal_lock lock{ m_mutex };
        return backends::papi::backend<Wrapper, Posix>{};
    }

    void throw_if_abandoned() const
    {
        if(m_abandoned)
        {
            throw std::logic_error("PAPI counter service used after abandon()");
        }
    }

    // Held under m_pending_mutex.
    void throw_if_counting_begun() const
    {
        if(m_counting_begun)
        {
            throw std::logic_error("configure() after counting has begun");
        }
    }

    // Held under m_pending_mutex. In unregister_thread(), which is noexcept, an unknown
    // tid terminates.
    void erase_registered(pid_t tid)
    {
        if(m_registered.erase(tid) == 0)
        {
            throw std::logic_error(
                fmt::format("unregister_thread({}): not registered", tid));
        }
    }

    [[nodiscard]] bool is_registered(const pending_thread& thread) const
    {
        const internal_lock pending{ m_pending_mutex };
        const auto          found = m_registered.find(thread.tid);
        return found != m_registered.end() && found->second == thread.incarnation;
    }

    // Held under m_mutex. A counted thread gets one last row before its release. No
    // entry: the thread was unregistered while it was being attached.
    void release_retired(pid_t tid, std::vector<thread_row>& rows)
    {
        const auto counted = std::ranges::find(m_threads, tid, &counted_thread::tid);
        if(counted == m_threads.end())
        {
            return;
        }
        if(counted->event_set)
        {
            rows.push_back(read_thread(*counted));
            m_backend.release_set(*counted->event_set);
        }
        m_threads.erase(counted);
    }

    // Held under m_mutex. Stores the thread, counted or not, unless it was unregistered
    // meanwhile.
    void add_thread(const pending_thread& thread)
    {
        counted_thread counted{ .tid         = thread.tid,
                                .event_set   = std::nullopt,
                                .incarnation = thread.incarnation };
        const bool     is_full =
            std::ranges::count_if(m_threads, &counted_thread::has_counters) >=
            ROCPROFSYS_MAX_THREADS;
        const std::string reason = is_full ? fmt::format("capacity of {} threads reached",
                                                         ROCPROFSYS_MAX_THREADS)
                                           : attach(counted);
        if(!is_registered(thread))
        {
            if(counted.event_set)
            {
                m_backend.release_set(*counted.event_set);
            }
            return;
        }
        m_threads.push_back(counted);
        bool& is_cause_warned = is_full ? m_capacity_warned : m_backend_warned;
        if(!counted.event_set && !std::exchange(is_cause_warned, true))
        {
            LOG_WARNING("PAPI counters: thread {} is not counted: {}", thread.tid,
                        reason);
        }
    }

    // Held under m_mutex. Gives counted its own attached event set, or returns why the
    // backend cannot count it.
    [[nodiscard]] std::string attach(counted_thread& counted) const
    {
        static constexpr std::string_view k_failed = "counters could not be attached";
        std::optional<int>                event_set;
        try
        {
            event_set = m_backend.start_attached_set(counted.tid, m_event_names, m_mode);
        } catch(const std::runtime_error& error)
        {
            return fmt::format("{}: {}", k_failed, error.what());
        }
        if(!event_set)
        {
            return fmt::format("{}: the thread is gone", k_failed);
        }
        // A set that starts but cannot be read is found, and warned about, here instead
        // of failing silently in every later read.
        backends::papi::counter_values values = {};
        const int                      status = m_backend.read(*event_set, values);
        if(status != Wrapper::k_ok)
        {
            m_backend.release_set(*event_set);
            return fmt::format("{}: first read failed with status {}", k_failed, status);
        }
        counted.event_set = event_set;
        return {};
    }

    // Held under m_mutex. A failed read has zeros, never counts from an earlier read.
    [[nodiscard]] thread_row read_thread(const counted_thread& counted) const
    {
        thread_row row{ .tid         = counted.tid,
                        .incarnation = counted.incarnation,
                        .status      = row_status::not_counted };
        if(!counted.event_set)
        {
            return row;
        }
        backends::papi::counter_values values = {};
        if(m_backend.read(*counted.event_set, values) != Wrapper::k_ok)
        {
            row.status = row_status::read_failed;
            return row;
        }
        row.status = row_status::ok;
        row.values = values;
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
                m_process_sets.push_back(
                    { .event_set = m_backend.start_process_set(plan.names),
                      .positions = plan.positions });
            }
        } catch(...)
        {
            release_process_counters_locked();
            throw;
        }
    }

    // Held under m_mutex. Totals in process_events() order.
    [[nodiscard]] std::vector<long long> read_process_sets() const
    {
        std::vector<long long> totals(m_process_events.size());
        for(const auto& set : m_process_sets)
        {
            backends::papi::counter_values values = {};
            if(m_backend.read(set.event_set, values) != Wrapper::k_ok)
            {
                throw std::runtime_error(fmt::format(
                    "PAPI_read failed for the process-wide event set {}", set.event_set));
            }
            for(std::size_t index = 0; index < set.positions.size(); ++index)
            {
                totals[set.positions[index]] = values[index];
            }
        }
        return totals;
    }

    // Held under m_mutex.
    void release_process_counters_locked() noexcept
    {
        for(const auto& set : m_process_sets)
        {
            m_backend.release_set(set.event_set);
        }
        m_process_sets.clear();
    }

    // Declaration order matters: the teardown lock outlives the backend (see the
    // destructor), the mutexes outlive both.
    mutable std::mutex                      m_mutex;
    mutable std::mutex                      m_pending_mutex;
    std::optional<internal_lock>            m_teardown_lock;
    backends::papi::backend<Wrapper, Posix> m_backend;
    std::vector<backends::papi::event_info> m_thread_events;
    std::vector<std::string>                m_event_names;
    std::vector<counted_thread>             m_threads;  // in registration order
    // Under m_pending_mutex (as are m_counting_begun and m_registration_count; changes
    // of m_thread_events hold both mutexes).
    std::unordered_map<pid_t, std::uint64_t> m_registered;  // tid -> incarnation
    std::vector<pending_thread>              m_to_attach;   // in registration order
    std::vector<pid_t>                       m_to_release;
    std::vector<backends::papi::event_info>  m_process_events;
    std::vector<process_set_plan>            m_process_plans;
    std::vector<process_set>     m_process_sets;  // empty until the first read
    backends::papi::multiplexing m_mode               = backends::papi::multiplexing::off;
    std::uint64_t                m_registration_count = 0;
    bool                         m_counting_begun     = false;
    bool                         m_abandoned          = false;
    bool                         m_capacity_warned    = false;
    bool                         m_backend_warned     = false;
};

}  // namespace rocprofsys::services::papi_counter
