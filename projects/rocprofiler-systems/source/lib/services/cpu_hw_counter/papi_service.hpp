// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/backend.hpp"
#include "backends/papi/types.hpp"
#include "logger/debug.hpp"
#include "policies/papi_wrapper_policy.hpp"
#include "services/cpu_hw_counter/probe_interface.hpp"
#include "services/cpu_hw_counter/process_service_interface.hpp"
#include "services/cpu_hw_counter/service_interface.hpp"
#include "services/cpu_hw_counter/thread_counts.hpp"
#include "services/cpu_hw_counter/types.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocprofsys::services::cpu_hw_counter
{

static_assert(std::is_same_v<counter_values, backends::papi::counter_values>,
              "the service passes PAPI's counts through unchanged");

/**
 * @brief The PAPI counting service, and its own probe: probe() and configure() use the
 * same backend, so every event probe() lists is accepted by configure() alone.
 *
 * configure() routes each event by its PAPI component: perf_event events get one PAPI
 * event set per registered thread, created, read and destroyed by that thread; net
 * events get one event set for the whole process, created by the first read_process()
 * and read by that one thread. start(), stop(), pause() and resume() only switch a
 * state that both reads check; the counters keep running.
 *
 * @tparam Wrapper raw PAPI policy (@c backends::papi::wrapper, or a mock in tests).
 */
template <policies::papi_wrapper_policy Wrapper>
class papi_service final
: public service_interface
, public probe_interface
, public process_service_interface
{
public:
    /**
     * @brief Room for @p max_threads registered threads at a time. PAPI's event-set
     * table is grown for them here, so construct the service before threads count.
     * @param papi the process's PAPI backend; must outlive the service.
     * @param mode whether the per-thread events are multiplexed; process-wide events
     *        never are.
     * @throws std::invalid_argument for @p max_threads == 0.
     * @throws std::runtime_error if PAPI fails.
     */
    papi_service(const backends::papi::backend<Wrapper>& papi, std::size_t max_threads,
                 multiplexing mode = multiplexing::off)
    : m_papi{ papi }
    , m_multiplexing{ mode }
    , m_slots(max_threads)
    {
        if(max_threads == 0)
        {
            throw std::invalid_argument("papi_service needs room for a thread");
        }
        // One set per thread, the process-wide set, and the throwaway set of a probe()
        // or configure() meanwhile.
        m_papi.reserve_counters(max_threads + 2);
    }

    /// @brief Reports threads that never unregistered; their counters are then
    /// released from the destroying thread.
    ~papi_service() override
    {
        const auto registered = std::ranges::count_if(
            m_slots, [](const thread_slot& slot) { return slot.is_in_use; });
        if(registered != 0)
        {
            LOG_ERROR("{} threads never unregistered from the CPU HW counter service",
                      registered);
        }
    }

    papi_service(const papi_service&)            = delete;
    papi_service& operator=(const papi_service&) = delete;
    papi_service(papi_service&&)                 = delete;
    papi_service& operator=(papi_service&&)      = delete;

    [[nodiscard]] std::vector<event_info> probe() const override
    {
        return m_papi.countable_events();
    }

    [[nodiscard]] const std::vector<event_info>& events() const override
    {
        return m_events;
    }

    void configure(const std::vector<std::string>& events) override
    {
        const std::lock_guard lock{ m_mutex };
        if(m_is_counting_begun)
        {
            throw std::logic_error("configure() after counting began");
        }
        check_count(events);
        reject_repeated(events);
        const auto described     = m_papi.describe_events(events);
        auto       per_thread    = in_scope(described, event_scope::thread);
        auto       per_process   = in_scope(described, event_scope::process);
        auto       thread_names  = names_of(per_thread);
        auto       process_names = names_of(per_process);
        // Adding them to one set is what tells whether they fit together; each scope
        // has its own sets.
        m_papi.check_fit(thread_names, m_multiplexing);
        m_papi.check_fit(process_names, multiplexing::off);
        m_events              = std::move(per_thread);
        m_event_names         = std::move(thread_names);
        m_process_events      = std::move(per_process);
        m_process_event_names = std::move(process_names);
        m_is_configured       = true;
    }

    void start() override
    {
        {
            const std::lock_guard lock{ m_mutex };
            if(!m_is_configured)
            {
                throw std::logic_error("start() before configure()");
            }
        }
        move(collection::stopped, collection::running);
        move(collection::paused, collection::running);
    }

    void stop() noexcept override
    {
        move(collection::running, collection::stopped);
        move(collection::paused, collection::stopped);
    }

    void pause() noexcept override { move(collection::running, collection::paused); }

    void resume() noexcept override { move(collection::paused, collection::running); }

    [[nodiscard]] counting_handle register_thread() override
    {
        const std::size_t index = claim_slot();
        auto&             slot  = m_slots[index];
        try
        {
            slot.counting.emplace(
                m_papi.start_thread_counter(m_event_names, m_multiplexing));
            const auto raw   = slot.counting->read();
            const auto phase = m_phase.load();
            slot.counts.restart(raw, is_running(phase) ? epoch_of(phase)
                                                       : thread_counts::k_no_epoch);
        } catch(...)
        {
            release_slot(index);
            throw;
        }
        return counting_handle{ static_cast<std::int64_t>(index) };
    }

    [[nodiscard]] bool read(counting_handle handle,
                            counter_values& values) noexcept override
    {
        const auto phase = m_phase.load(std::memory_order_acquire);
        if(!is_running(phase))
        {
            return false;
        }
        auto&          slot = m_slots[to_index(handle)];
        counter_values raw  = {};
        if(!slot.counting->try_read(raw))
        {
            return false;
        }
        values = slot.counts.update(raw, epoch_of(phase));
        return true;
    }

    [[nodiscard]] counter_values unregister_thread(counting_handle handle) override
    {
        const std::size_t index = to_index(handle);
        if(index >= m_slots.size() || !m_slots[index].counting)
        {
            throw std::logic_error("unregister_thread() with a handle no thread holds");
        }
        auto&          slot = m_slots[index];
        counter_values raw  = {};
        try
        {
            raw = slot.counting->stop();
        } catch(...)
        {
            release_slot(index);
            throw;
        }
        const auto phase  = m_phase.load();
        const auto counts = is_running(phase) ? slot.counts.update(raw, epoch_of(phase))
                                              : slot.counts.last();
        release_slot(index);
        return counts;
    }

    [[nodiscard]] const std::vector<event_info>& process_events() const override
    {
        return m_process_events;
    }

    [[nodiscard]] bool read_process(counter_values& values) noexcept override
    {
        const auto phase = m_phase.load(std::memory_order_acquire);
        if(!is_running(phase))
        {
            return false;
        }
        if(!m_process_set && !start_process_set(epoch_of(phase)))
        {
            return false;
        }
        counter_values raw = {};
        if(!m_process_set->try_read(raw))
        {
            return false;
        }
        values = m_process_counts.update(raw, epoch_of(phase));
        return true;
    }

private:
    // Low bits of m_phase. Values are stored in an atomic integer.
    enum class collection : std::uint64_t
    {
        stopped,
        running,
        paused,
    };

    static constexpr std::uint64_t k_state_bits = 2;
    static constexpr std::uint64_t k_state_mask =
        (std::uint64_t{ 1 } << k_state_bits) - 1;

    using counter_t = backends::papi::backend<Wrapper>::counter;

    // is_in_use and tid change under m_mutex; the rest only in the thread holding the
    // slot.
    struct thread_slot
    {
        bool                     is_in_use = false;
        std::thread::id          tid;
        std::optional<counter_t> counting;  // built and used by its own thread
        thread_counts            counts;
    };

    static constexpr std::uint64_t state_bits(collection state) noexcept
    {
        return static_cast<std::uint64_t>(state);
    }

    static constexpr bool is_running(std::uint64_t phase) noexcept
    {
        return (phase & k_state_mask) == state_bits(collection::running);
    }

    static constexpr std::uint64_t epoch_of(std::uint64_t phase) noexcept
    {
        return phase >> k_state_bits;
    }

    static std::size_t to_index(counting_handle handle) noexcept
    {
        return static_cast<std::size_t>(handle);
    }

    static std::vector<event_info> in_scope(const std::vector<event_info>& events,
                                            event_scope                    scope)
    {
        std::vector<event_info> selected;
        std::ranges::copy_if(
            events, std::back_inserter(selected),
            [scope](const event_info& event) { return event.scope == scope; });
        return selected;
    }

    static std::vector<std::string> names_of(const std::vector<event_info>& events)
    {
        std::vector<std::string> names;
        std::ranges::transform(events, std::back_inserter(names), &event_info::name);
        return names;
    }

    static void check_count(const std::vector<std::string>& names)
    {
        if(names.empty() || names.size() > k_max_events)
        {
            throw std::invalid_argument(fmt::format(
                "a thread counts 1 to {} events, got {}", k_max_events, names.size()));
        }
    }

    static void reject_repeated(const std::vector<std::string>& names)
    {
        std::unordered_set<std::string_view> seen;
        std::vector<std::string_view>        repeated;
        for(const auto& name : names)
        {
            if(!seen.insert(name).second &&
               std::ranges::find(repeated, name) == repeated.end())
            {
                repeated.emplace_back(name);
            }
        }
        if(!repeated.empty())
        {
            throw std::invalid_argument(fmt::format("events listed more than once: {}",
                                                    fmt::join(repeated, ", ")));
        }
    }

    // Creates the process-wide event set in the calling thread. False if there is no
    // process-wide event, or if PAPI fails; that is reported once and later calls fail
    // at once.
    [[nodiscard]] bool start_process_set(std::uint64_t running_epoch) noexcept
    {
        if(m_is_process_set_failed)
        {
            return false;
        }
        try
        {
            const std::lock_guard lock{ m_mutex };
            if(m_process_event_names.empty())
            {
                return false;
            }
            m_process_set.emplace(m_papi.start_process_counter(m_process_event_names));
            m_is_counting_begun = true;
        } catch(const std::exception& failure)
        {
            m_is_process_set_failed = true;
            LOG_ERROR("process-wide events are not counted: {}", failure.what());
            return false;
        }
        m_process_counts.restart({}, running_epoch);  // a new set counts from zero
        return true;
    }

    // Moves to target if collection is in state from; reaching running starts an epoch.
    void move(collection from, collection target) noexcept
    {
        auto current = m_phase.load();
        while((current & k_state_mask) == state_bits(from))
        {
            const auto epoch =
                epoch_of(current) + (target == collection::running ? 1 : 0);
            if(m_phase.compare_exchange_weak(current, (epoch << k_state_bits) |
                                                          state_bits(target)))
            {
                return;
            }
        }
    }

    [[nodiscard]] std::size_t claim_slot()
    {
        const auto            tid = std::this_thread::get_id();
        const std::lock_guard lock{ m_mutex };
        if(!m_is_configured)
        {
            throw std::logic_error("register_thread() before configure()");
        }
        if(m_event_names.empty())
        {
            throw std::logic_error("register_thread() without a per-thread event");
        }
        if(std::ranges::any_of(m_slots, [tid](const thread_slot& slot) {
               return slot.is_in_use && slot.tid == tid;
           }))
        {
            throw std::runtime_error("the calling thread is already registered");
        }
        const auto free = std::ranges::find_if(
            m_slots, [](const thread_slot& slot) { return !slot.is_in_use; });
        if(free == m_slots.end())
        {
            throw std::runtime_error(fmt::format(
                "no room for more than {} registered threads", m_slots.size()));
        }
        free->is_in_use     = true;
        free->tid           = tid;
        m_is_counting_begun = true;
        return static_cast<std::size_t>(std::distance(m_slots.begin(), free));
    }

    // Releases the PAPI state first, outside the lock, on the slot's own thread.
    void release_slot(std::size_t index)
    {
        auto& slot = m_slots[index];
        slot.counting.reset();
        const std::lock_guard lock{ m_mutex };
        slot.is_in_use = false;
        slot.tid       = {};
    }

    const backends::papi::backend<Wrapper>& m_papi;
    multiplexing                            m_multiplexing;
    std::vector<std::string>                m_event_names;  // per-thread events
    std::vector<event_info>                 m_events;
    std::vector<std::string>                m_process_event_names;
    std::vector<event_info>                 m_process_events;
    // Sized at construction and never resized, so read() indexes it without a lock.
    std::vector<thread_slot> m_slots;
    // The process-wide event set; touched only by the thread that calls read_process()
    // (and by the destructor).
    std::optional<counter_t> m_process_set;
    bool                     m_is_process_set_failed = false;
    thread_counts            m_process_counts;
    std::mutex m_mutex;  // guards configuration, slot ownership, m_is_counting_begun
    bool       m_is_configured         = false;
    bool       m_is_counting_begun     = false;  // configure() is refused once true
    std::atomic<std::uint64_t> m_phase = 0;      // epoch << k_state_bits | collection
};

}  // namespace rocprofsys::services::cpu_hw_counter
