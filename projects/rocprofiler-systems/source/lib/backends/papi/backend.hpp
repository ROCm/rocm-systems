// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"
#include "logger/debug.hpp"
#include "policies/papi_wrapper_policy.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocprofsys::backends::papi
{

/**
 * @brief Process-wide PAPI access: library setup, event lookup and counting.
 *
 * Create one per process; PAPI's library state is process-global. It holds no
 * thread and no schedule. Everything PAPI-shaped (event sets, thread registration, the
 * order they must be set up and torn down in) stays inside; callers get a @c counter.
 *
 * @tparam Wrapper raw PAPI policy (@c wrapper, or a mock in tests).
 */
template <policies::papi_wrapper_policy Wrapper>
class backend
{
    // Owns one PAPI event-set id. Move-only. Creating it calls PAPI_create_eventset;
    // destroying it stops the set if it runs and frees it. Every call, the destructor
    // included, must run on the thread that created it.
    class set_handle
    {
    public:
        set_handle() { check(Wrapper::create_eventset(&m_id), "PAPI_create_eventset"); }

        set_handle(const set_handle&)            = delete;
        set_handle& operator=(const set_handle&) = delete;

        set_handle(set_handle&& other) noexcept
        : m_id{ std::exchange(other.m_id, Wrapper::k_null) }
        {}

        set_handle& operator=(set_handle&&) = delete;

        ~set_handle() { release(); }

        [[nodiscard]] int get() const noexcept { return m_id; }

        // PAPI multiplexes a set only once it is bound to a component, so this comes
        // before any event is added.
        void multiplex(int component)
        {
            check(Wrapper::assign_eventset_component(m_id, component),
                  "PAPI_assign_eventset_component");
            check(Wrapper::set_multiplex(m_id), "PAPI_set_multiplex");
        }

    private:
        // Never throws. The status of stop says nothing about the release: PAPI answers
        // PAPI_ENOTRUN for a set that never started and PAPI_ENOCMP for one that never
        // held an event. A set that still runs makes cleanup fail with PAPI_EISRUN,
        // which is reported below.
        void release() noexcept
        {
            if(m_id == Wrapper::k_null)
            {
                return;
            }
            static_cast<void>(Wrapper::stop(m_id, nullptr));
            const int cleaned   = Wrapper::cleanup_eventset(m_id);
            const int destroyed = Wrapper::destroy_eventset(&m_id);
            if(cleaned != Wrapper::k_ok || destroyed != Wrapper::k_ok)
            {
                LOG_ERROR("PAPI event set not released: cleanup {}, destroy {}",
                          error_text(cleaned), error_text(destroyed));
            }
            m_id = Wrapper::k_null;
        }

        int m_id = Wrapper::k_null;
    };

    // Registers the calling thread with PAPI until destroyed: PAPI_unregister_thread
    // frees the thread's PAPI state, so it runs after the thread's event sets are gone.
    // Both run on the registering thread. Move-only; a default one registers nothing.
    class thread_registration
    {
    public:
        thread_registration() = default;

        [[nodiscard]] static thread_registration of_calling_thread()
        {
            thread_registration registration;
            check(Wrapper::register_thread(), "PAPI_register_thread");
            registration.m_is_registered = true;
            return registration;
        }

        thread_registration(const thread_registration&)            = delete;
        thread_registration& operator=(const thread_registration&) = delete;

        thread_registration(thread_registration&& other) noexcept
        : m_is_registered{ std::exchange(other.m_is_registered, false) }
        {}

        thread_registration& operator=(thread_registration&&) = delete;

        ~thread_registration()
        {
            if(!m_is_registered)
            {
                return;
            }
            const int status = Wrapper::unregister_thread();
            if(status != Wrapper::k_ok)
            {
                LOG_ERROR("PAPI_unregister_thread failed: {}", error_text(status));
            }
        }

    private:
        bool m_is_registered = false;
    };

public:
    /**
     * @brief Counts a fixed list of events, started when it is created. Move-only.
     *
     * Create it with @c start_thread or @c start_process, or through @c backend. Every
     * call, the destructor included, must run on the thread that created it.
     */
    class counter
    {
    public:
        counter(const counter&)            = delete;
        counter& operator=(const counter&) = delete;
        counter(counter&&) noexcept        = default;
        counter& operator=(counter&&)      = delete;
        ~counter()                         = default;

        /**
         * @brief Registers the calling thread with PAPI and starts counting @p names in
         * it. With multiplexing on, the events are counted in turns, multiplexed on the
         * component of the first event. Destroying the counter unregisters the thread.
         * @param initialized proof that PAPI is set up; the backend's constructor does
         * it.
         * @throws std::invalid_argument for no names or more than k_max_events.
         * @throws std::runtime_error for any other failure. Nothing stays registered
         *         or allocated.
         */
        [[nodiscard]] static counter start_thread(const backend& /*initialized*/,
                                                  std::span<const std::string> names,
                                                  multiplexing                 mode)
        {
            check_count(names);
            // PAPI looks events up in per-thread state, so the thread registers first.
            auto       registration = thread_registration::of_calling_thread();
            const auto component    = multiplex_component(names, mode);
            return counter{ std::move(registration), names, component };
        }

        /**
         * @brief Starts counting @p names, never multiplexed, without registering the
         * calling thread. PAPI ties the set to the calling thread: any thread can read
         * it until the calling thread unregisters from PAPI, so that thread must not
         * unregister while the counter is in use.
         * @param initialized proof that PAPI is set up; the backend's constructor does
         * it.
         * @throws std::invalid_argument for no names or more than k_max_events.
         * @throws std::runtime_error for any other failure. Nothing stays allocated.
         */
        [[nodiscard]] static counter start_process(const backend& /*initialized*/,
                                                   std::span<const std::string> names)
        {
            check_count(names);
            return counter{ thread_registration{}, names, std::nullopt };
        }

        /**
         * @brief Counts since the counter started, in event order.
         * @throws std::runtime_error if PAPI_read fails.
         */
        [[nodiscard]] counter_values read() const
        {
            counter_values values = {};
            check(Wrapper::read(m_set.get(), values.data()), "PAPI_read");
            return values;
        }

        /**
         * @brief Counts since the counter started, in event order, without throwing.
         * Async-signal-safe: no allocation, no lock, so it may run in a signal handler
         * on the counting thread.
         * @return false if PAPI_read fails; @p values is then unspecified.
         */
        [[nodiscard]] bool try_read(counter_values& values) const noexcept
        {
            return Wrapper::read(m_set.get(), values.data()) == Wrapper::k_ok;
        }

        /**
         * @brief Stops counting and returns the final counts. Everything is released
         * when the counter is destroyed.
         * @throws std::runtime_error if PAPI_stop fails.
         */
        [[nodiscard]] counter_values stop()
        {
            counter_values values = {};
            check(Wrapper::stop(m_set.get(), values.data()), "PAPI_stop");
            return values;
        }

    private:
        counter(thread_registration registration, std::span<const std::string> names,
                std::optional<int> multiplex_component)
        : m_registration{ std::move(registration) }
        {
            if(multiplex_component)
            {
                m_set.multiplex(*multiplex_component);
            }
            for(const auto& name : names)
            {
                check(Wrapper::add_named_event(m_set.get(), name.c_str()),
                      fmt::format("PAPI_add_named_event({})", name));
            }
            check(Wrapper::start(m_set.get()), "PAPI_start");
        }

        // Declared first, so the thread is unregistered after the set is released.
        thread_registration m_registration;
        set_handle          m_set;
    };

    /**
     * @brief PAPI_library_init, then PAPI_thread_init. Thread support lets every thread
     * count its own events. Both leave a PAPI that is already initialized as it is.
     * @throws std::runtime_error if either fails, or if libpapi is not the version of
     * papi.h.
     */
    backend()
    {
        const int version = Wrapper::library_init(Wrapper::k_ver_current);
        if(version != Wrapper::k_ver_current)
        {
            // A positive value is the version of the loaded libpapi.
            fail("PAPI_library_init", version,
                 version < 0 ? error_text(version)
                             : "libpapi version differs from papi.h");
        }
        check(Wrapper::thread_init(&current_thread_id), "PAPI_thread_init");
    }

    /**
     * @brief Every event that can be counted alone on this machine, in a stable order:
     * the presets, then the natives and unit masks of each enabled component that is
     * not excluded. A component of thread granularity is counted per thread, any other
     * for the whole process. Each name is listed once, and was added to a throwaway set
     * (nothing is counted).
     * @throws std::runtime_error if PAPI cannot describe an event it enumerated or
     *         cannot create an event set.
     */
    [[nodiscard]] std::vector<event_info> countable_events() const
    {
        listing found;
        int     code = Wrapper::k_preset_mask;
        if(Wrapper::enum_event(&code, Wrapper::k_enum_first) == Wrapper::k_ok)
        {
            do
            {
                consider(code, found);
            } while(Wrapper::enum_event(&code, Wrapper::k_enum_events) == Wrapper::k_ok);
        }
        for(int component = 0; component < Wrapper::num_components(); ++component)
        {
            const auto& info = component_info(component);
            if(is_enabled(info) && scope_of_component(info))
            {
                append_natives(component, found);
            }
        }
        return std::move(found.events);
    }

    /**
     * @brief Describes @p names in order, each with the scope it is counted in.
     * @throws std::invalid_argument naming every name PAPI does not know or that cannot
     *         be added to a set alone, else every event of an excluded component.
     * @throws std::runtime_error for any other PAPI failure.
     */
    [[nodiscard]] std::vector<event_info> describe_events(
        std::span<const std::string> names) const
    {
        std::vector<event_info>  described;
        std::vector<std::string> uncountable;
        std::vector<std::string> excluded;
        for(const auto& name : names)
        {
            const auto found = find_native(name);
            if(!found || !can_add_alone(name))
            {
                uncountable.push_back(name);
            }
            else if(const auto scope = scope_of(*found))
            {
                described.push_back(to_event_info(name, *found, *scope));
            }
            else
            {
                excluded.push_back(fmt::format("{} ({})", name, found->component));
            }
        }
        if(!uncountable.empty())
        {
            throw std::invalid_argument(fmt::format(
                "events that cannot be counted here: {}", fmt::join(uncountable, ", ")));
        }
        if(!excluded.empty())
        {
            throw std::invalid_argument(fmt::format("events of an excluded component: {}",
                                                    fmt::join(excluded, ", ")));
        }
        return described;
    }

    /**
     * @brief Whether counting @p name opens a perf event, which the kernel may refuse
     * (perf_event_paranoid): a preset, or an event of the perf_event component. False
     * for a name PAPI does not know, and for any other component.
     * @throws std::runtime_error for a PAPI failure other than an unknown name.
     */
    [[nodiscard]] bool uses_perf_event(const std::string& name) const
    {
        const auto found = find_native(name);
        return found && (found->is_preset || found->component == k_perf_event_component);
    }

    /**
     * @brief Makes room for @p count more live counters, so creating them later does
     * not grow PAPI's event-set table. PAPI_read looks a set up in that table without a
     * lock, so a reallocation while other threads read can make them read freed
     * memory. Call before threads start counting.
     * @throws std::runtime_error if PAPI cannot create an event set. Nothing stays
     * allocated.
     */
    void reserve_counters(std::size_t count) const
    {
        std::vector<set_handle> handles;
        handles.reserve(count);
        for(std::size_t i = 0; i < count; ++i)
        {
            handles.emplace_back();
        }
    }

    /// @brief See @c counter::start_thread.
    [[nodiscard]] counter start_thread_counter(std::span<const std::string> names,
                                               multiplexing                 mode) const
    {
        return counter::start_thread(*this, names, mode);
    }

    /// @brief See @c counter::start_process.
    [[nodiscard]] counter start_process_counter(std::span<const std::string> names) const
    {
        return counter::start_process(*this, names);
    }

    /**
     * @brief Checks that @p names can be counted in one set, which tells which
     * combinations the CPU's counters allow. Adds them one by one to a throwaway set;
     * nothing is counted. Does nothing for no names.
     * @throws std::invalid_argument naming the first event that does not fit with the
     *         ones before it. Names that cannot be counted alone are not told apart.
     * @throws std::runtime_error for any other failure. Nothing stays allocated.
     */
    void check_fit(std::span<const std::string> names, multiplexing mode) const
    {
        if(names.empty())
        {
            return;
        }
        const auto component = multiplex_component(names, mode);
        set_handle probe{};
        if(component)
        {
            probe.multiplex(*component);
        }
        for(std::size_t i = 0; i < names.size(); ++i)
        {
            const int status = Wrapper::add_named_event(probe.get(), names[i].c_str());
            if(status != Wrapper::k_ok)
            {
                throw std::invalid_argument(fmt::format(
                    "event '{}' cannot be counted together with {}: {}", names[i],
                    fmt::join(names.first(i), ", "), error_text(status)));
            }
        }
    }

private:
    // PAPI_strerror text for code; PAPI returns null for a code it does not know.
    [[nodiscard]] static std::string_view error_text(int code) noexcept
    {
        const char* text = Wrapper::strerror(code);
        return text != nullptr ? std::string_view{ text }
                               : std::string_view{ "unknown error" };
    }

    [[noreturn]] static void fail(std::string_view call, int code,
                                  std::string_view detail)
    {
        throw std::runtime_error(fmt::format("{} failed: {} ({})", call, detail, code));
    }

    // Throws naming call when status is not PAPI_OK.
    static void check(int status, std::string_view call)
    {
        if(status != Wrapper::k_ok)
        {
            fail(call, status, error_text(status));
        }
    }

    static constexpr std::string_view k_perf_event_component = "perf_event";

    // Never counted: the uncore counts per CPU socket, so it cannot be counted for one
    // thread, and needs elevated permissions.
    static constexpr std::array<std::string_view, 1> k_excluded_components = {
        "perf_event_uncore"
    };

    // A component whose events are counted per thread reports thread granularity (as
    // perf_event and appio do, measured: another thread's work does not move them); any
    // other component is counted for the whole process. These claim thread granularity
    // but are process-wide: io reads /proc/self/io, so another thread's reads move it.
    static constexpr std::array<std::string_view, 1> k_process_wide_components = { "io" };

    // An event as PAPI describes it.
    struct native_event
    {
        std::string                symbol;
        std::string                short_description;
        std::string                long_description;
        std::string                component;  // name of the PAPI component counting it
        bool                       is_preset = false;
        std::optional<event_scope> component_scope;  // none: the component is excluded
    };

    struct listing
    {
        std::vector<event_info>         events;
        std::unordered_set<std::string> seen;
    };

    // PAPI keys per-thread state by this id.
    static unsigned long current_thread_id() noexcept
    {
        return static_cast<unsigned long>(::syscall(SYS_gettid));
    }

    // PAPI_read writes one value per event, so a larger set would overflow
    // counter_values.
    static void check_count(std::span<const std::string> names)
    {
        if(names.empty() || names.size() > k_max_events)
        {
            throw std::invalid_argument(fmt::format(
                "a counter counts 1 to {} events, got {}", k_max_events, names.size()));
        }
    }

    // The component a multiplexed set is bound to; none for a plain set or no names.
    [[nodiscard]] static std::optional<int> multiplex_component(
        std::span<const std::string> names, multiplexing mode)
    {
        if(mode == multiplexing::off || names.empty())  // check_count rejects no names
        {
            return std::nullopt;
        }
        return component_of(names.front());
    }

    [[nodiscard]] static int component_of(const std::string& name)
    {
        int code = 0;
        check(Wrapper::event_name_to_code(name.c_str(), &code),
              fmt::format("PAPI_event_name_to_code({})", name));
        const int component = Wrapper::get_event_component(code);
        if(component < 0)
        {
            fail("PAPI_get_event_component", component, error_text(component));
        }
        return component;
    }

    [[nodiscard]] static const Wrapper::component_info_t& component_info(int component)
    {
        const auto* info = Wrapper::get_component_info(component);
        if(info == nullptr)
        {
            throw std::runtime_error(
                fmt::format("PAPI_get_component_info({}) returned null", component));
        }
        return *info;
    }

    // A component with delayed initialization reports PAPI_EDELAY_INIT until it is
    // first used; it is enabled.
    [[nodiscard]] static bool is_enabled(const Wrapper::component_info_t& info)
    {
        return info.disabled == 0 || info.disabled == Wrapper::k_edelay_init;
    }

    // Where a component's events are counted; none for an excluded component.
    [[nodiscard]] static std::optional<event_scope> scope_of_component(
        const Wrapper::component_info_t& component) noexcept
    {
        const std::string_view name{ component.name };
        if(std::ranges::find(k_excluded_components, name) != k_excluded_components.end())
        {
            return std::nullopt;
        }
        const bool is_thread = component.default_granularity == Wrapper::k_grn_thr &&
                               std::ranges::find(k_process_wide_components, name) ==
                                   k_process_wide_components.end();
        return is_thread ? event_scope::thread : event_scope::process;
    }

    // Presets are CPU counters, whichever component PAPI files them under.
    [[nodiscard]] static std::optional<event_scope> scope_of(const native_event& event)
    {
        return event.is_preset ? std::optional{ event_scope::thread }
                               : event.component_scope;
    }

    // name is the string the user passes; PAPI's own symbol may be spelled differently.
    [[nodiscard]] static event_info to_event_info(const std::string&  name,
                                                  const native_event& event,
                                                  event_scope         scope)
    {
        return { .name = name,
                 .title =
                     event.short_description.empty() ? name : event.short_description,
                 .description = event.long_description,
                 .scope       = scope };
    }

    // The event PAPI knows by name, or nullopt. Says nothing about counting it.
    [[nodiscard]] static std::optional<native_event> find_native(const std::string& name)
    {
        int       code   = 0;
        const int status = Wrapper::event_name_to_code(name.c_str(), &code);
        if(status == Wrapper::k_enoevnt)
        {
            return std::nullopt;
        }
        check(status, fmt::format("PAPI_event_name_to_code({})", name));
        return describe(code);
    }

    // Adding to an event set is the test the backend relies on; nothing is counted.
    [[nodiscard]] static bool can_add_alone(const std::string& name)
    {
        const set_handle probe{};
        return Wrapper::add_named_event(probe.get(), name.c_str()) == Wrapper::k_ok;
    }

    static void append_natives(int component, listing& found)
    {
        int code = Wrapper::k_native_mask;
        if(Wrapper::enum_cmp_event(&code, Wrapper::k_enum_first, component) !=
           Wrapper::k_ok)
        {
            return;
        }
        do
        {
            consider(code, found);
            append_unit_masks(code, component, found);
        } while(Wrapper::enum_cmp_event(&code, Wrapper::k_enum_events, component) ==
                Wrapper::k_ok);
    }

    static void append_unit_masks(int event_code, int component, listing& found)
    {
        int code = event_code;
        while(Wrapper::enum_cmp_event(&code, Wrapper::k_ntv_enum_umask, component) ==
              Wrapper::k_ok)
        {
            consider(code, found);
        }
    }

    // libpfm reports modifiers (":u=0", ":period=0") as unit masks; they qualify an
    // event and are not events.
    [[nodiscard]] static bool is_modifier(std::string_view symbol) noexcept
    {
        const auto last_segment = symbol.rfind(':');
        return last_segment != std::string_view::npos &&
               symbol.find('=', last_segment) != std::string_view::npos;
    }

    // A PAPI build that registers a component twice enumerates its events twice.
    static void consider(int code, listing& found)
    {
        const auto event = describe(code);
        if(is_modifier(event.symbol) || !found.seen.insert(event.symbol).second)
        {
            return;
        }
        const auto scope = scope_of(event);
        if(scope && can_add_alone(event.symbol))
        {
            found.events.push_back(to_event_info(event.symbol, event, *scope));
        }
    }

    [[nodiscard]] static native_event describe(int code)
    {
        typename Wrapper::event_info_t info = {};
        check(Wrapper::get_event_info(code, &info),
              fmt::format("PAPI_get_event_info({:#x})", code));
        const auto& component = component_info(info.component_index);
        return { .symbol            = info.symbol,
                 .short_description = info.short_descr,
                 .long_description  = info.long_descr,
                 .component         = component.name,
                 .is_preset         = (code & Wrapper::k_preset_mask) != 0,
                 .component_scope   = scope_of_component(component) };
    }
};

}  // namespace rocprofsys::backends::papi
