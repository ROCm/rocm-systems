// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/papi/types.hpp"
#include "logger/debug.hpp"
#include "policies/papi_wrapper_policy.hpp"
#include "policies/thread_id_policy.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <sys/types.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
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
 * @brief The PAPI rules behind per-thread counting of perf_event events and
 * process-wide counting of the components in @c k_known_components.
 *
 * Create one per process and share it: the constructor is the process's only PAPI
 * initialization, and the destructor shuts PAPI down if the constructor initialized it
 * (every event set must be destroyed by then). Not thread-safe: PAPI looks event sets up
 * without a lock in a table that creating a set can reallocate, so the caller must
 * serialize all calls, on every thread. PAPI registers a thread on its first event set
 * by itself.
 *
 * @tparam Wrapper raw PAPI policy (@c wrapper, or a fake in tests).
 * @tparam Posix gives the thread id PAPI keys its per-thread state by.
 */
template <policies::papi_wrapper_policy Wrapper, policies::thread_id_policy Posix>
class backend
{
public:
    /// @brief One event set of process-wide events (see @c plan_process_sets).
    struct process_set_plan
    {
        std::vector<std::string> names;
        std::vector<std::size_t> positions;  // of names in the list that was planned
    };

    // Initializes PAPI for per-thread counting: PAPI_library_init unless PAPI is already
    // initialized (e.g. by timemory), and PAPI_thread_init unless thread support already
    // is. Throws std::runtime_error if either fails, leaving PAPI as it was found.
    backend()
    {
        if(!library_initialized())
        {
            if(Wrapper::library_init(Wrapper::k_ver_current) != Wrapper::k_ver_current)
            {
                throw std::runtime_error("PAPI_library_init failed");
            }
            m_owns_library = true;
        }
        try
        {
            if(!threads_initialized())
            {
                check(Wrapper::thread_init(&current_thread_id), "PAPI_thread_init");
            }
        } catch(...)
        {
            if(m_owns_library)
            {
                Wrapper::shutdown();
            }
            throw;
        }
    }

    // PAPI_shutdown, only if the constructor initialized PAPI: it also frees what
    // PAPI_attach left per thread. Every event set must be destroyed first.
    ~backend()
    {
        if(m_owns_library && !m_abandoned)
        {
            Wrapper::shutdown();
        }
    }

    // Makes the destructor make no PAPI call. For a backend inherited by a forked child:
    // PAPI state of the parent must not be touched from there.
    void abandon() noexcept { m_abandoned = true; }

    backend(const backend&)            = delete;
    backend& operator=(const backend&) = delete;

    // Events that can be counted alone on this machine: the available presets, then the
    // natives and named unit masks of the first perf_event component (all per thread),
    // then the natives of every process-wide component, in component order. Each name is
    // listed once and was added to a throwaway event set (no counting). Throws
    // std::runtime_error if PAPI cannot create an event set.
    [[nodiscard]] std::vector<event_info> countable_events() const
    {
        listing found;
        append_presets(found);
        if(const auto component = enabled_component(k_cpu_component))
        {
            append_natives(*component, k_thread_counter, found);
        }
        for(const auto& process : process_components())
        {
            append_natives(process.index, process.how, found);
        }
        return std::move(found.events);
    }

    // The names that can each be counted alone here, in the given order. Throws
    // std::runtime_error if PAPI cannot create an event set.
    [[nodiscard]] std::vector<std::string> countable(
        const std::vector<std::string>& names) const
    {
        std::vector<std::string> result;
        std::ranges::copy_if(
            names, std::back_inserter(result),
            [this](const std::string& name) { return can_count_alone(name); });
        return result;
    }

    // The components whose events countable_events() leaves out, with the reason: PAPI
    // disabled them (perf_event also names the kernel's perf_event_paranoid level), or
    // this service does not count them (appio, or a component that is not known).
    // A component that is enabled but has nothing to count is not listed.
    [[nodiscard]] std::vector<component_status> unavailable_components() const
    {
        std::vector<component_status>   unavailable;
        std::unordered_set<std::string> seen;
        for(std::int32_t component = 0; component < Wrapper::num_components();
            ++component)
        {
            const auto* info = Wrapper::get_component_info(component);
            if(info == nullptr || !seen.insert(info->name).second)
            {
                continue;
            }
            if(auto reason = unavailable_reason(*info))
            {
                unavailable.push_back(
                    { .name = info->name, .reason = std::move(*reason) });
            }
        }
        return unavailable;
    }

    // Checks that names can be counted and describes them, in order, each with the scope
    // and value kind of its component: perf_event events (and presets) per thread, the
    // other components process-wide. Events are counted in one event set per component
    // (the per-thread ones together), so the checks apply per set. Throws
    // std::invalid_argument naming every repeated name, else every name that cannot be
    // counted here, else every event of a component that is not counted, else the first
    // set with more than k_max_events events, else the first event that does not fit in
    // its set with the events before it; std::runtime_error if PAPI fails. mode is how
    // the per-thread events will be counted (see start_attached_set); process-wide events
    // are never multiplexed.
    [[nodiscard]] std::vector<event_info> validate_set(
        const std::vector<std::string>& names,
        multiplexing                    mode = multiplexing::off) const
    {
        reject_repeated(names);
        reject_uncountable(names);
        auto       routed = route(names);
        const auto sets   = group_by_set(routed);
        for(const auto& set : sets)
        {
            reject_too_many(set);
        }
        for(const auto& set : sets)
        {
            reject_conflicting(
                set.names, set.scope == event_scope::thread ? mode : multiplexing::off);
        }
        std::vector<event_info> events;
        events.reserve(routed.size());
        for(auto& event : routed)
        {
            events.push_back(std::move(event.info));
        }
        return events;
    }

    // The event sets that count the process-wide names (all passed validate_set), one per
    // component in order of the component's first event; each lists the positions of its
    // names in names, so counts can be put back in names order. Throws std::runtime_error
    // if PAPI cannot look an event up.
    [[nodiscard]] std::vector<process_set_plan> plan_process_sets(
        const std::vector<std::string>& names) const
    {
        std::vector<process_set_plan> plans;
        std::vector<std::string>      components;
        for(std::size_t position = 0; position < names.size(); ++position)
        {
            std::int32_t code = 0;
            check(Wrapper::event_name_to_code(names[position].c_str(), &code),
                  fmt::format("PAPI_event_name_to_code({})", names[position]).c_str());
            const auto component = component_of(code);
            auto       found     = std::ranges::find(components, component);
            if(found == components.end())
            {
                components.push_back(component);
                plans.emplace_back();
                found = std::prev(components.end());
            }
            auto& plan = plans[static_cast<std::size_t>(found - components.begin())];
            plan.names.push_back(names[position]);
            plan.positions.push_back(position);
        }
        return plans;
    }

    // Starts counting names, process-wide events of one component that passed
    // validate_set, and returns the event set, which any thread can read with read().
    // PAPI's net component refreshes its counts at most once per PAPI_NET_REFRESH_LATENCY
    // microseconds (one second unless that variable is set before PAPI is initialized).
    // Throws std::runtime_error, leaving nothing allocated.
    [[nodiscard]] std::int32_t start_process_set(
        const std::vector<std::string>& names) const
    {
        return start_set(names);
    }

    // Stops and releases a set of start_process_set or start_attached_set, without its
    // counts, from any thread. Never throws (it runs on error paths); failures are
    // logged. A set PAPI_stop fails on stays open, and no more threads are attached.
    void release_set(std::int32_t event_set) const noexcept
    {
        const std::int32_t stopped = Wrapper::stop(event_set, nullptr);
        // k_enocmp: no event was ever added, so the set has no component and never ran.
        if(stopped != Wrapper::k_ok && stopped != Wrapper::k_enotrun &&
           stopped != Wrapper::k_enocmp)
        {
            m_stop_failed = true;
            LOG_ERROR("PAPI_stop failed: {}; no more threads will be attached",
                      Wrapper::strerror(stopped));
        }
        const std::int32_t cleaned   = Wrapper::cleanup_eventset(event_set);
        const std::int32_t destroyed = Wrapper::destroy_eventset(&event_set);
        if(cleaned != Wrapper::k_ok || destroyed != Wrapper::k_ok)
        {
            LOG_ERROR("PAPI event set not released: cleanup {}, destroy {}",
                      Wrapper::strerror(cleaned), Wrapper::strerror(destroyed));
        }
    }

    // Counts of a set of start_process_set (as PAPI reports them, see the value_kind of
    // each event) or of start_attached_set (since its start), as a PAPI status: PAPI_OK
    // also for an attached thread that has exited (the kernel keeps its final counts);
    // anything else means values were not read. Not async-signal-safe: the net, io and
    // coretemp components open files while reading. Never detaches.
    [[nodiscard]] std::int32_t read(std::int32_t    event_set,
                                    counter_values& values) const noexcept
    {
        return Wrapper::read(event_set, values.data());
    }

    // Starts counting names of the thread tid, from any thread, and returns the event
    // set; counts start at zero. Follows the PAPI_attach order: create the set, tie it to
    // the component of the first event, multiplex it if mode says so, PAPI_attach, add
    // the events, start. Returns nothing if the thread is gone (PAPI_attach says
    // PAPI_ESYS), with nothing allocated. Throws std::runtime_error on any other failure,
    // also leaving nothing allocated, and on every call after a failed PAPI_stop.
    [[nodiscard]] std::optional<std::int32_t> start_attached_set(
        pid_t tid, const std::vector<std::string>& names,
        multiplexing mode = multiplexing::off) const
    {
        if(m_stop_failed)
        {
            throw std::runtime_error("not attaching: an earlier PAPI_stop failed");
        }
        const std::int32_t event_set = create_set(names, mode, true);
        try
        {
            const std::int32_t attached =
                Wrapper::attach(event_set, static_cast<std::uint64_t>(tid));
            if(attached == Wrapper::k_esys)
            {
                release_set(event_set);
                return std::nullopt;
            }
            check(attached, fmt::format("PAPI_attach({})", tid).c_str());
            add_and_start(event_set, names);
        } catch(...)
        {
            release_set(event_set);
            throw;
        }
        return event_set;
    }

private:
    using event_info_t     = Wrapper::event_info_t;
    using component_info_t = Wrapper::component_info_t;

    // perf_event is the CPU counter component, counted per thread. The others are read
    // process-wide by any thread (attach == 0); what their raw value means has to be
    // known to offset it, so a component is counted only if it is listed here. appio is
    // left out (thread-local counts), and uncore cannot be counted for one thread.
    static constexpr std::string_view k_cpu_component   = "perf_event";
    static constexpr std::string_view k_appio_component = "appio";
    static constexpr std::array<std::pair<std::string_view, value_kind>, 4>
        k_known_components = { {
            { k_cpu_component, value_kind::counter },
            { "net", value_kind::counter },
            { "io", value_kind::absolute },
            { "coretemp", value_kind::gauge },
        } };

    // Where and how the events of a component are counted.
    struct placement
    {
        event_scope scope;
        value_kind  value;
    };
    static constexpr placement k_thread_counter = { event_scope::thread,
                                                    value_kind::counter };

    struct process_component
    {
        std::int32_t index;
        std::string  name;
        placement    how;
    };

    // The events of one event set: those of one component, or all per-thread ones.
    struct event_set_group
    {
        std::string              component;
        event_scope              scope;
        std::vector<std::string> names;
    };

    struct routed_event
    {
        event_info  info;
        std::string component;
    };

    struct listing
    {
        std::vector<event_info>         events;
        std::unordered_set<std::string> seen;
    };
    [[nodiscard]] static bool library_initialized() noexcept
    {
        return (Wrapper::is_initialized() & Wrapper::k_low_level_inited) != 0;
    }

    [[nodiscard]] static bool threads_initialized() noexcept
    {
        return (Wrapper::is_initialized() & Wrapper::k_thread_level_inited) != 0;
    }

    static std::uint64_t current_thread_id() noexcept
    {
        return static_cast<std::uint64_t>(Posix::current_tid());
    }

    static bool is_preset(std::int32_t code) noexcept
    {
        return (code & Wrapper::k_preset_mask) != 0;
    }

    static void check(std::int32_t status, const char* call)
    {
        if(status != Wrapper::k_ok)
        {
            throw std::runtime_error(
                fmt::format("{} failed: {}", call, Wrapper::strerror(status)));
        }
    }

    // libpfm reports modifiers (":u=0", ":period=0") as unit masks; they are syntax for
    // qualifying an event, not events.
    static bool is_modifier(std::string_view name) noexcept
    {
        const auto last_segment = name.rfind(':');
        return last_segment != std::string_view::npos &&
               name.find('=', last_segment) != std::string_view::npos;
    }

    // How a component is counted; empty if it is disabled, not known, or a known
    // process-wide one that cannot be read from another thread or has no events.
    [[nodiscard]] static std::optional<placement> counted_as(const component_info_t& info)
    {
        if(info.disabled != 0)
        {
            return std::nullopt;
        }
        for(const auto& [name, value] : k_known_components)
        {
            if(name != info.name)
            {
                continue;
            }
            if(name == k_cpu_component)
            {
                return placement{ event_scope::thread, value };
            }
            if(info.attach != 0 || info.num_native_events == 0)
            {
                return std::nullopt;
            }
            return placement{ event_scope::process, value };
        }
        return std::nullopt;
    }

    // The enabled process-wide components, each name once (the first component of a name
    // wins, as for perf_event).
    [[nodiscard]] std::vector<process_component> process_components() const
    {
        std::vector<process_component>  found;
        std::unordered_set<std::string> seen;
        for(std::int32_t component = 0; component < Wrapper::num_components();
            ++component)
        {
            const auto* info = Wrapper::get_component_info(component);
            if(info == nullptr || !seen.insert(info->name).second)
            {
                continue;
            }
            const auto counted = counted_as(*info);
            if(counted && counted->scope == event_scope::process)
            {
                found.push_back(
                    { .index = component, .name = info->name, .how = *counted });
            }
        }
        return found;
    }

    // Why countable_events() leaves a component out; empty if it is counted or has
    // nothing to count.
    [[nodiscard]] static std::optional<std::string> unavailable_reason(
        const component_info_t& info)
    {
        if(info.disabled != 0)
        {
            std::string reason   = info.disabled_reason;
            const auto  paranoid = info.name == k_cpu_component
                                       ? Wrapper::perf_event_paranoid()
                                       : std::nullopt;
            if(paranoid)
            {
                reason += fmt::format(" (perf_event_paranoid={})", *paranoid);
            }
            return reason;
        }
        if(counted_as(info))
        {
            return std::nullopt;
        }
        if(info.name == k_appio_component)
        {
            return "excluded: its counts are thread-local and cannot be read from "
                   "another thread";
        }
        if(info.num_native_events <= 0)
        {
            return std::nullopt;
        }
        return info.attach != 0 ? "not supported: not one of the components that are "
                                  "counted"
                                : "unknown value semantics";
    }

    // The first component called name, if it is enabled. Some PAPI builds register
    // perf_event twice (rocprofiler-systems passes it in --with-components although
    // configure adds it); only the first one is enumerated.
    [[nodiscard]] std::optional<std::int32_t> enabled_component(
        std::string_view name) const
    {
        for(std::int32_t component = 0; component < Wrapper::num_components();
            ++component)
        {
            const auto* info = Wrapper::get_component_info(component);
            if(info != nullptr && info->name == name)
            {
                return info->disabled != 0 ? std::nullopt : std::optional{ component };
            }
        }
        return std::nullopt;
    }

    // The component that defines an event; empty if PAPI does not tell.
    [[nodiscard]] const component_info_t* component_info_of(std::int32_t code) const
    {
        event_info_t info = {};
        if(Wrapper::get_event_info(code, &info) != Wrapper::k_ok)
        {
            return nullptr;
        }
        return Wrapper::get_component_info(info.component_index);
    }

    // Name of the component that defines an event; empty if PAPI does not tell.
    [[nodiscard]] std::string component_of(std::int32_t code) const
    {
        const auto* component = component_info_of(code);
        return component != nullptr ? std::string{ component->name } : std::string{};
    }

    // How an event is counted; empty for an event of a component that is not counted.
    // Decided by the component's name: an event may resolve to either perf_event
    // component.
    [[nodiscard]] std::optional<placement> placement_of(std::int32_t code) const
    {
        if(is_preset(code))
        {
            return k_thread_counter;  // presets are CPU counters
        }
        const auto* component = component_info_of(code);
        return component != nullptr ? counted_as(*component) : std::nullopt;
    }

    // Presets show up twice as well when perf_event is registered twice.
    void append_presets(listing& found) const
    {
        std::int32_t code = Wrapper::k_preset_mask;
        if(Wrapper::enum_event(&code, Wrapper::k_enum_first) != Wrapper::k_ok)
        {
            return;
        }
        do
        {
            consider(code, k_thread_counter, found);
        } while(Wrapper::enum_event(&code, Wrapper::k_enum_available_presets) ==
                Wrapper::k_ok);
    }

    void append_natives(std::int32_t component, placement how, listing& found) const
    {
        std::int32_t code = Wrapper::k_native_mask;
        if(Wrapper::enum_cmp_event(&code, Wrapper::k_enum_first, component) !=
           Wrapper::k_ok)
        {
            return;
        }
        do
        {
            consider(code, how, found);
            append_unit_masks(code, component, how, found);
        } while(Wrapper::enum_cmp_event(&code, Wrapper::k_enum_events, component) ==
                Wrapper::k_ok);
    }

    void append_unit_masks(std::int32_t event_code, std::int32_t component, placement how,
                           listing& found) const
    {
        std::int32_t code = event_code;
        if(Wrapper::enum_cmp_event(&code, Wrapper::k_ntv_enum_umask, component) !=
           Wrapper::k_ok)
        {
            return;
        }
        do
        {
            consider(code, how, found);
        } while(Wrapper::enum_cmp_event(&code, Wrapper::k_ntv_enum_umask, component) ==
                Wrapper::k_ok);
    }

    void consider(std::int32_t code, placement how, listing& found) const
    {
        std::array<char, Wrapper::k_max_str_len> buffer = {};
        if(Wrapper::event_code_to_name(code, buffer.data()) != Wrapper::k_ok)
        {
            return;
        }
        const std::string name = buffer.data();
        if(is_modifier(name) || !found.seen.insert(name).second || !can_count_alone(name))
        {
            return;
        }
        found.events.push_back(describe_code(code, name, how));
    }

    // Creates an empty event set of the calling thread for names, multiplexed if mode
    // says so. PAPI multiplexes a set, and attaches it, only once it is tied to a
    // component, which must be the one of its events (presets and perf:: natives can be
    // in different perf_event components). Throws std::runtime_error, leaving nothing
    // allocated.
    [[nodiscard]] std::int32_t create_set(const std::vector<std::string>& names,
                                          multiplexing                    mode,
                                          bool for_attach = false) const
    {
        std::int32_t event_set = Wrapper::k_null;
        check(Wrapper::create_eventset(&event_set), "PAPI_create_eventset");
        if(names.empty() || (!for_attach && mode == multiplexing::off))
        {
            return event_set;
        }
        try
        {
            assign_component_of_first(event_set, names);
            if(mode == multiplexing::on)
            {
                check(Wrapper::set_multiplex(event_set), "PAPI_set_multiplex");
            }
        } catch(...)
        {
            release_set(event_set);
            throw;
        }
        return event_set;
    }

    // Ties event_set to the component of names.front(), looked up by its index: with two
    // perf_event components, component 0 is not always the one of the events.
    void assign_component_of_first(std::int32_t                    event_set,
                                   const std::vector<std::string>& names) const
    {
        std::int32_t code = 0;
        event_info_t info = {};
        check(Wrapper::event_name_to_code(names.front().c_str(), &code),
              "PAPI_event_name_to_code");
        check(Wrapper::get_event_info(code, &info), "PAPI_get_event_info");
        check(Wrapper::assign_eventset_component(event_set, info.component_index),
              "PAPI_assign_eventset_component");
    }

    // Like create_set, but the set is always tied to the component of the first event,
    // which PAPI_attach needs before events are added. Throws std::runtime_error,
    // leaving nothing allocated.
    [[nodiscard]] std::int32_t create_assigned_set(const std::vector<std::string>& names,
                                                   multiplexing mode) const
    {
        std::int32_t event_set = Wrapper::k_null;
        check(Wrapper::create_eventset(&event_set), "PAPI_create_eventset");
        if(names.empty())
        {
            return event_set;
        }
        try
        {
            assign_component_of_first(event_set, names);
            if(mode == multiplexing::on)
            {
                check(Wrapper::set_multiplex(event_set), "PAPI_set_multiplex");
            }
        } catch(...)
        {
            release_set(event_set);
            throw;
        }
        return event_set;
    }

    void add_and_start(std::int32_t                    event_set,
                       const std::vector<std::string>& names) const
    {
        for(const auto& name : names)
        {
            check(Wrapper::add_named_event(event_set, name.c_str()),
                  fmt::format("PAPI_add_named_event({})", name).c_str());
        }
        check(Wrapper::start(event_set), "PAPI_start");
    }

    // Creates an event set of the calling thread with names and starts it. Throws
    // std::runtime_error, leaving nothing allocated.
    [[nodiscard]] std::int32_t start_set(const std::vector<std::string>& names) const
    {
        const std::int32_t event_set = create_set(names, multiplexing::off);
        try
        {
            add_and_start(event_set, names);
        } catch(...)
        {
            release_set(event_set);
            throw;
        }
        return event_set;
    }

    // Adding to an event set is the test the service relies on; PAPI_query_named_event
    // is not: it answers "does not exist", then PAPI_OK, for an event that never adds.
    [[nodiscard]] bool can_count_alone(const std::string& name) const
    {
        std::int32_t event_set = Wrapper::k_null;
        check(Wrapper::create_eventset(&event_set), "PAPI_create_eventset");
        const bool added =
            Wrapper::add_named_event(event_set, name.c_str()) == Wrapper::k_ok;
        release_set(event_set);
        return added;
    }

    static void reject_repeated(const std::vector<std::string>& names)
    {
        std::unordered_set<std::string> seen;
        std::unordered_set<std::string> reported;
        std::vector<std::string>        repeated;
        for(const auto& name : names)
        {
            if(!seen.insert(name).second && reported.insert(name).second)
            {
                repeated.push_back(name);
            }
        }
        if(!repeated.empty())
        {
            throw std::invalid_argument(fmt::format("events listed more than once: {}",
                                                    fmt::join(repeated, ", ")));
        }
    }

    void reject_uncountable(const std::vector<std::string>& names) const
    {
        std::vector<std::string> uncountable;
        for(const auto& name : names)
        {
            if(!can_count_alone(name))
            {
                uncountable.push_back(name);
            }
        }
        if(!uncountable.empty())
        {
            throw std::invalid_argument(fmt::format(
                "events that cannot be counted here: {}", fmt::join(uncountable, ", ")));
        }
    }

    // names all passed reject_uncountable. Describes each with its placement and the
    // component whose event set counts it; throws naming every event that belongs to a
    // component that is not counted.
    [[nodiscard]] std::vector<routed_event> route(
        const std::vector<std::string>& names) const
    {
        std::vector<routed_event> events;
        std::vector<std::string>  rejected;
        events.reserve(names.size());
        for(const auto& name : names)
        {
            std::int32_t code = 0;
            check(Wrapper::event_name_to_code(name.c_str(), &code),
                  fmt::format("PAPI_event_name_to_code({})", name).c_str());
            if(const auto how = placement_of(code))
            {
                events.push_back({ .info      = describe_code(code, name, *how),
                                   .component = how->scope == event_scope::thread
                                                    ? std::string{ k_cpu_component }
                                                    : component_of(code) });
            }
            else
            {
                rejected.push_back(fmt::format("{} ({})", name, component_of(code)));
            }
        }
        if(!rejected.empty())
        {
            throw std::invalid_argument(
                fmt::format("events of a component that cannot be counted here: {}",
                            fmt::join(rejected, ", ")));
        }
        return events;
    }

    // The event sets the events are counted in, in order of their first event.
    static std::vector<event_set_group> group_by_set(
        const std::vector<routed_event>& events)
    {
        std::vector<event_set_group> sets;
        for(const auto& event : events)
        {
            auto found =
                std::ranges::find(sets, event.component, &event_set_group::component);
            if(found == sets.end())
            {
                sets.push_back({ .component = event.component,
                                 .scope     = event.info.scope,
                                 .names     = {} });
                found = std::prev(sets.end());
            }
            found->names.push_back(event.info.name);
        }
        return sets;
    }

    // A set holds at most k_max_events events, the size of counter_values.
    static void reject_too_many(const event_set_group& set)
    {
        if(set.names.size() > k_max_events)
        {
            throw std::invalid_argument(fmt::format(
                "{} events of {} do not fit in one event set of at most {}: {}",
                set.names.size(), set.component, k_max_events,
                fmt::join(set.names, ", ")));
        }
    }

    // Only the first event that does not fit is named: which combinations conflict
    // grows combinatorially with the number of events.
    void reject_conflicting(const std::vector<std::string>& names,
                            multiplexing                    mode) const
    {
        if(names.empty())
        {
            return;
        }
        const std::int32_t event_set = create_set(names, mode);
        for(std::size_t index = 0; index < names.size(); ++index)
        {
            const std::int32_t added =
                Wrapper::add_named_event(event_set, names[index].c_str());
            if(added != Wrapper::k_ok)
            {
                release_set(event_set);
                throw std::invalid_argument(fmt::format(
                    "event '{}' cannot be counted together with {}: {}", names[index],
                    fmt::join(std::span{ names }.first(index), ", "),
                    Wrapper::strerror(added)));
            }
        }
        release_set(event_set);
    }

    // name is the string the user passes; PAPI's own symbol may be spelled differently.
    [[nodiscard]] event_info describe_code(std::int32_t code, const std::string& name,
                                           placement how) const
    {
        event_info_t info = {};
        if(Wrapper::get_event_info(code, &info) != Wrapper::k_ok)
        {
            return { .name        = name,
                     .title       = name,
                     .description = {},
                     .scope       = how.scope,
                     .value       = how.value };
        }
        const std::string short_description = info.short_descr;
        return { .name        = name,
                 .title       = short_description.empty() ? name : short_description,
                 .description = info.long_descr,
                 .scope       = how.scope,
                 .value       = how.value };
    }

    bool m_owns_library = false;
    bool m_abandoned    = false;
    // Set by release_set(), which is const; calls are serialized by the caller.
    mutable bool m_stop_failed = false;
};
}  // namespace rocprofsys::backends::papi
