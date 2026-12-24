// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Scripted stand-in for @c wrapper: the tests describe the presets, components,
// countable events and init state through @c get_state(), and inspect the calls
// afterwards. It includes no PAPI header, so the tests build without PAPI installed.

#include "policies/papi_wrapper_policy.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace rocprofsys::backends::papi::testing
{
// The fake's error statuses; the values only have to differ from fake_wrapper::k_ok.
inline constexpr int k_no_event     = -7;   // unknown, or it cannot be added
inline constexpr int k_conflict     = -8;   // no counter left for the event
inline constexpr int k_invalid      = -1;   // event of another component than the set's
inline constexpr int k_not_running  = -9;   // stop of a set that was not started
inline constexpr int k_no_component = -17;  // multiplexing a set tied to no component
inline constexpr int k_system_error = -3;   // for tests to script a failing call

struct fake_event
{
    std::string              name;
    std::string              short_descr;
    std::string              long_descr;
    std::vector<std::string> umasks;  // appended as "<name>:<umask>"
};

struct fake_component
{
    std::string             name;
    bool                    disabled = false;
    std::vector<fake_event> natives;
    std::string             disabled_reason;        // reported by PAPI if disabled
    int                     disabled_code = 0;      // PAPI's error code if disabled
    bool                    attach        = false;  // supports PAPI_attach
};

struct fake_papi_state
{
    static constexpr std::size_t k_unlimited = 1024;

    bool library_initialized   = false;
    bool threads_initialized   = false;
    bool library_init_succeeds = true;
    int  thread_init_result    = 0;
    int  read_result           = 0;
    // Added to every value a read or stop of a live target reports, so a test can make
    // the counts grow between reads.
    long long value_bias = 0;

    std::optional<int> paranoid;  // what perf_event_paranoid() reads; empty = unreadable

    std::vector<fake_event>     presets;
    std::vector<fake_component> components;
    std::set<std::string>       uncountable;  // known names add_named_event rejects
    std::size_t                 counters = k_unlimited;  // more events -> k_conflict

    // Every wrapper call in order, e.g. "attach(1234)", so tests assert the exact order.
    std::vector<std::string> calls;

    // Tids that PAPI_attach rejects with this status (default: ok).
    std::map<unsigned long, int> attach_results;
    // Tids of threads that have exited: their attached sets keep answering with the final
    // counts (the kernel keeps them), whatever read_result says.
    std::set<unsigned long>      exited_targets;
    std::map<int, unsigned long> attached;  // live sets and the tid they count

    int shutdown_calls = 0;

    // Event sets created and destroyed: equal once everything is torn down.
    int event_sets_created   = 0;
    int event_sets_destroyed = 0;

    // Violations of PAPI's rules that crash or corrupt the real library, recorded
    // instead of crashing; a test asserts they are all empty/false.
    // A set was read or stopped after the thread that created it unregistered from PAPI
    // (PAPI_read uses its creator's context).
    int owner_unregistered_then_read = 0;
    // A set was destroyed or left alive across PAPI_shutdown.
    int shutdown_with_live_sets = 0;
    // The event-set table (PAPI grows it with realloc) grew while another call ran: a
    // reader could have looked up a set in freed memory.
    int table_grown_during_call = 0;

    // Set when two wrapper calls ran at the same time (the backend's user must
    // serialise them).
    std::atomic<int>  calls_in_progress{ 0 };
    std::atomic<bool> calls_overlapped{ false };

    int library_init_calls         = 0;
    int thread_init_calls          = 0;
    unsigned long (*id_function)() = nullptr;  // handed to thread_init
    int register_thread_calls      = 0;
    int unregister_thread_calls    = 0;

    std::map<int, std::vector<std::string>> event_sets;  // live sets and their events
    std::map<int, std::thread::id>          creators;    // thread that created each set
    std::set<int>                           orphaned;  // sets whose creator unregistered
    std::size_t                             table_capacity = 0;  // grows by doubling
    std::map<int, int>                      assigned;     // component of each live set
    std::set<int>                           multiplexed;  // live sets, no counter limit
    std::set<int>                           running;
    int                                     next_event_set      = 1;
    std::size_t                             max_live_event_sets = 0;

    // Backing text of the const char* fields handed out in event_info_t and
    // component_info_t; a deque never moves its elements.
    std::deque<std::string> text_pool;
};

/// @brief The one state every test drives; @c reset_state() makes it pristine.
inline fake_papi_state&
get_state()
{
    static fake_papi_state s_state;
    return s_state;
}

inline void
reset_state()
{
    std::destroy_at(&get_state());
    std::construct_at(&get_state());
}

// Marks one wrapper call as running for its lifetime.
class call_guard
{
public:
    call_guard() noexcept
    {
        if(get_state().calls_in_progress.fetch_add(1) != 0)
        {
            get_state().calls_overlapped = true;
        }
        std::this_thread::yield();
    }
    call_guard(const call_guard&)            = delete;
    call_guard& operator=(const call_guard&) = delete;
    call_guard(call_guard&& other) noexcept
    : m_active{ std::exchange(other.m_active, false) }
    {}
    call_guard& operator=(call_guard&&) = delete;
    ~call_guard()
    {
        if(m_active)
        {
            --get_state().calls_in_progress;
        }
    }

private:
    bool m_active = true;
};

// Field names mirror PAPI_event_info_t / PAPI_component_info_t so backend<> compiles
// against them unchanged.
struct fake_wrapper
{
    struct event_info_t
    {
        const char* short_descr     = "";
        const char* long_descr      = "";
        int         component_index = 0;
    };
    struct component_info_t
    {
        const char* name              = "";
        int         disabled          = 0;
        const char* disabled_reason   = "";
        int         attach            = 0;
        int         num_native_events = 0;
    };
    using thread_id_fn_t = unsigned long (*)();

    static constexpr int k_ok                     = 0;
    static constexpr int k_null                   = -1;
    static constexpr int k_ver_current            = 1;
    static constexpr int k_esys                   = k_system_error;
    static constexpr int k_enum_first             = 1;
    static constexpr int k_enum_events            = 0;
    static constexpr int k_enum_available_presets = 3;
    static constexpr int k_ntv_enum_umask         = 4;
    static constexpr int k_preset_mask            = static_cast<int>(0x80000000U);
    static constexpr int k_native_mask            = 0x40000000;
    static constexpr int k_max_str_len            = 128;
    static constexpr int k_low_level_inited       = 1;
    static constexpr int k_thread_level_inited    = 4;

    // Value the fake reports for the event at index of a read or stop.
    static constexpr long long value_of(std::size_t index)
    {
        return k_value_step * static_cast<long long>(index + 1);
    }

    // Value the fake reports for the event at index of a set whose target has exited.
    static constexpr long long final_value_of(std::size_t index)
    {
        return k_final_offset + value_of(index);
    }

    static int is_initialized() noexcept
    {
        const auto call = log("is_initialized");
        return (get_state().library_initialized ? k_low_level_inited : 0) |
               (get_state().threads_initialized ? k_thread_level_inited : 0);
    }
    static int library_init(int version) noexcept
    {
        const auto call = log("library_init");
        ++get_state().library_init_calls;
        get_state().library_initialized = get_state().library_init_succeeds;
        return get_state().library_init_succeeds ? version : k_system_error;
    }
    static int thread_init(thread_id_fn_t id_function) noexcept
    {
        const auto call = log("thread_init");
        ++get_state().thread_init_calls;
        get_state().id_function         = id_function;
        get_state().threads_initialized = get_state().thread_init_result == k_ok;
        return get_state().thread_init_result;
    }
    static int register_thread() noexcept
    {
        const auto call = log("register_thread");
        ++get_state().register_thread_calls;
        return k_ok;
    }
    static int unregister_thread() noexcept
    {
        const auto call = log("unregister_thread");
        ++get_state().unregister_thread_calls;
        for(const auto& [event_set, creator] : get_state().creators)
        {
            if(creator == std::this_thread::get_id())
            {
                get_state().orphaned.insert(event_set);
            }
        }
        return k_ok;
    }

    static int num_components() noexcept
    {
        const auto call = log("num_components");
        return component_count();
    }
    // Points into storage that lives as long as the state: the info objects are
    // refreshed on every call, never reallocated while the component count is unchanged.
    static const component_info_t* get_component_info(int component) noexcept
    {
        const auto call = log("get_component_info(" + std::to_string(component) + ")");
        if(component < 0 || component >= component_count())
        {
            return nullptr;
        }
        const auto& source =
            get_state().components.at(static_cast<std::size_t>(component));
        auto& info = component_infos().at(static_cast<std::size_t>(component));
        info       = { .name              = intern(source.name),
                       .disabled          = source.disabled ? disabled_status(source) : k_ok,
                       .disabled_reason   = intern(source.disabled_reason),
                       .attach            = source.attach ? 1 : 0,
                       .num_native_events = static_cast<int>(source.natives.size()) };
        return &info;
    }
    static std::optional<int> perf_event_paranoid()
    {
        const auto call = log("perf_event_paranoid");
        return get_state().paranoid;
    }
    static int enum_event(int* code, int modifier) noexcept
    {
        const auto call  = log("enum_event");
        const auto count = static_cast<int>(get_state().presets.size());
        const int  next  = (modifier == k_enum_first) ? 0 : (*code & k_index_mask) + 1;
        if(next >= count)
        {
            return k_no_event;
        }
        *code = k_preset_mask | next;
        return k_ok;
    }
    static int enum_cmp_event(int* code, int modifier, int component) noexcept
    {
        const auto  call = log("enum_cmp_event(" + std::to_string(component) + ")");
        const auto& natives =
            get_state().components.at(static_cast<std::size_t>(component)).natives;
        if(modifier == k_enum_first)
        {
            if(natives.empty())
            {
                return k_no_event;
            }
            *code = native_code(component, 0, 0);
            return k_ok;
        }
        const auto [event, umask] = decode_native(*code);
        if(modifier == k_ntv_enum_umask)
        {
            if(umask >= natives.at(event).umasks.size())
            {
                return k_no_event;
            }
            *code = native_code(component, event, umask + 1);
            return k_ok;
        }
        if(event + 1 >= natives.size())
        {
            return k_no_event;
        }
        *code = native_code(component, event + 1, 0);
        return k_ok;
    }
    static int event_code_to_name(int code, char* name) noexcept
    {
        const auto call  = log("event_code_to_name");
        const auto found = find(code);
        if(!found)
        {
            return k_no_event;
        }
        const auto length = std::min<std::size_t>(found->name.size(), k_max_str_len - 1);
        std::copy_n(found->name.begin(), length, name);
        name[length] = '\0';
        return k_ok;
    }
    static int event_name_to_code(const char* name, int* code) noexcept
    {
        const auto call = log(std::string{ "event_name_to_code(" } + name + ")");
        return lookup_code(name, code);
    }
    static int get_event_info(int code, event_info_t* info) noexcept
    {
        const auto call  = log("get_event_info");
        const auto found = find(code);
        if(!found)
        {
            return k_no_event;
        }
        *info = { .short_descr     = intern(found->short_descr),
                  .long_descr      = intern(found->long_descr),
                  .component_index = component_of(code) };
        return k_ok;
    }

    static int create_eventset(int* event_set) noexcept
    {
        const auto call                    = log("create_eventset");
        *event_set                         = get_state().next_event_set++;
        get_state().event_sets[*event_set] = {};
        get_state().creators[*event_set]   = std::this_thread::get_id();
        ++get_state().event_sets_created;
        grow_table();
        get_state().max_live_event_sets =
            std::max(get_state().max_live_event_sets, get_state().event_sets.size());
        return k_ok;
    }
    static int assign_eventset_component(int event_set, int component) noexcept
    {
        const auto call =
            log("assign_eventset_component(" + std::to_string(component) + ")");
        get_state().assigned[event_set] = component;
        return k_ok;
    }
    static int set_multiplex(int event_set) noexcept
    {
        const auto call = log("set_multiplex");
        if(!get_state().assigned.contains(event_set))
        {
            return k_no_component;  // as PAPI: the set must be tied to a component first
        }
        get_state().multiplexed.insert(event_set);
        return k_ok;
    }
    static int attach(int event_set, unsigned long tid) noexcept
    {
        const auto call     = log("attach(" + std::to_string(tid) + ")");
        const auto scripted = get_state().attach_results.find(tid);
        if(scripted != get_state().attach_results.end() && scripted->second != k_ok)
        {
            return scripted->second;
        }
        get_state().attached[event_set] = tid;
        return k_ok;
    }
    static int add_named_event(int event_set, const char* name) noexcept
    {
        const auto call = log(std::string{ "add_named_event(" } + name + ")");
        int        code = 0;
        if(lookup_code(name, &code) != k_ok || get_state().uncountable.contains(name))
        {
            return k_no_event;
        }
        // as PAPI: a set not tied to a component yet is tied to the one of its first
        // event
        const auto owner =
            get_state().assigned.try_emplace(event_set, component_of(code));
        if(owner.first->second != component_of(code))
        {
            return k_invalid;  // an event set counts one component
        }
        auto& events = get_state().event_sets.at(event_set);
        if(events.size() >= get_state().counters &&
           !get_state().multiplexed.contains(event_set))
        {
            return k_conflict;
        }
        events.emplace_back(name);
        return k_ok;
    }
    static int cleanup_eventset(int event_set) noexcept
    {
        const auto call = log("cleanup_eventset");
        get_state().event_sets.at(event_set).clear();
        return k_ok;
    }
    static int destroy_eventset(int* event_set) noexcept
    {
        const auto call = log("destroy_eventset");
        get_state().event_sets.erase(*event_set);
        get_state().creators.erase(*event_set);
        get_state().orphaned.erase(*event_set);
        ++get_state().event_sets_destroyed;
        get_state().assigned.erase(*event_set);
        get_state().multiplexed.erase(*event_set);
        get_state().attached.erase(*event_set);
        *event_set = k_null;
        return k_ok;
    }
    static int start(int event_set) noexcept
    {
        const auto call = log("start");
        get_state().running.insert(event_set);
        return k_ok;
    }
    static int read(int event_set, long long* values) noexcept
    {
        const auto call = log("read");
        note_use(event_set);
        if(is_exited_target(event_set))
        {
            fill_final_values(event_set, values);
            return k_ok;
        }
        if(get_state().read_result != k_ok)
        {
            return get_state().read_result;
        }
        fill_values(event_set, values);
        return k_ok;
    }
    static int stop(int event_set, long long* values) noexcept
    {
        const auto call = log("stop");
        note_use(event_set);
        if(get_state().running.erase(event_set) == 0)
        {
            return k_not_running;
        }
        if(values == nullptr)
        {
            return k_ok;
        }
        if(is_exited_target(event_set))
        {
            fill_final_values(event_set, values);
        }
        else
        {
            fill_values(event_set, values);
        }
        return k_ok;
    }
    static void shutdown() noexcept
    {
        const auto call = log("shutdown");
        ++get_state().shutdown_calls;
        if(!get_state().event_sets.empty())
        {
            ++get_state().shutdown_with_live_sets;
        }
    }

    static const char* strerror(int code) noexcept
    {
        const auto call = log("strerror");
        switch(code)
        {
            case k_no_event: return "Event does not exist";
            case k_conflict: return "Event exists, but cannot be counted";
            case k_invalid: return "Invalid argument";
            default: return "fake error";
        }
    }

private:
    static constexpr long long k_final_offset    = 5000;
    static constexpr int       k_index_mask      = 0xFF;
    static constexpr int       k_umask_shift     = 0;
    static constexpr int       k_event_shift     = 8;
    static constexpr int       k_component_shift = 20;
    static constexpr long long k_value_step      = 100;

    struct decoded
    {
        std::size_t event;
        std::size_t umask;  // 0 = the event itself, k = its k-th umask
    };

    // Notes the call and, until the returned guard dies, that a call is running; a
    // second call starting meanwhile is recorded as an overlap. The yield widens the
    // window so unserialised callers are caught reliably.
    [[nodiscard]] static call_guard log(std::string call)
    {
        call_guard guard;
        get_state().calls.push_back(std::move(call));
        return guard;
    }

    static const char* intern(const std::string& text)
    {
        return get_state().text_pool.emplace_back(text).c_str();
    }

    static std::vector<component_info_t>& component_infos()
    {
        static std::vector<component_info_t> s_infos;
        s_infos.resize(get_state().components.size());
        return s_infos;
    }

    // PAPI reports a disabled component with a nonzero code; the fake scripts it.
    static int disabled_status(const fake_component& component)
    {
        return component.disabled_code != 0 ? component.disabled_code : k_invalid;
    }

    // PAPI's table of event sets grows by realloc; a call running in another thread
    // meanwhile would see freed memory.
    static void grow_table()
    {
        if(get_state().event_sets.size() <= get_state().table_capacity)
        {
            return;
        }
        get_state().table_capacity =
            std::max<std::size_t>(1, 2 * get_state().table_capacity);
        if(get_state().calls_in_progress.load() > 1)
        {
            ++get_state().table_grown_during_call;
        }
    }

    // A read or stop of a set whose creator has unregistered crashes the real PAPI.
    static void note_use(int event_set)
    {
        if(get_state().orphaned.contains(event_set))
        {
            ++get_state().owner_unregistered_then_read;
        }
    }

    static int component_count() noexcept
    {
        return static_cast<int>(get_state().components.size());
    }

    static bool is_exited_target(int event_set)
    {
        const auto target = get_state().attached.find(event_set);
        return target != get_state().attached.end() &&
               get_state().exited_targets.contains(target->second);
    }

    static void fill_final_values(int event_set, long long* values)
    {
        const auto count = get_state().event_sets.at(event_set).size();
        for(std::size_t index = 0; index < count; ++index)
        {
            values[index] = final_value_of(index);
        }
    }

    static void fill_values(int event_set, long long* values)
    {
        const auto count = get_state().event_sets.at(event_set).size();
        for(std::size_t index = 0; index < count; ++index)
        {
            values[index] = value_of(index) + get_state().value_bias;
        }
    }

    static int lookup_code(const char* name, int* code) noexcept
    {
        for(const auto& [candidate, event] : all_events())
        {
            if(event.name == name)
            {
                *code = candidate;
                return k_ok;
            }
        }
        return k_no_event;
    }

    static int native_code(int component, std::size_t event, std::size_t umask)
    {
        return k_native_mask | (component << k_component_shift) |
               (static_cast<int>(event) << k_event_shift) |
               (static_cast<int>(umask) << k_umask_shift);
    }

    // Presets belong to component 0, as in PAPI (the CPU component comes first).
    static int component_of(int code)
    {
        return (code & k_preset_mask) != 0 ? 0
                                           : (code >> k_component_shift) & k_index_mask;
    }

    static int component_of(const std::string& name)
    {
        int code = 0;
        static_cast<void>(lookup_code(name.c_str(), &code));
        return component_of(code);
    }

    static decoded decode_native(int code)
    {
        return { .event =
                     static_cast<std::size_t>((code >> k_event_shift) & k_index_mask),
                 .umask =
                     static_cast<std::size_t>((code >> k_umask_shift) & k_index_mask) };
    }

    // Every event the fake knows, with umasks spelled out, keyed by code.
    static std::vector<std::pair<int, fake_event>> all_events()
    {
        std::vector<std::pair<int, fake_event>> events;
        events.reserve(get_state().presets.size());
        for(std::size_t index = 0; index < get_state().presets.size(); ++index)
        {
            events.emplace_back(k_preset_mask | static_cast<int>(index),
                                get_state().presets.at(index));
        }
        for(std::size_t cid = 0; cid < get_state().components.size(); ++cid)
        {
            append_natives(static_cast<int>(cid), events);
        }
        return events;
    }

    static void append_natives(int                                      component,
                               std::vector<std::pair<int, fake_event>>& events)
    {
        const auto& natives =
            get_state().components.at(static_cast<std::size_t>(component)).natives;
        for(std::size_t index = 0; index < natives.size(); ++index)
        {
            const auto& event = natives.at(index);
            events.emplace_back(native_code(component, index, 0), event);
            for(std::size_t umask = 0; umask < event.umasks.size(); ++umask)
            {
                events.emplace_back(
                    native_code(component, index, umask + 1),
                    fake_event{ .name        = event.name + ":" + event.umasks.at(umask),
                                .short_descr = {},
                                .long_descr  = event.long_descr,
                                .umasks      = {} });
            }
        }
    }

    static std::optional<fake_event> find(int code)
    {
        for(auto& [candidate, event] : all_events())
        {
            if(candidate == code)
            {
                return std::move(event);
            }
        }
        return std::nullopt;
    }
};

static_assert(policies::papi_wrapper_policy<fake_wrapper>);
}  // namespace rocprofsys::backends::papi::testing
