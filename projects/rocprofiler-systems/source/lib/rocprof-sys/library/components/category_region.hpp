// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/clocks.hpp"
#include "common/defines.h"
#include "common/static_object.hpp"
#include "core/common_types.hpp"
#include "core/config.hpp"
#include "core/demangler.hpp"
#include "core/state.hpp"
#include "core/timemory.hpp"
#include "core/trace_cache/cache_manager.hpp"
#include "core/trace_cache/metadata_registry.hpp"
#include "core/trace_cache/sample_type.hpp"
#include "library/causal/data.hpp"
#include "library/runtime.hpp"
#include "library/thread_info.hpp"
#include "library/tracing.hpp"
#include <cstdint>

#include <algorithm>
#include <charconv>
#include <concepts>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <sys/syscall.h>
#include <system_error>
#include <timemory/components/base.hpp>
#include <timemory/components/gotcha/backends.hpp>
#include <timemory/hash/types.hpp>
#include <timemory/mpl/concepts.hpp>
#include <timemory/mpl/quirks.hpp>
#include <timemory/mpl/types.hpp>
#include <timemory/process/process.hpp>
#include <timemory/utility/type_list.hpp>
#include <timemory/utility/types.hpp>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "logger/debug.hpp"

#include <fmt/ostream.h>
#include <fmt/ranges.h>

#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace rocprofsys::utility
{

struct entry_key
{
    std::string name;
    std::string category;

    friend bool operator<(const entry_key& lhs, const entry_key& rhs)
    {
        if(lhs.name != rhs.name)
        {
            return lhs.name < rhs.name;
        }

        return lhs.category < rhs.category;
    }
};

using timestamp_t = std::uint64_t;

struct pending_cache_entry
{
    timestamp_t start_ts = 0;
    std::string args;
};

// A type qualifies as a trace-cache argument "name" slot when it is string-like
template <typename Tp>
concept trace_cache_arg_name = std::convertible_to<std::decay_t<Tp>, std::string_view>;

// The trace-cache record layout
using rocprofsys::fields_per_record;

// To reach the start of the last record we step back over the trailing delimiter plus
// that record's fields_per_record fields. Fewer than this many delimiters means there is
// a single record starting at offset 0.
inline constexpr std::size_t delims_to_last_record = fields_per_record + 1;

// Each renumbered idx field can grow by a few digits
inline constexpr std::size_t renumber_growth_slack = 16;

struct timeline_clock_source
{
    [[nodiscard]] timestamp_t now() const { return clocks::timeline::now_ns(); }
};

struct trace_cache_region_sink
{
    void store_region(std::uint64_t thread_id, const char* name, std::uint64_t start_ts,
                      std::uint64_t end_ts, const char* category,
                      const char* args_str) const
    {
        constexpr size_t      NO_CORRELATION_ID = 0;
        constexpr const char* CALLSTACK         = "{}";
        rocprofsys::trace_cache::get_buffer_storage().store(
            rocprofsys::trace_cache::region_sample{ thread_id, name, NO_CORRELATION_ID,
                                                    NO_CORRELATION_ID, start_ts, end_ts,
                                                    CALLSTACK, args_str, category });
    }
};

struct thread_metadata_source
{
    // Reads the current thread's system_value and registers its metadata
    std::uint64_t resolve_current_thread() const
    {
        const auto& extended_info = rocprofsys::thread_info::get();
        if(extended_info.has_value() && extended_info->index_data.has_value())
        {
            const auto thread_id =
                static_cast<std::uint64_t>(extended_info->index_data->system_value);
            register_thread(thread_id);
            return thread_id;
        }

        // Threads past the thread limit have no thread_info. Tid 0 would make Perfetto
        // report a track conflicting with the process track, so use the OS thread id
        const auto thread_id = current_system_tid();
        register_thread(thread_id);
        return thread_id;
    }

    // The calling thread's OS thread id. Needs no thread_info, so it is safe to call
    // from a thread-local destructor
    [[nodiscard]] std::uint64_t current_system_tid() const
    {
        return static_cast<std::uint64_t>(syscall(SYS_gettid));
    }

    // Registers the metadata of the thread with the given OS thread id
    void register_thread(std::uint64_t thread_id) const
    {
        constexpr size_t k_unknown_time = 0;
        rocprofsys::trace_cache::get_metadata_registry().ensure_thread(
            thread_id, [thread_id] {
                return rocprofsys::trace_cache::info::thread{ .parent_process_id =
                                                                  getppid(),
                                                              .process_id = getpid(),
                                                              .thread_id  = thread_id,
                                                              .start   = k_unknown_time,
                                                              .end     = k_unknown_time,
                                                              .extdata = "{}" };
            });
    }
};

struct real_region_policy
{
    using clock_type           = timeline_clock_source;
    using region_sink_type     = trace_cache_region_sink;
    using thread_metadata_type = thread_metadata_source;
};

// Category-independent trace-cache helpers
template <typename Policy = real_region_policy>
struct category_region
{
    // Frames a thread still had open when it exited. They are handed to the registry so
    // the finalization flush can still emit them. The owner's OS thread id and the
    // hand-off time are recorded while the owner is alive, because a std::thread::id can
    // be reused by a later thread
    struct orphaned_entries
    {
        std::uint64_t                                         system_tid = 0;
        timestamp_t                                           handoff_ts = 0;
        std::map<entry_key, std::vector<pending_cache_entry>> entries;
    };

    // Global directory of every thread's category_region instance, so finalization can
    // drain threads other than the caller. Never destroyed so the thread-local handles
    // that deregister at process exit can never touch a freed registry
    struct registry_t
    {
        std::vector<category_region*> instances = {};
        std::vector<orphaned_entries> orphaned  = {};
        std::mutex                    mutex;

        static registry_t& instance()
        {
            // registry_t is used as the context type so that every translation unit
            // including this header shares a single registry
            static auto*& registry =
                common::static_object<registry_t, registry_t>::construct(
                    common::do_not_destroy{});
            return *registry;
        }
    };

    // Registers the owning thread's instance on first use and removes it on thread exit
    struct registry_handle_t
    {
        explicit registry_handle_t(category_region* owner)
        : self{ owner }
        {
            auto&                       registry = registry_t::instance();
            std::lock_guard<std::mutex> lock{ registry.mutex };
            registry.instances.push_back(self);
        }

        ~registry_handle_t()
        {
            auto&                       registry = registry_t::instance();
            std::lock_guard<std::mutex> lock{ registry.mutex };
            // A thread's thread-local destructors can run before the process-wide
            // finalization, for example when main() ends with a tail call and is
            // finalized from a thread-local destructor. Once this thread leaves the
            // registry the flush can no longer see its open frames, such as the
            // program-entry frame of main(), so hand them over first
            if(auto orphan = self->take_pending_entries(); !orphan.entries.empty())
            {
                registry.orphaned.push_back(std::move(orphan));
            }
            std::erase(registry.instances, self);
        }

        registry_handle_t(const registry_handle_t&)            = delete;
        registry_handle_t& operator=(const registry_handle_t&) = delete;

        category_region* self = nullptr;
    };

    static category_region& instance()
    {
        thread_local category_region inst;
        // Registers this thread's instance so a cross-thread finalization flush can reach
        // it, and removes it again when the thread exits
        thread_local registry_handle_t handle{ &inst };
        return inst;
    }

    template <typename Tp>
    static std::string get_serialized_arg_type()
    {
        using value_type = std::decay_t<Tp>;
        if constexpr(std::is_convertible<value_type, std::string_view>::value)
        {
            return "string";
        }
        else
        {
            return rocprofsys::utility::demangle<value_type>();
        }
    }

    template <typename Tp>
    static std::string get_serialized_arg_value(Tp&& value)
    {
        using value_type = std::decay_t<Tp>;
        if constexpr(fmt::is_formattable<value_type>::value)
        {
            return fmt::format("{}", std::forward<Tp>(value));
        }
        else
        {
            // fmt rejects "{}" for arbitrary non-void pointer types
            return fmt::format("{}", fmt::streamed(std::forward<Tp>(value)));
        }
    }

    // Append one trace-cache record "idx;;type;;name;;value;;" to args_str
    template <typename KeyT, typename ValueT>
    static void append_serialized_arg(std::string& args_str, std::uint32_t idx,
                                      KeyT&& key, ValueT&& value)
    {
        args_str += rocprofsys::get_args_string({ rocprofsys::argument_info{
            .arg_number = idx,
            .arg_type   = get_serialized_arg_type<ValueT>(),
            .arg_name   = std::string{ std::string_view{ std::forward<KeyT>(key) } },
            .arg_value  = get_serialized_arg_value(std::forward<ValueT>(value)) } });
    }

    // Args passed to start()/stop() qualify as cacheable ("arg-name", value) pairs only
    // when they are non-empty, grouped two-by-two, and every "name" slot is string-like
    template <typename... Args>
    static constexpr bool has_trace_cache_arg_pairs_v =
        []<size_t... Idx>(std::index_sequence<Idx...>) {
            using tuple_t = std::tuple<Args...>;
            if constexpr(sizeof...(Idx) == 0 || sizeof...(Idx) % 2 != 0)
            {
                return false;
            }
            else
            {
                return ((Idx % 2 != 0 ||
                         trace_cache_arg_name<std::tuple_element_t<Idx, tuple_t>>) &&
                        ...);
            }
        }(std::make_index_sequence<sizeof...(Args)>{});

    template <typename TupleT>
    static void append_serialized_args(std::string& args_str, TupleT&& args)
    {
        constexpr auto N = std::tuple_size_v<std::remove_reference_t<TupleT>>;
        [&]<size_t... Idx>(std::index_sequence<Idx...>) {
            (append_serialized_arg(args_str, Idx, std::get<Idx * 2>(args),
                                   std::get<Idx * 2 + 1>(args)),
             ...);
        }(std::make_index_sequence<N / 2>{});
    }

    // Serialize explicit ("arg-name", value) argument pairs passed to start() into the
    // trace-cache wire format. Returns an empty string when Args are not name/value
    // pairs.
    template <typename... Args>
    static std::string serialize_name_value_pairs(Args&&... args)
    {
        auto const _thread_state_guard = state::thread::scoped(state::thread::Internal);

        if constexpr(has_trace_cache_arg_pairs_v<Args...>)
        {
            auto        args_tuple = std::forward_as_tuple(args...);
            std::string args_str;
            append_serialized_args(args_str, args_tuple);
            return args_str;
        }
        else
        {
            return {};
        }
    }

    // Renumber the arg_number field of every record in args_str so that the first
    // record becomes next_idx, the second next_idx+1, and so on. Returns the number
    // of records that were renumbered
    static std::uint32_t renumber_serialized_args(std::string&  args_str,
                                                  std::uint32_t next_idx)
    {
        constexpr std::string_view delim = rocprofsys::ARG_DELIMITER;

        std::string out;
        out.reserve(args_str.size() + renumber_growth_slack);

        std::uint32_t count       = 0;
        std::size_t   field_start = 0;
        std::size_t   field_index = 0;
        for(std::size_t delim_pos                     = args_str.find(delim, field_start);
            delim_pos != std::string::npos; delim_pos = args_str.find(delim, field_start))
        {
            if(field_index % fields_per_record == 0)
            {
                // leading idx field: replace with the renumbered value
                out += std::to_string(next_idx++);
                ++count;
            }
            else
            {
                // type / name / value: copy verbatim
                out.append(args_str, field_start, delim_pos - field_start);
            }
            out += delim;

            field_start = delim_pos + delim.size();
            ++field_index;
        }

        args_str = std::move(out);
        return count;
    }

    // Index the next appended record should use, i.e. the last record's index + 1.
    // Returns std::nullopt when the wire string is malformed
    static std::optional<std::uint32_t> next_arg_index(const std::string& args_str)
    {
        if(args_str.empty())
        {
            return 0u;
        }

        constexpr std::string_view delim = rocprofsys::ARG_DELIMITER;

        // Fewer than delims_to_last_record delimiters means the last record is the
        // first one and starts at offset 0
        std::size_t record_start = 0;
        std::size_t search_end   = std::string::npos;
        for(std::size_t i = 0; i < delims_to_last_record; ++i)
        {
            const std::size_t p = args_str.rfind(delim, search_end);
            if(p == std::string::npos)
            {
                break;
            }
            if(i == fields_per_record)
            {
                record_start = p + delim.size();
                break;
            }
            if(p == 0)
            {
                break;
            }
            search_end = p - 1;
        }

        std::uint32_t   idx = 0;
        const std::errc ec  = std::from_chars(args_str.data() + record_start,
                                              args_str.data() + args_str.size(), idx)
                                 .ec;
        if(ec != std::errc{})
        {
            LOG_WARNING("[category_region] next_arg_index: malformed record index in "
                        "\"{}\"; dropping args",
                        args_str);
            return std::nullopt;
        }
        return idx + 1;
    }

    // Serializes gotcha audit arguments into the trace-cache format. Names are
    // synthesized as "arg{N}-{demangled-type}"
    template <typename... Args>
    static std::string serialize_annotation_args(Args&&... args)
    {
        auto const _thread_state_guard = state::thread::scoped(state::thread::Internal);

        std::string   args_str = {};
        std::uint32_t idx      = 0;
        ((append_serialized_arg(
              args_str, idx,
              fmt::format("arg{}-{}", idx,
                          rocprofsys::utility::demangle<std::remove_reference_t<Args>>()),
              std::forward<Args>(args)),
          ++idx),
         ...);
        return args_str;
    }

    // Outgoing audits pass at most one return value
    template <typename T>
    static std::string serialize_return_arg(T&& value)
    {
        auto const _thread_state_guard = state::thread::scoped(state::thread::Internal);

        std::string args_str = {};
        append_serialized_arg(args_str, 0, "return", std::forward<T>(value));
        return args_str;
    }

    // Pending per-thread entry stacks, keyed on {name, category}
    std::map<entry_key, std::vector<pending_cache_entry>>& pending_entries()
    {
        return map_name_to_args;
    }

    void cache_start(const char* name, std::string_view category,
                     std::string args_str = {})
    {
        const auto                  start_ts = clock_.now();
        std::lock_guard<std::mutex> lock{ mutex_ };
        // Record the owner's OS thread id at push time in case no end is received.
        // Threads past the thread limit have no thread_info to resolve it from later
        owner_system_tid_ = thread_meta_.current_system_tid();
        map_name_to_args[entry_key{ .name = name, .category = std::string{ category } }]
            .push_back(pending_cache_entry{ start_ts, std::move(args_str) });
    }

    void append_cache_args(const char* name, std::string_view category,
                           std::string args_str)
    {
        if(args_str.empty())
        {
            return;
        }

        std::lock_guard<std::mutex> lock{ mutex_ };
        auto const key = entry_key{ .name = name, .category = std::string{ category } };
        auto const itr = map_name_to_args.find(key);
        if(itr != map_name_to_args.end() && !itr->second.empty())
        {
            auto& entry = itr->second.back();
            if(entry.args.empty())
            {
                entry.args = std::move(args_str);
            }
            else
            {
                const auto next_idx = next_arg_index(entry.args);
                // Existing args are malformed: drop this batch
                if(!next_idx)
                {
                    return;
                }

                renumber_serialized_args(args_str, *next_idx);
                entry.args += args_str;
            }
        }
    }

    void cache_stop(const char* name, std::string_view category)
    {
        std::lock_guard<std::mutex> lock{ mutex_ };
        const entry_key key{ .name = name, .category = std::string{ category } };
        auto const      x = map_name_to_args.find(key);
        if(x != map_name_to_args.end() && !x->second.empty())
        {
            auto const entry = std::move(x->second.back());
            x->second.pop_back();
            if(x->second.empty())
            {
                map_name_to_args.erase(x);
            }

            const auto          end_ts    = clock_.now();
            const std::uint64_t thread_id = thread_meta_.resolve_current_thread();

            cache_region(thread_id, name, entry.start_ts, end_ts, std::string{ category },
                         entry.args);
        }
    }

    /// Flush all pending cached entries for this thread.
    /// Called during finalization to ensure entries that were started but not stopped
    /// (e.g., main entry point) are written to the trace cache. Every pending frame
    /// in each per-key stack is emitted, so recursive/self-nested regions that were
    /// never popped still produce one region per outstanding push.
    void flush_pending_cached_entries()
    {
        std::lock_guard<std::mutex> lock{ mutex_ };
        const auto                  end_ts    = clock_.now();
        const std::uint64_t         thread_id = thread_meta_.resolve_current_thread();

        for(const auto& [key, entry_stack] : map_name_to_args)
        {
            for(const auto& entry : entry_stack)
            {
                cache_region(thread_id, key.name, entry.start_ts, end_ts, key.category,
                             entry.args);
            }
        }
        map_name_to_args.clear();
    }

    /// Drains every registered thread's outstanding frames during finalization. Each
    /// orphaned push is emitted with a synthetic end timestamp and tagged "[incomplete]"
    /// (excluding the main thread's program-entry frame, which is open by design).
    static void flush_all_pending_cached_entries()
    {
        const auto end_ts = typename Policy::clock_type{}.now();

        auto&                       registry = registry_t::instance();
        std::lock_guard<std::mutex> lock{ registry.mutex };
        for(auto* instance : registry.instances)
        {
            if(instance != nullptr)
            {
                instance->flush_pending_incomplete(end_ts);
            }
        }

        // Frames of threads that already exited, which end at their hand-off
        const typename Policy::region_sink_type     sink{};
        const typename Policy::thread_metadata_type thread_meta{};
        for(const auto& orphan : registry.orphaned)
        {
            thread_meta.register_thread(orphan.system_tid);
            emit_incomplete(sink, orphan.system_tid, orphan.entries, orphan.handoff_ts);
        }
        registry.orphaned.clear();
    }

private:
    void cache_region(std::uint64_t thread_id, const std::string& name,
                      std::uint64_t start_ts, std::uint64_t end_ts,
                      const std::string& category, const std::string& args_str = {})
    {
        if(thread_id == 0)
        {
            throw std::logic_error(fmt::format(
                "category_region: region '{}' of category '{}' has thread id 0", name,
                category));
        }
        sink_.store_region(thread_id, name.c_str(), start_ts, end_ts, category.c_str(),
                           args_str.c_str());
    }

    // Moves this thread's outstanding frames out, leaving the map empty. Used when the
    // owning thread exits, so guards the map with mutex_
    orphaned_entries take_pending_entries()
    {
        std::lock_guard<std::mutex> lock{ mutex_ };
        if(map_name_to_args.empty())
        {
            return {};
        }
        auto orphan = orphaned_entries{ thread_meta_.current_system_tid(), clock_.now(),
                                        std::move(map_name_to_args) };
        map_name_to_args.clear();
        return orphan;
    }

    // Emits outstanding frames with the "[incomplete]" suffix, except the program-entry
    // frame (named after the executable), which is open by design
    static void emit_incomplete(
        const Policy::region_sink_type& sink, std::uint64_t thread_id,
        const std::map<entry_key, std::vector<pending_cache_entry>>& entries,
        timestamp_t                                                  end_ts)
    {
        if(thread_id == 0)
        {
            throw std::logic_error("category_region: incomplete frames have thread id 0");
        }

        static constexpr std::string_view incomplete_suffix{ "incomplete" };
        const auto&                       exe_name = rocprofsys::config::get_exe_name();

        for(const auto& [key, entry_stack] : entries)
        {
            const auto name = (key.name == exe_name)
                                  ? key.name
                                  : fmt::format("{} [{}]", key.name, incomplete_suffix);
            for(const auto& entry : entry_stack)
            {
                sink.store_region(thread_id, name.c_str(), entry.start_ts, end_ts,
                                  key.category.c_str(), entry.args.c_str());
            }
        }
    }

    // Emits this thread's outstanding frames. May run from a different (finalizing)
    // thread, so it guards the map with mutex_
    void flush_pending_incomplete(timestamp_t end_ts)
    {
        std::lock_guard<std::mutex> lock{ mutex_ };
        // An instance that never opened a region has no owner thread
        if(map_name_to_args.empty())
        {
            return;
        }
        thread_meta_.register_thread(owner_system_tid_);
        emit_incomplete(sink_, owner_system_tid_, map_name_to_args, end_ts);
        map_name_to_args.clear();
    }

    Policy::clock_type                                    clock_{};
    Policy::region_sink_type                              sink_{};
    Policy::thread_metadata_type                          thread_meta_{};
    std::map<entry_key, std::vector<pending_cache_entry>> map_name_to_args;
    std::mutex                                            mutex_;
    std::uint64_t                                         owner_system_tid_{};
};

}  // namespace rocprofsys::utility

namespace tim::quirk
{
struct causal : concepts::quirk_type
{};

struct cache_only : concepts::quirk_type
{};

struct timemory : concepts::quirk_type
{};
}  // namespace tim::quirk

namespace rocprofsys::component
{
using tim::is_one_of;
using tim::type_list;

// these categories increment push/pop counts, which are used for sanity checks since
// they should ALWAYS be popped if they were pushed
// Note: There is a known imbalance in the push/pop counts for category::host when using
//       OpenMP Tools (OMPT).
using tracing_count_categories_t =
    type_list<category::host, category::mpi, category::pthread, category::rocm_hip_api,
              category::rocm_hsa_api, category::rocm_rccl>;

// convert these categories to throughput points
using causal_throughput_categories_t =
    type_list<category::host, category::kokkos, category::rocm_ompt_api,
              category::rocm_hip_api, category::rocm_hsa_api, category::rocm_rccl,
              category::rocm_marker_api>;

// define this outside of category region functions so that the
// static thread_local is global instead of per-template instantiation
inline state::thread::State
get_thread_status()
{
    static thread_local auto _thread_init_once = std::once_flag{};
    std::call_once(_thread_init_once, tracing::thread_init);

    return state::thread::get();
}

// timemory component which calls rocprof-sys functions
// (used in gotcha wrappers)
template <typename CategoryT>
struct category_region : comp::base<category_region<CategoryT>, void>
{
    using gotcha_data_t = tim::component::gotcha_data;

    // Category-independent trace-cache helpers
    using region_cache = utility::category_region<>;

    static constexpr auto category_name = trait::name<CategoryT>::value;

    static std::string label()
    {
        return fmt::format("rocprofsys_{}_region", category_name);
    }

    template <typename... OptsT, typename... Args>
    static void start(std::string_view name, Args&&...);

    template <typename... OptsT, typename... Args>
    static void stop(std::string_view name, Args&&...);

    template <typename... OptsT, typename... Args>
    static void mark(std::string_view name, Args&&...);

    template <typename... OptsT, typename... Args>
    static void audit(const gotcha_data_t&, audit::incoming, Args&&...);

    template <typename... OptsT, typename... Args>
    static void audit(const gotcha_data_t&, audit::outgoing, Args&&...);

    template <typename... OptsT, typename... Args>
    static void audit(std::string_view, audit::incoming, Args&&...);

    template <typename... OptsT, typename... Args>
    static void audit(std::string_view, audit::outgoing, Args&&...);

    template <typename... OptsT, typename... Args>
    static void audit(quirk::config<OptsT...>, Args&&...);

    static void start_with_args(std::string_view name, std::string serialized_args);

    // Appends pre-serialized args to the currently-open region with this name.
    // Used by the gotcha audit paths
    static void append_cache_args(std::string_view name, std::string serialized_args);

private:
    // Shared implementation for start() / start_with_args()
    template <typename... OptsT, typename... Args>
    static void start_impl(std::string_view name, std::string cache_args, Args&&...);
};

template <typename CategoryT>
template <typename... OptsT, typename... Args>
void
category_region<CategoryT>::start(std::string_view name, Args&&... args)
{
    start_impl<OptsT...>(name, std::string{}, std::forward<Args>(args)...);
}

template <typename CategoryT>
template <typename... OptsT, typename... Args>
void
category_region<CategoryT>::start_impl(std::string_view name, std::string cache_args,
                                       Args&&... args)
{
    // skip if category is disabled
    if(tracing::category_push_disabled<CategoryT>())
    {
        return;
    }

    // unconditionally return if thread is disabled or finalized
    if(state::thread::get() == state::thread::Disabled)
    {
        return;
    }
    if(state::process::get() >= state::process::Finalized)
    {
        return;
    }

    if(name.empty())
    {
        return;
    }

    auto const _thread_state_guard = state::thread::scoped(state::thread::Internal);

    // the expectation here is that if the state is not active then the call
    // to rocprofsys_init_tooling_hidden will activate all the appropriate
    // tooling one time and as it exits set it to active and return true.
    if(state::process::get() != state::process::Active &&
       !rocprofsys_init_tooling_hidden())
    {
        return;
    }

    if(get_thread_status() == state::thread::Disabled)
    {
        return;
    }

    // Gotcha starts pass the region name followed by ("arg-name", value) pairs.
    // Serialize those pairs into the trace-cache wire format
    constexpr bool _has_cache_args = region_cache::has_trace_cache_arg_pairs_v<Args...>;
    if constexpr(_has_cache_args)
    {
        cache_args = region_cache::serialize_name_value_pairs(args...);
    }

    constexpr bool _ct_use_timemory =
        (sizeof...(OptsT) == 0 || is_one_of<quirk::timemory, type_list<OptsT...>>::value);

    constexpr bool _ct_use_causal =
        (sizeof...(OptsT) == 0 || is_one_of<quirk::causal, type_list<OptsT...>>::value);

    if(tracing::debug_push)
    {
        LOG_DEBUG("[{}][PID={}][state={}][thread_state={}] rocprofsys_push_region({})",
                  category_name, process::get_id(), state::process::get(),
                  state::thread::get(), name.data());
    }

    if constexpr(is_one_of<CategoryT, tracing_count_categories_t>::value)
    {
        ++tracing::push_count();
    }

    auto const _hash = tim::add_hash_id(name);
    name             = tim::get_hash_identifier_fast(_hash);

    if constexpr(_ct_use_causal)
    {
        if constexpr(!is_one_of<CategoryT, causal_throughput_categories_t>::value)
        {
            if(get_use_causal())
            {
                causal::push_progress_point(name);
            }
        }
    }

    // let the matching pop through if the trace window closes before it, including
    // when timemory is off and push_timemory() does not run
    tracing::thread_has_pushed<CategoryT>() = true;

    if constexpr(_ct_use_timemory)
    {
        if(get_use_timemory())
        {
            tracing::push_timemory(CategoryT{}, name, std::forward<Args>(args)...);
        }
    }

    region_cache::instance().cache_start(name.data(), category_name,
                                         std::move(cache_args));
}

// Starts a region and attaches the pre-serialized args to it in a single push.
// The args ride through start_impl() into the lone cache_start() call, so the
// name is hashed and the per-thread map is touched exactly once. Because the
// args are a plain function argument (not a thread-local), there is no
// re-entrancy/misattribution window and no cross-call ordering contract.
template <typename CategoryT>
void
category_region<CategoryT>::start_with_args(std::string_view name,
                                            std::string      serialized_args)
{
    start_impl(name, std::move(serialized_args));
}

template <typename CategoryT>
void
category_region<CategoryT>::append_cache_args(std::string_view name,
                                              std::string      serialized_args)
{
    if(name.empty() || serialized_args.empty())
    {
        return;
    }

    auto const _thread_state_guard = state::thread::scoped(state::thread::Internal);

    auto const _hash = tim::add_hash_id(name);
    name             = tim::get_hash_identifier_fast(_hash);
    region_cache::instance().append_cache_args(name.data(), category_name,
                                               std::move(serialized_args));
}

template <typename CategoryT>
template <typename... OptsT, typename... Args>
void
category_region<CategoryT>::stop(std::string_view name, Args&&... args)
{
    // skip if category is disabled
    if(tracing::category_pop_disabled<CategoryT>())
    {
        return;
    }

    if(state::thread::get() == state::thread::Disabled)
    {
        return;
    }

    auto const _thread_state_guard = state::thread::scoped(state::thread::Internal);

    constexpr bool _ct_use_timemory =
        (sizeof...(OptsT) == 0 || is_one_of<quirk::timemory, type_list<OptsT...>>::value);

    constexpr bool _ct_use_causal =
        (sizeof...(OptsT) == 0 || is_one_of<quirk::causal, type_list<OptsT...>>::value);

    if(tracing::debug_pop)
    {
        LOG_DEBUG("[{}][PID={}][state={}][thread_state={}] rocprofsys_pop_region({})",
                  category_name, process::get_id(), state::process::get(),
                  state::thread::get(), name.data());
    }

    // only execute when active
    if(state::process::get() == state::process::Active)
    {
        if constexpr(is_one_of<CategoryT, tracing_count_categories_t>::value)
        {
            ++tracing::pop_count();
        }

        if constexpr(_ct_use_timemory)
        {
            if(get_use_timemory())
            {
                tracing::pop_timemory(CategoryT{}, name, std::forward<Args>(args)...);
            }
        }

        if constexpr(_ct_use_causal)
        {
            if constexpr(is_one_of<CategoryT, causal_throughput_categories_t>::value)
            {
                if(get_use_causal())
                {
                    causal::mark_progress_point(name);
                }
            }
            else
            {
                if(get_use_causal())
                {
                    causal::pop_progress_point(name);
                }
            }
        }

        region_cache::instance().cache_stop(name.data(), category_name);
    }
    else
    {
        LOG_DEBUG("[{}] rocprofsys_pop_region({}) ignored :: state = {}", category_name,
                  name.data(), state::process::get());
    }
}

template <typename CategoryT>
template <typename... OptsT, typename... Args>
void
category_region<CategoryT>::mark(std::string_view name, Args&&...)
{
    constexpr bool _ct_use_causal =
        (sizeof...(OptsT) == 0 || is_one_of<quirk::causal, type_list<OptsT...>>::value);

    if constexpr(!_ct_use_causal)
    {
        return;
    }

    // skip if category is disabled
    if(tracing::category_mark_disabled<CategoryT>())
    {
        return;
    }

    // the expectation here is that if the state is not active then the call
    // to rocprofsys_init_tooling_hidden will activate all the appropriate
    // tooling one time and as it exits set it to active and return true.
    if(state::process::get() != state::process::Active &&
       !rocprofsys_init_tooling_hidden())
    {
        return;
    }

    // unconditionally return if thread is disabled or finalized
    if(state::thread::get() >= state::thread::Completed)
    {
        return;
    }

    auto const _thread_state_guard = state::thread::scoped(state::thread::Internal);

    if(get_use_causal())
    {
        if(tracing::debug_mark)
        {
            LOG_DEBUG("[{}][PID={}][state={}][thread_state={}] rocprofsys_progress({})",
                      category_name, process::get_id(), state::process::get(),
                      state::thread::get(), name.data());
        }

        causal::mark_progress_point(name);
    }
}

template <typename CategoryT>
template <typename... OptsT, typename... Args>
void
category_region<CategoryT>::audit(const gotcha_data_t& _data, audit::incoming,
                                  Args&&... _args)
{
    start<OptsT...>(_data.tool_id);

    if constexpr(sizeof...(Args) > 0)
    {
        append_cache_args(_data.tool_id,
                          region_cache::serialize_annotation_args(_args...));
    }
}

template <typename CategoryT>
template <typename... OptsT, typename... Args>
void
category_region<CategoryT>::audit(const gotcha_data_t& _data, audit::outgoing,
                                  Args&&... _args)
{
    if constexpr(sizeof...(Args) > 0)
    {
        append_cache_args(_data.tool_id, region_cache::serialize_return_arg(_args...));
    }

    stop<OptsT...>(_data.tool_id);
}

template <typename CategoryT>
template <typename... OptsT, typename... Args>
void
category_region<CategoryT>::audit(std::string_view _name, audit::incoming,
                                  Args&&... _args)
{
    start<OptsT...>(_name.data());

    if constexpr(sizeof...(Args) > 0)
    {
        append_cache_args(_name.data(),
                          region_cache::serialize_annotation_args(_args...));
    }
}

template <typename CategoryT>
template <typename... OptsT, typename... Args>
void
category_region<CategoryT>::audit(std::string_view _name, audit::outgoing,
                                  Args&&... _args)
{
    if constexpr(sizeof...(Args) > 0)
    {
        append_cache_args(_name.data(), region_cache::serialize_return_arg(_args...));
    }

    stop<OptsT...>(_name.data());
}

template <typename CategoryT>
template <typename... OptsT, typename... Args>
void
category_region<CategoryT>::audit(quirk::config<OptsT...>, Args&&... _args)
{
    audit<OptsT...>(std::forward<Args>(_args)...);
}

template <typename CategoryT>
struct local_category_region : comp::base<local_category_region<CategoryT>, void>
{
    using impl_type = category_region<CategoryT>;

    static constexpr auto category_name = impl_type::category_name;
    static std::string    label() { return impl_type::label(); }

    template <typename... OptsT, typename... Args>
    auto start(Args&&... args)
    {
        if(m_prefix.empty())
        {
            return;
        }
        return impl_type::template start<OptsT...>(m_prefix, std::forward<Args>(args)...);
    }

    template <typename... OptsT, typename... Args>
    auto stop(Args&&... args)
    {
        if(m_prefix.empty())
        {
            return;
        }
        return impl_type::template stop<OptsT...>(m_prefix, std::forward<Args>(args)...);
    }

    template <typename... OptsT, typename... Args>
    auto mark(Args&&... args)
    {
        if(m_prefix.empty())
        {
            return;
        }
        return impl_type::template mark<OptsT...>(m_prefix, std::forward<Args>(args)...);
    }

    template <typename... OptsT, typename... Args>
    auto audit(Args&&... args)
        -> decltype(impl_type::template audit<OptsT...>(std::declval<std::string_view>(),
                                                        std::forward<Args>(args)...))
    {
        if(m_prefix.empty())
        {
            return;
        }
        return impl_type::template audit<OptsT...>(m_prefix, std::forward<Args>(args)...);
    }

    template <typename... OptsT, typename... Args>
    auto audit(quirk::config<OptsT...>, Args&&... args)
    {
        if(m_prefix.empty())
        {
            return;
        }
        return impl_type::template audit<OptsT...>(quirk::config<OptsT...>{}, m_prefix,
                                                   std::forward<Args>(args)...);
    }

    void set_prefix(std::string_view _v) { m_prefix = _v; }

private:
    std::string_view m_prefix;
};
}  // namespace rocprofsys::component
