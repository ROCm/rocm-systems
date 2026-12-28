// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Test double for profiler_hub::writer_t. It enforces the same register-before-insert
// rules as profiler-hub (profilers/profiler-hub/source/writers/schema_v3/*.hpp and
// insert_validator.cpp) and records an owned copy of every accepted row.
// test_profiler_hub_writer_contract.cpp runs each rule against this fake and the real
// writer; a rule added here needs a test there.
//
// A throw from this fake means rocpd_processor_t calls the writer in an order the
// real writer rejects, e.g. a PMC event without its pmc_info or its track.

#include "mock_profiler_hub_types.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::trace_cache::testing::mock_profiler_hub
{

/// Owned form of agent_unique_id_t.
struct agent_key
{
    std::optional<std::string> agent_type;
    size_t                     type_index{};

    auto operator<=>(const agent_key&) const = default;
};

/// Owned form of pmc_info_unique_id_t.
struct pmc_key
{
    std::string              name;
    std::optional<agent_key> agent;

    auto operator<=>(const pmc_key&) const = default;
};

/// Owned form of the track_info_t identity (name, node, process, thread).
struct track_key
{
    std::optional<std::string> name;
    size_t                     node_id{};
    std::optional<size_t>      process_id;
    std::optional<size_t>      thread_id;

    auto operator<=>(const track_key&) const = default;
};

struct agent_record
{
    agent_key                  unique_id;
    size_t                     absolute_index{};
    std::optional<std::string> name;
    std::optional<std::string> model_name;
    std::optional<std::string> vendor_name;
    std::optional<std::string> product_name;
    std::string                extdata;
};

struct pmc_info_record
{
    pmc_key                    unique_id;
    std::optional<std::string> target_arch;
    std::string                symbol;
    std::optional<std::string> description;
    std::optional<std::string> units;
};

struct process_record
{
    size_t                     ppid{};
    size_t                     pid{};
    size_t                     start{};
    size_t                     end{};
    std::optional<std::string> command;
    std::string                environment;
    std::string                extdata;
};

struct thread_record
{
    size_t                     thread_id{};
    std::optional<std::string> name;
    size_t                     start{};
    size_t                     end{};
};

struct arg_record
{
    size_t                     position{};
    std::string                type;
    std::string                name;
    std::optional<std::string> value;
};

struct region_record
{
    std::string                name;
    std::optional<std::string> category;
    std::string                event_extdata;
    size_t                     start_timestamp{};
    size_t                     end_timestamp{};
    size_t                     thread_id{};
    std::optional<std::string> track_name;
    std::vector<arg_record>    args;
};

struct pmc_event_record
{
    pmc_key                    pmc;
    std::optional<std::string> category;
    std::string                event_extdata;
    double                     value{};
    size_t                     timestamp{};
    track_key                  track;
};

struct kernel_dispatch_record
{
    std::optional<std::string> name;
    std::optional<std::string> category;
    std::optional<size_t>      correlation_id;
    std::optional<size_t>      stack_id;
    std::optional<size_t>      parent_stack_id;
    size_t                     dispatch_id{};
    size_t                     kernel_symbol_id{};
    size_t                     start_timestamp{};
    size_t                     end_timestamp{};
    std::array<size_t, 3>      workgroup_size{};
    std::array<size_t, 3>      grid_size{};
    agent_key                  agent;
    size_t                     queue_id{};
    size_t                     stream_id{};
};

struct memory_copy_record
{
    std::string                name;
    std::optional<std::string> category;
    size_t                     start_timestamp{};
    size_t                     end_timestamp{};
    size_t                     size{};
    std::optional<agent_key>   src_agent;
    std::optional<agent_key>   dst_agent;
    std::optional<size_t>      src_address;
    std::optional<size_t>      dst_address;
    std::optional<size_t>      stream_id;
    std::optional<size_t>      queue_id;
};

struct memory_alloc_record
{
    std::optional<std::string> type;
    std::optional<std::string> level;
    std::optional<std::string> category;
    size_t                     start_timestamp{};
    size_t                     end_timestamp{};
    std::optional<size_t>      address;
    size_t                     size{};
    std::optional<agent_key>   agent;
    std::string                extdata;
};

namespace fake_detail
{
inline std::optional<std::string>
to_owned(const std::optional<std::string_view>& value)
{
    if(!value)
    {
        return std::nullopt;
    }
    return std::string{ *value };
}

inline agent_key
to_key(const agent_unique_id_t& agent_id)
{
    return { .agent_type = to_owned(agent_id.agent_type),
             .type_index = agent_id.type_index };
}

inline std::optional<agent_key>
to_key(const std::optional<agent_unique_id_t>& agent_id)
{
    if(!agent_id)
    {
        return std::nullopt;
    }
    return to_key(*agent_id);
}

inline pmc_key
to_key(const pmc_info_unique_id_t& pmc_id)
{
    return { .name = std::string{ pmc_id.name }, .agent = to_key(pmc_id.agent_id) };
}

inline track_key
to_key(const track_info_t& track)
{
    return { .name       = to_owned(track.name),
             .node_id    = track.node_id,
             .process_id = track.process_id,
             .thread_id  = track.thread_id };
}

inline std::string
describe(size_t key)
{
    return std::to_string(key);
}

inline std::string
describe(const agent_key& key)
{
    return fmt::format("{}:{}", key.agent_type.value_or("NULL"), key.type_index);
}

inline std::string
describe(const pmc_key& key)
{
    if(!key.agent)
    {
        return key.name;
    }
    return fmt::format("{}@{}", key.name, describe(*key.agent));
}

inline std::string
describe(const std::optional<size_t>& key)
{
    return key ? std::to_string(*key) : "NULL";
}

inline std::string
describe(const track_key& key)
{
    return fmt::format("{} node {} process {} thread {}", key.name.value_or("NULL"),
                       key.node_id, describe(key.process_id), describe(key.thread_id));
}

template <typename Key>
const Key&
require(const std::set<Key>& registered, const std::optional<Key>& key,
        std::string_view entity, std::string_view field)
{
    if(!key || !registered.contains(*key))
    {
        throw std::runtime_error(fmt::format("{} not registered: {}: {}", entity, field,
                                             key ? describe(*key) : "NULL"));
    }
    return *key;
}

template <typename Key>
void
validate_optional(const std::set<Key>& registered, const std::optional<Key>& key,
                  std::string_view entity, std::string_view field)
{
    if(key)
    {
        require(registered, key, entity, field);
    }
}

template <typename Error, size_t N>
void
require_allowed(const std::optional<std::string_view>& value,
                const std::array<std::string_view, N>& allowed, std::string_view what)
{
    if(value && std::ranges::find(allowed, *value) == allowed.end())
    {
        throw Error(fmt::format("Invalid {}: {}", what, *value));
    }
}

inline std::optional<std::string>
category_of(const std::optional<event_data_t>& event)
{
    return event ? to_owned(event->event_category) : std::nullopt;
}

inline std::string
extdata_of(const std::optional<event_data_t>& event)
{
    return event ? std::string{ event->extdata } : std::string{};
}
}  // namespace fake_detail

class fake_writer
{
public:
    // ---- registration ----------------------------------------------------------

    void register_node_info(const node_info_t& node) { m_nodes.insert(node.node_id); }

    void register_process_info(const process_info_t& process)
    {
        if(m_processes.contains(process.pid))
        {
            return;
        }
        require_node(process.node_id);
        m_processes.insert(process.pid);
        m_process_records.push_back({ .ppid    = process.ppid,
                                      .pid     = process.pid,
                                      .start   = process.start,
                                      .end     = process.end,
                                      .command = fake_detail::to_owned(process.command),
                                      .environment = std::string{ process.environment },
                                      .extdata     = std::string{ process.extdata } });
    }

    void register_agent_info(const agent_info_t& agent)
    {
        auto key = fake_detail::to_key(agent.unique_id);
        if(m_agents.contains(key))
        {
            return;
        }
        require_node(agent.node_id);
        require_process(agent.process_id);
        fake_detail::require_allowed<std::invalid_argument>(agent.unique_id.agent_type,
                                                            k_agent_types, "agent type");
        m_agents.insert(key);
        m_agent_records.push_back(
            { .unique_id      = key,
              .absolute_index = agent.absolute_index,
              .name           = fake_detail::to_owned(agent.name),
              .model_name     = fake_detail::to_owned(agent.model_name),
              .vendor_name    = fake_detail::to_owned(agent.vendor_name),
              .product_name   = fake_detail::to_owned(agent.product_name),
              .extdata        = std::string{ agent.extdata } });
    }

    void register_pmc_info(const pmc_info_t& pmc)
    {
        auto key = fake_detail::to_key(pmc.unique_id);
        if(m_pmcs.contains(key))
        {
            return;
        }
        require_node(pmc.node_id);
        require_process(pmc.process_id);
        fake_detail::validate_optional(m_agents, key.agent, "Agent", "agent_id");
        fake_detail::require_allowed<std::invalid_argument>(
            pmc.target_arch, k_agent_types, "PMC target_arch");
        m_pmcs.insert(key);
        m_pmc_records.push_back({ .unique_id   = key,
                                  .target_arch = fake_detail::to_owned(pmc.target_arch),
                                  .symbol      = std::string{ pmc.symbol },
                                  .description = fake_detail::to_owned(pmc.description),
                                  .units       = fake_detail::to_owned(pmc.units) });
    }

    void register_thread_info(const thread_info_t& thread)
    {
        if(m_threads.contains(thread.thread_id))
        {
            return;
        }
        require_node(thread.node_id);
        require_process(thread.process_id);
        m_threads.insert(thread.thread_id);
        m_thread_records.push_back({ .thread_id = thread.thread_id,
                                     .name      = fake_detail::to_owned(thread.name),
                                     .start     = thread.start,
                                     .end       = thread.end });
    }

    void register_stream_info(const stream_info_t& stream)
    {
        register_id(m_streams, stream.stream_id, stream.node_id, stream.process_id);
    }

    void register_queue_info(const queue_info_t& queue)
    {
        register_id(m_queues, queue.queue_id, queue.node_id, queue.process_id);
    }

    void register_code_object_info(const code_object_info_t& code_object)
    {
        if(m_code_objects.contains(code_object.id))
        {
            return;
        }
        require_node(code_object.node_id);
        require_process(code_object.process_id);
        fake_detail::validate_optional(
            m_agents, fake_detail::to_key(code_object.agent_id), "Agent", "agent_id");
        m_code_objects.insert(code_object.id);
    }

    void register_kernel_symbol_info(const kernel_symbol_info_t& kernel_symbol)
    {
        if(m_kernel_symbols.contains(kernel_symbol.id))
        {
            return;
        }
        require_node(kernel_symbol.node_id);
        require_process(kernel_symbol.process_id);
        fake_detail::require(m_code_objects,
                             std::optional<size_t>{ kernel_symbol.code_obj_id },
                             "Code object", "code_obj_id");
        m_kernel_symbols.insert(kernel_symbol.id);
    }

    void register_track_info(const track_info_t& track)
    {
        auto key = fake_detail::to_key(track);
        m_track_registration_names.push_back(key.name);
        if(m_tracks.contains(key))
        {
            return;
        }
        require_node(track.node_id);
        fake_detail::validate_optional(m_processes, track.process_id, "Process",
                                       "process_id");
        fake_detail::validate_optional(m_threads, track.thread_id, "Thread", "thread_id");
        m_tracks.insert(key);
    }

    void register_string(std::string_view str)
    {
        if(str.empty())
        {
            throw std::runtime_error("Trying to register empty string");
        }
        m_strings.insert(std::string{ str });
    }

    // ---- inserts ---------------------------------------------------------------

    void insert_region_data(const region_data_t& region, const trace_environment_t& env)
    {
        require_node(env.node_id);
        require_process(env.process_id);
        const auto thread_id =
            fake_detail::require(m_threads, env.thread_id, "Thread", "thread_id");
        if(!region.event && !region.args.empty())
        {
            throw std::runtime_error(fmt::format(
                "Writing args require providing event data for correlation: name: {}",
                region.name));
        }
        auto args = record_args(region);
        require_env_track(env, region.event.has_value());
        m_regions.push_back({ .name            = std::string{ region.name },
                              .category        = fake_detail::category_of(region.event),
                              .event_extdata   = fake_detail::extdata_of(region.event),
                              .start_timestamp = region.start_timestamp,
                              .end_timestamp   = region.end_timestamp,
                              .thread_id       = thread_id,
                              .track_name      = fake_detail::to_owned(env.track_name),
                              .args            = std::move(args) });
    }

    void insert_pmc_event_data(const pmc_event_data_t&     pmc_event,
                               const pmc_info_unique_id_t& pmc_id)
    {
        auto key = fake_detail::to_key(pmc_id);
        fake_detail::require(m_pmcs, std::optional<pmc_key>{ key }, "PMC",
                             "pmc_unique_id");
        auto track = fake_detail::to_key(pmc_event.sample.track);
        if(pmc_event.event)
        {
            fake_detail::require(m_tracks, std::optional<track_key>{ track }, "Track",
                                 "sample track");
        }
        m_pmc_events.push_back(
            { .pmc           = std::move(key),
              .category      = fake_detail::category_of(pmc_event.event),
              .event_extdata = fake_detail::extdata_of(pmc_event.event),
              .value         = pmc_event.value,
              .timestamp     = pmc_event.sample.timestamp,
              .track         = std::move(track) });
    }

    void insert_kernel_dispatch_data(const kernel_dispatch_data_t& dispatch,
                                     const trace_environment_t&    env)
    {
        require_node(env.node_id);
        require_process(env.process_id);
        fake_detail::require(m_threads, env.thread_id, "Thread", "thread_id");
        const auto agent = fake_detail::require(
            m_agents, fake_detail::to_key(env.agent_id), "Agent", "agent_id");
        const auto queue_id =
            fake_detail::require(m_queues, env.queue_id, "Queue", "queue_id");
        const auto stream_id =
            fake_detail::require(m_streams, env.stream_id, "Stream", "stream_id");
        fake_detail::require(m_kernel_symbols,
                             std::optional<size_t>{ dispatch.kernel_symbol_id },
                             "Kernel symbol", "kernel_symbol_id");
        require_env_track(env, dispatch.event.has_value());

        const auto& event = dispatch.event;
        m_kernel_dispatches.push_back(
            { .name             = fake_detail::to_owned(dispatch.name),
              .category         = fake_detail::category_of(event),
              .correlation_id   = event ? event->correlation_id : std::nullopt,
              .stack_id         = event ? event->stack_id : std::nullopt,
              .parent_stack_id  = event ? event->parent_stack_id : std::nullopt,
              .dispatch_id      = dispatch.dispatch_id,
              .kernel_symbol_id = dispatch.kernel_symbol_id,
              .start_timestamp  = dispatch.start_timestamp,
              .end_timestamp    = dispatch.end_timestamp,
              .workgroup_size   = { dispatch.workgroup_size_x, dispatch.workgroup_size_y,
                                    dispatch.workgroup_size_z },
              .grid_size        = { dispatch.grid_size_x, dispatch.grid_size_y,
                                    dispatch.grid_size_z },
              .agent            = agent,
              .queue_id         = queue_id,
              .stream_id        = stream_id });
    }

    void insert_memory_copy_data(const memory_copy_data_t&  copy,
                                 const trace_environment_t& env)
    {
        require_node(env.node_id);
        require_process(env.process_id);
        fake_detail::validate_optional(m_threads, env.thread_id, "Thread", "thread_id");
        fake_detail::validate_optional(m_agents, fake_detail::to_key(copy.src_agent_id),
                                       "Source agent", "src_agent_id");
        fake_detail::validate_optional(m_agents, fake_detail::to_key(copy.dst_agent_id),
                                       "Destination agent", "dst_agent_id");
        fake_detail::validate_optional(m_queues, env.queue_id, "Queue", "queue_id");
        fake_detail::validate_optional(m_streams, env.stream_id, "Stream", "stream_id");
        require_env_track(env, copy.event.has_value());
        m_memory_copies.push_back({ .name     = std::string{ copy.name },
                                    .category = fake_detail::category_of(copy.event),
                                    .start_timestamp = copy.start_timestamp,
                                    .end_timestamp   = copy.end_timestamp,
                                    .size            = copy.size,
                                    .src_agent   = fake_detail::to_key(copy.src_agent_id),
                                    .dst_agent   = fake_detail::to_key(copy.dst_agent_id),
                                    .src_address = copy.src_address,
                                    .dst_address = copy.dst_address,
                                    .stream_id   = env.stream_id,
                                    .queue_id    = env.queue_id });
    }

    void insert_memory_alloc_data(const memory_alloc_data_t& alloc,
                                  const trace_environment_t& env)
    {
        require_node(env.node_id);
        require_process(env.process_id);
        fake_detail::validate_optional(m_threads, env.thread_id, "Thread", "thread_id");
        fake_detail::validate_optional(m_agents, fake_detail::to_key(env.agent_id),
                                       "Agent", "agent_id");
        fake_detail::validate_optional(m_queues, env.queue_id, "Queue", "queue_id");
        fake_detail::validate_optional(m_streams, env.stream_id, "Stream", "stream_id");
        fake_detail::require_allowed<std::runtime_error>(alloc.type, k_alloc_types,
                                                         "Memory Alloc type");
        fake_detail::require_allowed<std::runtime_error>(alloc.level, k_alloc_levels,
                                                         "Memory Alloc level");
        require_env_track(env, alloc.event.has_value());
        m_memory_allocs.push_back({ .type     = fake_detail::to_owned(alloc.type),
                                    .level    = fake_detail::to_owned(alloc.level),
                                    .category = fake_detail::category_of(alloc.event),
                                    .start_timestamp = alloc.start_timestamp,
                                    .end_timestamp   = alloc.end_timestamp,
                                    .address         = alloc.address,
                                    .size            = alloc.size,
                                    .agent           = fake_detail::to_key(env.agent_id),
                                    .extdata         = std::string{ alloc.extdata } });
    }

    void flush_in_memory_data_to_disk() { ++m_flush_count; }

    // ---- recorded state ---------------------------------------------------------

    [[nodiscard]] const std::set<size_t>& nodes() const { return m_nodes; }
    [[nodiscard]] const std::set<size_t>& queues() const { return m_queues; }
    [[nodiscard]] const std::set<size_t>& streams() const { return m_streams; }
    [[nodiscard]] const std::set<size_t>& code_objects() const { return m_code_objects; }
    [[nodiscard]] const std::set<track_key>& tracks() const { return m_tracks; }
    /// Calls to register_track_info for `name`, duplicates included.
    [[nodiscard]] std::size_t track_registrations(const std::string& name) const
    {
        return static_cast<std::size_t>(
            std::ranges::count(m_track_registration_names, name));
    }
    [[nodiscard]] const std::set<std::string>& strings() const { return m_strings; }
    [[nodiscard]] const std::set<size_t>&      kernel_symbols() const
    {
        return m_kernel_symbols;
    }
    [[nodiscard]] const std::vector<process_record>& processes() const
    {
        return m_process_records;
    }
    [[nodiscard]] const std::vector<thread_record>& threads() const
    {
        return m_thread_records;
    }
    [[nodiscard]] const std::vector<agent_record>& agents() const
    {
        return m_agent_records;
    }
    [[nodiscard]] const std::vector<pmc_info_record>& pmc_infos() const
    {
        return m_pmc_records;
    }
    [[nodiscard]] const std::vector<region_record>& regions() const { return m_regions; }
    [[nodiscard]] const std::vector<pmc_event_record>& pmc_events() const
    {
        return m_pmc_events;
    }
    [[nodiscard]] const std::vector<kernel_dispatch_record>& kernel_dispatches() const
    {
        return m_kernel_dispatches;
    }
    [[nodiscard]] const std::vector<memory_copy_record>& memory_copies() const
    {
        return m_memory_copies;
    }
    [[nodiscard]] const std::vector<memory_alloc_record>& memory_allocs() const
    {
        return m_memory_allocs;
    }
    [[nodiscard]] size_t flush_count() const { return m_flush_count; }

private:
    static constexpr std::array<std::string_view, 3> k_agent_types  = { "CPU", "GPU",
                                                                        "NIC" };
    static constexpr std::array<std::string_view, 4> k_alloc_types  = { "ALLOC", "FREE",
                                                                        "REALLOC",
                                                                        "RECLAIM" };
    static constexpr std::array<std::string_view, 3> k_alloc_levels = { "REAL", "VIRTUAL",
                                                                        "SCRATCH" };

    void require_node(const std::optional<size_t>& node_id) const
    {
        fake_detail::require(m_nodes, node_id, "Node", "node_id");
    }

    void require_process(const std::optional<size_t>& process_id) const
    {
        fake_detail::require(m_processes, process_id, "Process", "process_id");
    }

    void register_id(std::set<size_t>& registered, size_t id_value, size_t node_id,
                     size_t process_id)
    {
        if(registered.contains(id_value))
        {
            return;
        }
        require_node(node_id);
        require_process(process_id);
        registered.insert(id_value);
    }

    // profiler-hub inserts args only when the region carries an event.
    static std::vector<arg_record> record_args(const region_data_t& region)
    {
        std::vector<arg_record> args;
        if(!region.event)
        {
            return args;
        }
        for(const auto& arg : region.args)
        {
            if(arg.type.empty() || arg.name.empty())
            {
                throw std::runtime_error(
                    fmt::format("Type or name is empty for Arg Data: type: {}, name: {}",
                                arg.type, arg.name));
            }
            args.push_back({ .position = arg.position,
                             .type     = std::string{ arg.type },
                             .name     = std::string{ arg.name },
                             .value    = fake_detail::to_owned(arg.value) });
        }
        return args;
    }

    // profiler-hub inserts a sample on env.track_name when the row carries an event.
    void require_env_track(const trace_environment_t& env, bool has_event) const
    {
        if(!env.track_name || !has_event)
        {
            return;
        }
        const auto node_id =
            fake_detail::require(m_nodes, env.node_id, "Node", "node_id");
        fake_detail::require(
            m_tracks,
            std::optional<track_key>{ track_key{ .name = std::string{ *env.track_name },
                                                 .node_id    = node_id,
                                                 .process_id = env.process_id,
                                                 .thread_id  = env.thread_id } },
            "Track", "trace_environment track_name");
    }

    std::set<size_t>                        m_nodes;
    std::set<size_t>                        m_processes;
    std::set<agent_key>                     m_agents;
    std::set<pmc_key>                       m_pmcs;
    std::set<size_t>                        m_threads;
    std::set<size_t>                        m_streams;
    std::set<size_t>                        m_queues;
    std::set<size_t>                        m_code_objects;
    std::set<size_t>                        m_kernel_symbols;
    std::set<track_key>                     m_tracks;
    std::vector<std::optional<std::string>> m_track_registration_names;
    std::set<std::string>                   m_strings;

    std::vector<process_record>         m_process_records;
    std::vector<thread_record>          m_thread_records;
    std::vector<agent_record>           m_agent_records;
    std::vector<pmc_info_record>        m_pmc_records;
    std::vector<region_record>          m_regions;
    std::vector<pmc_event_record>       m_pmc_events;
    std::vector<kernel_dispatch_record> m_kernel_dispatches;
    std::vector<memory_copy_record>     m_memory_copies;
    std::vector<memory_alloc_record>    m_memory_allocs;
    size_t                              m_flush_count = 0;
};

/// Policy that runs rocpd_processor_t against the fake writer.
struct policy
{
    using writer_t = fake_writer;
    using types    = mock_profiler_hub::types;
};

}  // namespace rocprofsys::trace_cache::testing::mock_profiler_hub
