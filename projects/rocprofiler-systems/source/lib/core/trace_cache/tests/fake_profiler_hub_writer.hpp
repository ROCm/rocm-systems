// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Test double for profiler_hub::writer_t. It enforces the same register-before-insert
// rules as profiler-hub (profilers/profiler-hub/source/writers/schema_v3/*.hpp and
// insert_validator.cpp) and records an owned copy of every accepted row.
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
#include <tuple>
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

/// Owned form of track_info_t identity (name, node, process, thread).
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
    size_t                     logical_index{};
    std::optional<std::string> name;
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
    std::optional<std::string> value_type;
};

struct process_record
{
    size_t                     ppid{};
    size_t                     pid{};
    std::optional<std::string> command;
    std::string                environment;
    std::string                extdata;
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
    double                     value{};
    size_t                     timestamp{};
    track_key                  track;
};

struct kernel_dispatch_record
{
    std::optional<std::string> name;
    std::optional<std::string> category;
    std::optional<size_t>      correlation_id;
    size_t                     dispatch_id{};
    size_t                     kernel_symbol_id{};
    size_t                     start_timestamp{};
    size_t                     end_timestamp{};
    size_t                     workgroup_size_x{};
    size_t                     grid_size_x{};
    agent_key                  agent;
    size_t                     queue_id{};
    size_t                     stream_id{};
};

struct memory_copy_record
{
    std::string                name;
    std::optional<std::string> category;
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
    return value ? std::optional<std::string>{ std::string{ *value } } : std::nullopt;
}

inline agent_key
to_key(const agent_unique_id_t& agent_id)
{
    return { to_owned(agent_id.agent_type), agent_id.type_index };
}

inline std::optional<agent_key>
to_key(const std::optional<agent_unique_id_t>& agent_id)
{
    return agent_id ? std::optional<agent_key>{ to_key(*agent_id) } : std::nullopt;
}

inline pmc_key
to_key(const pmc_info_unique_id_t& pmc_id)
{
    return { std::string{ pmc_id.name }, to_key(pmc_id.agent_id) };
}

inline track_key
to_key(const track_info_t& track)
{
    return { to_owned(track.name), track.node_id, track.process_id, track.thread_id };
}

inline std::optional<std::string>
category_of(const std::optional<event_data_t>& event)
{
    return event ? to_owned(event->event_category) : std::nullopt;
}

template <typename Key>
std::string
describe(const Key& key)
{
    return fmt::format("{}", key);
}

inline std::string
describe(const agent_key& key)
{
    return fmt::format("{}:{}", key.agent_type.value_or("NULL"), key.type_index);
}

inline std::string
describe(const pmc_key& key)
{
    return key.agent ? fmt::format("{}@{}", key.name, describe(*key.agent)) : key.name;
}

inline std::string
describe(const track_key& key)
{
    return fmt::format("{} node {} process {} thread {}", key.name.value_or("NULL"),
                       key.node_id,
                       key.process_id ? std::to_string(*key.process_id) : "NULL",
                       key.thread_id ? std::to_string(*key.thread_id) : "NULL");
}

template <typename Key>
void
require(const std::set<Key>& registered, const std::optional<Key>& key,
        std::string_view entity, std::string_view field)
{
    if(!key || registered.count(*key) == 0)
    {
        throw std::runtime_error(fmt::format("{} not registered: {}: {}", entity, field,
                                             key ? describe(*key) : "NULL"));
    }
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

template <size_t N>
void
require_allowed(const std::optional<std::string_view>& value,
                const std::array<std::string_view, N>& allowed, std::string_view what)
{
    if(value && std::find(allowed.begin(), allowed.end(), *value) == allowed.end())
    {
        throw std::runtime_error(fmt::format("Invalid {}: {}", what, *value));
    }
}
}  // namespace fake_detail

class fake_writer
{
public:
    // ---- registration ----------------------------------------------------------

    void register_node_info(const node_info_t& node) { m_nodes.insert(node.node_id); }

    void register_process_info(const process_info_t& process)
    {
        if(m_processes.count(process.pid) != 0) return;
        require_node(process.node_id);
        m_processes.insert(process.pid);
        m_process_records.push_back(
            { process.ppid, process.pid, fake_detail::to_owned(process.command),
              std::string{ process.environment }, std::string{ process.extdata } });
    }

    void register_agent_info(const agent_info_t& agent)
    {
        auto key = fake_detail::to_key(agent.unique_id);
        if(m_agents.count(key) != 0) return;
        require_node(agent.node_id);
        require_process(agent.process_id);
        fake_detail::require_allowed(agent.unique_id.agent_type, k_agent_types,
                                     "agent type");
        m_agents.insert(key);
        m_agent_records.push_back({ key, agent.absolute_index, agent.logical_index,
                                    fake_detail::to_owned(agent.name),
                                    fake_detail::to_owned(agent.product_name),
                                    std::string{ agent.extdata } });
    }

    void register_pmc_info(const pmc_info_t& pmc)
    {
        auto key = fake_detail::to_key(pmc.unique_id);
        if(m_pmcs.count(key) != 0) return;
        require_node(pmc.node_id);
        require_process(pmc.process_id);
        fake_detail::validate_optional(m_agents, key.agent, "Agent", "agent_id");
        fake_detail::require_allowed(pmc.target_arch, k_agent_types, "PMC target_arch");
        m_pmcs.insert(key);
        m_pmc_records.push_back(
            { key, fake_detail::to_owned(pmc.target_arch), std::string{ pmc.symbol },
              fake_detail::to_owned(pmc.description), fake_detail::to_owned(pmc.units),
              fake_detail::to_owned(pmc.value_type) });
    }

    void register_thread_info(const thread_info_t& thread)
    {
        if(m_threads.count(thread.thread_id) != 0) return;
        require_node(thread.node_id);
        require_process(thread.process_id);
        m_threads.insert(thread.thread_id);
    }

    void register_stream_info(const stream_info_t& stream)
    {
        if(m_streams.count(stream.stream_id) != 0) return;
        require_node(stream.node_id);
        require_process(stream.process_id);
        m_streams.insert(stream.stream_id);
    }

    void register_queue_info(const queue_info_t& queue)
    {
        if(m_queues.count(queue.queue_id) != 0) return;
        require_node(queue.node_id);
        require_process(queue.process_id);
        m_queues.insert(queue.queue_id);
    }

    void register_code_object_info(const code_object_info_t& code_object)
    {
        if(m_code_objects.count(code_object.id) != 0) return;
        require_node(code_object.node_id);
        require_process(code_object.process_id);
        fake_detail::validate_optional(
            m_agents, fake_detail::to_key(code_object.agent_id), "Agent", "agent_id");
        m_code_objects.insert(code_object.id);
    }

    void register_kernel_symbol_info(const kernel_symbol_info_t& kernel_symbol)
    {
        if(m_kernel_symbols.count(kernel_symbol.id) != 0) return;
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
        if(m_tracks.count(key) != 0) return;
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
        fake_detail::require(m_threads, env.thread_id, "Thread", "thread_id");
        if(!region.event && !region.args.empty())
        {
            throw std::runtime_error(fmt::format(
                "Writing args require providing event data for correlation: name: {}",
                region.name));
        }

        region_record record{ std::string{ region.name },
                              fake_detail::category_of(region.event),
                              region.event ? std::string{ region.event->extdata } : "",
                              region.start_timestamp,
                              region.end_timestamp,
                              *env.thread_id,
                              fake_detail::to_owned(env.track_name),
                              {} };
        if(region.event)
        {
            for(const auto& arg : region.args)
            {
                if(arg.type.empty() || arg.name.empty())
                {
                    throw std::runtime_error(fmt::format(
                        "Type or name is empty for Arg Data: type: {}, name: {}",
                        arg.type, arg.name));
                }
                record.args.push_back({ arg.position, std::string{ arg.type },
                                        std::string{ arg.name },
                                        fake_detail::to_owned(arg.value) });
            }
        }
        require_env_track(env, region.event.has_value());
        m_regions.push_back(std::move(record));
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
            { std::move(key), fake_detail::category_of(pmc_event.event), pmc_event.value,
              pmc_event.sample.timestamp, std::move(track) });
    }

    void insert_kernel_dispatch_data(const kernel_dispatch_data_t& dispatch,
                                     const trace_environment_t&    env)
    {
        require_node(env.node_id);
        require_process(env.process_id);
        fake_detail::require(m_threads, env.thread_id, "Thread", "thread_id");
        fake_detail::require(m_agents, fake_detail::to_key(env.agent_id), "Agent",
                             "agent_id");
        fake_detail::require(m_queues, env.queue_id, "Queue", "queue_id");
        fake_detail::require(m_streams, env.stream_id, "Stream", "stream_id");
        fake_detail::require(m_kernel_symbols,
                             std::optional<size_t>{ dispatch.kernel_symbol_id },
                             "Kernel symbol", "kernel_symbol_id");
        require_env_track(env, dispatch.event.has_value());
        m_kernel_dispatches.push_back(
            { fake_detail::to_owned(dispatch.name),
              fake_detail::category_of(dispatch.event),
              dispatch.event ? dispatch.event->correlation_id : std::nullopt,
              dispatch.dispatch_id, dispatch.kernel_symbol_id, dispatch.start_timestamp,
              dispatch.end_timestamp, dispatch.workgroup_size_x, dispatch.grid_size_x,
              fake_detail::to_key(*env.agent_id), *env.queue_id, *env.stream_id });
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
        m_memory_copies.push_back(
            { std::string{ copy.name }, fake_detail::category_of(copy.event), copy.size,
              fake_detail::to_key(copy.src_agent_id),
              fake_detail::to_key(copy.dst_agent_id), copy.src_address, copy.dst_address,
              env.stream_id, env.queue_id });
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
        fake_detail::require_allowed(alloc.type, k_alloc_types, "Memory Alloc type");
        fake_detail::require_allowed(alloc.level, k_alloc_levels, "Memory Alloc level");
        require_env_track(env, alloc.event.has_value());
        m_memory_allocs.push_back(
            { fake_detail::to_owned(alloc.type), fake_detail::to_owned(alloc.level),
              fake_detail::category_of(alloc.event), alloc.address, alloc.size,
              fake_detail::to_key(env.agent_id), std::string{ alloc.extdata } });
    }

    void flush_in_memory_data_to_disk() { ++m_flush_count; }

    // ---- recorded state ---------------------------------------------------------

    [[nodiscard]] const std::set<size_t>& nodes() const { return m_nodes; }
    [[nodiscard]] const std::set<size_t>& threads() const { return m_threads; }
    [[nodiscard]] const std::set<size_t>& queues() const { return m_queues; }
    [[nodiscard]] const std::set<size_t>& streams() const { return m_streams; }
    [[nodiscard]] const std::set<size_t>& code_objects() const { return m_code_objects; }
    [[nodiscard]] const std::set<size_t>& kernel_symbols() const
    {
        return m_kernel_symbols;
    }
    [[nodiscard]] const std::set<track_key>&   tracks() const { return m_tracks; }
    [[nodiscard]] const std::set<std::string>& strings() const { return m_strings; }
    [[nodiscard]] const auto& processes() const { return m_process_records; }
    [[nodiscard]] const auto& agents() const { return m_agent_records; }
    [[nodiscard]] const auto& pmc_infos() const { return m_pmc_records; }
    [[nodiscard]] const auto& regions() const { return m_regions; }
    [[nodiscard]] const auto& pmc_events() const { return m_pmc_events; }
    [[nodiscard]] const auto& kernel_dispatches() const { return m_kernel_dispatches; }
    [[nodiscard]] const auto& memory_copies() const { return m_memory_copies; }
    [[nodiscard]] const auto& memory_allocs() const { return m_memory_allocs; }
    [[nodiscard]] size_t      flush_count() const { return m_flush_count; }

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

    // profiler-hub inserts a sample on env.track_name when the row carries an event.
    void require_env_track(const trace_environment_t& env, bool has_event) const
    {
        if(!env.track_name || !has_event) return;
        fake_detail::require(m_tracks,
                             std::optional<track_key>{ track_key{
                                 std::string{ *env.track_name }, env.node_id.value(),
                                 env.process_id, env.thread_id } },
                             "Track", "trace_environment track_name");
    }

    std::set<size_t>      m_nodes;
    std::set<size_t>      m_processes;
    std::set<agent_key>   m_agents;
    std::set<pmc_key>     m_pmcs;
    std::set<size_t>      m_threads;
    std::set<size_t>      m_streams;
    std::set<size_t>      m_queues;
    std::set<size_t>      m_code_objects;
    std::set<size_t>      m_kernel_symbols;
    std::set<track_key>   m_tracks;
    std::set<std::string> m_strings;

    std::vector<process_record>         m_process_records;
    std::vector<agent_record>           m_agent_records;
    std::vector<pmc_info_record>        m_pmc_records;
    std::vector<region_record>          m_regions;
    std::vector<pmc_event_record>       m_pmc_events;
    std::vector<kernel_dispatch_record> m_kernel_dispatches;
    std::vector<memory_copy_record>     m_memory_copies;
    std::vector<memory_alloc_record>    m_memory_allocs;
    size_t                              m_flush_count = 0;
};

}  // namespace rocprofsys::trace_cache::testing::mock_profiler_hub
