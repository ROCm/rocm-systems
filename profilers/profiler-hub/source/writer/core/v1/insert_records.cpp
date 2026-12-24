// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/core/v1/records.hpp"

#include "writer/core/string_table.hpp"
#include "writer/core/v1/json.hpp"

#include <stdexcept>
#include <string>

namespace profiler_hub::writer
{

using namespace writer_types::v1;

namespace v1
{

agent_key_t
to_key(const agent_unique_id_t& agent)
{
    return { .type       = std::optional<std::string>{ agent.agent_type },
             .type_index = agent.type_index };
}

std::optional<agent_key_t>
to_key(const std::optional<agent_unique_id_t>& agent)
{
    if(!agent.has_value()) return std::nullopt;
    return to_key(*agent);
}

pmc_key_t
to_key(const pmc_info_unique_id_t& pmc)
{
    return { .name = std::string{ pmc.name }, .agent = to_key(pmc.agent_id) };
}

track_key_t
to_key(const track_info_t& track)
{
    return { .name       = std::optional<std::string>{ track.name },
             .node_id    = track.node_id,
             .process_id = track.process_id,
             .thread_id  = track.thread_id };
}

void
check_event(const std::optional<event_data_t>& event)
{
    if(!event.has_value()) return;
    require_not_empty(event->event_category, "event category");
}

void
check_args(const std::vector<arg_data_t>& args, bool has_event)
{
    if(!args.empty() && !has_event)
    {
        throw std::invalid_argument("Args require an event they belong to");
    }
    for(const auto& arg : args)
    {
        require_not_empty(arg.type, "arg type");
        require_not_empty(arg.name, "arg name");
    }
}

std::optional<row_id_t>
find_sample_track(const registry_t&          registry,
                  const trace_environment_t& environment,
                  bool                       has_event)
{
    if(!environment.track_name.has_value()) return std::nullopt;
    if(!environment.thread_id.has_value())
    {
        throw std::invalid_argument("A track_name requires a thread_id");
    }
    if(!has_event) return std::nullopt;

    const track_key_t key{ .name       = std::string{ *environment.track_name },
                           .node_id    = environment.node_id.value(),
                           .process_id = environment.process_id,
                           .thread_id  = environment.thread_id };
    return require(registry.tracks, key, "track");
}

std::optional<row_id_t>
store_event(writer_state_t& state, const std::optional<event_data_t>& event)
{
    if(!event.has_value()) return std::nullopt;

    const auto category_id = intern(state, event->event_category);
    const auto call_stack  = serialize_call_stack(event->call_stack);
    const auto line_info   = serialize_source_context(event->line_info_list);
    const auto id          = state.next_id<event_row_t>();

    state.storage().insert(event_row_t{
        .id              = id,
        .category_id     = category_id,
        .stack_id        = event->stack_id,
        .parent_stack_id = event->parent_stack_id,
        .correlation_id  = event->correlation_id,
        .call_stack      = call_stack,
        .line_info       = line_info,
        .extdata         = v1::json_or_empty(event->extdata),
    });
    return id;
}

void
store_args(writer_state_t&                state,
           const std::vector<arg_data_t>& args,
           const std::optional<row_id_t>& event_id)
{
    if(!event_id.has_value()) return;
    for(const auto& arg : args)
    {
        state.storage().insert(arg_row_t{
            .id       = state.next_id<arg_row_t>(),
            .event_id = *event_id,
            .position = arg.position,
            .type     = arg.type,
            .name     = arg.name,
            .value    = arg.value,
            .extdata  = v1::json_or_empty(arg.extdata),
        });
    }
}

void
store_sample(writer_state_t&                state,
             const std::optional<row_id_t>& track_id,
             const std::optional<row_id_t>& event_id,
             timestamp_ns_t                 timestamp)
{
    if(!track_id.has_value() || !event_id.has_value()) return;
    state.storage().insert(sample_row_t{
        .id        = state.next_id<sample_row_t>(),
        .track_id  = *track_id,
        .timestamp = timestamp,
        .event_id  = *event_id,
        .extdata   = empty_json,
    });
}

}  // namespace v1

void
record(writer_state_t&            state,
       const region_data_t&       region,
       const trace_environment_t& environment)
{
    const auto& registry = state.registry();
    const auto  node_id  = require(registry.nodes, environment.node_id, "node");
    const auto  process_id =
        require(registry.processes, environment.process_id, "process");
    const auto thread_id = require(registry.threads, environment.thread_id, "thread");
    require_not_empty(region.name, "region name");
    v1::check_event(region.event);
    v1::check_args(region.args, region.event.has_value());
    const auto sample_track_id =
        v1::find_sample_track(registry, environment, region.event.has_value());

    auto       transaction = state.begin_insert();
    const auto name_id     = intern(state, region.name);
    const auto event_id    = v1::store_event(state, region.event);
    state.storage().insert(region_row_t{
        .id         = state.next_id<region_row_t>(),
        .node_id    = node_id,
        .process_id = process_id,
        .thread_id  = thread_id,
        .start      = region.start_timestamp,
        .end        = region.end_timestamp,
        .name_id    = name_id,
        .event_id   = event_id,
        .extdata    = v1::json_or_empty(region.extdata),
    });
    v1::store_args(state, region.args, event_id);
    v1::store_sample(state, sample_track_id, event_id, region.start_timestamp);
    transaction.commit();
}

void
record(writer_state_t&             state,
       const pmc_event_data_t&     pmc_event,
       const pmc_info_unique_id_t& pmc_id)
{
    const auto& registry   = state.registry();
    const auto  pmc_row_id = require(registry.pmcs, v1::to_key(pmc_id), "PMC");
    v1::check_event(pmc_event.event);
    std::optional<row_id_t> track_id;
    if(pmc_event.event.has_value())
    {
        track_id = require(registry.tracks, v1::to_key(pmc_event.sample.track), "track");
    }

    auto       transaction = state.begin_insert();
    const auto event_id    = v1::store_event(state, pmc_event.event);
    state.storage().insert(pmc_event_row_t{
        .id       = state.next_id<pmc_event_row_t>(),
        .event_id = event_id,
        .pmc_id   = pmc_row_id,
        .value    = pmc_event.value,
        .extdata  = v1::json_or_empty(pmc_event.extdata),
    });
    if(event_id.has_value())
    {
        // Unlike the sample of the other inserts, this one comes from the client.
        state.storage().insert(sample_row_t{
            .id        = state.next_id<sample_row_t>(),
            .track_id  = *track_id,
            .timestamp = pmc_event.sample.timestamp,
            .event_id  = *event_id,
            .extdata   = v1::json_or_empty(pmc_event.sample.extdata),
        });
    }
    transaction.commit();
}

void
record(writer_state_t&               state,
       const kernel_dispatch_data_t& dispatch,
       const trace_environment_t&    environment)
{
    const auto& registry = state.registry();
    const auto  node_id  = require(registry.nodes, environment.node_id, "node");
    const auto  process_id =
        require(registry.processes, environment.process_id, "process");
    const auto thread_id = require(registry.threads, environment.thread_id, "thread");
    const auto agent_id =
        require(registry.agents, v1::to_key(environment.agent_id), "agent");
    const auto queue_id  = require(registry.queues, environment.queue_id, "queue");
    const auto stream_id = require(registry.streams, environment.stream_id, "stream");
    const auto kernel_id =
        require(registry.kernel_symbols, dispatch.kernel_symbol_id, "kernel symbol");
    require_not_empty(dispatch.name, "kernel dispatch name");
    v1::check_event(dispatch.event);
    const auto sample_track_id =
        v1::find_sample_track(registry, environment, dispatch.event.has_value());

    auto       transaction = state.begin_insert();
    const auto name_id     = intern(state, dispatch.name);
    const auto event_id    = v1::store_event(state, dispatch.event);
    state.storage().insert(kernel_dispatch_row_t{
        .id                   = state.next_id<kernel_dispatch_row_t>(),
        .node_id              = node_id,
        .process_id           = process_id,
        .thread_id            = thread_id,
        .agent_id             = agent_id,
        .kernel_id            = kernel_id,
        .dispatch_id          = dispatch.dispatch_id,
        .queue_id             = queue_id,
        .stream_id            = stream_id,
        .start                = dispatch.start_timestamp,
        .end                  = dispatch.end_timestamp,
        .private_segment_size = dispatch.private_segment_size,
        .group_segment_size   = dispatch.group_segment_size,
        .workgroup_size_x     = dispatch.workgroup_size_x,
        .workgroup_size_y     = dispatch.workgroup_size_y,
        .workgroup_size_z     = dispatch.workgroup_size_z,
        .grid_size_x          = dispatch.grid_size_x,
        .grid_size_y          = dispatch.grid_size_y,
        .grid_size_z          = dispatch.grid_size_z,
        .region_name_id       = name_id,
        .event_id             = event_id,
        .extdata              = v1::json_or_empty(dispatch.extdata),
    });
    v1::store_sample(state, sample_track_id, event_id, dispatch.start_timestamp);
    transaction.commit();
}

void
record(writer_state_t&            state,
       const memory_copy_data_t&  copy,
       const trace_environment_t& environment)
{
    const auto& registry = state.registry();
    const auto  node_id  = require(registry.nodes, environment.node_id, "node");
    const auto  process_id =
        require(registry.processes, environment.process_id, "process");
    const auto thread_id =
        require_if_set(registry.threads, environment.thread_id, "thread");
    const auto src_agent_id =
        require_if_set(registry.agents, v1::to_key(copy.src_agent_id), "source agent");
    const auto dst_agent_id = require_if_set(
        registry.agents, v1::to_key(copy.dst_agent_id), "destination agent");
    const auto queue_id = require_if_set(registry.queues, environment.queue_id, "queue");
    const auto stream_id =
        require_if_set(registry.streams, environment.stream_id, "stream");
    require_not_empty(copy.name, "memory copy name");
    require_not_empty(copy.region_name, "memory copy region_name");
    v1::check_event(copy.event);
    const auto sample_track_id =
        v1::find_sample_track(registry, environment, copy.event.has_value());

    auto       transaction    = state.begin_insert();
    const auto name_id        = intern(state, copy.name);
    const auto region_name_id = intern(state, copy.region_name);
    const auto event_id       = v1::store_event(state, copy.event);
    state.storage().insert(memory_copy_row_t{
        .id             = state.next_id<memory_copy_row_t>(),
        .node_id        = node_id,
        .process_id     = process_id,
        .thread_id      = thread_id,
        .start          = copy.start_timestamp,
        .end            = copy.end_timestamp,
        .name_id        = name_id,
        .dst_agent_id   = dst_agent_id,
        .dst_address    = copy.dst_address,
        .src_agent_id   = src_agent_id,
        .src_address    = copy.src_address,
        .size           = copy.size,
        .queue_id       = queue_id,
        .stream_id      = stream_id,
        .region_name_id = region_name_id,
        .event_id       = event_id,
        .extdata        = v1::json_or_empty(copy.extdata),
    });
    v1::store_sample(state, sample_track_id, event_id, copy.start_timestamp);
    transaction.commit();
}

void
record(writer_state_t&            state,
       const memory_alloc_data_t& alloc,
       const trace_environment_t& environment)
{
    const auto& registry = state.registry();
    const auto  node_id  = require(registry.nodes, environment.node_id, "node");
    const auto  process_id =
        require(registry.processes, environment.process_id, "process");
    const auto thread_id =
        require_if_set(registry.threads, environment.thread_id, "thread");
    const auto agent_id =
        require_if_set(registry.agents, v1::to_key(environment.agent_id), "agent");
    const auto queue_id = require_if_set(registry.queues, environment.queue_id, "queue");
    const auto stream_id =
        require_if_set(registry.streams, environment.stream_id, "stream");
    v1::check_event(alloc.event);
    const auto sample_track_id =
        v1::find_sample_track(registry, environment, alloc.event.has_value());

    auto       transaction = state.begin_insert();
    const auto event_id    = v1::store_event(state, alloc.event);
    state.storage().insert(memory_alloc_row_t{
        .id         = state.next_id<memory_alloc_row_t>(),
        .node_id    = node_id,
        .process_id = process_id,
        .thread_id  = thread_id,
        .agent_id   = agent_id,
        .type       = alloc.type,
        .level      = alloc.level,
        .start      = alloc.start_timestamp,
        .end        = alloc.end_timestamp,
        .address    = alloc.address,
        .size       = alloc.size,
        .queue_id   = queue_id,
        .stream_id  = stream_id,
        .event_id   = event_id,
        .extdata    = v1::json_or_empty(alloc.extdata),
    });
    v1::store_sample(state, sample_track_id, event_id, alloc.start_timestamp);
    transaction.commit();
}

}  // namespace profiler_hub::writer
