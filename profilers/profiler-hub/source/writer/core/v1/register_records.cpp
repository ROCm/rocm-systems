// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/core/v1/records.hpp"

#include "writer/core/string_table.hpp"
#include "writer/core/v1/json.hpp"

#include "debug.hpp"

#include <string_view>

namespace profiler_hub::writer
{

using namespace writer_types::v1;

namespace
{

template <typename Key>
[[nodiscard]] bool
is_registered(const entity_map_t<Key>&          entities,
              const Key&                        key,
              [[maybe_unused]] std::string_view name)
{
    if(!entities.contains(key)) return false;
    LOG_WARNING("The {} is already registered", name);
    return true;
}

}  // namespace

void
record(writer_state_t& state, const node_info_t& node)
{
    auto& registry = state.registry();
    if(is_registered(registry.nodes, node.node_id, "node")) return;

    state.storage().insert(node_row_t{
        .id            = node.node_id,
        .hash          = node.hash,
        .machine_id    = node.machine_id,
        .system_name   = node.system_name,
        .hostname      = node.hostname,
        .release       = node.release,
        .version       = node.version,
        .hardware_name = node.hardware_name,
        .domain_name   = node.domain_name,
    });
    registry.nodes.emplace(node.node_id, node.node_id);
}

void
record(writer_state_t& state, const process_info_t& process)
{
    auto& registry = state.registry();
    if(is_registered(registry.processes, process.pid, "process")) return;

    const auto node_id = require(registry.nodes, process.node_id, "node");
    const auto id      = state.next_id<process_row_t>();

    state.storage().insert(process_row_t{
        .id          = id,
        .node_id     = node_id,
        .ppid        = process.ppid,
        .pid         = process.pid,
        .init        = process.init,
        .fini        = process.fini,
        .start       = process.start,
        .end         = process.end,
        .command     = process.command,
        .environment = v1::json_or_empty(process.environment),
        .extdata     = v1::json_or_empty(process.extdata),
    });
    registry.processes.emplace(process.pid, id);
}

void
record(writer_state_t& state, const agent_info_t& agent)
{
    auto&      registry = state.registry();
    const auto key      = v1::to_key(agent.unique_id);
    if(is_registered(registry.agents, key, "agent")) return;

    const auto node_id    = require(registry.nodes, agent.node_id, "node");
    const auto process_id = require(registry.processes, agent.process_id, "process");
    const auto id         = state.next_id<agent_row_t>();

    state.storage().insert(agent_row_t{
        .id             = id,
        .node_id        = node_id,
        .process_id     = process_id,
        .type           = agent.unique_id.agent_type,
        .absolute_index = agent.absolute_index,
        .logical_index  = agent.logical_index,
        .type_index     = agent.unique_id.type_index,
        .uuid           = agent.uuid,
        .name           = agent.name,
        .model_name     = agent.model_name,
        .vendor_name    = agent.vendor_name,
        .product_name   = agent.product_name,
        .user_name      = agent.user_name,
        .extdata        = v1::json_or_empty(agent.extdata),
    });
    registry.agents.emplace(key, id);
}

void
record(writer_state_t& state, const pmc_info_t& pmc)
{
    auto&      registry = state.registry();
    const auto key      = v1::to_key(pmc.unique_id);
    if(is_registered(registry.pmcs, key, "PMC")) return;

    const auto node_id    = require(registry.nodes, pmc.node_id, "node");
    const auto process_id = require(registry.processes, pmc.process_id, "process");
    const auto agent_id   = require_if_set(registry.agents, key.agent, "agent");
    const auto id         = state.next_id<pmc_row_t>();

    state.storage().insert(pmc_row_t{
        .id               = id,
        .node_id          = node_id,
        .process_id       = process_id,
        .agent_id         = agent_id,
        .target_arch      = pmc.target_arch,
        .event_code       = pmc.event_code,
        .instance_id      = pmc.instance_id,
        .name             = pmc.unique_id.name,
        .symbol           = pmc.symbol,
        .description      = pmc.description,
        .long_description = pmc.long_description,
        .component        = pmc.component,
        .units            = pmc.units,
        .value_type       = pmc.value_type,
        .block            = pmc.block,
        .expression       = pmc.expression,
        .is_constant      = pmc.is_constant,
        .is_derived       = pmc.is_derived,
        .extdata          = v1::json_or_empty(pmc.extdata),
    });
    registry.pmcs.emplace(key, id);
}

void
record(writer_state_t& state, const thread_info_t& thread)
{
    auto& registry = state.registry();
    if(is_registered(registry.threads, thread.thread_id, "thread")) return;

    const auto node_id    = require(registry.nodes, thread.node_id, "node");
    const auto process_id = require(registry.processes, thread.process_id, "process");
    const auto id         = state.next_id<thread_row_t>();

    state.storage().insert(thread_row_t{
        .id                = id,
        .node_id           = node_id,
        .parent_process_id = thread.parent_process_id,
        .process_id        = process_id,
        .tid               = thread.thread_id,
        .name              = thread.name,
        .start             = thread.start,
        .end               = thread.end,
        .extdata           = v1::json_or_empty(thread.extdata),
    });
    registry.threads.emplace(thread.thread_id, id);
}

void
record(writer_state_t& state, const stream_info_t& stream)
{
    auto& registry = state.registry();
    if(is_registered(registry.streams, stream.stream_id, "stream")) return;

    const auto node_id    = require(registry.nodes, stream.node_id, "node");
    const auto process_id = require(registry.processes, stream.process_id, "process");
    const auto id         = state.next_id<stream_row_t>();

    state.storage().insert(stream_row_t{
        .id         = id,
        .node_id    = node_id,
        .process_id = process_id,
        .name       = stream.name,
        .extdata    = v1::json_or_empty(stream.extdata),
    });
    registry.streams.emplace(stream.stream_id, id);
}

void
record(writer_state_t& state, const queue_info_t& queue)
{
    auto& registry = state.registry();
    if(is_registered(registry.queues, queue.queue_id, "queue")) return;

    const auto node_id    = require(registry.nodes, queue.node_id, "node");
    const auto process_id = require(registry.processes, queue.process_id, "process");
    const auto id         = state.next_id<queue_row_t>();

    state.storage().insert(queue_row_t{
        .id         = id,
        .node_id    = node_id,
        .process_id = process_id,
        .name       = queue.name,
        .extdata    = v1::json_or_empty(queue.extdata),
    });
    registry.queues.emplace(queue.queue_id, id);
}

void
record(writer_state_t& state, const code_object_info_t& code_object)
{
    auto& registry = state.registry();
    if(is_registered(registry.code_objects, code_object.id, "code object")) return;

    const auto node_id = require(registry.nodes, code_object.node_id, "node");
    const auto process_id =
        require(registry.processes, code_object.process_id, "process");
    const auto agent_id =
        require_if_set(registry.agents, v1::to_key(code_object.agent_id), "agent");

    state.storage().insert(code_object_row_t{
        .id           = code_object.id,
        .node_id      = node_id,
        .process_id   = process_id,
        .agent_id     = agent_id,
        .uri          = code_object.uri,
        .load_base    = code_object.load_base,
        .load_size    = code_object.load_size,
        .load_delta   = code_object.load_delta,
        .storage_type = code_object.storage_type,
        .extdata      = v1::json_or_empty(code_object.extdata),
    });
    registry.code_objects.emplace(code_object.id, code_object.id);
}

void
record(writer_state_t& state, const kernel_symbol_info_t& symbol)
{
    auto& registry = state.registry();
    if(is_registered(registry.kernel_symbols, symbol.id, "kernel symbol")) return;

    const auto node_id    = require(registry.nodes, symbol.node_id, "node");
    const auto process_id = require(registry.processes, symbol.process_id, "process");
    const auto code_object_id =
        require(registry.code_objects, symbol.code_obj_id, "code object");

    state.storage().insert(kernel_symbol_row_t{
        .id                        = symbol.id,
        .node_id                   = node_id,
        .process_id                = process_id,
        .code_object_id            = code_object_id,
        .name                      = symbol.name,
        .display_name              = symbol.display_name,
        .kernel_object             = symbol.kernel_object,
        .kernarg_segment_size      = symbol.kernarg_segment_size,
        .kernarg_segment_alignment = symbol.kernarg_segment_alignment,
        .group_segment_size        = symbol.group_segment_size,
        .private_segment_size      = symbol.private_segment_size,
        .sgpr_count                = symbol.sgpr_count,
        .arch_vgpr_count           = symbol.arch_vgpr_count,
        .accum_vgpr_count          = symbol.accum_vgpr_count,
        .extdata                   = v1::json_or_empty(symbol.extdata),
    });
    registry.kernel_symbols.emplace(symbol.id, symbol.id);
}

void
record(writer_state_t& state, const track_info_t& track)
{
    require_not_empty(track.name, "track name");

    auto&      registry = state.registry();
    const auto key      = v1::to_key(track);
    if(is_registered(registry.tracks, key, "track")) return;

    const auto node_id = require(registry.nodes, track.node_id, "node");
    const auto process_id =
        require_if_set(registry.processes, track.process_id, "process");
    const auto thread_id = require_if_set(registry.threads, track.thread_id, "thread");

    // Without a transaction the string stays even when the track row is refused. That is
    // harmless: it is a valid string that later records find in the cache.
    const auto name_id = intern(state, track.name);
    const auto id      = state.next_id<track_row_t>();

    state.storage().insert(track_row_t{
        .id         = id,
        .node_id    = node_id,
        .process_id = process_id,
        .thread_id  = thread_id,
        .name_id    = name_id,
        .extdata    = v1::json_or_empty(track.extdata),
    });
    registry.tracks.emplace(key, id);
}

}  // namespace profiler_hub::writer
