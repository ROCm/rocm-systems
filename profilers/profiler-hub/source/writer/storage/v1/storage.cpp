// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/storage/v1/storage.hpp"

#include "schema/embedded_schema.hpp"
#include "writer/storage/schema.hpp"
#include "writer/storage/v1/insert_sql.hpp"

#include "debug.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <exception>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace profiler_hub::writer::v1
{

namespace
{

static_assert(std::ranges::any_of(rocpd::data_storage::schema::k_embedded_schemas,
                                  [](const auto& schema) {
                                      constexpr auto version = insert_sql.schema_version;
                                      return schema.major == version.major &&
                                             schema.minor == version.minor &&
                                             schema.patch == version.patch;
                                  }),
              "The SDK catalog must contain the schema selected by writer API v1");

/**
 * Checks a value the schema restricts with a CHECK constraint, so the message names the
 * allowed values. NULL is always allowed.
 */
void
require_allowed(const std::optional<std::string_view>&  value,
                std::initializer_list<std::string_view> allowed,
                std::string_view                        name)
{
    if(!value.has_value()) return;
    if(std::find(allowed.begin(), allowed.end(), *value) != allowed.end()) return;
    throw std::invalid_argument(fmt::format(
        "Invalid {} '{}'. Allowed: {}", name, *value, fmt::join(allowed, ", ")));
}

}  // namespace

storage_t::storage_t(std::string                 path,
                     std::unique_ptr<database_t> database,
                     const trace_id_t&           id)
: storage_t{ std::move(path), std::move(database), id, insert_sql }
{}

storage_t::storage_t(std::string                 path,
                     std::unique_ptr<database_t> database,
                     const trace_id_t&           id,
                     const insert_sql_t&         sql)
: m_path{ std::move(path) }
, m_database{ std::move(database) }
{
    create_schema(*m_database, sql.schema_version, id);

    const auto prepare = [&](const char* text) {
        return m_database->prepare(substitute_placeholders(text, id, sql.schema_version));
    };
    m_statements = {
        .begin           = m_database->prepare("BEGIN"),
        .commit          = m_database->prepare("COMMIT"),
        .rollback        = m_database->prepare("ROLLBACK"),
        .string          = prepare(sql.string),
        .node            = prepare(sql.node),
        .process         = prepare(sql.process),
        .thread          = prepare(sql.thread),
        .agent           = prepare(sql.agent),
        .pmc             = prepare(sql.pmc),
        .stream          = prepare(sql.stream),
        .queue           = prepare(sql.queue),
        .code_object     = prepare(sql.code_object),
        .kernel_symbol   = prepare(sql.kernel_symbol),
        .track           = prepare(sql.track),
        .event           = prepare(sql.event),
        .arg             = prepare(sql.arg),
        .pmc_event       = prepare(sql.pmc_event),
        .region          = prepare(sql.region),
        .sample          = prepare(sql.sample),
        .kernel_dispatch = prepare(sql.kernel_dispatch),
        .memory_copy     = prepare(sql.memory_copy),
        .memory_alloc    = prepare(sql.memory_alloc),
    };
}

void
storage_t::insert(const string_row_t& row)
{
    run(m_statements.string, row.id, row.string);
}

void
storage_t::insert(const node_row_t& row)
{
    run(m_statements.node,
        row.id,
        row.hash,
        row.machine_id,
        row.system_name,
        row.hostname,
        row.release,
        row.version,
        row.hardware_name,
        row.domain_name);
}

void
storage_t::insert(const process_row_t& row)
{
    run(m_statements.process,
        row.id,
        row.node_id,
        row.ppid,
        row.pid,
        row.init,
        row.fini,
        row.start,
        row.end,
        row.command,
        row.environment,
        row.extdata);
}

void
storage_t::insert(const thread_row_t& row)
{
    run(m_statements.thread,
        row.id,
        row.node_id,
        row.parent_process_id,
        row.process_id,
        row.tid,
        row.name,
        row.start,
        row.end,
        row.extdata);
}

void
storage_t::insert(const agent_row_t& row)
{
    require_allowed(row.type, { "CPU", "GPU", "NIC" }, "agent type");
    run(m_statements.agent,
        row.id,
        row.node_id,
        row.process_id,
        row.type,
        row.absolute_index,
        row.logical_index,
        row.type_index,
        row.uuid,
        row.name,
        row.model_name,
        row.vendor_name,
        row.product_name,
        row.user_name,
        row.extdata);
}

void
storage_t::insert(const pmc_row_t& row)
{
    require_allowed(row.target_arch, { "CPU", "GPU", "NIC" }, "PMC target_arch");
    require_allowed(row.value_type, { "ABS", "ACCUM", "RELATIVE" }, "PMC value_type");
    run(m_statements.pmc,
        row.id,
        row.node_id,
        row.process_id,
        row.agent_id,
        row.target_arch,
        row.event_code,
        row.instance_id,
        row.name,
        row.symbol,
        row.description,
        row.long_description,
        row.component,
        row.units,
        row.value_type,
        row.block,
        row.expression,
        row.is_constant,
        row.is_derived,
        row.extdata);
}

void
storage_t::insert(const stream_row_t& row)
{
    run(m_statements.stream, row.id, row.node_id, row.process_id, row.name, row.extdata);
}

void
storage_t::insert(const queue_row_t& row)
{
    run(m_statements.queue, row.id, row.node_id, row.process_id, row.name, row.extdata);
}

void
storage_t::insert(const code_object_row_t& row)
{
    require_allowed(row.storage_type, { "FILE", "MEMORY" }, "code object storage_type");
    run(m_statements.code_object,
        row.id,
        row.node_id,
        row.process_id,
        row.agent_id,
        row.uri,
        row.load_base,
        row.load_size,
        row.load_delta,
        row.storage_type,
        row.extdata);
}

void
storage_t::insert(const kernel_symbol_row_t& row)
{
    run(m_statements.kernel_symbol,
        row.id,
        row.node_id,
        row.process_id,
        row.code_object_id,
        row.name,
        row.display_name,
        row.kernel_object,
        row.kernarg_segment_size,
        row.kernarg_segment_alignment,
        row.group_segment_size,
        row.private_segment_size,
        row.sgpr_count,
        row.arch_vgpr_count,
        row.accum_vgpr_count,
        row.extdata);
}

void
storage_t::insert(const track_row_t& row)
{
    run(m_statements.track,
        row.id,
        row.node_id,
        row.process_id,
        row.thread_id,
        row.name_id,
        row.extdata);
}

void
storage_t::insert(const event_row_t& row)
{
    run(m_statements.event,
        row.id,
        row.category_id,
        row.stack_id,
        row.parent_stack_id,
        row.correlation_id,
        row.call_stack,
        row.line_info,
        row.extdata);
}

void
storage_t::insert(const arg_row_t& row)
{
    run(m_statements.arg,
        row.id,
        row.event_id,
        row.position,
        row.type,
        row.name,
        row.value,
        row.extdata);
}

void
storage_t::insert(const pmc_event_row_t& row)
{
    run(m_statements.pmc_event, row.id, row.event_id, row.pmc_id, row.value, row.extdata);
}

void
storage_t::insert(const region_row_t& row)
{
    run(m_statements.region,
        row.id,
        row.node_id,
        row.process_id,
        row.thread_id,
        row.start,
        row.end,
        row.name_id,
        row.event_id,
        row.extdata);
}

void
storage_t::insert(const sample_row_t& row)
{
    run(m_statements.sample,
        row.id,
        row.track_id,
        row.timestamp,
        row.event_id,
        row.extdata);
}

void
storage_t::insert(const kernel_dispatch_row_t& row)
{
    run(m_statements.kernel_dispatch,
        row.id,
        row.node_id,
        row.process_id,
        row.thread_id,
        row.agent_id,
        row.kernel_id,
        row.dispatch_id,
        row.queue_id,
        row.stream_id,
        row.start,
        row.end,
        row.private_segment_size,
        row.group_segment_size,
        row.workgroup_size_x,
        row.workgroup_size_y,
        row.workgroup_size_z,
        row.grid_size_x,
        row.grid_size_y,
        row.grid_size_z,
        row.region_name_id,
        row.event_id,
        row.extdata);
}

void
storage_t::insert(const memory_copy_row_t& row)
{
    run(m_statements.memory_copy,
        row.id,
        row.node_id,
        row.process_id,
        row.thread_id,
        row.start,
        row.end,
        row.name_id,
        row.dst_agent_id,
        row.dst_address,
        row.src_agent_id,
        row.src_address,
        row.size,
        row.queue_id,
        row.stream_id,
        row.region_name_id,
        row.event_id,
        row.extdata);
}

void
storage_t::insert(const memory_alloc_row_t& row)
{
    require_allowed(
        row.type, { "ALLOC", "FREE", "REALLOC", "RECLAIM" }, "memory alloc type");
    require_allowed(row.level, { "REAL", "VIRTUAL", "SCRATCH" }, "memory alloc level");
    run(m_statements.memory_alloc,
        row.id,
        row.node_id,
        row.process_id,
        row.thread_id,
        row.agent_id,
        row.type,
        row.level,
        row.start,
        row.end,
        row.address,
        row.size,
        row.queue_id,
        row.stream_id,
        row.event_id,
        row.extdata);
}

void
storage_t::begin()
{
    run(m_statements.begin);
}

void
storage_t::commit()
{
    run(m_statements.commit);
}

bool
storage_t::rollback() noexcept
{
    try
    {
        run(m_statements.rollback);
        return true;
    } catch([[maybe_unused]] const std::exception& error)
    {
        LOG_ERROR("Failed to roll back an insert: {}", error.what());
        return false;
    }
}

void
storage_t::flush()
{
    m_database->backup_to(m_path);
}

std::unique_ptr<writer::storage_t>
make_storage(std::string path, std::unique_ptr<database_t> database, const trace_id_t& id)
{
    return std::make_unique<storage_t>(std::move(path), std::move(database), id);
}

}  // namespace profiler_hub::writer::v1
