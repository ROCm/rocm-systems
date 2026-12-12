// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Writes the blob tables of schema 3.1.0: the layout of a blob (rocpd_info_blob_schema),
// the fields of a layout (rocpd_info_blob_field) and the blobs (rocpd_blob_event). The
// three belong together, because a field and a blob name a layout the client registered.
#pragma once

#include "writer_impl/v2/common_insert_operations.hpp"
#include "writer_impl/writer_context.hpp"

#include "debug.hpp"
#include "writer_impl/autoincrementer.hpp"
#include "writer_impl/statements/v2/blob_event_statements.hpp"
#include "writer_impl/statements/v2/blob_field_statements.hpp"
#include "writer_impl/statements/v2/blob_schema_statements.hpp"
#include <profiler-hub/cpp/writer/api_v2.hpp>

#include <fmt/format.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace profiler_hub::writers::v2
{

class blob_writer
{
public:
    blob_writer(std::shared_ptr<writer_context>                           ctx,
                std::shared_ptr<statements::v2::blob_schema_statements_t> schema_stmts,
                std::shared_ptr<statements::v2::blob_field_statements_t>  field_stmts,
                std::shared_ptr<statements::v2::blob_event_statements_t>  event_stmts,
                std::shared_ptr<common_insert_operations>                 common_ops)
    : m_ctx(std::move(ctx))
    , m_schema_stmts(std::move(schema_stmts))
    , m_field_stmts(std::move(field_stmts))
    , m_event_stmts(std::move(event_stmts))
    , m_common_ops(std::move(common_ops))
    {}

    /// The id of the blob schema is chosen by the client and is the row id. A schema
    /// that is registered again is left as it is.
    void register_schema(const api::v2::blob_schema_info_t& data)
    {
        if(data.id > static_cast<size_t>(INT64_MAX))
        {
            throw std::runtime_error(
                fmt::format("Blob schema id {} does not fit a row id", data.id));
        }
        if(data.name.empty() || data.source_table.empty())
        {
            throw std::runtime_error(
                "Blob schema info requires a non-empty name and source_table");
        }
        if(data.byte_order.has_value() && *data.byte_order != "little" &&
           *data.byte_order != "big")
        {
            throw std::invalid_argument(
                fmt::format("Invalid blob schema byte_order: {}. Allowed: little or big.",
                            *data.byte_order));
        }

        if(is_schema_registered(data.id))
        {
            LOG_WARNING("Blob schema already registered: id: {}", data.id);
            return;
        }

        auto transaction_block = m_ctx->backend->begin_transaction();

        m_ctx->validator->require_node(data.node_id).require_process(data.process_id);
        const auto process_pk = m_ctx->validator->resolve_process_key(data.process_id);

        m_schema_stmts->blob_schema_statement()(data.id,
                                                data.node_id,
                                                process_pk,
                                                data.name,
                                                data.source_table,
                                                data.description,
                                                data.byte_order,
                                                data.alignment,
                                                data.struct_size,
                                                data.version,
                                                data.extdata);

        const std::lock_guard<std::mutex> lock(m_mutex);
        m_schemas.insert(data.id);
    }

    void register_field(const api::v2::blob_field_info_t& data)
    {
        if(data.name.empty() || data.data_type.empty())
        {
            throw std::runtime_error(
                "Blob field info requires a non-empty name and data_type");
        }

        auto transaction_block = m_ctx->backend->begin_transaction();

        require_schema(data.schema_id);

        const auto pk = m_field_key.get_primary_key_value();
        m_field_stmts->blob_field_statement()(pk,
                                              data.schema_id,
                                              data.name,
                                              data.offset,
                                              data.size,
                                              data.data_type,
                                              data.is_signed ? size_t{ 1 } : size_t{ 0 },
                                              data.description,
                                              data.extdata);
    }

    void insert_event(const api::v2::blob_event_data_t&   data,
                      const api::v2::trace_environment_t& trace_env)
    {
        auto transaction_block = m_ctx->backend->begin_transaction();

        m_ctx->validator->require_node(trace_env.node_id)
            .require_process(trace_env.process_id);
        require_schema(data.schema_id);

        const auto process_pk =
            m_ctx->validator->resolve_process_key(trace_env.process_id);

        const auto event_pk = m_common_ops->insert_event(data.event);
        const auto pk       = m_event_key.get_primary_key_value();

        m_event_stmts->blob_event_statement()(pk,
                                              trace_env.node_id.value(),
                                              process_pk,
                                              event_pk,
                                              data.schema_id,
                                              data.blob);
    }

private:
    [[nodiscard]] bool is_schema_registered(api::v2::blob_schema_id_t id) const
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        return m_schemas.count(id) > 0;
    }

    void require_schema(api::v2::blob_schema_id_t id) const
    {
        if(!is_schema_registered(id))
        {
            throw std::runtime_error(
                fmt::format("Blob schema not registered: schema_id: {}", id));
        }
    }

    std::shared_ptr<writer_context>                           m_ctx;
    std::shared_ptr<statements::v2::blob_schema_statements_t> m_schema_stmts;
    std::shared_ptr<statements::v2::blob_field_statements_t>  m_field_stmts;
    std::shared_ptr<statements::v2::blob_event_statements_t>  m_event_stmts;
    std::shared_ptr<common_insert_operations>                 m_common_ops;

    // The ids of the blob schemas the client registered. The ids are chosen by the
    // client, so the writer cannot count them.
    mutable std::mutex                            m_mutex;
    std::unordered_set<api::v2::blob_schema_id_t> m_schemas;

    autoincrementer<primary_key_t> m_field_key;
    autoincrementer<primary_key_t> m_event_key;
};

}  // namespace profiler_hub::writers::v2
