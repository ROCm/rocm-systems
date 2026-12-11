// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer_impl/v1/common_insert_operations.hpp"
#include "writer_impl/writer_context.hpp"

#include "data_storage/schema_version.hpp"
#include "writer_impl/statements/shared/hip_event_statements.hpp"
#include <profiler-hub/cpp/writer/api_v1.hpp>

#include <memory>
#include <optional>
#include <stdexcept>

namespace profiler_hub::writers::v1
{

// Writes rocpd_hip_event, which exists from schema 3.0.4.
class hip_event_writer
{
public:
    explicit hip_event_writer(std::shared_ptr<writer_context>                     ctx,
                              std::shared_ptr<statements::hip_event_statements_t> stmts,
                              std::shared_ptr<common_insert_operations> common_ops)
    : m_ctx(std::move(ctx))
    , m_stmts(std::move(stmts))
    , m_common_ops(std::move(common_ops))
    {}

    void insert(const api::v1::hip_event_data_t&    data,
                const api::v1::trace_environment_t& trace_env)
    {
        if(data.name.empty())
        {
            throw std::runtime_error("HIP event data requires a non-empty name");
        }

        auto transaction_block = m_ctx->backend->begin_transaction();

        m_ctx->validator->require_node(trace_env.node_id)
            .require_process(trace_env.process_id)
            .validate_optional_thread(trace_env.thread_id)
            .validate_optional_agent(trace_env.agent_id)
            .validate_optional_queue(trace_env.queue_id)
            .validate_optional_stream(trace_env.stream_id)
            .validate_optional_queue(data.source_queue_id);

        m_common_ops->ensure_string_registered(data.name);

        const auto process_pk =
            m_ctx->validator->resolve_process_key(trace_env.process_id);
        const auto thread_pk =
            m_ctx->validator->resolve_optional_thread_key(trace_env.thread_id);
        const auto agent_pk =
            m_ctx->validator->resolve_optional_agent_key(trace_env.agent_id);
        const auto queue_pk =
            m_ctx->validator->resolve_optional_queue_key(trace_env.queue_id);
        const auto stream_pk =
            m_ctx->validator->resolve_optional_stream_key(trace_env.stream_id);
        const auto source_queue_pk =
            m_ctx->validator->resolve_optional_queue_key(data.source_queue_id);
        const auto name_pk =
            m_ctx->registry->string_info().get_primary_key_value_for_entity(data.name);

        std::optional<primary_key_t> event_pk = std::nullopt;
        if(data.event.has_value())
        {
            event_pk = m_common_ops->insert_event(data.event.value());
        }

        const auto pk = m_ctx->key_providers->hip_event_data().get_primary_key_value();

        m_stmts->hip_event_statement()(pk,
                                       trace_env.node_id.value(),
                                       process_pk,
                                       thread_pk,
                                       data.start_timestamp,
                                       data.end_timestamp,
                                       name_pk,
                                       agent_pk,
                                       queue_pk,
                                       stream_pk,
                                       data.hip_event_handle,
                                       source_queue_pk,
                                       event_pk,
                                       data.extdata);

        m_common_ops->maybe_insert_sample(trace_env, data.start_timestamp, event_pk);
    }

private:
    std::shared_ptr<writer_context>                     m_ctx;
    std::shared_ptr<statements::hip_event_statements_t> m_stmts;
    std::shared_ptr<common_insert_operations>           m_common_ops;
};

}  // namespace profiler_hub::writers::v1
