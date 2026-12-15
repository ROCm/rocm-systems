// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Writes rocpd_gpu_pc_sample, which exists from schema 3.1.0. The code_object_id of a
// sample has no foreign key in the schema (0 means an unknown code object), so the
// writer stores it as given and does not look for the code object.
#pragma once

#include "writer_impl/v2/common_insert_operations.hpp"
#include "writer_impl/writer_context.hpp"

#include "writer_impl/autoincrementer.hpp"
#include "writer_impl/statements/v2/gpu_pc_sample_statements.hpp"
#include <profiler-hub/cpp/writer/api_v2.hpp>

#include <memory>

namespace profiler_hub::writers::v2
{

class gpu_pc_sample_writer
{
public:
    gpu_pc_sample_writer(
        std::shared_ptr<writer_context>                             ctx,
        std::shared_ptr<statements::v2::gpu_pc_sample_statements_t> stmts,
        std::shared_ptr<common_insert_operations>                   common_ops)
    : m_ctx(std::move(ctx))
    , m_stmts(std::move(stmts))
    , m_common_ops(std::move(common_ops))
    {}

    void insert(const api::v2::gpu_pc_sample_data_t& data,
                const api::v2::trace_environment_t&  trace_env)
    {
        auto transaction_block = m_ctx->backend->begin_transaction();

        m_ctx->validator->require_node(trace_env.node_id)
            .require_process(trace_env.process_id)
            .validate_optional_thread(trace_env.thread_id)
            .validate_optional_agent(trace_env.agent_id);

        const auto process_pk =
            m_ctx->validator->resolve_process_key(trace_env.process_id);
        const auto thread_pk =
            m_ctx->validator->resolve_optional_thread_key(trace_env.thread_id);
        const auto agent_pk =
            m_ctx->validator->resolve_optional_agent_key(trace_env.agent_id);

        const auto event_pk = m_common_ops->insert_event(data.event);
        const auto pk       = m_key.get_primary_key_value();

        m_stmts->gpu_pc_sample_statement()(pk,
                                           data.timestamp,
                                           trace_env.node_id.value(),
                                           process_pk,
                                           thread_pk,
                                           agent_pk,
                                           event_pk,
                                           data.dispatch_id,
                                           data.correlation_id,
                                           data.exec_mask,
                                           data.code_object_id,
                                           data.code_object_offset,
                                           data.wave_issued,
                                           data.inst_type,
                                           data.stall_reason,
                                           data.wave_count);

        m_common_ops->maybe_insert_sample(trace_env, data.timestamp, event_pk);
    }

private:
    std::shared_ptr<writer_context>                             m_ctx;
    std::shared_ptr<statements::v2::gpu_pc_sample_statements_t> m_stmts;
    std::shared_ptr<common_insert_operations>                   m_common_ops;

    autoincrementer<primary_key_t> m_key;
};

}  // namespace profiler_hub::writers::v2
