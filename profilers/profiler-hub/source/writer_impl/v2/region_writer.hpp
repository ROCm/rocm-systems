// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Writes a region of API v2. It differs from API v1 only in the event it carries
// (parent_event_id), which the v2 common_insert_operations stores.
#pragma once

#include "writer_impl/v2/common_insert_operations.hpp"
#include "writer_impl/writer_context.hpp"

#include "writer_impl/statements/shared/region_statements.hpp"

#include <profiler-hub/cpp/writer/api_v2.hpp>

#include <fmt/format.h>

#include <memory>
#include <optional>
#include <stdexcept>

namespace profiler_hub::writers::v2
{

class region_writer
{
public:
    using stmts_t = statements::region_statements_t;

    explicit region_writer(std::shared_ptr<writer_context>           ctx,
                           std::shared_ptr<stmts_t>                  stmts,
                           std::shared_ptr<common_insert_operations> common_ops)
    : m_ctx(std::move(ctx))
    , m_stmts(std::move(stmts))
    , m_common_ops(std::move(common_ops))
    {}

    void insert(const api::v2::region_data_t&       data,
                const api::v2::trace_environment_t& trace_env)
    {
        auto transaction_block = m_ctx->backend->begin_transaction();

        m_ctx->validator->require_node(trace_env.node_id)
            .require_process(trace_env.process_id)
            .require_thread(trace_env.thread_id);

        if(!data.event.has_value() && !data.args.empty())
        {
            throw std::runtime_error(fmt::format(
                "Writing args require providing event data for correlation: name: {}",
                data.name));
        }

        m_common_ops->ensure_string_registered(data.name);

        const auto process_pk =
            m_ctx->validator->resolve_process_key(trace_env.process_id);
        const auto thread_pk = m_ctx->validator->resolve_thread_key(trace_env.thread_id);
        const auto name_pk =
            m_ctx->registry->string_info().get_primary_key_value_for_entity(data.name);

        std::optional<primary_key_t> event_pk = std::nullopt;
        if(data.event.has_value())
        {
            event_pk = m_common_ops->insert_event(data.event.value());
        }

        const auto pk = m_ctx->key_providers->region_data().get_primary_key_value();

        m_stmts->region_statement()(pk,
                                    trace_env.node_id.value(),
                                    process_pk,
                                    thread_pk,
                                    data.start_timestamp,
                                    data.end_timestamp,
                                    name_pk,
                                    event_pk,
                                    data.extdata);

        if(event_pk.has_value())
        {
            for(const auto& arg : data.args)
            {
                m_common_ops->insert_arg(arg, event_pk.value());
            }
        }

        m_common_ops->maybe_insert_sample(trace_env, data.start_timestamp, event_pk);
    }

private:
    std::shared_ptr<writer_context>           m_ctx;
    std::shared_ptr<stmts_t>                  m_stmts;
    std::shared_ptr<common_insert_operations> m_common_ops;
};

}  // namespace profiler_hub::writers::v2
