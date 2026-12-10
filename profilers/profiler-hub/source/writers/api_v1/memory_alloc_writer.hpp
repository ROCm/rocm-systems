// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writers/api_v1/common_insert_operations.hpp"
#include "writers/shared/writer_context.hpp"

#include "data_storage/schema_version.hpp"
#include "writers/api_v1/statements/memory_alloc_statements.hpp"
#include <profiler-hub/cpp/writer/api_v1.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace profiler_hub::writers::v1
{

class memory_alloc_writer
{
public:
    explicit memory_alloc_writer(
        std::shared_ptr<writer_context>                            ctx,
        std::shared_ptr<statements::v1::memory_alloc_statements_t> stmts,
        std::shared_ptr<common_insert_operations>                  common_ops)
    : m_ctx(std::move(ctx))
    , m_stmts(std::move(stmts))
    , m_common_ops(std::move(common_ops))
    {}

    void insert(const api::v1::memory_alloc_data_t& data,
                const api::v1::trace_environment_t& trace_env)
    {
        auto transaction_block = m_ctx->backend->begin_transaction();

        m_ctx->validator->require_node(trace_env.node_id)
            .require_process(trace_env.process_id)
            .validate_optional_thread(trace_env.thread_id)
            .validate_optional_agent(trace_env.agent_id)
            .validate_optional_queue(trace_env.queue_id)
            .validate_optional_stream(trace_env.stream_id);

        if(data.type.has_value())
        {
            constexpr std::array<std::string_view, 4> allowed_types = {
                "ALLOC", "FREE", "REALLOC", "RECLAIM"
            };
            if(std::find(allowed_types.begin(), allowed_types.end(), data.type.value()) ==
               allowed_types.end())
            {
                throw std::runtime_error(fmt::format(
                    "Invalid type value for Memory Alloc Data: type: {}. Allowed: "
                    "ALLOC, FREE, REALLOC, RECLAIM",
                    data.type.value()));
            }
        }

        if(data.level.has_value())
        {
            constexpr std::array<std::string_view, 3> allowed_levels = { "REAL",
                                                                         "VIRTUAL",
                                                                         "SCRATCH" };
            if(std::find(allowed_levels.begin(),
                         allowed_levels.end(),
                         data.level.value()) == allowed_levels.end())
            {
                throw std::runtime_error(fmt::format(
                    "Invalid level value for Memory Alloc Data: level: {}. Allowed: "
                    "REAL, VIRTUAL, SCRATCH",
                    data.level.value()));
            }
        }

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

        std::optional<primary_key_t> event_pk = std::nullopt;
        if(data.event.has_value())
        {
            event_pk = m_common_ops->insert_event(data.event.value());
        }

        const auto pk = m_ctx->key_providers->memory_alloc_data().get_primary_key_value();

        m_stmts->memory_alloc_statement()(pk,
                                          trace_env.node_id.value(),
                                          process_pk,
                                          thread_pk,
                                          agent_pk,
                                          data.type,
                                          data.level,
                                          data.start_timestamp,
                                          data.end_timestamp,
                                          data.address,
                                          data.size,
                                          queue_pk,
                                          stream_pk,
                                          event_pk,
                                          data.extdata);

        m_common_ops->maybe_insert_sample(trace_env, data.start_timestamp, event_pk);
    }

private:
    std::shared_ptr<writer_context>                            m_ctx;
    std::shared_ptr<statements::v1::memory_alloc_statements_t> m_stmts;
    std::shared_ptr<common_insert_operations>                  m_common_ops;
};

}  // namespace profiler_hub::writers::v1
