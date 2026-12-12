// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Writes rocpd_disassembly_data, which exists from schema 3.1.0. The schema asks the
// writer to keep one row for each (code_object_id, code_object_offset) of a recording.
// It is an application rule and not a UNIQUE constraint, so this writer keeps it: an
// instruction that has both values and was written before is left as it is. A row
// without one of the two values is always written.
#pragma once

#include "writer_impl/v2/common_insert_operations.hpp"
#include "writer_impl/writer_context.hpp"

#include "debug.hpp"
#include "writer_impl/autoincrementer.hpp"
#include "writer_impl/statements/v2/disassembly_statements.hpp"
#include <profiler-hub/cpp/writer/api_v2.hpp>

#include <cstddef>
#include <memory>
#include <mutex>
#include <set>
#include <utility>

namespace profiler_hub::writers::v2
{

class disassembly_writer
{
public:
    disassembly_writer(std::shared_ptr<writer_context>                           ctx,
                       std::shared_ptr<statements::v2::disassembly_statements_t> stmts)
    : m_ctx(std::move(ctx))
    , m_stmts(std::move(stmts))
    {}

    void insert(const api::v2::disassembly_data_t&  data,
                const api::v2::trace_environment_t& trace_env)
    {
        auto transaction_block = m_ctx->backend->begin_transaction();

        m_ctx->validator->require_node(trace_env.node_id)
            .require_process(trace_env.process_id);

        if(is_duplicate(data))
        {
            LOG_WARNING("Disassembly already written: code_object_id: {}, offset: {}",
                        *data.code_object_id,
                        *data.code_object_offset);
            return;
        }

        const auto process_pk =
            m_ctx->validator->resolve_process_key(trace_env.process_id);
        const auto pk = m_key.get_primary_key_value();

        m_stmts->disassembly_statement()(pk,
                                         trace_env.node_id.value(),
                                         process_pk,
                                         data.code_object_id,
                                         data.code_object_offset,
                                         data.instruction,
                                         data.comment);
    }

private:
    /// True when the instruction was written before. It records the instruction
    /// otherwise.
    bool is_duplicate(const api::v2::disassembly_data_t& data)
    {
        if(!data.code_object_id.has_value() || !data.code_object_offset.has_value())
        {
            return false;
        }
        const std::lock_guard<std::mutex> lock(m_mutex);
        return !m_written.emplace(*data.code_object_id, *data.code_object_offset).second;
    }

    std::shared_ptr<writer_context>                           m_ctx;
    std::shared_ptr<statements::v2::disassembly_statements_t> m_stmts;

    std::mutex                          m_mutex;
    std::set<std::pair<size_t, size_t>> m_written;
    autoincrementer<primary_key_t>      m_key;
};

}  // namespace profiler_hub::writers::v2
