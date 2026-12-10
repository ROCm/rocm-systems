// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Writes a counter reading of API v2. The location of the reading is in the identity of
// the counter, so the reading itself has no xcc, shader_engine or instance. A counter
// with a location gives an SPM (streaming) reading, linked to its sample row.
#pragma once

#include "writers/api_v2/common_insert_operations.hpp"
#include "writers/shared/writer_context.hpp"

#include "writers/api_v2/statements/pmc_event_statements.hpp"

#include <profiler-hub/cpp/writer/api_v2.hpp>

#include <memory>
#include <optional>
#include <stdexcept>

namespace profiler_hub::writers::v2
{

class pmc_event_writer
{
public:
    using stmts_t = statements::v2::pmc_event_statements_t;

    explicit pmc_event_writer(std::shared_ptr<writer_context>           ctx,
                              std::shared_ptr<stmts_t>                  stmts,
                              std::shared_ptr<common_insert_operations> common_ops)
    : m_ctx(std::move(ctx))
    , m_stmts(std::move(stmts))
    , m_common_ops(std::move(common_ops))
    {}

    void insert(const api::v2::pmc_event_data_t&     data,
                const api::v2::pmc_info_unique_id_t& pmc_unique_id)
    {
        auto transaction_block = m_ctx->backend->begin_transaction();

        m_ctx->validator->require_pmc(pmc_unique_id);

        const bool is_spm = pmc_unique_id.location.has_value();

        // An SPM row points at its sample row, so it needs an event to hang it on.
        if(is_spm && !data.event.has_value())
        {
            throw std::runtime_error("SPM PMC event data requires event data");
        }

        const auto pmc_pk = m_ctx->validator->resolve_pmc_key(pmc_unique_id);

        std::optional<primary_key_t> event_pk = std::nullopt;
        if(data.event.has_value())
        {
            event_pk = m_common_ops->insert_event(data.event.value());
        }

        std::optional<primary_key_t> sample_pk = std::nullopt;
        if(event_pk.has_value())
        {
            sample_pk = m_common_ops->insert_sample(data.sample, event_pk.value());
        }

        const auto pk = m_ctx->key_providers->pmc_event_data().get_primary_key_value();

        // sample_id stays NULL for a plain PMC event and is set for an SPM reading.
        m_stmts->pmc_event_statement()(pk,
                                       event_pk,
                                       is_spm ? sample_pk : std::nullopt,
                                       pmc_pk,
                                       data.value,
                                       data.extdata);
    }

private:
    std::shared_ptr<writer_context>           m_ctx;
    std::shared_ptr<stmts_t>                  m_stmts;
    std::shared_ptr<common_insert_operations> m_common_ops;
};

}  // namespace profiler_hub::writers::v2
