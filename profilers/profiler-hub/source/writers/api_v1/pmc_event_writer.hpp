// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writers/api_v1/common_insert_operations.hpp"
#include "writers/shared/writer_context.hpp"

#include "data_storage/schema_version.hpp"
#include "writers/api_v1/statements/pmc_event_statements.hpp"
#include <profiler-hub/cpp/writer/api_v1.hpp>

#include <fmt/format.h>

#include <memory>
#include <optional>
#include <stdexcept>

namespace profiler_hub::writers::v1
{

class pmc_event_writer
{
public:
    explicit pmc_event_writer(
        std::shared_ptr<writer_context>                         ctx,
        std::shared_ptr<statements::v1::pmc_event_statements_t> stmts,
        std::shared_ptr<common_insert_operations>               common_ops)
    : m_ctx(std::move(ctx))
    , m_stmts(std::move(stmts))
    , m_common_ops(std::move(common_ops))
    {}

    void insert(const api::v1::pmc_event_data_t&     data,
                const api::v1::pmc_info_unique_id_t& pmc_unique_id)
    {
        auto transaction_block = m_ctx->backend->begin_transaction();

        m_ctx->validator->require_pmc(pmc_unique_id);

        // A location marks an SPM (streaming) sample.
        const bool is_spm = data.xcc.has_value() || data.shader_engine.has_value() ||
                            data.instance.has_value();

        // A reading of a dispatch is stored on the event of the dispatch, so it has no
        // event of its own.
        if(data.dispatch_id.has_value() && data.event.has_value())
        {
            throw std::invalid_argument(
                "PMC event data has a dispatch_id, so it shares the event of the "
                "dispatch and has no event of its own");
        }

        // An SPM row points at its sample row, so it needs an event to hang it on.
        if(is_spm && !data.event.has_value() && !data.dispatch_id.has_value())
        {
            throw std::runtime_error("SPM PMC event data requires event data");
        }

        std::optional<primary_key_t> event_pk = std::nullopt;
        if(data.dispatch_id.has_value())
        {
            const auto found = m_ctx->dispatch_event_keys.find(data.dispatch_id.value());
            if(found == m_ctx->dispatch_event_keys.end())
            {
                throw std::runtime_error(fmt::format(
                    "Kernel dispatch with an event not inserted for PMC Event Data: "
                    "dispatch_id: {}",
                    data.dispatch_id.value()));
            }
            event_pk = found->second;
        }

        const auto pmc_pk = m_ctx->validator->resolve_pmc_key(pmc_unique_id);

        if(data.event.has_value())
        {
            event_pk = m_common_ops->insert_event(data.event.value());
        }

        // A reading that shares the event of a dispatch has a sample row only when it is
        // an SPM reading. A plain one has none.
        std::optional<primary_key_t> sample_pk = std::nullopt;
        if(event_pk.has_value() && (data.event.has_value() || is_spm))
        {
            sample_pk = m_common_ops->insert_sample(data.sample, event_pk.value());
        }

        const auto pk = m_ctx->key_providers->pmc_event_data().get_primary_key_value();

        // sample_id stays NULL for plain PMC events and is set for SPM events.
        const auto sample_id = is_spm ? sample_pk : std::nullopt;
        m_stmts->pmc_event_statement()(pk,
                                       event_pk,
                                       sample_id,
                                       pmc_pk,
                                       data.value,
                                       data.xcc,
                                       data.shader_engine,
                                       data.instance,
                                       data.extdata);
    }

private:
    std::shared_ptr<writer_context>                         m_ctx;
    std::shared_ptr<statements::v1::pmc_event_statements_t> m_stmts;
    std::shared_ptr<common_insert_operations>               m_common_ops;
};

}  // namespace profiler_hub::writers::v1
