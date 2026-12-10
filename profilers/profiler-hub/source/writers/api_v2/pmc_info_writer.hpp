// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Registers a counter of API v2. The location of the counter is in its unique_id and is
// stored on rocpd_info_pmc.
#pragma once

#include "writers/api_v2/common_insert_operations.hpp"
#include "writers/shared/writer_context.hpp"

#include "common/string_conversions.hpp"
#include "debug.hpp"
#include "writers/api_v2/statements/pmc_info_statements.hpp"

#include <profiler-hub/cpp/writer/api_v2.hpp>

#include <fmt/format.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace profiler_hub::writers::v2
{

class pmc_info_writer
{
public:
    using stmts_t = statements::v2::pmc_info_statements_t;

    explicit pmc_info_writer(std::shared_ptr<writer_context> ctx,
                             std::shared_ptr<stmts_t>        stmts)
    : m_ctx(std::move(ctx))
    , m_stmts(std::move(stmts))
    {}

    void register_pmc_info(const api::v2::pmc_info_t& pmc_info)
    {
        auto& pmc_info_utility = m_ctx->registry->pmc_info();
        if(pmc_info_utility.is_entry_registered(get_key(pmc_info)))
        {
            LOG_WARNING("{} already registered", profiler_hub::to_string(pmc_info));
            return;
        }

        m_ctx->validator->require_node(pmc_info.node_id)
            .require_process(pmc_info.process_id)
            .validate_optional_agent(pmc_info.unique_id.agent_id);

        if(pmc_info.target_arch.has_value())
        {
            const std::string_view target_arch{ *pmc_info.target_arch };
            if(target_arch != "CPU" && target_arch != "GPU" && target_arch != "NIC")
            {
                throw std::invalid_argument(
                    fmt::format("Invalid PMC target_arch: {}. Allowed: CPU, GPU, or NIC.",
                                target_arch));
            }
        }

        const auto process_pk =
            m_ctx->validator->resolve_process_key(pmc_info.process_id);
        const auto agent_pk =
            m_ctx->validator->resolve_optional_agent_key(pmc_info.unique_id.agent_id);
        const auto primary_key = m_ctx->key_providers->pmc_info().get_primary_key_value();

        // A counter without a location leaves the location columns NULL.
        const auto& location = pmc_info.unique_id.location;

        m_stmts->pmc_info_statement()(primary_key,
                                      pmc_info.node_id,
                                      process_pk,
                                      agent_pk,
                                      pmc_info.target_arch,
                                      pmc_info.event_code,
                                      pmc_info.instance_id,
                                      pmc_info.unique_id.name,
                                      pmc_info.symbol,
                                      pmc_info.description,
                                      pmc_info.long_description,
                                      pmc_info.component,
                                      pmc_info.units,
                                      pmc_info.value_type,
                                      pmc_info.block,
                                      pmc_info.expression,
                                      pmc_info.is_constant,
                                      pmc_info.is_derived,
                                      pmc_info.extdata,
                                      pmc_info.spm_support,
                                      location ? location->xcc : std::nullopt,
                                      location ? location->shader_engine : std::nullopt,
                                      location ? location->shader_array : std::nullopt,
                                      location ? location->wgp : std::nullopt,
                                      location ? std::make_optional(location->instance)
                                               : std::nullopt);

        pmc_info_utility.emplace_entity(pmc_info.unique_id, primary_key);
        LOG_TRACE("Registered pmc info: {}", profiler_hub::to_string(pmc_info));
    }

private:
    std::shared_ptr<writer_context> m_ctx;
    std::shared_ptr<stmts_t>        m_stmts;
};

}  // namespace profiler_hub::writers::v2
