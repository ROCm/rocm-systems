// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The operations on the rows that are the same in every API version: strings, arguments
// and samples. The common_insert_operations of each API version derive from it and add
// the event row, which differs by version. The version classes are plug-in versions,
// one level under this class.
#pragma once

#include "writer_impl/statements/shared/support_statements.hpp"
#include "writer_impl/writer_context.hpp"

#include "debug.hpp"
#include <profiler-hub/cpp/writer/api_common.hpp>

#include <fmt/format.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace profiler_hub::writers
{

class insert_operations
{
public:
    insert_operations(std::shared_ptr<writer_context>                   ctx,
                      std::shared_ptr<statements::support_statements_t> support)
    : m_ctx(std::move(ctx))
    , m_support(std::move(support))
    {}

    primary_key_t insert_sample(const api::common::sample_data_t& sample_data,
                                const primary_key_t&              event_pk)
    {
        auto& track_info_utility = m_ctx->registry->track_info();

        if(!track_info_utility.is_entry_registered(sample_data.track))
        {
            const auto* const track_name_print_value =
                sample_data.track.name.has_value() ? sample_data.track.name.value().data()
                                                   : "[NULL]";

            throw std::runtime_error(
                fmt::format("Track not registered for Sample Data: track_name: {} "
                            "node_id: {} process_id: {} thread_id: {}",
                            track_name_print_value,
                            sample_data.track.node_id,
                            sample_data.track.process_id.has_value()
                                ? std::to_string(sample_data.track.process_id.value())
                                : "[NULL]",
                            sample_data.track.thread_id.has_value()
                                ? std::to_string(sample_data.track.thread_id.value())
                                : "[NULL]"));
        }

        const auto track_pk =
            track_info_utility.get_primary_key_value_for_entity(sample_data.track);
        const auto pk = m_ctx->key_providers->sample_data().get_primary_key_value();

        m_support->sample_statement()(
            pk, track_pk, sample_data.timestamp, event_pk, sample_data.extdata);

        return pk;
    }

    void insert_arg(const api::common::arg_data_t& arg_data, primary_key_t event_id)
    {
        if(arg_data.type.empty() || arg_data.name.empty())
        {
            throw std::runtime_error(
                fmt::format("Type or name is empty for Arg Data: type: {}, name: {}",
                            arg_data.type,
                            arg_data.name));
        }

        const auto pk = m_ctx->key_providers->arg().get_primary_key_value();

        m_support->arg_statement()(pk,
                                   event_id,
                                   arg_data.position,
                                   arg_data.type,
                                   arg_data.name,
                                   arg_data.value,
                                   arg_data.extdata);
    }

    void register_string(std::string_view str)
    {
        if(str.empty())
        {
            throw std::runtime_error("Trying to register empty string");
        }

        auto& string_info_utility = m_ctx->registry->string_info();

        if(string_info_utility.is_entry_registered(str))
        {
            LOG_WARNING("String already registered: str: {}", str);
            return;
        }

        const std::string str_owned(str);
        const auto pk = m_ctx->key_providers->string_info().get_primary_key_value();
        m_support->string_statement()(pk, str);
        string_info_utility.emplace_entity(str_owned, pk);

        LOG_TRACE("Registered string: {}", str);
    }

    void ensure_string_registered(std::string_view str)
    {
        if(str.empty())
        {
            return;
        }
        auto& string_info_utility = m_ctx->registry->string_info();
        if(!string_info_utility.is_entry_registered(str))
        {
            register_string(str);
        }
    }

    void ensure_optional_string_registered(std::optional<std::string_view> str)
    {
        if(str.has_value())
        {
            ensure_string_registered(str.value());
        }
    }

    void maybe_insert_sample(const api::common::trace_environment_t& trace_env,
                             uint64_t                                timestamp,
                             std::optional<primary_key_t>            event_pk)
    {
        if(trace_env.track_name.has_value() && event_pk.has_value())
        {
            const api::common::track_info_t track_info = {
                trace_env.track_name.value(),
                "{}",
                trace_env.node_id.value(),
                trace_env.process_id.value(),
                trace_env.thread_id.value()
            };
            const api::common::sample_data_t sample_data = { timestamp,
                                                             track_info,
                                                             "{}" };
            insert_sample(sample_data, event_pk.value());
        }
    }

protected:
    std::shared_ptr<writer_context> m_ctx;

private:
    std::shared_ptr<statements::support_statements_t> m_support;
};

}  // namespace profiler_hub::writers
