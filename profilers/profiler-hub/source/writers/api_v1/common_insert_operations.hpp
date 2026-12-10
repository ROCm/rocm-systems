// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The operations of API v1 that the table writers share. The rows that are the same in
// every version (strings, arguments, samples) are in the base class. The event row is
// the event of API v1.
#pragma once

#include "writers/api_v1/statements/event_statements.hpp"
#include "writers/shared/insert_operations.hpp"

#include "json_serializers.hpp"
#include <profiler-hub/cpp/writer/api_v1.hpp>

#include <memory>
#include <optional>

namespace profiler_hub::writers::v1
{

class common_insert_operations : public insert_operations
{
public:
    common_insert_operations(std::shared_ptr<writer_context>                     ctx,
                             std::shared_ptr<statements::support_statements_t>   support,
                             std::shared_ptr<statements::v1::event_statements_t> event)
    : insert_operations(std::move(ctx), std::move(support))
    , m_event(std::move(event))
    {}

    primary_key_t insert_event(const api::v1::event_data_t& event_data)
    {
        auto& string_info_utility = m_ctx->registry->string_info();

        if(event_data.event_category.has_value() &&
           !string_info_utility.is_entry_registered(event_data.event_category.value()))
        {
            register_string(event_data.event_category.value());
        }

        const auto event_category_pk =
            event_data.event_category.has_value()
                ? std::make_optional(string_info_utility.get_primary_key_value_for_entity(
                      event_data.event_category.value()))
                : std::nullopt;
        const auto pk = m_ctx->key_providers->event_data().get_primary_key_value();

        m_event->event_statement()(
            pk,
            event_category_pk,
            event_data.stack_id,
            event_data.parent_stack_id,
            event_data.correlation_id,
            json_serializers::serialize_call_stack(event_data.call_stack),
            json_serializers::serialize_source_context(event_data.line_info_list),
            event_data.extdata);

        return pk;
    }

private:
    std::shared_ptr<statements::v1::event_statements_t> m_event;
};

}  // namespace profiler_hub::writers::v1
