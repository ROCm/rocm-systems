// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The event row of API v2: the event of API v1 plus parent_id (parent_event_id).
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements::v2
{

template <typename Backend>
class event_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using event_statement_func_t = stmt_t<integer_primary_key_t,
                                          std::optional<integer_foreign_key_t>,
                                          std::optional<size_t>,
                                          std::optional<size_t>,
                                          std::optional<size_t>,
                                          std::string_view,
                                          std::string_view,
                                          std::string_view,
                                          std::optional<integer_foreign_key_t>>;

    explicit event_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_event,
                        "rocpd_event",
                        "id",
                        "category_id",
                        "stack_id",
                        "parent_stack_id",
                        "correlation_id",
                        "call_stack",
                        "line_info",
                        "extdata",
                        "parent_id");
    }

    event_statements()                                   = delete;
    event_statements(const event_statements&)            = delete;
    event_statements(event_statements&&)                 = delete;
    event_statements& operator=(const event_statements&) = delete;
    event_statements& operator=(event_statements&&)      = delete;

    [[nodiscard]] const event_statement_func_t& event_statement() const
    {
        return m_event;
    }

private:
    event_statement_func_t m_event;
};

using event_statements_t = event_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements::v2
