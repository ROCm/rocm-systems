// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The statements of the rows that hang off an event and are the same in every API
// version: strings, arguments and samples.
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements
{

template <typename Backend>
class support_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using string_statement_func_t = stmt_t<size_t, std::string_view>;

    using arg_statement_func_t = stmt_t<integer_primary_key_t,
                                        integer_foreign_key_t,
                                        size_t,
                                        std::string_view,
                                        std::string_view,
                                        std::optional<std::string_view>,
                                        std::string_view>;

    using sample_statement_func_t = stmt_t<integer_primary_key_t,
                                           integer_foreign_key_t,
                                           uint64_t,
                                           std::optional<integer_foreign_key_t>,
                                           std::string_view>;

    explicit support_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_string, "rocpd_string", "id", "string");
        builder.prepare(m_arg,
                        "rocpd_arg",
                        "id",
                        "event_id",
                        "position",
                        "type",
                        "name",
                        "value",
                        "extdata");
        builder.prepare(m_sample,
                        "rocpd_sample",
                        "id",
                        "track_id",
                        "timestamp",
                        "event_id",
                        "extdata");
    }

    support_statements()                                     = delete;
    support_statements(const support_statements&)            = delete;
    support_statements(support_statements&&)                 = delete;
    support_statements& operator=(const support_statements&) = delete;
    support_statements& operator=(support_statements&&)      = delete;

    [[nodiscard]] const string_statement_func_t& string_statement() const
    {
        return m_string;
    }

    [[nodiscard]] const arg_statement_func_t& arg_statement() const { return m_arg; }

    [[nodiscard]] const sample_statement_func_t& sample_statement() const
    {
        return m_sample;
    }

private:
    string_statement_func_t m_string;
    arg_statement_func_t    m_arg;
    sample_statement_func_t m_sample;
};

using support_statements_t = support_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements
