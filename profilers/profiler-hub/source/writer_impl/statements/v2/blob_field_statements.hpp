// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The blob field row of API v2 (rocpd_info_blob_field, added in schema 3.1.0).
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements::v2
{

template <typename Backend>
class blob_field_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using blob_field_statement_func_t = stmt_t<integer_primary_key_t,
                                               integer_foreign_key_t,
                                               std::string_view,
                                               size_t,
                                               size_t,
                                               std::string_view,
                                               size_t,
                                               std::optional<std::string_view>,
                                               std::string_view>;

    explicit blob_field_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_blob_field,
                        "rocpd_info_blob_field",
                        "id",
                        "schema_id",
                        "name",
                        "offset",
                        "size",
                        "data_type",
                        "is_signed",
                        "description",
                        "extdata");
    }

    blob_field_statements()                                        = delete;
    blob_field_statements(const blob_field_statements&)            = delete;
    blob_field_statements(blob_field_statements&&)                 = delete;
    blob_field_statements& operator=(const blob_field_statements&) = delete;
    blob_field_statements& operator=(blob_field_statements&&)      = delete;

    [[nodiscard]] const blob_field_statement_func_t& blob_field_statement() const
    {
        return m_blob_field;
    }

private:
    blob_field_statement_func_t m_blob_field;
};

using blob_field_statements_t = blob_field_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements::v2
