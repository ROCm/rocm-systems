// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The blob schema row of API v2 (rocpd_info_blob_schema, added in schema 3.1.0).
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements::v2
{

template <typename Backend>
class blob_schema_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using blob_schema_statement_func_t = stmt_t<integer_primary_key_t,
                                                integer_foreign_key_t,
                                                integer_foreign_key_t,
                                                std::string_view,
                                                std::string_view,
                                                std::optional<std::string_view>,
                                                std::optional<std::string_view>,
                                                size_t,
                                                size_t,
                                                size_t,
                                                std::string_view>;

    explicit blob_schema_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_blob_schema,
                        "rocpd_info_blob_schema",
                        "id",
                        "nid",
                        "pid",
                        "name",
                        "source_table",
                        "description",
                        "byte_order",
                        "alignment",
                        "struct_size",
                        "version",
                        "extdata");
    }

    blob_schema_statements()                                         = delete;
    blob_schema_statements(const blob_schema_statements&)            = delete;
    blob_schema_statements(blob_schema_statements&&)                 = delete;
    blob_schema_statements& operator=(const blob_schema_statements&) = delete;
    blob_schema_statements& operator=(blob_schema_statements&&)      = delete;

    [[nodiscard]] const blob_schema_statement_func_t& blob_schema_statement() const
    {
        return m_blob_schema;
    }

private:
    blob_schema_statement_func_t m_blob_schema;
};

using blob_schema_statements_t = blob_schema_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements::v2
