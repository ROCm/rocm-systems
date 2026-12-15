// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The blob event row of API v2 (rocpd_blob_event, added in schema 3.1.0).
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

#include <cstddef>
#include <span>

namespace profiler_hub::writers::statements::v2
{

template <typename Backend>
class blob_event_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using blob_event_statement_func_t = stmt_t<integer_primary_key_t,
                                               integer_foreign_key_t,
                                               integer_foreign_key_t,
                                               integer_foreign_key_t,
                                               integer_foreign_key_t,
                                               std::span<const std::byte>>;

    explicit blob_event_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_blob_event,
                        "rocpd_blob_event",
                        "id",
                        "nid",
                        "pid",
                        "event_id",
                        "schema_id",
                        "blob");
    }

    blob_event_statements()                                        = delete;
    blob_event_statements(const blob_event_statements&)            = delete;
    blob_event_statements(blob_event_statements&&)                 = delete;
    blob_event_statements& operator=(const blob_event_statements&) = delete;
    blob_event_statements& operator=(blob_event_statements&&)      = delete;

    [[nodiscard]] const blob_event_statement_func_t& blob_event_statement() const
    {
        return m_blob_event;
    }

private:
    blob_event_statement_func_t m_blob_event;
};

using blob_event_statements_t = blob_event_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements::v2
