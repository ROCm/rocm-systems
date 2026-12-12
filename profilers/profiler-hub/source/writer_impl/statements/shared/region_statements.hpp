// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The statement of the region row. The columns are the same in API v1 and API v2. The
// event of the region differs by version and has its own statement.
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements
{

template <typename Backend>
class region_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using region_statement_func_t = stmt_t<integer_primary_key_t,
                                           integer_foreign_key_t,
                                           integer_foreign_key_t,
                                           integer_foreign_key_t,
                                           uint64_t,
                                           uint64_t,
                                           integer_foreign_key_t,
                                           std::optional<integer_foreign_key_t>,
                                           std::string_view>;

    explicit region_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_region,
                        "rocpd_region",
                        "id",
                        "nid",
                        "pid",
                        "tid",
                        "start",
                        "end",
                        "name_id",
                        "event_id",
                        "extdata");
    }

    region_statements()                                    = delete;
    region_statements(const region_statements&)            = delete;
    region_statements(region_statements&&)                 = delete;
    region_statements& operator=(const region_statements&) = delete;
    region_statements& operator=(region_statements&&)      = delete;

    [[nodiscard]] const region_statement_func_t& region_statement() const
    {
        return m_region;
    }

private:
    region_statement_func_t m_region;
};

using region_statements_t = region_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements
