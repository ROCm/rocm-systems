// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The counter reading row of API v2. The location is on the counter, so the row has
// no location columns.
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements::v2
{

template <typename Backend>
class pmc_event_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using pmc_event_statement_func_t = stmt_t<integer_primary_key_t,
                                              std::optional<integer_foreign_key_t>,
                                              std::optional<integer_foreign_key_t>,
                                              integer_foreign_key_t,
                                              double,
                                              std::string_view>;

    explicit pmc_event_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_pmc_event,
                        "rocpd_pmc_event",
                        "id",
                        "event_id",
                        "sample_id",
                        "pmc_id",
                        "value",
                        "extdata");
    }

    pmc_event_statements()                                       = delete;
    pmc_event_statements(const pmc_event_statements&)            = delete;
    pmc_event_statements(pmc_event_statements&&)                 = delete;
    pmc_event_statements& operator=(const pmc_event_statements&) = delete;
    pmc_event_statements& operator=(pmc_event_statements&&)      = delete;

    [[nodiscard]] const pmc_event_statement_func_t& pmc_event_statement() const
    {
        return m_pmc_event;
    }

private:
    pmc_event_statement_func_t m_pmc_event;
};

using pmc_event_statements_t = pmc_event_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements::v2
