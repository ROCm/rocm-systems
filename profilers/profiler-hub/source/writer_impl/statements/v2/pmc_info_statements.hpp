// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The counter row of API v2: the row of API v1 plus the location of the counter (xcc,
// shader_engine, shader_array, wgp, instance).
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements::v2
{

template <typename Backend>
class pmc_info_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using pmc_info_statement_func_t = stmt_t<integer_primary_key_t,
                                             integer_foreign_key_t,
                                             integer_foreign_key_t,
                                             std::optional<integer_foreign_key_t>,
                                             std::optional<std::string_view>,
                                             std::optional<size_t>,
                                             std::optional<size_t>,
                                             std::string_view,
                                             std::optional<std::string_view>,
                                             std::optional<std::string_view>,
                                             std::optional<std::string_view>,
                                             std::optional<std::string_view>,
                                             std::optional<std::string_view>,
                                             std::optional<std::string_view>,
                                             std::optional<std::string_view>,
                                             std::optional<std::string_view>,
                                             std::optional<size_t>,
                                             std::optional<size_t>,
                                             std::string_view,
                                             std::optional<size_t>,
                                             std::optional<size_t>,
                                             std::optional<size_t>,
                                             std::optional<size_t>,
                                             std::optional<size_t>,
                                             std::optional<size_t>>;

    explicit pmc_info_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_pmc_info,
                        "rocpd_info_pmc",
                        "id",
                        "nid",
                        "pid",
                        "agent_id",
                        "target_arch",
                        "event_code",
                        "instance_id",
                        "name",
                        "symbol",
                        "description",
                        "long_description",
                        "component",
                        "units",
                        "value_type",
                        "block",
                        "expression",
                        "is_constant",
                        "is_derived",
                        "extdata",
                        "spm_support",
                        "xcc",
                        "shader_engine",
                        "shader_array",
                        "wgp",
                        "instance");
    }

    pmc_info_statements()                                      = delete;
    pmc_info_statements(const pmc_info_statements&)            = delete;
    pmc_info_statements(pmc_info_statements&&)                 = delete;
    pmc_info_statements& operator=(const pmc_info_statements&) = delete;
    pmc_info_statements& operator=(pmc_info_statements&&)      = delete;

    [[nodiscard]] const pmc_info_statement_func_t& pmc_info_statement() const
    {
        return m_pmc_info;
    }

private:
    pmc_info_statement_func_t m_pmc_info;
};

using pmc_info_statements_t = pmc_info_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements::v2
