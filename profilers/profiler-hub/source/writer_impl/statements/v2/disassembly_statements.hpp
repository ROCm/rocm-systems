// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The disassembly row of API v2 (rocpd_disassembly_data, added in schema 3.1.0).
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements::v2
{

template <typename Backend>
class disassembly_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using disassembly_statement_func_t = stmt_t<integer_primary_key_t,
                                                integer_foreign_key_t,
                                                integer_foreign_key_t,
                                                std::optional<size_t>,
                                                std::optional<size_t>,
                                                std::optional<std::string_view>,
                                                std::optional<std::string_view>>;

    explicit disassembly_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_disassembly,
                        "rocpd_disassembly_data",
                        "id",
                        "nid",
                        "pid",
                        "code_object_id",
                        "code_object_offset",
                        "instruction",
                        "comment");
    }

    disassembly_statements()                                         = delete;
    disassembly_statements(const disassembly_statements&)            = delete;
    disassembly_statements(disassembly_statements&&)                 = delete;
    disassembly_statements& operator=(const disassembly_statements&) = delete;
    disassembly_statements& operator=(disassembly_statements&&)      = delete;

    [[nodiscard]] const disassembly_statement_func_t& disassembly_statement() const
    {
        return m_disassembly;
    }

private:
    disassembly_statement_func_t m_disassembly;
};

using disassembly_statements_t = disassembly_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements::v2
