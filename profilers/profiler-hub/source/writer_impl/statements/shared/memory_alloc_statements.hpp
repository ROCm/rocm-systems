// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The memory allocation row, the same in schema 3.0.4 and 3.1.1.
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements
{

template <typename Backend>
class memory_alloc_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using memory_alloc_statement_func_t = stmt_t<integer_primary_key_t,
                                                 integer_foreign_key_t,
                                                 integer_foreign_key_t,
                                                 std::optional<integer_foreign_key_t>,
                                                 std::optional<integer_foreign_key_t>,
                                                 std::optional<std::string_view>,
                                                 std::optional<std::string_view>,
                                                 uint64_t,
                                                 uint64_t,
                                                 std::optional<size_t>,
                                                 size_t,
                                                 std::optional<integer_foreign_key_t>,
                                                 std::optional<integer_foreign_key_t>,
                                                 std::optional<integer_foreign_key_t>,
                                                 std::string_view>;

    explicit memory_alloc_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_memory_alloc,
                        "rocpd_memory_allocate",
                        "id",
                        "nid",
                        "pid",
                        "tid",
                        "agent_id",
                        "type",
                        "level",
                        "start",
                        "end",
                        "address",
                        "size",
                        "queue_id",
                        "stream_id",
                        "event_id",
                        "extdata");
    }

    memory_alloc_statements()                                          = delete;
    memory_alloc_statements(const memory_alloc_statements&)            = delete;
    memory_alloc_statements(memory_alloc_statements&&)                 = delete;
    memory_alloc_statements& operator=(const memory_alloc_statements&) = delete;
    memory_alloc_statements& operator=(memory_alloc_statements&&)      = delete;

    [[nodiscard]] const memory_alloc_statement_func_t& memory_alloc_statement() const
    {
        return m_memory_alloc;
    }

private:
    memory_alloc_statement_func_t m_memory_alloc;
};

using memory_alloc_statements_t = memory_alloc_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements
