// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The memory copy row, the same in schema 3.0.4 and 3.1.1 (with the graph ids).
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements
{

template <typename Backend>
class memory_copy_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using memory_copy_statement_func_t = stmt_t<integer_primary_key_t,
                                                integer_foreign_key_t,
                                                integer_foreign_key_t,
                                                std::optional<integer_foreign_key_t>,
                                                uint64_t,
                                                uint64_t,
                                                integer_foreign_key_t,
                                                std::optional<integer_foreign_key_t>,
                                                std::optional<size_t>,
                                                std::optional<integer_foreign_key_t>,
                                                std::optional<size_t>,
                                                size_t,
                                                std::optional<integer_foreign_key_t>,
                                                std::optional<integer_foreign_key_t>,
                                                std::optional<integer_foreign_key_t>,
                                                std::optional<integer_foreign_key_t>,
                                                std::string_view,
                                                size_t,
                                                size_t>;

    explicit memory_copy_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_memory_copy,
                        "rocpd_memory_copy",
                        "id",
                        "nid",
                        "pid",
                        "tid",
                        "start",
                        "end",
                        "name_id",
                        "dst_agent_id",
                        "dst_address",
                        "src_agent_id",
                        "src_address",
                        "size",
                        "queue_id",
                        "stream_id",
                        "region_name_id",
                        "event_id",
                        "extdata",
                        "graph_exec_id",
                        "graph_node_id");
    }

    memory_copy_statements()                                         = delete;
    memory_copy_statements(const memory_copy_statements&)            = delete;
    memory_copy_statements(memory_copy_statements&&)                 = delete;
    memory_copy_statements& operator=(const memory_copy_statements&) = delete;
    memory_copy_statements& operator=(memory_copy_statements&&)      = delete;

    [[nodiscard]] const memory_copy_statement_func_t& memory_copy_statement() const
    {
        return m_memory_copy;
    }

private:
    memory_copy_statement_func_t m_memory_copy;
};

using memory_copy_statements_t = memory_copy_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements
