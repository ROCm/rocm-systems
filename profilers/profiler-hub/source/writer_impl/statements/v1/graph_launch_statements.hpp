// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The graph launch row of API v1 (schema 3.0.2 and newer).
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements::v1
{

template <typename Backend>
class graph_launch_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using graph_launch_statement_func_t = stmt_t<integer_primary_key_t,
                                                 integer_foreign_key_t,
                                                 integer_foreign_key_t,
                                                 std::optional<integer_foreign_key_t>,
                                                 std::optional<integer_foreign_key_t>,
                                                 std::optional<integer_foreign_key_t>,
                                                 uint64_t,
                                                 uint64_t,
                                                 size_t,
                                                 size_t,
                                                 std::optional<integer_foreign_key_t>,
                                                 std::string_view>;

    explicit graph_launch_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_graph_launch,
                        "rocpd_graph_launch",
                        "id",
                        "nid",
                        "pid",
                        "tid",
                        "agent_id",
                        "queue_id",
                        "start",
                        "end",
                        "graph_exec_id",
                        "kernel_dispatch_count",
                        "event_id",
                        "extdata");
    }

    graph_launch_statements()                                          = delete;
    graph_launch_statements(const graph_launch_statements&)            = delete;
    graph_launch_statements(graph_launch_statements&&)                 = delete;
    graph_launch_statements& operator=(const graph_launch_statements&) = delete;
    graph_launch_statements& operator=(graph_launch_statements&&)      = delete;

    [[nodiscard]] const graph_launch_statement_func_t& graph_launch_statement() const
    {
        return m_graph_launch;
    }

private:
    graph_launch_statement_func_t m_graph_launch;
};

using graph_launch_statements_t = graph_launch_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements::v1
