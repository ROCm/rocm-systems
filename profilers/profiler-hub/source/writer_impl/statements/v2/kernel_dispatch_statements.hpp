// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The kernel dispatch row of API v2: the row of API v1 plus pipe_id (schema 3.1.1).
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements::v2
{

template <typename Backend>
class kernel_dispatch_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using kernel_dispatch_statement_func_t = stmt_t<integer_primary_key_t,
                                                    integer_foreign_key_t,
                                                    integer_foreign_key_t,
                                                    std::optional<integer_foreign_key_t>,
                                                    integer_foreign_key_t,
                                                    integer_foreign_key_t,
                                                    size_t,
                                                    integer_foreign_key_t,
                                                    integer_foreign_key_t,
                                                    uint64_t,
                                                    uint64_t,
                                                    std::optional<size_t>,
                                                    std::optional<size_t>,
                                                    size_t,
                                                    size_t,
                                                    size_t,
                                                    size_t,
                                                    size_t,
                                                    size_t,
                                                    std::optional<integer_foreign_key_t>,
                                                    std::optional<integer_foreign_key_t>,
                                                    std::string_view,
                                                    size_t,
                                                    size_t,
                                                    int64_t>;

    explicit kernel_dispatch_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_kernel_dispatch,
                        "rocpd_kernel_dispatch",
                        "id",
                        "nid",
                        "pid",
                        "tid",
                        "agent_id",
                        "kernel_id",
                        "dispatch_id",
                        "queue_id",
                        "stream_id",
                        "start",
                        "end",
                        "private_segment_size",
                        "group_segment_size",
                        "workgroup_size_x",
                        "workgroup_size_y",
                        "workgroup_size_z",
                        "grid_size_x",
                        "grid_size_y",
                        "grid_size_z",
                        "region_name_id",
                        "event_id",
                        "extdata",
                        "graph_exec_id",
                        "graph_node_id",
                        "pipe_id");
    }

    kernel_dispatch_statements()                                             = delete;
    kernel_dispatch_statements(const kernel_dispatch_statements&)            = delete;
    kernel_dispatch_statements(kernel_dispatch_statements&&)                 = delete;
    kernel_dispatch_statements& operator=(const kernel_dispatch_statements&) = delete;
    kernel_dispatch_statements& operator=(kernel_dispatch_statements&&)      = delete;

    [[nodiscard]] const kernel_dispatch_statement_func_t& kernel_dispatch_statement()
        const
    {
        return m_kernel_dispatch;
    }

private:
    kernel_dispatch_statement_func_t m_kernel_dispatch;
};

using kernel_dispatch_statements_t =
    kernel_dispatch_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements::v2
