// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The statements of the records that are the same in every API version (api::common):
// node, process, agent, thread, stream, queue, kernel symbol, code object and track.
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements
{

template <typename Backend>
class info_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using node_info_statement_func_t = stmt_t<integer_primary_key_t,
                                              size_t,
                                              std::string_view,
                                              std::optional<std::string_view>,
                                              std::optional<std::string_view>,
                                              std::optional<std::string_view>,
                                              std::optional<std::string_view>,
                                              std::optional<std::string_view>,
                                              std::optional<std::string_view>>;

    using process_info_statement_func_t = stmt_t<integer_primary_key_t,
                                                 integer_foreign_key_t,
                                                 std::optional<size_t>,
                                                 size_t,
                                                 std::optional<size_t>,
                                                 std::optional<size_t>,
                                                 std::optional<size_t>,
                                                 std::optional<size_t>,
                                                 std::optional<std::string_view>,
                                                 std::string_view,
                                                 std::string_view>;

    using agent_info_statement_func_t = stmt_t<integer_primary_key_t,
                                               integer_foreign_key_t,
                                               integer_foreign_key_t,
                                               std::optional<std::string_view>,
                                               std::optional<size_t>,
                                               std::optional<size_t>,
                                               size_t,
                                               std::optional<size_t>,
                                               std::optional<std::string_view>,
                                               std::optional<std::string_view>,
                                               std::optional<std::string_view>,
                                               std::optional<std::string_view>,
                                               std::optional<std::string_view>,
                                               std::string_view>;

    using thread_info_statement_func_t = stmt_t<integer_primary_key_t,
                                                integer_foreign_key_t,
                                                std::optional<size_t>,
                                                integer_foreign_key_t,
                                                size_t,
                                                std::optional<std::string_view>,
                                                std::optional<size_t>,
                                                std::optional<size_t>,
                                                std::string_view>;

    using stream_info_statement_func_t = stmt_t<integer_primary_key_t,
                                                integer_foreign_key_t,
                                                integer_foreign_key_t,
                                                std::optional<std::string_view>,
                                                std::string_view>;

    using queue_info_statement_func_t = stmt_t<integer_primary_key_t,
                                               integer_foreign_key_t,
                                               integer_foreign_key_t,
                                               std::optional<std::string_view>,
                                               std::string_view>;

    using kernel_symbol_info_statement_func_t = stmt_t<integer_primary_key_t,
                                                       integer_foreign_key_t,
                                                       integer_foreign_key_t,
                                                       integer_foreign_key_t,
                                                       std::optional<std::string_view>,
                                                       std::optional<std::string_view>,
                                                       std::optional<size_t>,
                                                       std::optional<size_t>,
                                                       std::optional<size_t>,
                                                       std::optional<size_t>,
                                                       std::optional<size_t>,
                                                       std::optional<size_t>,
                                                       std::optional<size_t>,
                                                       std::optional<size_t>,
                                                       std::string_view>;

    using code_object_info_statement_func_t = stmt_t<integer_primary_key_t,
                                                     integer_foreign_key_t,
                                                     integer_foreign_key_t,
                                                     std::optional<integer_foreign_key_t>,
                                                     std::optional<std::string_view>,
                                                     std::optional<size_t>,
                                                     std::optional<size_t>,
                                                     std::optional<size_t>,
                                                     std::optional<std::string_view>,
                                                     std::string_view>;

    using track_info_statement_func_t = stmt_t<integer_primary_key_t,
                                               integer_foreign_key_t,
                                               std::optional<integer_foreign_key_t>,
                                               std::optional<integer_foreign_key_t>,
                                               std::optional<integer_foreign_key_t>,
                                               std::string_view>;

    explicit info_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_node_info,
                        "rocpd_info_node",
                        "id",
                        "hash",
                        "machine_id",
                        "system_name",
                        "hostname",
                        "release",
                        "version",
                        "hardware_name",
                        "domain_name");
        builder.prepare(m_process_info,
                        "rocpd_info_process",
                        "id",
                        "nid",
                        "ppid",
                        "pid",
                        "init",
                        "fini",
                        "start",
                        "end",
                        "command",
                        "environment",
                        "extdata");
        builder.prepare(m_agent_info,
                        "rocpd_info_agent",
                        "id",
                        "nid",
                        "pid",
                        "type",
                        "absolute_index",
                        "logical_index",
                        "type_index",
                        "uuid",
                        "name",
                        "model_name",
                        "vendor_name",
                        "product_name",
                        "user_name",
                        "extdata");
        builder.prepare(m_thread_info,
                        "rocpd_info_thread",
                        "id",
                        "nid",
                        "ppid",
                        "pid",
                        "tid",
                        "name",
                        "start",
                        "end",
                        "extdata");
        builder.prepare(
            m_stream_info, "rocpd_info_stream", "id", "nid", "pid", "name", "extdata");
        builder.prepare(
            m_queue_info, "rocpd_info_queue", "id", "nid", "pid", "name", "extdata");
        builder.prepare(m_kernel_symbol_info,
                        "rocpd_info_kernel_symbol",
                        "id",
                        "nid",
                        "pid",
                        "code_object_id",
                        "kernel_name",
                        "display_name",
                        "kernel_object",
                        "kernarg_segment_size",
                        "kernarg_segment_alignment",
                        "group_segment_size",
                        "private_segment_size",
                        "sgpr_count",
                        "arch_vgpr_count",
                        "accum_vgpr_count",
                        "extdata");
        builder.prepare(m_code_object_info,
                        "rocpd_info_code_object",
                        "id",
                        "nid",
                        "pid",
                        "agent_id",
                        "uri",
                        "load_base",
                        "load_size",
                        "load_delta",
                        "storage_type",
                        "extdata");
        builder.prepare(
            m_track_info, "rocpd_track", "id", "nid", "pid", "tid", "name_id", "extdata");
    }

    info_statements()                                  = delete;
    info_statements(const info_statements&)            = delete;
    info_statements(info_statements&&)                 = delete;
    info_statements& operator=(const info_statements&) = delete;
    info_statements& operator=(info_statements&&)      = delete;

    [[nodiscard]] const node_info_statement_func_t& node_info_statement() const
    {
        return m_node_info;
    }

    [[nodiscard]] const process_info_statement_func_t& process_info_statement() const
    {
        return m_process_info;
    }

    [[nodiscard]] const agent_info_statement_func_t& agent_info_statement() const
    {
        return m_agent_info;
    }

    [[nodiscard]] const thread_info_statement_func_t& thread_info_statement() const
    {
        return m_thread_info;
    }

    [[nodiscard]] const stream_info_statement_func_t& stream_info_statement() const
    {
        return m_stream_info;
    }

    [[nodiscard]] const queue_info_statement_func_t& queue_info_statement() const
    {
        return m_queue_info;
    }

    [[nodiscard]] const kernel_symbol_info_statement_func_t&
    kernel_symbol_info_statement() const
    {
        return m_kernel_symbol_info;
    }

    [[nodiscard]] const code_object_info_statement_func_t& code_object_info_statement()
        const
    {
        return m_code_object_info;
    }

    [[nodiscard]] const track_info_statement_func_t& track_info_statement() const
    {
        return m_track_info;
    }

private:
    node_info_statement_func_t          m_node_info;
    process_info_statement_func_t       m_process_info;
    agent_info_statement_func_t         m_agent_info;
    thread_info_statement_func_t        m_thread_info;
    stream_info_statement_func_t        m_stream_info;
    queue_info_statement_func_t         m_queue_info;
    kernel_symbol_info_statement_func_t m_kernel_symbol_info;
    code_object_info_statement_func_t   m_code_object_info;
    track_info_statement_func_t         m_track_info;
};

using info_statements_t = info_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements
