// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The GPU PC sample row of API v2 (rocpd_gpu_pc_sample, added in schema 3.1.0).
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements::v2
{

template <typename Backend>
class gpu_pc_sample_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using gpu_pc_sample_statement_func_t = stmt_t<integer_primary_key_t,
                                                  uint64_t,
                                                  integer_foreign_key_t,
                                                  integer_foreign_key_t,
                                                  std::optional<integer_foreign_key_t>,
                                                  std::optional<integer_foreign_key_t>,
                                                  integer_foreign_key_t,
                                                  std::optional<size_t>,
                                                  std::optional<size_t>,
                                                  std::optional<std::string_view>,
                                                  std::optional<size_t>,
                                                  std::optional<size_t>,
                                                  std::optional<size_t>,
                                                  std::optional<size_t>,
                                                  std::optional<size_t>,
                                                  std::optional<size_t>>;

    explicit gpu_pc_sample_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_gpu_pc_sample,
                        "rocpd_gpu_pc_sample",
                        "id",
                        "timestamp",
                        "nid",
                        "pid",
                        "tid",
                        "agent_id",
                        "event_id",
                        "dispatch_id",
                        "correlation_id",
                        "exec_mask",
                        "code_object_id",
                        "code_object_offset",
                        "wave_issued",
                        "inst_type",
                        "stall_reason",
                        "wave_count");
    }

    gpu_pc_sample_statements()                                           = delete;
    gpu_pc_sample_statements(const gpu_pc_sample_statements&)            = delete;
    gpu_pc_sample_statements(gpu_pc_sample_statements&&)                 = delete;
    gpu_pc_sample_statements& operator=(const gpu_pc_sample_statements&) = delete;
    gpu_pc_sample_statements& operator=(gpu_pc_sample_statements&&)      = delete;

    [[nodiscard]] const gpu_pc_sample_statement_func_t& gpu_pc_sample_statement() const
    {
        return m_gpu_pc_sample;
    }

private:
    gpu_pc_sample_statement_func_t m_gpu_pc_sample;
};

using gpu_pc_sample_statements_t = gpu_pc_sample_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements::v2
