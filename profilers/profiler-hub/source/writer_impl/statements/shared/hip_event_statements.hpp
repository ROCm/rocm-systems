// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The HIP event row, the same in schema 3.0.4 and 3.1.1.
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"

namespace profiler_hub::writers::statements
{

template <typename Backend>
class hip_event_statements
{
    template <typename... Ts>
    using stmt_t = statement_t<Backend, Ts...>;

public:
    using hip_event_statement_func_t = stmt_t<integer_primary_key_t,
                                              integer_foreign_key_t,
                                              integer_foreign_key_t,
                                              std::optional<integer_foreign_key_t>,
                                              uint64_t,
                                              uint64_t,
                                              integer_foreign_key_t,
                                              std::optional<integer_foreign_key_t>,
                                              std::optional<integer_foreign_key_t>,
                                              std::optional<integer_foreign_key_t>,
                                              size_t,
                                              std::optional<integer_foreign_key_t>,
                                              std::optional<integer_foreign_key_t>,
                                              std::string_view>;

    explicit hip_event_statements(const statement_builder<Backend>& builder)
    {
        builder.prepare(m_hip_event,
                        "rocpd_hip_event",
                        "id",
                        "nid",
                        "pid",
                        "tid",
                        "start",
                        "end",
                        "name_id",
                        "agent_id",
                        "queue_id",
                        "stream_id",
                        "hip_event_handle",
                        "source_queue_id",
                        "event_id",
                        "extdata");
    }

    hip_event_statements()                                       = delete;
    hip_event_statements(const hip_event_statements&)            = delete;
    hip_event_statements(hip_event_statements&&)                 = delete;
    hip_event_statements& operator=(const hip_event_statements&) = delete;
    hip_event_statements& operator=(hip_event_statements&&)      = delete;

    [[nodiscard]] const hip_event_statement_func_t& hip_event_statement() const
    {
        return m_hip_event;
    }

private:
    hip_event_statement_func_t m_hip_event;
};

using hip_event_statements_t = hip_event_statements<data_storage::sqlite_backend>;

}  // namespace profiler_hub::writers::statements
