// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/v1/shared_types.hpp>

#include <string>
#include <string_view>

namespace profiler_hub::writer::v1
{

/**
 * The text of a JSON column. The schema default "{}" stands in for an empty text, which
 * is not valid JSON and makes the JSON functions of SQLite fail.
 */
[[nodiscard]] std::string_view
json_or_empty(std::string_view text) noexcept;

/** The JSON of rocpd_event.call_stack. An empty call stack is "{}". */
[[nodiscard]] std::string
serialize_call_stack(const writer_types::v1::call_stack_t& call_stack);

/** The JSON of rocpd_event.line_info. An empty list is "{}". */
[[nodiscard]] std::string
serialize_source_context(const writer_types::v1::source_context_list_t& line_info_list);

}  // namespace profiler_hub::writer::v1
