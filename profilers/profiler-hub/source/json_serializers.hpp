// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "profiler-hub/cpp/reader_types.hpp"

#include <string>

namespace profiler_hub::json_serializers
{

/**
 * @brief Deserialize call_stack_t from JSON string
 * @param json JSON string containing call stack data
 * @return Parsed call stack (empty if json is empty or malformed)
 */
profiler_hub::reader_types::call_stack_t
deserialize_call_stack(const std::string& json);

/**
 * @brief Deserialize source_context_list_t from JSON string
 * @param json JSON string containing source context data
 * @return Parsed source context list (empty if json is empty or malformed)
 */
profiler_hub::reader_types::source_context_list_t
deserialize_source_context(const std::string& json);

}  // namespace profiler_hub::json_serializers
