// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "parser/backend.hpp"
#include "parser/schema.hpp"

#include <nlohmann/json_fwd.hpp>

namespace rocprofsys::parser
{
/**
 * Describe @p config_schema as JSON, for a program that builds a command line or a
 * configuration from it, such as a GUI.
 *
 * The document is an object whose "parameters" array holds one object per row, in
 * schema order, and whose "version" is the schema's version when it has one. Each row
 * object has "id", "description", "category", "level" ("basic" or "advanced"), and
 * "type" (the param_type name, such as "enumeration_list"). Every other field of
 * schema_param is written under its own name when it is set or not empty: "details",
 * "default_value", "min", "max", "choices", "env", "arg", "arg_aliases", "deprecated"
 * (an object with "replacement" and "spellings"), "arg_min_count", "arg_max_count",
 * "implicit_value", "separator", "backend", "conflicts", "required", "assigns",
 * "forwards", and "choice_flags". "choices" is choice_names(): the row's own choices,
 * then those its backend in @p backends lists, so a null @p backends gives only the
 * row's own.
 * @throws std::logic_error for a param_type or param_level this function does not name.
 */
[[nodiscard]] nlohmann::json
schema_document(const schema& config_schema, const backend_registry* backends);

}  // namespace rocprofsys::parser
