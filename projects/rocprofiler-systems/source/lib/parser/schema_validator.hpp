// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "parser/schema.hpp"
#include "parser/value_text.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::parser
{
/**
 * Check whether @p value is an acceptable textual value for @p param.
 *
 * Surrounding whitespace is ignored, then the whole string must parse as the
 * parameter's type. Numbers must be finite and within min/max, and enumerations must
 * name a choice unless the row names a backend, which checks the name. An
 * enumeration_list is split on k_list_separator, ignoring one separator at either end
 * of a value that names something; each trimmed element must be a valid choice, so ","
 * is not a list, and an empty string is the empty list. Boolean tokens (true/false,
 * yes/no, on/off, y/n, t/f, 1/0) are matched case-insensitively. Any other integer is
 * true when it is not zero. A leading plus is accepted on that integer. An empty
 * boolean is not a value. A string is any text. A path must be non-empty.
 */
[[nodiscard]] bool
is_valid_value(const schema_param& param, std::string_view value);

/// Shared wording for a value the catalog refuses.
[[nodiscard]] std::string
invalid_value_message(std::string_view value, std::string_view param_id);

struct violation
{
    std::string              message;
    std::vector<std::string> params;
};

/**
 * Validate explicitly provided parameter values against @p config_schema.
 *
 * @p values are already parsed. Reports an unknown parameter id, then evaluates
 * inline constraints. It does not parse the values again. A parameter is enabled
 * when the value provided for it is on, as is_enabled() decides: a true boolean, a
 * non-empty string or list, or any number.
 */
[[nodiscard]] std::vector<violation>
validate_values(const schema& config_schema, const typed_values_t& values);

/**
 * Check the catalog itself, before any user input.
 *
 * Reports invalid defaults and assigns values, unknown parameter ids in rules and
 * effect fields, and inverted or non-integer bounds. A value the catalog assigns is
 * checked as is_valid_value() checks any text for its target. A deprecation with no
 * replacement, or that lists a spelling the row does not have or every spelling it has,
 * is refused. An implicit_value needs arg, must not have an arg_min_count above 0, and
 * must be valid for the row. A separator must not be empty, and needs a non-list row that
 * takes more than one token.
 */
[[nodiscard]] std::vector<violation>
validate_schema(const schema& config_schema);

}  // namespace rocprofsys::parser
