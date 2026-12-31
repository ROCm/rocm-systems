// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "parser/parse_result.hpp"
#include "parser/precedence.hpp"
#include "parser/schema.hpp"

#include <nlohmann/json_fwd.hpp>

#include <span>
#include <string>
#include <string_view>

namespace rocprofsys::parser
{
/**
 * Reads a JSON object of parameter values grouped by category id.
 *
 * Each category value is an object whose keys are parameter ids. Environment
 * variable names are not keys. JSON null is ignored, and so is a key that starts
 * with "_", such as "_comment", when it does not name a category or parameter.
 * An unknown category, a category that is not an object, and a parameter in the
 * wrong category are errors. A JSON boolean or number that matches the parameter
 * type is stored as typed without a text round trip. Other scalars are checked as
 * text. A JSON array is accepted only for an enumeration_list; join_list() joins
 * its items as it joins the tokens of that option on the command line, so the
 * same items get the same verdict from both. Values the schema rejects are
 * reported and not stored.
 * catalog_document() writes this shape. It omits default_value sources and
 * parameters whose category is empty.
 */
class file_parser
{
public:
    [[nodiscard]] parse_result parse(const schema&         config_schema,
                                     const nlohmann::json& document) const;

    /**
     * Read the JSON file at @p filepath, then read its document as parse() does.
     *
     * A directory, a file that cannot be opened, and a document that is not valid
     * JSON, including a number too large for a double such as 1e400, are reported in
     * the result's errors, which name the path.
     */
    [[nodiscard]] parse_result parse_file(const schema&      config_schema,
                                          const std::string& filepath) const;
};

/// Category document for @p resolved. Defaults and uncategorized parameters are omitted.
[[nodiscard]] nlohmann::json
catalog_document(const schema& config_schema, const resolved_config& resolved);

/**
 * A configuration file to edit: every parameter that has a default_value, set to it,
 * in the category document the file parser reads, with categories in the order of
 * catalog_document(). Before each value, the key "_<id>" holds the parameter's
 * description, which the file parser ignores; it is left out when the description is
 * empty or another parameter has that id. Keys keep the order they are written in.
 * Parameters whose id is in @p omitted_ids, and those whose category is empty, are left
 * out.
 * @throws std::logic_error if a default_value is not a value its parameter accepts,
 * which is a bug in the schema.
 */
[[nodiscard]] nlohmann::ordered_json
config_template(const schema&                     config_schema,
                std::span<const std::string_view> omitted_ids = {});

/**
 * config_template() as text, for a person to edit. Each category starts with a
 * "[<section_prefix>.<category>]" line, or "[<category>]" when @p section_prefix is
 * empty, after a blank line except the first. Each parameter follows as its description,
 * each line after "# ", then "<id> = <value>", with the value as format_value() writes
 * it, so a list is joined with commas. An empty value is written as "<id> =".
 * @throws std::logic_error if a default_value is not a value its parameter accepts,
 * which is a bug in the schema.
 */
[[nodiscard]] std::string
config_template_text(const schema& config_schema, std::string_view section_prefix,
                     std::span<const std::string_view> omitted_ids = {});

}  // namespace rocprofsys::parser
