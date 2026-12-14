// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "parser/schema_document.hpp"
#include "parser/backend.hpp"
#include "parser/schema.hpp"

#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>

#include <algorithm>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace rocprofsys::parser
{
namespace
{
std::string_view
type_name(param_type type)
{
    switch(type)
    {
        case param_type::boolean: return "boolean";
        case param_type::integer: return "integer";
        case param_type::number: return "number";
        case param_type::string: return "string";
        case param_type::path: return "path";
        case param_type::enumeration: return "enumeration";
        case param_type::enumeration_list: return "enumeration_list";
        default:
            throw std::logic_error(
                fmt::format("param_type {} not handled", static_cast<int>(type)));
    }
}

std::string_view
level_name(param_level level)
{
    switch(level)
    {
        case param_level::basic: return "basic";
        case param_level::advanced: return "advanced";
        default:
            throw std::logic_error(
                fmt::format("param_level {} not handled", static_cast<int>(level)));
    }
}

template <typename ValueT>
void
set_if_present(nlohmann::json& out, std::string_view key,
               const std::optional<ValueT>& value)
{
    if(value)
    {
        out[key] = *value;
    }
}

template <typename RangeT>
void
set_if_any(nlohmann::json& out, std::string_view key, const RangeT& values)
{
    if(!values.empty())
    {
        out[key] = values;
    }
}

/// How the command line spells the row and how many tokens it takes.
void
add_command_line(nlohmann::json& out, const schema_param& param)
{
    set_if_present(out, "arg", param.arg);
    set_if_any(out, "arg_aliases", param.arg_aliases);
    if(param.deprecated)
    {
        out["deprecated"] = { { "replacement", param.deprecated->replacement },
                              { "spellings", param.deprecated->spellings } };
    }
    set_if_present(out, "arg_min_count", param.arg_min_count);
    set_if_present(out, "arg_max_count", param.arg_max_count);
    set_if_present(out, "implicit_value", param.implicit_value);
    set_if_present(out, "separator", param.separator);
}

/// What the row writes besides its own value, and what it excludes or needs.
void
add_relations(nlohmann::json& out, const schema_param& param)
{
    set_if_any(out, "conflicts", param.conflicts);
    set_if_any(out, "required", param.required);
    set_if_any(out, "assigns", param.assigns);
    set_if_any(out, "forwards", param.forwards);
    set_if_any(out, "choice_flags", param.choice_flags);
}

nlohmann::json
describe(const schema_param& param, const backend_registry* backends)
{
    auto out = nlohmann::json{ { "id", param.id },
                               { "description", param.description },
                               { "category", param.category },
                               { "level", level_name(param.level) },
                               { "type", type_name(param.type) } };
    set_if_any(out, "details", param.details);
    set_if_present(out, "default_value", param.default_value);
    set_if_present(out, "min", param.min);
    set_if_present(out, "max", param.max);
    set_if_any(out, "choices", choice_names(param, backends));
    set_if_present(out, "env", param.env);
    set_if_present(out, "backend", param.backend);
    add_command_line(out, param);
    add_relations(out, param);
    return out;
}
}  // namespace

nlohmann::json
schema_document(const schema& config_schema, const backend_registry* backends)
{
    auto parameters = nlohmann::json::array();
    std::ranges::transform(
        config_schema.params(), std::back_inserter(parameters),
        [backends](const schema_param& param) { return describe(param, backends); });
    auto document = nlohmann::json{ { "parameters", std::move(parameters) } };
    if(!config_schema.version().empty())
    {
        document["version"] = config_schema.version();
    }
    return document;
}

}  // namespace rocprofsys::parser
