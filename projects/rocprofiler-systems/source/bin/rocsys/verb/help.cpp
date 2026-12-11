// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/verb/help.hpp"
#include "rocsys/verb/parse.hpp"

#include "parser/backend.hpp"

#include "parser/help.hpp"
#include "parser/schema.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace rocprofsys::rocsys::verb
{
namespace
{
constexpr std::string_view k_every_option = "all";
constexpr std::string_view k_every_option_blurb =
    "Every option, including the advanced ones";
constexpr std::size_t k_topic_gap = 2;

/// The rows a domain topic lists, in its order.
parser::schema
domain_schema(const parser::schema& catalog_schema, const help_topic& topic)
{
    auto rows = parser::schema{};
    for(const auto& param_id : topic.option_ids)
    {
        const auto* param = catalog_schema.find_param(param_id);
        if(param == nullptr || !rows.add_param(*param))
        {
            throw std::logic_error(fmt::format("help topic '{}' names no single row '{}'",
                                               topic.name, param_id));
        }
    }
    return rows;
}

/// The schema's rows that have a command-line spelling: help leaves out the ones only a
/// preset or another option writes.
parser::schema
spelled_rows(const parser::schema& catalog_schema)
{
    auto shown = parser::schema{};
    shown.set_version(catalog_schema.version());
    for(const auto& param : catalog_schema.params())
    {
        if(param.arg && !shown.add_param(param))
        {
            throw std::logic_error(
                fmt::format("verb catalog row '{}' could not be shown", param.id));
        }
    }
    return shown;
}

/// Full help for @p rows, with the names the catalog's backend lists.
std::string
render(const catalog& verb_catalog, const parser::schema& rows, std::string_view topic)
{
    auto backends = parser::backend_registry{};
    if(verb_catalog.make_backend && !backends.add(verb_catalog.make_backend()))
    {
        throw std::logic_error("verb catalog backend was refused");
    }
    return parser::format_help(rows, parser::param_level::advanced, topic, &backends);
}

void
append_topics(std::string& text, const catalog& verb_catalog)
{
    const auto longest = std::ranges::max_element(
        verb_catalog.topics, {}, [](const help_topic& item) { return item.name.size(); });
    const auto width =
        std::max(longest->name.size(), k_every_option.size()) + k_topic_gap;
    text += "\nHelp topics (--help=<topic>, or --help=<option> for one option):\n";
    for(const auto& item : verb_catalog.topics)
    {
        text += fmt::format("  {:<{}}{}\n", item.name, width, item.blurb);
    }
    text += fmt::format("  {:<{}}{}\n", k_every_option, width, k_every_option_blurb);
}
}  // namespace

std::string
summary(const catalog& verb_catalog, std::string_view usage,
        std::string_view rocsys_options)
{
    auto text = fmt::format("Usage: {}\n\nCommon options:\n{}\nOptions:\n{}", usage,
                            rocsys_options,
                            parser::format_summary(spelled_rows(verb_catalog.schema)));
    if(!verb_catalog.quick_start.empty())
    {
        text += "\nQuick start:\n";
        for(const auto& line : verb_catalog.quick_start)
        {
            text += fmt::format("  {}\n", line);
        }
    }
    if(!verb_catalog.topics.empty())
    {
        append_topics(text, verb_catalog);
    }
    return text;
}

std::optional<std::string>
topic_help(const catalog& verb_catalog, std::string_view topic)
{
    const auto rows = spelled_rows(verb_catalog.schema);
    if(topic == k_every_option)
    {
        return render(verb_catalog, rows, {});
    }
    if(!rows.params_in_category(topic).empty() ||
       rows.find_param_by_arg(topic) != nullptr)
    {
        return render(verb_catalog, rows, topic);
    }
    const auto domain =
        std::ranges::find_if(verb_catalog.topics, [topic](const help_topic& item) {
            return item.name == topic && !item.option_ids.empty();
        });
    if(domain == verb_catalog.topics.end())
    {
        return std::nullopt;
    }
    return render(verb_catalog, domain_schema(rows, *domain), {});
}
}  // namespace rocprofsys::rocsys::verb
