// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/options.hpp"
#include "rocsys/schema.hpp"
#include "rocsys/verb/parse.hpp"

#include "parser/cli_parser.hpp"
#include "parser/configuration_parser.hpp"
#include "parser/help.hpp"
#include "parser/schema.hpp"
#include "parser/schema_validator.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::rocsys
{
namespace
{
constexpr std::string_view k_every_option = "all";

/// A --traces name of an earlier release, and the domain that replaces it.
struct renamed_trace
{
    std::string_view name;
    std::string_view domain;
};

constexpr auto k_renamed_traces = std::to_array<renamed_trace>({
    { .name = "hip-api", .domain = "hip_api" },
    { .name = "hsa-api", .domain = "hsa_api" },
    { .name = "kernel-dispatch", .domain = "kernel_dispatch" },
    { .name = "memory-copy", .domain = "memory_copy" },
    { .name = "memory-allocation", .domain = "memory_allocation" },
    { .name = "rocshmem", .domain = "rocshmem_api" },
});

/// @p errors, where one that refuses a renamed --traces name also gives its new name,
/// when that is in @p supported_domains.
std::vector<std::string>
with_new_trace_names(std::vector<std::string>        errors,
                     const std::vector<std::string>& supported_domains)
{
    for(auto& error : errors)
    {
        const auto refused =
            std::ranges::find_if(k_renamed_traces, [&error](const renamed_trace& item) {
                return error.starts_with(
                    parser::invalid_value_message(item.name, "traces"));
            });
        if(refused != k_renamed_traces.end() &&
           std::ranges::find(supported_domains, refused->domain) !=
               supported_domains.end())
        {
            error += fmt::format("; did you mean '{}'?", refused->domain);
        }
    }
    return errors;
}
}  // namespace

options
parse_options(const std::vector<std::string>& args, const rocm_domains& domains)
{
    auto config =
        verb::make_parser(make_catalog(domains), parser::unknown_option::forward);
    static_cast<void>(config.parse(args));

    auto environment = config.export_as_environment();
    if(const auto traces = config.get<std::vector<std::string>>("traces"))
    {
        environment.merge(traces_environment(*traces));
    }
    return { .environment = std::move(environment),
             .tool_args   = config.unparsed(),
             .command     = config.command(),
             .errors      = with_new_trace_names(config.errors(), domains.supported) };
}

std::string
options_summary(const rocm_domains& domains)
{
    return parser::format_summary(make_catalog(domains).schema);
}

std::optional<std::string>
options_help(std::string_view topic, const rocm_domains& domains)
{
    // Without the --traces backend, help prints the row's details instead of every
    // domain the SDK supports.
    auto layer         = make_catalog(domains);
    layer.make_backend = nullptr;
    const auto config  = verb::make_parser(layer, parser::unknown_option::forward);
    if(topic == k_every_option)
    {
        return config.render_help();
    }
    const auto catalog = config.config_schema();
    if(catalog->params_in_category(topic).empty() &&
       catalog->find_param_by_arg(topic) == nullptr)
    {
        return std::nullopt;
    }
    return config.render_help(parser::param_level::basic, topic);
}
}  // namespace rocprofsys::rocsys
