// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/options.hpp"
#include "rocsys/schema.hpp"
#include "rocsys/verb/parse.hpp"

#include "parser/cli_parser.hpp"
#include "parser/config_store.hpp"
#include "parser/configuration_parser.hpp"
#include "parser/help.hpp"
#include "parser/schema.hpp"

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

/// The errors rocprof-sys-run's --trace switch gives under rocsys's --trace.
constexpr auto k_old_trace_switch = std::to_array<std::string_view>({
    "option '--trace' requires a value",
    "invalid value 'true' for parameter 'trace'",
    "invalid value 'false' for parameter 'trace'",
});

constexpr std::string_view k_perfetto_hint =
    "\nhint: '--trace' selects what is traced; use '--output-format pftrace' to choose "
    "the Perfetto output";

/// @p errors, with a hint after each one that reads --trace as the Perfetto switch.
std::vector<std::string>
with_trace_hints(std::vector<std::string> errors)
{
    for(auto& error : errors)
    {
        if(std::ranges::any_of(k_old_trace_switch, [&error](std::string_view message) {
               return error.starts_with(message);
           }))
        {
            error += k_perfetto_hint;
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

    auto       environment = config.export_as_environment();
    const auto names       = config.get<std::vector<std::string>>("trace");
    if(names && config.source_of("trace") != parser::config_source::default_value)
    {
        environment.merge(trace_environment(*names));
    }
    return { .environment = std::move(environment),
             .tool_args   = config.unparsed(),
             .command     = config.command(),
             .warnings    = config.warnings(),
             .errors      = with_trace_hints(config.errors()) };
}

std::string
options_summary(const rocm_domains& domains)
{
    return parser::format_summary(make_catalog(domains).schema);
}

std::optional<std::string>
options_help(std::string_view topic, const rocm_domains& domains)
{
    // Without the --trace backend, help prints the row's details instead of every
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
