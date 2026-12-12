// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/verb/parse.hpp"

#include "parser/cli_parser.hpp"
#include "parser/configuration_parser.hpp"
#include "parser/preset_parser.hpp"
#include "parser/schema.hpp"

#include "common/common_utils.hpp"
#include "common/env_vars.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::rocsys::verb
{
namespace
{
constexpr std::string_view k_variable_prefix = "ROCPROFSYS_";

/// Variables for the tool itself, not for the profiled program.
constexpr auto k_tool_variables =
    std::to_array<std::string_view>({ env_vars::k_tool_fork, env_vars::k_tool_launcher });

std::map<std::string, std::string>
exported_settings(const parser::value_map_t& environment)
{
    auto settings = std::map<std::string, std::string>{};
    for(const auto& [name, value] : environment)
    {
        if(name.starts_with(k_variable_prefix) &&
           std::ranges::find(k_tool_variables, name) == k_tool_variables.end())
        {
            settings.emplace(name, value);
        }
    }
    return settings;
}

/// --list-presets, --explain, and --export-config, the first one given in this order.
std::optional<int>
run_action(const catalog& verb, const parser::configuration_parser& config,
           const parser::value_map_t& environment)
{
    if(config.get<bool>("list_presets").value_or(false))
    {
        verb.presets->list(verb.tool_name);
        return 0;
    }
    if(const auto name = config.get<std::string>("explain"))
    {
        return verb.presets->explain(*name, verb.tool_name) ? 0 : 1;
    }
    if(const auto output_file = config.get<std::string>("export_config"))
    {
        common_utils::export_config(exported_settings(environment),
                                    config.get<std::string>("preset").value_or(""),
                                    verb.tool_name, *output_file);
        return 0;
    }
    return std::nullopt;
}
}  // namespace

parser::configuration_parser
make_parser(const catalog& layer, parser::unknown_option unknown)
{
    auto config = parser::configuration_parser{};
    config.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    config.set_unknown_option(unknown);
    if(layer.presets)
    {
        config.set_preset_lookup([presets = layer.presets](std::string_view name) {
            return presets->get_settings(std::string{ name })
                .value_or(parser::preset_parser::settings_t{});
        });
    }
    if(!config.initialize(layer.schema))
    {
        throw std::logic_error("catalog is invalid: " + config.failure());
    }
    if(layer.make_backend && !config.add_backend(layer.make_backend()))
    {
        throw std::logic_error("catalog backend was refused: " + config.failure());
    }
    return config;
}

parser::value_map_t
combine(const parser::value_map_t& rocsys_environment,
        const parser::value_map_t& verb_environment)
{
    auto combined = verb_environment;
    for(const auto& [variable, value] : rocsys_environment)
    {
        combined.insert_or_assign(variable, value);
    }
    return combined;
}

result
parse(const catalog& verb, const std::vector<std::string>& args,
      const parser::value_map_t& rocsys_environment)
{
    auto config = make_parser(verb, parser::unknown_option::report);
    static_cast<void>(config.parse(args));

    auto parsed = result{ .environment = config.export_as_environment(),
                          .warnings    = config.warnings(),
                          .errors      = config.errors(),
                          .exit_code   = std::nullopt };
    if(parsed.errors.empty() && verb.presets)
    {
        parsed.exit_code =
            run_action(verb, config, combine(rocsys_environment, parsed.environment));
    }
    return parsed;
}
}  // namespace rocprofsys::rocsys::verb
