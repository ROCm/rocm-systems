// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/option_export.hpp"
#include "rocsys/cli_dispatcher.hpp"
#include "rocsys/options.hpp"
#include "rocsys/schema.hpp"
#include "rocsys/verb/parse.hpp"

#include "common/defines.h"
#include "common/preset_registry.hpp"
#include "parser/cli_parser.hpp"
#include "parser/file_parser.hpp"

#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::rocsys
{
namespace
{
struct mode_layer
{
    std::string_view mode;
    verb::catalog    layer;
};

/// k_common_mode with the rocsys options, then each subcommand whose options rocsys
/// reads, in k_subcommands order.
std::vector<mode_layer>
mode_layers(const rocm_domains& domains)
{
    auto layers = std::vector<mode_layer>{};
    layers.push_back({ .mode = k_common_mode, .layer = make_catalog(domains) });
    for(const auto& spec : cli::k_subcommands)
    {
        if(spec.make_catalog != nullptr)
        {
            layers.push_back(
                { .mode  = spec.name,
                  .layer = spec.make_catalog(std::make_shared<preset_registry>()) });
        }
    }
    return layers;
}

/// The rows of @p layer a configuration file leaves out, by id; export_config() says
/// why. The views are into @p layer.
std::vector<std::string_view>
omitted_ids(const verb::catalog& layer)
{
    auto ids = std::vector<std::string_view>{ verb::k_action_ids.begin(),
                                              verb::k_action_ids.end() };
    ids.insert(ids.end(), layer.system_default_ids.begin(),
               layer.system_default_ids.end());
    for(const auto& param : layer.schema.params())
    {
        if(!param.arg)
        {
            ids.push_back(param.id);
        }
    }
    return ids;
}

nlohmann::json
layer_document(const mode_layer& item)
{
    auto document =
        verb::make_parser(item.layer, parser::unknown_option::report).export_schema();
    document["mode"] = item.mode;
    return document;
}
}  // namespace

nlohmann::ordered_json
export_config(const rocm_domains& domains)
{
    auto document        = nlohmann::ordered_json::object();
    document["_version"] = ROCPROFSYS_VERSION_STRING;
    for(const auto& item : mode_layers(domains))
    {
        document[std::string{ item.mode }] =
            parser::config_template(item.layer.schema, omitted_ids(item.layer));
    }
    return document;
}

std::string
export_config_text(const rocm_domains& domains)
{
    auto text = fmt::format("# rocsys configuration, rocprofiler-systems {}\n"
                            "# Each option is set to its default.\n",
                            ROCPROFSYS_VERSION_STRING);
    for(const auto& item : mode_layers(domains))
    {
        text += '\n';
        text += parser::config_template_text(item.layer.schema, item.mode,
                                             omitted_ids(item.layer));
    }
    return text;
}

nlohmann::json
export_full_config(const rocm_domains& domains)
{
    auto schemas = nlohmann::json::array();
    for(const auto& item : mode_layers(domains))
    {
        schemas.push_back(layer_document(item));
    }
    return { { "version", ROCPROFSYS_VERSION_STRING },
             { "schemas", std::move(schemas) } };
}
}  // namespace rocprofsys::rocsys
