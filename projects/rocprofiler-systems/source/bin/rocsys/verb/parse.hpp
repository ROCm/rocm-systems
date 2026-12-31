// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "parser/backend.hpp"
#include "parser/cli_parser.hpp"
#include "parser/configuration_parser.hpp"
#include "parser/schema.hpp"

#include "common/preset_registry.hpp"

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::rocsys::verb
{
/// The row that lists the presets.
inline constexpr std::string_view k_list_presets_id = "list_presets";
/// The row that describes one preset.
inline constexpr std::string_view k_explain_id = "explain";
/// The action rows, in the order parse() runs them. They hold no setting.
inline constexpr auto k_action_ids =
    std::to_array<std::string_view>({ k_list_presets_id, k_explain_id });

/// A --help=<name> topic a verb lists in its help.
struct help_topic
{
    /// The name after "--help=".
    std::string name;
    /// One line that says what the topic shows.
    std::string blurb;
    /// Empty: the category of that name. Otherwise the rows, by id, in this order.
    std::vector<std::string> option_ids;
};

/// One layer of rocsys's command line: the rocsys options, or a verb's. Everything the
/// layer accepts, and what each option writes, is in the schema; the rest is what the
/// schema cannot hold.
struct catalog
{
    parser::schema schema;
    /// Makes the backend that lists the run-time choices of the schema's rows; empty
    /// when none does. Each parser owns its backend, so each parser calls this once.
    std::function<std::unique_ptr<parser::backend_interface>()> make_backend;
    /// The presets --preset names; null when the layer has none. With presets, the rows
    /// of k_action_ids are actions: parse() runs the first one given and ends the run.
    std::shared_ptr<preset_registry> presets;
    /// The command the presets' usage lines name, such as "rocsys profile".
    std::string command;
    /// The topics the help lists, in order.
    std::vector<help_topic> topics;
    /// Lines the help prints after the options.
    std::vector<std::string> quick_start;
    /// The rows, by id, whose default is computed on this machine, such as a signal
    /// number.
    std::vector<std::string> system_default_ids;
};

/// One parse of a verb's command line.
struct result
{
    /// The variables the verb's rows and its preset write.
    parser::value_map_t environment;
    /// Deprecated spellings used, and values a higher source overrode.
    std::vector<std::string> warnings;
    std::vector<std::string> errors;
    /// Set when an action ended the run.
    std::optional<int> exit_code;
};

/// A parser over @p layer, with the environment lookup off, since each tool reads the
/// shell environment itself, and the layer's presets and backend.
/// @throws std::logic_error if the parser refuses the schema or the backend, which is a
/// bug in the catalog.
[[nodiscard]] parser::configuration_parser
make_parser(const catalog& layer, parser::unknown_option unknown);

/// @p verb_environment, with every variable of @p rocsys_environment written over it: a
/// rocsys option beats what a verb preset wrote to the same variable.
[[nodiscard]] parser::value_map_t
combine(const parser::value_map_t& rocsys_environment,
        const parser::value_map_t& verb_environment);

/// Parse @p args, the tokens the rocsys layer left, with @p verb, reporting unknown
/// options. Without errors, an action given ends the run.
[[nodiscard]] result
parse(const catalog& verb, const std::vector<std::string>& args);
}  // namespace rocprofsys::rocsys::verb
