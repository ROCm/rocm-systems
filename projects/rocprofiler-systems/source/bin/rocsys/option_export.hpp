// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocsys/options.hpp"

#include <nlohmann/json_fwd.hpp>

#include <string>
#include <string_view>

namespace rocprofsys::rocsys
{
/// The mode of the rocsys options, which every subcommand that reads options takes.
inline constexpr std::string_view k_common_mode = "common";

/**
 * A configuration file to edit, with rocsys options set to their defaults. "_version"
 * is the rocprofiler-systems version. Then, under each mode in the order of
 * export_full_config(), the parser::config_template() of that layer: its options by
 * category, each after a "_<id>" key that holds its description. Left out are:
 * - options without a default, such as --preset, and the actions of verb::k_action_ids;
 * - rows without a spelling, such as json_output: another option, such as
 *   --output-format, sets them, and their own default can contradict its default;
 * - rows of catalog::system_default_ids, whose default is right on this machine only.
 * @throws std::logic_error if a catalog is invalid, which is a bug in the catalog.
 */
[[nodiscard]] nlohmann::ordered_json
export_config(const rocm_domains& domains);

/**
 * export_config() as text, for a person to edit: two "#" lines that name the file and
 * the rocprofiler-systems version, then, for each mode in the same order, a blank line
 * and the parser::config_template_text() of that layer, whose sections are
 * "[<mode>.<category>]".
 * @throws std::logic_error if a catalog is invalid, which is a bug in the catalog.
 */
[[nodiscard]] std::string
export_config_text(const rocm_domains& domains);

/**
 * Every option rocsys reads, as JSON, for a program that builds a rocsys command line,
 * such as ROCm Optiq. "version" is the rocprofiler-systems version. "schemas" holds one
 * parser::schema_document() per layer, each with a "mode": k_common_mode for the rocsys
 * options, then, in k_subcommands order, one for each subcommand whose options rocsys
 * reads, named as the subcommand, such as "profile". Choices a backend lists are
 * included, so --trace lists @p domains.supported.
 * @throws std::logic_error if a catalog is invalid, which is a bug in the catalog.
 */
[[nodiscard]] nlohmann::json
export_full_config(const rocm_domains& domains);
}  // namespace rocprofsys::rocsys
