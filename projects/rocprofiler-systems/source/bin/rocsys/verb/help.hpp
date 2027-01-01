// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocsys/verb/parse.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace rocprofsys::rocsys::verb
{
/// The help of `rocsys <verb> --help`: @p usage, @p rocsys_options (the rocsys
/// catalog's summary), the verb's basic rows one per line, the quick start, and the
/// topics with their blurbs. Help in this file leaves out rows without a command-line
/// spelling.
[[nodiscard]] std::string
summary(const catalog& verb_catalog, std::string_view usage,
        std::string_view rocsys_options);

/**
 * The help of `--help=<topic>` for the verb's rows, at the advanced level, with the
 * names the verb's backends list:
 * - "all": every row;
 * - a category: its rows;
 * - a spelling, such as "--freq": that row;
 * - a domain topic of verb_catalog.topics: the rows it lists.
 * @return nullopt when @p topic is none of these.
 * @throws std::logic_error if a domain topic names a row the catalog does not have.
 */
[[nodiscard]] std::optional<std::string>
topic_help(const catalog& verb_catalog, std::string_view topic);
}  // namespace rocprofsys::rocsys::verb
