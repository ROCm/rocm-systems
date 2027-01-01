// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "parser/schema.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::rocsys
{
/// What rocsys does with one command line.
struct options
{
    /// Variables rocsys sets before the tool starts.
    parser::value_map_t environment;
    /// Every token rocsys does not own, in order. The tool parses these.
    std::vector<std::string> tool_args;
    /// The application and its arguments, after "--".
    std::vector<std::string> command;
    /// Deprecated spellings used, such as --traces.
    std::vector<std::string> warnings;
    std::vector<std::string> errors;
};

/// The ROCPROFSYS_ROCM_DOMAINS values of the installed rocprofiler-sdk.
struct rocm_domains
{
    /// Every value the tool takes, such as hip_runtime_api.
    std::vector<std::string> supported;
    /// The values the tool traces when ROCPROFSYS_ROCM_DOMAINS is not set.
    std::vector<std::string> defaults;
};

/// Read the rocsys options in @p args, the tokens after the subcommand. A --trace ROCm
/// domain counts only when it is in @p domains.supported. Does not change the process
/// environment.
[[nodiscard]] options
parse_options(const std::vector<std::string>& args, const rocm_domains& domains);

/// Each rocsys option on one line, under its category, from the catalog.
[[nodiscard]] std::string
options_summary(const rocm_domains& domains);

/// The rocsys options in full, from the catalog: one category, such as "tracing", one
/// option, such as "--trace", or every option for "all". --trace lists its defaults,
/// @p domains.defaults among them, the aliases, and the runtimes, not every supported
/// domain. Nothing for any other topic.
[[nodiscard]] std::optional<std::string>
options_help(std::string_view topic, const rocm_domains& domains);
}  // namespace rocprofsys::rocsys
