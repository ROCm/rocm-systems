// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/call_tree_report.hpp"

#include <sys/types.h>

#include <concepts>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace rocprofsys::trace_cache
{
namespace data
{
struct processor_config_t;
}

/// How a call-tree report looks and where it goes; an output without a path is off.
struct report_options
{
    report_settings            settings;
    std::optional<std::string> text_path;
    std::optional<std::string> json_path;
    bool                       should_print_to_stdout{};

    [[nodiscard]] bool has_output() const noexcept
    {
        return text_path.has_value() || json_path.has_value() || should_print_to_stdout;
    }
};

/**
 * @brief Reads the profile settings of this run and names the files of @p process.
 *
 * @param process  Process that the report belongs to.
 * @param basename Name of the report, the base name of its files.
 */
[[nodiscard]] report_options
make_report_options(const data::processor_config_t& process, std::string_view basename);

/// Writes one output file of the report @p name and adds it to the output summary;
/// a file that cannot be written is logged.
void
write_report_file(const std::string& filepath, std::string_view content,
                  std::string_view name, pid_t pid);

/// Writes the outputs of @p report that @p options turns on.
template <typename Report>
    requires requires(const Report& report) {
        { report.text() } -> std::convertible_to<std::string>;
        { report.json() } -> std::convertible_to<std::string>;
    }
void
write_report(const Report& report, const report_options& options, std::string_view name,
             pid_t pid)
{
    if(options.should_print_to_stdout || options.text_path)
    {
        auto const table = report.text();
        if(options.should_print_to_stdout)
        {
            std::cout << table;
        }
        if(options.text_path)
        {
            write_report_file(*options.text_path, table, name, pid);
        }
    }
    if(options.json_path)
    {
        write_report_file(*options.json_path, report.json(), name, pid);
    }
}
}  // namespace rocprofsys::trace_cache
