// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/call_tree_output.hpp"
#include "common/env_vars.hpp"
#include "common/path.hpp"
#include "core/call_tree_report.hpp"
#include "core/config.hpp"
#include "core/output/output_summary.hpp"
#include "core/timemory.hpp"
#include "core/trace_cache/data_types.hpp"
#include "logger/debug.hpp"

#include <fmt/format.h>

#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <sys/types.h>

namespace rocprofsys::trace_cache
{
namespace
{
[[nodiscard]] report_settings
make_report_settings(std::string_view name)
{
    constexpr report_settings k_defaults{};
    auto const                units =
        config::get_setting_value<std::string>(env_vars::TIMING_UNITS).value_or("");
    auto const unit = find_timing_unit(units);
    if(!unit.has_value())
    {
        LOG_WARNING("Unknown {} '{}'; the {} report uses {}", env_vars::TIMING_UNITS,
                    units, name, k_defaults.unit.name);
    }
    // A negative precision is timemory's "use the default" value
    auto const precision =
        config::get_setting_value<std::int16_t>(env_vars::TIMING_PRECISION)
            .value_or(k_defaults.precision);
    return report_settings{
        .flat = config::get_setting_value<bool>(env_vars::FLAT_PROFILE)
                    .value_or(k_defaults.flat),
        .timeline = config::get_setting_value<bool>(env_vars::TIMELINE_PROFILE)
                        .value_or(k_defaults.timeline),
        .collapse_threads = config::get_setting_value<bool>(env_vars::COLLAPSE_THREADS)
                                .value_or(k_defaults.collapse_threads),
        .max_depth = config::get_setting_value<std::uint16_t>(env_vars::MAX_DEPTH)
                         .value_or(k_defaults.max_depth),
        .max_width = config::get_setting_value<std::int32_t>(env_vars::MAX_WIDTH)
                         .value_or(k_defaults.max_width),
        .unit      = unit.value_or(k_defaults.unit),
        .precision = precision >= 0 ? precision : k_defaults.precision,
        .rank      = config::get_mpi_rank_from_env().value_or(k_defaults.rank),
        .mpi_size  = config::get_mpi_world_size_from_env().value_or(k_defaults.mpi_size),
    };
}
}  // namespace

report_options
make_report_options(const data::processor_config_t& process, std::string_view basename)
{
    auto const settings     = make_report_settings(basename);
    auto const is_displayed = settings.max_depth > 0;
    auto const should_write_files =
        is_displayed &&
        config::get_setting_value<bool>(env_vars::FILE_OUTPUT).value_or(true);
    auto const is_root_process = process._pid == process._ppid;
    auto const suffix          = is_root_process ? config::get_output_process_suffix()
                                                 : std::to_string(process._pid);
    // Without the suffix (ROCPROFSYS_USE_PID=OFF) child processes would share one file
    auto const file_name      = is_root_process || settings::use_output_suffix()
                                    ? std::string{ basename }
                                    : fmt::format("{}-{}", basename, process._pid);
    auto const output_path_if = [&](bool enabled, std::string_view extension) {
        return enabled ? std::optional{ get_output_absolute_path(file_name, extension,
                                                                 suffix, "") }
                       : std::nullopt;
    };
    return report_options{
        .settings  = settings,
        .text_path = output_path_if(
            should_write_files &&
                config::get_setting_value<bool>(env_vars::TEXT_OUTPUT).value_or(true),
            "txt"),
        .json_path = output_path_if(
            should_write_files &&
                config::get_setting_value<bool>(env_vars::JSON_OUTPUT).value_or(true),
            "json"),
        .should_print_to_stdout =
            is_displayed &&
            config::get_setting_value<bool>(env_vars::COUT_OUTPUT).value_or(false),
    };
}

void
write_report_file(const std::string& filepath, std::string_view content,
                  std::string_view name, pid_t pid)
{
    std::ofstream file;
    if(!path::create_parent_dirs_and_open_ofstream(file, filepath))
    {
        LOG_ERROR("Failed to open {} output: {}", name, filepath);
        return;
    }
    file << content;
    file.close();
    if(file.fail())
    {
        LOG_ERROR("Failed to write {} output: {}", name, filepath);
        return;
    }
    output::registry::instance().register_file(filepath, pid);
    LOG_INFO("{} output written to: {}", name, filepath);
}
}  // namespace rocprofsys::trace_cache
