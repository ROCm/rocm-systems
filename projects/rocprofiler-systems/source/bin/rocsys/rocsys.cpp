// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cli_dispatcher.hpp"
#include "common/common_utils.hpp"
#include "common/defines.h"
#include "common/env_vars.hpp"
#include "common/path.hpp"
#include "common/preset_registry.hpp"
#include "common/tool_runner.hpp"
#include "rocsys/option_export.hpp"
#include "rocsys/options.hpp"
#include "rocsys/profile/schema.hpp"
#include "rocsys/verb/help.hpp"
#include "rocsys/verb/parse.hpp"

#include "backends/rocprofiler_sdk/backend.hpp"
#include "backends/rocprofiler_sdk/wrapper.hpp"
#include "core/sdk/tracing-config-deps.hpp"
#include "core/sdk/tracing-config.hpp"
#include "parser/schema.hpp"

#include <nlohmann/json_fwd.hpp>
#include <timemory/utility/argparse.hpp>

#include <stdlib.h>  // POSIX ::setenv

#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace
{
constexpr int              k_exec_failure_status = 127;
constexpr int              k_json_indent         = 2;
constexpr std::string_view k_output_prefix       = "ROCPROFSYS: ";

// enable_version exits on success. The exit below runs only if that action did not.
[[noreturn]] int
exit_with_version(std::string_view program)
{
    auto name   = std::string{ program };
    auto parser = tim::argparse::argument_parser{ name };
    parser.enable_version(name, ROCPROFSYS_ARGPARSE_VERSION_INFO);

    auto flag = std::string{ "--version" };
    auto argv = std::array<char*, 2>{ name.data(), flag.data() };
    // enable_version's action calls exit(EXIT_SUCCESS) from parse_args.
    parser.parse_args(2, argv.data());
    std::exit(EXIT_FAILURE);
}

[[nodiscard]] std::string
executable_directory()
{
    // Resolve symlinks. A /usr/bin/rocsys link must find siblings next to the
    // real binary, not next to the link. Same /proc/self/exe assumption as
    // get_rocprofsys_root().
    std::error_code error;
    const auto      canon = std::filesystem::canonical("/proc/self/exe", error);
    if(error)
    {
        return {};
    }
    return rocprofsys::common::path::parent_path(canon.string());
}

[[nodiscard]] int
dispatch_in_process(int argc, char** argv, const rocprofsys::cli::dispatch_result& parsed)
{
    if(parsed.spec == nullptr || !parsed.spec->mode.has_value())
    {
        return EXIT_FAILURE;
    }
    auto forwarded = rocprofsys::cli::make_forwarded_argv(
        argc, argv,
        rocprofsys::cli::forward_options{ .strip_subcommand = parsed.strip_subcommand });
    auto pointers = rocprofsys::common_utils::to_c_argv(forwarded);
    return rocprofsys::common_utils::run_tool(static_cast<int>(forwarded.size()),
                                              pointers.data(), *parsed.spec->mode);
}

[[nodiscard]] int
dispatch_exec(int argc, char** argv, const rocprofsys::cli::dispatch_result& parsed,
              std::string_view program)
{
    if(parsed.spec == nullptr)
    {
        return k_exec_failure_status;
    }
    const auto& spec      = *parsed.spec;
    const auto  directory = executable_directory();
    if(directory.empty())
    {
        std::cerr << program << ": failed to resolve install directory\n";
        return k_exec_failure_status;
    }
    const auto path = (std::filesystem::path{ directory } / spec.binary_name).string();
    auto       forwarded = rocprofsys::cli::make_forwarded_argv(
        argc, argv,
        rocprofsys::cli::forward_options{ .strip_subcommand = parsed.strip_subcommand,
                                                .argv0_override = spec.binary_name,
                                                .extra_flag     = spec.extra_flag });
    auto pointers = rocprofsys::common_utils::to_c_argv(forwarded);
    // path is absolute (sibling of this binary); no PATH search.
    execv(path.c_str(), pointers.data());
    const int exec_error = errno;
    std::cerr << program << ": failed to execute '" << path
              << "': " << std::strerror(exec_error) << '\n';
    return k_exec_failure_status;
}

/// The ROCPROFSYS_ROCM_DOMAINS values the installed rocprofiler-sdk takes, the list the
/// tool checks the variable against, and the ones it traces by default.
[[nodiscard]] rocprofsys::rocsys::rocm_domains
installed_rocm_domains()
{
    using tracing_config_t = rocprofsys::rocprofiler_sdk::tracing_config<
        rocprofsys::backends::rocprofiler_sdk::backend<
            rocprofsys::rocprofiler_sdk::wrapper>,
        rocprofsys::rocprofiler_sdk::default_externals>;
    return { .supported = tracing_config_t::get_domain_choices(),
             .defaults =
                 rocprofsys::parser::split_list(tracing_config_t::get_domain_defaults(),
                                                rocprofsys::parser::k_list_separator)
                     .value_or(std::vector<std::string>{}) };
}

[[nodiscard]] rocprofsys::rocsys::verb::catalog
verb_catalog(const rocprofsys::cli::subcommand_spec& spec)
{
    return spec.make_catalog(std::make_shared<rocprofsys::preset_registry>());
}

void
print_messages(std::string_view label, const std::vector<std::string>& messages)
{
    for(const auto& message : messages)
    {
        std::cerr << label << ": " << message << '\n';
    }
}

/// Set each of @p environment in the process; false, with a message, if one fails.
[[nodiscard]] bool
set_environment(const rocprofsys::parser::value_map_t& environment,
                std::string_view                       program)
{
    for(const auto& [name, value] : environment)
    {
        if(::setenv(name.c_str(), value.c_str(), 1) != 0)
        {
            std::cerr << program << ": failed to set " << name << '\n';
            return false;
        }
    }
    return true;
}

/// Print what rocsys set, as the tool prints what it sets: at log level info or more
/// verbose.
void
print_variables(const rocprofsys::parser::value_map_t& environment)
{
    const auto* log_level = std::getenv(rocprofsys::env_vars::LOG_LEVEL);
    if(log_level != nullptr && rocprofsys::env_vars::log_level_to_verbose(log_level) < 0)
    {
        return;
    }
    auto entries = std::vector<std::string>{};
    auto names   = std::set<std::string>{};
    for(const auto& [name, value] : environment)
    {
        entries.push_back(std::string{ name }.append("=").append(value));
        names.insert(name);
    }
    rocprofsys::common_utils::print_environment(entries, names, false, k_output_prefix);
}

/// Start the tool of @p parsed with @p argv.
[[nodiscard]] int
start_tool(int argc, char** argv, const rocprofsys::cli::dispatch_result& parsed,
           std::string_view program)
{
    return parsed.spec->mode.has_value() ? dispatch_in_process(argc, argv, parsed)
                                         : dispatch_exec(argc, argv, parsed, program);
}

/// Read the rocsys options, then the verb's, set what they write, and start the tool
/// with only the application: the tool reads its settings from the environment.
[[nodiscard]] int
run_verb(const rocprofsys::rocsys::options&      options,
         const rocprofsys::cli::dispatch_result& parsed, char* argv0,
         std::string_view program)
{
    const auto& spec = *parsed.spec;
    if(!spec.mode)
    {
        return EXIT_FAILURE;
    }
    const auto verb =
        rocprofsys::rocsys::verb::parse(verb_catalog(spec), options.tool_args);
    print_messages("warning", verb.warnings);
    if(!verb.errors.empty())
    {
        print_messages("error", verb.errors);
        std::cerr << "hint: run '" << program << " " << spec.name
                  << " --help' for its options.\n";
        return EXIT_FAILURE;
    }
    if(verb.exit_code)
    {
        return *verb.exit_code;
    }
    const auto environment =
        rocprofsys::rocsys::verb::combine(options.environment, verb.environment);
    if(!set_environment(environment, program))
    {
        return EXIT_FAILURE;
    }
    print_variables(environment);
    auto tool_argv = std::vector<std::string>{ argv0, "--" };
    tool_argv.insert(tool_argv.end(), options.command.begin(), options.command.end());
    auto pointers = rocprofsys::common_utils::to_c_argv(tool_argv);
    return rocprofsys::common_utils::run_tool(static_cast<int>(tool_argv.size()),
                                              pointers.data(), *spec.mode);
}

/// Read the rocsys options, set the variables they write, and start the tool with the
/// command line that is left. A subcommand that takes no rocsys options gets the whole
/// command line.
[[nodiscard]] int
run_subcommand(int argc, char** argv, const rocprofsys::cli::dispatch_result& parsed,
               std::string_view program)
{
    if(!parsed.spec->takes_rocsys_options)
    {
        return start_tool(argc, argv, parsed, program);
    }
    const int  first   = parsed.strip_subcommand ? 2 : 1;
    const auto options = rocprofsys::rocsys::parse_options(
        std::vector<std::string>(argv + first, argv + argc), installed_rocm_domains());
    print_messages("warning", options.warnings);
    if(!options.errors.empty())
    {
        print_messages("error", options.errors);
        std::cerr << "hint: run '" << program << " --help' for the rocsys options.\n";
        return EXIT_FAILURE;
    }
    if(parsed.spec->make_catalog != nullptr)
    {
        return run_verb(options, parsed, argv[0], program);
    }
    if(!set_environment(options.environment, program))
    {
        return EXIT_FAILURE;
    }

    // The tool sees the command line without the rocsys options.
    auto tool_argv = std::vector<std::string>(argv, argv + first);
    tool_argv.insert(tool_argv.end(), options.tool_args.begin(), options.tool_args.end());
    if(!options.command.empty())
    {
        tool_argv.emplace_back("--");
        tool_argv.insert(tool_argv.end(), options.command.begin(), options.command.end());
    }
    auto pointers = rocprofsys::common_utils::to_c_argv(tool_argv);
    return start_tool(static_cast<int>(tool_argv.size()), pointers.data(), parsed,
                      program);
}

/// Print @p text, or @p error when the catalog has no such help.
[[nodiscard]] int
print_help_text(const std::optional<std::string>& text, std::string_view error)
{
    if(!text)
    {
        std::cerr << error << '\n';
        return EXIT_FAILURE;
    }
    std::cout << *text;
    return EXIT_SUCCESS;
}

/// The rocsys help, or the help topic after "--help=": a category, or "all".
[[nodiscard]] int
print_rocsys_help(std::string_view program, std::string_view topic)
{
    if(topic.empty())
    {
        rocprofsys::cli::print_help(
            std::cout, program,
            rocprofsys::rocsys::options_summary(installed_rocm_domains()));
        return EXIT_SUCCESS;
    }
    const auto error = "error: unknown help topic '" + std::string{ topic } +
                       "'\nhint: run '" + std::string{ program } +
                       " --help' for the categories.";
    return print_help_text(
        rocprofsys::rocsys::options_help(topic, installed_rocm_domains()), error);
}

/// The help of a verb with a catalog: the summary, or the topic after "--help=", from
/// the rocsys catalog first, then the verb's.
[[nodiscard]] int
print_verb_help(const rocprofsys::cli::dispatch_result& parsed, std::string_view program)
{
    const auto& spec    = *parsed.spec;
    const auto  catalog = verb_catalog(spec);
    const auto  domains = installed_rocm_domains();
    if(parsed.topic.empty())
    {
        std::cout << rocprofsys::rocsys::verb::summary(
            catalog,
            std::string{ program } + " " + std::string{ spec.name } +
                " [options] -- <app> [app-args]",
            rocprofsys::rocsys::options_summary(domains));
        return EXIT_SUCCESS;
    }
    const auto rocsys_text = rocprofsys::rocsys::options_help(parsed.topic, domains);
    const auto verb_text   = rocprofsys::rocsys::verb::topic_help(catalog, parsed.topic);
    if(!rocsys_text && !verb_text)
    {
        std::cerr << "error: unknown help topic '" << parsed.topic << "'\nhint: run '"
                  << program << " " << spec.name << " --help' for the topics.\n";
        return EXIT_FAILURE;
    }
    std::cout << rocsys_text.value_or("") << verb_text.value_or("");
    return EXIT_SUCCESS;
}

/// Write @p text, which the message calls @p what, to @p path, or to standard output for
/// k_standard_output. @p text ends with its own newline.
[[nodiscard]] int
write_export(const std::string& text, std::string_view what, std::string_view path,
             std::string_view program)
{
    if(path == rocprofsys::cli::k_standard_output)
    {
        std::cout << text;
        return EXIT_SUCCESS;
    }
    auto file = std::ofstream{ std::string{ path } };
    if(file)
    {
        file << text;
        file.close();
    }
    if(!file)
    {
        const int write_error = errno;
        std::cerr << program << ": failed to write '" << path
                  << "': " << std::strerror(write_error) << '\n';
        return EXIT_FAILURE;
    }
    std::cout << program << ": wrote the " << what << " to " << path << '\n';
    return EXIT_SUCCESS;
}

/// Write the export @p parsed asks for to its output path.
[[nodiscard]] int
run_export(const rocprofsys::cli::dispatch_result& parsed, std::string_view program)
{
    switch(parsed.kind)
    {
        case rocprofsys::cli::dispatch_kind::export_config:
            return write_export(
                rocprofsys::rocsys::export_config(installed_rocm_domains())
                        .dump(k_json_indent) +
                    '\n',
                "configuration file", parsed.output_path, program);
        case rocprofsys::cli::dispatch_kind::export_config_text:
            return write_export(
                rocprofsys::rocsys::export_config_text(installed_rocm_domains()),
                "configuration file", parsed.output_path, program);
        case rocprofsys::cli::dispatch_kind::export_full_config:
            return write_export(
                rocprofsys::rocsys::export_full_config(installed_rocm_domains())
                        .dump(k_json_indent) +
                    '\n',
                "full configuration", parsed.output_path, program);
        default: throw std::logic_error("run_export: the dispatch is not an export");
    }
}

/// One rocsys option in full, as "rocsys trace --help" asks for "--trace".
[[nodiscard]] int
print_option_help(const rocprofsys::cli::dispatch_result& parsed)
{
    return print_help_text(
        rocprofsys::rocsys::options_help("--" + std::string{ parsed.topic },
                                         installed_rocm_domains()),
        parsed.error_message);
}
}  // namespace

int
main(int argc, char** argv)
{
    const auto program = std::filesystem::path{ argv[0] }.filename().string();
    const auto parsed  = rocprofsys::cli::parse_dispatch(argc, argv, program);

    switch(parsed.kind)
    {
        case rocprofsys::cli::dispatch_kind::show_help:
            return print_rocsys_help(program, parsed.topic);
        case rocprofsys::cli::dispatch_kind::show_subcommand_help:
            if(parsed.spec->make_catalog != nullptr)
            {
                return print_verb_help(parsed, program);
            }
            rocprofsys::cli::print_subcommand_help(
                std::cout, program, *parsed.spec,
                rocprofsys::rocsys::options_summary(installed_rocm_domains()));
            return EXIT_SUCCESS;
        case rocprofsys::cli::dispatch_kind::show_option_help:
            return print_option_help(parsed);
        case rocprofsys::cli::dispatch_kind::show_version:
            return exit_with_version(program);
        case rocprofsys::cli::dispatch_kind::show_export_help:
            rocprofsys::cli::print_export_help(std::cout, program);
            return EXIT_SUCCESS;
        case rocprofsys::cli::dispatch_kind::export_config:
        case rocprofsys::cli::dispatch_kind::export_config_text:
        case rocprofsys::cli::dispatch_kind::export_full_config:
            return run_export(parsed, program);
        case rocprofsys::cli::dispatch_kind::error:
            std::cerr << parsed.error_message << '\n';
            return EXIT_FAILURE;
        case rocprofsys::cli::dispatch_kind::run_subcommand:
            return run_subcommand(argc, argv, parsed, program);
        default: return EXIT_FAILURE;
    }
}
