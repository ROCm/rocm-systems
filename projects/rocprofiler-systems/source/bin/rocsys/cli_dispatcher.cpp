// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cli_dispatcher.hpp"
#include "rocsys/option_export.hpp"

#include <fmt/base.h>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocprofsys::cli
{
namespace
{
constexpr std::string_view k_help_short        = "-h";
constexpr std::string_view k_help_alt_short    = "-?";
constexpr std::string_view k_help_long         = "--help";
constexpr std::string_view k_help_long_eq      = "--help=";
constexpr std::string_view k_version_long      = "--version";
constexpr std::string_view k_list_presets_long = "--list-presets";
constexpr std::string_view k_explain_long      = "--explain";
constexpr std::string_view k_explain_long_eq   = "--explain=";
constexpr std::string_view k_output_short      = "-o";
constexpr std::string_view k_output_long       = "--output";
constexpr std::string_view k_output_long_eq    = "--output=";
constexpr std::string_view k_output_short_eq   = "-o=";
constexpr std::string_view k_full_short        = "-f";
constexpr std::string_view k_full_long         = "--full";
constexpr std::string_view k_format_json       = "json";
constexpr std::string_view k_format_text       = "text";
constexpr std::string_view k_export            = "export";
constexpr std::string_view k_export_config     = "config";
constexpr std::string_view k_export_summary = "Export the rocsys options as JSON or text";
constexpr std::size_t      k_min_name_column = 14;
constexpr std::string_view k_docs_url =
    "https://rocm.docs.amd.com/projects/rocprofiler-systems/en/latest/";

// One column width for every help row so descriptions stay aligned.
[[nodiscard]] constexpr std::size_t
subcommand_name_column() noexcept
{
    auto width = k_min_name_column;
    for(const auto& spec : k_subcommands)
    {
        width = std::max(width, spec.name.size() + 1);
    }
    return width;
}

[[nodiscard]] std::string
make_usage(std::string_view program)
{
    return fmt::format("{} [subcommand] [options] -- <app> [app-args]", program);
}

[[nodiscard]] std::string
help_hint(std::string_view program)
{
    return fmt::format("Usage: {}\nhint: run '{} --help' for available subcommands.",
                       make_usage(program), program);
}

[[nodiscard]] constexpr int
payload_index(bool strip_subcommand) noexcept
{
    constexpr int k_after_argv0      = 1;
    constexpr int k_index_after_verb = 2;
    return strip_subcommand ? k_index_after_verb : k_after_argv0;
}

[[nodiscard]] bool
is_bare_help_flag(std::string_view token) noexcept
{
    return token == k_help_short || token == k_help_alt_short || token == k_help_long;
}

[[nodiscard]] bool
is_topic_help_flag(std::string_view token) noexcept
{
    return token.starts_with(k_help_long_eq);
}

[[nodiscard]] bool
is_help_flag(std::string_view token) noexcept
{
    return is_bare_help_flag(token) || is_topic_help_flag(token);
}

/// The topic of "--help=<topic>", or nothing for a bare help flag.
[[nodiscard]] std::string_view
help_topic(std::string_view token) noexcept
{
    return token.starts_with(k_help_long_eq) ? token.substr(k_help_long_eq.size())
                                             : std::string_view{};
}

/// How to see the rocsys options in full.
[[nodiscard]] std::string
details_hint(std::string_view program)
{
    return fmt::format(
        "Use '{0} <option> --help' for one rocsys option in full, such as\n"
        "'{0} trace --help', '{0} --help=<category>' for one category,\n"
        "and '{0} --help=all' for every option.\n",
        program);
}

[[nodiscard]] std::string_view
as_text(const char* arg) noexcept
{
    return arg;
}

/// The arguments from @p start on.
[[nodiscard]] std::span<char*>
payload(int argc, char** argv, int start)
{
    return std::span{ argv, static_cast<std::size_t>(argc) }.subspan(
        static_cast<std::size_t>(std::min(start, argc)));
}

/// The arguments in @p args before "--": the rocsys and tool options.
[[nodiscard]] std::span<char*>
before_separator(std::span<char*> args)
{
    return { args.begin(), std::ranges::find(args, std::string_view{ "--" }, as_text) };
}

// "--help=<topic>" is the tool's topic help, so only the bare help flags match.
[[nodiscard]] bool
asks_for_help(int argc, char** argv, int start)
{
    return std::ranges::any_of(before_separator(payload(argc, argv, start)),
                               is_bare_help_flag, as_text);
}

[[nodiscard]] dispatch_result
make_tool_result(const subcommand_spec* spec, bool strip_subcommand, int argc,
                 char** argv)
{
    const auto options =
        before_separator(payload(argc, argv, payload_index(strip_subcommand)));
    const auto topic = std::ranges::find_if(options, is_topic_help_flag, as_text);
    if(spec->make_catalog != nullptr && topic != options.end())
    {
        return { .kind             = dispatch_kind::show_subcommand_help,
                 .spec             = spec,
                 .strip_subcommand = strip_subcommand,
                 .topic            = help_topic(*topic) };
    }
    const auto kind = asks_for_help(argc, argv, payload_index(strip_subcommand))
                          ? dispatch_kind::show_subcommand_help
                          : dispatch_kind::run_subcommand;
    return { .kind = kind, .spec = spec, .strip_subcommand = strip_subcommand };
}

/// The command before its options: "rocsys", or "rocsys python" when the subcommand is
/// typed.
[[nodiscard]] std::string
command_name(std::string_view program, const subcommand_spec& spec, bool strip_subcommand)
{
    return strip_subcommand ? fmt::format("{} {}", program, spec.name)
                            : std::string{ program };
}

/// "put '--' before the application", showing @p app after "--".
[[nodiscard]] std::string
separator_error(std::string_view command, std::string_view app, std::string_view program)
{
    return fmt::format(
        "error: put '--' before the application: {} [options] -- {} [app-args]\n{}",
        command, app, help_hint(program));
}

/// Whether @p token is an option that prints something about the presets and exits.
[[nodiscard]] bool
is_preset_action(std::string_view token) noexcept
{
    return token == k_list_presets_long || token == k_explain_long ||
           token.starts_with(k_explain_long_eq);
}

/// Whether @p options, the ones before "--", make @p spec run no application: a tool help
/// topic, as in "rocsys profile --help=all", or a preset action of a subcommand whose
/// options rocsys reads.
[[nodiscard]] bool
runs_no_application(const subcommand_spec& spec, std::span<char*> options)
{
    return std::ranges::any_of(options, is_topic_help_flag, as_text) ||
           (spec.make_catalog != nullptr &&
            std::ranges::any_of(options, is_preset_action, as_text));
}

/// @p result, or an error when it runs a subcommand with requires_app without "--", or
/// one without requires_app with "--". Options that run no application need no "--".
[[nodiscard]] dispatch_result
check_separator(dispatch_result result, int argc, char** argv, std::string_view program)
{
    if(result.kind != dispatch_kind::run_subcommand)
    {
        return result;
    }
    const auto& spec    = *result.spec;
    const auto  args    = payload(argc, argv, payload_index(result.strip_subcommand));
    const auto  options = before_separator(args);
    const bool  has_separator = options.size() < args.size();
    const auto  command       = command_name(program, spec, result.strip_subcommand);
    if(spec.requires_app && !has_separator && !runs_no_application(spec, options))
    {
        return { .kind          = dispatch_kind::error,
                 .error_message = separator_error(command, "<app>", program) };
    }
    if(!spec.requires_app && has_separator)
    {
        return { .kind = dispatch_kind::error,
                 .error_message =
                     fmt::format("error: {0} runs no application, so it takes no '--'\n"
                                 "hint: run '{0} --help' for its options.",
                                 command) };
    }
    return result;
}

/// What the words after `export config` ask for, or what is wrong with them.
struct config_request
{
    bool                            full = false;
    std::optional<std::string_view> format;
    std::optional<std::string_view> path;
    std::string                     error;
};

/// The spellings of an option that takes a value. short_name is empty when it has none.
struct valued_option
{
    std::string_view long_name;
    std::string_view short_name;
    /// What the value is, for the error when it is missing.
    std::string_view value_kind;
};

constexpr auto k_output_option = valued_option{ .long_name  = k_output_long,
                                                .short_name = k_output_short,
                                                .value_kind = "a path" };
constexpr auto k_format_option =
    valued_option{ .long_name = "--format", .short_name = {}, .value_kind = "a format" };

/// Whether @p value cannot be the value of an option: it is empty, or it is the next
/// option, as in "--output --full". A path that starts with '-' is written "./-name".
[[nodiscard]] bool
is_missing_value(std::string_view value) noexcept
{
    return value.empty() || (value.starts_with('-') && value != k_standard_output);
}

/// One use of a valued_option: the spelling given, its value, and the index after it.
struct option_value
{
    std::string_view name;
    std::string_view value;
    std::size_t      next = 0;
};

/// @p option at @p index of @p options, as "<name> <value>" or "<name>=<value>";
/// nothing when the token there is not one of its spellings.
[[nodiscard]] std::optional<option_value>
read_valued_option(std::span<char*> options, std::size_t index, valued_option option)
{
    const auto token = as_text(options[index]);
    for(const auto name : { option.long_name, option.short_name })
    {
        if(name.empty())
        {
            continue;
        }
        if(token == name)
        {
            const bool has_next = index + 1 < options.size();
            return option_value{ .name  = name,
                                 .value = has_next ? as_text(options[index + 1])
                                                   : std::string_view{},
                                 .next  = index + 2 };
        }
        if(token.starts_with(name) && token.substr(name.size()).starts_with('='))
        {
            return option_value{ .name  = name,
                                 .value = token.substr(name.size() + 1),
                                 .next  = index + 1 };
        }
    }
    return std::nullopt;
}

/// Read the --full, --format, or --output at @p index of @p options, the words after
/// @p command, into @p request. Returns the index of the next option, or options.size()
/// after an error.
[[nodiscard]] std::size_t
read_config_option(std::span<char*> options, std::size_t index, config_request& request,
                   std::string_view command)
{
    const auto token = as_text(options[index]);
    const auto fail  = [&request, &options](std::string message) {
        request.error = std::move(message);
        return options.size();
    };
    const auto unexpected = [&] {
        return fail(
            fmt::format("error: unexpected argument '{}' after '{}'", token, command));
    };
    if(token == k_full_long || token == k_full_short)
    {
        if(request.full)
        {
            return unexpected();
        }
        request.full = true;
        return index + 1;
    }
    for(const auto& [option, slot] : { std::pair{ k_output_option, &request.path },
                                       std::pair{ k_format_option, &request.format } })
    {
        const auto found = read_valued_option(options, index, option);
        if(!found)
        {
            continue;
        }
        if(slot->has_value())
        {
            return unexpected();
        }
        if(is_missing_value(found->value))
        {
            return fail(fmt::format("error: option '{}' requires {}", found->name,
                                    option.value_kind));
        }
        *slot = found->value;
        return found->next;
    }
    return unexpected();
}

/// The --full, the one --format, and the one --output or -o among @p options, the words
/// after @p command.
[[nodiscard]] config_request
read_config_options(std::span<char*> options, std::string_view command)
{
    auto request = config_request{};
    for(std::size_t index = 0; index < options.size();)
    {
        index = read_config_option(options, index, request, command);
    }
    return request;
}

/// The export @p request asks for: the full configuration, or the configuration file as
/// JSON or text, each to its default file unless --output names one. The error message
/// has no hint.
[[nodiscard]] dispatch_result
config_dispatch(const config_request& request)
{
    const auto error = [](std::string message) {
        return dispatch_result{ .kind          = dispatch_kind::error,
                                .error_message = std::move(message) };
    };
    if(!request.error.empty())
    {
        return error(request.error);
    }
    const auto format = request.format.value_or(k_format_json);
    if(format != k_format_json && format != k_format_text)
    {
        return error(fmt::format("error: unknown format '{}'; use {} or {}", format,
                                 k_format_json, k_format_text));
    }
    if(request.full && format == k_format_text)
    {
        return error(
            fmt::format("error: '{}' writes {} only", k_full_long, k_format_json));
    }
    if(request.full)
    {
        return { .kind        = dispatch_kind::export_full_config,
                 .output_path = request.path.value_or(k_default_full_config_file) };
    }
    if(format == k_format_text)
    {
        return { .kind        = dispatch_kind::export_config_text,
                 .output_path = request.path.value_or(k_default_config_text_file) };
    }
    return { .kind        = dispatch_kind::export_config,
             .output_path = request.path.value_or(k_default_config_file) };
}

/// `export` and what follows it: its help, `export config` with its options, or an
/// error.
[[nodiscard]] dispatch_result
export_dispatch(int argc, char** argv, std::string_view program)
{
    const auto args = payload(argc, argv, payload_index(true));
    if(std::ranges::any_of(args, is_bare_help_flag, as_text))
    {
        return { .kind = dispatch_kind::show_export_help };
    }
    const auto hint =
        fmt::format("hint: run '{} {} --help' for what it exports.", program, k_export);
    if(args.empty())
    {
        return { .kind          = dispatch_kind::error,
                 .error_message = fmt::format("error: name what to export: {} {} {}\n{}",
                                              program, k_export, k_export_config, hint) };
    }
    if(as_text(args.front()) != k_export_config)
    {
        return { .kind          = dispatch_kind::error,
                 .error_message = fmt::format("error: unknown export '{}'\n{}",
                                              as_text(args.front()), hint) };
    }
    auto result = config_dispatch(read_config_options(
        args.subspan(1), fmt::format("{} {} {}", program, k_export, k_export_config)));
    if(!result.error_message.empty())
    {
        result.error_message += "\n" + hint;
    }
    return result;
}

// Scan the tool's own options (tokens after argv0 / the verb, before "--").
// When @p flag is "-o", also treat --output, --output=…, and -o=… as present.
[[nodiscard]] bool
option_present_before_separator(int argc, char** argv, int start, std::string_view flag)
{
    for(int idx = start; idx < argc; ++idx)
    {
        const auto arg = std::string_view{ argv[idx] };
        if(arg.empty() || arg == "--")
        {
            return false;
        }
        const auto same_flag = arg == flag;
        const auto output_alias =
            flag == k_output_short &&
            (arg == k_output_long || arg.starts_with(k_output_long_eq) ||
             arg.starts_with(k_output_short_eq));
        if(same_flag || output_alias)
        {
            return true;
        }
    }
    return false;
}

}  // namespace

dispatch_result
parse_dispatch(int argc, char** argv, std::string_view program)
{
    if(argc <= 1)
    {
        return { .kind = dispatch_kind::show_help };
    }

    const auto first = std::string_view{ argv[1] };
    if(is_help_flag(first))
    {
        return { .kind = dispatch_kind::show_help, .topic = help_topic(first) };
    }
    if(first == k_version_long)
    {
        return { .kind = dispatch_kind::show_version };
    }
    if(first == k_export)
    {
        return export_dispatch(argc, argv, program);
    }

    const auto found = std::ranges::find(k_subcommands, first, &subcommand_spec::name);
    if(found != k_subcommands.end())
    {
        // argv = { rocsys, <verb>, ... }: requires_app needs a token after the verb.
        if(found->requires_app && argc < 3)
        {
            return { .kind          = dispatch_kind::error,
                     .error_message = fmt::format(
                         "error: missing application argument\n{}", help_hint(program)) };
        }
        // A plain word right after the verb is an application given without "--".
        // Refuse it before routing help: rocsys would otherwise read its options, and
        // --help, from the application's arguments.
        if(found->requires_app && !std::string_view{ argv[2] }.starts_with('-'))
        {
            return { .kind          = dispatch_kind::error,
                     .error_message = separator_error(command_name(program, *found, true),
                                                      argv[2], program) };
        }
        return check_separator(make_tool_result(found, true, argc, argv), argc, argv,
                               program);
    }

    if(!first.starts_with('-'))
    {
        auto message =
            fmt::format("error: unknown subcommand '{}'\n{}", first, help_hint(program));
        if(asks_for_help(argc, argv, payload_index(true)))
        {
            return { .kind          = dispatch_kind::show_option_help,
                     .topic         = first,
                     .error_message = std::move(message) };
        }
        return { .kind = dispatch_kind::error, .error_message = std::move(message) };
    }

    // Implicit default: first token is a flag or "--". Keep it in the forwarded argv.
    const auto* chosen = &k_subcommands.front();
    return check_separator(make_tool_result(chosen, false, argc, argv), argc, argv,
                           program);
}

std::vector<std::string>
make_forwarded_argv(int argc, char** argv, forward_options options)
{
    std::vector<std::string> args;
    const int                start = payload_index(options.strip_subcommand);
    if(!options.argv0_override.empty())
    {
        args.emplace_back(options.argv0_override);
    }
    else
    {
        args.emplace_back(argv[0]);
    }
    if(!options.extra_flag.empty() &&
       !option_present_before_separator(argc, argv, start, options.extra_flag))
    {
        args.emplace_back(options.extra_flag);
    }
    if(start < argc)
    {
        args.insert(args.end(), argv + start, argv + argc);
    }
    return args;
}

void
print_help(std::ostream& out, std::string_view program, std::string_view options_text)
{
    constexpr auto k_name_column = subcommand_name_column();
    std::string    subcommands;
    for(const auto& spec : k_subcommands)
    {
        subcommands +=
            fmt::format("  {:<{}}{}\n", spec.name, k_name_column, spec.description);
    }
    subcommands += fmt::format("  {:<{}}{}\n", k_export, k_name_column, k_export_summary);

    out << fmt::format(
        R"(Usage:
  {usage}

ROCm Systems Profiler.
Experimental: This is a preview of the rocsys command-line tool.
Commands and workflows are subject to change.

Subcommands:
{subcommands}
rocsys options:
{options}Examples:
  {program} -- ./app
  {program} profile -- ./app
  {program} --trace hip mpi -- ./app
  {program} instrument -- ./app
  {program} rewrite -- ./app
  {program} export config
  {program} export config --format text
  {program} export config --full

Use '{program} <subcommand> --help' for subcommand-specific options.
{details}
Documentation: {docs}
)",
        fmt::arg("usage", make_usage(program)), fmt::arg("subcommands", subcommands),
        fmt::arg("options", options_text), fmt::arg("details", details_hint(program)),
        fmt::arg("program", program), fmt::arg("docs", k_docs_url));
}

void
print_subcommand_help(std::ostream& out, std::string_view program,
                      const subcommand_spec& spec, std::string_view options_text)
{
    out << fmt::format(
        R"(Usage:
  {program} {name} [options]

{description}. Runs {runs}.

{options}{tool}
  Every other option is passed to {tool} unchanged.
  Run '{tool} --help' to list them.
)",
        fmt::arg("program", program), fmt::arg("name", spec.name),
        fmt::arg("description", spec.description),
        fmt::arg("runs", spec.runs.empty() ? spec.binary_name : spec.runs),
        fmt::arg("tool", spec.binary_name),
        fmt::arg("options",
                 spec.takes_rocsys_options ? options_text : std::string_view{}));
}

void
print_export_help(std::ostream& out, std::string_view program)
{
    auto modes = std::vector<std::string_view>{ rocsys::k_common_mode };
    for(const auto& spec : k_subcommands)
    {
        if(spec.make_catalog != nullptr)
        {
            modes.push_back(spec.name);
        }
    }
    out << fmt::format(
        R"(Usage:
  {program} {export} {config} [--format {json}|{text}] [-o, --output <path>]
  {program} {export} {config} {full_short}, {full} [-o, --output <path>]

{summary}.

  {config}         A configuration file to edit: the options that have a
                 default, each set to it, with its description. Options whose
                 default depends on the machine are left out. Written to
                 {config_file}.
  {config} --format {text}
                 The same file as text: a [<mode>.<category>] line starts each
                 section, a '#' line describes each option, and
                 '<option> = <value>' sets it. Written to {text_file}.
  {config} {full}  Every option rocsys reads, with its type, choices, default,
                 and command-line spelling, for a program that builds a rocsys
                 command line. JSON only. Written to {full_file}.

Each file is written in the current directory, or to the --output path;
'--output {stdout}' writes to standard output. An existing file is replaced.
Each option is under a mode: {common} for the rocsys options, which every
subcommand takes, or the subcommand whose option it is.
Modes: {modes}
)",
        fmt::arg("program", program), fmt::arg("export", k_export),
        fmt::arg("config", k_export_config), fmt::arg("full", k_full_long),
        fmt::arg("full_short", k_full_short), fmt::arg("summary", k_export_summary),
        fmt::arg("json", k_format_json), fmt::arg("text", k_format_text),
        fmt::arg("config_file", k_default_config_file),
        fmt::arg("text_file", k_default_config_text_file),
        fmt::arg("full_file", k_default_full_config_file),
        fmt::arg("stdout", k_standard_output), fmt::arg("common", rocsys::k_common_mode),
        fmt::arg("modes", fmt::join(modes, ", ")));
}

}  // namespace rocprofsys::cli
