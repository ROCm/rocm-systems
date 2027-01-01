// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cli_dispatcher.hpp"
#include "common/tool_runner.hpp"
#include "rocsys/schema.hpp"

#include "parser/schema.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <initializer_list>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using rocprofsys::cli::dispatch_kind;
using rocprofsys::cli::forward_options;
using rocprofsys::cli::k_subcommands;
using rocprofsys::cli::make_forwarded_argv;
using rocprofsys::cli::parse_dispatch;
using rocprofsys::cli::print_help;
using rocprofsys::cli::print_subcommand_help;
using rocprofsys::cli::subcommand_spec;
using rocprofsys::common_utils::tool_mode;

namespace
{
struct argv_builder
{
    std::vector<std::string> storage;
    std::vector<char*>       ptrs;

    explicit argv_builder(std::initializer_list<const char*> args)
    {
        storage.reserve(args.size());
        for(const auto* arg : args)
        {
            storage.emplace_back(arg);
        }
        ptrs.reserve(storage.size());
        for(auto& entry : storage)
        {
            ptrs.push_back(entry.data());
        }
    }

    argv_builder(const argv_builder&)            = delete;
    argv_builder& operator=(const argv_builder&) = delete;
    argv_builder(argv_builder&&)                 = delete;
    argv_builder& operator=(argv_builder&&)      = delete;
    ~argv_builder()                              = default;

    [[nodiscard]] int argc() const noexcept { return static_cast<int>(storage.size()); }

    [[nodiscard]] char** argv() noexcept { return ptrs.data(); }
};

[[nodiscard]] forward_options
instrument_forward(std::string_view extra_flag = {})
{
    return {
        .strip_subcommand = true,
        .argv0_override   = "rocprof-sys-instrument",
        .extra_flag       = extra_flag,
    };
}

[[nodiscard]] int
invalid_subcommand_count()
{
    int invalid = 0;
    for(const auto& spec : k_subcommands)
    {
        const bool unnamed = spec.name.empty();
        const bool duplicate =
            std::ranges::count(k_subcommands, spec.name, &subcommand_spec::name) > 1;
        if(unnamed || duplicate)
        {
            ++invalid;
        }
    }
    return invalid;
}

[[nodiscard]] int
in_process_verb_count()
{
    int count = 0;
    for(const auto& spec : k_subcommands)
    {
        if(spec.mode.has_value())
        {
            ++count;
        }
    }
    return count;
}

std::vector<std::string>
forwarded_args(int argc, char** argv, forward_options options)
{
    return make_forwarded_argv(argc, argv, options);
}

void
expect_message_contains(std::string_view                        text,
                        std::initializer_list<std::string_view> parts,
                        const char*                             context)
{
    for(const auto part : parts)
    {
        EXPECT_NE(text.find(part), std::string_view::npos) << context << ": " << part;
    }
}

void
expect_subcommand_help(std::initializer_list<const char*> tokens, std::string_view name)
{
    auto args   = argv_builder(tokens);
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::show_subcommand_help) << args.storage.back();
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.spec->name, name);
}

void
expect_export_error(std::initializer_list<const char*> tokens, std::string_view message)
{
    auto       args   = argv_builder(tokens);
    const auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::error) << message;
    EXPECT_EQ(result.error_message,
              std::string{ message } +
                  "hint: run 'rocsys export --help' for what it exports.");
}

void
expect_export_output(std::initializer_list<const char*> tokens, std::string_view path,
                     dispatch_kind kind = dispatch_kind::export_config)
{
    auto       args   = argv_builder(tokens);
    const auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, kind) << args.storage.back();
    EXPECT_EQ(result.output_path, path) << args.storage.back();
    EXPECT_EQ(result.spec, nullptr);
}
}  // namespace

TEST(cli_dispatcher_test, no_args_shows_help)
{
    auto args   = argv_builder{ "rocsys" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::show_help);
}

TEST(cli_dispatcher_test, help_flags_show_help)
{
    for(const char* flag : { "--help", "-h", "-?", "--help=all" })
    {
        auto args   = argv_builder{ "rocsys", flag };
        auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
        EXPECT_EQ(result.kind, dispatch_kind::show_help) << flag;
    }
}

TEST(cli_dispatcher_test, a_help_topic_as_the_first_token_is_a_rocsys_topic)
{
    auto bare   = argv_builder{ "rocsys", "--help" };
    auto result = parse_dispatch(bare.argc(), bare.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::show_help);
    EXPECT_EQ(result.topic, "");

    auto topic = argv_builder{ "rocsys", "--help=tracing" };
    result     = parse_dispatch(topic.argc(), topic.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::show_help);
    EXPECT_EQ(result.topic, "tracing");
}

TEST(cli_dispatcher_test, a_word_that_is_not_a_subcommand_asks_for_an_options_help)
{
    for(const char* flag : { "--help", "-h", "-?" })
    {
        auto args   = argv_builder{ "rocsys", "trace", flag };
        auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
        EXPECT_EQ(result.kind, dispatch_kind::show_option_help) << flag;
        EXPECT_EQ(result.topic, "trace") << flag;
        EXPECT_NE(result.error_message.find("error: unknown subcommand 'trace'"),
                  std::string::npos)
            << flag;
    }

    auto after_separator = argv_builder{ "rocsys", "trace", "--", "./app", "--help" };
    EXPECT_EQ(
        parse_dispatch(after_separator.argc(), after_separator.argv(), "rocsys").kind,
        dispatch_kind::error);
}

TEST(cli_dispatcher_test, no_rocsys_option_is_named_like_a_subcommand)
{
    constexpr std::string_view k_long_prefix = "--";
    const auto                 catalog       = rocprofsys::rocsys::make_schema({});
    for(const auto& param : catalog.params())
    {
        if(!param.arg)
        {
            ADD_FAILURE() << param.id << " has no command-line spelling";
            continue;
        }
        const auto name = std::string_view{ *param.arg }.substr(k_long_prefix.size());
        EXPECT_EQ(std::ranges::find(k_subcommands, name, &subcommand_spec::name),
                  k_subcommands.end())
            << name;
    }
}

TEST(cli_dispatcher_test, version_flag_shows_version)
{
    auto args   = argv_builder{ "rocsys", "--version" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::show_version);
}

TEST(cli_dispatcher_test, implicit_default_with_separator)
{
    auto args   = argv_builder{ "rocsys", "--", "./app" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
    EXPECT_EQ(result.spec->mode, tool_mode::run);
    EXPECT_FALSE(result.strip_subcommand);
    EXPECT_EQ(result.spec->name, "profile");
    EXPECT_EQ(result.spec->binary_name, "rocprof-sys-run");
}

TEST(cli_dispatcher_test, implicit_default_with_flags)
{
    auto args   = argv_builder{ "rocsys", "--preset=quick", "--", "./app" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
    EXPECT_EQ(result.spec->mode, tool_mode::run);
    EXPECT_FALSE(result.strip_subcommand);
}

TEST(cli_dispatcher_test, profile_is_in_process_run)
{
    auto args   = argv_builder{ "rocsys", "profile", "--", "./app" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
    EXPECT_EQ(result.spec->mode, tool_mode::run);
    EXPECT_TRUE(result.strip_subcommand);
    EXPECT_EQ(result.spec->name, "profile");
    EXPECT_EQ(result.spec->binary_name, "rocprof-sys-run");
}

TEST(cli_dispatcher_test, sample_and_trace_are_unknown_verbs)
{
    for(const char* verb : { "sample", "trace" })
    {
        auto args   = argv_builder{ "rocsys", verb, "--", "./app" };
        auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
        EXPECT_EQ(result.kind, dispatch_kind::error) << verb;
        expect_message_contains(
            result.error_message,
            { "error:", "unknown subcommand",
              "Usage: rocsys [subcommand] [options] -- <app> [app-args]", "hint:" },
            verb);
    }
}

TEST(cli_dispatcher_test, instrument_execs_sibling_binary)
{
    auto args   = argv_builder{ "rocsys", "instrument", "--", "./app" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
    EXPECT_TRUE(result.strip_subcommand);
    EXPECT_EQ(result.spec->binary_name, "rocprof-sys-instrument");
    EXPECT_TRUE(result.spec->extra_flag.empty());
    EXPECT_FALSE(result.spec->mode.has_value());
}

TEST(cli_dispatcher_test, rewrite_execs_instrument_with_output_flag)
{
    auto args   = argv_builder{ "rocsys", "rewrite", "--", "./app" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
    EXPECT_TRUE(result.strip_subcommand);
    EXPECT_EQ(result.spec->binary_name, "rocprof-sys-instrument");
    EXPECT_EQ(result.spec->extra_flag, "-o");
    EXPECT_FALSE(result.spec->mode.has_value());
}

TEST(cli_dispatcher_test, causal_execs_sibling_binary)
{
    auto args   = argv_builder{ "rocsys", "causal", "--", "./app" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
    EXPECT_EQ(result.spec->binary_name, "rocprof-sys-causal");
}

TEST(cli_dispatcher_test, avail_execs_without_requiring_app)
{
    auto args   = argv_builder{ "rocsys", "avail" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
    EXPECT_EQ(result.spec->binary_name, "rocprof-sys-avail");
    EXPECT_TRUE(result.strip_subcommand);
}

TEST(cli_dispatcher_test, python_execs_sibling_binary)
{
    auto args   = argv_builder{ "rocsys", "python", "--", "script.py" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
    EXPECT_EQ(result.spec->binary_name, "rocprof-sys-python");
}

TEST(cli_dispatcher_test, attach_execs_sibling_binary)
{
    auto args   = argv_builder{ "rocsys", "attach", "--pid=1234" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
    EXPECT_EQ(result.spec->binary_name, "rocprof-sys-attach");
}

TEST(cli_dispatcher_test, subcommand_names_are_unique_and_nonempty)
{
    EXPECT_EQ(invalid_subcommand_count(), 0);
    EXPECT_EQ(k_subcommands.front().name, "profile");
    EXPECT_EQ(k_subcommands.front().mode, tool_mode::run);
    EXPECT_EQ(in_process_verb_count(), 1);
}

TEST(cli_dispatcher_test, unknown_subcommand_is_error)
{
    auto args   = argv_builder{ "rocsys", "foobar" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::error);
    EXPECT_NE(result.error_message.find("error: unknown subcommand"), std::string::npos);
    EXPECT_NE(result.error_message.find(
                  "Usage: rocsys [subcommand] [options] -- <app> [app-args]"),
              std::string::npos);
    EXPECT_NE(result.error_message.find("hint: run 'rocsys --help'"), std::string::npos);
}

TEST(cli_dispatcher_test, profile_without_app_is_error)
{
    auto args   = argv_builder{ "rocsys", "profile" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::error);
    EXPECT_NE(result.error_message.find("error: missing application argument"),
              std::string::npos);
    EXPECT_NE(result.error_message.find(
                  "Usage: rocsys [subcommand] [options] -- <app> [app-args]"),
              std::string::npos);
    EXPECT_NE(result.error_message.find("hint:"), std::string::npos);
}

TEST(cli_dispatcher_test, an_application_without_the_separator_is_an_error)
{
    const auto expect_refused = [](std::initializer_list<const char*> tokens,
                                   std::string_view                   shown) {
        auto args   = argv_builder{ tokens };
        auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
        EXPECT_EQ(result.kind, dispatch_kind::error);
        EXPECT_EQ(result.error_message.find(shown), 0U) << result.error_message;
        EXPECT_NE(result.error_message.find(
                      "Usage: rocsys [subcommand] [options] -- <app> [app-args]"),
                  std::string::npos);
    };
    expect_refused({ "rocsys", "python", "./script.py", "--log-level", "info" },
                   "error: put '--' before the application: rocsys python [options] -- "
                   "./script.py [app-args]\n");
    expect_refused({ "rocsys", "python", "./script.py", "--help" },
                   "error: put '--' before the application: rocsys python [options] -- "
                   "./script.py [app-args]\n");
    expect_refused({ "rocsys", "profile", "./app" },
                   "error: put '--' before the application: rocsys profile [options] -- "
                   "./app [app-args]\n");
    expect_refused({ "rocsys", "causal", "./app" },
                   "error: put '--' before the application: rocsys causal [options] -- "
                   "./app [app-args]\n");
    expect_refused({ "rocsys", "python", "-v", "./script.py", "--log-level", "info" },
                   "error: put '--' before the application: rocsys python [options] -- "
                   "<app> [app-args]\n");
    expect_refused({ "rocsys", "rewrite", "-o", "out.inst", "./transpose" },
                   "error: put '--' before the application: rocsys rewrite [options] -- "
                   "<app> [app-args]\n");
    expect_refused({ "rocsys", "--trace", "hip", "./app" },
                   "error: put '--' before the application: rocsys [options] -- <app> "
                   "[app-args]\n");
    expect_refused({ "rocsys", "profile", "--preset", "balanced", "--cpu" },
                   "error: put '--' before the application: rocsys profile [options] -- "
                   "<app> [app-args]\n");
}

TEST(cli_dispatcher_test, a_subcommand_without_an_application_refuses_the_separator)
{
    const auto expect_refused = [](std::initializer_list<const char*> tokens,
                                   std::string_view                   message) {
        auto args   = argv_builder{ tokens };
        auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
        EXPECT_EQ(result.kind, dispatch_kind::error);
        EXPECT_EQ(result.error_message, message);
    };
    expect_refused({ "rocsys", "attach", "--log-level", "info", "--", "-p", "1" },
                   "error: rocsys attach runs no application, so it takes no '--'\n"
                   "hint: run 'rocsys attach --help' for its options.");
    expect_refused({ "rocsys", "avail", "--", "gpu" },
                   "error: rocsys avail runs no application, so it takes no '--'\n"
                   "hint: run 'rocsys avail --help' for its options.");
}

TEST(cli_dispatcher_test, the_separator_rule_leaves_other_forms_alone)
{
    const auto expect_kind = [](std::initializer_list<const char*> tokens,
                                dispatch_kind                      expected) {
        auto args = argv_builder{ tokens };
        EXPECT_EQ(parse_dispatch(args.argc(), args.argv(), "rocsys").kind, expected)
            << ::testing::PrintToString(args.storage);
    };
    constexpr auto k_run = dispatch_kind::run_subcommand;
    expect_kind({ "rocsys", "python", "--", "./script.py", "--log-level", "info" },
                k_run);
    expect_kind({ "rocsys", "rewrite", "-o", "out", "--", "./app" }, k_run);
    expect_kind({ "rocsys", "profile", "--preset", "balanced", "--cpu", "--" }, k_run);
    expect_kind({ "rocsys", "python", "--help" }, dispatch_kind::show_subcommand_help);
    expect_kind({ "rocsys", "python", "--help=all" }, k_run);
    // rocprof-sys-avail reads a plain first token as its REGEX_FILTER.
    expect_kind({ "rocsys", "avail", "gpu" }, k_run);
    expect_kind({ "rocsys", "attach", "-p", "1" }, k_run);
    // rocprof-sys-attach answers a missing or plain pid with its own -p <pid> usage.
    expect_kind({ "rocsys", "attach" }, k_run);
    expect_kind({ "rocsys", "attach", "1234" }, k_run);
}

TEST(cli_dispatcher_test, a_preset_action_needs_no_separator)
{
    const auto kind_of = [](std::initializer_list<const char*> tokens) {
        auto args = argv_builder{ tokens };
        return parse_dispatch(args.argc(), args.argv(), "rocsys").kind;
    };
    constexpr auto k_run = dispatch_kind::run_subcommand;
    EXPECT_EQ(kind_of({ "rocsys", "profile", "--list-presets" }), k_run);
    EXPECT_EQ(kind_of({ "rocsys", "--list-presets" }), k_run);
    EXPECT_EQ(kind_of({ "rocsys", "profile", "--explain", "balanced" }), k_run);
    EXPECT_EQ(kind_of({ "rocsys", "profile", "--explain=balanced" }), k_run);
    EXPECT_EQ(kind_of({ "rocsys", "profile", "--list-presets", "--" }), k_run);
    // rocsys does not read the options of instrument, so it cannot know what they do.
    EXPECT_EQ(kind_of({ "rocsys", "instrument", "--list-presets" }),
              dispatch_kind::error);
}

TEST(cli_dispatcher_test, subcommand_help_flags_show_rocsys_help)
{
    for(const char* name :
        { "profile", "avail", "attach", "causal", "instrument", "rewrite", "python" })
    {
        for(const char* flag : { "--help", "-h", "-?" })
        {
            SCOPED_TRACE(name);
            expect_subcommand_help({ "rocsys", name, flag }, name);
        }
    }
}

TEST(cli_dispatcher_test, help_flag_anywhere_before_the_separator)
{
    expect_subcommand_help(
        { "rocsys", "instrument", "--trace", "hip", "-h", "--", "./app" }, "instrument");
}

TEST(cli_dispatcher_test, implicit_profile_help)
{
    auto args   = argv_builder{ "rocsys", "--trace", "hip", "--help" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::show_subcommand_help);
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.spec->name, "profile");
    EXPECT_FALSE(result.strip_subcommand);
}

TEST(cli_dispatcher_test, help_after_the_separator_goes_to_the_app)
{
    auto args   = argv_builder{ "rocsys", "python", "--", "./script.py", "--help" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
}

TEST(cli_dispatcher_test, a_verb_with_a_catalog_answers_its_help_topics)
{
    auto args   = argv_builder{ "rocsys", "profile", "--help=all" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::show_subcommand_help);
    EXPECT_TRUE(result.strip_subcommand);
    EXPECT_EQ(result.topic, "all");

    auto implicit = argv_builder{ "rocsys", "--preset=balanced", "--help=sampling" };
    result        = parse_dispatch(implicit.argc(), implicit.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::show_subcommand_help);
    ASSERT_NE(result.spec, nullptr);
    EXPECT_EQ(result.spec->name, "profile");
    EXPECT_EQ(result.topic, "sampling");
}

TEST(cli_dispatcher_test, help_topic_of_a_verb_without_a_catalog_goes_to_the_tool)
{
    auto args   = argv_builder{ "rocsys", "instrument", "--help=all" };
    auto result = parse_dispatch(args.argc(), args.argv(), "rocsys");
    EXPECT_EQ(result.kind, dispatch_kind::run_subcommand);
    EXPECT_TRUE(result.strip_subcommand);
}

TEST(cli_dispatcher_test, print_subcommand_help_layout)
{
    const auto instrument =
        std::ranges::find(k_subcommands, "instrument", &subcommand_spec::name);
    ASSERT_NE(instrument, k_subcommands.end());
    std::ostringstream out;
    print_subcommand_help(out, "rocsys", *instrument, "<rocsys options>\n\n");
    EXPECT_EQ(out.str(),
              "Usage:\n"
              "  rocsys instrument [options]\n"
              "\n"
              "Runtime instrumentation profiling. Runs rocprof-sys-instrument.\n"
              "\n"
              "<rocsys options>\n"
              "\n"
              "rocprof-sys-instrument\n"
              "  Every other option is passed to rocprof-sys-instrument unchanged.\n"
              "  Run 'rocprof-sys-instrument --help' to list them.\n");
}

TEST(cli_dispatcher_test, rewrite_help_says_what_it_writes)
{
    const auto rewrite =
        std::ranges::find(k_subcommands, "rewrite", &subcommand_spec::name);
    ASSERT_NE(rewrite, k_subcommands.end());
    std::ostringstream out;
    print_subcommand_help(out, "rocsys", *rewrite, "<rocsys options>\n\n");
    EXPECT_EQ(
        out.str(),
        "Usage:\n"
        "  rocsys rewrite [options]\n"
        "\n"
        "Binary rewrite application. Runs rocprof-sys-instrument with the -o option "
        "to generate an instrumented binary, such as app.inst for ./app.\n"
        "\n"
        "rocprof-sys-instrument\n"
        "  Every other option is passed to rocprof-sys-instrument unchanged.\n"
        "  Run 'rocprof-sys-instrument --help' to list them.\n");
}

TEST(cli_dispatcher_test, rewrite_avail_and_causal_help_leave_out_the_rocsys_options)
{
    for(const auto& spec : k_subcommands)
    {
        std::ostringstream out;
        print_subcommand_help(out, "rocsys", spec, "<rocsys options>\n\n");
        const bool left_out =
            spec.name == "rewrite" || spec.name == "avail" || spec.name == "causal";
        EXPECT_EQ(out.str().find("<rocsys options>") == std::string::npos, left_out)
            << spec.name;
    }
}

TEST(cli_dispatcher_test, make_forwarded_argv_strips_subcommand)
{
    auto args = argv_builder{ "rocsys", "profile", "--preset=quick", "--", "./app" };
    auto fwd  = forwarded_args(args.argc(), args.argv(),
                               forward_options{ .strip_subcommand = true });
    ASSERT_EQ(fwd.size(), 4U);
    EXPECT_EQ(fwd[0], "rocsys");
    EXPECT_EQ(fwd[1], "--preset=quick");
    EXPECT_EQ(fwd[2], "--");
    EXPECT_EQ(fwd[3], "./app");
}

TEST(cli_dispatcher_test, make_forwarded_argv_prepends_rewrite_output_flag)
{
    auto args = argv_builder{ "rocsys", "rewrite", "--", "./app" };
    auto fwd  = forwarded_args(args.argc(), args.argv(), instrument_forward("-o"));
    ASSERT_EQ(fwd.size(), 4U);
    EXPECT_EQ(fwd[0], "rocprof-sys-instrument");
    EXPECT_EQ(fwd[1], "-o");
    EXPECT_EQ(fwd[2], "--");
    EXPECT_EQ(fwd[3], "./app");
}

TEST(cli_dispatcher_test, make_forwarded_argv_skips_rewrite_flag_if_output_present)
{
    auto args = argv_builder{ "rocsys", "rewrite", "-o", "app.inst", "--", "./app" };
    auto fwd  = forwarded_args(args.argc(), args.argv(), instrument_forward("-o"));
    ASSERT_EQ(fwd.size(), 5U);
    EXPECT_EQ(fwd[0], "rocprof-sys-instrument");
    EXPECT_EQ(fwd[1], "-o");
    EXPECT_EQ(fwd[2], "app.inst");
    EXPECT_EQ(fwd[3], "--");
    EXPECT_EQ(fwd[4], "./app");
}

TEST(cli_dispatcher_test, make_forwarded_argv_skips_rewrite_flag_if_long_output_present)
{
    auto args = argv_builder{ "rocsys", "rewrite", "--output=app.inst", "--", "./app" };
    auto fwd  = forwarded_args(args.argc(), args.argv(), instrument_forward("-o"));
    ASSERT_EQ(fwd.size(), 4U);
    EXPECT_EQ(fwd[0], "rocprof-sys-instrument");
    EXPECT_EQ(fwd[1], "--output=app.inst");
}

TEST(cli_dispatcher_test, make_forwarded_argv_keeps_implicit_args)
{
    auto args = argv_builder{ "rocsys", "--", "./app" };
    auto fwd  = forwarded_args(args.argc(), args.argv(), forward_options{});
    ASSERT_EQ(fwd.size(), 3U);
    EXPECT_EQ(fwd[0], "rocsys");
    EXPECT_EQ(fwd[1], "--");
    EXPECT_EQ(fwd[2], "./app");
}

TEST(cli_dispatcher_test, make_forwarded_argv_overrides_argv0)
{
    auto args = argv_builder{ "rocsys", "instrument", "--help" };
    auto fwd  = forwarded_args(args.argc(), args.argv(), instrument_forward());
    ASSERT_EQ(fwd.size(), 2U);
    EXPECT_EQ(fwd[0], "rocprof-sys-instrument");
    EXPECT_EQ(fwd[1], "--help");
}

TEST(cli_dispatcher_test, print_help_lists_subcommands_and_example)
{
    std::ostringstream out;
    print_help(out, "rocsys", "<rocsys options>\n\n");
    const auto text = out.str();
    EXPECT_NE(text.find("Usage:\n  rocsys [subcommand] [options] -- <app> [app-args]\n"),
              std::string::npos);
    EXPECT_NE(text.find("rocsys options:\n<rocsys options>\n\nExamples:\n"),
              std::string::npos)
        << text;
    EXPECT_NE(
        text.find("Use 'rocsys <subcommand> --help' for subcommand-specific options.\n"
                  "Use 'rocsys <option> --help' for one rocsys option in full, such "
                  "as\n'rocsys trace --help', 'rocsys --help=<category>' for one "
                  "category,\nand 'rocsys --help=all' for every option.\n\n"
                  "Documentation: "),
        std::string::npos)
        << text;
    EXPECT_NE(text.find("rocsys --trace hip mpi -- ./app"), std::string::npos);
    EXPECT_NE(text.find("ROCm Systems Profiler."), std::string::npos);
    EXPECT_NE(text.find("Experimental: This is a preview of the rocsys command-line "
                        "tool."),
              std::string::npos);
    EXPECT_NE(text.find("Commands and workflows are subject to change."),
              std::string::npos);
    EXPECT_EQ(text.find("unified command-line entry point"), std::string::npos);
    EXPECT_NE(text.find("rocsys -- ./app"), std::string::npos);
    EXPECT_NE(text.find("rocsys profile -- ./app"), std::string::npos);
    EXPECT_NE(text.find("rocsys rewrite -- ./app"), std::string::npos);
    EXPECT_NE(
        text.find("Documentation: "
                  "https://rocm.docs.amd.com/projects/rocprofiler-systems/en/latest/"),
        std::string::npos);
    EXPECT_EQ(text.find("  sample"), std::string::npos);
    EXPECT_EQ(text.find("  trace"), std::string::npos);
    const auto profile    = text.find("\n  profile       ");
    const auto avail      = text.find("\n  avail         ");
    const auto attach     = text.find("\n  attach        ");
    const auto causal     = text.find("\n  causal        ");
    const auto instrument = text.find("\n  instrument    ");
    const auto rewrite    = text.find("\n  rewrite       ");
    const auto python     = text.find("\n  python        ");
    ASSERT_NE(profile, std::string::npos);
    ASSERT_NE(avail, std::string::npos);
    ASSERT_NE(attach, std::string::npos);
    ASSERT_NE(causal, std::string::npos);
    ASSERT_NE(instrument, std::string::npos);
    ASSERT_NE(rewrite, std::string::npos);
    ASSERT_NE(python, std::string::npos);
    EXPECT_LT(profile, avail);
    EXPECT_LT(avail, attach);
    EXPECT_LT(attach, causal);
    EXPECT_LT(causal, instrument);
    EXPECT_LT(instrument, rewrite);
    EXPECT_LT(rewrite, python);
    const auto export_row =
        text.find("\n  export        Export the rocsys options as JSON or text\n");
    ASSERT_NE(export_row, std::string::npos) << text;
    EXPECT_LT(python, export_row);
    EXPECT_NE(text.find("\n  rocsys export config\n  rocsys export config --format text\n"
                        "  rocsys export config --full\n"),
              std::string::npos)
        << text;
}

TEST(cli_dispatcher_test, export_config_writes_the_default_file_and_runs_no_subcommand)
{
    expect_export_output({ "rocsys", "export", "config" }, "rocsys-config.json");
}

TEST(cli_dispatcher_test, export_config_full_writes_its_own_default_file)
{
    expect_export_output({ "rocsys", "export", "config", "--full" },
                         "rocsys-config-full.json", dispatch_kind::export_full_config);
    expect_export_output({ "rocsys", "export", "config", "-f" },
                         "rocsys-config-full.json", dispatch_kind::export_full_config);
}

TEST(cli_dispatcher_test, export_config_output_names_the_file_in_each_spelling)
{
    expect_export_output({ "rocsys", "export", "config", "--output", "out/a.json" },
                         "out/a.json");
    expect_export_output({ "rocsys", "export", "config", "--output=out/a.json" },
                         "out/a.json");
    expect_export_output({ "rocsys", "export", "config", "-o", "out/a.json" },
                         "out/a.json");
    expect_export_output({ "rocsys", "export", "config", "-o=out/a.json" }, "out/a.json");
    expect_export_output({ "rocsys", "export", "config", "--output", "-" }, "-");
}

TEST(cli_dispatcher_test, export_config_takes_full_and_output_in_either_order)
{
    expect_export_output({ "rocsys", "export", "config", "--full", "-o", "a.json" },
                         "a.json", dispatch_kind::export_full_config);
    expect_export_output({ "rocsys", "export", "config", "--output=a.json", "-f" },
                         "a.json", dispatch_kind::export_full_config);
}

TEST(cli_dispatcher_test, export_config_options_need_a_path_and_come_once)
{
    expect_export_error({ "rocsys", "export", "config", "--output" },
                        "error: option '--output' requires a path\n");
    expect_export_error({ "rocsys", "export", "config", "-f", "-o=" },
                        "error: option '-o' requires a path\n");
    expect_export_error({ "rocsys", "export", "config", "--output", "--full" },
                        "error: option '--output' requires a path\n");
    expect_export_error({ "rocsys", "export", "config", "-o", "-f" },
                        "error: option '-o' requires a path\n");
    expect_export_error(
        { "rocsys", "export", "config", "-o", "a.json", "b.json" },
        "error: unexpected argument 'b.json' after 'rocsys export config'\n");
    expect_export_error(
        { "rocsys", "export", "config", "--output=a.json", "--output=b.json" },
        "error: unexpected argument '--output=b.json' after 'rocsys export config'\n");
    expect_export_error({ "rocsys", "export", "config", "--full", "-f" },
                        "error: unexpected argument '-f' after 'rocsys export config'\n");
    expect_export_error(
        { "rocsys", "export", "config", "--full=yes" },
        "error: unexpected argument '--full=yes' after 'rocsys export config'\n");
}

TEST(cli_dispatcher_test, export_config_format_chooses_json_or_text)
{
    expect_export_output({ "rocsys", "export", "config", "--format", "text" },
                         "rocsys-config.txt", dispatch_kind::export_config_text);
    expect_export_output(
        { "rocsys", "export", "config", "--format=text", "-o", "my.txt" }, "my.txt",
        dispatch_kind::export_config_text);
    expect_export_output({ "rocsys", "export", "config", "--format", "json" },
                         "rocsys-config.json");
    expect_export_output({ "rocsys", "export", "config", "-f", "--format=json" },
                         "rocsys-config-full.json", dispatch_kind::export_full_config);
}

TEST(cli_dispatcher_test, export_config_format_needs_a_known_format_once)
{
    expect_export_error({ "rocsys", "export", "config", "--format" },
                        "error: option '--format' requires a format\n");
    expect_export_error({ "rocsys", "export", "config", "--format", "--full" },
                        "error: option '--format' requires a format\n");
    expect_export_error({ "rocsys", "export", "config", "--format", "yaml" },
                        "error: unknown format 'yaml'; use json or text\n");
    expect_export_error(
        { "rocsys", "export", "config", "--format=text", "--format=json" },
        "error: unexpected argument '--format=json' after 'rocsys export config'\n");
    expect_export_error({ "rocsys", "export", "config", "--full", "--format", "text" },
                        "error: '--full' writes json only\n");
}

TEST(cli_dispatcher_test, a_help_flag_after_export_shows_its_help)
{
    for(const char* flag : { "--help", "-h", "-?" })
    {
        auto bare        = argv_builder{ "rocsys", "export", flag };
        auto with_config = argv_builder{ "rocsys", "export", "config", "--full", flag };
        EXPECT_EQ(parse_dispatch(bare.argc(), bare.argv(), "rocsys").kind,
                  dispatch_kind::show_export_help)
            << flag;
        EXPECT_EQ(parse_dispatch(with_config.argc(), with_config.argv(), "rocsys").kind,
                  dispatch_kind::show_export_help)
            << flag;
    }
}

TEST(cli_dispatcher_test, export_needs_the_config_target)
{
    expect_export_error({ "rocsys", "export" },
                        "error: name what to export: rocsys export config\n");
    expect_export_error({ "rocsys", "export", "schema" },
                        "error: unknown export 'schema'\n");
    expect_export_error(
        { "rocsys", "export", "config", "out.json" },
        "error: unexpected argument 'out.json' after 'rocsys export config'\n");
}

TEST(cli_dispatcher_test, export_help_names_each_form_and_the_modes)
{
    std::ostringstream out;
    rocprofsys::cli::print_export_help(out, "rocsys");
    const auto text = out.str();
    EXPECT_EQ(text.rfind("Usage:\n"
                         "  rocsys export config [--format json|text] [-o, --output "
                         "<path>]\n"
                         "  rocsys export config -f, --full [-o, --output <path>]\n\n"
                         "Export the rocsys options as JSON or text.\n",
                         0),
              0U)
        << text;
    EXPECT_NE(text.find("rocsys-config.json.\n"), std::string::npos) << text;
    EXPECT_NE(text.find("\n  config --format text\n"), std::string::npos) << text;
    EXPECT_NE(text.find("rocsys-config.txt.\n"), std::string::npos) << text;
    EXPECT_NE(text.find("\n  config --full  Every option rocsys reads"),
              std::string::npos)
        << text;
    EXPECT_NE(text.find("rocsys-config-full.json.\n"), std::string::npos) << text;
    EXPECT_NE(text.find("'--output -' writes"), std::string::npos) << text;
    EXPECT_NE(text.find("\nModes: common, profile\n"), std::string::npos) << text;
}
