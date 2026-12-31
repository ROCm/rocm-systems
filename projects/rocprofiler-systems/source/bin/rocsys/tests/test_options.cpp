// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/options.hpp"
#include "rocsys/schema.hpp"

#include "common/env_vars.hpp"
#include "parser/schema.hpp"

#include <gtest/gtest.h>

#include <stdlib.h>  // POSIX ::setenv and ::unsetenv

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::rocsys::testing
{
namespace
{
using tokens = std::vector<std::string>;

/// One command line, the tokens after the subcommand, and what rocsys makes of it.
struct example
{
    tokens              args;
    parser::value_map_t environment;
    tokens              tool_args;
};

/// Domains as an SDK lists them, and the ones the tool traces by default.
rocm_domains
sdk_domains()
{
    return { .supported = { "hip_api", "hip_runtime_api", "hsa_api", "kernel_dispatch",
                            "marker_api", "memory_copy", "rocshmem_api",
                            "scratch_memory" },
             .defaults  = { "hip_runtime_api", "marker_api", "kernel_dispatch",
                            "memory_copy", "scratch_memory" } };
}

/// parse_options() with sdk_domains().
[[nodiscard]] options
parse(const tokens& args)
{
    return parse_options(args, sdk_domains());
}

/// options_help() with sdk_domains().
[[nodiscard]] std::optional<std::string>
help(std::string_view topic)
{
    return options_help(topic, sdk_domains());
}

void
expect_options(const example& item)
{
    const auto found = parse(item.args);
    EXPECT_TRUE(found.errors.empty()) << found.errors.front();
    EXPECT_EQ(found.environment, item.environment);
    EXPECT_EQ(found.tool_args, item.tool_args);
    EXPECT_EQ(found.command, tokens{ "./app" });
}

[[nodiscard]] bool
reports(const tokens& args, std::string_view message)
{
    const auto found = parse(args);
    return std::ranges::any_of(found.errors, [message](const std::string& error) {
        return error.find(message) != std::string::npos;
    });
}

TEST(rocsys_options, accepts_the_jira_examples)
{
    const auto hip      = trace_environment({ "hip" });
    const auto hip_mpi  = trace_environment({ "hip", "mpi" });
    const auto examples = std::vector<example>{
        { .args        = { "--trace", "hip", "--", "./app" },
          .environment = hip,
          .tool_args   = {} },
        { .args        = { "--trace", "hip", "mpi", "--", "./app" },
          .environment = hip_mpi,
          .tool_args   = {} },
        { .args        = { "--trace", "hip,mpi", "--", "./app" },
          .environment = hip_mpi,
          .tool_args   = {} },
        { .args        = { "--trace", "hip,", "mpi", "--", "./app" },
          .environment = hip_mpi,
          .tool_args   = {} },
        { .args        = { "--trace", "hip", "--trace", "mpi", "--", "./app" },
          .environment = hip_mpi,
          .tool_args   = {} },
        { .args        = { "--trace", "hip", "--trace", "hip", "--", "./app" },
          .environment = hip,
          .tool_args   = {} },
        { .args        = { "--trace", "mpi", "--", "./app" },
          .environment = trace_environment({ "mpi" }),
          .tool_args   = {} },
        { .args = { "--output-path", "out", "--log-level", "debug", "--", "./app" },
          .environment = { { env_vars::LOG_LEVEL, "debug" },
                           { env_vars::OUTPUT_PATH, "out" } },
          .tool_args   = {} },
        { .args        = { "-T", "--trace", "hip", "-o", "out", "--", "./app" },
          .environment = hip,
          .tool_args   = { "-T", "-o", "out" } },
        { .args        = { "--gpu=temp", "--trace", "hip", "--", "./app" },
          .environment = hip,
          .tool_args   = { "--gpu=temp" } },
        { .args        = { "--trace", "hip", "--gpu=temp", "--", "./app" },
          .environment = hip,
          .tool_args   = { "--gpu=temp" } },
        { .args        = { "-t", "0", "--trace", "hip", "--", "./app" },
          .environment = hip,
          .tool_args   = { "-t", "0" } },
        { .args        = { "--trace", "kernel_dispatch", "-E", "foo", "--", "./app" },
          .environment = trace_environment({ "kernel_dispatch" }),
          .tool_args   = { "-E", "foo" } },
    };
    for(const auto& item : examples)
    {
        SCOPED_TRACE(::testing::PrintToString(item.args));
        expect_options(item);
    }
}

TEST(rocsys_options, forwards_tool_options_in_order)
{
    const auto found = parse({ "-T", "--trace", "hip", "-o", "out", "prefix",
                               "--preset=balanced", "--", "./app", "--trace", "x" });
    EXPECT_TRUE(found.errors.empty());
    EXPECT_EQ(found.tool_args,
              (tokens{ "-T", "-o", "out", "prefix", "--preset=balanced" }));
    EXPECT_EQ(found.command, (tokens{ "./app", "--trace", "x" }));
    EXPECT_EQ(found.environment, trace_environment({ "hip" }));
}

TEST(rocsys_options, writes_only_given_options)
{
    const auto found = parse({ "-T", "--", "./app" });
    EXPECT_TRUE(found.errors.empty());
    EXPECT_TRUE(found.environment.empty());
    EXPECT_EQ(found.tool_args, tokens{ "-T" });
}

TEST(rocsys_options, does_not_read_the_shell_environment)
{
    ASSERT_EQ(::setenv(env_vars::LOG_LEVEL, "WARNING", 1), 0);
    const auto found = parse({ "--", "./app" });
    ::unsetenv(env_vars::LOG_LEVEL);
    EXPECT_TRUE(found.errors.empty());
    EXPECT_TRUE(found.environment.empty());
}

TEST(rocsys_options, log_level_takes_every_spelling_the_tool_reads)
{
    for(const auto* level : { "trace", "debug", "info", "warn", "warning", "error", "err",
                              "critical", "off" })
    {
        SCOPED_TRACE(level);
        const auto found = parse({ "--log-level", level, "--", "./app" });
        EXPECT_TRUE(found.errors.empty());
        EXPECT_EQ(found.environment,
                  (parser::value_map_t{ { env_vars::LOG_LEVEL, level } }));
    }
}

TEST(rocsys_options, reports_bad_values)
{
    EXPECT_TRUE(reports({ "--trace", "hip", "bogus", "--", "./app" },
                        "invalid value 'bogus' for parameter 'trace'"));
    EXPECT_TRUE(reports({ "--trace", "hip-api", "--", "./app" },
                        "invalid value 'hip-api' for parameter 'trace'"));
    EXPECT_TRUE(reports({ "--trace", "hip", "./app" },
                        "invalid value './app' for parameter 'trace'"));
    EXPECT_TRUE(reports({ "--log-level", "loud", "--", "./app" },
                        "invalid value 'loud' for parameter 'log_level'"));
    EXPECT_TRUE(
        reports({ "--trace", "--", "./app" }, "option '--trace' requires a value"));
}

TEST(rocsys_options, a_renamed_trace_name_is_refused_with_its_new_name)
{
    EXPECT_EQ(parse({ "--trace", "hip-api", "--", "./app" }).errors,
              (tokens{ "invalid value 'hip-api' for parameter 'trace' from command "
                       "line; did you mean 'hip_api'?" }));
    EXPECT_EQ(parse({ "--trace", "mpi", "rocshmem", "--", "./app" }).errors,
              (tokens{ "invalid value 'rocshmem' for parameter 'trace' from command "
                       "line; did you mean 'rocshmem_api'?" }));

    const auto only_hip = rocm_domains{ .supported = { "hip_api" }, .defaults = {} };
    EXPECT_EQ(parse_options({ "--trace", "memory-copy", "--", "./app" }, only_hip).errors,
              (tokens{ "invalid value 'memory-copy' for parameter 'trace' from command "
                       "line" }));
}

TEST(rocsys_options, equals_form_takes_names_separated_by_commas)
{
    const auto found = parse({ "--trace=hip", "mpi", "--", "./app" });
    ASSERT_EQ(found.errors.size(), 1U);
    EXPECT_EQ(found.errors.front(),
              "unexpected argument 'mpi'; did you mean '--trace=hip,mpi'?");
    EXPECT_TRUE(found.tool_args.empty());
    EXPECT_TRUE(parse({ "--trace=hip,mpi", "--", "./app" }).errors.empty());
}

TEST(rocsys_options, a_word_right_after_a_rocsys_value_is_refused)
{
    for(const auto& args : { tokens{ "--log-level", "debug", "extra", "--", "env" },
                             tokens{ "--output-path=out", "extra", "--", "env" } })
    {
        SCOPED_TRACE(args.front());
        const auto found = parse(args);
        ASSERT_EQ(found.errors.size(), 1U);
        EXPECT_EQ(found.errors.front(), "unexpected argument 'extra'");
        EXPECT_TRUE(found.tool_args.empty());
    }
}

TEST(rocsys_options, refuses_a_trace_name_the_installed_sdk_does_not_support)
{
    const auto only_hip = rocm_domains{ .supported = { "hip_api" }, .defaults = {} };
    const auto refused =
        parse_options({ "--trace", "hip", "rocshmem_api", "--", "./app" }, only_hip);
    EXPECT_EQ(refused.errors,
              (tokens{ "invalid value 'rocshmem_api' for parameter 'trace' from "
                       "command line" }));
    EXPECT_TRUE(refused.environment.empty());
    EXPECT_EQ(parse_options({ "--trace", "rccl", "--", "./app" }, only_hip).errors,
              (tokens{ "invalid value 'rccl' for parameter 'trace' from command line" }));

    const auto accepted =
        parse_options({ "--trace", "hip", "mpi", "--", "./app" }, only_hip);
    EXPECT_TRUE(accepted.errors.empty());
    EXPECT_EQ(accepted.environment, trace_environment({ "hip", "mpi" }));
}

TEST(rocsys_options, accepts_every_domain_the_installed_sdk_lists)
{
    const auto found =
        parse({ "--trace", "hip_runtime_api", "scratch_memory", "hsa", "--", "./app" });
    EXPECT_TRUE(found.errors.empty()) << found.errors.front();
    EXPECT_EQ(found.environment.at(env_vars::ROCM_DOMAINS),
              "hip_runtime_api,scratch_memory,hsa_api");
}

TEST(rocsys_options, summary_lists_each_option_on_one_line)
{
    EXPECT_EQ(
        options_summary(sdk_domains()),
        "tracing\n"
        "  --trace        APIs and runtimes to trace; names left out are not traced\n"
        "\n"
        "output\n"
        "  --output-path  Directory for output files\n"
        "\n"
        "logging\n"
        "  --log-level    Log level\n"
        "\n");
}

TEST(rocsys_options, help_prints_a_category_or_one_option_in_full)
{
    const auto* logging =
        "logging\n"
        "  --log-level <value>\n"
        "      Log level\n"
        "      choices: trace debug info warn warning error err critical off\n"
        "      env: ROCPROFSYS_LOG_LEVEL\n"
        "      default: info\n"
        "\n";
    EXPECT_EQ(help("logging"), logging);
    EXPECT_EQ(help("--log-level"), logging);

    EXPECT_EQ(help("--trace"),
              "tracing\n"
              "  --trace <value>\n"
              "      APIs and runtimes to trace; names left out are not traced\n"
              "      choices: hip (hip_api), hsa (hsa_api), rccl (rccl_api), openmp "
              "(ompt), mpi, ucx, openshmem\n"
              "      Run 'rocsys avail -S -d -r ROCM_DOMAINS' to list every supported "
              "SDK trace domain name\n"
              "      deprecated: --traces, use --trace\n"
              "      default: hip_runtime_api,marker_api,kernel_dispatch,memory_copy,"
              "scratch_memory,mpi\n"
              "\n");
    EXPECT_EQ(help("tracing"), help("--trace"));
}

TEST(rocsys_options, traces_still_works_with_one_warning)
{
    const auto found = parse({ "--traces", "hip", "--traces=mpi", "--", "./app" });
    EXPECT_TRUE(found.errors.empty()) << found.errors.front();
    EXPECT_EQ(found.environment, trace_environment({ "hip", "mpi" }));
    EXPECT_EQ(found.warnings,
              (tokens{ "option '--traces' is deprecated and will be removed in a future "
                       "release; use '--trace' instead" }));
    EXPECT_TRUE(parse({ "--trace", "hip", "--", "./app" }).warnings.empty());
}

TEST(rocsys_options, the_old_perfetto_switch_gets_a_hint)
{
    constexpr std::string_view k_hint =
        "\nhint: '--trace' selects what is traced; use '--output-format pftrace' to "
        "choose the Perfetto output";
    for(const auto& args :
        { tokens{ "--trace", "--", "./app" }, tokens{ "--trace=true", "--", "./app" },
          tokens{ "--trace", "false", "--", "./app" } })
    {
        SCOPED_TRACE(::testing::PrintToString(args));
        const auto found = parse(args);
        ASSERT_EQ(found.errors.size(), 1U);
        EXPECT_TRUE(found.errors.front().ends_with(k_hint)) << found.errors.front();
    }
    const auto unknown = parse({ "--trace", "bogus", "--", "./app" });
    ASSERT_FALSE(unknown.errors.empty());
    EXPECT_EQ(unknown.errors.front().find("hint:"), std::string::npos);
}

TEST(rocsys_options, help_all_prints_every_option_in_full)
{
    const auto all = help("all").value_or("");
    for(const auto* usage :
        { "  --trace <value>\n", "  --output-path <value>\n", "  --log-level <value>\n" })
    {
        EXPECT_NE(all.find(usage), std::string::npos) << usage;
    }
}

TEST(rocsys_options, help_has_nothing_for_a_topic_the_catalog_lacks)
{
    EXPECT_EQ(help("bogus"), std::nullopt);
    EXPECT_EQ(help("--bogus"), std::nullopt);
    EXPECT_EQ(help("trace"), std::nullopt);
}
}  // namespace
}  // namespace rocprofsys::rocsys::testing
