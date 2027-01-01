// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/profile/schema.hpp"
#include "rocsys/schema.hpp"
#include "rocsys/verb/help.hpp"
#include "rocsys/verb/parse.hpp"

#include "parser/cli_parser.hpp"
#include "parser/schema.hpp"

#include "common/env_vars.hpp"
#include "common/preset_registry.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <signal.h>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::rocsys::testing
{
namespace
{
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::StartsWith;

verb::catalog
profile_catalog()
{
    return profile::make_catalog(std::make_shared<preset_registry>());
}

verb::result
parse(const std::vector<std::string>& args)
{
    return verb::parse(profile_catalog(), args);
}

/// The value @p parsed writes to @p variable, or "<unset>".
std::string
value_of(const verb::result& parsed, std::string_view variable)
{
    const auto found = parsed.environment.find(variable);
    return found == parsed.environment.end() ? "<unset>" : found->second;
}

/// Every variable a rocsys option writes: its rows' and what --traces writes.
std::set<std::string, std::less<>>
rocsys_variables()
{
    auto variables = std::set<std::string, std::less<>>{};
    for(const auto& param : make_schema({}).params())
    {
        if(param.env)
        {
            variables.insert(*param.env);
        }
    }
    for(const auto& item : traces_environment({ "mpi" }))
    {
        variables.insert(item.first);
    }
    return variables;
}

/// The variables a spelled row writes: its own, and those of the rows it assigns,
/// forwards to, or flags.
std::vector<std::string>
written_by(const parser::schema& rows, const parser::schema_param& param)
{
    auto targets = param.forwards;
    for(const auto& item : param.assigns)
    {
        targets.push_back(item.first);
    }
    for(const auto& item : param.choice_flags)
    {
        targets.push_back(item.first);
    }
    auto variables = std::vector<std::string>{};
    if(param.env)
    {
        variables.push_back(*param.env);
    }
    for(const auto& target : targets)
    {
        const auto* found = rows.find_param(target);
        if(found != nullptr && found->env)
        {
            variables.push_back(*found->env);
        }
    }
    return variables;
}

TEST(profile_schema, parser_accepts_the_catalog)
{
    EXPECT_NO_THROW(static_cast<void>(
        verb::make_parser(profile_catalog(), parser::unknown_option::report)));
}

TEST(profile_schema, output_switches_and_options_not_ported_are_not_spelled)
{
    const auto catalog = profile_catalog();
    for(const auto* spelling : { "--trace",
                                 "-T",
                                 "--profile",
                                 "-P",
                                 "--flat-profile",
                                 "-F",
                                 "--use-rocpd",
                                 "--rocm",
                                 "--parallel",
                                 "-I",
                                 "--include",
                                 "-E",
                                 "--exclude",
                                 "-o",
                                 "--output",
                                 "--use-mpip",
                                 "--use-rcclp",
                                 "--use-ompt",
                                 "--use-ucx",
                                 "--use-openshmem",
                                 "--mode",
                                 "--host",
                                 "-H",
                                 "--device",
                                 "-D",
                                 "--wait",
                                 "-w",
                                 "--duration",
                                 "-d",
                                 "--periods",
                                 "--profile-format",
                                 "--verbose",
                                 "-v",
                                 "--debug",
                                 "--balanced",
                                 "--use-causal",
                                 "--export-config" })
    {
        SCOPED_TRACE(spelling);
        EXPECT_EQ(catalog.schema.find_param_by_arg(spelling), nullptr);
    }
}

TEST(profile_schema, no_row_is_deprecated_and_none_has_a_shorthand)
{
    const auto catalog = profile_catalog();
    for(const auto& param : catalog.schema.params())
    {
        SCOPED_TRACE(param.id);
        EXPECT_FALSE(param.deprecated.has_value());
        EXPECT_THAT(param.arg_aliases, IsEmpty());
        EXPECT_THAT(param.arg.value_or("--long"), StartsWith("--"));
    }
}

TEST(profile_schema, every_row_but_the_actions_and_shortcuts_has_a_default)
{
    const auto catalog = profile_catalog();
    auto       without = std::set<std::string, std::less<>>{};
    for(const auto& param : catalog.schema.params())
    {
        if(!param.default_value)
        {
            without.insert(param.id);
        }
    }
    EXPECT_EQ(without, (std::set<std::string, std::less<>>{ "cpu", "explain", "gpu",
                                                            "preset", "sample" }));
}

TEST(profile_schema, defaults_write_nothing)
{
    const auto parsed = parse({});
    EXPECT_THAT(parsed.errors, IsEmpty());
    EXPECT_THAT(parsed.environment, IsEmpty());
    EXPECT_EQ(parsed.exit_code, std::nullopt);
}

TEST(profile_schema, system_defaults_are_the_runtimes)
{
    const auto catalog    = profile_catalog();
    const auto default_of = [&catalog](std::string_view param_id) {
        const auto* param = catalog.schema.find_param(param_id);
        return param == nullptr ? std::string{ "<no row>" }
                                : param->default_value.value_or("<none>");
    };
    EXPECT_EQ(default_of("sampling_cputime_signal"), std::to_string(SIGPROF));
    EXPECT_EQ(default_of("sampling_realtime_signal"), std::to_string(SIGRTMIN));
    EXPECT_EQ(default_of("sampling_overflow_signal"), std::to_string(SIGRTMIN + 1));
    const auto threads = std::stoi(default_of("thread_pool_size"));
    EXPECT_GE(threads, 1);
    EXPECT_LE(threads, 4);
}

TEST(profile_schema, no_profile_spelling_is_a_rocsys_spelling)
{
    const auto rocsys_schema = make_schema({});
    const auto catalog       = profile_catalog();
    for(const auto& param : catalog.schema.params())
    {
        auto spellings = param.arg_aliases;
        if(param.arg)
        {
            spellings.push_back(*param.arg);
        }
        for(const auto& spelling : spellings)
        {
            SCOPED_TRACE(spelling);
            EXPECT_EQ(rocsys_schema.find_param_by_arg(spelling), nullptr);
        }
    }
}

TEST(profile_schema, no_profile_option_writes_a_rocsys_variable)
{
    const auto owned   = rocsys_variables();
    const auto catalog = profile_catalog();
    for(const auto& param : catalog.schema.params())
    {
        if(!param.arg)
        {
            continue;
        }
        for(const auto& variable : written_by(catalog.schema, param))
        {
            SCOPED_TRACE(param.id + " writes " + variable);
            EXPECT_FALSE(owned.contains(variable));
        }
    }
}

TEST(profile_schema, every_spelled_row_belongs_to_a_help_topic_that_renders)
{
    const auto catalog = profile_catalog();
    auto       names   = std::vector<std::string>{};
    for(const auto& topic : catalog.topics)
    {
        SCOPED_TRACE(topic.name);
        names.push_back(topic.name);
        EXPECT_NE(verb::topic_help(catalog, topic.name), std::nullopt);
    }
    for(const auto& param : catalog.schema.params())
    {
        if(param.arg)
        {
            SCOPED_TRACE(param.id);
            EXPECT_THAT(names, Contains(param.category));
        }
    }
}

TEST(profile_schema, every_built_in_preset_loads_without_errors)
{
    for(const auto* name : { "balanced", "detailed", "profile-mpi", "profile-only",
                             "runtime-trace", "sys-trace", "trace-gpu", "trace-hpc",
                             "trace-hw-counters", "trace-openmp", "workload-trace" })
    {
        SCOPED_TRACE(name);
        const auto parsed = parse({ "--preset", name });
        EXPECT_THAT(parsed.errors, IsEmpty());
        EXPECT_THAT(parsed.environment, Not(IsEmpty()));
    }
}

TEST(profile_schema, a_preset_variable_without_a_row_reaches_the_environment)
{
    const auto parsed = parse({ "--preset", "trace-hpc" });

    EXPECT_THAT(parsed.errors, IsEmpty());
    EXPECT_NE(value_of(parsed, env_vars::ROCM_DOMAINS), "<unset>");
}

TEST(profile_schema, output_format_writes_each_output_switch)
{
    const auto parsed = parse({ "--output-format", "proto", "json" });

    EXPECT_THAT(parsed.errors, IsEmpty());
    EXPECT_EQ(value_of(parsed, env_vars::TRACE), "true");
    EXPECT_EQ(value_of(parsed, env_vars::USE_ROCPD), "false");
    EXPECT_EQ(value_of(parsed, env_vars::PROFILE), "true");
    EXPECT_EQ(value_of(parsed, env_vars::JSON_OUTPUT), "true");
    EXPECT_EQ(value_of(parsed, env_vars::TEXT_OUTPUT), "false");
    EXPECT_EQ(value_of(parsed, env_vars::COUT_OUTPUT), "false");
}

TEST(profile_schema, output_format_overrides_a_preset_with_a_warning)
{
    const auto parsed = parse({ "--preset", "balanced", "--output-format", "rocpd" });

    EXPECT_THAT(parsed.errors, IsEmpty());
    EXPECT_EQ(value_of(parsed, env_vars::PROFILE), "false");
    EXPECT_THAT(parsed.warnings,
                Contains("'profile': the command line value 'false' overrides 'true' "
                         "from the preset"));
}

TEST(profile_schema, gpu_turns_gpu_sampling_on_and_forwards_its_metrics)
{
    const auto bare   = parse({ "--gpu" });
    const auto listed = parse({ "--gpu", "temp,power" });

    EXPECT_THAT(bare.errors, IsEmpty());
    EXPECT_EQ(value_of(bare, env_vars::USE_AMD_SMI), "true");
    EXPECT_EQ(value_of(bare, env_vars::USE_PROCESS_SAMPLING), "true");
    EXPECT_EQ(value_of(bare, env_vars::AMD_SMI_METRICS), "<unset>");
    EXPECT_EQ(value_of(listed, env_vars::AMD_SMI_METRICS), "temp,power");
}

TEST(profile_schema, cpu_samples_at_its_rate_unless_sampling_freq_is_given)
{
    EXPECT_EQ(value_of(parse({ "--cpu" }), env_vars::SAMPLING_FREQ), "100");
    EXPECT_EQ(value_of(parse({ "--cpu" }), env_vars::USE_SAMPLING), "true");
    EXPECT_EQ(
        value_of(parse({ "--cpu", "--sampling-freq", "10" }), env_vars::SAMPLING_FREQ),
        "10");
    EXPECT_THAT(parse({ "--cpu", "100", "--sampling-freq", "10" }).errors,
                ElementsAre("parameter 'cpu' assigns '100' to 'sampling_freq', which "
                            "the command line sets to '10'"));
}

TEST(profile_schema, sample_turns_sampling_on_and_a_named_timer_chooses_both)
{
    const auto bare  = parse({ "--sample" });
    const auto timed = parse({ "--sample", "cputime" });

    EXPECT_EQ(value_of(bare, env_vars::USE_SAMPLING), "true");
    EXPECT_EQ(value_of(bare, env_vars::SAMPLING_CPUTIME), "<unset>");
    EXPECT_EQ(value_of(timed, env_vars::SAMPLING_CPUTIME), "true");
    EXPECT_EQ(value_of(timed, env_vars::SAMPLING_REALTIME), "false");
}

TEST(profile_schema, timer_switches_and_their_settings_are_separate_rows)
{
    const auto parsed = parse(
        { "--sample-cputime", "--sampling-cputime-freq", "50", "--sample-overflow" });

    EXPECT_THAT(parsed.errors, IsEmpty());
    EXPECT_EQ(value_of(parsed, env_vars::SAMPLING_CPUTIME), "true");
    EXPECT_EQ(value_of(parsed, env_vars::SAMPLING_CPUTIME_FREQ), "50");
    EXPECT_EQ(value_of(parsed, env_vars::SAMPLING_OVERFLOW), "true");
}

TEST(profile_schema, multi_token_rows_join_with_their_separator)
{
    const auto parsed = parse({ "--config", "a.cfg", "b.cfg", "--tids", "0", "2-4",
                                "--trace-periods", "0:2", "3:2", "--cpus", "0", "1" });

    EXPECT_THAT(parsed.errors, IsEmpty());
    EXPECT_EQ(value_of(parsed, env_vars::CONFIG_FILE), "a.cfg:b.cfg");
    EXPECT_EQ(value_of(parsed, env_vars::SAMPLING_TIDS), "0,2-4");
    EXPECT_EQ(value_of(parsed, env_vars::TRACE_PERIODS), "0:2 3:2");
    EXPECT_EQ(value_of(parsed, env_vars::SAMPLING_CPUS), "0,1");
}

TEST(profile_schema, a_switch_is_on_when_given_and_takes_true_or_false)
{
    EXPECT_EQ(value_of(parse({ "--monochrome" }), env_vars::MONOCHROME), "true");
    EXPECT_EQ(value_of(parse({ "--monochrome", "false" }), env_vars::MONOCHROME),
              "false");
    EXPECT_EQ(value_of(parse({ "--monochrome=false" }), env_vars::MONOCHROME), "false");
    EXPECT_EQ(value_of(parse({ "--ci", "false" }), env_vars::CI), "false");
}

TEST(profile_schema, a_switch_refuses_a_word_that_is_not_true_or_false)
{
    EXPECT_THAT(parse({ "--monochrome", "./app" }).errors,
                ElementsAre("invalid value './app' for parameter 'monochrome'"));
}

}  // namespace
}  // namespace rocprofsys::rocsys::testing
