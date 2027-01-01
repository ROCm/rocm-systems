// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "parser/cli_parser.hpp"
#include "parser/default_parser.hpp"
#include "parser/env_parser.hpp"
#include "parser/parse_result.hpp"
#include "parser/schema.hpp"
#include "parser/value_text.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

using namespace rocprofsys::parser;

namespace
{
constexpr double       k_frequency_limit = 3.0;
constexpr std::int64_t k_negative_number = -5;

schema_param
make_param(std::string param_id, param_type type)
{
    auto param = schema_param{};
    param.id   = std::move(param_id);
    param.type = type;
    return param;
}

void
add_param(schema& value, schema_param param)
{
    ASSERT_TRUE(value.add_param(std::move(param)));
}

void
expect_unset(const typed_values_t& values, std::initializer_list<std::string_view> ids)
{
    for(const auto param_id : ids)
    {
        EXPECT_EQ(values.find(param_id), values.end());
    }
}

template <typename ValueT>
void
expect_stored(const typed_values_t& values, std::string_view param_id,
              const ValueT& expected)
{
    const auto found = values.find(param_id);
    ASSERT_NE(found, values.end()) << param_id;
    const auto* held = std::get_if<ValueT>(&found->second);
    ASSERT_NE(held, nullptr) << param_id;
    EXPECT_EQ(*held, expected);
}

[[nodiscard]] std::optional<std::string>
blank_environment(std::string_view name)
{
    if(name == "ROCPROFSYS_FREQ")
    {
        return std::string{ "  2  " };
    }
    if(name == "ROCPROFSYS_EVENTS" || name == "ROCPROFSYS_LABEL")
    {
        return std::string{ "   " };
    }
    if(name == "ROCPROFSYS_TRACE" || name == "ROCPROFSYS_OUTPUT")
    {
        return std::string{};
    }
    return std::nullopt;
}

void
add_trace(schema& value)
{
    auto param          = make_param("trace", param_type::boolean);
    param.default_value = "true";
    param.env           = "ROCPROFSYS_TRACE";
    param.arg           = "--trace";
    add_param(value, std::move(param));
}

void
add_short_flags(schema& value)
{
    auto quiet   = make_param("quiet", param_type::boolean);
    quiet.arg    = "-q";
    auto verbose = make_param("verbose", param_type::boolean);
    verbose.arg  = "-v";
    add_param(value, std::move(quiet));
    add_param(value, std::move(verbose));
}

void
add_values(schema& value)
{
    auto output = make_param("output", param_type::path);
    output.arg  = "--output";
    auto freq   = make_param("freq", param_type::integer);
    freq.max    = k_frequency_limit;
    freq.env    = "ROCPROFSYS_FREQ";
    freq.arg    = "--freq";
    auto label  = make_param("label", param_type::string);
    add_param(value, std::move(output));
    add_param(value, std::move(freq));
    add_param(value, std::move(label));
}

schema
make_schema()
{
    schema value{};
    add_trace(value);
    add_short_flags(value);
    add_values(value);
    return value;
}

parse_result
parse_cli(std::vector<std::string> args, unknown_option unknown = unknown_option::report)
{
    return cli_parser{ std::move(args), unknown }.parse(make_schema());
}
}  // namespace

TEST(parser_default, reads_only_parameters_with_defaults)
{
    const auto parsed = default_parser{}.parse(make_schema());

    EXPECT_TRUE(parsed.errors.empty());
    EXPECT_EQ(parsed.values, (typed_values_t{ { "trace", true } }));
}

TEST(parser_default, rejects_a_default_the_catalog_refuses)
{
    schema value{};
    auto   param        = make_param("freq", param_type::integer);
    param.max           = k_frequency_limit;
    param.default_value = "9";
    add_param(value, std::move(param));

    const auto parsed = default_parser{}.parse(value);
    EXPECT_TRUE(parsed.values.empty());
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_NE(parsed.errors.front().find("invalid value '9' for parameter 'freq'"),
              std::string::npos);
}

TEST(parser_parse_result, text_writes_a_stored_value_as_canonical_text)
{
    parse_result parsed{};
    parsed.values.emplace("freq", std::int64_t{ 2 });
    parsed.values.emplace("events", std::vector<std::string>{ "ins", "cycles" });
    EXPECT_EQ(parsed.text("freq"), "2");
    EXPECT_EQ(parsed.text("events"), "ins,cycles");
}

TEST(parser_parse_result, store_typed_gives_the_same_verdict_as_text)
{
    auto freq = make_param("freq", param_type::integer);
    freq.max  = k_frequency_limit;

    parse_result typed{};
    typed.store_typed(freq, std::int64_t{ 2 });
    typed.store_typed(freq, std::int64_t{ 4 });
    typed.store_typed(freq, std::string{ "2" });
    expect_stored(typed.values, "freq", std::int64_t{ 2 });
    ASSERT_EQ(typed.errors.size(), 2U);

    parse_result text{};
    text.store_if_valid(freq, "4");
    ASSERT_EQ(text.errors.size(), 1U);
    EXPECT_EQ(typed.errors.front(), text.errors.front());
}

TEST(parser_env, reads_set_variables_and_skips_unset_ones)
{
    const std::map<std::string, std::string> environment{ { "ROCPROFSYS_FREQ", "2" } };
    const auto                               lookup =
        [&environment](std::string_view name) -> std::optional<std::string> {
        const auto found = environment.find(std::string{ name });
        return found == environment.end() ? std::nullopt
                                          : std::optional<std::string>{ found->second };
    };

    const auto parsed = env_parser{ lookup }.parse(make_schema());
    EXPECT_TRUE(parsed.errors.empty());
    EXPECT_EQ(parsed.values, (typed_values_t{ { "freq", std::int64_t{ 2 } } }));
}

TEST(parser_env, stores_a_boolean_word_as_a_bool)
{
    const auto lookup = [](std::string_view name) -> std::optional<std::string> {
        if(name == "ROCPROFSYS_TRACE")
        {
            return std::string{ "yes" };
        }
        return std::nullopt;
    };

    const auto parsed = env_parser{ lookup }.parse(make_schema());
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "trace", true);
}

TEST(parser_env, reports_an_invalid_variable)
{
    const auto lookup = [](std::string_view) -> std::optional<std::string> {
        return std::string{ "nope" };
    };
    const auto parsed = env_parser{ lookup }.parse(make_schema());
    EXPECT_TRUE(parsed.values.empty());
    ASSERT_EQ(parsed.errors.size(), 2U);
}

TEST(parser_env, trims_values_and_skips_an_empty_list)
{
    schema value{};
    auto   freq    = make_param("freq", param_type::integer);
    freq.env       = "ROCPROFSYS_FREQ";
    auto events    = make_param("events", param_type::enumeration_list);
    events.env     = "ROCPROFSYS_EVENTS";
    events.choices = { "ins" };
    auto trace     = make_param("trace", param_type::boolean);
    trace.env      = "ROCPROFSYS_TRACE";
    auto label     = make_param("label", param_type::string);
    label.env      = "ROCPROFSYS_LABEL";
    auto path      = make_param("output", param_type::path);
    path.env       = "ROCPROFSYS_OUTPUT";
    add_param(value, std::move(freq));
    add_param(value, std::move(events));
    add_param(value, std::move(trace));
    add_param(value, std::move(label));
    add_param(value, std::move(path));

    const auto parsed = env_parser{ blank_environment }.parse(value);
    expect_stored(parsed.values, "freq", std::int64_t{ 2 });
    expect_unset(parsed.values, { "events", "trace", "label", "output" });
    EXPECT_TRUE(parsed.errors.empty());
}

TEST(parser_cli, accepts_separate_and_equals_values)
{
    const auto parsed = parse_cli({ "--output", "/tmp/out", "--freq=2" });
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "output", std::string{ "/tmp/out" });
    expect_stored(parsed.values, "freq", std::int64_t{ 2 });
}

TEST(parser_cli, flag_defaults_to_true_and_accepts_an_explicit_value)
{
    const auto enabled  = parse_cli({ "--trace" });
    const auto disabled = parse_cli({ "--trace=false" });
    expect_stored(enabled.values, "trace", true);
    expect_stored(disabled.values, "trace", false);
}

TEST(parser_cli, accepts_short_options_and_flag_bundles)
{
    const auto parsed = parse_cli({ "-qv" });
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "quiet", true);
    expect_stored(parsed.values, "verbose", true);
}

TEST(parser_cli, keeps_the_command_after_the_separator)
{
    const auto parsed = parse_cli({ "--trace", "--", "./app", "--freq=9" });
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "trace", true);
    EXPECT_EQ(parsed.command, (std::vector<std::string>{ "./app", "--freq=9" }));
    EXPECT_EQ(parsed.values.find("freq"), parsed.values.end());
}

TEST(parser_cli, forwards_unknown_options_and_keeps_parsing)
{
    const auto parsed = parse_cli({ "--sampling-freq", "100", "--trace", "--", "./app" },
                                  unknown_option::forward);
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "trace", true);
    EXPECT_EQ(parsed.unparsed, (std::vector<std::string>{ "--sampling-freq", "100" }));
    EXPECT_EQ(parsed.command, std::vector<std::string>{ "./app" });
}

TEST(parser_cli, reports_unknown_options_and_continues)
{
    const auto parsed = parse_cli({ "--bogus", "--freq", "2" });
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_NE(parsed.errors.front().find("--bogus"), std::string::npos);
    expect_stored(parsed.values, "freq", std::int64_t{ 2 });
}

TEST(parser_cli, reports_a_missing_or_invalid_value)
{
    const auto missing = parse_cli({ "--output" });
    const auto invalid = parse_cli({ "--freq", "9" });
    ASSERT_EQ(missing.errors.size(), 1U);
    EXPECT_NE(missing.errors.front().find("requires a value"), std::string::npos);
    ASSERT_EQ(invalid.errors.size(), 1U);
    EXPECT_NE(invalid.errors.front().find("invalid value '9' for parameter 'freq'"),
              std::string::npos);
    EXPECT_TRUE(invalid.values.empty());
}

TEST(parser_cli, last_repeated_option_wins)
{
    const auto parsed = parse_cli({ "--freq", "1", "--freq=2" });
    expect_stored(parsed.values, "freq", std::int64_t{ 2 });
}

namespace
{
schema
make_event_schema()
{
    schema value{};
    add_trace(value);
    auto events          = make_param("events", param_type::enumeration_list);
    events.env           = "ROCPROFSYS_EVENTS";
    events.arg           = "--events";
    events.arg_min_count = 1;
    events.arg_max_count = 3;
    events.choices       = { "ins", "cycles" };
    add_param(value, std::move(events));
    return value;
}

/// A list row like the rocsys --traces option: no token counts, so the option
/// reads every token up to the next option or "--".
schema_param
make_traces()
{
    auto traces    = make_param("traces", param_type::enumeration_list);
    traces.env     = "ROCPROFSYS_TRACES";
    traces.arg     = "--traces";
    traces.choices = { "hip", "mpi" };
    return traces;
}

schema
make_traces_schema()
{
    schema value{};
    add_trace(value);
    add_param(value, make_traces());
    return value;
}

parse_result
parse_traces(std::vector<std::string> args,
             unknown_option           unknown = unknown_option::report)
{
    return cli_parser{ std::move(args), unknown }.parse(make_traces_schema());
}

/// What each source stores for one row from the same text; nullopt where it refuses.
struct source_values
{
    std::optional<config_value_t> command_line;
    std::optional<config_value_t> environment;
    std::optional<config_value_t> default_value;
};

/// @p text given as "--arg=text", as the row's environment variable, and as its
/// default.
source_values
from_every_source(const schema_param& row, const std::string& text)
{
    const auto stored = [&row](const parse_result& parsed) {
        const auto found = parsed.values.find(row.id);
        return found == parsed.values.end() ? std::nullopt
                                            : std::optional{ found->second };
    };
    schema plain{};
    add_param(plain, row);
    const auto from_cli =
        cli_parser{ { row.arg.value_or("") + "=" + text }, unknown_option::report }.parse(
            plain);
    const auto from_env =
        env_parser{ [&row, &text](std::string_view name) -> std::optional<std::string> {
            return name == row.env.value_or("") ? std::optional{ text } : std::nullopt;
        } }.parse(plain);

    auto with_default          = row;
    with_default.default_value = text;
    schema defaults{};
    add_param(defaults, std::move(with_default));
    return { .command_line  = stored(from_cli),
             .environment   = stored(from_env),
             .default_value = stored(default_parser{}.parse(defaults)) };
}

/// Each of @p texts gets the same verdict for @p row from every source.
void
expect_one_verdict(const schema_param& row, std::initializer_list<const char*> texts)
{
    for(const auto* text : texts)
    {
        SCOPED_TRACE(text);
        const auto found = from_every_source(row, text);
        EXPECT_EQ(found.command_line, found.environment);
        EXPECT_EQ(found.command_line, found.default_value);
    }
}
}  // namespace

TEST(parser_cli, joins_tokens_until_the_next_option)
{
    const auto parsed =
        cli_parser{ { "--events", "ins", "cycles", "--trace" }, unknown_option::report }
            .parse(make_event_schema());

    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "events", std::vector<std::string>{ "ins", "cycles" });
    expect_stored(parsed.values, "trace", true);
}

TEST(parser_cli, forwarded_option_can_come_before_or_after_a_list)
{
    for(const auto& args :
        { std::vector<std::string>{ "--gpu=temp", "--events", "ins", "--", "./app" },
          std::vector<std::string>{ "--events", "ins", "--gpu=temp", "--", "./app" } })
    {
        const auto parsed =
            cli_parser{ args, unknown_option::forward }.parse(make_event_schema());
        EXPECT_TRUE(parsed.errors.empty());
        expect_stored(parsed.values, "events", std::vector<std::string>{ "ins" });
        EXPECT_EQ(parsed.unparsed, std::vector<std::string>{ "--gpu=temp" });
        EXPECT_EQ(parsed.command, std::vector<std::string>{ "./app" });
    }
}

TEST(parser_cli, does_not_take_the_next_option_as_a_value)
{
    const auto parsed = parse_cli({ "--output", "--trace" });

    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_NE(parsed.errors.front().find("requires a value"), std::string::npos);
    EXPECT_EQ(parsed.values.find("output"), parsed.values.end());
    expect_stored(parsed.values, "trace", true);
}

TEST(parser_env, reads_a_comma_separated_list)
{
    const auto lookup = [](std::string_view name) -> std::optional<std::string> {
        if(name == "ROCPROFSYS_EVENTS")
        {
            return std::string{ "cycles,ins" };
        }
        return std::nullopt;
    };

    const auto parsed = env_parser{ lookup }.parse(make_event_schema());
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "events", std::vector<std::string>{ "cycles", "ins" });
}

TEST(parser_cli, accepts_a_negative_number_and_rejects_overflow)
{
    schema value{};
    auto   param = make_param("num", param_type::integer);
    param.arg    = "--num";
    add_param(value, std::move(param));

    const auto negative =
        cli_parser{ { "--num", "-5" }, unknown_option::report }.parse(value);
    EXPECT_TRUE(negative.errors.empty());
    expect_stored(negative.values, "num", k_negative_number);

    const auto overflow =
        cli_parser{ { "--num", "9223372036854775808" }, unknown_option::report }.parse(
            value);
    EXPECT_TRUE(overflow.values.empty());
    ASSERT_EQ(overflow.errors.size(), 1U);
}

TEST(parser_cli, flag_takes_an_optional_true_or_false)
{
    for(const bool state : { true, false })
    {
        SCOPED_TRACE(state);
        const auto parsed = parse_cli({ "--trace", state ? "true" : "false" });
        EXPECT_TRUE(parsed.errors.empty());
        expect_stored(parsed.values, "trace", state);
    }
}

TEST(parser_cli, flag_refuses_a_word_that_is_not_true_or_false)
{
    const auto parsed = parse_cli({ "--trace", "word" });
    EXPECT_TRUE(parsed.values.empty());
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_EQ(parsed.errors.front(), "invalid value 'word' for parameter 'trace'");
}

TEST(parser_cli, flag_does_not_consume_the_command)
{
    const auto parsed = parse_cli({ "--trace", "--", "true" });
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "trace", true);
    EXPECT_EQ(parsed.command, (std::vector<std::string>{ "true" }));
}

TEST(parser_cli, accepts_an_empty_equals_value)
{
    schema value{};
    auto   param = make_param("name", param_type::string);
    param.arg    = "--name";
    add_param(value, std::move(param));

    const auto parsed = cli_parser{ { "--name=" }, unknown_option::report }.parse(value);
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "name", std::string{});
}

TEST(parser_cli, accepts_a_short_flag_bundle)
{
    schema value{};
    add_short_flags(value);
    auto json = make_param("json", param_type::boolean);
    json.arg  = "-j";
    add_param(value, std::move(json));

    const auto parsed = cli_parser{ { "-qj" }, unknown_option::report }.parse(value);
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "quiet", true);
    expect_stored(parsed.values, "json", true);
}

TEST(parser_cli, plain_argument_is_unexpected)
{
    const auto parsed = parse_cli({ "--bogus", "5" });
    ASSERT_EQ(parsed.errors.size(), 2U);
    EXPECT_NE(parsed.errors.front().find("--bogus"), std::string::npos);
    EXPECT_NE(parsed.errors.back().find("unexpected argument '5'"), std::string::npos);
    EXPECT_TRUE(parsed.command.empty());
}

TEST(parser_cli, list_stops_at_the_separator_and_rejects_a_bare_command)
{
    const auto separated = cli_parser{ { "--events", "ins", "cycles", "--", "./app" },
                                       unknown_option::report }
                               .parse(make_event_schema());
    EXPECT_TRUE(separated.errors.empty());
    expect_stored(separated.values, "events",
                  std::vector<std::string>{ "ins", "cycles" });
    EXPECT_EQ(separated.command, (std::vector<std::string>{ "./app" }));

    const auto bare =
        cli_parser{ { "--events", "ins", "cycles", "./app" }, unknown_option::report }
            .parse(make_event_schema());
    EXPECT_EQ(bare.values.find("events"), bare.values.end());
    EXPECT_TRUE(bare.command.empty());
    ASSERT_EQ(bare.errors.size(), 1U);
    EXPECT_EQ(bare.errors.front(), "invalid value './app' for parameter 'events'");
}

TEST(parser_cli, list_reads_every_token_to_the_next_option)
{
    const auto parsed = parse_traces({ "--traces", "hip", "mpi", "--trace" });
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "traces", std::vector<std::string>{ "hip", "mpi" });
    expect_stored(parsed.values, "trace", true);
}

TEST(parser_cli, list_names_an_unknown_element)
{
    const auto parsed = parse_traces({ "--traces", "hip", "bogus" });
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_EQ(parsed.errors.front(), "invalid value 'bogus' for parameter 'traces'");
    EXPECT_EQ(parsed.values.find("traces"), parsed.values.end());
}

TEST(parser_cli, repeated_list_adds_elements)
{
    const auto separate = parse_traces({ "--traces", "hip", "--traces", "mpi" });
    const auto equals   = parse_traces({ "--traces=hip", "--traces=mpi" });
    EXPECT_TRUE(separate.errors.empty());
    EXPECT_TRUE(equals.errors.empty());
    expect_stored(separate.values, "traces", std::vector<std::string>{ "hip", "mpi" });
    expect_stored(equals.values, "traces", std::vector<std::string>{ "hip", "mpi" });
}

TEST(parser_cli, list_ignores_separators_at_token_ends)
{
    for(const auto& args : { std::vector<std::string>{ "--traces", "hip,", "mpi" },
                             std::vector<std::string>{ "--traces", "hip", ",mpi" },
                             std::vector<std::string>{ "--traces", "hip", ",", "mpi" } })
    {
        const auto parsed = parse_traces(args);
        EXPECT_TRUE(parsed.errors.empty());
        expect_stored(parsed.values, "traces", std::vector<std::string>{ "hip", "mpi" });
    }
}

TEST(parser_cli, list_refuses_a_value_with_no_name_or_an_empty_element)
{
    const auto expect_refused = [](std::vector<std::string> args,
                                   std::string_view         named) {
        const auto parsed = parse_traces(std::move(args));
        ASSERT_EQ(parsed.errors.size(), 1U);
        EXPECT_EQ(parsed.errors.front(),
                  "invalid value '" + std::string{ named } + "' for parameter 'traces'");
        EXPECT_EQ(parsed.values.find("traces"), parsed.values.end());
    };
    expect_refused({ "--traces", "," }, ",");
    expect_refused({ "--traces=," }, ",");
    expect_refused({ "--traces", "hip", ",", ",", "mpi" }, "hip,,mpi");
    expect_refused({ "--traces", "hip,,mpi" }, "hip,,mpi");
}

TEST(parser_cli, equals_form_takes_one_token_and_the_next_is_unexpected)
{
    const auto parsed = parse_traces({ "--traces=hip", "mpi" });
    expect_stored(parsed.values, "traces", std::vector<std::string>{ "hip" });
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_EQ(parsed.errors.front(),
              "unexpected argument 'mpi'; did you mean '--traces=hip,mpi'?");
}

TEST(parser_cli, equals_form_refuses_the_next_word_when_forwarding)
{
    const auto parsed =
        parse_traces({ "--traces=hip", "mpi", "--", "./app" }, unknown_option::forward);
    expect_stored(parsed.values, "traces", std::vector<std::string>{ "hip" });
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_EQ(parsed.errors.front(),
              "unexpected argument 'mpi'; did you mean '--traces=hip,mpi'?");
    EXPECT_TRUE(parsed.unparsed.empty());
    EXPECT_EQ(parsed.command, std::vector<std::string>{ "./app" });
}

TEST(parser_cli, equals_form_does_not_apply_arg_min_count)
{
    schema catalog{};
    auto   pair        = make_param("pair", param_type::string);
    pair.arg           = "--pair";
    pair.arg_min_count = 2;
    pair.arg_max_count = 2;
    add_param(catalog, std::move(pair));
    const auto spaced =
        cli_parser{ { "--pair", "a" }, unknown_option::report }.parse(catalog);
    const auto equals =
        cli_parser{ { "--pair=a" }, unknown_option::report }.parse(catalog);
    EXPECT_EQ(spaced.errors.size(), 1U);
    EXPECT_TRUE(equals.errors.empty());
    expect_stored(equals.values, "pair", std::string{ "a" });
}

TEST(parser_cli, equals_form_suggests_every_following_word_in_one_error)
{
    const auto parsed = parse_traces({ "--traces=hip", "mpi", "rccl", "--trace" },
                                     unknown_option::forward);
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_EQ(parsed.errors.front(),
              "unexpected arguments 'mpi' 'rccl'; did you mean '--traces=hip,mpi,rccl'?");
    expect_stored(parsed.values, "trace", true);
    EXPECT_TRUE(parsed.unparsed.empty());
}

TEST(parser_cli, equals_form_suggestion_skips_a_blank_value_and_a_boundary_separator)
{
    const auto blank = parse_traces({ "--traces=", "mpi" });
    ASSERT_EQ(blank.errors.size(), 1U);
    EXPECT_EQ(blank.errors.front(),
              "unexpected argument 'mpi'; did you mean '--traces=mpi'?");

    const auto boundary = parse_traces({ "--traces=hip,", "mpi" });
    ASSERT_EQ(boundary.errors.size(), 1U);
    EXPECT_EQ(boundary.errors.front(),
              "unexpected argument 'mpi'; did you mean '--traces=hip,mpi'?");
}

TEST(parser_cli, a_word_right_after_an_option_is_unexpected_when_forwarding)
{
    for(const auto& args : { std::vector<std::string>{ "--output", "out", "word" },
                             std::vector<std::string>{ "--output=out", "word" },
                             std::vector<std::string>{ "-qv", "word" },
                             std::vector<std::string>{ "--freq", "2", "word" } })
    {
        SCOPED_TRACE(args.front());
        const auto parsed = parse_cli(args, unknown_option::forward);
        ASSERT_EQ(parsed.errors.size(), 1U);
        EXPECT_EQ(parsed.errors.front(), "unexpected argument 'word'");
        EXPECT_TRUE(parsed.unparsed.empty());
    }
}

TEST(parser_cli, a_word_first_or_after_a_forwarded_option_is_forwarded)
{
    const auto parsed = parse_cli({ "word", "--trace", "--tool", "value", "more",
                                    "--output", "out", "--", "./app" },
                                  unknown_option::forward);
    EXPECT_TRUE(parsed.errors.empty());
    EXPECT_EQ(parsed.unparsed,
              (std::vector<std::string>{ "word", "--tool", "value", "more" }));
    expect_stored(parsed.values, "trace", true);
    expect_stored(parsed.values, "output", std::string{ "out" });
    EXPECT_EQ(parsed.command, std::vector<std::string>{ "./app" });
}

TEST(parser_cli, optional_value_does_not_override_the_default)
{
    schema value{};
    auto   verbose        = make_param("verbose", param_type::integer);
    verbose.default_value = "0";
    verbose.arg           = "--verbose";
    verbose.arg_min_count = 0;
    verbose.arg_max_count = 1;
    add_param(value, std::move(verbose));

    const auto parsed =
        cli_parser{ { "--verbose", "--", "./app" }, unknown_option::report }.parse(value);
    EXPECT_TRUE(parsed.errors.empty());
    EXPECT_EQ(parsed.values.find("verbose"), parsed.values.end());
    EXPECT_EQ(parsed.command, (std::vector<std::string>{ "./app" }));

    const auto defaults = default_parser{}.parse(value);
    expect_stored(defaults.values, "verbose", std::int64_t{ 0 });
}

TEST(parser_cli, required_value_stops_at_the_separator)
{
    const auto parsed = parse_cli({ "--output", "--", "./app" });
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_NE(parsed.errors.front().find("requires a value"), std::string::npos);
    EXPECT_EQ(parsed.values.find("output"), parsed.values.end());
    EXPECT_EQ(parsed.command, (std::vector<std::string>{ "./app" }));
}

TEST(parser_cli, reads_an_arg_alias)
{
    schema value{};
    auto   format      = make_param("output_format", param_type::enumeration);
    format.arg         = "--output-format";
    format.arg_aliases = { "-f" };
    format.choices     = { "pftrace", "rocpd" };
    add_param(value, std::move(format));

    for(const auto& args : { std::vector<std::string>{ "--output-format", "pftrace" },
                             std::vector<std::string>{ "-f", "pftrace" },
                             std::vector<std::string>{ "-f=pftrace" } })
    {
        const auto parsed = cli_parser{ args, unknown_option::report }.parse(value);
        EXPECT_TRUE(parsed.errors.empty());
        expect_stored(parsed.values, "output_format", std::string{ "pftrace" });
    }
}

// A blank environment variable is unset, so blank text is not compared here.
TEST(parser_sources, the_same_text_gets_the_same_verdict_from_every_source)
{
    auto freq = make_param("freq", param_type::integer);
    freq.max  = k_frequency_limit;
    freq.env  = "ROCPROFSYS_FREQ";
    freq.arg  = "--freq";
    expect_one_verdict(freq, { "2", " 2 ", "2x", "4" });
    expect_one_verdict(make_traces(), { "hip", " hip , mpi ", "hip,", ",hip", ",", ",,",
                                        " , ", "hip,,mpi", "hip,bogus" });
}

namespace
{
constexpr double           k_sampling_frequency = 50.0;
constexpr double           k_repeated_frequency = 2.0;
constexpr std::int64_t     k_explicit_cpu       = 50;
constexpr std::int64_t     k_implicit_cpu       = 100;
constexpr std::string_view k_freq_warning =
    "option '--freq' is deprecated and will be removed in a future release; use "
    "'--sampling-freq' instead";

/// "--sampling-freq" with the short "-f" and the deprecated spelling "--freq".
schema
make_sampling_freq_schema()
{
    auto freq        = make_param("sampling_freq", param_type::number);
    freq.env         = "ROCPROFSYS_SAMPLING_FREQ";
    freq.arg         = "--sampling-freq";
    freq.arg_aliases = { "-f", "--freq" };
    freq.deprecated =
        deprecation{ .replacement = "--sampling-freq", .spellings = { "--freq" } };
    schema value{};
    add_param(value, std::move(freq));
    return value;
}

parse_result
parse_with(const schema& value, std::vector<std::string> args)
{
    return cli_parser{ std::move(args), unknown_option::report }.parse(value);
}

/// "--cpu" with a value of 0 or 1 tokens, 100 when given none, and "--sample", a list
/// whose implicit value is the empty list. Their implicit values make the value optional.
schema
make_optional_value_schema()
{
    auto cpu              = make_param("cpu", param_type::integer);
    cpu.arg               = "--cpu";
    cpu.implicit_value    = "100";
    auto sample           = make_param("sample", param_type::enumeration_list);
    sample.arg            = "--sample";
    sample.choices        = { "cputime", "realtime" };
    sample.implicit_value = "";
    schema value{};
    add_param(value, std::move(cpu));
    add_param(value, std::move(sample));
    return value;
}

schema
make_joined_schema(std::optional<std::string> separator)
{
    auto configs          = make_param("configs", param_type::string);
    configs.arg           = "--configs";
    configs.arg_min_count = 1;
    configs.arg_max_count = 3;
    configs.separator     = std::move(separator);
    schema value{};
    add_param(value, std::move(configs));
    return value;
}
}  // namespace

TEST(parser_cli, a_deprecated_spelling_warns_and_still_sets_the_value)
{
    const auto value = make_sampling_freq_schema();
    for(const auto& args : { std::vector<std::string>{ "--freq", "50" },
                             std::vector<std::string>{ "--freq=50" } })
    {
        const auto parsed = parse_with(value, args);
        EXPECT_TRUE(parsed.errors.empty());
        EXPECT_EQ(parsed.warnings,
                  std::vector<std::string>{ std::string{ k_freq_warning } });
        expect_stored(parsed.values, "sampling_freq", k_sampling_frequency);
    }
}

TEST(parser_cli, a_live_spelling_of_a_row_with_a_deprecated_spelling_does_not_warn)
{
    const auto value = make_sampling_freq_schema();
    for(const auto& args :
        { std::vector<std::string>{ "--sampling-freq", "50" },
          std::vector<std::string>{ "-f", "50" }, std::vector<std::string>{ "-f=50" } })
    {
        const auto parsed = parse_with(value, args);
        EXPECT_TRUE(parsed.errors.empty());
        EXPECT_TRUE(parsed.warnings.empty());
        expect_stored(parsed.values, "sampling_freq", k_sampling_frequency);
    }
}

TEST(parser_cli, a_deprecated_spelling_used_twice_warns_once)
{
    const auto parsed =
        parse_with(make_sampling_freq_schema(), { "--freq", "1", "--freq=2" });
    EXPECT_EQ(parsed.warnings, std::vector<std::string>{ std::string{ k_freq_warning } });
    expect_stored(parsed.values, "sampling_freq", k_repeated_frequency);
}

TEST(parser_cli, a_deprecated_spelling_warns_even_when_its_value_is_refused)
{
    const auto parsed = parse_with(make_sampling_freq_schema(), { "--freq", "abc" });
    EXPECT_EQ(parsed.warnings, std::vector<std::string>{ std::string{ k_freq_warning } });
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_EQ(parsed.errors.front(), "invalid value 'abc' for parameter 'sampling_freq'");
}

TEST(parser_cli, a_deprecated_row_warns_for_each_spelling_used)
{
    auto old_option        = make_param("old_option", param_type::string);
    old_option.arg         = "--old";
    old_option.arg_aliases = { "-o" };
    old_option.deprecated  = deprecation{ .replacement = "--new", .spellings = {} };
    schema value{};
    add_param(value, std::move(old_option));

    const auto parsed = parse_with(value, { "-o", "a", "--old=b", "--old", "c" });
    EXPECT_TRUE(parsed.errors.empty());
    EXPECT_EQ(parsed.warnings, (std::vector<std::string>{
                                   "option '-o' is deprecated and will be removed in a "
                                   "future release; use '--new' instead",
                                   "option '--old' is deprecated and will be removed "
                                   "in a future release; use '--new' instead" }));
    expect_stored(parsed.values, "old_option", std::string{ "c" });
}

TEST(parser_cli, a_deprecated_flag_in_a_bundle_warns)
{
    auto quiet          = make_param("quiet", param_type::boolean);
    quiet.arg           = "-q";
    auto verbose        = make_param("verbose", param_type::boolean);
    verbose.arg         = "--verbose";
    verbose.arg_aliases = { "-v" };
    verbose.deprecated = deprecation{ .replacement = "--verbose", .spellings = { "-v" } };
    schema value{};
    add_param(value, std::move(quiet));
    add_param(value, std::move(verbose));

    const auto parsed = parse_with(value, { "-qv" });
    EXPECT_TRUE(parsed.errors.empty());
    EXPECT_EQ(parsed.warnings,
              std::vector<std::string>{ "option '-v' is deprecated and will be removed "
                                        "in a future release; use '--verbose' "
                                        "instead" });
    expect_stored(parsed.values, "quiet", true);
    expect_stored(parsed.values, "verbose", true);
}

TEST(parser_cli, an_option_given_no_value_stores_its_implicit_value_apart)
{
    const auto value = make_optional_value_schema();

    const auto bare = parse_with(value, { "--cpu", "--sample", "--", "./app" });
    EXPECT_TRUE(bare.errors.empty());
    EXPECT_TRUE(bare.values.empty());
    expect_stored(bare.implicit_values, "cpu", k_implicit_cpu);
    expect_stored(bare.implicit_values, "sample", std::vector<std::string>{});
    EXPECT_EQ(bare.command, std::vector<std::string>{ "./app" });
}

TEST(parser_cli, an_option_given_a_value_stores_no_implicit_value)
{
    const auto value = make_optional_value_schema();
    for(const auto& args : { std::vector<std::string>{ "--cpu", "50" },
                             std::vector<std::string>{ "--cpu=50" } })
    {
        const auto parsed = parse_with(value, args);
        EXPECT_TRUE(parsed.errors.empty());
        expect_stored(parsed.values, "cpu", k_explicit_cpu);
        EXPECT_TRUE(parsed.implicit_values.empty());
    }

    const auto list = parse_with(value, { "--sample", "cputime", "realtime" });
    EXPECT_TRUE(list.errors.empty());
    expect_stored(list.values, "sample",
                  std::vector<std::string>{ "cputime", "realtime" });
    EXPECT_TRUE(list.implicit_values.empty());
}

TEST(parser_cli, a_bare_repeat_keeps_the_explicit_value_beside_the_implicit_one)
{
    const auto parsed =
        parse_with(make_optional_value_schema(), { "--cpu", "50", "--cpu" });
    EXPECT_TRUE(parsed.errors.empty());
    expect_stored(parsed.values, "cpu", k_explicit_cpu);
    expect_stored(parsed.implicit_values, "cpu", k_implicit_cpu);
}

TEST(parser_cli, an_implicit_value_the_row_refuses_is_reported_and_not_stored)
{
    auto cpu           = make_param("cpu", param_type::integer);
    cpu.arg            = "--cpu";
    cpu.implicit_value = "many";
    schema value{};
    add_param(value, std::move(cpu));

    const auto parsed = parse_with(value, { "--cpu" });
    EXPECT_TRUE(parsed.implicit_values.empty());
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_EQ(parsed.errors.front(), "invalid value 'many' for parameter 'cpu'");
}

TEST(parser_cli, a_row_without_an_implicit_value_still_requires_one)
{
    auto cpu = make_param("cpu", param_type::integer);
    cpu.arg  = "--cpu";
    schema value{};
    add_param(value, std::move(cpu));

    const auto parsed = parse_with(value, { "--cpu" });
    EXPECT_TRUE(parsed.implicit_values.empty());
    ASSERT_EQ(parsed.errors.size(), 1U);
    EXPECT_NE(parsed.errors.front().find("requires a value"), std::string::npos);
}

TEST(parser_cli, tokens_of_a_row_that_is_not_a_list_join_with_its_separator)
{
    const auto joined = [](std::optional<std::string> separator,
                           std::vector<std::string>   args) {
        return parse_with(make_joined_schema(std::move(separator)), std::move(args));
    };
    expect_stored(joined(":", { "--configs", "a", "b", "c" }).values, "configs",
                  std::string{ "a:b:c" });
    expect_stored(joined(" ", { "--configs", "a", "b" }).values, "configs",
                  std::string{ "a b" });
    expect_stored(joined(std::nullopt, { "--configs", "a", "b" }).values, "configs",
                  std::string{ "a,b" });
    expect_stored(joined(":", { "--configs", "a" }).values, "configs",
                  std::string{ "a" });
    expect_stored(joined(":", { "--configs=a:b" }).values, "configs",
                  std::string{ "a:b" });
}
