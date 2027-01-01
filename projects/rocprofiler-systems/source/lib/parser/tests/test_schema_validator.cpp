// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "parser/schema.hpp"
#include "parser/schema_validator.hpp"
#include "parser/value_text.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace rocprofsys::parser;

namespace
{
constexpr double k_integer_max       = 10.0;
constexpr double k_number_min        = 0.5;
constexpr double k_number_max        = 1.5;
constexpr double k_inverted_minimum  = 2.5;
constexpr double k_frequency_minimum = 1.0;
constexpr double k_frequency_maximum = 1000.0;

schema_param
make_param(param_type type)
{
    auto param = schema_param{};
    param.id   = "param";
    param.type = type;
    return param;
}

schema_param
make_enum(param_type type = param_type::enumeration)
{
    auto param    = make_param(type);
    param.choices = { "alpha", "beta" };
    return param;
}

void
add_checked(schema& value, schema_param param)
{
    ASSERT_TRUE(value.add_param(std::move(param)));
}

void
add_profiler_params(schema& value)
{
    add_checked(value, schema_param{
                           .id          = "output",
                           .description = "Output path",
                           .type        = param_type::path,
                       });
    add_checked(value, schema_param{
                           .id            = "trace",
                           .description   = "Tracing",
                           .type          = param_type::boolean,
                           .default_value = "true",
                           .conflicts     = { "flat_profile" },
                       });
    add_checked(value, schema_param{
                           .id            = "profile",
                           .description   = "Profiling",
                           .type          = param_type::boolean,
                           .default_value = "false",
                       });
    add_checked(value, schema_param{
                           .id            = "flat_profile",
                           .description   = "Flat profile",
                           .type          = param_type::boolean,
                           .default_value = "false",
                           .required      = { "profile" },
                       });
    add_checked(value, schema_param{
                           .id          = "sampling_freq",
                           .description = "Hz",
                           .type        = param_type::number,
                           .min         = k_frequency_minimum,
                           .max         = k_frequency_maximum,
                       });
    add_checked(value, schema_param{
                           .id          = "mode",
                           .description = "Mode",
                           .type        = param_type::enumeration,
                           .choices     = { "fast", "slow" },
                       });
    add_checked(value, schema_param{
                           .id          = "label",
                           .description = "Label",
                           .type        = param_type::string,
                       });
}

/// Parameters shared by the validate_values() tests.
schema
make_profiler_schema()
{
    schema value{};
    value.set_version("1.0");
    add_profiler_params(value);
    return value;
}

std::vector<violation>
validate(const typed_values_t& values)
{
    static const auto k_config_schema = make_profiler_schema();
    auto              with_output     = values;
    with_output.try_emplace("output", std::string{ "/tmp/out" });
    return validate_values(k_config_schema, with_output);
}

bool
has_violation(const std::vector<violation>& violations, const std::string& fragment)
{
    return std::ranges::any_of(violations, [&](const violation& item) {
        return item.message.find(fragment) != std::string::npos;
    });
}
}  // namespace

TEST(parser_schema_validator, boolean_values)
{
    const auto param = make_param(param_type::boolean);
    for(const auto* value : { "true", "FALSE", "Yes", "no", "on", "OFF", "y", "N", "t",
                              "F", "1", "0", "2", "+2" })
    {
        EXPECT_TRUE(is_valid_value(param, value)) << value;
    }
    for(const auto* value : { "", "truthy", "+" })
    {
        EXPECT_FALSE(is_valid_value(param, value)) << value;
    }
}

TEST(parser_schema_validator, integer_values)
{
    const auto param = make_param(param_type::integer);
    EXPECT_TRUE(is_valid_value(param, "42"));
    EXPECT_TRUE(is_valid_value(param, "-7"));
    for(const auto* value :
        { "", "1.5", "12abc", "1 2", "0x10", "1e3", "99999999999999999999" })
    {
        EXPECT_FALSE(is_valid_value(param, value)) << value;
    }
}

TEST(parser_schema_validator, integer_bounds)
{
    auto param = make_param(param_type::integer);
    param.min  = 0.0;
    param.max  = k_integer_max;
    EXPECT_TRUE(is_valid_value(param, "0"));
    EXPECT_TRUE(is_valid_value(param, "10"));
    EXPECT_FALSE(is_valid_value(param, "-1"));
    EXPECT_FALSE(is_valid_value(param, "11"));
}

TEST(parser_schema_validator, number_values)
{
    const auto param = make_param(param_type::number);
    EXPECT_TRUE(is_valid_value(param, "3.14"));
    EXPECT_TRUE(is_valid_value(param, "-2"));
    EXPECT_TRUE(is_valid_value(param, "1e3"));
    for(const auto* value : { "", "1.5x", "1. 5", "nan", "NaN", "inf", "-inf", "1e999" })
    {
        EXPECT_FALSE(is_valid_value(param, value)) << value;
    }
}

TEST(parser_schema_validator, number_bounds)
{
    auto param = make_param(param_type::number);
    param.min  = k_number_min;
    param.max  = k_number_max;
    EXPECT_TRUE(is_valid_value(param, "0.5"));
    EXPECT_TRUE(is_valid_value(param, "1.5"));
    EXPECT_FALSE(is_valid_value(param, "0.49"));
    EXPECT_FALSE(is_valid_value(param, "1.51"));
    EXPECT_FALSE(is_valid_value(param, "nan"));
}

TEST(parser_schema_validator, string_and_path_values)
{
    const auto text = make_param(param_type::string);
    EXPECT_TRUE(is_valid_value(text, ""));
    EXPECT_TRUE(is_valid_value(text, "anything"));

    const auto path = make_param(param_type::path);
    EXPECT_TRUE(is_valid_value(path, "/tmp/output"));
    EXPECT_FALSE(is_valid_value(path, ""));
}

TEST(parser_schema_validator, enumeration_values)
{
    auto param = make_enum();
    EXPECT_TRUE(is_valid_value(param, "alpha"));
    EXPECT_FALSE(is_valid_value(param, "gamma"));
    EXPECT_FALSE(is_valid_value(param, "Alpha"));
    EXPECT_FALSE(is_valid_value(param, ""));
}

TEST(parser_schema_validator, enumeration_list_values)
{
    auto param = make_enum(param_type::enumeration_list);
    EXPECT_TRUE(is_valid_value(param, ""));
    EXPECT_TRUE(is_valid_value(param, "alpha"));
    EXPECT_TRUE(is_valid_value(param, "alpha,beta"));
    EXPECT_TRUE(is_valid_value(param, " alpha , beta "));
    EXPECT_FALSE(is_valid_value(param, "alpha,gamma"));
    EXPECT_FALSE(is_valid_value(param, "alpha,,beta"));
    EXPECT_TRUE(is_valid_value(param, "alpha,"));
    EXPECT_TRUE(is_valid_value(param, ",alpha"));
    EXPECT_FALSE(is_valid_value(param, ","));
    EXPECT_FALSE(is_valid_value(param, ",,"));
    EXPECT_FALSE(is_valid_value(param, " , "));

    param.env = "ROCPROFSYS_LIST";
    EXPECT_TRUE(is_valid_value(param, "alpha,beta"));
}

TEST(parser_schema_validator,
     leaves_a_backend_name_in_a_value_and_a_default_to_the_backend)
{
    auto metrics          = make_param(param_type::enumeration_list);
    metrics.backend       = "amd-smi";
    metrics.default_value = "temp";
    EXPECT_TRUE(is_valid_value(metrics, "temp, power"));
    EXPECT_FALSE(is_valid_value(metrics, "temp,,power"));

    schema value{};
    add_checked(value, std::move(metrics));
    EXPECT_TRUE(validate_schema(value).empty());
}

TEST(parser_schema_validator, catalog_check_reports_an_assigns_value_its_target_refuses)
{
    const auto errors_for = [](const char* target, const char* text) {
        auto gpu     = make_param(param_type::boolean);
        gpu.id       = "gpu";
        gpu.assigns  = { { target, text } };
        auto amd_smi = make_param(param_type::boolean);
        amd_smi.id   = "use_amd_smi";
        schema value{};
        add_checked(value, std::move(gpu));
        add_checked(value, std::move(amd_smi));
        return validate_schema(value);
    };

    const auto typo = errors_for("use_amd_smi", "ture");
    ASSERT_EQ(typo.size(), 1U);
    EXPECT_EQ(typo.front().message,
              "parameter 'gpu' assigns invalid value 'ture' to 'use_amd_smi'");
    EXPECT_TRUE(errors_for("use_amd_smi", "true").empty());
    EXPECT_TRUE(errors_for("use_amd_smi", " true ").empty());

    const auto unknown = errors_for("use_amdsmi", "true");
    ASSERT_EQ(unknown.size(), 1U);
    EXPECT_NE(unknown.front().message.find("refers to unknown parameter 'use_amdsmi'"),
              std::string::npos);
}

TEST(parser_schema_validator, ignores_whitespace_around_a_value_and_a_default)
{
    EXPECT_TRUE(is_valid_value(make_param(param_type::boolean), " true "));
    EXPECT_TRUE(is_valid_value(make_param(param_type::integer), " 12 "));
    EXPECT_TRUE(is_valid_value(make_param(param_type::number), " 1.5 "));
    EXPECT_TRUE(is_valid_value(make_enum(), " alpha "));
    EXPECT_FALSE(is_valid_value(make_param(param_type::path), "  "));

    auto padded          = make_enum();
    padded.default_value = " alpha ";
    schema value{};
    add_checked(value, std::move(padded));
    EXPECT_TRUE(validate_schema(value).empty());
}

TEST(parser_schema_validator, accepts_defaults_and_valid_values)
{
    EXPECT_TRUE(validate({}).empty());
    EXPECT_TRUE(
        validate({ { "sampling_freq", 100.0 }, { "mode", std::string{ "fast" } } })
            .empty());
}

TEST(parser_schema_validator, reports_an_unknown_parameter)
{
    const auto violations = validate({ { "bogus", std::string{ "1" } } });

    EXPECT_EQ(violations.size(), 1U);
    EXPECT_TRUE(has_violation(violations, "unknown parameter 'bogus'"));
}

TEST(parser_schema_validator, reports_mutually_exclusive_params_once)
{
    const auto violations =
        validate({ { "trace", true }, { "flat_profile", true }, { "profile", true } });

    const auto count = std::ranges::count_if(violations, [](const violation& item) {
        return item.message.find("mutually exclusive") != std::string::npos;
    });
    EXPECT_EQ(count, 1);
    EXPECT_TRUE(has_violation(violations, "'trace' and 'flat_profile'"));
}

TEST(parser_schema_validator, exclusion_uses_boolean_value)
{
    EXPECT_TRUE(
        validate({ { "trace", false }, { "flat_profile", true }, { "profile", true } })
            .empty());
}

TEST(parser_schema_validator, reports_missing_requirement)
{
    const auto violations = validate({ { "trace", false }, { "flat_profile", true } });
    EXPECT_TRUE(has_violation(violations, "'flat_profile' requires 'profile'"));
}

TEST(parser_schema_validator, a_default_does_not_enable_mutual_exclusion)
{
    const auto violations = validate({ { "flat_profile", true }, { "profile", true } });
    EXPECT_FALSE(has_violation(violations, "mutually exclusive"));
}

TEST(parser_schema_validator, reports_a_two_sided_exclusion_once)
{
    schema value{};
    add_checked(value, schema_param{
                           .id          = "left",
                           .description = "Left",
                           .type        = param_type::boolean,
                           .conflicts   = { "right" },
                       });
    add_checked(value, schema_param{
                           .id          = "right",
                           .description = "Right",
                           .type        = param_type::boolean,
                           .conflicts   = { "left" },
                       });

    const auto violations =
        validate_values(value, { { "left", true }, { "right", true } });
    const auto count = std::ranges::count_if(violations, [](const violation& item) {
        return item.message.find("mutually exclusive") != std::string::npos;
    });
    EXPECT_EQ(count, 1);
}

TEST(parser_schema_validator, integer_above_two_to_the_53_respects_its_maximum)
{
    // 2 ^ 53
    constexpr int k_ieee_double_digits = 53;
    static_assert(std::numeric_limits<double>::digits == k_ieee_double_digits);
    constexpr auto k_exact_integer_limit = std::int64_t{ 1 }
                                           << std::numeric_limits<double>::digits;

    auto param = make_param(param_type::integer);
    param.max  = static_cast<double>(k_exact_integer_limit);

    EXPECT_TRUE(is_valid_value(param, std::to_string(k_exact_integer_limit)));
    EXPECT_FALSE(is_valid_value(param, std::to_string(k_exact_integer_limit + 1)));
}

TEST(parser_schema_validator, catalog_check_accepts_the_profiler_fixture)
{
    EXPECT_TRUE(validate_schema(make_profiler_schema()).empty());
}

TEST(parser_schema_validator, catalog_check_reports_structural_errors)
{
    schema value{};
    add_checked(value, schema_param{
                           .id            = "count",
                           .description   = "Count",
                           .category      = "missing",
                           .type          = param_type::integer,
                           .default_value = "maybe",
                           .min           = k_inverted_minimum,
                           .max           = k_number_max,
                           .env           = "ROCPROFSYS_COUNT",
                           .conflicts     = { "absent" },
                       });

    const auto errors = validate_schema(value);
    EXPECT_TRUE(has_violation(errors, "invalid default"));
    EXPECT_TRUE(has_violation(errors, "minimum greater"));
    EXPECT_TRUE(has_violation(errors, "non-integer minimum"));
    EXPECT_TRUE(has_violation(errors, "unknown parameter 'absent'"));
    EXPECT_FALSE(has_violation(errors, "unknown category"));
}

namespace
{
/// A row with the spellings "--sampling-freq", "-f", and "--freq", given @p deprecated.
schema_param
deprecated_row(deprecation deprecated)
{
    auto param        = make_param(param_type::number);
    param.arg         = "--sampling-freq";
    param.arg_aliases = { "-f", "--freq" };
    param.deprecated  = std::move(deprecated);
    return param;
}

std::vector<violation>
catalog_errors_for(schema_param param)
{
    schema value{};
    add_checked(value, std::move(param));
    return validate_schema(value);
}
}  // namespace

TEST(parser_schema_validator,
     catalog_check_accepts_a_deprecated_spelling_and_a_deprecated_row)
{
    EXPECT_TRUE(catalog_errors_for(deprecated_row({ .replacement = "--sampling-freq",
                                                    .spellings   = { "--freq" } }))
                    .empty());
    EXPECT_TRUE(
        catalog_errors_for(deprecated_row({ .replacement = "--other", .spellings = {} }))
            .empty());
}

TEST(parser_schema_validator, catalog_check_refuses_a_deprecation_with_no_replacement)
{
    const auto errors =
        catalog_errors_for(deprecated_row({ .replacement = "", .spellings = {} }));
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors.front().message,
              "parameter 'param' is deprecated with no replacement");
}

TEST(parser_schema_validator, catalog_check_refuses_a_deprecated_spelling_the_row_lacks)
{
    const auto errors = catalog_errors_for(
        deprecated_row({ .replacement = "--new", .spellings = { "--missing" } }));
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(
        errors.front().message,
        "parameter 'param' deprecates spelling '--missing', which it does not have");
}

TEST(parser_schema_validator, catalog_check_refuses_deprecating_every_spelling_one_by_one)
{
    const auto errors = catalog_errors_for(deprecated_row(
        { .replacement = "--new", .spellings = { "--sampling-freq", "-f", "--freq" } }));
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors.front().message,
              "parameter 'param' deprecates every spelling it has; deprecate the "
              "parameter instead");
}

TEST(parser_schema_validator,
     catalog_check_refuses_a_deprecated_spelling_of_a_row_without_arg)
{
    auto param        = make_param(param_type::number);
    param.deprecated  = deprecation{ .replacement = "--new", .spellings = { "--old" } };
    const auto errors = catalog_errors_for(std::move(param));
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors.front().message,
              "parameter 'param' deprecates spelling '--old', which it does not have");
}

namespace
{
schema_param
optional_value_row(param_type type, std::string implicit)
{
    auto param           = make_param(type);
    param.arg            = "--cpu";
    param.implicit_value = std::move(implicit);
    return param;
}
}  // namespace

TEST(parser_schema_validator, catalog_check_accepts_an_implicit_value_the_row_accepts)
{
    EXPECT_TRUE(
        catalog_errors_for(optional_value_row(param_type::integer, "100")).empty());
    EXPECT_TRUE(
        catalog_errors_for(optional_value_row(param_type::enumeration_list, "")).empty());
}

TEST(parser_schema_validator, catalog_check_refuses_an_implicit_value_the_row_refuses)
{
    for(const auto* text : { "", "many" })
    {
        const auto errors =
            catalog_errors_for(optional_value_row(param_type::integer, text));
        ASSERT_EQ(errors.size(), 1U) << text;
        EXPECT_EQ(errors.front().message,
                  std::string{ "parameter 'param' has an invalid implicit value '" } +
                      text + "'");
    }
}

TEST(parser_schema_validator,
     catalog_check_needs_arg_and_no_required_value_for_an_implicit_value)
{
    const std::string expected = "parameter 'param' has an implicit value, which needs "
                                 "arg and an arg_min_count of 0 or none";

    auto no_arg = optional_value_row(param_type::integer, "100");
    no_arg.arg.reset();
    auto one_minimum           = optional_value_row(param_type::integer, "100");
    one_minimum.arg_min_count  = 1;
    auto zero_minimum          = optional_value_row(param_type::integer, "100");
    zero_minimum.arg_min_count = 0;
    EXPECT_TRUE(catalog_errors_for(zero_minimum).empty());
    for(auto* row : { &no_arg, &one_minimum })
    {
        const auto errors = catalog_errors_for(*row);
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors.front().message, expected);
    }
}

namespace
{
schema_param
joined_row(param_type type, std::string separator)
{
    auto param          = make_param(type);
    param.arg           = "--configs";
    param.arg_min_count = 1;
    param.arg_max_count = 3;
    param.separator     = std::move(separator);
    return param;
}
}  // namespace

TEST(parser_schema_validator,
     catalog_check_accepts_a_separator_on_a_row_that_takes_several_tokens)
{
    EXPECT_TRUE(catalog_errors_for(joined_row(param_type::string, ":")).empty());
}

TEST(parser_schema_validator, catalog_check_refuses_an_empty_separator)
{
    const auto errors = catalog_errors_for(joined_row(param_type::string, ""));
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors.front().message, "parameter 'param' has an empty separator");
}

TEST(parser_schema_validator, catalog_check_refuses_a_separator_on_a_list)
{
    const auto errors = catalog_errors_for(joined_row(param_type::enumeration_list, ":"));
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors.front().message,
              "parameter 'param' is a list, which always joins its tokens with the list "
              "separator");
}

TEST(parser_schema_validator,
     catalog_check_refuses_a_separator_on_a_row_that_takes_one_token)
{
    auto param          = joined_row(param_type::string, ":");
    param.arg_max_count = 1;
    const auto errors   = catalog_errors_for(std::move(param));
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors.front().message,
              "parameter 'param' has a separator but takes at most one token");
}
