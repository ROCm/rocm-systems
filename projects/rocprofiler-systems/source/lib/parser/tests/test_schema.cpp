// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "parser/schema.hpp"

#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

using namespace rocprofsys::parser;

namespace
{
constexpr int k_extra_params = 64;

schema_param
make_param(std::string param_id, std::string env_name = {}, std::string arg_name = {})
{
    auto param = schema_param{};
    param.id   = std::move(param_id);
    if(!env_name.empty())
    {
        param.env = std::move(env_name);
    }
    if(!arg_name.empty())
    {
        param.arg = std::move(arg_name);
    }
    return param;
}

/// Whether a row spelled @p arg_name and @p aliases is accepted after a row spelled
/// "--first" and "-f".
bool
accepts_second_row(std::string arg_name, std::vector<std::string> aliases)
{
    schema value{};
    auto   first      = make_param("first", "", "--first");
    first.arg_aliases = { "-f" };
    if(!value.add_param(std::move(first)))
    {
        return false;
    }
    auto second        = make_param("second", "", std::move(arg_name));
    second.arg_aliases = std::move(aliases);
    return value.add_param(std::move(second));
}
}  // namespace

TEST(parser_schema, empty_schema)
{
    const schema value{};

    EXPECT_TRUE(value.version().empty());
    EXPECT_TRUE(value.params().empty());
    EXPECT_EQ(value.find_param("missing"), nullptr);
}

TEST(parser_schema, params_keep_insertion_order)
{
    schema value{};
    EXPECT_TRUE(value.add_param(make_param("zeta")));
    EXPECT_TRUE(value.add_param(make_param("alpha")));
    EXPECT_TRUE(value.add_param(make_param("mid")));

    ASSERT_EQ(value.params().size(), 3U);
    EXPECT_EQ(value.params().at(0).id, "zeta");
    EXPECT_EQ(value.params().at(1).id, "alpha");
    EXPECT_EQ(value.params().at(2).id, "mid");
}

TEST(parser_schema, finds_param_by_id_env_and_arg)
{
    schema value{};
    ASSERT_TRUE(value.add_param(make_param("trace", "ROCPROFSYS_TRACE", "--trace")));

    const auto* by_id = value.find_param("trace");
    ASSERT_NE(by_id, nullptr);
    EXPECT_EQ(value.find_param_by_env("ROCPROFSYS_TRACE"), by_id);
    EXPECT_EQ(value.find_param_by_arg("--trace"), by_id);
    EXPECT_EQ(value.find_param_by_env("ROCPROFSYS_OTHER"), nullptr);
    EXPECT_EQ(value.find_param_by_arg("--other"), nullptr);
}

TEST(parser_schema, rejects_duplicate_id)
{
    schema value{};
    ASSERT_TRUE(value.add_param(make_param("trace", "ROCPROFSYS_TRACE")));
    EXPECT_FALSE(value.add_param(make_param("trace", "ROCPROFSYS_OTHER")));

    ASSERT_EQ(value.params().size(), 1U);
    EXPECT_EQ(value.find_param_by_env("ROCPROFSYS_OTHER"), nullptr);
}

TEST(parser_schema, rejects_duplicate_env_name)
{
    schema value{};
    ASSERT_TRUE(value.add_param(make_param("first", "ROCPROFSYS_SHARED")));
    EXPECT_FALSE(value.add_param(make_param("second", "ROCPROFSYS_SHARED")));

    EXPECT_EQ(value.find_param("second"), nullptr);
    EXPECT_EQ(value.find_param_by_env("ROCPROFSYS_SHARED"), value.find_param("first"));
}

TEST(parser_schema, rejects_duplicate_arg_name)
{
    schema value{};
    ASSERT_TRUE(value.add_param(make_param("first", "", "--shared")));
    EXPECT_FALSE(value.add_param(make_param("second", "", "--shared")));

    EXPECT_EQ(value.find_param("second"), nullptr);
    EXPECT_EQ(value.find_param_by_arg("--shared"), value.find_param("first"));
}

TEST(parser_schema, finds_param_by_an_arg_alias)
{
    schema value{};
    auto   param      = make_param("output_format", "", "--output-format");
    param.arg_aliases = { "-f" };
    ASSERT_TRUE(value.add_param(std::move(param)));

    const auto* by_id = value.find_param("output_format");
    ASSERT_NE(by_id, nullptr);
    EXPECT_EQ(value.find_param_by_arg("--output-format"), by_id);
    EXPECT_EQ(value.find_param_by_arg("-f"), by_id);
}

TEST(parser_schema, rejects_a_spelling_another_row_uses)
{
    EXPECT_TRUE(accepts_second_row("--second", { "-s" }));
    EXPECT_FALSE(accepts_second_row("--second", { "-f" }));
    EXPECT_FALSE(accepts_second_row("--second", { "--first" }));
    EXPECT_FALSE(accepts_second_row("-f", {}));
}

TEST(parser_schema, rejects_a_repeated_empty_or_orphan_alias)
{
    EXPECT_FALSE(accepts_second_row("--second", { "--second" }));
    EXPECT_FALSE(accepts_second_row("--second", { "" }));
    EXPECT_FALSE(accepts_second_row("", { "-s" }));
}

TEST(parser_schema, rejects_an_empty_arg_spelling)
{
    // make_param() reads an empty name as "no arg", so set the empty arg directly.
    const auto empty_arg_accepted = [](std::vector<std::string> aliases) {
        schema value{};
        auto   param      = make_param("empty_arg");
        param.arg         = std::string{};
        param.arg_aliases = std::move(aliases);
        return value.add_param(std::move(param));
    };

    EXPECT_FALSE(empty_arg_accepted({}));
    EXPECT_FALSE(empty_arg_accepted({ "-e" }));

    // No arg at all is still a valid row: it is set by environment or file only.
    schema value{};
    EXPECT_TRUE(value.add_param(make_param("no_arg")));
}

TEST(parser_schema, indexes_stay_valid_after_growth)
{
    schema value{};
    ASSERT_TRUE(value.add_param(make_param("first", "ROCPROFSYS_FIRST", "--first")));
    for(int idx = 0; idx < k_extra_params; ++idx)
    {
        ASSERT_TRUE(value.add_param(make_param("param_" + std::to_string(idx))));
    }

    const auto* first = value.find_param_by_env("ROCPROFSYS_FIRST");
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->id, "first");
    EXPECT_EQ(value.find_param_by_arg("--first"), first);
}

TEST(parser_schema, rejects_an_empty_id)
{
    schema value{};
    EXPECT_FALSE(value.add_param(make_param("")));
    EXPECT_TRUE(value.params().empty());
}

TEST(parser_schema, params_in_category)
{
    schema value{};
    auto   first    = make_param("first");
    first.category  = "tracing";
    auto second     = make_param("second");
    second.category = "sampling";
    auto third      = make_param("third");
    third.category  = "tracing";
    ASSERT_TRUE(value.add_param(first));
    ASSERT_TRUE(value.add_param(second));
    ASSERT_TRUE(value.add_param(third));

    const auto tracing = value.params_in_category("tracing");
    ASSERT_EQ(tracing.size(), 2U);
    EXPECT_EQ(tracing.at(0)->id, "first");
    EXPECT_EQ(tracing.at(1)->id, "third");
    EXPECT_TRUE(value.params_in_category("missing").empty());
}

TEST(parser_schema, effect_fields_round_trip)
{
    auto param          = make_param("flat_profile", "", "--flat-profile");
    param.assigns       = { { "log_level", "debug" } };
    param.choices       = { "pftrace", "proto" };
    param.arg_min_count = 1;
    param.arg_max_count = 2;

    schema value{};
    ASSERT_TRUE(value.add_param(std::move(param)));
    const auto* stored = value.find_param("flat_profile");
    ASSERT_NE(stored, nullptr);
    EXPECT_EQ(stored->assigns.at("log_level"), "debug");
    EXPECT_EQ(stored->choices, (std::vector<std::string>{ "pftrace", "proto" }));
    EXPECT_EQ(stored->arg, "--flat-profile");
    EXPECT_EQ(stored->arg_min_count, 1U);
    EXPECT_EQ(stored->arg_max_count, 2U);
}

TEST(parser_schema, records_a_backend_name)
{
    auto param    = make_param("domains");
    param.type    = param_type::enumeration;
    param.backend = "rocprofiler-sdk";

    schema value{};
    ASSERT_TRUE(value.add_param(std::move(param)));
    const auto* stored = value.find_param("domains");
    ASSERT_NE(stored, nullptr);
    EXPECT_EQ(stored->backend.value_or(""), "rocprofiler-sdk");
}

TEST(parser_schema, rejects_an_empty_backend_or_a_backend_on_the_wrong_type)
{
    schema value{};
    auto   empty  = make_param("domains");
    empty.backend = "";
    EXPECT_FALSE(value.add_param(std::move(empty)));

    for(const auto type : { param_type::boolean, param_type::integer, param_type::number,
                            param_type::string, param_type::path })
    {
        auto param    = make_param("domains");
        param.type    = type;
        param.backend = "rocprofiler-sdk";
        EXPECT_FALSE(value.add_param(std::move(param))) << static_cast<int>(type);
    }
    EXPECT_EQ(value.find_param("domains"), nullptr);

    for(const auto type : { param_type::enumeration, param_type::enumeration_list })
    {
        auto param =
            make_param(std::string{ "row_" } + std::to_string(static_cast<int>(type)));
        param.type    = type;
        param.backend = "papi";
        EXPECT_TRUE(value.add_param(std::move(param))) << static_cast<int>(type);
    }
}

TEST(parser_schema, split_list_trims_and_rejects_an_empty_separator)
{
    EXPECT_EQ(split_list(" alpha, beta ", ","),
              (std::vector<std::string>{ "alpha", "beta" }));
    EXPECT_EQ(split_list("", ","), std::vector<std::string>{});
    EXPECT_FALSE(split_list("alpha", "").has_value());
}

TEST(parser_schema, split_list_ignores_a_separator_at_either_end)
{
    EXPECT_EQ(split_list("alpha,", ","), std::vector<std::string>{ "alpha" });
    EXPECT_EQ(split_list(" , alpha", ","), std::vector<std::string>{ "alpha" });
    EXPECT_EQ(split_list(",", ","), (std::vector<std::string>{ "", "" }));
    EXPECT_EQ(split_list(",,", ","), (std::vector<std::string>{ "", "" }));
    EXPECT_EQ(split_list("alpha,,beta", ","),
              (std::vector<std::string>{ "alpha", "", "beta" }));
}

TEST(parser_schema, join_list_skips_blank_items_and_does_not_double_a_separator)
{
    using items = std::vector<std::string>;
    EXPECT_EQ(join_list(items{ "alpha", "beta" }, ","), "alpha,beta");
    EXPECT_EQ(join_list(items{ " alpha ", " beta " }, ","), "alpha,beta");
    EXPECT_EQ(join_list(items{ "", "alpha", " ", "beta", "" }, ","), "alpha,beta");
    EXPECT_EQ(join_list(items{ "alpha,", "beta" }, ","), "alpha,beta");
    EXPECT_EQ(join_list(items{ "alpha", ",beta" }, ","), "alpha,beta");
    EXPECT_EQ(join_list(items{ "alpha", ",", "beta" }, ","), "alpha,beta");
    EXPECT_EQ(join_list(items{ "alpha", ",", ",", "beta" }, ","), "alpha,,beta");
    EXPECT_EQ(join_list(items{ "alpha,beta" }, ","), "alpha,beta");
    EXPECT_EQ(join_list(items{ "," }, ","), ",");
    EXPECT_EQ(join_list(items{ "" }, ","), "");
    EXPECT_EQ(join_list(items{}, ","), "");
}

TEST(parser_schema, a_listed_spelling_is_deprecated_and_a_deprecated_row_is_all_of_them)
{
    auto param        = make_param("sampling_freq", "", "--sampling-freq");
    param.arg_aliases = { "-f", "--freq" };
    EXPECT_FALSE(is_deprecated_spelling(param, "--freq"));

    param.deprecated =
        deprecation{ .replacement = "--sampling-freq", .spellings = { "--freq" } };
    EXPECT_TRUE(is_deprecated_spelling(param, "--freq"));
    EXPECT_FALSE(is_deprecated_spelling(param, "-f"));
    EXPECT_FALSE(is_deprecated_spelling(param, "--sampling-freq"));

    param.deprecated = deprecation{ .replacement = "--sampling-freq", .spellings = {} };
    EXPECT_TRUE(is_deprecated_spelling(param, "--freq"));
    EXPECT_TRUE(is_deprecated_spelling(param, "-f"));
    EXPECT_TRUE(is_deprecated_spelling(param, "--sampling-freq"));
}

TEST(parser_schema, deprecation_implicit_value_and_separator_round_trip)
{
    auto param          = make_param("configs", "", "--configs");
    param.arg_aliases   = { "-c" };
    param.deprecated    = deprecation{ .replacement = "--config", .spellings = { "-c" } };
    param.arg_min_count = 0;
    param.arg_max_count = 2;
    param.implicit_value = "none";
    param.separator      = ":";

    schema value{};
    ASSERT_TRUE(value.add_param(std::move(param)));
    const auto* stored = value.find_param("configs");
    ASSERT_NE(stored, nullptr);
    const auto deprecated = stored->deprecated.value_or(deprecation{});
    EXPECT_EQ(deprecated.replacement, "--config");
    EXPECT_EQ(deprecated.spellings, std::vector<std::string>{ "-c" });
    EXPECT_EQ(stored->implicit_value, "none");
    EXPECT_EQ(stored->separator, ":");
}
