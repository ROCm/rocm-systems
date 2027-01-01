// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/verb/parse.hpp"

#include "parser/backend.hpp"
#include "parser/cli_parser.hpp"
#include "parser/schema.hpp"

#include "common/preset_registry.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace rocprofsys::rocsys::testing
{
namespace
{
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

constexpr auto k_level_variable = "VERB_LEVEL";

parser::schema_param
row(std::string param_id, parser::param_type type, std::string arg)
{
    return parser::schema_param{ .id   = std::move(param_id),
                                 .type = type,
                                 .arg  = std::move(arg) };
}

/// --level writes VERB_LEVEL; --boost assigns level 3; and the preset and action rows,
/// over the built-in presets.
verb::catalog
fake_catalog()
{
    auto catalog  = verb::catalog{};
    auto level    = row("level", parser::param_type::integer, "--level");
    level.env     = k_level_variable;
    auto boost    = row("boost", parser::param_type::boolean, "--boost");
    boost.assigns = { { "level", "3" } };
    for(auto& param :
        { level, boost, row("preset", parser::param_type::string, "--preset"),
          row("list_presets", parser::param_type::boolean, "--list-presets"),
          row("explain", parser::param_type::string, "--explain") })
    {
        EXPECT_TRUE(catalog.schema.add_param(param));
    }
    catalog.presets = std::make_shared<preset_registry>();
    catalog.command = "rocsys verb";
    return catalog;
}

TEST(verb_parse, rows_and_assigns_are_exported)
{
    EXPECT_EQ(verb::parse(fake_catalog(), { "--level", "2" }).environment,
              (parser::value_map_t{ { k_level_variable, "2" } }));
    EXPECT_EQ(verb::parse(fake_catalog(), { "--boost" }).environment,
              (parser::value_map_t{ { k_level_variable, "3" } }));
}

TEST(verb_parse, an_assign_and_a_row_that_disagree_are_an_error)
{
    const auto parsed = verb::parse(fake_catalog(), { "--boost", "--level", "2" });

    EXPECT_THAT(parsed.errors, ElementsAre("parameter 'boost' assigns '3' to 'level', "
                                           "which the command line sets to '2'"));
}

TEST(verb_parse, an_action_ends_the_run_with_its_exit_code)
{
    EXPECT_EQ(verb::parse(fake_catalog(), { "--list-presets" }).exit_code, 0);
    EXPECT_EQ(verb::parse(fake_catalog(), { "--explain", "no-such-preset" }).exit_code,
              1);
    EXPECT_EQ(verb::parse(fake_catalog(), { "--level", "2" }).exit_code, std::nullopt);
}

TEST(verb_parse, the_actions_name_the_verbs_command)
{
    ::testing::internal::CaptureStdout();
    static_cast<void>(verb::parse(fake_catalog(), { "--list-presets" }));
    static_cast<void>(verb::parse(fake_catalog(), { "--explain", "balanced" }));
    const auto text = ::testing::internal::GetCapturedStdout();

    EXPECT_THAT(text, HasSubstr("Usage: rocsys verb --preset=<name> -- ./app\n"));
    EXPECT_THAT(text, HasSubstr("Usage: rocsys verb --preset=balanced -- ./app\n"));
    EXPECT_THAT(text, Not(HasSubstr("rocprof-sys-run")));
}

TEST(verb_parse, no_action_runs_after_an_error)
{
    const auto parsed = verb::parse(fake_catalog(), { "--list-presets", "--unknown" });

    EXPECT_EQ(parsed.errors.size(), 1U);
    EXPECT_EQ(parsed.exit_code, std::nullopt);
}

TEST(verb_parse, a_refused_backend_is_a_logic_error)
{
    auto catalog         = fake_catalog();
    catalog.make_backend = [] { return std::unique_ptr<parser::backend_interface>{}; };

    EXPECT_THROW(static_cast<void>(verb::parse(catalog, {})), std::logic_error);
}

TEST(verb_parse, combine_lets_a_rocsys_variable_replace_the_verbs)
{
    const auto rocsys = parser::value_map_t{ { "SHARED", "rocsys" }, { "ROCSYS", "1" } };
    const auto verb   = parser::value_map_t{ { "SHARED", "verb" }, { "VERB", "2" } };

    EXPECT_EQ(verb::combine(rocsys, verb),
              (parser::value_map_t{
                  { "ROCSYS", "1" }, { "SHARED", "rocsys" }, { "VERB", "2" } }));
    EXPECT_EQ(verb::combine({}, verb), verb);
}

TEST(verb_parse, make_parser_uses_the_unknown_option_policy)
{
    auto config = verb::make_parser(fake_catalog(), parser::unknown_option::forward);
    static_cast<void>(config.parse({ "--tool-option", "--level", "2" }));

    EXPECT_THAT(config.errors(), IsEmpty());
    EXPECT_THAT(config.unparsed(), ElementsAre("--tool-option"));
}
}  // namespace
}  // namespace rocprofsys::rocsys::testing
