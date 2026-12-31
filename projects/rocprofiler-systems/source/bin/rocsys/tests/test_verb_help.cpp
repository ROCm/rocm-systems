// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/verb/help.hpp"
#include "rocsys/verb/parse.hpp"

#include "parser/schema.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>
#include <string>

namespace rocprofsys::rocsys::testing
{
namespace
{
using ::testing::HasSubstr;
using ::testing::Not;

/// A basic --level row in "levels", an advanced --deep row in "depths", and a row
/// without a spelling that only a preset writes.
verb::catalog
fake_catalog()
{
    auto catalog = verb::catalog{};

    auto level        = parser::schema_param{};
    level.id          = "level";
    level.description = "How far to go";
    level.category    = "levels";
    level.type        = parser::param_type::integer;
    level.arg         = "--level";
    EXPECT_TRUE(catalog.schema.add_param(level));

    auto deep        = parser::schema_param{};
    deep.id          = "deep";
    deep.description = "Go deeper";
    deep.category    = "depths";
    deep.level       = parser::param_level::advanced;
    deep.arg         = "--deep";
    EXPECT_TRUE(catalog.schema.add_param(deep));

    auto hidden     = parser::schema_param{};
    hidden.id       = "hidden";
    hidden.category = "levels";
    hidden.env      = "VERB_HIDDEN";
    EXPECT_TRUE(catalog.schema.add_param(hidden));

    catalog.topics = {
        { .name = "levels", .blurb = "Level options" },
        { .name = "both", .blurb = "Level and depth", .option_ids = { "deep", "level" } }
    };
    catalog.quick_start = { "verb -- ./app" };
    return catalog;
}

TEST(verb_help, summary_lists_usage_rocsys_options_basic_rows_quick_start_and_topics)
{
    const auto text = verb::summary(fake_catalog(), "rocsys verb [options] -- <app>",
                                    "  --rocsys-option\n");

    EXPECT_THAT(text, HasSubstr("Usage: rocsys verb [options] -- <app>\n\n"
                                "Common options:\n  --rocsys-option\n\nOptions:\n"));
    EXPECT_THAT(text, HasSubstr("--level"));
    EXPECT_THAT(text, Not(HasSubstr("--deep")));
    EXPECT_THAT(text, Not(HasSubstr("hidden")));
    EXPECT_THAT(text, HasSubstr("\nQuick start:\n  verb -- ./app\n"));
    EXPECT_THAT(text,
                HasSubstr("\nHelp topics (--help=<topic>, or --help=<option> for one "
                          "option):\n"
                          "  levels  Level options\n"
                          "  both    Level and depth\n"
                          "  all     Every option, including the advanced ones\n"));
}

TEST(verb_help, all_lists_advanced_rows_but_not_rows_without_a_spelling)
{
    const auto text = verb::topic_help(fake_catalog(), "all");

    ASSERT_TRUE(text.has_value());
    EXPECT_THAT(text.value_or(""), HasSubstr("--deep"));
    EXPECT_THAT(text.value_or(""), HasSubstr("--level"));
    EXPECT_THAT(text.value_or(""), Not(HasSubstr("VERB_HIDDEN")));
}

TEST(verb_help, category_lists_only_its_rows)
{
    const auto text = verb::topic_help(fake_catalog(), "depths");

    ASSERT_TRUE(text.has_value());
    EXPECT_THAT(text.value_or(""), HasSubstr("--deep"));
    EXPECT_THAT(text.value_or(""), Not(HasSubstr("--level")));
}

TEST(verb_help, spelling_lists_its_row)
{
    const auto text = verb::topic_help(fake_catalog(), "--level");

    ASSERT_TRUE(text.has_value());
    EXPECT_THAT(text.value_or(""), HasSubstr("How far to go"));
    EXPECT_THAT(text.value_or(""), Not(HasSubstr("--deep")));
}

TEST(verb_help, domain_topic_lists_the_rows_it_names_across_categories)
{
    const auto text = verb::topic_help(fake_catalog(), "both");

    ASSERT_TRUE(text.has_value());
    EXPECT_THAT(text.value_or(""), HasSubstr("--deep"));
    EXPECT_THAT(text.value_or(""), HasSubstr("--level"));
}

TEST(verb_help, unknown_topic_is_nullopt)
{
    EXPECT_EQ(verb::topic_help(fake_catalog(), "nothing"), std::nullopt);
}

TEST(verb_help, domain_topic_naming_a_missing_row_throws_a_logic_error)
{
    auto catalog = fake_catalog();
    catalog.topics.push_back(
        { .name = "broken", .blurb = "", .option_ids = { "missing" } });

    EXPECT_THROW(static_cast<void>(verb::topic_help(catalog, "broken")),
                 std::logic_error);
}
}  // namespace
}  // namespace rocprofsys::rocsys::testing
