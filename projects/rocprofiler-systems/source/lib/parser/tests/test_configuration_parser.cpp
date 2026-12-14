// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "parser/backend.hpp"
#include "parser/cli_parser.hpp"
#include "parser/config_store.hpp"
#include "parser/configuration_parser.hpp"
#include "parser/env_parser.hpp"
#include "parser/help.hpp"
#include "parser/preset_parser.hpp"
#include "parser/schema.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>  // NOLINT(misc-include-cleaner): json::parse
#include <nlohmann/json_fwd.hpp>

#include <stdlib.h>  // POSIX ::getenv and ::unsetenv

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

using namespace rocprofsys::parser;

namespace
{
constexpr std::size_t k_catalog_size = 7;

bool
contains_text(const std::vector<std::string>& errors, std::string_view text)
{
    return std::ranges::any_of(errors, [text](const std::string& item) {
        return item.find(text) != std::string::npos;
    });
}

/// An environment that sets only @p variable, to @p value.
env_parser::lookup_t
environment_with(std::string variable, std::string value)
{
    return [variable = std::move(variable), value = std::move(value)](
               std::string_view name) -> std::optional<std::string> {
        return name == variable ? std::optional{ value } : std::nullopt;
    };
}

/// A preset registry that knows only the preset @p name.
configuration_parser::preset_lookup_t
preset_with(std::string name, preset_parser::settings_t settings)
{
    return
        [name = std::move(name), settings = std::move(settings)](std::string_view asked) {
            return asked == name ? settings : preset_parser::settings_t{};
        };
}

class scoped_temp_file
{
public:
    explicit scoped_temp_file(const std::string& contents)
    : m_path(make_path())
    {
        std::ofstream{ m_path } << contents;
    }

    ~scoped_temp_file()
    {
        std::error_code error;
        std::filesystem::remove(m_path, error);
    }

    scoped_temp_file(const scoped_temp_file&)            = delete;
    scoped_temp_file& operator=(const scoped_temp_file&) = delete;
    scoped_temp_file(scoped_temp_file&&)                 = delete;
    scoped_temp_file& operator=(scoped_temp_file&&)      = delete;

    [[nodiscard]] std::string path() const { return m_path.string(); }

private:
    [[nodiscard]] static std::filesystem::path make_path()
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        const auto  name = std::string{ info == nullptr ? "parser" : info->name() };
        static std::atomic<std::uint64_t> s_serial{ 0 };
        return std::filesystem::path{ ::testing::TempDir() } /
               (name + "-" + std::to_string(s_serial.fetch_add(1)) + ".json");
    }

    std::filesystem::path m_path;
};

class letter_backend final : public backend_interface
{
public:
    [[nodiscard]] std::string_view name() const override { return "letters"; }

    [[nodiscard]] std::vector<std::string> choices(const schema_param&) const override
    {
        return { "alpha", "beta" };
    }
};

schema_param
named(std::string param_id, param_type type)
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

/// The catalog most tests parse: where output goes, the preset and config file, a
/// bounded verbosity, and three switches.
schema
demo_schema()
{
    constexpr double k_verbose_minimum = -1.0;
    constexpr double k_verbose_maximum = 4.0;

    const auto row = [](std::string param_id, std::string description,
                        std::string category, param_type type) {
        auto param        = named(std::move(param_id), type);
        param.description = std::move(description);
        param.category    = std::move(category);
        return param;
    };
    auto output = row("output_path", "Directory for output files", "configuration",
                      param_type::path);
    output.env  = "ROCPROFSYS_OUTPUT_PATH";
    output.arg  = "--output";
    auto preset =
        row("preset", "Named preset to apply", "configuration", param_type::string);
    preset.arg       = "--preset";
    auto config_file = row("config_file", "JSON file of parameter values",
                           "configuration", param_type::path);
    config_file.arg  = "--config";
    auto verbose =
        row("verbose", "Verbosity level from -1 to 4", "logging", param_type::integer);
    verbose.default_value = "0";
    verbose.min           = k_verbose_minimum;
    verbose.max           = k_verbose_maximum;
    verbose.env           = "ROCPROFSYS_VERBOSE";
    verbose.arg           = "--verbose";
    auto debug = row("debug", "Enable debug mode", "logging", param_type::boolean);
    debug.default_value = "false";
    debug.env           = "ROCPROFSYS_DEBUG";
    debug.arg           = "--debug";
    auto trace = row("trace", "Enable Perfetto tracing", "tracing", param_type::boolean);
    trace.default_value = "false";
    trace.env           = "ROCPROFSYS_TRACE";
    trace.arg           = "--trace";
    auto profile =
        row("profile", "Enable call-stack profiling", "tracing", param_type::boolean);
    profile.default_value = "false";
    profile.env           = "ROCPROFSYS_PROFILE";
    profile.arg           = "--profile";

    schema catalog{};
    catalog.set_version("1.0");
    for(auto& param : std::vector<schema_param>{
            std::move(output), std::move(preset), std::move(config_file),
            std::move(verbose), std::move(debug), std::move(trace), std::move(profile) })
    {
        add_param(catalog, std::move(param));
    }
    return catalog;
}

configuration_parser
make_parser()
{
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    EXPECT_TRUE(parser.initialize(demo_schema())) << parser.failure();
    return parser;
}

schema
letter_schema()
{
    schema value{};
    auto   letter       = named("letter", param_type::enumeration);
    letter.category     = "demo";
    letter.backend      = "letters";
    letter.arg          = "--letter";
    auto trace          = named("trace", param_type::boolean);
    trace.category      = "tracing";
    trace.default_value = "false";
    trace.arg           = "--trace";
    add_param(value, std::move(letter));
    add_param(value, std::move(trace));
    return value;
}

/// A basic "--mode" row and an advanced "--hidden" row.
schema
level_schema()
{
    schema value{};
    auto   mode        = named("mode", param_type::enumeration);
    mode.category      = "sampling";
    mode.arg           = "--mode";
    mode.description   = "Sampling mode";
    mode.choices       = { "realtime", "cputime" };
    auto hidden        = named("hidden", param_type::boolean);
    hidden.category    = "sampling";
    hidden.level       = param_level::advanced;
    hidden.arg         = "--hidden";
    hidden.description = "Hidden option";
    add_param(value, std::move(mode));
    add_param(value, std::move(hidden));
    return value;
}

schema_param
flag_row(std::string param_id, std::string category, std::string description)
{
    auto param        = named(std::move(param_id), param_type::boolean);
    param.arg         = "--" + param.id;
    param.category    = std::move(category);
    param.description = std::move(description);
    return param;
}

/// Rows of every shape the summary prints: an alias, no description, no arg, no
/// category, an advanced row beside basic ones, and a category with only an advanced row.
schema
summary_schema()
{
    schema value{};
    auto   format        = named("output_format", param_type::enumeration);
    format.category      = "output";
    format.arg           = "--output-format";
    format.arg_aliases   = { "-f" };
    format.description   = "Output format";
    format.choices       = { "pftrace", "proto" };
    auto hidden          = flag_row("hidden", "tracing", "Hidden");
    hidden.level         = param_level::advanced;
    auto dump            = flag_row("dump", "debug", "Dump state");
    dump.level           = param_level::advanced;
    auto verbose         = named("verbose", param_type::integer);
    verbose.arg          = "--verbose";
    verbose.description  = "Verbosity";
    auto internal        = named("internal", param_type::string);
    internal.description = "Internal setting";
    add_param(value, std::move(format));
    add_param(value, flag_row("trace", "tracing", "Enable tracing"));
    add_param(value, flag_row("quiet", "tracing", ""));
    add_param(value, std::move(hidden));
    add_param(value, std::move(dump));
    add_param(value, std::move(verbose));
    add_param(value, std::move(internal));
    return value;
}

/// config_file and preset with environment names, as a catalog may give them.
schema
selector_schema()
{
    schema value{};
    auto   config_file = named("config_file", param_type::path);
    config_file.arg    = "--config";
    config_file.env    = "ROCPROFSYS_CONFIG_FILE";
    auto preset        = named("preset", param_type::string);
    preset.arg         = "--preset";
    preset.env         = "ROCPROFSYS_PRESET";
    auto verbose       = named("verbose", param_type::integer);
    verbose.arg        = "--verbose";
    verbose.env        = "ROCPROFSYS_VERBOSE";
    add_param(value, std::move(config_file));
    add_param(value, std::move(preset));
    add_param(value, std::move(verbose));
    return value;
}

/// An environment whose ROCPROFSYS_CONFIG_FILE names a missing file and whose
/// ROCPROFSYS_PRESET names "quiet".
std::optional<std::string>
selector_environment(std::string_view name)
{
    if(name == "ROCPROFSYS_CONFIG_FILE")
    {
        return "missing.json";
    }
    if(name == "ROCPROFSYS_PRESET")
    {
        return "quiet";
    }
    return std::nullopt;
}

/// "quiet" sets verbose and names the preset "loud", which would set it again.
preset_parser::settings_t
chained_presets(std::string_view name)
{
    if(name == "quiet")
    {
        return { { "ROCPROFSYS_PRESET", "loud" }, { "ROCPROFSYS_VERBOSE", "-1" } };
    }
    if(name == "loud")
    {
        return { { "ROCPROFSYS_VERBOSE", "4" } };
    }
    return {};
}

configuration_parser
make_letter_parser(bool with_backend)
{
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    EXPECT_TRUE(parser.initialize(letter_schema())) << parser.failure();
    if(with_backend)
    {
        EXPECT_TRUE(parser.add_backend(std::make_unique<letter_backend>()));
    }
    return parser;
}

schema
effect_schema()
{
    schema value{};
    auto   debug          = named("debug", param_type::boolean);
    debug.category        = "logging";
    debug.default_value   = "false";
    debug.arg             = "--debug";
    debug.env             = "ROCPROFSYS_DEBUG";
    debug.assigns         = { { "log_level", "debug" } };
    auto log_level        = named("log_level", param_type::string);
    log_level.category    = "logging";
    log_level.arg         = "--log-level";
    auto profile          = named("profile", param_type::boolean);
    profile.category      = "tracing";
    profile.default_value = "false";
    profile.arg           = "--profile";
    auto flat             = named("flat_profile", param_type::boolean);
    flat.category         = "tracing";
    flat.arg              = "--flat-profile";
    flat.required         = { "profile" };
    auto left             = named("left", param_type::boolean);
    left.category         = "tracing";
    left.arg              = "--left";
    left.conflicts        = { "right" };
    auto right            = named("right", param_type::boolean);
    right.category        = "tracing";
    right.arg             = "--right";
    add_param(value, std::move(debug));
    add_param(value, std::move(log_level));
    add_param(value, std::move(profile));
    add_param(value, std::move(flat));
    add_param(value, std::move(left));
    add_param(value, std::move(right));
    return value;
}
}  // namespace

TEST(parser_configuration, built_in_catalog_is_help_text)
{
    auto       parser     = make_parser();
    const auto schema_ptr = parser.config_schema();
    ASSERT_NE(schema_ptr, nullptr);
    EXPECT_EQ(schema_ptr->version(), "1.0");
    EXPECT_EQ(schema_ptr->params().size(), k_catalog_size);
    EXPECT_FALSE(schema_ptr->find_param("preset")->env.has_value());
    EXPECT_FALSE(schema_ptr->find_param("config_file")->env.has_value());
    EXPECT_EQ(schema_ptr->find_param("verbose")->env.value_or(""), "ROCPROFSYS_VERBOSE");
    EXPECT_DOUBLE_EQ(schema_ptr->find_param("verbose")->min.value_or(0.0), -1.0);
    EXPECT_EQ(schema_ptr->find_param("trace")->category, "tracing");

    const auto values = parser.parse({});
    EXPECT_EQ(values.at("verbose"), "0");
    EXPECT_EQ(values.at("debug"), "false");
    EXPECT_EQ(values.at("trace"), "false");
    EXPECT_EQ(values.find("output_path"), values.end());
    EXPECT_TRUE(parser.errors().empty());

    const auto help = parser.render_help();
    EXPECT_EQ(help.find("--help"), std::string::npos);
    EXPECT_EQ(help.find("General"), std::string::npos);
    EXPECT_NE(help.find("configuration"), std::string::npos);
    EXPECT_EQ(help.find("ROCPROFSYS_PRESET"), std::string::npos);
    EXPECT_EQ(parser.parse({ "--verbose", "-1" }).at("verbose"), "-1");
}

TEST(parser_configuration, command_line_overrides_lower_sources)
{
    const scoped_temp_file file{ R"({
        "configuration": { "output_path": "from-file" },
        "tracing": { "trace": true }
    })" };
    auto                   parser = make_parser();
    parser.set_environment(environment_with("ROCPROFSYS_VERBOSE", "1"));
    parser.set_preset_lookup(
        preset_with("balanced", { { "ROCPROFSYS_OUTPUT_PATH", "from-preset" },
                                  { "ROCPROFSYS_PROFILE", "true" } }));

    const auto values = parser.parse({ "--config", file.path(), "--preset", "balanced",
                                       "--verbose", "3", "--", "./app" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(values, (value_map_t{ { "config_file", file.path() },
                                    { "debug", "false" },
                                    { "output_path", "from-preset" },
                                    { "preset", "balanced" },
                                    { "profile", "true" },
                                    { "trace", "true" },
                                    { "verbose", "3" } }));
    EXPECT_EQ(parser.command(), std::vector<std::string>{ "./app" });
}

TEST(parser_configuration, cli_output_overrides_preset_and_file)
{
    const scoped_temp_file file{
        R"({ "configuration": { "output_path": "from-file" } })"
    };
    auto parser = make_parser();
    parser.set_preset_lookup([](std::string_view) {
        return preset_parser::settings_t{ { "ROCPROFSYS_OUTPUT_PATH", "from-preset" } };
    });
    const auto values = parser.parse(
        { "--config", file.path(), "--preset", "balanced", "--output", "from-cli" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(values.at("output_path"), "from-cli");
}

TEST(parser_configuration, preset_overrides_the_file_and_environment)
{
    const scoped_temp_file file{
        R"({ "configuration": { "output_path": "from-file" } })"
    };
    auto parser = make_parser();
    parser.set_environment(environment_with("ROCPROFSYS_OUTPUT_PATH", "from-env"));
    parser.set_preset_lookup(
        preset_with("balanced", { { "ROCPROFSYS_OUTPUT_PATH", "from-preset" } }));
    const auto values = parser.parse({ "--config", file.path(), "--preset", "balanced" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(values.at("output_path"), "from-preset");
}

TEST(parser_configuration, a_config_file_cannot_choose_the_preset_or_another_file)
{
    const scoped_temp_file file{ R"({
        "configuration": {
            "config_file": "missing.json",
            "output_path": "from-file",
            "preset": "balanced"
        }
    })" };
    auto                   parser = make_parser();
    parser.set_preset_lookup(
        preset_with("balanced", { { "ROCPROFSYS_PROFILE", "true" } }));
    const auto values = parser.parse({ "--config", file.path() });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(values.at("output_path"), "from-file");
    EXPECT_EQ(values.at("profile"), "false");
}

TEST(parser_configuration, only_the_command_line_chooses_the_file_and_the_preset)
{
    configuration_parser parser;
    parser.set_environment(selector_environment);
    ASSERT_TRUE(parser.initialize(selector_schema())) << parser.failure();
    parser.set_preset_lookup(chained_presets);

    const auto from_environment = parser.parse({});
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_FALSE(from_environment.contains("verbose"));

    const auto from_command_line = parser.parse({ "--preset", "quiet" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(from_command_line.at("verbose"), "-1");
}

TEST(parser_configuration, an_export_after_a_preset_reads_back_as_plain_settings)
{
    auto parser = make_parser();
    parser.set_preset_lookup(
        preset_with("balanced", { { "ROCPROFSYS_PROFILE", "true" } }));
    auto values = parser.parse({ "--preset", "balanced", "--verbose", "4" });
    ASSERT_TRUE(parser.errors().empty());

    const scoped_temp_file file{ parser.export_as_json() };
    auto                   from_file = make_parser();
    auto                   read_back = from_file.parse({ "--config", file.path() });
    EXPECT_TRUE(from_file.errors().empty());
    read_back.erase("config_file");
    EXPECT_EQ(read_back, values);
}

TEST(parser_configuration, unknown_options_are_forwarded_and_parsing_continues)
{
    auto parser = make_parser();
    parser.set_unknown_option(unknown_option::forward);
    const auto forwarded =
        parser.parse({ "--gpu=temp", "--output", "kept", "--not-an-option", "value",
                       "--debug", "--", "./app" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(forwarded.at("output_path"), "kept");
    EXPECT_EQ(forwarded.at("debug"), "true");
    EXPECT_EQ(parser.unparsed(),
              (std::vector<std::string>{ "--gpu=temp", "--not-an-option", "value" }));
    EXPECT_EQ(parser.command(), std::vector<std::string>{ "./app" });

    parser.set_unknown_option(unknown_option::report);
    static_cast<void>(parser.parse({ "--not-an-option" }));
    EXPECT_TRUE(contains_text(parser.errors(), "unknown option"));
    EXPECT_TRUE(parser.unparsed().empty());
}

TEST(parser_configuration, rejects_values_outside_the_schema)
{
    auto parser = make_parser();
    EXPECT_EQ(parser.parse({}).at("verbose"), "0");
    const auto values = parser.parse({ "--verbose", "9" });
    EXPECT_EQ(parser.get<std::int64_t>("verbose"), 0);
    EXPECT_EQ(values.at("verbose"), "0");
    EXPECT_TRUE(contains_text(parser.errors(), "verbose"));
}

TEST(parser_configuration, rejects_values_outside_a_backend_catalog)
{
    auto       parser  = make_letter_parser(true);
    const auto refused = parser.parse({ "--letter", "nope" });
    EXPECT_TRUE(contains_text(parser.errors(), "command line"));
    EXPECT_FALSE(refused.contains("letter"));
    EXPECT_EQ(refused.at("trace"), "false");

    const auto accepted = parser.parse({ "--letter", "beta" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(accepted.at("letter"), "beta");
}

TEST(parser_configuration, names_the_list_element_a_backend_refuses)
{
    auto catalog     = letter_schema();
    auto letters     = named("letters", param_type::enumeration_list);
    letters.category = "demo";
    letters.arg      = "--letters";
    letters.backend  = "letters";
    add_param(catalog, std::move(letters));
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    ASSERT_TRUE(parser.initialize(std::move(catalog))) << parser.failure();
    ASSERT_TRUE(parser.add_backend(std::make_unique<letter_backend>()));

    static_cast<void>(parser.parse({ "--letters", "alpha,nope" }));
    EXPECT_EQ(parser.errors(),
              (std::vector<std::string>{
                  "invalid value 'nope' for parameter 'letters' from command line" }));
}

TEST(parser_configuration, unknown_backend_does_not_reject_every_value)
{
    auto       parser = make_letter_parser(false);
    const auto values = parser.parse({ "--letter", "alpha" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(values.at("letter"), "alpha");
    EXPECT_EQ(values.at("trace"), "false");
}

TEST(parser_configuration, reports_conflicts_and_requirements)
{
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    ASSERT_TRUE(parser.initialize(effect_schema())) << parser.failure();

    static_cast<void>(parser.parse({ "--left", "--right" }));
    EXPECT_TRUE(contains_text(parser.errors(), "mutually exclusive"));

    static_cast<void>(parser.parse({ "--flat-profile" }));
    EXPECT_TRUE(contains_text(parser.errors(), "requires"));
}

TEST(parser_configuration, reports_a_preset_that_is_not_applied_or_unknown)
{
    auto parser = make_parser();
    static_cast<void>(parser.parse({ "--preset", "missing" }));
    EXPECT_TRUE(contains_text(parser.errors(), "was not applied"));

    parser.set_preset_lookup(preset_with("balanced", {}));
    static_cast<void>(parser.parse({ "--preset", "empty" }));
    EXPECT_TRUE(contains_text(parser.errors(), "unknown preset"));

    static_cast<void>(parser.parse({ "--preset=" }));
    EXPECT_TRUE(parser.errors().empty());
}

TEST(parser_configuration, help_can_show_one_topic)
{
    auto       parser = make_parser();
    const auto basic  = parser.render_help();
    EXPECT_NE(basic.find("--output"), std::string::npos);
    EXPECT_NE(basic.find("--trace"), std::string::npos);
    EXPECT_EQ(basic.find("type:"), std::string::npos);

    const auto tracing = parser.render_help(param_level::basic, "tracing");
    EXPECT_NE(tracing.find("--trace"), std::string::npos);
    EXPECT_EQ(tracing.find("--output"), std::string::npos);

    const auto missing = parser.render_help(param_level::basic, "missing");
    EXPECT_NE(missing.find("No parameters match topic"), std::string::npos);
}

TEST(parser_configuration, help_shows_an_advanced_row_only_at_the_advanced_level)
{
    configuration_parser parser;
    ASSERT_TRUE(parser.initialize(level_schema())) << parser.failure();
    const auto basic    = parser.render_help();
    const auto advanced = parser.render_help(param_level::advanced);
    EXPECT_NE(basic.find("--mode"), std::string::npos);
    EXPECT_NE(basic.find("choices: realtime cputime"), std::string::npos);
    EXPECT_EQ(basic.find("--hidden"), std::string::npos);
    EXPECT_NE(advanced.find("--hidden"), std::string::npos);
}

TEST(parser_configuration, exports_only_values_that_are_not_defaults)
{
    auto parser = make_parser();
    parser.set_environment(environment_with("ROCPROFSYS_TRACE", "Y"));
    static_cast<void>(parser.parse({ "--verbose", "4", "--output", "exported" }));

    EXPECT_EQ(parser.export_as_environment(),
              (value_map_t{ { "ROCPROFSYS_OUTPUT_PATH", "exported" },
                            { "ROCPROFSYS_TRACE", "true" },
                            { "ROCPROFSYS_VERBOSE", "4" } }));
    EXPECT_EQ(nlohmann::json::parse(parser.export_as_json()), nlohmann::json::parse(R"({
        "configuration": { "output_path": "exported" },
        "logging": { "verbose": 4 },
        "tracing": { "trace": true }
    })"));
}

TEST(parser_configuration, applies_the_export_to_the_process_environment)
{
    auto parser = make_parser();
    static_cast<void>(parser.parse({ "--verbose", "4", "--output", "exported" }));
    parser.apply_to_environment();
    EXPECT_STREQ(::getenv("ROCPROFSYS_VERBOSE"), "4");
    EXPECT_STREQ(::getenv("ROCPROFSYS_OUTPUT_PATH"), "exported");
    ::unsetenv("ROCPROFSYS_VERBOSE");
    ::unsetenv("ROCPROFSYS_OUTPUT_PATH");
}

TEST(parser_configuration, exported_values_read_back_the_same)
{
    auto       parser = make_parser();
    const auto values =
        parser.parse({ "--verbose", "4", "--output", "exported", "--trace" });
    ASSERT_TRUE(parser.errors().empty());

    const auto exported         = parser.export_as_environment();
    auto       from_environment = make_parser();
    from_environment.set_environment(
        [&exported](std::string_view name) -> std::optional<std::string> {
            const auto found = exported.find(name);
            return found == exported.end() ? std::nullopt
                                           : std::optional{ found->second };
        });
    EXPECT_EQ(from_environment.parse({}), values);

    const scoped_temp_file file{ parser.export_as_json() };
    auto                   from_file = make_parser();
    auto                   read_back = from_file.parse({ "--config", file.path() });
    EXPECT_TRUE(from_file.errors().empty());
    read_back.erase("config_file");
    EXPECT_EQ(read_back, values);
}

TEST(parser_configuration, flag_takes_an_optional_value_but_not_the_command)
{
    auto       parser    = make_parser();
    const auto separated = parser.parse({ "--trace", "--", "true" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(separated.at("trace"), "true");
    ASSERT_EQ(parser.command().size(), 1U);
    EXPECT_EQ(parser.command().front(), "true");

    const auto following = parser.parse({ "--trace", "false" });
    EXPECT_EQ(following.at("trace"), "false");
    EXPECT_TRUE(parser.command().empty());
    EXPECT_TRUE(parser.errors().empty());

    static_cast<void>(parser.parse({ "--trace", "word" }));
    EXPECT_TRUE(contains_text(parser.errors(), "invalid value 'word'"));
}

TEST(parser_configuration, a_directory_config_path_is_reported)
{
    auto       parser    = make_parser();
    const auto directory = ::testing::TempDir();
    const auto values    = parser.parse({ "--config", directory });
    ASSERT_EQ(parser.errors().size(), 1U);
    EXPECT_EQ(parser.errors().front(),
              "configuration path '" + directory + "' is a directory");
    EXPECT_EQ(values.at("verbose"), "0");
}

TEST(parser_configuration, parse_reads_argv_after_the_program_name)
{
    constexpr int k_argc  = 2;
    auto          program = std::string{ "tool" };
    auto          option  = std::string{ "--trace" };
    auto          argv = std::array<char*, 3>{ program.data(), option.data(), nullptr };

    auto parser = make_parser();
    EXPECT_EQ(parser.parse(k_argc, argv.data()).at("trace"), "true");
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(parser.parse(0, nullptr).at("trace"), "false");
    EXPECT_TRUE(parser.errors().empty());
}

TEST(parser_configuration, refuses_a_catalog_that_assigns_an_invalid_value)
{
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    ASSERT_TRUE(parser.initialize(effect_schema())) << parser.failure();

    auto broken_catalog = effect_schema();
    auto broken         = named("broken", param_type::boolean);
    broken.category     = "logging";
    broken.arg          = "--broken";
    broken.assigns      = { { "profile", "not-a-bool" } };
    add_param(broken_catalog, std::move(broken));
    EXPECT_FALSE(parser.initialize(std::move(broken_catalog)));
    EXPECT_NE(
        parser.failure().find("parameter 'broken' assigns invalid value 'not-a-bool' to "
                              "'profile'"),
        std::string::npos);
    EXPECT_EQ(parser.config_schema()->find_param("broken"), nullptr);
}

TEST(parser_configuration, assigns_run_after_precedence)
{
    configuration_parser parser;
    parser.set_environment(environment_with("ROCPROFSYS_DEBUG", "true"));
    ASSERT_TRUE(parser.initialize(effect_schema())) << parser.failure();

    EXPECT_EQ(parser.parse({ "--debug" }).at("log_level"), "debug");
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(parser.parse({ "--log-level", "quiet" }).at("log_level"), "quiet");
}

TEST(parser_configuration, source_of_tells_a_default_from_a_given_value)
{
    auto parser = make_parser();
    EXPECT_EQ(parser.source_of("verbose"), std::nullopt);
    static_cast<void>(parser.parse({}));
    EXPECT_EQ(parser.get<std::int64_t>("verbose"), 0);
    EXPECT_EQ(parser.source_of("verbose"), config_source::default_value);

    static_cast<void>(parser.parse({ "--verbose", "0" }));
    EXPECT_EQ(parser.source_of("verbose"), config_source::command_line);
    EXPECT_EQ(parser.source_of("output_path"), std::nullopt);
}

TEST(parser_configuration, a_default_assigns_nothing)
{
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    ASSERT_TRUE(parser.initialize(effect_schema())) << parser.failure();
    EXPECT_FALSE(parser.parse({}).contains("log_level"));
}

TEST(parser_configuration, assigns_need_the_option_on)
{
    std::optional<std::string> debug_variable;
    configuration_parser       parser;
    parser.set_environment(
        [&debug_variable](std::string_view name) -> std::optional<std::string> {
            return name == "ROCPROFSYS_DEBUG" ? debug_variable : std::nullopt;
        });
    ASSERT_TRUE(parser.initialize(effect_schema())) << parser.failure();

    EXPECT_EQ(parser.parse({ "--debug" }).at("log_level"), "debug");
    EXPECT_FALSE(parser.parse({ "--debug=false" }).contains("log_level"));
    debug_variable = "false";
    EXPECT_FALSE(parser.parse({}).contains("log_level"));
    debug_variable = "true";
    EXPECT_EQ(parser.parse({}).at("log_level"), "debug");
}

TEST(parser_configuration, a_second_parse_drops_what_the_first_one_set)
{
    auto       parser = make_parser();
    const auto first  = parser.parse({ "--output", "first", "--trace" });
    ASSERT_EQ(first.at("output_path"), "first");
    ASSERT_EQ(first.at("trace"), "true");
    const auto second = parser.parse({});
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_FALSE(second.contains("output_path"));
    EXPECT_FALSE(parser.get<std::string>("output_path").has_value());
    EXPECT_EQ(second.at("trace"), "false");
    EXPECT_EQ(parser.get<bool>("trace"), std::optional<bool>{ false });
}

TEST(parser_configuration,
     an_assign_that_contradicts_a_value_from_the_same_source_is_an_error)
{
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    ASSERT_TRUE(parser.initialize(effect_schema())) << parser.failure();

    const auto expect_contradiction = [&parser](const std::vector<std::string>& args) {
        const auto values = parser.parse(args);
        EXPECT_EQ(parser.errors(),
                  std::vector<std::string>{
                      "parameter 'debug' assigns 'debug' to 'log_level', which the "
                      "command line sets to 'quiet'" });
        EXPECT_EQ(values.at("log_level"), "quiet");
    };
    expect_contradiction({ "--debug", "--log-level", "quiet" });
    expect_contradiction({ "--log-level", "quiet", "--debug" });
    EXPECT_EQ(parser.parse({ "--debug", "--log-level", "debug" }).at("log_level"),
              "debug");
    EXPECT_TRUE(parser.errors().empty());
}

TEST(parser_configuration, an_assigned_value_the_backend_refuses_is_reported)
{
    auto catalog = letter_schema();
    auto all     = named("all_letters", param_type::boolean);
    all.category = "demo";
    all.arg      = "--all-letters";
    all.assigns  = { { "letter", "nope" } };
    add_param(catalog, std::move(all));
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    ASSERT_TRUE(parser.initialize(std::move(catalog))) << parser.failure();
    ASSERT_TRUE(parser.add_backend(std::make_unique<letter_backend>()));
    const auto values = parser.parse({ "--all-letters" });
    EXPECT_FALSE(values.contains("letter"));
    EXPECT_TRUE(contains_text(parser.errors(), "letter"));
}

TEST(parser_configuration, failed_initialize_keeps_the_previous_catalog)
{
    auto   parser = make_parser();
    schema bad{};
    auto   flag        = named("flag", param_type::boolean);
    flag.default_value = "not-a-bool";
    ASSERT_TRUE(bad.add_param(std::move(flag)));
    EXPECT_FALSE(parser.initialize(bad));
    EXPECT_FALSE(parser.failure().empty());
    EXPECT_NE(parser.config_schema()->find_param("verbose"), nullptr);
}

TEST(parser_configuration, help_shows_backend_choices_and_a_category_word)
{
    auto   parser   = make_letter_parser(true);
    schema extra    = letter_schema();
    auto   orphan   = named("orphan", param_type::boolean);
    orphan.category = "ghost";
    orphan.arg      = "--orphan";
    ASSERT_TRUE(extra.add_param(std::move(orphan)));
    ASSERT_TRUE(parser.initialize(extra));
    ASSERT_TRUE(parser.add_backend(std::make_unique<letter_backend>()));

    const auto help = parser.render_help();
    EXPECT_NE(help.find("--letter"), std::string::npos);
    EXPECT_NE(help.find("alpha"), std::string::npos);
    EXPECT_NE(help.find("ghost"), std::string::npos);
    EXPECT_NE(help.find("--orphan"), std::string::npos);
    EXPECT_EQ(help.find("--orphan <value>"), std::string::npos);

    const auto letter = parser.render_help(param_level::basic, "--letter");
    EXPECT_NE(letter.find("choices: alpha beta\n"), std::string::npos) << letter;
    EXPECT_EQ(letter.find("--orphan"), std::string::npos) << letter;
}

TEST(parser_configuration, help_starts_with_the_first_category)
{
    const auto help = make_parser().render_help();
    EXPECT_EQ(help.rfind("configuration\n", 0), 0U) << help;
}

TEST(parser_configuration, help_lists_arg_aliases)
{
    schema catalog{};
    auto   format      = named("output_format", param_type::enumeration);
    format.category    = "output";
    format.arg         = "--output-format";
    format.arg_aliases = { "-f" };
    format.choices     = { "pftrace", "proto" };
    ASSERT_TRUE(catalog.add_param(std::move(format)));
    configuration_parser parser;
    ASSERT_TRUE(parser.initialize(std::move(catalog))) << parser.failure();

    const auto help = parser.render_help();
    EXPECT_NE(help.find("  -f, --output-format <value>\n"), std::string::npos) << help;
    EXPECT_NE(help.find("choices: pftrace proto\n"), std::string::npos) << help;
}

TEST(parser_configuration, help_lists_each_default_and_quotes_an_empty_one)
{
    schema catalog{};
    auto   prefix        = named("output_prefix", param_type::string);
    prefix.category      = "output";
    prefix.arg           = "--output-prefix";
    prefix.default_value = "";
    auto freq            = named("sampling_freq", param_type::number);
    freq.category        = "output";
    freq.arg             = "--sampling-freq";
    freq.default_value   = "300";
    ASSERT_TRUE(catalog.add_param(std::move(prefix)));
    ASSERT_TRUE(catalog.add_param(std::move(freq)));
    configuration_parser parser;
    ASSERT_TRUE(parser.initialize(std::move(catalog))) << parser.failure();

    const auto help = parser.render_help();
    EXPECT_NE(help.find("      default: \"\"\n"), std::string::npos) << help;
    EXPECT_NE(help.find("      default: 300\n"), std::string::npos) << help;
}

TEST(parser_configuration, help_lists_a_rows_choices_then_its_backends)
{
    auto catalog = letter_schema();
    auto all     = named("letters_or_all", param_type::enumeration);
    all.category = "demo";
    all.arg      = "--letters-or-all";
    all.backend  = "letters";
    all.choices  = { "all" };
    add_param(catalog, std::move(all));
    configuration_parser parser;
    ASSERT_TRUE(parser.initialize(std::move(catalog))) << parser.failure();
    ASSERT_TRUE(parser.add_backend(std::make_unique<letter_backend>()));

    const auto help = parser.render_help();
    EXPECT_NE(help.find("choices: all alpha beta\n"), std::string::npos) << help;
    EXPECT_TRUE(parser.parse({ "--letters-or-all", "all" }).contains("letters_or_all"));
    EXPECT_TRUE(parser.errors().empty());
}

TEST(parser_configuration, summary_lists_each_row_on_one_line_under_its_category)
{
    EXPECT_EQ(format_summary(summary_schema()),
              "output\n"
              "  -f, --output-format  Output format\n"
              "\n"
              "tracing\n"
              "  --trace              Enable tracing\n"
              "  --quiet\n"
              "\n"
              "  --verbose            Verbosity\n"
              "  internal             Internal setting\n"
              "\n");
}

TEST(parser_configuration, summary_shows_advanced_rows_at_the_advanced_level)
{
    EXPECT_EQ(format_summary(summary_schema(), param_level::advanced),
              "output\n"
              "  -f, --output-format  Output format\n"
              "\n"
              "tracing\n"
              "  --trace              Enable tracing\n"
              "  --quiet\n"
              "  --hidden             Hidden\n"
              "\n"
              "debug\n"
              "  --dump               Dump state\n"
              "\n"
              "  --verbose            Verbosity\n"
              "  internal             Internal setting\n"
              "\n");
}

TEST(parser_configuration, help_topic_names_one_option_by_any_of_its_spellings)
{
    configuration_parser parser;
    ASSERT_TRUE(parser.initialize(summary_schema())) << parser.failure();
    const auto* expected = "output\n"
                           "  -f, --output-format <value>\n"
                           "      Output format\n"
                           "      choices: pftrace proto\n"
                           "\n";
    EXPECT_EQ(parser.render_help(param_level::basic, "--output-format"), expected);
    EXPECT_EQ(parser.render_help(param_level::basic, "-f"), expected);
    EXPECT_EQ(parser.render_help(param_level::basic, "--hidden"), "tracing\n"
                                                                  "  --hidden\n"
                                                                  "      Hidden\n"
                                                                  "\n");
}

TEST(parser_configuration, details_print_after_the_choices_in_help_only)
{
    schema value{};
    auto   format      = named("output_format", param_type::enumeration);
    format.category    = "output";
    format.arg         = "--output-format";
    format.choices     = { "pftrace", "proto" };
    format.details     = { "First detail", "Second detail" };
    format.env         = "ROCPROFSYS_OUTPUT_FORMAT";
    format.description = "Output format";
    add_param(value, std::move(format));
    EXPECT_EQ(format_help(value), "output\n"
                                  "  --output-format <value>\n"
                                  "      Output format\n"
                                  "      choices: pftrace proto\n"
                                  "      First detail\n"
                                  "      Second detail\n"
                                  "      env: ROCPROFSYS_OUTPUT_FORMAT\n"
                                  "\n");
    EXPECT_EQ(format_summary(value), "output\n"
                                     "  --output-format  Output format\n"
                                     "\n");
}

TEST(parser_configuration, help_leaves_out_a_category_with_no_row_shown)
{
    configuration_parser parser;
    ASSERT_TRUE(parser.initialize(summary_schema())) << parser.failure();
    EXPECT_EQ(parser.render_help().find("debug\n"), std::string::npos);
    EXPECT_NE(parser.render_help(param_level::advanced).find("debug\n  --dump\n"),
              std::string::npos);
    EXPECT_NE(parser.render_help(param_level::basic, "debug").find("No parameters match"),
              std::string::npos);
}

TEST(parser_configuration, reads_argc_and_reports_an_uninitialized_parser)
{
    configuration_parser bare;
    EXPECT_TRUE(bare.parse({}).empty());
    EXPECT_TRUE(contains_text(bare.errors(), "parser is not initialized"));
    EXPECT_FALSE(bare.add_backend(std::make_unique<letter_backend>()));

    auto                 parser = make_parser();
    std::array<char*, 4> argv{ const_cast<char*>("tool"), const_cast<char*>("--verbose"),
                               const_cast<char*>("2"), nullptr };
    const auto           values = parser.parse(3, argv.data());
    EXPECT_EQ(values.at("verbose"), "2");
}

namespace
{
constexpr std::string_view k_freq_deprecation =
    "option '--freq' is deprecated and will be removed in a future release; use "
    "'--sampling-freq' instead";

/// "-f, --sampling-freq" with "--freq" as a deprecated spelling, and a deprecated row.
schema
deprecation_schema()
{
    schema value{};
    auto   freq      = named("sampling_freq", param_type::number);
    freq.category    = "sampling";
    freq.description = "Sampling frequency";
    freq.env         = "ROCPROFSYS_SAMPLING_FREQ";
    freq.arg         = "--sampling-freq";
    freq.arg_aliases = { "--freq", "-f" };
    freq.deprecated =
        deprecation{ .replacement = "--sampling-freq", .spellings = { "--freq" } };
    auto old_row        = named("old_row", param_type::boolean);
    old_row.category    = "sampling";
    old_row.description = "An old switch";
    old_row.arg         = "--old";
    old_row.arg_aliases = { "-o" };
    old_row.deprecated  = deprecation{ .replacement = "--new", .spellings = {} };
    auto preset         = named("preset", param_type::string);
    preset.arg          = "--preset";
    add_param(value, std::move(freq));
    add_param(value, std::move(old_row));
    add_param(value, std::move(preset));
    return value;
}

configuration_parser
make_deprecation_parser()
{
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    EXPECT_TRUE(parser.initialize(deprecation_schema())) << parser.failure();
    return parser;
}

/// "--cpu" (an integer with the implicit value 100, from a preset or the environment
/// too) that assigns "use_sampling" true, and the switch "--use-sampling".
schema
implicit_schema()
{
    schema value{};
    auto   cpu         = named("cpu", param_type::integer);
    cpu.category       = "sampling";
    cpu.env            = "ROCPROFSYS_CPU";
    cpu.arg            = "--cpu";
    cpu.implicit_value = "100";
    cpu.assigns        = { { "use_sampling", "true" } };
    auto sampling      = named("use_sampling", param_type::boolean);
    sampling.category  = "sampling";
    sampling.env       = "ROCPROFSYS_USE_SAMPLING";
    sampling.arg       = "--use-sampling";
    auto preset        = named("preset", param_type::string);
    preset.arg         = "--preset";
    add_param(value, std::move(cpu));
    add_param(value, std::move(sampling));
    add_param(value, std::move(preset));
    return value;
}

configuration_parser
make_implicit_parser()
{
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    EXPECT_TRUE(parser.initialize(implicit_schema())) << parser.failure();
    return parser;
}
}  // namespace

TEST(parser_configuration, a_deprecated_spelling_gives_a_warning_for_that_parse_only)
{
    auto       parser = make_deprecation_parser();
    const auto values = parser.parse({ "--freq", "50", "--", "./app" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(parser.warnings(),
              std::vector<std::string>{ std::string{ k_freq_deprecation } });
    EXPECT_EQ(values.at("sampling_freq"), "50");

    static_cast<void>(parser.parse({ "--sampling-freq", "50" }));
    EXPECT_TRUE(parser.warnings().empty());
    static_cast<void>(parser.parse({ "-f=50" }));
    EXPECT_TRUE(parser.warnings().empty());
}

TEST(parser_configuration,
     a_value_from_the_environment_or_a_preset_gives_no_deprecation_warning)
{
    auto parser = make_deprecation_parser();
    parser.set_environment(environment_with("ROCPROFSYS_SAMPLING_FREQ", "50"));
    parser.set_preset_lookup(
        preset_with("fast", { { "ROCPROFSYS_SAMPLING_FREQ", "100" } }));
    const auto values = parser.parse({ "--preset", "fast" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(parser.warnings(),
              std::vector<std::string>{ "'sampling_freq': the preset value '100' "
                                        "overrides '50' from the environment" });
    EXPECT_EQ(values.at("sampling_freq"), "100");
}

TEST(parser_configuration, a_new_initialize_drops_the_warnings_of_the_last_parse)
{
    auto parser = make_deprecation_parser();
    static_cast<void>(parser.parse({ "--freq", "50" }));
    ASSERT_EQ(parser.warnings().size(), 1U);
    ASSERT_TRUE(parser.initialize(deprecation_schema())) << parser.failure();
    EXPECT_TRUE(parser.warnings().empty());
}

TEST(parser_configuration, help_moves_a_deprecated_spelling_to_a_deprecated_line)
{
    const auto parser = make_deprecation_parser();
    EXPECT_EQ(parser.render_help(param_level::basic, "--sampling-freq"),
              "sampling\n"
              "  -f, --sampling-freq <value>\n"
              "      Sampling frequency\n"
              "      deprecated: --freq, use --sampling-freq\n"
              "      env: ROCPROFSYS_SAMPLING_FREQ\n"
              "\n");
    EXPECT_EQ(parser.render_help(param_level::basic, "--freq"),
              parser.render_help(param_level::basic, "--sampling-freq"));
}

TEST(parser_configuration, help_keeps_every_spelling_of_a_deprecated_row)
{
    const auto parser = make_deprecation_parser();
    EXPECT_EQ(parser.render_help(param_level::basic, "-o"),
              "sampling\n"
              "  -o, --old\n"
              "      An old switch\n"
              "      deprecated: use --new\n"
              "\n");
}

TEST(parser_configuration, the_summary_leaves_out_a_deprecated_row_and_spelling)
{
    EXPECT_EQ(format_summary(deprecation_schema()),
              "sampling\n"
              "  -f, --sampling-freq  Sampling frequency\n"
              "\n"
              "  --preset\n"
              "\n");
}

TEST(parser_configuration, the_summary_leaves_out_a_category_of_only_deprecated_rows)
{
    schema value{};
    auto   old_row     = named("old_row", param_type::boolean);
    old_row.category   = "legacy";
    old_row.arg        = "--old";
    old_row.deprecated = deprecation{ .replacement = "--new", .spellings = {} };
    add_param(value, std::move(old_row));
    add_param(value, flag_row("trace", "tracing", "Enable tracing"));
    EXPECT_EQ(format_summary(value), "tracing\n"
                                     "  --trace  Enable tracing\n"
                                     "\n");
    EXPECT_NE(format_help(value).find("legacy\n  --old\n"), std::string::npos);
}

TEST(parser_configuration, help_puts_short_spellings_first_in_any_order_given)
{
    schema value{};
    auto   format      = named("output_format", param_type::enumeration);
    format.category    = "output";
    format.arg         = "--output-format";
    format.arg_aliases = { "--format", "-f", "-F" };
    format.choices     = { "pftrace" };
    add_param(value, std::move(format));
    EXPECT_NE(format_help(value).find("  -f, -F, --output-format, --format <value>\n"),
              std::string::npos);
    EXPECT_EQ(format_summary(value), "output\n"
                                     "  -f, -F, --output-format, --format\n"
                                     "\n");
}

TEST(parser_configuration, an_implicit_value_ranks_above_a_preset_and_the_environment)
{
    auto parser = make_implicit_parser();
    parser.set_environment(environment_with("ROCPROFSYS_CPU", "10"));
    parser.set_preset_lookup(preset_with("slow", { { "ROCPROFSYS_CPU", "20" } }));

    EXPECT_EQ(parser.parse({}).at("cpu"), "10");
    EXPECT_EQ(parser.parse({ "--preset", "slow" }).at("cpu"), "20");
    EXPECT_EQ(parser.parse({ "--preset", "slow", "--cpu" }).at("cpu"), "100");
    EXPECT_TRUE(parser.errors().empty());
}

TEST(parser_configuration, an_explicit_value_beats_the_implicit_one_of_the_same_option)
{
    auto parser = make_implicit_parser();
    EXPECT_EQ(parser.parse({ "--cpu", "50", "--cpu" }).at("cpu"), "50");
    EXPECT_EQ(parser.parse({ "--cpu", "--cpu=50" }).at("cpu"), "50");
    EXPECT_TRUE(parser.errors().empty());
}

TEST(parser_configuration, an_implicit_value_is_exported_like_a_command_line_value)
{
    auto parser = make_implicit_parser();
    static_cast<void>(parser.parse({ "--cpu" }));
    EXPECT_EQ(parser.export_as_environment(),
              (value_map_t{ { "ROCPROFSYS_CPU", "100" },
                            { "ROCPROFSYS_USE_SAMPLING", "true" } }));
}

TEST(parser_configuration, an_explicit_option_beats_what_an_implicit_value_assigns)
{
    auto       parser = make_implicit_parser();
    const auto values = parser.parse({ "--cpu", "--use-sampling=false" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(values.at("cpu"), "100");
    EXPECT_EQ(values.at("use_sampling"), "false");
}

TEST(parser_configuration, two_explicit_values_that_disagree_still_conflict)
{
    auto       parser = make_implicit_parser();
    const auto values = parser.parse({ "--cpu", "50", "--use-sampling=false" });
    EXPECT_EQ(parser.errors(),
              std::vector<std::string>{
                  "parameter 'cpu' assigns 'true' to 'use_sampling', which the command "
                  "line sets to 'false'" });
    EXPECT_EQ(values.at("use_sampling"), "false");
}

TEST(parser_configuration, an_implicit_value_a_backend_refuses_is_reported_and_dropped)
{
    auto catalog          = letter_schema();
    auto letter           = named("letter_or_bare", param_type::enumeration);
    letter.category       = "demo";
    letter.arg            = "--bare-letter";
    letter.backend        = "letters";
    letter.implicit_value = "nope";
    add_param(catalog, std::move(letter));
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    ASSERT_TRUE(parser.initialize(std::move(catalog))) << parser.failure();
    ASSERT_TRUE(parser.add_backend(std::make_unique<letter_backend>()));

    const auto values = parser.parse({ "--bare-letter" });
    EXPECT_FALSE(values.contains("letter_or_bare"));
    EXPECT_EQ(parser.errors(),
              std::vector<std::string>{ "invalid value 'nope' for parameter "
                                        "'letter_or_bare' from command line (implicit "
                                        "value)" });
    EXPECT_EQ(parser.parse({ "--bare-letter", "beta" }).at("letter_or_bare"), "beta");
}

TEST(parser_configuration,
     two_options_that_assign_different_values_to_one_target_conflict)
{
    auto catalog   = effect_schema();
    auto quiet     = named("quiet", param_type::boolean);
    quiet.category = "logging";
    quiet.arg      = "--quiet";
    quiet.assigns  = { { "log_level", "quiet" } };
    add_param(catalog, std::move(quiet));
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    ASSERT_TRUE(parser.initialize(std::move(catalog))) << parser.failure();

    static_cast<void>(parser.parse({ "--debug", "--quiet" }));
    EXPECT_EQ(parser.errors(),
              std::vector<std::string>{
                  "parameter 'quiet' assigns 'quiet' to 'log_level', which the command "
                  "line sets to 'debug'" });
    static_cast<void>(parser.parse({ "--quiet" }));
    EXPECT_TRUE(parser.errors().empty());
}

TEST(parser_configuration, a_preset_sets_a_row_that_has_no_command_line_spelling)
{
    schema value{};
    auto   hidden   = named("hidden_switch", param_type::boolean);
    hidden.category = "internal";
    hidden.env      = "ROCPROFSYS_HIDDEN_SWITCH";
    add_param(value, std::move(hidden));
    add_param(value, flag_row("trace", "tracing", "Enable tracing"));
    auto preset = named("preset", param_type::string);
    preset.arg  = "--preset";
    add_param(value, std::move(preset));
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    ASSERT_TRUE(parser.initialize(std::move(value))) << parser.failure();
    parser.set_preset_lookup(
        preset_with("on", { { "ROCPROFSYS_HIDDEN_SWITCH", "true" } }));

    const auto values = parser.parse({ "--preset", "on" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(values.at("hidden_switch"), "true");
    EXPECT_EQ(parser.export_as_environment().at("ROCPROFSYS_HIDDEN_SWITCH"), "true");

    static_cast<void>(parser.parse({ "--hidden-switch" }));
    EXPECT_TRUE(contains_text(parser.errors(), "unknown option '--hidden-switch'"));
}

namespace
{
/// "--formats" flags trace and json_output from its choices, "--gpu" (bare allowed)
/// assigns use_gpu and forwards its metrics, and "--rate" forwards its value to freq.
schema
composite_schema()
{
    schema value{};
    auto   formats       = named("formats", param_type::enumeration_list);
    formats.category     = "output";
    formats.arg          = "--formats";
    formats.choices      = { "pftrace", "proto", "json" };
    formats.choice_flags = { { "trace", { "pftrace", "proto" } },
                             { "json_output", { "json" } } };
    auto gpu             = named("gpu", param_type::enumeration_list);
    gpu.category         = "gpu";
    gpu.arg              = "--gpu";
    gpu.choices          = { "busy", "temp" };
    gpu.arg_min_count    = 0;
    gpu.implicit_value   = "";
    gpu.assigns          = { { "use_gpu", "true" } };
    gpu.forwards         = { "gpu_metrics" };
    auto rate            = named("rate", param_type::integer);
    rate.category        = "sampling";
    rate.arg             = "--rate";
    rate.forwards        = { "freq" };
    auto trace           = named("trace", param_type::boolean);
    trace.env            = "ROCPROFSYS_TRACE";
    auto json_output     = named("json_output", param_type::boolean);
    json_output.env      = "ROCPROFSYS_JSON_OUTPUT";
    auto use_gpu         = named("use_gpu", param_type::boolean);
    use_gpu.env          = "ROCPROFSYS_USE_GPU";
    auto metrics         = named("gpu_metrics", param_type::string);
    metrics.env          = "ROCPROFSYS_GPU_METRICS";
    auto freq            = named("freq", param_type::number);
    freq.env             = "ROCPROFSYS_FREQ";
    freq.arg             = "--freq";
    auto preset          = named("preset", param_type::string);
    preset.arg           = "--preset";
    for(auto& param : std::vector<schema_param>{
            std::move(formats), std::move(gpu), std::move(rate), std::move(trace),
            std::move(json_output), std::move(use_gpu), std::move(metrics),
            std::move(freq), std::move(preset) })
    {
        add_param(value, std::move(param));
    }
    return value;
}

configuration_parser
make_composite_parser()
{
    configuration_parser parser;
    parser.set_environment([](std::string_view) { return std::optional<std::string>{}; });
    EXPECT_TRUE(parser.initialize(composite_schema())) << parser.failure();
    return parser;
}
}  // namespace

TEST(parser_configuration, choice_flags_set_each_target_from_the_listed_choices)
{
    auto parser = make_composite_parser();
    static_cast<void>(parser.parse({ "--formats", "proto" }));
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(parser.export_as_environment(),
              (value_map_t{ { "ROCPROFSYS_JSON_OUTPUT", "false" },
                            { "ROCPROFSYS_TRACE", "true" } }));
}

TEST(parser_configuration, forwards_copy_a_value_that_is_not_empty)
{
    auto parser = make_composite_parser();
    static_cast<void>(parser.parse({ "--gpu", "busy", "temp", "--rate", "50" }));
    EXPECT_TRUE(parser.errors().empty());
    const auto exported = parser.export_as_environment();
    EXPECT_EQ(exported.at("ROCPROFSYS_GPU_METRICS"), "busy,temp");
    EXPECT_EQ(exported.at("ROCPROFSYS_USE_GPU"), "true");
    EXPECT_EQ(exported.at("ROCPROFSYS_FREQ"), "50");
}

TEST(parser_configuration, a_bare_list_option_assigns_but_forwards_nothing)
{
    auto parser = make_composite_parser();
    static_cast<void>(parser.parse({ "--gpu" }));
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(parser.export_as_environment(),
              (value_map_t{ { "ROCPROFSYS_USE_GPU", "true" } }));
}

TEST(parser_configuration, a_forward_that_disagrees_with_the_same_source_is_an_error)
{
    auto parser = make_composite_parser();
    static_cast<void>(parser.parse({ "--rate", "50", "--freq", "10" }));
    EXPECT_EQ(parser.errors(),
              std::vector<std::string>{
                  "parameter 'rate' assigns '50' to 'freq', which the command line sets "
                  "to '10'" });
}

TEST(parser_configuration, a_value_that_overrides_a_lower_source_gives_a_warning)
{
    auto parser = make_composite_parser();
    parser.set_preset_lookup(preset_with(
        "traced", { { "ROCPROFSYS_TRACE", "true" }, { "ROCPROFSYS_FREQ", "20" } }));
    const auto values = parser.parse({ "--preset", "traced", "--formats", "json" });
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(values.at("trace"), "false");
    EXPECT_EQ(values.at("freq"), "20");
    EXPECT_EQ(parser.warnings(),
              std::vector<std::string>{
                  "'trace': the command line value 'false' overrides 'true' from the "
                  "preset" });
}

TEST(parser_configuration, a_preset_variable_without_a_row_is_passed_through)
{
    auto parser = make_composite_parser();
    parser.set_preset_lookup(preset_with(
        "wide", { { "ROCPROFSYS_USE_MPIP", " true " }, { "ROCPROFSYS_FREQ", "20" } }));
    static_cast<void>(parser.parse({ "--preset", "wide" }));
    EXPECT_TRUE(parser.errors().empty());
    EXPECT_EQ(
        parser.export_as_environment(),
        (value_map_t{ { "ROCPROFSYS_FREQ", "20" }, { "ROCPROFSYS_USE_MPIP", "true" } }));
}

TEST(parser_configuration, refuses_choice_flags_that_do_not_fit_the_row)
{
    auto catalog        = composite_schema();
    auto broken         = named("broken", param_type::enumeration_list);
    broken.arg          = "--broken";
    broken.choices      = { "one" };
    broken.choice_flags = { { "gpu_metrics", { "one" } }, { "trace", { "two" } } };
    add_param(catalog, std::move(broken));
    configuration_parser parser;
    EXPECT_FALSE(parser.initialize(std::move(catalog)));
    EXPECT_NE(parser.failure().find("flags 'gpu_metrics', which is not a boolean"),
              std::string::npos);
    EXPECT_NE(parser.failure().find("flags 'trace' with 'two', which is not one of its "
                                    "choices"),
              std::string::npos);
}
