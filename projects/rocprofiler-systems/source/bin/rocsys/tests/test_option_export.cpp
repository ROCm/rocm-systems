// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocsys/option_export.hpp"
#include "rocsys/options.hpp"
#include "rocsys/profile/schema.hpp"
#include "rocsys/schema.hpp"
#include "rocsys/verb/parse.hpp"

#include "common/defines.h"
#include "common/preset_registry.hpp"
#include "parser/default_parser.hpp"
#include "parser/file_parser.hpp"
#include "parser/schema.hpp"
#include "parser/value_text.hpp"

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>

#include <algorithm>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rocprofsys::rocsys::testing
{
namespace
{
using ::testing::IsEmpty;

rocm_domains
installed()
{
    return { .supported = { "hip_api", "kernel_dispatch" }, .defaults = { "hip_api" } };
}

std::vector<std::string>
values_of(const nlohmann::json& items, const char* key)
{
    auto values = std::vector<std::string>{};
    std::ranges::transform(items, std::back_inserter(values),
                           [key](const nlohmann::json& item) { return item.at(key); });
    return values;
}

/// The "[<mode>.<category>]" line, then the start of the "<id> =" line of each option
/// in @p settings, each after a newline.
void
append_category_lines(std::vector<std::string>& lines, const std::string& mode,
                      const std::string& category, const nlohmann::ordered_json& settings)
{
    lines.push_back(fmt::format("\n[{}.{}]\n", mode, category));
    for(const auto& [key, value] : settings.items())
    {
        if(!key.starts_with('_'))
        {
            lines.push_back(fmt::format("\n{} =", key));
        }
    }
}

/// append_category_lines() for each category of each mode in @p document, an
/// export_config().
std::vector<std::string>
text_lines_of(const nlohmann::ordered_json& document)
{
    auto lines = std::vector<std::string>{};
    for(const auto& [mode, categories] : document.items())
    {
        if(!categories.is_object())
        {
            continue;
        }
        for(const auto& [category, settings] : categories.items())
        {
            append_category_lines(lines, mode, category, settings);
        }
    }
    return lines;
}

/// The row of @p schema whose id is @p param_id; null when it has none.
const nlohmann::json*
find_row(const nlohmann::json& schema, const std::string& param_id)
{
    const auto& rows = schema.at("parameters");
    const auto found = std::ranges::find_if(rows, [&param_id](const nlohmann::json& row) {
        return row.at("id") == param_id;
    });
    return found == rows.end() ? nullptr : &*found;
}

/// The defaults of @p layer an exported file holds: not those of its actions, of the rows
/// without a spelling, or of the rows whose default is this machine's.
parser::typed_values_t
portable_defaults(const verb::catalog& layer)
{
    auto defaults = parser::default_parser{}.parse(layer.schema).values;
    std::erase_if(defaults, [&layer](const auto& item) {
        const auto& param_id = item.first;
        return !layer.schema.find_param(param_id)->arg ||
               std::ranges::count(verb::k_action_ids, param_id) != 0 ||
               std::ranges::count(layer.system_default_ids, param_id) != 0;
    });
    return defaults;
}
}  // namespace

TEST(rocsys_full_config_export, modes_are_common_then_each_subcommand_with_a_catalog)
{
    const auto document = export_full_config(installed());
    EXPECT_EQ(document.at("version"), ROCPROFSYS_VERSION_STRING);
    EXPECT_EQ(values_of(document.at("schemas"), "mode"),
              (std::vector<std::string>{ "common", "profile" }));
}

TEST(rocsys_full_config_export,
     common_holds_the_rocsys_options_with_the_installed_domains)
{
    const auto  document = export_full_config(installed());
    const auto& common   = document.at("schemas").at(0);
    EXPECT_EQ(values_of(common.at("parameters"), "id"),
              (std::vector<std::string>{ "trace", "output_path", "log_level" }));

    const auto* trace = find_row(common, "trace");
    ASSERT_NE(trace, nullptr);
    EXPECT_EQ(trace->at("choices"), nlohmann::json::parse(R"([
        "mpi", "ucx", "openshmem", "hip", "hip_api", "kernel_dispatch"
    ])"));
    EXPECT_EQ(trace->at("deprecated"), nlohmann::json::parse(R"({
        "replacement": "--trace", "spellings": [ "--traces" ]
    })"));
}

TEST(rocsys_full_config_export,
     profile_holds_every_row_of_its_catalog_with_the_composites)
{
    const auto  document = export_full_config(installed());
    const auto& profile  = document.at("schemas").at(1);
    const auto  catalog  = profile::make_catalog(std::make_shared<preset_registry>());
    auto        ids      = std::vector<std::string>{};
    std::ranges::transform(catalog.schema.params(), std::back_inserter(ids),
                           &parser::schema_param::id);
    EXPECT_EQ(values_of(profile.at("parameters"), "id"), ids);

    const auto* output_format = find_row(profile, "output_format");
    ASSERT_NE(output_format, nullptr);
    EXPECT_EQ(output_format->at("arg"), "--output-format");
    EXPECT_EQ(output_format->at("assigns"),
              nlohmann::json::parse(R"({ "cout_output": "false" })"));
    EXPECT_EQ(output_format->at("choice_flags").at("use_rocpd"),
              nlohmann::json::parse(R"([ "rocpd" ])"));
    const auto* trace = find_row(profile, "trace");
    ASSERT_NE(trace, nullptr);
    EXPECT_FALSE(trace->contains("arg"));
}

TEST(rocsys_config_export, holds_the_version_then_each_mode_in_full_config_order)
{
    const auto document = export_config(installed());
    auto       keys     = std::vector<std::string>{};
    for(const auto& [key, value] : document.items())
    {
        keys.push_back(key);
    }
    EXPECT_EQ(keys, (std::vector<std::string>{ "_version", "common", "profile" }));
    EXPECT_EQ(document.at("_version"), ROCPROFSYS_VERSION_STRING);
}

TEST(rocsys_config_export, each_mode_reads_back_as_the_defaults_of_its_portable_options)
{
    const auto document = export_config(installed());
    const auto layers   = std::vector<std::pair<std::string, verb::catalog>>{
        { "common", make_catalog(installed()) },
        { "profile", profile::make_catalog(std::make_shared<preset_registry>()) },
    };
    for(const auto& [mode, layer] : layers)
    {
        SCOPED_TRACE(mode);
        const auto section = nlohmann::json::parse(document.at(mode).dump());
        const auto parsed  = parser::file_parser{}.parse(layer.schema, section);
        EXPECT_THAT(parsed.errors, IsEmpty());

        EXPECT_EQ(parsed.values, portable_defaults(layer));
    }
}

TEST(rocsys_config_export, leaves_out_derived_and_machine_specific_rows)
{
    const auto text = export_config_text(installed());
    EXPECT_NE(text.find("\noutput_format = rocpd\n"), std::string::npos) << text;
    for(const auto* param_id :
        { "trace", "use_rocpd", "profile", "json_output", "text_output", "cout_output",
          "thread_pool_size", "sampling_cputime_signal", "sampling_realtime_signal",
          "sampling_overflow_signal" })
    {
        const auto line = fmt::format("\n{} =", param_id);
        // "trace" is also a rocsys option, so look in the profile sections only.
        EXPECT_EQ(text.find(line, text.find("\n[profile.")), std::string::npos)
            << param_id;
    }
}

TEST(rocsys_config_text_export, names_the_version_then_writes_each_mode)
{
    const auto text = export_config_text(installed());
    EXPECT_EQ(text.rfind(std::string{ "# rocsys configuration, rocprofiler-systems " } +
                             ROCPROFSYS_VERSION_STRING +
                             "\n# Each option is set to its default.\n\n[common.",
                         0),
              0U)
        << text;
    EXPECT_NE(text.find("\n[common.logging]\n# Log level\nlog_level = info\n"),
              std::string::npos)
        << text;
    EXPECT_TRUE(text.ends_with('\n') && !text.ends_with("\n\n")) << text;
}

TEST(rocsys_config_text_export, has_the_sections_and_options_of_the_json_export)
{
    const auto text = export_config_text(installed());
    for(const auto& line : text_lines_of(export_config(installed())))
    {
        EXPECT_NE(text.find(line), std::string::npos) << line;
    }
    EXPECT_EQ(text.find("[profile.preset]"), std::string::npos);
    EXPECT_EQ(text.find("\nlist_presets ="), std::string::npos);
}

TEST(rocsys_config_export, describes_each_option_before_its_value)
{
    const auto  document = export_config(installed());
    const auto& logging  = document.at("common").at("logging");
    EXPECT_EQ(logging.dump(), R"({"_log_level":"Log level","log_level":"info"})");
    EXPECT_FALSE(document.at("profile").contains("preset"));
}
}  // namespace rocprofsys::rocsys::testing
