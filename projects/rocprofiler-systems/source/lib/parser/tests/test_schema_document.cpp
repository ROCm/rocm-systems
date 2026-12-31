// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "parser/backend.hpp"
#include "parser/configuration_parser.hpp"
#include "parser/schema.hpp"
#include "parser/schema_document.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace rocprofsys::parser;

namespace
{
constexpr double k_max_rate = 1000.0;

class metrics_backend final : public backend_interface
{
public:
    [[nodiscard]] std::string_view name() const override { return "metrics"; }

    [[nodiscard]] std::vector<std::string> choices(const schema_param&) const override
    {
        return { "temp", "power" };
    }
};

schema_param
make_param(std::string param_id, param_type type)
{
    auto param        = schema_param{};
    param.id          = std::move(param_id);
    param.type        = type;
    param.category    = "sampling";
    param.description = "A row";
    return param;
}

schema_param
cpu_row()
{
    auto param          = make_param("cpu", param_type::integer);
    param.description   = "Sample the CPU";
    param.details       = { "Turns sampling on" };
    param.default_value = "100";
    param.min           = 1.0;
    param.max           = k_max_rate;
    param.env           = "ROCPROFSYS_CPU";
    param.arg           = "--cpu";
    param.arg_aliases   = { "-c", "--old-cpu" };
    param.deprecated =
        deprecation{ .replacement = "--cpu", .spellings = { "--old-cpu" } };
    param.arg_min_count  = 0;
    param.arg_max_count  = 1;
    param.implicit_value = "100";
    param.conflicts      = { "gpu" };
    param.required       = { "use_sampling" };
    param.assigns        = { { "use_sampling", "true" } };
    param.forwards       = { "sampling_freq" };
    return param;
}

schema_param
gpu_row()
{
    auto param         = make_param("gpu", param_type::enumeration_list);
    param.level        = param_level::advanced;
    param.choices      = { "busy" };
    param.backend      = "metrics";
    param.arg          = "--gpu";
    param.choice_flags = { { "use_busy", { "busy" } } };
    return param;
}

schema
make_schema()
{
    auto catalog = schema{};
    EXPECT_TRUE(catalog.add_param(cpu_row()));
    EXPECT_TRUE(catalog.add_param(gpu_row()));
    return catalog;
}

backend_registry&
add_metrics(backend_registry& registry)
{
    EXPECT_TRUE(registry.add(std::make_unique<metrics_backend>()));
    return registry;
}
}  // namespace

TEST(parser_schema_document, a_row_writes_every_field_that_is_set)
{
    const auto document = schema_document(make_schema(), nullptr);
    ASSERT_EQ(document.at("parameters").size(), 2U);
    EXPECT_EQ(document.at("parameters").at(0), nlohmann::json::parse(R"({
        "id": "cpu",
        "description": "Sample the CPU",
        "category": "sampling",
        "level": "basic",
        "type": "integer",
        "details": [ "Turns sampling on" ],
        "default_value": "100",
        "min": 1.0,
        "max": 1000.0,
        "env": "ROCPROFSYS_CPU",
        "arg": "--cpu",
        "arg_aliases": [ "-c", "--old-cpu" ],
        "deprecated": { "replacement": "--cpu", "spellings": [ "--old-cpu" ] },
        "arg_min_count": 0,
        "arg_max_count": 1,
        "implicit_value": "100",
        "conflicts": [ "gpu" ],
        "required": [ "use_sampling" ],
        "assigns": { "use_sampling": "true" },
        "forwards": [ "sampling_freq" ]
    })"));
}

TEST(parser_schema_document, a_row_leaves_out_every_field_that_is_not_set)
{
    auto catalog    = schema{};
    auto param      = make_param("label", param_type::string);
    param.separator = ":";
    ASSERT_TRUE(catalog.add_param(std::move(param)));
    EXPECT_EQ(schema_document(catalog, nullptr), nlohmann::json::parse(R"({
        "parameters": [ {
            "id": "label",
            "description": "A row",
            "category": "sampling",
            "level": "basic",
            "type": "string",
            "separator": ":"
        } ]
    })"));
}

TEST(parser_schema_document, choices_are_the_rows_own_then_its_backends)
{
    backend_registry registry;
    const auto with_backend    = schema_document(make_schema(), &add_metrics(registry));
    const auto without_backend = schema_document(make_schema(), nullptr);
    const auto unregistered    = backend_registry{};
    const auto missing_backend = schema_document(make_schema(), &unregistered);

    const auto& gpu = with_backend.at("parameters").at(1);
    EXPECT_EQ(gpu.at("choices"), nlohmann::json::parse(R"([ "busy", "temp", "power" ])"));
    EXPECT_EQ(gpu.at("backend"), "metrics");
    EXPECT_EQ(gpu.at("level"), "advanced");
    EXPECT_EQ(gpu.at("type"), "enumeration_list");
    EXPECT_EQ(gpu.at("choice_flags"),
              nlohmann::json::parse(R"({ "use_busy": [ "busy" ] })"));
    EXPECT_EQ(without_backend.at("parameters").at(1).at("choices"),
              nlohmann::json::parse(R"([ "busy" ])"));
    EXPECT_EQ(missing_backend.at("parameters").at(1).at("choices"),
              nlohmann::json::parse(R"([ "busy" ])"));
}

TEST(parser_schema_document, rows_keep_schema_order_and_the_version_is_written_when_set)
{
    auto       catalog     = make_schema();
    const auto unversioned = schema_document(catalog, nullptr);
    catalog.set_version("2.1");
    const auto versioned = schema_document(catalog, nullptr);

    EXPECT_FALSE(unversioned.contains("version"));
    EXPECT_EQ(versioned.at("version"), "2.1");
    ASSERT_EQ(versioned.at("parameters").size(), 2U);
    EXPECT_EQ(versioned.at("parameters").at(0).at("id"), "cpu");
    EXPECT_EQ(versioned.at("parameters").at(1).at("id"), "gpu");
}

TEST(parser_schema_document, the_parser_exports_its_catalog_with_its_backends)
{
    auto catalog = schema{};
    ASSERT_TRUE(catalog.add_param(gpu_row()));
    auto use_busy = make_param("use_busy", param_type::boolean);
    ASSERT_TRUE(catalog.add_param(std::move(use_busy)));
    configuration_parser parser;
    const auto           before = parser.export_schema();
    ASSERT_TRUE(parser.initialize(catalog)) << parser.failure();
    ASSERT_TRUE(parser.add_backend(std::make_unique<metrics_backend>()));

    const auto exported = parser.export_schema();
    EXPECT_EQ(before, nlohmann::json::object());
    backend_registry registry;
    EXPECT_EQ(exported, schema_document(catalog, &add_metrics(registry)));
    EXPECT_EQ(exported.at("parameters").at(0).at("choices"),
              nlohmann::json::parse(R"([ "busy", "temp", "power" ])"));
}
