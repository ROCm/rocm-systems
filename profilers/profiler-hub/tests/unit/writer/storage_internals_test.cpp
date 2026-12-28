// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "v1/mock_database.hpp"

#include "writer/storage/schema.hpp"
#include "writer/storage/trace_id.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>

// Version-independent writer storage helpers (schema substitution and trace IDs).

namespace
{

using profiler_hub::writer::create_schema;
using profiler_hub::writer::generate_trace_id;
using profiler_hub::writer::substitute_placeholders;
using profiler_hub::writer::trace_id_t;
using profiler_hub::writer::test::mock_database_t;

TEST(schema_test, placeholders_are_replaced)
{
    const trace_id_t id{ .guid = "g-1", .table_suffix = "_g_1" };
    EXPECT_EQ(substitute_placeholders("a{{uuid}} {{guid}} {{schema_version}}"
                                      "{{view_upid}} {{schema_version_major}}"
                                      "{{schema_version_minor}}{{schema_version_patch}}",
                                      id,
                                      { .major = 3, .minor = 0, .patch = 1 }),
              "a_g_1 g-1 3.0.1 301");
    EXPECT_EQ(substitute_placeholders(
                  "no placeholder", id, { .major = 3, .minor = 0, .patch = 1 }),
              "no placeholder");
}

TEST(schema_test, unknown_or_unfinished_placeholder_throws)
{
    for(const auto* sql : { "{{unknown}}", "{{uuid", "{{}}" })
    {
        EXPECT_THROW(static_cast<void>(substitute_placeholders(
                         sql, {}, { .major = 3, .minor = 0, .patch = 1 })),
                     std::runtime_error)
            << sql;
    }
}

TEST(schema_test, schema_that_is_not_embedded_throws_before_the_database_is_used)
{
    ::testing::StrictMock<mock_database_t> database;
    EXPECT_THROW(create_schema(database,
                               { .major = 9, .minor = 9, .patch = 9 },
                               generate_trace_id()),
                 std::runtime_error);
}

TEST(trace_id_test, ids_are_unique)
{
    std::set<std::string> guids;
    for(std::uint32_t count = 0; count < 1000; ++count)
    {
        guids.insert(generate_trace_id().guid);
    }
    EXPECT_EQ(guids.size(), 1000U);
}

}  // namespace
