// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "temp_path.hpp"
#include "v1/mock_database.hpp"

#include "writer/storage/schema.hpp"
#include "writer/storage/trace_id.hpp"

#include <profiler-hub/cpp/writer/writer.hpp>

#include <gtest/gtest.h>
#include <sqlite3.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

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

TEST(writer_v1_sqlite_test, process_command_distinguishes_missing_and_empty_text)
{
    const auto             path = profiler_hub::writer::test::temp_trace_path();
    profiler_hub::writer_t writer{ path };
    writer.register_node_info({ .node_id = 1, .hash = 1, .machine_id = "m" });
    writer.register_process_info({ .pid = 1, .node_id = 1 });
    writer.register_process_info(
        { .pid = 2, .command = std::string_view{}, .node_id = 1 });
    writer.register_process_info({ .pid = 3, .command = "", .node_id = 1 });
    writer.flush_in_memory_data_to_disk();

    sqlite3*   db     = nullptr;
    const auto opened = sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr);
    EXPECT_EQ(opened, SQLITE_OK);
    if(opened == SQLITE_OK)
    {
        const auto query = R"sql(
            SELECT count(*) FROM rocpd_info_process
            WHERE (pid = 1 AND command IS NULL)
               OR (pid IN (2, 3) AND typeof(command) = 'text' AND length(command) = 0)
        )sql";
        const auto check = [](void*, int, char** values, char**) {
            EXPECT_STREQ(values[0], "3");
            return 0;
        };
        EXPECT_EQ(sqlite3_exec(db, query, check, nullptr, nullptr), SQLITE_OK)
            << sqlite3_errmsg(db);
    }
    sqlite3_close(db);
    std::filesystem::remove(path);
}

TEST(writer_v1_sqlite_test, flush_preserves_an_intervening_file_and_can_retry)
{
    const auto             path = profiler_hub::writer::test::temp_trace_path();
    profiler_hub::writer_t writer{ path };
    writer.register_string("retained");
    const std::string sentinel{ "existing contents" };
    std::ofstream{ path } << sentinel;

    EXPECT_THROW(writer.flush_in_memory_data_to_disk(), std::runtime_error);
    std::ifstream existing{ path };
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>{ existing }, {}), sentinel);
    existing.close();
    ASSERT_TRUE(std::filesystem::remove(path));
    writer.flush_in_memory_data_to_disk();

    sqlite3* db = nullptr;
    ASSERT_EQ(sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr),
              SQLITE_OK);
    const auto check = [](void*, int, char** values, char**) {
        EXPECT_STREQ(values[0], "1");
        return 0;
    };
    EXPECT_EQ(sqlite3_exec(db,
                           "SELECT count(*) FROM rocpd_string WHERE string = 'retained'",
                           check,
                           nullptr,
                           nullptr),
              SQLITE_OK)
        << sqlite3_errmsg(db);
    sqlite3_close(db);
    std::filesystem::remove(path);
}

}  // namespace
