// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "temp_path.hpp"
#include "v1/mock_database.hpp"
#include "v1/sqlite_file.hpp"

#include "writer/database/sqlite_database.hpp"
#include "writer/storage/schema.hpp"
#include "writer/storage/trace_id.hpp"

#include <profiler-hub/cpp/writer/writer.hpp>

#include <gtest/gtest.h>
#include <sqlite3.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

// Version-independent writer storage helpers (schema substitution, trace IDs, and
// SQLite database internals).

namespace
{

using profiler_hub::writer::create_schema;
using profiler_hub::writer::generate_trace_id;
using profiler_hub::writer::sqlite_database_t;
using profiler_hub::writer::substitute_placeholders;
using profiler_hub::writer::trace_id_t;
using profiler_hub::writer::value_t;
using profiler_hub::writer::test::mock_database_t;
using profiler_hub::writer::test::sqlite_file_t;

class sqlite_database_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        m_path = profiler_hub::writer::test::temp_trace_path();
        std::filesystem::remove(m_path);
    }

    void TearDown() override { std::filesystem::remove(m_path); }

    std::string       m_path;
    sqlite_database_t m_database;
};

TEST_F(sqlite_database_test, invalid_sql_throws)
{
    EXPECT_THROW(m_database.exec("NOT SQL"), std::runtime_error);
    EXPECT_THROW(static_cast<void>(m_database.prepare("INSERT INTO missing VALUES (?)")),
                 std::runtime_error);
}

TEST_F(sqlite_database_test, values_of_every_type_are_stored)
{
    m_database.exec("CREATE TABLE t (a, b, c, d, e, f)");
    const auto insert = m_database.prepare("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?)");
    m_database.run(insert,
                   std::array<value_t, 6>{ value_t{},
                                           std::int64_t{ -5 },
                                           1.5,
                                           std::string_view{ "text" },
                                           std::string_view{ "" },
                                           std::string_view{} });
    m_database.backup_to(m_path);

    const auto row = sqlite_file_t{ m_path }.row(
        "SELECT typeof(a) a, b, typeof(b) tb, c, typeof(c) tc, d, typeof(e) te, "
        "length(e) le, typeof(f) f FROM t");
    EXPECT_EQ(row.at("a"), "null");
    EXPECT_EQ(row.at("b"), "-5");
    EXPECT_EQ(row.at("tb"), "integer");
    EXPECT_EQ(row.at("c"), "1.5");
    EXPECT_EQ(row.at("tc"), "real");
    EXPECT_EQ(row.at("d"), "text");
    EXPECT_EQ(row.at("te"), "text");
    EXPECT_EQ(row.at("le"), "0");
    EXPECT_EQ(row.at("f"), "null");  // a view without data was never set
}

TEST_F(sqlite_database_test, wrong_number_of_values_throws)
{
    m_database.exec("CREATE TABLE t (a, b)");
    const auto insert = m_database.prepare("INSERT INTO t VALUES (?, ?)");
    EXPECT_THROW(m_database.run(insert, std::array<value_t, 1>{}), std::runtime_error);
    EXPECT_THROW(m_database.run(insert, std::array<value_t, 3>{}), std::runtime_error);
}

TEST_F(sqlite_database_test, statement_works_again_after_a_refused_row)
{
    m_database.exec("CREATE TABLE t (a INTEGER PRIMARY KEY, b TEXT NOT NULL)");
    const auto insert = m_database.prepare("INSERT INTO t VALUES (?, ?)");
    const auto add    = [&](std::int64_t id, value_t text) {
        m_database.run(insert, std::array<value_t, 2>{ id, text });
    };
    add(1, std::string_view{ "one" });
    EXPECT_THROW(add(1, std::string_view{ "again" }), std::runtime_error);
    EXPECT_THROW(add(2, value_t{}), std::runtime_error);
    add(2, std::string_view{ "two" });

    m_database.backup_to(m_path);
    EXPECT_EQ(sqlite_file_t{ m_path }.value(
                  "SELECT group_concat(b) FROM (SELECT b FROM t ORDER BY a)"),
              "one,two");
}

TEST_F(sqlite_database_test, failed_backup_removes_its_file_and_can_be_repeated)
{
    // SQLite refuses to back up a database in the middle of a write.
    m_database.exec("CREATE TABLE t (a); BEGIN; INSERT INTO t VALUES (1)");
    EXPECT_THROW(m_database.backup_to(m_path), std::runtime_error);
    EXPECT_FALSE(std::filesystem::exists(m_path));

    m_database.exec("COMMIT");
    m_database.backup_to(m_path);
    EXPECT_EQ(sqlite_file_t{ m_path }.value("SELECT a FROM t"), "1");
}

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

TEST(writer_v1_sqlite_integration_test,
     process_command_distinguishes_missing_and_empty_text)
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

TEST(writer_v1_sqlite_integration_test, flush_preserves_an_intervening_file_and_can_retry)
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
