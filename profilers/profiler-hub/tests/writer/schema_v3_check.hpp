// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// What the tests of schema 3.0.0 and later share (API v1 and API v2): reading a file with
// plain SQLite and comparing it with a list of expected rows. The input structs and the
// expected rows are in each test file. The tables and columns of a schema come from the
// SQL that the library embeds for that schema, so a column of a schema without an
// expected value fails the test of that schema.
#pragma once

#include "backends/embedded_schema.hpp"

#include <gtest/gtest.h>
#include <sqlite3.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace schema_v3_test
{

// The uuid is part of every table name, so it has no hyphen.
inline constexpr const char* k_uuid = "schemauuid";

// How the value of a column is compared.
struct value_t
{
    enum class kind_t
    {
        literal,    // quote(column) is `text`
        string_id,  // quote(string of the rocpd_string row the column refers to)
        non_null    // any value
    };

    kind_t      kind;
    std::string text;
};

inline value_t
num(long long number)
{
    return { value_t::kind_t::literal, std::to_string(number) };
}

inline value_t
real(const char* number)
{
    return { value_t::kind_t::literal, number };
}

inline value_t
null()
{
    return { value_t::kind_t::literal, "NULL" };
}

inline value_t
text(const std::string& value)
{
    return { value_t::kind_t::literal, "'" + value + "'" };
}

inline value_t
str(const std::string& value)
{
    return { value_t::kind_t::string_id, "'" + value + "'" };
}

inline value_t
set()
{
    return { value_t::kind_t::non_null, {} };
}

// One row of one table: the columns the row is picked by `where` and their values.
struct row_t
{
    std::string                                  table;  // rocpd_<table>_<uuid>
    std::string                                  where;
    std::vector<std::pair<std::string, value_t>> columns;
};

// Plain SQLite over a file or a memory database. It is how the tests read the file the
// writer made, with no help from the library.
class database_t
{
public:
    explicit database_t(const std::string& path)
    {
        const int rc = sqlite3_open_v2(
            path.c_str(), &m_db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr);
        if(rc != SQLITE_OK) throw std::runtime_error("cannot open " + path);
    }

    database_t(const database_t&)            = delete;
    database_t& operator=(const database_t&) = delete;

    ~database_t() { sqlite3_close(m_db); }

    // The first column of every row of `sql`, as text.
    [[nodiscard]] std::vector<std::string> column(const std::string& sql) const
    {
        sqlite3_stmt* stmt = nullptr;
        if(sqlite3_prepare_v2(m_db, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
        {
            ADD_FAILURE() << "cannot prepare: " << sql << ": " << sqlite3_errmsg(m_db);
            return {};
        }
        std::vector<std::string> values;
        while(sqlite3_step(stmt) == SQLITE_ROW)
        {
            const auto* value = sqlite3_column_text(stmt, 0);
            values.emplace_back(value ? reinterpret_cast<const char*>(value) : "NULL");
        }
        sqlite3_finalize(stmt);
        return values;
    }

    // The first column of the single row of `sql`. "<no row>" when there is none.
    [[nodiscard]] std::string scalar(const std::string& sql) const
    {
        const auto values = column(sql);
        return values.empty() ? "<no row>" : values.front();
    }

protected:
    sqlite3* m_db = nullptr;
};

inline std::string
replace_all(std::string text, const std::string& from, const std::string& to)
{
    for(auto at = text.find(from); at != std::string::npos; at = text.find(from, at))
    {
        text.replace(at, from.size(), to);
        at += to.size();
    }
    return text;
}

// Table name in the file: rocpd_<short name>_<uuid>.
inline std::string
table_name(const std::string& short_name)
{
    return "rocpd_" + short_name + "_" + k_uuid;
}

// The tables of schema `version` and their columns, keyed by the short table name.
inline std::map<std::string, std::vector<std::string>>
columns_of_schema(const char* version)
{
    const auto* schema = rocpd::data_storage::schema::find_embedded_schema(version);
    if(schema == nullptr) throw std::runtime_error("schema is not embedded");

    // The schema SQL has {{uuid}} in table names and {{guid}} in a default.
    auto sql = replace_all(schema->tables, "{{uuid}}", std::string{ "_" } + k_uuid);
    sql      = replace_all(sql, "{{guid}}", k_uuid);

    sqlite3* memory = nullptr;
    EXPECT_EQ(sqlite3_open(":memory:", &memory), SQLITE_OK);
    EXPECT_EQ(sqlite3_exec(memory, sql.c_str(), nullptr, nullptr, nullptr), SQLITE_OK);

    std::map<std::string, std::vector<std::string>> tables;
    sqlite3_stmt*                                   names = nullptr;
    EXPECT_EQ(sqlite3_prepare_v2(memory,
                                 "SELECT name FROM sqlite_master WHERE type = 'table' "
                                 "AND name NOT LIKE 'sqlite_%'",
                                 -1,
                                 &names,
                                 nullptr),
              SQLITE_OK);
    const std::string prefix = "rocpd_";
    const std::string suffix = std::string{ "_" } + k_uuid;
    while(sqlite3_step(names) == SQLITE_ROW)
    {
        const std::string full =
            reinterpret_cast<const char*>(sqlite3_column_text(names, 0));
        const auto name =
            full.substr(prefix.size(), full.size() - prefix.size() - suffix.size());

        sqlite3_stmt* info = nullptr;
        EXPECT_EQ(sqlite3_prepare_v2(memory,
                                     ("PRAGMA table_info('" + full + "')").c_str(),
                                     -1,
                                     &info,
                                     nullptr),
                  SQLITE_OK);
        while(sqlite3_step(info) == SQLITE_ROW)
        {
            tables[name].emplace_back(
                reinterpret_cast<const char*>(sqlite3_column_text(info, 1)));
        }
        sqlite3_finalize(info);
    }
    sqlite3_finalize(names);
    sqlite3_close(memory);
    return tables;
}

// The SQL that gives the value of `column` of the row picked by `row`, in the same form
// as expected: quote() text for a literal, or the string text for a string id.
inline std::string
actual_sql(const row_t& row, const std::string& column, const value_t& expected)
{
    const auto table = table_name(row.table);
    switch(expected.kind)
    {
        case value_t::kind_t::literal:
            return "SELECT quote(" + column + ") FROM " + table + " WHERE " + row.where;
        case value_t::kind_t::string_id:
            return "SELECT quote((SELECT string FROM " + table_name("string") +
                   " WHERE id = " + table + "." + column + ")) FROM " + table +
                   " WHERE " + row.where;
        case value_t::kind_t::non_null:
            return "SELECT " + column + " IS NOT NULL FROM " + table + " WHERE " +
                   row.where;
    }
    return {};
}

// Every table of schema `version` is in the file.
inline void
expect_tables_in_file(const database_t& db, const char* version)
{
    const auto schema = columns_of_schema(version);
    ASSERT_FALSE(schema.empty());
    for(const auto& [name, columns] : schema)
    {
        EXPECT_EQ(db.scalar("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' "
                            "AND name = '" +
                            table_name(name) + "'"),
                  "1")
            << "table " << name << " of schema " << version << " is not in the file";
    }
}

// Every column of every table of schema `version` has the value that was written.
//  - a table or column of the schema without an expected value fails
//  - each expected row exists once, and each of its columns holds the written value
//  - every id column refers to a row that exists
// `not_written` names the tables that the writer does not fill yet. They need no
// expected value, and the file has no row in them.
inline void
expect_every_value_stored(const database_t&            db,
                          const char*                  version,
                          const std::vector<row_t>&    rows,
                          const std::set<std::string>& not_written = {})
{
    const auto schema = columns_of_schema(version);
    ASSERT_FALSE(schema.empty());

    std::map<std::string, std::set<std::string>> covered;

    for(const auto& row : rows)
    {
        const auto table = schema.find(row.table);
        ASSERT_TRUE(table != schema.end())
            << "table " << row.table << " is not in schema " << version;

        SCOPED_TRACE(row.table + " WHERE " + row.where);
        ASSERT_EQ(db.scalar("SELECT COUNT(*) FROM " + table_name(row.table) + " WHERE " +
                            row.where),
                  "1")
            << "the row is not in the file once";

        for(const auto& [column, expected] : row.columns)
        {
            const bool in_schema =
                std::find(table->second.begin(), table->second.end(), column) !=
                table->second.end();
            EXPECT_TRUE(in_schema) << "column " << column << " of table " << row.table
                                   << " is not in schema " << version;
            if(!in_schema) continue;

            covered[row.table].insert(column);
            SCOPED_TRACE(column);
            const auto actual = db.scalar(actual_sql(row, column, expected));
            EXPECT_EQ(actual,
                      expected.kind == value_t::kind_t::non_null ? "1" : expected.text);
        }
    }

    for(const auto& [name, columns] : schema)
    {
        if(not_written.count(name) == 1)
        {
            EXPECT_EQ(db.scalar("SELECT COUNT(*) FROM " + table_name(name)), "0")
                << "table " << name << " is not written, and it has rows";
            continue;
        }
        for(const auto& column : columns)
        {
            EXPECT_TRUE(covered[name].count(column) == 1)
                << "column " << column << " of table " << name << " in schema " << version
                << " has no value in the file";
        }
    }

    // Every id column refers to a row that exists.
    EXPECT_TRUE(db.column("PRAGMA foreign_key_check").empty());
}

// The base of the fixture of every schema. It owns the file. The fixture of a schema
// writes the file through API v1 or API v2 with its own input, then calls open_file().
class rocpd_schema_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        m_path           = (std::filesystem::temp_directory_path() /
                  (std::string{ "rocpd_schema_" } + info->test_suite_name() + "_" +
                   info->name() + ".db"))
                     .string();
        std::filesystem::remove(m_path);
    }

    void TearDown() override
    {
        m_db.reset();
        std::filesystem::remove(m_path);
    }

    void open_file() { m_db = std::make_unique<database_t>(m_path); }

    [[nodiscard]] const database_t& db() const { return *m_db; }

    // The number of rows of the table with the short name `short_name`.
    [[nodiscard]] std::string count_rows(const std::string& short_name) const
    {
        return db().scalar("SELECT COUNT(*) FROM " + table_name(short_name));
    }

    std::string                 m_path;
    std::unique_ptr<database_t> m_db;
};

}  // namespace schema_v3_test
