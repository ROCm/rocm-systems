// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Helpers of the examples. A user of the writer does not need them: they open the file
// that the writer made with plain SQLite, to show what the example wrote.
#pragma once

#include <gtest/gtest.h>
#include <sqlite3.h>

#include <filesystem>
#include <string>

namespace users
{

// The table of the file with the short name `name`: rocpd_<name>_<uuid>.
inline std::string
table(const std::string& name, const std::string& uuid)
{
    return "rocpd_" + name + "_" + uuid;
}

// The first column of the first row of `sql`, as text. "<no row>" when there is none.
inline std::string
scalar(const std::string& path, const std::string& sql)
{
    sqlite3* db = nullptr;
    if(sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK)
    {
        sqlite3_close(db);
        return "<cannot open " + path + ">";
    }
    sqlite3_stmt* statement = nullptr;
    std::string   value     = "<cannot prepare: " + sql + ">";
    if(sqlite3_prepare_v2(db, sql.c_str(), -1, &statement, nullptr) == SQLITE_OK)
    {
        value = "<no row>";
        if(sqlite3_step(statement) == SQLITE_ROW)
        {
            const auto* text = sqlite3_column_text(statement, 0);
            value            = text ? reinterpret_cast<const char*>(text) : "NULL";
        }
    }
    sqlite3_finalize(statement);
    sqlite3_close(db);
    return value;
}

// The number of rows of the table `name` of the file.
inline std::string
rows(const std::string& path, const std::string& uuid, const std::string& name)
{
    return scalar(path, "SELECT COUNT(*) FROM " + table(name, uuid));
}

// The schema version that the file says it has.
inline std::string
schema_of(const std::string& path, const std::string& uuid)
{
    return scalar(path,
                  "SELECT value FROM " + table("metadata", uuid) +
                      " WHERE tag = 'schema_version'");
}

// A path in the temporary directory for the trace of one test. The file does not exist.
class trace_file_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        m_path           = (std::filesystem::temp_directory_path() /
                  (std::string{ "users_" } + info->test_suite_name() + "_" +
                   info->name() + ".db"))
                     .string();
        std::filesystem::remove(m_path);
    }

    void TearDown() override
    {
        std::filesystem::remove(m_path);
        std::filesystem::remove(m_path + ".second");
    }

    // The path of the trace.
    [[nodiscard]] const std::string& path() const { return m_path; }

    // The path of a second trace, for the examples that write two.
    [[nodiscard]] std::string second_path() const { return m_path + ".second"; }

private:
    std::string m_path;
};

}  // namespace users
