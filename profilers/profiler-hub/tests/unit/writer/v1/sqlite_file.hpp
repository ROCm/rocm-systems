// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <sqlite3.h>

#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace profiler_hub::writer::test
{

/** A row by column name. NULL is the text "NULL". */
using sql_row_t = std::map<std::string, std::string>;

/** Reads a finished trace file with plain SQLite, independent of writer and reader. */
class sqlite_file_t
{
public:
    explicit sqlite_file_t(const std::string& path)
    {
        sqlite3*  connection = nullptr;
        const int result =
            sqlite3_open_v2(path.c_str(), &connection, SQLITE_OPEN_READONLY, nullptr);
        m_connection.reset(connection);
        if(result != SQLITE_OK) fail();
    }

    [[nodiscard]] std::vector<sql_row_t> rows(const std::string& sql) const
    {
        sqlite3_stmt* raw = nullptr;
        if(sqlite3_prepare_v2(m_connection.get(), sql.c_str(), -1, &raw, nullptr) !=
           SQLITE_OK)
        {
            fail();
        }
        const std::unique_ptr<sqlite3_stmt, int (*)(sqlite3_stmt*)> statement{
            raw, &sqlite3_finalize
        };

        std::vector<sql_row_t> result;
        int                    step = SQLITE_ROW;
        while((step = sqlite3_step(raw)) == SQLITE_ROW)
        {
            auto& row = result.emplace_back();
            for(int column = 0; column < sqlite3_column_count(raw); ++column)
            {
                row.emplace(sqlite3_column_name(raw, column), text(raw, column));
            }
        }
        if(step != SQLITE_DONE) fail();
        return result;
    }

    /** The only row of a query. */
    [[nodiscard]] sql_row_t row(const std::string& sql) const
    {
        auto result = rows(sql);
        if(result.size() != 1)
        {
            throw std::runtime_error(std::to_string(result.size()) + " rows: " + sql);
        }
        return result.front();
    }

    /** The only value of a query. */
    [[nodiscard]] std::string value(const std::string& sql) const
    {
        return row(sql).begin()->second;
    }

private:
    [[nodiscard]] static std::string text(sqlite3_stmt* statement, int column)
    {
        if(sqlite3_column_type(statement, column) == SQLITE_NULL) return "NULL";
        const auto* data = sqlite3_column_text(statement, column);
        const auto  size = sqlite3_column_bytes(statement, column);
        return { reinterpret_cast<const char*>(data), static_cast<std::size_t>(size) };
    }

    [[noreturn]] void fail() const
    {
        throw std::runtime_error(sqlite3_errmsg(m_connection.get()));
    }

    std::unique_ptr<sqlite3, int (*)(sqlite3*)> m_connection{ nullptr, &sqlite3_close };
};

}  // namespace profiler_hub::writer::test
