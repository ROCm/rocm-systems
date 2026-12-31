// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/database/database.hpp"

#include <sqlite3.h>

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace profiler_hub::writer
{

/** An in-memory SQLite database. */
class sqlite_database_t final : public database_t
{
public:
    sqlite_database_t();

    void                       exec(const std::string& sql) override;
    [[nodiscard]] statement_id prepare(const std::string& sql) override;
    void run(statement_id statement, std::span<const value_t> values) override;
    void backup_to(const std::string& path) override;

private:
    struct close_connection_t
    {
        void operator()(sqlite3* connection) const noexcept;
    };
    struct finalize_statement_t
    {
        void operator()(sqlite3_stmt* statement) const noexcept;
    };
    using connection_ptr_t = std::unique_ptr<sqlite3, close_connection_t>;
    using statement_ptr_t  = std::unique_ptr<sqlite3_stmt, finalize_statement_t>;

    [[noreturn]] void throw_last_error(std::string_view action) const;

    // The statements belong to the connection, so they are declared after it and go
    // first.
    connection_ptr_t             m_connection;
    std::vector<statement_ptr_t> m_statements;
};

}  // namespace profiler_hub::writer
