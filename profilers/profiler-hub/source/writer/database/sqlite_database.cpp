// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/database/sqlite_database.hpp"

#include <fmt/format.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <variant>

namespace profiler_hub::writer
{

namespace
{

/** Binds one value to a statement parameter. Returns the SQLite result code. */
struct bind_value_t
{
    sqlite3_stmt* statement;
    std::int32_t  position;

    std::int32_t operator()(std::monostate /*null*/) const noexcept
    {
        return sqlite3_bind_null(statement, position);
    }

    std::int32_t operator()(std::int64_t value) const noexcept
    {
        return sqlite3_bind_int64(statement, position, value);
    }

    std::int32_t operator()(double value) const noexcept
    {
        return sqlite3_bind_double(statement, position, value);
    }

    // SQLITE_STATIC: the text outlives the statement run, so SQLite need not copy it.
    // SQLite binds a view without data as NULL. A NOT NULL column then refuses a text
    // field the client never set.
    std::int32_t operator()(std::string_view value) const noexcept
    {
        return sqlite3_bind_text64(
            statement, position, value.data(), value.size(), SQLITE_STATIC, SQLITE_UTF8);
    }
};

/** Makes a statement ready for its next run, whatever happened in this one. */
class reset_guard_t
{
public:
    explicit reset_guard_t(sqlite3_stmt* statement) noexcept
    : m_statement{ statement }
    {}

    ~reset_guard_t()
    {
        sqlite3_reset(m_statement);
        // The bound texts belong to the caller and are gone after the run.
        sqlite3_clear_bindings(m_statement);
    }

    reset_guard_t(const reset_guard_t&)            = delete;
    reset_guard_t& operator=(const reset_guard_t&) = delete;
    reset_guard_t(reset_guard_t&&)                 = delete;
    reset_guard_t& operator=(reset_guard_t&&)      = delete;

private:
    sqlite3_stmt* m_statement;
};

/** Creates a file that did not exist, and deletes it again unless it is kept. */
class new_file_t
{
public:
    explicit new_file_t(const std::string& path)
    : m_path{ path }
    {
        // "x": fail when the file exists. Checking first would leave a gap in which
        // another writer can create it.
        auto* file = std::fopen(path.c_str(), "wbx");
        if(file == nullptr)
        {
            const std::error_code reason{ errno, std::generic_category() };
            throw std::runtime_error(fmt::format(
                "Failed to create the trace file '{}': {}", path, reason.message()));
        }
        std::fclose(file);
    }

    ~new_file_t()
    {
        if(m_keep) return;
        std::error_code ignored;
        std::filesystem::remove(m_path, ignored);
    }

    new_file_t(const new_file_t&)            = delete;
    new_file_t& operator=(const new_file_t&) = delete;
    new_file_t(new_file_t&&)                 = delete;
    new_file_t& operator=(new_file_t&&)      = delete;

    void keep() noexcept { m_keep = true; }

private:
    std::filesystem::path m_path;
    bool                  m_keep = false;
};

}  // namespace

void
sqlite_database_t::close_connection_t::operator()(sqlite3* connection) const noexcept
{
    sqlite3_close(connection);
}

void
sqlite_database_t::finalize_statement_t::operator()(
    sqlite3_stmt* statement) const noexcept
{
    sqlite3_finalize(statement);
}

sqlite_database_t::sqlite_database_t()
{
#if defined(PH_USE_NOMUTEX_OPTIMIZATION)
    constexpr std::int32_t flags =
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX;
#else
    constexpr std::int32_t flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE;
#endif
    sqlite3*           connection = nullptr;
    const std::int32_t result = sqlite3_open_v2(":memory:", &connection, flags, nullptr);
    // SQLite hands out a connection even when opening fails; it carries the error.
    m_connection.reset(connection);
    if(result != SQLITE_OK) throw_last_error("open an in-memory database");

    exec("PRAGMA cache_size = -16384");  // ~16 MB page cache
    exec("PRAGMA temp_store = MEMORY");  // no temporary files on disk
}

void
sqlite_database_t::exec(const std::string& sql)
{
    if(sqlite3_exec(m_connection.get(), sql.c_str(), nullptr, nullptr, nullptr) !=
       SQLITE_OK)
    {
        throw_last_error("execute SQL");
    }
}

statement_id
sqlite_database_t::prepare(const std::string& sql)
{
    sqlite3_stmt* statement = nullptr;
    if(sqlite3_prepare_v2(m_connection.get(), sql.c_str(), -1, &statement, nullptr) !=
       SQLITE_OK)
    {
        throw_last_error(fmt::format("prepare '{}'", sql));
    }
    m_statements.emplace_back(statement);
    return static_cast<statement_id>(m_statements.size() - 1);
}

void
sqlite_database_t::run(statement_id statement, std::span<const value_t> values)
{
    auto*      handle   = m_statements.at(static_cast<std::size_t>(statement)).get();
    const auto expected = static_cast<std::size_t>(sqlite3_bind_parameter_count(handle));
    if(values.size() != expected)
    {
        throw std::runtime_error(fmt::format("Statement takes {} values, got {}: {}",
                                             expected,
                                             values.size(),
                                             sqlite3_sql(handle)));
    }

    const reset_guard_t reset{ handle };

    std::int32_t position = 0;
    for(const auto& value : values)
    {
        ++position;
        if(std::visit(bind_value_t{ .statement = handle, .position = position }, value) !=
           SQLITE_OK)
        {
            throw_last_error(fmt::format("bind value {}", position));
        }
    }

    if(sqlite3_step(handle) != SQLITE_DONE)
    {
        throw_last_error("run a statement");
    }
}

void
sqlite_database_t::backup_to(const std::string& path)
{
    // Declared before the connection, so the connection is closed before a delete.
    new_file_t file{ path };

    sqlite3*               raw_target  = nullptr;
    const std::int32_t     open_result = sqlite3_open(path.c_str(), &raw_target);
    const connection_ptr_t target{ raw_target };

    const auto fail = [&]() {
        throw std::runtime_error(fmt::format(
            "Failed to write the trace to '{}': {}", path, sqlite3_errmsg(target.get())));
    };

    if(open_result != SQLITE_OK) fail();

    auto* backup = sqlite3_backup_init(target.get(), "main", m_connection.get(), "main");
    if(backup == nullptr) fail();

    constexpr std::int32_t all_pages     = -1;
    const std::int32_t     step_result   = sqlite3_backup_step(backup, all_pages);
    const std::int32_t     finish_result = sqlite3_backup_finish(backup);
    if(step_result != SQLITE_DONE || finish_result != SQLITE_OK) fail();
    file.keep();
}

void
sqlite_database_t::throw_last_error(std::string_view action) const
{
    throw std::runtime_error(
        fmt::format("Failed to {}: {}", action, sqlite3_errmsg(m_connection.get())));
}

}  // namespace profiler_hub::writer
