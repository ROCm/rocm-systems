// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>

namespace profiler_hub::writer
{

/** One value of a row. std::monostate is NULL. */
using value_t = std::variant<std::monostate, std::int64_t, double, std::string_view>;

/** Ids and sizes are stored as signed 64-bit integers, the only integer SQLite has. */
[[nodiscard]] inline value_t
to_value(std::size_t value) noexcept
{
    return static_cast<std::int64_t>(value);
}

[[nodiscard]] inline value_t
to_value(double value) noexcept
{
    return value;
}

[[nodiscard]] inline value_t
to_value(std::string_view value) noexcept
{
    return value;
}

[[nodiscard]] inline value_t
to_value(const std::optional<std::string_view>& value) noexcept
{
    if(!value) return {};
    // SQLite treats a null data pointer as SQL NULL even for a zero-length string.
    return value->empty() ? std::string_view{ "" } : *value;
}

template <typename T>
[[nodiscard]] value_t
to_value(const std::optional<T>& value) noexcept
{
    return value.has_value() ? to_value(*value) : value_t{};
}

/** Handle of a statement prepared by a database_t. */
enum class statement_id : std::uint32_t
{
};

/**
 * The database behind a storage. Tests replace it with a mock.
 *
 * Every method throws std::runtime_error on failure.
 */
class database_t
{
public:
    database_t()          = default;
    virtual ~database_t() = default;

    database_t(const database_t&)            = delete;
    database_t& operator=(const database_t&) = delete;
    database_t(database_t&&)                 = delete;
    database_t& operator=(database_t&&)      = delete;

    /** Runs one or more SQL statements that return nothing. */
    virtual void exec(const std::string& sql) = 0;

    [[nodiscard]] virtual statement_id prepare(const std::string& sql) = 0;

    /** Runs a prepared statement once. `values` has one entry per parameter. */
    virtual void run(statement_id statement, std::span<const value_t> values) = 0;

    /**
     * Writes a copy of the whole database to the new file `path`. An existing file is
     * never touched, and a failed copy leaves no file behind.
     */
    virtual void backup_to(const std::string& path) = 0;
};

}  // namespace profiler_hub::writer
