// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// What the statement structs of every API version share: the key types, the statement
// type of a backend, and the builder that prepares one INSERT statement. A statement
// struct of a table prepares only its own statements, so a version names the structs it
// uses and no version inherits from another.
#pragma once

#include "data_storage/backends/sqlite_backend.hpp"
#include "queries/insert/table_insert_query.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace profiler_hub::writers::statements
{

using integer_primary_key_t = size_t;
using integer_foreign_key_t = size_t;

/// A prepared INSERT statement of a backend, with the types of its parameters.
template <typename Backend, typename... Ts>
using statement_t = typename Backend::template prepared_insert_statement<Ts...>;

/// Prepares INSERT statements on one database. The uuid is part of every table name.
template <typename Backend>
class statement_builder
{
public:
    statement_builder(std::shared_ptr<Backend> backend, std::string uuid)
    : m_backend(std::move(backend))
    , m_uuid(std::move(uuid))
    {}

    /**
     * @brief Prepare `INSERT INTO <table>_<uuid> (columns) VALUES (?, ...)` into target.
     * The types of the statement name the type of each column, and the number of
     * columns must match them.
     */
    template <typename... Ts, size_t... N>
    void prepare(statement_t<Backend, Ts...>& target,
                 std::string_view             table,
                 const char (&... columns)[N]) const
    {
        static_assert(sizeof...(Ts) == sizeof...(N),
                      "The statement has a type for each column, and no more");

        queries::insert::table_insert_query query_builder;
        const auto                          query =
            query_builder.set_table_name(fmt::format("{}_{}", table, m_uuid))
                .set_columns(columns...)
                .set_values(((void) columns, '?')...)
                .get_query_string();

        target = m_backend->template create_write_statement_executor<Ts...>(query);
    }

private:
    std::shared_ptr<Backend> m_backend;
    std::string              m_uuid;
};

}  // namespace profiler_hub::writers::statements
