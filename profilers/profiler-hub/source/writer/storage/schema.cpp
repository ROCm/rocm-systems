// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/storage/schema.hpp"

#include "data_storage/backends/embedded_schema.hpp"

#include "debug.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <exception>
#include <stdexcept>
#include <utility>

namespace profiler_hub::writer
{

std::string
substitute_placeholders(std::string_view  sql,
                        const trace_id_t& id,
                        const version_t&  schema_version)
{
    constexpr std::string_view opening = "{{";
    constexpr std::string_view closing = "}}";

    const std::array<std::pair<std::string_view, std::string>, 7> replacements{ {
        { "uuid", id.table_suffix },
        { "guid", id.guid },
        { "view_upid", "" },
        { "schema_version", schema_version.to_string() },
        { "schema_version_major", std::to_string(schema_version.major) },
        { "schema_version_minor", std::to_string(schema_version.minor) },
        { "schema_version_patch", std::to_string(schema_version.patch) },
    } };

    std::string result;
    result.reserve(sql.size());
    while(true)
    {
        const auto begin = sql.find(opening);
        result.append(sql.substr(0, begin));
        if(begin == std::string_view::npos) return result;

        sql.remove_prefix(begin + opening.size());
        const auto end   = sql.find(closing);
        const auto name  = sql.substr(0, end);
        const auto match = std::find_if(
            replacements.begin(), replacements.end(), [&](const auto& replacement) {
                return replacement.first == name;
            });
        if(end == std::string_view::npos || match == replacements.end())
        {
            throw std::runtime_error(fmt::format("Unknown placeholder in SQL: {}", name));
        }
        result.append(match->second);
        sql.remove_prefix(end + closing.size());
    }
}

void
create_schema(database_t& database, const version_t& schema_version, const trace_id_t& id)
{
    const auto* schema =
        rocpd::data_storage::schema::find_embedded_schema(schema_version.to_string());
    if(schema == nullptr)
    {
        throw std::runtime_error(
            fmt::format("rocpd schema {} is not embedded", schema_version.to_string()));
    }

    database.exec("BEGIN");
    try
    {
        // Later parts refer to earlier ones.
        for(const char* part : { schema->tables,
                                 schema->indexes,
                                 schema->views,
                                 schema->data_views,
                                 schema->summary_views,
                                 schema->metadata })
        {
            if(part == nullptr)
            {
                throw std::runtime_error(fmt::format("rocpd schema {} is incomplete",
                                                     schema_version.to_string()));
            }
            database.exec(substitute_placeholders(part, id, schema_version));
        }
        database.exec("COMMIT");
    } catch(...)
    {
        try
        {
            database.exec("ROLLBACK");
        } catch([[maybe_unused]] const std::exception& error)
        {
            LOG_ERROR("Failed to roll back the schema: {}", error.what());
        }
        throw;
    }
}

}  // namespace profiler_hub::writer
