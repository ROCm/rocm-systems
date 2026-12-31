// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "profiler-hub/cpp/version.hpp"

#include "writer/database/database.hpp"
#include "writer/storage/trace_id.hpp"

#include <string>
#include <string_view>

namespace profiler_hub::writer
{

/**
 * Fills in the {{...}} placeholders of an sdk schema or INSERT text.
 * Throws std::runtime_error for a placeholder it does not know.
 */
[[nodiscard]] std::string
substitute_placeholders(std::string_view  sql,
                        const trace_id_t& id,
                        const version_t&  schema_version);

/** Creates the embedded sdk schema `schema_version` in an empty database. */
void
create_schema(database_t&       database,
              const version_t&  schema_version,
              const trace_id_t& id);

}  // namespace profiler_hub::writer
