// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

namespace profiler_hub::writer
{

/** The uuid of one trace in the two spellings rocprofiler-sdk uses. */
struct trace_id_t
{
    std::string guid;  ///< Dashed form, stored in the rows
    std::string
        table_suffix;  ///< Ends every table name: "_" and the uuid with underscores
};

/** Generates a random uuid version 7, so ids of later traces sort after earlier ones. */
[[nodiscard]] trace_id_t
generate_trace_id();

}  // namespace profiler_hub::writer
