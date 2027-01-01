// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/api_version.hpp>

#include "writer/database/database.hpp"
#include "writer/interfaces/storage.hpp"
#include "writer/storage/trace_id.hpp"

#include <memory>
#include <string>

namespace profiler_hub::writer
{

using make_storage_t =
    std::unique_ptr<storage_t> (*)(std::string                 path,
                                   std::unique_ptr<database_t> database,
                                   const trace_id_t&           id);

/**
 * The function that builds the storage of an API version, or nullptr when this library
 * does not have that version. is_writer_api_supported() answers from the same table.
 */
[[nodiscard]] make_storage_t
find_make_storage(api_version api) noexcept;

}  // namespace profiler_hub::writer
