// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/api_version.hpp>

#include "writer/database/database.hpp"
#include "writer/interfaces/storage.hpp"

#include <memory>
#include <string>

namespace profiler_hub::writer
{

/**
 * Builds the storage of one API version on a given database. Both the default factory and
 * the factory of the tests go through here.
 *
 * Throws std::runtime_error when `path` is empty, already exists or its directory cannot
 * be created, before anything is done to the database. A relative `path` is resolved
 * here, so the storage always gets an absolute one.
 */
[[nodiscard]] std::unique_ptr<storage_t>
build_storage(const std::string&          path,
              api_version                 api,
              std::unique_ptr<database_t> database);

}  // namespace profiler_hub::writer
