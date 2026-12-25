// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/storage/build_storage.hpp"

#include "writer/storage/trace_id.hpp"
#include "writer/storage/versions.hpp"

#include "directory.hpp"

#include <fmt/format.h>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace profiler_hub::writer
{

std::unique_ptr<storage_t>
build_storage(const std::string&          path,
              api_version                 api,
              std::unique_ptr<database_t> database)
{
    const auto make_storage = find_make_storage(api);
    if(make_storage == nullptr)
    {
        throw std::runtime_error(fmt::format("Write API version {} is not supported",
                                             static_cast<std::int32_t>(api)));
    }

    if(path.empty()) throw std::runtime_error("The path of the trace file is empty");

    // SQLite gives names like ":memory:" and "file:..." a special meaning, but never to
    // an absolute path. It also keeps the target when the program changes its directory.
    const auto target = std::filesystem::absolute(path).string();
    if(std::filesystem::exists(target))
    {
        throw std::runtime_error(fmt::format("Trace file already exists: {}", target));
    }

    const auto directory = common::dirname(target);
    if(!common::makedir(directory))
    {
        throw std::runtime_error(
            fmt::format("Failed to create the trace directory: {}", directory));
    }

    return make_storage(target, std::move(database), generate_trace_id());
}

}  // namespace profiler_hub::writer
