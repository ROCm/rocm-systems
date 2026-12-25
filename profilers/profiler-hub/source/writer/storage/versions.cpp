// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/storage/versions.hpp"

#include "writer/storage/v1/storage.hpp"

#include <cstdint>

namespace profiler_hub::writer
{

namespace
{

struct version_entry_t
{
    api_version    api;
    make_storage_t make_storage;
};

constexpr version_entry_t version_table[] = {
    { .api = api_version::v1, .make_storage = &v1::make_storage },
};

}  // namespace

make_storage_t
find_make_storage(api_version api) noexcept
{
    for(const auto& entry : version_table)
    {
        if(entry.api == api) return entry.make_storage;
    }
    return nullptr;
}

}  // namespace profiler_hub::writer

namespace profiler_hub
{

bool
is_writer_api_supported(std::int32_t version) noexcept
{
    return writer::find_make_storage(static_cast<writer::api_version>(version)) !=
           nullptr;
}

}  // namespace profiler_hub
