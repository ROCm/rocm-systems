// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <profiler-hub/cpp/writer/storage_factory.hpp>

#include "writer/database/sqlite_database.hpp"
#include "writer/interfaces/storage.hpp"
#include "writer/storage/build_storage.hpp"

#include <memory>
#include <string>

namespace profiler_hub::writer
{

namespace
{

class sqlite_storage_factory_t final : public storage_factory_t
{
public:
    [[nodiscard]] std::unique_ptr<storage_t> make(const std::string& path,
                                                  api_version        api) override
    {
        return build_storage(path, api, std::make_unique<sqlite_database_t>());
    }
};

}  // namespace

storage_factory_t::~storage_factory_t() = default;

storage_factory_t&
default_storage_factory() noexcept
{
    static sqlite_storage_factory_t factory;
    return factory;
}

}  // namespace profiler_hub::writer
