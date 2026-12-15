// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "profiler-hub/cpp/storage.hpp"

#include "data_storage/storage_impl.hpp"

#include <memory>
#include <string>

namespace profiler_hub
{

storage_t::storage_t(const std::string& database_path, const std::string& uuid)
: storage_t(database_path, uuid, api_version::v1)
{}

storage_t::storage_t(const std::string& database_path,
                     const std::string& uuid,
                     api_version        api)
: m_impl(std::make_unique<impl>(database_path, uuid, api))
{}

storage_t::~storage_t() { m_impl.reset(); }

profiler_hub::version_t
storage_t::get_storage_version() const
{
    return m_impl->get_storage_version();
}

profiler_hub::version_t
storage_t::get_writer_schema_version() const
{
    return m_impl->get_writer_schema_version();
}

profiler_hub::version_t
storage_t::get_trace_schema_version() const
{
    return m_impl->get_trace_schema_version();
}

}  // namespace profiler_hub
