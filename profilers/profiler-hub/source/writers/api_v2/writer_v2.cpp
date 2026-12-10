// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Writer of API version 2. It forwards to the version writers of API v2. The writer is
// written for region_data, pmc_info and pmc_event_data. The writers of the other changed
// structs are not written yet and throw std::logic_error.

#include "profiler-hub/cpp/writer/writer_v2.hpp"
#include "writers/api_v2/version_writers.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace profiler_hub
{

namespace
{

std::unique_ptr<writers::v2::version_writers>
make_version_writers(std::unique_ptr<storage_t> storage)
{
    if(!storage)
    {
        throw std::invalid_argument("Provided pointer to a non-existing storage!");
    }
    const auto schema   = storage->get_writer_schema_version();
    const auto expected = schema_version_of(api_version::v2);
    if(schema != expected)
    {
        throw std::invalid_argument("writer_t<api_version::v2> writes schema " +
                                    expected.to_string() + ", got schema " +
                                    schema.to_string());
    }
    return std::make_unique<writers::v2::version_writers>(std::move(storage));
}

}  // namespace

writer_t<api_version::v2>::writer_t(const std::string& database_path,
                                    const std::string& uuid,
                                    api_tag<api_version::v2>)
: writer_base(
      make_version_writers(std::make_unique<storage_t>(database_path,
                                              uuid,
                                              api_version::v2)))
{}

writer_t<api_version::v2>::writer_t(std::unique_ptr<storage_t> storage,
                                    api_tag<api_version::v2>)
: writer_base(make_version_writers(std::move(storage)))
{}

writer_t<api_version::v2>::~writer_t() = default;

writers::v2::version_writers&
writer_t<api_version::v2>::writers()
{
    return static_cast<writers::v2::version_writers&>(*m_writers);
}

void
writer_t<api_version::v2>::insert_region_data(
    const region_data_t&       region_data,
    const trace_environment_t& trace_environment)
{
    writers().region.insert(region_data, trace_environment);
}

void
writer_t<api_version::v2>::register_pmc_info(const pmc_info_t& pmc_info)
{
    writers().pmc_info.register_pmc_info(pmc_info);
}

void
writer_t<api_version::v2>::insert_pmc_event_data(
    const pmc_event_data_t&     pmc_event_data,
    const pmc_info_unique_id_t& pmc_unique_id)
{
    writers().pmc_event.insert(pmc_event_data, pmc_unique_id);
}

void
writer_t<api_version::v2>::insert_kernel_dispatch_data(const kernel_dispatch_data_t&,
                                                       const trace_environment_t&)
{
    throw std::logic_error("API v2 kernel dispatch data is not written yet");
}

void
writer_t<api_version::v2>::insert_memory_copy_data(const memory_copy_data_t&,
                                                   const trace_environment_t&)
{
    throw std::logic_error("API v2 memory copy data is not written yet");
}

}  // namespace profiler_hub
