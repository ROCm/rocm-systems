// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Writer of API version 2 (RocPD schema 3.1.1). Include this header and write
//
//   using namespace profiler_hub;
//   auto storage = std::make_unique<storage_t>("trace.db", uuid, api_version::v2);
//   writer_t<api_version::v2> writer{ std::move(storage) };
//   writer.insert_region_data(api::v2::region_data_t{ ... }, env);
//
// The struct names are the structs of API v2 (api_v2.hpp), and the writer takes nothing
// else.
//
// Not all operations are written yet. region_data, pmc_info and pmc_event_data are the
// first ones, to show the design. kernel_dispatch_data and memory_copy_data are declared
// and throw std::logic_error until they are written.
#pragma once

#include <profiler-hub/cpp/writer/api_v2.hpp>
#include <profiler-hub/cpp/storage.hpp>
#include <profiler-hub/cpp/version.hpp>
#include <profiler-hub/cpp/writer/writer_base.hpp>

#include <memory>
#include <string>

namespace profiler_hub
{

namespace writers::v2
{
class version_writers;  // version writers of API v2, defined in source/
}

template <>
class writer_t<api_version::v2> : public writer_base
{
public:
    /// The structs this writer accepts, for example
    /// `decltype(writer)::kernel_dispatch_data_t`.
    using trace_environment_t    = api::v2::trace_environment_t;
    using region_data_t          = api::v2::region_data_t;
    using pmc_info_t             = api::v2::pmc_info_t;
    using pmc_info_unique_id_t   = api::v2::pmc_info_unique_id_t;
    using pmc_event_data_t       = api::v2::pmc_event_data_t;
    using kernel_dispatch_data_t = api::v2::kernel_dispatch_data_t;
    using memory_copy_data_t     = api::v2::memory_copy_data_t;

    /**
     * @brief Create a writer on a storage. A storage pointer gives the writer of API v2.
     * @throws std::invalid_argument when the storage is null or was not created for API v2
     */
    explicit writer_t(std::unique_ptr<storage_t> storage);

    ~writer_t();

    /// @brief Insert region data into rocpd and create the sample that references the
    /// track. The event of the region can have a parent_event_id.
    /// @throws std::runtime_error when the parent was not inserted first
    void insert_region_data(const region_data_t&       region_data,
                            const trace_environment_t& trace_environment);

    /// @brief Insert pmc info into rocpd. The location of the counter is in its
    /// unique_id.
    void register_pmc_info(const pmc_info_t& pmc_info);

    /// @brief Insert pmc event data into rocpd. A counter with a location gives an SPM
    /// event, which needs event data.
    void insert_pmc_event_data(const pmc_event_data_t&     pmc_event_data,
                               const pmc_info_unique_id_t& pmc_unique_id);

    /// @brief Insert kernel dispatch data into rocpd
    void insert_kernel_dispatch_data(const kernel_dispatch_data_t& kernel_dispatch_data,
                                     const trace_environment_t&    trace_environment);

    /// @brief Insert memory copy data into rocpd
    void insert_memory_copy_data(const memory_copy_data_t&  memory_copy_data,
                                 const trace_environment_t& trace_environment);

/*  
    // A struct that is not of API v2 (for example api::v1::region_data_t) matches these
    // and is a compile error. The error names the struct in `T`.
    template <typename T>
    void insert_region_data(const T&, const trace_environment_t&) = delete;
    template <typename T>
    void register_pmc_info(const T&) = delete;
    template <typename T>
    void insert_pmc_event_data(const T&, const pmc_info_unique_id_t&) = delete;
    template <typename T>
    void insert_kernel_dispatch_data(const T&, const trace_environment_t&) = delete;
    template <typename T>
    void insert_memory_copy_data(const T&, const trace_environment_t&) = delete;
*/
private:
    // m_writers as the version writers of API v2
    writers::v2::version_writers& writers();
};

}  // namespace profiler_hub
