// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Writer of API version 1 (RocPD schema 3.0.4). Include this
// header and write
//
//   using namespace profiler_hub;
//   writer_t writer{ "trace.db", uuid, api_v1 };   // writer_t<api_version::v1>
//   writer.insert_region_data(api::v1::region_data_t{ ... }, env);
//
// The struct names are the structs of API v1 (api_v1.hpp), and the writer takes
// nothing else: a struct that API v1 does not have is a compile error.
#pragma once

#include <profiler-hub/cpp/writer/api_v1.hpp>
#include <profiler-hub/cpp/storage.hpp>
#include <profiler-hub/cpp/version.hpp>
#include <profiler-hub/cpp/writer/writer_base.hpp>

#include <memory>
#include <string>

namespace profiler_hub
{

namespace writers::v1
{
class version_writers;  // version writers of API v1, defined in source/
}

template <>
class writer_t<api_version::v1> : public writer_base
{
public:
    /// The structs this writer accepts, for example
    /// `decltype(writer)::kernel_dispatch_data_t`.
    using trace_environment_t    = api::v1::trace_environment_t;
    using region_data_t          = api::v1::region_data_t;
    using kernel_dispatch_data_t = api::v1::kernel_dispatch_data_t;
    using memory_copy_data_t     = api::v1::memory_copy_data_t;
    using memory_alloc_data_t    = api::v1::memory_alloc_data_t;
    using pmc_info_t             = api::v1::pmc_info_t;
    using pmc_info_unique_id_t   = api::v1::pmc_info_unique_id_t;
    using pmc_event_data_t       = api::v1::pmc_event_data_t;
    using graph_launch_data_t    = api::v1::graph_launch_data_t;
    using hip_event_data_t       = api::v1::hip_event_data_t;

    /**
     * @brief Create a writer that creates the RocPD schema of API v1 in a new file.
     * @param database_path Path to the on-disk rocpd database. A file that already
     * exists makes the constructor throw std::runtime_error.
     * @param uuid Unique identifier embedded into the table names
     */
    writer_t(const std::string& database_path,
             const std::string& uuid,
             api_tag<api_version::v1>);

    /**
     * @brief Create a writer on a storage.
     * @throws std::invalid_argument when the storage was not created for API v1
     */
    writer_t(std::unique_ptr<storage_t> storage, api_tag<api_version::v1>);

    /**
     * @brief Create a writer on a storage of API v1. The version comes from the type of
     * the storage, so `writer_t writer{ std::move(storage) }` needs no tag. A storage of
     * another API version does not compile.
     */
    explicit writer_t(api_storage_t<api_version::v1> storage)
    : writer_t(std::move(storage).release(), api_v1)
    {}

    ~writer_t();

    /// @brief Insert region data into rocpd and create the sample that references the
    /// track
    void insert_region_data(const region_data_t&       region_data,
                            const trace_environment_t& trace_environment);

    /// @brief Insert kernel dispatch data into rocpd
    void insert_kernel_dispatch_data(const kernel_dispatch_data_t& kernel_dispatch_data,
                                     const trace_environment_t&    trace_environment);

    /// @brief Insert memory copy data into rocpd
    void insert_memory_copy_data(const memory_copy_data_t&  memory_copy_data,
                                 const trace_environment_t& trace_environment);

    /// @brief Insert memory alloc data into rocpd
    void insert_memory_alloc_data(const memory_alloc_data_t& memory_alloc_data,
                                  const trace_environment_t& trace_environment);

    /// @brief Insert pmc info into rocpd
    void register_pmc_info(const pmc_info_t& pmc_info);

    /// @brief Insert pmc event data into rocpd
    void insert_pmc_event_data(const pmc_event_data_t&     pmc_event_data,
                               const pmc_info_unique_id_t& pmc_unique_id);

    /// @brief Insert graph launch data into rocpd
    void insert_graph_launch_data(const graph_launch_data_t& graph_launch_data,
                                  const trace_environment_t& trace_environment);

    /// @brief Insert HIP event data into rocpd
    void insert_hip_event_data(const hip_event_data_t&    hip_event_data,
                               const trace_environment_t& trace_environment);
/*
    // A struct that is not of API v1 (for example api::v2::region_data_t) matches these
    // and is a compile error. The error names the struct in `T`.
    template <typename T>
    void insert_region_data(const T&, const trace_environment_t&) = delete;
    template <typename T>
    void insert_kernel_dispatch_data(const T&, const trace_environment_t&) = delete;
    template <typename T>
    void insert_memory_copy_data(const T&, const trace_environment_t&) = delete;
    template <typename T>
    void insert_memory_alloc_data(const T&, const trace_environment_t&) = delete;
    template <typename T>
    void register_pmc_info(const T&) = delete;
    template <typename T>
    void insert_pmc_event_data(const T&, const pmc_info_unique_id_t&) = delete;
    template <typename T>
    void insert_graph_launch_data(const T&, const trace_environment_t&) = delete;
    template <typename T>
    void insert_hip_event_data(const T&, const trace_environment_t&) = delete;
*/
private:
    // m_writers as the version writers of API v1
    writers::v1::version_writers& writers();
};

}  // namespace profiler_hub
