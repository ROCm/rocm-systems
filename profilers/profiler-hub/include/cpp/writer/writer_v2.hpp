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
// The writer supports every record of schema 3.1.1: the records API v1 has, with the
// structs of API v2 where they changed (event parent_event_id, counter location, kernel
// dispatch pipe_id), and the records that only API v2 has (blob schema, blob field, blob
// event, GPU PC sample and disassembly).
#pragma once

#include <profiler-hub/cpp/storage.hpp>
#include <profiler-hub/cpp/version.hpp>
#include <profiler-hub/cpp/writer/api_v2.hpp>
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
    using memory_alloc_data_t    = api::v2::memory_alloc_data_t;
    using graph_launch_data_t    = api::v2::graph_launch_data_t;
    using hip_event_data_t       = api::v2::hip_event_data_t;
    using blob_schema_info_t     = api::v2::blob_schema_info_t;
    using blob_field_info_t      = api::v2::blob_field_info_t;
    using blob_event_data_t      = api::v2::blob_event_data_t;
    using gpu_pc_sample_data_t   = api::v2::gpu_pc_sample_data_t;
    using disassembly_data_t     = api::v2::disassembly_data_t;

    /**
     * @brief Create a writer on a storage. A storage pointer gives the writer of API v2.
     * @throws std::invalid_argument when the storage is null or was not created for API
     * v2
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

    /// @brief Insert kernel dispatch data into rocpd, with the pipe_id of the dispatch
    void insert_kernel_dispatch_data(const kernel_dispatch_data_t& kernel_dispatch_data,
                                     const trace_environment_t&    trace_environment);

    /// @brief Insert memory copy data into rocpd
    void insert_memory_copy_data(const memory_copy_data_t&  memory_copy_data,
                                 const trace_environment_t& trace_environment);

    /// @brief Insert memory alloc data into rocpd
    void insert_memory_alloc_data(const memory_alloc_data_t& memory_alloc_data,
                                  const trace_environment_t& trace_environment);

    /// @brief Insert graph launch data into rocpd
    void insert_graph_launch_data(const graph_launch_data_t& graph_launch_data,
                                  const trace_environment_t& trace_environment);

    /// @brief Insert HIP event data into rocpd
    void insert_hip_event_data(const hip_event_data_t&    hip_event_data,
                               const trace_environment_t& trace_environment);

    /// @brief Register the layout of a blob. The id is chosen by the client, and blob
    /// fields and blob events refer to it. A layout that is registered again is left as
    /// it is.
    /// @throws std::runtime_error when the node or process is not registered, or a
    /// name is empty
    /// @throws std::invalid_argument when byte_order is not "little" or "big"
    void register_blob_schema_info(const blob_schema_info_t& blob_schema_info);

    /// @brief Register one field of a blob layout
    /// @throws std::runtime_error when the layout is not registered
    void register_blob_field_info(const blob_field_info_t& blob_field_info);

    /// @brief Insert one blob. The bytes are copied before the call returns.
    /// @throws std::runtime_error when the layout is not registered
    void insert_blob_event_data(const blob_event_data_t&   blob_event_data,
                                const trace_environment_t& trace_environment);

    /// @brief Insert one GPU PC sample, with its event. The thread and the agent of the
    /// trace environment are optional.
    void insert_gpu_pc_sample_data(const gpu_pc_sample_data_t& gpu_pc_sample_data,
                                   const trace_environment_t&  trace_environment);

    /// @brief Insert the disassembly of one program counter. An instruction with a
    /// code_object_id and a code_object_offset that was written before is left as it
    /// is.
    void insert_disassembly_data(const disassembly_data_t&  disassembly_data,
                                 const trace_environment_t& trace_environment);

    /*
        // A struct that is not of API v2 (for example api::v1::region_data_t) matches
       these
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
        template <typename T>
        void insert_memory_alloc_data(const T&, const trace_environment_t&) = delete;
        template <typename T>
        void insert_graph_launch_data(const T&, const trace_environment_t&) = delete;
        template <typename T>
        void insert_hip_event_data(const T&, const trace_environment_t&) = delete;
    */
private:
    // m_writers as the version writers of API v2
    writers::v2::version_writers& writers();
};

}  // namespace profiler_hub
