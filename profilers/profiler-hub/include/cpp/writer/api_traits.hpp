// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/api_version.hpp>
#include <profiler-hub/cpp/writer/v1/writer_types.hpp>

namespace profiler_hub::writer
{

/**
 * @brief Names the record types of one write API version.
 */
template <api_version Api>
struct api_traits;

template <>
struct api_traits<api_version::v1>
{
    using node_info_t          = writer_types::v1::node_info_t;
    using process_info_t       = writer_types::v1::process_info_t;
    using agent_info_t         = writer_types::v1::agent_info_t;
    using pmc_info_t           = writer_types::v1::pmc_info_t;
    using thread_info_t        = writer_types::v1::thread_info_t;
    using stream_info_t        = writer_types::v1::stream_info_t;
    using queue_info_t         = writer_types::v1::queue_info_t;
    using code_object_info_t   = writer_types::v1::code_object_info_t;
    using kernel_symbol_info_t = writer_types::v1::kernel_symbol_info_t;
    using track_info_t         = writer_types::v1::track_info_t;

    using region_data_t          = writer_types::v1::region_data_t;
    using pmc_event_data_t       = writer_types::v1::pmc_event_data_t;
    using kernel_dispatch_data_t = writer_types::v1::kernel_dispatch_data_t;
    using memory_copy_data_t     = writer_types::v1::memory_copy_data_t;
    using memory_alloc_data_t    = writer_types::v1::memory_alloc_data_t;

    using pmc_info_unique_id_t = writer_types::v1::pmc_info_unique_id_t;
    using trace_environment_t  = writer_types::v1::trace_environment_t;
};

}  // namespace profiler_hub::writer
