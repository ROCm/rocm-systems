// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer.hpp>
#include <profiler-hub/cpp/writer_types.hpp>

namespace rocprofsys::trace_cache
{

/**
 * @brief profiler-hub record types, bundled for rocpd_processor_t.
 *
 * Satisfies policies::profiler_hub::writer_types.
 */
struct profiler_hub_types
{
    using agent_unique_id_t      = ::profiler_hub::writer_types::agent_unique_id_t;
    using trace_environment_t    = ::profiler_hub::writer_types::trace_environment_t;
    using node_info_t            = ::profiler_hub::writer_types::node_info_t;
    using process_info_t         = ::profiler_hub::writer_types::process_info_t;
    using agent_info_t           = ::profiler_hub::writer_types::agent_info_t;
    using pmc_info_unique_id_t   = ::profiler_hub::writer_types::pmc_info_unique_id_t;
    using pmc_info_t             = ::profiler_hub::writer_types::pmc_info_t;
    using thread_info_t          = ::profiler_hub::writer_types::thread_info_t;
    using stream_info_t          = ::profiler_hub::writer_types::stream_info_t;
    using queue_info_t           = ::profiler_hub::writer_types::queue_info_t;
    using code_object_info_t     = ::profiler_hub::writer_types::code_object_info_t;
    using kernel_symbol_info_t   = ::profiler_hub::writer_types::kernel_symbol_info_t;
    using track_info_t           = ::profiler_hub::writer_types::track_info_t;
    using arg_data_t             = ::profiler_hub::writer_types::arg_data_t;
    using event_data_t           = ::profiler_hub::writer_types::event_data_t;
    using region_data_t          = ::profiler_hub::writer_types::region_data_t;
    using sample_data_t          = ::profiler_hub::writer_types::sample_data_t;
    using pmc_event_data_t       = ::profiler_hub::writer_types::pmc_event_data_t;
    using kernel_dispatch_data_t = ::profiler_hub::writer_types::kernel_dispatch_data_t;
    using memory_copy_data_t     = ::profiler_hub::writer_types::memory_copy_data_t;
    using memory_alloc_data_t    = ::profiler_hub::writer_types::memory_alloc_data_t;
};

/// Production policy for rocpd_processor_t: the real profiler-hub writer and its types.
struct profiler_hub_policy
{
    using writer_t = ::profiler_hub::writer_t;
    using types    = profiler_hub_types;
};

}  // namespace rocprofsys::trace_cache
