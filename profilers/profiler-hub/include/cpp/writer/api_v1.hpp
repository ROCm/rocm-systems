// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// API version 1: the structs of the first RocPD writer API. Only structs. The writer
// that takes them is in writer_v1.hpp. Records that are the same in every version
// (ids, info records, event_data_t, ...) are defined in api_common.hpp and re-exported
// here.
//
// API v1 is a super struct of the RocPD schemas 3.0.0 to 3.0.4: a field has a comment
// with the schema that added it.
#pragma once

#include <profiler-hub/cpp/writer/api_common.hpp>

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace profiler_hub::api::v1
{

// Records that are the same in every version.
using common::address_range_info_t;
using common::agent_info_t;
using common::agent_unique_id_t;
using common::arg_data_t;
using common::code_object_id_t;
using common::code_object_info_t;
using common::empty_json;
using common::kernel_symbol_id_t;
using common::kernel_symbol_info_t;
using common::line_info_entry_t;
using common::node_id_t;
using common::node_info_t;
using common::pmc_description_name_t;
using common::process_id_t;
using common::process_info_t;
using common::program_counter_info_t;
using common::queue_id_t;
using common::queue_info_t;
using common::sample_data_t;
using common::source_code_info_t;
using common::stack_frame_t;
using common::stream_id_t;
using common::stream_info_t;
using common::thread_id_t;
using common::thread_info_t;
using common::timestamp_ns_t;
using common::trace_environment_t;
using common::track_info_t;
using common::track_name_t;

// Structs of API v1.

/**
 * @brief Common event metadata shared by all profiling events.
 * @note Maps to rocpd_event table. This is the base event data embedded in all
 * data records (regions, kernel dispatches, memory operations). Contains call
 * stack and source context information for debugging and analysis.
 * In schema v3, call_stack and line_info_list are serialized to JSON.
 * In schema v4, they map to separate rocpd_call_stack and rocpd_line_info tables.
 * The event_category maps to rocpd_string in v3 and rocpd_info_category in v4.
 */
struct event_data_t
{
    std::optional<size_t> stack_id;  ///< Unique identifier for this call stack instance
    std::optional<size_t> parent_stack_id;  ///< Parent stack ID for nested events
    std::optional<size_t> correlation_id;   ///< Correlation ID linking related events

    common::call_stack_t          call_stack;      ///< Call stack at event time
    common::source_context_list_t line_info_list;  ///< Source context information

    std::optional<std::string_view>
        event_category;  ///< Event category name (e.g., "HIP_API", "HSA_API")
    std::string_view extdata = empty_json;
};

/**
 * @brief A named time region representing a span of execution.
 * @note Maps to rocpd_region table. Represents user-annotated regions, API calls,
 * or any named time span.
 */
struct region_data_t
{
    std::optional<event_data_t> event;  ///< Common event metadata

    timestamp_ns_t   start_timestamp;  ///< Region start time (nanoseconds)
    timestamp_ns_t   end_timestamp;    ///< Region end time (nanoseconds)
    std::string_view name;             ///< Region name (e.g., function name, annotation)
    std::string_view extdata = empty_json;

    std::vector<arg_data_t> args;  ///< Optional function arguments
};

/**
 * @brief Memory copy operation event data.
 * @note Maps to rocpd_memory_copy table. Records a memory transfer operation
 * including source/destination addresses, size, and timing. Used for tracking
 * host-to-device, device-to-host, and device-to-device copies.
 */
struct memory_copy_data_t
{
    std::optional<event_data_t> event;              ///< Common event metadata
    timestamp_ns_t              start_timestamp{};  ///< Copy start time (nanoseconds)
    timestamp_ns_t              end_timestamp{};    ///< Copy end time (nanoseconds)
    std::optional<agent_unique_id_t> dst_agent_id;  ///< Destination agent id
    std::optional<size_t>            dst_address;   ///< Destination memory address
    std::optional<agent_unique_id_t> src_agent_id;  ///< Source agent id
    std::optional<size_t>            src_address;   ///< Source memory address
    size_t                           size{};        ///< Transfer size (bytes)

    std::string_view                name;         ///< Operation name
    std::optional<std::string_view> region_name;  ///< Region name
    std::string_view                extdata = empty_json;

    size_t graph_exec_id{};  // 3.0.2: added (0 = not from a graph)
    size_t graph_node_id{};  // 3.0.2: added (0 = not from a graph)
};

struct pmc_info_unique_id_t
{
    pmc_description_name_t           name;
    std::optional<agent_unique_id_t> agent_id;

    bool operator==(const pmc_info_unique_id_t& other) const noexcept
    {
        const bool are_names_same = name == other.name;
        if(agent_id.has_value() && other.agent_id.has_value())
        {
            return are_names_same && (*agent_id == *other.agent_id);
        }
        return are_names_same;
    }
};

/**
 * @brief Pmc info
 * @note This is a struct which will be used to identify the pmc.
 * @param unique_id Unique id which will uniquely identify the pmc.
 * @param node_id Node id which will uniquely identify the node. Use this value to refer
 * to node_info.
 * @param process_id Process id which will uniquely identify the process. Use this
 * value to refer to process_info.
 */
struct pmc_info_t
{
    pmc_info_unique_id_t unique_id;

    std::optional<std::string_view> target_arch;  // 3.0.1: also accepts "NIC"
    size_t                          event_code{};
    size_t                          instance_id{};
    std::string_view                symbol;
    std::optional<std::string_view> description;
    std::optional<std::string_view> long_description;
    std::optional<std::string_view> component;
    std::optional<std::string_view> units;
    std::optional<std::string_view> value_type;
    std::optional<std::string_view> block;
    std::optional<std::string_view> expression;
    size_t                          is_constant{};
    size_t                          is_derived{};
    std::string_view                extdata = empty_json;

    node_id_t    node_id{};
    process_id_t process_id{};

    std::optional<size_t> spm_support;  // 3.0.3: added
};

/**
 * @brief Performance counter (PMC) event data.
 * @note Maps to rocpd_pmc_event table. Records a hardware performance counter
 * sample with its value. The sample provides the timestamp, and the event
 * provides correlation and context information.
 *
 * A reading of a counter that was collected for a kernel dispatch gives the
 * `dispatch_id` of the dispatch. The reading then shares the event of the dispatch, as
 * the views `counters_collection`, `pmc_events` and `spm_counters` expect. The dispatch
 * is inserted first, with an event. A reading with a `dispatch_id` has no `event` of its
 * own.
 */
struct pmc_event_data_t
{
    std::optional<event_data_t> event;    ///< Common event metadata
    double                      value{};  ///< Counter value
    std::string_view            extdata = empty_json;
    sample_data_t               sample;  ///< Timestamp information

    std::optional<size_t> xcc;            // 3.0.3: added
    std::optional<size_t> shader_engine;  // 3.0.3: added
    std::optional<size_t> instance;       // 3.0.3: added

    /// The dispatch (`kernel_dispatch_data_t::dispatch_id`) the reading belongs to.
    std::optional<size_t> dispatch_id;
};

/**
 * @brief GPU kernel dispatch event data.
 * @note Maps to rocpd_kernel_dispatch table. Records a GPU kernel execution
 * including launch configuration (grid/workgroup sizes), timing, and kernel
 * identification.
 */
struct kernel_dispatch_data_t
{
    std::optional<event_data_t> event;               ///< Common event metadata
    size_t                      dispatch_id{};       ///< Unique dispatch identifier
    timestamp_ns_t              start_timestamp{};   ///< Kernel start time (nanoseconds)
    timestamp_ns_t              end_timestamp{};     ///< Kernel end time (nanoseconds)
    kernel_symbol_id_t          kernel_symbol_id{};  ///< Kernel symbol id
    code_object_id_t            code_object_id{};    ///< Code object id
    size_t private_segment_size{};  ///< Private memory per work-item (bytes)
    size_t group_segment_size{};    ///< LDS memory per workgroup (bytes)
    size_t workgroup_size_x{};      ///< Workgroup size in X dimension
    size_t workgroup_size_y{};      ///< Workgroup size in Y dimension
    size_t workgroup_size_z{};      ///< Workgroup size in Z dimension
    size_t grid_size_x{};           ///< Grid size in X dimension
    size_t grid_size_y{};           ///< Grid size in Y dimension
    size_t grid_size_z{};           ///< Grid size in Z dimension

    std::optional<std::string_view> name;  ///< Kernel name (region_name_id nullable)
    std::string_view                extdata = empty_json;

    size_t graph_exec_id{};  // 3.0.2: added (0 = not from a graph)
    size_t graph_node_id{};  // 3.0.2: added (0 = not from a graph)
};

/**
 * @brief Memory allocation event data.
 * @note Maps to rocpd_memory_allocate table. Records memory allocation and
 * deallocation operations including address, size, allocation type, and timing.
 */
struct memory_alloc_data_t
{
    std::optional<event_data_t> event;  ///< Common event metadata

    std::optional<std::string_view>
        type;  ///< Allocation type (e.g., "hipMalloc", "hipHostMalloc")
    std::optional<std::string_view>
                          level;  ///< Memory level (e.g., "device", "host", "managed")
    timestamp_ns_t        start_timestamp{};  ///< Allocation start time (nanoseconds)
    timestamp_ns_t        end_timestamp{};    ///< Allocation end time (nanoseconds)
    std::optional<size_t> address;            ///< Allocated memory address
    size_t                size{};             ///< Allocation size (bytes)
    std::string_view      extdata = empty_json;
};

/**
 * @brief HIP graph launch summary, one record per hipGraphLaunch.
 * @note Maps to rocpd_graph_launch. Table added in 3.0.2.
 */
struct graph_launch_data_t
{
    std::optional<event_data_t> event;  ///< Common event metadata

    timestamp_ns_t   start_timestamp{};        ///< Launch start time (nanoseconds)
    timestamp_ns_t   end_timestamp{};          ///< Launch end time (nanoseconds)
    size_t           graph_exec_id{};          ///< Executable graph handle
    size_t           kernel_dispatch_count{};  ///< Kernel dispatches in this launch
    std::string_view extdata = empty_json;
};

/**
 * @brief HIP event record (hipEventRecord and hipStreamWaitEvent completions).
 * @note Maps to rocpd_hip_event. Table added in 3.0.4.
 */
struct hip_event_data_t
{
    std::optional<event_data_t> event;  ///< Common event metadata

    timestamp_ns_t            start_timestamp{};   ///< Record start time (nanoseconds)
    timestamp_ns_t            end_timestamp{};     ///< Record end time (nanoseconds)
    std::string_view          name;                ///< Operation name
    size_t                    hip_event_handle{};  ///< HIP event handle
    std::optional<queue_id_t> source_queue_id;     ///< Queue the event was recorded on
    std::string_view          extdata = empty_json;
};

}  // namespace profiler_hub::api::v1
