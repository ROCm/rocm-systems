// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// API version 2: the structs of the second RocPD writer API. Only structs. The writer
// that takes them is in writer_v2.hpp. Records that are the same in every version are
// defined in api_common.hpp and re-exported here.
//
// The writer of API v2 creates RocPD schema 3.1.1. A field or record that was added in
// 3.0.5 or later has a comment with the schema that added it. Everything older (graph
// ids, spm_support, graph launch, hip event, ...) is part of the base.
#pragma once

#include <profiler-hub/cpp/writer/api_common.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace profiler_hub::api::v2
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

/// Id of a blob schema. The client picks it, and it is the id of the stored row.
using blob_schema_id_t = size_t;

// Structs of API v2.

/**
 * @brief Common event metadata.
 * @note Maps to rocpd_event table.
 */
struct event_data_t
{
    std::optional<size_t> stack_id;         ///< Unique identifier for this call stack
    std::optional<size_t> parent_stack_id;  ///< Parent stack ID for nested events
    std::optional<size_t> correlation_id;   ///< Correlation ID linking related events

    common::call_stack_t          call_stack;      ///< Call stack at event time
    common::source_context_list_t line_info_list;  ///< Source context information

    std::optional<std::string_view> event_category;  ///< Event category name
    std::string_view                extdata = empty_json;

    /// Row id of the parent event. Rows are numbered from 0 in insert order, so the
    /// parent must be inserted first.
    std::optional<size_t> parent_event_id;  // 3.1.0: added
};

/**
 * @brief A named time region representing a span of execution.
 * @note Maps to rocpd_region table.
 */
struct region_data_t
{
    std::optional<event_data_t> event;  ///< Common event metadata

    timestamp_ns_t   start_timestamp{};  ///< Region start time (nanoseconds)
    timestamp_ns_t   end_timestamp{};    ///< Region end time (nanoseconds)
    std::string_view name;               ///< Region name
    std::string_view extdata = empty_json;

    std::vector<arg_data_t> args;  ///< Optional function arguments
};

/**
 * @brief Where a counter is read. A dimension the counter does not have stays empty.
 * @note Columns of rocpd_info_pmc, added in 3.0.5. The columns xcc, shader_engine and
 * instance moved here from rocpd_pmc_event.
 */
struct pmc_location_t
{
    std::optional<size_t> xcc;            // 3.0.5: moved from the pmc event
    std::optional<size_t> shader_engine;  // 3.0.5: moved from the pmc event
    std::optional<size_t> shader_array;   // 3.0.5: added
    std::optional<size_t> wgp;            // 3.0.5: added
    size_t                instance{};     // 3.0.5: moved from the pmc event

    bool operator==(const pmc_location_t& other) const noexcept
    {
        return xcc == other.xcc && shader_engine == other.shader_engine &&
               shader_array == other.shader_array && wgp == other.wgp &&
               instance == other.instance;
    }
};

/**
 * @brief Identity of a counter. The same counter on the same agent at two locations is
 * two counters.
 */
struct pmc_info_unique_id_t
{
    pmc_description_name_t           name;
    std::optional<agent_unique_id_t> agent_id;
    std::optional<pmc_location_t>    location;  // 3.0.5: added

    bool operator==(const pmc_info_unique_id_t& other) const noexcept
    {
        return name == other.name && agent_id == other.agent_id &&
               location == other.location;
    }
};

/**
 * @brief Pmc info.
 * @note Maps to rocpd_info_pmc table.
 */
struct pmc_info_t
{
    pmc_info_unique_id_t unique_id;

    std::optional<std::string_view> target_arch;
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

    std::optional<size_t> spm_support;
};

/**
 * @brief Performance counter (PMC) event data.
 * @note Maps to rocpd_pmc_event table. The location of the reading is in the counter
 * identity (pmc_info_unique_id_t::location), not here.
 */
struct pmc_event_data_t
{
    std::optional<event_data_t> event;    ///< Common event metadata
    double                      value{};  ///< Counter value
    std::string_view            extdata = empty_json;
    sample_data_t               sample;  ///< Timestamp information
};

/**
 * @brief GPU kernel dispatch event data.
 * @note Maps to rocpd_kernel_dispatch table.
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
    size_t workgroup_size_x{};
    size_t workgroup_size_y{};
    size_t workgroup_size_z{};
    size_t grid_size_x{};
    size_t grid_size_y{};
    size_t grid_size_z{};

    std::optional<std::string_view> name;  ///< Kernel name
    std::string_view                extdata = empty_json;

    size_t graph_exec_id{};
    size_t graph_node_id{};

    int64_t pipe_id = -1;  // 3.1.1: added (-1 = unknown)
};

/**
 * @brief Memory copy operation event data.
 * @note Maps to rocpd_memory_copy table.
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

    size_t graph_exec_id{};
    size_t graph_node_id{};
};

/**
 * @brief Memory allocation or deallocation.
 * @note Maps to rocpd_memory_allocate table.
 */
struct memory_alloc_data_t
{
    std::optional<event_data_t> event;  ///< Common event metadata

    std::optional<std::string_view> type;   ///< Allocation type (e.g., "ALLOC")
    std::optional<std::string_view> level;  ///< Memory level (e.g., "REAL")
    timestamp_ns_t                  start_timestamp{};  ///< Start time (nanoseconds)
    timestamp_ns_t                  end_timestamp{};    ///< End time (nanoseconds)
    std::optional<size_t>           address;            ///< Allocated memory address
    size_t                          size{};             ///< Allocation size (bytes)
    std::string_view                extdata = empty_json;
};

/**
 * @brief HIP graph launch summary, one record per hipGraphLaunch.
 * @note Maps to rocpd_graph_launch table.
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
 * @note Maps to rocpd_hip_event table.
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

// Records that only API v2 has. Their tables were added in 3.1.0.

/**
 * @brief Layout of a binary blob.
 * @note Maps to rocpd_info_blob_schema table. Added in 3.1.0. The trace environment of
 * a blob event names the node and process.
 */
struct blob_schema_info_t
{
    blob_schema_id_t id{};  ///< Chosen by the client. Blob fields and events refer to it

    node_id_t    node_id{};
    process_id_t process_id{};

    std::string_view                name;
    std::string_view                source_table;
    std::optional<std::string_view> description;
    std::optional<std::string_view> byte_order;  ///< "little" or "big"
    size_t                          alignment{};
    size_t                          struct_size{};
    size_t                          version{};
    std::string_view                extdata = empty_json;
};

/**
 * @brief One field of a blob layout.
 * @note Maps to rocpd_info_blob_field table. Added in 3.1.0.
 */
struct blob_field_info_t
{
    blob_schema_id_t schema_id{};  ///< The blob schema the field belongs to

    std::string_view                name;
    size_t                          offset{};
    size_t                          size{};
    std::string_view                data_type;
    bool                            is_signed{ false };
    std::optional<std::string_view> description;
    std::string_view                extdata = empty_json;
};

/**
 * @brief One blob.
 * @note Maps to rocpd_blob_event table. Added in 3.1.0. The trace environment names the
 * node and process.
 */
struct blob_event_data_t
{
    event_data_t     event;
    blob_schema_id_t schema_id{};

    std::span<const std::byte>
        blob;  ///< Bytes of the blob, valid until the insert returns
};

/**
 * @brief One GPU PC sample.
 * @note Maps to rocpd_gpu_pc_sample table. Added in 3.1.0. The trace environment names
 * the node and process, and optionally the thread and the agent.
 */
struct gpu_pc_sample_data_t
{
    event_data_t   event;
    timestamp_ns_t timestamp{};

    std::optional<size_t>           dispatch_id;
    std::optional<size_t>           correlation_id;
    std::optional<std::string_view> exec_mask;
    std::optional<size_t>           code_object_id;
    std::optional<size_t>           code_object_offset;
    std::optional<size_t>           wave_issued;
    std::optional<size_t>           inst_type;
    std::optional<size_t>           stall_reason;
    std::optional<size_t>           wave_count;
};

/**
 * @brief Disassembled instruction of a sampled program counter.
 * @note Maps to rocpd_disassembly_data table. Added in 3.1.0. The trace environment
 * names the node and process.
 */
struct disassembly_data_t
{
    std::optional<size_t>           code_object_id;
    std::optional<size_t>           code_object_offset;
    std::optional<std::string_view> instruction;
    std::optional<std::string_view> comment;
};

}  // namespace profiler_hub::api::v2
