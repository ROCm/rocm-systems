// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <profiler-hub/c/profiler_hub_types.h>
#include <profiler-hub/cpp/shared_types.hpp>
#include <profiler-hub/cpp/version.hpp>

namespace profiler_hub::reader_types
{

using timestamp_ns_t = size_t;

enum class event_kind_t
{
    region,  ///< Has start and end, displayed as bar/span
    instant  ///< Single point in time, displayed as marker/dot
};

enum class event_type_t
{
    region,
    kernel_dispatch,
    memory_copy,
    memory_allocate,
    sample,
    pmc_event,
    hip_event
};

struct time_window_t
{
    std::optional<timestamp_ns_t> start{ std::nullopt };  ///< Filter: start >= this
    std::optional<timestamp_ns_t> end{ std::nullopt };    ///< Filter: end <= this
};

struct pagination_t
{
    std::optional<size_t> limit{ std::nullopt };   ///< Max events to return
    std::optional<size_t> offset{ std::nullopt };  ///< Skip first N events
};

enum class sort_order_t
{
    ascending,
    descending
};

/**
 * @brief Property to sort timeline events by.
 *
 * Typed enum prevents ORDER BY injection that a raw string would permit.
 */
enum class sort_property_t
{
    start,     ///< Sort by start timestamp
    end,       ///< Sort by end timestamp
    duration,  ///< Sort by (end - start)
    name,      ///< Sort by display name
};

struct sort_t
{
    sort_property_t property  = sort_property_t::start;
    sort_order_t    direction = sort_order_t::ascending;
};

struct event_filter_t
{
    time_window_t         time_window;           ///< Time range filter
    pagination_t          pagination;            ///< Limit/offset for chunking
    std::optional<sort_t> sort{ std::nullopt };  ///< Sort order

    /// Which event types to include (empty = all)
    std::vector<event_type_t> types;
};

struct event_summary_t
{
    std::string    name;
    size_t         count{};
    timestamp_ns_t total_duration{};
    timestamp_ns_t avg_duration{};
    timestamp_ns_t min_duration{};
    timestamp_ns_t max_duration{};
};

using event_summary_list_t = std::vector<event_summary_t>;

using event_counts_t = std::unordered_map<event_type_t, size_t>;

// --------------------- Info Tables ---------------------

struct node_info_t
{
    size_t      node_id;
    size_t      hash;
    std::string machine_id;
    std::string system_name;
    std::string hostname;
    std::string release;
    std::string version;
    std::string hardware_name;
    std::string domain_name;
};

using node_info_ptr_t  = std::shared_ptr<node_info_t>;
using node_info_list_t = std::vector<node_info_ptr_t>;

struct process_info_t
{
    size_t id{};  ///< rocpd_info_process.id. Not the OS pid.

    std::optional<size_t> ppid;
    size_t                pid{};
    std::optional<size_t> init;
    std::optional<size_t> fini;
    std::optional<size_t> start;
    std::optional<size_t> end;
    std::string           command;
    std::string           environment;
    std::string           extdata;

    std::shared_ptr<node_info_t> node_info;
};

using process_info_ptr_t  = std::shared_ptr<process_info_t>;
using process_info_list_t = std::vector<process_info_ptr_t>;

struct agent_info_t
{
    size_t id{};  ///< rocpd_info_agent.id. Not type_index.

    std::string           agent_type;
    size_t                type_index;
    std::optional<size_t> absolute_index;
    std::optional<size_t> logical_index;
    std::optional<size_t> uuid;
    std::string           name;
    std::string           model_name;
    std::string           vendor_name;
    std::string           product_name;
    std::string           user_name;
    std::string           extdata;

    std::shared_ptr<node_info_t>    node_info;
    std::shared_ptr<process_info_t> process_info;
};

using agent_info_ptr_t  = std::shared_ptr<agent_info_t>;
using agent_info_list_t = std::vector<agent_info_ptr_t>;

struct pmc_info_t
{
    size_t id{};  ///< rocpd_info_pmc.id

    std::string                   name;
    std::shared_ptr<agent_info_t> agent_info;

    std::string           target_arch;
    std::optional<size_t> event_code;
    std::optional<size_t> instance_id;
    std::string           symbol;
    std::string           description;
    std::string           long_description;
    std::string           component;
    std::string           units;
    std::string           value_type;
    std::string           block;
    std::string           expression;
    std::optional<size_t> is_constant;
    std::optional<size_t> is_derived;
    std::string           extdata;

    std::shared_ptr<node_info_t>    node_info;
    std::shared_ptr<process_info_t> process_info;
};

using pmc_info_ptr_t  = std::shared_ptr<pmc_info_t>;
using pmc_info_list_t = std::vector<pmc_info_ptr_t>;

struct thread_info_t
{
    size_t id{};  ///< rocpd_info_thread.id. Not the OS tid.

    std::optional<size_t> parent_process_id;
    size_t                thread_id{};
    std::string           name;
    std::optional<size_t> start;
    std::optional<size_t> end;
    std::string           extdata;

    std::shared_ptr<node_info_t>    node_info;
    std::shared_ptr<process_info_t> process_info;
};

using thread_info_ptr_t  = std::shared_ptr<thread_info_t>;
using thread_info_list_t = std::vector<thread_info_ptr_t>;

struct stream_info_t
{
    size_t      stream_id{};
    size_t      nid{};  ///< rocpd_info_node.id
    size_t      pid{};  ///< rocpd_info_process.id. Not the OS pid.
    std::string name;
    std::string extdata;

    std::shared_ptr<node_info_t>    node_info;
    std::shared_ptr<process_info_t> process_info;
};

using stream_info_ptr_t  = std::shared_ptr<stream_info_t>;
using stream_info_list_t = std::vector<stream_info_ptr_t>;

struct queue_info_t
{
    size_t      queue_id{};
    size_t      nid{};  ///< rocpd_info_node.id
    size_t      pid{};  ///< rocpd_info_process.id. Not the OS pid.
    std::string name;
    std::string extdata;

    std::shared_ptr<node_info_t>    node_info;
    std::shared_ptr<process_info_t> process_info;
};

using queue_info_ptr_t  = std::shared_ptr<queue_info_t>;
using queue_info_list_t = std::vector<queue_info_ptr_t>;

struct code_object_info_t
{
    size_t                id{};
    std::string           uri;
    std::optional<size_t> load_base;
    std::optional<size_t> load_size;
    std::optional<size_t> load_delta;
    std::string           storage_type;
    std::string           extdata;

    std::shared_ptr<node_info_t>    node_info;
    std::shared_ptr<process_info_t> process_info;
    std::shared_ptr<agent_info_t>   agent_info;
};

using code_object_info_ptr_t  = std::shared_ptr<code_object_info_t>;
using code_object_info_list_t = std::vector<code_object_info_ptr_t>;

struct kernel_symbol_info_t
{
    size_t                id{};
    std::string           name;
    std::string           display_name;
    std::optional<size_t> kernel_object;
    std::optional<size_t> kernarg_segment_size;
    std::optional<size_t> kernarg_segment_alignment;
    std::optional<size_t> group_segment_size;
    std::optional<size_t> private_segment_size;
    std::optional<size_t> sgpr_count;
    std::optional<size_t> arch_vgpr_count;
    std::optional<size_t> accum_vgpr_count;
    std::string           extdata;

    std::shared_ptr<node_info_t>        node_info;
    std::shared_ptr<process_info_t>     process_info;
    std::shared_ptr<code_object_info_t> code_object_info;
};

using kernel_symbol_info_ptr_t  = std::shared_ptr<kernel_symbol_info_t>;
using kernel_symbol_info_list_t = std::vector<kernel_symbol_info_ptr_t>;

/** @brief Distinguishes the identity columns a track was derived from.
 *         Needed because `agent_id` alone can't tell a kernel-dispatch
 *         per-agent+queue track apart from a PMC per-agent track once both
 *         set it. */
enum class track_kind_t
{
    thread,                       ///< (nid,pid,tid)-based; derived from the
                                  ///< duration-event tables, untagged rows only.
    thread_sample,                ///< Same (nid,pid,tid) family, but events
                                  ///< explicitly tagged with a named
                                  ///< rocpd_sample.track_id.
    pmc_agent,                    ///< PMC/counter samples split by agent_id.
    pmc_kernel,                   ///< PMC values attached to kernel dispatches.
    pmc_memory,                   ///< Memory-activity counters, one per agent.
    kernel_dispatch_agent_queue,  ///< Kernel dispatches, by (nid,agent_id,queue_id).
    memory_allocate_agent_queue,  ///< Memory allocations, by (nid,agent_id,queue_id).
    memory_copy_agent_queue,      ///< Memory copies, by (nid,dst_agent_id,queue_id).
    // One merged track per (nid,pid,stream_id), combining kernel-dispatch +
    // memory-allocate + memory-copy + hip-event rows on that stream -- matches
    // optiq's actual behavior (a single kRocProfVisDmStreamTrack per stream,
    // not one per event type).
    stream,
    hip_event_agent_queue,  ///< HIP events, by (nid,agent_id,queue_id).
};

struct value_range_t
{
    double min{};
    double max{};
};

struct track_info_t
{
    size_t       id{};
    std::string  name;
    std::string  extdata;
    size_t       event_count{};
    size_t       agent_id{};
    size_t       queue_id{};
    size_t       stream_id{};
    track_kind_t category{ track_kind_t::thread };

    // Raw rocpd_info_process.id (FK), as stored in the event tables' pid
    // column -- distinct from process_info->pid (the OS pid). Only set for
    // track_kind_t::stream, where it's needed to filter event queries;
    // process_info->pid can't be used for that since it's the resolved OS
    // pid, not the FK.
    size_t db_pid{};

    // rocpd_info_pmc.id for sample and kernel counters. Memory-activity
    // tracks use a synthetic id, because that series is derived in memory
    // from rocpd_memory_allocate and is not a rocpd_info_pmc row.
    size_t pmc_id{};

    size_t start_ts{};  ///< Nanosecond timestamp of the track's earliest event.
    size_t end_ts{};    ///< Nanosecond timestamp of the track's latest event.

    /// Smallest/largest sample value. Only set for track_kind_t::pmc_agent
    /// tracks that have at least one non-NULL sample value.
    std::optional<value_range_t> value_range;

    std::shared_ptr<node_info_t>    node_info;
    std::shared_ptr<process_info_t> process_info;
    std::shared_ptr<thread_info_t>  thread_info;
};

using track_info_ptr_t  = std::shared_ptr<track_info_t>;
using track_info_list_t = std::vector<track_info_ptr_t>;

/**
 * @brief One distinct stream-to-hardware relationship found in the event
 *        tables. category says which operation produced it. stream_track and
 *        hardware_track are null when that side has no matching track, which
 *        includes a memory allocation whose agent or queue was not recorded.
 *        pid is the process-table id stored on the event row, the same value
 *        as track_info_t::db_pid, not process_info_t::pid.
 */
struct stream_hardware_link_t
{
    track_kind_t          category{ track_kind_t::kernel_dispatch_agent_queue };
    size_t                nid{};
    size_t                pid{};
    size_t                stream_id{};
    std::optional<size_t> agent_id;
    std::optional<size_t> queue_id;

    track_info_ptr_t stream_track;
    track_info_ptr_t hardware_track;
};

using stream_hardware_link_list_t = std::vector<stream_hardware_link_t>;

// --------------------- Call Stack & Source Context (string-owning) -------

struct address_range_info_t
{
    size_t      address_base{};
    size_t      address_low{};
    size_t      address_high{};
    std::string extdata = "{}";
};

struct program_counter_info_t
{
    size_t                event_id{};  ///< Region row id of this frame. 0 if unknown.
    std::string           function;
    std::string           filename;
    std::optional<size_t> line_number;
    std::string           extdata = "{}";
};

struct stack_frame_t
{
    std::optional<program_counter_info_t> program_counter;
    std::optional<address_range_info_t>   address_range;
    std::string                           extdata = "{}";
};

using call_stack_t = std::deque<stack_frame_t>;

struct source_code_info_t
{
    std::optional<std::string> filename;
    std::optional<size_t>      starting_line_number;
    std::vector<std::string>   source_code_lines;
    std::vector<std::string>   assembly_instruction_lines;
    std::string                extdata = "{}";
};

struct line_info_entry_t
{
    std::optional<source_code_info_t>     source_code;
    std::optional<program_counter_info_t> program_counter;
    std::optional<address_range_info_t>   address_range;
};

using source_context_list_t = std::vector<line_info_entry_t>;

// --------------------- Data Tables ---------------------

struct arg_data_t
{
    size_t      position{};  ///< Argument position (0-indexed)
    std::string type;        ///< Argument type name
    std::string name;        ///< Argument parameter name
    std::string value;       ///< Serialized argument value
    std::string extdata;
};

using arg_data_ptr_t  = std::shared_ptr<arg_data_t>;
using arg_data_list_t = std::vector<arg_data_ptr_t>;

struct event_data_t
{
    size_t stack_id;         ///< Unique identifier for this call stack instance
    size_t parent_stack_id;  ///< Parent stack ID for nested events
    size_t correlation_id;   ///< Correlation ID linking related events

    call_stack_t          call_stack;      ///< Call stack at event time
    source_context_list_t line_info_list;  ///< Source context information

    std::string event_category;  ///< Event category name (e.g., "HIP_API", "HSA_API")
    std::string extdata;
};

using event_data_ptr_t  = std::shared_ptr<event_data_t>;
using event_data_list_t = std::vector<event_data_ptr_t>;

struct region_data_t
{
    std::shared_ptr<event_data_t> event;  ///< Common event metadata

    timestamp_ns_t start_timestamp;  ///< Region start time (nanoseconds)
    timestamp_ns_t end_timestamp;    ///< Region end time (nanoseconds)
    std::string    name;             ///< Region name (e.g., function name, annotation)
    std::string    extdata;

    std::vector<arg_data_t> args;  ///< Optional function arguments
};

using region_data_ptr_t  = std::shared_ptr<region_data_t>;
using region_data_list_t = std::vector<region_data_ptr_t>;

struct sample_data_t
{
    timestamp_ns_t                timestamp{};  ///< Sample time (nanoseconds)
    std::shared_ptr<track_info_t> track;
    std::string                   extdata;
};

using sample_data_ptr_t  = std::shared_ptr<sample_data_t>;
using sample_data_list_t = std::vector<sample_data_ptr_t>;

struct pmc_event_data_t
{
    std::shared_ptr<event_data_t> event;    ///< Common event metadata
    double                        value{};  ///< Counter value
    std::string                   extdata;
    sample_data_t                 sample;  ///< Timestamp information
};

using pmc_event_data_ptr_t  = std::shared_ptr<pmc_event_data_t>;
using pmc_event_data_list_t = std::vector<pmc_event_data_ptr_t>;

struct kernel_dispatch_data_t
{
    size_t         dispatch_id{};      ///< Unique dispatch identifier
    timestamp_ns_t start_timestamp{};  ///< Kernel start time (nanoseconds)
    timestamp_ns_t end_timestamp{};    ///< Kernel end time (nanoseconds)

    std::optional<size_t> private_segment_size;  ///< Private memory per work-item (bytes)
    std::optional<size_t> group_segment_size;    ///< LDS memory per workgroup (bytes)
    size_t                workgroup_size_x{};    ///< Workgroup size in X dimension
    size_t                workgroup_size_y{};    ///< Workgroup size in Y dimension
    size_t                workgroup_size_z{};    ///< Workgroup size in Z dimension
    size_t                grid_size_x{};         ///< Grid size in X dimension
    size_t                grid_size_y{};         ///< Grid size in Y dimension
    size_t                grid_size_z{};         ///< Grid size in Z dimension
    std::string           name;                  ///< Kernel name
    std::string           extdata;

    event_data_ptr_t         event;
    node_info_ptr_t          node_info;
    process_info_ptr_t       process_info;
    thread_info_ptr_t        thread_info;
    agent_info_ptr_t         agent_info;
    kernel_symbol_info_ptr_t kernel_symbol_info;  ///< Kernel symbol id
    code_object_info_ptr_t   code_object_info;    ///< Code object id
    stream_info_ptr_t        stream_info;
    queue_info_ptr_t         queue_info;
};

using kernel_dispatch_data_ptr_t  = std::shared_ptr<kernel_dispatch_data_t>;
using kernel_dispatch_data_list_t = std::vector<kernel_dispatch_data_ptr_t>;

struct memory_copy_data_t
{
    timestamp_ns_t        start_timestamp{};  ///< Copy start time (nanoseconds)
    timestamp_ns_t        end_timestamp{};    ///< Copy end time (nanoseconds)
    std::optional<size_t> dst_address;        ///< Destination memory address
    std::optional<size_t> src_address;        ///< Source memory address
    size_t                size;               ///< Transfer size (bytes)
    std::string           name;               ///< Operation name
    std::string           region_name;        ///< Region name
    std::string           extdata;

    event_data_ptr_t event;         ///< Common event metadata
    agent_info_ptr_t dst_agent_id;  ///< Destination agent id
    agent_info_ptr_t src_agent_id;  ///< Source agent id

    node_info_ptr_t    node_info;
    process_info_ptr_t process_info;
    thread_info_ptr_t  thread_info;

    stream_info_ptr_t stream_info;
    queue_info_ptr_t  queue_info;
};

using memory_copy_data_ptr_t  = std::shared_ptr<memory_copy_data_t>;
using memory_copy_data_list_t = std::vector<memory_copy_data_ptr_t>;

struct memory_alloc_data_t
{
    std::string           type;  ///< Allocation type (e.g., "hipMalloc", "hipHostMalloc")
    std::string           level;  ///< Memory level (e.g., "device", "host", "managed")
    timestamp_ns_t        start_timestamp{};  ///< Allocation start time (nanoseconds)
    timestamp_ns_t        end_timestamp{};    ///< Allocation end time (nanoseconds)
    std::optional<size_t> address;            ///< Allocated memory address
    size_t                size;               ///< Allocation size (bytes)
    std::string           extdata;

    event_data_ptr_t event;  ///< Common event metadata

    node_info_ptr_t    node_info;
    process_info_ptr_t process_info;
    thread_info_ptr_t  thread_info;
    agent_info_ptr_t   agent_info;
    stream_info_ptr_t  stream_info;
    queue_info_ptr_t   queue_info;
};

using memory_alloc_data_ptr_t  = std::shared_ptr<memory_alloc_data_t>;
using memory_alloc_data_list_t = std::vector<memory_alloc_data_ptr_t>;

struct unique_timeline_event_id_t
{
    size_t       id;
    event_type_t type;
};

struct timeline_event_t
{
    unique_timeline_event_id_t unique_identifier;

    timestamp_ns_t start_timestamp;
    timestamp_ns_t end_timestamp;

    std::string_view display_name;
    std::string_view category;

    track_info_ptr_t track;
};

using timeline_event_list_t = std::vector<timeline_event_t>;

/** One row that shares a non-zero group id (the rocpd stack id) with another row. */
struct event_group_key_t
{
    size_t                     group_id{};
    unique_timeline_event_id_t event{};
};

using event_group_key_list_t = std::vector<event_group_key_t>;

/** A timeline event with its group id. */
struct grouped_event_t
{
    size_t           group_id{};
    timeline_event_t event{};
};

using grouped_event_list_t = std::vector<grouped_event_t>;

struct counter_timeline_event_t
{
    unique_timeline_event_id_t unique_identifier;

    timestamp_ns_t timestamp;
    double         value;

    track_info_ptr_t track;
};

using counter_timeline_event_list_t = std::vector<counter_timeline_event_t>;

struct histogram_bucket_t
{
    size_t bucket_index{};
    size_t event_count{};
    double value{};
};

using histogram_bucket_list_t = std::vector<histogram_bucket_t>;

struct track_histogram_t
{
    track_info_ptr_t        track;
    histogram_bucket_list_t buckets;
};

using track_histogram_list_t = std::vector<track_histogram_t>;

struct histogram_t
{
    timestamp_ns_t         origin_ts{};
    timestamp_ns_t         bucket_size{};
    size_t                 bucket_count{};
    track_histogram_list_t tracks;
};

/** @brief Trace schema family stored inside a recognized file. */
enum class trace_schema_t
{
    unknown,
    rocpd,
    pytorch_kineto,
};

/** @brief Schema family and version of a probed file. Selects its reader. */
struct trace_format_t
{
    trace_schema_t          schema{ trace_schema_t::unknown };
    profiler_hub::version_t version{ 0, 0, 0 };
};

/** @brief What a path contains, and whether a reader can open it. */
struct file_probe_result_t
{
    ph_result_t              status{ PH_RESULT_UNSUPPORTED_FILE };
    trace_schema_t           trace_schema{ trace_schema_t::unknown };
    profiler_hub::version_t  schema_version{ 0, 0, 0 };
    std::string              uuid;
    std::vector<std::string> uuids;
    std::string              message;
};

}  // namespace profiler_hub::reader_types
