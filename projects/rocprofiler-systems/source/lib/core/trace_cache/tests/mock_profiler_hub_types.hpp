// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Plain copies of profiler_hub::writer_types (profiler-hub/cpp/writer_types.hpp).
// Field names and types match the library so rocpd_processor_t compiles against both.

#include <cstddef>
#include <deque>
#include <optional>
#include <string_view>
#include <vector>

namespace rocprofsys::trace_cache::testing::mock_profiler_hub
{

using node_id_t          = size_t;
using process_id_t       = size_t;
using thread_id_t        = size_t;
using code_object_id_t   = size_t;
using kernel_symbol_id_t = size_t;
using stream_id_t        = size_t;
using queue_id_t         = size_t;
using track_name_t       = std::string_view;
using timestamp_ns_t     = size_t;

inline constexpr std::string_view k_empty_json = "{}";

struct agent_unique_id_t
{
    std::optional<std::string_view> agent_type;
    size_t                          type_index{};
};

struct trace_environment_t
{
    std::optional<node_id_t>         node_id;
    std::optional<process_id_t>      process_id;
    std::optional<thread_id_t>       thread_id;
    std::optional<agent_unique_id_t> agent_id;
    std::optional<stream_id_t>       stream_id;
    std::optional<queue_id_t>        queue_id;
    std::optional<track_name_t>      track_name;
};

struct node_info_t
{
    node_id_t                       node_id{};
    size_t                          hash{};
    std::string_view                machine_id;
    std::optional<std::string_view> system_name;
    std::optional<std::string_view> hostname;
    std::optional<std::string_view> release;
    std::optional<std::string_view> version;
    std::optional<std::string_view> hardware_name;
    std::optional<std::string_view> domain_name;
};

struct process_info_t
{
    size_t                          ppid{};
    process_id_t                    pid{};
    size_t                          init{};
    size_t                          fini{};
    size_t                          start{};
    size_t                          end{};
    std::optional<std::string_view> command;
    std::string_view                environment = k_empty_json;
    std::string_view                extdata     = k_empty_json;
    node_id_t                       node_id{};
};

struct agent_info_t
{
    agent_unique_id_t               unique_id{};
    size_t                          absolute_index{};
    size_t                          logical_index{};
    size_t                          uuid{};
    std::optional<std::string_view> name;
    std::optional<std::string_view> model_name;
    std::optional<std::string_view> vendor_name;
    std::optional<std::string_view> product_name;
    std::optional<std::string_view> user_name;
    std::string_view                extdata = k_empty_json;
    node_id_t                       node_id{};
    process_id_t                    process_id{};
};

struct pmc_info_unique_id_t
{
    std::string_view                 name;
    std::optional<agent_unique_id_t> agent_id;
};

struct pmc_info_t
{
    pmc_info_unique_id_t            unique_id;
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
    std::string_view                extdata = k_empty_json;
    node_id_t                       node_id{};
    process_id_t                    process_id{};
};

struct thread_info_t
{
    size_t                          parent_process_id{};
    thread_id_t                     thread_id{};
    std::optional<std::string_view> name;
    size_t                          start{};
    size_t                          end{};
    std::string_view                extdata = k_empty_json;
    node_id_t                       node_id{};
    process_id_t                    process_id{};
};

struct stream_info_t
{
    stream_id_t                     stream_id{};
    std::optional<std::string_view> name;
    std::string_view                extdata = k_empty_json;
    node_id_t                       node_id{};
    process_id_t                    process_id{};
};

struct queue_info_t
{
    queue_id_t                      queue_id{};
    std::optional<std::string_view> name;
    std::string_view                extdata = k_empty_json;
    node_id_t                       node_id{};
    process_id_t                    process_id{};
};

struct code_object_info_t
{
    code_object_id_t                 id{};
    std::optional<std::string_view>  uri;
    size_t                           load_base{};
    size_t                           load_size{};
    size_t                           load_delta{};
    std::optional<std::string_view>  storage_type;
    std::string_view                 extdata = k_empty_json;
    node_id_t                        node_id{};
    process_id_t                     process_id{};
    std::optional<agent_unique_id_t> agent_id;
};

struct kernel_symbol_info_t
{
    kernel_symbol_id_t              id{};
    std::optional<std::string_view> name;
    std::optional<std::string_view> display_name;
    size_t                          kernel_object{};
    size_t                          kernarg_segment_size{};
    size_t                          kernarg_segment_alignment{};
    size_t                          group_segment_size{};
    size_t                          private_segment_size{};
    size_t                          sgpr_count{};
    size_t                          arch_vgpr_count{};
    size_t                          accum_vgpr_count{};
    std::string_view                extdata = k_empty_json;
    node_id_t                       node_id{};
    process_id_t                    process_id{};
    code_object_id_t                code_obj_id{};
};

struct track_info_t
{
    std::optional<track_name_t> name;
    std::string_view            extdata = k_empty_json;
    node_id_t                   node_id{};
    std::optional<process_id_t> process_id;
    std::optional<thread_id_t>  thread_id;
};

struct arg_data_t
{
    size_t                          position{};
    std::string_view                type;
    std::string_view                name;
    std::optional<std::string_view> value;
    std::string_view                extdata = k_empty_json;
};

// The processor only appends empty frames; frame contents are not modelled.
struct stack_frame_t
{};

struct event_data_t
{
    std::optional<size_t>           stack_id;
    std::optional<size_t>           parent_stack_id;
    std::optional<size_t>           correlation_id;
    std::deque<stack_frame_t>       call_stack;
    std::optional<std::string_view> event_category;
    std::string_view                extdata = k_empty_json;
};

struct region_data_t
{
    std::optional<event_data_t> event;
    timestamp_ns_t              start_timestamp{};
    timestamp_ns_t              end_timestamp{};
    std::string_view            name;
    std::string_view            extdata = k_empty_json;
    std::vector<arg_data_t>     args;
};

struct sample_data_t
{
    timestamp_ns_t   timestamp{};
    track_info_t     track;
    std::string_view extdata = k_empty_json;
};

struct pmc_event_data_t
{
    std::optional<event_data_t> event;
    double                      value{};
    std::string_view            extdata = k_empty_json;
    sample_data_t               sample;
};

struct kernel_dispatch_data_t
{
    std::optional<event_data_t>     event;
    size_t                          dispatch_id{};
    timestamp_ns_t                  start_timestamp{};
    timestamp_ns_t                  end_timestamp{};
    kernel_symbol_id_t              kernel_symbol_id{};
    code_object_id_t                code_object_id{};
    size_t                          private_segment_size{};
    size_t                          group_segment_size{};
    size_t                          workgroup_size_x{};
    size_t                          workgroup_size_y{};
    size_t                          workgroup_size_z{};
    size_t                          grid_size_x{};
    size_t                          grid_size_y{};
    size_t                          grid_size_z{};
    std::optional<std::string_view> name;
    std::string_view                extdata = k_empty_json;
};

struct memory_copy_data_t
{
    std::optional<event_data_t>      event;
    timestamp_ns_t                   start_timestamp{};
    timestamp_ns_t                   end_timestamp{};
    std::optional<agent_unique_id_t> dst_agent_id;
    std::optional<size_t>            dst_address;
    std::optional<agent_unique_id_t> src_agent_id;
    std::optional<size_t>            src_address;
    size_t                           size{};
    std::string_view                 name;
    std::optional<std::string_view>  region_name;
    std::string_view                 extdata = k_empty_json;
};

struct memory_alloc_data_t
{
    std::optional<event_data_t>     event;
    std::optional<std::string_view> type;
    std::optional<std::string_view> level;
    timestamp_ns_t                  start_timestamp{};
    timestamp_ns_t                  end_timestamp{};
    std::optional<size_t>           address;
    size_t                          size{};
    std::string_view                extdata = k_empty_json;
};

/// Type bundle for rocpd_processor_t<fake_writer, types>.
struct types
{
    using agent_unique_id_t      = mock_profiler_hub::agent_unique_id_t;
    using trace_environment_t    = mock_profiler_hub::trace_environment_t;
    using node_info_t            = mock_profiler_hub::node_info_t;
    using process_info_t         = mock_profiler_hub::process_info_t;
    using agent_info_t           = mock_profiler_hub::agent_info_t;
    using pmc_info_unique_id_t   = mock_profiler_hub::pmc_info_unique_id_t;
    using pmc_info_t             = mock_profiler_hub::pmc_info_t;
    using thread_info_t          = mock_profiler_hub::thread_info_t;
    using stream_info_t          = mock_profiler_hub::stream_info_t;
    using queue_info_t           = mock_profiler_hub::queue_info_t;
    using code_object_info_t     = mock_profiler_hub::code_object_info_t;
    using kernel_symbol_info_t   = mock_profiler_hub::kernel_symbol_info_t;
    using track_info_t           = mock_profiler_hub::track_info_t;
    using arg_data_t             = mock_profiler_hub::arg_data_t;
    using event_data_t           = mock_profiler_hub::event_data_t;
    using region_data_t          = mock_profiler_hub::region_data_t;
    using sample_data_t          = mock_profiler_hub::sample_data_t;
    using pmc_event_data_t       = mock_profiler_hub::pmc_event_data_t;
    using kernel_dispatch_data_t = mock_profiler_hub::kernel_dispatch_data_t;
    using memory_copy_data_t     = mock_profiler_hub::memory_copy_data_t;
    using memory_alloc_data_t    = mock_profiler_hub::memory_alloc_data_t;
};

}  // namespace rocprofsys::trace_cache::testing::mock_profiler_hub
