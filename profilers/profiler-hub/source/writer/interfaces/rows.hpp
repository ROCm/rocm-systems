// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>
#include <string_view>

// One struct per rocpd table, with every reference already resolved to a row id. They are
// the contract between the writer side, which produces them, and the storage of each API
// version, which turns them into SQL.

namespace profiler_hub::writer
{

using row_id_t         = std::size_t;
using text_t           = std::string_view;
using nullable_text_t  = std::optional<std::string_view>;
using nullable_id_t    = std::optional<row_id_t>;
using nullable_value_t = std::optional<std::size_t>;

struct string_row_t
{
    row_id_t id;
    text_t   string;
};

struct node_row_t
{
    row_id_t        id;
    std::size_t     hash;
    text_t          machine_id;
    nullable_text_t system_name;
    nullable_text_t hostname;
    nullable_text_t release;
    nullable_text_t version;
    nullable_text_t hardware_name;
    nullable_text_t domain_name;
};

struct process_row_t
{
    row_id_t        id;
    row_id_t        node_id;
    std::size_t     ppid;
    std::size_t     pid;
    std::size_t     init;
    std::size_t     fini;
    std::size_t     start;
    std::size_t     end;
    nullable_text_t command;
    text_t          environment;
    text_t          extdata;
};

struct thread_row_t
{
    row_id_t        id;
    row_id_t        node_id;
    std::size_t     parent_process_id;
    row_id_t        process_id;
    std::size_t     tid;
    nullable_text_t name;
    std::size_t     start;
    std::size_t     end;
    text_t          extdata;
};

struct agent_row_t
{
    row_id_t        id;
    row_id_t        node_id;
    row_id_t        process_id;
    nullable_text_t type;
    std::size_t     absolute_index;
    std::size_t     logical_index;
    std::size_t     type_index;
    std::size_t     uuid;
    nullable_text_t name;
    nullable_text_t model_name;
    nullable_text_t vendor_name;
    nullable_text_t product_name;
    nullable_text_t user_name;
    text_t          extdata;
};

struct pmc_row_t
{
    row_id_t        id;
    row_id_t        node_id;
    row_id_t        process_id;
    nullable_id_t   agent_id;
    nullable_text_t target_arch;
    std::size_t     event_code;
    std::size_t     instance_id;
    text_t          name;
    text_t          symbol;
    nullable_text_t description;
    nullable_text_t long_description;
    nullable_text_t component;
    nullable_text_t units;
    nullable_text_t value_type;
    nullable_text_t block;
    nullable_text_t expression;
    std::size_t     is_constant;
    std::size_t     is_derived;
    text_t          extdata;
};

struct stream_row_t
{
    row_id_t        id;
    row_id_t        node_id;
    row_id_t        process_id;
    nullable_text_t name;
    text_t          extdata;
};

struct queue_row_t
{
    row_id_t        id;
    row_id_t        node_id;
    row_id_t        process_id;
    nullable_text_t name;
    text_t          extdata;
};

struct code_object_row_t
{
    row_id_t        id;
    row_id_t        node_id;
    row_id_t        process_id;
    nullable_id_t   agent_id;
    nullable_text_t uri;
    std::size_t     load_base;
    std::size_t     load_size;
    std::size_t     load_delta;
    nullable_text_t storage_type;
    text_t          extdata;
};

struct kernel_symbol_row_t
{
    row_id_t        id;
    row_id_t        node_id;
    row_id_t        process_id;
    row_id_t        code_object_id;
    nullable_text_t name;
    nullable_text_t display_name;
    std::size_t     kernel_object;
    std::size_t     kernarg_segment_size;
    std::size_t     kernarg_segment_alignment;
    std::size_t     group_segment_size;
    std::size_t     private_segment_size;
    std::size_t     sgpr_count;
    std::size_t     arch_vgpr_count;
    std::size_t     accum_vgpr_count;
    text_t          extdata;
};

struct track_row_t
{
    row_id_t      id;
    row_id_t      node_id;
    nullable_id_t process_id;
    nullable_id_t thread_id;
    nullable_id_t name_id;
    text_t        extdata;
};

struct event_row_t
{
    row_id_t         id;
    nullable_id_t    category_id;
    nullable_value_t stack_id;
    nullable_value_t parent_stack_id;
    nullable_value_t correlation_id;
    text_t           call_stack;  ///< JSON
    text_t           line_info;   ///< JSON
    text_t           extdata;
};

struct arg_row_t
{
    row_id_t        id;
    row_id_t        event_id;
    std::size_t     position;
    text_t          type;
    text_t          name;
    nullable_text_t value;
    text_t          extdata;
};

struct pmc_event_row_t
{
    row_id_t      id;
    nullable_id_t event_id;
    row_id_t      pmc_id;
    double        value;
    text_t        extdata;
};

struct region_row_t
{
    row_id_t      id;
    row_id_t      node_id;
    row_id_t      process_id;
    row_id_t      thread_id;
    std::size_t   start;
    std::size_t   end;
    row_id_t      name_id;
    nullable_id_t event_id;
    text_t        extdata;
};

struct sample_row_t
{
    row_id_t    id;
    row_id_t    track_id;
    std::size_t timestamp;
    row_id_t    event_id;
    text_t      extdata;
};

struct kernel_dispatch_row_t
{
    row_id_t      id;
    row_id_t      node_id;
    row_id_t      process_id;
    row_id_t      thread_id;
    row_id_t      agent_id;
    row_id_t      kernel_id;
    std::size_t   dispatch_id;
    row_id_t      queue_id;
    row_id_t      stream_id;
    std::size_t   start;
    std::size_t   end;
    std::size_t   private_segment_size;
    std::size_t   group_segment_size;
    std::size_t   workgroup_size_x;
    std::size_t   workgroup_size_y;
    std::size_t   workgroup_size_z;
    std::size_t   grid_size_x;
    std::size_t   grid_size_y;
    std::size_t   grid_size_z;
    nullable_id_t region_name_id;
    nullable_id_t event_id;
    text_t        extdata;
};

struct memory_copy_row_t
{
    row_id_t         id;
    row_id_t         node_id;
    row_id_t         process_id;
    nullable_id_t    thread_id;
    std::size_t      start;
    std::size_t      end;
    row_id_t         name_id;
    nullable_id_t    dst_agent_id;
    nullable_value_t dst_address;
    nullable_id_t    src_agent_id;
    nullable_value_t src_address;
    std::size_t      size;
    nullable_id_t    queue_id;
    nullable_id_t    stream_id;
    nullable_id_t    region_name_id;
    nullable_id_t    event_id;
    text_t           extdata;
};

struct memory_alloc_row_t
{
    row_id_t         id;
    row_id_t         node_id;
    row_id_t         process_id;
    nullable_id_t    thread_id;
    nullable_id_t    agent_id;
    nullable_text_t  type;
    nullable_text_t  level;
    std::size_t      start;
    std::size_t      end;
    nullable_value_t address;
    std::size_t      size;
    nullable_id_t    queue_id;
    nullable_id_t    stream_id;
    nullable_id_t    event_id;
    text_t           extdata;
};

}  // namespace profiler_hub::writer
