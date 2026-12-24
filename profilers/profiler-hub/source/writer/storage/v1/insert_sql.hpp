// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/storage/insert_sql_types.hpp"

namespace profiler_hub::writer::v1
{

/** The INSERT statements for rocpd schema 3.0.1. */
inline constexpr insert_sql_t insert_sql{
    .schema_version = { .major = 3, .minor = 0, .patch = 1 },

    .string = R"sql(
INSERT INTO rocpd_string{{uuid}}
    (id, string)
VALUES (?, ?)
)sql",

    .node = R"sql(
INSERT INTO rocpd_info_node{{uuid}}
    (id, hash, machine_id, system_name, hostname, "release", version, hardware_name,
    domain_name)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .process = R"sql(
INSERT INTO rocpd_info_process{{uuid}}
    (id, nid, ppid, pid, init, fini, "start", "end", command, environment, extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .thread = R"sql(
INSERT INTO rocpd_info_thread{{uuid}}
    (id, nid, ppid, pid, tid, name, "start", "end", extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .agent = R"sql(
INSERT INTO rocpd_info_agent{{uuid}}
    (id, nid, pid, type, absolute_index, logical_index, type_index, uuid, name,
    model_name, vendor_name, product_name, user_name, extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .pmc = R"sql(
INSERT INTO rocpd_info_pmc{{uuid}}
    (id, nid, pid, agent_id, target_arch, event_code, instance_id, name, symbol,
    description, long_description, component, units, value_type, block, expression,
    is_constant, is_derived, extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .stream = R"sql(
INSERT INTO rocpd_info_stream{{uuid}}
    (id, nid, pid, name, extdata)
VALUES (?, ?, ?, ?, ?)
)sql",

    .queue = R"sql(
INSERT INTO rocpd_info_queue{{uuid}}
    (id, nid, pid, name, extdata)
VALUES (?, ?, ?, ?, ?)
)sql",

    .code_object = R"sql(
INSERT INTO rocpd_info_code_object{{uuid}}
    (id, nid, pid, agent_id, uri, load_base, load_size, load_delta, storage_type, extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .kernel_symbol = R"sql(
INSERT INTO rocpd_info_kernel_symbol{{uuid}}
    (id, nid, pid, code_object_id, kernel_name, display_name, kernel_object,
    kernarg_segment_size, kernarg_segment_alignment, group_segment_size,
    private_segment_size, sgpr_count, arch_vgpr_count, accum_vgpr_count, extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .track = R"sql(
INSERT INTO rocpd_track{{uuid}}
    (id, nid, pid, tid, name_id, extdata)
VALUES (?, ?, ?, ?, ?, ?)
)sql",

    .event = R"sql(
INSERT INTO rocpd_event{{uuid}}
    (id, category_id, stack_id, parent_stack_id, correlation_id, call_stack, line_info,
    extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .arg = R"sql(
INSERT INTO rocpd_arg{{uuid}}
    (id, event_id, position, type, name, value, extdata)
VALUES (?, ?, ?, ?, ?, ?, ?)
)sql",

    .pmc_event = R"sql(
INSERT INTO rocpd_pmc_event{{uuid}}
    (id, event_id, pmc_id, value, extdata)
VALUES (?, ?, ?, ?, ?)
)sql",

    .region = R"sql(
INSERT INTO rocpd_region{{uuid}}
    (id, nid, pid, tid, "start", "end", name_id, event_id, extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .sample = R"sql(
INSERT INTO rocpd_sample{{uuid}}
    (id, track_id, timestamp, event_id, extdata)
VALUES (?, ?, ?, ?, ?)
)sql",

    .kernel_dispatch = R"sql(
INSERT INTO rocpd_kernel_dispatch{{uuid}}
    (id, nid, pid, tid, agent_id, kernel_id, dispatch_id, queue_id, stream_id, "start",
    "end", private_segment_size, group_segment_size, workgroup_size_x, workgroup_size_y,
    workgroup_size_z, grid_size_x, grid_size_y, grid_size_z, region_name_id, event_id,
    extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .memory_copy = R"sql(
INSERT INTO rocpd_memory_copy{{uuid}}
    (id, nid, pid, tid, "start", "end", name_id, dst_agent_id, dst_address, src_agent_id,
    src_address, size, queue_id, stream_id, region_name_id, event_id, extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",

    .memory_alloc = R"sql(
INSERT INTO rocpd_memory_allocate{{uuid}}
    (id, nid, pid, tid, agent_id, type, level, "start", "end", address, size, queue_id,
    stream_id, event_id, extdata)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
)sql",
};

}  // namespace profiler_hub::writer::v1
