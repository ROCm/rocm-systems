// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Internal. The version writers of API v2 (schema 3.1.1). It prepares the statements of
// each table, the shared ones and the ones of API v2, and gives each writer the
// statements of its own table. It uses no other API version.
#pragma once

#include "writer_impl/statements/shared/statement_builder.hpp"
#include "writer_impl/v2/blob_writer.hpp"
#include "writer_impl/v2/common_insert_operations.hpp"
#include "writer_impl/v2/disassembly_writer.hpp"
#include "writer_impl/v2/gpu_pc_sample_writer.hpp"
#include "writer_impl/v2/graph_launch_writer.hpp"
#include "writer_impl/v2/hip_event_writer.hpp"
#include "writer_impl/v2/kernel_dispatch_writer.hpp"
#include "writer_impl/v2/memory_alloc_writer.hpp"
#include "writer_impl/v2/memory_copy_writer.hpp"
#include "writer_impl/v2/pmc_event_writer.hpp"
#include "writer_impl/v2/pmc_info_writer.hpp"
#include "writer_impl/v2/region_writer.hpp"
#include "writer_impl/version_writers_concept.hpp"
#include "writer_impl/writer_resources.hpp"

#include <memory>

namespace profiler_hub::writers::v2
{

class version_writers : public writer_resources
{
public:
    explicit version_writers(std::unique_ptr<storage_t> storage_in)
    : writer_resources(std::move(storage_in))
    , builder(ctx->backend, ctx->uuid)
    , events(std::make_shared<common_insert_operations>(
          ctx,
          std::make_shared<statements::support_statements_t>(builder),
          std::make_shared<statements::v2::event_statements_t>(builder)))
    , pmc_info(ctx, std::make_shared<statements::v2::pmc_info_statements_t>(builder))
    , region(ctx, std::make_shared<statements::region_statements_t>(builder), events)
    , kernel_dispatch(
          ctx,
          std::make_shared<statements::v2::kernel_dispatch_statements_t>(builder),
          events)
    , memory_copy(ctx,
                  std::make_shared<statements::memory_copy_statements_t>(builder),
                  events)
    , memory_alloc(ctx,
                   std::make_shared<statements::memory_alloc_statements_t>(builder),
                   events)
    , pmc_event(ctx,
                std::make_shared<statements::v2::pmc_event_statements_t>(builder),
                events)
    , graph_launch(ctx,
                   std::make_shared<statements::graph_launch_statements_t>(builder),
                   events)
    , hip_event(ctx,
                std::make_shared<statements::hip_event_statements_t>(builder),
                events)
    , blob(ctx,
           std::make_shared<statements::v2::blob_schema_statements_t>(builder),
           std::make_shared<statements::v2::blob_field_statements_t>(builder),
           std::make_shared<statements::v2::blob_event_statements_t>(builder),
           events)
    , gpu_pc_sample(ctx,
                    std::make_shared<statements::v2::gpu_pc_sample_statements_t>(builder),
                    events)
    , disassembly(ctx,
                  std::make_shared<statements::v2::disassembly_statements_t>(builder))
    {
        info = std::make_unique<info_writer>(
            ctx, std::make_shared<statements::info_statements_t>(builder), events);
    }

    statements::statement_builder<data_storage::sqlite_backend> builder;
    std::shared_ptr<common_insert_operations>                   events;
    pmc_info_writer                                             pmc_info;
    region_writer                                               region;
    kernel_dispatch_writer                                      kernel_dispatch;
    memory_copy_writer                                          memory_copy;
    memory_alloc_writer                                         memory_alloc;
    pmc_event_writer                                            pmc_event;
    graph_launch_writer                                         graph_launch;
    hip_event_writer                                            hip_event;
    blob_writer                                                 blob;
    gpu_pc_sample_writer                                        gpu_pc_sample;
    disassembly_writer                                          disassembly;
};

static_assert(version_writers_contract<version_writers>);

}  // namespace profiler_hub::writers::v2
