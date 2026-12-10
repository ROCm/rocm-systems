// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Internal. The version writers of API v2. It prepares the statements of each table, the
// shared ones and the ones of API v2, for the structs that changed since API v1:
// region_data, pmc_info and pmc_event_data. It uses no other API version.
#pragma once

#include "writers/api_v2/common_insert_operations.hpp"
#include "writers/api_v2/pmc_event_writer.hpp"
#include "writers/api_v2/pmc_info_writer.hpp"
#include "writers/api_v2/region_writer.hpp"
#include "writers/shared/statements/statement_support.hpp"
#include "writers/shared/version_writers_concept.hpp"
#include "writers/shared/writer_resources.hpp"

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
    , pmc_event(ctx,
                std::make_shared<statements::v2::pmc_event_statements_t>(builder),
                events)
    {
        info = std::make_unique<info_writer>(
            ctx, std::make_shared<statements::info_statements_t>(builder), events);
    }

    statements::statement_builder<data_storage::sqlite_backend> builder;
    std::shared_ptr<common_insert_operations>                   events;
    pmc_info_writer                                             pmc_info;
    region_writer                                               region;
    pmc_event_writer                                            pmc_event;
};

static_assert(version_writers_contract<version_writers>);

}  // namespace profiler_hub::writers::v2
