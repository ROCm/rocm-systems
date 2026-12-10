// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writers/shared/writer_context.hpp"
#include "data_storage/storage_impl.hpp"

#include <memory>
#include <stdexcept>

namespace profiler_hub
{

std::shared_ptr<writer_context>
writer_context_factory::create(const std::unique_ptr<storage_t>& storage)
{
    if(!storage)
    {
        throw std::invalid_argument("Provided pointer to a non-existing storage!");
    }

    auto ctx = std::make_shared<writer_context>();
    ctx->backend =
        storage->m_impl->create_database(storage_t::impl::storage_type_t::write);
    ctx->registry      = std::make_shared<entity_registry>();
    ctx->key_providers = std::make_shared<primary_key_providers>();
    ctx->uuid          = storage->m_impl->get_uuid();

    if(!ctx->backend)
    {
        throw std::invalid_argument("Provided pointer to a non-existing database!");
    }

    if(ctx->uuid.empty())
    {
        throw std::invalid_argument("Empty UUID provided!");
    }

    ctx->validator = std::make_shared<insert_validator>(ctx->registry);

    // The schema of the API version the client passed to storage_t.
    ctx->schema_version = storage->get_writer_schema_version();

    ctx->backend->initialize_schema(ctx->schema_version);

    return ctx;
}

}  // namespace profiler_hub
