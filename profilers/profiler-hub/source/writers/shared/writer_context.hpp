// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "data_storage/backends/sqlite_backend.hpp"
#include "profiler-hub/cpp/storage.hpp"
#include "profiler-hub/cpp/version.hpp"
#include "writers/shared/entity_registry.hpp"
#include "writers/shared/insert_validator.hpp"
#include "writers/shared/primary_key_providers.hpp"

#include <memory>
#include <string>
#include <unordered_map>

namespace profiler_hub
{

struct writer_context;

/// Creates the context of a writer from a storage: opens the database, creates the
/// schema the storage names, and sets up the registry and the key providers. It is a
/// friend of storage_t, and the version writers of every API version use it.
struct writer_context_factory
{
    static std::shared_ptr<writer_context> create(
        const std::unique_ptr<storage_t>& storage);
};

struct writer_context
{
    std::shared_ptr<data_storage::sqlite_backend> backend;
    std::shared_ptr<entity_registry>              registry;
    std::shared_ptr<primary_key_providers>        key_providers;
    std::shared_ptr<insert_validator>             validator;
    std::string                                   uuid;

    // The event row of each kernel dispatch inserted with an event, by dispatch_id. A
    // counter reading that names a dispatch is stored on that event.
    std::unordered_map<size_t, size_t> dispatch_event_keys;

    // RocPD schema the writer creates and inserts into. Writers use it to pick the
    // column set and to reject data the schema has no column for.
    profiler_hub::version_t schema_version;
};

}  // namespace profiler_hub
