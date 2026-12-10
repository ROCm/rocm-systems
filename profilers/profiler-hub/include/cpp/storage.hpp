// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/version.hpp>

#include <memory>
#include <string>
#include <utility>

namespace profiler_hub
{
struct writer_context_factory;
struct reader_t;

class storage_t
{
public:
    /**
     * @brief Construct a storage handle backed by a database on disk.
     * Writes the schema of API v1, which is 3.0.4. That version is ignored when only
     * reading an existing database. A writer opened on a file that already exists throws
     * std::runtime_error and leaves the file unchanged. This overload is a separate
     * exported symbol. A defaulted third argument
     * would not keep the two-argument symbol in the shared library.
     * @param database_path Path to the on-disk rocpd database
     * @param uuid Unique identifier embedded into this storage's table names
     */
    explicit storage_t(const std::string& database_path, const std::string& uuid);

    /**
     * @brief Construct a storage handle that writes the schema of `api`.
     * API v1 writes schema 3.0.4. API v2 writes schema 3.1.1. Ignored when only
     * reading an existing database. A writer opened on a file that already exists
     * throws std::runtime_error.
     * @param database_path Path to the on-disk rocpd database
     * @param uuid Unique identifier embedded into this storage's table names
     * @param api API version whose schema is created when writing
     * @throws std::invalid_argument when `api` has no schema
     * @throws std::runtime_error when a writer is opened on a file that already exists
     */
    explicit storage_t(const std::string& database_path,
                       const std::string& uuid,
                       api_version        api);
    ~storage_t();

    storage_t(const storage_t&)            = delete;
    storage_t(storage_t&&)                 = delete;
    storage_t& operator=(const storage_t&) = delete;
    storage_t& operator=(storage_t&&)      = delete;

    /**
     * @brief Profiler-hub library version this storage was built with.
     * @return The version from the VERSION file, for example 0.2.0.
     *         This is not the RocPD schema version.
     */
    [[nodiscard]] profiler_hub::version_t get_storage_version() const;

    /**
     * @brief Schema version the writer creates for this storage
     * @return Schema 3.0.4 for API v1 and schema 3.1.1 for API v2.
     *         The two-argument constructor is API v1.
     */
    [[nodiscard]] profiler_hub::version_t get_writer_schema_version() const;

    /**
     * @brief RocPD schema version stamped into the opened trace's rocpd_metadata table.
     * @return The schema version of the trace, read once and cached. An empty database
     *         path has no trace, so the library version is returned. An unreadable
     *         table or missing rows yield 0.0.0 and log an error.
     */
    [[nodiscard]] profiler_hub::version_t get_trace_schema_version() const;

private:
    friend struct writer_context_factory;
    friend struct reader_t;

    struct impl;
    std::unique_ptr<impl> m_impl;
};

/**
 * @brief A storage that writes the schema of API version `V`. The version is part of the
 * type, so a writer made from it deduces the same version and no second tag is needed:
 *
 *   api_storage_t storage{ "trace.db", uuid, api_v1 };  // api_storage_t<api_version::v1>
 *   writer_t      writer{ std::move(storage) };         // writer_t<api_version::v1>
 *
 * Passing it to the writer of another version is a compile error.
 */
template <api_version V>
class api_storage_t
{
public:
    /**
     * @param database_path Path to the on-disk rocpd database
     * @param uuid Unique identifier embedded into the table names
     * @throws std::runtime_error when the file already exists
     */
    api_storage_t(const std::string& database_path, const std::string& uuid, api_tag<V>)
    : m_storage{ std::make_unique<storage_t>(database_path, uuid, V) }
    {}

    /// @brief Hand the storage over, for example to a writer. Leaves this object empty.
    [[nodiscard]] std::unique_ptr<storage_t> release() && { return std::move(m_storage); }

private:
    std::unique_ptr<storage_t> m_storage;
};

/**
 * @brief Create the writer of the version of `storage` on the heap. `make_unique` cannot
 * deduce a class template, so this function takes its place:
 *
 *   m_writer = make_writer(std::move(storage));  // unique_ptr<writer_t<api_version::v1>>
 *
 * The caller includes the header of that version (writer_v1.hpp or writer_v2.hpp).
 */
template <api_version V>
[[nodiscard]] std::unique_ptr<writer_t<V>>
make_writer(api_storage_t<V> storage)
{
    return std::make_unique<writer_t<V>>(std::move(storage));
}

}  // namespace profiler_hub
