// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/api_version.hpp>
#include <profiler-hub/cpp/writer/export.hpp>

#include <memory>
#include <string>

namespace profiler_hub::writer
{

/**
 * @brief Where a writer stores its trace.
 * @note Never defined in a public header. A client cannot create one.
 */
class storage_t;

/**
 * @brief Creates the storage of a writer.
 * @note Exists so that tests can put a writer on a mock database. Clients use the
 * default.
 */
class PROFILER_HUB_API storage_factory_t
{
public:
    storage_factory_t() = default;
    virtual ~storage_factory_t();

    storage_factory_t(const storage_factory_t&)            = delete;
    storage_factory_t& operator=(const storage_factory_t&) = delete;
    storage_factory_t(storage_factory_t&&)                 = delete;
    storage_factory_t& operator=(storage_factory_t&&)      = delete;

    /**
     * @brief Create the storage of one trace.
     * @param path File the trace is written to when the writer is flushed
     * @param api Write API version of the writer that asks for it
     */
    [[nodiscard]] virtual std::unique_ptr<storage_t> make(const std::string& path,
                                                          api_version        api) = 0;
};

/**
 * @brief The factory every client uses: keeps the trace in an in-memory SQLite database.
 */
[[nodiscard]] PROFILER_HUB_API storage_factory_t&
default_storage_factory() noexcept;

}  // namespace profiler_hub::writer
