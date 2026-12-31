// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/interfaces/rows.hpp"

namespace profiler_hub::writer
{

/**
 * Stores the finished rows of one trace. Implemented once per API version.
 *
 * It checks only what the schema of its version restricts. Whether a call is allowed at
 * all, and whether references are valid, is decided by the writer side.
 *
 * insert() throws std::invalid_argument for a value the schema does not allow. Everything
 * the database refuses is a std::runtime_error.
 *
 * A row struct added by a later version gets an insert() that is not pure and throws, so
 * the storage of earlier versions stays untouched.
 */
class storage_t
{
public:
    storage_t()          = default;
    virtual ~storage_t() = default;

    storage_t(const storage_t&)            = delete;
    storage_t& operator=(const storage_t&) = delete;
    storage_t(storage_t&&)                 = delete;
    storage_t& operator=(storage_t&&)      = delete;

    virtual void insert(const string_row_t& row)          = 0;
    virtual void insert(const node_row_t& row)            = 0;
    virtual void insert(const process_row_t& row)         = 0;
    virtual void insert(const thread_row_t& row)          = 0;
    virtual void insert(const agent_row_t& row)           = 0;
    virtual void insert(const pmc_row_t& row)             = 0;
    virtual void insert(const stream_row_t& row)          = 0;
    virtual void insert(const queue_row_t& row)           = 0;
    virtual void insert(const code_object_row_t& row)     = 0;
    virtual void insert(const kernel_symbol_row_t& row)   = 0;
    virtual void insert(const track_row_t& row)           = 0;
    virtual void insert(const event_row_t& row)           = 0;
    virtual void insert(const arg_row_t& row)             = 0;
    virtual void insert(const pmc_event_row_t& row)       = 0;
    virtual void insert(const region_row_t& row)          = 0;
    virtual void insert(const sample_row_t& row)          = 0;
    virtual void insert(const kernel_dispatch_row_t& row) = 0;
    virtual void insert(const memory_copy_row_t& row)     = 0;
    virtual void insert(const memory_alloc_row_t& row)    = 0;

    virtual void begin()  = 0;
    virtual void commit() = 0;

    /** Reports whether the transaction was rolled back during exception unwinding. */
    [[nodiscard]] virtual bool rollback() noexcept = 0;

    /** Copies the trace to its file. */
    virtual void flush() = 0;
};

}  // namespace profiler_hub::writer
