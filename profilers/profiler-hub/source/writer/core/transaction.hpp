// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/core/string_cache.hpp"
#include "writer/interfaces/storage.hpp"

namespace profiler_hub::writer
{

/**
 * Makes one insert atomic in the two places it leaves traces: the storage and the string
 * cache. Unless commit() succeeded, the destructor undoes both.
 */
class transaction_t
{
public:
    transaction_t(storage_t& storage, string_cache_t& strings);
    ~transaction_t();

    transaction_t(const transaction_t&)            = delete;
    transaction_t& operator=(const transaction_t&) = delete;
    transaction_t(transaction_t&&)                 = delete;
    transaction_t& operator=(transaction_t&&)      = delete;

    void commit();

private:
    storage_t&      m_storage;
    string_cache_t& m_strings;
    bool            m_committed = false;
};

}  // namespace profiler_hub::writer
