// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

namespace profiler_hub::writer
{

class writer_state_t;

/**
 * Makes one insert atomic in the two places it leaves traces: the storage and the string
 * cache. A failed rollback ends the writer.
 */
class transaction_t
{
public:
    explicit transaction_t(writer_state_t& state);
    ~transaction_t();

    transaction_t(const transaction_t&)            = delete;
    transaction_t& operator=(const transaction_t&) = delete;
    transaction_t(transaction_t&&)                 = delete;
    transaction_t& operator=(transaction_t&&)      = delete;

    void commit();

private:
    writer_state_t& m_state;
    bool            m_committed = false;
};

}  // namespace profiler_hub::writer
