// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/core/writer_state.hpp"

#include <stdexcept>
#include <utility>

namespace profiler_hub::writer
{

writer_state_t::writer_state_t(std::unique_ptr<storage_t> storage)
: m_storage{ std::move(storage) }
{}

void
writer_state_t::check_writable() const
{
    if(m_status == status::rollback_failed)
    {
        throw std::runtime_error("The writer is unusable after a failed rollback");
    }
    if(m_status == status::flushed)
    {
        throw std::runtime_error("The trace is already flushed to its file");
    }
}

transaction_t
writer_state_t::begin_insert()
{
    return transaction_t{ *this };
}

void
writer_state_t::rollback_insert() noexcept
{
    if(!m_storage->rollback()) m_status = status::rollback_failed;
    m_strings.rollback();
}

void
writer_state_t::flush()
{
    check_writable();
    m_storage->flush();
    m_status = status::flushed;
}

}  // namespace profiler_hub::writer
