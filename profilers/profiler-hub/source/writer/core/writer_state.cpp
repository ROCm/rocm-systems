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

// Explicit instantiations so amdclang++ 22 on RHEL 10 (GCC 14 libstdc++) does not leave
// id_allocator_t::next<Row>() undefined in libprofiler-hub.so.
template row_id_t id_allocator_t::next<string_row_t>() noexcept;
template row_id_t id_allocator_t::next<process_row_t>() noexcept;
template row_id_t id_allocator_t::next<thread_row_t>() noexcept;
template row_id_t id_allocator_t::next<agent_row_t>() noexcept;
template row_id_t id_allocator_t::next<pmc_row_t>() noexcept;
template row_id_t id_allocator_t::next<stream_row_t>() noexcept;
template row_id_t id_allocator_t::next<queue_row_t>() noexcept;
template row_id_t id_allocator_t::next<track_row_t>() noexcept;
template row_id_t id_allocator_t::next<event_row_t>() noexcept;
template row_id_t id_allocator_t::next<arg_row_t>() noexcept;
template row_id_t id_allocator_t::next<pmc_event_row_t>() noexcept;
template row_id_t id_allocator_t::next<region_row_t>() noexcept;
template row_id_t id_allocator_t::next<sample_row_t>() noexcept;
template row_id_t id_allocator_t::next<kernel_dispatch_row_t>() noexcept;
template row_id_t id_allocator_t::next<memory_copy_row_t>() noexcept;
template row_id_t id_allocator_t::next<memory_alloc_row_t>() noexcept;

}  // namespace profiler_hub::writer
