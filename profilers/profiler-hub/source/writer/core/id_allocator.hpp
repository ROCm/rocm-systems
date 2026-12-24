// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/interfaces/rows.hpp"

#include <tuple>

namespace profiler_hub::writer
{

/**
 * Hands out row ids, counting from 0 for each table. Nodes, code objects and kernel
 * symbols are missing because their rows use the id the client gave them.
 *
 * An id is never taken back, so an insert that fails leaves a gap.
 */
class id_allocator_t
{
public:
    template <typename Row>
    [[nodiscard]] row_id_t next() noexcept
    {
        return std::get<counter_t<Row>>(m_counters).next++;
    }

private:
    template <typename Row>
    struct counter_t
    {
        row_id_t next = 0;
    };

    std::tuple<counter_t<string_row_t>,
               counter_t<process_row_t>,
               counter_t<thread_row_t>,
               counter_t<agent_row_t>,
               counter_t<pmc_row_t>,
               counter_t<stream_row_t>,
               counter_t<queue_row_t>,
               counter_t<track_row_t>,
               counter_t<event_row_t>,
               counter_t<arg_row_t>,
               counter_t<pmc_event_row_t>,
               counter_t<region_row_t>,
               counter_t<sample_row_t>,
               counter_t<kernel_dispatch_row_t>,
               counter_t<memory_copy_row_t>,
               counter_t<memory_alloc_row_t>>
        m_counters;
};

}  // namespace profiler_hub::writer
