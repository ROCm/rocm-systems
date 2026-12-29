// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/interfaces/rows.hpp"

#include <array>
#include <cstddef>
#include <type_traits>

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
        constexpr auto index = tables_t::index_of<Row>();
        static_assert(index < tables_t::count, "This row type has no id counter");
        return m_next_ids[index]++;
    }

private:
    template <typename... Rows>
    struct table_list_t
    {
        static constexpr std::size_t count = sizeof...(Rows);

        /** Position of Row in the list, or count when it is not listed. */
        template <typename Row>
        static constexpr std::size_t index_of() noexcept
        {
            std::size_t index = 0;
            static_cast<void>(((std::is_same_v<Row, Rows> || (++index, false)) || ...));
            return index;
        }
    };

    using tables_t = table_list_t<string_row_t,
                                  process_row_t,
                                  thread_row_t,
                                  agent_row_t,
                                  pmc_row_t,
                                  stream_row_t,
                                  queue_row_t,
                                  track_row_t,
                                  event_row_t,
                                  arg_row_t,
                                  pmc_event_row_t,
                                  region_row_t,
                                  sample_row_t,
                                  kernel_dispatch_row_t,
                                  memory_copy_row_t,
                                  memory_alloc_row_t>;

    // Not a std::tuple read with std::get: on RHEL 10, amdclang++ 22 with GCC 14's
    // libstdc++ then emits no code for next<Row>(), leaving it undefined in the library.
    std::array<row_id_t, tables_t::count> m_next_ids{};
};

}  // namespace profiler_hub::writer
