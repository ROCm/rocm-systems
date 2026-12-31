// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/core/id_allocator.hpp"
#include "writer/core/registry.hpp"
#include "writer/core/string_cache.hpp"
#include "writer/core/transaction.hpp"
#include "writer/interfaces/storage.hpp"

#include <memory>

namespace profiler_hub::writer
{

/** Everything one writer remembers. The public basic_writer only points to it. */
class writer_state_t
{
public:
    explicit writer_state_t(std::unique_ptr<storage_t> storage);

    /** Throws std::runtime_error after flush or a failed rollback. */
    void check_writable() const;

    [[nodiscard]] transaction_t begin_insert();

    /** Writes the file and ends the writer. A failed flush can be repeated. */
    void flush();

    [[nodiscard]] storage_t&      storage() noexcept { return *m_storage; }
    [[nodiscard]] registry_t&     registry() noexcept { return m_registry; }
    [[nodiscard]] string_cache_t& strings() noexcept { return m_strings; }

    /** The next id of the table `Row` belongs to. */
    template <typename Row>
    [[nodiscard]] row_id_t next_id() noexcept
    {
        return m_ids.next<Row>();
    }

private:
    friend class transaction_t;
    void rollback_insert() noexcept;

    enum class status
    {
        writable,
        flushed,
        rollback_failed
    };

    std::unique_ptr<storage_t> m_storage;
    registry_t                 m_registry;
    string_cache_t             m_strings;
    id_allocator_t             m_ids;
    status                     m_status = status::writable;
};

}  // namespace profiler_hub::writer
