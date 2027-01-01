// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "writer/database/database.hpp"
#include "writer/interfaces/storage.hpp"
#include "writer/storage/insert_sql_types.hpp"
#include "writer/storage/trace_id.hpp"

#include <array>
#include <memory>
#include <string>

namespace profiler_hub::writer::v1
{

/**
 * Stores a trace in rocpd schema 3.0.1.
 *
 * A later version whose schema differs only in places derives from this class, passes its
 * own SQL, and overrides the inserts of the tables that changed.
 */
class storage_t : public writer::storage_t
{
public:
    storage_t(std::string                 path,
              std::unique_ptr<database_t> database,
              const trace_id_t&           id);

    void insert(const string_row_t& row) override;
    void insert(const node_row_t& row) override;
    void insert(const process_row_t& row) override;
    void insert(const thread_row_t& row) override;
    void insert(const agent_row_t& row) override;
    void insert(const pmc_row_t& row) override;
    void insert(const stream_row_t& row) override;
    void insert(const queue_row_t& row) override;
    void insert(const code_object_row_t& row) override;
    void insert(const kernel_symbol_row_t& row) override;
    void insert(const track_row_t& row) override;
    void insert(const event_row_t& row) override;
    void insert(const arg_row_t& row) override;
    void insert(const pmc_event_row_t& row) override;
    void insert(const region_row_t& row) override;
    void insert(const sample_row_t& row) override;
    void insert(const kernel_dispatch_row_t& row) override;
    void insert(const memory_copy_row_t& row) override;
    void insert(const memory_alloc_row_t& row) override;

    void               begin() override;
    void               commit() override;
    [[nodiscard]] bool rollback() noexcept override;
    void               flush() override;

protected:
    /**
     * One prepared INSERT per table, and the transaction statements. Every insert runs
     * those too, so they are not parsed again each time either.
     */
    struct statements_t
    {
        statement_id begin;
        statement_id commit;
        statement_id rollback;
        statement_id string;
        statement_id node;
        statement_id process;
        statement_id thread;
        statement_id agent;
        statement_id pmc;
        statement_id stream;
        statement_id queue;
        statement_id code_object;
        statement_id kernel_symbol;
        statement_id track;
        statement_id event;
        statement_id arg;
        statement_id pmc_event;
        statement_id region;
        statement_id sample;
        statement_id kernel_dispatch;
        statement_id memory_copy;
        statement_id memory_alloc;
    };

    storage_t(std::string                 path,
              std::unique_ptr<database_t> database,
              const trace_id_t&           id,
              const insert_sql_t&         sql);

    [[nodiscard]] const statements_t& statements() const noexcept { return m_statements; }

    /** Runs a statement with one value per column. */
    template <typename... Values>
    void run(statement_id statement, const Values&... values)
    {
        const std::array<value_t, sizeof...(Values)> row{ to_value(values)... };
        m_database->run(statement, row);
    }

private:
    std::string                 m_path;
    std::unique_ptr<database_t> m_database;
    statements_t                m_statements{};
};

[[nodiscard]] std::unique_ptr<writer::storage_t>
make_storage(std::string                 path,
             std::unique_ptr<database_t> database,
             const trace_id_t&           id);

}  // namespace profiler_hub::writer::v1
