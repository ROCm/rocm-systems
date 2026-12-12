// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A counter reading that was collected for a kernel dispatch. The reading gives the
// dispatch_id of the dispatch and is stored on the event of the dispatch, so the views
// counters_collection, pmc_events and spm_counters (they join the reading and the
// dispatch on the event) have rows. The file is read back with plain SQLite.

#include "../schema_v3_check.hpp"

#include "profiler-hub/cpp/writer/writer_v1.hpp"

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{

using namespace profiler_hub;
using namespace profiler_hub::api::v1;
using schema_v3_test::database_t;
using schema_v3_test::table_name;
using writer_v1_t = writer_t<api_version::v1>;

constexpr size_t k_dispatch = 7;

class api_v1_counter_collection : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        m_path           = (std::filesystem::temp_directory_path() /
                  (std::string{ "api_v1_counter_collection_" } + info->name() + ".db"))
                     .string();
        std::filesystem::remove(m_path);

        m_writer =
            std::make_unique<writer_v1_t>(std::make_unique<profiler_hub::storage_t>(
                m_path, schema_v3_test::k_uuid, profiler_hub::api_version::v1));
        register_records();
    }

    void TearDown() override
    {
        m_db.reset();
        m_writer.reset();
        std::filesystem::remove(m_path);
    }

    // A node, a process, a thread, a queue, a stream, a GPU, a code object, a kernel
    // symbol, a track and a counter.
    void register_records()
    {
        node_info_t node;
        node.node_id    = 1;
        node.hash       = 1;
        node.machine_id = "machine";
        m_writer->register_node_info(node);

        process_info_t process;
        process.pid     = 100;
        process.node_id = 1;
        m_writer->register_process_info(process);

        thread_info_t thread;
        thread.thread_id  = 200;
        thread.node_id    = 1;
        thread.process_id = 100;
        m_writer->register_thread_info(thread);

        queue_info_t queue;
        queue.queue_id   = 30;
        queue.node_id    = 1;
        queue.process_id = 100;
        m_writer->register_queue_info(queue);

        stream_info_t stream;
        stream.stream_id  = 40;
        stream.node_id    = 1;
        stream.process_id = 100;
        m_writer->register_stream_info(stream);

        agent_info_t gpu;
        gpu.unique_id  = { "GPU", 0 };
        gpu.node_id    = 1;
        gpu.process_id = 100;
        m_writer->register_agent_info(gpu);

        code_object_info_t code_object;
        code_object.id         = 10;
        code_object.node_id    = 1;
        code_object.process_id = 100;
        code_object.agent_id   = gpu.unique_id;
        m_writer->register_code_object_info(code_object);

        kernel_symbol_info_t symbol;
        symbol.id           = 20;
        symbol.name         = "gemm";
        symbol.display_name = "gemm(float*)";
        symbol.node_id      = 1;
        symbol.process_id   = 100;
        symbol.code_obj_id  = 10;
        m_writer->register_kernel_symbol_info(symbol);

        track_info_t track;
        track.name       = "track";
        track.node_id    = 1;
        track.process_id = 100;
        track.thread_id  = 200;
        m_writer->register_track_info(track);

        pmc_info_t counter;
        counter.unique_id   = m_counter;
        counter.target_arch = "GPU";
        counter.symbol      = "GRBM_COUNT";
        counter.node_id     = 1;
        counter.process_id  = 100;
        m_writer->register_pmc_info(counter);

        m_env.node_id    = 1;
        m_env.process_id = 100;
        m_env.thread_id  = 200;
        m_env.agent_id   = gpu.unique_id;
        m_env.queue_id   = 30;
        m_env.stream_id  = 40;
        m_env.track_name = "track";
    }

    // A kernel dispatch with an event (or without one).
    void insert_dispatch(bool with_event = true)
    {
        kernel_dispatch_data_t dispatch;
        dispatch.dispatch_id      = k_dispatch;
        dispatch.start_timestamp  = 1000;
        dispatch.end_timestamp    = 2000;
        dispatch.kernel_symbol_id = 20;
        dispatch.code_object_id   = 10;
        dispatch.grid_size_x      = 64;
        dispatch.grid_size_y      = 2;
        dispatch.grid_size_z      = 1;
        if(with_event) dispatch.event = event_data_t{};
        m_writer->insert_kernel_dispatch_data(dispatch, m_env);
    }

    // A reading of the counter for the dispatch.
    static pmc_event_data_t reading_of_dispatch(size_t dispatch_id = k_dispatch)
    {
        pmc_event_data_t reading;
        reading.value                   = 3.5;
        reading.dispatch_id             = dispatch_id;
        reading.sample.timestamp        = 1500;
        reading.sample.track.name       = "track";
        reading.sample.track.node_id    = 1;
        reading.sample.track.process_id = 100;
        reading.sample.track.thread_id  = 200;
        return reading;
    }

    void flush_and_open()
    {
        m_writer->flush_in_memory_data_to_disk();
        m_db = std::make_unique<database_t>(m_path);
    }

    [[nodiscard]] const database_t& db() const { return *m_db; }

    [[nodiscard]] std::string count(const std::string& table_or_view) const
    {
        return db().scalar("SELECT COUNT(*) FROM " + table_or_view);
    }

    std::string                  m_path;
    std::unique_ptr<writer_v1_t> m_writer;
    std::unique_ptr<database_t>  m_db;
    trace_environment_t          m_env;
    pmc_info_unique_id_t         m_counter{ "GRBM_COUNT", agent_unique_id_t{ "GPU", 0 } };
};

TEST_F(api_v1_counter_collection, a_reading_of_a_dispatch_is_in_counters_collection)
{
    insert_dispatch();
    m_writer->insert_pmc_event_data(reading_of_dispatch(), m_counter);
    flush_and_open();

    EXPECT_EQ(count("counters_collection"), "1");
    EXPECT_EQ(db().scalar("SELECT counter_name || ',' || value || ',' || dispatch_id "
                          "|| ',' || kernel_name || ',' || grid_size FROM "
                          "counters_collection"),
              "GRBM_COUNT,3.5,7,gemm(float*),128");
}

TEST_F(api_v1_counter_collection, a_reading_of_a_dispatch_is_stored_on_the_dispatch_event)
{
    insert_dispatch();
    m_writer->insert_pmc_event_data(reading_of_dispatch(), m_counter);
    flush_and_open();

    // The dispatch has the only event of the file, and the reading refers to it.
    EXPECT_EQ(count(table_name("event")), "1");
    EXPECT_EQ(db().scalar("SELECT E.event_id = K.event_id FROM " +
                          table_name("pmc_event") + " E, " +
                          table_name("kernel_dispatch") + " K"),
              "1");
    // A plain reading has no sample row.
    EXPECT_EQ(db().scalar("SELECT sample_id FROM " + table_name("pmc_event")), "NULL");
}

TEST_F(api_v1_counter_collection, a_reading_of_a_dispatch_is_in_pmc_events)
{
    insert_dispatch();
    m_writer->insert_pmc_event_data(reading_of_dispatch(), m_counter);
    flush_and_open();

    EXPECT_EQ(count("pmc_events"), "1");
    EXPECT_EQ(count("spm_counters"), "0");
}

TEST_F(api_v1_counter_collection, a_streaming_reading_of_a_dispatch_is_in_spm_counters)
{
    insert_dispatch();
    auto reading     = reading_of_dispatch();
    reading.xcc      = 1;
    reading.instance = 3;
    m_writer->insert_pmc_event_data(reading, m_counter);
    flush_and_open();

    EXPECT_EQ(count("spm_counters"), "1");
    EXPECT_EQ(count("counters_collection"), "0");
    EXPECT_EQ(db().scalar("SELECT xcc || ',' || instance || ',' || timestamp || ',' || "
                          "dispatch_id FROM spm_counters"),
              "1,3,1500,7");
}

TEST_F(api_v1_counter_collection, a_reading_of_many_dispatches_is_one_row_for_each)
{
    insert_dispatch();
    m_writer->insert_pmc_event_data(reading_of_dispatch(), m_counter);

    kernel_dispatch_data_t second;
    second.dispatch_id      = 8;
    second.start_timestamp  = 3000;
    second.end_timestamp    = 4000;
    second.kernel_symbol_id = 20;
    second.code_object_id   = 10;
    second.event            = event_data_t{};
    m_writer->insert_kernel_dispatch_data(second, m_env);
    m_writer->insert_pmc_event_data(reading_of_dispatch(8), m_counter);
    flush_and_open();

    EXPECT_EQ(count("counters_collection"), "2");
    EXPECT_EQ(db().scalar("SELECT group_concat(dispatch_id) FROM (SELECT dispatch_id "
                          "FROM counters_collection ORDER BY dispatch_id)"),
              "7,8");
}

TEST_F(api_v1_counter_collection, a_reading_with_its_own_event_is_not_of_a_dispatch)
{
    // The way before dispatch_id: the reading has an event of its own. The views that
    // join the dispatch and the reading on the event have no row.
    insert_dispatch();
    pmc_event_data_t reading;
    reading.value                   = 3.5;
    reading.event                   = event_data_t{};
    reading.sample.timestamp        = 1500;
    reading.sample.track.name       = "track";
    reading.sample.track.node_id    = 1;
    reading.sample.track.process_id = 100;
    reading.sample.track.thread_id  = 200;
    m_writer->insert_pmc_event_data(reading, m_counter);
    flush_and_open();

    EXPECT_EQ(count(table_name("event")), "2");
    EXPECT_EQ(count("counters_collection"), "0");
}

// ---- errors ----------------------------------------------------------------------

TEST_F(api_v1_counter_collection, a_dispatch_that_was_not_inserted_is_an_error)
{
    try
    {
        m_writer->insert_pmc_event_data(reading_of_dispatch(99), m_counter);
        FAIL() << "no error";
    } catch(const std::runtime_error& error)
    {
        EXPECT_NE(std::string{ error.what() }.find("dispatch_id: 99"), std::string::npos)
            << error.what();
    }
}

TEST_F(api_v1_counter_collection, a_dispatch_without_an_event_cannot_be_linked)
{
    insert_dispatch(false);
    EXPECT_THROW(m_writer->insert_pmc_event_data(reading_of_dispatch(), m_counter),
                 std::runtime_error);
}

TEST_F(api_v1_counter_collection, a_reading_with_a_dispatch_id_and_an_event_is_an_error)
{
    insert_dispatch();
    auto reading  = reading_of_dispatch();
    reading.event = event_data_t{};
    EXPECT_THROW(m_writer->insert_pmc_event_data(reading, m_counter),
                 std::invalid_argument);
}

TEST_F(api_v1_counter_collection, a_rejected_reading_leaves_no_row)
{
    insert_dispatch();
    EXPECT_THROW(m_writer->insert_pmc_event_data(reading_of_dispatch(99), m_counter),
                 std::runtime_error);
    flush_and_open();

    EXPECT_EQ(count(table_name("pmc_event")), "0");
    EXPECT_EQ(count(table_name("event")), "1");
}

}  // namespace
