// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests that try to break the writer of API v2 with odd input: strings that look like
// SQL, a uuid that is not a plain word, ids that repeat, numbers at the edge of the
// range, a writer used after flush, a rejected insert in the middle of a record, many
// records and many threads.
//
// Each test states what a correct writer does. A test whose name starts with DISABLED_
// shows a bug of the writer: the comment above it says what breaks. Run them with
//   profiler-hub_unit_tests --gtest_also_run_disabled_tests
//     --gtest_filter='api_v2_break_test.DISABLED_*'
// and remove DISABLED_ from a test when its bug is fixed. The file is read back with
// plain SQLite, so a record that was lost or damaged is seen as it is on disk.

#include "../schema_v3_check.hpp"

#include "profiler-hub/cpp/writer/writer_v2.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace
{

using namespace profiler_hub;
using namespace profiler_hub::api::v2;
using schema_v3_test::database_t;
using schema_v3_test::k_uuid;
using writer_v2_t = writer_t<api_version::v2>;

// The ids of one process of one node, and the environment that points at them.
struct process_ids_t
{
    size_t node   = 1;
    size_t pid    = 100;
    size_t tid    = 200;
    size_t queue  = 30;
    size_t stream = 40;
};

// Registers a node, a process, a thread, a queue, a stream and a track. Returns the
// environment of a record of that process.
trace_environment_t
register_process(writer_v2_t& writer, const process_ids_t& ids)
{
    // The hash and the machine id of a node are unique.
    const std::string machine_id = "machine-" + std::to_string(ids.node);
    node_info_t       node;
    node.node_id    = ids.node;
    node.hash       = ids.node;
    node.machine_id = machine_id;
    node.hostname   = "host";
    writer.register_node_info(node);

    process_info_t process;
    process.pid     = ids.pid;
    process.node_id = ids.node;
    writer.register_process_info(process);

    thread_info_t thread;
    thread.thread_id  = ids.tid;
    thread.node_id    = ids.node;
    thread.process_id = ids.pid;
    writer.register_thread_info(thread);

    queue_info_t queue;
    queue.queue_id   = ids.queue;
    queue.node_id    = ids.node;
    queue.process_id = ids.pid;
    writer.register_queue_info(queue);

    stream_info_t stream;
    stream.stream_id  = ids.stream;
    stream.node_id    = ids.node;
    stream.process_id = ids.pid;
    writer.register_stream_info(stream);

    track_info_t track;
    track.name       = "track";
    track.node_id    = ids.node;
    track.process_id = ids.pid;
    track.thread_id  = ids.tid;
    writer.register_track_info(track);

    trace_environment_t env;
    env.node_id    = ids.node;
    env.process_id = ids.pid;
    env.thread_id  = ids.tid;
    env.queue_id   = ids.queue;
    env.stream_id  = ids.stream;
    env.track_name = "track";
    return env;
}

class api_v2_break_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        m_path           = (std::filesystem::temp_directory_path() /
                  (std::string{ "api_v2_break_" } + info->name() + ".db"))
                     .string();
        std::filesystem::remove(m_path);
    }

    void TearDown() override
    {
        m_db.reset();
        m_writer.reset();
        std::filesystem::remove(m_path);
    }

    // A writer on a new file, with one process registered.
    void start(const std::string& uuid = k_uuid)
    {
        m_writer =
            std::make_unique<writer_v2_t>(std::make_unique<profiler_hub::storage_t>(
                m_path, uuid, profiler_hub::api_version::v2));
        m_env = register_process(*m_writer, process_ids_t{});
    }

    void flush_and_open()
    {
        m_writer->flush_in_memory_data_to_disk();
        m_db = std::make_unique<database_t>(m_path);
    }

    [[nodiscard]] writer_v2_t&               writer() { return *m_writer; }
    [[nodiscard]] const trace_environment_t& env() const { return m_env; }
    [[nodiscard]] const database_t&          db() const { return *m_db; }

    // The number of rows of the table `short_name`, for the default uuid.
    [[nodiscard]] std::string count_rows(const std::string& short_name) const
    {
        return db().scalar("SELECT COUNT(*) FROM " +
                           schema_v3_test::table_name(short_name));
    }

    // Each id column of the file refers to a row, and the file is not damaged.
    void expect_file_is_consistent() const
    {
        EXPECT_EQ(db().scalar("PRAGMA integrity_check"), "ok");
        EXPECT_TRUE(db().column("PRAGMA foreign_key_check").empty());
    }

    std::string                  m_path;
    std::unique_ptr<writer_v2_t> m_writer;
    std::unique_ptr<database_t>  m_db;
    trace_environment_t          m_env;
};

// ---- text that looks like SQL, and text that is not plain
// ------------------------------

TEST_F(api_v2_break_test, sql_in_a_name_is_stored_as_text_and_runs_nothing)
{
    start();
    const std::string attack = "x'); DROP TABLE rocpd_region_schemauuid; --";
    region_data_t     region;
    region.name    = attack;
    region.extdata = R"({"k":"v'); DROP TABLE rocpd_string_schemauuid; --"})";
    writer().insert_region_data(region, env());
    flush_and_open();

    EXPECT_EQ(count_rows("region"), "1");
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + schema_v3_test::table_name("string") +
                          " WHERE string = '" +
                          schema_v3_test::replace_all(attack, "'", "''") + "'"),
              "1");
    expect_file_is_consistent();
}

TEST_F(api_v2_break_test, a_name_with_an_embedded_nul_keeps_all_its_bytes)
{
    start();
    const std::string name{ "ab\0cd", 5 };
    region_data_t     region;
    region.name = std::string_view{ name };
    writer().insert_region_data(region, env());
    flush_and_open();

    EXPECT_EQ(db().scalar("SELECT MAX(length(CAST(string AS BLOB))) FROM " +
                          schema_v3_test::table_name("string")),
              "5");
}

TEST_F(api_v2_break_test, unicode_and_newlines_in_a_name_are_stored_unchanged)
{
    start();
    const std::string name = "h\xC3\xA9llo \xE2\x9C\x93\nline2\t\"quoted\"";
    region_data_t     region;
    region.name = name;
    writer().insert_region_data(region, env());
    flush_and_open();

    std::string hex;
    for(const unsigned char c : name)
    {
        static const char* digits = "0123456789ABCDEF";
        hex += digits[c >> 4];
        hex += digits[c & 15];
    }
    EXPECT_EQ(db().scalar("SELECT hex(string) FROM " +
                          schema_v3_test::table_name("string") +
                          " WHERE length(string) > 3"),
              hex);
}

TEST_F(api_v2_break_test, a_name_of_one_megabyte_is_stored_whole)
{
    start();
    const std::string name(1 << 20, 'n');
    region_data_t     region;
    region.name = name;
    writer().insert_region_data(region, env());
    flush_and_open();

    EXPECT_EQ(db().scalar("SELECT MAX(length(string)) FROM " +
                          schema_v3_test::table_name("string")),
              std::to_string(name.size()));
}

TEST_F(api_v2_break_test, an_extdata_that_is_not_json_does_not_damage_the_file)
{
    start();
    region_data_t region;
    region.name    = "r";
    region.extdata = "not json {{{ '";
    EXPECT_NO_THROW(writer().insert_region_data(region, env()));
    flush_and_open();
    expect_file_is_consistent();
}

TEST_F(api_v2_break_test, names_that_differ_only_in_case_or_space_are_different_strings)
{
    start();
    for(const char* name : { "Name", "name", "name ", " name", "NAME" })
    {
        region_data_t region;
        region.name = name;
        writer().insert_region_data(region, env());
    }
    flush_and_open();
    EXPECT_EQ(count_rows("string"), "6");  // the five names and the track
}

TEST_F(api_v2_break_test, names_from_freed_strings_are_found_again_by_value)
{
    start();
    // The writer must keep its own copy of every name. The first loop frees each string
    // after the insert. The second loop writes the same names from new strings.
    for(int pass = 0; pass < 2; ++pass)
    {
        for(int i = 0; i < 2000; ++i)
        {
            auto name = std::make_unique<std::string>("name-" + std::to_string(i));
            region_data_t region;
            region.name = *name;
            writer().insert_region_data(region, env());
        }
    }
    flush_and_open();
    EXPECT_EQ(count_rows("string"), "2001");  // the names and the track
    EXPECT_EQ(count_rows("region"), "4000");
}

// ---- the uuid is part of every table name
// ----------------------------------------------

// A uuid is either rejected, or the file it makes is whole and has the metadata.
void
expect_uuid_is_rejected_or_works(const std::string& path, const std::string& uuid)
{
    std::filesystem::remove(path);
    try
    {
        {
            writer_v2_t writer{ std::make_unique<profiler_hub::storage_t>(
                path, uuid, profiler_hub::api_version::v2) };
            register_process(writer, process_ids_t{});
            writer.flush_in_memory_data_to_disk();
        }
    } catch(const std::exception&)
    {
        return;  // rejected
    }
    database_t db{ path };
    EXPECT_EQ(db.scalar("PRAGMA integrity_check"), "ok") << "uuid: " << uuid;
    EXPECT_EQ(db.scalar("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND "
                        "name LIKE 'rocpd_metadata%'"),
              "1")
        << "uuid: " << uuid;
    EXPECT_EQ(db.scalar("SELECT COUNT(*) FROM sqlite_master WHERE name = 'x'"), "0");
}

TEST_F(api_v2_break_test, a_uuid_with_hyphens_is_rejected_or_makes_a_whole_file)
{
    expect_uuid_is_rejected_or_works(m_path, "123e4567-e89b-12d3-a456-426614174000");
}

TEST_F(api_v2_break_test, a_uuid_with_a_quote_and_sql_is_rejected_or_makes_a_whole_file)
{
    expect_uuid_is_rejected_or_works(m_path, "a'; CREATE TABLE x(a); --");
}

TEST_F(api_v2_break_test, a_uuid_with_a_space_is_rejected_or_makes_a_whole_file)
{
    expect_uuid_is_rejected_or_works(m_path, "has space");
}

TEST_F(api_v2_break_test, a_uuid_with_a_backtick_is_rejected_or_makes_a_whole_file)
{
    expect_uuid_is_rejected_or_works(m_path, "tick`quote\"dq");
}

TEST_F(api_v2_break_test,
       a_uuid_of_one_thousand_characters_is_rejected_or_makes_a_whole_file)
{
    expect_uuid_is_rejected_or_works(m_path, std::string(1000, 'u'));
}

TEST_F(api_v2_break_test,
       a_uuid_that_starts_with_a_digit_is_rejected_or_makes_a_whole_file)
{
    expect_uuid_is_rejected_or_works(m_path, "0123");
}

// ---- the file
// ----------------------------------------------------------------------------

TEST_F(api_v2_break_test, a_path_that_exists_is_rejected_and_the_file_is_not_changed)
{
    {
        std::ofstream{ m_path } << "keep me";
    }
    EXPECT_THROW((writer_v2_t{ std::make_unique<profiler_hub::storage_t>(
                     m_path, k_uuid, profiler_hub::api_version::v2) }),
                 std::runtime_error);
    EXPECT_EQ(std::filesystem::file_size(m_path), 7U);
}

TEST_F(api_v2_break_test, a_path_that_is_a_directory_is_rejected)
{
    std::filesystem::create_directories(m_path);
    EXPECT_ANY_THROW((writer_v2_t{ std::make_unique<profiler_hub::storage_t>(
        m_path, k_uuid, profiler_hub::api_version::v2) }));
    std::filesystem::remove_all(m_path);
}

// BUG: The writer takes an empty path and keeps the records in memory.
TEST_F(api_v2_break_test, DISABLED_an_empty_path_is_rejected)
{
    EXPECT_ANY_THROW((writer_v2_t{ std::make_unique<profiler_hub::storage_t>(
        "", k_uuid, profiler_hub::api_version::v2) }));
}

TEST_F(api_v2_break_test, a_path_in_a_missing_directory_gets_its_directory)
{
    const auto nested = std::filesystem::temp_directory_path() / "api_v2_break_dir" /
                        "a" / "b" / "trace.db";
    std::filesystem::remove_all(nested.parent_path().parent_path().parent_path());
    {
        writer_v2_t writer{ std::make_unique<profiler_hub::storage_t>(
            nested.string(), k_uuid, profiler_hub::api_version::v2) };
        register_process(writer, process_ids_t{});
        writer.flush_in_memory_data_to_disk();
    }
    EXPECT_TRUE(std::filesystem::exists(nested));
    std::filesystem::remove_all(nested.parent_path().parent_path().parent_path());
}

TEST_F(api_v2_break_test, a_path_that_cannot_be_written_is_an_error_not_a_silent_loss)
{
    // /proc accepts no new file. An error has to come before the call returns.
    const auto write = [] {
        writer_v2_t writer{ std::make_unique<profiler_hub::storage_t>(
            "/proc/api_v2_break/trace.db", k_uuid, profiler_hub::api_version::v2) };
        register_process(writer, process_ids_t{});
        writer.flush_in_memory_data_to_disk();
    };
    EXPECT_ANY_THROW(write());
}

TEST_F(api_v2_break_test, a_writer_that_is_not_flushed_leaves_no_file)
{
    start();
    region_data_t region;
    region.name = "r";
    writer().insert_region_data(region, env());
    m_writer.reset();
    EXPECT_FALSE(std::filesystem::exists(m_path));
}

// ---- a writer after flush
// ----------------------------------------------------------------

// BUG: The insert is accepted after flush and the record never reaches the file.
TEST_F(api_v2_break_test, DISABLED_an_insert_after_flush_is_an_error_not_a_silent_loss)
{
    start();
    flush_and_open();
    // The file is done. A record that is accepted now never reaches it.
    region_data_t region;
    region.name = "r";
    EXPECT_ANY_THROW(writer().insert_region_data(region, env()));
}

// BUG: The registration is accepted after flush and never reaches the file.
TEST_F(api_v2_break_test,
       DISABLED_a_registration_after_flush_is_an_error_not_a_silent_loss)
{
    start();
    flush_and_open();
    node_info_t node;
    node.node_id    = 77;
    node.hash       = 77;
    node.machine_id = "machine-77";
    EXPECT_ANY_THROW(writer().register_node_info(node));
}

TEST_F(api_v2_break_test, a_second_writer_on_a_flushed_file_is_rejected)
{
    start();
    flush_and_open();
    EXPECT_THROW((writer_v2_t{ std::make_unique<profiler_hub::storage_t>(
                     m_path, k_uuid, profiler_hub::api_version::v2) }),
                 std::runtime_error);
}

// ---- numbers at the edge
// -----------------------------------------------------------------

// BUG: size_t max is stored as -1.
TEST_F(api_v2_break_test,
       DISABLED_a_timestamp_above_the_int64_range_does_not_wrap_to_negative)
{
    start();
    region_data_t region;
    region.name            = "r";
    region.start_timestamp = std::numeric_limits<size_t>::max();
    region.end_timestamp   = std::numeric_limits<size_t>::max();
    // SQLite keeps 64-bit signed numbers. The writer rejects the value, or it stores
    // it as it is. It must not store -1.
    try
    {
        writer().insert_region_data(region, env());
    } catch(const std::exception&)
    {
        return;
    }
    flush_and_open();
    EXPECT_GE(std::stoll(db().scalar("SELECT start FROM " +
                                     schema_v3_test::table_name("region"))),
              0);
}

// BUG: NaN is stored as NULL, so the reading loses its value.
TEST_F(api_v2_break_test,
       DISABLED_a_counter_value_that_is_not_a_number_is_not_stored_as_null)
{
    start();
    agent_info_t agent;
    agent.unique_id  = { "GPU", 0 };
    agent.node_id    = 1;
    agent.process_id = 100;
    writer().register_agent_info(agent);
    pmc_info_t pmc;
    pmc.unique_id   = { "C", agent.unique_id };
    pmc.target_arch = "GPU";
    pmc.symbol      = "C";
    pmc.node_id     = 1;
    pmc.process_id  = 100;
    writer().register_pmc_info(pmc);

    pmc_event_data_t reading;
    reading.value = std::nan("");
    try
    {
        writer().insert_pmc_event_data(reading, pmc.unique_id);
    } catch(const std::exception&)
    {
        return;  // rejected
    }
    flush_and_open();
    EXPECT_NE(db().scalar("SELECT value FROM " + schema_v3_test::table_name("pmc_event")),
              "NULL");
}

TEST_F(api_v2_break_test, an_infinite_counter_value_is_stored_as_infinite)
{
    start();
    agent_info_t agent;
    agent.unique_id  = { "GPU", 0 };
    agent.node_id    = 1;
    agent.process_id = 100;
    writer().register_agent_info(agent);
    pmc_info_t pmc;
    pmc.unique_id   = { "C", agent.unique_id };
    pmc.target_arch = "GPU";
    pmc.symbol      = "C";
    pmc.node_id     = 1;
    pmc.process_id  = 100;
    writer().register_pmc_info(pmc);

    pmc_event_data_t reading;
    reading.value = std::numeric_limits<double>::infinity();
    writer().insert_pmc_event_data(reading, pmc.unique_id);
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT value > 1e308 FROM " +
                          schema_v3_test::table_name("pmc_event")),
              "1");
}

TEST_F(api_v2_break_test, an_end_before_the_start_is_not_turned_into_a_longer_span)
{
    start();
    region_data_t region;
    region.name            = "r";
    region.start_timestamp = 2000;
    region.end_timestamp   = 1000;
    try
    {
        writer().insert_region_data(region, env());
    } catch(const std::exception&)
    {
        return;  // rejected
    }
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT start || ',' || \"end\" FROM " +
                          schema_v3_test::table_name("region")),
              "2000,1000");
}

// ---- ids that repeat
// ---------------------------------------------------------------------

TEST_F(api_v2_break_test, the_same_node_registered_twice_keeps_one_row)
{
    start();
    node_info_t again;
    again.node_id    = 1;
    again.hash       = 1;
    again.machine_id = "machine-1";
    again.hostname   = "other-host";
    writer().register_node_info(again);
    flush_and_open();
    EXPECT_EQ(count_rows("info_node"), "1");
}

// BUG: The process is keyed by pid only. The second process is dropped, and its records
// point at the process of the first node.
TEST_F(api_v2_break_test, DISABLED_the_same_pid_on_two_nodes_is_two_processes)
{
    start();
    // Two machines can run a process with the same pid.
    process_ids_t second;
    second.node              = 2;
    second.tid               = 201;
    second.queue             = 31;
    second.stream            = 41;
    const auto    second_env = register_process(writer(), second);
    region_data_t region;
    region.name = "r";
    writer().insert_region_data(region, second_env);
    flush_and_open();

    EXPECT_EQ(count_rows("info_process"), "2");
    // The region of node 2 refers to the process row of node 2.
    EXPECT_EQ(db().scalar("SELECT p.nid FROM " + schema_v3_test::table_name("region") +
                          " r JOIN " + schema_v3_test::table_name("info_process") +
                          " p ON p.id = r.pid"),
              "2");
}

// BUG: The queue is keyed by queue id only. The second queue is dropped.
TEST_F(api_v2_break_test, DISABLED_the_same_queue_id_in_two_processes_is_two_queues)
{
    start();
    // Queue ids count from 0 in each process.
    process_ids_t second;
    second.pid            = 101;
    second.tid            = 201;
    const auto second_env = register_process(writer(), second);
    (void) second_env;
    flush_and_open();
    EXPECT_EQ(count_rows("info_queue"), "2");
}

// BUG: The thread is keyed by thread id only. The second thread is dropped.
TEST_F(api_v2_break_test, DISABLED_the_same_thread_id_in_two_processes_is_two_threads)
{
    start();
    process_ids_t second;
    second.pid    = 101;
    second.queue  = 31;
    second.stream = 41;
    (void) register_process(writer(), second);
    flush_and_open();
    EXPECT_EQ(count_rows("info_thread"), "2");
}

// BUG: The code object is keyed by id only. The second code object is dropped.
TEST_F(api_v2_break_test, DISABLED_the_same_kernel_id_in_two_processes_is_two_kernels)
{
    start();
    code_object_info_t code_object;
    code_object.id         = 10;
    code_object.node_id    = 1;
    code_object.process_id = 100;
    agent_info_t agent;
    agent.unique_id  = { "GPU", 0 };
    agent.node_id    = 1;
    agent.process_id = 100;
    writer().register_agent_info(agent);
    code_object.agent_id = agent.unique_id;
    writer().register_code_object_info(code_object);

    process_ids_t second;
    second.pid    = 101;
    second.tid    = 201;
    second.queue  = 31;
    second.stream = 41;
    (void) register_process(writer(), second);
    code_object.process_id = 101;
    writer().register_code_object_info(code_object);
    flush_and_open();
    EXPECT_EQ(count_rows("info_code_object"), "2");
}

TEST_F(api_v2_break_test, a_thread_whose_process_is_not_registered_is_rejected)
{
    start();
    thread_info_t thread;
    thread.thread_id  = 300;
    thread.node_id    = 1;
    thread.process_id = 999;
    EXPECT_ANY_THROW(writer().register_thread_info(thread));
}

TEST_F(api_v2_break_test, a_code_object_of_an_unregistered_agent_is_rejected)
{
    start();
    code_object_info_t code_object;
    code_object.id         = 10;
    code_object.node_id    = 1;
    code_object.process_id = 100;
    code_object.agent_id   = agent_unique_id_t{ "GPU", 99 };
    EXPECT_ANY_THROW(writer().register_code_object_info(code_object));
}

TEST_F(api_v2_break_test, a_kernel_symbol_of_an_unregistered_code_object_is_rejected)
{
    start();
    kernel_symbol_info_t symbol;
    symbol.id          = 20;
    symbol.node_id     = 1;
    symbol.process_id  = 100;
    symbol.code_obj_id = 999;
    EXPECT_ANY_THROW(writer().register_kernel_symbol_info(symbol));
}

TEST_F(api_v2_break_test, a_track_of_an_unregistered_thread_is_rejected)
{
    start();
    track_info_t track;
    track.name       = "other";
    track.node_id    = 1;
    track.process_id = 100;
    track.thread_id  = 999;
    EXPECT_ANY_THROW(writer().register_track_info(track));
}

TEST_F(api_v2_break_test, a_queue_of_an_unregistered_process_is_rejected)
{
    start();
    queue_info_t queue;
    queue.queue_id   = 77;
    queue.node_id    = 1;
    queue.process_id = 999;
    EXPECT_ANY_THROW(writer().register_queue_info(queue));
}

// ---- a record that is rejected in the middle
// ---------------------------------------------

TEST_F(api_v2_break_test, an_event_category_that_is_empty_leaves_no_part_of_the_record)
{
    start();
    region_data_t region;
    region.name = "r";
    event_data_t event;
    event.event_category = "";
    region.event         = event;
    EXPECT_ANY_THROW(writer().insert_region_data(region, env()));
    flush_and_open();
    EXPECT_EQ(count_rows("region"), "0");
    EXPECT_EQ(count_rows("event"), "0");
    EXPECT_EQ(count_rows("sample"), "0");
}

TEST_F(api_v2_break_test, a_bad_argument_leaves_no_event_no_sample_and_no_region)
{
    start();
    region_data_t region;
    region.name  = "r";
    region.event = event_data_t{};
    arg_data_t good;
    good.type = "int";
    good.name = "a";
    arg_data_t bad;  // no type, no name
    bad.position = 1;
    region.args  = { good, bad };
    EXPECT_ANY_THROW(writer().insert_region_data(region, env()));
    flush_and_open();
    EXPECT_EQ(count_rows("region"), "0");
    EXPECT_EQ(count_rows("event"), "0");
    EXPECT_EQ(count_rows("arg"), "0");
    EXPECT_EQ(count_rows("sample"), "0");
}

TEST_F(api_v2_break_test, a_reading_on_an_unregistered_track_leaves_no_event)
{
    start();
    agent_info_t agent;
    agent.unique_id  = { "GPU", 0 };
    agent.node_id    = 1;
    agent.process_id = 100;
    writer().register_agent_info(agent);
    pmc_info_t pmc;
    pmc.unique_id   = { "C", agent.unique_id };
    pmc.target_arch = "GPU";
    pmc.symbol      = "C";
    pmc.node_id     = 1;
    pmc.process_id  = 100;
    writer().register_pmc_info(pmc);

    pmc_event_data_t reading;
    reading.event             = event_data_t{};
    reading.sample.track.name = "never-registered";
    EXPECT_ANY_THROW(writer().insert_pmc_event_data(reading, pmc.unique_id));
    flush_and_open();
    EXPECT_EQ(count_rows("pmc_event"), "0");
    EXPECT_EQ(count_rows("event"), "0");
}

TEST_F(api_v2_break_test, an_insert_that_fails_does_not_stop_the_next_one)
{
    start();
    region_data_t bad;
    bad.name          = "bad";
    auto bad_env      = env();
    bad_env.thread_id = 999;
    EXPECT_ANY_THROW(writer().insert_region_data(bad, bad_env));

    region_data_t good;
    good.name = "good";
    EXPECT_NO_THROW(writer().insert_region_data(good, env()));
    flush_and_open();
    EXPECT_EQ(count_rows("region"), "1");
    expect_file_is_consistent();
}

TEST_F(api_v2_break_test, a_rejected_insert_does_not_open_a_transaction_that_stays_open)
{
    start();
    // After many rejected inserts, one good insert and the flush still work.
    auto bad_env      = env();
    bad_env.thread_id = 999;
    for(int i = 0; i < 1000; ++i)
    {
        EXPECT_ANY_THROW(writer().insert_region_data(region_data_t{}, bad_env));
    }
    region_data_t good;
    good.name = "good";
    EXPECT_NO_THROW(writer().insert_region_data(good, env()));
    EXPECT_NO_THROW(flush_and_open());
    EXPECT_EQ(count_rows("region"), "1");
}

// ---- the environment
// ---------------------------------------------------------------------

TEST_F(api_v2_break_test, an_environment_without_a_node_is_rejected)
{
    start();
    auto e = env();
    e.node_id.reset();
    EXPECT_ANY_THROW(writer().insert_region_data(region_data_t{}, e));
}

TEST_F(api_v2_break_test, an_environment_without_a_process_is_rejected)
{
    start();
    auto e = env();
    e.process_id.reset();
    EXPECT_ANY_THROW(writer().insert_region_data(region_data_t{}, e));
}

TEST_F(api_v2_break_test, a_region_without_a_track_does_not_point_at_a_missing_track)
{
    start();
    auto e = env();
    e.track_name.reset();
    region_data_t region;
    region.name  = "r";
    region.event = event_data_t{};
    try
    {
        writer().insert_region_data(region, e);
    } catch(const std::exception&)
    {
        return;  // rejected
    }
    flush_and_open();
    expect_file_is_consistent();
}

TEST_F(api_v2_break_test, a_track_that_belongs_to_another_thread_is_not_used_for_this_one)
{
    start();
    // The environment names track "track" of thread 200. A second thread has no track of
    // that name, so a region of the second thread with that name has no track.
    thread_info_t thread;
    thread.thread_id  = 201;
    thread.node_id    = 1;
    thread.process_id = 100;
    writer().register_thread_info(thread);

    auto e      = env();
    e.thread_id = 201;
    region_data_t region;
    region.name  = "r";
    region.event = event_data_t{};
    try
    {
        writer().insert_region_data(region, e);
    } catch(const std::exception&)
    {
        return;  // rejected
    }
    flush_and_open();
    // If it was accepted, the sample's track belongs to the thread of the region.
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + schema_v3_test::table_name("sample") +
                          " s JOIN " + schema_v3_test::table_name("track") +
                          " t ON t.id = s.track_id JOIN " +
                          schema_v3_test::table_name("info_thread") +
                          " th ON th.id = t.tid JOIN " +
                          schema_v3_test::table_name("region") +
                          " r ON r.event_id = s.event_id WHERE th.id != r.tid"),
              "0");
}

// ---- many records and many threads
// -------------------------------------------------------

TEST_F(api_v2_break_test, fifty_thousand_regions_have_contiguous_ids_and_nothing_dangling)
{
    start();
    for(size_t i = 0; i < 50000; ++i)
    {
        region_data_t region;
        region.name            = "region";
        region.start_timestamp = i;
        region.end_timestamp   = i + 1;
        region.event           = event_data_t{};
        writer().insert_region_data(region, env());
    }
    flush_and_open();
    EXPECT_EQ(count_rows("region"), "50000");
    EXPECT_EQ(db().scalar("SELECT MIN(id) || ',' || MAX(id) FROM " +
                          schema_v3_test::table_name("region")),
              "0,49999");
    EXPECT_EQ(count_rows("event"), "50000");
    EXPECT_EQ(count_rows("sample"), "50000");
    EXPECT_EQ(count_rows("string"), "2");  // "region" and the track
    expect_file_is_consistent();
}

TEST_F(api_v2_break_test, a_call_stack_of_ten_thousand_frames_is_stored)
{
    start();
    event_data_t event;
    for(size_t i = 0; i < 10000; ++i)
    {
        profiler_hub::api::common::stack_frame_t frame;
        event.call_stack.push_back(frame);
    }
    region_data_t region;
    region.name  = "r";
    region.event = event;
    writer().insert_region_data(region, env());
    flush_and_open();
    EXPECT_GT(std::stoul(db().scalar("SELECT length(call_stack) FROM " +
                                     schema_v3_test::table_name("event"))),
              10000U);
}

TEST_F(api_v2_break_test, a_region_with_five_thousand_arguments_keeps_them_in_order)
{
    start();
    std::vector<std::string> names;
    for(size_t i = 0; i < 5000; ++i)
        names.push_back("arg" + std::to_string(i));
    region_data_t region;
    region.name  = "r";
    region.event = event_data_t{};
    for(size_t i = 0; i < names.size(); ++i)
    {
        arg_data_t arg;
        arg.position = i;
        arg.type     = "int";
        arg.name     = names[i];
        region.args.push_back(arg);
    }
    writer().insert_region_data(region, env());
    flush_and_open();
    EXPECT_EQ(count_rows("arg"), "5000");
    EXPECT_EQ(db().scalar("SELECT name FROM " + schema_v3_test::table_name("arg") +
                          " WHERE position = 4999"),
              "arg4999");
}

// ---- the location of a counter (API v2) --------------------------------------------

// The GPU that the counters below belong to. The process is the one of start().
agent_unique_id_t
register_gpu(writer_v2_t& writer)
{
    agent_info_t agent;
    agent.unique_id  = { "GPU", 0 };
    agent.node_id    = 1;
    agent.process_id = 100;
    writer.register_agent_info(agent);
    return agent.unique_id;
}

// A counter of the GPU at `location`. The same name at two locations is two counters.
pmc_info_t
counter(const agent_unique_id_t& gpu, std::optional<pmc_location_t> location)
{
    pmc_info_t pmc;
    pmc.unique_id          = { "C", gpu };
    pmc.unique_id.location = location;
    pmc.target_arch        = "GPU";
    pmc.symbol             = "C";
    pmc.node_id            = 1;
    pmc.process_id         = 100;
    return pmc;
}

pmc_location_t
at_instance(size_t instance)
{
    pmc_location_t location;
    location.instance = instance;
    return location;
}

// A reading with an event and a sample on the track of start().
pmc_event_data_t
reading_with_event(double value = 1.0)
{
    pmc_event_data_t reading;
    reading.value                   = value;
    reading.event                   = event_data_t{};
    reading.sample.timestamp        = 5;
    reading.sample.track.name       = "track";
    reading.sample.track.node_id    = 1;
    reading.sample.track.process_id = 100;
    reading.sample.track.thread_id  = 200;
    return reading;
}

TEST_F(api_v2_break_test, one_thousand_locations_of_one_counter_are_one_thousand_counters)
{
    start();
    const auto gpu = register_gpu(writer());
    for(size_t i = 0; i < 1000; ++i)
    {
        writer().register_pmc_info(counter(gpu, at_instance(i)));
    }
    flush_and_open();
    EXPECT_EQ(count_rows("info_pmc"), "1000");
    EXPECT_EQ(db().scalar("SELECT COUNT(DISTINCT instance) FROM " +
                          schema_v3_test::table_name("info_pmc")),
              "1000");
}

TEST_F(api_v2_break_test, a_counter_with_a_location_is_not_the_counter_without_one)
{
    start();
    const auto gpu = register_gpu(writer());
    writer().register_pmc_info(counter(gpu, std::nullopt));
    writer().register_pmc_info(counter(gpu, at_instance(0)));
    flush_and_open();
    EXPECT_EQ(count_rows("info_pmc"), "2");
}

TEST_F(api_v2_break_test, a_location_that_differs_in_one_dimension_is_another_counter)
{
    start();
    const auto gpu = register_gpu(writer());
    for(int dimension = 0; dimension < 4; ++dimension)
    {
        auto location                     = at_instance(1);
        (dimension == 0   ? location.xcc
         : dimension == 1 ? location.shader_engine
         : dimension == 2 ? location.shader_array
                          : location.wgp) = 1;
        writer().register_pmc_info(counter(gpu, location));
    }
    writer().register_pmc_info(counter(gpu, at_instance(1)));
    flush_and_open();
    EXPECT_EQ(count_rows("info_pmc"), "5");
}

TEST_F(api_v2_break_test, a_reading_goes_to_the_counter_at_its_location)
{
    start();
    const auto gpu = register_gpu(writer());
    for(size_t i = 1; i <= 3; ++i)
    {
        const auto pmc = counter(gpu, at_instance(i));
        writer().register_pmc_info(pmc);
        writer().insert_pmc_event_data(reading_with_event(static_cast<double>(i) * 10),
                                       pmc.unique_id);
    }
    flush_and_open();
    // Reading 10 belongs to instance 1, 20 to instance 2, 30 to instance 3.
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " +
                          schema_v3_test::table_name("pmc_event") + " e JOIN " +
                          schema_v3_test::table_name("info_pmc") +
                          " p ON p.id = e.pmc_id WHERE e.value = p.instance * 10"),
              "3");
}

TEST_F(api_v2_break_test,
       a_reading_of_a_counter_with_a_location_but_no_event_leaves_no_row)
{
    start();
    const auto gpu = register_gpu(writer());
    const auto pmc = counter(gpu, at_instance(1));
    writer().register_pmc_info(pmc);

    auto reading = reading_with_event();
    reading.event.reset();
    EXPECT_THROW(writer().insert_pmc_event_data(reading, pmc.unique_id),
                 std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("pmc_event"), "0");
    EXPECT_EQ(count_rows("event"), "0");
    EXPECT_EQ(count_rows("sample"), "0");
}

TEST_F(api_v2_break_test, a_reading_of_a_location_that_was_never_registered_is_rejected)
{
    start();
    const auto gpu = register_gpu(writer());
    writer().register_pmc_info(counter(gpu, at_instance(1)));
    EXPECT_ANY_THROW(writer().insert_pmc_event_data(
        reading_with_event(), counter(gpu, at_instance(2)).unique_id));
    EXPECT_ANY_THROW(writer().insert_pmc_event_data(
        reading_with_event(), counter(gpu, std::nullopt).unique_id));
}

// BUG: size_t max is stored as -1.
TEST_F(api_v2_break_test,
       DISABLED_a_location_above_the_int64_range_does_not_wrap_to_negative)
{
    start();
    const auto gpu = register_gpu(writer());
    try
    {
        writer().register_pmc_info(
            counter(gpu, at_instance(std::numeric_limits<size_t>::max())));
    } catch(const std::exception&)
    {
        return;  // rejected
    }
    flush_and_open();
    EXPECT_GE(std::stoll(db().scalar("SELECT instance FROM " +
                                     schema_v3_test::table_name("info_pmc"))),
              0);
}

// ---- the parent of an event (API v2) ------------------------------------------------

region_data_t
region_with_parent(std::optional<size_t> parent, std::string_view name = "r")
{
    region_data_t region;
    region.name                   = name;
    region.event                  = event_data_t{};
    region.event->parent_event_id = parent;
    return region;
}

TEST_F(api_v2_break_test, a_parent_that_was_not_inserted_yet_is_rejected)
{
    start();
    EXPECT_THROW(writer().insert_region_data(region_with_parent(0), env()),
                 std::runtime_error);
    EXPECT_THROW(writer().insert_region_data(region_with_parent(1), env()),
                 std::runtime_error);
    EXPECT_THROW(writer().insert_region_data(
                     region_with_parent(std::numeric_limits<size_t>::max()), env()),
                 std::runtime_error);
}

TEST_F(api_v2_break_test, an_event_cannot_be_its_own_parent)
{
    start();
    // The next event is event 0, so parent 0 is the event itself.
    EXPECT_THROW(writer().insert_region_data(region_with_parent(0), env()),
                 std::runtime_error);
    writer().insert_region_data(region_with_parent(std::nullopt), env());  // event 0
    // The next event is event 1.
    EXPECT_THROW(writer().insert_region_data(region_with_parent(1), env()),
                 std::runtime_error);
}

TEST_F(api_v2_break_test, a_rejected_parent_leaves_no_row_and_no_gap_in_the_event_numbers)
{
    start();
    EXPECT_THROW(writer().insert_region_data(region_with_parent(7, "rejected"), env()),
                 std::runtime_error);
    writer().insert_region_data(region_with_parent(std::nullopt), env());
    writer().insert_region_data(region_with_parent(0), env());
    flush_and_open();
    EXPECT_EQ(count_rows("region"), "2");
    EXPECT_EQ(count_rows("event"), "2");
    EXPECT_EQ(db().scalar("SELECT MIN(id) || ',' || MAX(id) FROM " +
                          schema_v3_test::table_name("event")),
              "0,1");
    expect_file_is_consistent();
}

// BUG: The name of the rejected region stays in the writer's string registry, but its row
// is rolled back. The next region with that name refers to a string row that does not
// exist.
TEST_F(api_v2_break_test, DISABLED_a_name_of_a_rejected_region_is_usable_by_the_next_one)
{
    start();
    EXPECT_THROW(writer().insert_region_data(region_with_parent(7, "shared"), env()),
                 std::runtime_error);
    writer().insert_region_data(region_with_parent(std::nullopt, "shared"), env());
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT s.string FROM " + schema_v3_test::table_name("region") +
                          " r LEFT JOIN " + schema_v3_test::table_name("string") +
                          " s ON s.id = r.name_id"),
              "shared");
    expect_file_is_consistent();
}

TEST_F(api_v2_break_test, a_rejected_parent_leaves_no_argument_and_no_sample)
{
    start();
    auto       region = region_with_parent(5);
    arg_data_t arg;
    arg.type = "int";
    arg.name = "a";
    region.args.push_back(arg);
    EXPECT_THROW(writer().insert_region_data(region, env()), std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("arg"), "0");
    EXPECT_EQ(count_rows("sample"), "0");
    EXPECT_EQ(count_rows("region"), "0");
}

TEST_F(api_v2_break_test, the_event_of_a_counter_reading_can_be_a_parent)
{
    start();
    const auto gpu = register_gpu(writer());
    const auto pmc = counter(gpu, std::nullopt);
    writer().register_pmc_info(pmc);
    writer().insert_pmc_event_data(reading_with_event(), pmc.unique_id);  // event 0
    writer().insert_region_data(region_with_parent(0), env());            // event 1
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT parent_id FROM " + schema_v3_test::table_name("event") +
                          " WHERE id = 1"),
              "0");
    expect_file_is_consistent();
}

TEST_F(api_v2_break_test, a_reading_with_a_parent_that_does_not_exist_leaves_no_row)
{
    start();
    const auto gpu = register_gpu(writer());
    const auto pmc = counter(gpu, std::nullopt);
    writer().register_pmc_info(pmc);
    auto reading                   = reading_with_event();
    reading.event->parent_event_id = 9;
    EXPECT_THROW(writer().insert_pmc_event_data(reading, pmc.unique_id),
                 std::runtime_error);
    flush_and_open();
    EXPECT_EQ(count_rows("pmc_event"), "0");
    EXPECT_EQ(count_rows("event"), "0");
}

TEST_F(api_v2_break_test, ten_thousand_children_of_one_parent_are_stored)
{
    start();
    writer().insert_region_data(region_with_parent(std::nullopt), env());
    for(size_t i = 0; i < 10000; ++i)
    {
        writer().insert_region_data(region_with_parent(0), env());
    }
    flush_and_open();
    EXPECT_EQ(db().scalar("SELECT COUNT(*) FROM " + schema_v3_test::table_name("event") +
                          " WHERE parent_id = 0"),
              "10000");
    expect_file_is_consistent();
}

// ---- the calls that API v2 has too ---------------------------------------------------

TEST_F(api_v2_break_test, a_call_that_is_rejected_each_time_harms_nothing)
{
    start();
    // The kernel symbol of the dispatch is not registered, so each call is rejected.
    kernel_dispatch_data_t dispatch;
    dispatch.kernel_symbol_id = 999;
    for(int i = 0; i < 1000; ++i)
    {
        EXPECT_THROW(writer().insert_kernel_dispatch_data(dispatch, env()),
                     std::runtime_error);
        EXPECT_THROW(writer().insert_memory_copy_data(memory_copy_data_t{}, env()),
                     std::runtime_error);
    }
    writer().insert_region_data(region_with_parent(std::nullopt), env());
    flush_and_open();
    EXPECT_EQ(count_rows("kernel_dispatch"), "0");
    EXPECT_EQ(count_rows("memory_copy"), "0");
    EXPECT_EQ(count_rows("region"), "1");
    expect_file_is_consistent();
}

TEST_F(api_v2_break_test, a_storage_of_api_v1_is_not_taken_by_the_writer_of_api_v2)
{
    auto storage = std::make_unique<storage_t>(m_path, k_uuid, api_version::v1);
    EXPECT_THROW((writer_v2_t{ std::move(storage) }), std::invalid_argument);
}

TEST_F(api_v2_break_test, a_null_storage_is_rejected)
{
    EXPECT_THROW((writer_v2_t{ std::unique_ptr<storage_t>{} }), std::invalid_argument);
}

// BUG: The writer has no lock. Concurrent inserts crash it (SIGSEGV).
TEST_F(api_v2_break_test, DISABLED_eight_threads_inserting_together_lose_no_record)
{
    start();
    constexpr size_t    k_threads = 8;
    constexpr size_t    k_each    = 2000;
    std::atomic<size_t> failures{ 0 };

    std::vector<std::thread> threads;
    for(size_t t = 0; t < k_threads; ++t)
    {
        threads.emplace_back([&, t] {
            for(size_t i = 0; i < k_each; ++i)
            {
                try
                {
                    region_data_t region;
                    region.name            = "region";
                    region.start_timestamp = t * k_each + i;
                    region.event           = event_data_t{};
                    writer().insert_region_data(region, env());
                } catch(const std::exception&)
                {
                    ++failures;
                }
            }
        });
    }
    for(auto& thread : threads)
        thread.join();

    EXPECT_EQ(failures.load(), 0U);
    flush_and_open();
    EXPECT_EQ(count_rows("region"), std::to_string(k_threads * k_each));
    EXPECT_EQ(db().scalar("SELECT COUNT(DISTINCT id) FROM " +
                          schema_v3_test::table_name("region")),
              std::to_string(k_threads * k_each));
    expect_file_is_consistent();
}

}  // namespace
