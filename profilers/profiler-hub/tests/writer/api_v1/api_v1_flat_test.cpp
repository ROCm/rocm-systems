// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Client view of API v1 through the flat header: one include, short struct names, and the
// writer made from a storage of API v1. The file is read back with plain SQLite.

#include "profiler-hub/cpp/writer/writer_v1.hpp"

#include <gtest/gtest.h>
#include <sqlite3.h>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace
{

using namespace profiler_hub;
using namespace profiler_hub::api::v1;

constexpr const char* k_uuid = "flatv1uuid";

class api_v1_flat_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        m_path           = (std::filesystem::temp_directory_path() /
                  (std::string{ "api_v1_flat_" } + info->name() + ".db"))
                     .string();
        std::filesystem::remove(m_path);
    }

    void TearDown() override { std::filesystem::remove(m_path); }

    // Number of rows in the table rocpd_<name>_<uuid>, read with plain SQLite.
    [[nodiscard]] int rows(const std::string& name) const
    {
        sqlite3* db = nullptr;
        EXPECT_EQ(sqlite3_open_v2(m_path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr),
                  SQLITE_OK);
        const std::string sql =
            "SELECT COUNT(*) FROM rocpd_" + name + "_" + std::string{ k_uuid };
        sqlite3_stmt* stmt = nullptr;
        EXPECT_EQ(sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr), SQLITE_OK);
        int count = -1;
        if(sqlite3_step(stmt) == SQLITE_ROW) count = sqlite3_column_int(stmt, 0);
        sqlite3_finalize(stmt);
        sqlite3_close(db);
        return count;
    }

    // First column of the first row of `sql`, read with plain SQLite. -1 when no row.
    [[nodiscard]] long long query_int(const std::string& sql) const
    {
        sqlite3* db = nullptr;
        EXPECT_EQ(sqlite3_open_v2(m_path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr),
                  SQLITE_OK);
        sqlite3_stmt* stmt = nullptr;
        EXPECT_EQ(sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr), SQLITE_OK);
        long long value = -1;
        if(sqlite3_step(stmt) == SQLITE_ROW) value = sqlite3_column_int64(stmt, 0);
        sqlite3_finalize(stmt);
        sqlite3_close(db);
        return value;
    }

    [[nodiscard]] static std::string table(const std::string& name)
    {
        return "rocpd_" + name + "_" + std::string{ k_uuid };
    }

    std::string m_path;
};

// Everything a record needs before it can be inserted: a node, a process, a thread, a
// track, an agent, a queue, a stream, a code object and a kernel symbol.
struct scene_t
{
    trace_environment_t  env;
    agent_info_t         agent;
    track_info_t         track;
    kernel_symbol_info_t kernel_symbol;
};

scene_t
register_scene(writer_t<api_version::v1>& writer)
{
    scene_t scene;

    writer.register_node_info(node_info_t{ 1, 42, "machine-1" });

    process_info_t process;
    process.pid     = 100;
    process.node_id = 1;
    writer.register_process_info(process);

    thread_info_t thread;
    thread.thread_id  = 200;
    thread.node_id    = 1;
    thread.process_id = 100;
    writer.register_thread_info(thread);

    scene.track.node_id    = 1;
    scene.track.process_id = 100;
    scene.track.thread_id  = 200;
    writer.register_track_info(scene.track);

    scene.agent.unique_id.agent_type = "GPU";
    scene.agent.unique_id.type_index = 0;
    scene.agent.node_id              = 1;
    scene.agent.process_id           = 100;
    writer.register_agent_info(scene.agent);

    queue_info_t queue;
    queue.queue_id   = 30;
    queue.node_id    = 1;
    queue.process_id = 100;
    writer.register_queue_info(queue);

    stream_info_t stream;
    stream.stream_id  = 40;
    stream.node_id    = 1;
    stream.process_id = 100;
    writer.register_stream_info(stream);

    code_object_info_t code_object;
    code_object.id         = 10;
    code_object.node_id    = 1;
    code_object.process_id = 100;
    writer.register_code_object_info(code_object);

    scene.kernel_symbol.id          = 20;
    scene.kernel_symbol.node_id     = 1;
    scene.kernel_symbol.process_id  = 100;
    scene.kernel_symbol.code_obj_id = code_object.id;
    writer.register_kernel_symbol_info(scene.kernel_symbol);

    scene.env.node_id    = 1;
    scene.env.process_id = 100;
    scene.env.thread_id  = 200;
    scene.env.agent_id   = scene.agent.unique_id;
    scene.env.queue_id   = queue.queue_id;
    scene.env.stream_id  = stream.stream_id;
    return scene;
}

// A counter and its reading, with the SPM fields of schema 3.0.3.
pmc_info_t
make_pmc(const scene_t& scene)
{
    pmc_info_t pmc;
    pmc.unique_id.name     = "GRBM_COUNT";
    pmc.unique_id.agent_id = scene.agent.unique_id;
    pmc.symbol             = "GRBM_COUNT";
    pmc.node_id            = 1;
    pmc.process_id         = 100;
    return pmc;
}

pmc_event_data_t
make_pmc_event(const scene_t& scene)
{
    pmc_event_data_t pmc_event;
    pmc_event.value            = 3.5;
    pmc_event.sample.timestamp = 9000;
    pmc_event.sample.track     = scene.track;
    pmc_event.event            = event_data_t{};
    return pmc_event;
}

TEST_F(api_v1_flat_test, writer_type_follows_the_storage_pointer)
{
    // A storage pointer gives a writer of API v1.
    using deduced = decltype(writer_t{ std::declval<std::unique_ptr<storage_t>>() });
    static_assert(std::is_same_v<deduced, writer_t<api_version::v1>>);

    // The short names are the structs of API v1.
    static_assert(
        std::is_same_v<kernel_dispatch_data_t, api::v1::kernel_dispatch_data_t>);
    static_assert(
        std::is_same_v<deduced::kernel_dispatch_data_t, kernel_dispatch_data_t>);
}

TEST_F(api_v1_flat_test, writes_every_v1_operation)
{
    {
        writer_t writer{ std::make_unique<storage_t>(m_path, k_uuid, api_version::v1) };
        const auto  scene         = register_scene(writer);
        const auto& env           = scene.env;
        const auto& kernel_symbol = scene.kernel_symbol;

        event_data_t event;
        event.stack_id = 1;

        // No type name: the writer's own parameter type is the API v1 struct.
        region_data_t region;
        region.name            = "region-a";
        region.start_timestamp = 1000;
        region.end_timestamp   = 2000;
        region.event           = event;
        writer.insert_region_data(region, env);

        kernel_dispatch_data_t kernel;
        kernel.kernel_symbol_id = kernel_symbol.id;
        kernel.start_timestamp  = 3000;
        kernel.end_timestamp    = 3500;
        kernel.name             = "kernel-k";
        kernel.event            = event_data_t{};
        writer.insert_kernel_dispatch_data(kernel, env);

        memory_copy_data_t copy;
        copy.name            = "copy-c";
        copy.region_name     = "copy-c";
        copy.start_timestamp = 7000;
        copy.end_timestamp   = 7500;
        copy.size            = 64;
        copy.event           = event_data_t{};
        writer.insert_memory_copy_data(copy, env);

        memory_alloc_data_t alloc;
        alloc.type            = "ALLOC";
        alloc.level           = "REAL";
        alloc.start_timestamp = 8000;
        alloc.end_timestamp   = 8100;
        alloc.address         = 4096;
        alloc.size            = 128;
        alloc.event           = event_data_t{};
        writer.insert_memory_alloc_data(alloc, env);

        const auto pmc = make_pmc(scene);
        writer.register_pmc_info(pmc);

        writer.insert_pmc_event_data(make_pmc_event(scene), pmc.unique_id);

        writer.flush_in_memory_data_to_disk();
    }

    EXPECT_EQ(rows("region"), 1);
    EXPECT_EQ(rows("kernel_dispatch"), 1);
    EXPECT_EQ(rows("memory_copy"), 1);
    EXPECT_EQ(rows("memory_allocate"), 1);
    EXPECT_EQ(rows("info_pmc"), 1);
    EXPECT_EQ(rows("pmc_event"), 1);
}

TEST_F(api_v1_flat_test, writer_rejects_a_storage_of_api_v2)
{
    auto storage = std::make_unique<storage_t>(m_path, k_uuid, api_version::v2);
    EXPECT_THROW((writer_t{ std::move(storage) }), std::invalid_argument);
}

std::unique_ptr<writer_t<api_version::v1>>
open_writer(const std::string& path)
{
    return std::make_unique<writer_t<api_version::v1>>(
        std::make_unique<storage_t>(path, k_uuid, api_version::v1));
}

TEST_F(api_v1_flat_test, schema_3_0_4_stores_every_field_of_the_super_struct)
{
    {
        auto       writer = open_writer(m_path);
        const auto scene  = register_scene(*writer);

        // 3.0.2: graph ids on kernel dispatch and memory copy, and the graph launch.
        kernel_dispatch_data_t kernel;
        kernel.kernel_symbol_id = scene.kernel_symbol.id;
        kernel.start_timestamp  = 3000;
        kernel.end_timestamp    = 3500;
        kernel.graph_exec_id    = 7;
        kernel.graph_node_id    = 8;
        kernel.event            = event_data_t{};
        writer->insert_kernel_dispatch_data(kernel, scene.env);

        memory_copy_data_t copy;
        copy.name          = "copy-c";
        copy.region_name   = "copy-c";
        copy.size          = 64;
        copy.graph_exec_id = 9;
        copy.graph_node_id = 10;
        copy.event         = event_data_t{};
        writer->insert_memory_copy_data(copy, scene.env);

        graph_launch_data_t launch;
        launch.start_timestamp       = 4000;
        launch.end_timestamp         = 4500;
        launch.graph_exec_id         = 7;
        launch.kernel_dispatch_count = 3;
        launch.event                 = event_data_t{};
        writer->insert_graph_launch_data(launch, scene.env);

        // 3.0.3: spm_support on the counter, and the location of an SPM reading.
        auto pmc        = make_pmc(scene);
        pmc.spm_support = 1;
        writer->register_pmc_info(pmc);

        auto pmc_event          = make_pmc_event(scene);
        pmc_event.xcc           = 2;
        pmc_event.shader_engine = 3;
        pmc_event.instance      = 4;
        writer->insert_pmc_event_data(pmc_event, pmc.unique_id);

        // A plain PMC event on the same schema keeps sample_id and the location NULL.
        writer->insert_pmc_event_data(make_pmc_event(scene), pmc.unique_id);

        // 3.0.4: the HIP event.
        hip_event_data_t hip_event;
        hip_event.name             = "hipEventRecord";
        hip_event.start_timestamp  = 5000;
        hip_event.end_timestamp    = 5100;
        hip_event.hip_event_handle = 0xabc;
        hip_event.source_queue_id  = 30;
        hip_event.event            = event_data_t{};
        writer->insert_hip_event_data(hip_event, scene.env);

        writer->flush_in_memory_data_to_disk();
    }

    EXPECT_EQ(query_int("SELECT graph_exec_id FROM " + table("kernel_dispatch")), 7);
    EXPECT_EQ(query_int("SELECT graph_node_id FROM " + table("kernel_dispatch")), 8);
    EXPECT_EQ(query_int("SELECT graph_exec_id FROM " + table("memory_copy")), 9);
    EXPECT_EQ(query_int("SELECT graph_node_id FROM " + table("memory_copy")), 10);

    EXPECT_EQ(rows("graph_launch"), 1);
    EXPECT_EQ(query_int("SELECT graph_exec_id FROM " + table("graph_launch")), 7);
    EXPECT_EQ(query_int("SELECT kernel_dispatch_count FROM " + table("graph_launch")), 3);
    EXPECT_EQ(query_int("SELECT start FROM " + table("graph_launch")), 4000);

    EXPECT_EQ(query_int("SELECT spm_support FROM " + table("info_pmc")), 1);
    EXPECT_EQ(rows("pmc_event"), 2);
    EXPECT_EQ(
        query_int("SELECT xcc FROM " + table("pmc_event") + " WHERE xcc IS NOT NULL"), 2);
    EXPECT_EQ(query_int("SELECT shader_engine FROM " + table("pmc_event") +
                        " WHERE xcc IS NOT NULL"),
              3);
    EXPECT_EQ(query_int("SELECT instance FROM " + table("pmc_event") +
                        " WHERE xcc IS NOT NULL"),
              4);
    // Only the SPM reading points at a sample row.
    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("pmc_event") +
                        " WHERE sample_id IS NOT NULL"),
              1);
    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("pmc_event") +
                        " WHERE xcc IS NULL AND sample_id IS NULL"),
              1);

    EXPECT_EQ(rows("hip_event"), 1);
    EXPECT_EQ(query_int("SELECT hip_event_handle FROM " + table("hip_event")), 0xabc);
    // source_queue_id is the row id of the queue, not the id the client chose.
    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("hip_event") +
                        " WHERE source_queue_id = (SELECT id FROM " +
                        table("info_queue") + ")"),
              1);
    EXPECT_EQ(query_int("SELECT start FROM " + table("hip_event")), 5000);
}

}  // namespace
