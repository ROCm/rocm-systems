// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Client view of API v2 through the flat header. The writer of API v2 is written for the
// structs that differ from API v1: region_data (event parent_event_id), pmc_info (the
// location of the counter) and pmc_event_data (no location). Each test reads the file
// back with plain SQLite.

#include "profiler-hub/cpp/writer/writer_v1.hpp"
#include "profiler-hub/cpp/writer/writer_v2.hpp"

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
using namespace profiler_hub::api::v2;

constexpr const char* k_uuid = "flatv2uuid";

class api_v2_flat_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        m_path           = (std::filesystem::temp_directory_path() /
                  (std::string{ "api_v2_flat_" } + info->name() + ".db"))
                     .string();
        std::filesystem::remove(m_path);
    }

    void TearDown() override { std::filesystem::remove(m_path); }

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

    [[nodiscard]] std::unique_ptr<writer_t<api_version::v2>> open_writer() const
    {
        return std::make_unique<writer_t<api_version::v2>>(
            std::make_unique<storage_t>(m_path, k_uuid, api_version::v2),
            api_v2);
    }

    std::string m_path;
};

// What a record needs before it can be inserted: a node, a process, a thread, a track and
// an agent.
struct scene_t
{
    trace_environment_t env;
    agent_info_t        agent;
    track_info_t        track;
};

scene_t
register_scene(writer_t<api_version::v2>& writer)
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

    scene.env.node_id    = 1;
    scene.env.process_id = 100;
    scene.env.thread_id  = 200;
    scene.env.agent_id   = scene.agent.unique_id;
    return scene;
}

region_data_t
make_region(const std::string& name, std::optional<size_t> parent_event_id = std::nullopt)
{
    region_data_t region;
    region.name            = name;
    region.start_timestamp = 1000;
    region.end_timestamp   = 2000;
    region.event           = event_data_t{};
    region.event->parent_event_id = parent_event_id;
    return region;
}

pmc_info_t
make_pmc(const scene_t& scene, std::optional<pmc_location_t> location = std::nullopt)
{
    pmc_info_t pmc;
    pmc.unique_id.name     = "GRBM_COUNT";
    pmc.unique_id.agent_id = scene.agent.unique_id;
    pmc.unique_id.location = location;
    pmc.symbol             = "GRBM_COUNT";
    pmc.node_id            = 1;
    pmc.process_id         = 100;
    return pmc;
}

pmc_event_data_t
make_pmc_event(const scene_t& scene, bool with_event = true)
{
    pmc_event_data_t pmc_event;
    pmc_event.value            = 3.5;
    pmc_event.sample.timestamp = 9000;
    pmc_event.sample.track     = scene.track;
    if(with_event) pmc_event.event = event_data_t{};
    return pmc_event;
}

TEST_F(api_v2_flat_test, writer_type_follows_the_tag)
{
    using deduced = decltype(writer_t{ std::string{}, std::string{}, api_v2 });
    static_assert(std::is_same_v<deduced, writer_t<api_version::v2>>);
    static_assert(std::is_same_v<deduced::region_data_t, api::v2::region_data_t>);
    static_assert(std::is_same_v<deduced::pmc_info_t, api::v2::pmc_info_t>);
}

// The checks are in templates, so a deleted overload is a failed check, not an error.
template <typename Writer, typename Data>
concept takes_region = requires(Writer& w, Data d, trace_environment_t e) {
    w.insert_region_data(d, e);
};

template <typename Writer, typename Data>
concept takes_pmc_info = requires(Writer& w, Data d) { w.register_pmc_info(d); };

template <typename Writer, typename Data>
concept takes_pmc_event = requires(Writer& w, Data d, pmc_info_unique_id_t u) {
    w.insert_pmc_event_data(d, u);
};

TEST_F(api_v2_flat_test, a_struct_of_api_v1_is_a_compile_error)
{
    using writer = writer_t<api_version::v2>;
    static_assert(takes_region<writer, api::v2::region_data_t>);
    static_assert(!takes_region<writer, api::v1::region_data_t>);
    static_assert(takes_pmc_info<writer, api::v2::pmc_info_t>);
    static_assert(!takes_pmc_info<writer, api::v1::pmc_info_t>);
    static_assert(takes_pmc_event<writer, api::v2::pmc_event_data_t>);
    static_assert(!takes_pmc_event<writer, api::v1::pmc_event_data_t>);
    SUCCEED();
}

TEST_F(api_v2_flat_test, a_region_event_stores_its_parent)
{
    {
        auto       writer = open_writer();
        const auto scene  = register_scene(*writer);

        writer->insert_region_data(make_region("parent"), scene.env);  // event 0
        writer->insert_region_data(make_region("child", 0), scene.env);  // event 1
        writer->flush_in_memory_data_to_disk();
    }

    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("event")), 2);
    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("event") +
                        " WHERE id = 0 AND parent_id IS NULL"),
              1);
    EXPECT_EQ(query_int("SELECT parent_id FROM " + table("event") + " WHERE id = 1"), 0);
}

TEST_F(api_v2_flat_test, a_parent_that_was_not_inserted_is_rejected_and_takes_no_row)
{
    {
        auto       writer = open_writer();
        const auto scene  = register_scene(*writer);

        // No event exists yet, and the event is its own number, so neither can be a parent.
        EXPECT_THROW(writer->insert_region_data(make_region("a", 0), scene.env),
                     std::runtime_error);
        EXPECT_THROW(writer->insert_region_data(make_region("b", 5), scene.env),
                     std::runtime_error);

        // The rejected calls did not use an event number.
        writer->insert_region_data(make_region("ok"), scene.env);
        writer->flush_in_memory_data_to_disk();
    }

    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("event")), 1);
    EXPECT_EQ(query_int("SELECT MIN(id) FROM " + table("event")), 0);
    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("region")), 1);
}

TEST_F(api_v2_flat_test, the_location_is_stored_on_the_counter)
{
    {
        auto       writer = open_writer();
        const auto scene  = register_scene(*writer);

        pmc_location_t location;
        location.xcc           = 2;
        location.shader_engine = 3;
        location.shader_array  = 4;
        location.wgp           = 5;
        location.instance      = 6;

        writer->register_pmc_info(make_pmc(scene, location));
        writer->register_pmc_info(make_pmc(scene));  // same name, no location
        writer->flush_in_memory_data_to_disk();
    }

    // The same name with another location is another counter.
    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("info_pmc")), 2);
    EXPECT_EQ(query_int("SELECT xcc FROM " + table("info_pmc") + " WHERE instance = 6"), 2);
    EXPECT_EQ(query_int("SELECT shader_engine FROM " + table("info_pmc") +
                        " WHERE instance = 6"),
              3);
    EXPECT_EQ(query_int("SELECT shader_array FROM " + table("info_pmc") +
                        " WHERE instance = 6"),
              4);
    EXPECT_EQ(query_int("SELECT wgp FROM " + table("info_pmc") + " WHERE instance = 6"), 5);
    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("info_pmc") +
                        " WHERE xcc IS NULL AND shader_engine IS NULL AND "
                        "shader_array IS NULL AND wgp IS NULL AND instance IS NULL"),
              1);
}

TEST_F(api_v2_flat_test, the_reading_has_no_location_columns)
{
    {
        auto writer = open_writer();
        writer->flush_in_memory_data_to_disk();
    }

    for(const char* column : { "xcc", "shader_engine", "instance" })
    {
        EXPECT_EQ(query_int("SELECT COUNT(*) FROM pragma_table_info('" +
                            table("pmc_event") + "') WHERE name = '" + column + "'"),
                  0)
            << column;
    }
}

TEST_F(api_v2_flat_test, a_counter_with_a_location_gives_an_spm_reading)
{
    {
        auto       writer = open_writer();
        const auto scene  = register_scene(*writer);

        pmc_location_t location;
        location.instance = 1;
        const auto spm    = make_pmc(scene, location);
        auto       plain  = make_pmc(scene);
        plain.unique_id.name = "SQ_WAVES";
        writer->register_pmc_info(spm);
        writer->register_pmc_info(plain);

        writer->insert_pmc_event_data(make_pmc_event(scene), spm.unique_id);
        writer->insert_pmc_event_data(make_pmc_event(scene), plain.unique_id);

        // An SPM reading is linked to its sample, so it needs an event.
        EXPECT_THROW(
            writer->insert_pmc_event_data(make_pmc_event(scene, false), spm.unique_id),
            std::runtime_error);
        writer->flush_in_memory_data_to_disk();
    }

    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("pmc_event")), 2);
    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("pmc_event") +
                        " WHERE sample_id IS NOT NULL"),
              1);
    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("pmc_event") +
                        " WHERE sample_id IS NULL"),
              1);
    // The linked sample is the one of the reading's event.
    EXPECT_EQ(query_int("SELECT COUNT(*) FROM " + table("pmc_event") + " e JOIN " +
                        table("sample") +
                        " s ON s.id = e.sample_id AND s.event_id = e.event_id"),
              1);
}

TEST_F(api_v2_flat_test, an_unregistered_counter_is_rejected)
{
    auto       writer = open_writer();
    const auto scene  = register_scene(*writer);
    EXPECT_THROW(writer->insert_pmc_event_data(make_pmc_event(scene),
                                               make_pmc(scene).unique_id),
                 std::exception);

    // Registered without a location, so the same counter with a location is not it.
    writer->register_pmc_info(make_pmc(scene));
    pmc_location_t location;
    location.instance = 1;
    EXPECT_THROW(writer->insert_pmc_event_data(make_pmc_event(scene),
                                               make_pmc(scene, location).unique_id),
                 std::exception);
}

TEST_F(api_v2_flat_test, the_writer_checks_the_schema_of_a_storage)
{
    auto reject = [this](api_version api, auto tag) {
        auto storage = std::make_unique<storage_t>(m_path, k_uuid, api);
        EXPECT_THROW((writer_t{ std::move(storage), tag }), std::invalid_argument);
        std::filesystem::remove(m_path);
    };
    reject(api_version::v1, api_v2);
    reject(api_version::v2, api_v1);
}

TEST_F(api_v2_flat_test, a_struct_that_is_not_written_yet_throws)
{
    auto       writer = open_writer();
    const auto scene  = register_scene(*writer);
    EXPECT_THROW(writer->insert_kernel_dispatch_data(kernel_dispatch_data_t{}, scene.env),
                 std::logic_error);
    EXPECT_THROW(writer->insert_memory_copy_data(memory_copy_data_t{}, scene.env),
                 std::logic_error);
}

}  // namespace
