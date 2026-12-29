// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "profiler-hub/cpp/reader.hpp"
#include "profiler-hub/cpp/storage.hpp"
#include "profiler-hub/cpp/writer/writer.hpp"

#include "trace_fixtures.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace
{

using namespace profiler_hub;

class reader_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
        m_db_path             = (std::filesystem::temp_directory_path() /
                     (std::string{ "reader_test_" } + test_info->name() + ".db"))
                        .string();
        std::filesystem::remove(m_db_path);
    }

    void TearDown() override { std::filesystem::remove(m_db_path); }

    [[nodiscard]] std::unique_ptr<writer_t> make_writer() const
    {
        return std::make_unique<writer_t>(m_db_path);
    }

    [[nodiscard]] std::unique_ptr<reader_t> make_reader() const
    {
        return std::make_unique<reader_t>(std::make_unique<storage_t>(m_db_path, m_uuid));
    }

    [[nodiscard]] std::unique_ptr<reader_t> make_trace_reader() const
    {
        // The v1 writer generates the trace uuid, so read it from the trace.
        const auto uuid = profiler_hub::test::read_trace_table_uuid(m_db_path);
        return std::make_unique<reader_t>(std::make_unique<storage_t>(m_db_path, uuid));
    }

    static void register_node_and_process(writer_t&                  writer,
                                          writer_types::node_id_t    node_id = 1,
                                          writer_types::process_id_t pid     = 100)
    {
        writer_types::node_info_t node_info;
        node_info.node_id    = node_id;
        node_info.hash       = 42;
        node_info.machine_id = "machine-1";
        writer.register_node_info(node_info);

        writer_types::process_info_t process_info;
        process_info.pid     = pid;
        process_info.node_id = node_id;
        writer.register_process_info(process_info);
    }

    [[nodiscard]] static reader_types::track_info_ptr_t find_pmc_track(
        const std::vector<reader_types::track_info_ptr_t>& tracks)
    {
        const auto it =
            std::ranges::find_if(tracks, [](const reader_types::track_info_ptr_t& track) {
                return track->category == reader_types::track_kind_t::pmc_agent;
            });
        return it == tracks.end() ? nullptr : *it;
    }

    static void seed_pmc_samples(writer_t&                  writer,
                                 std::string_view           counter_name,
                                 const std::vector<double>& values)
    {
        const writer_types::node_info_t node_info{ 1, 42, "machine-1" };
        writer.register_node_info(node_info);

        writer_types::process_info_t process_info;
        process_info.pid     = 100;
        process_info.node_id = 1;
        writer.register_process_info(process_info);

        writer_types::agent_info_t agent_info;
        agent_info.unique_id.agent_type = "GPU";
        agent_info.unique_id.type_index = 0;
        agent_info.uuid                 = 456;
        agent_info.node_id              = 1;
        agent_info.process_id           = 100;
        writer.register_agent_info(agent_info);

        writer_types::pmc_info_t pmc_info;
        pmc_info.unique_id.name     = counter_name;
        pmc_info.unique_id.agent_id = agent_info.unique_id;
        pmc_info.symbol             = counter_name;
        pmc_info.node_id            = 1;
        pmc_info.process_id         = 100;
        writer.register_pmc_info(pmc_info);

        writer_types::track_info_t track_info;
        track_info.name       = "counter-track";
        track_info.node_id    = 1;
        track_info.process_id = 100;
        writer.register_track_info(track_info);

        size_t timestamp = 1000;
        for(const double value : values)
        {
            writer_types::pmc_event_data_t pmc_event_data;
            pmc_event_data.event.emplace();
            pmc_event_data.value            = value;
            pmc_event_data.sample.timestamp = timestamp;
            pmc_event_data.sample.track     = track_info;
            timestamp += 1000;
            writer.insert_pmc_event_data(pmc_event_data, pmc_info.unique_id);
        }
    }

    // Registers node/process/thread and inserts one region event with a call stack,
    // one arg, and a correlation stack_id, so the detail/property getters below have
    // real data to resolve.
    void seed_region_with_full_event(writer_t& writer) const
    {
        const writer_types::node_info_t node_info{ 1, 42, "machine-1" };
        writer.register_node_info(node_info);

        writer_types::process_info_t process_info;
        process_info.pid     = 100;
        process_info.node_id = 1;
        writer.register_process_info(process_info);

        writer_types::thread_info_t thread_info;
        thread_info.thread_id  = 200;
        thread_info.node_id    = 1;
        thread_info.process_id = 100;
        writer.register_thread_info(thread_info);

        writer_types::trace_environment_t trace_environment;
        trace_environment.node_id    = 1;
        trace_environment.process_id = 100;
        trace_environment.thread_id  = 200;

        writer_types::event_data_t event_data;
        event_data.stack_id = 1;

        writer_types::arg_data_t arg;
        arg.position = 0;
        arg.type     = "int";
        arg.name     = "x";
        arg.value    = "5";

        writer_types::region_data_t region_data;
        region_data.name            = "test-region";
        region_data.start_timestamp = 1000;
        region_data.end_timestamp   = 2000;
        region_data.event           = event_data;
        region_data.args.push_back(arg);
        writer.insert_region_data(region_data, trace_environment);
    }

    // Registers node/process/thread (same topology as seed_region_with_full_event)
    // and inserts two region events for that thread: one untagged (main), one
    // registered against a named track (sample) -- so get_all_tracks() should
    // split them into a "thread" track and a "thread_sample" track.
    void seed_region_with_main_and_sample_events(writer_t& writer) const
    {
        const writer_types::node_info_t node_info{ 1, 42, "machine-1" };
        writer.register_node_info(node_info);

        writer_types::process_info_t process_info;
        process_info.pid     = 100;
        process_info.node_id = 1;
        writer.register_process_info(process_info);

        writer_types::thread_info_t thread_info;
        thread_info.thread_id  = 200;
        thread_info.node_id    = 1;
        thread_info.process_id = 100;
        writer.register_thread_info(thread_info);

        writer_types::trace_environment_t trace_environment;
        trace_environment.node_id    = 1;
        trace_environment.process_id = 100;
        trace_environment.thread_id  = 200;

        writer_types::event_data_t main_event_data;
        main_event_data.stack_id = 1;

        writer_types::region_data_t main_region;
        main_region.name            = "main-region";
        main_region.start_timestamp = 1000;
        main_region.end_timestamp   = 2000;
        main_region.event           = main_event_data;
        writer.insert_region_data(main_region, trace_environment);

        writer_types::track_info_t track_info;
        track_info.name       = "my-track";
        track_info.node_id    = 1;
        track_info.process_id = 100;
        track_info.thread_id  = 200;
        writer.register_track_info(track_info);

        writer_types::trace_environment_t sample_environment = trace_environment;
        sample_environment.track_name                        = "my-track";

        writer_types::event_data_t sample_event_data;
        sample_event_data.stack_id = 2;

        writer_types::region_data_t sample_region;
        sample_region.name            = "sample-region";
        sample_region.start_timestamp = 3000;
        sample_region.end_timestamp   = 4000;
        sample_region.event           = sample_event_data;
        writer.insert_region_data(sample_region, sample_environment);
    }

    std::string m_db_path;
    // Embedded verbatim into unquoted SQL table names by insert_statements, so it
    // must be a valid identifier fragment - no hyphens.
    std::string m_uuid = "testuuid0000";
};

static constexpr writer_types::agent_unique_id_t gpu_0{ .agent_type = "GPU",
                                                        .type_index = 0 };

/** Needs register_node_and_process(). Code object 10 has kernel symbol 20. */
static void
register_gpu_and_kernel_symbol(writer_t& writer)
{
    writer.register_agent_info({ .unique_id = gpu_0, .node_id = 1, .process_id = 100 });
    writer.register_code_object_info({ .id = 10, .node_id = 1, .process_id = 100 });

    writer_types::kernel_symbol_info_t symbol;
    symbol.id           = 20;
    symbol.display_name = "kernel(int)";
    symbol.node_id      = 1;
    symbol.process_id   = 100;
    symbol.code_obj_id  = 10;
    writer.register_kernel_symbol_info(symbol);
}

TEST_F(reader_test, get_all_threads_is_readable_after_flush)
{
    auto writer = make_writer();

    const writer_types::node_info_t node_info{ 1, 42, "machine-1" };
    writer->register_node_info(node_info);

    writer_types::process_info_t process_info;
    process_info.pid     = 100;
    process_info.node_id = 1;
    writer->register_process_info(process_info);

    writer_types::thread_info_t thread_info;
    thread_info.thread_id  = 200;
    thread_info.node_id    = 1;
    thread_info.process_id = 100;
    writer->register_thread_info(thread_info);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader  = make_reader();
    auto threads = reader->get_all_threads();

    ASSERT_EQ(threads.size(), 1);
    EXPECT_EQ(threads[0]->thread_id, 200);
}

TEST_F(reader_test, get_events_for_track_returns_empty_for_null_track)
{
    auto writer = make_writer();
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    EXPECT_TRUE(reader->get_events_for_track(nullptr).empty());
}

TEST_F(reader_test, get_events_for_track_returns_events_for_track_with_data)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto tracks = reader->get_all_tracks();
    ASSERT_EQ(tracks.size(), 1);

    EXPECT_EQ(reader->get_events_for_track(tracks[0]).size(), 1);
}

TEST_F(reader_test, get_all_tracks_pmc_track_reports_min_max_sample_value)
{
    auto writer = make_writer();
    seed_pmc_samples(*writer, "device_temp", { 5.0, -2.5, 10.0 });
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_reader();
    const auto tracks = reader->get_all_tracks();

    const auto pmc_track = find_pmc_track(tracks);
    ASSERT_NE(pmc_track, nullptr);
    ASSERT_TRUE(pmc_track->value_range.has_value());
    EXPECT_DOUBLE_EQ(pmc_track->value_range->min, -2.5);
    EXPECT_DOUBLE_EQ(pmc_track->value_range->max, 10.0);
}

TEST_F(reader_test, get_all_tracks_pmc_track_single_sample_has_equal_min_max)
{
    auto writer = make_writer();
    seed_pmc_samples(*writer, "device_temp", { 42.0 });
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_reader();
    const auto tracks = reader->get_all_tracks();

    const auto pmc_track = find_pmc_track(tracks);
    ASSERT_NE(pmc_track, nullptr);
    ASSERT_TRUE(pmc_track->value_range.has_value());
    EXPECT_DOUBLE_EQ(pmc_track->value_range->min, 42.0);
    EXPECT_DOUBLE_EQ(pmc_track->value_range->max, 42.0);
}

TEST_F(reader_test, get_all_tracks_pmc_track_zero_values_is_valid_range)
{
    auto writer = make_writer();
    seed_pmc_samples(*writer, "device_busy_mm", { 0.0, 0.0, 0.0 });
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_reader();
    const auto tracks = reader->get_all_tracks();

    const auto pmc_track = find_pmc_track(tracks);
    ASSERT_NE(pmc_track, nullptr);
    ASSERT_TRUE(pmc_track->value_range.has_value());
    EXPECT_DOUBLE_EQ(pmc_track->value_range->min, 0.0);
    EXPECT_DOUBLE_EQ(pmc_track->value_range->max, 0.0);
}

TEST_F(reader_test, get_all_tracks_thread_track_has_no_value_range)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_reader();
    const auto tracks = reader->get_all_tracks();
    ASSERT_EQ(tracks.size(), 1);

    ASSERT_EQ(tracks[0]->category, reader_types::track_kind_t::thread);
    EXPECT_FALSE(tracks[0]->value_range.has_value());
}

TEST_F(reader_test, get_all_tracks_splits_main_and_sample_events)
{
    auto writer = make_writer();
    seed_region_with_main_and_sample_events(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto tracks = reader->get_all_tracks();
    ASSERT_EQ(tracks.size(), 2);

    reader_types::track_info_ptr_t main_track;
    reader_types::track_info_ptr_t sample_track;
    for(const auto& track : tracks)
    {
        if(track->category == reader_types::track_kind_t::thread)
        {
            main_track = track;
        }
        else if(track->category == reader_types::track_kind_t::thread_sample)
        {
            sample_track = track;
        }
    }
    ASSERT_TRUE(main_track);
    ASSERT_TRUE(sample_track);

    EXPECT_EQ(main_track->event_count, 1);
    EXPECT_EQ(sample_track->event_count, 1);

    EXPECT_EQ(reader->get_events_for_track(main_track).size(), 1);
    EXPECT_EQ(reader->get_events_for_track(sample_track).size(), 1);
}

TEST_F(reader_test, get_region_details_returns_matching_data)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto events = reader->get_events();
    ASSERT_EQ(events.size(), 1);

    auto region = reader->get_region_details(events[0]);
    ASSERT_TRUE(region.has_value());
    EXPECT_EQ(region->name, "test-region");
    EXPECT_EQ(region->start_timestamp, 1000);
    EXPECT_EQ(region->end_timestamp, 2000);
    ASSERT_EQ(region->args.size(), 1U);
    EXPECT_EQ(region->args[0].position, 0U);
    EXPECT_EQ(region->args[0].type, "int");
    EXPECT_EQ(region->args[0].name, "x");
    EXPECT_EQ(region->args[0].value, "5");
}

TEST_F(reader_test, get_kernel_dispatch_details_returns_nullopt_for_region_event)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto events = reader->get_events();
    ASSERT_EQ(events.size(), 1);

    EXPECT_FALSE(reader->get_kernel_dispatch_details(events[0]).has_value());
}

TEST_F(reader_test, get_memory_copy_details_returns_nullopt_for_region_event)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto events = reader->get_events();
    ASSERT_EQ(events.size(), 1);

    EXPECT_FALSE(reader->get_memory_copy_details(events[0]).has_value());
}

TEST_F(reader_test, get_memory_alloc_details_returns_nullopt_for_region_event)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto events = reader->get_events();
    ASSERT_EQ(events.size(), 1);

    EXPECT_FALSE(reader->get_memory_alloc_details(events[0]).has_value());
}

TEST_F(reader_test, get_sample_details_returns_nullopt)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto events = reader->get_events();
    ASSERT_EQ(events.size(), 1);

    EXPECT_FALSE(reader->get_sample_details(events[0]).has_value());
}

TEST_F(reader_test, get_pmc_event_details_returns_nullopt)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto events = reader->get_events();
    ASSERT_EQ(events.size(), 1);

    EXPECT_FALSE(reader->get_pmc_event_details(events[0]).has_value());
}

TEST_F(reader_test, get_arguments_returns_registered_arg)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto events = reader->get_events();
    ASSERT_EQ(events.size(), 1);

    auto args = reader->get_arguments(events[0]);
    ASSERT_EQ(args.size(), 1);
    EXPECT_EQ(args[0]->name, "x");
    EXPECT_EQ(args[0]->value, "5");
}

TEST_F(reader_test, get_call_stack_reconstructs_a_region_frame)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto events = reader->get_events();
    ASSERT_EQ(events.size(), 1);

    const auto stack = reader->get_call_stack(events[0]);
    ASSERT_EQ(stack.size(), 1);
    ASSERT_TRUE(stack[0].program_counter.has_value());
    EXPECT_EQ(stack[0].program_counter->function, "test-region");
    EXPECT_EQ(stack[0].program_counter->event_id, events[0].unique_identifier.id);
    EXPECT_NO_THROW(reader->get_source_context(events[0]));
}

TEST_F(reader_test, get_correlated_events_excludes_self)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto events = reader->get_events();
    ASSERT_EQ(events.size(), 1);

    EXPECT_TRUE(reader->get_correlated_events(events[0]).empty());
}

TEST_F(reader_test, get_kernel_summary_and_region_summary_return_empty)
{
    auto writer = make_writer();
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();

    EXPECT_TRUE(reader->get_kernel_summary().empty());
    EXPECT_TRUE(reader->get_region_summary().empty());
}

TEST_F(reader_test, get_data_time_range_reflects_inserted_event)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto window = reader->get_data_time_range();

    ASSERT_TRUE(window.start.has_value());
    ASSERT_TRUE(window.end.has_value());
    EXPECT_EQ(window.start.value(), 1000);
    EXPECT_EQ(window.end.value(), 2000);
}

TEST_F(reader_test, get_event_counts_reflects_inserted_event)
{
    auto writer = make_writer();
    seed_region_with_full_event(*writer);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto reader = make_reader();
    auto counts = reader->get_event_counts();

    EXPECT_EQ(counts.at(reader_types::event_type_t::region), 1);
}

TEST_F(reader_test, register_node_info_is_readable_after_flush)
{
    auto writer = make_writer();

    writer_types::node_info_t node_info;
    node_info.node_id    = 1;
    node_info.hash       = 42;
    node_info.machine_id = "machine-1";
    writer->register_node_info(node_info);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_trace_reader();
    const auto nodes  = reader->get_all_nodes();

    ASSERT_EQ(nodes.size(), 1);
    EXPECT_EQ(nodes[0]->node_id, 1);
    EXPECT_EQ(nodes[0]->hash, 42);
    EXPECT_EQ(nodes[0]->machine_id, "machine-1");
}

TEST_F(reader_test, get_trace_schema_version_reads_schema_version_from_trace)
{
    auto writer = make_writer();

    writer_types::node_info_t node_info;
    node_info.node_id    = 1;
    node_info.hash       = 42;
    node_info.machine_id = "machine-1";
    writer->register_node_info(node_info);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    const auto uuid = profiler_hub::test::read_trace_table_uuid(m_db_path);
    storage_t  storage{ m_db_path, uuid };
    const auto version = storage.get_trace_schema_version();

    EXPECT_EQ(version.major, 3);
    EXPECT_EQ(version.minor, 0);
    EXPECT_EQ(version.patch, 1);
}

TEST_F(reader_test, register_process_info_is_readable_after_flush)
{
    auto writer = make_writer();

    writer_types::node_info_t node_info;
    node_info.node_id    = 1;
    node_info.hash       = 42;
    node_info.machine_id = "machine-1";
    writer->register_node_info(node_info);

    writer_types::process_info_t process_info;
    process_info.pid     = 100;
    process_info.node_id = node_info.node_id;
    writer->register_process_info(process_info);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader    = make_trace_reader();
    const auto processes = reader->get_all_processes();

    ASSERT_EQ(processes.size(), 1);
    EXPECT_EQ(processes[0]->pid, 100);
    ASSERT_NE(processes[0]->node_info, nullptr);
    EXPECT_EQ(processes[0]->node_info->node_id, node_info.node_id);
}

TEST_F(reader_test, register_agent_info_is_readable_after_flush)
{
    auto writer = make_writer();

    writer_types::node_info_t node_info;
    node_info.node_id    = 1;
    node_info.hash       = 42;
    node_info.machine_id = "machine-1";
    writer->register_node_info(node_info);

    writer_types::process_info_t process_info;
    process_info.pid     = 100;
    process_info.node_id = node_info.node_id;
    writer->register_process_info(process_info);

    writer_types::agent_info_t agent_info;
    agent_info.unique_id.agent_type = "GPU";
    agent_info.unique_id.type_index = 0;
    agent_info.absolute_index       = 0;
    agent_info.logical_index        = 0;
    agent_info.uuid                 = 123;
    agent_info.node_id              = node_info.node_id;
    agent_info.process_id           = process_info.pid;
    writer->register_agent_info(agent_info);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_trace_reader();
    const auto agents = reader->get_all_agents();

    ASSERT_EQ(agents.size(), 1);
    EXPECT_EQ(agents[0]->agent_type, "GPU");
    EXPECT_EQ(agents[0]->type_index, 0);
    ASSERT_NE(agents[0]->node_info, nullptr);
    EXPECT_EQ(agents[0]->node_info->node_id, node_info.node_id);
    ASSERT_NE(agents[0]->process_info, nullptr);
    EXPECT_EQ(agents[0]->process_info->pid, process_info.pid);
}

TEST_F(reader_test, register_agent_info_nic_is_readable_after_flush)
{
    auto writer = make_writer();
    register_node_and_process(*writer);

    writer_types::agent_info_t agent_info;
    agent_info.unique_id.agent_type = "NIC";
    agent_info.unique_id.type_index = 0;
    agent_info.absolute_index       = 0;
    agent_info.logical_index        = 0;
    agent_info.uuid                 = 456;
    agent_info.node_id              = 1;
    agent_info.process_id           = 100;
    writer->register_agent_info(agent_info);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_trace_reader();
    const auto agents = reader->get_all_agents();

    ASSERT_EQ(agents.size(), 1);
    EXPECT_EQ(agents[0]->agent_type, "NIC");
    EXPECT_EQ(agents[0]->type_index, 0);
}

TEST_F(reader_test, register_pmc_info_with_nic_target_arch_is_readable_after_flush)
{
    auto writer = make_writer();
    register_node_and_process(*writer);

    writer_types::pmc_info_t pmc_info;
    pmc_info.unique_id.name = "nic_counter";
    pmc_info.symbol         = "nic_counter_symbol";
    pmc_info.target_arch    = "NIC";
    pmc_info.node_id        = 1;
    pmc_info.process_id     = 100;
    writer->register_pmc_info(pmc_info);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader    = make_trace_reader();
    const auto pmc_infos = reader->get_all_pmc_info();

    ASSERT_EQ(pmc_infos.size(), 1);
    EXPECT_EQ(pmc_infos[0]->name, "nic_counter");
    EXPECT_EQ(pmc_infos[0]->target_arch, "NIC");
}

TEST_F(reader_test, insert_region_data_is_readable_after_flush)
{
    auto writer = make_writer();

    writer_types::node_info_t node_info;
    node_info.node_id    = 1;
    node_info.hash       = 42;
    node_info.machine_id = "machine-1";
    writer->register_node_info(node_info);

    writer_types::process_info_t process_info;
    process_info.pid     = 100;
    process_info.node_id = node_info.node_id;
    writer->register_process_info(process_info);

    writer_types::thread_info_t thread_info;
    thread_info.thread_id  = 200;
    thread_info.node_id    = node_info.node_id;
    thread_info.process_id = process_info.pid;
    writer->register_thread_info(thread_info);

    writer_types::trace_environment_t trace_environment;
    trace_environment.node_id    = node_info.node_id;
    trace_environment.process_id = process_info.pid;
    trace_environment.thread_id  = thread_info.thread_id;

    writer_types::region_data_t region_data;
    region_data.name            = "test-region";
    region_data.start_timestamp = 1000;
    region_data.end_timestamp   = 2000;
    // region_statements() inner-joins on rocpd_event, so a region with no event data
    // is written but invisible to timeline queries (get_events/get_event_count).
    region_data.event = writer_types::event_data_t{};
    writer->insert_region_data(region_data, trace_environment);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_trace_reader();
    const auto events = reader->get_events();

    ASSERT_EQ(events.size(), 1);
    EXPECT_EQ(events[0].display_name, "test-region");
    EXPECT_EQ(events[0].start_timestamp, 1000);
    EXPECT_EQ(events[0].end_timestamp, 2000);
    EXPECT_EQ(reader->get_event_count(), 1);
}

TEST_F(reader_test, register_stream_info_is_readable_after_flush)
{
    auto writer = make_writer();
    register_node_and_process(*writer);

    writer_types::stream_info_t stream_info;
    stream_info.stream_id  = 10;
    stream_info.node_id    = 1;
    stream_info.process_id = 100;
    writer->register_stream_info(stream_info);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader  = make_trace_reader();
    const auto streams = reader->get_all_streams();

    ASSERT_EQ(streams.size(), 1);
    ASSERT_NE(streams[0]->node_info, nullptr);
    EXPECT_EQ(streams[0]->node_info->node_id, 1);
    ASSERT_NE(streams[0]->process_info, nullptr);
    EXPECT_EQ(streams[0]->process_info->pid, 100);
}

TEST_F(reader_test, register_queue_info_is_readable_after_flush)
{
    auto writer = make_writer();
    register_node_and_process(*writer);

    writer_types::queue_info_t queue_info;
    queue_info.queue_id   = 10;
    queue_info.node_id    = 1;
    queue_info.process_id = 100;
    writer->register_queue_info(queue_info);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_trace_reader();
    const auto queues = reader->get_all_queues();

    ASSERT_EQ(queues.size(), 1);
    ASSERT_NE(queues[0]->node_info, nullptr);
    EXPECT_EQ(queues[0]->node_info->node_id, 1);
    ASSERT_NE(queues[0]->process_info, nullptr);
    EXPECT_EQ(queues[0]->process_info->pid, 100);
}

TEST_F(reader_test, register_code_object_info_is_readable_after_flush)
{
    auto writer = make_writer();
    register_node_and_process(*writer);

    writer_types::code_object_info_t code_object_info;
    code_object_info.id         = 10;
    code_object_info.node_id    = 1;
    code_object_info.process_id = 100;
    writer->register_code_object_info(code_object_info);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader       = make_trace_reader();
    const auto code_objects = reader->get_all_code_objects();

    ASSERT_EQ(code_objects.size(), 1);
    EXPECT_EQ(code_objects[0]->id, 10);
    ASSERT_NE(code_objects[0]->node_info, nullptr);
    EXPECT_EQ(code_objects[0]->node_info->node_id, 1);
}

TEST_F(reader_test, register_kernel_symbol_info_is_readable_after_flush)
{
    auto writer = make_writer();
    register_node_and_process(*writer);

    writer_types::code_object_info_t code_object_info;
    code_object_info.id         = 10;
    code_object_info.node_id    = 1;
    code_object_info.process_id = 100;
    writer->register_code_object_info(code_object_info);

    writer_types::kernel_symbol_info_t kernel_symbol_info;
    kernel_symbol_info.id          = 20;
    kernel_symbol_info.node_id     = 1;
    kernel_symbol_info.process_id  = 100;
    kernel_symbol_info.code_obj_id = code_object_info.id;
    writer->register_kernel_symbol_info(kernel_symbol_info);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader         = make_trace_reader();
    const auto kernel_symbols = reader->get_all_kernel_symbols();

    ASSERT_EQ(kernel_symbols.size(), 1);
    EXPECT_EQ(kernel_symbols[0]->id, 20);
    ASSERT_NE(kernel_symbols[0]->code_object_info, nullptr);
    EXPECT_EQ(kernel_symbols[0]->code_object_info->id, code_object_info.id);
}

TEST_F(reader_test, register_pmc_info_is_readable_after_flush)
{
    auto writer = make_writer();
    register_node_and_process(*writer);

    writer_types::pmc_info_t pmc_info;
    pmc_info.unique_id.name = "occupancy";
    pmc_info.symbol         = "occupancy_symbol";
    pmc_info.node_id        = 1;
    pmc_info.process_id     = 100;
    writer->register_pmc_info(pmc_info);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader    = make_trace_reader();
    const auto pmc_infos = reader->get_all_pmc_info();

    ASSERT_EQ(pmc_infos.size(), 1);
    EXPECT_EQ(pmc_infos[0]->name, "occupancy");
    EXPECT_EQ(pmc_infos[0]->symbol, "occupancy_symbol");
}

TEST_F(reader_test, insert_memory_copy_data_is_readable_after_flush)
{
    auto writer = make_writer();
    register_node_and_process(*writer);

    writer_types::trace_environment_t trace_environment;
    trace_environment.node_id    = 1;
    trace_environment.process_id = 100;

    writer_types::memory_copy_data_t memory_copy_data;
    memory_copy_data.name = "hipMemcpy";
    // Timeline display_name for memory copies comes from region_name_id, not name_id
    // (see initialize_memory_copy_timeline_event_statements in
    // schema_v3/read_statements.hpp).
    memory_copy_data.region_name     = "hipMemcpy";
    memory_copy_data.start_timestamp = 1000;
    memory_copy_data.end_timestamp   = 2000;
    memory_copy_data.size            = 4096;
    memory_copy_data.event           = writer_types::event_data_t{};
    writer->insert_memory_copy_data(memory_copy_data, trace_environment);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_trace_reader();
    const auto events = reader->get_events();

    ASSERT_EQ(events.size(), 1);
    EXPECT_EQ(events[0].display_name, "hipMemcpy");
}

TEST_F(reader_test, insert_memory_alloc_data_is_readable_after_flush)
{
    auto writer = make_writer();
    register_node_and_process(*writer);

    writer_types::trace_environment_t trace_environment;
    trace_environment.node_id    = 1;
    trace_environment.process_id = 100;

    writer_types::memory_alloc_data_t memory_alloc_data;
    memory_alloc_data.type            = "ALLOC";
    memory_alloc_data.level           = "REAL";
    memory_alloc_data.start_timestamp = 1000;
    memory_alloc_data.end_timestamp   = 2000;
    memory_alloc_data.size            = 4096;
    memory_alloc_data.event           = writer_types::event_data_t{};
    writer->insert_memory_alloc_data(memory_alloc_data, trace_environment);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_trace_reader();
    const auto events = reader->get_events();

    ASSERT_EQ(events.size(), 1);
}

TEST_F(reader_test, insert_kernel_dispatch_data_is_readable_after_flush)
{
    auto writer = make_writer();
    register_node_and_process(*writer);

    writer_types::agent_info_t agent_info;
    agent_info.unique_id.agent_type = "GPU";
    agent_info.unique_id.type_index = 0;
    agent_info.node_id              = 1;
    agent_info.process_id           = 100;
    writer->register_agent_info(agent_info);

    writer_types::thread_info_t thread_info;
    thread_info.thread_id  = 200;
    thread_info.node_id    = 1;
    thread_info.process_id = 100;
    writer->register_thread_info(thread_info);

    writer_types::queue_info_t queue_info;
    queue_info.queue_id   = 30;
    queue_info.node_id    = 1;
    queue_info.process_id = 100;
    writer->register_queue_info(queue_info);

    writer_types::stream_info_t stream_info;
    stream_info.stream_id  = 40;
    stream_info.node_id    = 1;
    stream_info.process_id = 100;
    writer->register_stream_info(stream_info);

    writer_types::code_object_info_t code_object_info;
    code_object_info.id         = 10;
    code_object_info.node_id    = 1;
    code_object_info.process_id = 100;
    writer->register_code_object_info(code_object_info);

    writer_types::kernel_symbol_info_t kernel_symbol_info;
    kernel_symbol_info.id          = 20;
    kernel_symbol_info.node_id     = 1;
    kernel_symbol_info.process_id  = 100;
    kernel_symbol_info.code_obj_id = code_object_info.id;
    writer->register_kernel_symbol_info(kernel_symbol_info);

    writer_types::trace_environment_t trace_environment;
    trace_environment.node_id    = 1;
    trace_environment.process_id = 100;
    trace_environment.thread_id  = thread_info.thread_id;
    trace_environment.agent_id   = agent_info.unique_id;
    trace_environment.queue_id   = queue_info.queue_id;
    trace_environment.stream_id  = stream_info.stream_id;

    writer_types::kernel_dispatch_data_t kernel_dispatch_data;
    kernel_dispatch_data.kernel_symbol_id = kernel_symbol_info.id;
    kernel_dispatch_data.start_timestamp  = 1000;
    kernel_dispatch_data.end_timestamp    = 2000;
    kernel_dispatch_data.event            = writer_types::event_data_t{};
    writer->insert_kernel_dispatch_data(kernel_dispatch_data, trace_environment);

    writer->flush_in_memory_data_to_disk();
    writer.reset();

    auto       reader = make_trace_reader();
    const auto events = reader->get_events();

    ASSERT_EQ(events.size(), 1);
    EXPECT_EQ(events[0].start_timestamp, 1000);
    EXPECT_EQ(events[0].end_timestamp, 2000);
}

TEST_F(reader_test, get_events_names_a_dispatch_after_its_kernel_symbol)
{
    auto writer = make_writer();
    register_node_and_process(*writer);
    register_gpu_and_kernel_symbol(*writer);
    writer->register_thread_info({ .thread_id = 200, .node_id = 1, .process_id = 100 });
    writer->register_queue_info({ .queue_id = 30, .node_id = 1, .process_id = 100 });
    writer->register_stream_info({ .stream_id = 40, .node_id = 1, .process_id = 100 });

    writer_types::trace_environment_t environment;
    environment.node_id    = 1;
    environment.process_id = 100;
    environment.thread_id  = 200;
    environment.agent_id   = gpu_0;
    environment.queue_id   = 30;
    environment.stream_id  = 40;

    writer_types::kernel_dispatch_data_t dispatch;
    dispatch.kernel_symbol_id = 20;
    dispatch.start_timestamp  = 1000;
    dispatch.end_timestamp    = 2000;
    // The reader lists only records that have an event.
    dispatch.event = writer_types::event_data_t{};
    writer->insert_kernel_dispatch_data(dispatch, environment);
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    const auto reader = make_trace_reader();
    const auto events = reader->get_events();
    ASSERT_EQ(events.size(), 1);
    EXPECT_EQ(events[0].display_name, "kernel(int)");
    EXPECT_EQ(events[0].start_timestamp, 1000);
    EXPECT_EQ(events[0].end_timestamp, 2000);
    EXPECT_EQ(reader->get_event_count(), 1);
}

TEST_F(reader_test, metadata_getters_return_the_entities_of_the_trace)
{
    auto writer = make_writer();
    register_node_and_process(*writer);
    register_gpu_and_kernel_symbol(*writer);
    writer->register_stream_info({ .stream_id = 40, .node_id = 1, .process_id = 100 });
    writer->register_queue_info({ .queue_id = 30, .node_id = 1, .process_id = 100 });
    writer->register_pmc_info({ .unique_id  = { .name = "occupancy", .agent_id = {} },
                                .symbol     = "occupancy_symbol",
                                .node_id    = 1,
                                .process_id = 100 });
    writer->flush_in_memory_data_to_disk();
    writer.reset();

    const auto reader = make_trace_reader();

    const auto nodes = reader->get_all_nodes();
    ASSERT_EQ(nodes.size(), 1);
    EXPECT_EQ(nodes[0]->node_id, 1);
    EXPECT_EQ(nodes[0]->hash, 42);
    EXPECT_EQ(nodes[0]->machine_id, "machine-1");

    const auto processes = reader->get_all_processes();
    ASSERT_EQ(processes.size(), 1);
    EXPECT_EQ(processes[0]->pid, 100);
    ASSERT_NE(processes[0]->node_info, nullptr);
    EXPECT_EQ(processes[0]->node_info->node_id, 1);

    const auto agents = reader->get_all_agents();
    ASSERT_EQ(agents.size(), 1);
    EXPECT_EQ(agents[0]->agent_type, "GPU");
    EXPECT_EQ(agents[0]->type_index, 0);
    ASSERT_NE(agents[0]->process_info, nullptr);
    EXPECT_EQ(agents[0]->process_info->pid, 100);

    const auto streams = reader->get_all_streams();
    ASSERT_EQ(streams.size(), 1);
    ASSERT_NE(streams[0]->process_info, nullptr);
    EXPECT_EQ(streams[0]->process_info->pid, 100);

    const auto queues = reader->get_all_queues();
    ASSERT_EQ(queues.size(), 1);
    ASSERT_NE(queues[0]->process_info, nullptr);
    EXPECT_EQ(queues[0]->process_info->pid, 100);

    const auto code_objects = reader->get_all_code_objects();
    ASSERT_EQ(code_objects.size(), 1);
    EXPECT_EQ(code_objects[0]->id, 10);

    const auto kernel_symbols = reader->get_all_kernel_symbols();
    ASSERT_EQ(kernel_symbols.size(), 1);
    EXPECT_EQ(kernel_symbols[0]->id, 20);
    ASSERT_NE(kernel_symbols[0]->code_object_info, nullptr);
    EXPECT_EQ(kernel_symbols[0]->code_object_info->id, 10);

    const auto pmc_infos = reader->get_all_pmc_info();
    ASSERT_EQ(pmc_infos.size(), 1);
    EXPECT_EQ(pmc_infos[0]->name, "occupancy");
    EXPECT_EQ(pmc_infos[0]->symbol, "occupancy_symbol");
}

}  // namespace
