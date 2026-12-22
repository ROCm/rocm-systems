// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "profiler-hub/cpp/reader.hpp"
#include "profiler-hub/cpp/storage.hpp"
#include "profiler-hub/cpp/writer_old.hpp"
#include "profiler-hub/cpp/writer_types_old.hpp"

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

    [[nodiscard]] std::unique_ptr<writer_old_t> make_writer() const
    {
        return std::make_unique<writer_old_t>(
            std::make_unique<storage_t>(m_db_path, m_uuid));
    }

    [[nodiscard]] std::unique_ptr<reader_t> make_reader() const
    {
        return std::make_unique<reader_t>(std::make_unique<storage_t>(m_db_path, m_uuid));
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

    static void seed_pmc_samples(writer_old_t&              writer,
                                 std::string_view           counter_name,
                                 const std::vector<double>& values)
    {
        const writer_types_old::node_info_t node_info{ 1, 42, "machine-1" };
        writer.register_node_info(node_info);

        writer_types_old::process_info_t process_info;
        process_info.pid     = 100;
        process_info.node_id = 1;
        writer.register_process_info(process_info);

        writer_types_old::agent_info_t agent_info;
        agent_info.unique_id.agent_type = "GPU";
        agent_info.unique_id.type_index = 0;
        agent_info.uuid                 = 456;
        agent_info.node_id              = 1;
        agent_info.process_id           = 100;
        writer.register_agent_info(agent_info);

        writer_types_old::pmc_info_t pmc_info;
        pmc_info.unique_id.name     = counter_name;
        pmc_info.unique_id.agent_id = agent_info.unique_id;
        pmc_info.symbol             = counter_name;
        pmc_info.node_id            = 1;
        pmc_info.process_id         = 100;
        writer.register_pmc_info(pmc_info);

        writer_types_old::track_info_t track_info;
        track_info.name       = "counter-track";
        track_info.node_id    = 1;
        track_info.process_id = 100;
        writer.register_track_info(track_info);

        size_t timestamp = 1000;
        for(const double value : values)
        {
            writer_types_old::pmc_event_data_t pmc_event_data;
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
    void seed_region_with_full_event(writer_old_t& writer) const
    {
        const writer_types_old::node_info_t node_info{ 1, 42, "machine-1" };
        writer.register_node_info(node_info);

        writer_types_old::process_info_t process_info;
        process_info.pid     = 100;
        process_info.node_id = 1;
        writer.register_process_info(process_info);

        writer_types_old::thread_info_t thread_info;
        thread_info.thread_id  = 200;
        thread_info.node_id    = 1;
        thread_info.process_id = 100;
        writer.register_thread_info(thread_info);

        writer_types_old::trace_environment_t trace_environment;
        trace_environment.node_id    = 1;
        trace_environment.process_id = 100;
        trace_environment.thread_id  = 200;

        writer_types_old::event_data_t event_data;
        event_data.stack_id = 1;

        writer_types_old::arg_data_t arg;
        arg.position = 0;
        arg.type     = "int";
        arg.name     = "x";
        arg.value    = "5";

        writer_types_old::region_data_t region_data;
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
    void seed_region_with_main_and_sample_events(writer_old_t& writer) const
    {
        const writer_types_old::node_info_t node_info{ 1, 42, "machine-1" };
        writer.register_node_info(node_info);

        writer_types_old::process_info_t process_info;
        process_info.pid     = 100;
        process_info.node_id = 1;
        writer.register_process_info(process_info);

        writer_types_old::thread_info_t thread_info;
        thread_info.thread_id  = 200;
        thread_info.node_id    = 1;
        thread_info.process_id = 100;
        writer.register_thread_info(thread_info);

        writer_types_old::trace_environment_t trace_environment;
        trace_environment.node_id    = 1;
        trace_environment.process_id = 100;
        trace_environment.thread_id  = 200;

        writer_types_old::event_data_t main_event_data;
        main_event_data.stack_id = 1;

        writer_types_old::region_data_t main_region;
        main_region.name            = "main-region";
        main_region.start_timestamp = 1000;
        main_region.end_timestamp   = 2000;
        main_region.event           = main_event_data;
        writer.insert_region_data(main_region, trace_environment);

        writer_types_old::track_info_t track_info;
        track_info.name       = "my-track";
        track_info.node_id    = 1;
        track_info.process_id = 100;
        track_info.thread_id  = 200;
        writer.register_track_info(track_info);

        writer_types_old::trace_environment_t sample_environment = trace_environment;
        sample_environment.track_name                            = "my-track";

        writer_types_old::event_data_t sample_event_data;
        sample_event_data.stack_id = 2;

        writer_types_old::region_data_t sample_region;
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

TEST_F(reader_test, get_all_threads_is_readable_after_flush)
{
    auto writer = make_writer();

    const writer_types_old::node_info_t node_info{ 1, 42, "machine-1" };
    writer->register_node_info(node_info);

    writer_types_old::process_info_t process_info;
    process_info.pid     = 100;
    process_info.node_id = 1;
    writer->register_process_info(process_info);

    writer_types_old::thread_info_t thread_info;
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

}  // namespace
