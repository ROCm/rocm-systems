// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "profiler-hub/c/profiler_hub.h"
#include "trace_fixtures.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace
{

using namespace profiler_hub;

using durations_t = std::map<std::string, uint64_t>;

/** outer [1000,9000] holds inner [2000,5000] and tail [6000,7000]. leaf [3000,4000] is
 *  inside inner. */
void
write_nested_regions(const std::string& path)
{
    std::filesystem::remove(path);
    auto writer = test::make_trace_writer(path);
    test::register_thread_track(*writer);
    test::insert_region(*writer, "outer", 1000, 9000);
    test::insert_region(*writer, "inner", 2000, 5000);
    test::insert_region(*writer, "leaf", 3000, 4000);
    test::insert_region(*writer, "tail", 6000, 7000);
    writer->flush_in_memory_data_to_disk();
}

const durations_t&
nested_durations()
{
    static const durations_t durations{
        { "outer", 4000 }, { "inner", 2000 }, { "leaf", 1000 }, { "tail", 1000 }
    };
    return durations;
}

/** Runs with the timeline kept in memory (false) and in the on-disk cache (true). */
class c_api_self_duration_test : public ::testing::TestWithParam<bool>
{
protected:
    void SetUp() override
    {
        m_root =
            std::filesystem::temp_directory_path() /
            (std::string{ "c_api_self_duration_" } + (GetParam() ? "cached" : "memory"));
        std::filesystem::remove_all(m_root);
        std::filesystem::create_directories(m_root);
        m_db_path = (m_root / "trace.db").string();
    }

    void TearDown() override
    {
        close();
        std::error_code ignored;
        std::filesystem::remove_all(m_root, ignored);
    }

    void open()
    {
        const char* path  = m_db_path.c_str();
        const auto  cache = (m_root / "cache").string();
        ASSERT_EQ(GetParam() ? ph_ctx_create_files_cached(
                                   &m_ctx, &path, 1, cache.c_str(), nullptr)
                             : ph_ctx_create_files(&m_ctx, &path, 1, nullptr),
                  PH_RESULT_SUCCESS);
    }

    void close()
    {
        if(m_ctx != nullptr) ph_ctx_free(m_ctx);
        m_ctx = nullptr;
    }

    std::vector<ph_event_t> all_events()
    {
        std::vector<ph_event_t> all;
        ph_track_list_t         tracks{};
        EXPECT_EQ(ph_get_track_list(m_ctx, &tracks, nullptr), PH_RESULT_SUCCESS);
        for(uint32_t i = 0; i < tracks.list_size; ++i)
        {
            ph_event_list_t list{};
            EXPECT_EQ(
                ph_get_track_events(m_ctx, tracks.tracks[i].id, 0, 0, &list, nullptr),
                PH_RESULT_SUCCESS);
            all.insert(all.end(), list.events, list.events + list.list_size);
            EXPECT_EQ(ph_release_track_events(m_ctx, &list), PH_RESULT_SUCCESS);
        }
        return all;
    }

    std::vector<ph_table_event_t> table_rows(uint32_t event_type)
    {
        ph_event_filter_t filter{};
        filter.size             = sizeof(filter);
        filter.event_types      = &event_type;
        filter.event_type_count = 1;
        ph_event_query_t query  = nullptr;
        EXPECT_EQ(ph_event_query_create(m_ctx, &filter, &query), PH_RESULT_SUCCESS);

        std::vector<ph_table_event_t> rows(16);
        uint32_t                      count = 0;
        EXPECT_EQ(ph_event_query_read(query,
                                      event_type,
                                      0,
                                      UINT64_MAX,
                                      rows.data(),
                                      static_cast<uint32_t>(rows.size()),
                                      &count,
                                      nullptr),
                  PH_RESULT_SUCCESS);
        EXPECT_EQ(ph_event_query_free(query), PH_RESULT_SUCCESS);
        rows.resize(count);
        return rows;
    }

    std::filesystem::path m_root;
    std::string           m_db_path;
    ph_ctx_t              m_ctx{ nullptr };
};

TEST_P(c_api_self_duration_test, track_events_exclude_their_direct_children)
{
    write_nested_regions(m_db_path);
    open();

    durations_t read;
    for(const auto& event : all_events())
    {
        read[event.name] = event.self_duration;
    }
    EXPECT_EQ(read, nested_durations());
}

TEST_P(c_api_self_duration_test, table_rows_match_the_track_events)
{
    write_nested_regions(m_db_path);
    open();

    // The table is read first: it must not depend on a loaded track.
    std::map<uint64_t, uint64_t> rows;
    for(const auto& row : table_rows(PH_EVENT_TYPE_REGION))
    {
        rows[row.id] = row.self_duration;
    }
    std::map<uint64_t, uint64_t> events;
    for(const auto& event : all_events())
    {
        events[event.id] = event.self_duration;
    }
    EXPECT_EQ(rows.size(), nested_durations().size());
    EXPECT_EQ(rows, events);
}

TEST_P(c_api_self_duration_test, region_details_set_it_on_the_event)
{
    write_nested_regions(m_db_path);
    open();

    durations_t read;
    for(auto event : all_events())
    {
        event.self_duration = 0;
        ph_region_details_t details{};
        ASSERT_EQ(ph_get_region_details(m_ctx, &event, &details, nullptr),
                  PH_RESULT_SUCCESS);
        ASSERT_EQ(details.is_valid, 1U);
        read[details.name] = event.self_duration;
    }
    EXPECT_EQ(read, nested_durations());
}

TEST_P(c_api_self_duration_test, correlated_events_carry_their_own_value)
{
    write_nested_regions(m_db_path);  // Every region has the same stack id.
    open();

    for(const auto& event : all_events())
    {
        ph_event_list_t correlated{};
        ASSERT_EQ(ph_get_correlated_events(m_ctx, &event, &correlated, nullptr),
                  PH_RESULT_SUCCESS);
        ASSERT_EQ(correlated.list_size, nested_durations().size() - 1);
        for(uint32_t i = 0; i < correlated.list_size; ++i)
        {
            EXPECT_EQ(correlated.events[i].self_duration,
                      nested_durations().at(correlated.events[i].name));
        }
    }
}

TEST_P(c_api_self_duration_test, a_reopened_trace_reports_the_same_values)
{
    write_nested_regions(m_db_path);
    open();
    close();
    open();

    std::map<uint64_t, uint64_t> rows;
    for(const auto& row : table_rows(PH_EVENT_TYPE_REGION))
    {
        rows[row.id] = row.self_duration;
    }
    const auto events = all_events();
    ASSERT_EQ(events.size(), nested_durations().size());
    for(const auto& event : events)
    {
        EXPECT_EQ(event.self_duration, nested_durations().at(event.name));
        EXPECT_EQ(rows.at(event.id), event.self_duration);
    }
}

TEST_P(c_api_self_duration_test, gpu_events_keep_their_full_duration)
{
    test::write_gpu_trace(m_db_path);
    open();

    const auto events = all_events();
    EXPECT_GE(events.size(), 4U);
    for(const auto& event : events)
    {
        EXPECT_EQ(event.self_duration, event.end - event.start) << event.name;
    }
    for(const uint32_t type : { PH_EVENT_TYPE_KERNEL_DISPATCH,
                                PH_EVENT_TYPE_MEMORY_COPY,
                                PH_EVENT_TYPE_MEMORY_ALLOCATE })
    {
        const auto rows = table_rows(type);
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_EQ(rows[0].self_duration, rows[0].end - rows[0].start);
    }
}

INSTANTIATE_TEST_SUITE_P(storage,
                         c_api_self_duration_test,
                         ::testing::Values(false, true),
                         [](const auto& info) {
                             return std::string{ info.param ? "cached" : "memory" };
                         });

}  // namespace
