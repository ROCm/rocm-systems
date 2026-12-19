// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "profiler-hub/c/profiler_hub.h"
#include "trace_fixtures.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace
{

using namespace profiler_hub;
using ::testing::ElementsAre;

/*
 * Groups written by the fixture, by stack id:
 *   1: launch-a [1000,1100] inside outer [900,1700] (stack 0), kernel-a1
 *      [1200,1300], kernel-a2 [1400,1500], copy-a [1600,1650]
 *   2: launch-b [5000,5100], kernel-b [5200,5300]
 *   3: alloc-call [8000,8100], one allocation [8050,8060]
 * No group: zero-call and zero-kernel (stack 0), lonely-call (stack 7, alone),
 * unset-kernel (no stack id).
 */
void
write_grouped_trace(const std::string& path)
{
    std::filesystem::remove(path);
    auto writer = test::make_trace_writer(path);
    test::register_thread_track(*writer);

    writer_types::agent_info_t agent;
    agent.unique_id.agent_type = "GPU";
    agent.unique_id.type_index = 0;
    agent.node_id              = 1;
    agent.process_id           = 100;
    writer->register_agent_info(agent);

    writer_types::queue_info_t queue;
    queue.queue_id   = 30;
    queue.node_id    = 1;
    queue.process_id = 100;
    writer->register_queue_info(queue);

    writer_types::stream_info_t stream;
    stream.stream_id  = 40;
    stream.node_id    = 1;
    stream.process_id = 100;
    writer->register_stream_info(stream);

    writer_types::code_object_info_t code_object;
    code_object.id         = 10;
    code_object.node_id    = 1;
    code_object.process_id = 100;
    writer->register_code_object_info(code_object);

    writer_types::kernel_symbol_info_t symbol;
    symbol.id          = 20;
    symbol.node_id     = 1;
    symbol.process_id  = 100;
    symbol.code_obj_id = code_object.id;
    writer->register_kernel_symbol_info(symbol);

    writer_types::trace_environment_t environment;
    environment.node_id    = 1;
    environment.process_id = 100;
    environment.thread_id  = 200;
    environment.agent_id   = agent.unique_id;
    environment.queue_id   = queue.queue_id;
    environment.stream_id  = stream.stream_id;

    const auto event_on = [](std::optional<size_t> stack_id) {
        writer_types::event_data_t event;
        event.stack_id = stack_id;
        return event;
    };
    const auto region = [&](const char*           name,
                            uint64_t              start,
                            uint64_t              end,
                            std::optional<size_t> stack_id) {
        writer_types::region_data_t data;
        data.name            = name;
        data.start_timestamp = start;
        data.end_timestamp   = end;
        data.event           = event_on(stack_id);
        writer->insert_region_data(data, environment);
    };
    const auto kernel = [&](const char*           name,
                            uint64_t              start,
                            uint64_t              end,
                            std::optional<size_t> stack_id) {
        writer_types::kernel_dispatch_data_t data;
        data.kernel_symbol_id = symbol.id;
        data.name             = name;
        data.start_timestamp  = start;
        data.end_timestamp    = end;
        data.event            = event_on(stack_id);
        writer->insert_kernel_dispatch_data(data, environment);
    };

    region("outer", 900, 1700, 0);
    region("launch-a", 1000, 1100, 1);
    kernel("kernel-a1", 1200, 1300, 1);
    kernel("kernel-a2", 1400, 1500, 1);

    writer_types::memory_copy_data_t copy;
    copy.name            = "copy-a";
    copy.region_name     = "copy-a";
    copy.start_timestamp = 1600;
    copy.end_timestamp   = 1650;
    copy.size            = 64;
    copy.event           = event_on(1);
    writer->insert_memory_copy_data(copy, environment);

    region("launch-b", 5000, 5100, 2);
    kernel("kernel-b", 5200, 5300, 2);

    region("alloc-call", 8000, 8100, 3);
    writer_types::memory_alloc_data_t alloc;
    alloc.type            = "ALLOC";
    alloc.level           = "REAL";
    alloc.start_timestamp = 8050;
    alloc.end_timestamp   = 8060;
    alloc.size            = 64;
    alloc.event           = event_on(3);
    writer->insert_memory_alloc_data(alloc, environment);

    region("zero-call", 9000, 9100, 0);
    kernel("zero-kernel", 9200, 9300, 0);
    region("lonely-call", 9500, 9600, 7);
    kernel("unset-kernel", 9700, 9800, std::nullopt);

    writer->flush_in_memory_data_to_disk();
}

/** A member copied out of the C result, so it outlives the release. */
struct member_t
{
    std::string     name;
    ph_event_type_t type{};
    uint64_t        id{};
    uint64_t        start{};
    uint64_t        end{};
    uint32_t        track_id{};
    uint32_t        nesting_depth{};
    uint32_t        flags{};

    bool operator==(const member_t&) const = default;
};

struct group_t
{
    uint64_t              group_id{};
    uint32_t              source_index{};
    std::vector<member_t> members;

    bool operator==(const group_t&) const = default;

    [[nodiscard]] std::vector<std::string> names() const
    {
        std::vector<std::string> out;
        for(const member_t& member : members)
        {
            out.push_back(member.name);
        }
        return out;
    }

    [[nodiscard]] const member_t& named(const std::string& name) const
    {
        const auto found =
            std::find_if(members.begin(), members.end(), [&name](const member_t& member) {
                return member.name == name;
            });
        EXPECT_NE(found, members.end()) << "no member " << name;
        return found == members.end() ? members.front() : *found;
    }
};

struct result_t
{
    std::vector<group_t> groups;
    uint32_t             matched_group_count{};

    bool operator==(const result_t&) const = default;
};

ph_event_group_filter_t
make_filter(ph_event_group_source_t source)
{
    ph_event_group_filter_t filter{};
    filter.size   = sizeof(filter);
    filter.source = source;
    return filter;
}

ph_event_group_filter_t
window_filter(ph_event_group_source_t source, uint64_t start, uint64_t end)
{
    ph_event_group_filter_t filter = make_filter(source);
    filter.time = ph_time_filter_t{ .start = start, .end = end, .is_valid = 1 };
    return filter;
}

result_t
read_groups(ph_ctx_t ctx, const ph_event_group_filter_t& filter)
{
    ph_event_group_list_t list{};
    EXPECT_EQ(ph_get_event_groups(ctx, &filter, &list, nullptr), PH_RESULT_SUCCESS);

    result_t result;
    result.matched_group_count = list.matched_group_count;
    for(uint32_t index = 0; index < list.group_count; ++index)
    {
        const ph_event_group_t& group = list.groups[index];
        group_t                 copied{ .group_id     = group.group_id,
                                        .source_index = group.source_index,
                                        .members      = {} };
        for(uint32_t offset = 0; offset < group.member_count; ++offset)
        {
            const ph_event_group_member_t& member =
                list.members[group.first_member + offset];
            EXPECT_EQ(member.group_index, index);
            copied.members.push_back(
                member_t{ .name          = member.event.name,
                          .type          = member.event.type,
                          .id            = member.event.id,
                          .start         = member.event.start,
                          .end           = member.event.end,
                          .track_id      = member.event.track_id,
                          .nesting_depth = member.event.nesting_depth,
                          .flags         = member.flags });
        }
        result.groups.push_back(std::move(copied));
    }
    EXPECT_EQ(ph_release_event_groups(ctx, &list), PH_RESULT_SUCCESS);
    return result;
}

bool
has_flag(const member_t& member, ph_event_group_member_flag_t flag)
{
    return (member.flags & static_cast<uint32_t>(flag)) != 0;
}

/** Opens the trace in memory or through a track cache. */
class event_groups_fixture
{
protected:
    void open_trace(const std::string& name, bool cached)
    {
        // Test names hold '/' and run long; the cache must stay under MAX_PATH.
        const auto*  info = ::testing::UnitTest::GetInstance()->current_test_info();
        const size_t test_hash =
            std::hash<std::string>{}(std::string(info->test_suite_name()) + info->name());
        const std::filesystem::path base = std::filesystem::temp_directory_path() /
                                           (name + "_" + std::to_string(test_hash));
        m_db_path = base.string() + ".db";
        write_grouped_trace(m_db_path);
        m_cache_dir = base.string() + "_cache";
        std::filesystem::remove_all(m_cache_dir);
        m_cached = cached;
        open_ctx();
    }

    void open_ctx()
    {
        const char* paths[] = { m_db_path.c_str() };
        ASSERT_EQ(
            ph_ctx_create_files_cached(
                &m_ctx, paths, 1, m_cached ? m_cache_dir.c_str() : nullptr, nullptr),
            PH_RESULT_SUCCESS);

        ph_track_list_t tracks{};
        ASSERT_EQ(ph_get_track_list(m_ctx, &tracks, nullptr), PH_RESULT_SUCCESS);
        m_tracks.assign(tracks.tracks, tracks.tracks + tracks.list_size);
    }

    void close_ctx()
    {
        if(m_ctx != nullptr) ph_ctx_free(m_ctx);
        m_ctx = nullptr;
    }

    void close_trace()
    {
        close_ctx();
        std::filesystem::remove(m_db_path);
        std::error_code ignored;
        std::filesystem::remove_all(m_cache_dir, ignored);
    }

    [[nodiscard]] uint32_t track_of_category(ph_track_category_t category) const
    {
        const auto found = std::find_if(
            m_tracks.begin(), m_tracks.end(), [category](const ph_track_t& track) {
                return track.category == category;
            });
        EXPECT_NE(found, m_tracks.end());
        return found == m_tracks.end() ? 0 : found->id;
    }

    /** The row of @p track_id named @p name, as ph_get_track_events() returns it. */
    [[nodiscard]] ph_event_t track_event(uint32_t track_id, const std::string& name) const
    {
        ph_event_list_t events{};
        EXPECT_EQ(ph_get_track_events(m_ctx, track_id, 0, 0, &events, nullptr),
                  PH_RESULT_SUCCESS);
        ph_event_t found{};
        for(uint32_t index = 0; index < events.list_size; ++index)
        {
            if(name == events.events[index].name) found = events.events[index];
        }
        ph_release_track_events(m_ctx, &events);
        EXPECT_NE(found.name, nullptr) << "no row " << name << " on track " << track_id;
        return found;
    }

    std::string             m_db_path;
    std::string             m_cache_dir;
    bool                    m_cached{ false };
    ph_ctx_t                m_ctx{ nullptr };
    std::vector<ph_track_t> m_tracks;
};

/** Every test runs with and without a track cache, on the index and on SQL. */
class c_api_event_groups_test
: public event_groups_fixture
, public ::testing::TestWithParam<std::tuple<bool, ph_event_group_source_t>>
{
protected:
    void SetUp() override { open_trace("c_api_event_groups_test", cached()); }
    void TearDown() override { close_trace(); }

    [[nodiscard]] static bool cached() { return std::get<0>(GetParam()); }
    [[nodiscard]] static ph_event_group_source_t source()
    {
        return std::get<1>(GetParam());
    }
};

}  // namespace

TEST_P(c_api_event_groups_test, a_window_with_only_a_kernel_returns_its_whole_group)
{
    const result_t result = read_groups(m_ctx, window_filter(source(), 1250, 1260));

    ASSERT_EQ(result.groups.size(), 1U);
    EXPECT_EQ(result.matched_group_count, 1U);
    const group_t& group = result.groups[0];
    EXPECT_EQ(group.group_id, 1U);
    EXPECT_THAT(group.names(),
                ElementsAre("launch-a", "kernel-a1", "kernel-a2", "copy-a"));

    const member_t& launch = group.named("launch-a");
    EXPECT_TRUE(has_flag(launch, PH_EVENT_GROUP_MEMBER_SOURCE));
    EXPECT_FALSE(has_flag(launch, PH_EVENT_GROUP_MEMBER_IN_WINDOW));
    EXPECT_FALSE(has_flag(launch, PH_EVENT_GROUP_MEMBER_REQUESTED));

    const member_t& kernel = group.named("kernel-a1");
    EXPECT_FALSE(has_flag(kernel, PH_EVENT_GROUP_MEMBER_SOURCE));
    EXPECT_TRUE(has_flag(kernel, PH_EVENT_GROUP_MEMBER_IN_WINDOW));
    EXPECT_TRUE(has_flag(kernel, PH_EVENT_GROUP_MEMBER_REQUESTED));

    EXPECT_EQ(group.named("kernel-a2").flags, 0U);
    EXPECT_EQ(group.named("copy-a").flags, 0U);
}

TEST_P(c_api_event_groups_test, every_group_comes_whole_and_in_start_order)
{
    const result_t result = read_groups(m_ctx, make_filter(source()));

    ASSERT_EQ(result.groups.size(), 3U);
    EXPECT_EQ(result.matched_group_count, 3U);
    EXPECT_THAT(result.groups[0].names(),
                ElementsAre("launch-a", "kernel-a1", "kernel-a2", "copy-a"));
    EXPECT_THAT(result.groups[1].names(), ElementsAre("launch-b", "kernel-b"));
    ASSERT_EQ(result.groups[2].members.size(), 2U);
    EXPECT_EQ(result.groups[2].members[0].name, "alloc-call");
    EXPECT_EQ(result.groups[2].members[1].type, PH_EVENT_TYPE_MEMORY_ALLOCATE);

    for(const group_t& group : result.groups)
    {
        EXPECT_EQ(group.source_index, 0U);
        for(const member_t& member : group.members)
        {
            EXPECT_TRUE(has_flag(member, PH_EVENT_GROUP_MEMBER_IN_WINDOW));
            EXPECT_TRUE(has_flag(member, PH_EVENT_GROUP_MEMBER_REQUESTED));
        }
    }
}

TEST_P(c_api_event_groups_test, a_zero_unset_or_unshared_stack_id_forms_no_group)
{
    const result_t result = read_groups(m_ctx, window_filter(source(), 8900, 9900));

    EXPECT_TRUE(result.groups.empty());
    EXPECT_EQ(result.matched_group_count, 0U);
}

TEST_P(c_api_event_groups_test, requested_events_select_only_their_groups)
{
    const uint32_t queue_track =
        track_of_category(PH_TRACK_CATEGORY_KERNEL_DISPATCH_AGENT_QUEUE);
    const ph_event_t kernel = track_event(queue_track, "kernel-b");

    ph_event_group_filter_t filter = make_filter(source());
    filter.events                  = &kernel;
    filter.event_count             = 1;
    const result_t result          = read_groups(m_ctx, filter);

    ASSERT_EQ(result.groups.size(), 1U);
    EXPECT_THAT(result.groups[0].names(), ElementsAre("launch-b", "kernel-b"));
    EXPECT_TRUE(
        has_flag(result.groups[0].named("kernel-b"), PH_EVENT_GROUP_MEMBER_REQUESTED));
    EXPECT_FALSE(
        has_flag(result.groups[0].named("launch-b"), PH_EVENT_GROUP_MEMBER_REQUESTED));
}

TEST_P(c_api_event_groups_test, an_event_without_a_group_returns_nothing)
{
    const uint32_t   thread_track = track_of_category(PH_TRACK_CATEGORY_THREAD);
    const ph_event_t outer        = track_event(thread_track, "outer");

    ph_event_group_filter_t filter = make_filter(source());
    filter.events                  = &outer;
    filter.event_count             = 1;

    EXPECT_TRUE(read_groups(m_ctx, filter).groups.empty());
}

TEST_P(c_api_event_groups_test,
       event_types_and_tracks_narrow_which_members_select_a_group)
{
    const uint32_t          copy_type = PH_EVENT_TYPE_MEMORY_COPY;
    ph_event_group_filter_t by_type   = make_filter(source());
    by_type.event_types               = &copy_type;
    by_type.event_type_count          = 1;
    const result_t copies             = read_groups(m_ctx, by_type);
    ASSERT_EQ(copies.groups.size(), 1U);
    EXPECT_EQ(copies.groups[0].group_id, 1U);
    EXPECT_EQ(copies.groups[0].members.size(), 4U);

    const uint32_t queue_track =
        track_of_category(PH_TRACK_CATEGORY_KERNEL_DISPATCH_AGENT_QUEUE);
    ph_event_group_filter_t by_track = make_filter(source());
    by_track.tracks                  = &queue_track;
    by_track.track_count             = 1;
    const result_t kernels           = read_groups(m_ctx, by_track);
    ASSERT_EQ(kernels.groups.size(), 2U);
    EXPECT_EQ(kernels.groups[0].group_id, 1U);
    EXPECT_EQ(kernels.groups[1].group_id, 2U);
}

TEST_P(c_api_event_groups_test, max_groups_keeps_whole_groups_and_reports_the_match_count)
{
    ph_event_group_filter_t filter = make_filter(source());
    filter.max_groups              = 1;
    const result_t result          = read_groups(m_ctx, filter);

    ASSERT_EQ(result.groups.size(), 1U);
    EXPECT_EQ(result.matched_group_count, 3U);
    EXPECT_EQ(result.groups[0].group_id, 1U);
    EXPECT_EQ(result.groups[0].members.size(), 4U);
}

TEST_P(c_api_event_groups_test, members_are_placed_like_their_track_rows)
{
    const uint32_t queue_track =
        track_of_category(PH_TRACK_CATEGORY_KERNEL_DISPATCH_AGENT_QUEUE);
    const result_t result = read_groups(m_ctx, make_filter(source()));

    for(const group_t& group : result.groups)
    {
        for(const member_t& member : group.members)
        {
            const ph_event_t row = track_event(member.track_id, member.name);
            EXPECT_EQ(row.id, member.id) << member.name;
            EXPECT_EQ(row.type, member.type) << member.name;
            EXPECT_EQ(row.start, member.start) << member.name;
            EXPECT_EQ(row.end, member.end) << member.name;
            EXPECT_EQ(row.nesting_depth, member.nesting_depth) << member.name;
            if(member.type == PH_EVENT_TYPE_KERNEL_DISPATCH)
            {
                // Also on the stream track. The queue track is the one the
                // correlated-events read reports.
                EXPECT_EQ(member.track_id, queue_track) << member.name;
            }
        }
    }
    EXPECT_EQ(result.groups[0].named("launch-a").nesting_depth, 2U);
}

TEST_P(c_api_event_groups_test, a_region_group_holds_the_correlated_events_of_the_region)
{
    const uint32_t   thread_track = track_of_category(PH_TRACK_CATEGORY_THREAD);
    const ph_event_t launch       = track_event(thread_track, "launch-a");

    ph_event_list_t correlated{};
    ASSERT_EQ(ph_get_correlated_events(m_ctx, &launch, &correlated, nullptr),
              PH_RESULT_SUCCESS);
    std::vector<std::tuple<ph_event_type_t, uint64_t, uint32_t, uint32_t>> expected;
    for(uint32_t index = 0; index < correlated.list_size; ++index)
    {
        const ph_event_t& event = correlated.events[index];
        expected.emplace_back(event.type, event.id, event.track_id, event.nesting_depth);
    }

    ph_event_group_filter_t filter = make_filter(source());
    filter.events                  = &launch;
    filter.event_count             = 1;
    const result_t result          = read_groups(m_ctx, filter);
    ASSERT_EQ(result.groups.size(), 1U);
    std::vector<std::tuple<ph_event_type_t, uint64_t, uint32_t, uint32_t>> actual;
    for(const member_t& member : result.groups[0].members)
    {
        if(member.name == "launch-a") continue;
        actual.emplace_back(
            member.type, member.id, member.track_id, member.nesting_depth);
    }

    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, expected);
}

INSTANTIATE_TEST_SUITE_P(
    in_memory_and_cached,
    c_api_event_groups_test,
    ::testing::Combine(::testing::Bool(),
                       ::testing::Values(PH_EVENT_GROUP_SOURCE_INDEX,
                                         PH_EVENT_GROUP_SOURCE_DATABASE)),
    [](const ::testing::TestParamInfo<std::tuple<bool, ph_event_group_source_t>>& info) {
        return std::string{ std::get<0>(info.param) ? "cached" : "in_memory" } + "_" +
               (std::get<1>(info.param) == PH_EVENT_GROUP_SOURCE_INDEX ? "index"
                                                                       : "database");
    });

namespace
{

class c_api_event_groups_cache_test
: public event_groups_fixture
, public ::testing::Test
{
protected:
    void TearDown() override { close_trace(); }
};

}  // namespace

TEST_F(c_api_event_groups_cache_test, the_index_and_the_database_agree)
{
    open_trace("c_api_event_groups_agree", false);
    const std::vector<std::pair<uint64_t, uint64_t>> windows{
        { 0, 20000 }, { 1250, 1260 }, { 1050, 5050 }, { 8055, 8056 }, { 3000, 4000 }
    };
    for(const auto& [start, end] : windows)
    {
        EXPECT_EQ(
            read_groups(m_ctx, window_filter(PH_EVENT_GROUP_SOURCE_INDEX, start, end)),
            read_groups(m_ctx, window_filter(PH_EVENT_GROUP_SOURCE_DATABASE, start, end)))
            << "window [" << start << ", " << end << "]";
    }
}

TEST_F(c_api_event_groups_cache_test, a_cached_open_reads_the_groups_back)
{
    open_trace("c_api_event_groups_reopen", true);
    const result_t written = read_groups(m_ctx, make_filter(PH_EVENT_GROUP_SOURCE_INDEX));
    ASSERT_EQ(written.groups.size(), 3U);

    bool found_group_file = false;
    for(const auto& entry : std::filesystem::recursive_directory_iterator(m_cache_dir))
    {
        if(entry.path().filename() == "groups.bin") found_group_file = true;
    }
    EXPECT_TRUE(found_group_file);

    close_ctx();
    open_ctx();
    EXPECT_EQ(read_groups(m_ctx, make_filter(PH_EVENT_GROUP_SOURCE_INDEX)), written);
}

TEST_F(c_api_event_groups_cache_test,
       a_cache_without_a_group_file_falls_back_to_the_database)
{
    open_trace("c_api_event_groups_no_file", true);
    const result_t written = read_groups(m_ctx, make_filter(PH_EVENT_GROUP_SOURCE_INDEX));
    close_ctx();
    for(const auto& entry : std::filesystem::recursive_directory_iterator(m_cache_dir))
    {
        if(entry.path().filename() == "groups.bin")
        {
            std::filesystem::remove(entry.path());
            break;
        }
    }

    open_ctx();
    EXPECT_EQ(read_groups(m_ctx, make_filter(PH_EVENT_GROUP_SOURCE_INDEX)), written);
}

TEST_F(c_api_event_groups_cache_test, release_clears_the_list)
{
    open_trace("c_api_event_groups_release", false);
    const ph_event_group_filter_t filter = make_filter(PH_EVENT_GROUP_SOURCE_INDEX);
    ph_event_group_list_t         list{};
    ASSERT_EQ(ph_get_event_groups(m_ctx, &filter, &list, nullptr), PH_RESULT_SUCCESS);
    ASSERT_NE(list.groups, nullptr);

    EXPECT_EQ(ph_release_event_groups(m_ctx, &list), PH_RESULT_SUCCESS);
    EXPECT_EQ(list.groups, nullptr);
    EXPECT_EQ(list.members, nullptr);
    EXPECT_EQ(list.group_count, 0U);
    EXPECT_EQ(ph_release_event_groups(m_ctx, &list), PH_RESULT_SUCCESS);
}

TEST_F(c_api_event_groups_cache_test, a_bad_request_is_rejected)
{
    open_trace("c_api_event_groups_bad", false);
    ph_event_group_list_t list{};

    ph_event_group_filter_t small = make_filter(PH_EVENT_GROUP_SOURCE_INDEX);
    small.size                    = 4;
    EXPECT_EQ(ph_get_event_groups(m_ctx, &small, &list, nullptr),
              PH_RESULT_INVALID_ARGUMENT);

    ph_event_group_filter_t unknown = make_filter(PH_EVENT_GROUP_SOURCE_INDEX);
    unknown.source                  = static_cast<ph_event_group_source_t>(7);
    EXPECT_EQ(ph_get_event_groups(m_ctx, &unknown, &list, nullptr),
              PH_RESULT_INVALID_ARGUMENT);

    ph_event_t sample{};
    sample.type                     = PH_EVENT_TYPE_PMC_SAMPLE;
    ph_event_group_filter_t by_type = make_filter(PH_EVENT_GROUP_SOURCE_INDEX);
    by_type.events                  = &sample;
    by_type.event_count             = 1;
    EXPECT_EQ(ph_get_event_groups(m_ctx, &by_type, &list, nullptr),
              PH_RESULT_INVALID_ARGUMENT);

    EXPECT_EQ(ph_get_event_groups(nullptr, &small, &list, nullptr),
              PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_event_groups(m_ctx, nullptr, &list, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
}

namespace
{
using clock_type = std::chrono::steady_clock;

double
elapsed_ms(clock_type::time_point since)
{
    return std::chrono::duration<double, std::milli>(clock_type::now() - since).count();
}

ph_ctx_t
open_timed(const std::string& path, const char* cache_dir, double& load_ms)
{
    const char*                  paths[] = { path.c_str() };
    ph_ctx_t                     ctx     = nullptr;
    const clock_type::time_point start   = clock_type::now();
    EXPECT_EQ(ph_ctx_create_files_cached(&ctx, paths, 1, cache_dir, nullptr),
              PH_RESULT_SUCCESS);
    ph_track_list_t tracks{};
    EXPECT_EQ(ph_get_track_list(ctx, &tracks, nullptr), PH_RESULT_SUCCESS);
    load_ms = elapsed_ms(start);
    return ctx;
}

}  // namespace

/**
 * Compares the index and the database on a real trace. Set
 * PH_EVENT_GROUPS_TRACE to a rocpd v3 file to run it.
 */
TEST(c_api_event_groups_trace_test, the_index_and_the_database_agree_on_a_real_trace)
{
    const char* trace = std::getenv("PH_EVENT_GROUPS_TRACE");
    if(trace == nullptr || *trace == '\0')
        GTEST_SKIP() << "PH_EVENT_GROUPS_TRACE is not set";

    double   load_ms = 0;
    ph_ctx_t ctx     = open_timed(trace, nullptr, load_ms);
    ASSERT_NE(ctx, nullptr);

    ph_track_list_t tracks{};
    ASSERT_EQ(ph_get_track_list(ctx, &tracks, nullptr), PH_RESULT_SUCCESS);
    uint64_t first = UINT64_MAX;
    uint64_t last  = 0;
    for(uint32_t index = 0; index < tracks.list_size; ++index)
    {
        if(tracks.tracks[index].event_count == 0) continue;
        first = std::min(first, tracks.tracks[index].start_ts);
        last  = std::max(last, tracks.tracks[index].end_ts);
    }
    ASSERT_LT(first, last);

    const auto timed_on =
        [](ph_ctx_t on, const ph_event_group_filter_t& filter, double& total_ms) {
            const clock_type::time_point start  = clock_type::now();
            result_t                     result = read_groups(on, filter);
            total_ms += elapsed_ms(start);
            return result;
        };
    const auto timed = [&timed_on, ctx](const ph_event_group_filter_t& filter,
                                        double&                        total_ms) {
        return timed_on(ctx, filter, total_ms);
    };

    double         whole_index_ms    = 0;
    double         whole_database_ms = 0;
    const result_t whole =
        timed(make_filter(PH_EVENT_GROUP_SOURCE_INDEX), whole_index_ms);
    EXPECT_EQ(timed(make_filter(PH_EVENT_GROUP_SOURCE_DATABASE), whole_database_ms),
              whole);
    ASSERT_FALSE(whole.groups.empty());

    constexpr uint64_t k_windows          = 50;
    const uint64_t     width              = std::max<uint64_t>((last - first) / 1000, 1);
    double             window_index_ms    = 0;
    double             window_database_ms = 0;
    for(uint64_t window = 0; window < k_windows; ++window)
    {
        const uint64_t start = first + (last - first) / k_windows * window;
        EXPECT_EQ(
            timed(window_filter(PH_EVENT_GROUP_SOURCE_INDEX, start, start + width),
                  window_index_ms),
            timed(window_filter(PH_EVENT_GROUP_SOURCE_DATABASE, start, start + width),
                  window_database_ms))
            << "window [" << start << ", " << start + width << "]";
    }

    constexpr size_t k_lookups = 200;
    const size_t     step      = std::max<size_t>(whole.groups.size() / k_lookups, 1);
    double           lookup_index_ms    = 0;
    double           lookup_database_ms = 0;
    size_t           lookups            = 0;
    for(size_t index = 0; index < whole.groups.size() && lookups < k_lookups;
        index += step, ++lookups)
    {
        const member_t& member = whole.groups[index].members.back();
        ph_event_t      event{};
        event.id                            = member.id;
        event.type                          = member.type;
        event.track_id                      = member.track_id;
        ph_event_group_filter_t by_index    = make_filter(PH_EVENT_GROUP_SOURCE_INDEX);
        by_index.events                     = &event;
        by_index.event_count                = 1;
        ph_event_group_filter_t by_database = by_index;
        by_database.source                  = PH_EVENT_GROUP_SOURCE_DATABASE;
        const result_t from_index           = timed(by_index, lookup_index_ms);
        EXPECT_EQ(timed(by_database, lookup_database_ms), from_index);
        EXPECT_EQ(from_index.groups.size(), 1U);
    }
    ph_ctx_free(ctx);

    const std::string cache_dir =
        (std::filesystem::temp_directory_path() / "ph_event_groups_trace_cache").string();
    std::filesystem::remove_all(cache_dir);
    double   cache_write_ms = 0;
    double   cache_read_ms  = 0;
    double   first_query_ms = 0;
    ph_ctx_t writing        = open_timed(trace, cache_dir.c_str(), cache_write_ms);
    ph_ctx_free(writing);
    ph_ctx_t reading = open_timed(trace, cache_dir.c_str(), cache_read_ms);
    EXPECT_EQ(timed_on(reading, make_filter(PH_EVENT_GROUP_SOURCE_INDEX), first_query_ms),
              whole);
    ph_ctx_free(reading);
    std::filesystem::remove_all(cache_dir);

    size_t members = 0;
    for(const group_t& group : whole.groups)
    {
        members += group.members.size();
    }
    std::printf("groups %zu, members %zu\n", whole.groups.size(), members);
    std::printf("open in memory %.1f ms, writing a cache %.1f ms, reading it %.1f ms\n",
                load_ms,
                cache_write_ms,
                cache_read_ms);
    std::printf("whole trace:            index %8.2f ms, database %8.2f ms\n",
                whole_index_ms,
                whole_database_ms);
    std::printf("%llu windows:            index %8.2f ms, database %8.2f ms\n",
                static_cast<unsigned long long>(k_windows),
                window_index_ms,
                window_database_ms);
    std::printf("%zu event lookups:     index %8.2f ms, database %8.2f ms\n",
                lookups,
                lookup_index_ms,
                lookup_database_ms);
    std::printf("first query after a cached open, reading groups.bin: %.2f ms\n",
                first_query_ms);
}
