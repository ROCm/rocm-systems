// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Slice S9: the table reads, id spans and name summaries of pytorch_source.
//
// KB-01 and KB-27 read a real file (F-TABLE as gzip text, through the production store
// loader). Every other row runs the source over a fake store loader that returns
// derive_store(f_table_trace()); the loader is never given a file, so the request path is
// made up. The source's catalog is then what fill_catalog gives for that store.
//
// KB-03 (copy rows, D-13) is a placeholder of the plan and is not written here.

#include "kineto_fixture.hpp"

#include "common/thread_pool.hpp"
#include "event_query.hpp"
#include "fakes/fake_store_loader.hpp"
#include "fakes/trace_builder.hpp"
#include "format_source.hpp"
#include "formats/pytorch/pytorch_source.hpp"
#include "profiler-hub/c/profiler_hub_types.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace profiler_hub::test
{
namespace
{

constexpr const char*   made_up_path = "/x/y.json";
constexpr std::uint64_t unbounded    = std::numeric_limits<std::uint64_t>::max();

constexpr std::uint32_t region       = PH_EVENT_TYPE_REGION;
constexpr std::uint32_t kernel       = PH_EVENT_TYPE_KERNEL_DISPATCH;
constexpr std::uint32_t copy         = PH_EVENT_TYPE_MEMORY_COPY;
constexpr std::uint32_t alloc        = PH_EVENT_TYPE_MEMORY_ALLOCATE;
constexpr std::uint32_t hip_event    = PH_EVENT_TYPE_HIP_EVENT;
constexpr std::uint32_t memory_value = PH_EVENT_TYPE_MEMORY_ACTIVITY;

using rows_t = std::vector<ph_table_event>;
using ids_t  = std::vector<std::uint64_t>;

// A pytorch_source that has loaded its catalog, and the counters of the fake loader it
// was built on (null for a real file).
struct opened_t
{
    std::shared_ptr<fake_store_stats_t>      stats;
    std::unique_ptr<pytorch::pytorch_source> source;

    [[nodiscard]] const reader_catalog_t& catalog() const { return *source->catalog(); }
};

[[nodiscard]] source_request_t
request_for(const std::string& path)
{
    return source_request_t{ path,
                             "uuid",
                             { reader_types::trace_schema_t::pytorch_kineto,
                               version_t{ 1, 0, 0 } } };
}

// The source over a fake loader that returns derive_store(trace). The path is never
// opened. The row's fake-counter check is made here, for every fake-driven row: the
// loader was reached once, with the request's path.
[[nodiscard]] opened_t
open_fake(pytorch::loaded_trace_t trace)
{
    auto loader = std::make_shared<fake_store_loader>(
        fake_store_script_t{}.returning(pytorch::derive_store(std::move(trace))));
    opened_t opened;
    opened.stats  = loader->stats();
    opened.source = std::make_unique<pytorch::pytorch_source>(
        request_for(made_up_path),
        std::shared_ptr<const pytorch::store_loader>{ loader });

    common::thread_pool workers{ 1 };
    opened.source->load_catalog(workers, catalog_cache_t{});

    EXPECT_EQ(opened.stats->load_calls, 1u);
    EXPECT_EQ(opened.stats->paths, std::vector<std::string>{ made_up_path });
    return opened;
}

[[nodiscard]] opened_t
open_table()
{
    return open_fake(f_table_trace());
}

// The source over the production loader and a file on disk.
[[nodiscard]] opened_t
open_real(const std::filesystem::path& path)
{
    opened_t opened;
    opened.source = std::make_unique<pytorch::pytorch_source>(
        request_for(path.string()), pytorch::production_store_loader());
    common::thread_pool workers{ 1 };
    opened.source->load_catalog(workers, catalog_cache_t{});
    return opened;
}

[[nodiscard]] rows_t
read(opened_t&                   opened,
     const resolved_event_query& query,
     std::uint32_t               type,
     std::uint64_t               after    = 0,
     std::uint64_t               last     = unbounded,
     std::uint32_t               capacity = 100)
{
    rows_t     rows(capacity);
    const auto count =
        opened.source->read_table_events(query, type, after, last, rows.data(), capacity);
    EXPECT_LE(count, capacity);
    rows.resize(std::min(count, capacity));
    return rows;
}

[[nodiscard]] ids_t
ids_of(const rows_t& rows)
{
    ids_t ids;
    for(const auto& row : rows)
    {
        ids.push_back(row.id);
    }
    return ids;
}

[[nodiscard]] std::vector<double>
values_of(const rows_t& rows)
{
    std::vector<double> values;
    for(const auto& row : rows)
    {
        values.push_back(row.value);
    }
    return values;
}

// The text of a string id in the source's catalog; "<none>" for 0 and "<absent>" for an
// id the catalog does not hold.
[[nodiscard]] std::string
text_of(const opened_t& opened, std::uint64_t id)
{
    if(id == 0) return "<none>";
    const auto& strings = opened.catalog().strings_by_id;
    const auto  it      = strings.find(id);
    return it == strings.end() ? "<absent>" : it->second;
}

void
expect_row(const opened_t&       opened,
           const ph_table_event& row,
           std::uint64_t         id,
           const char*           name,
           std::uint64_t         start,
           std::uint64_t         end)
{
    EXPECT_EQ(row.id, id);
    EXPECT_EQ(text_of(opened, row.name_id), name) << "row " << id;
    EXPECT_EQ(row.start, start) << "row " << id;
    EXPECT_EQ(row.end, end) << "row " << id;
}

[[nodiscard]] resolved_event_query
with_time(std::uint64_t start, std::uint64_t end)
{
    resolved_event_query query;
    query.time = time_window{ start, end };
    return query;
}

[[nodiscard]] resolved_event_query
with_tracks(std::vector<std::uint32_t> tracks)
{
    resolved_event_query query;
    query.tracks = std::move(tracks);
    return query;
}

[[nodiscard]] resolved_event_query
with_agent(std::uint64_t agent)
{
    resolved_event_query query;
    query.agent_id = agent;
    return query;
}

[[nodiscard]] resolved_event_query
with_search(const opened_t&          opened,
            std::vector<std::string> terms,
            bool                     substring,
            bool                     partial,
            bool                     include_category = false)
{
    resolved_event_query query;
    query.search_strings   = std::move(terms);
    query.include_category = include_category;
    resolve_event_query_strings(opened.catalog(), query, substring, partial);
    return query;
}

// The ids the plan lists for each type over F-TABLE with no filter (KB-01 to KB-05).
[[nodiscard]] ids_t
all_ids_of_type(std::uint32_t type)
{
    switch(type)
    {
        case region: return { 1, 2, 3, 4, 5, 6 };
        case kernel: return { 1, 2, 3, 4 };
        case copy: return { 1, 2 };
        case alloc: return { 1, 2, 3 };
        case hip_event: return { 1 };
        default: return {};
    }
}

constexpr std::uint32_t table_types[] = { region, kernel, copy, alloc, hip_event };

class KinetoSourceTable : public KinetoFixture
{
protected:
    // F-TABLE as the text of a gzip file, for the two real-file rows.
    [[nodiscard]] std::filesystem::path write_table_file()
    {
        return write_gz(per_test_dir(), "f_table.json.gz", f_table_json());
    }
};

}  // namespace

// KB-01
TEST_F(KinetoSourceTable, RegionRows)
{
    auto opened = open_real(write_table_file());
    EXPECT_TRUE(opened.source->supports_table_events());
    ASSERT_EQ(opened.catalog().tracks.size(), 10u) << "the real loader did not run";

    const auto rows = read(opened, {}, region);
    ASSERT_EQ(rows.size(), 6u);
    expect_row(opened, rows[0], 1, "aten::mm", 100000, 200000);
    expect_row(opened, rows[1], 2, "cudaLaunchKernel", 110000, 120000);
    expect_row(opened, rows[2], 3, "aten::relu", 300000, 310000);
    expect_row(opened, rows[3], 4, "cudaLaunchKernel", 310000, 312000);
    expect_row(opened, rows[4], 5, "aten::add", 150000, 160000);
    expect_row(opened, rows[5], 6, "other_proc_op", 100000, 110000);

    const char* const categories[] = { "cpu_op",       "cuda_runtime", "cpu_op",
                                       "cuda_runtime", "cpu_op",       "cpu_op" };
    for(std::size_t i = 0; i < rows.size(); ++i)
    {
        EXPECT_EQ(text_of(opened, rows[i].category_id), categories[i]) << "row " << i + 1;
    }
    for(std::size_t i = 0; i < 4; ++i)
    {
        EXPECT_EQ(rows[i].thread_id, 1u) << "row " << i + 1;
    }
    EXPECT_EQ(rows[4].thread_id, 2u);
    EXPECT_EQ(rows[5].process_id, 2u);
}

// KB-02
TEST_F(KinetoSourceTable, KernelRows)
{
    auto       opened = open_table();
    const auto rows   = read(opened, {}, kernel);
    ASSERT_EQ(rows.size(), 4u);
    expect_row(opened, rows[0], 1, "kA", 130000, 140000);
    expect_row(opened, rows[1], 2, "kB", 330000, 340000);
    expect_row(opened, rows[2], 3, "kA", 400000, 420000);
    expect_row(opened, rows[3], 4, "kC", 150000, 160000);

    EXPECT_EQ(rows[0].agent_id, 1u);
    EXPECT_EQ(rows[0].stream_id, 7u);
    EXPECT_EQ(rows[0].grid_size_x, 64u);
    EXPECT_EQ(rows[0].grid_size_y, 1u);
    EXPECT_EQ(rows[0].grid_size_z, 1u);
    EXPECT_EQ(rows[0].workgroup_size_x, 32u);
    EXPECT_EQ(rows[0].workgroup_size_y, 1u);
    EXPECT_EQ(rows[0].workgroup_size_z, 1u);
    EXPECT_EQ(rows[0].group_segment_size, 16u);

    for(const std::size_t i : { 1u, 2u })
    {
        EXPECT_EQ(rows[i].grid_size_x, 1u) << "row " << i + 1;
        EXPECT_EQ(rows[i].grid_size_y, 1u) << "row " << i + 1;
        EXPECT_EQ(rows[i].grid_size_z, 1u) << "row " << i + 1;
        EXPECT_EQ(rows[i].workgroup_size_x, 1u) << "row " << i + 1;
        EXPECT_EQ(rows[i].workgroup_size_y, 1u) << "row " << i + 1;
        EXPECT_EQ(rows[i].workgroup_size_z, 1u) << "row " << i + 1;
    }

    EXPECT_EQ(rows[3].agent_id, 2u);
    EXPECT_EQ(rows[3].stream_id, 3u);
    EXPECT_EQ(rows[3].grid_size_x, 64u);
    EXPECT_EQ(rows[3].grid_size_y, 1u);
    EXPECT_EQ(rows[3].grid_size_z, 1u);
    EXPECT_EQ(rows[3].workgroup_size_x, 8u);
    EXPECT_EQ(rows[3].workgroup_size_y, 1u);
    EXPECT_EQ(rows[3].workgroup_size_z, 1u);

    for(const auto& row : rows)
    {
        EXPECT_EQ(row.thread_id, 0u) << "row " << row.id;
        EXPECT_EQ(row.tid, 0u) << "row " << row.id;
        EXPECT_EQ(row.process_id, 1u) << "row " << row.id;
        EXPECT_EQ(row.pid, 10u) << "row " << row.id;
    }
}

// KB-04
TEST_F(KinetoSourceTable, AllocRows)
{
    auto       opened = open_table();
    const auto rows   = read(opened, {}, alloc);
    ASSERT_EQ(rows.size(), 3u);

    struct expected_t
    {
        std::uint64_t start;
        std::uint64_t size;
        std::uint64_t address;
        std::uint64_t agent;
        const char*   type;
    };
    const expected_t expected[] = {
        { 120000, 4096, 1000, 1, "ALLOC" },
        { 320000, 4096, 1000, 1, "FREE" },
        { 340000, 512, 2000, 2, "ALLOC" },
    };
    for(std::size_t i = 0; i < rows.size(); ++i)
    {
        const auto& row = rows[i];
        const auto& e   = expected[i];
        EXPECT_EQ(row.id, i + 1);
        EXPECT_EQ(row.start, e.start) << "row " << i + 1;
        EXPECT_EQ(row.end, e.start) << "row " << i + 1;
        EXPECT_EQ(row.size, e.size) << "row " << i + 1;
        EXPECT_EQ(row.address, e.address) << "row " << i + 1;
        EXPECT_EQ(row.agent_id, e.agent) << "row " << i + 1;
        EXPECT_STREQ(row.mem_type, e.type) << "row " << i + 1;
        EXPECT_EQ(row.name_id, 0u) << "an allocation has no name; row " << i + 1;
        EXPECT_EQ(row.kernel_id, 0u) << "row " << i + 1;
        EXPECT_EQ(text_of(opened, row.category_id), "cpu_instant_event")
            << "row " << i + 1;
        EXPECT_EQ(row.thread_id, 1u) << "row " << i + 1;
        EXPECT_EQ(row.tid, 11u) << "row " << i + 1;
        EXPECT_EQ(row.pid, 10u) << "row " << i + 1;
    }
}

// KB-05
TEST_F(KinetoSourceTable, HipEventRows)
{
    auto       opened = open_table();
    const auto rows   = read(opened, {}, hip_event);
    ASSERT_EQ(rows.size(), 1u);
    expect_row(opened, rows[0], 1, "Stream Wait Event", 240000, 245000);
    EXPECT_EQ(text_of(opened, rows[0].category_id), "cuda_sync");
    EXPECT_EQ(rows[0].size, 9u);
    EXPECT_EQ(rows[0].address, 7u);
    EXPECT_EQ(rows[0].agent_id, 1u);
    EXPECT_EQ(rows[0].stream_id, 18446744073709551615ull);
}

// KB-06
TEST_F(KinetoSourceTable, NonDurationTypes)
{
    auto opened = open_table();
    for(const std::uint32_t type :
        { static_cast<std::uint32_t>(PH_EVENT_TYPE_REGION_SAMPLE),
          static_cast<std::uint32_t>(PH_EVENT_TYPE_PMC_COUNTER),
          static_cast<std::uint32_t>(PH_EVENT_TYPE_PMC_SAMPLE),
          memory_value })
    {
        EXPECT_TRUE(read(opened, {}, type).empty()) << "type " << type;
    }
}

// KB-07
TEST_F(KinetoSourceTable, TimeWindowInclusive)
{
    auto opened = open_table();
    EXPECT_EQ(ids_of(read(opened, with_time(125000, 135000), region)), ids_t{ 1 });
    EXPECT_EQ(ids_of(read(opened, with_time(125000, 135000), kernel)), ids_t{ 1 });

    // Touching the end of region 1 (200000) keeps it.
    EXPECT_EQ(ids_of(read(opened, with_time(200000, 200000), region)), ids_t{ 1 });
}

// KB-08
TEST_F(KinetoSourceTable, NodeFilter)
{
    auto opened = open_table();

    resolved_event_query nowhere;
    nowhere.node_id = 99;
    resolved_event_query here;
    here.node_id = 0;

    for(const auto type : table_types)
    {
        EXPECT_TRUE(read(opened, nowhere, type).empty()) << "type " << type;
        EXPECT_EQ(ids_of(read(opened, here, type)), all_ids_of_type(type))
            << "type " << type;
    }
}

// KB-09
TEST_F(KinetoSourceTable, ProcessAndThreadFilter)
{
    auto opened = open_table();

    resolved_event_query process_two;
    process_two.process_id = 2;
    resolved_event_query thread_two;
    thread_two.thread_id = 2;
    resolved_event_query thread_one;
    thread_one.thread_id = 1;

    EXPECT_EQ(ids_of(read(opened, process_two, region)), ids_t{ 6 });
    EXPECT_EQ(ids_of(read(opened, thread_two, region)), ids_t{ 5 });
    EXPECT_EQ(ids_of(read(opened, thread_one, region)), (ids_t{ 1, 2, 3, 4 }));
    EXPECT_EQ(ids_of(read(opened, thread_one, alloc)), (ids_t{ 1, 2, 3 }));
}

// KB-10
TEST_F(KinetoSourceTable, TrackFilter)
{
    auto opened = open_table();

    const auto stream_seven = with_tracks({ 4 });
    EXPECT_EQ(ids_of(read(opened, stream_seven, kernel)), (ids_t{ 1, 2, 3 }));
    EXPECT_EQ(ids_of(read(opened, stream_seven, copy)), ids_t{ 1 });

    const auto host_and_stream_three = with_tracks({ 0, 5 });
    EXPECT_EQ(ids_of(read(opened, host_and_stream_three, region)), (ids_t{ 1, 2, 3, 4 }));
    EXPECT_EQ(ids_of(read(opened, host_and_stream_three, kernel)), ids_t{ 4 });
    EXPECT_EQ(ids_of(read(opened, host_and_stream_three, copy)), ids_t{ 2 });
    EXPECT_EQ(ids_of(read(opened, host_and_stream_three, alloc)), (ids_t{ 1, 2, 3 }));
}

// KB-11
TEST_F(KinetoSourceTable, AgentFilter)
{
    auto opened = open_table();

    const auto agent_two = with_agent(2);
    EXPECT_TRUE(read(opened, agent_two, region).empty());
    EXPECT_EQ(ids_of(read(opened, agent_two, kernel)), ids_t{ 4 });
    EXPECT_TRUE(read(opened, agent_two, copy).empty());
    EXPECT_EQ(ids_of(read(opened, agent_two, alloc)), ids_t{ 3 });
    EXPECT_TRUE(read(opened, agent_two, hip_event).empty());

    const auto agent_one = with_agent(1);
    EXPECT_TRUE(read(opened, agent_one, region).empty());
    EXPECT_EQ(ids_of(read(opened, agent_one, kernel)), (ids_t{ 1, 2, 3 }));
    EXPECT_EQ(ids_of(read(opened, agent_one, copy)), ids_t{ 1 });
    EXPECT_EQ(ids_of(read(opened, agent_one, alloc)), (ids_t{ 1, 2 }));
    EXPECT_EQ(ids_of(read(opened, agent_one, hip_event)), ids_t{ 1 });
}

// KB-12
TEST_F(KinetoSourceTable, DtohCopyNotFoundBySourceAgent)
{
    auto opened = open_table();
    EXPECT_TRUE(read(opened, with_agent(2), copy).empty());

    // The copy itself is there: with no filter both copies come back.
    EXPECT_EQ(ids_of(read(opened, {}, copy)), (ids_t{ 1, 2 }));
}

// KB-13
TEST_F(KinetoSourceTable, NameSearch)
{
    auto opened = open_table();
    for(const char* spelling : { "kA", "ka" })
    {
        const auto query = with_search(opened, { spelling }, false, false);
        EXPECT_TRUE(query.has_string_filter) << spelling;
        EXPECT_EQ(ids_of(read(opened, query, kernel)), (ids_t{ 1, 3 })) << spelling;
    }
}

// KB-14
TEST_F(KinetoSourceTable, SubstringSearch)
{
    auto       opened = open_table();
    const auto query  = with_search(opened, { "aten" }, true, false);
    EXPECT_EQ(ids_of(read(opened, query, region)), (ids_t{ 1, 3, 5 }));
}

// KB-15
TEST_F(KinetoSourceTable, CategorySearch)
{
    auto opened = open_table();

    const auto without = with_search(opened, { "cpu_op" }, false, false, false);
    EXPECT_FALSE(without.string_ids.empty()) << "the category text is in the catalog";
    EXPECT_TRUE(read(opened, without, region).empty());

    const auto with = with_search(opened, { "cpu_op" }, false, false, true);
    EXPECT_EQ(ids_of(read(opened, with, region)), (ids_t{ 1, 3, 5, 6 }));

    const auto instant = with_search(opened, { "cpu_instant_event" }, false, false, true);
    EXPECT_EQ(ids_of(read(opened, instant, alloc)), (ids_t{ 1, 2, 3 }));
}

// KB-16
TEST_F(KinetoSourceTable, AllocNameNotSearched)
{
    auto opened = open_table();

    const auto source_name = with_search(opened, { "[memory]" }, false, false);
    EXPECT_FALSE(source_name.string_ids.empty()) << "the text is in the catalog";
    EXPECT_TRUE(read(opened, source_name, alloc).empty());

    const auto nothing = with_search(opened, { "zzz" }, false, false);
    EXPECT_TRUE(nothing.has_string_filter);
    EXPECT_TRUE(nothing.string_ids.empty());
    EXPECT_TRUE(read(opened, nothing, region).empty());
    EXPECT_TRUE(read(opened, nothing, kernel).empty());
}

// KB-17
TEST_F(KinetoSourceTable, PartialSearch)
{
    auto       opened = open_table();
    const auto query  = with_search(opened, { "aten::mm", "kC" }, false, true);
    EXPECT_EQ(ids_of(read(opened, query, region)), ids_t{ 1 });
    EXPECT_EQ(ids_of(read(opened, query, kernel)), ids_t{ 4 });
}

// KB-18
TEST_F(KinetoSourceTable, EventTypesFilter)
{
    auto opened = open_table();

    resolved_event_query kernels_only;
    kernels_only.event_types = { kernel };
    EXPECT_TRUE(read(opened, kernels_only, region).empty());
    EXPECT_EQ(ids_of(read(opened, kernels_only, kernel)), (ids_t{ 1, 2, 3, 4 }));
}

// KB-19
TEST_F(KinetoSourceTable, PagingByCapacity)
{
    auto opened = open_table();
    EXPECT_EQ(ids_of(read(opened, {}, region, 0, unbounded, 2)), (ids_t{ 1, 2 }));
    EXPECT_EQ(ids_of(read(opened, {}, region, 2, unbounded, 2)), (ids_t{ 3, 4 }));
}

// KB-20
TEST_F(KinetoSourceTable, PagingByLastIdInclusive)
{
    auto opened = open_table();
    EXPECT_EQ(ids_of(read(opened, {}, region, 2, 4)), (ids_t{ 3, 4 }));
    EXPECT_TRUE(read(opened, {}, region, 6, unbounded).empty());
    EXPECT_TRUE(read(opened, {}, kernel, 0, 0).empty());
}

// KB-21
TEST_F(KinetoSourceTable, NullRowsAndZeroCapacity)
{
    auto opened = open_table();

    // A zero capacity writes nothing: the buffer keeps its bytes.
    ph_table_event untouched{};
    untouched.id       = 12345;
    ph_table_event row = untouched;
    EXPECT_EQ(opened.source->read_table_events({}, region, 0, unbounded, &row, 0), 0u);
    EXPECT_EQ(row.id, untouched.id);

    EXPECT_EQ(opened.source->read_table_events({}, region, 0, unbounded, nullptr, 100),
              0u);
}

// KB-22
TEST_F(KinetoSourceTable, EmptyStringIdsMeansNoRows)
{
    auto opened = open_table();

    resolved_event_query query;
    query.has_string_filter = true;
    EXPECT_TRUE(query.string_ids.empty());
    EXPECT_TRUE(read(opened, query, region).empty());
    EXPECT_TRUE(read(opened, query, kernel).empty());
}

// KB-23
TEST_F(KinetoSourceTable, MemoryActivityAllTracks)
{
    auto       opened = open_table();
    const auto rows   = read(opened, with_tracks({ 6, 7, 8, 9 }), memory_value);
    EXPECT_EQ(ids_of(rows), (ids_t{ 1, 2, 3, 4, 5, 6 }));
    EXPECT_EQ(values_of(rows), (std::vector<double>{ 4096, 8192, 0, 8192, 512, 4096 }));
}

// KB-24
TEST_F(KinetoSourceTable, MemoryActivityUnfiltered)
{
    auto opened = open_table();
    EXPECT_TRUE(read(opened, {}, memory_value).empty());
}

// KB-25
TEST_F(KinetoSourceTable, MemoryActivityFilters)
{
    auto opened = open_table();

    auto by_agent         = with_tracks({ 6, 7, 8, 9 });
    by_agent.agent_id     = 1;
    const auto agent_rows = read(opened, by_agent, memory_value);
    EXPECT_EQ(agent_rows.size(), 4u);
    EXPECT_EQ(ids_of(agent_rows), (ids_t{ 1, 2, 3, 4 }));

    auto by_time         = with_tracks({ 6, 7, 8, 9 });
    by_time.time         = time_window{ 110000, 130000 };
    const auto time_rows = read(opened, by_time, memory_value);
    EXPECT_EQ(ids_of(time_rows), (ids_t{ 1, 2 }));
    EXPECT_EQ(values_of(time_rows), (std::vector<double>{ 4096, 8192 }));

    const auto track_six = read(opened, with_tracks({ 6 }), memory_value);
    EXPECT_EQ(ids_of(track_six), (ids_t{ 1, 3 }));
    EXPECT_EQ(values_of(track_six), (std::vector<double>{ 4096, 0 }));

    // Track 0 holds no memory points, so it adds nothing.
    const auto with_host = read(opened, with_tracks({ 0, 6 }), memory_value);
    EXPECT_EQ(ids_of(with_host), (ids_t{ 1, 3 }));
    EXPECT_EQ(values_of(with_host), (std::vector<double>{ 4096, 0 }));
}

// KB-26
TEST_F(KinetoSourceTable, MemoryActivityPaging)
{
    auto       opened = open_table();
    const auto all    = with_tracks({ 6, 7, 8, 9 });

    EXPECT_EQ(ids_of(read(opened, all, memory_value, 0, unbounded, 3)),
              (ids_t{ 1, 2, 3 }));

    const auto window = read(opened, all, memory_value, 2, 4);
    EXPECT_EQ(ids_of(window), (ids_t{ 3, 4 }));
    EXPECT_EQ(values_of(window), (std::vector<double>{ 0, 8192 }));
}

// KB-27 (D-2: red until 045)
TEST_F(KinetoSourceTable, MemoryActivityPagingCap1)
{
    auto opened = open_real(write_table_file());
    ASSERT_EQ(opened.catalog().tracks.size(), 10u) << "the real loader did not run";

    const auto all = with_tracks({ 6, 7, 8, 9 });

    std::vector<double> seen;
    std::uint64_t       after = 0;
    for(int page = 0; page < 50; ++page)
    {
        const auto rows = read(opened, all, memory_value, after, unbounded, 1);
        if(rows.empty()) break;
        seen.push_back(rows.front().value);
        after = rows.front().id;
    }

    // Every point once.
    EXPECT_EQ(seen.size(), 6u);
    std::sort(seen.begin(), seen.end());
    EXPECT_EQ(seen, (std::vector<double>{ 0, 512, 4096, 4096, 8192, 8192 }));
}

// KB-28
TEST_F(KinetoSourceTable, IdSpans)
{
    auto opened = open_table();

    const std::pair<std::uint32_t, std::uint64_t> expected[] = {
        { region, 6 }, { kernel, 4 }, { copy, 2 }, { alloc, 3 }, { hip_event, 1 }
    };
    for(const auto& [type, last_id] : expected)
    {
        std::uint64_t first = 99;
        std::uint64_t last  = 99;
        EXPECT_TRUE(opened.source->table_event_id_span(type, first, last))
            << "type " << type;
        EXPECT_EQ(first, 1u) << "type " << type;
        EXPECT_EQ(last, last_id) << "type " << type;
    }
}

// KB-29
TEST_F(KinetoSourceTable, IdSpanUnservedTypes)
{
    auto opened = open_table();

    std::uint64_t first = 99;
    std::uint64_t last  = 99;
    EXPECT_TRUE(
        opened.source->table_event_id_span(PH_EVENT_TYPE_REGION_SAMPLE, first, last));
    EXPECT_EQ(first, 1u);
    EXPECT_EQ(last, 6u);

    for(const std::uint32_t type :
        { static_cast<std::uint32_t>(PH_EVENT_TYPE_PMC_COUNTER),
          static_cast<std::uint32_t>(PH_EVENT_TYPE_PMC_SAMPLE) })
    {
        first = 99;
        last  = 99;
        EXPECT_FALSE(opened.source->table_event_id_span(type, first, last))
            << "type " << type;
        EXPECT_EQ(first, 0u) << "type " << type;
        EXPECT_EQ(last, 0u) << "type " << type;
    }

    first = 99;
    last  = 99;
    EXPECT_TRUE(opened.source->table_event_id_span(memory_value, first, last));
    EXPECT_EQ(first, 1u);
    EXPECT_EQ(last, 6u);
}

// KB-30
TEST_F(KinetoSourceTable, IdSpanZeroedFirst)
{
    auto opened = open_table();

    std::uint64_t first = 99;
    std::uint64_t last  = 99;
    EXPECT_FALSE(
        opened.source->table_event_id_span(PH_EVENT_TYPE_PMC_COUNTER, first, last));
    EXPECT_EQ(first, 0u);
    EXPECT_EQ(last, 0u);
}

// KB-31
TEST_F(KinetoSourceTable, SummariesByName)
{
    auto opened = open_table();

    std::vector<name_duration_summary_t> rows;
    ASSERT_TRUE(opened.source->summarize_name_durations({}, region, rows));

    struct expected_t
    {
        const char*   name;
        std::uint64_t count;
        std::uint64_t min;
        std::uint64_t max;
        std::uint64_t total;
    };
    const expected_t expected[] = {
        { "aten::add", 1, 10000, 10000, 10000 },
        { "aten::mm", 1, 100000, 100000, 100000 },
        { "aten::relu", 1, 10000, 10000, 10000 },
        { "cudaLaunchKernel", 2, 2000, 10000, 12000 },
        { "other_proc_op", 1, 10000, 10000, 10000 },
    };
    ASSERT_EQ(rows.size(), std::size(expected));
    for(std::size_t i = 0; i < rows.size(); ++i)
    {
        EXPECT_EQ(rows[i].name, expected[i].name) << "row " << i;
        EXPECT_EQ(rows[i].count, expected[i].count) << rows[i].name;
        EXPECT_EQ(rows[i].min_duration, expected[i].min) << rows[i].name;
        EXPECT_EQ(rows[i].max_duration, expected[i].max) << rows[i].name;
        EXPECT_EQ(rows[i].total_duration, expected[i].total) << rows[i].name;
    }
}

// KB-32
TEST_F(KinetoSourceTable, SummariesKernelsAndAllocs)
{
    auto opened = open_table();

    std::vector<name_duration_summary_t> kernels;
    ASSERT_TRUE(opened.source->summarize_name_durations({}, kernel, kernels));
    ASSERT_EQ(kernels.size(), 3u);
    EXPECT_EQ(kernels[0].name, "kA");
    EXPECT_EQ(kernels[0].count, 2u);
    EXPECT_EQ(kernels[0].min_duration, 10000u);
    EXPECT_EQ(kernels[0].max_duration, 20000u);
    EXPECT_EQ(kernels[0].total_duration, 30000u);
    EXPECT_EQ(kernels[1].name, "kB");
    EXPECT_EQ(kernels[1].count, 1u);
    EXPECT_EQ(kernels[1].total_duration, 10000u);
    EXPECT_EQ(kernels[2].name, "kC");
    EXPECT_EQ(kernels[2].count, 1u);
    EXPECT_EQ(kernels[2].total_duration, 10000u);

    std::vector<name_duration_summary_t> allocs;
    ASSERT_TRUE(opened.source->summarize_name_durations({}, alloc, allocs));
    ASSERT_EQ(allocs.size(), 2u);
    EXPECT_EQ(allocs[0].name, "ALLOC");
    EXPECT_EQ(allocs[0].count, 2u);
    EXPECT_EQ(allocs[1].name, "FREE");
    EXPECT_EQ(allocs[1].count, 1u);
    for(const auto& row : allocs)
    {
        EXPECT_EQ(row.min_duration, 0u) << row.name;
        EXPECT_EQ(row.max_duration, 0u) << row.name;
        EXPECT_EQ(row.total_duration, 0u) << row.name;
    }
}

// KB-33
TEST_F(KinetoSourceTable, SummariesNoMatch)
{
    auto opened = open_table();

    resolved_event_query nowhere;
    nowhere.node_id = 99;

    std::vector<name_duration_summary_t> rows(1);
    rows.front().name = "stale";
    EXPECT_TRUE(opened.source->summarize_name_durations(nowhere, region, rows));
    EXPECT_TRUE(rows.empty());

    // A type the table does not serve, or one the query does not ask for, is also an
    // answer of no rows.
    for(const std::uint32_t type :
        { static_cast<std::uint32_t>(PH_EVENT_TYPE_REGION_SAMPLE),
          static_cast<std::uint32_t>(PH_EVENT_TYPE_PMC_COUNTER),
          memory_value })
    {
        rows.assign(1, name_duration_summary_t{});
        EXPECT_TRUE(opened.source->summarize_name_durations({}, type, rows)) << type;
        EXPECT_TRUE(rows.empty()) << "type " << type;
    }

    resolved_event_query kernels_only;
    kernels_only.event_types = { kernel };
    rows.assign(1, name_duration_summary_t{});
    EXPECT_TRUE(opened.source->summarize_name_durations(kernels_only, region, rows));
    EXPECT_TRUE(rows.empty());

    // A region has no agent, and a string filter that matched nothing matches no row.
    rows.assign(1, name_duration_summary_t{});
    EXPECT_TRUE(opened.source->summarize_name_durations(with_agent(1), region, rows));
    EXPECT_TRUE(rows.empty());

    resolved_event_query no_string;
    no_string.has_string_filter = true;
    rows.assign(1, name_duration_summary_t{});
    EXPECT_TRUE(opened.source->summarize_name_durations(no_string, region, rows));
    EXPECT_TRUE(rows.empty());
}

// KB-34
TEST_F(KinetoSourceTable, PublishedFieldDefaults)
{
    auto opened = open_table();

    const auto kernels = read(opened, {}, kernel);
    ASSERT_FALSE(kernels.empty());
    EXPECT_EQ(kernels[0].private_segment_size, 0u);
    EXPECT_EQ(kernels[0].static_group_segment_size, 0u);
    EXPECT_EQ(kernels[0].static_private_segment_size, 0u);
    EXPECT_EQ(kernels[0].queue_id, 0u);

    const auto regions = read(opened, {}, region);
    ASSERT_FALSE(regions.empty());
    EXPECT_EQ(regions[0].address, 0u);
    EXPECT_EQ(regions[0].src_address, 0u);
    EXPECT_EQ(regions[0].size, 0u);
    EXPECT_EQ(regions[0].value, 0.0);
}

}  // namespace profiler_hub::test
