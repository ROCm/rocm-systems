// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Slice S9, hostile inputs to the table reads (KBX-01 to KBX-04). The source runs over a
// fake store loader that returns derive_store(trace); the request path is made up and
// never opened.

#include "common/thread_pool.hpp"
#include "event_query.hpp"
#include "fakes/fake_store_loader.hpp"
#include "fakes/trace_builder.hpp"
#include "format_source.hpp"
#include "formats/pytorch/pytorch_source.hpp"
#include "profiler-hub/c/profiler_hub_types.h"

#include <gtest/gtest.h>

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

constexpr std::uint32_t table_types[] = {
    PH_EVENT_TYPE_REGION,      PH_EVENT_TYPE_KERNEL_DISPATCH,
    PH_EVENT_TYPE_MEMORY_COPY, PH_EVENT_TYPE_MEMORY_ALLOCATE,
    PH_EVENT_TYPE_HIP_EVENT,
};

struct opened_t
{
    std::shared_ptr<fake_store_stats_t>      stats;
    std::unique_ptr<pytorch::pytorch_source> source;
};

[[nodiscard]] opened_t
open_fake(loaded_trace_t trace)
{
    auto loader = std::make_shared<fake_store_loader>(
        fake_store_script_t{}.returning(pytorch::derive_store(std::move(trace))));

    opened_t opened;
    opened.stats  = loader->stats();
    opened.source = std::make_unique<pytorch::pytorch_source>(
        source_request_t{
            made_up_path,
            "uuid",
            { reader_types::trace_schema_t::pytorch_kineto, version_t{ 1, 0, 0 } } },
        std::shared_ptr<const pytorch::store_loader>{ loader });

    common::thread_pool workers{ 1 };
    opened.source->load_catalog(workers, catalog_cache_t{});

    EXPECT_EQ(opened.stats->load_calls, 1u);
    EXPECT_EQ(opened.stats->paths, std::vector<std::string>{ made_up_path });
    return opened;
}

[[nodiscard]] std::vector<ph_table_event>
read(opened_t&                   opened,
     const resolved_event_query& query,
     std::uint32_t               type,
     std::uint64_t               after    = 0,
     std::uint64_t               last     = unbounded,
     std::uint32_t               capacity = 100)
{
    std::vector<ph_table_event> rows(capacity);
    const auto                  count =
        opened.source->read_table_events(query, type, after, last, rows.data(), capacity);
    EXPECT_LE(count, capacity);
    rows.resize(std::min(count, capacity));
    return rows;
}

[[nodiscard]] std::vector<std::uint64_t>
ids_of(const std::vector<ph_table_event>& rows)
{
    std::vector<std::uint64_t> ids;
    for(const auto& row : rows)
    {
        ids.push_back(row.id);
    }
    return ids;
}

}  // namespace

// KBX-01 (D-16: red until 046). An inverted window (start after end) matches nothing.
// overlaps() tests each end on its own, so the straddling row [0, 20] passes both tests
// for the window [10, 5] and is wrongly kept.
TEST(KinetoTableFake, InvertedWindowMatchesNothing)
{
    auto opened = open_fake(f_table_with_straddling_row());

    // Control: without a window the straddling row is read.
    EXPECT_EQ(read(opened, {}, PH_EVENT_TYPE_REGION).size(), 7u);

    resolved_event_query inverted;
    inverted.time = time_window{ 10, 5 };

    for(const auto type : table_types)
    {
        EXPECT_TRUE(read(opened, inverted, type).empty()) << "type " << type;
    }

    std::vector<name_duration_summary_t> summaries;
    EXPECT_TRUE(opened.source->summarize_name_durations(
        inverted, PH_EVENT_TYPE_REGION, summaries));
    EXPECT_TRUE(summaries.empty());
}

// KBX-02. A cursor at the largest id has nothing after it.
TEST(KinetoTableFake, CursorAtMaxId)
{
    auto opened = open_fake(f_table_trace());
    for(const auto type : table_types)
    {
        EXPECT_TRUE(read(opened, {}, type, unbounded, unbounded).empty())
            << "type " << type;
    }
}

// KBX-03. A capacity of UINT32_MAX does not size anything: the source writes only the
// rows that match. The buffer holds 8 rows and the type has 3; the call returns 3 and
// the slots after them keep their sentinel.
TEST(KinetoTableFake, HugeCapacityWritesOnlyMatches)
{
    auto opened = open_fake(f_table_trace());

    constexpr std::size_t slots = 8;
    ph_table_event        sentinel{};
    sentinel.id = 777777;
    std::vector<ph_table_event> rows(slots, sentinel);

    const auto count =
        opened.source->read_table_events({},
                                         PH_EVENT_TYPE_MEMORY_ALLOCATE,
                                         0,
                                         unbounded,
                                         rows.data(),
                                         std::numeric_limits<std::uint32_t>::max());
    ASSERT_EQ(count, 3u);

    for(std::size_t i = 0; i < count; ++i)
    {
        EXPECT_EQ(rows[i].id, i + 1) << "slot " << i;
    }
    for(std::size_t i = count; i < slots; ++i)
    {
        EXPECT_EQ(rows[i].id, sentinel.id) << "slot " << i << " was written";
    }
}

// KBX-04. A search string of 1 MiB, or one with an embedded NUL, resolves to no string
// and reads no rows; neither crashes.
TEST(KinetoTableFake, HostileSearchStrings)
{
    auto opened = open_fake(f_table_trace());

    const std::string huge(1024 * 1024, 'a');
    const std::string with_nul("aten\0::mm", 9);

    for(const auto& text : { huge, with_nul })
    {
        resolved_event_query query;
        query.search_strings = { text };
        resolve_event_query_strings(*opened.source->catalog(), query, false, false);
        EXPECT_TRUE(query.has_string_filter);
        EXPECT_TRUE(query.string_ids.empty()) << "size " << text.size();

        EXPECT_TRUE(read(opened, query, PH_EVENT_TYPE_REGION).empty())
            << "size " << text.size();
        EXPECT_TRUE(read(opened, query, PH_EVENT_TYPE_KERNEL_DISPATCH).empty())
            << "size " << text.size();
    }
}

}  // namespace profiler_hub::test
