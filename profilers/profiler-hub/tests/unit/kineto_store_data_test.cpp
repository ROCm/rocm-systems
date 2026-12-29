// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// S6: values a real file cannot hold, fed to derive_store and fill_catalog (plan rows
// KSX-01 .. KSX-08 and KCX-01 .. KCX-04). Every row passes the data through a trace or a
// store built by hand; none reads a file, so none needs the Kineto test data.

#include "fakes/trace_builder.hpp"

#include "formats/pytorch/pytorch_catalog.hpp"
#include "formats/pytorch/pytorch_store.hpp"
#include "reader_catalog.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace profiler_hub::test
{
namespace
{
using pytorch::derive_store;
using pytorch::fill_catalog;
using pytorch::store_track_t;

constexpr auto k_u64_max = std::numeric_limits<std::uint64_t>::max();

// Every index the store holds points inside the table it names.
void
expect_in_range(const pytorch_store_t& store)
{
    for(const auto& track : store.tracks)
    {
        for(const auto& row : track.rows)
        {
            EXPECT_LT(row.name_id, store.names.size()) << track.name;
            EXPECT_LT(row.event, store.events.size()) << track.name;
            EXPECT_GE(row.end, row.start) << track.name;
        }
    }
    for(const auto& flow : store.flows)
    {
        EXPECT_LT(flow.event, store.events.size());
    }
    for(const auto& event : store.events)
    {
        EXPECT_LT(event.name_id, store.names.size());
        EXPECT_LT(event.cat_id, store.cat_classes.size());
    }
}

// The outcome of a derive: it threw (what()), or it returned a store.
struct derived_t
{
    std::optional<pytorch_store_t> store;
    std::string                    error;
};

derived_t
derive(loaded_trace_t trace)
{
    derived_t out;
    try
    {
        out.store = derive_store(std::move(trace));
    } catch(const std::exception& e)
    {
        out.error = e.what();
    }
    return out;
}

// KSX-01: an event that names a string the table does not have.
TEST(KinetoStoreDerive, NameIdOutOfRange)
{
    auto trace = f_min_trace();
    set_name_id(trace, 0, 9999);
    ASSERT_EQ(trace.events[0].name_id, 9999U);
    ASSERT_LT(trace.names.size(), 9999U) << "the id must be out of range in the input";

    const auto out = derive(std::move(trace));
    if(out.store)
    {
        SCOPED_TRACE("derive returned a store");
        expect_in_range(*out.store);
    }
    else
    {
        EXPECT_FALSE(out.error.empty());
    }
}

// KSX-02: a category index past the category table.
TEST(KinetoStoreDerive, CategoryIndexOutOfRange)
{
    auto trace = f_min_trace();
    set_cat_id(trace, 0, 9999);
    ASSERT_EQ(trace.events[0].cat_id, 9999U);
    ASSERT_LT(trace.cats.size(), 9999U) << "the index must be out of range in the input";

    const auto out = derive(std::move(trace));
    if(out.store)
    {
        SCOPED_TRACE("derive returned a store");
        expect_in_range(*out.store);
    }
    else
    {
        EXPECT_FALSE(out.error.empty());
    }
}

// KSX-03: cat_classes one entry shorter, and one entry longer, than the category table.
TEST(KinetoStoreDerive, CatClassesLengthMismatch)
{
    {
        SCOPED_TRACE("one class fewer than categories");
        auto trace = f_table_trace();
        drop_last_cat_class(trace);
        ASSERT_EQ(trace.cat_classes.size() + 1, trace.cats.size());

        const auto out = derive(std::move(trace));
        if(out.store)
        {
            expect_in_range(*out.store);
        }
        else
        {
            EXPECT_FALSE(out.error.empty());
        }
    }
    {
        SCOPED_TRACE("one class more than categories");
        auto trace = f_table_trace();
        add_extra_cat_class(trace);
        ASSERT_EQ(trace.cat_classes.size(), trace.cats.size() + 1);

        const auto out = derive(std::move(trace));
        if(out.store)
        {
            expect_in_range(*out.store);
        }
        else
        {
            EXPECT_FALSE(out.error.empty());
        }
    }
}

// KSX-04: ts + dur at the top of the range. A base time that does not fit an int64 is
// rejected; an event time at the top of the int64 range ends no earlier than it starts.
TEST(KinetoStoreDerive, TimestampPlusDurationOverflows)
{
    {
        SCOPED_TRACE("base time past the int64 range");
        auto trace = f_min_trace();
        overflow_base_time(trace);
        ASSERT_GT(trace.base_time_ns,
                  static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()));

        const auto out = derive(std::move(trace));
        if(out.store)
        {
            for(const auto& track : out.store->tracks)
            {
                for(const auto& row : track.rows)
                {
                    EXPECT_GE(row.end, row.start);
                }
            }
        }
        else
        {
            EXPECT_EQ(out.error, "timestamp out of range");
        }
    }
    {
        SCOPED_TRACE("event time at the top of the int64 range");
        auto trace = f_min_trace();
        overflow_event_time(trace);
        ASSERT_EQ(trace.events[0].ts_ns, std::numeric_limits<std::int64_t>::max() - 5);
        ASSERT_EQ(trace.events[0].dur_ns, 100);

        const auto out = derive(std::move(trace));
        if(out.store)
        {
            ASSERT_EQ(out.store->tracks.size(), 1U);
            ASSERT_EQ(out.store->tracks[0].rows.size(), 1U);
            const auto& row = out.store->tracks[0].rows[0];
            EXPECT_GE(row.end, row.start);
            EXPECT_EQ(row.end - row.start, 100U);
        }
        else
        {
            EXPECT_EQ(out.error, "timestamp out of range");
        }
    }
}

// KSX-05: totals below zero. derive_store keeps the sample as read, signed; the point
// itself is excluded where the memory tracks are made (DL-013), which is outside this
// file's reach, so this row asserts that no signed-to-unsigned wrap or index reaches the
// store.
TEST(KinetoStoreDerive, NegativeMemoryTotals)
{
    for(const std::int64_t total : { std::int64_t{ -1 }, std::int64_t{ -1000 } })
    {
        SCOPED_TRACE("total " + std::to_string(total));
        auto trace = f_table_trace();
        set_memory_totals(trace, total, total);
        ASSERT_FALSE(trace.memory.empty());
        for(const auto& m : trace.memory)
        {
            ASSERT_EQ(m.allocated, total);
            ASSERT_EQ(m.reserved, total);
        }

        const auto out = derive(std::move(trace));
        ASSERT_TRUE(out.store) << out.error;
        expect_in_range(*out.store);
        ASSERT_EQ(out.store->memory.size(), 3U);
        for(const auto& m : out.store->memory)
        {
            EXPECT_EQ(m.allocated, total);
            EXPECT_EQ(m.reserved, total);
        }
    }
}

// KSX-06: the largest and smallest ids a trace can carry, on the kernel of F-GPU.
TEST(KinetoStoreDerive, ExtremeDeviceAndThreadIds)
{
    auto trace = f_gpu_trace();
    set_extreme_ids(trace, 2);
    ASSERT_EQ(trace.events[2].device, std::numeric_limits<std::int32_t>::max());
    ASSERT_EQ(trace.events[2].pid, std::numeric_limits<std::int32_t>::min());
    ASSERT_EQ(trace.events[2].tid, -1);

    const auto out = derive(std::move(trace));
    ASSERT_TRUE(out.store) << out.error;
    expect_in_range(*out.store);

    const store_track_t* stream = nullptr;
    for(const auto& track : out.store->tracks)
    {
        if(track.category == rt::track_kind_t::stream) stream = &track;
    }
    ASSERT_NE(stream, nullptr);
    EXPECT_EQ(stream->agent_id,
              static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + 1)
        << "the device plus one, without a wrap";
    ASSERT_EQ(stream->rows.size(), 1U);
    EXPECT_EQ(stream->rows[0].event, 2U);
}

// KSX-07: 100 000 events at the same time come back in file order.
TEST(KinetoStoreDerive, TiedEventsKeepFileOrder)
{
    constexpr std::size_t k_count = 100'000;
    auto                  trace   = tied_cpu_ops(k_count, 5);
    ASSERT_EQ(trace.events.size(), k_count);

    const auto out = derive(std::move(trace));
    ASSERT_TRUE(out.store) << out.error;
    expect_in_range(*out.store);
    ASSERT_EQ(out.store->tracks.size(), 1U);
    const auto& rows = out.store->tracks[0].rows;
    ASSERT_EQ(rows.size(), k_count);
    for(std::size_t i = 0; i < rows.size(); ++i)
    {
        if(rows[i].event != i)
        {
            FAIL() << "row " << i << " is event " << rows[i].event;
        }
    }
}

// KSX-08: flow ends that match no event are dropped, or the derive throws; nothing
// dangles.
TEST(KinetoStoreDerive, FlowsWithoutEvents)
{
    auto trace = f_min_trace();
    add_flows_without_events(trace);
    ASSERT_EQ(trace.flows.size(), 2U);
    const auto event_count = trace.events.size();

    const auto out = derive(std::move(trace));
    if(out.store)
    {
        expect_in_range(*out.store);
        EXPECT_EQ(out.store->events.size(), event_count);
        EXPECT_TRUE(out.store->flows.empty()) << "no flow end holds an event";
    }
    else
    {
        EXPECT_FALSE(out.error.empty());
    }
}

// ---------------------------------------------------------------------------------------
// fill_catalog
// ---------------------------------------------------------------------------------------

// KCX-01: a track whose pid has no process name still has a process, and every pointer
// on every track resolves in the catalog.
TEST(KinetoCatalogData, PidWithoutProcess)
{
    auto store = derive_store(f_gpu_trace());
    store.process_names.clear();
    store.process_sort.clear();

    store_track_t extra{};
    extra.id       = static_cast<std::uint32_t>(store.tracks.size());
    extra.name     = "Thread 99";
    extra.category = rt::track_kind_t::thread;
    extra.pid      = 4242;
    extra.tid      = 99;
    extra.rows     = store.tracks.front().rows;
    store.tracks.push_back(extra);

    reader_catalog_t catalog;
    ASSERT_NO_THROW((void) fill_catalog(catalog, store));

    ASSERT_EQ(catalog.tracks.size(), store.tracks.size());
    for(const auto& track : catalog.tracks)
    {
        SCOPED_TRACE(track->name);
        ASSERT_NE(track->process_info, nullptr);
        EXPECT_EQ(catalog.processes_by_id.count(track->process_info->id), 1U);
        EXPECT_TRUE(track->process_info->command.empty()) << "no name was given";
        if(track->category == rt::track_kind_t::stream)
        {
            EXPECT_EQ(catalog.agents_by_id.count(track->agent_id), 1U);
        }
    }
    const auto* extra_track = catalog.tracks.back().get();
    EXPECT_EQ(extra_track->process_info->pid, 4242U);
    ASSERT_NE(extra_track->thread_info, nullptr);
    EXPECT_EQ(extra_track->thread_info->parent_process_id, 4242U);
}

// KCX-02: a device named by more than one source is one agent. The device list is a map
// and cannot hold the id twice, so the sources are the device list, a stream track and a
// memory sample, all on device 3.
TEST(KinetoCatalogData, DuplicateDeviceIds)
{
    auto store = derive_store(f_gpu_trace());
    store.device_names.clear();
    store.device_json.clear();
    store.device_names[3] = "Third GPU";

    ASSERT_EQ(store.tracks.size(), 2U);
    for(auto& track : store.tracks)
    {
        if(track.category == rt::track_kind_t::stream) track.agent_id = 4;
    }
    memory_sample_t sample;
    sample.device_type = 1;
    sample.device_id   = 3;
    store.memory.push_back(sample);

    reader_catalog_t catalog;
    ASSERT_NO_THROW((void) fill_catalog(catalog, store));

    std::size_t with_id_4 = 0;
    for(const auto& agent : catalog.agents)
    {
        if(agent->id == 4) ++with_id_4;
    }
    EXPECT_EQ(with_id_4, 1U);
    ASSERT_EQ(catalog.agents.size(), 1U);
    EXPECT_EQ(catalog.agents[0]->id, 4U);
    EXPECT_EQ(catalog.agents[0]->name, "GPU 3");
    EXPECT_EQ(catalog.agents[0]->product_name, "Third GPU");
    EXPECT_EQ(catalog.agents_by_id.size(), 1U);
}

// KCX-03: a track with no rows is kept, with an event_count of 0.
// FLAG (DL-014): this is the ruling the team reviews at PR time; it is not closed. By
// the file route such a track does not exist today (a thread named only by thread_name
// metadata gets no track), so only a store built by hand reaches this row.
TEST(KinetoCatalogData, TrackWithZeroRows)
{
    auto store = derive_store(f_min_trace());
    ASSERT_EQ(store.tracks.size(), 1U);
    store.tracks[0].rows.clear();

    reader_catalog_t catalog;
    ASSERT_NO_THROW((void) fill_catalog(catalog, store));

    ASSERT_EQ(catalog.tracks.size(), 1U) << "DL-014: the empty track is kept";
    EXPECT_EQ(catalog.tracks[0]->event_count, 0U);
    EXPECT_EQ(catalog.tracks[0]->name, store.tracks[0].name);
    ASSERT_NE(catalog.tracks[0]->process_info, nullptr);
}

// KCX-04: a stream id of UINT64_MAX (the device-wide lane) builds without overflow.
TEST(KinetoCatalogData, StreamIdMax)
{
    auto store                    = derive_store(f_gpu_trace());
    store.thread_names[{ 0, -1 }] = "device wide";

    std::size_t streams = 0;
    for(auto& track : store.tracks)
    {
        if(track.category == rt::track_kind_t::stream)
        {
            track.stream_id = k_u64_max;
            ++streams;
        }
    }
    ASSERT_EQ(streams, 1U);

    reader_catalog_t catalog;
    ASSERT_NO_THROW((void) fill_catalog(catalog, store));

    ASSERT_EQ(catalog.streams.size(), 1U);
    EXPECT_EQ(catalog.streams[0]->stream_id, k_u64_max);
    EXPECT_EQ(catalog.streams[0]->name, "device wide")
        << "the id reads back as -1 when the name is looked up";
    ASSERT_EQ(catalog.stream_hardware_links.size(), 1U);
    EXPECT_EQ(catalog.stream_hardware_links[0].stream_id, k_u64_max);
    for(const auto& track : catalog.tracks)
    {
        if(track->category == rt::track_kind_t::stream)
        {
            EXPECT_EQ(track->stream_id, k_u64_max);
        }
    }
}
}  // namespace
}  // namespace profiler_hub::test
