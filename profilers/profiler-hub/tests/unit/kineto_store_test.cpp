// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// S6: what the store makes of a loaded trace (plan rows KS-01 .. KS-31). The rows take a
// hand-assembled trace (kineto_store_fx.hpp) through derive_store; the binding tests at
// the end check that load_kineto reads the JSON text of each fixture into that same
// trace. KS-01, KS-02, KS-03, KS-21 and KS-28 read a file through load_store, and KS-31
// reads the committed traces.

#include "kineto_fixture.hpp"
#include "kineto_store_fx.hpp"

#include "formats/pytorch/kineto_loader.hpp"
#include "formats/pytorch/kineto_production.hpp"
#include "formats/pytorch/pytorch_store.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace profiler_hub::test
{
namespace
{
using namespace sfx;
using pytorch::bound_flow_t;
using pytorch::derive_store;
using pytorch::load_store;
using pytorch::store_row_t;
using pytorch::store_track_t;
using rt::event_type_t;
using rt::track_kind_t;

constexpr std::uint64_t k_device_wide = std::numeric_limits<std::uint64_t>::max();

pytorch_store_t
store_of(const fixture_t& f)
{
    return derive_store(loaded_trace_t{ f.trace });
}

const store_track_t*
find_track(const pytorch_store_t& store, std::string_view name)
{
    for(const auto& track : store.tracks)
    {
        if(track.name == name) return &track;
    }
    return nullptr;
}

std::vector<std::string>
row_names(const pytorch_store_t& store, const store_track_t& track)
{
    std::vector<std::string> names;
    for(const auto& row : track.rows)
    {
        names.push_back(store.names.at(row.name_id));
    }
    return names;
}

// The track that holds the row named @p row_name.
const store_track_t*
track_of_row(const pytorch_store_t& store, std::string_view row_name)
{
    for(const auto& track : store.tracks)
    {
        for(const auto& row : track.rows)
        {
            if(store.names.at(row.name_id) == row_name) return &track;
        }
    }
    return nullptr;
}

const store_row_t*
find_row(const pytorch_store_t& store, std::string_view row_name)
{
    for(const auto& track : store.tracks)
    {
        for(const auto& row : track.rows)
        {
            if(store.names.at(row.name_id) == row_name) return &row;
        }
    }
    return nullptr;
}

// Writes the fixture's JSON text to a file of the running test and returns its path.
std::string
write_fixture(const fixture_t& f, std::string_view name = "fixture.json")
{
    return write_text(per_test_dir_path(), name, f.json).string();
}

std::string
write_json(std::string_view name, std::string_view text)
{
    return write_text(per_test_dir_path(), name, text).string();
}

// The message of the std::runtime_error that @p fn throws, or a note that it threw
// nothing else.
template <class Fn>
std::string
runtime_error_of(Fn&& fn)
{
    try
    {
        fn();
    } catch(const std::runtime_error& e)
    {
        return e.what();
    } catch(...)
    {
        return "<not a std::runtime_error>";
    }
    return "<no exception>";
}

class KinetoStore : public KinetoFixture
{};

// ---------------------------------------------------------------------------------------
// The fixtures. Every value is derived by hand from the JSON text of the fixture.
// ---------------------------------------------------------------------------------------

// F-SORT: two events at 300 with different lengths, two identical at 400, one early.
fixture_t
f_sort()
{
    fx_t f;
    f.ev(cpu("short", 10, 11, 300, 5));
    f.ev(cpu("long", 10, 11, 300, 50));
    f.ev(cpu("x1", 10, 11, 400, 5));
    f.ev(cpu("x2", 10, 11, 400, 5));
    f.ev(cpu("early", 10, 11, 50, 10));
    return f.finish();
}

// The events of F-LANES, in file order: k0a, k0b, k1, c0, then the two device syncs.
void
add_lanes(fx_t& f)
{
    f.device(0, "G0");
    f.device(1, "G1");
    f.ev(kernel("k0a", 0, 7, 100, 10));
    f.ev(kernel("k0b", 0, 7, 120, 10));
    f.ev(kernel("k1", 1, 7, 110, 10));
    f.ev(gpu("c0", "gpu_memcpy", 0, 7, 140, 5));
    f.ev({ .name   = "Stream Synchronize",
           .cat    = "cuda_sync",
           .pid    = 0,
           .tid    = -1,
           .ts_ns  = us(200),
           .dur_ns = us(5),
           .device = 0,
           .stream = -1 });
    f.ev({ .name   = "Stream Wait Event",
           .cat    = "cuda_sync",
           .pid    = 0,
           .tid    = -1,
           .ts_ns  = us(210),
           .dur_ns = us(5),
           .device = 0,
           .stream = -1 });
}

fixture_t
f_lanes()
{
    fx_t f;
    add_lanes(f);
    return f.finish();
}

// F-LANES plus the device sync of the pinned 2.10 writer: stream -1 and tid 1.
fixture_t
f_lanes_sync_tid1()
{
    fx_t f;
    add_lanes(f);
    f.ev({ .name   = "Sync tid 1",
           .cat    = "cuda_sync",
           .pid    = 0,
           .tid    = 1,
           .ts_ns  = us(230),
           .dur_ns = us(5),
           .device = 0,
           .stream = -1 });
    return f.finish();
}

// F-LANES plus w2: a cuda_sync with stream -1 and tid 5.
fixture_t
f_lanes_w2()
{
    fx_t f;
    add_lanes(f);
    f.ev({ .name   = "w2",
           .cat    = "cuda_sync",
           .pid    = 0,
           .tid    = 5,
           .ts_ns  = us(230),
           .dur_ns = us(5),
           .device = 0,
           .stream = -1 });
    return f.finish();
}

// A kernel with a pid and a tid and nothing else.
fixture_t
f_no_device()
{
    fx_t f;
    f.ev({ .name   = "k",
           .cat    = "kernel",
           .pid    = 2,
           .tid    = 9,
           .ts_ns  = us(10),
           .dur_ns = us(5) });
    return f.finish();
}

// KS-10 and KS-11: pid 10 has the launch (correlation 7), pid 20 has three host events.
fixture_t
f_launcher(std::int64_t kernel_corr)
{
    fx_t f;
    f.ev(launch(10, 11, 100, 10, 7));
    f.ev(cpu("a", 20, 21, 100, 10));
    f.ev(cpu("b", 20, 21, 120, 10));
    f.ev(cpu("c", 20, 21, 140, 10));
    f.ev(kernel("k", 0, 7, 200, 10, kernel_corr));
    return f.finish();
}

// KS-12: two host events on each of pid 10 and pid 20, and a kernel nobody launched.
fixture_t
f_tie()
{
    fx_t f;
    f.ev(cpu("a", 20, 21, 100, 10));
    f.ev(cpu("b", 20, 21, 120, 10));
    f.ev(cpu("c", 10, 11, 100, 10));
    f.ev(cpu("d", 10, 11, 120, 10));
    f.ev(kernel("k", 0, 7, 200, 10));
    return f.finish();
}

// KS-13: the first launch has only an External id, so the whole trace links by External
// id. Pid 20 is the busier process.
fixture_t
f_link_by_ext()
{
    fx_t f;
    f.ev(launch(20, 21, 100, 10, -1, 1));
    f.ev(cpu("a", 20, 21, 120, 10));
    f.ev(cpu("b", 20, 21, 140, 10));
    f.ev(launch(10, 11, 160, 10, -1, 3));
    f.ev(kernel("k", 0, 7, 200, 10, 77, 3));
    f.trace().link_by_correlation = false;
    return f.finish();
}

fixture_t
f_thread_names()
{
    fx_t f;
    f.thread_name(10, 11, "main");
    f.thread_name(10, 13, "");
    f.ev(cpu("a", 10, 11, 100, 10));
    f.ev(cpu("b", 10, 12, 100, 10));
    f.ev(cpu("c", 10, 13, 100, 10));
    return f.finish();
}

// KS-15: pid "Spans" and tid "PyTorch Profiler" are text lanes; the loader numbers them
// down from INT32_MAX. @p explicit_name adds a thread_name for the lane.
fixture_t
f_text_lane(const std::string& explicit_name)
{
    fx_t f;
    f.ev(cpu("span", 2147483647, 2147483646, 100, 10), "Spans", "PyTorch Profiler");
    if(!explicit_name.empty())
    {
        f.thread_name(2147483647, 2147483646, explicit_name, "Spans", "PyTorch Profiler");
    }
    // The loader also files each lane name as a process name, unless one is set.
    for(const auto& [id, text] : std::map<std::int64_t, std::string>{
            { 2147483647, "Spans" }, { 2147483646, "PyTorch Profiler" } })
    {
        f.trace().lane_names[id]    = text;
        f.trace().process_names[id] = text;
    }
    return f.finish();
}

fixture_t
f_base_time()
{
    fx_t f;
    f.base(1'000'000'000);
    f.ev(cpu("op", 10, 11, 100, 5));
    return f.finish();
}

// KS-17 .. KS-19: one event at @p ts_us for @p dur_us microseconds.
fixture_t
f_one_event(std::int64_t ts_us, std::int64_t dur_us)
{
    fx_t f;
    f.ev(cpu("op", 10, 11, ts_us, dur_us));
    return f.finish();
}

// KS-20: a flow end and a marker at ts -5 around an event [0, 100].
fixture_t
f_clamped_flow_and_marker()
{
    fx_t f;
    f.ev(cpu("op", 1, 2, 0, 100));
    f.flow('s', 1, -us(5), 1, 2);
    f.marker("S#1", -us(5), 1, 2);
    return f.finish();
}

constexpr const char* k_mem_alloc =
    R"({"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000})";
constexpr const char* k_mem_free =
    R"({"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000})";

memory_sample_t
alloc_sample()
{
    return { .device_type = 1,
             .device_id   = 0,
             .bytes       = 4096,
             .address     = 1000,
             .allocated   = 4096,
             .reserved    = 8192 };
}

memory_sample_t
free_sample()
{
    return { .device_type = 1,
             .device_id   = 0,
             .bytes       = -4096,
             .address     = 1000,
             .allocated   = 0,
             .reserved    = 8192 };
}

// KS-22: an op and two [memory] instants on the same thread.
fixture_t
f_mem()
{
    fx_t f;
    f.device(0, "G0");
    f.ev(cpu("op", 10, 11, 1, 200));
    f.memory(us(120), k_mem_alloc, alloc_sample());
    f.memory(us(140), k_mem_free, free_sample());
    return f.finish();
}

// KS-03: the two [memory] instants and nothing else.
fixture_t
f_mem_only()
{
    fx_t f;
    f.memory(us(120), k_mem_alloc, alloc_sample());
    f.memory(us(140), k_mem_free, free_sample());
    return f.finish();
}

// KS-23: one event per category of the table. The classes are written out by hand.
struct cat_row_t
{
    const char*                 cat;
    category_class_t            cls;
    std::optional<event_type_t> own_type;  // the type the category's events get
};

const std::vector<cat_row_t>&
cat_table()
{
    using rt::event_type_t;
    static const std::vector<cat_row_t> table = {
        { "cpu_op",
          { false, false, event_type_t::region, {}, std::nullopt },
          std::nullopt },
        { "python_function",
          { false, false, event_type_t::region, {}, std::nullopt },
          std::nullopt },
        { "cuda_runtime",
          { false, true, event_type_t::region, {}, std::nullopt },
          std::nullopt },
        { "cuda_driver",
          { false, true, event_type_t::region, {}, std::nullopt },
          std::nullopt },
        { "mtia_runtime",
          { false, true, event_type_t::region, {}, std::nullopt },
          std::nullopt },
        { "Runtime",
          { false, true, event_type_t::region, {}, std::nullopt },
          std::nullopt },
        { "kernel",
          { true, false, event_type_t::kernel_dispatch, {}, std::nullopt },
          event_type_t::kernel_dispatch },
        { "Kernel",
          { true, false, event_type_t::kernel_dispatch, {}, std::nullopt },
          event_type_t::kernel_dispatch },
        { "gpu_memcpy",
          { true, false, event_type_t::memory_copy, {}, std::nullopt },
          event_type_t::memory_copy },
        { "Memcpy",
          { true, false, event_type_t::memory_copy, {}, std::nullopt },
          event_type_t::memory_copy },
        { "gpu_memset", { true, false, std::nullopt, {}, std::nullopt }, std::nullopt },
        { "gpu_user_annotation",
          { true, false, std::nullopt, {}, std::nullopt },
          std::nullopt },
        { "Memset", { true, false, std::nullopt, {}, std::nullopt }, std::nullopt },
        { "cuda_sync",
          { true,
            false,
            std::nullopt,
            std::string_view{ "Stream Wait Event" },
            event_type_t::hip_event },
          std::nullopt },
        { "mtia_ccp_events",
          { true,
            false,
            event_type_t::kernel_dispatch,
            std::string_view{ "dma_request" },
            event_type_t::memory_copy },
          event_type_t::kernel_dispatch },
    };
    return table;
}

fixture_t
f_categories()
{
    fx_t         f;
    std::int64_t ts = 10;
    for(const auto& row : cat_table())
    {
        const std::string name = std::string{ "n_" } + row.cat;
        if(row.cls.gpu)
        {
            f.ev(gpu(name, row.cat, 0, 7, ts, 5));
        }
        else
        {
            f.ev({ .name   = name,
                   .cat    = row.cat,
                   .pid    = 10,
                   .tid    = 11,
                   .ts_ns  = us(ts),
                   .dur_ns = us(5) });
        }
        ts += 10;
    }
    f.ev(gpu("Stream Wait Event", "cuda_sync", 0, 7, ts, 5));
    f.ev(gpu("dma_request", "mtia_ccp_events", 0, 7, ts + 10, 5));
    auto fx = f.finish();
    // The classes the way the table of CC-01 reads, not looked up.
    fx.trace.cat_classes.clear();
    for(const auto& row : cat_table())
    {
        fx.trace.cat_classes.push_back(row.cls);
    }
    return fx;
}

// F-FLOW: outer [100, 200] holding inner [110, 130] on tid 11, target [300, 310] on tid
// 12; a flow start inside outer (at @p start_us) and its end inside target.
fixture_t
f_flow(std::int64_t start_us)
{
    fx_t f;
    f.ev(cpu("outer", 10, 11, 100, 100));
    f.ev(cpu("inner", 10, 11, 110, 20));
    f.ev(cpu("target", 10, 12, 300, 10));
    f.flow('s', 5, us(start_us), 10, 11);
    f.flow('f', 5, us(305), 10, 12);
    return f.finish();
}

// KS-24: the flow end of a kernel names its lane by device and stream, not by process and
// thread.
fixture_t
f_flow_gpu_lane()
{
    fx_t f;
    f.ev(cpu("op", 10, 11, 100, 50));
    f.ev(kernel("k", 0, 7, 200, 20));
    f.flow('s', 3, us(110), 10, 11);
    f.flow('f', 3, us(205), 0, 7);
    return f.finish();
}

// KS-26: one event [100, 200] and a flow end at each edge and just outside.
fixture_t
f_flow_edges()
{
    fx_t f;
    f.ev(cpu("op", 10, 11, 100, 100));
    f.flow('s', 1, us(100), 10, 11);
    f.flow('s', 2, us(200), 10, 11);
    f.flow('s', 3, us(200) + 1, 10, 11);
    f.flow('s', 4, us(100) - 1, 10, 11);
    return f.finish();
}

// KS-27: a flow start inside no event, and one on a lane that has no track.
fixture_t
f_flow_unbound()
{
    fx_t f;
    f.ev(cpu("outer", 10, 11, 100, 100));
    f.flow('s', 9, us(500), 10, 11);
    f.flow('s', 10, us(150), 10, 99);
    return f.finish();
}

// KS-28: a text id and an ac2g flow, which the loader counts and drops.
fixture_t
f_flow_dropped()
{
    fx_t f;
    f.ev(cpu("outer", 10, 11, 100, 100));
    f.dropped_flow('s', "\"abc\"", "fwdbwd", us(150), 10, 11);
    f.dropped_flow('f', "7", "ac2g", us(160), 10, 11);
    f.dropped_flow('s', "8", "ac2g", us(170), 10, 11);
    return f.finish();
}

// KS-29: a marker at 10 us with args {"a":1}; @p top is a top-level member or empty.
fixture_t
f_marker(const std::string& top, const std::string& args)
{
    fx_t f;
    if(!top.empty()) f.top(top);
    f.ev(cpu("op", 1, 2, 0, 5));
    f.marker("S#1", us(10), 1, 2, args);
    return f.finish();
}

fixture_t
f_span()
{
    fx_t f;
    f.ev(cpu("a", 10, 11, 100, 50));
    f.ev(cpu("b", 10, 11, 120, 180));
    f.ev(cpu("c", 10, 11, 90, 5));
    return f.finish();
}

// ---------------------------------------------------------------------------------------
// Rows
// ---------------------------------------------------------------------------------------

// KS-01: one host thread.
TEST_F(KinetoStore, MinimalFile)
{
    const auto path  = write_json("f_min.json", f_min_json());
    const auto store = load_store(path);

    ASSERT_EQ(store.tracks.size(), 1U);
    const auto& track = store.tracks.front();
    EXPECT_EQ(track.name, "Thread 11");
    EXPECT_EQ(track.category, track_kind_t::thread);
    EXPECT_EQ(track.pid, 10);
    EXPECT_EQ(track.tid, 11);
    EXPECT_EQ(track.agent_id, 0U);
    ASSERT_EQ(track.rows.size(), 1U);
    EXPECT_EQ(track.rows.front().start, 100'000U);
    EXPECT_EQ(track.rows.front().end, 105'000U);
    EXPECT_EQ(track.rows.front().type, event_type_t::region);
    EXPECT_EQ(track.start_ts, 100'000U);
    EXPECT_EQ(track.end_ts, 105'000U);
    EXPECT_EQ(store.busiest_pid, 10);
}

// KS-02: a file with no usable event is an error that names the file.
TEST_F(KinetoStore, NoEventsThrows)
{
    struct input_t
    {
        const char* file;
        const char* text;
    };
    const std::vector<input_t> inputs = {
        { "empty_events.json", R"({"traceEvents":[],"schemaVersion":1})" },
        { "bare_array.json", "[]" },
        { "string_ts.json",
          R"({"traceEvents":[{"ph":"X","cat":"cpu_op","name":"a","pid":1,"tid":2,"ts":"5","dur":1}]})" },
    };
    for(const auto& input : inputs)
    {
        SCOPED_TRACE(input.file);
        const auto path = write_json(input.file, input.text);
        EXPECT_EQ(runtime_error_of([&] { (void) load_store(path); }),
                  "no X events with ts and dur in " + path);
    }
}

// KS-03: the check counts any event, so a file of memory instants alone loads.
TEST_F(KinetoStore, MemoryOnlyLoads)
{
    const auto path  = write_fixture(f_mem_only());
    const auto store = load_store(path);

    ASSERT_EQ(store.tracks.size(), 1U);
    const auto& track = store.tracks.front();
    EXPECT_EQ(track.name, "Thread 11");
    ASSERT_EQ(track.rows.size(), 2U);
    EXPECT_EQ(track.rows[0].type, event_type_t::memory_allocate);
    EXPECT_EQ(track.rows[1].type, event_type_t::memory_allocate);
}

// KS-04: by start, then the longer first, then file order.
TEST_F(KinetoStore, RowOrder)
{
    const auto store = store_of(f_sort());

    ASSERT_EQ(store.tracks.size(), 1U);
    const auto& track = store.tracks.front();
    EXPECT_EQ(row_names(store, track),
              (std::vector<std::string>{ "early", "long", "short", "x1", "x2" }));
    ASSERT_EQ(track.rows.size(), 5U);
    // The events are in file order: short 0, long 1, x1 2, x2 3, early 4.
    EXPECT_EQ(track.rows[0].event, 4U);
    EXPECT_EQ(track.rows[1].event, 1U);
    EXPECT_EQ(track.rows[2].event, 0U);
    EXPECT_EQ(track.rows[3].event, 2U);
    EXPECT_EQ(track.rows[4].event, 3U);
}

// KS-05: a thread and the stream its launch fed.
TEST_F(KinetoStore, HostAndGpuTracks)
{
    const auto store = derive_store(f_gpu_trace());

    ASSERT_EQ(store.tracks.size(), 2U);
    const auto* host = find_track(store, "main");
    ASSERT_NE(host, nullptr);
    EXPECT_EQ(host->category, track_kind_t::thread);
    EXPECT_EQ(row_names(store, *host),
              (std::vector<std::string>{ "aten::add", "cudaLaunchKernel" }));
    ASSERT_EQ(host->rows.size(), 2U);
    EXPECT_EQ(host->rows[0].start, 100'000U);
    EXPECT_EQ(host->rows[0].end, 150'000U);
    EXPECT_EQ(host->rows[0].type, event_type_t::region);
    EXPECT_EQ(host->rows[1].start, 110'000U);
    EXPECT_EQ(host->rows[1].end, 120'000U);
    EXPECT_EQ(host->rows[1].type, event_type_t::region);

    const auto* stream = find_track(store, "GPU 0 / Stream 7");
    ASSERT_NE(stream, nullptr);
    EXPECT_EQ(stream->category, track_kind_t::stream);
    EXPECT_EQ(stream->agent_id, 1U);
    EXPECT_EQ(stream->stream_id, 7U);
    EXPECT_EQ(stream->pid, 10);
    ASSERT_EQ(stream->rows.size(), 1U);
    EXPECT_EQ(store.names.at(stream->rows[0].name_id), "vec_add");
    EXPECT_EQ(stream->rows[0].start, 130'000U);
    EXPECT_EQ(stream->rows[0].end, 150'000U);
    EXPECT_EQ(stream->rows[0].type, event_type_t::kernel_dispatch);
}

// KS-06: the stream is the lane of a device event, one track per device and stream.
TEST_F(KinetoStore, GpuLanes)
{
    const auto store = store_of(f_lanes());

    ASSERT_EQ(store.tracks.size(), 3U);
    for(std::size_t i = 0; i < store.tracks.size(); ++i)
    {
        EXPECT_EQ(store.tracks[i].id, i);
        EXPECT_EQ(store.tracks[i].category, track_kind_t::stream);
    }

    const auto* s07 = find_track(store, "GPU 0 / Stream 7");
    ASSERT_NE(s07, nullptr);
    EXPECT_EQ(row_names(store, *s07), (std::vector<std::string>{ "k0a", "k0b", "c0" }));
    EXPECT_EQ(s07->rows[0].type, event_type_t::kernel_dispatch);
    EXPECT_EQ(s07->rows[1].type, event_type_t::kernel_dispatch);
    EXPECT_EQ(s07->rows[2].type, event_type_t::memory_copy);
    EXPECT_EQ(s07->agent_id, 1U);

    const auto* s17 = find_track(store, "GPU 1 / Stream 7");
    ASSERT_NE(s17, nullptr);
    EXPECT_EQ(row_names(store, *s17), (std::vector<std::string>{ "k1" }));
    EXPECT_EQ(s17->agent_id, 2U);

    const auto* wide = find_track(store, "GPU 0 / Device-wide");
    ASSERT_NE(wide, nullptr);
    EXPECT_EQ(row_names(store, *wide),
              (std::vector<std::string>{ "Stream Synchronize", "Stream Wait Event" }));
    EXPECT_EQ(wide->rows[0].type, event_type_t::region);
    EXPECT_EQ(wide->rows[1].type, event_type_t::hip_event);
    EXPECT_EQ(wide->agent_id, 1U);
}

// KS-07 (KD-15): a stream of -1 is the device-wide value, and a tid does not replace it.
// Red until 045: the sync with tid 1 lands on GPU 0 / Stream 1 today.
TEST_F(KinetoStore, DeviceWideStreamId)
{
    const auto store = store_of(f_lanes_sync_tid1());

    const auto* alone = track_of_row(store, "Stream Synchronize");
    ASSERT_NE(alone, nullptr);
    EXPECT_EQ(alone->name, "GPU 0 / Device-wide");
    EXPECT_EQ(alone->stream_id, k_device_wide);

    const auto* tid1 = track_of_row(store, "Sync tid 1");
    ASSERT_NE(tid1, nullptr);
    EXPECT_EQ(tid1->name, "GPU 0 / Device-wide");
    EXPECT_EQ(tid1->stream_id, k_device_wide);

    EXPECT_EQ(find_track(store, "GPU 0 / Stream 1"), nullptr);
}

// KS-08 (KD-15): stream -1 with a tid of 5 stays on the device-wide track.
// Red until 045: it lands on GPU 0 / Stream 5 today.
TEST_F(KinetoStore, MinusOneStreamWithThreadId)
{
    const auto store = store_of(f_lanes_w2());

    const auto* track = track_of_row(store, "w2");
    ASSERT_NE(track, nullptr);
    EXPECT_EQ(track->name, "GPU 0 / Device-wide");
    EXPECT_EQ(find_track(store, "GPU 0 / Stream 5"), nullptr);
}

// KS-09: with no device argument the pid is the device, with no stream the tid is.
TEST_F(KinetoStore, GpuEventWithoutDevice)
{
    const auto store = store_of(f_no_device());

    ASSERT_EQ(store.tracks.size(), 1U);
    EXPECT_EQ(store.tracks.front().name, "GPU 2 / Stream 9");
    EXPECT_EQ(store.tracks.front().agent_id, 3U);
}

// KS-10: the stream belongs to the process that launched its kernel, not the busiest.
TEST_F(KinetoStore, StreamPidIsLauncher)
{
    const auto store = store_of(f_launcher(7));

    EXPECT_EQ(store.busiest_pid, 20);
    const auto* stream = find_track(store, "GPU 0 / Stream 7");
    ASSERT_NE(stream, nullptr);
    EXPECT_EQ(stream->pid, 10);
}

// KS-11: with no matching launch it falls back to the busiest process.
TEST_F(KinetoStore, StreamPidFallsBackToBusiest)
{
    const auto store = store_of(f_launcher(99));

    const auto* stream = find_track(store, "GPU 0 / Stream 7");
    ASSERT_NE(stream, nullptr);
    EXPECT_EQ(stream->pid, 20);
}

// KS-12: the smaller pid wins a tie.
TEST_F(KinetoStore, BusiestPidTie)
{
    const auto store = store_of(f_tie());

    EXPECT_EQ(store.busiest_pid, 10);
    const auto* stream = find_track(store, "GPU 0 / Stream 7");
    ASSERT_NE(stream, nullptr);
    EXPECT_EQ(stream->pid, 10);
}

// KS-13: the loader chose External id as the key, so correlation 77 is not looked at.
TEST_F(KinetoStore, LinkByExternalId)
{
    const auto store = store_of(f_link_by_ext());

    EXPECT_EQ(store.busiest_pid, 20);
    const auto* stream = find_track(store, "GPU 0 / Stream 7");
    ASSERT_NE(stream, nullptr);
    EXPECT_EQ(stream->pid, 10);
}

// KS-14: a thread_name names the thread; without one, or with an empty one, it is
// "Thread <tid>".
TEST_F(KinetoStore, ThreadNames)
{
    const auto store = store_of(f_thread_names());

    ASSERT_EQ(store.tracks.size(), 3U);
    EXPECT_NE(find_track(store, "main"), nullptr);
    EXPECT_NE(find_track(store, "Thread 12"), nullptr);
    EXPECT_NE(find_track(store, "Thread 13"), nullptr);
}

// KS-15: a text lane is named by its text, and an explicit thread_name wins.
TEST_F(KinetoStore, TextLaneNames)
{
    {
        SCOPED_TRACE("no thread_name");
        const auto store = store_of(f_text_lane({}));
        ASSERT_EQ(store.tracks.size(), 1U);
        EXPECT_EQ(store.tracks.front().name, "PyTorch Profiler");
        EXPECT_EQ(store.tracks.front().pid, 2147483647);
        EXPECT_EQ(store.tracks.front().tid, 2147483646);
    }
    {
        SCOPED_TRACE("thread_name X");
        const auto store = store_of(f_text_lane("X"));
        ASSERT_EQ(store.tracks.size(), 1U);
        EXPECT_EQ(store.tracks.front().name, "X");
    }
}

// KS-16: the base time is added to every time.
TEST_F(KinetoStore, BaseTime)
{
    const auto store = store_of(f_base_time());

    ASSERT_EQ(store.tracks.size(), 1U);
    ASSERT_EQ(store.tracks.front().rows.size(), 1U);
    EXPECT_EQ(store.tracks.front().rows.front().start, 1'000'100'000U);
    EXPECT_EQ(store.tracks.front().rows.front().end, 1'000'105'000U);
}

// KS-17: a negative start is clamped to 0 and the end follows from the duration.
TEST_F(KinetoStore, ClampNegativeStart)
{
    const auto store = store_of(f_one_event(-3, 5));

    ASSERT_EQ(store.tracks.front().rows.size(), 1U);
    EXPECT_EQ(store.tracks.front().rows.front().start, 0U);
    EXPECT_EQ(store.tracks.front().rows.front().end, 5'000U);
    EXPECT_EQ(store.diag.clamped_events, 1U);
}

// KS-18: a negative duration becomes 0.
TEST_F(KinetoStore, ClampNegativeDuration)
{
    const auto store = store_of(f_one_event(5, -2));

    ASSERT_EQ(store.tracks.front().rows.size(), 1U);
    EXPECT_EQ(store.tracks.front().rows.front().start, 5'000U);
    EXPECT_EQ(store.tracks.front().rows.front().end, 5'000U);
    EXPECT_EQ(store.diag.clamped_events, 1U);
}

// KS-19: an event with both counts once.
TEST_F(KinetoStore, ClampCountedOncePerEvent)
{
    const auto store = store_of(f_one_event(-3, -2));

    ASSERT_EQ(store.tracks.front().rows.size(), 1U);
    EXPECT_EQ(store.tracks.front().rows.front().start, 0U);
    EXPECT_EQ(store.tracks.front().rows.front().end, 0U);
    EXPECT_EQ(store.diag.clamped_events, 1U);
}

// KS-20: a flow or a marker at a negative time clamps without being counted.
TEST_F(KinetoStore, ClampCountsExcludeFlowsAndMarkers)
{
    const auto store = store_of(f_clamped_flow_and_marker());

    EXPECT_EQ(store.diag.clamped_events, 0U);
    EXPECT_EQ(store.flows.size(), 1U) << "the flow end at 0 binds to the event from 0";
    EXPECT_EQ(store.diag.flow_unbound, 0U);
    EXPECT_EQ(store.trace_info,
              R"("markers":[{"name":"S#1","ts_ns":0,"pid":1,"tid":2}])");
}

// KS-21: a time that does not fit in 63 bits is an error.
TEST_F(KinetoStore, TimeOutOfRange)
{
    constexpr const char* event =
        R"("traceEvents":[{"ph":"X","cat":"cpu_op","name":"a","pid":1,"tid":2,"ts":1.0,"dur":1.0}]})";
    for(const char* base : { "9223372036854775807", "18446744073709551615" })
    {
        SCOPED_TRACE(base);
        const auto path =
            write_json(std::string{ "base_" } + base + ".json",
                       std::string{ R"({"schemaVersion":1,"baseTimeNanoseconds":)" } +
                           base + "," + event);
        EXPECT_EQ(runtime_error_of([&] { (void) load_store(path); }),
                  "timestamp out of range");
    }
}

// KS-22: a [memory] instant is a row of type memory_allocate, and its sample points at
// the row's event.
TEST_F(KinetoStore, MemoryRows)
{
    const auto store = store_of(f_mem());

    const auto* thread = find_track(store, "Thread 11");
    ASSERT_NE(thread, nullptr);
    std::vector<store_row_t> memory_rows;
    for(const auto& row : thread->rows)
    {
        if(row.type == event_type_t::memory_allocate) memory_rows.push_back(row);
    }
    ASSERT_EQ(memory_rows.size(), 2U);
    EXPECT_EQ(memory_rows[0].start, 120'000U);
    EXPECT_EQ(memory_rows[0].end, 120'000U);
    EXPECT_EQ(memory_rows[1].start, 140'000U);
    EXPECT_EQ(memory_rows[1].end, 140'000U);

    ASSERT_EQ(store.memory.size(), 2U);
    EXPECT_EQ(store.memory[0].event, memory_rows[0].event);
    EXPECT_EQ(store.memory[1].event, memory_rows[1].event);
    EXPECT_EQ(store.events.at(store.memory[0].event).phase, pytorch::phase_t::memory);
    EXPECT_EQ(store.events.at(store.memory[1].event).phase, pytorch::phase_t::memory);
}

// KS-23: the type of a row, per category, and the kind of track it lands on.
TEST_F(KinetoStore, CategoryTypes)
{
    const auto store = store_of(f_categories());

    for(const auto& row : cat_table())
    {
        SCOPED_TRACE(row.cat);
        const std::string name  = std::string{ "n_" } + row.cat;
        const auto*       found = find_row(store, name);
        ASSERT_NE(found, nullptr);
        EXPECT_EQ(found->type, row.own_type.value_or(event_type_t::region));
        const auto* track = track_of_row(store, name);
        ASSERT_NE(track, nullptr);
        EXPECT_EQ(track->category,
                  row.cls.gpu ? track_kind_t::stream : track_kind_t::thread);
        EXPECT_EQ(track->name, row.cls.gpu ? "GPU 0 / Stream 7" : "Thread 11");
    }

    const auto* wait = find_row(store, "Stream Wait Event");
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->type, event_type_t::hip_event);
    const auto* dma = find_row(store, "dma_request");
    ASSERT_NE(dma, nullptr);
    EXPECT_EQ(dma->type, event_type_t::memory_copy);
}

// KS-24: a flow end binds to the innermost event that holds its time.
TEST_F(KinetoStore, FlowBinding)
{
    const auto store = store_of(f_flow(105));

    ASSERT_EQ(store.flows.size(), 2U);
    EXPECT_EQ(store.flows[0].event, 0U) << "the s is in outer";
    EXPECT_EQ(store.flows[0].phase, 's');
    EXPECT_EQ(store.flows[0].id, 5);
    EXPECT_EQ(store.flows[1].event, 2U) << "the f is in target";
    EXPECT_EQ(store.flows[1].phase, 'f');
    EXPECT_EQ(store.flows[1].id, 5);
    EXPECT_EQ(store.diag.flow_unbound, 0U);
}

// KS-24 (gpu lane): a flow end on a stream binds to the kernel that holds its time.
TEST_F(KinetoStore, FlowBindingOnGpuLane)
{
    const auto store = store_of(f_flow_gpu_lane());

    ASSERT_EQ(store.flows.size(), 2U);
    EXPECT_EQ(store.flows[0].event, 0U) << "the s is in the host op";
    EXPECT_EQ(store.flows[1].event, 1U) << "the f is in the kernel";
    EXPECT_EQ(store.flows[1].phase, 'f');
    EXPECT_EQ(store.diag.flow_unbound, 0U);
}

// KS-25: with two events open, the one that started last.
TEST_F(KinetoStore, FlowBindsInnermost)
{
    const auto store = store_of(f_flow(115));

    ASSERT_EQ(store.flows.size(), 2U);
    EXPECT_EQ(store.flows[0].event, 1U) << "the s is in inner";
    EXPECT_EQ(store.flows[1].event, 2U);
}

// KS-26: both edges of an event are inside it; a nanosecond outside is not.
TEST_F(KinetoStore, FlowEdges)
{
    const auto store = store_of(f_flow_edges());

    ASSERT_EQ(store.flows.size(), 2U);
    EXPECT_EQ(store.flows[0].id, 1);
    EXPECT_EQ(store.flows[1].id, 2);
    EXPECT_EQ(store.diag.flow_unbound, 2U);
}

// KS-27: a flow inside no event, and one on a lane with no track, bind to nothing.
TEST_F(KinetoStore, FlowUnbound)
{
    const auto store = store_of(f_flow_unbound());

    EXPECT_TRUE(store.flows.empty());
    EXPECT_EQ(store.diag.flow_unbound, 2U);
}

// KS-28: the loader drops a text id and a flow of the ac2g kind before binding; the
// store sees neither.
TEST_F(KinetoStore, FlowsOfUnwantedKindsAreAbsent)
{
    const auto path  = write_fixture(f_flow_dropped());
    const auto store = load_store(path);

    EXPECT_TRUE(store.flows.empty());
    EXPECT_EQ(store.diag.flow_unbound, 0U);
    EXPECT_EQ(store.diag.flow_s, 2U);
    EXPECT_EQ(store.diag.flow_f, 1U);
}

// KS-29: a marker is appended to trace_info, with a comma only after another member.
// Red: the store reads the marker's args from a trace whose args were moved out (the
// args of the first marker below come out empty).
TEST_F(KinetoStore, MarkersInTraceInfo)
{
    const std::string args = R"({"a":1})";
    {
        SCOPED_TRACE("after another member");
        const auto store = store_of(f_marker(R"("x":1)", args));
        EXPECT_EQ(
            store.trace_info,
            R"("x":1,"markers":[{"name":"S#1","ts_ns":10000,"pid":1,"tid":2,"args":{"a":1}}])");
    }
    {
        SCOPED_TRACE("no other member");
        const auto store = store_of(f_marker({}, args));
        EXPECT_EQ(
            store.trace_info,
            R"("markers":[{"name":"S#1","ts_ns":10000,"pid":1,"tid":2,"args":{"a":1}}])");
    }
    {
        SCOPED_TRACE("marker without args");
        const auto store = store_of(f_marker({}, {}));
        EXPECT_EQ(store.trace_info,
                  R"("markers":[{"name":"S#1","ts_ns":10000,"pid":1,"tid":2}])");
    }
}

// KS-30: the span of a track is its earliest start and its latest end.
TEST_F(KinetoStore, TrackTimeSpan)
{
    const auto store = store_of(f_span());

    ASSERT_EQ(store.tracks.size(), 1U);
    EXPECT_EQ(store.tracks.front().start_ts, 90'000U);
    EXPECT_EQ(store.tracks.front().end_ts, 300'000U);
}

// KS-31: the tracks of the real traces, with their row counts and the types of the rows.
// The counts are those of plan section 3.2, recomputed from the raw JSON.
struct track_expect_t
{
    const char*                         name;
    std::size_t                         rows;
    std::map<event_type_t, std::size_t> types;
};

void
expect_real_tracks(const char* file, const std::vector<track_expect_t>& expected)
{
    SCOPED_TRACE(file);
    const auto store = load_store(data_path(file).string());

    ASSERT_EQ(store.tracks.size(), expected.size());
    for(const auto& want : expected)
    {
        SCOPED_TRACE(want.name);
        const auto* track = find_track(store, want.name);
        ASSERT_NE(track, nullptr);
        EXPECT_EQ(track->rows.size(), want.rows);
        std::map<event_type_t, std::size_t> histogram;
        for(const auto& row : track->rows)
        {
            ++histogram[row.type];
        }
        EXPECT_EQ(histogram, want.types);
    }
}

constexpr auto k_region = event_type_t::region;
constexpr auto k_kernel = event_type_t::kernel_dispatch;
constexpr auto k_copy   = event_type_t::memory_copy;
constexpr auto k_alloc  = event_type_t::memory_allocate;
constexpr auto k_hip    = event_type_t::hip_event;

TEST_F(KinetoStore, RealTraceTracks_g1)
{
    expect_real_tracks(
        "g1_linear_relu.json.gz",
        { { "thread 2097695 (python3)", 747, { { k_region, 701 }, { k_alloc, 46 } } },
          { "thread 2097749 (pt_autograd_0)",
            533,
            { { k_region, 451 }, { k_alloc, 82 } } },
          { "PyTorch Profiler", 1, { { k_region, 1 } } },
          { "GPU 2 / Stream 0", 83, { { k_region, 2 }, { k_kernel, 81 } } } });
}

TEST_F(KinetoStore, RealTraceTracks_g2)
{
    expect_real_tracks(
        "g2_resnet50.json.gz",
        { { "thread 2098049 (python3)",
            19871,
            { { k_region, 18371 }, { k_alloc, 1500 } } },
          { "thread 2098318 (pt_autograd_0)",
            9874,
            { { k_region, 7732 }, { k_alloc, 2142 } } },
          { "PyTorch Profiler", 1, { { k_region, 1 } } },
          { "GPU 2 / Stream 0", 2547, { { k_region, 3 }, { k_kernel, 2544 } } } });
}

TEST_F(KinetoStore, RealTraceTracks_cpu_only)
{
    expect_real_tracks("cpu_only.json.gz",
                       { { "thread 1074 (pt_main_thread)", 5, { { k_region, 5 } } },
                         { "thread 3553 (pt_main_thread)", 5, { { k_region, 5 } } },
                         { "thread 3554 (pt_main_thread)", 5, { { k_region, 5 } } },
                         { "PyTorch Profiler", 1, { { k_region, 1 } } } });
}

TEST_F(KinetoStore, RealTraceTracks_event_sync)
{
    expect_real_tracks("event_sync.json.gz",
                       { { "thread 948300 (python3.10)", 23, { { k_region, 23 } } },
                         { "PyTorch Profiler", 1, { { k_region, 1 } } },
                         { "GPU 0 / Device-wide", 3, { { k_region, 3 } } },
                         { "GPU 0 / Stream 7",
                           6,
                           { { k_region, 1 }, { k_kernel, 4 }, { k_copy, 1 } } } });
    const auto  store = load_store(data_path("event_sync.json.gz").string());
    const auto* wide  = find_track(store, "GPU 0 / Device-wide");
    ASSERT_NE(wide, nullptr);
    EXPECT_EQ(wide->stream_id, k_device_wide);
}

TEST_F(KinetoStore, RealTraceTracks_event_sync_multi_stream)
{
    expect_real_tracks(
        "event_sync_multi_stream.json.gz",
        { { "thread 3727853 (pt_main_thread)", 45, { { k_region, 45 } } },
          { "PyTorch Profiler", 1, { { k_region, 1 } } },
          { "GPU 0 / Device-wide", 4, { { k_region, 4 } } },
          { "GPU 0 / Stream 20", 2, { { k_region, 1 }, { k_kernel, 1 } } },
          { "GPU 0 / Stream 24", 3, { { k_region, 1 }, { k_kernel, 1 }, { k_hip, 1 } } },
          { "GPU 0 / Stream 28", 2, { { k_region, 1 }, { k_kernel, 1 } } } });
}

TEST_F(KinetoStore, RealTraceTracks_backward_thread)
{
    expect_real_tracks("backward_thread.json",
                       { { "Thread 3914", 2, { { k_region, 2 } } },
                         { "Thread 24922", 4, { { k_region, 4 } } },
                         { "GPU 0 / Stream 7", 1, { { k_kernel, 1 } } } });
}

TEST_F(KinetoStore, RealTraceTracks_amd_trace)
{
    expect_real_tracks("amd_trace.json.gz",
                       { { "thread 597913 (python3)", 51, { { k_region, 51 } } },
                         { "thread 598009 (pt_autograd_0)", 43, { { k_region, 43 } } },
                         { "PyTorch Profiler", 1, { { k_region, 1 } } },
                         { "GPU 2 / Stream 0",
                           18,
                           { { k_region, 2 }, { k_kernel, 14 }, { k_copy, 2 } } } });
}

TEST_F(KinetoStore, RealTraceTracks_triton_example)
{
    expect_real_tracks("triton_example.json.gz",
                       { { "thread 1670242 (python3.10)", 5, { { k_region, 5 } } },
                         { "Thread 3100453", 1, { { k_region, 1 } } },
                         { "PyTorch Profiler", 1, { { k_region, 1 } } },
                         { "GPU 0 / Stream 7", 1, { { k_kernel, 1 } } } });
}

TEST_F(KinetoStore, RealTraceTracks_trace_compare_base)
{
    expect_real_tracks(
        "trace_compare_base.json.gz",
        { { "Thread 2568503", 11, { { k_region, 11 } } },
          { "Thread 2575472", 4, { { k_region, 4 } } },
          { "GPU 1 / Stream 7", 16, { { k_region, 6 }, { k_kernel, 6 }, { k_copy, 4 } } },
          { "GPU 1 / Stream 16", 2, { { k_copy, 2 } } } });
}

TEST_F(KinetoStore, RealTraceTracks_simple_add_trace)
{
    expect_real_tracks("simple_add_trace.json.gz",
                       { { "thread 563677 (python3.10)", 51, { { k_region, 51 } } },
                         { "PyTorch Profiler", 1, { { k_region, 1 } } },
                         { "GPU 0 / Stream 7", 4, { { k_kernel, 4 } } } });
}

// simple_add_et is an execution trace, not a Kineto trace: loading it fails.
TEST_F(KinetoStore, RealTraceTracks_simple_add_et)
{
    const auto path = data_path("simple_add_et.json.gz").string();
    const auto what = runtime_error_of([&] { (void) load_store(path); });
    EXPECT_NE(what, "<no exception>");
    EXPECT_NE(what, "<not a std::runtime_error>");
    EXPECT_FALSE(what.empty());
}

// ---------------------------------------------------------------------------------------
// Binding: load_kineto reads the JSON text of each fixture into the assembled trace.
// ---------------------------------------------------------------------------------------

class KinetoStoreFixtureBinding : public KinetoFixture
{
protected:
    void expect_binds(const fixture_t& f)
    {
        const auto              path = write_fixture(f);
        pytorch::loaded_trace_t loaded;
        ASSERT_NO_THROW(loaded = pytorch::load_kineto(path,
                                                      {},
                                                      pytorch::production_file_system(),
                                                      pytorch::production_gzip_codec()))
            << f.json;
        EXPECT_TRUE(traces_equal(f.trace, loaded)) << f.json;
    }
};

#define KINETO_BIND_CASE(case_name, ...)                                                 \
    TEST_F(KinetoStoreFixtureBinding, case_name) { expect_binds(__VA_ARGS__); }

KINETO_BIND_CASE(Sort, f_sort())
KINETO_BIND_CASE(Lanes, f_lanes())
KINETO_BIND_CASE(LanesSyncTid1, f_lanes_sync_tid1())
KINETO_BIND_CASE(LanesW2, f_lanes_w2())
KINETO_BIND_CASE(NoDevice, f_no_device())
KINETO_BIND_CASE(Launcher7, f_launcher(7))
KINETO_BIND_CASE(Launcher99, f_launcher(99))
KINETO_BIND_CASE(Tie, f_tie())
KINETO_BIND_CASE(LinkByExternalId, f_link_by_ext())
KINETO_BIND_CASE(ThreadNames, f_thread_names())
KINETO_BIND_CASE(TextLane, f_text_lane({}))
KINETO_BIND_CASE(TextLaneNamed, f_text_lane("X"))
KINETO_BIND_CASE(BaseTime, f_base_time())
KINETO_BIND_CASE(NegativeStart, f_one_event(-3, 5))
KINETO_BIND_CASE(NegativeDuration, f_one_event(5, -2))
KINETO_BIND_CASE(NegativeBoth, f_one_event(-3, -2))
KINETO_BIND_CASE(ClampedFlowAndMarker, f_clamped_flow_and_marker())
KINETO_BIND_CASE(Memory, f_mem())
KINETO_BIND_CASE(MemoryOnly, f_mem_only())
KINETO_BIND_CASE(Categories, f_categories())
KINETO_BIND_CASE(Flow105, f_flow(105))
KINETO_BIND_CASE(Flow115, f_flow(115))
KINETO_BIND_CASE(FlowGpuLane, f_flow_gpu_lane())
KINETO_BIND_CASE(FlowEdges, f_flow_edges())
KINETO_BIND_CASE(FlowUnbound, f_flow_unbound())
KINETO_BIND_CASE(FlowDropped, f_flow_dropped())
KINETO_BIND_CASE(MarkerWithTop, f_marker(R"("x":1)", R"({"a":1})"))
KINETO_BIND_CASE(MarkerWithoutTop, f_marker({}, R"({"a":1})"))
KINETO_BIND_CASE(MarkerWithoutArgs, f_marker({}, {}))
KINETO_BIND_CASE(Span, f_span())

#undef KINETO_BIND_CASE

}  // namespace
}  // namespace profiler_hub::test
