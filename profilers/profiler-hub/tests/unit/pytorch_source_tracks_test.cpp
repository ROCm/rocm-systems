// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Slice S7 of the PyTorch test validation plan: the tracks of pytorch_source, what its
// track reads, track_of and histogram answer, and the parallel read of one track.
//
// Every row except KT-03 and KT-31 loads a hand-assembled trace through a fake store
// loader. Each assembled fixture that is new here has one binding test in the suite
// KinetoSourceTracksBinding: it writes the fixture's JSON text to a file, loads it with
// load_kineto and compares the result with the assembled trace. A row on such a fixture
// therefore stands on the JSON text of the plan, not on the assembler alone. KT-03 and
// KT-31 read a committed trace through the production loader.
//
// Values are typed from the plan's section 3, never taken from the output of the code
// under test.

#include "kineto_fixture.hpp"

#include "cached_track_reader.hpp"
#include "common/thread_pool.hpp"
#include "fakes/fake_store_loader.hpp"
#include "fakes/trace_builder.hpp"
#include "format_source.hpp"
#include "formats/pytorch/kineto_loader.hpp"
#include "formats/pytorch/kineto_production.hpp"
#include "formats/pytorch/pytorch_source.hpp"
#include "formats/pytorch/pytorch_store.hpp"
#include "histogram_grid.hpp"
#include "profiler-hub/c/profiler_hub_types.h"
#include "reader_catalog.hpp"
#include "track_read_options.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace profiler_hub::test
{
namespace
{
constexpr std::size_t any_count = std::numeric_limits<std::size_t>::max();

// ---------------------------------------------------------------------------------------
// The fixtures new to this slice: the JSON text (plan 3.3) and the trace assembled by
// hand from it. Each has a binding test below.
// ---------------------------------------------------------------------------------------

/** F-GPU+: F-GPU with arguments on the host op and on the launch. */
std::string
f_gpu_plus_json()
{
    return R"json({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1,"bytes":4}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128}}]})json";
}

loaded_trace_t
f_gpu_plus_trace()
{
    trace_assembler a;
    a.add_event(
        { .name   = "aten::add",
          .cat    = "cpu_op",
          .pid    = 10,
          .tid    = 11,
          .ts_ns  = 100'000,
          .dur_ns = 50'000,
          .ext    = 1,
          .args =
              R"({"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5})" });
    a.add_event({ .name   = "cudaLaunchKernel",
                  .cat    = "cuda_runtime",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 110'000,
                  .dur_ns = 10'000,
                  .corr   = 7,
                  .ext    = 1,
                  .args   = R"({"correlation":7,"External id":1,"bytes":4})" });
    a.add_event(
        { .name   = "vec_add",
          .cat    = "kernel",
          .pid    = 0,
          .tid    = 7,
          .ts_ns  = 130'000,
          .dur_ns = 20'000,
          .device = 0,
          .stream = 7,
          .corr   = 7,
          .ext    = 1,
          .args =
              R"({"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128})" });
    auto t                     = a.take();
    t.schema_version           = 1;
    t.thread_names[{ 10, 11 }] = "main";
    t.process_names[10]        = "python3";
    t.device_names[0]          = "Fake GPU";
    t.device_json[0]           = R"({"id":0,"name":"Fake GPU","totalGlobalMem":1})";
    t.diag.total               = 5;
    t.diag.x_events            = 3;
    t.diag.meta_events         = 2;
    return t;
}

/** F-NEST: five nested or adjacent host ops on one thread and one profiler range. */
std::string
f_nest_json()
{
    return R"json({"schemaVersion":1,"traceEvents":[{"ph":"X","cat":"cpu_op","name":"A","pid":10,"tid":11,"ts":0,"dur":100},{"ph":"X","cat":"cpu_op","name":"B","pid":10,"tid":11,"ts":10,"dur":40},{"ph":"X","cat":"cpu_op","name":"C","pid":10,"tid":11,"ts":20,"dur":10},{"ph":"X","cat":"cpu_op","name":"D","pid":10,"tid":11,"ts":60,"dur":30},{"ph":"X","cat":"cpu_op","name":"E","pid":10,"tid":11,"ts":100,"dur":20},{"ph":"X","cat":"cuda_profiler_range","name":"R","pid":10,"tid":11,"ts":200,"dur":5,"args":{"smsp__x":3,"Input Dims":[[1]],"other":9}}]})json";
}

loaded_trace_t
f_nest_trace()
{
    trace_assembler a;
    const auto      op = [&a](const char* name, std::int64_t ts_us, std::int64_t dur_us) {
        a.add_event({ .name   = name,
                           .cat    = "cpu_op",
                           .pid    = 10,
                           .tid    = 11,
                           .ts_ns  = ts_us * 1000,
                           .dur_ns = dur_us * 1000 });
    };
    op("A", 0, 100);
    op("B", 10, 40);
    op("C", 20, 10);
    op("D", 60, 30);
    op("E", 100, 20);
    a.add_event({ .name   = "R",
                  .cat    = "cuda_profiler_range",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 200'000,
                  .dur_ns = 5'000,
                  .args   = R"({"smsp__x":3,"Input Dims":[[1]],"other":9})" });
    auto t           = a.take();
    t.schema_version = 1;
    t.diag.total     = 6;
    t.diag.x_events  = 6;
    return t;
}

constexpr const char* mem_args_a =
    R"({"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000})";
constexpr const char* mem_args_b =
    R"({"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000})";
constexpr const char* mem_args_c =
    R"({"Total Reserved":8192,"Total Allocated":0,"Bytes":0,"Device Id":0,"Device Type":1,"Addr":1})";
constexpr const char* mem_args_d =
    R"({"Total Reserved":100,"Total Allocated":50,"Bytes":8,"Device Id":-1,"Device Type":1,"Addr":2})";
constexpr const char* mem_args_cpu =
    R"({"Total Reserved":1000,"Total Allocated":500,"Bytes":16,"Device Id":0,"Device Type":0,"Addr":3})";

/** The first four memory instants and the host op shared by F-MEM-4 and F-MEM-CPU4. */
std::string
f_mem_json(bool with_cpu_instant)
{
    std::string json =
        R"json({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"}],"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":1,"dur":200})json";
    const auto instant = [&json](const char* ts, const char* args) {
        json +=
            R"(,{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":)";
        json += ts;
        json += R"(,"s":"t","args":)";
        json += args;
        json += "}";
    };
    instant("120.0", mem_args_a);
    instant("140.0", mem_args_b);
    instant("150.0", mem_args_c);
    instant("160.0", mem_args_d);
    if(with_cpu_instant) instant("170.0", mem_args_cpu);
    json += "]}";
    return json;
}

loaded_trace_t
f_mem_trace(bool with_cpu_instant)
{
    trace_assembler a;
    a.add_event({ .name   = "op",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 1'000,
                  .dur_ns = 200'000 });
    a.add_memory(120'000,
                 mem_args_a,
                 { .device_type = 1,
                   .device_id   = 0,
                   .bytes       = 4096,
                   .address     = 1000,
                   .allocated   = 4096,
                   .reserved    = 8192 });
    a.add_memory(140'000,
                 mem_args_b,
                 { .device_type = 1,
                   .device_id   = 0,
                   .bytes       = -4096,
                   .address     = 1000,
                   .allocated   = 0,
                   .reserved    = 8192 });
    a.add_memory(150'000,
                 mem_args_c,
                 { .device_type = 1,
                   .device_id   = 0,
                   .bytes       = 0,
                   .address     = 1,
                   .allocated   = 0,
                   .reserved    = 8192 });
    a.add_memory(160'000,
                 mem_args_d,
                 { .device_type = 1,
                   .device_id   = -1,
                   .bytes       = 8,
                   .address     = 2,
                   .allocated   = 50,
                   .reserved    = 100 });
    if(with_cpu_instant)
    {
        a.add_memory(170'000,
                     mem_args_cpu,
                     { .device_type = 0,
                       .device_id   = 0,
                       .bytes       = 16,
                       .address     = 3,
                       .allocated   = 500,
                       .reserved    = 1000 });
    }
    auto t               = a.take();
    t.schema_version     = 1;
    t.device_names[0]    = "G0";
    t.device_json[0]     = R"({"id":0,"name":"G0"})";
    t.diag.total         = with_cpu_instant ? 6 : 5;
    t.diag.x_events      = 1;
    t.diag.memory_events = with_cpu_instant ? 5 : 4;
    return t;
}

/** F-MEM-PARTIAL: memory instants that lack one or both totals. */
std::string
f_mem_partial_json()
{
    return R"json({"schemaVersion":1,"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":100.0,"dur":100.0},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Allocated":100,"Bytes":100,"Device Id":0,"Device Type":1,"Addr":1}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":130.0,"s":"t","args":{"Bytes":50,"Device Id":0,"Device Type":1,"Addr":2}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":140.0,"s":"t","args":{"Total Allocated":-5,"Total Reserved":-1,"Bytes":-50,"Device Id":0,"Device Type":1,"Addr":2}}]})json";
}

loaded_trace_t
f_mem_partial_trace()
{
    trace_assembler a;
    a.add_event({ .name   = "op",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 100'000,
                  .dur_ns = 100'000 });
    a.add_memory(
        120'000,
        R"({"Total Allocated":100,"Bytes":100,"Device Id":0,"Device Type":1,"Addr":1})",
        { .device_type = 1,
          .device_id   = 0,
          .bytes       = 100,
          .address     = 1,
          .allocated   = 100,
          .reserved    = -1 });
    a.add_memory(130'000,
                 R"({"Bytes":50,"Device Id":0,"Device Type":1,"Addr":2})",
                 { .device_type = 1,
                   .device_id   = 0,
                   .bytes       = 50,
                   .address     = 2,
                   .allocated   = -1,
                   .reserved    = -1 });
    a.add_memory(
        140'000,
        R"({"Total Allocated":-5,"Total Reserved":-1,"Bytes":-50,"Device Id":0,"Device Type":1,"Addr":2})",
        { .device_type = 1,
          .device_id   = 0,
          .bytes       = -50,
          .address     = 2,
          .allocated   = -5,
          .reserved    = -1 });
    auto t               = a.take();
    t.schema_version     = 1;
    t.diag.total         = 4;
    t.diag.x_events      = 1;
    t.diag.memory_events = 3;
    return t;
}

// F-PAR: 40 host ops in file order k = 0..39 with ts = 1 + ((7 k) % 40) * 10 microseconds
// (a permutation, so the file order is not the time order), and 3 on another thread.
constexpr int par_lane_a = 40;

std::int64_t
par_ts_us(int k)
{
    return 1 + static_cast<std::int64_t>((k * 7) % par_lane_a) * 10;
}

constexpr std::int64_t par_lane_b_ts_us[3] = { 30, 10, 20 };

std::string
f_par_json()
{
    std::string json = R"({"schemaVersion":1,"traceEvents":[)";
    for(int k = 0; k < par_lane_a; ++k)
    {
        if(k != 0) json += ",";
        json += R"({"ph":"X","cat":"cpu_op","name":"op)" + std::to_string(k) +
                R"(","pid":10,"tid":11,"ts":)" + std::to_string(par_ts_us(k)) +
                R"(,"dur":5})";
    }
    for(int k = 0; k < 3; ++k)
    {
        json += R"(,{"ph":"X","cat":"cpu_op","name":"b)" + std::to_string(k) +
                R"(","pid":10,"tid":12,"ts":)" + std::to_string(par_lane_b_ts_us[k]) +
                R"(,"dur":5})";
    }
    json += "]}";
    return json;
}

loaded_trace_t
f_par_trace()
{
    trace_assembler a;
    for(int k = 0; k < par_lane_a; ++k)
    {
        a.add_event({ .name   = "op" + std::to_string(k),
                      .cat    = "cpu_op",
                      .pid    = 10,
                      .tid    = 11,
                      .ts_ns  = par_ts_us(k) * 1000,
                      .dur_ns = 5'000 });
    }
    for(int k = 0; k < 3; ++k)
    {
        a.add_event({ .name   = "b" + std::to_string(k),
                      .cat    = "cpu_op",
                      .pid    = 10,
                      .tid    = 12,
                      .ts_ns  = par_lane_b_ts_us[k] * 1000,
                      .dur_ns = 5'000 });
    }
    auto t           = a.take();
    t.schema_version = 1;
    t.diag.total     = par_lane_a + 3;
    t.diag.x_events  = par_lane_a + 3;
    return t;
}

// ---------------------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------------------

/**
 * A pytorch_source on a fake loader, its worker pool and, on request, the cached track
 * reader attached to it. The request is a made-up path that the fake never opens; the
 * catalog_cache_t is the default one (no progress callback, no stop predicate); the pool
 * has four workers. It does not move, because the source points at the pool's owner.
 */
struct source_under_test
{
    explicit source_under_test(std::shared_ptr<fake_store_loader> fake)
    : loader{ std::move(fake) }
    , pool{ 4 }
    , source{ source_request_t{ "/x/y.json",
                                "uuid-1",
                                { reader_types::trace_schema_t::pytorch_kineto,
                                  version_t{ 1, 0, 0 } } },
              loader }
    {
        source.load_catalog(pool, catalog_cache_t{});
    }

    explicit source_under_test(loaded_trace_t&& trace)
    : source_under_test{ std::make_shared<fake_store_loader>(
          fake_store_script_t{}.returning(pytorch::derive_store(std::move(trace)))) }
    {}

    void attach(track_read_options options = {})
    {
        reader.emplace(source.track_reads(), pool, options);
        source.attach_reader(*reader);
    }

    [[nodiscard]] const std::vector<rt::track_info_ptr_t>& tracks() const
    {
        return source.catalog()->tracks;
    }
    [[nodiscard]] const rt::track_info_ptr_t& track(std::size_t i) const
    {
        return source.catalog()->tracks.at(i);
    }

    [[nodiscard]] rt::timeline_event_list_t events(std::size_t               track_index,
                                                   const rt::event_filter_t& f = {})
    {
        return source.track_reads().acquire()->events_for_track(track(track_index), f);
    }
    [[nodiscard]] rt::counter_timeline_event_list_t counters(
        std::size_t               track_index,
        const rt::event_filter_t& f = {})
    {
        return source.track_reads().acquire()->counter_events_for_track(
            track(track_index), f);
    }
    [[nodiscard]] rt::track_info_ptr_t track_of(std::size_t id, rt::event_type_t type)
    {
        rt::timeline_event_t event{};
        event.unique_identifier = { id, type };
        return source.track_of(event);
    }

    std::shared_ptr<fake_store_loader> loader;
    common::thread_pool                pool;
    pytorch::pytorch_source            source;
    std::optional<cached_track_reader> reader;
};

struct expected_event_t
{
    std::size_t      id;
    rt::event_type_t type;
    std::uint64_t    start;
    std::uint64_t    end;
    std::string_view name;
    std::string_view cat;
};

void
expect_events(const rt::timeline_event_list_t&        actual,
              std::initializer_list<expected_event_t> expected,
              const rt::track_info_ptr_t&             track)
{
    ASSERT_EQ(actual.size(), expected.size());
    std::size_t i = 0;
    for(const auto& want : expected)
    {
        SCOPED_TRACE("event " + std::to_string(i));
        const auto& got = actual[i++];
        EXPECT_EQ(got.unique_identifier.id, want.id);
        EXPECT_EQ(got.unique_identifier.type, want.type);
        EXPECT_EQ(got.start_timestamp, want.start);
        EXPECT_EQ(got.end_timestamp, want.end);
        EXPECT_EQ(got.display_name, want.name);
        EXPECT_EQ(got.category, want.cat);
        EXPECT_EQ(got.track, track);
    }
}

struct expected_bucket_t
{
    std::size_t index;
    std::size_t count;
    double      value;
};

void
expect_buckets(const rt::track_histogram_t&             track_histogram,
               std::initializer_list<expected_bucket_t> expected,
               double                                   tolerance = 1e-6)
{
    ASSERT_EQ(track_histogram.buckets.size(), expected.size());
    std::size_t i = 0;
    for(const auto& want : expected)
    {
        SCOPED_TRACE("bucket " + std::to_string(i));
        const auto& got = track_histogram.buckets[i++];
        EXPECT_EQ(got.bucket_index, want.index);
        if(want.count != any_count) EXPECT_EQ(got.event_count, want.count);
        EXPECT_NEAR(got.value, want.value, tolerance);
    }
}

struct visit_row_t
{
    std::size_t      id;
    rt::event_type_t type;
    std::uint64_t    start;
    std::uint64_t    end;
    std::string      name;
};

void
collect_visit(void*                          context,
              rt::unique_timeline_event_id_t id,
              rt::timestamp_ns_t             start,
              rt::timestamp_ns_t             end,
              std::string_view               name)
{
    static_cast<std::vector<visit_row_t>*>(context)->push_back(
        { id.id, id.type, start, end, std::string{ name } });
}

std::vector<visit_row_t>
visit_range(source_under_test& sut,
            std::size_t        track_index,
            rt::event_type_t   type,
            std::size_t        begin,
            std::size_t        end)
{
    std::vector<visit_row_t> rows;
    sut.source.track_reads().acquire()->visit_events_in_id_range(
        sut.track(track_index), type, begin, end, &collect_visit, &rows);
    return rows;
}

void
expect_visits(const std::vector<visit_row_t>&    rows,
              std::initializer_list<visit_row_t> expected)
{
    ASSERT_EQ(rows.size(), expected.size());
    std::size_t i = 0;
    for(const auto& want : expected)
    {
        SCOPED_TRACE("visit " + std::to_string(i));
        const auto& got = rows[i++];
        EXPECT_EQ(got.id, want.id);
        EXPECT_EQ(got.type, want.type);
        EXPECT_EQ(got.start, want.start);
        EXPECT_EQ(got.end, want.end);
        EXPECT_EQ(got.name, want.name);
    }
}

void
expect_binds(const std::filesystem::path& dir,
             const std::string&           json,
             const loaded_trace_t&        assembled)
{
    const auto path   = write_text(dir, "fixture.json", json);
    const auto loaded = pytorch::load_kineto(path.string(),
                                             {},
                                             pytorch::production_file_system(),
                                             pytorch::production_gzip_codec());
    EXPECT_TRUE(traces_equal(assembled, loaded));
}

constexpr auto region    = rt::event_type_t::region;
constexpr auto kernel    = rt::event_type_t::kernel_dispatch;
constexpr auto copy      = rt::event_type_t::memory_copy;
constexpr auto allocate  = rt::event_type_t::memory_allocate;
constexpr auto hip_event = rt::event_type_t::hip_event;

constexpr std::uint64_t no_stream = 18446744073709551615ULL;

// ---------------------------------------------------------------------------------------
// Binding tests: each assembled fixture against its JSON text, through load_kineto.
// ---------------------------------------------------------------------------------------

class KinetoSourceTracksBinding : public KinetoFixture
{};

TEST_F(KinetoSourceTracksBinding, FGpuPlusMatchesItsJson)
{
    expect_binds(per_test_dir(), f_gpu_plus_json(), f_gpu_plus_trace());
}

TEST_F(KinetoSourceTracksBinding, FNestMatchesItsJson)
{
    expect_binds(per_test_dir(), f_nest_json(), f_nest_trace());
}

TEST_F(KinetoSourceTracksBinding, FMem4MatchesItsJson)
{
    expect_binds(per_test_dir(), f_mem_json(false), f_mem_trace(false));
}

TEST_F(KinetoSourceTracksBinding, FMemCpu4MatchesItsJson)
{
    expect_binds(per_test_dir(), f_mem_json(true), f_mem_trace(true));
}

TEST_F(KinetoSourceTracksBinding, FMemPartialMatchesItsJson)
{
    expect_binds(per_test_dir(), f_mem_partial_json(), f_mem_partial_trace());
}

TEST_F(KinetoSourceTracksBinding, FParMatchesItsJson)
{
    expect_binds(per_test_dir(), f_par_json(), f_par_trace());
}

// ---------------------------------------------------------------------------------------
// KT-01 .. KT-07: the catalog the source builds
// ---------------------------------------------------------------------------------------

// KT-01: F-MIN
TEST(KinetoSourceTracks, KT01_MinimalTraceGivesOneStableCatalog)
{
    source_under_test sut{ f_min_trace() };
    const auto&       first  = sut.source.catalog();
    const auto&       second = sut.source.catalog();
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first, second);
    EXPECT_TRUE(sut.source.supports_table_events());
    ASSERT_EQ(sut.tracks().size(), 1U);
    EXPECT_EQ(sut.track(0)->event_count, 1U);
}

// KT-02: F-GPU+
TEST(KinetoSourceTracks, KT02_HostAndStreamTracksFromGpuTrace)
{
    source_under_test sut{ f_gpu_plus_trace() };
    sut.attach();
    ASSERT_EQ(sut.tracks().size(), 2U);

    const auto& host = sut.track(0);
    EXPECT_EQ(host->name, "main");
    EXPECT_EQ(host->category, rt::track_kind_t::thread);
    EXPECT_EQ(host->event_count, 2U);
    EXPECT_EQ(host->start_ts, 100'000U);
    EXPECT_EQ(host->end_ts, 150'000U);
    EXPECT_EQ(sut.reader->nesting_depth(host), 2U);

    const auto& stream = sut.track(1);
    EXPECT_EQ(stream->name, "GPU 0 / Stream 7");
    EXPECT_EQ(stream->category, rt::track_kind_t::stream);
    EXPECT_EQ(stream->agent_id, 1U);
    EXPECT_EQ(stream->stream_id, 7U);
    EXPECT_EQ(stream->event_count, 1U);
    EXPECT_EQ(stream->start_ts, 130'000U);
    EXPECT_EQ(stream->end_ts, 150'000U);
}

// KT-03: the committed trace g1 through the production loader
TEST(KinetoSourceTracks, KT03_RealTraceGetsMemoryTracks)
{
    const auto problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;

    const auto              path = data_path(kineto_guard_file).string();
    common::thread_pool     pool{ 4 };
    pytorch::pytorch_source source{ source_request_t{
                                        path,
                                        "uuid-g1",
                                        { reader_types::trace_schema_t::pytorch_kineto,
                                          version_t{ 1, 0, 0 } } },
                                    pytorch::production_store_loader() };
    source.load_catalog(pool, catalog_cache_t{});

    const auto& catalog = source.catalog();
    ASSERT_NE(catalog, nullptr);
    ASSERT_EQ(catalog->tracks.size(), 6U);
    for(std::size_t i = 4; i < 6; ++i)
    {
        SCOPED_TRACE("track " + std::to_string(i));
        const auto& track = catalog->tracks[i];
        EXPECT_EQ(track->name, i == 4 ? "ALLOCATED MEMORY" : "RESERVED MEMORY");
        EXPECT_EQ(track->category, rt::track_kind_t::pmc_memory);
        EXPECT_EQ(track->agent_id, 1U);
        EXPECT_EQ(track->event_count, 128U);
        const auto* points = catalog->memory_activity_points(track->id);
        ASSERT_NE(points, nullptr);
        ASSERT_EQ(points->size(), 128U);
        for(std::size_t p = 0; p < points->size(); ++p)
        {
            EXPECT_EQ((*points)[p].id, 2 * p + (i == 4 ? 1 : 2));
        }
    }
}

// KT-04: F-MEM-4
TEST(KinetoSourceTracks, KT04_MemoryTracksFromDeviceSamples)
{
    source_under_test sut{ f_mem_trace(false) };
    ASSERT_EQ(sut.tracks().size(), 3U);
    EXPECT_EQ(sut.track(0)->name, "Thread 11");
    EXPECT_EQ(sut.track(0)->event_count, 5U);

    const auto& allocated = sut.track(1);
    EXPECT_EQ(allocated->name, "ALLOCATED MEMORY");
    EXPECT_EQ(allocated->category, rt::track_kind_t::pmc_memory);
    EXPECT_EQ(allocated->agent_id, 1U);
    const auto* a = sut.source.catalog()->memory_activity_points(allocated->id);
    ASSERT_NE(a, nullptr);
    ASSERT_EQ(a->size(), 3U);
    const std::uint64_t a_start[] = { 120'000, 140'000, 150'000 };
    const double        a_value[] = { 4096, 0, 0 };
    for(std::size_t i = 0; i < 3; ++i)
    {
        SCOPED_TRACE("allocated point " + std::to_string(i));
        EXPECT_EQ((*a)[i].id, 2 * i + 1);
        EXPECT_EQ((*a)[i].start, a_start[i]);
        EXPECT_EQ((*a)[i].end, a_start[i]);
        EXPECT_EQ((*a)[i].value, a_value[i]);
    }

    const auto& reserved = sut.track(2);
    EXPECT_EQ(reserved->name, "RESERVED MEMORY");
    EXPECT_EQ(reserved->agent_id, 1U);
    const auto* r = sut.source.catalog()->memory_activity_points(reserved->id);
    ASSERT_NE(r, nullptr);
    ASSERT_EQ(r->size(), 3U);
    for(std::size_t i = 0; i < 3; ++i)
    {
        SCOPED_TRACE("reserved point " + std::to_string(i));
        EXPECT_EQ((*r)[i].id, 2 * i + 2);
        EXPECT_EQ((*r)[i].start, a_start[i]);
        EXPECT_EQ((*r)[i].value, 8192);
    }
}

// KT-05: F-MEM-CPU4
TEST(KinetoSourceTracks, KT05_CpuSampleMakesItsOwnAgentTracks)
{
    source_under_test sut{ f_mem_trace(true) };
    ASSERT_EQ(sut.tracks().size(), 5U);
    const auto& host = sut.track(0);
    for(std::size_t i = 3; i < 5; ++i)
    {
        SCOPED_TRACE("track " + std::to_string(i));
        const auto& track = sut.track(i);
        EXPECT_EQ(track->name, i == 3 ? "ALLOCATED MEMORY" : "RESERVED MEMORY");
        EXPECT_EQ(track->category, rt::track_kind_t::pmc_memory);
        EXPECT_EQ(track->agent_id, 2U);
        EXPECT_EQ(track->process_info, host->process_info);
        EXPECT_NE(track->process_info, nullptr);
        EXPECT_EQ(track->node_info, host->node_info);
        EXPECT_NE(track->node_info, nullptr);
        const auto* points = sut.source.catalog()->memory_activity_points(track->id);
        ASSERT_NE(points, nullptr);
        ASSERT_EQ(points->size(), 1U);
        EXPECT_EQ((*points)[0].start, 170'000U);
        EXPECT_EQ((*points)[0].value, i == 3 ? 500 : 1000);
    }
}

// KT-06: F-MEM-PARTIAL
TEST(KinetoSourceTracks, KT06_SamplesWithoutTotalsMakeNoSeries)
{
    source_under_test sut{ f_mem_partial_trace() };
    ASSERT_EQ(sut.tracks().size(), 2U);
    EXPECT_EQ(sut.track(0)->name, "Thread 11");
    EXPECT_EQ(sut.track(0)->event_count, 4U);
    const auto& allocated = sut.track(1);
    EXPECT_EQ(allocated->name, "ALLOCATED MEMORY");
    const auto* points = sut.source.catalog()->memory_activity_points(allocated->id);
    ASSERT_NE(points, nullptr);
    ASSERT_EQ(points->size(), 1U);
    EXPECT_EQ((*points)[0].start, 120'000U);
    EXPECT_EQ((*points)[0].value, 100);
    for(const auto& track : sut.tracks())
    {
        EXPECT_NE(track->name, "RESERVED MEMORY");
    }
}

// KT-07: F-TABLE, the four memory tracks
TEST(KinetoSourceTracks, KT07_MemoryTrackFieldsOnTableTrace)
{
    source_under_test sut{ f_table_trace() };
    ASSERT_EQ(sut.tracks().size(), 10U);
    struct want_t
    {
        const char*   name;
        std::size_t   agent;
        std::size_t   count;
        std::uint64_t start;
        std::uint64_t end;
        double        low;
        double        high;
    };
    const want_t want[] = {
        { "ALLOCATED MEMORY", 1, 2, 120'000, 320'000, 0, 4096 },
        { "RESERVED MEMORY", 1, 2, 120'000, 320'000, 8192, 8192 },
        { "ALLOCATED MEMORY", 2, 1, 340'000, 340'000, 512, 512 },
        { "RESERVED MEMORY", 2, 1, 340'000, 340'000, 4096, 4096 },
    };
    for(std::size_t i = 0; i < 4; ++i)
    {
        SCOPED_TRACE("track " + std::to_string(i + 6));
        const auto& track = sut.track(i + 6);
        EXPECT_EQ(track->name, want[i].name);
        EXPECT_EQ(track->category, rt::track_kind_t::pmc_memory);
        EXPECT_EQ(track->agent_id, want[i].agent);
        EXPECT_EQ(track->event_count, want[i].count);
        EXPECT_EQ(track->start_ts, want[i].start);
        EXPECT_EQ(track->end_ts, want[i].end);
        ASSERT_TRUE(track->value_range.has_value());
        EXPECT_EQ(track->value_range->min, want[i].low);
        EXPECT_EQ(track->value_range->max, want[i].high);
        EXPECT_EQ(track->process_info, sut.track(0)->process_info);
    }
}

// ---------------------------------------------------------------------------------------
// KT-08 .. KT-11: track order, ids, track_of
// ---------------------------------------------------------------------------------------

// KT-08: F-TABLE
TEST(KinetoSourceTracks, KT08_TrackOrderAndIdsOnTableTrace)
{
    source_under_test sut{ f_table_trace() };
    sut.attach();
    ASSERT_EQ(sut.tracks().size(), 10U);
    struct want_t
    {
        const char*   name;
        std::size_t   agent;
        std::uint64_t stream;
    };
    const want_t want[] = {
        { "main", 0, 0 },
        { "Thread 12", 0, 0 },
        { "Thread 21", 0, 0 },
        { "GPU 0 / Device-wide", 1, no_stream },
        { "GPU 0 / Stream 7", 1, 7 },
        { "GPU 1 / Stream 3", 2, 3 },
        { "ALLOCATED MEMORY", 1, 0 },
        { "RESERVED MEMORY", 1, 0 },
        { "ALLOCATED MEMORY", 2, 0 },
        { "RESERVED MEMORY", 2, 0 },
    };
    for(std::size_t i = 0; i < 10; ++i)
    {
        SCOPED_TRACE("track " + std::to_string(i));
        const auto& track = sut.track(i);
        EXPECT_EQ(track->id, i);
        EXPECT_EQ(track->name, want[i].name);
        if(i >= 3 && i <= 5)
        {
            EXPECT_EQ(track->agent_id, want[i].agent);
            EXPECT_EQ(track->stream_id, want[i].stream);
        }
        if(i >= 6) EXPECT_EQ(track->agent_id, want[i].agent);
    }
    EXPECT_EQ(sut.track(0)->event_count, 7U);
    EXPECT_EQ(sut.reader->nesting_depth(sut.track(0)), 2U);
    EXPECT_EQ(sut.track(1)->event_count, 1U);
    EXPECT_EQ(sut.track(2)->event_count, 1U);
}

// KT-09: F-TABLE, ids per type
TEST(KinetoSourceTracks, KT09_IdsPerTypeFollowTrackOrder)
{
    source_under_test sut{ f_table_trace() };
    const auto        ids_of = [&sut](std::size_t track_index, rt::event_type_t type) {
        std::vector<std::size_t> ids;
        for(const auto& e : sut.events(track_index))
        {
            if(e.unique_identifier.type == type) ids.push_back(e.unique_identifier.id);
        }
        return ids;
    };
    using ids_t = std::vector<std::size_t>;
    EXPECT_EQ(ids_of(0, region), (ids_t{ 1, 2, 3, 4 }));
    EXPECT_EQ(ids_of(1, region), (ids_t{ 5 }));
    EXPECT_EQ(ids_of(2, region), (ids_t{ 6 }));
    EXPECT_EQ(ids_of(4, kernel), (ids_t{ 1, 2, 3 }));
    EXPECT_EQ(ids_of(5, kernel), (ids_t{ 4 }));
    EXPECT_EQ(ids_of(4, copy), (ids_t{ 1 }));
    EXPECT_EQ(ids_of(5, copy), (ids_t{ 2 }));
    EXPECT_EQ(ids_of(0, allocate), (ids_t{ 1, 2, 3 }));
    EXPECT_EQ(ids_of(3, hip_event), (ids_t{ 1 }));
}

// KT-10: F-TABLE
TEST(KinetoSourceTracks, KT10_TrackOfFindsTheOwningTrack)
{
    source_under_test sut{ f_table_trace() };
    const auto        check =
        [&sut](std::size_t id, rt::event_type_t type, std::size_t track_index) {
            SCOPED_TRACE("id " + std::to_string(id) + " type " +
                         std::to_string(static_cast<int>(type)));
            const auto found = sut.track_of(id, type);
            ASSERT_NE(found, nullptr);
            EXPECT_EQ(found, sut.track(track_index));
            EXPECT_EQ(found.get(), sut.source.catalog()->tracks[track_index].get());
        };
    check(5, region, 1);
    check(6, region, 2);
    check(2, region, 0);
    check(4, kernel, 5);
    check(1, kernel, 4);
    check(2, copy, 5);
    check(3, allocate, 0);
    check(1, hip_event, 3);
}

// KT-11: F-TABLE
TEST(KinetoSourceTracks, KT11_TrackOfAnswersNullForUnknownEvents)
{
    source_under_test sut{ f_table_trace() };
    EXPECT_EQ(sut.track_of(0, region), nullptr);
    EXPECT_EQ(sut.track_of(7, region), nullptr);
    EXPECT_EQ(sut.track_of(5, kernel), nullptr);
    EXPECT_EQ(sut.track_of(3, copy), nullptr);
    EXPECT_EQ(sut.track_of(4, allocate), nullptr);
    EXPECT_EQ(sut.track_of(2, hip_event), nullptr);
    EXPECT_EQ(sut.track_of(1, rt::event_type_t::sample), nullptr);
    EXPECT_EQ(sut.track_of(1, rt::event_type_t::pmc_event), nullptr);
    EXPECT_EQ(sut.track_of(1, static_cast<rt::event_type_t>(9)), nullptr);
    EXPECT_EQ(sut.track_of(1, static_cast<rt::event_type_t>(100)), nullptr);
}

// ---------------------------------------------------------------------------------------
// KT-12 .. KT-24: the track reads
// ---------------------------------------------------------------------------------------

// KT-12: F-GPU+
TEST(KinetoSourceTracks, KT12_TrackReadsGivesFreshReaders)
{
    source_under_test sut{ f_gpu_plus_trace() };
    EXPECT_EQ(&sut.source.track_reads(), &sut.source.track_reads());
    auto a = sut.source.track_reads().acquire();
    auto b = sut.source.track_reads().acquire();
    auto c = sut.source.track_reads().try_acquire();
    auto d = sut.source.track_reads().try_acquire();
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);
    ASSERT_NE(d, nullptr);
    const std::vector<const void*> all{ a.get(), b.get(), c.get(), d.get() };
    for(std::size_t i = 0; i < all.size(); ++i)
    {
        for(std::size_t j = i + 1; j < all.size(); ++j)
        {
            EXPECT_NE(all[i], all[j]) << i << " and " << j;
        }
    }
}

// KT-13: F-TABLE, the host track
TEST(KinetoSourceTracks, KT13_HostTrackEventsInStartOrder)
{
    source_under_test sut{ f_table_trace() };
    expect_events(sut.events(0),
                  { { 1, region, 100'000, 200'000, "aten::mm", "cpu_op" },
                    { 2, region, 110'000, 120'000, "cudaLaunchKernel", "cuda_runtime" },
                    { 1, allocate, 120'000, 120'000, "[memory]", "cpu_instant_event" },
                    { 3, region, 300'000, 310'000, "aten::relu", "cpu_op" },
                    { 4, region, 310'000, 312'000, "cudaLaunchKernel", "cuda_runtime" },
                    { 2, allocate, 320'000, 320'000, "[memory]", "cpu_instant_event" },
                    { 3, allocate, 340'000, 340'000, "[memory]", "cpu_instant_event" } },
                  sut.track(0));
}

// KT-14: F-TABLE, the device tracks
TEST(KinetoSourceTracks, KT14_DeviceTrackEventsInStartOrder)
{
    source_under_test sut{ f_table_trace() };
    expect_events(
        sut.events(3),
        { { 1, hip_event, 240'000, 245'000, "Stream Wait Event", "cuda_sync" } },
        sut.track(3));
    expect_events(sut.events(4),
                  { { 1, kernel, 130'000, 140'000, "kA", "kernel" },
                    { 1, copy, 200'000, 210'000, "Memcpy HtoD", "gpu_memcpy" },
                    { 2, kernel, 330'000, 340'000, "kB", "kernel" },
                    { 3, kernel, 400'000, 420'000, "kA", "kernel" } },
                  sut.track(4));
    expect_events(sut.events(5),
                  { { 4, kernel, 150'000, 160'000, "kC", "kernel" },
                    { 2, copy, 220'000, 230'000, "Memcpy DtoH", "gpu_memcpy" } },
                  sut.track(5));
}

// KT-15: F-TABLE
TEST(KinetoSourceTracks, KT15_MemoryTracksHaveNoDurationEvents)
{
    source_under_test sut{ f_table_trace() };
    for(std::size_t i = 6; i < 10; ++i)
    {
        SCOPED_TRACE("track " + std::to_string(i));
        EXPECT_TRUE(sut.events(i).empty());
    }
}

// KT-16: F-TABLE
TEST(KinetoSourceTracks, KT16_MemoryTracksAnswerCounterEvents)
{
    source_under_test sut{ f_table_trace() };
    struct want_t
    {
        std::size_t   track;
        std::uint64_t ts;
        double        value;
    };
    const std::vector<std::pair<std::size_t, std::vector<want_t>>> table = {
        { 6, { { 6, 120'000, 4096 }, { 6, 320'000, 0 } } },
        { 7, { { 7, 120'000, 8192 }, { 7, 320'000, 8192 } } },
        { 8, { { 8, 340'000, 512 } } },
        { 9, { { 9, 340'000, 4096 } } },
    };
    for(const auto& [track_index, wants] : table)
    {
        SCOPED_TRACE("track " + std::to_string(track_index));
        const auto got = sut.counters(track_index);
        ASSERT_EQ(got.size(), wants.size());
        for(std::size_t i = 0; i < wants.size(); ++i)
        {
            EXPECT_EQ(got[i].timestamp, wants[i].ts);
            EXPECT_EQ(got[i].value, wants[i].value);
            EXPECT_EQ(got[i].track, sut.track(track_index));
            EXPECT_EQ(got[i].unique_identifier.id, 0U);
        }
    }
}

// KT-17: F-TABLE
TEST(KinetoSourceTracks, KT17_DurationTracksHaveNoCounterEvents)
{
    source_under_test sut{ f_table_trace() };
    EXPECT_TRUE(sut.counters(0).empty());
    EXPECT_TRUE(sut.counters(4).empty());
}

// KT-18: F-TABLE
TEST(KinetoSourceTracks, KT18_ReadsRefuseEveryFilter)
{
    source_under_test                                       sut{ f_table_trace() };
    std::vector<std::pair<const char*, rt::event_filter_t>> filters;
    {
        rt::event_filter_t f;
        f.time_window.start = 1;
        filters.emplace_back("time_window.start", f);
    }
    {
        rt::event_filter_t f;
        f.time_window.end = 1;
        filters.emplace_back("time_window.end", f);
    }
    {
        rt::event_filter_t f;
        f.pagination.limit = 1;
        filters.emplace_back("pagination.limit", f);
    }
    {
        rt::event_filter_t f;
        f.pagination.offset = 1;
        filters.emplace_back("pagination.offset", f);
    }
    {
        rt::event_filter_t f;
        f.sort = rt::sort_t{ rt::sort_property_t::end, rt::sort_order_t::descending };
        filters.emplace_back("sort", f);
    }
    {
        rt::event_filter_t f;
        f.types = { region };
        filters.emplace_back("types", f);
    }

    EXPECT_NO_THROW((void) sut.events(0, rt::event_filter_t{}));
    EXPECT_NO_THROW((void) sut.counters(6, rt::event_filter_t{}));
    for(const auto& [what, filter] : filters)
    {
        SCOPED_TRACE(what);
        const auto expect_refused = [](const auto& call) {
            try
            {
                call();
                ADD_FAILURE() << "no exception";
            } catch(const std::invalid_argument& e)
            {
                EXPECT_STREQ(e.what(), "pytorch: track reads take no filter");
            } catch(...)
            {
                ADD_FAILURE() << "wrong exception type";
            }
        };
        expect_refused([&] { (void) sut.events(0, filter); });
        expect_refused([&] { (void) sut.counters(6, filter); });
    }
}

// KT-19: F-TABLE
TEST(KinetoSourceTracks, KT19_EventIdSpanPerType)
{
    source_under_test sut{ f_table_trace() };
    auto              reader = sut.source.track_reads().acquire();
    using span_t             = std::optional<std::pair<std::size_t, std::size_t>>;
    EXPECT_EQ(reader->event_id_span(region), (span_t{ { 1, 6 } }));
    EXPECT_EQ(reader->event_id_span(kernel), (span_t{ { 1, 4 } }));
    EXPECT_EQ(reader->event_id_span(copy), (span_t{ { 1, 2 } }));
    EXPECT_EQ(reader->event_id_span(allocate), (span_t{ { 1, 3 } }));
    EXPECT_EQ(reader->event_id_span(hip_event), (span_t{ { 1, 1 } }));
    EXPECT_EQ(reader->event_id_span(rt::event_type_t::sample), std::nullopt);
    EXPECT_EQ(reader->event_id_span(rt::event_type_t::pmc_event), std::nullopt);
    EXPECT_EQ(reader->event_id_span(static_cast<rt::event_type_t>(7)), std::nullopt);
    EXPECT_EQ(reader->event_id_span(static_cast<rt::event_type_t>(100)), std::nullopt);
}

// KT-20: F-TABLE
TEST(KinetoSourceTracks, KT20_VisitReadsTheIdRangeOnly)
{
    source_under_test sut{ f_table_trace() };
    expect_visits(visit_range(sut, 0, region, 2, 4),
                  { { 2, region, 110'000, 120'000, "cudaLaunchKernel" },
                    { 3, region, 300'000, 310'000, "aten::relu" } });
}

// KT-21: F-TABLE
TEST(KinetoSourceTracks, KT21_VisitKeepsEachTracksOwnIds)
{
    source_under_test sut{ f_table_trace() };
    const auto        wide = visit_range(sut, 0, region, 0, 100);
    ASSERT_EQ(wide.size(), 4U);
    for(std::size_t i = 0; i < wide.size(); ++i)
    {
        EXPECT_EQ(wide[i].id, i + 1);
        EXPECT_EQ(wide[i].type, region);
    }
    expect_visits(visit_range(sut, 1, region, 1, 100),
                  { { 5, region, 150'000, 160'000, "aten::add" } });
    expect_visits(visit_range(sut, 2, region, 6, 7),
                  { { 6, region, 100'000, 110'000, "other_proc_op" } });
}

// KT-22: F-TABLE
TEST(KinetoSourceTracks, KT22_VisitOfNothingVisitsNothing)
{
    source_under_test sut{ f_table_trace() };
    EXPECT_NO_THROW(EXPECT_TRUE(visit_range(sut, 0, kernel, 1, 10).empty()));
    EXPECT_NO_THROW(EXPECT_TRUE(visit_range(sut, 0, region, 3, 3).empty()));
    EXPECT_NO_THROW(EXPECT_TRUE(visit_range(sut, 0, region, 5, 2).empty()));
    EXPECT_NO_THROW(EXPECT_TRUE(
        visit_range(sut, 0, static_cast<rt::event_type_t>(9), 1, 10).empty()));
}

// KT-23: F-TABLE
TEST(KinetoSourceTracks, KT23_VisitOnAMemoryTrackThrows)
{
    source_under_test sut{ f_table_trace() };
    EXPECT_THROW((void) visit_range(sut, 6, region, 1, 2), std::out_of_range);
}

// KT-24: F-PAR
TEST(KinetoSourceTracks, KT24_ParallelReadEqualsSerialRead)
{
    source_under_test sut{ f_par_trace() };
    ASSERT_EQ(sut.tracks().size(), 2U);
    EXPECT_EQ(sut.track(0)->name, "Thread 11");
    EXPECT_EQ(sut.track(0)->event_count, 40U);
    EXPECT_EQ(sut.track(1)->name, "Thread 12");
    EXPECT_EQ(sut.track(1)->event_count, 3U);

    cached_track_reader serial{ sut.source.track_reads(), sut.pool, {} };
    cached_track_reader parallel{ sut.source.track_reads(),
                                  sut.pool,
                                  track_read_options{ .parallel_read_min_events = 1,
                                                      .parallel_read_parts      = 4 } };
    cached_track_reader small_lane_threshold{
        sut.source.track_reads(),
        sut.pool,
        track_read_options{ .parallel_read_min_events = 4, .parallel_read_parts = 4 }
    };

    const auto same = [](const ph_event_list_t& a, const ph_event_list_t& b) {
        ASSERT_EQ(a.list_size, b.list_size);
        for(std::uint32_t i = 0; i < a.list_size; ++i)
        {
            SCOPED_TRACE("event " + std::to_string(i));
            EXPECT_EQ(a.events[i].id, b.events[i].id);
            EXPECT_EQ(a.events[i].start, b.events[i].start);
            EXPECT_EQ(a.events[i].end, b.events[i].end);
            EXPECT_STREQ(a.events[i].name, b.events[i].name);
            EXPECT_EQ(a.events[i].type, b.events[i].type);
            EXPECT_EQ(a.events[i].nesting_depth, b.events[i].nesting_depth);
            EXPECT_EQ(a.events[i].track_id, b.events[i].track_id);
        }
    };

    const auto serial_a = serial.events(sut.track(0), 0, 0);
    // The formula of the fixture, not the reader: rank r starts at 1 + 10 r microseconds
    // and is the op of file position (23 r) % 40.
    ASSERT_EQ(serial_a.list_size, 40U);
    for(std::uint32_t r = 0; r < 40; ++r)
    {
        SCOPED_TRACE("rank " + std::to_string(r));
        EXPECT_EQ(serial_a.events[r].id, r + 1U);
        EXPECT_EQ(serial_a.events[r].start, (1 + 10 * r) * 1000ULL);
        EXPECT_EQ(serial_a.events[r].end, (1 + 10 * r) * 1000ULL + 5000ULL);
        EXPECT_EQ(std::string{ serial_a.events[r].name },
                  "op" + std::to_string((r * 23) % 40));
        EXPECT_EQ(serial_a.events[r].type, PH_EVENT_TYPE_REGION);
        EXPECT_EQ(serial_a.events[r].nesting_depth, 1U);
        EXPECT_EQ(serial_a.events[r].track_id, 0U);
    }
    same(serial_a, parallel.events(sut.track(0), 0, 0));
    EXPECT_EQ(serial.nesting_depth(sut.track(0)), parallel.nesting_depth(sut.track(0)));

    const auto serial_b = serial.events(sut.track(1), 0, 0);
    ASSERT_EQ(serial_b.list_size, 3U);
    const char* const b_names[] = { "b1", "b2", "b0" };
    for(std::uint32_t i = 0; i < 3; ++i)
    {
        EXPECT_EQ(serial_b.events[i].id, 41U + i);
        EXPECT_EQ(std::string{ serial_b.events[i].name }, b_names[i]);
        EXPECT_EQ(serial_b.events[i].start, (10 + 10 * i) * 1000ULL);
    }
    same(serial_b, small_lane_threshold.events(sut.track(1), 0, 0));
    same(serial_b, parallel.events(sut.track(1), 0, 0));
}

// ---------------------------------------------------------------------------------------
// KT-25 .. KT-30: the histogram
// ---------------------------------------------------------------------------------------

// KT-25: F-MIN
TEST(KinetoSourceTracks, KT25_HistogramNeedsTheTrackReader)
{
    source_under_test sut{ f_min_trace() };
    try
    {
        (void) sut.source.histogram(histogram_grid_t{ 0, 10, 4 });
        ADD_FAILURE() << "no exception";
    } catch(const std::logic_error& e)
    {
        EXPECT_STREQ(e.what(), "pytorch: histogram needs the track reader");
    }
}

// KT-26: F-MEM-4
TEST(KinetoSourceTracks, KT26_MemoryTrackBucketIsTheMeanOfItsSamples)
{
    source_under_test sut{ f_mem_trace(false) };
    sut.attach();
    const auto h = sut.source.histogram(histogram_grid_t{ 0, 50001, 4 });
    EXPECT_EQ(h.origin_ts, 1000U);
    EXPECT_EQ(h.bucket_size, 50001U);
    EXPECT_EQ(h.bucket_count, 4U);
    ASSERT_EQ(h.tracks.size(), 3U);
    expect_buckets(h.tracks[0],
                   { { 0, any_count, 50001 },
                     { 1, any_count, 50001 },
                     { 2, any_count, 50001 },
                     { 3, any_count, 49997 } });
    expect_buckets(h.tracks[1], { { 2, 3, 4096.0 / 3.0 } }, 0.01);
    expect_buckets(h.tracks[2], { { 2, 3, 8192 } });
}

// KT-27: F-TABLE
TEST(KinetoSourceTracks, KT27_HistogramOfEveryTrackKindOnTableTrace)
{
    source_under_test sut{ f_table_trace() };
    sut.attach();
    const auto h = sut.source.histogram(histogram_grid_t{ 0, 80001, 4 });
    ASSERT_EQ(h.tracks.size(), 10U);
    expect_buckets(h.tracks[0], { { 0, 2, 90001 }, { 1, 1, 19999 }, { 2, 2, 12000 } });
    expect_buckets(h.tracks[1], { { 0, 1, 10000 } });
    expect_buckets(h.tracks[2], { { 0, 1, 10000 } });
    expect_buckets(h.tracks[3], { { 1, 1, 5000 } });
    expect_buckets(
        h.tracks[4],
        { { 0, 1, 10000 }, { 1, 1, 10000 }, { 2, 1, 10000 }, { 3, 1, 20000 } });
    expect_buckets(h.tracks[5], { { 0, 1, 10000 }, { 1, 1, 10000 } });
    expect_buckets(h.tracks[6], { { 0, 1, 4096 }, { 1, 0, 4096 }, { 2, 1, 0 } });
    expect_buckets(h.tracks[7], { { 0, 1, 8192 }, { 1, 0, 8192 }, { 2, 1, 8192 } });
    expect_buckets(h.tracks[8], { { 2, 1, 512 } });
    expect_buckets(h.tracks[9], { { 2, 1, 4096 } });
}

// KT-28: F-NEST
TEST(KinetoSourceTracks, KT28_NestedEventsCountOnceEachInTheirBuckets)
{
    source_under_test sut{ f_nest_trace() };
    sut.attach();
    const auto h = sut.source.histogram(histogram_grid_t{ 0, 51251, 4 });
    ASSERT_EQ(h.tracks.size(), 1U);
    expect_buckets(
        h.tracks[0],
        { { 0, 3, 101251 }, { 1, 3, 81251 }, { 2, 1, 17498 }, { 3, 1, 5000 } });
}

// KT-29: F-GPU+
TEST(KinetoSourceTracks, KT29_HistogramOfHostAndStreamTracks)
{
    source_under_test sut{ f_gpu_plus_trace() };
    sut.attach();
    const auto h = sut.source.histogram(histogram_grid_t{ 0, 12501, 4 });
    ASSERT_EQ(h.tracks.size(), 2U);
    EXPECT_EQ(h.origin_ts, 100'000U);
    expect_buckets(
        h.tracks[0],
        { { 0, 2, 15002 }, { 1, 2, 20000 }, { 2, 1, 12501 }, { 3, 1, 12497 } });
    expect_buckets(h.tracks[1], { { 2, 1, 7503 }, { 3, 1, 12497 } });
}

// KT-30: an empty store
TEST(KinetoSourceTracks, KT30_HistogramOfAnEmptyStoreIsEmpty)
{
    source_under_test sut{ std::make_shared<fake_store_loader>() };
    sut.attach();
    rt::histogram_t h;
    ASSERT_NO_THROW(h = sut.source.histogram(histogram_grid_t{ 5, 10, 3 }));
    EXPECT_EQ(h.bucket_count, 3U);
    EXPECT_EQ(h.bucket_size, 10U);
    for(const auto& track : h.tracks)
    {
        for(const auto& bucket : track.buckets)
        {
            EXPECT_EQ(bucket.event_count, 0U);
        }
    }
}

// ---------------------------------------------------------------------------------------
// KT-31: the committed trace, whole
// ---------------------------------------------------------------------------------------

TEST(KinetoSourceTracks, KT31_RealTraceTracksAndIdSpans)
{
    const auto problem = kineto_data_guard(kineto_data_dir());
    ASSERT_TRUE(problem.empty()) << problem;

    const auto              path = data_path(kineto_guard_file).string();
    common::thread_pool     pool{ 4 };
    pytorch::pytorch_source source{ source_request_t{
                                        path,
                                        "uuid-g1",
                                        { reader_types::trace_schema_t::pytorch_kineto,
                                          version_t{ 1, 0, 0 } } },
                                    pytorch::production_store_loader() };
    source.load_catalog(pool, catalog_cache_t{});

    const auto& tracks = source.catalog()->tracks;
    ASSERT_EQ(tracks.size(), 6U);
    const char* const names[] = {
        "thread 2097695 (python3)", "thread 2097749 (pt_autograd_0)",
        "PyTorch Profiler",         "GPU 2 / Stream 0",
        "ALLOCATED MEMORY",         "RESERVED MEMORY"
    };
    const std::size_t counts[] = { 747, 533, 1, 83, 128, 128 };
    for(std::size_t i = 0; i < 6; ++i)
    {
        SCOPED_TRACE("track " + std::to_string(i));
        EXPECT_EQ(tracks[i]->name, names[i]);
        EXPECT_EQ(tracks[i]->event_count, counts[i]);
    }

    auto reader  = source.track_reads().acquire();
    using span_t = std::optional<std::pair<std::size_t, std::size_t>>;
    EXPECT_EQ(reader->event_id_span(allocate), (span_t{ { 1, 128 } }));
    EXPECT_EQ(reader->event_id_span(kernel), (span_t{ { 1, 81 } }));

    std::size_t regions = 0;
    for(std::size_t i = 0; i < 4; ++i)
    {
        for(const auto& e : reader->events_for_track(tracks[i], {}))
        {
            if(e.unique_identifier.type == region) ++regions;
        }
    }
    const auto region_span = reader->event_id_span(region);
    ASSERT_TRUE(region_span.has_value());
    EXPECT_EQ(region_span->first, 1U);
    EXPECT_EQ(region_span->second, regions);
}

}  // namespace
}  // namespace profiler_hub::test
