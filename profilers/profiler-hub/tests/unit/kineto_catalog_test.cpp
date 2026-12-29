// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// S6: the catalog the store is filled into (plan rows KC-01 .. KC-15). The rows fill a
// catalog from a store derived from a hand-assembled trace (kineto_store_fx.hpp); the
// binding tests at the end check that load_kineto reads the JSON text of each fixture
// into that same trace. KC-15 reads a committed trace.

#include "kineto_fixture.hpp"
#include "kineto_store_fx.hpp"

#include "formats/pytorch/kineto_loader.hpp"
#include "formats/pytorch/kineto_production.hpp"
#include "formats/pytorch/pytorch_catalog.hpp"
#include "formats/pytorch/pytorch_store.hpp"
#include "profiler-hub/cpp/reader_types.hpp"
#include "reader_catalog.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace profiler_hub::test
{
namespace
{
using namespace sfx;
using pytorch::derive_store;
using pytorch::fill_catalog;
using pytorch::load_store;

// A store and the catalog filled from it.
struct filled_t
{
    explicit filled_t(pytorch_store_t source)
    : store(std::move(source))
    , first_name_id(fill_catalog(catalog, store))
    {}

    pytorch_store_t  store;
    reader_catalog_t catalog;
    std::size_t      first_name_id;
};

filled_t
fill(const fixture_t& f)
{
    return filled_t{ derive_store(loaded_trace_t{ f.trace }) };
}

filled_t
fill(loaded_trace_t trace)
{
    return filled_t{ derive_store(std::move(trace)) };
}

reader_types::track_info_ptr_t
find_track(const reader_catalog_t& catalog, std::string_view name)
{
    for(const auto& track : catalog.tracks)
    {
        if(track->name == name) return track;
    }
    return nullptr;
}

reader_types::process_info_ptr_t
process_of_pid(const reader_catalog_t& catalog, std::size_t pid)
{
    for(const auto& process : catalog.processes)
    {
        if(process->pid == pid) return process;
    }
    return nullptr;
}

reader_types::agent_info_ptr_t
agent_of_id(const reader_catalog_t& catalog, std::size_t id)
{
    const auto it = catalog.agents_by_id.find(id);
    return it == catalog.agents_by_id.end() ? nullptr : it->second;
}

class KinetoCatalog : public KinetoFixture
{};

// ---------------------------------------------------------------------------------------
// The fixtures. Every value is derived by hand from the JSON text of the fixture.
// ---------------------------------------------------------------------------------------

constexpr const char* k_mem_gpu_args =
    R"({"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000})";
constexpr const char* k_mem_cpu_args =
    R"({"Total Reserved":8192,"Total Allocated":64,"Bytes":64,"Device Id":0,"Device Type":0,"Addr":2000})";
constexpr const char* k_mem_no_device_id_args =
    R"({"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Type":1,"Addr":1000})";

memory_sample_t
sample(std::int64_t device_type, std::int64_t device_id, std::uint64_t address)
{
    return { .device_type = device_type,
             .device_id   = device_id,
             .bytes       = device_type == 0 ? 64 : 4096,
             .address     = address,
             .allocated   = device_type == 0 ? 64 : 4096,
             .reserved    = 8192 };
}

// F-MEM: one host op and a memory event on GPU 0.
fixture_t
f_mem_gpu()
{
    fx_t f;
    f.device(0, "G0");
    f.ev(cpu("op", 10, 11, 1, 200));
    f.memory(us(120), k_mem_gpu_args, sample(1, 0, 1000));
    return f.finish();
}

// F-MEM with a second memory event on the CPU.
fixture_t
f_mem_gpu_and_cpu()
{
    fx_t f;
    f.device(0, "G0");
    f.ev(cpu("op", 10, 11, 1, 200));
    f.memory(us(120), k_mem_gpu_args, sample(1, 0, 1000));
    f.memory(us(140), k_mem_cpu_args, sample(0, 0, 2000));
    return f.finish();
}

// A memory event on the CPU and no device at all.
fixture_t
f_mem_cpu_only()
{
    fx_t f;
    f.ev(cpu("op", 10, 11, 1, 200));
    f.memory(us(140), k_mem_cpu_args, sample(0, 0, 2000));
    return f.finish();
}

// A memory event on a GPU that does not say which one.
fixture_t
f_mem_no_device_id()
{
    fx_t f;
    f.ev(cpu("op", 10, 11, 1, 200));
    f.memory(us(120), k_mem_no_device_id_args, sample(1, -1, 1000));
    return f.finish();
}

// KC-04: a kernel on a device that deviceProperties does not list.
fixture_t
f_no_properties()
{
    fx_t f;
    f.ev(kernel("k", 3, 7, 10, 5));
    return f.finish();
}

// KC-05: two devices listed, events on the first only.
fixture_t
f_unused_device()
{
    fx_t f;
    f.device(0, "G0");
    f.device(1, "G1");
    f.ev(kernel("k", 0, 7, 10, 5));
    return f.finish();
}

// KC-08 .. KC-10: pid 10 has two events and pid 20 one. @p sort sets a sort index on each
// process, @p info adds a top-level member.
fixture_t
f_two_processes(bool sort, bool info)
{
    fx_t f;
    if(info) f.top(R"("x":1)");
    if(sort)
    {
        f.process_sort(10, 5);
        f.process_sort(20, 7);
    }
    f.ev(cpu("a", 10, 11, 100, 10));
    f.ev(cpu("b", 10, 11, 120, 10));
    f.ev(cpu("c", 20, 21, 100, 10));
    return f.finish();
}

// KC-11: three threads, one with a sort index.
fixture_t
f_thread_sort()
{
    fx_t f;
    f.thread_sort(10, 11, 6);
    f.ev(cpu("a", 10, 11, 100, 10));
    f.ev(cpu("b", 10, 12, 100, 10));
    f.ev(cpu("c", 10, 13, 100, 10));
    return f.finish();
}

// KC-12: pids in the order 30, 10, 20, two threads on pid 10.
fixture_t
f_pid_order()
{
    fx_t f;
    f.ev(cpu("a", 30, 31, 100, 10));
    f.ev(cpu("b", 10, 11, 100, 10));
    f.ev(cpu("c", 10, 12, 100, 10));
    f.ev(cpu("d", 20, 21, 100, 10));
    return f.finish();
}

// KC-13 (the file of KS-10): the launch is on pid 10, the busiest process is pid 20.
fixture_t
f_launcher()
{
    fx_t f;
    f.ev(launch(10, 11, 100, 10, 7));
    f.ev(cpu("a", 20, 21, 100, 10));
    f.ev(cpu("b", 20, 21, 120, 10));
    f.ev(cpu("c", 20, 21, 140, 10));
    f.ev(kernel("k", 0, 7, 200, 10, 7));
    return f.finish();
}

// KC-14: three categories and four names, in first-appearance order.
fixture_t
f_strings()
{
    fx_t f;
    f.ev(cpu("n1", 10, 11, 100, 10));
    f.ev({ .name   = "n2",
           .cat    = "cuda_runtime",
           .pid    = 10,
           .tid    = 11,
           .ts_ns  = us(120),
           .dur_ns = us(5) });
    f.ev(kernel("n3", 0, 7, 140, 5));
    f.ev(cpu("n4", 10, 11, 160, 5));
    return f.finish();
}

// ---------------------------------------------------------------------------------------
// Rows
// ---------------------------------------------------------------------------------------

// KC-01: F-MIN fills one node, process, thread and track.
TEST_F(KinetoCatalog, MinimalFile)
{
    auto        filled = filled_t{ derive_store(f_min_trace()) };
    const auto& c      = filled.catalog;

    EXPECT_EQ(filled.first_name_id, 2U) << "categories + 1";
    EXPECT_EQ(c.strings_by_id.size(), 2U);
    EXPECT_EQ(c.strings_by_id.at(1), "cpu_op");
    EXPECT_EQ(c.strings_by_id.at(2), "aten::add");
    EXPECT_TRUE(filled.store.cats.empty());
    EXPECT_TRUE(filled.store.names.empty());

    ASSERT_EQ(c.nodes.size(), 1U);
    EXPECT_TRUE(c.nodes[0]->hostname.empty());

    ASSERT_EQ(c.processes.size(), 1U);
    EXPECT_EQ(c.processes[0]->id, 1U);
    EXPECT_EQ(c.processes[0]->pid, 10U);
    EXPECT_TRUE(c.processes[0]->command.empty());
    EXPECT_TRUE(c.processes[0]->extdata.empty());

    ASSERT_EQ(c.threads.size(), 1U);
    EXPECT_EQ(c.threads[0]->thread_id, 11U);
    EXPECT_EQ(c.threads[0]->parent_process_id, std::optional<std::size_t>{ 10 });
    EXPECT_TRUE(c.threads[0]->name.empty());

    ASSERT_EQ(c.tracks.size(), 1U);
    EXPECT_EQ(c.tracks[0]->event_count, 1U);
    EXPECT_EQ(c.tracks[0]->start_ts, 100'000U);
    EXPECT_EQ(c.tracks[0]->end_ts, 105'000U);

    EXPECT_TRUE(c.agents.empty());
    EXPECT_TRUE(c.streams.empty());
    EXPECT_TRUE(c.stream_hardware_links.empty());
}

// KC-02: F-GPU adds an agent, a stream and its link.
TEST_F(KinetoCatalog, GpuFile)
{
    auto trace         = f_gpu_trace();
    trace.host_name    = "node1";
    auto        filled = fill(std::move(trace));
    const auto& c      = filled.catalog;

    ASSERT_EQ(c.nodes.size(), 1U);
    EXPECT_EQ(c.nodes[0]->hostname, "node1");

    ASSERT_EQ(c.processes.size(), 1U);
    EXPECT_EQ(c.processes[0]->command, "python3");
    ASSERT_EQ(c.threads.size(), 1U);
    EXPECT_EQ(c.threads[0]->name, "main");

    ASSERT_EQ(c.agents.size(), 1U);
    const auto& agent = *c.agents[0];
    EXPECT_EQ(agent.id, 1U);
    EXPECT_EQ(agent.agent_type, "GPU");
    EXPECT_EQ(agent.name, "GPU 0");
    EXPECT_EQ(agent.product_name, "Fake GPU");
    EXPECT_EQ(agent.user_name, "Fake GPU");
    EXPECT_EQ(agent.extdata, R"({"id":0,"name":"Fake GPU","totalGlobalMem":1})");

    ASSERT_EQ(c.streams.size(), 1U);
    EXPECT_EQ(c.streams[0]->stream_id, 7U);
    EXPECT_TRUE(c.streams[0]->name.empty());

    ASSERT_EQ(c.stream_hardware_links.size(), 1U);
    const auto& link = c.stream_hardware_links[0];
    EXPECT_EQ(link.agent_id, std::optional<std::size_t>{ 1 });
    EXPECT_EQ(link.stream_id, 7U);
    EXPECT_EQ(link.pid, c.processes[0]->id);

    ASSERT_EQ(c.tracks.size(), 2U);
    const auto stream = find_track(c, "GPU 0 / Stream 7");
    ASSERT_NE(stream, nullptr);
    EXPECT_EQ(stream->category, reader_types::track_kind_t::stream);
    EXPECT_EQ(stream->agent_id, 1U);
    EXPECT_EQ(stream->db_pid, c.processes[0]->id);
    EXPECT_EQ(stream->thread_info, nullptr);

    const auto thread = find_track(c, "main");
    ASSERT_NE(thread, nullptr);
    EXPECT_EQ(thread->category, reader_types::track_kind_t::thread);
    EXPECT_NE(thread->thread_info, nullptr);
}

// KC-03: a thread_name whose pid and tid are the device and the stream names the stream.
TEST_F(KinetoCatalog, StreamNameFromThreadName)
{
    auto trace                   = f_gpu_trace();
    trace.thread_names[{ 0, 7 }] = "compute";
    auto filled                  = fill(std::move(trace));

    ASSERT_EQ(filled.catalog.streams.size(), 1U);
    EXPECT_EQ(filled.catalog.streams[0]->name, "compute");
}

// KC-04: a device that deviceProperties does not list is an agent with no product.
TEST_F(KinetoCatalog, AgentWithoutDeviceProperties)
{
    auto filled = fill(f_no_properties());

    ASSERT_EQ(filled.catalog.agents.size(), 1U);
    const auto& agent = *filled.catalog.agents[0];
    EXPECT_EQ(agent.id, 4U);
    EXPECT_EQ(agent.name, "GPU 3");
    EXPECT_EQ(agent.type_index, 3U);
    EXPECT_TRUE(agent.product_name.empty());
    EXPECT_EQ(agent.extdata, "{}");
}

// KC-05: every deviceProperties entry is an agent, used or not.
TEST_F(KinetoCatalog, UnusedDeviceIsAnAgent)
{
    auto filled = fill(f_unused_device());

    ASSERT_EQ(filled.catalog.agents.size(), 2U);
    EXPECT_EQ(filled.catalog.agents[0]->id, 1U);
    EXPECT_EQ(filled.catalog.agents[0]->name, "GPU 0");
    EXPECT_EQ(filled.catalog.agents[1]->id, 2U);
    EXPECT_EQ(filled.catalog.agents[1]->name, "GPU 1");
}

// KC-06: a GPU memory device is an agent; CPU memory gets a CPU agent after the others.
TEST_F(KinetoCatalog, MemoryAgents)
{
    {
        SCOPED_TRACE("GPU memory only");
        auto filled = fill(f_mem_gpu());
        ASSERT_EQ(filled.catalog.agents.size(), 1U);
        EXPECT_EQ(filled.catalog.agents[0]->name, "GPU 0");
        EXPECT_EQ(filled.catalog.agents[0]->id, 1U);
        EXPECT_EQ(filled.store.cpu_agent_id, 0U);
    }
    {
        SCOPED_TRACE("GPU and CPU memory");
        auto filled = fill(f_mem_gpu_and_cpu());
        ASSERT_EQ(filled.catalog.agents.size(), 2U);
        EXPECT_EQ(filled.catalog.agents[0]->name, "GPU 0");
        const auto& cpu_agent = *filled.catalog.agents[1];
        EXPECT_EQ(cpu_agent.name, "CPU 0");
        EXPECT_EQ(cpu_agent.agent_type, "CPU");
        EXPECT_EQ(cpu_agent.type_index, 0U);
        EXPECT_EQ(cpu_agent.id, 2U) << "the highest id plus one";
        EXPECT_EQ(filled.store.cpu_agent_id, 2U);
    }
    {
        SCOPED_TRACE("CPU memory and no other agent");
        auto filled = fill(f_mem_cpu_only());
        ASSERT_EQ(filled.catalog.agents.size(), 1U);
        EXPECT_EQ(filled.catalog.agents[0]->agent_type, "CPU");
        EXPECT_EQ(filled.catalog.agents[0]->id, 1U);
        EXPECT_EQ(filled.store.cpu_agent_id, 1U);
    }
}

// KC-07: a GPU memory event with no device id adds no agent.
TEST_F(KinetoCatalog, MemoryDeviceIdNegative)
{
    auto filled = fill(f_mem_no_device_id());

    EXPECT_TRUE(filled.catalog.agents.empty());
    EXPECT_EQ(filled.store.cpu_agent_id, 0U);
}

// KC-08: the sort index, and the trace-wide members on the busiest process only.
TEST_F(KinetoCatalog, ProcessExtdata)
{
    auto filled = fill(f_two_processes(true, true));

    ASSERT_NE(process_of_pid(filled.catalog, 10), nullptr);
    ASSERT_NE(process_of_pid(filled.catalog, 20), nullptr);
    EXPECT_EQ(process_of_pid(filled.catalog, 10)->extdata, R"({"sort_index":5,"x":1})");
    EXPECT_EQ(process_of_pid(filled.catalog, 20)->extdata, R"({"sort_index":7})");
}

// KC-09: with nothing to say the extdata is empty.
TEST_F(KinetoCatalog, ProcessExtdataEmpty)
{
    auto filled = fill(f_two_processes(false, false));

    EXPECT_TRUE(process_of_pid(filled.catalog, 10)->extdata.empty());
    EXPECT_TRUE(process_of_pid(filled.catalog, 20)->extdata.empty());
}

// KC-10: the busiest process has the trace-wide members even without a sort index.
TEST_F(KinetoCatalog, ProcessExtdataTraceInfoOnly)
{
    auto filled = fill(f_two_processes(false, true));

    EXPECT_EQ(process_of_pid(filled.catalog, 10)->extdata, R"({"x":1})");
    EXPECT_TRUE(process_of_pid(filled.catalog, 20)->extdata.empty());
}

// KC-11: a thread's sort index is its extdata.
TEST_F(KinetoCatalog, ThreadSortIndex)
{
    auto filled = fill(f_thread_sort());

    ASSERT_EQ(filled.catalog.threads.size(), 3U);
    for(const auto& thread : filled.catalog.threads)
    {
        SCOPED_TRACE(thread->thread_id);
        EXPECT_EQ(thread->extdata,
                  thread->thread_id == 11 ? std::string{ R"({"sort_index":6})" }
                                          : std::string{});
    }
}

// KC-12: process ids follow ascending pid, and threads of a pid share one process.
TEST_F(KinetoCatalog, ProcessOrder)
{
    auto        filled = fill(f_pid_order());
    const auto& c      = filled.catalog;

    ASSERT_EQ(c.processes.size(), 3U);
    EXPECT_EQ(process_of_pid(c, 10)->id, 1U);
    EXPECT_EQ(process_of_pid(c, 20)->id, 2U);
    EXPECT_EQ(process_of_pid(c, 30)->id, 3U);

    std::vector<reader_types::thread_info_ptr_t> on_pid_10;
    for(const auto& thread : c.threads)
    {
        if(thread->parent_process_id == std::optional<std::size_t>{ 10 })
        {
            on_pid_10.push_back(thread);
        }
    }
    ASSERT_EQ(on_pid_10.size(), 2U);
    EXPECT_EQ(on_pid_10[0]->process_info, on_pid_10[1]->process_info);
    EXPECT_EQ(on_pid_10[0]->process_info, process_of_pid(c, 10));
}

// KC-13: the stream track is on the process that launched its kernel.
TEST_F(KinetoCatalog, StreamTrackProcess)
{
    auto filled = fill(f_launcher());

    const auto stream = find_track(filled.catalog, "GPU 0 / Stream 7");
    ASSERT_NE(stream, nullptr);
    ASSERT_NE(stream->process_info, nullptr);
    EXPECT_EQ(stream->process_info->pid, 10U);
}

// KC-14: names take the ids after the categories.
TEST_F(KinetoCatalog, StringIds)
{
    auto        filled  = fill(f_strings());
    const auto& strings = filled.catalog.strings_by_id;

    EXPECT_EQ(filled.first_name_id, 4U);
    ASSERT_EQ(strings.size(), 7U);
    const std::vector<std::string> expected = { "cpu_op", "cuda_runtime", "kernel", "n1",
                                                "n2",     "n3",           "n4" };
    for(std::size_t i = 0; i < expected.size(); ++i)
    {
        EXPECT_EQ(strings.at(i + 1), expected[i]) << "id " << i + 1;
    }
}

// KC-15: the real g1 trace.
TEST_F(KinetoCatalog, RealG1)
{
    auto        store   = load_store(data_path("g1_linear_relu.json.gz").string());
    const auto  strings = store.cats.size() + store.names.size();
    filled_t    filled{ std::move(store) };
    const auto& c = filled.catalog;

    ASSERT_EQ(c.agents.size(), 2U);
    EXPECT_EQ(c.agents[0]->id, 1U);
    EXPECT_EQ(c.agents[0]->name, "GPU 0");
    EXPECT_EQ(c.agents[0]->product_name, "AMD Radeon PRO W7900 Dual Slot ");
    EXPECT_EQ(c.agents[1]->id, 3U);
    EXPECT_EQ(c.agents[1]->name, "GPU 2");
    EXPECT_EQ(c.processes.size(), 2U);
    EXPECT_EQ(c.threads.size(), 3U);
    EXPECT_EQ(c.streams.size(), 1U);
    EXPECT_EQ(c.stream_hardware_links.size(), 1U);
    EXPECT_EQ(c.tracks.size(), 4U);
    EXPECT_EQ(c.strings_by_id.size(), strings);
}

// ---------------------------------------------------------------------------------------
// Binding: load_kineto reads the JSON text of each fixture into the assembled trace.
// ---------------------------------------------------------------------------------------

class KinetoCatalogFixtureBinding : public KinetoFixture
{
protected:
    void expect_binds(const fixture_t& f)
    {
        const auto path =
            write_text(per_test_dir_path(), "fixture.json", f.json).string();
        pytorch::loaded_trace_t loaded;
        ASSERT_NO_THROW(loaded = pytorch::load_kineto(path,
                                                      {},
                                                      pytorch::production_file_system(),
                                                      pytorch::production_gzip_codec()))
            << f.json;
        EXPECT_TRUE(traces_equal(f.trace, loaded)) << f.json;
    }
};

#define KINETO_CATALOG_BIND_CASE(case_name, ...)                                         \
    TEST_F(KinetoCatalogFixtureBinding, case_name) { expect_binds(__VA_ARGS__); }

KINETO_CATALOG_BIND_CASE(MemGpu, f_mem_gpu())
KINETO_CATALOG_BIND_CASE(MemGpuAndCpu, f_mem_gpu_and_cpu())
KINETO_CATALOG_BIND_CASE(MemCpuOnly, f_mem_cpu_only())
KINETO_CATALOG_BIND_CASE(MemNoDeviceId, f_mem_no_device_id())
KINETO_CATALOG_BIND_CASE(NoProperties, f_no_properties())
KINETO_CATALOG_BIND_CASE(UnusedDevice, f_unused_device())
KINETO_CATALOG_BIND_CASE(TwoProcessesSortAndInfo, f_two_processes(true, true))
KINETO_CATALOG_BIND_CASE(TwoProcessesPlain, f_two_processes(false, false))
KINETO_CATALOG_BIND_CASE(TwoProcessesInfoOnly, f_two_processes(false, true))
KINETO_CATALOG_BIND_CASE(ThreadSort, f_thread_sort())
KINETO_CATALOG_BIND_CASE(PidOrder, f_pid_order())
KINETO_CATALOG_BIND_CASE(Launcher, f_launcher())
KINETO_CATALOG_BIND_CASE(Strings, f_strings())

#undef KINETO_CATALOG_BIND_CASE

}  // namespace
}  // namespace profiler_hub::test
