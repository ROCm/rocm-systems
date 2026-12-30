// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// KX rows (S10): Kineto contexts through the C API, as a user program calls it.

#include "kineto_fixture.hpp"

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

#    include "trace_fixtures.hpp"

#    include "profiler-hub/c/profiler_hub.h"
#    include "profiler-hub/c/profiler_hub_trim.h"

#    include <gtest/gtest.h>
#    include <nlohmann/json.hpp>

#    include <algorithm>
#    include <cmath>
#    include <cstdint>
#    include <filesystem>
#    include <map>
#    include <mutex>
#    include <string>
#    include <utility>
#    include <vector>

namespace
{

namespace fs = std::filesystem;
using namespace profiler_hub::test;

// F-MIN: the smallest loadable Kineto file (plan 3.1).
constexpr const char* f_min =
    R"JSON({"schemaVersion":1,"traceEvents":[{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":5.0}]})JSON";

// F-GPU+ (plan 3.3): one launch, one kernel, with the extra region args.
constexpr const char* f_gpu =
    R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1,"bytes":4}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128}}]})JSON";

// F-MEM: the first two instants of F-MEM-4 and one cpu_op (plan 3.1).
constexpr const char* f_mem =
    R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"}],"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":1,"dur":200},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":140.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000}}]})JSON";

// F-MEM-4 (plan 3.3): F-MEM plus a zero-byte instant and an instant with no agent.
constexpr const char* f_mem_4 =
    R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"}],"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":1,"dur":200},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":140.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":150.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":0,"Device Id":0,"Device Type":1,"Addr":1}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":160.0,"s":"t","args":{"Total Reserved":100,"Total Allocated":50,"Bytes":8,"Device Id":-1,"Device Type":1,"Addr":2}}]})JSON";

void
make_rocpd_v3(const fs::path& path)
{
    fs::remove(path);
    auto writer = make_trace_writer(path.string());
    register_thread_track(*writer);
    insert_region(*writer, "region-a", 1000, 2000);
    writer->flush_in_memory_data_to_disk();
}

// What the future callbacks saw. They run on a worker thread.
struct future_log_t
{
    std::mutex               mutex;
    std::vector<double>      values;
    std::vector<std::string> texts;
    int                      finished_calls = 0;
    ph_future_status_t       status         = PH_FUTURE_ERROR;
    ph_result_t              result         = PH_RESULT_INTERNAL_ERROR;

    void reset()
    {
        const std::scoped_lock lock{ mutex };
        values.clear();
        texts.clear();
        finished_calls = 0;
        status         = PH_FUTURE_ERROR;
        result         = PH_RESULT_INTERNAL_ERROR;
    }
};

future_log_t g_log;

void
on_progress(ph_future_t, double value, ph_progress_description_t description)
{
    const std::scoped_lock lock{ g_log.mutex };
    g_log.values.push_back(value);
    g_log.texts.emplace_back(description == nullptr ? "<null>" : description);
}

void
on_finished(ph_future_t, ph_future_status_t status, ph_result_t result)
{
    const std::scoped_lock lock{ g_log.mutex };
    ++g_log.finished_calls;
    g_log.status = status;
    g_log.result = result;
}

struct text_log_t
{
    std::map<uint64_t, std::string> seen;
    uint32_t                        calls = 0;
};

void
collect_text(uint64_t id, const char* text, void* user_data)
{
    auto* log = static_cast<text_log_t*>(user_data);
    ++log->calls;
    log->seen[id] = text;
}

class KinetoCtx : public KinetoFixture
{
protected:
    void SetUp() override
    {
        KinetoFixture::SetUp();
        g_log.reset();
    }

    void TearDown() override
    {
        if(m_ctx != nullptr) ph_ctx_free(m_ctx);
        m_ctx = nullptr;
        if(m_future != nullptr) ph_future_free(m_future);
        m_future = nullptr;
        KinetoFixture::TearDown();
    }

    void open_path(const fs::path& path)
    {
        ASSERT_EQ(ph_ctx_create(&m_ctx, path.string().c_str(), nullptr),
                  PH_RESULT_SUCCESS)
            << path;
        ASSERT_NE(m_ctx, nullptr);
    }

    void open_text(const char* text, const char* name = "fixture.json")
    {
        open_path(write_text(per_test_dir(), name, text));
    }

    // Source 0 is F-GPU+ (f_gpu.json), source 1 is F-MEM-4 (f_mem.json).
    void open_two_sources()
    {
        m_gpu_path                = write_text(per_test_dir(), "f_gpu.json", f_gpu);
        m_mem_path                = write_text(per_test_dir(), "f_mem.json", f_mem_4);
        const std::string gpu     = m_gpu_path.string();
        const std::string mem     = m_mem_path.string();
        const char* const paths[] = { gpu.c_str(), mem.c_str() };
        ASSERT_EQ(ph_ctx_create_files(&m_ctx, paths, 2, nullptr), PH_RESULT_SUCCESS);
        ASSERT_NE(m_ctx, nullptr);
    }

    void make_future()
    {
        ASSERT_EQ(ph_future_create(on_progress, on_finished, &m_future),
                  PH_RESULT_SUCCESS);
    }

    ph_ctx_t    m_ctx{ nullptr };
    ph_future_t m_future{ nullptr };
    fs::path    m_gpu_path;
    fs::path    m_mem_path;
};

std::string
str(const char* text)
{
    return text == nullptr ? std::string{ "<null>" } : std::string{ text };
}

// KX-01
TEST_F(KinetoCtx, CreateMinimal)
{
    open_text(f_min);
    ph_track_list_t tracks{};
    ph_node_t       node{};
    uint32_t        sources = 0;
    ASSERT_EQ(ph_get_track_list(m_ctx, &tracks, nullptr), PH_RESULT_SUCCESS);
    ASSERT_EQ(ph_get_node(m_ctx, &node, nullptr), PH_RESULT_SUCCESS);
    ASSERT_EQ(ph_get_trace_source_count(m_ctx, &sources), PH_RESULT_SUCCESS);

    ASSERT_EQ(tracks.list_size, 1u);
    EXPECT_EQ(str(tracks.tracks[0].track_name), "Thread 11");
    EXPECT_EQ(tracks.tracks[0].event_count, 1u);
    EXPECT_EQ(node.agents.list_size, 0u);
    EXPECT_EQ(node.process_list.list_size, 1u);
    EXPECT_EQ(node.thread_list.list_size, 1u);
    EXPECT_EQ(node.stream_list.list_size, 0u);
    EXPECT_EQ(sources, 1u);
}

// KX-02: the node tables of a GPU trace
TEST_F(KinetoCtx, CreateGpuNode)
{
    open_text(f_gpu);
    ph_node_t node{};
    ASSERT_EQ(ph_get_node(m_ctx, &node, nullptr), PH_RESULT_SUCCESS);

    EXPECT_EQ(node.track_list.list_size, 2u);

    ASSERT_EQ(node.agents.list_size, 1u);
    const ph_agent_t& agent = node.agents.agents[0];
    EXPECT_EQ(agent.id, 0u);
    EXPECT_EQ(agent.row_id, 1u);
    EXPECT_EQ(str(agent.agent_type), "GPU");
    EXPECT_EQ(str(agent.name), "GPU 0");
    EXPECT_EQ(str(agent.product_name), "Fake GPU");

    ASSERT_EQ(node.process_list.list_size, 1u);
    const ph_process_t& process = node.process_list.processes[0];
    EXPECT_EQ(process.id, 10u);
    EXPECT_EQ(process.row_id, 1u);
    EXPECT_EQ(str(process.command), "python3");

    ASSERT_EQ(node.thread_list.list_size, 1u);
    const ph_thread_t& thread = node.thread_list.threads[0];
    EXPECT_EQ(thread.thread_id, 11u);
    EXPECT_EQ(thread.row_id, 1u);
    EXPECT_EQ(thread.parent_process_id.is_valid, 1u);
    EXPECT_EQ(thread.parent_process_id.value, 10u);
    EXPECT_EQ(str(thread.name), "main");

    ASSERT_EQ(node.stream_list.list_size, 1u);
    EXPECT_EQ(node.stream_list.streams[0].nid, 0u);
    EXPECT_EQ(node.queue_list.list_size, 0u);
    EXPECT_EQ(node.pmc_info_list.list_size, 0u);

    ASSERT_EQ(node.stream_hardware_links.list_size, 1u);
    const ph_stream_hardware_link_t& link = node.stream_hardware_links.links[0];
    EXPECT_EQ(link.category, PH_TRACK_CATEGORY_KERNEL_DISPATCH_AGENT_QUEUE);
    EXPECT_EQ(link.nid, 0u);
    EXPECT_EQ(link.pid, 1u);
    EXPECT_EQ(link.stream_id, 7u);
    EXPECT_EQ(link.agent_id.is_valid, 1u);
    EXPECT_EQ(link.queue_id.is_valid, 0u);
    EXPECT_EQ(link.stream_track_id.is_valid, 1u);
    EXPECT_EQ(link.hardware_track_id.is_valid, 0u);
}

TEST_F(KinetoCtx, CreateMemoryNode)
{
    open_text(f_mem);
    ph_node_t node{};
    ASSERT_EQ(ph_get_node(m_ctx, &node, nullptr), PH_RESULT_SUCCESS);

    EXPECT_EQ(node.track_list.list_size, 3u);
    EXPECT_EQ(node.agents.list_size, 1u);
    EXPECT_EQ(node.stream_list.list_size, 0u);
    EXPECT_EQ(node.stream_hardware_links.list_size, 0u);
    ASSERT_EQ(node.pmc_info_list.list_size, 2u);
    std::map<uint64_t, ph_pmc_info_t> by_id;
    for(uint32_t i = 0; i < node.pmc_info_list.list_size; ++i)
    {
        by_id[node.pmc_info_list.pmc_infos[i].id] = node.pmc_info_list.pmc_infos[i];
    }
    ASSERT_EQ(by_id.count(1), 1u);
    ASSERT_EQ(by_id.count(2), 1u);
    EXPECT_EQ(str(by_id[1].name), "ALLOCATED MEMORY");
    EXPECT_EQ(str(by_id[1].units), "bytes");
    EXPECT_EQ(str(by_id[2].name), "RESERVED MEMORY");
    EXPECT_EQ(str(by_id[2].units), "bytes");
}

// KX-03
TEST_F(KinetoCtx, SchemaAndLibraryVersion)
{
    open_text(f_gpu);
    ph_schema_version_t  schema{};
    ph_library_version_t library{};
    EXPECT_EQ(ph_get_schema_version(m_ctx, &schema), PH_RESULT_SUCCESS);
    EXPECT_EQ(schema.major, 1u);
    EXPECT_EQ(schema.minor, 0u);
    EXPECT_EQ(schema.patch, 0u);
    EXPECT_EQ(ph_get_library_version(m_ctx, &library), PH_RESULT_SUCCESS);
}

// KX-04: each unusable path has its own code
TEST_F(KinetoCtx, CreateErrorCodes)
{
    const fs::path dir = per_test_dir();
    struct case_t
    {
        const char* what;
        fs::path    path;
        ph_result_t expected;
    };
    const std::vector<case_t> cases = {
        { "nonexistent path", dir / "does_not_exist.json", PH_RESULT_INVALID_FILE },
        { "0-byte file", write_text(dir, "empty.json", ""), PH_RESULT_UNSUPPORTED_FILE },
        { "directory", dir, PH_RESULT_UNSUPPORTED_FILE },
        { "text file",
          write_text(dir, "hello.txt", "hello"),
          PH_RESULT_UNSUPPORTED_FILE },
    };
    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.what);
        ph_ctx_t ctx = reinterpret_cast<ph_ctx_t>(0x1);
        EXPECT_EQ(ph_ctx_create(&ctx, c.path.string().c_str(), nullptr), c.expected);
        EXPECT_EQ(ctx, nullptr);
        ph_track_list_t tracks{};
        EXPECT_EQ(ph_get_track_list(ctx, &tracks, nullptr), PH_RESULT_INVALID_CONTEXT);
    }
}

// KX-05: an asynchronous create reports its stages, in order
TEST_F(KinetoCtx, CreateWithFutureProgress)
{
    const fs::path path = write_text(per_test_dir(), "f_gpu.json", f_gpu);
    make_future();
    ASSERT_EQ(ph_ctx_create(&m_ctx, path.string().c_str(), m_future), PH_RESULT_SUCCESS);
    ASSERT_EQ(ph_future_wait(m_future), PH_RESULT_SUCCESS);

    {
        const std::scoped_lock lock{ g_log.mutex };
        EXPECT_EQ(g_log.finished_calls, 1);
        EXPECT_EQ(g_log.status, PH_FUTURE_FINISHED);
        EXPECT_EQ(g_log.result, PH_RESULT_SUCCESS);

        ASSERT_FALSE(g_log.values.empty());
        EXPECT_DOUBLE_EQ(g_log.values.back(), 1.0);
        EXPECT_TRUE(std::is_sorted(g_log.values.begin(), g_log.values.end()))
            << "progress values decreased";

        const std::vector<std::string> expected = {
            "Reading schema version",
            "Building reader catalog",
            "Building track list",
            "Loading tracks (1 of 2 tracks)",
            "Loading tracks (2 of 2 tracks)",
            "Reading node agents",
            "Reading processes",
            "Reading threads",
            "Reading streams",
            "Reading queues",
            "Reading PMC info",
            "Reading stream hardware links",
            "Reading node info",
        };
        EXPECT_EQ(g_log.texts, expected);
    }

    ph_result_t result = PH_RESULT_INTERNAL_ERROR;
    EXPECT_EQ(ph_future_result(m_future, &result), PH_RESULT_SUCCESS);
    EXPECT_EQ(result, PH_RESULT_SUCCESS);

    ph_track_list_t tracks{};
    uint32_t        sources = 0;
    EXPECT_EQ(ph_get_track_list(m_ctx, &tracks, nullptr), PH_RESULT_SUCCESS);
    EXPECT_EQ(tracks.list_size, 2u);
    EXPECT_EQ(ph_get_trace_source_count(m_ctx, &sources), PH_RESULT_SUCCESS);
    EXPECT_EQ(sources, 1u);
}

// KX-06: a path that fails the probe never touches the future
TEST_F(KinetoCtx, NonexistentPathWithFuture)
{
    make_future();
    const std::string path = (per_test_dir() / "nonexistent.json").string();
    EXPECT_EQ(ph_ctx_create(&m_ctx, path.c_str(), m_future), PH_RESULT_INVALID_FILE);
    EXPECT_EQ(m_ctx, nullptr);
    EXPECT_EQ(ph_future_wait(m_future), PH_RESULT_INVALID_ARGUMENT);

    const std::scoped_lock lock{ g_log.mutex };
    EXPECT_EQ(g_log.finished_calls, 0);
    EXPECT_TRUE(g_log.values.empty());
}

// KX-07: a JSON file that is not a Kineto trace is unsupported
TEST_F(KinetoCtx, NonKinetoJson)
{
    const std::string path = data_path("simple_add_et.json.gz").string();
    ph_file_probe_t   probe{};
    EXPECT_EQ(ph_probe_file(path.c_str(), &probe), PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(ph_ctx_create(&m_ctx, path.c_str(), nullptr), PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(m_ctx, nullptr);
}

// KX-08: ph_probe_file fills schema and version for each Kineto form
TEST_F(KinetoCtx, ProbeThroughCApi)
{
    struct case_t
    {
        const char*       what;
        fs::path          path;
        ph_result_t       rc;
        ph_trace_schema_t schema;
        uint32_t          major;
    };
    const fs::path f_min_path       = write_text(per_test_dir(), "f_min.json", f_min);
    const std::vector<case_t> cases = {
        { "F-MIN", f_min_path, PH_RESULT_SUCCESS, PH_TRACE_SCHEMA_PYTORCH_KINETO, 1 },
        { "g1",
          data_path("g1_linear_relu.json.gz"),
          PH_RESULT_SUCCESS,
          PH_TRACE_SCHEMA_PYTORCH_KINETO,
          1 },
        { "backward_thread (no schemaVersion)",
          data_path("backward_thread.json"),
          PH_RESULT_UNSUPPORTED_FILE,
          PH_TRACE_SCHEMA_UNKNOWN,
          0 },
        { "simple_add_et",
          data_path("simple_add_et.json.gz"),
          PH_RESULT_UNSUPPORTED_FILE,
          PH_TRACE_SCHEMA_UNKNOWN,
          0 },
    };
    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.what);
        ph_file_probe_t probe{};
        EXPECT_EQ(ph_probe_file(c.path.string().c_str(), &probe), c.rc);
        if(c.rc != PH_RESULT_SUCCESS) continue;
        EXPECT_EQ(probe.trace_schema, c.schema);
        EXPECT_EQ(probe.schema_version.major, c.major);
        EXPECT_EQ(probe.schema_version.minor, 0u);
        EXPECT_EQ(probe.schema_version.patch, 0u);
    }
}

// KX-09: a truncated gzip passes the probe (it sees only a prefix, KP-22) but cannot
// be loaded
TEST_F(KinetoCtx, TruncatedGzipFailsLoadNotProbe)
{
    const fs::path    whole = write_gz(per_test_dir(), "m_whole.json.gz", f_min);
    const std::string bytes = read_binary(whole);
    ASSERT_GT(bytes.size(), 8u);
    const fs::path truncated =
        write_text(per_test_dir(),
                   "m_trunc.json.gz",
                   std::string_view{ bytes }.substr(0, bytes.size() - 8));
    const std::string path = truncated.string();

    ph_file_probe_t probe{};
    EXPECT_EQ(ph_probe_file(path.c_str(), &probe), PH_RESULT_SUCCESS);

    ph_ctx_t sync_ctx = nullptr;
    EXPECT_EQ(ph_ctx_create(&sync_ctx, path.c_str(), nullptr),
              PH_RESULT_CONTEXT_ALLOCATION_FAILED);
    EXPECT_EQ(sync_ctx, nullptr);

    make_future();
    ASSERT_EQ(ph_ctx_create(&m_ctx, path.c_str(), m_future), PH_RESULT_SUCCESS);
    ASSERT_EQ(ph_future_wait(m_future), PH_RESULT_SUCCESS);
    {
        const std::scoped_lock lock{ g_log.mutex };
        EXPECT_EQ(g_log.finished_calls, 1);
        EXPECT_EQ(g_log.status, PH_FUTURE_ERROR);
        EXPECT_EQ(g_log.result, PH_RESULT_CONTEXT_ALLOCATION_FAILED);
        ASSERT_FALSE(g_log.values.empty());
        EXPECT_NEAR(g_log.values.back(), 0.025, 1e-9);
        const std::vector<std::string> expected = { "Reading schema version",
                                                    "Building reader catalog" };
        EXPECT_EQ(g_log.texts, expected);
    }
    ph_result_t result = PH_RESULT_SUCCESS;
    EXPECT_EQ(ph_future_result(m_future, &result), PH_RESULT_SUCCESS);
    EXPECT_EQ(result, PH_RESULT_CONTEXT_ALLOCATION_FAILED);

    ph_track_list_t tracks{};
    uint32_t        sources = 0;
    EXPECT_EQ(ph_get_track_list(m_ctx, &tracks, nullptr), PH_RESULT_INVALID_CONTEXT);
    EXPECT_EQ(ph_get_trace_source_count(m_ctx, &sources), PH_RESULT_INVALID_CONTEXT);
}

// KX-10: two files make two sources with continuous track ids
TEST_F(KinetoCtx, MultiSourceCreate)
{
    open_two_sources();
    uint32_t sources = 0;
    ASSERT_EQ(ph_get_trace_source_count(m_ctx, &sources), PH_RESULT_SUCCESS);
    ASSERT_EQ(sources, 2u);

    ph_trace_source_t source{};
    ASSERT_EQ(ph_get_trace_source(m_ctx, 0, &source), PH_RESULT_SUCCESS);
    EXPECT_EQ(str(source.path), m_gpu_path.string());
    EXPECT_EQ(str(source.guid), "");
    ASSERT_EQ(ph_get_trace_source(m_ctx, 1, &source), PH_RESULT_SUCCESS);
    EXPECT_EQ(str(source.path), m_mem_path.string());
    EXPECT_EQ(str(source.guid), "");

    ph_track_list_t tracks{};
    ASSERT_EQ(ph_get_track_list(m_ctx, &tracks, nullptr), PH_RESULT_SUCCESS);
    ASSERT_EQ(tracks.list_size, 5u);
    for(uint32_t i = 0; i < tracks.list_size; ++i)
    {
        EXPECT_EQ(tracks.tracks[i].id, i);
    }

    const ph_track_t* t = tracks.tracks;
    EXPECT_EQ(str(t[0].track_name), "main");
    EXPECT_EQ(t[0].source_index, 0u);
    EXPECT_EQ(t[0].event_count, 2u);
    EXPECT_EQ(t[0].start_ts, 100000u);
    EXPECT_EQ(t[0].end_ts, 150000u);

    EXPECT_EQ(str(t[1].track_name), "GPU 0 / Stream 7");
    EXPECT_EQ(t[1].source_index, 0u);
    EXPECT_EQ(t[1].category, PH_TRACK_CATEGORY_STREAM);
    EXPECT_EQ(t[1].agent_id, 1u);
    EXPECT_EQ(t[1].start_ts, 130000u);
    EXPECT_EQ(t[1].end_ts, 150000u);

    EXPECT_EQ(str(t[2].track_name), "Thread 11");
    EXPECT_EQ(t[2].source_index, 1u);
    EXPECT_EQ(t[2].event_count, 5u);
    EXPECT_EQ(t[2].start_ts, 1000u);
    EXPECT_EQ(t[2].end_ts, 201000u);

    EXPECT_EQ(str(t[3].track_name), "ALLOCATED MEMORY");
    EXPECT_EQ(str(t[4].track_name), "RESERVED MEMORY");
    for(int i = 3; i <= 4; ++i)
    {
        EXPECT_EQ(t[i].source_index, 1u) << i;
        EXPECT_EQ(t[i].category, PH_TRACK_CATEGORY_PMC_MEMORY) << i;
        EXPECT_EQ(t[i].agent_id, 1u) << i;
        EXPECT_EQ(t[i].event_count, 3u) << i;
        EXPECT_EQ(t[i].start_ts, 120000u) << i;
        EXPECT_EQ(t[i].end_ts, 150000u) << i;
    }
}

// KX-11: a source index equal to the count is an invalid argument
TEST_F(KinetoCtx, SourceIndexOutOfRange)
{
    open_two_sources();
    ph_trace_source_t source{};
    ph_node_t         node{};
    EXPECT_EQ(ph_get_trace_source(m_ctx, 2, &source), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_get_source_node(m_ctx, 2, &node, nullptr), PH_RESULT_INVALID_ARGUMENT);
}

// KX-12: per-source node tables
TEST_F(KinetoCtx, SourceNodes)
{
    open_two_sources();
    ph_node_t zero{};
    ph_node_t one{};
    ASSERT_EQ(ph_get_source_node(m_ctx, 0, &zero, nullptr), PH_RESULT_SUCCESS);
    ASSERT_EQ(ph_get_source_node(m_ctx, 1, &one, nullptr), PH_RESULT_SUCCESS);

    EXPECT_EQ(zero.track_list.list_size, 2u);
    EXPECT_EQ(zero.agents.list_size, 1u);
    EXPECT_EQ(zero.process_list.list_size, 1u);
    EXPECT_EQ(zero.thread_list.list_size, 1u);
    EXPECT_EQ(zero.stream_list.list_size, 1u);

    EXPECT_EQ(one.track_list.list_size, 3u);
    EXPECT_EQ(one.agents.list_size, 1u);
    EXPECT_EQ(one.process_list.list_size, 1u);
    EXPECT_EQ(one.thread_list.list_size, 1u);
    EXPECT_EQ(one.stream_list.list_size, 0u);
}

// KX-13: O-18, ph_get_node is source 0's node
TEST_F(KinetoCtx, NodeIsSourceZero)
{
    open_two_sources();
    ph_node_t node{};
    ph_node_t zero{};
    ASSERT_EQ(ph_get_node(m_ctx, &node, nullptr), PH_RESULT_SUCCESS);
    ASSERT_EQ(ph_get_source_node(m_ctx, 0, &zero, nullptr), PH_RESULT_SUCCESS);

    EXPECT_EQ(node.track_list.list_size, 2u);
    EXPECT_EQ(node.track_list.list_size, zero.track_list.list_size);
    ASSERT_EQ(node.agents.list_size, 1u);
    EXPECT_EQ(node.agents.agents[0].id, 0u);
    EXPECT_EQ(node.agents.agents[0].row_id, 1u);
    EXPECT_EQ(str(node.agents.agents[0].agent_type), "GPU");
    EXPECT_EQ(str(node.agents.agents[0].name), "GPU 0");
    EXPECT_EQ(str(node.agents.agents[0].product_name), "Fake GPU");
    ASSERT_EQ(node.process_list.list_size, 1u);
    EXPECT_EQ(node.process_list.processes[0].id, 10u);
    EXPECT_EQ(node.process_list.processes[0].row_id, 1u);
    EXPECT_EQ(str(node.process_list.processes[0].command), "python3");
    ASSERT_EQ(node.thread_list.list_size, 1u);
    EXPECT_EQ(node.thread_list.threads[0].thread_id, 11u);
    EXPECT_EQ(node.thread_list.threads[0].row_id, 1u);
    EXPECT_EQ(node.thread_list.threads[0].parent_process_id.value, 10u);
    EXPECT_EQ(str(node.thread_list.threads[0].name), "main");
}

// KX-14: O-18, text lookup and visit address source 0
TEST_F(KinetoCtx, TextTableSourceZero)
{
    open_text(f_gpu);
    text_log_t log;
    ASSERT_EQ(ph_visit_text(m_ctx, PH_TEXT_KIND_STRING, collect_text, &log),
              PH_RESULT_SUCCESS);
    const std::map<uint64_t, std::string> expected = {
        { 1, "cpu_op" },    { 2, "cuda_runtime" },     { 3, "kernel" },
        { 4, "aten::add" }, { 5, "cudaLaunchKernel" }, { 6, "vec_add" },
    };
    EXPECT_EQ(log.seen, expected);
    EXPECT_EQ(log.calls, expected.size()) << "an id was visited twice";

    for(const auto& [id, text] : expected)
    {
        const char* found = nullptr;
        EXPECT_EQ(ph_lookup_text(m_ctx, id, PH_TEXT_KIND_STRING, &found),
                  PH_RESULT_SUCCESS)
            << id;
        EXPECT_EQ(str(found), text) << id;
    }
    for(uint64_t id : { uint64_t{ 0 }, uint64_t{ 7 } })
    {
        const char* found = nullptr;
        EXPECT_EQ(ph_lookup_text(m_ctx, id, PH_TEXT_KIND_STRING, &found),
                  PH_RESULT_INVALID_ARGUMENT)
            << id;
    }
}

// KX-15: ph_visit_source_text reaches the other source
TEST_F(KinetoCtx, TextTablePerSource)
{
    open_two_sources();
    text_log_t log;
    ASSERT_EQ(ph_visit_source_text(m_ctx, 1, PH_TEXT_KIND_STRING, collect_text, &log),
              PH_RESULT_SUCCESS);
    const std::map<uint64_t, std::string> expected = {
        { 1, "cpu_op" }, { 2, "cpu_instant_event" }, { 3, "op" }, { 4, "[memory]" }
    };
    EXPECT_EQ(log.seen, expected);
    EXPECT_EQ(log.calls, expected.size());
}

// KX-16: only the string kind has Kineto text
TEST_F(KinetoCtx, TextKinds)
{
    open_text(f_gpu);
    text_log_t log;
    EXPECT_EQ(ph_visit_text(m_ctx, PH_TEXT_KIND_KERNEL_SYMBOL, collect_text, &log),
              PH_RESULT_SUCCESS);
    EXPECT_EQ(log.calls, 0u);

    const char* found = nullptr;
    EXPECT_EQ(ph_lookup_text(m_ctx, 1, PH_TEXT_KIND_KERNEL_SYMBOL, &found),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_lookup_text(m_ctx, 1, 7, &found), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_visit_source_text(m_ctx, 9, PH_TEXT_KIND_STRING, collect_text, &log),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(log.calls, 0u);
}

// KX-17: trimming a Kineto context is not supported and checks its arguments
TEST_F(KinetoCtx, TrimUnsupported)
{
    open_two_sources();
    const fs::path    out      = per_test_dir() / "out.db";
    const std::string out_path = out.string();

    EXPECT_EQ(ph_trim_trace(m_ctx, 0, 1, out_path.c_str(), nullptr),
              PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_EQ(ph_trim_trace(m_ctx, 0, 1, "", nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(ph_trim_trace(m_ctx, 0, 1, nullptr, nullptr), PH_RESULT_INVALID_ARGUMENT);
    EXPECT_FALSE(fs::exists(out));

    ph_ctx_t          g1      = nullptr;
    const std::string g1_path = data_path("g1_linear_relu.json.gz").string();
    ASSERT_EQ(ph_ctx_create(&g1, g1_path.c_str(), nullptr), PH_RESULT_SUCCESS);
    EXPECT_EQ(ph_trim_trace(g1, 0, 1, out_path.c_str(), nullptr),
              PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_FALSE(fs::exists(out));
    EXPECT_EQ(ph_ctx_free(g1), PH_RESULT_SUCCESS);
}

// The span of the X events of a Kineto file in ns, from the JSON text alone.
double
x_event_span_ns(const fs::path& gz_path)
{
    const auto json = nlohmann::json::parse(read_gz(gz_path));
    double     lo   = 0;
    double     hi   = 0;
    bool       any  = false;
    for(const auto& event : json.at("traceEvents"))
    {
        if(event.value("ph", "") != "X") continue;
        const double ts  = event.at("ts").get<double>();
        const double end = ts + event.value("dur", 0.0);
        lo               = any ? std::min(lo, ts) : ts;
        hi               = any ? std::max(hi, end) : end;
        any              = true;
    }
    return (hi - lo) * 1000.0;
}

// KX-18: the whole-trace histogram of the real trace
TEST_F(KinetoCtx, HistogramG1)
{
    const fs::path g1 = data_path("g1_linear_relu.json.gz");
    open_path(g1);
    ph_histogram_t histogram{};
    ASSERT_EQ(ph_get_histogram(m_ctx, 16, &histogram, nullptr), PH_RESULT_SUCCESS);

    const double span = x_event_span_ns(g1);
    EXPECT_NEAR(span, 919878184.57, 1.0);
    EXPECT_EQ(histogram.origin_ts, 0u);
    EXPECT_EQ(histogram.bucket_size, static_cast<uint64_t>(std::ceil(span / 16.0)));
    EXPECT_EQ(histogram.bucket_size, 57492387u);
    EXPECT_EQ(histogram.bucket_count, 16u);
}

// KX-19: histogram across two sources
TEST_F(KinetoCtx, HistogramMultiSource)
{
    open_two_sources();
    ph_histogram_t histogram{};
    ASSERT_EQ(ph_get_histogram(m_ctx, 4, &histogram, nullptr), PH_RESULT_SUCCESS);
    EXPECT_EQ(histogram.origin_ts, 0u);
    EXPECT_EQ(histogram.bucket_size, 50001u);
    EXPECT_EQ(histogram.bucket_count, 4u);
    EXPECT_EQ(histogram.track_count, 5u);
}

struct golden_t
{
    const char*                                   file;
    std::vector<std::pair<std::string, uint32_t>> tracks;  // (name, events), sorted
    int                                           agents    = -1;
    int                                           processes = -1;
    int                                           threads   = -1;
    int                                           streams   = -1;
};

std::vector<std::pair<std::string, uint32_t>>
track_summary(ph_ctx_t ctx)
{
    ph_track_list_t tracks{};
    EXPECT_EQ(ph_get_track_list(ctx, &tracks, nullptr), PH_RESULT_SUCCESS);
    std::vector<std::pair<std::string, uint32_t>> out;
    for(uint32_t i = 0; i < tracks.list_size; ++i)
    {
        out.emplace_back(str(tracks.tracks[i].track_name), tracks.tracks[i].event_count);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// KX-20: every real trace loads with the counts recorded in plan 3.2; the two HTA
// excerpts have no schemaVersion and are refused (DL-030)
TEST_F(KinetoCtx, RealTraceGolden)
{
    std::vector<golden_t> golden = {
        { "g1_linear_relu.json.gz",
          { { "thread 2097695 (python3)", 747 },
            { "thread 2097749 (pt_autograd_0)", 533 },
            { "PyTorch Profiler", 1 },
            { "GPU 2 / Stream 0", 83 },
            { "ALLOCATED MEMORY", 128 },
            { "RESERVED MEMORY", 128 } },
          2,
          2,
          3,
          1 },
        { "cpu_only.json.gz",
          { { "thread 1074 (pt_main_thread)", 5 },
            { "thread 3553 (pt_main_thread)", 5 },
            { "thread 3554 (pt_main_thread)", 5 },
            { "PyTorch Profiler", 1 } },
          0,
          2,
          4,
          0 },
        { "event_sync.json.gz",
          { { "thread 948300 (python3.10)", 23 },
            { "PyTorch Profiler", 1 },
            { "GPU 0 / Device-wide", 3 },
            { "GPU 0 / Stream 7", 6 } },
          8,
          -1,
          -1,
          2 },
        { "event_sync_multi_stream.json.gz",
          { { "thread 3727853 (pt_main_thread)", 45 },
            { "PyTorch Profiler", 1 },
            { "GPU 0 / Device-wide", 4 },
            { "GPU 0 / Stream 20", 2 },
            { "GPU 0 / Stream 24", 3 },
            { "GPU 0 / Stream 28", 2 } },
          8,
          -1,
          -1,
          4 },
        { "amd_trace.json.gz",
          { { "thread 597913 (python3)", 51 },
            { "thread 598009 (pt_autograd_0)", 43 },
            { "PyTorch Profiler", 1 },
            { "GPU 2 / Stream 0", 18 } } },
        { "triton_example.json.gz",
          { { "thread 1670242 (python3.10)", 5 },
            { "Thread 3100453", 1 },
            { "PyTorch Profiler", 1 },
            { "GPU 0 / Stream 7", 1 } } },
    };
    for(auto& row : golden)
    {
        SCOPED_TRACE(row.file);
        std::sort(row.tracks.begin(), row.tracks.end());
        ph_ctx_t ctx = nullptr;
        ASSERT_EQ(ph_ctx_create(&ctx, data_path(row.file).string().c_str(), nullptr),
                  PH_RESULT_SUCCESS);
        ASSERT_NE(ctx, nullptr);
        EXPECT_EQ(track_summary(ctx), row.tracks);
        ph_node_t node{};
        EXPECT_EQ(ph_get_node(ctx, &node, nullptr), PH_RESULT_SUCCESS);
        if(row.agents >= 0) EXPECT_EQ(node.agents.list_size, uint32_t(row.agents));
        if(row.processes >= 0)
            EXPECT_EQ(node.process_list.list_size, uint32_t(row.processes));
        if(row.threads >= 0) EXPECT_EQ(node.thread_list.list_size, uint32_t(row.threads));
        if(row.streams >= 0) EXPECT_EQ(node.stream_list.list_size, uint32_t(row.streams));
        EXPECT_EQ(ph_ctx_free(ctx), PH_RESULT_SUCCESS);
    }

    for(const char* file : { "backward_thread.json", "trace_compare_base.json.gz" })
    {
        SCOPED_TRACE(file);
        ph_ctx_t ctx = nullptr;
        EXPECT_EQ(ph_ctx_create(&ctx, data_path(file).string().c_str(), nullptr),
                  PH_RESULT_UNSUPPORTED_FILE);
        if(ctx != nullptr) ph_ctx_free(ctx);
    }

    ph_ctx_t ctx = nullptr;
    ASSERT_EQ(ph_ctx_create(
                  &ctx, data_path("simple_add_trace.json.gz").string().c_str(), nullptr),
              PH_RESULT_SUCCESS);
    EXPECT_FALSE(track_summary(ctx).empty());
    EXPECT_EQ(ph_ctx_free(ctx), PH_RESULT_SUCCESS);
}

// KX-21
TEST_F(KinetoCtx, GuidOfKinetoSource)
{
    const fs::path path = write_text(per_test_dir(), "f_min.json", f_min);
    open_path(path);
    uint32_t sources = 0;
    ASSERT_EQ(ph_get_trace_source_count(m_ctx, &sources), PH_RESULT_SUCCESS);
    EXPECT_EQ(sources, 1u);
    ph_trace_source_t source{};
    ASSERT_EQ(ph_get_trace_source(m_ctx, 0, &source), PH_RESULT_SUCCESS);
    EXPECT_EQ(str(source.guid), "");
    EXPECT_EQ(str(source.path), path.string());
}

// KX-22
TEST_F(KinetoCtx, FreeIsOnce)
{
    open_text(f_min);
    EXPECT_EQ(ph_ctx_free(m_ctx), PH_RESULT_SUCCESS);
    m_ctx = nullptr;
    EXPECT_EQ(ph_ctx_free(nullptr), PH_RESULT_INVALID_CONTEXT);
}

// KX-23: O-20, a trim over sources of different schemas is refused
TEST_F(KinetoCtx, TrimMixedSchemas)
{
    const fs::path rocpd = per_test_dir() / "t.db";
    make_rocpd_v3(rocpd);
    const fs::path    gpu     = write_text(per_test_dir(), "f_gpu.json", f_gpu);
    const std::string rocpd_s = rocpd.string();
    const std::string gpu_s   = gpu.string();
    const char* const paths[] = { rocpd_s.c_str(), gpu_s.c_str() };
    ASSERT_EQ(ph_ctx_create_files(&m_ctx, paths, 2, nullptr), PH_RESULT_SUCCESS);

    const fs::path out = per_test_dir() / "out.db";
    EXPECT_EQ(ph_trim_trace(m_ctx, 0, 0, out.string().c_str(), nullptr),
              PH_RESULT_UNSUPPORTED_FILE);
    EXPECT_FALSE(fs::exists(out));
}

}  // namespace

#endif  // PROFILER_HUB_ENABLE_PYTORCH_KINETO
