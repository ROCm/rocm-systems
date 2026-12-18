// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// KR rows (S10): every id a track carries resolves in its source's node tables.
// A client builds the topology tree from the node tables; an id with no row fails
// the open (seen in Optiq).

#include "kineto_fixture.hpp"
#include "trace_fixtures.hpp"

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

#    include "profiler-hub/c/profiler_hub.h"

#    include <gtest/gtest.h>

#    include <cstdint>
#    include <filesystem>
#    include <set>
#    include <sstream>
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

constexpr const char* f_gpu =
    R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1,"bytes":4}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128}}]})JSON";

constexpr const char* f_table =
    R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"},{"id":1,"name":"G1"}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":10,"tid":11,"ts":100,"dur":100,"args":{"External id":1}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110,"dur":10,"args":{"correlation":1,"External id":1}},{"ph":"X","cat":"cpu_op","name":"aten::relu","pid":10,"tid":11,"ts":300,"dur":10,"args":{"External id":2}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":310,"dur":2,"args":{"correlation":2,"External id":2}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":12,"ts":150,"dur":10},{"ph":"X","cat":"cpu_op","name":"other_proc_op","pid":20,"tid":21,"ts":100,"dur":10},{"ph":"X","cat":"kernel","name":"kA","pid":0,"tid":7,"ts":130,"dur":10,"args":{"device":0,"stream":7,"correlation":1,"grid":[2,1,1],"block":[32,1,1],"shared memory":16}},{"ph":"X","cat":"kernel","name":"kB","pid":0,"tid":7,"ts":330,"dur":10,"args":{"device":0,"stream":7,"correlation":2,"grid":[1,1,1],"block":[1,1,1]}},{"ph":"X","cat":"kernel","name":"kC","pid":0,"tid":3,"ts":150,"dur":10,"args":{"device":1,"stream":3,"grid":[8,1,1],"block":[8,1,1]}},{"ph":"X","cat":"gpu_memcpy","name":"Memcpy HtoD","pid":0,"tid":7,"ts":200,"dur":10,"args":{"device":0,"stream":7,"kind":"HtoD","bytes":4096,"src":"0x10","dst":"0x20"}},{"ph":"X","cat":"gpu_memcpy","name":"Memcpy DtoH","pid":0,"tid":3,"ts":220,"dur":10,"args":{"device":1,"stream":3,"kind":"DtoH","bytes":512,"src":48,"dst":64}},{"ph":"X","cat":"cuda_sync","name":"Stream Wait Event","pid":0,"tid":-1,"ts":240,"dur":5,"args":{"device":0,"stream":-1,"wait_on_cuda_event_id":9,"wait_on_stream":7}},{"ph":"X","cat":"kernel","name":"kA","pid":0,"tid":7,"ts":400,"dur":20,"args":{"device":0,"stream":7,"grid":[1,1,1],"block":[1,1,1]}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":320.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":340.0,"s":"t","args":{"Total Reserved":4096,"Total Allocated":512,"Bytes":512,"Device Id":1,"Device Type":1,"Addr":2000}}]})JSON";

void
make_rocpd_v3(const fs::path& path)
{
    write_thread_track_with_two_regions(path.string());
}

enum class kind_t
{
    agent,
    process,
    thread,
    stream,
    queue
};

const char*
kind_name(kind_t kind)
{
    switch(kind)
    {
        case kind_t::agent: return "agent";
        case kind_t::process: return "process";
        case kind_t::thread: return "thread";
        case kind_t::stream: return "stream";
        case kind_t::queue: return "queue";
    }
    return "?";
}

constexpr kind_t k_kinds[] = { kind_t::agent,
                               kind_t::process,
                               kind_t::thread,
                               kind_t::stream,
                               kind_t::queue };

std::string
str(const char* text)
{
    return text == nullptr ? std::string{ "<null>" } : std::string{ text };
}

// The ids a track carries for one kind that have no row in the node's tables.
// Each entry names the source, the track and the id.
std::vector<std::string>
unresolved_in(const ph_node_t& node, uint32_t source, kind_t kind)
{
    std::vector<std::string> out;
    for(uint32_t i = 0; i < node.track_list.list_size; ++i)
    {
        const ph_track_t& t      = node.track_list.tracks[i];
        auto              report = [&](const char* field, uint64_t id) {
            std::ostringstream msg;
            msg << "source " << source << " track " << t.id << " '" << str(t.track_name)
                << "': " << field << " " << id << " has no row in the source's "
                << kind_name(kind) << " table";
            out.push_back(msg.str());
        };
        bool found = false;
        switch(kind)
        {
            case kind_t::agent:
            {
                // ph_track_t::agent_id is the agent's row id (reader_catalog.cpp keys
                // its agents by it); ph_agent_t::id is the type_index and repeats
                // across agent types.
                if(t.agent_id == 0) break;
                for(uint32_t j = 0; j < node.agents.list_size; ++j)
                    found = found || node.agents.agents[j].row_id == t.agent_id;
                if(!found) report("agent_id", t.agent_id);
                break;
            }
            case kind_t::process:
            {
                if(t.pid != 0)
                {
                    for(uint32_t j = 0; j < node.process_list.list_size; ++j)
                        found = found || node.process_list.processes[j].id == t.pid;
                    if(!found) report("pid", t.pid);
                }
                if(t.process_row_id != 0)
                {
                    found = false;
                    for(uint32_t j = 0; j < node.process_list.list_size; ++j)
                        found = found ||
                                node.process_list.processes[j].row_id == t.process_row_id;
                    if(!found) report("process_row_id", t.process_row_id);
                }
                break;
            }
            case kind_t::thread:
            {
                if(t.tid != 0)
                {
                    for(uint32_t j = 0; j < node.thread_list.list_size; ++j)
                        found = found || node.thread_list.threads[j].thread_id == t.tid;
                    if(!found) report("tid", t.tid);
                }
                if(t.thread_row_id != 0)
                {
                    found = false;
                    for(uint32_t j = 0; j < node.thread_list.list_size; ++j)
                        found = found ||
                                node.thread_list.threads[j].row_id == t.thread_row_id;
                    if(!found) report("thread_row_id", t.thread_row_id);
                }
                break;
            }
            case kind_t::stream:
            {
                if(t.category != PH_TRACK_CATEGORY_STREAM) break;
                for(uint32_t j = 0; j < node.stream_list.list_size; ++j)
                    found =
                        found || (node.stream_list.streams[j].stream_id == t.stream_id &&
                                  node.stream_list.streams[j].nid == t.nid);
                if(!found) report("stream_id", t.stream_id);
                break;
            }
            case kind_t::queue:
            {
                if(t.queue_id == 0) break;
                for(uint32_t j = 0; j < node.queue_list.list_size; ++j)
                    found = found || (node.queue_list.queues[j].queue_id == t.queue_id &&
                                      node.queue_list.queues[j].nid == t.nid);
                if(!found) report("queue_id", t.queue_id);
                break;
            }
        }
    }
    return out;
}

struct named_ctx_t
{
    std::string label;
    ph_ctx_t    ctx;
};

class KinetoTopology : public KinetoFixture
{
protected:
    void TearDown() override
    {
        for(auto& c : m_ctxs)
        {
            ph_ctx_free(c.ctx);
        }
        m_ctxs.clear();
        KinetoFixture::TearDown();
    }

    ph_ctx_t open(const std::string& label, const fs::path& path)
    {
        ph_ctx_t ctx = nullptr;
        EXPECT_EQ(ph_ctx_create(&ctx, path.string().c_str(), nullptr), PH_RESULT_SUCCESS)
            << label;
        if(ctx != nullptr) m_ctxs.push_back({ label, ctx });
        return ctx;
    }

    ph_ctx_t open_two(const std::string& label,
                      const fs::path&    first,
                      const fs::path&    second)
    {
        const std::string first_path  = first.string();
        const std::string second_path = second.string();
        const char* const paths[]     = { first_path.c_str(), second_path.c_str() };
        ph_ctx_t          ctx         = nullptr;
        EXPECT_EQ(ph_ctx_create_files(&ctx, paths, 2, nullptr), PH_RESULT_SUCCESS)
            << label;
        if(ctx != nullptr) m_ctxs.push_back({ label, ctx });
        return ctx;
    }

    // g1, g2 and the F-GPU, F-TABLE and F-MIN fixtures, one context each.
    std::vector<named_ctx_t> open_all()
    {
        open("g1", data_path(kineto_guard_file));
        open("g2", data_path("g2_resnet50.json.gz"));
        open("F-GPU", write_text(per_test_dir(), "f_gpu.json", f_gpu));
        open("F-TABLE", write_text(per_test_dir(), "f_table.json", f_table));
        open("F-MIN", write_text(per_test_dir(), "f_min.json", f_min));
        return m_ctxs;
    }

    // Every source of the context, node by node.
    static std::vector<std::pair<uint32_t, ph_node_t>> source_nodes(ph_ctx_t ctx)
    {
        std::vector<std::pair<uint32_t, ph_node_t>> out;
        uint32_t                                    count = 0;
        EXPECT_EQ(ph_get_trace_source_count(ctx, &count), PH_RESULT_SUCCESS);
        for(uint32_t i = 0; i < count; ++i)
        {
            ph_node_t node{};
            EXPECT_EQ(ph_get_source_node(ctx, i, &node, nullptr), PH_RESULT_SUCCESS)
                << "source " << i;
            out.emplace_back(i, node);
        }
        return out;
    }

    void expect_all_resolve(const std::vector<named_ctx_t>& contexts, kind_t kind)
    {
        for(const auto& c : contexts)
        {
            const auto nodes = source_nodes(c.ctx);
            EXPECT_FALSE(nodes.empty()) << c.label;
            uint32_t tracks = 0;
            for(const auto& [source, node] : nodes)
            {
                tracks += node.track_list.list_size;
                const auto bad = unresolved_in(node, source, kind);
                EXPECT_TRUE(bad.empty())
                    << c.label << ": " << bad.size() << " unresolved " << kind_name(kind)
                    << " id(s), first: " << (bad.empty() ? std::string{} : bad.front());
            }
            EXPECT_GT(tracks, 0u) << c.label << ": the check saw no track";
        }
    }

    std::vector<named_ctx_t> m_ctxs;
};

// KR-01
TEST_F(KinetoTopology, AgentsResolve) { expect_all_resolve(open_all(), kind_t::agent); }

// KR-02
TEST_F(KinetoTopology, ProcessesResolve)
{
    expect_all_resolve(open_all(), kind_t::process);
}

// KR-03
TEST_F(KinetoTopology, ThreadsResolve) { expect_all_resolve(open_all(), kind_t::thread); }

// KR-04
TEST_F(KinetoTopology, StreamsResolve) { expect_all_resolve(open_all(), kind_t::stream); }

// KR-05: Kineto tracks carry no queue id and the queue table is empty. The row
// fails if a change adds a queue id without a queue row.
TEST_F(KinetoTopology, QueuesResolve)
{
    const auto contexts = open_all();
    expect_all_resolve(contexts, kind_t::queue);
    for(const auto& c : contexts)
    {
        for(const auto& [source, node] : source_nodes(c.ctx))
        {
            EXPECT_EQ(node.queue_list.list_size, 0u) << c.label << " source " << source;
            for(uint32_t i = 0; i < node.track_list.list_size; ++i)
            {
                EXPECT_EQ(node.track_list.tracks[i].queue_id, 0u)
                    << c.label << " track " << node.track_list.tracks[i].id;
            }
        }
    }
}

// KR-06 (O-18): ph_get_node addresses source 0 only. A checker that resolved
// against it would pass or fail for the wrong reason on source 1.
TEST_F(KinetoTopology, UsesTheTracksOwnSource)
{
    struct pair_t
    {
        std::string label;
        ph_ctx_t    ctx;
    };
    std::vector<pair_t> pairs;
    pairs.push_back({ "F-GPU+F-TABLE",
                      open_two("F-GPU+F-TABLE",
                               write_text(per_test_dir(), "f_gpu.json", f_gpu),
                               write_text(per_test_dir(), "f_table.json", f_table)) });
    pairs.push_back({ "g1+g2",
                      open_two("g1+g2",
                               data_path(kineto_guard_file),
                               data_path("g2_resnet50.json.gz")) });

    for(const auto& p : pairs)
    {
        ASSERT_NE(p.ctx, nullptr) << p.label;
        const auto nodes = source_nodes(p.ctx);
        ASSERT_EQ(nodes.size(), 2u) << p.label;
        ASSERT_GT(nodes[1].second.track_list.list_size, 0u) << p.label;

        ph_node_t first_node{};
        ASSERT_EQ(ph_get_node(p.ctx, &first_node, nullptr), PH_RESULT_SUCCESS);

        for(uint32_t i = 0; i < nodes[1].second.track_list.list_size; ++i)
        {
            EXPECT_EQ(nodes[1].second.track_list.tracks[i].source_index, 1u)
                << p.label << " track " << nodes[1].second.track_list.tracks[i].id;
        }
        for(kind_t kind : k_kinds)
        {
            EXPECT_TRUE(unresolved_in(nodes[1].second, 1, kind).empty())
                << p.label << ": " << kind_name(kind) << " of source 1 against source 1";
        }

        // The control: against source 0's node, the same tracks do not all
        // resolve, so the property is not satisfied by looking in the wrong place.
        ph_node_t wrong  = first_node;
        wrong.track_list = nodes[1].second.track_list;
        size_t misses    = 0;
        for(kind_t kind : k_kinds)
        {
            misses += unresolved_in(wrong, 1, kind).size();
        }
        if(p.label == "F-GPU+F-TABLE")
        {
            EXPECT_GT(misses, 0u)
                << p.label
                << ": source 1 ids all resolve in source 0, so this pair cannot "
                   "tell the sources apart";
        }
    }
}

// KR-08: the same checker on a rocpd v3 context, the reader the client was written
// for. The control is built with write_thread_track_with_two_regions
// (trace_fixtures.hpp).
TEST_F(KinetoTopology, RocpdControl)
{
    const fs::path path = per_test_dir() / "control.db";
    make_rocpd_v3(path);
    ph_ctx_t ctx = open("rocpd v3", path);
    ASSERT_NE(ctx, nullptr);

    const auto nodes = source_nodes(ctx);
    ASSERT_EQ(nodes.size(), 1u);
    EXPECT_GT(nodes[0].second.track_list.list_size, 0u);
    for(kind_t kind : k_kinds)
    {
        const auto bad = unresolved_in(nodes[0].second, 0, kind);
        EXPECT_TRUE(bad.empty())
            << kind_name(kind) << ": " << (bad.empty() ? std::string{} : bad.front());
    }
}

// KR-09: the getter sequence the client's controller uses.
TEST_F(KinetoTopology, ControllerStyleWalk)
{
    for(const auto& c : open_all())
    {
        uint32_t count = 0;
        ASSERT_EQ(ph_get_trace_source_count(c.ctx, &count), PH_RESULT_SUCCESS) << c.label;
        ASSERT_GT(count, 0u) << c.label;

        ph_track_list_t all{};
        ASSERT_EQ(ph_get_track_list(c.ctx, &all, nullptr), PH_RESULT_SUCCESS) << c.label;

        uint32_t seen = 0;
        for(uint32_t source = 0; source < count; ++source)
        {
            ph_trace_source_t info{};
            ASSERT_EQ(ph_get_trace_source(c.ctx, source, &info), PH_RESULT_SUCCESS)
                << c.label << " source " << source;

            ph_node_t node{};
            ASSERT_EQ(ph_get_source_node(c.ctx, source, &node, nullptr),
                      PH_RESULT_SUCCESS)
                << c.label << " source " << source;

            // Walk each table the way a tree builder does, reading every row.
            std::set<uint64_t> agents, processes, threads, streams, queues;
            for(uint32_t i = 0; i < node.agents.list_size; ++i)
                agents.insert(node.agents.agents[i].row_id);
            for(uint32_t i = 0; i < node.process_list.list_size; ++i)
                processes.insert(node.process_list.processes[i].id);
            for(uint32_t i = 0; i < node.thread_list.list_size; ++i)
                threads.insert(node.thread_list.threads[i].thread_id);
            for(uint32_t i = 0; i < node.stream_list.list_size; ++i)
                streams.insert(node.stream_list.streams[i].stream_id);
            for(uint32_t i = 0; i < node.queue_list.list_size; ++i)
                queues.insert(node.queue_list.queues[i].queue_id);

            for(uint32_t i = 0; i < node.track_list.list_size; ++i)
            {
                const ph_track_t& t     = node.track_list.tracks[i];
                const std::string where = c.label + " source " + std::to_string(source) +
                                          " track '" + str(t.track_name) + "'";
                EXPECT_EQ(t.source_index, source) << where;
                EXPECT_EQ(t.nid, node.info.id) << where;
                if(t.agent_id != 0) EXPECT_EQ(agents.count(t.agent_id), 1u) << where;
                if(t.pid != 0) EXPECT_EQ(processes.count(t.pid), 1u) << where;
                if(t.tid != 0) EXPECT_EQ(threads.count(t.tid), 1u) << where;
                if(t.category == PH_TRACK_CATEGORY_STREAM)
                    EXPECT_EQ(streams.count(t.stream_id), 1u) << where;
                if(t.queue_id != 0) EXPECT_EQ(queues.count(t.queue_id), 1u) << where;
            }
            seen += node.track_list.list_size;
        }
        EXPECT_EQ(seen, all.list_size)
            << c.label << ": the sources hold every track once";
    }
}

// KR-10: a tree keyed by id would merge duplicates.
TEST_F(KinetoTopology, NodeIdsUniqueWithinTable)
{
    for(const auto& c : open_all())
    {
        for(const auto& [source, node] : source_nodes(c.ctx))
        {
            const std::string where = c.label + " source " + std::to_string(source);
            auto distinct = [&](const char* table, const std::vector<uint64_t>& ids) {
                const std::set<uint64_t> unique(ids.begin(), ids.end());
                EXPECT_EQ(unique.size(), ids.size())
                    << where << ": duplicate id in " << table;
            };
            std::vector<uint64_t> agents, processes, threads, track_ids;
            std::set<std::pair<std::string, uint64_t>> typed_agents;
            for(uint32_t i = 0; i < node.agents.list_size; ++i)
            {
                agents.push_back(node.agents.agents[i].row_id);
                typed_agents.insert(
                    { str(node.agents.agents[i].agent_type), node.agents.agents[i].id });
            }
            EXPECT_EQ(typed_agents.size(), node.agents.list_size)
                << where << ": duplicate (agent_type, type_index) in agents";
            for(uint32_t i = 0; i < node.process_list.list_size; ++i)
                processes.push_back(node.process_list.processes[i].id);
            for(uint32_t i = 0; i < node.thread_list.list_size; ++i)
                threads.push_back(node.thread_list.threads[i].thread_id);
            for(uint32_t i = 0; i < node.track_list.list_size; ++i)
                track_ids.push_back(node.track_list.tracks[i].id);
            distinct("agents", agents);
            distinct("processes", processes);
            distinct("threads", threads);
            distinct("tracks", track_ids);

            std::set<std::pair<uint64_t, uint64_t>> streams;
            for(uint32_t i = 0; i < node.stream_list.list_size; ++i)
                streams.insert({ node.stream_list.streams[i].pid,
                                 node.stream_list.streams[i].stream_id });
            EXPECT_EQ(streams.size(), node.stream_list.list_size)
                << where << ": duplicate (pid, stream_id) in streams";
            std::set<std::pair<uint64_t, uint64_t>> queues;
            for(uint32_t i = 0; i < node.queue_list.list_size; ++i)
                queues.insert({ node.queue_list.queues[i].pid,
                                node.queue_list.queues[i].queue_id });
            EXPECT_EQ(queues.size(), node.queue_list.list_size)
                << where << ": duplicate (pid, queue_id) in queues";
        }
    }
}

}  // namespace

#endif  // PROFILER_HUB_ENABLE_PYTORCH_KINETO
