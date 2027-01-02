/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Whitebox tests for how ncclLaunchPrepare/ncclLaunchFinish order the internal
// deviceStream against the user stream while a HIP graph is being captured.
//
// After every captured launch, ncclLaunchFinish fast-forwards deviceStream to the
// launch stream's capture frontier. If that frontier is wrong, the next captured
// launch (which waits on deviceStream in ncclLaunchPrepare) either loses a dependency
// on preceding user work, picks up a redundant edge, or references nodes of another
// graph. These tests capture representative sequences, then inspect the resulting
// graph topology node by node and replay it to check the data.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/DeviceBufferHelpers.hpp"
#include "common/Fp8WidenTestHelpers.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "common/ResourceGuards.hpp"
#include "common/TestChecks.hpp"

namespace RcclUnitTesting
{

static constexpr int    kTimeoutSeconds = 120;
static constexpr size_t kCount          = 1 << 16;
static constexpr int    kRanks          = 2;

__global__ void graphOrderAddKernel(uint32_t* buf, size_t n, uint32_t v)
{
    for(size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        buf[i] += v;
}

namespace
{

using EnvMap = std::unordered_map<std::string, std::string>;

// Per-rank communicators, two user streams and two buffers, all on device r.
struct Harness
{
    int                      nRanks = 0;
    std::vector<ncclComm_t>  comms;
    std::vector<hipStream_t> s, t;
    std::vector<uint32_t*>   a, b;

    std::vector<RCCLTestGuards::NcclCommAutoGuard>     commGuards;
    std::vector<RCCLTestGuards::HipStreamAutoGuard>    streamGuards;
    std::vector<RCCLTestGuards::DeviceBufferAutoGuard> bufGuards;

    ~Harness()
    {
        for(int r = 0; r < nRanks; r++)
        {
            (void)hipSetDevice(r);
            (void)hipDeviceSynchronize();
        }
        // Communicators must go before the streams and buffers they reference.
        commGuards.clear();
    }
};

void initHarness(Harness& h, int nRanks)
{
    int devCount = 0;
    HIP_CHECK(hipGetDeviceCount(&devCount));
    if(devCount < nRanks)
        GTEST_SKIP() << "Requires >= " << nRanks << " GPUs; found " << devCount;

    h.nRanks = nRanks;
    h.comms.assign(nRanks, nullptr);
    h.s.assign(nRanks, nullptr);
    h.t.assign(nRanks, nullptr);
    h.a.assign(nRanks, nullptr);
    h.b.assign(nRanks, nullptr);

    std::vector<int> devices(nRanks);
    std::iota(devices.begin(), devices.end(), 0);
    ASSERT_EQ(ncclCommInitAll(h.comms.data(), nRanks, devices.data()), ncclSuccess);
    for(int r = 0; r < nRanks; r++)
        h.commGuards.push_back(RCCLTestGuards::makeCommAutoGuard(h.comms[r]));

    for(int r = 0; r < nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipStreamCreateWithFlags(&h.s[r], hipStreamNonBlocking));
        h.streamGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(h.s[r]));
        HIP_CHECK(hipStreamCreateWithFlags(&h.t[r], hipStreamNonBlocking));
        h.streamGuards.push_back(RCCLTestGuards::makeStreamAutoGuard(h.t[r]));
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&h.a[r]), kCount * sizeof(uint32_t)));
        h.bufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(h.a[r]));
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&h.b[r]), kCount * sizeof(uint32_t)));
        h.bufGuards.push_back(RCCLTestGuards::makeDeviceBufferAutoGuard(h.b[r]));
    }
}

// --- Stream operations, issued for every rank -------------------------------------

using BufSel    = std::vector<uint32_t*> Harness::*;
using StreamSel = std::vector<hipStream_t> Harness::*;

void fillOp(Harness& h, BufSel buf, StreamSel st, const std::function<uint32_t(int)>& value)
{
    for(int r = 0; r < h.nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>((h.*buf)[r]), value(r), kCount,
                                    (h.*st)[r]));
    }
}

void addOp(Harness& h, BufSel buf, StreamSel st, uint32_t v)
{
    for(int r = 0; r < h.nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        hipLaunchKernelGGL(graphOrderAddKernel, dim3(64), dim3(256), 0, (h.*st)[r], (h.*buf)[r], kCount, v);
        HIP_CHECK(hipGetLastError());
    }
}

void allReduceOp(Harness& h, BufSel buf, StreamSel st, size_t count = kCount)
{
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    for(int r = 0; r < h.nRanks; r++)
    {
        EXPECT_EQ(ncclAllReduce((h.*buf)[r], (h.*buf)[r], count, ncclUint32, ncclSum, h.comms[r], (h.*st)[r]),
                  ncclSuccess);
    }
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
}

// Buffer `a` of a second harness, on its stream s but on the communicators of `h`.
void allReduceOther(Harness& h, Harness& other)
{
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    for(int r = 0; r < h.nRanks; r++)
        EXPECT_EQ(ncclAllReduce(other.a[r], other.a[r], kCount, ncclUint32, ncclSum, h.comms[r], other.s[r]),
                  ncclSuccess);
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
}

void expectNotCapturing(Harness& h, StreamSel st, const std::string& name)
{
    for(int r = 0; r < h.nRanks; r++)
    {
        hipStreamCaptureStatus status = hipStreamCaptureStatusActive;
        HIP_CHECK(hipStreamIsCapturing((h.*st)[r], &status));
        EXPECT_EQ(status, hipStreamCaptureStatusNone) << "rank " << r << ": " << name << " joined the capture of s";
    }
}

void syncAll(Harness& h)
{
    for(int r = 0; r < h.nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipStreamSynchronize(h.s[r]));
        HIP_CHECK(hipStreamSynchronize(h.t[r]));
    }
}

void expectBuffer(Harness& h, BufSel buf, uint32_t expected, const std::string& what)
{
    for(int r = 0; r < h.nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        size_t   index  = 0;
        uint32_t want   = 0, got = 0;
        bool     ok     = RCCLTestHelpers::verifyBufferData<uint32_t>(
            (h.*buf)[r], kCount, [expected](size_t) { return expected; }, 0, 0, &index, &want, &got);
        EXPECT_TRUE(ok) << what << ": rank " << r << " index " << index << " got " << got << " expected " << want;
    }
}

// Runs `body` on a fresh harness of `nRanks` communicators; skips when there are too few GPUs.
void withHarness(int nRanks, const std::function<void(Harness&)>& body)
{
    Harness h;
    ASSERT_NO_FATAL_FAILURE(initHarness(h, nRanks));
    if(h.nRanks == 0) return;
    body(h);
}

// --- Capture, replay -------------------------------------------------------------

struct Graphs
{
    std::vector<hipGraph_t>     graph;
    std::vector<hipGraphExec_t> exec;
    ~Graphs()
    {
        for(size_t r = 0; r < graph.size(); r++)
        {
            (void)hipSetDevice(r);
            if(exec[r]) (void)hipGraphExecDestroy(exec[r]);
            if(graph[r]) (void)hipGraphDestroy(graph[r]);
        }
    }
};

void beginCapture(Harness& h, StreamSel st, hipStreamCaptureMode mode)
{
    for(int r = 0; r < h.nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipStreamBeginCapture((h.*st)[r], mode));
    }
}

void endCapture(Harness& h, StreamSel st, Graphs& g)
{
    g.graph.assign(h.nRanks, nullptr);
    g.exec.assign(h.nRanks, nullptr);
    for(int r = 0; r < h.nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipStreamEndCapture((h.*st)[r], &g.graph[r]));
    }
    for(int r = 0; r < h.nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipGraphInstantiate(&g.exec[r], g.graph[r], nullptr, nullptr, 0));
    }
}

void launchGraphs(Harness& h, Graphs& g, StreamSel st)
{
    for(int r = 0; r < h.nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipGraphLaunch(g.exec[r], (h.*st)[r]));
    }
}

void capture(Harness& h, hipStreamCaptureMode mode, const std::function<void()>& body, Graphs& g)
{
    ASSERT_NO_FATAL_FAILURE(beginCapture(h, &Harness::s, mode));
    body();
    ASSERT_NO_FATAL_FAILURE(endCapture(h, &Harness::s, g));
}

struct Expectation
{
    BufSel   buf;
    uint32_t value;
};

// Replays `g` on `st` `reps` times; after each replay every buffer must hold its value. Each
// graph overwrites its inputs first, so every replay produces the same result.
void replayAndExpect(Harness& h, Graphs& g, StreamSel st, const std::vector<Expectation>& expect, int reps = 1)
{
    for(int rep = 0; rep < reps; rep++)
    {
        ASSERT_NO_FATAL_FAILURE(launchGraphs(h, g, st));
        ASSERT_NO_FATAL_FAILURE(syncAll(h));
        for(const auto& e : expect) expectBuffer(h, e.buf, e.value, "replay " + std::to_string(rep));
    }
}

// --- Graph topology --------------------------------------------------------------
//
// Nodes are labelled U (graphOrderAddKernel), M (memset), C (any other kernel, i.e. an
// RCCL kernel) and E (event record). Unlabelled nodes (host callbacks, empty nodes) still
// take part in reachability.

struct GraphShape
{
    size_t                         nodes = 0, edges = 0;
    std::vector<hipGraphNode_t>    node;
    std::vector<char>              label;
    std::vector<std::vector<int>>  succ;
    std::vector<std::vector<bool>> reach; // reach[i][j]: path i -> j of length >= 1

    // Labels of the M/C/U nodes in dependency order, or "" if they are not totally ordered.
    std::string order() const
    {
        std::vector<int> idx;
        for(size_t i = 0; i < node.size(); i++)
            if(label[i] == 'M' || label[i] == 'C' || label[i] == 'U') idx.push_back(i);
        auto ancestors = [&](int j) {
            int n = 0;
            for(size_t i = 0; i < node.size(); i++) n += reach[i][j];
            return n;
        };
        std::sort(idx.begin(), idx.end(), [&](int x, int y) { return ancestors(x) < ancestors(y); });
        std::string out;
        for(size_t k = 0; k < idx.size(); k++)
        {
            if(k > 0 && !reach[idx[k - 1]][idx[k]]) return "";
            out += label[idx[k]];
        }
        return out;
    }

    // Edges u->v that are implied by another path u -> w ->* v.
    size_t redundantEdges() const
    {
        size_t n = 0;
        for(size_t u = 0; u < node.size(); u++)
            for(int v : succ[u])
                for(int w : succ[u])
                    if(w != v && reach[w][v])
                    {
                        n++;
                        break;
                    }
        return n;
    }

    int count(char c) const { return std::count(label.begin(), label.end(), c); }

    size_t maxInDegree() const
    {
        std::vector<size_t> indeg(node.size(), 0);
        for(size_t u = 0; u < node.size(); u++)
            for(int v : succ[u]) indeg[v]++;
        return node.empty() ? 0 : *std::max_element(indeg.begin(), indeg.end());
    }

    // "0M->1C 1C->2U ..." for failure messages.
    std::string describe() const
    {
        std::string out;
        for(size_t u = 0; u < node.size(); u++)
            for(int v : succ[u])
                out += std::to_string(u) + label[u] + "->" + std::to_string(v) + label[v] + " ";
        return out;
    }

    std::vector<int> nodesLabelled(char c) const
    {
        std::vector<int> out;
        for(size_t i = 0; i < label.size(); i++)
            if(label[i] == c) out.push_back(i);
        return out;
    }

    // Every node labelled `from` has a path to every node labelled `to`.
    bool allBefore(char from, char to) const
    {
        for(int x : nodesLabelled(from))
            for(int y : nodesLabelled(to))
                if(!reach[x][y]) return false;
        return true;
    }
};

// Collapse runs of the same label: "MCCCU" -> "MCU".
std::string collapse(const std::string& s)
{
    std::string out;
    for(char c : s)
        if(out.empty() || out.back() != c) out += c;
    return out;
}

void analyze(hipGraph_t g, GraphShape& shape)
{
    HIP_CHECK(hipGraphGetNodes(g, nullptr, &shape.nodes));
    shape.node.resize(shape.nodes);
    HIP_CHECK(hipGraphGetNodes(g, shape.node.data(), &shape.nodes));
    HIP_CHECK(hipGraphGetEdges(g, nullptr, nullptr, &shape.edges));
    std::vector<hipGraphNode_t> from(shape.edges), to(shape.edges);
    HIP_CHECK(hipGraphGetEdges(g, from.data(), to.data(), &shape.edges));

    std::unordered_map<hipGraphNode_t, int> index;
    for(size_t i = 0; i < shape.nodes; i++) index[shape.node[i]] = i;

    shape.label.assign(shape.nodes, '-');
    for(size_t i = 0; i < shape.nodes; i++)
    {
        hipGraphNodeType type;
        HIP_CHECK(hipGraphNodeGetType(shape.node[i], &type));
        if(type == hipGraphNodeTypeMemset)
        {
            shape.label[i] = 'M';
        }
        else if(type == hipGraphNodeTypeEventRecord)
        {
            shape.label[i] = 'E';
        }
        else if(type == hipGraphNodeTypeHost)
        {
            shape.label[i] = 'H';
        }
        else if(type == hipGraphNodeTypeKernel)
        {
            hipKernelNodeParams p{};
            bool user = hipGraphKernelNodeGetParams(shape.node[i], &p) == hipSuccess &&
                        p.func == reinterpret_cast<void*>(graphOrderAddKernel);
            shape.label[i] = user ? 'U' : 'C';
        }
    }

    shape.succ.assign(shape.nodes, {});
    std::vector<int> indeg(shape.nodes, 0);
    for(size_t e = 0; e < shape.edges; e++)
    {
        shape.succ[index.at(from[e])].push_back(index.at(to[e]));
        indeg[index.at(to[e])]++;
    }

    // Reachability in reverse topological order.
    std::vector<int> topo;
    for(size_t i = 0; i < shape.nodes; i++)
        if(indeg[i] == 0) topo.push_back(i);
    for(size_t k = 0; k < topo.size(); k++)
        for(int v : shape.succ[topo[k]])
            if(--indeg[v] == 0) topo.push_back(v);
    ASSERT_EQ(topo.size(), shape.nodes) << "graph has a cycle";
    shape.reach.assign(shape.nodes, std::vector<bool>(shape.nodes, false));
    for(auto it = topo.rbegin(); it != topo.rend(); ++it)
        for(int v : shape.succ[*it])
        {
            shape.reach[*it][v] = true;
            for(size_t j = 0; j < shape.nodes; j++)
                if(shape.reach[v][j]) shape.reach[*it][j] = true;
        }
}

void analyzeRank(Graphs& g, int r, GraphShape& shape)
{
    HIP_CHECK(hipSetDevice(r));
    ASSERT_NO_FATAL_FAILURE(analyze(g.graph[r], shape));
}

// A captured launch joins the user stream with deviceStream and at most one more internal
// strong stream (hostStream when plans carry proxy ops), each adding one dependency. When
// user work sits between collectives, the deviceStream dependency duplicates the path
// through that work, so redundant edges are expected; what must not happen is a node's
// dependency count growing with the length of the capture, which is what a deviceStream
// that is not fast-forwarded produces.
static constexpr size_t kMaxDependencies = 3;

void expectBoundedDependencies(const GraphShape& shape, const std::string& what)
{
    EXPECT_LE(shape.maxInDegree(), kMaxDependencies) << what << ": " << shape.describe();
}

// With graph mixing, ncclLaunchFinish releases deviceStream, which records serialEvent on
// deviceStream's capture frontier; uncaptured launches wait on that event. Every
// collective must therefore precede some event record, which holds only if
// deviceStream was fast-forwarded past it.
void expectSerialEventAfterCollectives(const GraphShape& shape, const std::string& what)
{
    std::vector<int> events = shape.nodesLabelled('E');
    ASSERT_FALSE(events.empty()) << what << ": no event record nodes: " << shape.describe();
    for(int c : shape.nodesLabelled('C'))
    {
        bool reached = std::any_of(events.begin(), events.end(), [&](int e) { return shape.reach[c][e]; });
        EXPECT_TRUE(reached) << what << ": collective node " << c << " precedes no event record: "
                             << shape.describe();
    }
}

// --- Test bodies -----------------------------------------------------------------

// Back-to-back captured AllReduces must form a single chain with no redundant edges.
void sequentialCollectives(int n, hipStreamCaptureMode mode)
{
    withHarness(kRanks, [&](Harness& h) {
        Graphs g;
        ASSERT_NO_FATAL_FAILURE(capture(h, mode, [&] {
            fillOp(h, &Harness::a, &Harness::s, [](int r) { return r + 1; });
            for(int i = 0; i < n; i++) allReduceOp(h, &Harness::a, &Harness::s);
        }, g));

        for(int r = 0; r < h.nRanks; r++)
        {
            GraphShape shape;
            ASSERT_NO_FATAL_FAILURE(analyzeRank(g, r, shape));
            EXPECT_GE(shape.count('C'), n) << "rank " << r;
            EXPECT_EQ(collapse(shape.order()), "MC") << "rank " << r << ": " << shape.describe();
            EXPECT_EQ(shape.redundantEdges(), 0u) << "rank " << r << ": " << shape.describe();
        }

        // Sum over ranks of (r+1) is 3, then each further AllReduce doubles it (mod 2^32).
        uint32_t expected = 3;
        for(int i = 1; i < n; i++) expected *= 2;
        replayAndExpect(h, g, &Harness::s, {{&Harness::a, expected}}, 3);
    });
}

// User work between captured collectives must stay ordered on both sides of each one.
void interleavedUserWork(hipStreamCaptureMode mode, bool checkDependencyBound, bool checkSerialEvent,
                         bool expectHostCallbacks = false, int rounds = 12)
{
    withHarness(kRanks, [&](Harness& h) {
        Graphs g;
        ASSERT_NO_FATAL_FAILURE(capture(h, mode, [&] {
            fillOp(h, &Harness::a, &Harness::s, [](int r) { return r + 1; });
            for(int i = 0; i < rounds; i++)
            {
                allReduceOp(h, &Harness::a, &Harness::s);
                addOp(h, &Harness::a, &Harness::s, i + 1);
                // Builds no kernel plan, so ncclLaunchFinish must return without touching deviceStream.
                allReduceOp(h, &Harness::a, &Harness::s, 0);
            }
        }, g));

        std::string expectedOrder = "M";
        for(int i = 0; i < rounds; i++) expectedOrder += "CU";
        for(int r = 0; r < h.nRanks; r++)
        {
            GraphShape shape;
            ASSERT_NO_FATAL_FAILURE(analyzeRank(g, r, shape));
            EXPECT_EQ(collapse(shape.order()), expectedOrder) << "rank " << r << ": " << shape.describe();
            if(checkDependencyBound) expectBoundedDependencies(shape, "rank " + std::to_string(r));
            if(checkSerialEvent) expectSerialEventAfterCollectives(shape, "rank " + std::to_string(r));
            if(expectHostCallbacks)
                EXPECT_GT(shape.count('H'), 0) << "rank " << r << ": no host-callback nodes: " << shape.describe();
        }

        // Ranks start at 1 and 2; every AllReduce leaves both at twice the common value.
        uint32_t expected = 3;
        for(int i = 0; i < rounds; i++) expected = (i == 0 ? expected : 2 * expected) + (i + 1);
        replayAndExpect(h, g, &Harness::s, {{&Harness::a, expected}}, 2);
    });
}

ProcessIsolatedTestRunner::TestConfig isolated(const std::string& name, std::function<void()> body,
                                               const EnvMap& env = {})
{
    EnvMap full = {{"NCCL_DEBUG", "WARN"}};
    full.insert(env.begin(), env.end());
    return ProcessIsolatedTestRunner::TestConfig(name, std::move(body))
        .withNumGpus(kRanks)
        .withEnvironment(full)
        .withTimeout(std::chrono::seconds(kTimeoutSeconds));
}

ProcessIsolatedTestRunner::ExecutionOptions parallelOptions()
{
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.maxParallelJobs    = ProcessIsolatedTestRunner::ExecutionOptions::kAutoParallelism;
    return options;
}

} // namespace

class GraphCaptureStreamOrdering : public ::testing::Test
{
};

// One captured collective, the smallest chain, under every capture mode.
TEST_F(GraphCaptureStreamOrdering, SingleCollective)
{
    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        parallelOptions(),
        isolated("Global", [] { sequentialCollectives(1, hipStreamCaptureModeGlobal); }),
        isolated("ThreadLocal", [] { sequentialCollectives(1, hipStreamCaptureModeThreadLocal); }),
        isolated("Relaxed", [] { sequentialCollectives(1, hipStreamCaptureModeRelaxed); }));
}

// Many collectives: adding to deviceStream's frontier instead of replacing it shows up as
// redundant edges.
TEST_F(GraphCaptureStreamOrdering, LongChainNoEdgeBlowup)
{
    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        parallelOptions(),
        isolated("Chain16", [] { sequentialCollectives(16, hipStreamCaptureModeThreadLocal); }));
}

// User kernels between collectives, with the environment settings that change which streams
// ncclLaunchPrepare/ncclLaunchFinish touch. The capture mode does not change that path, so
// only one configuration runs under Global capture.
TEST_F(GraphCaptureStreamOrdering, InterleavedUserWork)
{
    std::vector<ProcessIsolatedTestRunner::TestConfig> configs;
    for(const char* mixing : {"0", "1"})
        for(const char* implicitOrder : {"0", "1"})
        {
            std::string name = std::string("ThreadLocal_Mixing") + mixing + "_ImplicitOrder" + implicitOrder;
            // With implicit launch order, ncclLaunchFinish makes the per-device launchOrder
            // stream plain-wait on every launch, so each captured kernel depends on all
            // earlier ones. Only ordering and data are checked in that configuration.
            bool bound  = implicitOrder[0] == '0';
            bool serial = mixing[0] == '1';
            configs.push_back(isolated(name,
                                       [bound, serial] {
                                           interleavedUserWork(hipStreamCaptureModeThreadLocal, bound, serial);
                                       },
                                       {{"NCCL_GRAPH_MIXING_SUPPORT", mixing},
                                        {"NCCL_LAUNCH_ORDER_IMPLICIT", implicitOrder}}));
        }
    configs.push_back(isolated("Global_Mixing1_ImplicitOrder0",
                               [] { interleavedUserWork(hipStreamCaptureModeGlobal, true, true); },
                               {{"NCCL_GRAPH_MIXING_SUPPORT", "1"}, {"NCCL_LAUNCH_ORDER_IMPLICIT", "0"}}));
    for(const auto& c : configs) ProcessIsolatedTestRunner::registerTest(c);
    EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests(parallelOptions()));
}

// Network transport: plans carry proxy ops, so every captured launch also adds
// host-callback nodes via hostStream.
TEST_F(GraphCaptureStreamOrdering, InterleavedUserWorkNetTransport)
{
    RUN_ISOLATED_TESTS_WITH_OPTIONS(
        parallelOptions(),
        isolated("Socket", [] { interleavedUserWork(hipStreamCaptureModeThreadLocal, true, false, true); },
                 {{"NCCL_P2P_DISABLE", "1"}, {"NCCL_SHM_DISABLE", "1"}, {"NCCL_NET", "Socket"}}));
}

// RCCL_GRAPH_PROXY_BATCH=1: one host node per graph uploads the proxy ops of every captured collective at the start
// of each replay, so later collectives run with no host node of their own. The GRAPH_STREAM_ORDERING=0 variant,
// where the later collectives are ordered after the first through the graph origin rather than deviceStream, is
// registered but skipped: that path waits on serialEvent with hipStreamWaitEvent(hipEventWaitExternal) while the
// user stream is capturing, and ROCm mishandles that call once the stream's capture frontier is not empty. This
// capture starts with a memset, so the first collective segfaults inside hipStreamWaitEvent. The defect is in the
// runtime, not in RCCL -- a capture built from plain HIP calls reproduces it -- so re-enable the case once it is
// fixed.
TEST_F(GraphCaptureStreamOrdering, ProxyBatchNetTransport)
{
    auto body = [] {
        withHarness(kRanks, [](Harness& h) {
            constexpr int kRounds = 6;
            Graphs        g;
            ASSERT_NO_FATAL_FAILURE(capture(h, hipStreamCaptureModeThreadLocal, [&] {
                fillOp(h, &Harness::a, &Harness::s, [](int r) { return r + 1; });
                for(int i = 0; i < kRounds; i++)
                {
                    allReduceOp(h, &Harness::a, &Harness::s);
                    addOp(h, &Harness::a, &Harness::s, i + 1);
                }
            }, g));

            for(int r = 0; r < h.nRanks; r++)
            {
                GraphShape shape;
                ASSERT_NO_FATAL_FAILURE(analyzeRank(g, r, shape));
                EXPECT_EQ(shape.count('H'), 1) << "rank " << r << ": " << shape.describe();
                EXPECT_TRUE(shape.allBefore('H', 'C')) << "rank " << r << ": " << shape.describe();
            }

            uint32_t expected = 3;
            for(int i = 0; i < kRounds; i++) expected = (i == 0 ? expected : 2 * expected) + (i + 1);
            replayAndExpect(h, g, &Harness::s, {{&Harness::a, expected}}, 5);
        });
    };
    const EnvMap net = {{"NCCL_P2P_DISABLE", "1"}, {"NCCL_SHM_DISABLE", "1"}, {"NCCL_NET", "Socket"},
                        {"RCCL_GRAPH_PROXY_BATCH", "1"}};
    EnvMap ordering0 = net;
    ordering0["NCCL_GRAPH_STREAM_ORDERING"] = "0";
    auto skipUntilTheRuntimeCaptureFix = [] {
        GTEST_SKIP() << "NCCL_GRAPH_STREAM_ORDERING=0 segfaults in hipStreamWaitEvent(hipEventWaitExternal) when the "
                        "capture already holds work";
    };
    RUN_ISOLATED_TESTS_WITH_OPTIONS(parallelOptions(), isolated("Socket", body, net),
                                    isolated("Socket_StreamOrdering0", skipUntilTheRuntimeCaptureFix, ordering0));
}

// Comms split with splitShare use the same connections, so a graph that interleaves their collectives must have
// their proxy ops posted in kernel order (A1 B1 A2), not grouped per comm.
TEST_F(GraphCaptureStreamOrdering, ProxyBatchSplitShareInterleaved)
{
    auto body = [] {
        withHarness(kRanks, [](Harness& h) {
            std::vector<ncclComm_t> split(h.nRanks, nullptr);
            ASSERT_EQ(ncclGroupStart(), ncclSuccess);
            for(int r = 0; r < h.nRanks; r++)
                EXPECT_EQ(ncclCommSplit(h.comms[r], 0, r, &split[r], nullptr), ncclSuccess);
            ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
            std::vector<RCCLTestGuards::NcclCommAutoGuard> splitGuards;
            for(int r = 0; r < h.nRanks; r++) splitGuards.push_back(RCCLTestGuards::makeCommAutoGuard(split[r]));

            auto splitAllReduce = [&] {
                ASSERT_EQ(ncclGroupStart(), ncclSuccess);
                for(int r = 0; r < h.nRanks; r++)
                    EXPECT_EQ(ncclAllReduce(h.b[r], h.b[r], kCount, ncclUint32, ncclSum, split[r], h.s[r]),
                              ncclSuccess);
                ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
            };

            Graphs g;
            ASSERT_NO_FATAL_FAILURE(capture(h, hipStreamCaptureModeThreadLocal, [&] {
                fillOp(h, &Harness::a, &Harness::s, [](int r) { return r + 1; });
                fillOp(h, &Harness::b, &Harness::s, [](int r) { return 10 * (r + 1); });
                allReduceOp(h, &Harness::a, &Harness::s); // A1: a = 3
                splitAllReduce();                         // B1: b = 30
                allReduceOp(h, &Harness::a, &Harness::s); // A2: a = 6
                splitAllReduce();                         // B2: b = 60
            }, g));

            replayAndExpect(h, g, &Harness::s, {{&Harness::a, 6}, {&Harness::b, 60}}, 5);
        });
    };
    const EnvMap env = {{"NCCL_P2P_DISABLE", "1"}, {"NCCL_SHM_DISABLE", "1"}, {"NCCL_NET", "Socket"},
                        {"NCCL_COMM_SPLIT_SHARE_RESOURCES", "1"}, {"RCCL_GRAPH_PROXY_BATCH", "1"}};
    RUN_ISOLATED_TESTS_WITH_OPTIONS(parallelOptions(), isolated("SplitShare", body, env));
}

// The user stream already depends on two branches (fork/join with plain HIP work on a
// second stream) when RCCL launches; RCCL itself only sees one stream.
TEST_F(GraphCaptureStreamOrdering, ForkJoinBeforeCollective)
{
    RUN_ISOLATED_TESTS_WITH_OPTIONS(parallelOptions(), isolated("ForkJoin", [] {
        withHarness(kRanks, [](Harness& h) {
            std::vector<hipEvent_t>                        fork(h.nRanks), join(h.nRanks);
            std::vector<RCCLTestGuards::HipEventAutoGuard> eventGuards;
            for(int r = 0; r < h.nRanks; r++)
            {
                HIP_CHECK(hipSetDevice(r));
                HIP_CHECK(hipEventCreateWithFlags(&fork[r], hipEventDisableTiming));
                eventGuards.push_back(RCCLTestGuards::makeEventAutoGuard(fork[r]));
                HIP_CHECK(hipEventCreateWithFlags(&join[r], hipEventDisableTiming));
                eventGuards.push_back(RCCLTestGuards::makeEventAutoGuard(join[r]));
            }

            Graphs g;
            ASSERT_NO_FATAL_FAILURE(capture(h, hipStreamCaptureModeThreadLocal, [&] {
                for(int r = 0; r < h.nRanks; r++)
                {
                    HIP_CHECK(hipSetDevice(r));
                    HIP_CHECK(hipEventRecord(fork[r], h.s[r]));
                    HIP_CHECK(hipStreamWaitEvent(h.t[r], fork[r], 0));
                }
                fillOp(h, &Harness::a, &Harness::s, [](int r) { return r + 1; });
                fillOp(h, &Harness::b, &Harness::t, [](int r) { return 10 * (r + 1); });
                addOp(h, &Harness::b, &Harness::t, 1); // 11, 21
                for(int r = 0; r < h.nRanks; r++)
                {
                    HIP_CHECK(hipSetDevice(r));
                    HIP_CHECK(hipEventRecord(join[r], h.t[r]));
                    HIP_CHECK(hipStreamWaitEvent(h.s[r], join[r], 0));
                }
                ASSERT_EQ(ncclGroupStart(), ncclSuccess);
                allReduceOp(h, &Harness::a, &Harness::s); // 3
                allReduceOp(h, &Harness::b, &Harness::s); // 32
                ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
                addOp(h, &Harness::a, &Harness::s, 4);    // 7
                allReduceOp(h, &Harness::a, &Harness::s); // 14
            }, g));

            for(int r = 0; r < h.nRanks; r++)
            {
                GraphShape shape;
                ASSERT_NO_FATAL_FAILURE(analyzeRank(g, r, shape));
                ASSERT_EQ(shape.count('M'), 2);
                ASSERT_EQ(shape.count('U'), 2);
                ASSERT_GE(shape.count('C'), 2);
                // Both branches (each memset, and the add on the side stream) must feed every
                // collective; the trailing add must sit between collectives.
                EXPECT_TRUE(shape.allBefore('M', 'C')) << "rank " << r;
                int feedsAll = 0, between = 0;
                for(int u : shape.nodesLabelled('U'))
                {
                    bool toAll = true, fromSome = false, toSome = false;
                    for(int c : shape.nodesLabelled('C'))
                    {
                        toAll    = toAll && shape.reach[u][c];
                        toSome   = toSome || shape.reach[u][c];
                        fromSome = fromSome || shape.reach[c][u];
                    }
                    feedsAll += toAll;
                    between += fromSome && toSome;
                }
                EXPECT_EQ(feedsAll, 1) << "rank " << r;
                EXPECT_EQ(between, 1) << "rank " << r;
                expectBoundedDependencies(shape, "rank " + std::to_string(r));
            }
            replayAndExpect(h, g, &Harness::s, {{&Harness::a, 14}, {&Harness::b, 32}});
        });
    }));
}

// Several collectives in one group on the same stream (one planner, numStreams == 1),
// plus a captured send/recv exchange.
TEST_F(GraphCaptureStreamOrdering, GroupedAndPointToPoint)
{
    RUN_ISOLATED_TESTS_WITH_OPTIONS(parallelOptions(), isolated("GroupAndSendRecv", [] {
        withHarness(kRanks, [](Harness& h) {
            Graphs g;
            ASSERT_NO_FATAL_FAILURE(capture(h, hipStreamCaptureModeThreadLocal, [&] {
                fillOp(h, &Harness::a, &Harness::s, [](int r) { return r + 1; });
                fillOp(h, &Harness::b, &Harness::s, [](int r) { return 100 * (r + 1); });
                ASSERT_EQ(ncclGroupStart(), ncclSuccess);
                for(int r = 0; r < h.nRanks; r++)
                {
                    EXPECT_EQ(ncclAllReduce(h.a[r], h.a[r], kCount, ncclUint32, ncclSum, h.comms[r], h.s[r]),
                              ncclSuccess);
                    EXPECT_EQ(ncclBroadcast(h.b[r], h.b[r], kCount, ncclUint32, 1, h.comms[r], h.s[r]),
                              ncclSuccess);
                }
                ASSERT_EQ(ncclGroupEnd(), ncclSuccess); // a = 3, b = 200
                addOp(h, &Harness::a, &Harness::s, 1);  // a = 4
                ASSERT_EQ(ncclGroupStart(), ncclSuccess);
                for(int r = 0; r < h.nRanks; r++)
                {
                    int peer = (r + 1) % h.nRanks;
                    EXPECT_EQ(ncclSend(h.a[r], kCount, ncclUint32, peer, h.comms[r], h.s[r]), ncclSuccess);
                    EXPECT_EQ(ncclRecv(h.b[r], kCount, ncclUint32, peer, h.comms[r], h.s[r]), ncclSuccess);
                }
                ASSERT_EQ(ncclGroupEnd(), ncclSuccess); // b = 4
                addOp(h, &Harness::b, &Harness::s, 3);  // b = 7
            }, g));

            for(int r = 0; r < h.nRanks; r++)
            {
                GraphShape shape;
                ASSERT_NO_FATAL_FAILURE(analyzeRank(g, r, shape));
                EXPECT_EQ(collapse(shape.order()), "MCUCU") << "rank " << r;
                expectBoundedDependencies(shape, "rank " + std::to_string(r));
            }
            replayAndExpect(h, g, &Harness::s, {{&Harness::a, 4}, {&Harness::b, 7}}, 2);
        });
    }));
}

// Eager launches before, between (after EndCapture, before replay) and after graph
// launches on the same stream: the capture must not leave deviceStream inconsistent
// for uncaptured work. Run with implicit launch order too, which sends eager
// single-stream launches through the ncclLaunchFinish fast-forward as well, and with
// the eager launches as one group spanning two user streams (numStreams == 2).
TEST_F(GraphCaptureStreamOrdering, EagerAroundCapture)
{
    auto body = [](bool twoStreams) {
        withHarness(kRanks, [&](Harness& h) {
            ASSERT_NO_FATAL_FAILURE(fillOp(h, &Harness::a, &Harness::s, [](int r) { return r + 1; }));
            ASSERT_NO_FATAL_FAILURE(fillOp(h, &Harness::b, &Harness::t, [](int r) { return 10 * (r + 1); }));
            auto eager = [&] {
                ASSERT_EQ(ncclGroupStart(), ncclSuccess);
                allReduceOp(h, &Harness::a, &Harness::s);
                if(twoStreams) allReduceOp(h, &Harness::b, &Harness::t);
                ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
            };
            ASSERT_NO_FATAL_FAILURE(eager()); // a = 3, b = 30

            Graphs g;
            ASSERT_NO_FATAL_FAILURE(capture(h, hipStreamCaptureModeThreadLocal, [&] {
                allReduceOp(h, &Harness::a, &Harness::s);
                addOp(h, &Harness::a, &Harness::s, 1);
            }, g));

            ASSERT_NO_FATAL_FAILURE(eager());                         // a = 6,  b = 60
            ASSERT_NO_FATAL_FAILURE(launchGraphs(h, g, &Harness::s)); // a = 13
            ASSERT_NO_FATAL_FAILURE(eager());                         // a = 26, b = 120
            ASSERT_NO_FATAL_FAILURE(launchGraphs(h, g, &Harness::s)); // a = 53
            ASSERT_NO_FATAL_FAILURE(syncAll(h));
            expectBuffer(h, &Harness::a, 53, "a");
            if(twoStreams) expectBuffer(h, &Harness::b, 120, "b");
        });
    };
    auto oneStream = [=] { body(false); };
    RUN_ISOLATED_TESTS_WITH_OPTIONS(parallelOptions(), isolated("Default", oneStream),
                                    isolated("ImplicitOrder", oneStream, {{"NCCL_LAUNCH_ORDER_IMPLICIT", "1"}}),
                                    isolated("Mixing", oneStream, {{"NCCL_GRAPH_MIXING_SUPPORT", "1"}}),
                                    isolated("StreamOrdering0", oneStream, {{"NCCL_GRAPH_STREAM_ORDERING", "0"}}),
                                    isolated("TwoStreamEager", [=] { body(true); }));
}

// Eager launches on streams t and u while stream s is still being captured. They must run right away, and the graph
// must hold only the captured AllReduce: a stream that waits on an event of an open capture joins that capture.
TEST_F(GraphCaptureStreamOrdering, EagerDuringCapture)
{
    // groupBefore: the launch ahead of the capture is a group too, whose kernels run on s, the stream added last. HIP
    // refuses waits on an event last recorded with hipEventRecord on s while s is capturing.
    auto body = [](bool twoStreams, bool groupBefore) {
        withHarness(kRanks, [&](Harness& h) {
            // A second set of streams and buffers: `a` of this one is c, on its stream s, which is u.
            Harness more;
            ASSERT_NO_FATAL_FAILURE(initHarness(more, h.nRanks));
            ASSERT_NO_FATAL_FAILURE(fillOp(h, &Harness::a, &Harness::s, [](int r) { return r + 1; }));
            ASSERT_NO_FATAL_FAILURE(fillOp(h, &Harness::b, &Harness::t, [](int r) { return 10 * (r + 1); }));
            ASSERT_NO_FATAL_FAILURE(fillOp(more, &Harness::a, &Harness::s, [](int r) { return 100 * (r + 1); }));

            ASSERT_EQ(ncclGroupStart(), ncclSuccess);
            if(groupBefore) allReduceOther(h, more);  // c = 300
            allReduceOp(h, &Harness::a, &Harness::s); // a = 3
            ASSERT_EQ(ncclGroupEnd(), ncclSuccess);

            Graphs g;
            ASSERT_NO_FATAL_FAILURE(capture(h, hipStreamCaptureModeThreadLocal, [&] {
                allReduceOp(h, &Harness::a, &Harness::s);
                ASSERT_EQ(ncclGroupStart(), ncclSuccess);
                allReduceOp(h, &Harness::b, &Harness::t); // b = 30
                if(twoStreams) allReduceOther(h, more);   // c = 300, or 600
                ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
                expectNotCapturing(h, &Harness::t, "t");
            }, g));

            ASSERT_NO_FATAL_FAILURE(syncAll(h));
            ASSERT_NO_FATAL_FAILURE(syncAll(more));
            const uint32_t c = 300 * (groupBefore && twoStreams ? 2 : 1);
            expectBuffer(h, &Harness::a, 3, "a before the replay");
            expectBuffer(h, &Harness::b, 30, "b before the replay");
            if(twoStreams || groupBefore) expectBuffer(more, &Harness::a, c, "c before the replay");

            ASSERT_NO_FATAL_FAILURE(launchGraphs(h, g, &Harness::s));
            ASSERT_NO_FATAL_FAILURE(syncAll(h));
            expectBuffer(h, &Harness::a, 6, "a");
            expectBuffer(h, &Harness::b, 30, "b");
            if(twoStreams || groupBefore) expectBuffer(more, &Harness::a, c, "c");
        });
    };
    RUN_ISOLATED_TESTS_WITH_OPTIONS(parallelOptions(), isolated("TwoStreams", [=] { body(true, false); }),
                                    isolated("TwoStreamsAfterGroup", [=] { body(true, true); }),
                                    isolated("OneStream", [=] { body(false, false); }),
                                    isolated("OneStreamAfterGroup", [=] { body(false, true); }));
}

// A group launched on s, held back there, then a graph with an AllReduce captured on s, then a second capture on s.
// An eager launch on t during the second capture must still be accepted and stay behind the group.
TEST_F(GraphCaptureStreamOrdering, EagerDuringRecapture)
{
    RUN_ISOLATED_TESTS_WITH_OPTIONS(parallelOptions(), isolated("OneStreamAfterGroup", [] {
        withHarness(kRanks, [](Harness& h) {
            for(int r = 0; r < h.nRanks; r++)
            {
                int canWait = 0;
                HIP_CHECK(hipDeviceGetAttribute(&canWait, hipDeviceAttributeCanUseStreamWaitValue, r));
                if(!canWait) GTEST_SKIP() << "Requires hipStreamWaitValue32";
            }
            Harness more;
            ASSERT_NO_FATAL_FAILURE(initHarness(more, h.nRanks));
            // Connect first: the first launch of a communicator waits for the GPU, which the gate below would block.
            ASSERT_NO_FATAL_FAILURE(allReduceOp(h, &Harness::a, &Harness::s));
            // Same for the first launch of the add kernel, which loads its code.
            ASSERT_NO_FATAL_FAILURE(addOp(h, &Harness::a, &Harness::s, 1));
            ASSERT_NO_FATAL_FAILURE(syncAll(h));
            ASSERT_NO_FATAL_FAILURE(fillOp(h, &Harness::a, &Harness::s, [](int r) { return r + 1; }));
            ASSERT_NO_FATAL_FAILURE(fillOp(h, &Harness::b, &Harness::t, [](int r) { return 10 * (r + 1); }));
            ASSERT_NO_FATAL_FAILURE(fillOp(more, &Harness::a, &Harness::s, [](int r) { return 100 * (r + 1); }));

            int32_t* gate = nullptr;
            HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&gate), sizeof(*gate),
                                    hipHostMallocMapped | hipHostMallocCoherent));
            __atomic_store_n(gate, 0, __ATOMIC_RELEASE);
            for(int r = 0; r < h.nRanks; r++)
            {
                void* devGate = nullptr;
                HIP_CHECK(hipSetDevice(r));
                HIP_CHECK(hipHostGetDevicePointer(&devGate, gate, 0));
                HIP_CHECK(hipStreamWaitValue32(h.s[r], devGate, 1, hipStreamWaitValueEq, 0xffffffff));
            }

            // From here until the gate opens nothing may return early: the streams could not drain.
            EXPECT_EQ(ncclGroupStart(), ncclSuccess);
            allReduceOther(h, more);                  // c = 300
            allReduceOp(h, &Harness::a, &Harness::s); // a = 3; added last, so the group's kernels run on s
            EXPECT_EQ(ncclGroupEnd(), ncclSuccess);

            Graphs g1, g2;
            capture(h, hipStreamCaptureModeThreadLocal, [&] { allReduceOp(h, &Harness::a, &Harness::s); }, g1);
            capture(h, hipStreamCaptureModeThreadLocal, [&] {
                addOp(h, &Harness::a, &Harness::s, 1);
                allReduceOp(h, &Harness::b, &Harness::t); // b = 30
                expectNotCapturing(h, &Harness::t, "t");
            }, g2);

            // Without the edge nothing holds t back and it finishes within milliseconds.
            bool       overtook = false;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while(!overtook && std::chrono::steady_clock::now() < deadline)
                for(int r = 0; r < h.nRanks; r++) overtook |= hipStreamQuery(h.t[r]) == hipSuccess;
            EXPECT_FALSE(overtook) << "t finished before the group launched ahead of it could start";

            __atomic_store_n(gate, 1, __ATOMIC_RELEASE);
            ASSERT_NO_FATAL_FAILURE(syncAll(h));
            ASSERT_NO_FATAL_FAILURE(syncAll(more));
            HIP_CHECK(hipHostFree(gate));
            expectBuffer(h, &Harness::a, 3, "a before the replays");
            expectBuffer(h, &Harness::b, 30, "b");
            expectBuffer(more, &Harness::a, 300, "c");
            replayAndExpect(h, g1, &Harness::s, {{&Harness::a, 6}});
            replayAndExpect(h, g2, &Harness::s, {{&Harness::a, 7}});
        });
    }));
}

// Two graphs captured from the same communicators at the same time on different
// streams, with launches interleaved. Each graph's deviceStream capture must only ever
// see that graph's nodes.
TEST_F(GraphCaptureStreamOrdering, ConcurrentCapturesSameComm)
{
    RUN_ISOLATED_TESTS_WITH_OPTIONS(parallelOptions(), isolated("Concurrent", [] {
        withHarness(kRanks, [](Harness& h) {
            Graphs g1, g2;
            ASSERT_NO_FATAL_FAILURE(beginCapture(h, &Harness::s, hipStreamCaptureModeThreadLocal));
            ASSERT_NO_FATAL_FAILURE(fillOp(h, &Harness::a, &Harness::s, [](int r) { return r + 1; }));
            ASSERT_NO_FATAL_FAILURE(allReduceOp(h, &Harness::a, &Harness::s)); // a = 3
            ASSERT_NO_FATAL_FAILURE(beginCapture(h, &Harness::t, hipStreamCaptureModeThreadLocal));
            ASSERT_NO_FATAL_FAILURE(fillOp(h, &Harness::b, &Harness::t, [](int r) { return 10 * (r + 1); }));
            ASSERT_NO_FATAL_FAILURE(allReduceOp(h, &Harness::b, &Harness::t)); // b = 30
            ASSERT_NO_FATAL_FAILURE(addOp(h, &Harness::a, &Harness::s, 1));    // a = 4
            ASSERT_NO_FATAL_FAILURE(allReduceOp(h, &Harness::a, &Harness::s)); // a = 8
            ASSERT_NO_FATAL_FAILURE(addOp(h, &Harness::b, &Harness::t, 2));    // b = 32
            ASSERT_NO_FATAL_FAILURE(endCapture(h, &Harness::t, g2));
            ASSERT_NO_FATAL_FAILURE(endCapture(h, &Harness::s, g1));

            for(int r = 0; r < h.nRanks; r++)
            {
                GraphShape s1, s2;
                ASSERT_NO_FATAL_FAILURE(analyzeRank(g1, r, s1));
                ASSERT_NO_FATAL_FAILURE(analyzeRank(g2, r, s2));
                EXPECT_EQ(collapse(s1.order()), "MCUC") << "rank " << r;
                EXPECT_EQ(collapse(s2.order()), "MCU") << "rank " << r;
                expectBoundedDependencies(s1, "graph 1 rank " + std::to_string(r));
                expectBoundedDependencies(s2, "graph 2 rank " + std::to_string(r));
            }
            // The graphs share communicators, so they must not run concurrently.
            replayAndExpect(h, g1, &Harness::s, {{&Harness::a, 8}});
            replayAndExpect(h, g2, &Harness::t, {{&Harness::b, 32}});
        });
    }));
}

// Repeated capture/instantiate/launch/destroy on the same stream, then on the other
// stream: each new graph starts from a fresh deviceStream capture.
TEST_F(GraphCaptureStreamOrdering, RecaptureAcrossStreams)
{
    RUN_ISOLATED_TESTS_WITH_OPTIONS(parallelOptions(), isolated("Recapture", [] {
        withHarness(kRanks, [](Harness& h) {
            for(int iter = 0; iter < 6; iter++)
            {
                StreamSel st = (iter < 3) ? &Harness::s : &Harness::t;
                Graphs    g;
                ASSERT_NO_FATAL_FAILURE(beginCapture(h, st, hipStreamCaptureModeThreadLocal));
                fillOp(h, &Harness::a, st, [iter](int r) { return iter + r; }); // sum 2*iter+1
                allReduceOp(h, &Harness::a, st);
                addOp(h, &Harness::a, st, 1);
                allReduceOp(h, &Harness::a, st);
                ASSERT_NO_FATAL_FAILURE(endCapture(h, st, g));
                for(int r = 0; r < h.nRanks; r++)
                {
                    GraphShape shape;
                    ASSERT_NO_FATAL_FAILURE(analyzeRank(g, r, shape));
                    EXPECT_EQ(collapse(shape.order()), "MCUC") << "iter " << iter << " rank " << r;
                    expectBoundedDependencies(shape,
                                              "iter " + std::to_string(iter) + " rank " + std::to_string(r));
                }
                replayAndExpect(h, g, st, {{&Harness::a, static_cast<uint32_t>(2 * (2 * iter + 2))}});
            }
        });
    }));
}

// fp8 Sum/Avg ReduceScatter widened to float (AICOMRCCL-4020), captured: the scratch was allocated at init, and the
// widen, the float ReduceScatter and the narrow (the flat path, since every rank is in this one process) are captured
// inside one addon launch on the same communicator. Each rank captures both calls and replays the graph twice; afterwards the same calls run eagerly
// on its other stream, so the communicator's ordering state must still work after the capture. Every byte is checked,
// and RCCL's COLL log must show every call widened.
static void fp8WidenedCapture(hipStreamCaptureMode mode)
{
    int devCount = 0;
    HIP_CHECK(hipGetDeviceCount(&devCount));
    const int nRanks = std::min(devCount, 8);
    if(nRanks < 3)
        GTEST_SKIP() << "fp8 widening needs 3 or more ranks; found " << devCount << " GPUs";
    Harness h;
    initHarness(h, nRanks);
    if(::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped())
        return;

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    const bool   fnuz  = Fp8WidenTest::deviceIsFnuz(prop.gcnArchName);
    const size_t bytes = kCount * sizeof(uint32_t);
    const size_t count = bytes / nRanks; // fp8 elements per rank slice; buffer a holds all slices, b both results
    double       sum   = 0.0;
    std::vector<uint8_t> in(nRanks);
    for(int r = 0; r < nRanks; r++)
    {
        in[r] = Fp8WidenTest::encode(0.5 * (1 + r % 4), false, fnuz);
        sum += Fp8WidenTest::decode(in[r], false, fnuz);
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipMemset(h.a[r], in[r], count * nRanks));
    }
    const uint8_t wantSum = Fp8WidenTest::encode(sum, false, fnuz);
    const uint8_t wantAvg = Fp8WidenTest::encode(sum / nRanks, false, fnuz);

    auto issue = [&](int r, hipStream_t st) {
        uint8_t* send = reinterpret_cast<uint8_t*>(h.a[r]);
        uint8_t* recv = reinterpret_cast<uint8_t*>(h.b[r]);
        ASSERT_EQ(ncclSuccess, ncclReduceScatter(send, recv, count, ncclFloat8e4m3, ncclSum, h.comms[r], st));
        ASSERT_EQ(ncclSuccess, ncclReduceScatter(send, recv + count, count, ncclFloat8e4m3, ncclAvg, h.comms[r], st));
    };
    auto expectResults = [&](const char* what) {
        std::vector<uint8_t> got(2 * count);
        for(int r = 0; r < nRanks; r++)
        {
            HIP_CHECK(hipSetDevice(r));
            HIP_CHECK(hipStreamSynchronize(h.s[r]));
            HIP_CHECK(hipStreamSynchronize(h.t[r]));
            HIP_CHECK(hipMemcpy(got.data(), h.b[r], got.size(), hipMemcpyDeviceToHost));
            size_t badSum = 0, badAvg = 0, firstSum = 0, firstAvg = 0;
            for(size_t k = 0; k < count; k++)
            {
                if(got[k] != wantSum && badSum++ == 0)
                    firstSum = k;
                if(got[count + k] != wantAvg && badAvg++ == 0)
                    firstAvg = k;
            }
            EXPECT_EQ(0u, badSum) << what << " rank " << r << ": sum wrong at " << firstSum << ", got 0x" << std::hex
                                  << int(got[firstSum]) << " want 0x" << int(wantSum);
            EXPECT_EQ(0u, badAvg) << what << " rank " << r << ": avg wrong at " << firstAvg << ", got 0x" << std::hex
                                  << int(got[count + firstAvg]) << " want 0x" << int(wantAvg);
            // The user streams are non-blocking, so the reset must finish before the next graph launch or eager call.
            HIP_CHECK(hipMemset(h.b[r], 0, 2 * count));
            HIP_CHECK(hipDeviceSynchronize());
        }
    };

    std::vector<hipGraphExec_t> exec(nRanks, nullptr);
    for(int r = 0; r < nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipMemset(h.b[r], 0, 2 * count));
        HIP_CHECK(hipDeviceSynchronize());
        hipGraph_t graph;
        HIP_CHECK(hipStreamBeginCapture(h.s[r], mode));
        issue(r, h.s[r]);
        HIP_CHECK(hipStreamEndCapture(h.s[r], &graph));
        if(::testing::Test::HasFatalFailure())
            return;
        HIP_CHECK(hipGraphInstantiate(&exec[r], graph, nullptr, nullptr, 0));
        HIP_CHECK(hipGraphDestroy(graph));
    }
    for(int replay = 0; replay < 2; replay++)
    {
        for(int r = 0; r < nRanks; r++)
        {
            HIP_CHECK(hipSetDevice(r));
            HIP_CHECK(hipGraphLaunch(exec[r], h.s[r]));
        }
        expectResults(replay == 0 ? "graph replay 1" : "graph replay 2");
    }
    for(int r = 0; r < nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        issue(r, h.t[r]);
    }
    if(::testing::Test::HasFatalFailure())
        return;
    expectResults("eager after the graph");
    for(int r = 0; r < nRanks; r++)
    {
        HIP_CHECK(hipSetDevice(r));
        HIP_CHECK(hipGraphExecDestroy(exec[r]));
    }

    // Each rank logs one line per call it issued: two captured, two eager.
    EXPECT_EQ(4 * nRanks, Fp8WidenTest::countWidenedCalls()) << "not every call took the widened fp8 ReduceScatter";
}

TEST_F(GraphCaptureStreamOrdering, Fp8WidenedReduceScatter)
{
    std::vector<ProcessIsolatedTestRunner::TestConfig> configs;
    for(const auto& m : {std::make_pair("Global", hipStreamCaptureModeGlobal),
                         std::make_pair("ThreadLocal", hipStreamCaptureModeThreadLocal)})
    {
        const hipStreamCaptureMode mode = m.second;
        configs.push_back(ProcessIsolatedTestRunner::TestConfig(std::string("Fp8Widen") + m.first,
                                                                [mode] { fp8WidenedCapture(mode); })
                              .withNumGpus(8)
                              .withEnvironment(Fp8WidenTest::logEnv())
                              .withTimeout(std::chrono::seconds(kTimeoutSeconds)));
    }
    for(const auto& c : configs) ProcessIsolatedTestRunner::registerTest(c);
    EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests(parallelOptions()));
}

} // namespace RcclUnitTesting
