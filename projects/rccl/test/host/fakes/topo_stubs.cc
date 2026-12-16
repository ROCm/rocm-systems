/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Fail-loud stub floor for the topology subsystem, shared by host-only
// microtests. These satisfy a unit-under-test's link-time symbol closure; the
// shallower tests never call them (abort-on-call). A test that needs to drive
// one of these replaces that individual entry with a real fake.

#include <cstdlib>
#include <functional>
#include <iterator>
#include <string>
#include <vector>
#include <sched.h>

#include "fakes/fail_loud.h"
#include "fakes/signature-drift.h"
#include "graph.h"  // PATH_DIS
#include "graph/topo.h"
#include "nccl.h"
#include "os.h"   // ncclAffinity
#include "plugin/nccl_tuner.h"  // NCCL_NUM_ALGORITHMS, the width of initTransportsRank's graphs[]

#include "topo_net_stubs.h"
#include "topo_stubs.h"

// src/graph/topo.cc, AMD arm; test/host/CMakeLists.txt pins this line to it.
const char* topoPathTypeStr[] = {"LOC", "XGMI", "NVB", "C2C", "PIX", "PXB", "P2C", "PXN", "PHB", "SYS", "NET", "DIS"};
static_assert(std::size(topoPathTypeStr) == PATH_DIS + 1, "topoPathTypeStr must name every PATH_* type");

// src/graph/paths.cc. Single call site (:1501) -> a success default is safe; see MICROTEST_README.md
// "Adding more controllable seams" for when to default a seam to failure instead.
std::function<ncclResult_t(int*)> g_ncclGetUserP2pLevel =
    [](int* level) { *level = 3; return ncclSuccess; };
ncclResult_t ncclGetUserP2pLevel(int* level) { return g_ncclGetUserP2pLevel(level); }
// Controllable (was fail-loud). Defaults to FAILURE: this is the rung-2 ladder terminator at :1648. Its
// four later call sites (:1673, :1690, :1692, :1702 -- the tree/CollNet/NVLS graphs) are driven by the
// rung-3 tests. Records the graph pointer: without it, :1648 being handed treeGraph instead of
// ringGraph is invisible, the same "a fake that drops an argument untests it" rule as nccl_stubs.cc:90.
ncclResult_t ncclTopoComputeP2pChannels(struct ncclComm* comm) { ::abort(); }
// Controllable (was fail-loud). Rung-3 terminator at :1774. Its sentinel is ncclTimeout rather than the
// ncclRemoteError the earlier rungs share, so a rung-3 test proves it cleared the whole graph block
// instead of having stopped at :1648 with ncclTopoCompute left un-armed. Nothing reachable from
// initTransportsRank produces ncclTimeout (init.cc:4388 is a ncclGetErrorString case).
ncclResult_t g_ncclTopoComputeP2pChannelsPerPeerResult = ncclTimeout;  // rung-3 terminator
ncclResult_t ncclTopoComputeP2pChannelsPerPeer(struct ncclComm* comm) {
  return g_ncclTopoComputeP2pChannelsPerPeerResult;
}
// Called TWICE (:1591 pre-trim, :1596 post-trim), so a plain result knob cannot tell them apart --
// FailAt selects which call fails, the way g_callocFailAt selects which allocation does.
int g_ncclTopoComputePathsCalls = 0;
int g_ncclTopoComputePathsFailAt = -1;  // -1 = never fail
ncclResult_t ncclTopoComputePaths(struct ncclTopoSystem* system, struct ncclComm* comm) {
  return g_ncclTopoComputePathsCalls++ == g_ncclTopoComputePathsFailAt ? ncclSystemError : ncclSuccess;
}
void ncclTopoFree(struct ncclTopoSystem* system) { ::abort(); }
// Controllable (was fail-loud). A std::function: :1608-1610 branch on the WRITTEN mask, and exit::2404
// forwards it, so a result-only seam could drive neither. Records rank so :1607 passing comm->rank is visible.
// Writes an EMPTY mask by default, so ncclOsCpuCount's 0 default stays consistent and :1609-1610 are skipped.
std::function<ncclResult_t(struct ncclTopoSystem*, int, ncclAffinity*)> g_ncclTopoGetCpuAffinity =
    [](struct ncclTopoSystem*, int, ncclAffinity* a) { CPU_ZERO(a); return ncclSuccess; };
int g_ncclTopoGetCpuAffinityLastRank = -1;
ncclResult_t ncclTopoGetCpuAffinity(struct ncclTopoSystem* system, int rank, ncclAffinity* affinity) {
  g_ncclTopoGetCpuAffinityLastRank = rank;
  return g_ncclTopoGetCpuAffinity(system, rank, affinity);
}
// Controllable (was fail-loud). :1983 and :1953; both feed the AllGather3 payload.
std::function<ncclResult_t(struct ncclTopoSystem*, int, float*)> g_ncclTopoGetMinNetBw =
    [](struct ncclTopoSystem*, int, float* bw) { *bw = 0.0f; return ncclSuccess; };
ncclResult_t ncclTopoGetMinNetBw(struct ncclTopoSystem* system, int rank, float* bw) {
  return g_ncclTopoGetMinNetBw(system, rank, bw);
}
std::function<ncclResult_t(struct ncclTopoSystem*, int, int*, float*)> g_ncclTopoGetLocalNetCountByBw =
    [](struct ncclTopoSystem*, int, int* count, float* bw) { *count = 0; *bw = 0.0f; return ncclSuccess; };
ncclResult_t ncclTopoGetLocalNetCountByBw(struct ncclTopoSystem* system, int gpu, int* count, float* bw) {
  return g_ncclTopoGetLocalNetCountByBw(system, gpu, count, bw);
}
static ncclResult_t DefaultTopoGetLocalNet(struct ncclTopoSystem*, int, int, int64_t* id, int* dev) {
  if (id != nullptr) {
    *id = 0;
  }
  if (dev != nullptr) {
    *dev = 0;
  }
  return ncclSuccess;
}
std::function<ncclResult_t(struct ncclTopoSystem*, int, int, int64_t*, int*)> g_ncclTopoGetLocalNet =
    DefaultTopoGetLocalNet;
ASSERT_HOOK_MATCHES_PROD(g_ncclTopoGetLocalNet, ncclTopoGetLocalNet);
ncclResult_t ncclTopoGetLocalNet(struct ncclTopoSystem* system, int rank, int channelId, int64_t* id, int* dev) {
  return g_ncclTopoGetLocalNet(system, rank, channelId, id, dev);
}
// src/graph/topo.cc:2589. Reached only from gin_host.cc's ncclGinConnectOnce, so this stays a
// fail-loud default: rccl-UnitTestsMicroGinHost is the only binary that compiles a caller, and it
// installs the behaviour it needs. A seam rather than a plain abort because that test has to drive
// both the device count (it sizes ginCommCount) and the failure arm.
static ncclResult_t DefaultTopoGetLocalGinDevs(struct ncclComm*, int*, int*) { ::abort(); }
std::function<ncclResult_t(struct ncclComm*, int*, int*)> g_ncclTopoGetLocalGinDevs =
    DefaultTopoGetLocalGinDevs;
ASSERT_HOOK_MATCHES_PROD(g_ncclTopoGetLocalGinDevs, ncclTopoGetLocalGinDevs);
ncclResult_t ncclTopoGetLocalGinDevs(struct ncclComm* comm, int* localGinDevs, int* localGinCount) {
  return g_ncclTopoGetLocalGinDevs(comm, localGinDevs, localGinCount);
}

static ncclResult_t DefaultTopoGetNvsCount(struct ncclTopoSystem*, int*) {
  FailLoudUnfaked("topo_stubs", "ncclTopoGetNvsCount");
}
std::function<ncclResult_t(struct ncclTopoSystem*, int*)> g_ncclTopoGetNvsCount = DefaultTopoGetNvsCount;
ASSERT_HOOK_MATCHES_PROD(g_ncclTopoGetNvsCount, ncclTopoGetNvsCount);
ncclResult_t ncclTopoGetNvsCount(struct ncclTopoSystem* system, int* count) {
  return g_ncclTopoGetNvsCount(system, count);
}

static ncclResult_t DefaultTopoGetNetDev(struct ncclComm*, int, struct ncclTopoGraph*, int, int, int64_t*, int*,
                                         int*) {
  FailLoudUnfaked("topo_stubs", "ncclTopoGetNetDev");
}
std::function<ncclResult_t(struct ncclComm*, int, struct ncclTopoGraph*, int, int, int64_t*, int*, int*)>
    g_ncclTopoGetNetDev = DefaultTopoGetNetDev;
ASSERT_HOOK_MATCHES_PROD(g_ncclTopoGetNetDev, ncclTopoGetNetDev);
ncclResult_t ncclTopoGetNetDev(struct ncclComm* comm, int rank, struct ncclTopoGraph* graph, int channelId,
                               int peerRank, int64_t* id, int* dev, int* proxyRank) {
  return g_ncclTopoGetNetDev(comm, rank, graph, channelId, peerRank, id, dev, proxyRank);
}
static ncclResult_t DefaultTopoGetIntraNetDev(struct ncclTopoSystem*, int, struct ncclTopoGraph*, int, int, int64_t*,
                                              int*) {
  FailLoudUnfaked("topo_stubs", "ncclTopoGetIntraNetDev");
}
std::function<ncclResult_t(struct ncclTopoSystem*, int, struct ncclTopoGraph*, int, int, int64_t*, int*)>
    g_ncclTopoGetIntraNetDev = DefaultTopoGetIntraNetDev;
ASSERT_HOOK_MATCHES_PROD(g_ncclTopoGetIntraNetDev, ncclTopoGetIntraNetDev);
ncclResult_t ncclTopoGetIntraNetDev(struct ncclTopoSystem* system, int rank, struct ncclTopoGraph* graph,
                                    int channelId, int type, int64_t* id, int* dev) {
  return g_ncclTopoGetIntraNetDev(system, rank, graph, channelId, type, id, dev);
}
static ncclResult_t DefaultTopoCheckGdr(struct ncclTopoSystem*, int, int64_t, int, enum ncclTopoGdrMode*) {
  FailLoudUnfaked("topo_stubs", "ncclTopoCheckGdr");
}
std::function<ncclResult_t(struct ncclTopoSystem*, int, int64_t, int, enum ncclTopoGdrMode*)> g_ncclTopoCheckGdr =
    DefaultTopoCheckGdr;
ASSERT_HOOK_MATCHES_PROD(g_ncclTopoCheckGdr, ncclTopoCheckGdr);
ncclResult_t ncclTopoCheckGdr(struct ncclTopoSystem* topo, int rank, int64_t netId, int read,
                              enum ncclTopoGdrMode* gdrMode) {
  return g_ncclTopoCheckGdr(topo, rank, netId, read, gdrMode);
}
static ncclResult_t DefaultTopoNeedFlush(struct ncclComm*, int64_t, int, int, bool, enum ncclTopoFlushType*) {
  FailLoudUnfaked("topo_stubs", "ncclTopoNeedFlush");
}
std::function<ncclResult_t(struct ncclComm*, int64_t, int, int, bool, enum ncclTopoFlushType*)> g_ncclTopoNeedFlush =
    DefaultTopoNeedFlush;
ASSERT_HOOK_MATCHES_PROD(g_ncclTopoNeedFlush, ncclTopoNeedFlush);
ncclResult_t ncclTopoNeedFlush(struct ncclComm* comm, int64_t netId, int netDev, int rank, bool netManaged,
                               enum ncclTopoFlushType* flush) {
  return g_ncclTopoNeedFlush(comm, netId, netDev, rank, netManaged, flush);
}
// Receive-side PXN (RCCL_PXN_RECV). src/graph/search.cc: recvSetup asks for a relay only with the switch
// set, and only when the topology named none, so the default stays fail-loud.
static ncclResult_t DefaultTopoGetRecvPxnRank(struct ncclComm*, int, int64_t, int*) {
  FailLoudUnfaked("topo_stubs", "rcclTopoGetRecvPxnRank");
}
std::function<ncclResult_t(struct ncclComm*, int, int64_t, int*)> g_rcclTopoGetRecvPxnRank =
    DefaultTopoGetRecvPxnRank;
ASSERT_HOOK_MATCHES_PROD(g_rcclTopoGetRecvPxnRank, rcclTopoGetRecvPxnRank);
ncclResult_t rcclTopoGetRecvPxnRank(struct ncclComm* comm, int rank, int64_t netId, int* proxyRank) {
  return g_rcclTopoGetRecvPxnRank(comm, rank, netId, proxyRank);
}
// src/graph/search.cc: initTransportsRank lists the relays to attach with RCCL_PXN_RECV=2 only. Fail-loud.
static ncclResult_t DefaultTopoGetRecvPxnRanks(struct ncclComm*, int**, int*) {
  FailLoudUnfaked("topo_stubs", "rcclTopoGetRecvPxnRanks");
}
std::function<ncclResult_t(struct ncclComm*, int**, int*)> g_rcclTopoGetRecvPxnRanks = DefaultTopoGetRecvPxnRanks;
ASSERT_HOOK_MATCHES_PROD(g_rcclTopoGetRecvPxnRanks, rcclTopoGetRecvPxnRanks);
ncclResult_t rcclTopoGetRecvPxnRanks(struct ncclComm* comm, int** relayRanks, int* nranks) {
  return g_rcclTopoGetRecvPxnRanks(comm, relayRanks, nranks);
}
// src/graph/search.cc: initTransportsRank asks with the switch set only. Fail-loud.
static ncclResult_t DefaultTopoRecvPxnMayRelay(struct ncclComm*, int*) {
  FailLoudUnfaked("topo_stubs", "rcclTopoRecvPxnMayRelay");
}
std::function<ncclResult_t(struct ncclComm*, int*)> g_rcclTopoRecvPxnMayRelay = DefaultTopoRecvPxnMayRelay;
ASSERT_HOOK_MATCHES_PROD(g_rcclTopoRecvPxnMayRelay, rcclTopoRecvPxnMayRelay);
ncclResult_t rcclTopoRecvPxnMayRelay(struct ncclComm* comm, int* mayRelay) {
  return g_rcclTopoRecvPxnMayRelay(comm, mayRelay);
}
// src/graph/search.cc: rank 0 asks with RCCL_PXN_RECV=1 only. Fail-loud.
static ncclResult_t DefaultTopoRecvPxnGpuSharing(struct ncclComm*, int*, int*) {
  FailLoudUnfaked("topo_stubs", "rcclTopoRecvPxnGpuSharing");
}
std::function<ncclResult_t(struct ncclComm*, int*, int*)> g_rcclTopoRecvPxnGpuSharing = DefaultTopoRecvPxnGpuSharing;
ASSERT_HOOK_MATCHES_PROD(g_rcclTopoRecvPxnGpuSharing, rcclTopoRecvPxnGpuSharing);
ncclResult_t rcclTopoRecvPxnGpuSharing(struct ncclComm* comm, int* maxProcs, int* relayRank) {
  return g_rcclTopoRecvPxnGpuSharing(comm, maxProcs, relayRank);
}
// src/graph/paths.cc: recvSetup asks only with the guard on (RCCL_PXN_RECV or RCCL_PXN_RECV_GDR_GUARD
// set), for a receive that keeps GDR without a relay. Fail-loud.
static ncclResult_t DefaultTopoRecvGdrUsable(struct ncclTopoSystem*, int, int64_t, int*) {
  FailLoudUnfaked("topo_stubs", "rcclTopoRecvGdrUsable");
}
std::function<ncclResult_t(struct ncclTopoSystem*, int, int64_t, int*)> g_rcclTopoRecvGdrUsable =
    DefaultTopoRecvGdrUsable;
ASSERT_HOOK_MATCHES_PROD(g_rcclTopoRecvGdrUsable, rcclTopoRecvGdrUsable);
ncclResult_t rcclTopoRecvGdrUsable(struct ncclTopoSystem* topo, int rank, int64_t netId, int* usable) {
  return g_rcclTopoRecvGdrUsable(topo, rank, netId, usable);
}
ncclResult_t ncclTopoGetNvbGpus(struct ncclTopoSystem* system, int rank, int* nranks, int** ranks) { ::abort(); }
ncclResult_t ncclTopoGetPxnRanks(struct ncclComm* comm, int** intermediateRanks, int* nranks) { ::abort(); }
// Controllable (was fail-loud). This is the FIRST call after initTransportsRank's MNNVL/intra-proc block, so arming it
// to fail terminates the error-injection ladder and makes :1462-1565 coverable. Default stays failure because both call
// sites (:1573, :1576) are on paths no test drives to success yet -- MICROTEST_README.md, "Adding more controllable
// seams". Records dumpXmlFile so :1573 vs :1576 is visible.
// ncclRemoteError is a SENTINEL: no init.cc path reachable from initTransportsRank produces it, so EXPECT_EQ
// on it proves execution reached a terminator rather than dying at AllGather1 or the :1554 intra-proc guard.
std::function<ncclResult_t(struct ncclComm*, struct ncclTopoSystem**, const char*)> g_ncclTopoGetSystem =
    [](struct ncclComm*, struct ncclTopoSystem**, const char*) { return ncclRemoteError; };  // rung-1 terminator
ncclResult_t ncclTopoGetSystem(struct ncclComm* comm, struct ncclTopoSystem** system, const char* dumpXmlFile) {
  return g_ncclTopoGetSystem(comm, system, dumpXmlFile);
}
ncclResult_t ncclTopoInitTunerConstants(struct ncclComm* comm) { ::abort(); }
ncclResult_t ncclTopoPathAllDirectNVLink(struct ncclTopoSystem* system, bool* allNvlinkConnected) { ::abort(); }
// Controllable (was fail-loud). :1985 writes comm->isAllNvlink, which :2037 then folds across ranks.
std::function<ncclResult_t(struct ncclTopoSystem*, int*)> g_ncclTopoPathAllNVLink =
    [](struct ncclTopoSystem*, int* allNvLink) { *allNvLink = 0; return ncclSuccess; };
ncclResult_t ncclTopoPathAllNVLink(struct ncclTopoSystem* system, int* allNvLink) {
  return g_ncclTopoPathAllNVLink(system, allNvLink);
}
ncclResult_t g_ncclTopoPrintResult = ncclSuccess;
ncclResult_t ncclTopoPrint(struct ncclTopoSystem* system) { return g_ncclTopoPrintResult; }
ncclResult_t g_ncclTopoTrimSystemResult = ncclSuccess;
ncclResult_t ncclTopoTrimSystem(struct ncclTopoSystem* system, struct ncclComm* comm) {
  return g_ncclTopoTrimSystemResult;
}
ncclResult_t ncclTopoTuneModel(struct ncclComm* comm, int minCompCap, int maxCompCap, struct ncclTopoGraph** graphs) { ::abort(); }
// Controllable (was fail-loud). Rung-4 terminator at :2213; records nc, the :2163 min that nothing on comm exposes.
ncclResult_t g_ncclTopoPostsetResult = ncclInvalidUsage;  // rung-4 terminator
int g_ncclTopoPostsetCalls = 0;
int g_ncclTopoPostsetNc = -1;
std::vector<struct ncclTopoGraph*> g_ncclTopoPostsetGraphs;
ncclResult_t ncclTopoPostset(struct ncclComm*, int*, int*, struct ncclTopoRanks**, int*,
                             struct ncclTopoGraph** graphs, struct ncclComm*, int nc) {
  g_ncclTopoPostsetCalls++;
  g_ncclTopoPostsetNc = nc;
  if (graphs) {
    g_ncclTopoPostsetGraphs.assign(graphs, graphs + NCCL_NUM_ALGORITHMS);
  }
  return g_ncclTopoPostsetResult;
}
// Controllable (was fail-loud). :1994 fills this rank's topoRanks slot in the AllGather3 payload.
std::function<ncclResult_t(struct ncclComm*, struct ncclTopoRanks*)> g_ncclTopoPreset =
    [](struct ncclComm*, struct ncclTopoRanks*) { return ncclSuccess; };
ncclResult_t ncclTopoPreset(struct ncclComm* comm, struct ncclTopoGraph* (&)[NCCL_NUM_ALGORITHMS],
                            struct ncclTopoRanks* topoRanks) {
  return g_ncclTopoPreset(comm, topoRanks);
}
// Controllable (was fail-loud). :1999, gated on uniformRanksPerHost.
ncclResult_t g_rcclCheckRomeTopoModelIdxConsensusResult = ncclSuccess;
int g_rcclCheckRomeTopoModelIdxConsensusCalls = 0;
int g_rcclRomeConsensusNranks = -1;
int g_rcclRomeConsensusIdx0 = -1;
std::string g_rcclRomeConsensusHost0;
ncclResult_t rcclCheckRomeTopoModelIdxConsensus(int nranks, std::function<int(int)> modelIdx,
                                                std::function<const char*(int)> hostname,
                                                std::function<unsigned long(int)>) {
  g_rcclCheckRomeTopoModelIdxConsensusCalls++;
  g_rcclRomeConsensusNranks = nranks;
  if (nranks > 0) {
    g_rcclRomeConsensusIdx0 = modelIdx(0);
    g_rcclRomeConsensusHost0 = hostname(0);
  }
  return g_rcclCheckRomeTopoModelIdxConsensusResult;
}

// Controllable (was fail-loud). src/graph/connect.cc; init.cc:2215, gated on comm->topo->treeDefined.
ncclResult_t g_ncclTreeBasePostsetResult = ncclSuccess;
int g_ncclTreeBasePostsetCalls = 0;
struct ncclTopoGraph* g_ncclTreeBasePostsetGraph = nullptr;
ncclResult_t ncclTreeBasePostset(struct ncclComm* comm, struct ncclTopoGraph* treeGraph) {
  g_ncclTreeBasePostsetCalls++;
  g_ncclTreeBasePostsetGraph = treeGraph;
  return g_ncclTreeBasePostsetResult;
}

static ncclResult_t DefaultTopoGetNetPropertiesSnapshot(
    struct ncclComm*, bool, struct ncclTopoNetPropertiesSnapshot**, int*) {
  FailLoudUnfaked("topo_stubs", "ncclTopoGetNetPropertiesSnapshot");
}

std::function<ncclResult_t(struct ncclComm*, bool, struct ncclTopoNetPropertiesSnapshot**, int*)>
    g_ncclTopoGetNetPropertiesSnapshot = DefaultTopoGetNetPropertiesSnapshot;
ASSERT_HOOK_MATCHES_PROD(g_ncclTopoGetNetPropertiesSnapshot, ncclTopoGetNetPropertiesSnapshot);

void ResetTopoStubs() {
  g_ncclTopoGetNetPropertiesSnapshot = DefaultTopoGetNetPropertiesSnapshot;
  g_ncclTopoGetSystem = [](struct ncclComm*, struct ncclTopoSystem**, const char*) { return ncclRemoteError; };
  g_ncclGetUserP2pLevel = [](int* level) { *level = 3; return ncclSuccess; };
  g_ncclTopoComputePathsCalls = 0;
  g_ncclTopoComputePathsFailAt = -1;
  g_ncclTopoTrimSystemResult = ncclSuccess;
  g_ncclTopoPrintResult = ncclSuccess;
  g_ncclTopoGetCpuAffinity = [](struct ncclTopoSystem*, int, ncclAffinity* a) { CPU_ZERO(a); return ncclSuccess; };
  g_ncclTopoGetCpuAffinityLastRank = -1;
  g_ncclTopoComputeP2pChannelsPerPeerResult = ncclTimeout;
  g_ncclTopoGetMinNetBw = [](struct ncclTopoSystem*, int, float* bw) { *bw = 0.0f; return ncclSuccess; };
  g_ncclTopoGetLocalNetCountByBw = [](struct ncclTopoSystem*, int, int* count, float* bw) {
    *count = 0;
    *bw = 0.0f;
    return ncclSuccess;
  };
  g_ncclTopoGetLocalNet = DefaultTopoGetLocalNet;
  g_ncclTopoGetLocalGinDevs = DefaultTopoGetLocalGinDevs;
  g_ncclTopoGetNvsCount = DefaultTopoGetNvsCount;
  g_ncclTopoPathAllNVLink = [](struct ncclTopoSystem*, int* allNvLink) { *allNvLink = 0; return ncclSuccess; };
  g_ncclTopoPreset = [](struct ncclComm*, struct ncclTopoRanks*) { return ncclSuccess; };
  g_rcclCheckRomeTopoModelIdxConsensusResult = ncclSuccess;
  g_rcclCheckRomeTopoModelIdxConsensusCalls = 0;
  g_rcclRomeConsensusNranks = -1;
  g_rcclRomeConsensusIdx0 = -1;
  g_rcclRomeConsensusHost0.clear();
  g_ncclTreeBasePostsetResult = ncclSuccess;
  g_ncclTreeBasePostsetCalls = 0;
  g_ncclTreeBasePostsetGraph = nullptr;
  g_ncclTopoPostsetResult = ncclInvalidUsage;
  g_ncclTopoPostsetCalls = 0;
  g_ncclTopoPostsetGraphs.clear();
  g_ncclTopoPostsetNc = -1;
  g_ncclTopoGetNetDev = DefaultTopoGetNetDev;
  g_ncclTopoGetIntraNetDev = DefaultTopoGetIntraNetDev;
  g_ncclTopoCheckGdr = DefaultTopoCheckGdr;
  g_ncclTopoNeedFlush = DefaultTopoNeedFlush;
  g_rcclTopoGetRecvPxnRank = DefaultTopoGetRecvPxnRank;
  g_rcclTopoGetRecvPxnRanks = DefaultTopoGetRecvPxnRanks;
  g_rcclTopoRecvPxnMayRelay = DefaultTopoRecvPxnMayRelay;
  g_rcclTopoRecvPxnGpuSharing = DefaultTopoRecvPxnGpuSharing;
  g_rcclTopoRecvGdrUsable = DefaultTopoRecvGdrUsable;
}
