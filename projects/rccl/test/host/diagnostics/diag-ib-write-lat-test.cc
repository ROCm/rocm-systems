/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only microtests for src/diagnostics/rccl_ib_diag.cc (the memory passes and the ib_write_lat check),
 * #include-d via DIAG_RCCL_IB_DIAG_CC_PATH to reach its file-static helpers. Peers are simulated through the bootstrap
 * seams; no test spawns ib_write_lat, and ncclDiagRunIbWriteBw is a fake.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "../../common/LogCapture.hpp"
#include "alloc.h"
#include "bootstrap.h"
#include "comm.h"
#include "debug.h"
#include "diagnostics.h"
#include "diagnostics_log.h"
#include "fakes/dev_runtime_micro_fakes.h"
#include "fakes/diagnostics_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/libc_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/param_redirect.h"
#include "fakes/topo_stubs.h"
#include "graph.h"
#include "os.h"
#include "transport.h"
#include "utils.h"

using RcclUnitTesting::CaptureStdout;

static uint64_t DefaultLatClockNano() { return clockNano(); }
static std::function<uint64_t()> g_latClockNano = DefaultLatClockNano;

#include "fakes/libc_seam.h"
#define clockNano() g_latClockNano()

#include DIAG_RCCL_IB_DIAG_CC_PATH

#undef clockNano
#include "fakes/libc_seam_undef.h"

NCCL_PARAM(DiagIbBwTimeout, "DIAGNOSTICS_IB_BW_TIMEOUT", 5);

static std::function<void(ncclComm*)> g_latBwRun;
void ncclDiagRunIbWriteBw(ncclComm* comm) { g_latBwRun(comm); }

namespace {

using namespace ibLat;

constexpr uint64_t kCommHash = 0x1234abcdULL;
constexpr uintptr_t kBootstrapBits = 0xb007;
constexpr int kCudaDev = 3;
constexpr int kNvmlBase = 20;
constexpr int kNetDevices = 4;
constexpr int kNetDev = 2;
constexpr int kPhysPort = 1;
constexpr double kTypical = 3.50;
constexpr char kSelfHost[] = "nodeA0";
constexpr char kHelp[] = "Usage:\n  --use_rocm=<rocm device id>\n  --use_rocm_dmabuf Use ROCm DMA-BUF\n";
constexpr char kClientOutput[] =
    "---------------------------------------------------------------------------------------\n"
    " #bytes #iterations    t_min[usec]    t_max[usec]  t_typical[usec]    t_avg[usec]    t_stdev[usec]   99% "
    "percentile[usec]   99.9% percentile[usec]\n"
    " 64       1000          2.24           7.60         3.50     \t       3.91        \t0.30   \t\t6.72    \t\t7.12\n"
    "---------------------------------------------------------------------------------------\n";
constexpr char kServerOutput[] = "****\n* Waiting for client to connect... *\n****\n";
constexpr char kGpuFlags[] = " --use_rocm=3 --use_rocm_dmabuf";
constexpr char kMemoryEnv[] = "RCCL_DIAGNOSTICS_IB_MEMORY";
constexpr char kTimeoutEnv[] = "DIAGNOSTICS_IB_BW_TIMEOUT";  // NCCL_PARAM names carry no prefix

std::string DiagLine(const std::string& body) {
  diagLogInit();
  return std::string(diagLogHost) + ":" + std::to_string(diagLogPid) + " " + body + "\n";
}

std::string LatInfoLine(const std::string& body) {
  return DiagLine("NCCL DIAG [INFO] net lat: " + body + " in comm 0x1234abcd");
}

std::string SysPath(const char* name) { return std::string("/sys/class/infiniband/") + name; }

template <typename T>
std::string Bytes(const T& value) {
  return std::string(reinterpret_cast<const char*>(&value), sizeof(value));
}

LatInfo Info(const char* host, const char* device, bool gpu = true, bool dmabuf = true) {
  LatInfo info{};
  info.port = kPhysPort;
  info.gpu = gpu;
  info.dmabuf = dmabuf;
  std::snprintf(info.hostname, sizeof(info.hostname), "%s", host);
  std::snprintf(info.device, sizeof(info.device), "%s", device);
  return info;
}

int Port(int serverRank) {
  return IB_LAT_PORT_BASE + static_cast<unsigned int>(kCommHash + kNvmlBase + serverRank) % IB_LAT_PORT_SPAN;
}

std::string Command(const char* device, int port, const char* memory, const char* serverHost, int ibPort = 1) {
  std::string command = "ib_write_lat -d " + std::string(device) + " -i " + std::to_string(ibPort) + " -s 64 -p " +
                        std::to_string(port) + " -n 1000" + memory;
  if (serverHost != nullptr) {
    command += std::string(" ") + serverHost;
  }
  return command;
}

std::function<ncclResult_t(int*)> g_latNetDevices;
std::function<ncclResult_t(int, ncclNetProperties_t*)> g_latNetGetProperties;
ncclResult_t LatNetDevices(int* count) { return g_latNetDevices(count); }
ncclResult_t LatNetGetProperties(int dev, ncclNetProperties_t* props) { return g_latNetGetProperties(dev, props); }

// One bootstrap point-to-point call, in issue order: 'S' send or 'R' recv, with the bytes that crossed.
struct LatMsg {
  char kind;
  int peer;
  int tag;
  std::string bytes;
};

constexpr int kSync = IB_LAT_PAIR_SYNC_TAG;
constexpr int kReady = IB_LAT_SERVER_READY_TAG;

bool operator==(const LatMsg& a, const LatMsg& b) {
  return a.kind == b.kind && a.peer == b.peer && a.tag == b.tag && a.bytes == b.bytes;
}

std::ostream& operator<<(std::ostream& os, const LatMsg& m) {
  os << m.kind << " peer=" << m.peer << " tag=" << std::hex << m.tag << " bytes=";
  for (unsigned char byte : m.bytes) {
    os << std::setw(2) << std::setfill('0') << static_cast<int>(byte);
  }
  return os << std::setfill(' ') << std::dec;
}

class DiagIbWriteLatMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    diagLogInit();
    InstallHooks();
  }

  void InstallHooks() {
    net_.name = "IB";
    net_.devices = LatNetDevices;
    net_.getProperties = LatNetGetProperties;
    g_latNetDevices = [this](int* count) {
      *count = kNetDevices;
      return scene_.devicesResult;
    };
    g_latNetGetProperties = [this](int dev, ncclNetProperties_t* props) {
      propsDev_ = dev;
      props->name = const_cast<char*>(scene_.propName);
      props->port = kPhysPort;
      return scene_.propsResult;
    };
    g_gethostname = [](char* name, size_t len) {
      std::snprintf(name, len, "%s", kSelfHost);
      return 0;
    };
    g_access = [this](const char* path, int mode) {
      EXPECT_EQ(mode, F_OK);
      if (std::find(sysfs_.begin(), sysfs_.end(), path) != sysfs_.end()) {
        return 0;
      }
      errno = ENOENT;
      return -1;
    };
    g_ncclTopoGetLocalNet = [this](ncclTopoSystem* system, int rank, int channelId, int64_t* id, int* dev) {
      EXPECT_EQ(system, comm_->topo);
      EXPECT_EQ(rank, comm_->rank);
      EXPECT_EQ(channelId, 0);
      EXPECT_EQ(id, nullptr);
      *dev = scene_.localNetDev;
      return scene_.localNetResult;
    };
    g_ncclDiagChildRun = [this](const char* command, int timeoutSec, char* output, int outputSize, bool* truncated) {
      EXPECT_EQ(timeoutSec, IB_LAT_TIMEOUT_SEC);
      EXPECT_EQ(outputSize, IB_LAT_TOOL_OUTPUT_BYTES);
      const bool probe = std::string(command) == "ib_write_lat --help";
      if (!probe) {
        clientCommands_.push_back(command);
      }
      DeliverChildOutput(probe ? help_ : clientOutput_, output, outputSize, nullptr, nullptr, truncated);
      return probe ? scene_.probeExit : clientExit_;
    };
    g_ncclDiagChildRunStream = [this](const char* command, int timeoutSec, char* output, int outputSize,
                                      ncclDiagChildLineFn onLine, void* ctx, bool* truncated) {
      EXPECT_EQ(timeoutSec, IB_LAT_TIMEOUT_SEC);
      EXPECT_EQ(output, nullptr);
      EXPECT_EQ(outputSize, 0);
      serverCommands_.push_back(command);
      DeliverChildOutput(serverOutput_, output, outputSize, onLine, ctx, truncated);
      return serverExit_;
    };
    g_devrBootstrapSend = [this](void* bs, int peer, int tag, void* data, int size) {
      EXPECT_EQ(bs, comm_->bootstrap);
      log_.push_back({'S', peer, tag, std::string(static_cast<const char*>(data), size)});
      return sendFailTag_ == tag ? ncclRemoteError : ncclSuccess;
    };
    g_devrBootstrapRecv = [this](void* bs, int peer, int tag, void* data, int size) {
      EXPECT_EQ(bs, comm_->bootstrap);
      std::deque<std::string>& queue = inbox_[tag];
      if (queue.empty()) {
        log_.push_back({'R', peer, tag, ""});
        return ncclRemoteError;
      }
      EXPECT_EQ(queue.front().size(), static_cast<std::size_t>(size));
      std::memcpy(data, queue.front().data(), std::min<std::size_t>(size, queue.front().size()));
      log_.push_back({'R', peer, tag, queue.front()});
      queue.pop_front();
      return ncclSuccess;
    };
    g_devrBootstrapAllGather = [this](void* bs, void* buf, int size) { return AllGather(bs, buf, size); };
    g_loadParam = [this](const char* env, int64_t deftVal) {
      auto it = params_.find(env);
      return it == params_.end() ? deftVal : it->second;
    };
    g_latBwRun = [this](ncclComm* comm) {
      EXPECT_EQ(comm, comm_.get());
      bwRuns_.push_back(rcclDiagIbBwMemory);
      EXPECT_TRUE(serverCommands_.empty() && clientCommands_.empty()) << "bandwidth runs before latency";
    };
  }

  void TearDown() override {
    g_latClockNano = DefaultLatClockNano;
    g_latNetDevices = nullptr;
    g_latNetGetProperties = nullptr;
    g_latBwRun = nullptr;
    ResetDevRuntimeMicroFakes();
    ResetHipFakes();
    ResetNcclFakes();
    ResetDiagnosticsFakes();
    ResetLibcFakes();
    ResetTopoStubs();
  }

  // Gathers the scripted peers around this rank's slot, which is recorded rather than overwritten.
  ncclResult_t AllGather(void* bs, void* buf, int size) {
    EXPECT_EQ(bs, comm_->bootstrap);
    if (++gathers_ == gatherFailAt_) {
      return ncclRemoteError;
    }
    const int self = comm_->rank;
    if (size == static_cast<int>(sizeof(LatInfo))) {
      LatInfo* slots = static_cast<LatInfo*>(buf);
      selfInfo_ = slots[self];
      for (int r = 0; r < comm_->nRanks; r++) {
        if (r != self) {
          slots[r] = info_[r];
        }
      }
    } else if (size == static_cast<int>(sizeof(int))) {
      int* slots = static_cast<int*>(buf);
      for (int r = 0; r < comm_->nRanks; r++) {
        if (r != self) {
          slots[r] = slots[self];
        }
      }
    } else if (size == static_cast<int>(sizeof(bool))) {
      bool* slots = static_cast<bool*>(buf);
      myVotes_.push_back(slots[self]);
      for (int r = 0; r < comm_->nRanks; r++) {
        if (r != self) {
          slots[r] = r != peerVetoRank_;
        }
      }
    } else if (size == static_cast<int>(sizeof(RankLatency))) {
      RankLatency* slots = static_cast<RankLatency*>(buf);
      selfLat_.push_back(slots[self]);
      for (int r = 0; r < comm_->nRanks; r++) {
        if (r != self) {
          slots[r] = lat_[r];
        }
      }
    } else {
      ADD_FAILURE() << "unexpected allgather size " << size;
    }
    return ncclSuccess;
  }

  // nodes[n] lists node n's ranks in local-rank order; rank r has nvmlDev kNvmlBase + r.
  void BuildComm(int rank, std::vector<std::vector<int>> nodes) {
    comm_ = std::make_unique<ncclComm>();
    nodes_ = std::move(nodes);
    int nRanks = 0;
    for (const std::vector<int>& node : nodes_) {
      nRanks += static_cast<int>(node.size());
    }
    peers_.assign(nRanks, ncclPeerInfo{});
    nodeRanks_.assign(nodes_.size(), ncclNodeRanks{});
    for (std::size_t n = 0; n < nodes_.size(); n++) {
      nodeRanks_[n].localRanks = static_cast<int>(nodes_[n].size());
      nodeRanks_[n].localRankToRank = nodes_[n].data();
      for (int r : nodes_[n]) {
        peers_[r].nvmlDev = kNvmlBase + r;
        if (r == rank) {
          comm_->node = static_cast<int>(n);
        }
      }
    }
    info_.assign(nRanks, LatInfo{});
    lat_.assign(nRanks, RankLatency{-1, -1});
    comm_->rank = rank;
    comm_->nRanks = nRanks;
    comm_->nNodes = static_cast<int>(nodes_.size());
    comm_->nodeRanks = nodeRanks_.data();
    comm_->peerInfo = peers_.data();
    comm_->commHash = kCommHash;
    comm_->cudaDev = kCudaDev;
    comm_->dmaBufSupport = true;
    comm_->bootstrap = reinterpret_cast<void*>(kBootstrapBits);
    comm_->ncclNet = &net_;
    comm_->topo = reinterpret_cast<ncclTopoSystem*>(&topoStorage_);
    comm_->nChannels = 2;
  }

  void SetDevices(const std::vector<const char*>& devices) {
    for (std::size_t r = 0; r < devices.size(); r++) {
      info_[r] = Info(("host" + std::to_string(r)).c_str(), devices[r]);
    }
  }

  // Rank 0 on node A pairs with rank 2 on node B over mlx5_0 in both phases.
  void BuildTwoNodePair(int rank) {
    BuildComm(rank, {{0, 1}, {2, 3}});
    info_[0] = Info(kSelfHost, "mlx5_0");
    info_[1] = Info("nodeA1", "mlx5_1");
    info_[2] = Info("nodeB0", "mlx5_0");
    info_[3] = Info("nodeB1", "mlx5_1");
  }

  void ResetPairScene(int rank) {
    InstallHooks();
    scene_ = DiscoverScene();
    BuildTwoNodePair(rank);
    inbox_.clear();
    log_.clear();
    clientCommands_.clear();
    serverCommands_.clear();
    clientOutput_ = kClientOutput;
    clientExit_ = 0;
    serverOutput_ = kServerOutput;
    serverExit_ = 0;
    myVotes_.clear();
    selfLat_.clear();
    gathers_ = 0;
    gatherFailAt_ = 0;
    params_.clear();
    sendFailTag_ = 0;
    peerVetoRank_ = -1;
    bwRuns_.clear();
  }

  double RunPair(int serverRank, int clientRank, bool cross, std::string* out,
                 rcclDiagIbMemory pass = rcclDiagIbMemoryAuto) {
    double sample = -9;
    *out = CaptureStdout([&] { sample = runPair(comm_.get(), info_.data(), serverRank, clientRank, cross, pass); });
    return sample;
  }

  bool RunSchedule(bool useCrossNic, bool allPairsRanPoison) {
    std::unique_ptr<bool[]> votes = std::make_unique<bool[]>(comm_->nRanks);
    result_ = {7, 7};
    allPairsRan_ = allPairsRanPoison;
    return runSchedule(comm_.get(), info_.data(), votes.get(), useCrossNic, rcclDiagIbMemoryAuto, result_,
                       allPairsRan_);
  }

  std::string Report(const RankLatency* latency, bool cross, bool complete,
                     rcclDiagIbMemory pass = rcclDiagIbMemoryAuto) {
    return CaptureStdout([&] { reportStats(comm_.get(), info_.data(), latency, cross, complete, pass); });
  }

  std::string PairLine(const char* mode, int serverRank, int clientRank, const std::string& tail) {
    const LatInfo& server = info_[serverRank];
    const LatInfo& client = info_[clientRank];
    return LatInfoLine(std::string("mode=") + mode + " server_rank=" + std::to_string(serverRank) +
                       " server_host=" + server.hostname + " server_device=" + server.device +
                       " client_rank=" + std::to_string(clientRank) + " client_host=" + client.hostname +
                       " client_device=" + client.device + " " + tail);
  }

  bool FindPair(int phase, bool cross, int* serverRank, int* clientRank) {
    *serverRank = -7;
    *clientRank = -7;
    return findPair(comm_.get(), info_.data(), phase, cross, *serverRank, *clientRank);
  }

  void PlaceRank(int rank) {
    comm_->rank = rank;
    for (std::size_t n = 0; n < nodes_.size(); n++) {
      if (std::find(nodes_[n].begin(), nodes_[n].end(), rank) != nodes_[n].end()) {
        comm_->node = static_cast<int>(n);
      }
    }
  }

  int Discover(LatInfo* local) {
    std::memset(local, 0x5a, sizeof(*local));
    return discoverLocal(comm_.get(), local);
  }

  std::string Run() {
    return CaptureStdout([&] { rcclDiagRunNet(comm_.get()); });
  }

  std::unique_ptr<ncclComm> comm_;
  std::vector<std::vector<int>> nodes_;
  std::vector<ncclPeerInfo> peers_;
  std::vector<ncclNodeRanks> nodeRanks_;
  std::vector<LatInfo> info_;
  std::vector<RankLatency> lat_;
  int topoStorage_ = 0;
  ncclNet_t net_{};
  int propsDev_ = -1;
  struct DiscoverScene {
    const char* propName = "mlx5_0";
    ncclResult_t devicesResult = ncclSuccess;
    ncclResult_t propsResult = ncclSuccess;
    int localNetDev = kNetDev;
    ncclResult_t localNetResult = ncclSuccess;
    int probeExit = 0;
  } scene_;
  std::vector<std::string> sysfs_ = {SysPath("mlx5_0"), SysPath("mlx5_1")};
  std::string help_ = kHelp;
  std::string clientOutput_ = kClientOutput;
  int clientExit_ = 0;
  std::string serverOutput_ = kServerOutput;
  int serverExit_ = 0;
  std::vector<std::string> clientCommands_;
  std::vector<std::string> serverCommands_;
  std::vector<LatMsg> log_;
  std::map<int, std::deque<std::string>> inbox_;
  int sendFailTag_ = 0;
  // Allgathers per Run(), in order: 1 the memory selection, 2 rankInfo, 3-4 the per-phase votes, 5 the closing
  // vote, 6 the summary; each extra memory pass repeats 3-6.
  int gathers_ = 0;
  int gatherFailAt_ = 0;
  int peerVetoRank_ = -1;
  LatInfo selfInfo_{};
  std::vector<bool> myVotes_;
  std::vector<RankLatency> selfLat_;
  std::map<std::string, int64_t> params_;
  RankLatency result_{7, 7};
  bool allPairsRan_ = false;
  std::vector<rcclDiagIbMemory> bwRuns_;
};

TEST_F(DiagIbWriteLatMicrotest, FindPair_UsesTheBandwidthPairing) {
  int server, client;
  BuildComm(0, {{2, 0, 3, 1}, {5, 7, 4, 6}});
  SetDevices({"A", "B", "A", "B", "B", "A", "A", "B"});
  ASSERT_TRUE(FindPair(0, false, &server, &client));
  EXPECT_EQ(server, 0);
  EXPECT_EQ(client, 6);
  ASSERT_TRUE(FindPair(1, false, &server, &client));
  EXPECT_EQ(server, 6);
  EXPECT_EQ(client, 0);
  ASSERT_TRUE(FindPair(0, true, &server, &client));
  EXPECT_EQ(server, 0);
  EXPECT_EQ(client, 4);
  PlaceRank(5);
  ASSERT_TRUE(FindPair(0, true, &server, &client));
  EXPECT_EQ(server, 3);
  EXPECT_EQ(client, 5);
  BuildComm(2, {{0}, {1}, {2}});
  SetDevices({"A", "A", "A"});
  EXPECT_FALSE(FindPair(0, false, &server, &client));
  BuildComm(0, {{0, 1}, {2, 3}});
  SetDevices({"A", "A", "A", "A"});
  EXPECT_FALSE(FindPair(0, true, &server, &client));
}

TEST_F(DiagIbWriteLatMicrotest, Helpers_ToolFailurePluginAndDeviceName) {
  EXPECT_EQ(toolFailure(0), nullptr);
  EXPECT_STREQ(toolFailure(124), "tool run timed out");
  EXPECT_STREQ(toolFailure(127), "tool missing");
  EXPECT_STREQ(toolFailure(1), "tool run failed");
  for (const char* name : {"IB", "IBext_v8", "IB SHARP", "SPCX", "NCCL RDMA Plugin", "IB-CAST"}) {
    EXPECT_TRUE(pluginSupportsIb(name)) << name;
  }
  for (const char* name : {"", "IBX", "Socket", "ib", "IB-CASTX"}) {
    EXPECT_FALSE(pluginSupportsIb(name)) << name;
  }
  EXPECT_FALSE(pluginSupportsIb(nullptr));
  char out[IB_LAT_NAME_SIZE];
  EXPECT_TRUE(resolveDeviceName("mlx5_1+mlx5_0", out));
  EXPECT_STREQ(out, "mlx5_1");
  EXPECT_TRUE(resolveDeviceName("mlx5_0_dma", out));
  EXPECT_STREQ(out, "mlx5_0");
  EXPECT_FALSE(resolveDeviceName("mlx5_9_dma", out));
  EXPECT_FALSE(resolveDeviceName("+mlx5_0", out));
  EXPECT_FALSE(resolveDeviceName("_dma", out));
  EXPECT_FALSE(resolveDeviceName(nullptr, out));
  const std::string tooLong(IB_LAT_NAME_SIZE, 'n');
  sysfs_.push_back(SysPath(tooLong.c_str()));
  EXPECT_FALSE(resolveDeviceName(tooLong.c_str(), out));
  BuildComm(0, {{0}, {1}});
  comm_->commHash = 0x100000000ULL + 19995;
  EXPECT_EQ(benchmarkPort(comm_.get(), 7), 10002);
}

TEST_F(DiagIbWriteLatMicrotest, DiscoverLocal_RecordsHostChannelZeroDeviceAndGpuSupport) {
  BuildComm(1, {{0, 1}, {2, 3}});
  scene_.propName = "mlx5_1_dma+mlx5_0";
  LatInfo local;
  EXPECT_EQ(Discover(&local), kSetupOk);
  EXPECT_STREQ(local.hostname, kSelfHost);
  EXPECT_STREQ(local.device, "mlx5_1");
  EXPECT_EQ(local.port, kPhysPort);
  EXPECT_TRUE(local.gpu);
  EXPECT_TRUE(local.dmabuf);
  EXPECT_EQ(propsDev_, kNetDev);
  comm_->dmaBufSupport = false;
  EXPECT_EQ(Discover(&local), kSetupOk);
  EXPECT_TRUE(local.gpu);
  EXPECT_FALSE(local.dmabuf);
  comm_->cudaDev = -1;
  EXPECT_EQ(Discover(&local), kSetupOk);
  EXPECT_FALSE(local.gpu);
  comm_->cudaDev = 0;
  help_ = "  --use_cuda=<id>\n  --use_cuda_dmabuf\n";
  EXPECT_EQ(Discover(&local), kSetupOk);
  EXPECT_FALSE(local.gpu);
  EXPECT_FALSE(local.dmabuf);
  net_.name = "IB-CAST";
  EXPECT_EQ(Discover(&local), kSetupOk);
}

TEST_F(DiagIbWriteLatMicrotest, DiscoverLocal_EachSetupFailureNamesItsReason) {
  struct Case {
    std::function<void()> arm;
    int issue;
  };
  const std::vector<Case> cases = {
      {[] { g_gethostname = [](char*, size_t) { return -1; }; }, kNoHostname},
      {[this] { scene_.probeExit = 127; }, kToolMissing},
      {[this] { scene_.probeExit = 124; }, kProbeTimeout},
      {[this] { comm_->ncclNet = nullptr; }, kNotIbPlugin},
      {[this] { net_.name = "Socket"; }, kNotIbPlugin},
      {[this] { scene_.devicesResult = ncclSystemError; }, kNoNetDevices},
      {[] {
         g_latNetDevices = [](int* count) {
           *count = 0;
           return ncclSuccess;
         };
       },
       kNoNetDevices},
      {[this] { comm_->topo = nullptr; }, kNoNetDevices},
      {[this] { comm_->nChannels = 0; }, kNoChannels},
      {[this] { scene_.localNetResult = ncclInternalError; }, kNoLocalNet},
      {[this] { scene_.localNetDev = -1; }, kNoNetDevices},
      {[this] { scene_.localNetDev = kNetDevices; }, kNoNetDevices},
      {[this] { scene_.propsResult = ncclSystemError; }, kNoDeviceProperties},
      {[this] { scene_.propName = "mlx5_7"; }, kUnknownDevice},
  };
  for (std::size_t i = 0; i < cases.size(); i++) {
    SCOPED_TRACE(i);
    InstallHooks();
    BuildComm(0, {{0}, {1}});
    scene_ = DiscoverScene();
    cases[i].arm();
    LatInfo local;
    std::string out = CaptureStdout([&] { EXPECT_EQ(Discover(&local), cases[i].issue); });
    EXPECT_EQ(out, "");
  }
  // A probe that fails for another reason still runs from what it printed, as in ib_write_bw.
  ResetPairScene(0);
  scene_.probeExit = 1;
  LatInfo local;
  EXPECT_EQ(Discover(&local), kSetupOk);
  EXPECT_TRUE(local.gpu);
}

TEST_F(DiagIbWriteLatMicrotest, BuildCommand_GpuFlagsOnlyForGpuMemoryAndClientAppendsHost) {
  const LatInfo local = Info("me", "mlx5_1");
  const LatInfo server = Info("srv", "mlx5_0");
  char out[IB_LAT_COMMAND_BYTES];
  const std::string fits = "ib_write_lat -d mlx5_1 -i 1 -s 64 -p 12345 -n 1000";
  ASSERT_TRUE(buildCommand(out, sizeof(out), true, local, server, false, false, 5, 12345));
  EXPECT_EQ(out, fits);
  ASSERT_TRUE(buildCommand(out, sizeof(out), false, local, server, false, true, 5, 12345));
  EXPECT_EQ(out, fits + " srv");
  ASSERT_TRUE(buildCommand(out, sizeof(out), false, local, server, true, false, 5, 12345));
  EXPECT_EQ(out, fits + " --use_rocm=5 srv");
  ASSERT_TRUE(buildCommand(out, sizeof(out), true, local, server, true, true, 5, 12345));
  EXPECT_EQ(out, fits + " --use_rocm=5 --use_rocm_dmabuf");
  EXPECT_TRUE(buildCommand(out, static_cast<int>(fits.size()) + 1, true, local, server, false, false, 5, 12345));
  EXPECT_FALSE(buildCommand(out, static_cast<int>(fits.size()), true, local, server, false, false, 5, 12345));
  EXPECT_FALSE(buildCommand(out, static_cast<int>(fits.size()) + 4, false, local, server, false, false, 5, 12345));
  EXPECT_TRUE(buildCommand(out, static_cast<int>(fits.size()) + 5, false, local, server, false, false, 5, 12345));
  for (const char* name : {"srv;id", "$(reboot)", "-oX", ""}) {
    EXPECT_FALSE(buildCommand(out, sizeof(out), false, local, Info(name, "mlx5_0"), false, false, 5, 12345)) << name;
    EXPECT_FALSE(buildCommand(out, sizeof(out), true, Info("me", name), server, false, false, 5, 12345)) << name;
  }
  // The server form does not use the server hostname.
  EXPECT_TRUE(buildCommand(out, sizeof(out), true, local, Info("srv;id", "mlx5_0"), false, false, 5, 12345));
}

TEST_F(DiagIbWriteLatMicrotest, ParseLatency_TakesTypicalFromOne64ByteRow) {
  double typical = -5;
  EXPECT_TRUE(parseLatency(kClientOutput, typical));
  EXPECT_DOUBLE_EQ(typical, kTypical);
  EXPECT_TRUE(parseLatency("64 1000 2 9 nan\n64 1000 2 9 4\n", typical));
  EXPECT_DOUBLE_EQ(typical, 4);
  for (const char* bad : {"", "64 1000 2 9\n4 5 6\n", "65 1000 2 9 4", "64 999 2 9 4", "64 1000 4 7 3",
                          "64 1000 -1 7 3", "64 1000 2 3 4", "64 1000 0 0 0", "64 1000 inf inf inf"}) {
    EXPECT_FALSE(parseLatency(bad, typical)) << bad;
  }
  EXPECT_FALSE(parseLatency(nullptr, typical));
  std::string longRow(300, ' ');
  longRow += "64 1000 2 9 4";
  EXPECT_FALSE(parseLatency(longRow.c_str(), typical));
}

TEST_F(DiagIbWriteLatMicrotest, ReportStats_ListsSlowRanksOnlyAndIncompleteIsInfo) {
  BuildTwoNodePair(0);
  const RankLatency latency[4] = {{3.0, -1}, {2.0, -1}, {3.0, -1}, {5.0, -1}};
  EXPECT_EQ(Report(latency, false, true),
            LatInfoLine("2.00/3.00/5.00 us min/median/max same-nic 64 B write latency (across 4 ranks)") +
                LatInfoLine("same-nic rank 3 (nodeB1): 5.00 us, >30% above median 3.00 us"));
  const RankLatency even[4] = {{3.0, 4.0}, {3.0, -1}, {3.0, 4.0}, {3.0, 4.0}};
  EXPECT_EQ(Report(even, false, true), DiagLine("NCCL DIAG [OK] net lat: 3.00/3.00/3.00 us min/median/max same-nic "
                                                "64 B write latency (across 4 ranks) in comm 0x1234abcd"));
  EXPECT_EQ(Report(even, true, false, rcclDiagIbMemoryGpu),
            LatInfoLine("4.00/4.00/4.00 us min/median/max cross-nic gpu 64 B write latency (across 3 ranks)"));
  const RankLatency none[4] = {{-1, -1}, {-1, -1}, {-1, -1}, {-1, -1}};
  EXPECT_EQ(Report(none, false, false), "");
  PlaceRank(2);
  EXPECT_EQ(Report(latency, false, true), "");
}

TEST_F(DiagIbWriteLatMicrotest, ReportStats_CapsOutlierLines) {
  std::vector<int> nodeA, nodeB;
  for (int r = 0; r < 24; r++) {
    (r < 12 ? nodeA : nodeB).push_back(r);
  }
  BuildComm(0, {nodeA, nodeB});
  std::vector<RankLatency> latency(24, RankLatency{2.0, -1});
  for (int r = 0; r < 24; r++) {
    info_[r] = Info(("h" + std::to_string(r)).c_str(), "mlx5_0");
  }
  for (int r = 14; r < 24; r++) {
    latency[r].direct = 9.0;
  }
  const std::string out = Report(latency.data(), false, true);
  EXPECT_EQ(std::count(out.begin(), out.end(), '\n'), 1 + IB_LAT_OUTLIER_REPORT_MAX + 1);
  EXPECT_NE(out.find(LatInfoLine("same-nic: 2 more ranks >30% above median")), std::string::npos) << out;
}

TEST_F(DiagIbWriteLatMicrotest, RunPair_ServerRunsHostMemoryAndReturnsTheClientValue) {
  BuildTwoNodePair(0);
  inbox_[kSync] = {Bytes(kTypical)};
  std::string out;
  EXPECT_DOUBLE_EQ(RunPair(0, 2, false, &out), kTypical);
  EXPECT_EQ(out, "");
  EXPECT_EQ(serverCommands_, (std::vector<std::string>{Command("mlx5_0", Port(0), "", nullptr)}));
  EXPECT_EQ(log_,
            (std::vector<LatMsg>{
                {'S', 2, kReady, Bytes(true)}, {'R', 2, kSync, Bytes(kTypical)}, {'S', 2, kSync, Bytes(kTypical)}}));
  ResetPairScene(0);
  inbox_[kSync] = {Bytes(kTypical)};
  EXPECT_DOUBLE_EQ(RunPair(0, 2, false, &out, rcclDiagIbMemoryHost), kTypical);
  EXPECT_EQ(serverCommands_, (std::vector<std::string>{Command("mlx5_0", Port(0), "", nullptr)}));
}

TEST_F(DiagIbWriteLatMicrotest, RunPair_ClientSendsTheTypicalValue) {
  BuildTwoNodePair(2);
  inbox_[kReady] = {Bytes(true)};
  inbox_[kSync] = {Bytes(kTypical)};
  std::string out;
  EXPECT_DOUBLE_EQ(RunPair(0, 2, false, &out), kTypical);
  EXPECT_EQ(out, "");
  EXPECT_EQ(clientCommands_, (std::vector<std::string>{Command("mlx5_0", Port(0), "", kSelfHost)}));
  EXPECT_EQ(log_,
            (std::vector<LatMsg>{
                {'R', 0, kReady, Bytes(true)}, {'S', 0, kSync, Bytes(kTypical)}, {'R', 0, kSync, Bytes(kTypical)}}));
}

TEST_F(DiagIbWriteLatMicrotest, RunPair_GpuMemoryAddsTheFlagsOrFailsWithoutSupport) {
  BuildTwoNodePair(2);
  inbox_[kReady] = {Bytes(true)};
  inbox_[kSync] = {Bytes(kTypical)};
  std::string out;
  EXPECT_DOUBLE_EQ(RunPair(0, 2, false, &out, rcclDiagIbMemoryGpu), kTypical);
  EXPECT_EQ(clientCommands_, (std::vector<std::string>{Command("mlx5_0", Port(0), kGpuFlags, kSelfHost)}));
  ResetPairScene(0);
  info_[2].dmabuf = false;
  inbox_[kSync] = {Bytes(kTypical)};
  EXPECT_DOUBLE_EQ(RunPair(0, 2, false, &out, rcclDiagIbMemoryGpu), kTypical);
  EXPECT_EQ(serverCommands_, (std::vector<std::string>{Command("mlx5_0", Port(0), " --use_rocm=3", nullptr)}));
  for (int unsupported : {0, 2}) {
    SCOPED_TRACE(unsupported);
    ResetPairScene(0);
    info_[unsupported].gpu = false;
    inbox_[kSync] = {Bytes(kTypical)};
    EXPECT_DOUBLE_EQ(RunPair(0, 2, false, &out, rcclDiagIbMemoryGpu), -1);
    EXPECT_EQ(out, PairLine("same", 0, 2, "memory=host GPU memory not supported by perftest"));
    EXPECT_TRUE(serverCommands_.empty());
    EXPECT_EQ(log_.front(), (LatMsg{'S', 2, kReady, Bytes(false)}));
    EXPECT_EQ(log_.back(), (LatMsg{'S', 2, kSync, Bytes(-1.0)}));
  }
}

TEST_F(DiagIbWriteLatMicrotest, RunPair_ServerFailureDropsTheClientSample) {
  BuildTwoNodePair(0);
  serverExit_ = 124;
  inbox_[kSync] = {Bytes(kTypical)};
  std::string out;
  EXPECT_DOUBLE_EQ(RunPair(0, 2, true, &out), -1);
  EXPECT_EQ(out, PairLine("cross", 0, 2, "memory=host tool run timed out"));
  EXPECT_EQ(log_, (std::vector<LatMsg>{
                      {'S', 2, kReady, Bytes(true)}, {'R', 2, kSync, Bytes(kTypical)}, {'S', 2, kSync, Bytes(-1.0)}}));
  ResetPairScene(0);
  serverOutput_ = "";
  serverExit_ = 42;
  inbox_[kSync] = {Bytes(-1.0)};
  EXPECT_DOUBLE_EQ(RunPair(0, 2, false, &out), -1);
  EXPECT_EQ(out, PairLine("same", 0, 2, "memory=host tool run failed"));
  EXPECT_EQ(log_.front(), (LatMsg{'S', 2, kReady, Bytes(false)}));
}

TEST_F(DiagIbWriteLatMicrotest, RunPair_ClientFailuresReportAndSendNoSample) {
  struct Case {
    std::function<void()> arm;
    std::string line;
    bool reached;
  };
  const std::vector<Case> cases = {
      {[] {}, "memory=host cannot receive the server status", false},
      {[this] { inbox_[kReady] = {Bytes(false)}; }, "memory=host server did not start", false},
      {[this] {
         inbox_[kReady] = {Bytes(true)};
         clientExit_ = 127;
       },
       "memory=host tool missing", true},
      {[this] {
         inbox_[kReady] = {Bytes(true)};
         clientOutput_ = "no rows\n";
       },
       "memory=host no latency data", true},
      {[this] {
         inbox_[kReady] = {Bytes(false)};
         std::memset(info_[0].hostname, 'h', IB_LAT_HOSTNAME_SIZE - 1);
       },
       "memory=host cannot build command", false},
  };
  for (std::size_t i = 0; i < cases.size(); i++) {
    SCOPED_TRACE(i);
    ResetPairScene(2);
    cases[i].arm();
    inbox_[kSync] = {Bytes(-1.0)};
    std::string out;
    EXPECT_DOUBLE_EQ(RunPair(0, 2, false, &out), -1);
    EXPECT_EQ(clientCommands_.size(), cases[i].reached ? 1u : 0u);
    ASSERT_EQ(log_.size(), 3u);
    EXPECT_EQ(log_[1], (LatMsg{'S', 0, kSync, Bytes(-1.0)}));
    EXPECT_EQ(out, PairLine("same", 0, 2, cases[i].line));
  }
}

TEST_F(DiagIbWriteLatMicrotest, RunPair_FailedExchangeReportsPeer) {
  ResetPairScene(2);
  inbox_[kReady] = {Bytes(true)};
  std::string out;
  EXPECT_DOUBLE_EQ(RunPair(0, 2, false, &out), -1);
  EXPECT_EQ(out, LatInfoLine("cannot exchange the measurement with rank 0"));
}

TEST_F(DiagIbWriteLatMicrotest, RunSchedule_AveragesBothPhasesAndUsesItsOwnTimeout) {
  BuildTwoNodePair(0);
  inbox_[kReady] = {Bytes(true)};
  inbox_[kSync] = {Bytes(3.0), Bytes(4.0)};
  EXPECT_TRUE(RunSchedule(false, false));
  EXPECT_DOUBLE_EQ(result_.direct, 3.5);
  EXPECT_DOUBLE_EQ(result_.cross, -1);
  EXPECT_TRUE(allPairsRan_);
  EXPECT_EQ(myVotes_, (std::vector<bool>{true, true, true}));

  for (int64_t timeout : {int64_t{0}, int64_t{2}, int64_t{-3}}) {
    SCOPED_TRACE(timeout);
    ResetPairScene(0);
    params_[kTimeoutEnv] = timeout;
    const uint64_t limitNs = (timeout < 1 ? 5 : timeout) * 1000000000ULL;
    uint64_t now = 1000;
    g_latClockNano = [&] {
      uint64_t value = now;
      now += limitNs / 2 + 1;
      return value;
    };
    inbox_[kReady] = {Bytes(true)};
    inbox_[kSync] = {Bytes(3.0)};
    std::string out = CaptureStdout([&] { EXPECT_TRUE(RunSchedule(false, true)); });
    EXPECT_EQ(out, LatInfoLine("test unable to complete in allocated time; ran 1 of 2 test phases"));
    EXPECT_FALSE(allPairsRan_);
    EXPECT_DOUBLE_EQ(result_.direct, 3.0);
  }
}

TEST_F(DiagIbWriteLatMicrotest, RunSchedule_TransportFailureOnAnyVoteFails) {
  for (int failAt = 1; failAt <= 3; failAt++) {
    SCOPED_TRACE(failAt);
    ResetPairScene(0);
    gatherFailAt_ = failAt;
    inbox_[kReady] = {Bytes(true)};
    inbox_[kSync] = {Bytes(3.0), Bytes(4.0)};
    EXPECT_FALSE(RunSchedule(false, true));
    EXPECT_EQ(gathers_, failAt);
  }
}

TEST_F(DiagIbWriteLatMicrotest, Run_ReportsTheSummaryWithoutTouchingBandwidth) {
  BuildTwoNodePair(0);
  lat_[1].direct = 3.5;
  lat_[2].direct = 3.5;
  lat_[3].direct = 3.5;
  inbox_[kReady] = {Bytes(true)};
  inbox_[kSync] = {Bytes(3.5), Bytes(3.5)};
  EXPECT_EQ(Run(), DiagLine("NCCL DIAG [OK] net lat: 3.50/3.50/3.50 us min/median/max same-nic 64 B write latency "
                            "(across 4 ranks) in comm 0x1234abcd"));
  EXPECT_STREQ(selfInfo_.device, "mlx5_0");
  EXPECT_EQ(selfInfo_.setupIssue, kSetupOk);
  EXPECT_EQ(serverCommands_, (std::vector<std::string>{Command("mlx5_0", Port(0), "", nullptr)}));
  EXPECT_EQ(clientCommands_, (std::vector<std::string>{Command("mlx5_0", Port(2), "", "nodeB0")}));
  EXPECT_EQ(gathers_, 6);
  for (const LatMsg& msg : log_) {
    EXPECT_TRUE(msg.tag == kSync || msg.tag == kReady) << msg;
  }
}

TEST_F(DiagIbWriteLatMicrotest, Run_CrossNicAddsACrossSummary) {
  BuildTwoNodePair(0);
  comm_->graphs[1].nChannels = 2;
  comm_->graphs[1].crossNic = 1;
  for (int r = 1; r < 4; r++) {
    lat_[r] = {3.0, 4.0};
  }
  inbox_[kReady] = {Bytes(true)};
  inbox_[kSync] = {Bytes(4.0), Bytes(3.0)};
  const std::string out = Run();
  EXPECT_NE(out.find("same-nic 64 B write latency (across 4 ranks)"), std::string::npos) << out;
  EXPECT_NE(out.find("cross-nic 64 B write latency (across 4 ranks)"), std::string::npos) << out;
}

TEST_F(DiagIbWriteLatMicrotest, Run_BothMemoriesRunHostThenGpu) {
  BuildTwoNodePair(0);
  params_[kMemoryEnv] = rcclDiagIbMemoryBoth;
  for (int r = 1; r < 4; r++) {
    lat_[r].direct = 3.0;
  }
  inbox_[kReady] = {Bytes(true), Bytes(true)};
  inbox_[kSync] = {Bytes(3.0), Bytes(3.0), Bytes(3.0), Bytes(3.0)};
  EXPECT_EQ(Run(), DiagLine("NCCL DIAG [OK] net lat: 3.00/3.00/3.00 us min/median/max same-nic host 64 B write "
                            "latency (across 4 ranks) in comm 0x1234abcd") +
                       DiagLine("NCCL DIAG [OK] net lat: 3.00/3.00/3.00 us min/median/max same-nic gpu 64 B write "
                                "latency (across 4 ranks) in comm 0x1234abcd"));
  EXPECT_EQ(serverCommands_, (std::vector<std::string>{Command("mlx5_0", Port(0), "", nullptr),
                                                       Command("mlx5_0", Port(0), kGpuFlags, nullptr)}));
  EXPECT_EQ(gathers_, 10);
}

TEST_F(DiagIbWriteLatMicrotest, Run_BandwidthRunsOncePerMemoryPassBeforeLatency) {
  for (int memory = rcclDiagIbMemoryAuto; memory <= rcclDiagIbMemoryBoth; memory++) {
    SCOPED_TRACE(memory);
    ResetPairScene(0);
    params_[kMemoryEnv] = memory;
    scene_.probeExit = 127;
    Run();
    std::vector<rcclDiagIbMemory> expected = {static_cast<rcclDiagIbMemory>(memory)};
    if (memory == rcclDiagIbMemoryBoth) expected = {rcclDiagIbMemoryHost, rcclDiagIbMemoryGpu};
    EXPECT_EQ(bwRuns_, expected);
    EXPECT_EQ(rcclDiagIbBwMemory, rcclDiagIbMemoryAuto);
  }
}

TEST_F(DiagIbWriteLatMicrotest, Run_SetupFailureSkipsWithTheFirstReasonOnRankZero) {
  BuildTwoNodePair(0);
  info_[1].setupIssue = kToolMissing;
  info_[3].setupIssue = kNotIbPlugin;
  EXPECT_EQ(Run(), LatInfoLine("skipped: ib_write_lat not found on rank 1 (2 of 4 ranks)"));
  EXPECT_EQ(gathers_, 2);
  EXPECT_TRUE(serverCommands_.empty());
  EXPECT_TRUE(clientCommands_.empty());
  ResetPairScene(0);
  scene_.probeExit = 127;
  EXPECT_EQ(Run(), LatInfoLine("skipped: ib_write_lat not found on rank 0 (1 of 4 ranks)"));
  EXPECT_EQ(selfInfo_.setupIssue, kToolMissing);
  ResetPairScene(2);
  info_[0].setupIssue = kProbeTimeout;
  EXPECT_EQ(Run(), "");
  EXPECT_EQ(gathers_, 2);
  for (int issue = kNoHostname; issue <= kUnknownDevice; issue++) {
    EXPECT_STRNE(setupIssueText(issue), "setup failed") << issue;
  }
}

TEST_F(DiagIbWriteLatMicrotest, Run_UnsafePeerNameSkipsBeforeAnyCommand) {
  for (const char* name : {"nodeA0;touch /tmp/pwned", "$(reboot)", "-oProxyCommand=x", ""}) {
    for (bool device : {false, true}) {
      SCOPED_TRACE(std::string(device ? "device=" : "hostname=") + name);
      ResetPairScene(0);
      std::snprintf(device ? info_[2].device : info_[2].hostname, IB_LAT_NAME_SIZE, "%s", name);
      EXPECT_EQ(Run(), LatInfoLine("skipped: invalid hostname or device on rank 2 (1 of 4 ranks)"));
      EXPECT_TRUE(clientCommands_.empty());
      EXPECT_TRUE(serverCommands_.empty());
      EXPECT_EQ(gathers_, 2);
    }
  }
}

TEST_F(DiagIbWriteLatMicrotest, Run_BootstrapFailuresAbortWithoutSummary) {
  for (int failAt : {2, 3, 5, 6}) {
    SCOPED_TRACE(failAt);
    ResetPairScene(0);
    gatherFailAt_ = failAt;
    inbox_[kReady] = {Bytes(true)};
    inbox_[kSync] = {Bytes(3.0), Bytes(3.0)};
    EXPECT_EQ(Run(), LatInfoLine("bootstrap failure, aborting check"));
    EXPECT_EQ(gathers_, failAt);
  }
  ResetPairScene(0);
  gatherFailAt_ = 1;
  EXPECT_EQ(Run(), DiagLine("NCCL DIAG [INFO] net: bootstrap failure, aborting checks in comm 0x1234abcd"));
  EXPECT_TRUE(bwRuns_.empty());
  EXPECT_TRUE(serverCommands_.empty());
}

TEST_F(DiagIbWriteLatMicrotest, Run_IncompleteCommIsANoOp) {
  BuildTwoNodePair(0);
  rcclDiagRunNet(nullptr);
  comm_->nRanks = 0;
  EXPECT_EQ(Run(), "");
  EXPECT_EQ(gathers_, 0);
  EXPECT_TRUE(bwRuns_.empty());
  comm_->nRanks = 4;
  comm_->nodeRanks = nullptr;
  EXPECT_EQ(Run(), "");
  comm_->nodeRanks = nodeRanks_.data();
  comm_->peerInfo = nullptr;
  EXPECT_EQ(Run(), "");
  EXPECT_EQ(gathers_, 2);  // only the memory selections
  EXPECT_TRUE(serverCommands_.empty());
}

}  // namespace
