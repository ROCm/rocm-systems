/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/init.cc: the UUT is #include'd, so static helpers are directly callable.

#include <gtest/gtest.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <dirent.h>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <atomic>
#include <thread>
#include <vector>

#include "fakes/init_fakes.h"
#include "fakes/transport_stubs.h"
#include "fakes/amdsmi_fakes.h"                      // g_amdSmiFabricTelemetry{Acquire,Release}
#include "fakes/sym_kernels_fakes.h"                 // g_symkFinalize, g_symkHierAvailable
#include "fakes/rccl_wrap_fakes.h"                   // g_rcclScaleCollLl128BuffSize{Calls,Factor}
#include "fakes/mgmt_task_enq_fakes.h"               // g_ncclMgmtTaskEnqueue
#include "fakes/hier_host_fakes.h"                   // g_hostHierChildren
#include "fakes/dev_runtime_fakes.h"                 // g_computeLsaTeamSize
#include "../common/LogCapture.hpp"                 // CaptureLog: assert on WARN/INFO text
#include "../common/ProcessIsolatedTestRunner.hpp"  // fork+execv process isolation

// alloc.h first, so its macros are visible to be #undef'd before init.cc's transitive includes see them.
#include "alloc.h"

#include "fakes/param_redirect.h"  // redirects NCCL_PARAM and both RCCL_PARAM spellings

// TRAP: this #define is textual and TU-wide, so the index counts every ncclCalloc the TEST reaches, not just the UUT's.
// TRAP: the reset lives in TearDown, not ResetInitFakes -- both statics are TU-local.
static int g_callocCallIndex = 0;
static int g_callocFailAt = -1;  // -1 = never fail; otherwise 0-based call index
template <typename... Args>
static ncclResult_t MicroCalloc(const char* file, int line, const char* fn, Args&&... args) {
  if (g_callocCallIndex++ == g_callocFailAt) return ncclSystemError;
  return ncclCallocDebug(std::forward<Args>(args)..., file, line, fn, true);
}
#undef ncclCalloc
#define ncclCalloc(...) MicroCalloc(__FILE__, __LINE__, __func__, __VA_ARGS__)

// Seam for the UUT's bare malloc(). Armed by exact byte count, not a call index, so a test targets one
// allocation without depending on how many mallocs the surrounding code happens to make.
// TRAP: textual and TU-wide -- pick a request size no unrelated allocation can plausibly match.
static std::size_t g_mallocFailSize = 0;  // 0 = never fail; reset in TearDown, both statics are TU-local
static void* MicroMalloc(std::size_t n) {
  return (g_mallocFailSize != 0 && n == g_mallocFailSize) ? nullptr : std::malloc(n);
}
#define malloc(n) MicroMalloc(n)
// commCleanup's tuner->finalize seam. TU-local (needs ncclTuner_t), so the reset lives in TearDown.
static int g_tunerFinalizeCalls = 0;
static void* g_tunerFinalizeLastContext = nullptr;
static ncclResult_t g_tunerFinalizeResult = ncclSuccess;
// What the Tr_NetDevices / Tr_CollNetDevices plugin fakes report. Declared here so TearDown can reset them.
static int g_trNetDeviceCount = 0;
static int g_trCollNetDeviceCount = 0;

#include "fakes/nvtx_redirect.h"  // neuter / block nvtx.h before init.cc includes it

// Pulled in ahead of the redirects below so those macros cannot mangle the declarations they redirect.
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#else
static inline int __get_cpuid(unsigned int __leaf, unsigned int* __eax,
                              unsigned int* __ebx, unsigned int* __ecx,
                              unsigned int* __edx) {
  return 0;
}
#endif

#include "kernel_config.h"
#include "os.h"

#include "ExpectedCrash.h"
#include "ScopeExit.h"
#include "ScopedHook.h"

// Each default forwards to what the UUT would otherwise call, so an uninstalled redirect is a no-op.
static std::function<int(unsigned, unsigned*, unsigned*, unsigned*, unsigned*)> g_microCpuid =
    [](unsigned leaf, unsigned* a, unsigned* b, unsigned* c, unsigned* d) {
      return __get_cpuid(leaf, a, b, c, d);
    };
static int MicroCpuid(unsigned leaf, unsigned* a, unsigned* b, unsigned* c, unsigned* d) {
  return g_microCpuid(leaf, a, b, c, d);
}

static std::function<ncclResult_t(const char*, const char*, char*, int)> g_microTopoGetStrFromSys =
    [](const char* path, const char* file, char* out, int maxLen) {
      return ncclOsTopoGetStrFromSys(path, file, out, maxLen);
    };
static ncclResult_t MicroTopoGetStrFromSys(const char* path, const char* file, char* out, int maxLen) {
  return g_microTopoGetStrFromSys(path, file, out, maxLen);
}

static std::function<bool(const char*)> g_microIommuPassthroughOk =
    [](const char* cmdline) {
      return ncclIommuPassthroughOk(cmdline);
    };
static bool MicroIommuPassthroughOk(const char* cmdline) { return g_microIommuPassthroughOk(cmdline); }

#include "fakes/alloc_seam.h"  // g_microFree / g_microCalloc
#define __get_cpuid(l, a, b, c, d) MicroCpuid(l, a, b, c, d)
#define ncclOsTopoGetStrFromSys(p, f, o, n) MicroTopoGetStrFromSys(p, f, o, n)
#define ncclIommuPassthroughOk(c) MicroIommuPassthroughOk(c)

// -1 means the AllGather3 mirror tripwire does not cross-check graphInfo[RING].nChannels.
static int g_trRingChannelsInstalled = -1;

// INIT_CC_PATH is ${PROJECT_BINARY_DIR}/hipify/src/init.cc -- NOT init_tmp.cc, which shares the basename.
#include INIT_CC_PATH
// Above the #undefs, so the cpuset parsers' free() goes through the same g_microFree seam as the UUT's.
#include "cpuset.h"

#undef malloc  // scoped to the UUT: leaving it defined would silently reroute every malloc() in the tests below
#include "fakes/alloc_seam_undef.h"
#undef __get_cpuid
#undef ncclOsTopoGetStrFromSys
#undef ncclIommuPassthroughOk

// These net fakes live here, not in init_fakes.cc: they set comm->ncclNet, which needs the layout only this TU sees.
static ncclNet_t g_microFakeNet = [] {
  ncclNet_t n{};
  n.name = "microfake";
  return n;
}();
// The net ncclNetInit resolves; ScopedInitNet swaps it for one test.
static ncclNet_t* g_microInitNet = &g_microFakeNet;
struct ScopedInitNet {
  explicit ScopedInitNet(ncclNet_t* net) { g_microInitNet = net; }
  ~ScopedInitNet() { g_microInitNet = &g_microFakeNet; }
};
ncclResult_t ncclNetInit(struct ncclComm* comm) {
  if (g_ncclNetInitResult == ncclSuccess && comm) comm->ncclNet = g_microInitNet;
  return g_ncclNetInitResult;
}
ncclResult_t ncclNetInitFromParent(struct ncclComm* comm, struct ncclComm* parent) {
  if (g_ncclNetInitResult == ncclSuccess && comm)
    comm->ncclNet = parent ? parent->ncclNet : g_microInitNet;
  return g_ncclNetInitResult;
}
// ASan aborts on allocations above its 1 TiB cap rather than returning NULL, and eats SIGFPE; both break death tests.
extern "C" const char* __asan_default_options() {
  return "allocator_may_return_null=1:handle_sigfpe=0";
}

// Must stay below #undef malloc/#undef free, or these bodies are rewritten into the UUT's seams.
#include "WatchedDelete.h"

class DeleteWatch {
 public:
  explicit DeleteWatch(const void* p) {
    g_deleteWatchPtr = p;
    g_deleteWatchHits = 0;
  }
  ~DeleteWatch() {
    g_deleteWatchPtr = nullptr;
    g_deleteWatchNewSize = 0;
  }
  DeleteWatch(const DeleteWatch&) = delete;
  DeleteWatch& operator=(const DeleteWatch&) = delete;
  void Arm(const void* p) {
    g_deleteWatchPtr = p;
    g_deleteWatchHits = 0;
  }
  // For an object the UUT allocates itself with new (std::nothrow), e.g. NEW_NOTHROW_GOTO.
  void ArmOnNextNothrowNew(std::size_t size) {
    g_deleteWatchPtr = nullptr;
    g_deleteWatchHits = 0;
    g_deleteWatchNewSize = size;
  }
  bool armed() const { return g_deleteWatchPtr != nullptr; }
  int hits() const { return g_deleteWatchHits; }
};

class InitMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    // ncclGetEnv reads are hermetic already (micro_getenv is strict). Only the bare getenv/std::getenv
    // sites reach the real environment, so mask those. Re-derive with: grep -n '\bgetenv(' src/init.cc
    ctaPolicyEnv = NCCL_CONFIG_UNDEF_INT;
    for (const char* name : {"HSA_NO_SCRATCH_RECLAIM", "HSA_FORCE_FINE_GRAIN_PCIE", "ROCSHMEM_HEAP_SIZE"}) {
      SetMicroEnvAbsent(name);
    }
  }
  void TearDown() override {
    ResetInitFakes();
    // ctaPolicyEnv (init.cc:143) is only ever assigned or OR-accumulated, never cleared, so it must be reset here.
    ctaPolicyEnv = NCCL_CONFIG_UNDEF_INT;
    g_callocCallIndex = 0;
    g_callocFailAt = -1;
    g_mallocFailSize = 0;
    g_deleteWatchPtr = nullptr;
    g_deleteWatchHits = 0;
    g_deleteWatchNewSize = 0;
    g_tunerFinalizeCalls = 0;
    g_tunerFinalizeLastContext = nullptr;
    g_tunerFinalizeResult = ncclSuccess;
    g_trNetDeviceCount = 0;
    g_trCollNetDeviceCount = 0;
    g_trRingChannelsInstalled = -1;
  }
};

// Derives so SetUp's env mask reaches the re-exec'd child; distinct name keeps the yaml filter InitMicrotestIsolated.*
class InitMicrotestIsolated : public InitMicrotest {};

namespace {
// Every NCCL_PARAM body in this TU routes through g_loadParam(env, deft); this maps an env name to a forced value.
using ParamMap = std::map<std::string, int64_t>;

// Override specific NCCL_PARAM values; captured by value because the installed g_loadParam outlives this call.
void SetParams(ParamMap overrides) {
  g_loadParam = [overrides](const char* env, int64_t deft) {
    const auto it = overrides.find(env);
    return it == overrides.end() ? deft : it->second;
  };
}

// Raises the log level for a capture; WARN needs no lift, so warn-only sites call CaptureLog directly.
std::string CaptureInfoLog(const std::function<void()>& body) {
  RcclUnitTesting::ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
  return RcclUnitTesting::CaptureLog(body);
}

// Heap ncclComm carrying a fresh NCCL_CONFIG_INITIALIZER; owns config.netName, which envConfigOverride re-mallocs.
class ConfigComm {
 public:
  ConfigComm() : comm_(new ncclComm{}) {
    const ncclConfig_t fresh = NCCL_CONFIG_INITIALIZER;
    comm_->config = fresh;
  }
  ~ConfigComm() {
    if (ran_) {
      ::free(const_cast<char*>(comm_->config.netName));
    }
  }
  ConfigComm(const ConfigComm&) = delete;
  ConfigComm& operator=(const ConfigComm&) = delete;

  ncclConfig_t& config() { return comm_->config; }
  ncclComm* comm() { return comm_.get(); }
  ncclResult_t result() const { return result_; }

  ncclResult_t Run(const ParamMap& params) {
    ScopedHook loadParam(g_loadParam, [&params](const char* env, int64_t deft) {
      const auto it = params.find(env);
      return it == params.end() ? deft : it->second;
    });
    ran_ = true;
    result_ = envConfigOverride(comm_.get());
    return result_;
  }

  ncclResult_t RunParse(ncclConfig_t* cfg) {
    ran_ = true;
    result_ = ncclParseCommConfig(comm_.get(), cfg);
    return result_;
  }

  std::string RunCapturingLog(const ParamMap& params) {
    const std::string log = CaptureInfoLog([&] { Run(params); });
    EXPECT_EQ(ncclSuccess, result_) << "actual log:\n" << log;
    return log;
  }

 private:
  std::unique_ptr<ncclComm> comm_;
  ncclResult_t result_ = ncclNumResults;
  bool ran_ = false;
};

// uniformRanksPerHost reads ONLY peerInfo[i].hostHash; each initializer value is a host id.
class HostPattern {
 public:
  explicit HostPattern(std::initializer_list<uint64_t> hosts)
      : peers_(hosts.size()), comm_(new ncclComm{}) {
    int i = 0;
    for (uint64_t h : hosts) peers_[i++].hostHash = h;
    comm_->peerInfo = peers_.data();
  }
  const ncclComm* comm() const { return comm_.get(); }
  int nranks() const { return static_cast<int>(peers_.size()); }
 private:
  std::vector<ncclPeerInfo> peers_;
  std::unique_ptr<ncclComm> comm_;
};
}  // namespace

// ScopedHook's counter is incremented from every thread that reaches the seam:
// commReclaim runs commDestroySync on one std::thread per rank, so a hook over
// ncclProxyStop is entered concurrently. A plain int loses updates there, and
// the suite test that notices (CommReclaim_LastIntraRank_...) only undercounts
// in a small fraction of runs -- too rare to guard the header on its own.
TEST(ScopedHookMicrotest, CallsCounterIsExactUnderConcurrentInvocation) {
  static std::function<void()> seam = [] {};
  constexpr int kThreads   = 8;
  constexpr int kPerThread = 50000;

  ScopedHook hook(seam, [] {});

  // Release every worker at once. Without the gate the early threads can finish
  // before the last one starts, and the increments barely overlap.
  static std::atomic<int>  ready{0};
  static std::atomic<bool> go{false};
  ready.store(0);
  go.store(false);

  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    workers.emplace_back([] {
      ready.fetch_add(1, std::memory_order_acq_rel);
      while (!go.load(std::memory_order_acquire)) { /* spin */ }
      for (int j = 0; j < kPerThread; ++j) seam();
    });
  }
  while (ready.load(std::memory_order_acquire) < kThreads) { /* spin */ }
  go.store(true, std::memory_order_release);
  for (auto& w : workers) w.join();

  EXPECT_EQ(hook.calls, kThreads * kPerThread);
}

// Cross-tray AllGather rules need UALink, one LSA team over 2+ hosts, and an AllGather TDM window. One clique
// per tray (NCCL_MNNVL_CROSS_CLIQUE=0) gives one LSA team per tray; gfx1250 DPX has no window.
TEST_F(InitMicrotest, CommSpansTrays_NeedsUalinkOneLsaTeamTwoHostsAndATdmWindow) {
  auto topo = std::make_unique<ncclTopoSystem>();
  auto comm = std::make_unique<ncclComm>();
  rcclArchThresholds table{};
  table.symTdmMinR2[ncclFuncAllGather] = 64 * 1024 * 1024;
  comm->archThresholds = &table;
  comm->topo = topo.get();
  comm->MNNVL = 1;
  topo->nHosts = 2;
  EXPECT_TRUE(commSpansTrays(comm.get(), /*isOneLsaTeam=*/true));
  EXPECT_FALSE(commSpansTrays(comm.get(), /*isOneLsaTeam=*/false)) << "one LSA team per tray";
  topo->nHosts = 1;
  EXPECT_FALSE(commSpansTrays(comm.get(), /*isOneLsaTeam=*/true)) << "one host";
  topo->nHosts = 2;
  comm->MNNVL = 0;
  EXPECT_FALSE(commSpansTrays(comm.get(), /*isOneLsaTeam=*/true)) << "no UALink";
  comm->MNNVL = 1;
  table.symTdmMinR2[ncclFuncAllGather] = 0;
  EXPECT_FALSE(commSpansTrays(comm.get(), /*isOneLsaTeam=*/true)) << "no AllGather TDM window";
  comm->archThresholds = nullptr;
  EXPECT_FALSE(commSpansTrays(comm.get(), /*isOneLsaTeam=*/true)) << "no arch table";
}

TEST_F(InitMicrotest, UniformRanksPerHost_TwoHostsTwoRanksEach_ReturnsTrue) {
  HostPattern p{1, 1, 2, 2};
  EXPECT_TRUE(uniformRanksPerHost(p.comm(), p.nranks()));
}

TEST_F(InitMicrotest, UniformRanksPerHost_UnevenRanksPerHost_ReturnsFalse) {
  HostPattern p{1, 1, 2};
  EXPECT_FALSE(uniformRanksPerHost(p.comm(), p.nranks()));
}

TEST_F(InitMicrotest, UniformRanksPerHost_AllRanksOneHost_ReturnsTrue) {
  HostPattern p{7, 7, 7, 7};
  EXPECT_TRUE(uniformRanksPerHost(p.comm(), p.nranks()));
}

TEST_F(InitMicrotest, UniformRanksPerHost_SingleRank_ReturnsTrue) {
  HostPattern p{42};
  EXPECT_TRUE(uniformRanksPerHost(p.comm(), p.nranks()));
}

TEST_F(InitMicrotest, UniformRanksPerHost_ZeroRanks_ReturnsFalse) {
  HostPattern p{};
  EXPECT_FALSE(uniformRanksPerHost(p.comm(), 0));
}

// ---------------------------------------------------------------------------
// rcclResolveRmaStrides: the host-RMA stride rules of NCCL 2.32.6 "host RMA rail connections" (AICOMRCCL-3725),
// plus RCCL's fallback that turns host RMA off when the derived default user stride does not fit.
// ---------------------------------------------------------------------------
namespace {
// The comm state rcclResolveRmaStrides reads. Defaults: 8 ranks, 2 per host, this is rank 5, RMA plugin and
// cuMem GDR on, one user RMA context, NCCL_RMA_RANK_STRIDE unset on every rank, LSA team of 2.
class RmaStrideComm {
 public:
  explicit RmaStrideComm(int nRanks = 8) : peers_(nRanks), comm_(new ncclComm{}) {
    comm_->nRanks = nRanks;
    comm_->rank = 5;
    comm_->contiguousRanksPerHost = 2;
    comm_->cuMemGdrSupport = 1;
    comm_->config.numRmaCtx = 1;
    for (auto& p : peers_) p.rmaRankStride = NCCL_CONFIG_UNDEF_INT;
    comm_->peerInfo = peers_.data();
  }
  ncclComm* comm() { return comm_.get(); }
  ncclPeerInfo& peer(int i) { return peers_[i]; }
  int lsaTeamSize = 2;
  int64_t envStride = NCCL_CONFIG_UNDEF_INT;  // NCCL_RMA_RANK_STRIDE; UNDEF means unset

  // Runs the resolver with WARNs captured into log().
  ncclResult_t Run(bool rmaPlugin, bool crossNic) {
    ScopedHook lsa(g_computeLsaTeamSize, [this](ncclComm*) { return lsaTeamSize; });
    ScopedHook param(g_loadParam, [this](const char* env, int64_t deft) {
      return std::strcmp(env, "RMA_RANK_STRIDE") == 0 ? envStride : deft;
    });
    ncclResult_t res = ncclNumResults;
    log_ = RcclUnitTesting::CaptureLog([&] { res = rcclResolveRmaStrides(comm_.get(), rmaPlugin, crossNic); });
    return res;
  }
  const std::string& log() const { return log_; }
  bool logHas(const char* text) const { return log_.find(text) != std::string::npos; }

 private:
  std::vector<ncclPeerInfo> peers_;
  std::unique_ptr<ncclComm> comm_;
  std::string log_;
};
}  // namespace

TEST_F(InitMicrotest, RmaStrides_CrossNic_BaseStrideOneAndUserStrideOne) {
  RmaStrideComm c;
  ASSERT_EQ(ncclSuccess, c.Run(/*rmaPlugin=*/true, /*crossNic=*/true)) << c.log();
  EXPECT_EQ(1, c.comm()->rmaBaseStride);
  EXPECT_EQ(idivRcp32(1u), c.comm()->rmaBaseStride_rcp32);
  EXPECT_EQ(1, c.comm()->rmaUserCtxStride) << "cross-NIC default ignores the LSA team";
  EXPECT_TRUE(c.comm()->globalRmaProxySupport);
}

TEST_F(InitMicrotest, RmaStrides_RailOnly_BaseStrideIsRanksPerHostAndUserStrideIsLsaTeam) {
  RmaStrideComm c;
  c.lsaTeamSize = 4;
  ASSERT_EQ(ncclSuccess, c.Run(/*rmaPlugin=*/true, /*crossNic=*/false)) << c.log();
  EXPECT_EQ(2, c.comm()->rmaBaseStride);
  EXPECT_EQ(idivRcp32(2u), c.comm()->rmaBaseStride_rcp32);
  EXPECT_EQ(4, c.comm()->rmaUserCtxStride);
  EXPECT_TRUE(c.comm()->globalRmaProxySupport);
  EXPECT_FALSE(c.logHas("WARN")) << c.log();
}

TEST_F(InitMicrotest, RmaStrides_NoRmaPluginOrNoCuMemGdr_HostRmaOff) {
  {
    RmaStrideComm c;
    ASSERT_EQ(ncclSuccess, c.Run(/*rmaPlugin=*/false, /*crossNic=*/true));
    EXPECT_EQ(0, c.comm()->rmaBaseStride);
    EXPECT_EQ(0u, c.comm()->rmaBaseStride_rcp32);
    EXPECT_FALSE(c.comm()->globalRmaProxySupport) << "no RMA plugin on some rank";
  }
  {
    RmaStrideComm c;
    c.comm()->cuMemGdrSupport = 0;
    ASSERT_EQ(ncclSuccess, c.Run(/*rmaPlugin=*/true, /*crossNic=*/true));
    EXPECT_EQ(0, c.comm()->rmaBaseStride);
    EXPECT_FALSE(c.comm()->globalRmaProxySupport) << "no cuMem GDR";
  }
}

TEST_F(InitMicrotest, RmaStrides_RailOnlyWithUnevenHosts_HostRmaOff) {
  RmaStrideComm c;
  c.comm()->contiguousRanksPerHost = INT_MAX;  // init.cc's marker for "ranks are not contiguous per host"
  ASSERT_EQ(ncclSuccess, c.Run(/*rmaPlugin=*/true, /*crossNic=*/false)) << c.log();
  EXPECT_EQ(0, c.comm()->rmaBaseStride);
  EXPECT_FALSE(c.comm()->globalRmaProxySupport);
}

// [RCCL] divergence: upstream fails init here; RCCL runs without host RMA and says why.
TEST_F(InitMicrotest, RmaStrides_DefaultStrideDoesNotFit_DisablesHostRmaWithWarn) {
  RmaStrideComm c;
  c.lsaTeamSize = 1;  // an LSA team smaller than the 2-rank rail base stride
  ASSERT_EQ(ncclSuccess, c.Run(/*rmaPlugin=*/true, /*crossNic=*/false)) << c.log();
  EXPECT_EQ(2, c.comm()->rmaBaseStride);
  EXPECT_FALSE(c.comm()->globalRmaProxySupport);
  EXPECT_TRUE(c.logHas("Default RMA user context stride 1 does not fit nRanks 8 and baseStride 2; disabling host RMA"))
      << c.log();
}

TEST_F(InitMicrotest, RmaStrides_DefaultStrideDoesNotDivideRanks_DisablesHostRma) {
  RmaStrideComm c(/*nRanks=*/6);
  c.lsaTeamSize = 4;  // a multiple of the base stride 2, but 6 % 4 != 0
  ASSERT_EQ(ncclSuccess, c.Run(/*rmaPlugin=*/true, /*crossNic=*/false)) << c.log();
  EXPECT_FALSE(c.comm()->globalRmaProxySupport);
  EXPECT_TRUE(c.logHas("disabling host RMA")) << c.log();
}

TEST_F(InitMicrotest, RmaStrides_ExplicitStrideThatDoesNotFit_FailsInit) {
  struct { int64_t env; int ranksPerHost; const char* why; } const cases[] = {
      {3, 2, "8 ranks % 3 != 0"},
      {2, 4, "2 % base stride 4 != 0"},
      {0, 2, "zero"},
      {-2, 2, "negative"},
  };
  for (const auto& tc : cases) {
    RmaStrideComm c;
    c.comm()->contiguousRanksPerHost = tc.ranksPerHost;
    c.envStride = tc.env;
    for (int i = 0; i < 8; i++) c.peer(i).rmaRankStride = static_cast<int>(tc.env);
    EXPECT_EQ(ncclInvalidArgument, c.Run(/*rmaPlugin=*/true, /*crossNic=*/false)) << tc.why;
    EXPECT_TRUE(c.logHas("Invalid RMA user context stride")) << tc.why << "\n" << c.log();
    EXPECT_FALSE(c.logHas("disabling host RMA")) << "an explicit stride must not fall back: " << tc.why;
  }
}

TEST_F(InitMicrotest, RmaStrides_ExplicitStrideThatFits_OverridesDefault) {
  RmaStrideComm c;
  c.lsaTeamSize = 1;  // a default that would not fit; the explicit stride must win over it
  c.envStride = 4;
  for (int i = 0; i < 8; i++) c.peer(i).rmaRankStride = 4;
  ASSERT_EQ(ncclSuccess, c.Run(/*rmaPlugin=*/true, /*crossNic=*/false)) << c.log();
  EXPECT_EQ(2, c.comm()->rmaBaseStride);
  EXPECT_EQ(4, c.comm()->rmaUserCtxStride);
  EXPECT_TRUE(c.comm()->globalRmaProxySupport);
}

TEST_F(InitMicrotest, RmaStrides_RankStrideDiffersAcrossRanks_FailsInit) {
  RmaStrideComm c;
  c.envStride = 4;
  for (int i = 0; i < 8; i++) c.peer(i).rmaRankStride = 4;
  c.peer(2).rmaRankStride = 2;  // one rank was launched with a different NCCL_RMA_RANK_STRIDE
  EXPECT_EQ(ncclInvalidArgument, c.Run(/*rmaPlugin=*/true, /*crossNic=*/false));
  EXPECT_TRUE(c.logHas("RMA_RANK_STRIDE mismatch: rank 5 has 4, rank 2 has 2")) << c.log();
}

TEST_F(InitMicrotest, RmaStrides_NoUserRmaContexts_SkipsStrideValidation) {
  RmaStrideComm c;
  c.comm()->config.numRmaCtx = 0;
  c.envStride = 3;  // would fail init with a user context
  c.peer(2).rmaRankStride = 2;  // and so would this mismatch
  ASSERT_EQ(ncclSuccess, c.Run(/*rmaPlugin=*/true, /*crossNic=*/false)) << c.log();
  EXPECT_EQ(3, c.comm()->rmaUserCtxStride);
  EXPECT_TRUE(c.comm()->globalRmaProxySupport) << "internal contexts use the rail at stride 1";
}

namespace {
using RcclUnitTesting::LogHas;
using RcclUnitTesting::ScopedDebugLogging;

// The single log LINE containing `needle`, or "" if none does. Two separate LogHas calls over one
// buffer cannot tell which line satisfied which, and init.cc has format strings that share a tail --
// :1547's TRACE and :1550's WARN both end in "intraProcRank %d intraProcRanks %d intraProcRank0 %d".
std::string LogLineWith(const std::string& log, const char* needle) {
  const size_t hit = log.find(needle);
  if (hit == std::string::npos) return "";
  const size_t begin = log.rfind('\n', hit);
  const size_t end = log.find('\n', hit);
  const size_t from = (begin == std::string::npos) ? 0 : begin + 1;
  return log.substr(from, (end == std::string::npos ? log.size() : end) - from);
}

std::string RunShowVersion(int debugLevel) {
  ScopedDebugLogging dbg(debugLevel, NCCL_ALL);
  return RcclUnitTesting::CaptureLog([] { showVersion(); });
}
}  // namespace

TEST_F(InitMicrotest, ShowVersion_HappyPath_LogsVersionHostAndLibPath) {
  char host[HOST_NAME_MAX] = {};
  ASSERT_EQ(0, gethostname(host, sizeof(host) - 1));
  Dl_info self{};
  ASSERT_NE(0, dladdr((void*)ncclCommInitRank, &self));

  const std::string log = RunShowVersion(NCCL_LOG_INFO);

  EXPECT_TRUE(LogHas(log, "RCCL version")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "microtest")) << "git hash missing:\n" << log;
  EXPECT_TRUE(LogHas(log, (std::string("Hostname     : ") + host).c_str()))
      << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, (std::string("Librccl path : ") + self.dli_fname).c_str()))
      << "actual log:\n" << log;
  // INFO logs __func__ (debug.h:50-54) and VERSION logs __FILE__ (debug.h:39): the prefix tells the arms apart.
  EXPECT_TRUE(LogHas(log, "showVersion:")) << "INFO arm not taken:\n" << log;
  EXPECT_FALSE(LogHas(log, "init.cc:")) << "took the VERSION arm:\n" << log;
}

TEST_F(InitMicrotest, ShowVersion_DebugLevelVersion_UsesVersionLog) {
  const std::string log = RunShowVersion(NCCL_LOG_VERSION);
  // showVersion passes sizeof(hostBuf)-1, reserving the byte gethostname need not NUL-terminate.
  EXPECT_EQ(static_cast<size_t>(HOST_NAME_MAX), LastGethostnameLen());
  EXPECT_TRUE(LogHas(log, "RCCL version")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "init.cc:")) << "VERSION arm not taken:\n" << log;
  EXPECT_FALSE(LogHas(log, "showVersion:")) << "took the INFO arm:\n" << log;
}

TEST_F(InitMicrotest, ShowVersion_DebugLevelWarn_UsesVersionLog) {
  const std::string log = RunShowVersion(NCCL_LOG_WARN);
  EXPECT_TRUE(LogHas(log, "RCCL version")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "init.cc:")) << "VERSION arm not taken:\n" << log;
  EXPECT_FALSE(LogHas(log, "showVersion:")) << "took the INFO arm:\n" << log;
}

TEST_F(InitMicrotest, ShowVersion_HipRuntimeVersionUnavailable_OmitsRuntimeHip) {
  g_hipRuntimeGetVersion = [](int*) { return hipErrorInvalidValue; };
  const std::string log = RunShowVersion(NCCL_LOG_INFO);
  EXPECT_TRUE(LogHas(log, "HIP version")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "HIP runtime")) << "fabricated a runtime version:\n" << log;
}

TEST_F(InitMicrotest, ShowVersion_HipRuntimeDiffersFromCompileTime_ReportsRuntime) {
  // 90807006 decodes to 9.8.7006, deliberately not the compile-time version.
  g_hipRuntimeGetVersion = [](int* v) {
    if (v) *v = 90807006;
    return hipSuccess;
  };
  const std::string log = RunShowVersion(NCCL_LOG_INFO);
  EXPECT_TRUE(LogHas(log, "9.8.7006")) << "runtime HIP version not reported:\n" << log;
}

#if ROCM_VERSION >= 60000
TEST_F(InitMicrotest, ShowVersion_RocmVersionAvailable_ReportsRuntimeRocm) {
  g_getROCmVersionResult = 0;  // VerSuccess
  g_rocmVersionMajor = 9;
  g_rocmVersionMinor = 8;
  g_rocmVersionPatch = 7;
  const std::string log = RunShowVersion(NCCL_LOG_INFO);
  EXPECT_TRUE(LogHas(log, "ROCm runtime : 9.8.7")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, ShowVersion_RocmVersionUnavailable_OmitsRuntimeRocm) {
  const std::string log = RunShowVersion(NCCL_LOG_INFO);
  EXPECT_TRUE(LogHas(log, "ROCm version")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "ROCm runtime")) << "fabricated a runtime version:\n" << log;
}
#endif

TEST_F(InitMicrotest, ShowVersion_HipRuntimeMatchesCompileTime_OmitsRuntime) {
  g_hipRuntimeGetVersion = [](int* v) {
    if (v) *v = HIP_VERSION_MAJOR * 10000000 + HIP_VERSION_MINOR * 100000 + HIP_VERSION_PATCH;
    return hipSuccess;
  };
  const std::string log = RunShowVersion(NCCL_LOG_INFO);
  EXPECT_TRUE(LogHas(log, "HIP version")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "HIP runtime")) << "actual log:\n" << log;
}

#if ROCM_VERSION >= 60000
TEST_F(InitMicrotest, ShowVersion_RocmRuntimeMatchesCompileTime_OmitsRuntime) {
  g_getROCmVersionResult = 0;  // VerSuccess
  g_rocmVersionMajor = ROCM_VERSION_MAJOR;
  g_rocmVersionMinor = ROCM_VERSION_MINOR;
  g_rocmVersionPatch = ROCM_VERSION_PATCH;
  const std::string log = RunShowVersion(NCCL_LOG_INFO);
  EXPECT_TRUE(LogHas(log, "ROCm version")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "ROCm runtime")) << "actual log:\n" << log;
}
#endif

TEST_F(InitMicrotest, ShowVersion_GethostnameFails_ReportsUnknownHost) {
  SetGethostnameFail(true);
  const std::string log = RunShowVersion(NCCL_LOG_INFO);
  // The trailing \n matters: LogHas is a substring check, so without it "UnknownHostX" would also match.
  EXPECT_TRUE(LogHas(log, "Hostname     : Unknown\n")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, ShowVersion_GethostnameFillsBufferUnterminated_LogsAMaxLengthTerminatedName) {
  ScopedHook fill(g_gethostnameInterposer, [](char* name, size_t len) {
    std::memset(name, 'x', len);
    return 0;
  });
  const std::string log = RunShowVersion(NCCL_LOG_INFO);
  const std::string expect = "Hostname     : " + std::string(HOST_NAME_MAX, 'x') + "\n";
  EXPECT_TRUE(LogHas(log, expect.c_str())) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, ShowVersion_DladdrFails_ReportsUnknownLibPath) {
  SetDladdrFail(true);
  const std::string log = RunShowVersion(NCCL_LOG_INFO);
  EXPECT_TRUE(LogHas(log, "Librccl path : Unknown\n")) << "actual log:\n" << log;
}

// Unlike the real initChannel (channel.cc:61-62), the fake does NOT allocate the ring arrays: the builder owns them.
namespace {
class SetupChannelComm {
 public:
  SetupChannelComm(int nranks, int channelId)
      : userRanks_(nranks > 0 ? nranks : 0, -1),
        rankToIndex_(nranks > 0 ? nranks : 0, -1),
        channelId_(channelId),
        comm_(new ncclComm{}) {
    comm_->channels[channelId].ring.userRanks = userRanks_.data();
    comm_->channels[channelId].ring.rankToIndex = rankToIndex_.data();
  }
  ncclComm* get() { return comm_.get(); }
  const ncclRing& ring() const { return comm_->channels[channelId_].ring; }
  const std::vector<int>& userRanks() const { return userRanks_; }
  const std::vector<int>& rankToIndex() const { return rankToIndex_; }

 private:
  std::vector<int> userRanks_;
  std::vector<int> rankToIndex_;
  int channelId_;
  std::unique_ptr<ncclComm> comm_;
};
}  // namespace

TEST_F(InitMicrotest, SetupChannel_RotatedRing_ReindexesFromLocalRank) {
  const int nRanks = 4, localRank = 3, channelId = 0;
  int ringRanks[nRanks] = {2, 0, 3, 1};
  SetupChannelComm c(nRanks, channelId);
  ASSERT_EQ(ncclSuccess, setupChannel(c.get(), channelId, localRank, nRanks, ringRanks));

  EXPECT_EQ(1, c.ring().index);
  EXPECT_EQ(std::vector<int>({3, 1, 2, 0}), c.userRanks());
  EXPECT_EQ(localRank, c.userRanks()[0]) << "userRanks must start at the local rank";
  for (int i = 0; i < nRanks; ++i) EXPECT_EQ(i, c.rankToIndex()[c.userRanks()[i]]) << "i=" << i;
}

TEST_F(InitMicrotest, SetupChannel_IdentityRing_Rank0_IsIdentity) {
  const int nRanks = 4, localRank = 0, channelId = 0;
  int ringRanks[nRanks] = {0, 1, 2, 3};
  SetupChannelComm c(nRanks, channelId);
  ASSERT_EQ(ncclSuccess, setupChannel(c.get(), channelId, localRank, nRanks, ringRanks));

  EXPECT_EQ(0, c.ring().index);
  EXPECT_EQ(std::vector<int>({0, 1, 2, 3}), c.userRanks());
  EXPECT_EQ(std::vector<int>({0, 1, 2, 3}), c.rankToIndex());
}

TEST_F(InitMicrotest, SetupChannel_RotatedRing_Rank0_IndexIsZero) {
  const int nRanks = 4, localRank = 0, channelId = 0;
  int ringRanks[nRanks] = {2, 3, 0, 1};
  SetupChannelComm c(nRanks, channelId);
  ASSERT_EQ(ncclSuccess, setupChannel(c.get(), channelId, localRank, nRanks, ringRanks));

  EXPECT_EQ(0, c.ring().index);
  EXPECT_EQ(std::vector<int>({0, 1, 2, 3}), c.userRanks());
}

TEST_F(InitMicrotest, SetupChannel_SingleRank_TrivialRing) {
  const int nRanks = 1, localRank = 0, channelId = 0;
  int ringRanks[nRanks] = {0};
  SetupChannelComm c(nRanks, channelId);
  ASSERT_EQ(ncclSuccess, setupChannel(c.get(), channelId, localRank, nRanks, ringRanks));

  EXPECT_EQ(0, c.ring().index);
  EXPECT_EQ(std::vector<int>({0}), c.userRanks());
  EXPECT_EQ(std::vector<int>({0}), c.rankToIndex());
}

TEST_F(InitMicrotest, SetupChannel_InitChannelFails_PropagatesAndLeavesRingUntouched) {
  const int nRanks = 4, localRank = 3, channelId = 0;
  g_initChannelResult = ncclInternalError;
  int ringRanks[nRanks] = {2, 0, 3, 1};
  SetupChannelComm c(nRanks, channelId);
  EXPECT_EQ(ncclInternalError, setupChannel(c.get(), channelId, localRank, nRanks, ringRanks));
  EXPECT_EQ(std::vector<int>({-1, -1, -1, -1}), c.userRanks());
}

// NCCLCHECK returns only when the result is neither ncclSuccess NOR ncclInProgress, so this arm still builds the ring.
TEST_F(InitMicrotest, SetupChannel_InitChannelInProgress_ContinuesAndSucceeds) {
  const int nRanks = 4, localRank = 3, channelId = 0;
  g_initChannelResult = ncclInProgress;
  int ringRanks[nRanks] = {2, 0, 3, 1};
  SetupChannelComm c(nRanks, channelId);
  EXPECT_EQ(ncclSuccess, setupChannel(c.get(), channelId, localRank, nRanks, ringRanks));
  EXPECT_EQ(std::vector<int>({3, 1, 2, 0}), c.userRanks());
}

// LATENT BUG (init.cc:1189-1193): setupChannel checks neither that `rank` nor that rank 0 is a member of the ring.
TEST_F(InitMicrotest, SetupChannel_RankNotInRing_SilentlyTreatsIndexZeroAsSelf) {
  const int nRanks = 4, localRank = 7, channelId = 0;  // localRank 7 is not in the ring
  int ringRanks[nRanks] = {1, 2, 3, 0};
  SetupChannelComm c(nRanks, channelId);
  ASSERT_EQ(ncclSuccess, setupChannel(c.get(), channelId, localRank, nRanks, ringRanks));

  EXPECT_EQ(1, c.ring().index);
  EXPECT_EQ(std::vector<int>({1, 2, 3, 0}), c.userRanks());
  EXPECT_EQ(std::vector<int>({3, 0, 1, 2}), c.rankToIndex());
}

// Memory safety needs every entry < nranks but NOT distinctness, so a ring with a duplicate and no rank 0 is legal.
TEST_F(InitMicrotest, SetupChannel_RankZeroNotInRing_MisrotatesAndLeavesHole) {
  const int nRanks = 4, localRank = 2, channelId = 0;
  int ringRanks[nRanks] = {1, 1, 2, 3};
  SetupChannelComm c(nRanks, channelId);
  ASSERT_EQ(ncclSuccess, setupChannel(c.get(), channelId, localRank, nRanks, ringRanks));

  EXPECT_EQ(2, c.ring().index) << "measured from a rank 0 that is not in the ring";
  EXPECT_EQ(std::vector<int>({2, 3, 1, 1}), c.userRanks());
  // rankToIndex[0] is the builder's -1 fill: nothing ever wrote it.
  EXPECT_EQ(std::vector<int>({-1, 3, 0, 1}), c.rankToIndex());
}

// A 4-cycle is the smallest shape that tells `rankToIndex[userRanks[i]]=i` apart from `rankToIndex[i]=userRanks[i]`.
TEST_F(InitMicrotest, SetupChannel_NonInvolutiveRotation_PinsRankToIndex) {
  const int nRanks = 4, localRank = 1, channelId = 0;
  int ringRanks[nRanks] = {0, 1, 2, 3};
  SetupChannelComm c(nRanks, channelId);
  ASSERT_EQ(ncclSuccess, setupChannel(c.get(), channelId, localRank, nRanks, ringRanks));

  EXPECT_EQ(std::vector<int>({1, 2, 3, 0}), c.userRanks());
  EXPECT_EQ(std::vector<int>({3, 0, 1, 2}), c.rankToIndex()) << "not the forward map";
}

TEST_F(InitMicrotest, SetupChannel_NonZeroChannelId_UsesThatChannel) {
  const int nRanks = 4, localRank = 3, channelId = 2;
  int ringRanks[nRanks] = {2, 0, 3, 1};
  SetupChannelComm c(nRanks, channelId);
  ASSERT_EQ(ncclSuccess, setupChannel(c.get(), channelId, localRank, nRanks, ringRanks));

  EXPECT_EQ(1, c.ring().index);
  EXPECT_EQ(std::vector<int>({3, 1, 2, 0}), c.userRanks());
  EXPECT_EQ(channelId, g_initChannelLastId) << "the channelId must be forwarded, not hardcoded";
}

namespace {
std::unique_ptr<ncclComm> MakeParentComm(int nRanks, int rank) {
  auto parent = std::unique_ptr<ncclComm>(new ncclComm{});
  parent->nRanks = nRanks;
  parent->rank = rank;
  parent->bootstrap = nullptr;  // the allgather seam ignores it
  return parent;
}

// A real allgather GATHERS our slot rather than writing it, so entry [selfRank] is ASSERTED here, never overwritten.
void InstallSplitInfoTable(int selfRank, std::vector<std::pair<int, int>> colorKey) {
  g_bootstrapAllGather = [selfRank, colorKey](void*, void* allData, int size) {
    if (size != static_cast<int>(sizeof(commSplitInfo))) {
      ADD_FAILURE() << "allgather element size " << size << ", expected "
                    << sizeof(commSplitInfo);
      return ncclInternalError;
    }
    if (selfRank < 0 || selfRank >= static_cast<int>(colorKey.size())) {
      ADD_FAILURE() << "selfRank " << selfRank << " outside the " << colorKey.size()
                    << "-entry table: the own-slot oracle would be silently skipped";
    }
    auto* info = static_cast<commSplitInfo*>(allData);
    for (size_t i = 0; i < colorKey.size(); ++i) {
      if (static_cast<int>(i) == selfRank) {
        if (info[i].color != colorKey[i].first || info[i].key != colorKey[i].second) {
          ADD_FAILURE() << "rank " << selfRank << " published (" << info[i].color << ","
                        << info[i].key << "), expected (" << colorKey[i].first << ","
                        << colorKey[i].second << ")";
        }
        continue;
      }
      info[i].color = colorKey[i].first;
      info[i].key = colorKey[i].second;
    }
    return ncclSuccess;
  };
}
}  // namespace

TEST_F(InitMicrotest, GetParentRanks_NoExclusions_KeepsEveryRank) {
  int out[4] = {-1, -1, -1, -1};
  int nRanks = -1, myRank = -1;
  ASSERT_EQ(ncclSuccess, getParentRanks(/*parentRanks=*/4, /*parentRank=*/2, nullptr,
                                        /*excludeRanksCount=*/0, &nRanks, &myRank, out));
  EXPECT_EQ(4, nRanks);
  EXPECT_EQ(2, myRank);
  EXPECT_EQ(std::vector<int>({0, 1, 2, 3}), std::vector<int>(out, out + 4));
}

TEST_F(InitMicrotest, GetParentRanks_ExcludesListedRanks_CompactsAndRemapsMyRank) {
  int exclude[2] = {1, 3};
  int out[5] = {-1, -1, -1, -1, -1};
  int nRanks = -1, myRank = -1;
  ASSERT_EQ(ncclSuccess, getParentRanks(/*parentRanks=*/5, /*parentRank=*/4, exclude,
                                        /*excludeRanksCount=*/2, &nRanks, &myRank, out));
  EXPECT_EQ(3, nRanks);
  EXPECT_EQ(2, myRank) << "rank 4 is the 3rd survivor, so its new rank is 2";
  EXPECT_EQ(std::vector<int>({0, 2, 4}), std::vector<int>(out, out + 3));
}

// Not a reachable defect: the sole caller rejects self-exclusion first (bsearch at init.cc:4039).
TEST_F(InitMicrotest, GetParentRanks_ExcludingCaller_LeavesMyRankUnwritten) {
  int exclude[1] = {2};
  int out[4] = {-1, -1, -1, -1};
  int nRanks = -1;
  int myRank = 0x5EED;  // sentinel: must survive untouched
  ASSERT_EQ(ncclSuccess, getParentRanks(/*parentRanks=*/4, /*parentRank=*/2, exclude,
                                        /*excludeRanksCount=*/1, &nRanks, &myRank, out));
  EXPECT_EQ(3, nRanks);
  EXPECT_EQ(0x5EED, myRank) << "getParentRanks itself does not re-check self-exclusion";
  EXPECT_EQ(std::vector<int>({0, 1, 3}), std::vector<int>(out, out + 3));
}

TEST_F(InitMicrotest, GetParentRanks_ExcludeAll_ReturnsZeroRanks) {
  int exclude[3] = {0, 1, 2};
  int out[3] = {-1, -1, -1};
  int nRanks = -1, myRank = -1;
  ASSERT_EQ(ncclSuccess, getParentRanks(/*parentRanks=*/3, /*parentRank=*/0, exclude,
                                        /*excludeRanksCount=*/3, &nRanks, &myRank, out));
  EXPECT_EQ(0, nRanks);
  EXPECT_EQ(std::vector<int>({-1, -1, -1}), std::vector<int>(out, out + 3))
      << "nothing should have been written";
}

// Not a reachable defect: the sole caller rejects duplicate exclusions first (ncclCommInitChildComm).
TEST_F(InitMicrotest, GetParentRanks_DuplicateExclusion_EvictsAnExtraRank) {
  int exclude[2] = {1, 1};  // sorted, but the same rank twice
  int out[4] = {-1, -1, -1, -1};
  int nRanks = -1, myRank = -1;
  ASSERT_EQ(ncclSuccess, getParentRanks(/*parentRanks=*/4, /*parentRank=*/3, exclude,
                                        /*excludeRanksCount=*/2, &nRanks, &myRank, out));
  EXPECT_EQ(2, nRanks) << "count comes from the arithmetic, not the loop";
  EXPECT_EQ(std::vector<int>({0, 2, 3}), std::vector<int>(out, out + 3))
      << "three ranks were written, but the caller is told there are two";
  EXPECT_EQ(2, myRank);
  EXPECT_GE(myRank, nRanks) << "rank 3's index is one past the end of its own comm";
}

TEST_F(InitMicrotest, CommGetSplitInfo_NoColor_ReturnsEarlyWithoutTouchingOutputs) {
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/1);
  InstallSplitInfoTable(/*selfRank=*/1, {{7, 0}, {NCCL_SPLIT_NOCOLOR, 0}, {7, 2}, {7, 3}});
  int parentRanks[4] = {-1, -1, -1, -1};
  int nRanks = 0x1234, myRank = 0x5678;  // sentinels
  ASSERT_EQ(ncclSuccess, commGetSplitInfo(nullptr, parent.get(), NCCL_SPLIT_NOCOLOR,
                                          /*key=*/0, &nRanks, &myRank, parentRanks));
  EXPECT_EQ(0x1234, nRanks) << "NOCOLOR must leave the outputs alone";
  EXPECT_EQ(0x5678, myRank);
}

TEST_F(InitMicrotest, CommGetSplitInfo_SortedKeys_PreservesOrder) {
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/1);
  InstallSplitInfoTable(/*selfRank=*/1, {{7, 0}, {7, 1}, {7, 2}, {7, 3}});
  int parentRanks[4] = {-1, -1, -1, -1};
  int nRanks = -1, myRank = -1;
  ASSERT_EQ(ncclSuccess, commGetSplitInfo(nullptr, parent.get(), /*color=*/7, /*key=*/1,
                                          &nRanks, &myRank, parentRanks));
  EXPECT_EQ(4, nRanks);
  EXPECT_EQ(1, myRank);
  EXPECT_EQ(std::vector<int>({0, 1, 2, 3}), std::vector<int>(parentRanks, parentRanks + 4));
}

// EQUIVALENT MUTANT: `r > insert` -> `r >= insert` at init.cc:2508 -- the extra write is overwritten by :2510.
TEST_F(InitMicrotest, CommGetSplitInfo_UnsortedKeys_InsertionSortsByKey) {
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/1);
  InstallSplitInfoTable(/*selfRank=*/1, {{7, 3}, {7, 1}, {7, 2}, {7, 0}});
  int parentRanks[4] = {-1, -1, -1, -1};
  int nRanks = -1, myRank = -1;
  ASSERT_EQ(ncclSuccess, commGetSplitInfo(nullptr, parent.get(), /*color=*/7, /*key=*/1,
                                          &nRanks, &myRank, parentRanks));
  EXPECT_EQ(4, nRanks);
  // Ordered by key: rank3(key0), rank1(key1), rank2(key2), rank0(key3).
  EXPECT_EQ(std::vector<int>({3, 1, 2, 0}), std::vector<int>(parentRanks, parentRanks + 4));
  EXPECT_EQ(1, myRank) << "our parent rank 1 holds key 1, so we sort to position 1";
}

TEST_F(InitMicrotest, CommGetSplitInfo_MixedColors_SelectsOnlyMatching) {
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/2);
  InstallSplitInfoTable(/*selfRank=*/2, {{7, 0}, {9, 1}, {7, 2}, {9, 3}});
  int parentRanks[4] = {0, 0, 0, 0};  // NOT -1: that is what the 0xff memset writes
  int nRanks = -1, myRank = -1;
  ASSERT_EQ(ncclSuccess, commGetSplitInfo(nullptr, parent.get(), /*color=*/7, /*key=*/2,
                                          &nRanks, &myRank, parentRanks));
  EXPECT_EQ(2, nRanks);
  EXPECT_EQ(std::vector<int>({0, 2}), std::vector<int>(parentRanks, parentRanks + 2));
  EXPECT_EQ(1, myRank);
  EXPECT_EQ(-1, parentRanks[2]) << "the 0xff memset must have filled the tail";
}

// The comparator is `<=`, so an equal key inserts AFTER the incumbent; `<` would reverse the tie order.
TEST_F(InitMicrotest, CommGetSplitInfo_EqualKeys_TieBreaksByParentRank) {
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/3);
  InstallSplitInfoTable(/*selfRank=*/3, {{7, 5}, {7, 5}, {7, 5}, {7, 5}});
  int parentRanks[4] = {-1, -1, -1, -1};
  int nRanks = -1, myRank = -1;
  ASSERT_EQ(ncclSuccess, commGetSplitInfo(nullptr, parent.get(), /*color=*/7, /*key=*/5,
                                          &nRanks, &myRank, parentRanks));
  EXPECT_EQ(4, nRanks);
  EXPECT_EQ(std::vector<int>({0, 1, 2, 3}), std::vector<int>(parentRanks, parentRanks + 4));
  EXPECT_EQ(3, myRank);
}

TEST_F(InitMicrotest, CommGetSplitInfo_CallocFails_ReturnsSystemError) {
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/1);
  InstallSplitInfoTable(/*selfRank=*/1, {{7, 0}, {7, 1}, {7, 2}, {7, 3}});
  g_callocFailAt = 0;  // the info table
  int parentRanks[4] = {-1, -1, -1, -1};
  int nRanks = -1, myRank = -1;
  EXPECT_EQ(ncclSystemError, commGetSplitInfo(nullptr, parent.get(), /*color=*/7, /*key=*/1,
                                              &nRanks, &myRank, parentRanks));
}

TEST_F(InitMicrotest, CommGetSplitInfo_AllGatherFails_PropagatesError) {
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/1);
  g_bootstrapAllGather = [](void*, void*, int) { return ncclInternalError; };
  int parentRanks[4] = {-1, -1, -1, -1};
  int nRanks = -1, myRank = -1;
  EXPECT_EQ(ncclInternalError, commGetSplitInfo(nullptr, parent.get(), /*color=*/7, /*key=*/1,
                                                &nRanks, &myRank, parentRanks));
  EXPECT_EQ(-1, nRanks) << "outputs untouched on the failure path";
}

namespace {
// Global ranks are handed out node by node, matching how the real topology numbers them.
class P2pScheduleComm {
 public:
  P2pScheduleComm(int nNodes, int node, int localRank, int nRanks, int maxLocalRanks,
                  std::initializer_list<int> localRanksPerNode)
      : nodeRanks_(localRanksPerNode.size()), comm_(new ncclComm{}) {
    // A mismatch would read past the end of nodeRanks_ -- harness UB that would be misattributed to the unit.
    assert(nNodes <= static_cast<int>(localRanksPerNode.size()) &&
           "P2pScheduleComm: nNodes exceeds the localRanksPerNode list");
    rankTables_.reserve(localRanksPerNode.size());  // keep .data() pointers stable
    int nextRank = 0, i = 0;
    for (int lr : localRanksPerNode) {
      rankTables_.emplace_back(lr > 0 ? lr : 0);
      for (int r = 0; r < lr; ++r) rankTables_.back()[r] = nextRank++;
      nodeRanks_[i].localRanks = lr;
      nodeRanks_[i].localRankToRank = rankTables_.back().data();
      ++i;
    }
    schedule_.resize(nRanks > 0 ? nRanks : 0);
    // NCCL 2.32.6 also counts NET receive peers per schedule group: it reads the caller's own node
    // (localRanks/localRankToRank/peerInfo hostHash) and classifies a peer as NET when
    // ncclTopoRankToIndex cannot find it in comm->topo. Model one host per node whose topo holds
    // exactly that node's GPUs.
    peerInfo_.resize(std::max(nRanks, nextRank) > 0 ? std::max(nRanks, nextRank) : 0);
    for (size_t n = 0; n < rankTables_.size(); ++n)
      for (int r : rankTables_[n]) peerInfo_[r].hostHash = 0x1000 + n;
    const bool haveNode = node < static_cast<int>(rankTables_.size());
    const std::vector<int>* own = haveNode ? &rankTables_[node] : nullptr;
    topo_->nodes[GPU].count = own ? static_cast<int>(own->size()) : 0;
    for (int i = 0; own && i < static_cast<int>(own->size()); ++i) topo_->nodes[GPU].nodes[i].gpu.rank = (*own)[i];
    comm_->rank = (own && localRank < static_cast<int>(own->size())) ? (*own)[localRank] : 0;
    comm_->localRanks = own ? static_cast<int>(own->size()) : 0;
    comm_->localRankToRank = own ? const_cast<int*>(own->data()) : nullptr;
    comm_->peerInfo = peerInfo_.data();
    comm_->topo = topo_.get();
    comm_->p2pnChannels = 1;
    comm_->p2pnChannelsPerPeer = 1;
    comm_->nNodes = nNodes;
    comm_->node = node;
    comm_->localRank = localRank;
    comm_->nRanks = nRanks;
    comm_->maxLocalRanks = maxLocalRanks;
    comm_->nodeRanks = nodeRanks_.data();
    comm_->p2pSchedule = schedule_.data();
  }
  ncclComm* get() { return comm_.get(); }
  int sendRank(int round) const { return schedule_[round].sendRank; }
  int recvRank(int round) const { return schedule_[round].recvRank; }

 private:
  std::vector<ncclNodeRanks> nodeRanks_;
  std::vector<std::vector<int>> rankTables_;
  std::vector<ncclComm::P2pSchedulePair> schedule_;
  std::vector<ncclPeerInfo> peerInfo_;
  std::unique_ptr<ncclTopoSystem> topo_{new ncclTopoSystem{}};
  std::unique_ptr<ncclComm> comm_;
};

}  // namespace

// DEAD BRANCH (init.cc:1331): the gcd loop at :1314-1317 forces groupSize to divide every localRanks. Do not chase it.

// A negative NCCL_P2P_SCHEDULE_GROUP_SIZE yields a negative nGroups, so ncclCalloc is asked for a bogus size and fails.
TEST_F(InitMicrotest, P2pSchedule_NegativeGroupSizeParam_FailsInAllocation) {
  SetParams({{"P2P_SCHEDULE_GROUP_SIZE", -2}});
  P2pScheduleComm c(/*nNodes=*/2, /*node=*/0, /*localRank=*/0, /*nRanks=*/8,
                    /*maxLocalRanks=*/4, {4, 4});
  EXPECT_EQ(ncclSystemError, ncclP2pSchedule(c.get()));
}

// ERANGE is checked (param.cc:93-97) but the int64->int narrowing at :1313 is not, so GROUP_SIZE=0 or 2^32 SIGFPEs.
TEST_F(InitMicrotest, P2pSchedule_ZeroGroupSizeParam_DiesOnDivideByZero) {
  SetParams({{"P2P_SCHEDULE_GROUP_SIZE", 0}});
  P2pScheduleComm c(/*nNodes=*/2, /*node=*/0, /*localRank=*/0, /*nRanks=*/8,
                    /*maxLocalRanks=*/4, {4, 4});
  // Pin the signal: EXPECT_DEATH("") would also accept ::abort(), _exit(1) or a null deref at the same spot.
  EXPECT_EXIT(
      {
        DisableCoreDumpsForExpectedCrash();
        (void)ncclP2pSchedule(c.get());
      },
      ::testing::KilledBySignal(SIGFPE), "");
}

TEST_F(InitMicrotest, P2pSchedule_SingleNode_BuildsFullSchedule) {
  // nNodes == 1 -> groupSize comes from maxLocalRanks, not the param.
  P2pScheduleComm c(/*nNodes=*/1, /*node=*/0, /*localRank=*/0, /*nRanks=*/4,
                    /*maxLocalRanks=*/4, {4});
  ASSERT_EQ(ncclSuccess, ncclP2pSchedule(c.get()));
  const int expectSend[4] = {0, 1, 2, 3};
  const int expectRecv[4] = {0, 3, 2, 1};
  for (int r = 0; r < 4; ++r) {
    EXPECT_EQ(expectSend[r], c.sendRank(r)) << "round " << r;
    EXPECT_EQ(expectRecv[r], c.recvRank(r)) << "round " << r;
  }
}

TEST_F(InitMicrotest, P2pSchedule_MultiNode_Rank1OnNode1_FullScheduleContents) {
  // localRank=1 matters: at localRank=0 both `local` and `group` are identically 0, hiding the whole group walk.
  SetParams({{"P2P_SCHEDULE_GROUP_SIZE", 2}});
  P2pScheduleComm c(/*nNodes=*/2, /*node=*/1, /*localRank=*/1, /*nRanks=*/8,
                    /*maxLocalRanks=*/4, {4, 4});
  ASSERT_EQ(ncclSuccess, ncclP2pSchedule(c.get()));
  // groupSize=2, nGroups=4, group=2 after the node-1 offset, local=1.
  const int expectSend[8] = {5, 4, 7, 6, 3, 2, 1, 0};
  const int expectRecv[8] = {5, 4, 3, 2, 7, 6, 1, 0};
  for (int r = 0; r < 8; ++r) {
    EXPECT_EQ(expectSend[r], c.sendRank(r)) << "send round " << r;
    EXPECT_EQ(expectRecv[r], c.recvRank(r)) << "recv round " << r;
  }
}

TEST_F(InitMicrotest, P2pSchedule_IndivisibleLocalRanks_ShrinksGroupSizeByGcd) {
  // The chosen groupSize is unobservable from outside, so pin it via the INFO at init.cc:1348.
  P2pScheduleComm c(/*nNodes=*/1, /*node=*/0, /*localRank=*/0, /*nRanks=*/6,
                    /*maxLocalRanks=*/4, {6});
  std::string log;
  ncclResult_t res = ncclInternalError;
  {
    ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
    log = RcclUnitTesting::CaptureLog([&] { res = ncclP2pSchedule(c.get()); });
  }
  EXPECT_EQ(ncclSuccess, res);
  EXPECT_TRUE(LogHas(log, "group size used is 2")) << "actual log:\n" << log;
}

// EQUIVALENT MUTANT: dropping `|| localRanks < groupSize` at :1316 -- the first disjunct fires unless localRanks==0.
TEST_F(InitMicrotest, P2pSchedule_EmptyNode_SkipsGroupLoop) {
  // localRanks=0 on node 1 -> nGroupsInNode = 0, so the inner loop at init.cc:1337 is entered zero times.
  SetParams({{"P2P_SCHEDULE_GROUP_SIZE", 4}});
  P2pScheduleComm c(/*nNodes=*/2, /*node=*/0, /*localRank=*/0, /*nRanks=*/4,
                    /*maxLocalRanks=*/4, {4, 0});
  EXPECT_EQ(ncclSuccess, ncclP2pSchedule(c.get()));
}

TEST_F(InitMicrotest, P2pSchedule_NonPow2Groups_ScheduleContents) {
  // nGroups=3 with nGroupsPow2=4 takes the false arm of `if (groupDelta < nGroups)` and exposes the :1355 wrap bias.
  P2pScheduleComm c(/*nNodes=*/1, /*node=*/0, /*localRank=*/3, /*nRanks=*/6,
                    /*maxLocalRanks=*/2, {6});
  ASSERT_EQ(ncclSuccess, ncclP2pSchedule(c.get()));
  const int expectSend[6] = {3, 2, 5, 4, 1, 0};
  const int expectRecv[6] = {3, 2, 1, 0, 5, 4};
  for (int r = 0; r < 6; ++r) {
    EXPECT_EQ(expectSend[r], c.sendRank(r)) << "send round " << r;
    EXPECT_EQ(expectRecv[r], c.recvRank(r)) << "recv round " << r;
  }
}

// LATENT BUG (init.cc:1346): this return fires before the free() at :1370-1371, leaking groupToNode and groupToLocal.
// LATENT BUG (init.cc:1334): the same leak on the sibling return, but behind the dead branch above.
TEST_F(InitMicrotest, P2pSchedule_GroupCountMismatch_ReturnsInternalError) {
  // nRanks=8 with only 4 local ranks -> nGroups=2 but groupCount=1.
  P2pScheduleComm c(/*nNodes=*/1, /*node=*/0, /*localRank=*/0, /*nRanks=*/8,
                    /*maxLocalRanks=*/4, {4});
  ncclResult_t res = ncclSuccess;
  const std::string log =
      RcclUnitTesting::CaptureLog([&] { res = ncclP2pSchedule(c.get()); });
  EXPECT_EQ(ncclInternalError, res);
  EXPECT_TRUE(LogHas(log, "Group creation failed")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, P2pSchedule_RoundMismatch_ReturnsInternalError) {
  // nRanks=6 with groupSize=4 -> nGroups=1, so only 4 rounds are emitted and the final round==nRanks check fails.
  P2pScheduleComm c(/*nNodes=*/1, /*node=*/0, /*localRank=*/0, /*nRanks=*/6,
                    /*maxLocalRanks=*/4, {4});
  ncclResult_t res = ncclSuccess;
  const std::string log =
      RcclUnitTesting::CaptureLog([&] { res = ncclP2pSchedule(c.get()); });
  EXPECT_EQ(ncclInternalError, res);
  EXPECT_TRUE(LogHas(log, "P2p schedule creation has bugs")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, P2pSchedule_FirstCallocFails_ReturnsSystemError) {
  g_callocFailAt = 0;  // groupToNode
  P2pScheduleComm c(/*nNodes=*/1, /*node=*/0, /*localRank=*/0, /*nRanks=*/4,
                    /*maxLocalRanks=*/4, {4});
  EXPECT_EQ(ncclSystemError, ncclP2pSchedule(c.get()));
}

// LATENT BUG (init.cc:1328): the second ncclCalloc's NCCLCHECK returns with groupToNode allocated and never freed.
TEST_F(InitMicrotest, P2pSchedule_SecondCallocFails_ReturnsSystemError) {
  g_callocFailAt = 1;  // groupToLocal
  P2pScheduleComm c(/*nNodes=*/1, /*node=*/0, /*localRank=*/0, /*nRanks=*/4,
                    /*maxLocalRanks=*/4, {4});
  EXPECT_EQ(ncclSystemError, ncclP2pSchedule(c.get()));
}

// NCCL 2.32.6: the per-epoch NET receive peer range. 2 nodes x 4 ranks, groupSize 2 -> 4 groups, the two on
// node 1 use NET. With p2pnChannels/p2pnChannelsPerPeer = 4 one epoch spans all groups. PXN folds a group's
// 2 ranks into divUp(2, 4 GPUs/host) = 1 peer, so the epoch sees 2 NET peers; without PXN it sees 4.
TEST_F(InitMicrotest, P2pSchedule_NetGroups_RecordA2aPeerRange_PxnAggregates) {
  SetParams({{"P2P_SCHEDULE_GROUP_SIZE", 2}});
  P2pScheduleComm c(/*nNodes=*/2, /*node=*/0, /*localRank=*/0, /*nRanks=*/8,
                    /*maxLocalRanks=*/4, {4, 4});
  c.get()->p2pnChannels = 4;
  ASSERT_EQ(ncclSuccess, ncclP2pSchedule(c.get()));
  EXPECT_EQ(2, c.get()->p2pA2aMinPeers);
  EXPECT_EQ(2, c.get()->p2pA2aMaxPeers);
}

TEST_F(InitMicrotest, P2pSchedule_NetGroups_RecordA2aPeerRange_NoPxnCountsEveryRank) {
  SetParams({{"P2P_SCHEDULE_GROUP_SIZE", 2}});
  g_pxnDisable = [](ncclComm*) { return 1; };
  P2pScheduleComm c(/*nNodes=*/2, /*node=*/0, /*localRank=*/0, /*nRanks=*/8,
                    /*maxLocalRanks=*/4, {4, 4});
  c.get()->p2pnChannels = 4;
  ASSERT_EQ(ncclSuccess, ncclP2pSchedule(c.get()));
  EXPECT_EQ(4, c.get()->p2pA2aMinPeers);
  EXPECT_EQ(4, c.get()->p2pA2aMaxPeers);
}

// 3 nodes x 4 ranks, groupSize 2 -> 6 groups, visited as recv groups 0,5,3,4,1,2; only 0 and 1 are local.
// p2pnChannels 2 puts two groups in each epoch: {0,5} {3,4} {1,2} -> 2, 4 and 2 NET peers without PXN.
TEST_F(InitMicrotest, P2pSchedule_NetGroups_A2aPeerRangeSpansUnevenEpochs) {
  SetParams({{"P2P_SCHEDULE_GROUP_SIZE", 2}});
  g_pxnDisable = [](ncclComm*) { return 1; };
  P2pScheduleComm c(/*nNodes=*/3, /*node=*/0, /*localRank=*/0, /*nRanks=*/12,
                    /*maxLocalRanks=*/4, {4, 4, 4});
  c.get()->p2pnChannels = 2;
  ASSERT_EQ(ncclSuccess, ncclP2pSchedule(c.get()));
  EXPECT_EQ(2, c.get()->p2pA2aMinPeers);
  EXPECT_EQ(4, c.get()->p2pA2aMaxPeers);
}

// Same 6 groups, but p2pnChannels 4 over p2pnChannelsPerPeer 4 makes an epoch one group wide, so the
// local groups 0 and 1 are epochs of their own with no NET peers and every other epoch sees exactly 2.
// Keeping the divisor matters here: without it an epoch would span 4 groups and the max would be 6.
// Keeping the zero skip matters too: the local epochs would otherwise drag the min to 0.
TEST_F(InitMicrotest, P2pSchedule_NetGroups_A2aPeerRangeSkipsLocalOnlyEpochs) {
  SetParams({{"P2P_SCHEDULE_GROUP_SIZE", 2}});
  g_pxnDisable = [](ncclComm*) { return 1; };
  P2pScheduleComm c(/*nNodes=*/3, /*node=*/0, /*localRank=*/0, /*nRanks=*/12,
                    /*maxLocalRanks=*/4, {4, 4, 4});
  c.get()->p2pnChannels = 4;
  c.get()->p2pnChannelsPerPeer = 4;
  ASSERT_EQ(ncclSuccess, ncclP2pSchedule(c.get()));
  EXPECT_EQ(2, c.get()->p2pA2aMinPeers);
  EXPECT_EQ(2, c.get()->p2pA2aMaxPeers);
}

// Every peer resolves in the local topo, so no epoch has NET peers and the INT_MAX sentinel collapses to 0.
TEST_F(InitMicrotest, P2pSchedule_SingleNode_NoNetPeers_A2aRangeIsZero) {
  P2pScheduleComm c(/*nNodes=*/1, /*node=*/0, /*localRank=*/0, /*nRanks=*/4,
                    /*maxLocalRanks=*/4, {4});
  c.get()->p2pA2aMinPeers = -1;
  c.get()->p2pA2aMaxPeers = -1;
  ASSERT_EQ(ncclSuccess, ncclP2pSchedule(c.get()));
  EXPECT_EQ(0, c.get()->p2pA2aMinPeers);
  EXPECT_EQ(0, c.get()->p2pA2aMaxPeers);
}

TEST_F(InitMicrotest, P2pSchedule_ZeroNodes_AllocatesNothingAndSucceeds) {
  // nGroups=0 drives ncclCalloc's nelem==0 arm; pow2Up(0)==1, so the delta walk ends after one skipped iteration.
  P2pScheduleComm c(/*nNodes=*/0, /*node=*/0, /*localRank=*/0, /*nRanks=*/0,
                    /*maxLocalRanks=*/1, {});
  EXPECT_EQ(ncclSuccess, ncclP2pSchedule(c.get()));
}

TEST_F(InitMicrotest, CtaPolicyIsValid_Default_True) {
  EXPECT_TRUE(ctaPolicyIsValid(NCCL_CTA_POLICY_DEFAULT));
}
TEST_F(InitMicrotest, CtaPolicyIsValid_CombinedFlags_True) {
  EXPECT_TRUE(ctaPolicyIsValid(NCCL_CTA_POLICY_EFFICIENCY | NCCL_CTA_POLICY_ZERO));
}
TEST_F(InitMicrotest, CtaPolicyIsValid_Negative_False) {
  EXPECT_FALSE(ctaPolicyIsValid(-1));
}
TEST_F(InitMicrotest, CtaPolicyIsValid_AboveMax_False) {
  const int maxPolicy =
      NCCL_CTA_POLICY_DEFAULT | NCCL_CTA_POLICY_EFFICIENCY | NCCL_CTA_POLICY_ZERO;
  EXPECT_FALSE(ctaPolicyIsValid(maxPolicy + 1));
}

namespace {
// nullptr scripts NCCL_CTA_POLICY as absent. The reset matters: the unit only ever assigns or OR-accumulates.
int RunCtaPolicyEnv(const char* value) {
  ctaPolicyEnv = NCCL_CONFIG_UNDEF_INT;
  if (value) SetMicroEnv("NCCL_CTA_POLICY", value);
  else SetMicroEnvAbsent("NCCL_CTA_POLICY");
  getEnvCtaPolicyOnce();
  return ctaPolicyEnv;
}

}  // namespace

TEST_F(InitMicrotest, GetEnvCtaPolicy_Unset_LeavesPolicyUndefined) {
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, RunCtaPolicyEnv(nullptr));
}

TEST_F(InitMicrotest, GetEnvCtaPolicy_DigitZero_SelectsDefault) {
  EXPECT_EQ(NCCL_CTA_POLICY_DEFAULT, RunCtaPolicyEnv("0"));
}
TEST_F(InitMicrotest, GetEnvCtaPolicy_DigitOne_SelectsEfficiency) {
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY, RunCtaPolicyEnv("1"));
}
TEST_F(InitMicrotest, GetEnvCtaPolicy_DigitTwo_SelectsZero) {
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, RunCtaPolicyEnv("2"));
}

// LATENT BUG (init.cc:160): the `default:` arm logs "Using DEFAULT instead" but never assigns it, leaving UNDEF.
TEST_F(InitMicrotest, GetEnvCtaPolicy_UnknownDigit_LogsDefaultButLeavesUnset) {
  int policy = NCCL_CONFIG_UNDEF_INT;
  const std::string log = CaptureInfoLog([&] { policy = RunCtaPolicyEnv("7"); });
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, policy);
  // "Unknown CTA policy" is shared with the per-token message at :174; this phrase occurs exactly once in init.cc.
  EXPECT_TRUE(LogHas(log, "Using DEFAULT instead")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, GetEnvCtaPolicy_NamedDefault_SelectsDefault) {
  EXPECT_EQ(NCCL_CTA_POLICY_DEFAULT, RunCtaPolicyEnv("DEFAULT"));
}
TEST_F(InitMicrotest, GetEnvCtaPolicy_NamedEfficiency_SelectsEfficiencyAndLogsParse) {
  int policy = NCCL_CONFIG_UNDEF_INT;
  const std::string log = CaptureInfoLog([&] { policy = RunCtaPolicyEnv("EFFICIENCY"); });
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY, policy);
  // Assert the interpolated payload, not just the sentence: a wrong policy value still satisfies the bare needle.
  EXPECT_TRUE(LogHas(log, "NCCL_CTA_POLICY=EFFICIENCY to 1")) << "actual log:\n" << log;
}
TEST_F(InitMicrotest, GetEnvCtaPolicy_NamedZero_SelectsZero) {
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, RunCtaPolicyEnv("ZERO"));
}

TEST_F(InitMicrotest, GetEnvCtaPolicy_TwoNamedModes_AccumulatesBoth) {
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY | NCCL_CTA_POLICY_ZERO,
            RunCtaPolicyEnv("EFFICIENCY|ZERO"));
}
TEST_F(InitMicrotest, GetEnvCtaPolicy_MixedCaseModes_AccumulatesBoth) {
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY | NCCL_CTA_POLICY_ZERO,
            RunCtaPolicyEnv("efficiency|ZeRo"));
}
// DEFAULT is 0x00 and so bit-invisible beside other tokens: alone is the only input that observes the strcasecmp arm.
TEST_F(InitMicrotest, GetEnvCtaPolicy_LowerCaseDefaultAlone_SelectsDefault) {
  EXPECT_EQ(NCCL_CTA_POLICY_DEFAULT, RunCtaPolicyEnv("default"));
}
// The third token must NOT be DEFAULT: it is 0x00, so ZERO|DEFAULT is bit-identical to ZERO and dropping it is unseen.
TEST_F(InitMicrotest, GetEnvCtaPolicy_UnknownTokenAmongValid_IgnoresOnlyTheUnknown) {
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO | NCCL_CTA_POLICY_EFFICIENCY,
            RunCtaPolicyEnv("ZERO|BOGUS|EFFICIENCY"));
}
TEST_F(InitMicrotest, GetEnvCtaPolicy_OnlyUnknownToken_LeavesUnsetAndLogsTwice) {
  int policy = NCCL_CONFIG_UNDEF_INT;
  const std::string log = CaptureInfoLog([&] { policy = RunCtaPolicyEnv("BOGUS"); });
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, policy);
  EXPECT_TRUE(LogHas(log, "Unknown CTA policy BOGUS")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "No valid CTA policies found")) << "actual log:\n" << log;
}
// isdigit('\0') is false, so an empty value takes the combine arm but strtok yields no token and the loop never runs.
TEST_F(InitMicrotest, GetEnvCtaPolicy_EmptyString_ParsesNoTokens) {
  int policy = NCCL_CONFIG_UNDEF_INT;
  const std::string log = CaptureInfoLog([&] { policy = RunCtaPolicyEnv(""); });
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, policy);
  EXPECT_TRUE(LogHas(log, "No valid CTA policies found")) << "actual log:\n" << log;
}

// LATENT BUG (init.cc:149): isdigit(env[0]) short-circuits the combine syntax, so "0|EFFICIENCY" drops EFFICIENCY.
TEST_F(InitMicrotest, GetEnvCtaPolicy_LeadingDigit_DropsCombinedModes) {
  EXPECT_EQ(NCCL_CTA_POLICY_DEFAULT, RunCtaPolicyEnv("0|EFFICIENCY"));
}

// LATENT BUG (init.cc:168): tokens are never trimmed, so "DEFAULT | ZERO" yields two unknown tokens and applies none.
TEST_F(InitMicrotest, GetEnvCtaPolicy_SpacesAroundPipe_NoTokensRecognized) {
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, RunCtaPolicyEnv("DEFAULT | ZERO"));
}

// The unit never clears ctaPolicyEnv, so a second call ORs into the first; production guards it with call_once.
TEST_F(InitMicrotest, GetEnvCtaPolicy_CalledTwice_AccumulatesAcrossCalls) {
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY, RunCtaPolicyEnv("EFFICIENCY"));
  SetMicroEnv("NCCL_CTA_POLICY", "ZERO");
  getEnvCtaPolicyOnce();  // deliberately NOT reset in between
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY | NCCL_CTA_POLICY_ZERO, ctaPolicyEnv);
}

namespace {
// strtok() has one process-wide save pointer (NCCL 2.32.3, NVIDIA/nccl#2361): a parser calling it on another thread
// moves this thread's position into the parser's string. Runs `parse` on a second thread while this thread is
// between strtok() calls on "a,b" and returns this thread's next token. The parser's free() is deferred so that a
// clobbered save pointer still points into live memory.
std::string NextTokenAcrossConcurrentParse(const std::function<void()>& parse) {
  char buf[] = "a,b";
  std::vector<void*> deferred;
  const char* next = nullptr;
  {
    ScopedHook microFree(g_microFree, [&](void* p) { deferred.push_back(p); });
    EXPECT_STREQ("a", strtok(buf, ","));
    std::thread(parse).join();
    next = strtok(nullptr, ",");
    EXPECT_GT(microFree.calls, 0) << "the parser's free() bypassed the deferral, so a clobbered pointer would dangle";
  }
  std::string result = next ? next : "(null)";
  for (void* p : deferred) std::free(p);
  return result;
}
}  // namespace

TEST_F(InitMicrotest, GetEnvCtaPolicy_ConcurrentParse_KeepsCallerStrtokState) {
  SetMicroEnv("NCCL_CTA_POLICY", "EFFICIENCY|ZERO");
  EXPECT_EQ("b", NextTokenAcrossConcurrentParse([] { getEnvCtaPolicyOnce(); }));
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY | NCCL_CTA_POLICY_ZERO, ctaPolicyEnv);
}

TEST_F(InitMicrotest, StrToCpuset_ConcurrentParse_KeepsCallerStrtokState) {
  ncclAffinity set;
  EXPECT_EQ("b", NextTokenAcrossConcurrentParse([&] { EXPECT_EQ(ncclSuccess, ncclStrToCpuset("1,3", &set)); }));
  // Most significant 32-bit word first: "1,3" is CPU 32 plus CPUs 0 and 1.
  EXPECT_EQ(3, CPU_COUNT(&set));
  EXPECT_TRUE(CPU_ISSET(0, &set) && CPU_ISSET(1, &set) && CPU_ISSET(32, &set));
}

TEST_F(InitMicrotest, StrListToCpuset_ConcurrentParse_KeepsCallerStrtokState) {
  ncclAffinity set;
  EXPECT_EQ("b", NextTokenAcrossConcurrentParse([&] { EXPECT_EQ(ncclSuccess, ncclStrListToCpuset("1,3", &set)); }));
  // A decimal CPU list, not a mask: the same "1,3" ncclStrToCpuset reads as a bitmask is just CPUs 1 and 3.
  EXPECT_EQ(2, CPU_COUNT(&set));
  EXPECT_TRUE(CPU_ISSET(1, &set) && CPU_ISSET(3, &set));
}

// A fresh NCCL_CONFIG_INITIALIZER passes every arm; each test perturbs exactly one field.
namespace {
ncclResult_t ParseWith(const std::function<void(ncclConfig_t&)>& tweak) {
  auto comm = std::make_unique<ncclComm>();
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  tweak(cfg);
  return ncclParseCommConfig(comm.get(), &cfg);
}
}  // namespace

TEST_F(InitMicrotest, ParseCommConfig_BadMagic_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, ParseWith([](ncclConfig_t& c) { c.magic = 0; }));
}
TEST_F(InitMicrotest, ParseCommConfig_BadBlocking_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, ParseWith([](ncclConfig_t& c) { c.blocking = 2; }));
}
TEST_F(InitMicrotest, ParseCommConfig_NegativeCgaClusterSize_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, ParseWith([](ncclConfig_t& c) { c.cgaClusterSize = -5; }));
}
TEST_F(InitMicrotest, ParseCommConfig_MinGreaterThanMaxCTAs_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, ParseWith([](ncclConfig_t& c) { c.minCTAs = 8; c.maxCTAs = 4; }));
}
TEST_F(InitMicrotest, ParseCommConfig_BadCollnetEnable_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, ParseWith([](ncclConfig_t& c) { c.collnetEnable = 2; }));
}
TEST_F(InitMicrotest, ParseCommConfig_InvalidCTAPolicy_ReturnsInvalidArgument) {
  const int maxPolicy =
      NCCL_CTA_POLICY_DEFAULT | NCCL_CTA_POLICY_EFFICIENCY | NCCL_CTA_POLICY_ZERO;
  EXPECT_EQ(ncclInvalidArgument,
            ParseWith([&](ncclConfig_t& c) { c.CTAPolicy = maxPolicy + 1; }));
}
TEST_F(InitMicrotest, ParseCommConfig_BadMaxP2pPeers_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, ParseWith([](ncclConfig_t& c) { c.maxP2pPeers = 0; }));
}
TEST_F(InitMicrotest, ParseCommConfig_ValidDefault_ReturnsSuccessAndAssigns) {
  auto comm = std::make_unique<ncclComm>();
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  EXPECT_EQ(ncclSuccess, ncclParseCommConfig(comm.get(), &cfg));
  EXPECT_EQ(1, comm->config.blocking);                       // undef -> default 1
  EXPECT_EQ(NCCL_CTA_POLICY_DEFAULT, comm->config.CTAPolicy);  // undef -> default
}

// CommCheck/PtrCheck are the REAL argcheck.cc oracles, so a "ready" comm needs valid magics and abortFlag -> 0.
namespace {
class ReadyComm {
 public:
  ReadyComm() : comm_(new ncclComm{}) {
    comm_->startMagic = comm_->endMagic = NCCL_MAGIC;
    comm_->abortFlag = &abortFlag_;  // COMPILER_ATOMIC_LOAD derefs this -> 0
  }
  ncclComm* get() { return comm_.get(); }
 private:
  uint32_t abortFlag_ = 0;
  std::unique_ptr<ncclComm> comm_;
};
}  // namespace

TEST_F(InitMicrotest, CommCount_NullComm_ReturnsInvalidArgument) {
  int c = -1;
  EXPECT_EQ(ncclInvalidArgument, ncclCommCount_impl(nullptr, &c));
}
TEST_F(InitMicrotest, CommCount_CorruptedMagic_ReturnsInvalidArgument) {
  auto comm = std::make_unique<ncclComm>();  // magics 0 -> corrupt
  int c = -1;
  EXPECT_EQ(ncclInvalidArgument, ncclCommCount_impl(comm.get(), &c));
}
TEST_F(InitMicrotest, CommCount_NullOut_ReturnsInvalidArgument) {
  ReadyComm rc;
  EXPECT_EQ(ncclInvalidArgument, ncclCommCount_impl(rc.get(), nullptr));
}
TEST_F(InitMicrotest, CommCount_ReadyComm_ReturnsNRanks) {
  ReadyComm rc;
  rc.get()->nRanks = 8;
  int c = -1;
  EXPECT_EQ(ncclSuccess, ncclCommCount_impl(rc.get(), &c));
  EXPECT_EQ(8, c);
}
TEST_F(InitMicrotest, CommCuDevice_ReadyComm_ReturnsCudaDev) {
  ReadyComm rc;
  rc.get()->cudaDev = 3;
  int d = -1;
  EXPECT_EQ(ncclSuccess, ncclCommCuDevice_impl(rc.get(), &d));
  EXPECT_EQ(3, d);
}
TEST_F(InitMicrotest, CommUserRank_ReadyComm_ReturnsRank) {
  ReadyComm rc;
  rc.get()->rank = 5;
  int r = -1;
  EXPECT_EQ(ncclSuccess, ncclCommUserRank_impl(rc.get(), &r));
  EXPECT_EQ(5, r);
}
TEST_F(InitMicrotest, GetVersion_NullOut_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, ncclGetVersion_impl(nullptr));
}
TEST_F(InitMicrotest, GetVersion_ReturnsVersionCode) {
  int v = 0;
  EXPECT_EQ(ncclSuccess, ncclGetVersion_impl(&v));
  EXPECT_EQ(NCCL_VERSION_CODE, v);
}
TEST_F(InitMicrotest, CommGetUniqueId_NullComm_ReturnsInvalidArgument) {
  ncclUniqueId id{};
  EXPECT_EQ(ncclInvalidArgument, ncclCommGetUniqueId_impl(nullptr, &id));
}

TEST_F(InitMicrotest, CommGetUniqueId_NullUniqueId_ReturnsInvalidArgument) {
  ReadyComm rc;
  EXPECT_EQ(ncclInvalidArgument, ncclCommGetUniqueId_impl(rc.get(), nullptr));
}

TEST_F(InitMicrotest, CommGetUniqueId_NotReadyComm_ReturnsInvalidArgument) {
  ReadyComm rc;
  rc.get()->asyncResult = ncclInProgress;
  ncclUniqueId id{};
  EXPECT_EQ(ncclInvalidArgument, ncclCommGetUniqueId_impl(rc.get(), &id));
  EXPECT_EQ(0, g_bcastGrowHandleCalls) << "must not broadcast for a not-ready comm";
}

TEST_F(InitMicrotest, CommGetUniqueId_HappyPath_CopiesHandleAndBroadcastsAsRoot) {
  ReadyComm rc;
  ncclUniqueId id{};
  std::memset(&id, 0xAB, sizeof(id));  // poison: the memset at init.cc:4171 must clear it
  g_bootstrapHandleMagic = 0xFEEDFACEULL;

  ASSERT_EQ(ncclSuccess, ncclCommGetUniqueId_impl(rc.get(), &id));

  ncclBootstrapHandle out{};
  std::memcpy(&out, &id, sizeof(out));
  EXPECT_EQ(0xFEEDFACEULL, out.magic);
  // init.cc:4171 zeroes the WHOLE id first, so the bytes past the handle are 0, not the 0xAB poison.
  for (size_t i = sizeof(ncclBootstrapHandle); i < sizeof(ncclUniqueId); ++i) {
    ASSERT_EQ('\0', id.internal[i]) << "id byte " << i << " was not cleared";
  }
  EXPECT_EQ(1, g_bcastGrowHandleCalls);
  EXPECT_TRUE(g_bcastGrowHandleIsRoot) << "the id owner broadcasts as root";
}

TEST_F(InitMicrotest, CommGetUniqueId_BootstrapGetUniqueIdFails_PropagatesError) {
  ReadyComm rc;
  ncclUniqueId id{};
  g_bootstrapGetUniqueIdResult = ncclSystemError;
  EXPECT_EQ(ncclSystemError, ncclCommGetUniqueId_impl(rc.get(), &id));
  EXPECT_EQ(0, g_bcastGrowHandleCalls) << "must not broadcast a handle it failed to mint";
}

TEST_F(InitMicrotest, CommGetUniqueId_BcastGrowHandleFails_PropagatesError) {
  ReadyComm rc;
  ncclUniqueId id{};
  g_bcastGrowHandleResult = ncclInternalError;
  EXPECT_EQ(ncclInternalError, ncclCommGetUniqueId_impl(rc.get(), &id));
  EXPECT_EQ(1, g_bcastGrowHandleCalls);
}

TEST_F(InitMicrotest, CommShrink_NotReadyComm_ReturnsInvalidArgument) {
  // rank 1 so the self-exclusion bsearch does not reject first.
  ReadyComm rc;
  rc.get()->rank = 1;
  rc.get()->asyncResult = ncclInProgress;
  ncclComm_t out = nullptr;
  int exclude[1] = {0};
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    res = ncclCommShrink_impl(rc.get(), exclude, /*excludeRanksCount=*/1, &out, /*config=*/nullptr,
                              /*shrinkFlags=*/0);
  });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "Attempt to use communicator before")) << log;
  EXPECT_EQ(nullptr, out);
}

TEST_F(InitMicrotest, CommShrink_ZeroExcludeCount_ReturnsInvalidArgumentViaExitPath) {
  ReadyComm rc;
  ncclComm_t out = nullptr;  // stays null -> the guard takes its FALSE arm
  int exclude[1] = {0};
  EXPECT_EQ(ncclInvalidArgument,
            ncclCommShrink_impl(rc.get(), exclude, /*excludeRanksCount=*/0, &out,
                                /*config=*/nullptr, /*shrinkFlags=*/0));
  EXPECT_EQ(nullptr, out) << "a failed shrink must not hand back a comm";
}

TEST_F(InitMicrotest, CommShrink_NullNewcomm_ReturnsInvalidArgument) {
  ReadyComm rc;
  int exclude[1] = {0};
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    res = ncclCommShrink_impl(rc.get(), exclude, /*excludeRanksCount=*/1, nullptr, /*config=*/nullptr,
                              /*shrinkFlags=*/0);
  });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "newcomm argument is NULL")) << log;
}

TEST_F(InitMicrotest, CommSplit_NullNewcomm_ReturnsInvalidArgument) {
  ReadyComm rc;
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog(
      [&] { res = ncclCommSplit_impl(rc.get(), /*color=*/1, /*key=*/0, nullptr, /*config=*/nullptr); });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "newcomm argument is NULL")) << log;
}

// Full strings, not substrings: a prefix check cannot see a changed NCCL_DEBUG level or a dropped "(run with)" hint.
TEST_F(InitMicrotest, GetErrorString_EveryResultCode_HasDistinctMessage) {
  const struct { ncclResult_t code; const char* expect; } kCases[] = {
      {ncclSuccess, "no error"},
      {ncclUnhandledCudaError, "unhandled cuda error (run with NCCL_DEBUG=INFO for details)"},
      {ncclSystemError, "unhandled system error (run with NCCL_DEBUG=INFO for details)"},
      {ncclInternalError, "internal error - please report this issue to the NCCL developers"},
      {ncclInvalidArgument, "invalid argument (run with NCCL_DEBUG=WARN for details)"},
      {ncclInvalidUsage, "invalid usage (run with NCCL_DEBUG=WARN for details)"},
      {ncclRemoteError, "remote process exited or there was a network error"},
      {ncclInProgress, "NCCL operation in progress"},
      {ncclTimeout, "timeout"},
  };
  static_assert(sizeof(kCases) / sizeof(kCases[0]) == ncclNumResults,
                "a new ncclResult_t needs a case in init.cc and a row here");
  std::vector<std::string> seen;
  for (const auto& c : kCases) {
    const char* msg = ncclGetErrorString_impl(c.code);
    ASSERT_NE(nullptr, msg) << "code " << c.code;
    EXPECT_STREQ(c.expect, msg) << "code " << c.code;
    seen.emplace_back(msg);
  }
  // Distinctness too: a copy-paste slip returning one message from two cases satisfies every per-code check above.
  std::sort(seen.begin(), seen.end());
  EXPECT_EQ(seen.end(), std::unique(seen.begin(), seen.end()))
      << "two result codes share a message";
}

TEST_F(InitMicrotest, GetErrorString_UnmappedCode_FallsBackToUnknown) {
  EXPECT_STREQ("unknown result code",
               ncclGetErrorString_impl(static_cast<ncclResult_t>(ncclNumResults)));
  EXPECT_STREQ("unknown result code", ncclGetErrorString_impl(static_cast<ncclResult_t>(-1)));
}

TEST_F(InitMicrotest, GetAsyncError_NullComm_ReturnsInvalidArgument) {
  ncclResult_t e = ncclSuccess;
  EXPECT_EQ(ncclInvalidArgument, ncclCommGetAsyncError_impl(nullptr, &e));
}
TEST_F(InitMicrotest, GetAsyncError_ReadyComm_ReturnsSuccess) {
  ReadyComm rc;
  ncclResult_t e = ncclInProgress;
  EXPECT_EQ(ncclSuccess, ncclCommGetAsyncError_impl(rc.get(), &e));
  EXPECT_EQ(ncclSuccess, e);
}

TEST_F(InitMicrotest, SetAsyncError_ValidState_StoresAndSucceeds) {
  auto comm = std::make_unique<ncclComm>();
  EXPECT_EQ(ncclSuccess, ncclCommSetAsyncError(comm.get(), ncclInProgress));
  EXPECT_EQ(ncclInProgress, comm->asyncResult);
}
TEST_F(InitMicrotest, SetAsyncError_NegativeState_ReturnsInvalidArgument) {
  auto comm = std::make_unique<ncclComm>();
  EXPECT_EQ(ncclInvalidArgument, ncclCommSetAsyncError(comm.get(), (ncclResult_t)-1));
}
TEST_F(InitMicrotest, SetAsyncError_OutOfRangeState_ReturnsInvalidArgument) {
  auto comm = std::make_unique<ncclComm>();
  EXPECT_EQ(ncclInvalidArgument, ncclCommSetAsyncError(comm.get(), (ncclResult_t)ncclNumResults));
}
TEST_F(InitMicrotest, SetAsyncError_NullComm_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, ncclCommSetAsyncError(nullptr, ncclSuccess));
}

TEST_F(InitMicrotest, EnvConfigOverride_BlockingEnv_OverridesBlocking) {
  ConfigComm c;
  EXPECT_EQ(ncclSuccess, c.Run({{"COMM_BLOCKING", 1}}));
  EXPECT_EQ(1, c.config().blocking);
}
TEST_F(InitMicrotest, EnvConfigOverride_CgaClusterSizeTooBig_ClampedToMax) {
  ConfigComm c;
  EXPECT_EQ(ncclSuccess, c.Run({{"CGA_CLUSTER_SIZE", NCCL_MAX_CGA_CLUSTER_SIZE + 1}}));
  EXPECT_EQ(NCCL_MAX_CGA_CLUSTER_SIZE, c.config().cgaClusterSize);
}
TEST_F(InitMicrotest, EnvConfigOverride_CgaClusterSizeInRange_Applied) {
  ConfigComm c;
  EXPECT_EQ(ncclSuccess, c.Run({{"CGA_CLUSTER_SIZE", 2}}));
  EXPECT_EQ(2, c.config().cgaClusterSize);
}
// TODO(AICOMRCCL-1685): a MIN_CTAS override does not apply, unlike COMM_BLOCKING on the same g_loadParam path.

namespace {
constexpr char kParentNetName[] = "parent-net";
constexpr char kChildNetName[] = "child-net";
// Deliberately odd length: the malloc seam is armed by request size, so this must not collide with another alloc.
constexpr char kUnallocatableNetName[] = "net-whose-strlen-plus-one-is-the-armed-malloc-failure-size-xyz";

// Every field differs from FillChildConfig's AND is post-validation stable, so envConfigOverride's clamps
// rewrite none of them; anything that differs after the copy is a defect, not a validation rewrite.
void FillParentConfig(ncclConfig_t& c) {
  c.size = 0x5A5A;
  c.magic = 0x00C0FFEEu;
  c.version = 0x00BEEF01u;
  c.blocking = 0;
  c.cgaClusterSize = 3;
  c.minCTAs = 5;
  c.maxCTAs = 11;
  c.netName = kParentNetName;
  c.splitShare = 1;
  c.trafficClass = 17;
  c.commName = "parent-comm";
  c.collnetEnable = 1;
  c.CTAPolicy = NCCL_CTA_POLICY_ZERO;
  c.shrinkShare = 1;
  c.nvlsCTAs = 7;
  c.nChannelsPerNetPeer = 9;
  c.nvlinkCentricSched = 1;
  c.graphUsageMode = 2;
  c.numRmaCtx = 4;
  c.maxP2pPeers = 13;
  c.graphStreamOrdering = 1;
  c.launchOrderImplicit = 1;
  c.numRmaSig = 6;
  c.rmaEagerInit = 1;
  c.hostCftMode = ncclHostCftEnable;
  c.nvlsHostMode = ncclNvlsHostModeDisableTransport;
}

void FillChildConfig(ncclConfig_t& c) {
  c.size = 0xA5A5;
  c.magic = 0x00DEAD02u;
  c.version = 0x00FEED03u;
  c.blocking = 1;
  c.cgaClusterSize = 2;
  c.minCTAs = 6;
  c.maxCTAs = 12;
  c.netName = kChildNetName;
  c.splitShare = 0;
  c.trafficClass = 18;
  c.commName = "child-comm";
  c.collnetEnable = 0;
  c.CTAPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  c.shrinkShare = 0;
  c.nvlsCTAs = 8;
  c.nChannelsPerNetPeer = 10;
  c.nvlinkCentricSched = 0;
  c.graphUsageMode = 1;
  c.numRmaCtx = 5;
  c.maxP2pPeers = 14;
  c.graphStreamOrdering = 0;
  c.launchOrderImplicit = 0;
  c.numRmaSig = 7;
  c.rmaEagerInit = 0;
  c.hostCftMode = ncclHostCftFallback;
  c.nvlsHostMode = ncclNvlsHostModeDisableSymmetricMultimem;
}

// TRIPWIRE: a new ncclConfig_t field must be added to both fills and to ExpectConfigFieldsEqual, or a
// memcpy truncated just before it would go unnoticed. Update all four sites together.
static_assert(sizeof(ncclConfig_t) == 120, "ncclConfig_t layout changed -- extend the copyCommConfig field checks");

// Field-by-field so a failure names the field. netName by content: envConfigOverride re-mallocs it.
void ExpectConfigFieldsEqual(const ncclConfig_t& want, const ncclConfig_t& got) {
  EXPECT_EQ(want.size, got.size);
  EXPECT_EQ(want.magic, got.magic);
  EXPECT_EQ(want.version, got.version);
  EXPECT_EQ(want.blocking, got.blocking);
  EXPECT_EQ(want.cgaClusterSize, got.cgaClusterSize);
  EXPECT_EQ(want.minCTAs, got.minCTAs);
  EXPECT_EQ(want.maxCTAs, got.maxCTAs);
  ASSERT_NE(nullptr, got.netName);
  EXPECT_STREQ(want.netName, got.netName);
  EXPECT_EQ(want.splitShare, got.splitShare);
  EXPECT_EQ(want.trafficClass, got.trafficClass);
  EXPECT_STREQ(want.commName, got.commName);
  EXPECT_EQ(want.collnetEnable, got.collnetEnable);
  EXPECT_EQ(want.CTAPolicy, got.CTAPolicy);
  EXPECT_EQ(want.shrinkShare, got.shrinkShare);
  EXPECT_EQ(want.nvlsCTAs, got.nvlsCTAs);
  EXPECT_EQ(want.nChannelsPerNetPeer, got.nChannelsPerNetPeer);
  EXPECT_EQ(want.nvlinkCentricSched, got.nvlinkCentricSched);
  EXPECT_EQ(want.graphUsageMode, got.graphUsageMode);
  EXPECT_EQ(want.numRmaCtx, got.numRmaCtx);
  EXPECT_EQ(want.maxP2pPeers, got.maxP2pPeers);
  EXPECT_EQ(want.graphStreamOrdering, got.graphStreamOrdering);
  EXPECT_EQ(want.launchOrderImplicit, got.launchOrderImplicit);
  EXPECT_EQ(want.numRmaSig, got.numRmaSig);
  EXPECT_EQ(want.rmaEagerInit, got.rmaEagerInit);
  EXPECT_EQ(want.hostCftMode, got.hostCftMode);
  EXPECT_EQ(want.nvlsHostMode, got.nvlsHostMode);
}

// envConfigOverride always replaces config.netName with a fresh malloc; free it so the copy tests do not leak.
// TRAP: skip the literals -- a defect that stops the override leaves one in place, and free()ing it would
// abort the process instead of letting the assertions report what actually went wrong.
struct ScopedNetName {
  explicit ScopedNetName(ncclComm* c) : comm(c) {}
  ~ScopedNetName() {
    const char* p = comm->config.netName;
    if (p != kParentNetName && p != kChildNetName && p != kUnallocatableNetName) free(const_cast<char*>(p));
  }
  ncclComm* comm;
};
}  // namespace

TEST_F(InitMicrotest, CopyCommConfig_OverwritesEveryChildConfigField) {
  auto parent = std::make_unique<ncclComm>();
  auto child = std::make_unique<ncclComm>();
  FillParentConfig(parent->config);
  FillChildConfig(child->config);  // every field differs, so a truncated memcpy leaves a stale value behind
  const ncclConfig_t want = parent->config;
  ScopedNetName freeNetName(child.get());

  ASSERT_EQ(ncclSuccess, copyCommConfig(child.get(), parent.get()));

  ExpectConfigFieldsEqual(want, child->config);
  EXPECT_STRNE(kChildNetName, child->config.netName);
  EXPECT_NE(parent->config.netName, child->config.netName);  // the override re-mallocs it; aliasing means it skipped
}

TEST_F(InitMicrotest, CopyCommConfig_LeavesParentConfigUntouched) {
  auto parent = std::make_unique<ncclComm>();
  auto child = std::make_unique<ncclComm>();
  FillParentConfig(parent->config);
  FillChildConfig(child->config);
  const ncclConfig_t want = parent->config;
  ScopedNetName freeNetName(child.get());

  ASSERT_EQ(ncclSuccess, copyCommConfig(child.get(), parent.get()));

  ExpectConfigFieldsEqual(want, parent->config);       // src/dst swapped would push the child's values here
  EXPECT_EQ(kParentNetName, parent->config.netName);   // and would retarget the parent at the child's literal
}

TEST_F(InitMicrotest, CopyCommConfig_EnvOverrideLandsOnTopOfTheCopy) {
  SetParams({{"COMM_BLOCKING", 1}});
  auto parent = std::make_unique<ncclComm>();
  auto child = std::make_unique<ncclComm>();
  FillParentConfig(parent->config);
  FillChildConfig(child->config);
  child->config.blocking = 0;  // both sides 0, so blocking==1 can only come from the override running after the copy
  ScopedNetName freeNetName(child.get());

  ASSERT_EQ(ncclSuccess, copyCommConfig(child.get(), parent.get()));

  EXPECT_EQ(1, child->config.blocking);
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, child->config.CTAPolicy);  // anchor: the copy still landed
  // The override re-mallocs netName, so aliasing the parent's buffer would mean the copy ran last.
  EXPECT_NE(parent->config.netName, child->config.netName);
  EXPECT_STREQ(kParentNetName, child->config.netName);
}

TEST_F(InitMicrotest, CopyCommConfig_CtaPolicyEnvOverridesCopiedPolicy) {
  SetMicroEnv("NCCL_CTA_POLICY", "EFFICIENCY");
  // envConfigOverride's call_once may already be burnt; parse here so ctaPolicyEnv is set whatever the shuffle order.
  getEnvCtaPolicyOnce();
  auto parent = std::make_unique<ncclComm>();
  auto child = std::make_unique<ncclComm>();
  FillParentConfig(parent->config);
  FillChildConfig(child->config);
  child->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;  // both sides ZERO, so EFFICIENCY can only come from the env
  ScopedNetName freeNetName(child.get());

  ASSERT_EQ(ncclSuccess, copyCommConfig(child.get(), parent.get()));

  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY, child->config.CTAPolicy);
  EXPECT_EQ(13, child->config.maxP2pPeers);  // anchor: the copy still landed
}

TEST_F(InitMicrotest, CopyCommConfig_EnvConfigOverrideFails_PropagatesErrorAfterCopying) {
  auto parent = std::make_unique<ncclComm>();
  auto child = std::make_unique<ncclComm>();
  FillParentConfig(parent->config);
  FillChildConfig(child->config);
  parent->config.netName = kUnallocatableNetName;
  g_mallocFailSize = std::strlen(kUnallocatableNetName) + 1;  // the only allocation envConfigOverride makes

  EXPECT_EQ(ncclSystemError, copyCommConfig(child.get(), parent.get()));

  EXPECT_EQ(nullptr, child->config.netName);                 // the failing allocation, not a stale child value
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, child->config.CTAPolicy);  // the copy still ran before the failure
  EXPECT_EQ(13, child->config.maxP2pPeers);
}

// A NULL-config child (ncclCommSplit, ncclCommShrink, existing ranks of ncclCommGrow) takes
// copyCommConfig, whose envConfigOverride puts NCCL_GRAPH_STREAM_ORDERING=0 back on top of the parent's
// ncclParseCommConfig fallback. The unsupported pair must fall back again, and say so, instead of reaching the child.
TEST_F(InitMicrotest, CopyCommConfig_StreamOrderingEnvZeroWithGraphMixing_FallsBackAndLogs) {
  SetParams({{"GRAPH_STREAM_ORDERING", 0}});
  auto parent = std::make_unique<ncclComm>();
  auto child = std::make_unique<ncclComm>();
  FillParentConfig(parent->config);  // graphUsageMode=2, graphStreamOrdering=1: a parent its own fallback corrected
  FillChildConfig(child->config);
  ScopedNetName freeNetName(child.get());

  ncclResult_t res = ncclInternalError;
  const std::string log = CaptureInfoLog([&] { res = copyCommConfig(child.get(), parent.get()); });

  ASSERT_EQ(ncclSuccess, res);
  // Anchor: the env reached the copied value, so ordering 1 below can only come from the fallback.
  EXPECT_TRUE(LogHas(log, "Comm config graphStreamOrdering reset to NCCL_GRAPH_STREAM_ORDERING=0"))
      << "actual log:\n" << log;
  EXPECT_EQ(2, child->config.graphUsageMode);
  EXPECT_EQ(1, child->config.graphStreamOrdering);
  EXPECT_TRUE(LogHas(log, "graphStreamOrdering=0 with graphUsageMode=2")) << "actual log:\n" << log;
}

// Control for the test above: without graph mixing the same env value is supported and reaches the child as-is.
TEST_F(InitMicrotest, CopyCommConfig_StreamOrderingEnvZeroWithoutGraphMixing_KeepsZeroAndIsSilent) {
  SetParams({{"GRAPH_STREAM_ORDERING", 0}});
  auto parent = std::make_unique<ncclComm>();
  auto child = std::make_unique<ncclComm>();
  FillParentConfig(parent->config);
  parent->config.graphUsageMode = 1;  // graphs without mixing: supported with ordering 0, so only mode 2 may fall back
  FillChildConfig(child->config);
  child->config.graphUsageMode = 0;  // differs from the parent's 1, so 1 below proves the copy landed
  ScopedNetName freeNetName(child.get());

  ncclResult_t res = ncclInternalError;
  const std::string log = CaptureInfoLog([&] { res = copyCommConfig(child.get(), parent.get()); });

  ASSERT_EQ(ncclSuccess, res);
  EXPECT_TRUE(LogHas(log, "Comm config graphStreamOrdering reset to NCCL_GRAPH_STREAM_ORDERING=0"))
      << "actual log:\n" << log;
  EXPECT_EQ(1, child->config.graphUsageMode);
  EXPECT_EQ(0, child->config.graphStreamOrdering);
  EXPECT_FALSE(LogHas(log, "graphStreamOrdering=0 with graphUsageMode=2")) << "actual log:\n" << log;
}

// Twin of ParseCommConfig_GraphMixingWithStreamOrderingOne_StaysOneAndIsSilent: with no env, a graph-mixing
// parent's ordering 1 reaches the child as-is, and the fallback stays silent because there is nothing to fix.
TEST_F(InitMicrotest, CopyCommConfig_GraphMixingWithStreamOrderingOne_StaysOneAndIsSilent) {
  auto parent = std::make_unique<ncclComm>();
  auto child = std::make_unique<ncclComm>();
  FillParentConfig(parent->config);  // graphUsageMode=2, graphStreamOrdering=1
  FillChildConfig(child->config);    // graphUsageMode=1, graphStreamOrdering=0, so 2 and 1 below prove the copy landed
  ScopedNetName freeNetName(child.get());

  ncclResult_t res = ncclInternalError;
  const std::string log = CaptureInfoLog([&] { res = copyCommConfig(child.get(), parent.get()); });

  ASSERT_EQ(ncclSuccess, res);
  // Anchor: no env reset either, so ordering 1 below is the parent's value, not the env's.
  EXPECT_FALSE(LogHas(log, "graphStreamOrdering reset to")) << "actual log:\n" << log;
  EXPECT_EQ(2, child->config.graphUsageMode);
  EXPECT_EQ(1, child->config.graphStreamOrdering);
  EXPECT_FALSE(LogHas(log, "graphStreamOrdering=0 with graphUsageMode=2")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, ComputeBuffSizes_SingleNodeOwner_UsesDefaultsAndSetsShared) {
  auto comm = std::make_unique<ncclComm>();
  auto sr = std::make_unique<ncclSharedResources>();
  comm->sharedRes = sr.get();
  sr->owner = comm.get();      // owner==comm -> sets sharedRes->tpP2pChunkSize
  comm->nNodes = 1;
  comm->isAllNvlink = false;   // -> p2pChunkSize from P2P_PCI_CHUNKSIZE default
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(comm.get()));
  EXPECT_EQ(1 << 22, comm->buffSizes[NCCL_PROTO_SIMPLE]);   // default from fake
  EXPECT_EQ(1 << 17, comm->p2pChunkSize);                   // P2P_PCI default
  EXPECT_EQ(comm->p2pChunkSize, sr->tpP2pChunkSize);
}

TEST_F(InitMicrotest, GetAsyncError_CommErrorWins_OverProxyGin) {
  ReadyComm rc;
  rc.get()->asyncResult = ncclSystemError;  // set before proxy/gin checks
  ncclResult_t e = ncclSuccess;
  EXPECT_EQ(ncclSuccess, ncclCommGetAsyncError_impl(rc.get(), &e));
  EXPECT_EQ(ncclSystemError, e);
}
TEST_F(InitMicrotest, GetAsyncError_ProxyError_Propagates) {
  ReadyComm rc;
  auto ps = std::make_unique<ncclProxyState>();
  ps->asyncResult = ncclSystemError;
  rc.get()->proxyState = ps.get();
  ncclResult_t e = ncclSuccess;
  EXPECT_EQ(ncclSuccess, ncclCommGetAsyncError_impl(rc.get(), &e));
  EXPECT_EQ(ncclSystemError, e);
}
TEST_F(InitMicrotest, GetAsyncError_GinError_ReturnsRemoteError) {
  ReadyComm rc;
  rc.get()->ginState.connected = true;
  g_ginHasError = true;  // ncclGinQueryLastError -> hasError
  ncclResult_t e = ncclSuccess;
  EXPECT_EQ(ncclSuccess, ncclCommGetAsyncError_impl(rc.get(), &e));
  EXPECT_EQ(ncclRemoteError, e);
}
TEST_F(InitMicrotest, GetAsyncError_GinNotConnected_SkipsTheGinQuery) {
  ReadyComm rc;
  // A loaded-but-unconnected plugin: 2.31 moved the per-plugin ncclGin pointer
  // into the per-backend records, so a loaded plugin is one active backend
  // holding it. It must be non-null for this to pin the connected check, and
  // is never dereferenced here since the guard skips the block.
  rc.get()->ginState.numActiveBackends = 1;
  rc.get()->ginState.backends[0].ncclGin = reinterpret_cast<ncclGin_t*>(0x1);
  rc.get()->ginState.connected = false;
  g_ginHasError = true;  // would surface as ncclRemoteError if queried
  ncclResult_t e = ncclSuccess;
  EXPECT_EQ(ncclSuccess, ncclCommGetAsyncError_impl(rc.get(), &e));
  EXPECT_EQ(ncclSuccess, e);
}
TEST_F(InitMicrotest, GetAsyncError_GroupJobCompletes_AndClears) {
  ReadyComm rc;
  auto gj = std::make_unique<ncclGroupJob>();
  rc.get()->groupJob = gj.get();
  ncclResult_t e = ncclInProgress;
  EXPECT_EQ(ncclSuccess, ncclCommGetAsyncError_impl(rc.get(), &e));
  EXPECT_EQ(ncclSuccess, e);
  EXPECT_EQ(nullptr, rc.get()->groupJob);  // completed -> cleared
}

// The shape that hung under NCCL_COMM_BLOCKING=0: a PyTorch watchdog and the application thread
// both polling the same comm. Reading comm->groupJob and clearing it afterwards let both see the
// same pointer and both reap it -- a second std::thread::join plus a second reference drop, which
// freed the job under the thread still inside the first join. Claiming it with one exchange makes
// the reap single-owner, so a link published N times is completed exactly N times. The link is
// republished per round rather than once so a single run covers many interleavings.
TEST_F(InitMicrotest, GetAsyncError_ConcurrentPollers_CompleteEachGroupJobLinkExactlyOnce) {
  constexpr int kRounds = 2000;
  ReadyComm rc;
  auto gj = std::make_unique<ncclGroupJob>();

  std::atomic<int> completions{0};
  ScopedHook complete(g_ncclGroupJobComplete, [&](struct ncclGroupJob*) {
    completions.fetch_add(1, std::memory_order_relaxed);
    return ncclSuccess;
  });

  // Both pollers are released by the same round bump, so they enter the claim together. One call
  // per release rather than a free-running loop keeps the recorder's label log bounded.
  std::atomic<int> round{0};
  std::atomic<bool> publishing{true};
  auto poll = [&] {
    int seen = 0;
    while (true) {
      while (round.load(std::memory_order_acquire) == seen) {
        if (!publishing.load(std::memory_order_acquire)) return;
      }
      seen = round.load(std::memory_order_acquire);
      ncclResult_t e = ncclInProgress;
      (void)ncclCommGetAsyncError_impl(rc.get(), &e);
    }
  };
  std::thread watchdog(poll);
  std::thread application(poll);

  // A lost claim shows up as a completion count above kRounds, not as a stall, but bound the wait
  // anyway so a regression that stops clearing the link reports instead of hanging the suite.
  int published = 0;
  for (; published < kRounds; ++published) {
    COMPILER_ATOMIC_STORE(&rc.get()->groupJob, gj.get(), std::memory_order_release);
    round.fetch_add(1, std::memory_order_acq_rel);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (COMPILER_ATOMIC_LOAD(&rc.get()->groupJob, std::memory_order_acquire) != nullptr &&
           std::chrono::steady_clock::now() < deadline) {
    }
    if (COMPILER_ATOMIC_LOAD(&rc.get()->groupJob, std::memory_order_acquire) != nullptr) break;
  }
  publishing.store(false, std::memory_order_release);
  round.fetch_add(1, std::memory_order_acq_rel);  // release a poller parked on the round check
  watchdog.join();
  application.join();

  ASSERT_EQ(kRounds, published) << "a published link was never claimed";
  EXPECT_EQ(kRounds, completions.load(std::memory_order_acquire))
    << "every published link must be reaped by exactly one poller";
  EXPECT_EQ(nullptr, rc.get()->groupJob);
  g_recorderLabels.clear();  // this test records thousands of labels; don't carry them forward
}

TEST_F(InitMicrotest, CheckHsaEnvSetting_AllSucceed_ReturnsSuccess) {
  ncclResult_t res = ncclUnhandledCudaError;
  const std::string log = RcclUnitTesting::CaptureLog([&] { res = checkHsaEnvSetting(); });
  EXPECT_EQ(ncclSuccess, res);  // defaults: gfx942, valid
  EXPECT_FALSE(LogHas(log, "HSA_NO_SCRATCH_RECLAIM=1 must be set")) << "actual log:\n" << log;
}
TEST_F(InitMicrotest, CheckHsaEnvSetting_RuntimeVersionFault_ReturnsUnhandledCudaError) {
  g_hipRuntimeGetVersion = [](int*) { return hipErrorInvalidValue; };
  g_hipGetDeviceProperties = [](hipDeviceProp_t*, int) -> hipError_t {
    ADD_FAILURE() << "hipGetDeviceProperties must not be called after runtime fault";
    return hipErrorInvalidValue;
  };
  EXPECT_EQ(ncclUnhandledCudaError, checkHsaEnvSetting());
}
TEST_F(InitMicrotest, CheckHsaEnvSetting_PropertiesFault_ReturnsUnhandledCudaError) {
  g_hipGetDeviceProperties = [](hipDeviceProp_t*, int) { return hipErrorInvalidValue; };
  EXPECT_EQ(ncclUnhandledCudaError, checkHsaEnvSetting());
}
TEST_F(InitMicrotest, CheckHsaEnvSetting_InvalidSetting_WarnsButSucceeds) {
  SetMicroEnv("HSA_NO_SCRATCH_RECLAIM", "0");
  g_validHsaScratch = false;
  ncclResult_t res = ncclUnhandledCudaError;
  const std::string log = RcclUnitTesting::CaptureLog([&] { res = checkHsaEnvSetting(); });
  EXPECT_EQ(ncclSuccess, res);  // the WARN arm still succeeds, so the log is the only observable
  EXPECT_TRUE(LogHas(log, "HSA_NO_SCRATCH_RECLAIM=1 must be set")) << "actual log:\n" << log;
  ASSERT_NE(nullptr, g_lastHsaScratchEnv) << "checkHsaEnvSetting must read the environment";
  EXPECT_STREQ("0", g_lastHsaScratchEnv);
}

// The real IsArchMatch oracle reads comm->topo->nodes[GPU].nodes[0].gpu.gcn.
namespace {
class TopoComm {
 public:
  explicit TopoComm(const char* gcn) : comm_(new ncclComm{}), topo_(new ncclTopoSystem{}) {
    topo_->nodes[GPU].count = 1;
    std::strncpy(topo_->nodes[GPU].nodes[0].gpu.gcn, gcn,
                 sizeof(topo_->nodes[GPU].nodes[0].gpu.gcn) - 1);
    comm_->topo = topo_.get();
  }
  ncclComm* get() { return comm_.get(); }
 private:
  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclTopoSystem> topo_;
};
}  // namespace

TEST_F(InitMicrotest, FillInfo_PropertiesFault_DoesNotAllocate) {
  auto comm = std::make_unique<ncclComm>();
  ncclPeerInfo info{};
  g_hipGetDeviceProperties = [](hipDeviceProp_t*, int) { return hipErrorInvalidValue; };
  g_hipExtMallocWithFlags = [](void**, std::size_t, unsigned) -> hipError_t {
    ADD_FAILURE() << "alloc probe must not run after a properties fault";
    return hipErrorInvalidValue;
  };
  EXPECT_EQ(ncclUnhandledCudaError, fillInfo(comm.get(), &info, 0));
}
TEST_F(InitMicrotest, FillInfo_FreeFault_ReturnsUnhandledCudaError) {
  auto comm = std::make_unique<ncclComm>();
  ncclPeerInfo info{};
  void* allocation = nullptr;
  auto realAlloc = g_hipExtMallocWithFlags;
  g_hipExtMallocWithFlags = [&](void** ptr, std::size_t size, unsigned flags) {
    const hipError_t result = realAlloc(ptr, size, flags);
    if (result == hipSuccess) allocation = *ptr;
    return result;
  };
  g_hipFree = [](void*) { return hipErrorInvalidValue; };
  EXPECT_EQ(ncclUnhandledCudaError, fillInfo(comm.get(), &info, 0));
  std::free(allocation);  // the injected hipFree failure intentionally leaves ownership with the test
}

namespace {
class FillInfoComm {
 public:
  FillInfoComm()
      : comm_(new ncclComm{}), sr_(new ncclSharedResources{}), net_(new ncclNet_t{}) {
    comm_->sharedRes = sr_.get();
    comm_->ncclNet = net_.get();  // regMrDmaBuf == NULL -> dmaBuf unsupported
  }
  ncclComm* get() { return comm_.get(); }
  ncclNet_t* net() { return net_.get(); }
 private:
  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclSharedResources> sr_;
  std::unique_ptr<ncclNet_t> net_;
};

hsa_status_t FakeInitExportDmaBuf(const void*, size_t, int*, uint64_t*) {
  return hsa_status_t(0);
}
}  // namespace

TEST_F(InitMicrotest, FillInfo_ExtMallocFails_DisablesFineGrainAndContinues) {
  FillInfoComm c;
  ncclPeerInfo info{};
  g_hipExtMallocWithFlags = [](void**, std::size_t, unsigned) { return hipErrorOutOfMemory; };
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_FALSE(info.hasFineGrain);
  EXPECT_EQ(0, info.gdrSupport);
  EXPECT_EQ(0, g_gdrSupportCalls);  // dmaBuf/GDR probe skipped entirely
}
TEST_F(InitMicrotest, FillInfo_AllocOk_DmaBufUnsupported_UsesGdrFallback) {
  FillInfoComm c;
  ncclPeerInfo info{};
  g_gdrSupportValue = 1;  // fallback reports GDR-capable
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_TRUE(info.hasFineGrain);
  EXPECT_EQ(1, g_gdrSupportCalls);       // dmaBuf unsupported -> fallback taken
  EXPECT_EQ(1, info.gdrSupport);
}
TEST_F(InitMicrotest, FillInfo_AllocOk_DmaBufSupported_EnablesGdrDirectly) {
  FillInfoComm c;
  // AMD dmaBufSupported arm: regMrDmaBuf present + pfn_hsa non-null -> ncclSuccess.
  c.net()->regMrDmaBuf =
      reinterpret_cast<decltype(c.net()->regMrDmaBuf)>(static_cast<uintptr_t>(0x1));
  pfn_hsa_amd_portable_export_dmabuf = &FakeInitExportDmaBuf;
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_TRUE(info.hasFineGrain);
  EXPECT_EQ(1, info.gdrSupport);
  EXPECT_EQ(0, g_gdrSupportCalls);   // GDR fallback NOT called
}

// supportedGinTypeBitMask is what a new split's AllGather ANDs into
// globalGinTypeBitMask, so it decides whether ncclGinSetDefaultBackend runs.
TEST_F(InitMicrotest, FillInfo_LiveGinBackend_AdvertisesItsType) {
  FillInfoComm c;
  struct ncclGinState* ginState = &c.get()->ginState;
  ginState->numActiveBackends = 1;
  ginState->backends[0].ginType = NCCL_GIN_TYPE_PROXY;
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_EQ(info.supportedGinTypeBitMask, BIT(NCCL_GIN_TYPE_PROXY));
}

// AICOMRCCL-2739: a sibling's host finalize keeps the backend records for
// ncclGinFinalize. Advertising them would let a new shared split reconnect
// through a ginInstance whose owning comm may already be freed.
TEST_F(InitMicrotest, FillInfo_FinalizedGinBackends_AdvertiseNoType) {
  FillInfoComm c;
  struct ncclGinState* ginState = &c.get()->ginState;
  ginState->numActiveBackends = 1;
  ginState->backends[0].ginType = NCCL_GIN_TYPE_PROXY;
  ginState->finalized = true;
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_EQ(info.supportedGinTypeBitMask, 0u);
}

// MLOPart detection in fillInfo(). It exists for DPX/XCP/CPX, where HIP exposes each logical GPU as
// PCI function .N of one physical device and typically only .0 exists in sysfs as a GPU.
//
// Two signals, in order. The compute partition mode read from the physical device answers "is this
// hardware partitioned", and when it is, every function is a partition -- including function 0,
// which carries index 0 rather than staying undefined, so all of a device's partitions land in one
// DEV overlay group. Only when the platform reports no mode does the older sysfs-class probe decide,
// and that one can only recognise an alias at fn>0, never partition 0.
//
// The distinction matters beyond bookkeeping. An unpartitioned .0 GPU that gets stamped takes the
// MLOPart path in ncclTopoCheckGdr(), which reads its distance from the parent DEV node and applies
// NCCL_NET_GDR_MLOPART; more importantly the DEV overlay changes its topology id, which breaks Rome
// gpuId matching on an 8-GPU/8-NIC node. So SPX must stay undefined and CPX must not.
namespace {
constexpr int64_t kPhysGpuBusId = 0x11000;  // 0000:11:00.0 -- physical function
constexpr int64_t kAliasBusId   = 0x11001;  // 0000:11:00.1 -- a CPX HIP alias function
constexpr int64_t kHighFnBusId  = 0x1100f;  // 0000:11:00.f -- function >= NCCL_TOPO_MLOPART_DEV_MAX
}  // namespace

TEST_F(InitMicrotest, FillInfo_PhysicalFunctionZeroGpu_LeavesMloPartUndefined) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  g_pciDeviceClass = PCI_ACCELERATOR_CLASS;  // .0 is a real GPU in sysfs
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_EQ(NCCL_TOPO_UNDEF, info.mloPart);
  // SPX settles it: the device is not partitioned, so fn==0 never reaches the class probe.
  EXPECT_EQ(0, g_pciDeviceClassCalls);
}

TEST_F(InitMicrotest, FillInfo_AliasFunctionNotGpuInSysfs_StampsMloPartFromFunction) {
  FillInfoComm c;
  c.get()->busId = kAliasBusId;
  g_pciDeviceClass = "";  // the alias BDF has no sysfs entry
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_EQ(1, info.mloPart);
  // The probe must ask about the alias BDF; asking about .0 would report a GPU and lose the partition.
  EXPECT_EQ("0000:11:00.1", g_lastPciDeviceClassBusId);
}

TEST_F(InitMicrotest, FillInfo_GpuAtNonZeroFunction_LeavesMloPartUndefined) {
  FillInfoComm c;
  c.get()->busId = kAliasBusId;
  g_pciDeviceClass = "0x030000";  // a display-class GPU really lives at .1, so it is no HIP alias
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_EQ(NCCL_TOPO_UNDEF, info.mloPart);
  EXPECT_EQ(1, g_pciDeviceClassCalls);  // fn>0 does reach the probe; the class is what rejects it
}

TEST_F(InitMicrotest, FillInfo_FunctionAboveMloPartMax_LeavesMloPartUndefined) {
  FillInfoComm c;
  c.get()->busId = kHighFnBusId;
  g_pciDeviceClass = "";  // no sysfs entry, so only the fn bound can reject the stamp
  g_pciComputePartition = "DPX";
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  // 0xf does not fit the 3-bit overlay index, so it must not be stamped even though sysfs is empty.
  EXPECT_EQ(NCCL_TOPO_UNDEF, info.mloPart);
  EXPECT_EQ(0, g_pciDeviceClassCalls);
  // The tuning request does not depend on the MLOPart bound: the mode is still read and used.
  EXPECT_EQ(RCCL_TUNING_PARTITION_DPX, info.tuningPartition);
}

TEST_F(InitMicrotest, FillInfo_CpxPartitionZero_StampsMloPartZero) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  g_pciDeviceClass = PCI_ACCELERATOR_CLASS;  // .0 is a real GPU in sysfs, exactly as in SPX
  g_pciComputePartition = "CPX";
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  // Partition 0 of a partitioned device is a partition. Only the mode tells it apart from the SPX
  // GPU above, which has an identical BDF and sysfs class.
  EXPECT_EQ(0, info.mloPart);
  EXPECT_EQ(0, g_pciDeviceClassCalls);  // the mode is decisive; the class probe is not reached
}

TEST_F(InitMicrotest, FillInfo_CpxAliasFunction_ProbesPhysicalFunctionForMode) {
  FillInfoComm c;
  c.get()->busId = kAliasBusId;
  g_pciDeviceClass = PCI_ACCELERATOR_CLASS;  // would reject the stamp if the class probe decided
  g_pciComputePartition = "CPX";
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_EQ(1, info.mloPart);
  // A CPX alias is usually absent from sysfs, so the mode has to be read from function 0.
  EXPECT_EQ("0000:11:00.0", g_lastPciComputePartitionBusId);
  EXPECT_EQ(0, g_pciDeviceClassCalls);
}

TEST_F(InitMicrotest, FillInfo_DpxPartitionZero_StampsMloPartZero) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  g_pciComputePartition = "DPX";  // any non-SPX mode means partitioned
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_EQ(0, info.mloPart);
}

TEST_F(InitMicrotest, FillInfo_NoPartitionModeReported_FallsBackToClassProbe) {
  FillInfoComm c;
  c.get()->busId = kAliasBusId;
  g_pciComputePartition = "";  // platform reports no mode, e.g. a VM or an older kernel
  g_pciDeviceClass = "";       // the alias BDF has no sysfs entry
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_EQ(1, info.mloPart);
  EXPECT_EQ(1, g_pciComputePartitionCalls);
  EXPECT_EQ(1, g_pciDeviceClassCalls);
}

TEST_F(InitMicrotest, FillInfo_NoPartitionModeReported_FunctionZeroLeavesMloPartUndefined) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  g_pciComputePartition = "";
  g_pciDeviceClass = PCI_ACCELERATOR_CLASS;
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  // The blind spot of the fallback: with no mode reported, partition 0 is indistinguishable from an
  // unpartitioned GPU, and staying undefined is the safe answer of the two.
  EXPECT_EQ(NCCL_TOPO_UNDEF, info.mloPart);
}

// RCCL_TUNING_PARTITION_MODE: each rank asks for the gfx1250 tuning table of the mode its GPU
// reports, from the same sysfs read the MLOPart probe uses; only DPX asks for the DPX table. The
// env var forces a table either way, and "auto" or an empty value follow the GPU.
TEST_F(InitMicrotest, FillInfo_TuningPartitionRequest) {
  struct Case {
    const char* env;  // nullptr = unset
    const char* gpu;
    int want;
  };
  const Case cases[] = {{nullptr, "SPX", RCCL_TUNING_PARTITION_SPX},
                        {nullptr, "DPX", RCCL_TUNING_PARTITION_DPX},
                        {nullptr, "CPX", RCCL_TUNING_PARTITION_SPX},
                        {nullptr, "", RCCL_TUNING_PARTITION_SPX},
                        {"SPX", "DPX", RCCL_TUNING_PARTITION_SPX},
                        {"DPX", "SPX", RCCL_TUNING_PARTITION_DPX},
                        {"dpx", "", RCCL_TUNING_PARTITION_DPX},
                        {"Auto", "DPX", RCCL_TUNING_PARTITION_DPX},
                        {"", "DPX", RCCL_TUNING_PARTITION_DPX}};
  for (const Case& tc : cases) {
    const std::string label = std::string("env '") + (tc.env ? tc.env : "<unset>") + "', GPU '" + tc.gpu + "'";
    SetMicroEnv("RCCL_TUNING_PARTITION_MODE", tc.env);
    FillInfoComm c;
    c.get()->busId = kAliasBusId;
    g_pciComputePartition = tc.gpu;
    g_pciComputePartitionCalls = 0;
    ncclPeerInfo info{};
    info.tuningPartition = -1;
    ncclResult_t res = ncclInternalError;
    ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
    const std::string log = RcclUnitTesting::CaptureLog([&] { res = fillInfo(c.get(), &info, 0); });
    EXPECT_EQ(ncclSuccess, res);
    EXPECT_EQ(tc.want, info.tuningPartition) << label;
    EXPECT_EQ(1, g_pciComputePartitionCalls) << "one read serves MLOPart and tuning, " << label;
    EXPECT_EQ("0000:11:00.0", g_lastPciComputePartitionBusId) << "the mode lives on function 0";
    EXPECT_FALSE(LogHas(log, "RCCL_TUNING_PARTITION_MODE")) << "a valid value must not be reported:\n" << log;
  }
}

// An unknown value is ignored with one notice per process, and the GPU's mode decides. Isolated:
// the report-once flag is a function-local static.
TEST_F(InitMicrotestIsolated, FillInfo_InvalidTuningPartitionMode_ReportsOnceAndFollowsGpuMode) {
  RUN_ISOLATED_TEST(
      "Init_FillInfo_InvalidTuningPartitionMode",
      []() {
        SetMicroEnv("RCCL_TUNING_PARTITION_MODE", "QPX");
        g_pciComputePartition = "DPX";
        FillInfoComm c;
        c.get()->busId = kPhysGpuBusId;
        ncclPeerInfo first{};
        ncclPeerInfo second{};
        ncclResult_t r1 = ncclInternalError;
        ncclResult_t r2 = ncclInternalError;
        ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
        const std::string log = RcclUnitTesting::CaptureLog([&] {
          r1 = fillInfo(c.get(), &first, 0);
          r2 = fillInfo(c.get(), &second, 0);
        });
        EXPECT_EQ(ncclSuccess, r1);
        EXPECT_EQ(ncclSuccess, r2);
        EXPECT_EQ(RCCL_TUNING_PARTITION_DPX, first.tuningPartition);
        EXPECT_EQ(RCCL_TUNING_PARTITION_DPX, second.tuningPartition);
        const std::string needle = "Invalid value QPX for RCCL_TUNING_PARTITION_MODE";
        const size_t at = log.find(needle);
        EXPECT_NE(std::string::npos, at) << "actual log:\n" << log;
        EXPECT_EQ(std::string::npos, log.find(needle, at + needle.size())) << "reported twice:\n" << log;
      });
}

namespace {
// AllGather1 output for ranks that asked for `requests`.
std::vector<ncclPeerInfo> PeersAsking(std::initializer_list<int> requests) {
  std::vector<ncclPeerInfo> peers(requests.size());
  size_t i = 0;
  for (int request : requests) peers[i++].tuningPartition = request;
  return peers;
}

rcclTuningPartition TuningPartitionFor(std::initializer_list<int> requests, bool* mixed) {
  std::vector<ncclPeerInfo> peers = PeersAsking(requests);
  return rcclTuningPartitionForComm(peers.data(), static_cast<int>(peers.size()), mixed);
}

// Distinct tables for the rcclGetArchThresholds fake to hand out, so a test sees which one a comm got.
const rcclArchThresholds kFakeSpxTable{};
const rcclArchThresholds kFakeDpxTable{};
void InstallFakeTuningTables() {
  g_archThresholdsTable[RCCL_TUNING_PARTITION_SPX] = &kFakeSpxTable;
  g_archThresholdsTable[RCCL_TUNING_PARTITION_DPX] = &kFakeDpxTable;
}
}  // namespace

// Every rank must read the same table, so the comm is DPX only when all ranks ask for DPX.
TEST_F(InitMicrotest, TuningPartitionForComm_DpxOnlyWhenEveryRankAsks) {
  constexpr int kSpx = RCCL_TUNING_PARTITION_SPX;
  constexpr int kDpx = RCCL_TUNING_PARTITION_DPX;
  bool mixed = true;
  EXPECT_EQ(RCCL_TUNING_PARTITION_DPX, TuningPartitionFor({kDpx, kDpx, kDpx}, &mixed));
  EXPECT_FALSE(mixed);
  EXPECT_EQ(RCCL_TUNING_PARTITION_DPX, TuningPartitionFor({kDpx}, &mixed));
  EXPECT_FALSE(mixed);
  EXPECT_EQ(RCCL_TUNING_PARTITION_SPX, TuningPartitionFor({kSpx, kSpx}, &mixed));
  EXPECT_FALSE(mixed);
  EXPECT_EQ(RCCL_TUNING_PARTITION_SPX, TuningPartitionFor({kDpx, kSpx, kDpx}, &mixed));
  EXPECT_TRUE(mixed);
  EXPECT_EQ(RCCL_TUNING_PARTITION_SPX, TuningPartitionFor({kSpx, kDpx}, &mixed));
  EXPECT_TRUE(mixed);
}

namespace {
// A gfx1250 comm whose ranks asked for `requests`, as rcclSetTuningPartition sees it after AllGather1.
struct TuningPartitionComm {
  explicit TuningPartitionComm(std::initializer_list<int> requests, const char* arch = "gfx1250", int rank = 0)
      : peers(PeersAsking(requests)) {
    comm.get()->peerInfo = peers.data();
    comm.get()->nRanks = static_cast<int>(peers.size());
    comm.get()->rank = rank;
    comm.get()->archName = const_cast<char*>(arch);
    comm.get()->archThresholds = nullptr;
    InstallFakeTuningTables();
  }
  ~TuningPartitionComm() {
    comm.get()->peerInfo = nullptr;
    comm.get()->archName = nullptr;
    comm.get()->archThresholds = nullptr;
  }
  std::string Run() {
    ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
    return RcclUnitTesting::CaptureLog([&] { rcclSetTuningPartition(comm.get()); });
  }
  FillInfoComm comm;
  std::vector<ncclPeerInfo> peers;
};
}  // namespace

TEST_F(InitMicrotest, SetTuningPartition_AllDpxPicksTheDpxTable) {
  TuningPartitionComm t({RCCL_TUNING_PARTITION_DPX, RCCL_TUNING_PARTITION_DPX});
  const std::string log = t.Run();
  EXPECT_EQ(&kFakeDpxTable, t.comm.get()->archThresholds);
  EXPECT_EQ(1, g_archThresholdsCalls);
  EXPECT_TRUE(LogHas(log, "gfx1250 tuning table: DPX")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "ask for different tables")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, SetTuningPartition_MixedRanksUseSpxAndSayWhy) {
  TuningPartitionComm t({RCCL_TUNING_PARTITION_DPX, RCCL_TUNING_PARTITION_SPX});
  const std::string log = t.Run();
  EXPECT_EQ(&kFakeSpxTable, t.comm.get()->archThresholds);
  EXPECT_TRUE(LogHas(log, "ask for different tables (RCCL_TUNING_PARTITION_MODE")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "gfx1250 tuning table: SPX")) << "actual log:\n" << log;
}

// Only rank 0 of a gfx1250 comm logs, but every rank and arch still re-picks its table.
TEST_F(InitMicrotest, SetTuningPartition_OnlyRankZeroOfGfx1250Logs) {
  {
    TuningPartitionComm t({RCCL_TUNING_PARTITION_DPX, RCCL_TUNING_PARTITION_DPX}, "gfx1250", /*rank=*/1);
    const std::string log = t.Run();
    EXPECT_EQ(&kFakeDpxTable, t.comm.get()->archThresholds);
    EXPECT_FALSE(LogHas(log, "tuning table")) << "actual log:\n" << log;
  }
  {
    TuningPartitionComm t({RCCL_TUNING_PARTITION_DPX, RCCL_TUNING_PARTITION_SPX}, "gfx1250", /*rank=*/1);
    const std::string log = t.Run();
    EXPECT_EQ(&kFakeSpxTable, t.comm.get()->archThresholds);
    EXPECT_FALSE(LogHas(log, "tuning table")) << "a mixed comm is reported by rank 0 only:\n" << log;
  }
  {
    TuningPartitionComm t({RCCL_TUNING_PARTITION_DPX, RCCL_TUNING_PARTITION_SPX}, "gfx950");
    const std::string log = t.Run();
    EXPECT_EQ(&kFakeSpxTable, t.comm.get()->archThresholds);
    EXPECT_FALSE(LogHas(log, "tuning")) << "actual log:\n" << log;
  }
}

namespace {
hipError_t FakeDevicePropsWithArch(hipDeviceProp_t* prop, const char* arch) {
  *prop = hipDeviceProp_t{};
  std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "%s:sramecc+:xnack-", arch);
  return hipSuccess;
}
}  // namespace

// A rank can use RCCL_IB_GDR_FLUSH_FLAG only on the internal IB net (or IB-MSEG, below), with net_ib's own
// conditions met, on a GPU whose fine-grained VRAM the proxy can write (gfx942/gfx950).
TEST_F(InitMicrotest, FillInfo_IbGdrFlushFlagNeedsNetIbLocalSupportAndArch) {
  FillInfoComm c;
  auto run = [&](ncclNet_t* net, bool localSupport, const char* arch) {
    c.get()->ncclNet = net;
    g_ibGdrFlushFlagLocalSupport = localSupport;
    g_hipGetDeviceProperties = [arch](hipDeviceProp_t* prop, int) { return FakeDevicePropsWithArch(prop, arch); };
    ncclPeerInfo info{};
    EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
    return info.ibGdrFlushFlag;
  };
  EXPECT_TRUE(run(&ncclNetIb, true, "gfx950"));
  EXPECT_TRUE(run(&ncclNetIb, true, "gfx942"));
  EXPECT_FALSE(run(c.net(), true, "gfx950")) << "another net";
  EXPECT_FALSE(run(&ncclNetIb, false, "gfx950")) << "net_ib rules it out (or the flag is off)";
  EXPECT_FALSE(run(&ncclNetIb, true, "gfx90a")) << "no CPU-writable fine-grained VRAM";
  EXPECT_FALSE(run(&ncclNetIb, true, "gfx1250")) << "no CPU-writable fine-grained VRAM";
}

// IB-MSEG answers for itself through its own copy of the local check; net_ib's answer does not count for it.
TEST_F(InitMicrotest, FillInfo_IbGdrFlushFlagOnIbMsegUsesTheForksLocalSupport) {
  FillInfoComm c;
  c.get()->ncclNet = &ncclNetIbMseg;
  g_hipGetDeviceProperties = [](hipDeviceProp_t* prop, int) { return FakeDevicePropsWithArch(prop, "gfx950"); };
  for (bool ibSupport : {false, true}) {
    for (bool msegSupport : {false, true}) {
      g_ibGdrFlushFlagLocalSupport = ibSupport;
      g_ibMsegGdrFlushFlagLocalSupport = msegSupport;
      ncclPeerInfo info{};
      EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
      EXPECT_EQ(msegSupport, info.ibGdrFlushFlag) << "net_ib " << ibSupport << " IB-MSEG " << msegSupport;
    }
  }
}

namespace {
// A comm on `net` whose ranks reported `capable` in AllGather1, as rcclSetIbGdrFlushFlag sees it.
struct IbGdrFlushFlagComm {
  IbGdrFlushFlagComm(std::initializer_list<bool> capable, ncclNet_t* net = &ncclNetIb, int rank = 0)
      : peers(capable.size()) {
    size_t i = 0;
    for (bool c : capable) peers[i++].ibGdrFlushFlag = c;
    comm.get()->peerInfo = peers.data();
    comm.get()->nRanks = static_cast<int>(peers.size());
    comm.get()->rank = rank;
    comm.get()->ncclNet = net;
    comm.get()->netContext = &ctx;
  }
  ~IbGdrFlushFlagComm() { comm.get()->peerInfo = nullptr; }
  std::string Run(ncclComm* parent = nullptr) {
    ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
    return RcclUnitTesting::CaptureLog([&] { rcclSetIbGdrFlushFlag(comm.get(), parent); });
  }
  FillInfoComm comm;
  std::vector<ncclPeerInfo> peers;
  int ctx = 0;
};
}  // namespace

// Ranks set up net receives and pick algorithms on their own, so the comm uses the flag only when all can.
TEST_F(InitMicrotest, SetIbGdrFlushFlag_OnOnlyWhenEveryRankCan) {
  {
    IbGdrFlushFlagComm t({true, true, true});
    const std::string log = t.Run();
    EXPECT_TRUE(t.comm.get()->ibGdrFlushFlag);
    ASSERT_EQ(1u, g_ibSetGdrFlushFlagCalls.size());
    EXPECT_EQ(std::make_pair((void*)&t.ctx, 1), g_ibSetGdrFlushFlagCalls[0]);
    EXPECT_TRUE(LogHas(log, "RCCL_IB_GDR_FLUSH_FLAG enabled for this comm")) << "actual log:\n" << log;
  }
  g_ibSetGdrFlushFlagCalls.clear();
  {
    IbGdrFlushFlagComm t({true, false, true});
    const std::string log = t.Run();
    EXPECT_FALSE(t.comm.get()->ibGdrFlushFlag);
    ASSERT_EQ(1u, g_ibSetGdrFlushFlagCalls.size());
    EXPECT_EQ(std::make_pair((void*)&t.ctx, 0), g_ibSetGdrFlushFlagCalls[0]);
    EXPECT_TRUE(LogHas(log, "2 of 3 ranks can use it")) << "actual log:\n" << log;
  }
  g_ibSetGdrFlushFlagCalls.clear();
  {
    IbGdrFlushFlagComm t({false, false});
    const std::string log = t.Run();
    EXPECT_FALSE(t.comm.get()->ibGdrFlushFlag);
    EXPECT_FALSE(LogHas(log, "ranks can use it")) << "nobody asked for it, nothing to report:\n" << log;
  }
}

// Only rank 0 reports a mixed comm; other nets have no context to set.
TEST_F(InitMicrotest, SetIbGdrFlushFlag_MixedReportedByRankZeroAndOtherNetsUntouched) {
  {
    IbGdrFlushFlagComm t({true, false}, &ncclNetIb, /*rank=*/1);
    const std::string log = t.Run();
    EXPECT_FALSE(t.comm.get()->ibGdrFlushFlag);
    EXPECT_FALSE(LogHas(log, "ranks can use it")) << "actual log:\n" << log;
  }
  g_ibSetGdrFlushFlagCalls.clear();
  ncclNet_t otherNet{};
  IbGdrFlushFlagComm t({false, false}, &otherNet);
  t.Run();
  EXPECT_FALSE(t.comm.get()->ibGdrFlushFlag);
  EXPECT_TRUE(g_ibSetGdrFlushFlagCalls.empty()) << "only an IB or IB-MSEG context holds the decision";
  EXPECT_TRUE(g_ibMsegSetGdrFlushFlagCalls.empty()) << "only an IB or IB-MSEG context holds the decision";
}

// An IB-MSEG context holds the decision through the fork's setter, never net_ib's.
TEST_F(InitMicrotest, SetIbGdrFlushFlag_IbMsegContextTakesTheDecision) {
  for (bool capable : {true, false}) {
    g_ibSetGdrFlushFlagCalls.clear();
    g_ibMsegSetGdrFlushFlagCalls.clear();
    IbGdrFlushFlagComm t({true, capable}, &ncclNetIbMseg);
    t.Run();
    EXPECT_EQ(capable, t.comm.get()->ibGdrFlushFlag);
    ASSERT_EQ(1u, g_ibMsegSetGdrFlushFlagCalls.size()) << capable;
    EXPECT_EQ(std::make_pair((void*)&t.ctx, capable ? 1 : 0), g_ibMsegSetGdrFlushFlagCalls[0]);
    EXPECT_TRUE(g_ibSetGdrFlushFlagCalls.empty()) << capable;
  }
}

// A net context shared with the parent keeps the parent's decision; the votes, which carry the parent's
// decision (rcclFillSharedParentInfo), decide for the comm.
TEST_F(InitMicrotest, SetIbGdrFlushFlag_SharedNetContextKeepsTheParentsDecision) {
  for (bool vote : {false, true}) {
    g_ibSetGdrFlushFlagCalls.clear();
    IbGdrFlushFlagComm t({true, vote});
    FillInfoComm parent;
    parent.get()->netContext = &t.ctx;
    parent.get()->ibGdrFlushFlag = true;
    t.Run(parent.get());
    EXPECT_EQ(vote, t.comm.get()->ibGdrFlushFlag) << "vote " << vote;
    EXPECT_TRUE(g_ibSetGdrFlushFlagCalls.empty()) << "the shared context belongs to the parent";
  }
  g_ibSetGdrFlushFlagCalls.clear();
  IbGdrFlushFlagComm t({true, true});
  FillInfoComm parent;
  int parentCtx = 0;
  parent.get()->netContext = &parentCtx;
  parent.get()->ibGdrFlushFlag = false;
  t.Run(parent.get());
  EXPECT_TRUE(t.comm.get()->ibGdrFlushFlag) << "a comm with its own context decides alone";
  EXPECT_EQ(1u, g_ibSetGdrFlushFlagCalls.size());
}

// A rank sharing its parent's resources votes the parent's flag decision and LL128 sizes, so the new ranks of an
// ncclCommGrow, which have no parent, reach the same decision as the existing ones.
TEST_F(InitMicrotest, FillSharedParentInfo_SharingRankVotesTheParentsDecision) {
  FillInfoComm parent;
  parent.get()->buffSizes[NCCL_PROTO_LL128] = 4 << 20;
  parent.get()->p2pLl128BuffSize = 1 << 20;
  for (bool share : {false, true}) {
    for (bool parentOn : {false, true}) {
      parent.get()->shareResources = share;
      parent.get()->ibGdrFlushFlag = parentOn;
      ncclPeerInfo info{};
      info.ibGdrFlushFlag = true;
      rcclFillSharedParentInfo(&info, parent.get());
      EXPECT_EQ(!share || parentOn, info.ibGdrFlushFlag) << "share " << share << " parent " << parentOn;
      EXPECT_EQ(share ? 4 << 20 : 0, info.sharedLl128BuffSize) << "share " << share;
      EXPECT_EQ(share ? 1 << 20 : 0, info.sharedP2pLl128BuffSize) << "share " << share;
    }
  }
  {
    ncclPeerInfo info{};
    rcclFillSharedParentInfo(&info, parent.get());
    EXPECT_FALSE(info.ibGdrFlushFlag) << "the parent's decision cannot make an incapable rank capable";
  }
  {
    ncclPeerInfo info{};
    info.ibGdrFlushFlag = true;
    rcclFillSharedParentInfo(&info, nullptr);
    EXPECT_TRUE(info.ibGdrFlushFlag);
    EXPECT_EQ(0, info.sharedLl128BuffSize);
  }

  // Existing ranks 0 and 1 share a parent that decided 0; new ranks 2 and 3 are capable and have no parent.
  IbGdrFlushFlagComm grown({true, true, true, true}, &ncclNetIb, /*rank=*/2);
  parent.get()->shareResources = true;
  parent.get()->ibGdrFlushFlag = false;
  for (int r = 0; r < 2; r++) rcclFillSharedParentInfo(&grown.peers[r], parent.get());
  grown.Run();
  EXPECT_FALSE(grown.comm.get()->ibGdrFlushFlag) << "a new rank counts the existing ranks' parent decision";
}

TEST_F(InitMicrotest, CommInitAll_GetDeviceFault_StopsBeforeCount) {
  g_hipGetDevice = [](int*) { return hipErrorInvalidValue; };
  g_hipGetDeviceCount = [](int*) -> hipError_t {
    ADD_FAILURE() << "device-count query must not run after a getDevice fault";
    return hipErrorInvalidValue;
  };
  ncclComm_t comms[2] = {};
  EXPECT_EQ(ncclUnhandledCudaError, ncclCommInitAll_impl(comms, 2, nullptr));
}
TEST_F(InitMicrotest, CommInitAll_NegativeNdev_ReturnsInvalidArgument) {
  ncclComm_t comms[1] = {};
  EXPECT_EQ(ncclInvalidArgument, ncclCommInitAll_impl(comms, -1, nullptr));
}
TEST_F(InitMicrotest, CommInitAll_ZeroNdev_ReturnsInvalidArgument) {
  // ROCM-36343: ndev == 0 used to pass validation and then read the never-written comms[0].
  ncclComm_t comms[1] = {};
  int devlist[1] = {0};
  EXPECT_EQ(ncclInvalidArgument, ncclCommInitAll_impl(comms, 0, nullptr));
  EXPECT_EQ(ncclInvalidArgument, ncclCommInitAll_impl(comms, 0, devlist));
  EXPECT_EQ(nullptr, comms[0]);
}
TEST_F(InitMicrotest, CommInitAll_NullComms_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, ncclCommInitAll_impl(nullptr, 2, nullptr));
}
TEST_F(InitMicrotest, CommInitAll_GetDeviceCountFault_ReturnsUnhandledCudaError) {
  g_hipGetDeviceCount = [](int*) { return hipErrorInvalidValue; };
  ncclComm_t comms[2] = {};
  int devlist[2] = {0, 1};
  EXPECT_EQ(ncclUnhandledCudaError, ncclCommInitAll_impl(comms, 2, devlist));
}
TEST_F(InitMicrotest, CommInitAll_InvalidDeviceInList_ReturnsInvalidArgument) {
  g_deviceCount = 2;  // valid devices are 0..1
  ncclComm_t comms[1] = {};
  int devlist[1] = {5};  // out of range
  EXPECT_EQ(ncclInvalidArgument, ncclCommInitAll_impl(comms, 1, devlist));
}
TEST_F(InitMicrotest, CommInitAll_NullDevlistNdevAboveDeviceCount_ReturnsInvalidArgumentBeforeTheGroup) {
  // ROCM-36586: without a devlist, rank i uses device i, so ndev above the device count is rejected up front.
  g_deviceCount = 2;
  ScopedHook groupStart(g_ncclGroupStartInternal, [] { return ncclInternalError; });
  ncclComm_t comms[3] = {};
  EXPECT_EQ(ncclInvalidArgument, ncclCommInitAll_impl(comms, 3, nullptr));
  EXPECT_EQ(0, groupStart.calls) << "the device count is checked before the group starts";
  for (ncclComm_t c : comms) EXPECT_EQ(nullptr, c);
}
TEST_F(InitMicrotest, CommInitAll_DuplicateDevice_ReturnsInvalidUsage) {
  g_deviceCount = 8;  // MULTI_RANK_GPU_ENABLE defaults 0 -> duplicates rejected
  ncclComm_t comms[2] = {};
  int devlist[2] = {0, 0};
  EXPECT_EQ(ncclInvalidUsage, ncclCommInitAll_impl(comms, 2, devlist));
}
// The in-loop cudaSetDevice(dev) faults BEFORE ncclCommInitRankDev, so the real init tree is never entered.
TEST_F(InitMicrotest, CommInitAll_SetTargetDeviceFault_RestoresOriginalDevice) {
  int setCalls = 0, restoredTo = -99;
  g_hipGetDevice = [](int* d) { if (d) *d = 3; return hipSuccess; };  // oldDev = 3
  g_hipSetDevice = [&](int dev) -> hipError_t {
    if (++setCalls == 1) return hipErrorInvalidValue;  // loop set(dev) faults
    restoredTo = dev;                                  // exit set(oldDev)
    return hipSuccess;
  };
  ncclComm_t comms[2] = {};
  EXPECT_EQ(ncclUnhandledCudaError, ncclCommInitAll_impl(comms, 2, nullptr));
  EXPECT_EQ(3, restoredTo);
  EXPECT_GE(setCalls, 2);
}

// Only the nId checks run before ncclInit(); the arms below it run after the real ncclInit().
TEST_F(InitMicrotest, CommInitRankDev_NIdNonPositive_ReturnsInvalidArgument) {
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  EXPECT_EQ(ncclInvalidArgument,
            ncclCommInitRankDev(&nc, /*nranks=*/4, /*nId=*/0, &id, /*myrank=*/0, 0, &cfg, "t"));
}
TEST_F(InitMicrotest, CommInitRankDev_NIdGreaterThanNranks_ReturnsInvalidArgument) {
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  EXPECT_EQ(ncclInvalidArgument,
            ncclCommInitRankDev(&nc, /*nranks=*/4, /*nId=*/5, &id, /*myrank=*/0, 0, &cfg, "t"));
}

// ncclInit uses std::call_once, so this is the single in-process ncclInit trigger; other outcomes must be isolated.
TEST_F(InitMicrotest, CommInitRankDev_PostInit_NullNewcomm_ReturnsInvalidArgument) {
  ncclUniqueId id{};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  EXPECT_EQ(ncclInvalidArgument,
            ncclCommInitRankDev(/*newcomm=*/nullptr, /*nranks=*/1, /*nId=*/1, &id, /*myrank=*/0, 0, &cfg, "t"));
}
// nranks < 1 is unreachable: the pre-init guard requires 0 < nId <= nranks.
TEST_F(InitMicrotest, CommInitRankDev_PostInit_NullConfig_ReturnsInvalidArgument) {
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};
  EXPECT_EQ(ncclInvalidArgument,
            ncclCommInitRankDev(&nc, /*nranks=*/1, /*nId=*/1, &id, /*myrank=*/0, 0, /*config=*/nullptr, "t"));
}
TEST_F(InitMicrotest, CommInitRankDev_PostInit_NegativeMyrank_ReturnsInvalidArgument) {
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  EXPECT_EQ(ncclInvalidArgument,
            ncclCommInitRankDev(&nc, /*nranks=*/1, /*nId=*/1, &id, /*myrank=*/-1, 0, &cfg, "t"));
}
TEST_F(InitMicrotest, CommInitRankDev_PostInit_MyrankGeNranks_ReturnsInvalidArgument) {
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  EXPECT_EQ(ncclInvalidArgument,
            ncclCommInitRankDev(&nc, /*nranks=*/1, /*nId=*/1, &id, /*myrank=*/1, 0, &cfg, "t"));
}

// Process-isolated because ncclInit's call_once has already been burned (successfully) by the in-process tests above.
TEST_F(InitMicrotestIsolated, NcclInit_BootstrapNetInitFailure_ReturnsSystemError) {
  RUN_ISOLATED_TEST(
      "Init_NcclInit_BootstrapNetInitFailure",
      []() {
        g_bootstrapNetInitFail = true;
        ncclComm_t nc = nullptr;
        ncclUniqueId id{};
        ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
        ncclResult_t r = ncclCommInitRankDev(&nc, 1, 1, &id, 0, 0, &cfg, "t");
        ASSERT_EQ(ncclSystemError, r);
      });
}

#if defined(HIP_HOST_UNCACHED_MEMORY)
TEST_F(InitMicrotest, CheckHostUncacheMemSetting_Uncached_AlwaysSucceeds) {
  TopoComm t("gfx950:sramecc+");
  EXPECT_EQ(ncclSuccess, checkHostUncacheMemSetting(t.get()));
}
#else
TEST_F(InitMicrotest, CheckHostUncacheMemSetting_Cached_Gfx950_ReturnsSystemError) {
  TopoComm t("gfx950:sramecc+");
  EXPECT_EQ(ncclSystemError, checkHostUncacheMemSetting(t.get()));
}
TEST_F(InitMicrotest, CheckHostUncacheMemSetting_Cached_Gfx942_ReturnsSuccess) {
  TopoComm t("gfx942:sramecc+:xnack-");
  EXPECT_EQ(ncclSuccess, checkHostUncacheMemSetting(t.get()));
}
#endif

namespace {
// commAlloc/devCommSetup deliberately leave communicator-owned allocations live for commFree.
// These direct microtests do not run through the public init job that normally owns that cleanup,
// so give their comms the same lifetime as production comms instead of shallow-deleting ncclComm.
struct AllocedCommDeleter {
  void operator()(ncclComm* comm) const {
    if (!comm) return;
    if (comm->nRanks == 0) {
      std::free(comm->archName);  // ncclCommInitRankFunc may fail before commAlloc after strdup
      std::free(comm);  // commAlloc rejected the arguments before constructing any state.
      return;
    }

    uint32_t abortFlag = 0;
    int abortRef = 2;  // keep these stack-backed test flags out of commFree's free branch
    comm->abortFlag = &abortFlag;
    comm->abortFlagRefCount = &abortRef;
    const ncclResult_t result = commFree(comm);
    if (result != ncclSuccess) {
      ADD_FAILURE() << "test communicator cleanup failed with ncclResult_t " << static_cast<int>(result);
    }
  }
};
using AllocedCommPtr = std::unique_ptr<ncclComm, AllocedCommDeleter>;

AllocedCommPtr FreshComm() {
  auto* comm = static_cast<ncclComm*>(std::calloc(1, sizeof(ncclComm)));
  if (comm) {
    // A failure before commAlloc's channel initialization must still be safe to reclaim.
    for (int c = 0; c < MAXCHANNELS; ++c) comm->channels[c].id = -1;
  }
  return AllocedCommPtr(comm);
}
}  // namespace

TEST_F(InitMicrotest, CommAlloc_NdevZero_ReturnsInvalidArgument) {
  auto comm = FreshComm();
  EXPECT_EQ(ncclInvalidArgument, commAlloc(comm.get(), /*parent=*/nullptr, /*ndev=*/0, /*rank=*/0));
}

TEST_F(InitMicrotest, CommAlloc_RankOutOfRange_ReturnsInvalidArgument) {
  auto comm = FreshComm();
  EXPECT_EQ(ncclInvalidArgument, commAlloc(comm.get(), nullptr, /*ndev=*/4, /*rank=*/4));
}

TEST_F(InitMicrotest, CommAlloc_RankNegative_ReturnsInvalidArgument) {
  auto comm = FreshComm();
  EXPECT_EQ(ncclInvalidArgument, commAlloc(comm.get(), nullptr, /*ndev=*/4, /*rank=*/-1));
}

TEST_F(InitMicrotest, CommAlloc_HappyPath_ReturnsSuccessAndSetsIdentity) {
  InstallCommAllocSuccess();
  auto comm = FreshComm();
  EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, /*ndev=*/8, /*rank=*/3));
  EXPECT_EQ(8, comm->nRanks);
  EXPECT_EQ(3, comm->rank);
  EXPECT_NE(nullptr, comm->ncclNet);
  EXPECT_NE(nullptr, comm->sharedRes);          // parent==NULL -> owns sharedRes
}

TEST_F(InitMicrotest, CommAlloc_NetInitFails_ReturnsError) {
  InstallCommAllocSuccess();
  g_ncclNetInitResult = ncclSystemError;
  auto comm = FreshComm();
  EXPECT_EQ(ncclSystemError, commAlloc(comm.get(), nullptr, 8, 0));
}

TEST_F(InitMicrotest, CommAlloc_GinInitFails_ReturnsError) {
  InstallCommAllocSuccess();
  g_ncclGinInitResult = ncclInternalError;
  auto comm = FreshComm();
  EXPECT_EQ(ncclInternalError, commAlloc(comm.get(), nullptr, 8, 0));
}

TEST_F(InitMicrotest, CommAlloc_MemManagerInitFails_ReturnsError) {
  InstallCommAllocSuccess();
  g_ncclMemManagerInitResult = ncclInternalError;
  auto comm = FreshComm();
  EXPECT_EQ(ncclInternalError, commAlloc(comm.get(), nullptr, 8, 0));
}

TEST_F(InitMicrotest, CommAlloc_GetDeviceFails_ReturnsError) {
  InstallCommAllocSuccess();
  g_hipGetDevice = [](int*) { return hipErrorInvalidValue; };  // first CUDACHECK
  auto comm = FreshComm();
  EXPECT_NE(ncclSuccess, commAlloc(comm.get(), nullptr, 8, 0));
}

TEST_F(InitMicrotest, CommAlloc_EventCreateFails_ReturnsError) {
  InstallCommAllocSuccess();
  g_hipEventCreateResult = hipErrorInvalidValue;  // cudaEventCreateWithFlags arm
  auto comm = FreshComm();
  EXPECT_NE(ncclSuccess, commAlloc(comm.get(), nullptr, 8, 0));
}

TEST_F(InitMicrotest, CommAlloc_WarpSizeAttrFails_ReturnsError) {
  InstallCommAllocSuccess();
  g_hipDeviceGetAttributeResult = hipErrorInvalidValue;  // WarpSize CUDACHECK
  auto comm = FreshComm();
  EXPECT_NE(ncclSuccess, commAlloc(comm.get(), nullptr, 8, 0));
}

TEST_F(InitMicrotest, CommAlloc_MemPoolCreateFails_ReturnsError) {
  InstallCommAllocSuccess();
  g_hipMemPoolResult = hipErrorInvalidValue;  // cudaMemPoolCreate arm
  auto comm = FreshComm();
  EXPECT_NE(ncclSuccess, commAlloc(comm.get(), nullptr, 8, 0));
}

// A device that reports no memory-pool support skips pool creation and leaves comm->memPool unset.
TEST_F(InitMicrotest, CommAlloc_MemPoolsUnsupported_SkipsPoolCreate) {
  InstallCommAllocSuccess();
  g_hipMemPoolResult = hipErrorNotSupported;  // would fail init if commAlloc still created the pool
  g_hipMemoryPoolsSupported = 0;
  auto comm = FreshComm();
  EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, 8, 0));
  EXPECT_EQ(nullptr, comm->memPool);
}

// Only IB-MSEG registers one MR per segment, so commAlloc asks rcclMultiSegOn with the resolved net's identity.
TEST_F(InitMicrotest, CommAlloc_MultiSegNetFollowsIbMsegPlugin) {
  InstallCommAllocSuccess();
  std::vector<bool> asked;
  g_multiSegOn = [&](bool perSegment) {
    asked.push_back(perSegment);
    return perSegment;
  };
  {
    ScopedInitNet net(&ncclNetIbMseg);
    auto comm = FreshComm();
    ASSERT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, 8, 0));
    EXPECT_TRUE(comm->rcclMultiSegNet);
  }
  auto comm = FreshComm();
  ASSERT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, 8, 0));
  EXPECT_FALSE(comm->rcclMultiSegNet) << "another net keeps the single-MR path";
  // Each comm asks for the net, then for its RMA backend, which is not IB-MSEG's here.
  EXPECT_EQ((std::vector<bool>{true, false, false, false}), asked);
}

// The RMA flag follows IbMsegRmaIbProxy; a split comm takes its parent's flag.
TEST_F(InitMicrotest, CommAlloc_MultiSegRmaFollowsIbMsegRmaProxy) {
  InstallCommAllocSuccess();
  g_multiSegOn = [](bool perSegment) { return perSegment; };
  auto comm = FreshComm();
  comm->rmaState.rmaProxyState.ncclRma = &IbMsegRmaIbProxy;
  ASSERT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, 8, 0));
  EXPECT_TRUE(comm->rcclMultiSegRma);

  auto other = FreshComm();
  ASSERT_EQ(ncclSuccess, commAlloc(other.get(), nullptr, 8, 0));
  EXPECT_FALSE(other->rcclMultiSegRma) << "another RMA backend keeps one MR per registration";
  EXPECT_TRUE(comm->rcclMultiSegRma) << "a later comm leaves an earlier comm's flag alone";

  auto child = FreshComm();
  ASSERT_EQ(ncclSuccess, commAlloc(child.get(), comm.get(), 8, 0));
  EXPECT_TRUE(child->rcclMultiSegRma) << "the split comm keeps the parent's RMA backend";
}

// The switch and DMA-BUF gates live in rcclMultiSegOn; its false wins even for IB-MSEG.
TEST_F(InitMicrotest, CommAlloc_MultiSegNetOffWhenGateOff) {
  InstallCommAllocSuccess();
  ScopedInitNet net(&ncclNetIbMseg);
  auto comm = FreshComm();
  ASSERT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, 8, 0));
  EXPECT_FALSE(comm->rcclMultiSegNet);
}

namespace {
// void + out-param, not a return value: gtest's ASSERT_* only unwinds a void-returning function.
void AllocedComm(AllocedCommPtr& comm, int ndev = 8, int rank = 0) {
  comm = FreshComm();
  ASSERT_NE(nullptr, comm);
  ASSERT_EQ(ncclSuccess, commAlloc(comm.get(), /*parent=*/nullptr, ndev, rank));
}
}  // namespace

TEST_F(InitMicrotest, DevCommSetup_HappyPath_ReturnsSuccessAndSetsDevComm) {
  InstallDevCommSetupSuccess();
  AllocedCommPtr comm;
  ASSERT_NO_FATAL_FAILURE(AllocedComm(comm));
  EXPECT_EQ(ncclSuccess, devCommSetup(comm.get()));
  EXPECT_NE(nullptr, comm->devComm);
  EXPECT_NE(nullptr, comm->workFifoBuf);         // host workFifo arm taken
}

TEST_F(InitMicrotest, DevCommSetup_AsyncOpFails_ReturnsError) {
  InstallDevCommSetupSuccess();
  AllocedCommPtr comm;
  ASSERT_NO_FATAL_FAILURE(AllocedComm(comm));
  g_hipAsyncOpsResult = hipErrorInvalidValue;    // first calloc-async capture-mode fails
  EXPECT_NE(ncclSuccess, devCommSetup(comm.get()));
}

TEST_F(InitMicrotest, DevCommSetup_HostAllocFails_ReturnsError) {
  InstallDevCommSetupSuccess();
  AllocedCommPtr comm;
  ASSERT_NO_FATAL_FAILURE(AllocedComm(comm));
  g_hipHostMalloc = [](void**, std::size_t, unsigned) { return hipErrorMemoryAllocation; };
  EXPECT_NE(ncclSuccess, devCommSetup(comm.get()));
}

// commFree() ends in free(comm), so the comm MUST be ncclCalloc()'d (malloc-backed) exactly like production, NOT new'd.
TEST_F(InitMicrotest, CommFree_Null_ReturnsSuccess) {
  EXPECT_EQ(ncclSuccess, commFree(nullptr));
}

TEST_F(InitMicrotest, CommFree_AfterCommAlloc_ReturnsSuccessAndFrees) {
  InstallCommAllocSuccess();
  ncclComm* comm = nullptr;
  ASSERT_EQ(ncclSuccess, ncclCalloc(&comm, 1));
  ASSERT_EQ(ncclSuccess, commAlloc(comm, /*parent=*/nullptr, /*ndev=*/8, /*rank=*/0));
  uint32_t abortFlag = 0;
  int abortRef = 2;                                // >1 so commFree skips the abortFlag free-branch
  comm->abortFlag = &abortFlag;
  comm->abortFlagRefCount = &abortRef;
  EXPECT_EQ(ncclSuccess, commFree(comm));          // frees comm; do not touch it afterwards
  EXPECT_EQ(1, abortRef);
}

// rcclHostHierTeardown destroys host-hierarchical AllReduce's child comms, or aborts them, so commFree must hand it
// every comm.
TEST_F(InitMicrotest, CommFree_CallsHostHierTeardownOnce) {
  InstallCommAllocSuccess();
  ncclComm* comm = nullptr;
  ASSERT_EQ(ncclSuccess, ncclCalloc(&comm, 1));
  ASSERT_EQ(ncclSuccess, commAlloc(comm, /*parent=*/nullptr, /*ndev=*/8, /*rank=*/0));
  uint32_t abortFlag = 0;
  int abortRef = 2;  // >1 so commFree skips the abortFlag free-branch
  comm->abortFlag = &abortFlag;
  comm->abortFlagRefCount = &abortRef;
  const ncclComm* const freed = comm;
  const ncclComm* tornDown = nullptr;
  ScopedHook teardown(g_hostHierTeardown, [&](ncclComm* c) {
    tornDown = c;
    c->hostHier = nullptr;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSuccess, commFree(comm));  // frees comm; do not touch it afterwards
  EXPECT_EQ(1, teardown.calls);
  EXPECT_EQ(freed, tornDown);
}

// See the comment at the ncclProfilerThreadDestroy call site in src/init.cc.
TEST_F(InitMicrotest, CommFree_StopsProfilerThreadBeforeFreeingTheBuffersItPolls) {
  InstallCommAllocSuccess();
  ncclComm* comm = nullptr;
  ASSERT_EQ(ncclSuccess, ncclCalloc(&comm, 1));
  ASSERT_EQ(ncclSuccess, commAlloc(comm, /*parent=*/nullptr, /*ndev=*/8, /*rank=*/0));
  uint32_t abortFlag = 0;
  int abortRef = 2;  // >1 so commFree skips the abortFlag free-branch
  comm->abortFlag = &abortFlag;
  comm->abortFlagRefCount = &abortRef;

  // Stands in for comm->profiler.workStarted/workCompleted/workPhases: a
  // host-pinned allocation released by the destructor loop, exactly as
  // ncclCommPushCudaHostFree does for the real ones.
  int pinnedProfilerBuffer = 0;
  ncclCommPushCudaHostFree(comm, &pinnedProfilerBuffer);

  std::vector<std::string> order;
  ScopedHook threadDestroy(g_ncclProfilerThreadDestroy, [&](struct ncclComm*) {
    order.push_back("profilerThreadDestroy");
    return ncclSuccess;
  });
  ScopedHook hostFree(g_hipHostFree, [&](void* p) {
    if (p == &pinnedProfilerBuffer) order.push_back("freePinnedProfilerBuffer");
    return hipSuccess;
  });
  ScopedHook pluginFinalize(g_ncclProfilerPluginFinalize, [&](struct ncclComm*) {
    order.push_back("profilerPluginFinalize");
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSuccess, commFree(comm));  // frees comm; do not touch it afterwards
  EXPECT_EQ(1, abortRef);

  // Each step has to have happened at all -- an ordering assertion over a
  // missing step would pass vacuously.
  ASSERT_EQ(1, threadDestroy.calls) << "commFree never stopped the profiler thread";
  ASSERT_EQ(1, pluginFinalize.calls) << "commFree never finalized the profiler plugin";
  auto indexOf = [&](const std::string& name) -> std::ptrdiff_t {
    auto it = std::find(order.begin(), order.end(), name);
    return it == order.end() ? -1 : std::distance(order.begin(), it);
  };
  ASSERT_NE(-1, indexOf("freePinnedProfilerBuffer"))
      << "the destructor loop never released the pinned buffer; this test is no longer "
         "exercising the window it exists to guard";

  EXPECT_LT(indexOf("profilerThreadDestroy"), indexOf("freePinnedProfilerBuffer"))
      << "commFree freed the host-pinned profiler buffers while the profiler thread was "
         "still polling them. The thread must be stopped and joined BEFORE the "
         "comm->destructorHead loop runs, or profilerProgressOps() dereferences an "
         "unmapped mapping and the process takes SIGSEGV. Observed order: "
      << ::testing::PrintToString(order);

  EXPECT_LT(indexOf("profilerThreadDestroy"), indexOf("profilerPluginFinalize"))
      << "ncclProfilerThreadDestroy must precede ncclProfilerPluginFinalize: it purges this "
         "comm's queued ops, and the plugin's profilerContext is gone after finalize. "
         "Observed order: "
      << ::testing::PrintToString(order);
}

// ===========================================================================
// commCleanup (init.cc:3696). Pure ordering + error propagation: set the device,
// optionally finalize-then-unload the tuner, then commFree. Every assertion below
// keys on g_cleanupCallOrder, because a return code alone cannot see a swapped or
// dropped step. See init_fakes.h for who appends which name.
// ===========================================================================

namespace {
int kTunerContextSentinel = 0;  // distinct from comm, so forwarding the wrong pointer is visible

ncclResult_t FakeTunerFinalize(void* context) {
  ++g_tunerFinalizeCalls;
  g_tunerFinalizeLastContext = context;
  g_cleanupCallOrder.push_back("tunerFinalize");
  return g_tunerFinalizeResult;
}

// commCleanup ends in commFree, which free()s comm, so comm MUST be ncclCalloc'd, never new'd.
// abortFlag/abortRef are members so they outlive the call the comm points at them for.
struct CleanupComm {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;  // >1 so commFree skips the abortFlag free-branch
  ncclTuner_t tuner{};
};

// cudaDev defaults to 5, never 0: g_currentDevice starts at 0, so dev 0 could not tell a real
// hipSetDevice(comm->cudaDev) from a dropped call.
void MakeCleanupComm(CleanupComm& c, bool withTuner, int cudaDev = 5) {
  InstallCommAllocSuccess();
  ASSERT_EQ(ncclSuccess, ncclCalloc(&c.comm, 1));
  ASSERT_EQ(ncclSuccess, commAlloc(c.comm, /*parent=*/nullptr, /*ndev=*/8, /*rank=*/0));
  c.comm->abortFlag = &c.abortFlag;
  c.comm->abortFlagRefCount = &c.abortRef;
  c.comm->cudaDev = cudaDev;
  if (withTuner) {
    c.tuner.finalize = FakeTunerFinalize;
    c.comm->tuner = &c.tuner;
    c.comm->tunerContext = &kTunerContextSentinel;
  }
}

// Release a comm whose commCleanup returned early, so the test does not leak it. The abortRef guard
// keeps a regression that let commFree run anyway from turning into a double-free crash here.
void ReleaseUncleanedComm(CleanupComm& c) {
  ASSERT_EQ(2, c.abortRef) << "commFree already ran to completion; the comm is gone";
  g_ncclCeFinalizeResult = ncclSuccess;
  ASSERT_EQ(ncclSuccess, commFree(c.comm));
}
}  // namespace

// --- tuner == NULL arm ---
TEST_F(InitMicrotest, CommCleanup_NoTuner_SetsDeviceAndFreesCommOnly) {
  CleanupComm c;
  ASSERT_NO_FATAL_FAILURE(MakeCleanupComm(c, /*withTuner=*/false));
  g_currentDevice = 3;  // != cudaDev, so the set is observable

  EXPECT_EQ(ncclSuccess, commCleanup(c.comm));  // frees c.comm; do not touch it afterwards

  EXPECT_EQ(std::vector<std::string>({"commFree"}), g_cleanupCallOrder);
  EXPECT_EQ(5, g_currentDevice);
  EXPECT_EQ(0, g_tunerFinalizeCalls);
  EXPECT_EQ(nullptr, g_ncclTunerPluginUnloadLastComm);
  EXPECT_EQ(1, c.abortRef);  // commFree really ran, not just the marker
}

// --- tuner != NULL arm: the whole ordering contract ---
TEST_F(InitMicrotest, CommCleanup_WithTuner_FinalizesThenUnloadsThenFrees) {
  CleanupComm c;
  ASSERT_NO_FATAL_FAILURE(MakeCleanupComm(c, /*withTuner=*/true));
  ncclComm* const commAddr = c.comm;
  g_currentDevice = 3;

  EXPECT_EQ(ncclSuccess, commCleanup(c.comm));  // frees c.comm; do not touch it afterwards

  EXPECT_EQ(std::vector<std::string>({"tunerFinalize", "tunerUnload", "commFree"}), g_cleanupCallOrder);
  EXPECT_EQ(5, g_currentDevice);
  EXPECT_EQ(1, g_tunerFinalizeCalls);
  EXPECT_EQ(static_cast<void*>(&kTunerContextSentinel), g_tunerFinalizeLastContext);
  EXPECT_EQ(commAddr, g_ncclTunerPluginUnloadLastComm);
  EXPECT_EQ(1, c.abortRef);
}

// --- cudaSetDevice failure arm: short-circuits before the tuner guard ---
TEST_F(InitMicrotest, CommCleanup_SetDeviceFails_ReturnsCudaErrorAndRunsNothingElse) {
  CleanupComm c;
  ASSERT_NO_FATAL_FAILURE(MakeCleanupComm(c, /*withTuner=*/true));
  g_currentDevice = 3;
  auto savedSetDevice = g_hipSetDevice;
  g_hipSetDevice = [](int) { return hipErrorInvalidDevice; };

  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] { res = commCleanup(c.comm); });

  EXPECT_EQ(ncclUnhandledCudaError, res);
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "HIP failure:"));  // positive anchor for the empty-order check
  EXPECT_TRUE(g_cleanupCallOrder.empty());
  EXPECT_EQ(0, g_tunerFinalizeCalls);
  EXPECT_EQ(3, g_currentDevice);
  EXPECT_EQ(2, c.abortRef);  // pins current behaviour: a device error skips commFree, so the comm leaks

  // Restore only this hook: ResetHipFakes() would also revert the InstallCommAllocSuccess results commFree needs.
  g_hipSetDevice = savedSetDevice;
  ASSERT_NO_FATAL_FAILURE(ReleaseUncleanedComm(c));
}

// --- tuner->finalize failure arm: unload and commFree must not run ---
TEST_F(InitMicrotest, CommCleanup_TunerFinalizeFails_SkipsUnloadAndFree) {
  CleanupComm c;
  ASSERT_NO_FATAL_FAILURE(MakeCleanupComm(c, /*withTuner=*/true));
  g_currentDevice = 3;
  g_tunerFinalizeResult = ncclInvalidUsage;  // distinct from every other arm's code

  EXPECT_EQ(ncclInvalidUsage, commCleanup(c.comm));

  EXPECT_EQ(std::vector<std::string>({"tunerFinalize"}), g_cleanupCallOrder);
  EXPECT_EQ(nullptr, g_ncclTunerPluginUnloadLastComm);
  EXPECT_EQ(5, g_currentDevice);  // the device was set before the failure
  EXPECT_EQ(2, c.abortRef);       // pins current behaviour: a tuner plugin error leaks the whole comm

  ASSERT_NO_FATAL_FAILURE(ReleaseUncleanedComm(c));
}

// --- ncclTunerPluginUnload failure arm: commFree must not run ---
TEST_F(InitMicrotest, CommCleanup_TunerUnloadFails_SkipsFree) {
  CleanupComm c;
  ASSERT_NO_FATAL_FAILURE(MakeCleanupComm(c, /*withTuner=*/true));
  ScopedHook unload(g_ncclTunerPluginUnload, [](ncclComm*) { return ncclSystemError; });

  EXPECT_EQ(ncclSystemError, commCleanup(c.comm));

  EXPECT_EQ(std::vector<std::string>({"tunerFinalize", "tunerUnload"}), g_cleanupCallOrder);
  EXPECT_EQ(1, g_tunerFinalizeCalls);
  EXPECT_EQ(2, c.abortRef);

  ASSERT_NO_FATAL_FAILURE(ReleaseUncleanedComm(c));
}

// --- commFree failure arm: the error reaches the caller unchanged ---
TEST_F(InitMicrotest, CommCleanup_CommFreeFails_PropagatesError) {
  CleanupComm c;
  ASSERT_NO_FATAL_FAILURE(MakeCleanupComm(c, /*withTuner=*/true));
  g_ncclCeFinalizeResult = ncclInternalError;  // commFree's first NCCLCHECK; it bails before free(comm)

  EXPECT_EQ(ncclInternalError, commCleanup(c.comm));

  EXPECT_EQ(std::vector<std::string>({"tunerFinalize", "tunerUnload", "commFree"}), g_cleanupCallOrder);
  EXPECT_EQ(2, c.abortRef);

  ASSERT_NO_FATAL_FAILURE(ReleaseUncleanedComm(c));
}

#ifdef USE_AMDSMI
// --- fabric telemetry release sits ahead of every fallible step of teardown ---
// Teardown is expected to fail on abort, and cudaSetDevice is the earliest step that
// can bail. A release behind it would leave the sampler polling a GPU whose comm is
// gone, so this pins it ahead of even that one.
TEST_F(InitMicrotest, CommCleanup_TelemetryAcquired_ReleasesEvenWhenTeardownFails) {
  ScopedHook acquire(g_amdSmiFabricTelemetryAcquire,
                     [](uint32_t, uint64_t, int, bool* acquired) {
                       *acquired = true;
                       return ncclSuccess;
                     });
  ScopedHook release(g_amdSmiFabricTelemetryRelease, [](uint32_t) { return ncclSuccess; });
  CleanupComm c;
  ASSERT_NO_FATAL_FAILURE(MakeCleanupComm(c, /*withTuner=*/false));
  ASSERT_TRUE(c.comm->fabricTelemetryAcquired) << "commAlloc never recorded the session ref";

  ncclResult_t res = ncclSuccess;
  std::string log;
  {
    // Scoped so the hook is back to normal before ReleaseUncleanedComm runs.
    ScopedHook setDevice(g_hipSetDevice, [](int) { return hipErrorInvalidDevice; });
    log = RcclUnitTesting::CaptureLog([&] { res = commCleanup(c.comm); });
  }

  EXPECT_EQ(ncclUnhandledCudaError, res);
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "HIP failure:"));  // the step really did fail
  EXPECT_EQ(1, release.calls) << "a failing teardown stranded the device in the sampler's device list";
  EXPECT_FALSE(c.comm->fabricTelemetryAcquired) << "a retried teardown would double-release";

  ASSERT_NO_FATAL_FAILURE(ReleaseUncleanedComm(c));
  EXPECT_EQ(1, release.calls) << "the retry released the same device twice";
}
#endif  // USE_AMDSMI

// ===========================================================================
// initTransportsRank's supporting cast: four helpers it calls that are already
// compiled into this TU and need no seams. Every one computes a result, so the
// oracle is the whole output -- a "did it return ncclSuccess?" check here would
// be green and prove nothing.
// ===========================================================================

// --- initNvlDomainInfo (init.cc:1272), reached at init.cc:2047 ---
TEST_F(InitMicrotest, InitNvlDomainInfo_CopiesNodeAndRankCounts) {
  auto comm = std::make_unique<ncclComm>();
  comm->nNodes = 3;  // three pairwise-distinct values, so any field-to-field swap is visible
  comm->minLocalRanks = 5;
  comm->maxLocalRanks = 7;
  EXPECT_EQ(ncclSuccess, initNvlDomainInfo(comm.get()));
  EXPECT_EQ(3, comm->nvlDomainInfo.nNvlDomains);
  EXPECT_EQ(5, comm->nvlDomainInfo.minRanksPerNvlDomain);
  EXPECT_EQ(7, comm->nvlDomainInfo.maxRanksPerNvlDomain);
}

TEST_F(InitMicrotest, InitNvlDomainInfo_SingleNodeUniform_MinEqualsMax) {
  auto comm = std::make_unique<ncclComm>();
  comm->nNodes = 1;
  comm->minLocalRanks = comm->maxLocalRanks = 8;
  EXPECT_EQ(ncclSuccess, initNvlDomainInfo(comm.get()));
  EXPECT_EQ(1, comm->nvlDomainInfo.nNvlDomains);
  EXPECT_EQ(8, comm->nvlDomainInfo.minRanksPerNvlDomain);
  EXPECT_EQ(8, comm->nvlDomainInfo.maxRanksPerNvlDomain);
}

// --- rcclComputeCheapPostSendFenceOff (rccl_common.h:261), reached at init.cc:1804 ---
// Returns 1 = full __threadfence_system(), 0 = cheap fence. Each test picks an arch whose
// AUTO verdict is the opposite of the expected answer, so an arm cannot pass by coincidence.
TEST_F(InitMicrotest, CheapPostSendFenceOff_NoUncachedSupport_ForcesFullFence) {
  EXPECT_EQ(1, rcclComputeCheapPostSendFenceOff(940, /*param=*/2, /*uncachedMemSupported=*/false));
}
TEST_F(InitMicrotest, CheapPostSendFenceOff_ParamTwo_ForcesCheapFenceOnAnyArch) {
  EXPECT_EQ(0, rcclComputeCheapPostSendFenceOff(950, /*param=*/2, true));  // 950 auto would be 1
}
TEST_F(InitMicrotest, CheapPostSendFenceOff_ParamOne_ForcesFullFenceOnAnyArch) {
  EXPECT_EQ(1, rcclComputeCheapPostSendFenceOff(940, /*param=*/1, true));  // 940 auto would be 0
}
TEST_F(InitMicrotest, CheapPostSendFenceOff_AutoGfx942_EnablesCheapFence) {
  EXPECT_EQ(0, rcclComputeCheapPostSendFenceOff(940, /*param=*/0, true));
}
TEST_F(InitMicrotest, CheapPostSendFenceOff_AutoGfx1250_EnablesCheapFence) {
  EXPECT_EQ(0, rcclComputeCheapPostSendFenceOff(1250, /*param=*/0, true));
}
TEST_F(InitMicrotest, CheapPostSendFenceOff_AutoGfx950_KeepsFullFence) {
  EXPECT_EQ(1, rcclComputeCheapPostSendFenceOff(950, /*param=*/0, true));
}
TEST_F(InitMicrotest, CheapPostSendFenceOff_AutoUnknownArch_KeepsFullFence) {
  EXPECT_EQ(1, rcclComputeCheapPostSendFenceOff(0, /*param=*/0, true));
}

// --- ncclP2pChannelForPart (device.h:388), reached at init.cc:2293/2298 ---
namespace {
// The channel each part maps to. Asserting the WHOLE vector is the point: a single-entry
// oracle survives almost any base/shift mutation, since one entry often still matches.
std::vector<int> P2pPartMap(int nChannels, int base, int nParts, int nNodes, int shiftSize) {
  std::vector<int> out;
  for (int p = 0; p < nParts; ++p)
    out.push_back(ncclP2pChannelForPart(nChannels, base, p, nParts, nNodes, shiftSize));
  return out;
}
}  // namespace

TEST_F(InitMicrotest, P2pChannelForPart_MultiNodeNoShift_BitReversesAndRotatesByBase) {
  // shiftSize==-1 && nNodes>2 -> reverseBits(part, log2(8)) rotated by base=3.
  EXPECT_EQ(std::vector<int>({3, 7, 5, 1, 4, 0, 6, 2}),
            P2pPartMap(/*nChannels=*/8, /*base=*/3, /*nParts=*/8, /*nNodes=*/4, /*shiftSize=*/-1));
}
TEST_F(InitMicrotest, P2pChannelForPart_BitReversal_IsAPermutationOfAllChannels) {
  auto map = P2pPartMap(8, /*base=*/3, /*nParts=*/8, /*nNodes=*/4, /*shiftSize=*/-1);
  std::sort(map.begin(), map.end());
  EXPECT_EQ(std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7}), map);  // every channel used exactly once
}
TEST_F(InitMicrotest, P2pChannelForPart_MultiNodeWithShift_UsesLinearShiftMapping) {
  EXPECT_EQ(std::vector<int>({4, 6, 0, 2}),
            P2pPartMap(/*nChannels=*/8, /*base=*/2, /*nParts=*/4, /*nNodes=*/4, /*shiftSize=*/1));
}
TEST_F(InitMicrotest, P2pChannelForPart_TwoNodes_UsesBaseTimesNPartsMapping) {
  EXPECT_EQ(std::vector<int>({6, 7}),
            P2pPartMap(/*nChannels=*/8, /*base=*/3, /*nParts=*/2, /*nNodes=*/2, /*shiftSize=*/1));
}
TEST_F(InitMicrotest, P2pChannelForPart_SingleNodeNoShift_StillUsesBaseTimesNParts) {
  // shiftSize==-1 alone is not enough: nNodes>2 must also hold, else the third arm wins.
  EXPECT_EQ(std::vector<int>({2, 3}),
            P2pPartMap(/*nChannels=*/8, /*base=*/1, /*nParts=*/2, /*nNodes=*/1, /*shiftSize=*/-1));
}
TEST_F(InitMicrotest, P2pChannelForPart_NNodesTwoVsThree_SelectsDifferentArms) {
  // Pins the `nNodes > 2` boundary: a `>=` mutation makes these two maps identical.
  EXPECT_EQ(std::vector<int>({4, 5, 6, 7}), P2pPartMap(8, 3, 4, /*nNodes=*/2, /*shiftSize=*/1));
  EXPECT_EQ(std::vector<int>({5, 7, 1, 3}), P2pPartMap(8, 3, 4, /*nNodes=*/3, /*shiftSize=*/1));
}

// --- Which channel counts a P2P work's completion (src/include/device.h, channel.h) ---
// Host code runs part p of a P2P work on ncclP2pChannelForPart(base, p) for p < the work's channel count
// (1..ppp), with base = ncclP2pChannelBaseForRound(round), and every work has a part 0. On the device each of those
// channels sees the work, and progressCounterScanBatch (src/device/common.h) counts it on the channel for which
// ncclP2pChannelRunsFirstPart(base, channel) holds. This checks, on the production functions, that for every
// round and every channel count exactly one of the work's parts lands on such a channel and that it is part 0, so
// each work is counted once. It does not run the kernel: the GPU tests RasProgressCountersP2p.* are the end-to-end
// check. channelBase itself is not the counting channel in RCCL (on at most two nodes part 0 runs on
// base * ppp), so a predicate of `channel == base` fails every case below except one channel per peer and the
// bit-reversal map.
namespace {
// Rounds 0..nRanks-1 that, with or without P2P batching, have a channel count whose work is not counted exactly
// once, on the channel of part 0.
std::vector<int> P2pRoundsNotCountedOnceOnPartZero(int nNodes, int nRanks, int nChannels, int ppp,
                                                   int shiftSize = -1) {
  // Multi-node bases consult the PXN settings; PXN disabled (the default) keeps the plain base stride.
  ScopedHook pxnDisable(g_pxnDisable, [](struct ncclComm*) { return 1; });
  auto comm = std::make_unique<ncclComm>();
  comm->nNodes = nNodes;
  comm->nRanks = nRanks;
  comm->maxLocalRanks = nRanks / nNodes;
  std::vector<int> bad;
  for (int round = 0; round < nRanks; ++round) {
    bool once = true;
    for (int batch = 0; batch <= 1; ++batch) {
      const int base = ncclP2pChannelBaseForRound(comm.get(), round, batch);
      for (int nWorkParts = 1; nWorkParts <= ppp; ++nWorkParts) {
        int counted = 0;
        for (int part = 0; part < nWorkParts; ++part) {
          const int channel = ncclP2pChannelForPart(nChannels, base, part, ppp, nNodes, shiftSize);
          if (ncclP2pChannelRunsFirstPart(nChannels, base, channel, ppp, nNodes, shiftSize)) {
            ++counted;
            once &= part == 0;
          }
        }
        once &= counted == 1;
      }
    }
    if (!once) bad.push_back(round);
  }
  return bad;
}
}  // namespace

TEST_F(InitMicrotest, P2pProgressCount_OneChannelPerPeer_CountsEachWorkOnceOnPartZero) {
  EXPECT_EQ(std::vector<int>{}, P2pRoundsNotCountedOnceOnPartZero(/*nNodes=*/1, /*nRanks=*/8, /*nChannels=*/8,
                                                                  /*ppp=*/1));
  EXPECT_EQ(std::vector<int>{}, P2pRoundsNotCountedOnceOnPartZero(2, 16, 16, 1));
}
TEST_F(InitMicrotest, P2pProgressCount_EveryChannelPerPeer_CountsEachWorkOnceOnPartZero) {
  EXPECT_EQ(std::vector<int>{}, P2pRoundsNotCountedOnceOnPartZero(1, 8, 8, /*ppp=*/8));
}
// Two channels per peer is the gfx942 single-node default.
TEST_F(InitMicrotest, P2pProgressCount_TwoChannelsPerPeerSingleNode_CountsEachWorkOnceOnPartZero) {
  EXPECT_EQ(std::vector<int>{}, P2pRoundsNotCountedOnceOnPartZero(/*nNodes=*/1, /*nRanks=*/8, /*nChannels=*/8,
                                                                  /*ppp=*/2));
}
TEST_F(InitMicrotest, P2pProgressCount_TwoChannelsPerPeerTwoNodes_CountsEachWorkOnceOnPartZero) {
  EXPECT_EQ(std::vector<int>{}, P2pRoundsNotCountedOnceOnPartZero(/*nNodes=*/2, /*nRanks=*/16, /*nChannels=*/16,
                                                                  /*ppp=*/2));
}
TEST_F(InitMicrotest, P2pProgressCount_FourChannelsPerPeerSingleNode_CountsEachWorkOnceOnPartZero) {
  EXPECT_EQ(std::vector<int>{}, P2pRoundsNotCountedOnceOnPartZero(1, 8, 16, /*ppp=*/4));
}
// More than two nodes uses the bit-reversal map, or the shift map when NCCL_P2P_SHIFT_SIZE is set.
TEST_F(InitMicrotest, P2pProgressCount_ThreeOrMoreNodes_CountsEachWorkOnceOnPartZero) {
  EXPECT_EQ(std::vector<int>{}, P2pRoundsNotCountedOnceOnPartZero(/*nNodes=*/4, /*nRanks=*/32, /*nChannels=*/32,
                                                                  /*ppp=*/2));
  EXPECT_EQ(std::vector<int>{}, P2pRoundsNotCountedOnceOnPartZero(4, 32, 32, /*ppp=*/4, /*shiftSize=*/2));
}

// --- collNetSupport (coll_net.h:87), reached at init.cc:1614/1868 ---
TEST_F(InitMicrotest, CollNetSupport_NoCollNetPlugin_ReturnsZero) {
  auto comm = std::make_unique<ncclComm>();
  EXPECT_EQ(0, collNetSupport(comm.get()));
}
TEST_F(InitMicrotest, CollNetSupport_CollNetPluginPresent_ReturnsOne) {
  auto comm = std::make_unique<ncclComm>();
  ncclCollNet_t collNet{};
  comm->ncclCollNet = &collNet;
  EXPECT_EQ(1, collNetSupport(comm.get()));
}

// ===========================================================================
// initTransportsRank (init.cc:1386) -- error-injection ladder, rung 1.
// 52 of its 121 calls are still fail-loud stubs, so instead of driving the happy path each test
// arms the LAST seam it needs to fail and everything before that runs for real. Covers :1462-1576,
// stopping at ncclTopoGetSystem, whose seam defaults to failure to serve as the terminator.
// Only :1488 returns without reaching the single exit: block, so g_ncclOsCpuCountCalls -- which
// exit::2403 always bumps -- is the oracle for "cleanup ran".
// ===========================================================================
namespace {

// Survives fillInfo (sharedRes for ginState, ncclNet for the dmaBuf probe) and the exit: block.
// Owns the peerInfo table the UUT ncclCalloc's at :1464 -- production frees it in commFree, so
// without this destructor every test here leaks it.
class TransportsRankComm {
 public:
  TransportsRankComm(int nRanks, int rank, const char* archName = "gfx942")
      : comm_(new ncclComm{}), sr_(new ncclSharedResources{}), net_(new ncclNet_t{}),
        archName_(archName) {
    comm_->rank = rank;
    comm_->nRanks = nRanks;
    comm_->sharedRes = sr_.get();  // owner stays null, so exit::2408 short-circuits before ncclCuMemEnable
    comm_->ncclNet = net_.get();
    comm_->archName = archName_.empty() ? nullptr : &archName_[0];
    comm_->commHash = 0xC0FFEEULL;
    comm_->compCap = 90;
    std::memset(timers_, 0, sizeof(timers_));
  }
  // Resetting the seam is not optional bookkeeping: installTopo() parks topo_.get() in a file-scope
  // global, so without this the global outlives the object and holds freed memory until TearDown.
  ~TransportsRankComm() {
    if (topo_) {
      g_ncclTopoGetSystem = [](ncclComm*, ncclTopoSystem**, const char*) { return ncclRemoteError; };
    }
    free(comm_->peerInfo);
    if (comm_->nodeRanks) {
      for (int n = 0; n < comm_->nNodes; ++n) free(comm_->nodeRanks[n].localRankToRank);
      free(comm_->nodeRanks);
    }
    free(comm_->rankToNode);
    free(comm_->rankToLocalRank);
    free(comm_->collNetHeads);
    free(comm_->clique.ranks);
    free(comm_->topParentRanks);
    free(comm_->topParentLocalRanks);
    free(comm_->gproxyConn);
    free(comm_->connectSend);
    free(comm_->connectRecv);
  }
  TransportsRankComm(const TransportsRankComm&) = delete;
  TransportsRankComm& operator=(const TransportsRankComm&) = delete;
  ncclComm* get() { return comm_.get(); }

  // Point ncclTopoGetSystem at a system this object owns, so the ladder can run past :1576 into the
  // topology block. Returns it so tests can assert the fields :1577-1589 and :1622-1639 stamp on it.
  // Nothing in :1386-1648 frees comm->topo (commFree does, and no test calls it), so ownership stays here.
  ncclTopoSystem* installTopo() {
    topo_ = std::make_unique<ncclTopoSystem>();
    ncclTopoSystem* t = topo_.get();
    g_ncclTopoGetSystem = [t](ncclComm*, ncclTopoSystem** out, const char*) {
      if (out) *out = t;  // the :1573 dump-file call site passes NULL
      return ncclSuccess;
    };
    return t;
  }
  uint64_t* timers() { return timers_; }
  int rank() const { return comm_->rank; }
  int nRanks() const { return comm_->nRanks; }

 private:
  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclSharedResources> sr_;
  std::unique_ptr<ncclNet_t> net_;
  std::unique_ptr<ncclTopoSystem> topo_;
  std::string archName_;
  uint64_t timers_[TIMERS_INIT_COUNT];
};

// Per-peer knobs for the scripted AllGather1. Defaults describe the dullest possible peer: same
// node as self, its own process, its own GPU, matching version -- so nothing fires unless asked.
// The entry at selfRank is ignored; fillInfo owns that slot.
struct PeerSpec {
  int node = 0;         // equal values share a hostHash; 0 == self's node
  int proc = -1;        // -1 = its own process; equal values share a pidHash; 0 == self's process
  int version = -1;     // -1 = same as self
  int cuMemSupport = 1;
  int mloPart = -1;     // -1 == NCCL_TOPO_UNDEF, i.e. not an MLOPart GPU
  int nvmlDev = -1;     // -1 = its own device; equal values collide for the :1482 check
  int uuidTag = -1;     // -1 = its own UUID; equal values (>=1) make two peers the same GPU
  int64_t busId = 0;    // equal values are the same PCI function, i.e. the same partition
  int compCap = -1;     // -1 = same as self
  int tuningPartition = -1;  // -1 = same as self
  int ipcExport = -1;   // -1 = same as self; else hasIpcExport
  ncclComm* comm = nullptr;  // only read for same-process peers (:1527, :1549)
  const ncclPeerInfo* base = nullptr;  // non-null: start from this slot instead of zeros; the knobs above still apply
};

// Scripts g_bootstrapAllGather for the sizeof(ncclPeerInfo) site at :1466.
//
// It deliberately does NOT write the calling rank's slot. fillInfo filled it one line earlier and
// a real allgather gathers your contribution rather than inventing it; overwriting it would erase
// the oracle for everything fillInfo computed. Peer values are derived FROM the self slot so the
// modelled table stays self-consistent. ADD_FAILURE (not EXPECT_*) because this runs inside a
// std::function, where an EXPECT_ reports at a confusing site and lets the UUT run on bad data.
void InstallPeerInfoAllGather(TransportsRankComm& c, std::vector<PeerSpec> specs) {
  const int selfRank = c.rank();
  const int nranks = c.nRanks();
  if (static_cast<int>(specs.size()) != nranks || selfRank < 0 || selfRank >= nranks) {
    ADD_FAILURE() << "InstallPeerInfoAllGather: " << specs.size() << " specs for nranks " << nranks
                  << ", selfRank " << selfRank << " -- the self-slot oracle would be skipped silently";
    return;
  }
  g_bootstrapAllGather = [specs, selfRank, nranks](void*, void* allData, int size) -> ncclResult_t {
    if (size != static_cast<int>(sizeof(ncclPeerInfo))) {
      ADD_FAILURE() << "AllGather1 payload size " << size << ", expected sizeof(ncclPeerInfo)";
      return ncclInvalidArgument;  // distinct from every seam default, so a stray hit is traceable
    }
    auto* info = static_cast<ncclPeerInfo*>(allData);
    const ncclPeerInfo self = info[selfRank];  // copied first: every peer is derived from it
    if (self.version != NCCL_VERSION_CODE) ADD_FAILURE() << "fillInfo did not stamp version";
    if (self.comm == nullptr) ADD_FAILURE() << "fillInfo did not stamp comm (needed by :1549)";
    for (int i = 0; i < nranks; ++i) {
      if (i == selfRank) continue;  // assert-only above; never overwrite our own contribution
      const PeerSpec& s = specs[i];
      info[i] = s.base ? *s.base : ncclPeerInfo{};
      info[i].rank = i;
      info[i].version = s.version < 0 ? self.version : s.version;
      info[i].hostHash = self.hostHash + s.node;
      info[i].pidHash = self.pidHash + (s.proc < 0 ? 1000 + i : s.proc);
      info[i].cuMemSupport = s.cuMemSupport;
      info[i].mloPart = s.mloPart;
      info[i].nvmlDev = s.nvmlDev < 0 ? 100 + i : s.nvmlDev;  // self is 0, so -1 never collides
      info[i].busId = s.busId;  // defaults to 0, as does self's: fillInfo copies the zero-init comm->busId
      std::memset(&info[i].gpuUuid, 0, sizeof(info[i].gpuUuid));
      reinterpret_cast<unsigned char*>(&info[i].gpuUuid)[0] =
          static_cast<unsigned char>(s.uuidTag < 0 ? i + 1 : s.uuidTag);  // 1-based: never matches self's zeros
      info[i].cudaCompCap = s.compCap < 0 ? self.cudaCompCap : s.compCap;
      info[i].tuningPartition = s.tuningPartition < 0 ? self.tuningPartition : s.tuningPartition;
      info[i].shmDev = self.shmDev;
      info[i].hasIpcExport = s.ipcExport < 0 ? self.hasIpcExport : s.ipcExport != 0;
      info[i].nPeerAccessBusIds = 0;
      info[i].peerAccessListsReachable = false;
      info[i].comm = s.comm;
    }
    return ncclSuccess;
  };
}

// Restores g_ncclTopoGetSystem when it goes out of scope. Needed only where the installed lambda
// captures a stack local by reference -- the global would otherwise outlive what it points at.
class ScopedTopoGetSystem {
 public:
  ~ScopedTopoGetSystem() {
    g_ncclTopoGetSystem = [](ncclComm*, ncclTopoSystem**, const char*) { return ncclRemoteError; };
  }
};

}  // namespace

// --- AllGather1: allocation, fillInfo, the allgather itself (init.cc:1462-1466) ---

TEST_F(InitMicrotest, InitTransportsRank_PeerInfoCallocFails_ReturnsSystemError) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  g_callocFailAt = 0;  // the UUT's :1464 is the first ncclCalloc this test reaches
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclOsCpuCountCalls);  // left through fail: -> exit:
}

TEST_F(InitMicrotest, InitTransportsRank_FillInfoFails_PropagatesAndSkipsAllGather) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  g_hipGetDeviceProperties = [](hipDeviceProp_t*, int) { return hipErrorInvalidValue; };
  g_bootstrapAllGather = [](void*, void*, int) -> ncclResult_t {
    ADD_FAILURE() << "AllGather1 must not run after fillInfo failed";
    return ncclInternalError;
  };
  EXPECT_EQ(ncclUnhandledCudaError, initTransportsRank(c.get(), nullptr, c.timers()));
}

TEST_F(InitMicrotest, InitTransportsRank_AllGatherFails_PropagatesAndLeavesPeerInfoInvalid) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);  // g_bootstrapAllGather defaults to ncclInternalError
  EXPECT_EQ(ncclInternalError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_FALSE(c.get()->peerInfoValid);  // :1467 sits past the failure point
}

TEST_F(InitMicrotest, InitTransportsRank_AllGatherSucceeds_MarksPeerInfoValid) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));  // stops at :1576
  EXPECT_TRUE(c.get()->peerInfoValid);  // positive anchor for the negative assertion above
}

// --- The peer-scan loop (init.cc:1470-1495) ---

TEST_F(InitMicrotest, InitTransportsRank_PeerVersionMismatch_WarnsWithBothRanksAndVersions) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/1);
  std::vector<PeerSpec> specs(4);
  specs[2].version = 12345;
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclInvalidUsage, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  // Anchor on the VALUES, not the label: LogHas(log, "Mismatched") passes whatever the ranks were.
  const std::string want = "rank 2 version 12345 rank 1 version " + std::to_string(NCCL_VERSION_CODE);
  EXPECT_TRUE(LogHas(log, want.c_str())) << "actual log:\n" << log;
}

// Both need g_cuMemEnable armed: fillInfo stamps OUR slot from it (:1062) and the scan at :1478
// reads every slot including our own, so with the default of 0 self clears comm->cuMemSupport and
// the peer under test proves nothing.
TEST_F(InitMicrotest, InitTransportsRank_PeerWithoutCuMemSupport_ClearsCommCuMemSupport) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  g_cuMemEnable = [] { return 1; };
  std::vector<PeerSpec> specs(4);
  specs[2].cuMemSupport = 0;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->cuMemSupport);
}

TEST_F(InitMicrotest, InitTransportsRank_AllPeersCuMemSupport_KeepsCommCuMemSupportSet) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  g_cuMemEnable = [] { return 1; };
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, c.get()->cuMemSupport);  // :1469 sets it, the loop never clears it
}

TEST_F(InitMicrotest, InitTransportsRank_PeerWithMloPart_SetsHasMloPart) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[3].mloPart = 2;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_TRUE(c.get()->hasMloPart);
}

// RCCL_TUNING_PARTITION_MODE: after AllGather1 the comm re-picks its tuning table from every
// rank's request -- DPX only when all of them ask for it.
TEST_F(InitMicrotest, InitTransportsRank_EveryRankAsksDpx_PicksTheDpxTable) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  g_pciComputePartition = "DPX";  // fillInfo's own slot asks for DPX; peers copy it
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  InstallFakeTuningTables();
  c.get()->archThresholds = nullptr;
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(&kFakeDpxTable, c.get()->archThresholds);
  EXPECT_EQ(1, g_archThresholdsCalls);
}

// Rank 0 itself asks for DPX, so only counting every peer's slot can pick SPX.
TEST_F(InitMicrotest, InitTransportsRank_OnePeerAsksSpx_PicksTheSpxTable) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  g_pciComputePartition = "DPX";
  std::vector<PeerSpec> specs(4);
  specs[2].tuningPartition = RCCL_TUNING_PARTITION_SPX;
  InstallPeerInfoAllGather(c, specs);
  InstallFakeTuningTables();
  c.get()->archThresholds = &kFakeDpxTable;
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(&kFakeSpxTable, c.get()->archThresholds);
}

TEST_F(InitMicrotest, InitTransportsRank_NoPeerWithMloPart_LeavesHasMloPartUnset) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_FALSE(c.get()->hasMloPart);
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// HIP fillInfo stamps mloPart=0 on every physical function-0 GPU as a topo overlay
// hint (not a real MLO partition). busId defaults to 0 in the scripted AllGather,
// so fn==0. That combination must not set hasMloPart or multi-node GIN/CE dies.
TEST_F(InitMicrotest, InitTransportsRank_HipOverlayMloPart0Fn0_LeavesHasMloPartUnset) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[1].mloPart = 0;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_FALSE(c.get()->hasMloPart);
}
#endif

// The GIN gate itself (:2593). initTransportsRank cannot be driven to that line from any rung here
// -- it is ~380 lines past the rung-4 terminator, with ncclTopoComputeP2pChannels,
// rcclCommSetP2pShiftSize, ncclProfilerPluginInit, ncclTransportCheckP2pType and ncclProxyCreate
// still fail-loud in between -- so the condition is lifted into ginGateAllows() and asserted
// directly. These are what make NCCL_GIN_MLOPART's effect detectable: without them, flipping the
// parameter's meaning or dropping the hasMloPart term leaves the whole suite green. The helper
// takes the communicator so the production call site cannot transpose cuMemGdrSupport and
// hasMloPart; the fields below are the only ones it reads.

// Heap-allocated: ncclComm's copy is deleted, and one value is already ~3.7 MiB, so two
// locals in the veto case below blow an 8 MiB stack. Same shape as FreshComm.
static std::unique_ptr<ncclComm> GinGateComm(bool cuMemGdrSupport, bool hasMloPart, int nNodes = 1) {
  auto c = std::make_unique<ncclComm>();
  c->cuMemGdrSupport = cuMemGdrSupport;
  c->hasMloPart = hasMloPart;
  c->nNodes = nNodes;
  return c;
}

// The AICOMRCCL-2387 regression itself: a CPX partition carries mloPart, so with the parameter off
// every partitioned rank loses GIN, on any shape.
TEST_F(InitMicrotest, GinGate_PartitionedCommWithMloPartDisabled_RefusesGin) {
  SetParams({{"GIN_MLOPART", 0}});
  auto oneNode = GinGateComm(/*cuMemGdrSupport=*/true, /*hasMloPart=*/true, /*nNodes=*/1);
  auto twoNode = GinGateComm(/*cuMemGdrSupport=*/true, /*hasMloPart=*/true, /*nNodes=*/2);
  EXPECT_FALSE(ginGateAllows(/*ginTypeBitMask=*/UINT64_MAX, oneNode.get()));
  EXPECT_FALSE(ginGateAllows(UINT64_MAX, twoNode.get()));
}

// The fix: an explicit 1 readmits them on any number of nodes. This is the opt-in a multi-node
// partitioned deployment needs, since the default below stops at one node.
TEST_F(InitMicrotest, GinGate_PartitionedCommWithMloPartEnabled_AllowsGin) {
  SetParams({{"GIN_MLOPART", 1}});
  auto oneNode = GinGateComm(/*cuMemGdrSupport=*/true, /*hasMloPart=*/true, /*nNodes=*/1);
  auto twoNode = GinGateComm(/*cuMemGdrSupport=*/true, /*hasMloPart=*/true, /*nNodes=*/2);
  EXPECT_TRUE(ginGateAllows(UINT64_MAX, oneNode.get()));
  EXPECT_TRUE(ginGateAllows(UINT64_MAX, twoNode.get()));
}

// The parameter governs partitioned communicators only. An unpartitioned one keeps GIN even with
// the parameter off, so a regression that widened the carve-out would show up here.
TEST_F(InitMicrotest, GinGate_UnpartitionedCommIgnoresMloPartParam) {
  SetParams({{"GIN_MLOPART", 0}});
  auto c = GinGateComm(/*cuMemGdrSupport=*/true, /*hasMloPart=*/false, /*nNodes=*/2);
  EXPECT_TRUE(ginGateAllows(UINT64_MAX, c.get()));
}

// The default, with no override installed: a partition on one node is admitted. This is the
// verified shape -- 8 ranks across two OAMs of one host -- and it is the case the fix exists for,
// so a default that refused it would put the AICOMRCCL-2387 failure back.
TEST_F(InitMicrotest, GinGate_MloPartDefaultAllowsPartitionOnOneNode) {
  auto c = GinGateComm(/*cuMemGdrSupport=*/true, /*hasMloPart=*/true, /*nNodes=*/1);
  EXPECT_TRUE(ginGateAllows(UINT64_MAX, c.get()));
}

// The other half of the default, and the reason it is not a plain 1: past one node, admitting a
// partition also reaches the hierarchical CE path, which nothing has run on partitioned hardware.
// Deleting the node term leaves every other case in this suite green.
TEST_F(InitMicrotest, GinGate_MloPartDefaultRefusesPartitionAcrossNodes) {
  auto c = GinGateComm(/*cuMemGdrSupport=*/true, /*hasMloPart=*/true, /*nNodes=*/2);
  EXPECT_FALSE(ginGateAllows(UINT64_MAX, c.get()));
}

// The node term is scoped to partitioned communicators: an ordinary multi-node comm is the case GIN
// exists for and must keep it under the default.
TEST_F(InitMicrotest, GinGate_MloPartDefaultIgnoresNodeCountWhenUnpartitioned) {
  auto c = GinGateComm(/*cuMemGdrSupport=*/true, /*hasMloPart=*/false, /*nNodes=*/8);
  EXPECT_TRUE(ginGateAllows(UINT64_MAX, c.get()));
}

// The other two terms still veto, with the parameter on, so the carve-out did not swallow them.
TEST_F(InitMicrotest, GinGate_NoSupportedGinTypeOrNoCuMemGdr_RefusesGin) {
  SetParams({{"GIN_MLOPART", 1}});
  auto noType = GinGateComm(/*cuMemGdrSupport=*/true, /*hasMloPart=*/false);
  auto noGdr = GinGateComm(/*cuMemGdrSupport=*/false, /*hasMloPart=*/false);
  EXPECT_FALSE(ginGateAllows(/*ginTypeBitMask=*/0, noType.get()));
  EXPECT_FALSE(ginGateAllows(UINT64_MAX, noGdr.get()));
}

// The connection type chosen after ncclGinSetDefaultBackend. AICOMRCCL-3417: dropping Anvil SDMA on
// a multi-host communicator can leave no backend, and that communicator must stay NONE.
TEST_F(InitMicrotest, GinConnectionType_NoBackendLeft_StaysNone) {
  auto comm = std::make_unique<ncclComm>();
  comm->contiguousRanksPerHost = 8;
  comm->ginState.supported = false;
  EXPECT_EQ(ginConnectionType(comm.get(), /*globalCrossNicSupport=*/true), NCCL_GIN_CONNECTION_NONE);
  EXPECT_EQ(ginConnectionType(comm.get(), /*globalCrossNicSupport=*/false), NCCL_GIN_CONNECTION_NONE);
}

TEST_F(InitMicrotest, GinConnectionType_BackendLeft_FullOrRail) {
  auto comm = std::make_unique<ncclComm>();
  comm->ginState.supported = true;
  comm->contiguousRanksPerHost = 8;
  EXPECT_EQ(ginConnectionType(comm.get(), /*globalCrossNicSupport=*/true), NCCL_GIN_CONNECTION_FULL);
  EXPECT_EQ(ginConnectionType(comm.get(), /*globalCrossNicSupport=*/false), NCCL_GIN_CONNECTION_RAIL);
  comm->contiguousRanksPerHost = INT_MAX;
  EXPECT_EQ(ginConnectionType(comm.get(), /*globalCrossNicSupport=*/false), NCCL_GIN_CONNECTION_NONE);
}

// NOT ASSERTABLE FROM THIS RUNG, deliberately: the four `global*Support` accumulators at :1491-1494 are
// function-locals first read at :2347-2363, ~700 lines past the terminator. They execute (so they count
// as covered) but nothing here can observe them, and deleting any of the four leaves the suite green.
// Adding PeerSpec knobs would not help without an oracle -- assert them from the rung reaching :2347.
// Tracked under AICOMRCCL-1685 along with the rest of this suite.
TEST_F(InitMicrotest, InitTransportsRank_ComputesMinAndMaxCompCapAcrossPeers) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[1].compCap = 42;   // asymmetric around self's 90, so swapping min/max is visible
  specs[2].compCap = 110;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(42, c.get()->minCompCap);
  EXPECT_EQ(110, c.get()->maxCompCap);
}

// --- The duplicate-GPU guard (init.cc:1484-1489) ---

TEST_F(InitMicrotest, InitTransportsRank_DuplicateGpuUuidSameHost_ReturnsInvalidUsageAndSkipsCleanup) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[1].uuidTag = 9;  // ranks 1 and 2: same node (default) and the same GPU UUID
  specs[2].uuidTag = 9;
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclInvalidUsage, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_TRUE(LogHas(log, "Multiple Ranks are using the same GPU/Partition")) << "actual log:\n" << log;
  // :1488 is the ONE place that returns without reaching exit:. A return-code oracle cannot see this.
  EXPECT_EQ(0, g_ncclOsCpuCountCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_DuplicateGpuUuidDifferentHosts_IsAllowed) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[1].uuidTag = 9;
  specs[2].uuidTag = 9;
  specs[2].node = 1;  // same UUID but a different host -- the hostHash conjunct at :1484 saves it
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));  // ran on to :1576
  });
  // No log-liveness anchor is possible in the DEFAULT build: the only line this path logs is the :1547
  // TRACE, compiled out unless ENABLE_TRACE. The oracle is the two positive anchors below instead --
  // the ncclRemoteError sentinel (proves :1576 was reached) and the exit: call count.
  EXPECT_FALSE(LogHas(log, "Multiple Ranks are using the same GPU/Partition")) << "actual log:\n" << log;
  EXPECT_EQ(1, g_ncclOsCpuCountCalls);  // positive anchor: it really did reach exit:
}

// AICOMRCCL-2749. The CPX shape: one UUID, one bus/device, eight PCI functions. hipDeviceGetUuid
// returns KFD's per-device unique_id, so every partition of an MI300X OAM reports the same UUID;
// only the function nibble tells them apart. Measured on an MI300X node in CPX: 63
// partitions, 8 distinct UUIDs and 63 distinct busIds. Dropping the busId conjunct
// refuses this communicator, which is the whole bug -- one rank per partition is how CPX is run.
TEST_F(InitMicrotest, InitTransportsRank_SameGpuUuidDifferentPciFunctions_IsAllowed) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[1].uuidTag = 9;
  specs[2].uuidTag = 9;
  specs[1].busId = 0x1b001;  // 0000:1b:00.1 and .2: two CPX partitions of the OAM at 0000:1b:00
  specs[2].busId = 0x1b002;
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));  // ran on to the topo seam
  });
  EXPECT_FALSE(LogHas(log, "Multiple Ranks are using the same GPU/Partition")) << "actual log:\n" << log;
  EXPECT_EQ(1, g_ncclOsCpuCountCalls);  // positive anchor: it really did reach exit:
}

// The conjunct narrows the guard, it does not disable it: a genuine two-ranks-on-one-partition
// misconfiguration matches on busId too and is still refused. Without this, the fix would be
// indistinguishable from the NCCL_MULTI_RANK_GPU_ENABLE=1 workaround it is meant to replace.
// The sibling test above drives the same guard with a nonzero busId, so neither case is passing
// only because the harness leaves busId at 0.
TEST_F(InitMicrotest, InitTransportsRank_SameGpuUuidSamePciFunction_StillRefused) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[1].uuidTag = 9;
  specs[2].uuidTag = 9;
  specs[1].busId = 0x1b003;  // both ranks bound to 0000:1b:00.3
  specs[2].busId = 0x1b003;
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclInvalidUsage, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_TRUE(LogHas(log, "Multiple Ranks are using the same GPU/Partition")) << "actual log:\n" << log;
  EXPECT_EQ(0, g_ncclOsCpuCountCalls);  // the one return that skips exit:
}

// The NVIDIA MLOPart shape is the mirror image and must stay admitted: siblings share a BDF but
// CUDA gives each partition its own UUID, so the UUID conjunct is what separates them there.
TEST_F(InitMicrotest, InitTransportsRank_SamePciFunctionDifferentGpuUuids_IsAllowed) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[1].busId = 0x1b000;  // same BDF, and uuidTag -1 leaves each peer its own UUID
  specs[2].busId = 0x1b000;
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_FALSE(LogHas(log, "Multiple Ranks are using the same GPU/Partition")) << "actual log:\n" << log;
  EXPECT_EQ(1, g_ncclOsCpuCountCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_DuplicateGpuUuid_MultiRankGpuEnabled_Continues) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  SetParams({{"MULTI_RANK_GPU_ENABLE", 1}});
  std::vector<PeerSpec> specs(4);
  specs[1].uuidTag = 9;
  specs[2].uuidTag = 9;
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_FALSE(LogHas(log, "Multiple Ranks are using the same GPU/Partition")) << "actual log:\n" << log;
  EXPECT_EQ(1, g_ncclOsCpuCountCalls);
}

// --- hasMultiRankNvml (init.cc) ---
// NCCL 2.31 switched the (i,j) update from `=` to `|=`, so an early collision is
// sticky. The last-pair test still covers the final (3,2) write.

TEST_F(InitMicrotest, InitTransportsRank_MultiRankNvml_EarlyCollisionOverwrittenByLastPair) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[1].nvmlDev = 7;  // ranks 1 and 2 share a device on the same host
  specs[2].nvmlDev = 7;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_TRUE(c.get()->hasMultiRankNvml);  // |= keeps the early collision
}

TEST_F(InitMicrotest, InitTransportsRank_MultiRankNvml_LastPairCollision_IsTheOnlyOneObserved) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[2].nvmlDev = 7;  // the final (i,j) pair examined is (3,2)
  specs[3].nvmlDev = 7;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_TRUE(c.get()->hasMultiRankNvml);
}

// --- Mismatched git revisions (NCCL 2.32): rank 0 reports them after the peer-scan loop ---
namespace {
// What a rank whose library was built from gitHash contributes: the real fillInfo's slot under that
// rcclGitHash, so the fingerprint it carries is the UUT's own, not one the test made up.
ncclPeerInfo PeerInfoBuiltFrom(TransportsRankComm& c, const char* gitHash) {
  ncclPeerInfo info{};
  const char* const ours = rcclGitHash;
  rcclGitHash = gitHash;
  const ncclResult_t res = fillInfo(c.get(), &info, c.get()->commHash);
  rcclGitHash = ours;
  if (res != ncclSuccess) ADD_FAILURE() << "fillInfo for the peer returned " << res;
  return info;
}

// A revision as the report prints it: the low 32 bits of getHash over the git hash string.
std::string GitFingerprint(const char* gitHash) {
  char hex[16];
  snprintf(hex, sizeof(hex), "0x%08x", static_cast<uint32_t>(getHash(gitHash, strlen(gitHash))));
  return hex;
}
}  // namespace

TEST_F(InitMicrotest, InitTransportsRank_PeerFromOtherGitRevision_Rank0ReportsFirstMismatchOnce) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  const char* const otherRevision = "develop:0badc0d";
  const ncclPeerInfo same = PeerInfoBuiltFrom(c, rcclGitHash);
  const ncclPeerInfo other = PeerInfoBuiltFrom(c, otherRevision);
  std::vector<PeerSpec> specs(4);
  specs[1].base = &same;   // matches, so the report must look past it
  specs[2].base = &other;
  specs[3].base = &other;  // a second mismatch, still one report
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));  // non-fatal: ran on to :1576
  });
  // Anchor on the VALUES: both fingerprints and the first rank that differs.
  const std::string want = "rank 0 fingerprint " + GitFingerprint(rcclGitHash) + ", rank 2 fingerprint " +
                           GitFingerprint(otherRevision);
  EXPECT_TRUE(LogHas(log, want.c_str())) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "rank 3 fingerprint")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, InitTransportsRank_PeersFromSameGitRevision_ReportsNoFingerprint) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  const ncclPeerInfo same = PeerInfoBuiltFrom(c, rcclGitHash);
  std::vector<PeerSpec> specs(4);
  for (PeerSpec& s : specs) s.base = &same;  // InstallPeerInfoAllGather skips the self entry
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_FALSE(LogHas(log, "fingerprint")) << "actual log:\n" << log;
}

// Only rank 0 reports, so a job with mismatched builds prints one line, not one per rank.
TEST_F(InitMicrotest, InitTransportsRank_NonZeroRankSeesOtherGitRevision_ReportsNothing) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/1);
  const ncclPeerInfo other = PeerInfoBuiltFrom(c, "develop:0badc0d");
  std::vector<PeerSpec> specs(4);
  specs[0].base = &other;  // rank 0 differs from this rank; only the rank-0 gate keeps it quiet
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_FALSE(LogHas(log, "fingerprint")) << "actual log:\n" << log;
}

// --- The MNNVL scope test (init.cc:1500-1510) ---
// mnnvlEnable==1 forces the check; ==0 forbids it; anything else (default 2) means "auto", which
// needs (multi-node OR gfx1250) AND p2pLevel != 0. g_ncclMnnvlCheckCalls is the whole oracle --
// the return code is identical either way.

TEST_F(InitMicrotest, InitTransportsRank_UserP2pLevelFails_PropagatesAndSkipsMnnvlCheck) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  g_ncclGetUserP2pLevel = [](int*) { return ncclInvalidArgument; };
  EXPECT_EQ(ncclInvalidArgument, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, g_ncclMnnvlCheckCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_MnnvlForcedOn_ChecksEvenOnSingleNode) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  SetParams({{"MNNVL_ENABLE", 1}});
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));  // all one node, arch gfx942
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclMnnvlCheckCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_MnnvlForcedOff_SkipsCheckEvenOnMultiNode) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  SetParams({{"MNNVL_ENABLE", 0}});  // the zero-valued arm, tested alone: 0 and "auto" differ only here
  std::vector<PeerSpec> specs(4);
  specs[2].node = 1;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, g_ncclMnnvlCheckCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_MnnvlAutoMultiNode_ChecksAndCountsNodes) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  std::vector<PeerSpec> specs(4);
  specs[2].node = 1;  // one peer off-node -> nNodes becomes 2 at :1477
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclMnnvlCheckCalls);  // the only observable that nNodes>1 was computed
}

TEST_F(InitMicrotest, InitTransportsRank_MnnvlAutoSingleNode_SkipsCheck) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, g_ncclMnnvlCheckCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_MnnvlAutoGfx1250SingleNode_Checks) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0, /*archName=*/"gfx1250");
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclMnnvlCheckCalls);  // single node, but the arch arm at :1504 opens auto scope
}

TEST_F(InitMicrotest, InitTransportsRank_MnnvlAutoP2pLevelZero_SkipsCheckDespiteMultiNode) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  g_ncclGetUserP2pLevel = [](int* level) { *level = 0; return ncclSuccess; };
  std::vector<PeerSpec> specs(4);
  specs[2].node = 1;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, g_ncclMnnvlCheckCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_MnnvlAutoNullArchName_DoesNotDereference) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0, /*archName=*/"");  // comm->archName == NULL; :1504 must short-circuit
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, g_ncclMnnvlCheckCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_MnnvlCheckFails_PropagatesError) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  SetParams({{"MNNVL_ENABLE", 1}});
  g_ncclMnnvlCheckResult = ncclSystemError;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclOsCpuCountCalls);
}

// --- The intra-process block (init.cc:1512-1565) ---

TEST_F(InitMicrotest, InitTransportsRank_SameHostAndPid_ClearsNvlsRegSupport) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  SetParams({{"SINGLE_PROC_MEM_REG_ENABLE", 0}});  // else :1545 forces it straight back to 1
  std::vector<PeerSpec> specs(4);
  auto peer1 = std::make_unique<ncclComm>();  // heap: ncclComm embeds channels[MAXCHANNELS], far too big for the stack
  specs[1].proc = 0;  // shares our process, so the :1533 inner scan finds a colliding pair
  specs[1].comm = peer1.get();
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->nvlsRegSupport);
}

TEST_F(InitMicrotest, InitTransportsRank_AllDistinctProcesses_KeepsNvlsRegSupport) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  SetParams({{"SINGLE_PROC_MEM_REG_ENABLE", 0}});
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, c.get()->nvlsRegSupport);  // positive anchor for the test above
}

TEST_F(InitMicrotest, InitTransportsRank_SingleProcMemRegEnabled_RestoresNvlsRegSupport) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  SetParams({{"SINGLE_PROC_MEM_REG_ENABLE", 1}});
  std::vector<PeerSpec> specs(4);
  auto peer1 = std::make_unique<ncclComm>();
  specs[1].proc = 0;  // the scan clears it at :1536; :1545 then puts it back
  specs[1].comm = peer1.get();
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, c.get()->nvlsRegSupport);
}

TEST_F(InitMicrotest, InitTransportsRank_MnnvlComm_ClearsNvlsRegSupportBeforeSingleProcOverride) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  SetParams({{"SINGLE_PROC_MEM_REG_ENABLE", 1}});  // would set it to 1, but MNNVL wins the else-if
  c.get()->MNNVL = 1;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->nvlsRegSupport);
}

TEST_F(InitMicrotest, InitTransportsRank_IntraProcPeers_LinkIntraNextInReverseRankOrder) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  auto peer1 = std::make_unique<ncclComm>();
  auto peer2 = std::make_unique<ncclComm>();
  auto peer3 = std::make_unique<ncclComm>();
  std::vector<PeerSpec> specs(4);
  specs[1].proc = 0;
  specs[1].comm = peer1.get();
  specs[2].proc = 0;
  specs[2].comm = peer2.get();
  specs[3].proc = 0;
  specs[3].comm = peer3.get();
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->intraRank);
  EXPECT_EQ(4, c.get()->intraRanks);
  EXPECT_EQ(c.get(), c.get()->intraComm0);
  // :1527-1528 pushes each peer onto the head, so the chain comes out in reverse rank order.
  // Asserting the whole chain, not just intraNext != NULL, is what makes a link-order bug visible.
  EXPECT_EQ(peer3.get(), c.get()->intraNext);
  EXPECT_EQ(peer2.get(), peer3->intraNext);
  EXPECT_EQ(peer1.get(), peer2->intraNext);
  EXPECT_EQ(nullptr, peer1->intraNext);
}

// Self is NOT the first same-process rank here, which is the only shape that separates
// `intraProcRank = intraProcRanks` (:1524) from `= i`: with rank 0 leading they are both 0.
TEST_F(InitMicrotest, InitTransportsRank_SelfNotFirstInProcess_IntraRankIsTheLocalIndex) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/2);
  auto peer1 = std::make_unique<ncclComm>();
  auto peer3 = std::make_unique<ncclComm>();
  std::vector<PeerSpec> specs(4);
  // Rank 0 stays in its own process, so ranks 1,2,3 form the group and rank 1 leads it.
  specs[1].proc = 0;
  specs[1].comm = peer1.get();
  specs[3].proc = 0;
  specs[3].comm = peer3.get();
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, c.get()->intraRank);   // local index within the process, not the global rank 2
  EXPECT_EQ(3, c.get()->intraRanks);
  EXPECT_EQ(peer1.get(), c.get()->intraComm0);
  EXPECT_EQ(nullptr, c.get()->intraNext);  // only intraProcRank0 builds the chain, and that is rank 1
}

// The leader test at :1526 is `intraProcRank0 == rank`. Every other case here has either rank 0 leading
// or a non-leader, so the conjunct is indistinguishable from a bare `intraProcRank0 == 0`; here rank 1
// leads its own group, which is the only shape where the two differ.
TEST_F(InitMicrotest, InitTransportsRank_NonZeroRankLeadsItsProcess_StillBuildsTheChain) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/1);
  auto peer2 = std::make_unique<ncclComm>();
  auto peer3 = std::make_unique<ncclComm>();
  std::vector<PeerSpec> specs(4);
  // Rank 0 sits in its own process, so ranks 1,2,3 group up and rank 1 leads them.
  specs[0].proc = -1;
  specs[2].proc = 0;
  specs[2].comm = peer2.get();
  specs[3].proc = 0;
  specs[3].comm = peer3.get();
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->intraRank);
  EXPECT_EQ(3, c.get()->intraRanks);
  EXPECT_EQ(c.get(), c.get()->intraComm0);
  EXPECT_EQ(peer3.get(), c.get()->intraNext);  // chain built, in reverse rank order
  EXPECT_EQ(peer2.get(), peer3->intraNext);
  EXPECT_EQ(nullptr, peer2->intraNext);
}

// nRanks == 1 is the most common non-trivial production shape, and the only rank layout the suite
// otherwise never builds -- every other TransportsRankComm here uses 4 ranks or 0.
TEST_F(InitMicrotest, InitTransportsRank_SingleRank_IsItsOwnIntraProcGroup) {
  TransportsRankComm c(/*nRanks=*/1, /*rank=*/0);
  g_cuMemEnable = [] { return 1; };  // fillInfo stamps our own slot from this, and :1478 reads it back
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(1));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->intraRank);
  EXPECT_EQ(1, c.get()->intraRanks);
  EXPECT_EQ(c.get(), c.get()->intraComm0);
  EXPECT_EQ(nullptr, c.get()->intraNext);  // nobody else to link
  EXPECT_EQ(1, c.get()->cuMemSupport);     // the scan ran over exactly our own slot
}

// The guard at :1549 is `intraProcRank == -1 || intraProcRank0 == -1 || peerInfo[...].comm == NULL`.
// Only the first and third disjuncts are reachable. The second is DEAD: intraProcRank is assigned
// only inside the same `if` body that assigns intraProcRank0, so intraProcRank != -1 implies
// intraProcRanks was incremented at least once, which implies intraProcRank0 != -1. Do not try to
// cover it. The first needs an empty comm -- see the ZeroRanks test below.
TEST_F(InitMicrotest, InitTransportsRank_IntraProcRank0PeerHasNullComm_ReturnsInternalErrorAndWarns) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/1);
  std::vector<PeerSpec> specs(4);
  specs[0].proc = 0;  // rank 0 shares our process but never registered its comm; :1526 cannot fire
  specs[0].comm = nullptr;
  InstallPeerInfoAllGather(c, specs);
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclInternalError, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  // Lead text AND value tail must come from the SAME line. The :1547 TRACE ends in an identical
  // "intraProcRank %d intraProcRanks %d intraProcRank0 %d" and the ncclDebugLog fake ignores level, so
  // two separate searches over the whole buffer let the TRACE satisfy the tail under ENABLE_TRACE.
  const std::string warn = LogLineWith(log, "Failed to determine intra proc ranks rank 1 ");
  ASSERT_FALSE(warn.empty()) << "no WARN line in log:\n" << log;
  EXPECT_NE(std::string::npos, warn.find("intraProcRank 1 intraProcRanks 2 intraProcRank0 0")) << warn;
}

// nRanks == 0 is rejected upstream by argcheck, so this models a defensive guard rather than a
// reachable production state -- but it is memory-safe (:1464 still allocates nranks+1 entries) and
// it is the only way to reach the `intraProcRank == -1` disjunct, the scan loop never running.
TEST_F(InitMicrotest, InitTransportsRank_ZeroRanks_ReturnsInternalErrorFromIntraProcGuard) {
  TransportsRankComm c(/*nRanks=*/0, /*rank=*/0);
  g_bootstrapAllGather = [](void*, void*, int) { return ncclSuccess; };  // nothing to gather
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclInternalError, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  // Same trap as above: one line must carry both halves.
  const std::string warn = LogLineWith(log, "Failed to determine intra proc ranks rank 0 ");
  ASSERT_FALSE(warn.empty()) << "no WARN line in log:\n" << log;
  EXPECT_NE(std::string::npos, warn.find("intraProcRank -1 intraProcRanks 0 intraProcRank0 -1")) << warn;
}

// --- The ladder terminator and the exit: block (init.cc:1569-1576, :2402-2419) ---

TEST_F(InitMicrotest, InitTransportsRank_TopoGetSystemFails_PropagatesAndRunsCleanup) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  g_ncclTopoGetSystem = [](ncclComm*, ncclTopoSystem**, const char*) { return ncclSystemError; };
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));  // not the default error
  EXPECT_EQ(1, g_ncclOsCpuCountCalls);          // fail: fell through to exit:
  EXPECT_EQ(0u, g_ncclOsSetAffinityMasks.size());  // cpu count 0, so :2404 stayed unreached
}

TEST_F(InitMicrotest, InitTransportsRank_NoTopoDumpFile_PassesNullPathToTopoGetSystem) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  std::vector<std::string> paths;
  // The seam captures a reference to `paths`, a local. Drop it when this scope ends rather than
  // relying on nothing reaching topo detection between here and TearDown's ResetInitFakes().
  ScopedTopoGetSystem restore_topo_seam;
  g_ncclTopoGetSystem = [&paths](ncclComm*, ncclTopoSystem**, const char* f) {
    paths.push_back(f ? f : "<null>");
    return ncclSystemError;
  };
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(std::vector<std::string>({"<null>"}), paths);  // :1572 false, so only :1576 runs
}

TEST_F(InitMicrotest, InitTransportsRank_TopoDumpFileSet_PassesThatPathToTopoGetSystem) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  SetMicroEnv("NCCL_TOPO_DUMP_FILE", "/tmp/rccl-topo-microtest.xml");
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  std::vector<std::string> paths;
  // The seam captures a reference to `paths`, a local. Drop it when this scope ends rather than
  // relying on nothing reaching topo detection between here and TearDown's ResetInitFakes().
  ScopedTopoGetSystem restore_topo_seam;
  g_ncclTopoGetSystem = [&paths](ncclComm*, ncclTopoSystem**, const char* f) {
    paths.push_back(f ? f : "<null>");
    return ncclSystemError;
  };
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
  // Recording the argument is the only way to tell the :1573 call site from the :1576 one.
  EXPECT_EQ(std::vector<std::string>({"/tmp/rccl-topo-microtest.xml"}), paths);
}

TEST_F(InitMicrotest, InitTransportsRank_CpuAffinitySet_RestoresThatAffinityAtExit) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  CPU_ZERO(&c.get()->cpuAffinity);
  CPU_SET(5, &c.get()->cpuAffinity);
  g_ncclOsCpuCountValue = 1;  // non-zero, so exit::2404 restores the mask
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  // Only exit::2404 runs here -- :1607-1610 are past the rung-1 terminator.
  ASSERT_EQ(1u, g_ncclOsSetAffinityMasks.size());
  // Assert the MASK, not just the call: forwarding any other affinity would otherwise pass.
  EXPECT_TRUE(CPU_ISSET(5, &g_ncclOsSetAffinityMasks[0]));
  EXPECT_EQ(1, CPU_COUNT(&g_ncclOsSetAffinityMasks[0]));
}

// ===========================================================================
// initTransportsRank rung 2: topology detection, CPU affinity, CollNet and the
// host-index computation (src :1576-1648). Same ladder -- ncclTopoGetSystem now
// succeeds and hands back a test-owned ncclTopoSystem, and ncclTopoCompute
// (:1648) takes over as the terminator with its failure default.
// ===========================================================================

// --- Topology detection (init.cc:1576-1603) ---

TEST_F(InitMicrotest, InitTransportsRank_TopoDetected_StampsTopoDefaults) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = c.installTopo();
  g_tuningIndexValue = 7;
  // installTopo() value-initialises the system, so the four "reset to false/0" fields below would pass
  // whether or not :1584-1589 ran. Poison them first, exactly as the graphs[] test poisons its slots.
  topo->pivotA2AEnabled = true;
  topo->pivotA2ANumBiRings = 7;
  topo->ll128Enabled = true;
  topo->treeDefined = true;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));  // stops at :1648
  EXPECT_EQ(topo, c.get()->topo);
  EXPECT_EQ(4, topo->nRanks);
  EXPECT_EQ(7, topo->tuning);
  EXPECT_EQ(-2, topo->netGdrLevel);
  EXPECT_FALSE(topo->pivotA2AEnabled);
  EXPECT_EQ(0, topo->pivotA2ANumBiRings);
  EXPECT_FALSE(topo->ll128Enabled);
  EXPECT_FALSE(topo->treeDefined);
}

TEST_F(InitMicrotest, InitTransportsRank_TuningIndex_IsLookedUpByCommArchName) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0, /*archName=*/"gfx90a");
  ncclTopoSystem* topo = c.installTopo();
  g_tuningIndexValue = 3;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(3, topo->tuning);
  EXPECT_EQ("gfx90a", g_tuningIndexLastArch);  // pins that :1577 forwards archName, not a constant
}

TEST_F(InitMicrotest, InitTransportsRank_ComputePathsFailsBeforeTrim_StopsAtFirstCall) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclTopoComputePathsFailAt = 0;  // the :1591 call
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoComputePathsCalls);  // never reached the post-trim recompute
}

TEST_F(InitMicrotest, InitTransportsRank_ComputePathsFailsAfterTrim_RunsBothCalls) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclTopoComputePathsFailAt = 1;  // the :1596 recompute; only a call index separates it from :1591
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclTopoComputePathsCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_TrimSystemFails_PropagatesBetweenThePathsCalls) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclTopoTrimSystemResult = ncclInvalidArgument;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclInvalidArgument, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoComputePathsCalls);  // trim sits between :1591 and :1596
}

TEST_F(InitMicrotest, InitTransportsRank_TopoSearchInitFails_Propagates) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclTopoSearchInitResult = ncclInvalidUsage;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclInvalidUsage, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclTopoComputePathsCalls);  // both path computations already ran
}

TEST_F(InitMicrotest, InitTransportsRank_TopoComputeCommCpuFails_Propagates) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclTopoComputeCommCPUResult = ncclUnhandledCudaError;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclUnhandledCudaError, initTransportsRank(c.get(), nullptr, c.timers()));
}

TEST_F(InitMicrotest, InitTransportsRank_TopoPrintFails_Propagates) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclTopoPrintResult = ncclInvalidArgument;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclInvalidArgument, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(-1, g_ncclTopoGetCpuAffinityLastRank);  // :1607 is past the failure
}

// --- CPU affinity (init.cc:1607-1611) ---

TEST_F(InitMicrotest, InitTransportsRank_TopoGetCpuAffinityFails_Propagates) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclTopoGetCpuAffinity = [](ncclTopoSystem*, int, ncclAffinity*) { return ncclSystemError; };
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
}

TEST_F(InitMicrotest, InitTransportsRank_CpuAffinityLookedUpForThisRank) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/2);
  c.installTopo();
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclTopoGetCpuAffinityLastRank);  // :1607 forwards comm->rank, not a constant
}

TEST_F(InitMicrotest, InitTransportsRank_EmptyCpuAffinity_SkipsSaveAndApply) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));  // cpu count 0 by default
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  // Both cpu-count sites ran and both saw an empty mask, which is what "skips save and apply" means;
  // asserting only the empty setAffinity vector would match its .clear() reset value.
  ASSERT_EQ(2u, g_ncclOsCpuCountMasks.size());  // :1608 and exit::2403
  EXPECT_EQ(0, CPU_COUNT(&g_ncclOsCpuCountMasks[0]));
  EXPECT_EQ(0, CPU_COUNT(&g_ncclOsCpuCountMasks[1]));
  EXPECT_EQ(0u, g_ncclOsSetAffinityMasks.size());  // so neither :1610 nor exit::2404 ran
}

TEST_F(InitMicrotest, InitTransportsRank_NonEmptyCpuAffinity_AppliesAtBothSites) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclTopoGetCpuAffinity = [](ncclTopoSystem*, int, ncclAffinity* a) {
    CPU_ZERO(a);
    CPU_SET(6, a);
    return ncclSuccess;
  };
  g_ncclOsCpuCountValue = 1;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  ASSERT_EQ(2u, g_ncclOsSetAffinityMasks.size());  // :1610 on the way in, exit::2404 on the way out
  EXPECT_TRUE(CPU_ISSET(6, &g_ncclOsSetAffinityMasks[0]));
  EXPECT_TRUE(CPU_ISSET(6, &g_ncclOsSetAffinityMasks[1]));
  EXPECT_TRUE(CPU_ISSET(6, &c.get()->cpuAffinity));  // :1607 wrote through to the comm
  // ncclOsCpuCount is asked about the SAME mask at both its call sites; without this, handing either
  // :1608 or exit::2403 the zeroed affinitySave instead of comm->cpuAffinity goes unnoticed.
  ASSERT_EQ(2u, g_ncclOsCpuCountMasks.size());
  EXPECT_TRUE(CPU_ISSET(6, &g_ncclOsCpuCountMasks[0]));
  EXPECT_TRUE(CPU_ISSET(6, &g_ncclOsCpuCountMasks[1]));
}

TEST_F(InitMicrotest, InitTransportsRank_OsGetAffinityFails_Propagates) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclOsCpuCountValue = 1;
  g_ncclOsGetAffinity = [](ncclAffinity*) { return ncclSystemError; };
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
}

TEST_F(InitMicrotest, InitTransportsRank_OsSetAffinityFails_Propagates) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclOsCpuCountValue = 1;
  g_ncclOsSetAffinityResult = ncclInvalidUsage;  // :1610 is NCCLCHECKGOTO'd, unlike exit::2404
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclInvalidUsage, initTransportsRank(c.get(), nullptr, c.timers()));
}

// affinitySave (:1395) is written at :1609 and never read: exit::2404 re-applies comm->cpuAffinity,
// not the saved mask, so the caller's original affinity is deliberately NOT restored. Pinned here so a
// future "restore affinitySave" change has to update a test rather than pass silently.
TEST_F(InitMicrotest, InitTransportsRank_AffinitySaveIsCapturedButNeverRestored) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclOsCpuCountValue = 1;
  g_ncclTopoGetCpuAffinity = [](ncclTopoSystem*, int, ncclAffinity* a) {
    CPU_ZERO(a);
    CPU_SET(6, a);  // the GPU-local mask
    return ncclSuccess;
  };
  g_ncclOsGetAffinity = [](ncclAffinity* a) {
    CPU_ZERO(a);
    CPU_SET(9, a);  // the caller's original mask
    return ncclSuccess;
  };
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  // BOTH call sites must be checked: exit::2404 always passes comm->cpuAffinity, so asserting only
  // the final mask cannot see :1610 handing over affinitySave instead.
  ASSERT_EQ(2u, g_ncclOsSetAffinityMasks.size());
  for (const ncclAffinity& m : g_ncclOsSetAffinityMasks) {
    EXPECT_TRUE(CPU_ISSET(6, &m));   // the GPU-local mask, at :1610 and at exit::2404...
    EXPECT_FALSE(CPU_ISSET(9, &m));  // ...and the saved mask is never re-applied anywhere
  }
}

// --- CollNet, host index and the ring graph (init.cc:1613-1648) ---

TEST_F(InitMicrotest, InitTransportsRank_NoCollNetPlugin_ClearsCollnetEnable) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  c.get()->config.collnetEnable = 1;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->config.collnetEnable);
}

TEST_F(InitMicrotest, InitTransportsRank_CollNetPluginPresent_KeepsCollnetEnable) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  ncclCollNet_t collNet{};
  c.get()->ncclCollNet = &collNet;
  c.get()->config.collnetEnable = 1;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, c.get()->config.collnetEnable);  // :1614 left it alone, unlike the test above
  EXPECT_EQ(1, g_ncclNvlsInitCalls);            // and execution really did carry on past :1614
}

TEST_F(InitMicrotest, InitTransportsRank_NvlsInitFails_PropagatesAndRunsCleanup) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclNvlsInitResult = ncclSystemError;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclNvlsInitCalls);
  // :1608 already called ncclOsCpuCount once; exit: restores affinity and makes it two.
  EXPECT_EQ(2, g_ncclOsCpuCountCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_ComputesHostCountAndHostIndex) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/3);
  ncclTopoSystem* topo = c.installTopo();
  std::vector<PeerSpec> specs(4);
  specs[0].node = 1;  // hosts, in rank order: B B C A -- self (rank 3) is on host A, seen last,
  specs[1].node = 1;  // so nHosts and hostIdx take different values and neither is 0
  specs[2].node = 2;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(3, topo->nHosts);
  EXPECT_EQ(2, topo->hostIdx);
}

TEST_F(InitMicrotest, InitTransportsRank_SingleHost_HostIndexIsZero) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = c.installTopo();
  topo->hostIdx = 9;  // 0 is the zero-init value, so poison it to make the assertion below live
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, topo->nHosts);
  EXPECT_EQ(0, topo->hostIdx);
}

// :1633 attributes hostIdx by comparing HOST HASHES, not rank indices. Every other layout here has
// self leading its own host group, where the two are indistinguishable; here self is rank 3 on a host
// first seen at rank 2, so a rank-matching mutant yields 0 instead of 1.
TEST_F(InitMicrotest, InitTransportsRank_SelfNotFirstOnItsHost_HostIndexFollowsTheHostHash) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/3);
  ncclTopoSystem* topo = c.installTopo();
  std::vector<PeerSpec> specs(4);
  specs[0].node = 1;  // layout B B A A: ranks 0,1 on host B, ranks 2,3 (incl. self) on host A
  specs[1].node = 1;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, topo->nHosts);
  EXPECT_EQ(1, topo->hostIdx);  // host A is the second distinct host encountered
}

// Interleaved hosts: the :1626 de-dup scan must look at every earlier rank, not just the adjacent one.
TEST_F(InitMicrotest, InitTransportsRank_InterleavedHosts_DeDupScanCoversAllEarlierRanks) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = c.installTopo();
  std::vector<PeerSpec> specs(4);
  specs[1].node = 1;  // layout A B A B -- an adjacent-only scan would count 4 hosts, not 2
  specs[3].node = 1;
  InstallPeerInfoAllGather(c, specs);
  topo->hostIdx = 9;  // self leads host A, so the written value is 0 -- poison to tell it from zero-init
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, topo->nHosts);
  EXPECT_EQ(0, topo->hostIdx);
}

TEST_F(InitMicrotest, InitTransportsRank_UniformRanksPerHost_KeepsPresetTopoMatching) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = c.installTopo();
  std::vector<PeerSpec> specs(4);
  specs[2].node = 1;  // 2 hosts x 2 ranks
  specs[3].node = 1;
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, topo->nHosts);  // live: skipPresetTopoMatching false is also the zero-init value
  EXPECT_FALSE(topo->skipPresetTopoMatching);
}

TEST_F(InitMicrotest, InitTransportsRank_NonUniformRanksPerHost_SkipsPresetTopoMatching) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = c.installTopo();
  std::vector<PeerSpec> specs(4);
  specs[3].node = 1;  // 3 ranks on one host, 1 on the other
  InstallPeerInfoAllGather(c, specs);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_TRUE(topo->skipPresetTopoMatching);
}

TEST_F(InitMicrotest, InitTransportsRank_TopoComputeFails_PropagatesAndRunsCleanup) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclOsCpuCountValue = 1;
  g_ncclTopoCompute = [](ncclTopoSystem*, ncclTopoGraph*) { return ncclInvalidArgument; };
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclInvalidArgument, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoComputeCalls);
  EXPECT_EQ(2, g_ncclOsCpuCountCalls);  // :1608 and exit::2403 -- unlike the :1618 bypass above
}

// --- The graphs[] alias table (init.cc:1401) ---
// `graphs[]` is indexed by ALGORITHM (7) but there are only 5 graphs, because two algorithms reuse
// another's: NVLS_TREE shares the NVLS graph and PAT shares the TREE graph. So graphs[5] == graphs[4]
// and graphs[6] == graphs[0] are the same objects, and a write through the alias silently edits the
// real graph. Upstream NCCL owns this (2.22.3-1 added the nvls duplicate, 2.23.4-1 the tree one);
// RCCL only reflowed the line, so the guard below is a canary, not a fix.

// Guards HEADER RENUMBERING only: NCCL_ALGO_* are #defines, so if plugin/nccl_tuner.h renumbers one,
// :1401 keeps compiling while mapping the wrong graph to the wrong algorithm, and these fail the build.
// It does NOT catch a positional REORDER of the initializers at :1401 -- verified by swapping two of
// them, which no test in this suite detects, because the local graphs[] is first read at :1875, past
// both terminators. Nothing here can observe that array; only its aliasing side effects (test below).
TEST_F(InitMicrotest, AlgorithmEnum_NumberingStillMatchesTheAliasTablePositions) {
  static_assert(NCCL_NUM_ALGORITHMS == 7, ":1401 lists exactly 7 initializers");
  static_assert(NCCL_ALGO_TREE == 0, "graphs[0] is treeGraph");
  static_assert(NCCL_ALGO_RING == 1, "graphs[1] is ringGraph");
  static_assert(NCCL_ALGO_COLLNET_DIRECT == 2, "graphs[2] is collNetDirectGraph");
  static_assert(NCCL_ALGO_COLLNET_CHAIN == 3, "graphs[3] is collNetChainGraph");
  static_assert(NCCL_ALGO_NVLS == 4, "graphs[4] is nvlsGraph");
  static_assert(NCCL_ALGO_NVLS_TREE == 5, "graphs[5] ALIASES graphs[4]");
  static_assert(NCCL_ALGO_PAT == 6, "graphs[6] ALIASES graphs[0]");
  SUCCEED() << "alias table assumptions hold; see init.cc:1401";
}

// Poisons every graph slot, runs to the :1648 terminator, and asserts that ONLY the ring graph was
// written. Watching the aliased-TO slots is the point: a stray write through the local graphs[5]
// lands on NVLS (slot 4) and through graphs[6] on TREE (slot 0), leaving slots 5 and 6 pristine --
// so a test that only poisoned the two unused slots would miss exactly the corruption it was for.
TEST_F(InitMicrotest, InitTransportsRank_ThroughRingCompute_WritesOnlyTheRingGraph) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  const std::vector<unsigned char> poison(sizeof(ncclTopoGraph), 0xA5);
  for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
    std::memcpy(&c.get()->graphs[a], poison.data(), poison.size());
  }
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  // Ring IS seeded at :1643-1647 -- without this the test would pass on a run that did nothing.
  EXPECT_NE(0, std::memcmp(&c.get()->graphs[NCCL_ALGO_RING], poison.data(), poison.size()));
  for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
    if (a == NCCL_ALGO_RING) continue;
    EXPECT_EQ(0, std::memcmp(&c.get()->graphs[a], poison.data(), poison.size()))
        << "graphs[" << a << "] was written before :1648; if a is 0 or 4 this may be a write through "
        << "the :1401 alias for PAT or NVLS_TREE";
  }
}

TEST_F(InitMicrotest, InitTransportsRank_RingGraphSeededBeforeTopoCompute) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  const ncclTopoGraph& ring = c.get()->graphs[NCCL_ALGO_RING];
  EXPECT_EQ(0, ring.id);
  EXPECT_EQ(NCCL_TOPO_PATTERN_RING, ring.pattern);
  EXPECT_EQ(1, ring.minChannels);
  EXPECT_EQ(MAXCHANNELS / 2, ring.maxChannels);
  // And that :1648 was handed THAT graph -- the seeded fields above are written by :1643-1647
  // regardless of which pointer the compute call then receives.
  ASSERT_EQ(1u, g_ncclTopoComputeGraphs.size());
  EXPECT_EQ(&c.get()->graphs[NCCL_ALGO_RING], g_ncclTopoComputeGraphs[0]);
}

// ===========================================================================
// initTransportsRank rung 3: the ring/tree/CollNet/NVLS graph block, the graph
// dump and the P2P peer cap (src :1649-1774). ncclTopoCompute now succeeds and
// stamps nChannels, and ncclTopoComputeP2pChannelsPerPeer (:1774) takes over as
// terminator -- with ncclTimeout, a DIFFERENT sentinel from the earlier rungs, so
// a test that forgot to arm the compute seam cannot satisfy a rung-3 oracle.
// ===========================================================================
namespace {
// Walks the ladder through the whole graph block. Stamping nChannels matters: :1671-1672 read
// ringGraph->nChannels back to size the tree graph, so a seam that only returned success would
// leave every downstream channel count at zero and hide that dependency.
void InstallTopoComputeSuccess(int nChannels) {
  g_ncclTopoCompute = [nChannels](ncclTopoSystem*, ncclTopoGraph* g) {
    g->nChannels = nChannels;
    return ncclSuccess;
  };
}
}  // namespace

TEST_F(InitMicrotest, InitTransportsRank_TreeGraphSeededFromRingChannelCount) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));  // reached :1774
  const ncclTopoGraph& tree = c.get()->graphs[NCCL_ALGO_TREE];
  EXPECT_EQ(1, tree.id);
  EXPECT_EQ(NCCL_TOPO_PATTERN_BALANCED_TREE, tree.pattern);
  EXPECT_EQ(5, tree.minChannels);  // both taken from ringGraph->nChannels, not from a constant
  EXPECT_EQ(5, tree.maxChannels);
}

TEST_F(InitMicrotest, InitTransportsRank_CollNetGraphsSeededWithDistinctIdsAndPatterns) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  const ncclTopoGraph& chain = c.get()->graphs[NCCL_ALGO_COLLNET_CHAIN];
  EXPECT_EQ(2, chain.id);
  EXPECT_EQ(NCCL_TOPO_PATTERN_TREE, chain.pattern);
  EXPECT_EQ(1, chain.collNet);
  EXPECT_EQ(5, chain.minChannels);  // ring-sized, unlike direct below
  EXPECT_EQ(5, chain.maxChannels);
  const ncclTopoGraph& direct = c.get()->graphs[NCCL_ALGO_COLLNET_DIRECT];
  EXPECT_EQ(4, direct.id);  // 4, not 3 -- nvls takes 3
  EXPECT_EQ(NCCL_TOPO_PATTERN_COLLNET_DIRECT, direct.pattern);
  EXPECT_EQ(1, direct.collNet);
  EXPECT_EQ(1, direct.minChannels);
  EXPECT_EQ(MAXCHANNELS, direct.maxChannels);
}

TEST_F(InitMicrotest, InitTransportsRank_NvlsGraphSeededWithFullChannelRange) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  const ncclTopoGraph& nvls = c.get()->graphs[NCCL_ALGO_NVLS];
  EXPECT_EQ(3, nvls.id);
  EXPECT_EQ(NCCL_TOPO_PATTERN_NVLS, nvls.pattern);
  EXPECT_EQ(1, nvls.minChannels);
  EXPECT_EQ(MAXCHANNELS, nvls.maxChannels);
}

// The compute ORDER is the oracle these share: the seam records every graph pointer it was handed,
// so a swapped or dropped compute is visible in a way a per-graph field check is not.
TEST_F(InitMicrotest, InitTransportsRank_CollNetAndNvlsOff_ComputesOnlyRingAndTree) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  ncclComm* comm = c.get();
  EXPECT_EQ(std::vector<ncclTopoGraph*>({&comm->graphs[NCCL_ALGO_RING], &comm->graphs[NCCL_ALGO_TREE]}),
            g_ncclTopoComputeGraphs);
}

TEST_F(InitMicrotest, InitTransportsRank_CollNetEnabled_ComputesChainThenDirect) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  ncclCollNet_t collNet{};
  c.get()->ncclCollNet = &collNet;  // keeps collnetEnable alive past :1614
  c.get()->config.collnetEnable = 1;
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  ncclComm* comm = c.get();
  EXPECT_EQ(std::vector<ncclTopoGraph*>({&comm->graphs[NCCL_ALGO_RING], &comm->graphs[NCCL_ALGO_TREE],
                                         &comm->graphs[NCCL_ALGO_COLLNET_CHAIN],
                                         &comm->graphs[NCCL_ALGO_COLLNET_DIRECT]}),
            g_ncclTopoComputeGraphs);  // chain before direct, the reverse of the :1763 dump order
  // The collnet-enabled arm is the only place :1691/:1693 run, and the suite's other pairing oracle
  // has collnet disabled -- so without this a print handed the wrong graph here is unobservable.
  EXPECT_EQ(g_ncclTopoComputeGraphs, g_ncclTopoPrintGraphGraphs);
}

TEST_F(InitMicrotest, InitTransportsRank_NvlsSupported_ComputesNvlsGraphLast) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  c.get()->nvlsSupport = 1;
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  ncclComm* comm = c.get();
  EXPECT_EQ(std::vector<ncclTopoGraph*>({&comm->graphs[NCCL_ALGO_RING], &comm->graphs[NCCL_ALGO_TREE],
                                         &comm->graphs[NCCL_ALGO_NVLS]}),
            g_ncclTopoComputeGraphs);
}

// Each compute is immediately followed by a print of the SAME graph; recording both is what makes a
// mismatched pair -- printing the tree graph after computing the ring one -- visible.
TEST_F(InitMicrotest, InitTransportsRank_EachComputedGraphIsPrintedInTheSameOrder) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  c.get()->nvlsSupport = 1;
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(g_ncclTopoComputeGraphs, g_ncclTopoPrintGraphGraphs);
  EXPECT_EQ(3u, g_ncclTopoPrintGraphGraphs.size());  // and not vacuously empty
}

TEST_F(InitMicrotest, InitTransportsRank_TreeGraphComputeFails_PropagatesAfterRingSucceeded) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclTopoCompute = [](ncclTopoSystem*, ncclTopoGraph*) {
    return g_ncclTopoComputeCalls == 2 ? ncclInvalidUsage : ncclSuccess;  // fail the :1673 tree compute
  };
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclInvalidUsage, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclTopoComputeCalls);
  EXPECT_EQ(1u, g_ncclTopoPrintGraphGraphs.size());  // only the ring print ran
}

TEST_F(InitMicrotest, InitTransportsRank_PrintGraphFails_PropagatesBeforeTheTreeCompute) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  InstallTopoComputeSuccess(/*nChannels=*/5);
  g_ncclTopoPrintGraphResult = ncclInvalidArgument;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclInvalidArgument, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoComputeCalls);  // :1649 stopped it before :1673
}

// gfx1151 overrides whatever ncclTopoCompute chose, clamped into the ring graph's own channel range.
TEST_F(InitMicrotest, InitTransportsRank_Gfx1151_OverridesRingChannelsWithParam) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = c.installTopo();
  std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "gfx1151");
  SetParams({{"RCCL_INIT_CHANNELS", 3}});  // RCCL_PARAM prefixes; the bare name would silently miss
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(3, c.get()->graphs[NCCL_ALGO_RING].nChannels);  // 3, not the 5 the compute stamped
  // The override has to land BEFORE :1671-1672 size the tree from ringGraph->nChannels; without this
  // the whole block could move below the tree setup and nothing would notice.
  EXPECT_EQ(3, c.get()->graphs[NCCL_ALGO_TREE].minChannels);
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx1151_UnsetParamFallsBackToSixChannels) {
  for (const char* gcn : {"gfx1151", "gfx1170", "gfx1171"}) {
    TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
    ncclTopoSystem* topo = c.installTopo();
    std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "%s", gcn);
    InstallTopoComputeSuccess(/*nChannels=*/5);  // INIT_CHANNELS defaults to -1, so the literal 6 wins
    InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
    EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers())) << gcn;
    EXPECT_EQ(6, c.get()->graphs[NCCL_ALGO_RING].nChannels) << gcn;
  }
}

// Zero is the boundary the `> 0` test exists for: it means "not set", so the literal 6 still wins.
// A `>= 0` reading would take the 0 through the clamp at :1664 and land on minChannels, i.e. 1.
TEST_F(InitMicrotest, InitTransportsRank_Gfx1151_ZeroInitChannelsIsTreatedAsUnset) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = c.installTopo();
  std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "gfx1151");
  SetParams({{"RCCL_INIT_CHANNELS", 0}});
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(6, c.get()->graphs[NCCL_ALGO_RING].nChannels);
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx110xP2pDisabledUses56RingChannels) {
  TransportsRankComm c(/*nRanks=*/8, /*rank=*/0);
  ncclTopoSystem* topo = c.installTopo();
  std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "gfx1100");
  SetParams({{"P2P_DISABLE", 1}});
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(8));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  const ncclTopoGraph& ring = c.get()->graphs[NCCL_ALGO_RING];
  EXPECT_EQ(56, ring.nChannels);
  EXPECT_EQ(56, ring.maxChannels);
  EXPECT_EQ(56, c.get()->graphs[NCCL_ALGO_TREE].minChannels);
}

// IPC export: only when no pair of processes can use P2P does gfx110x size its rings as for NCCL_P2P_DISABLE.
TEST_F(InitMicrotest, InitTransportsRank_Gfx110xIpcExportDecidesTheRingChannels) {
  struct Case {
    const char* name;
    std::vector<int> noExportRanks;
    bool some, all;
    int nChannels;
  };
  for (const Case& k : {Case{"every rank exports", {}, false, false, 5},
                        Case{"no peer exports", {1, 2, 3, 4, 5, 6, 7}, true, true, 56},
                        Case{"one peer cannot export", {3}, true, false, 5}}) {
    TransportsRankComm c(/*nRanks=*/8, /*rank=*/0);
    ncclTopoSystem* topo = c.installTopo();
    std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "gfx1100");
    InstallTopoComputeSuccess(/*nChannels=*/5);
    std::vector<PeerSpec> specs(8);
    for (int r : k.noExportRanks) specs[r].ipcExport = 0;
    InstallPeerInfoAllGather(c, specs);
    EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers())) << k.name;
    EXPECT_EQ(k.some, c.get()->p2pBlocked) << k.name;
    EXPECT_EQ(k.all, c.get()->p2pAllBlocked) << k.name;
    EXPECT_EQ(k.nChannels, c.get()->graphs[NCCL_ALGO_RING].nChannels) << k.name;
  }
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx120xP2pDisabledHonorsExplicitChannelCount) {
  TransportsRankComm c(/*nRanks=*/8, /*rank=*/0);
  ncclTopoSystem* topo = c.installTopo();
  std::snprintf(topo->nodes[GPU].nodes[0].gpu.gcn, sizeof(topo->nodes[GPU].nodes[0].gpu.gcn), "gfx1201");
  SetParams({{"P2P_DISABLE", 1}, {"RCCL_INIT_CHANNELS", 12}});
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(8));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  const ncclTopoGraph& ring = c.get()->graphs[NCCL_ALGO_RING];
  EXPECT_EQ(12, ring.nChannels);
  EXPECT_EQ(12, ring.maxChannels);
  EXPECT_EQ(12, c.get()->graphs[NCCL_ALGO_TREE].minChannels);
}

TEST_F(InitMicrotest, InitTransportsRank_NonGfx1151_KeepsTheComputedRingChannelCount) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();  // gcn stays empty, so IsArchMatch is false
  SetParams({{"RCCL_INIT_CHANNELS", 3}});  // RCCL_PARAM prefixes; the bare name would silently miss
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(5, c.get()->graphs[NCCL_ALGO_RING].nChannels);  // param ignored off gfx1151
}

// :1763 builds its own array, ordered direct BEFORE chain -- the reverse of the compute order above.
TEST_F(InitMicrotest, InitTransportsRank_DumpFileRankMatches_DumpsFiveGraphsDirectBeforeChain) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);  // GRAPH_DUMP_FILE_RANK defaults to 0
  c.installTopo();
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoDumpGraphsCalls);
  EXPECT_EQ(5, g_ncclTopoDumpGraphsNgraphs);  // the hardcoded count at :1764, not the clamped vector
  ncclComm* comm = c.get();
  EXPECT_EQ(std::vector<ncclTopoGraph*>({&comm->graphs[NCCL_ALGO_RING], &comm->graphs[NCCL_ALGO_TREE],
                                         &comm->graphs[NCCL_ALGO_COLLNET_DIRECT],
                                         &comm->graphs[NCCL_ALGO_COLLNET_CHAIN],
                                         &comm->graphs[NCCL_ALGO_NVLS]}),
            g_ncclTopoDumpGraphsArray);
}

TEST_F(InitMicrotest, InitTransportsRank_DumpFileRankDiffers_SkipsTheDump) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/1);  // rank 1 != GRAPH_DUMP_FILE_RANK 0
  c.installTopo();
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, g_ncclTopoDumpGraphsCalls);
  EXPECT_EQ(-1, g_ncclTopoDumpGraphsNgraphs);  // nor was it handed a count
  // The array recorder is .assign()-replaced rather than appended, so this only holds if TearDown
  // genuinely clears it -- which is what makes that reset line load-bearing rather than decorative.
  EXPECT_TRUE(g_ncclTopoDumpGraphsArray.empty());
}

TEST_F(InitMicrotest, InitTransportsRank_DumpGraphsFails_Propagates) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  InstallTopoComputeSuccess(/*nChannels=*/5);
  g_ncclTopoDumpGraphsResult = ncclSystemError;
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
}

// The rung-3 terminator's own error path. Every other rung-3 test rides its ncclTimeout default, so
// without this nothing writes that knob -- and :1774 propagating whatever the seam returns, rather
// than a fixed code, would go unnoticed. Also what makes the knob's TearDown reset load-bearing.
TEST_F(InitMicrotest, InitTransportsRank_P2pChannelsPerPeerFails_PropagatesThatCode) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  InstallTopoComputeSuccess(/*nChannels=*/5);
  g_ncclTopoComputeP2pChannelsPerPeerResult = ncclInvalidUsage;  // not the ncclTimeout sentinel
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclInvalidUsage, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoDumpGraphsCalls);  // and it really did get as far as :1774
}

TEST_F(InitMicrotest, InitTransportsRank_MaxP2pPeersAboveRankCount_IsCappedToNRanks) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  c.get()->config.maxP2pPeers = 64;
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(4, c.get()->config.maxP2pPeers);
}

TEST_F(InitMicrotest, InitTransportsRank_MaxP2pPeersBelowRankCount_IsLeftAlone) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  c.get()->config.maxP2pPeers = 2;
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, c.get()->config.maxP2pPeers);  // positive anchor for the cap above
}

TEST_F(InitMicrotest, InitTransportsRank_P2pChannelsPerPeerFails_PropagatesAndRunsCleanup) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();
  g_ncclOsCpuCountValue = 1;
  InstallTopoComputeSuccess(/*nChannels=*/5);
  InstallPeerInfoAllGather(c, std::vector<PeerSpec>(4));
  EXPECT_EQ(ncclTimeout, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclOsCpuCountCalls);  // :1608 and exit::2403 -- fail: fell through to exit:
}

// setCommAbortFlags writes four INDEPENDENT uint32_t* on comm; distinct non-zero sentinels make a
// dropped or mis-targeted store visible instead of coinciding with the value being stored.
namespace {
class AbortFlagsComm {
 public:
  static constexpr uint32_t kParentSentinel = 0xA1A1A1A1u;
  static constexpr uint32_t kParentDevSentinel = 0xB2B2B2B2u;
  static constexpr uint32_t kChildSentinel = 0xC3C3C3C3u;
  static constexpr uint32_t kChildDevSentinel = 0xD4D4D4D4u;

  AbortFlagsComm() : comm_(new ncclComm{}) {
    comm_->abortFlag = &slots_[0];
    comm_->abortFlagDev = &slots_[1];
    comm_->childAbortFlag = &slots_[2];
    comm_->childAbortFlagDev = &slots_[3];
  }
  ncclComm* get() { return comm_.get(); }
  void detachChild() {
    comm_->childAbortFlag = nullptr;
    comm_->childAbortFlagDev = nullptr;
  }
  uint32_t parent() const { return slots_[0]; }
  uint32_t parentDev() const { return slots_[1]; }
  uint32_t child() const { return slots_[2]; }
  uint32_t childDev() const { return slots_[3]; }

 private:
  uint32_t slots_[4] = {kParentSentinel, kParentDevSentinel, kChildSentinel, kChildDevSentinel};
  std::unique_ptr<ncclComm> comm_;
};

// Host-hierarchical children of parent with their own done events. Records the child's abort flag at each sync of a
// child's doneEvent.
struct HostHierSyncedChildren {
  explicit HostHierSyncedChildren(ncclComm* parent)
      : children(g_hostHierChildren,
                 [this, parent](const ncclComm* comm, ncclComm_t* out) {
                   if (comm != parent) return 0;
                   out[0] = intra.get();
                   out[1] = inter.get();
                   return 2;
                 }),
        sync(g_hipEventSynchronize, [this](hipEvent_t event) {
          if (event == intra.get()->doneEvent) flagAtSync.push_back(intra.parent());
          if (event == inter.get()->doneEvent) flagAtSync.push_back(inter.parent());
          return event == inter.get()->doneEvent ? interSyncResult : hipSuccess;
        }) {
    intra.get()->doneEvent = reinterpret_cast<hipEvent_t>(0x1001);
    inter.get()->doneEvent = reinterpret_cast<hipEvent_t>(0x1002);
  }
  AbortFlagsComm intra, inter;
  std::vector<uint32_t> flagAtSync;
  hipError_t interSyncResult = hipSuccess;
  ScopedHook<int(const ncclComm*, ncclComm_t*)> children;
  ScopedHook<hipError_t(hipEvent_t)> sync;
};
}  // namespace

// Arm: childAbortFlag != nullptr TRUE -- all four flags written. The distinctness check is load-bearing:
// without it four equal reads could come from one slot being aliased four times.
TEST_F(InitMicrotest, SetCommAbortFlags_ChildAttached_WritesAllFourFlags) {
  AbortFlagsComm c;
  ASSERT_NE(c.get()->abortFlag, c.get()->abortFlagDev);
  ASSERT_NE(c.get()->abortFlag, c.get()->childAbortFlag);
  ASSERT_NE(c.get()->abortFlag, c.get()->childAbortFlagDev);
  ASSERT_NE(c.get()->abortFlagDev, c.get()->childAbortFlag);
  ASSERT_NE(c.get()->abortFlagDev, c.get()->childAbortFlagDev);
  ASSERT_NE(c.get()->childAbortFlag, c.get()->childAbortFlagDev);

  EXPECT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  EXPECT_EQ(1u, c.parent());
  EXPECT_EQ(1u, c.parentDev());
  EXPECT_EQ(1u, c.child());
  EXPECT_EQ(1u, c.childDev());
}

// Arm: childAbortFlag == nullptr FALSE -- the child pair must stay untouched while the parent pair is
// still written; the parent assertions are the positive anchor for the two "unchanged" checks.
TEST_F(InitMicrotest, SetCommAbortFlags_ChildDetached_WritesOnlyParentFlags) {
  AbortFlagsComm c;
  c.detachChild();
  EXPECT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  EXPECT_EQ(1u, c.parent());
  EXPECT_EQ(1u, c.parentDev());
  EXPECT_EQ(AbortFlagsComm::kChildSentinel, c.child());
  EXPECT_EQ(AbortFlagsComm::kChildDevSentinel, c.childDev());
}

// value 0 is the un-abort path (init.cc:3921, :4152): the stores must be unconditional, not "set only".
TEST_F(InitMicrotest, SetCommAbortFlags_ZeroAfterOne_ClearsAllFourFlags) {
  AbortFlagsComm c;
  ASSERT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  ASSERT_EQ(1u, c.parent());
  EXPECT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 0));
  EXPECT_EQ(0u, c.parent());
  EXPECT_EQ(0u, c.parentDev());
  EXPECT_EQ(0u, c.child());
  EXPECT_EQ(0u, c.childDev());
}

// Host-hierarchical AllReduce's child comms keep their own abort flags, so the parent's set and clear must reach them.
TEST_F(InitMicrotest, SetCommAbortFlags_HostHierChildren_SetAndClearTheirFlags) {
  AbortFlagsComm parent, intra, inter;
  parent.detachChild();
  intra.detachChild();
  inter.detachChild();
  ScopedHook children(g_hostHierChildren, [&](const ncclComm* comm, ncclComm_t* out) {
    if (comm != parent.get()) return 0;
    out[0] = intra.get();
    out[1] = inter.get();
    return 2;
  });

  EXPECT_EQ(ncclSuccess, setCommAbortFlags(parent.get(), 1));
  for (AbortFlagsComm* child : {&intra, &inter}) {
    EXPECT_EQ(1u, child->parent());
    EXPECT_EQ(1u, child->parentDev());
  }
  EXPECT_EQ(ncclSuccess, setCommAbortFlags(parent.get(), 0));
  for (AbortFlagsComm* child : {&intra, &inter}) {
    EXPECT_EQ(0u, child->parent());
    EXPECT_EQ(0u, child->parentDev());
  }
}

// A revoke may run setCommAbortFlags on another thread while the comm's own thread releases the children, so the
// children are looked up and their flags set under the comm's host-hierarchical lock.
TEST_F(InitMicrotest, SetCommAbortFlags_HostHierChildren_SetUnderTheLock) {
  AbortFlagsComm parent, intra;
  parent.detachChild();
  intra.detachChild();
  int lockedAtLookup = -1;
  int lockedAtChild = -1;
  ScopedHook children(g_hostHierChildren, [&](const ncclComm* comm, ncclComm_t* out) {
    if (comm == intra.get()) {
      lockedAtChild = parent.get()->hostHierLock;
      return 0;
    }
    lockedAtLookup = comm->hostHierLock;
    out[0] = intra.get();
    return 1;
  });

  EXPECT_EQ(ncclSuccess, setCommAbortFlags(parent.get(), 1));
  EXPECT_EQ(1, lockedAtLookup);
  EXPECT_EQ(1, lockedAtChild) << "the child's flags are set before the lock is released";
  EXPECT_EQ(1u, intra.parent());
  EXPECT_EQ(0, parent.get()->hostHierLock);
}

// The int -> uint32_t cast is a value-preserving bit reinterpretation, not a truthiness collapse.
TEST_F(InitMicrotest, SetCommAbortFlags_NegativeValue_StoredAsTwosComplementBits) {
  AbortFlagsComm c;
  EXPECT_EQ(ncclSuccess, setCommAbortFlags(c.get(), -1));
  EXPECT_EQ(0xFFFFFFFFu, c.parent());
  EXPECT_EQ(0xFFFFFFFFu, c.parentDev());
  EXPECT_EQ(0xFFFFFFFFu, c.child());
  EXPECT_EQ(0xFFFFFFFFu, c.childDev());

  EXPECT_EQ(ncclSuccess, setCommAbortFlags(c.get(), INT32_MIN));
  EXPECT_EQ(0x80000000u, c.parent());
  EXPECT_EQ(0x80000000u, c.parentDev());
  EXPECT_EQ(0x80000000u, c.child());
  EXPECT_EQ(0x80000000u, c.childDev());
}

// A large positive value keeps all 31 payload bits: pins that no truncation or masking is applied.
TEST_F(InitMicrotest, SetCommAbortFlags_LargePositiveValue_StoredVerbatim) {
  AbortFlagsComm c;
  EXPECT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 0x7F00FF01));
  EXPECT_EQ(0x7F00FF01u, c.parent());
  EXPECT_EQ(0x7F00FF01u, c.parentDev());
  EXPECT_EQ(0x7F00FF01u, c.child());
  EXPECT_EQ(0x7F00FF01u, c.childDev());
}

// childAbortFlag decides whether a child is linked. A null device flag beside it
// skips only that store, never the host flag.
TEST_F(InitMicrotest, SetCommAbortFlags_NullChildDev_StillWritesTheChildHostFlag) {
  AbortFlagsComm c;
  c.get()->childAbortFlagDev = nullptr;

  EXPECT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  EXPECT_EQ(1u, c.parent());
  EXPECT_EQ(1u, c.parentDev());
  EXPECT_EQ(1u, c.child());
}

// The unlinks clear only childAbortFlag, so childAbortFlagDev can still point at a
// destroyed child's pinned page. It must not be written once the child is unlinked.
TEST_F(InitMicrotest, SetCommAbortFlags_NullChildHost_SkipsTheStaleChildDevFlag) {
  AbortFlagsComm c;
  c.get()->childAbortFlag = nullptr;

  EXPECT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  EXPECT_EQ(1u, c.parent());
  EXPECT_EQ(1u, c.parentDev());
  EXPECT_EQ(AbortFlagsComm::kChildDevSentinel, c.childDev());
}

// A comm whose own abort pair was never allocated (an early init failure) must not be dereferenced; the
// child pair is still written, which is the positive anchor for the two untouched parent slots.
TEST_F(InitMicrotest, SetCommAbortFlags_NullParentPair_WritesOnlyChildFlags) {
  AbortFlagsComm c;
  c.get()->abortFlag = nullptr;
  c.get()->abortFlagDev = nullptr;

  EXPECT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  EXPECT_EQ(AbortFlagsComm::kParentSentinel, c.parent());
  EXPECT_EQ(AbortFlagsComm::kParentDevSentinel, c.parentDev());
  EXPECT_EQ(1u, c.child());
  EXPECT_EQ(1u, c.childDev());
}

// Same with the child detached too: nothing is written and the call still succeeds.
TEST_F(InitMicrotest, SetCommAbortFlags_NullParentPairChildDetached_WritesNothing) {
  AbortFlagsComm c;
  c.get()->abortFlag = nullptr;
  c.get()->abortFlagDev = nullptr;
  c.detachChild();

  EXPECT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  EXPECT_EQ(AbortFlagsComm::kParentSentinel, c.parent());
  EXPECT_EQ(AbortFlagsComm::kParentDevSentinel, c.parentDev());
  EXPECT_EQ(AbortFlagsComm::kChildSentinel, c.child());
  EXPECT_EQ(AbortFlagsComm::kChildDevSentinel, c.childDev());
}
// ---------------------------------------------------------------------------
// ncclGetUniqueId_impl (init.cc:358) -- the standalone public-API id minter.
// ---------------------------------------------------------------------------
namespace {
// 0xAB, not 0x00: the memset's job is erasing pre-existing bytes, which a zero-filled buffer cannot show.
constexpr char kIdPoison = static_cast<char>(0xAB);

// Distinctive, byte-wise distinct from kIdPoison and from 0, so a short or long memcpy is visible in every byte.
ncclBootstrapHandle DistinctiveHandle() {
  ncclBootstrapHandle h{};
  h.magic = 0x0123456789ABCDEFULL;
  h.addr.sa.sa_family = AF_INET;
  std::memset(h.addr.sa.sa_data, 0x5C, sizeof(h.addr.sa.sa_data));
  h.nRanks = 0x11223344;
  return h;
}
}  // namespace

// Whole-buffer oracle: the first sizeof(handle) bytes must be the handle verbatim, every later byte must be zero.
TEST_F(InitMicrotest, GetUniqueId_HappyPath_CopiesHandleAndZeroesTheTail) {
  g_bootstrapHandleTemplate = DistinctiveHandle();
  g_bootstrapHandleMagic = g_bootstrapHandleTemplate.magic;

  ncclUniqueId id;
  std::memset(&id, kIdPoison, sizeof(id));
  ASSERT_EQ(ncclSuccess, ncclGetUniqueId_impl(&id));

  EXPECT_EQ(1, g_bootstrapGetUniqueIdCalls);
  const ncclBootstrapHandle expect = DistinctiveHandle();
  EXPECT_EQ(0, std::memcmp(id.internal, &expect, sizeof(expect))) << "handle bytes were not copied verbatim";
  for (size_t i = sizeof(ncclBootstrapHandle); i < sizeof(ncclUniqueId); ++i) {
    ASSERT_EQ('\0', id.internal[i]) << "byte " << i << " past the handle was not zeroed";
  }
}

// The memset covers the WHOLE id, so a byte the handle does write must still come from the handle, not the poison.
TEST_F(InitMicrotest, GetUniqueId_HappyPath_ZeroValuedHandleFieldsOverwriteThePoison) {
  ncclBootstrapHandle h = DistinctiveHandle();
  h.nRanks = 0;  // a zero field inside the copied prefix: only memset-then-memcpy can make this read back as 0
  g_bootstrapHandleTemplate = h;
  g_bootstrapHandleMagic = h.magic;

  ncclUniqueId id;
  std::memset(&id, kIdPoison, sizeof(id));
  ASSERT_EQ(ncclSuccess, ncclGetUniqueId_impl(&id));

  int nRanksOut = -1;
  std::memcpy(&nRanksOut, id.internal + offsetof(ncclBootstrapHandle, nRanks), sizeof(nRanksOut));
  EXPECT_EQ(0, nRanksOut);
  uint64_t magicOut = 0;
  std::memcpy(&magicOut, id.internal, sizeof(magicOut));
  EXPECT_EQ(h.magic, magicOut);  // positive anchor: the copy really ran
}

// The Recorder call is a line of the unit: it must see rrGetUniqueId, the sentinel ranks, and the caller's buffer.
TEST_F(InitMicrotest, GetUniqueId_HappyPath_RecordsGetUniqueIdWithSentinelRanks) {
  g_bootstrapHandleTemplate = DistinctiveHandle();
  ncclUniqueId id{};
  ASSERT_EQ(ncclSuccess, ncclGetUniqueId_impl(&id));
  EXPECT_EQ(1, g_recorderIdCalls);
  EXPECT_EQ(static_cast<int>(rccl::rrGetUniqueId), g_recorderLastIdCall);
  EXPECT_EQ(&id, g_recorderLastId);
  EXPECT_EQ(-1, g_recorderLastRank);
  EXPECT_EQ(-1, g_recorderLastNranks);
}

// PtrCheck's null arm. Full message, not "argument is NULL": every PtrCheck site shares that suffix.
TEST_F(InitMicrotest, GetUniqueId_NullOut_ReturnsInvalidArgumentBeforeMintingAHandle) {
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] { res = ncclGetUniqueId_impl(nullptr); });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, "GetUniqueId : out argument is NULL")) << log;
  EXPECT_EQ(0, g_bootstrapGetUniqueIdCalls) << "must not mint an id it has nowhere to put";
  EXPECT_EQ(0, g_recorderIdCalls);
}

// bootstrapGetUniqueId's failure arm: the error propagates and the caller's buffer is left completely alone.
TEST_F(InitMicrotest, GetUniqueId_BootstrapFails_PropagatesAndLeavesOutUntouched) {
  g_bootstrapGetUniqueIdResult = ncclSystemError;
  ncclUniqueId id;
  std::memset(&id, kIdPoison, sizeof(id));
  EXPECT_EQ(ncclSystemError, ncclGetUniqueId_impl(&id));
  EXPECT_EQ(1, g_bootstrapGetUniqueIdCalls);
  for (size_t i = 0; i < sizeof(ncclUniqueId); ++i) {
    ASSERT_EQ(kIdPoison, id.internal[i]) << "byte " << i << " was written on a failed mint";
  }
  EXPECT_EQ(0, g_recorderIdCalls);
}

// ncclInit()'s per-call NCCLCHECK (init.cc:292) runs before its call_once, so this arm is reachable in-process.
TEST_F(InitMicrotest, GetUniqueId_NcclInitFails_PropagatesBeforePtrCheck) {
  g_ncclOsTopoGetStrFromSysResult = ncclRemoteError;
  ncclUniqueId id;
  std::memset(&id, kIdPoison, sizeof(id));
  EXPECT_EQ(ncclRemoteError, ncclGetUniqueId_impl(&id));
  EXPECT_EQ(1, g_ncclOsTopoGetStrFromSysCalls);
  EXPECT_EQ(0, g_bootstrapGetUniqueIdCalls);
  EXPECT_EQ(kIdPoison, id.internal[0]);
}

// Same failure with a null out: proves ncclInit() is checked BEFORE PtrCheck, which would otherwise report first.
TEST_F(InitMicrotest, GetUniqueId_NcclInitFails_OutrunsTheNullOutCheck) {
  g_ncclOsTopoGetStrFromSysResult = ncclRemoteError;
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] { res = ncclGetUniqueId_impl(nullptr); });
  EXPECT_EQ(ncclRemoteError, res);
  EXPECT_FALSE(RcclUnitTesting::LogHas(log, "GetUniqueId : out argument is NULL")) << log;
  EXPECT_EQ(1, g_ncclOsTopoGetStrFromSysCalls);  // positive anchor: an empty log cannot pass the check above
}

// envInitOnceFlag latches for the process, so the failure arm is only reachable in a child that has never called it.
TEST_F(InitMicrotestIsolated, GetUniqueId_NcclInitEnvFails_PropagatesBeforeNcclInit) {
  RUN_ISOLATED_TEST(
      "Init_GetUniqueId_NcclInitEnvFails",
      []() {
        g_ncclEnvPluginInitResult = ncclInvalidUsage;
        ncclUniqueId id;
        std::memset(&id, kIdPoison, sizeof(id));
        ASSERT_EQ(ncclInvalidUsage, ncclGetUniqueId_impl(&id));
        ASSERT_EQ(0, g_ncclOsTopoGetStrFromSysCalls);  // ncclInit() never ran
        ASSERT_EQ(0, g_bootstrapGetUniqueIdCalls);
        ASSERT_EQ(kIdPoison, id.internal[0]);
      });
}

// Deliberately unlike the comm-init sites, which NCCLCHECK the recorder: a trace-write failure must not fail the mint.
TEST_F(InitMicrotest, GetUniqueId_RecorderFails_StillReturnsSuccess) {
  g_bootstrapHandleTemplate = DistinctiveHandle();
  g_recorderResult = ncclInternalError;
  ncclUniqueId id{};
  EXPECT_EQ(ncclSuccess, ncclGetUniqueId_impl(&id));
  EXPECT_EQ(1, g_recorderIdCalls);  // positive anchor: the ignored call really happened
}

// Destructor / push-free family, and the small residual paths around it.

namespace {
// A heap ncclComm with a live memPermanent stack, which is what ncclCommPush*() allocates its nodes from.
class Dtor_PushComm {
 public:
  Dtor_PushComm() : comm_(new ncclComm{}) { ncclMemoryStackConstruct(&comm_->memPermanent); }
  ~Dtor_PushComm() { ncclMemoryStackDestruct(&comm_->memPermanent); }
  Dtor_PushComm(const Dtor_PushComm&) = delete;
  Dtor_PushComm& operator=(const Dtor_PushComm&) = delete;
  ncclComm* get() { return comm_.get(); }

 private:
  std::unique_ptr<ncclComm> comm_;
};

// ncclCudaFree() returns early on ncclMemEntryAlreadyReleased(manager, ptr), so this observes both args.
class Dtor_ReleasedManager {
 public:
  explicit Dtor_ReleasedManager(void* ptr) : mgr_(new ncclMemManager{}) {
    entry_.ptr = ptr;
    entry_.state = ncclDynMemStateReleased;
    entry_.next = nullptr;
    mgr_->entries = &entry_;
    mgr_->numEntries = 1;
    mgr_->released = 1;
  }
  ncclMemManager* get() { return mgr_.get(); }

 private:
  ncclDynMemEntry entry_{};
  std::unique_ptr<ncclMemManager> mgr_;
};

class Dtor_GdrCopyGuard {
 public:
  Dtor_GdrCopyGuard() : saved_(ncclGdrCopy) {}
  ~Dtor_GdrCopyGuard() { ncclGdrCopy = saved_; }
  Dtor_GdrCopyGuard(const Dtor_GdrCopyGuard&) = delete;
  Dtor_GdrCopyGuard& operator=(const Dtor_GdrCopyGuard&) = delete;

 private:
  gdr_t saved_;
};

class Dtor_LastErrorGuard {
 public:
  Dtor_LastErrorGuard() : saved_(ncclLastError) {}
  ~Dtor_LastErrorGuard() { std::snprintf(ncclLastError, 1024, "%s", saved_.c_str()); }
  Dtor_LastErrorGuard(const Dtor_LastErrorGuard&) = delete;
  Dtor_LastErrorGuard& operator=(const Dtor_LastErrorGuard&) = delete;

 private:
  std::string saved_;
};

const gdr_t Dtor_kGdrPoison = (gdr_t)0xBADF00DUL;
const gdr_t Dtor_kGdrSupportedHandle = (gdr_t)0x12345678L;
constexpr uintptr_t Dtor_kNotABaseAddress = 0x1000;

// The two push functions differ only in the destructor they stamp, so one body covers both.
void Dtor_ExpectPushChainsNewestFirst(void (*push)(struct ncclComm*, void*),
                                      ncclResult_t (*fn)(struct ncclDestructor*)) {
  Dtor_PushComm c;
  int first = 0;
  double second = 0;
  push(c.get(), &first);
  push(c.get(), &second);

  struct ncclDestructor* head = c.get()->destructorHead;
  ASSERT_NE(nullptr, head);
  EXPECT_EQ(&second, head->obj);
  EXPECT_EQ(c.get(), head->comm);
  EXPECT_EQ(fn, head->fn);
  ASSERT_NE(nullptr, head->next);
  EXPECT_NE(head, head->next);
  EXPECT_EQ(&first, head->next->obj);
  EXPECT_EQ(c.get(), head->next->comm);
  EXPECT_EQ(fn, head->next->fn);
  EXPECT_EQ(nullptr, head->next->next);
}
}  // namespace

TEST_F(InitMicrotest, CommPushFree_TwoPushes_ChainsNewestFirstWithFreeDestructor) {
  Dtor_ExpectPushChainsNewestFirst(ncclCommPushFree, &ncclDestructorFnFree);
}

TEST_F(InitMicrotest, CommPushCudaGdrFree_TwoPushes_ChainsNewestFirstWithGdrDestructor) {
  Dtor_ExpectPushChainsNewestFirst(ncclCommPushCudaGdrFree, &ncclDestructorFnCudaGdrFree);
}

TEST_F(InitMicrotest, CommPushFreeThenGdrFree_ShareOneList_KeepingEachEntrysOwnDestructor) {
  Dtor_PushComm c;
  int plain = 0;
  int gdr = 0;
  ncclCommPushFree(c.get(), &plain);
  ncclCommPushCudaGdrFree(c.get(), &gdr);

  struct ncclDestructor* head = c.get()->destructorHead;
  ASSERT_NE(nullptr, head);
  ASSERT_NE(nullptr, head->next);
  EXPECT_EQ(&ncclDestructorFnCudaGdrFree, head->fn);
  EXPECT_EQ(&gdr, head->obj);
  EXPECT_EQ(&ncclDestructorFnFree, head->next->fn);
  EXPECT_EQ(&plain, head->next->obj);
}

TEST_F(InitMicrotest, DestructorFnFree_FreesTheObjectPointer_NotTheComm) {
  Dtor_PushComm c;
  void* obj = std::malloc(64);
  ASSERT_NE(nullptr, obj);
  ncclCommPushFree(c.get(), obj);

  void* freed = nullptr;
  ScopedHook microFree(g_microFree, [&](void* p) { freed = p; });
  EXPECT_EQ(ncclSuccess, ncclDestructorFnFree(c.get()->destructorHead));
  EXPECT_EQ(1, microFree.calls);
  EXPECT_EQ(obj, freed);
  std::free(obj);
}

TEST_F(InitMicrotest, DestructorFnCudaFree_ObjAlreadyReleasedByManager_SkipsTheDeviceFree) {
  Dtor_PushComm c;
  int obj = 0;
  Dtor_ReleasedManager mgr(&obj);
  c.get()->memManager = mgr.get();
  ncclCommPushCudaFree(c.get(), &obj);

  ScopedHook hipFree(g_hipFree, [](void*) { return hipSuccess; });
  EXPECT_EQ(ncclSuccess, ncclDestructorFnCudaFree(c.get()->destructorHead));
  EXPECT_EQ(0, hipFree.calls);
}

TEST_F(InitMicrotest, DestructorFnCudaFree_ObjUntrackedByManager_FreesThatExactPointer) {
  Dtor_PushComm c;
  int other = 0;
  Dtor_ReleasedManager mgr(&other);
  c.get()->memManager = mgr.get();
  int obj = 0;
  ncclCommPushCudaFree(c.get(), &obj);

  g_hipAsyncOpsResult = hipSuccess;  // hipThreadExchangeStreamCaptureMode, on ncclCudaFree's real-free path
  ScopedHook memRange(g_hipMemGetAddressRange,
                      [](hipDeviceptr_t* base, std::size_t* size, hipDeviceptr_t) {
                        if (base) *base = reinterpret_cast<hipDeviceptr_t>(Dtor_kNotABaseAddress);
                        if (size) *size = 0;
                        return hipSuccess;
                      });
  void* freed = nullptr;
  ScopedHook hipFree(g_hipFree, [&](void* p) {
    freed = p;
    return hipSuccess;
  });
  EXPECT_EQ(ncclSuccess, ncclDestructorFnCudaFree(c.get()->destructorHead));
  EXPECT_EQ(1, hipFree.calls);
  EXPECT_EQ(&obj, freed);
}

TEST_F(InitMicrotest, DestructorFnCudaFree_DeviceFreeFails_PropagatesTheErrorAndSkipsTheFree) {
  Dtor_PushComm c;
  int other = 0;
  Dtor_ReleasedManager mgr(&other);
  c.get()->memManager = mgr.get();
  int obj = 0;
  ncclCommPushCudaFree(c.get(), &obj);

  g_hipAsyncOpsResult = hipSuccess;
  ScopedHook memRange(g_hipMemGetAddressRange, [](hipDeviceptr_t*, std::size_t*, hipDeviceptr_t) {
    return hipErrorInvalidValue;
  });
  ScopedHook hipFree(g_hipFree, [](void*) { return hipSuccess; });
  EXPECT_EQ(ncclUnhandledCudaError, ncclDestructorFnCudaFree(c.get()->destructorHead));
  EXPECT_EQ(1, memRange.calls);
  EXPECT_EQ(0, hipFree.calls);
}

TEST_F(InitMicrotest, DestructorFnCudaHostFree_PassesTheObjectPointerToTheHostFree) {
  Dtor_PushComm c;
  int obj = 0;
  ncclCommPushCudaHostFree(c.get(), &obj);

  void* freed = nullptr;
  ScopedHook hostFree(g_hipHostFree, [&](void* p) {
    freed = p;
    return hipSuccess;
  });
  EXPECT_EQ(ncclSuccess, ncclDestructorFnCudaHostFree(c.get()->destructorHead));
  EXPECT_EQ(1, hostFree.calls);
  EXPECT_EQ(&obj, freed);
}

TEST_F(InitMicrotest, DestructorFnCudaGdrFree_DevMemAlreadyReleased_SkipsTheDeviceFreeButFreesTheDescriptor) {
  Dtor_PushComm c;
  int devMem = 0;
  gdr_mem_desc_t* md = static_cast<gdr_mem_desc_t*>(std::malloc(sizeof(gdr_mem_desc_t)));
  ASSERT_NE(nullptr, md);
  *md = gdr_mem_desc_t{};
  md->gdrDevMem = &devMem;
  Dtor_ReleasedManager mgr(&devMem);
  c.get()->memManager = mgr.get();
  ncclCommPushCudaGdrFree(c.get(), md);

  ScopedHook hipFree(g_hipFree, [](void*) { return hipSuccess; });
  void* freed = nullptr;
  ScopedHook microFree(g_microFree, [&](void* p) { freed = p; });
  EXPECT_EQ(ncclSuccess, ncclDestructorFnCudaGdrFree(c.get()->destructorHead));
  EXPECT_EQ(0, hipFree.calls);
  EXPECT_EQ(1, microFree.calls);
  EXPECT_EQ(md, freed);
  std::free(md);
}

TEST_F(InitMicrotest, DestructorFnCudaGdrFree_DevMemUntracked_FreesDevMemThroughTheCommsManager) {
  Dtor_PushComm c;
  int devMem = 0;
  int other = 0;
  gdr_mem_desc_t* md = static_cast<gdr_mem_desc_t*>(std::malloc(sizeof(gdr_mem_desc_t)));
  ASSERT_NE(nullptr, md);
  *md = gdr_mem_desc_t{};
  md->gdrDevMem = &devMem;
  Dtor_ReleasedManager mgr(&other);
  c.get()->memManager = mgr.get();
  ncclCommPushCudaGdrFree(c.get(), md);

  g_hipAsyncOpsResult = hipSuccess;  // hipThreadExchangeStreamCaptureMode, on ncclCudaFree's real-free path
  ScopedHook memRange(g_hipMemGetAddressRange,
                      [](hipDeviceptr_t* base, std::size_t* size, hipDeviceptr_t) {
                        if (base) *base = reinterpret_cast<hipDeviceptr_t>(Dtor_kNotABaseAddress);
                        if (size) *size = 0;
                        return hipSuccess;
                      });
  void* devFreed = nullptr;
  ScopedHook hipFree(g_hipFree, [&](void* p) {
    devFreed = p;
    return hipSuccess;
  });
  void* freed = nullptr;
  ScopedHook microFree(g_microFree, [&](void* p) { freed = p; });
  EXPECT_EQ(ncclSuccess, ncclDestructorFnCudaGdrFree(c.get()->destructorHead));
  EXPECT_EQ(1, hipFree.calls);
  EXPECT_EQ(&devMem, devFreed);
  EXPECT_EQ(md, freed);
  std::free(md);
}

TEST_F(InitMicrotest, InitGdrCopy_EnabledOnSupportedArch_PublishesTheGdrHandle) {
  Dtor_GdrCopyGuard guard;
  ncclGdrCopy = Dtor_kGdrPoison;
  SetParams({{"GDRCOPY_ENABLE", 1}});
  g_hipGetDeviceProperties = [](hipDeviceProp_t* prop, int) {
    *prop = hipDeviceProp_t{};
    std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "gfx942:sramecc+:xnack-");
    return hipSuccess;
  };
  EXPECT_EQ(ncclSuccess, initGdrCopy());
  EXPECT_EQ(Dtor_kGdrSupportedHandle, ncclGdrCopy);
}

TEST_F(InitMicrotest, InitGdrCopy_EnabledOnUnsupportedArch_ClearsTheGdrHandle) {
  Dtor_GdrCopyGuard guard;
  ncclGdrCopy = Dtor_kGdrPoison;
  SetParams({{"GDRCOPY_ENABLE", 1}});
  g_hipGetDeviceProperties = [](hipDeviceProp_t* prop, int) {
    *prop = hipDeviceProp_t{};
    std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "gfx90a:sramecc+:xnack-");
    return hipSuccess;
  };
  EXPECT_EQ(ncclSuccess, initGdrCopy());
  EXPECT_EQ(nullptr, ncclGdrCopy);
}

TEST_F(InitMicrotest, InitGdrCopy_ParamNotExactlyOne_LeavesTheGdrHandleUntouched) {
  Dtor_GdrCopyGuard guard;
  ncclGdrCopy = Dtor_kGdrPoison;
  SetParams({{"GDRCOPY_ENABLE", 2}});
  g_hipGetDeviceProperties = [](hipDeviceProp_t*, int) -> hipError_t {
    ADD_FAILURE() << "ncclGdrInit must not run unless GDRCOPY_ENABLE is exactly 1";
    return hipErrorInvalidValue;
  };
  EXPECT_EQ(ncclSuccess, initGdrCopy());
  EXPECT_EQ(Dtor_kGdrPoison, ncclGdrCopy);
}

TEST_F(InitMicrotest, CommEnsureReady_AbortFlagSet_AbortsAndSkipsTheAsyncErrorQuery) {
  ReadyComm rc;
  uint32_t aborting = 1;
  rc.get()->abortFlag = &aborting;
  rc.get()->asyncResult = ncclSystemError;
  auto gj = std::make_unique<ncclGroupJob>();
  rc.get()->groupJob = gj.get();

  struct ncclGroupJob* aborted = nullptr;
  ScopedHook abort(g_ncclGroupJobAbort, [&](struct ncclGroupJob* j) {
    aborted = j;
    return ncclSuccess;
  });
  g_recorderLabels.clear();
  EXPECT_EQ(ncclSuccess, ncclCommEnsureReady(rc.get()));
  EXPECT_EQ(1, abort.calls);
  EXPECT_EQ(gj.get(), aborted);
  // The link is claimed, not merely read: abort consumes the reference it carries, so leaving the
  // pointer behind would let a concurrent GetAsyncError reap the same link a second time.
  EXPECT_EQ(nullptr, rc.get()->groupJob);
  // asyncResult is only ever read out (init.cc:4497), so it holds on both arms; the label is the discriminator.
  EXPECT_EQ(0, std::count(g_recorderLabels.begin(), g_recorderLabels.end(), "GetAsyncError"));
}

TEST_F(InitMicrotest, CommEnsureReady_NotAborting_ReportsTheCommsAsyncError) {
  ReadyComm rc;
  rc.get()->asyncResult = ncclSystemError;
  ScopedHook abort(g_ncclGroupJobAbort, [](struct ncclGroupJob*) { return ncclSuccess; });
  g_recorderLabels.clear();
  EXPECT_EQ(ncclSystemError, ncclCommEnsureReady(rc.get()));
  EXPECT_EQ(0, abort.calls);
  EXPECT_EQ(1, std::count(g_recorderLabels.begin(), g_recorderLabels.end(), "GetAsyncError"));
}

namespace {
class Dtor_GinComm {
 public:
  explicit Dtor_GinComm(bool needsProxyProgress) {
    rc_.get()->ginState.connected = true;
    rc_.get()->ginState.proxyThreadsCreated = needsProxyProgress;
  }
  ncclComm* get() { return rc_.get(); }
  struct ncclGinState* gin() { return &rc_.get()->ginState; }

 private:
  ReadyComm rc_;
};
}  // namespace

TEST_F(InitMicrotest, GetAsyncError_GinProgressThreadFaulted_ReportsTheGinAsyncResult) {
  Dtor_GinComm c(/*needsProxyProgress=*/true);
  c.gin()->asyncResult = ncclInternalError;
  ncclResult_t e = ncclSuccess;
  EXPECT_EQ(ncclSuccess, ncclCommGetAsyncError_impl(c.get(), &e));
  EXPECT_EQ(ncclInternalError, e);
}

TEST_F(InitMicrotest, GetAsyncError_GinWithoutProgressThread_IgnoresTheGinAsyncResult) {
  Dtor_GinComm c(/*needsProxyProgress=*/false);
  c.gin()->asyncResult = ncclInternalError;
  ncclResult_t e = ncclInternalError;
  EXPECT_EQ(ncclSuccess, ncclCommGetAsyncError_impl(c.get(), &e));
  EXPECT_EQ(ncclSuccess, e);
}

TEST_F(InitMicrotest, CommPoison_ClearsBothMagicsAndTheIdentity_KeepingIntraComm0) {
  constexpr uint64_t kLiveStartMagic = 0x1111111111111111ull;
  constexpr uint64_t kLiveEndMagic = 0x2222222222222222ull;
  constexpr int kLiveRank = 5;
  constexpr int kLiveCudaDev = 6;
  constexpr int64_t kLiveBusId = 7;
  constexpr int kLiveNRanks = 8;
  auto comm = std::make_unique<ncclComm>();
  auto neighbour = std::make_unique<ncclComm>();
  comm->rank = kLiveRank;
  comm->cudaDev = kLiveCudaDev;
  comm->busId = kLiveBusId;
  comm->nRanks = kLiveNRanks;
  comm->startMagic = kLiveStartMagic;
  comm->endMagic = kLiveEndMagic;
  comm->intraComm0 = neighbour.get();

  commPoison(comm.get());

  EXPECT_EQ(-1, comm->rank);
  EXPECT_EQ(-1, comm->cudaDev);
  EXPECT_EQ(-1, comm->busId);
  EXPECT_EQ(-1, comm->nRanks);
  EXPECT_EQ(0u, comm->startMagic);
  EXPECT_EQ(0u, comm->endMagic);
  EXPECT_EQ(neighbour.get(), comm->intraComm0);
}

TEST_F(InitMicrotest, CommFinalizeAsyncJobFree_ReturnsTheJobToTheHeap) {
  auto* job = new ncclCommFinalizeAsyncJob{};
  DeleteWatch watch(job);
  ncclCommFinalizeAsyncJobFree(job);
  EXPECT_EQ(1, watch.hits()) << "the job was not deleted";
}

TEST_F(InitMicrotest, ChildCommCleanupJob_InitRankJob_FreesTheCommIdThenReturnsTheJobToTheHeap) {
  auto* job = new ncclCommInitRankAsyncJob{};
  job->commId = static_cast<ncclUniqueId*>(std::malloc(sizeof(ncclUniqueId)));
  ASSERT_NE(nullptr, job->commId);
  void* commId = job->commId;

  void* freed = nullptr;
  DeleteWatch watch(job);
  int hits = 0;
  {
    ScopedHook microFree(g_microFree, [&](void* p) { freed = p; });
    childCommCleanupJob(job);
    hits = watch.hits();
    EXPECT_EQ(1, microFree.calls);
  }
  EXPECT_EQ(commId, freed);
  std::free(commId);
  EXPECT_EQ(1, hits) << "the job was not deleted";
}

TEST_F(InitMicrotest, ChildCommCleanupJob_ExcludeListPresent_FreesExactlyThatList) {
  auto* job = new ncclCommInitRankAsyncJob{};
  job->excludeRanksList = static_cast<int*>(std::malloc(4 * sizeof(int)));
  ASSERT_NE(nullptr, job->excludeRanksList);
  void* list = job->excludeRanksList;

  void* freed = nullptr;
  DeleteWatch watch(job);
  int hits = 0;
  {
    ScopedHook microFree(g_microFree, [&](void* p) { freed = p; });
    childCommCleanupJob(job);
    hits = watch.hits();
    EXPECT_EQ(1, microFree.calls);
  }
  EXPECT_EQ(list, freed);
  std::free(list);
  EXPECT_EQ(1, hits) << "the job was not deleted";
}

TEST_F(InitMicrotest, ChildCommCleanupJob_NoExcludeList_FreesNothing) {
  auto* job = new ncclCommInitRankAsyncJob{};
  job->excludeRanksList = nullptr;
  DeleteWatch watch(job);
  ScopedHook microFree(g_microFree, [](void*) {});
  childCommCleanupJob(job);
  EXPECT_EQ(0, microFree.calls);
  EXPECT_EQ(1, watch.hits()) << "the job was not deleted";
}

// ncclCommGrow hands its job (with a heap commId) to this destructor, so it must release the commId too.
TEST_F(InitMicrotest, ChildCommCleanupJob_GrowCommIdPresent_FreesExactlyThatId) {
  auto* job = new ncclCommInitRankAsyncJob{};
  job->commId = static_cast<ncclUniqueId*>(std::calloc(1, sizeof(ncclUniqueId)));
  ASSERT_NE(nullptr, job->commId);
  void* commId = job->commId;

  void* freed = nullptr;
  DeleteWatch watch(job);
  int hits = 0;
  {
    ScopedHook microFree(g_microFree, [&](void* p) { freed = p; });
    childCommCleanupJob(job);
    hits = watch.hits();
    EXPECT_EQ(1, microFree.calls);
  }
  EXPECT_EQ(commId, freed);
  std::free(commId);
  EXPECT_EQ(1, hits) << "the job was not deleted";
}

TEST_F(InitMicrotest, GetLastError_ReturnsTheGlobalErrorBuffer_AndRecordsTheCall) {
  Dtor_LastErrorGuard guard;
  const char* kMessage = "Dtor microtest last error";
  std::snprintf(ncclLastError, 1024, "%s", kMessage);
  g_recorderLabels.clear();

  const char* got = ncclGetLastError_impl(nullptr);
  EXPECT_EQ(static_cast<const char*>(ncclLastError), got);
  EXPECT_STREQ(kMessage, got);
  ASSERT_EQ(1u, g_recorderLabels.size());
  EXPECT_EQ("GetLastEror", g_recorderLabels[0]);
}

TEST_F(InitMicrotest, GetLastError_CommArgumentIsIgnored_SameBufferForAnyComm) {
  Dtor_LastErrorGuard guard;
  ReadyComm rc;
  std::snprintf(ncclLastError, 1024, "%s", "first message");
  const char* viaNull = ncclGetLastError_impl(nullptr);
  EXPECT_STREQ("first message", viaNull);
  // Comparing the two return values would be p == p; only a write between the calls shows the comm selects nothing.
  std::snprintf(ncclLastError, 1024, "%s", "second message");
  EXPECT_STREQ("second message", viaNull);
  EXPECT_STREQ("second message", ncclGetLastError_impl(rc.get()));
}

TEST_F(InitMicrotest, EnvInitOnceFunc_StoresThePluginResultInTheLatchedResult) {
  const ncclResult_t saved = envInitResult;
  {
    ScopedHook plugin(g_ncclEnvPluginInit, [] { return ncclSystemError; });
    envInitOnceFunc();
    EXPECT_EQ(1, plugin.calls);
  }
  EXPECT_EQ(ncclSystemError, envInitResult);
  {
    ScopedHook plugin(g_ncclEnvPluginInit, [] { return ncclSuccess; });
    envInitOnceFunc();
    EXPECT_EQ(1, plugin.calls);
  }
  EXPECT_EQ(ncclSuccess, envInitResult);
  envInitResult = saved;
}

namespace {
constexpr const char Dtor_kKernelVersionLine[] = "Linux version 6.8.0-microtest";
constexpr const char Dtor_kNumaBalancingWarning[] = "NUMA auto balancing enabled";
constexpr const char Dtor_kIommuWarning[] = "Missing \"iommu=pt\" from kernel command line";

// ncclInit() reads numa_balancing, /proc/version and bios_version through this one entry point.
ncclResult_t SysFileText(const char* file, const char* numaBalancing, char* out, int maxLen) {
  if (!out || maxLen <= 0) return ncclSuccess;
  if (file && std::strcmp(file, "numa_balancing") == 0) {
    std::snprintf(out, maxLen, "%s", numaBalancing);
  } else {
    std::snprintf(out, maxLen, "%s", Dtor_kKernelVersionLine);
  }
  return ncclSuccess;
}

int CpuidWithoutHypervisorBit(unsigned, unsigned* a, unsigned* b, unsigned* c, unsigned* d) {
  if (a) *a = 0;
  if (b) *b = 0;
  if (c) *c = 0;
  if (d) *d = 0;
  return 1;
}
}  // namespace

// Isolated: ncclInit latches initOnceFlag, so only a fresh process sees its result deterministically.
TEST_F(InitMicrotestIsolated, NcclInit_NumaBalancingOnAndIommuNotPassthrough_WarnsAboutBoth) {
  RUN_ISOLATED_TEST(
      "Init_NcclInit_NumaAndIommuWarnings",
      []() {
        ScopedHook sysText(g_microTopoGetStrFromSys,
                           [](const char*, const char* file, char* out, int maxLen) {
                             return SysFileText(file, "1", out, maxLen);
                           });
        ScopedHook cpuid(g_microCpuid, CpuidWithoutHypervisorBit);
        ScopedHook iommu(g_microIommuPassthroughOk, [](const char*) { return false; });
        std::string log = RcclUnitTesting::CaptureLog([] { ASSERT_EQ(ncclSuccess, ncclInit()); });
        ASSERT_TRUE(LogHas(log, Dtor_kNumaBalancingWarning)) << "actual log:\n" << log;
        ASSERT_TRUE(LogHas(log, Dtor_kIommuWarning)) << "actual log:\n" << log;
        ASSERT_EQ(1, iommu.calls);
      });
}

TEST_F(InitMicrotestIsolated, NcclInit_NumaBalancingOffAndIommuPassthrough_WarnsAboutNeither) {
  RUN_ISOLATED_TEST(
      "Init_NcclInit_NoNumaOrIommuWarnings",
      []() {
        ScopedHook sysText(g_microTopoGetStrFromSys,
                           [](const char*, const char* file, char* out, int maxLen) {
                             return SysFileText(file, "0", out, maxLen);
                           });
        ScopedHook cpuid(g_microCpuid, CpuidWithoutHypervisorBit);
        ScopedHook iommu(g_microIommuPassthroughOk, [](const char*) { return true; });
        ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
        std::string log = RcclUnitTesting::CaptureLog([] { ASSERT_EQ(ncclSuccess, ncclInit()); });
        ASSERT_TRUE(LogHas(log, "Kernel version: 6.8.0-microtest")) << "actual log:\n" << log;
        ASSERT_FALSE(LogHas(log, Dtor_kNumaBalancingWarning)) << "actual log:\n" << log;
        ASSERT_FALSE(LogHas(log, Dtor_kIommuWarning)) << "actual log:\n" << log;
        // Anchors the iommu leg: the probe sits inside the non-cray block, the INFO above does not.
        ASSERT_EQ(1, iommu.calls);
      });
}

// Every process raises its own limit, once.
TEST_F(InitMicrotestIsolated, NcclInit_RaisesTheFilesLimitOncePerProcess) {
  RUN_ISOLATED_TEST(
      "Init_NcclInit_FilesLimitOnce",
      []() {
        ScopedHook sysText(g_microTopoGetStrFromSys,
                           [](const char*, const char* file, char* out, int maxLen) {
                             return SysFileText(file, "0", out, maxLen);
                           });
        ASSERT_EQ(ncclSuccess, ncclInit());
        ASSERT_EQ(1, g_ncclOsSetFilesLimitCalls.load());
        ASSERT_EQ(ncclSuccess, ncclInit());
        ASSERT_EQ(1, g_ncclOsSetFilesLimitCalls.load());
      });
}

// A refused setrlimit does not fail ncclInit(), and init goes on: the error returned is the later step's.
TEST_F(InitMicrotestIsolated, NcclInit_FilesLimitRefused_InitGoesOn) {
  RUN_ISOLATED_TEST(
      "Init_NcclInit_FilesLimitRefused",
      []() {
        ScopedHook sysText(g_microTopoGetStrFromSys,
                           [](const char*, const char* file, char* out, int maxLen) {
                             return SysFileText(file, "0", out, maxLen);
                           });
        g_ncclOsSetFilesLimitResult = ncclInternalError;
        g_bootstrapNetInitFail = true;
        ASSERT_EQ(ncclSystemError, ncclInit());
        ASSERT_EQ(1, g_ncclOsSetFilesLimitCalls.load());
      });
}

// An empty read used to reach strstr(NULL, "cray"). The check runs before call_once, so a later
// ncclInit() in the same process can still succeed once the read works.
TEST_F(InitMicrotestIsolated, NcclInit_UnreadableKernelVersion_ReturnsSystemError) {
  RUN_ISOLATED_TEST(
      "Init_NcclInit_UnreadableKernelVersion",
      []() {
        ncclResult_t res = ncclSuccess;
        std::string log;
        ScopedHook cpuid(g_microCpuid, CpuidWithoutHypervisorBit);
        ScopedHook iommu(g_microIommuPassthroughOk, [](const char*) { return false; });
        {
          ScopedHook sysText(g_microTopoGetStrFromSys,
                             [](const char*, const char* file, char* out, int maxLen) {
                               if (!out || maxLen <= 0) return ncclSuccess;
                               if (file && std::strcmp(file, "version") == 0) {
                                 out[0] = '\0';
                                 return ncclSuccess;
                               }
                               return SysFileText(file, "0", out, maxLen);
                             });
          log = RcclUnitTesting::CaptureLog([&] { res = ncclInit(); });
          ASSERT_EQ(ncclSystemError, res);
          ASSERT_TRUE(LogHas(log, "Could not read kernel version from /proc/version")) << "actual log:\n" << log;
          ASSERT_EQ(0, iommu.calls);
        }
        // The empty-version hook is gone. This second call pins that the early return left
        // initOnceFlag unlatched, so a later ncclInit() can still initialise. cpuid and iommu
        // stay hooked so this call does not depend on the host.
        ScopedHook sysText(g_microTopoGetStrFromSys,
                           [](const char*, const char* file, char* out, int maxLen) {
                             return SysFileText(file, "0", out, maxLen);
                           });
        ASSERT_EQ(ncclSuccess, ncclInit());
        ASSERT_EQ(1, iommu.calls);
      });
}

// Isolated: ncclInitEnv latches envInitOnceFlag, which no later test could then observe unlatched.
TEST_F(InitMicrotestIsolated, InitEnv_PluginFails_LatchesThatErrorAndCallsThePluginOnce) {
  RUN_ISOLATED_TEST(
      "Init_InitEnv_PluginFails",
      []() {
        ScopedHook plugin(g_ncclEnvPluginInit, [] { return ncclInternalError; });
        ASSERT_EQ(ncclInternalError, ncclInitEnv());
        ASSERT_EQ(1, plugin.calls);
        ASSERT_EQ(ncclInternalError, ncclInitEnv());
        ASSERT_EQ(1, plugin.calls);
      });
}

// --- ncclParseCommConfig: version negotiation, per-field validation, defaulting (init.cc:3243-3462) ---

namespace {
constexpr char ParseCfg_kNetName[] = "microfake-net";

// Large enough that a minCTAs boundary case never also trips the min > max arm of the same condition.
constexpr int ParseCfg_kAmpleMaxCTAs = 64;

class ParseCfg_Scene {
 public:
  ncclConfig_t& config() { return cfg_; }
  const ncclConfig_t& result_config() { return comm_.config(); }
  ncclResult_t Run() { return comm_.RunParse(&cfg_); }

 private:
  ncclConfig_t cfg_ = NCCL_CONFIG_INITIALIZER;
  ConfigComm comm_;
};

// The return code alone cannot tell which field's check fired, so the diagnostic carries the oracle.
void ParseCfg_ExpectRejected(const std::function<void(ncclConfig_t&)>& tweak, const char* warning) {
  ParseCfg_Scene s;
  tweak(s.config());
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] { res = s.Run(); });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_TRUE(LogHas(log, warning)) << "actual log:\n" << log;
}
}  // namespace

TEST_F(InitMicrotest, ParseCommConfig_BadSplitShare_RejectsAndNamesTheField) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.splitShare = 7; },
                          "Invalid config splitShare attribute value 7");
}
TEST_F(InitMicrotest, ParseCommConfig_BadShrinkShare_RejectsAndNamesTheField) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.shrinkShare = 9; },
                          "Invalid config shrinkShare attribute value 9");
}
TEST_F(InitMicrotest, ParseCommConfig_NonPositiveNvlsCTAs_RejectsAndNamesTheField) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.nvlsCTAs = -3; },
                          "Invalid config nvlsCTAs attribute value -3");
}
TEST_F(InitMicrotest, ParseCommConfig_NChannelsPerNetPeerAboveMax_RejectsAndNamesTheField) {
  const std::string warning =
      "Invalid config nChannelsPerNetPeer attribute value " + std::to_string(MAXCHANNELS + 1);
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.nChannelsPerNetPeer = MAXCHANNELS + 1; },
                          warning.c_str());
}
TEST_F(InitMicrotest, ParseCommConfig_ZeroNChannelsPerNetPeer_RejectsAndNamesTheField) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.nChannelsPerNetPeer = 0; },
                          "Invalid config nChannelsPerNetPeer attribute value 0");
}
TEST_F(InitMicrotest, ParseCommConfig_BadNvlinkCentricSched_RejectsAndNamesTheField) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.nvlinkCentricSched = 5; },
                          "Invalid config nvlinkCentricSched attribute value 5");
}
TEST_F(InitMicrotest, ParseCommConfig_GraphUsageModeAboveTwo_RejectsAndNamesTheField) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.graphUsageMode = 3; },
                          "Invalid config graphUsageMode attribute value 3");
}
TEST_F(InitMicrotest, ParseCommConfig_NegativeNumRmaCtx_RejectsAndNamesTheField) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.numRmaCtx = -11; },
                          "Invalid config numRmaCtx attribute value -11");
}
TEST_F(InitMicrotest, ParseCommConfig_BadGraphStreamOrdering_RejectsAndNamesTheField) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.graphStreamOrdering = 13; },
                          "Invalid config graphStreamOrdering attribute value 13");
}

TEST_F(InitMicrotest, ParseCommConfig_ZeroCgaClusterSize_IsAcceptedAndAssigned) {
  ParseCfg_Scene s;
  s.config().cgaClusterSize = 0;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(0, s.result_config().cgaClusterSize);
}
TEST_F(InitMicrotest, ParseCommConfig_ZeroMinCTAsBelowMaxCTAs_IsRejectedAtTheBoundary) {
  const std::string warning =
      "Invalid config min/max channels attribute value 0/" + std::to_string(ParseCfg_kAmpleMaxCTAs);
  ParseCfg_ExpectRejected(
      [](ncclConfig_t& c) {
        c.minCTAs = 0;
        c.maxCTAs = ParseCfg_kAmpleMaxCTAs;
      },
      warning.c_str());
}

// --- minCTAs / maxCTAs set one at a time (NVIDIA/nccl#2256): the unset field is
// NCCL_CONFIG_UNDEF_INT (INT_MIN) and must neither take part in the min > max
// comparison nor fail the <= 0 check; it falls back to its default instead. ---

namespace {
// The warning prints the unset field as NCCL_CONFIG_UNDEF_INT.
std::string ParseCfg_CtaWarning(int minCTAs, int maxCTAs) {
  return "Invalid config min/max channels attribute value " + std::to_string(minCTAs) + "/" +
         std::to_string(maxCTAs);
}
}  // namespace

TEST_F(InitMicrotest, ParseCommConfig_OnlyMinCTAs_IsAcceptedAndMaxDefaultsToMaxChannels) {
  for (const int minCTAs : {1, 4, 32, MAXCHANNELS}) {
    ParseCfg_Scene s;
    s.config().minCTAs = minCTAs;
    EXPECT_EQ(ncclSuccess, s.Run()) << "minCTAs=" << minCTAs;
    EXPECT_EQ(minCTAs, s.result_config().minCTAs);
    EXPECT_EQ(MAXCHANNELS, s.result_config().maxCTAs) << "minCTAs=" << minCTAs;
  }
}
TEST_F(InitMicrotest, ParseCommConfig_OnlyMaxCTAs_IsAcceptedAndMinDefaultsToOne) {
  for (const int maxCTAs : {1, 2, 16, MAXCHANNELS}) {
    ParseCfg_Scene s;
    s.config().maxCTAs = maxCTAs;
    EXPECT_EQ(ncclSuccess, s.Run()) << "maxCTAs=" << maxCTAs;
    EXPECT_EQ(1, s.result_config().minCTAs) << "maxCTAs=" << maxCTAs;
    EXPECT_EQ(maxCTAs, s.result_config().maxCTAs);
  }
}
TEST_F(InitMicrotest, ParseCommConfig_EqualMinAndMaxCTAs_IsAcceptedAndAssigned) {
  ParseCfg_Scene s;
  s.config().minCTAs = 8;
  s.config().maxCTAs = 8;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(8, s.result_config().minCTAs);
  EXPECT_EQ(8, s.result_config().maxCTAs);
}
// The range check does not bound minCTAs by the channel limit; the envConfigOverride
// call at the end of parseCommConfig caps it instead of rejecting the config.
TEST_F(InitMicrotest, ParseCommConfig_OnlyMinCTAsAboveChannelLimit_IsAcceptedAndCapped) {
  ConfigComm c;
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  cfg.minCTAs = MAXCHANNELS + 1;
  const std::string log = CaptureInfoLog([&] { c.RunParse(&cfg); });
  ASSERT_EQ(ncclSuccess, c.result()) << "actual log:\n" << log;
  EXPECT_EQ(MAXCHANNELS, c.config().minCTAs);
  EXPECT_EQ(MAXCHANNELS, c.config().maxCTAs);
  const std::string capped = "minCTAs " + std::to_string(MAXCHANNELS + 1) + " is larger than #channels upper limit";
  EXPECT_TRUE(LogHas(log, capped.c_str())) << "actual log:\n" << log;
  // The min > max clamp would also end at MAXCHANNELS/MAXCHANNELS; it must not be the branch taken.
  EXPECT_FALSE(LogHas(log, "is larger than maxCTAs")) << "actual log:\n" << log;
}
TEST_F(InitMicrotest, ParseCommConfig_OnlyMinCTAsZero_IsRejected) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.minCTAs = 0; },
                          ParseCfg_CtaWarning(0, NCCL_CONFIG_UNDEF_INT).c_str());
}
TEST_F(InitMicrotest, ParseCommConfig_OnlyMinCTAsNegative_IsRejected) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.minCTAs = -4; },
                          ParseCfg_CtaWarning(-4, NCCL_CONFIG_UNDEF_INT).c_str());
}
TEST_F(InitMicrotest, ParseCommConfig_OnlyMaxCTAsZero_IsRejected) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.maxCTAs = 0; },
                          ParseCfg_CtaWarning(NCCL_CONFIG_UNDEF_INT, 0).c_str());
}
TEST_F(InitMicrotest, ParseCommConfig_OnlyMaxCTAsNegative_IsRejected) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.maxCTAs = -4; },
                          ParseCfg_CtaWarning(NCCL_CONFIG_UNDEF_INT, -4).c_str());
}
TEST_F(InitMicrotest, ParseCommConfig_ZeroMaxCTAsWithMinCTAsSet_IsRejected) {
  ParseCfg_ExpectRejected(
      [](ncclConfig_t& c) {
        c.minCTAs = 2;
        c.maxCTAs = 0;
      },
      ParseCfg_CtaWarning(2, 0).c_str());
}
TEST_F(InitMicrotest, ParseCommConfig_ZeroNvlsCTAs_IsRejectedAtTheBoundary) {
  ParseCfg_ExpectRejected([](ncclConfig_t& c) { c.nvlsCTAs = 0; },
                          "Invalid config nvlsCTAs attribute value 0");
}
TEST_F(InitMicrotest, ParseCommConfig_OneNvlsCTA_IsAcceptedAndAssigned) {
  ParseCfg_Scene s;
  s.config().nvlsCTAs = 1;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(1, s.result_config().nvlsCTAs);
}
TEST_F(InitMicrotest, ParseCommConfig_ZeroNumRmaCtx_IsAcceptedAndAssigned) {
  ParseCfg_Scene s;
  s.config().numRmaCtx = 0;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(0, s.result_config().numRmaCtx);
}
TEST_F(InitMicrotest, ParseCommConfig_NChannelsPerNetPeerAtMax_IsAcceptedAndAssigned) {
  ParseCfg_Scene s;
  s.config().nChannelsPerNetPeer = MAXCHANNELS;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(MAXCHANNELS, s.result_config().nChannelsPerNetPeer);
}
TEST_F(InitMicrotest, ParseCommConfig_GraphUsageModeTwo_IsAcceptedAndAssigned) {
  ParseCfg_Scene s;
  s.config().graphUsageMode = 2;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(2, s.result_config().graphUsageMode);
}
TEST_F(InitMicrotest, ParseCommConfig_BinaryFlagsAtTheirBounds_AreAcceptedAndAssignedIndependently) {
  ParseCfg_Scene s;
  s.config().splitShare = 1;
  s.config().shrinkShare = 0;
  s.config().nvlinkCentricSched = 1;
  s.config().graphStreamOrdering = 0;
  s.config().graphUsageMode = 1;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(1, s.result_config().splitShare);
  EXPECT_EQ(0, s.result_config().shrinkShare);
  EXPECT_EQ(1, s.result_config().nvlinkCentricSched);
  EXPECT_EQ(0, s.result_config().graphStreamOrdering);
  EXPECT_EQ(1, s.result_config().graphUsageMode);
}
TEST_F(InitMicrotest, ParseCommConfig_BinaryFlagsAtTheirOtherBound_AreAcceptedAndAssignedIndependently) {
  ParseCfg_Scene s;
  s.config().splitShare = 0;
  s.config().shrinkShare = 1;
  s.config().nvlinkCentricSched = 0;
  s.config().graphStreamOrdering = 1;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(0, s.result_config().splitShare);
  EXPECT_EQ(1, s.result_config().shrinkShare);
  EXPECT_EQ(0, s.result_config().nvlinkCentricSched);
  EXPECT_EQ(1, s.result_config().graphStreamOrdering);
}

// --- version gates: below the gate a field is reset to the initializer default, at the gate it survives ---

TEST_F(InitMicrotest, ParseCommConfig_VersionBelow214_ResetsBlockingToPlatformDefault) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 14, 0) - 1;
  s.config().blocking = 2;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(1, s.result_config().blocking);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionAt214_KeepsBlocking) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 14, 0);
  s.config().blocking = 0;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(0, s.result_config().blocking);
}

TEST_F(InitMicrotest, ParseCommConfig_VersionBelow217_ResetsCgaClusterSizeToPlatformDefault) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 17, 0) - 1;
  s.config().cgaClusterSize = -5;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(4, s.result_config().cgaClusterSize);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionBelow217_ResetsMinCTAsToPlatformDefault) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 17, 0) - 1;
  s.config().minCTAs = 0;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(1, s.result_config().minCTAs);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionBelow217_ResetsMaxCTAsToPlatformDefault) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 17, 0) - 1;
  s.config().maxCTAs = 0;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(MAXCHANNELS, s.result_config().maxCTAs);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionBelow217_DropsNetNameBeforeDefaulting) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 17, 0) - 1;
  s.config().netName = ParseCfg_kNetName;
  s.config().blocking = 0;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(nullptr, s.result_config().netName);
  EXPECT_EQ(0, s.result_config().blocking);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionAt217_KeepsCgaClusterSizeAndCtaBounds) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 17, 0);
  s.config().cgaClusterSize = 3;
  s.config().minCTAs = 2;
  s.config().maxCTAs = 5;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(3, s.result_config().cgaClusterSize);
  EXPECT_EQ(2, s.result_config().minCTAs);
  EXPECT_EQ(5, s.result_config().maxCTAs);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionAt217_KeepsNetName) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 17, 0);
  s.config().netName = ParseCfg_kNetName;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_STREQ(ParseCfg_kNetName, s.result_config().netName);
}

TEST_F(InitMicrotest, ParseCommConfig_VersionBelow225_ResetsTrafficClassToUndefined) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 25, 0) - 1;
  s.config().trafficClass = 42;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, s.result_config().trafficClass);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionAt225_KeepsTrafficClass) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 25, 0);
  s.config().trafficClass = 42;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(42, s.result_config().trafficClass);
}

TEST_F(InitMicrotest, ParseCommConfig_VersionBelow227_ResetsCollnetEnableToPlatformDefault) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 27, 0) - 1;
  s.config().collnetEnable = 2;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(0, s.result_config().collnetEnable);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionBelow227_ResetsCTAPolicyToPlatformDefault) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 27, 0) - 1;
  s.config().CTAPolicy =
      (NCCL_CTA_POLICY_DEFAULT | NCCL_CTA_POLICY_EFFICIENCY | NCCL_CTA_POLICY_ZERO) + 1;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(NCCL_CTA_POLICY_DEFAULT, s.result_config().CTAPolicy);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionBelow227_ResetsShrinkShareToPlatformDefault) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 27, 0) - 1;
  s.config().shrinkShare = 9;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(0, s.result_config().shrinkShare);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionBelow227_ResetsNvlsCTAsToUndefined) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 27, 0) - 1;
  s.config().nvlsCTAs = -3;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, s.result_config().nvlsCTAs);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionAt227_KeepsCollnetShrinkShareAndNvlsCTAs) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 27, 0);
  s.config().collnetEnable = 1;
  s.config().CTAPolicy = NCCL_CTA_POLICY_ZERO;
  s.config().shrinkShare = 0;
  s.config().nvlsCTAs = 6;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(1, s.result_config().collnetEnable);
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, s.result_config().CTAPolicy);
  EXPECT_EQ(0, s.result_config().shrinkShare);
  EXPECT_EQ(6, s.result_config().nvlsCTAs);
}

TEST_F(InitMicrotest, ParseCommConfig_VersionBelow228_ResetsNChannelsPerNetPeerToUndefined) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 28, 0) - 1;
  s.config().nChannelsPerNetPeer = MAXCHANNELS + 1;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, s.result_config().nChannelsPerNetPeer);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionBelow228_ResetsNvlinkCentricSchedToPlatformDefault) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 28, 0) - 1;
  s.config().nvlinkCentricSched = 5;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(0, s.result_config().nvlinkCentricSched);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionAt228_KeepsNChannelsPerNetPeerAndNvlinkCentricSched) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 28, 0);
  s.config().nChannelsPerNetPeer = 7;
  s.config().nvlinkCentricSched = 1;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(7, s.result_config().nChannelsPerNetPeer);
  EXPECT_EQ(1, s.result_config().nvlinkCentricSched);
}

TEST_F(InitMicrotest, ParseCommConfig_VersionBelow229_ResetsGraphUsageModeToPlatformDefault) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 29, 0) - 1;
  s.config().graphUsageMode = 3;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(0, s.result_config().graphUsageMode);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionBelow229_ResetsNumRmaCtxToPlatformDefault) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 29, 0) - 1;
  s.config().numRmaCtx = -11;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(1, s.result_config().numRmaCtx);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionAt229_KeepsGraphUsageModeAndNumRmaCtx) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 29, 0);
  s.config().graphUsageMode = 2;
  s.config().numRmaCtx = 3;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(2, s.result_config().graphUsageMode);
  EXPECT_EQ(3, s.result_config().numRmaCtx);
}

TEST_F(InitMicrotest, ParseCommConfig_VersionBelow230_ResetsMaxP2pPeersToUndefined) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 30, 0) - 1;
  s.config().maxP2pPeers = 0;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, s.result_config().maxP2pPeers);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionAt230_KeepsMaxP2pPeers) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 30, 0);
  s.config().maxP2pPeers = 12;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(12, s.result_config().maxP2pPeers);
}

TEST_F(InitMicrotest, ParseCommConfig_VersionBelow2305_ResetsGraphStreamOrderingToSerialize) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 30, 5) - 1;
  s.config().graphStreamOrdering = 13;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(1, s.result_config().graphStreamOrdering);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionAt2305_KeepsGraphStreamOrdering) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 30, 5);
  s.config().graphStreamOrdering = 0;
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(0, s.result_config().graphStreamOrdering);
}

// --- nvlsHostMode (NCCL 2.31): inert on AMD, but parseCommConfig still validates, defaults and version-gates it ---

TEST_F(InitMicrotest, ParseCommConfig_NvlsHostModeOutsideTheFlagSet_RejectsAndNamesTheField) {
  // An unknown flag, a known flag plus an unknown one, a negative non-default, and every bit but one (not Disable).
  const int kBad[] = {1 << 2, ncclNvlsHostModeDisableTransport | (1 << 3), -1, INT_MAX - 1};
  for (int bad : kBad) {
    SCOPED_TRACE(::testing::Message() << "nvlsHostMode " << bad);
    const std::string warning = "Invalid config nvlsHostMode attribute value " + std::to_string(bad);
    ParseCfg_ExpectRejected([bad](ncclConfig_t& c) { c.nvlsHostMode = bad; }, warning.c_str());
  }
}
TEST_F(InitMicrotest, ParseCommConfig_NvlsHostModeFlagCombinations_AreAcceptedAndAssigned) {
  const int kModes[] = {ncclNvlsHostModeEnable, ncclNvlsHostModeDisableTransport,
                        ncclNvlsHostModeDisableSymmetricMultimem,
                        ncclNvlsHostModeDisableTransport | ncclNvlsHostModeDisableSymmetricMultimem,
                        ncclNvlsHostModeDisable};
  for (int mode : kModes) {
    SCOPED_TRACE(::testing::Message() << "nvlsHostMode " << mode);
    ParseCfg_Scene s;
    s.config().nvlsHostMode = mode;
    EXPECT_EQ(ncclSuccess, s.Run());
    EXPECT_EQ(mode, s.result_config().nvlsHostMode);
  }
}
TEST_F(InitMicrotest, ParseCommConfig_NvlsHostModeUndefined_DefaultsToEnable) {
  ParseCfg_Scene s;  // the initializer leaves both the config and the comm at ncclNvlsHostModeDefault
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(ncclNvlsHostModeEnable, s.result_config().nvlsHostMode);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionBelow231_ResetsNvlsHostModeToEnable) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 31, 0) - 1;
  s.config().nvlsHostMode = 1 << 2;  // rejected at 2.31 and above
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(ncclNvlsHostModeEnable, s.result_config().nvlsHostMode);
}
TEST_F(InitMicrotest, ParseCommConfig_VersionAt231_KeepsNvlsHostMode) {
  ParseCfg_Scene s;
  s.config().version = NCCL_VERSION(2, 31, 0);
  s.config().nvlsHostMode = ncclNvlsHostModeDisableTransport;  // a reset to Enable (0) would change it
  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(ncclNvlsHostModeDisableTransport, s.result_config().nvlsHostMode);
}
// Every collective-path consumer (tuning input, symmetric scheduler, tuning models, buffer registration, the symmetric
// kernels' multimem capability) reads nvlsHostMode only through these two predicates, so this is the one place that
// pins what a parsed mode means to them. On AMD comm->nvlsSupport stays 0, so every mode must then read as disabled.
TEST_F(InitMicrotest, ParseCommConfig_NvlsHostMode_ResolvesToTheTwoNvlsPredicatesCollectivesConsult) {
  struct Case {
    int mode;
    bool transportWhenNvlsSupported;
    bool symmetricMultimemWhenNvlsSupported;
  };
  const Case kCases[] = {
    {ncclNvlsHostModeDefault, true, true},
    {ncclNvlsHostModeEnable, true, true},
    {ncclNvlsHostModeDisableTransport, false, true},
    {ncclNvlsHostModeDisableSymmetricMultimem, true, false},
    {ncclNvlsHostModeDisableTransport | ncclNvlsHostModeDisableSymmetricMultimem, false, false},
    {ncclNvlsHostModeDisable, false, false},
  };
  for (const Case& c : kCases) {
    SCOPED_TRACE(::testing::Message() << "nvlsHostMode " << c.mode);
    ConfigComm cc;
    ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
    cfg.nvlsHostMode = c.mode;
    ASSERT_EQ(ncclSuccess, cc.RunParse(&cfg));

    cc.comm()->nvlsSupport = 1;
    EXPECT_EQ(c.transportWhenNvlsSupported, ncclNvlsTransportEnabled(cc.comm()));
    EXPECT_EQ(c.symmetricMultimemWhenNvlsSupported, ncclNvlsSymmetricMultimemEnabled(cc.comm()));

    cc.comm()->nvlsSupport = 0;
    EXPECT_FALSE(ncclNvlsTransportEnabled(cc.comm())) << "no NVLS hardware: the flag cannot turn the transport on";
    EXPECT_FALSE(ncclNvlsSymmetricMultimemEnabled(cc.comm())) << "no NVLS hardware: the flag cannot turn multimem on";
  }
}

// --- graphStreamOrdering=0 is unsupported with graph mixing and is forced back to 1 (init.cc:3452) ---

TEST_F(InitMicrotest, ParseCommConfig_StreamOrderingZeroWithGraphMixing_WarnsAndForcesSerialize) {
  ParseCfg_Scene s;
  s.config().graphStreamOrdering = 0;
  s.config().graphUsageMode = 2;
  ncclResult_t res = ncclInternalError;
  const std::string log = CaptureInfoLog([&] { res = s.Run(); });
  EXPECT_EQ(ncclSuccess, res);
  EXPECT_EQ(1, s.result_config().graphStreamOrdering);
  EXPECT_EQ(2, s.result_config().graphUsageMode);
  EXPECT_TRUE(LogHas(log, "graphStreamOrdering=0 with graphUsageMode=2")) << "actual log:\n" << log;
}
TEST_F(InitMicrotest, ParseCommConfig_StreamOrderingZeroWithoutGraphMixing_StaysZeroAndIsSilent) {
  ParseCfg_Scene s;
  s.config().graphStreamOrdering = 0;
  s.config().graphUsageMode = 1;
  ncclResult_t res = ncclInternalError;
  const std::string log = CaptureInfoLog([&] { res = s.Run(); });
  EXPECT_EQ(ncclSuccess, res);
  EXPECT_EQ(0, s.result_config().graphStreamOrdering);
  EXPECT_FALSE(LogHas(log, "graphStreamOrdering=0 with graphUsageMode=2")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "Comm config graphStreamOrdering set to 0")) << "actual log:\n" << log;
}
TEST_F(InitMicrotest, ParseCommConfig_GraphMixingWithStreamOrderingOne_StaysOneAndIsSilent) {
  ParseCfg_Scene s;
  s.config().graphStreamOrdering = 1;
  s.config().graphUsageMode = 2;
  ncclResult_t res = ncclInternalError;
  const std::string log = CaptureInfoLog([&] { res = s.Run(); });
  EXPECT_EQ(ncclSuccess, res);
  EXPECT_EQ(1, s.result_config().graphStreamOrdering);
  EXPECT_FALSE(LogHas(log, "graphStreamOrdering=0 with graphUsageMode=2")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "Comm config graphStreamOrdering set to 1")) << "actual log:\n" << log;
}

// --- ncclComputeBuffSizes: the multi-node, chunk-clamp and shared-resource arms ---

namespace {
class BuffSizes_Scene {
 public:
  BuffSizes_Scene() : comm_(new ncclComm{}), sr_(new ncclSharedResources{}) {
    comm_->sharedRes = sr_.get();
    sr_->owner = comm_.get();
  }
  ncclComm* comm() { return comm_.get(); }
  ncclSharedResources* shared() { return sr_.get(); }

 private:
  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclSharedResources> sr_;
};

// One P2P chunk-size arm: the param it reads, a comm shape that selects it, and its default chunk size.
// The NET arm sets isAllNvlink too, so a node-count misread lands on the NVL arm and fails.
struct ChunkArm {
  const char* param;
  int nNodes;
  bool isAllNvlink;
  int defaultSize;
};
constexpr ChunkArm kChunkArms[] = {
    {"P2P_PCI_CHUNKSIZE", 1, false, 1 << 17},
    {"P2P_NVL_CHUNKSIZE", 1, true, 1 << 19},
    {"P2P_NET_CHUNKSIZE", 2, true, 1 << 17},
};

// Sets `param` to `value` (unset when empty) and the other chunk-size params to a decoy, so a misread fails.
ParamMap ChunkSizeParams(const char* param, std::optional<int64_t> value) {
  constexpr int64_t kDecoy = 1 << 14;
  ParamMap params = {{"P2P_PCI_CHUNKSIZE", kDecoy}, {"P2P_NVL_CHUNKSIZE", kDecoy}, {"P2P_NET_CHUNKSIZE", kDecoy}};
  params.erase(param);
  if (value.has_value()) {
    params[param] = *value;
  }
  return params;
}
}  // namespace

TEST_F(InitMicrotest, ComputeBuffSizes_MultiNode_UsesNetChunkSizeNotTheNvlinkOne) {
  BuffSizes_Scene s;
  s.comm()->nNodes = 2;
  s.comm()->isAllNvlink = true;  // would yield the 512 kB NVL size if the node count were misread
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(1 << 17, s.comm()->p2pChunkSize);
}
TEST_F(InitMicrotest, ComputeBuffSizes_SingleNodeAllNvlink_UsesTheNvlinkChunkSize) {
  BuffSizes_Scene s;
  s.comm()->nNodes = 1;
  s.comm()->isAllNvlink = true;
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(1 << 19, s.comm()->p2pChunkSize);
}
TEST_F(InitMicrotest, ComputeBuffSizes_ChunkExceedsSimpleBuffer_ClampsToOneStep) {
  BuffSizes_Scene s;
  s.comm()->nNodes = 1;
  s.comm()->isAllNvlink = false;
  SetParams({{"BUFFSIZE", 1 << 16}, {"P2P_PCI_CHUNKSIZE", 1 << 15}});
  ncclResult_t res = ncclInternalError;
  const std::string log = CaptureInfoLog([&] { res = ncclComputeBuffSizes(s.comm()); });
  EXPECT_EQ(ncclSuccess, res);
  EXPECT_EQ(1 << 16, s.comm()->buffSizes[NCCL_PROTO_SIMPLE]);
  EXPECT_EQ((1 << 16) / NCCL_STEPS, s.comm()->p2pChunkSize);
  EXPECT_EQ((1 << 16) / NCCL_STEPS, s.shared()->tpP2pChunkSize);  // the owner publishes the clamped size
  EXPECT_TRUE(LogHas(log, "P2P require buffer size 262144 is larger than Simple Buffer Size 65536, "
                          "reducing P2P Chunksize to 8192\n"))
      << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "P2P Chunksize set to 8192\n")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "Simple Buffer Size set to 65536\n")) << "actual log:\n" << log;
}
TEST_F(InitMicrotest, ComputeBuffSizes_ChunkFillsSimpleBufferExactly_IsNotReduced) {
  BuffSizes_Scene s;
  s.comm()->nNodes = 1;
  s.comm()->isAllNvlink = false;
  SetParams({{"BUFFSIZE", 1 << 16}, {"P2P_PCI_CHUNKSIZE", (1 << 16) / NCCL_STEPS}});
  const std::string log = CaptureInfoLog([&] { EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm())); });
  EXPECT_EQ((1 << 16) / NCCL_STEPS, s.comm()->p2pChunkSize);
  EXPECT_TRUE(LogHas(log, "P2P Chunksize set to 8192\n")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "reducing P2P Chunksize")) << "actual log:\n" << log;
}
TEST_F(InitMicrotest, ComputeBuffSizes_ChunkFitsSimpleBuffer_IsLeftAlone) {
  BuffSizes_Scene s;
  s.comm()->nNodes = 1;
  s.comm()->isAllNvlink = false;
  SetParams({{"BUFFSIZE", 1 << 22}, {"P2P_PCI_CHUNKSIZE", 1 << 15}});
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(1 << 15, s.comm()->p2pChunkSize);
}
TEST_F(InitMicrotest, ComputeBuffSizes_NotSharedResOwner_CapsToTheSharedChunkSize) {
  BuffSizes_Scene s;
  auto other = std::make_unique<ncclComm>();
  s.shared()->owner = other.get();
  s.shared()->tpP2pChunkSize = 4096;
  s.comm()->nNodes = 1;
  s.comm()->isAllNvlink = false;
  SetParams({{"P2P_PCI_CHUNKSIZE", 1 << 15}});
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(4096, s.comm()->p2pChunkSize);
  EXPECT_EQ(4096, s.shared()->tpP2pChunkSize);
}
TEST_F(InitMicrotest, ComputeBuffSizes_NotSharedResOwnerWithLargerShared_KeepsItsOwnChunkSize) {
  BuffSizes_Scene s;
  auto other = std::make_unique<ncclComm>();
  s.shared()->owner = other.get();
  s.shared()->tpP2pChunkSize = 1 << 20;
  s.comm()->nNodes = 1;
  s.comm()->isAllNvlink = false;
  SetParams({{"P2P_PCI_CHUNKSIZE", 1 << 15}});
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(1 << 15, s.comm()->p2pChunkSize);
  EXPECT_EQ(1 << 20, s.shared()->tpP2pChunkSize);
}

// --- ncclComputeBuffSizes: the `> 0` check sends a chunk-size param of 0, -1 or unset (-2) to the arm's default ---

TEST_F(InitMicrotest, ComputeBuffSizes_NonPositiveChunkSize_FallsBackToTheDefault) {
  constexpr std::optional<int64_t> kNonPositiveChunkSizes[] = {0, -1, std::nullopt};
  g_rcclSetP2pNetChunkSizeValue = RCCL_VALUE_INVALID;  // what a set NCCL_P2P_NET_CHUNKSIZE or an untuned arch reports
  for (const ChunkArm& arm : kChunkArms) {
    for (std::optional<int64_t> value : kNonPositiveChunkSizes) {
      BuffSizes_Scene s;
      s.comm()->nNodes = arm.nNodes;
      s.comm()->isAllNvlink = arm.isAllNvlink;
      SetParams(ChunkSizeParams(arm.param, value));
      EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
      EXPECT_EQ(arm.defaultSize, s.comm()->p2pChunkSize)
          << "NCCL_" << arm.param << "=" << (value.has_value() ? std::to_string(*value) : "unset");
    }
  }
}
TEST_F(InitMicrotest, ComputeBuffSizes_PositiveUserChunkSize_IsHonoredExactly) {
  g_rcclSetP2pNetChunkSizeValue = RCCL_VALUE_INVALID;
  for (const ChunkArm& arm : kChunkArms) {
    BuffSizes_Scene s;
    s.comm()->nNodes = arm.nNodes;
    s.comm()->isAllNvlink = arm.isAllNvlink;
    SetParams(ChunkSizeParams(arm.param, 3 << 14));
    EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
    EXPECT_EQ(3 << 14, s.comm()->p2pChunkSize) << "NCCL_" << arm.param;
  }
}
TEST_F(InitMicrotest, ComputeBuffSizes_MultiNodeArchDefault_TakesRcclNetChunkSize) {
  g_rcclSetP2pNetChunkSizeValue = 1 << 18;
  BuffSizes_Scene s;
  s.comm()->nNodes = 2;
  s.comm()->isAllNvlink = true;
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(1 << 18, s.comm()->p2pChunkSize);
}
TEST_F(InitMicrotest, ComputeBuffSizes_ValidRcclNetChunkSize_WinsOverTheNetParam) {
  // rcclSetP2pNetChunkSize reads the raw environment, so a param set through the env plugin can meet a valid size.
  g_rcclSetP2pNetChunkSizeValue = 1 << 18;
  BuffSizes_Scene s;
  s.comm()->nNodes = 2;
  s.comm()->isAllNvlink = true;
  SetParams(ChunkSizeParams("P2P_NET_CHUNKSIZE", 3 << 14));
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(1 << 18, s.comm()->p2pChunkSize);
}
TEST_F(InitMicrotest, ComputeBuffSizes_ArmHostWithHighCompCap_KeepsTheNetChunkSizeUnscaled) {
  // AMD compCap values overlap NVIDIA's GBx/Rubin ranges (gfx1250 is 125), so that scaling is compiled out.
  g_rcclSetP2pNetChunkSizeValue = RCCL_VALUE_INVALID;
  for (bool userSet : {false, true}) {
    BuffSizes_Scene s;
    s.comm()->nNodes = 2;
    s.comm()->isAllNvlink = true;
    s.comm()->cpuArch = NCCL_TOPO_CPU_ARCH_ARM;
    s.comm()->minCompCap = 125;
    SetParams(ChunkSizeParams("P2P_NET_CHUNKSIZE", userSet ? std::optional<int64_t>{3 << 14} : std::nullopt));
    EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
    EXPECT_EQ(userSet ? 3 << 14 : 1 << 17, s.comm()->p2pChunkSize) << "NCCL_P2P_NET_CHUNKSIZE set: " << userSet;
  }
}

// --- ncclComputeBuffSizes: the collective LL128 scaling (rcclScaleCollLl128BuffSize) and its shared-parent override ---

namespace {
// The rcclScaleCollLl128BuffSize fake multiplies buffSizes[NCCL_PROTO_LL128] by this factor.
struct ScopedLl128ScaleFake {
  explicit ScopedLl128ScaleFake(int factor) {
    g_rcclScaleCollLl128BuffSizeCalls = 0;
    g_rcclScaleCollLl128BuffSizeFactor = factor;
  }
  ~ScopedLl128ScaleFake() {
    g_rcclScaleCollLl128BuffSizeCalls = 0;
    g_rcclScaleCollLl128BuffSizeFactor = 1;
  }
};
}  // namespace

TEST_F(InitMicrotest, ComputeBuffSizes_DefaultLl128_ScalesTheCollectiveBufferOnly) {
  ScopedLl128ScaleFake scale(4);
  BuffSizes_Scene s;
  s.comm()->nNodes = 2;
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(1, g_rcclScaleCollLl128BuffSizeCalls);
  ASSERT_GT(s.comm()->p2pLl128BuffSize, 0);
  EXPECT_EQ(4 * s.comm()->p2pLl128BuffSize, s.comm()->buffSizes[NCCL_PROTO_LL128])
      << "send/recv must keep the unscaled size: it is read before the scaling";
}
TEST_F(InitMicrotest, ComputeBuffSizes_UserLl128BuffSize_SkipsTheScaling) {
  ScopedLl128ScaleFake scale(4);
  BuffSizes_Scene s;
  s.comm()->nNodes = 2;
  SetParams({{"LL128_BUFFSIZE", 1 << 20}});
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(0, g_rcclScaleCollLl128BuffSizeCalls) << "NCCL_LL128_BUFFSIZE turns the scaling off";
  EXPECT_EQ(1 << 20, s.comm()->buffSizes[NCCL_PROTO_LL128]);
  EXPECT_EQ(1 << 20, s.comm()->p2pLl128BuffSize);
}
namespace {
// peerInfo for nRanks ranks; shared[r] is rank r's sharedLl128BuffSize (send/recv size: 448 KiB when nonzero).
std::vector<ncclPeerInfo> SharedLl128Peers(const std::vector<int>& shared) {
  std::vector<ncclPeerInfo> peers(shared.size() + 1);  // + the CollNet root slot, as in initTransportsRank
  for (size_t r = 0; r < shared.size(); r++) {
    peers[r].sharedLl128BuffSize = shared[r];
    peers[r].sharedP2pLl128BuffSize = shared[r] > 0 ? 448 << 10 : 0;
  }
  return peers;
}
}  // namespace

TEST_F(InitMicrotest, ComputeBuffSizes_RankSharingAProxy_TakesItsLl128Sizes) {
  // The rank's proxy, shared with its parent, sized and strides its LL128 net buffers with the parent's sizes.
  for (int ownFactor : {1, 4}) {
    for (int sharedFactor : {1, 4}) {
      ScopedLl128ScaleFake scale(ownFactor);
      BuffSizes_Scene s;
      s.comm()->nNodes = 2;
      s.comm()->nRanks = 2;
      s.comm()->rank = 0;
      auto peers = SharedLl128Peers({sharedFactor * (448 << 10), sharedFactor * (448 << 10)});
      s.comm()->peerInfo = peers.data();
      EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
      EXPECT_EQ(sharedFactor * (448 << 10), s.comm()->buffSizes[NCCL_PROTO_LL128])
          << "shared x" << sharedFactor << ", own x" << ownFactor;
      EXPECT_EQ(448 << 10, s.comm()->p2pLl128BuffSize) << "shared x" << sharedFactor << ", own x" << ownFactor;
    }
  }
}
TEST_F(InitMicrotest, ComputeBuffSizes_GrowNewRank_AdoptsTheExistingRanksLl128Sizes) {
  // ncclCommGrow 1x8 -> 2x8: existing ranks share the old comm's unscaled proxy, new ranks have no parent and would
  // scale; they must match or the ranks pick different algorithms (rcclUpdateRemoteFlushAlgoProto reads buffSizes).
  ScopedLl128ScaleFake scale(4);
  BuffSizes_Scene s;
  s.comm()->nNodes = 2;
  s.comm()->nRanks = 4;
  s.comm()->rank = 3;
  auto peers = SharedLl128Peers({0, 448 << 10, 448 << 10, 0});
  s.comm()->peerInfo = peers.data();
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(448 << 10, s.comm()->buffSizes[NCCL_PROTO_LL128]);
  EXPECT_EQ(448 << 10, s.comm()->p2pLl128BuffSize);
}
TEST_F(InitMicrotest, ComputeBuffSizes_OwnSharedSizeWinsOverLowerRanks) {
  ScopedLl128ScaleFake scale(1);
  BuffSizes_Scene s;
  s.comm()->nNodes = 2;
  s.comm()->nRanks = 2;
  s.comm()->rank = 1;
  auto peers = SharedLl128Peers({448 << 10, 4 * (448 << 10)});
  s.comm()->peerInfo = peers.data();
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  EXPECT_EQ(4 * (448 << 10), s.comm()->buffSizes[NCCL_PROTO_LL128]) << "this rank's own proxy sizes";
}
TEST_F(InitMicrotest, ComputeBuffSizes_NoRankShares_KeepsItsOwnLl128Sizes) {
  ScopedLl128ScaleFake scale(4);
  BuffSizes_Scene s;
  s.comm()->nNodes = 2;
  s.comm()->nRanks = 2;
  s.comm()->rank = 0;
  auto peers = SharedLl128Peers({0, 0});
  s.comm()->peerInfo = peers.data();
  EXPECT_EQ(ncclSuccess, ncclComputeBuffSizes(s.comm()));
  ASSERT_GT(s.comm()->p2pLl128BuffSize, 0);
  EXPECT_EQ(4 * s.comm()->p2pLl128BuffSize, s.comm()->buffSizes[NCCL_PROTO_LL128]);
}

// --- fillInfo: the AMD SMI UALoE/MNNVL fabric probe (init.cc:1200-1219) ---

namespace {
constexpr uint32_t FillInfo_kFabricDeviceIndex = 3;

void FillInfo_FillFabricInfo(struct amdsmiFabricDeviceInfo* info) {
  info->fabricSupported = true;
  info->acceleratorId = 11;
  info->bandwidth = 400000;
  info->latency = 250;
  info->ppodSize = 8;
  info->cliqueId = 5;
  info->vpodSize = 4;
  for (std::size_t i = 0; i < sizeof(info->clusterUuid); ++i) {
    info->clusterUuid[i] = static_cast<uint8_t>(i + 1);
  }
}

void FillInfo_ReadUuidHalves(const struct amdsmiFabricDeviceInfo& info, uint64_t* lo, uint64_t* hi) {
  std::memcpy(lo, info.clusterUuid, sizeof(*lo));
  std::memcpy(hi, info.clusterUuid + sizeof(*lo), sizeof(*hi));
}

ncclResult_t FillInfo_RunWithAmdFabricHooks(FillInfoComm* c, ncclPeerInfo* info, bool fabricHandleSupport) {
  ScopedHook attr(g_hipDeviceGetAttribute, [fabricHandleSupport](int* pi, hipDeviceAttribute_t, int) {
    if (pi) *pi = fabricHandleSupport ? 1 : 0;
    return hipSuccess;
  });
  ScopedHook index(g_amdSmiGetDeviceIndexByPciBusId, [](const char*, uint32_t* out) {
    *out = FillInfo_kFabricDeviceIndex;
    return ncclSuccess;
  });
  ScopedHook fabric(g_amdSmiGetFabricDeviceInfo,
                    [](uint32_t, struct amdsmiFabricDeviceInfo* out) {
                      FillInfo_FillFabricInfo(out);
                      return ncclSuccess;
                    });
  return fillInfo(c->get(), info, 0);
}

void FillInfo_ExpectBaseFabricValues(const ncclPeerInfo& info) {
  EXPECT_EQ(5u, info.fabricInfo.cliqueId);
  uint64_t uuid0 = 0, uuid1 = 0;
  FillInfo_ReadUuidHalves(info.fabricInfo, &uuid0, &uuid1);
  EXPECT_EQ(0x0807060504030201ull, uuid0);
  EXPECT_EQ(0x100f0e0d0c0b0a09ull, uuid1);
}

std::string FillInfo_RunCapturingInfo(FillInfoComm* c, ncclPeerInfo* info, ncclResult_t* result) {
  ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
  return RcclUnitTesting::CaptureLog([&] { *result = fillInfo(c->get(), info, 0); });
}
}  // namespace

TEST_F(InitMicrotest, FillInfo_NoAmdSmiFabricDevice_SkipsTheProbeAndLeavesFabricInfoAlone) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  ncclPeerInfo info{};
  info.fabricInfo.fabricSupported = true;
  std::string probedBusId = "not-probed";
  ScopedHook index(g_amdSmiGetDeviceIndexByPciBusId, [&](const char* busId, uint32_t* out) {
    probedBusId = busId;
    *out = static_cast<uint32_t>(-1);
    return ncclSuccess;
  });
  ScopedHook fabric(g_amdSmiGetFabricDeviceInfo,
                    [](uint32_t, struct amdsmiFabricDeviceInfo*) { return ncclSuccess; });
  EXPECT_EQ(ncclSuccess, fillInfo(c.get(), &info, 0));
  EXPECT_EQ(1, index.calls);
  EXPECT_EQ(0, fabric.calls);
  EXPECT_TRUE(info.fabricInfo.fabricSupported);
  char expected[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
  ASSERT_EQ(ncclSuccess, int64ToBusId(info.busId, expected));
  EXPECT_EQ(std::string(expected), probedBusId);
}

TEST_F(InitMicrotest, FillInfo_FabricDeviceWithoutFabricSupport_ClearsTheFlagAndLogsNothing) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  g_pciComputePartition = "CPX";  // makes fillInfo emit the MLOPart line, anchoring the log capture
  ncclPeerInfo info{};
  info.fabricInfo.fabricSupported = true;
  uint32_t handedIndex = 0;
  ScopedHook index(g_amdSmiGetDeviceIndexByPciBusId, [](const char*, uint32_t* out) {
    *out = FillInfo_kFabricDeviceIndex;
    return ncclSuccess;
  });
  ScopedHook fabric(g_amdSmiGetFabricDeviceInfo,
                    [&](uint32_t deviceIndex, struct amdsmiFabricDeviceInfo*) {
                      handedIndex = deviceIndex;
                      return ncclSuccess;
                    });
  ncclResult_t res = ncclInternalError;
  const std::string log = FillInfo_RunCapturingInfo(&c, &info, &res);
  EXPECT_EQ(ncclSuccess, res);
  EXPECT_EQ(1, fabric.calls);
  EXPECT_EQ(FillInfo_kFabricDeviceIndex, handedIndex);
  EXPECT_FALSE(info.fabricInfo.fabricSupported);
  EXPECT_FALSE(LogHas(log, "UALoE-enabled")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "MLOPart: physical device")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, FillInfo_FabricSupported_LogsTopologyWithBothUuidHalves) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  ncclPeerInfo info{};
  ScopedHook index(g_amdSmiGetDeviceIndexByPciBusId, [](const char*, uint32_t* out) {
    *out = FillInfo_kFabricDeviceIndex;
    return ncclSuccess;
  });
  ScopedHook fabric(g_amdSmiGetFabricDeviceInfo,
                    [](uint32_t, struct amdsmiFabricDeviceInfo* out) {
                      FillInfo_FillFabricInfo(out);
                      return ncclSuccess;
                    });
  ncclResult_t res = ncclInternalError;
  const std::string log = FillInfo_RunCapturingInfo(&c, &info, &res);
  EXPECT_EQ(ncclSuccess, res);
  EXPECT_TRUE(info.fabricInfo.fabricSupported);
  EXPECT_EQ(11u, info.fabricInfo.acceleratorId);
  EXPECT_TRUE(LogHas(log, "UALoE-enabled (aka MNNVL) device busId 0x11000")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "acceleratorId 11 bandwidth 400000 Mb/s latency 250 ns")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "UUID 807060504030201.100f0e0d0c0b0a09")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "ppodSize 8 cliqueId 5 clique size 4")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, FillInfo_AmdMnnvlCliqueOverride_AppliesForEligibleRank) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  SetParams({{"MNNVL_ENABLE", 2}, {"MNNVL_CLIQUE_ID", 101}});
  g_cuMemEnable = [] { return 1; };
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, FillInfo_RunWithAmdFabricHooks(&c, &info, /*fabricHandleSupport=*/true));
  EXPECT_EQ(101u, info.fabricInfo.cliqueId);
}

TEST_F(InitMicrotest, FillInfo_AmdMnnvlUuidOverride_AppliesForEligibleRank) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  constexpr uint64_t kUuidOverride = 0x12345678u;
  SetParams({{"MNNVL_ENABLE", 2}, {"MNNVL_UUID", static_cast<int64_t>(kUuidOverride)}});
  g_cuMemEnable = [] { return 1; };
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, FillInfo_RunWithAmdFabricHooks(&c, &info, /*fabricHandleSupport=*/true));
  uint64_t uuid0 = 0, uuid1 = 0;
  FillInfo_ReadUuidHalves(info.fabricInfo, &uuid0, &uuid1);
  EXPECT_EQ(kUuidOverride, uuid0);
  EXPECT_EQ(kUuidOverride, uuid1);
}

TEST_F(InitMicrotest, FillInfo_AmdMnnvlEnvOverride_DisabledMnnvlKeepsFabricValues) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  constexpr uint64_t kUuidOverride = 0xabcdefu;
  SetParams({{"MNNVL_ENABLE", 0}, {"MNNVL_CLIQUE_ID", 101}, {"MNNVL_UUID", static_cast<int64_t>(kUuidOverride)}});
  g_cuMemEnable = [] { return 1; };
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, FillInfo_RunWithAmdFabricHooks(&c, &info, /*fabricHandleSupport=*/true));
  FillInfo_ExpectBaseFabricValues(info);
}

TEST_F(InitMicrotest, FillInfo_AmdMnnvlEnvOverride_CuMemDisabledKeepsFabricValues) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  constexpr uint64_t kUuidOverride = 0xabcdefu;
  SetParams({{"MNNVL_ENABLE", 2}, {"MNNVL_CLIQUE_ID", 101}, {"MNNVL_UUID", static_cast<int64_t>(kUuidOverride)}});
  g_cuMemEnable = [] { return 0; };
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, FillInfo_RunWithAmdFabricHooks(&c, &info, /*fabricHandleSupport=*/true));
  FillInfo_ExpectBaseFabricValues(info);
}

TEST_F(InitMicrotest, FillInfo_AmdMnnvlEnvOverride_NoFabricHandleSupportKeepsFabricValues) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  constexpr uint64_t kUuidOverride = 0xabcdefu;
  SetParams({{"MNNVL_ENABLE", 2}, {"MNNVL_CLIQUE_ID", 101}, {"MNNVL_UUID", static_cast<int64_t>(kUuidOverride)}});
  g_cuMemEnable = [] { return 1; };
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, FillInfo_RunWithAmdFabricHooks(&c, &info, /*fabricHandleSupport=*/false));
  FillInfo_ExpectBaseFabricValues(info);
}

TEST_F(InitMicrotest, FillInfo_AmdMnnvlCliqueOverride_NegativeTwoKeepsFabricValues) {
  FillInfoComm c;
  c.get()->busId = kPhysGpuBusId;
  SetParams({{"MNNVL_ENABLE", 2}, {"MNNVL_CLIQUE_ID", -2}});
  g_cuMemEnable = [] { return 1; };
  ncclPeerInfo info{};
  EXPECT_EQ(ncclSuccess, FillInfo_RunWithAmdFabricHooks(&c, &info, /*fabricHandleSupport=*/true));
  EXPECT_EQ(5u, info.fabricInfo.cliqueId);
}

// rcclP2pBlocked: comm->p2pBlocked (some same-host pair blocked) and comm->p2pAllBlocked (every one) from
// every rank's AllGather1 info.
namespace {
std::vector<ncclPeerInfo> P2pBlockedPeers(int n) {
  std::vector<ncclPeerInfo> peers(n);
  for (int r = 0; r < n; r++) {
    peers[r].hostHash = 1;
    peers[r].pidHash = r + 1;
    peers[r].busId = 0x1000 * (r + 1);
    peers[r].hasIpcExport = true;
  }
  return peers;
}

// "none", "some" or "all".
std::string P2pBlocked(const std::vector<ncclPeerInfo>& peers) {
  bool some = true, all = true;
  rcclP2pBlocked(peers.data(), static_cast<int>(peers.size()), &some, &all);
  if (all && !some) return "all without some";
  return all ? "all" : some ? "some" : "none";
}
}  // namespace

TEST(InitP2pBlockedMicrotest, ExportAndPeerAccessEverywhereIsNotBlocked) {
  EXPECT_EQ("none", P2pBlocked(P2pBlockedPeers(4)));
}

TEST(InitP2pBlockedMicrotest, NoExportBlocksOnlyWithAnotherProcessOnTheHost) {
  auto peers = P2pBlockedPeers(2);
  peers[1].hasIpcExport = false;
  EXPECT_EQ("all", P2pBlocked(peers));

  peers[0].pidHash = peers[1].pidHash;
  EXPECT_EQ("none", P2pBlocked(peers));

  peers[0].pidHash = 1;
  peers[0].hostHash = 2;
  EXPECT_EQ("none", P2pBlocked(peers));
}

TEST(InitP2pBlockedMicrotest, NoExportOnOneOfSeveralProcessesBlocksSome) {
  auto peers = P2pBlockedPeers(4);
  peers[3].hasIpcExport = false;
  EXPECT_EQ("some", P2pBlocked(peers));

  for (auto& p : peers) p.hasIpcExport = false;
  EXPECT_EQ("all", P2pBlocked(peers));
}

TEST(InitP2pBlockedMicrotest, NoPeerAccessBetweenRanksBlocksEvenInOneProcess) {
  auto peers = P2pBlockedPeers(3);
  for (auto& p : peers) p.pidHash = 1;
  peers[2].nPeerAccessBusIds = 1;
  peers[2].peerAccessBusIds[0] = 0x9000;  // a GPU outside the comm
  EXPECT_EQ("none", P2pBlocked(peers));

  peers[2].peerAccessBusIds[0] = peers[0].busId;
  EXPECT_EQ("some", P2pBlocked(peers));

  peers[0].hostHash = 2;
  EXPECT_EQ("none", P2pBlocked(peers));
}

TEST(InitP2pBlockedMicrotest, NoPeerAccessAnywhereBlocksAll) {
  auto peers = P2pBlockedPeers(4);
  for (auto& p : peers) p.nPeerAccessBusIds = -1;
  EXPECT_EQ("all", P2pBlocked(peers));
}

TEST(InitP2pBlockedMicrotest, ReachableListBlocksTheGpusNotListed) {
  auto peers = P2pBlockedPeers(3);
  for (auto& p : peers) p.pidHash = 1;
  peers[2].peerAccessListsReachable = true;
  peers[2].nPeerAccessBusIds = 1;
  peers[2].peerAccessBusIds[0] = peers[1].busId;
  EXPECT_EQ("some", P2pBlocked(peers));

  peers[2].peerAccessBusIds[0] = 0x9000;
  peers[1].peerAccessListsReachable = true;
  peers[0].peerAccessListsReachable = true;  // none listed: no access to any GPU
  EXPECT_EQ("all", P2pBlocked(peers));
}

// A peer from another build (rejected later, by the version check) can carry any count: only the list itself is read.
TEST(InitP2pBlockedMicrotest, PeerAccessCountBeyondTheListIsBounded) {
  ncclPeerInfo info{};
  constexpr size_t kPastList = offsetof(ncclPeerInfo, peerAccessBusIds) + sizeof(info.peerAccessBusIds);
  static_assert(kPastList + sizeof(int64_t) <= sizeof(ncclPeerInfo), "peerAccessBusIds is not the last field");
  info.nPeerAccessBusIds = RCCL_MAX_PEER_ACCESS_LIST + 1;
  const int64_t past = 0x5000;  // what an unbounded loop reads as entry RCCL_MAX_PEER_ACCESS_LIST
  std::memcpy(reinterpret_cast<unsigned char*>(&info) + kPastList, &past, sizeof(past));
  EXPECT_FALSE(rcclListsNoPeerAccess(&info, 0x5000));
  info.peerAccessBusIds[RCCL_MAX_PEER_ACCESS_LIST - 1] = 0x5000;
  EXPECT_TRUE(rcclListsNoPeerAccess(&info, 0x5000));
}

TEST(InitP2pBlockedMicrotest, OnlyPairsThatShareShmDevCount) {
  auto peers = P2pBlockedPeers(2);
  peers[1].hasIpcExport = false;
  peers[1].shmDev = peers[0].shmDev + 1;  // a different container: SHM routes it, not P2P
  EXPECT_EQ("none", P2pBlocked(peers));
}

// Comm teardown / lifecycle (init.cc:453-4100): commFree, setCommAbortFlags, destroy/finalize/revoke/abort.

namespace {

// commFree() ends in free(comm), so the comm must be malloc-backed exactly like production.
void Teardown_MakeFreeableComm(ncclComm** comm, uint32_t* abortFlag, int* abortRefCount) {
  InstallCommAllocSuccess();
  *comm = nullptr;
  ASSERT_EQ(ncclSuccess, ncclCalloc(comm, 1));
  ASSERT_EQ(ncclSuccess, commAlloc(*comm, /*parent=*/nullptr, /*ndev=*/8, /*rank=*/0));
  (*comm)->abortFlag = abortFlag;
  (*comm)->abortFlagRefCount = abortRefCount;
}

struct Teardown_DtorNode {
  struct ncclDestructor base;
  int id;
  std::vector<int>* log;
  ncclResult_t result;
};

ncclResult_t Teardown_RecordingDtor(struct ncclDestructor* me) {
  auto* node = reinterpret_cast<Teardown_DtorNode*>(me);
  node->log->push_back(node->id);
  return node->result;
}

// The destructor chain runs after the task-queue drain, so it is where "were the queues emptied?" is observable.
ncclResult_t Teardown_LogTaskQueueState(struct ncclDestructor* me) {
  auto* node = reinterpret_cast<Teardown_DtorNode*>(me);
  node->log->push_back(ncclIntruQueueEmpty(&me->comm->suspendTaskQueue) ? 1 : 0);
  node->log->push_back(ncclIntruQueueEmpty(&me->comm->resumeTaskQueue) ? 1 : 0);
  return ncclSuccess;
}

void Teardown_ChainDtors(Teardown_DtorNode* nodes, int n, std::vector<int>* log) {
  for (int i = 0; i < n; ++i) {
    nodes[i].base.fn = Teardown_RecordingDtor;
    nodes[i].base.next = (i + 1 < n) ? &nodes[i + 1].base : nullptr;
    nodes[i].log = log;
    nodes[i].result = ncclSuccess;
  }
}

}  // namespace

TEST_F(InitMicrotest, CommFree_DestructorChain_RunsEveryNodeHeadToTail) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));

  std::vector<int> ran;
  Teardown_DtorNode nodes[3]{};
  Teardown_ChainDtors(nodes, 3, &ran);
  nodes[0].id = 11;
  nodes[1].id = 22;
  nodes[2].id = 33;
  comm->destructorHead = &nodes[0].base;

  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(std::vector<int>({11, 22, 33}), ran);
}

TEST_F(InitMicrotest, CommFree_DestructorFails_PropagatesErrorAndFinishesCleanup) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));

  std::vector<int> ran;
  Teardown_DtorNode nodes[2]{};
  Teardown_ChainDtors(nodes, 2, &ran);
  nodes[0].id = 44;
  nodes[0].result = ncclSystemError;
  nodes[1].id = 55;
  comm->destructorHead = &nodes[0].base;

  EXPECT_EQ(ncclSystemError, commFree(comm));
  EXPECT_EQ(std::vector<int>({44, 55}), ran);
}

TEST_F(InitMicrotest, CommFree_SharedAbortFlagReference_DecrementsRefCountByOne) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 3;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));

  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(2, abortRef);
  EXPECT_EQ(0u, abortFlag);
}

TEST_F(InitMicrotest, CommFree_LastAbortFlagReference_ReleasesFlagStorage) {
  ncclComm* comm = nullptr;
  auto* abortFlag = static_cast<uint32_t*>(::calloc(1, sizeof(uint32_t)));
  auto* abortRefCount = static_cast<int*>(::malloc(sizeof(int)));
  *abortRefCount = 1;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, abortFlag, abortRefCount));
  comm->abortFlagDev = static_cast<uint32_t*>(::calloc(1, sizeof(uint32_t)));

  std::vector<void*> released;
  {
    ScopedHook microFree(g_microFree, [&](void* p) {
      released.push_back(p);
      ::free(p);
    });
    EXPECT_EQ(ncclSuccess, commFree(comm));
  }
  EXPECT_EQ(1, std::count(released.begin(), released.end(), static_cast<void*>(abortFlag)));
  EXPECT_EQ(1, std::count(released.begin(), released.end(), static_cast<void*>(abortRefCount)));
}

TEST_F(InitMicrotest, CommFree_AbortFlagSet_ReportsAbortCompletion) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 1;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));

  ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
  const std::string log = RcclUnitTesting::CaptureLog([&] { EXPECT_EQ(ncclSuccess, commFree(comm)); });
  EXPECT_TRUE(LogHas(log, "- Abort COMPLETE")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "- Destroy COMPLETE")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, CommFree_AbortFlagClear_ReportsDestroyCompletion) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));

  ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
  const std::string log = RcclUnitTesting::CaptureLog([&] { EXPECT_EQ(ncclSuccess, commFree(comm)); });
  EXPECT_TRUE(LogHas(log, "- Destroy COMPLETE")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "- Abort COMPLETE")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, CommFree_PendingSuspendAndResumeTasks_DrainsBothQueues) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));

  const int kSuspendTasks = 3;
  const int kResumeTasks = 2;
  for (int i = 0; i < kSuspendTasks; ++i) {
    ncclIntruQueueEnqueue(&comm->suspendTaskQueue,
                          static_cast<ncclMemManagerTask*>(::calloc(1, sizeof(ncclMemManagerTask))));
  }
  for (int i = 0; i < kResumeTasks; ++i) {
    ncclIntruQueueEnqueue(&comm->resumeTaskQueue,
                          static_cast<ncclMemManagerTask*>(::calloc(1, sizeof(ncclMemManagerTask))));
  }

  std::vector<int> emptied;
  Teardown_DtorNode probe{};
  probe.base.fn = Teardown_LogTaskQueueState;
  probe.base.comm = comm;
  probe.log = &emptied;
  comm->destructorHead = &probe.base;

  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(std::vector<int>({1, 1}), emptied);
}

TEST_F(InitMicrotest, CommFree_NodeRanksTable_FreesEveryNodeEntry) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));

  const int kNodes = 3;
  comm->nNodes = kNodes;
  comm->nodeRanks = static_cast<ncclNodeRanks*>(::calloc(kNodes, sizeof(ncclNodeRanks)));
  ncclNodeRanks* const table = comm->nodeRanks;
  void* perNode[kNodes];
  for (int n = 0; n < kNodes; ++n) {
    table[n].localRankToRank = static_cast<int*>(::calloc(4, sizeof(int)));
    perNode[n] = table[n].localRankToRank;
  }

  std::vector<void*> released;
  {
    ScopedHook microFree(g_microFree, [&](void* p) {
      released.push_back(p);
      ::free(p);
    });
    EXPECT_EQ(ncclSuccess, commFree(comm));
  }
  for (int n = 0; n < kNodes; ++n) {
    EXPECT_EQ(1, std::count(released.begin(), released.end(), perNode[n])) << "node " << n;
  }
  EXPECT_EQ(1, std::count(released.begin(), released.end(), static_cast<void*>(table)));
}

// --- commDestroySync / commCleanup / commReclaim and the public entry points ---
namespace {

// Magic-valid heap comm for tests that stop before commFree; Teardown_MakeFreeableComm is the malloc-backed one.
class Teardown_LifecycleComm {
 public:
  explicit Teardown_LifecycleComm(int cudaDev = 1, int rank = 0)
      : comm_(new ncclComm{}), sharedRes_(new ncclSharedResources{}) {
    comm_->startMagic = comm_->endMagic = NCCL_MAGIC;
    comm_->abortFlag = &abortFlag_;
    comm_->abortFlagDev = &abortFlagDev_;
    comm_->childAbortFlag = &childAbortFlag_;
    comm_->childAbortFlagDev = &childAbortFlagDev_;
    comm_->cudaDev = cudaDev;
    comm_->rank = rank;
    comm_->nRanks = 2;
    comm_->localRank = 0;
    comm_->localRanks = 1;
    localRankToRank_[0] = rank;
    comm_->localRankToRank = localRankToRank_;
    peerInfo_[rank].hostHash = 1;
    comm_->peerInfo = peerInfo_;
    comm_->busId = 0x1000 + rank;
    comm_->config.blocking = 1;
    comm_->initState = ncclSuccess;
    comm_->sharedRes = sharedRes_.get();
  }
  ncclComm* get() { return comm_.get(); }
  uint32_t abortFlag() const { return abortFlag_; }
  uint32_t abortFlagDev() const { return abortFlagDev_; }
  uint32_t childAbortFlag() const { return childAbortFlag_; }
  uint32_t childAbortFlagDev() const { return childAbortFlagDev_; }

 private:
  uint32_t abortFlag_ = 0;
  uint32_t abortFlagDev_ = 0;
  uint32_t childAbortFlag_ = 0;
  uint32_t childAbortFlagDev_ = 0;
  int localRankToRank_[1] = {};
  ncclPeerInfo peerInfo_[2] = {};
  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclSharedResources> sharedRes_;
};

// The callback drain exchanges the stream-capture mode; the hip fake fails that by default.
void Teardown_AllowStreamCaptureExchange() { g_hipAsyncOpsResult = hipSuccess; }

ncclResult_t Teardown_RunDestroySync(ncclComm* comm) {
  ncclCommFinalizeAsyncJob job{};
  job.comm = comm;
  return commDestroySync(reinterpret_cast<ncclAsyncJob*>(&job));
}

ncclResult_t Teardown_RunReclaim(ncclComm* comm) {
  ncclCommFinalizeAsyncJob job{};
  job.comm = comm;
  return commReclaim(reinterpret_cast<ncclAsyncJob*>(&job));
}

ncclResult_t Teardown_RunRevokeAsync(ncclComm* comm) {
  ncclCommRevokeAsyncJob job{};
  job.comm = comm;
  return commRevokeAsync(reinterpret_cast<ncclAsyncJob*>(&job));
}

// Records the launched job instead of running it, so the entry point's own contract stays observable.
using Teardown_JobFn = ncclResult_t (*)(ncclAsyncJob*);

struct Teardown_LaunchRecord {
  int calls = 0;
  ncclAsyncJob* job = nullptr;
  ncclResult_t (*func)(ncclAsyncJob*) = nullptr;
  void (*destructor)(void*) = nullptr;
  ncclComm* comm = nullptr;
  ncclResult_t result = ncclSuccess;

  void Release() {
    if (job && destructor) destructor(job);
    job = nullptr;
  }
};

std::function<ncclResult_t(ncclAsyncJob*, ncclResult_t (*)(ncclAsyncJob*), void (*)(ncclAsyncJob*), void (*)(void*),
                           ncclComm*)>
Teardown_CaptureLaunch(Teardown_LaunchRecord* rec) {
  return [rec](ncclAsyncJob* job, ncclResult_t (*func)(ncclAsyncJob*), void (*)(ncclAsyncJob*),
               void (*destructor)(void*), ncclComm* comm) {
    rec->calls++;
    rec->job = job;
    rec->func = func;
    rec->destructor = destructor;
    rec->comm = comm;
    return rec->result;
  };
}

struct Teardown_CommCallback {
  struct ncclCommCallback base;
  ncclComm* owner;
  ncclResult_t result;
};

}  // namespace

TEST_F(InitMicrotest, CommDestroySync_InitStateSuccess_SetsDeviceStopsProxyAndDestroysCollTrace) {
  Teardown_LifecycleComm c(/*cudaDev=*/3);
  Teardown_AllowStreamCaptureExchange();
  int setDev = -1;
  ScopedHook setDevice(g_hipSetDevice, [&](int dev) {
    setDev = dev;
    return hipSuccess;
  });
  ncclComm* tracedComm = nullptr;
  ScopedHook collTrace(g_collTraceDestroy, [&](ncclComm* comm) {
    tracedComm = comm;
    return ncclSuccess;
  });
  ncclComm* stoppedComm = nullptr;
  ScopedHook proxyStop(g_ncclProxyStop, [&](ncclComm* comm) {
    stoppedComm = comm;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(3, setDev);
  EXPECT_EQ(c.get(), tracedComm);
  EXPECT_EQ(c.get(), stoppedComm);
  EXPECT_EQ(1, collTrace.calls);
  EXPECT_EQ(1, proxyStop.calls);
}

// The fp8 ReduceScatter summed in float reads its scratch on the user's stream, which the hostStream/deviceStream syncs
// do not cover; its launches record doneEvent last, so destroy waits on doneEvent before commFree frees the scratch.
TEST_F(InitMicrotest, CommDestroySync_WaitsForDoneEventBeforeTheFp8RsScratchIsFreed) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook setDevice(g_hipSetDevice, [](int) { return hipSuccess; });
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });
  hipEvent_t waited = nullptr;
  hipError_t syncResult = hipSuccess;
  ScopedHook eventSync(g_hipEventSynchronize, [&](hipEvent_t ev) {
    waited = ev;
    return syncResult;
  });
  const hipEvent_t done = reinterpret_cast<hipEvent_t>(0x4020);
  c.get()->doneEvent = done;

  // No scratch was ever allocated: nothing to wait for.
  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(0, eventSync.calls);

  int scratch = 0;
  c.get()->fp8RsWidenScratch = &scratch;
  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(1, eventSync.calls);
  EXPECT_EQ(done, waited);

  // A failed wait is only logged, like the other teardown syncs here, and destroy goes on.
  syncResult = hipErrorLaunchFailure;
  Teardown_RunDestroySync(c.get());
  EXPECT_EQ(2, eventSync.calls);
  EXPECT_EQ(3, proxyStop.calls);

  // An abort does not wait on the user's stream.
  *c.get()->abortFlag = 1;
  Teardown_RunDestroySync(c.get());
  EXPECT_EQ(2, eventSync.calls);
  c.get()->fp8RsWidenScratch = nullptr;
  c.get()->doneEvent = nullptr;
}

// DIRECT_A2A reads directA2aScratch on the user's stream too, and its launches record doneEvent last, so destroy
// waits on the same event before commFree frees that scratch.
TEST_F(InitMicrotest, CommDestroySync_WaitsForDoneEventBeforeTheDirectA2aScratchIsFreed) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook setDevice(g_hipSetDevice, [](int) { return hipSuccess; });
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });
  hipEvent_t waited = nullptr;
  ScopedHook eventSync(g_hipEventSynchronize, [&](hipEvent_t ev) {
    waited = ev;
    return hipSuccess;
  });
  const hipEvent_t done = reinterpret_cast<hipEvent_t>(0x4030);
  c.get()->doneEvent = done;

  // No scratch was ever allocated: nothing to wait for.
  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(0, eventSync.calls);

  int scratch = 0;
  c.get()->directA2aScratch = &scratch;
  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(1, eventSync.calls);
  EXPECT_EQ(done, waited);

  // An abort does not wait on the user's stream.
  *c.get()->abortFlag = 1;
  Teardown_RunDestroySync(c.get());
  EXPECT_EQ(1, eventSync.calls);
  c.get()->directA2aScratch = nullptr;
  c.get()->doneEvent = nullptr;
}

// Ranks may destroy finalized comms in any order, so finalizing a parent also finalizes its host-hierarchical children:
// commFree then destroys them without entering their host barriers.
TEST_F(InitMicrotest, CommDestroySync_FinalizesTheHostHierChildren) {
  Teardown_LifecycleComm parent, intra, inter;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook children(g_hostHierChildren, [&](const ncclComm* comm, ncclComm_t* out) {
    if (comm != parent.get()) return 0;
    out[0] = intra.get();
    out[1] = inter.get();
    return 2;
  });
  std::vector<ncclComm*> stopped;
  ScopedHook proxyStop(g_ncclProxyStop, [&](ncclComm* comm) {
    stopped.push_back(comm);
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(parent.get()));
  EXPECT_TRUE(intra.get()->finalizeCalled);
  EXPECT_TRUE(inter.get()->finalizeCalled);
  EXPECT_EQ((std::vector<ncclComm*>{intra.get(), inter.get(), parent.get()}), stopped);
}

// An aborting parent's children are aborted in commFree instead: their finalize would wait for peers that may be gone.
TEST_F(InitMicrotest, CommDestroySync_Aborting_LeavesTheHostHierChildrenUnfinalized) {
  Teardown_LifecycleComm parent, intra;
  Teardown_AllowStreamCaptureExchange();
  *parent.get()->abortFlag = 1;
  ScopedHook children(g_hostHierChildren, [&](const ncclComm* comm, ncclComm_t* out) {
    if (comm != parent.get()) return 0;
    out[0] = intra.get();
    return 1;
  });
  std::vector<ncclComm*> stopped;
  ScopedHook proxyStop(g_ncclProxyStop, [&](ncclComm* comm) {
    stopped.push_back(comm);
    return ncclSuccess;
  });

  (void)Teardown_RunDestroySync(parent.get());
  EXPECT_FALSE(intra.get()->finalizeCalled);
  EXPECT_EQ(std::vector<ncclComm*>{parent.get()}, stopped);
}

TEST_F(InitMicrotest, CommDestroySync_ClosesDdaIpcPeerMappingsBeforeProxyStop) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  std::vector<std::string> callOrder;
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook closeMappings(g_ncclDdaIpcCommClosePeerMappings, [&](ncclComm*) {
    callOrder.push_back("closeMappings");
    return ncclSuccess;
  });
  ScopedHook barrier(g_bootstrapIntraNodeBarrier, [&](void*, int*, int, int, int) {
    callOrder.push_back("intraNodeBarrier");
    return ncclSuccess;
  });
  ScopedHook proxyStop(g_ncclProxyStop, [&](ncclComm*) {
    callOrder.push_back("proxyStop");
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ((std::vector<std::string>{"closeMappings", "intraNodeBarrier", "proxyStop"}), callOrder);
}

TEST_F(InitMicrotest, CommDestroySync_AbortedCommStillClosesDdaIpcPeerMappingsLocally) {
  Teardown_LifecycleComm c;
  *c.get()->abortFlag = 1;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });
  ScopedHook closeMappings(g_ncclDdaIpcCommClosePeerMappings, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(1, closeMappings.calls);
}

TEST_F(InitMicrotest, InitRasDiagnostics_OnlyArmsWaitAfterRootQueuesTheRequest) {
  auto comm = std::make_unique<ncclComm>();
  ncclPeerInfo peers[2]{};
  comm->peerInfo = peers;
  comm->nRanks = 2;
  comm->rasRegistered = true;
  bool queued = false;
  ncclResult_t triggerResult = ncclSystemError;
  ScopedHook run(g_ncclRunRasDiagnostics, [&](ncclComm*) { return triggerResult; });
  ScopedHook broadcast(g_bootstrapBroadcast, [&](void*, int rank, int, int root, void* data, int size) {
    EXPECT_EQ(0, root);
    EXPECT_EQ(sizeof(bool), static_cast<size_t>(size));
    if (rank == root) queued = *static_cast<bool*>(data);
    else *static_cast<bool*>(data) = queued;
    return ncclSuccess;
  });
  ScopedHook expect(g_ncclRasCommExpectDiagnostics, [&](ncclComm* c) { EXPECT_EQ(comm.get(), c); });

  comm->rank = 1;
  SetParams({{"RUN_RAS_DIAGNOSTICS", 1}});
  EXPECT_EQ(ncclSuccess, startInitRasDiagnostics(comm.get())); // Rank 0 did not request diagnostics.
  EXPECT_EQ(0, broadcast.calls);
  EXPECT_EQ(0, expect.calls);

  peers[0].rasDiagGeneration = 1;
  for (auto result : {ncclSystemError, ncclSuccess}) {
    triggerResult = result;
    comm->rank = 0;
    EXPECT_EQ(ncclSuccess, startInitRasDiagnostics(comm.get()));
    comm->rank = 1;
    SetParams({{"RUN_RAS_DIAGNOSTICS", 0}}); // Remote rank uses the root's decision.
    EXPECT_EQ(ncclSuccess, startInitRasDiagnostics(comm.get()));
    EXPECT_EQ(result == ncclSuccess ? 2 : 0, expect.calls);
  }
  ASSERT_TRUE(queued);
  comm->rasRegistered = false;
  EXPECT_EQ(ncclSuccess, startInitRasDiagnostics(comm.get()));
  EXPECT_EQ(2, expect.calls); // The unregistered rank has no RAS entry that could release a wait.
  EXPECT_EQ(2, run.calls);
  EXPECT_EQ(5, broadcast.calls);
}

TEST_F(InitMicrotest, CommDestroySync_WaitsForInitTimeRasDiagnosticsBeforeTeardown) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  std::vector<std::string> order;
  const ncclComm* waitedComm = nullptr;
  ScopedHook wait(g_ncclRasCommWaitDiagnostics, [&](const ncclComm* comm) {
    waitedComm = comm;
    order.push_back("wait");
  });
  ScopedHook setDevice(g_hipSetDevice, [&](int) {
    order.push_back("setDevice");
    return hipSuccess;
  });
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(1, wait.calls);
  EXPECT_EQ(c.get(), waitedComm);
  ASSERT_FALSE(order.empty());
  EXPECT_EQ("wait", order.front());
}

TEST_F(InitMicrotest, CommDestroySync_AbortedComm_DoesNotWaitForRasDiagnostics) {
  Teardown_LifecycleComm c;
  *c.get()->abortFlag = 1;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook wait(g_ncclRasCommWaitDiagnostics, [](const ncclComm*) {});
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(0, wait.calls);
}

TEST_F(InitMicrotest, CommDestroySync_SetDeviceFails_ReturnsErrorWithoutDestroyingCollTrace) {
  Teardown_LifecycleComm c;
  ScopedHook setDevice(g_hipSetDevice, [](int) { return hipErrorInvalidDevice; });
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_NE(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(0, collTrace.calls);
  EXPECT_EQ(0, proxyStop.calls);
}

TEST_F(InitMicrotest, CommDestroySync_CollTraceDestroyFails_PropagatesAndSkipsProxyStop) {
  Teardown_LifecycleComm c;
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSystemError; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSystemError, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(1, collTrace.calls);
  EXPECT_EQ(0, proxyStop.calls);
}

TEST_F(InitMicrotest, CommDestroySync_InitStateNotReady_SkipsStreamSyncButStillStopsProxy) {
  Teardown_LifecycleComm c;
  c.get()->initState = ncclInProgress;
  c.get()->localPersistentRefs = 1;  // the poll loop is inside the skipped block; a hang means it ran
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(1, proxyStop.calls);
  EXPECT_EQ(1, c.get()->localPersistentRefs);
}

TEST_F(InitMicrotest, CommDestroySync_StreamSyncFails_WarnsAndStillStopsProxy) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });
  g_ncclStrongStreamResult = ncclSystemError;

  const std::string log = CaptureInfoLog([&] { Teardown_RunDestroySync(c.get()); });
  EXPECT_TRUE(LogHas(log, "commDestroySync: comm")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "sync hostStream error")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "sync deviceStream error")) << "actual log:\n" << log;
  EXPECT_EQ(1, proxyStop.calls);
}

TEST_F(InitMicrotest, CommDestroySync_AddonDoneEventOrderingOff_DeviceSyncsBeforeCloseMappings) {
  Teardown_LifecycleComm c(/*cudaDev=*/3);
  Teardown_AllowStreamCaptureExchange();
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deft) -> int64_t {
    if (env && std::strcmp(env, "RCCL_ADDON_DONE_EVENT_ORDERING") == 0) return 0;
    return deft;
  });
  std::vector<std::string> callOrder;
  ScopedHook deviceSync(g_hipDeviceSynchronize, [&]() {
    callOrder.push_back("deviceSync");
    return hipSuccess;
  });
  ScopedHook closeMappings(g_ncclDdaIpcCommClosePeerMappings, [&](ncclComm*) {
    callOrder.push_back("closeMappings");
    return ncclSuccess;
  });
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  auto syncIt = std::find(callOrder.begin(), callOrder.end(), "deviceSync");
  auto closeIt = std::find(callOrder.begin(), callOrder.end(), "closeMappings");
  ASSERT_NE(syncIt, callOrder.end());
  ASSERT_NE(closeIt, callOrder.end());
  EXPECT_LT(syncIt, closeIt);
  EXPECT_EQ(1, proxyStop.calls);
}

TEST_F(InitMicrotest, CommDestroySync_ProxyStopFails_WarnsAndReturnsThatError) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclInternalError; });

  ncclResult_t ret = ncclSuccess;
  const std::string log = CaptureInfoLog([&] { ret = Teardown_RunDestroySync(c.get()); });
  EXPECT_EQ(ncclInternalError, ret);
  // NCCL 2.32 reworded this INFO without the "commDestroySync:" prefix.
  EXPECT_TRUE(LogHas(log, "proxy stop error")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, CommDestroySync_PersistentRefsOutstanding_PollsUntilCallbacksClearThem) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  // The first drain re-arms the counter and enqueues the second callback, so the waitSome poll cannot block.
  static Teardown_CommCallback second;
  static Teardown_CommCallback first;
  second = {};
  first = {};
  second.owner = c.get();
  second.base.fn = [](ncclComm* comm, ncclCommCallback*) {
    comm->localPersistentRefs = 0;
    return ncclSuccess;
  };
  first.owner = c.get();
  first.base.fn = [](ncclComm* comm, ncclCommCallback*) {
    comm->localPersistentRefs = 1;
    ncclIntruQueueMpscEnqueue(&comm->callbackQueue, &second.base);
    return ncclSuccess;
  };
  ncclIntruQueueMpscEnqueue(&c.get()->callbackQueue, &first.base);
  c.get()->localPersistentRefs = 1;

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(0, c.get()->localPersistentRefs);
}

namespace {
struct Teardown_HeldGraph {
  ncclKernelPlan plan{};
  ncclPersistentPlanRef* ref = nullptr;
  int reclaimed = 0;

  void Attach(ncclComm* comm, int state) {
    plan.reclaimer.fn = [](ncclComm* c, ncclCommCallback* cb) {
      reinterpret_cast<Teardown_HeldGraph*>(cb)->reclaimed++;
      c->localPersistentRefs -= 1;
      return ncclSuccess;
    };
    ref = static_cast<ncclPersistentPlanRef*>(::calloc(1, sizeof(ncclPersistentPlanRef)));
    ref->comm = comm;
    ref->planHead = &plan;
    ref->state = state;
    ref->refCount = 2;
    ref->next = comm->persistentPlanRefs;
    comm->persistentPlanRefs = ref;
    if (state == ncclPersistentPlanRefLive) comm->localPersistentRefs += 1;
  }
};
static_assert(offsetof(Teardown_HeldGraph, plan) == 0, "the reclaimer cast relies on plan being first");
}  // namespace

TEST_F(InitMicrotest, CommDestroySync_AbortWithGraphStillHeld_OrphansPlansWithoutReclaiming) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });
  Teardown_HeldGraph graph;
  graph.Attach(c.get(), ncclPersistentPlanRefLive);
  *c.get()->abortFlag = 1;

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(0, graph.reclaimed);
  EXPECT_EQ(1, c.get()->localPersistentRefs);
  EXPECT_EQ(graph.ref, c.get()->persistentPlanRefs);
  EXPECT_EQ(ncclPersistentPlanRefOrphaned, graph.ref->state);
  EXPECT_EQ(2, graph.ref->refCount);
  c.get()->persistentPlanRefs = nullptr;
  ncclPersistentPlanRefDrop(graph.ref);
  ncclPersistentPlanRefDrop(graph.ref);
}

TEST_F(InitMicrotest, CommDestroySync_AbortCallbackError_StillStopsProxy) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });
  *c.get()->abortFlag = 1;

  static Teardown_CommCallback bad;
  bad = {};
  bad.base.fn = [](ncclComm*, ncclCommCallback*) { return ncclSystemError; };
  ncclIntruQueueMpscEnqueue(&c.get()->callbackQueue, &bad.base);

  EXPECT_EQ(ncclSystemError, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(1, proxyStop.calls);
}

TEST_F(InitMicrotest, CommDestroySync_LiveGraphOnDestroy_WaitsAndDoesNotReclaim) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });
  Teardown_HeldGraph graph;
  graph.Attach(c.get(), ncclPersistentPlanRefLive);

  static Teardown_CommCallback done;
  done = {};
  done.base.fn = [](ncclComm* comm, ncclCommCallback*) {
    comm->localPersistentRefs = 0;
    return ncclSuccess;
  };
  ncclIntruQueueMpscEnqueue(&c.get()->callbackQueue, &done.base);

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(0, graph.reclaimed);
  EXPECT_EQ(ncclPersistentPlanRefLive, graph.ref->state);
  EXPECT_EQ(0, c.get()->localPersistentRefs);
  EXPECT_EQ(nullptr, c.get()->persistentPlanRefs);
  EXPECT_EQ(1, graph.ref->refCount);
  ncclPersistentPlanRefDrop(graph.ref);
}

TEST_F(InitMicrotest, CommDestroySync_GraphAlreadyDestroyed_DropsTheRefWithoutReclaimingAgain) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });
  Teardown_HeldGraph graph;
  graph.Attach(c.get(), ncclPersistentPlanRefReleased);
  *c.get()->abortFlag = 1;

  EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get()));
  EXPECT_EQ(0, graph.reclaimed);
  EXPECT_EQ(nullptr, c.get()->persistentPlanRefs);
  EXPECT_EQ(ncclPersistentPlanRefReleased, graph.ref->state);
  EXPECT_EQ(1, graph.ref->refCount);
  ncclPersistentPlanRefDrop(graph.ref);
}

TEST_F(InitMicrotest, CommDestroySync_LegacyCleanupCallbackFails_WarnsAndDrainsRemainder) {
  Teardown_LifecycleComm c;
  Teardown_AllowStreamCaptureExchange();
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  static int ran;
  ran = 0;
  Teardown_CommCallback cbs[2]{};
  cbs[0].base.fn = [](ncclComm*, ncclCommCallback*) {
    ran++;
    return ncclSystemError;
  };
  cbs[1].base.fn = [](ncclComm*, ncclCommCallback*) {
    ran++;
    return ncclSuccess;
  };
  ncclIntruQueueEnqueue(&c.get()->legacyRegCleanupQueue, &cbs[0].base);
  ncclIntruQueueEnqueue(&c.get()->legacyRegCleanupQueue, &cbs[1].base);

  const std::string log =
      CaptureInfoLog([&] { EXPECT_EQ(ncclSuccess, Teardown_RunDestroySync(c.get())); });
  EXPECT_EQ(2, ran);
  // NCCL 2.32 wording: "... failed for comm 0x<hash> rank <r>".
  EXPECT_TRUE(LogHas(log, "Legacy IPC cleanup callback failed for comm")) << "actual log:\n" << log;
  EXPECT_TRUE(ncclIntruQueueEmpty(&c.get()->legacyRegCleanupQueue));
}

// --- shared tuner probe for commCleanup-driven teardown (init.cc:3772) ---
namespace {
constexpr uint64_t Teardown_kTunerMagic = 0xC0FFEE01u;

struct Teardown_TunerRecord {
  uint64_t magic = Teardown_kTunerMagic;
  int finalizeCalls = 0;
  std::atomic<int>* ddaCloseCalls = nullptr;
  int expectedDdaCloseCalls = 0;
  bool allDdaMappingsClosedBeforeCleanup = false;
};

// Returning an error unless the magic survives is what makes "passed the wrong context" a failing test.
ncclResult_t Teardown_TunerFinalize(void* context) {
  auto* rec = static_cast<Teardown_TunerRecord*>(context);
  if (rec == nullptr || rec->magic != Teardown_kTunerMagic) return ncclInternalError;
  rec->finalizeCalls++;
  if (rec->ddaCloseCalls != nullptr) {
    rec->allDdaMappingsClosedBeforeCleanup =
        rec->ddaCloseCalls->load(std::memory_order_acquire) == rec->expectedDdaCloseCalls;
  }
  return ncclSuccess;
}

void Teardown_AttachTuner(ncclComm* comm, ncclTuner_t* tuner, Teardown_TunerRecord* rec) {
  *tuner = ncclTuner_t{};
  tuner->finalize = Teardown_TunerFinalize;
  comm->tuner = tuner;
  comm->tunerContext = rec;
}
}  // namespace

// --- commReclaim (init.cc:3833) ---
namespace {
// Carries a tuner probe so "commCleanup ran on this chain member" stays observable after the comm is freed.
struct Teardown_ChainMember {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRefCount = 2;
  int localRankToRank = 0;
  ncclTuner_t tuner{};
  Teardown_TunerRecord rec;
};

void BuildCommChain(Teardown_ChainMember* members, int n) {
  for (int i = 0; i < n; ++i) {
    ASSERT_NO_FATAL_FAILURE(
        Teardown_MakeFreeableComm(&members[i].comm, &members[i].abortFlag, &members[i].abortRefCount));
    members[i].comm->rank = i;
    members[i].comm->localRank = 0;
    members[i].comm->localRanks = 1;
    members[i].localRankToRank = i;
    members[i].comm->localRankToRank = &members[i].localRankToRank;
    ASSERT_EQ(ncclSuccess, ncclCalloc(&members[i].comm->peerInfo, n));
    members[i].comm->peerInfo[i].hostHash = 1;
    members[i].comm->intraRanks = n;
    members[i].comm->intraComm0 = members[0].comm;
    Teardown_AttachTuner(members[i].comm, &members[i].tuner, &members[i].rec);
  }
  for (int i = 0; i < n; ++i) {
    members[i].comm->intraNext = (i + 1 < n) ? members[i + 1].comm : nullptr;
  }
}
}  // namespace

TEST_F(InitMicrotest, CommReclaim_NoIntraComm0_ReturnsSuccessWithoutTouchingTheComm) {
  Teardown_LifecycleComm c;
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(c.get()));
  EXPECT_EQ(0, proxyStop.calls);
  EXPECT_EQ(0, c.get()->finalizeRankCnt);
}

TEST_F(InitMicrotest, CommReclaim_NotLastIntraRank_BumpsLeaderCounterAndDefersCleanup) {
  const int kChainLength = 2;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(members[1].comm));
  EXPECT_EQ(1, members[0].comm->finalizeRankCnt);
  EXPECT_EQ(0, proxyStop.calls);
  EXPECT_EQ(0, members[0].rec.finalizeCalls);
  EXPECT_EQ(0, members[1].rec.finalizeCalls);

  for (int i = 0; i < kChainLength; ++i) {
    members[i].comm->tuner = nullptr;
    EXPECT_EQ(ncclSuccess, commFree(members[i].comm));
  }
}

TEST_F(InitMicrotest, CommReclaim_LastIntraRank_SyncsAndCleansEveryCommInTheChain) {
  Teardown_AllowStreamCaptureExchange();
  const int kChainLength = 3;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  members[0].comm->finalizeRankCnt = kChainLength - 1;
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(members[kChainLength - 1].comm));
  EXPECT_EQ(kChainLength, proxyStop.calls);
  for (int i = 0; i < kChainLength; ++i) {
    EXPECT_EQ(1, members[i].rec.finalizeCalls) << "chain member " << i << " was not cleaned up";
    EXPECT_EQ(1, members[i].abortRefCount);
  }
}

TEST_F(InitMicrotest, CommReclaim_ClosesAllDdaMappingsBeforeSerialCommCleanup) {
  Teardown_AllowStreamCaptureExchange();
  constexpr int kChainLength = 3;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  members[0].comm->finalizeRankCnt = kChainLength - 1;

  std::atomic<int> ddaCloseCalls{0};
  for (auto& member : members) {
    member.rec.ddaCloseCalls = &ddaCloseCalls;
    member.rec.expectedDdaCloseCalls = kChainLength;
  }
  ScopedHook closeMappings(g_ncclDdaIpcCommClosePeerMappings, [&](ncclComm*) {
    ddaCloseCalls.fetch_add(1, std::memory_order_release);
    return ncclSuccess;
  });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(members[kChainLength - 1].comm));
  EXPECT_EQ(kChainLength, closeMappings.calls);
  for (int i = 0; i < kChainLength; ++i) {
    EXPECT_TRUE(members[i].rec.allDdaMappingsClosedBeforeCleanup) << "chain member " << i;
  }
}

TEST_F(InitMicrotest, CommReclaim_RevokedChain_ClosesAllDdaMappingsBeforeSerialCommCleanup) {
  constexpr int kChainLength = 3;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  members[0].comm->finalizeRankCnt = kChainLength - 1;

  std::atomic<int> ddaCloseCalls{0};
  for (auto& member : members) {
    member.comm->finalizeCalled = true;
    member.comm->revokedFlag = 1;
    member.rec.ddaCloseCalls = &ddaCloseCalls;
    member.rec.expectedDdaCloseCalls = kChainLength;
  }
  ScopedHook closeMappings(g_ncclDdaIpcCommClosePeerMappings, [&](ncclComm*) {
    ddaCloseCalls.fetch_add(1, std::memory_order_release);
    return ncclSuccess;
  });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(members[kChainLength - 1].comm));
  EXPECT_EQ(kChainLength, closeMappings.calls);
  EXPECT_EQ(0, proxyStop.calls);
  for (int i = 0; i < kChainLength; ++i) {
    EXPECT_TRUE(members[i].rec.allDdaMappingsClosedBeforeCleanup) << "chain member " << i;
    EXPECT_EQ(1, members[i].rec.finalizeCalls) << "chain member " << i;
  }
}

TEST_F(InitMicrotest, CommReclaim_DestroySyncFails_WarnsAndStillCleansTheChain) {
  const int kChainLength = 2;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  members[0].comm->finalizeRankCnt = kChainLength - 1;
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclInternalError; });

  const std::string log =
      CaptureInfoLog([&] { EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(members[1].comm)); });
  // NCCL 2.32 raised this to ATTN and reworded it: "comm 0x<hash> rank <r> commDestroySync error <e>".
  EXPECT_TRUE(LogHas(log, "commDestroySync error")) << "actual log:\n" << log;
  for (int i = 0; i < kChainLength; ++i) EXPECT_EQ(1, members[i].rec.finalizeCalls);
}

TEST_F(InitMicrotest, CommReclaim_RevokedComm_DrainsLegacyQueueInsteadOfDestroySync) {
  const int kChainLength = 1;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  members[0].comm->finalizeCalled = true;
  members[0].comm->revokedFlag = 1;
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  static int drained;
  drained = 0;
  Teardown_CommCallback cb{};
  cb.base.fn = [](ncclComm*, ncclCommCallback*) {
    drained++;
    return ncclSuccess;
  };
  ncclIntruQueueEnqueue(&members[0].comm->legacyRegCleanupQueue, &cb.base);

  EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(members[0].comm));
  EXPECT_EQ(1, drained);
  EXPECT_EQ(0, proxyStop.calls);
  EXPECT_EQ(1, members[0].rec.finalizeCalls);
}

TEST_F(InitMicrotest, CommReclaim_FinalizedButNotRevoked_SkipsBothSyncAndDrain) {
  const int kChainLength = 1;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  members[0].comm->finalizeCalled = true;
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  static int drained;
  drained = 0;
  Teardown_CommCallback cb{};
  cb.base.fn = [](ncclComm*, ncclCommCallback*) {
    drained++;
    return ncclSuccess;
  };
  ncclIntruQueueEnqueue(&members[0].comm->legacyRegCleanupQueue, &cb.base);

  EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(members[0].comm));
  EXPECT_EQ(0, drained);
  EXPECT_EQ(0, proxyStop.calls);
  EXPECT_EQ(1, members[0].rec.finalizeCalls);
}

// --- commRevokeAsync (init.cc:3972) ---
TEST_F(InitMicrotest, CommRevokeAsync_ValidComm_StopsProxyAndLowersEveryAbortFlag) {
  Teardown_AllowStreamCaptureExchange();
  Teardown_LifecycleComm c;
  ASSERT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  ncclComm* stoppedComm = nullptr;
  ScopedHook proxyStop(g_ncclProxyStop, [&](ncclComm* comm) {
    stoppedComm = comm;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSuccess, Teardown_RunRevokeAsync(c.get()));
  EXPECT_EQ(c.get(), stoppedComm);
  EXPECT_EQ(0u, c.abortFlag());
  EXPECT_EQ(0u, c.abortFlagDev());
  EXPECT_EQ(0u, c.childAbortFlag());
  EXPECT_EQ(0u, c.childAbortFlagDev());
}

TEST_F(InitMicrotest, CommRevokeAsync_HeldGraph_ClearsHostAbortFlags) {
  Teardown_AllowStreamCaptureExchange();
  Teardown_LifecycleComm c;
  ASSERT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  c.get()->localPersistentRefs = 1;
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunRevokeAsync(c.get()));
  EXPECT_EQ(0u, c.abortFlag());
  EXPECT_EQ(1u, c.abortFlagDev());
  EXPECT_EQ(0u, c.childAbortFlag());
  EXPECT_EQ(0u, c.childAbortFlagDev());
}

TEST_F(InitMicrotest, CommRevokeAsync_StreamSyncFails_LeavesAbortFlagsRaisedAndRecordsAsyncError) {
  Teardown_LifecycleComm c;
  ASSERT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  g_ncclStrongStreamResult = ncclSystemError;
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSystemError, Teardown_RunRevokeAsync(c.get()));
  EXPECT_EQ(0, proxyStop.calls);
  EXPECT_EQ(1u, c.abortFlag());
  EXPECT_EQ(1u, c.childAbortFlag());
  EXPECT_EQ(ncclSystemError, c.get()->asyncResult);
}

TEST_F(InitMicrotest, CommRevokeAsync_SynchronizesTheHostHierChildrenBeforeLoweringTheirFlags) {
  Teardown_AllowStreamCaptureExchange();
  Teardown_LifecycleComm c;
  HostHierSyncedChildren h(c.get());
  ASSERT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunRevokeAsync(c.get()));
  EXPECT_EQ((std::vector<uint32_t>{1u, 1u}), h.flagAtSync) << "each child is synchronized once, with its flag raised";
  EXPECT_EQ(0u, h.intra.parent());
  EXPECT_EQ(0u, h.inter.parent());
  EXPECT_EQ(0, c.get()->hostHierLock);
}

TEST_F(InitMicrotest, CommRevokeAsync_HostHierChildSyncFails_LeavesTheAbortFlagsRaised) {
  Teardown_AllowStreamCaptureExchange();
  Teardown_LifecycleComm c;
  HostHierSyncedChildren h(c.get());
  h.interSyncResult = hipErrorUnknown;
  ASSERT_EQ(ncclSuccess, setCommAbortFlags(c.get(), 1));
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclUnhandledCudaError, Teardown_RunRevokeAsync(c.get()));
  EXPECT_EQ(0, proxyStop.calls);
  EXPECT_EQ(1u, c.abortFlag());
  EXPECT_EQ(1u, h.intra.parent());
  EXPECT_EQ(1u, h.inter.parent());
  EXPECT_EQ(ncclUnhandledCudaError, c.get()->asyncResult);
}

TEST_F(InitMicrotest, CommRevokeAsync_NullComm_ReportsTheArgumentCheckAndStopsNoProxy) {
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });
  ncclResult_t ret = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] { ret = Teardown_RunRevokeAsync(nullptr); });
  EXPECT_EQ(ncclInvalidArgument, ret);
  EXPECT_TRUE(LogHas(log, "CommRevokeAsync : comm argument is NULL")) << "actual log:\n" << log;
  EXPECT_EQ(0, proxyStop.calls);
}

// --- ncclCommFinalize_impl (init.cc:3784) ---
TEST_F(InitMicrotest, CommFinalize_NullComm_ReturnsSuccessWithoutLaunching) {
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  EXPECT_EQ(ncclSuccess, ncclCommFinalize_impl(nullptr));
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommFinalize_FirstCall_MarksFinalizedAndLaunchesDestroySync) {
  Teardown_LifecycleComm c;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  EXPECT_EQ(ncclSuccess, ncclCommFinalize_impl(c.get()));
  EXPECT_TRUE(c.get()->finalizeCalled);
  EXPECT_EQ(1, rec.calls);
  EXPECT_EQ(Teardown_JobFn(commDestroySync), rec.func);
  EXPECT_EQ(c.get(), rec.comm);
  EXPECT_EQ(c.get(), reinterpret_cast<ncclCommFinalizeAsyncJob*>(rec.job)->comm);
  rec.Release();
}

TEST_F(InitMicrotest, CommFinalize_SecondCall_ReturnsInvalidArgumentAndLaunchesOnlyOnce) {
  Teardown_LifecycleComm c;
  c.get()->finalizeCalled = true;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  EXPECT_EQ(ncclInvalidArgument, ncclCommFinalize_impl(c.get()));
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommFinalize_RevokedComm_WarnsAndReturnsInvalidUsage) {
  Teardown_LifecycleComm c;
  c.get()->revokedFlag = 1;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  ncclResult_t ret = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] { ret = ncclCommFinalize_impl(c.get()); });
  EXPECT_EQ(ncclInvalidUsage, ret);
  EXPECT_TRUE(LogHas(log, "has been revoked; use ncclCommDestroy instead")) << "actual log:\n" << log;
  EXPECT_EQ(0, rec.calls);
  EXPECT_FALSE(c.get()->finalizeCalled);
}

TEST_F(InitMicrotest, CommFinalize_NonBlockingRevokedComm_PublishesTheErrorAsAsyncResult) {
  Teardown_LifecycleComm c;
  c.get()->revokedFlag = 1;
  c.get()->config.blocking = 0;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  ncclResult_t ret = ncclSuccess;
  RcclUnitTesting::CaptureLog([&] { ret = ncclCommFinalize_impl(c.get()); });
  EXPECT_EQ(ncclInvalidUsage, ret);
  EXPECT_EQ(ncclInvalidUsage, c.get()->asyncResult);
}

TEST_F(InitMicrotest, CommFinalize_NonBlocking_WaitsForRasDiagnosticsOnlyInTheLaunchedJob) {
  Teardown_LifecycleComm c;
  c.get()->config.blocking = 0;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ScopedHook wait(g_ncclRasCommWaitDiagnostics, [](const ncclComm*) {});

  EXPECT_EQ(ncclSuccess, ncclCommFinalize_impl(c.get()));
  EXPECT_EQ(0, wait.calls);
  ASSERT_EQ(1, rec.calls);
  EXPECT_EQ(Teardown_JobFn(commDestroySync), rec.func);

  Teardown_AllowStreamCaptureExchange();
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });
  EXPECT_EQ(ncclSuccess, rec.func(rec.job));
  EXPECT_EQ(1, wait.calls);
  rec.Release();
}

// --- ncclCommDestroy_impl (init.cc:3905) ---
TEST_F(InitMicrotest, CommDestroy_NullComm_ReturnsSuccessWithoutLaunching) {
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  EXPECT_EQ(ncclSuccess, ncclCommDestroy_impl(nullptr));
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommDestroy_ValidComm_SetsDestroyFlagAndLaunchesReclaim) {
  Teardown_LifecycleComm c;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  EXPECT_EQ(ncclSuccess, ncclCommDestroy_impl(c.get()));
  EXPECT_EQ(1u, c.get()->destroyFlag);
  EXPECT_EQ(1, rec.calls);
  EXPECT_EQ(Teardown_JobFn(commReclaim), rec.func);
  EXPECT_EQ(c.get(), rec.comm);
  EXPECT_EQ(c.get(), reinterpret_cast<ncclCommFinalizeAsyncJob*>(rec.job)->comm);
  EXPECT_EQ(0u, c.abortFlag());  // destroy must not raise the abort flags that abort does
  rec.Release();
}

TEST_F(InitMicrotest, CommDestroy_LeavesTheRasDiagnosticsWaitToTheReclaimJob) {
  Teardown_LifecycleComm c;
  c.get()->config.blocking = 0;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ScopedHook wait(g_ncclRasCommWaitDiagnostics, [](const ncclComm*) {});

  EXPECT_EQ(ncclSuccess, ncclCommDestroy_impl(c.get()));
  EXPECT_EQ(0, wait.calls);
  EXPECT_EQ(1, rec.calls);
  EXPECT_EQ(Teardown_JobFn(commReclaim), rec.func);
  rec.Release();
}

TEST_F(InitMicrotest, CommDestroy_AlreadyDestroyedComm_WarnsAndReturnsInvalidArgument) {
  Teardown_LifecycleComm c;
  c.get()->rank = -1;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  ncclResult_t ret = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] { ret = ncclCommDestroy_impl(c.get()); });
  EXPECT_EQ(ncclInvalidArgument, ret);
  EXPECT_TRUE(LogHas(log, "has already been destroyed")) << "actual log:\n" << log;
  EXPECT_EQ(0, rec.calls);
  EXPECT_EQ(0u, c.get()->destroyFlag);
}

TEST_F(InitMicrotest, CommDestroy_BusIdMarkedDestroyed_ReturnsInvalidArgument) {
  Teardown_LifecycleComm c;
  c.get()->busId = -1;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  ncclResult_t ret = ncclSuccess;
  RcclUnitTesting::CaptureLog([&] { ret = ncclCommDestroy_impl(c.get()); });
  EXPECT_EQ(ncclInvalidArgument, ret);
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommDestroy_LaunchFails_PropagatesTheLaunchError) {
  Teardown_LifecycleComm c;
  Teardown_LaunchRecord rec;
  rec.result = ncclSystemError;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  EXPECT_EQ(ncclSystemError, ncclCommDestroy_impl(c.get()));
  EXPECT_EQ(1, rec.calls);
  rec.Release();
}

// --- ncclCommAbort_impl (init.cc:4060) ---
TEST_F(InitMicrotest, CommAbort_NullComm_ReturnsSuccessWithoutLaunching) {
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  EXPECT_EQ(ncclSuccess, ncclCommAbort_impl(nullptr));
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommAbort_ValidComm_RaisesEveryAbortFlagAndLaunchesReclaim) {
  Teardown_LifecycleComm c;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  EXPECT_EQ(ncclSuccess, ncclCommAbort_impl(c.get()));
  EXPECT_EQ(1u, c.abortFlag());
  EXPECT_EQ(1u, c.abortFlagDev());
  EXPECT_EQ(1u, c.childAbortFlag());
  EXPECT_EQ(1u, c.childAbortFlagDev());
  EXPECT_EQ(1u, c.get()->destroyFlag);
  EXPECT_EQ(1, rec.calls);
  EXPECT_EQ(Teardown_JobFn(commReclaim), rec.func);
  EXPECT_EQ(c.get(), reinterpret_cast<ncclCommFinalizeAsyncJob*>(rec.job)->comm);
  rec.Release();
}

// --- ncclCommRevoke_impl (init.cc:4006) ---
TEST_F(InitMicrotest, CommRevoke_UnsupportedFlags_ReturnsInvalidArgumentWithoutRevoking) {
  Teardown_LifecycleComm c;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  EXPECT_EQ(ncclInvalidArgument, ncclCommRevoke_impl(c.get(), NCCL_REVOKE_DEFAULT + 1));
  EXPECT_EQ(0u, c.get()->revokedFlag);
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommRevoke_NullComm_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, ncclCommRevoke_impl(nullptr, NCCL_REVOKE_DEFAULT));
}

TEST_F(InitMicrotest, CommRevoke_DestroyInProgress_ReturnsInvalidArgument) {
  Teardown_LifecycleComm c;
  c.get()->destroyFlag = 1;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  EXPECT_EQ(ncclInvalidArgument, ncclCommRevoke_impl(c.get(), NCCL_REVOKE_DEFAULT));
  EXPECT_EQ(0u, c.get()->revokedFlag);
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommRevoke_FinalizeInProgress_ReturnsInvalidArgument) {
  Teardown_LifecycleComm c;
  c.get()->finalizeCalled = true;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  EXPECT_EQ(ncclInvalidArgument, ncclCommRevoke_impl(c.get(), NCCL_REVOKE_DEFAULT));
  EXPECT_EQ(0u, c.get()->revokedFlag);
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommRevoke_AlreadyRevoked_ReturnsInvalidArgument) {
  Teardown_LifecycleComm c;
  c.get()->revokedFlag = 1;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  EXPECT_EQ(ncclInvalidArgument, ncclCommRevoke_impl(c.get(), NCCL_REVOKE_DEFAULT));
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommRevoke_ValidComm_RaisesAbortFlagsMarksRevokedAndLaunchesRevokeAsync) {
  Teardown_LifecycleComm c;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  ncclResult_t ret = ncclSuccess;
  RcclUnitTesting::CaptureLog([&] { ret = ncclCommRevoke_impl(c.get(), NCCL_REVOKE_DEFAULT); });
  EXPECT_EQ(ncclSuccess, ret);
  EXPECT_EQ(1u, c.get()->revokedFlag);
  EXPECT_TRUE(c.get()->finalizeCalled);
  EXPECT_EQ(1u, c.abortFlag());
  EXPECT_EQ(1u, c.childAbortFlag());
  EXPECT_EQ(1, rec.calls);
  EXPECT_EQ(Teardown_JobFn(commRevokeAsync), rec.func);
  EXPECT_EQ(c.get(), reinterpret_cast<ncclCommRevokeAsyncJob*>(rec.job)->comm);
  rec.Release();
}

TEST_F(InitMicrotest, CommRevoke_ValidComm_RunsRevokeAsyncWhichLowersTheAbortFlagsAgain) {
  Teardown_AllowStreamCaptureExchange();
  Teardown_LifecycleComm c;
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  ncclResult_t ret = ncclSuccess;
  RcclUnitTesting::CaptureLog([&] { ret = ncclCommRevoke_impl(c.get(), NCCL_REVOKE_DEFAULT); });
  EXPECT_EQ(ncclSuccess, ret);
  EXPECT_EQ(1, proxyStop.calls);
  EXPECT_EQ(1u, c.get()->revokedFlag);
  EXPECT_EQ(0u, c.abortFlag());
  EXPECT_EQ(0u, c.childAbortFlag());
}

namespace {
// ncclCudaFree only reaches hipFree when the pointer is untracked and is not its allocation's base address.
class Teardown_DeviceFreeSpy {
 public:
  explicit Teardown_DeviceFreeSpy(ncclComm* comm)
      : memRange_(g_hipMemGetAddressRange,
                  [](hipDeviceptr_t* base, std::size_t* size, hipDeviceptr_t) {
                    if (base) {
                      *base = reinterpret_cast<hipDeviceptr_t>(Dtor_kNotABaseAddress);
                    }
                    if (size) {
                      *size = 0;
                    }
                    return hipSuccess;
                  }),
        deviceFree_(g_hipFree,
                    [this](void* p) {
                      freed_.push_back(p);
                      return hipSuccess;
                    }),
        hostFree_(g_microFree, [comm](void* p) {
          if (p != comm) {
            ::free(p);
          }
        }) {
    Teardown_AllowStreamCaptureExchange();
  }
  Teardown_DeviceFreeSpy(const Teardown_DeviceFreeSpy&) = delete;
  Teardown_DeviceFreeSpy& operator=(const Teardown_DeviceFreeSpy&) = delete;

  const std::vector<void*>& freed() const { return freed_; }

 private:
  std::vector<void*> freed_;
  ScopedHook<hipError_t(hipDeviceptr_t*, std::size_t*, hipDeviceptr_t)> memRange_;
  ScopedHook<hipError_t(void*)> deviceFree_;
  ScopedHook<void(void*)> hostFree_;
};
}  // namespace

// --- commFree's remaining conditional resources ---
TEST_F(InitMicrotest, CommFree_SingleNodeComm_ReleasesBothSizeArraysAndNullsThePointers) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  comm->nNodes = 1;
  // Distinct addresses: equal poisons would let a mutant storing one pointer into the other field pass both checks.
  int localSizes = 0;
  long gatheredSizes = 0;
  comm->localSizes = &localSizes;
  comm->gatheredSizes = &gatheredSizes;
  ASSERT_NE(comm->localSizes, comm->gatheredSizes);

  std::vector<void*> released;
  ScopedHook memFree(g_ncclMemFree, [&](void* p) {
    released.push_back(p);
    return ncclSuccess;
  });

  Teardown_DeviceFreeSpy spy(comm);
  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(std::vector<void*>({&localSizes, &gatheredSizes}), released);
  EXPECT_EQ(nullptr, comm->localSizes);
  EXPECT_EQ(nullptr, comm->gatheredSizes);
  ::free(comm);
}

TEST_F(InitMicrotest, CommFree_MultiNodeComm_ReleasesBothSizeArraysAndNullsThePointers) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  comm->nNodes = 2;
  int localSizes = 0;
  long gatheredSizes = 0;
  comm->localSizes = &localSizes;
  comm->gatheredSizes = &gatheredSizes;
  ASSERT_NE(comm->localSizes, comm->gatheredSizes);

  std::vector<void*> released;
  ScopedHook memFree(g_ncclMemFree, [&](void* p) {
    released.push_back(p);
    return ncclSuccess;
  });

  // commFree frees the comm struct. The spy keeps it alive so the pointer
  // nulling below is still observable.
  Teardown_DeviceFreeSpy spy(comm);
  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(std::vector<void*>({&localSizes, &gatheredSizes}), released);
  EXPECT_EQ(nullptr, comm->localSizes);
  EXPECT_EQ(nullptr, comm->gatheredSizes);
  ::free(comm);
}


TEST_F(InitMicrotest, CommFree_TempBuff_ReleasesItThroughTheCommsMemManager) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  int untracked = 0;
  Dtor_ReleasedManager mgr(&untracked);
  comm->memManager = mgr.get();
  int buf = 0;
  comm->tempBuff = &buf;

  Teardown_DeviceFreeSpy spy(comm);
  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(std::vector<void*>({&buf}), spy.freed());
  EXPECT_EQ(nullptr, comm->tempBuff);
  ::free(comm);
}

TEST_F(InitMicrotest, CommFree_HierarchicalTempBuffer_ReleasesItAndClearsThePointer) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  int untracked = 0;
  Dtor_ReleasedManager mgr(&untracked);
  comm->memManager = mgr.get();
  int buf = 0;
  comm->hierarchicalTempBuffer = &buf;

  Teardown_DeviceFreeSpy spy(comm);
  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(std::vector<void*>({&buf}), spy.freed());
  EXPECT_EQ(nullptr, comm->hierarchicalTempBuffer);
  ::free(comm);
}

TEST_F(InitMicrotest, CommFree_BothTempBuffers_ReleasesTempBuffBeforeTheHierarchicalOne) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  int untracked = 0;
  Dtor_ReleasedManager mgr(&untracked);
  comm->memManager = mgr.get();
  int temp = 0;
  int hierarchical = 0;
  comm->tempBuff = &temp;
  comm->hierarchicalTempBuffer = &hierarchical;

  Teardown_DeviceFreeSpy spy(comm);
  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(std::vector<void*>({&temp, &hierarchical}), spy.freed());
  EXPECT_EQ(nullptr, comm->tempBuff);
  EXPECT_EQ(nullptr, comm->hierarchicalTempBuffer);
  ::free(comm);
}

// commFree releases the fp8 widened ReduceScatter scratch.
TEST_F(InitMicrotest, CommFree_Fp8RsWidenScratch_ReleasesTheScratch) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  int untracked = 0;
  Dtor_ReleasedManager mgr(&untracked);
  comm->memManager = mgr.get();
  int first = 0;
  comm->fp8RsWidenScratch = &first;
  comm->fp8RsWidenScratchBytes = size_t(2) << 20;

  Teardown_DeviceFreeSpy spy(comm);
  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(std::vector<void*>({&first}), spy.freed());
  EXPECT_EQ(0u, comm->fp8RsWidenScratchBytes);
  EXPECT_EQ(nullptr, comm->fp8RsWidenScratch);
  ::free(comm);
}

// rcclFp8RsWidenAllocScratch / rcclFp8RsWidenScratch / rcclFp8RsWidenReleaseScratch, the production functions: the
// scratch is allocated once (in relaxed capture mode, like every ncclCudaMalloc), a call gets it back without
// allocating, and a call that needs more than the agreed size is an error, never an allocation.
TEST_F(InitMicrotest, Fp8RsWidenScratch_AllocatedOnceReturnedToCallsAndReleased) {
  auto comm = std::make_unique<ncclComm>();
  std::vector<std::pair<void*, size_t>> allocs;
  ScopedHook allocation(g_hipExtMallocWithFlags, [&](void** ptr, size_t bytes, unsigned) {
    *ptr = std::malloc(bytes);
    allocs.push_back({*ptr, bytes});
    return *ptr == nullptr ? hipErrorOutOfMemory : hipSuccess;
  });
  std::vector<hipStreamCaptureMode> modes;
  ScopedHook captureMode(g_hipThreadExchangeStreamCaptureMode, [&](hipStreamCaptureMode* mode) {
    modes.push_back(*mode);
    return hipSuccess;
  });
  std::vector<void*> freed;
  ScopedHook memRange(g_hipMemGetAddressRange, [](hipDeviceptr_t* base, std::size_t* size, hipDeviceptr_t) {
    if (base) *base = reinterpret_cast<hipDeviceptr_t>(Dtor_kNotABaseAddress);
    if (size) *size = 0;
    return hipSuccess;
  });
  ScopedHook deviceFree(g_hipFree, [&](void* p) {
    freed.push_back(p);
    return hipSuccess;
  });

  // No scratch: a call is an error.
  comm->fp8RsWidenScratchMax = size_t(2) << 20;
  float* scratch = nullptr;
  EXPECT_EQ(ncclInternalError, rcclFp8RsWidenScratch(comm.get(), 1000, &scratch));

  ASSERT_EQ(ncclSuccess, rcclFp8RsWidenAllocScratch(comm.get(), size_t(3) << 20));
  ASSERT_EQ(1u, allocs.size());
  EXPECT_EQ(size_t(3) << 20, allocs[0].second);
  EXPECT_EQ(size_t(3) << 20, comm->fp8RsWidenScratchBytes);
  ASSERT_FALSE(modes.empty());
  EXPECT_EQ(hipStreamCaptureModeRelaxed, modes[0]);

  // Calls up to the agreed size (2 MiB, below this rank's 3 MiB) get the buffer; nothing is allocated.
  ASSERT_EQ(ncclSuccess, rcclFp8RsWidenScratch(comm.get(), 1000, &scratch));
  EXPECT_EQ(allocs[0].first, static_cast<void*>(scratch));
  ASSERT_EQ(ncclSuccess, rcclFp8RsWidenScratch(comm.get(), size_t(2) << 20, &scratch));
  EXPECT_EQ(allocs[0].first, static_cast<void*>(scratch));
  // Above the agreed size: an error on every rank (the agreed size is the same everywhere), even though this rank's
  // buffer would fit it.
  EXPECT_EQ(ncclInternalError, rcclFp8RsWidenScratch(comm.get(), (size_t(2) << 20) + 1, &scratch));
  EXPECT_EQ(1u, allocs.size());

  ASSERT_EQ(ncclSuccess, rcclFp8RsWidenReleaseScratch(comm.get()));
  EXPECT_EQ(std::vector<void*>{allocs[0].first}, freed);
  EXPECT_EQ(nullptr, comm->fp8RsWidenScratch);
  EXPECT_EQ(0u, comm->fp8RsWidenScratchBytes);
  // Releasing again is a no-op.
  ASSERT_EQ(ncclSuccess, rcclFp8RsWidenReleaseScratch(comm.get()));
  EXPECT_EQ(1u, freed.size());
  for (auto& a : allocs) std::free(a.first);
}

// A failed allocation is reported and leaves the comm without scratch.
TEST_F(InitMicrotest, Fp8RsWidenScratch_FailedAllocationLeavesNoScratch) {
  auto comm = std::make_unique<ncclComm>();
  ScopedHook allocation(g_hipExtMallocWithFlags, [](void** ptr, size_t, unsigned) {
    *ptr = nullptr;
    return hipErrorOutOfMemory;
  });
  ScopedHook captureMode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode*) { return hipSuccess; });
  EXPECT_NE(ncclSuccess, rcclFp8RsWidenAllocScratch(comm.get(), size_t(1) << 20));
  EXPECT_EQ(nullptr, comm->fp8RsWidenScratch);
  EXPECT_EQ(0u, comm->fp8RsWidenScratchBytes);
}

TEST_F(InitMicrotest, CommFree_HierarchicalSubComms_DestroysIntraThenInter) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  auto intra = std::make_unique<ncclComm>();
  auto inter = std::make_unique<ncclComm>();
  comm->hierarchicalIntraComm = intra.get();
  comm->hierarchicalInterComm = inter.get();

  std::vector<ncclComm*> destroyed;
  ScopedHook destroy(g_ncclCommDestroy, [&](ncclComm* c) {
    destroyed.push_back(c);
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(std::vector<ncclComm*>({intra.get(), inter.get()}), destroyed);
}

namespace {
// Eligible parent at rank 11 of 64, on node 1 as local rank 3. It points into
// the caller's rank maps, which must outlive it.
std::unique_ptr<ncclComm> Hier_MakeEligibleParent(int (&rankToNode)[64], int (&rankToLocalRank)[64]) {
  auto parent = std::make_unique<ncclComm>();
  const ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  parent->config = config;
  parent->config.blocking = 0;
  parent->hierarchicalEligible = true;
  parent->nNodes = 8;
  parent->nRanks = 64;
  parent->rank = 11;
  rankToNode[parent->rank] = 1;
  rankToLocalRank[parent->rank] = 3;
  parent->rankToNode = rankToNode;
  parent->rankToLocalRank = rankToLocalRank;
  return parent;
}
}  // namespace

TEST_F(InitMicrotest, EnsureHierarchicalComms_BuildsResourcesSynchronouslyAndRestoresParentState) {
  ScopedHook loadParam(g_loadParam, [](const char* name, int64_t deft) {
    if (std::strcmp(name, "CUMEM_ENABLE") == 0) return int64_t{0};
    return deft;
  });
  g_rcclParamHierarchicalAllGather = 1;
  g_rcclParamHierarchicalReduceScatter = 0;
  int rankToNode[64]{};
  int rankToLocalRank[64]{};
  auto parent = Hier_MakeEligibleParent(rankToNode, rankToLocalRank);
  parent->pxnDisable = 7;

  auto intra = std::make_unique<ncclComm>();
  auto inter = std::make_unique<ncclComm>();
  intra->nRanks = 8;
  inter->nRanks = 8;
  constexpr size_t kTempBufferBytes = size_t{3} << 20;
  std::tuple<int, bool, bool> tempBufferArgs{};
  ScopedHook tempBufferSize(g_rcclHierarchicalTempBufferSize, [&](int nNodes, bool allGather, bool reduceScatter) {
    tempBufferArgs = std::make_tuple(nNodes, allGather, reduceScatter);
    return kTempBufferBytes;
  });
  size_t allocatedBytes = 0;
  ScopedHook allocation(g_hipExtMallocWithFlags, [&](void** ptr, size_t bytes, unsigned) {
    allocatedBytes = bytes;
    *ptr = std::malloc(bytes);
    return *ptr == nullptr ? hipErrorOutOfMemory : hipSuccess;
  });
  ScopedHook captureMode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode*) { return hipSuccess; });
  int splitCalls = 0;
  std::vector<std::pair<int, int>> splitArgs;
  std::vector<bool> forcePatStates;
  ScopedHook split(g_ncclCommSplit, [&](ncclComm_t comm, int color, int key, ncclComm_t* child, ncclConfig_t* config) {
    EXPECT_EQ(parent.get(), comm);
    EXPECT_EQ(1, parent->config.blocking);
    EXPECT_EQ(nullptr, config);
    splitArgs.emplace_back(color, key);
    forcePatStates.push_back(parent->forcePatEnable);
    *child = splitCalls++ == 0 ? intra.get() : inter.get();
    return ncclSuccess;
  });

  ASSERT_EQ(ncclSuccess, rcclEnsureHierarchicalComms(parent.get()));
  EXPECT_EQ(2, splitCalls);
  EXPECT_EQ((std::vector<std::pair<int, int>>{{1, 3}, {3, 1}}), splitArgs);
  EXPECT_EQ((std::vector<bool>{false, true}), forcePatStates);
  EXPECT_EQ(intra.get(), parent->hierarchicalIntraComm);
  EXPECT_EQ(inter.get(), parent->hierarchicalInterComm);
  EXPECT_EQ(parent->pxnDisable, inter->pxnDisable);
  EXPECT_NE(nullptr, parent->hierarchicalTempBuffer);
  EXPECT_EQ(1, tempBufferSize.calls);
  EXPECT_EQ(std::make_tuple(8, true, false), tempBufferArgs);
  EXPECT_EQ(kTempBufferBytes, allocatedBytes);
  EXPECT_TRUE(parent->hierarchicalCommsInitialized);
  EXPECT_EQ(0, parent->config.blocking);
  EXPECT_FALSE(parent->forcePatEnable);

  EXPECT_EQ(ncclSuccess, rcclEnsureHierarchicalComms(parent.get()));
  EXPECT_EQ(2, splitCalls) << "an initialized hierarchy is not rebuilt";
  EXPECT_EQ(hipSuccess, hipFree(parent->hierarchicalTempBuffer));
}

TEST_F(InitMicrotest, EnsureHierarchicalComms_FailureIsNotRetried) {
  int rankToNode[64]{};
  int rankToLocalRank[64]{};
  auto parent = Hier_MakeEligibleParent(rankToNode, rankToLocalRank);

  auto intra = std::make_unique<ncclComm>();
  int splitCalls = 0;
  ScopedHook split(g_ncclCommSplit, [&](ncclComm_t, int, int, ncclComm_t* child, ncclConfig_t*) {
    EXPECT_EQ(1, parent->config.blocking);
    if (splitCalls++ == 0) {
      *child = intra.get();
      return ncclSuccess;
    }
    return ncclSystemError;
  });

  EXPECT_EQ(ncclSystemError, rcclEnsureHierarchicalComms(parent.get()));
  EXPECT_EQ(2, splitCalls);
  EXPECT_FALSE(parent->hierarchicalCommsInitialized);
  EXPECT_FALSE(parent->hierarchicalEligible);
  EXPECT_EQ(0, parent->config.blocking);
  EXPECT_FALSE(parent->forcePatEnable);

  EXPECT_EQ(ncclSuccess, rcclEnsureHierarchicalComms(parent.get()));
  EXPECT_EQ(2, splitCalls) << "the failed collective split must not be retried";
}

TEST_F(InitMicrotest, EnsureHierarchicalComms_AllocationFailureLeavesTheHierarchyUninitialized) {
  ScopedHook loadParam(g_loadParam, [](const char* name, int64_t deft) {
    if (std::strcmp(name, "CUMEM_ENABLE") == 0) return int64_t{0};
    return deft;
  });
  int rankToNode[64]{};
  int rankToLocalRank[64]{};
  auto parent = Hier_MakeEligibleParent(rankToNode, rankToLocalRank);
  auto intra = std::make_unique<ncclComm>();
  auto inter = std::make_unique<ncclComm>();
  int splitCalls = 0;
  ScopedHook split(g_ncclCommSplit, [&](ncclComm_t, int, int, ncclComm_t* child, ncclConfig_t*) {
    *child = splitCalls++ == 0 ? intra.get() : inter.get();
    return ncclSuccess;
  });
  ScopedHook allocation(g_hipExtMallocWithFlags, [](void** ptr, size_t, unsigned) {
    *ptr = nullptr;
    return hipErrorOutOfMemory;
  });
  ScopedHook captureMode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode*) { return hipSuccess; });

  EXPECT_NE(ncclSuccess, rcclEnsureHierarchicalComms(parent.get()));
  EXPECT_EQ(2, splitCalls);
  EXPECT_EQ(1, allocation.calls);
  EXPECT_EQ(nullptr, parent->hierarchicalTempBuffer);
  EXPECT_FALSE(parent->hierarchicalCommsInitialized);
  EXPECT_FALSE(parent->hierarchicalEligible);
}

// Lazy setup reserves the temp buffer before its readiness vote; the build keeps it.
TEST_F(InitMicrotest, EnsureHierarchicalComms_KeepsAReservedTempBuffer) {
  ScopedHook loadParam(g_loadParam, [](const char* name, int64_t deft) {
    if (std::strcmp(name, "CUMEM_ENABLE") == 0) return int64_t{0};
    return deft;
  });
  int rankToNode[64]{};
  int rankToLocalRank[64]{};
  auto parent = Hier_MakeEligibleParent(rankToNode, rankToLocalRank);
  auto intra = std::make_unique<ncclComm>();
  auto inter = std::make_unique<ncclComm>();
  int splitCalls = 0;
  ScopedHook split(g_ncclCommSplit, [&](ncclComm_t, int, int, ncclComm_t* child, ncclConfig_t*) {
    *child = splitCalls++ == 0 ? intra.get() : inter.get();
    return ncclSuccess;
  });
  ScopedHook allocation(g_hipExtMallocWithFlags, [](void** ptr, size_t bytes, unsigned) {
    *ptr = std::malloc(bytes);
    return *ptr == nullptr ? hipErrorOutOfMemory : hipSuccess;
  });
  ScopedHook captureMode(g_hipThreadExchangeStreamCaptureMode, [](hipStreamCaptureMode*) { return hipSuccess; });

  ASSERT_EQ(ncclSuccess, rcclReserveHierarchicalTempBuffer(parent.get()));
  ASSERT_EQ(ncclSuccess, rcclReserveHierarchicalTempBuffer(parent.get()));
  void* reserved = parent->hierarchicalTempBuffer;
  EXPECT_NE(nullptr, reserved);
  EXPECT_EQ(0, splitCalls) << "reserving the buffer is local to the rank";

  ASSERT_EQ(ncclSuccess, rcclEnsureHierarchicalComms(parent.get()));
  EXPECT_EQ(2, splitCalls);
  EXPECT_EQ(1, allocation.calls);
  EXPECT_EQ(reserved, parent->hierarchicalTempBuffer);
  EXPECT_TRUE(parent->hierarchicalCommsInitialized);
  EXPECT_EQ(hipSuccess, hipFree(parent->hierarchicalTempBuffer));
}

TEST_F(InitMicrotest, CommFree_SymmetricSupport_FinalizesSymmetricResources) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  comm->symmetricSupport = true;
  ncclComm* finalized = nullptr;
  ScopedHook symk(g_symkFinalize, [&](ncclComm* c) {
    finalized = c;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(comm, finalized);
  EXPECT_EQ(1, symk.calls);
}

TEST_F(InitMicrotest, CommFree_NoSymmetricSupport_SkipsSymmetricFinalize) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  comm->symmetricSupport = false;
  ScopedHook symk(g_symkFinalize, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_EQ(0, symk.calls);
}

// AICOMRCCL-2739: a plugin finalize error is returned after the sharedRes frees.
// Host finalize's error wins when both fail. RMA proxy finalize still aborts.
TEST_F(InitMicrotest, CommFree_GinPluginFinalizeError_ReturnedAfterTeardown) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  g_ncclGinFinalizeResult = ncclSystemError;

  std::vector<int> ran;
  Teardown_DtorNode node{};
  node.base.fn = Teardown_RecordingDtor;
  node.id = 1;
  node.log = &ran;
  node.result = ncclSuccess;
  comm->destructorHead = &node.base;

  EXPECT_EQ(ncclSystemError, commFree(comm));
  EXPECT_EQ(1, g_ncclGinHostFinalizeCalls);
  EXPECT_EQ(1, g_ncclGinFinalizeCalls);
  EXPECT_EQ(std::vector<int>({1}), ran);
}

TEST_F(InitMicrotest, CommFree_GinHostFinalizeError_WinsOverPluginFinalizeError) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  g_ncclGinHostFinalizeResult = ncclSystemError;
  g_ncclGinFinalizeResult = ncclInternalError;

  EXPECT_EQ(ncclSystemError, commFree(comm));
  EXPECT_EQ(1, g_ncclGinHostFinalizeCalls);
  EXPECT_EQ(1, g_ncclGinFinalizeCalls);
}

TEST_F(InitMicrotest, CommFree_RmaProxyFinalizeError_AbortsBeforePluginFinalize) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  g_ncclGinHostFinalizeResult = ncclSystemError;
  g_ncclRmaProxyFinalizeResult = ncclInternalError;

  EXPECT_EQ(ncclInternalError, commFree(comm));
  EXPECT_EQ(1, g_ncclGinHostFinalizeCalls);
  EXPECT_EQ(1, g_ncclRmaProxyFinalizeCalls);
  EXPECT_EQ(0, g_ncclGinFinalizeCalls);
  EXPECT_EQ(2, abortRef);
  // commFree returned before the sharedRes and memory-stack teardown; release what it left.
  free(comm->sharedRes->tpRankToLocalRank);
  free(comm->sharedRes);
  free(comm->topParentRanks);
  ncclMemoryStackDestruct(&comm->memPermanent);
  free(comm);
}

TEST_F(InitMicrotest, CommFree_SymmetricFinalizeFails_PropagatesAfterTeardown) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  comm->symmetricSupport = true;
  ScopedHook symk(g_symkFinalize, [](ncclComm*) { return ncclInternalError; });

  EXPECT_EQ(ncclInternalError, commFree(comm));
  EXPECT_EQ(1, symk.calls);
  EXPECT_EQ(1, abortRef) << "commFree must finish teardown after reporting the finalize error";
}

namespace {
// The payload records that the join really happened, not merely that the pointer was non-null.
struct Teardown_ProxyThreads {
  std::unique_ptr<ncclProxyState> state{new ncclProxyState{}};
  bool mainRan = false;
  bool udsRan = false;

  Teardown_ProxyThreads() = default;
  Teardown_ProxyThreads(const Teardown_ProxyThreads&) = delete;
  Teardown_ProxyThreads& operator=(const Teardown_ProxyThreads&) = delete;

  // ncclProxyState holds both threads by value with no destructor, so an unjoined one terminates the binary.
  ~Teardown_ProxyThreads() {
    if (state == nullptr) {
      return;
    }
    if (state->thread.joinable()) {
      state->thread.join();
    }
    if (state->threadUDS.joinable()) {
      state->threadUDS.join();
    }
  }

  void Attach(ncclComm* comm) {
    state->thread = std::thread([this] { mainRan = true; });
    state->threadUDS = std::thread([this] { udsRan = true; });
    comm->proxyState = state.get();
    comm->proxyRefCountOld = 0;
  }
};
}  // namespace

TEST_F(InitMicrotest, CommFree_ProxyThreadsRunning_JoinsBothBeforeReturning) {
  ncclComm* comm = nullptr;
  uint32_t abortFlag = 0;
  int abortRef = 2;
  ASSERT_NO_FATAL_FAILURE(Teardown_MakeFreeableComm(&comm, &abortFlag, &abortRef));
  Teardown_ProxyThreads proxy;
  proxy.Attach(comm);

  EXPECT_EQ(ncclSuccess, commFree(comm));
  EXPECT_TRUE(proxy.mainRan);
  EXPECT_TRUE(proxy.udsRan);
  EXPECT_FALSE(proxy.state->thread.joinable());
  EXPECT_FALSE(proxy.state->threadUDS.joinable());
}

TEST_F(InitMicrotest, CommRevokeAsync_ProxyThreadsRunning_JoinsBothAfterStoppingProxy) {
  Teardown_AllowStreamCaptureExchange();
  Teardown_LifecycleComm c;
  Teardown_ProxyThreads proxy;
  proxy.Attach(c.get());
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  EXPECT_EQ(ncclSuccess, Teardown_RunRevokeAsync(c.get()));
  EXPECT_TRUE(proxy.mainRan);
  EXPECT_TRUE(proxy.udsRan);
  EXPECT_FALSE(proxy.state->thread.joinable());
  EXPECT_FALSE(proxy.state->threadUDS.joinable());
}

// --- commReclaim's revoked-comm drain and its cleanup-failure report ---
TEST_F(InitMicrotest, CommReclaim_RevokedCommWithPersistentRefs_PollsUntilTheyClear) {
  const int kChainLength = 1;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  ncclComm* comm = members[0].comm;
  comm->finalizeCalled = true;
  comm->revokedFlag = 1;
  comm->localPersistentRefs = 1;

  static Teardown_CommCallback clearRefs;
  clearRefs = {};
  clearRefs.base.fn = [](ncclComm* c, ncclCommCallback*) {
    c->localPersistentRefs = 0;
    return ncclSuccess;
  };
  ncclIntruQueueMpscEnqueue(&comm->callbackQueue, &clearRefs.base);

  EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(comm));
  EXPECT_EQ(1, members[0].rec.finalizeCalls);
}

TEST_F(InitMicrotest, CommReclaim_RevokedCommWithGraphStillHeld_DefersCleanupUntilThePlanIsReleased) {
  const int kChainLength = 1;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  ncclComm* comm = members[0].comm;
  comm->finalizeCalled = true;
  comm->revokedFlag = 1;
  Teardown_HeldGraph graph;
  graph.Attach(comm, ncclPersistentPlanRefLive);

  auto snapshotTasks = [] {
    std::vector<int> tids;
    DIR* dir = opendir("/proc/self/task");
    if (dir == nullptr) return tids;
    while (dirent* ent = readdir(dir)) {
      if (ent->d_name[0] == '.') continue;
      tids.push_back(std::atoi(ent->d_name));
    }
    closedir(dir);
    return tids;
  };
  std::vector<int> tasksBefore = snapshotTasks();
  EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(comm));
  EXPECT_EQ(0, graph.reclaimed);
  EXPECT_EQ(0, members[0].rec.finalizeCalls);
  int reaperTid = -1;
  for (int i = 0; i < 100 && reaperTid < 0; ++i) {
    for (int tid : snapshotTasks()) {
      if (std::find(tasksBefore.begin(), tasksBefore.end(), tid) == tasksBefore.end()) {
        reaperTid = tid;
        break;
      }
    }
    if (reaperTid < 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_GE(reaperTid, 0);
  ncclIntruQueueMpscEnqueue(&comm->callbackQueue, &graph.plan.reclaimer);
  for (int i = 0; i < 400; ++i) {
    std::string taskPath = "/proc/self/task/" + std::to_string(reaperTid);
    DIR* task = opendir(taskPath.c_str());
    bool alive = task != nullptr;
    if (task != nullptr) closedir(task);
    if (members[0].rec.finalizeCalls != 0 && !alive) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(1, graph.reclaimed);
  EXPECT_EQ(1, members[0].rec.finalizeCalls);
  EXPECT_EQ(ncclPersistentPlanRefOrphaned, graph.ref->state);
  EXPECT_EQ(1, graph.ref->refCount);
  ncclPersistentPlanRefDrop(graph.ref);
}

TEST_F(InitMicrotest, CommReclaim_AbortWithGraphStillHeld_DefersCleanupUntilThePlanIsReleased) {
  Teardown_AllowStreamCaptureExchange();
  const int kChainLength = 1;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  ncclComm* comm = members[0].comm;
  comm->initState = ncclSuccess;
  members[0].abortFlag = 1;
  Teardown_HeldGraph graph;
  graph.Attach(comm, ncclPersistentPlanRefLive);
  ScopedHook collTrace(g_collTraceDestroy, [](ncclComm*) { return ncclSuccess; });
  ScopedHook proxyStop(g_ncclProxyStop, [](ncclComm*) { return ncclSuccess; });

  auto snapshotTasks = [] {
    std::vector<int> tids;
    DIR* dir = opendir("/proc/self/task");
    if (dir == nullptr) return tids;
    while (dirent* ent = readdir(dir)) {
      if (ent->d_name[0] == '.') continue;
      tids.push_back(std::atoi(ent->d_name));
    }
    closedir(dir);
    return tids;
  };
  std::vector<int> tasksBefore = snapshotTasks();
  EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(comm));
  EXPECT_EQ(0, graph.reclaimed);
  EXPECT_EQ(0, members[0].rec.finalizeCalls);
  EXPECT_EQ(1, proxyStop.calls);
  int reaperTid = -1;
  for (int i = 0; i < 100 && reaperTid < 0; ++i) {
    for (int tid : snapshotTasks()) {
      if (std::find(tasksBefore.begin(), tasksBefore.end(), tid) == tasksBefore.end()) {
        reaperTid = tid;
        break;
      }
    }
    if (reaperTid < 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_GE(reaperTid, 0);
  ncclIntruQueueMpscEnqueue(&comm->callbackQueue, &graph.plan.reclaimer);
  for (int i = 0; i < 400; ++i) {
    std::string taskPath = "/proc/self/task/" + std::to_string(reaperTid);
    DIR* task = opendir(taskPath.c_str());
    bool alive = task != nullptr;
    if (task != nullptr) closedir(task);
    if (members[0].rec.finalizeCalls != 0 && !alive) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(1, graph.reclaimed);
  EXPECT_EQ(1, members[0].rec.finalizeCalls);
  EXPECT_EQ(ncclPersistentPlanRefOrphaned, graph.ref->state);
  EXPECT_EQ(1, graph.ref->refCount);
  ncclPersistentPlanRefDrop(graph.ref);
}

TEST_F(InitMicrotest, CommReclaim_RevokedCommLegacyCallbackFails_WarnsAndKeepsDraining) {
  const int kChainLength = 1;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  members[0].comm->finalizeCalled = true;
  members[0].comm->revokedFlag = 1;

  static int drained;
  drained = 0;
  Teardown_CommCallback cbs[2]{};
  cbs[0].base.fn = [](ncclComm*, ncclCommCallback*) {
    drained++;
    return ncclSystemError;
  };
  cbs[1].base.fn = [](ncclComm*, ncclCommCallback*) {
    drained++;
    return ncclSuccess;
  };
  ncclIntruQueueEnqueue(&members[0].comm->legacyRegCleanupQueue, &cbs[0].base);
  ncclIntruQueueEnqueue(&members[0].comm->legacyRegCleanupQueue, &cbs[1].base);

  const std::string log =
      RcclUnitTesting::CaptureLog([&] { EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(members[0].comm)); });
  EXPECT_EQ(2, drained);
  EXPECT_TRUE(LogHas(log, "commReclaim: legacy IPC cleanup callback failed comm")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, CommReclaim_CommCleanupFails_WarnsAndStillCleansTheRestOfTheChain) {
  Teardown_AllowStreamCaptureExchange();
  const int kChainLength = 2;
  Teardown_ChainMember members[kChainLength];
  ASSERT_NO_FATAL_FAILURE(BuildCommChain(members, kChainLength));
  members[0].comm->finalizeRankCnt = kChainLength - 1;
  ncclComm* firstComm = members[0].comm;
  ScopedHook unload(g_ncclTunerPluginUnload,
                    [firstComm](ncclComm* c) { return c == firstComm ? ncclSystemError : ncclSuccess; });

  const std::string log =
      CaptureInfoLog([&] { EXPECT_EQ(ncclSuccess, Teardown_RunReclaim(members[1].comm)); });
  // NCCL 2.32 raised this to ATTN and dropped the "commReclaim: " prefix.
  EXPECT_TRUE(LogHas(log, "cleanup comm")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "failed in destroy/abort, error")) << "actual log:\n" << log;
  EXPECT_EQ(1, members[1].rec.finalizeCalls);
  members[0].comm->tuner = nullptr;
  EXPECT_EQ(ncclSuccess, commFree(members[0].comm));
}

// --- the non-blocking failure paths of revoke and abort ---
TEST_F(InitMicrotest, CommRevoke_JobAllocationFails_PropagatesAndPublishesTheAsyncError) {
  Teardown_LifecycleComm c;
  c.get()->config.blocking = 0;
  g_callocFailAt = g_callocCallIndex;  // the job calloc is the next one the UUT reaches

  ncclResult_t ret = ncclSuccess;
  RcclUnitTesting::CaptureLog([&] { ret = ncclCommRevoke_impl(c.get(), NCCL_REVOKE_DEFAULT); });
  EXPECT_EQ(ncclSystemError, ret);
  EXPECT_EQ(ncclSystemError, c.get()->asyncResult);
  EXPECT_EQ(1u, c.get()->revokedFlag);
}

TEST_F(InitMicrotest, CommAbort_LaunchFails_PropagatesTheLaunchError) {
  Teardown_LifecycleComm c;
  Teardown_LaunchRecord rec;
  rec.result = ncclSystemError;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));

  EXPECT_EQ(ncclSystemError, ncclCommAbort_impl(c.get()));
  EXPECT_EQ(1, rec.calls);
  EXPECT_EQ(1u, c.abortFlag());
  rec.Release();
}

// The launch failure is the only fail-path arrival that is guaranteed to have allocated the job.
// envConfigOverride (init.cc:2963): the NCCL_* env and ncclConfig_t validation ladders.

namespace {
// NCCL_CONFIG_UNDEF_INT is INT_MIN, so an undefined config field always trips the 0/1 clamps at :3189 and :3194.
constexpr char Env_kUndefSplitShareLog[] = "splitShare -2147483648 is not a valid value 0/1, set it to 0";
constexpr char Env_kUndefCollnetLog[] = "collnetEnable -2147483648 is not a valid value 0/1, set it to 0";

// Large enough that a minCTAs case never trips the min > max clamp at :3183.
constexpr int Env_kAmpleMaxCTAs = 64;

}  // namespace

TEST_F(InitMicrotest, EnvConfigOverride_CgaInRangeConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"CGA_CLUSTER_SIZE", 4}});
  EXPECT_EQ(ncclSuccess, c.result());
  EXPECT_EQ(4, c.config().cgaClusterSize);
  EXPECT_FALSE(LogHas(log, "cgaClusterSize reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CgaInRangeConfigSet_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().cgaClusterSize = 2;
  const std::string log = c.RunCapturingLog({{"CGA_CLUSTER_SIZE", 4}});
  EXPECT_EQ(4, c.config().cgaClusterSize);
  EXPECT_TRUE(LogHas(log, "Comm config cgaClusterSize reset to NCCL_MAX_CGA_CLUSTER_SIZE=4"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CgaAtUpperBound_AcceptedNotClamped) {
  ConfigComm c;
  c.config().cgaClusterSize = 2;
  const std::string log = c.RunCapturingLog({{"CGA_CLUSTER_SIZE", NCCL_MAX_CGA_CLUSTER_SIZE}});
  EXPECT_EQ(NCCL_MAX_CGA_CLUSTER_SIZE, c.config().cgaClusterSize);
  EXPECT_TRUE(LogHas(log, "Comm config cgaClusterSize reset to NCCL_MAX_CGA_CLUSTER_SIZE=8"))
      << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "is too big")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CgaAtLowerBound_AcceptedAndOverwritesConfig) {
  ConfigComm c;
  c.config().cgaClusterSize = 2;
  EXPECT_EQ(ncclSuccess, c.Run({{"CGA_CLUSTER_SIZE", 0}}));
  EXPECT_EQ(0, c.config().cgaClusterSize);
}

TEST_F(InitMicrotest, EnvConfigOverride_CgaAboveMax_ClampsToMaxAndLogs) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"CGA_CLUSTER_SIZE", NCCL_MAX_CGA_CLUSTER_SIZE + 1}});
  EXPECT_EQ(NCCL_MAX_CGA_CLUSTER_SIZE, c.config().cgaClusterSize);
  EXPECT_TRUE(LogHas(log, "NCCL_CGA_CLUSTER_SIZE value 9 is too big. Limiting value to 8."))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CgaNegative_LeavesConfigUntouched) {
  ConfigComm c;
  c.config().cgaClusterSize = 2;
  const std::string log = c.RunCapturingLog({{"CGA_CLUSTER_SIZE", -1}});
  EXPECT_EQ(2, c.config().cgaClusterSize);
  EXPECT_FALSE(LogHas(log, "cgaClusterSize")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "CGA_CLUSTER_SIZE")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MinCTAsPositiveConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  c.config().maxCTAs = Env_kAmpleMaxCTAs;
  const std::string log = c.RunCapturingLog({{"MIN_CTAS", 7}});
  EXPECT_EQ(7, c.config().minCTAs);
  EXPECT_EQ(Env_kAmpleMaxCTAs, c.config().maxCTAs);
  EXPECT_FALSE(LogHas(log, "minCTAs reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MinCTAsPositiveConfigSet_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().minCTAs = 3;
  c.config().maxCTAs = Env_kAmpleMaxCTAs;
  const std::string log = c.RunCapturingLog({{"MIN_CTAS", 7}});
  EXPECT_EQ(7, c.config().minCTAs);
  EXPECT_TRUE(LogHas(log, "Comm config minCTAs reset to NCCL_MIN_CTAS=7")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MinCTAsZero_KeepsConfigAndLogsTooLow) {
  ConfigComm c;
  c.config().minCTAs = 5;
  c.config().maxCTAs = Env_kAmpleMaxCTAs;
  const std::string log = c.RunCapturingLog({{"MIN_CTAS", 0}});
  EXPECT_EQ(5, c.config().minCTAs);
  EXPECT_TRUE(LogHas(log, "NCCL_MIN_CTAS 0 is too low, leaving it set at 5")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MinCTAsNegative_KeepsConfigAndLogsTooLow) {
  ConfigComm c;
  c.config().minCTAs = 5;
  c.config().maxCTAs = Env_kAmpleMaxCTAs;
  const std::string log = c.RunCapturingLog({{"MIN_CTAS", -3}});
  EXPECT_EQ(5, c.config().minCTAs);
  EXPECT_TRUE(LogHas(log, "NCCL_MIN_CTAS -3 is too low, leaving it set at 5")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MaxCTAsPositiveConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"MAX_CTAS", 9}});
  EXPECT_EQ(9, c.config().maxCTAs);
  EXPECT_FALSE(LogHas(log, "maxCTAs reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MaxCTAsPositiveConfigSet_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().maxCTAs = 3;
  const std::string log = c.RunCapturingLog({{"MAX_CTAS", 9}});
  EXPECT_EQ(9, c.config().maxCTAs);
  EXPECT_TRUE(LogHas(log, "Comm config maxCTAs reset to NCCL_MAX_CTAS=9")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MaxCTAsZero_KeepsConfigAndLogsTooLow) {
  ConfigComm c;
  c.config().maxCTAs = 5;
  const std::string log = c.RunCapturingLog({{"MAX_CTAS", 0}});
  EXPECT_EQ(5, c.config().maxCTAs);
  EXPECT_TRUE(LogHas(log, "NCCL_MAX_CTAS 0 is too low, leaving it set at 5")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MaxCTAsNegative_KeepsConfigAndLogsTooLow) {
  ConfigComm c;
  c.config().maxCTAs = 5;
  const std::string log = c.RunCapturingLog({{"MAX_CTAS", -3}});
  EXPECT_EQ(5, c.config().maxCTAs);
  EXPECT_TRUE(LogHas(log, "NCCL_MAX_CTAS -3 is too low, leaving it set at 5")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MinAndMaxCTAsBothSet_EachTakesItsOwnValue) {
  ConfigComm c;
  c.config().minCTAs = 1;
  c.config().maxCTAs = 2;
  EXPECT_EQ(ncclSuccess, c.Run({{"MIN_CTAS", 6}, {"MAX_CTAS", 11}}));
  EXPECT_EQ(6, c.config().minCTAs);
  EXPECT_EQ(11, c.config().maxCTAs);
}

TEST_F(InitMicrotest, EnvConfigOverride_NChannelsPerNetPeerPositiveConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"NCHANNELS_PER_NET_PEER", 3}});
  EXPECT_EQ(3, c.config().nChannelsPerNetPeer);
  EXPECT_FALSE(LogHas(log, "nChannelsPerNetPeer reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NChannelsPerNetPeerPositiveConfigSet_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().nChannelsPerNetPeer = 1;
  const std::string log = c.RunCapturingLog({{"NCHANNELS_PER_NET_PEER", 3}});
  EXPECT_EQ(3, c.config().nChannelsPerNetPeer);
  EXPECT_TRUE(LogHas(log, "Comm config nChannelsPerNetPeer reset to NCCL_NCHANNELS_PER_NET_PEER=3"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NChannelsPerNetPeerZero_KeepsConfigAndLogsTooLow) {
  ConfigComm c;
  c.config().nChannelsPerNetPeer = 2;
  const std::string log = c.RunCapturingLog({{"NCHANNELS_PER_NET_PEER", 0}});
  EXPECT_EQ(2, c.config().nChannelsPerNetPeer);
  EXPECT_TRUE(LogHas(log, "NCCL_NCHANNELS_PER_NET_PEER 0 is too low, leaving it set at 2"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NChannelsPerNetPeerNegative_KeepsConfigAndLogsTooLow) {
  ConfigComm c;
  c.config().nChannelsPerNetPeer = 2;
  const std::string log = c.RunCapturingLog({{"NCHANNELS_PER_NET_PEER", -5}});
  EXPECT_EQ(2, c.config().nChannelsPerNetPeer);
  EXPECT_TRUE(LogHas(log, "NCCL_NCHANNELS_PER_NET_PEER -5 is too low, leaving it set at 2"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NvlinkCentricSchedOneConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"NVLINK_UTIL_CENTRIC_SCHED_ENABLE", 1}});
  EXPECT_EQ(1, c.config().nvlinkCentricSched);
  EXPECT_FALSE(LogHas(log, "nvlinkCentricSched reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NvlinkCentricSchedZeroConfigOne_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().nvlinkCentricSched = 1;
  const std::string log = c.RunCapturingLog({{"NVLINK_UTIL_CENTRIC_SCHED_ENABLE", 0}});
  EXPECT_EQ(0, c.config().nvlinkCentricSched);
  EXPECT_TRUE(LogHas(log, "Comm config nvlinkCentricSched reset to NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE=0"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NvlinkCentricSchedOneConfigZero_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().nvlinkCentricSched = 0;
  const std::string log = c.RunCapturingLog({{"NVLINK_UTIL_CENTRIC_SCHED_ENABLE", 1}});
  EXPECT_EQ(1, c.config().nvlinkCentricSched);
  EXPECT_TRUE(LogHas(log, "Comm config nvlinkCentricSched reset to NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE=1"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NvlinkCentricSchedTwo_KeepsConfigAndLogsNotValid) {
  ConfigComm c;
  c.config().nvlinkCentricSched = 1;
  const std::string log = c.RunCapturingLog({{"NVLINK_UTIL_CENTRIC_SCHED_ENABLE", 2}});
  EXPECT_EQ(1, c.config().nvlinkCentricSched);
  EXPECT_TRUE(LogHas(log, "NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE 2 is not valid, leaving it set at 1"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NvlinkCentricSchedNegative_KeepsConfigAndLogsNotValid) {
  ConfigComm c;
  c.config().nvlinkCentricSched = 0;
  const std::string log = c.RunCapturingLog({{"NVLINK_UTIL_CENTRIC_SCHED_ENABLE", -1}});
  EXPECT_EQ(0, c.config().nvlinkCentricSched);
  EXPECT_TRUE(LogHas(log, "NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE -1 is not valid, leaving it set at 0"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_GraphMixingSupportOneConfigUndef_SetsUsageModeTwoSilently) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"GRAPH_MIXING_SUPPORT", 1}});
  EXPECT_EQ(2, c.config().graphUsageMode);
  EXPECT_FALSE(LogHas(log, "graphUsageMode reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_GraphMixingSupportOneConfigSet_SetsUsageModeTwoAndLogsReset) {
  ConfigComm c;
  c.config().graphUsageMode = 7;
  const std::string log = c.RunCapturingLog({{"GRAPH_MIXING_SUPPORT", 1}});
  EXPECT_EQ(2, c.config().graphUsageMode);
  EXPECT_TRUE(LogHas(log, "Comm config graphUsageMode reset to 2 by NCCL_GRAPH_MIXING_SUPPORT=1"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_GraphMixingSupportZeroConfigSet_SetsUsageModeZeroAndLogsReset) {
  ConfigComm c;
  c.config().graphUsageMode = 7;
  const std::string log = c.RunCapturingLog({{"GRAPH_MIXING_SUPPORT", 0}});
  EXPECT_EQ(0, c.config().graphUsageMode);
  EXPECT_TRUE(LogHas(log, "Comm config graphUsageMode reset to 0 by NCCL_GRAPH_MIXING_SUPPORT=0"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_GraphMixingSupportInvalid_KeepsUsageModeAndLogsNotValid) {
  ConfigComm c;
  c.config().graphUsageMode = 7;
  const std::string log = c.RunCapturingLog({{"GRAPH_MIXING_SUPPORT", 5}});
  EXPECT_EQ(7, c.config().graphUsageMode);
  EXPECT_TRUE(LogHas(log, "NCCL_GRAPH_MIXING_SUPPORT 5 is not valid, leaving it set at 7"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NumRmaCtxPositive_AssignsWithoutDisabledLog) {
  ConfigComm c;
  c.config().numRmaCtx = 9;
  const std::string log = c.RunCapturingLog({{"NUM_RMA_CTX", 4}});
  EXPECT_EQ(4, c.config().numRmaCtx);
  EXPECT_FALSE(LogHas(log, "RMA disabled")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NumRmaCtxZero_AssignsZeroAndLogsRmaDisabled) {
  ConfigComm c;
  c.config().numRmaCtx = 9;
  const std::string log = c.RunCapturingLog({{"NUM_RMA_CTX", 0}});
  EXPECT_EQ(0, c.config().numRmaCtx);
  EXPECT_TRUE(LogHas(log, "NCCL_NUM_RMA_CTX=0, RMA disabled for this communicator")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NumRmaCtxNegative_KeepsConfigAndLogsTooLow) {
  ConfigComm c;
  c.config().numRmaCtx = 9;
  const std::string log = c.RunCapturingLog({{"NUM_RMA_CTX", -1}});
  EXPECT_EQ(9, c.config().numRmaCtx);
  EXPECT_TRUE(LogHas(log, "NCCL_NUM_RMA_CTX -1 is too low, leaving it set at 9")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "RMA disabled")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MaxP2pPeersPositiveConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"P2P_MAX_PEERS", 6}});
  EXPECT_EQ(6, c.config().maxP2pPeers);
  EXPECT_FALSE(LogHas(log, "maxP2pPeers reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MaxP2pPeersPositiveConfigSet_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().maxP2pPeers = 2;
  const std::string log = c.RunCapturingLog({{"P2P_MAX_PEERS", 6}});
  EXPECT_EQ(6, c.config().maxP2pPeers);
  EXPECT_TRUE(LogHas(log, "Comm config maxP2pPeers reset to NCCL_P2P_MAX_PEERS=6")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MaxP2pPeersZero_KeepsConfigAndLogsTooLow) {
  ConfigComm c;
  c.config().maxP2pPeers = 2;
  const std::string log = c.RunCapturingLog({{"P2P_MAX_PEERS", 0}});
  EXPECT_EQ(2, c.config().maxP2pPeers);
  EXPECT_TRUE(LogHas(log, "NCCL_P2P_MAX_PEERS 0 is too low, leaving it set at 2")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MaxP2pPeersNegative_KeepsConfigAndLogsTooLow) {
  ConfigComm c;
  c.config().maxP2pPeers = 2;
  const std::string log = c.RunCapturingLog({{"P2P_MAX_PEERS", -4}});
  EXPECT_EQ(2, c.config().maxP2pPeers);
  EXPECT_TRUE(LogHas(log, "NCCL_P2P_MAX_PEERS -4 is too low, leaving it set at 2")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_GraphStreamOrderingParamUndefined_LeavesConfigUntouched) {
  ConfigComm c;
  c.config().graphStreamOrdering = 1;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(1, c.config().graphStreamOrdering);
  EXPECT_FALSE(LogHas(log, "GRAPH_STREAM_ORDERING")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_GraphStreamOrderingZeroConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"GRAPH_STREAM_ORDERING", 0}});
  EXPECT_EQ(0, c.config().graphStreamOrdering);
  EXPECT_FALSE(LogHas(log, "graphStreamOrdering reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_GraphStreamOrderingOneConfigZero_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().graphStreamOrdering = 0;
  const std::string log = c.RunCapturingLog({{"GRAPH_STREAM_ORDERING", 1}});
  EXPECT_EQ(1, c.config().graphStreamOrdering);
  EXPECT_TRUE(LogHas(log, "Comm config graphStreamOrdering reset to NCCL_GRAPH_STREAM_ORDERING=1"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_GraphStreamOrderingZeroConfigOne_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().graphStreamOrdering = 1;
  const std::string log = c.RunCapturingLog({{"GRAPH_STREAM_ORDERING", 0}});
  EXPECT_EQ(0, c.config().graphStreamOrdering);
  EXPECT_TRUE(LogHas(log, "Comm config graphStreamOrdering reset to NCCL_GRAPH_STREAM_ORDERING=0"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_GraphStreamOrderingTwo_KeepsConfigAndLogsNotValid) {
  ConfigComm c;
  c.config().graphStreamOrdering = 1;
  const std::string log = c.RunCapturingLog({{"GRAPH_STREAM_ORDERING", 2}});
  EXPECT_EQ(1, c.config().graphStreamOrdering);
  EXPECT_TRUE(LogHas(log, "NCCL_GRAPH_STREAM_ORDERING 2 is not valid, leaving it set at 1"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_GraphStreamOrderingNegative_KeepsConfigAndLogsNotValid) {
  ConfigComm c;
  c.config().graphStreamOrdering = 0;
  const std::string log = c.RunCapturingLog({{"GRAPH_STREAM_ORDERING", -1}});
  EXPECT_EQ(0, c.config().graphStreamOrdering);
  EXPECT_TRUE(LogHas(log, "NCCL_GRAPH_STREAM_ORDERING -1 is not valid, leaving it set at 0"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NetEnvUnsetConfigUndef_LeavesNetNameNull) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(nullptr, c.config().netName);
  EXPECT_FALSE(LogHas(log, "netName reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NetEnvSetConfigUndef_CopiesEnvValueWithoutResetLog) {
  ConfigComm c;
  SetMicroEnv("NCCL_NET", "Socket");
  const std::string log = c.RunCapturingLog({});
  ASSERT_NE(nullptr, c.config().netName);
  EXPECT_STREQ("Socket", c.config().netName);
  EXPECT_FALSE(LogHas(log, "netName reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NetEnvRocmIb_TranslatesToIbCast) {
  ConfigComm c;
  SetMicroEnv("NCCL_NET", "ROCM-IB");
  EXPECT_EQ(ncclSuccess, c.Run({}));
  ASSERT_NE(nullptr, c.config().netName);
  EXPECT_STREQ("IB-CAST", c.config().netName);
}

TEST_F(InitMicrotest, EnvConfigOverride_NetEnvRocmIbLowerCase_TranslatesToIbCast) {
  ConfigComm c;
  SetMicroEnv("NCCL_NET", "rocm-ib");
  EXPECT_EQ(ncclSuccess, c.Run({}));
  ASSERT_NE(nullptr, c.config().netName);
  EXPECT_STREQ("IB-CAST", c.config().netName);
}

TEST_F(InitMicrotest, EnvConfigOverride_NetEnvSetConfigSet_ReplacesConfigNameAndLogsReset) {
  ConfigComm c;
  c.config().netName = "IB";
  SetMicroEnv("NCCL_NET", "Socket");
  const std::string log = c.RunCapturingLog({});
  ASSERT_NE(nullptr, c.config().netName);
  EXPECT_STREQ("Socket", c.config().netName);
  EXPECT_TRUE(LogHas(log, "Comm config netName reset to NCCL_NET=Socket")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NetEnvUnsetConfigSet_CopiesIntoFreshBufferAndNeverFreesTheIncumbent) {
  ConfigComm c;
  const char* const configured = "IB";
  c.config().netName = configured;
  int incumbentFrees = 0;
  {
    ScopedHook microFree(g_microFree, [&](void* p) {
      if (p == static_cast<const void*>(configured)) {
        ++incumbentFrees;
        return;
      }
      ::free(p);
    });
    EXPECT_EQ(ncclSuccess, c.Run({}));
  }
  ASSERT_NE(nullptr, c.config().netName);
  EXPECT_STREQ("IB", c.config().netName);
  EXPECT_NE(configured, c.config().netName);
  EXPECT_EQ(0, incumbentFrees);
}

TEST_F(InitMicrotest, EnvConfigOverride_SplitShareConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"COMM_SPLIT_SHARE_RESOURCES", 1}});
  EXPECT_EQ(1, c.config().splitShare);
  EXPECT_FALSE(LogHas(log, "splitShare reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefCollnetLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_SplitShareConfigSet_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().splitShare = 0;
  const std::string log = c.RunCapturingLog({{"COMM_SPLIT_SHARE_RESOURCES", 1}});
  EXPECT_EQ(1, c.config().splitShare);
  EXPECT_TRUE(LogHas(log, "Comm config splitShare reset to NCCL_COMM_SPLIT_SHARE_RESOURCES=1"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_SplitShareOutOfRange_ClampedToZeroWithLog) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"COMM_SPLIT_SHARE_RESOURCES", 5}});
  EXPECT_EQ(0, c.config().splitShare);
  EXPECT_TRUE(LogHas(log, "splitShare 5 is not a valid value 0/1, set it to 0")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_ShrinkShareConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"COMM_SHRINK_SHARE_RESOURCES", 1}});
  EXPECT_EQ(1, c.config().shrinkShare);
  EXPECT_FALSE(LogHas(log, "shrinkShare reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_ShrinkShareConfigSet_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().shrinkShare = 0;
  const std::string log = c.RunCapturingLog({{"COMM_SHRINK_SHARE_RESOURCES", 1}});
  EXPECT_EQ(1, c.config().shrinkShare);
  EXPECT_TRUE(LogHas(log, "Comm config shrinkShare reset to NCCL_COMM_SHRINK_SHARE_RESOURCES=1"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_ShrinkShareOutOfRange_KeptVerbatimUnlikeSplitShare) {
  ConfigComm c;
  EXPECT_EQ(ncclSuccess, c.Run({{"COMM_SHRINK_SHARE_RESOURCES", 5}}));
  EXPECT_EQ(5, c.config().shrinkShare);
}

TEST_F(InitMicrotest, EnvConfigOverride_SplitAndShrinkShareBothSet_EachTakesItsOwnValue) {
  ConfigComm c;
  c.config().splitShare = 9;
  c.config().shrinkShare = 9;
  EXPECT_EQ(ncclSuccess, c.Run({{"COMM_SPLIT_SHARE_RESOURCES", 1}, {"COMM_SHRINK_SHARE_RESOURCES", 0}}));
  EXPECT_EQ(1, c.config().splitShare);
  EXPECT_EQ(0, c.config().shrinkShare);
}

TEST_F(InitMicrotest, EnvConfigOverride_CollnetEnableEnvSetConfigUndef_AssignsAndLogsEnvironment) {
  ConfigComm c;
  SetMicroEnv("NCCL_COLLNET_ENABLE", "1");
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(1, c.config().collnetEnable);
  EXPECT_TRUE(LogHas(log, "NCCL_COLLNET_ENABLE set by environment to 1.")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "collnetEnable reset to")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CollnetEnableConfigSet_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().collnetEnable = 0;
  SetMicroEnv("NCCL_COLLNET_ENABLE", "1");
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(1, c.config().collnetEnable);
  EXPECT_TRUE(LogHas(log, "Comm config collnetEnable reset to NCCL_COLLNET_ENABLE=1")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CollnetEnableHexValue_ParsedBaseZeroThenClampedToZero) {
  ConfigComm c;
  SetMicroEnv("NCCL_COLLNET_ENABLE", "0x3");
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(0, c.config().collnetEnable);
  EXPECT_TRUE(LogHas(log, "NCCL_COLLNET_ENABLE set by environment to 3.")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "collnetEnable 3 is not a valid value 0/1, set it to 0")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CollnetEnableParsesToUndefSentinel_LeavesConfigUntouched) {
  ConfigComm c;
  c.config().collnetEnable = 1;
  SetMicroEnv("NCCL_COLLNET_ENABLE", "-2147483648");
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(1, c.config().collnetEnable);
  EXPECT_FALSE(LogHas(log, "NCCL_COLLNET_ENABLE set by environment")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CtaPolicyEnvSetConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  SetMicroEnvAbsent("NCCL_CTA_POLICY");
  ctaPolicyEnv = NCCL_CTA_POLICY_ZERO;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, c.config().CTAPolicy);
  EXPECT_FALSE(LogHas(log, "CTAPolicy reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CtaPolicyEnvSetConfigSet_OverwritesAndLogsReset) {
  ConfigComm c;
  SetMicroEnvAbsent("NCCL_CTA_POLICY");
  ctaPolicyEnv = NCCL_CTA_POLICY_ZERO;
  c.config().CTAPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, c.config().CTAPolicy);
  const std::string needle =
      "Comm config CTAPolicy reset to NCCL_CTA_POLICY=" + std::to_string(NCCL_CTA_POLICY_ZERO);
  EXPECT_TRUE(LogHas(log, needle.c_str())) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CtaPolicyZeroAndEfficiency_UnsetsEfficiencyWithWarn) {
  ConfigComm c;
  SetMicroEnvAbsent("NCCL_CTA_POLICY");
  ctaPolicyEnv = NCCL_CTA_POLICY_ZERO | NCCL_CTA_POLICY_EFFICIENCY;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, c.config().CTAPolicy);
  EXPECT_TRUE(LogHas(log, "Unsetting POLICY_EFFICIENCY")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NvlsCTAsPositiveConfigUndef_AssignsWithoutResetLog) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"NVLS_NCHANNELS", 4}});
  EXPECT_EQ(4, c.config().nvlsCTAs);
  EXPECT_FALSE(LogHas(log, "nvlsCTAs reset to")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NvlsCTAsPositiveConfigSet_OverwritesAndLogsReset) {
  ConfigComm c;
  c.config().nvlsCTAs = 2;
  const std::string log = c.RunCapturingLog({{"NVLS_NCHANNELS", 4}});
  EXPECT_EQ(4, c.config().nvlsCTAs);
  EXPECT_TRUE(LogHas(log, "Comm config nvlsCTAs reset to NCCL_NVLS_NCHANNELS=4")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NvlsCTAsZero_AssignedThenRestoredToUndefined) {
  ConfigComm c;
  c.config().nvlsCTAs = 2;
  const std::string log = c.RunCapturingLog({{"NVLS_NCHANNELS", 0}});
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, c.config().nvlsCTAs);
  EXPECT_TRUE(LogHas(log, "Comm config nvlsCTAs reset to NCCL_NVLS_NCHANNELS=0")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "nvlsCTAs 0 is not a valid value")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NvlsCTAsNegative_AssignedThenRestoredToUndefined) {
  ConfigComm c;
  c.config().nvlsCTAs = 2;
  const std::string log = c.RunCapturingLog({{"NVLS_NCHANNELS", -1}});
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, c.config().nvlsCTAs);
  EXPECT_TRUE(LogHas(log, "nvlsCTAs -1 is not a valid value")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MinCTAsAboveChannelLimit_CappedToMaxChannels) {
  ConfigComm c;
  c.config().minCTAs = MAXCHANNELS + 1;
  c.config().maxCTAs = MAXCHANNELS;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(MAXCHANNELS, c.config().minCTAs);
  EXPECT_EQ(MAXCHANNELS, c.config().maxCTAs);
  const std::string needle = "minCTAs " + std::to_string(MAXCHANNELS + 1) +
                             " is larger than #channels upper limit " + std::to_string(MAXCHANNELS) +
                             ", cap it to " + std::to_string(MAXCHANNELS);
  EXPECT_TRUE(LogHas(log, needle.c_str())) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "is larger than maxCTAs")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MinCTAsAtChannelLimit_NotCapped) {
  ConfigComm c;
  c.config().minCTAs = MAXCHANNELS;
  c.config().maxCTAs = MAXCHANNELS;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(MAXCHANNELS, c.config().minCTAs);
  EXPECT_FALSE(LogHas(log, "#channels upper limit")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MaxCTAsAboveChannelLimit_CappedToMaxChannels) {
  ConfigComm c;
  c.config().maxCTAs = MAXCHANNELS + 1;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(MAXCHANNELS, c.config().maxCTAs);
  const std::string needle = "maxCTAs " + std::to_string(MAXCHANNELS + 1) +
                             " is larger than #channels upper limit " + std::to_string(MAXCHANNELS) +
                             ", cap it to " + std::to_string(MAXCHANNELS);
  EXPECT_TRUE(LogHas(log, needle.c_str())) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MaxCTAsAtChannelLimit_NotCapped) {
  ConfigComm c;
  c.config().maxCTAs = MAXCHANNELS;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(MAXCHANNELS, c.config().maxCTAs);
  EXPECT_FALSE(LogHas(log, "#channels upper limit")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MinCTAsAboveMaxCTAs_LowersMinToMax) {
  ConfigComm c;
  c.config().minCTAs = 8;
  c.config().maxCTAs = 4;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(4, c.config().minCTAs);
  EXPECT_EQ(4, c.config().maxCTAs);
  EXPECT_TRUE(LogHas(log, "minCTAs 8 is larger than maxCTAs 4, set both to 4")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MinCTAsEqualsMaxCTAs_LeavesBothAlone) {
  ConfigComm c;
  c.config().minCTAs = 4;
  c.config().maxCTAs = 4;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(4, c.config().minCTAs);
  EXPECT_EQ(4, c.config().maxCTAs);
  EXPECT_FALSE(LogHas(log, "is larger than maxCTAs")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, Env_kUndefSplitShareLog)) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_MinCTAsAboveBothLimits_CapsToChannelLimitBeforeLoweringToMaxCTAs) {
  ConfigComm c;
  c.config().minCTAs = MAXCHANNELS + 1;
  c.config().maxCTAs = 4;
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(4, c.config().minCTAs);
  EXPECT_EQ(4, c.config().maxCTAs);
  const std::string capped = "minCTAs " + std::to_string(MAXCHANNELS + 1) +
                             " is larger than #channels upper limit " + std::to_string(MAXCHANNELS);
  const std::string lowered = "minCTAs " + std::to_string(MAXCHANNELS) + " is larger than maxCTAs 4, set both to 4";
  EXPECT_TRUE(LogHas(log, capped.c_str())) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, lowered.c_str())) << "actual log:\n" << log;
}

// A MIN_CTAS override does apply, then :3183 lowers it to the still-undefined maxCTAs (AICOMRCCL-1685 TODO at :1163).
TEST_F(InitMicrotest, EnvConfigOverride_MinCTAsSetWithUndefinedMaxCTAs_LoweredBackToUndefined) {
  ConfigComm c;
  const std::string log = c.RunCapturingLog({{"MIN_CTAS", 7}});
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, c.config().minCTAs);
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, c.config().maxCTAs);
  EXPECT_TRUE(LogHas(log, "minCTAs 7 is larger than maxCTAs -2147483648, set both to -2147483648"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_NoCheckEnv_ResetsCheckModeToDefault) {
  ConfigComm c;
  c.comm()->checkMode = ncclCheckModeDebugGlobal;
  c.RunCapturingLog({});
  EXPECT_EQ(ncclCheckModeDefault, c.comm()->checkMode);
}

TEST_F(InitMicrotest, EnvConfigOverride_DeprecatedCheckPointers_SelectsDebugLocal) {
  ConfigComm c;
  c.RunCapturingLog({{"CHECK_POINTERS", 1}});
  EXPECT_EQ(ncclCheckModeDebugLocal, c.comm()->checkMode);
}

TEST_F(InitMicrotest, EnvConfigOverride_CheckPointersNotOne_LeavesCheckModeDefault) {
  ConfigComm c;
  c.RunCapturingLog({{"CHECK_POINTERS", 2}});
  EXPECT_EQ(ncclCheckModeDefault, c.comm()->checkMode);
}

TEST_F(InitMicrotest, EnvConfigOverride_CheckModeDebugGlobal_SelectsDebugGlobalCaseInsensitively) {
  ConfigComm c;
  SetMicroEnv("NCCL_CHECK_MODE", "debug_global");
  const std::string log = c.RunCapturingLog({});
  EXPECT_EQ(ncclCheckModeDebugGlobal, c.comm()->checkMode);
  EXPECT_TRUE(LogHas(log, "NCCL_CHECK_MODE set by environment to debug_global")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, EnvConfigOverride_CheckModeDebugLocalOverridesCheckPointers_SelectsDebugLocal) {
  ConfigComm c;
  SetMicroEnv("NCCL_CHECK_MODE", "DEBUG_LOCAL");
  c.RunCapturingLog({{"CHECK_POINTERS", 1}});
  EXPECT_EQ(ncclCheckModeDebugLocal, c.comm()->checkMode);
}

TEST_F(InitMicrotest, EnvConfigOverride_CheckModeUnrecognised_KeepsTheCheckPointersChoice) {
  ConfigComm c;
  SetMicroEnv("NCCL_CHECK_MODE", "DEBUG_GLOBALLY");
  c.RunCapturingLog({{"CHECK_POINTERS", 1}});
  EXPECT_EQ(ncclCheckModeDebugLocal, c.comm()->checkMode);
}

// --- ncclCommInitRankFunc (init.cc:2631) and the entry points that funnel into it ---

namespace {

constexpr int Rank_kCudaDev = 5;
constexpr int Rank_kArchMajor = 9;
constexpr int Rank_kArchMinor = 4;
constexpr int Rank_kCudaArch = 100 * Rank_kArchMajor + 10 * Rank_kArchMinor;
constexpr int Rank_kMaxSharedMem = 65536;
constexpr int Rank_kCuCount = 304;
constexpr int Rank_kUntouchedNRanks = 77;
constexpr char Rank_kGcnArchName[] = "gfx942:sramecc+:xnack-";

// Distinct per-attribute values: with major == minor the 100* / 10* operands could be swapped unnoticed.
hipError_t Rank_DeviceAttribute(int* pi, hipDeviceAttribute_t attr, int) {
  if (!pi) {
    return hipErrorInvalidValue;
  }
  switch (attr) {
    case hipDeviceAttributeSharedMemPerBlockOptin: *pi = Rank_kMaxSharedMem; break;
    case hipDeviceAttributeComputeCapabilityMajor: *pi = Rank_kArchMajor; break;
    case hipDeviceAttributeComputeCapabilityMinor: *pi = Rank_kArchMinor; break;
    case hipDeviceAttributeWarpSize: *pi = g_hipWarpSize; break;
    case hipDeviceAttributeDirectManagedMemAccessFromHost: *pi = 1; break;
    default: *pi = 0; break;
  }
  return hipSuccess;
}

hipError_t Rank_DeviceProperties(hipDeviceProp_t* prop, int) {
  if (!prop) {
    return hipErrorInvalidValue;
  }
  *prop = hipDeviceProp_t{};
  std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "%s", Rank_kGcnArchName);
  prop->multiProcessorCount = Rank_kCuCount;
  prop->warpSize = 64;
  return hipSuccess;
}

hipError_t Rank_SetDeviceOk(int) { return hipSuccess; }

ncclResult_t Rank_KernelInitOk(int, int, size_t* maxStackSize) {
  if (maxStackSize) {
    *maxStackSize = 0;
  }
  return ncclSuccess;
}

// Heap comm and job: channels[MAXCHANNELS] is inline, so a stack ncclComm overflows.
class Rank_JobScene {
 public:
  Rank_JobScene(int nranks, int myrank)
      : comm_(FreshComm()),
        job_(new ncclCommInitRankAsyncJob{}),
        attr_(g_hipDeviceGetAttribute, Rank_DeviceAttribute),
        props_(g_hipGetDeviceProperties, Rank_DeviceProperties) {
    InstallCommAllocSuccess();
    job_->comm = comm_.get();
    job_->nranks = nranks;
    job_->myrank = myrank;
    job_->nId = 1;
    job_->cudaDev = Rank_kCudaDev;
    job_->newcomm = &published_;
    std::snprintf(job_->funcName, NCCL_COMMINIT_FUNCNAME_LEN, "%s", "Rank_JobScene");
  }
  Rank_JobScene(const Rank_JobScene&) = delete;
  Rank_JobScene& operator=(const Rank_JobScene&) = delete;

  ncclComm* comm() { return comm_.get(); }
  ncclCommInitRankAsyncJob* job() { return job_.get(); }
  ncclComm* published() const { return published_; }
  ncclResult_t Run() { return ncclCommInitRankFunc(reinterpret_cast<ncclAsyncJob*>(job_.get())); }

 private:
  AllocedCommPtr comm_;
  std::unique_ptr<ncclCommInitRankAsyncJob> job_;
  ncclComm* published_ = nullptr;
  ScopedHook<hipError_t(int*, hipDeviceAttribute_t, int)> attr_;
  ScopedHook<hipError_t(hipDeviceProp_t*, int)> props_;
};

}  // namespace

TEST_F(InitMicrotest, CommInitRankFunc_SetDeviceFails_PublishesTheErrorAsInitStateAndStillAssignsNewcomm) {
  Rank_JobScene s(/*nranks=*/4, /*myrank=*/1);
  int seenDev = -1;
  ScopedHook setDevice(g_hipSetDevice, [&](int dev) {
    seenDev = dev;
    return hipErrorInvalidDevice;
  });

  EXPECT_EQ(ncclUnhandledCudaError, s.Run());
  EXPECT_EQ(Rank_kCudaDev, seenDev);
  EXPECT_EQ(1, setDevice.calls);
  EXPECT_EQ(ncclUnhandledCudaError, s.comm()->initState);
  EXPECT_EQ(s.comm(), s.published()) << "exit: publishes the comm even when init failed";
}

TEST_F(InitMicrotest, CommInitRankFunc_SharedMemAttributeFails_ReturnsBeforeReadingTheArch) {
  Rank_JobScene s(/*nranks=*/4, /*myrank=*/1);
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook attr(g_hipDeviceGetAttribute, [](int* pi, hipDeviceAttribute_t, int) {
    if (pi) {
      *pi = 0;
    }
    return hipErrorInvalidValue;
  });

  EXPECT_EQ(ncclUnhandledCudaError, s.Run());
  EXPECT_EQ(1, attr.calls) << "the two arch reads must not run after the shared-mem read failed";
  EXPECT_EQ(ncclUnhandledCudaError, s.comm()->initState);
}

TEST_F(InitMicrotest, CommInitRankFunc_DevicePropertiesFail_ReturnsBeforeKernelInit) {
  Rank_JobScene s(/*nranks=*/4, /*myrank=*/1);
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook props(g_hipGetDeviceProperties, [](hipDeviceProp_t*, int) { return hipErrorInvalidValue; });
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);

  EXPECT_EQ(ncclUnhandledCudaError, s.Run());
  EXPECT_EQ(0, kernels.calls);
  EXPECT_EQ(nullptr, s.comm()->archName);
  EXPECT_EQ(0, s.comm()->cuCount);
}

// NCCL 2.32 fixed the former latent bug here: kernel-init failure now goes through NCCLCHECKGOTO to fail:,
// which records the error in initState and still publishes via exit:, instead of returning past both.
TEST_F(InitMicrotest, CommInitRankFunc_KernelInitFails_ForwardsArchAndSharedMemThenFailsThroughExit) {
  Rank_JobScene s(/*nranks=*/4, /*myrank=*/1);
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  int seenArch = -1;
  int seenSharedMem = -1;
  ScopedHook kernels(g_ncclInitKernelsForDevice, [&](int arch, int sharedMem, size_t* out) {
    seenArch = arch;
    seenSharedMem = sharedMem;
    if (out) {
      *out = 0;
    }
    return ncclInternalError;
  });

  EXPECT_EQ(ncclInternalError, s.Run());
  EXPECT_EQ(Rank_kCudaArch, seenArch);
  EXPECT_EQ(Rank_kMaxSharedMem, seenSharedMem);
  EXPECT_EQ(1, kernels.calls);
  EXPECT_NE(nullptr, s.published()) << "NCCLCHECKGOTO reaches the exit: publish";
  EXPECT_EQ(ncclInternalError, s.comm()->initState) << "and the fail: initState store";
}

TEST_F(InitMicrotest, CommInitRankFunc_KernelsWantStackSpace_RaisesTheDeviceStackLimitToThatSize) {
  Rank_JobScene s(/*nranks=*/4, /*myrank=*/1);
  const size_t kMaxLocalSizeBytes = 3072;
  SetParams({{"SET_STACK_SIZE", 1}});
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, [kMaxLocalSizeBytes](int, int, size_t* out) {
    if (out) {
      *out = kMaxLocalSizeBytes;
    }
    return ncclSuccess;
  });
  size_t seenLimit = 0;
  ScopedHook setLimit(g_hipDeviceSetLimit, [&](hipLimit_t limit, size_t value) {
    if (limit == hipLimitStackSize) {
      seenLimit = value;
    }
    return hipSuccess;
  });
  ScopedHook bootInit(g_bootstrapInit, [](int, void*, ncclComm*, ncclComm*) { return ncclRemoteError; });
  ncclUniqueId id{};
  s.job()->commId = &id;

  EXPECT_EQ(ncclRemoteError, s.Run());
  EXPECT_EQ(kMaxLocalSizeBytes, seenLimit);
  EXPECT_EQ(1, setLimit.calls);
}

TEST_F(InitMicrotest, CommInitRankFunc_KernelsWantNoStackSpace_LeavesTheDeviceStackLimitAlone) {
  Rank_JobScene s(/*nranks=*/4, /*myrank=*/1);
  SetParams({{"SET_STACK_SIZE", 1}});
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);
  ScopedHook setLimit(g_hipDeviceSetLimit, [](hipLimit_t, size_t) { return hipSuccess; });
  ScopedHook bootInit(g_bootstrapInit, [](int, void*, ncclComm*, ncclComm*) { return ncclRemoteError; });
  ncclUniqueId id{};
  s.job()->commId = &id;

  EXPECT_EQ(ncclRemoteError, s.Run());
  EXPECT_EQ(0, setLimit.calls);
}

TEST_F(InitMicrotest, CommInitRankFunc_SplitNoColor_ReturnsSuccessWithoutAllocatingTheChild) {
  Rank_JobScene s(/*nranks=*/0, /*myrank=*/0);
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/1);
  s.job()->parent = parent.get();
  s.job()->color = NCCL_SPLIT_NOCOLOR;
  s.comm()->nRanks = Rank_kUntouchedNRanks;
  InstallSplitInfoTable(/*selfRank=*/1, {{7, 0}, {NCCL_SPLIT_NOCOLOR, 0}, {7, 2}, {7, 3}});
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);

  EXPECT_EQ(ncclSuccess, s.Run());
  EXPECT_EQ(Rank_kUntouchedNRanks, s.comm()->nRanks) << "commAlloc must not run for NCCL_SPLIT_NOCOLOR";
  EXPECT_EQ(nullptr, s.comm()->archName);
  EXPECT_EQ(0u, s.comm()->commHash);
  EXPECT_EQ(s.comm(), s.published());
}

TEST_F(InitMicrotest, CommInitRankFunc_SplitNoColorSetDeviceFails_ReturnsTheErrorWithoutAComm) {
  Rank_JobScene s(/*nranks=*/0, /*myrank=*/0);
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/1);
  s.job()->parent = parent.get();
  s.job()->color = NCCL_SPLIT_NOCOLOR;
  s.job()->comm = nullptr;
  ScopedHook setDevice(g_hipSetDevice, [](int) { return hipErrorInvalidDevice; });

  EXPECT_EQ(ncclUnhandledCudaError, s.Run()) << "fail: must not touch the absent NCCL_SPLIT_NOCOLOR comm";
  EXPECT_EQ(nullptr, s.published());
}

TEST_F(InitMicrotest, CommInitRankFunc_SplitWithColor_DerivesChildHashAndHandsItToBootstrapSplit) {
  Rank_JobScene s(/*nranks=*/0, /*myrank=*/0);
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/1);
  parent->commHash = 0xABCDEF0123456789ULL;
  s.job()->parent = parent.get();
  s.job()->childCount = 3;
  s.job()->color = 7;
  s.job()->key = 2;
  s.comm()->isGrow = true;
  InstallSplitInfoTable(/*selfRank=*/1, {{7, 0}, {7, 2}, {7, 4}, {7, 6}});

  uint64_t hacc[2] = {1, 1};
  eatHash(hacc, &parent->commHash);
  eatHash(hacc, &s.job()->childCount);
  eatHash(hacc, &s.job()->color);
  const uint64_t expectedHash = digestHash(hacc);

  uint64_t seenHash = 0;
  ncclComm* seenComm = nullptr;
  ncclComm* seenParent = nullptr;
  int seenColor = -1;
  int seenKey = -1;
  std::vector<int> seenRanks;
  ScopedHook split(g_bootstrapSplit,
                   [&](uint64_t hash, ncclComm* comm, ncclComm* parentComm, int color, int key, int* ranks) {
                     seenHash = hash;
                     seenComm = comm;
                     seenParent = parentComm;
                     seenColor = color;
                     seenKey = key;
                     seenRanks.assign(ranks, ranks + 4);
                     return ncclRemoteError;
                   });
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);

  EXPECT_EQ(ncclRemoteError, s.Run());
  EXPECT_EQ(expectedHash, s.comm()->commHash);
  EXPECT_EQ(expectedHash, seenHash);
  EXPECT_EQ(s.comm(), seenComm);
  EXPECT_EQ(parent.get(), seenParent);
  EXPECT_EQ(7, seenColor);
  EXPECT_EQ(2, seenKey);
  EXPECT_EQ(std::vector<int>({0, 1, 2, 3}), seenRanks);
  EXPECT_EQ(4, s.job()->nranks);
  EXPECT_EQ(1, s.job()->myrank);
  EXPECT_EQ(4, s.comm()->nRanks);
  EXPECT_EQ(1, s.comm()->rank);
  EXPECT_FALSE(s.comm()->isGrow);
  EXPECT_EQ(ncclRemoteError, s.comm()->initState);
}

TEST_F(InitMicrotest, CommInitRankFunc_SplitBootstrapFails_UnlinksTheParentChildAbortFlag) {
  Rank_JobScene s(/*nranks=*/0, /*myrank=*/0);
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/1);
  uint32_t childAbortFlag = 0;
  parent->childAbortFlag = &childAbortFlag;
  s.job()->parent = parent.get();
  s.job()->color = 7;
  s.job()->key = 2;
  InstallSplitInfoTable(/*selfRank=*/1, {{7, 0}, {7, 2}, {7, 4}, {7, 6}});
  ScopedHook split(g_bootstrapSplit, [](uint64_t, ncclComm*, ncclComm*, int, int, int*) { return ncclRemoteError; });
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);

  EXPECT_EQ(ncclRemoteError, s.Run());
  EXPECT_EQ(s.comm(), s.published()) << "the failed child is still handed back";
  EXPECT_EQ(nullptr, parent->childAbortFlag) << "a failed child init must unlink the parent's child abort flag";
}

TEST_F(InitMicrotest, CommInitRankFunc_SplitBootstrapSucceeds_CarriesOnIntoTheSharedArchBringup) {
  Rank_JobScene s(/*nranks=*/0, /*myrank=*/0);
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/1);
  s.job()->parent = parent.get();
  s.job()->color = 7;
  s.job()->key = 2;
  InstallSplitInfoTable(/*selfRank=*/1, {{7, 0}, {7, 2}, {7, 4}, {7, 6}});
  ScopedHook split(g_bootstrapSplit, [](uint64_t, ncclComm*, ncclComm*, int, int, int*) {
    g_bootstrapAllGather = [](void*, void*, int) { return ncclInternalError; };
    return ncclSuccess;
  });
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);

  EXPECT_NE(ncclSuccess, s.Run()) << "initTransportsRank cannot complete host-only";
  EXPECT_EQ(1, split.calls);
  EXPECT_EQ(Rank_kCudaArch, s.comm()->cudaArch) << "the split arm reaches the same arch bringup as a normal init";
  EXPECT_STREQ(Rank_kGcnArchName, s.comm()->archName);
}

TEST_F(InitMicrotest, CommInitRankFunc_ShrinkWithExcludeList_SkipsTheSplitInfoAllGather) {
  Rank_JobScene s(/*nranks=*/0, /*myrank=*/0);
  auto parent = MakeParentComm(/*nRanks=*/5, /*rank=*/4);
  s.job()->parent = parent.get();
  int exclude[2] = {1, 3};
  s.job()->excludeRanksList = exclude;
  s.job()->excludeRanksCount = 2;
  ScopedHook allGather(g_bootstrapAllGather, [](void*, void*, int) {
    ADD_FAILURE() << "the shrink arm must not consult commGetSplitInfo";
    return ncclInternalError;
  });
  std::vector<int> seenRanks;
  ScopedHook split(g_bootstrapSplit, [&](uint64_t, ncclComm*, ncclComm*, int, int, int* ranks) {
    seenRanks.assign(ranks, ranks + 3);
    return ncclRemoteError;
  });
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);

  EXPECT_EQ(ncclRemoteError, s.Run());
  EXPECT_EQ(0, allGather.calls);
  EXPECT_EQ(3, s.job()->nranks);
  EXPECT_EQ(2, s.job()->myrank) << "rank 4 is the third survivor of {0,2,4}";
  EXPECT_EQ(std::vector<int>({0, 2, 4}), seenRanks);
  EXPECT_EQ(3, s.comm()->nRanks);
  EXPECT_EQ(2, s.comm()->rank);
}

TEST_F(InitMicrotest, CommInitRankFunc_NormalInit_DerivesCommHashFromTheCommIdAndClearsIsGrow) {
  Rank_JobScene s(/*nranks=*/8, /*myrank=*/3);
  ncclUniqueId id{};
  for (int i = 0; i < NCCL_UNIQUE_ID_BYTES; ++i) {
    id.internal[i] = static_cast<char>(i + 1);
  }
  s.job()->commId = &id;
  s.job()->nId = 2;
  s.comm()->isGrow = true;
  const uint64_t expectedHash = getHash(id.internal, NCCL_UNIQUE_ID_BYTES);

  int seenHandles = -1;
  void* seenHandle = nullptr;
  ncclComm* seenComm = nullptr;
  ncclComm* seenParent = s.comm();
  ScopedHook bootInit(g_bootstrapInit, [&](int nHandles, void* handle, ncclComm* comm, ncclComm* parent) {
    seenHandles = nHandles;
    seenHandle = handle;
    seenComm = comm;
    seenParent = parent;
    return ncclRemoteError;
  });
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);

  EXPECT_EQ(ncclRemoteError, s.Run());
  EXPECT_EQ(expectedHash, s.comm()->commHash);
  EXPECT_FALSE(s.comm()->isGrow);
  EXPECT_EQ(2, seenHandles);
  EXPECT_EQ(static_cast<void*>(&id), seenHandle);
  EXPECT_EQ(s.comm(), seenComm);
  EXPECT_EQ(nullptr, seenParent) << "the normal arm allocates and bootstraps with no parent";
  EXPECT_EQ(8, s.comm()->nRanks);
  EXPECT_EQ(3, s.comm()->rank);
  EXPECT_EQ(ncclRemoteError, s.comm()->initState);
}

TEST_F(InitMicrotest, CommInitRankFunc_Grow_DerivesCommHashFromTheHandleMagicAndNewRankCount) {
  Rank_JobScene s(/*nranks=*/6, /*myrank=*/2);
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/0);
  parent->magic = 0xFEEDFACEULL;
  parent->childCount = 9;
  s.job()->parent = parent.get();
  s.job()->isGrow = true;
  ncclBootstrapHandle handle{};
  handle.magic = 0x5A5A12345678ULL;
  s.job()->commId = reinterpret_cast<ncclUniqueId*>(&handle);
  const uint64_t expectedHash = hashCombine(handle.magic, s.job()->nranks);

  ScopedHook bootInit(g_bootstrapInit, [](int, void*, ncclComm*, ncclComm*) { return ncclRemoteError; });
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);

  EXPECT_EQ(ncclRemoteError, s.Run());
  EXPECT_EQ(expectedHash, s.comm()->commHash);
  EXPECT_TRUE(s.comm()->isGrow);
  EXPECT_EQ(6, s.comm()->nRanks);
  EXPECT_EQ(2, s.comm()->rank);
}

TEST_F(InitMicrotest, CommInitRankFunc_GrowWithoutHandle_FallsBackToTheParentMagicAndChildCount) {
  Rank_JobScene s(/*nranks=*/6, /*myrank=*/2);
  auto parent = MakeParentComm(/*nRanks=*/4, /*rank=*/0);
  parent->magic = 0xFEEDFACEULL;
  parent->childCount = 9;
  s.job()->parent = parent.get();
  s.job()->isGrow = true;
  s.job()->commId = nullptr;
  const uint64_t expectedHash = hashCombine(hashCombine(parent->magic, parent->childCount), s.job()->nranks);

  ScopedHook bootInit(g_bootstrapInit, [](int, void*, ncclComm*, ncclComm*) { return ncclRemoteError; });
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);

  EXPECT_EQ(ncclRemoteError, s.Run());
  EXPECT_EQ(expectedHash, s.comm()->commHash);
  EXPECT_NE(hashCombine(parent->magic, s.job()->nranks), s.comm()->commHash)
      << "the childCount must take part in the fallback base magic";
}

TEST_F(InitMicrotest, CommInitRankFunc_TransportInitFails_StampsTheArchFieldsAndLeavesArchNameOwnedByTheComm) {
  Rank_JobScene s(/*nranks=*/8, /*myrank=*/3);
  ncclUniqueId id{};
  s.job()->commId = &id;
  ScopedHook bootInit(g_bootstrapInit, [](int, void*, ncclComm*, ncclComm*) { return ncclSuccess; });
  ScopedHook setDevice(g_hipSetDevice, Rank_SetDeviceOk);
  ScopedHook kernels(g_ncclInitKernelsForDevice, Rank_KernelInitOk);

  const ncclResult_t res = s.Run();
  EXPECT_NE(ncclSuccess, res) << "initTransportsRank cannot complete host-only";
  EXPECT_EQ(Rank_kCudaArch, s.comm()->cudaArch);
  EXPECT_EQ(Rank_kCuCount, s.comm()->cuCount);
  ASSERT_NE(nullptr, s.comm()->archName);
  EXPECT_STREQ(Rank_kGcnArchName, s.comm()->archName);
  EXPECT_EQ(rcclLL128LineElemsFromArch(Rank_kGcnArchName), s.comm()->ll128LineElems);
  EXPECT_EQ(rcclLL128DataElemsFromArch(Rank_kGcnArchName), s.comm()->ll128DataElems);
  EXPECT_EQ(rcclLL128ShmemElemsPerThreadFromArch(Rank_kGcnArchName), s.comm()->ll128ShmemElemsPerThread);
  EXPECT_EQ(res, s.comm()->initState);
}

namespace {

constexpr int Rank_kEntryNRanks = 8;
constexpr int Rank_kEntryMyRank = 3;
constexpr int Rank_kEntryCudaDev = 6;
constexpr int Rank_kEntryMinCTAs = 5;

void Rank_FillUniqueId(ncclUniqueId* id, unsigned char seed) {
  for (int i = 0; i < NCCL_UNIQUE_ID_BYTES; ++i) {
    id->internal[i] = static_cast<char>(seed + i);
  }
}

ncclCommInitRankAsyncJob* Rank_LaunchedJob(const Teardown_LaunchRecord& rec) {
  return reinterpret_cast<ncclCommInitRankAsyncJob*>(rec.job);
}

// The suppressed launch never runs commFree, so a success-path test owns everything the entry point allocated.
void Rank_ReleaseComm(ncclComm* c, bool ownsAbortResources = true) {
  if (!c) {
    return;
  }
  if (ownsAbortResources) {
    ::free(c->abortFlag);
    ::free((void*)c->abortFlagDev);
    ::free(c->abortFlagRefCount);
  }
  ::free((void*)c->config.netName);
  ::free(c);
}

}  // namespace

TEST_F(InitMicrotest, CommInitRankDev_HappyPath_LaunchesRankFuncWithTheJobItBuilt) {
  InstallDevCommSetupSuccess();
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};
  Rank_FillUniqueId(&id, 0xA1);
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;

  EXPECT_EQ(ncclSuccess, ncclCommInitRankDev(&nc, Rank_kEntryNRanks, /*nId=*/1, &id, Rank_kEntryMyRank,
                                             Rank_kEntryCudaDev, &cfg, "Rank_Dev"));
  ASSERT_NE(nullptr, nc);
  EXPECT_EQ(ncclInProgress, nc->initState);
  ASSERT_EQ(1, rec.calls);
  EXPECT_EQ(Teardown_JobFn(ncclCommInitRankFunc), rec.func);
  EXPECT_EQ(childCommCleanupJob, rec.destructor) << "one destructor for every ncclCommInitRankAsyncJob";
  EXPECT_EQ(nc, rec.comm);
  ncclCommInitRankAsyncJob* job = Rank_LaunchedJob(rec);
  EXPECT_EQ(nc, job->comm);
  EXPECT_EQ(Rank_kEntryNRanks, job->nranks);
  EXPECT_EQ(Rank_kEntryMyRank, job->myrank);
  EXPECT_EQ(Rank_kEntryCudaDev, job->cudaDev);
  EXPECT_EQ(1, job->nId);
  EXPECT_STREQ("Rank_Dev", job->funcName);
  ASSERT_NE(nullptr, job->commId);
  EXPECT_NE(static_cast<const void*>(job->commId), static_cast<const void*>(&id)) << "the id must be copied";
  EXPECT_EQ(0, std::memcmp(job->commId, &id, NCCL_UNIQUE_ID_BYTES));
  rec.Release();
  Rank_ReleaseComm(nc);
}

TEST_F(InitMicrotest, CommInitRankDev_LaunchFails_ClearsNewcommAndReportsTheError) {
  InstallDevCommSetupSuccess();
  Teardown_LaunchRecord rec;
  rec.result = ncclSystemError;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t nc = reinterpret_cast<ncclComm_t>(0x1);
  ncclUniqueId id{};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;

  EXPECT_EQ(ncclSystemError, ncclCommInitRankDev(&nc, /*nranks=*/4, /*nId=*/1, &id, /*myrank=*/0, 0, &cfg, "t"));
  EXPECT_EQ(nullptr, nc) << "a failed init must not hand back a comm";
  EXPECT_EQ(1, rec.calls);
  rec.Release();
}

TEST_F(InitMicrotest, CommInitRankDev_CommIdEnvOnRankZero_ClampsNIdToOneAndStartsTheBootstrapRoot) {
  InstallDevCommSetupSuccess();
  SetMicroEnv("NCCL_COMM_ID", "127.0.0.1:23456");
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  bool seenIdFromEnv = false;
  ScopedHook root(g_bootstrapCreateRoot, [&](ncclBootstrapHandle*, bool idFromEnv) {
    seenIdFromEnv = idFromEnv;
    return ncclSuccess;
  });
  ncclComm_t nc = nullptr;
  ncclUniqueId ids[2] = {};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;

  EXPECT_EQ(ncclSuccess, ncclCommInitRankDev(&nc, /*nranks=*/4, /*nId=*/2, ids, /*myrank=*/0, 0, &cfg, "t"));
  ASSERT_EQ(1, rec.calls);
  EXPECT_EQ(1, Rank_LaunchedJob(rec)->nId) << "NCCL_COMM_ID cannot be combined with several unique ids";
  EXPECT_EQ(1, root.calls);
  EXPECT_TRUE(seenIdFromEnv);
  rec.Release();
  Rank_ReleaseComm(nc);
}

TEST_F(InitMicrotest, CommInitRankDev_CommIdEnvOnNonZeroRank_KeepsNIdAndStartsNoRoot) {
  InstallDevCommSetupSuccess();
  SetMicroEnv("NCCL_COMM_ID", "127.0.0.1:23456");
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ScopedHook root(g_bootstrapCreateRoot, [](ncclBootstrapHandle*, bool) { return ncclSuccess; });
  ncclComm_t nc = nullptr;
  ncclUniqueId ids[2] = {};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;

  EXPECT_EQ(ncclSuccess, ncclCommInitRankDev(&nc, /*nranks=*/4, /*nId=*/2, ids, /*myrank=*/1, 0, &cfg, "t"));
  ASSERT_EQ(1, rec.calls);
  EXPECT_EQ(2, Rank_LaunchedJob(rec)->nId);
  EXPECT_EQ(0, root.calls) << "only rank 0 starts the bootstrap root";
  rec.Release();
  Rank_ReleaseComm(nc);
}

TEST_F(InitMicrotest, CommInitRankDev_BootstrapRootFails_ClearsNewcommAndSkipsTheLaunch) {
  InstallDevCommSetupSuccess();
  SetMicroEnv("NCCL_COMM_ID", "127.0.0.1:23456");
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ScopedHook root(g_bootstrapCreateRoot, [](ncclBootstrapHandle*, bool) { return ncclRemoteError; });
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;

  EXPECT_EQ(ncclRemoteError, ncclCommInitRankDev(&nc, /*nranks=*/4, /*nId=*/1, &id, /*myrank=*/0, 0, &cfg, "t"));
  EXPECT_EQ(0, rec.calls);
  EXPECT_EQ(nullptr, nc);
}

TEST_F(InitMicrotest, CommInitRank_ForwardsOneIdAndTheCurrentDeviceToRankDev) {
  InstallDevCommSetupSuccess();
  const int currentDev = 4;
  ScopedHook getDevice(g_hipGetDevice, [currentDev](int* dev) {
    if (dev) {
      *dev = currentDev;
    }
    return hipSuccess;
  });
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};
  Rank_FillUniqueId(&id, 0xB2);

  EXPECT_EQ(ncclSuccess, ncclCommInitRank_impl(&nc, Rank_kEntryNRanks, id, Rank_kEntryMyRank));
  ASSERT_EQ(1, rec.calls);
  ncclCommInitRankAsyncJob* job = Rank_LaunchedJob(rec);
  EXPECT_EQ(Rank_kEntryNRanks, job->nranks);
  EXPECT_EQ(Rank_kEntryMyRank, job->myrank);
  EXPECT_EQ(1, job->nId);
  EXPECT_EQ(currentDev, job->cudaDev);
  EXPECT_EQ(0, std::memcmp(job->commId, &id, NCCL_UNIQUE_ID_BYTES));
  EXPECT_STREQ("ncclCommInitRank_impl", job->funcName);
  rec.Release();
  Rank_ReleaseComm(nc);
}

TEST_F(InitMicrotest, CommInitRankConfig_NullConfig_StillLaunchesWithTheInternalDefaultConfig) {
  InstallDevCommSetupSuccess();
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};

  EXPECT_EQ(ncclSuccess, ncclCommInitRankConfig_impl(&nc, Rank_kEntryNRanks, id, Rank_kEntryMyRank,
                                                     /*config=*/nullptr));
  ASSERT_NE(nullptr, nc);
  ASSERT_EQ(1, rec.calls);
  EXPECT_EQ(1, nc->config.minCTAs) << "an absent config takes parseCommConfig's default, not the caller's value";
  EXPECT_EQ(Rank_kEntryMyRank, Rank_LaunchedJob(rec)->myrank);
  rec.Release();
  Rank_ReleaseComm(nc);
}

TEST_F(InitMicrotest, CommInitRankConfig_UserConfig_IsTheConfigParsedIntoTheComm) {
  InstallDevCommSetupSuccess();
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  cfg.minCTAs = Rank_kEntryMinCTAs;
  cfg.maxCTAs = Rank_kEntryMinCTAs;

  EXPECT_EQ(ncclSuccess, ncclCommInitRankConfig_impl(&nc, Rank_kEntryNRanks, id, Rank_kEntryMyRank, &cfg));
  ASSERT_NE(nullptr, nc);
  EXPECT_EQ(Rank_kEntryMinCTAs, nc->config.minCTAs);
  EXPECT_EQ(1, rec.calls);
  rec.Release();
  Rank_ReleaseComm(nc);
}

TEST_F(InitMicrotest, CommInitRankConfig_NonBlockingComm_ReportsTheCommsAsyncErrorInsteadOfTheReturnCode) {
  InstallDevCommSetupSuccess();
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, [&rec](ncclAsyncJob* job, ncclResult_t (*func)(ncclAsyncJob*),
                                              void (*)(ncclAsyncJob*), void (*destructor)(void*), ncclComm* comm) {
    rec.calls++;
    rec.job = job;
    rec.func = func;
    rec.destructor = destructor;
    rec.comm = comm;
    comm->asyncResult = ncclInProgress;
    return ncclSuccess;
  });
  ncclComm_t nc = nullptr;
  ncclUniqueId id{};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  cfg.blocking = 0;

  EXPECT_EQ(ncclInProgress, ncclCommInitRankConfig_impl(&nc, Rank_kEntryNRanks, id, Rank_kEntryMyRank, &cfg));
  ASSERT_NE(nullptr, nc);
  EXPECT_EQ(0, nc->config.blocking);
  EXPECT_EQ(1, rec.calls);
  rec.Release();
  Rank_ReleaseComm(nc);
}

TEST_F(InitMicrotest, CommInitRankScalable_ForwardsNIdAndTheWholeCommIdArray) {
  InstallDevCommSetupSuccess();
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t nc = nullptr;
  const int nId = 3;
  ncclUniqueId ids[nId] = {};
  for (int i = 0; i < nId; ++i) {
    Rank_FillUniqueId(&ids[i], static_cast<unsigned char>(0x21 + i));
  }
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;

  EXPECT_EQ(ncclSuccess,
            ncclCommInitRankScalable(&nc, Rank_kEntryNRanks, Rank_kEntryMyRank, nId, ids, &cfg));
  ASSERT_EQ(1, rec.calls);
  ncclCommInitRankAsyncJob* job = Rank_LaunchedJob(rec);
  EXPECT_EQ(nId, job->nId);
  EXPECT_EQ(Rank_kEntryNRanks, job->nranks);
  EXPECT_EQ(Rank_kEntryMyRank, job->myrank);
  EXPECT_EQ(0, std::memcmp(job->commId, ids, nId * NCCL_UNIQUE_ID_BYTES));
  EXPECT_STREQ("ncclCommInitRankScalable", job->funcName);
  rec.Release();
  Rank_ReleaseComm(nc);
}

TEST_F(InitMicrotest, CommInitRankScalable_NIdAboveNranks_ReturnsInvalidArgumentWithoutLaunching) {
  InstallDevCommSetupSuccess();
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t nc = nullptr;
  ncclUniqueId ids[2] = {};
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;

  EXPECT_EQ(ncclInvalidArgument,
            ncclCommInitRankScalable(&nc, /*nranks=*/1, /*myrank=*/0, /*nId=*/2, ids, &cfg));
  EXPECT_EQ(0, rec.calls);
  EXPECT_EQ(nullptr, nc);
}

TEST_F(InitMicrotest, CommInitRankScalable_NullCommIds_ReturnsInvalidArgumentWithoutLaunching) {
  InstallDevCommSetupSuccess();
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t nc = nullptr;
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;

  EXPECT_EQ(ncclInvalidArgument,
            ncclCommInitRankScalable(&nc, /*nranks=*/1, /*myrank=*/0, /*nId=*/1, /*commIds=*/nullptr, &cfg));
  EXPECT_EQ(0, rec.calls);
  EXPECT_EQ(nullptr, nc);
}

TEST_F(InitMicrotest, CommInitAll_TwoDevices_LaunchesOncePerRankWithTheDeviceFromTheDevlist) {
  InstallDevCommSetupSuccess();
  std::vector<int> seenRanks;
  std::vector<int> seenDevs;
  std::vector<int> seenNranks;
  ScopedHook launch(g_ncclAsyncLaunch, [&](ncclAsyncJob* job, ncclResult_t (*)(ncclAsyncJob*),
                                           void (*)(ncclAsyncJob*), void (*destructor)(void*), ncclComm*) {
    auto* initJob = reinterpret_cast<ncclCommInitRankAsyncJob*>(job);
    seenRanks.push_back(initJob->myrank);
    seenDevs.push_back(initJob->cudaDev);
    seenNranks.push_back(initJob->nranks);
    destructor(job);
    return ncclSuccess;
  });
  ncclComm_t comms[2] = {};
  const int devlist[2] = {1, 0};

  EXPECT_EQ(ncclSuccess, ncclCommInitAll_impl(comms, 2, devlist));
  EXPECT_EQ(2, launch.calls);
  EXPECT_EQ(std::vector<int>({0, 1}), seenRanks);
  EXPECT_EQ(std::vector<int>({1, 0}), seenDevs) << "rank i takes devlist[i], not i";
  EXPECT_EQ(std::vector<int>({2, 2}), seenNranks);
  EXPECT_NE(nullptr, comms[0]);
  EXPECT_NE(nullptr, comms[1]);
  Rank_ReleaseComm(comms[0]);
  Rank_ReleaseComm(comms[1]);
}

TEST_F(InitMicrotest, CommInitAll_NullDevlistNdevEqualToDeviceCount_UsesEveryDevice) {
  InstallDevCommSetupSuccess();
  g_deviceCount = 2;
  std::vector<int> seenDevs;
  ScopedHook launch(g_ncclAsyncLaunch, [&](ncclAsyncJob* job, ncclResult_t (*)(ncclAsyncJob*),
                                           void (*)(ncclAsyncJob*), void (*destructor)(void*), ncclComm*) {
    seenDevs.push_back(reinterpret_cast<ncclCommInitRankAsyncJob*>(job)->cudaDev);
    destructor(job);
    return ncclSuccess;
  });
  ncclComm_t comms[2] = {};

  EXPECT_EQ(ncclSuccess, ncclCommInitAll_impl(comms, 2, nullptr));
  EXPECT_EQ(std::vector<int>({0, 1}), seenDevs) << "without a devlist, rank i uses device i";
  Rank_ReleaseComm(comms[0]);
  Rank_ReleaseComm(comms[1]);
}

TEST_F(InitMicrotest, CommInitAll_SetDeviceFaultInLoop_EndsTheGroupWithTheErrorRecorded) {
  InstallDevCommSetupSuccess();
  ScopeExit restoreGroup([] {
    ncclGroupDepth = 0;
    ncclGroupError = ncclSuccess;
  });
  ncclResult_t errorAtEnd = ncclSuccess;
  ScopedHook start(g_ncclGroupStartInternal, [] {
    ncclGroupDepth++;
    return ncclSuccess;
  });
  ScopedHook end(g_ncclGroupEndInternal, [&](ncclSimInfo_t*) {
    errorAtEnd = ncclGroupError;  // with an error recorded, the real group end drops the queued init jobs
    ncclGroupDepth--;
    return ncclSuccess;
  });
  ScopedHook setDevice(g_hipSetDevice, [](int dev) { return dev == 1 ? hipErrorInvalidDevice : hipSuccess; });
  ScopedHook launch(g_ncclAsyncLaunch, [](ncclAsyncJob* job, ncclResult_t (*)(ncclAsyncJob*),
                                          void (*)(ncclAsyncJob*), void (*destructor)(void*), ncclComm*) {
    destructor(job);
    return ncclSuccess;
  });
  ncclComm_t comms[2] = {};

  EXPECT_EQ(ncclUnhandledCudaError, ncclCommInitAll_impl(comms, 2, nullptr));
  EXPECT_EQ(1, end.calls) << "the group is ended even after a fault in the loop";
  EXPECT_EQ(0, ncclGroupDepth);
  EXPECT_EQ(ncclUnhandledCudaError, errorAtEnd) << "the error is recorded before the group end";
  Rank_ReleaseComm(comms[0]);
}

TEST_F(InitMicrotest, CommSplit_NoColor_StillJoinsTheSplitCollectiveWithoutAChildComm) {
  ReadyComm rc;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t out = reinterpret_cast<ncclComm_t>(0x1);

  EXPECT_EQ(ncclSuccess, ncclCommSplit_impl(rc.get(), NCCL_SPLIT_NOCOLOR, /*key=*/0, &out, /*config=*/nullptr));
  EXPECT_EQ(nullptr, out);
  ASSERT_EQ(1, rec.calls);
  EXPECT_EQ(Teardown_JobFn(ncclCommInitRankFunc), rec.func);
  ncclCommInitRankAsyncJob* job = Rank_LaunchedJob(rec);
  EXPECT_EQ(nullptr, job->comm) << "no child comm is allocated for NCCL_SPLIT_NOCOLOR";
  EXPECT_EQ(rc.get(), job->parent);
  EXPECT_EQ(NCCL_SPLIT_NOCOLOR, job->color);
  rec.Release();
}

TEST_F(InitMicrotest, CommSplit_WithColor_ForwardsColourKeyAndTheIncrementedChildCount) {
  InstallDevCommSetupSuccess();
  ReadyComm rc;
  rc.get()->childCount = 4;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t out = nullptr;
  const int color = 7;
  const int key = 2;

  EXPECT_EQ(ncclSuccess, ncclCommSplit_impl(rc.get(), color, key, &out, /*config=*/nullptr));
  ASSERT_EQ(1, rec.calls);
  ncclCommInitRankAsyncJob* job = Rank_LaunchedJob(rec);
  EXPECT_EQ(color, job->color);
  EXPECT_EQ(key, job->key);
  EXPECT_EQ(5, job->childCount) << "every split must take a fresh child index";
  EXPECT_EQ(nullptr, job->excludeRanksList) << "a split is not a shrink";
  EXPECT_NE(nullptr, job->comm);
  EXPECT_EQ(rc.get(), job->parent);
  ncclComm* const child = job->comm;
  rec.Release();
  Rank_ReleaseComm(child);
}

TEST_F(InitMicrotest, CommSplit_NotReadyCommWithPoisonedHandle_ClearsItAndReturnsInvalidArgument) {
  ReadyComm rc;
  rc.get()->asyncResult = ncclInProgress;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t out = reinterpret_cast<ncclComm_t>(0x1);

  EXPECT_EQ(ncclInvalidArgument, ncclCommSplit_impl(rc.get(), /*color=*/1, /*key=*/0, &out, /*config=*/nullptr));
  EXPECT_EQ(nullptr, out) << "a garbage handle must not reach the NVTX payload at ncclCommSplit's exit";
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommSplit_NotReadyComm_ReturnsInvalidArgumentWithoutLaunching) {
  ReadyComm rc;
  rc.get()->asyncResult = ncclInProgress;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t out = reinterpret_cast<ncclComm_t>(0x1);

  EXPECT_EQ(ncclInvalidArgument, ncclCommSplit_impl(rc.get(), /*color=*/1, /*key=*/0, &out, /*config=*/nullptr));
  EXPECT_EQ(0, rec.calls);
}

TEST_F(InitMicrotest, CommShrink_AbortRequestedAndStreamSyncFails_LeavesTheAbortFlagsRaised) {
  Teardown_LifecycleComm c(/*cudaDev=*/1, /*rank=*/1);
  g_ncclStrongStreamResult = ncclSystemError;
  ncclComm_t out = nullptr;
  int exclude[1] = {0};

  EXPECT_EQ(ncclSystemError, ncclCommShrink_impl(c.get(), exclude, /*excludeRanksCount=*/1, &out,
                                                 /*config=*/nullptr, NCCL_SHRINK_ABORT));
  EXPECT_EQ(1u, c.abortFlag());
  EXPECT_EQ(1u, c.abortFlagDev());
  EXPECT_EQ(nullptr, out);
}

TEST_F(InitMicrotest, CommShrink_AbortRequestedAndStreamSyncSucceeds_LowersTheAbortFlagsBeforeTheChildInit) {
  Teardown_LifecycleComm c(/*cudaDev=*/1, /*rank=*/1);
  ncclComm_t out = nullptr;
  int exclude[1] = {0};
  // cudaGetDevice is ncclCommInitChildComm's first statement (init.cc:4117), so this samples inside the callee.
  uint32_t flagAtEntry = 0xFFFFFFFFu;
  uint32_t flagDevAtEntry = 0xFFFFFFFFu;
  ScopedHook getDevice(g_hipGetDevice, [&](int* dev) {
    flagAtEntry = c.abortFlag();
    flagDevAtEntry = c.abortFlagDev();
    if (dev) *dev = g_currentDevice;
    return hipSuccess;
  });

  EXPECT_EQ(ncclInvalidArgument, ncclCommShrink_impl(c.get(), exclude, /*excludeRanksCount=*/0, &out,
                                                     /*config=*/nullptr, NCCL_SHRINK_ABORT));
  ASSERT_EQ(1, getDevice.calls) << "the shrink must actually reach ncclCommInitChildComm";
  EXPECT_EQ(0u, flagAtEntry) << "the abort window must close before the child comm is built";
  EXPECT_EQ(0u, flagDevAtEntry);
  EXPECT_EQ(0u, c.abortFlag());
  EXPECT_EQ(0u, c.abortFlagDev());
}

// The shrink's abort also reaches the host-hierarchical child comms, which then must not run DDA either.
TEST_F(InitMicrotest, CommShrink_AbortRequested_DisablesDdaOnTheHostHierChildren) {
  Teardown_LifecycleComm c(/*cudaDev=*/1, /*rank=*/1);
  AbortFlagsComm intra, inter;
  ScopedHook children(g_hostHierChildren, [&](const ncclComm* comm, ncclComm_t* out) {
    if (comm != c.get()) return 0;
    out[0] = intra.get();
    out[1] = inter.get();
    return 2;
  });
  ncclComm_t out = nullptr;
  int exclude[1] = {0};

  (void)ncclCommShrink_impl(c.get(), exclude, /*excludeRanksCount=*/0, &out, /*config=*/nullptr, NCCL_SHRINK_ABORT);
  EXPECT_TRUE(c.get()->ddaDisabledAfterAbort);
  EXPECT_TRUE(intra.get()->ddaDisabledAfterAbort);
  EXPECT_TRUE(inter.get()->ddaDisabledAfterAbort);
}

// The children were split with splitShare = 0, so the parent's deviceStream sync does not wait for their kernels.
TEST_F(InitMicrotest, CommShrink_AbortRequested_SynchronizesTheHostHierChildrenBeforeLoweringTheirFlags) {
  Teardown_LifecycleComm c(/*cudaDev=*/1, /*rank=*/1);
  HostHierSyncedChildren h(c.get());
  ncclComm_t out = nullptr;
  int exclude[1] = {0};

  (void)ncclCommShrink_impl(c.get(), exclude, /*excludeRanksCount=*/0, &out, /*config=*/nullptr, NCCL_SHRINK_ABORT);
  EXPECT_EQ((std::vector<uint32_t>{1u, 1u}), h.flagAtSync) << "each child is synchronized once, with its flag raised";
  EXPECT_EQ(0u, h.intra.parent());
  EXPECT_EQ(0u, h.inter.parent());
  EXPECT_EQ(0, c.get()->hostHierLock);
}

TEST_F(InitMicrotest, CommShrink_AbortRequestedAndAHostHierChildSyncFails_LeavesTheAbortFlagsRaised) {
  Teardown_LifecycleComm c(/*cudaDev=*/1, /*rank=*/1);
  HostHierSyncedChildren h(c.get());
  h.interSyncResult = hipErrorUnknown;
  ncclComm_t out = nullptr;
  int exclude[1] = {0};

  EXPECT_EQ(ncclUnhandledCudaError, ncclCommShrink_impl(c.get(), exclude, /*excludeRanksCount=*/1, &out,
                                                        /*config=*/nullptr, NCCL_SHRINK_ABORT));
  EXPECT_EQ(1u, c.abortFlag());
  EXPECT_EQ(1u, h.intra.parent());
  EXPECT_EQ(1u, h.inter.parent());
  EXPECT_EQ(0, c.get()->hostHierLock);
  EXPECT_EQ(nullptr, out);
}

// With RCCL_ADDON_DONE_EVENT_ORDERING=0 an addon launch does not record doneEvent, so the comm's device is
// synchronized instead.
TEST_F(InitMicrotest, CommShrink_AbortRequestedWithoutDoneEventOrdering_SynchronizesTheDeviceForTheHostHierChildren) {
  Teardown_LifecycleComm c(/*cudaDev=*/3, /*rank=*/1);
  HostHierSyncedChildren h(c.get());
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deft) -> int64_t {
    if (env && std::strcmp(env, "RCCL_ADDON_DONE_EVENT_ORDERING") == 0) return 0;
    return deft;
  });
  int deviceAtSync = -1;
  std::vector<uint32_t> flagsAtSync;
  ScopedHook deviceSync(g_hipDeviceSynchronize, [&]() {
    deviceAtSync = g_currentDevice;
    flagsAtSync = {h.intra.parent(), h.inter.parent()};
    return hipSuccess;
  });
  int deviceAtChildInit = -1;
  ScopedHook getDevice(g_hipGetDevice, [&](int* dev) {
    // The shrink's next device query is ncclCommInitChildComm's first statement.
    if (deviceSync.calls > 0 && deviceAtChildInit < 0) deviceAtChildInit = g_currentDevice;
    if (dev) *dev = g_currentDevice;
    return hipSuccess;
  });
  g_currentDevice = 5;
  ncclComm_t out = nullptr;
  int exclude[1] = {0};

  (void)ncclCommShrink_impl(c.get(), exclude, /*excludeRanksCount=*/0, &out, /*config=*/nullptr, NCCL_SHRINK_ABORT);
  EXPECT_EQ(1, deviceSync.calls);
  EXPECT_EQ(3, deviceAtSync);
  EXPECT_EQ(5, deviceAtChildInit) << "the caller's device is restored after the device sync";
  EXPECT_EQ((std::vector<uint32_t>{1u, 1u}), flagsAtSync);
  EXPECT_TRUE(h.flagAtSync.empty()) << "doneEvent may be an older record, so it is not waited on";
  EXPECT_EQ(0u, h.intra.parent());
  EXPECT_EQ(0u, h.inter.parent());
}

TEST_F(InitMicrotest, CommShrink_AbortRequestedWithoutDoneEventOrderingOrHostHierChildren_NeverSynchronizesTheDevice) {
  Teardown_LifecycleComm c(/*cudaDev=*/3, /*rank=*/1);
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deft) -> int64_t {
    if (env && std::strcmp(env, "RCCL_ADDON_DONE_EVENT_ORDERING") == 0) return 0;
    return deft;
  });
  ScopedHook deviceSync(g_hipDeviceSynchronize, []() { return hipSuccess; });
  ncclComm_t out = nullptr;
  int exclude[1] = {0};

  (void)ncclCommShrink_impl(c.get(), exclude, /*excludeRanksCount=*/0, &out, /*config=*/nullptr, NCCL_SHRINK_ABORT);
  EXPECT_EQ(0, deviceSync.calls);
  EXPECT_EQ(0u, c.abortFlag());
}

TEST_F(InitMicrotest, CommShrink_RevokedHeldGraph_KeepsDeviceAbortFlag) {
  Teardown_LifecycleComm c(/*cudaDev=*/1, /*rank=*/1);
  c.get()->revokedFlag = 1;
  c.get()->localPersistentRefs = 1;
  ncclComm_t out = nullptr;
  int exclude[1] = {0};
  uint32_t flagAtEntry = 0xFFFFFFFFu;
  uint32_t flagDevAtEntry = 0xFFFFFFFFu;
  ScopedHook getDevice(g_hipGetDevice, [&](int* dev) {
    flagAtEntry = c.abortFlag();
    flagDevAtEntry = c.abortFlagDev();
    if (dev) *dev = g_currentDevice;
    return hipSuccess;
  });

  EXPECT_EQ(ncclInvalidArgument, ncclCommShrink_impl(c.get(), exclude, /*excludeRanksCount=*/0, &out,
                                                     /*config=*/nullptr, NCCL_SHRINK_ABORT));
  ASSERT_EQ(1, getDevice.calls);
  EXPECT_EQ(0u, flagAtEntry);
  EXPECT_EQ(1u, flagDevAtEntry);
  EXPECT_EQ(0u, c.abortFlag());
  EXPECT_EQ(1u, c.abortFlagDev());
}

TEST_F(InitMicrotest, CommShrink_NoAbortFlag_NeverSynchronisesTheDeviceStream) {
  Teardown_LifecycleComm c(/*cudaDev=*/1, /*rank=*/1);
  g_ncclStrongStreamResult = ncclSystemError;
  ncclComm_t out = nullptr;
  int exclude[1] = {0};

  EXPECT_EQ(ncclInvalidArgument, ncclCommShrink_impl(c.get(), exclude, /*excludeRanksCount=*/0, &out,
                                                     /*config=*/nullptr, /*shrinkFlags=*/0));
  EXPECT_EQ(0u, c.abortFlag()) << "without NCCL_SHRINK_ABORT nothing raises the flags";
}

namespace {
ncclResult_t Shrink_RejectedWithoutLaunching(std::vector<int> exclude, const char* expectWarn) {
  ReadyComm rc;
  rc.get()->nRanks = 4;
  rc.get()->rank = 3;
  Teardown_LaunchRecord rec;
  ScopedHook launch(g_ncclAsyncLaunch, Teardown_CaptureLaunch(&rec));
  ncclComm_t out = reinterpret_cast<ncclComm_t>(0x1);
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    res = ncclCommShrink_impl(rc.get(), exclude.data(), static_cast<int>(exclude.size()), &out, /*config=*/nullptr,
                              /*shrinkFlags=*/0);
  });
  EXPECT_EQ(0, rec.calls) << "a rejected exclusion list must not launch the child init";
  EXPECT_EQ(nullptr, out) << "a rejected exclusion list must clear *newcomm";
  EXPECT_TRUE(RcclUnitTesting::LogHas(log, expectWarn)) << log;
  rec.Release();
  return res;
}
}  // namespace

TEST_F(InitMicrotest, CommShrink_NegativeExcludedRank_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, Shrink_RejectedWithoutLaunching({1, -1}, "Rank -1 is out-of-bounds"));
}

TEST_F(InitMicrotest, CommShrink_ExcludedRankEqualToNRanks_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, Shrink_RejectedWithoutLaunching({4, 0}, "Rank 4 is out-of-bounds"));
}

TEST_F(InitMicrotest, CommShrink_DuplicateExcludedRank_ReturnsInvalidArgument) {
  EXPECT_EQ(ncclInvalidArgument, Shrink_RejectedWithoutLaunching({1, 2, 1}, "Rank 1 is listed more than once"));
}


namespace {

constexpr uint64_t kGrow_ParentMagic = 0x5A5A0000BEEF0001ULL;
constexpr int kGrow_ParentMinCTAs = 6;
constexpr int kGrow_SuppliedMinCTAs = 3;
constexpr int kGrow_ParentRanks = 4;
constexpr int kGrow_ParentRank = 2;
constexpr int kGrow_ParentCudaDev = 5;
constexpr int kGrow_TargetRanks = 6;

// A distinguishable non-null value for *newcomm, so "the store happened" and "the store was deleted" differ.
ncclComm* const kGrow_NewcommPoison = reinterpret_cast<ncclComm*>(0xF00DULL);

class Grow_ParentComm {
 public:
  Grow_ParentComm() : comm_(new ncclComm{}) {
    comm_->startMagic = comm_->endMagic = NCCL_MAGIC;
    comm_->abortFlag = &abortFlag_;
    comm_->abortFlagDev = &abortFlagDev_;
    comm_->abortFlagRefCount = &abortFlagRefCount_;
    comm_->magic = kGrow_ParentMagic;
    comm_->nRanks = kGrow_ParentRanks;
    comm_->rank = kGrow_ParentRank;
    comm_->cudaDev = kGrow_ParentCudaDev;
    comm_->config.minCTAs = kGrow_ParentMinCTAs;
    comm_->config.maxCTAs = kGrow_ParentMinCTAs;
  }
  ncclComm* get() { return comm_.get(); }
  ncclComm* operator->() { return comm_.get(); }

 private:
  uint32_t abortFlag_ = 0;
  uint32_t abortFlagDev_ = 0;
  int abortFlagRefCount_ = 1;
  std::unique_ptr<ncclComm> comm_;
};

struct Grow_LaunchRecord {
  ncclResult_t (*func)(struct ncclAsyncJob*) = nullptr;
  void (*undo)(struct ncclAsyncJob*) = nullptr;
  void (*destructor)(void*) = nullptr;
  ncclComm* launchComm = nullptr;
  ncclCommInitRankAsyncJob* job = nullptr;
  ncclComm* jobComm = nullptr;
  ncclComm* jobParent = nullptr;
  ncclComm** jobNewcomm = nullptr;
  int cudaDev = -99, nranks = -99, myrank = -99, nId = -99;
  int color = -99, key = -99, childCount = -99, excludeRanksCount = -99;
  bool isGrow = true;
  bool hasCommId = false;
  ncclUniqueId commId{};
  std::vector<int> excludeRanks;
  std::string funcName;
};

// Suppresses ncclCommInitRankFunc and snapshots the job, so every field the caller computed stays observable.
// Like the real ncclAsyncLaunch, it runs the job's destructor on both success and failure.
class Grow_LaunchSpy {
 public:
  explicit Grow_LaunchSpy(ncclResult_t result = ncclSuccess,
                          std::function<void(ncclCommInitRankAsyncJob*)> onCapture = nullptr)
      : onCapture_(std::move(onCapture)),
        hook_(g_ncclAsyncLaunch, [this, result](struct ncclAsyncJob* raw, ncclResult_t (*func)(struct ncclAsyncJob*),
                                                void (*undo)(struct ncclAsyncJob*), void (*destructor)(void*),
                                                ncclComm* comm) {
          Capture(raw, func, undo, destructor, comm);
          if (destructor) destructor(raw);
          return result;
        }) {}

  int calls() const { return hook_.calls; }
  const Grow_LaunchRecord& rec() const { return rec_; }

 private:
  void Capture(struct ncclAsyncJob* raw, ncclResult_t (*func)(struct ncclAsyncJob*),
               void (*undo)(struct ncclAsyncJob*), void (*destructor)(void*), ncclComm* comm) {
    auto* job = reinterpret_cast<ncclCommInitRankAsyncJob*>(raw);
    rec_.job = job;
    rec_.func = func;
    rec_.undo = undo;
    rec_.destructor = destructor;
    rec_.launchComm = comm;
    rec_.jobComm = job->comm;
    rec_.jobParent = job->parent;
    rec_.jobNewcomm = job->newcomm;
    rec_.cudaDev = job->cudaDev;
    rec_.nranks = job->nranks;
    rec_.myrank = job->myrank;
    rec_.nId = job->nId;
    rec_.color = job->color;
    rec_.key = job->key;
    rec_.childCount = job->childCount;
    rec_.excludeRanksCount = job->excludeRanksCount;
    rec_.isGrow = job->isGrow;
    rec_.funcName = job->funcName;
    rec_.hasCommId = job->commId != nullptr;
    if (job->commId) {
      std::memcpy(&rec_.commId, job->commId, sizeof(ncclUniqueId));
    }
    if (job->excludeRanksList) {
      rec_.excludeRanks.assign(job->excludeRanksList, job->excludeRanksList + job->excludeRanksCount);
    }
    if (onCapture_) onCapture_(job);
  }
  Grow_LaunchRecord rec_;
  std::function<void(ncclCommInitRankAsyncJob*)> onCapture_;
  ScopedHook<ncclResult_t(struct ncclAsyncJob*, ncclResult_t (*)(struct ncclAsyncJob*),
                          void (*)(struct ncclAsyncJob*), void (*)(void*), ncclComm*)>
      hook_;
};

// Records every free() the unit made and performs none of them, so the test can prove which release happened.
class Grow_FreeSpy {
 public:
  Grow_FreeSpy() : hook_(g_microFree, [this](void* p) { freed_.push_back(p); }) {}
  const std::vector<void*>& freed() const { return freed_; }

 private:
  std::vector<void*> freed_;
  ScopedHook<void(void*)> hook_;
};

ncclResult_t Grow_RunExisting(ncclComm* parent, int nRanks, const ncclUniqueId* id, ncclComm_t* out,
                              ncclConfig_t* config) {
  return ncclCommGrow_impl(parent, nRanks, id, /*rank=*/-1, out, config);
}

// hipThreadExchangeStreamCaptureMode is fail-loud by default; the real one succeeds and ncclCudaHostCalloc needs it.
void Grow_AllowHostAlloc() { g_hipAsyncOpsResult = hipSuccess; }

ncclUniqueId Grow_MakeUniqueId(unsigned char fill) {
  ncclUniqueId id{};
  std::memset(&id, fill, sizeof(id));
  return id;
}

void Grow_ExpectRejected(int nRanks, const char* expectedLog) {
  Grow_ParentComm parent;
  ncclComm_t out = kGrow_NewcommPoison;
  ncclResult_t res = ncclSuccess;
  const std::string log =
      RcclUnitTesting::CaptureLog([&]() { res = Grow_RunExisting(parent.get(), nRanks, nullptr, &out, nullptr); });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_EQ(kGrow_NewcommPoison, out) << "the nRanks guard returns before *newcomm is cleared";
  EXPECT_TRUE(LogHas(log, expectedLog)) << "actual log:\n" << log;
}
}  // namespace

TEST_F(InitMicrotest, CommGrow_NullNewcomm_ReturnsInvalidArgumentWithoutBroadcasting) {
  Grow_ParentComm parent;
  EXPECT_EQ(ncclInvalidArgument,
            ncclCommGrow_impl(parent.get(), kGrow_TargetRanks, nullptr, /*rank=*/-1, nullptr, nullptr));
  EXPECT_EQ(0, g_bcastGrowHandleCalls);
}

TEST_F(InitMicrotest, CommGrow_ZeroNRanks_WarnsAndLeavesNewcommUntouched) {
  Grow_ExpectRejected(0, "ncclCommGrow: total ranks must be positive, got 0");
}

TEST_F(InitMicrotest, CommGrow_NegativeNRanks_WarnsAndLeavesNewcommUntouched) {
  Grow_ExpectRejected(-3, "ncclCommGrow: total ranks must be positive, got -3");
}

TEST_F(InitMicrotest, CommGrow_NRanksEqualsParentRanks_WarnsAndLeavesNewcommUntouched) {
  Grow_ExpectRejected(kGrow_ParentRanks, "ncclCommGrow: total ranks 4 is less than current ranks 4");
}

TEST_F(InitMicrotest, CommGrow_NRanksBelowParentRanks_WarnsAndLeavesNewcommUntouched) {
  Grow_ExpectRejected(kGrow_ParentRanks - 1, "ncclCommGrow: total ranks 3 is less than current ranks 4");
}

TEST_F(InitMicrotest, CommGrow_CorruptedParentComm_ReturnsInvalidArgumentAndClearsNewcomm) {
  Grow_ParentComm parent;
  parent->startMagic = 0;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  EXPECT_EQ(ncclInvalidArgument, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, nullptr));
  EXPECT_EQ(nullptr, out) << "*newcomm is cleared before the CommCheck";
  EXPECT_EQ(0, spy.calls());
}

TEST_F(InitMicrotest, CommGrow_ExistingRankNotReady_ReturnsInvalidArgumentAndClearsNewcomm) {
  Grow_ParentComm parent;
  parent->asyncResult = ncclInProgress;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  EXPECT_EQ(ncclInvalidArgument, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, nullptr));
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, parent->childCount) << "childCount must not advance for a comm that never grew";
  EXPECT_EQ(0, spy.calls());
}

TEST_F(InitMicrotest, CommGrow_ExistingRankPassesNonNegativeRank_WarnsAndLeavesChildCountUnchanged) {
  Grow_ParentComm parent;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog([&]() {
    res = ncclCommGrow_impl(parent.get(), kGrow_TargetRanks, nullptr, /*rank=*/0, &out, nullptr);
  });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, parent->childCount);
  EXPECT_EQ(0, spy.calls());
  EXPECT_TRUE(LogHas(log, "ncclCommGrow: existing ranks must pass rank=-1, got 0")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, CommGrow_NewRankNegativeRank_WarnsAndReturnsInvalidArgument) {
  Grow_LaunchSpy spy;
  const ncclUniqueId id = Grow_MakeUniqueId(0x11);
  ncclComm_t out = kGrow_NewcommPoison;
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog(
      [&]() { res = ncclCommGrow_impl(nullptr, kGrow_TargetRanks, &id, /*rank=*/-2, &out, nullptr); });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  EXPECT_TRUE(LogHas(log, "ncclCommGrow: new ranks must pass valid rank >= 0, got -2")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, CommGrow_NewRankNullUniqueId_WarnsAndReturnsInvalidArgument) {
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog(
      [&]() { res = ncclCommGrow_impl(nullptr, kGrow_TargetRanks, nullptr, /*rank=*/1, &out, nullptr); });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  EXPECT_TRUE(LogHas(log, "ncclCommGrow: new ranks must pass non-NULL uniqueId")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, CommGrow_NewRankAtNRanks_WarnsAndReturnsInvalidArgument) {
  Grow_LaunchSpy spy;
  const ncclUniqueId id = Grow_MakeUniqueId(0x11);
  ncclComm_t out = kGrow_NewcommPoison;
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog(
      [&]() { res = ncclCommGrow_impl(nullptr, kGrow_TargetRanks, &id, kGrow_TargetRanks, &out, nullptr); });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  EXPECT_TRUE(LogHas(log, "ncclCommGrow: new rank 6 exceeds total ranks 6")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, CommGrow_BoundaryRankMagicMismatch_WarnsAndBroadcastsAsNonRoot) {
  Grow_ParentComm parent;
  parent->rank = 0;
  const uint64_t wrongMagic = hashCombine(kGrow_ParentMagic, 1) ^ 0xFFULL;
  ScopedHook bcast(g_bcastGrowHandle, [&](struct ncclBootstrapHandle* h, ncclComm*, bool) {
    h->magic = wrongMagic;
    return ncclSuccess;
  });
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  ncclResult_t res = ncclSuccess;
  const std::string log = RcclUnitTesting::CaptureLog(
      [&]() { res = Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, nullptr); });
  EXPECT_EQ(ncclInvalidArgument, res);
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(1, bcast.calls);
  EXPECT_FALSE(g_bcastGrowHandleIsRoot) << "a growing member receives the handle, it does not mint it";
  EXPECT_EQ(1, parent->childCount) << "childCount advances before the handle is validated";
  EXPECT_EQ(0, spy.calls());
  EXPECT_TRUE(LogHas(log, "ncclCommGrow: magic mismatch computed by the root")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, CommGrow_BoundaryRankMagicMatches_ReplacesUniqueIdWithReceivedHandle) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->rank = 0;
  ncclBootstrapHandle sent{};
  std::memset(&sent, 0x3C, sizeof(sent));
  sent.magic = hashCombine(kGrow_ParentMagic, 1);
  ScopedHook bcast(g_bcastGrowHandle, [&](struct ncclBootstrapHandle* h, ncclComm*, bool) {
    *h = sent;
    return ncclSuccess;
  });
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;

  ASSERT_EQ(ncclSuccess, Grow_RunExisting(parent.get(), kGrow_TargetRanks, /*uniqueId=*/nullptr, &out, nullptr));

  EXPECT_EQ(1, bcast.calls);
  ASSERT_EQ(1, spy.calls());
  EXPECT_EQ(1, spy.rec().nId) << "the received handle stands in for the caller's absent uniqueId";
  ASSERT_TRUE(spy.rec().hasCommId);
  EXPECT_EQ(0, std::memcmp(&spy.rec().commId, &sent, sizeof(sent)));
  const auto* commIdBytes = reinterpret_cast<const unsigned char*>(&spy.rec().commId);
  EXPECT_TRUE(std::all_of(commIdBytes + sizeof(sent), commIdBytes + sizeof(ncclUniqueId),
                          [](unsigned char byte) { return byte == 0; }));
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, CommGrow_LastRankIsBoundary_ReceivesHandle) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->rank = kGrow_ParentRanks - 1;
  ScopedHook bcast(g_bcastGrowHandle, [&](struct ncclBootstrapHandle* h, ncclComm*, bool) {
    h->magic = hashCombine(kGrow_ParentMagic, 1);
    return ncclSuccess;
  });
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;

  ASSERT_EQ(ncclSuccess, Grow_RunExisting(parent.get(), kGrow_TargetRanks, /*uniqueId=*/nullptr, &out, nullptr));

  EXPECT_EQ(1, bcast.calls);
  EXPECT_EQ(1, spy.rec().nId);
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

// NCCL 2.32.6: existing ranks ignore the uniqueId argument; only new ranks use it.
TEST_F(InitMicrotest, CommGrow_MiddleRank_IgnoresCallerUniqueId) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  ScopedHook bcast(g_bcastGrowHandle, [&](struct ncclBootstrapHandle*, ncclComm*, bool) {
    ADD_FAILURE() << "only ranks 0 and N-1 receive the grow handle";
    return ncclSuccess;
  });
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;
  const ncclUniqueId callerId = Grow_MakeUniqueId(0xA5);

  ASSERT_EQ(ncclSuccess, Grow_RunExisting(parent.get(), kGrow_TargetRanks, &callerId, &out, nullptr));

  ASSERT_EQ(1, spy.calls());
  EXPECT_EQ(0, spy.rec().nId) << "an existing middle rank must not bootstrap from the caller's uniqueId";
  EXPECT_FALSE(spy.rec().hasCommId);
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, CommGrow_SingleRankParent_UsesReceivedHandleNotCallerUniqueId) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->nRanks = 1;
  parent->rank = 0;
  ncclBootstrapHandle sent{};
  std::memset(&sent, 0x3C, sizeof(sent));
  sent.magic = hashCombine(kGrow_ParentMagic, 1);
  ScopedHook bcast(g_bcastGrowHandle, [&](struct ncclBootstrapHandle* h, ncclComm*, bool isRoot) {
    EXPECT_FALSE(isRoot);
    *h = sent;
    return ncclSuccess;
  });
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;
  const ncclUniqueId callerId = Grow_MakeUniqueId(0xA5);

  ASSERT_EQ(ncclSuccess, Grow_RunExisting(parent.get(), /*nRanks=*/2, &callerId, &out, nullptr));

  EXPECT_EQ(1, bcast.calls) << "a one-rank parent is its own boundary rank and must receive the handle";
  ASSERT_EQ(1, spy.calls());
  EXPECT_EQ(1, spy.rec().nId);
  ASSERT_TRUE(spy.rec().hasCommId);
  EXPECT_EQ(0, std::memcmp(&spy.rec().commId, &sent, sizeof(sent))) << "the caller's uniqueId must be ignored";
  const auto* commIdBytes = reinterpret_cast<const unsigned char*>(&spy.rec().commId);
  EXPECT_TRUE(std::all_of(commIdBytes + sizeof(sent), commIdBytes + sizeof(ncclUniqueId),
                          [](unsigned char byte) { return byte == 0; }))
      << "no caller-id bytes may survive past the handle";
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, CommGrow_MiddleRank_SkipsHandleBroadcastAndLaunchesWithoutCommId) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  ScopedHook bcast(g_bcastGrowHandle, [&](struct ncclBootstrapHandle*, ncclComm*, bool) {
    ADD_FAILURE() << "only ranks 0 and N-1 receive the grow handle";
    return ncclSuccess;
  });
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;

  ASSERT_EQ(ncclSuccess, Grow_RunExisting(parent.get(), kGrow_TargetRanks, /*uniqueId=*/nullptr, &out, nullptr));

  EXPECT_EQ(0, bcast.calls);
  EXPECT_EQ(0, spy.rec().nId);
  EXPECT_FALSE(spy.rec().hasCommId);
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

// NCCL 2.32.6 dropped the `comm->nRanks > 1` guard: rank 0 of a one-rank parent is both boundary ranks,
// so it receives the grow handle like any other boundary rank.
TEST_F(InitMicrotest, CommGrow_SingleRankParent_ReceivesHandleBroadcast) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->nRanks = 1;
  parent->rank = 0;
  ScopedHook bcast(g_bcastGrowHandle, [&](struct ncclBootstrapHandle* h, ncclComm*, bool) {
    h->magic = hashCombine(kGrow_ParentMagic, 1);
    return ncclSuccess;
  });
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;

  ASSERT_EQ(ncclSuccess, Grow_RunExisting(parent.get(), /*nRanks=*/2, /*uniqueId=*/nullptr, &out, nullptr));

  EXPECT_EQ(1, bcast.calls);
  EXPECT_EQ(1, spy.rec().nId);
  EXPECT_EQ(1, parent->childCount);
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, CommGrow_BroadcastFails_PropagatesAndSkipsLaunch) {
  Grow_ParentComm parent;
  parent->rank = 0;
  g_bcastGrowHandleResult = ncclInternalError;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  EXPECT_EQ(ncclInternalError, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, nullptr));
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
}

TEST_F(InitMicrotest, CommGrow_CommAllocFails_ReturnsSystemErrorAndSkipsLaunch) {
  Grow_ParentComm parent;
  Grow_LaunchSpy spy;
  g_callocFailAt = g_callocCallIndex;
  ncclComm_t out = kGrow_NewcommPoison;
  EXPECT_EQ(ncclSystemError, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, nullptr));
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
}

TEST_F(InitMicrotest, CommGrow_AbortFlagAllocFails_ReturnsSystemErrorAndReleasesTheComm) {
  Grow_ParentComm parent;
  Grow_LaunchSpy spy;
  g_callocFailAt = g_callocCallIndex + 1;
  ncclComm_t out = kGrow_NewcommPoison;
  Grow_FreeSpy frees;

  EXPECT_EQ(ncclSystemError, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, nullptr));

  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  // NCCL 2.32.6 also frees config.netName, still NULL here because the config was never parsed.
  ASSERT_EQ(4u, frees.freed().size()) << "the half-built comm, its two unset abort slots and its netName";
  EXPECT_EQ(nullptr, frees.freed()[2]) << "config.netName";
  for (void* p : frees.freed()) {
    ::free(p);
  }
}

TEST_F(InitMicrotest, CommGrow_AbortFlagDevAllocFails_ReturnsCudaErrorAndSkipsLaunch) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  Grow_LaunchSpy spy;
  ScopedHook hostMalloc(g_hipHostMalloc, [](void**, std::size_t, unsigned) { return hipErrorOutOfMemory; });
  ncclComm_t out = kGrow_NewcommPoison;
  Grow_FreeSpy frees;

  EXPECT_EQ(ncclUnhandledCudaError, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, nullptr));

  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(1, hostMalloc.calls);
  EXPECT_EQ(0, spy.calls());
  ASSERT_EQ(4u, frees.freed().size()) << "abortFlag, abortFlagRefCount, config.netName and the comm";
  EXPECT_EQ(nullptr, frees.freed()[2]) << "config.netName was never parsed";
  for (void* p : frees.freed()) {
    ::free(p);
  }
}

TEST_F(InitMicrotest, CommGrow_AbortFlagRefCountAllocFails_ReturnsSystemErrorAndReleasesTheHostBufferToo) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  Grow_LaunchSpy spy;
  int hostFrees = 0;
  ScopedHook hostFree(g_hipHostFree, [&](void* p) {
    ++hostFrees;
    ::free(p);
    return hipSuccess;
  });
  g_callocFailAt = g_callocCallIndex + 2;
  ncclComm_t out = kGrow_NewcommPoison;
  Grow_FreeSpy frees;

  EXPECT_EQ(ncclSystemError, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, nullptr));

  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  EXPECT_EQ(1, hostFrees) << "abortFlagDev was already mapped when the refcount calloc failed";
  ASSERT_EQ(4u, frees.freed().size());
  EXPECT_NE(nullptr, frees.freed()[0]) << "abortFlag really was allocated, unlike on the +1 rung";
  EXPECT_EQ(nullptr, frees.freed()[1]) << "abortFlagRefCount never became non-NULL";
  EXPECT_EQ(nullptr, frees.freed()[2]) << "config.netName was never parsed";
  for (void* p : frees.freed()) {
    ::free(p);
  }
}

TEST_F(InitMicrotest, CommGrow_ParentDoesNotShare_FailPathReleasesAbortResourcesAndComm) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->shareResources = false;
  ncclConfig_t bad = NCCL_CONFIG_INITIALIZER;
  bad.blocking = 7;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  Grow_FreeSpy frees;

  EXPECT_EQ(ncclInvalidArgument, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, &bad));

  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  ASSERT_EQ(4u, frees.freed().size()) << "abortFlag, abortFlagRefCount, config.netName and the comm itself";
  EXPECT_EQ(nullptr, frees.freed()[2]) << "a rejected config never publishes netName";
  for (void* p : frees.freed()) {
    ::free(p);
  }
}

// A parent left with shareResources set by an earlier split/shrink changes
// nothing: grow never adopts the parent's abort resources, so it frees its own.
TEST_F(InitMicrotest, CommGrow_ParentSharesResources_FailPathStillReleasesItsOwnAbortResources) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->shareResources = true;
  ncclConfig_t bad = NCCL_CONFIG_INITIALIZER;
  bad.blocking = 7;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  Grow_FreeSpy frees;

  EXPECT_EQ(ncclInvalidArgument, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, &bad));

  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  ASSERT_EQ(4u, frees.freed().size()) << "abortFlag, abortFlagRefCount, config.netName and the comm itself";
  EXPECT_NE(nullptr, frees.freed()[0]);
  EXPECT_NE(parent->abortFlag, frees.freed()[0]) << "the grown comm's own abort flag, never the parent's";
  EXPECT_NE(nullptr, frees.freed()[1]);
  EXPECT_EQ(nullptr, frees.freed()[2]);
  EXPECT_EQ(NCCL_MAGIC, static_cast<ncclComm*>(frees.freed()[3])->startMagic);
  EXPECT_EQ(1, *parent->abortFlagRefCount) << "the parent's own reference is untouched";
  for (void* p : frees.freed()) {
    ::free(p);
  }
}

TEST_F(InitMicrotest, CommGrow_ExistingRankNullConfig_CopiesParentConfigIntoNewComm) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;

  ASSERT_EQ(ncclSuccess, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, /*config=*/nullptr));

  ASSERT_NE(nullptr, out);
  EXPECT_EQ(kGrow_ParentMinCTAs, out->config.minCTAs);
  EXPECT_EQ(kGrow_ParentMinCTAs, out->config.maxCTAs);
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, CommGrow_ExistingRankWithConfig_ParsesSuppliedConfigOverParent) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  cfg.minCTAs = kGrow_SuppliedMinCTAs;
  cfg.maxCTAs = kGrow_SuppliedMinCTAs;
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;

  ASSERT_EQ(ncclSuccess, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, &cfg));

  ASSERT_NE(nullptr, out);
  EXPECT_EQ(kGrow_SuppliedMinCTAs, out->config.minCTAs);
  EXPECT_EQ(kGrow_ParentMinCTAs, parent->config.minCTAs) << "the parent's config is a source, never a destination";
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, CommGrow_InvalidConfig_ReturnsInvalidArgumentAndSkipsLaunch) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  ncclConfig_t bad = NCCL_CONFIG_INITIALIZER;
  bad.magic = 0;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  EXPECT_EQ(ncclInvalidArgument, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, &bad));
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
}

TEST_F(InitMicrotest, CommGrow_ExistingRankHappyPath_LaunchesInitRankFuncOnTheNewComm) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  const ncclUniqueId id = Grow_MakeUniqueId(0x7E);
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;
  ncclResult_t res = ncclSuccess;
  std::string log;
  {
    ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
    log = RcclUnitTesting::CaptureLog(
        [&]() { res = Grow_RunExisting(parent.get(), kGrow_TargetRanks, &id, &out, nullptr); });
  }

  ASSERT_EQ(ncclSuccess, res);
  ASSERT_EQ(1, spy.calls());
  const Grow_LaunchRecord& r = spy.rec();
  EXPECT_EQ(&ncclCommInitRankFunc, r.func);
  EXPECT_EQ(nullptr, r.undo);
  EXPECT_EQ(&childCommCleanupJob, r.destructor);
  EXPECT_EQ(out, r.launchComm) << "grow launches against the new comm, not the parent";
  EXPECT_EQ(out, r.jobComm);
  EXPECT_EQ(parent.get(), r.jobParent);
  EXPECT_EQ(&out, r.jobNewcomm);
  EXPECT_EQ(kGrow_ParentCudaDev, r.cudaDev);
  EXPECT_EQ(kGrow_TargetRanks, r.nranks) << "the grown size comes from the argument, not the parent";
  EXPECT_EQ(kGrow_ParentRank, r.myrank);
  EXPECT_EQ(kGrow_ParentRank, r.key);
  EXPECT_EQ(0, r.color);
  EXPECT_TRUE(r.isGrow);
  // NCCL 2.32.6 discards an existing rank's uniqueId argument; only boundary ranks get one, from bcastGrowHandle.
  EXPECT_EQ(0, r.nId) << "a middle existing rank's caller-supplied uniqueId is ignored";
  EXPECT_EQ("ncclCommGrow", r.funcName);
  EXPECT_FALSE(r.hasCommId);
  EXPECT_EQ(ncclInProgress, out->initState);
  EXPECT_EQ(NCCL_MAGIC, out->startMagic);
  EXPECT_EQ(NCCL_MAGIC, out->endMagic);
  ASSERT_NE(nullptr, out->abortFlagRefCount);
  EXPECT_EQ(1, *out->abortFlagRefCount);
  EXPECT_NE(parent->abortFlag, out->abortFlag) << "a grown comm never shares the parent's abort flag";
  EXPECT_TRUE(LogHas(log, "ncclCommGrow: existing rank creating new communicator with 6 total ranks"))
      << "actual log:\n" << log;
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, CommGrow_NewRankHappyPath_UsesCurrentDeviceAndCallerRank) {
  Grow_AllowHostAlloc();
  constexpr int kNewRank = 3;
  constexpr int kCurrentDevice = 6;
  g_currentDevice = kCurrentDevice;
  const ncclUniqueId id = Grow_MakeUniqueId(0x2D);
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  cfg.minCTAs = kGrow_SuppliedMinCTAs;
  cfg.maxCTAs = kGrow_SuppliedMinCTAs;
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;
  ncclResult_t res = ncclSuccess;
  std::string log;
  {
    ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
    log = RcclUnitTesting::CaptureLog([&]() {
      res = ncclCommGrow_impl(/*comm=*/nullptr, /*nRanks=*/8, &id, kNewRank, &out, &cfg);
    });
  }

  ASSERT_EQ(ncclSuccess, res);
  ASSERT_EQ(1, spy.calls());
  const Grow_LaunchRecord& r = spy.rec();
  EXPECT_EQ(nullptr, r.jobParent) << "a joining rank has no parent communicator";
  EXPECT_EQ(kCurrentDevice, r.cudaDev);
  EXPECT_EQ(kNewRank, r.myrank);
  EXPECT_EQ(kNewRank, r.key);
  EXPECT_EQ(8, r.nranks);
  EXPECT_TRUE(r.isGrow);
  EXPECT_EQ("ncclCommGrow", r.funcName);
  EXPECT_EQ(kGrow_SuppliedMinCTAs, out->config.minCTAs);
  EXPECT_TRUE(LogHas(log, "ncclCommGrow: new rank creating new communicator with 8 total ranks"))
      << "actual log:\n" << log;
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, CommGrow_NewRankNullConfig_UsesDefaultConfig) {
  Grow_AllowHostAlloc();
  const ncclUniqueId id = Grow_MakeUniqueId(0x2D);
  Grow_LaunchSpy spy;
  ncclComm_t out = nullptr;

  ASSERT_EQ(ncclSuccess, ncclCommGrow_impl(nullptr, /*nRanks=*/8, &id, /*rank=*/0, &out, /*config=*/nullptr));

  ASSERT_NE(nullptr, out);
  EXPECT_EQ(1, out->config.blocking) << "an absent config is parsed as defaults, never copied from a null parent";
  Rank_ReleaseComm(out, /*ownsAbortResources=*/true);
}

// The joining rank's device query runs after the job and comm exist, so its failure must unwind
// both (LSan reports the comm and commId otherwise) instead of returning past fail:.
TEST_F(InitMicrotest, CommGrow_NewRankGetDeviceFails_ReleasesTheJobAndClearsNewcomm) {
  Grow_AllowHostAlloc();
  const ncclUniqueId id = Grow_MakeUniqueId(0x2E);
  Grow_LaunchSpy spy;
  DeleteWatch watch(nullptr);
  watch.ArmOnNextNothrowNew(sizeof(ncclCommInitRankAsyncJob));
  ScopedHook getDevice(g_hipGetDevice, [](int*) { return hipErrorInvalidValue; });
  ncclComm_t out = kGrow_NewcommPoison;

  EXPECT_EQ(ncclUnhandledCudaError, ncclCommGrow_impl(nullptr, /*nRanks=*/8, &id, /*rank=*/0, &out, nullptr));

  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  EXPECT_EQ(1, getDevice.calls);
  ASSERT_TRUE(watch.armed()) << "the job was never allocated";
  EXPECT_EQ(1, watch.hits());
}

// Only a boundary rank has a commId to copy (NCCL 2.32.6 drops an existing rank's uniqueId argument).
TEST_F(InitMicrotest, CommGrow_CommIdAllocFails_ReturnsSystemErrorAndClearsNewcomm) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->rank = 0;
  ScopedHook bcast(g_bcastGrowHandle, [&](struct ncclBootstrapHandle* h, ncclComm*, bool) {
    h->magic = hashCombine(kGrow_ParentMagic, 1);
    return ncclSuccess;
  });
  Grow_LaunchSpy spy;
  g_callocFailAt = g_callocCallIndex + 3;
  ncclComm_t out = kGrow_NewcommPoison;
  EXPECT_EQ(ncclSystemError, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, nullptr));
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
}

// The launch's destructor owns the job and its commId once ncclAsyncLaunch is called, so
// fail: must neither read nor delete the job again.
TEST_F(InitMicrotest, CommGrow_AsyncLaunchFails_PropagatesClearsNewcommAndReleasesTheJobAndCommIdOnce) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->rank = 0;  // a boundary rank, so the job carries a commId (the received grow handle)
  ScopedHook bcast(g_bcastGrowHandle, [&](struct ncclBootstrapHandle* h, ncclComm*, bool) {
    h->magic = hashCombine(kGrow_ParentMagic, 1);
    return ncclSuccess;
  });
  DeleteWatch watch(nullptr);
  void* commId = nullptr;
  Grow_LaunchSpy spy(ncclInternalError, [&](ncclCommInitRankAsyncJob* job) {
    commId = job->commId;
    watch.Arm(job);
  });
  ncclComm_t out = nullptr;
  Grow_FreeSpy frees;

  EXPECT_EQ(ncclInternalError, Grow_RunExisting(parent.get(), kGrow_TargetRanks, nullptr, &out, nullptr));

  EXPECT_EQ(1, spy.calls());
  EXPECT_EQ(nullptr, out) << "a failed launch must not publish a half-built comm";
  EXPECT_EQ(1, watch.hits()) << "only the launch's destructor deletes the job";
  ASSERT_NE(nullptr, commId);
  EXPECT_EQ(1, std::count(frees.freed().begin(), frees.freed().end(), commId))
      << "the destructor releases the commId exactly once";
  for (void* p : frees.freed()) {
    ::free(p);
  }
}

namespace {

constexpr int kGrow_SplitColor = 3;
constexpr int kGrow_SplitKey = 9;
constexpr int kGrow_ParentChildCount = 7;
constexpr char kGrow_Caller[] = "microCaller";

ncclResult_t Grow_RunSplit(ncclComm* parent, int color, int key, ncclComm_t* out, ncclConfig_t* config) {
  return ncclCommInitChildComm(parent, out, /*isShrink=*/false, NCCL_SHRINK_DEFAULT, color, key,
                               /*excludeRanksList=*/nullptr, /*excludeRanksCount=*/0, config, kGrow_Caller);
}

ncclResult_t Grow_RunShrink(ncclComm* parent, int flags, int* excludeRanksList, int excludeRanksCount,
                            ncclComm_t* out) {
  return ncclCommInitChildComm(parent, out, /*isShrink=*/true, flags, /*color=*/0, parent->rank, excludeRanksList,
                               excludeRanksCount, /*config=*/nullptr, kGrow_Caller);
}

}  // namespace

TEST_F(InitMicrotest, InitChildComm_GetDeviceFails_ReturnsCudaErrorBeforeAnyValidation) {
  ScopedHook getDevice(g_hipGetDevice, [](int*) { return hipErrorInvalidValue; });
  ncclComm_t out = kGrow_NewcommPoison;
  EXPECT_EQ(ncclUnhandledCudaError, Grow_RunSplit(/*parent=*/nullptr, kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));
  EXPECT_EQ(nullptr, out) << "*newcomm is cleared before the device query";
  EXPECT_EQ(1, getDevice.calls);
}

TEST_F(InitMicrotest, InitChildComm_SetDeviceFails_ReturnsCudaErrorAndRestoresDevice) {
  Grow_ParentComm parent;
  constexpr int kOldDevice = 1;
  g_currentDevice = kOldDevice;
  int setCalls = 0;
  ScopedHook setDevice(g_hipSetDevice, [&](int dev) -> hipError_t {
    if (++setCalls == 1) return hipErrorInvalidValue;
    g_currentDevice = dev;
    return hipSuccess;
  });
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  EXPECT_EQ(ncclUnhandledCudaError, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));

  EXPECT_EQ(nullptr, out) << "*newcomm is cleared before any validation that can fail";
  EXPECT_EQ(2, setDevice.calls);
  EXPECT_EQ(kOldDevice, g_currentDevice);
  EXPECT_EQ(0, spy.calls());
}

TEST_F(InitMicrotest, InitChildComm_SplitNoColor_LaunchesWithoutAllocatingChild) {
  Grow_ParentComm parent;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  ncclResult_t res = ncclSuccess;
  std::string log;
  {
    ScopedDebugLogging dbg(NCCL_LOG_INFO, NCCL_ALL);
    log = RcclUnitTesting::CaptureLog(
        [&]() { res = Grow_RunSplit(parent.get(), NCCL_SPLIT_NOCOLOR, kGrow_SplitKey, &out, nullptr); });
  }

  EXPECT_EQ(ncclSuccess, res);
  EXPECT_EQ(nullptr, out);
  ASSERT_EQ(1, spy.calls());
  EXPECT_EQ(nullptr, spy.rec().jobComm) << "a colourless rank still joins the job, with no child of its own";
  EXPECT_EQ(NCCL_SPLIT_NOCOLOR, spy.rec().color);
  EXPECT_EQ(parent.get(), spy.rec().launchComm);
  EXPECT_TRUE(LogHas(log, "Rank 2 has color with NCCL_SPLIT_NOCOLOR, not creating a new communicator"))
      << "actual log:\n" << log;
}

TEST_F(InitMicrotest, InitChildComm_ShrinkIgnoresNoColor_StillAllocatesChild) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  int exclude[1] = {0};
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  ASSERT_EQ(ncclSuccess, ncclCommInitChildComm(parent.get(), &out, /*isShrink=*/true, NCCL_SHRINK_DEFAULT,
                                               NCCL_SPLIT_NOCOLOR, parent->rank, exclude, 1, nullptr, kGrow_Caller));

  ASSERT_EQ(1, spy.calls());
  ASSERT_NE(nullptr, spy.rec().jobComm) << "NCCL_SPLIT_NOCOLOR is a split concept and must not skip a shrink child";
  Rank_ReleaseComm(spy.rec().jobComm, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, InitChildComm_Split_AllocatesChildAndLaunchesOnTheParent) {
  Grow_AllowHostAlloc();
  constexpr int kSplitOldDevice = 1;
  g_currentDevice = kSplitOldDevice;
  Grow_ParentComm parent;
  parent->childCount = kGrow_ParentChildCount;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  ASSERT_EQ(ncclSuccess, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));

  EXPECT_EQ(nullptr, out) << "*newcomm stays null until the async job completes";
  ASSERT_EQ(1, spy.calls());
  const Grow_LaunchRecord& r = spy.rec();
  ncclComm* child = r.jobComm;
  ASSERT_NE(nullptr, child);
  EXPECT_EQ(&ncclCommInitRankFunc, r.func);
  EXPECT_EQ(nullptr, r.undo);
  EXPECT_EQ(&childCommCleanupJob, r.destructor);
  EXPECT_EQ(parent.get(), r.launchComm) << "a split launches against the parent, not the child";
  EXPECT_EQ(parent.get(), r.jobParent);
  EXPECT_EQ(&out, r.jobNewcomm);
  EXPECT_EQ(kGrow_SplitColor, r.color);
  EXPECT_EQ(kGrow_SplitKey, r.key);
  EXPECT_EQ(kGrow_ParentChildCount + 1, r.childCount);
  EXPECT_EQ(kGrow_ParentChildCount + 1, parent->childCount);
  EXPECT_EQ(kGrow_ParentCudaDev, r.cudaDev);
  EXPECT_EQ(kGrow_Caller, r.funcName);
  EXPECT_FALSE(r.isGrow);
  EXPECT_EQ(NCCL_MAGIC, child->startMagic);
  EXPECT_EQ(NCCL_MAGIC, child->endMagic);
  EXPECT_EQ(ncclInProgress, child->initState);  // NCCL 2.32: was ncclInternalError until init succeeded
  EXPECT_FALSE(parent->shareResources);
  ASSERT_NE(nullptr, child->abortFlag);
  EXPECT_NE(parent->abortFlag, child->abortFlag);
  EXPECT_EQ(child->abortFlag, parent->childAbortFlag);
  EXPECT_EQ(child->abortFlagDev, parent->childAbortFlagDev);
  ASSERT_NE(nullptr, child->abortFlagRefCount);
  EXPECT_EQ(1, *child->abortFlagRefCount);
  EXPECT_EQ(kGrow_ParentMinCTAs, child->config.minCTAs);
  EXPECT_EQ(kSplitOldDevice, g_currentDevice) << "the caller's device is restored before returning";
  Rank_ReleaseComm(child, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, InitChildComm_SplitShareEnabled_ReusesParentAbortResources) {
  Grow_ParentComm parent;
  parent->config.splitShare = 1;
  parent->childAbortFlag = parent->abortFlag;
  parent->childAbortFlagDev = parent->abortFlagDev;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  ASSERT_EQ(ncclSuccess, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));

  ncclComm* child = spy.rec().jobComm;
  ASSERT_NE(nullptr, child);
  EXPECT_TRUE(parent->shareResources);
  EXPECT_EQ(parent->abortFlag, child->abortFlag);
  EXPECT_EQ(parent->abortFlagDev, child->abortFlagDev);
  EXPECT_EQ(parent->abortFlagRefCount, child->abortFlagRefCount);
  EXPECT_EQ(nullptr, parent->childAbortFlag) << "a sharing parent has no separate child abort flag to watch";
  EXPECT_EQ(2, *parent->abortFlagRefCount);
  Rank_ReleaseComm(child, /*ownsAbortResources=*/false);
}

TEST_F(InitMicrotest, InitChildComm_RevokedParent_ForcesFreshAbortResources) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->config.splitShare = 1;
  parent->revokedFlag = 1;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  ASSERT_EQ(ncclSuccess, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));

  ncclComm* child = spy.rec().jobComm;
  ASSERT_NE(nullptr, child);
  EXPECT_FALSE(parent->shareResources);
  EXPECT_NE(parent->abortFlag, child->abortFlag);
  EXPECT_EQ(1, *parent->abortFlagRefCount) << "a revoked parent's refcount must not be taken";
  Rank_ReleaseComm(child, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, InitChildComm_ShrinkDefaultMode_SharesWhenShrinkShareIsSet) {
  Grow_ParentComm parent;
  parent->config.shrinkShare = 1;
  parent->config.splitShare = 0;
  int exclude[1] = {0};
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  ASSERT_EQ(ncclSuccess, Grow_RunShrink(parent.get(), NCCL_SHRINK_DEFAULT, exclude, 1, &out));

  ncclComm* child = spy.rec().jobComm;
  ASSERT_NE(nullptr, child);
  EXPECT_TRUE(parent->shareResources) << "a shrink consults shrinkShare, never splitShare";
  EXPECT_EQ(parent->abortFlag, child->abortFlag);
  Rank_ReleaseComm(child, /*ownsAbortResources=*/false);
}

TEST_F(InitMicrotest, InitChildComm_ShrinkAbortMode_DoesNotShareEvenWithShrinkShareSet) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->config.shrinkShare = 1;
  int exclude[1] = {0};
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  ASSERT_EQ(ncclSuccess, Grow_RunShrink(parent.get(), NCCL_SHRINK_ABORT, exclude, 1, &out));

  ncclComm* child = spy.rec().jobComm;
  ASSERT_NE(nullptr, child);
  EXPECT_FALSE(parent->shareResources);
  EXPECT_NE(parent->abortFlag, child->abortFlag);
  Rank_ReleaseComm(child, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, InitChildComm_SplitShareUnsetWithShrinkShareSet_DoesNotShare) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->config.shrinkShare = 1;
  parent->config.splitShare = 0;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  ASSERT_EQ(ncclSuccess, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));

  ncclComm* child = spy.rec().jobComm;
  ASSERT_NE(nullptr, child);
  EXPECT_FALSE(parent->shareResources) << "a split consults splitShare, never shrinkShare";
  Rank_ReleaseComm(child, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, InitChildComm_Shrink_SortsCallerListAndCopiesItIntoTheJob) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  parent->childCount = kGrow_ParentChildCount;
  int exclude[3] = {kGrow_ParentRanks - 1, 1, 0};
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  ASSERT_EQ(ncclSuccess, Grow_RunShrink(parent.get(), NCCL_SHRINK_DEFAULT, exclude, 3, &out));

  EXPECT_EQ(0, exclude[0]);
  EXPECT_EQ(1, exclude[1]);
  EXPECT_EQ(kGrow_ParentRanks - 1, exclude[2]);
  const Grow_LaunchRecord& r = spy.rec();
  EXPECT_EQ(3, r.excludeRanksCount);
  EXPECT_EQ(std::vector<int>({0, 1, kGrow_ParentRanks - 1}), r.excludeRanks);
  EXPECT_EQ(0, r.childCount) << "a shrink does not consume a childCount slot";
  EXPECT_EQ(kGrow_ParentChildCount, parent->childCount);
  Rank_ReleaseComm(r.jobComm, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, InitChildComm_ConfigProvided_ParsesInsteadOfCopyingParent) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  cfg.minCTAs = kGrow_SuppliedMinCTAs;
  cfg.maxCTAs = kGrow_SuppliedMinCTAs;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  ASSERT_EQ(ncclSuccess, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, &cfg));

  ncclComm* child = spy.rec().jobComm;
  ASSERT_NE(nullptr, child);
  EXPECT_EQ(kGrow_SuppliedMinCTAs, child->config.minCTAs);
  EXPECT_EQ(kGrow_ParentMinCTAs, parent->config.minCTAs);
  Rank_ReleaseComm(child, /*ownsAbortResources=*/true);
}

TEST_F(InitMicrotest, InitChildComm_ConfigParseFails_ClearsTheParentChildAbortFlag) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
  cfg.splitShare = 7;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  EXPECT_EQ(ncclInvalidArgument, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, &cfg));

  EXPECT_FALSE(parent->shareResources);
  EXPECT_EQ(nullptr, parent->childAbortFlag) << "the parent must not keep the freed child abort flag";
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
}

TEST_F(InitMicrotest, InitChildComm_ChildAllocFails_ReturnsSystemErrorAndClearsNewcomm) {
  constexpr int kSplitOldDevice = 1;
  g_currentDevice = kSplitOldDevice;
  Grow_ParentComm parent;
  Grow_LaunchSpy spy;
  g_callocFailAt = g_callocCallIndex;
  ncclComm_t out = kGrow_NewcommPoison;

  EXPECT_EQ(ncclSystemError, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));

  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  EXPECT_EQ(kSplitOldDevice, g_currentDevice);
}

TEST_F(InitMicrotest, InitChildComm_AbortFlagDevAllocFails_ReleasesChildAndClearsNewcomm) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  Grow_LaunchSpy spy;
  ScopedHook hostMalloc(g_hipHostMalloc, [](void**, std::size_t, unsigned) { return hipErrorOutOfMemory; });
  ncclComm_t out = kGrow_NewcommPoison;
  Grow_FreeSpy frees;

  EXPECT_EQ(ncclUnhandledCudaError, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));

  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  // NCCL 2.32.6 also frees config.netName, still NULL because the config was never parsed.
  ASSERT_EQ(3u, frees.freed().size()) << "the child's abort flag, its netName and the child itself";
  EXPECT_EQ(nullptr, frees.freed()[1]) << "config.netName";
  EXPECT_NE(frees.freed()[0], frees.freed()[2]);
  for (void* p : frees.freed()) {
    ::free(p);
  }
}

// This child failed before linking its flags, so fail: must leave a sibling still linked in childAbortFlag alone.
TEST_F(InitMicrotest, InitChildComm_FailsBeforeLinking_LeavesTheLinkedSiblingsAbortFlag) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  uint32_t siblingFlag = 0;
  parent->childAbortFlag = &siblingFlag;
  Grow_LaunchSpy spy;
  ScopedHook hostMalloc(g_hipHostMalloc, [](void**, std::size_t, unsigned) { return hipErrorOutOfMemory; });
  ncclComm_t out = kGrow_NewcommPoison;
  Grow_FreeSpy frees;

  EXPECT_EQ(ncclUnhandledCudaError, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));

  EXPECT_EQ(&siblingFlag, parent->childAbortFlag);
  for (void* p : frees.freed()) {
    ::free(p);
  }
}

// A sharing child took a reference on the parent's abort flags; a failure
// before launch must drop it, or the parent's flags outlive every comm.
TEST_F(InitMicrotest, InitChildComm_SharedSplitConfigFails_DropsTheReferenceOnTheParentsAbortFlags) {
  Grow_ParentComm parent;
  parent->config.splitShare = 1;
  ncclConfig_t bad = NCCL_CONFIG_INITIALIZER;
  bad.blocking = 7;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  Grow_FreeSpy frees;

  EXPECT_EQ(ncclInvalidArgument, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, &bad));

  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  ASSERT_TRUE(parent->shareResources);
  EXPECT_EQ(1, *parent->abortFlagRefCount);
  // NCCL 2.32.6's fail: also frees config.netName, which a rejected config never set.
  ASSERT_EQ(2u, frees.freed().size()) << "config.netName and the child; the shared abort flags stay with the parent";
  EXPECT_EQ(nullptr, frees.freed()[0]);
  for (void* p : frees.freed()) {
    ::free(p);
  }
}

// A non-sharing child's flags were linked into the parent as childAbortFlag*;
// fail: frees them, so it must unlink them too or the next abort writes freed memory.
TEST_F(InitMicrotest, InitChildComm_SplitConfigFails_UnlinksTheFreedChildAbortFlagsFromTheParent) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  ncclConfig_t bad = NCCL_CONFIG_INITIALIZER;
  bad.blocking = 7;
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;
  Grow_FreeSpy frees;

  EXPECT_EQ(ncclInvalidArgument, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, &bad));

  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  ASSERT_FALSE(parent->shareResources);
  EXPECT_EQ(nullptr, parent->childAbortFlag);
  // NCCL 2.32.6's fail: also frees config.netName, which a rejected config never set.
  ASSERT_EQ(4u, frees.freed().size()) << "abortFlag, abortFlagRefCount, config.netName and the child itself";
  EXPECT_EQ(nullptr, frees.freed()[2]);
  for (void* p : frees.freed()) {
    ::free(p);
  }
}

TEST_F(InitMicrotest, InitChildComm_ExcludeListAllocFails_ReturnsSystemErrorAndSkipsLaunch) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  int exclude[2] = {0, 1};
  Grow_LaunchSpy spy;
  g_callocFailAt = g_callocCallIndex + 3;
  ncclComm_t out = kGrow_NewcommPoison;
  DeleteWatch watch(nullptr);
  watch.ArmOnNextNothrowNew(sizeof(ncclCommInitRankAsyncJob));
  ncclResult_t res = ncclSuccess;
  std::vector<void*> freed;
  {
    Grow_FreeSpy frees;
    res = Grow_RunShrink(parent.get(), NCCL_SHRINK_DEFAULT, exclude, 2, &out);
    freed = frees.freed();
  }

  EXPECT_EQ(ncclSystemError, res);
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(0, spy.calls());
  ASSERT_TRUE(watch.armed()) << "the job was never allocated";
  EXPECT_EQ(1, watch.hits()) << "fail: must delete the job it still owns before launch";
  // The one null free is the child's never-set config.netName (NCCL 2.32.6's fail: frees it).
  EXPECT_EQ(1, std::count(freed.begin(), freed.end(), nullptr))
      << "only config.netName is freed as null: childCommCleanupJob skips the never-allocated exclude list";
  for (void* p : freed) {
    ::free(p);
  }
}

TEST_F(InitMicrotest, InitChildComm_AsyncLaunchFails_ClearsNewcommRestoresDeviceAndReleasesTheJobOnce) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  constexpr int kOldDevice = 1;
  g_currentDevice = kOldDevice;
  DeleteWatch watch(nullptr);
  Grow_LaunchSpy spy(ncclInternalError, [&watch](ncclCommInitRankAsyncJob* job) { watch.Arm(job); });
  ncclComm_t out = kGrow_NewcommPoison;

  EXPECT_EQ(ncclInternalError, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));

  EXPECT_EQ(1, spy.calls());
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(kOldDevice, g_currentDevice);

  ASSERT_NE(nullptr, spy.rec().job);
  EXPECT_EQ(1, watch.hits()) << "ncclAsyncLaunch's destructor owns the job; fail: must not delete it again";
}

TEST_F(InitMicrotest, InitChildComm_RearchEnqueueRejects_ClearsNewcommAndReleasesTheJobOnce) {
  Grow_AllowHostAlloc();
  Grow_ParentComm parent;
  ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deft) -> int64_t {
    return std::strcmp(env, "ENQUEUE_REARCH_ENABLE") == 0 ? 1 : deft;
  });
  DeleteWatch watch(nullptr);
  ncclComm* enqueuedOn = nullptr;
  // Like the real ncclMgmtTaskEnqueue, a rejection runs the destructor before returning.
  ScopedHook enqueue(g_ncclMgmtTaskEnqueue, [&](struct ncclAsyncJob* job, ncclResult_t (*)(struct ncclAsyncJob*),
                                                void (*destructor)(void*), struct ncclComm* comm) {
    enqueuedOn = comm;
    watch.Arm(job);
    destructor(job);
    return ncclInvalidArgument;
  });
  Grow_LaunchSpy spy;
  ncclComm_t out = kGrow_NewcommPoison;

  EXPECT_EQ(ncclInvalidArgument, Grow_RunSplit(parent.get(), kGrow_SplitColor, kGrow_SplitKey, &out, nullptr));

  EXPECT_EQ(1, enqueue.calls);
  EXPECT_EQ(parent.get(), enqueuedOn);
  EXPECT_EQ(0, spy.calls()) << "the rearch path never reaches ncclAsyncLaunch";
  EXPECT_EQ(nullptr, out);
  EXPECT_EQ(1, watch.hits()) << "ncclMgmtTaskEnqueue's destructor owns the job; fail: must not delete it again";
  EXPECT_EQ(nullptr, parent->childAbortFlag);
}

// initTransportsRank (:1786-2213), rung 4: arming ncclTopoComputeP2pChannelsPerPeer opens it, ncclTopoPostset ends it.
namespace {

// Mirrors the allGatherInfo declared INSIDE initTransportsRank (:1487); Tr_InstallGathers checks sizeof and 3 fields.
struct Tr_GraphInfo {
  int pattern;
  int nChannels;
  int sameChannels;
  float bwIntra;
  float bwInter;
  int typeIntra;
  int typeInter;
  int crossNic;
};

struct Tr_AllGatherInfo {
  Tr_GraphInfo graphInfo[NCCL_NUM_ALGORITHMS];
  struct ncclTopoRanks topoRanks;
  int cpuArch;
  int cpuVendor;
  int localRanks;
  int nc;
  int romeTopoModelIdx;
  int treeCompact;
  // CE ReduceScatter per-chunk mode and resolved staging-slot count. Ranks that
  // disagree size peer windows differently and can SDMA past them.
  int ceReducePerChunk;
  int ceReduceNumStagingSlots;
  bool blocking;
  // fp8 widened ReduceScatter limits, agreed across ranks (rcclAgreeFp8RsWiden).
  int64_t fp8RsWidenMinRanks;
  int64_t fp8RsWidenScratchMb;
  bool fp8RsWidenScratchFailed;
  bool pivotA2AEnabled;
  bool ll128Enabled;
  char hostname[128];
  int p2pnChannelsPerPeer;
  int p2pMaxPeers;
  float minNetBw;
  int maxDevsPerNic;
  int localNetDeviceCount;
  int localNetCountByBw;
  float localNetBw;
  int localCollNetCount;
  int isAllNvlink;
  bool nicFused;
  int minCTAs;
  int maxCTAs;
  int64_t symCtas;
  int symHierCtas;
  int64_t symHierChunkBytes;
  int64_t symHierPipeline;
};

// One GPU node per rank, so ncclTopoRankToIndex (:1869) resolves and every rank carries an arch string.
void Tr_InstallGpuNodes(ncclTopoSystem* topo, int nRanks, const char* gcn) {
  topo->nodes[GPU].count = nRanks;
  for (int i = 0; i < nRanks; i++) {
    topo->nodes[GPU].nodes[i].gpu.rank = i;
    std::snprintf(topo->nodes[GPU].nodes[i].gpu.gcn, sizeof(topo->nodes[GPU].nodes[i].gpu.gcn), "%s", gcn);
  }
}

// Restores g_bootstrapAllGather when it goes out of scope; the installed lambda captures test-body locals.
class ScopedBootstrapAllGather {
 public:
  ScopedBootstrapAllGather() = default;
  ScopedBootstrapAllGather(const ScopedBootstrapAllGather&) = delete;
  ScopedBootstrapAllGather& operator=(const ScopedBootstrapAllGather&) = delete;
  ~ScopedBootstrapAllGather() {
    g_bootstrapAllGather = [](void*, void*, int) { return ncclInternalError; };
  }
};

// Scripts both allgathers; AllGather3 broadcasts this rank's row so the :2161 folds read back what the UUT computed.
// An empty specs means one default PeerSpec per rank, which is what almost every call site wants.
[[nodiscard]] ScopedBootstrapAllGather Tr_InstallGathers(
    TransportsRankComm& c, std::vector<PeerSpec> specs = {},
    std::function<void(int, Tr_AllGatherInfo&)> patch = nullptr) {
  if (specs.empty()) {
    specs.resize(c.nRanks());
  }
  InstallPeerInfoAllGather(c, std::move(specs));
  std::function<ncclResult_t(void*, void*, int)> peerFn = g_bootstrapAllGather;
  const int selfRank = c.rank();
  const int nranks = c.nRanks();
  ncclComm* comm = c.get();
  g_bootstrapAllGather = [peerFn, patch, selfRank, nranks, comm](void* bs, void* allData,
                                                                int size) -> ncclResult_t {
    if (size == static_cast<int>(sizeof(ncclPeerInfo))) return peerFn(bs, allData, size);
    if (size != static_cast<int>(sizeof(Tr_AllGatherInfo))) {
      ADD_FAILURE() << "AllGather3 payload is " << size << " bytes, the mirror is "
                    << sizeof(Tr_AllGatherInfo) << " -- init.cc:1487 changed shape";
      return ncclInvalidArgument;
    }
    auto* rows = static_cast<Tr_AllGatherInfo*>(allData);
    const Tr_AllGatherInfo self = rows[selfRank];
    if (self.p2pnChannelsPerPeer != comm->p2pnChannelsPerPeer || self.cpuArch != comm->cpuArch ||
        self.cpuVendor != comm->cpuVendor) {
      ADD_FAILURE() << "AllGather3 mirror does not line up with init.cc:1487; the fields are misread";
      return ncclInvalidArgument;
    }
    // Every graphInfo member is 4 bytes, so sizeof and the scalars above cannot see two of them transposed.
    if (g_trRingChannelsInstalled >= 0 &&
        self.graphInfo[NCCL_ALGO_RING].nChannels != g_trRingChannelsInstalled) {
      ADD_FAILURE() << "graphInfo[RING].nChannels is " << self.graphInfo[NCCL_ALGO_RING].nChannels
                    << ", the scene installed " << g_trRingChannelsInstalled;
      return ncclInvalidArgument;
    }
    for (int r = 0; r < nranks; r++) {
      if (r != selfRank) rows[r] = self;
      if (patch) patch(r, rows[r]);
    }
    return ncclSuccess;
  };
  return ScopedBootstrapAllGather{};
}

// Rung 3's terminator opened, one GPU node per rank, and a ring channel count below the :1883 clamp.
ncclTopoSystem* Tr_ReachAllGather3(TransportsRankComm& c, const char* gcn, int ringChannels = 4) {
  ncclTopoSystem* topo = c.installTopo();
  Tr_InstallGpuNodes(topo, c.nRanks(), gcn);
  g_trRingChannelsInstalled = ringChannels;
  InstallTopoComputeSuccess(ringChannels);
  g_ncclTopoComputeP2pChannelsPerPeerResult = ncclSuccess;
  return topo;
}

constexpr ncclResult_t kTrPostsetReached = ncclInvalidUsage;

}  // namespace

// --- The clique probe (init.cc:1786-1836) ---

TEST_F(InitMicrotest, InitTransportsRank_DeviceCountFails_ProbesNoPeerLinks) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;  // :1801 needs getBusId to answer, or every pair is -1
  const auto gathers = Tr_InstallGathers(c);
  ScopedHook devCount(g_hipGetDeviceCount, [](int*) { return hipErrorInvalidValue; });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, devCount.calls);
  EXPECT_EQ(0, g_ncclTopoGetLinkTypeCalls);  // localDevCount 0 fails :1817 for every pair
}

TEST_F(InitMicrotest, InitTransportsRank_PeerAccessDenied_ProbesNoLinkTypes) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoPostsetCalls);
  EXPECT_EQ(0, g_ncclTopoGetLinkTypeCalls);  // g_hipDeviceCanAccessPeer defaults to a hip error
}

// The positive anchor for the two above: every ordered pair i != j is probed exactly once.
TEST_F(InitMicrotest, InitTransportsRank_PeerAccessGranted_ProbesEveryOrderedPairOnce) {
  const int kNRanks = 4;
  TransportsRankComm c(kNRanks, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  const auto gathers = Tr_InstallGathers(c);
  ScopedHook canAccess(g_hipDeviceCanAccessPeer, [](int* p, int, int) {
    *p = 1;
    return hipSuccess;
  });
  int seenMaxInter = -1;
  ScopedHook linkType(g_ncclTopoGetLinkType, [&seenMaxInter](int, int, bool* isXGMI, int maxInter) {
    seenMaxInter = maxInter;
    *isXGMI = false;
    return ncclSuccess;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kNRanks * (kNRanks - 1), canAccess.calls);
  EXPECT_EQ(kNRanks * (kNRanks - 1), g_ncclTopoGetLinkTypeCalls);
  EXPECT_EQ(1, seenMaxInter) << "init.cc:1834 passes an explicit 1, not graph.h:90's default";
}

// --- fp8 widened ReduceScatter limits, agreed across ranks after AllGather3 ---

// Ranks that disagree end up with the same, safest values: the highest threshold and the smallest scratch.
TEST_F(InitMicrotest, InitTransportsRank_Fp8RsWidenLimitsAreAgreedAcrossRanks) {
  // Widening is off by default; every rank opts in at 16 except rank 1.
  g_rcclParamFp8RsWidenMinRanks = 16;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    if (r == 1) row.fp8RsWidenMinRanks = 32;
    if (r == 2) row.fp8RsWidenScratchMb = 16;
    if (r == 3) row.fp8RsWidenScratchMb = 512;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(32, c.get()->fp8RsWidenMinRanks);
  EXPECT_EQ(size_t(16) << 20, c.get()->fp8RsWidenScratchMax);
}

// The fp8 ReduceScatter's two-level path is decided once, from the node layout and the peers' processes: allowed with
// one rank per process, ruled out when any process holds two ranks (rcclFp8RsWidenTwoLevelAllowed itself is tested in
// wrap-test.cc).
TEST_F(InitMicrotest, InitTransportsRank_Fp8RsWidenTwoLevelNeedsOneRankPerProcess) {
  for (int sharedProc : {0, 1}) {
    SCOPED_TRACE(sharedProc);
    TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
    Tr_ReachAllGather3(c, "gfx900");
    g_hipDeviceGetPCIBusIdResult = hipSuccess;
    std::vector<PeerSpec> specs(4);
    if (sharedProc) specs[2].proc = 7, specs[3].proc = 7;  // ranks 2 and 3 in one other process
    const auto gathers = Tr_InstallGathers(c, specs);
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
    EXPECT_EQ(sharedProc == 0, c.get()->fp8RsWidenTwoLevel);
  }
}

// One rank leaving widening off turns it off everywhere; this rank's own opt-in does not win.
TEST_F(InitMicrotest, InitTransportsRank_Fp8RsWidenIsOffWhenAnyRankTurnsItOff) {
  g_rcclParamFp8RsWidenMinRanks = 16;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  const auto gathers =
      Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) { if (r == 2) row.fp8RsWidenMinRanks = 0; });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->fp8RsWidenMinRanks);
  EXPECT_EQ(size_t(64) << 20, c.get()->fp8RsWidenScratchMax);  // the default
}

// An opted-in rank allocates the fp8 ReduceScatter scratch at init, before AllGather3, so every rank learns in the
// exchange whether every rank has it; no call allocates it later. RCCL_FP8_RS_WIDEN_SCRATCH_MB=3 gives the scratch a
// size no other init allocation has, so the fakes can tell it apart.
namespace {
struct Fp8InitScratchFakes {
  static constexpr size_t kScratchBytes = size_t(3) << 20;
  std::vector<void*> scratch;  // scratch allocations, in order
  std::vector<void*> other;
  std::vector<void*> freed;
  bool failScratch = false;
  Fp8InitScratchFakes() { g_rcclParamFp8RsWidenScratchMb = 3; }
  ScopedHook<hipError_t(void**, size_t, unsigned)> alloc{
      g_hipExtMallocWithFlags, [this](void** ptr, size_t bytes, unsigned) {
        const bool isScratch = bytes == kScratchBytes;
        *ptr = isScratch && failScratch ? nullptr : std::malloc(bytes);
        if (*ptr != nullptr) (isScratch ? scratch : other).push_back(*ptr);
        return *ptr == nullptr ? hipErrorOutOfMemory : hipSuccess;
      }};
  ScopedHook<hipError_t(hipStreamCaptureMode*)> captureMode{g_hipThreadExchangeStreamCaptureMode,
                                                            [](hipStreamCaptureMode*) { return hipSuccess; }};
  ScopedHook<hipError_t(hipDeviceptr_t*, std::size_t*, hipDeviceptr_t)> memRange{
      g_hipMemGetAddressRange, [](hipDeviceptr_t* base, std::size_t* size, hipDeviceptr_t) {
        if (base) *base = reinterpret_cast<hipDeviceptr_t>(Dtor_kNotABaseAddress);
        if (size) *size = 0;
        return hipSuccess;
      }};
  ScopedHook<hipError_t(void*)> devFree{g_hipFree, [this](void* p) {
                                          freed.push_back(p);
                                          return hipSuccess;
                                        }};
  bool freedScratch(void* p) const { return std::find(freed.begin(), freed.end(), p) != freed.end(); }
  ~Fp8InitScratchFakes() {
    for (void* p : scratch) std::free(p);
    for (void* p : other) {
      if (std::find(freed.begin(), freed.end(), p) != freed.end()) std::free(p);
    }
  }
};
}  // namespace

TEST_F(InitMicrotest, InitTransportsRank_Fp8RsWidenOptInAllocatesTheScratchBeforeTheExchange) {
  g_rcclParamFp8RsWidenMinRanks = 2;
  Fp8InitScratchFakes fakes;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  size_t scratchAtExchange = SIZE_MAX;
  bool sentFailed = true;
  const auto gathers = Tr_InstallGathers(c, {}, [&](int r, Tr_AllGatherInfo& row) {
    if (r == 0) {
      scratchAtExchange = fakes.scratch.size();
      sentFailed = row.fp8RsWidenScratchFailed;
    }
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1u, scratchAtExchange);
  EXPECT_FALSE(sentFailed);
  ASSERT_EQ(1u, fakes.scratch.size());
  EXPECT_EQ(2, c.get()->fp8RsWidenMinRanks);
  EXPECT_EQ(fakes.scratch[0], c.get()->fp8RsWidenScratch);
  EXPECT_EQ(Fp8InitScratchFakes::kScratchBytes, c.get()->fp8RsWidenScratchBytes);
  EXPECT_EQ(Fp8InitScratchFakes::kScratchBytes, c.get()->fp8RsWidenScratchMax);
  EXPECT_FALSE(fakes.freedScratch(fakes.scratch[0]));
  // A call then finds the scratch in place: no new allocation.
  float* buf = nullptr;
  EXPECT_EQ(ncclSuccess, rcclFp8RsWidenScratch(c.get(), Fp8InitScratchFakes::kScratchBytes, &buf));
  EXPECT_EQ(fakes.scratch[0], static_cast<void*>(buf));
  EXPECT_EQ(1u, fakes.scratch.size());
  EXPECT_EQ(ncclSuccess, rcclFp8RsWidenReleaseScratch(c.get()));
}

// Below its own threshold a rank does not allocate (and the agreed result is off).
TEST_F(InitMicrotest, InitTransportsRank_Fp8RsWidenBelowTheThresholdAllocatesNothing) {
  g_rcclParamFp8RsWidenMinRanks = 8;
  Fp8InitScratchFakes fakes;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_TRUE(fakes.scratch.empty());
  EXPECT_EQ(nullptr, c.get()->fp8RsWidenScratch);
}

// A rank that cannot allocate reports it in the exchange, so every rank turns the path off together instead of one
// rank failing inside a call while its peers wait.
TEST_F(InitMicrotest, InitTransportsRank_Fp8RsWidenScratchAllocationFailureTurnsItOffEverywhere) {
  g_rcclParamFp8RsWidenMinRanks = 2;
  Fp8InitScratchFakes fakes;
  fakes.failScratch = true;
  int lastErrorReads = 0;
  ScopedHook lastError(g_hipGetLastError, [&] {
    lastErrorReads++;
    return hipSuccess;
  });
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  bool sentFailed = false;
  const auto gathers = Tr_InstallGathers(c, {}, [&](int r, Tr_AllGatherInfo& row) {
    if (r == 0) sentFailed = row.fp8RsWidenScratchFailed;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_TRUE(sentFailed);
  EXPECT_EQ(0, c.get()->fp8RsWidenMinRanks);
  EXPECT_EQ(nullptr, c.get()->fp8RsWidenScratch);
  EXPECT_GE(lastErrorReads, 1);  // the failed allocation's error is cleared
}

// Another rank's failure turns it off here too, and the scratch this rank allocated is released.
TEST_F(InitMicrotest, InitTransportsRank_Fp8RsWidenPeerAllocationFailureReleasesTheScratch) {
  g_rcclParamFp8RsWidenMinRanks = 2;
  Fp8InitScratchFakes fakes;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  const auto gathers =
      Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) { if (r == 3) row.fp8RsWidenScratchFailed = true; });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->fp8RsWidenMinRanks);
  ASSERT_EQ(1u, fakes.scratch.size());
  EXPECT_TRUE(fakes.freedScratch(fakes.scratch[0]));
  EXPECT_EQ(nullptr, c.get()->fp8RsWidenScratch);
}

// Opted in here but turned off by another rank's setting: the scratch allocated before the exchange is released.
TEST_F(InitMicrotest, InitTransportsRank_Fp8RsWidenOffAfterTheExchangeReleasesTheScratch) {
  g_rcclParamFp8RsWidenMinRanks = 2;
  Fp8InitScratchFakes fakes;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  const auto gathers =
      Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) { if (r == 2) row.fp8RsWidenMinRanks = 0; });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->fp8RsWidenMinRanks);
  ASSERT_EQ(1u, fakes.scratch.size());
  EXPECT_TRUE(fakes.freedScratch(fakes.scratch[0]));
  EXPECT_EQ(nullptr, c.get()->fp8RsWidenScratch);
  EXPECT_EQ(0u, c.get()->fp8RsWidenScratchBytes);
}

// Only this rank's busId disagrees, and i == j skips it, so :1823 breaks on the second row rather than the first.
TEST_F(InitMicrotest, InitTransportsRank_SelfBusIdNotLocallyVisible_StopsAfterTheFirstRow) {
  const int kNRanks = 4;
  TransportsRankComm c(kNRanks, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;  // getBusId now answers 0 for every device
  c.get()->busId = 0x1234;                    // ... but fillInfo reports this one for rank 0
  const auto gathers = Tr_InstallGathers(c);
  ScopedHook canAccess(g_hipDeviceCanAccessPeer, [](int* p, int, int) {
    *p = 1;
    return hipSuccess;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kNRanks - 1, canAccess.calls);
  EXPECT_EQ(kNRanks - 1, g_ncclTopoGetLinkTypeCalls);
}

// allXgmi never lands on comm; :1871-1873 is its one consumer, needing gfx906 AND a local topology AND all-XGMI links.
TEST_F(InitMicrotest, InitTransportsRank_Gfx906AllXgmi_RaisesChannelCountToFour) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx906");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  const auto gathers = Tr_InstallGathers(c);
  ScopedHook canAccess(g_hipDeviceCanAccessPeer, [](int* p, int, int) {
    *p = 1;
    return hipSuccess;
  });
  ScopedHook linkType(g_ncclTopoGetLinkType, [](int, int, bool* isXGMI, int) {
    *isXGMI = true;
    return ncclSuccess;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(4, g_ncclTopoPostsetNc);
}

// A link-type probe failure must leave through exit:, not return past it. At that point localBusIds is
// the only buffer exit: has to release (allGather3Data and everything after it are still NULL).
TEST_F(InitMicrotest, InitTransportsRank_LinkTypeFails_PropagatesAndFreesLocalBusIds) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx906");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  const auto gathers = Tr_InstallGathers(c);
  ScopedHook canAccess(g_hipDeviceCanAccessPeer, [](int* p, int, int) {
    *p = 1;
    return hipSuccess;
  });
  bool probeFailed = false;
  std::vector<void*> freedAfterFailure;
  ScopedHook microFree(g_microFree, [&](void* p) {
    if (probeFailed && p != nullptr) freedAfterFailure.push_back(p);
    ::free(p);
  });
  ScopedHook linkType(g_ncclTopoGetLinkType, [&probeFailed](int, int, bool*, int) {
    probeFailed = true;
    return ncclSystemError;
  });

  EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, linkType.calls);
  EXPECT_EQ(0, g_ncclTopoPostsetCalls);
  EXPECT_EQ(1u, freedAfterFailure.size()) << "exit: must free localBusIds";
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx906OneNonXgmiLink_KeepsTwoChannels) {
  const int kNonXgmiProbe = 3;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx906");
  g_hipDeviceGetPCIBusIdResult = hipSuccess;
  const auto gathers = Tr_InstallGathers(c);
  int probe = 0;
  ScopedHook canAccess(g_hipDeviceCanAccessPeer, [](int* p, int, int) {
    *p = 1;
    return hipSuccess;
  });
  ScopedHook linkType(g_ncclTopoGetLinkType, [&probe](int, int, bool* isXGMI, int) {
    *isXGMI = probe++ != kNonXgmiProbe;  // one non-XGMI pair mid-run, so the &= has to accumulate
    return ncclSuccess;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclTopoPostsetNc);
}

// --- ncclTopoRankToIndex (:1869) picks the GPU node by rank, not by position ---

TEST_F(InitMicrotest, InitTransportsRank_RankHasNoGpuNode_ReturnsInternalErrorBeforeAllGather3) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.installTopo();  // nodes[GPU].count stays 0, so no node carries rank 0
  InstallTopoComputeSuccess(/*nChannels=*/4);
  g_ncclTopoComputeP2pChannelsPerPeerResult = ncclSuccess;
  const auto gathers = Tr_InstallGathers(c);
  const std::string log = RcclUnitTesting::CaptureLog(
      [&] { EXPECT_EQ(ncclInternalError, initTransportsRank(c.get(), nullptr, c.timers())); });
  EXPECT_TRUE(LogHas(log, "ncclTopoRankToIndex could not find rank 0")) << "actual log:\n" << log;
  EXPECT_EQ(0, g_ncclTopoPostsetCalls);
}

// A node position that differs from the rank, with another arch at position 0, kills both "nodes[0]" and "nodes[rank]".
TEST_F(InitMicrotest, InitTransportsRank_GpuNodesOutOfRankOrder_ReadsArchFromThisRanksNode) {
  const int kSelfRank = 1;
  const int kSelfNodeIndex = 0;
  TransportsRankComm c(/*nRanks=*/2, kSelfRank);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx942");
  topo->nodes[GPU].nodes[kSelfNodeIndex].gpu.rank = kSelfRank;
  topo->nodes[GPU].nodes[1].gpu.rank = 0;
  std::snprintf(topo->nodes[GPU].nodes[kSelfNodeIndex].gpu.gcn,
                sizeof(topo->nodes[GPU].nodes[kSelfNodeIndex].gpu.gcn), "gfx1250");
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(MAXCHANNELS, g_ncclTopoPostsetNc);  // the gfx1250 rule at :1937, not gfx942's 16
}

// --- The per-arch channel-count ladder (:1870-1939), read through ncclTopoPostset's nc ---

TEST_F(InitMicrotest, InitTransportsRank_UnknownArch_LeavesChannelCountAtTwo) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclTopoPostsetNc);
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx908_ScalesChannelCountByRingChannels) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx908", /*ringChannels=*/1);
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(4, g_ncclTopoPostsetNc);  // max(4/1, 2)
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx908ManyRingChannels_FloorsChannelCountAtTwo) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx908", /*ringChannels=*/4);
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclTopoPostsetNc);  // max(4/4, 2), i.e. the floor rather than the quotient
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx90aFullTopology_RaisesChannelCountToFour) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx90a", /*ringChannels=*/4);
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(4, g_ncclTopoPostsetNc);
}

// :1878 needs the topology fully local and :1881 does not, so without this pair the two gfx90a rules look the same.
TEST_F(InitMicrotest, InitTransportsRank_Gfx90aPartialTopology_KeepsTwoChannels) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx90a", /*ringChannels=*/4);
  topo->nodes[GPU].count = 5;  // init.cc:1651 pins topo->nRanks to nRanks, so vary the node count
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclTopoPostsetNc);  // max(2, 4/4)
}

TEST_F(InitMicrotest, InitTransportsRank_RingChannelsAboveHalfTheMaximum_CollapsesToOneChannel) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx90a", /*ringChannels=*/MAXCHANNELS / 2 + 1);  // :1878 would leave 4
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoPostsetNc);
}

TEST_F(InitMicrotest, InitTransportsRank_RingChannelsAtHalfTheMaximum_KeepsTheArchChannelCount) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx90a", /*ringChannels=*/MAXCHANNELS / 2);
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(4, g_ncclTopoPostsetNc);  // the boundary the strict > at :1883 exists for
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx1250_TakesTheFullChannelPool) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx1250");
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(MAXCHANNELS, g_ncclTopoPostsetNc);
  EXPECT_TRUE(c.get()->topo->ll128Enabled);  // :1944 default-enables LL128 on this arch
}

// Host-only coverage for the gfx1250 SendRecv helpers used by init.cc and enqueue.cc.
// These catch ENABLE=1 0-to-cap protocol, missing-staging fallback, and ALLOC formula
// without a GPU. ncclParamP2pLL128Enable() is the enqueue-owned symbol whose missing
// fake broke MicroInit linking (initTransportsRank).
TEST_F(InitMicrotest, Gfx1250SendRecvHelpers_EnableProtocolAllocAndParamDefault) {
  constexpr ssize_t hi4 = 1 << 20;
  EXPECT_EQ(NCCL_PROTO_LL128, rcclGfx1250SendRecvEnableProtocol(2048, hi4, true));
  EXPECT_EQ(NCCL_PROTO_LL128, rcclGfx1250SendRecvEnableProtocol(8192, hi4, true));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGfx1250SendRecvEnableProtocol(hi4 + 1, hi4, true));
  EXPECT_EQ(NCCL_PROTO_SIMPLE, rcclGfx1250SendRecvEnableProtocol(8192, hi4, false));
  EXPECT_FALSE(rcclP2pLlFamilyMix(NCCL_PROTO_LL128, NCCL_PROTO_LL128));
  EXPECT_TRUE(rcclP2pLlFamilyMix(NCCL_PROTO_LL, NCCL_PROTO_LL128));
  EXPECT_EQ(0, rcclAllocP2pNetLLBuffers(1250, 1, 4, -1, 0));
  EXPECT_EQ(0, rcclAllocP2pNetLLBuffers(1250, 1, 8, -1, 0));
  EXPECT_EQ(0, rcclAllocP2pNetLLBuffers(1250, 1, 16, -1, 0));
  EXPECT_EQ(0, rcclAllocP2pNetLLBuffers(1250, 1, 8, 0, 0));
  EXPECT_EQ(1, rcclAllocP2pNetLLBuffers(1250, 1, 2, 1, 0));
  EXPECT_EQ(1, rcclAllocP2pNetLLBuffers(1250, 1, 4, 0, 1));
  EXPECT_EQ(0, rcclAllocP2pNetLLBuffers(950, 1, 8, -1, 0));
  EXPECT_EQ(-1, ncclParamP2pLL128Enable());
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx1250FourRanksAuto_DoesNotAllocP2pNetLlBuffers) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  c.get()->cudaArch = 1250;
  Tr_ReachAllGather3(c, "gfx1250");
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->allocP2pNetLLBuffers);
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx1250EightRanksAuto_DoesNotAllocP2pNetLlBuffers) {
  TransportsRankComm c(/*nRanks=*/8, /*rank=*/0);
  c.get()->cudaArch = 1250;
  Tr_ReachAllGather3(c, "gfx1250");
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->allocP2pNetLLBuffers);
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx1250EnableOff_DoesNotAllocEvenAtEightRanks) {
  TransportsRankComm c(/*nRanks=*/8, /*rank=*/0);
  c.get()->cudaArch = 1250;
  Tr_ReachAllGather3(c, "gfx1250");
  SetParams({{"P2P_LL128_ENABLE", 0}});
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->allocP2pNetLLBuffers);
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx1250EnableOn_AllocatesAtAnyRankCount) {
  TransportsRankComm c(/*nRanks=*/2, /*rank=*/0);
  c.get()->cudaArch = 1250;
  Tr_ReachAllGather3(c, "gfx1250");
  SetParams({{"P2P_LL128_ENABLE", 1}});
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, c.get()->allocP2pNetLLBuffers);
}

TEST_F(InitMicrotest, InitTransportsRank_NonGfx1250_LeavesLl128Disabled) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx942");
  const auto gathers = Tr_InstallGathers(c);
  g_hipDeviceGetAttributeResult = hipSuccess;
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoPostsetCalls);
  EXPECT_FALSE(c.get()->topo->ll128Enabled);  // positive anchor for the gfx1250 case above
}

TEST_F(InitMicrotest, InitTransportsRank_Ll128ForceEnabled_TurnsLl128OnForAnyArch) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  SetParams({{"RCCL_LL128_FORCE_ENABLE", 1}});
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_TRUE(c.get()->topo->ll128Enabled);
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx950TwoRanksOneNode_UsesSixteenChannels) {
  TransportsRankComm c(/*nRanks=*/2, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx950");
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(16, g_ncclTopoPostsetNc);
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx950FourRanksOneNode_UsesEightChannels) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx950");
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(8, g_ncclTopoPostsetNc);
}

// Two ranks, but on different hosts: nNodes is 2, so neither single-node arm applies.
TEST_F(InitMicrotest, InitTransportsRank_Gfx950TwoRanksTwoNodes_FallsBackToFourChannels) {
  TransportsRankComm c(/*nRanks=*/2, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx950");
  std::vector<PeerSpec> specs(2);
  specs[1].node = 1;
  const auto gathers = Tr_InstallGathers(c, specs);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(4, g_ncclTopoPostsetNc);
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx942TwoRanks_UsesSixteenChannels) {
  TransportsRankComm c(/*nRanks=*/2, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx942");
  const auto gathers = Tr_InstallGathers(c);
  g_hipDeviceGetAttributeResult = hipSuccess;  // :1906 is a CUDACHECK, so it must not error out
  g_hipDirectManagedMemAccess = 0;
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(16, g_ncclTopoPostsetNc);
  EXPECT_TRUE(c.get()->rcclUseOneSlice);  // :1901, single node
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx942FourRanks_UsesFourChannels) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx942");
  const auto gathers = Tr_InstallGathers(c);
  g_hipDeviceGetAttributeResult = hipSuccess;
  g_hipDirectManagedMemAccess = 0;
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(4, g_ncclTopoPostsetNc);
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx942ThreeRanks_LeavesTheChannelCountAtTwo) {
  TransportsRankComm c(/*nRanks=*/3, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx942");
  const auto gathers = Tr_InstallGathers(c);
  g_hipDeviceGetAttributeResult = hipSuccess;
  g_hipDirectManagedMemAccess = 0;
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclTopoPostsetNc);  // neither the ==2 nor the ==4 arm at :1912-1917
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx942DeviceAttributeFails_PropagatesTheCudaError) {
  TransportsRankComm c(/*nRanks=*/2, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx942");
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(ncclUnhandledCudaError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, g_ncclTopoPostsetCalls);
}

// Managed host access plus more than one node is the MI300A arm; it has to beat the nranks==2 rule.
TEST_F(InitMicrotest, InitTransportsRank_Gfx942ManagedMultiNode_UsesSixChannels) {
  TransportsRankComm c(/*nRanks=*/2, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx942");
  std::vector<PeerSpec> specs(2);
  specs[1].node = 1;
  const auto gathers = Tr_InstallGathers(c, specs);
  g_hipDeviceGetAttributeResult = hipSuccess;
  g_hipDirectManagedMemAccess = 1;
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(6, g_ncclTopoPostsetNc);
  EXPECT_FALSE(c.get()->rcclUseOneSlice);  // :1901 is single-node only
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx942ManagedSingleNode_TakesTheRankCountArm) {
  TransportsRankComm c(/*nRanks=*/2, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx942");
  const auto gathers = Tr_InstallGathers(c);
  g_hipDeviceGetAttributeResult = hipSuccess;
  g_hipDirectManagedMemAccess = 1;
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(16, g_ncclTopoPostsetNc);  // managed alone is not enough; :1907 needs nNodes > 1 too
}

TEST_F(InitMicrotest, InitTransportsRank_Gfx942UnmanagedMultiNode_TakesTheRankCountArm) {
  TransportsRankComm c(/*nRanks=*/2, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx942");
  std::vector<PeerSpec> specs(2);
  specs[1].node = 1;
  const auto gathers = Tr_InstallGathers(c, specs);
  g_hipDeviceGetAttributeResult = hipSuccess;
  g_hipDirectManagedMemAccess = 0;
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(16, g_ncclTopoPostsetNc);  // multi-node alone is not enough either
}

// --- Same-node P2P over network (:1855-1860) ---

TEST_F(InitMicrotest, InitTransportsRank_RomeGdrTopology_EnablesP2pOverNetwork) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900");
  topo->type = RCCL_TOPO_4P2H_ROME | RCCL_TOPO_GDR_ALL;
  SetParams({{"RCCL_P2P_NET_DISABLE", 0}});  // the compiled-in default is 1, i.e. force-disabled
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, c.get()->p2pNet);
}

TEST_F(InitMicrotest, InitTransportsRank_RomeGdrTopologyForcedIntra_LeavesP2pOverNetworkOff) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900");
  topo->type = RCCL_TOPO_4P2H_ROME | RCCL_TOPO_GDR_ALL | RCCL_TOPO_FORCE_INTRA;
  SetParams({{"RCCL_P2P_NET_DISABLE", 0}});
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->p2pNet);
}

TEST_F(InitMicrotest, InitTransportsRank_RomeGdrTopologyP2pNetDisabled_LeavesP2pOverNetworkOff) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900");
  topo->type = RCCL_TOPO_4P2H_ROME | RCCL_TOPO_GDR_ALL;
  SetParams({{"RCCL_P2P_NET_DISABLE", 1}});
  const auto gathers = Tr_InstallGathers(c);
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_EQ(0, c.get()->p2pNet);
  EXPECT_TRUE(LogHas(log, "RCCL force disabled same node P2P over network")) << "actual log:\n" << log;
}

// Only one of the two topology bits set: neither the enable nor the force-disable branch runs.
TEST_F(InitMicrotest, InitTransportsRank_RomeTopologyWithoutGdr_SkipsTheP2pOverNetworkBlock) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900");
  topo->type = RCCL_TOPO_4P2H_ROME;
  const auto gathers = Tr_InstallGathers(c);
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_EQ(0, c.get()->p2pNet);
  EXPECT_FALSE(LogHas(log, "same node P2P over network")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "Net devices")) << "the run never reached :1958\n" << log;
}

// --- Net and CollNet device discovery (init.cc:1948-1957) ---

namespace {
ncclResult_t Tr_NetDevices(int* ndev) {
  *ndev = g_trNetDeviceCount;
  return ncclSuccess;
}
ncclResult_t Tr_CollNetDevices(int* ndev) {
  *ndev = g_trCollNetDeviceCount;
  return ncclSuccess;
}
}  // namespace

TEST_F(InitMicrotest, InitTransportsRank_NetPluginPresent_ReportsItsDeviceCount) {
  const int kNetDevices = 7;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  c.get()->ncclNet->devices = Tr_NetDevices;
  g_trNetDeviceCount = kNetDevices;
  int rowNetCount = -1;
  int rowCollNetCount = -1;
  const auto gathers = Tr_InstallGathers(c, {}, [&](int r, Tr_AllGatherInfo& row) {
    if (r == 0) {
      rowNetCount = row.localNetDeviceCount;
      rowCollNetCount = row.localCollNetCount;
    }
  });
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_TRUE(LogHas(log, "Rank 0: 7 Net devices")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "Rank 0: 0 CollNet devices")) << "actual log:\n" << log;
  EXPECT_EQ(kNetDevices, rowNetCount);  // init.cc:1979 marshals it, not just the INFO
  EXPECT_EQ(0, rowCollNetCount);        // init.cc:1981
}

// The bandwidth lookup takes the GPU index from a second ncclTopoRankToIndex, not the rank.
TEST_F(InitMicrotest, InitTransportsRank_NetPluginPresent_ReportsBandwidthForThisRanksGpuNode) {
  const int kSelfRank = 1;
  const int kSelfNodeIndex = 0;
  const int kNetBw = 42;
  TransportsRankComm c(/*nRanks=*/2, kSelfRank);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900");
  topo->nodes[GPU].nodes[kSelfNodeIndex].gpu.rank = kSelfRank;
  topo->nodes[GPU].nodes[1].gpu.rank = 0;
  c.get()->ncclNet->devices = Tr_NetDevices;
  g_trNetDeviceCount = 1;
  int seenGpu = -1;
  ScopedHook byBw(g_ncclTopoGetLocalNetCountByBw,
                  [&seenGpu](ncclTopoSystem*, int gpu, int* count, float* bw) {
                    seenGpu = gpu;
                    *count = kNetBw;
                    *bw = 0.0f;
                    return ncclSuccess;
                  });
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, byBw.calls);
  EXPECT_EQ(kSelfNodeIndex, seenGpu);
  EXPECT_EQ(kNetBw, c.get()->minNetCount);  // :2040 folds localNetDeviceBw into minNetCount
}

TEST_F(InitMicrotest, InitTransportsRank_NoNetPlugin_SkipsTheDeviceProbe) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  ScopedHook byBw(g_ncclTopoGetLocalNetCountByBw, [](ncclTopoSystem*, int, int* count, float* bw) {
    *count = 0;
    *bw = 0.0f;
    return ncclSuccess;
  });
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoPostsetCalls);
  EXPECT_EQ(0, byBw.calls);  // comm->ncclNet->devices is null, so :1949-1953 never runs
}

TEST_F(InitMicrotest, InitTransportsRank_CollNetPlugin_ReportsItsDeviceCount) {
  const int kCollNetDevices = 3;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  ncclCollNet_t collNet{};
  collNet.devices = Tr_CollNetDevices;
  c.get()->ncclCollNet = &collNet;
  g_trCollNetDeviceCount = kCollNetDevices;
  int rowCollNetCount = -1;
  const auto gathers = Tr_InstallGathers(c, {}, [&](int r, Tr_AllGatherInfo& row) {
    if (r == 0) rowCollNetCount = row.localCollNetCount;
  });
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_TRUE(LogHas(log, "Rank 0: 3 CollNet devices")) << "actual log:\n" << log;
  EXPECT_EQ(kCollNetDevices, rowCollNetCount);  // init.cc:1981 marshals it, not just the INFO
}

// --- The single-rank channel override (:1991-1992) ---

// :2168 folds the override straight back, so ncclTopoPreset is the only place it stays observable.
TEST_F(InitMicrotest, InitTransportsRank_SingleRank_PresetsEightChannels) {
  const int kSingleRankChannels = 8;
  TransportsRankComm c(/*nRanks=*/1, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900", /*ringChannels=*/3);
  int ringAtPreset = -1;
  int treeAtPreset = -1;
  ncclComm* comm = c.get();
  ScopedHook preset(g_ncclTopoPreset, [&](ncclComm*, ncclTopoRanks*) {
    ringAtPreset = comm->graphs[NCCL_ALGO_RING].nChannels;
    treeAtPreset = comm->graphs[NCCL_ALGO_TREE].nChannels;
    return ncclSuccess;
  });
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kSingleRankChannels, ringAtPreset);
  EXPECT_EQ(kSingleRankChannels, treeAtPreset);
}

TEST_F(InitMicrotest, InitTransportsRank_TwoRanks_PresetsTheComputedChannelCount) {
  const int kComputedChannels = 3;
  TransportsRankComm c(/*nRanks=*/2, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900", kComputedChannels);
  int ringAtPreset = -1;
  ncclComm* comm = c.get();
  ScopedHook preset(g_ncclTopoPreset, [&](ncclComm*, ncclTopoRanks*) {
    ringAtPreset = comm->graphs[NCCL_ALGO_RING].nChannels;
    return ncclSuccess;
  });
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kComputedChannels, ringAtPreset);  // positive anchor for the single-rank override
}

// --- AllGather3 marshalling and the cross-rank folds (:1961-2040, :2161-2179) ---

TEST_F(InitMicrotest, InitTransportsRank_RomeConsensusCheck_SeesThisRanksTopologyModelIndex) {
  const int kRomeModelIdx = 9;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900");
  topo->romeTopoModelIdx = kRomeModelIdx;
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_rcclCheckRomeTopoModelIdxConsensusCalls);
  EXPECT_EQ(4, g_rcclRomeConsensusNranks);
  EXPECT_EQ(kRomeModelIdx, g_rcclRomeConsensusIdx0);
  EXPECT_FALSE(g_rcclRomeConsensusHost0.empty());  // :1975 marshalled a hostname, not a zeroed buffer
}

TEST_F(InitMicrotest, InitTransportsRank_NonUniformRanksPerHost_SkipsTheRomeConsensusCheck) {
  TransportsRankComm c(/*nRanks=*/3, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  std::vector<PeerSpec> specs(3);
  specs[2].node = 1;  // two ranks on one host, one on another
  const auto gathers = Tr_InstallGathers(c, specs);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoPostsetCalls);
  EXPECT_EQ(0, g_rcclCheckRomeTopoModelIdxConsensusCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_RomeConsensusFails_PropagatesThatCode) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  g_rcclCheckRomeTopoModelIdxConsensusResult = ncclInvalidArgument;
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(ncclInvalidArgument, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, g_ncclTopoPostsetCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_HierSizingMismatch_FailsOnlyWhereHierKernelsCanRun) {
  using Patch = std::function<void(Tr_AllGatherInfo&)>;
  // The mismatch and kTrPostsetReached share a code, so the Postset call count tells them apart.
  // Every comm is partitioned, so where the hierarchical kernels can't run (MI300X, MI355X) the check is skipped.
  auto reachesPostset = [](bool hierAvailable, const Patch& patch) {
    TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
    Tr_ReachAllGather3(c, "gfx900");
    c.get()->config.minCTAs = 3;
    c.get()->config.maxCTAs = 5;
    ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deft) {
      return std::string(env) == "SYM_CTAS" ? 7 : deft;
    });
    ScopedHook available(g_symkHierAvailable, [=](ncclComm*) { return hierAvailable; });
    std::vector<PeerSpec> specs(4);
    for (auto& s : specs) s.mloPart = 1;
    const auto gathers = Tr_InstallGathers(c, specs, [&](int r, Tr_AllGatherInfo& row) {
      if (r == 0) {
        EXPECT_EQ(row.minCTAs, 3);
        EXPECT_EQ(row.maxCTAs, 5);
        EXPECT_EQ(row.symCtas, 7);
        EXPECT_EQ(row.symHierCtas, 0);
        EXPECT_EQ(row.symHierChunkBytes, 0);
        EXPECT_EQ(row.symHierPipeline, -1);
      }
      if (r == 2 && patch) patch(row);
    });
    const int before = g_ncclTopoPostsetCalls;
    EXPECT_EQ(ncclInvalidUsage, initTransportsRank(c.get(), nullptr, c.timers()));
    return g_ncclTopoPostsetCalls > before;
  };
  const Patch patches[] = {
      [](Tr_AllGatherInfo& row) { row.minCTAs += 1; },
      [](Tr_AllGatherInfo& row) { row.maxCTAs -= 1; },
      [](Tr_AllGatherInfo& row) { row.symCtas += 1; },
      [](Tr_AllGatherInfo& row) { row.symHierCtas += 1; },
      [](Tr_AllGatherInfo& row) { row.symHierChunkBytes += 4096; },
      [](Tr_AllGatherInfo& row) { row.symHierPipeline = 1; },
  };
  EXPECT_TRUE(reachesPostset(/*hierAvailable=*/true, nullptr)) << "matching values";
  for (size_t i = 0; i < std::size(patches); i++) {
    EXPECT_TRUE(reachesPostset(/*hierAvailable=*/false, patches[i])) << "hier unavailable, field " << i;
    EXPECT_FALSE(reachesPostset(/*hierAvailable=*/true, patches[i])) << "field " << i;
  }
}

// RCCL_CE_REDUCE_PER_CHUNK{,_SLOTS} size the CE staging and signal windows only
// when CE ReduceScatter can stage on this comm: enabled and comm->nNodes == 1, as
// ncclCeInit decides. There a peer that disagrees must fail init; elsewhere a stray
// per-rank env difference must not. comm->nNodes counts ring roots, not hosts, so
// an MNNVL comm spread over two hosts still stages and must still be checked.
TEST_F(InitMicrotest, InitTransportsRank_CeReducePerChunkMismatch_FailsOnlyWhereCeReduceScatterStages) {
  using Patch = std::function<void(Tr_AllGatherInfo&)>;
  struct Scene {
    int64_t ceReduceScatter;
    bool twoHosts;
    bool twoCommNodes;
    int expectPerChunk;
    int expectSlots;
  };
  const int64_t savedCeRs = g_rcclParamCeReduceScatter;
  // The mismatch and kTrPostsetReached share a code, so the Postset call count tells them apart.
  auto reachesPostset = [](const Scene& s, const Patch& patch) {
    TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
    Tr_ReachAllGather3(c, "gfx900");
    g_rcclParamCeReduceScatter = s.ceReduceScatter;
    ScopedHook loadParam(g_loadParam, [](const char* env, int64_t deft) -> int64_t {
      const std::string name(env);
      if (name == "RCCL_CE_REDUCE_PER_CHUNK") return 1;
      if (name == "RCCL_CE_REDUCE_PER_CHUNK_SLOTS") return 4;
      return deft;
    });
    std::vector<PeerSpec> specs(4);
    if (s.twoHosts) specs[2].node = specs[3].node = 1;
    const auto gathers = Tr_InstallGathers(c, specs, [&](int r, Tr_AllGatherInfo& row) {
      row.topoRanks.ringRecv[0] = (s.twoCommNodes && r >= 2) ? 102 : 100;
      if (r == 0) {
        EXPECT_EQ(row.ceReducePerChunk, s.expectPerChunk);
        EXPECT_EQ(row.ceReduceNumStagingSlots, s.expectSlots);
      }
      if (r == 2 && patch) patch(row);
    });
    const int before = g_ncclTopoPostsetCalls;
    EXPECT_EQ(ncclInvalidUsage, initTransportsRank(c.get(), nullptr, c.timers()));
    return g_ncclTopoPostsetCalls > before;
  };
  // A peer that left the per-chunk env unset reports the default layout.
  const Patch defaultPeer = [](Tr_AllGatherInfo& row) {
    row.ceReducePerChunk = 0;
    row.ceReduceNumStagingSlots = NCCL_CE_NUM_SLOTS;
  };
  const Scene staging{/*ceReduceScatter=*/1, /*twoHosts=*/false, /*twoCommNodes=*/false,
                      /*expectPerChunk=*/1, /*expectSlots=*/4};
  const Scene ceRsOff{/*ceReduceScatter=*/0, /*twoHosts=*/false, /*twoCommNodes=*/false,
                      /*expectPerChunk=*/0, /*expectSlots=*/NCCL_CE_NUM_SLOTS};
  const Scene multiNode{/*ceReduceScatter=*/1, /*twoHosts=*/true, /*twoCommNodes=*/true,
                        /*expectPerChunk=*/1, /*expectSlots=*/4};
  const Scene mnnvl{/*ceReduceScatter=*/1, /*twoHosts=*/true, /*twoCommNodes=*/false,
                    /*expectPerChunk=*/1, /*expectSlots=*/4};

  EXPECT_TRUE(reachesPostset(staging, nullptr)) << "matching values";
  EXPECT_FALSE(reachesPostset(staging, defaultPeer)) << "peer on the default layout";
  EXPECT_FALSE(reachesPostset(staging, [](Tr_AllGatherInfo& row) { row.ceReduceNumStagingSlots = 8; }))
      << "peer with a different slot count";
  EXPECT_FALSE(reachesPostset(staging, [](Tr_AllGatherInfo& row) { row.ceReducePerChunk = 0; }))
      << "peer with per-chunk off and the same slot count";
  EXPECT_TRUE(reachesPostset(ceRsOff, defaultPeer)) << "CE ReduceScatter off";
  EXPECT_TRUE(reachesPostset(multiNode, defaultPeer)) << "multi-node comm";
  EXPECT_TRUE(reachesPostset(mnnvl, nullptr)) << "MNNVL comm, matching values";
  EXPECT_FALSE(reachesPostset(mnnvl, defaultPeer)) << "MNNVL comm across two hosts";
  g_rcclParamCeReduceScatter = savedCeRs;
}

TEST_F(InitMicrotest, InitTransportsRank_TopoPresetFails_PropagatesBeforeTheSecondAllGather) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  ScopedHook preset(g_ncclTopoPreset,
                    [](ncclComm*, ncclTopoRanks*) { return ncclInvalidArgument; });
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(ncclInvalidArgument, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, preset.calls);
  EXPECT_EQ(0, g_rcclCheckRomeTopoModelIdxConsensusCalls);
}

// The graphInfo fold is a min(), so a peer reporting fewer channels wins and one reporting more must not.
TEST_F(InitMicrotest, InitTransportsRank_PeerReportsFewerChannels_FoldsDownToThatCount) {
  const int kLocalChannels = 6;
  const int kPeerChannels = 2;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900", kLocalChannels);
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    if (r == 2) {
      row.graphInfo[NCCL_ALGO_RING].nChannels = kPeerChannels;
      row.graphInfo[NCCL_ALGO_TREE].nChannels = kPeerChannels;
    }
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kPeerChannels, c.get()->graphs[NCCL_ALGO_RING].nChannels);
  EXPECT_EQ(kPeerChannels, c.get()->nChannels);
}

TEST_F(InitMicrotest, InitTransportsRank_PeerReportsMoreChannels_KeepsTheLocalCount) {
  const int kLocalChannels = 4;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900", kLocalChannels);
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    if (r == 2) row.graphInfo[NCCL_ALGO_RING].nChannels = kLocalChannels + 3;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kLocalChannels, c.get()->graphs[NCCL_ALGO_RING].nChannels);
}

TEST_F(InitMicrotest, InitTransportsRank_PeerReportsHigherTypeIntra_FoldsUpToThatType) {
  const int kPeerTypeIntra = 5;
  const int kPeerCrossNic = 1;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    if (r == 3) {
      row.graphInfo[NCCL_ALGO_RING].typeIntra = kPeerTypeIntra;
      row.graphInfo[NCCL_ALGO_RING].crossNic = kPeerCrossNic;
    }
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kPeerTypeIntra, c.get()->graphs[NCCL_ALGO_RING].typeIntra);  // max, unlike nChannels
  EXPECT_EQ(kPeerCrossNic, c.get()->graphs[NCCL_ALGO_RING].crossNic);
}

TEST_F(InitMicrotest, InitTransportsRank_PeerReportsLowerMinNetBw_FoldsDownToIt) {
  constexpr float kLocalBw = 50.0f;
  constexpr float kPeerBw = 12.5f;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  ScopedHook minBw(g_ncclTopoGetMinNetBw, [](ncclTopoSystem*, int, float* bw) {
    *bw = kLocalBw;
    return ncclSuccess;
  });
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    if (r == 1) row.minNetBw = kPeerBw;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, minBw.calls);
  EXPECT_FLOAT_EQ(kPeerBw, c.get()->minNetBw);
}

TEST_F(InitMicrotest, InitTransportsRank_AllRanksBlockingAgreesAcrossLocalAndPeerModes) {
  for (int rankCount : {1, 2, 4}) {
    const int modeCount = 1 << rankCount;
    for (int blockingMask = 0; blockingMask < modeCount; ++blockingMask) {
      for (int selfRank = 0; selfRank < rankCount; ++selfRank) {
        SCOPED_TRACE(testing::Message() << "ranks=" << rankCount << " blockingMask=" << blockingMask
                                       << " selfRank=" << selfRank);
        TransportsRankComm comm(rankCount, selfRank);
        comm.get()->config.blocking = (blockingMask >> selfRank) & 1;
        comm.get()->allRanksBlocking = blockingMask != modeCount - 1;
        Tr_ReachAllGather3(comm, "gfx900");
        const auto gathers = Tr_InstallGathers(comm, {}, [&](int peer, Tr_AllGatherInfo& row) {
          if (peer == selfRank) EXPECT_EQ(row.blocking, comm.get()->config.blocking != 0);
          row.blocking = ((blockingMask >> peer) & 1) != 0;
        });
        EXPECT_EQ(kTrPostsetReached, initTransportsRank(comm.get(), nullptr, comm.timers()));
        EXPECT_EQ(comm.get()->allRanksBlocking, blockingMask == modeCount - 1);
      }
    }
  }
}

TEST_F(InitMicrotest, InitTransportsRank_AnyPeerNotAllNvlink_ClearsIsAllNvlink) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  ScopedHook allNvlink(g_ncclTopoPathAllNVLink, [](ncclTopoSystem*, int* v) {
    *v = 1;
    return ncclSuccess;
  });
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    if (r == 2) row.isAllNvlink = 0;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, allNvlink.calls);
  EXPECT_EQ(0, c.get()->isAllNvlink);
}

TEST_F(InitMicrotest, InitTransportsRank_EveryPeerAllNvlink_KeepsIsAllNvlinkSet) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  ScopedHook allNvlink(g_ncclTopoPathAllNVLink, [](ncclTopoSystem*, int* v) {
    *v = 1;
    return ncclSuccess;
  });
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, c.get()->isAllNvlink);  // positive anchor for the clear above
}

TEST_F(InitMicrotest, InitTransportsRank_PeerOnAnotherCpuArch_MarksTheCommMixed) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  const int localArch = c.get()->cpuArch;
  const auto gathers = Tr_InstallGathers(c, {}, [localArch](int r, Tr_AllGatherInfo& row) {
    if (r == 1) row.cpuArch = localArch + 1;
  });
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_EQ(NCCL_TOPO_CPU_ARCH_MIXED, c.get()->cpuArch);
  EXPECT_NE(NCCL_TOPO_CPU_VENDOR_MIXED, c.get()->cpuVendor);  // the vendors still agree
  EXPECT_TRUE(LogHas(log, "CPUs with mixed architecture were detected.")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "CPUs with mixed vendors were detected.")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, InitTransportsRank_PeerFromAnotherCpuVendor_MarksTheCommMixed) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  const int localVendor = c.get()->cpuVendor;
  const auto gathers = Tr_InstallGathers(c, {}, [localVendor](int r, Tr_AllGatherInfo& row) {
    if (r == 3) row.cpuVendor = localVendor + 1;
  });
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_EQ(NCCL_TOPO_CPU_VENDOR_MIXED, c.get()->cpuVendor);
  EXPECT_TRUE(LogHas(log, "CPUs with mixed vendors were detected.")) << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "CPUs with mixed architecture were detected.")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, InitTransportsRank_UniformCpus_ReportsNoMixture) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  const auto gathers = Tr_InstallGathers(c);
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_FALSE(LogHas(log, "CPUs with mixed")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "Net devices")) << "the run never reached :1958\n" << log;
}

// --- Node discovery from the gathered ring roots (:2012-2022, :2107-2135) ---

TEST_F(InitMicrotest, InitTransportsRank_DistinctRingRoots_MakesEveryRankItsOwnNode) {
  const int kNRanks = 4;
  TransportsRankComm c(kNRanks, /*rank=*/2);
  Tr_ReachAllGather3(c, "gfx900");
  const auto gathers = Tr_InstallGathers(c, std::vector<PeerSpec>(kNRanks),
                                         [](int r, Tr_AllGatherInfo& row) { row.topoRanks.ringRecv[0] = 100 + r; });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kNRanks, c.get()->nNodes);
  EXPECT_EQ(std::vector<int>({0, 1, 2, 3}),
            std::vector<int>(c.get()->rankToNode, c.get()->rankToNode + kNRanks));
  EXPECT_EQ(2, c.get()->node);
  EXPECT_EQ(0, c.get()->localRank);
  EXPECT_EQ(1, c.get()->localRanks);
  EXPECT_EQ(1, c.get()->maxLocalRanks);
}

// Two interleaved nodes of two, so neither "same node as rank 0" nor "localRank == rank" produces this answer.
TEST_F(InitMicrotest, InitTransportsRank_InterleavedRingRoots_GroupsRanksByTheirRoot) {
  const int kNRanks = 4;
  const int kSelfRank = 3;
  TransportsRankComm c(kNRanks, kSelfRank);
  Tr_ReachAllGather3(c, "gfx900");
  const auto gathers = Tr_InstallGathers(
      c, std::vector<PeerSpec>(kNRanks),
      [](int r, Tr_AllGatherInfo& row) { row.topoRanks.ringRecv[0] = 100 + (r % 2); });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, c.get()->nNodes);
  EXPECT_EQ(std::vector<int>({0, 1, 0, 1}),
            std::vector<int>(c.get()->rankToNode, c.get()->rankToNode + kNRanks));
  EXPECT_EQ(std::vector<int>({0, 0, 1, 1}),
            std::vector<int>(c.get()->rankToLocalRank, c.get()->rankToLocalRank + kNRanks));
  EXPECT_EQ(1, c.get()->node);
  EXPECT_EQ(1, c.get()->localRank);
  EXPECT_EQ(2, c.get()->localRanks);
  EXPECT_EQ(std::vector<int>({1, 3}),
            std::vector<int>(c.get()->localRankToRank, c.get()->localRankToRank + 2));
  EXPECT_EQ(2, c.get()->maxLocalRanks);
  EXPECT_EQ(2, c.get()->minLocalRanks);
  EXPECT_EQ(0, c.get()->isOneRPN);
}

TEST_F(InitMicrotest, InitTransportsRank_UnevenNodes_RecordsBothTheMinAndMaxLocalRankCount) {
  const int kNRanks = 4;
  TransportsRankComm c(kNRanks, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  const auto gathers = Tr_InstallGathers(
      c, std::vector<PeerSpec>(kNRanks),
      [](int r, Tr_AllGatherInfo& row) { row.topoRanks.ringRecv[0] = r == 3 ? 200 : 100; });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, c.get()->nNodes);
  EXPECT_EQ(3, c.get()->maxLocalRanks);
  EXPECT_EQ(1, c.get()->minLocalRanks);
  EXPECT_EQ(3, c.get()->nvlDomainInfo.maxRanksPerNvlDomain);  // initNvlDomainInfo ran after the counts
  EXPECT_EQ(1, c.get()->nvlDomainInfo.minRanksPerNvlDomain);
  EXPECT_EQ(2, c.get()->nvlDomainInfo.nNvlDomains);
}

TEST_F(InitMicrotest, InitTransportsRank_OneRankPerNode_SetsIsOneRpn) {
  const int kNRanks = 3;
  TransportsRankComm c(kNRanks, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  const auto gathers = Tr_InstallGathers(c, std::vector<PeerSpec>(kNRanks),
                                         [](int r, Tr_AllGatherInfo& row) { row.topoRanks.ringRecv[0] = 100 + r; });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, c.get()->isOneRPN);
}

// --- Net / CollNet device-count mismatch reporting (:2048-2091) ---

TEST_F(InitMicrotest, InitTransportsRank_MixedNetDeviceCounts_WarnsAndFails) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  SetParams({{"IGNORE_NET_MISMATCH", 0}});  // the compiled-in default is 1, i.e. ignore
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    row.localNetDeviceCount = r == 1 ? 1 : 4;
  });
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_TRUE(LogHas(log, "Rank 1 has 1 local Net devices (max 4).")) << "actual log:\n" << log;
  // The ignore INFO shares this prefix, so the "Set ..." suffix is what tells the two diagnostics apart.
  EXPECT_TRUE(LogHas(log, "(min 1, max 4). Set NCCL_IGNORE_NET_MISMATCH=1 to continue."))
      << "actual log:\n" << log;
  EXPECT_EQ(0, g_ncclTopoPostsetCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_MixedNetDeviceCountsIgnored_ContinuesToPostset) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  SetParams({{"IGNORE_NET_MISMATCH", 1}});
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    row.localNetDeviceCount = r == 1 ? 1 : 4;
  });
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_TRUE(LogHas(log, "(min 1, max 4). Ignoring due to NCCL_IGNORE_NET_MISMATCH.")) << "actual log:\n" << log;
  EXPECT_EQ(1, g_ncclTopoPostsetCalls);
}

// The mismatch report is rank 0's job only; every other rank stays silent and does not fail.
TEST_F(InitMicrotest, InitTransportsRank_MixedNetDeviceCountsOnNonZeroRank_StaysSilent) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/1);
  Tr_ReachAllGather3(c, "gfx900");
  SetParams({{"IGNORE_NET_MISMATCH", 0}});  // the compiled-in default is 1, which would suppress it anyway
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    row.localNetDeviceCount = r == 1 ? 1 : 4;
  });
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_FALSE(LogHas(log, "mixed local Net device counts")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "Net devices")) << "the run never reached :1958\n" << log;
}

TEST_F(InitMicrotest, InitTransportsRank_MixedCollNetDeviceCounts_WarnsAndFails) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    row.localCollNetCount = r == 2 ? 0 : 2;
  });
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(ncclSystemError, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_TRUE(LogHas(log, "Rank 2 has 0 local CollNet devices (max 2).")) << "actual log:\n" << log;
  EXPECT_TRUE(LogHas(log, "(min 0, max 2). Set NCCL_IGNORE_COLLNET_MISMATCH=1 to continue."))
      << "actual log:\n" << log;
  EXPECT_FALSE(LogHas(log, "mixed local Net device counts")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, InitTransportsRank_MixedCollNetDeviceCountsIgnored_ContinuesToPostset) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  SetParams({{"IGNORE_COLLNET_MISMATCH", 1}});
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    row.localCollNetCount = r == 2 ? 0 : 2;
  });
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_TRUE(LogHas(log, "(min 0, max 2). Ignoring due to NCCL_IGNORE_COLLNET_MISMATCH.")) << "actual log:\n" << log;
  EXPECT_EQ(1, g_ncclTopoPostsetCalls);
}

// --- Cross-clique P2P, NVLS tuning and the CollNet node threshold (:2151-2215) ---

TEST_F(InitMicrotest, InitTransportsRank_MnnvlWithMoreCliquesThanOne_EnablesCrossCliqueP2p) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  c.get()->MNNVL = 1;
  c.get()->nvlDomainSize = 8;
  c.get()->clique.size = 4;
  SetParams({{"MNNVL_CROSS_CLIQUE", 1}});
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_TRUE(c.get()->p2pCrossClique);
}

TEST_F(InitMicrotest, InitTransportsRank_MnnvlWithASingleClique_LeavesCrossCliqueP2pOff) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  c.get()->MNNVL = 1;
  c.get()->nvlDomainSize = 4;
  c.get()->clique.size = 4;  // not strictly greater, so :2151 stays false
  SetParams({{"MNNVL_CROSS_CLIQUE", 1}});
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoPostsetCalls);
  EXPECT_FALSE(c.get()->p2pCrossClique);
}

TEST_F(InitMicrotest, InitTransportsRank_NvlsSupported_TunesNvlsBeforePostset) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  c.get()->nvlsSupport = 1;
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclNvlsTuningCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_NvlsGraphHasNoChannels_DisablesNvlsAndSkipsTuning) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  c.get()->nvlsSupport = 1;
  c.get()->nvlsChannels = 4;
  const auto gathers = Tr_InstallGathers(
      c, std::vector<PeerSpec>(4),
      [](int, Tr_AllGatherInfo& row) { row.graphInfo[NCCL_ALGO_NVLS].nChannels = 0; });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->nvlsSupport);
  EXPECT_EQ(0, c.get()->nvlsChannels);
  EXPECT_EQ(0, g_ncclNvlsTuningCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_CollNetChainGraphHasNoChannels_DisablesCollNet) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  c.get()->config.collnetEnable = 1;
  const auto gathers = Tr_InstallGathers(c, {}, [](int, Tr_AllGatherInfo& row) {
    row.graphInfo[NCCL_ALGO_COLLNET_CHAIN].nChannels = 0;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, c.get()->config.collnetEnable);
}

TEST_F(InitMicrotest, InitTransportsRank_FewerNodesThanTheCollNetThreshold_DisablesCollNet) {
  const int kCollNetNodeThreshold = 5;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  ncclCollNet_t collNet{};
  collNet.devices = Tr_CollNetDevices;
  g_trCollNetDeviceCount = 2;
  c.get()->ncclCollNet = &collNet;
  c.get()->config.collnetEnable = 1;
  SetParams({{"COLLNET_NODE_THRESHOLD", kCollNetNodeThreshold}});
  const auto gathers = Tr_InstallGathers(c);
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  });
  EXPECT_EQ(0, c.get()->config.collnetEnable);
  EXPECT_TRUE(LogHas(log, "1 nodes which is less than CollNet node threshold 5")) << "actual log:\n" << log;
}

TEST_F(InitMicrotest, InitTransportsRank_AtTheCollNetNodeThreshold_KeepsCollNetEnabled) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  ncclCollNet_t collNet{};
  collNet.devices = Tr_CollNetDevices;
  g_trCollNetDeviceCount = 2;
  c.get()->ncclCollNet = &collNet;
  c.get()->config.collnetEnable = 1;
  SetParams({{"COLLNET_NODE_THRESHOLD", 1}});
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, c.get()->config.collnetEnable);  // 1 node is not < 1
}

TEST_F(InitMicrotest, InitTransportsRank_TreeDefinedByTheTopology_RunsTheTreeBasePostset) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900");
  g_ncclTopoPostsetResult = ncclSuccess;  // :2215 sits past the rung-4 terminator
  g_ncclTreeBasePostsetResult = ncclRemoteError;
  ScopedTopoGetSystem restoreTopo;
  ScopedHook postset(g_ncclTopoPreset, [topo](ncclComm*, ncclTopoRanks*) {
    topo->treeDefined = true;
    return ncclSuccess;
  });
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(ncclRemoteError, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTreeBasePostsetCalls);
  EXPECT_EQ(&c.get()->graphs[NCCL_ALGO_TREE], g_ncclTreeBasePostsetGraph);
}

TEST_F(InitMicrotest, InitTransportsRank_TreeNotDefined_SkipsTheTreeBasePostset) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoPostsetCalls);
  EXPECT_EQ(0, g_ncclTreeBasePostsetCalls);
}

TEST_F(InitMicrotest, InitTransportsRank_Postset_ReceivesTheSevenAlgorithmGraphsWithNvlsAndTreeAliased) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  ncclTopoGraph* const g = c.get()->graphs;
  EXPECT_EQ(std::vector<ncclTopoGraph*>({&g[NCCL_ALGO_TREE], &g[NCCL_ALGO_RING], &g[NCCL_ALGO_COLLNET_DIRECT],
                                         &g[NCCL_ALGO_COLLNET_CHAIN], &g[NCCL_ALGO_NVLS], &g[NCCL_ALGO_NVLS],
                                         &g[NCCL_ALGO_TREE]}),
            g_ncclTopoPostsetGraphs);
}

// A GPU count that disagrees with nRanks plus a NET node takes the min() arm at :2189-2191; otherwise ring wins.
TEST_F(InitMicrotest, InitTransportsRank_PartialTopologyWithANetNode_TakesTheSmallerChannelCount) {
  const int kRingChannels = 6;
  const int kTreeChannels = 2;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900", kRingChannels);
  topo->nodes[GPU].count = 5;
  topo->nodes[NET].count = 1;
  const auto gathers = Tr_InstallGathers(c, {}, [](int, Tr_AllGatherInfo& row) {
    row.graphInfo[NCCL_ALGO_TREE].nChannels = kTreeChannels;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kTreeChannels, c.get()->nChannels);
  EXPECT_EQ(kTreeChannels, c.get()->graphs[NCCL_ALGO_RING].nChannels);
}

TEST_F(InitMicrotest, InitTransportsRank_PartialTopologyWithoutANetNode_KeepsTheRingChannelCount) {
  const int kRingChannels = 6;
  const int kTreeChannels = 2;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900", kRingChannels);
  topo->nodes[GPU].count = 5;
  const auto gathers = Tr_InstallGathers(c, {}, [](int, Tr_AllGatherInfo& row) {
    row.graphInfo[NCCL_ALGO_TREE].nChannels = kTreeChannels;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kRingChannels, c.get()->nChannels);
}

TEST_F(InitMicrotest, InitTransportsRank_Cr8gFullTopology_RaisesChannelCountToFour) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900");
  topo->type = RCCL_TOPO_CR8G;
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(4, g_ncclTopoPostsetNc);
}

TEST_F(InitMicrotest, InitTransportsRank_Cr8gPartialTopology_KeepsTwoChannels) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900");
  topo->type = RCCL_TOPO_CR8G;
  topo->nodes[GPU].count = 5;  // != nRanks, so :1876 does not fire
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(2, g_ncclTopoPostsetNc);
}

// globalNicFused is consumed past the terminator, so the oracle is :1981 putting the flag in this rank's row.
TEST_F(InitMicrotest, InitTransportsRank_NicFused_ReachesThisRanksAllGatherRow) {
  const int kSelfRank = 2;
  TransportsRankComm c(/*nRanks=*/4, kSelfRank);
  Tr_ReachAllGather3(c, "gfx900");
  ScopedHook nicFused(g_ncclTopoCheckNicFused, [](ncclComm*, bool* fused) {
    *fused = true;
    return ncclSuccess;
  });
  int rowsSeen = 0;
  int fusedRows = 0;
  const auto gathers = Tr_InstallGathers(c, {}, [&](int, Tr_AllGatherInfo& row) {
    rowsSeen++;
    if (row.nicFused) fusedRows++;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, nicFused.calls);
  EXPECT_EQ(4, rowsSeen);
  EXPECT_EQ(4, fusedRows);  // the broadcast copies this rank's row, so all four carry the flag
}

TEST_F(InitMicrotest, InitTransportsRank_NicNotFused_LeavesTheAllGatherRowClear) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  int fusedRows = 0;
  const auto gathers = Tr_InstallGathers(c, {}, [&](int, Tr_AllGatherInfo& row) {
    if (row.nicFused) fusedRows++;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(1, g_ncclTopoPostsetCalls);
  EXPECT_EQ(0, fusedRows);  // positive anchor: the default seam answers false
}

TEST_F(InitMicrotest, InitTransportsRank_NicFusedCheckFails_PropagatesBeforeTheMinBwLookup) {
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  ScopedHook nicFused(g_ncclTopoCheckNicFused,
                      [](ncclComm*, bool*) { return ncclInvalidArgument; });
  ScopedHook minBw(g_ncclTopoGetMinNetBw, [](ncclTopoSystem*, int, float* bw) {
    *bw = 0.0f;
    return ncclSuccess;
  });
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(ncclInvalidArgument, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(0, minBw.calls);
}

// --- commAlloc: the split-from-parent resource sharing arms (init.cc:745-816) ---

namespace {
// The post-ncclCommSplit parent state, the only state that opens :745-751 and :800-803.
class Tr_ParentComm {
 public:
  Tr_ParentComm() : comm_(new ncclComm{}), sr_(new ncclSharedResources{}), net_(new ncclNet_t{}) {
    net_->name = "parentnet";
    comm_->sharedRes = sr_.get();
    comm_->ncclNet = net_.get();
    comm_->shareResources = true;
    sr_->refCount = 1;
  }
  Tr_ParentComm(const Tr_ParentComm&) = delete;
  Tr_ParentComm& operator=(const Tr_ParentComm&) = delete;
  ncclComm* get() { return comm_.get(); }
  ncclSharedResources* sharedRes() { return sr_.get(); }
  ncclNet_t* net() { return net_.get(); }

 private:
  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclSharedResources> sr_;
  std::unique_ptr<ncclNet_t> net_;
};
}  // namespace

TEST_F(InitMicrotest, CommAlloc_ParentSharesResources_AdoptsThemAndBumpsTheRefCount) {
  InstallCommAllocSuccess();
  Tr_ParentComm parent;
  auto comm = FreshComm();
  EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), parent.get(), /*ndev=*/8, /*rank=*/3));
  EXPECT_EQ(parent.sharedRes(), comm->sharedRes);
  EXPECT_EQ(2, parent.sharedRes()->refCount);  // :747 incremented the parent's count, not a fresh one
  EXPECT_EQ(parent.net(), comm->ncclNet);      // ncclNetInitFromParent, not ncclNetInit
}

TEST_F(InitMicrotest, CommAlloc_NoParent_AllocatesItsOwnSharedResources) {
  InstallCommAllocSuccess();
  Tr_ParentComm parent;
  auto comm = FreshComm();
  EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, /*ndev=*/8, /*rank=*/3));
  EXPECT_NE(parent.sharedRes(), comm->sharedRes);
  EXPECT_EQ(1, parent.sharedRes()->refCount);  // untouched: the anchor for the increment above
  EXPECT_EQ(1, comm->sharedRes->refCount);
}

TEST_F(InitMicrotest, CommAlloc_ParentDoesNotShareResources_AllocatesItsOwn) {
  InstallCommAllocSuccess();
  Tr_ParentComm parent;
  parent.get()->shareResources = false;
  auto comm = FreshComm();
  EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), parent.get(), /*ndev=*/8, /*rank=*/0));
  EXPECT_NE(parent.sharedRes(), comm->sharedRes);  // :745 needs BOTH a parent and shareResources
  EXPECT_EQ(1, parent.sharedRes()->refCount);
  EXPECT_NE(parent.net(), comm->ncclNet);          // ncclNetInit, not ncclNetInitFromParent
}

TEST_F(InitMicrotest, CommAlloc_ParentSharesAMemManager_AdoptsItAndBumpsTheRefCount) {
  InstallCommAllocSuccess();
  Tr_ParentComm parent;
  ncclMemManager manager{};
  manager.refCount = 1;
  parent.get()->memManager = &manager;
  auto comm = FreshComm();
  EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), parent.get(), /*ndev=*/8, /*rank=*/0));
  EXPECT_EQ(&manager, comm->memManager);
  EXPECT_EQ(2, manager.refCount);
  EXPECT_EQ(0, g_ncclMemManagerInitCalls) << "the init.cc:804 else-arm must not run";
}

TEST_F(InitMicrotest, CommAlloc_ParentHasNoMemManager_CreatesAFreshOne) {
  InstallCommAllocSuccess();
  Tr_ParentComm parent;
  auto comm = FreshComm();
  EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), parent.get(), /*ndev=*/8, /*rank=*/0));
  EXPECT_EQ(1, g_ncclMemManagerInitCalls);
  EXPECT_EQ(nullptr, comm->memManager);  // ncclMemManagerInit is faked and writes nothing
}

TEST_F(InitMicrotest, CommAlloc_LaunchOrderImplicit_TracksTheCudaContext) {
  InstallCommAllocSuccess();
  SetParams({{"LAUNCH_ORDER_IMPLICIT", 1}});
  auto comm = FreshComm();
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, /*ndev=*/8, /*rank=*/0));
  });
  EXPECT_TRUE(LogHas(log, "context tracking created")) << "actual log:\n" << log;
  EXPECT_EQ(1, g_ncclCudaContextTrackCalls);
}

TEST_F(InitMicrotest, CommAlloc_LaunchOrderNotImplicit_StillTracksCudaContext) {
  InstallCommAllocSuccess();
  auto comm = FreshComm();
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, /*ndev=*/8, /*rank=*/0));
  });
  EXPECT_TRUE(LogHas(log, "context tracking created")) << "actual log:\n" << log;
  EXPECT_EQ(1, g_ncclCudaContextTrackCalls);
  EXPECT_TRUE(LogHas(log, "Using network")) << "commAlloc never got that far\n" << log;
}

// A non-zero request is honoured only when ENABLE_FAULT_INJECTION is compiled in, and refused otherwise.
TEST_F(InitMicrotest, CommAlloc_FaultInjectionRequested_HonouredOnlyWhenCompiledIn) {
  const int64_t kFaultMask = 0x5;
  InstallCommAllocSuccess();
  SetParams({{"RCCL_INJECT_FAULTS", kFaultMask}});
  auto comm = FreshComm();
#ifdef ENABLE_FAULT_INJECTION
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, /*ndev=*/8, /*rank=*/0));
  });
  EXPECT_EQ(static_cast<uint64_t>(kFaultMask), comm->faults);
  EXPECT_TRUE(LogHas(log, "Enabled RCCL faults injection with value 0x5")) << "actual log:\n" << log;
#else
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, /*ndev=*/8, /*rank=*/0));
  });
  EXPECT_TRUE(LogHas(log, "Ignore faults injection of value 0x5")) << "actual log:\n" << log;
#endif
}

TEST_F(InitMicrotest, CommAlloc_NoFaultInjectionRequested_StaysSilent) {
  InstallCommAllocSuccess();
  auto comm = FreshComm();
  const std::string log = CaptureInfoLog([&] {
    EXPECT_EQ(ncclSuccess, commAlloc(comm.get(), nullptr, /*ndev=*/8, /*rank=*/0));
  });
  EXPECT_FALSE(LogHas(log, "faults injection")) << "actual log:\n" << log;
#ifdef ENABLE_FAULT_INJECTION
  EXPECT_EQ(0u, comm->faults);
#endif
}

// --- devCommSetup: the workFifo sizing guard and the CollNet rank map (init.cc:933-979) ---

TEST_F(InitMicrotest, DevCommSetup_WorkFifoBytesNotAPowerOfTwo_WarnsAndFallsBackToTheDefault) {
  const int64_t kNotAPowerOfTwo = 3 << 20;
  InstallDevCommSetupSuccess();
  AllocedCommPtr comm;
  ASSERT_NO_FATAL_FAILURE(AllocedComm(comm));
  SetParams({{"WORK_FIFO_BYTES", kNotAPowerOfTwo}});
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclSuccess, devCommSetup(comm.get()));
  });
  EXPECT_TRUE(LogHas(log, "NCCL_WORK_FIFO_BYTES=3145728 is being ignored because it is not a power of 2."))
      << "actual log:\n" << log;
  EXPECT_EQ(static_cast<uint32_t>(NCCL_WORK_FIFO_BYTES_DEFAULT), comm->workFifoBytes);
}

TEST_F(InitMicrotest, DevCommSetup_WorkFifoBytesAPowerOfTwo_IsKept) {
  const int64_t kPowerOfTwo = 1 << 20;
  InstallDevCommSetupSuccess();
  AllocedCommPtr comm;
  ASSERT_NO_FATAL_FAILURE(AllocedComm(comm));
  SetParams({{"WORK_FIFO_BYTES", kPowerOfTwo}});
  const std::string log = RcclUnitTesting::CaptureLog([&] {
    EXPECT_EQ(ncclSuccess, devCommSetup(comm.get()));
  });
  EXPECT_FALSE(LogHas(log, "is not a power of 2")) << "actual log:\n" << log;
  EXPECT_EQ(static_cast<uint32_t>(kPowerOfTwo), comm->workFifoBytes);
}

// 2^31 and not 2^32: workFifoBytes is a uint32_t, so 2^32 truncates to 0 before the cap ever sees it.
TEST_F(InitMicrotest, DevCommSetup_WorkFifoBytesAboveOneGigabyte_IsCappedThere) {
  const int64_t kTwoGigabytes = 1LL << 31;
  InstallDevCommSetupSuccess();
  AllocedCommPtr comm;
  ASSERT_NO_FATAL_FAILURE(AllocedComm(comm));
  SetParams({{"WORK_FIFO_BYTES", kTwoGigabytes}});
  // The cap is read off the FIFO's allocation request, which is refused so the
  // test never maps and zeroes 1 GiB; other host allocations go through.
  constexpr std::size_t kOneGigabyte = std::size_t{1} << 30;
  auto passThrough = g_hipHostMalloc;
  int fifoRequests = 0;
  ScopedHook hostMalloc(g_hipHostMalloc, [&](void** ptr, std::size_t size, unsigned flags) {
    if (size != kOneGigabyte) return passThrough(ptr, size, flags);
    ++fifoRequests;
    return hipErrorMemoryAllocation;
  });
  EXPECT_NE(ncclSuccess, devCommSetup(comm.get()));
  EXPECT_EQ(1u << 30, comm->workFifoBytes);
  EXPECT_EQ(1, fifoRequests);
}

TEST_F(InitMicrotest, DevCommSetup_CollNetRankMapPresent_CopiesItToTheDevice) {
  const int kNRanks = 8;
  InstallDevCommSetupSuccess();
  AllocedCommPtr comm;
  ASSERT_NO_FATAL_FAILURE(AllocedComm(comm, kNRanks));
  std::vector<int> denseToUser(kNRanks);
  for (int r = 0; r < kNRanks; r++) {
    denseToUser[r] = kNRanks - 1 - r;
  }
  comm->denseToUserRank = denseToUser.data();
  g_hipMemcpyAsyncCalls = 0;
  EXPECT_EQ(ncclSuccess, devCommSetup(comm.get()));
  EXPECT_EQ(3, g_hipMemcpyAsyncCalls);      // one more than the baseline below: the :976 copy
  comm->denseToUserRank = nullptr;   // stack-owned, so it must not outlive this test
}

TEST_F(InitMicrotest, DevCommSetup_NoCollNetRankMap_SkipsTheDeviceCopy) {
  InstallDevCommSetupSuccess();
  AllocedCommPtr comm;
  ASSERT_NO_FATAL_FAILURE(AllocedComm(comm));
  EXPECT_EQ(nullptr, comm->denseToUserRank);
  g_hipMemcpyAsyncCalls = 0;
  EXPECT_EQ(ncclSuccess, devCommSetup(comm.get()));
  EXPECT_EQ(2, g_hipMemcpyAsyncCalls);  // the baseline: the :976 rank-map copy is skipped
  EXPECT_NE(nullptr, comm->devComm);
}

namespace {
bool AllBytesAre(const unsigned char* p, std::size_t n, unsigned char v) {
  for (std::size_t i = 0; i < n; i++) {
    if (p[i] != v) return false;
  }
  return true;
}

// ncclTopoCompute answers per graph id, so the ring and tree counts can differ. Ids are seeded at
// :1644 (ring 0), :1668 (tree 1), :1757 (chain 2), :1776 (nvls 3) and :1763 (direct 4).
void Tr_InstallTopoComputePerGraph(int ringChannels, int treeChannels) {
  g_trRingChannelsInstalled = ringChannels;
  g_ncclTopoCompute = [ringChannels, treeChannels](ncclTopoSystem*, ncclTopoGraph* g) {
    g->nChannels = g->id == 1 ? treeChannels : ringChannels;
    return ncclSuccess;
  };
}
}  // namespace

// graphs[0] is the TREE graph, so reading graphs[0] instead of graphs[a] is invisible while every
// graph carries the same channel count. Giving the tree fewer channels than the ring exposes it.
TEST_F(InitMicrotest, InitTransportsRank_GraphInfoIsMarshalledPerAlgorithm_NotFromTheTreeGraph) {
  const int kRingChannels = 6;
  const int kTreeChannels = 2;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx900");
  Tr_InstallTopoComputePerGraph(kRingChannels, kTreeChannels);
  int treeAtPreset = -1;
  ncclComm* comm = c.get();
  ScopedHook preset(g_ncclTopoPreset, [&](ncclComm*, ncclTopoRanks*) {
    treeAtPreset = comm->graphs[NCCL_ALGO_TREE].nChannels;  // :2188 later overwrites it with ring's
    return ncclSuccess;
  });
  const auto gathers = Tr_InstallGathers(c);
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kTreeChannels, treeAtPreset);
  EXPECT_EQ(kRingChannels, c.get()->nChannels);  // single node, so :2191 takes the ring count
  EXPECT_EQ(kRingChannels, c.get()->graphs[NCCL_ALGO_RING].nChannels);
}

// nChannelsOrig is captured at :1988 and only read by the :2192 guard, so the relocation loop is the
// one place a wrong capture shows up. The fold has to shrink nChannels below it for that to happen.
TEST_F(InitMicrotest, InitTransportsRank_FoldShrinksTheChannelCount_RelocatesTheSpareChannels) {
  const int kRingChannels = 6;
  const int kTreeChannels = 2;
  const int kFoldedTreeChannels = 1;
  const unsigned char kPoison = 0xA5;
  const unsigned char kSource = 0x5C;
  const unsigned char kGuard = 0x3E;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  ncclTopoSystem* topo = Tr_ReachAllGather3(c, "gfx900");
  topo->nodes[GPU].count = 5;
  topo->nodes[NET].count = 1;
  Tr_InstallTopoComputePerGraph(kRingChannels, kTreeChannels);
  const auto gathers = Tr_InstallGathers(c, {}, [](int, Tr_AllGatherInfo& row) {
    row.graphInfo[NCCL_ALGO_TREE].nChannels = kFoldedTreeChannels;
  });
  ncclComm* comm = c.get();
  std::memset(&comm->channels[1], kPoison, sizeof(struct ncclChannel));
  std::memset(&comm->channels[2], kSource, sizeof(struct ncclChannel));
  std::memset(&comm->channels[3], kGuard, sizeof(struct ncclChannel));
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(comm, nullptr, c.timers()));
  EXPECT_EQ(kFoldedTreeChannels, comm->nChannels);
  const auto* dst = reinterpret_cast<const unsigned char*>(&comm->channels[1]);
  const auto* src = reinterpret_cast<const unsigned char*>(&comm->channels[2]);
  const auto* guard = reinterpret_cast<const unsigned char*>(&comm->channels[3]);
  EXPECT_TRUE(AllBytesAre(dst, sizeof(struct ncclChannel), kSource));
  EXPECT_TRUE(AllBytesAre(src, sizeof(struct ncclChannel), kSource));  // the source is not consumed
  EXPECT_TRUE(AllBytesAre(guard, sizeof(struct ncclChannel), kGuard));  // one iteration, not two
}

// nc starts from rank 0's contribution, so a lower value on a LATER rank is what proves the reduction
// runs at all; patching rank 0 alone would pass even with the min() deleted.
TEST_F(InitMicrotest, InitTransportsRank_ALaterRankReportsFewerChannels_FoldsNcDownToIt) {
  const int kPeerNc = 3;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx950");  // this rank contributes 8, so a peer's 3 has to win
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    if (r == 2) row.nc = kPeerNc;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kPeerNc, g_ncclTopoPostsetNc);
}

TEST_F(InitMicrotest, InitTransportsRank_ALaterRankReportsMoreChannels_KeepsTheSmallerNc) {
  const int kLocalNc = 8;
  TransportsRankComm c(/*nRanks=*/4, /*rank=*/0);
  Tr_ReachAllGather3(c, "gfx950");
  const auto gathers = Tr_InstallGathers(c, {}, [](int r, Tr_AllGatherInfo& row) {
    if (r == 2) row.nc = kLocalNc + 4;
  });
  EXPECT_EQ(kTrPostsetReached, initTransportsRank(c.get(), nullptr, c.timers()));
  EXPECT_EQ(kLocalNc, g_ncclTopoPostsetNc);  // a min(), not a max()
}

// One shared buffer would let init.cc:992 read channels[0] and still make four calls, so each channel owns both ends.
TEST_F(InitMicrotest, DevCommSetup_ChannelWithUserRanks_CopiesEachChannelsOwnRanks) {
  const int kNRanks = 8;
  const int kChannelsWithRanks = 2;
  InstallDevCommSetupSuccess();
  AllocedCommPtr comm;
  ASSERT_NO_FATAL_FAILURE(AllocedComm(comm, kNRanks));
  std::vector<std::vector<int>> userRanks(kChannelsWithRanks, std::vector<int>(kNRanks));
  std::vector<int> devRanks(kChannelsWithRanks * kNRanks);
  for (int c = 0; c < kChannelsWithRanks; c++) {
    comm->channels[c].ring.userRanks = userRanks[c].data();
    comm->channels[c].devRingUserRanks = devRanks.data() + c * kNRanks;
  }
  g_hipMemcpyAsyncCalls = 0;
  g_hipMemcpyAsyncArgs.clear();
  EXPECT_EQ(ncclSuccess, devCommSetup(comm.get()));
  EXPECT_EQ(2 + kChannelsWithRanks, g_hipMemcpyAsyncCalls);  // the two baseline copies plus one per channel
  for (int c = 0; c < kChannelsWithRanks; c++) {
    const bool found = std::any_of(g_hipMemcpyAsyncArgs.begin(), g_hipMemcpyAsyncArgs.end(),
                                   [&](const HipMemcpyAsyncRecord& r) {
                                     return r.dst == comm->channels[c].devRingUserRanks &&
                                            r.src == userRanks[c].data() &&
                                            r.bytes == kNRanks * sizeof(int);
                                   });
    EXPECT_TRUE(found) << "channel " << c << " was not copied from its own ring.userRanks into its own device slot";
  }
  for (int c = 0; c < kChannelsWithRanks; c++) {
    comm->channels[c].ring.userRanks = nullptr;  // stack-owned, so it must not outlive this test
    comm->channels[c].devRingUserRanks = nullptr;
  }
}

// ncclGpuTimerTicksToNs (device.h). The 100 MHz wall clock of gfx942 gives {10, 0}, which never reaches either
// fractional term. A 3 GHz clock gives {0, 1431655765} (2^32 / 3, rounded down) and a 24 MHz clock gives
// {41, 2863311530}. Expected values were computed by hand from the formula; dropping either fractional term
// changes at least one of them.
TEST_F(InitMicrotest, GpuTimerTicksToNs_WholeNsPerTick_IsExactEvenAbove2Pow32) {
  const ncclGpuTimerScale hundredMHz = {10, 0};
  EXPECT_EQ(0u, ncclGpuTimerTicksToNs(0, hundredMHz));
  EXPECT_EQ(1230u, ncclGpuTimerTicksToNs(123, hundredMHz));
  EXPECT_EQ(uint64_t(10) << 40, ncclGpuTimerTicksToNs(uint64_t(1) << 40, hundredMHz));
  const ncclGpuTimerScale identity = {1, 0};  // the CUDA scale and the rate-unavailable fallback
  EXPECT_EQ(uint64_t(1) << 40, ncclGpuTimerTicksToNs(uint64_t(1) << 40, identity));
}

TEST_F(InitMicrotest, GpuTimerTicksToNs_FractionalNsPerTick_IsRoundedDownAndKeepsBothHalves) {
  const ncclGpuTimerScale threeGHz = {0, 1431655765};
  // Below 2^32 ticks only the low-half term contributes: 1e9 ns exactly, less the rounding of the fraction.
  EXPECT_EQ(999999999u, ncclGpuTimerTicksToNs(3000000000ull, threeGHz));
  // Exactly 2^32 ticks: the high half is 1 and the low half is 0, so only the high-half term contributes.
  EXPECT_EQ(1431655765u, ncclGpuTimerTicksToNs(uint64_t(1) << 32, threeGHz));
  // Three seconds of ticks (9e9 > 2^32) need both halves: high half 2 and low half 410065408.
  EXPECT_EQ(2999999999u, ncclGpuTimerTicksToNs(9000000000ull, threeGHz));
  // 2^40 ticks is 366503875925 ns exactly; the documented error bound is 1 ns + ticks * 2^-32 ns = 257 ns.
  const uint64_t ticks = uint64_t(1) << 40;
  const uint64_t got = ncclGpuTimerTicksToNs(ticks, threeGHz);
  EXPECT_EQ(366503875840u, got);
  EXPECT_LE(366503875925ull - got, 1u + (ticks >> 32));
}

TEST_F(InitMicrotest, GpuTimerTicksToNs_IntegerAndFractionTogether_BothContribute) {
  const ncclGpuTimerScale twentyFourMHz = {41, 2863311530};  // 41 + 2/3 ns per tick
  EXPECT_EQ(9999999999u, ncclGpuTimerTicksToNs(240000000, twentyFourMHz));  // 10 s of ticks, below 2^32
  // 2^33 ms of ticks (above 2^32) is 8589934592000000 ns exactly.
  EXPECT_EQ(8589934591968000u, ncclGpuTimerTicksToNs(24000ull << 33, twentyFourMHz));
}

// progressCounterGpuTimerScale (init.cc) derives that scale from the wall-clock rate in kHz.
TEST_F(InitMicrotest, ProgressCounterGpuTimerScale_DerivesIntegerAndFractionFromTheWallClockRate) {
  int rateKHz = 0;
  g_hipDeviceGetAttribute = [&](int* pi, hipDeviceAttribute_t attr, int) {
    if (attr != hipDeviceAttributeWallClockRate) return hipErrorInvalidValue;
    *pi = rateKHz;
    return hipSuccess;
  };
  struct { int rateKHz; uint32_t nsPerTick; uint32_t frac; } const cases[] = {
    {100000, 10, 0},             // 100 MHz on gfx942: whole ns, no fraction
    {3000000, 0, 1431655765},    // 3 GHz: 1e6 does not divide 3e6 kHz
    {24000, 41, 2863311530},     // 24 MHz: both parts
  };
  for (const auto& c : cases) {
    rateKHz = c.rateKHz;
    const ncclGpuTimerScale scale = progressCounterGpuTimerScale(/*cudaDev=*/0);
    EXPECT_EQ(c.nsPerTick, scale.nsPerTick) << c.rateKHz << " kHz";
    EXPECT_EQ(c.frac, scale.nsPerTickFrac) << c.rateKHz << " kHz";
  }
}

TEST_F(InitMicrotest, ProgressCounterGpuTimerScale_RateUnavailable_FallsBackToRawTicks) {
  for (int rateKHz : {0, -1}) {  // a failed query, then a query that succeeds with a rate no clock can have
    const bool queryFails = (rateKHz == 0);
    g_hipDeviceGetAttribute = [&](int* pi, hipDeviceAttribute_t, int) {
      *pi = rateKHz;
      return queryFails ? hipErrorInvalidValue : hipSuccess;
    };
    ncclGpuTimerScale scale = {};
    const std::string log = CaptureInfoLog([&] { scale = progressCounterGpuTimerScale(/*cudaDev=*/0); });
    EXPECT_EQ(1u, scale.nsPerTick);
    EXPECT_EQ(0u, scale.nsPerTickFrac);
    EXPECT_NE(std::string::npos, log.find("wall-clock rate unavailable")) << "rate " << rateKHz;
  }
}

// ---------------------------------------------------------------------------
// Cross-rail reachability probe (AICOMRCCL-4084): rcclXnicProbeTarget, rcclCrossNicProbe, rcclCrossNicDecide
// ---------------------------------------------------------------------------
namespace {
// Net plugin fake for the probe. Every open is counted so tests can check each path closes what it opened.
struct XnicNet {
  int listens = 0, closeListens = 0, sendComms = 0, closeSends = 0, recvComms = 0, closeRecvs = 0;
  int regs = 0, deregs = 0;
  ncclResult_t listenResult = ncclSuccess;
  ncclResult_t connectResult = ncclSuccess;
  bool connectNeverReady = false;                // connect keeps returning a NULL sendComm
  ncclResult_t acceptResult = ncclSuccess;
  ncclResult_t sendRegMrResult = ncclSuccess;    // regMr on the send comm
  ncclResult_t recvRegMrResult = ncclSuccess;    // regMr on a recv comm
  ncclResult_t isendResult = ncclSuccess;
  ncclResult_t irecvResult = ncclSuccess;
  ncclResult_t sendTestResult = ncclSuccess;     // what test() returns for the send request
  ncclResult_t recvTestResult = ncclSuccess;     // what test() returns for recv requests
  int sendReq = 0, recvReq = 0;                  // addresses handed out as requests
};
XnicNet g_xnic;
int g_xnicSendComm = 0, g_xnicRecvComm = 0, g_xnicListenComm = 0;

ncclResult_t XnicListen(void*, int, void* handle, void** listenComm) {
  if (g_xnic.listenResult != ncclSuccess) return g_xnic.listenResult;
  memset(handle, 0, NCCL_NET_HANDLE_MAXSIZE);
  g_xnic.listens++;
  *listenComm = &g_xnicListenComm;
  return ncclSuccess;
}
ncclResult_t XnicConnect(void*, int, void*, void** sendComm, ncclNetDeviceHandle_t**) {
  if (g_xnic.connectResult != ncclSuccess) return g_xnic.connectResult;
  if (g_xnic.connectNeverReady) {
    *sendComm = nullptr;
    return ncclSuccess;
  }
  g_xnic.sendComms++;
  *sendComm = &g_xnicSendComm;
  return ncclSuccess;
}
ncclResult_t XnicAccept(void*, void** recvComm, ncclNetDeviceHandle_t**) {
  if (g_xnic.acceptResult != ncclSuccess) return g_xnic.acceptResult;
  g_xnic.recvComms++;
  *recvComm = &g_xnicRecvComm;
  return ncclSuccess;
}
ncclResult_t XnicRegMr(void* comm, void*, size_t, int, void** mhandle) {
  ncclResult_t r = comm == &g_xnicSendComm ? g_xnic.sendRegMrResult : g_xnic.recvRegMrResult;
  if (r != ncclSuccess) return r;
  g_xnic.regs++;
  *mhandle = &g_xnic;
  return ncclSuccess;
}
ncclResult_t XnicDeregMr(void*, void*) {
  g_xnic.deregs++;
  return ncclSuccess;
}
ncclResult_t XnicIsend(void*, void*, size_t, int, void*, void*, void** request) {
  if (g_xnic.isendResult != ncclSuccess) return g_xnic.isendResult;
  *request = &g_xnic.sendReq;
  return ncclSuccess;
}
ncclResult_t XnicIrecv(void*, int, void**, size_t*, int*, void**, void**, void** request) {
  if (g_xnic.irecvResult != ncclSuccess) return g_xnic.irecvResult;
  *request = &g_xnic.recvReq;
  return ncclSuccess;
}
ncclResult_t XnicTest(void* request, int* done, int*) {
  ncclResult_t r = request == &g_xnic.sendReq ? g_xnic.sendTestResult : g_xnic.recvTestResult;
  *done = (r == ncclSuccess);
  return r;
}
ncclResult_t XnicCloseSend(void*) {
  g_xnic.closeSends++;
  return ncclSuccess;
}
ncclResult_t XnicCloseRecv(void*) {
  g_xnic.closeRecvs++;
  return ncclSuccess;
}
ncclResult_t XnicCloseListen(void*) {
  g_xnic.closeListens++;
  return ncclSuccess;
}

// Rank 0 of a 2-node x 2-rank comm (hosts A, B), local net device = local rank on every node.
// Rank 0 sends to rank 3 (next node, other device); rank 3 sends to rank 0, so rank 0 accepts one comm.
class XnicComm {
 public:
  explicit XnicComm(int nRanks = 4, int perHost = 2) : peers_(nRanks), comm_(new ncclComm{}) {
    g_xnic = XnicNet{};
    net_.name = "xnicfake";
    net_.listen = XnicListen;
    net_.connect = XnicConnect;
    net_.accept = XnicAccept;
    net_.regMr = XnicRegMr;
    net_.deregMr = XnicDeregMr;
    net_.isend = XnicIsend;
    net_.irecv = XnicIrecv;
    net_.test = XnicTest;
    net_.closeSend = XnicCloseSend;
    net_.closeRecv = XnicCloseRecv;
    net_.closeListen = XnicCloseListen;
    comm_->nRanks = nRanks;
    comm_->rank = 0;
    comm_->nNodes = nRanks / perHost;
    comm_->contiguousRanksPerHost = perHost;
    comm_->cuMemSupport = 1;
    comm_->ncclNet = &net_;
    comm_->abortFlag = &abort_;
    for (int r = 0; r < nRanks; r++) peers_[r].hostHash = 0xA000 + r / perHost;
    comm_->peerInfo = peers_.data();
    std::lock_guard<std::mutex> lock(rcclXnicProbeCacheMutex);
    rcclXnicProbeRailOnly = false;
    rcclXnicProbeReachableHostSets.clear();
    rcclXnicProbeUnreachableHostSets.clear();
  }
  ncclComm* comm() { return comm_.get(); }
  ncclPeerInfo& peer(int r) { return peers_[r]; }
  void Abort() { abort_ = 1; }

  // What the other ranks contribute: their probe info and their value in each min-agreement.
  int peerMode = 2;     // in rcclCrossNicDecide's mode agreement
  int peerStatus = 2;   // in the probe's status agreement
  int agreements = 0, infoGathers = 0;
  bool autoCrossNic = true;
  int64_t probeParam = 1, timeoutMs = 2000;

  template <typename Fn>
  ncclResult_t Run(Fn&& fn) {
    ScopedHook isAuto(g_ncclTopoCrossNicIsAuto, [this] { return autoCrossNic; });
    ScopedHook param(g_loadParam, [this](const char* env, int64_t deft) {
      if (std::strcmp(env, "CROSS_NIC_PROBE") == 0) return probeParam;
      if (std::strcmp(env, "CROSS_NIC_PROBE_TIMEOUT_MS") == 0) return timeoutMs;
      return deft;
    });
    ScopedHook localNet(g_ncclTopoGetLocalNet, [this](ncclTopoSystem*, int rank, int, int64_t* id, int* dev) {
      *id = 0;
      *dev = rank % comm_->contiguousRanksPerHost;
      return ncclSuccess;
    });
    ScopedHook gather(g_bootstrapAllGather, [this](void*, void* data, int size) {
      if (size == (int)sizeof(rcclXnicProbeInfo)) {
        infoGathers++;
        auto* info = static_cast<rcclXnicProbeInfo*>(data);
        for (int r = 0; r < comm_->nRanks; r++) {
          if (r == comm_->rank) continue;
          info[r].valid = 1;
          info[r].dev = r % comm_->contiguousRanksPerHost;
        }
      } else if (size == (int)sizeof(int)) {
        // The first int agreement in rcclCrossNicDecide is the mode; the probe's is the status.
        int* v = static_cast<int*>(data);
        int peerValue = agreements++ == 0 && decideRun_ ? peerMode : peerStatus;
        for (int r = 0; r < comm_->nRanks; r++)
          if (r != comm_->rank) v[r] = peerValue;
      }
      return ncclSuccess;
    });
    ncclResult_t res = ncclNumResults;
    log_ = RcclUnitTesting::CaptureLog([&] { res = fn(); });
    return res;
  }
  ncclResult_t Probe(int* status, int* failedTarget) {
    decideRun_ = false;
    return Run([&] { return rcclCrossNicProbe(comm_.get(), status, failedTarget); });
  }
  ncclResult_t Decide(bool* crossNic, bool* demoted, bool wanted = true) {
    decideRun_ = true;
    agreements = 0;
    return Run([&] { return rcclCrossNicDecide(comm_.get(), wanted, crossNic, demoted); });
  }
  const std::string& log() const { return log_; }

 private:
  std::vector<ncclPeerInfo> peers_;
  std::unique_ptr<ncclComm> comm_;
  ncclNet_t net_{};
  uint32_t abort_ = 0;
  bool decideRun_ = false;
  std::string log_;
};

// Everything the probe opened was closed.
void ExpectXnicBalanced() {
  EXPECT_EQ(g_xnic.listens, g_xnic.closeListens);
  EXPECT_EQ(g_xnic.sendComms, g_xnic.closeSends);
  EXPECT_EQ(g_xnic.recvComms, g_xnic.closeRecvs);
  EXPECT_EQ(g_xnic.regs, g_xnic.deregs);
}

std::vector<rcclXnicProbeInfo> XnicInfo(int nRanks, int perHost) {
  std::vector<rcclXnicProbeInfo> info(nRanks);
  for (int r = 0; r < nRanks; r++) {
    info[r].valid = 1;
    info[r].dev = r % perHost;
  }
  return info;
}
}  // namespace

TEST_F(InitMicrotest, XnicProbeTarget_TwoBySixteen_NextNodeOtherRailAndWraps) {
  auto info = XnicInfo(16, 8);
  EXPECT_EQ(9, rcclXnicProbeTarget(info.data(), 0, 8, 2)) << "node 0 local 0 -> node 1 local 1";
  EXPECT_EQ(15, rcclXnicProbeTarget(info.data(), 6, 8, 2));
  EXPECT_EQ(8, rcclXnicProbeTarget(info.data(), 7, 8, 2)) << "local index wraps within the node";
  EXPECT_EQ(0, rcclXnicProbeTarget(info.data(), 15, 8, 2)) << "last node wraps to node 0";
  for (int r = 0; r < 16; r++) EXPECT_NE(info[r].dev, info[rcclXnicProbeTarget(info.data(), r, 8, 2)].dev);
}

TEST_F(InitMicrotest, XnicProbeTarget_AllRanksOnOneDevice_NoTarget) {
  auto info = XnicInfo(16, 8);
  for (auto& i : info) i.dev = 0;
  for (int r = 0; r < 16; r++) EXPECT_EQ(-1, rcclXnicProbeTarget(info.data(), r, 8, 2)) << r;
}

TEST_F(InitMicrotest, XnicProbeTarget_InvalidSelfOrPeer) {
  auto info = XnicInfo(16, 8);
  info[0].valid = 0;
  EXPECT_EQ(-1, rcclXnicProbeTarget(info.data(), 0, 8, 2)) << "a rank without a listen does not send";
  info[0].valid = 1;
  info[9].valid = 0;
  EXPECT_EQ(10, rcclXnicProbeTarget(info.data(), 0, 8, 2)) << "skips an invalid peer";
}

TEST_F(InitMicrotest, XnicProbe_AllTransfersComplete_OkAndEverythingClosed) {
  XnicComm c;
  int status = -1, failed = -2;
  ASSERT_EQ(ncclSuccess, c.Probe(&status, &failed)) << c.log();
  EXPECT_EQ(rcclXnicProbeOk, status);
  EXPECT_EQ(-1, failed);
  EXPECT_EQ(1, g_xnic.sendComms) << "rank 0 sends to rank 3";
  EXPECT_EQ(1, g_xnic.recvComms) << "rank 3 sends to rank 0";
  EXPECT_EQ(1, c.infoGathers);
  ExpectXnicBalanced();
}

TEST_F(InitMicrotest, XnicProbe_SendCompletionError_HardFail) {
  XnicComm c;
  g_xnic.sendTestResult = ncclRemoteError;
  int status = -1, failed = -2;
  ASSERT_EQ(ncclSuccess, c.Probe(&status, &failed)) << c.log();
  EXPECT_EQ(rcclXnicProbeHardFail, status);
  EXPECT_EQ(3, failed);
  ExpectXnicBalanced();
}

TEST_F(InitMicrotest, XnicProbe_RecvCompletionError_HardFail) {
  XnicComm c;
  g_xnic.recvTestResult = ncclSystemError;
  int status = -1, failed = -2;
  ASSERT_EQ(ncclSuccess, c.Probe(&status, &failed)) << c.log();
  EXPECT_EQ(rcclXnicProbeHardFail, status);
  ExpectXnicBalanced();
}

TEST_F(InitMicrotest, XnicProbe_ConnectNeverReady_SoftFailAtDeadline) {
  XnicComm c;
  c.timeoutMs = 20;
  g_xnic.connectNeverReady = true;
  int status = -1, failed = -2;
  auto t0 = std::chrono::steady_clock::now();
  ASSERT_EQ(ncclSuccess, c.Probe(&status, &failed)) << c.log();
  EXPECT_GE(std::chrono::steady_clock::now() - t0, std::chrono::milliseconds(20));
  EXPECT_EQ(rcclXnicProbeSoftFail, status);
  EXPECT_EQ(3, failed);
  ExpectXnicBalanced();
}

TEST_F(InitMicrotest, XnicProbe_ConnectError_SoftFail) {
  XnicComm c;
  g_xnic.connectResult = ncclSystemError;
  int status = -1, failed = -2;
  ASSERT_EQ(ncclSuccess, c.Probe(&status, &failed)) << c.log();
  EXPECT_EQ(rcclXnicProbeSoftFail, status);
  ExpectXnicBalanced();
}

TEST_F(InitMicrotest, XnicProbe_AbortFlag_SoftFail) {
  XnicComm c;
  c.timeoutMs = 60000;  // only the abort flag can end the connect loop in time
  c.Abort();
  g_xnic.connectNeverReady = true;
  int status = -1, failed = -2;
  auto t0 = std::chrono::steady_clock::now();
  ASSERT_EQ(ncclSuccess, c.Probe(&status, &failed)) << c.log();
  EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(5));
  EXPECT_EQ(rcclXnicProbeSoftFail, status);
  ExpectXnicBalanced();
}

// Setup errors (not completion errors) are soft: they must not latch rail-only for the process.
TEST_F(InitMicrotest, XnicProbe_SetupErrors_SoftFailAndEverythingClosed) {
  struct Case {
    const char* name;
    ncclResult_t XnicNet::*knob;
  };
  for (Case k : {Case{"accept", &XnicNet::acceptResult}, Case{"send regMr", &XnicNet::sendRegMrResult},
                 Case{"recv regMr", &XnicNet::recvRegMrResult}, Case{"isend", &XnicNet::isendResult},
                 Case{"irecv", &XnicNet::irecvResult}}) {
    XnicComm c;
    c.timeoutMs = 60000;  // the error, not the deadline, must end the probe
    g_xnic.*k.knob = ncclSystemError;
    int status = -1, failed = -2;
    auto t0 = std::chrono::steady_clock::now();
    ASSERT_EQ(ncclSuccess, c.Probe(&status, &failed)) << k.name << "\n" << c.log();
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(5)) << k.name;
    EXPECT_EQ(rcclXnicProbeSoftFail, status) << k.name;
    EXPECT_EQ(3, failed) << k.name;
    EXPECT_EQ(g_xnic.listens, g_xnic.closeListens) << k.name;
    EXPECT_EQ(g_xnic.sendComms, g_xnic.closeSends) << k.name;
    EXPECT_EQ(g_xnic.recvComms, g_xnic.closeRecvs) << k.name;
    EXPECT_EQ(g_xnic.regs, g_xnic.deregs) << k.name << ": every registered MR is deregistered";
  }
}

TEST_F(InitMicrotest, XnicDecide_SetupError_DoesNotLatchRailOnly) {
  XnicComm c;
  g_xnic.recvRegMrResult = ncclSystemError;
  bool crossNic = true, demoted = false;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_FALSE(crossNic);
  EXPECT_TRUE(demoted);
  std::lock_guard<std::mutex> lock(rcclXnicProbeCacheMutex);
  EXPECT_FALSE(rcclXnicProbeRailOnly);
}

TEST_F(InitMicrotest, XnicProbe_ListenFails_StillJoinsAgreement) {
  XnicComm c;
  g_xnic.listenResult = ncclSystemError;
  int status = -1, failed = -2;
  ASSERT_EQ(ncclSuccess, c.Probe(&status, &failed)) << c.log();
  EXPECT_EQ(1, c.infoGathers);
  EXPECT_EQ(1, c.agreements) << "the status agreement is reached even without a local listen";
  EXPECT_EQ(rcclXnicProbeOk, status) << "an invalid rank neither sends nor is sent to";
  EXPECT_EQ(0, g_xnic.sendComms);
  ExpectXnicBalanced();
}

TEST_F(InitMicrotest, XnicProbe_PeerHardFail_AgreedHardFail) {
  XnicComm c;
  c.peerStatus = rcclXnicProbeHardFail;
  int status = -1, failed = -2;
  ASSERT_EQ(ncclSuccess, c.Probe(&status, &failed)) << c.log();
  EXPECT_EQ(rcclXnicProbeHardFail, status);
  EXPECT_EQ(-1, failed) << "rank 0's own transfers succeeded";
}

TEST_F(InitMicrotest, XnicDecide_ExplicitCrossNic_NoProbeKeepsFullMesh) {
  XnicComm c;
  c.autoCrossNic = false;
  bool crossNic = true, demoted = true;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_TRUE(crossNic);
  EXPECT_FALSE(demoted);
  EXPECT_EQ(1, c.agreements) << "every rank still joins the mode agreement";
  EXPECT_EQ(0, g_xnic.listens);
}

TEST_F(InitMicrotest, XnicDecide_PeerTurnedProbeOff_NoProbe) {
  XnicComm c;
  c.peerMode = 0;
  bool crossNic = true, demoted = true;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_TRUE(crossNic);
  EXPECT_FALSE(demoted);
  EXPECT_EQ(0, g_xnic.listens);
}

TEST_F(InitMicrotest, XnicDecide_LocalProbeOff_StillJoinsAgreement) {
  XnicComm c;
  c.probeParam = 0;
  bool crossNic = true, demoted = true;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_EQ(1, c.agreements);
  EXPECT_TRUE(crossNic);
  EXPECT_EQ(0, g_xnic.listens);
}

TEST_F(InitMicrotest, XnicDecide_NotNeeded_NoAgreement) {
  for (int variant = 0; variant < 4; variant++) {
    XnicComm c;
    bool wanted = true, crossNic = true, demoted = true;
    if (variant == 0) wanted = false;
    if (variant == 1) c.comm()->cuMemSupport = 0;
    if (variant == 2) c.comm()->nNodes = 1;
    if (variant == 3) c.comm()->contiguousRanksPerHost = INT_MAX;
    ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted, wanted)) << variant;
    EXPECT_EQ(0, c.agreements) << "variant " << variant;
    EXPECT_TRUE(crossNic);
    EXPECT_FALSE(demoted);
  }
}

TEST_F(InitMicrotest, XnicDecide_HardFail_DemotesAndLaterCommsSkipProbe) {
  XnicComm c;
  g_xnic.sendTestResult = ncclRemoteError;
  bool crossNic = true, demoted = false;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_FALSE(crossNic);
  EXPECT_TRUE(demoted);
  EXPECT_NE(std::string::npos, c.log().find("cross-rail probe failed")) << c.log();

  int listensBefore = g_xnic.listens;
  g_xnic.sendTestResult = ncclSuccess;
  crossNic = true;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_FALSE(crossNic);
  EXPECT_TRUE(demoted);
  EXPECT_EQ(listensBefore, g_xnic.listens) << "rail-only is remembered; no second probe";
}

TEST_F(InitMicrotest, XnicDecide_SoftFail_CachedPerHostSetOnly) {
  XnicComm c;
  c.timeoutMs = 10;
  g_xnic.connectNeverReady = true;
  bool crossNic = true, demoted = false;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_FALSE(crossNic);
  EXPECT_TRUE(demoted);
  EXPECT_NE(std::string::npos, c.log().find("did not complete")) << c.log();
  {
    std::lock_guard<std::mutex> lock(rcclXnicProbeCacheMutex);
    EXPECT_FALSE(rcclXnicProbeRailOnly) << "a timeout does not mark the whole process rail-only";
  }

  g_xnic.connectNeverReady = false;
  int listensBefore = g_xnic.listens;
  c.peerMode = 1;  // the other ranks remembered this host set as unreachable too
  crossNic = true;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_FALSE(crossNic) << "same host set: no second wait";
  EXPECT_TRUE(demoted);
  EXPECT_EQ(listensBefore, g_xnic.listens);

  for (int r = 2; r < 4; r++) c.peer(r).hostHash = 0xC000;
  c.peerMode = 2;
  crossNic = true;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_TRUE(crossNic) << "a different host set probes again and succeeds";
  EXPECT_FALSE(demoted);
}

TEST_F(InitMicrotest, XnicDecide_Success_CachedPerHostSet) {
  XnicComm c;
  bool crossNic = true, demoted = true;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_TRUE(crossNic);
  EXPECT_EQ(1, g_xnic.listens);

  c.peerMode = 3;  // the other ranks cached this host set too
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_EQ(1, g_xnic.listens) << "same host set: no second probe";

  for (int r = 2; r < 4; r++) c.peer(r).hostHash = 0xC000;
  c.peerMode = 2;
  ASSERT_EQ(ncclSuccess, c.Decide(&crossNic, &demoted)) << c.log();
  EXPECT_EQ(2, g_xnic.listens) << "a different host set probes again";
}

TEST_F(InitMicrotest, RmaStrides_ExplicitStrideAfterProbeDemotion_DisablesHostRmaInsteadOfFailing) {
  RmaStrideComm c;
  c.envStride = 1;  // fits full-mesh (base stride 1) but not rail (base stride 2)
  for (int i = 0; i < 8; i++) c.peer(i).rmaRankStride = 1;
  ncclResult_t res = ncclNumResults;
  {
    ScopedHook lsa(g_computeLsaTeamSize, [](ncclComm*) { return 2; });
    ScopedHook param(g_loadParam, [](const char* env, int64_t deft) {
      return std::strcmp(env, "RMA_RANK_STRIDE") == 0 ? 1 : deft;
    });
    std::string log = RcclUnitTesting::CaptureLog([&] {
      res = rcclResolveRmaStrides(c.comm(), /*rmaPlugin=*/true, /*crossNic=*/false, /*crossNicDemoted=*/true);
    });
    ASSERT_EQ(ncclSuccess, res) << log;
    EXPECT_FALSE(c.comm()->globalRmaProxySupport);
    EXPECT_NE(std::string::npos, log.find("after the cross-rail probe")) << log;
  }
  EXPECT_EQ(ncclInvalidArgument, c.Run(/*rmaPlugin=*/true, /*crossNic=*/false))
      << "without a probe demotion an explicit stride that does not fit still fails";
}
