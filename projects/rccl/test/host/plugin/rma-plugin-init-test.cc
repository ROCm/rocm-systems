/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/plugin/rma.cc's ncclRmaPluginInit()
// (AICOMRCCL-3322, ported from upstream NVIDIA/nccl commit 8136781a37).
//
// init() allocates a per-comm RMA context before devices() is probed. If
// devices() then fails or reports ndev <= 0, the plugin is disabled and that
// context must be finalize()'d and comm->rmaContext cleared. Before the fix the
// pointer was dropped (the context leaked). The fix adds an initCompleted flag
// and restructures the control flow onto a goto fail/exit pair, mirroring the
// GIN plugin path covered by gin-plugin-init-test.cc.
//
// RmaInternalBackendTest covers initPluginLibsOnceFunc's internal RMA backends (IB-CAST
// before the generic IB proxy, or the IB proxy alone) for each NCCL_NET, NIC type and
// NCCL_NET_PLUGIN.
//
// ncclRmaPluginInit is file-static, so this TU #includes the hipified plugin
// rma.cc (RMA_PLUGIN_CC_PATH), the standard micro-test pattern. A
// scriptable ncclRma_t vtable stands in for the plugin; no GPU, no librccl.so,
// no network.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "nccl.h"
#include "comm.h"
#include "nccl_rma.h"
#include "plugin.h"

#include "ScopedHook.h"
#include "fakes/env_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/transport_stubs.h"

// Externs the plugin rma.cc load path references. RmaPluginInitTest calls the file-static
// ncclRmaPluginInit directly and never exercises these, but ncclRmaInit (compiled
// into this TU) references them through initPluginLibsOnceFunc / ncclRmaPluginLoad,
// so they must resolve at link time. RmaInternalBackendTest does run
// initPluginLibsOnceFunc, which asks the GIN and NET plugins for RMA support; neither
// provides it here. As in gin-plugin-init-test.cc, the plugin library registry is
// defined below instead of taken from the fail-loud fakes/plugin_stubs.cc.

// RmaPluginLoadTest sets g_rmaExports[version] to model a library that exports that version's symbol.
constexpr int kOldestRmaVersion = 13;
constexpr int kNewestRmaVersion = 17;
static ncclRma_t* g_rmaExports[kNewestRmaVersion + 1] = {};
static std::vector<int> g_rmaProbes;
static ncclRma_t* ProbeRmaVersion(int version) {
  g_rmaProbes.push_back(version);
  return g_rmaExports[version];
}
ncclRma_t* getNcclRma_v17(void*) { return ProbeRmaVersion(17); }
ncclRma_t* getNcclRma_v16(void*) { return ProbeRmaVersion(16); }
ncclRma_t* getNcclRma_v15(void*) { return ProbeRmaVersion(15); }
ncclRma_t* getNcclRma_v14(void*) { return ProbeRmaVersion(14); }
ncclRma_t* getNcclRma_v13(void*) { return ProbeRmaVersion(13); }
static void* g_rmaLib = nullptr;
static int g_rmaLibCloses = 0;
void* ncclOpenRmaPluginLib(const char*) { return g_rmaLib; }
void* ncclGetGinPluginLib(ncclPluginType) { return nullptr; }
char* ncclPluginLibPaths[ncclPluginTypeEnv + 1] = {};
ncclResult_t ncclClosePluginLib(void*, ncclPluginType) {
  ++g_rmaLibCloses;
  return ncclSuccess;
}
void* ncclGetNetPluginLib(ncclPluginType) { return nullptr; }
const char* ncclGetPluginLibName(ncclPluginType) { return ""; }

// The three built-in RMA proxies live in production TUs this binary does not
// compile; only their addresses need to exist for initPluginLibsOnceFunc.
ncclRma_t ncclRmaIbProxy{};
ncclRma_t IbCastRmaIbProxy{};
ncclRma_t IbMsegRmaIbProxy{};
ncclRma_t ncclRmaSocketProxy{};

// ncclRmaInit tail-calls this once a plugin is assigned; never reached by the
// file-static entry point under test.
ncclResult_t ncclGinProxyInit(struct ncclComm*) { return ncclSuccess; }

#include "fakes/param_redirect.h"

#include RMA_PLUGIN_CC_PATH

namespace {

// One scriptable ncclRma_t. init() malloc's a context the way the IB plugin
// calloc'd one; finalize() frees whatever context it is handed. State is static
// so the vtable slots (plain C function pointers) can reach it; the fixture
// resets it on entry and exit.
struct FakeRma {
  static int initCalls;
  static int devicesCalls;
  static int finalizeCalls;
  static ncclResult_t initResult;
  static ncclResult_t devicesResult;
  static int ndev;
  static void* lastCtx;      // the context init() handed out, or null once freed
  static void* finalizedCtx; // the pointer finalize() got; kNotCalled if never

  static void* kNotCalled() { return reinterpret_cast<void*>(~std::uintptr_t(0)); }

  static void reset() {
    initCalls = devicesCalls = finalizeCalls = 0;
    initResult = devicesResult = ncclSuccess;
    ndev = 1;
    lastCtx = nullptr;
    finalizedCtx = kNotCalled();
  }

  static ncclResult_t Init(void** ctx, uint64_t /*commId*/, ncclDebugLogger_t) {
    ++initCalls;
    if (initResult != ncclSuccess) return initResult;
    lastCtx = std::malloc(8);
    if (ctx) *ctx = lastCtx;
    return ncclSuccess;
  }

  static ncclResult_t Devices(int* n) {
    ++devicesCalls;
    if (devicesResult != ncclSuccess) return devicesResult;
    if (n) *n = ndev;
    return ncclSuccess;
  }

  static ncclResult_t Finalize(void* ctx) {
    ++finalizeCalls;
    finalizedCtx = ctx;
    std::free(ctx);
    if (lastCtx == ctx) lastCtx = nullptr;
    return ncclSuccess;
  }

  static ncclRma_t vtable() {
    ncclRma_t r{};
    r.name = "FakeRma";
    r.init = &Init;
    r.devices = &Devices;
    r.finalize = &Finalize;
    return r;
  }
};

int FakeRma::initCalls = 0;
int FakeRma::devicesCalls = 0;
int FakeRma::finalizeCalls = 0;
ncclResult_t FakeRma::initResult = ncclSuccess;
ncclResult_t FakeRma::devicesResult = ncclSuccess;
int FakeRma::ndev = 1;
void* FakeRma::lastCtx = nullptr;
void* FakeRma::finalizedCtx = nullptr;

class RmaPluginInitTest : public ::testing::Test {
 protected:
  // ncclComm is ~3.8 MB, so it is heap-allocated, never a stack fixture member.
  std::unique_ptr<ncclComm> comm_ = std::make_unique<ncclComm>();
  rmaPluginLib_t pluginLib_{};
  ncclRma_t rma_{};

  void SetUp() override {
    FakeRma::reset();
    rma_ = FakeRma::vtable();
    pluginLib_.ncclRma = &rma_;
    pluginLib_.state = ncclRmaPluginStateInitReady;
    pluginLib_.physDevs = 0;
    std::strncpy(pluginLib_.name, "FakeRma", MAX_STR_LEN - 1);
    comm_->commHash = 0xabcdu;
    comm_->rmaContext = nullptr;
  }

  void TearDown() override {
    // Reclaim the context only when the plugin never finalized it. Finalize()
    // nulls FakeRma::lastCtx as it frees, so keying cleanup off lastCtx (not
    // comm_->rmaContext) avoids a double-free if a regression finalizes the
    // context yet leaves comm_->rmaContext dangling, and still frees a context
    // that a regression cleared from the comm without finalizing.
    if (FakeRma::lastCtx) {
      std::free(FakeRma::lastCtx);
      FakeRma::lastCtx = nullptr;
    }
    comm_->rmaContext = nullptr;
    FakeRma::reset();
  }

  ncclResult_t runInit() { return ncclRmaPluginInit(comm_.get(), &pluginLib_); }
};

// Happy path: init() and devices() both succeed, so the plugin is enabled, its
// device count recorded, the context kept, and finalize() never runs.
TEST_F(RmaPluginInitTest, KeepsContextWhenDevicesSucceed) {
  FakeRma::ndev = 2;

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclRmaPluginStateEnabled);
  EXPECT_EQ(pluginLib_.physDevs, 2);
  EXPECT_EQ(FakeRma::initCalls, 1);
  EXPECT_EQ(FakeRma::devicesCalls, 1);
  EXPECT_EQ(FakeRma::finalizeCalls, 0);
  ASSERT_NE(comm_->rmaContext, nullptr);
  EXPECT_EQ(comm_->rmaContext, FakeRma::lastCtx);
}

// The fix: devices() error after a successful init() must finalize the context
// init() allocated and clear comm->rmaContext, rather than leak it.
TEST_F(RmaPluginInitTest, FinalizesWhenDevicesFailsAfterInit) {
  FakeRma::devicesResult = ncclSystemError;

  // ncclRmaPluginInit funnels every failure through its exit label, so it
  // reports ncclSuccess even when the plugin ends up disabled.
  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclRmaPluginStateDisabled);
  EXPECT_EQ(pluginLib_.physDevs, 0);
  EXPECT_EQ(FakeRma::initCalls, 1);
  EXPECT_EQ(FakeRma::devicesCalls, 1);
  EXPECT_EQ(FakeRma::finalizeCalls, 1);
  // finalize() actually ran (finalizedCtx moved off its sentinel). Finalize()
  // only nulls lastCtx when handed that exact pointer, so lastCtx == nullptr is
  // the proof it freed the context init() produced; the comm no longer holds a
  // dangling pointer to it either.
  EXPECT_NE(FakeRma::finalizedCtx, FakeRma::kNotCalled());
  EXPECT_EQ(comm_->rmaContext, nullptr);
  EXPECT_EQ(FakeRma::lastCtx, nullptr);
}

// Same cleanup when devices() succeeds but reports no adapters (ndev <= 0).
TEST_F(RmaPluginInitTest, FinalizesWhenDevicesReportsZero) {
  FakeRma::ndev = 0;
  FakeRma::devicesResult = ncclSuccess;

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclRmaPluginStateDisabled);
  EXPECT_EQ(pluginLib_.physDevs, 0);
  EXPECT_EQ(FakeRma::initCalls, 1);
  EXPECT_EQ(FakeRma::devicesCalls, 1);
  EXPECT_EQ(FakeRma::finalizeCalls, 1);
  EXPECT_EQ(comm_->rmaContext, nullptr);
  EXPECT_EQ(FakeRma::lastCtx, nullptr);
}

// A failed init() never produced a context (initCompleted stays false), so the
// fail label must not call finalize() on a pointer init() never set.
TEST_F(RmaPluginInitTest, DoesNotFinalizeAfterFailedInit) {
  FakeRma::initResult = ncclSystemError;

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclRmaPluginStateDisabled);
  EXPECT_EQ(pluginLib_.physDevs, 0);
  EXPECT_EQ(FakeRma::initCalls, 1);
  EXPECT_EQ(FakeRma::devicesCalls, 0);
  EXPECT_EQ(FakeRma::finalizeCalls, 0);
  EXPECT_EQ(FakeRma::finalizedCtx, FakeRma::kNotCalled());
  EXPECT_EQ(comm_->rmaContext, nullptr);
}

// A plugin already enabled by an earlier comm: init() still runs to set this
// comm's context, but devices() is probed only on the first init, so the
// recorded device count is left untouched and nothing is finalized.
TEST_F(RmaPluginInitTest, AlreadyEnabled_ReinitsContextButSkipsDevices) {
  pluginLib_.state = ncclRmaPluginStateEnabled;
  pluginLib_.physDevs = 5;  // discovered on the first comm; must survive re-init

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclRmaPluginStateEnabled);
  EXPECT_EQ(pluginLib_.physDevs, 5);
  EXPECT_EQ(FakeRma::initCalls, 1);
  EXPECT_EQ(FakeRma::devicesCalls, 0);
  EXPECT_EQ(FakeRma::finalizeCalls, 0);
  ASSERT_NE(comm_->rmaContext, nullptr);
  EXPECT_EQ(comm_->rmaContext, FakeRma::lastCtx);
}

// Re-init of an already-enabled plugin whose init() now fails: initCompleted is
// false on this path too, so the fail label must not finalize.
TEST_F(RmaPluginInitTest, AlreadyEnabled_InitFails_DoesNotFinalize) {
  pluginLib_.state = ncclRmaPluginStateEnabled;
  pluginLib_.physDevs = 5;
  FakeRma::initResult = ncclSystemError;

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclRmaPluginStateDisabled);
  EXPECT_EQ(pluginLib_.physDevs, 0);
  EXPECT_EQ(FakeRma::initCalls, 1);
  EXPECT_EQ(FakeRma::finalizeCalls, 0);
  EXPECT_EQ(comm_->rmaContext, nullptr);
}

// Both guards carry a `&& pluginLib->ncclRma` term: a null vtable skips init and
// devices entirely and the plugin is enabled without touching the fakes.
TEST_F(RmaPluginInitTest, NullVtable_EnablesWithoutCallingIntoPlugin) {
  pluginLib_.ncclRma = nullptr;

  ASSERT_EQ(runInit(), ncclSuccess);
  EXPECT_EQ(pluginLib_.state, ncclRmaPluginStateEnabled);
  EXPECT_EQ(FakeRma::initCalls, 0);
  EXPECT_EQ(FakeRma::devicesCalls, 0);
  EXPECT_EQ(FakeRma::finalizeCalls, 0);
  EXPECT_EQ(comm_->rmaContext, nullptr);
}

// The internal backends initPluginLibsOnceFunc puts at the end of pluginLibs, socket last (no
// external, GIN or NET-plugin RMA library loads here).
class RmaInternalBackendTest : public ::testing::Test {
 protected:
  void TearDown() override {
    ResetEnvFakes();
    g_rcclUseAinicValue = false;
    memset(pluginLibs, 0, sizeof(pluginLibs));
    pluginCount = 0;
  }

  std::vector<const ncclRma_t*> Internal(const char* net, bool ainic, const char* netPlugin = nullptr,
                                         int64_t multiSegment = 0, const char* ibDisable = nullptr) {
    if (ibDisable) {
      SetMicroEnv("NCCL_IB_DISABLE", ibDisable);
    } else {
      SetMicroEnvAbsent("NCCL_IB_DISABLE");
    }
    if (net) {
      SetMicroEnv("NCCL_NET", net);
    } else {
      SetMicroEnvAbsent("NCCL_NET");
    }
    if (netPlugin) {
      SetMicroEnv("NCCL_NET_PLUGIN", netPlugin);
    } else {
      SetMicroEnvAbsent("NCCL_NET_PLUGIN");
    }
    SetMicroEnv("NCCL_RMA_PLUGIN", "none");
    g_rcclUseAinicValue = ainic;
    ScopedHook<int64_t(const char*, int64_t)> param(g_loadParam,
                                                    ParamOverride({{"MULTI_SEGMENT_REGISTER", multiSegment}}));
    initPluginLibsOnceFunc();
    // With NCCL_RMA_PLUGIN=none and no GIN or NET plugin library, every entry is internal.
    std::vector<const ncclRma_t*> out;
    for (int i = 0; i < pluginCount; i++) out.push_back(pluginLibs[i].ncclRma);
    return out;
  }
  // IB-CAST first, the generic IB backend as its fallback, then socket.
  const std::vector<const ncclRma_t*> kCast{&IbCastRmaIbProxy, &ncclRmaIbProxy, &ncclRmaSocketProxy};
  const std::vector<const ncclRma_t*> kIb{&ncclRmaIbProxy, &ncclRmaSocketProxy};
  // RCCL: IB-MSEG's RMA backend in the generic IB slot.
  const std::vector<const ncclRma_t*> kMseg{&IbMsegRmaIbProxy, &ncclRmaSocketProxy};
  // RCCL: sockets only, with no IB-family backend registered ahead of it.
  const std::vector<const ncclRma_t*> kSocket{&ncclRmaSocketProxy};
};

// The data path picks IB-CAST on an AINIC host with NCCL_NET unset (plugin/net.cc), and
// the generic IB backend is not AINIC-aware, so RMA (and GIN over it) takes IB-CAST too.
TEST_F(RmaInternalBackendTest, NetUnsetOnAinicIsIbCast) {
  EXPECT_EQ(Internal(nullptr, /*ainic=*/true), kCast);
}

TEST_F(RmaInternalBackendTest, NetUnsetWithoutAinicIsIb) {
  EXPECT_EQ(Internal(nullptr, /*ainic=*/false), kIb);
}

TEST_F(RmaInternalBackendTest, NetIbCastIsIbCast) {
  EXPECT_EQ(Internal("IB-CAST", /*ainic=*/false), kCast);
}

// An explicit NCCL_NET=IB keeps the generic backend, on AINIC hosts too.
TEST_F(RmaInternalBackendTest, NetIbOnAinicStaysIb) {
  EXPECT_EQ(Internal("IB", /*ainic=*/true), kIb);
}

// ROCM-IB selects the IB-CAST NET plugin (include/net.h), so RMA takes IB-CAST too.
TEST_F(RmaInternalBackendTest, NetRocmIbIsIbCast) {
  EXPECT_EQ(Internal("ROCM-IB", /*ainic=*/true), kCast);
}

// An external NET plugin keeps plugin/net.cc's internal slot on the generic IB plugin, and RMA
// follows it; "none" and an empty value only opt out of external plugins.
TEST_F(RmaInternalBackendTest, ExternalNetPluginOnAinicIsIb) {
  EXPECT_EQ(Internal(nullptr, /*ainic=*/true, "libnccl-net-ext.so"), kIb);
  EXPECT_EQ(Internal("IB-CAST", /*ainic=*/true, "libnccl-net-ext.so"), kIb);
}

TEST_F(RmaInternalBackendTest, NetPluginNoneOrEmptyOnAinicIsIbCast) {
  EXPECT_EQ(Internal(nullptr, /*ainic=*/true, "none"), kCast);
  EXPECT_EQ(Internal(nullptr, /*ainic=*/true, ""), kCast);
}

// NCCL_MULTI_SEGMENT_REGISTER=1 or NCCL_NET=IB-MSEG puts IB-MSEG's RMA backend in the generic IB slot.
TEST_F(RmaInternalBackendTest, MultiSegmentRegisterPicksTheForkBackend) {
  EXPECT_EQ(Internal(nullptr, /*ainic=*/false, nullptr, 0), kIb);
  EXPECT_EQ(Internal(nullptr, /*ainic=*/false, nullptr, 1), kMseg);
  EXPECT_EQ(Internal("IB", /*ainic=*/false, nullptr, 1), kMseg);
  EXPECT_EQ(Internal("IB-MSEG", /*ainic=*/false, nullptr, 0), kMseg);
}

// IB-CAST's own RMA backend leads whenever the internal NET plugin is IB-CAST (raw NCCL_NET=IB-CAST, ROCM-IB
// or AINIC autodetect), so the switch leaves it in front of the generic IB fallback.
TEST_F(RmaInternalBackendTest, MultiSegmentRegisterKeepsTheIbCastBackend) {
  EXPECT_EQ(Internal("IB-CAST", /*ainic=*/false, nullptr, 1), kCast);
  EXPECT_EQ(Internal("ROCM-IB", /*ainic=*/true, nullptr, 1), kCast);
  EXPECT_EQ(Internal(nullptr, /*ainic=*/true, nullptr, 1), kCast);
}

// NCCL_NET=Socket selects the sockets NET plugin, so no IB-family RMA backend is registered ahead of RMA/Socket
// (which would otherwise be reached only after a failed IB init), on AINIC hosts too.
TEST_F(RmaInternalBackendTest, NetSocketRegistersOnlySocketRma) {
  EXPECT_EQ(Internal("Socket", /*ainic=*/false), kSocket);
  EXPECT_EQ(pluginInternalCount, 1);
  EXPECT_EQ(Internal("socket", /*ainic=*/true), kSocket);
  EXPECT_EQ(Internal("Socket", /*ainic=*/false, nullptr, 1), kSocket);  // MULTI_SEGMENT_REGISTER does not bring IB back
}

// NCCL_IB_DISABLE=1 makes every IB-family init fail (net_ib/init.cc), so only RMA/Socket is registered.
TEST_F(RmaInternalBackendTest, IbDisableRegistersOnlySocketRma) {
  EXPECT_EQ(Internal(nullptr, /*ainic=*/false, nullptr, 0, "1"), kSocket);
  EXPECT_EQ(pluginInternalCount, 1);
  EXPECT_EQ(Internal(nullptr, /*ainic=*/true, nullptr, 0, "1"), kSocket);
  EXPECT_EQ(Internal("IB-CAST", /*ainic=*/true, nullptr, 0, "1"), kSocket);
}

// The IB inits treat any non-zero NCCL_IB_DISABLE as disabled, so socket-only selection must too.
TEST_F(RmaInternalBackendTest, IbDisableAnyNonZeroValueRegistersOnlySocketRma) {
  EXPECT_EQ(Internal(nullptr, /*ainic=*/false, nullptr, 0, "2"), kSocket);
  EXPECT_EQ(Internal(nullptr, /*ainic=*/true, nullptr, 0, "0x10"), kSocket);
}

TEST_F(RmaInternalBackendTest, IbDisableZeroKeepsTheIbBackends) {
  EXPECT_EQ(Internal(nullptr, /*ainic=*/false, nullptr, 0, "0"), kIb);
  EXPECT_EQ(pluginInternalCount, 2);
  EXPECT_EQ(Internal(nullptr, /*ainic=*/true, nullptr, 0, "0"), kCast);
  EXPECT_EQ(pluginInternalCount, 3);
}

// An external NET plugin keeps the generic IB backend as the internal fallback, as for the other NET choices.
TEST_F(RmaInternalBackendTest, ExternalNetPluginOverridesSocketOnly) {
  EXPECT_EQ(Internal("Socket", /*ainic=*/false, "libnccl-net-ext.so"), kIb);
  EXPECT_EQ(Internal(nullptr, /*ainic=*/false, "libnccl-net-ext.so", 0, "1"), kIb);
}

// ncclRmaPluginLoad probes the RMA API versions newest first and keeps the first symbol the library exports.
class RmaPluginLoadTest : public ::testing::Test {
 protected:
  ncclRma_t vtables_[kNewestRmaVersion + 1] = {};
  rmaPluginLib_t lib_{};

  void SetUp() override {
    ResetLoaderSeams();
    g_rmaLib = reinterpret_cast<void*>(0x4a1);
    std::strncpy(lib_.name, "libfake-rma.so", MAX_STR_LEN - 1);
    lib_.state = ncclRmaPluginStateLoadReady;
  }
  void TearDown() override { ResetLoaderSeams(); }

  static void ResetLoaderSeams() {
    for (ncclRma_t*& e : g_rmaExports) {
      e = nullptr;
    }
    g_rmaProbes.clear();
    g_rmaLib = nullptr;
    g_rmaLibCloses = 0;
  }

  void Export(int version) { g_rmaExports[version] = &vtables_[version]; }
  ncclResult_t Load() { return ncclRmaPluginLoad(&lib_); }
};

TEST_F(RmaPluginLoadTest, PrefersV17WhenEveryVersionIsExported) {
  for (int v = kOldestRmaVersion; v <= kNewestRmaVersion; v++) {
    Export(v);
  }
  ASSERT_EQ(ncclSuccess, Load());
  EXPECT_EQ(&vtables_[17], lib_.ncclRma);
  EXPECT_EQ(17, lib_.version);
  EXPECT_EQ(ncclRmaPluginStateInitReady, lib_.state);
  EXPECT_EQ(g_rmaProbes, std::vector<int>{17});
}

TEST_F(RmaPluginLoadTest, FallsBackOneVersionAtATime) {
  for (int newest = kNewestRmaVersion - 1; newest >= kOldestRmaVersion; newest--) {
    SCOPED_TRACE(newest);
    ResetLoaderSeams();
    g_rmaLib = reinterpret_cast<void*>(0x4a1);
    lib_.dlHandle = nullptr;
    lib_.state = ncclRmaPluginStateLoadReady;
    for (int v = kOldestRmaVersion; v <= newest; v++) {
      Export(v);
    }
    ASSERT_EQ(ncclSuccess, Load());
    EXPECT_EQ(&vtables_[newest], lib_.ncclRma);
    EXPECT_EQ(newest, lib_.version);
    EXPECT_EQ(ncclRmaPluginStateInitReady, lib_.state);
    std::vector<int> probes;
    for (int v = kNewestRmaVersion; v >= newest; v--) {
      probes.push_back(v);
    }
    EXPECT_EQ(g_rmaProbes, probes);
  }
}

TEST_F(RmaPluginLoadTest, FailsAndClosesTheLibraryWhenNoVersionIsExported) {
  ASSERT_EQ(ncclSuccess, Load());
  EXPECT_EQ(nullptr, lib_.ncclRma);
  EXPECT_EQ(nullptr, lib_.dlHandle);
  EXPECT_EQ(0, lib_.version);
  EXPECT_EQ(ncclRmaPluginStateLoadFailed, lib_.state);
  EXPECT_EQ(1, g_rmaLibCloses);
  EXPECT_EQ(g_rmaProbes, (std::vector<int>{17, 16, 15, 14, 13}));
}

}  // namespace
