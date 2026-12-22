/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/gin/gin_host.cc -- every function in the file
// (AICOMRCCL-2642). Each suite is named GinHost<EntryPoint>Microtest after the
// entry point it covers and is introduced by its own banner comment below; the
// suites are not listed here, so there is one place to keep current rather than
// a copy of the file's own table of contents.
//
// This TU #includes the hipified gin_host.cc (GIN_HOST_CC_PATH) so file-scope
// helpers and ncclGinProgress are reachable. No GPU, no librccl.so, no network.

#include <gtest/gtest.h>
#include <gtest/gtest-spi.h>

#include <fcntl.h>
#include <sched.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "nccl.h"
#include "comm.h"
#include "graph.h"
#include "nccl_device/core.h"
#include "plugin/nccl_net.h"
#include "gin/gin_host.h"

#include "JoinThreadsOnExit.h"
#include "ScopeExit.h"
#include "ScriptedFailure.h"
#include "WaitUntil.h"
#include "fakes/bootstrap_stubs.h"
#include "fakes/nccl_device_core_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/os_fakes.h"
#include "fakes/rccl_mseg_fakes.h"
#include "fakes/topo_stubs.h"

// Link seam for src/nccl_device/gin_barrier.cc, which ncclGinDevCommSetup calls to
// size each of NCCL's own GIN barrier requirements for the backend it is trying.
// Production asks devCompat how many signals one barrier takes on that backend;
// the seam records what it was handed and charges g_ginSignalsPerBarrier per barrier.
struct GinBarrierSizeCall {
  const ncclGinBackendState* backend;
  const ncclDevCommCompat* devCompat;
  const ncclGinBarrierReq* barrierReq;
};
std::vector<GinBarrierSizeCall> g_ginBarrierSizeCalls;
int g_ginSignalsPerBarrier = 0;
ncclResult_t g_ginBarrierSizeResult = ncclSuccess;

namespace {

int g_nLocalGinDevs = 1;
constexpr int kFirstLocalGinDev = 7;  // the node's GIN devices are 7, 8, ...
int g_peerGinCommCount = -1;  // -1: AllGather is a no-op copy; else fill other ranks
int g_peerGinCommCountRanks = 2;  // ranks the AllGather fake fills when g_peerGinCommCount >= 0
int64_t g_paramGinType = -1;
int g_railStride = 1;  // stride reported by the ncclTeamRail fake
int g_railNRanks = 1;
ScriptedFailure g_failTopoGetLocalGinDevs;
ScriptedFailure g_failBootstrapAllGather;
int g_topoGetLocalGinDevsCalls = 0;
int g_bootstrapAllGatherCalls = 0;

// Behaviour installed on topo_stubs.cc's g_ncclTopoGetLocalGinDevs seam:
// ncclGinConnectOnce sizes its connections from the device count this writes,
// and the test needs to say both "this call fails" and "the node has N devices".
ncclResult_t LocalGinDevs(struct ncclComm*, int* localGinDevs, int* localGinCount) {
  ncclResult_t ret = g_failTopoGetLocalGinDevs.at(++g_topoGetLocalGinDevsCalls);
  if (ret != ncclSuccess) return ret;
  if (localGinCount) *localGinCount = g_nLocalGinDevs;
  if (localGinDevs) {
    // Device numbers deliberately not equal to their index, so a connection that
    // indexes the plugin by commIdx instead of by localGinDevs[] is visible.
    for (int i = 0; i < g_nLocalGinDevs; i++) localGinDevs[i] = kFirstLocalGinDev + i;
  }
  return ncclSuccess;
}

// Behaviour installed on bootstrap_stubs.cc's g_bootstrapAllGather seam:
// ncclGinConnectOnce's only AllGather exchanges the per-rank GIN connection
// count, and the test needs to say both "this call fails" and "the peers
// reported N".
ncclResult_t GinCommCountAllGather(void*, void* allData, int size) {
  ncclResult_t ret = g_failBootstrapAllGather.at(++g_bootstrapAllGatherCalls);
  if (ret != ncclSuccess) return ret;
  if (g_peerGinCommCount >= 0 && size == static_cast<int>(sizeof(int))) {
    int* counts = static_cast<int*>(allData);
    // The local rank has already written its own (nonzero) slot; every other
    // rank in the job reports g_peerGinCommCount.
    for (int r = 0; r < g_peerGinCommCountRanks; r++) {
      if (counts[r] == 0) counts[r] = g_peerGinCommCount;
    }
  }
  return ncclSuccess;
}

// Every fixture calls this from SetUp: the knobs are file-scope, so a test that
// moves one would otherwise reach the next fixture in the same binary.
void ResetGinHostGlobals() {
  g_ginBarrierSizeCalls.clear();
  g_ginSignalsPerBarrier = 0;
  g_ginBarrierSizeResult = ncclSuccess;
  g_nLocalGinDevs = 1;
  g_peerGinCommCount = -1;
  g_peerGinCommCountRanks = 2;
  g_paramGinType = -1;
  g_railStride = 1;
  g_railNRanks = 1;
  g_failTopoGetLocalGinDevs = {};
  g_failBootstrapAllGather = {};
  g_topoGetLocalGinDevsCalls = 0;
  g_bootstrapAllGatherCalls = 0;
  // bootstrap_stubs.cc owns the symbol and defaults it to fail-loud, so the
  // behaviour the GIN connection-count exchange needs is installed here rather
  // than defined again in this TU.
  g_bootstrapAllGather = GinCommCountAllGather;
  // Same for topo_stubs.cc's GIN device query: it owns src/graph/topo.cc and
  // defaults this to fail-loud, since this is the only binary that reaches it.
  ResetTopoStubs();
  g_ncclTopoGetLocalGinDevs = LocalGinDevs;
  // Same for the team accessors nccl_device_core_fakes.cc owns. Its world-team
  // default already describes this comm, but its rail default is the zero team
  // ("no rail"), and gin_host.cc reads the rail stride on every setup.
  ResetNcclDeviceCoreFakes();
  g_ncclTeamRail = [](ncclComm_t) { return ncclTeam_t{g_railNRanks, 0, g_railStride}; };
}

}  // namespace

// An external with no owning fakes file (rcclGinProxySetMultiSeg below is another): NCCL_PARAM(GinType) in
// src/transport/net_ib/gin.cc, whose only fakes file today (transport_net_ib_fakes.cc)
// is named for a different TU in that directory. The production declaration IS visible
// -- gin/gin_host.h:63, included above -- so a signature change upstream makes this
// definition an unrelated overload and the real symbol goes undefined at link. That is
// the same guarantee ASSERT_HOOK_MATCHES_PROD gives the std::function seams in fakes/,
// which is why it does not need one.
int64_t ncclParamGinType() { return g_paramGinType; }

// src/gin/gin_anvil_reach.cc has its own binary (rccl-UnitTestsMicroGinAnvilReach). gin_host.cc's
// splitShare check reads it, and GinHostSplitShareTest (gin-host-finalize-test.cc) covers that
// check, so no rank opts in here.
bool ginAnvilUseFabricMem(struct ncclComm*) { return false; }

// The os_fakes.cc affinity seams (src/os/linux.cc) do double duty here.
// ncclOsCpuCount is the first thing every progress thread calls and the progress
// loop has no counter of its own while writePending is set, so
// g_ncclOsCpuCountCalls is how a test proves a worker started; and its return
// value selects the pin branch -- 0 (the default) makes the thread skip the pin,
// non-zero makes it apply ginState->cpuAffinity into g_ncclOsSetAffinityMasks.

#include "fakes/param_redirect.h"

#include GIN_HOST_CC_PATH

// The rcclGinProxySetMultiSeg link seam (src/gin/gin_host_proxy.cc): the flag set on each coll comm.
static std::map<void*, bool> g_rcclGinProxyMultiSeg;
void rcclGinProxySetMultiSeg(void* collComm, bool multiSeg) { g_rcclGinProxyMultiSeg[collComm] = multiSeg; }

// The ncclGinBarrierSizeRequirement link seam (defined below, after gin_host.cc).
ncclResult_t ncclGinBarrierSizeRequirement(struct ncclComm*, struct ncclGinBackendState const* backend,
                                           struct ncclDevCommCompat const* devCompat,
                                           struct ncclGinBarrierReq const* barrierReq) {
  g_ginBarrierSizeCalls.push_back({backend, devCompat, barrierReq});
  if (g_ginBarrierSizeResult != ncclSuccess) {
    return g_ginBarrierSizeResult;
  }
  barrierReq->req->ginSignalCount = barrierReq->nBarriers * g_ginSignalsPerBarrier;
  return ncclSuccess;
}

namespace {

struct FakeGin;

// The opaque handles production threads back into the plugin: the per-comm
// instance (ginInstance), the listen comm, the coll comm and the GIN context.
// Each one carries the fake it came from and the role it was handed out for, so
// a handle that arrives at the wrong entry point fails the test instead of
// being accepted silently.
struct FakeHandle {
  enum class Role { Instance, ListenComm, CollComm, GinCtx };
  FakeHandle() = default;
  FakeHandle(FakeGin* f, Role r) : fake(f), role(r) {}
  FakeGin* fake = nullptr;
  Role role = Role::Instance;
};

// The plugin's ginCtx: a tagged handle in its own right, plus the per-context
// state a test reads back.
struct FakeSlot : FakeHandle {
  int idx = 0;
  std::atomic<int> progressCalls{0};
  ncclResult_t progressResult = ncclSuccess;
  ncclNetDeviceHandle_t handle{};
};

// Which half of the plugin's createContext contract to violate. Production
// rejects each of these separately, so one enumerator per `||` arm.
enum class BadContext { None, NullGinCtx, NullDevHandle, NullHandle };

struct RegMrCall {
  void* collComm;
  void* address;
  size_t size;
  int memType;
  uint64_t mrFlags;
};

struct RegMrDmaBufCall {
  void* collComm;
  uint64_t offset;
  int fd;
};

struct FakeGin {
  int ndev = 1;
  bool needsProxyProgress = true;
  // What createContext reports as the context's device type. A knob rather than a
  // constant so a test can tell the published value apart from both the zero
  // default and whatever the other connections report.
  ncclNetDeviceType contextNetDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  std::atomic<int> totalProgressCalls{0};
  std::atomic<int> destroyCalls{0};

  ScriptedFailure failDevices;
  ScriptedFailure failListen;
  ScriptedFailure failGetProperties;
  ScriptedFailure failConnect;
  ScriptedFailure failCreateContext;
  ScriptedFailure failDestroyContext;
  ScriptedFailure failCloseColl;
  ScriptedFailure failCloseListen;
  ScriptedFailure failRegMrSym;
  ScriptedFailure failDeregMrSym;
  ScriptedFailure failQueryLastError;

  int devicesCalls = 0;
  int listenCalls = 0;
  int getPropertiesCalls = 0;
  int connectCalls = 0;
  int createContextCalls = 0;
  int closeCollCalls = 0;
  int closeListenCalls = 0;
  int queryCalls = 0;

  // Team arguments of the last connect(), to check the strided-team math.
  // The GIN device each listen / getProperties was made on, and the properties
  // slot each connection was given, in call order.
  std::vector<int> listenDevs;
  std::vector<int> getPropertiesDevs;
  std::vector<ncclNetProperties_t*> getPropertiesProps;
  int lastConnectNRanks = -1;
  int lastConnectRank = -1;
  // The handle pointers of the last connect, in team-rank order. Production
  // builds them from each team rank's *world* rank, so the gaps between them are
  // what tells a strided team apart from a contiguous one.
  std::vector<char*> lastConnectHandles;
  // Every ginConfig handed to createContext, in call order.
  std::vector<ncclGinConfig_t> createdConfigs;
  // Each config's peerArray, copied: production frees it once setup returns.
  std::vector<std::vector<int>> createdPeerArrays;
  // The multi-segment RMA flag set on each createContext's coll comm.
  std::vector<bool> createdMultiSeg;
  // The abortFlag of every connect, in call order.
  std::vector<volatile uint32_t*> connectAbortFlags;
  BadContext badContext = BadContext::None;

  std::vector<RegMrCall> regMrCalls;
  std::vector<RegMrDmaBufCall> regMrDmaBufCalls;  // also counted in regMrCalls
  std::vector<std::pair<void*, void*>> deregMrCalls;  // (collComm, mhandle)
  bool regMrSymReturnsNullWindow = false;
  // Call number (1-based) whose queryLastError reports an error. 0: none.
  int queryErrorOnCall = 0;
  // Nonzero: ginProgress spins until cleared. Lets a test hold a worker inside
  // the call so HostFinalize's join is observable (the post-join memset of
  // ginState would otherwise stop progress even if the join were deleted).
  std::atomic<int> holdProgress{0};
  std::atomic<int> progressHolders{0};
  std::vector<std::unique_ptr<FakeSlot>> slots;
  std::vector<void*> destroyed;

  // --- the handles this fake hands out --------------------------------------
  // The instance and listen comm are single objects (production keeps one of
  // each per backend); coll comms are per connection, created on demand so a
  // test that fills ginComms[] by hand uses the same tagged handles connect()
  // would have returned.
  FakeHandle instanceHandle{this, FakeHandle::Role::Instance};
  FakeHandle listenHandle{this, FakeHandle::Role::ListenComm};
  std::vector<std::unique_ptr<FakeHandle>> collHandles;

  void* collCommHandle(int index) {
    while (static_cast<int>(collHandles.size()) <= index) {
      collHandles.emplace_back(new FakeHandle(this, FakeHandle::Role::CollComm));
    }
    return collHandles[index].get();
  }

  FakeSlot* addSlot() {
    std::unique_ptr<FakeSlot> slot(new FakeSlot());
    slot->fake = this;
    slot->role = FakeHandle::Role::GinCtx;
    slot->idx = static_cast<int>(slots.size());
    FakeSlot* raw = slot.get();
    slots.push_back(std::move(slot));
    return raw;
  }

  // The vtable's devices() and getProperties() are handed no handle at all, so
  // those two -- and only those two -- recover the fake from here. Every other
  // entry point recovers it from the handle production passed back.
  static FakeGin*& handlelessInstance() {
    static FakeGin* p = nullptr;
    return p;
  }
  static void setCurrent(FakeGin* p) { handlelessInstance() = p; }

  // --- test-facing behaviour: the logic lives here, in member functions ------
  ncclResult_t devices(int* ndevOut) {
    ++devicesCalls;
    if (ndevOut) *ndevOut = ndev;
    return failDevices.at(devicesCalls);
  }
  // A plugin that fails hands back no listenComm, so production's fail path sees
  // the NULL slot and skips closeListen for it.
  ncclResult_t listen(int dev, void** listenComm) {
    ++listenCalls;
    listenDevs.push_back(dev);
    ncclResult_t ret = failListen.at(listenCalls);
    if (ret == ncclSuccess) *listenComm = &listenHandle;
    return ret;
  }
  ncclResult_t getProperties(int dev, ncclNetProperties_t* props) {
    ++getPropertiesCalls;
    getPropertiesDevs.push_back(dev);
    getPropertiesProps.push_back(props);
    if (props) std::memset(props, 0, sizeof(*props));
    return failGetProperties.at(getPropertiesCalls);
  }
  ncclResult_t connect(void** handles, int nRanks, int rank, void** collComm) {
    ++connectCalls;
    lastConnectNRanks = nRanks;
    lastConnectRank = rank;
    lastConnectHandles.assign(reinterpret_cast<char**>(handles), reinterpret_cast<char**>(handles) + nRanks);
    ncclResult_t ret = failConnect.at(connectCalls);
    // One handle per connection, so a later call can be traced to the
    // connection it was made on.
    if (ret == ncclSuccess) *collComm = collCommHandle(connectCalls - 1);
    return ret;
  }
  ncclResult_t closeListen() {
    ++closeListenCalls;
    return failCloseListen.at(closeListenCalls);
  }
  ncclResult_t closeColl() {
    ++closeCollCalls;
    return failCloseColl.at(closeCollCalls);
  }

  ncclResult_t createContext(ncclGinConfig_t* config, void** ginCtx, ncclNetDeviceHandle_t** devHandle) {
    ++createContextCalls;
    if (config) {
      createdConfigs.push_back(*config);
      createdPeerArrays.emplace_back(config->peerArray,
                                     config->peerArray + (config->peerArray ? config->peerArrayCount : 0));
    }
    ncclResult_t ret = failCreateContext.at(createContextCalls);
    if (ret != ncclSuccess) return ret;
    FakeSlot* slot = addSlot();
    slot->handle.netDeviceType = contextNetDeviceType;
    slot->handle.handle = badContext == BadContext::NullHandle ? nullptr : slot;
    slot->handle.needsProxyProgress = needsProxyProgress ? 1 : 0;
    *devHandle = badContext == BadContext::NullDevHandle ? nullptr : &slot->handle;
    *ginCtx = badContext == BadContext::NullGinCtx ? nullptr : static_cast<FakeHandle*>(slot);
    return ncclSuccess;
  }

  ncclResult_t destroyContext(void* ginCtx) {
    ++destroyCalls;
    destroyed.push_back(ginCtx);
    return failDestroyContext.at(destroyCalls);
  }

  ncclResult_t regMrSym(void* collComm, void* address, size_t size, int memType, uint64_t mrFlags,
                        void** mhandle, void** ginHandle) {
    regMrCalls.push_back(RegMrCall{collComm, address, size, memType, mrFlags});
    const int callNumber = static_cast<int>(regMrCalls.size());
    ncclResult_t ret = failRegMrSym.at(callNumber);
    if (ret != ncclSuccess) return ret;
    // Distinct per call so a test can tell the slots apart.
    if (mhandle) {
      *mhandle = regMrSymReturnsNullWindow ? nullptr
                                           : reinterpret_cast<void*>(0x1000 + (uintptr_t)callNumber);
    }
    if (ginHandle) *ginHandle = reinterpret_cast<void*>(0x2000 + (uintptr_t)callNumber);
    return ncclSuccess;
  }

  // Records the fd and offset, then registers like regMrSym so the handles stay distinct per call.
  ncclResult_t regMrSymDmaBuf(void* collComm, void* address, size_t size, int memType, uint64_t offset, int fd,
                              uint64_t mrFlags, void** mhandle, void** ginHandle) {
    regMrDmaBufCalls.push_back(RegMrDmaBufCall{collComm, offset, fd});
    return regMrSym(collComm, address, size, memType, mrFlags, mhandle, ginHandle);
  }

  ncclResult_t deregMrSym(void* collComm, void* mhandle) {
    deregMrCalls.emplace_back(collComm, mhandle);
    return failDeregMrSym.at(static_cast<int>(deregMrCalls.size()));
  }

  ncclResult_t progress(FakeSlot* slot) {
    if (holdProgress.load(std::memory_order_acquire) != 0) {
      progressHolders.fetch_add(1, std::memory_order_release);
      while (holdProgress.load(std::memory_order_acquire) != 0) {
        std::this_thread::yield();
      }
      progressHolders.fetch_sub(1, std::memory_order_release);
    }
    slot->progressCalls.fetch_add(1);
    totalProgressCalls.fetch_add(1);
    return slot->progressResult;
  }

  ncclResult_t queryLastError(bool* hasError) {
    ++queryCalls;
    // A plugin that fails the query reports nothing, so the out-parameter is
    // left as production set it -- otherwise the fake, not production, would be
    // what clears it.
    ncclResult_t ret = failQueryLastError.at(queryCalls);
    if (ret != ncclSuccess) return ret;
    if (hasError) *hasError = (queryErrorOnCall != 0 && queryCalls == queryErrorOnCall);
    return ncclSuccess;
  }

  // --- handle recovery ------------------------------------------------------
  // A handle that reaches an entry point it was not handed out for is a
  // production bug the fake must not paper over, so the tag is checked on every
  // recovery.
  static FakeGin* fakeFrom(void* h, FakeHandle::Role want) {
    auto* handle = static_cast<FakeHandle*>(h);
    if (handle == nullptr) {
      ADD_FAILURE() << "GIN plugin entry point called with a null handle";
      return handlelessInstance();
    }
    EXPECT_EQ(static_cast<int>(want), static_cast<int>(handle->role))
        << "GIN handle passed to the wrong plugin entry point";
    return handle->fake;
  }
  static FakeSlot* slotFrom(void* ginCtx) {
    fakeFrom(ginCtx, FakeHandle::Role::GinCtx);
    return static_cast<FakeSlot*>(static_cast<FakeHandle*>(ginCtx));
  }

  // --- vtable-facing adapters: recover + forward, no logic ------------------
  static ncclResult_t Devices(int* ndev) { return handlelessInstance()->devices(ndev); }
  static ncclResult_t GetProperties(int dev, ncclNetProperties_t* props) {
    return handlelessInstance()->getProperties(dev, props);
  }
  static ncclResult_t Listen(void* ctx, int dev, void*, void** listenComm) {
    return fakeFrom(ctx, FakeHandle::Role::Instance)->listen(dev, listenComm);
  }
  static ncclResult_t Connect(void* ctx, void** handles, int nRanks, int rank, void* listenComm, void** collComm,
                              volatile uint32_t* abortFlag) {
    fakeFrom(listenComm, FakeHandle::Role::ListenComm);
    fakeFrom(ctx, FakeHandle::Role::Instance)->connectAbortFlags.push_back(abortFlag);
    return fakeFrom(ctx, FakeHandle::Role::Instance)->connect(handles, nRanks, rank, collComm);
  }
  static ncclResult_t CloseListen(void* listenComm) {
    return fakeFrom(listenComm, FakeHandle::Role::ListenComm)->closeListen();
  }
  static ncclResult_t CloseColl(void* collComm) {
    return fakeFrom(collComm, FakeHandle::Role::CollComm)->closeColl();
  }
  static ncclResult_t CreateContext(void* collComm, ncclGinConfig_t* config, void** ginCtx,
                                    ncclNetDeviceHandle_t** devHandle) {
    FakeGin* fake = fakeFrom(collComm, FakeHandle::Role::CollComm);
    auto flag = g_rcclGinProxyMultiSeg.find(collComm);
    fake->createdMultiSeg.push_back(flag != g_rcclGinProxyMultiSeg.end() && flag->second);
    return fake->createContext(config, ginCtx, devHandle);
  }
  static ncclResult_t DestroyContext(void* ginCtx) {
    return fakeFrom(ginCtx, FakeHandle::Role::GinCtx)->destroyContext(ginCtx);
  }
  static ncclResult_t RegMrSym(void* collComm, void* address, size_t size, int memType, uint64_t mrFlags,
                               void** mhandle, void** ginHandle) {
    return fakeFrom(collComm, FakeHandle::Role::CollComm)
        ->regMrSym(collComm, address, size, memType, mrFlags, mhandle, ginHandle);
  }
  static ncclResult_t RegMrSymDmaBuf(void* collComm, void* address, size_t size, int memType, uint64_t offset,
                                     int fd, uint64_t mrFlags, void** mhandle, void** ginHandle) {
    return fakeFrom(collComm, FakeHandle::Role::CollComm)
        ->regMrSymDmaBuf(collComm, address, size, memType, offset, fd, mrFlags, mhandle, ginHandle);
  }
  static ncclResult_t DeregMrSym(void* collComm, void* mhandle) {
    return fakeFrom(collComm, FakeHandle::Role::CollComm)->deregMrSym(collComm, mhandle);
  }
  static ncclResult_t Progress(void* ginCtx) {
    return fakeFrom(ginCtx, FakeHandle::Role::GinCtx)->progress(slotFrom(ginCtx));
  }
  static ncclResult_t QueryLastError(void* ginCtx, bool* hasError) {
    return fakeFrom(ginCtx, FakeHandle::Role::GinCtx)->queryLastError(hasError);
  }

  ncclGin_t vtable() {
    ncclGin_t gin{};
    gin.name = "GinProxyNthreadsStub";
    gin.devices = &Devices;
    gin.listen = &Listen;
    gin.getProperties = &GetProperties;
    gin.connect = &Connect;
    gin.createContext = &CreateContext;
    gin.destroyContext = &DestroyContext;
    gin.closeColl = &CloseColl;
    gin.closeListen = &CloseListen;
    gin.ginProgress = &Progress;
    gin.queryLastError = &QueryLastError;
    gin.regMrSym = &RegMrSym;
    gin.deregMrSym = &DeregMrSym;
    return gin;
  }
};

class GinHostFixture : public ::testing::Test {
 protected:
  FakeGin fake_;
  ncclGin_t vtable_{};
  std::unique_ptr<ncclComm> comm_;
  std::unique_ptr<ncclSharedResources> sr_;
  int64_t nthreadsParam_ = 1;
  int64_t nconnParam_ = -2;

  ncclGinState* gin() { return &comm_->ginState; }
  ncclComm* comm() { return comm_.get(); }

  void SetUp() override {
    FakeGin::setCurrent(&fake_);
    vtable_ = fake_.vtable();
    ResetGinHostGlobals();
    ResetOsFakes();
    fake_.holdProgress.store(0);
    fake_.progressHolders.store(0);
    nthreadsParam_ = 1;
    nconnParam_ = -2;

    g_loadParam = [this](const char* env, int64_t deft) -> int64_t {
      if (std::strcmp(env, "GIN_PROXY_NTHREADS") == 0) return nthreadsParam_;
      if (std::strcmp(env, "GIN_NCONNECTIONS") == 0) return nconnParam_;
      if (std::strcmp(env, "GIN_ENABLE") == 0) return 1;
      return deft;
    };

    comm_ = std::make_unique<ncclComm>();
    sr_ = std::make_unique<ncclSharedResources>();
    sr_->owner = comm_.get();
    comm_->sharedRes = sr_.get();
    comm_->nRanks = 1;
    comm_->rank = 0;
    comm_->cudaDev = 0;
    comm_->symmetricSupport = true;
    comm_->globalGinSupport = NCCL_GIN_CONNECTION_FULL;
    comm_->contiguousRanksPerHost = 1;
    comm_->bootstrap = reinterpret_cast<void*>(0x1);
    comm_->config.trafficClass = NCCL_CONFIG_UNDEF_INT;

    auto* gs = gin();
    gs->supported = true;
    gs->connected = false;
    gs->numActiveBackends = 1;
    gs->ginConnectionType = NCCL_GIN_CONNECTION_FULL;
    gs->backends[0].ginType = NCCL_GIN_TYPE_PROXY;
    gs->backends[0].ncclGin = &vtable_;
    gs->backends[0].supportsStrongSignals = true;
    gs->backends[0].supportsVASignals = true;
    gs->backends[0].ginInstance = &fake_.instanceHandle;
  }

  void joinProgressThreads() {
    auto* gs = gin();
    gs->proxyThreadStopSignal.store(true);
    for (int t = 0; t < NCCL_GIN_MAX_CONNECTIONS; t++) {
      if (gs->thread[t].joinable()) gs->thread[t].join();
    }
  }

  void TearDown() override {
    fake_.holdProgress.store(0, std::memory_order_release);
    joinProgressThreads();
    FakeGin::setCurrent(nullptr);
    g_loadParam = [](const char*, int64_t deft) { return deft; };
  }

  ncclResult_t connectOnce() { return ncclGinConnectOnce(comm()); }

  ncclDevCommRequirements proxyReqs() {
    ncclDevCommRequirements r = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    r.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
    r.ginType = NCCL_GIN_TYPE_PROXY;
    r.ginContextCount = 1;
    r.ginSignalCount = 0;
    r.ginCounterCount = 0;
    r.ginStrongSignalsRequired = false;
    r.ginVaSignalsRequired = false;
    return r;
  }

  // A one-devComm progress list, built by hand and without worker threads.
  // Only the ncclGinProgress tests use this: they need a different
  // needsProxyProgress per connection, which the real setup path -- where the
  // plugin answers the same way for every context it creates -- cannot express.
  // Every other suite builds its list through ncclGinDevCommSetup.
  void attachProgressList(int ginCommCount, int proxyNthreads, const std::vector<int>& needsProxy) {
    auto* gs = gin();
    gs->proxyNthreads = proxyNthreads;
    gs->backends[0].ginCommCount = ginCommCount;
    fake_.slots.clear();

    auto* dc = static_cast<ncclGinStateDevComm*>(std::calloc(1, sizeof(ncclGinStateDevComm)));
    ASSERT_NE(nullptr, dc) << "calloc ncclGinStateDevComm";
    dc->backendIndex = 0;
    // The slot vector is how a test tells which context each ginProgress call
    // landed on.
    for (int i = 0; i < ginCommCount; i++) {
      FakeSlot* slot = fake_.addSlot();
      slot->handle.netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
      slot->handle.handle = slot;
      slot->handle.needsProxyProgress = (i < static_cast<int>(needsProxy.size()) && needsProxy[i]) ? 1 : 0;
      dc->devHandles[i] = &slot->handle;
      dc->ginCtx[i] = static_cast<FakeHandle*>(slot);
    }
    gs->devComms = dc;
  }

  void freeProgressList() {
    auto* gs = gin();
    while (gs->devComms) {
      auto* n = gs->devComms->next;
      std::free(gs->devComms);
      gs->devComms = n;
    }
  }
};

void stopProgress(ncclGinState* gs) { gs->proxyThreadStopSignal.store(true); }

// Test-spawned ncclGinProgress workers: they only leave the progress loop when
// the stop signal is raised, so that is the stop action their joiner needs.
JoinThreadsOnExit progressWorkers(ncclGinState* gs) {
  return JoinThreadsOnExit([gs] { stopProgress(gs); });
}

////////////////////////////////////////////////////////////////////////////////
// FakeGin's own contract -- the handles it hands out are tagged

class GinHostFakeHandleMicrotest : public GinHostFixture {};

// The point of tagging: every suite below trusts that a handle production
// threads to the wrong entry point is caught, so that detection is pinned here
// rather than assumed.
TEST_F(GinHostFakeHandleMicrotest, FakeGin_HandleDeliveredToTheWrongEntryPoint_FailsTheTest) {
  // EXPECT_NONFATAL_FAILURE's body may not name locals or fixture members, so
  // what it calls is staged in statics first.
  static ncclGin_t* plugin;
  static void* collComm;
  plugin = &vtable_;
  collComm = fake_.collCommHandle(0);

  EXPECT_NONFATAL_FAILURE(plugin->closeListen(collComm), "wrong plugin entry point");
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinConnectOnce -- GIN_PROXY_NTHREADS (NVIDIA/nccl#2279, AICOMRCCL-2017)

class GinHostProxyNthreadsMicrotest : public GinHostFixture {};

// Unset GIN_PROXY_NTHREADS → proxyNthreads and ginCommCount stay 1.
TEST_F(GinHostProxyNthreadsMicrotest, ConnectOnce_ProxyNthreadsUnset_UsesOneThreadAndOneConnection) {
  g_loadParam = [](const char* env, int64_t deft) -> int64_t {
    if (std::strcmp(env, "GIN_ENABLE") == 0) return 1;
    return deft;
  };
  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(1, gin()->proxyNthreads);
  EXPECT_EQ(1, gin()->backends[0].ginCommCount);
}

// GIN_PROXY_NTHREADS<=0 is treated as 1; no extra progress threads.
TEST_F(GinHostProxyNthreadsMicrotest, ConnectOnce_ProxyNthreadsNotPositive_UsesOneThread) {
  nthreadsParam_ = 0;
  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(1, gin()->proxyNthreads);

  gin()->connected = false;
  nthreadsParam_ = -3;
  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(1, gin()->proxyNthreads);
}

// GIN_PROXY_NTHREADS>4 is clamped to NCCL_GIN_MAX_CONNECTIONS (4).
TEST_F(GinHostProxyNthreadsMicrotest, ConnectOnce_ProxyNthreadsAboveMax_ClampsToMaxConnections) {
  nthreadsParam_ = 100;
  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(NCCL_GIN_MAX_CONNECTIONS, gin()->proxyNthreads);
  EXPECT_EQ(NCCL_GIN_MAX_CONNECTIONS, gin()->backends[0].ginCommCount);
}

// nthreads=4 with 1 local GIN dev → ginCommCount raised to 4 before AllGather.
TEST_F(GinHostProxyNthreadsMicrotest, ConnectOnce_FewerLocalDevsThanThreads_RaisesGinCommCountToNthreads) {
  nthreadsParam_ = 4;
  g_nLocalGinDevs = 1;
  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(4, gin()->proxyNthreads);
  EXPECT_EQ(4, gin()->backends[0].ginCommCount);
}

// GIN_NCONNECTIONS=3 with one progress thread → ginCommCount follows the param,
// not the local GIN device count.
TEST_F(GinHostProxyNthreadsMicrotest, ConnectOnce_NconnectionsAboveNthreads_GinCommCountFollowsNconnections) {
  nthreadsParam_ = 1;
  nconnParam_ = 3;
  g_nLocalGinDevs = 1;
  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(1, gin()->proxyNthreads);
  EXPECT_EQ(3, gin()->backends[0].ginCommCount);
}

// GIN_NCONNECTIONS=2 then GIN_PROXY_NTHREADS=4 → ginCommCount is 4, not 2.
TEST_F(GinHostProxyNthreadsMicrotest, ConnectOnce_NconnectionsBelowNthreads_GinCommCountFollowsNthreads) {
  nthreadsParam_ = 4;
  nconnParam_ = 2;
  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(4, gin()->proxyNthreads);
  EXPECT_EQ(4, gin()->backends[0].ginCommCount);
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinProgress -- which connections a progress thread polls

class GinHostProgressMicrotest : public GinHostFixture {};

// 2 threads × 4 connections: thread t only progresses connections t, t+2, …
TEST_F(GinHostProgressMicrotest, Progress_MultipleThreads_EachThreadOwnsItsStridedConnections) {
  attachProgressList(/*ginCommCount=*/4, /*proxyNthreads=*/2, {1, 1, 1, 1});
  auto* gs = gin();
  {
    auto workers = progressWorkers(gs);
    workers.spawn([gs] { ncclGinProgress(gs, 0); });
    workers.spawn([gs] { ncclGinProgress(gs, 1); });
    ASSERT_TRUE(waitUntil([&] {
      return fake_.slots[0]->progressCalls.load() > 0 && fake_.slots[1]->progressCalls.load() > 0 &&
             fake_.slots[2]->progressCalls.load() > 0 && fake_.slots[3]->progressCalls.load() > 0;
    }));
  }

  // Sequential check of the stride formula: thread 0 never owns odd connections.
  for (auto& s : fake_.slots) s->progressCalls.store(0);
  fake_.totalProgressCalls.store(0);
  gs->proxyThreadStopSignal.store(false);
  {
    auto only0 = progressWorkers(gs);
    only0.spawn([gs] { ncclGinProgress(gs, 0); });
    ASSERT_TRUE(waitUntil([&] {
      return fake_.slots[0]->progressCalls.load() > 0 && fake_.slots[2]->progressCalls.load() > 0;
    }));
  }
  EXPECT_EQ(0, fake_.slots[1]->progressCalls.load());
  EXPECT_EQ(0, fake_.slots[3]->progressCalls.load());
  freeProgressList();
}

// needsProxyProgress=0 (GDA/Anvil) slot is never passed to ginProgress.
TEST_F(GinHostProgressMicrotest, Progress_ConnectionWithoutProxyProgress_IsNeverProgressed) {
  attachProgressList(2, 1, {1, 0});
  auto* gs = gin();
  {
    auto worker = progressWorkers(gs);
    worker.spawn([gs] { ncclGinProgress(gs, 0); });
    ASSERT_TRUE(waitUntil([&] { return fake_.slots[0]->progressCalls.load() > 0; }));
  }
  EXPECT_EQ(0, fake_.slots[1]->progressCalls.load());
  freeProgressList();
}

// writePending=true: progress thread yields (0 ginProgress) until the flag clears.
TEST_F(GinHostProgressMicrotest, Progress_WritePendingSet_StopsProgressingUntilItClears) {
  attachProgressList(1, 1, {1});
  auto* gs = gin();
  gs->writePending.store(true);
  g_ncclOsCpuCountCalls.store(0);
  {
    auto worker = progressWorkers(gs);
    worker.spawn([gs] { ncclGinProgress(gs, 0); });
    // Entry is the positive control: the 50 ms window starts only after the
    // worker has reached ncclGinProgress, so an ignored writePending cannot pass as 0 == 0.
    ASSERT_TRUE(waitUntil([&] { return g_ncclOsCpuCountCalls.load() > 0; }))
        << "progress thread never entered ncclGinProgress";
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(0, fake_.totalProgressCalls.load());
    gs->writePending.store(false);
    ASSERT_TRUE(waitUntil([&] { return fake_.totalProgressCalls.load() > 0; }));
  }
  freeProgressList();
}

// ginProgress returning ncclSystemError stores it in asyncResult and the thread exits.
TEST_F(GinHostProgressMicrotest, Progress_PluginProgressFails_StoresTheStatusInAsyncResultAndExits) {
  attachProgressList(1, 1, {1});
  fake_.slots[0]->progressResult = ncclSystemError;
  auto* gs = gin();
  std::atomic<bool> returned{false};
  {
    // On the test thread a missed error return spins in while(1) until the
    // whole binary's timeout. The worker records its own return instead, so the
    // wait ends as soon as ncclGinProgress leaves of its own accord -- waiting on
    // asyncResult alone would also be satisfied by a thread that stored the status
    // and kept going, which the joiner's stop signal would then end.
    auto worker = progressWorkers(gs);
    worker.spawn([gs, &returned] {
      ncclGinProgress(gs, 0);
      returned.store(true);
    });
    EXPECT_TRUE(waitUntil([&] { return returned.load(); }))
        << "ginProgress error did not end the progress thread";
  }
  EXPECT_EQ(ncclSystemError, gs->asyncResult);
  EXPECT_EQ(1, fake_.slots[0]->progressCalls.load());
  freeProgressList();
}

////////////////////////////////////////////////////////////////////////////////
// Progress-thread lifecycle across ncclGinDevCommSetup / ncclGinDevCommFree

class GinHostProgressThreadsMicrotest : public GinHostFixture {};

// First PROXY DevCommCreate starts exactly nthreads joinable progress threads.
TEST_F(GinHostProgressThreadsMicrotest, DevCommSetup_FirstProxyDevComm_StartsOneJoinableThreadPerProxyNthread) {
  nthreadsParam_ = 2;
  ASSERT_EQ(ncclSuccess, connectOnce());
  ncclDevComm devComm{};
  auto reqs = proxyReqs();
  reqs.ginContextCount = gin()->backends[0].ginCommCount;
  ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                             &devComm, NCCL_VERSION_CODE, /*devCompat=*/nullptr));
  EXPECT_TRUE(gin()->proxyThreadsCreated);
  EXPECT_TRUE(gin()->thread[0].joinable());
  EXPECT_TRUE(gin()->thread[1].joinable());
  EXPECT_FALSE(gin()->thread[2].joinable());
  ASSERT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &devComm));
}

// GDA DevComm first (no threads), then PROXY DevComm starts them (kgioioso hang).
TEST_F(GinHostProgressThreadsMicrotest, DevCommSetup_EarlierDevCommNeededNoProxyProgress_StartsThreadsOnTheFirstProxyDevComm) {
  nthreadsParam_ = 1;
  ASSERT_EQ(ncclSuccess, connectOnce());

  fake_.needsProxyProgress = false;
  ncclDevComm first{};
  auto reqs = proxyReqs();
  reqs.ginContextCount = gin()->backends[0].ginCommCount;
  ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                             &first, NCCL_VERSION_CODE, /*devCompat=*/nullptr));
  EXPECT_FALSE(gin()->proxyThreadsCreated);

  fake_.needsProxyProgress = true;
  ncclDevComm second{};
  ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                             &second, NCCL_VERSION_CODE, /*devCompat=*/nullptr));
  EXPECT_TRUE(gin()->proxyThreadsCreated);
  EXPECT_TRUE(gin()->thread[0].joinable());

  ASSERT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &first));
  ASSERT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &second));
}

// DevCommFree unlinks that ctx; ginProgress stops on it while the sibling still runs.
TEST_F(GinHostProgressThreadsMicrotest, DevCommFree_OneOfTwoDevComms_StopsProgressingOnlyTheFreedContext) {
  nthreadsParam_ = 1;
  ASSERT_EQ(ncclSuccess, connectOnce());
  auto reqs = proxyReqs();
  reqs.ginContextCount = gin()->backends[0].ginCommCount;

  ncclDevComm keep{};
  ncclDevComm drop{};
  ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                             &keep, NCCL_VERSION_CODE, /*devCompat=*/nullptr));
  ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                             &drop, NCCL_VERSION_CODE, /*devCompat=*/nullptr));
  ASSERT_EQ(2u, fake_.slots.size());
  FakeSlot* dropSlot = fake_.slots.back().get();
  ASSERT_TRUE(waitUntil([&] { return dropSlot->progressCalls.load() > 0; }))
      << "dropped ctx was never progressed";
  ASSERT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &drop));
  EXPECT_GE(fake_.destroyCalls.load(), 1);

  const int afterFree = dropSlot->progressCalls.load();
  // The worker walks keep before drop, so front()->progressCalls > 0 is already
  // true here. Wait for a new call so the freeze window below has a live worker.
  const int keepBefore = fake_.slots.front()->progressCalls.load();
  ASSERT_TRUE(waitUntil([&] { return fake_.slots.front()->progressCalls.load() > keepBefore; }))
      << "kept ctx stopped progressing after the sibling was freed";
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_EQ(afterFree, dropSlot->progressCalls.load()) << "freed ctx kept receiving ginProgress";

  ASSERT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &keep));
}

// nthreads=4 but AllGather ginCommCount=2: threads 2 and 3 never call ginProgress.
TEST_F(GinHostProgressMicrotest, Progress_ThreadIndexBeyondTheConnectionCount_ProgressesNothing) {
  nthreadsParam_ = 4;
  comm_->nRanks = 2;
  g_peerGinCommCount = 2;
  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(4, gin()->proxyNthreads);
  EXPECT_EQ(2, gin()->backends[0].ginCommCount);

  attachProgressList(gin()->backends[0].ginCommCount, gin()->proxyNthreads, {1, 1});
  auto* gs = gin();
  g_ncclOsCpuCountCalls.store(0);
  {
    auto idle = progressWorkers(gs);
    idle.spawn([gs] { ncclGinProgress(gs, 2); });
    idle.spawn([gs] { ncclGinProgress(gs, 3); });
    ASSERT_TRUE(waitUntil([&] { return g_ncclOsCpuCountCalls.load() >= 2; }))
        << "idle progress threads never entered ncclGinProgress";
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(0, fake_.totalProgressCalls.load());
  }
  freeProgressList();
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinProgress -- the proxy-thread CPU affinity pin (AICOMRCCL-1859). The
// comm->cpuAffinity stash that feeds it is in GinHostDevCommSetupMicrotest.

class GinHostProxyAffinityMicrotest : public ::testing::Test {
protected:
  ncclGinState ginState_;

  void SetUp() override {
    ResetGinHostGlobals();
    ResetOsFakes();
    CPU_ZERO(&ginState_.cpuAffinity);
    ginState_.proxyThreadStopSignal.store(true);  // exit at the top of the loop
    ginState_.writePending.store(false);
  }

  void TearDown() override { ResetOsFakes(); }

  // Run ncclGinProgress on a fresh thread (so the affinity apply, if the fake
  // were real, would land on a throwaway thread rather than the test runner)
  // and wait for it to return.
  void RunProgressOnce() {
    std::thread t([this] { ncclGinProgress(&ginState_, /*threadIdx=*/0); });
    t.join();
  }
};

TEST_F(GinHostProxyAffinityMicrotest, NonEmptyAffinity_PinsProxyThreadToThatCpuSet) {
  CPU_SET(3, &ginState_.cpuAffinity);
  g_ncclOsCpuCountValue = 1;

  RunProgressOnce();

  const auto masks = ncclOsSetAffinityMasksSnapshot();
  ASSERT_EQ(1u, masks.size());
  EXPECT_TRUE(CPU_ISSET(3, &masks[0]));
  EXPECT_EQ(1, CPU_COUNT(&masks[0]));
}

TEST_F(GinHostProxyAffinityMicrotest, EmptyAffinity_LeavesProxyThreadAffinityUnchanged) {
  g_ncclOsCpuCountValue = 0;

  RunProgressOnce();

  EXPECT_EQ(1, g_ncclOsCpuCountCalls.load());
  EXPECT_TRUE(ncclOsSetAffinityMasksSnapshot().empty());
}

////////////////////////////////////////////////////////////////////////////////
// ncclGetGinType / ncclGetRailedGinType

class GinHostTypeQueryMicrotest : public GinHostFixture {};

// The accessor rejects a missing comm or a missing out-parameter rather than
// dereferencing them.
TEST_F(GinHostTypeQueryMicrotest, GetGinType_NullCommOrOutParameter_ReturnsInternalError) {
  ncclGinType_t type = NCCL_GIN_TYPE_NONE;
  EXPECT_EQ(ncclInternalError, ncclGetGinType(nullptr, &type));
  EXPECT_EQ(ncclInternalError, ncclGetGinType(comm(), nullptr));
}

TEST_F(GinHostTypeQueryMicrotest, GetRailedGinType_NullCommOrOutParameter_ReturnsInternalError) {
  ncclGinType_t type = NCCL_GIN_TYPE_NONE;
  EXPECT_EQ(ncclInternalError, ncclGetRailedGinType(nullptr, &type));
  EXPECT_EQ(ncclInternalError, ncclGetRailedGinType(comm(), nullptr));
}

// ncclGetGinType answers for all-to-all reachability, which a FULL comm has.
TEST_F(GinHostTypeQueryMicrotest, GetGinType_FullyConnectedComm_ReportsTheBackendType) {
  gin()->backends[0].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  comm_->globalGinSupport = NCCL_GIN_CONNECTION_FULL;

  ncclGinType_t type = NCCL_GIN_TYPE_NONE;
  ASSERT_EQ(ncclSuccess, ncclGetGinType(comm(), &type));
  EXPECT_EQ(NCCL_GIN_TYPE_ANVIL_SDMA, type);
}

// A rail-only comm cannot reach every peer, so it reports no GIN at all.
TEST_F(GinHostTypeQueryMicrotest, GetGinType_RailOnlyComm_ReportsNoGin) {
  gin()->backends[0].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  comm_->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;

  ncclGinType_t type = NCCL_GIN_TYPE_NONE;
  ASSERT_EQ(ncclSuccess, ncclGetGinType(comm(), &type));
  EXPECT_EQ(NCCL_GIN_TYPE_NONE, type);
}

// ncclGetRailedGinType answers for rail reachability, so it reports the
// backend's type for the RAIL case the accessor above hides.
TEST_F(GinHostTypeQueryMicrotest, GetRailedGinType_RailConnectedComm_ReportsTheBackendType) {
  gin()->backends[0].ginType = NCCL_GIN_TYPE_GDAKI;
  comm_->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;

  ncclGinType_t type = NCCL_GIN_TYPE_NONE;
  ASSERT_EQ(ncclSuccess, ncclGetRailedGinType(comm(), &type));
  EXPECT_EQ(NCCL_GIN_TYPE_GDAKI, type);
}

// A comm with no GIN connectivity at all has no rail reachability either.
TEST_F(GinHostTypeQueryMicrotest, GetRailedGinType_UnconnectedComm_ReportsNoGin) {
  gin()->backends[0].ginType = NCCL_GIN_TYPE_GDAKI;
  comm_->globalGinSupport = NCCL_GIN_CONNECTION_NONE;

  ncclGinType_t type = NCCL_GIN_TYPE_NONE;
  ASSERT_EQ(ncclSuccess, ncclGetRailedGinType(comm(), &type));
  EXPECT_EQ(NCCL_GIN_TYPE_NONE, type);
}

// ncclGinTypeActive looks past the default backend, with ncclGetGinType's gates.
TEST_F(GinHostTypeQueryMicrotest, GinTypeActive_TypeInANonDefaultSlot_ReportsActive) {
  auto* gs = gin();
  gs->numActiveBackends = 2;
  gs->backends[1] = gs->backends[0];
  gs->backends[1].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;

  EXPECT_TRUE(ncclGinTypeActive(comm(), NCCL_GIN_TYPE_PROXY));
  EXPECT_TRUE(ncclGinTypeActive(comm(), NCCL_GIN_TYPE_ANVIL_SDMA));
  EXPECT_FALSE(ncclGinTypeActive(comm(), NCCL_GIN_TYPE_ROCSHMEM_GDA));

  ncclGinType_t def = NCCL_GIN_TYPE_NONE;
  ASSERT_EQ(ncclSuccess, ncclGetGinType(comm(), &def));
  EXPECT_EQ(NCCL_GIN_TYPE_PROXY, def);

  // Slots past numActiveBackends are stale, not active.
  gs->numActiveBackends = 1;
  EXPECT_FALSE(ncclGinTypeActive(comm(), NCCL_GIN_TYPE_ANVIL_SDMA));
}

TEST_F(GinHostTypeQueryMicrotest, GinTypeActive_RailOnlyFinalizedOrNullComm_ReportsInactive) {
  EXPECT_TRUE(ncclGinTypeActive(comm(), NCCL_GIN_TYPE_PROXY));

  comm_->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;
  EXPECT_FALSE(ncclGinTypeActive(comm(), NCCL_GIN_TYPE_PROXY));
  comm_->globalGinSupport = NCCL_GIN_CONNECTION_FULL;

  gin()->finalized = true;
  EXPECT_FALSE(ncclGinTypeActive(comm(), NCCL_GIN_TYPE_PROXY));
  gin()->finalized = false;

  EXPECT_FALSE(ncclGinTypeActive(nullptr, NCCL_GIN_TYPE_PROXY));
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinValidateSignalRequest

class GinHostSignalRequestMicrotest : public GinHostFixture {};

// A backend is only a candidate if it supports every signal flavour the
// requirements insist on.
TEST_F(GinHostSignalRequestMicrotest, ValidateSignalRequest_BackendMissingARequiredSignalFlavour_ReturnsInvalidUsage) {
  auto* backend = &gin()->backends[0];
  auto reqs = proxyReqs();

  reqs.ginStrongSignalsRequired = true;
  backend->supportsStrongSignals = false;
  EXPECT_EQ(ncclInvalidUsage, ncclGinValidateSignalRequest(&reqs, backend));

  backend->supportsStrongSignals = true;
  reqs.ginVaSignalsRequired = true;
  backend->supportsVASignals = false;
  EXPECT_EQ(ncclInvalidUsage, ncclGinValidateSignalRequest(&reqs, backend));
}

// The mirror image of the refusals above: a backend that has every required
// flavour is a candidate.
TEST_F(GinHostSignalRequestMicrotest, ValidateSignalRequest_BackendSupportsEveryRequiredFlavour_ReturnsSuccess) {
  auto* backend = &gin()->backends[0];
  backend->supportsStrongSignals = true;
  backend->supportsVASignals = true;

  auto reqs = proxyReqs();
  reqs.ginStrongSignalsRequired = true;
  reqs.ginVaSignalsRequired = true;
  EXPECT_EQ(ncclSuccess, ncclGinValidateSignalRequest(&reqs, backend));
}

// Signals that are not required are never checked, so a backend without them
// still qualifies.
TEST_F(GinHostSignalRequestMicrotest, ValidateSignalRequest_SignalsNotRequired_IgnoresTheBackendsLackOfThem) {
  auto* backend = &gin()->backends[0];
  backend->supportsStrongSignals = false;
  backend->supportsVASignals = false;

  auto reqs = proxyReqs();  // both *Required flags already false
  EXPECT_EQ(ncclSuccess, ncclGinValidateSignalRequest(&reqs, backend));
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinConnectOnce -- refusals, plugin failures, and the strided team

class GinHostConnectOnceMicrotest : public GinHostFixture {};

// The second connect returns early: it never reaches the plugin again.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_AlreadyConnected_DoesNotReachThePlugin) {
  ASSERT_EQ(ncclSuccess, connectOnce());
  const int devicesCalls = fake_.devicesCalls;
  ASSERT_GE(devicesCalls, 1);

  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(devicesCalls, fake_.devicesCalls);
}

// NCCL_GIN_ENABLE=0 is a hard refusal, not a silent fallback.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_GinDisabledByParam_ReturnsInternalError) {
  g_loadParam = [](const char* env, int64_t deft) -> int64_t {
    if (std::strcmp(env, "GIN_ENABLE") == 0) return 0;
    return deft;
  };
  EXPECT_EQ(ncclInternalError, connectOnce());
  EXPECT_FALSE(gin()->connected);
  EXPECT_EQ(0, fake_.devicesCalls);
}

// No backend was loaded for this comm: an invalid request, not an internal fault.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_NoBackendLoaded_ReturnsInvalidUsage) {
  gin()->supported = false;
  EXPECT_EQ(ncclInvalidUsage, connectOnce());
  EXPECT_FALSE(gin()->connected);
}

// GIN windows are symmetric memory, so a comm without symmetric support cannot
// host them.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_CommWithoutSymmetricSupport_ReturnsInternalError) {
  comm_->symmetricSupport = false;
  EXPECT_EQ(ncclInternalError, connectOnce());
  EXPECT_FALSE(gin()->connected);
}

// A plugin that reports zero devices is rejected before any listen/connect.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_PluginReportsZeroDevices_ReturnsInternalErrorBeforeListening) {
  fake_.ndev = 0;
  EXPECT_EQ(ncclInternalError, connectOnce());
  EXPECT_EQ(0, fake_.listenCalls);
  EXPECT_FALSE(gin()->connected);
}

// A failing devices() surfaces the plugin's own status, and stops the connect
// before the backend is sized or anything is opened.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_DevicesFails_PropagatesTheStatusAndOpensNothing) {
  gin()->backends[0].ginCommCount = 3;  // poison: only a connect that got past devices() rewrites this
  fake_.failDevices = {ncclSystemError, 1};

  EXPECT_EQ(ncclSystemError, connectOnce());

  EXPECT_FALSE(gin()->connected);
  EXPECT_EQ(3, gin()->backends[0].ginCommCount);
  EXPECT_EQ(0, fake_.listenCalls);
  EXPECT_EQ(0, fake_.connectCalls);
}

// Every connection's handshake is handed the comm's abort flag, so an abort can
// interrupt a connect that is waiting on an unresponsive peer.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_EveryConnect_IsHandedTheCommAbortFlag) {
  nthreadsParam_ = 2;  // two connections
  uint32_t abortFlag = 0;
  comm_->abortFlag = &abortFlag;
  ASSERT_EQ(ncclSuccess, connectOnce());
  ASSERT_EQ(2, fake_.connectCalls);
  EXPECT_EQ((std::vector<volatile uint32_t*>{&abortFlag, &abortFlag}), fake_.connectAbortFlags);
}

// More local GIN devices than connections: the extra devices are dropped rather
// than overrunning the fixed-size connection arrays.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_MoreLocalDevsThanMaxConnections_ClampsToMaxConnections) {
  g_nLocalGinDevs = NCCL_GIN_MAX_CONNECTIONS + 2;
  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(NCCL_GIN_MAX_CONNECTIONS, gin()->backends[0].ginCommCount);
  EXPECT_EQ(NCCL_GIN_MAX_CONNECTIONS, fake_.connectCalls);
}

// A failed connect releases the listen comm it was handed and leaves the state
// disconnected, so a later retry starts clean.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_ConnectFails_ClosesTheListenComm) {
  fake_.failConnect = {ncclSystemError, 1};
  EXPECT_EQ(ncclSystemError, connectOnce());
  EXPECT_EQ(1, fake_.closeListenCalls);
  EXPECT_EQ(0, fake_.closeCollCalls);
  EXPECT_FALSE(gin()->connected);
}

// Failing partway through closes the connections that already succeeded and
// clears their slots.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_SecondConnectFails_ClosesTheEarlierConnection) {
  nthreadsParam_ = 2;  // two connections, so there is an earlier one to close
  fake_.failConnect = {ncclSystemError, 2};
  EXPECT_EQ(ncclSystemError, connectOnce());
  EXPECT_EQ(1, fake_.closeCollCalls);
  EXPECT_EQ(nullptr, gin()->backends[0].ginComms[0]);
  EXPECT_FALSE(gin()->connected);
}

// AICOMRCCL-3418: every active backend connects in one pass, so with
// RCCL_GIN_TYPE_LIST naming two, one backend's connect failure closes the other
// too. src/gin/README.md ("Mixing backends") documents this.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_SecondBackendConnectFails_ClosesEveryBackend) {
  auto* gs = gin();
  gs->numActiveBackends = 2;
  gs->backends[1] = gs->backends[0];
  gs->backends[1].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  fake_.failConnect = {ncclSystemError, 2};  // one connection per backend: call 2 is backends[1]

  EXPECT_EQ(ncclSystemError, connectOnce());
  EXPECT_EQ(2, fake_.connectCalls);
  EXPECT_EQ(1, fake_.closeCollCalls);  // backends[0]'s connection, which had succeeded
  EXPECT_EQ(nullptr, gs->backends[0].ginComms[0]);
  EXPECT_TRUE(gs->backends[0].closed);
  EXPECT_TRUE(gs->backends[1].closed);
  EXPECT_FALSE(gs->connected);
}

// Two local GIN devices, four connections: connections are spread round-robin
// over the devices, and each one gets its own properties slot.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_MoreConnectionsThanLocalDevs_SpreadsThemOverTheDevices) {
  g_nLocalGinDevs = 2;
  nconnParam_ = 4;
  ASSERT_EQ(ncclSuccess, connectOnce());

  ASSERT_EQ(4, gin()->backends[0].ginCommCount);
  const std::vector<int> expectedDevs{kFirstLocalGinDev, kFirstLocalGinDev + 1, kFirstLocalGinDev,
                                      kFirstLocalGinDev + 1};
  EXPECT_EQ(expectedDevs, fake_.listenDevs);
  EXPECT_EQ(expectedDevs, fake_.getPropertiesDevs);

  // Per-connection properties: connection i describes the device it was opened on.
  ASSERT_EQ(4u, fake_.getPropertiesProps.size());
  for (int commIdx = 0; commIdx < 4; commIdx++) {
    EXPECT_EQ(gin()->backends[0].ginProps + commIdx, fake_.getPropertiesProps[commIdx])
        << "connection " << commIdx << " overwrote another connection's properties";
  }
}

// A listen that fails hands back no listen comm, so the fail path must not try
// to close one.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_ListenFails_DoesNotCloseAListenComm) {
  fake_.failListen = {ncclSystemError, 1};
  EXPECT_EQ(ncclSystemError, connectOnce());
  EXPECT_EQ(0, fake_.closeListenCalls);
}

// A topology query that fails stops the connect before the plugin is touched.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_TopologyQueryFails_PropagatesTheStatusBeforeTouchingThePlugin) {
  gin()->backends[0].ginCommCount = 3;  // poison, as in the devices() failure above
  g_failTopoGetLocalGinDevs = {ncclSystemError, 1};

  EXPECT_EQ(ncclSystemError, connectOnce());

  EXPECT_EQ(0, fake_.devicesCalls);
  EXPECT_FALSE(gin()->connected);
  EXPECT_EQ(3, gin()->backends[0].ginCommCount);
  EXPECT_EQ(0, g_bootstrapAllGatherCalls);
}

// A failed property query releases the listen comm that was opened for the same
// connection.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_GetPropertiesFails_ClosesTheListenCommWithoutConnecting) {
  fake_.failGetProperties = {ncclInternalError, 1};
  EXPECT_EQ(ncclInternalError, connectOnce());
  EXPECT_EQ(1, fake_.closeListenCalls);
  EXPECT_EQ(0, fake_.connectCalls);
}

// Ranks agree on the connection count before connecting, so a failed exchange
// stops the connect.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_ConnectionCountExchangeFails_PropagatesTheStatusAndOpensNothing) {
  g_failBootstrapAllGather = {ncclSystemError, 1};

  EXPECT_EQ(ncclSystemError, connectOnce());

  EXPECT_FALSE(gin()->connected);
  // The exchange decides how many connections to open, so nothing was opened
  // yet and the cleanup path has nothing to close.
  EXPECT_EQ(0, fake_.listenCalls);
  EXPECT_EQ(0, fake_.connectCalls);
  EXPECT_EQ(0, fake_.closeListenCalls);
  EXPECT_EQ(0, fake_.closeCollCalls);
  EXPECT_EQ(nullptr, gin()->backends[0].ginComms[0]);
}

// Cleanup failures must not mask the failure that caused the cleanup: the
// caller still sees why the connect failed.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_CleanupAlsoFails_ReportsTheOriginalFailure) {
  fake_.failConnect = {ncclSystemError, 1};
  fake_.failCloseListen = {ncclInternalError, 1};
  EXPECT_EQ(ncclSystemError, connectOnce());
  EXPECT_EQ(1, fake_.closeListenCalls);
}

// A comm that is only rail-connected connects a strided team of one rank per
// host instead of the world team.
TEST_F(GinHostConnectOnceMicrotest, ConnectOnce_RailOnlyComm_ConnectsOneRankPerHostTeam) {
  comm_->nRanks = 4;
  comm_->rank = 2;
  comm_->contiguousRanksPerHost = 2;
  comm_->globalGinSupport = NCCL_GIN_CONNECTION_RAIL;
  g_peerGinCommCount = NCCL_GIN_MAX_CONNECTIONS;  // peers do not lower ginCommCount
  g_peerGinCommCountRanks = 4;

  ASSERT_EQ(ncclSuccess, connectOnce());
  EXPECT_EQ(NCCL_GIN_CONNECTION_RAIL, gin()->ginConnectionType);
  EXPECT_EQ(2, fake_.lastConnectNRanks);  // 4 ranks / 2 ranks per host
  EXPECT_EQ(1, fake_.lastConnectRank);    // rank 2 is the second host
  // Team rank 1 is world rank 2, so its handle sits two handles further into the
  // gathered array -- a team built from team ranks would leave a gap of one.
  ASSERT_EQ(2u, fake_.lastConnectHandles.size());
  EXPECT_EQ(2 * NCCL_NET_HANDLE_MAXSIZE, fake_.lastConnectHandles[1] - fake_.lastConnectHandles[0]);
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinDevCommSetup -- backend selection

class GinHostBackendSelectMicrotest : public GinHostFixture {
 protected:
  ncclDevComm devComm_{};

  void SetUp() override {
    GinHostFixture::SetUp();
    ASSERT_EQ(ncclSuccess, connectOnce());
  }

  ncclResult_t setup(ncclDevCommRequirements const& reqs) {
    return ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                               &devComm_, NCCL_VERSION_CODE, /*devCompat=*/nullptr);
  }

  void TearDown() override {
    if (gin()->devComms != nullptr) EXPECT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &devComm_));
    GinHostFixture::TearDown();
  }
};

// A type outside the enum is rejected before any backend is considered.
TEST_F(GinHostBackendSelectMicrotest, DevCommSetup_GinTypeOutOfRange_ReturnsInvalidUsageBeforeAnyBackendIsConsidered) {
  auto reqs = proxyReqs();
  reqs.ginType = NCCL_GIN_MAX_TYPES;
  EXPECT_EQ(ncclInvalidUsage, setup(reqs));
  EXPECT_EQ(0, fake_.createContextCalls);
}

// NCCL_GIN_TYPE picks the backend when the requirements express no preference.
TEST_F(GinHostBackendSelectMicrotest, DevCommSetup_NeutralRequestAndEnvTypeMatchingALoadedBackend_SelectsThatBackend) {
  auto reqs = proxyReqs();
  reqs.ginType = NCCL_GIN_TYPE_NONE;
  g_paramGinType = NCCL_GIN_TYPE_PROXY;  // matches the loaded backend

  EXPECT_EQ(ncclSuccess, setup(reqs));
  EXPECT_EQ(1, fake_.createContextCalls);
}

// NCCL_GIN_TYPE is a demand, not a hint: with no backend of that type loaded
// the setup fails rather than falling back to the one that is.
TEST_F(GinHostBackendSelectMicrotest, DevCommSetup_NeutralRequestAndEnvTypeWithNoLoadedBackend_ReturnsInternalError) {
  auto reqs = proxyReqs();
  reqs.ginType = NCCL_GIN_TYPE_NONE;
  g_paramGinType = NCCL_GIN_TYPE_GDAKI;  // no GDAKI backend is loaded

  EXPECT_EQ(ncclInternalError, setup(reqs));
  EXPECT_EQ(0, fake_.createContextCalls);
}

// With no preference from either the requirements or the environment, the first
// loaded backend is taken whatever its type.
TEST_F(GinHostBackendSelectMicrotest, DevCommSetup_NeutralRequestAndNoEnvType_SelectsTheFirstLoadedBackend) {
  ASSERT_EQ(-1, g_paramGinType);  // NCCL_GIN_TYPE unset
  gin()->backends[0].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;

  auto reqs = proxyReqs();
  reqs.ginType = NCCL_GIN_TYPE_NONE;
  EXPECT_EQ(ncclSuccess, setup(reqs));
  EXPECT_EQ(1, fake_.createContextCalls);
}

// A backend that cannot provide a required signal flavour is skipped, not failed
// into.
TEST_F(GinHostBackendSelectMicrotest, DevCommSetup_OnlyBackendFailsSignalValidation_ReturnsInternalErrorWithoutCreatingContexts) {
  gin()->backends[0].supportsStrongSignals = false;
  auto reqs = proxyReqs();
  reqs.ginStrongSignalsRequired = true;

  EXPECT_EQ(ncclInternalError, setup(reqs));
  EXPECT_EQ(0, fake_.createContextCalls);
}

// When the first candidate's setup fails, the next backend gets a turn and the
// devComm records the one that worked.
TEST_F(GinHostBackendSelectMicrotest, DevCommSetup_FirstBackendsSetupFails_SucceedsOnTheNextBackend) {
  auto* gs = gin();
  gs->numActiveBackends = 2;
  gs->backends[1] = gs->backends[0];
  gs->backends[1].ginComms[0] = fake_.collCommHandle(1);
  fake_.failCreateContext = {ncclSystemError, 1};  // only the first backend's attempt

  auto reqs = proxyReqs();
  ASSERT_EQ(ncclSuccess, setup(reqs));
  EXPECT_EQ(1, devComm_.backendIndex);
  EXPECT_EQ(2, fake_.createContextCalls);
}

// The backend that takes over re-sizes NCCL's barriers for itself, not with the first backend's preference.
TEST_F(GinHostBackendSelectMicrotest, DevCommSetup_FirstBackendsSetupFails_NextBackendSizesTheBarriers) {
  auto* gs = gin();
  gs->numActiveBackends = 2;
  gs->backends[1] = gs->backends[0];
  gs->backends[1].ginComms[0] = fake_.collCommHandle(1);
  fake_.failCreateContext = {ncclSystemError, 1};  // only the first backend's attempt
  g_ginSignalsPerBarrier = 2;

  auto reqs = proxyReqs();
  ncclGinSignal_t start = -1;
  ncclDevResourceRequirements barrier{};
  barrier.outGinSignalStart = &start;
  ncclGinBarrierReq barrierReqs[1] = {{&barrier, ncclTeam_t{1, 0, 1}, /*nBarriers=*/3}};
  ncclDevCommCompat devCompat{};
  ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, &barrier, barrierReqs, 1, &devComm_, NCCL_VERSION_CODE,
                                             &devCompat));

  ASSERT_EQ(2u, g_ginBarrierSizeCalls.size());
  EXPECT_EQ(&gs->backends[0], g_ginBarrierSizeCalls[0].backend);
  EXPECT_EQ(&gs->backends[1], g_ginBarrierSizeCalls[1].backend);
  EXPECT_EQ(1, devComm_.backendIndex);
}

// ncclGinDevCommSetup honors reqs.ginType: an SDMA request binds backendIndex 1 when
// PROXY is the default; NCCL_GIN_TYPE_NONE still takes backends[0].
TEST_F(GinHostBackendSelectMicrotest, DevCommSetup_RequestedTypeIsNotTheDefault_BindsThatBackend) {
  auto* gs = gin();
  gs->numActiveBackends = 2;
  gs->backends[1] = gs->backends[0];
  gs->backends[1].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  gs->backends[1].ginComms[0] = fake_.collCommHandle(1);
  fake_.needsProxyProgress = false;

  auto reqs = proxyReqs();
  reqs.ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  ASSERT_EQ(ncclSuccess, setup(reqs));
  EXPECT_EQ(1, devComm_.backendIndex);
  ASSERT_NE(nullptr, gs->devComms);
  EXPECT_EQ(1, gs->devComms->backendIndex);

  // Without a type the DevComm takes the default, which is what the SDMA paths got before.
  reqs.ginType = NCCL_GIN_TYPE_NONE;
  ncclDevComm dflt{};
  ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                             &dflt, NCCL_VERSION_CODE, /*devCompat=*/nullptr));
  EXPECT_EQ(0, dflt.backendIndex);
  ASSERT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &dflt));
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinDevCommSetup -- config, strides, and failure cleanup

// Drives the public entry point against a hand-built backend, so no connect
// plumbing stands between the test and the branch under test while the type and
// signal gating in front of the per-backend setup still runs. The refusals whose
// status the public entry point collapses reach the file-static setup instead --
// see setupWithBackend below.
class GinHostDevCommSetupMicrotest : public GinHostFixture {
 protected:
  ncclDevComm devComm_{};

  void SetUp() override {
    GinHostFixture::SetUp();
    auto* gs = gin();
    gs->proxyNthreads = 1;
    gs->proxyThreadStopSignal.store(true);  // any spawned worker exits immediately
    gs->backends[0].ginCommCount = 1;
    gs->backends[0].ginComms[0] = fake_.collCommHandle(0);
  }

  void TearDown() override {
    if (gin()->devComms != nullptr) EXPECT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &devComm_));
    GinHostFixture::TearDown();
  }

  ncclResult_t setup(ncclDevCommRequirements const& reqs, ncclDevComm* devComm,
                     uint32_t deviceCodeVersion = NCCL_VERSION_CODE) {
    return ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                               devComm, deviceCodeVersion, /*devCompat=*/nullptr);
  }

  // One setup plus the matching free, so a table-driven test can loop over
  // variants without leaking a context per iteration.
  ncclResult_t setupAndFree(ncclDevCommRequirements const& reqs, uint32_t deviceCodeVersion) {
    ncclDevComm devComm{};
    ncclResult_t ret = setup(reqs, &devComm, deviceCodeVersion);
    if (ret == ncclSuccess) ret = ncclGinDevCommFree(comm(), &devComm);
    return ret;
  }

  // Call the file-static setup directly: ncclGinDevCommSetup collapses every
  // per-backend failure into ncclInternalError, so a refusal that has to be seen
  // as its own status -- or that returns before the `end:` cleanup -- is only
  // observable here. Every other test in this suite goes through setup() above.
  ncclResult_t setupWithBackend(ncclDevCommRequirements const& reqs, ncclDevComm* devComm,
                                uint32_t deviceCodeVersion = NCCL_VERSION_CODE, int backendIdx = 0) {
    return ginDevCommSetupWithBackend(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                      devComm, deviceCodeVersion,
                                      /*devCompat=*/nullptr, &gin()->backends[backendIdx]);
  }

  const ncclGinConfig_t& lastConfig() { return fake_.createdConfigs.back(); }
};

// The plugin is told which device-code ABI to speak, derived from the device
// code's NCCL version and the backend's own compatibility table.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_DeviceCodeVersionAndBackendType_SelectTheBackendAbiVersion) {
  struct Case {
    const char* label;
    ncclGinType_t ginType;
    uint32_t deviceCodeVersion;
    int expectedBackendVersion;
  };
  // Proxy is the only backend with more than one revision on both sides of a
  // boundary, so it carries the boundary cases.
  const Case cases[] = {
    {"proxy below the first revision", NCCL_GIN_TYPE_PROXY, NCCL_VERSION(2, 30, 2), 0},
    {"proxy at the first revision", NCCL_GIN_TYPE_PROXY, NCCL_VERSION(2, 30, 3), 1},
    {"proxy at the second revision", NCCL_GIN_TYPE_PROXY, NCCL_VERSION(2, 30, 5), 2},
    {"proxy at the third revision", NCCL_GIN_TYPE_PROXY, NCCL_VERSION(2, 32, 0), 3},
    {"gdaki tops out at its last revision", NCCL_GIN_TYPE_GDAKI, NCCL_VERSION(2, 32, 0), 2},
    {"gpi tops out at its last revision", NCCL_GIN_TYPE_GPI, NCCL_VERSION(2, 32, 0), 1},
    {"efa gda at its first revision", NCCL_GIN_TYPE_EFA_GDA, NCCL_VERSION(2, 31, 0), 1},
    {"efa gda tops out at its last revision", NCCL_GIN_TYPE_EFA_GDA, NCCL_VERSION(2, 32, 0), 2},
    // AMD device-initiated backends ignore the host-provided version entirely.
    {"rocshmem gda is version-less", NCCL_GIN_TYPE_ROCSHMEM_GDA, NCCL_VERSION(2, 32, 0), 0},
    {"anvil sdma is version-less", NCCL_GIN_TYPE_ANVIL_SDMA, NCCL_VERSION(2, 32, 0), 0},
  };

  auto reqs = proxyReqs();
  reqs.ginContextCount = 1;
  for (const Case& c : cases) {
    SCOPED_TRACE(c.label);
    gin()->backends[0].ginType = c.ginType;
    reqs.ginType = c.ginType;  // so backend selection lands on the case's backend
    ASSERT_EQ(ncclSuccess, setupAndFree(reqs, c.deviceCodeVersion));
    EXPECT_EQ(c.expectedBackendVersion, lastConfig().backendVersion);
  }
}

// A backend whose type has no compatibility table cannot be configured at all.
TEST_F(GinHostDevCommSetupMicrotest, SetupWithBackend_BackendTypeWithoutAVersionTable_ReturnsInternalError) {
  gin()->backends[0].ginType = NCCL_GIN_TYPE_NONE;  // the sentinel, never a real backend
  auto reqs = proxyReqs();
  EXPECT_EQ(ncclInternalError, setupWithBackend(reqs, &devComm_));
  EXPECT_EQ(0, fake_.createContextCalls);
  // This is the one refusal that returns before the `end:` label, so unlike
  // every other failure it leaves the half-filled devComm fields alone. Nothing
  // asserts them here: the next candidate backend overwrites them, and pinning
  // the current values would make that inconsistency the specification.
}

// Contexts are spread evenly over the connections, so the requested count is
// rounded up to a whole number per connection.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_ContextCountNotAMultipleOfTheConnections_RoundsUpToWholeConnections) {
  gin()->backends[0].ginCommCount = 4;
  for (int i = 1; i < 4; i++) gin()->backends[0].ginComms[i] = fake_.collCommHandle(i);

  auto reqs = proxyReqs();
  reqs.ginContextCount = 5;
  ASSERT_EQ(ncclSuccess, setup(reqs, &devComm_));

  EXPECT_EQ(8u, devComm_.ginContextCount);  // 5 rounded up to a multiple of 4
  EXPECT_EQ(2, lastConfig().nContexts);     // ... which is 2 per connection
  EXPECT_EQ(4, devComm_.ginConnectionCount);
}

// Applications index contexts with devComm.ginContextCount, so it has to be the
// allocated count -- the request rounded up to ginCommCount -- whether or not
// the request was already a multiple (NVIDIA/nccl#2301).
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_AnyContextRequest_ReportsTheAllocatedCount) {
  const struct {
    int requested;
    int connections;
    int allocated;
  } cases[] = {
      {1, 1, 1}, {4, 1, 4}, {3, 3, 3}, {6, 3, 6},
      {1, 4, 4}, {4, 3, 6}, {5, 2, 6}, {3, 2, 4},
  };
  for (const auto& spec : cases) {
    SCOPED_TRACE("requested=" + std::to_string(spec.requested) +
                 " connections=" + std::to_string(spec.connections));
    gin()->backends[0].ginCommCount = spec.connections;
    for (int i = 1; i < spec.connections; i++) gin()->backends[0].ginComms[i] = fake_.collCommHandle(i);
    fake_.createContextCalls = 0;
    fake_.createdConfigs.clear();

    auto reqs = proxyReqs();
    reqs.ginContextCount = spec.requested;
    ncclDevComm devComm{};
    ASSERT_EQ(ncclSuccess, setup(reqs, &devComm));
    EXPECT_EQ(spec.allocated, static_cast<int>(devComm.ginContextCount));
    EXPECT_EQ(spec.connections, fake_.createContextCalls);
    for (const auto& config : fake_.createdConfigs) {
      EXPECT_EQ(spec.allocated, config.nContexts * spec.connections);
    }
    ASSERT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &devComm));
  }
}

// A createContext failure must not leave a reported count an application could
// index with.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_CreateContextFails_ClearsTheReportedContextCount) {
  gin()->backends[0].ginCommCount = 3;
  for (int i = 1; i < 3; i++) gin()->backends[0].ginComms[i] = fake_.collCommHandle(i);
  fake_.failCreateContext = {ncclSystemError, 1};

  auto reqs = proxyReqs();
  reqs.ginContextCount = 4;
  EXPECT_NE(ncclSuccess, setup(reqs, &devComm_));
  EXPECT_EQ(0u, devComm_.ginContextCount);
  EXPECT_EQ(1, fake_.createContextCalls);
}

// AICOMRCCL-3181: ncclDevCommCreate corrupted the heap when a devComm was
// requested with ginConnectionType=FULL and ginContextCount=0. The count flows
// through ncclGinContextCount() = ROUNDUP(request, ginCommCount), which returned
// 0 for a 0 request, so ginDevCommSetupWithBackend handed the backend a
// zero-length context table and sized the per-context resource regions to 0,
// while the live connection still wrote context slot 0. A 0 hint must promote
// to one context per GIN connection. Two connections with exact asserts so a
// clamp mistakenly applied after the round-up (0 contexts per comm) is caught.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_ZeroContextRequestWithFullConnection_PromotesToOnePerConnection) {
  gin()->backends[0].ginCommCount = 2;
  gin()->backends[0].ginComms[1] = fake_.collCommHandle(1);

  auto reqs = proxyReqs();
  reqs.ginContextCount = 0;  // the bug trigger (FULL connection is proxyReqs' default)
  ASSERT_EQ(ncclSuccess, setup(reqs, &devComm_));

  EXPECT_EQ(2u, devComm_.ginContextCount);  // one context per connection, never 0
  EXPECT_EQ(1, lastConfig().nContexts);     // ... which is 1 per connection
  EXPECT_EQ(2, fake_.createContextCalls);   // backend was never asked for 0 contexts
  EXPECT_EQ(2, devComm_.ginConnectionCount);
}

// A positive ginContextCount is preserved exactly; the min-one-context clamp
// only rescues the degenerate 0 request.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_PositiveContextRequestIsUnchangedByTheClamp) {
  auto reqs = proxyReqs();
  reqs.ginContextCount = 3;  // ginCommCount == 1 in this fixture, so 3 stays 3
  ASSERT_EQ(ncclSuccess, setup(reqs, &devComm_));

  EXPECT_EQ(3u, devComm_.ginContextCount);
  EXPECT_EQ(3, lastConfig().nContexts);
}

// Exclusive contexts are the point of the flag: a second request gets contexts
// of its own from the plugin rather than being handed the first devComm's.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_ExclusiveContextsRequestedTwice_GivesEachDevCommItsOwnContexts) {
  auto reqs = proxyReqs();
  reqs.ginContextCount = 1;
  reqs.ginExclusiveContexts = true;

  ncclDevComm first{};
  ASSERT_EQ(ncclSuccess, setup(reqs, &first));
  ASSERT_EQ(ncclSuccess, setup(reqs, &devComm_));

  EXPECT_EQ(2, fake_.createContextCalls);
  EXPECT_EQ(1u, devComm_.ginContextCount);
  EXPECT_NE(first.ginHandles[0], devComm_.ginHandles[0]);

  EXPECT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &first));
}

// The GIN proxy keeps the RMA flag on each coll comm, so each setup sets its own comm's flag on every coll comm
// before creating that coll comm's context.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_SetsTheCommRmaFlagBeforeEachContext) {
  gin()->backends[0].ginCommCount = 2;
  gin()->backends[0].ginComms[1] = fake_.collCommHandle(1);
  auto reqs = proxyReqs();
  reqs.ginContextCount = 2;
  for (bool multiSeg : {true, false, true}) {
    SCOPED_TRACE(multiSeg);
    fake_.createdMultiSeg.clear();
    g_rcclGinProxyMultiSeg = {{fake_.collCommHandle(0), !multiSeg}, {fake_.collCommHandle(1), !multiSeg}};
    comm_->rcclMultiSegRma = multiSeg;
    ASSERT_EQ(ncclSuccess, setupAndFree(reqs, NCCL_VERSION_CODE));
    EXPECT_EQ(std::vector<bool>(2, multiSeg), fake_.createdMultiSeg);
  }
  g_rcclGinProxyMultiSeg.clear();
}

// Only the proxy backend's coll comms carry the flag; another backend's coll comm is not one.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_NonProxyBackend_DoesNotSetTheRmaFlag) {
  gin()->backends[0].ginType = NCCL_GIN_TYPE_GDAKI;
  auto reqs = proxyReqs();
  reqs.ginType = NCCL_GIN_TYPE_GDAKI;
  comm_->rcclMultiSegRma = true;
  g_rcclGinProxyMultiSeg.clear();
  ASSERT_EQ(ncclSuccess, setupAndFree(reqs, NCCL_VERSION_CODE));
  EXPECT_TRUE(g_rcclGinProxyMultiSeg.empty());
}

// The traffic class in the requirements is what the plugin is configured with.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_TrafficClassInTheRequirements_PassesItToThePlugin) {
  comm_->config.trafficClass = 7;
  auto reqs = proxyReqs();
  reqs.ginTrafficClass = 3;

  ASSERT_EQ(ncclSuccess, setupAndFree(reqs, NCCL_VERSION_CODE));
  EXPECT_EQ(3, lastConfig().trafficClass);
}

// With no traffic class of its own the request inherits the comm's.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_TrafficClassUnset_FallsBackToTheCommConfig) {
  comm_->config.trafficClass = 7;
  auto reqs = proxyReqs();
  reqs.ginTrafficClass = NCCL_CONFIG_UNDEF_INT;

  ASSERT_EQ(ncclSuccess, setupAndFree(reqs, NCCL_VERSION_CODE));
  EXPECT_EQ(7, lastConfig().trafficClass);
}

// Signal, counter and queue-depth counts are passed through, and legacy signals
// default to the strength the requirements asked for.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_SignalCounterAndQueueDepthRequested_ReachTheDevCommAndThePlugin) {
  auto reqs = proxyReqs();
  reqs.ginSignalCount = 5;
  reqs.ginCounterCount = 6;
  reqs.ginQueueDepth = 64;
  reqs.ginStrongSignalsRequired = true;

  ASSERT_EQ(ncclSuccess, setup(reqs, &devComm_));

  EXPECT_EQ(5, devComm_.ginSignalCount);
  EXPECT_EQ(6, devComm_.ginCounterCount);
  EXPECT_TRUE(devComm_.ginStrongLegacySignals);
  EXPECT_EQ(5, lastConfig().nSignals);
  EXPECT_EQ(6, lastConfig().nCounters);
  EXPECT_EQ(64, lastConfig().queueDepth);
}

// NCCL's own barrier requirements are sized for the backend being tried, then
// every resource requirement is handed the next signal ids after the user's, and
// the plugin and devComm are sized for the total.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_ResourceAndBarrierRequirements_AssignSignalsAfterTheUsersAndSizeTheTotal) {
  g_ginSignalsPerBarrier = 3;
  auto reqs = proxyReqs();
  reqs.ginSignalCount = 5;

  ncclGinSignal_t barrierStart = -1, plainStart = -1;
  ncclDevResourceRequirements plain{};
  plain.ginSignalCount = 2;
  plain.outGinSignalStart = &plainStart;
  ncclDevResourceRequirements barrier{};
  barrier.next = &plain;
  barrier.ginSignalCount = 1000;  // provisional; resized for the backend below
  barrier.outGinSignalStart = &barrierStart;
  ncclGinBarrierReq barrierReqs[1] = {{&barrier, ncclTeam_t{1, 0, 1}, /*nBarriers=*/4}};
  ncclDevCommCompat devCompat{};

  ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, &barrier, barrierReqs, 1, &devComm_, NCCL_VERSION_CODE,
                                             &devCompat));

  ASSERT_EQ(1u, g_ginBarrierSizeCalls.size());
  EXPECT_EQ(&gin()->backends[0], g_ginBarrierSizeCalls[0].backend);
  EXPECT_EQ(&devCompat, g_ginBarrierSizeCalls[0].devCompat);
  EXPECT_EQ(&barrierReqs[0], g_ginBarrierSizeCalls[0].barrierReq);
  EXPECT_EQ(12, barrier.ginSignalCount);  // 4 barriers * 3 signals
  EXPECT_EQ(5, barrierStart);             // right after the user's 5
  EXPECT_EQ(17, plainStart);              // 5 + 12
  EXPECT_EQ(19, devComm_.ginSignalCount);  // 5 + 12 + 2
  EXPECT_EQ(19, lastConfig().nSignals);
}

// Every one of NCCL's barrier requirements is sized, and each later requirement starts after the resized ones.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_TwoBarrierRequirements_SizesBothAndAssignsSignalsInListOrder) {
  g_ginSignalsPerBarrier = 3;
  auto reqs = proxyReqs();
  reqs.ginSignalCount = 5;

  ncclGinSignal_t firstStart = -1, secondStart = -1;
  ncclDevResourceRequirements second{};
  second.ginSignalCount = 1000;
  second.outGinSignalStart = &secondStart;
  ncclDevResourceRequirements first{};
  first.next = &second;
  first.ginSignalCount = 1000;
  first.outGinSignalStart = &firstStart;
  // The seam charges g_ginSignalsPerBarrier whatever the team, so the teams only tell the two requirements apart.
  ncclGinBarrierReq barrierReqs[2] = {{&first, ncclTeam_t{1, 0, 1}, /*nBarriers=*/4},
                                      {&second, ncclTeam_t{8, 3, 1}, /*nBarriers=*/2}};
  ncclDevCommCompat devCompat{};

  ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, &first, barrierReqs, 2, &devComm_, NCCL_VERSION_CODE,
                                             &devCompat));

  ASSERT_EQ(2u, g_ginBarrierSizeCalls.size());
  EXPECT_EQ(&barrierReqs[0], g_ginBarrierSizeCalls[0].barrierReq);
  EXPECT_EQ(&barrierReqs[1], g_ginBarrierSizeCalls[1].barrierReq);
  EXPECT_EQ(12, first.ginSignalCount);
  EXPECT_EQ(6, second.ginSignalCount);
  EXPECT_EQ(5, firstStart);
  EXPECT_EQ(17, secondStart);
  EXPECT_EQ(23, devComm_.ginSignalCount);
  EXPECT_EQ(23, lastConfig().nSignals);
}

// A barrier requirement that cannot be sized for the backend fails that backend before it creates any context.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_BarrierRequirementSizingFails_FailsWithoutCreatingContexts) {
  g_ginBarrierSizeResult = ncclInternalError;
  auto reqs = proxyReqs();
  ncclDevResourceRequirements barrier{};
  ncclGinBarrierReq barrierReqs[1] = {{&barrier, ncclTeam_t{1, 0, 1}, /*nBarriers=*/4}};
  ncclDevCommCompat devCompat{};

  EXPECT_NE(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, &barrier, barrierReqs, 1, &devComm_, NCCL_VERSION_CODE,
                                             &devCompat));

  EXPECT_EQ(1u, g_ginBarrierSizeCalls.size());
  EXPECT_EQ(0, fake_.createContextCalls);
}

// A rail request takes its stride from the rail team.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_RailRequestOnAFullyConnectedComm_UsesTheRailStride) {
  g_railStride = 2;
  comm_->nRanks = 4;  // the stride must divide the comm
  auto reqs = proxyReqs();
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;

  ASSERT_EQ(ncclSuccess, setup(reqs, &devComm_));

  EXPECT_EQ(2, devComm_.ginContextStride);
  EXPECT_EQ(1, devComm_.ginConnectionStride);  // the comm itself is FULL-connected
  EXPECT_EQ((std::vector<int>{0, 2}), fake_.createdPeerArrays.back());  // every rail stride from rank 0
}

// A rail-connected comm's connections already span whole hosts, so the config
// peers are expressed relative to that.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_CustomStrideOnARailConnectedComm_ExpressesTheStrideRelativeToTheConnection) {
  gin()->ginConnectionType = NCCL_GIN_CONNECTION_RAIL;  // connectedStride = ranks per host
  comm_->contiguousRanksPerHost = 2;
  comm_->nRanks = 8;  // the stride must divide the comm
  g_railStride = 4;

  auto reqs = proxyReqs();
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_CUSTOM_STRIDE;
  reqs.ginCustomStride = 4;
  ASSERT_EQ(ncclSuccess, setup(reqs, &devComm_));

  EXPECT_EQ(2, devComm_.ginConnectionStride);
  EXPECT_EQ(4, devComm_.ginContextStride);
  // World ranks 0 and 4, each divided by the 2 ranks per connection.
  EXPECT_EQ((std::vector<int>{0, 2}), fake_.createdPeerArrays.back());
}

// A successful setup publishes what the device side reads: the connection
// stride's reciprocal (device code divides by it with idivRcp32) and each
// connection's device type as the plugin reported it.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_Succeeds_PublishesTheStrideReciprocalAndTheDeviceTypes) {
  gin()->ginConnectionType = NCCL_GIN_CONNECTION_RAIL;  // connectedStride = ranks per host
  comm_->contiguousRanksPerHost = 2;
  comm_->nRanks = 4;  // setup rejects a stride that does not divide the comm
  g_railStride = 2;
  gin()->backends[0].ginCommCount = 2;
  gin()->backends[0].ginComms[1] = fake_.collCommHandle(1);
  fake_.contextNetDeviceType = NCCL_NET_DEVICE_GIN_GDAKI;  // neither the zero default nor the fixture's

  auto reqs = proxyReqs();
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;
  reqs.ginContextCount = 2;
  ASSERT_EQ(ncclSuccess, setup(reqs, &devComm_));

  EXPECT_EQ(2, devComm_.ginConnectionStride);
  EXPECT_EQ(idivRcp32(2), devComm_.ginConnectionStride_rcp32);
  EXPECT_EQ(NCCL_NET_DEVICE_GIN_GDAKI, devComm_.ginNetDeviceTypes[0]);
  EXPECT_EQ(NCCL_NET_DEVICE_GIN_GDAKI, devComm_.ginNetDeviceTypes[1]);
}

// A zero stride would make every rank its own peer; it is rejected with the
// hint to disable GIN instead.
TEST_F(GinHostDevCommSetupMicrotest, SetupWithBackend_ZeroCustomStride_ReturnsInvalidUsage) {
  auto reqs = proxyReqs();
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_CUSTOM_STRIDE;
  reqs.ginCustomStride = 0;

  EXPECT_EQ(ncclInvalidUsage, setupWithBackend(reqs, &devComm_));
  EXPECT_EQ(0, fake_.createContextCalls);
}

// Hierarchical barriers assume GIN reaches at least the rail team, so a wider
// stride than the rail's is rejected.
TEST_F(GinHostDevCommSetupMicrotest, SetupWithBackend_CustomStrideWiderThanTheRailTeam_ReturnsInvalidUsage) {
  g_railStride = 2;
  auto reqs = proxyReqs();
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_CUSTOM_STRIDE;
  reqs.ginCustomStride = 4;

  EXPECT_EQ(ncclInvalidUsage, setupWithBackend(reqs, &devComm_));
  EXPECT_EQ(0, fake_.createContextCalls);
}

// The requested stride has to be reachable by stepping whole connections.
TEST_F(GinHostDevCommSetupMicrotest, SetupWithBackend_CustomStrideNotAMultipleOfTheConnectedStride_ReturnsInvalidUsage) {
  gin()->ginConnectionType = NCCL_GIN_CONNECTION_RAIL;  // connectedStride = 2 below
  comm_->contiguousRanksPerHost = 2;
  g_railStride = 4;

  auto reqs = proxyReqs();
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_CUSTOM_STRIDE;
  reqs.ginCustomStride = 3;

  EXPECT_EQ(ncclInvalidUsage, setupWithBackend(reqs, &devComm_));
  EXPECT_EQ(0, fake_.createContextCalls);
}

// A rejected setup leaves no GIN state behind on the devComm, so the caller can
// retry with another backend against the same object.
TEST_F(GinHostDevCommSetupMicrotest, SetupWithBackend_SetupFails_ClearsTheGinFieldsOfTheDevComm) {
  auto reqs = proxyReqs();
  reqs.ginConnectionType = NCCL_GIN_CONNECTION_CUSTOM_STRIDE;
  reqs.ginCustomStride = 0;

  devComm_.ginConnectionCount = 7;  // stale values a failed setup must not keep
  devComm_.ginHandles[0] = reinterpret_cast<void*>(0x99);
  devComm_.ginNetDeviceTypes[0] = NCCL_NET_DEVICE_GIN_PROXY;

  ASSERT_EQ(ncclInvalidUsage, setupWithBackend(reqs, &devComm_));

  EXPECT_EQ(0, devComm_.ginConnectionCount);
  EXPECT_EQ(0u, devComm_.ginContextCount);
  EXPECT_EQ(0, devComm_.ginConnectionStride);
  EXPECT_EQ(0u, devComm_.ginConnectionStride_rcp32);
  EXPECT_EQ(0, devComm_.ginContextStride);
  EXPECT_EQ(nullptr, devComm_.ginHandles[0]);
  EXPECT_EQ(0, devComm_.ginNetDeviceTypes[0]);
}

// Each half of the plugin's createContext contract is checked, because a NULL
// anywhere here would surface as a device-side fault instead.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_IncompleteContextFromThePlugin_ReturnsInternalError) {
  const BadContext cases[] = {BadContext::NullGinCtx, BadContext::NullDevHandle, BadContext::NullHandle};
  auto reqs = proxyReqs();
  for (BadContext bad : cases) {
    SCOPED_TRACE(static_cast<int>(bad));
    fake_.badContext = bad;
    ncclDevComm devComm{};
    EXPECT_EQ(ncclInternalError, setup(reqs, &devComm));
    EXPECT_EQ(0, devComm.ginConnectionCount);
  }
}

// A context that was created before the failure is destroyed again rather than
// left behind in the plugin.
TEST_F(GinHostDevCommSetupMicrotest, SetupWithBackend_SecondCreateContextFails_DestroysTheEarlierContext) {
  gin()->backends[0].ginCommCount = 2;
  gin()->backends[0].ginComms[1] = fake_.collCommHandle(1);
  fake_.failCreateContext = {ncclSystemError, 2};

  auto reqs = proxyReqs();
  reqs.ginContextCount = 2;
  EXPECT_EQ(ncclSystemError, setupWithBackend(reqs, &devComm_));
  EXPECT_EQ(1, fake_.destroyCalls.load());
  EXPECT_EQ(0, devComm_.ginConnectionCount);
}

// The producer half of the proxy-affinity pin (AICOMRCCL-1859): the branch that
// first spawns the progress threads stashes comm->cpuAffinity into
// ginState->cpuAffinity, which is the only mask the workers above ever see.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_SpawningTheProxyThreads_StashesCommAffinityForTheWorkers) {
  CPU_ZERO(&comm_->cpuAffinity);
  CPU_SET(5, &comm_->cpuAffinity);  // a distinctive mask, to spot the copy
  g_ncclOsCpuCountValue = 1;        // so the spawned worker takes the pin branch

  ASSERT_EQ(ncclSuccess, setup(proxyReqs(), &devComm_));
  ASSERT_TRUE(gin()->proxyThreadsCreated);  // it took the spawn branch
  EXPECT_TRUE(CPU_EQUAL(&comm_->cpuAffinity, &gin()->cpuAffinity));  // stashed verbatim

  // The worker writes the mask from its own thread. Joining is what makes the write
  // have HAPPENED; the snapshot is what makes reading it safe.
  joinProgressThreads();
  const auto masks = ncclOsSetAffinityMasksSnapshot();
  ASSERT_EQ(1u, masks.size());
  EXPECT_TRUE(CPU_EQUAL(&comm_->cpuAffinity, &masks[0]));
}

// Progress threads are started once; a later devComm joins the existing list
// under the writer lock instead of spawning a second set.
TEST_F(GinHostDevCommSetupMicrotest, DevCommSetup_ProgressThreadsAlreadyRunning_LinksTheDevCommWithoutSpawningMore) {
  auto reqs = proxyReqs();
  ncclDevComm first{};
  ncclDevComm second{};
  ASSERT_EQ(ncclSuccess, setup(reqs, &first));
  ASSERT_TRUE(gin()->proxyThreadsCreated);
  ASSERT_EQ(ncclSuccess, setup(reqs, &second));
  // The third devComm has to walk past both of its predecessors to find the tail.
  ASSERT_EQ(ncclSuccess, setup(reqs, &devComm_));

  EXPECT_FALSE(gin()->thread[1].joinable());  // still just the one worker
  EXPECT_FALSE(gin()->writePending.load());   // the writer lock was released
  int listLength = 0;
  for (auto* dc = gin()->devComms; dc != nullptr; dc = dc->next) listLength++;
  EXPECT_EQ(3, listLength);

  EXPECT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &first));
  EXPECT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &second));
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinDevCommFree -- lookup failures

// The devComms this suite frees are built by ncclGinDevCommSetup, so the list a
// free walks is the one production linked rather than one the test modelled.
class GinHostDevCommFreeMicrotest : public GinHostFixture {
 protected:
  void SetUp() override {
    GinHostFixture::SetUp();
    ASSERT_EQ(ncclSuccess, connectOnce());
    gin()->proxyThreadStopSignal.store(true);  // any spawned worker exits immediately
  }

  ncclDevComm makeDevComm() {
    ncclDevComm devComm{};
    auto reqs = proxyReqs();
    reqs.ginContextCount = gin()->backends[0].ginCommCount;
    EXPECT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                               &devComm, NCCL_VERSION_CODE, /*devCompat=*/nullptr));
    return devComm;
  }
};

// Freeing against an empty list is an internal error, not a crash on a NULL
// list head.
TEST_F(GinHostDevCommFreeMicrotest, DevCommFree_EmptyDevCommList_ReturnsInternalError) {
  ASSERT_EQ(nullptr, gin()->devComms);
  ncclDevComm devComm{};
  EXPECT_EQ(ncclInternalError, ncclGinDevCommFree(comm(), &devComm));
}

// The devComm is looked up by its GIN handle; an unknown handle walks the whole
// list and then fails, leaving the devComms that are on it untouched.
TEST_F(GinHostDevCommFreeMicrotest, DevCommFree_UnknownHandle_ReturnsInternalErrorAndLeavesTheListIntact) {
  ncclDevComm first = makeDevComm();
  ncclDevComm second = makeDevComm();

  ncclDevComm devComm{};
  devComm.ginHandles[0] = reinterpret_cast<void*>(0x999);  // belongs to no devComm
  EXPECT_EQ(ncclInternalError, ncclGinDevCommFree(comm(), &devComm));
  EXPECT_EQ(0, fake_.destroyCalls.load());
  int listLength = 0;
  for (auto* dc = gin()->devComms; dc != nullptr; dc = dc->next) listLength++;
  EXPECT_EQ(2, listLength) << "a failed lookup unlinked a devComm";

  EXPECT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &first));
  EXPECT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), &second));
}

// A plugin that fails to destroy a context surfaces that status to the caller,
// and the devComm stays off the list: the free is not retryable.
TEST_F(GinHostDevCommFreeMicrotest, DevCommFree_DestroyContextFails_PropagatesTheStatusAndStillUnlinks) {
  ncclDevComm devComm = makeDevComm();
  fake_.failDestroyContext = {ncclSystemError, 1};

  EXPECT_EQ(ncclSystemError, ncclGinDevCommFree(comm(), &devComm));
  // The devComm was already unlinked, so the list -- not this test -- owns nothing.
  EXPECT_EQ(nullptr, gin()->devComms);
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinHostFinalize

class GinHostFinalizeMicrotest : public GinHostFixture {};

// Finalizing a comm that never connected touches no plugin state.
TEST_F(GinHostFinalizeMicrotest, HostFinalize_CommNeverConnected_TouchesNoPluginState) {
  ASSERT_FALSE(gin()->connected);
  EXPECT_EQ(ncclSuccess, ncclGinHostFinalize(comm()));
  EXPECT_EQ(0, fake_.closeCollCalls);
}

// Finalize closes every connection and clears the per-comm GIN state, so a later
// ncclGinConnectOnce cannot reuse a released connection.
TEST_F(GinHostFinalizeMicrotest, HostFinalize_ConnectedComm_ClosesEveryConnectionAndClearsTheState) {
  nthreadsParam_ = 2;
  ASSERT_EQ(ncclSuccess, connectOnce());
  ASSERT_EQ(2, gin()->backends[0].ginCommCount);

  ASSERT_EQ(ncclSuccess, ncclGinHostFinalize(comm()));

  EXPECT_EQ(2, fake_.closeCollCalls);
  EXPECT_FALSE(gin()->connected);
  EXPECT_TRUE(gin()->backends[0].closed);
  // AICOMRCCL-2739: numActiveBackends and ginInstance deliberately survive, so the
  // comm's ncclGinFinalize can still reach the plugin's finalize().
  EXPECT_EQ(1, gin()->numActiveBackends);
}

// A progress-thread slot that was never spawned is skipped rather than joined.
TEST_F(GinHostFinalizeMicrotest, HostFinalize_ProgressThreadSlotNeverSpawned_SkipsTheJoin) {
  ASSERT_EQ(ncclSuccess, connectOnce());
  gin()->proxyThreadsCreated = true;  // ... but no std::thread was ever started
  ASSERT_FALSE(gin()->thread[0].joinable());

  EXPECT_EQ(ncclSuccess, ncclGinHostFinalize(comm()));
}

// A connection slot that is already empty is skipped instead of being closed a
// second time.
TEST_F(GinHostFinalizeMicrotest, HostFinalize_ConnectionSlotAlreadyClosed_SkipsIt) {
  nthreadsParam_ = 2;
  ASSERT_EQ(ncclSuccess, connectOnce());
  gin()->backends[0].ginComms[1] = nullptr;

  ASSERT_EQ(ncclSuccess, ncclGinHostFinalize(comm()));
  EXPECT_EQ(1, fake_.closeCollCalls);
}

// A close that fails surfaces to the caller instead of being swallowed by the
// teardown path, but teardown still runs to the end: the remaining connections
// are closed and the state is cleared, because there is no second chance to
// release them.
TEST_F(GinHostFinalizeMicrotest, HostFinalize_CloseCollFails_PropagatesTheStatusAndStillFinishesTheTeardown) {
  nthreadsParam_ = 2;  // a second connection, to show the walk continued
  ASSERT_EQ(ncclSuccess, connectOnce());
  ASSERT_EQ(2, gin()->backends[0].ginCommCount);
  fake_.failCloseColl = {ncclSystemError, 1};

  EXPECT_EQ(ncclSystemError, ncclGinHostFinalize(comm()));

  EXPECT_EQ(2, fake_.closeCollCalls);                   // the second handle is still closed
  EXPECT_EQ(nullptr, gin()->backends[0].ginComms[0]);   // ... and every slot is cleared
  EXPECT_FALSE(gin()->connected);                       // ... and the state is still reset
  EXPECT_TRUE(gin()->finalized);
}

// HostFinalize joins every progress thread before it returns. A worker held
// inside ginProgress makes that join visible: deleting the join would let
// finalize return while the worker is still in the call. The post-join memset
// of ginState cannot be used instead, because it stops progress even if the
// threads were never joined.
TEST_F(GinHostFinalizeMicrotest, HostFinalize_WorkerInsideGinProgress_WaitsForEveryProgressThread) {
  nthreadsParam_ = 2;
  ASSERT_EQ(ncclSuccess, connectOnce());
  ncclDevComm devComm{};
  auto reqs = proxyReqs();
  reqs.ginContextCount = gin()->backends[0].ginCommCount;
  ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                             &devComm, NCCL_VERSION_CODE, /*devCompat=*/nullptr));
  ASSERT_TRUE(gin()->thread[0].joinable());
  ASSERT_TRUE(gin()->thread[1].joinable());

  struct ncclGinStateDevComm* dc = gin()->devComms;
  gin()->connected = true;
  fake_.holdProgress.store(1, std::memory_order_release);
  ASSERT_TRUE(waitUntil([&] { return fake_.progressHolders.load(std::memory_order_acquire) > 0; }))
      << "no progress thread entered ginProgress";

  std::atomic<bool> finalizeDone{false};
  ncclResult_t finalizeSt = ncclInternalError;
  std::thread fin([&] {
    finalizeSt = ncclGinHostFinalize(comm());
    finalizeDone.store(true, std::memory_order_release);
  });
  // Release the held worker and join finalize on every exit, including a fatal
  // ASSERT.
  ScopeExit finalizeGuard([&] {
    fake_.holdProgress.store(0, std::memory_order_release);
    if (fin.joinable()) fin.join();
    std::free(dc);
  });

  ASSERT_TRUE(waitUntil([&] { return gin()->proxyThreadStopSignal.load(); }))
      << "HostFinalize did not reach the progress-thread join";
  EXPECT_FALSE(finalizeDone.load(std::memory_order_acquire))
      << "HostFinalize returned while a worker was still inside ginProgress";
  fake_.holdProgress.store(0, std::memory_order_release);
  ASSERT_TRUE(waitUntil([&] { return finalizeDone.load(std::memory_order_acquire); }))
      << "HostFinalize did not return after the worker left ginProgress";
  EXPECT_EQ(ncclSuccess, finalizeSt);
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinRegister / ncclGinDeregister

class GinHostRegisterMicrotest : public GinHostFixture {
 protected:
  void* hostWins_[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS] = {};
  ncclGinWindow_t devWins_[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS] = {};
  uint32_t winGenerations_[NCCL_GIN_MAX_ACTIVE_BACKENDS] = {};
  char buffer_[64] = {};

  void SetUp() override {
    GinHostFixture::SetUp();
    configureBackend(0, 2);
  }

  void TearDown() override {
    g_hostSegmentFdLookup = [](uintptr_t, size_t, uint64_t*) { return -1; };
    for (int& fd : ownerPipe_) {
      if (fd >= 0) close(fd);
      fd = -1;
    }
    GinHostFixture::TearDown();
  }

  // Publishes an owner fd for buffer_, as the dev runtime does for a host segment. Like the real lookup, each
  // call hands out a dup that the caller owns; lookedUpFds_ records them.
  void publishOwnerFd(uint64_t offset) {
    ASSERT_EQ(0, pipe(ownerPipe_));
    g_hostSegmentFdLookup = [this, offset](uintptr_t addr, size_t len, uint64_t* off) {
      if (addr != reinterpret_cast<uintptr_t>(buffer_) || len != sizeof(buffer_)) return -1;
      *off = offset;
      int fd = dup(ownerPipe_[0]);
      lookedUpFds_.push_back(fd);
      return fd;
    };
  }

  static bool fdIsOpen(int fd) { return fcntl(fd, F_GETFD) != -1; }

  int ownerPipe_[2] = {-1, -1};
  std::vector<int> lookedUpFds_;

  // One backend with `ginCommCount` connections, each with its own collComm so a
  // test can tell which connection a registration landed on.
  void configureBackend(int backendIdx, int ginCommCount) {
    auto& backend = gin()->backends[backendIdx];
    backend.ginType = NCCL_GIN_TYPE_PROXY;
    backend.ncclGin = &vtable_;
    backend.ginCommCount = ginCommCount;
    for (int i = 0; i < ginCommCount; i++) {
      backend.ginComms[i] = collCommFor(backendIdx, i);
      backend.ginProps[i].ptrSupport = NCCL_PTR_CUDA;
    }
  }

  // A tagged collComm handle per (backend, connection), from the fake's own
  // pool, so the plugin entry points recover the fake from it the same way they
  // would from a handle connect() handed out.
  void* collCommFor(int backendIdx, int commIdx) {
    return fake_.collCommHandle(backendIdx * NCCL_GIN_MAX_CONNECTIONS + commIdx);
  }

  ncclResult_t registerWindow(int winFlags = 0, bool multiSegment = false, int memType = NCCL_PTR_CUDA) {
    return ncclGinRegister(comm(), buffer_, sizeof(buffer_), hostWins_, devWins_, winGenerations_, winFlags,
                           multiSegment, memType);
  }

  ncclResult_t deregisterWindow() { return ncclGinDeregister(comm(), hostWins_, winGenerations_); }

  // One GIN window over several physical segments, with DMA-BUF on every connection.
  ncclResult_t registerMultiSegWindow() {
    auto& backend = gin()->backends[0];
    for (int i = 0; i < backend.ginCommCount; i++) backend.ginProps[i].ptrSupport |= NCCL_PTR_DMABUF;
    return rcclGinRegisterMultiSeg(comm(), buffer_, sizeof(buffer_), hostWins_, devWins_, winGenerations_,
                                   /*winFlags=*/0, NCCL_PTR_CUDA);
  }
};

// Every connection of every active backend gets its own registration, and the
// handles land in that connection's slot.
TEST_F(GinHostRegisterMicrotest, Register_MultipleActiveBackends_RegistersOnEveryConnectionOfEachOne) {
  gin()->numActiveBackends = 2;
  configureBackend(1, 1);

  ASSERT_EQ(ncclSuccess, registerWindow());

  ASSERT_EQ(3u, fake_.regMrCalls.size());
  EXPECT_EQ(collCommFor(0, 0), fake_.regMrCalls[0].collComm);
  EXPECT_EQ(collCommFor(0, 1), fake_.regMrCalls[1].collComm);
  EXPECT_EQ(collCommFor(1, 0), fake_.regMrCalls[2].collComm);
  EXPECT_EQ(buffer_, fake_.regMrCalls[0].address);
  EXPECT_EQ(sizeof(buffer_), fake_.regMrCalls[0].size);
  // Backend 1's single connection is addressed by its own block of slots.
  EXPECT_NE(nullptr, hostWins_[0]);
  EXPECT_NE(nullptr, hostWins_[1]);
  EXPECT_NE(nullptr, hostWins_[NCCL_GIN_MAX_CONNECTIONS]);
  EXPECT_NE(nullptr, devWins_[NCCL_GIN_MAX_CONNECTIONS]);
  EXPECT_EQ(nullptr, hostWins_[2]);  // unused connections stay empty
}

// The memory type the caller registered is handed to the plugin unchanged.
TEST_F(GinHostRegisterMicrotest, Register_MemoryTypeGiven_PassesItToThePluginUnchanged) {
  ASSERT_EQ(ncclSuccess, registerWindow(/*winFlags=*/0, /*multiSegment=*/false, NCCL_PTR_HOST));
  ASSERT_FALSE(fake_.regMrCalls.empty());
  EXPECT_EQ(NCCL_PTR_HOST, fake_.regMrCalls[0].memType);
}

// A strictly-ordered window must be registered with strong ordering forced on
// the NIC.
TEST_F(GinHostRegisterMicrotest, Register_StrictOrderingWindow_ForcesStrongOrdering) {
  ASSERT_EQ(ncclSuccess, registerWindow(NCCL_WIN_STRICT_ORDERING));
  ASSERT_FALSE(fake_.regMrCalls.empty());
  for (const auto& call : fake_.regMrCalls) EXPECT_EQ(NCCL_NET_MR_FLAG_FORCE_SO, call.mrFlags);
}

// Without that flag no ordering constraint is imposed.
TEST_F(GinHostRegisterMicrotest, Register_OrdinaryWindow_RegistersWithoutMrFlags) {
  ASSERT_EQ(ncclSuccess, registerWindow());
  ASSERT_FALSE(fake_.regMrCalls.empty());
  for (const auto& call : fake_.regMrCalls) EXPECT_EQ(0u, call.mrFlags);
}

// A multi-segment buffer needs DMABUF on every connection; one connection
// without it rejects the whole registration before anything is registered.
TEST_F(GinHostRegisterMicrotest, Register_MultiSegmentWithoutDmabufOnEveryConnection_ReturnsInvalidArgumentBeforeRegistering) {
  gin()->backends[0].ginProps[0].ptrSupport |= NCCL_PTR_DMABUF;  // only the first connection

  EXPECT_EQ(ncclInvalidArgument, registerWindow(/*winFlags=*/0, /*multiSegment=*/true));
  EXPECT_TRUE(fake_.regMrCalls.empty());
}

// With DMABUF everywhere the multi-segment registration proceeds normally.
TEST_F(GinHostRegisterMicrotest, Register_MultiSegmentWithDmabufEverywhere_RegistersEveryConnection) {
  for (int i = 0; i < 2; i++) gin()->backends[0].ginProps[i].ptrSupport |= NCCL_PTR_DMABUF;

  EXPECT_EQ(ncclSuccess, registerWindow(/*winFlags=*/0, /*multiSegment=*/true));
  EXPECT_EQ(2u, fake_.regMrCalls.size());
}

// An owner fd that is published but cannot be duplicated fails the registration with a clear error, instead of
// taking the plain path, which cannot register an imported host handle.
TEST_F(GinHostRegisterMicrotest, Register_OwnerFdDupFails_ReturnsSystemErrorWithoutRegistering) {
  vtable_.regMrSymDmaBuf = &FakeGin::RegMrSymDmaBuf;
  g_hostSegmentFdLookup = [](uintptr_t, size_t, uint64_t*) { return RCCL_HOST_SEGMENT_FD_DUP_FAILED; };

  EXPECT_EQ(ncclSystemError, registerWindow(/*winFlags=*/0, /*multiSegment=*/false, NCCL_PTR_HOST));
  EXPECT_TRUE(fake_.regMrCalls.empty());
  EXPECT_TRUE(fake_.regMrDmaBufCalls.empty());
}

// A published owner fd goes to regMrSymDmaBuf on every connection, at its offset.
TEST_F(GinHostRegisterMicrotest, Register_OwnerFdPublished_RegistersEveryConnectionThroughRegMrSymDmaBuf) {
  vtable_.regMrSymDmaBuf = &FakeGin::RegMrSymDmaBuf;
  publishOwnerFd(/*offset=*/4096);

  ASSERT_EQ(ncclSuccess, registerWindow(/*winFlags=*/0, /*multiSegment=*/false, NCCL_PTR_HOST));
  ASSERT_EQ(1u, lookedUpFds_.size());
  ASSERT_GE(lookedUpFds_[0], 0);
  ASSERT_EQ(2u, fake_.regMrDmaBufCalls.size());
  for (int i = 0; i < 2; i++) {
    EXPECT_EQ(collCommFor(0, i), fake_.regMrDmaBufCalls[i].collComm);
    EXPECT_EQ(lookedUpFds_[0], fake_.regMrDmaBufCalls[i].fd);
    EXPECT_EQ(4096u, fake_.regMrDmaBufCalls[i].offset);
    EXPECT_EQ(NCCL_PTR_HOST, fake_.regMrCalls[i].memType);
    EXPECT_NE(nullptr, hostWins_[i]);
  }
  EXPECT_FALSE(fdIsOpen(lookedUpFds_[0])) << "the looked-up dup is closed once every connection registered";
}

// The looked-up dup is closed on the failure paths too: a missing window and a multi-segment window without
// DMA-BUF everywhere.
TEST_F(GinHostRegisterMicrotest, Register_OwnerFdPublished_ClosesTheLookedUpFdWhenRegistrationFails) {
  vtable_.regMrSymDmaBuf = &FakeGin::RegMrSymDmaBuf;
  publishOwnerFd(/*offset=*/0);

  fake_.regMrSymReturnsNullWindow = true;
  EXPECT_EQ(ncclSystemError, registerWindow(/*winFlags=*/0, /*multiSegment=*/false, NCCL_PTR_HOST));
  fake_.regMrSymReturnsNullWindow = false;
  EXPECT_EQ(ncclInvalidArgument, registerWindow(/*winFlags=*/0, /*multiSegment=*/true, NCCL_PTR_HOST));

  ASSERT_EQ(2u, lookedUpFds_.size());
  for (int fd : lookedUpFds_) {
    ASSERT_GE(fd, 0);
    EXPECT_FALSE(fdIsOpen(fd));
  }
}

// Without a published fd, or without the DMA-BUF entry point, registration stays on regMrSym.
TEST_F(GinHostRegisterMicrotest, Register_NoOwnerFdOrNoDmaBufEntryPoint_RegistersThroughRegMrSym) {
  vtable_.regMrSymDmaBuf = &FakeGin::RegMrSymDmaBuf;
  ASSERT_EQ(ncclSuccess, registerWindow());
  EXPECT_EQ(2u, fake_.regMrCalls.size());
  EXPECT_TRUE(fake_.regMrDmaBufCalls.empty());
  ASSERT_EQ(ncclSuccess, deregisterWindow());

  vtable_.regMrSymDmaBuf = nullptr;
  publishOwnerFd(/*offset=*/0);
  ASSERT_EQ(ncclSuccess, registerWindow(/*winFlags=*/0, /*multiSegment=*/false, NCCL_PTR_HOST));
  EXPECT_EQ(4u, fake_.regMrCalls.size());
  EXPECT_TRUE(fake_.regMrDmaBufCalls.empty());
  ASSERT_EQ(1u, lookedUpFds_.size());
  EXPECT_FALSE(fdIsOpen(lookedUpFds_[0]));
}

// With comm->rcclMultiSegRma a GIN proxy gets fd -1 (offset 0, the export flags) on every
// connection, so its per-segment RMA backend walks the segments instead of one whole-range export.
TEST_F(GinHostRegisterMicrotest, RegisterMultiSeg_FlagOnProxyBackend_PassesFdMinusOneOnEveryConnection) {
  vtable_.regMrSymDmaBuf = &FakeGin::RegMrSymDmaBuf;
  comm()->rcclMultiSegRma = true;

  ASSERT_EQ(ncclSuccess, registerMultiSegWindow());
  ASSERT_EQ(2u, fake_.regMrDmaBufCalls.size());
  for (int i = 0; i < 2; i++) {
    EXPECT_EQ(collCommFor(0, i), fake_.regMrDmaBufCalls[i].collComm);
    EXPECT_EQ(-1, fake_.regMrDmaBufCalls[i].fd);
    EXPECT_EQ(0u, fake_.regMrDmaBufCalls[i].offset);
    EXPECT_EQ(NCCL_PTR_CUDA, fake_.regMrCalls[i].memType);
    EXPECT_NE(nullptr, hostWins_[i]);
  }
}

// Flag off, or a backend that is not the GIN proxy, keeps the plain registration.
TEST_F(GinHostRegisterMicrotest, RegisterMultiSeg_FlagOffOrNonProxyBackend_RegistersThroughRegMrSym) {
  vtable_.regMrSymDmaBuf = &FakeGin::RegMrSymDmaBuf;
  ASSERT_EQ(ncclSuccess, registerMultiSegWindow());
  EXPECT_EQ(2u, fake_.regMrCalls.size());
  EXPECT_TRUE(fake_.regMrDmaBufCalls.empty());
  ASSERT_EQ(ncclSuccess, deregisterWindow());

  comm()->rcclMultiSegRma = true;
  gin()->backends[0].ginType = NCCL_GIN_TYPE_ANVIL_SDMA;
  ASSERT_EQ(ncclSuccess, registerMultiSegWindow());
  EXPECT_EQ(4u, fake_.regMrCalls.size());
  EXPECT_TRUE(fake_.regMrDmaBufCalls.empty());
}

// A plugin that reports success but hands back no window is treated as a
// failure rather than storing a NULL window.
TEST_F(GinHostRegisterMicrotest, Register_PluginReturnsNoWindow_ReturnsSystemError) {
  fake_.regMrSymReturnsNullWindow = true;
  EXPECT_EQ(ncclSystemError, registerWindow());
  EXPECT_EQ(1u, fake_.regMrCalls.size());  // stops at the first bad connection
}

// A failing registration surfaces the plugin's status and stops there: the
// remaining connections are left unregistered rather than half-populated.
TEST_F(GinHostRegisterMicrotest, Register_RegistrationFails_PropagatesTheStatusAndStopsAtThatConnection) {
  void* const poison = reinterpret_cast<void*>(0xDEAD);
  for (auto& win : hostWins_) win = poison;
  fake_.failRegMrSym = {ncclInternalError, 1};

  EXPECT_EQ(ncclInternalError, registerWindow());

  EXPECT_EQ(1u, fake_.regMrCalls.size());  // the second connection is never asked
  EXPECT_EQ(poison, hostWins_[1]);         // ... so its slot is untouched
}

// Deregistration mirrors registration: one call per populated slot.
TEST_F(GinHostRegisterMicrotest, Deregister_PopulatedSlots_DeregistersEachOne) {
  ASSERT_EQ(ncclSuccess, registerWindow());
  void* const win0 = hostWins_[0];
  void* const win1 = hostWins_[1];

  ASSERT_EQ(ncclSuccess, deregisterWindow());

  ASSERT_EQ(2u, fake_.deregMrCalls.size());
  EXPECT_EQ(std::make_pair(collCommFor(0, 0), win0), fake_.deregMrCalls[0]);
  EXPECT_EQ(std::make_pair(collCommFor(0, 1), win1), fake_.deregMrCalls[1]);
}

// Each backend's windows live in its own block of slots, so a second backend is
// deregistered with the windows it was registered with.
TEST_F(GinHostRegisterMicrotest, Deregister_MultipleActiveBackends_DeregistersEachBackendsOwnSlots) {
  gin()->numActiveBackends = 2;
  configureBackend(1, 1);
  ASSERT_EQ(ncclSuccess, registerWindow());
  void* const win0 = hostWins_[0];
  void* const win1 = hostWins_[1];
  void* const backend1Win = hostWins_[NCCL_GIN_MAX_CONNECTIONS];
  ASSERT_NE(nullptr, backend1Win);

  ASSERT_EQ(ncclSuccess, deregisterWindow());

  ASSERT_EQ(3u, fake_.deregMrCalls.size());
  EXPECT_EQ(std::make_pair(collCommFor(0, 0), win0), fake_.deregMrCalls[0]);
  EXPECT_EQ(std::make_pair(collCommFor(0, 1), win1), fake_.deregMrCalls[1]);
  EXPECT_EQ(std::make_pair(collCommFor(1, 0), backend1Win), fake_.deregMrCalls[2]);
}

// A connection that was never registered has an empty slot, which is skipped
// rather than deregistered as a NULL window.
TEST_F(GinHostRegisterMicrotest, Deregister_EmptySlot_IsNotDeregistered) {
  ASSERT_EQ(ncclSuccess, registerWindow());
  void* const win1 = hostWins_[1];
  hostWins_[0] = nullptr;

  ASSERT_EQ(ncclSuccess, deregisterWindow());

  ASSERT_EQ(1u, fake_.deregMrCalls.size());
  EXPECT_EQ(win1, fake_.deregMrCalls[0].second);
}

// Registration records the connection generation its windows belong to, so a
// later deregister can tell whether those handles are still the live ones.
TEST_F(GinHostRegisterMicrotest, Register_Succeeds_StampsTheBackendsCurrentConnectGeneration) {
  gin()->backends[0].connectGeneration = 7;

  ASSERT_EQ(ncclSuccess, registerWindow());

  EXPECT_EQ(7u, winGenerations_[0]);
}

// A backend that reconnected after the window was registered has handles from a
// connection the plugin already closed, so its slots are left alone rather than
// deregistered against the new comms.
TEST_F(GinHostRegisterMicrotest, Deregister_BackendReconnectedSinceRegistration_SkipsItsSlots) {
  ASSERT_EQ(ncclSuccess, registerWindow());
  gin()->backends[0].connectGeneration++;

  ASSERT_EQ(ncclSuccess, deregisterWindow());

  EXPECT_TRUE(fake_.deregMrCalls.empty());
}

// A failing deregistration surfaces the plugin's status and stops the walk
// there, same as registration.
TEST_F(GinHostRegisterMicrotest, Deregister_DeregistrationFails_PropagatesTheStatusAndStopsAtThatSlot) {
  ASSERT_EQ(ncclSuccess, registerWindow());
  fake_.failDeregMrSym = {ncclSystemError, 1};

  EXPECT_EQ(ncclSystemError, deregisterWindow());

  EXPECT_EQ(1u, fake_.deregMrCalls.size());  // the second slot is left registered
}

////////////////////////////////////////////////////////////////////////////////
// ncclGinQueryLastError

// Like the free suite, the list walked here is built by ncclGinDevCommSetup --
// two GIN connections per devComm, so "asked every context" and "stopped early"
// are distinguishable.
class GinHostQueryLastErrorMicrotest : public GinHostFixture {
 protected:
  std::vector<std::unique_ptr<ncclDevComm>> devComms_;

  void SetUp() override {
    GinHostFixture::SetUp();
    nthreadsParam_ = 2;
    ASSERT_EQ(ncclSuccess, connectOnce());
    ASSERT_EQ(2, gin()->backends[0].ginCommCount);
    gin()->proxyThreadStopSignal.store(true);  // any spawned worker exits immediately
  }

  void addDevComm() {
    devComms_.push_back(std::make_unique<ncclDevComm>());
    auto reqs = proxyReqs();
    reqs.ginContextCount = gin()->backends[0].ginCommCount;
    ASSERT_EQ(ncclSuccess, ncclGinDevCommSetup(comm(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                               devComms_.back().get(), NCCL_VERSION_CODE, /*devCompat=*/nullptr));
  }

  void TearDown() override {
    for (auto& dc : devComms_) EXPECT_EQ(ncclSuccess, ncclGinDevCommFree(comm(), dc.get()));
    GinHostFixture::TearDown();
  }
};

// With nothing registered there is nothing to ask, and the answer is "no error".
TEST_F(GinHostQueryLastErrorMicrotest, QueryLastError_NoDevComms_ReportsNoError) {
  ASSERT_EQ(nullptr, gin()->devComms);
  bool hasError = true;
  EXPECT_EQ(ncclSuccess, ncclGinQueryLastError(gin(), &hasError));
  EXPECT_FALSE(hasError);
  EXPECT_EQ(0, fake_.queryCalls);
}

// Every context of every devComm is asked, including the ones that do not need
// proxy progress -- that is the only way a device-initiated backend reports.
TEST_F(GinHostQueryLastErrorMicrotest, QueryLastError_NoContextReportsAnError_AsksEveryContextOfEveryDevComm) {
  addDevComm();
  fake_.needsProxyProgress = false;  // a device-initiated devComm, never progressed
  addDevComm();

  bool hasError = true;
  EXPECT_EQ(ncclSuccess, ncclGinQueryLastError(gin(), &hasError));
  EXPECT_FALSE(hasError);
  EXPECT_EQ(4, fake_.queryCalls);  // 2 devComms x 2 connections
}

// The first context reporting an error ends the walk: the caller only needs to
// know that something failed.
TEST_F(GinHostQueryLastErrorMicrotest, QueryLastError_AContextReportsAnError_StopsAtThatContext) {
  addDevComm();
  addDevComm();
  fake_.queryErrorOnCall = 2;

  bool hasError = false;
  EXPECT_EQ(ncclSuccess, ncclGinQueryLastError(gin(), &hasError));
  EXPECT_TRUE(hasError);
  EXPECT_EQ(2, fake_.queryCalls);  // the remaining three contexts are never asked
}

// A query that fails outright is a different thing from a query that reports an
// error: the plugin's status surfaces, the walk stops, and the caller is not
// told an error was found.
TEST_F(GinHostQueryLastErrorMicrotest, QueryLastError_QueryFails_PropagatesTheStatusAndReportsNoError) {
  addDevComm();
  fake_.failQueryLastError = {ncclSystemError, 1};

  bool hasError = true;  // pre-poisoned, so "left false" is a real assertion
  EXPECT_EQ(ncclSystemError, ncclGinQueryLastError(gin(), &hasError));
  EXPECT_FALSE(hasError);
  EXPECT_EQ(1, fake_.queryCalls);  // the devComm's second connection is never asked
}

// Records the peerArray ginDevCommSetupWithBackend hands to createContext (GIN v15
// replaced the plugin's rankStride with a sorted list of connected-group peers).
// needsProxyProgress stays off so a successful setup does not spawn workers.
struct CapturedGinConfig {
  int calls = 0;
  std::vector<int> peers;
  ncclNetDeviceHandle_t devHandle{};
};
CapturedGinConfig* g_capturedGinConfig = nullptr;

ncclResult_t CaptureStrideCreateContext(void* /*collComm*/, ncclGinConfig_t* config, void** ginCtx,
                                         ncclNetDeviceHandle_t** devHandle) {
  g_capturedGinConfig->calls++;
  // Copied: production frees the array once setup returns.
  g_capturedGinConfig->peers.assign(config->peerArray,
                                    config->peerArray + (config->peerArray ? config->peerArrayCount : 0));
  g_capturedGinConfig->devHandle.handle = reinterpret_cast<void*>(0x21);
  g_capturedGinConfig->devHandle.needsProxyProgress = 0;
  *ginCtx = reinterpret_cast<void*>(0x11);
  *devHandle = &g_capturedGinConfig->devHandle;
  return ncclSuccess;
}

ncclResult_t CaptureStrideDestroyContext(void* /*ginCtx*/) { return ncclSuccess; }

// NCCL_GIN_CONNECTION_CUSTOM_STRIDE: the requested world-rank stride must be
// positive, no larger than the rail team, and a multiple of the stride the
// communicator actually connected. The plugin sees the peers at that stride from
// this rank, indexed in units of the connected group and sorted.
class GinHostCustomStrideMicrotest : public ::testing::Test {
protected:
  std::unique_ptr<ncclComm> comm_ = std::make_unique<ncclComm>();
  std::unique_ptr<ncclSharedResources> sr_ = std::make_unique<ncclSharedResources>();
  CapturedGinConfig captured_;
  ncclGin_t vtable_{};
  ncclDevComm devComm_{};

  void SetUp() override {
    // Installs g_ncclTeamRail so it reports g_railStride. The default rail team
    // is the zero team, which would reject every positive custom stride. Doing
    // this here keeps the filter GinHostCustomStrideMicrotest.* working on its own.
    ResetGinHostGlobals();
    g_railStride = 4;
    g_capturedGinConfig = &captured_;

    comm_->sharedRes = sr_.get();
    comm_->contiguousRanksPerHost = 1;
    // Eight ranks so every stride under test divides the comm (setup now rejects one
    // that does not), and rank 1 so a peer list anchored at rank 0 would show.
    comm_->nRanks = 8;
    comm_->rank = 1;

    struct ncclGinState& ginState = comm_->ginState;
    ginState.ginConnectionType = NCCL_GIN_CONNECTION_FULL;  // connectedStride == 1
    ginState.proxyNthreads = 1;
    ginState.proxyThreadsCreated = true;  // do not spawn progress threads
    ginState.proxyThreadStopSignal.store(true);

    vtable_.name = "fake-gin-stride";
    vtable_.createContext = &CaptureStrideCreateContext;
    vtable_.destroyContext = &CaptureStrideDestroyContext;

    struct ncclGinBackendState& backend = ginState.backends[0];
    backend.ginType = NCCL_GIN_TYPE_PROXY;
    backend.ncclGin = &vtable_;
    backend.ginCommCount = 1;
    backend.ginComms[0] = reinterpret_cast<void*>(0x10);
  }

  void TearDown() override {
    struct ncclGinState& ginState = comm_->ginState;
    if (ginState.devComms != nullptr) {
      EXPECT_EQ(ncclSuccess, ncclGinDevCommFree(comm_.get(), &devComm_));
    }
    g_capturedGinConfig = nullptr;
    ResetGinHostGlobals();
  }

  ncclDevCommRequirements MakeReqs(ncclGinConnectionType_t connectionType, int customStride) {
    ncclDevCommRequirements reqs{};
    reqs.ginContextCount = 1;
    reqs.ginConnectionType = connectionType;
    reqs.ginCustomStride = customStride;
    reqs.ginTrafficClass = NCCL_CONFIG_UNDEF_INT;
    reqs.ginSignalCount = 3;
    return reqs;
  }

  ncclResult_t Setup(const ncclDevCommRequirements& reqs) {
    return ginDevCommSetupWithBackend(comm_.get(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                      &devComm_, /*deviceCodeVersion=*/0,
                                      /*devCompat=*/nullptr,
                                      &comm_->ginState.backends[0]);
  }
};

TEST_F(GinHostCustomStrideMicrotest, FullConnectivity_PassesCustomStrideToPlugin) {
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_CUSTOM_STRIDE, /*customStride=*/2);

  ASSERT_EQ(ncclSuccess, Setup(reqs));

  EXPECT_EQ(1, captured_.calls);
  // Every second world rank from rank 1, in connected-group units (connectedStride 1).
  EXPECT_EQ((std::vector<int>{1, 3, 5, 7}), captured_.peers);
  EXPECT_EQ(1, devComm_.ginConnectionStride);
  EXPECT_EQ(idivRcp32(1), devComm_.ginConnectionStride_rcp32);
  EXPECT_EQ(2, devComm_.ginContextStride);
}

TEST_F(GinHostCustomStrideMicrotest, RailConnectivity_ScalesPluginStrideByConnectedGroup) {
  comm_->ginState.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;
  comm_->contiguousRanksPerHost = 2;  // connectedStride
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_CUSTOM_STRIDE, /*customStride=*/4);

  ASSERT_EQ(ncclSuccess, Setup(reqs));

  EXPECT_EQ(1, captured_.calls);
  // World ranks 1 and 5, divided by the two ranks per connected group.
  EXPECT_EQ((std::vector<int>{0, 2}), captured_.peers);
  EXPECT_EQ(2, devComm_.ginConnectionStride);
  EXPECT_EQ(idivRcp32(2), devComm_.ginConnectionStride_rcp32);
  EXPECT_EQ(4, devComm_.ginContextStride);
}

TEST_F(GinHostCustomStrideMicrotest, RejectsStrideZero) {
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_CUSTOM_STRIDE, /*customStride=*/0);

  EXPECT_EQ(ncclInvalidUsage, Setup(reqs));
  EXPECT_EQ(0, captured_.calls);
  EXPECT_EQ(0, devComm_.ginConnectionStride);
  EXPECT_EQ(0, devComm_.ginContextStride);
}

TEST_F(GinHostCustomStrideMicrotest, RejectsStrideGreaterThanRail) {
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_CUSTOM_STRIDE, /*customStride=*/8);

  EXPECT_EQ(ncclInvalidUsage, Setup(reqs));
  EXPECT_EQ(0, captured_.calls);
  EXPECT_EQ(0, devComm_.ginContextStride);
}

// ncclDevCommCreate reports this rejection as ncclInternalError. The helper
// returns ncclInvalidUsage, and ncclGinDevCommSetup returns ncclInternalError
// after that backend fails. numActiveBackends is 1 so the stride check runs;
// with no backends the same code comes back without reaching it.
TEST_F(GinHostCustomStrideMicrotest, OverRailStride_PublicSetupReturnsInternalError) {
  comm_->ginState.numActiveBackends = 1;
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_CUSTOM_STRIDE, /*customStride=*/8);

  EXPECT_EQ(ncclInternalError, ncclGinDevCommSetup(comm_.get(), &reqs, /*resReqs=*/nullptr, /*barrierReqs=*/nullptr, 0,
                                                   &devComm_, /*deviceCodeVersion=*/0, /*devCompat=*/nullptr));
  EXPECT_EQ(0, captured_.calls);
  EXPECT_EQ(0, devComm_.ginContextStride);
}

TEST_F(GinHostCustomStrideMicrotest, RejectsStrideNotMultipleOfConnectedStride) {
  comm_->ginState.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;
  comm_->contiguousRanksPerHost = 2;
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_CUSTOM_STRIDE, /*customStride=*/1);

  EXPECT_EQ(ncclInvalidUsage, Setup(reqs));
  EXPECT_EQ(0, captured_.calls);
  EXPECT_EQ(0, devComm_.ginContextStride);
}

TEST_F(GinHostCustomStrideMicrotest, RailConnectionType_UsesRailStride) {
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_RAIL, /*customStride=*/1);

  ASSERT_EQ(ncclSuccess, Setup(reqs));

  EXPECT_EQ(1, captured_.calls);
  EXPECT_EQ((std::vector<int>{1, 5}), captured_.peers);  // rail stride 4 from rank 1
  EXPECT_EQ(1, devComm_.ginConnectionStride);
  EXPECT_EQ(g_railStride, devComm_.ginContextStride);
}

TEST_F(GinHostCustomStrideMicrotest, OtherConnectionType_IgnoresCustomStride) {
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_FULL, /*customStride=*/2);

  ASSERT_EQ(ncclSuccess, Setup(reqs));

  EXPECT_EQ(1, captured_.calls);
  EXPECT_EQ((std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}), captured_.peers);  // every rank
  EXPECT_EQ(1, devComm_.ginConnectionStride);
  EXPECT_EQ(1, devComm_.ginContextStride);
}

TEST_F(GinHostCustomStrideMicrotest, RejectsStrideThatDoesNotDivideTheComm) {
  comm_->nRanks = 6;
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_CUSTOM_STRIDE, /*customStride=*/4);

  EXPECT_EQ(ncclInvalidUsage, Setup(reqs));
  EXPECT_EQ(0, captured_.calls);
}

// NCCL_GIN_CONNECTION_CUSTOM_ARRAY: the caller's world ranks reach the plugin
// sorted, and the context stride is the -1 that marks barriers unsupported.
TEST_F(GinHostCustomStrideMicrotest, CustomArray_PassesTheSortedPeersToThePlugin) {
  int peers[] = {6, 1, 3};
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_CUSTOM_ARRAY, /*customStride=*/0);
  reqs.ginCustomArray = peers;
  reqs.ginCustomArrayCount = 3;

  ASSERT_EQ(ncclSuccess, Setup(reqs));

  EXPECT_EQ(1, captured_.calls);
  EXPECT_EQ((std::vector<int>{1, 3, 6}), captured_.peers);
  EXPECT_EQ(-1, devComm_.ginContextStride);
  EXPECT_EQ(1, devComm_.ginConnectionStride);
}

// On a rail-connected comm each listed rank must share this rank's rail, and is
// translated to its connected group.
TEST_F(GinHostCustomStrideMicrotest, CustomArray_RailConnectedComm_TranslatesReachablePeersAndRejectsOthers) {
  comm_->ginState.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;
  comm_->contiguousRanksPerHost = 2;  // connectedStride; rank 1 reaches the odd ranks
  int reachable[] = {7, 3};
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_CUSTOM_ARRAY, /*customStride=*/0);
  reqs.ginCustomArray = reachable;
  reqs.ginCustomArrayCount = 2;

  ASSERT_EQ(ncclSuccess, Setup(reqs));
  EXPECT_EQ((std::vector<int>{1, 3}), captured_.peers);  // 3 / 2, 7 / 2
  ASSERT_EQ(ncclSuccess, ncclGinDevCommFree(comm_.get(), &devComm_));
  devComm_ = {};

  int unreachable[] = {3, 4};
  reqs.ginCustomArray = unreachable;
  EXPECT_EQ(ncclInvalidUsage, Setup(reqs));
  EXPECT_EQ(1, captured_.calls);
}

TEST_F(GinHostCustomStrideMicrotest, CustomArray_DuplicatePeer_IsRejected) {
  int peers[] = {3, 1, 3};
  ncclDevCommRequirements reqs = MakeReqs(NCCL_GIN_CONNECTION_CUSTOM_ARRAY, /*customStride=*/0);
  reqs.ginCustomArray = peers;
  reqs.ginCustomArrayCount = 3;

  EXPECT_EQ(ncclInvalidUsage, Setup(reqs));
  EXPECT_EQ(0, captured_.calls);
}

}  // namespace
