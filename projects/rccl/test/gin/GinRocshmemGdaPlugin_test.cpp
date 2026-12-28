/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// rocSHMEM-GDA GIN plugin host tests (stubbed QP factory, no NIC required).
// Drives ginRocshmemGdaCreateContext / DestroyContext through the plugin vtable
// and reads the uploaded GPU-context array back to check per-logical-context
// signal, counter, and remote-signal striping (AICOMRCCL-2339).

#include "gin_rocshmem_gda_plugin_test_stubs.h"

#include "../common/ScopedEnv.hpp"

#include "gin/gin_host_rocshmem_gda.h"
#include "comm.h"
#include "nccl_device/gin/rocshmem_gda/gin_rocshmem_device_host_common_gda.h"
#include "nccl_device/net_device.h"
#include "plugin/nccl_gin.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <string>
#include <vector>

namespace RcclUnitTesting
{

namespace Stubs = GinRocshmemGdaPluginStubs;

template <typename T>
static std::vector<T> CopyToHost(const T* dev, size_t count) {
  std::vector<T> host(count);
  EXPECT_EQ(hipMemcpy(host.data(), dev, count * sizeof(T), hipMemcpyDeviceToHost), hipSuccess);
  return host;
}

class GinRocshmemGdaPluginTest : public ::testing::Test {
 protected:
  ncclGin_t& plugin_ = ncclGinRocshmemGdaPlugin;
  ncclComm comm_{};
  char bootstrapPlaceholder_{0};
  void* ictx_ = nullptr;
  void* coll_ = nullptr;

  void SetUp() override {
    Stubs::Reset();
    comm_.bootstrap = &bootstrapPlaceholder_;
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) GTEST_SKIP() << "GPU required by GinRocshmemGdaPlugin fixture";
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    setenv("NCCL_GIN_TYPE", std::to_string(static_cast<int>(NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA)).c_str(), 1);
  }

  void TearDown() override {
    if (coll_) plugin_.closeColl(coll_);
    if (ictx_) plugin_.finalize(ictx_);
    unsetenv("NCCL_GIN_TYPE");
    Stubs::Reset();
  }

  void connect(int nranks, int rank) {
    Stubs::SetBootstrapLayout(nranks, rank);
    ASSERT_EQ(plugin_.init(&ictx_, 0, nullptr), ncclSuccess);
    ncclGinRocshmemSetInitContext(ictx_, &comm_);
    void* listen = nullptr;
    char handle[NCCL_NET_HANDLE_MAXSIZE] = {};
    ASSERT_EQ(plugin_.listen(ictx_, 0, handle, &listen), ncclSuccess);
    std::vector<void*> handles(static_cast<size_t>(nranks), handle);
    ASSERT_EQ(plugin_.connect(ictx_, handles.data(), nranks, rank, listen, &coll_, nullptr), ncclSuccess);
    ASSERT_EQ(plugin_.closeListen(listen), ncclSuccess);
  }

  static std::vector<ncclGinRocshmemGdaGPUContext> readGpuContexts(const ncclNetDeviceHandle_v11_t* devHandle) {
    const size_t n = devHandle->size / sizeof(ncclGinRocshmemGdaGPUContext);
    return CopyToHost(static_cast<const ncclGinRocshmemGdaGPUContext*>(devHandle->handle), n);
  }
};

// GIN v15 barrierOptions: GDA keeps NCCL's default one-signal-per-rank barrier.
// The default is 0, so the field starts at the other valid value to catch a plugin
// that never sets it. Needs no GPU, unlike GinRocshmemGdaPluginTest.
TEST(GinRocshmemGdaPluginPropertiesTest, GinProperties_ReportDefaultBarrier) {
  ncclGinProperties_t props{};
  props.barrierOptions = NCCL_GIN_BARRIER_SIGNAL_EFFICIENT;
  ASSERT_EQ(ncclGinRocshmemGdaPlugin.getGinProperties(&props), ncclSuccess);
  EXPECT_TRUE(props.supportsStrongSignals);
  EXPECT_TRUE(props.supportsVASignals);
  EXPECT_EQ(props.barrierOptions, NCCL_GIN_BARRIER_DEFAULT);
}

// AICOMRCCL-3418: GDA stays off unless NCCL_GIN_TYPE=6, or NCCL_GIN_TYPE is unset
// and RCCL_GIN_TYPE_LIST lists 6.
TEST_F(GinRocshmemGdaPluginTest, Init_OffByDefault) {
  ScopedEnv ty("NCCL_GIN_TYPE", nullptr);
  ScopedEnv list("RCCL_GIN_TYPE_LIST", nullptr);
  EXPECT_EQ(plugin_.init(&ictx_, 0, nullptr), ncclInternalError);
  EXPECT_EQ(ictx_, nullptr);
}

TEST_F(GinRocshmemGdaPluginTest, Init_ListedInGinTypes) {
  ScopedEnv ty("NCCL_GIN_TYPE", nullptr);
  ScopedEnv list("RCCL_GIN_TYPE_LIST", "6,7");
  ASSERT_EQ(plugin_.init(&ictx_, 0, nullptr), ncclSuccess);
  EXPECT_NE(ictx_, nullptr);
}

// An empty NCCL_GIN_TYPE is unset, so the list still turns GDA on.
TEST_F(GinRocshmemGdaPluginTest, Init_EmptyGinTypeAndListed) {
  ScopedEnv ty("NCCL_GIN_TYPE", "");
  ScopedEnv list("RCCL_GIN_TYPE_LIST", "6,7");
  ASSERT_EQ(plugin_.init(&ictx_, 0, nullptr), ncclSuccess);
  EXPECT_NE(ictx_, nullptr);
}

TEST_F(GinRocshmemGdaPluginTest, Init_NotListedInGinTypes) {
  ScopedEnv ty("NCCL_GIN_TYPE", nullptr);
  ScopedEnv list("RCCL_GIN_TYPE_LIST", "2,7");
  EXPECT_EQ(plugin_.init(&ictx_, 0, nullptr), ncclInternalError);
  EXPECT_EQ(ictx_, nullptr);
}

TEST_F(GinRocshmemGdaPluginTest, Init_GinTypeOverridesGinTypes) {
  ScopedEnv list("RCCL_GIN_TYPE_LIST", "2,7");
  ASSERT_EQ(plugin_.init(&ictx_, 0, nullptr), ncclSuccess);
  EXPECT_NE(ictx_, nullptr);

  ScopedEnv ty("NCCL_GIN_TYPE", "7");
  ScopedEnv listWithGda("RCCL_GIN_TYPE_LIST", "6,7");
  void* other = nullptr;
  EXPECT_EQ(plugin_.init(&other, 0, nullptr), ncclInternalError);
  EXPECT_EQ(other, nullptr);
}

TEST_F(GinRocshmemGdaPluginTest, CreateContext_StripesSignalsAndCountersPerContext) {
  constexpr int kRanks = 2, kRank = 1, kContexts = 3, kSignals = 4, kCounters = 2;
  connect(kRanks, kRank);

  ncclGinConfig_t cfg{};
  cfg.nContexts = kContexts;
  cfg.nSignals = kSignals;
  cfg.nCounters = kCounters;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll_, &cfg, &ginCtx, &devHandle), ncclSuccess);
  ASSERT_NE(devHandle, nullptr);
  EXPECT_EQ(devHandle->netDeviceType, NCCL_NET_DEVICE_GIN_ROCSHMEM_GDA);
  EXPECT_EQ(devHandle->netDeviceVersion, NCCL_GIN_ROCSHMEM_VERSION);
  ASSERT_EQ(devHandle->size, kContexts * sizeof(ncclGinRocshmemGdaGPUContext));

  // A single atomic MR covers every context's signal stripe.
  ASSERT_EQ(Stubs::GetRegMrCalls().size(), 1u);
  const Stubs::RegMrCall sigMr = Stubs::GetRegMrCalls()[0];
  EXPECT_EQ(sigMr.size, sizeof(uint64_t) * kSignals * kContexts);
  EXPECT_EQ(sigMr.atomic, 1);

  const auto ctxs = readGpuContexts(devHandle);
  ASSERT_EQ(ctxs.size(), static_cast<size_t>(kContexts));
  uint64_t* const signalsBase = ctxs[0].signals;
  uint64_t* const countersBase = ctxs[0].counters;
  EXPECT_EQ(static_cast<void*>(signalsBase), sigMr.addr);
  ASSERT_NE(countersBase, nullptr);
  ASSERT_NE(ctxs[0].signal_rkeys, nullptr);

  const size_t stripeBytes = sizeof(uint64_t) * kSignals;
  for (int c = 0; c < kContexts; ++c) {
    SCOPED_TRACE("contextId=" + std::to_string(c));
    const ncclGinRocshmemGdaGPUContext& ctx = ctxs[static_cast<size_t>(c)];
    EXPECT_EQ(ctx.nRanks, kRanks);
    EXPECT_EQ(ctx.rank, kRank);
    EXPECT_EQ(ctx.nSignals, static_cast<uint32_t>(kSignals));
    EXPECT_EQ(ctx.nCounters, static_cast<uint32_t>(kCounters));
    EXPECT_EQ(static_cast<void*>(ctx.qps), static_cast<void*>(Stubs::FakeGpuQps()));
    EXPECT_EQ(ctx.writeOnly, 0u);
    EXPECT_EQ(ctx.signalSent, nullptr);
    EXPECT_EQ(ctx.signals, signalsBase + c * kSignals);
    EXPECT_EQ(ctx.counters, countersBase + c * kCounters);
    EXPECT_EQ(ctx.signal_rkeys, ctxs[0].signal_rkeys);

    ASSERT_NE(ctx.signal_raddrs, nullptr);
    if (c > 0) EXPECT_NE(ctx.signal_raddrs, ctxs[static_cast<size_t>(c - 1)].signal_raddrs);
    const auto raddrs = CopyToHost(ctx.signal_raddrs, kRanks);
    EXPECT_EQ(raddrs[0], Stubs::PeerAddr(0) + c * stripeBytes);
    EXPECT_EQ(raddrs[kRank], reinterpret_cast<uintptr_t>(signalsBase) + c * stripeBytes);
  }

  const auto rkeys = CopyToHost(ctxs[0].signal_rkeys, kRanks);
  EXPECT_EQ(rkeys[0], Stubs::PeerRkey(0));
  EXPECT_EQ(rkeys[kRank], sigMr.rkey);

  for (uint64_t v : CopyToHost(signalsBase, kSignals * kContexts)) EXPECT_EQ(v, 0u);
  for (uint64_t v : CopyToHost(countersBase, kCounters * kContexts)) EXPECT_EQ(v, 0u);

  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
}

TEST_F(GinRocshmemGdaPluginTest, DestroyContext_ReleasesEveryContextAllocation) {
  constexpr int kContexts = 3;
  connect(2, 0);
  const int hipAllocsBefore = Stubs::GetLiveHipAllocationCount();

  ncclGinConfig_t cfg{};
  cfg.nContexts = kContexts;
  cfg.nSignals = 4;
  cfg.nCounters = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll_, &cfg, &ginCtx, &devHandle), ncclSuccess);
  const auto ctxs = readGpuContexts(devHandle);
  ASSERT_EQ(ctxs.size(), static_cast<size_t>(kContexts));

  // GPU-context array, signal span, counter span, shared rkeys, one raddrs array per context.
  std::vector<const void*> allocations = {devHandle->handle, ctxs[0].signals, ctxs[0].counters,
                                          ctxs[0].signal_rkeys};
  for (const auto& ctx : ctxs) allocations.push_back(ctx.signal_raddrs);
  for (const void* p : allocations) EXPECT_TRUE(Stubs::IsLiveHipAllocation(p)) << p;
  EXPECT_EQ(Stubs::GetLiveHipAllocationCount() - hipAllocsBefore, static_cast<int>(allocations.size()));
  EXPECT_EQ(Stubs::GetLiveMrCount(), 1);

  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  EXPECT_EQ(Stubs::GetLiveMrCount(), 0);
  for (const void* p : allocations) EXPECT_FALSE(Stubs::IsLiveHipAllocation(p)) << p;
  EXPECT_EQ(Stubs::GetLiveHipAllocationCount(), hipAllocsBefore);
  // The QP set is borrowed from collComm and must outlive the context.
  EXPECT_EQ(Stubs::GetDestroyQpsCalls(), 0);
}

TEST_F(GinRocshmemGdaPluginTest, CreateContext_DefaultsToOneContext) {
  connect(2, 0);

  ncclGinConfig_t cfg{};
  cfg.nSignals = 2;
  cfg.nCounters = 1;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll_, &cfg, &ginCtx, &devHandle), ncclSuccess);
  EXPECT_EQ(devHandle->size, sizeof(ncclGinRocshmemGdaGPUContext));
  ASSERT_EQ(Stubs::GetRegMrCalls().size(), 1u);
  EXPECT_EQ(Stubs::GetRegMrCalls()[0].size, sizeof(uint64_t) * 2);

  const auto ctxs = readGpuContexts(devHandle);
  ASSERT_EQ(ctxs.size(), 1u);
  const auto raddrs = CopyToHost(ctxs[0].signal_raddrs, 2);
  EXPECT_EQ(raddrs[0], reinterpret_cast<uintptr_t>(ctxs[0].signals));
  EXPECT_EQ(raddrs[1], Stubs::PeerAddr(1));

  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
}

// RCCL_GIN_GDA_WRITE_ONLY: a peer whose NIC needs write-only signals makes the whole communicator lay
// out one slot per sender, with per-context sender totals, per-peer locks and reset sums.
TEST_F(GinRocshmemGdaPluginTest, CreateContext_PeerVoteLaysOutWriteOnlySlots) {
  constexpr int kRanks = 3, kRank = 1, kContexts = 2, kSignals = 4;
  Stubs::SetPeersWantWriteOnly(true);
  connect(kRanks, kRank);
  const int hipAllocsBefore = Stubs::GetLiveHipAllocationCount();

  ncclGinConfig_t cfg{};
  cfg.nContexts = kContexts;
  cfg.nSignals = kSignals;
  cfg.nCounters = 1;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll_, &cfg, &ginCtx, &devHandle), ncclSuccess);

  ASSERT_EQ(Stubs::GetRegMrCalls().size(), 1u);
  const Stubs::RegMrCall sigMr = Stubs::GetRegMrCalls()[0];
  EXPECT_EQ(sigMr.size, sizeof(uint64_t) * kSignals * kRanks * kContexts);

  const auto ctxs = readGpuContexts(devHandle);
  ASSERT_EQ(ctxs.size(), static_cast<size_t>(kContexts));
  const ncclGinRocshmemGdaGPUContext& c0 = ctxs[0];
  ASSERT_NE(c0.signalSent, nullptr);
  ASSERT_NE(c0.signalLocks, nullptr);
  ASSERT_NE(c0.signalBase, nullptr);
  const size_t stripeBytes = sizeof(uint64_t) * kSignals * kRanks;
  for (int c = 0; c < kContexts; ++c) {
    SCOPED_TRACE("contextId=" + std::to_string(c));
    const ncclGinRocshmemGdaGPUContext& ctx = ctxs[static_cast<size_t>(c)];
    EXPECT_EQ(ctx.writeOnly, 1u);
    EXPECT_EQ(ctx.signals, c0.signals + c * kSignals * kRanks);
    EXPECT_EQ(ctx.signalSent, c0.signalSent + c * kRanks * kSignals);
    EXPECT_EQ(ctx.signalLocks, c0.signalLocks + c * kRanks);
    EXPECT_EQ(ctx.signalBase, c0.signalBase + c * kSignals);
    const auto raddrs = CopyToHost(ctx.signal_raddrs, kRanks);
    EXPECT_EQ(raddrs[0], Stubs::PeerAddr(0) + c * stripeBytes);
    EXPECT_EQ(raddrs[kRank], reinterpret_cast<uintptr_t>(c0.signals) + c * stripeBytes);
  }
  for (uint64_t v : CopyToHost(c0.signals, kSignals * kRanks * kContexts)) EXPECT_EQ(v, 0u);
  for (uint64_t v : CopyToHost(c0.signalSent, kRanks * kSignals * kContexts)) EXPECT_EQ(v, 0u);
  for (uint32_t v : CopyToHost(c0.signalLocks, kRanks * kContexts)) EXPECT_EQ(v, 0u);
  for (uint64_t v : CopyToHost(c0.signalBase, kSignals * kContexts)) EXPECT_EQ(v, 0u);

  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  for (const void* p : {static_cast<const void*>(c0.signalSent), static_cast<const void*>(c0.signalLocks),
                        static_cast<const void*>(c0.signalBase)}) {
    EXPECT_FALSE(Stubs::IsLiveHipAllocation(p)) << p;
  }
  EXPECT_EQ(Stubs::GetLiveHipAllocationCount(), hipAllocsBefore);
}

// Auto mode probes the NICs (they start unprobed, as in IB-CAST's init) and goes write-only only where
// FETCH_ADD failed (0), not where the probe could not run (-1). RCCL_GIN_GDA_WRITE_ONLY=0/1 skips the
// probe and overrides this rank's NIC either way.
TEST_F(GinRocshmemGdaPluginTest, CreateContext_WriteOnlyFollowsProbeAndEnv) {
  struct Case {
    int atomicSupported;
    const char* env;
    uint32_t writeOnly;
  };
  const Case cases[] = {{1, nullptr, 0}, {0, nullptr, 1}, {-1, nullptr, 0}, {0, "0", 0}, {1, "1", 1}};
  for (const Case& tc : cases) {
    SCOPED_TRACE("atomicSupported=" + std::to_string(tc.atomicSupported) + " env=" + (tc.env ? tc.env : "unset"));
    ScopedEnv env("RCCL_GIN_GDA_WRITE_ONLY", tc.env);
    Stubs::SetNicAtomicSupported(tc.atomicSupported);
    const int probesBefore = Stubs::GetCapProbeCalls();
    connect(2, 0);
    EXPECT_EQ(Stubs::GetCapProbeCalls() - probesBefore, tc.env ? 0 : 1);

    ncclGinConfig_t cfg{};
    cfg.nSignals = 2;
    void* ginCtx = nullptr;
    ncclNetDeviceHandle_v11_t* devHandle = nullptr;
    ASSERT_EQ(plugin_.createContext(coll_, &cfg, &ginCtx, &devHandle), ncclSuccess);
    EXPECT_EQ(readGpuContexts(devHandle)[0].writeOnly, tc.writeOnly);
    EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);

    plugin_.closeColl(coll_);
    plugin_.finalize(ictx_);
    coll_ = nullptr;
    ictx_ = nullptr;
  }
}

TEST_F(GinRocshmemGdaPluginTest, CreateContext_CountersOnlyLeavesSignalFieldsNull) {
  constexpr int kContexts = 2, kCounters = 3;
  connect(2, 0);

  ncclGinConfig_t cfg{};
  cfg.nContexts = kContexts;
  cfg.nCounters = kCounters;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll_, &cfg, &ginCtx, &devHandle), ncclSuccess);
  EXPECT_TRUE(Stubs::GetRegMrCalls().empty());

  const auto ctxs = readGpuContexts(devHandle);
  ASSERT_EQ(ctxs.size(), static_cast<size_t>(kContexts));
  ASSERT_NE(ctxs[0].counters, nullptr);
  for (int c = 0; c < kContexts; ++c) {
    SCOPED_TRACE("contextId=" + std::to_string(c));
    const ncclGinRocshmemGdaGPUContext& ctx = ctxs[static_cast<size_t>(c)];
    EXPECT_EQ(ctx.signals, nullptr);
    EXPECT_EQ(ctx.signal_rkeys, nullptr);
    EXPECT_EQ(ctx.signal_raddrs, nullptr);
    EXPECT_EQ(ctx.counters, ctxs[0].counters + c * kCounters);
  }

  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
}

// Without indexed signals there are no slots, but every context still carries the write-only flag, so a
// VA signal traps instead of posting an RDMA atomic the NIC never completes.
TEST_F(GinRocshmemGdaPluginTest, CreateContext_CountersOnlyKeepsWriteOnlyFlag) {
  constexpr int kContexts = 2, kCounters = 3;
  Stubs::SetPeersWantWriteOnly(true);
  connect(2, 0);
  const int hipAllocsBefore = Stubs::GetLiveHipAllocationCount();

  ncclGinConfig_t cfg{};
  cfg.nContexts = kContexts;
  cfg.nCounters = kCounters;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  ASSERT_EQ(plugin_.createContext(coll_, &cfg, &ginCtx, &devHandle), ncclSuccess);
  EXPECT_TRUE(Stubs::GetRegMrCalls().empty());

  const auto ctxs = readGpuContexts(devHandle);
  ASSERT_EQ(ctxs.size(), static_cast<size_t>(kContexts));
  for (int c = 0; c < kContexts; ++c) {
    SCOPED_TRACE("contextId=" + std::to_string(c));
    const ncclGinRocshmemGdaGPUContext& ctx = ctxs[static_cast<size_t>(c)];
    EXPECT_EQ(ctx.writeOnly, 1u);
    EXPECT_EQ(ctx.signals, nullptr);
    EXPECT_EQ(ctx.signalSent, nullptr);
    EXPECT_EQ(ctx.signalLocks, nullptr);
    EXPECT_EQ(ctx.signalBase, nullptr);
  }

  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  EXPECT_EQ(Stubs::GetLiveHipAllocationCount(), hipAllocsBefore);
}

TEST_F(GinRocshmemGdaPluginTest, CreateContext_SignalMrFailureReturnsErrorWithoutLeaking) {
  connect(2, 0);
  const int hipAllocsBefore = Stubs::GetLiveHipAllocationCount();
  Stubs::SetRegMrFail(true);

  ncclGinConfig_t cfg{};
  cfg.nContexts = 2;
  cfg.nSignals = 4;
  cfg.nCounters = 2;
  void* ginCtx = nullptr;
  ncclNetDeviceHandle_v11_t* devHandle = nullptr;
  EXPECT_EQ(plugin_.createContext(coll_, &cfg, &ginCtx, &devHandle), ncclSystemError);
  EXPECT_EQ(ginCtx, nullptr);
  EXPECT_EQ(devHandle, nullptr);
  EXPECT_EQ(Stubs::GetLiveMrCount(), 0);
  // The GPU-context array and signal span were allocated before the MR failed.
  EXPECT_EQ(Stubs::GetLiveHipAllocationCount(), hipAllocsBefore);

  Stubs::SetRegMrFail(false);
  ASSERT_EQ(plugin_.createContext(coll_, &cfg, &ginCtx, &devHandle), ncclSuccess);
  EXPECT_EQ(Stubs::GetLiveMrCount(), 1);
  EXPECT_EQ(plugin_.destroyContext(ginCtx), ncclSuccess);
  EXPECT_EQ(Stubs::GetLiveMrCount(), 0);
  EXPECT_EQ(Stubs::GetLiveHipAllocationCount(), hipAllocsBefore);
}

// A VA signal is an RDMA atomic into a user window, so the window MR must allow
// remote atomics (AICOMRCCL-3180).
TEST_F(GinRocshmemGdaPluginTest, RegMrSym_AllowsRemoteAtomicsForVaSignals) {
  constexpr int kRanks = 2, kRank = 0;
  constexpr size_t kBytes = 4096;
  connect(kRanks, kRank);

  void* buf = nullptr;
  ASSERT_EQ(hipMalloc(&buf, kBytes), hipSuccess);
  void* mhandle = nullptr;
  void* ginHandle = nullptr;
  ASSERT_EQ(plugin_.regMrSym(coll_, buf, kBytes, NCCL_PTR_CUDA, 0, &mhandle, &ginHandle), ncclSuccess);

  ASSERT_EQ(Stubs::GetRegMrCalls().size(), 1u);
  const Stubs::RegMrCall mr = Stubs::GetRegMrCalls()[0];
  EXPECT_EQ(mr.addr, buf);
  EXPECT_EQ(mr.size, kBytes);
  EXPECT_EQ(mr.atomic, 1);

  const auto devMh = CopyToHost(static_cast<const ncclGinRocshmemGdaMemHandle*>(ginHandle), 1)[0];
  EXPECT_EQ(devMh.local_va, reinterpret_cast<uintptr_t>(buf));
  const auto rkeys = CopyToHost(devMh.rkeys, kRanks);
  const auto vas = CopyToHost(devMh.remote_vas, kRanks);
  EXPECT_EQ(rkeys[kRank], mr.rkey);
  EXPECT_EQ(rkeys[1], Stubs::PeerRkey(1));
  EXPECT_EQ(vas[kRank], reinterpret_cast<uintptr_t>(buf));
  EXPECT_EQ(vas[1], Stubs::PeerAddr(1));

  EXPECT_EQ(plugin_.deregMrSym(coll_, mhandle), ncclSuccess);
  EXPECT_EQ(Stubs::GetLiveMrCount(), 0);
  EXPECT_EQ(hipFree(buf), hipSuccess);
}

}  // namespace RcclUnitTesting
