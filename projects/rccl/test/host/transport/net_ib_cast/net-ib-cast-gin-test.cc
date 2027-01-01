/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/transport/net_ib_cast/gin.cc (NET_IB_CAST_GIN_CC_PATH): the GIN/RMA
// proxy backend, its bootstrap collectives and the verbs work requests it posts. The GDAKI arm is
// compiled out (RCCL_NET_IB_CAST_ENABLE_GDAKI is unset), as in the shipping build.

#include <gtest/gtest.h>

#include <sys/wait.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "../../../common/LogCapture.hpp"
#include "../../../common/ProcessIsolatedTestRunner.hpp"
#include "AsanCheck.h"
#include "HostAllocLedger.h"
#include "fakes/gdr_peermem_fakes.h"
#include "fakes/gdr_probe_fakes.h"
#include "fakes/gin_anvil_sdma_host_inc_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/net_ib_cast_p2p_fakes.h"
#include "fakes/socket_fakes.h"
#include "net-ib-cast-test-common.h"
#include "fakes/param_redirect.h"

// gin.cc's ncclCalloc/ncclIbMalloc/free go through g_hostAllocs, so a test can see what a failure exit leaves behind.
#pragma push_macro("ncclCalloc")
#pragma push_macro("ncclIbMalloc")
#undef ncclCalloc
#undef ncclIbMalloc
#define ncclCalloc(...) g_hostAllocs.Calloc(__VA_ARGS__, __FILE__, __LINE__, __func__)
#define ncclIbMalloc(...) g_hostAllocs.Malloc(__VA_ARGS__, __FILE__, __LINE__, __func__)
#define free(ptr) g_hostAllocs.Free(ptr)
#include NET_IB_CAST_GIN_CC_PATH
#undef free
#pragma pop_macro("ncclIbMalloc")
#pragma pop_macro("ncclCalloc")
// gin.cc brings the devices up through init.cc; compiled here so TearDown can reset its netRefCount.
#include "transport/net_ib_cast/NetIbCastInit.h"

namespace {

using RcclUnitTesting::CaptureLog;
using RcclUnitTesting::LogHas;

// Checks the exact count a known gin.cc failure exit leaks (AICOMRCCL-3094), then frees it so TearDown's Clean() check
// still catches any other leak. A fix changes the count, so the pinning test fails.
void ReleaseKnownLeaks(size_t expected) {
  EXPECT_EQ(g_hostAllocs.live.size(), expected) << g_hostAllocs.Summary();
  for (const auto& allocation : g_hostAllocs.live) {
    std::free(allocation.first);
  }
  g_hostAllocs.live.clear();
}

// One rank's side of the proxy: a send and a recv comm on device 0, a CQ, a QP and a flush QP,
// all on a fake context; requests come from the comms' own pools the way p2p.cc hands them out.
class NetIbCastGinMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    InstallSucceedingSocketFakes();  // logging reads the peer address
    InitFakeContext(&ctx_, &device_);
    snprintf(device_.name, sizeof(device_.name), "ionic_0");
    pd_.context = &ctx_;
    cq_.context = &ctx_;
    qp_.context = &ctx_;
    flushQp_.context = &ctx_;
    IbCastNDevs = 1;
    IbCastNMergedDevs = 1;
    IbCastDevs[0].context = &ctx_;
    IbCastDevs[0].pd = &pd_;
    // Unprobed is -1; 0 would look like a failed probe and auto-enable write-only.
    IbCastDevs[0].rdmaReadSupported = 1;
    IbCastDevs[0].atomicSupported = 1;
    IbCastMergedDevs[0].vProps.ndevs = 1;
    for (struct ncclIbNetCommBase* base : {&send_->base, &recv_->base}) {
      base->vProps.ndevs = 1;
      base->nqps = 1;
    }
    send_->base.isSend = true;
    send_->devs[0].base.pd = &pd_;
    send_->devs[0].base.cq = &cq_;
    send_->devs[0].putSignalScratchpadMr = &scratchMr_;
    scratchMr_.lkey = 0x5c;
    send_->base.qps[0].qp = &qp_;
    recv_->devs[0].base.pd = &pd_;
    recv_->devs[0].base.cq = &cq_;
    recv_->devs[0].gpuFlush.qp.qp = &flushQp_;
    cComm_.ctx = &netConfig_;
    cComm_.rank = 0;
    cComm_.nranks = 2;
    cComm_.sendComm = send_.get();
    cComm_.recvComm = recv_.get();
    cComm_.allGather = IbCastGinIbAllGather;
    netConfig_.trafficClass = NCCL_NET_TRAFFIC_CLASS_UNDEF;
  }
  void TearDown() override {
    IbCastRmaBindNative();
    IbCastMaxPostSendBytes = UINT32_MAX;
    NetIbCastResetGlobals();
    NetIbCastResetInitRefCount();
    ResetIbvwrapFakes();
    ResetNetIbCastConnectFakes();
    ResetNetIbCastP2pFakes();
    ResetSocketFakes();
    ResetGdrPeermemFakes();
    ResetGdrProbeFakes();
    EXPECT_TRUE(g_hostAllocs.Clean()) << "IB-CAST GIN unit: " << g_hostAllocs.Summary();
    for (const auto& allocation : g_hostAllocs.live) {
      std::free(allocation.first);
    }
    g_hostAllocs.Reset();
  }

  // An MR per registration, so lkey/rkey tell the registrations apart.
  struct ibv_mr* NewMr() {
    mrs_.emplace_back(new ibv_mr{});
    mrs_.back()->lkey = 0x100 + (uint32_t)mrs_.size();
    mrs_.back()->rkey = 0x200 + (uint32_t)mrs_.size();
    return mrs_.back().get();
  }

  ParamScript params_;
  struct ibv_device device_ {};
  struct ibv_context ctx_;
  struct ibv_pd pd_ {};
  struct ibv_cq cq_ {};
  struct ibv_qp qp_ {}, flushQp_ {};
  struct ibv_mr scratchMr_ {};
  ZeroedPtr<ncclIbSendComm> send_;
  ZeroedPtr<ncclIbRecvComm> recv_;
  struct CastIbGinCollComm cComm_ {};
  ncclNetCommConfig_t netConfig_ {};
  std::vector<std::unique_ptr<ibv_mr>> mrs_;

  // GDR is latched once per process; every test in this binary that reaches it sees peermem.
  ScopedHook<int()> peermem_{g_ncclIbScanDefaultPeerMemClients, [] { return 1; }};
  HookOf<decltype(g_ibvRegMr)> regMr_{g_ibvRegMr, [this](struct ibv_mr** ret, struct ibv_pd*, void*, size_t, int) {
                                        *ret = NewMr();
                                        return ncclSuccess;
                                      }};
  HookOf<decltype(g_ibCastGetRequest)> getRequest_{
      g_ibCastGetRequest, [](struct ncclIbNetCommBase* base, struct ncclIbRequest** req) {
        for (struct ncclIbRequest& r : base->reqs) {
          if (r.type != NCCL_NET_IB_REQ_UNUSED) continue;
          r.base = base;
          memset(r.devBases, 0, sizeof(r.devBases));
          memset(r.events, 0, sizeof(r.events));
          *req = &r;
          return ncclSuccess;
        }
        return ncclInternalError;
      }};
  HookOf<decltype(g_ibCastFreeRequest)> freeRequest_{g_ibCastFreeRequest, [](struct ncclIbRequest* r) {
                                                       r->type = NCCL_NET_IB_REQ_UNUSED;
                                                       return ncclSuccess;
                                                     }};
  HookOf<decltype(g_ibCastAddEvent)> addEvent_{g_ibCastAddEvent, [](struct ncclIbRequest* req, int devIndex) {
                                                 req->events[devIndex]++;
                                                 req->devBases[devIndex] = IbCastGetNetCommDevBase(req->base, devIndex);
                                               }};
};


class NetIbCastGinInitMicrotest : public NetIbCastGinMicrotest {
 protected:
  void SetUp() override {}  // discovery builds the device tables
  void TearDown() override {
    world_.reset();
    NetIbCastGinMicrotest::TearDown();
  }
  std::unique_ptr<FakeIbWorld> world_ = std::make_unique<FakeIbWorld>();
};

TEST_F(NetIbCastGinInitMicrotest, RmaProxyInit_WithADevice_HandsBackAConfigWithNoTrafficClass) {
  world_->AddHca("ionic_0");
  void* ctx = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.init(&ctx, 0, nullptr), ncclSuccess);
  ASSERT_NE(ctx, nullptr);
  EXPECT_EQ(static_cast<ncclNetCommConfig_t*>(ctx)->trafficClass, NCCL_NET_TRAFFIC_CLASS_UNDEF);
  int ndev = -1;
  ASSERT_EQ(IbCastRmaIbProxy.devices(&ndev), ncclSuccess);
  EXPECT_EQ(ndev, 1);
  ASSERT_EQ(IbCastRmaIbProxy.finalize(ctx), ncclSuccess);
}

TEST_F(NetIbCastGinInitMicrotest, RmaProxyInit_NoDevice_Fails) {
  void* ctx = nullptr;
  EXPECT_EQ(IbCastRmaIbProxyInit(&ctx, 0, nullptr), ncclInternalError);
  EXPECT_EQ(ctx, nullptr);
  EXPECT_EQ(IbCastGinIbFinalize(nullptr), ncclSuccess);  // balances the reference discovery took
}

TEST_F(NetIbCastGinInitMicrotest, RmaProxyInit_DeviceDiscoveryFails_Fails) {
  params_.Set("IB_DISABLE", 1);
  void* ctx = nullptr;
  EXPECT_EQ(IbCastRmaIbProxyInit(&ctx, 0, nullptr), ncclInternalError);
}

TEST_F(NetIbCastGinMicrotest, GinProperties_AdvertiseStrongAndVaSignals) {
  ncclGinProperties_t props{};
  props.barrierOptions = (ncclGinBarrierOptions_t)-1;
  ASSERT_EQ(IbCastGinIbGetGinProperties(&props), ncclSuccess);
  EXPECT_TRUE(props.supportsStrongSignals);
  EXPECT_TRUE(props.supportsVASignals);
  EXPECT_EQ(props.barrierOptions, NCCL_GIN_BARRIER_DEFAULT);
}

TEST_F(NetIbCastGinMicrotest, RmaProperties_DoNotClaimSignalsFlushPuts) {
  ncclRmaProperties_t props;
  props.flushesAllPutsOnAnySignal = true;
  ASSERT_EQ(IbCastRmaIbProxy.getRmaProperties(&cComm_, &props), ncclSuccess);
  EXPECT_FALSE(props.flushesAllPutsOnAnySignal);
}

TEST_F(NetIbCastGinMicrotest, RmaProxyGetProperties_IsTheNetDeviceAsAGinProxy) {
  snprintf(IbCastDevs[0].devName, sizeof(IbCastDevs[0].devName), "ionic_0");
  snprintf(IbCastMergedDevs[0].devName, sizeof(IbCastMergedDevs[0].devName), "ionic_0");
  ncclNetProperties_t props;
  ASSERT_EQ(IbCastRmaIbProxy.getProperties(0, &props), ncclSuccess);
  EXPECT_STREQ(props.name, "ionic_0");
  EXPECT_EQ(props.netDeviceType, NCCL_NET_DEVICE_GIN_PROXY);
  EXPECT_EQ(IbCastRmaIbProxyGetProperties(1, &props), ncclInvalidUsage);
}

TEST_F(NetIbCastGinMicrotest, RmaProxy_PublishesTheProxyEntryPointsWithoutProgress) {
  EXPECT_STREQ(IbCastRmaIbProxy.name, "RMA_IB_PROXY");
  EXPECT_EQ(IbCastRmaIbProxy.listen, IbCastListen);
  EXPECT_EQ(IbCastRmaIbProxy.closeColl, IbCastGinIbCloseColl);
  EXPECT_EQ(IbCastRmaIbProxy.closeListen, IbCastCloseListen);
  EXPECT_EQ(IbCastRmaIbProxy.iput, IbCastRmaIbProxyIPut);
  EXPECT_EQ(IbCastRmaIbProxy.test, IbCastRmaIbProxyTest);
  EXPECT_EQ(IbCastRmaIbProxy.rmaProgress, nullptr);
  EXPECT_EQ(IbCastRmaIbProxy.queryLastError, nullptr);
}

class NetIbCastGinMicrotestIsolated : public ::testing::Test {};

TEST_F(NetIbCastGinMicrotestIsolated, GdrSupport_NoPeermemButDmaBuf_IsEnough) {
  RUN_ISOLATED_TEST("NetIbCastGin_GdrViaDmaBuf", []() {
    struct ibv_pd pd {};
    ScopedHook peermem(g_ncclIbScanDefaultPeerMemClients, [] { return 0; });
    ScopedHook probe(g_ncclIbProbeGdrSupport, [](struct ibv_context*, int) { return 0; });
    ScopedHook alloc(g_ibvAllocPd, [&](struct ibv_pd** ret, struct ibv_context*) {
      *ret = &pd;
      return ncclSuccess;
    });
    ScopedHook reg(g_ibvDirectRegDmabufMr, [](struct ibv_pd*, uint64_t, size_t, uint64_t, int, int) {
      errno = EBADF;
      return (struct ibv_mr*)nullptr;
    });
    IbCastNMergedDevs = 1;
    bool gdr = false;
    ASSERT_EQ(IbCastGinIbGdrSupport(&gdr, false), ncclSuccess);
    EXPECT_TRUE(gdr);
    EXPECT_EQ(IbCastGinIbGdrGpuSupport(false), ncclSuccess);
  });
}

TEST_F(NetIbCastGinMicrotestIsolated, GdrSupport_NeitherPeermemNorDmaBuf_RefusesGin) {
  RUN_ISOLATED_TEST("NetIbCastGin_NoGdr", []() {
    ScopedHook peermem(g_ncclIbScanDefaultPeerMemClients, [] { return 0; });
    ScopedHook probe(g_ncclIbProbeGdrSupport, [](struct ibv_context*, int) { return 0; });
    IbCastNMergedDevs = 1;
    bool gdr = true;
    ASSERT_EQ(IbCastGinIbGdrSupport(&gdr, false), ncclSuccess);
    EXPECT_FALSE(gdr);
    EXPECT_EQ(IbCastGinIbGdrGpuSupport(false), ncclInvalidUsage);
    void* collComm = nullptr;
    EXPECT_EQ(IbCastRmaIbProxyConnect(nullptr, nullptr, 2, 0, nullptr, &collComm, nullptr), ncclInvalidUsage);
  });
}

TEST_F(NetIbCastGinMicrotestIsolated, InitType_NoGdr_FailsAfterDiscovery) {
  RUN_ISOLATED_TEST("NetIbCastGin_InitNoGdr", []() {
    FakeIbWorld world;
    world.AddHca("ionic_0");
    ScopedHook peermem(g_ncclIbScanDefaultPeerMemClients, [] { return 0; });
    ScopedHook probe(g_ncclIbProbeGdrSupport, [](struct ibv_context*, int) { return 0; });
    void* ctx = nullptr;
    EXPECT_EQ(IbCastGinIbInitType(&ctx, 0, nullptr, NCCL_GIN_TYPE_PROXY), ncclInternalError);
    EXPECT_EQ(ctx, nullptr);
  });
}


// A ring that completes every send and receive at once and fills each received chunk with its
// source rank, so the chunk order shows the ring direction.
class NetIbCastGinRingMicrotest : public NetIbCastGinMicrotest {
 protected:
  struct Xfer {
    void* comm;
    size_t offset;
    size_t size;
    int tag;
    void* mhandle;
  };
  void SetUp() override {
    NetIbCastGinMicrotest::SetUp();
    cComm_.rank = 1;
    cComm_.nranks = 3;
    send_->devs[0].base.ibDevN = 1;  // its own MR cache, so both registrations reach verbs
  }
  std::vector<Xfer> sends_, recvs_;
  char* base_ = nullptr;  // the buffer the collective registered
  int pendingTests_ = 0;  // polls each request needs before it completes

  HookOf<decltype(g_ibCastIsend)> isend_{g_ibCastIsend, [this](void* comm, void* data, size_t size, int tag,
                                                               void* mhandle, void*, void** request) {
                                           sends_.push_back({comm, (size_t)((char*)data - base_), size, tag, mhandle});
                                           *request = &sends_;
                                           return ncclSuccess;
                                         }};
  HookOf<decltype(g_ibCastIrecv)> irecv_{g_ibCastIrecv, [this](void* comm, int n, void** data, size_t* sizes,
                                                               int* tags, void** mhandles, void**, void** request) {
                                           EXPECT_EQ(n, 1);
                                           const size_t offset = (char*)data[0] - base_;
                                           recvs_.push_back({comm, offset, sizes[0], tags[0], mhandles[0]});
                                           memset(data[0], 'A' + (int)(offset / sizes[0]), sizes[0]);
                                           *request = &recvs_;
                                           return ncclSuccess;
                                         }};
  HookOf<decltype(g_ibCastTest)> test_{g_ibCastTest, [this](void*, int* done, int* sizes) {
                                         EXPECT_EQ(sizes, nullptr);
                                         *done = pendingTests_ > 0 ? (pendingTests_--, 0) : 1;
                                         return ncclSuccess;
                                       }};
};

TEST_F(NetIbCastGinRingMicrotest, AllGather_PassesChunksAroundTheRingAndDeregisters) {
  char out[3 * 4];
  base_ = out;
  const char src[4] = {'s', 'r', 'c', '1'};
  int deregs = 0;
  ScopedHook dereg(g_ibvDeregMr, [&](struct ibv_mr*) {
    deregs++;
    return ncclSuccess;
  });
  ASSERT_EQ(IbCastGinIbAllGather(&cComm_, (void*)src, out, 4), ncclSuccess);
  EXPECT_EQ(memcmp(out + 4, src, 4), 0);
  EXPECT_EQ(std::string(out, 4), "AAAA");
  EXPECT_EQ(std::string(out + 8, 4), "CCCC");
  // Rank 1 sends its own chunk, then forwards what came from rank 0; it hears from 0, then 2.
  ASSERT_EQ(sends_.size(), 2u);
  EXPECT_EQ(sends_[0].offset, 4u);
  EXPECT_EQ(sends_[1].offset, 0u);
  ASSERT_EQ(recvs_.size(), 2u);
  EXPECT_EQ(recvs_[0].offset, 0u);
  EXPECT_EQ(recvs_[1].offset, 8u);
  EXPECT_EQ(sends_[0].comm, send_.get());
  EXPECT_EQ(recvs_[0].comm, recv_.get());
  EXPECT_EQ(sends_[0].tag, IBCAST_GIN_IB_ALLGATHER_TAG);
  EXPECT_EQ(recvs_[0].tag, IBCAST_GIN_IB_ALLGATHER_TAG);
  EXPECT_NE(sends_[0].mhandle, recvs_[0].mhandle);  // one registration per comm
  EXPECT_EQ(regMr_.calls, 2);
  EXPECT_EQ(deregs, 2);
}

TEST_F(NetIbCastGinRingMicrotest, AllGather_RetriesPostsAndPollsUntilBothSidesComplete) {
  char out[3 * 4];
  base_ = out;
  int sendTries = 0;
  ScopedHook isend(g_ibCastIsend, [&](void*, void*, size_t, int, void*, void*, void** request) {
    *request = ++sendTries % 2 ? nullptr : &sends_;  // every other post is refused for now
    return ncclSuccess;
  });
  pendingTests_ = 3;
  ASSERT_EQ(IbCastGinIbAllGather(&cComm_, out, out, 4), ncclSuccess);
  EXPECT_EQ(sendTries, 4);
  EXPECT_EQ(recvs_.size(), 2u);
}

TEST_F(NetIbCastGinRingMicrotest, AllGather_AnyFailure_ReleasesWhatWasRegistered) {
  char out[3 * 4];
  base_ = out;
  int deregs = 0;
  ScopedHook dereg(g_ibvDeregMr, [&](struct ibv_mr*) {
    deregs++;
    return ncclSuccess;
  });
  {
    int regs = 0;
    ScopedHook reg(g_ibvRegMr, [&](struct ibv_mr** ret, struct ibv_pd*, void*, size_t, int) {
      *ret = NewMr();
      return ++regs == 2 ? ncclSystemError : ncclSuccess;  // the send-side registration fails
    });
    EXPECT_EQ(IbCastGinIbAllGather(&cComm_, out, out, 4), ncclSystemError);
    EXPECT_EQ(deregs, 1);
  }
  deregs = 0;
  {
    ScopedHook isend(g_ibCastIsend, [](void*, void*, size_t, int, void*, void*, void**) { return ncclSystemError; });
    EXPECT_EQ(IbCastGinIbAllGather(&cComm_, out, out, 4), ncclSystemError);
    EXPECT_EQ(deregs, 2);
  }
  deregs = 0;
  {
    ScopedHook irecv(g_ibCastIrecv, [](void*, int, void**, size_t*, int*, void**, void**, void**) {
      return ncclSystemError;
    });
    EXPECT_EQ(IbCastGinIbAllGather(&cComm_, out, out, 4), ncclSystemError);
    EXPECT_EQ(deregs, 2);
  }
  {
    int tests = 0;
    ScopedHook test(g_ibCastTest, [&](void*, int* done, int*) {
      *done = 0;
      return ++tests == 2 ? ncclSystemError : ncclSuccess;  // the send-side poll fails
    });
    EXPECT_EQ(IbCastGinIbAllGather(&cComm_, out, out, 4), ncclSystemError);
  }
  {
    ScopedHook test(g_ibCastTest, [](void*, int*, int*) { return ncclSystemError; });
    EXPECT_EQ(IbCastGinIbAllGather(&cComm_, out, out, 4), ncclSystemError);
  }
  {
    ScopedHook reg(g_ibvRegMr, [](struct ibv_mr**, struct ibv_pd*, void*, size_t, int) { return ncclSystemError; });
    EXPECT_EQ(IbCastGinIbAllGather(&cComm_, out, out, 4), ncclSystemError);
  }
}

// A set abort flag ends the ring even though the peers never complete.
TEST_F(NetIbCastGinRingMicrotest, AllGather_Aborted_StopsPollingAndReleasesWhatWasRegistered) {
  char out[3 * 4];
  base_ = out;
  int deregs = 0;
  ScopedHook dereg(g_ibvDeregMr, [&](struct ibv_mr*) {
    deregs++;
    return ncclSuccess;
  });
  volatile uint32_t abortFlag = 1;
  cComm_.abortFlag = &abortFlag;
  pendingTests_ = 1000;  // stands in for peers that never answer
  EXPECT_EQ(IbCastGinIbAllGather(&cComm_, out, out, 4), ncclInternalError);
  EXPECT_EQ(sends_.size(), 1u);
  EXPECT_EQ(test_.calls, 2);
  EXPECT_EQ(deregs, 2);
}

// allGather stand-in for AllToAll: rank r's row j is the chunk r sends to rank j, "rj".
ncclResult_t ScriptedAllGather(struct CastIbGinCollComm* cComm, void* src, void* recv, size_t len) {
  for (int r = 0; r < cComm->nranks; r++) {
    for (int j = 0; j < cComm->nranks; j++) {
      char* chunk = (char*)recv + r * len + j * (len / cComm->nranks);
      chunk[0] = (char)('0' + r);
      chunk[1] = (char)('0' + j);
    }
  }
  return ncclSuccess;
}
ncclResult_t FailingAllGather(struct CastIbGinCollComm*, void*, void*, size_t) { return ncclRemoteError; }

TEST_F(NetIbCastGinMicrotest, AllToAll_KeepsTheChunkEachRankAddressedToThisRank) {
  cComm_.rank = 1;
  cComm_.nranks = 3;
  cComm_.allGather = ScriptedAllGather;
  char src[3 * 2] = {}, out[3 * 2] = {};
  ASSERT_EQ(IbCastGinIbAllToAll(&cComm_, src, out, 2), ncclSuccess);
  EXPECT_EQ(std::string(out, 6), "011121");
  cComm_.allGather = FailingAllGather;
  EXPECT_EQ(IbCastGinIbAllToAll(&cComm_, src, out, 2), ncclRemoteError);
}

TEST_F(NetIbCastGinRingMicrotest, P2PBarrier_IsAnAllGatherOfOneIntPerRank) {
  ASSERT_EQ(IbCastGinIbP2PBarrier(&cComm_), ncclSuccess);
  ASSERT_EQ(sends_.size(), 2u);
  EXPECT_EQ(sends_[0].size, sizeof(int));
}

// A failed all-gather returns before the barrier frees its buffer.
// Pins AICOMRCCL-3094; a fix flips this pin.
TEST_F(NetIbCastGinRingMicrotest, P2PBarrier_KnownBug_FailedAllGatherLeaksItsBuffer) {
  if (kAsan) GTEST_SKIP() << "the failed barrier leaks its buffer";
  ScopedHook isend(g_ibCastIsend, [](void*, void*, size_t, int, void*, void*, void**) { return ncclSystemError; });
  EXPECT_EQ(IbCastGinIbP2PBarrier(&cComm_), ncclSystemError);
  ReleaseKnownLeaks(1);
}


class NetIbCastGinConnectMicrotest : public NetIbCastGinMicrotest {
 protected:
  struct ncclIbListenComm lComm_ {};
  std::vector<int> connectTcs_;
  int connectRefusals_ = 0;  // connects that hand back no comm yet
  int acceptRefusals_ = 0;
  std::vector<void*> connectHandles_;
  HookOf<decltype(g_ibCastConnectImpl)> connect_{
      g_ibCastConnectImpl, [this](void*, int dev, void* handle, void** sendComm, ncclNetDeviceHandle_t**, int tc) {
        EXPECT_EQ(dev, lComm_.dev);
        connectTcs_.push_back(tc);
        connectHandles_.push_back(handle);
        *sendComm = connectRefusals_ > 0 ? (connectRefusals_--, nullptr) : (void*)send_.get();
        return ncclSuccess;
      }};
  HookOf<decltype(g_ibCastAccept)> accept_{g_ibCastAccept, [this](void* listenComm, void** recvComm,
                                                                  ncclNetDeviceHandle_t**) {
                                             EXPECT_EQ(listenComm, &lComm_);
                                             *recvComm = acceptRefusals_ > 0 ? (acceptRefusals_--, nullptr)
                                                                             : (void*)recv_.get();
                                             return ncclSuccess;
                                           }};
};

TEST_F(NetIbCastGinConnectMicrotest, Connect_RetriesUntilBothSidesAreUpAndFillsTheCollComm) {
  connectRefusals_ = 1;
  acceptRefusals_ = 2;
  int h0, h1;
  void* handles[2] = {&h0, &h1};
  void* collComm = nullptr;
  volatile uint32_t abortFlag = 0;
  ASSERT_EQ(IbCastRmaIbProxy.connect(&netConfig_, handles, 2, 1, &lComm_, &collComm, &abortFlag), ncclSuccess);
  auto* c = static_cast<struct CastIbGinCollComm*>(collComm);
  ASSERT_NE(c, nullptr);
  // Kept so the all-gather and the context build can stop on abort.
  EXPECT_EQ(c->abortFlag, &abortFlag);
  EXPECT_EQ(c->rank, 1);
  EXPECT_EQ(c->nranks, 2);
  EXPECT_EQ(c->ctx, &netConfig_);
  EXPECT_EQ(c->sendComm, send_.get());
  EXPECT_EQ(c->recvComm, recv_.get());
  EXPECT_EQ(c->allGather, IbCastGinIbAllGather);
  EXPECT_EQ(c->allToAll, IbCastGinIbAllToAll);
  EXPECT_EQ(c->getGidIndex, IbCastGetGidIndex);
  EXPECT_EQ(c->ib.context, &ctx_);
  EXPECT_EQ(c->ib.pd, &pd_);
  EXPECT_EQ(connect_.calls, 2);
  EXPECT_EQ(accept_.calls, 3);
  EXPECT_EQ(connectTcs_[0], -1);
  EXPECT_EQ(connectHandles_[0], &h0);  // rank 1 of 2 connects to rank 0, the next one around
  ScopedHook closeRecv(g_ibCastCloseRecv, [&](void* comm) {
    EXPECT_EQ(comm, recv_.get());
    return ncclSuccess;
  });
  ScopedHook closeSend(g_ibCastCloseSend, [&](void* comm) {
    EXPECT_EQ(comm, send_.get());
    return ncclSuccess;
  });
  ASSERT_EQ(IbCastGinIbCloseColl(collComm), ncclSuccess);
  EXPECT_EQ(closeRecv.calls, 1);
  EXPECT_EQ(closeSend.calls, 1);
}

// ncclCommAbort during connect: the loop gives up instead of waiting for a peer that never comes, and closes the
// side it already connected.
TEST_F(NetIbCastGinConnectMicrotest, Connect_Aborted_StopsWaitingAndClosesWhatItOpened) {
  acceptRefusals_ = 1000;  // stands in for a peer that never connects back
  volatile uint32_t abortFlag = 1;
  int h0, h1;
  void* handles[2] = {&h0, &h1};
  void* collComm = nullptr;
  ScopedHook closeSend(g_ibCastCloseSend, [&](void* comm) {
    EXPECT_EQ(comm, send_.get());
    return ncclSuccess;
  });
  EXPECT_EQ(IbCastRmaIbProxy.connect(&netConfig_, handles, 2, 1, &lComm_, &collComm, &abortFlag), ncclInternalError);
  EXPECT_EQ(collComm, nullptr);
  EXPECT_EQ(accept_.calls, 1);
  EXPECT_EQ(closeSend.calls, 1);
}

TEST_F(NetIbCastGinConnectMicrotest, Connect_GinTrafficClassWinsOverTheIbOne) {
  void* handles[2] = {nullptr, nullptr};
  void* collComm = nullptr;
  params_.Set("IB_TC", 40);
  ASSERT_EQ(IbCastGinIbConnect(&netConfig_, handles, 2, 0, &lComm_, &collComm, nullptr), ncclSuccess);
  g_hostAllocs.Free(collComm);
  params_.Set("GIN_IB_TC", 104);
  ASSERT_EQ(IbCastGinIbConnect(&netConfig_, handles, 2, 0, &lComm_, &collComm, nullptr), ncclSuccess);
  g_hostAllocs.Free(collComm);
  EXPECT_EQ(connectTcs_, (std::vector<int>{40, 104}));
}

TEST_F(NetIbCastGinConnectMicrotest, Connect_ConnectOrAcceptFails_ReturnsTheError) {
  void* handles[2] = {nullptr, nullptr};
  void* collComm = reinterpret_cast<void*>(0x1);
  {
    ScopedHook fails(g_ibCastConnectImpl, [](void*, int, void*, void**, ncclNetDeviceHandle_t**, int) {
      return ncclRemoteError;
    });
    EXPECT_EQ(IbCastGinIbConnect(&netConfig_, handles, 2, 0, &lComm_, &collComm, nullptr), ncclRemoteError);
    EXPECT_EQ(collComm, nullptr);
  }
}

// An accept failure goes through fail:, which closes the send comm already connected and frees the coll comm, as
// upstream net_ib/gin.cc does (AICOMRCCL-3094).
TEST_F(NetIbCastGinConnectMicrotest, Connect_AcceptFailure_ClosesTheSendComm) {
  void* handles[2] = {nullptr, nullptr};
  void* collComm = nullptr;
  ScopedHook fails(g_ibCastAccept, [](void*, void**, ncclNetDeviceHandle_t**) { return ncclSystemError; });
  ScopedHook closeSend(g_ibCastCloseSend, [&](void* comm) {
    EXPECT_EQ(comm, send_.get());
    return ncclSuccess;
  });
  EXPECT_EQ(IbCastGinIbConnect(&netConfig_, handles, 2, 0, &lComm_, &collComm, nullptr), ncclSystemError);
  EXPECT_EQ(collComm, nullptr);
  EXPECT_EQ(connect_.calls, 1);
  EXPECT_EQ(closeSend.calls, 1);
}

TEST_F(NetIbCastGinMicrotest, CloseColl_NullIsANoOpAndCloseErrorsArePassedUp) {
  EXPECT_EQ(IbCastGinIbCloseColl(nullptr), ncclSuccess);
  struct CastIbGinCollComm* c = nullptr;
  ASSERT_EQ(g_hostAllocs.Calloc(&c, 1), ncclSuccess);
  c->recvComm = recv_.get();
  c->sendComm = send_.get();
  {
    ScopedHook closeRecv(g_ibCastCloseRecv, [](void*) { return ncclSystemError; });
    EXPECT_EQ(IbCastGinIbCloseColl(c), ncclSystemError);
  }
  c->recvComm = nullptr;
  ScopedHook closeSend(g_ibCastCloseSend, [](void*) { return ncclSystemError; });
  EXPECT_EQ(IbCastGinIbCloseColl(c), ncclSystemError);
  g_hostAllocs.Free(c);
  // With neither comm there is nothing to close.
  ASSERT_EQ(g_hostAllocs.Calloc(&c, 1), ncclSuccess);
  EXPECT_EQ(IbCastGinIbCloseColl(c), ncclSuccess);
  EXPECT_EQ(closeSend.calls, 1);
}

TEST_F(NetIbCastGinMicrotest, RmaProxyCloseColl_FreesTheCollComm) {
  struct CastIbGinCollComm* c = nullptr;
  ASSERT_EQ(g_hostAllocs.Calloc(&c, 1), ncclSuccess);
  EXPECT_EQ(IbCastRmaIbProxyCloseColl(c), ncclSuccess);
  EXPECT_TRUE(g_hostAllocs.live.empty());
}

// The context: every rank's handle is exchanged, then one send and one recv comm per peer per
// context, with a barrier after each peer.
class NetIbCastGinContextMicrotest : public NetIbCastGinRingMicrotest {
 protected:
  void SetUp() override {
    NetIbCastGinRingMicrotest::SetUp();
    cComm_.rank = 1;
    cComm_.nranks = 4;
    cComm_.dev = 0;
    for (int i = 0; i < 16; i++) {
      peerSends_.emplace_back();
      peerRecvs_.emplace_back();
    }
  }
  void TearDown() override {
    for (struct IbCastRmaIbProxyCtx* c : contexts_) {
      for (int i = 0; i < c[0].nContexts; i++) {
        IbCastRmaTeardownWriteOnly(&c[i]);
        g_hostAllocs.Free(c[i].fullSendComm);
        g_hostAllocs.Free(c[i].fullRecvComm);
      }
      g_hostAllocs.Free(c);
    }
    NetIbCastGinRingMicrotest::TearDown();
  }
  // RMA v17: the peers to connect to arrive as a sorted peerArray (empty means none but self).
  ncclResult_t Create(int nContexts, std::vector<int> peers, void** ctx) {
    ncclRmaConfig_t config{};
    config.nContexts = nContexts;
    config.trafficClass = 72;
    config.peerArray = peers.empty() ? nullptr : peers.data();
    config.peerArrayCount = (int)peers.size();
    ncclResult_t res = IbCastRmaIbProxy.createContext(&cComm_, &config, ctx);
    if (res == ncclSuccess) contexts_.push_back(static_cast<struct IbCastRmaIbProxyCtx*>(*ctx));
    return res;
  }

  const std::vector<int> kAllPeers{0, 1, 2, 3};
  std::vector<struct IbCastRmaIbProxyCtx*> contexts_;
  std::vector<int> connectPeers_, acceptPeers_;
  std::vector<int> connectChIds_, acceptChIds_;  // the channel id each call passed, or -1 for none
  std::deque<ZeroedPtr<ncclIbSendComm>> peerSends_;
  std::deque<ZeroedPtr<ncclIbRecvComm>> peerRecvs_;
  struct ncclIbListenComm lComm_ {};
  int listenBefore_ = 0;
  std::vector<std::string> gatheredHandles_;

  HookOf<decltype(g_ibCastSetTrafficClass)> tc_{g_ibCastSetTrafficClass, [this](void* ctx, int tc) {
                                                  EXPECT_EQ(ctx, &netConfig_);
                                                  EXPECT_EQ(tc, 72);
                                                }};
  HookOf<decltype(g_ibCastListen)> listen_{g_ibCastListen, [this](void* ctx, int dev, void* handle, void** listenComm) {
                                             EXPECT_EQ(ctx, &netConfig_);
                                             memset(handle, 0, NCCL_NET_HANDLE_MAXSIZE);
                                             ((struct ncclIbHandle*)handle)->magic = 0xfeed;
                                             *listenComm = &lComm_;
                                             return ncclSuccess;
                                           }};
  HookOf<decltype(g_ibCastCloseListen)> closeListen_{g_ibCastCloseListen, [this](void* listenComm) {
                                                       EXPECT_EQ(listenComm, &lComm_);
                                                       return ncclSuccess;
                                                     }};
  // The handle exchange: every peer's handle is a copy of ours with its rank in the magic.
  static ncclResult_t HandleAllGather(struct CastIbGinCollComm* cComm, void* src, void* recv, size_t len) {
    EXPECT_EQ(len, (size_t)NCCL_NET_HANDLE_MAXSIZE);
    for (int r = 0; r < cComm->nranks; r++) {
      memcpy((char*)recv + r * len, src, len);
      ((struct ncclIbHandle*)((char*)recv + r * len))->magic = 0x100 + r;
    }
    return ncclSuccess;
  }
  HookOf<decltype(g_ibCastConnectImpl)> connect_{
      g_ibCastConnectImpl,
      [this](void* ctx, int, void* handle, void** sendComm, ncclNetDeviceHandle_t** devHandle, int tc) {
        const struct ncclIbHandle* h = (const struct ncclIbHandle*)handle;
        EXPECT_TRUE(h->isRMA);
        connectPeers_.push_back((int)(h->magic - 0x100));
        connectChIds_.push_back(devHandle ? ((ncclNet_ctxt_t*)devHandle)->chId : -1);
        *sendComm = peerSends_[connectPeers_.size() - 1].get();
        return ncclSuccess;
      }};
  HookOf<decltype(g_ibCastAccept)> accept_{
      g_ibCastAccept, [this](void*, void** recvComm, ncclNetDeviceHandle_t** devHandle) {
        acceptPeers_.push_back(0);
        acceptChIds_.push_back(devHandle ? ((ncclNet_ctxt_t*)devHandle)->chId : -1);
        *recvComm = peerRecvs_[acceptPeers_.size() - 1].get();
        return ncclSuccess;
      }};
};

TEST_F(NetIbCastGinContextMicrotest, CreateContext_ConnectsToEveryPeerInEachContext) {
  // The barrier after each peer is a ring all-gather over the bootstrap comms; the handle
  // exchange goes through cComm->allGather, replaced here.
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  void* ctx = nullptr;
  ASSERT_EQ(Create(2, kAllPeers, &ctx), ncclSuccess);
  auto* gc = static_cast<struct IbCastRmaIbProxyCtx*>(ctx);
  EXPECT_EQ(gc[0].nContexts, 2);
  EXPECT_EQ(gc[0].nranks, 4);
  EXPECT_EQ(gc[1].rank, 1);
  // Rank 1 connects to 1, 2, 3, 0 and accepts from 1, 0, 3, 2, in each context.
  EXPECT_EQ(connectPeers_, (std::vector<int>{1, 2, 3, 0, 1, 2, 3, 0}));
  for (int c = 0; c < 2; c++) {
    for (int peer = 0; peer < 4; peer++) {
      EXPECT_NE(gc[c].fullSendComm[peer], nullptr) << c << " " << peer;
      EXPECT_NE(gc[c].fullRecvComm[peer], nullptr) << c << " " << peer;
    }
  }
  EXPECT_EQ(gc[0].fullSendComm[2], peerSends_[1].get());
  EXPECT_EQ(gc[0].fullRecvComm[0], peerRecvs_[1].get());  // accepted second, after itself
  EXPECT_EQ(closeListen_.calls, 1);
  EXPECT_EQ(sends_.size(), 8u * 3);  // 8 barriers of nranks - 1 steps
}

// On AINIC the channel id picks the uDMA pipeline a context's QPs start from (connect.cc reads it only in
// AINIC mode). Every context passes its own id from the top half of the range, the same one for all of its
// peers, on connect and accept alike.
TEST_F(NetIbCastGinContextMicrotest, CreateContext_EachContextPassesItsOwnTopRangeChannelId) {
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  void* ctx = nullptr;
  ASSERT_EQ(Create(3, kAllPeers, &ctx), ncclSuccess);
  ASSERT_EQ(connectChIds_.size(), 12u);
  ASSERT_EQ(acceptChIds_.size(), 12u);
  std::set<int> ids;
  for (int c = 0; c < 3; c++) {
    const int id = connectChIds_[4 * c];
    EXPECT_GE(id, MAXCHANNELS / 2) << c;
    EXPECT_LT(id, MAXCHANNELS) << c;
    for (int p = 0; p < 4; p++) {
      EXPECT_EQ(connectChIds_[4 * c + p], id) << c << " " << p;
      EXPECT_EQ(acceptChIds_[4 * c + p], id) << c << " " << p;
    }
    ids.insert(id);
  }
  EXPECT_EQ(ids.size(), 3u);
}

// After MAXCHANNELS / 2 contexts the ids wrap back to the top of the range, so they never leave its
// top half (nor the range nccl_channel_ud_map covers).
TEST_F(NetIbCastGinContextMicrotest, CreateContext_ChannelIdsWrapWithinTheTopHalf) {
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  ibCastRmaContextChIds.store(MAXCHANNELS / 2 - 1);  // the last context before the wrap
  void* ctx = nullptr;
  ASSERT_EQ(Create(2, kAllPeers, &ctx), ncclSuccess);
  ASSERT_EQ(connectChIds_.size(), 8u);
  EXPECT_EQ(connectChIds_[0], MAXCHANNELS / 2);
  EXPECT_EQ(connectChIds_[4], MAXCHANNELS - 1);
}

TEST_F(NetIbCastGinContextMicrotest, CreateContext_PeerArray_ConnectsOnlyToListedPeers) {
  // {1, 3} is what ncclRmaProxyCreateContext hands rank 1 at a rank stride of 2.
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  void* ctx = nullptr;
  ASSERT_EQ(Create(1, {1, 3}, &ctx), ncclSuccess);
  EXPECT_EQ(connectPeers_, (std::vector<int>{1, 3}));
  auto* gc = static_cast<struct IbCastRmaIbProxyCtx*>(ctx);
  EXPECT_EQ(gc[0].fullSendComm[0], nullptr);
  EXPECT_EQ(gc[0].fullRecvComm[2], nullptr);
  EXPECT_EQ(sends_.size(), 4u * 3);  // still a barrier on every one of the nranks rounds
}

TEST_F(NetIbCastGinContextMicrotest, CreateContext_EmptyPeerArray_ConnectsOnlyToSelf) {
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  void* ctx = nullptr;
  ASSERT_EQ(Create(1, {}, &ctx), ncclSuccess);
  EXPECT_EQ(connectPeers_, (std::vector<int>{1}));
  EXPECT_EQ(accept_.calls, 1);
  auto* gc = static_cast<struct IbCastRmaIbProxyCtx*>(ctx);
  EXPECT_NE(gc[0].fullSendComm[1], nullptr);
  EXPECT_NE(gc[0].fullRecvComm[1], nullptr);
}

TEST_F(NetIbCastGinContextMicrotest, CreateContext_PeerArrayWithoutSelf_StillConnectsSelf) {
  // Neither divides the ranks nor names this rank: no stride validation remains, and the self
  // QP that iFlush uses is always built.
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  void* ctx = nullptr;
  ASSERT_EQ(Create(1, {3}, &ctx), ncclSuccess);
  EXPECT_EQ(connectPeers_, (std::vector<int>{1, 3}));
  EXPECT_EQ(accept_.calls, 2);
}

TEST_F(NetIbCastGinContextMicrotest, CreateContext_AnyStepFails_ReturnsNoContextAndClosesTheListener) {
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  void* ctx = reinterpret_cast<void*>(0x1);
  {
    ScopedHook listen(g_ibCastListen, [](void*, int, void*, void**) { return ncclSystemError; });
    EXPECT_EQ(Create(1, kAllPeers, &ctx), ncclSystemError);
    EXPECT_EQ(ctx, nullptr);
    EXPECT_EQ(closeListen_.calls, 0);
  }
  cComm_.allGather = FailingAllGather;
  EXPECT_EQ(Create(1, kAllPeers, &ctx), ncclRemoteError);
  EXPECT_EQ(closeListen_.calls, 1);
  cComm_.allGather = HandleAllGather;
  // Past the peer-comm arrays the cleanup walks every peer slot, and none of these steps connects one.
  ScopedHook closeSend(g_ibCastCloseSend, [](void*) { return ncclSuccess; });
  ScopedHook closeRecv(g_ibCastCloseRecv, [](void*) { return ncclSuccess; });
  {
    ScopedHook fails(g_ibCastConnectImpl, [](void*, int, void*, void**, ncclNetDeviceHandle_t**, int) {
      return ncclSystemError;
    });
    EXPECT_EQ(Create(1, kAllPeers, &ctx), ncclSystemError);
  }
  {
    ScopedHook fails(g_ibCastAccept, [](void*, void**, ncclNetDeviceHandle_t**) { return ncclSystemError; });
    EXPECT_EQ(Create(1, kAllPeers, &ctx), ncclSystemError);
  }
  EXPECT_EQ(ctx, nullptr);
}

// A failed barrier fails the create, and the barrier leaks its buffer on the way out.
// Pins AICOMRCCL-3094; a fix flips this pin.
TEST_F(NetIbCastGinContextMicrotest, CreateContext_KnownBug_FailedBarrierLeaksItsBuffer) {
  if (kAsan) GTEST_SKIP() << "the failed barrier leaks its buffer";
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  ScopedHook closeSend(g_ibCastCloseSend, [](void*) { return ncclSuccess; });
  ScopedHook closeRecv(g_ibCastCloseRecv, [](void*) { return ncclSuccess; });
  ScopedHook fails(g_ibCastIsend, [](void*, void*, size_t, int, void*, void*, void**) { return ncclSystemError; });
  void* ctx = reinterpret_cast<void*>(0x1);
  EXPECT_EQ(Create(1, kAllPeers, &ctx), ncclSystemError);
  EXPECT_EQ(ctx, nullptr);
  ReleaseKnownLeaks(1);
}

// A failure partway through closes the comms already connected, in both directions, and frees the context
// array (AICOMRCCL-3094, AICOMRCCL-4266: the NIC rejecting a QP once its queue budget is spent lands here).
TEST_F(NetIbCastGinContextMicrotest, CreateContext_FailureClosesTheCommsAlreadyConnected) {
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  int connects = 0;
  ScopedHook secondFails(g_ibCastConnectImpl, [&](void*, int, void*, void** sendComm, ncclNetDeviceHandle_t**, int) {
    if (++connects == 2) return ncclSystemError;
    *sendComm = peerSends_[0].get();
    return ncclSuccess;
  });
  // Empty peer slots reach the close functions as nullptr; only the established comms count.
  std::vector<void*> closedSends, closedRecvs;
  ScopedHook closeSend(g_ibCastCloseSend, [&](void* comm) {
    if (comm != nullptr) closedSends.push_back(comm);
    return ncclSuccess;
  });
  ScopedHook closeRecv(g_ibCastCloseRecv, [&](void* comm) {
    if (comm != nullptr) closedRecvs.push_back(comm);
    return ncclSuccess;
  });
  void* ctx = reinterpret_cast<void*>(0x1);
  EXPECT_EQ(Create(1, kAllPeers, &ctx), ncclSystemError);
  EXPECT_EQ(ctx, nullptr);
  EXPECT_EQ(accept_.calls, 1);
  EXPECT_EQ(closedSends, (std::vector<void*>{peerSends_[0].get()}));
  EXPECT_EQ(closedRecvs, (std::vector<void*>{peerRecvs_[0].get()}));
  EXPECT_EQ(closeListen_.calls, 1);
}

// AICOMRCCL-4266: ncclRmaProxyCreateContext's cleanup destroys a context whose plugin createContext failed, which
// the plugin never returned.
TEST_F(NetIbCastGinContextMicrotest, DestroyContext_NullContextIsANoOp) {
  EXPECT_EQ(IbCastRmaIbProxyDestroyContext(nullptr), ncclSuccess);
}

// ncclCommAbort while connecting the per-peer comms: the context build gives up and closes the listener.
TEST_F(NetIbCastGinContextMicrotest, CreateContext_Aborted_StopsWaitingForAPeer) {
  cComm_.allGather = HandleAllGather;
  ScopedHook closeSend(g_ibCastCloseSend, [](void*) { return ncclSuccess; });
  ScopedHook closeRecv(g_ibCastCloseRecv, [](void*) { return ncclSuccess; });
  char ring[4 * sizeof(int)];
  base_ = ring;
  int accepts = 0;
  ScopedHook acceptLate(g_ibCastAccept, [&](void*, void** recvComm, ncclNetDeviceHandle_t**) {
    // stands in for a peer that never connects back; the abort flag is already set, so one try is all it gets
    ++accepts;
    *recvComm = nullptr;
    return ncclSuccess;
  });
  volatile uint32_t abortFlag = 1;
  cComm_.abortFlag = &abortFlag;
  void* ctx = reinterpret_cast<void*>(0x1);
  EXPECT_EQ(Create(1, kAllPeers, &ctx), ncclInternalError);
  EXPECT_EQ(ctx, nullptr);
  EXPECT_EQ(accepts, 1);
  EXPECT_EQ(closeListen_.calls, 1);
  EXPECT_TRUE(g_hostAllocs.live.empty());
}

TEST_F(NetIbCastGinContextMicrotest, DestroyContext_ClosesEveryPeerCommOfEveryContext) {
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  void* ctx = nullptr;
  ASSERT_EQ(Create(2, kAllPeers, &ctx), ncclSuccess);
  ScopedHook closeRecv(g_ibCastCloseRecv, [](void*) { return ncclSuccess; });
  ScopedHook closeSend(g_ibCastCloseSend, [](void*) { return ncclSuccess; });
  ASSERT_EQ(IbCastRmaIbProxy.destroyContext(ctx), ncclSuccess);
  EXPECT_EQ(closeRecv.calls, 8);
  EXPECT_EQ(closeSend.calls, 8);
  auto* gc = static_cast<struct IbCastRmaIbProxyCtx*>(ctx);
  EXPECT_EQ(gc[1].fullSendComm, nullptr);
  EXPECT_EQ(gc[1].fullRecvComm, nullptr);
}

TEST_F(NetIbCastGinContextMicrotest, DestroyContext_CloseFails_ReturnsTheError) {
  cComm_.allGather = HandleAllGather;
  char ring[4 * sizeof(int)];
  base_ = ring;
  void* ctx = nullptr;
  ASSERT_EQ(Create(1, kAllPeers, &ctx), ncclSuccess);
  {
    ScopedHook closeRecv(g_ibCastCloseRecv, [](void*) { return ncclSystemError; });
    EXPECT_EQ(IbCastRmaIbProxyDestroyContext(ctx), ncclSystemError);
  }
  ScopedHook closeRecv(g_ibCastCloseRecv, [](void*) { return ncclSuccess; });
  ScopedHook closeSend(g_ibCastCloseSend, [](void*) { return ncclSystemError; });
  EXPECT_EQ(IbCastRmaIbProxyDestroyContext(ctx), ncclSystemError);
}

// The registration exchange: every rank's base VA and rkey, rank r's being 0x1000 * (r + 1) and r.
ncclResult_t MrAllGather(struct CastIbGinCollComm* cComm, void* src, void* recv, size_t len) {
  for (int r = 0; r < cComm->nranks; r++) {
    if (r == cComm->rank) {
      memcpy((char*)recv + r * len, src, len);
    } else if (len == sizeof(uintptr_t)) {
      ((uintptr_t*)recv)[r] = 0x1000 * (r + 1);
    } else {
      ((uint32_t*)recv)[r] = (uint32_t)r;
    }
  }
  return ncclSuccess;
}

TEST_F(NetIbCastGinMicrotest, RegMrSym_RegistersOnTheRecvCommAndGathersEveryRanksVaRkeyAndLkey) {
  cComm_.allGather = MrAllGather;
  char data[64];
  void* mhandle = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.regMrSym(&cComm_, data, sizeof(data), NCCL_PTR_HOST, 0, &mhandle), ncclSuccess);
  auto* h = static_cast<struct IbCastRmaProxyMrHandle*>(mhandle);
  EXPECT_EQ(h->mrHandle->mrs[0], mrs_[0].get());
  EXPECT_EQ(IbCastDevs[0].mrCache.population, 1);  // the recv comm's device
  EXPECT_EQ(h->base_vas[0], (uintptr_t)data);
  EXPECT_EQ(h->base_vas[1], 0x2000u);
  EXPECT_EQ(h->rkeys[0], mrs_[0]->rkey);
  EXPECT_EQ(h->rkeys[1], 1u);
  // The lkeys too: a write-only GET carries the target's entry so the target needs no lookup.
  ASSERT_NE(h->lkeys, nullptr);
  EXPECT_EQ(h->lkeys[0], mrs_[0]->lkey);
  EXPECT_EQ(h->lkeys[1], 1u);
  ASSERT_EQ(IbCastRmaIbProxy.deregMrSym(&cComm_, mhandle), ncclSuccess);
  EXPECT_EQ(IbCastDevs[0].mrCache.population, 0);
}

TEST_F(NetIbCastGinMicrotest, RegMrSymDmaBuf_PassesTheFdThrough) {
  cComm_.allGather = MrAllGather;
  char data[64];
  int fd = -2;
  ScopedHook dmabuf(g_ibvRegDmabufMr, [&](struct ibv_mr** ret, struct ibv_pd*, uint64_t, size_t, uint64_t, int f,
                                          int) {
    fd = f;
    *ret = NewMr();
    return ncclSuccess;
  });
  void* mhandle = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.regMrSymDmaBuf(&cComm_, data, sizeof(data), NCCL_PTR_CUDA, 0, 9, 0, &mhandle),
            ncclSuccess);
  EXPECT_EQ(fd, 9);
  ASSERT_EQ(IbCastRmaIbProxyDeregMrSym(&cComm_, mhandle), ncclSuccess);
}

// A failed registration returns without freeing the handle it allocated.
// Pins AICOMRCCL-3094; a fix flips this pin.
TEST_F(NetIbCastGinMicrotest, RegMrSym_KnownBug_FailedRegistrationLeaksTheHandle) {
  if (kAsan) GTEST_SKIP() << "the failed registration leaks the MR handle";
  char data[64];
  void* mhandle = nullptr;
  {
    ScopedHook reg(g_ibvRegMr, [](struct ibv_mr**, struct ibv_pd*, void*, size_t, int) { return ncclSystemError; });
    EXPECT_EQ(IbCastRmaIbProxyRegMrSym(&cComm_, data, sizeof(data), NCCL_PTR_HOST, 0, &mhandle), ncclSystemError);
  }
  ReleaseKnownLeaks(1);
}

// A failed exchange returns without deregistering, so the MR stays in the device's cache.
// Pins AICOMRCCL-3094; a fix flips this pin.
TEST_F(NetIbCastGinMicrotest, RegMrSym_KnownBug_FailedExchangeLeavesTheMrRegistered) {
  if (kAsan) GTEST_SKIP() << "the failed exchange leaks the MR handle";
  char data[64];
  void* mhandle = nullptr;
  cComm_.allGather = FailingAllGather;
  EXPECT_EQ(IbCastRmaIbProxyRegMrSym(&cComm_, data, sizeof(data), NCCL_PTR_HOST, 0, &mhandle), ncclRemoteError);
  EXPECT_EQ(mhandle, nullptr);
  EXPECT_EQ(IbCastDevs[0].mrCache.population, 1);
  ReleaseKnownLeaks(4);  // the handle and its base_vas, rkeys and lkeys
}

// A failed deregistration returns before freeing the handle and its arrays.
// Pins AICOMRCCL-3094; a fix flips this pin.
TEST_F(NetIbCastGinMicrotest, DeregMrSym_KnownBug_FailedDeregistrationLeaksTheHandle) {
  if (kAsan) GTEST_SKIP() << "the failed deregistration leaks the MR handle";
  cComm_.allGather = MrAllGather;
  char data[64];
  void* mhandle = nullptr;
  ASSERT_EQ(IbCastRmaIbProxyRegMrSym(&cComm_, data, sizeof(data), NCCL_PTR_HOST, 0, &mhandle), ncclSuccess);
  ScopedHook dereg(g_ibvDeregMr, [](struct ibv_mr*) { return ncclSystemError; });
  EXPECT_EQ(IbCastRmaIbProxyDeregMrSym(&cComm_, mhandle), ncclSystemError);
  ReleaseKnownLeaks(4);  // the handle and its base_vas, rkeys and lkeys
}


class NetIbCastGinDataMicrotest : public NetIbCastGinMicrotest {
 protected:
  void SetUp() override {
    NetIbCastGinMicrotest::SetUp();
    proxyCtx_[0].rank = 0;
    proxyCtx_[0].nranks = 2;
    proxyCtx_[0].nContexts = 1;
    proxyCtx_[0].fullSendComm = sendComms_;
    proxyCtx_[0].fullRecvComm = recvComms_;
    sendComms_[1] = send_.get();
    recvComms_[1] = recv_.get();
    src_ = Handle(0x10, 0xa0, 0xb0);
    dst_ = Handle(0x20, 0xa1, 0xb1);
    sig_ = Handle(0x30, 0xa2, 0xb2);
    recv_->devs[0].gpuFlush.sge.lkey = 0xf1;
    IbCastMaxPostSendBytes = UINT32_MAX;
    IbCastDevs[0].portAttr.max_msg_sz = 0;
  }

  // requested <= 0 leaves RCCL_IB_MAX_MSG_SIZE unset. A port max of 0 is no port cap.
  void ApplyMaxMsgSize(int64_t requested, uint32_t portMax) {
    if (requested > 0) params_.Set("RCCL_IB_MAX_MSG_SIZE", requested);
    IbCastDevs[0].portAttr.max_msg_sz = portMax;
    IbCastInitMaxPostSendBytes();
  }

  // Data WRs posted for one RDMA, in order. Lengths sum to size and addresses step by each chunk.
  void ExpectDataChunks(size_t nData, ibv_wr_opcode opcode, uint64_t localBase, uint64_t remoteBase, uint32_t lkey,
                        uint32_t rkey, uint32_t cap, size_t size, unsigned lastFlags) {
    ASSERT_GE(posted_.size(), nData);
    size_t off = 0;
    for (size_t i = 0; i < nData; i++) {
      const uint32_t chunk = size == 0 ? 0 : (uint32_t)std::min(size - off, (size_t)cap);
      EXPECT_EQ(Posted(i).opcode, opcode) << i;
      EXPECT_EQ(Posted(i).send_flags, i + 1 == nData ? lastFlags : 0u) << i;
      EXPECT_EQ(postedSges_[i].addr, localBase + off) << i;
      EXPECT_EQ(postedSges_[i].length, chunk) << i;
      EXPECT_EQ(postedSges_[i].lkey, lkey) << i;
      EXPECT_EQ(Posted(i).wr.rdma.remote_addr, remoteBase + off) << i;
      EXPECT_EQ(Posted(i).wr.rdma.rkey, rkey) << i;
      off += chunk;
    }
    EXPECT_EQ(off, size);
  }
  // A symmetric registration: rank r's buffer at base + r * 0x10000, with rkey rkey0 + r.
  struct IbCastRmaProxyMrHandle Handle(uintptr_t base, uint32_t lkey, uint32_t rkey0) {
    mrStore_.emplace_back(new ibv_mr{});
    mrStore_.back()->lkey = lkey;
    handleStore_.emplace_back(new ncclIbMrHandle{});
    handleStore_.back()->mrs[0] = mrStore_.back().get();
    vas_.emplace_back(new uintptr_t[2]{base, base + 0x10000});
    rkeys_.emplace_back(new uint32_t[2]{rkey0, rkey0 + 1});
    lkeys_.emplace_back(new uint32_t[2]{lkey, lkey + 0x1000});  // the peer's lkey, as its regMrSym gathered it
    return {handleStore_.back().get(), vas_.back().get(), rkeys_.back().get(), lkeys_.back().get()};
  }
  struct ibv_send_wr Posted(size_t i) const { return posted_.at(i); }

  struct IbCastRmaIbProxyCtx proxyCtx_[1] {};
  void* sendComms_[2] = {};
  void* recvComms_[2] = {};
  struct IbCastRmaProxyMrHandle src_, dst_, sig_;
  std::vector<std::unique_ptr<ibv_mr>> mrStore_;
  std::vector<std::unique_ptr<ncclIbMrHandle>> handleStore_;
  std::vector<std::unique_ptr<uintptr_t[]>> vas_;
  std::vector<std::unique_ptr<uint32_t[]>> rkeys_;
  std::vector<std::unique_ptr<uint32_t[]>> lkeys_;
  std::vector<struct ibv_send_wr> posted_;
  std::vector<struct ibv_sge> postedSges_;
  int postResult_ = 0;
  HookOf<decltype(g_fakePostSend)> postSend_{g_fakePostSend, [this](struct ibv_qp* qp, struct ibv_send_wr* wr,
                                                                    struct ibv_send_wr**) {
                                               postedQp_ = qp;
                                               for (; wr; wr = wr->next) {
                                                 posted_.push_back(*wr);
                                                 postedSges_.push_back(wr->sg_list ? *wr->sg_list : ibv_sge{});
                                               }
                                               return postResult_;
                                             }};
  struct ibv_qp* postedQp_ = nullptr;
};

TEST_F(NetIbCastGinDataMicrotest, IPut_PostsOneSignaledWriteFromOurBufferToThePeers) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, 64, 16, &dst_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(postedQp_, &qp_);
  const struct ibv_send_wr wr = Posted(0);
  EXPECT_EQ(wr.opcode, IBV_WR_RDMA_WRITE);
  EXPECT_EQ(wr.send_flags, (unsigned)IBV_SEND_SIGNALED);
  EXPECT_EQ(wr.wr.rdma.remote_addr, 0x20u + 0x10000 + 16);
  EXPECT_EQ(wr.wr.rdma.rkey, 0xb1u + 1);
  EXPECT_EQ(postedSges_[0].addr, 0x10u + 8);
  EXPECT_EQ(postedSges_[0].length, 64u);
  EXPECT_EQ(postedSges_[0].lkey, 0xa0u);
  auto* req = static_cast<struct ncclIbRequest*>(request);
  EXPECT_EQ(wr.wr_id, (uint64_t)(req - send_->base.reqs));
  EXPECT_EQ(req->type, NCCL_NET_IB_REQ_GIN_IPUT);
  EXPECT_EQ(req->iput.rank, 1);
  EXPECT_EQ(req->ginProxyCtx, &proxyCtx_[0]);
  EXPECT_EQ(req->sock, &send_->base.sock);
  EXPECT_EQ(req->events[0], 1);
  EXPECT_EQ(req->devBases[0], &send_->devs[0].base);
}

TEST_F(NetIbCastGinDataMicrotest, IGet_PostsOneSignaledReadFromThePeersBufferIntoOurs) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iget(proxyCtx_, 0, 4, &dst_, 32, 12, &src_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  const struct ibv_send_wr wr = Posted(0);
  EXPECT_EQ(wr.opcode, IBV_WR_RDMA_READ);
  EXPECT_EQ(wr.send_flags, (unsigned)IBV_SEND_SIGNALED);
  EXPECT_EQ(wr.wr.rdma.remote_addr, 0x20u + 0x10000 + 4);
  EXPECT_EQ(wr.wr.rdma.rkey, 0xb2u);
  EXPECT_EQ(postedSges_[0].addr, 0x10u + 12);
  EXPECT_EQ(postedSges_[0].lkey, 0xa0u);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->type, NCCL_NET_IB_REQ_GIN_IGET);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->iget.rank, 1);
}

TEST_F(NetIbCastGinDataMicrotest, IPutSignal_WithData_ChainsAnUnsignaledWriteBeforeTheAtomicAdd) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 128, 0, &dst_, 1, 8, &sig_, 5, NCCL_NET_SIGNAL_OP_ADD,
                                         true, 0, &request),
            ncclSuccess);
  ASSERT_EQ(posted_.size(), 2u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);
  EXPECT_EQ(Posted(0).send_flags, 0u);
  EXPECT_EQ(postedSges_[0].length, 128u);
  const struct ibv_send_wr sig = Posted(1);
  EXPECT_EQ(sig.opcode, IBV_WR_ATOMIC_FETCH_AND_ADD);
  EXPECT_EQ(sig.send_flags, (unsigned)IBV_SEND_SIGNALED);
  EXPECT_EQ(sig.wr.atomic.remote_addr, 0x30u + 0x10000 + 8);
  EXPECT_EQ(sig.wr.atomic.compare_add, 5u);
  EXPECT_EQ(sig.wr.atomic.rkey, 0xb3u);
  EXPECT_EQ(postedSges_[1].addr, (uint64_t)(uintptr_t)&send_->putSignalScratchpad);
  EXPECT_EQ(postedSges_[1].lkey, 0x5cu);
  EXPECT_EQ(Posted(0).wr_id, Posted(1).wr_id);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->events[0], 1);
}

constexpr uint32_t kMiB = 1024u * 1024u;
constexpr uint64_t kIPutLocal = 0x10u + 8;
constexpr uint64_t kIPutRemote = 0x20u + 0x10000 + 16;
constexpr uint32_t kIPutLkey = 0xa0u;
constexpr uint32_t kIPutRkey = 0xb2u;

TEST_F(NetIbCastGinDataMicrotest, IPut_LargerThanTheCap_PostsChunksAndSignalsOnlyTheLast) {
  constexpr uint32_t kCap = 2u * kMiB;
  constexpr size_t kSize = 2u * kCap + 64;
  ApplyMaxMsgSize(kCap, 0);
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, kSize, 16, &dst_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 3u);
  EXPECT_EQ(postedQp_, &qp_);
  ExpectDataChunks(3, IBV_WR_RDMA_WRITE, kIPutLocal, kIPutRemote, kIPutLkey, kIPutRkey, kCap, kSize,
                   IBV_SEND_SIGNALED);
  auto* req = static_cast<struct ncclIbRequest*>(request);
  EXPECT_EQ(req->events[0], 1);
  EXPECT_EQ(Posted(0).wr_id, Posted(2).wr_id);
  EXPECT_EQ(Posted(2).wr_id, (uint64_t)(req - send_->base.reqs));
}

TEST_F(NetIbCastGinDataMicrotest, IGet_LargerThanTheCap_PostsChunksAndSignalsOnlyTheLast) {
  constexpr uint32_t kCap = 2u * kMiB;
  constexpr size_t kSize = 2u * kCap + 64;
  constexpr uint64_t kLocal = 0x10u + 12;
  constexpr uint64_t kRemote = 0x20u + 0x10000 + 4;
  ApplyMaxMsgSize(kCap, 0);
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iget(proxyCtx_, 0, 4, &dst_, kSize, 12, &src_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 3u);
  ExpectDataChunks(3, IBV_WR_RDMA_READ, kLocal, kRemote, kIPutLkey, kIPutRkey, kCap, kSize, IBV_SEND_SIGNALED);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->events[0], 1);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->type, NCCL_NET_IB_REQ_GIN_IGET);
}

TEST_F(NetIbCastGinDataMicrotest, IPutSignal_LargerThanTheCap_LeavesTheAtomicAsTheSignaledTail) {
  constexpr uint32_t kCap = 2u * kMiB;
  constexpr size_t kSize = 2u * kCap + 64;
  ApplyMaxMsgSize(kCap, 0);
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, kSize, 0, &dst_, 1, 8, &sig_, 5, NCCL_NET_SIGNAL_OP_ADD,
                                         true, 0, &request),
            ncclSuccess);
  ASSERT_EQ(posted_.size(), 4u);
  ExpectDataChunks(3, IBV_WR_RDMA_WRITE, 0x10u, 0x20u + 0x10000, kIPutLkey, kIPutRkey, kCap, kSize, 0u);
  const struct ibv_send_wr sig = Posted(3);
  EXPECT_EQ(sig.opcode, IBV_WR_ATOMIC_FETCH_AND_ADD);
  EXPECT_EQ(sig.send_flags, (unsigned)IBV_SEND_SIGNALED);
  EXPECT_EQ(sig.wr.atomic.remote_addr, 0x30u + 0x10000 + 8);
  EXPECT_EQ(sig.wr.atomic.compare_add, 5u);
  EXPECT_EQ(sig.wr.atomic.rkey, 0xb3u);
  EXPECT_EQ(postedSges_[3].addr, (uint64_t)(uintptr_t)&send_->putSignalScratchpad);
  EXPECT_EQ(postedSges_[3].lkey, 0x5cu);
  EXPECT_EQ(Posted(0).wr_id, sig.wr_id);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->events[0], 1);
}

TEST_F(NetIbCastGinDataMicrotest, IPut_SizeZero_PostsOneSignaledZeroLengthWrite) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, 0, 16, &dst_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  ExpectDataChunks(1, IBV_WR_RDMA_WRITE, kIPutLocal, kIPutRemote, kIPutLkey, kIPutRkey, UINT32_MAX, 0,
                   IBV_SEND_SIGNALED);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->events[0], 1);
}

TEST_F(NetIbCastGinDataMicrotest, IPut_UnsetEnvAndZeroPortMax_PostsOneWrite) {
  constexpr size_t kSize = 8u * kMiB;
  ApplyMaxMsgSize(-1, 0);
  EXPECT_GT(IbCastMaxPostSendBytes, kSize);
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, kSize, 16, &dst_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  ExpectDataChunks(1, IBV_WR_RDMA_WRITE, kIPutLocal, kIPutRemote, kIPutLkey, kIPutRkey, IbCastMaxPostSendBytes, kSize,
                   IBV_SEND_SIGNALED);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->events[0], 1);
}

TEST_F(NetIbCastGinDataMicrotest, IPut_UnsetEnvAndPortMax_SplitsAtThePortValue) {
  constexpr uint32_t kPort = 2u * kMiB;
  constexpr size_t kSize = kPort + 256;
  ApplyMaxMsgSize(-1, kPort);
  EXPECT_EQ(IbCastMaxPostSendBytes, kPort);
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, kSize, 16, &dst_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 2u);
  ExpectDataChunks(2, IBV_WR_RDMA_WRITE, kIPutLocal, kIPutRemote, kIPutLkey, kIPutRkey, kPort, kSize,
                   IBV_SEND_SIGNALED);
}

TEST_F(NetIbCastGinDataMicrotest, IPut_Gfx1250AndUnsetEnv_SplitsAt256MiB) {
  constexpr uint32_t kCap = 256u * kMiB;
  constexpr size_t kSize = (size_t)kCap + 128;
  ScopedHook props(g_hipGetDeviceProperties, [](hipDeviceProp_t* prop, int) {
    *prop = hipDeviceProp_t{};
    std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "gfx1250:sramecc+:xnack-");
    return hipSuccess;
  });
  ApplyMaxMsgSize(-1, 0);
  EXPECT_EQ(IbCastMaxPostSendBytes, kCap);
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, kSize, 16, &dst_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 2u);
  ExpectDataChunks(2, IBV_WR_RDMA_WRITE, kIPutLocal, kIPutRemote, kIPutLkey, kIPutRkey, kCap, kSize,
                   IBV_SEND_SIGNALED);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->events[0], 1);
}

TEST_F(NetIbCastGinDataMicrotest, IPut_RequestedCapBelowOneMiB_PostsOneMiBChunks) {
  constexpr size_t kSize = 2u * kMiB + 64;
  ApplyMaxMsgSize(4096, 0);
  EXPECT_EQ(IbCastMaxPostSendBytes, kMiB);
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, kSize, 16, &dst_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 3u);
  ExpectDataChunks(3, IBV_WR_RDMA_WRITE, kIPutLocal, kIPutRemote, kIPutLkey, kIPutRkey, kMiB, kSize,
                   IBV_SEND_SIGNALED);
}

TEST_F(NetIbCastGinDataMicrotest, IPut_PortMaxBelowOneMiB_PostsOneMiBChunks) {
  constexpr size_t kSize = 2u * kMiB + 64;
  ApplyMaxMsgSize(-1, 64u * 1024u);
  EXPECT_EQ(IbCastMaxPostSendBytes, kMiB);
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, kSize, 16, &dst_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 3u);
  ExpectDataChunks(3, IBV_WR_RDMA_WRITE, kIPutLocal, kIPutRemote, kIPutLkey, kIPutRkey, kMiB, kSize,
                   IBV_SEND_SIGNALED);
}

TEST_F(NetIbCastGinDataMicrotest, IPut_UnalignedPortMax_RoundsTheCapDown) {
  ApplyMaxMsgSize(-1, kMiB + 64);
  EXPECT_EQ(IbCastMaxPostSendBytes, kMiB);
}

TEST_F(NetIbCastGinDataMicrotest, IPut_TwoPorts_UsesTheSmallerLimit) {
  constexpr uint32_t kSmaller = 2u * kMiB;
  IbCastNDevs = 2;
  IbCastDevs[0].portAttr.max_msg_sz = 4u * kMiB;
  IbCastDevs[1].portAttr.max_msg_sz = kSmaller;
  IbCastInitMaxPostSendBytes();
  EXPECT_EQ(IbCastMaxPostSendBytes, kSmaller);
}

TEST_F(NetIbCastGinDataMicrotest, IPut_RequestedCap_OverridesGfx1250AndThePort) {
  constexpr uint32_t kRequested = 512u * kMiB;
  ScopedHook props(g_hipGetDeviceProperties, [](hipDeviceProp_t* prop, int) {
    *prop = hipDeviceProp_t{};
    std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "gfx1250:sramecc+:xnack-");
    return hipSuccess;
  });
  ApplyMaxMsgSize(kRequested, 2u * kMiB);
  EXPECT_EQ(IbCastMaxPostSendBytes, kRequested);
}

TEST_F(NetIbCastGinDataMicrotest, IPut_MoreChunksThanTheStackHolds_PostsThemFromTheHeap) {
  constexpr int kChunks = IB_CAST_MAX_STACK_WRS + 1;
  constexpr size_t kSize = (size_t)kMiB * (kChunks - 1) + 64;
  ApplyMaxMsgSize(kMiB, 0);
  EXPECT_EQ(IbCastMaxPostSendBytes, kMiB);
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, kSize, 16, &dst_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), (size_t)kChunks);
  ExpectDataChunks(kChunks, IBV_WR_RDMA_WRITE, kIPutLocal, kIPutRemote, kIPutLkey, kIPutRkey, kMiB, kSize,
                   IBV_SEND_SIGNALED);
}

TEST_F(NetIbCastGinDataMicrotest, IPutSignal_SizeZeroOrNoDestination_PostsOnlyTheSignal) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxyIPutSignal(proxyCtx_, 0, 0, &src_, 0, 0, &dst_, 1, 0, &sig_, 5, NCCL_NET_SIGNAL_OP_INC, false,
                                       0, &request),
            ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_ATOMIC_FETCH_AND_ADD);
  EXPECT_EQ(Posted(0).wr.atomic.compare_add, 1u);  // INC ignores the value
}

// With a size but no destination the PUT slot is left empty yet still posted, and the signal it
// should have chained to is never sent. Pins AICOMRCCL-3096; a fix flips this pin.
TEST_F(NetIbCastGinDataMicrotest, IPutSignal_KnownBug_DataWithoutADestinationPostsAnEmptyWrNotTheSignal) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxyIPutSignal(proxyCtx_, 0, 0, &src_, 64, 0, nullptr, 1, 0, &sig_, 5, NCCL_NET_SIGNAL_OP_ADD,
                                       false, 0, &request),
            ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(Posted(0).num_sge, 0);
  EXPECT_EQ(Posted(0).sg_list, nullptr);
  EXPECT_NE(Posted(0).opcode, IBV_WR_ATOMIC_FETCH_AND_ADD);
}

TEST_F(NetIbCastGinDataMicrotest, IPutSignal_UnsupportedOp_IsRejectedBeforeAnyPost) {
  void* request = nullptr;
  EXPECT_EQ(IbCastRmaIbProxyIPutSignal(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &sig_, 1, 0x7, false, 0, &request),
            ncclInvalidArgument);
  EXPECT_TRUE(posted_.empty());
}

TEST_F(NetIbCastGinDataMicrotest, IFlush_ReadsOurOwnRegistrationThroughTheLoopbackFlushQp) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iflush(proxyCtx_, 0, &dst_, 1, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(postedQp_, &flushQp_);
  const struct ibv_send_wr wr = Posted(0);
  EXPECT_EQ(wr.opcode, IBV_WR_RDMA_READ);
  EXPECT_EQ(wr.wr.rdma.remote_addr, 0x20u);  // rank 0's VA, not the peer's
  EXPECT_EQ(wr.wr.rdma.rkey, 0xb1u);
  EXPECT_EQ(postedSges_[0].lkey, 0xf1u);
  auto* req = static_cast<struct ncclIbRequest*>(request);
  EXPECT_EQ(req->type, NCCL_NET_IB_REQ_FLUSH);
  EXPECT_EQ(req->sock, &recv_->base.sock);
  EXPECT_EQ(req->events[0], 1);
}

TEST_F(NetIbCastGinDataMicrotest, DataPath_NoRequestOrPostFails_ReturnsTheError) {
  void* request = nullptr;
  postResult_ = EIO;
  EXPECT_EQ(IbCastRmaIbProxyIPut(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &request), ncclSystemError);
  EXPECT_EQ(IbCastRmaIbProxyIGet(proxyCtx_, 0, 0, &dst_, 8, 0, &src_, 1, 0, &request), ncclSystemError);
  EXPECT_EQ(IbCastRmaIbProxyIPutSignal(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &sig_, 1, NCCL_NET_SIGNAL_OP_INC, false,
                                       0, &request),
            ncclSystemError);
  EXPECT_EQ(IbCastRmaIbProxyIFlush(proxyCtx_, 0, &dst_, 1, &request), ncclSystemError);
  ScopedHook none(g_ibCastGetRequest, [](struct ncclIbNetCommBase*, struct ncclIbRequest**) {
    return ncclInternalError;
  });
  EXPECT_EQ(IbCastRmaIbProxyIPut(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &request), ncclInternalError);
  EXPECT_EQ(IbCastRmaIbProxyIGet(proxyCtx_, 0, 0, &dst_, 8, 0, &src_, 1, 0, &request), ncclInternalError);
  EXPECT_EQ(IbCastRmaIbProxyIPutSignal(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &sig_, 1, NCCL_NET_SIGNAL_OP_INC, false,
                                       0, &request),
            ncclInternalError);
  EXPECT_EQ(IbCastRmaIbProxyIFlush(proxyCtx_, 0, &dst_, 1, &request), ncclInternalError);
}

class NetIbCastGinTestMicrotest : public NetIbCastGinDataMicrotest {
 protected:
  // Completions handed out by the next poll, as (request, status) pairs.
  void Completions(std::vector<std::pair<struct ncclIbRequest*, enum ibv_wc_status>> wcs) {
    wcs_ = std::move(wcs);
  }
  std::vector<std::pair<struct ncclIbRequest*, enum ibv_wc_status>> wcs_;
  int pollResult_ = 0;
  HookOf<decltype(g_fakePollCq)> pollCq_{g_fakePollCq, [this](struct ibv_cq* cq, int n, struct ibv_wc* wc) {
                                           EXPECT_EQ(cq, &cq_);
                                           EXPECT_EQ(n, 4);
                                           if (pollResult_ < 0) return pollResult_;
                                           int i = 0;
                                           for (auto& [req, status] : wcs_) {
                                             memset(&wc[i], 0, sizeof(wc[i]));
                                             wc[i].wr_id = req - req->base->reqs;
                                             wc[i].status = status;
                                             wc[i].opcode = IBV_WC_RDMA_WRITE;
                                             wc[i].vendor_err = 0x81;
                                             i++;
                                           }
                                           wcs_.clear();
                                           return i;
                                         }};
};

TEST_F(NetIbCastGinTestMicrotest, Test_CompletesARequestOnceItsLastEventArrives) {
  void* a = nullptr;
  void* b = nullptr;
  ASSERT_EQ(IbCastRmaIbProxyIPut(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &a), ncclSuccess);
  ASSERT_EQ(IbCastRmaIbProxyIPut(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &b), ncclSuccess);
  auto* ra = static_cast<struct ncclIbRequest*>(a);
  auto* rb = static_cast<struct ncclIbRequest*>(b);
  int done = -1;
  ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, a, &done), ncclSuccess);  // nothing yet
  EXPECT_EQ(done, 0);
  // b's completion arrives while polling for a: it is charged to b, a stays pending.
  Completions({{rb, IBV_WC_SUCCESS}});
  ASSERT_EQ(IbCastRmaIbProxyTest(&cComm_, a, &done), ncclSuccess);
  EXPECT_EQ(done, 0);
  EXPECT_EQ(rb->events[0], 0);
  Completions({{ra, IBV_WC_SUCCESS}});
  ASSERT_EQ(IbCastRmaIbProxyTest(&cComm_, a, &done), ncclSuccess);
  EXPECT_EQ(done, 1);
  EXPECT_EQ(ra->type, NCCL_NET_IB_REQ_UNUSED);
  // b already has every event: done without polling.
  const int polls = pollCq_.calls;
  ASSERT_EQ(IbCastRmaIbProxyTest(&cComm_, b, &done), ncclSuccess);
  EXPECT_EQ(done, 1);
  EXPECT_EQ(pollCq_.calls, polls);
  EXPECT_EQ(rb->type, NCCL_NET_IB_REQ_UNUSED);
}

TEST_F(NetIbCastGinTestMicrotest, Test_FlushRequest_PollsTheRecvCommsCq) {
  struct ibv_cq recvCq {};
  recvCq.context = &ctx_;
  recv_->devs[0].base.cq = &recvCq;
  void* f = nullptr;
  ASSERT_EQ(IbCastRmaIbProxyIFlush(proxyCtx_, 0, &dst_, 1, &f), ncclSuccess);
  int done = -1;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq* cq, int, struct ibv_wc*) {
    EXPECT_EQ(cq, &recvCq);
    return 0;
  });
  ASSERT_EQ(IbCastRmaIbProxyTest(&cComm_, f, &done), ncclSuccess);
  EXPECT_EQ(poll.calls, 1);
}

TEST_F(NetIbCastGinTestMicrotest, Test_PollFails_ReturnsTheError) {
  void* a = nullptr;
  ASSERT_EQ(IbCastRmaIbProxyIPut(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &a), ncclSuccess);
  pollResult_ = -1;
  int done = -1;
  EXPECT_EQ(IbCastRmaIbProxyTest(&cComm_, a, &done), ncclSystemError);
}

TEST_F(NetIbCastGinTestMicrotest, Test_ErrorCompletion_IsARemoteErrorNamingTheHcaAndGids) {
  send_->devs[0].base.gidInfo.link_layer = IBV_LINK_LAYER_ETHERNET;
  send_->devs[0].base.gidInfo.localGid.raw[15] = 1;
  send_->base.remDevs[0].remoteGid.raw[15] = 2;
  struct ibv_context hcaCtx {};
  struct ibv_device hca {};
  snprintf(hca.name, sizeof(hca.name), "ionic_7");
  hcaCtx.device = &hca;
  struct ibv_pd hcaPd {};
  hcaPd.context = &hcaCtx;
  send_->devs[0].base.pd = &hcaPd;
  void* a = nullptr;
  ASSERT_EQ(IbCastRmaIbProxyIPut(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &a), ncclSuccess);
  Completions({{static_cast<struct ncclIbRequest*>(a), IBV_WC_REM_ACCESS_ERR}});
  int done = -1;
  std::string log = CaptureLog([&] { EXPECT_EQ(IbCastRmaIbProxyTest(&cComm_, a, &done), ncclRemoteError); });
  EXPECT_TRUE(LogHas(log, "localGid ::1 remoteGids::2")) << log;
  EXPECT_TRUE(LogHas(log, "hca ionic_7")) << log;
  EXPECT_EQ(done, 0);
}

// The error report now indexes devBases[] by the request's own device, not by the completion's
// place in the poll batch, so an error in a later completion slot of a one-device comm is reported
// cleanly as a remote error instead of crashing. Fixes AICOMRCCL-3095 (ported from net_ib under
// AICOMRCCL-2750); this flips the former known-bug pin.
TEST_F(NetIbCastGinTestMicrotest, Test_ErrorInTheSecondCompletionSlot_IsReportedWithoutCrashing) {
  struct ibv_context hcaCtx {};
  struct ibv_device hca {};
  snprintf(hca.name, sizeof(hca.name), "ionic_7");
  hcaCtx.device = &hca;
  struct ibv_pd hcaPd {};
  hcaPd.context = &hcaCtx;
  send_->devs[0].base.pd = &hcaPd;
  void* a = nullptr;
  void* b = nullptr;
  ASSERT_EQ(IbCastRmaIbProxyIPut(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &a), ncclSuccess);
  ASSERT_EQ(IbCastRmaIbProxyIPut(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &b), ncclSuccess);
  Completions({{static_cast<struct ncclIbRequest*>(b), IBV_WC_SUCCESS},
               {static_cast<struct ncclIbRequest*>(b), IBV_WC_REM_ACCESS_ERR}});
  int done = 0;
  EXPECT_EQ(IbCastRmaIbProxyTest(&cComm_, a, &done), ncclRemoteError);
}

TEST_F(NetIbCastGinTestMicrotest, Test_ErrorCompletionOnInfiniband_LeavesTheGidsOut) {
  struct ibv_context hcaCtx {};
  struct ibv_device hca {};
  hcaCtx.device = &hca;
  struct ibv_pd hcaPd {};
  hcaPd.context = &hcaCtx;
  send_->devs[0].base.pd = &hcaPd;
  send_->devs[0].base.gidInfo.link_layer = IBV_LINK_LAYER_INFINIBAND;
  void* a = nullptr;
  ASSERT_EQ(IbCastRmaIbProxyIPut(proxyCtx_, 0, 0, &src_, 8, 0, &dst_, 1, 0, &a), ncclSuccess);
  Completions({{static_cast<struct ncclIbRequest*>(a), IBV_WC_RETRY_EXC_ERR}});
  int done = -1;
  std::string log = CaptureLog([&] { EXPECT_EQ(IbCastRmaIbProxyTest(&cComm_, a, &done), ncclRemoteError); });
  EXPECT_FALSE(LogHas(log, "localGid")) << log;
}

class NetIbCastGinWriteOnlyMicrotest : public NetIbCastGinDataMicrotest {
 protected:
  void SetUp() override {
    NetIbCastGinDataMicrotest::SetUp();
    IbCastRmaBindWriteOnly();
    peers_.assign(2, IbCastGinPeerCtrl{});
    proxyCtx_[0].writeOnly = true;
    proxyCtx_[0].peers = peers_.data();
    proxyCtx_[0].cComm = &cComm_;
    src_.type = dst_.type = sig_.type = NCCL_PTR_HOST;
    txMr_.lkey = 0x71;
    txMr_.rkey = 0x72;
    peers_[1].txMr = &txMr_;
    peers_[1].txStaging = staging_;
    peers_[1].peerMailboxAddr = 0x9000;
    peers_[1].peerMailboxRkey = 0x81;
    recv_->base.qps[0].qp = &qp_;
    pollCalls_ = 0;
  }
  void TearDown() override {
    for (auto& peer : peers_) g_hostAllocs.Free(peer.queue);
    proxyCtx_[0].peers = nullptr;
    IbCastRmaBindNative();
    NetIbCastGinDataMicrotest::TearDown();
  }

  std::vector<IbCastGinPeerCtrl> peers_;
  IbCastGinMailboxSlot staging_[IBCAST_GIN_MAILBOX_DEPTH] {};
  struct ibv_mr txMr_ {};
  int pollCalls_ = 0;
  HookOf<decltype(g_fakePostRecv)> postRecv_{g_fakePostRecv,
                                            [](struct ibv_qp*, struct ibv_recv_wr*, struct ibv_recv_wr**) { return 0; }};
};

TEST_F(NetIbCastGinWriteOnlyMicrotest, IPutSignal_SignalOnly_PostsWriteWithImmNotAtomic) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 0, 0, &dst_, 1, 8, &sig_, 5, NCCL_NET_SIGNAL_OP_INC,
                                         false, 0, &request),
            ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
  EXPECT_EQ(be32toh(Posted(0).imm_data), IBCAST_GIN_IMM_DUMMY);  // the type is in the slot, not in the immediate
  EXPECT_EQ(staging_[0].op, IBCAST_GIN_OP_ATOMIC);
  EXPECT_EQ(Posted(0).wr.rdma.remote_addr, 0x9000u);
  EXPECT_EQ(Posted(0).wr.rdma.rkey, 0x81u);
  EXPECT_EQ(Posted(0).send_flags, (unsigned)IBV_SEND_SIGNALED);
  EXPECT_EQ(staging_[0].addend, 1u);
  EXPECT_EQ(staging_[0].cellAddr, 0x30u + 0x10000 + 8);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->events[0], 1);
}

TEST_F(NetIbCastGinWriteOnlyMicrotest, IPutSignal_WithData_ChainsAnUnsignaledWriteBeforeTheImm) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 128, 0, &dst_, 1, 8, &sig_, 5, NCCL_NET_SIGNAL_OP_ADD,
                                         true, 0, &request),
            ncclSuccess);
  ASSERT_EQ(posted_.size(), 2u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);
  EXPECT_EQ(Posted(0).send_flags, 0u);
  EXPECT_EQ(Posted(1).opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
  EXPECT_EQ(be32toh(Posted(1).imm_data), IBCAST_GIN_IMM_DUMMY);
  EXPECT_EQ(staging_[0].op, IBCAST_GIN_OP_ATOMIC);
  EXPECT_EQ(staging_[0].addend, 5u);
}

TEST_F(NetIbCastGinWriteOnlyMicrotest, IGet_PostsWriteWithImmNotRead) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iget(proxyCtx_, 0, 4, &dst_, 32, 12, &src_, 1, 0, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
  EXPECT_EQ(be32toh(Posted(0).imm_data), IBCAST_GIN_IMM_DUMMY);
  EXPECT_EQ(staging_[0].op, IBCAST_GIN_OP_GET);
  EXPECT_EQ(Posted(0).wr_id, NCCL_IB_RECV_WR_ID_DUMMY);
  EXPECT_EQ(staging_[0].size, 32u);
  EXPECT_EQ(staging_[0].srcAddr, 0x20u + 0x10000 + 4);
  EXPECT_EQ(staging_[0].srcLkey, dst_.lkeys[1]);  // the target's own lkey for the source window
  EXPECT_EQ(staging_[0].srcLkey, 0xa1u + 0x1000);
  EXPECT_EQ(staging_[0].dstRkey, src_.rkeys[0]);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->events[0], 1);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->type, NCCL_NET_IB_REQ_GIN_IGET);
  EXPECT_EQ(peers_[1].outstandingGetData, 1u);
}

// ROCM-35349: the NIC rejects RDMA READ in write-only mode, so iflush posts no work request. The request carries no
// events and completes on its first test. (dst_ is a host window here, so the GPU touch is not taken.)
TEST_F(NetIbCastGinWriteOnlyMicrotest, IFlush_PostsNoReadAndCompletesOnTheFirstTest) {
  ScopedHook gpuCopy(g_hipMemcpyAsync,
                     [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; });
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iflush(proxyCtx_, 0, &dst_, 1, &request), ncclSuccess);
  ASSERT_NE(request, nullptr);
  EXPECT_TRUE(posted_.empty());
  EXPECT_EQ(gpuCopy.calls, 0);  // a host window has no GPU touch
  auto* req = static_cast<struct ncclIbRequest*>(request);
  EXPECT_EQ(req->type, NCCL_NET_IB_REQ_FLUSH);
  EXPECT_EQ(req->events[0], 0);
  int done = -1;
  // test() runs the context progress first, which polls the CQs; nothing is pending.
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc*) { return 0; });
  ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
  EXPECT_EQ(done, 1);
  EXPECT_TRUE(posted_.empty());
}

// No RDMA READ and no RCCL fence for a GPU window, but on AINIC the driver does the GDR flush and
// NCCL_GDR_FLUSH_DISABLE=1 (the default) says to rely on it. The flush then completes on its first test and posts
// nothing, in every RCCL_IB_WRITE_ONLY mode (the probe-selected auto mode and the forced one alike). No device-to-host
// copy is made: it would not order earlier inbound writes, so it would only add a stream sync to the progress thread.
TEST_F(NetIbCastGinWriteOnlyMicrotest, IFlush_GpuWindow_AinicWithGdrFlushDisabled_CompletesAtOnceAndPostsNothing) {
  for (int64_t pref : {int64_t(-1), int64_t(1)}) {
    SCOPED_TRACE(::testing::Message() << "RCCL_IB_WRITE_ONLY=" << pref);
    params_.Set("RCCL_IB_WRITE_ONLY", pref);
    IbCastAinicRoce = true;
    IbCastGdrFlushDisable = 1;
    proxyCtx_[0].driverFlushNoted = false;
    dst_.type = NCCL_PTR_CUDA;
    ScopedHook copy(g_hipMemcpyAsync,
                    [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; });
    ScopedHook sync(g_hipStreamSynchronize, [](hipStream_t) { return hipSuccess; });
    void* request = nullptr;
    ASSERT_EQ(IbCastRmaIbProxy.iflush(proxyCtx_, 0, &dst_, 1, &request), ncclSuccess);
    ASSERT_NE(request, nullptr);
    EXPECT_TRUE(posted_.empty());
    EXPECT_EQ(copy.calls, 0);
    EXPECT_EQ(sync.calls, 0);
    auto* req = static_cast<struct ncclIbRequest*>(request);
    EXPECT_EQ(req->type, NCCL_NET_IB_REQ_FLUSH);
    EXPECT_EQ(req->events[0], 0);
    EXPECT_TRUE(proxyCtx_[0].driverFlushNoted);

    int done = -1;
    ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc*) { return 0; });
    ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
    EXPECT_EQ(done, 1);
  }
}

// Nothing to rely on: not AINIC, or the user asked for the GDR flush back with NCCL_GDR_FLUSH_DISABLE=0. Reporting the
// flush as done would let a kernel read stale data, so it is declined: an error, no copy, and no request taken. A host
// window needs no fence and is unaffected (IFlush_PostsNoReadAndCompletesOnTheFirstTest). RCCL_IB_WRITE_ONLY does not
// change this, including the forced mode.
TEST_F(NetIbCastGinWriteOnlyMicrotest, IFlush_GpuWindow_NothingToRelyOn_IsDeclinedAndTakesNoRequest) {
  struct Case {
    bool ainic;
    int gdrFlushDisable;
    int64_t pref;
  };
  for (const Case& c :
       {Case{false, 1, -1}, Case{false, 1, 1}, Case{false, 0, -1}, Case{true, 0, -1}, Case{true, 0, 1}}) {
    SCOPED_TRACE(::testing::Message() << "ainic=" << c.ainic << " NCCL_GDR_FLUSH_DISABLE=" << c.gdrFlushDisable
                                      << " RCCL_IB_WRITE_ONLY=" << c.pref);
    params_.Set("RCCL_IB_WRITE_ONLY", c.pref);
    IbCastAinicRoce = c.ainic;
    IbCastGdrFlushDisable = c.gdrFlushDisable;
    proxyCtx_[0].driverFlushNoted = false;
    dst_.type = NCCL_PTR_CUDA;
    ScopedHook copy(g_hipMemcpyAsync,
                    [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; });
    ScopedHook sync(g_hipStreamSynchronize, [](hipStream_t) { return hipSuccess; });
    void* request = reinterpret_cast<void*>(0x1);
    ncclResult_t res = ncclSuccess;
    const std::string log = CaptureLog([&] { res = IbCastRmaIbProxy.iflush(proxyCtx_, 0, &dst_, 1, &request); });
    EXPECT_EQ(res, ncclInvalidUsage);
    EXPECT_EQ(request, reinterpret_cast<void*>(0x1)) << "no request is produced for a declined flush";
    EXPECT_EQ(copy.calls, 0);
    EXPECT_EQ(sync.calls, 0);
    EXPECT_TRUE(posted_.empty());
    EXPECT_FALSE(proxyCtx_[0].driverFlushNoted);
    EXPECT_TRUE(LogHas(log, "NCCL_GDR_FLUSH_DISABLE")) << log;
  }
}

// A declined flush must not consume a request slot: the next request handed out is the same one.
TEST_F(NetIbCastGinWriteOnlyMicrotest, IFlush_GpuWindow_Declined_DoesNotLeakARequest) {
  IbCastAinicRoce = false;
  dst_.type = NCCL_PTR_CUDA;
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iflush(proxyCtx_, 0, &dst_, 1, &request), ncclInvalidUsage);
  dst_.type = NCCL_PTR_HOST;
  ASSERT_EQ(IbCastRmaIbProxy.iflush(proxyCtx_, 0, &dst_, 1, &request), ncclSuccess);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request), &recv_->base.reqs[0]);
}

// Only FETCH_ADD failed: the NIC still completes RDMA READ, so a GPU-window flush keeps the real loopback READ fence
// in write-only mode, in auto mode too. Its completion arrives on the recv CQ (the flush QP shares it) and is matched
// to the recv comm's request, so test reports it done; no device-to-host copy is made.
TEST_F(NetIbCastGinWriteOnlyMicrotest, IFlush_GpuWindow_WithReadWorking_KeepsTheLoopbackReadAndCompletesOnItsCqe) {
  params_.Set("RCCL_IB_WRITE_ONLY", -1);
  proxyCtx_[0].readFlush = true;
  dst_.type = NCCL_PTR_CUDA;
  ScopedHook copy(g_hipMemcpyAsync, [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; });
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iflush(proxyCtx_, 0, &dst_, 1, &request), ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(postedQp_, &flushQp_);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_READ);
  EXPECT_EQ(Posted(0).wr.rdma.remote_addr, 0x20u);  // our own window
  EXPECT_EQ(copy.calls, 0);
  auto* req = static_cast<struct ncclIbRequest*>(request);
  ASSERT_EQ(req->events[0], 1);

  const uint64_t wrId = req - recv_->base.reqs;
  bool deliver = false;
  // The recv CQ is the first poll of a pass.
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (!deliver) return 0;
    deliver = false;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RDMA_READ;
    wc->wr_id = wrId;
    return 1;
  });
  int done = -1;
  ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
  EXPECT_EQ(done, 0);
  deliver = true;
  ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
  EXPECT_EQ(done, 1);
  EXPECT_EQ(req->type, NCCL_NET_IB_REQ_UNUSED);
  EXPECT_EQ(send_->base.reqs[wrId].events[0], 0) << "the send comm's request with the same index is untouched";
}

// A host window needs no fence, so it posts nothing even when the READ works.
TEST_F(NetIbCastGinWriteOnlyMicrotest, IFlush_HostWindow_WithReadWorking_StillPostsNoRead) {
  proxyCtx_[0].readFlush = true;
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iflush(proxyCtx_, 0, &dst_, 1, &request), ncclSuccess);
  EXPECT_TRUE(posted_.empty());
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->events[0], 0);
}

// A failed progress pass may have consumed a completion whose request now never finishes, and the GIN proxy ignores
// what rmaProgress returns. So the first failure sticks: later progress and test calls return it, even on a clean pass,
// and queryLastError reports it.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_AFailure_IsStickyAndReportedByQueryLastError) {
  ASSERT_EQ(IbCastRmaIbProxy.queryLastError, IbCastRmaIbProxyQueryLastError);
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, 64, 16, &dst_, 1, 0, &request), ncclSuccess);
  bool hasError = true;
  ASSERT_EQ(IbCastRmaIbProxy.queryLastError(proxyCtx_, &hasError), ncclSuccess);
  EXPECT_FALSE(hasError);

  bool fail = true;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (!fail) return 0;
    fail = false;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_REM_ACCESS_ERR;
    return 1;
  });
  EXPECT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclRemoteError);
  EXPECT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclRemoteError) << "the next pass would be clean";
  int done = -1;
  EXPECT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclRemoteError);
  ASSERT_EQ(IbCastRmaIbProxy.queryLastError(proxyCtx_, &hasError), ncclSuccess);
  EXPECT_TRUE(hasError);
}

TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_AtomicSlot_AddsOnTheHostCell) {
  // Put this slot at the end of a credit batch, with the credit target set, so the same pass also publishes the head.
  constexpr uint64_t kBatchEnd = IBCAST_GIN_READPOS_BATCH;
  constexpr uint64_t kReadPosAddr = 0xA000;
  uint64_t cell = 10;
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  rx[(kBatchEnd - 1) % IBCAST_GIN_MAILBOX_DEPTH].op = IBCAST_GIN_OP_ATOMIC;
  rx[(kBatchEnd - 1) % IBCAST_GIN_MAILBOX_DEPTH].cellAddr = (uint64_t)(uintptr_t)&cell;
  rx[(kBatchEnd - 1) % IBCAST_GIN_MAILBOX_DEPTH].addend = 3;
  struct ibv_mr readPosMr {};
  readPosMr.lkey = 0x91;
  peers_[1].rxMailbox = rx;
  peers_[1].readPos = kBatchEnd - 1;
  peers_[1].lastPublished = 0;
  peers_[1].readPosMr = &readPosMr;
  peers_[1].peerReadPosAddr = kReadPosAddr;
  peers_[1].peerReadPosRkey = 0x82;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++) return 0;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  EXPECT_EQ(cell, 13u);
  EXPECT_EQ(peers_[1].readPos, kBatchEnd);
  // The consumed slot's receive entry is posted back to the RQ, exactly once.
  EXPECT_EQ(postRecv_.calls, 1);
  // And the batch it completed is acknowledged with one write of the head into the producer's remoteReadPos.
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);
  EXPECT_EQ(Posted(0).wr.rdma.remote_addr, kReadPosAddr);
  EXPECT_EQ(Posted(0).wr.rdma.rkey, 0x82u);
  EXPECT_EQ(postedSges_[0].addr, (uint64_t)(uintptr_t)&peers_[1].readPos);
  EXPECT_EQ(postedSges_[0].lkey, 0x91u);
  EXPECT_EQ(peers_[1].lastPublished, kBatchEnd);
}

// A signal into GPU memory is applied by the progress thread as a read-modify-write on the private stream: copy the cell
// out, wait, add, copy it back, wait. The wait between the read and the write is what keeps the add from using a stale
// value.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_AtomicSlotOnACudaCell_ReadsAddsAndWritesBackOnThePrivateStream) {
  // RCCL_IB_WRITE_ONLY_SIGNAL_MODE is unset: the default, mode 0, applies each signal on its own, with copies.
  uint64_t cell = 10;  // stands in for device memory: the fake copies are host copies
  std::vector<std::string> order;
  hipStream_t copyStream[2] = {nullptr, nullptr};
  ScopedHook mkStream(g_hipStreamCreateWithFlags, [](hipStream_t* s, unsigned) {
    *s = reinterpret_cast<hipStream_t>(0x7e57);
    return hipSuccess;
  });
  ScopedHook copy(g_hipMemcpyAsync, [&](void* d, const void* s, size_t n, hipMemcpyKind k, hipStream_t st) {
    EXPECT_EQ(n, sizeof(uint64_t));
    if (k == hipMemcpyDeviceToHost) {
      EXPECT_EQ(s, &cell);
      copyStream[0] = st;
      order.push_back("read");
    } else {
      EXPECT_EQ(k, hipMemcpyHostToDevice);
      EXPECT_EQ(d, &cell);
      copyStream[1] = st;
      order.push_back("write");
    }
    memcpy(d, s, n);
    return hipSuccess;
  });
  ScopedHook sync(g_hipStreamSynchronize, [&](hipStream_t) {
    order.push_back("wait");
    return hipSuccess;
  });
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  rx[0].op = IBCAST_GIN_OP_ATOMIC;
  rx[0].cellAddr = (uint64_t)(uintptr_t)&cell;
  rx[0].addend = 3;
  rx[0].isCuda = 1;
  peers_[1].rxMailbox = rx;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++) return 0;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  EXPECT_EQ(cell, 13u);
  EXPECT_EQ(order, (std::vector<std::string>{"read", "wait", "write", "wait"}));
  EXPECT_NE(copyStream[0], nullptr);
  EXPECT_EQ(copyStream[0], copyStream[1]);  // one stream for the whole update
  EXPECT_EQ(peers_[1].readPos, 1u);
}

// Mode 1 tests: a hook on the kernel launch stands in for the kernel.
struct SigLaunch {
  const void* fn;
  unsigned grid, block;
  hipStream_t stream;
  int n;
  IbCastSigBatchArgs args;
};

TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_AtomicSlotOnACudaCell_AppliesWithOneAsyncKernelLaunch) {
  params_.Set("RCCL_IB_WRITE_ONLY_SIGNAL_MODE", 1);
  std::vector<SigLaunch> launches;
  ScopedHook mkStream(g_hipStreamCreateWithFlags, [](hipStream_t* s, unsigned) {
    *s = reinterpret_cast<hipStream_t>(0x7e57);
    return hipSuccess;
  });
  ScopedHook launch(g_hipLaunchKernel, [&](const void* fn, dim3 grid, dim3 block, void** args, size_t shmem,
                                           hipStream_t st) {
    EXPECT_EQ(shmem, 0u);
    SigLaunch l {fn, grid.x, block.x, st, *static_cast<int*>(args[1]), *static_cast<IbCastSigBatchArgs*>(args[0])};
    launches.push_back(l);
    return hipSuccess;
  });
  // The signal is applied by the kernel alone: no copy of the cell and no wait on the stream.
  ScopedHook copy(g_hipMemcpyAsync, [&](void*, const void*, size_t, hipMemcpyKind, hipStream_t) {
    ADD_FAILURE() << "a GPU cell must not be read-modify-written with copies";
    return hipSuccess;
  });
  ScopedHook sync(g_hipStreamSynchronize, [&](hipStream_t) {
    ADD_FAILURE() << "the signal kernel launch is asynchronous";
    return hipSuccess;
  });
  uint64_t cell = 10;  // stands in for device memory
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  rx[0].op = IBCAST_GIN_OP_ATOMIC;
  rx[0].cellAddr = (uint64_t)(uintptr_t)&cell;
  rx[0].addend = 3;
  rx[0].isCuda = 1;
  peers_[1].rxMailbox = rx;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++) return 0;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  ASSERT_EQ(launches.size(), 1u);
  EXPECT_EQ(launches[0].fn, (const void*)IbCastSigApplyKernel);
  EXPECT_EQ(launches[0].grid, 1u);
  EXPECT_EQ(launches[0].block, (unsigned)IBCAST_SIG_BATCH_MAX);
  EXPECT_EQ(launches[0].stream, reinterpret_cast<hipStream_t>(0x7e57)) << "the thread's private stream";
  ASSERT_EQ(launches[0].n, 1);
  EXPECT_EQ(launches[0].args.e[0].addr, (uint64_t)(uintptr_t)&cell);
  EXPECT_EQ(launches[0].args.e[0].add, 3u);
  EXPECT_EQ(peers_[1].readPos, 1u);
}

// Only 0 and 1 exist. Any other value is reported and behaves as the default, mode 0: copies, no kernel.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_UnknownSignalMode_UsesCopiesNotTheKernel) {
  params_.Set("RCCL_IB_WRITE_ONLY_SIGNAL_MODE", 7);
  uint64_t cell = 10;  // stands in for device memory: the fake copies are host copies
  ScopedHook mkStream(g_hipStreamCreateWithFlags, [](hipStream_t* s, unsigned) {
    *s = reinterpret_cast<hipStream_t>(0x7e57);
    return hipSuccess;
  });
  ScopedHook launch(g_hipLaunchKernel, [&](const void*, dim3, dim3, void**, size_t, hipStream_t) {
    ADD_FAILURE() << "an unknown mode must not launch the signal kernel";
    return hipSuccess;
  });
  ScopedHook copy(g_hipMemcpyAsync, [&](void* d, const void* s, size_t n, hipMemcpyKind, hipStream_t) {
    memcpy(d, s, n);
    return hipSuccess;
  });
  ScopedHook sync(g_hipStreamSynchronize, [](hipStream_t) { return hipSuccess; });
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  rx[0].op = IBCAST_GIN_OP_ATOMIC;
  rx[0].cellAddr = (uint64_t)(uintptr_t)&cell;
  rx[0].addend = 3;
  rx[0].isCuda = 1;
  peers_[1].rxMailbox = rx;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++) return 0;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  EXPECT_EQ(cell, 13u);
  EXPECT_EQ(copy.calls, 2);
}

// Signals to the same cell within one pass are summed into one entry; other cells keep their own, in arrival order. The
// whole pass is one launch.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_AtomicSlotsOnACudaCell_SameCellSummedIntoOneEntryPerLaunch) {
  params_.Set("RCCL_IB_WRITE_ONLY_SIGNAL_MODE", 1);
  std::vector<SigLaunch> launches;
  ScopedHook launch(g_hipLaunchKernel, [&](const void* fn, dim3 grid, dim3 block, void** args, size_t,
                                           hipStream_t st) {
    launches.push_back(
        {fn, grid.x, block.x, st, *static_cast<int*>(args[1]), *static_cast<IbCastSigBatchArgs*>(args[0])});
    return hipSuccess;
  });
  uint64_t cellA = 0, cellB = 0;
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  const uint64_t cells[3] = {(uint64_t)(uintptr_t)&cellA, (uint64_t)(uintptr_t)&cellB, (uint64_t)(uintptr_t)&cellA};
  const uint64_t adds[3] = {3, 4, 5};
  for (int i = 0; i < 3; i++) {
    rx[i].op = IBCAST_GIN_OP_ATOMIC;
    rx[i].cellAddr = cells[i];
    rx[i].addend = adds[i];
    rx[i].isCuda = 1;
  }
  peers_[1].rxMailbox = rx;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++) return 0;
    for (int i = 0; i < 3; i++) {
      memset(&wc[i], 0, sizeof(wc[i]));
      wc[i].status = IBV_WC_SUCCESS;
      wc[i].opcode = IBV_WC_RECV_RDMA_WITH_IMM;
      wc[i].imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
      wc[i].wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    }
    return 3;
  });
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  ASSERT_EQ(launches.size(), 1u);
  ASSERT_EQ(launches[0].n, 2);
  EXPECT_EQ(launches[0].args.e[0].addr, cells[0]);
  EXPECT_EQ(launches[0].args.e[0].add, 8u) << "3 + 5 on the same cell";
  EXPECT_EQ(launches[0].args.e[1].addr, cells[1]);
  EXPECT_EQ(launches[0].args.e[1].add, 4u);
  EXPECT_EQ(peers_[1].readPos, 3u);
}

// A pass without GPU signals launches nothing, and a failed launch is reported by the progress call.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_NoGpuSignal_NoLaunch_FailedLaunchIsReported) {
  params_.Set("RCCL_IB_WRITE_ONLY_SIGNAL_MODE", 1);
  int launches = 0;
  hipError_t launchResult = hipSuccess;
  ScopedHook launch(g_hipLaunchKernel, [&](const void*, dim3, dim3, void**, size_t, hipStream_t) {
    launches++;
    return launchResult;
  });
  uint64_t cell = 0;
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  rx[0].op = IBCAST_GIN_OP_ATOMIC;
  rx[0].cellAddr = (uint64_t)(uintptr_t)&cell;
  rx[0].addend = 1;
  rx[0].isCuda = 1;
  peers_[1].rxMailbox = rx;
  bool deliver = false;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (!deliver) return 0;
    deliver = false;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  EXPECT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  EXPECT_EQ(launches, 0);

  deliver = true;
  launchResult = hipErrorLaunchFailure;
  EXPECT_NE(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  EXPECT_EQ(launches, 1);
}

// A batch holds IBCAST_SIG_BATCH_MAX entries. The 32nd distinct cell fills it and flushes it at once, so the 33rd
// starts the next batch instead of writing past the end of the first. A cell on another device also ends the batch:
// one launch runs on one device.
TEST_F(NetIbCastGinWriteOnlyMicrotest, BatchSignal_FullBatchFlushesAtOnceAndTheNextCellStartsANewBatch) {
  params_.Set("RCCL_IB_WRITE_ONLY_SIGNAL_MODE", 1);
  ScopedHook mkStream(g_hipStreamCreateWithFlags, [](hipStream_t* s, unsigned) {
    *s = reinterpret_cast<hipStream_t>(0x7e57);
    return hipSuccess;
  });
  std::vector<SigLaunch> launches;
  ScopedHook launch(g_hipLaunchKernel, [&](const void* fn, dim3 grid, dim3 block, void** args, size_t,
                                           hipStream_t st) {
    launches.push_back(
        {fn, grid.x, block.x, st, *static_cast<int*>(args[1]), *static_cast<IbCastSigBatchArgs*>(args[0])});
    return hipSuccess;
  });
  const int total = IBCAST_SIG_BATCH_MAX + 1;
  for (int i = 0; i < total; i++) {
    ASSERT_EQ(IbCastRmaBatchSignal(0x1000 + 8 * i, 1 + i), ncclSuccess);
    EXPECT_EQ(launches.size(), i + 1 < IBCAST_SIG_BATCH_MAX ? 0u : 1u) << "after cell " << i;
  }
  ASSERT_EQ(IbCastRmaFlushSignalBatch(), ncclSuccess);
  ASSERT_EQ(launches.size(), 2u);
  ASSERT_EQ(launches[0].n, IBCAST_SIG_BATCH_MAX);
  for (int i = 0; i < IBCAST_SIG_BATCH_MAX; i++) {
    EXPECT_EQ(launches[0].args.e[i].addr, (uint64_t)(0x1000 + 8 * i)) << i;
    EXPECT_EQ(launches[0].args.e[i].add, (uint64_t)(1 + i)) << i;
  }
  ASSERT_EQ(launches[1].n, 1);
  EXPECT_EQ(launches[1].args.e[0].addr, (uint64_t)(0x1000 + 8 * IBCAST_SIG_BATCH_MAX));
  EXPECT_EQ(launches[1].args.e[0].add, (uint64_t)total);
}

TEST_F(NetIbCastGinWriteOnlyMicrotest, BatchSignal_CellOnAnotherDeviceFlushesTheBatchOnTheDeviceThatOwnsIt) {
  params_.Set("RCCL_IB_WRITE_ONLY_SIGNAL_MODE", 1);
  ScopedHook mkStream(g_hipStreamCreateWithFlags, [](hipStream_t* s, unsigned) {
    *s = reinterpret_cast<hipStream_t>(0x7e57);
    return hipSuccess;
  });
  // Addresses below 0x2000 live on device 0, the rest on device 1.
  ScopedHook attrs(g_hipPointerGetAttributes, [](hipPointerAttribute_t* attr, const void* ptr) {
    *attr = hipPointerAttribute_t{};
    attr->device = reinterpret_cast<uintptr_t>(ptr) < 0x2000 ? 0 : 1;
    return hipSuccess;
  });
  struct Launch {
    int device;
    int n;
    uint64_t addr0;
  };
  std::vector<Launch> launches;
  ScopedHook launch(g_hipLaunchKernel, [&](const void*, dim3, dim3, void** args, size_t, hipStream_t) {
    int dev = -1;
    EXPECT_EQ(hipGetDevice(&dev), hipSuccess);
    launches.push_back({dev, *static_cast<int*>(args[1]), static_cast<IbCastSigBatchArgs*>(args[0])->e[0].addr});
    return hipSuccess;
  });
  int callerDev = -1;
  ASSERT_EQ(hipGetDevice(&callerDev), hipSuccess);
  ASSERT_EQ(IbCastRmaBatchSignal(0x1000, 1), ncclSuccess);
  ASSERT_EQ(IbCastRmaBatchSignal(0x1008, 1), ncclSuccess);
  EXPECT_TRUE(launches.empty()) << "same device: still collecting";
  ASSERT_EQ(IbCastRmaBatchSignal(0x3000, 1), ncclSuccess);
  ASSERT_EQ(launches.size(), 1u) << "the device-0 batch goes out before the device-1 cell is added";
  EXPECT_EQ(launches[0].device, 0);
  EXPECT_EQ(launches[0].n, 2);
  EXPECT_EQ(launches[0].addr0, 0x1000u);
  ASSERT_EQ(IbCastRmaFlushSignalBatch(), ncclSuccess);
  ASSERT_EQ(launches.size(), 2u);
  EXPECT_EQ(launches[1].device, 1);
  EXPECT_EQ(launches[1].n, 1);
  EXPECT_EQ(launches[1].addr0, 0x3000u);
  int after = -1;
  ASSERT_EQ(hipGetDevice(&after), hipSuccess);
  EXPECT_EQ(after, callerDev) << "the caller's device is restored";
}

#ifdef ENABLE_ROCSHMEM_GIN
// Mode 2: the batch is applied by host-driven SDMA atomic adds, and the kernel is the fallback.
class NetIbCastGinSdmaSignalMicrotest : public NetIbCastGinWriteOnlyMicrotest {
 protected:
  void SetUp() override {
    NetIbCastGinWriteOnlyMicrotest::SetUp();
    params_.Set("RCCL_IB_WRITE_ONLY_SIGNAL_MODE", 2);
  }
  // The process-wide context table outlives a test, so give back what the test took.
  void TearDown() override {
    while (open_ > 0) ReleaseContext();
    NetIbCastGinWriteOnlyMicrotest::TearDown();
  }

  // Context setup/teardown for the calling thread's device. Setup creates the device's SDMA context.
  void SetUpContext() {
    IbCastSigSdmaRefAdd();
    open_++;
  }
  void ReleaseContext() {
    IbCastSigSdmaRefRelease();
    open_--;
  }

  // Delivers one signal to a GPU cell and runs a progress pass, which flushes the batch.
  ncclResult_t ProgressWithGpuSignal(uint64_t cell, uint64_t add) {
    rx_[0].op = IBCAST_GIN_OP_ATOMIC;
    rx_[0].cellAddr = cell;
    rx_[0].addend = add;
    rx_[0].isCuda = 1;
    peers_[1].rxMailbox = rx_;
    ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
      if (pollCalls_++) return 0;
      memset(wc, 0, sizeof(*wc));
      wc->status = IBV_WC_SUCCESS;
      wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
      wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
      wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
      return 1;
    });
    return IbCastRmaIbProxy.rmaProgress(proxyCtx_);
  }

  IbCastGinMailboxSlot rx_[IBCAST_GIN_MAILBOX_DEPTH] {};
  gin_anvil_sdma_host_inc_t handle_ = reinterpret_cast<gin_anvil_sdma_host_inc_t>(0x5d3a);
  int open_ = 0;
  std::vector<gin_anvil_sdma_host_inc_t> destroyed_;
  ScopedHook<void(gin_anvil_sdma_host_inc_t)> destroyHook_{g_ginAnvilSdmaHostIncDestroy,
                                                           [this](gin_anvil_sdma_host_inc_t h) {
                                                             destroyed_.push_back(h);
                                                           }};
  ScopedHook<hipError_t(hipStream_t*, unsigned)> mkStream_{g_hipStreamCreateWithFlags, [](hipStream_t* s, unsigned) {
                                                             *s = reinterpret_cast<hipStream_t>(0x7e57);
                                                             return hipSuccess;
                                                           }};
};

TEST_F(NetIbCastGinSdmaSignalMicrotest, Progress_SdmaSubmitSucceeds_AppliesTheBatchWithoutAKernelLaunch) {
  ScopedHook create(g_ginAnvilSdmaHostIncCreate, [&](int, gin_anvil_sdma_host_inc_t* h) {
    *h = handle_;
    return 0;
  });
  std::vector<gin_anvil_sdma_inc_t> submitted;
  gin_anvil_sdma_host_inc_t submitHandle = nullptr;
  ScopedHook submit(g_ginAnvilSdmaHostIncSubmit, [&](gin_anvil_sdma_host_inc_t h, const gin_anvil_sdma_inc_t* incs,
                                                     size_t n, uint64_t*) {
    submitHandle = h;
    submitted.assign(incs, incs + n);
    return 0;
  });
  ScopedHook launch(g_hipLaunchKernel, [&](const void*, dim3, dim3, void**, size_t, hipStream_t) {
    ADD_FAILURE() << "a batch the SDMA queue took needs no kernel";
    return hipSuccess;
  });
  SetUpContext();
  uint64_t cell = 0;
  ASSERT_EQ(ProgressWithGpuSignal((uint64_t)(uintptr_t)&cell, 7), ncclSuccess);
  EXPECT_EQ(submit.calls, 1);
  EXPECT_EQ(submitHandle, handle_);
  ASSERT_EQ(submitted.size(), 1u);
  EXPECT_EQ(submitted[0].gpu_addr, &cell);
  EXPECT_EQ(submitted[0].value, 7u);
  EXPECT_EQ(peers_[1].readPos, 1u);
}

TEST_F(NetIbCastGinSdmaSignalMicrotest, Progress_SdmaSubmitFails_AppliesTheBatchWithOneKernelLaunch) {
  ScopedHook create(g_ginAnvilSdmaHostIncCreate, [&](int, gin_anvil_sdma_host_inc_t* h) {
    *h = handle_;
    return 0;
  });
  ScopedHook submit(g_ginAnvilSdmaHostIncSubmit,
                    [&](gin_anvil_sdma_host_inc_t, const gin_anvil_sdma_inc_t*, size_t, uint64_t*) { return -1; });
  std::vector<SigLaunch> launches;
  ScopedHook launch(g_hipLaunchKernel, [&](const void* fn, dim3 grid, dim3 block, void** args, size_t,
                                           hipStream_t st) {
    launches.push_back(
        {fn, grid.x, block.x, st, *static_cast<int*>(args[1]), *static_cast<IbCastSigBatchArgs*>(args[0])});
    return hipSuccess;
  });
  SetUpContext();
  uint64_t cell = 0;
  ASSERT_EQ(ProgressWithGpuSignal((uint64_t)(uintptr_t)&cell, 7), ncclSuccess);
  EXPECT_EQ(submit.calls, 1);
  ASSERT_EQ(launches.size(), 1u);
  ASSERT_EQ(launches[0].n, 1);
  EXPECT_EQ(launches[0].args.e[0].addr, (uint64_t)(uintptr_t)&cell);
  EXPECT_EQ(launches[0].args.e[0].add, 7u);
}

// A device whose context could not be created is not retried, and its batches go to the kernel without trying SDMA.
TEST_F(NetIbCastGinSdmaSignalMicrotest, Progress_SdmaContextCreateFailed_UsesTheKernelAndDoesNotRetryTheCreate) {
  ScopedHook create(g_ginAnvilSdmaHostIncCreate, [&](int, gin_anvil_sdma_host_inc_t*) { return -1; });
  ScopedHook submit(g_ginAnvilSdmaHostIncSubmit, [&](gin_anvil_sdma_host_inc_t, const gin_anvil_sdma_inc_t*, size_t,
                                                     uint64_t*) {
    ADD_FAILURE() << "there is no context to submit to";
    return 0;
  });
  int launches = 0;
  ScopedHook launch(g_hipLaunchKernel, [&](const void*, dim3, dim3, void**, size_t, hipStream_t) {
    launches++;
    return hipSuccess;
  });
  SetUpContext();
  SetUpContext();
  EXPECT_EQ(create.calls, 1);
  uint64_t cell = 0;
  ASSERT_EQ(ProgressWithGpuSignal((uint64_t)(uintptr_t)&cell, 7), ncclSuccess);
  EXPECT_EQ(launches, 1);
}

// Contexts are shared by every comm in the process: one create per device, destroyed once when the last comm is gone.
TEST_F(NetIbCastGinSdmaSignalMicrotest, RefAddAndRelease_CreateOncePerDeviceAndDestroyOnceWithTheLastRelease) {
  ScopedHook create(g_ginAnvilSdmaHostIncCreate, [&](int, gin_anvil_sdma_host_inc_t* h) {
    *h = handle_;
    return 0;
  });
  SetUpContext();
  SetUpContext();
  EXPECT_EQ(create.calls, 1);
  ReleaseContext();
  EXPECT_TRUE(destroyed_.empty()) << "a comm still uses the context";
  ReleaseContext();
  ASSERT_EQ(destroyed_.size(), 1u);
  EXPECT_EQ(destroyed_[0], handle_);
  // A later comm gets a fresh context.
  SetUpContext();
  EXPECT_EQ(create.calls, 2);
  ReleaseContext();
  EXPECT_EQ(destroyed_.size(), 2u);
}
#endif  // ENABLE_ROCSHMEM_GIN

// Once a request's one signaled work request completes on the send CQ, test() reports it done and releases it. Before
// that it reports not done and keeps the request, and it never reports done twice.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Test_PutSignalCompletesOnItsSendCqeAndIsReportedDoneOnce) {
  for (size_t size : {size_t(0), size_t(128)}) {
    SCOPED_TRACE(::testing::Message() << "size=" << size);
    void* request = nullptr;
    ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, size, 0, &dst_, 1, 8, &sig_, 5,
                                           NCCL_NET_SIGNAL_OP_ADD, size != 0, 0, &request),
              ncclSuccess);
    auto* req = static_cast<struct ncclIbRequest*>(request);
    ASSERT_EQ(req->events[0], 1);  // the unsignaled data write adds none; the IMM write is the one signaled WR
    const uint64_t wrId = req - send_->base.reqs;
    bool deliver = false;
    int polls = 0;
    // A pass polls the recv CQ and then the send CQ of the peer on the same fake CQ: the send completion is the second.
    ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
      if (!deliver || polls++ % 2 == 0) return 0;
      deliver = false;
      memset(wc, 0, sizeof(*wc));
      wc->status = IBV_WC_SUCCESS;
      wc->opcode = IBV_WC_RDMA_WRITE;
      wc->wr_id = wrId;
      return 1;
    });
    int done = -1;
    ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
    EXPECT_EQ(done, 0);
    EXPECT_EQ(req->events[0], 1);
    EXPECT_NE(req->type, NCCL_NET_IB_REQ_UNUSED);

    deliver = true;
    ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
    EXPECT_EQ(done, 1);
    EXPECT_EQ(req->events[0], 0);
    EXPECT_EQ(req->type, NCCL_NET_IB_REQ_UNUSED);  // released
    posted_.clear();
  }
}

// Which operation a slot holds is decided by slot->op alone. Whatever the NIC puts in imm_data, including a value that
// equals another operation's old tag, must not change it.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_TheImmValueIsNeverRead) {
  for (uint32_t imm : {0u, 1u, 2u, 3u, 0xFFFFFFFFu}) {
    SCOPED_TRACE(::testing::Message() << "imm=" << imm);
    uint64_t cell = 10;
    IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
    rx[0].op = IBCAST_GIN_OP_ATOMIC;
    rx[0].cellAddr = (uint64_t)(uintptr_t)&cell;
    rx[0].addend = 3;
    peers_[1].rxMailbox = rx;
    peers_[1].readPos = 0;
    peers_[1].lastPublished = 0;
    pollCalls_ = 0;
    ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
      if (pollCalls_++) return 0;
      memset(wc, 0, sizeof(*wc));
      wc->status = IBV_WC_SUCCESS;
      wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
      wc->imm_data = htobe32(imm);
      wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
      return 1;
    });
    ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
    EXPECT_EQ(cell, 13u);
    EXPECT_EQ(peers_[1].readPos, 1u);
  }
}

// A slot that was never written (op 0) or holds a garbage op is an error, not a silent no-op.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_UnknownOp_IsRejected) {
  for (uint32_t op : {0u, 4u, 0xFFFFFFFFu}) {
    SCOPED_TRACE(::testing::Message() << "op=" << op);
    IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
    rx[0].op = op;
    peers_[1].rxMailbox = rx;
    peers_[1].readPos = 0;
    pollCalls_ = 0;
    ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
      if (pollCalls_++) return 0;
      memset(wc, 0, sizeof(*wc));
      wc->status = IBV_WC_SUCCESS;
      wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
      wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
      wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
      return 1;
    });
    EXPECT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclInternalError);
    EXPECT_EQ(peers_[1].readPos, 0u);  // the slot was not consumed
  }
}

// A get request is served with plain data writes. The origin is told by a GET_DATA slot that follows them on the same
// QP, so the data is placed before the slot.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_GetSlot_PostsPlainDataWritesThenAGetDataSlot) {
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  rx[0].op = IBCAST_GIN_OP_GET;
  rx[0].srcAddr = 0x20;
  rx[0].dstAddr = 0xABC0;
  rx[0].size = 64;
  rx[0].dstRkey = 0x99;
  rx[0].srcLkey = 0x5a;
  peers_[1].rxMailbox = rx;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++) return 0;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  ASSERT_EQ(posted_.size(), 2u);
  // The payload: a plain write, no immediate, from the source and with the lkey the slot names.
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);
  EXPECT_EQ(Posted(0).wr.rdma.remote_addr, 0xABC0u);
  EXPECT_EQ(Posted(0).wr.rdma.rkey, 0x99u);
  EXPECT_EQ(postedSges_[0].addr, 0x20u);
  EXPECT_EQ(postedSges_[0].length, 64u);
  EXPECT_EQ(postedSges_[0].lkey, 0x5au);
  // Then the notification: a mailbox slot toward the origin with the GET_DATA op.
  EXPECT_EQ(Posted(1).opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
  EXPECT_EQ(be32toh(Posted(1).imm_data), IBCAST_GIN_IMM_DUMMY);
  EXPECT_EQ(Posted(1).wr.rdma.remote_addr, 0x9000u);
  EXPECT_EQ(Posted(1).wr.rdma.rkey, 0x81u);
  EXPECT_EQ(staging_[0].op, IBCAST_GIN_OP_GET_DATA);
  EXPECT_EQ(peers_[1].pendingGetData, 0u);
  EXPECT_EQ(peers_[1].writePos, 1u);
}

// The host RMA proxy shares this backend with the GIN proxy: rma_proxy.cc creates the context, and
// rma_proxy_progress.cc issues iput (no signal) or iputSignal and completes them with test. CreateContext binds the
// process-wide vtable, so in auto mode a failed probe makes the RMA proxy write-only too. These are the calls it makes
// on a write-only backend: a plain iput stays an ordinary signaled RDMA WRITE and completes through the write-only
// test, and a signal onto a GPU cell becomes a mailbox slot that the CPU applies.
TEST_F(NetIbCastGinWriteOnlyMicrotest, RmaProxyUsage_PlainIputAndSignalPut_WorkOnAWriteOnlyBackend) {
  EXPECT_EQ(IbCastRmaIbProxy.iput, IbCastRmaIbProxyIPutWriteOnly) << "plain puts keep their place behind queued work";
  EXPECT_EQ(IbCastRmaIbProxy.iputSignal, IbCastRmaIbProxyIPutSignalWriteOnly);
  EXPECT_EQ(IbCastRmaIbProxy.test, IbCastRmaIbProxyTestWriteOnly);
  ASSERT_NE(IbCastRmaIbProxy.rmaProgress, nullptr) << "rma_proxy_progress.cc drives it every pass";

  // The send CQ is the second poll of a pass; deliver the completion of 'wrId' there once asked to.
  uint64_t deliverWrId = UINT64_MAX;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++ != 1 || deliverWrId == UINT64_MAX) return 0;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RDMA_WRITE;
    wc->wr_id = deliverWrId;
    deliverWrId = UINT64_MAX;
    return 1;
  });
  auto complete = [&](void* request, uint64_t wrId) {
    int done = -1;
    pollCalls_ = 0;
    EXPECT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
    EXPECT_EQ(done, 0) << "not complete before its send completion";
    deliverWrId = wrId;
    pollCalls_ = 0;
    EXPECT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
    EXPECT_EQ(done, 1);
  };

  // iput without a signal, as ncclRmaProxyIssuePutSignal and ncclRmaProxyFlushNicGpuPath issue it.
  void* putRequest = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 0, &src_, 64, 0, &dst_, 1, 0, &putRequest), ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);
  EXPECT_EQ(Posted(0).send_flags, (unsigned)IBV_SEND_SIGNALED);
  complete(putRequest, Posted(0).wr_id);

  // iputSignal onto a GPU signal cell, with the arguments the RMA proxy passes (strong signal, no option flags).
  sig_.type = NCCL_PTR_CUDA;
  posted_.clear();
  void* signalRequest = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 64, 0, &dst_, 1, 8, &sig_, 3, NCCL_NET_SIGNAL_OP_ADD,
                                         true, 0, &signalRequest),
            ncclSuccess);
  ASSERT_EQ(posted_.size(), 2u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);
  EXPECT_EQ(Posted(1).opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
  EXPECT_EQ(staging_[0].op, IBCAST_GIN_OP_ATOMIC);
  EXPECT_EQ(staging_[0].isCuda, 1u) << "the target applies it with the CPU, onto the GPU cell";
  EXPECT_EQ(staging_[0].addend, 3u);
  complete(signalRequest, Posted(1).wr_id);
}

// Backpressure. With no room for the slot, iputSignal and iget still take the operation and return a request, but post
// nothing, not even the data write that would precede the slot. They do not wait or run progress themselves: a later
// progress pass posts the queued operation once the credit arrives. Until then test() reports it not done.
TEST_F(NetIbCastGinWriteOnlyMicrotest, IPutSignal_WithAFullRing_IsQueuedAndPostedByProgressWhenCreditArrives) {
  peers_[1].writePos = IBCAST_GIN_MAILBOX_DEPTH;
  peers_[1].remoteReadPos = 0;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc*) {
    pollCalls_++;
    return 0;
  });
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 128, 0, &dst_, 1, 8, &sig_, 5, NCCL_NET_SIGNAL_OP_ADD,
                                         true, 0, &request),
            ncclSuccess);
  ASSERT_NE(request, nullptr);
  auto* req = static_cast<struct ncclIbRequest*>(request);
  EXPECT_TRUE(posted_.empty());  // neither the payload write nor the slot
  EXPECT_EQ(peers_[1].writePos, (uint64_t)IBCAST_GIN_MAILBOX_DEPTH);
  EXPECT_EQ(peers_[1].queueCount, 1u);
  EXPECT_EQ(pollCalls_, 0);  // it did not poll for credit itself
  EXPECT_EQ(req->events[0], 1);
  int done = -1;
  ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
  EXPECT_EQ(done, 0);
  EXPECT_TRUE(posted_.empty()) << "still no credit";

  // One slot of credit arrives: the next pass posts the payload and the slot.
  peers_[1].remoteReadPos = 1;
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  ASSERT_EQ(posted_.size(), 2u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);
  EXPECT_EQ(Posted(0).send_flags, 0u);
  EXPECT_EQ(Posted(1).opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
  EXPECT_EQ(Posted(1).wr_id, (uint64_t)(req - send_->base.reqs));
  EXPECT_EQ(staging_[0].op, IBCAST_GIN_OP_ATOMIC);
  EXPECT_EQ(staging_[0].addend, 5u);
  EXPECT_EQ(peers_[1].writePos, (uint64_t)IBCAST_GIN_MAILBOX_DEPTH + 1);
  EXPECT_EQ(peers_[1].queueCount, 0u);
  EXPECT_EQ(req->events[0], 1) << "posting does not count the event again";
}

// A queued get enters getFifo, and counts as outstanding, only when its GET slot is posted.
TEST_F(NetIbCastGinWriteOnlyMicrotest, IGet_WithAFullRing_IsQueuedAndEntersGetFifoWhenPosted) {
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc*) { return 0; });
  peers_[1].writePos = IBCAST_GIN_MAILBOX_DEPTH;
  peers_[1].remoteReadPos = 0;
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iget(proxyCtx_, 0, 4, &dst_, 32, 12, &src_, 1, 0, &request), ncclSuccess);
  ASSERT_NE(request, nullptr);
  EXPECT_TRUE(posted_.empty());
  EXPECT_EQ(peers_[1].outstandingGetData, 0u);
  EXPECT_EQ(peers_[1].getFifoCount, 0);
  EXPECT_EQ(peers_[1].queueCount, 1u);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(request)->events[0], 1);

  peers_[1].remoteReadPos = 1;
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(staging_[0].op, IBCAST_GIN_OP_GET);
  EXPECT_EQ(staging_[0].size, 32u);
  EXPECT_EQ(peers_[1].outstandingGetData, 1u);
  ASSERT_EQ(peers_[1].getFifoCount, 1);
  EXPECT_EQ(peers_[1].getFifo[peers_[1].getFifoHead], request);
}

// getFifo holds IBCAST_GIN_MAILBOX_DEPTH gets: a get past that waits for a GET_DATA, even with ring space.
TEST_F(NetIbCastGinWriteOnlyMicrotest, IGet_WithDepthGetsOutstanding_IsQueuedEvenWithRingSpace) {
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc*) { return 0; });
  peers_[1].outstandingGetData = IBCAST_GIN_MAILBOX_DEPTH;
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iget(proxyCtx_, 0, 4, &dst_, 32, 12, &src_, 1, 0, &request), ncclSuccess);
  EXPECT_TRUE(posted_.empty());
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  EXPECT_TRUE(posted_.empty());
  peers_[1].outstandingGetData = IBCAST_GIN_MAILBOX_DEPTH - 1;
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  EXPECT_EQ(posted_.size(), 1u);
  EXPECT_EQ(peers_[1].outstandingGetData, (uint64_t)IBCAST_GIN_MAILBOX_DEPTH);
}

// GET_DATA slots held back for ring space go first: while one is waiting, new operations are queued even though the
// ring has room, and the next progress pass sends the GET_DATA slot and then the queue, in order.
TEST_F(NetIbCastGinWriteOnlyMicrotest, HeldBackGetData_GoesBeforeNewOperations) {
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc*) { return 0; });
  peers_[1].pendingGetData = 1;
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 0, 0, &dst_, 1, 8, &sig_, 1, NCCL_NET_SIGNAL_OP_INC,
                                         true, 0, &request),
            ncclSuccess);
  ASSERT_EQ(IbCastRmaIbProxy.iget(proxyCtx_, 0, 4, &dst_, 32, 12, &src_, 1, 0, &request), ncclSuccess);
  EXPECT_TRUE(posted_.empty());
  EXPECT_EQ(peers_[1].queueCount, 2u);

  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  ASSERT_EQ(posted_.size(), 3u);
  EXPECT_EQ(staging_[0].op, IBCAST_GIN_OP_GET_DATA);
  EXPECT_EQ(staging_[1].op, IBCAST_GIN_OP_ATOMIC);
  EXPECT_EQ(staging_[2].op, IBCAST_GIN_OP_GET);
  EXPECT_EQ(peers_[1].pendingGetData, 0u);
  EXPECT_EQ(peers_[1].queueCount, 0u);
}

// A plain put needs no slot, but it waits behind work already queued for the same peer, so the peer sees the
// operations in issue order. Once the queue is empty a put goes out at once again.
TEST_F(NetIbCastGinWriteOnlyMicrotest, IPut_BehindAQueuedSignal_WaitsAndKeepsIssueOrder) {
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc*) { return 0; });
  peers_[1].writePos = IBCAST_GIN_MAILBOX_DEPTH;
  peers_[1].remoteReadPos = 0;
  void* signalRequest = nullptr;
  void* putRequest = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 128, 0, &dst_, 1, 8, &sig_, 5, NCCL_NET_SIGNAL_OP_ADD,
                                         true, 0, &signalRequest),
            ncclSuccess);
  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, 64, 16, &dst_, 1, 0, &putRequest), ncclSuccess);
  ASSERT_NE(putRequest, nullptr);
  EXPECT_TRUE(posted_.empty()) << "the put must not overtake the queued signal";
  EXPECT_EQ(peers_[1].queueCount, 2u);
  EXPECT_EQ(static_cast<struct ncclIbRequest*>(putRequest)->events[0], 1);

  peers_[1].remoteReadPos = 1;
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  ASSERT_EQ(posted_.size(), 3u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);  // the signal's payload
  EXPECT_EQ(Posted(1).opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
  EXPECT_EQ(Posted(1).wr_id, (uint64_t)(static_cast<struct ncclIbRequest*>(signalRequest) - send_->base.reqs));
  EXPECT_EQ(Posted(2).opcode, IBV_WR_RDMA_WRITE);  // the put, signaled and completed by its own CQE
  EXPECT_EQ(Posted(2).send_flags, (unsigned)IBV_SEND_SIGNALED);
  EXPECT_EQ(Posted(2).wr_id, (uint64_t)(static_cast<struct ncclIbRequest*>(putRequest) - send_->base.reqs));
  EXPECT_EQ(postedSges_[2].length, 64u);
  EXPECT_EQ(peers_[1].queueCount, 0u);

  ASSERT_EQ(IbCastRmaIbProxy.iput(proxyCtx_, 0, 8, &src_, 64, 16, &dst_, 1, 0, &putRequest), ncclSuccess);
  EXPECT_EQ(posted_.size(), 4u) << "nothing queued, so the put is posted at once";
}

// The queue grows past its first allocation while its head has wrapped, and still posts in issue order.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Queue_GrowsWhileWrapped_AndPostsInIssueOrder) {
  constexpr int kFirst = IBCAST_GIN_MAILBOX_DEPTH;  // fills the first allocation
  constexpr int kDrained = 10;
  constexpr int kSecond = 20;  // wraps into the drained entries, then grows
  static_assert(kFirst + kSecond < NET_IB_MAX_REQUESTS, "requests are not recycled in this test");
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc*) { return 0; });
  peers_[1].writePos = IBCAST_GIN_MAILBOX_DEPTH;
  peers_[1].remoteReadPos = 0;
  std::vector<uint64_t> issued;
  auto issue = [&](int n) {
    for (int i = 0; i < n; i++) {
      void* request = nullptr;
      ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 0, 0, &dst_, 1, 8, &sig_, 1,
                                             NCCL_NET_SIGNAL_OP_INC, true, 0, &request),
                ncclSuccess);
      issued.push_back(static_cast<struct ncclIbRequest*>(request) - send_->base.reqs);
    }
  };
  ASSERT_NO_FATAL_FAILURE(issue(kFirst));
  EXPECT_EQ(peers_[1].queueCap, (uint32_t)kFirst);
  peers_[1].remoteReadPos = kDrained;
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  EXPECT_EQ(peers_[1].queueHead, (uint32_t)kDrained);
  ASSERT_NO_FATAL_FAILURE(issue(kSecond));
  EXPECT_GT(peers_[1].queueCap, (uint32_t)kFirst);
  EXPECT_EQ(peers_[1].queueCount, (uint32_t)(kFirst + kSecond - kDrained));
  while (peers_[1].queueCount > 0) {
    peers_[1].remoteReadPos = peers_[1].writePos;
    ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  }
  ASSERT_EQ(posted_.size(), issued.size());
  for (size_t i = 0; i < posted_.size(); i++) EXPECT_EQ(Posted(i).wr_id, issued[i]) << i;
}

// A queued operation is posted by the progress loop, so a failure to post it is returned from there, and from test().
TEST_F(NetIbCastGinWriteOnlyMicrotest, Queue_AFailedDeferredPost_IsReturnedByProgressAndTest) {
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc*) { return 0; });
  peers_[1].writePos = IBCAST_GIN_MAILBOX_DEPTH;
  peers_[1].remoteReadPos = 0;
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 0, 0, &dst_, 1, 8, &sig_, 1, NCCL_NET_SIGNAL_OP_INC,
                                         true, 0, &request),
            ncclSuccess);
  ScopedHook post(g_fakePostSend, [](struct ibv_qp*, struct ibv_send_wr*, struct ibv_send_wr**) { return EIO; });
  peers_[1].remoteReadPos = 1;
  EXPECT_NE(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  int done = -1;
  EXPECT_NE(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
  EXPECT_NE(done, 1);
}

// The GET_DATA slot needs ring space toward the origin. The handler must not wait for it (it runs inside the progress
// loop that frees the space): the data goes out at once and the slot is sent by a later pass when the credit arrives.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_GetSlot_WithAFullRing_DefersTheGetDataSlotUntilCredit) {
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  rx[0].op = IBCAST_GIN_OP_GET;
  rx[0].srcAddr = 0x20;
  rx[0].dstAddr = 0xABC0;
  rx[0].size = 64;
  rx[0].dstRkey = 0x99;
  peers_[1].rxMailbox = rx;
  peers_[1].writePos = IBCAST_GIN_MAILBOX_DEPTH;  // outbound ring full: nothing is acknowledged yet
  peers_[1].remoteReadPos = 0;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++) return 0;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);  // returns: it did not wait for space
  ASSERT_EQ(posted_.size(), 1u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);  // the data
  EXPECT_EQ(peers_[1].pendingGetData, 1u);
  EXPECT_EQ(peers_[1].writePos, (uint64_t)IBCAST_GIN_MAILBOX_DEPTH);

  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);  // still no credit: still held back
  EXPECT_EQ(posted_.size(), 1u);
  EXPECT_EQ(peers_[1].pendingGetData, 1u);

  peers_[1].remoteReadPos = 1;  // the origin acknowledged one slot
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  ASSERT_EQ(posted_.size(), 2u);
  EXPECT_EQ(Posted(1).opcode, IBV_WR_RDMA_WRITE_WITH_IMM);
  EXPECT_EQ(staging_[0].op, IBCAST_GIN_OP_GET_DATA);  // position DEPTH wraps to slot 0
  EXPECT_EQ(peers_[1].pendingGetData, 0u);
  EXPECT_EQ(peers_[1].writePos, (uint64_t)IBCAST_GIN_MAILBOX_DEPTH + 1);
}

TEST_F(NetIbCastGinWriteOnlyMicrotest, Test_GetCompletesOnGetDataSlotNotTheRequestSend) {
  void* request = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iget(proxyCtx_, 0, 4, &dst_, 32, 12, &src_, 1, 0, &request), ncclSuccess);
  auto* req = static_cast<struct ncclIbRequest*>(request);
  posted_.clear();
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  rx[0].op = IBCAST_GIN_OP_GET_DATA;
  peers_[1].rxMailbox = rx;
  int done = -1;
  int emitGetData = 0;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (!emitGetData || pollCalls_++) return 0;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
  EXPECT_EQ(done, 0);
  EXPECT_EQ(req->events[0], 1);
  emitGetData = 1;
  pollCalls_ = 0;
  ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, request, &done), ncclSuccess);
  EXPECT_EQ(done, 1);
  EXPECT_EQ(req->type, NCCL_NET_IB_REQ_UNUSED);
}

// The target looks nothing up: whatever source range and lkey the slot names is what it posts, even with no window
// registered on this comm. The NIC is what checks the range against the lkey's MR.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_GetSlot_PostsFromTheSlotsLkeyWithoutAWindowLookup) {
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  rx[0].op = IBCAST_GIN_OP_GET;
  rx[0].srcAddr = 0xdead0000;  // in no registered window
  rx[0].dstAddr = 0xABC0;
  rx[0].size = 128;
  rx[0].dstRkey = 0x99;
  rx[0].srcLkey = 0x6b;
  peers_[1].rxMailbox = rx;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++) return 0;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  ASSERT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  ASSERT_EQ(posted_.size(), 2u);
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);
  EXPECT_EQ(postedSges_[0].addr, 0xdead0000u);
  EXPECT_EQ(postedSges_[0].length, 128u);
  EXPECT_EQ(postedSges_[0].lkey, 0x6bu);
  EXPECT_EQ(peers_[1].readPos, 1u);
}

// A range outside the window (or a window deregistered while the get was in flight) fails the payload write with a
// protection error on the target's send CQ. Progress reports it instead of carrying on.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_GetPayloadRejectedByTheNic_IsARemoteError) {
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++ != 1) return 0;  // the send CQ, polled second
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_LOC_PROT_ERR;
    wc->opcode = IBV_WC_RDMA_WRITE;
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  ncclResult_t res = ncclSuccess;
  std::string log = CaptureLog([&] { res = IbCastRmaIbProxy.rmaProgress(proxyCtx_); });
  EXPECT_EQ(res, ncclRemoteError);
  EXPECT_TRUE(LogHas(log, "write-only send CQE")) << log;
}

// Two gets in flight to one peer. Each GET_DATA slot that arrives completes the oldest get still outstanding, so the
// completions follow the order the gets were issued in.
TEST_F(NetIbCastGinWriteOnlyMicrotest, Progress_TwoGetsInFlight_EachGetDataSlotCompletesTheOldestFirst) {
  void *r1 = nullptr, *r2 = nullptr;
  ASSERT_EQ(IbCastRmaIbProxy.iget(proxyCtx_, 0, 4, &dst_, 32, 12, &src_, 1, 0, &r1), ncclSuccess);
  ASSERT_EQ(IbCastRmaIbProxy.iget(proxyCtx_, 0, 8, &dst_, 32, 16, &src_, 1, 0, &r2), ncclSuccess);
  auto* req1 = static_cast<struct ncclIbRequest*>(r1);
  auto* req2 = static_cast<struct ncclIbRequest*>(r2);
  ASSERT_NE(req1, req2);
  ASSERT_EQ(peers_[1].getFifoCount, 2);
  IbCastGinMailboxSlot rx[IBCAST_GIN_MAILBOX_DEPTH] {};
  rx[0].op = rx[1].op = IBCAST_GIN_OP_GET_DATA;
  peers_[1].rxMailbox = rx;
  int inbox = 0;
  ScopedHook poll(g_fakePollCq, [&](struct ibv_cq*, int, struct ibv_wc* wc) {
    if (pollCalls_++ || inbox == 0) return 0;
    inbox--;
    memset(wc, 0, sizeof(*wc));
    wc->status = IBV_WC_SUCCESS;
    wc->opcode = IBV_WC_RECV_RDMA_WITH_IMM;
    wc->imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
    wc->wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
    return 1;
  });
  auto pass = [&] {
    pollCalls_ = 0;
    EXPECT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess);
  };
  inbox = 1;
  pass();
  EXPECT_EQ(req1->events[0], 0);  // the first get, not the latest
  EXPECT_EQ(req2->events[0], 1);
  EXPECT_EQ(peers_[1].getFifoCount, 1);
  inbox = 1;
  pass();
  EXPECT_EQ(req2->events[0], 0);
  EXPECT_EQ(peers_[1].getFifoCount, 0);
  EXPECT_EQ(peers_[1].outstandingGetData, 0u);
  int done = -1;
  ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, r1, &done), ncclSuccess);
  EXPECT_EQ(done, 1);
  ASSERT_EQ(IbCastRmaIbProxy.test(&cComm_, r2, &done), ncclSuccess);
  EXPECT_EQ(done, 1);
}

// Credit return. peers_[1] is both ends of the ring to peer 1 here: the outbound ring (writePos, remoteReadPos) and the
// inbound ring (rxMailbox, readPos, lastPublished). The poll hook is a model of the receive CQ: it hands out
// inbox_ ATOMIC IMMs, at most 4 per poll as the real poll asks for. One progress pass polls the recv CQ and then the
// send CQ of peer 1 on the same fake CQ, so only the even-numbered polls see IMMs.
class NetIbCastGinCreditMicrotest : public NetIbCastGinWriteOnlyMicrotest {
 protected:
  static constexpr uint64_t kReadPosAddr = 0xA000;
  static constexpr uint32_t kReadPosRkey = 0x82;
  static constexpr uint64_t kBatch = IBCAST_GIN_READPOS_BATCH;
  static constexpr uint64_t kDepth = IBCAST_GIN_MAILBOX_DEPTH;
  // A spin that sees this many recv polls in a row with nothing to consume is a deadlock.
  static constexpr int kStallPolls = 100000;

  void SetUp() override {
    NetIbCastGinWriteOnlyMicrotest::SetUp();
    for (auto& s : rx_) {
      s.op = IBCAST_GIN_OP_ATOMIC;
      s.cellAddr = (uint64_t)(uintptr_t)&cell_;
      s.addend = 1;
    }
    peers_[1].rxMailbox = rx_;
    readPosMr_.lkey = 0x91;
    peers_[1].readPosMr = &readPosMr_;
    peers_[1].peerReadPosAddr = kReadPosAddr;
    peers_[1].peerReadPosRkey = kReadPosRkey;
  }
  void Pass() { EXPECT_EQ(IbCastRmaIbProxy.rmaProgress(proxyCtx_), ncclSuccess); }
  // Run progress until every IMM handed to the model has been consumed.
  void Drain() {
    for (int guard = 0; inbox_ > 0 && guard < 1000; guard++) Pass();
    EXPECT_EQ(inbox_, 0);
  }

  // Drive one producer through 'bursts' (signals per burst) against a consumer that is skewed relative to it: it
  // handles at most 'perPoll' IMMs per recv poll, and it runs only while the producer waits on a full ring and for
  // 'idlePasses' progress passes after each burst. A burst that ends mid-batch leaves an unpublished tail that the
  // next burst starts from. Every run starts from a fresh ring. The model NIC lands each mailbox write in the ring
  // and each credit write in remoteReadPos at once, so remoteReadPos is exactly the last published head.
  void RunSkew(const std::vector<int>& bursts, int perPoll, int idlePasses) {
    peers_[1].writePos = peers_[1].readPos = peers_[1].remoteReadPos = peers_[1].lastPublished = 0;
    memset(send_->base.reqs, 0, sizeof(send_->base.reqs));
    cell_ = 0;
    inbox_ = 0;
    perPoll_ = perPoll;
    recvPolls_ = 0;
    idlePolls_ = 0;
    pollParity_ = 0;
    stalled_ = false;
    int total = 0;
    for (int b : bursts) total += b;
    ASSERT_LT(total, NET_IB_MAX_REQUESTS) << "requests are not recycled in this test";

    int credits = 0;
    uint64_t maxLag = 0;
    ScopedHook post(g_fakePostSend, [&](struct ibv_qp*, struct ibv_send_wr* wr, struct ibv_send_wr**) {
      for (; wr; wr = wr->next) {
        const uint64_t addr = wr->wr.rdma.remote_addr;
        if (wr->opcode == IBV_WR_RDMA_WRITE_WITH_IMM) {
          EXPECT_EQ(be32toh(wr->imm_data), IBCAST_GIN_IMM_DUMMY);
          // Free by the producer's own view and by the consumer's true head, and the producer's view of the head is
          // never more than one batch behind the true head.
          EXPECT_LT(peers_[1].writePos - peers_[1].remoteReadPos, kDepth);
          EXPECT_LT(peers_[1].writePos - peers_[1].readPos, kDepth);
          const uint64_t lag = peers_[1].readPos - peers_[1].remoteReadPos;
          EXPECT_LT(lag, kBatch);
          if (lag > maxLag) maxLag = lag;
          const uint64_t slot = (addr - peers_[1].peerMailboxAddr) / sizeof(IbCastGinMailboxSlot);
          EXPECT_EQ(slot, peers_[1].writePos % kDepth);
          rx_[slot] = *reinterpret_cast<const IbCastGinMailboxSlot*>((uintptr_t)wr->sg_list->addr);
          rx_[slot].cellAddr = (uint64_t)(uintptr_t)&cell_;
          rx_[slot].isCuda = 0;
          inbox_++;
        } else if (wr->opcode == IBV_WR_RDMA_WRITE && addr == kReadPosAddr) {
          peers_[1].remoteReadPos = *reinterpret_cast<const uint64_t*>((uintptr_t)wr->sg_list->addr);
          credits++;
        } else {
          ADD_FAILURE() << "unexpected work request, opcode " << wr->opcode;
        }
      }
      return 0;
    });

    int op = 0;
    for (int burst : bursts) {
      for (int i = 0; i < burst; i++, op++) {
        void* request = nullptr;
        // A full ring queues the operation; like the GIN proxy, the producer then runs a progress pass per op,
        // which receives the credit and posts the queue.
        ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 0, 0, &dst_, 1, 8, &sig_, 1,
                                               NCCL_NET_SIGNAL_OP_INC, true, 0, &request),
                  ncclSuccess)
            << "op " << op;
        while (peers_[1].queueCount > 0) Pass();
      }
      for (int p = 0; p < idlePasses; p++) Pass();
    }
    Drain();

    EXPECT_FALSE(stalled_);
    EXPECT_EQ(cell_, (uint64_t)total);  // each signal applied exactly once
    EXPECT_EQ(peers_[1].writePos, (uint64_t)total);
    EXPECT_EQ(peers_[1].readPos, (uint64_t)total);
    EXPECT_EQ(credits, total / (int)kBatch);
    EXPECT_EQ(peers_[1].lastPublished, (uint64_t)(total / (int)kBatch) * kBatch);
    EXPECT_LE(maxLag, kBatch - 1);
    maxLag_ = maxLag;
  }

  IbCastGinMailboxSlot rx_[IBCAST_GIN_MAILBOX_DEPTH] {};
  struct ibv_mr readPosMr_ {};
  uint64_t cell_ = 0;
  int inbox_ = 0;
  int perPoll_ = 4;  // consumer rate: IMMs handed out per recv poll
  uint64_t maxLag_ = 0;  // largest true-head minus published-head seen at a mailbox post by the last RunSkew
  unsigned pollParity_ = 0;
  int recvPolls_ = 0;
  int idlePolls_ = 0;
  bool stalled_ = false;
  HookOf<decltype(g_fakePollCq)> creditPoll_{
      g_fakePollCq, [this](struct ibv_cq*, int n, struct ibv_wc* wc) {
        if (pollParity_++ % 2 != 0) return 0;
        recvPolls_++;
        int i = 0;
        const int cap = n < perPoll_ ? n : perPoll_;
        for (; i < cap && inbox_ > 0; i++, inbox_--) {
          memset(&wc[i], 0, sizeof(wc[i]));
          wc[i].status = IBV_WC_SUCCESS;
          wc[i].opcode = IBV_WC_RECV_RDMA_WITH_IMM;
          wc[i].imm_data = htobe32(IBCAST_GIN_IMM_DUMMY);
          wc[i].wr_id = NCCL_IB_RECV_WR_ID_DUMMY;
        }
        idlePolls_ = i ? 0 : idlePolls_ + 1;
        if (idlePolls_ > kStallPolls) {
          // Break the spin so the test ends, and fail it. Every stall is released, only the first is reported.
          if (!stalled_) ADD_FAILURE() << "producer is waiting for credit and the consumer has nothing left to consume";
          stalled_ = true;
          idlePolls_ = 0;
          peers_[1].remoteReadPos = peers_[1].writePos;
        }
        return i;
      }};
};

// The head goes back to the producer once per DEPTH/4 consumed slots. A progress pass alone never flushes a partial
// batch: the only waiter is a producer that sees a full ring, and by then a whole batch is pending.
TEST_F(NetIbCastGinCreditMicrotest, Progress_PublishesTheHeadEveryQuarterRingNotEveryPass) {
  inbox_ = (int)(kBatch - 1);
  Drain();
  for (int i = 0; i < 5; i++) Pass();  // idle passes with a sub-batch backlog
  EXPECT_EQ(peers_[1].readPos, kBatch - 1);
  EXPECT_EQ(peers_[1].lastPublished, 0u);
  EXPECT_TRUE(posted_.empty());

  inbox_ = 1;  // the slot that completes the batch
  Drain();
  ASSERT_EQ(posted_.size(), 1u);
  const struct ibv_send_wr credit = Posted(0);
  EXPECT_EQ(credit.opcode, IBV_WR_RDMA_WRITE);  // plain write: no IMM, so no receive entry is consumed
  EXPECT_EQ(credit.send_flags, (unsigned)IBV_SEND_SIGNALED);
  EXPECT_EQ(credit.wr_id, (uint64_t)NCCL_IB_RECV_WR_ID_DUMMY);
  EXPECT_EQ(credit.wr.rdma.remote_addr, kReadPosAddr);
  EXPECT_EQ(credit.wr.rdma.rkey, kReadPosRkey);
  EXPECT_EQ(postedSges_[0].addr, (uint64_t)(uintptr_t)&peers_[1].readPos);
  EXPECT_EQ(postedSges_[0].length, sizeof(uint64_t));
  EXPECT_EQ(postedSges_[0].lkey, readPosMr_.lkey);
  EXPECT_EQ(peers_[1].readPos, kBatch);
  EXPECT_EQ(peers_[1].lastPublished, kBatch);
  EXPECT_EQ(cell_, kBatch);  // every consumed slot was applied

  inbox_ = (int)kBatch;  // one more batch is one more credit write
  Drain();
  EXPECT_EQ(posted_.size(), 2u);
  EXPECT_EQ(peers_[1].lastPublished, 2 * kBatch);
}

// A producer that outruns the consumer stalls on the full ring, resumes when the head is published, never overruns a
// slot the consumer has not read, and does not deadlock, across several wraps of the ring. The model NIC lands each
// mailbox write in the ring and each credit write in remoteReadPos. The consumer runs only while the producer waits.
TEST_F(NetIbCastGinCreditMicrotest, Ring_ProducerOutrunningTheConsumerStallsAndResumesWithoutOverrun) {
  constexpr int kOps = 6 * (int)kDepth + 5;
  static_assert(kOps < NET_IB_MAX_REQUESTS, "requests are not recycled in this test");
  int credits = 0;
  ScopedHook post(g_fakePostSend, [&](struct ibv_qp*, struct ibv_send_wr* wr, struct ibv_send_wr**) {
    for (; wr; wr = wr->next) {
      const uint64_t addr = wr->wr.rdma.remote_addr;
      if (wr->opcode == IBV_WR_RDMA_WRITE_WITH_IMM) {
        EXPECT_EQ(be32toh(wr->imm_data), IBCAST_GIN_IMM_DUMMY);
        // The producer posts only into a slot that is free by its own view and by the consumer's true head.
        EXPECT_LT(peers_[1].writePos - peers_[1].remoteReadPos, kDepth);
        EXPECT_LT(peers_[1].writePos - peers_[1].readPos, kDepth);
        const uint64_t slot = (addr - peers_[1].peerMailboxAddr) / sizeof(IbCastGinMailboxSlot);
        EXPECT_EQ(slot, peers_[1].writePos % kDepth);
        rx_[slot] = *reinterpret_cast<const IbCastGinMailboxSlot*>((uintptr_t)wr->sg_list->addr);
        rx_[slot].cellAddr = (uint64_t)(uintptr_t)&cell_;
        rx_[slot].isCuda = 0;
        inbox_++;
      } else if (wr->opcode == IBV_WR_RDMA_WRITE && addr == kReadPosAddr) {
        peers_[1].remoteReadPos = *reinterpret_cast<const uint64_t*>((uintptr_t)wr->sg_list->addr);
        credits++;
      } else {
        ADD_FAILURE() << "unexpected work request, opcode " << wr->opcode;
      }
    }
    return 0;
  });

  for (int i = 0; i < kOps; i++) {
    void* request = nullptr;
    // The producer outruns the consumer, so a full ring queues the operation. The producer then runs progress
    // passes, which receive the credit and post the queue.
    ASSERT_EQ(IbCastRmaIbProxy.iputSignal(proxyCtx_, 0, 0, &src_, 0, 0, &dst_, 1, 8, &sig_, 1, NCCL_NET_SIGNAL_OP_INC,
                                           true, 0, &request),
              ncclSuccess)
        << i;
    while (peers_[1].queueCount > 0) Pass();
    if (i < (int)kDepth) EXPECT_EQ(recvPolls_, 0) << "the producer must not wait while the ring has room";
  }
  EXPECT_GT(recvPolls_, 0) << "the producer must have waited on the ring and run progress while it did";
  Drain();

  EXPECT_FALSE(stalled_);
  EXPECT_EQ(cell_, (uint64_t)kOps);  // each signal applied exactly once
  EXPECT_EQ(peers_[1].writePos, (uint64_t)kOps);
  EXPECT_EQ(peers_[1].readPos, (uint64_t)kOps);
  EXPECT_EQ(credits, kOps / (int)kBatch);
  EXPECT_EQ(peers_[1].lastPublished, (uint64_t)(kOps / (int)kBatch) * kBatch);
}

// Skew: a consumer that hands out one IMM per poll is the slowest the real poll can go. The producer is blocked on a
// full ring most of the time and each credit write must still arrive, one per batch, to let it move on.
TEST_F(NetIbCastGinCreditMicrotest, Skew_SlowConsumerOneImmPerPoll_NeverStalls) {
  ASSERT_NO_FATAL_FAILURE(RunSkew({6 * (int)kDepth + 5}, /*perPoll=*/1, /*idlePasses=*/0));
  EXPECT_GT(recvPolls_, 0);
}

// Skew: bursts that end mid-batch leave up to DEPTH/4 - 1 consumed slots unpublished, and the next burst starts from
// that lagged state. The first burst stops one slot short of a batch, so the producer's view is at its worst (a
// full batch minus one behind the true head) when the ring fills up again. It must wait for the last slot of the
// batch and then go on.
TEST_F(NetIbCastGinCreditMicrotest, Skew_BurstsEndingMidBatch_StartTheNextBurstFromAnUnpublishedTail) {
  const int b = (int)kBatch;
  const int d = (int)kDepth;
  // One IMM per pass and b - 1 idle passes: after the first burst the consumer has taken exactly b - 1 slots.
  ASSERT_NO_FATAL_FAILURE(RunSkew({b - 1, d, 1, d + b - 1, 2 * d + 3, b + 1}, /*perPoll=*/1, /*idlePasses=*/b - 1));
  EXPECT_EQ(maxLag_, kBatch - 1) << "the worst-case lag was never exercised";
}

// Skew: the consumer is paused between bursts (no progress at all) so a whole burst of up to DEPTH is in flight when
// the next one starts, then catches up only when the producer waits.
TEST_F(NetIbCastGinCreditMicrotest, Skew_ConsumerPausedBetweenBursts_ProducerFillsTheRingThenResumes) {
  const int d = (int)kDepth;
  ASSERT_NO_FATAL_FAILURE(RunSkew({d, d, d, d - 1, d + 1}, /*perPoll=*/4, /*idlePasses=*/0));
  EXPECT_GT(recvPolls_, 0);
}

// Skew sweep: every residue of the batch at the end of a burst, at every consumer rate. The producer's first burst
// leaves 'r' consumed-but-unpublished slots (or none), the second burst starts from there.
TEST_F(NetIbCastGinCreditMicrotest, Skew_Sweep_EveryTailResidueAtEveryConsumerRate) {
  const int d = (int)kDepth;
  const int b = (int)kBatch;
  for (int perPoll : {1, 2, 3, 4}) {
    for (int r = 0; r <= b; r++) {
      for (int idle : {0, 2}) {
        SCOPED_TRACE(::testing::Message() << "perPoll=" << perPoll << " r=" << r << " idlePasses=" << idle);
        ASSERT_NO_FATAL_FAILURE(RunSkew({r, d + r, d - r + 1, r}, perPoll, idle));
        if (::testing::Test::HasFailure()) return;  // one failing combination is enough to read
      }
    }
  }
}

// GET_DATA slots travel in the ring like signals and get requests, so they are consumed in order and acknowledged by the
// same credit return.
TEST_F(NetIbCastGinCreditMicrotest, GetDataSlots_AreConsumedAndAcknowledgedLikeAnyOtherSlot) {
  std::vector<struct ncclIbRequest> reqs(kBatch);
  for (uint64_t i = 0; i < kBatch; i++) {
    rx_[i].op = IBCAST_GIN_OP_GET_DATA;
    reqs[i].events[0] = 1;
    peers_[1].getFifo[i] = &reqs[i];
  }
  peers_[1].getFifoCount = (int)kBatch;
  peers_[1].outstandingGetData = (uint32_t)kBatch;
  inbox_ = (int)kBatch;
  Drain();
  for (uint64_t i = 0; i < kBatch; i++) EXPECT_EQ(reqs[i].events[0], 0) << i;
  EXPECT_EQ(peers_[1].getFifoCount, 0);
  EXPECT_EQ(peers_[1].outstandingGetData, 0u);
  EXPECT_EQ(peers_[1].readPos, kBatch);
  EXPECT_EQ(peers_[1].lastPublished, kBatch);
  ASSERT_EQ(posted_.size(), 1u);  // the one credit write
  EXPECT_EQ(Posted(0).opcode, IBV_WR_RDMA_WRITE);
  EXPECT_EQ(Posted(0).wr.rdma.remote_addr, kReadPosAddr);
}

TEST_F(NetIbCastGinContextMicrotest, CreateContext_MixedWriteOnlyPrefs_AreRejected) {
  cComm_.allGather = [](struct CastIbGinCollComm* cComm, void* src, void* recv, size_t len) {
    EXPECT_EQ(len, (size_t)NCCL_NET_HANDLE_MAXSIZE);
    for (int r = 0; r < cComm->nranks; r++) {
      memcpy(static_cast<char*>(recv) + r * len, src, len);
      auto* h = (struct ncclIbHandle*)(static_cast<char*>(recv) + r * len);
      h->magic = 0x100 + r;
      h->isRmaWriteOnly = (r == 0);
    }
    return ncclSuccess;
  };
  char ring[4 * sizeof(int)];
  base_ = ring;
  void* ctx = nullptr;
  EXPECT_EQ(Create(1, kAllPeers, &ctx), ncclInvalidUsage);
}

TEST_F(NetIbCastGinContextMicrotest, CreateContext_WriteOnly_BindsProgressAndStampsTheHandle) {
  params_.Set("RCCL_IB_WRITE_ONLY", 1);
  cComm_.allGather = HandleAllGather;
  cComm_.allToAll = [](struct CastIbGinCollComm* cComm, void* src, void* recv, size_t len) {
    memcpy(recv, src, (size_t)cComm->nranks * len);
    return ncclSuccess;
  };
  cComm_.ib.pd = &pd_;
  char ring[4 * sizeof(int)];
  base_ = ring;
  bool sawWriteOnly = false;
  ScopedHook connect(g_ibCastConnectImpl, [&](void*, int, void* handle, void** sendComm, ncclNetDeviceHandle_t**, int) {
    sawWriteOnly = ((struct ncclIbHandle*)handle)->isRmaWriteOnly;
    *sendComm = peerSends_[connectPeers_.size()].get();
    connectPeers_.push_back(0);
    return ncclSuccess;
  });
  void* ctx = nullptr;
  ASSERT_EQ(Create(1, kAllPeers, &ctx), ncclSuccess);
  EXPECT_TRUE(sawWriteOnly);
  EXPECT_EQ(IbCastRmaIbProxy.rmaProgress, IbCastRmaIbProxyProgress);
  EXPECT_NE(static_cast<struct IbCastRmaIbProxyCtx*>(ctx)->peers, nullptr);
}

// What the mailbox exchange sent and what it "received" from each peer, one entry per allToAll call (one per context).
struct A2AExchange {
  int calls = 0;
  std::vector<std::vector<IbCastGinWriteOnlyXchg>> sent;
};
A2AExchange g_a2a;

// What the peer p of context c says about the ring it exposes to us: unique per (context, peer) in every field.
IbCastGinWriteOnlyXchg FakePeerXchg(int c, int p) {
  IbCastGinWriteOnlyXchg x {};
  x.mailboxAddr = 0x100000 * (c + 1) + 0x1000 * (p + 1);
  x.readPosAddr = 0x900000 * (c + 1) + 0x1000 * (p + 1);
  x.mailboxRkey = 0x1000 * (c + 1) + 0x10 * (p + 1);
  x.readPosRkey = 0x2000 * (c + 1) + 0x10 * (p + 1);
  return x;
}

ncclResult_t FakeAllToAll(struct CastIbGinCollComm* cComm, void* src, void* recv, size_t len) {
  EXPECT_EQ(len, sizeof(IbCastGinWriteOnlyXchg));
  auto* mine = static_cast<IbCastGinWriteOnlyXchg*>(src);
  g_a2a.sent.emplace_back(mine, mine + cComm->nranks);
  const int c = g_a2a.calls++;
  for (int p = 0; p < cComm->nranks; p++) static_cast<IbCastGinWriteOnlyXchg*>(recv)[p] = FakePeerXchg(c, p);
  return ncclSuccess;
}

// Each context exposes its own mailbox and credit cell to each peer; what the peer says back is recorded for that same
// (context, peer) and used for the writes toward it. An identity exchange could not tell the entries apart.
TEST_F(NetIbCastGinContextMicrotest, CreateContext_WriteOnly_ExchangesPerPeerPerContextAndRecordsWhatEachPeerSent) {
  params_.Set("RCCL_IB_WRITE_ONLY", 1);
  g_a2a = A2AExchange{};
  cComm_.allGather = HandleAllGather;
  cComm_.allToAll = FakeAllToAll;
  cComm_.ib.pd = &pd_;
  char ring[4 * sizeof(int)];
  base_ = ring;
  void* ctx = nullptr;
  ASSERT_EQ(Create(2, kAllPeers, &ctx), ncclSuccess);
  auto* gc = static_cast<struct IbCastRmaIbProxyCtx*>(ctx);
  ASSERT_EQ(g_a2a.calls, 2);
  ASSERT_EQ(g_a2a.sent.size(), 2u);
  int checked = 0;
  for (int c = 0; c < 2; c++) {
    ASSERT_NE(gc[c].peers, nullptr);
    ASSERT_EQ(g_a2a.sent[c].size(), 4u);
    for (int p = 0; p < 4; p++) {
      SCOPED_TRACE(::testing::Message() << "context " << c << " peer " << p);
      const IbCastGinPeerCtrl& peer = gc[c].peers[p];
      if (gc[c].fullSendComm[p] == nullptr || gc[c].fullRecvComm[p] == nullptr) continue;
      checked++;
      ASSERT_NE(peer.rxMailbox, nullptr);
      ASSERT_NE(peer.rxMr, nullptr);
      ASSERT_NE(peer.remoteReadPosMr, nullptr);
      // What we sent: this context's own ring and credit cell for this peer, with the rkeys of their registrations.
      const IbCastGinWriteOnlyXchg& m = g_a2a.sent[c][p];
      EXPECT_EQ(m.mailboxAddr, (uint64_t)(uintptr_t)peer.rxMailbox);
      EXPECT_EQ(m.mailboxRkey, peer.rxMr->rkey);
      EXPECT_EQ(m.readPosAddr, (uint64_t)(uintptr_t)&peer.remoteReadPos);
      EXPECT_EQ(m.readPosRkey, peer.remoteReadPosMr->rkey);
      // What we recorded: exactly what this peer sent in this context.
      const IbCastGinWriteOnlyXchg t = FakePeerXchg(c, p);
      EXPECT_EQ(peer.peerMailboxAddr, t.mailboxAddr);
      EXPECT_EQ(peer.peerMailboxRkey, t.mailboxRkey);
      EXPECT_EQ(peer.peerReadPosAddr, t.readPosAddr);
      EXPECT_EQ(peer.peerReadPosRkey, t.readPosRkey);
      // Nothing is shared between contexts or between peers.
      if (c == 1) EXPECT_NE(m.mailboxAddr, g_a2a.sent[0][p].mailboxAddr);
      for (int q = 0; q < p; q++) EXPECT_NE(m.mailboxAddr, g_a2a.sent[c][q].mailboxAddr);
    }
  }
  EXPECT_GE(checked, 2 * 2);
}

// RCCL_IB_WRITE_ONLY=-1 (auto): the mode is chosen from what the probe found on the devices of the merged device.
TEST_F(NetIbCastGinContextMicrotest, LocalWriteOnly_AutoMode_FollowsTheProbeResultsOfTheMergedDevice) {
  // A second physical device behind the same merged device, to check that every device is looked at.
  IbCastNDevs = 2;
  IbCastMergedDevs[0].vProps.ndevs = 2;
  IbCastMergedDevs[0].vProps.devs[0] = 0;
  IbCastMergedDevs[0].vProps.devs[1] = 1;
  IbCastDevs[1].rdmaReadSupported = IbCastDevs[1].atomicSupported = 1;
  auto set = [&](int read0, int atomic0, int read1, int atomic1) {
    IbCastDevs[0].rdmaReadSupported = read0;
    IbCastDevs[0].atomicSupported = atomic0;
    IbCastDevs[1].rdmaReadSupported = read1;
    IbCastDevs[1].atomicSupported = atomic1;
  };
  params_.Set("RCCL_IB_WRITE_ONLY", -1);
  set(1, 1, 1, 1);
  EXPECT_FALSE(IbCastRmaLocalWriteOnly(0)) << "everything is supported";
  set(0, 1, 1, 1);
  EXPECT_TRUE(IbCastRmaLocalWriteOnly(0)) << "device 0 cannot READ";
  set(1, 0, 1, 1);
  EXPECT_TRUE(IbCastRmaLocalWriteOnly(0)) << "device 0 has no atomics";
  set(1, 1, 0, 1);
  EXPECT_TRUE(IbCastRmaLocalWriteOnly(0)) << "the second device cannot READ";
  set(1, 1, 1, 0);
  EXPECT_TRUE(IbCastRmaLocalWriteOnly(0)) << "the second device has no atomics";
  set(-1, -1, -1, -1);
  EXPECT_FALSE(IbCastRmaLocalWriteOnly(0)) << "unprobed is not a failed probe";
  set(0, 0, 0, 0);
  EXPECT_FALSE(IbCastRmaLocalWriteOnly(-1)) << "no such merged device";
  EXPECT_FALSE(IbCastRmaLocalWriteOnly(IbCastNMergedDevs)) << "no such merged device";
  // The explicit settings win over the probe in both directions.
  params_.Set("RCCL_IB_WRITE_ONLY", 0);
  EXPECT_FALSE(IbCastRmaLocalWriteOnly(0));
  params_.Set("RCCL_IB_WRITE_ONLY", 1);
  set(1, 1, 1, 1);
  EXPECT_TRUE(IbCastRmaLocalWriteOnly(0));
  IbCastNDevs = 1;
}

// The write-only flush keeps the loopback READ only when every device behind the merged device passed the READ probe.
TEST_F(NetIbCastGinContextMicrotest, LocalReadWorks_NeedsAPassedReadProbeOnEveryDevice) {
  IbCastNDevs = 2;
  IbCastMergedDevs[0].vProps.ndevs = 2;
  IbCastMergedDevs[0].vProps.devs[0] = 0;
  IbCastMergedDevs[0].vProps.devs[1] = 1;
  auto set = [&](int read0, int read1) {
    IbCastDevs[0].rdmaReadSupported = read0;
    IbCastDevs[1].rdmaReadSupported = read1;
  };
  set(1, 1);
  EXPECT_TRUE(IbCastRmaLocalReadWorks(0));
  set(0, 1);
  EXPECT_FALSE(IbCastRmaLocalReadWorks(0)) << "device 0 cannot READ";
  set(1, 0);
  EXPECT_FALSE(IbCastRmaLocalReadWorks(0)) << "the second device cannot READ";
  set(1, -1);
  EXPECT_FALSE(IbCastRmaLocalReadWorks(0)) << "unprobed is not a passed probe";
  set(1, 1);
  EXPECT_FALSE(IbCastRmaLocalReadWorks(-1)) << "no such merged device";
  EXPECT_FALSE(IbCastRmaLocalReadWorks(IbCastNMergedDevs)) << "no such merged device";
  IbCastNDevs = 1;
  IbCastDevs[0].rdmaReadSupported = 1;
}

// Through CreateContext: in auto mode a device that failed the READ or FETCH_ADD probe makes the context write-only,
// the handle says so, and a device that passed both probes leaves it on the native path. A write-only context keeps
// the READ flush only if the READ probe passed.
TEST_F(NetIbCastGinContextMicrotest, CreateContext_AutoMode_StampsTheHandleFromTheProbeResults) {
  params_.Set("RCCL_IB_WRITE_ONLY", -1);
  cComm_.allGather = HandleAllGather;
  cComm_.allToAll = FakeAllToAll;
  cComm_.ib.pd = &pd_;
  char ring[4 * sizeof(int)];
  base_ = ring;
  const int8_t atomicBefore = IbCastDevs[0].atomicSupported;
  for (auto probes : {std::make_pair(0, 1), std::make_pair(1, 1), std::make_pair(1, 0)}) {
    const int readSupported = probes.first;
    const int atomicSupported = probes.second;
    const bool writeOnly = readSupported == 0 || atomicSupported == 0;
    SCOPED_TRACE(::testing::Message() << "rdmaReadSupported=" << readSupported << " atomicSupported="
                                      << atomicSupported);
    IbCastRmaBindNative();
    IbCastDevs[0].rdmaReadSupported = readSupported;
    IbCastDevs[0].atomicSupported = atomicSupported;
    connectPeers_.clear();
    acceptPeers_.clear();
    bool stamped = false;
    ScopedHook connect(g_ibCastConnectImpl,
                       [&](void*, int, void* handle, void** sendComm, ncclNetDeviceHandle_t**, int) {
                         stamped = ((struct ncclIbHandle*)handle)->isRmaWriteOnly;
                         *sendComm = peerSends_[connectPeers_.size()].get();
                         connectPeers_.push_back(0);
                         return ncclSuccess;
                       });
    void* ctx = nullptr;
    ASSERT_EQ(Create(1, kAllPeers, &ctx), ncclSuccess);
    auto* gc = static_cast<struct IbCastRmaIbProxyCtx*>(ctx);
    EXPECT_EQ(stamped, writeOnly);
    EXPECT_EQ(gc[0].peers != nullptr, writeOnly);
    EXPECT_EQ(IbCastRmaIbProxy.rmaProgress != nullptr, writeOnly);
    EXPECT_EQ(gc[0].readFlush, writeOnly && readSupported == 1);
    // Fresh stubs for the next round.
    peerSends_.clear();
    peerRecvs_.clear();
    for (int i = 0; i < 16; i++) {
      peerSends_.emplace_back();
      peerRecvs_.emplace_back();
    }
  }
  IbCastDevs[0].rdmaReadSupported = 1;
  IbCastDevs[0].atomicSupported = atomicBefore;
}

// The four registrations of every peer's control ring are released with the context, and nothing else is.
TEST_F(NetIbCastGinContextMicrotest, DestroyContext_WriteOnly_DeregistersEveryRegistrationSetupMade) {
  params_.Set("RCCL_IB_WRITE_ONLY", 1);
  cComm_.allGather = HandleAllGather;
  cComm_.allToAll = FakeAllToAll;
  cComm_.ib.pd = &pd_;
  char ring[4 * sizeof(int)];
  base_ = ring;
  std::vector<struct ibv_mr*> issued, released;
  ScopedHook reg(g_ibvRegMr, [&](struct ibv_mr** ret, struct ibv_pd*, void*, size_t, int) {
    *ret = NewMr();
    issued.push_back(*ret);
    return ncclSuccess;
  });
  void* ctx = nullptr;
  ASSERT_EQ(Create(1, kAllPeers, &ctx), ncclSuccess);
  // What setup registered: rx, tx, readPos and remoteReadPos of every connected peer. (Create also registers the
  // barrier ring of the collective comm, which is not the context's to release.)
  auto* gc = static_cast<struct IbCastRmaIbProxyCtx*>(ctx);
  std::vector<struct ibv_mr*> expected;
  int connected = 0;
  for (int p = 0; p < gc[0].nranks; p++) {
    if (gc[0].fullSendComm[p] == nullptr || gc[0].fullRecvComm[p] == nullptr) continue;
    connected++;
    const IbCastGinPeerCtrl& peer = gc[0].peers[p];
    for (struct ibv_mr* mr : {peer.rxMr, peer.txMr, peer.readPosMr, peer.remoteReadPosMr}) {
      ASSERT_NE(mr, nullptr);
      expected.push_back(mr);
      EXPECT_NE(std::find(issued.begin(), issued.end(), mr), issued.end());
    }
  }
  ASSERT_GE(connected, 2);
  ScopedHook dereg(g_ibvDeregMr, [&](struct ibv_mr* mr) {
    released.push_back(mr);
    return ncclSuccess;
  });
  ScopedHook closeRecv(g_ibCastCloseRecv, [](void*) { return ncclSuccess; });
  ScopedHook closeSend(g_ibCastCloseSend, [](void*) { return ncclSuccess; });
  ASSERT_EQ(IbCastRmaIbProxy.destroyContext(ctx), ncclSuccess);
  auto sorted = [](std::vector<struct ibv_mr*> v) {
    std::sort(v.begin(), v.end());
    return v;
  };
  EXPECT_EQ(sorted(released), sorted(expected));
  EXPECT_EQ(gc[0].peers, nullptr);
  EXPECT_FALSE(gc[0].writeOnly);
}

// Setup fails part-way: every registration that did succeed is released, and the ones that did not are not.
// The failed create also leaks a P2P barrier's buffer. Pins AICOMRCCL-3094; a fix flips this pin.
TEST_F(NetIbCastGinContextMicrotest, CreateContext_WriteOnly_KnownBug_RegistrationFailsMidway_LeaksABarrierBuffer) {
  params_.Set("RCCL_IB_WRITE_ONLY", 1);
  cComm_.allGather = HandleAllGather;
  cComm_.allToAll = FakeAllToAll;
  cComm_.ib.pd = &pd_;
  char ring[4 * sizeof(int)];
  base_ = ring;
  // Registration #7 is the third one (readPos) of the second connected peer: six succeed before it.
  constexpr int kFailAt = 7;
  int regs = 0;
  std::vector<struct ibv_mr*> issued, released;
  ScopedHook reg(g_ibvRegMr, [&](struct ibv_mr** ret, struct ibv_pd*, void*, size_t, int) {
    if (++regs == kFailAt) return ncclSystemError;
    *ret = NewMr();
    issued.push_back(*ret);
    return ncclSuccess;
  });
  ScopedHook dereg(g_ibvDeregMr, [&](struct ibv_mr* mr) {
    released.push_back(mr);
    return ncclSuccess;
  });
  // The failed create closes the peer comms it connected before setup ran.
  ScopedHook closeRecv(g_ibCastCloseRecv, [](void*) { return ncclSuccess; });
  ScopedHook closeSend(g_ibCastCloseSend, [](void*) { return ncclSuccess; });
  void* ctx = reinterpret_cast<void*>(0x1);
  EXPECT_EQ(Create(1, kAllPeers, &ctx), ncclSystemError);
  EXPECT_EQ(ctx, nullptr);
  EXPECT_EQ(regs, kFailAt);  // setup stopped at the failure
  ASSERT_EQ(issued.size(), 6u);
  auto sorted = [](std::vector<struct ibv_mr*> v) {
    std::sort(v.begin(), v.end());
    return v;
  };
  EXPECT_EQ(sorted(released), sorted(issued));
  ReleaseKnownLeaks(1);  // the barrier's buffer
}

}  // namespace
