/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/ce_coll.cc: the UUT is #include'd, so its launch entry points run
// against fakes/ with no GPU or HIP runtime.

#include <gtest/gtest.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "../common/LogCapture.hpp"
#include "ScopedHook.h"
#include "fakes/allocator_fakes.h"
#include "fakes/dev_runtime_fakes.h"
#include "fakes/env_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"  // g_loadParam, used by param_redirect.h
#include "fakes/nccl_stubs.h"
#include "fakes/rccl_wrap_fakes.h"
#include "fakes/rma_fakes.h"

#include "fakes/param_redirect.h"
#include "fakes/nvtx_redirect.h"

#include CE_COLL_CC_PATH

// src/rma/rma_proxy.cc and src/dev_runtime.cc, which this binary does not link: the hierarchical CE RMA terms.
bool ncclRmaWantInternalCtx(struct ncclComm*) { return true; }
std::function<void*(struct ncclDevrWindow*, int)> g_devrGetRmaWin = [](struct ncclDevrWindow*, int) -> void* {
  return nullptr;
};
void* ncclDevrGetRmaWin(struct ncclDevrWindow* winHost, int ctx) { return g_devrGetRmaWin(winHost, ctx); }

namespace {

using RcclUnitTesting::CaptureLog;
using RcclUnitTesting::LogHas;

constexpr char kLaunchNoStagingWarn[] = "launched without its staging buffer";

// Launch runs on one thread for every local rank, so a collective window registration there deadlocks (ROCM-32044).
class CeCollMicrotest : public ::testing::Test {
 protected:
  std::unique_ptr<ncclComm> comm_;
  ncclCudaStreamList streams_{};
  ncclCeCollArgs args_{};
  ncclKernelPlan plan_{};
  uint8_t staging_ = 0;
  uint8_t allocated_ = 0;
  size_t allocSize_ = 0;
  ncclWindow_vidmem devVidmem_{};
  ncclWindow_vidmem hostVidmem_{};
  ncclDevrWindow devrWin_{};
  ncclResult_t registerResult_ = ncclInternalError;
  ncclResult_t toHostResult_ = ncclSuccess;
  int expectedRegistrations_ = 0;  // TearDown checks it, so every launch test also guards against registering
  // Lets a regressed launch-time staging setup reach the window registration the tests count instead of aborting.
  ScopedHook<ncclResult_t(void**, size_t)> alloc_{g_ncclMemAlloc, [this](void** ptr, size_t size) {
    *ptr = &allocated_;
    allocSize_ = size;
    return ncclSuccess;
  }};
  ScopedHook<ncclResult_t(void*)> free_{g_ncclMemFree, [this](void* ptr) {
    EXPECT_EQ(&allocated_, ptr);
    return ncclSuccess;
  }};
  ScopedHook<ncclResult_t(ncclComm*, void*, size_t, int, ncclWindow_t*)> registration_{
      g_devrWindowRegisterInGroup, [this](ncclComm* comm, void* ptr, size_t size, int winFlags, ncclWindow_t* win) {
        EXPECT_EQ(comm_.get(), comm);
        EXPECT_EQ(&allocated_, ptr);
        EXPECT_EQ(allocSize_, size);
        EXPECT_EQ(NCCL_WIN_COLL_SYMMETRIC, winFlags);
        if (registerResult_ == ncclSuccess) {
          *win = &devVidmem_;
        }
        return registerResult_;
      }};
  ScopedHook<ncclResult_t(ncclShadowPool*, void*, void**)> toHost_{
      g_shadowPoolToHost, [this](ncclShadowPool*, void* devObj, void** hostObj) {
        EXPECT_EQ(&devVidmem_, devObj);
        if (toHostResult_ == ncclSuccess) {
          *hostObj = &hostVidmem_;
        }
        return toHostResult_;
      }};

  void SetUp() override {
    ResetRcclWrapFakes();
    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = 4;
    comm_->nNodes = 1;
    comm_->planner.streams = &streams_;
    comm_->ceColl.ceArStagingBytes = 1024;
    hostVidmem_.winHost = &devrWin_;
    devrWin_.userPtr = &staging_;  // not &allocated_, so a test can tell the published window from the raw buffer
    args_.func = ncclFuncAllReduce;
    args_.datatype = ncclFloat32;
    args_.eltSize = sizeof(float);
    plan_.ceCollArgs = &args_;
  }
  void TearDown() override {
    EXPECT_EQ(expectedRegistrations_, registration_.calls);
    ResetRcclWrapFakes();
  }

  ncclResult_t Run(const std::function<ncclResult_t()>& body, std::string* log) {
    ncclResult_t res = ncclSuccess;
    *log = CaptureLog([&]() { res = body(); });
    return res;
  }
  ncclResult_t Launch(std::string* log) {
    return Run([&]() { return ncclLaunchCeColl(comm_.get(), &plan_); }, log);
  }
};

TEST_F(CeCollMicrotest, LaunchAllReduceWithoutStaging_FailsLoudlyWithoutRegistering) {
  std::string log;

  EXPECT_EQ(ncclInvalidUsage, Launch(&log));

  EXPECT_TRUE(LogHas(log, kLaunchNoStagingWarn)) << log;
}

TEST_F(CeCollMicrotest, LaunchNonStagingCollWithoutStaging_SkipsTheStagingCheck) {
  args_.func = ncclFuncBroadcast;  // no CE implementation, so the dispatch default arm rejects it after the check
  uint8_t userRecv = 0;
  args_.useDda = true;  // the DDA copy-back runs only past the staging check
  args_.ddaUserRecvBuff = &userRecv;
  ScopedHook copyBack(g_hipMemcpyAsync,
                      [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; });
  std::string log;

  EXPECT_EQ(ncclInvalidUsage, Launch(&log));

  EXPECT_FALSE(LogHas(log, kLaunchNoStagingWarn)) << log;
  EXPECT_EQ(1, copyBack.calls);
}

TEST_F(CeCollMicrotest, LaunchAllReduceWithStaging_ReachesTheCollectiveWithoutRegistering) {
  comm_->ceColl.ceARTmpBuf = &staging_;
  args_.nElts = 0;  // stops ncclCeAllReduce at its layout check, before any copy is issued
  std::string log;

  EXPECT_EQ(ncclInvalidArgument, Launch(&log));

  EXPECT_TRUE(LogHas(log, "CE AllReduce: no valid chunk layout")) << log;
}

// A single-rank CE AllGather that reaches the copy path, logging every stream operation.
class CeCollDoneEventMicrotest : public CeCollMicrotest {
 protected:
  static constexpr uintptr_t kCopyStreamBase = 0x5300;
  static constexpr uintptr_t kCopyEventBase = 0x5400;
  hipStream_t const launchStream_ = reinterpret_cast<hipStream_t>(0x5100);
  hipEvent_t const doneEvent_ = reinterpret_cast<hipEvent_t>(0x5200);
  int lsaRankList_[1] = {0};
  uint32_t syncFlags_[2] = {};
  ncclDevrWindow syncWin_{};
  float send_ = 1.0f;
  float recv_ = 0.0f;

  struct StreamOp {
    enum Kind { kCopy, kSync, kRecord, kWait } kind;
    hipStream_t stream;
    hipEvent_t event;
  };
  std::vector<StreamOp> ops_;
  int copies_ = 0;
  int syncs_ = 0;
  int failCopy_ = 0;  // 1-based; 0 never fails
  bool failSyncAfterCopy_ = false;
  bool failDoneRecord_ = false;

  ScopedHook<hipError_t(void*, const void*, size_t, hipMemcpyKind, hipStream_t)> copyHook_{
      g_hipMemcpyAsync, [this](void*, const void*, size_t, hipMemcpyKind, hipStream_t stream) {
        ops_.push_back({StreamOp::kCopy, stream, nullptr});
        return ++copies_ == failCopy_ ? hipErrorInvalidValue : hipSuccess;
      }};
  ScopedHook<hipError_t(hipStream_t, unsigned int, hipStreamBatchMemOpParams*, unsigned int)> syncHook_{
      g_hipStreamBatchMemOp, [this](hipStream_t stream, unsigned int, hipStreamBatchMemOpParams*, unsigned int) {
        ops_.push_back({StreamOp::kSync, stream, nullptr});
        ++syncs_;
        return failSyncAfterCopy_ && copies_ > 0 ? hipErrorInvalidValue : hipSuccess;
      }};
  ScopedHook<hipError_t(hipEvent_t, hipStream_t)> recordHook_{
      g_hipEventRecord, [this](hipEvent_t event, hipStream_t stream) {
        ops_.push_back({StreamOp::kRecord, stream, event});
        return failDoneRecord_ && event == doneEvent_ ? hipErrorInvalidValue : hipSuccess;
      }};
  ScopedHook<hipError_t(hipStream_t, hipEvent_t, unsigned int)> waitHook_{
      g_hipStreamWaitEvent, [this](hipStream_t stream, hipEvent_t event, unsigned int) {
        ops_.push_back({StreamOp::kWait, stream, event});
        return hipSuccess;
      }};

  void SetUp() override {
    CeCollMicrotest::SetUp();
    streams_.stream = launchStream_;
    comm_->planner.capturingGraph.graphId = ULLONG_MAX;  // not capturing
    comm_->doneEvent = doneEvent_;
    comm_->nRanks = 1;
    comm_->devrState.lsaTeamSize = 1;
    comm_->devrState.lsaTeamSelf = 0;
    comm_->devrState.lsaTeamRankList = lsaRankList_;
    syncWin_.userPtr = syncFlags_;
    comm_->ceColl.baseUCSymReadyPtr = reinterpret_cast<uint8_t*>(&syncFlags_[0]);
    comm_->ceColl.baseUCSymComplPtr = reinterpret_cast<uint8_t*>(&syncFlags_[1]);
    comm_->ceColl.ceSyncWin = &syncWin_;
    comm_->ceColl.intraBatchSyncFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
    comm_->ceColl.intraBatchSyncMsgThreshold = CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD;
    args_.func = ncclFuncAllGather;
    args_.nElts = 1;
    args_.sendBuff = reinterpret_cast<uint8_t*>(&send_);
    args_.recvBuff = reinterpret_cast<uint8_t*>(&recv_);
  }

  int DoneRecords() const {
    return static_cast<int>(std::count_if(ops_.begin(), ops_.end(), [this](const StreamOp& op) {
      return op.kind == StreamOp::kRecord && op.event == doneEvent_;
    }));
  }
  // doneEvent must be the last operation on the launch stream, so a wait on it covers every copy.
  void ExpectDoneEventRecordedLast() const {
    ASSERT_FALSE(ops_.empty());
    EXPECT_EQ(StreamOp::kRecord, ops_.back().kind);
    EXPECT_EQ(doneEvent_, ops_.back().event);
    EXPECT_EQ(launchStream_, ops_.back().stream);
    EXPECT_EQ(1, DoneRecords());
  }
};

TEST_F(CeCollDoneEventMicrotest, LaunchSucceeds_RecordsDoneEventAndStreamTagLast) {
  std::string log;

  ASSERT_EQ(ncclSuccess, Launch(&log)) << log;

  EXPECT_GT(copies_, 0) << "the launch must reach the CE copy path";
  ExpectDoneEventRecordedLast();
  EXPECT_EQ(ncclStreamTag(launchStream_), comm_->lastStreamTag);
}

TEST_F(CeCollDoneEventMicrotest, LaunchFailsAfterQueuingCopies_StillRecordsDoneEventLast) {
  failSyncAfterCopy_ = true;  // the completion barrier, after the copies are queued
  std::string log;

  EXPECT_NE(ncclSuccess, Launch(&log));

  EXPECT_GT(copies_, 0) << "the failure must come after the CE copies";
  ExpectDoneEventRecordedLast();
  EXPECT_EQ(ncclStreamTag(launchStream_), comm_->lastStreamTag);
}

TEST_F(CeCollDoneEventMicrotest, LaunchRejectedBeforeAnyCopy_StillRecordsDoneEvent) {
  args_.func = ncclFuncBroadcast;  // rejected by the dispatch default arm
  std::string log;

  EXPECT_EQ(ncclInvalidUsage, Launch(&log));

  EXPECT_EQ(0, copies_);
  ExpectDoneEventRecordedLast();
}

TEST_F(CeCollDoneEventMicrotest, DoneEventRecordFails_FailsTheLaunchAndKeepsTheStreamTag) {
  failDoneRecord_ = true;
  std::string log;

  EXPECT_EQ(ncclUnhandledCudaError, Launch(&log));

  EXPECT_TRUE(LogHas(log, "doneEvent record failed")) << log;
  EXPECT_EQ(0u, comm_->lastStreamTag);
}

TEST_F(CeCollDoneEventMicrotest, MultiStreamCopyFails_RejoinsForkedCopyStreamsToTheLaunchStream) {
  constexpr int kStreams = 2;
  comm_->ceColl.nCopyStreams = kStreams;
  for (int s = 0; s < kStreams; ++s) {
    comm_->ceColl.copyStreams[s] = reinterpret_cast<hipStream_t>(kCopyStreamBase + s);
    comm_->ceColl.copyEvents[s] = reinterpret_cast<hipEvent_t>(kCopyEventBase + s);
  }
  uint8_t src[3] = {}, dst[3] = {};
  void* srcs[3] = {&src[0], &src[1], &src[2]};
  void* dsts[3] = {&dst[0], &dst[1], &dst[2]};
  size_t sizes[3] = {1, 1, 1};
  ncclCeBatchOpsParams params = {};
  params.srcs = srcs;
  params.dsts = dsts;
  params.sizes = sizes;
  params.numOps = 3;
  failCopy_ = 3;  // copies 1 and 2 are already queued on both copy streams

  EXPECT_NE(ncclSuccess, ncclCeLaunchBatchOps(comm_.get(), &params, launchStream_, &args_));

  ASSERT_EQ(3, copies_) << "the multi-stream path must be taken";
  auto failed = std::find_if(ops_.rbegin(), ops_.rend(), [](const StreamOp& op) {
                  return op.kind == StreamOp::kCopy;
                }).base();
  for (int s = 0; s < kStreams; ++s) {
    hipStream_t const copyStream = comm_->ceColl.copyStreams[s];
    hipEvent_t const copyEvent = comm_->ceColl.copyEvents[s];
    auto rec = std::find_if(failed, ops_.end(), [&](const StreamOp& op) {
      return op.kind == StreamOp::kRecord && op.stream == copyStream && op.event == copyEvent;
    });
    ASSERT_NE(ops_.end(), rec) << "copy stream " << s << " is not joined after the failure";
    auto wait = std::find_if(rec, ops_.end(), [&](const StreamOp& op) {
      return op.kind == StreamOp::kWait && op.stream == launchStream_ && op.event == copyEvent;
    });
    EXPECT_NE(ops_.end(), wait) << "launch stream does not wait on copy stream " << s;
  }
}

// The eager 2-shot path calls ncclCeAllReduce directly, bypassing ncclLaunchCeColl.
TEST_F(CeCollMicrotest, CeAllReduceWithoutStaging_FailsLoudlyWithoutRegistering) {
  std::string log;

  EXPECT_EQ(ncclInvalidUsage, Run([&]() {
    return ncclCeAllReduce(comm_.get(), nullptr, nullptr, 4, ncclFloat32, ncclSum, nullptr);
  }, &log));

  EXPECT_TRUE(LogHas(log, "CE AllReduce staging is not available")) << log;
}

TEST_F(CeCollMicrotest, EnsureStaging_PublishesTheRegisteredWindowOnce) {
  registerResult_ = ncclSuccess;
  expectedRegistrations_ = 1;

  EXPECT_EQ(ncclSuccess, ncclCeEnsureAllReduceStaging(comm_.get()));
  EXPECT_EQ(ncclSuccess, ncclCeEnsureAllReduceStaging(comm_.get()));

  EXPECT_EQ(1, alloc_.calls);
  EXPECT_EQ(NCCL_CE_NUM_SLOTS * comm_->ceColl.ceArStagingBytes, allocSize_);
  EXPECT_EQ(&devrWin_, comm_->ceColl.ceARTmpWin);
  EXPECT_EQ(&staging_, comm_->ceColl.ceARTmpBuf);
  EXPECT_EQ(0, free_.calls);
}

TEST_F(CeCollMicrotest, EnsureStaging_CeAllReduceDisabled_LeavesStagingUnset) {
  // Staging is shared by CE AllReduce and CE ReduceScatter; both params must be off.
  g_rcclParamCeAllReduce = 0;
  g_rcclParamCeReduceScatter = 0;

  EXPECT_EQ(ncclSuccess, ncclCeEnsureAllReduceStaging(comm_.get()));

  EXPECT_EQ(nullptr, comm_->ceColl.ceARTmpBuf);
  EXPECT_EQ(0, alloc_.calls);
}

TEST_F(CeCollMicrotest, EnsureStaging_CeReduceScatterEnabled_AllocatesWhenAllReduceDisabled) {
  registerResult_ = ncclSuccess;
  expectedRegistrations_ = 1;
  g_rcclParamCeAllReduce = 0;
  g_rcclParamCeReduceScatter = 1;

  EXPECT_EQ(ncclSuccess, ncclCeEnsureAllReduceStaging(comm_.get()));

  EXPECT_EQ(1, alloc_.calls);
  EXPECT_EQ(&devrWin_, comm_->ceColl.ceARTmpWin);
  EXPECT_EQ(&staging_, comm_->ceColl.ceARTmpBuf);
}

TEST_F(CeCollMicrotest, EnsureStaging_RegistrationFails_FreesTheBufferAndReturnsTheError) {
  expectedRegistrations_ = 1;

  EXPECT_EQ(ncclInternalError, ncclCeEnsureAllReduceStaging(comm_.get()));

  EXPECT_EQ(1, free_.calls);
  EXPECT_EQ(nullptr, comm_->ceColl.ceARTmpBuf);
  EXPECT_EQ(nullptr, comm_->ceColl.ceARTmpWin);
}

TEST_F(CeCollMicrotest, EnsureStaging_ToHostFails_DeregistersAndFreesOnceAndReturnsTheError) {
  registerResult_ = ncclSuccess;
  toHostResult_ = ncclSystemError;
  expectedRegistrations_ = 1;
  ScopedHook deregister(g_devrNcclCommWindowDeregister, [this](ncclComm_t comm, ncclWindow_t win) {
    EXPECT_EQ(comm_.get(), comm);
    EXPECT_EQ(&devVidmem_, win);
    return ncclSuccess;
  });

  EXPECT_EQ(ncclSystemError, ncclCeEnsureAllReduceStaging(comm_.get()));

  EXPECT_EQ(1, deregister.calls);
  EXPECT_EQ(1, free_.calls);
  EXPECT_EQ(nullptr, comm_->ceColl.ceARTmpBuf);
  EXPECT_EQ(nullptr, comm_->ceColl.ceARTmpWin);
}

TEST_F(CeCollMicrotest, EnsureStaging_AlreadySetUp_ReturnsWithoutRegistering) {
  comm_->ceColl.ceARTmpBuf = &allocated_;

  EXPECT_EQ(ncclSuccess, ncclCeEnsureAllReduceStaging(comm_.get()));

  EXPECT_EQ(&allocated_, comm_->ceColl.ceARTmpBuf);
  EXPECT_EQ(0, alloc_.calls);
}

// ncclCeInit on 2 ranks with ncclMemAlloc returning stale 1s, the value the first UC sync waits for.
class CeInitMicrotest : public ::testing::Test {
 protected:
  static constexpr uint32_t kStaleFlag = 1;
  struct Allocation {
    std::vector<uint32_t> words;
    std::vector<uint32_t> atRegistration;  // after the registration's barrier, peers may signal into the window
    ncclWindow_vidmem vidmem{};
    ncclDevrWindow win{};
  };
  // A device fill lands when its stream is synchronized. hipMemset of device memory only queues on the null stream.
  struct Fill {
    hipStream_t stream;
    void* dst;
    int value;
    size_t bytes;
  };
  Allocation allocs_[2];  // the signal buffer, then the ready/complete flag window
  int nAllocs_ = 0;
  std::vector<Fill> queued_;
  std::unique_ptr<ncclComm> comm_ = std::make_unique<ncclComm>();
  ScopedHook<ncclResult_t(void**, size_t)> alloc_{g_ncclMemAlloc, [this](void** ptr, size_t size) {
    if (nAllocs_ == 2) return ncclInternalError;
    Allocation& a = allocs_[nAllocs_++];
    a.words.assign((size + sizeof(uint32_t) - 1) / sizeof(uint32_t), kStaleFlag);
    *ptr = a.words.data();
    return ncclSuccess;
  }};
  ScopedHook<ncclResult_t(ncclComm*, void*, size_t, int, ncclWindow_t*)> registration_{
      g_devrWindowRegisterInGroup, [this](ncclComm*, void* ptr, size_t, int, ncclWindow_t* win) {
        Allocation* a = Find(ptr);
        if (a == nullptr) return ncclInvalidArgument;
        a->atRegistration = a->words;
        a->win.userPtr = ptr;
        a->vidmem.winHost = &a->win;
        *win = &a->vidmem;
        return ncclSuccess;
      }};
  ScopedHook<ncclResult_t(ncclShadowPool*, void*, void**)> toHost_{
      g_shadowPoolToHost, [](ncclShadowPool*, void* devObj, void** hostObj) {
        *hostObj = devObj;
        return ncclSuccess;
      }};
  ScopedHook<size_t(const ncclComm*)> nonRegCap_{g_rcclCeArNonRegCap, [](const ncclComm*) { return size_t{0}; }};
  ScopedHook<hipError_t(void*, int, size_t)> memset_{g_hipMemset, [this](void* dst, int value, size_t bytes) {
    queued_.push_back({nullptr, dst, value, bytes});
    return hipSuccess;
  }};
  ScopedHook<hipError_t(void*, int, size_t, hipStream_t)> memsetAsync_{
      g_hipMemsetAsync, [this](void* dst, int value, size_t bytes, hipStream_t stream) {
        queued_.push_back({stream, dst, value, bytes});
        return hipSuccess;
      }};
  ScopedHook<hipError_t(hipStream_t)> streamSync_{g_hipStreamSynchronize, [this](hipStream_t stream) {
    Land(stream);
    return hipSuccess;
  }};

  void SetUp() override {
    comm_->nRanks = 2;
    // The rest of ncclCeInit: its stream and event, and the seq-number buffer it fills through a side stream.
    g_hipStreamCreateResult = hipSuccess;
    g_hipEventCreateResult = hipSuccess;
    g_hipAsyncOpsResult = hipSuccess;
    g_hipDeviceGetPCIBusIdResult = hipSuccess;
  }
  void TearDown() override {
    EXPECT_EQ(hipSuccess, hipFree(comm_->ceColl.d_barrierSync));
    EXPECT_EQ(hipSuccess, hipFree(comm_->ceColl.ceSeqNumDev));
    ResetHipFakes();
  }
  Allocation* Find(const void* ptr) {
    for (Allocation& a : allocs_) {
      if (!a.words.empty() && a.words.data() == ptr) return &a;
    }
    return nullptr;
  }
  void Land(hipStream_t stream) {
    for (auto it = queued_.begin(); it != queued_.end();) {
      if (it->stream != stream) {
        ++it;
        continue;
      }
      std::memset(it->dst, it->value, it->bytes);
      it = queued_.erase(it);
    }
  }
};

TEST_F(CeInitMicrotest, StaleSyncFlags_ClearsThemBeforeRegisteringTheWindow) {
  ASSERT_EQ(ncclSuccess, ncclCeInit(comm_.get()));

  const Allocation* flags = Find(comm_->ceColl.ceSyncWin->userPtr);
  ASSERT_NE(nullptr, flags);
  EXPECT_EQ(std::vector<uint32_t>(flags->words.size(), 0), flags->atRegistration)
      << "a stale " << kStaleFlag << " lets the first UC sync pass before its peer arrives";
}

TEST_F(CeInitMicrotest, StaleSignalBuffer_ClearsIt) {
  ASSERT_EQ(ncclSuccess, ncclCeInit(comm_.get()));
  Land(nullptr);

  const Allocation* signal = Find(comm_->ceColl.signalBuffer);
  ASSERT_NE(nullptr, signal);
  EXPECT_EQ(std::vector<uint32_t>(signal->words.size(), 0), signal->words);
  EXPECT_NE(nullptr, Find(comm_->ceColl.ceSyncWin->userPtr));
}

constexpr size_t kMiB = 1024 * 1024;
constexpr size_t kSmall = 64 * 1024;  // below the 4 MiB gate the hierarchical direct paths used to apply
constexpr int kProvisionedCtx = 4;    // NCCL_NUM_RMA_INT_CTX_DEFAULT, defined in rma_proxy.cc
constexpr uintptr_t kSendBase = 0x100000000000;
constexpr uintptr_t kRecvBase = 0x200000000000;
constexpr uintptr_t kPeerWindowBase = 0x300000000000;
constexpr uintptr_t kPeerWindowStride = 0x10000000000;
constexpr unsigned long long kCaptureGraphId = 7;
constexpr int kBatchAsyncDriverVersion = ROCM_VER_7_12_0;

enum class LaunchPath { kSingleStream, kMultiStream, kBatchAsync, kLegacyNullStream, kGraphCapture };

std::string LaunchPathName(const ::testing::TestParamInfo<LaunchPath>& info) {
  switch (info.param) {
    case LaunchPath::kSingleStream:
      return "SingleStream";
    case LaunchPath::kMultiStream:
      return "MultiStream";
    case LaunchPath::kBatchAsync:
      return "BatchAsync";
    case LaunchPath::kLegacyNullStream:
      return "LegacyNullStream";
    case LaunchPath::kGraphCapture:
      return "GraphCapture";
  }
  return "Unknown";
}

using SizeMatrix = std::vector<std::vector<size_t>>;

// Row r sends totalBytes over peerCounts[r] consecutive destinations from itself; the first takes any remainder.
SizeMatrix EqualTotalsMatrix(const std::vector<int>& peerCounts, size_t totalBytes) {
  const int nRanks = static_cast<int>(peerCounts.size());
  SizeMatrix send(nRanks, std::vector<size_t>(nRanks, 0));
  for (int src = 0; src < nRanks; ++src) {
    for (int j = 0; j < peerCounts[src]; ++j) {
      send[src][(src + j) % nRanks] = totalBytes / peerCounts[src] + (j == 0 ? totalBytes % peerCounts[src] : 0);
    }
  }
  return send;
}

std::vector<int> CyclingPeerCounts(int nRanks, int minPeers, int span) {
  std::vector<int> counts(nRanks);
  for (int r = 0; r < nRanks; ++r) {
    counts[r] = minPeers + r % span;
  }
  return counts;
}

std::vector<size_t> GatherSizes(const SizeMatrix& send) {
  const int nRanks = static_cast<int>(send.size());
  std::vector<size_t> gathered(4 * static_cast<size_t>(nRanks) * nRanks);
  for (int rank = 0; rank < nRanks; ++rank) {
    std::vector<size_t> sendDispls(nRanks);
    std::vector<size_t> recvSizes(nRanks);
    std::vector<size_t> recvDispls(nRanks);
    size_t sendOff = 0;
    size_t recvOff = 0;
    for (int peer = 0; peer < nRanks; ++peer) {
      sendDispls[peer] = sendOff;
      sendOff += send[rank][peer];
      recvSizes[peer] = send[peer][rank];
      recvDispls[peer] = recvOff;
      recvOff += recvSizes[peer];
    }
    ncclAlltoAllvPackLocalSizes(ncclAlltoAllvRankMetaBlock(gathered.data(), rank, nRanks), nRanks,
                                send[rank].data(), sendDispls.data(), recvSizes.data(), recvDispls.data());
  }
  return gathered;
}

struct RankRun {
  uint32_t barriers = 0;
  size_t copies = 0;
  size_t bytes = 0;
  size_t batchCopies = 0;
  size_t copyStreamCopies = 0;
  size_t copyCalls = 0;
  int syncCalls = 0;
  std::vector<uintptr_t> destinations;
  // Barriers already issued when the copy to each destination slot was enqueued; 0 for a slot with nothing to send.
  std::vector<uint32_t> slotEpochs;
};

constexpr uintptr_t kCopyStreamBase = 0x6000;

// g_devrGetLsaRankPtr: LSA rank r's window starts at kPeerWindowBase + r * kPeerWindowStride.
ncclResult_t PeerWindowPtr(ncclComm* comm, ncclDevrWindow*, size_t offset, int lsaRank, void** outPtr) {
  if (lsaRank < 0 || lsaRank >= comm->devrState.lsaTeamSize) {
    return ncclInvalidArgument;
  }
  *outPtr = reinterpret_cast<void*>(kPeerWindowBase + lsaRank * kPeerWindowStride + offset);
  return ncclSuccess;
}

void ResetCeCollFakes() {
  ResetHipFakes();
  ResetDevRuntimeFakes();
  ResetNcclFakes();
  ResetNcclStubs();
  ResetEnvFakes();
  ResetRmaFakes();
}

class CeAlltoAllvSyncMicrotest : public ::testing::TestWithParam<LaunchPath> {
 protected:
  void SetUp() override {
    ResetCeCollFakes();
#ifndef CE_BATCH_ASYNC_SUPPORTED
    if (GetParam() == LaunchPath::kBatchAsync) {
      GTEST_SKIP() << "hip_runtime_api.h has no hipMemcpyBatchAsync, so ce_coll.cc builds without the batch path";
    }
#endif
    g_hipStreamBatchMemOp = [this](hipStream_t, unsigned int, hipStreamBatchMemOpParams*, unsigned int) {
      return ++current_.syncCalls == failSyncCall_ ? hipErrorInvalidValue : hipSuccess;
    };
    g_hipMemcpyAsync = [this](void* dst, const void*, size_t bytes, hipMemcpyKind, hipStream_t stream) {
      if (++current_.copyCalls == failCopyCall_) {
        return hipErrorInvalidValue;
      }
      RecordCopy(dst, bytes);
      const uintptr_t s = reinterpret_cast<uintptr_t>(stream);
      if (s >= kCopyStreamBase && s < kCopyStreamBase + RCCL_CE_NUM_COPY_STREAMS) {
        ++current_.copyStreamCopies;
      }
      return hipSuccess;
    };
#ifdef CE_BATCH_ASYNC_SUPPORTED
    g_hipMemcpyBatchAsync = [this](void** dsts, void**, size_t* sizes, size_t count, hipMemcpyAttributes*,
                                   size_t*, size_t, size_t*, hipStream_t) {
      if (++current_.copyCalls == failCopyCall_) {
        return hipErrorInvalidValue;
      }
      for (size_t i = 0; i < count; ++i) {
        RecordCopy(dsts[i], sizes[i]);
      }
      current_.batchCopies += count;
      return hipSuccess;
    };
#endif
    g_hipEventRecord = [](hipEvent_t, hipStream_t) { return hipSuccess; };
    g_hipStreamWaitEvent = [](hipStream_t, hipEvent_t, unsigned int) { return hipSuccess; };
    g_devrGetLsaRankPtr = PeerWindowPtr;
    const bool batchAsync = GetParam() == LaunchPath::kBatchAsync;
    g_loadParam = [batchAsync](const char* env, int64_t deftVal) -> int64_t {
      if (std::strcmp(env, "RCCL_CE_BATCH_ASYNC_ENABLE") == 0) {
        return batchAsync ? 1 : 0;
      }
      return deftVal;
    };
    if (batchAsync) {
      ncclCudaDriverVersionCache = kBatchAsyncDriverVersion;
    }
  }

  void TearDown() override { ResetCeCollFakes(); }

  void RecordCopy(void* dst, size_t bytes) {
    ++current_.copies;
    current_.bytes += bytes;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    current_.destinations.push_back(addr);
    const int nRanks = activeComm_->nRanks;
    const int dstRank =
        addr >= kPeerWindowBase ? static_cast<int>((addr - kPeerWindowBase) / kPeerWindowStride) : activeComm_->rank;
    current_.slotEpochs[(dstRank - activeComm_->rank + nRanks) % nRanks] = activeComm_->ceColl.ceSeqNum;
  }

  // Runs ncclCeAlltoAllv once per simulated rank; every rank sees the same gathered size matrix, as in production.
  std::vector<RankRun> Run(const SizeMatrix& send, uint32_t freq, ncclResult_t expected = ncclSuccess) {
    const int nRanks = static_cast<int>(send.size());
    std::vector<size_t> gathered = GatherSizes(send);
    if (corruptGathered_) {
      corruptGathered_(gathered);
    }
    std::vector<int> lsaRankList(nRanks);
    for (int r = 0; r < nRanks; ++r) {
      lsaRankList[r] = r;
    }
    std::vector<uint32_t> syncFlags(2 * nRanks, 0);
    ncclDevrWindow syncWin = {};
    syncWin.userPtr = syncFlags.data();
    ncclDevrWindow recvWin = {};
    recvWin.userPtr = reinterpret_cast<void*>(kRecvBase);

    const LaunchPath path = GetParam();
    hipStream_t stream = path == LaunchPath::kLegacyNullStream ? nullptr : reinterpret_cast<hipStream_t>(0x5717);
    std::vector<RankRun> runs;
    for (int rank = 0; rank < nRanks; ++rank) {
      auto comm = std::make_unique<ncclComm>();
      comm->rank = rank;
      comm->nRanks = nRanks;
      comm->devrState.lsaTeamSize = nRanks;
      comm->devrState.lsaTeamSelf = rank;
      comm->devrState.lsaTeamRankList = lsaRankList.data();
      comm->symkState.hasLsaMultimem = false;
      comm->planner.capturingGraph.graphId = path == LaunchPath::kGraphCapture ? kCaptureGraphId : ULLONG_MAX;
      comm->ceColl.intraBatchSyncFreq = freq;
      comm->ceColl.intraBatchSyncMsgThreshold = CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD;
      comm->ceColl.baseUCSymReadyPtr = reinterpret_cast<uint8_t*>(syncFlags.data());
      comm->ceColl.baseUCSymComplPtr = reinterpret_cast<uint8_t*>(syncFlags.data() + nRanks);
      comm->ceColl.ceSyncWin = &syncWin;
      if (path == LaunchPath::kMultiStream) {
        comm->ceColl.nCopyStreams = RCCL_CE_NUM_COPY_STREAMS;
        for (int s = 0; s < RCCL_CE_NUM_COPY_STREAMS; ++s) {
          comm->ceColl.copyStreams[s] = reinterpret_cast<hipStream_t>(kCopyStreamBase + s);
          comm->ceColl.copyEvents[s] = reinterpret_cast<hipEvent_t>(0x7000 + s);
        }
      }

      ncclCeCollArgs args = {};
      args.func = ncclFuncAlltoAllv;
      args.sendBuff = reinterpret_cast<uint8_t*>(kSendBase);
      args.recvBuff = reinterpret_cast<uint8_t*>(kRecvBase);
      args.recvWin = &recvWin;
      args.sizes = gathered.data();

      current_ = RankRun{};
      current_.slotEpochs.assign(nRanks, 0);
      activeComm_ = comm.get();
      EXPECT_EQ(ncclCeAlltoAllv(comm.get(), &args, stream), expected) << "rank " << rank;
      activeComm_ = nullptr;
      current_.barriers = comm->ceColl.ceSeqNum;
      runs.push_back(current_);
    }
    return runs;
  }

  static std::vector<uint32_t> Barriers(const std::vector<RankRun>& runs) {
    std::vector<uint32_t> barriers;
    for (const RankRun& run : runs) {
      barriers.push_back(run.barriers);
    }
    return barriers;
  }

  // Each rank copies exactly its nonzero row, slot s after the ready barrier and s / roundSlots round barriers.
  static void ExpectRowsCopied(const SizeMatrix& send, const std::vector<RankRun>& runs, uint32_t roundSlots) {
    const int nRanks = static_cast<int>(send.size());
    for (int rank = 0; rank < nRanks; ++rank) {
      size_t copies = 0;
      size_t bytes = 0;
      std::vector<uint32_t> epochs(nRanks, 0);
      for (int slot = 0; slot < nRanks; ++slot) {
        const size_t chunk = send[rank][(rank + slot) % nRanks];
        if (chunk != 0) {
          ++copies;
          bytes += chunk;
          epochs[slot] = 1 + slot / roundSlots;
        }
      }
      EXPECT_EQ(runs[rank].copies, copies) << "rank " << rank;
      EXPECT_EQ(runs[rank].bytes, bytes) << "rank " << rank;
      EXPECT_EQ(runs[rank].slotEpochs, epochs) << "rank " << rank;
    }
  }

  // Copies in rounds of two or more ops; a one-op round takes the single-stream fallback even with copy streams.
  static size_t MultiOpRoundCopies(const RankRun& run) {
    std::map<uint32_t, size_t> roundOps;
    for (uint32_t epoch : run.slotEpochs) {
      if (epoch != 0) {
        ++roundOps[epoch];
      }
    }
    size_t copies = 0;
    for (const auto& [epoch, ops] : roundOps) {
      if (ops > 1) {
        copies += ops;
      }
    }
    return copies;
  }

  // Guards the parameter itself: each arm must really reach the copy API it is named for.
  void ExpectLaunchPathTaken(const std::vector<RankRun>& runs) {
    for (size_t rank = 0; rank < runs.size(); ++rank) {
      const size_t expectedBatch = GetParam() == LaunchPath::kBatchAsync ? runs[rank].copies : 0;
      EXPECT_EQ(runs[rank].batchCopies, expectedBatch) << "rank " << rank;
      const size_t expectedCopyStream = GetParam() == LaunchPath::kMultiStream ? MultiOpRoundCopies(runs[rank]) : 0;
      EXPECT_EQ(runs[rank].copyStreamCopies, expectedCopyStream) << "rank " << rank;
    }
  }

  // Ready and complete barriers around the transfers, plus one per further round of freq destination slots.
  static uint32_t RoundSyncBarriers(int nRanks, uint32_t freq) { return 2 + (nRanks - 1) / freq; }

  // Graph capture rounds up to an even count, so back-to-back replays keep alternating the ready/complete flags.
  void ExpectRoundSyncBarriers(const std::vector<RankRun>& runs, int nRanks, uint32_t freq) {
    uint32_t expected = RoundSyncBarriers(nRanks, freq);
    if (GetParam() == LaunchPath::kGraphCapture && expected % 2 != 0) {
      ++expected;
    }
    EXPECT_EQ(Barriers(runs), std::vector<uint32_t>(nRanks, expected));
  }

  // hipStreamBatchMemOp calls per barrier: the wait batch, plus the flag write and the reset batch under graph capture.
  int SyncCallsPerBarrier() const { return GetParam() == LaunchPath::kGraphCapture ? 3 : 1; }

  RankRun current_;
  ncclComm* activeComm_ = nullptr;
  size_t failCopyCall_ = 0;  // 1-based copy API call on each rank that fails; 0 never fails
  int failSyncCall_ = 0;     // 1-based hipStreamBatchMemOp call on each rank that fails; 0 never fails
  std::function<void(std::vector<size_t>&)> corruptGathered_;  // edits the gathered matrix before any rank runs
};

TEST_P(CeAlltoAllvSyncMicrotest, Sparse16Ranks_EqualTotalsAt512MiB_EveryRankIssuesSameBarrierCount) {
  const int kNRanks = 16;
  const uint32_t kFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
  const SizeMatrix send = EqualTotalsMatrix(CyclingPeerCounts(kNRanks, 6, 5), CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD);

  const std::vector<RankRun> runs = Run(send, kFreq);

  ExpectRoundSyncBarriers(runs, kNRanks, kFreq);
  ExpectRowsCopied(send, runs, kFreq);
  ExpectLaunchPathTaken(runs);
}

TEST_P(CeAlltoAllvSyncMicrotest, Sparse32Ranks_EveryRankOverFreqButUnevenRounds_EveryRankIssuesSameBarrierCount) {
  const int kNRanks = 32;
  const uint32_t kFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
  const SizeMatrix send = EqualTotalsMatrix(CyclingPeerCounts(kNRanks, 12, 7), 12252240ull * 64);

  const std::vector<RankRun> runs = Run(send, kFreq);

  ExpectRoundSyncBarriers(runs, kNRanks, kFreq);
  ExpectRowsCopied(send, runs, kFreq);
  ExpectLaunchPathTaken(runs);
}

TEST_P(CeAlltoAllvSyncMicrotest, Sparse4RanksFreq2_EqualTotalsOver512MiB_EveryRankIssuesSameBarrierCount) {
  const int kNRanks = 4;
  const uint32_t kFreq = 2;
  const SizeMatrix send = EqualTotalsMatrix({2, 3, 4, 2}, 12 * 48 * kMiB);

  const std::vector<RankRun> runs = Run(send, kFreq);

  ExpectRoundSyncBarriers(runs, kNRanks, kFreq);
  ExpectRowsCopied(send, runs, kFreq);
  ExpectLaunchPathTaken(runs);
}

TEST_P(CeAlltoAllvSyncMicrotest, OneHeavyRank_OthersUnderThreshold_EveryRankJoinsTheRoundBarriers) {
  const int kNRanks = 16;
  const uint32_t kFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
  for (int heavyRank : {0, kNRanks - 1}) {
    SCOPED_TRACE("heavy rank " + std::to_string(heavyRank));
    SizeMatrix send = EqualTotalsMatrix(std::vector<int>(kNRanks, 4), 4 * kMiB);
    for (int j = 0; j < 10; ++j) {
      send[heavyRank][(heavyRank + j) % kNRanks] = 64 * kMiB;
    }

    const std::vector<RankRun> runs = Run(send, kFreq);

    ExpectRoundSyncBarriers(runs, kNRanks, kFreq);
    ExpectRowsCopied(send, runs, kFreq);
    ExpectLaunchPathTaken(runs);
  }
}

TEST_P(CeAlltoAllvSyncMicrotest, Sparse16Ranks_TotalsUnder512MiB_OnlyReadyAndCompleteBarriers) {
  const int kNRanks = 16;
  const SizeMatrix send = EqualTotalsMatrix(CyclingPeerCounts(kNRanks, 6, 5), 2520 * 100 * 1024);

  const std::vector<RankRun> runs = Run(send, CE_COLL_INTRA_BATCH_SYNC_FREQ);

  EXPECT_EQ(Barriers(runs), std::vector<uint32_t>(kNRanks, 2));
  ExpectRowsCopied(send, runs, kNRanks);
  ExpectLaunchPathTaken(runs);
}

TEST_P(CeAlltoAllvSyncMicrotest, ManyPeersEachUnder512MiB_NoRankCrossesBothGates_OnlyReadyAndCompleteBarriers) {
  const int kNRanks = 16;
  const SizeMatrix send = EqualTotalsMatrix(std::vector<int>(kNRanks, kNRanks), kNRanks * 31 * kMiB);

  const std::vector<RankRun> runs = Run(send, CE_COLL_INTRA_BATCH_SYNC_FREQ);

  EXPECT_EQ(Barriers(runs), std::vector<uint32_t>(kNRanks, 2));
  ExpectRowsCopied(send, runs, kNRanks);
  ExpectLaunchPathTaken(runs);
}

TEST_P(CeAlltoAllvSyncMicrotest, Dense16Ranks_Over512MiB_EveryRankIssuesSameBarrierCount) {
  const int kNRanks = 16;
  const uint32_t kFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
  const SizeMatrix send = EqualTotalsMatrix(std::vector<int>(kNRanks, kNRanks), kNRanks * 40 * kMiB);

  const std::vector<RankRun> runs = Run(send, kFreq);

  ExpectRoundSyncBarriers(runs, kNRanks, kFreq);
  ExpectRowsCopied(send, runs, kFreq);
  ExpectLaunchPathTaken(runs);
}

TEST_P(CeAlltoAllvSyncMicrotest, SixteenRanks_EachSendsToExactlyFreqPeers_OnlyReadyAndCompleteBarriers) {
  const int kNRanks = 16;
  const uint32_t kFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
  const SizeMatrix send = EqualTotalsMatrix(std::vector<int>(kNRanks, kFreq), 1024 * kMiB);

  const std::vector<RankRun> runs = Run(send, kFreq);

  EXPECT_EQ(Barriers(runs), std::vector<uint32_t>(kNRanks, 2));
  ExpectRowsCopied(send, runs, kNRanks);
  ExpectLaunchPathTaken(runs);
}

TEST_P(CeAlltoAllvSyncMicrotest, SeventeenRanksFreq8_EvenRoundsPartialLastRound_EveryRankIssuesSameBarrierCount) {
  const int kNRanks = 17;
  const uint32_t kFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
  const SizeMatrix send = EqualTotalsMatrix(CyclingPeerCounts(kNRanks, 9, 9), CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD);

  const std::vector<RankRun> runs = Run(send, kFreq);

  ExpectRoundSyncBarriers(runs, kNRanks, kFreq);
  ExpectRowsCopied(send, runs, kFreq);
  ExpectLaunchPathTaken(runs);
}

TEST_P(CeAlltoAllvSyncMicrotest, OneRankSendsNothing_OthersCrossBothGates_SilentRankIssuesSameBarrierCount) {
  const int kNRanks = 16;
  const int kSilentRank = 5;
  const uint32_t kFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
  SizeMatrix send = EqualTotalsMatrix(CyclingPeerCounts(kNRanks, 9, 5), CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD);
  send[kSilentRank].assign(kNRanks, 0);

  const std::vector<RankRun> runs = Run(send, kFreq);

  ExpectRoundSyncBarriers(runs, kNRanks, kFreq);
  ExpectRowsCopied(send, runs, kFreq);
  ExpectLaunchPathTaken(runs);
}

TEST_P(CeAlltoAllvSyncMicrotest, FirstRoundCopyFails_ReturnsTheErrorBeforeTheRoundBarrier) {
  const int kNRanks = 16;
  const SizeMatrix send = EqualTotalsMatrix(CyclingPeerCounts(kNRanks, 9, 5), CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD);
  failCopyCall_ = 1;

  const std::vector<RankRun> runs = Run(send, CE_COLL_INTRA_BATCH_SYNC_FREQ, ncclUnhandledCudaError);

  EXPECT_EQ(Barriers(runs), std::vector<uint32_t>(kNRanks, 1));
}

TEST_P(CeAlltoAllvSyncMicrotest, GatheredRecvSizeDisagreesWithPeerSendSize_EveryRankRejectsBeforeAnyBarrierOrCopy) {
  const int kNRanks = 4;
  const int kSrc = 2;
  const int kDst = 3;
  const SizeMatrix send = EqualTotalsMatrix(std::vector<int>(kNRanks, kNRanks), kNRanks * kMiB);
  ASSERT_NE(send[kSrc][kDst], 0u);
  corruptGathered_ = [&](std::vector<size_t>& gathered) {
    ncclAlltoAllvRecvSizes(gathered.data(), kDst, kNRanks)[kSrc] = send[kSrc][kDst] + 1;
  };

  const std::vector<RankRun> runs = Run(send, CE_COLL_INTRA_BATCH_SYNC_FREQ, ncclInvalidUsage);

  EXPECT_EQ(Barriers(runs), std::vector<uint32_t>(kNRanks, 0));
  for (int rank = 0; rank < kNRanks; ++rank) {
    EXPECT_EQ(runs[rank].syncCalls, 0) << "rank " << rank;
    EXPECT_EQ(runs[rank].copyCalls, 0u) << "rank " << rank;
    EXPECT_EQ(runs[rank].copies, 0u) << "rank " << rank;
  }
}

TEST_P(CeAlltoAllvSyncMicrotest, SenderWritesAtTheReceiversGatheredDisplacement) {
  const int kNRanks = 4;
  const int kSrc = 2;
  const int kDst = 3;
  const SizeMatrix send = EqualTotalsMatrix(std::vector<int>(kNRanks, kNRanks), kNRanks * kMiB);
  size_t recvDisplacement = 0;
  corruptGathered_ = [&](std::vector<size_t>& gathered) {
    recvDisplacement = ++ncclAlltoAllvRecvDispls(gathered.data(), kDst, kNRanks)[kSrc];
  };

  const std::vector<RankRun> runs = Run(send, CE_COLL_INTRA_BATCH_SYNC_FREQ);

  EXPECT_EQ(Barriers(runs), std::vector<uint32_t>(kNRanks, 2));
  ExpectRowsCopied(send, runs, kNRanks);
  ExpectLaunchPathTaken(runs);
  const uintptr_t expectedDestination = kPeerWindowBase + kDst * kPeerWindowStride + recvDisplacement;
  EXPECT_EQ(std::count(runs[kSrc].destinations.begin(), runs[kSrc].destinations.end(), expectedDestination), 1);
}

TEST_P(CeAlltoAllvSyncMicrotest, FirstRoundBarrierFails_ReturnsTheErrorWithoutLaunchingTheNextRound) {
  const int kNRanks = 16;
  const uint32_t kFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
  const SizeMatrix send = EqualTotalsMatrix(CyclingPeerCounts(kNRanks, 9, 5), CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD);
  failSyncCall_ = SyncCallsPerBarrier() + 1;

  const std::vector<RankRun> runs = Run(send, kFreq, ncclUnhandledCudaError);

  EXPECT_EQ(Barriers(runs), std::vector<uint32_t>(kNRanks, 2));
  for (int rank = 0; rank < kNRanks; ++rank) {
    EXPECT_EQ(runs[rank].copies, kFreq) << "rank " << rank;
  }
}

INSTANTIATE_TEST_SUITE_P(LaunchPaths, CeAlltoAllvSyncMicrotest,
                         ::testing::Values(LaunchPath::kSingleStream, LaunchPath::kMultiStream, LaunchPath::kBatchAsync,
                                           LaunchPath::kLegacyNullStream, LaunchPath::kGraphCapture),
                         LaunchPathName);

// Hierarchical CE rail context helpers: peer cap, opt-in size gate, A2A chunk spread, ring capture and 4 MiB guards.
class HierCollMultiCtxMicrotest : public ::testing::Test {
 protected:
  ncclRmaProxyState state_{};
  std::function<int64_t(const char*, int64_t)> param_ = ParamOverride({});
  ScopedHook<int64_t(const char*, int64_t)> params_{
      g_loadParam, [this](const char* env, int64_t deftVal) { return param_(env, deftVal); }};

  void SetUp() override { state_.numIntCtx = kProvisionedCtx; }
};

TEST_F(HierCollMultiCtxMicrotest, NumCtx_SmallTransferUsesOneContextPerRailPeerUpToProvisioned) {
  EXPECT_EQ(3, ncclHierCollNumCtx(&state_, kSmall, /*nPeers=*/3));  // 4-node AllGather
  EXPECT_EQ(kProvisionedCtx, ncclHierCollNumCtx(&state_, kSmall, /*nPeers=*/12));  // 4x4 AlltoAll
  EXPECT_EQ(1, ncclHierCollNumCtx(&state_, kSmall, /*nPeers=*/1));
  // NCCL_RMA_MULTI_CTX_THRESHOLD stays available as an opt-in gate.
  param_ = ParamOverride({{"RMA_MULTI_CTX_THRESHOLD", kMiB}});
  EXPECT_EQ(1, ncclHierCollNumCtx(&state_, kSmall, /*nPeers=*/12));
  EXPECT_EQ(kProvisionedCtx, ncclHierCollNumCtx(&state_, kMiB, /*nPeers=*/12)) << "a transfer at the gate spreads";
  param_ = ParamOverride({{"HIER_CE_COLL_NUM_CTX", 2}});
  EXPECT_EQ(2, ncclHierCollNumCtx(&state_, kSmall, /*nPeers=*/1)) << "an explicit count wins over the peer cap";
}

TEST_F(HierCollMultiCtxMicrotest, A2aChunkCtx_ChunksOfOnePeerLandOnDistinctContexts) {
  const int kPeerBase = 8;
  for (int peer : {1, 6}) {
    std::vector<int> ctxUse(kProvisionedCtx, 0);
    for (int c = kPeerBase; c < kPeerBase + kProvisionedCtx; ++c) {
      ++ctxUse[ncclHierCollA2aChunkCtx(/*myRank=*/0, peer, c, kPeerBase, kProvisionedCtx)];
    }
    EXPECT_EQ(std::vector<int>(kProvisionedCtx, 1), ctxUse) << "peer " << peer;
  }
}

TEST_F(HierCollMultiCtxMicrotest, RingNumCtx_KeepsOneContextUnderCaptureAndBelowFourMiB) {
  const size_t kGate = 4 * kMiB;
  EXPECT_EQ(1, ncclHierCollRingNumCtx(&state_, kSmall, /*persistent=*/false));
  EXPECT_EQ(1, ncclHierCollRingNumCtx(&state_, kGate - 1, /*persistent=*/false));
  EXPECT_EQ(kProvisionedCtx, ncclHierCollRingNumCtx(&state_, kGate, /*persistent=*/false));
  EXPECT_EQ(1, ncclHierCollRingNumCtx(&state_, 64 * kMiB, /*persistent=*/true));
  param_ = ParamOverride({{"RMA_MULTI_CTX_THRESHOLD", kMiB}});
  EXPECT_EQ(kProvisionedCtx, ncclHierCollRingNumCtx(&state_, 2 * kMiB, /*persistent=*/false))
      << "an opt-in threshold replaces the 4 MiB default";
  param_ = ParamOverride({{"HIER_CE_COLL_NUM_CTX", 2}});
  EXPECT_EQ(2, ncclHierCollRingNumCtx(&state_, kSmall, /*persistent=*/true))
      << "an explicit count wins over both guards";
}

// Hierarchical CE AllGather (Direct, Ring), AlltoAll and AlltoAllv launched on every rank of a simulated comm.
class HierCollLaunchMicrotest : public ::testing::Test {
 protected:
  using MemOp = RmaProxyLaunchLog::MemOp;
  using WaitOp = std::pair<MemOp, int>;  // (memop, wait id)
  static constexpr int kUserCtx = 1;     // internal contexts follow the user-addressable ones

  struct Put {
    int ctx;
    int peer;
    size_t bytes;
    int signalIdx;
  };
  struct Wait {
    int ctx;
    std::vector<int> peers;
    std::vector<int> signals;
    std::vector<int> signalIdxs;
  };
  // One rank's data rail: rail-sync traffic dropped, contexts counted from the first internal one.
  struct RankRail {
    std::vector<Put> puts;  // signalling puts only
    std::vector<Wait> waits;
    std::vector<WaitOp> waitMemOps;  // in issue order
  };
  using CtxCounts = std::map<std::tuple<int, int, int, int>, int>;  // (sender, receiver, context, signal) -> chunks

  void SetUp() override {
    ResetCeCollFakes();
    for (ncclRmaProxyCtx& ctx : ctxs_) {
      ctxPtrs_.push_back(&ctx);
    }
    g_cuStreamBatchMemOp = [this](hipStream_t, unsigned int numOps, hipStreamBatchMemOpParams* params) {
      for (unsigned int i = 0; i < numOps; ++i) {
        const bool wait = params[i].operation == hipStreamMemOpWaitValue64;
        const uint64_t address =
            reinterpret_cast<uint64_t>(wait ? params[i].waitValue.address : params[i].writeValue.address);
        if (RmaProxyLaunchLog::IsTag(address)) {
          issued_.push_back(address);
        } else {
          ADD_FAILURE() << "memop " << i << " of a batch was not written by an rma_proxy_launch.cc filler";
        }
      }
      return ncclSuccess;
    };
    g_hipStreamBatchMemOp = [](hipStream_t, unsigned int, hipStreamBatchMemOpParams*, unsigned int) {
      return hipSuccess;
    };
    g_hipMemcpyAsync = [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; };
    g_hipEventRecord = [](hipEvent_t, hipStream_t) { return hipSuccess; };
    g_hipStreamWaitEvent = [](hipStream_t, hipEvent_t, unsigned int) { return hipSuccess; };
    g_devrGetLsaRankPtr = PeerWindowPtr;
    g_loadParam = [this](const char* env, int64_t deftVal) { return param_(env, deftVal); };
  }

  void TearDown() override { ResetCeCollFakes(); }

  // Launches func on every rank in turn. bytes is per rank for AllGather, per peer for AlltoAll; AlltoAllv uses sizes_.
  std::vector<RankRail> Run(ncclFunc_t func, int nNodes, int localRanks, size_t bytes, bool persistent) {
    const int nRanks = nNodes * localRanks;
    std::vector<std::vector<int>> nodeMembers(nNodes, std::vector<int>(localRanks));
    std::vector<ncclNodeRanks> nodeRanks(nNodes);
    for (int n = 0; n < nNodes; ++n) {
      for (int l = 0; l < localRanks; ++l) {
        nodeMembers[n][l] = n * localRanks + l;
      }
      nodeRanks[n].localRanks = localRanks;
      nodeRanks[n].localRankToRank = nodeMembers[n].data();
    }
    std::vector<uint32_t> syncFlags(2 * nRanks, 0);
    ncclDevrWindow syncWin = {};
    syncWin.userPtr = syncFlags.data();
    ncclDevrWindow sendWin = {};
    sendWin.userPtr = reinterpret_cast<void*>(kSendBase);
    ncclDevrWindow recvWin = {};
    recvWin.userPtr = reinterpret_cast<void*>(kRecvBase);

    std::vector<RankRail> rails;
    for (int rank = 0; rank < nRanks; ++rank) {
      auto comm = std::make_unique<ncclComm>();
      comm->rank = rank;
      comm->nRanks = nRanks;
      comm->node = rank / localRanks;
      comm->nNodes = nNodes;
      comm->localRank = rank % localRanks;
      comm->localRanks = localRanks;
      comm->nodeRanks = nodeRanks.data();
      comm->devrState.lsaTeamSize = localRanks;
      comm->devrState.lsaTeamSelf = comm->localRank;
      comm->devrState.lsaTeamRankList = nodeMembers[comm->node].data();
      comm->symkState.hasLsaMultimem = false;
      comm->planner.capturingGraph.graphId = persistent ? kCaptureGraphId : ULLONG_MAX;
      comm->ceColl.baseUCSymReadyPtr = reinterpret_cast<uint8_t*>(syncFlags.data());
      comm->ceColl.baseUCSymComplPtr = reinterpret_cast<uint8_t*>(syncFlags.data() + nRanks);
      comm->ceColl.ceSyncWin = &syncWin;
      comm->config.numRmaCtx = kUserCtx;
      comm->rmaState.rmaProxyState.numIntCtx = kProvisionedCtx;
      comm->rmaState.rmaProxyState.rmaProxyCtxs = ctxPtrs_.data();

      ncclCeCollArgs args = {};
      args.func = func;
      args.nElts = bytes;
      args.eltSize = 1;
      args.sendBuff = reinterpret_cast<uint8_t*>(kSendBase);
      args.recvBuff = reinterpret_cast<uint8_t*>(kRecvBase);
      args.sendWin = &sendWin;
      args.recvWin = &recvWin;
      args.sizes = sizes_.empty() ? nullptr : sizes_.data();
      auto plan = std::make_unique<ncclKernelPlan>();
      plan->persistent = persistent;
      plan->ceCollArgs = &args;

      RmaProxyLaunchLog log;
      g_rmaProxyLaunchLog = &log;
      issued_.clear();
      const hipStream_t stream = reinterpret_cast<hipStream_t>(0x5717);
      const ncclResult_t result = func == ncclFuncAllGather  ? ncclHierCeAllGather(comm.get(), plan.get(), stream)
                                  : func == ncclFuncAlltoAll ? ncclHierCeAlltoAll(comm.get(), plan.get(), stream)
                                                             : ncclHierCeAlltoAllv(comm.get(), plan.get(), stream);
      g_rmaProxyLaunchLog = nullptr;
      EXPECT_EQ(ncclSuccess, result) << "rank " << rank;
      EXPECT_EQ(0, log.ctxMismatches) << "rank " << rank << ": a descriptor used off the context it was built on";
      rails.push_back(DataRail(log, nNodes - 1));
    }
    return rails;
  }

  // Drops the rail sync, which builds the first wait (one signal per remote node on the first internal context).
  RankRail DataRail(const RmaProxyLaunchLog& log, int nRemoteNodes) {
    RankRail rail;
    for (const RmaProxyLaunchLog::Put& put : log.puts) {
      if (put.bytes > 0 && put.signalMode == NCCL_SIGNAL) {
        rail.puts.push_back({CtxIndex(put.ctx), put.peer, put.bytes, put.signalIdx});
      }
    }
    if (log.waits.empty() || CtxIndex(log.waits[0].ctx) != 0 ||
        log.waits[0].signals != std::vector<int>(nRemoteNodes, 1)) {
      ADD_FAILURE() << "the first wait is not the rail sync";
      return rail;
    }
    for (size_t w = 1; w < log.waits.size(); ++w) {
      const RmaProxyLaunchLog::Wait& wait = log.waits[w];
      rail.waits.push_back({CtxIndex(wait.ctx), wait.peers, wait.signals, wait.signalIdxs});
    }
    for (uint64_t tag : issued_) {
      const MemOp op = RmaProxyLaunchLog::Op(tag);
      const int id = RmaProxyLaunchLog::Id(tag);
      if ((op == MemOp::kWaitStart || op == MemOp::kWaitDone || op == MemOp::kWaitReset) && id > 0) {
        rail.waitMemOps.push_back({op, id});
      }
    }
    return rail;
  }

  int CtxIndex(const ncclRmaProxyCtx* ctx) const { return static_cast<int>(ctx - ctxs_.data()) - kUserCtx; }

  static CtxCounts PutCounts(const std::vector<RankRail>& rails) {
    CtxCounts counts;
    for (int sender = 0; sender < static_cast<int>(rails.size()); ++sender) {
      for (const Put& put : rails[sender].puts) {
        ++counts[{sender, put.peer, put.ctx, put.signalIdx}];
      }
    }
    return counts;
  }

  static CtxCounts WaitCounts(const std::vector<RankRail>& rails) {
    CtxCounts counts;
    for (int receiver = 0; receiver < static_cast<int>(rails.size()); ++receiver) {
      for (const Wait& wait : rails[receiver].waits) {
        for (size_t i = 0; i < wait.peers.size(); ++i) {
          counts[{wait.peers[i], receiver, wait.ctx, wait.signalIdxs[i]}] += wait.signals[i];
        }
      }
    }
    return counts;
  }

  static std::set<int> PutContexts(const RankRail& rail) {
    std::set<int> contexts;
    for (const Put& put : rail.puts) {
      contexts.insert(put.ctx);
    }
    return contexts;
  }

  static std::set<int> AllContexts(int numCtx) {
    std::set<int> contexts;
    for (int k = 0; k < numCtx; ++k) {
      contexts.insert(k);
    }
    return contexts;
  }

  // Per round: every wait's start (persistent only), then each wait's own dones in build order. Data waits are id 1+.
  static void ExpectWaitMemOps(const RankRail& rail, bool persistent, int rounds = 1) {
    const int nWaits = static_cast<int>(rail.waits.size());
    const int perRound = nWaits / rounds;
    std::vector<WaitOp> expected;
    for (int first = 1; perRound > 0 && first <= nWaits; first += perRound) {
      for (int id = first; persistent && id < first + perRound; ++id) {
        expected.push_back({MemOp::kWaitStart, id});
      }
      for (int id = first; id < first + perRound; ++id) {
        if (persistent) {
          expected.insert(expected.end(), {{MemOp::kWaitDone, id}, {MemOp::kWaitReset, id}});
        } else {
          expected.insert(expected.end(), rail.waits[id - 1].peers.size(), {MemOp::kWaitDone, id});
        }
      }
    }
    EXPECT_EQ(expected, rail.waitMemOps);
  }

  std::function<int64_t(const char*, int64_t)> param_ = ParamOverride({});
  std::vector<size_t> sizes_;  // gathered AlltoAllv size matrix
  std::vector<ncclRmaProxyCtx> ctxs_ = std::vector<ncclRmaProxyCtx>(kUserCtx + kProvisionedCtx);
  std::vector<void*> ctxPtrs_;
  std::vector<uint64_t> issued_;  // RmaProxyLaunchLog tags passed to ncclCuStreamBatchMemOp, in order
};

TEST_F(HierCollLaunchMicrotest, AlltoAll_SmallTransfer_EveryReceiverWaitsOnTheContextsItsSendersPutOn) {
  // 2x4: rank 0 sends to 5 in send slot 1, 5 waits for 0 in slot 0. 3x3: 3 local ranks per 4 contexts break slot keys.
  for (const auto& [nodes, localRanks] : {std::pair{2, 4}, std::pair{3, 3}}) {
    SCOPED_TRACE(std::to_string(nodes) + " nodes x " + std::to_string(localRanks));
    const std::vector<RankRail> rails = Run(ncclFuncAlltoAll, nodes, localRanks, kSmall, /*persistent=*/false);

    EXPECT_EQ(PutCounts(rails), WaitCounts(rails));
    for (size_t rank = 0; rank < rails.size(); ++rank) {
      SCOPED_TRACE("rank " + std::to_string(rank));
      ASSERT_EQ(static_cast<size_t>((nodes - 1) * localRanks), rails[rank].puts.size())
          << "one full-width put per remote peer";
      for (const Put& put : rails[rank].puts) {
        EXPECT_EQ(kSmall, put.bytes);
      }
      EXPECT_EQ(AllContexts(kProvisionedCtx), PutContexts(rails[rank]));
      ExpectWaitMemOps(rails[rank], /*persistent=*/false);
    }
  }
}

TEST_F(HierCollLaunchMicrotest, AlltoAll_FourChunkPeers_EachPeersChunksSpreadAcrossEveryContext) {
  const std::vector<RankRail> rails =
      Run(ncclFuncAlltoAll, /*nNodes=*/2, /*localRanks=*/4, 4 * HIER_COLL_MAX_CHUNK_SIZE, /*persistent=*/false);

  EXPECT_EQ(PutCounts(rails), WaitCounts(rails));
  for (size_t rank = 0; rank < rails.size(); ++rank) {
    std::map<int, std::set<int>> peerContexts;
    for (const Put& put : rails[rank].puts) {
      EXPECT_EQ(HIER_COLL_MAX_CHUNK_SIZE, put.bytes) << "rank " << rank;
      peerContexts[put.peer].insert(put.ctx);
    }
    ASSERT_EQ(4u, peerContexts.size()) << "rank " << rank;
    for (const auto& [peer, contexts] : peerContexts) {
      EXPECT_EQ(AllContexts(kProvisionedCtx), contexts) << "rank " << rank << " peer " << peer;
    }
  }
}

TEST_F(HierCollLaunchMicrotest, AlltoAll_Persistent_KeepsEveryContextAndStartsEveryWaitBeforeTheFirstDone) {
  const std::vector<RankRail> rails =
      Run(ncclFuncAlltoAll, /*nNodes=*/2, /*localRanks=*/4, kSmall, /*persistent=*/true);

  EXPECT_EQ(PutCounts(rails), WaitCounts(rails));
  for (size_t rank = 0; rank < rails.size(); ++rank) {
    SCOPED_TRACE("rank " + std::to_string(rank));
    EXPECT_EQ(AllContexts(kProvisionedCtx), PutContexts(rails[rank]));
    EXPECT_EQ(static_cast<size_t>(kProvisionedCtx), rails[rank].waits.size());
    ExpectWaitMemOps(rails[rank], /*persistent=*/true);
  }
}

TEST_F(HierCollLaunchMicrotest, AlltoAllv_SparseRows_EveryRankKeepsTheGatheredContextCountAndFullWidth) {
  const int kNodes = 3;
  const int kLocalRanks = 3;
  const int kRanks = kNodes * kLocalRanks;
  // Only rank 0's row reaches the opt-in gate, so per-row context counts would differ. Each row skips one remote peer.
  SizeMatrix send(kRanks, std::vector<size_t>(kRanks));
  for (int src = 0; src < kRanks; ++src) {
    for (int dst = 0; dst < kRanks; ++dst) {
      send[src][dst] = dst == (src + 4) % kRanks ? 0 : (src == 0 ? kSmall : kSmall / 4);
    }
  }
  sizes_ = GatherSizes(send);
  param_ = ParamOverride({{"RMA_MULTI_CTX_THRESHOLD", kSmall / 2}});

  const std::vector<RankRail> rails = Run(ncclFuncAlltoAllv, kNodes, kLocalRanks, 0, /*persistent=*/false);

  EXPECT_EQ(PutCounts(rails), WaitCounts(rails));
  std::set<int> contexts;
  for (int rank = 0; rank < kRanks; ++rank) {
    SCOPED_TRACE("rank " + std::to_string(rank));
    std::map<int, size_t> expected;
    for (int peer = 0; peer < kRanks; ++peer) {
      if (peer / kLocalRanks != rank / kLocalRanks && send[rank][peer] > 0) {
        expected[peer] = send[rank][peer];
      }
    }
    std::map<int, size_t> sent;
    for (const Put& put : rails[rank].puts) {
      sent[put.peer] = put.bytes;
      contexts.insert(put.ctx);
    }
    EXPECT_EQ(expected.size(), rails[rank].puts.size()) << "one full-width put per remote peer";
    EXPECT_EQ(expected, sent);
    ExpectWaitMemOps(rails[rank], /*persistent=*/false);
  }
  EXPECT_EQ(AllContexts(kProvisionedCtx), contexts) << "capped at the remote rank count, not the node count";
}

TEST_F(HierCollLaunchMicrotest, AlltoAllv_FourChunkPeers_EachPeersChunksSpreadAcrossEveryContext) {
  const int kNodes = 2;
  const int kLocalRanks = 4;
  const int kRanks = kNodes * kLocalRanks;
  // Fake windows: only addresses are logged, so no peer buffer of this size is allocated.
  sizes_ = GatherSizes(SizeMatrix(kRanks, std::vector<size_t>(kRanks, 4 * HIER_COLL_MAX_CHUNK_SIZE)));

  const std::vector<RankRail> rails = Run(ncclFuncAlltoAllv, kNodes, kLocalRanks, 0, /*persistent=*/false);

  EXPECT_EQ(PutCounts(rails), WaitCounts(rails));
  for (int rank = 0; rank < kRanks; ++rank) {
    SCOPED_TRACE("rank " + std::to_string(rank));
    std::map<int, std::set<int>> peerContexts;
    for (const Put& put : rails[rank].puts) {
      EXPECT_EQ(HIER_COLL_MAX_CHUNK_SIZE, put.bytes);
      peerContexts[put.peer].insert(put.ctx);
    }
    EXPECT_EQ(static_cast<size_t>(4 * kLocalRanks), rails[rank].puts.size()) << "four chunks per remote peer";
    ASSERT_EQ(static_cast<size_t>(kLocalRanks), peerContexts.size());
    for (const auto& [peer, contexts] : peerContexts) {
      EXPECT_EQ(AllContexts(kProvisionedCtx), contexts) << "peer " << peer;
    }
    ExpectWaitMemOps(rails[rank], /*persistent=*/false);
  }
}

TEST_F(HierCollLaunchMicrotest, AlltoAllv_Persistent_KeepsOneContextAndStartsTheWaitBeforeItsDone) {
  const int kNodes = 2;
  const int kLocalRanks = 4;  // four remote peers would spread over every context without the capture gate
  const int kRanks = kNodes * kLocalRanks;
  sizes_ = GatherSizes(SizeMatrix(kRanks, std::vector<size_t>(kRanks, kSmall)));

  const std::vector<RankRail> rails = Run(ncclFuncAlltoAllv, kNodes, kLocalRanks, 0, /*persistent=*/true);

  EXPECT_EQ(PutCounts(rails), WaitCounts(rails));
  for (int rank = 0; rank < kRanks; ++rank) {
    SCOPED_TRACE("rank " + std::to_string(rank));
    EXPECT_EQ(static_cast<size_t>(kLocalRanks), rails[rank].puts.size()) << "one full-width put per remote peer";
    // One context pins the capture gate in ce_coll.cc (its "waits serially" note is stale); lifting it updates this.
    EXPECT_EQ(std::set<int>{0}, PutContexts(rails[rank]));
    EXPECT_EQ(1u, rails[rank].waits.size());
    ExpectWaitMemOps(rails[rank], /*persistent=*/true);
  }
}

TEST_F(HierCollLaunchMicrotest, AllGather_FiveNodes_RailPeersSpreadAcrossContextsAndEveryReceiverWaitsOnThem) {
  const int kNodes = 5;

  const std::vector<RankRail> rails = Run(ncclFuncAllGather, kNodes, /*localRanks=*/2, kSmall, /*persistent=*/false);

  EXPECT_EQ(PutCounts(rails), WaitCounts(rails));
  for (size_t rank = 0; rank < rails.size(); ++rank) {
    SCOPED_TRACE("rank " + std::to_string(rank));
    ASSERT_EQ(static_cast<size_t>(kNodes - 1), rails[rank].puts.size()) << "one full-width put per rail peer";
    for (const Put& put : rails[rank].puts) {
      EXPECT_EQ(kSmall, put.bytes);
    }
    EXPECT_EQ(AllContexts(kProvisionedCtx), PutContexts(rails[rank]));
    ExpectWaitMemOps(rails[rank], /*persistent=*/false);
  }
}

TEST_F(HierCollLaunchMicrotest, AllGather_TwoNodes_OneRailPeerKeepsItsChunksOnOneContext) {
  const std::vector<RankRail> rails =
      Run(ncclFuncAllGather, /*nNodes=*/2, /*localRanks=*/2, 4 * HIER_COLL_MAX_CHUNK_SIZE, /*persistent=*/false);

  EXPECT_EQ(PutCounts(rails), WaitCounts(rails));
  for (size_t rank = 0; rank < rails.size(); ++rank) {
    EXPECT_EQ(4u, rails[rank].puts.size()) << "rank " << rank;
    EXPECT_EQ(std::set<int>{0}, PutContexts(rails[rank])) << "rank " << rank;
  }
}

TEST_F(HierCollLaunchMicrotest, AllGather_Persistent_KeepsEveryContextAndStartsEveryWaitBeforeTheFirstDone) {
  const int kNodes = 5;

  const std::vector<RankRail> rails = Run(ncclFuncAllGather, kNodes, /*localRanks=*/2, kSmall, /*persistent=*/true);

  EXPECT_EQ(PutCounts(rails), WaitCounts(rails));
  for (size_t rank = 0; rank < rails.size(); ++rank) {
    SCOPED_TRACE("rank " + std::to_string(rank));
    EXPECT_EQ(AllContexts(kProvisionedCtx), PutContexts(rails[rank]));
    EXPECT_EQ(static_cast<size_t>(kNodes - 1), rails[rank].waits.size()) << "one wait per chunk";
    ExpectWaitMemOps(rails[rank], /*persistent=*/true);
  }
}

TEST_F(HierCollLaunchMicrotest, AllGatherRing_FourMiBPerRank_SpreadsUnlessPersistentAndStartsEveryRoundsWaitsFirst) {
  const int kNodes = 3;  // two ring rounds
  param_ = ParamOverride({{"HIER_CE_COLL_AG_RAIL_RING_ENABLE", 1}});

  for (bool persistent : {false, true}) {
    SCOPED_TRACE(persistent ? "persistent" : "non-persistent");
    const std::vector<RankRail> rails = Run(ncclFuncAllGather, kNodes, /*localRanks=*/2, 4 * kMiB, persistent);

    EXPECT_EQ(PutCounts(rails), WaitCounts(rails));
    for (size_t rank = 0; rank < rails.size(); ++rank) {
      SCOPED_TRACE("rank " + std::to_string(rank));
      if (persistent) {
        EXPECT_EQ(std::set<int>{0}, PutContexts(rails[rank])) << "the ring keeps one context under capture";
      } else {
        EXPECT_LT(1u, PutContexts(rails[rank]).size()) << "4 MiB per rank is the ring's multi-context gate";
      }
      ExpectWaitMemOps(rails[rank], persistent, /*rounds=*/kNodes - 1);
    }
  }
}

// 16 copies at intraBatchSyncFreq 2 form 8 rounds: 7 syncs between rounds, plus 1 under capture to keep the count even.
constexpr int kSyncedOps = 16;
constexpr uint32_t kSyncFreq = 2;
constexpr int kSyncRounds = kSyncedOps / kSyncFreq;

// Captured CE copies batch only with NCCL_CE_BATCH_CAPTURE_ENABLE and a capture-capable driver; else per-op copies.
class CeBatchCaptureMicrotest : public CeCollDoneEventMicrotest {
 protected:
  static constexpr int kMaxOps = 16;
  static constexpr int kDefaultOps = 3;
  static_assert(kSyncedOps <= kMaxOps, "the synced launches use more copies than the fixture holds");

  // Every hipMemcpyBatchAsync call in order: its copy count, then the destination and size of each copy.
  struct BatchCopies {
    std::vector<size_t> counts;
    std::vector<void*> dsts;
    std::vector<size_t> sizes;
  };

  uint8_t src_[kMaxOps] = {};
  uint8_t dst_[kMaxOps] = {};
  void* srcs_[kMaxOps] = {};
  void* dsts_[kMaxOps] = {};
  size_t sizes_[kMaxOps] = {};
  hipStream_t stream_ = launchStream_;  // nullptr is the legacy null stream
  int64_t captureEnable_ = -1;          // -1 leaves the param at its default
  int64_t batchAsyncEnable_ = 1;
  bool toggleBefore_ = false;
  BatchCopies batches_;
#ifdef CE_BATCH_ASYNC_SUPPORTED
  hipMemcpyAttributes attrs_[1] = {};
  size_t attrIdxs_[1] = {};
  ScopedHook<hipError_t(void**, void**, size_t*, size_t, hipMemcpyAttributes*, size_t*, size_t, size_t*, hipStream_t)>
      batchHook_{g_hipMemcpyBatchAsync, [this](void** dsts, void**, size_t* sizes, size_t count, hipMemcpyAttributes*,
                                               size_t*, size_t, size_t*, hipStream_t) {
        batches_.counts.push_back(count);
        for (size_t i = 0; i < count; ++i) {
          batches_.dsts.push_back(dsts[i]);
          batches_.sizes.push_back(sizes[i]);
        }
        return hipSuccess;
      }};
#endif
  ScopedHook<int64_t(const char*, int64_t)> paramHook_{g_loadParam, [this](const char* env, int64_t deft) -> int64_t {
    if (std::strcmp(env, "RCCL_CE_BATCH_ASYNC_ENABLE") == 0) {
      return batchAsyncEnable_;
    }
    if (captureEnable_ >= 0 && std::strcmp(env, "CE_BATCH_CAPTURE_ENABLE") == 0) {
      return captureEnable_;
    }
    return deft;
  }};

  void SetUp() override {
    CeCollDoneEventMicrotest::SetUp();
    for (int i = 0; i < kMaxOps; ++i) {
      srcs_[i] = &src_[i];
      dsts_[i] = &dst_[i];
      sizes_[i] = 1;
    }
    toggleBefore_ = comm_->ceColl.useCompletePtr;
  }
  void TearDown() override {
    ncclCudaDriverVersionCache = kDefaultCudaDriverVersion;
    CeCollDoneEventMicrotest::TearDown();
  }

  ncclResult_t LaunchOps(bool capturing, int driverVersion, int numOps = kDefaultOps, bool intraBatchSync = false) {
    comm_->planner.capturingGraph.graphId = capturing ? kCaptureGraphId : ULLONG_MAX;
    ncclCudaDriverVersionCache = driverVersion;
    ncclCeBatchOpsParams params = {};
    params.srcs = srcs_;
    params.dsts = dsts_;
    params.sizes = sizes_;
    params.numOps = numOps;
    params.intraBatchSync = intraBatchSync;
#ifdef CE_BATCH_ASYNC_SUPPORTED
    params.attrs = attrs_;
    params.attrIdxs = attrIdxs_;
#endif
    std::string log;
    return Run([&]() { return ncclCeLaunchBatchOps(comm_.get(), &params, stream_, &args_); }, &log);
  }
  ncclResult_t LaunchSyncedOps(bool capturing, int numOps = kSyncedOps) {
    comm_->ceColl.intraBatchSyncFreq = kSyncFreq;
    return LaunchOps(capturing, CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION, numOps, /*intraBatchSync=*/true);
  }

  uint32_t Barriers() const { return comm_->ceColl.ceSeqNum; }
  void ExpectToggleRestored() const {
    EXPECT_EQ(toggleBefore_, comm_->ceColl.useCompletePtr) << "an odd barrier count desyncs the next graph replay";
  }
};

// Cases that expect hipMemcpyBatchAsync calls, skipped where ce_coll.cc builds without the batch path.
class CeBatchCaptureBatchedMicrotest : public CeBatchCaptureMicrotest {
 protected:
  void SetUp() override {
    CeBatchCaptureMicrotest::SetUp();
#ifndef CE_BATCH_ASYNC_SUPPORTED
    GTEST_SKIP() << "hip_runtime_api.h has no hipMemcpyBatchAsync, so ce_coll.cc builds without the batch path";
#endif
  }
};

TEST_F(CeBatchCaptureMicrotest, Capturing_DefaultOff_FallsBackToPerOpCopies) {
  ASSERT_EQ(ncclSuccess, LaunchOps(/*capturing=*/true, CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION));
  EXPECT_TRUE(batches_.counts.empty());
  EXPECT_EQ(kDefaultOps, copies_);
}

TEST_F(CeBatchCaptureMicrotest, Capturing_OptedInOnBatchAsyncMinimumDriver_FallsBackToPerOpCopies) {
  captureEnable_ = 1;
  ASSERT_EQ(ncclSuccess, LaunchOps(/*capturing=*/true, kBatchAsyncDriverVersion));
  EXPECT_TRUE(batches_.counts.empty());
  EXPECT_EQ(kDefaultOps, copies_);
}

TEST_F(CeBatchCaptureMicrotest, Capturing_OptedInOneBelowTheCaptureMinimum_FallsBackToPerOpCopies) {
  captureEnable_ = 1;
  ASSERT_EQ(ncclSuccess, LaunchOps(/*capturing=*/true, CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION - 1));
  EXPECT_TRUE(batches_.counts.empty());
  EXPECT_EQ(kDefaultOps, copies_);
}

// No HIP driver captures batch copies yet, which CeBatchCaptureRma also expects; update both when one does.
TEST_F(CeBatchCaptureMicrotest, Capturing_OptedInBelowIntMax_FallsBackToPerOpCopies) {
  captureEnable_ = 1;
  ASSERT_EQ(ncclSuccess, LaunchOps(/*capturing=*/true, INT_MAX - 1));
  EXPECT_TRUE(batches_.counts.empty());
  EXPECT_EQ(kDefaultOps, copies_);
}

TEST_F(CeBatchCaptureMicrotest, NotCapturing_LegacyNullStream_FallsBackToPerOpCopies) {
  stream_ = nullptr;
  ASSERT_EQ(ncclSuccess, LaunchOps(/*capturing=*/false, CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION));
  EXPECT_TRUE(batches_.counts.empty());
  EXPECT_EQ(kDefaultOps, copies_);
}

TEST_F(CeBatchCaptureMicrotest, Capturing_OptedInOnLegacyNullStream_FallsBackToPerOpCopies) {
  stream_ = nullptr;
  captureEnable_ = 1;
  ASSERT_EQ(ncclSuccess, LaunchOps(/*capturing=*/true, CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION));
  EXPECT_TRUE(batches_.counts.empty());
  EXPECT_EQ(kDefaultOps, copies_);
}

TEST_F(CeBatchCaptureMicrotest, Capturing_OptedInWithBatchCopiesDisabled_FallsBackToPerOpCopiesWithEvenSyncs) {
  captureEnable_ = 1;
  batchAsyncEnable_ = 0;

  ASSERT_EQ(ncclSuccess, LaunchSyncedOps(/*capturing=*/true));

  EXPECT_TRUE(batches_.counts.empty());
  EXPECT_EQ(kSyncedOps, copies_);
  EXPECT_EQ(static_cast<uint32_t>(kSyncRounds), Barriers());
  ExpectToggleRestored();
}

TEST_F(CeBatchCaptureMicrotest, Capturing_IntraBatchSyncOddRounds_PerOpPathAddsNoEvenSync) {
  const int kOps = kSyncedOps - kSyncFreq;
  const uint32_t kRounds = kOps / kSyncFreq;  // odd, so the syncs between rounds are already even

  ASSERT_EQ(ncclSuccess, LaunchSyncedOps(/*capturing=*/true, kOps));

  EXPECT_TRUE(batches_.counts.empty());
  EXPECT_EQ(kOps, copies_);
  EXPECT_EQ(kRounds - 1, Barriers());
  ExpectToggleRestored();
}

TEST_F(CeBatchCaptureBatchedMicrotest, NotCapturing_UsesBatchCopy) {
  ASSERT_EQ(ncclSuccess, LaunchOps(/*capturing=*/false, CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION));
  EXPECT_EQ(std::vector<size_t>{kDefaultOps}, batches_.counts);
  EXPECT_EQ(0, copies_);
}

TEST_F(CeBatchCaptureBatchedMicrotest, Capturing_OptedInOnCapableDriver_BatchesEveryCopyOnce) {
  captureEnable_ = 1;

  ASSERT_EQ(ncclSuccess, LaunchOps(/*capturing=*/true, CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION));

  EXPECT_EQ(std::vector<size_t>{kDefaultOps}, batches_.counts) << "NCCL_CE_BATCH_CAPTURE_ENABLE=1 must batch copies";
  EXPECT_EQ(std::vector<void*>(dsts_, dsts_ + kDefaultOps), batches_.dsts);
  EXPECT_EQ(0, copies_);
}

TEST_F(CeBatchCaptureBatchedMicrotest, Capturing_OptedInWithIntraBatchSync_IssuesThePerOpPathsEvenSyncCount) {
  ASSERT_EQ(ncclSuccess, LaunchSyncedOps(/*capturing=*/true));
  ASSERT_EQ(kSyncedOps, copies_);
  EXPECT_EQ(static_cast<uint32_t>(kSyncRounds), Barriers());
  ExpectToggleRestored();
  copies_ = 0;
  captureEnable_ = 1;

  ASSERT_EQ(ncclSuccess, LaunchSyncedOps(/*capturing=*/true));

  EXPECT_EQ(static_cast<size_t>(kSyncRounds), batches_.counts.size());
  EXPECT_EQ(0, copies_);
  EXPECT_EQ(static_cast<uint32_t>(2 * kSyncRounds), Barriers()) << "the batch path must match the per-op count";
  ExpectToggleRestored();
}

TEST_F(CeBatchCaptureBatchedMicrotest, Capturing_OptedInIntraBatchSyncOddRounds_BatchPathAddsNoEvenSync) {
  captureEnable_ = 1;
  const int kOps = kSyncedOps - kSyncFreq;
  const uint32_t kRounds = kOps / kSyncFreq;  // odd, so the syncs between rounds are already even

  ASSERT_EQ(ncclSuccess, LaunchSyncedOps(/*capturing=*/true, kOps));

  EXPECT_EQ(kRounds, batches_.counts.size());
  EXPECT_EQ(0, copies_);
  EXPECT_EQ(kRounds - 1, Barriers());
  ExpectToggleRestored();
}

TEST_F(CeBatchCaptureBatchedMicrotest, Capturing_OptedInPartialLastRound_BatchesEveryCopyOnceInOrder) {
  const int kOps = kSyncedOps - 1;  // 8 rounds, the last one a single copy
  for (int i = 0; i < kOps; ++i) {
    sizes_[i] = i + 1;
  }
  captureEnable_ = 1;

  ASSERT_EQ(ncclSuccess, LaunchSyncedOps(/*capturing=*/true, kOps));

  EXPECT_EQ((std::vector<size_t>{2, 2, 2, 2, 2, 2, 2, 1}), batches_.counts);
  EXPECT_EQ(std::vector<void*>(dsts_, dsts_ + kOps), batches_.dsts);
  EXPECT_EQ(std::vector<size_t>(sizes_, sizes_ + kOps), batches_.sizes);
  EXPECT_EQ(static_cast<uint32_t>(kSyncRounds), Barriers());
  ExpectToggleRestored();
}

TEST_F(CeBatchCaptureBatchedMicrotest, NotCapturing_OptedInWithIntraBatchSync_SyncsOnlyBetweenBatches) {
  captureEnable_ = 1;

  ASSERT_EQ(ncclSuccess, LaunchSyncedOps(/*capturing=*/false));

  EXPECT_EQ(static_cast<size_t>(kSyncRounds), batches_.counts.size());
  EXPECT_EQ(0, copies_);
  EXPECT_EQ(static_cast<uint32_t>(kSyncRounds - 1), Barriers());
}

// Hierarchical CE AllGather rail algorithm selection (ncclHierCeAllGatherUseRing). Sizes are per rank; the
// rccl-tests size is that times nRanks, so 2 MiB per rank is 64/128/256 MiB total on 4/8/16 nodes of 8 GPUs.
class CeCollHierAgRailSelectMicrotest : public ::testing::Test {
 protected:
  int64_t enable_ = -1;
  int64_t threshold_ = -1;
  ScopedHook<int64_t(const char*, int64_t)> loadParam_{g_loadParam, [this](const char* env, int64_t deftVal) {
    if (std::strcmp(env, "HIER_CE_COLL_AG_RAIL_RING_ENABLE") == 0) return enable_;
    if (std::strcmp(env, "HIER_CE_COLL_AG_RAIL_RING_THRESHOLD") == 0) return threshold_;
    return deftVal;
  }};
};

TEST_F(CeCollHierAgRailSelectMicrotest, Auto_TwoNodes_IsDirectAtEverySize) {
  for (size_t bytes : {size_t(1024), 2 * kMiB, 128 * kMiB, 1024 * kMiB}) {
    EXPECT_FALSE(ncclHierCeAllGatherUseRing(/*nNodes=*/2, bytes)) << bytes;
  }
}

TEST_F(CeCollHierAgRailSelectMicrotest, Auto_ThreeOrMoreNodes_SwitchesToRingAtTwoMiBPerRank) {
  for (int nNodes : {3, 4, 8, 16, 32}) {
    EXPECT_FALSE(ncclHierCeAllGatherUseRing(nNodes, 1 * kMiB)) << nNodes;
    EXPECT_FALSE(ncclHierCeAllGatherUseRing(nNodes, 2 * kMiB - 1)) << nNodes;
    EXPECT_TRUE(ncclHierCeAllGatherUseRing(nNodes, 2 * kMiB)) << nNodes;
    EXPECT_TRUE(ncclHierCeAllGatherUseRing(nNodes, 128 * kMiB)) << nNodes;
  }
}

TEST_F(CeCollHierAgRailSelectMicrotest, Auto_ThresholdOverride_MovesTheCrossover) {
  threshold_ = 8 * kMiB;
  EXPECT_FALSE(ncclHierCeAllGatherUseRing(/*nNodes=*/8, 4 * kMiB));
  EXPECT_TRUE(ncclHierCeAllGatherUseRing(/*nNodes=*/8, 8 * kMiB));
  threshold_ = 0;
  EXPECT_TRUE(ncclHierCeAllGatherUseRing(/*nNodes=*/8, 1024));
  EXPECT_FALSE(ncclHierCeAllGatherUseRing(/*nNodes=*/2, 1024)) << "the threshold does not apply on two nodes";
}

TEST_F(CeCollHierAgRailSelectMicrotest, Forced_IgnoresNodesAndSize) {
  enable_ = 1;
  EXPECT_TRUE(ncclHierCeAllGatherUseRing(/*nNodes=*/2, 1024));
  EXPECT_TRUE(ncclHierCeAllGatherUseRing(/*nNodes=*/16, 1024));
  enable_ = 0;
  EXPECT_FALSE(ncclHierCeAllGatherUseRing(/*nNodes=*/16, 1024 * kMiB));
}

// Hierarchical CE AllGather ring fan-out: the scatter batch shape follows the running runtime, and the per-piece
// shape merges a round's arrived chunks into contiguous recvbuf pieces.
class CeCollHierAgRingScatterMicrotest : public ::testing::Test {
 protected:
  void TearDown() override {
    ncclHierCollFreeChunkPlan(&cw_);
    ncclHierCollFreeChunkPlan(&ccw_);
    ResetNcclStubs();
  }

  // Splits perRankBytes into cw and ccw halves the way ncclHierCeAllGatherRing does, chunked at maxChunk.
  void Plan(size_t perRankBytes, size_t maxChunk) {
    cwBytes_ = perRankBytes <= 1 ? perRankBytes : perRankBytes / 2;
    size_t ccwBytes = perRankBytes - cwBytes_;
    ASSERT_EQ(ncclSuccess, ncclHierCollBuildChunk(cwBytes_, 1, maxChunk, &cw_));
    if (ccwBytes > 0) ASSERT_EQ(ncclSuccess, ncclHierCollBuildChunk(ccwBytes, 1, maxChunk, &ccw_));
  }

  // Pieces for a round whose cw half comes from originCw and ccw half from originCcw.
  std::vector<ncclHierCeAgRingPiece> Pieces(size_t perRankBytes, int originCw, int originCcw) {
    ncclHierChunkPlan* plans[2] = {&cw_, &ccw_};
    uint8_t* bases[2] = {kRecv + originCw * perRankBytes, kRecv + originCcw * perRankBytes + cwBytes_};
    int nChunks = (cw_.chunkStart ? cw_.chunkStart[1] : 0) + (ccw_.chunkStart ? ccw_.chunkStart[1] : 0);
    std::vector<ncclHierCeAgRingPiece> pieces(nChunks);
    pieces.resize(ncclHierCeAgRingScatterPieces(plans, bases, pieces.data()));
    return pieces;
  }

  uint8_t* const kRecv = reinterpret_cast<uint8_t*>(kRecvBase);
  ncclHierChunkPlan cw_ = {};
  ncclHierChunkPlan ccw_ = {};
  size_t cwBytes_ = 0;
};

TEST_F(CeCollHierAgRingScatterMicrotest, SingleBatch_OnlyOnRuntimesThatCompleteMultiCopyBatches) {
  ncclCudaDriverVersionCache = 71726431;  // 7.17.26431 (TheRock 10.3.0a20261028) hangs on the multi-copy batch
  EXPECT_FALSE(ncclHierCeAgRingSingleScatterBatch());
  ncclCudaDriverVersionCache = ROCM_VER_7_18_26461 - 1;
  EXPECT_FALSE(ncclHierCeAgRingSingleScatterBatch());
  ncclCudaDriverVersionCache = ROCM_VER_7_18_26461;
  EXPECT_TRUE(ncclHierCeAgRingSingleScatterBatch());
  ncclCudaDriverVersionCache = ROCM_VER_7_12_0;
  EXPECT_FALSE(ncclHierCeAgRingSingleScatterBatch()) << "batch-capable runtimes before the fix stay per piece";
}

TEST_F(CeCollHierAgRingScatterMicrotest, SameOrigin_AdjacentHalvesMergeIntoOnePiece) {
  const size_t perRank = 24 * kMiB;
  Plan(perRank, 4 * kMiB);
  ASSERT_GT(cw_.chunkStart[1], 1) << "each half must span several chunks";

  const auto pieces = Pieces(perRank, /*originCw=*/1, /*originCcw=*/1);  // 2 nodes: both halves from one rank

  ASSERT_EQ(1u, pieces.size());
  EXPECT_EQ(kRecv + 1 * perRank, pieces[0].slot);
  EXPECT_EQ(perRank, pieces[0].bytes);
}

TEST_F(CeCollHierAgRingScatterMicrotest, DifferentOrigins_EachHalfIsItsOwnPiece) {
  const size_t perRank = 24 * kMiB;
  Plan(perRank, 4 * kMiB);

  const auto pieces = Pieces(perRank, /*originCw=*/2, /*originCcw=*/1);  // 3+ nodes: the halves are not adjacent

  ASSERT_EQ(2u, pieces.size());
  EXPECT_EQ(kRecv + 2 * perRank, pieces[0].slot);
  EXPECT_EQ(cwBytes_, pieces[0].bytes);
  EXPECT_EQ(kRecv + 1 * perRank + cwBytes_, pieces[1].slot);
  EXPECT_EQ(perRank - cwBytes_, pieces[1].bytes);
}

TEST_F(CeCollHierAgRingScatterMicrotest, SingleByte_OnlyTheCwHalfIsAPiece) {
  Plan(/*perRankBytes=*/1, 4 * kMiB);

  const auto pieces = Pieces(1, /*originCw=*/2, /*originCcw=*/1);

  ASSERT_EQ(1u, pieces.size());
  EXPECT_EQ(kRecv + 2, pieces[0].slot);
  EXPECT_EQ(1u, pieces[0].bytes);
}

struct CeBatchShape {
  const char* name;
  bool chunking;
  bool intraBatchSync;
  size_t batches;  // hipMemcpyBatchAsync calls for the two copies CeCollBatchOpsMicrotest::Launch issues
};

// Both copies fit one intra-batch sync round; the 20 MiB one spans three 8 MiB chunks.
constexpr CeBatchShape kCeBatchShapes[] = {
    {"single batch", false, false, 1},
    {"intra-batch sync", false, true, 1},
    {"round-robin chunks", true, false, 3},
};

// Every copy of a batch launch shares attrs[0]. NCCL_CE_INTRA_GPU_MEMCPY_ENABLE (default 1) asks the runtime to
// overlap the copies with compute.
// NCCL_CE_INTRA_GPU_MEMCPY_ENABLE=0 drops only the overlap flag from the shared attrs[0]; copies stay stream-ordered.
class CeCollBatchOpsMicrotest : public ::testing::Test {
 protected:
  struct Batch {
    size_t numAttrs;
    size_t attrIdx;
    bool streamOrdered;
    bool prefersOverlap;
  };

  void SetUp() override {
    ResetFakes();
#ifndef CE_BATCH_ASYNC_SUPPORTED
    GTEST_SKIP() << "hip_runtime_api.h has no hipMemcpyBatchAsync, so ce_coll.cc builds without the batch path";
#else
    ncclCudaDriverVersionCache = kBatchAsyncDriverVersion;
    g_loadParam = [this](const char* env, int64_t deftVal) -> int64_t {
      if (intraGpuMemcpyEnable_ >= 0 && std::strcmp(env, "CE_INTRA_GPU_MEMCPY_ENABLE") == 0) {
        return intraGpuMemcpyEnable_;
      }
      return deftVal;
    };
    g_hipMemcpyBatchAsync = [this](void**, void**, size_t*, size_t, hipMemcpyAttributes* attrs, size_t* attrIdxs,
                                   size_t numAttrs, size_t*, hipStream_t) {
      batches_.push_back({numAttrs, attrIdxs[0], attrs[0].srcAccessOrder == hipMemcpySrcAccessOrderStream,
                          (attrs[0].flags & hipMemcpyFlagPreferOverlapWithCompute) != 0});
      return hipSuccess;
    };
#endif
  }
  void TearDown() override { ResetFakes(); }

  static void ResetFakes() {
    ResetHipFakes();
    ResetNcclFakes();
    ResetNcclStubs();
  }

  // Launches a self copy and a peer copy from one rank, outside graph capture, and returns each batch call's attrs.
  std::vector<Batch> Launch(const CeBatchShape& shape) {
    auto comm = std::make_unique<ncclComm>();
    comm->nRanks = 2;
    comm->planner.capturingGraph.graphId = ULLONG_MAX;
    comm->ceColl.intraBatchSyncFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
    ncclCeBatchOpsParams params = {};
    if (ncclCeInitBatchOpsParams(&params, comm->nRanks) != ncclSuccess) {
      ADD_FAILURE() << "ncclCeInitBatchOpsParams failed";
      return {};
    }
    params.srcs[0] = reinterpret_cast<void*>(kSendBase);
    params.dsts[0] = reinterpret_cast<void*>(kRecvBase);
    params.sizes[0] = 20 * kMiB;
    params.srcs[1] = reinterpret_cast<void*>(kSendBase + params.sizes[0]);
    params.dsts[1] = reinterpret_cast<void*>(kPeerWindowBase + kPeerWindowStride);
    params.sizes[1] = 4 * kMiB;
    params.numOps = 2;
    params.chunking = shape.chunking;
    params.intraBatchSync = shape.intraBatchSync;
    ncclCeCollArgs args = {};
    args.func = ncclFuncAllGather;

    batches_.clear();
    EXPECT_EQ(ncclSuccess, ncclCeLaunchBatchOps(comm.get(), &params, reinterpret_cast<hipStream_t>(0x5717), &args));
    ncclCeFreeBatchOpsParams(&params);
    return batches_;
  }

  int64_t intraGpuMemcpyEnable_ = -1;  // -1 leaves the param at its default
  std::vector<Batch> batches_;
};

TEST_F(CeCollBatchOpsMicrotest, IntraGpuMemcpyByDefault_EveryBatchPrefersOverlapWithCompute) {
  for (const CeBatchShape& shape : kCeBatchShapes) {
    SCOPED_TRACE(shape.name);

    const std::vector<Batch> batches = Launch(shape);

    ASSERT_EQ(shape.batches, batches.size());
    for (const Batch& batch : batches) {
      EXPECT_EQ(1u, batch.numAttrs);
      EXPECT_EQ(0u, batch.attrIdx);
      EXPECT_TRUE(batch.streamOrdered);
      EXPECT_TRUE(batch.prefersOverlap);
    }
  }
}

TEST_F(CeCollBatchOpsMicrotest, IntraGpuMemcpyDisabled_NoBatchPrefersOverlapWithCompute) {
  intraGpuMemcpyEnable_ = 0;
  for (const CeBatchShape& shape : kCeBatchShapes) {
    SCOPED_TRACE(shape.name);

    const std::vector<Batch> batches = Launch(shape);

    ASSERT_EQ(shape.batches, batches.size());
    for (const Batch& batch : batches) {
      EXPECT_EQ(1u, batch.numAttrs);
      EXPECT_EQ(0u, batch.attrIdx);
      EXPECT_TRUE(batch.streamOrdered);
      EXPECT_FALSE(batch.prefersOverlap);
    }
  }
}

// A multi-node comm that passes every other hierarchical CE term, so only the windows' RMA handles decide.
class HierCeAvailableMicrotest : public ::testing::Test {
 protected:
  std::unique_ptr<ncclComm> comm_;
  ncclDevrWindow send_{};
  ncclDevrWindow recv_{};
  int handle_ = 0;

  void SetUp() override {
    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = 16;
    comm_->nNodes = 2;
    comm_->maxLocalRanks = 8;
    comm_->symmetricSupport = 1;
    comm_->hostRmaSupport = true;
    comm_->rmaBaseStride = 1;
    ncclCudaDriverVersionCache = ROCM_VER_7_12_0;
    g_devrIsOneLsaTeamValue = false;
  }
  void TearDown() override {
    ncclCudaDriverVersionCache = kDefaultCudaDriverVersion;
    g_devrIsOneLsaTeamValue = true;
  }
  bool Available() {
    return ncclHierCeAvailable(comm_.get(), ncclFuncAllGather, ncclDevSum, ncclFloat32, ncclSymSendRegRecvReg, &send_,
                               &recv_);
  }
};

// A window whose RMA registration was skipped falls back instead of failing the put at launch.
TEST_F(HierCeAvailableMicrotest, WindowWithoutRmaRegistration_FallsBack) {
  std::map<ncclDevrWindow*, void*> handles{{&send_, &handle_}, {&recv_, &handle_}};
  ScopedHook<void*(ncclDevrWindow*, int)> rmaWin{g_devrGetRmaWin, [&](ncclDevrWindow* win, int ctx) -> void* {
                                                   EXPECT_EQ(0, ctx);
                                                   return handles[win];
                                                 }};
  EXPECT_TRUE(Available());
  handles[&recv_] = nullptr;
  EXPECT_FALSE(Available()) << "receive window";
  handles[&recv_] = &handle_;
  handles[&send_] = nullptr;
  EXPECT_FALSE(Available()) << "send window";
}

// ---------------------------------------------------------------------------
// Captured CE batch copies (ce_coll.cc:94, :117)
//
// ncclCeLaunchBatchOps only sets batchUnderCapture when NCCL_CE_BATCH_CAPTURE_ENABLE
// opts in AND the driver reaches CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION. Both
// gates are shut on AMD: the param is opt-in and the driver bar is INT_MAX, because
// hipMemcpyBatchAsync captures correctly in no HIP release yet. Lowering the bar is
// the whole of the change that would turn the path on, and it is one token wide.
// ---------------------------------------------------------------------------
class CeBatchCaptureGateMicrotest : public ::testing::Test {
 protected:
  void SetUp() override { ResetNcclFakes(); }
  void TearDown() override { ResetNcclFakes(); }
};

TEST_F(CeBatchCaptureGateMicrotest, CapturedBatchCopiesAreOptInAndNoHipDriverClearsTheBar) {
  EXPECT_EQ(0, ncclParamCeBatchCaptureEnable()) << "captured batch copies must stay opt-in";
  EXPECT_EQ(INT_MAX, CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION);
  // The newest HIP milestones rocmwrap.h names are the most capable runtimes RCCL knows about, and
  // the batch-capture bar still rejects every one of them.
  for (int driverVersion : {ROCM_VER_7_12_0, ROCM_VER_7_12_60540, ROCM_VER_7_18_26461}) {
    EXPECT_LT(driverVersion, CE_COLL_MEMCPY_BATCH_CAPTURE_DRIVER_VERSION) << driverVersion;
  }
}

#ifdef CE_BATCH_ASYNC_SUPPORTED
// The behaviour behind the two gates above: what ncclCeLaunchBatchOps actually issues under graph
// capture. Both arms are reachable here because the driver version is a test seam, so the
// batchUnderCapture = true arm is covered even though no shipping HIP driver clears the bar.
//
// This whole block needs hipMemcpyBatchAsync in hip_runtime_api.h (CMake probes for it and defines
// CE_BATCH_ASYNC_SUPPORTED). On a ROCm without it the batch path is not compiled into ce_coll.cc at
// all and there is nothing here to test; the block then compiles to nothing and starts running by
// itself once the suite is built on a ROCm that has the symbol.
//
// Deliberately no assertion on the "NCCL_CE_BATCH_CAPTURE_ENABLE ignored" INFO: it is behind a
// process-once `reported` flag, so whether it appears depends on test order.
class CapturedCeBatchMicrotest : public ::testing::Test {
 protected:
  struct Counts {
    size_t batchCopies;  // copies issued through hipMemcpyBatchAsync
    int perOpCopies;     // hipMemcpyAsync calls
  };

  void SetUp() override { Reset(); }
  void TearDown() override { Reset(); }
  static void Reset() {
    ResetHipFakes();
    ResetNcclFakes();
    ResetNcclStubs();
  }

  // Two copies on a non-legacy stream while the planner reports an active capture.
  Counts Launch(int64_t captureEnable, int64_t batchAsyncEnable, int driverVersion) {
    Reset();
    ncclCudaDriverVersionCache = driverVersion;
    g_loadParam = [captureEnable, batchAsyncEnable](const char* env, int64_t deft) -> int64_t {
      if (std::strcmp(env, "CE_BATCH_CAPTURE_ENABLE") == 0) return captureEnable;
      if (std::strcmp(env, "RCCL_CE_BATCH_ASYNC_ENABLE") == 0) return batchAsyncEnable;
      return deft;
    };
    size_t batchCopies = 0;
    g_hipMemcpyBatchAsync = [&batchCopies](void**, void**, size_t*, size_t count, hipMemcpyAttributes*, size_t*,
                                           size_t, size_t*, hipStream_t) {
      batchCopies += count;
      return hipSuccess;
    };
    // The default per-op copy fake is fail-loud; the fallback arms need it to succeed so the
    // launch reaches the end and every copy is counted. g_hipMemcpyAsyncCalls is bumped by the
    // wrapper before this hook runs, so the count is unaffected by installing it.
    g_hipMemcpyAsync = [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; };

    auto comm = std::make_unique<ncclComm>();
    comm->nRanks = 2;
    comm->planner.capturingGraph.graphId = kCaptureGraphId;  // capturing
    comm->ceColl.intraBatchSyncFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;

    ncclCeBatchOpsParams params = {};
    EXPECT_EQ(ncclSuccess, ncclCeInitBatchOpsParams(&params, comm->nRanks));
    params.srcs[0] = reinterpret_cast<void*>(kSendBase);
    params.dsts[0] = reinterpret_cast<void*>(kRecvBase);
    params.sizes[0] = 4 * kMiB;
    params.srcs[1] = reinterpret_cast<void*>(kSendBase + params.sizes[0]);
    params.dsts[1] = reinterpret_cast<void*>(kPeerWindowBase + kPeerWindowStride);
    params.sizes[1] = 4 * kMiB;
    params.numOps = 2;
    ncclCeCollArgs args = {};
    args.func = ncclFuncAllGather;

    EXPECT_EQ(ncclSuccess,
              ncclCeLaunchBatchOps(comm.get(), &params, reinterpret_cast<hipStream_t>(0x5717), &args));
    ncclCeFreeBatchOpsParams(&params);
    return Counts{batchCopies, g_hipMemcpyAsyncCalls};
  }
};

// The opt-in arm, reachable only because the driver version is a seam. If the bar is ever lowered to a
// real HIP version this is the behaviour that starts happening on hardware.
TEST_F(CapturedCeBatchMicrotest, OptedInWithAQualifyingDriver_CapturesBatchCopies) {
  const Counts c = Launch(/*captureEnable=*/1, /*batchAsyncEnable=*/1, /*driverVersion=*/INT_MAX);
  EXPECT_EQ(2u, c.batchCopies) << "both copies must go through hipMemcpyBatchAsync under capture";
  EXPECT_EQ(0, c.perOpCopies);
}

// The arm every shipping HIP driver actually takes: opted in, but the driver is below the bar, so the
// launch falls back to per-op copies rather than capturing a batch the runtime cannot capture.
TEST_F(CapturedCeBatchMicrotest, OptedInButDriverBelowTheBar_FallsBackToPerOpCopies) {
  const Counts c = Launch(/*captureEnable=*/1, /*batchAsyncEnable=*/1, /*driverVersion=*/ROCM_VER_7_18_26461);
  EXPECT_EQ(0u, c.batchCopies);
  EXPECT_EQ(2, c.perOpCopies);
}

// The default. A qualifying driver is not enough on its own: without the opt-in the captured launch
// still takes the per-op path.
TEST_F(CapturedCeBatchMicrotest, NotOptedIn_FallsBackEvenWithAQualifyingDriver) {
  const Counts c = Launch(/*captureEnable=*/0, /*batchAsyncEnable=*/1, /*driverVersion=*/INT_MAX);
  EXPECT_EQ(0u, c.batchCopies);
  EXPECT_EQ(2, c.perOpCopies);
}
#endif  // CE_BATCH_ASYNC_SUPPORTED

}  // namespace
