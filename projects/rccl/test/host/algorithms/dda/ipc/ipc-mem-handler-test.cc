/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only tests for src/algorithms/dda/ipc/ipc_mem_handler.cc.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <hip/hip_runtime.h>

#include "ScopedHook.h"
#include "fakes/bootstrap_stubs.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"

#include DDA_IPC_MEM_HANDLER_CC_PATH

namespace {

constexpr int kNRanks = 4;
constexpr int kRank = 1;
void* const kBootstrap = reinterpret_cast<void*>(0xB007);
void* const kSelfPtr = reinterpret_cast<void*>(0x5E1F000);

// Every rank but kRank.
std::vector<int> PeerRanks() {
  std::vector<int> peers;
  for (int r = 0; r < kNRanks; ++r) {
    if (r != kRank) peers.push_back(r);
  }
  return peers;
}

// Each rank's handle carries its rank in the first byte, so an open names the peer it maps.
constexpr int kHandleTag = 0x40;
hipIpcMemHandle_t HandleFor(int rank) {
  hipIpcMemHandle_t handle;
  std::memset(&handle, 0, sizeof(handle));
  handle.reserved[0] = static_cast<char>(kHandleTag + rank);
  return handle;
}
hipIpcMemHandle_t ZeroHandle() {
  hipIpcMemHandle_t handle;
  std::memset(&handle, 0, sizeof(handle));
  return handle;
}
int RankOf(const hipIpcMemHandle_t& handle) { return handle.reserved[0] - kHandleTag; }
bool IsZeroHandle(const hipIpcMemHandle_t& handle) {
  return std::all_of(handle.reserved, handle.reserved + sizeof(handle.reserved),
                     [](char c) { return c == 0; });
}

void* PeerMapping(int rank) { return reinterpret_cast<void*>(0xA0000 + 0x1000 * rank); }

// A failing open may still write through its out parameter. Use a value no real
// mapping could carry, so a slot left holding it is visible in closePeerMappings().
void* const kFailedOpenPoison = reinterpret_cast<void*>(0xBAD0BAD0);

class IpcMemHandlerMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_hipIpcGetMemHandle = [](hipIpcMemHandle_t* handle, void* devPtr) {
      EXPECT_EQ(devPtr, kSelfPtr);
      *handle = HandleFor(kRank);
      return hipSuccess;
    };
    // Plays the other ranks: fills each peer slot with that peer's exported handle (a zeroed one when the peer
    // reports it could not export), and records what this rank put in its own slot.
    g_bootstrapAllGather = [this](void* state, void* allData, int size) {
      ++gathers_;
      gatherSize_ = size;
      EXPECT_EQ(state, kBootstrap);
      if (size != static_cast<int>(sizeof(hipIpcMemHandle_t))) {
        ADD_FAILURE() << "unexpected handle size " << size;
        return ncclInternalError;
      }
      auto* handles = static_cast<hipIpcMemHandle_t*>(allData);
      selfHandleAtGather_ = handles[kRank];
      for (int r : PeerRanks()) {
        handles[r] = peerExported_[static_cast<size_t>(r)] ? HandleFor(r) : ZeroHandle();
      }
      return ncclSuccess;
    };
    g_hipIpcOpenMemHandle = [this](void** devPtr, hipIpcMemHandle_t handle, unsigned flags) {
      EXPECT_EQ(flags, static_cast<unsigned>(hipIpcMemLazyEnablePeerAccess));
      if (IsZeroHandle(handle)) {
        // A rank that could not export publishes a zeroed handle; it can never name a mapping.
        ++openCallsOnZeroHandle_;
        *devPtr = nullptr;
        return hipErrorInvalidValue;
      }
      const int peer = RankOf(handle);
      opened_.push_back(peer);
      if (peer == failOpenOf_) {
        // Write the out parameter before failing: the handler must reset the
        // slot, or closePeerMappings() would mistake this poison for a mapping.
        *devPtr = kFailedOpenPoison;
        return hipErrorInvalidValue;
      }
      *devPtr = PeerMapping(peer);
      return hipSuccess;
    };
    g_hipIpcCloseMemHandle = [this](void* ptr) {
      closed_.push_back(ptr);
      return hipSuccess;
    };
  }

  void TearDown() override {
    handler_.reset();
    ResetBootstrapStubs();
    ResetHipFakes();
    ResetNcclFakes();
  }

  ncclIpcMemHandler* MakeHandler() {
    handler_ = std::make_unique<ncclIpcMemHandler>(kBootstrap, kRank, kNRanks);
    return handler_.get();
  }

  ncclIpcMemHandler* MakeRegisteredHandler() {
    ncclIpcMemHandler* h = MakeHandler();
    EXPECT_EQ(h->addSelfDeviceMemPtr(kSelfPtr), ncclSuccess);
    return h;
  }

  size_t ClosedCount(void* ptr) const { return static_cast<size_t>(std::count(closed_.begin(), closed_.end(), ptr)); }

  std::unique_ptr<ncclIpcMemHandler> handler_;
  std::vector<bool> peerExported_ = std::vector<bool>(kNRanks, true);
  int failOpenOf_ = -1;
  int gathers_ = 0;
  int gatherSize_ = 0;
  hipIpcMemHandle_t selfHandleAtGather_ = {};
  int openCallsOnZeroHandle_ = 0;
  std::vector<int> opened_;
  std::vector<void*> closed_;
};

// A rank with no local pointer still enters the all-gather; returning before it would leave every peer blocked
// there. It publishes a zeroed handle, which can never be a valid mapping, and fails after the exchange.
TEST_F(IpcMemHandlerMicrotest, AllRanksEnterTheExchangeWhenTheLocalPointerIsMissing) {
  ncclIpcMemHandler* h = MakeHandler();
  ScopedHook exportHook(g_hipIpcGetMemHandle, g_hipIpcGetMemHandle);  // count only

  EXPECT_EQ(h->exchangeMemPtrs(), ncclInvalidUsage);

  EXPECT_EQ(gathers_, 1);
  EXPECT_EQ(gatherSize_, static_cast<int>(sizeof(hipIpcMemHandle_t)));
  EXPECT_TRUE(IsZeroHandle(selfHandleAtGather_));
  EXPECT_EQ(exportHook.calls, 0);
  EXPECT_TRUE(opened_.empty());
}

// A failed handle export is published as a zeroed handle; the rank does not skip the all-gather, and fails
// after it.
TEST_F(IpcMemHandlerMicrotest, LocalExportFailureStillJoinsTheExchangeAndFailsAfterIt) {
  ncclIpcMemHandler* h = MakeRegisteredHandler();
  ScopedHook exportHook(g_hipIpcGetMemHandle, [](hipIpcMemHandle_t*, void*) { return hipErrorInvalidValue; });

  EXPECT_EQ(h->exchangeMemPtrs(), ncclSystemError);

  EXPECT_EQ(exportHook.calls, 1);
  EXPECT_EQ(gathers_, 1);
  EXPECT_TRUE(IsZeroHandle(selfHandleAtGather_));
  EXPECT_TRUE(opened_.empty());
}

// One peer could not export (the last rank, so the scan reaches it after the valid peers). Its zeroed handle
// cannot be opened, so this rank fails too instead of entering the collective with a missing peer.
TEST_F(IpcMemHandlerMicrotest, PeerReportsFailureEveryRankFails) {
  ncclIpcMemHandler* h = MakeRegisteredHandler();
  peerExported_[kNRanks - 1] = false;

  EXPECT_EQ(h->exchangeMemPtrs(), ncclUnhandledCudaError);

  EXPECT_EQ(gathers_, 1);
  EXPECT_FALSE(IsZeroHandle(selfHandleAtGather_));
  EXPECT_EQ(openCallsOnZeroHandle_, 1);
  EXPECT_EQ(opened_, (std::vector<int>{0, 2}));
  void* p = nullptr;
  EXPECT_EQ(h->getPeerDeviceMemPtr(0, &p), ncclInvalidUsage);
}

// Opening the last peer fails after peers 0 and 2 were mapped. The mappings opened so far stay for
// closePeerMappings(), which reaps a partial exchange as well as a full one, so nothing is leaked or
// double-closed and this rank's own pointer is never released.
TEST_F(IpcMemHandlerMicrotest, PartialOpenFailureLeavesOpenedPeersForClosePeerMappings) {
  ncclIpcMemHandler* h = MakeRegisteredHandler();
  failOpenOf_ = 3;

  EXPECT_EQ(h->exchangeMemPtrs(), ncclUnhandledCudaError);

  EXPECT_EQ(opened_, (std::vector<int>{0, 2, 3}));
  EXPECT_TRUE(closed_.empty());
  void* p = nullptr;
  EXPECT_EQ(h->getPeerDeviceMemPtr(0, &p), ncclInvalidUsage);

  EXPECT_EQ(h->closePeerMappings(), ncclSuccess);
  EXPECT_EQ(ClosedCount(PeerMapping(0)), 1u);
  EXPECT_EQ(ClosedCount(PeerMapping(2)), 1u);
  EXPECT_EQ(ClosedCount(kSelfPtr), 0u);
  // The failed open wrote kFailedOpenPoison through its out parameter. The
  // handler reset that slot, so closePeerMappings() never sees it; without the
  // reset, closed_ would also hold the poison and this count would be 3.
  EXPECT_EQ(ClosedCount(kFailedOpenPoison), 0u);
  EXPECT_EQ(closed_.size(), 2u);

  handler_.reset();

  EXPECT_EQ(closed_.size(), 2u);
}

// Every peer's handle is opened once, its mapping is what getPeerDeviceMemPtr returns, and the destructor closes
// each peer mapping exactly once and never this rank's own pointer.
TEST_F(IpcMemHandlerMicrotest, HealthyExchangeOpensEveryPeerAndPublishesPointers) {
  ncclIpcMemHandler* h = MakeRegisteredHandler();

  ASSERT_EQ(h->exchangeMemPtrs(), ncclSuccess);

  EXPECT_EQ(gathers_, 1);
  EXPECT_EQ(gatherSize_, static_cast<int>(sizeof(hipIpcMemHandle_t)));
  EXPECT_FALSE(IsZeroHandle(selfHandleAtGather_));
  EXPECT_EQ(RankOf(selfHandleAtGather_), kRank);
  EXPECT_EQ(openCallsOnZeroHandle_, 0);
  EXPECT_EQ(opened_, PeerRanks());
  void* p = nullptr;
  ASSERT_EQ(h->getPeerDeviceMemPtr(kRank, &p), ncclSuccess);
  EXPECT_EQ(p, kSelfPtr);
  for (int r : PeerRanks()) {
    p = nullptr;
    ASSERT_EQ(h->getPeerDeviceMemPtr(r, &p), ncclSuccess) << "peer " << r;
    EXPECT_EQ(p, PeerMapping(r)) << "peer " << r;
  }
  EXPECT_TRUE(closed_.empty());

  handler_.reset();

  for (int r : PeerRanks()) EXPECT_EQ(ClosedCount(PeerMapping(r)), 1u) << "peer " << r;
  EXPECT_EQ(ClosedCount(kSelfPtr), 0u);
  EXPECT_EQ(closed_.size(), static_cast<size_t>(kNRanks - 1));
}

}  // namespace
