/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only regression tests for ordered DDA IPC teardown.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include "ScopedHook.h"
#include "fakes/bootstrap_stubs.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/param_redirect.h"  // ipc_init.cu reads RCCL_DDA_IPC_BANKED_SCRATCH through g_loadParam

#include "bootstrap.h"
#include "comm.h"

#include DDA_IPC_MEM_HANDLER_CC_PATH
#include DDA_IPC_GPU_BARRIER_CU_PATH
#include DDA_IPC_INIT_CU_PATH

// Owned by src/init.cc, which this binary does not compile.
struct allocationTracker allocTracker[MAX_ALLOC_TRACK_NGPU] = {};

namespace {

constexpr int kRanks = nccl_dda_detail::kDdaNranks;
constexpr auto kRendezvousTimeout = std::chrono::seconds(3);

int64_t g_ddaEnable = 1;
thread_local int t_rank = -1;
int64_t g_addonDoneEventOrdering = 1;
size_t g_pushMinBytes = 0;
constexpr size_t kPushBytes = nccl_dda_detail::kDdaIpcPushBufferBytes;

class SimBootstrap {
public:
  struct Handle {
    SimBootstrap* sim;
    int rank;
  };

  SimBootstrap() {
    for (int rank = 0; rank < kRanks; ++rank) {
      handles_[rank] = Handle{this, rank};
    }
  }

  void* handle(int rank) { return &handles_[rank]; }

  ncclResult_t allGather(int rank, void* allData, int size) {
    std::unique_lock<std::mutex> lock(mu_);
    const int roundIndex = nextGather_[rank]++;
    GatherRound& round = gatherRounds_[roundIndex];
    if (round.size < 0) {
      round.size = size;
      round.data.assign(static_cast<size_t>(size) * kRanks, 0);
    } else if (round.size != size) {
      round.mismatch = true;
      ++desyncs;
    }
    if (!round.mismatch) {
      std::memcpy(round.data.data() + static_cast<size_t>(rank) * size,
                  static_cast<char*>(allData) + static_cast<size_t>(rank) * size, size);
    }
    ++round.arrived;
    cv_.notify_all();
    if (!cv_.wait_for(lock, kRendezvousTimeout, [&] { return round.arrived == kRanks; })) {
      ++timeouts;
      return ncclRemoteError;
    }
    if (round.mismatch) {
      return ncclInternalError;
    }
    if (roundIndex == failGatherRound) {
      return ncclRemoteError;
    }
    std::memcpy(allData, round.data.data(), static_cast<size_t>(size) * kRanks);
    return ncclSuccess;
  }

  ncclResult_t barrier(int rank, int nranks, int tag) {
    std::unique_lock<std::mutex> lock(mu_);
    const int roundIndex = nextBarrier_[rank]++;
    BarrierRound& round = barrierRounds_[roundIndex];
    if (round.nranks < 0) {
      round.nranks = nranks;
      round.tag = tag;
    } else if (round.nranks != nranks || round.tag != tag) {
      round.mismatch = true;
      ++desyncs;
    }
    ++round.arrived;
    ++barrierCalls;
    cv_.notify_all();
    if (!cv_.wait_for(lock, kRendezvousTimeout, [&] { return round.arrived == kRanks; })) {
      ++timeouts;
      return ncclRemoteError;
    }
    if (round.mismatch) {
      return ncclInternalError;
    }
    return ncclSuccess;
  }

  int timeouts = 0;
  int desyncs = 0;
  int barrierCalls = 0;
  int failGatherRound = -1;

private:
  struct GatherRound {
    int size = -1;
    int arrived = 0;
    bool mismatch = false;
    std::vector<char> data;
  };

  struct BarrierRound {
    int nranks = -1;
    int tag = -1;
    int arrived = 0;
    bool mismatch = false;
  };

  std::mutex mu_;
  std::condition_variable cv_;
  std::map<int, GatherRound> gatherRounds_;
  std::map<int, BarrierRound> barrierRounds_;
  int nextGather_[kRanks] = {};
  int nextBarrier_[kRanks] = {};
  Handle handles_[kRanks];
};

class DdaIpcLifecycleMicrotest : public ::testing::Test {
protected:
  void SetUp() override {
    g_ddaEnable = 1;
    g_addonDoneEventOrdering = 1;
    g_pushMinBytes = 0;
    std::memset(allocTracker, 0, sizeof(allocTracker));
    for (int rank = 0; rank < kRanks; ++rank) {
      peerInfo_[rank].rank = rank;
      peerInfo_[rank].cudaDev = rank;
      comms_[rank] = std::make_unique<ncclComm>();
      ncclComm* comm = comms_[rank].get();
      comm->rank = rank;
      comm->cudaDev = rank;
      comm->nRanks = kRanks;
      comm->nNodes = 1;
      comm->cudaDev = rank;
      comm->archName = archName_;
      comm->peerInfo = peerInfo_;
      comm->bootstrap = bootstrap_.handle(rank);
      comm->abortFlag = &abortFlags_[rank];
    }
  }

  void TearDown() override {
    bool resourcesRemain = false;
    for (const auto& comm : comms_) {
      resourcesRemain |= comm->ddaIpcMemHandler != nullptr || comm->ddaIpcBarrierState != nullptr ||
                         comm->ddaScratch != nullptr;
    }
    if (resourcesRemain) {
      finalizeDdaIpcSerially();
    }
  }

  void* allocate(size_t requested) {
    const bool standIn = requested == DDA_IPC_BUFFER_SIZE || requested == kPushBytes;
    const size_t bytes = standIn ? 64 : std::max<size_t>(requested, 64);
    void* ptr = std::malloc(bytes);
    std::lock_guard<std::mutex> lock(memoryMu_);
    liveAllocations_.insert(ptr);
    return ptr;
  }

  void initializeDdaIpcForAllRanks() {
    std::vector<std::thread> threads;
    for (int rank = 0; rank < kRanks; ++rank) {
      threads.emplace_back([this, rank] {
        t_rank = rank;
        initResults_[rank] = ncclDdaIpcCommInit(comms_[rank].get());
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
  }

  void closeDdaIpcPeerMappingsForAllRanks() {
    std::vector<std::thread> threads;
    for (int rank = 0; rank < kRanks; ++rank) {
      threads.emplace_back(
        [this, rank] { closeResults_[rank] = ncclDdaIpcCommClosePeerMappings(comms_[rank].get()); });
    }
    for (auto& thread : threads) {
      thread.join();
    }
  }

  void finalizeDdaIpcSerially() {
    for (int rank = 0; rank < kRanks; ++rank) {
      finiResults_[rank] = ncclDdaIpcCommFini(comms_[rank].get());
    }
  }

  int openMappingCount() {
    std::lock_guard<std::mutex> lock(memoryMu_);
    int count = 0;
    for (const auto& entry : openMappings_) {
      count += entry.second;
    }
    return count;
  }

  enum class Fail {
    kNone,
    kScratchAlloc,
    kScratchExport,
    kScratchOpen,
    kPeerTableAlloc,
    kMailboxAlloc,
    kMailboxExport,
    kMailboxOpen,
    kMailboxZero,
    kBarrierControlAlloc,
    kBarrierControlZero,
    kZeroFillSync,
    kPushAlloc
  };
  static constexpr int kFailRank = 3;
  bool failsHere(Fail failure) const { return fail_ == failure && t_rank == kFailRank; }

  void expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail fail) {
    fail_ = fail;
    delayCloseRank_ = kFailRank;
    initializeDdaIpcForAllRanks();
    EXPECT_EQ(0, bootstrap_.timeouts);
    EXPECT_EQ(0, bootstrap_.desyncs);
    for (int rank = 0; rank < kRanks; ++rank) {
      EXPECT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaIpcMemHandler) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaIpcBarrierState) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaPeerPtrsDev) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaPeerPtrsHost) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaLLEpochDev) << "rank " << rank;
      EXPECT_EQ(0u, allocTracker[rank].totalAlloc) << "rank " << rank;
      EXPECT_EQ(0u, allocTracker[rank].totalAllocSize) << "rank " << rank;
    }
    EXPECT_EQ(0, earlyFrees_);
    EXPECT_EQ(0, importsOfFreedAllocations_);
    EXPECT_EQ(0, openMappingCount());
    EXPECT_TRUE(liveAllocations_.empty());
    EXPECT_EQ(0, unsyncedFillsAtGather_);
  }

  // The control-word fill fails after both exports, so every rank cleans up with its scratch and mailbox exported.
  void expectUnconfirmedCleanupRetainsExports(int expectedOpenMappings) {
    fail_ = Fail::kBarrierControlZero;
    initializeDdaIpcForAllRanks();
    EXPECT_EQ(0, bootstrap_.timeouts);
    EXPECT_EQ(0, bootstrap_.desyncs);
    EXPECT_EQ(0, earlyFrees_);
    EXPECT_EQ(0, importsOfFreedAllocations_);
    EXPECT_EQ(expectedOpenMappings, openMappingCount());
    EXPECT_EQ(2u * kRanks, liveAllocations_.size());
    for (int rank = 0; rank < kRanks; ++rank) {
      EXPECT_EQ(ncclSystemError, initResults_[rank]) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaIpcMemHandler) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaIpcBarrierState) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaPeerPtrsDev) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaPeerPtrsHost) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaLLEpochDev) << "rank " << rank;
      EXPECT_EQ(1u, allocTracker[rank].totalAlloc) << "rank " << rank;
    }
    openMappings_.clear();
    for (void* allocation : liveAllocations_) {
      std::free(allocation);
    }
    liveAllocations_.clear();
  }

  Fail fail_ = Fail::kNone;
  char archName_[8] = "gfx942";
  uint32_t abortFlags_[kRanks] = {};
  ncclPeerInfo peerInfo_[kRanks] = {};
  std::unique_ptr<ncclComm> comms_[kRanks];
  ncclResult_t initResults_[kRanks] = {};
  ncclResult_t closeResults_[kRanks] = {};
  ncclResult_t finiResults_[kRanks] = {};
  SimBootstrap bootstrap_;

  std::mutex memoryMu_;
  std::set<void*> liveAllocations_;
  std::set<void*> scratchAllocations_;
  std::map<void*, int> openMappings_;
  int earlyFrees_ = 0;
  std::map<void*, size_t> zeroFills_;
  // Fake zero-fill streams: creating rank, flags, and fills not yet synced.
  struct FakeStream {
    int rank;
    unsigned flags;
    int pendingFills;
  };
  std::map<hipStream_t, FakeStream> streams_;
  uintptr_t nextStream_ = 0x5000;
  int streamDestroys_ = 0;
  int unsyncedFillsAtGather_ = 0;
  int importsOfFreedAllocations_ = 0;
  int scratchOpenCalls_ = 0;
  int mailboxOpenCalls_ = 0;
  int delayCloseRank_ = -1;
  std::atomic<bool> delayedClose_{false};
  bool keepFailedMappingOpen_ = false;
  int failScratchCloseRank_ = -1;
  int failedScratchCloses_ = 0;

  ScopedHook<ncclResult_t(void*, void*, int)> bootstrapAllGatherHook_{
    g_bootstrapAllGather, [this](void* state, void* allData, int size) {
    auto* handle = static_cast<SimBootstrap::Handle*>(state);
    {
      std::lock_guard<std::mutex> lock(memoryMu_);
      for (const auto& entry : streams_) {
        if (entry.second.rank == handle->rank) {
          unsyncedFillsAtGather_ += entry.second.pendingFills;
        }
      }
    }
    return handle->sim->allGather(handle->rank, allData, size);
  }};
  ScopedHook<ncclResult_t(void*, int, int, int)> bootstrapBarrierHook_{
    g_bootstrapBarrier, [](void* state, int rank, int nranks, int tag) {
    auto* handle = static_cast<SimBootstrap::Handle*>(state);
    EXPECT_EQ(handle->rank, rank);
    return handle->sim->barrier(rank, nranks, tag);
  }};
  ScopedHook<hipError_t(int*, int, int)> p2pHook_{g_hipDeviceCanAccessPeer, [](int* canAccess, int, int) {
    *canAccess = 1;
    return hipSuccess;
  }};
  ScopedHook<hipError_t(void**, size_t, unsigned)> extMallocHook_{
    g_hipExtMallocWithFlags, [this](void** ptr, size_t size, unsigned) {
    const bool isScratch = size == DDA_IPC_BUFFER_SIZE;
    const bool isPush = size == kPushBytes;
    if ((isScratch && failsHere(Fail::kScratchAlloc)) || (isPush && failsHere(Fail::kPushAlloc)) ||
        (!isScratch && !isPush && failsHere(Fail::kMailboxAlloc)) ||
        (size == dda::common::kIpcBarrierCtlBytes && failsHere(Fail::kBarrierControlAlloc))) {
      *ptr = nullptr;
      return hipErrorOutOfMemory;
    }
    *ptr = allocate(size);
    if (isScratch && *ptr != nullptr) {
      std::lock_guard<std::mutex> lock(memoryMu_);
      scratchAllocations_.insert(*ptr);
    }
    return *ptr == nullptr ? hipErrorOutOfMemory : hipSuccess;
  }};
  ScopedHook<hipError_t(void**, size_t)> mallocHook_{g_hipMalloc, [this](void** ptr, size_t size) {
    if (failsHere(Fail::kPeerTableAlloc) && size == nccl_dda_detail::kDdaIpcPeerTableEntries * sizeof(void*)) {
      *ptr = nullptr;
      return hipErrorOutOfMemory;
    }
    *ptr = allocate(size);
    return *ptr == nullptr ? hipErrorOutOfMemory : hipSuccess;
  }};
  ScopedHook<hipError_t(void*)> freeHook_{g_hipFree, [this](void* ptr) {
    if (ptr == nullptr) {
      return hipSuccess;
    }
    {
      std::lock_guard<std::mutex> lock(memoryMu_);
      if (openMappings_[ptr] != 0) {
        ++earlyFrees_;
      }
      EXPECT_EQ(1u, liveAllocations_.erase(ptr));
    }
    std::free(ptr);
    return hipSuccess;
  }};
  // A null-stream fill is not ordered before a DDA kernel on a non-blocking stream.
  ScopedHook<hipError_t(void*, int, size_t)> memsetHook_{g_hipMemset, [](void*, int, size_t) {
    ADD_FAILURE() << "unexpected null-stream hipMemset";
    return hipErrorInvalidValue;
  }};
  // The mailbox and barrier control words are the only fills; the IPC scratch holds no LL lines or epoch cells.
  ScopedHook<hipError_t(void*, int, size_t, hipStream_t)> memsetAsyncHook_{
    g_hipMemsetAsync, [this](void* ptr, int, size_t bytes, hipStream_t stream) {
    EXPECT_NE(nullptr, ptr);
    if (failsHere(Fail::kMailboxZero) ||
        (bytes == dda::common::kIpcBarrierCtlBytes && failsHere(Fail::kBarrierControlZero))) {
      return hipErrorInvalidValue;
    }
    std::lock_guard<std::mutex> lock(memoryMu_);
    auto it = streams_.find(stream);
    if (it == streams_.end() || it->second.rank != t_rank || it->second.flags != hipStreamNonBlocking) {
      ADD_FAILURE() << "zero fill on a stream this rank did not create non-blocking";
      return hipErrorInvalidValue;
    }
    ++it->second.pendingFills;
    zeroFills_[ptr] = bytes;
    return hipSuccess;
  }};
  ScopedHook<hipError_t(hipStream_t*, unsigned)> streamCreateHook_{
    g_hipStreamCreateWithFlags, [this](hipStream_t* stream, unsigned flags) {
    std::lock_guard<std::mutex> lock(memoryMu_);
    *stream = reinterpret_cast<hipStream_t>(nextStream_++);
    streams_[*stream] = FakeStream{t_rank, flags, 0};
    return hipSuccess;
  }};
  // A failed sync still returns after the stream drains; the rank must then vote not ready.
  ScopedHook<hipError_t(hipStream_t)> streamSyncHook_{g_hipStreamSynchronize, [this](hipStream_t stream) {
    std::lock_guard<std::mutex> lock(memoryMu_);
    auto it = streams_.find(stream);
    EXPECT_NE(it, streams_.end());
    if (it != streams_.end()) {
      it->second.pendingFills = 0;
    }
    return failsHere(Fail::kZeroFillSync) ? hipErrorLaunchFailure : hipSuccess;
  }};
  ScopedHook<hipError_t(hipStream_t)> streamDestroyHook_{g_hipStreamDestroy, [this](hipStream_t) {
    std::lock_guard<std::mutex> lock(memoryMu_);
    ++streamDestroys_;
    return hipSuccess;
  }};
  ScopedHook<hipError_t(void*, const void*, size_t, hipMemcpyKind)> memcpyHook_{
    g_hipMemcpy, [](void* dst, const void* src, size_t bytes, hipMemcpyKind) {
    std::memcpy(dst, src, bytes);
    return hipSuccess;
  }};
  ScopedHook<hipError_t(hipIpcMemHandle_t*, void*)> exportHook_{
    g_hipIpcGetMemHandle, [this](hipIpcMemHandle_t* handle, void* ptr) {
    std::memset(handle, 0, sizeof(*handle));
    std::lock_guard<std::mutex> lock(memoryMu_);
    const bool isScratch = scratchAllocations_.count(ptr) != 0;
    if ((isScratch && failsHere(Fail::kScratchExport)) || (!isScratch && failsHere(Fail::kMailboxExport))) {
      return hipErrorInvalidValue;
    }
    std::memcpy(handle, &ptr, sizeof(ptr));
    return hipSuccess;
  }};
  ScopedHook<hipError_t(void**, hipIpcMemHandle_t, unsigned)> openHook_{
    g_hipIpcOpenMemHandle, [this](void** ptr, hipIpcMemHandle_t handle, unsigned) {
    std::memcpy(ptr, &handle, sizeof(*ptr));
    std::lock_guard<std::mutex> lock(memoryMu_);
    const bool isScratch = scratchAllocations_.count(*ptr) != 0;
    if ((isScratch && failsHere(Fail::kScratchOpen) && ++scratchOpenCalls_ == 2) ||
        (!isScratch && failsHere(Fail::kMailboxOpen) && ++mailboxOpenCalls_ == 2)) {
      *ptr = nullptr;
      return hipErrorInvalidValue;
    }
    if (liveAllocations_.count(*ptr) == 0) {
      ++importsOfFreedAllocations_;
    }
    ++openMappings_[*ptr];
    return hipSuccess;
  }};
  ScopedHook<hipError_t(void*)> closeHook_{g_hipIpcCloseMemHandle, [this](void* ptr) {
    if (delayCloseRank_ >= 0 && t_rank == delayCloseRank_ && !delayedClose_.exchange(true)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::lock_guard<std::mutex> lock(memoryMu_);
    const bool failScratchClose = t_rank == failScratchCloseRank_ && scratchAllocations_.count(ptr) != 0;
    if (failScratchClose) {
      ++failedScratchCloses_;
    }
    const bool failThisClose = failCloseCalls_.count(++closeCalls_) != 0 || failScratchClose;
    if (failThisClose && keepFailedMappingOpen_) {
      return hipErrorInvalidValue;
    }
    auto it = openMappings_.find(ptr);
    EXPECT_NE(it, openMappings_.end());
    if (it != openMappings_.end()) {
      EXPECT_GT(it->second, 0);
      --it->second;
    }
    return failThisClose ? hipErrorInvalidValue : hipSuccess;
  }};

  int closeCalls_ = 0;
  std::set<int> failCloseCalls_;
};

TEST_F(DdaIpcLifecycleMicrotest, NormalDestroyClosesPeerMappingsBeforeSerialCommFree) {
  initializeDdaIpcForAllRanks();
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;
    ASSERT_NE(nullptr, comms_[rank]->ddaIpcMemHandler) << "rank " << rank;
    ASSERT_NE(nullptr, comms_[rank]->ddaIpcBarrierState) << "rank " << rank;
  }
  EXPECT_EQ(2 * kRanks * (kRanks - 1), openMappingCount());
  // Every rank's barrier zero-fills its control words (bank counters, barrier epochs) and keeps them live past init.
  for (int rank = 0; rank < kRanks; ++rank) {
    const auto& ctlBuf = comms_[rank]->ddaIpcBarrierState->resources->barrierCtlBuf;
    ASSERT_NE(nullptr, ctlBuf) << "rank " << rank;
    EXPECT_EQ(dda::common::kIpcBarrierCtlBytes, zeroFills_[ctlBuf->get()]) << "rank " << rank;
    EXPECT_EQ(1u, liveAllocations_.count(ctlBuf->get())) << "rank " << rank;
  }

  // commDestroySync runs concurrently per local rank and closes mappings.
  closeDdaIpcPeerMappingsForAllRanks();
  EXPECT_EQ(0, openMappingCount());
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, closeResults_[rank]) << "rank " << rank;
  }

  // commReclaim subsequently calls commFree serially for every local rank.
  // This must neither block nor free an allocation that a peer still maps.
  finalizeDdaIpcSerially();
  EXPECT_EQ(0, bootstrap_.timeouts);
  EXPECT_EQ(0, bootstrap_.desyncs);
  EXPECT_EQ(0, bootstrap_.barrierCalls);
  EXPECT_EQ(0, earlyFrees_);
  EXPECT_TRUE(liveAllocations_.empty());
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, finiResults_[rank]) << "rank " << rank;
  }
}

// The scratch is counted on its own device while the comm holds it, and fini takes it back.
TEST_F(DdaIpcLifecycleMicrotest, ScratchIsCountedOnItsDeviceUntilFini) {
  initializeDdaIpcForAllRanks();
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;
    ASSERT_NE(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    EXPECT_EQ(1u, allocTracker[rank].totalAlloc) << "rank " << rank;
    EXPECT_EQ(static_cast<uint64_t>(DDA_IPC_BUFFER_SIZE), allocTracker[rank].totalAllocSize) << "rank " << rank;
  }

  closeDdaIpcPeerMappingsForAllRanks();
  finalizeDdaIpcSerially();
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(0u, allocTracker[rank].totalAlloc) << "rank " << rank;
    EXPECT_EQ(0u, allocTracker[rank].totalAllocSize) << "rank " << rank;
  }
}

// A failure after the scratch is allocated frees it and takes its count back.
TEST_F(DdaIpcLifecycleMicrotest, InitFailureAfterScratchAllocReleasesTheCount) {
  // The device peer table is the only plain hipMalloc in init; fail it on every rank.
  ScopedHook<hipError_t(void**, size_t)> failPeerTable{g_hipMalloc, [](void** ptr, size_t) {
    *ptr = nullptr;
    return hipErrorOutOfMemory;
  }};

  initializeDdaIpcForAllRanks();
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;  // DDA IPC is optional
    EXPECT_EQ(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    EXPECT_EQ(0u, allocTracker[rank].totalAlloc) << "rank " << rank;
    EXPECT_EQ(0u, allocTracker[rank].totalAllocSize) << "rank " << rank;
  }
  EXPECT_TRUE(liveAllocations_.empty());
}

// The AllReduce push buffer is a third export: every peer maps it, destroy unmaps it, and fini frees it after.
TEST_F(DdaIpcLifecycleMicrotest, PushBufferIsMappedEverywhereAndUnmappedBeforeItIsFreed) {
  g_pushMinBytes = 16 * 1024;
  initializeDdaIpcForAllRanks();
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;
    ASSERT_NE(nullptr, comms_[rank]->ddaIpcBarrierState) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaIpcBarrierState->pushBuf) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaIpcBarrierState->pushPeerPtrsDev) << "rank " << rank;
    EXPECT_EQ(2u, allocTracker[rank].totalAlloc) << "rank " << rank;
    EXPECT_EQ(static_cast<uint64_t>(DDA_IPC_BUFFER_SIZE + kPushBytes), allocTracker[rank].totalAllocSize)
      << "rank " << rank;
  }
  EXPECT_EQ(3 * kRanks * (kRanks - 1), openMappingCount());

  closeDdaIpcPeerMappingsForAllRanks();
  EXPECT_EQ(0, openMappingCount());
  finalizeDdaIpcSerially();
  EXPECT_EQ(0, bootstrap_.timeouts);
  EXPECT_EQ(0, bootstrap_.desyncs);
  EXPECT_EQ(0, earlyFrees_);
  EXPECT_TRUE(liveAllocations_.empty());
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, finiResults_[rank]) << "rank " << rank;
    EXPECT_EQ(0u, allocTracker[rank].totalAlloc) << "rank " << rank;
  }
}

// One rank failing its push buffer turns the push tier off on every rank; the rest of DDA IPC stays up.
TEST_F(DdaIpcLifecycleMicrotest, PushBufferAllocFailureOnOneRankDisablesThePushTierEverywhere) {
  g_pushMinBytes = 16 * 1024;
  fail_ = Fail::kPushAlloc;
  initializeDdaIpcForAllRanks();
  EXPECT_EQ(0, bootstrap_.timeouts);
  EXPECT_EQ(0, bootstrap_.desyncs);
  EXPECT_EQ(0, earlyFrees_);
  EXPECT_EQ(0, importsOfFreedAllocations_);
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    ASSERT_NE(nullptr, comms_[rank]->ddaIpcBarrierState) << "rank " << rank;
    EXPECT_EQ(nullptr, comms_[rank]->ddaIpcBarrierState->pushBuf) << "rank " << rank;
    EXPECT_EQ(nullptr, comms_[rank]->ddaIpcBarrierState->pushPeerPtrsDev) << "rank " << rank;
    EXPECT_EQ(1u, allocTracker[rank].totalAlloc) << "rank " << rank;
  }
  // Only the scratch and mailbox mappings remain.
  EXPECT_EQ(2 * kRanks * (kRanks - 1), openMappingCount());
  closeDdaIpcPeerMappingsForAllRanks();
  finalizeDdaIpcSerially();
  EXPECT_EQ(0, earlyFrees_);
  EXPECT_TRUE(liveAllocations_.empty());
}

TEST_F(DdaIpcLifecycleMicrotest, ScratchAllocFailureOnOneRankSkipsDdaIpcWithoutHanging) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kScratchAlloc);
}

TEST_F(DdaIpcLifecycleMicrotest, ScratchExportFailureOnOneRankSkipsDdaIpcWithoutHanging) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kScratchExport);
}

TEST_F(DdaIpcLifecycleMicrotest, ScratchOpenFailureOnOneRankSkipsDdaIpcWithoutHanging) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kScratchOpen);
}

TEST_F(DdaIpcLifecycleMicrotest, MailboxAllocFailureOnOneRankSkipsDdaIpcWithoutHanging) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kMailboxAlloc);
}

TEST_F(DdaIpcLifecycleMicrotest, PeerTableAllocFailureOnOneRankClosesImportsBeforeFreeingExports) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kPeerTableAlloc);
}

TEST_F(DdaIpcLifecycleMicrotest, MailboxExportFailureOnOneRankClosesImportsBeforeFreeingExports) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kMailboxExport);
}

TEST_F(DdaIpcLifecycleMicrotest, PartialMailboxOpenFailureOnOneRankClosesImportsBeforeFreeingExports) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kMailboxOpen);
}

TEST_F(DdaIpcLifecycleMicrotest, MailboxZeroFailureOnOneRankClosesImportsBeforeFreeingExports) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kMailboxZero);
}

TEST_F(DdaIpcLifecycleMicrotest, BarrierControlAllocFailureOnOneRankClosesImportsBeforeFreeingExports) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kBarrierControlAlloc);
}

TEST_F(DdaIpcLifecycleMicrotest, BarrierControlZeroFailureOnOneRankClosesImportsBeforeFreeingExports) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kBarrierControlZero);
}

// A first DDA kernel on a non-blocking stream must see zeroed mailbox flags and barrier epochs, so both fills run on
// a private non-blocking stream that is synced before the ready gather lets any rank launch.
TEST_F(DdaIpcLifecycleMicrotest, ZeroFillsAreSyncedOnANonBlockingStreamBeforeTheReadyGather) {
  initializeDdaIpcForAllRanks();
  const size_t mailboxBytes =
    kRanks * nccl_dda_detail::ddaMaxNBlocksForScratch() * sizeof(dda::common::DeviceMailbox::FlagType);
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;
    const auto& resources = comms_[rank]->ddaIpcBarrierState->resources;
    ASSERT_NE(nullptr, resources->selfMailboxBuf) << "rank " << rank;
    EXPECT_EQ(mailboxBytes, zeroFills_[resources->selfMailboxBuf->get()]) << "rank " << rank;
    EXPECT_EQ(dda::common::kIpcBarrierCtlBytes, zeroFills_[resources->barrierCtlBuf->get()]) << "rank " << rank;
  }
  EXPECT_EQ(0, unsyncedFillsAtGather_);
  EXPECT_EQ(static_cast<int>(streams_.size()), streamDestroys_);
  EXPECT_EQ(2u * kRanks, streams_.size());
}

TEST_F(DdaIpcLifecycleMicrotest, ZeroFillSyncFailureOnOneRankSkipsDdaIpcWithoutHanging) {
  expectOneRankFailureSkipsDdaIpcWithoutHanging(Fail::kZeroFillSync);
}

TEST_F(DdaIpcLifecycleMicrotest, FailedImportCloseRetainsExportsAndReportsSystemErrorOnEveryRank) {
  failCloseCalls_ = {1};
  keepFailedMappingOpen_ = true;
  expectUnconfirmedCleanupRetainsExports(1);
}

TEST_F(DdaIpcLifecycleMicrotest, FailedCloseRendezvousRetainsExportsAndReportsSystemErrorOnEveryRank) {
  bootstrap_.failGatherRound = 3;
  expectUnconfirmedCleanupRetainsExports(0);
}

TEST_F(DdaIpcLifecycleMicrotest, FailedScratchImportCloseRetainsExportsAndReportsSystemErrorOnEveryRank) {
  failScratchCloseRank_ = kFailRank;
  keepFailedMappingOpen_ = true;
  expectUnconfirmedCleanupRetainsExports(kRanks - 1);
  EXPECT_EQ(kRanks - 1, failedScratchCloses_);
}

TEST_F(DdaIpcLifecycleMicrotest, DisabledDdaKeepsScratchForCeScratchCollectives) {
  // CE-scratch AllGather/AlltoAll select on comm->ddaScratch independently of
  // RCCL_DDA_ENABLE, so disabling DDA dispatch must not skip IPC scratch setup.
  g_ddaEnable = 0;

  initializeDdaIpcForAllRanks();
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    EXPECT_EQ(static_cast<size_t>(DDA_IPC_BUFFER_SIZE), comms_[rank]->ddaScratchBytes) << "rank " << rank;
    EXPECT_EQ(nullptr, comms_[rank]->ddaLLEpochDev) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaPeerPtrsHost) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaIpcMemHandler) << "rank " << rank;
  }
  closeDdaIpcPeerMappingsForAllRanks();
  finalizeDdaIpcSerially();

  EXPECT_EQ(0, bootstrap_.timeouts);
  EXPECT_EQ(0, bootstrap_.desyncs);
  EXPECT_EQ(0, bootstrap_.barrierCalls);
  EXPECT_EQ(0, earlyFrees_);
  EXPECT_EQ(0, openMappingCount());
  EXPECT_TRUE(liveAllocations_.empty());
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;
    EXPECT_EQ(ncclSuccess, finiResults_[rank]) << "rank " << rank;
    EXPECT_EQ(0u, allocTracker[rank].totalAlloc) << "rank " << rank;
    EXPECT_EQ(0u, allocTracker[rank].totalAllocSize) << "rank " << rank;
  }
}

TEST_F(DdaIpcLifecycleMicrotest, FinalizationWithoutIpcInitializationIsNonCollectiveNoOp) {
  finalizeDdaIpcSerially();

  EXPECT_EQ(0, bootstrap_.barrierCalls);
  EXPECT_TRUE(liveAllocations_.empty());
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, finiResults_[rank]) << "rank " << rank;
  }
}

TEST_F(DdaIpcLifecycleMicrotest, ClosePeerMappingsWaitsForInFlightDdaKernelsBeforeUnmapping) {
  initializeDdaIpcForAllRanks();
  hipEvent_t doneEvents[kRanks];
  for (int rank = 0; rank < kRanks; ++rank) {
    doneEvents[rank] = reinterpret_cast<hipEvent_t>(static_cast<uintptr_t>(0x1000 + rank));
    comms_[rank]->doneEvent = doneEvents[rank];
  }

  std::vector<hipEvent_t> syncedEvents;
  std::vector<int> closesAtSync;
  ScopedHook<hipError_t(hipEvent_t)> syncHook{g_hipEventSynchronize, [&](hipEvent_t event) {
    std::lock_guard<std::mutex> lock(memoryMu_);
    syncedEvents.push_back(event);
    closesAtSync.push_back(closeCalls_);
    // A failed wait must not stop the unmap and free path.
    return syncedEvents.size() == 1 ? hipErrorLaunchFailure : hipSuccess;
  }};

  for (int rank = 0; rank < kRanks; ++rank) {
    const int closesBefore = closeCalls_;
    EXPECT_EQ(ncclSuccess, ncclDdaIpcCommClosePeerMappings(comms_[rank].get())) << "rank " << rank;
    ASSERT_EQ(static_cast<size_t>(rank + 1), syncedEvents.size()) << "rank " << rank;
    EXPECT_EQ(doneEvents[rank], syncedEvents[rank]) << "rank " << rank;
    EXPECT_EQ(closesBefore, closesAtSync[rank]) << "rank " << rank << " unmapped before waiting";
    EXPECT_GT(closeCalls_, closesBefore) << "rank " << rank;
  }
  EXPECT_EQ(0, openMappingCount());

  finalizeDdaIpcSerially();
  EXPECT_EQ(0, earlyFrees_);
  EXPECT_TRUE(liveAllocations_.empty());
}

TEST_F(DdaIpcLifecycleMicrotest, ClosePeerMappingsWithOrderingOffDeviceSyncsBeforeUnmapping) {
  g_addonDoneEventOrdering = 0;
  initializeDdaIpcForAllRanks();
  for (int rank = 0; rank < kRanks; ++rank) {
    // doneEvent must be ignored when ordering is off.
    comms_[rank]->doneEvent = reinterpret_cast<hipEvent_t>(static_cast<uintptr_t>(0x1000 + rank));
  }

  std::vector<int> syncedDevs;
  std::vector<int> closesAtSync;
  int eventSyncCalls = 0;
  int currentDev = 0;
  ScopedHook getDevice(g_hipGetDevice, [&](int* dev) {
    *dev = currentDev;
    return hipSuccess;
  });
  ScopedHook setDevice(g_hipSetDevice, [&](int dev) {
    currentDev = dev;
    return hipSuccess;
  });
  ScopedHook eventSync(g_hipEventSynchronize, [&](hipEvent_t) {
    ++eventSyncCalls;
    return hipSuccess;
  });
  ScopedHook deviceSync(g_hipDeviceSynchronize, [&]() {
    std::lock_guard<std::mutex> lock(memoryMu_);
    syncedDevs.push_back(currentDev);
    closesAtSync.push_back(closeCalls_);
    return hipSuccess;
  });

  for (int rank = 0; rank < kRanks; ++rank) {
    currentDev = 0;  // wrong device; close must set to this rank's cudaDev
    const int closesBefore = closeCalls_;
    EXPECT_EQ(ncclSuccess, ncclDdaIpcCommClosePeerMappings(comms_[rank].get())) << "rank " << rank;
    ASSERT_EQ(static_cast<size_t>(rank + 1), syncedDevs.size()) << "rank " << rank;
    EXPECT_EQ(rank, syncedDevs[rank]) << "rank " << rank;
    EXPECT_EQ(closesBefore, closesAtSync[rank]) << "rank " << rank << " unmapped before waiting";
    EXPECT_GT(closeCalls_, closesBefore) << "rank " << rank;
  }
  EXPECT_EQ(0, eventSyncCalls);
  EXPECT_EQ(0, openMappingCount());

  finalizeDdaIpcSerially();
  EXPECT_EQ(0, earlyFrees_);
  EXPECT_TRUE(liveAllocations_.empty());
}

TEST_F(DdaIpcLifecycleMicrotest, FiniWithoutPriorCloseStaysLocalAndClosesPeerMappings) {
  initializeDdaIpcForAllRanks();
  abortFlags_[0] = 1;
  for (int rank = 0; rank < kRanks; ++rank) {
    comms_[rank]->doneEvent = reinterpret_cast<hipEvent_t>(static_cast<uintptr_t>(0x1000 + rank));
  }
  std::vector<int> closesAtSync;
  ScopedHook<hipError_t(hipEvent_t)> syncHook{g_hipEventSynchronize, [&](hipEvent_t) {
    std::lock_guard<std::mutex> lock(memoryMu_);
    closesAtSync.push_back(closeCalls_);
    return hipSuccess;
  }};

  // Direct commFree paths (e.g. init failure) have no earlier close stage.
  // Fini must stay local, wait for in-flight launches before its handler
  // destructors unmap, and still release every mapping and allocation.
  finalizeDdaIpcSerially();

  const int closesPerRank = 2 * (kRanks - 1);
  ASSERT_EQ(static_cast<size_t>(kRanks), closesAtSync.size());
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(rank * closesPerRank, closesAtSync[rank]) << "rank " << rank << " unmapped before waiting";
  }
  EXPECT_EQ(0, bootstrap_.timeouts);
  EXPECT_EQ(0, bootstrap_.desyncs);
  EXPECT_EQ(0, bootstrap_.barrierCalls);
  EXPECT_EQ(0, openMappingCount());
  EXPECT_TRUE(liveAllocations_.empty());
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, finiResults_[rank]) << "rank " << rank;
  }
}

TEST_F(DdaIpcLifecycleMicrotest, PeerCloseFailureIsBestEffortAndSerialCleanupCompletes) {
  initializeDdaIpcForAllRanks();
  // Close rank by rank so the injected failures land deterministically: rank 0
  // closes its barrier imports (calls 1..kRanks-1) before its scratch imports.
  failCloseCalls_ = {1, kRanks};

  for (int rank = 0; rank < kRanks; ++rank) {
    closeResults_[rank] = ncclDdaIpcCommClosePeerMappings(comms_[rank].get());
  }
  finalizeDdaIpcSerially();

  EXPECT_EQ(0, bootstrap_.timeouts);
  EXPECT_EQ(0, bootstrap_.desyncs);
  EXPECT_EQ(0, bootstrap_.barrierCalls);
  EXPECT_EQ(2 * kRanks * (kRanks - 1), closeCalls_);
  EXPECT_EQ(0, openMappingCount());
  EXPECT_TRUE(liveAllocations_.empty());
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, closeResults_[rank]) << "rank " << rank;
    EXPECT_EQ(ncclSuccess, finiResults_[rank]) << "rank " << rank;
  }
}

TEST(DdaIpcMemHandlerMicrotest, PartialOpenFailureClosesMappingsOpenedBeforeTheFailure) {
  constexpr int nranks = 4;
  constexpr int selfRank = 0;
  void* const self = reinterpret_cast<void*>(0x1000);
  int openCalls = 0;
  int closeCalls = 0;

  ScopedHook allGather(g_bootstrapAllGather, [](void*, void* allData, int size) {
    EXPECT_EQ(static_cast<int>(sizeof(hipIpcMemHandle_t)), size);
    auto* handles = static_cast<hipIpcMemHandle_t*>(allData);
    for (int rank = 0; rank < nranks; ++rank) {
      void* ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000 + rank * 0x100));
      std::memset(&handles[rank], 0, sizeof(handles[rank]));
      std::memcpy(&handles[rank], &ptr, sizeof(ptr));
    }
    return ncclSuccess;
  });
  ScopedHook exportHandle(g_hipIpcGetMemHandle, [](hipIpcMemHandle_t* handle, void* ptr) {
    std::memset(handle, 0, sizeof(*handle));
    std::memcpy(handle, &ptr, sizeof(ptr));
    return hipSuccess;
  });
  ScopedHook openHandle(g_hipIpcOpenMemHandle, [&openCalls](void** ptr, hipIpcMemHandle_t handle, unsigned) {
    ++openCalls;
    if (openCalls == 2) {
      *ptr = nullptr;
      return hipErrorInvalidValue;
    }
    std::memcpy(ptr, &handle, sizeof(*ptr));
    return hipSuccess;
  });
  ScopedHook closeHandle(g_hipIpcCloseMemHandle, [&closeCalls](void*) {
    ++closeCalls;
    return hipSuccess;
  });

  ncclIpcMemHandler handler(nullptr, selfRank, nranks);
  ASSERT_EQ(ncclSuccess, handler.addSelfDeviceMemPtr(self));
  EXPECT_EQ(ncclUnhandledCudaError, handler.exchangeMemPtrs());
  EXPECT_EQ(2, openCalls);
  EXPECT_EQ(0, closeCalls);
  EXPECT_EQ(ncclSuccess, handler.closePeerMappings());
  EXPECT_EQ(1, closeCalls);
  EXPECT_EQ(ncclSuccess, handler.closePeerMappings());
  EXPECT_EQ(1, closeCalls);
}

} // namespace

int64_t rcclParamDdaEnable() {
  return g_ddaEnable;
}

int64_t rcclParamAddonDoneEventOrdering() {
  return g_addonDoneEventOrdering;
}

size_t rcclDdaIpcArPushMinBytes(const ncclComm*) {
  return g_pushMinBytes;
}
