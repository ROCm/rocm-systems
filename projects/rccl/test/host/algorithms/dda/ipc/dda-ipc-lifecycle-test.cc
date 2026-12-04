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
int64_t g_ddaIpcLazyInit = 0;
int64_t g_addonDoneEventOrdering = 1;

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
    ++allGatherCalls;
    GatherRound& round = gatherRounds_[nextGather_[rank]++];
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
  int allGatherCalls = 0;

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
    g_ddaIpcLazyInit = 0;
    g_addonDoneEventOrdering = 1;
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
    const size_t bytes = requested == DDA_IPC_BUFFER_SIZE ? 64 : std::max<size_t>(requested, 64);
    void* ptr = std::malloc(bytes);
    std::lock_guard<std::mutex> lock(memoryMu_);
    liveAllocations_.insert(ptr);
    return ptr;
  }

  void initializeDdaIpcForAllRanks() {
    std::vector<std::thread> threads;
    for (int rank = 0; rank < kRanks; ++rank) {
      threads.emplace_back([this, rank] { initResults_[rank] = ncclDdaIpcCommInit(comms_[rank].get()); });
    }
    for (auto& thread : threads) {
      thread.join();
    }
  }

  // capturing[rank] is what each rank reports about its stream.
  void ensureDdaIpcForAllRanks(const std::vector<bool>& capturing = std::vector<bool>(kRanks, false)) {
    std::vector<std::thread> threads;
    for (int rank = 0; rank < kRanks; ++rank) {
      threads.emplace_back([this, rank, &capturing] {
        ensureResults_[rank] = ncclDdaIpcEnsureInit(comms_[rank].get(), capturing[rank]);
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

  // A one-rank failure anywhere in the setup must reach every rank: no rank blocks in an exchange,
  // none keeps DDA IPC, and nothing stays allocated or mapped.
  void expectEveryRankWithoutDdaIpc() {
    EXPECT_EQ(0, bootstrap_.timeouts);
    EXPECT_EQ(0, bootstrap_.desyncs);
    for (int rank = 0; rank < kRanks; ++rank) {
      EXPECT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;  // DDA IPC is optional
      EXPECT_EQ(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaIpcMemHandler) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaIpcBarrierState) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaPeerPtrsDev) << "rank " << rank;
      EXPECT_EQ(nullptr, comms_[rank]->ddaPeerPtrsHost) << "rank " << rank;
    }
    EXPECT_TRUE(liveAllocations_.empty());
    EXPECT_EQ(0, openMappingCount());
  }

  int openMappingCount() {
    std::lock_guard<std::mutex> lock(memoryMu_);
    int count = 0;
    for (const auto& entry : openMappings_) {
      count += entry.second;
    }
    return count;
  }

  char archName_[8] = "gfx942";
  uint32_t abortFlags_[kRanks] = {};
  ncclPeerInfo peerInfo_[kRanks] = {};
  std::unique_ptr<ncclComm> comms_[kRanks];
  ncclResult_t initResults_[kRanks] = {};
  ncclResult_t ensureResults_[kRanks] = {};
  ncclResult_t closeResults_[kRanks] = {};
  ncclResult_t finiResults_[kRanks] = {};
  SimBootstrap bootstrap_;

  std::mutex memoryMu_;
  std::set<void*> liveAllocations_;
  std::map<void*, int> openMappings_;
  int earlyFrees_ = 0;

  ScopedHook<ncclResult_t(void*, void*, int)> bootstrapAllGatherHook_{
    g_bootstrapAllGather, [](void* state, void* allData, int size) {
    auto* handle = static_cast<SimBootstrap::Handle*>(state);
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
    *ptr = allocate(size);
    return *ptr == nullptr ? hipErrorOutOfMemory : hipSuccess;
  }};
  ScopedHook<hipError_t(void**, size_t)> mallocHook_{g_hipMalloc, [this](void** ptr, size_t size) {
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
  ScopedHook<hipError_t(void*, int, size_t)> memsetHook_{
    g_hipMemset, [](void*, int, size_t) { return hipSuccess; }};
  ScopedHook<hipError_t(void*, const void*, size_t, hipMemcpyKind)> memcpyHook_{
    g_hipMemcpy, [](void* dst, const void* src, size_t bytes, hipMemcpyKind) {
    std::memcpy(dst, src, bytes);
    return hipSuccess;
  }};
  ScopedHook<hipError_t(hipIpcMemHandle_t*, void*)> exportHook_{
    g_hipIpcGetMemHandle, [](hipIpcMemHandle_t* handle, void* ptr) {
    std::memset(handle, 0, sizeof(*handle));
    std::memcpy(handle, &ptr, sizeof(ptr));
    return hipSuccess;
  }};
  ScopedHook<hipError_t(void**, hipIpcMemHandle_t, unsigned)> openHook_{
    g_hipIpcOpenMemHandle, [this](void** ptr, hipIpcMemHandle_t handle, unsigned) {
    std::memcpy(ptr, &handle, sizeof(*ptr));
    std::lock_guard<std::mutex> lock(memoryMu_);
    ++openMappings_[*ptr];
    return hipSuccess;
  }};
  ScopedHook<hipError_t(void*)> closeHook_{g_hipIpcCloseMemHandle, [this](void* ptr) {
    std::lock_guard<std::mutex> lock(memoryMu_);
    const bool failThisClose = failCloseCalls_.count(++closeCalls_) != 0;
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

// A one-rank scratch allocation failure leaves every rank without DDA IPC, so no rank
// later picks DDA while its peers cannot.
TEST_F(DdaIpcLifecycleMicrotest, OneRankScratchFailureLeavesEveryRankWithoutDdaIpc) {
  std::atomic<int> scratchAllocs{0};
  ScopedHook<hipError_t(void**, size_t, unsigned)> failOneScratch{
    g_hipExtMallocWithFlags, [this, &scratchAllocs](void** ptr, size_t size, unsigned) {
    if (size == DDA_IPC_BUFFER_SIZE && scratchAllocs.fetch_add(1) == 0) {
      *ptr = nullptr;
      return hipErrorOutOfMemory;
    }
    *ptr = allocate(size);
    return *ptr == nullptr ? hipErrorOutOfMemory : hipSuccess;
  }};

  initializeDdaIpcForAllRanks();
  EXPECT_EQ(kRanks, scratchAllocs.load());
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;  // DDA IPC is optional
    EXPECT_EQ(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    EXPECT_EQ(nullptr, comms_[rank]->ddaIpcMemHandler) << "rank " << rank;
  }
  EXPECT_TRUE(liveAllocations_.empty());
  EXPECT_EQ(0, openMappingCount());
}

// The peer tables are allocated before the vote, so a one-rank failure there is a not-ready vote.
TEST_F(DdaIpcLifecycleMicrotest, OneRankPeerTableFailureLeavesEveryRankWithoutDdaIpc) {
  std::atomic<int> peerTableAllocs{0};
  ScopedHook<hipError_t(void**, size_t)> failOnePeerTable{
    g_hipMalloc, [this, &peerTableAllocs](void** ptr, size_t size) {
    if (size == kRanks * sizeof(void*) && peerTableAllocs.fetch_add(1) == 0) {
      *ptr = nullptr;
      return hipErrorOutOfMemory;
    }
    *ptr = allocate(size);
    return *ptr == nullptr ? hipErrorOutOfMemory : hipSuccess;
  }};

  initializeDdaIpcForAllRanks();
  EXPECT_EQ(kRanks, peerTableAllocs.load());
  expectEveryRankWithoutDdaIpc();
}

// A rank that cannot export its scratch still joins the pointer exchange and publishes no handle.
TEST_F(DdaIpcLifecycleMicrotest, OneRankScratchExportFailureLeavesEveryRankWithoutDdaIpc) {
  std::atomic<int> exports{0};
  ScopedHook<hipError_t(hipIpcMemHandle_t*, void*)> failOneExport{
    g_hipIpcGetMemHandle, [&exports](hipIpcMemHandle_t* handle, void* ptr) {
    if (exports.fetch_add(1) == 0) return hipErrorInvalidValue;
    std::memset(handle, 0, sizeof(*handle));
    std::memcpy(handle, &ptr, sizeof(ptr));
    return hipSuccess;
  }};

  initializeDdaIpcForAllRanks();
  expectEveryRankWithoutDdaIpc();
}

// A rank that cannot open a peer's scratch still reaches the barrier exchange and the ready vote.
TEST_F(DdaIpcLifecycleMicrotest, OneRankScratchOpenFailureLeavesEveryRankWithoutDdaIpc) {
  std::atomic<int> opens{0};
  ScopedHook<hipError_t(void**, hipIpcMemHandle_t, unsigned)> failOneOpen{
    g_hipIpcOpenMemHandle, [this, &opens](void** ptr, hipIpcMemHandle_t handle, unsigned) {
    if (opens.fetch_add(1) == 0) {
      *ptr = nullptr;
      return hipErrorInvalidValue;
    }
    std::memcpy(ptr, &handle, sizeof(*ptr));
    std::lock_guard<std::mutex> lock(memoryMu_);
    ++openMappings_[*ptr];
    return hipSuccess;
  }};

  initializeDdaIpcForAllRanks();
  expectEveryRankWithoutDdaIpc();
}

// A rank whose barrier mailbox allocation fails still joins the barrier's pointer exchange.
TEST_F(DdaIpcLifecycleMicrotest, OneRankBarrierMailboxFailureLeavesEveryRankWithoutDdaIpc) {
  std::atomic<int> mailboxAllocs{0};
  ScopedHook<hipError_t(void**, size_t, unsigned)> failOneMailbox{
    g_hipExtMallocWithFlags, [this, &mailboxAllocs](void** ptr, size_t size, unsigned) {
    if (size != DDA_IPC_BUFFER_SIZE && mailboxAllocs.fetch_add(1) == 0) {
      *ptr = nullptr;
      return hipErrorOutOfMemory;
    }
    *ptr = allocate(size);
    return *ptr == nullptr ? hipErrorOutOfMemory : hipSuccess;
  }};

  initializeDdaIpcForAllRanks();
  EXPECT_EQ(kRanks, mailboxAllocs.load());
  expectEveryRankWithoutDdaIpc();
}

// RCCL_DDA_IPC_LAZY_INIT=1: comm init allocates nothing, and the first ensure on every rank
// builds exactly what eager init would have.
TEST_F(DdaIpcLifecycleMicrotest, LazyInitDefersScratchUntilFirstEnsure) {
  g_ddaIpcLazyInit = 1;
  initializeDdaIpcForAllRanks();
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;
    EXPECT_EQ(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    EXPECT_EQ(nullptr, comms_[rank]->ddaIpcMemHandler) << "rank " << rank;
    EXPECT_EQ(static_cast<size_t>(DDA_IPC_BUFFER_SIZE), ncclDdaScratchCapacity(comms_[rank].get())) << "rank " << rank;
  }
  EXPECT_TRUE(liveAllocations_.empty());
  EXPECT_EQ(0, openMappingCount());

  ensureDdaIpcForAllRanks();
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, ensureResults_[rank]) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaIpcMemHandler) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaIpcBarrierState) << "rank " << rank;
    EXPECT_EQ(0u, comms_[rank]->ddaIpcLazyScratchBytes) << "rank " << rank;
  }
  EXPECT_EQ(2 * kRanks * (kRanks - 1), openMappingCount());

  // Once set up, further ensures are local no-ops.
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, ncclDdaIpcEnsureInit(comms_[rank].get(), /*capturing=*/false)) << "rank " << rank;
  }

  closeDdaIpcPeerMappingsForAllRanks();
  finalizeDdaIpcSerially();
  EXPECT_EQ(0, bootstrap_.timeouts);
  EXPECT_EQ(0, bootstrap_.desyncs);
  EXPECT_TRUE(liveAllocations_.empty());
  for (int rank = 0; rank < kRanks; ++rank) {
  }
}

// A rank that is capturing votes not ready, so every rank stays deferred and holds nothing.
// The next vote (call 2) succeeds.
TEST_F(DdaIpcLifecycleMicrotest, LazyInitWaitsWhileAnyRankCaptures) {
  g_ddaIpcLazyInit = 1;
  initializeDdaIpcForAllRanks();

  std::vector<bool> rank0Capturing(kRanks, false);
  rank0Capturing[0] = true;
  ensureDdaIpcForAllRanks(rank0Capturing);
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, ensureResults_[rank]) << "rank " << rank;
    EXPECT_EQ(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    EXPECT_EQ(static_cast<size_t>(DDA_IPC_BUFFER_SIZE), comms_[rank]->ddaIpcLazyScratchBytes) << "rank " << rank;
  }
  EXPECT_TRUE(liveAllocations_.empty());

  ensureDdaIpcForAllRanks();
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, ensureResults_[rank]) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    EXPECT_EQ(0u, comms_[rank]->ddaIpcLazyScratchBytes) << "rank " << rank;
  }

  closeDdaIpcPeerMappingsForAllRanks();
  finalizeDdaIpcSerially();
  EXPECT_EQ(0, bootstrap_.timeouts);
  EXPECT_EQ(0, bootstrap_.desyncs);
  EXPECT_TRUE(liveAllocations_.empty());
}

// A rank whose device switch fails still votes, not ready, so every rank stays deferred without a
// desync, and every rank that switched gets its own device back.
TEST_F(DdaIpcLifecycleMicrotest, LazyInitDeviceSwitchFailureKeepsEveryRankDeferred) {
  g_ddaIpcLazyInit = 1;
  initializeDdaIpcForAllRanks();
  constexpr int kStartDev = 100;  // no rank's cudaDev, so every rank switches
  constexpr int kFailingDev = 3;
  static thread_local int tlsDev = kStartDev;
  ScopedHook<hipError_t(int*)> getDevice{g_hipGetDevice, [](int* dev) {
    *dev = tlsDev;
    return hipSuccess;
  }};
  ScopedHook<hipError_t(int)> setDevice{g_hipSetDevice, [](int dev) {
    if (dev == kFailingDev) return hipErrorInvalidDevice;
    tlsDev = dev;
    return hipSuccess;
  }};

  int restored[kRanks] = {};
  std::vector<std::thread> threads;
  for (int rank = 0; rank < kRanks; ++rank) {
    threads.emplace_back([this, rank, &restored] {
      tlsDev = kStartDev;
      ensureResults_[rank] = ncclDdaIpcEnsureInit(comms_[rank].get(), /*capturing=*/false);
      restored[rank] = tlsDev;
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(ncclSuccess, ensureResults_[rank]) << "rank " << rank;
    EXPECT_EQ(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    EXPECT_EQ(static_cast<size_t>(DDA_IPC_BUFFER_SIZE), comms_[rank]->ddaIpcLazyScratchBytes) << "rank " << rank;
    EXPECT_EQ(kStartDev, restored[rank]) << "rank " << rank;
  }
  EXPECT_EQ(0, bootstrap_.timeouts);
  EXPECT_EQ(0, bootstrap_.desyncs);
  EXPECT_TRUE(liveAllocations_.empty());
}

// The votes back off: after a failed first vote, call 2 votes, call 3 does not.
TEST_F(DdaIpcLifecycleMicrotest, LazyInitVotesOnlyOnPowerOfTwoCalls) {
  g_ddaIpcLazyInit = 1;
  initializeDdaIpcForAllRanks();
  std::vector<bool> allCapturing(kRanks, true);
  ensureDdaIpcForAllRanks(allCapturing);  // call 1: votes, nobody ready
  ensureDdaIpcForAllRanks(allCapturing);  // call 2: votes, nobody ready
  const int gathersAfterTwoVotes = bootstrap_.allGatherCalls;
  EXPECT_EQ(2 * kRanks, gathersAfterTwoVotes);  // lazy comm init gathers nothing; each vote is one per rank
  ensureDdaIpcForAllRanks();              // call 3: no vote, even though all are ready
  EXPECT_EQ(gathersAfterTwoVotes, bootstrap_.allGatherCalls);
  for (int rank = 0; rank < kRanks; ++rank) {
    EXPECT_EQ(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
  }
  ensureDdaIpcForAllRanks();              // call 4: votes and sets up
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, ensureResults_[rank]) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
  }
  closeDdaIpcPeerMappingsForAllRanks();
  finalizeDdaIpcSerially();
  EXPECT_EQ(0, bootstrap_.desyncs);
  EXPECT_TRUE(liveAllocations_.empty());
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

TEST_F(DdaIpcLifecycleMicrotest, DisabledDdaKeepsScratchForCeScratchCollectives) {
  // CE-scratch AllGather/AlltoAll select on comm->ddaScratch independently of
  // RCCL_DDA_ENABLE, so disabling DDA dispatch must not skip IPC scratch setup.
  g_ddaEnable = 0;

  initializeDdaIpcForAllRanks();
  for (int rank = 0; rank < kRanks; ++rank) {
    ASSERT_EQ(ncclSuccess, initResults_[rank]) << "rank " << rank;
    EXPECT_NE(nullptr, comms_[rank]->ddaScratch) << "rank " << rank;
    EXPECT_GT(comms_[rank]->ddaScratchBytes, 0u) << "rank " << rank;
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

// Mirrors the record ncclIpcMemHandler::exchangeMemPtrs gathers from every rank.
struct PublishedIpcHandle {
  hipIpcMemHandle_t handle;
  int valid;
};

// Every rank publishes a valid handle to its own 0x1000 + rank * 0x100, except noHandleRank.
ncclResult_t gatherFakeIpcHandles(void* allData, int size, int nranks, int noHandleRank) {
  EXPECT_EQ(static_cast<int>(sizeof(PublishedIpcHandle)), size);
  auto* published = static_cast<PublishedIpcHandle*>(allData);
  for (int rank = 0; rank < nranks; ++rank) {
    void* ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000 + rank * 0x100));
    std::memset(&published[rank], 0, sizeof(published[rank]));
    if (rank == noHandleRank) continue;
    std::memcpy(&published[rank].handle, &ptr, sizeof(ptr));
    published[rank].valid = 1;
  }
  return ncclSuccess;
}

TEST(DdaIpcMemHandlerMicrotest, PeerWithoutHandleFailsTheExchangeWithoutOpening) {
  constexpr int nranks = 4;
  int openCalls = 0;
  ScopedHook allGather(g_bootstrapAllGather, [](void*, void* allData, int size) {
    return gatherFakeIpcHandles(allData, size, nranks, /*noHandleRank=*/2);
  });
  ScopedHook exportHandle(g_hipIpcGetMemHandle, [](hipIpcMemHandle_t* handle, void* ptr) {
    std::memset(handle, 0, sizeof(*handle));
    std::memcpy(handle, &ptr, sizeof(ptr));
    return hipSuccess;
  });
  ScopedHook openHandle(g_hipIpcOpenMemHandle, [&openCalls](void**, hipIpcMemHandle_t, unsigned) {
    ++openCalls;
    return hipSuccess;
  });

  ncclIpcMemHandler handler(nullptr, /*rank=*/0, nranks);
  ASSERT_EQ(ncclSuccess, handler.addSelfDeviceMemPtr(reinterpret_cast<void*>(0x1000)));
  EXPECT_EQ(ncclRemoteError, handler.exchangeMemPtrs());
  EXPECT_EQ(0, openCalls);
}

// Without a local pointer the handler still joins the gather, so its peers do not block.
TEST(DdaIpcMemHandlerMicrotest, MissingLocalPointerStillJoinsTheExchange) {
  constexpr int nranks = 4;
  int gathers = 0;
  ScopedHook allGather(g_bootstrapAllGather, [&gathers](void*, void* allData, int size) {
    ++gathers;
    auto* published = static_cast<PublishedIpcHandle*>(allData);
    EXPECT_EQ(0, published[0].valid);
    return gatherFakeIpcHandles(allData, size, nranks, /*noHandleRank=*/0);
  });

  ncclIpcMemHandler handler(nullptr, /*rank=*/0, nranks);
  EXPECT_EQ(ncclInvalidUsage, handler.exchangeMemPtrs());
  EXPECT_EQ(1, gathers);
}

TEST(DdaIpcMemHandlerMicrotest, PartialOpenFailureClosesMappingsOpenedBeforeTheFailure) {
  constexpr int nranks = 4;
  constexpr int selfRank = 0;
  void* const self = reinterpret_cast<void*>(0x1000);
  int openCalls = 0;
  int closeCalls = 0;

  ScopedHook allGather(g_bootstrapAllGather, [](void*, void* allData, int size) {
    return gatherFakeIpcHandles(allData, size, nranks, /*noHandleRank=*/-1);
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

int64_t rcclParamDdaIpcLazyInit() {
  return g_ddaIpcLazyInit;
}

int64_t rcclParamAddonDoneEventOrdering() {
  return g_addonDoneEventOrdering;
}
