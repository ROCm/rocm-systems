/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only tests for src/algorithms/dda/ipc/ipc_init.cu.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "ScopedHook.h"
#include "fakes/bootstrap_stubs.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/param_redirect.h"  // RCCL_DDA_IPC_BANKED_SCRATCH per test through g_loadParam
#include "fakes/rccl_wrap_fakes.h"

#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/dda_ll_region.h"
#include "algorithms/dda/ipc/ipc_gpu_barrier.h"
#include "algorithms/dda/ipc/ipc_init.h"
#include "algorithms/dda/ipc/ipc_mem_handler.h"
#include "comm.h"
#include "rccl_arch_thresholds.h"

#include IPC_INIT_CC_PATH

namespace {
bool g_ipcBarrierFails = false;
int g_ipcBarrierInits = 0;
bool g_exchangeFails = false;
int g_exchanges = 0;
size_t g_pushMinBytes = 0;  // rcclDdaIpcArPushMinBytes: 0 keeps the push buffer out of every other test
// Peer p's scratch base: this rank's own allocation, else a distinct address that init never dereferences.
void* FakePeerBase(int peer) {
  return reinterpret_cast<void*>((static_cast<uintptr_t>(peer) + 1) << 32);
}
}  // namespace

// The real handler and barrier open HIP IPC handles; these hand back this rank's own pointer and fake peer bases.
ncclIpcMemHandler::ncclIpcMemHandler(void* bootstrap, int rank, int nranks)
    : bootstrap_(bootstrap), rank_(rank), nranks_(nranks), memPtrs_(nranks, nullptr), exchanged_(false) {}
ncclIpcMemHandler::~ncclIpcMemHandler() = default;
ncclResult_t ncclIpcMemHandler::closePeerMappings() {
  exchanged_ = false;
  return ncclSuccess;
}
ncclResult_t ncclIpcMemHandler::addSelfDeviceMemPtr(void* deviceMemPtr) {
  memPtrs_[rank_] = deviceMemPtr;
  return ncclSuccess;
}
ncclResult_t ncclIpcMemHandler::exchangeMemPtrs() {
  ++g_exchanges;
  if (g_exchangeFails || memPtrs_[rank_] == nullptr) {
    return ncclInvalidUsage;
  }
  exchanged_ = true;
  return ncclSuccess;
}
ncclResult_t ncclIpcMemHandler::getPeerDeviceMemPtr(int peer, void** outPeerPtr) const {
  *outPeerPtr = peer == rank_ ? memPtrs_[rank_] : FakePeerBase(peer);
  return ncclSuccess;
}

namespace dda::common {
std::pair<std::unique_ptr<IpcGpuBarrierResources>, IpcGpuBarrier> IpcGpuBarrier::mallocAndInit(int, int, int, void*,
                                                                                              DdaKernelParams) {
  ++g_ipcBarrierInits;
  if (g_ipcBarrierFails) return {nullptr, IpcGpuBarrier{}};
  auto resources = std::make_unique<IpcGpuBarrierResources>();
  resources->initialized = true;
  return {std::move(resources), IpcGpuBarrier{}};
}
}  // namespace dda::common

namespace {

constexpr int kNRanks = nccl_dda_detail::kDdaNranks;
constexpr int kRank = 1;
// MI350X. It also keeps the epoch cells a different size from the peer table: the fakes tell them apart by size.
constexpr int kCuCount = 256;
void* const kBootstrap = reinterpret_cast<void*>(0xB007);
char kGfx950[] = "gfx950";
hipStream_t const kZeroStream = reinterpret_cast<hipStream_t>(0x5);
// Device peer table: scratch and LL bases, then three candidate bank bases.
constexpr size_t kPeerTableBytes = nccl_dda_detail::kDdaIpcPeerTableEntries * sizeof(void*);

const size_t kEpochBytes =
    nccl_dda_detail::ddaLLEpochCount(kNRanks, nccl_dda_detail::ddaFabricMaxNBlocksForScratch(kCuCount, nullptr)) *
    sizeof(uint32_t);
constexpr size_t kMiB = 1 << 20;

// Arch tables with banked scratch on and off; every other entry is unused here.
rcclArchThresholds MakeArchTable(bool banked) {
  rcclArchThresholds table{};
  table.ddaIpcBankedScratch = banked;
  return table;
}
const rcclArchThresholds kBankedArch = MakeArchTable(true);
const rcclArchThresholds kUnbankedArch = MakeArchTable(false);

class IpcInitMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    ResetRcclWrapFakes();
    ASSERT_NE(kEpochBytes, kPeerTableBytes);
    g_ipcBarrierFails = false;
    g_ipcBarrierInits = 0;
    g_exchangeFails = false;
    g_exchanges = 0;
    g_pushMinBytes = 0;
    g_hipDeviceCanAccessPeer = [](int* canAccess, int, int) {
      *canAccess = 1;
      return hipSuccess;
    };
    g_hipExtMallocWithFlags = [this](void** ptr, size_t size, unsigned) {
      if (failScratchAlloc_) {
        *ptr = nullptr;
        return hipErrorOutOfMemory;
      }
      return Alloc(ptr, size);
    };
    g_hipMalloc = [this](void** ptr, size_t size) {
      if ((size == kEpochBytes && failEpochAlloc_) || (size == kPeerTableBytes && failPeerTableAlloc_)) {
        *ptr = nullptr;
        return hipErrorOutOfMemory;
      }
      hipError_t err = Alloc(ptr, size);
      if (err == hipSuccess && size == kEpochBytes) epochAllocs_.push_back(*ptr);
      return err;
    };
    g_hipFree = [this](void* ptr) {
      if (ptr != nullptr) {
        EXPECT_EQ(1u, live_.erase(ptr)) << "free of an untracked pointer";
        std::free(ptr);
      }
      return hipSuccess;
    };
    g_hipMemcpy = [this](void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
      if (kind == failCopyKind_) {
        return hipErrorInvalidValue;
      }
      std::memcpy(dst, src, bytes);
      return hipSuccess;
    };
    g_hipGetLastError = [] { return hipSuccess; };
    g_hipStreamCreateWithFlags = [this](hipStream_t* stream, unsigned flags) {
      streamFlags_.push_back(flags);
      if (streamCreateResult_ != hipSuccess) {
        return streamCreateResult_;
      }
      *stream = kZeroStream;
      return hipSuccess;
    };
    g_hipStreamDestroy = [this](hipStream_t stream) {
      EXPECT_EQ(kZeroStream, stream);
      ++streamDestroys_;
      return hipSuccess;
    };
    g_hipMemsetAsync = [this](void* dst, int value, size_t n, hipStream_t stream) {
      steps_.push_back({Step::Memset, dst, n, stream, value});
      if ((failEpochFill_ && n == kEpochBytes) || (failScratchFill_ && n == DDA_IPC_BUFFER_SIZE)) {
        return hipErrorInvalidValue;
      }
      std::memset(dst, value, n);
      return hipSuccess;
    };
    g_hipStreamSynchronize = [this](hipStream_t stream) {
      steps_.push_back({Step::Sync, nullptr, 0, stream, 0});
      return syncResult_;
    };
    // Every peer publishes this rank's flag unless peerReady_ overrides one.
    g_bootstrapAllGather = [this](void* state, void* allData, int size) {
      EXPECT_EQ(kBootstrap, state);
      EXPECT_EQ(static_cast<int>(sizeof(int)), size);
      auto* slots = static_cast<int*>(allData);
      const bool readyGather = published_.empty();
      (readyGather ? published_ : closedPublished_).push_back(slots[kRank]);
      steps_.push_back({Step::Gather, nullptr, 0, nullptr, 0});
      for (int r = 0; r < kNRanks; ++r) {
        if (r != kRank) slots[r] = slots[kRank];
      }
      if (readyGather && peerReady_ >= 0) slots[kRank + 1] = peerReady_;
      return readyGather ? gatherResult_ : closeGatherResult_;
    };

    peerInfo_.resize(kNRanks);
    for (int r = 0; r < kNRanks; ++r) peerInfo_[r].cudaDev = r;
    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = kNRanks;
    comm_->rank = kRank;
    comm_->nNodes = 1;
    comm_->bootstrap = kBootstrap;
    comm_->archName = kGfx950;
    comm_->cuCount = kCuCount;
    comm_->peerInfo = peerInfo_.data();
  }

  void TearDown() override {
    ncclDdaIpcCommFini(comm_.get());
    // Every stream that init created is destroyed exactly once, on every path.
    const int created = streamCreateResult_ == hipSuccess ? static_cast<int>(streamFlags_.size()) : 0;
    EXPECT_EQ(created, streamDestroys_);
    EXPECT_TRUE(live_.empty()) << live_.size() << " device allocation(s) leaked";
    g_ipcBarrierFails = false;
    g_loadParam = [](const char*, int64_t deftVal) { return deftVal; };
    ResetBootstrapStubs();
    ResetHipFakes();
    ResetRcclWrapFakes();
  }

  hipError_t Alloc(void** ptr, size_t size) {
    *ptr = std::malloc(size);
    if (*ptr == nullptr) return hipErrorOutOfMemory;
    // Junk, so memory that init does not zero-fill cannot read back as 0.
    std::memset(*ptr, 0xA5, size);
    live_.insert(*ptr);
    return hipSuccess;
  }

  void ExpectDdaWithoutEpochCells() const {
    EXPECT_NE(nullptr, comm_->ddaIpcMemHandler);
    EXPECT_NE(nullptr, comm_->ddaScratch);
    EXPECT_EQ(nullptr, comm_->ddaLLEpochDev);
    EXPECT_EQ(0, comm_->ddaLLEpochLen);
    const bool banked = comm_->ddaIpcBarrierState != nullptr &&
                        comm_->ddaIpcBarrierState->stagingBankPeerPtrsDev != nullptr;
    EXPECT_EQ(static_cast<size_t>(DDA_IPC_BUFFER_SIZE) - (banked ? 16 * kMiB : 0), comm_->ddaScratchBytes);
  }

  void ExpectNoDda(bool cleanupExpected = true) const {
    EXPECT_EQ(cleanupExpected ? std::vector<int>{1} : std::vector<int>{}, closedPublished_);
    EXPECT_EQ(nullptr, comm_->ddaIpcMemHandler);
    EXPECT_EQ(nullptr, comm_->ddaScratch);
    EXPECT_EQ(nullptr, comm_->ddaPeerPtrsDev);
    EXPECT_EQ(nullptr, comm_->ddaPeerPtrsHost);
    EXPECT_EQ(nullptr, comm_->ddaIpcBarrierState);
    EXPECT_EQ(nullptr, comm_->ddaLLEpochDev);
    EXPECT_EQ(0, comm_->ddaLLEpochLen);
  }

  // Banks occupy the last 16 MiB without LL, or the 16 MiB immediately below the active LL region.
  void ExpectBankedLayout(bool llReady = true) const {
    const DdaIpcBarrierState* state = comm_->ddaIpcBarrierState;
    ASSERT_NE(nullptr, state);
    const size_t payloadBytes = (llReady ? 232 : 240) * kMiB;
    EXPECT_EQ(payloadBytes, comm_->ddaScratchBytes);
    EXPECT_EQ(256 * kMiB, state->scratchAllocBytes);
    EXPECT_EQ(8 * kMiB, state->stagingBankBytes);
    void* const* table = static_cast<void* const*>(comm_->ddaPeerPtrsDev);
    ASSERT_EQ(static_cast<const void*>(table + (llReady ? 2 : 3) * kNRanks), state->stagingBankPeerPtrsDev);
    void* const* banks = static_cast<void* const*>(state->stagingBankPeerPtrsDev);
    for (int r = 0; r < kNRanks; ++r) {
      char* base = static_cast<char*>(r == kRank ? comm_->ddaScratch : FakePeerBase(r));
      EXPECT_EQ(base + payloadBytes, banks[r]) << "bank 0, rank " << r;
      EXPECT_EQ(base + payloadBytes + 8 * kMiB, banks[kNRanks + r]) << "bank 1, rank " << r;
      EXPECT_EQ(base + 248 * kMiB, table[kNRanks + r]) << "LL region, rank " << r;
      EXPECT_EQ(base + 232 * kMiB, table[2 * kNRanks + r]);
      EXPECT_EQ(base + 240 * kMiB, table[3 * kNRanks + r]);
      EXPECT_EQ(base + 248 * kMiB, table[4 * kNRanks + r]);
    }
    EXPECT_EQ((llReady ? 248 : 256) * kMiB, payloadBytes + 2 * state->stagingBankBytes);
    EXPECT_EQ(1u, published_.size());
    EXPECT_TRUE(closedPublished_.empty());
  }

  // Unbanked payload reaches the active LL region, or the allocation end when LL is unavailable.
  void ExpectUnbanked(bool llReady = true) const {
    const DdaIpcBarrierState* state = comm_->ddaIpcBarrierState;
    ASSERT_NE(nullptr, state);
    EXPECT_EQ(nullptr, state->stagingBankPeerPtrsDev);
    EXPECT_EQ(0u, state->stagingBankBytes);
    EXPECT_EQ((llReady ? 248 : 256) * kMiB, comm_->ddaScratchBytes);
  }

  enum class Step { Memset, Sync, Gather };
  struct InitStep {
    Step step;
    void* dst;
    size_t bytes;
    hipStream_t stream;
    int value;  // fill byte, for Memset
  };

  bool failScratchAlloc_ = false;
  int failCopyKind_ = -1;
  bool failEpochAlloc_ = false;
  bool failPeerTableAlloc_ = false;
  bool failEpochFill_ = false;
  bool failScratchFill_ = false;
  hipError_t streamCreateResult_ = hipSuccess;
  std::vector<unsigned> streamFlags_;
  int streamDestroys_ = 0;
  hipError_t syncResult_ = hipSuccess;
  std::vector<InitStep> steps_;
  int peerReady_ = -1;  // < 0: peers mirror this rank; else rank kRank + 1 publishes this ready word
  ncclResult_t gatherResult_ = ncclSuccess;
  ncclResult_t closeGatherResult_ = ncclSuccess;
  std::vector<int> published_;
  std::vector<int> closedPublished_;
  std::vector<void*> epochAllocs_;
  std::set<void*> live_;
  std::vector<ncclPeerInfo> peerInfo_;
  std::unique_ptr<ncclComm> comm_;
};

TEST_F(IpcInitMicrotest, CommInit_LLNotWantedRetainsFullPayloadWithoutEpochAllocation) {
  ScopedHook wanted(g_rcclDdaIpcLLWanted, [](const ncclComm*) { return false; });
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));
  EXPECT_EQ(std::vector<int>{1}, published_);
  EXPECT_TRUE(epochAllocs_.empty());
  ExpectDdaWithoutEpochCells();
}

TEST_F(IpcInitMicrotest, CommInit_AllRanksReady_KeepsEpochCells) {
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{2}, published_);
  EXPECT_NE(nullptr, comm_->ddaIpcMemHandler);
  ASSERT_EQ(1u, epochAllocs_.size());
  EXPECT_EQ(epochAllocs_[0], comm_->ddaLLEpochDev);
  EXPECT_EQ(kEpochBytes / sizeof(uint32_t), static_cast<size_t>(comm_->ddaLLEpochLen));
  // Zeroed cells make the first LL flag 1.
  for (int i = 0; i < comm_->ddaLLEpochLen; ++i) {
    EXPECT_EQ(0u, comm_->ddaLLEpochDev[i]) << "cell " << i;
  }
}

// The Simple paths see the scratch below the LL region; DDA Broadcast LL banks sit in the region.
TEST_F(IpcInitMicrotest, CommInit_KeepsTheLLRegionOutOfSimpleScratch) {
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  ASSERT_NE(nullptr, comm_->ddaScratch);
  EXPECT_EQ(static_cast<size_t>(DDA_IPC_BUFFER_SIZE) - dda::common::kDdaIpcLLRegionBytes, comm_->ddaScratchBytes);
}

// Both fills go on init's own stream, and a sync of it lands before the ready gather, so no first kernel races them.
TEST_F(IpcInitMicrotest, CommInit_ZeroFillsOnItsOwnStreamAndSyncsBeforeTheReadyGather) {
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  ASSERT_EQ(4u, steps_.size());
  EXPECT_EQ(Step::Memset, steps_[0].step);
  EXPECT_EQ(comm_->ddaScratch, steps_[0].dst);
  EXPECT_EQ(static_cast<size_t>(DDA_IPC_BUFFER_SIZE), steps_[0].bytes);
  EXPECT_EQ(Step::Memset, steps_[1].step);
  EXPECT_EQ(static_cast<void*>(comm_->ddaLLEpochDev), steps_[1].dst);
  EXPECT_EQ(kEpochBytes, steps_[1].bytes);
  EXPECT_EQ(Step::Sync, steps_[2].step);
  EXPECT_EQ(Step::Gather, steps_[3].step);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(kZeroStream, steps_[i].stream) << "step " << i;
  }
  EXPECT_EQ(0, steps_[0].value);
  EXPECT_EQ(0, steps_[1].value);
  // Non-blocking, so the fills do not wait on, or sync, the app's work on the null stream.
  EXPECT_EQ(std::vector<unsigned>{hipStreamNonBlocking}, streamFlags_);
}

TEST_F(IpcInitMicrotest, CommInit_ScratchFillFails_PublishesItAndSkipsDdaIpc) {
  failScratchFill_ = true;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{0}, published_);
  EXPECT_TRUE(epochAllocs_.empty());
  ExpectNoDda();
}

// No stream, so nothing is filled, synced or destroyed; the rank still joins the gather.
TEST_F(IpcInitMicrotest, CommInit_ZeroStreamCreateFails_PublishesItAndSkipsDdaIpc) {
  streamCreateResult_ = hipErrorOutOfMemory;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{0}, published_);
  ASSERT_EQ(2u, steps_.size());
  EXPECT_EQ(Step::Gather, steps_[0].step);
  EXPECT_EQ(Step::Gather, steps_[1].step);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, CommInit_ZeroFillSyncFails_PublishesItAndSkipsDdaIpc) {
  syncResult_ = hipErrorInvalidValue;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, CommInit_EpochFillFails_PublishesItAndDropsOnlyTheCells) {
  failEpochFill_ = true;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{1}, published_);
  ExpectDdaWithoutEpochCells();
}

// The peer table holds each rank's LL region base after its scratch base; ddaLLRegion addresses them, region-sized.
TEST_F(IpcInitMicrotest, CommInit_PeerTableAddsTheLLRegionBases) {
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  ASSERT_NE(nullptr, comm_->ddaPeerPtrsDev);
  ASSERT_NE(nullptr, comm_->ddaPeerPtrsHost);
  char* const* table = static_cast<char* const*>(comm_->ddaPeerPtrsDev);
  for (int r = 0; r < kNRanks; ++r) {
    // Distinct per-peer bases, so an entry built from another rank's base fails.
    char* base = static_cast<char*>(r == kRank ? comm_->ddaScratch : FakePeerBase(r));
    EXPECT_EQ(base, table[r]) << "rank " << r;
    EXPECT_EQ(base, static_cast<char*>(comm_->ddaPeerPtrsHost[r])) << "rank " << r;
    EXPECT_EQ(base + (DDA_IPC_BUFFER_SIZE - dda::common::kDdaIpcLLRegionBytes), table[kNRanks + r]) << "rank " << r;
  }
  const nccl_dda_detail::DdaLLRegion region = nccl_dda_detail::ddaLLRegion(comm_.get());
  EXPECT_EQ(static_cast<void**>(comm_->ddaPeerPtrsDev) + kNRanks, region.peers);
  EXPECT_EQ(dda::common::ddaBankSize(dda::common::kDdaIpcLLRegionBytes), region.bank);
}

// The init fill zeroes the whole LL region, so no LL line left in reused memory can match a first flag.
TEST_F(IpcInitMicrotest, CommInit_ZeroFillCoversTheLLRegion) {
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  ASSERT_NE(nullptr, comm_->ddaPeerPtrsDev);
  const char* region = static_cast<char* const*>(comm_->ddaPeerPtrsDev)[kNRanks + kRank];
  const std::vector<char> zeros(dda::common::kDdaIpcLLRegionBytes, 0);
  EXPECT_EQ(0, std::memcmp(zeros.data(), region, zeros.size()));
}

TEST_F(IpcInitMicrotest, CommInit_LocalEpochAllocFails_PublishesItAndDropsOnlyTheCells) {
  failEpochAlloc_ = true;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{1}, published_);
  ExpectDdaWithoutEpochCells();
}

// The rank-uniform part: this rank's cells were allocated, but a peer's were not.
TEST_F(IpcInitMicrotest, CommInit_PeerEpochAllocFails_FreesLocalCells) {
  peerReady_ = 1;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{2}, published_);
  ASSERT_EQ(1u, epochAllocs_.size());
  EXPECT_EQ(0u, live_.count(epochAllocs_[0]));
  ExpectDdaWithoutEpochCells();
}

TEST_F(IpcInitMicrotest, CommInit_PeerBarrierFails_SkipsDdaIpc) {
  peerReady_ = 0;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{2}, published_);
  ExpectNoDda();
  EXPECT_TRUE(live_.empty());
}

TEST_F(IpcInitMicrotest, CommInit_LocalBarrierFails_StillJoinsTheReadyGather) {
  g_ipcBarrierFails = true;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{0}, published_);
  EXPECT_TRUE(epochAllocs_.empty());
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, CommInit_ReadyGatherFails_ClosesImportsAndReportsSystemError) {
  gatherResult_ = ncclRemoteError;

  EXPECT_EQ(ncclSystemError, ncclDdaIpcCommInit(comm_.get()));

  ExpectNoDda();
  EXPECT_TRUE(live_.empty());
}

// Banked scratch: arch table, RCCL_DDA_IPC_BANKED_SCRATCH, rank-uniform agreement, single node only.

TEST_F(IpcInitMicrotest, CommInit_ArchTableOn_PutsBothBanksBelowTheLLRegion) {
  comm_->archThresholds = &kBankedArch;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{nccl_dda_detail::ddaIpcReadyWord(2, true)}, published_);
  ExpectBankedLayout();
}

TEST_F(IpcInitMicrotest, CommInit_ArchTableOff_KeepsThePayloadUpToTheLLRegion) {
  comm_->archThresholds = &kUnbankedArch;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{2}, published_);
  ExpectUnbanked();
}

TEST_F(IpcInitMicrotest, CommInit_NoArchTable_KeepsThePayloadUpToTheLLRegion) {
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{2}, published_);
  ExpectUnbanked();
}

TEST_F(IpcInitMicrotest, CommInit_EnvOff_OverridesTheArchTable) {
  comm_->archThresholds = &kBankedArch;
  g_loadParam = ParamOverride({{"RCCL_DDA_IPC_BANKED_SCRATCH", 0}});

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{2}, published_);
  ExpectUnbanked();
}

TEST_F(IpcInitMicrotest, CommInit_DdaDisabled_DoesNotReserveDefaultBanks) {
  comm_->archThresholds = &kBankedArch;
  g_rcclParamDdaEnable = 0;
  ScopedHook wanted(g_rcclDdaIpcLLWanted, [](const ncclComm*) { return false; });

  ASSERT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{1}, published_);
  ExpectUnbanked(false);
}

TEST_F(IpcInitMicrotest, CommInit_DdaDisabled_OverridesForcedBanks) {
  comm_->archThresholds = &kUnbankedArch;
  g_rcclParamDdaEnable = 0;
  g_loadParam = ParamOverride({{"RCCL_DDA_IPC_BANKED_SCRATCH", 1}});
  ScopedHook wanted(g_rcclDdaIpcLLWanted, [](const ncclComm*) { return false; });

  ASSERT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{1}, published_);
  ExpectUnbanked(false);
}

// An explicit override enables banking even when the architecture table leaves it off.
TEST_F(IpcInitMicrotest, CommInit_EnvOn_OverridesTheArchTable) {
  comm_->archThresholds = &kUnbankedArch;
  g_loadParam = ParamOverride({{"RCCL_DDA_IPC_BANKED_SCRATCH", 1}});

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{nccl_dda_detail::ddaIpcReadyWord(2, true)}, published_);
  ExpectBankedLayout();
}

// The rank-uniform part: this rank wants banks, a peer does not, so every rank runs unbanked.
TEST_F(IpcInitMicrotest, CommInit_PeerWithoutBanks_RunsUnbanked) {
  comm_->archThresholds = &kBankedArch;
  peerReady_ = nccl_dda_detail::ddaIpcReadyWord(2, false);

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{nccl_dda_detail::ddaIpcReadyWord(2, true)}, published_);
  ExpectUnbanked();
}

TEST_F(IpcInitMicrotest, CommInit_BankedWithoutLocalEpochs_ReclaimsLLRegion) {
  comm_->archThresholds = &kBankedArch;
  failEpochAlloc_ = true;
  const uint64_t before = allocTracker[comm_->cudaDev].totalAllocSize;

  ASSERT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{nccl_dda_detail::ddaIpcReadyWord(1, true)}, published_);
  ExpectDdaWithoutEpochCells();
  ExpectBankedLayout(false);
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommFini(comm_.get()));
  EXPECT_EQ(before, allocTracker[comm_->cudaDev].totalAllocSize);
  EXPECT_TRUE(live_.empty());
}

TEST_F(IpcInitMicrotest, CommInit_BankedWithLLDisabled_DoesNotAllocateEpochs) {
  comm_->archThresholds = &kBankedArch;
  ScopedHook wanted(g_rcclDdaIpcLLWanted, [](const ncclComm*) { return false; });

  ASSERT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{nccl_dda_detail::ddaIpcReadyWord(1, true)}, published_);
  EXPECT_TRUE(epochAllocs_.empty());
  ExpectDdaWithoutEpochCells();
  ExpectBankedLayout(false);
}

TEST_F(IpcInitMicrotest, CommInit_BankedWithPeerWithoutEpochs_ReclaimsLLRegion) {
  comm_->archThresholds = &kBankedArch;
  peerReady_ = nccl_dda_detail::ddaIpcReadyWord(1, true);

  ASSERT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{nccl_dda_detail::ddaIpcReadyWord(2, true)}, published_);
  ASSERT_EQ(1u, epochAllocs_.size());
  EXPECT_EQ(0u, live_.count(epochAllocs_.front()));
  ExpectDdaWithoutEpochCells();
  ExpectBankedLayout(false);
}

TEST_F(IpcInitMicrotest, CommInit_PeerWithoutEpochsOrBanks_ReclaimsBothRegions) {
  comm_->archThresholds = &kBankedArch;
  peerReady_ = nccl_dda_detail::ddaIpcReadyWord(1, false);

  ASSERT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{nccl_dda_detail::ddaIpcReadyWord(2, true)}, published_);
  ExpectDdaWithoutEpochCells();
  ExpectUnbanked(false);
}

TEST_F(IpcInitMicrotest, CommInit_BankedWithFailedPeerBarrier_SkipsDdaIpc) {
  comm_->archThresholds = &kBankedArch;
  peerReady_ = nccl_dda_detail::ddaIpcReadyWord(0, true);

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  ExpectNoDda();
  EXPECT_TRUE(live_.empty());
}

// Multi-node never sets up DDA IPC, so it has no staging banks even with the arch table and the env on.
TEST_F(IpcInitMicrotest, CommInit_MultiNode_SkipsDdaIpcAndStagingBanks) {
  comm_->archThresholds = &kBankedArch;
  comm_->nNodes = 2;
  g_loadParam = ParamOverride({{"RCCL_DDA_IPC_BANKED_SCRATCH", 1}});

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_TRUE(published_.empty());
  EXPECT_TRUE(steps_.empty());
  ExpectNoDda(false);
}

// Banking only lowers ddaScratchBytes; fini still untracks and frees the whole allocation.
TEST_F(IpcInitMicrotest, CommFini_Banked_UntracksTheWholeScratch) {
  comm_->archThresholds = &kBankedArch;
  const uint64_t before = allocTracker[comm_->cudaDev].totalAllocSize;

  ASSERT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));
  ASSERT_EQ(232 * kMiB, comm_->ddaScratchBytes);
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommFini(comm_.get()));

  EXPECT_EQ(before, allocTracker[comm_->cudaDev].totalAllocSize);
  EXPECT_TRUE(live_.empty());
}

// Pure helpers: staging bank parity and layout, call banking, ready-word agreement.

TEST(DdaIpcBankedScratchMicrotest, BankAlternatesEveryCallIncludingAcrossTheWrap) {
  for (uint32_t call : {0u, 1u, 2u, 0x7FFFFFFFu, 0xFFFFFFFEu, 0xFFFFFFFFu}) {
    EXPECT_NE(dda::common::ipcStagingBankOfCall(call), dda::common::ipcStagingBankOfCall(call + 1)) << "call " << call;
    EXPECT_EQ(dda::common::ipcStagingBankOfCall(call), dda::common::ipcStagingBankOfCall(call + 2)) << "call " << call;
  }
  EXPECT_EQ(0, dda::common::ipcStagingBankOfCall(0));
}

TEST(DdaIpcBankedScratchMicrotest, OnlyTheLastBlockToCountInBumpsTheCall) {
  EXPECT_TRUE(dda::common::ipcStagingBankLastArrival(0, 1));
  EXPECT_TRUE(dda::common::ipcStagingBankLastArrival(23, 24));
  EXPECT_FALSE(dda::common::ipcStagingBankLastArrival(22, 24));
  EXPECT_FALSE(dda::common::ipcStagingBankLastArrival(0, 24));
  EXPECT_FALSE(dda::common::ipcStagingBankLastArrival(~0u, 1));
}

TEST(DdaIpcBankedScratchMicrotest, OnlyUnsetFollowsTheArchTableAndAnyOtherNonZeroIsOn) {
  EXPECT_TRUE(nccl_dda_detail::ddaIpcBankedScratchWanted(-1, true));
  EXPECT_FALSE(nccl_dda_detail::ddaIpcBankedScratchWanted(-1, false));
  EXPECT_FALSE(nccl_dda_detail::ddaIpcBankedScratchWanted(0, true));
  EXPECT_TRUE(nccl_dda_detail::ddaIpcBankedScratchWanted(1, false));
  EXPECT_TRUE(nccl_dda_detail::ddaIpcBankedScratchWanted(2, false));
  EXPECT_TRUE(nccl_dda_detail::ddaIpcBankedScratchWanted(-2, false));
}

// Spelled out: payload, bank 0, bank 1 and the LL region tile the 256 MiB allocation without overlap.
TEST(DdaIpcBankedScratchMicrotest, PayloadBanksAndLLRegionTileTheScratch) {
  const size_t scratch = 256 * kMiB;
  EXPECT_EQ(248 * kMiB, nccl_dda_detail::ddaIpcPayloadBytes(scratch, false));
  EXPECT_EQ(232 * kMiB, nccl_dda_detail::ddaIpcPayloadBytes(scratch, true));
  EXPECT_EQ(232 * kMiB, nccl_dda_detail::ddaIpcStagingBankOffset(scratch, 0));
  EXPECT_EQ(240 * kMiB, nccl_dda_detail::ddaIpcStagingBankOffset(scratch, 1));
  EXPECT_EQ(scratch - dda::common::kDdaIpcLLRegionBytes,
            nccl_dda_detail::ddaIpcStagingBankOffset(scratch, 1) + nccl_dda_detail::kDdaIpcStagingBankBytes);
  EXPECT_EQ(256 * kMiB, nccl_dda_detail::ddaIpcPayloadBytes(scratch, false, false));
  EXPECT_EQ(240 * kMiB, nccl_dda_detail::ddaIpcPayloadBytes(scratch, true, false));
  EXPECT_EQ(248 * kMiB, nccl_dda_detail::ddaIpcStagingBankOffset(scratch, 2));
  EXPECT_EQ(nccl_dda_detail::ddaIpcPayloadBytes(scratch, true, false),
            nccl_dda_detail::ddaIpcStagingBankOffset(scratch, 1));
  EXPECT_EQ(scratch, nccl_dda_detail::ddaIpcStagingBankOffset(scratch, 2) +
                       nccl_dda_detail::kDdaIpcStagingBankBytes);
}

// The architecture tables' full-message caps fit the payload and their AllGather shards fit one bank.
TEST(DdaIpcBankedScratchMicrotest, EveryDefaultCapFitsTheBankedLayout) {
  void* table[2 * kNRanks] = {};
  DdaIpcBarrierState state;
  state.stagingBankBytes = nccl_dda_detail::kDdaIpcStagingBankBytes;
  state.stagingBankPeerPtrsDev = table;
  // Host-copy footprints (AR tree, RS and A2A host copy) stage the whole message below the banks.
  for (const char* arch : {"gfx950", "gfx942", "gfx1200", "gfx1201"}) {
    SCOPED_TRACE(arch);
    const rcclArchThresholds* thresholds = rcclGetArchThresholds(arch);
    ASSERT_NE(nullptr, thresholds);
    EXPECT_TRUE(thresholds->ddaIpcBankedScratch);
    for (ncclFunc_t function : {ncclFuncAllReduce, ncclFuncAllGather, ncclFuncReduceScatter, ncclFuncAlltoAll}) {
      const size_t cap = std::max(thresholds->ddaVmmMax[function], thresholds->ddaVmmMaxGraph[function]);
      EXPECT_LE(cap, nccl_dda_detail::ddaIpcPayloadBytes(DDA_IPC_BUFFER_SIZE, true))
        << "collective " << function;
    }
    const size_t allGatherCap = std::max(thresholds->ddaVmmMax[ncclFuncAllGather],
                                       thresholds->ddaVmmMaxGraph[ncclFuncAllGather]);
    EXPECT_TRUE(nccl_dda_detail::ddaIpcCallBanked(&state, allGatherCap / kNRanks));
  }
  // In-kernel footprints: AR flat <= 256K, AG shard = total / 8, RS in-kernel < 8M, A2A in-kernel < 64K.
  EXPECT_TRUE(nccl_dda_detail::ddaIpcCallBanked(&state, 256 * 1024));
  EXPECT_TRUE(nccl_dda_detail::ddaIpcCallBanked(&state, 8 * kMiB - 16));
  EXPECT_TRUE(nccl_dda_detail::ddaIpcCallBanked(&state, 64 * 1024 - 16));
}

TEST(DdaIpcBankedScratchMicrotest, OnlyStagingThatFitsABankIsBanked) {
  void* table[2 * kNRanks] = {};
  DdaIpcBarrierState state;
  state.stagingBankBytes = 8 * kMiB;
  state.stagingBankPeerPtrsDev = table;
  EXPECT_TRUE(nccl_dda_detail::ddaIpcCallBanked(&state, 8 * kMiB));
  EXPECT_FALSE(nccl_dda_detail::ddaIpcCallBanked(&state, 8 * kMiB + 16));

  state.stagingBankPeerPtrsDev = nullptr;
  EXPECT_FALSE(nccl_dda_detail::ddaIpcCallBanked(&state, 16));
  EXPECT_FALSE(nccl_dda_detail::ddaIpcCallBanked(nullptr, 16));
}

TEST(DdaIpcBankedScratchMicrotest, ReadyWordsAgreeOnTheLowestReadyAndBankOnlyIfAllRanksDo) {
  std::vector<int> words(kNRanks, nccl_dda_detail::ddaIpcReadyWord(2, true));
  int ready = -1;
  bool banked = false;
  nccl_dda_detail::ddaIpcAgreeReadyWords(words.data(), kNRanks, &ready, &banked);
  EXPECT_EQ(2, ready);
  EXPECT_TRUE(banked);

  words[5] = nccl_dda_detail::ddaIpcReadyWord(1, true);
  nccl_dda_detail::ddaIpcAgreeReadyWords(words.data(), kNRanks, &ready, &banked);
  EXPECT_EQ(1, ready);
  EXPECT_TRUE(banked);

  words[0] = nccl_dda_detail::ddaIpcReadyWord(2, false);
  nccl_dda_detail::ddaIpcAgreeReadyWords(words.data(), kNRanks, &ready, &banked);
  EXPECT_EQ(1, ready);
  EXPECT_FALSE(banked);
}

TEST(DdaIpcBankedScratchMicrotest, UnbankedReadyWordIsThePlainReadyLevel) {
  for (int ready = 0; ready <= 2; ++ready) {
    EXPECT_EQ(ready, nccl_dda_detail::ddaIpcReadyWord(ready, false));
  }
}

TEST_F(IpcInitMicrotest, CommInit_CloseGatherFails_RetainsExportAndReportsSystemError) {
  streamCreateResult_ = hipErrorOutOfMemory;
  closeGatherResult_ = ncclRemoteError;

  EXPECT_EQ(ncclSystemError, ncclDdaIpcCommInit(comm_.get()));

  ExpectNoDda();
  EXPECT_EQ(1u, live_.size());
  for (void* allocation : live_) {
    std::free(allocation);
  }
  live_.clear();
}

TEST_F(IpcInitMicrotest, CommInit_PeerTableAllocFails_StillJoinsTheCollectives) {
  failPeerTableAlloc_ = true;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(1, g_ipcBarrierInits);
  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, CommInit_ScratchAllocFails_StillJoinsTheCollectives) {
  failScratchAlloc_ = true;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(1, g_exchanges);
  EXPECT_EQ(1, g_ipcBarrierInits);
  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, CommInit_ExchangeFails_StillJoinsTheCollectives) {
  g_exchangeFails = true;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(1, g_ipcBarrierInits);
  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, CommInit_DevicePeerTableCopyFails_PublishesItAndSkipsDdaIpc) {
  failCopyKind_ = hipMemcpyHostToDevice;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, CommInit_HostPeerTableCopyFails_PublishesItAndSkipsDdaIpc) {
  failCopyKind_ = hipMemcpyHostToHost;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, CommInit_PushTierOff_AllocatesNoPushBuffer) {
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  ASSERT_NE(nullptr, comm_->ddaIpcBarrierState);
  EXPECT_EQ(nullptr, comm_->ddaIpcBarrierState->pushBuf);
  EXPECT_EQ(nullptr, comm_->ddaIpcBarrierState->pushPeerPtrsDev);
  EXPECT_TRUE(closedPublished_.empty());
  EXPECT_FALSE(nccl_dda_detail::ddaIpcPushFits(comm_->ddaIpcBarrierState, 16 * 1024));
}

TEST_F(IpcInitMicrotest, CommInit_PushTierOn_MapsAZeroedFineGrainedPushBuffer) {
  g_pushMinBytes = 16 * 1024;
  std::vector<std::pair<size_t, unsigned>> allocs;
  g_hipExtMallocWithFlags = [this, &allocs](void** ptr, size_t size, unsigned flags) {
    allocs.push_back({size, flags});
    return Alloc(ptr, size);
  };

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  const DdaIpcBarrierState* state = comm_->ddaIpcBarrierState;
  ASSERT_NE(nullptr, state);
  ASSERT_NE(nullptr, state->pushBuf);
  ASSERT_EQ(2u, allocs.size());
  EXPECT_EQ(nccl_dda_detail::kDdaIpcPushBufferBytes, allocs[1].first);
  EXPECT_EQ(static_cast<unsigned>(hipDeviceMallocFinegrained), allocs[1].second);
  // Peers' stores land in a zeroed buffer, so the first store-barrier wait cannot pass on stale flags.
  const auto* bytes = static_cast<const unsigned char*>(state->pushBuf);
  EXPECT_TRUE(std::all_of(bytes, bytes + nccl_dda_detail::kDdaIpcPushBufferBytes, [](unsigned char b) { return b == 0; }));
  void* const* peers = static_cast<void* const*>(state->pushPeerPtrsDev);
  ASSERT_NE(nullptr, peers);
  for (int r = 0; r < kNRanks; ++r) {
    EXPECT_EQ(r == kRank ? state->pushBuf : FakePeerBase(r), peers[r]) << "rank " << r;
  }
  EXPECT_EQ(std::vector<int>{1}, closedPublished_);
  EXPECT_TRUE(nccl_dda_detail::ddaIpcPushFits(state, nccl_dda_detail::kDdaIpcPushDataBytes / 2));
  EXPECT_FALSE(nccl_dda_detail::ddaIpcPushFits(state, nccl_dda_detail::kDdaIpcPushDataBytes / 2 + 16));
}

TEST_F(IpcInitMicrotest, CommInit_PushBufferAllocFails_KeepsDdaWithoutThePushTier) {
  g_pushMinBytes = 16 * 1024;
  g_hipExtMallocWithFlags = [this](void** ptr, size_t size, unsigned) {
    if (size == nccl_dda_detail::kDdaIpcPushBufferBytes) {
      *ptr = nullptr;
      return hipErrorOutOfMemory;
    }
    return Alloc(ptr, size);
  };

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  ASSERT_NE(nullptr, comm_->ddaScratch);
  const DdaIpcBarrierState* state = comm_->ddaIpcBarrierState;
  ASSERT_NE(nullptr, state);
  EXPECT_EQ(nullptr, state->pushBuf);
  EXPECT_EQ(nullptr, state->pushPeerPtrsDev);
  EXPECT_EQ(nullptr, state->pushHandler);
  // This rank publishes its failure, then that its (empty) mappings are closed.
  EXPECT_EQ((std::vector<int>{0, 1}), closedPublished_);
}

}  // namespace

// ipc_init.cu references this via RCCL_PARAM_DECLARE; this binary does not link enqueue.cc.
int64_t rcclParamAddonDoneEventOrdering() { return 1; }
size_t rcclDdaIpcArPushMinBytes(const ncclComm*) { return g_pushMinBytes; }
