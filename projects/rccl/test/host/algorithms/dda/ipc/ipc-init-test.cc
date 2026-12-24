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

#include "fakes/bootstrap_stubs.h"
#include "fakes/hip_fakes.h"
#include "fakes/utils_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/param_redirect.h"  // RCCL_DDA_IPC_BANKED_SCRATCH per test through g_loadParam
#include "fakes/rccl_wrap_fakes.h"

#include "algorithms/dda/dda_init_detail.h"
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
constexpr int kCuCount = 256;
void* const kBootstrap = reinterpret_cast<void*>(0xB007);
char kGfx950[] = "gfx950";
// Device peer table: scratch bases, then the bank 0 and bank 1 bases.
constexpr size_t kPeerTableBytes = 3 * kNRanks * sizeof(void*);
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
    g_ipcBarrierFails = false;
    g_ipcBarrierInits = 0;
    g_exchangeFails = false;
    g_exchanges = 0;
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
      ++mallocs_;
      if (size == kPeerTableBytes && failPeerTableAlloc_) {
        *ptr = nullptr;
        return hipErrorOutOfMemory;
      }
      return Alloc(ptr, size);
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
    // Init needs no fill: nothing reads the scratch before a collective writes it.
    g_hipStreamCreateWithFlags = [this](hipStream_t*, unsigned) {
      ++streamCreates_;
      return hipSuccess;
    };
    g_hipMemsetAsync = [this](void*, int, size_t, hipStream_t) {
      ++memsets_;
      return hipSuccess;
    };
    // Every peer publishes this rank's word unless peerReady_ overrides one.
    g_bootstrapAllGather = [this](void* state, void* allData, int size) {
      EXPECT_EQ(kBootstrap, state);
      EXPECT_EQ(static_cast<int>(sizeof(int)), size);
      auto* slots = static_cast<int*>(allData);
      const bool readyGather = published_.empty();
      (readyGather ? published_ : closedPublished_).push_back(slots[kRank]);
      for (int r = 0; r < kNRanks; ++r) {
        if (r != kRank) {
          slots[r] = slots[kRank];
        }
      }
      if (readyGather && peerReady_ >= 0) {
        slots[kRank + 1] = peerReady_;
      }
      return readyGather ? gatherResult_ : closeGatherResult_;
    };

    peerInfo_.resize(kNRanks);
    for (int r = 0; r < kNRanks; ++r) {
      peerInfo_[r].cudaDev = r;
    }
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
    EXPECT_EQ(0, streamCreates_);
    EXPECT_EQ(0, memsets_);
    EXPECT_TRUE(live_.empty()) << live_.size() << " device allocation(s) leaked";
    g_ipcBarrierFails = false;
    g_loadParam = [](const char*, int64_t deftVal) { return deftVal; };
    ResetBootstrapStubs();
    ResetHipFakes();
    ResetUtilsFakes();
    ResetRcclWrapFakes();
  }

  hipError_t Alloc(void** ptr, size_t size) {
    *ptr = std::malloc(size);
    if (*ptr == nullptr) {
      return hipErrorOutOfMemory;
    }
    std::memset(*ptr, 0xA5, size);
    live_.insert(*ptr);
    return hipSuccess;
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

  // Every peer's scratch base, then its bank 0 and bank 1 bases at 240 and 248 MiB, banked or not.
  void ExpectPeerTable() const {
    ASSERT_NE(nullptr, comm_->ddaPeerPtrsDev);
    ASSERT_NE(nullptr, comm_->ddaPeerPtrsHost);
    char* const* table = static_cast<char* const*>(comm_->ddaPeerPtrsDev);
    for (int r = 0; r < kNRanks; ++r) {
      // Distinct per-peer bases, so an entry built from another rank's base fails.
      char* base = static_cast<char*>(r == kRank ? comm_->ddaScratch : FakePeerBase(r));
      EXPECT_EQ(base, table[r]) << "rank " << r;
      EXPECT_EQ(base, static_cast<char*>(comm_->ddaPeerPtrsHost[r])) << "rank " << r;
      EXPECT_EQ(base + 240 * kMiB, table[kNRanks + r]) << "bank 0, rank " << r;
      EXPECT_EQ(base + 248 * kMiB, table[2 * kNRanks + r]) << "bank 1, rank " << r;
    }
  }

  // DDA IPC ready with no LL state: the epoch cells stay unset and the payload is the scratch below any banks.
  void ExpectDda(bool banked) const {
    EXPECT_NE(nullptr, comm_->ddaIpcMemHandler);
    EXPECT_NE(nullptr, comm_->ddaScratch);
    EXPECT_EQ(nullptr, comm_->ddaLLEpochDev);
    EXPECT_EQ(0, comm_->ddaLLEpochLen);
    const DdaIpcBarrierState* state = comm_->ddaIpcBarrierState;
    ASSERT_NE(nullptr, state);
    EXPECT_EQ(256 * kMiB, state->scratchAllocBytes);
    EXPECT_EQ((banked ? 240 : 256) * kMiB, comm_->ddaScratchBytes);
    EXPECT_EQ(banked ? 8 * kMiB : 0, state->stagingBankBytes);
    void* const* table = static_cast<void* const*>(comm_->ddaPeerPtrsDev);
    EXPECT_EQ(banked ? static_cast<const void*>(table + kNRanks) : nullptr, state->stagingBankPeerPtrsDev);
    ExpectPeerTable();
    EXPECT_EQ(1u, published_.size());
    EXPECT_TRUE(closedPublished_.empty());
  }

  void SetPcieTopology() {
    comm_->cudaDev = kRank;
    for (int r = 0; r < kNRanks; ++r) peerInfo_[r].busId = (r + 1) << 12;
    g_getBusId = [](int dev, int64_t* id) {
      *id = (dev + 1) << 12;
      return ncclSuccess;
    };
    topo_ = std::make_unique<ncclTopoSystem>();
    comm_->topo = topo_.get();
    auto& gpus = topo_->nodes[GPU];
    gpus.count = kNRanks;
    for (int i = 0; i < kNRanks; ++i) {
      gpus.nodes[i].nlinks = 1;
      gpus.nodes[i].links[0].type = LINK_PCI;
    }
  }

  std::unique_ptr<ncclTopoSystem> topo_;
  bool failScratchAlloc_ = false;
  int failCopyKind_ = -1;
  bool failPeerTableAlloc_ = false;
  int mallocs_ = 0;
  int streamCreates_ = 0;
  int memsets_ = 0;
  int peerReady_ = -1;  // < 0: peers mirror this rank; else rank kRank + 1 publishes this ready word
  ncclResult_t gatherResult_ = ncclSuccess;
  ncclResult_t closeGatherResult_ = ncclSuccess;
  std::vector<int> published_;
  std::vector<int> closedPublished_;
  std::set<void*> live_;
  std::vector<ncclPeerInfo> peerInfo_;
  std::unique_ptr<ncclComm> comm_;
};

TEST_F(IpcInitMicrotest, ExchangeRequiresPcieOnlyGfx950) {
  EXPECT_FALSE(ddaPcieOnlyGfx950(comm_.get()));
  SetPcieTopology();
  auto& gpus = topo_->nodes[GPU];
  for (int i = 0; i < kNRanks; ++i) gpus.nodes[i].nlinks = 0;
  EXPECT_FALSE(ddaPcieOnlyGfx950(comm_.get()));
  for (int i = 0; i < kNRanks; ++i) gpus.nodes[i].nlinks = 1;
  EXPECT_TRUE(ddaPcieOnlyGfx950(comm_.get()));

  comm_->nRanks = kNRanks - 1;
  EXPECT_FALSE(ddaPcieOnlyGfx950(comm_.get()));
  comm_->nRanks = kNRanks;
  comm_->nNodes = 2;
  EXPECT_FALSE(ddaPcieOnlyGfx950(comm_.get()));
  comm_->nNodes = 1;
  char gfx942[] = "gfx942";
  comm_->archName = gfx942;
  EXPECT_FALSE(ddaPcieOnlyGfx950(comm_.get()));
  comm_->archName = kGfx950;

  auto& devs = topo_->nodes[DEV];
  devs.count = 1;
  devs.nodes[0].nlinks = 1;
  devs.nodes[0].links[0].type = LINK_NVL;
  EXPECT_FALSE(ddaPcieOnlyGfx950(comm_.get()));
  devs.nodes[0].links[0].type = LINK_PCI;
  EXPECT_TRUE(ddaPcieOnlyGfx950(comm_.get()));
  gpus.nodes[kNRanks - 1].links[0].type = LINK_C2C;
  EXPECT_FALSE(ddaPcieOnlyGfx950(comm_.get()));
  comm_->topo = nullptr;
}

TEST_F(IpcInitMicrotest, ExchangeChecksEveryOutgoingPeer) {
  SetPcieTopology();
  std::set<int> peers;
  g_hipDeviceGetP2PAttribute = [&](int* value, hipDeviceP2PAttr attr, int src, int dst) {
    EXPECT_EQ(hipDevP2PAttrNativeAtomicSupported, attr);
    EXPECT_EQ(kRank, src);
    EXPECT_NE(src, dst);
    peers.insert(dst);
    *value = 1;
    return hipSuccess;
  };
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));
  EXPECT_EQ(kNRanks - 1, static_cast<int>(peers.size()));
  ExpectDda(false);
}

TEST_F(IpcInitMicrotest, ExchangeUsesLocalOrdinalsAndPciFunctions) {
  SetPcieTopology();
  // Local device 0 is a nonmember partition on the same physical GPU as rank 0.
  g_deviceCount = kNRanks + 1;
  peerInfo_[0].busId = 0x1001;
  g_getBusId = [](int dev, int64_t* id) {
    *id = dev == kNRanks ? 0x1001 : (dev + 1) << 12;
    return ncclSuccess;
  };
  std::set<int> peers;
  g_hipDeviceCanAccessPeer = [](int* can, int src, int dst) {
    *can = src != 0 && dst != 0;
    return hipSuccess;
  };
  g_hipDeviceGetP2PAttribute = [&](int* value, hipDeviceP2PAttr, int src, int dst) {
    EXPECT_EQ(kRank, src);
    peers.insert(dst);
    *value = 1;
    return hipSuccess;
  };
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));
  EXPECT_EQ((std::set<int>{2, 3, 4, 5, 6, 7, 8}), peers);
  ExpectDda(false);
}

TEST_F(IpcInitMicrotest, ExchangeMissingLocalPeerVotesAgainstDda) {
  SetPcieTopology();
  peerInfo_[0].busId = 0x1001;
  g_hipDeviceGetP2PAttribute = [](int* value, hipDeviceP2PAttr, int, int) {
    *value = 1;
    return hipSuccess;
  };
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));
  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, ExchangeAmbiguousLocalPeerVotesAgainstDda) {
  SetPcieTopology();
  g_deviceCount = kNRanks + 1;
  g_getBusId = [](int dev, int64_t* id) {
    *id = dev == kNRanks ? 0x1000 : (dev + 1) << 12;
    return ncclSuccess;
  };
  g_hipDeviceGetP2PAttribute = [](int* value, hipDeviceP2PAttr, int, int) {
    *value = 1;
    return hipSuccess;
  };
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));
  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, MissingPeerAtomicsVotesAgainstDda) {
  SetPcieTopology();
  g_hipDeviceGetP2PAttribute = [](int* value, hipDeviceP2PAttr, int, int dst) {
    *value = dst != kNRanks - 1;
    return hipSuccess;
  };
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));
  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, PeerAtomicQueryFailureVotesAgainstDda) {
  SetPcieTopology();
  g_hipDeviceGetP2PAttribute = [](int*, hipDeviceP2PAttr, int, int) { return hipErrorInvalidValue; };
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));
  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

// Ready is 1 with no LL epoch cells and no zero fill; the device allocations are the scratch and the peer table.
TEST_F(IpcInitMicrotest, CommInit_AllRanksReady_SetsUpWithoutLLState) {
  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{1}, published_);
  EXPECT_EQ(1, mallocs_);
  EXPECT_EQ(2u, live_.size());
  ExpectDda(false);
  // The IPC path runs no LL or LL128 tier, so it leaves both scratch regions empty.
  for (const ncclDdaScratchRegion* region : {&comm_->ddaRegionLL, &comm_->ddaRegionLL128}) {
    EXPECT_EQ(nullptr, region->self);
    EXPECT_EQ(0u, region->bytes);
    EXPECT_EQ(nullptr, region->peersDev);
    EXPECT_EQ(nullptr, region->peersHost);
  }
}

TEST_F(IpcInitMicrotest, CommInit_PeerBarrierFails_SkipsDdaIpc) {
  peerReady_ = 0;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{1}, published_);
  ExpectNoDda();
  EXPECT_TRUE(live_.empty());
}

TEST_F(IpcInitMicrotest, CommInit_LocalBarrierFails_StillJoinsTheReadyGather) {
  g_ipcBarrierFails = true;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{0}, published_);
  ExpectNoDda();
}

TEST_F(IpcInitMicrotest, CommInit_ReadyGatherFails_ClosesImportsAndReportsSystemError) {
  gatherResult_ = ncclRemoteError;

  EXPECT_EQ(ncclSystemError, ncclDdaIpcCommInit(comm_.get()));

  ExpectNoDda();
  EXPECT_TRUE(live_.empty());
}

// Banked scratch: arch table, RCCL_DDA_IPC_BANKED_SCRATCH, rank-uniform agreement, single node only.

TEST_F(IpcInitMicrotest, CommInit_ArchTableOn_PutsBothBanksAtTheTop) {
  comm_->archThresholds = &kBankedArch;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{nccl_dda_detail::ddaIpcReadyWord(1, true)}, published_);
  ExpectDda(true);
}

TEST_F(IpcInitMicrotest, CommInit_ArchTableOff_KeepsTheWholeScratch) {
  comm_->archThresholds = &kUnbankedArch;

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{1}, published_);
  ExpectDda(false);
}

TEST_F(IpcInitMicrotest, CommInit_EnvOff_OverridesTheArchTable) {
  comm_->archThresholds = &kBankedArch;
  g_loadParam = ParamOverride({{"RCCL_DDA_IPC_BANKED_SCRATCH", 0}});

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{1}, published_);
  ExpectDda(false);
}

TEST_F(IpcInitMicrotest, CommInit_DdaDisabled_DoesNotReserveDefaultBanks) {
  comm_->archThresholds = &kBankedArch;
  g_rcclParamDdaEnable = 0;

  ASSERT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{1}, published_);
  ExpectDda(false);
}

TEST_F(IpcInitMicrotest, CommInit_DdaDisabled_OverridesForcedBanks) {
  comm_->archThresholds = &kUnbankedArch;
  g_rcclParamDdaEnable = 0;
  g_loadParam = ParamOverride({{"RCCL_DDA_IPC_BANKED_SCRATCH", 1}});

  ASSERT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{1}, published_);
  ExpectDda(false);
}

// An explicit override enables banking even when the architecture table leaves it off.
TEST_F(IpcInitMicrotest, CommInit_EnvOn_OverridesTheArchTable) {
  comm_->archThresholds = &kUnbankedArch;
  g_loadParam = ParamOverride({{"RCCL_DDA_IPC_BANKED_SCRATCH", 1}});

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{nccl_dda_detail::ddaIpcReadyWord(1, true)}, published_);
  ExpectDda(true);
}

// The rank-uniform part: this rank wants banks, a peer does not, so every rank runs unbanked.
TEST_F(IpcInitMicrotest, CommInit_PeerWithoutBanks_RunsUnbanked) {
  comm_->archThresholds = &kBankedArch;
  peerReady_ = nccl_dda_detail::ddaIpcReadyWord(1, false);

  EXPECT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));

  EXPECT_EQ(std::vector<int>{nccl_dda_detail::ddaIpcReadyWord(1, true)}, published_);
  ExpectDda(false);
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
  ExpectNoDda(false);
}

// Banking only lowers ddaScratchBytes; fini still untracks and frees the whole allocation.
TEST_F(IpcInitMicrotest, CommFini_Banked_UntracksTheWholeScratch) {
  comm_->archThresholds = &kBankedArch;
  const uint64_t before = allocTracker[comm_->cudaDev].totalAllocSize;

  ASSERT_EQ(ncclSuccess, ncclDdaIpcCommInit(comm_.get()));
  ASSERT_EQ(240 * kMiB, comm_->ddaScratchBytes);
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

// Spelled out: payload, bank 0 and bank 1 tile the 256 MiB allocation without overlap.
TEST(DdaIpcBankedScratchMicrotest, PayloadAndBanksTileTheScratch) {
  const size_t scratch = 256 * kMiB;
  EXPECT_EQ(256 * kMiB, nccl_dda_detail::ddaIpcPayloadBytes(scratch, false));
  EXPECT_EQ(240 * kMiB, nccl_dda_detail::ddaIpcPayloadBytes(scratch, true));
  EXPECT_EQ(240 * kMiB, nccl_dda_detail::ddaIpcStagingBankOffset(scratch, 0));
  EXPECT_EQ(248 * kMiB, nccl_dda_detail::ddaIpcStagingBankOffset(scratch, 1));
  EXPECT_EQ(scratch, nccl_dda_detail::ddaIpcStagingBankOffset(scratch, 1) + nccl_dda_detail::kDdaIpcStagingBankBytes);
  EXPECT_EQ(kNRanks, nccl_dda_detail::kDdaIpcStagingBankPeerIndex);
  EXPECT_EQ(3 * kNRanks, nccl_dda_detail::kDdaIpcPeerTableEntries);
}

// The architecture tables' full-message caps fit the payload and their AllGather shards fit one bank.
TEST(DdaIpcBankedScratchMicrotest, EveryDefaultCapFitsTheBankedLayout) {
  void* table[2 * kNRanks] = {};
  DdaIpcBarrierState state;
  state.stagingBankBytes = nccl_dda_detail::kDdaIpcStagingBankBytes;
  state.stagingBankPeerPtrsDev = table;
  // Host-copy footprints (AR tree, RS and A2A host copy) stage the whole message below the banks.
  for (const char* arch : {"gfx950", "gfx942"}) {
    SCOPED_TRACE(arch);
    const rcclArchThresholds* thresholds = rcclGetArchThresholds(arch);
    ASSERT_NE(nullptr, thresholds);
    EXPECT_TRUE(thresholds->ddaIpcBankedScratch);
    for (ncclFunc_t function :
         {ncclFuncBroadcast, ncclFuncAllReduce, ncclFuncAllGather, ncclFuncReduceScatter, ncclFuncAlltoAll}) {
      const size_t cap = std::max(thresholds->ddaVmmMax[function], thresholds->ddaVmmMaxGraph[function]);
      EXPECT_LE(cap, nccl_dda_detail::ddaIpcPayloadBytes(DDA_IPC_BUFFER_SIZE, true)) << "collective " << function;
    }
    const size_t allGatherCap =
      std::max(thresholds->ddaVmmMax[ncclFuncAllGather], thresholds->ddaVmmMaxGraph[ncclFuncAllGather]);
    EXPECT_TRUE(nccl_dda_detail::ddaIpcCallBanked(&state, allGatherCap / kNRanks));
    // Broadcast stages its whole message in the root's staging, so its cap fits one bank.
    EXPECT_TRUE(nccl_dda_detail::ddaIpcCallBanked(&state, thresholds->ddaVmmMax[ncclFuncBroadcast]));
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
  std::vector<int> words(kNRanks, nccl_dda_detail::ddaIpcReadyWord(1, true));
  int ready = -1;
  bool banked = false;
  nccl_dda_detail::ddaIpcAgreeReadyWords(words.data(), kNRanks, &ready, &banked);
  EXPECT_EQ(1, ready);
  EXPECT_TRUE(banked);

  words[5] = nccl_dda_detail::ddaIpcReadyWord(0, true);
  nccl_dda_detail::ddaIpcAgreeReadyWords(words.data(), kNRanks, &ready, &banked);
  EXPECT_EQ(0, ready);
  EXPECT_TRUE(banked);

  words[5] = nccl_dda_detail::ddaIpcReadyWord(1, true);
  words[0] = nccl_dda_detail::ddaIpcReadyWord(1, false);
  nccl_dda_detail::ddaIpcAgreeReadyWords(words.data(), kNRanks, &ready, &banked);
  EXPECT_EQ(1, ready);
  EXPECT_FALSE(banked);
}

TEST(DdaIpcBankedScratchMicrotest, UnbankedReadyWordIsThePlainReadyLevel) {
  for (int ready = 0; ready <= 1; ++ready) {
    EXPECT_EQ(ready, nccl_dda_detail::ddaIpcReadyWord(ready, false));
  }
  EXPECT_EQ(1 | (1 << 8), nccl_dda_detail::ddaIpcReadyWord(1, true));
}

TEST_F(IpcInitMicrotest, CommInit_CloseGatherFails_RetainsExportAndReportsSystemError) {
  g_ipcBarrierFails = true;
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

}  // namespace

// ipc_init.cu references this via RCCL_PARAM_DECLARE; this binary does not link enqueue.cc.
int64_t rcclParamAddonDoneEventOrdering() { return 1; }
