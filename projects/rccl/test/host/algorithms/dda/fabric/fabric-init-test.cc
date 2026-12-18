/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only tests for src/algorithms/dda/fabric/fabric_init.cu.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "FailWhen.h"
#include "HostAllocLedger.h"
#include "ScopedHook.h"
#include "fakes/bootstrap_stubs.h"
#include "fakes/env_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/param_redirect.h"
#include "fakes/rccl_wrap_fakes.h"

#include "algorithms/dda/fabric/FabricGpuBarrierState.h"
#include "algorithms/dda/fabric/FabricTestFixture.h"
#include "mem_manager.h"

// Included before the shims below so they reach only fabric_init.cu.
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "algorithms/dda/fabric/fabric_init.h"
#include "algorithms/dda/fabric/fabric_mem_handler.h"
#include "alloc.h"
#include "archinfo.h"
#include "bootstrap.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "param.h"
#include "rccl_common.h"

#undef ncclCalloc
#define ncclCalloc(...) g_hostAllocs.Calloc(__VA_ARGS__, __FILE__, __LINE__, __func__)
#define free(ptr) g_hostAllocs.Free(ptr)

#include FABRIC_INIT_CC_PATH

#undef ncclCalloc
#undef free

namespace {

using dda_fabric_test::FabricLedgerTest;
using dda_fabric_test::kBootstrap;
using dda_fabric_test::kHandleType;
using dda_fabric_test::kNRanks;
using dda_fabric_test::kPage;
using dda_fabric_test::kRank;
using dda_fabric_test::MemManagerSpy;
using dda_fabric_test::ParamName;
using dda_fabric_test::PeerRanks;

// Above kNRanks * 8, so the block count sizes the epoch cells.
constexpr int kCuCount = 40;
constexpr int64_t kScratchBytes = 64 * 1024;
char kGfx1250[] = "gfx1250";

// ncclCuMemAlloc zeros a new VMM buffer with hipMemsetAsync before it is tracked.
// Fabric init zeros that scratch again; this fails the second fill.
void FailFabricScratchZeroing() {
  int seen = 0;
  FailWhen(
      g_hipMemsetAsync,
      [seen](void*, int, size_t bytes, hipStream_t) mutable {
        return bytes == static_cast<size_t>(kScratchBytes) && ++seen == 2;
      },
      hipErrorInvalidValue);
}

TEST(HostAllocLedgerMicrotest, UntrackedCopyAndFree_AreRefusedAndCounted) {
  HostAllocLedger ledger;
  int src = 1;
  int dst = 0;
  int copyCalls = 0;
  auto copy = ledger.GuardHostCopies([&](void*, const void*, size_t, hipMemcpyKind) {
    ++copyCalls;
    return hipSuccess;
  });

  EXPECT_EQ(copy(&dst, &src, sizeof(src), hipMemcpyHostToHost), hipErrorInvalidValue);
  EXPECT_EQ(ledger.refusedCopies, 1);
  EXPECT_EQ(copyCalls, 0);

  ledger.Free(&dst);
  EXPECT_EQ(ledger.badFrees, 1);
}

void ExpectNoFabricResources(const ncclComm& comm) {
  EXPECT_EQ(comm.ddaFabricMemHandler, nullptr);
  EXPECT_EQ(comm.ddaScratch, nullptr);
  EXPECT_EQ(comm.ddaScratchBytes, 0u);
  EXPECT_FALSE(comm.ddaScratchIsVmm);
  EXPECT_EQ(comm.ddaPeerPtrsDev, nullptr);
  EXPECT_EQ(comm.ddaPeerPtrsHost, nullptr);
  EXPECT_EQ(comm.ddaFabricScratchBase, nullptr);
  EXPECT_EQ(comm.ddaFabricScratchTotalBytes, 0u);
  for (const ncclDdaScratchRegion* region : {&comm.ddaRegionLL, &comm.ddaRegionLL128}) {
    EXPECT_EQ(region->self, nullptr);
    EXPECT_EQ(region->bytes, 0u);
    EXPECT_EQ(region->peersDev, nullptr);
    EXPECT_EQ(region->peersHost, nullptr);
  }
  EXPECT_EQ(comm.ddaFabricBarrierState, nullptr);
  EXPECT_EQ(comm.ddaLLEpochDev, nullptr);
  EXPECT_EQ(comm.ddaLLEpochLen, 0);
  EXPECT_EQ(comm.ddaReadMarksDev, nullptr);
}

// Fini does not reset ddaFabricMaxBlocks, so Fini tests skip it.
void ExpectNoFabricState(const ncclComm& comm) {
  ExpectNoFabricResources(comm);
  EXPECT_EQ(comm.ddaFabricMaxBlocks, 0);
}

// ---------------------------------------------------------------------------
// ncclDdaUseFabricPath
// ---------------------------------------------------------------------------

struct ArchCase {
  const char* name;
  int mnnvl;
  const char* arch;
  bool expected;
};

class FabricInitUseFabricPathMicrotest : public ::testing::TestWithParam<ArchCase> {};

TEST_F(FabricInitUseFabricPathMicrotest, UseFabricPath_NullComm_ReturnsFalse) {
  EXPECT_FALSE(ncclDdaUseFabricPath(nullptr));
}

TEST_P(FabricInitUseFabricPathMicrotest, UseFabricPath_ByMnnvlAndArch_SelectsFabricOnlyForMnnvlGfx1250) {
  const ArchCase c = GetParam();
  auto comm = std::make_unique<ncclComm>();
  std::string arch = c.arch ? c.arch : "";
  comm->MNNVL = c.mnnvl;
  comm->archName = c.arch ? &arch[0] : nullptr;

  EXPECT_EQ(ncclDdaUseFabricPath(comm.get()), c.expected);
}

INSTANTIATE_TEST_SUITE_P(FabricInitArch, FabricInitUseFabricPathMicrotest,
                         ::testing::Values(ArchCase{"MnnvlGfx1250", 1, "gfx1250", true},
                                           ArchCase{"MnnvlGfx1250WithFeatures", 1, "gfx1250:sramecc+:xnack-", true},
                                           ArchCase{"NotMnnvl", 0, "gfx1250", false},
                                           ArchCase{"MnnvlOtherArch", 1, "gfx950", false},
                                           ArchCase{"MnnvlGfx1200", 1, "gfx1200", false},
                                           ArchCase{"MnnvlNoArch", 1, nullptr, false}),
                         ParamName<ArchCase>);

// ---------------------------------------------------------------------------
// ddaFabricAgreedBlocks
// ---------------------------------------------------------------------------

TEST(FabricInitAgreedBlocksMicrotest, AgreedBlocks_AllEligible_ReturnsSmallestCap) {
  const std::vector<nccl_dda_detail::DdaFabricInitInfo> infos = {{4096, 40, 0}, {4096, 36, 0}, {4096, 38, 0}};
  int bad = 7;

  EXPECT_EQ(nccl_dda_detail::ddaFabricAgreedBlocks(infos.data(), 3, &bad), 36);
  EXPECT_EQ(bad, -1);
}

TEST(FabricInitAgreedBlocksMicrotest, AgreedBlocks_SeveralBadRanks_ReportsTheFirst) {
  const std::vector<nccl_dda_detail::DdaFabricInitInfo> infos = {
      {4096, 40, 0}, {4096, 40, 0}, {8192, 40, 0}, {0, 0, 0}};
  int bad = -1;

  EXPECT_EQ(nccl_dda_detail::ddaFabricAgreedBlocks(infos.data(), 4, &bad), 0);
  EXPECT_EQ(bad, 2);
}

// ---------------------------------------------------------------------------
// Fixture for Init / Fini
// ---------------------------------------------------------------------------

class FabricInitMicrotest : public FabricLedgerTest {
 protected:
  void SetUp() override {
    FabricLedgerTest::SetUp();
    if (HasFatalFailure()) return;
    SetMicroEnvAbsent("RCCL_DDA_FABRIC_MAXBLOCKS");
    g_hostAllocs.Reset();
    // Host-to-host copies must land inside a tracked host block.
    g_hipMemcpy = g_hostAllocs.GuardHostCopies(g_hipMemcpy);
    g_loadParam = [this](const char* name, int64_t deftVal) {
      const std::string param(name);
      const std::optional<int64_t>* size = param == "RCCL_DDA_FABRIC_SIMPLE_BUFFER_SIZE"  ? &bufferSize_
                                           : param == "RCCL_DDA_FABRIC_LL_BUFFER_SIZE"    ? &llBytes_
                                           : param == "RCCL_DDA_FABRIC_LL128_BUFFER_SIZE" ? &ll128Bytes_
                                                                                          : nullptr;
      return size != nullptr && size->has_value() ? **size : deftVal;
    };

    comm_ = std::make_unique<ncclComm>();
    comm_->nRanks = kNRanks;
    comm_->rank = kRank;
    comm_->bootstrap = kBootstrap;
    comm_->clique.size = kNRanks;
    comm_->cuCount = kCuCount;
    comm_->MNNVL = 1;
    comm_->archName = kGfx1250;
    MirrorAllGather(&comm_->nRanks, &comm_->rank);
  }

  void TearDown() override {
    if (comm_) ncclDdaFabricCommFini(comm_.get());
    EXPECT_TRUE(HostClean());
    ResetRcclWrapFakes();
    FabricLedgerTest::TearDown();
  }

  ::testing::AssertionResult HostClean() const {
    if (g_hostAllocs.Clean()) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure() << g_hostAllocs.Summary();
  }

  ::testing::AssertionResult AllReleased() const {
    ::testing::AssertionResult device = LedgerClean();
    if (!device) return device;
    return HostClean();
  }

  // Peers report these on the first (DdaFabricInitInfo) gather; this rank's own slot is ignored.
  void SetPeerInfos(std::vector<nccl_dda_detail::DdaFabricInitInfo> infos) {
    auto homogeneous = g_bootstrapAllGather;
    g_bootstrapAllGather = [this, infos, homogeneous](void* state, void* allData, int size) {
      if (size != static_cast<int>(sizeof(nccl_dda_detail::DdaFabricInitInfo))) {
        return homogeneous(state, allData, size);
      }
      auto* slots = static_cast<nccl_dda_detail::DdaFabricInitInfo*>(allData);
      for (int r : PeerRanks(comm_->nRanks, comm_->rank)) slots[r] = infos[r];
      return ncclSuccess;
    };
  }

  // Peers publish these block caps and this rank's scratch size.
  void SetPeerBlockCaps(std::vector<int> caps) {
    std::vector<nccl_dda_detail::DdaFabricInitInfo> infos;
    for (int cap : caps) infos.push_back({ScratchBytes(), cap, 0});
    SetPeerInfos(infos);
  }

  // The scratch size this rank publishes: every region at its CVAR size.
  uint64_t ScratchBytes() const {
    const int64_t requested[nccl_dda_detail::kDdaRegionCount] = {bufferSize_.value_or(0), llBytes_.value_or(0),
                                                                 ll128Bytes_.value_or(0)};
    return nccl_dda_detail::ddaFabricRegionLayout(requested).total;
  }

  // Region CVARs. Only the Simple region is non-empty by default, so the scratch is kScratchBytes and the Simple
  // region (the legacy ddaScratch fields) is the whole allocation; region tests set the others.
  std::optional<int64_t> bufferSize_ = kScratchBytes;  // RCCL_DDA_FABRIC_SIMPLE_BUFFER_SIZE
  std::optional<int64_t> llBytes_ = 0;                 // RCCL_DDA_FABRIC_LL_BUFFER_SIZE
  std::optional<int64_t> ll128Bytes_ = 0;              // RCCL_DDA_FABRIC_LL128_BUFFER_SIZE
  std::unique_ptr<ncclMemManager> manager_;  // outlives TearDown
  std::unique_ptr<ncclComm> comm_;
};

using FabricInitCommInitMicrotest = FabricInitMicrotest;
using FabricInitCommFiniMicrotest = FabricInitMicrotest;

// ---------------------------------------------------------------------------
// ncclDdaFabricCommInit: skips
// ---------------------------------------------------------------------------

TEST_F(FabricInitCommInitMicrotest, CommInit_NullComm_ReturnsSuccess) {
  EXPECT_EQ(ncclDdaFabricCommInit(nullptr), ncclSuccess);
}

struct SkipCase {
  const char* name;
  std::function<void(ncclComm*, std::optional<int64_t>* bufferSize)> setup;
};

class FabricInitSkipMicrotest : public FabricInitMicrotest, public ::testing::WithParamInterface<SkipCase> {};

TEST_P(FabricInitSkipMicrotest, CommInit_Ineligible_ReturnsSuccessWithoutFabricState) {
  GetParam().setup(comm_.get(), &bufferSize_);
  ScopedHook gather(g_bootstrapAllGather, g_bootstrapAllGather);  // count only
  ScopedHook create(g_hipMemCreate, g_hipMemCreate);              // count only

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  ExpectNoFabricState(*comm_);
  EXPECT_EQ(gather.calls, 0);
  EXPECT_EQ(create.calls, 0);
}

INSTANTIATE_TEST_SUITE_P(
    FabricInitSkip, FabricInitSkipMicrotest,
    ::testing::Values(SkipCase{"SingleRank",
                               [](ncclComm* c, std::optional<int64_t>*) {
                                 c->nRanks = 1;
                                 c->rank = 0;
                                 c->clique.size = 1;
                               }},
                      SkipCase{"RanksAboveCap",
                               [](ncclComm* c, std::optional<int64_t>*) {
                                 c->nRanks = dda::common::kDdaMaxNranks + 1;
                                 c->clique.size = c->nRanks;
                               }},
                      SkipCase{"NoBootstrap", [](ncclComm* c, std::optional<int64_t>*) { c->bootstrap = nullptr; }},
                      SkipCase{"SpansCliques",
                               [](ncclComm* c, std::optional<int64_t>*) { c->clique.size = kNRanks / 2; }}),
    ParamName<SkipCase>);

// These checks are local (env, VMM), so a peer may still pass them. The rank
// publishes that it cannot set up the fabric path on the init-info gather, after
// the region-size gather, and every rank falls back after it.
class FabricInitLocalSkipMicrotest : public FabricInitMicrotest, public ::testing::WithParamInterface<SkipCase> {};

TEST_P(FabricInitLocalSkipMicrotest, CommInit_LocallyIneligible_PublishesItThenFallsBackWithoutAllocating) {
  GetParam().setup(comm_.get(), &bufferSize_);
  std::vector<nccl_dda_detail::DdaFabricInitInfo> published;
  auto mirror = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather, [&, mirror](void* state, void* allData, int size) {
    if (size == static_cast<int>(sizeof(nccl_dda_detail::DdaFabricInitInfo))) {
      published.push_back(static_cast<nccl_dda_detail::DdaFabricInitInfo*>(allData)[comm_->rank]);
    }
    return mirror(state, allData, size);
  });
  ScopedHook create(g_hipMemCreate, g_hipMemCreate);  // count only

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(gather.calls, 2);  // region sizes, then init info
  ASSERT_EQ(published.size(), 1u);
  EXPECT_EQ(published[0].scratchBytes, 0u);
  EXPECT_EQ(published[0].blocksCap, 0);
  EXPECT_EQ(create.calls, 0);
  ExpectNoFabricState(*comm_);
  EXPECT_TRUE(AllReleased());
}

INSTANTIATE_TEST_SUITE_P(
    FabricInitLocalSkip, FabricInitLocalSkipMicrotest,
    ::testing::Values(SkipCase{"AllRegionsZero", [](ncclComm*, std::optional<int64_t>* bytes) { *bytes = 0; }},
                      SkipCase{"DdaDisabled",
                               [](ncclComm*, std::optional<int64_t>* bytes) {
                                 bytes->reset();
                                 g_rcclParamDdaEnable = 0;
                               }},
                      SkipCase{"VmmUnavailable",
                               [](ncclComm*, std::optional<int64_t>*) { g_cuMemEnable = [] { return 0; }; }}),
    ParamName<SkipCase>);

// A peer that cannot set up the fabric path, or sized its scratch differently,
// makes this rank fall back after the init-info gather too, before it allocates.
struct PeerInfoCase {
  const char* name;
  std::vector<nccl_dda_detail::DdaFabricInitInfo> infos;  // this rank's own slot is ignored
};

constexpr uint64_t kBytes = static_cast<uint64_t>(kScratchBytes);

class FabricInitPeerInfoMicrotest : public FabricInitMicrotest, public ::testing::WithParamInterface<PeerInfoCase> {};

TEST_P(FabricInitPeerInfoMicrotest, CommInit_PeerCannotAgree_FallsBackAfterTheFirstGatherWithoutAllocating) {
  SetPeerInfos(GetParam().infos);
  ScopedHook gather(g_bootstrapAllGather, g_bootstrapAllGather);  // count only
  ScopedHook create(g_hipMemCreate, g_hipMemCreate);              // count only
  ScopedHook malloc(g_hipMalloc, g_hipMalloc);                    // count only

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(gather.calls, 2);  // region sizes, then init info
  EXPECT_EQ(create.calls, 0);
  EXPECT_EQ(malloc.calls, 0);
  ExpectNoFabricState(*comm_);
  EXPECT_TRUE(AllReleased());
}

INSTANTIATE_TEST_SUITE_P(
    FabricInitPeerInfo, FabricInitPeerInfoMicrotest,
    ::testing::Values(
        PeerInfoCase{"PeerIneligible", {{kBytes, kCuCount, 0}, {}, {0, 0, 0}, {kBytes, kCuCount, 0}}},
        PeerInfoCase{"LastPeerIneligible", {{kBytes, kCuCount, 0}, {}, {kBytes, kCuCount, 0}, {0, 0, 0}}},
        PeerInfoCase{"PeerScratchLarger",
                     {{kBytes, kCuCount, 0}, {}, {kBytes + kPage, kCuCount, 0}, {kBytes, kCuCount, 0}}},
        PeerInfoCase{"PeerScratchSmaller",
                     {{kBytes, kCuCount, 0}, {}, {kBytes, kCuCount, 0}, {kBytes - kPage, kCuCount, 0}}},
        PeerInfoCase{"RankZeroScratchDiffers",
                     {{kBytes + kPage, kCuCount, 0}, {}, {kBytes, kCuCount, 0}, {kBytes, kCuCount, 0}}},
        PeerInfoCase{"PeerCapZero", {{kBytes, kCuCount, 0}, {}, {kBytes, 0, 0}, {kBytes, kCuCount, 0}}},
        PeerInfoCase{"PeerCapNegative", {{kBytes, kCuCount, 0}, {}, {kBytes, kCuCount, 0}, {kBytes, -1, 0}}}),
    ParamName<PeerInfoCase>);

// ---------------------------------------------------------------------------
// ddaFabricHierScaleIn
// ---------------------------------------------------------------------------

// Each rank is {hostHash, busId}. The partitions of one device share a host and a bus id up to its low nibble.
int HierScaleInOf(const std::vector<std::pair<uint64_t, int64_t>>& ranks) {
  std::vector<ncclPeerInfo> peers(ranks.size());
  for (size_t r = 0; r < ranks.size(); ++r) {
    peers[r].hostHash = ranks[r].first;
    peers[r].busId = ranks[r].second;
  }
  auto comm = std::make_unique<ncclComm>();
  comm->nRanks = static_cast<int>(ranks.size());
  comm->peerInfo = peers.data();
  return ddaFabricHierScaleIn(comm.get());
}

TEST(FabricInitHierScaleInMicrotest, EqualGroupsOfConsecutivePartitions_ReturnsRanksPerDevice) {
  // Two hosts of two DPX devices each.
  EXPECT_EQ(HierScaleInOf({{1, 0x100}, {1, 0x101}, {1, 0x200}, {1, 0x201},
                           {2, 0x100}, {2, 0x101}, {2, 0x200}, {2, 0x201}}),
            2);
  EXPECT_EQ(HierScaleInOf({{1, 0x100}, {1, 0x101}, {1, 0x102}, {1, 0x103},
                           {1, 0x200}, {1, 0x201}, {1, 0x202}, {1, 0x203}}),
            4);
}

TEST(FabricInitHierScaleInMicrotest, NotGroupedByDevice_ReturnsZero) {
  // One rank per device (SPX).
  EXPECT_EQ(HierScaleInOf({{1, 0x100}, {1, 0x200}, {1, 0x300}, {1, 0x400}}), 0);
  // Every rank on one device.
  EXPECT_EQ(HierScaleInOf({{1, 0x100}, {1, 0x101}, {1, 0x102}, {1, 0x103}}), 0);
  // Groups of unequal size.
  EXPECT_EQ(HierScaleInOf({{1, 0x100}, {1, 0x101}, {1, 0x200}, {1, 0x300}, {1, 0x301}, {1, 0x400}}), 0);
  // Partitions of a device not consecutive.
  EXPECT_EQ(HierScaleInOf({{1, 0x100}, {1, 0x200}, {1, 0x101}, {1, 0x201}}), 0);
  // Same bus id on different hosts is two devices.
  EXPECT_EQ(HierScaleInOf({{1, 0x100}, {2, 0x101}, {1, 0x200}, {2, 0x201}}), 0);
}

TEST(FabricInitHierScaleInMicrotest, TooFewRanksOrNoPeerInfo_ReturnsZero) {
  EXPECT_EQ(HierScaleInOf({{1, 0x100}, {1, 0x101}}), 0);
  auto comm = std::make_unique<ncclComm>();
  comm->nRanks = 8;
  comm->peerInfo = nullptr;
  EXPECT_EQ(ddaFabricHierScaleIn(comm.get()), 0);
}

// ---------------------------------------------------------------------------
// ncclDdaFabricCommInit: success
// ---------------------------------------------------------------------------

TEST_F(FabricInitCommInitMicrotest, CommInit_AllSucceed_HandsEveryResourceToComm) {
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_NE(comm_->ddaFabricMemHandler, nullptr);
  ASSERT_NE(comm_->ddaScratch, nullptr);
  EXPECT_EQ(comm_->ddaScratchBytes, static_cast<size_t>(kScratchBytes));
  EXPECT_TRUE(comm_->ddaScratchIsVmm);
  EXPECT_EQ(ledger_.reserved.count(comm_->ddaScratch), 1u);
  EXPECT_NE(comm_->ddaPeerPtrsDev, nullptr);
  EXPECT_NE(comm_->ddaPeerPtrsHost, nullptr);
  ASSERT_NE(comm_->ddaFabricBarrierState, nullptr);
  EXPECT_NE(comm_->ddaFabricBarrierState->resources, nullptr);
  EXPECT_EQ(StateOf(comm_->ddaFabricBarrierState->barrierHost).nRanks, kNRanks);
  EXPECT_EQ(comm_->ddaFabricMaxBlocks, kCuCount);
  EXPECT_NE(comm_->ddaLLEpochDev, nullptr);
  EXPECT_EQ(comm_->ddaLLEpochLen, kCuCount);
}

TEST_F(FabricInitCommInitMicrotest, CommInit_AllSucceed_ExportsTheScratchsOwnHandle) {
  std::vector<hipMemGenericAllocationHandle_t> exported;
  auto ledgerExport = g_hipMemExportToShareableHandle;
  ScopedHook exportHook(g_hipMemExportToShareableHandle,
                        [&exported, ledgerExport](void* shareable, hipMemGenericAllocationHandle_t handle,
                                                  hipMemAllocationHandleType type, unsigned long long flags) {
                          exported.push_back(handle);
                          return ledgerExport(shareable, handle, type, flags);
                        });

  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  ASSERT_FALSE(exported.empty());
  EXPECT_EQ(exported.front(), ledger_.mappedHandle.at(comm_->ddaScratch));
}

TEST_F(FabricInitCommInitMicrotest, CommInit_AllSucceed_GathersOverTheCommsBootstrap) {
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  ASSERT_FALSE(gatherStates_.empty());
  for (void* state : gatherStates_) EXPECT_EQ(state, kBootstrap);
}

// Every region at its CVAR size, in protocol order kDdaFabricRegionGap apart at the same offsets on every rank; each
// region's peer table points at that offset in each rank's mapping of the one scratch allocation.
TEST_F(FabricInitCommInitMicrotest, CommInit_Regions_SitAtTheirOffsetsInOneAllocation) {
  bufferSize_ = 2 * kPage;
  llBytes_ = kPage + 100;  // rounds up to the region granule
  ll128Bytes_ = 4 * kPage;
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  constexpr size_t kGap = nccl_dda_detail::kDdaFabricRegionGap;
  char* const base = static_cast<char*>(comm_->ddaFabricScratchBase);
  ASSERT_NE(base, nullptr);
  EXPECT_EQ(comm_->ddaFabricScratchTotalBytes, 8 * kPage + 2 * kGap);
  EXPECT_EQ(comm_->ddaScratch, base);
  EXPECT_EQ(comm_->ddaScratchBytes, 2 * kPage);
  EXPECT_EQ(comm_->ddaRegionLL.self, base + 2 * kPage + kGap);
  EXPECT_EQ(comm_->ddaRegionLL.bytes, 2 * kPage);
  EXPECT_EQ(comm_->ddaRegionLL128.self, base + 4 * kPage + 2 * kGap);
  EXPECT_EQ(comm_->ddaRegionLL128.bytes, 4 * kPage);

  auto* handler = comm_->ddaFabricMemHandler;
  const struct {
    const char* name;
    void* peersDev;
    void* const* peersHost;
    size_t offset;
  } regions[] = {{"Simple", comm_->ddaPeerPtrsDev, comm_->ddaPeerPtrsHost, 0},
                 {"LL", comm_->ddaRegionLL.peersDev, comm_->ddaRegionLL.peersHost, 2 * kPage + kGap},
                 {"LL128", comm_->ddaRegionLL128.peersDev, comm_->ddaRegionLL128.peersHost, 4 * kPage + 2 * kGap}};
  for (const auto& region : regions) {
    auto* const* dev = static_cast<void* const*>(region.peersDev);  // host stand-in
    ASSERT_NE(dev, nullptr) << region.name;
    ASSERT_NE(region.peersHost, nullptr) << region.name;
    for (int i = 0; i < kNRanks; ++i) {
      void* peerBase = base;
      if (i != kRank) ASSERT_EQ(handler->getPeerDeviceMemPtr(i, &peerBase), ncclSuccess);
      void* expected = static_cast<char*>(peerBase) + region.offset;
      EXPECT_EQ(dev[i], expected) << region.name << " rank " << i;
      EXPECT_EQ(region.peersHost[i], expected) << region.name << " rank " << i;
    }
  }
}

TEST_F(FabricInitCommInitMicrotest, CommInit_Regions_ZeroSizedRegionStaysEmpty) {
  ll128Bytes_ = kPage;
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(comm_->ddaRegionLL.self, nullptr);
  EXPECT_EQ(comm_->ddaRegionLL.bytes, 0u);
  EXPECT_EQ(comm_->ddaRegionLL.peersDev, nullptr);
  EXPECT_EQ(comm_->ddaRegionLL.peersHost, nullptr);
  EXPECT_NE(comm_->ddaRegionLL128.peersDev, nullptr);
  EXPECT_EQ(comm_->ddaFabricScratchTotalBytes,
            static_cast<size_t>(kScratchBytes) + nccl_dda_detail::kDdaFabricRegionGap + kPage);
}

// Only the Simple region empty: the LL and LL128 tiers keep their regions and fabric DDA still comes up.
TEST_F(FabricInitCommInitMicrotest, CommInit_Regions_SimpleRegionZeroKeepsTheOthers) {
  bufferSize_ = 0;
  llBytes_ = kPage;
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_NE(comm_->ddaFabricMemHandler, nullptr);
  EXPECT_EQ(comm_->ddaScratch, nullptr);
  EXPECT_EQ(comm_->ddaScratchBytes, 0u);
  EXPECT_EQ(comm_->ddaPeerPtrsDev, nullptr);
  EXPECT_EQ(comm_->ddaRegionLL.self, comm_->ddaFabricScratchBase);
  EXPECT_EQ(comm_->ddaRegionLL.bytes, kPage);
}

// A peer with a different region layout would address this rank's scratch at the wrong offsets: skip the fabric path
// before allocating anything.
TEST_F(FabricInitCommInitMicrotest, CommInit_Regions_PeerLayoutMismatch_SkipsWithoutAllocating) {
  auto mirror = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather, [this, mirror](void* state, void* allData, int size) {
    const ncclResult_t result = mirror(state, allData, size);
    if (result == ncclSuccess && size == static_cast<int>(nccl_dda_detail::kDdaRegionCount * sizeof(uint64_t))) {
      const int peer = PeerRanks(comm_->nRanks, comm_->rank).front();
      static_cast<uint64_t*>(allData)[peer * nccl_dda_detail::kDdaRegionCount + nccl_dda_detail::kDdaRegionLL] +=
          nccl_dda_detail::kDdaFabricRegionAlign;
    }
    return result;
  });
  ScopedHook create(g_hipMemCreate, g_hipMemCreate);  // count only

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  ExpectNoFabricState(*comm_);
  EXPECT_EQ(create.calls, 0);
}

// A rank with every region disabled still joins the region-size gather, so peers that have regions see the mismatch
// and skip instead of waiting there for it. It then skips too, without allocating.
TEST_F(FabricInitCommInitMicrotest, CommInit_Regions_EveryRegionDisabled_StillJoinsTheSizeGather) {
  bufferSize_ = 0;
  int sizeGathers = 0;
  auto mirror = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather, [this, mirror, &sizeGathers](void* state, void* allData, int size) {
    const ncclResult_t result = mirror(state, allData, size);
    if (result == ncclSuccess && size == static_cast<int>(nccl_dda_detail::kDdaRegionCount * sizeof(uint64_t))) {
      ++sizeGathers;
      for (int peer : PeerRanks(comm_->nRanks, comm_->rank)) {
        static_cast<uint64_t*>(allData)[peer * nccl_dda_detail::kDdaRegionCount + nccl_dda_detail::kDdaRegionSimple] =
            static_cast<uint64_t>(kScratchBytes);
      }
    }
    return result;
  });
  ScopedHook create(g_hipMemCreate, g_hipMemCreate);  // count only

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(sizeGathers, 1);
  ExpectNoFabricState(*comm_);
  EXPECT_EQ(create.calls, 0);
}

// The other side of the same mix: this rank has regions and a peer has every region disabled. This rank sees the
// mismatch and skips without allocating.
TEST_F(FabricInitCommInitMicrotest, CommInit_Regions_PeerWithEveryRegionDisabled_SkipsWithoutAllocating) {
  auto mirror = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather, [this, mirror](void* state, void* allData, int size) {
    const ncclResult_t result = mirror(state, allData, size);
    if (result == ncclSuccess && size == static_cast<int>(nccl_dda_detail::kDdaRegionCount * sizeof(uint64_t))) {
      const int peer = PeerRanks(comm_->nRanks, comm_->rank).front();
      for (int i = 0; i < nccl_dda_detail::kDdaRegionCount; ++i) {
        static_cast<uint64_t*>(allData)[peer * nccl_dda_detail::kDdaRegionCount + i] = 0;
      }
    }
    return result;
  });
  ScopedHook create(g_hipMemCreate, g_hipMemCreate);  // count only

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  ExpectNoFabricState(*comm_);
  EXPECT_EQ(create.calls, 0);
}

TEST_F(FabricInitCommInitMicrotest, CommInit_AllSucceed_PeersMapTheWholeScratch) {
  constexpr int64_t kUnalignedScratch = 5 * kPage + 100;  // not a page multiple
  bufferSize_ = kUnalignedScratch;
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);
  auto* const* dev = static_cast<void* const*>(comm_->ddaPeerPtrsDev);  // host stand-in
  const size_t ownSize = ledger_.mappedSize.at(comm_->ddaScratch);

  for (int i : PeerRanks()) {
    ASSERT_EQ(ledger_.mappedSize.count(dev[i]), 1u) << "peer " << i;
    EXPECT_EQ(ledger_.mappedSize.at(dev[i]), ownSize) << "peer " << i;
  }
}

TEST_F(FabricInitCommInitMicrotest, CommInit_AllSucceed_PeerTablesHoldOwnScratchAndEachPeersMapping) {
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);
  auto* handler = comm_->ddaFabricMemHandler;
  auto* const* dev = static_cast<void* const*>(comm_->ddaPeerPtrsDev);  // host stand-in
  void* const* host = comm_->ddaPeerPtrsHost;

  for (int i = 0; i < kNRanks; ++i) {
    void* expected = comm_->ddaScratch;
    if (i != kRank) ASSERT_EQ(handler->getPeerDeviceMemPtr(i, &expected), ncclSuccess);
    EXPECT_EQ(dev[i], expected) << "rank " << i;
    EXPECT_EQ(host[i], expected) << "rank " << i;
  }
  std::set<void*> scratchMappings;
  for (const auto& entry : ledger_.reserved) {
    if (entry.second == static_cast<size_t>(kScratchBytes) && entry.first != comm_->ddaScratch) {
      scratchMappings.insert(entry.first);
    }
  }
  std::set<void*> peerSlots;
  for (int i : PeerRanks()) peerSlots.insert(dev[i]);
  EXPECT_EQ(peerSlots, scratchMappings);
  EXPECT_EQ(peerSlots.size(), static_cast<size_t>(kNRanks - 1));
}

TEST_F(FabricInitCommInitMicrotest, CommInit_AllSucceed_ZeroesScratchEpochCellsAndReadMarks) {
  // ncclCuMemAlloc already zero-fills the new scratch and syncs its stream, and
  // the emulator returns one stream address for every create. Memsets and syncs
  // go in one list so both of init's fills must land on one stream after its
  // previous sync, and a sync of that stream must follow them.
  enum class Step { Memset, Sync };
  struct FillStep {
    Step step;
    void* dst;
    int value;
    size_t bytes;
    hipStream_t stream;
  };
  std::vector<FillStep> steps;
  auto emulatedMemset = g_hipMemsetAsync;
  ScopedHook memsetAsync(g_hipMemsetAsync,
                         [&steps, emulatedMemset](void* dst, int value, size_t bytes, hipStream_t stream) {
                           steps.push_back({Step::Memset, dst, value, bytes, stream});
                           return emulatedMemset(dst, value, bytes, stream);
                         });
  auto emulatedSync = g_hipStreamSynchronize;
  ScopedHook sync(g_hipStreamSynchronize, [&steps, emulatedSync](hipStream_t stream) {
    steps.push_back({Step::Sync, nullptr, 0, 0, stream});
    return emulatedSync(stream);
  });

  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  const size_t epochBytes = static_cast<size_t>(comm_->ddaLLEpochLen) * sizeof(uint32_t);
  const auto epoch = std::find_if(steps.begin(), steps.end(), [&](const FillStep& step) {
    return step.step == Step::Memset && step.dst == comm_->ddaLLEpochDev && step.value == 0 &&
           step.bytes == epochBytes;
  });
  ASSERT_NE(epoch, steps.end()) << "epoch cells never zeroed";
  ASSERT_NE(epoch->stream, nullptr);

  auto isEpochStreamSync = [&](const FillStep& step) {
    return step.step == Step::Sync && step.stream == epoch->stream;
  };
  const auto fillSync = std::find_if(epoch, steps.end(), isEpochStreamSync);
  ASSERT_NE(fillSync, steps.end()) << "epoch stream not synchronized after the epoch fill";
  auto fillStart = steps.begin();
  for (auto it = steps.begin(); it != epoch; ++it) {
    if (isEpochStreamSync(*it)) fillStart = it + 1;
  }

  EXPECT_TRUE(std::any_of(fillStart, fillSync, [&](const FillStep& step) {
    return step.step == Step::Memset && step.dst == comm_->ddaScratch && step.value == 0 &&
           step.bytes == static_cast<size_t>(kScratchBytes) && step.stream == epoch->stream;
  })) << "scratch not zeroed on the epoch stream within the synchronized fill";
  ASSERT_NE(comm_->ddaReadMarksDev, nullptr);
  EXPECT_TRUE(std::any_of(fillStart, fillSync, [&](const FillStep& step) {
    return step.step == Step::Memset && step.dst == comm_->ddaReadMarksDev && step.value == 0 &&
           step.bytes == dda::common::kDdaReadMarkBytes && step.stream == epoch->stream;
  })) << "read marks not zeroed on the epoch stream within the synchronized fill";
}

TEST_F(FabricInitCommInitMicrotest, CommInit_AllSucceed_BarrierUsesCommGeometry) {
  comm_->abortFlagDev = reinterpret_cast<uint32_t*>(0xAB047);
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);
  const auto* state = comm_->ddaFabricBarrierState;

  const FabricGpuBarrierState barrier = StateOf(state->barrierHost);
  EXPECT_EQ(barrier.nBlocks, comm_->ddaFabricMaxBlocks);
  EXPECT_EQ(barrier.selfRank, kRank);
  EXPECT_EQ(barrier.nRanks, kNRanks);
  EXPECT_EQ(barrier.peerFlags, state->resources->peerFlagsDev->get());
  EXPECT_EQ(barrier.params.flag, comm_->abortFlagDev);
  EXPECT_TRUE(barrier.useEpoch);
}

TEST_F(FabricInitCommInitMicrotest, CommInit_PushPeerEpochOff_BarrierUsesCasFlags) {
  ScopedHook epochOff(g_loadParam, [](const char* name, int64_t deftVal) {
    return std::string(name) == "RCCL_DDA_A2A_PUSH_PEER_EPOCH" ? 0 : deftVal;
  });
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);
  EXPECT_FALSE(StateOf(comm_->ddaFabricBarrierState->barrierHost).useEpoch);
}

TEST_F(FabricInitCommInitMicrotest, CommInit_WithManager_TracksAndUntracksEveryAllocationInIt) {
  manager_ = std::make_unique<ncclMemManager>();
  ncclMemManager* const manager = manager_.get();
  comm_->memManager = manager;
  MemManagerSpy spy;
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);
  void* const scratch = comm_->ddaScratch;
  void* const flags = comm_->ddaFabricBarrierState->resources->selfFlagBuf->get();
  auto* const* dev = static_cast<void* const*>(comm_->ddaPeerPtrsDev);  // host stand-in
  std::vector<void*> peers;
  for (int i : PeerRanks()) peers.push_back(dev[i]);

  ASSERT_EQ(ncclDdaFabricCommFini(comm_.get()), ncclSuccess);

  EXPECT_TRUE(spy.Tracked(manager, scratch, kHandleType)) << "scratch not tracked in the comm's manager";
  EXPECT_TRUE(spy.Untracked(manager, scratch)) << "scratch not untracked from the comm's manager";
  EXPECT_TRUE(spy.Tracked(manager, flags, kHandleType)) << "barrier flag buffer not tracked in the comm's manager";
  EXPECT_TRUE(spy.Untracked(manager, flags)) << "barrier flag buffer not untracked";
  for (void* peer : peers) EXPECT_TRUE(spy.Untracked(manager, peer)) << "peer mapping " << peer;
  EXPECT_TRUE(AllReleased());
}

TEST_F(FabricInitCommInitMicrotest, CommInit_FailsWithManager_UntracksScratchFromIt) {
  manager_ = std::make_unique<ncclMemManager>();
  comm_->memManager = manager_.get();
  MemManagerSpy spy;
  FailFabricScratchZeroing();

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  ExpectNoFabricState(*comm_);
  ASSERT_FALSE(spy.tracked.empty());
  EXPECT_TRUE(spy.Untracked(manager_.get(), spy.tracked.front().ptr)) << "scratch not untracked on the fail path";
  EXPECT_TRUE(AllReleased());
}

struct CapsCase {
  const char* name;
  std::vector<int> caps;  // this rank's own slot is ignored
};

class FabricInitPeerCapsMicrotest : public FabricInitMicrotest, public ::testing::WithParamInterface<CapsCase> {};

TEST_P(FabricInitPeerCapsMicrotest, CommInit_PeerCapsLower_UsesSmallestCapAcrossRanks) {
  constexpr int kSmallest = 36;  // above kNRanks * 8
  SetPeerBlockCaps(GetParam().caps);

  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(comm_->ddaFabricMaxBlocks, kSmallest);
  EXPECT_EQ(StateOf(comm_->ddaFabricBarrierState->barrierHost).nBlocks, kSmallest);
  EXPECT_EQ(comm_->ddaLLEpochLen, kSmallest);
}

INSTANTIATE_TEST_SUITE_P(FabricInitCaps, FabricInitPeerCapsMicrotest,
                         ::testing::Values(CapsCase{"SmallestFirst", {36, -1, 38, 39}},
                                           CapsCase{"SmallestMiddle", {kCuCount, -1, 36, 38}},
                                           CapsCase{"SmallestLast", {38, -1, 39, 36}}),
                         ParamName<CapsCase>);

TEST_F(FabricInitCommInitMicrotest, CommInit_PeerCapsHigher_KeepsLocalCap) {
  SetPeerBlockCaps({256, /*own slot*/ -1, 256, 256});

  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(comm_->ddaFabricMaxBlocks, kCuCount);
}

TEST_F(FabricInitCommInitMicrotest, CommInit_PublishesLocalCapAndScratchSizeForThePeers) {
  std::optional<nccl_dda_detail::DdaFabricInitInfo> published;
  auto homogeneous = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather, [&published, homogeneous](void* state, void* allData, int size) {
    if (size == static_cast<int>(sizeof(nccl_dda_detail::DdaFabricInitInfo))) {
      EXPECT_FALSE(published.has_value()) << "init info gathered twice";
      published = static_cast<nccl_dda_detail::DdaFabricInitInfo*>(allData)[kRank];
    }
    return homogeneous(state, allData, size);
  });
  SetMicroEnv("RCCL_DDA_FABRIC_MAXBLOCKS", "7");

  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  ASSERT_TRUE(published.has_value());
  EXPECT_EQ(published->blocksCap, 7);
  EXPECT_EQ(published->scratchBytes, static_cast<uint64_t>(kScratchBytes));
}

TEST_F(FabricInitCommInitMicrotest, CommInit_TwoRanks_SetsUpFabricPath) {
  comm_->nRanks = 2;
  comm_->clique.size = 2;

  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_NE(comm_->ddaFabricMemHandler, nullptr);
}

TEST_F(FabricInitCommInitMicrotest, CommInit_RanksAtCap_SetsUpFabricPath) {
  comm_->nRanks = dda::common::kDdaMaxNranks;
  comm_->clique.size = comm_->nRanks;

  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_NE(comm_->ddaFabricMemHandler, nullptr);
  const size_t epochLen = static_cast<size_t>(dda::common::kDdaMaxNranks) * nccl_dda_detail::kDdaLLAgMaxBlocksPerPeer;
  ASSERT_GT(epochLen, static_cast<size_t>(kCuCount));
  EXPECT_EQ(static_cast<size_t>(comm_->ddaLLEpochLen), epochLen);
}

TEST_F(FabricInitCommInitMicrotest, CommInit_PeerNotReady_FallsBackWithoutFabricState) {
  // MirrorAllGather copies this rank's slot to every peer. The sizeof(int)
  // gathers are the scratch ok flag, the scratch exchange vote, the barrier ok
  // flag, the barrier exchange vote, then the LL-buffer ready flag, where one
  // peer reports 0.
  constexpr int kLLReadyGather = 5;
  int intGathers = 0;
  int readyFlag = -1;
  auto mirror = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather,
                    [this, &intGathers, &readyFlag, mirror](void* state, void* allData, int size) {
                      ncclResult_t result = mirror(state, allData, size);
                      if (result == ncclSuccess && size == static_cast<int>(sizeof(int)) &&
                          ++intGathers == kLLReadyGather) {
                        auto* slots = static_cast<int*>(allData);
                        readyFlag = slots[comm_->rank];
                        slots[PeerRanks(comm_->nRanks, comm_->rank)[0]] = 0;
                      }
                      return result;
                    });

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(intGathers, kLLReadyGather);
  EXPECT_EQ(readyFlag, 1);
  ExpectNoFabricState(*comm_);
  EXPECT_TRUE(AllReleased());
}

// Bootstrap gathers of a successful init, in order: R = region sizes,
// C = DdaFabricInitInfo, I = sizeof(int), E = handle exchange. Region sizes,
// init info (scratch size, block cap), scratch ok, scratch exchange and its vote,
// barrier ok, barrier exchange and its vote, ready.
constexpr char kInitGathers[] = "RCIEIIEII";

constexpr char kScratchOkFails[] = "RCI";
constexpr char kScratchExportFails[] = "RCIE";  // a size-0 entry fails the exchange on every rank
constexpr char kScratchVoteFails[] = "RCIEI";
constexpr char kBarrierOkFails[] = "RCIEIII";  // then ready
constexpr char kBarrierExportFails[] = "RCIEIIEI";

std::string GatherKind(int size) {
  if (size == static_cast<int>(nccl_dda_detail::kDdaRegionCount * sizeof(uint64_t))) return "R";
  if (size == static_cast<int>(sizeof(nccl_dda_detail::DdaFabricInitInfo))) return "C";
  return size == static_cast<int>(sizeof(int)) ? "I" : "E";
}

// Gathers when some rank publishes 0 on gather `notOkAt`. A failure inside the
// barrier setup (its ok flag or its exchange vote) still reaches the ready gather.
std::string GathersWhenNotOkAt(size_t notOkAt) {
  return std::string(kInitGathers, notOkAt + 1) + (notOkAt == 5 || notOkAt == 7 ? "I" : "");
}

TEST_F(FabricInitCommInitMicrotest, CommInit_AllSucceed_MakesTheAgreedGatherSequence) {
  std::string gathers;
  auto mirror = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather, [&gathers, mirror](void* state, void* allData, int size) {
    gathers += GatherKind(size);
    return mirror(state, allData, size);
  });

  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(gathers, kInitGathers);
}

// A peer that failed publishes 0 on the next ok or vote gather. This rank then
// makes the same gathers as the failing peer, and falls back.
class FabricInitPeerNotOkMicrotest : public FabricInitMicrotest, public ::testing::WithParamInterface<size_t> {};

TEST_P(FabricInitPeerNotOkMicrotest, CommInit_PeerNotOk_MakesTheFailingPeersGathersAndFallsBack) {
  const size_t notOkAt = GetParam();
  ASSERT_EQ(kInitGathers[notOkAt], 'I');
  std::string gathers;
  int published = -1;
  auto mirror = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather, [&, mirror](void* state, void* allData, int size) {
    ncclResult_t result = mirror(state, allData, size);
    if (gathers.size() == notOkAt) {
      auto* slots = static_cast<int*>(allData);
      published = slots[comm_->rank];
      slots[PeerRanks(comm_->nRanks, comm_->rank)[0]] = 0;
    }
    gathers += GatherKind(size);
    return result;
  });

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(published, 1);
  EXPECT_EQ(gathers, GathersWhenNotOkAt(notOkAt));
  ExpectNoFabricState(*comm_);
  EXPECT_TRUE(AllReleased());
}

INSTANTIATE_TEST_SUITE_P(FabricInitAgreement, FabricInitPeerNotOkMicrotest, ::testing::Values(2, 4, 5, 7),
                         [](const ::testing::TestParamInfo<size_t>& info) {
                           switch (info.param) {
                             case 2: return std::string("ScratchOk");
                             case 4: return std::string("ScratchExchangeVote");
                             case 5: return std::string("BarrierFlagsOk");
                             case 7: return std::string("BarrierExchangeVote");
                             default: return "Gather" + std::to_string(info.param);
                           }
                         });

// ---------------------------------------------------------------------------
// ncclDdaFabricCommInit: failure
// ---------------------------------------------------------------------------

// Current behaviour: a failed ok gather takes the fallback path, which returns
// ncclSuccess, so init silently continues without the fabric path.
TEST_F(FabricInitCommInitMicrotest, CommInit_AgreementGatherFails_FallsBackWithoutFabricStateOrLeaks) {
  constexpr size_t kScratchOkGather = 2;
  std::string gathers;
  auto mirror = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather, [&gathers, mirror](void* state, void* allData, int size) {
    gathers += GatherKind(size);
    if (gathers.size() == kScratchOkGather + 1) return ncclRemoteError;
    return mirror(state, allData, size);
  });

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(gathers, std::string(kInitGathers, kScratchOkGather + 1));
  ExpectNoFabricState(*comm_);
  EXPECT_TRUE(AllReleased());
}

TEST_F(FabricInitCommInitMicrotest, CommInit_InitInfoGatherFails_ReturnsErrorWithoutAllocating) {
  ScopedHook gather(g_bootstrapAllGather, [](void*, void*, int) { return ncclRemoteError; });

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclRemoteError);

  ExpectNoFabricState(*comm_);
  EXPECT_TRUE(AllReleased());
}

// A rank whose step fails makes the same gathers as a peer that sees it fail
// (FabricInitPeerNotOkMicrotest), then falls back.
struct FailCase {
  const char* name;
  std::function<void()> install;
  const char* gathers;  // see kInitGathers
};

class FabricInitFailMicrotest : public FabricInitMicrotest, public ::testing::WithParamInterface<FailCase> {};

TEST_P(FabricInitFailMicrotest, CommInit_StepFails_MakesTheAgreedGathersThenFallsBackWithoutLeaks) {
  GetParam().install();
  std::string gathers;
  auto mirror = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather, [&gathers, mirror](void* state, void* allData, int size) {
    gathers += GatherKind(size);
    return mirror(state, allData, size);
  });

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(gathers, GetParam().gathers);
  ExpectNoFabricState(*comm_);
  EXPECT_TRUE(AllReleased());
}

constexpr size_t kPeerTableBytes = kNRanks * sizeof(void*);
constexpr size_t kEpochBytes = kCuCount * sizeof(uint32_t);

// ncclCuMemAlloc also creates and syncs a stream for the scratch and the
// barrier's flag buffer. Init's create is the first after the barrier's
// synchronous flag memset; init's sync is the first after the epoch fill.
void FailFabricZeroStreamCreate() {
  auto flagsZeroed = std::make_shared<bool>(false);
  auto memset = g_hipMemset;
  g_hipMemset = [flagsZeroed, memset](void* dst, int value, size_t bytes) {
    *flagsZeroed = true;
    return memset(dst, value, bytes);
  };
  FailWhen(
      g_hipStreamCreateWithFlags,
      [flagsZeroed](hipStream_t*, unsigned) { return std::exchange(*flagsZeroed, false); },
      hipErrorOutOfMemory);
}

void FailFabricZeroFillSync() {
  auto epochFilled = std::make_shared<bool>(false);
  auto memsetAsync = g_hipMemsetAsync;
  g_hipMemsetAsync = [epochFilled, memsetAsync](void* dst, int value, size_t bytes, hipStream_t stream) {
    if (bytes == kEpochBytes) *epochFilled = true;
    return memsetAsync(dst, value, bytes, stream);
  };
  FailWhen(
      g_hipStreamSynchronize, [epochFilled](hipStream_t) { return std::exchange(*epochFilled, false); },
      hipErrorInvalidValue);
}

INSTANTIATE_TEST_SUITE_P(
    FabricInitStep, FabricInitFailMicrotest,
    ::testing::Values(
        FailCase{"ScratchAlloc",
                 [] {
                   FailWhen(
                       g_hipMemCreate,
                       [](hipMemGenericAllocationHandle_t*, size_t size, const hipMemAllocationProp*,
                          unsigned long long) {
                         return size == static_cast<size_t>(kScratchBytes);
                       },
                       hipErrorOutOfMemory);
                 }, kScratchOkFails},
        FailCase{"ScratchExchange",
                 [] {
                   int calls = 0;
                   FailWhen(
                       g_hipMemExportToShareableHandle,
                       [calls](void*, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType,
                               unsigned long long) mutable { return ++calls == 1; },
                       hipErrorInvalidValue);
                 }, kScratchExportFails},
        FailCase{"ScratchImport",
                 [] {
                   int calls = 0;
                   FailWhen(
                       g_hipMemImportFromShareableHandle,
                       [calls](hipMemGenericAllocationHandle_t*, void*, hipMemAllocationHandleType) mutable {
                         return ++calls == 1;
                       },
                       hipErrorInvalidValue);
                 }, kScratchVoteFails},
        FailCase{"PeerTableAlloc",
                 [] {
                   FailWhen(
                       g_hipMalloc, [](void**, size_t size) { return size == kPeerTableBytes; }, hipErrorOutOfMemory);
                 }, kInitGathers},
        FailCase{"PeerTableCopy",
                 [] {
                   // The barrier's table has the same size; fail only init's.
                   auto table = std::make_shared<void*>(nullptr);
                   auto ledgerMalloc = g_hipMalloc;
                   g_hipMalloc = [table, ledgerMalloc](void** ptr, size_t size) {
                     hipError_t err = ledgerMalloc(ptr, size);
                     if (err == hipSuccess && size == kPeerTableBytes) *table = *ptr;
                     return err;
                   };
                   FailWhen(
                       g_hipMemcpy,
                       [table](void* dst, const void*, size_t, hipMemcpyKind) { return dst == *table; },
                       hipErrorInvalidValue);
                 }, kInitGathers},
        FailCase{"PeerTableHostAlloc", [] { g_hostAllocs.failBytes = kPeerTableBytes; }, kInitGathers},
        FailCase{"PeerTableHostCopy",
                 [] {
                   FailWhen(
                       g_hipMemcpy,
                       [](void*, const void*, size_t, hipMemcpyKind kind) { return kind == hipMemcpyHostToHost; },
                       hipErrorInvalidValue);
                 }, kInitGathers},
        FailCase{"Barrier",
                 [] {
                   FailWhen(
                       g_hipMemCreate,
                       [](hipMemGenericAllocationHandle_t*, size_t size, const hipMemAllocationProp*,
                          unsigned long long) { return size < static_cast<size_t>(kScratchBytes); },
                       hipErrorOutOfMemory);
                 }, kBarrierOkFails},
        FailCase{"BarrierExchange",
                 [] {
                   int calls = 0;
                   FailWhen(
                       g_hipMemExportToShareableHandle,
                       [calls](void*, hipMemGenericAllocationHandle_t, hipMemAllocationHandleType,
                               unsigned long long) mutable { return ++calls == 2; },
                       hipErrorInvalidValue);
                 }, kBarrierExportFails},
        FailCase{"ZeroStreamCreate", [] { FailFabricZeroStreamCreate(); }, kInitGathers},
        FailCase{"ScratchZeroing", [] { FailFabricScratchZeroing(); }, kInitGathers},
        FailCase{"EpochAlloc",
                 [] {
                   FailWhen(
                       g_hipMalloc, [](void**, size_t size) { return size == kEpochBytes; }, hipErrorOutOfMemory);
                 }, kInitGathers},
        FailCase{"EpochZeroing",
                 [] {
                   FailWhen(
                       g_hipMemsetAsync,
                       [](void*, int, size_t bytes, hipStream_t) { return bytes == kEpochBytes; },
                       hipErrorInvalidValue);
                 }, kInitGathers},
        FailCase{"ReadMarkAlloc",
                 [] {
                   FailWhen(
                       g_hipMalloc, [](void**, size_t size) { return size == dda::common::kDdaReadMarkBytes; },
                       hipErrorOutOfMemory);
                 }, kInitGathers},
        FailCase{"ReadMarkZeroing",
                 [] {
                   FailWhen(
                       g_hipMemsetAsync,
                       [](void*, int, size_t bytes, hipStream_t) { return bytes == dda::common::kDdaReadMarkBytes; },
                       hipErrorInvalidValue);
                 }, kInitGathers},
        FailCase{"ZeroFillSync", [] { FailFabricZeroFillSync(); }, kInitGathers}),
    ParamName<FailCase>);

// A rank whose LL or LL128 peer table fails after the Simple region's tables are built still makes every gather,
// votes not-ready, and frees the regions it built.
class FabricInitRegionFailMicrotest : public FabricInitMicrotest, public ::testing::WithParamInterface<int> {};

TEST_P(FabricInitRegionFailMicrotest, CommInit_LaterRegionTableFails_MakesTheAgreedGathersAndFreesEveryRegion) {
  llBytes_ = kPage;
  ll128Bytes_ = kPage;
  // Init allocates one kPeerTableBytes table per region, Simple then LL then LL128, before the barrier's.
  const int failAt = GetParam();
  FailWhen(
      g_hipMalloc,
      [failAt, calls = 0](void**, size_t size) mutable { return size == kPeerTableBytes && ++calls == failAt; },
      hipErrorOutOfMemory);
  std::string gathers;
  auto mirror = g_bootstrapAllGather;
  ScopedHook gather(g_bootstrapAllGather, [&gathers, mirror](void* state, void* allData, int size) {
    gathers += GatherKind(size);
    return mirror(state, allData, size);
  });

  EXPECT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);

  EXPECT_EQ(gathers, kInitGathers);  // the failure goes into the ready vote
  ExpectNoFabricState(*comm_);
  EXPECT_TRUE(AllReleased());
}

INSTANTIATE_TEST_SUITE_P(FabricInitRegionFail, FabricInitRegionFailMicrotest, ::testing::Values(2, 3),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return std::string(info.param == 2 ? "LLPeerTable" : "LL128PeerTable");
                         });

// ---------------------------------------------------------------------------
// ncclDdaFabricCommFini
// ---------------------------------------------------------------------------

TEST_F(FabricInitCommFiniMicrotest, CommFini_NullComm_ReturnsSuccess) {
  EXPECT_EQ(ncclDdaFabricCommFini(nullptr), ncclSuccess);
}

TEST_F(FabricInitCommFiniMicrotest, CommFini_AfterInit_ReleasesEverythingAndClearsFabricState) {
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);
  ASSERT_NE(comm_->ddaScratch, nullptr);

  EXPECT_EQ(ncclDdaFabricCommFini(comm_.get()), ncclSuccess);

  ExpectNoFabricResources(*comm_);
  EXPECT_TRUE(AllReleased());
}

TEST_F(FabricInitCommFiniMicrotest, CommFini_AfterInitWithEveryRegion_ReleasesEveryRegionAndTheScratch) {
  llBytes_ = kPage;
  ll128Bytes_ = kPage;
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);
  ASSERT_NE(comm_->ddaRegionLL128.peersDev, nullptr);

  EXPECT_EQ(ncclDdaFabricCommFini(comm_.get()), ncclSuccess);

  ExpectNoFabricResources(*comm_);
  EXPECT_TRUE(AllReleased());
}

TEST_F(FabricInitCommFiniMicrotest, CommFini_NonVmmScratch_FreesItAsAPlainBuffer) {
  void* scratch = nullptr;
  ASSERT_EQ(hipMalloc(&scratch, kPage), hipSuccess);
  comm_->ddaScratch = scratch;
  comm_->ddaScratchBytes = kPage;
  comm_->ddaScratchIsVmm = false;

  EXPECT_EQ(ncclDdaFabricCommFini(comm_.get()), ncclSuccess);

  ExpectNoFabricResources(*comm_);
  EXPECT_TRUE(AllReleased());
}

TEST_F(FabricInitCommFiniMicrotest, CommFini_CalledTwice_ReleasesOnce) {
  ASSERT_EQ(ncclDdaFabricCommInit(comm_.get()), ncclSuccess);
  ASSERT_EQ(ncclDdaFabricCommFini(comm_.get()), ncclSuccess);

  EXPECT_EQ(ncclDdaFabricCommFini(comm_.get()), ncclSuccess);

  ExpectNoFabricResources(*comm_);
  EXPECT_TRUE(AllReleased());
}

TEST_F(FabricInitCommFiniMicrotest, CommFini_NoFabricState_ReleasesNothing) {
  EXPECT_EQ(ncclDdaFabricCommFini(comm_.get()), ncclSuccess);

  ExpectNoFabricResources(*comm_);
  EXPECT_TRUE(AllReleased());
  EXPECT_TRUE(ledger_.addressFrees.empty());
}

}  // namespace
