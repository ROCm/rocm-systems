/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for dda_all_reduce_ipc.cu (DDA_ALL_REDUCE_IPC_CC_PATH): eligibility, dispatch, kernel choice
// and where the tree copies its input.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <utility>
#include <vector>

#include "../common/DdaIpcTestHelpers.hpp"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/param_redirect.h"
#include "rccl_arch_thresholds.h"

#include DDA_ALL_REDUCE_IPC_CC_PATH

// dda-coll-seams.cc; DdaCollSeams.h is not included because this file records launches through hip_fakes.
extern std::function<const rcclArchThresholds*(const ncclComm*)> g_rcclDdaIpcGeomTable;

namespace {

using dda::common::IpcGpuBarrier;
using nccl_dda_detail::DdaIpcBarrierState;
using nccl_dda_detail::kDdaNranks;
using RcclUnitTesting::DdaIpcMockComm;

// Spelled out rather than read from kDdaFlatTreeThresholdBytes, so a moved threshold fails here.
constexpr size_t kFlatTreeThresholdBytes = 256 * 1024;
constexpr size_t kFp32CountAtThreshold = kFlatTreeThresholdBytes / sizeof(float);
constexpr size_t kFp16CountAtThreshold = kFlatTreeThresholdBytes / sizeof(uint16_t);
// 8 MiB fp32 tree payload, which the tree path copies into scratch before it launches.
constexpr size_t kFp32CountCopiedBeforeTree = (8u << 20) / sizeof(float);
// The kernel copy cap the staging tests set; fp32 counts at it and one 16-byte line per rank slice past it.
constexpr size_t kTableCapBytes = 2u << 20;
constexpr size_t kFp32CountAt2MiB = kTableCapBytes / sizeof(float);
constexpr size_t kFp32CountPast2MiB = kFp32CountAt2MiB + 4 * kDdaNranks;

void* const kSendbuff = reinterpret_cast<void*>(0x10);
void* const kRecvbuff = reinterpret_cast<void*>(0x20);

// Never destroyed: ~DdaIpcBarrierState pulls in IPC destructors this binary does not link. Filled to check the launch.
DdaIpcBarrierState* BarrierState() {
  static DdaIpcBarrierState* const state = [] {
    auto* s = new DdaIpcBarrierState();
    std::memset(static_cast<void*>(&s->barrierHost), 0xa5, sizeof(s->barrierHost));
    return s;
  }();
  return state;
}

void* const kStagingBankPeerPtrsDev = reinterpret_cast<void*>(0xBA0);

// Banked scratch on, with a bank that holds exactly the flat/tree threshold. The bank table pointer is only compared.
DdaIpcBarrierState* BankedBarrierState() {
  static DdaIpcBarrierState* const state = [] {
    auto* s = new DdaIpcBarrierState();
    std::memset(static_cast<void*>(&s->barrierHost), 0x5b, sizeof(s->barrierHost));
    s->stagingBankBytes = kFlatTreeThresholdBytes;
    s->stagingBankPeerPtrsDev = kStagingBankPeerPtrsDev;
    return s;
  }();
  return state;
}

bool SameBarrier(const IpcGpuBarrier& a, const IpcGpuBarrier& b) {
  return std::memcmp(&a, &b, sizeof(IpcGpuBarrier)) == 0;
}

DdaIpcBarrierState* FullBankBarrierState() {
  static DdaIpcBarrierState* const state = [] {
    auto* barrierState = new DdaIpcBarrierState();
    barrierState->barrierHost = BankedBarrierState()->barrierHost;
    barrierState->stagingBankBytes = nccl_dda_detail::kDdaIpcStagingBankBytes;
    barrierState->stagingBankPeerPtrsDev = kStagingBankPeerPtrsDev;
    return barrierState;
  }();
  return state;
}

// ---------------------------------------------------------------------------
// ncclAllReduceDdaIpcEligible
// ---------------------------------------------------------------------------

class DdaAllReduceIpcEligibleTest : public ::testing::Test {
 protected:
  bool Eligible(size_t count, ncclDataType_t datatype = ncclFloat32, ncclRedOp_t op = ncclSum) {
    return ncclAllReduceDdaIpcEligible(mock_.get(), kSendbuff, kRecvbuff, count, datatype, op);
  }

  DdaIpcMockComm mock_;
};

TEST_F(DdaAllReduceIpcEligibleTest, NullCommIsIneligible) {
  EXPECT_FALSE(ncclAllReduceDdaIpcEligible(nullptr, kSendbuff, kRecvbuff, 4, ncclFloat32, ncclSum));
}

TEST_F(DdaAllReduceIpcEligibleTest, BaselineSmallFp32IsEligible) {
  EXPECT_TRUE(Eligible(4));
}

TEST_F(DdaAllReduceIpcEligibleTest, MissingIpcMemHandlerIsIneligible) {
  mock_.comm.ddaIpcMemHandler = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllReduceIpcEligibleTest, MissingBarrierStateIsIneligible) {
  mock_.comm.ddaIpcBarrierState = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllReduceIpcEligibleTest, MultiNodeIsIneligible) {
  mock_.comm.nNodes = 2;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllReduceIpcEligibleTest, RankCountOtherThanKDdaNranksIsIneligible) {
  mock_.comm.nRanks = kDdaNranks - 1;
  EXPECT_FALSE(Eligible(4));
  mock_.comm.nRanks = kDdaNranks + 1;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllReduceIpcEligibleTest, MissingBootstrapIsIneligible) {
  mock_.comm.bootstrap = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllReduceIpcEligibleTest, MissingScratchIsIneligible) {
  mock_.comm.ddaScratch = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllReduceIpcEligibleTest, MissingPeerPtrsIsIneligible) {
  mock_.comm.ddaPeerPtrsDev = nullptr;
  EXPECT_FALSE(Eligible(4));
}

TEST_F(DdaAllReduceIpcEligibleTest, ZeroCountIsIneligible) {
  EXPECT_FALSE(Eligible(0));
}

TEST_F(DdaAllReduceIpcEligibleTest, OnlySumIsEligible) {
  EXPECT_FALSE(Eligible(4, ncclFloat32, ncclMax));
  EXPECT_FALSE(Eligible(4, ncclFloat32, ncclProd));
  EXPECT_FALSE(Eligible(4, ncclFloat32, ncclMin));
  EXPECT_FALSE(Eligible(4, ncclFloat32, ncclAvg));
}

TEST_F(DdaAllReduceIpcEligibleTest, EachSupportedDatatypeIsEligible) {
  EXPECT_TRUE(Eligible(4, ncclFloat32));
  EXPECT_TRUE(Eligible(8, ncclFloat16));
  EXPECT_TRUE(Eligible(8, ncclBfloat16));
}

TEST_F(DdaAllReduceIpcEligibleTest, UnsupportedDatatypesAreIneligible) {
  EXPECT_FALSE(Eligible(4, ncclInt32));
  EXPECT_FALSE(Eligible(4, ncclUint32));
  EXPECT_FALSE(Eligible(2, ncclFloat64));
  EXPECT_FALSE(Eligible(16, ncclInt8));
}

TEST_F(DdaAllReduceIpcEligibleTest, PayloadUpToScratchIsEligibleAndOneVectorMoreIsNot) {
  mock_.comm.ddaScratchBytes = 64;
  EXPECT_TRUE(Eligible(16));
  EXPECT_FALSE(Eligible(20));
}

TEST_F(DdaAllReduceIpcEligibleTest, PayloadNotMultipleOf16BytesIsIneligible) {
  EXPECT_FALSE(Eligible(3));
  EXPECT_FALSE(Eligible(6, ncclFloat16));
  EXPECT_FALSE(Eligible(4, ncclBfloat16));
}

TEST_F(DdaAllReduceIpcEligibleTest, FlatPathSkipsPerRankSliceCheck) {
  EXPECT_TRUE(Eligible(12));
}

TEST_F(DdaAllReduceIpcEligibleTest, PayloadAtThresholdIsEligible) {
  EXPECT_TRUE(Eligible(kFp32CountAtThreshold));
}

TEST_F(DdaAllReduceIpcEligibleTest, TreePathCountNotDivisibleByRanksIsIneligible) {
  EXPECT_FALSE(Eligible(kFp32CountAtThreshold + 4));
}

TEST_F(DdaAllReduceIpcEligibleTest, TreePathMisalignedPerRankSliceIsIneligible) {
  EXPECT_FALSE(Eligible(kFp32CountAtThreshold + kDdaNranks));
}

TEST_F(DdaAllReduceIpcEligibleTest, TreePathAlignedPerRankSliceIsEligible) {
  EXPECT_TRUE(Eligible(kFp32CountAtThreshold + 4 * kDdaNranks));
  EXPECT_TRUE(Eligible(kFp16CountAtThreshold + 8 * kDdaNranks, ncclBfloat16));
  EXPECT_FALSE(Eligible(kFp16CountAtThreshold + 4 * kDdaNranks, ncclBfloat16));
}

// Every rank must decide alike: a rank whose buffers are off 16 B alignment gets the same answer as its peers, at
// one-block, flat and tree sizes, eligible or not, so it never takes Ring while the others wait in the DDA barrier.
TEST_F(DdaAllReduceIpcEligibleTest, ReadsNoBufferPointer) {
  void* const buffers[] = {kSendbuff, kRecvbuff, reinterpret_cast<void*>(0x14), reinterpret_cast<void*>(0x22), nullptr};
  const std::pair<size_t, ncclDataType_t> cases[] = {{4, ncclFloat32},
                                                     {3, ncclFloat32},
                                                     {1024, ncclBfloat16},
                                                     {kFp32CountAtThreshold, ncclFloat32},
                                                     {kFp32CountAtThreshold + 4 * kDdaNranks, ncclFloat32},
                                                     {kFp32CountAtThreshold + kDdaNranks, ncclFloat32}};
  for (const auto& [count, datatype] : cases) {
    const bool want = Eligible(count, datatype);
    for (void* send : buffers) {
      for (void* recv : buffers) {
        EXPECT_EQ(want, ncclAllReduceDdaIpcEligible(mock_.get(), send, recv, count, datatype, ncclSum))
          << "count " << count << " send " << send << " recv " << recv;
      }
    }
  }
  EXPECT_TRUE(ncclAllReduceDdaIpcEligible(mock_.get(), reinterpret_cast<void*>(0x14), reinterpret_cast<void*>(0x14), 4,
                                          ncclFloat32, ncclSum));
}

// ---------------------------------------------------------------------------
// ncclAllReduceDdaIpc / ncclAllReduceDdaIpcTyped
// ---------------------------------------------------------------------------

struct Launch {
  const void* kernel;
  unsigned gridX;
  unsigned blockX;
  void* ipcbuffs;
  size_t count;
  const void* sendbuff;
  void* recvbuff;
  int rank;
  hipStream_t stream;
  hipEvent_t stopEvent;
  size_t memcpysBefore;
  IpcGpuBarrier barrier;
};

class DdaAllReduceIpcDispatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ResetHipFakes();
    g_hipMemcpyAsync = [this](void*, const void*, size_t, hipMemcpyKind, hipStream_t stream) {
      memcpyStreams_.push_back(stream);
      return hipSuccess;
    };
    g_hipGetLastError = []() { return hipSuccess; };
    g_hipExtLaunchKernel = [this](const void* kernel, dim3 grid, dim3 block, void** args, size_t, hipStream_t stream,
                                  hipEvent_t, hipEvent_t stopEvent, int) {
      launches_.push_back({kernel, grid.x, block.x, *static_cast<void**>(args[0]), *static_cast<size_t*>(args[2]),
                           *static_cast<const void**>(args[3]), *static_cast<void**>(args[1]),
                           *static_cast<int*>(args[4]), stream, stopEvent, g_hipMemcpyAsyncArgs.size(),
                           *static_cast<IpcGpuBarrier*>(args[5])});
      return hipSuccess;
    };
    mock_.comm.ddaIpcBarrierState = BarrierState();
    mock_.comm.rank = 3;
    mock_.comm.addonStopEvent = kStopEvent;
  }
  void TearDown() override {
    ResetHipFakes();
    ResetNcclFakes();
    g_rcclDdaIpcGeomTable = [](const ncclComm*) -> const rcclArchThresholds* { return nullptr; };
  }

  // Routes the launcher to geomTable_, whose AllReduce rules are `rules`.
  void SetGeomRules(std::initializer_list<rcclDdaIpcGeomRule> rules) {
    geomTable_ = rcclArchThresholds{};
    size_t i = 0;
    for (const rcclDdaIpcGeomRule& rule : rules) {
      geomTable_.ddaIpcGeom[ncclFuncAllReduce][i++] = rule;
    }
    g_rcclDdaIpcGeomTable = [this](const ncclComm* comm) {
      EXPECT_EQ(comm, mock_.get());
      return &geomTable_;
    };
  }

  // The last launch's grid.x and block.x, checked against what ncclAllReduceDdaIpcBlocks reports.
  std::pair<unsigned, unsigned> LastGeom(size_t count, ncclDataType_t datatype) {
    EXPECT_FALSE(launches_.empty());
    EXPECT_EQ(launches_.back().gridX, ncclAllReduceDdaIpcBlocks(mock_.get(), count, datatype));
    return {launches_.back().gridX, launches_.back().blockX};
  }

  ncclResult_t Run(size_t count, ncclDataType_t datatype) {
    return ncclAllReduceDdaIpc(kSendbuff, kRecvbuff, count, datatype, ncclSum, mock_.get(), kStream);
  }

  ncclResult_t RunInPlace(size_t count, ncclDataType_t datatype) {
    return ncclAllReduceDdaIpc(kRecvbuff, kRecvbuff, count, datatype, ncclSum, mock_.get(), kStream);
  }

  // The kernel one call of count floats on these buffers launches.
  const void* KernelFor(const void* sendbuff, void* recvbuff, size_t count) {
    launches_.clear();
    EXPECT_EQ(ncclSuccess, ncclAllReduceDdaIpc(sendbuff, recvbuff, count, ncclFloat32, ncclSum, mock_.get(), kStream));
    EXPECT_EQ(1u, launches_.size());
    return launches_.empty() ? nullptr : launches_.back().kernel;
  }

  template <bool kInPlace, bool kBanked, bool kAligned>
  static const void* FlatOf() {
    return reinterpret_cast<const void*>(
      &dda::common::ddaAllReduceFlatIpc<float, kDdaNranks, false, kInPlace, kBanked, kAligned>);
  }

  template <bool kCopyInKernel, bool kInPlace, bool kAligned>
  static const void* TreeOf() {
    return reinterpret_cast<const void*>(
      &dda::common::ddaAllReduceTreeIpc<float, kDdaNranks, false, kCopyInKernel, kInPlace, kAligned>);
  }

  template <typename T>
  static const void* Flat() {
    return reinterpret_cast<const void*>(&dda::common::ddaAllReduceFlatIpc<T, kDdaNranks, false>);
  }

  template <typename T>
  static const void* Tree() {
    return reinterpret_cast<const void*>(&dda::common::ddaAllReduceTreeIpc<T, kDdaNranks, false>);
  }

  template <typename T>
  static const void* BankedFlat() {
    return reinterpret_cast<const void*>(&dda::common::ddaAllReduceFlatIpc<T, kDdaNranks, false, false, true>);
  }

  template <typename T>
  static const void* StagedTree() {
    return reinterpret_cast<const void*>(&dda::common::ddaAllReduceTreeIpc<T, kDdaNranks, false, true>);
  }

  template <typename T>
  static const void* InPlaceFlat() {
    return reinterpret_cast<const void*>(&dda::common::ddaAllReduceFlatIpc<T, kDdaNranks, false, true>);
  }

  template <typename T>
  static const void* InPlaceStagedTree() {
    return reinterpret_cast<const void*>(&dda::common::ddaAllReduceTreeIpc<T, kDdaNranks, false, true, true>);
  }

  // Points the comm at table_ with ddaArTreeKernelCopyMaxBytes = cap.
  void SetTableCap(size_t cap) {
    table_.ddaArTreeKernelCopyMaxBytes = cap;
    mock_.comm.archThresholds = &table_;
  }

  rcclArchThresholds table_{};
  rcclArchThresholds geomTable_{};
  const hipEvent_t kStopEvent = reinterpret_cast<hipEvent_t>(0x77);
  const hipStream_t kStream = reinterpret_cast<hipStream_t>(0x88);
  DdaIpcMockComm mock_;
  std::vector<Launch> launches_;
  std::vector<hipStream_t> memcpyStreams_;
};

TEST_F(DdaAllReduceIpcDispatchTest, UnsupportedDatatypeReturnsInvalidArgumentWithoutLaunching) {
  for (ncclDataType_t datatype : {ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64, ncclFloat64}) {
    EXPECT_EQ(ncclInvalidArgument, Run(16, datatype)) << "datatype " << datatype;
  }
  EXPECT_TRUE(launches_.empty());
  EXPECT_EQ(0, g_hipMemcpyAsyncCalls);
}

TEST_F(DdaAllReduceIpcDispatchTest, Float32LaunchesFloatKernel) {
  ASSERT_EQ(ncclSuccess, Run(16, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Flat<float>(), launches_[0].kernel);
}

TEST_F(DdaAllReduceIpcDispatchTest, Float16LaunchesHalfKernel) {
  ASSERT_EQ(ncclSuccess, Run(16, ncclFloat16));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Flat<half>(), launches_[0].kernel);
}

TEST_F(DdaAllReduceIpcDispatchTest, Bfloat16LaunchesBf16Kernel) {
  ASSERT_EQ(ncclSuccess, Run(16, ncclBfloat16));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Flat<bf16>(), launches_[0].kernel);
}

TEST_F(DdaAllReduceIpcDispatchTest, EachMissingIpcResourceReturnsInvalidUsageWithoutLaunching) {
  ncclComm& comm = mock_.comm;
  for (int missing = 0; missing < 4; ++missing) {
    comm.ddaIpcMemHandler = missing == 0 ? nullptr : reinterpret_cast<ncclIpcMemHandler*>(0x1);
    comm.ddaScratch = missing == 1 ? nullptr : reinterpret_cast<void*>(0x2);
    comm.ddaPeerPtrsDev = missing == 2 ? nullptr : reinterpret_cast<void*>(0x3);
    comm.ddaIpcBarrierState = missing == 3 ? nullptr : BarrierState();
    EXPECT_EQ(ncclInvalidUsage, Run(16, ncclFloat32)) << "missing resource " << missing;
  }
  EXPECT_TRUE(launches_.empty());
}

TEST_F(DdaAllReduceIpcDispatchTest, ScratchCheckUsesTheDispatchedElementSize) {
  mock_.comm.ddaScratchBytes = 64;
  EXPECT_EQ(ncclSuccess, Run(32, ncclFloat16));
  EXPECT_EQ(ncclInvalidArgument, Run(17, ncclFloat32));
  EXPECT_EQ(1u, launches_.size());
}

TEST_F(DdaAllReduceIpcDispatchTest, LaunchCarriesBuffersCountRankAndTakesStopEvent) {
  ASSERT_EQ(ncclSuccess, Run(64, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(mock_.comm.ddaPeerPtrsDev, launches_[0].ipcbuffs);
  EXPECT_EQ(64u, launches_[0].count);
  EXPECT_EQ(kSendbuff, launches_[0].sendbuff);
  EXPECT_EQ(kRecvbuff, launches_[0].recvbuff);
  EXPECT_EQ(3, launches_[0].rank);
  EXPECT_EQ(kStream, launches_[0].stream);
  EXPECT_EQ(kStopEvent, launches_[0].stopEvent);
  EXPECT_EQ(nullptr, mock_.comm.addonStopEvent);
  EXPECT_TRUE(SameBarrier(BarrierState()->barrierHost, launches_[0].barrier));
}

TEST_F(DdaAllReduceIpcDispatchTest, PayloadAtThresholdRunsFlatWithoutCopy) {
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAtThreshold, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Flat<float>(), launches_[0].kernel);
  EXPECT_EQ(0, g_hipMemcpyAsyncCalls);
}

TEST_F(DdaAllReduceIpcDispatchTest, PayloadAboveThresholdRunsTree) {
  const size_t count = kFp32CountAtThreshold + 4 * kDdaNranks;
  ASSERT_EQ(ncclSuccess, Run(count, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Tree<float>(), launches_[0].kernel);
  EXPECT_EQ(count, launches_[0].count);
}

TEST_F(DdaAllReduceIpcDispatchTest, LargeTreePayloadIsCopiedToScratchBeforeLaunch) {
  const size_t count = kFp32CountCopiedBeforeTree;
  ASSERT_EQ(ncclSuccess, Run(count, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Tree<float>(), launches_[0].kernel);
  ASSERT_EQ(1u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(1u, launches_[0].memcpysBefore);
  EXPECT_EQ(mock_.comm.ddaScratch, g_hipMemcpyAsyncArgs[0].dst);
  EXPECT_EQ(kSendbuff, g_hipMemcpyAsyncArgs[0].src);
  EXPECT_EQ(count * sizeof(float), g_hipMemcpyAsyncArgs[0].bytes);
  ASSERT_EQ(1u, memcpyStreams_.size());
  EXPECT_EQ(kStream, memcpyStreams_[0]);
  EXPECT_EQ(kStream, launches_[0].stream);
}

// A zero table cap keeps every tree on the copy before the launch.
TEST_F(DdaAllReduceIpcDispatchTest, TreeCopiesBeforeTheLaunchWithAZeroTableCap) {
  SetTableCap(0);
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAtThreshold + 4 * kDdaNranks, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Tree<float>(), launches_[0].kernel);
  EXPECT_EQ(1u, launches_[0].memcpysBefore);
  EXPECT_EQ(1, g_hipMemcpyAsyncCalls);
}

// Up to the table cap the tree stages in the kernel: one launch, no copy, same grid as the host-copied tree.
TEST_F(DdaAllReduceIpcDispatchTest, TreeAtOrBelowTheTableCapStagesInTheKernel) {
  SetTableCap(kTableCapBytes);
  for (size_t count : {kFp32CountAtThreshold + 4 * kDdaNranks, kFp32CountAt2MiB}) {
    ASSERT_EQ(ncclSuccess, Run(count, ncclFloat32)) << "count " << count;
  }
  ASSERT_EQ(ncclSuccess, Run(2 * kFp32CountAt2MiB, ncclBfloat16));
  ASSERT_EQ(ncclSuccess, Run(2 * kFp32CountAt2MiB, ncclFloat16));
  ASSERT_EQ(4u, launches_.size());
  for (const Launch& launch : launches_) {
    EXPECT_EQ(0u, launch.memcpysBefore);
  }
  EXPECT_EQ(StagedTree<float>(), launches_[0].kernel);
  EXPECT_EQ(StagedTree<float>(), launches_[1].kernel);
  EXPECT_EQ(StagedTree<bf16>(), launches_[2].kernel);
  EXPECT_EQ(StagedTree<half>(), launches_[3].kernel);
  EXPECT_EQ(ncclAllReduceDdaIpcBlocks(nullptr, kFp32CountAt2MiB, ncclFloat32), launches_[1].gridX);
  EXPECT_EQ(512u, launches_[1].blockX);
  EXPECT_EQ(0, g_hipMemcpyAsyncCalls);
}

TEST_F(DdaAllReduceIpcDispatchTest, TreeAboveTheTableCapCopiesBeforeTheLaunch) {
  SetTableCap(kTableCapBytes);
  ASSERT_EQ(ncclSuccess, Run(kFp32CountPast2MiB, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Tree<float>(), launches_[0].kernel);
  ASSERT_EQ(1u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(1u, launches_[0].memcpysBefore);
  EXPECT_EQ(kFp32CountPast2MiB * sizeof(float), g_hipMemcpyAsyncArgs[0].bytes);
}

// The cap never moves the flat/tree split: flat sizes keep the flat kernel, which always copies in the kernel.
TEST_F(DdaAllReduceIpcDispatchTest, TableCapLeavesFlatSizesOnTheFlatKernel) {
  SetTableCap(kTableCapBytes);
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAtThreshold, ncclFloat32));
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAtThreshold + 4, ncclFloat32));
  ASSERT_EQ(2u, launches_.size());
  EXPECT_EQ(Flat<float>(), launches_[0].kernel);
  EXPECT_EQ(Flat<float>(), launches_[1].kernel);
  EXPECT_EQ(0, g_hipMemcpyAsyncCalls);
}

// The env var replaces the table cap: 0 and other negatives (-2) disable, -1 reads the table, and no table is needed.
TEST_F(DdaAllReduceIpcDispatchTest, KernelCopyMaxBytesEnvOverridesTheTableCap) {
  constexpr const char* kEnv = "RCCL_DDA_AR_TREE_KERNEL_COPY_MAX_BYTES";
  SetTableCap(kTableCapBytes);
  g_loadParam = ParamOverride({{kEnv, 0}});
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAt2MiB, ncclFloat32));
  g_loadParam = ParamOverride({{kEnv, -2}});
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAt2MiB, ncclFloat32));
  g_loadParam = ParamOverride({{kEnv, 4 << 20}});
  ASSERT_EQ(ncclSuccess, Run(kFp32CountPast2MiB, ncclFloat32));
  ASSERT_EQ(ncclSuccess, Run(2 * kFp32CountAt2MiB + 4 * kDdaNranks, ncclFloat32));
  g_loadParam = ParamOverride({{kEnv, -1}});
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAt2MiB, ncclFloat32));
  mock_.comm.archThresholds = nullptr;
  g_loadParam = ParamOverride({{kEnv, 4 << 20}});
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAt2MiB, ncclFloat32));
  ASSERT_EQ(6u, launches_.size());
  EXPECT_EQ(Tree<float>(), launches_[0].kernel);
  EXPECT_EQ(Tree<float>(), launches_[1].kernel);
  EXPECT_EQ(StagedTree<float>(), launches_[2].kernel);
  EXPECT_EQ(Tree<float>(), launches_[3].kernel);
  EXPECT_EQ(StagedTree<float>(), launches_[4].kernel);
  EXPECT_EQ(StagedTree<float>(), launches_[5].kernel);
  EXPECT_EQ(3, g_hipMemcpyAsyncCalls);
}

// sendbuff == recvbuff picks the kInPlace kernels, which read their input through recvbuff; distinct buffers do not.
TEST_F(DdaAllReduceIpcDispatchTest, InPlaceFlatLaunchesTheInPlaceFlatKernel) {
  ASSERT_NE(Flat<float>(), InPlaceFlat<float>());
  ASSERT_EQ(ncclSuccess, RunInPlace(16, ncclFloat32));
  ASSERT_EQ(ncclSuccess, Run(16, ncclFloat32));
  ASSERT_EQ(ncclSuccess, RunInPlace(kFp16CountAtThreshold, ncclBfloat16));
  ASSERT_EQ(3u, launches_.size());
  EXPECT_EQ(InPlaceFlat<float>(), launches_[0].kernel);
  EXPECT_EQ(kRecvbuff, launches_[0].sendbuff);
  EXPECT_EQ(kRecvbuff, launches_[0].recvbuff);
  EXPECT_EQ(Flat<float>(), launches_[1].kernel);
  EXPECT_EQ(InPlaceFlat<bf16>(), launches_[2].kernel);
}

TEST_F(DdaAllReduceIpcDispatchTest, InPlaceTreeAtOrBelowTheTableCapLaunchesTheInPlaceStagedTree) {
  ASSERT_NE(StagedTree<float>(), InPlaceStagedTree<float>());
  SetTableCap(kTableCapBytes);
  ASSERT_EQ(ncclSuccess, RunInPlace(kFp32CountAt2MiB, ncclFloat32));
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAt2MiB, ncclFloat32));
  ASSERT_EQ(ncclSuccess, RunInPlace(2 * kFp32CountAt2MiB, ncclFloat16));
  ASSERT_EQ(3u, launches_.size());
  EXPECT_EQ(InPlaceStagedTree<float>(), launches_[0].kernel);
  EXPECT_EQ(StagedTree<float>(), launches_[1].kernel);
  EXPECT_EQ(InPlaceStagedTree<half>(), launches_[2].kernel);
  EXPECT_EQ(0, g_hipMemcpyAsyncCalls);
}

// The host-copied tree never reads sendbuff, so in-place keeps the one tree kernel.
TEST_F(DdaAllReduceIpcDispatchTest, InPlaceTreeAboveTheTableCapKeepsTheHostCopiedTree) {
  SetTableCap(kTableCapBytes);
  ASSERT_EQ(ncclSuccess, RunInPlace(kFp32CountPast2MiB, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Tree<float>(), launches_[0].kernel);
  ASSERT_EQ(1u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(kRecvbuff, g_hipMemcpyAsyncArgs[0].src);
  EXPECT_EQ(1u, launches_[0].memcpysBefore);
}

// Each rank picks its own instance from the buffers its kernel touches: the 16 B one when they are aligned, else the
// one that touches them at element alignment. The host-copied tree never reads sendbuff, so only recvbuff counts.
TEST_F(DdaAllReduceIpcDispatchTest, AlignedInstanceFollowsTheBuffersThisRankTouches) {
  void* const oddSend = reinterpret_cast<void*>(0x14);
  void* const oddRecv = reinterpret_cast<void*>(0x28);
  ASSERT_NE((FlatOf<false, false, true>()), (FlatOf<false, false, false>()));
  EXPECT_EQ((FlatOf<false, false, true>()), KernelFor(kSendbuff, kRecvbuff, 4));
  EXPECT_EQ((FlatOf<false, false, false>()), KernelFor(oddSend, kRecvbuff, 4));
  EXPECT_EQ((FlatOf<false, false, false>()), KernelFor(kSendbuff, oddRecv, 1024));
  EXPECT_EQ((FlatOf<true, false, true>()), KernelFor(kRecvbuff, kRecvbuff, 4));
  EXPECT_EQ((FlatOf<true, false, false>()), KernelFor(oddRecv, oddRecv, kFp32CountAtThreshold));

  const size_t tree = kFp32CountAtThreshold + 4 * kDdaNranks;
  EXPECT_EQ((TreeOf<false, false, true>()), KernelFor(oddSend, kRecvbuff, tree));
  EXPECT_EQ((TreeOf<false, false, false>()), KernelFor(kSendbuff, oddRecv, tree));
  EXPECT_EQ((TreeOf<false, false, false>()), KernelFor(oddRecv, oddRecv, tree));
  SetTableCap(kTableCapBytes);
  EXPECT_EQ((TreeOf<true, false, true>()), KernelFor(kSendbuff, kRecvbuff, tree));
  EXPECT_EQ((TreeOf<true, false, false>()), KernelFor(oddSend, kRecvbuff, tree));
  EXPECT_EQ((TreeOf<true, false, false>()), KernelFor(kSendbuff, oddRecv, tree));
  EXPECT_EQ((TreeOf<true, true, false>()), KernelFor(oddRecv, oddRecv, tree));
  EXPECT_EQ((TreeOf<true, true, true>()), KernelFor(kRecvbuff, kRecvbuff, tree));
  // Every call carries its own buffers into the kernel.
  KernelFor(oddSend, oddRecv, 4);
  EXPECT_EQ(oddSend, launches_[0].sendbuff);
  EXPECT_EQ(oddRecv, launches_[0].recvbuff);
}

TEST_F(DdaAllReduceIpcDispatchTest, BankedScratchKeepsTheBankForAnUnalignedRank) {
  mock_.comm.ddaIpcBarrierState = BankedBarrierState();
  EXPECT_EQ((FlatOf<false, true, false>()), KernelFor(kSendbuff, reinterpret_cast<void*>(0x24), 64));
  EXPECT_EQ(kStagingBankPeerPtrsDev, launches_[0].ipcbuffs);
  EXPECT_EQ((FlatOf<true, true, false>()), KernelFor(reinterpret_cast<void*>(0x24), reinterpret_cast<void*>(0x24), 64));
  EXPECT_EQ((FlatOf<false, true, true>()), KernelFor(kSendbuff, kRecvbuff, 64));
}

TEST_F(DdaAllReduceIpcDispatchTest, ScratchCopyErrorIsReportedWithoutLaunching) {
  g_hipMemcpyAsync = [](void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipErrorInvalidValue; };
  EXPECT_EQ(ncclUnhandledCudaError, Run(kFp32CountCopiedBeforeTree, ncclFloat32));
  EXPECT_EQ(1, g_hipMemcpyAsyncCalls);
  EXPECT_TRUE(launches_.empty());
}

TEST_F(DdaAllReduceIpcDispatchTest, AboveThresholdCountNotDivisibleByRanksFallsBackToFlat) {
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAtThreshold + 4, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Flat<float>(), launches_[0].kernel);
  EXPECT_EQ(0, g_hipMemcpyAsyncCalls);
}

TEST_F(DdaAllReduceIpcDispatchTest, ThresholdIsInBytesNotElements) {
  ASSERT_EQ(ncclSuccess, Run(kFp16CountAtThreshold, ncclBfloat16));
  ASSERT_EQ(ncclSuccess, Run(kFp16CountAtThreshold + 8 * kDdaNranks, ncclBfloat16));
  ASSERT_EQ(2u, launches_.size());
  EXPECT_EQ(Flat<bf16>(), launches_[0].kernel);
  EXPECT_EQ(Tree<bf16>(), launches_[1].kernel);
}

TEST_F(DdaAllReduceIpcDispatchTest, LaunchGeometryFollowsTheDispatchedElementSize) {
  ASSERT_EQ(ncclSuccess, Run(4096, ncclBfloat16));
  ASSERT_EQ(ncclSuccess, Run(4096, ncclFloat32));
  ASSERT_EQ(2u, launches_.size());
  EXPECT_EQ(1u, launches_[0].gridX);
  EXPECT_EQ(512u, launches_[0].blockX);
  EXPECT_EQ(2u, launches_[1].gridX);
  EXPECT_EQ(512u, launches_[1].blockX);
}

TEST_F(DdaAllReduceIpcDispatchTest, LaunchErrorIsReported) {
  g_hipGetLastError = []() { return hipErrorLaunchFailure; };
  EXPECT_EQ(ncclUnhandledCudaError, Run(16, ncclFloat32));
}

TEST_F(DdaAllReduceIpcDispatchTest, BankedScratchBanksTheFlatKernelOnTheBankTable) {
  mock_.comm.ddaIpcBarrierState = BankedBarrierState();
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAtThreshold, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(BankedFlat<float>(), launches_[0].kernel);
  EXPECT_NE(Flat<float>(), launches_[0].kernel);
  EXPECT_EQ(kStagingBankPeerPtrsDev, launches_[0].ipcbuffs);
  EXPECT_EQ(0, g_hipMemcpyAsyncCalls);
  EXPECT_TRUE(SameBarrier(BankedBarrierState()->barrierHost, launches_[0].barrier));
}

TEST_F(DdaAllReduceIpcDispatchTest, BankedScratchKeepsTheHostCopiedTreeOnTheScratchTable) {
  mock_.comm.ddaIpcBarrierState = FullBankBarrierState();
  ASSERT_TRUE(nccl_dda_detail::ddaIpcCallBanked(mock_.comm.ddaIpcBarrierState,
                                              kFp32CountCopiedBeforeTree * sizeof(float)));
  ASSERT_EQ(ncclSuccess, Run(kFp32CountCopiedBeforeTree, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Tree<float>(), launches_[0].kernel);
  EXPECT_EQ(mock_.comm.ddaPeerPtrsDev, launches_[0].ipcbuffs);
  ASSERT_EQ(1u, g_hipMemcpyAsyncArgs.size());
  EXPECT_EQ(mock_.comm.ddaScratch, g_hipMemcpyAsyncArgs[0].dst);
}

TEST_F(DdaAllReduceIpcDispatchTest, BankedScratchFlatPayloadAboveABankRunsTheUnbankedKernel) {
  mock_.comm.ddaIpcBarrierState = BankedBarrierState();
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAtThreshold + 4, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Flat<float>(), launches_[0].kernel);
  EXPECT_EQ(mock_.comm.ddaPeerPtrsDev, launches_[0].ipcbuffs);
}

TEST_F(DdaAllReduceIpcDispatchTest, BankedScratchPreservesTheInPlaceFlatInstantiation) {
  mock_.comm.ddaIpcBarrierState = BankedBarrierState();
  ASSERT_EQ(ncclSuccess, RunInPlace(kFp32CountAtThreshold, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ((reinterpret_cast<const void*>(&dda::common::ddaAllReduceFlatIpc<float, kDdaNranks, false, true, true>)),
            launches_[0].kernel);
  EXPECT_EQ(kStagingBankPeerPtrsDev, launches_[0].ipcbuffs);
  EXPECT_EQ(0, g_hipMemcpyAsyncCalls);
}

TEST_F(DdaAllReduceIpcDispatchTest, BankedScratchKeepsTheKernelCopiedTreeOnTheScratchTable) {
  constexpr size_t count = (2u << 20) / sizeof(float);
  mock_.comm.ddaIpcBarrierState = FullBankBarrierState();
  SetTableCap(4u << 20);
  ASSERT_TRUE(nccl_dda_detail::ddaIpcCallBanked(mock_.comm.ddaIpcBarrierState, count * sizeof(float)));
  ASSERT_EQ(ncclSuccess, Run(count, ncclFloat32));
  ASSERT_EQ(ncclSuccess, RunInPlace(count, ncclFloat32));
  ASSERT_EQ(2u, launches_.size());
  EXPECT_EQ(StagedTree<float>(), launches_[0].kernel);
  EXPECT_EQ(InPlaceStagedTree<float>(), launches_[1].kernel);
  for (const Launch& launch : launches_) {
    EXPECT_EQ(mock_.comm.ddaPeerPtrsDev, launch.ipcbuffs);
  }
  EXPECT_EQ(0, g_hipMemcpyAsyncCalls);
}

TEST_F(DdaAllReduceIpcDispatchTest, BankedScratchBanksTheFlatKernelOfTheDispatchedType) {
  mock_.comm.ddaIpcBarrierState = BankedBarrierState();
  ASSERT_EQ(ncclSuccess, Run(kFp16CountAtThreshold, ncclBfloat16));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(BankedFlat<bf16>(), launches_[0].kernel);
  EXPECT_EQ(kStagingBankPeerPtrsDev, launches_[0].ipcbuffs);
}

// Push tier: 16 KiB minimum, one block per 64 KiB, at most 8 blocks (the gfx120x table).
class DdaAllReduceIpcPushTest : public DdaAllReduceIpcDispatchTest {
 protected:
  void SetUp() override {
    DdaAllReduceIpcDispatchTest::SetUp();
    table_.ddaArIpcPushMinBytes = 16 * 1024;
    table_.ddaArIpcPushBlockBytes = 64 * 1024;
    table_.ddaArIpcPushMaxBlocks = 8;
    mock_.comm.archThresholds = &table_;
    mock_.comm.ddaIpcBarrierState = PushBarrierState();
    mock_.comm.ddaScratchBytes = 64u << 20;
  }

  static DdaIpcBarrierState* PushBarrierState() {
    static DdaIpcBarrierState* const state = [] {
      auto* s = new DdaIpcBarrierState();
      std::memset(static_cast<void*>(&s->barrierHost), 0x3c, sizeof(s->barrierHost));
      s->pushPeerPtrsDev = kPushPeerPtrsDev;
      return s;
    }();
    return state;
  }

  template <typename T, bool kInPlace = false, bool kAligned = true>
  static const void* Push() {
    return reinterpret_cast<const void*>(&dda::common::ddaAllReduceTwoShotPushIpc<T, kDdaNranks, kInPlace, kAligned>);
  }

  static inline void* const kPushPeerPtrsDev = reinterpret_cast<void*>(0xB00);
};

TEST_F(DdaAllReduceIpcPushTest, RunsFromItsMinimumOnThePushBufferWithOneBlockPer64KiB) {
  ASSERT_EQ(ncclSuccess, Run((16u << 10) / sizeof(float), ncclFloat32));
  ASSERT_EQ(ncclSuccess, Run((256u << 10) / sizeof(float), ncclFloat32));
  ASSERT_EQ(ncclSuccess, Run((1u << 20) / sizeof(uint16_t), ncclBfloat16));
  ASSERT_EQ(ncclSuccess, RunInPlace((16u << 20) / sizeof(uint16_t), ncclFloat16));
  ASSERT_EQ(4u, launches_.size());
  EXPECT_EQ((Push<float>()), launches_[0].kernel);
  EXPECT_EQ((Push<float>()), launches_[1].kernel);
  EXPECT_EQ((Push<bf16>()), launches_[2].kernel);
  EXPECT_EQ((Push<half, true>()), launches_[3].kernel);
  EXPECT_EQ(1u, launches_[0].gridX);
  EXPECT_EQ(4u, launches_[1].gridX);
  EXPECT_EQ(8u, launches_[2].gridX);
  EXPECT_EQ(8u, launches_[3].gridX);
  for (const Launch& launch : launches_) {
    EXPECT_EQ(512u, launch.blockX);
    EXPECT_EQ(kPushPeerPtrsDev, launch.ipcbuffs);
    EXPECT_TRUE(SameBarrier(PushBarrierState()->barrierHost, launch.barrier));
  }
  EXPECT_EQ(0, g_hipMemcpyAsyncCalls);
  EXPECT_EQ(4u, ncclAllReduceDdaIpcBlocks(mock_.get(), (256u << 10) / sizeof(float), ncclFloat32));
}

// As for the other kernels, each rank picks the instance for the user buffers it touches; in place reads recvbuff only.
TEST_F(DdaAllReduceIpcPushTest, AlignedInstanceFollowsTheBuffersThisRankTouches) {
  void* const oddSend = reinterpret_cast<void*>(0x14);
  void* const oddRecv = reinterpret_cast<void*>(0x28);
  const size_t count = (64u << 10) / sizeof(float);
  ASSERT_NE((Push<float, false, true>()), (Push<float, false, false>()));
  EXPECT_EQ((Push<float, false, true>()), KernelFor(kSendbuff, kRecvbuff, count));
  EXPECT_EQ((Push<float, false, false>()), KernelFor(oddSend, kRecvbuff, count));
  EXPECT_EQ((Push<float, false, false>()), KernelFor(kSendbuff, oddRecv, count));
  EXPECT_EQ((Push<float, true, true>()), KernelFor(kRecvbuff, kRecvbuff, count));
  EXPECT_EQ((Push<float, true, false>()), KernelFor(oddRecv, oddRecv, count));
  EXPECT_EQ(kPushPeerPtrsDev, launches_[0].ipcbuffs);
}

TEST_F(DdaAllReduceIpcPushTest, BelowTheMinimumTheFlatKernelRuns) {
  ASSERT_EQ(ncclSuccess, Run((16u << 10) / sizeof(float) - 4, ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Flat<float>(), launches_[0].kernel);
  EXPECT_EQ(mock_.comm.ddaPeerPtrsDev, launches_[0].ipcbuffs);
}

// The kernel moves whole 16-byte vectors per rank slice and stages scatter and gather slots for the whole message.
TEST_F(DdaAllReduceIpcPushTest, SlicesThatAreNotWholeVectorsOrMessagesPastHalfTheBufferFallBack) {
  ASSERT_EQ(ncclSuccess, Run((32u << 10) / sizeof(float) + 4, ncclFloat32));   // count not a multiple of 8
  ASSERT_EQ(ncclSuccess, Run(kFp32CountAtThreshold + kDdaNranks, ncclFloat32));  // 4-byte slices past the tree
  const size_t pastHalf = nccl_dda_detail::kDdaIpcPushBufferBytes / 2 + 16 * kDdaNranks;
  ASSERT_EQ(ncclSuccess, Run(pastHalf / sizeof(float), ncclFloat32));
  ASSERT_EQ(3u, launches_.size());
  EXPECT_EQ(Flat<float>(), launches_[0].kernel);
  EXPECT_EQ(Tree<float>(), launches_[1].kernel);
  EXPECT_EQ(Tree<float>(), launches_[2].kernel);
}

TEST_F(DdaAllReduceIpcPushTest, WithoutAPushBufferTheTreeRuns) {
  mock_.comm.ddaIpcBarrierState = BarrierState();
  ASSERT_EQ(ncclSuccess, Run((1u << 20) / sizeof(float), ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Tree<float>(), launches_[0].kernel);
}

TEST_F(DdaAllReduceIpcPushTest, ATableMinimumOfZeroTurnsThePushTierOff) {
  table_.ddaArIpcPushMinBytes = 0;
  ASSERT_EQ(ncclSuccess, Run((1u << 20) / sizeof(float), ncclFloat32));
  ASSERT_EQ(1u, launches_.size());
  EXPECT_EQ(Tree<float>(), launches_[0].kernel);
}

// The rules key on the message bytes, not the element count; blocks 0 and sizes past the last rule keep the default.
TEST_F(DdaAllReduceIpcDispatchTest, GeomRuleKeysOnMessageBytes) {
  SetGeomRules({{4u << 10, 0, 0}, {8u << 10, 4, 128}});
  ASSERT_EQ(ncclSuccess, Run(1024, ncclFloat32));
  EXPECT_EQ(std::make_pair(1u, 256u), LastGeom(1024, ncclFloat32));
  ASSERT_EQ(ncclSuccess, Run(2048, ncclFloat32));
  EXPECT_EQ(std::make_pair(4u, 128u), LastGeom(2048, ncclFloat32));
  ASSERT_EQ(ncclSuccess, Run(4096, ncclBfloat16));
  EXPECT_EQ(std::make_pair(4u, 128u), LastGeom(4096, ncclBfloat16));
  ASSERT_EQ(ncclSuccess, Run(4096, ncclFloat32));
  EXPECT_EQ(std::make_pair(2u, 512u), LastGeom(4096, ncclFloat32));
}

TEST_F(DdaAllReduceIpcDispatchTest, GeomRuleIsClampedTo24BlocksAnd64To512Threads) {
  const std::pair<rcclDdaIpcGeomRule, std::pair<unsigned, unsigned>> cases[] = {
      {{8u << 10, 30, 2048}, {24, 512}}, {{8u << 10, 3, 130}, {3, 128}}, {{8u << 10, 3, 63}, {3, 64}}};
  for (const auto& [rule, want] : cases) {
    SetGeomRules({rule});
    ASSERT_EQ(ncclSuccess, Run(2048, ncclFloat32));
    EXPECT_EQ(want, LastGeom(2048, ncclFloat32)) << rule.blocks << " x " << rule.threads;
  }
}

// A rule moves the grid only: the flat, in-place and banked kernel choices stay as they were.
TEST_F(DdaAllReduceIpcDispatchTest, GeomRuleKeepsTheFlatKernelChoice) {
  SetGeomRules({{8u << 10, 4, 128}});
  ASSERT_EQ(ncclSuccess, Run(2048, ncclFloat32));
  ASSERT_EQ(ncclSuccess, RunInPlace(2048, ncclFloat32));
  mock_.comm.ddaIpcBarrierState = BankedBarrierState();
  ASSERT_EQ(ncclSuccess, Run(2048, ncclFloat32));
  ASSERT_EQ(3u, launches_.size());
  EXPECT_EQ(Flat<float>(), launches_[0].kernel);
  EXPECT_EQ(InPlaceFlat<float>(), launches_[1].kernel);
  EXPECT_EQ(BankedFlat<float>(), launches_[2].kernel);
  EXPECT_EQ(kStagingBankPeerPtrsDev, launches_[2].ipcbuffs);
  for (const Launch& launch : launches_) {
    EXPECT_EQ(4u, launch.gridX);
    EXPECT_EQ(128u, launch.blockX);
  }
}

// ---------------------------------------------------------------------------
// ncclAllReduceDdaIpcBlocks
// ---------------------------------------------------------------------------

// The 24-block cap is spelled out rather than read from DDA_IPC_MAXBLOCKS, so a changed cap fails here.
TEST(DdaAllReduceIpcBlocksTest, GridFollowsElementSizeAndIsCappedAt24Blocks) {
  EXPECT_EQ(1u, ncclAllReduceDdaIpcBlocks(nullptr, 16, ncclFloat32));
  EXPECT_EQ(2u, ncclAllReduceDdaIpcBlocks(nullptr, 4096, ncclFloat32));
  EXPECT_EQ(1u, ncclAllReduceDdaIpcBlocks(nullptr, 4096, ncclBfloat16));
  EXPECT_EQ(24u, ncclAllReduceDdaIpcBlocks(nullptr, 1u << 20, ncclFloat32));
}

}  // namespace
