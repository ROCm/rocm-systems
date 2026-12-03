/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

/**
 * @file DdaIpcIndexDataMPITests.cpp
 * @brief MPI end-to-end checks for the DDA IPC AllReduce and ReduceScatter kernels and for DDA IPC init.
 *
 * DdaIpcMPI_IndexData: every rank sends rank- and index-dependent data, so each element and each slice of the result
 * is distinct. A per-rank constant fill sums to the same value everywhere and hides a kernel that reads or writes the
 * wrong offset. Data changes per call, so stale peer scratch never holds the next call's bytes. AllReduceTreeStaging
 * runs back to back across the tree's kernel copy cap. On gfx950 and gfx942 it also checks DDA Broadcast LL over IPC.
 *
 * DdaIpcMPI_LL: IPC LL one-shots at 1 to 24 blocks, mixed calls, graph replays; needs RCCL_DDA_IPC_LL_THRESHOLD raised.
 *
 * DdaIpcMPI_WideLL: IPC LL one-shots on their wide grids in the table windows (gfx950, gfx942), at the default env.
 *
 * DdaIpcMPI_DenseLL: the IPC DenseLL AllReduce two-phase in its 512 KiB - 1 MiB window (gfx950), at the default env.
 * With RCCL_DDA_IPC_DENSELL=0, or where no window is set, the same calls run on the fallback and are still checked.
 *
 * DdaIpcMPI_CommLifecycle: DDA IPC must come up on a communicator created after another one is destroyed. It needs
 * cuMem, and NCCL_CUMEM_ENABLE is cached at the first read, so run this suite in its own process.
 *
 * Run (example):
 *   mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter=DdaIpcMPI_IndexData.*
 *   RCCL_DDA_IPC_LL_THRESHOLD=2097152 mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter=DdaIpcMPI_LL.*
 *   mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter=DdaIpcMPI_WideLL.*
 *   mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter=DdaIpcMPI_DenseLL.*
 *   mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter=DdaIpcMPI_CommLifecycle.*
 */

#ifdef MPI_TESTS_ENABLED

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <mpi.h>

#include "DeviceBufferHelpers.hpp"
#include "MPIHelpers.hpp"
#include "MPITestBase.hpp"
#include "ResourceGuards.hpp"
#include "TestChecks.hpp"
#include "algorithms/dda/all_reduce/dda_all_reduce.h"
#include "algorithms/dda/device/CollCommon_densell.h"
#include "algorithms/dda/reduce_scatter/dda_reduce_scatter.h"
#include "comm.h"
#include "rccl_arch_thresholds.h"
#include "rccl_common.h"

int64_t rcclParamDdaIpcDenseLL();

using namespace RCCLTestGuards;
using namespace RCCLTestHelpers;

namespace {

// The DDA IPC kernels are compiled for exactly 8 ranks on one node.
constexpr int kDdaIpcRanks = 8;

// Mirrors kDdaFlatTreeThresholdBytes in dda_all_reduce_ipc.cu: AllReduce runs the tree kernel above it.
constexpr size_t kFlatTreeThresholdBytes = 1ULL << 18;

// Tree kernel copy cap AllReduceTreeStaging sets: below every DDA IPC AllReduce cap, so both sides stay on DDA.
constexpr size_t kArStagingCapBytes = 2ULL << 20;

// The fixture's communicator stays alive throughout; cycle 1 is the first one created after a destroy.
constexpr int kLifecycleCycles = 2;

// AllReduce fp32 count of the LL one-shot case: 2 KiB, under the AllReduce IPC LL table cap.
constexpr size_t kLifecycleLLCount = 512;

struct IndexCase {
  ncclDataType_t dtype;
  size_t count;  // AllReduce count, or ReduceScatter recvcount
};

size_t elemBytes(ncclDataType_t dtype) {
  return static_cast<size_t>(ncclTypeSize(dtype));
}

// fp32 sends rank * 1000 + (j + 131 * call) % 997, bf16 rank + (j + 7 * call) % 29: exact sums, new values every call.
float inputValue(ncclDataType_t dtype, int rank, size_t j, int call) {
  const size_t c = static_cast<size_t>(call);
  if (dtype == ncclFloat32) {
    return static_cast<float>(rank) * 1000.0f + static_cast<float>((j + 131 * c) % 997);
  }
  return static_cast<float>(rank) + static_cast<float>((j + 7 * c) % 29);
}

float expectedSum(ncclDataType_t dtype, int nRanks, size_t j, int call) {
  float sum = 0.0f;
  for (int r = 0; r < nRanks; ++r) {
    sum += inputValue(dtype, r, j, call);
  }
  return sum;
}

// Settings under which RCCL legitimately routes away from DDA IPC.
bool ddaRoutingOverridden(const ncclComm* comm) {
  const char* ddaEnable = std::getenv("RCCL_DDA_ENABLE");
  // NCCL_CHECK_MODE and NCCL_CHECK_POINTERS force the enqueue path: native kernel runs, DDA IPC is still reported.
  return comm->checkMode != ncclCheckModeDefault ||
         (ddaEnable != nullptr && std::string(ddaEnable) == "0") || std::getenv("NCCL_ALGO") != nullptr ||
         std::getenv("RCCL_DDA_THRESHOLD") != nullptr;
}

// Points the comm at a copy of its arch table with ddaArTreeKernelCopyMaxBytes = cap; restores the table on scope exit.
class ScopedTreeKernelCopyCap {
public:
  ScopedTreeKernelCopyCap(ncclComm* comm, size_t cap) : comm_(comm), saved_(comm->archThresholds) {
    if (saved_ != nullptr) {
      table_ = *saved_;
      table_.ddaArTreeKernelCopyMaxBytes = cap;
      comm_->archThresholds = &table_;
    }
  }
  ~ScopedTreeKernelCopyCap() {
    comm_->archThresholds = saved_;
  }
  ScopedTreeKernelCopyCap(const ScopedTreeKernelCopyCap&) = delete;
  ScopedTreeKernelCopyCap& operator=(const ScopedTreeKernelCopyCap&) = delete;

private:
  ncclComm* comm_;
  const rcclArchThresholds* saved_;
  rcclArchThresholds table_{};
};

bool ddaIpcReady(const ncclComm* comm) {
  return comm->ddaIpcMemHandler != nullptr && comm->ddaIpcBarrierState != nullptr;
}

// The flag the next DDA LL call takes from epoch cell 0, as ddaNextLLEpoch does: +1, skipping the 0 sentinel.
uint32_t nextLLFlag(uint32_t epoch) {
  return epoch + 1 == 0 ? 2 : epoch + 1;
}

// gfx950 or gfx942 with the LL epoch cells, and no env var that moves Broadcast off its table tier.
bool bcDdaIpcExpected(const ncclComm* comm) {
  const char* bc = std::getenv("RCCL_DDA_BC");
  const std::string arch = comm->archName != nullptr ? comm->archName : "";
  return !ddaRoutingOverridden(comm) && (arch.rfind("gfx950", 0) == 0 || arch.rfind("gfx942", 0) == 0) &&
         comm->ddaLLEpochDev != nullptr && (bc == nullptr || std::string(bc) != "0") &&
         std::getenv("RCCL_DDA_LL") == nullptr && std::getenv("RCCL_DDA_LL_THRESHOLD") == nullptr;
}

// Fail on every rank: rank 0's slice survives some offset bugs, and only rank 0's summary is shown by default.
// Returns the shared verdict.
bool expectAllRanksOk(bool ok, const std::string& tag) {
  int badRanks = ok ? 0 : 1;
  MPI_Allreduce(MPI_IN_PLACE, &badRanks, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  EXPECT_EQ(0, badRanks) << tag << ": " << badRanks << " rank(s) failed";
  return badRanks == 0;
}

template <typename T>
hipError_t fillInput(void* buf, size_t count, ncclDataType_t dtype, int rank, int call) {
  return initializeBufferWithPattern<T>(buf, count, [=](size_t j) { return T(inputValue(dtype, rank, j, call)); });
}

// Exact check of recv[i] against the analytic sum of call `call` at global index base + i.
template <typename T>
bool verifyOutput(const void* buf, size_t count, ncclDataType_t dtype, int nRanks, size_t base, int call,
                  std::string* detail) {
  size_t badIdx = 0;
  T want{};
  T got{};
  const bool ok = verifyBufferData<T>(
    buf, count, [=](size_t i) { return T(expectedSum(dtype, nRanks, base + i, call)); }, 0, 0.0, &badIdx, &want, &got);
  if (!ok) {
    *detail = "recv[" + std::to_string(badIdx) + "] = " + std::to_string(static_cast<float>(got)) + ", expected " +
              std::to_string(static_cast<float>(want));
  }
  return ok;
}

}  // namespace

class DdaIpcMPI_IndexData : public MPITestBase {
protected:
  int rank_ = 0;
  int nRanks_ = 0;
  // Salts each call's data. Every rank runs the same calls, so it advances identically everywhere.
  int call_ = 0;

  void SetUp() override {
    MPITestBase::SetUp();
    if (!validateTestPrerequisites(kDdaIpcRanks, kDdaIpcRanks, false, 1, 1)) {
      GTEST_SKIP() << "DDA IPC needs exactly 8 ranks on one node";
    }
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    // ddaIpcMemHandler is set only on gfx942/gfx950 with full P2P; skip together or the others block.
    const ncclComm* comm = getActiveCommunicator();
    const std::string skip = mpiCoordinatedSkipReason(comm->ddaIpcMemHandler == nullptr || ddaRoutingOverridden(comm),
                                                      "DDA IPC not initialised, or env routes away from it");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
    ASSERT_MPI_EQ(ncclSuccess, ncclCommUserRank(getActiveCommunicator(), &rank_));
    ASSERT_MPI_EQ(ncclSuccess, ncclCommCount(getActiveCommunicator(), &nRanks_));
  }

  // Runs one DDA IPC collective, out of place and in place, and checks every element on every rank.
  void runCase(ncclFunc_t func, const IndexCase& c) {
    for (bool inPlace : {false, true}) {
      runOnce(func, c, inPlace);
      // Any failure, not just fatal: runOnce fails or skips every rank together, so all ranks stop on the same case.
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
  }

  // rank0Last: require LL and enqueue rank 0 after the other ranks, after an MPI barrier and a drained stream.
  void runOnce(ncclFunc_t func, const IndexCase& c, bool inPlace, bool rank0Last = false) {
    const bool rs = func == ncclFuncReduceScatter;
    const size_t elem = elemBytes(c.dtype);
    const size_t sendCount = rs ? c.count * static_cast<size_t>(nRanks_) : c.count;
    const size_t base = rs ? static_cast<size_t>(rank_) * c.count : 0;

    void* sendBuf = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&sendBuf, sendCount * elem));
    DeviceBufferAutoGuard sendGuard(sendBuf);
    void* recvBuf = static_cast<char*>(sendBuf) + base * elem;
    void* separateRecvBuf = nullptr;
    DeviceBufferAutoGuard recvGuard;
    if (!inPlace) {
      ASSERT_MPI_EQ(hipSuccess, hipMalloc(&separateRecvBuf, c.count * elem));
      recvGuard.set(separateRecvBuf);
      // 0xFF is NaN in both types, so an element the kernel never writes cannot match.
      ASSERT_MPI_EQ(hipSuccess, hipMemset(separateRecvBuf, 0xFF, c.count * elem));
      recvBuf = separateRecvBuf;
    }

    const bool fp32 = c.dtype == ncclFloat32;
    const int call = call_++;
    ASSERT_MPI_EQ(hipSuccess, fp32 ? fillInput<float>(sendBuf, sendCount, c.dtype, rank_, call) :
                                     fillInput<hip_bfloat16>(sendBuf, sendCount, c.dtype, rank_, call));

    const std::string tag = std::string(rs ? "ReduceScatter" : "AllReduce") + " count=" + std::to_string(c.count) +
                            (fp32 ? " fp32" : " bf16") + (inPlace ? " in-place" : " out-of-place");
    // The LL one-shot runs up to the comm's IPC LL cap and in its wide window where production eligibility (LL slot,
    // 16 B rule) holds.
    ncclComm* comm = getActiveCommunicator();
    const size_t total = sendCount * elem;
    // DenseLL runs AllReduce on the LL launcher in its own window.
    const bool dense = !rs && ncclAllReduceDdaIpcDenseLLBlocks(comm, c.count, c.dtype, ncclSum) > 0;
    const bool ll = dense ||
                    ((total <= rcclDdaLLThreshold(comm, func) || rcclDdaIpcLLWideBlocks(comm, func, total) > 0) &&
                     (rs ? ncclReduceScatterDdaFabricLLEligible : ncclAllReduceDdaFabricLLEligible)(
                       comm, sendBuf, recvBuf, c.count, c.dtype, ncclSum));
    expectAlgo(func, c.count, c.dtype, sendBuf, recvBuf, rank0Last || ll ? RCCL_DDA_FABRIC_LL : RCCL_DDA_IPC, tag);
    if (HasFailure() || IsSkipped()) {
      return;
    }

    auto enqueue = [&] {
      return rs ? ncclReduceScatter(sendBuf, recvBuf, c.count, c.dtype, ncclSum, comm, getActiveStream()) :
                  ncclAllReduce(sendBuf, recvBuf, c.count, c.dtype, ncclSum, comm, getActiveStream());
    };
    const bool waits = rank0Last && rank_ == 0;
    ncclResult_t res = waits ? ncclSuccess : enqueue();
    if (rank0Last) {
      const hipError_t drained = waits ? hipStreamSynchronize(getActiveStream()) : hipSuccess;
      MPI_Barrier(MPI_COMM_WORLD);
      res = waits && drained == hipSuccess ? enqueue() : res;
      ASSERT_MPI_EQ(hipSuccess, drained);
    }
    ASSERT_MPI_EQ(ncclSuccess, res);
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    std::string detail;
    const bool ok = fp32 ? verifyOutput<float>(recvBuf, c.count, c.dtype, nRanks_, base, call, &detail) :
                           verifyOutput<hip_bfloat16>(recvBuf, c.count, c.dtype, nRanks_, base, call, &detail);
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag << ": " << detail;
    expectAllRanksOk(ok, tag);
  }

  // Checks on every rank that rcclGetCollImplInfo picks `want`, or any native algorithm when want < 0.
  void expectAlgo(ncclFunc_t func, size_t count, ncclDataType_t dtype, const void* sendBuf, void* recvBuf, int want,
                  const std::string& tag, int capturing = 0) {
    int algo = -1;
    int protocol = -1;
    int maxChannels = -1;
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(getActiveCommunicator(), func, count, dtype, ncclSum, sendBuf,
                                                   recvBuf, capturing, &algo, &protocol, &maxChannels));
    const char* algoName = nullptr;
    rcclGetAlgoName(algo, &algoName);
    const bool ok = want >= 0 ? algo == want : algo < NCCL_NUM_ALGORITHMS;
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag << " selected " << (algoName ? algoName : "?");
    ASSERT_MPI_TRUE(ok);
  }

  void runAllReduce(const std::vector<IndexCase>& cases, bool tree) {
    // RCCL_CE_ALLREDUCE=1 lets CE take AllReduce ahead of DDA; ReduceScatter is unaffected.
    const bool ceAllReduce = rcclCeAllReduceEnabled(getActiveCommunicator());
    const std::string skip = mpiCoordinatedSkipReason(ceAllReduce, "CE AllReduce routes away from DDA IPC");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
    for (const IndexCase& c : cases) {
      const size_t bytes = c.count * elemBytes(c.dtype);
      ASSERT_EQ(tree, bytes > kFlatTreeThresholdBytes) << "count " << c.count << " misses the intended kernel";
      runCase(ncclFuncAllReduce, c);
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
  }

  // The Broadcast DDA LL cap on this comm (the arch table's, as bcDdaIpcExpected leaves the env alone).
  size_t bcDdaLLMaxBytes() {
    return rcclDdaLLThreshold(getActiveCommunicator(), ncclFuncBroadcast);
  }

  // Broadcasts count fp32 from root, out of place: the root sends inputValue(root, j), every rank checks it all.
  // Epoch cell 0 must take the next LL flag exactly when DDA LL runs. rootLast: the non-roots launch first and the
  // root only after an MPI barrier and its stream drains, so the non-roots poll before any root packet lands.
  void runBroadcast(size_t count, int root, bool rootLast = false) {
    const size_t bytes = count * sizeof(float);
    void* sendBuf = nullptr;
    void* recvBuf = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&sendBuf, bytes));
    DeviceBufferAutoGuard sendGuard(sendBuf);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&recvBuf, bytes));
    DeviceBufferAutoGuard recvGuard(recvBuf);
    ASSERT_MPI_EQ(hipSuccess, hipMemset(recvBuf, 0xFF, bytes));
    const int call = call_++;
    ASSERT_MPI_EQ(hipSuccess, fillInput<float>(sendBuf, count, ncclFloat32, root, call));

    const std::string tag = "Broadcast count=" + std::to_string(count) + " root=" + std::to_string(root);
    const bool dda = bytes <= bcDdaLLMaxBytes();
    expectAlgo(ncclFuncBroadcast, count, ncclFloat32, sendBuf, recvBuf, dda ? static_cast<int>(RCCL_DDA_FABRIC_LL) : -1,
               tag);
    if (HasFailure() || IsSkipped()) {
      return;
    }
    const ncclComm* comm = getActiveCommunicator();
    uint32_t epoch = 0;
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&epoch, comm->ddaLLEpochDev, sizeof(epoch), hipMemcpyDeviceToHost));

    auto enqueue = [&] {
      return ncclBroadcast(sendBuf, recvBuf, count, ncclFloat32, root, getActiveCommunicator(), getActiveStream());
    };
    const bool rootWaits = rootLast && rank_ == root;
    ncclResult_t res = rootWaits ? ncclSuccess : enqueue();
    if (rootLast) {
      const hipError_t drained = rootWaits ? hipStreamSynchronize(getActiveStream()) : hipSuccess;
      MPI_Barrier(MPI_COMM_WORLD);
      res = rootWaits && drained == hipSuccess ? enqueue() : res;
      ASSERT_MPI_EQ(hipSuccess, drained);
    }
    ASSERT_MPI_EQ(ncclSuccess, res);
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    uint32_t after = 0;
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&after, comm->ddaLLEpochDev, sizeof(after), hipMemcpyDeviceToHost));
    const uint32_t wantEpoch = dda ? nextLLFlag(epoch) : epoch;
    EXPECT_EQ(wantEpoch, after) << "Rank " << rank_ << ": " << tag << ": epoch cell 0";

    size_t badIdx = 0;
    float expected = 0.0f;
    float got = 0.0f;
    const bool ok = verifyBufferData<float>(
      recvBuf, count, [=](size_t index) { return inputValue(ncclFloat32, root, index, call); }, 0, 0.0, &badIdx,
      &expected, &got);
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag << ": recv[" << badIdx << "] = " << got << ", expected "
                    << expected;
    expectAllRanksOk(ok && after == wantEpoch, tag);
  }

  void skipUnlessBcDdaIpc() {
    const ncclComm* comm = getActiveCommunicator();
    const std::string skip =
      mpiCoordinatedSkipReason(!bcDdaIpcExpected(comm), "DDA Broadcast LL over IPC needs gfx950/gfx942, no reroute");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
  }

  // Launches every case back to back at `cap` with no sync in between, then checks each.
  void runTreeStaging(size_t cap, const std::vector<IndexCase>& cases, bool inPlace) {
    ncclComm* comm = getActiveCommunicator();
    ScopedTreeKernelCopyCap capGuard(comm, cap);
    constexpr size_t kAlign = 256;

    std::vector<size_t> offsets;
    size_t arenaBytes = 0;
    for (const IndexCase& c : cases) {
      offsets.push_back(arenaBytes);
      arenaBytes += (c.count * elemBytes(c.dtype) + kAlign - 1) / kAlign * kAlign;
    }
    void* sendArena = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&sendArena, arenaBytes));
    DeviceBufferAutoGuard sendGuard(sendArena);
    void* recvArena = sendArena;
    DeviceBufferAutoGuard recvGuard;
    if (!inPlace) {
      ASSERT_MPI_EQ(hipSuccess, hipMalloc(&recvArena, arenaBytes));
      recvGuard.set(recvArena);
      // 0xFF is NaN in both types, so an element the kernel never writes cannot match.
      ASSERT_MPI_EQ(hipSuccess, hipMemset(recvArena, 0xFF, arenaBytes));
    }

    std::vector<int> calls;
    for (size_t i = 0; i < cases.size(); ++i) {
      const IndexCase& c = cases[i];
      const size_t bytes = c.count * elemBytes(c.dtype);
      ASSERT_MPI_TRUE(bytes > kFlatTreeThresholdBytes);
      char* send = static_cast<char*>(sendArena) + offsets[i];
      char* recv = static_cast<char*>(recvArena) + offsets[i];
      const bool fp32 = c.dtype == ncclFloat32;
      calls.push_back(call_++);
      ASSERT_MPI_EQ(hipSuccess, fp32 ? fillInput<float>(send, c.count, c.dtype, rank_, calls[i]) :
                                       fillInput<hip_bfloat16>(send, c.count, c.dtype, rank_, calls[i]));
      int algo = -1;
      int protocol = -1;
      int maxChannels = -1;
      ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllReduce, c.count, c.dtype, ncclSum, send, recv, 0,
                                                     &algo, &protocol, &maxChannels));
      ASSERT_MPI_EQ(static_cast<int>(RCCL_DDA_IPC), algo);
    }
    // The fills above are synchronous; every launch below is queued without a sync in between.
    for (size_t i = 0; i < cases.size(); ++i) {
      const IndexCase& c = cases[i];
      void* send = static_cast<char*>(sendArena) + offsets[i];
      void* recv = static_cast<char*>(recvArena) + offsets[i];
      ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(send, recv, c.count, c.dtype, ncclSum, comm, getActiveStream()));
    }
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    bool ok = true;
    std::string detail;
    for (size_t i = 0; i < cases.size() && ok; ++i) {
      const IndexCase& c = cases[i];
      const void* recv = static_cast<char*>(recvArena) + offsets[i];
      ok = c.dtype == ncclFloat32 ? verifyOutput<float>(recv, c.count, c.dtype, nRanks_, 0, calls[i], &detail) :
                                    verifyOutput<hip_bfloat16>(recv, c.count, c.dtype, nRanks_, 0, calls[i], &detail);
      if (!ok) {
        detail = "count=" + std::to_string(c.count) + (c.dtype == ncclFloat32 ? " fp32 " : " bf16 ") + detail;
      }
    }
    const std::string tag = "AllReduce cap=" + std::to_string(cap) + (inPlace ? " in-place" : " out-of-place");
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag << ": " << detail;
    int badRanks = ok ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &badRanks, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(0, badRanks) << tag << ": " << badRanks << " rank(s) received wrong values";
  }

  void runReduceScatter(const std::vector<IndexCase>& cases) {
    for (const IndexCase& c : cases) {
      runCase(ncclFuncReduceScatter, c);
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
  }
};

// ncclDdaIpcCommInit allocates the LL epoch cells DDA Broadcast LL runs on.
TEST_F(DdaIpcMPI_IndexData, InitSetsLLEpochCells) {
  const ncclComm* comm = getActiveCommunicator();
  ASSERT_MPI_TRUE(comm->ddaLLEpochDev != nullptr);
  ASSERT_MPI_TRUE(comm->ddaLLEpochLen > 0);
}

// One-shot flat kernel: every rank reduces the whole buffer, so a wrong source offset hides behind constant data.
TEST_F(DdaIpcMPI_IndexData, AllReduceFlat) {
  runAllReduce(
    {{ncclFloat32, 4}, {ncclFloat32, 1024}, {ncclFloat32, 1028}, {ncclFloat32, 49152}, {ncclFloat32, 65536},
     {ncclBfloat16, 4096}},
    /*tree=*/false);
}

// Two-shot tree kernel: each rank reduces one count/8 slice, then gathers the peers' slices. Largest case stays below
// gfx942's 8 MiB DDA IPC AllReduce cap.
// Each dtype sits just over the flat/tree threshold and at least 8x over it, so a threshold retune keeps tree coverage.
TEST_F(DdaIpcMPI_IndexData, AllReduceTree) {
  runAllReduce({{ncclFloat32, 65568}, {ncclFloat32, 1u << 20}, {ncclFloat32, 3u << 19}, {ncclBfloat16, 131136},
                {ncclBfloat16, 1u << 20}},
               /*tree=*/true);
}

// Each rank reduces slice rank * recvcount of every peer: one block, then several blocks per shard. bf16 2560 (40 KiB)
// keeps IPC Simple between the LL cap and the wide window, which 8192 (128 KiB) is in; 131072 (2 MiB) is above it.
TEST_F(DdaIpcMPI_IndexData, ReduceScatter) {
  runReduceScatter({{ncclFloat32, 1024}, {ncclFloat32, 1028}, {ncclFloat32, 65536}, {ncclBfloat16, 2560},
                    {ncclBfloat16, 8192}, {ncclBfloat16, 131072}});
}

// DDA Broadcast LL one-shot: a root column per peer with 1, 2, 4 and 8 chunk rows (16 B to 16 KiB), uneven chunks, the
// table's cap; two roots. Just above the cap the ring runs.
TEST_F(DdaIpcMPI_IndexData, BroadcastLL) {
  skipUnlessBcDdaIpc();
  if (IsSkipped()) {
    return;
  }
  const size_t capCount = bcDdaLLMaxBytes() / sizeof(float);
  for (size_t count : {size_t{4}, size_t{1024}, size_t{2048}, size_t{4096}, size_t{4100}, capCount, capCount + 4}) {
    for (int root : {0, 5}) {
      runBroadcast(count, root);
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
  }
}

// Simple DDA calls stage words equal to the next LL flag in the scratch; LL tiers bank in the region past it, so must
// not take them for packets.
TEST_F(DdaIpcMPI_IndexData, LLIgnoresStaleSimpleScratch) {
  skipUnlessBcDdaIpc();
  if (IsSkipped()) {
    return;
  }
  // RCCL_CE_ALLREDUCE=1 lets CE take the staging AllReduce ahead of DDA.
  // An AllReduce LL cap at its size (RCCL_DDA_IPC_LL_THRESHOLD) runs it as LL.
  const bool llStaging =
    rcclDdaLLThreshold(getActiveCommunicator(), ncclFuncAllReduce) >= kFlatTreeThresholdBytes * 3 / 4;
  const std::string ceSkip = mpiCoordinatedSkipReason(rcclCeAllReduceEnabled(getActiveCommunicator()) || llStaging,
                                                      "CE AllReduce or the LL cap takes the staging call off DDA IPC");
  if (!ceSkip.empty()) {
    GTEST_SKIP() << ceSkip;
  }
  // The flat AllReduce stages its whole send buffer at the scratch base. Sized off the flat/tree cutoff so a retune
  // of it keeps the flat kernel; it must cover bank 0 of the Broadcast: one 16 B token line per rank, then one 16 B
  // line per 8 B of data.
  constexpr size_t kArCount = kFlatTreeThresholdBytes * 3 / 4 / sizeof(float);
  constexpr size_t kBcCount = 16384;
  constexpr size_t kBank0Bytes = (kDdaIpcRanks + kBcCount * sizeof(float) / 8) * 16;
  static_assert(kArCount * sizeof(float) < kFlatTreeThresholdBytes, "staging AllReduce must run the flat kernel");
  static_assert(kBank0Bytes <= kArCount * sizeof(float), "staged words must cover the Broadcast's bank 0");
  constexpr int kRounds = 6;
  void* arSend = nullptr;
  void* arRecv = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&arSend, kArCount * sizeof(float)));
  DeviceBufferAutoGuard sendGuard(arSend);
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&arRecv, kArCount * sizeof(float)));
  DeviceBufferAutoGuard recvGuard(arRecv);
  const ncclComm* comm = getActiveCommunicator();
  for (int round = 0; round < kRounds; ++round) {
    // The flag is the same on every rank; runBroadcast checks the kernel took it. An even flag selects bank 0.
    uint32_t epoch = 0;
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(&epoch, comm->ddaLLEpochDev, sizeof(epoch), hipMemcpyDeviceToHost));
    // Every rank must take the same branch below, or the ranks issue different collectives and hang.
    uint32_t lo = epoch;
    uint32_t hi = epoch;
    MPI_Allreduce(MPI_IN_PLACE, &lo, 1, MPI_UINT32_T, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &hi, 1, MPI_UINT32_T, MPI_MAX, MPI_COMM_WORLD);
    ASSERT_MPI_EQ(lo, hi);
    uint32_t flag = nextLLFlag(epoch);
    if ((flag & 1) != 0) {
      runBroadcast(4, 0);
      if (HasFailure() || IsSkipped()) {
        return;
      }
      flag = nextLLFlag(flag);
    }
    const std::vector<uint32_t> stale(kArCount, flag);
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(arSend, stale.data(), stale.size() * sizeof(stale[0]), hipMemcpyHostToDevice));
    const std::string tag = "AllReduce staging round " + std::to_string(round);
    expectAlgo(ncclFuncAllReduce, kArCount, ncclFloat32, arSend, arRecv, static_cast<int>(RCCL_DDA_IPC), tag);
    if (HasFailure() || IsSkipped()) {
      return;
    }
    ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(arSend, arRecv, kArCount, ncclFloat32, ncclSum, getActiveCommunicator(),
                                             getActiveStream()));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
    // The poison must sit where a bank at the scratch base would be, or this test checks nothing.
    std::vector<uint32_t> staged(kBank0Bytes / sizeof(uint32_t));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(staged.data(), comm->ddaScratch, kBank0Bytes, hipMemcpyDeviceToHost));
    const size_t firstOff = std::find_if(staged.begin(), staged.end(), [=](uint32_t w) { return w != flag; }) -
                            staged.begin();
    const bool poisoned = firstOff == staged.size();
    EXPECT_TRUE(poisoned) << "Rank " << rank_ << ": " << tag << ": scratch word " << firstOff << " is not the flag";
    expectAllRanksOk(poisoned, tag + " poison");
    if (HasFailure()) {
      return;
    }
    // Rounds 0-3 broadcast from roots 0-3, root last, so a shared bank is polled stale; then AR and RS LL one-shots,
    // rank 0 last, as slot 0 holds its packets.
    if (round == 4) {
      runOnce(ncclFuncAllReduce, {ncclFloat32, 1024}, /*inPlace=*/false, /*rank0Last=*/true);
    } else if (round == 5) {
      runOnce(ncclFuncReduceScatter, {ncclFloat32, 1024}, /*inPlace=*/false, /*rank0Last=*/true);
    } else {
      runBroadcast(kBcCount, round % nRanks_, /*rootLast=*/true);
    }
    if (HasFailure() || IsSkipped()) {
      return;
    }
  }
}

// Cap 0 and 2 MiB, out of place then in place, sizes around the flat/tree split and the cap; rounds rotate the order.
TEST_F(DdaIpcMPI_IndexData, AllReduceTreeStaging) {
  const ncclComm* comm = getActiveCommunicator();
  // The env cap wins over the table cap ScopedTreeKernelCopyCap sets, so both rounds would take the same path.
  const bool capNotSteerable =
    comm->archThresholds == nullptr || std::getenv("RCCL_DDA_AR_TREE_KERNEL_COPY_MAX_BYTES") != nullptr;
  const std::string skip = mpiCoordinatedSkipReason(rcclCeAllReduceEnabled(comm) || capNotSteerable,
                                                    "CE AllReduce or the env routes away from the staging cap");
  if (!skip.empty()) {
    GTEST_SKIP() << skip;
  }
  constexpr int kRounds = 5;
  const size_t capFloats = kArStagingCapBytes / elemBytes(ncclFloat32);
  const size_t capBf16 = kArStagingCapBytes / elemBytes(ncclBfloat16);
  std::vector<IndexCase> cases = {
    {ncclFloat32, 65568},   {ncclFloat32, capFloats + 32}, {ncclFloat32, capFloats},   {ncclFloat32, 3u << 19},
    {ncclBfloat16, 131136}, {ncclBfloat16, capBf16 + 64},  {ncclBfloat16, capBf16},
  };
  for (int round = 0; round < kRounds; ++round) {
    for (size_t cap : {size_t{0}, kArStagingCapBytes}) {
      for (bool inPlace : {false, true}) {
        runTreeStaging(cap, cases, inPlace);
        if (HasFailure() || IsSkipped()) {
          return;
        }
      }
    }
    std::rotate(cases.begin(), cases.begin() + 1, cases.end());
  }
}

// One DDA IPC LL call with its own buffers. count is the API count: AllReduce and Broadcast elements, ReduceScatter
// recvcount, AllGather sendcount, AlltoAll per-peer count.
struct LLOp {
  LLOp(ncclFunc_t f, ncclDataType_t d, size_t n, bool ip = false, int r = 0, size_t off = 0)
    : func(f), dtype(d), count(n), inPlace(ip), root(r), offsetBytes(off) {}
  ncclFunc_t func;
  ncclDataType_t dtype;
  size_t count;
  bool inPlace;
  int root;               // Broadcast only
  size_t offsetBytes;     // of every user buffer from its 256 B-aligned allocation
  bool requireRegularLL = false;
  // Filled by prepare().
  void* sendBuf = nullptr;
  void* recvBuf = nullptr;
  DeviceBufferAutoGuard sendGuard;
  DeviceBufferAutoGuard recvGuard;
  int generation = 0;
};

class DdaIpcMPI_LL : public DdaIpcMPI_IndexData {
protected:
  int generation_ = 0;

  // DdaIpcMPI_IndexData's skips (no DDA IPC), then the env's; past both every op asserts the LL one-shot.
  void SetUp() override {
    DdaIpcMPI_IndexData::SetUp();
    if (IsSkipped() || HasFatalFailure()) {
      return;
    }
    ncclComm* comm = getActiveCommunicator();
    const bool on = !rcclCeAllReduceEnabled(comm) && rcclDdaLLThreshold(comm, ncclFuncAllReduce) >= (256u << 10) &&
                    rcclDdaLLThreshold(comm, ncclFuncReduceScatter) >= (2u << 20);
    const std::string skip = mpiCoordinatedSkipReason(
      !on, "CE AllReduce on, or DDA IPC LL caps below the cases (set RCCL_DDA_IPC_LL_THRESHOLD=2097152)");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
  }

  size_t sendCount(const LLOp& op) const {
    const bool perPeer = op.func == ncclFuncReduceScatter || op.func == ncclFuncAlltoAll;
    return perPeer ? op.count * static_cast<size_t>(nRanks_) : op.count;
  }

  size_t recvCount(const LLOp& op) const {
    const bool perPeer = op.func == ncclFuncAllGather || op.func == ncclFuncAlltoAll;
    return perPeer ? op.count * static_cast<size_t>(nRanks_) : op.count;
  }

  // Element offset of this rank's shard: in place, ReduceScatter recvbuff = sendbuff + rank * recvcount and AllGather
  // sendbuff = recvbuff + rank * sendcount.
  size_t inPlaceShardOffset(const LLOp& op) const {
    const bool shard = op.func == ncclFuncReduceScatter || op.func == ncclFuncAllGather;
    return shard ? static_cast<size_t>(rank_) * op.count : 0;
  }

  // All ranks go on only when none failed; a coordinated ASSERT_MPI skips the passing ranks, which must not run on.
  bool allRanksGoOn(const LLOp& op) {
    return expectAllRanksOk(!HasFailure() && !IsSkipped(), tag(op));
  }

  // Value recv element i must hold on this rank: the root's input, or the sum at this rank's shard.
  float wantValue(const LLOp& op, size_t i) const {
    if (op.func == ncclFuncBroadcast) {
      return inputValue(op.dtype, op.root, i, op.generation);
    }
    if (op.func == ncclFuncAllGather) {
      return inputValue(op.dtype, static_cast<int>(i / op.count), i % op.count, op.generation);
    }
    // AlltoAll: chunk p is what rank p sent this rank, from its send chunk rank_.
    if (op.func == ncclFuncAlltoAll) {
      return inputValue(op.dtype, static_cast<int>(i / op.count), static_cast<size_t>(rank_) * op.count + i % op.count,
                        op.generation);
    }
    return expectedSum(op.dtype, nRanks_, inPlaceShardOffset(op) + i, op.generation);
  }

  // Allocates and fills op's buffers; in place they share one allocation, a Broadcast non-root sends its recv buffer.
  void prepare(LLOp& op) {
    op.generation = ++generation_;
    const size_t elem = elemBytes(op.dtype);
    const size_t recvBytes = recvCount(op) * elem;
    const size_t sendBytes = sendCount(op) * elem;
    const size_t bufBytes = op.inPlace ? std::max(recvBytes, sendBytes) : recvBytes;
    void* alloc = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&alloc, bufBytes + 256));
    op.recvGuard.set(alloc);
    char* base = static_cast<char*>(alloc) + op.offsetBytes;
    op.recvBuf = base;
    // 0xFF is NaN in both types, so an element the kernel never writes cannot match.
    ASSERT_MPI_EQ(hipSuccess, hipMemset(alloc, 0xFF, bufBytes + 256));
    if (op.inPlace && op.func == ncclFuncAllGather) {
      op.sendBuf = base + inPlaceShardOffset(op) * elem;
    } else if (op.inPlace) {
      op.sendBuf = base;
      op.recvBuf = base + inPlaceShardOffset(op) * elem;
    } else {
      ASSERT_MPI_EQ(hipSuccess, hipMalloc(&alloc, sendBytes + 256));
      op.sendGuard.set(alloc);
      op.sendBuf = static_cast<char*>(alloc) + op.offsetBytes;
    }
    fillSend(op);
  }

  void fillSend(const LLOp& op) {
    const bool rootOrNotBc = op.func != ncclFuncBroadcast || op.root == rank_ || !op.inPlace;
    hipError_t filled = hipSuccess;
    if (rootOrNotBc) {
      const int sourceRank = op.func == ncclFuncBroadcast ? op.root : rank_;
      filled = op.dtype == ncclFloat32 ?
                 fillInput<float>(op.sendBuf, sendCount(op), op.dtype, sourceRank, op.generation) :
               op.dtype == ncclFloat16 ?
                 fillInput<__half>(op.sendBuf, sendCount(op), op.dtype, sourceRank, op.generation) :
                 fillInput<hip_bfloat16>(op.sendBuf, sendCount(op), op.dtype, sourceRank, op.generation);
    }
    ASSERT_MPI_EQ(hipSuccess, filled);
  }

  std::string tag(const LLOp& op) const {
    const char* name = op.func == ncclFuncAllReduce     ? "AllReduce" :
                       op.func == ncclFuncReduceScatter ? "ReduceScatter" :
                       op.func == ncclFuncAllGather     ? "AllGather" :
                       op.func == ncclFuncAlltoAll      ? "AlltoAll" :
                                                          "Broadcast";
    const char* type = op.dtype == ncclFloat32 ? " fp32" : op.dtype == ncclFloat16 ? " fp16" : " bf16";
    return std::string(name) + " count=" + std::to_string(op.count) + type +
           (op.inPlace ? " in-place" : " out-of-place") + " offset=" + std::to_string(op.offsetBytes) +
           " generation=" + std::to_string(op.generation) +
           (op.func == ncclFuncBroadcast ? " root=" + std::to_string(op.root) : "");
  }

  ncclResult_t launch(const LLOp& op) {
    ncclComm_t comm = getActiveCommunicator();
    hipStream_t stream = getActiveStream();
    switch (op.func) {
    case ncclFuncAllReduce:
      return ncclAllReduce(op.sendBuf, op.recvBuf, op.count, op.dtype, ncclSum, comm, stream);
    case ncclFuncReduceScatter:
      return ncclReduceScatter(op.sendBuf, op.recvBuf, op.count, op.dtype, ncclSum, comm, stream);
    case ncclFuncAllGather:
      return ncclAllGather(op.sendBuf, op.recvBuf, op.count, op.dtype, comm, stream);
    case ncclFuncAlltoAll:
      return ncclAlltoAll(op.sendBuf, op.recvBuf, op.count, op.dtype, comm, stream);
    default:
      return ncclBroadcast(op.sendBuf, op.recvBuf, op.count, op.dtype, op.root, comm, stream);
    }
  }

  // Checks every recv element on every rank; fails on all ranks together.
  void verify(const LLOp& op) {
    size_t badIdx = 0;
    std::string detail;
    bool ok = false;
    const auto want = [&](size_t i) { return wantValue(op, i); };
    if (op.dtype == ncclFloat32) {
      float w = 0, g = 0;
      ok = verifyBufferData<float>(op.recvBuf, recvCount(op), [&](size_t i) { return float(want(i)); }, 0, 0.0,
                                   &badIdx, &w, &g);
      detail = std::to_string(g) + ", expected " + std::to_string(w);
    } else if (op.dtype == ncclFloat16) {
      __half w{}, g{};
      ok = verifyBufferData<__half>(op.recvBuf, recvCount(op), [&](size_t i) { return __half(want(i)); }, 0, 0.0,
                                    &badIdx, &w, &g);
      detail = std::to_string(static_cast<float>(g)) + ", expected " + std::to_string(static_cast<float>(w));
    } else {
      hip_bfloat16 w{}, g{};
      ok = verifyBufferData<hip_bfloat16>(op.recvBuf, recvCount(op), [&](size_t i) { return hip_bfloat16(want(i)); },
                                          0, 0.0, &badIdx, &w, &g);
      detail = std::to_string(static_cast<float>(g)) + ", expected " + std::to_string(static_cast<float>(w));
    }
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag(op) << ": recv[" << badIdx << "] = " << detail;
    expectAllRanksOk(ok, tag(op) + " received wrong values");
  }

  // The tier every op of this suite must take on every rank, eager or (capturing) in a graph: the LL one-shot.
  virtual void expectOpTier(const LLOp& op, int capturing) {
    expectAlgo(op.func, op.count, op.dtype, op.sendBuf, op.recvBuf, static_cast<int>(RCCL_DDA_FABRIC_LL), tag(op),
               capturing);
  }

  // Prepares each op and checks its tier (expectOpTier). Same on every rank.
  bool prepareAll(std::vector<LLOp>& ops, int capturing = 0) {
    for (LLOp& op : ops) {
      prepare(op);
      if (!allRanksGoOn(op)) {
        return false;
      }
      expectOpTier(op, capturing);
      if (!allRanksGoOn(op)) {
        return false;
      }
    }
    return true;
  }

  // prepareAll, then launches all back to back with no sync and checks them. Same on every rank.
  bool runLL(std::vector<LLOp>& ops) {
    if (!prepareAll(ops)) {
      return false;
    }
    launchAll(ops);
    return ops.empty() || allRanksGoOn(ops.back());
  }

  // Launches ops back to back with no sync, then checks each; stops on every rank at the first failure.
  void launchAll(const std::vector<LLOp>& ops) {
    for (const LLOp& op : ops) {
      ASSERT_MPI_EQ(ncclSuccess, launch(op));
    }
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
    for (const LLOp& op : ops) {
      verify(op);
      if (!allRanksGoOn(op)) {
        return;
      }
    }
  }

  // Each op alone, out of place and in place, offsetBytes into its allocations. Returns true on every rank or on none.
  bool runEach(ncclFunc_t func, ncclDataType_t dtype, std::initializer_list<size_t> counts, size_t offsetBytes = 0) {
    for (size_t count : counts) {
      for (bool inPlace : {false, true}) {
        std::vector<LLOp> ops;
        ops.emplace_back(func, dtype, count, inPlace, 0, offsetBytes);
        if (!runLL(ops)) {
          return false;
        }
      }
    }
    return true;
  }

  // A small LL AllReduce, run and checked, to move the epoch on by one. Returns true on every rank or on none.
  bool stepEpoch() {
    std::vector<LLOp> ops;
    ops.emplace_back(ncclFuncAllReduce, ncclFloat32, 4);
    ops.back().requireRegularLL = true;
    return runLL(ops);
  }

  // Captures the prepared ops into a graph and replays it `replays` times, checking every output and refreshing
  // every input before each replay; on even replays `step` runs eager calls in between. Stops on every rank at the
  // first failure.
  void replayGraph(std::vector<LLOp>& ops, int replays, const std::function<bool()>& step) {
    hipGraph_t graph = nullptr;
    hipGraphExec_t graphExec = nullptr;
    auto graphGuard = makeScopeGuard([&]() {
      if (graph != nullptr) {
        EXPECT_EQ(hipSuccess, hipGraphDestroy(graph));
      }
    });
    auto graphExecGuard = makeScopeGuard([&]() {
      if (graphExec != nullptr) {
        EXPECT_EQ(hipSuccess, hipGraphExecDestroy(graphExec));
      }
    });
    const hipError_t beginCapture = hipStreamBeginCapture(getActiveStream(), hipStreamCaptureModeThreadLocal);
    bool capturing = beginCapture == hipSuccess;
    auto captureGuard = makeScopeGuard([&]() {
      if (capturing) {
        (void)hipStreamEndCapture(getActiveStream(), &graph);
      }
    });
    ASSERT_MPI_EQ(hipSuccess, beginCapture);
    ncclResult_t launchStatus = ncclSuccess;
    for (const LLOp& op : ops) {
      const ncclResult_t status = launch(op);
      if (launchStatus == ncclSuccess) {
        launchStatus = status;
      }
    }
    const hipError_t endCapture = hipStreamEndCapture(getActiveStream(), &graph);
    capturing = false;
    ASSERT_MPI_EQ(ncclSuccess, launchStatus);
    ASSERT_MPI_EQ(hipSuccess, endCapture);
    ASSERT_MPI_EQ(hipSuccess, hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < replays; ++replay) {
      for (LLOp& op : ops) {
        op.generation = ++generation_;
        ASSERT_MPI_EQ(hipSuccess, hipMemset(op.recvBuf, 0xFF, recvCount(op) * elemBytes(op.dtype)));
        fillSend(op);
        if (!allRanksGoOn(op)) {
          return;
        }
      }
      ASSERT_MPI_EQ(hipSuccess, hipGraphLaunch(graphExec, getActiveStream()));
      ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
      for (LLOp& op : ops) {
        verify(op);
      }
      if (!allRanksGoOn(ops.back())) {
        break;
      }
      if (replay % 2 == 0 && !step()) {
        break;
      }
    }
  }
};

// One-shot grids of 1, 2, 4, 8 and 24 blocks (2 KiB to 256 KiB, the LL slot), both banks through the case order.
TEST_F(DdaIpcMPI_LL, AllReduce) {
  if (!runEach(ncclFuncAllReduce, ncclFloat32, {4, 512, 4096, 8192, 16384, 65536})) {
    return;
  }
  runEach(ncclFuncAllReduce, ncclBfloat16, {8, 1032, 131072});
}

// Shards of 16 B to 256 KiB (the LL slot): one block, then 2, 4 and 24.
TEST_F(DdaIpcMPI_LL, ReduceScatter) {
  if (!runEach(ncclFuncReduceScatter, ncclFloat32, {4, 2048, 4096, 8192, 65536})) {
    return;
  }
  runEach(ncclFuncReduceScatter, ncclBfloat16, {8, 16384});
}

// Back-to-back LL calls with no sync, alternating collectives, sizes, places, roots and 2-byte aligned bf16 buffers.
TEST_F(DdaIpcMPI_LL, InterleavedCalls) {
  const bool bc = bcDdaIpcExpected(getActiveCommunicator());
  std::vector<LLOp> ops;
  for (int round = 0; round < 3; ++round) {
    ops.emplace_back(ncclFuncAllReduce, ncclFloat32, 4096 << round, round == 1);
    ops.emplace_back(ncclFuncReduceScatter, ncclFloat32, 1024 >> round, round != 1);
    if (bc) {
      ops.emplace_back(ncclFuncBroadcast, ncclFloat32, 2048 << round, false, (3 * round + 1) % nRanks_);
    }
    ops.emplace_back(ncclFuncAllReduce, ncclBfloat16, 8, round == 2, 0, /*offsetBytes=*/2);
    ops.emplace_back(ncclFuncReduceScatter, ncclBfloat16, 16384 >> (2 * round), false, 0, /*offsetBytes=*/2);
    ops.emplace_back(ncclFuncAllReduce, ncclFloat32, 65536 >> round, false);
  }
  runLL(ops);
}

// Captured LL calls take their flags from the epoch cells at replay, with eager LL calls flipping the bank between.
TEST_F(DdaIpcMPI_LL, GraphReplays) {
  std::vector<LLOp> ops;
  ops.emplace_back(ncclFuncAllReduce, ncclFloat32, 4096);
  ops.emplace_back(ncclFuncReduceScatter, ncclFloat32, 1024, true);
  ops.emplace_back(ncclFuncAllReduce, ncclFloat32, 8, true);
  if (!prepareAll(ops, /*capturing=*/1)) {
    return;
  }
  replayGraph(ops, /*replays=*/5, [this] { return stepEpoch(); });
}

constexpr int kTierLL = static_cast<int>(RCCL_DDA_FABRIC_LL);
constexpr int kTierIpc = static_cast<int>(RCCL_DDA_IPC);

// A table wide window: an IPC LL one-shot on `blocks` blocks from minBytes to maxBytes total.
struct WideWindow {
  ncclFunc_t func;
  size_t minBytes;
  size_t maxBytes;
  uint32_t blocks;
  bool gfx942Only;
};

// The gfx950 and gfx942 table windows: AllGather 8 KiB to 16 KiB per rank, ReduceScatter 8 KiB to 64 KiB shards.
constexpr WideWindow kAgWindow{ncclFuncAllGather, 64u << 10, 128u << 10, 16, false};
constexpr WideWindow kRsWindow{ncclFuncReduceScatter, 64u << 10, 512u << 10, 16, false};
// gfx942 only: AlltoAll 512 B to 1 KiB chunks.
constexpr WideWindow kA2aWindow{ncclFuncAlltoAll, 4u << 10, 8u << 10, 8, true};

// fp32 API count of a call moving totalBytes over kDdaIpcRanks ranks.
constexpr size_t fp32Count(size_t totalBytes) {
  return totalBytes / kDdaIpcRanks / sizeof(float);
}

// IPC LL one-shots on their wide grids at the default env: DdaIpcMPI_LL's ops without its env gate.
class DdaIpcMPI_WideLL : public DdaIpcMPI_LL {
protected:
  void SetUp() override {
    DdaIpcMPI_IndexData::SetUp();
  }

  // Skips every rank together off the window's arch or when a DDA LL env var moves it; otherwise the window must hold
  // its table blocks at both edges and none one line outside.
  void requireWindow(const WideWindow& w) {
    const ncclComm* comm = getActiveCommunicator();
    const std::string arch = comm->archName != nullptr ? comm->archName : "";
    const bool archOk = arch.rfind("gfx942", 0) == 0 || (!w.gfx942Only && arch.rfind("gfx950", 0) == 0);
    const bool envMoves = std::getenv("RCCL_DDA_LL") != nullptr || std::getenv("RCCL_DDA_LL_THRESHOLD") != nullptr ||
                          (std::getenv("RCCL_DDA_IPC_LL_THRESHOLD") != nullptr &&
                           std::strtoull(std::getenv("RCCL_DDA_IPC_LL_THRESHOLD"), nullptr, 10) < w.maxBytes);
    const std::string skip = mpiCoordinatedSkipReason(!archOk || envMoves, "no IPC LL wide window on this arch or env");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
    const auto blocks = [comm, &w](size_t total) { return rcclDdaIpcLLWideBlocks(comm, w.func, total); };
    const bool ok = blocks(w.minBytes) == w.blocks && blocks(w.maxBytes) == w.blocks &&
                    blocks(w.minBytes - 16) == 0 && blocks(w.maxBytes + 16) == 0;
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": window of func " << w.func << " is not the table's";
    expectAllRanksOk(ok, "wide window");
  }

  // The tier rcclGetCollImplInfo reports for an fp32 call of count on fresh buffers, on every rank: want, or anything
  // but the LL one-shot when want < 0.
  void expectTier(ncclFunc_t func, size_t count, int want) {
    LLOp op(func, ncclFloat32, count);
    prepare(op);
    if (!allRanksGoOn(op)) {
      return;
    }
    int algo = -1;
    int protocol = -1;
    int maxChannels = -1;
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(getActiveCommunicator(), func, count, ncclFloat32, ncclSum,
                                                   op.sendBuf, op.recvBuf, 0, &algo, &protocol, &maxChannels));
    const bool ok = want >= 0 ? algo == want : algo != kTierLL;
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag(op) << " selected algo " << algo;
    expectAllRanksOk(ok, tag(op));
  }

  // The LL one-shot at both window edges, `outside` one fp32 line below and above it, and no LL on a count whose
  // per-rank bytes are not a whole number of 16 B lines. Stops on every rank at the first failure.
  void expectWindowEdges(const WideWindow& w, int belowTier, int aboveTier) {
    const size_t lo = fp32Count(w.minBytes);
    const size_t hi = fp32Count(w.maxBytes);
    const std::pair<size_t, int> cases[] = {
      {lo - 4, belowTier}, {lo, kTierLL}, {lo + 1, -1}, {hi, kTierLL}, {hi + 4, aboveTier}};
    for (const auto& [count, want] : cases) {
      expectTier(w.func, count, want);
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
  }
};

// IPC Simple just below the window and just above it, the LL one-shot at both edges.
TEST_F(DdaIpcMPI_WideLL, AllGatherTierFollowsTheWindow) {
  requireWindow(kAgWindow);
  if (HasFailure() || IsSkipped()) {
    return;
  }
  expectWindowEdges(kAgWindow, kTierIpc, kTierIpc);
}

// Each window edge and the middle, in and out of place, fp32 and bf16 (2 rows per peer at 16 blocks).
TEST_F(DdaIpcMPI_WideLL, AllGather) {
  requireWindow(kAgWindow);
  if (HasFailure() || IsSkipped()) {
    return;
  }
  const size_t lo = fp32Count(kAgWindow.minBytes);
  if (!runEach(ncclFuncAllGather, ncclFloat32, {lo, lo * 3 / 2, 2 * lo})) {
    return;
  }
  runEach(ncclFuncAllGather, ncclBfloat16, {2 * lo, 4 * lo});
}

// ReduceScatter: LL at both window edges, IPC Simple just past it; below it the IPC-grid LL cap decides, and a shard
// that is not a whole number of 16 B lines takes no LL.
TEST_F(DdaIpcMPI_WideLL, ReduceScatterTierFollowsTheWindow) {
  requireWindow(kRsWindow);
  if (HasFailure() || IsSkipped()) {
    return;
  }
  const size_t ipcLLCap = rcclDdaLLThreshold(getActiveCommunicator(), ncclFuncReduceScatter);
  const auto outside = [ipcLLCap](size_t totalBytes) { return totalBytes <= ipcLLCap ? kTierLL : kTierIpc; };
  expectWindowEdges(kRsWindow, outside(kRsWindow.minBytes - 128), outside(kRsWindow.maxBytes + 128));
  if (HasFailure() || IsSkipped()) {
    return;
  }
  // Between the IPC LL cap (32 KiB) and the window: IPC Simple at the default env.
  expectTier(ncclFuncReduceScatter, fp32Count(48u << 10), outside(48u << 10));
}

// ReduceScatter shards of 8 KiB to 64 KiB (2 to 16 blocks), in and out of place, fp32 and bf16.
TEST_F(DdaIpcMPI_WideLL, ReduceScatter) {
  requireWindow(kRsWindow);
  if (HasFailure() || IsSkipped()) {
    return;
  }
  const size_t lo = fp32Count(kRsWindow.minBytes);
  if (!runEach(ncclFuncReduceScatter, ncclFloat32, {lo, 2 * lo, 4 * lo, 8 * lo})) {
    return;
  }
  runEach(ncclFuncReduceScatter, ncclBfloat16, {2 * lo, 16 * lo});
}

// AlltoAll (gfx942): LL at both window edges and IPC Simple just outside; a ragged chunk takes no LL.
TEST_F(DdaIpcMPI_WideLL, AlltoAllTierFollowsTheWindow) {
  requireWindow(kA2aWindow);
  if (HasFailure() || IsSkipped()) {
    return;
  }
  expectWindowEdges(kA2aWindow, kTierIpc, kTierIpc);
}

// AlltoAll chunks of 512 B to 1 KiB, in and out of place, fp32 and bf16 on 2-byte aligned buffers.
TEST_F(DdaIpcMPI_WideLL, AlltoAll) {
  requireWindow(kA2aWindow);
  if (HasFailure() || IsSkipped()) {
    return;
  }
  const size_t lo = fp32Count(kA2aWindow.minBytes);
  if (!runEach(ncclFuncAlltoAll, ncclFloat32, {lo, lo * 3 / 2, 2 * lo})) {
    return;
  }
  for (bool inPlace : {false, true}) {
    std::vector<LLOp> ops;
    ops.emplace_back(ncclFuncAlltoAll, ncclBfloat16, 2 * lo, inPlace, 0, /*offsetBytes=*/2);
    ops.emplace_back(ncclFuncAlltoAll, ncclBfloat16, 4 * lo, inPlace);
    if (!runLL(ops)) {
      return;
    }
  }
}

// Back-to-back LL calls with no sync: AllGather at both edges, in place and on 2-byte aligned bf16 buffers, between the
// AllReduce and ReduceScatter LL one-shots at their table caps and in the ReduceScatter and AlltoAll windows, so every
// tier shares the epoch cells and both banks.
TEST_F(DdaIpcMPI_WideLL, InterleavedWithTheOtherLLTiers) {
  requireWindow(kAgWindow);
  if (HasFailure() || IsSkipped()) {
    return;
  }
  ncclComm* comm = getActiveCommunicator();
  const bool others = !rcclCeAllReduceEnabled(comm) && rcclDdaLLThreshold(comm, ncclFuncAllReduce) >= (4u << 10) &&
                      rcclDdaLLThreshold(comm, ncclFuncReduceScatter) >= (32u << 10);
  const bool rsWide = rcclDdaIpcLLWideBlocks(comm, ncclFuncReduceScatter, kRsWindow.maxBytes) > 0;
  const bool a2aWide = rcclDdaIpcLLWideBlocks(comm, ncclFuncAlltoAll, kA2aWindow.minBytes) > 0;
  const size_t perRank = fp32Count(kAgWindow.minBytes);
  std::vector<LLOp> ops;
  for (int round = 0; round < 3; ++round) {
    ops.emplace_back(ncclFuncAllGather, ncclFloat32, perRank << (round & 1), round == 1);
    if (others) {
      ops.emplace_back(ncclFuncAllReduce, ncclFloat32, 1024, round == 2);
      ops.emplace_back(ncclFuncReduceScatter, ncclFloat32, 1024 >> round, false);
    }
    if (rsWide) {
      ops.emplace_back(ncclFuncReduceScatter, ncclFloat32, fp32Count(kRsWindow.minBytes) << round, round == 1);
      ops.emplace_back(ncclFuncReduceScatter, ncclBfloat16, 2 * fp32Count(kRsWindow.maxBytes), false, 0,
                       /*offsetBytes=*/2);
    }
    if (a2aWide) {
      ops.emplace_back(ncclFuncAlltoAll, ncclFloat32, fp32Count(kA2aWindow.minBytes) << (round & 1), round == 2);
    }
    ops.emplace_back(ncclFuncAllGather, ncclBfloat16, 2 * perRank, round == 0, 0, /*offsetBytes=*/2);
  }
  runLL(ops);
}

// Captured AllGather, ReduceScatter and AlltoAll window calls take their flags from the epoch cells at replay, with eager
// LL calls flipping the bank.
TEST_F(DdaIpcMPI_WideLL, GraphReplays) {
  requireWindow(kAgWindow);
  if (HasFailure() || IsSkipped()) {
    return;
  }
  const size_t perRank = fp32Count(kAgWindow.minBytes);
  std::vector<LLOp> ops;
  ops.emplace_back(ncclFuncAllGather, ncclFloat32, perRank);
  ops.emplace_back(ncclFuncAllGather, ncclFloat32, 2 * perRank, /*inPlace=*/true);
  if (rcclDdaIpcLLWideBlocks(getActiveCommunicator(), ncclFuncReduceScatter, kRsWindow.maxBytes) > 0) {
    ops.emplace_back(ncclFuncReduceScatter, ncclFloat32, fp32Count(kRsWindow.maxBytes), /*inPlace=*/true);
  }
  if (rcclDdaIpcLLWideBlocks(getActiveCommunicator(), ncclFuncAlltoAll, kA2aWindow.maxBytes) > 0) {
    ops.emplace_back(ncclFuncAlltoAll, ncclFloat32, fp32Count(kA2aWindow.maxBytes), /*inPlace=*/true);
  }
  if (!prepareAll(ops, /*capturing=*/1)) {
    return;
  }
  replayGraph(ops, /*replays=*/4, [this, perRank] {
    std::vector<LLOp> step;
    step.emplace_back(ncclFuncAllGather, ncclFloat32, perRank);
    return runLL(step);
  });
}

// DenseLL fp32 counts: the 512 KiB and 1 MiB window edges, and 524296 B, which is no multiple of 12 B: shards of
// 65540 B (5462 lines, the last one 8 B) and a last shard of 65516 B.
constexpr size_t kDenseLoCount = (512u << 10) / sizeof(float);
constexpr size_t kDenseHiCount = (1u << 20) / sizeof(float);
constexpr size_t kDenseRaggedCount = 524296 / sizeof(float);
// The 16-bit DenseLL flag and the bank (epoch & 1) both recur every two flag periods.
constexpr uint32_t kDenseFlagBankPeriod = 2u * dda::common::kDdaDenseLLFlagPeriod;
// A region dword pattern whose flag bits (16-31 of dwords 1 and 3 of a line) are 0, which no DenseLL call takes.
constexpr uint32_t kDenseNoFlagWord = 0x0000A5A5u;

// The IPC DenseLL AllReduce at the default env: DdaIpcMPI_LL's ops, each expected on DenseLL where it has blocks.
class DdaIpcMPI_DenseLL : public DdaIpcMPI_LL {
protected:
  void SetUp() override {
    DdaIpcMPI_IndexData::SetUp();
  }

  uint32_t denseBlocks(size_t count, ncclDataType_t dtype) {
    return ncclAllReduceDdaIpcDenseLLBlocks(getActiveCommunicator(), count, dtype, ncclSum);
  }

  // Skips every rank together unless DenseLL takes both window edges.
  void requireDense() {
    const bool on = denseBlocks(kDenseLoCount, ncclFloat32) > 0 && denseBlocks(kDenseHiCount, ncclFloat32) > 0;
    const std::string skip = mpiCoordinatedSkipReason(!on, "no DenseLL window on this arch or env");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
  }

  // On every rank: an AllReduce DenseLL has blocks for runs on the DDA LL launcher on those blocks, and the other LL
  // ops on the LL one-shot. Explicit regular-LL epoch shifters must use LL; other non-DenseLL calls may fall back.
  void expectOpTier(const LLOp& op, int capturing) override {
    if (op.func != ncclFuncAllReduce) {
      DdaIpcMPI_LL::expectOpTier(op, capturing);
      return;
    }
    const uint32_t blocks = denseBlocks(op.count, op.dtype);
    if (blocks == 0) {
      if (op.requireRegularLL) {
        DdaIpcMPI_LL::expectOpTier(op, capturing);
      }
      return;
    }
    int algo = -1;
    int protocol = -1;
    int maxChannels = -1;
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(getActiveCommunicator(), op.func, op.count, op.dtype, ncclSum,
                                                   op.sendBuf, op.recvBuf, capturing, &algo, &protocol, &maxChannels));
    const bool ok = algo == kTierLL && maxChannels == static_cast<int>(blocks);
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag(op) << " selected algo " << algo << " on " << maxChannels
                    << " channels, not DenseLL on " << blocks;
    expectAllRanksOk(ok, tag(op));
  }

  // This rank's epoch cell 0, which every rank must hold alike. Returns false on every rank or on none.
  bool sharedEpoch(uint32_t* epoch) {
    *epoch = 0;
    const hipError_t err = hipMemcpy(epoch, getActiveCommunicator()->ddaLLEpochDev, sizeof(*epoch),
                                     hipMemcpyDeviceToHost);
    uint32_t lo = *epoch;
    uint32_t hi = *epoch;
    MPI_Allreduce(MPI_IN_PLACE, &lo, 1, MPI_UINT32_T, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &hi, 1, MPI_UINT32_T, MPI_MAX, MPI_COMM_WORLD);
    const bool ok = err == hipSuccess && lo == hi;
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": epoch cell 0 = " << *epoch << ", ranks hold " << lo << " to " << hi;
    return expectAllRanksOk(ok, "epoch cell 0");
  }

  // This rank's DenseLL region as the kernel finds it: below its LL region base in the peer table (ddaLLRegion).
  // Returns nullptr on every rank or on none.
  char* denseRegion() {
    const ncclComm* comm = getActiveCommunicator();
    void* llBase = nullptr;
    const void* const* llPeers = static_cast<void* const*>(comm->ddaPeerPtrsDev) + comm->nRanks;
    const hipError_t err = hipMemcpy(&llBase, llPeers + comm->rank, sizeof(llBase), hipMemcpyDeviceToHost);
    char* region = dda::common::ddaDenseLLRegion(llBase);
    // Init carves the region out right past the Simple scratch.
    const bool ok = err == hipSuccess && region == static_cast<char*>(comm->ddaScratch) + comm->ddaScratchBytes;
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": DenseLL region " << static_cast<void*>(region)
                    << " is not the end of the Simple scratch";
    return expectAllRanksOk(ok, "DenseLL region") ? region : nullptr;
  }
};

// The window and its grid follow the table (gfx950: 512 KiB - 1 MiB, both edges in) or RCCL_DDA_IPC_DENSELL: a block
// per 512 lines of a shard, 11 at 512 KiB and 22 at 1 MiB; none one dword outside or on a bf16 count of half dwords.
TEST_F(DdaIpcMPI_DenseLL, TierFollowsTheWindow) {
  ncclComm* comm = getActiveCommunicator();
  const std::string arch = comm->archName != nullptr ? comm->archName : "";
  const int64_t force = rcclParamDdaIpcDenseLL();
  const bool moved = std::getenv("RCCL_DDA_IPC_DENSELL_MIN_BYTES") != nullptr ||
                     std::getenv("RCCL_DDA_IPC_DENSELL_MAX_BYTES") != nullptr ||
                     std::getenv("RCCL_DDA_IPC_DENSELL_BLOCKS") != nullptr || std::getenv("RCCL_DDA_LL") != nullptr;
  const std::string skip = mpiCoordinatedSkipReason(moved, "a DenseLL or DDA LL env var moves the window");
  if (!skip.empty()) {
    GTEST_SKIP() << skip;
  }
  const bool on = force == -1 ? arch.rfind("gfx950", 0) == 0 : force > 0;
  struct Case {
    size_t count;
    ncclDataType_t dtype;
    uint32_t blocks;  // in the window
  };
  const Case cases[] = {{kDenseLoCount - 1, ncclFloat32, 0},       {kDenseLoCount, ncclFloat32, 11},
                        {kDenseRaggedCount, ncclFloat32, 11},      {kDenseHiCount, ncclFloat32, 22},
                        {kDenseHiCount + 1, ncclFloat32, 0},       {2 * kDenseLoCount, ncclBfloat16, 11},
                        {2 * kDenseLoCount + 1, ncclBfloat16, 0}};
  for (const Case& c : cases) {
    LLOp op(ncclFuncAllReduce, c.dtype, c.count);
    prepare(op);
    if (!allRanksGoOn(op)) {
      return;
    }
    const uint32_t want = on ? c.blocks : 0;
    const uint32_t got = denseBlocks(c.count, c.dtype);
    int algo = -1;
    int protocol = -1;
    int maxChannels = -1;
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllReduce, c.count, c.dtype, ncclSum, op.sendBuf,
                                                   op.recvBuf, 0, &algo, &protocol, &maxChannels));
    // Outside the window the IPC LL cap (4 KiB on the tables) is far below these sizes: no LL tier.
    const bool ok = got == want && (want > 0 ? algo == kTierLL : algo != kTierLL);
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag(op) << ": DenseLL blocks " << got << " (want " << want
                    << "), algo " << algo;
    if (!expectAllRanksOk(ok, tag(op))) {
      return;
    }
  }
}

// fp32 at both window edges, inside it and with ragged shards, in and out of place; every element on every rank.
TEST_F(DdaIpcMPI_DenseLL, AllReduceFp32) {
  runEach(ncclFuncAllReduce, ncclFloat32, {kDenseLoCount, kDenseLoCount * 3 / 2, kDenseHiCount, kDenseRaggedCount});
}

// bf16 on 2-byte aligned buffers at both edges and with ragged shards; an odd count is no whole dwords and falls back.
TEST_F(DdaIpcMPI_DenseLL, AllReduceBf16TwoByteAligned) {
  if (!runEach(ncclFuncAllReduce, ncclBfloat16, {2 * kDenseLoCount, 2 * kDenseHiCount, 2 * kDenseRaggedCount},
               /*offsetBytes=*/2)) {
    return;
  }
  runEach(ncclFuncAllReduce, ncclBfloat16, {2 * kDenseLoCount + 3}, /*offsetBytes=*/2);
}

// fp16 at both edges and with ragged shards, then on 2-byte aligned buffers; each dword folds two half lanes.
TEST_F(DdaIpcMPI_DenseLL, AllReduceFp16) {
  if (!runEach(ncclFuncAllReduce, ncclFloat16, {2 * kDenseLoCount, 2 * kDenseHiCount, 2 * kDenseRaggedCount})) {
    return;
  }
  runEach(ncclFuncAllReduce, ncclFloat16, {2 * kDenseLoCount, 2 * kDenseRaggedCount}, /*offsetBytes=*/2);
}

// DenseLL calls back to back with no sync, so consecutive ones take alternate banks, with LL one-shot and ReduceScatter
// window calls between some of them that shift the shared epoch by one; in place, ragged, 2-byte aligned bf16 and fp16.
TEST_F(DdaIpcMPI_DenseLL, BackToBackAlternatingBanks) {
  ncclComm* comm = getActiveCommunicator();
  const bool arLL = !rcclCeAllReduceEnabled(comm) && rcclDdaLLThreshold(comm, ncclFuncAllReduce) >= (4u << 10);
  const bool rsWide = rcclDdaIpcLLWideBlocks(comm, ncclFuncReduceScatter, 64u << 10) > 0;
  std::vector<LLOp> ops;
  for (int round = 0; round < 4; ++round) {
    ops.emplace_back(ncclFuncAllReduce, ncclFloat32, kDenseLoCount, round == 1);
    ops.emplace_back(ncclFuncAllReduce, ncclFloat32, kDenseHiCount, round == 2);
    if (arLL && round % 2 == 1) {
      ops.emplace_back(ncclFuncAllReduce, ncclFloat32, 1024);
      ops.back().requireRegularLL = true;
    }
    ops.emplace_back(ncclFuncAllReduce, ncclBfloat16, 2 * kDenseLoCount, round == 3, 0, /*offsetBytes=*/2);
    if (rsWide && round == 2) {
      ops.emplace_back(ncclFuncReduceScatter, ncclFloat32, fp32Count(64u << 10));
    }
    ops.emplace_back(ncclFuncAllReduce, ncclFloat16, 2 * kDenseHiCount, round == 1);
    ops.emplace_back(ncclFuncAllReduce, ncclFloat32, kDenseRaggedCount, round == 0);
  }
  runLL(ops);
}

// Captured DenseLL calls take their flags and banks from the epoch cells at replay, with eager DenseLL calls between.
TEST_F(DdaIpcMPI_DenseLL, GraphReplays) {
  std::vector<LLOp> ops;
  ops.emplace_back(ncclFuncAllReduce, ncclFloat32, kDenseHiCount);
  ops.emplace_back(ncclFuncAllReduce, ncclFloat32, kDenseLoCount, /*inPlace=*/true);
  ops.emplace_back(ncclFuncAllReduce, ncclBfloat16, 2 * kDenseRaggedCount, false, 0, /*offsetBytes=*/2);
  if (!prepareAll(ops, /*capturing=*/1)) {
    return;
  }
  replayGraph(ops, /*replays=*/4, [this] {
    std::vector<LLOp> step;
    step.emplace_back(ncclFuncAllReduce, ncclFloat32, kDenseLoCount);
    return runLL(step);
  });
}

// A call writes and takes exactly its lines of this rank's DenseLL region: on its bank, nLines of each peer's copies
// and reduced slots, which its readers leave zero. Every other line keeps a flag-0 pattern laid down before the call.
TEST_F(DdaIpcMPI_DenseLL, ReadersLeaveTheRegionZeroed) {
  requireDense();
  if (IsSkipped()) {
    return;
  }
  char* region = denseRegion();
  if (region == nullptr) {
    return;
  }
  const int self = getActiveCommunicator()->rank;
  const size_t slotLines = dda::common::ddaDenseLLSlotLines(2 * kDdaIpcRanks);
  const size_t lineWords = dda::common::kDdaDenseLLLineBytes / sizeof(uint32_t);
  const size_t bankLines = dda::common::kDdaIpcDenseLLBankBytes / dda::common::kDdaDenseLLLineBytes;
  const std::vector<uint32_t> pattern(dda::common::kDdaIpcDenseLLRegionBytes / sizeof(uint32_t), kDenseNoFlagWord);
  std::vector<uint32_t> words(pattern.size());
  for (size_t count : {kDenseHiCount, kDenseRaggedCount, kDenseLoCount}) {
    uint32_t epoch = 0;
    if (!sharedEpoch(&epoch)) {
      return;
    }
    // Every rank lays its pattern down before any rank launches.
    const bool laid = hipMemcpy(region, pattern.data(), pattern.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
                        hipSuccess &&
                      hipDeviceSynchronize() == hipSuccess;
    if (!expectAllRanksOk(laid, "DenseLL region pattern")) {
      return;
    }
    std::vector<LLOp> ops;
    ops.emplace_back(ncclFuncAllReduce, ncclFloat32, count);
    if (!runLL(ops)) {
      return;
    }
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(words.data(), region, words.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    // The launcher's shard: 1/8 of the message in whole dwords.
    const size_t shardBytes = ((count * sizeof(float) + kDdaIpcRanks - 1) / kDdaIpcRanks + 3) / 4 * 4;
    const size_t nLines = dda::common::ddaDenseLLLines(shardBytes);
    const size_t bank = nextLLFlag(epoch) & 1u;
    size_t bad = words.size();
    for (size_t line = 0; line < 2 * bankLines && bad == words.size(); ++line) {
      const size_t slot = (line % bankLines) / slotLines;
      const bool taken = line / bankLines == bank && slot < 2u * kDdaIpcRanks &&
                         static_cast<int>(slot % kDdaIpcRanks) != self && (line % bankLines) % slotLines < nLines;
      for (size_t w = line * lineWords; w < (line + 1) * lineWords; ++w) {
        if (words[w] != (taken ? 0u : kDenseNoFlagWord)) {
          bad = w;
          break;
        }
      }
    }
    const bool ok = bad == words.size();
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": count " << count << " on bank " << bank << ": region byte "
                    << bad * sizeof(uint32_t) << " holds " << (ok ? 0 : words[bad]);
    if (!expectAllRanksOk(ok, "DenseLL region after count " + std::to_string(count))) {
      return;
    }
  }
  // Back to the zeros init leaves.
  const bool zeroed = hipMemset(region, 0, dda::common::kDdaIpcDenseLLRegionBytes) == hipSuccess &&
                      hipDeviceSynchronize() == hipSuccess;
  expectAllRanksOk(zeroed, "DenseLL region zeroed");
}

// The flag and bank of a call recur two flag periods later. Moving the epoch cells there, a call with other data meets
// the last call's flag on its bank; it must still take only lines its peers wrote, as the readers zeroed the old ones.
TEST_F(DdaIpcMPI_DenseLL, WrappedFlagTakesNoStaleLine) {
  requireDense();
  if (IsSkipped()) {
    return;
  }
  std::vector<LLOp> first;
  first.emplace_back(ncclFuncAllReduce, ncclFloat32, kDenseHiCount);
  if (!runLL(first)) {
    return;
  }
  uint32_t epoch = 0;
  if (!sharedEpoch(&epoch)) {
    return;
  }
  // The next call takes cell + 1: the epoch one period after the call above.
  const ncclComm* comm = getActiveCommunicator();
  const std::vector<uint32_t> cells(comm->ddaLLEpochLen, epoch + kDenseFlagBankPeriod - 1);
  ASSERT_MPI_EQ(hipSuccess,
                hipMemcpy(comm->ddaLLEpochDev, cells.data(), cells.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
  // Other shard bounds, so the old lines carry other values for every shard but the first.
  std::vector<LLOp> second;
  second.emplace_back(ncclFuncAllReduce, ncclFloat32, kDenseLoCount);
  if (!runLL(second)) {
    return;
  }
  uint32_t after = 0;
  if (!sharedEpoch(&after)) {
    return;
  }
  EXPECT_EQ(epoch + kDenseFlagBankPeriod, after) << "Rank " << rank_ << ": the call did not take the moved epoch";
}

class DdaIpcMPI_CommLifecycle : public MPITestBase {
protected:
  MPIHelpers::MpiEnvGuard cuMem_{"NCCL_CUMEM_ENABLE", "1"};
  int rank_ = 0;
  int nRanks_ = 0;

  void SetUp() override {
    MPITestBase::SetUp();
    if (!validateTestPrerequisites(kDdaIpcRanks, kDdaIpcRanks, false, 1, 1)) {
      GTEST_SKIP() << "DDA IPC needs exactly 8 ranks on one node";
    }
    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    // ddaIpcMemHandler is set only on gfx942/gfx950 with full P2P; skip together or the others block.
    const ncclComm* comm = getActiveCommunicator();
    // ncclCuMemEnable() is 0 also when the runtime probe fails; the bug does not show without cuMem.
    const bool skipLocal =
      !ddaIpcReady(comm) || !ncclCuMemEnable() || ddaRoutingOverridden(comm) || rcclCeAllReduceEnabled(comm);
    const std::string skip =
      mpiCoordinatedSkipReason(skipLocal, "DDA IPC not initialised, cuMem off, or env routes away from it");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
    ASSERT_MPI_EQ(ncclSuccess, ncclCommUserRank(getActiveCommunicator(), &rank_));
    ASSERT_MPI_EQ(ncclSuccess, ncclCommCount(getActiveCommunicator(), &nRanks_));
  }

  ncclResult_t initComm(ncclComm_t* comm) {
    ncclUniqueId id{};
    // Peers learn rank 0's status first, so they fail with it instead of waiting for an id that never comes.
    int res = rank_ == 0 ? ncclGetUniqueId(&id) : ncclSuccess;
    MPI_Bcast(&res, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (res != ncclSuccess) {
      return static_cast<ncclResult_t>(res);
    }
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    return ncclCommInitRank(comm, nRanks_, id, rank_);
  }

  // Rank r sends r + 1 + salt, summing to nRanks(nRanks + 1)/2 + nRanks * salt; per-cycle salts fail stale LL lines.
  bool prepareAllReduce(ncclComm_t comm, void* buf, size_t count, int wantAlgo, int salt, std::string* detail) {
    int algo = -1;
    int protocol = -1;
    int maxChannels = -1;
    if (initializeBufferWithPattern<float>(buf, count, [this, salt](size_t) { return float(rank_ + 1 + salt); }) !=
        hipSuccess) {
      *detail = "buffer init failed";
      return false;
    }
    if (rcclGetCollImplInfo(comm, ncclFuncAllReduce, count, ncclFloat32, ncclSum, buf, buf, 0, &algo, &protocol,
                            &maxChannels) != ncclSuccess ||
        algo != wantAlgo) {
      *detail = "count " + std::to_string(count) + ": AllReduce selected algo " + std::to_string(algo) + ", not " +
                std::to_string(wantAlgo);
      return false;
    }
    return true;
  }

  bool allReduceOk(ncclComm_t comm, void* buf, size_t count, hipStream_t stream, int salt, std::string* detail) {
    if (ncclAllReduce(buf, buf, count, ncclFloat32, ncclSum, comm, stream) != ncclSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
      *detail = "AllReduce failed";
      return false;
    }
    const float want = float(nRanks_ * (nRanks_ + 1) / 2 + nRanks_ * salt);
    size_t badIdx = 0;
    float expected = 0.0f;
    float got = 0.0f;
    if (!verifyBufferData<float>(
          buf, count, [=](size_t) { return want; }, 0, 0.0, &badIdx, &expected, &got)) {
      *detail = "recv[" + std::to_string(badIdx) + "] = " + std::to_string(got) + ", expected " +
                std::to_string(expected);
      return false;
    }
    return true;
  }
};

// Each comm, also one created after a destroy, brings up DDA IPC with no HIP error pending,
// then runs an IPC Simple and an LL one-shot AllReduce.
TEST_F(DdaIpcMPI_CommLifecycle, RecreateAfterDestroy) {
  // Sizes from the comm's AllReduce IPC LL cap: the Simple kernel one line above it, the LL one-shot below it.
  const size_t llCap = rcclDdaLLThreshold(getActiveCommunicator(), ncclFuncAllReduce);
  const size_t simpleCount = llCap / sizeof(float) / 4 * 4 + 4;
  const bool runLL = llCap >= kLifecycleLLCount * sizeof(float);
  for (int cycle = 0; cycle < kLifecycleCycles; ++cycle) {
    (void)hipGetLastError();
    ncclComm_t comm = nullptr;
    ASSERT_MPI_EQ(ncclSuccess, initComm(&comm));

    std::string detail;
    const hipError_t pending = hipGetLastError();
    void* buf = nullptr;
    DeviceBufferAutoGuard guard;
    bool ok = false;
    if (!ddaIpcReady(comm)) {
      detail = "DDA IPC init failed";
    } else if (pending != hipSuccess) {
      detail = std::string("HIP error pending after init: ") + hipGetErrorName(pending);
    } else if (hipMalloc(&buf, std::max(simpleCount, kLifecycleLLCount) * sizeof(float)) != hipSuccess) {
      detail = "hipMalloc failed";
    } else {
      guard.set(buf);
      ok = prepareAllReduce(comm, buf, simpleCount, static_cast<int>(RCCL_DDA_IPC), cycle, &detail);
    }
    // A rank that does not launch leaves its peers blocked in the collective, so all ranks launch or none does.
    if (MPIHelpers::allRanksTrue(ok)) {
      ok = allReduceOk(comm, buf, simpleCount, getActiveStream(), cycle, &detail);
    }
    if (runLL && MPIHelpers::allRanksTrue(ok)) {
      ok = prepareAllReduce(comm, buf, kLifecycleLLCount, static_cast<int>(RCCL_DDA_FABRIC_LL), cycle, &detail);
      if (MPIHelpers::allRanksTrue(ok)) {
        ok = allReduceOk(comm, buf, kLifecycleLLCount, getActiveStream(), cycle, &detail);
      }
    }
    EXPECT_TRUE(ok) << "Rank " << rank_ << ", cycle " << cycle << ": " << detail;
    int badRanks = ok ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &badRanks, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(0, badRanks) << "cycle " << cycle << ": " << badRanks << " rank(s) failed";

    ASSERT_MPI_EQ(ncclSuccess, ncclCommDestroy(comm));
    if (badRanks != 0) {
      return;
    }
  }
}

#endif  // MPI_TESTS_ENABLED
