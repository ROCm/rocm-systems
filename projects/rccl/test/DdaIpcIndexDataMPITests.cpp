/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

/**
 * @file DdaIpcIndexDataMPITests.cpp
 * @brief MPI end-to-end checks for the DDA IPC AllReduce, ReduceScatter and AlltoAll kernels and for DDA IPC init.
 *
 * DdaIpcMPI_IndexData: every rank sends rank- and index-dependent data, so each element and each slice of the result
 * is distinct. A per-rank constant fill sums to the same value everywhere and hides a kernel that reads or writes the
 * wrong offset. Data changes per call, so stale peer scratch never holds the next call's bytes. AllReduceTreeStaging
 * runs back to back across the tree's kernel copy cap. AlltoAll runs back to back at one- to multi-pass grids, where
 * each block stages the slice of scratch that the same block index on every peer reads. AlltoAllHostPreCopy lifts the
 * table's AlltoAll cap to run past the per-peer cutoff above which the host copies sendbuff into scratch before the
 * kernel. AlltoAllDefaultCap runs in place and out of place on the arch table's cap, back to back with a DDA IPC
 * AllReduce after each call; every size that selects DDA IPC is data-checked, and the sizes just over each cap must
 * select another path. On gfx950 and gfx942 it also checks DDA Broadcast over IPC.
 *
 * DdaIpcMPI_Simple: IPC Simple one-shots at the tuned grids, mixed calls with no sync, graph replays (the barrier's
 * per-block epochs across grids of 1 to 24 blocks).
 *
 * DdaIpcMPI_Numerics: bf16 AllReduce and ReduceScatter sum in fp32 and round once, bit-identical on every rank;
 * fp32 and fp16 sums keep their rank-order rounding.
 *
 * DdaIpcMPI_CommLifecycle: DDA IPC must come up on a communicator created after another one is destroyed. It needs
 * cuMem, and NCCL_CUMEM_ENABLE is cached at the first read, so run this suite in its own process.
 *
 * Run (example):
 *   mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter=DdaIpcMPI_IndexData.*
 *   mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter=DdaIpcMPI_Simple.*:DdaIpcMPI_Numerics.*
 *   mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter=DdaIpcMPI_CommLifecycle.*
 */

#ifdef MPI_TESTS_ENABLED

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <mpi.h>

#include "DeviceBufferHelpers.hpp"
#include "MPIHelpers.hpp"
#include "MPITestBase.hpp"
#include "ResourceGuards.hpp"
#include "TestChecks.hpp"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/device/CollCommon.h"
#include "comm.h"
#include "rccl_arch_thresholds.h"
#include "rccl_common.h"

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

// AllReduce fp32 counts of the lifecycle cases: the 1 KiB and 16 KiB Simple one-shots.
constexpr size_t kLifecycleCounts[] = {256, 4096};

// AlltoAllDefaultCap bytes per peer: one block, several blocks, and each side of the 4 MiB (gfx942) and 64 MiB (gfx950)
// caps. Above 512 KiB per peer the host pre-copies sendbuff into scratch (ddaAlltoAllIpcStaging).
constexpr size_t kA2aCapPerPeerBytes[] = {
  251ULL * 16,          // single block, prime line count
  (8ULL << 10) + 16,    // two blocks
  512ULL << 10,         // 4 MiB total
  (512ULL << 10) + 16,  // just over 4 MiB total
  1ULL << 20,           // 8 MiB total
  2ULL << 20,           // 16 MiB total
  4ULL << 20,           // 32 MiB total
  8ULL << 20,           // 64 MiB total
  (8ULL << 20) + 16,    // just over 64 MiB total
};

// fp32 AllReduce run after each AlltoAll: above the flat/tree threshold, so it also stages through the scratch.
constexpr size_t kA2aInterleavedArCount = 1u << 20;

// How long the late rank of an AlltoAll round waits before it enqueues, so its peers' kernels spin first.
constexpr std::chrono::milliseconds kA2aLateRankDelay{20};

// Word w of the chunk rank src sends to rank dst in call `call`. Pair and index both differ, so a chunk at the wrong
// peer or offset fails; 24 index bits outlast the largest chunk (2M + 4 words). The per-call salt flips the whole word,
// so a word left from an earlier call fails too.
uint32_t a2aPattern(int src, int dst, size_t w, int call) {
  const uint32_t word =
    (static_cast<uint32_t>(src) << 28) | (static_cast<uint32_t>(dst) << 24) | static_cast<uint32_t>(w & 0xFFFFFF);
  return word ^ (static_cast<uint32_t>(call + 1) * 0x9E3779B9u);
}

// AlltoAll bytes per peer; the grid is 512-thread blocks of 16-byte lanes, capped at 24 blocks. 8208 is the
// smallest two-block grid, 20000 leaves idle threads in the last of its 3 blocks, 64 KiB is 8 full blocks, and
// 200000 and 512 KiB pass the cap, so each block strides the chunk (200000 ends on a partial second pass).
// 512 KiB per peer is the 4 MiB DDA IPC AlltoAll cap on gfx942, and the largest in-kernel staging size.
constexpr size_t kA2aPerPeerBytes[] = {8208, 20000, 64 * 1024, 200000, 512 * 1024};

// AlltoAll bytes per peer past the in-kernel staging cutoff, where the host pre-copies: one 16 B lane over it, then
// twice it (1 MiB). Both end on a partial pass of the 24-block grid.
constexpr size_t kA2aHostPreCopyPerPeerBytes[] = {dda::common::kDdaA2aIpcKernelCopyMaxBytes + 16,
                                                  2 * dda::common::kDdaA2aIpcKernelCopyMaxBytes};

// DDA IPC AlltoAll cap AlltoAllHostPreCopy sets in its table copy: the largest case's total at 8 ranks.
constexpr size_t kA2aHostPreCopyCapBytes = kDdaIpcRanks * kA2aHostPreCopyPerPeerBytes[1];

// AlltoAll calls queued back to back per case, each on its own buffers with new data.
constexpr int kA2aCallsPerCase = 3;

// Word w of the chunk rank src sends to rank dst in call `call`. Unique while call < kA2aMaxCalls, ranks < 8 and
// w < kA2aMaxChunkWords, so a stale, misplaced or unwritten word cannot match. Calls count from 1 in the key, so
// zeroed memory is never sent; call kA2aMaxCalls could send 0xFFFFFFFF, the fill of unwritten receive words.
constexpr size_t kA2aMaxChunkWords = size_t{1} << 18;
constexpr int kA2aMaxCalls = static_cast<int>((uint64_t{1} << 32) / (64 * kA2aMaxChunkWords)) - 2;
static_assert(kA2aHostPreCopyPerPeerBytes[1] / sizeof(uint32_t) <= kA2aMaxChunkWords,
              "every AlltoAll chunk word needs its own key");

uint32_t a2aWord(int call, int src, int dst, size_t w) {
  return static_cast<uint32_t>(((static_cast<size_t>(call + 1) * 8 + src) * 8 + dst) * kA2aMaxChunkWords + w);
}

std::string describeA2aWord(uint32_t word) {
  const size_t key = word / kA2aMaxChunkWords;
  if (key < 64 || word == 0xFFFFFFFFu) {
    return std::to_string(word) + " (never sent)";
  }
  return "call " + std::to_string(key / 64 - 1) + " rank " + std::to_string(key / 8 % 8) + "->" +
         std::to_string(key % 8) + " word " + std::to_string(word % kA2aMaxChunkWords);
}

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
  // NCCL_CHECK_MODE and NCCL_CHECK_POINTERS select and report the native enqueue path instead of DDA IPC.
  return comm->checkMode != ncclCheckModeDefault ||
         (ddaEnable != nullptr && std::string(ddaEnable) == "0") || std::getenv("NCCL_ALGO") != nullptr ||
         std::getenv("RCCL_DDA_THRESHOLD") != nullptr;
}

// Points the comm at a copy of its arch table with edit applied; restores the table on scope exit. Without a table it
// changes nothing.
class ScopedArchTableEdit {
public:
  template <typename Edit>
  ScopedArchTableEdit(ncclComm* comm, Edit edit) : comm_(comm), saved_(comm->archThresholds) {
    if (saved_ != nullptr) {
      table_ = *saved_;
      edit(table_);
      comm_->archThresholds = &table_;
    }
  }
  ~ScopedArchTableEdit() {
    comm_->archThresholds = saved_;
  }
  ScopedArchTableEdit(const ScopedArchTableEdit&) = delete;
  ScopedArchTableEdit& operator=(const ScopedArchTableEdit&) = delete;

private:
  ncclComm* comm_;
  const rcclArchThresholds* saved_;
  rcclArchThresholds table_{};
};

bool ddaIpcReady(const ncclComm* comm) {
  return comm->ddaIpcMemHandler != nullptr && comm->ddaIpcBarrierState != nullptr;
}

// gfx950 or gfx942, the arches whose tables give Broadcast an IPC Simple tier.
bool isBcDdaIpcArch(const ncclComm* comm) {
  const std::string arch = comm->archName != nullptr ? comm->archName : "";
  return arch.rfind("gfx950", 0) == 0 || arch.rfind("gfx942", 0) == 0;
}

// gfx950 or gfx942 with no env var that moves Broadcast off its table tier.
bool bcDdaIpcExpected(const ncclComm* comm) {
  const char* bc = std::getenv("RCCL_DDA_BC");
  return !ddaRoutingOverridden(comm) && isBcDdaIpcArch(comm) && (bc == nullptr || std::string(bc) != "0");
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

  // rank0Last: enqueue rank 0 after the other ranks, after an MPI barrier and a drained stream, so peers wait in the
  // barrier first.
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
    ncclComm* comm = getActiveCommunicator();
    expectAlgo(func, c.count, c.dtype, sendBuf, recvBuf, RCCL_DDA_IPC, tag);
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

  // Runs every AlltoAll size out of place, then in place. Rounds rotate the size order, so the grid changes from call
  // to call, and make a different rank enqueue late.
  void runAlltoAllDefaultCap() {
    // RCCL_CE_ALLREDUCE=1 lets CE take the interleaved AllReduce ahead of DDA.
    const bool ceAllReduce = rcclCeAllReduceEnabled(getActiveCommunicator());
    const std::string skip = mpiCoordinatedSkipReason(ceAllReduce, "CE AllReduce routes away from DDA IPC");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
    skipIfA2aRoutedAheadOfDda(kA2aCapPerPeerBytes);
    if (HasFailure() || IsSkipped()) {
      return;
    }
    constexpr int kRounds = 3;
    std::vector<size_t> perPeerBytes(std::begin(kA2aCapPerPeerBytes), std::end(kA2aCapPerPeerBytes));
    for (int round = 0; round < kRounds; ++round) {
      for (bool inPlace : {false, true}) {
        runAlltoAllOnce(perPeerBytes, inPlace, /*lateRank=*/round % nRanks_);
        if (HasFailure() || IsSkipped()) {
          return;
        }
      }
      std::rotate(perPeerBytes.begin(), perPeerBytes.begin() + 1, perPeerBytes.end());
    }
  }

  // An AlltoAll arena call: where in the arena it ran, its bytes per peer and the salt of its data.
  struct A2aCall {
    size_t offset;
    size_t perPeer;
    int call;
  };

  // Fills every input and checks every selection first, then enqueues each DDA IPC AlltoAll followed by a DDA IPC
  // AllReduce with no synchronous copy in between, syncs once and checks all. lateRank waits before it enqueues.
  void runAlltoAllOnce(const std::vector<size_t>& perPeerBytes, bool inPlace, int lateRank) {
    ncclComm* comm = getActiveCommunicator();
    const std::string skip = mpiCoordinatedSkipReason(comm->archThresholds == nullptr,
                                                      "AlltoAll default-cap check requires the architecture table");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
    size_t ddaMax = rcclDdaVmmThreshold(comm, ncclFuncAlltoAll);
    const bool zeroCta = (comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) != 0;
    if (zeroCta && comm->archThresholds->ddaA2aIpcZeroCtaMaxBytes != 0) {
      ddaMax = std::min(ddaMax, comm->archThresholds->ddaA2aIpcZeroCtaMaxBytes);
    }
    const bool wideCap = IsArchMatch(comm->archName, "gfx950") && !zeroCta;
    ASSERT_MPI_EQ((wideCap ? 64ULL : 4ULL) << 20, ddaMax);
    std::vector<size_t> offsets;
    size_t arenaBytes = 0;
    for (size_t perPeer : perPeerBytes) {
      offsets.push_back(arenaBytes);
      arenaBytes += perPeer * static_cast<size_t>(nRanks_);
    }
    void* sendArena = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&sendArena, arenaBytes));
    DeviceBufferAutoGuard sendGuard(sendArena);
    void* recvArena = sendArena;
    DeviceBufferAutoGuard recvGuard;
    if (!inPlace) {
      ASSERT_MPI_EQ(hipSuccess, hipMalloc(&recvArena, arenaBytes));
      recvGuard.set(recvArena);
      ASSERT_MPI_EQ(hipSuccess, hipMemset(recvArena, 0xA5, arenaBytes));
    }
    // Each AllReduce has its own input slot: rank r sends r + 1 + nRanks * call, so slot sums differ per call.
    const size_t nSizes = perPeerBytes.size();
    void* arSend = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&arSend, nSizes * kA2aInterleavedArCount * sizeof(float)));
    DeviceBufferAutoGuard arSendGuard(arSend);
    void* arRecv = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&arRecv, nSizes * kA2aInterleavedArCount * sizeof(float)));
    DeviceBufferAutoGuard arRecvGuard(arRecv);
    const int rank = rank_;
    int arAlgo = -1;
    int arProtocol = -1;
    int arChannels = -1;
    ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAllReduce, kA2aInterleavedArCount, ncclFloat32,
                                                   ncclSum, arSend, arRecv, 0, &arAlgo, &arProtocol, &arChannels));
    ASSERT_MPI_EQ(static_cast<int>(RCCL_DDA_IPC), arAlgo);

    std::vector<A2aCall> launched;
    for (size_t i = 0; i < nSizes; ++i) {
      const size_t perPeer = perPeerBytes[i];
      const size_t total = perPeer * static_cast<size_t>(nRanks_);
      char* send = static_cast<char*>(sendArena) + offsets[i];
      char* recv = static_cast<char*>(recvArena) + offsets[i];
      const size_t count = perPeer / sizeof(float);
      int algo = -1;
      int protocol = -1;
      int maxChannels = -1;
      ASSERT_MPI_EQ(ncclSuccess, rcclGetCollImplInfo(comm, ncclFuncAlltoAll, count, ncclFloat32, ncclSum, send, recv,
                                                     0, &algo, &protocol, &maxChannels));
      const char* algoName = nullptr;
      rcclGetAlgoName(algo, &algoName);
      const bool dda = total <= ddaMax;
      EXPECT_EQ(dda, algo == static_cast<int>(RCCL_DDA_IPC))
        << "Rank " << rank_ << ": total " << total << " selected " << (algoName ? algoName : "?");
      ASSERT_MPI_EQ(dda, algo == static_cast<int>(RCCL_DDA_IPC));
      if (!dda) {
        continue;
      }
      const int call = call_++;
      const size_t wordsPerPeer = perPeer / sizeof(uint32_t);
      ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<uint32_t>(send, total / sizeof(uint32_t), [=](size_t w) {
                      return a2aPattern(rank, static_cast<int>(w / wordsPerPeer), w % wordsPerPeer, call);
                    }));
      const float arValue = float(rank + 1 + nRanks_ * call);
      float* arIn = static_cast<float*>(arSend) + launched.size() * kA2aInterleavedArCount;
      ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<float>(arIn, kA2aInterleavedArCount,
                                                                   [=](size_t) { return arValue; }));
      launched.push_back({offsets[i], perPeer, call});
    }
    ASSERT_MPI_EQ(wideCap ? size_t(8) : size_t(3), launched.size());

    // The fills above are synchronous; every launch below is queued without a sync or copy in between.
    if (rank_ == lateRank) {
      std::this_thread::sleep_for(kA2aLateRankDelay);
    }
    for (size_t i = 0; i < launched.size(); ++i) {
      const A2aCall& call = launched[i];
      char* send = static_cast<char*>(sendArena) + call.offset;
      char* recv = static_cast<char*>(recvArena) + call.offset;
      ASSERT_MPI_EQ(ncclSuccess,
                    ncclAlltoAll(send, recv, call.perPeer / sizeof(float), ncclFloat32, comm, getActiveStream()));
      const float* arIn = static_cast<const float*>(arSend) + i * kA2aInterleavedArCount;
      float* arOut = static_cast<float*>(arRecv) + i * kA2aInterleavedArCount;
      ASSERT_MPI_EQ(ncclSuccess, ncclAllReduce(arIn, arOut, kA2aInterleavedArCount, ncclFloat32, ncclSum, comm,
                                               getActiveStream()));
    }
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    const std::string tag = std::string(inPlace ? "AlltoAll in-place" : "AlltoAll out-of-place") + " late rank " +
                            std::to_string(lateRank);
    std::string detail;
    const bool ok =
      verifyAlltoAll(recvArena, launched, &detail) && verifyInterleavedAllReduce(arRecv, launched, &detail);
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag << ": " << detail;
    expectAllRanksOk(ok, tag + " received wrong values");
  }

  // Word w of chunk p in this rank's receive buffer must be the word w peer p sent it in that call.
  bool verifyAlltoAll(const void* recvArena, const std::vector<A2aCall>& launched, std::string* detail) {
    const int rank = rank_;
    for (const A2aCall& call : launched) {
      const size_t wordsPerPeer = call.perPeer / sizeof(uint32_t);
      const int salt = call.call;
      size_t badIdx = 0;
      uint32_t want = 0;
      uint32_t got = 0;
      if (!verifyBufferData<uint32_t>(
            static_cast<const char*>(recvArena) + call.offset, wordsPerPeer * static_cast<size_t>(nRanks_),
            [=](size_t w) { return a2aPattern(static_cast<int>(w / wordsPerPeer), rank, w % wordsPerPeer, salt); }, 0,
            0.0, &badIdx, &want, &got)) {
        *detail = "perPeerBytes=" + std::to_string(call.perPeer) + " word " + std::to_string(badIdx) + " = " +
                  std::to_string(got) + ", expected " + std::to_string(want);
        return false;
      }
    }
    return true;
  }

  // AllReduce slot i sums r + 1 + nRanks * call over every rank r, for the call AlltoAll i ran with.
  bool verifyInterleavedAllReduce(const void* arRecv, const std::vector<A2aCall>& launched, std::string* detail) {
    for (size_t i = 0; i < launched.size(); ++i) {
      const float wantSum = float(nRanks_ * (nRanks_ + 1) / 2 + nRanks_ * nRanks_ * launched[i].call);
      size_t badIdx = 0;
      float want = 0.0f;
      float got = 0.0f;
      if (!verifyBufferData<float>(
            static_cast<const float*>(arRecv) + i * kA2aInterleavedArCount, kA2aInterleavedArCount,
            [=](size_t) { return wantSum; }, 0, 0.0, &badIdx, &want, &got)) {
        *detail = "interleaved AllReduce " + std::to_string(i) + " element " + std::to_string(badIdx) + " = " +
                  std::to_string(got) + ", expected " + std::to_string(want);
        return false;
      }
    }
    return true;
  }

  // The Broadcast DDA IPC cap on this comm (the arch table's, as bcDdaIpcExpected leaves the env alone).
  size_t bcDdaMaxBytes() {
    return rcclDdaVmmThreshold(getActiveCommunicator(), ncclFuncBroadcast);
  }

  // Broadcasts count fp32 from root, out of place: the root sends inputValue(root, j), every rank checks it all.
  // rootLast: the non-roots launch first and the root only after an MPI barrier and its stream drains, so the
  // non-roots wait in the barrier before the root stages anything.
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
    const bool dda = bytes <= bcDdaMaxBytes() && bytes % 16 == 0;
    expectAlgo(ncclFuncBroadcast, count, ncclFloat32, sendBuf, recvBuf, dda ? static_cast<int>(RCCL_DDA_IPC) : -1,
               tag);
    if (HasFailure() || IsSkipped()) {
      return;
    }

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

    size_t badIdx = 0;
    float expected = 0.0f;
    float got = 0.0f;
    const bool ok = verifyBufferData<float>(
      recvBuf, count, [=](size_t index) { return inputValue(ncclFloat32, root, index, call); }, 0, 0.0, &badIdx,
      &expected, &got);
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag << ": recv[" << badIdx << "] = " << got << ", expected "
                    << expected;
    expectAllRanksOk(ok, tag);
  }

  void skipUnlessBcDdaIpc() {
    const ncclComm* comm = getActiveCommunicator();
    const std::string skip =
      mpiCoordinatedSkipReason(!bcDdaIpcExpected(comm), "DDA Broadcast over IPC needs gfx950/gfx942, no reroute");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
  }

  // Launches every case back to back at `cap` with no sync in between, then checks each.
  void runTreeStaging(size_t cap, const std::vector<IndexCase>& cases, bool inPlace) {
    ncclComm* comm = getActiveCommunicator();
    ScopedArchTableEdit capGuard(comm, [cap](rcclArchThresholds& t) { t.ddaArTreeKernelCopyMaxBytes = cap; });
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

  // The AlltoAll selector checks Pivot (RCCL_ALL_TO_ALL_PIVOT_ENABLE, from 744 KiB per peer) and GIN SDMA (builds with
  // ENABLE_ROCSHMEM_GIN) ahead of DDA; skips on every rank if either takes any of these sizes.
  template <size_t N>
  void skipIfA2aRoutedAheadOfDda(const size_t (&perPeerBytes)[N]) {
    bool ahead = false;
    for (size_t bytes : perPeerBytes) {
      int algo = -1;
      int protocol = -1;
      int maxChannels = -1;
      ASSERT_MPI_EQ(ncclSuccess,
                    rcclGetCollImplInfo(getActiveCommunicator(), ncclFuncAlltoAll, bytes / sizeof(float), ncclFloat32,
                                        ncclSum, nullptr, nullptr, 0, &algo, &protocol, &maxChannels));
      ahead = ahead || algo == static_cast<int>(RCCL_A2A_PIVOT) || algo == static_cast<int>(RCCL_A2A_GIN_SDMA);
    }
    const std::string skip = mpiCoordinatedSkipReason(ahead, "Pivot or GIN SDMA AlltoAll routes away from DDA IPC");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
  }

  // Queues kA2aCallsPerCase AlltoAll calls with no sync in between, each on its own buffers with new data, then checks
  // every word of every call on every rank. A block that skipped staging its slice leaves the previous call's words in
  // scratch, and a block that staged another block's slice leaves them unpublished at the barrier.
  void runAlltoAll(ncclDataType_t dtype, size_t perPeerBytes, bool inPlace) {
    ncclComm* comm = getActiveCommunicator();
    const size_t count = perPeerBytes / elemBytes(dtype);
    const size_t totalBytes = perPeerBytes * static_cast<size_t>(nRanks_);
    const size_t chunkWords = perPeerBytes / sizeof(uint32_t);
    const size_t totalWords = totalBytes / sizeof(uint32_t);
    ASSERT_MPI_TRUE(chunkWords <= kA2aMaxChunkWords);
    ASSERT_MPI_TRUE(call_ + kA2aCallsPerCase <= kA2aMaxCalls);

    void* sendArena = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&sendArena, kA2aCallsPerCase * totalBytes));
    DeviceBufferAutoGuard sendGuard(sendArena);
    void* recvArena = sendArena;
    DeviceBufferAutoGuard recvGuard;
    if (!inPlace) {
      ASSERT_MPI_EQ(hipSuccess, hipMalloc(&recvArena, kA2aCallsPerCase * totalBytes));
      recvGuard.set(recvArena);
      ASSERT_MPI_EQ(hipSuccess, fillBufferAndWait(recvArena, 0xFF, kA2aCallsPerCase * totalBytes));
    }

    const bool fp32 = dtype == ncclFloat32;
    const std::string tag = "AlltoAll perPeerBytes=" + std::to_string(perPeerBytes) + (fp32 ? " fp32" : " bf16") +
                            (inPlace ? " in-place" : " out-of-place");
    const int rank = rank_;
    std::vector<int> calls;
    for (int i = 0; i < kA2aCallsPerCase; ++i) {
      char* send = static_cast<char*>(sendArena) + i * totalBytes;
      char* recv = static_cast<char*>(recvArena) + i * totalBytes;
      const int call = call_++;
      calls.push_back(call);
      ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<uint32_t>(send, totalWords, [=](size_t w) {
                      return a2aWord(call, rank, static_cast<int>(w / chunkWords), w % chunkWords);
                    }));
      expectAlgo(ncclFuncAlltoAll, count, dtype, send, recv, static_cast<int>(RCCL_DDA_IPC), tag);
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
    // The fills above are synchronous; every launch below is queued without a sync in between.
    for (int i = 0; i < kA2aCallsPerCase; ++i) {
      void* send = static_cast<char*>(sendArena) + i * totalBytes;
      void* recv = static_cast<char*>(recvArena) + i * totalBytes;
      ASSERT_MPI_EQ(ncclSuccess, ncclAlltoAll(send, recv, count, dtype, comm, getActiveStream()));
    }
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));

    bool ok = true;
    std::string detail;
    for (int i = 0; i < kA2aCallsPerCase && ok; ++i) {
      const void* recv = static_cast<char*>(recvArena) + i * totalBytes;
      const int call = calls[i];
      size_t badIdx = 0;
      uint32_t want = 0;
      uint32_t got = 0;
      ok = verifyBufferData<uint32_t>(
        recv, totalWords,
        [=](size_t w) { return a2aWord(call, static_cast<int>(w / chunkWords), rank, w % chunkWords); }, 0, 0.0,
        &badIdx, &want, &got);
      if (!ok) {
        detail = "call " + std::to_string(call) + " recv word " + std::to_string(badIdx) + " holds " +
                 describeA2aWord(got) + ", expected " + describeA2aWord(want);
      }
    }
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag << ": " << detail;
    expectAllRanksOk(ok, tag);
  }
};

// The IPC path runs no LL tier, so init allocates no LL epoch cells.
TEST_F(DdaIpcMPI_IndexData, InitAllocatesNoLLEpochCells) {
  const ncclComm* comm = getActiveCommunicator();
  ASSERT_MPI_TRUE(comm->ddaLLEpochDev == nullptr && comm->ddaLLEpochLen == 0);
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

// Each rank reduces slice rank * recvcount of every peer: one block, then several blocks per shard.
TEST_F(DdaIpcMPI_IndexData, ReduceScatter) {
  runReduceScatter({{ncclFloat32, 1024}, {ncclFloat32, 1028}, {ncclFloat32, 65536}, {ncclBfloat16, 8192}});
}

// DDA Broadcast Simple one-shot over IPC: one block of 64 to 512 threads, then 2 to 8 blocks up to the cap, two roots.
// Just above the cap, and at a size that is not whole 16 B lines, the ring runs.
TEST_F(DdaIpcMPI_IndexData, Broadcast) {
  skipUnlessBcDdaIpc();
  if (IsSkipped()) {
    return;
  }
  const size_t capCount = bcDdaMaxBytes() / sizeof(float);
  for (size_t count : {size_t{4}, size_t{256}, size_t{2048}, size_t{4096}, size_t{16384}, size_t{32768}, capCount,
                       size_t{1027}, capCount + 4}) {
    for (int root : {0, 5}) {
      runBroadcast(count, root);
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
  }
}

// Rank 0 (or the root) enqueues last, after its peers already wait in the first IPC barrier of the call.
TEST_F(DdaIpcMPI_IndexData, LateRankSimple) {
  const bool ceAllReduce = rcclCeAllReduceEnabled(getActiveCommunicator());
  const std::string skip = mpiCoordinatedSkipReason(ceAllReduce, "CE AllReduce routes away from DDA IPC");
  if (!skip.empty()) {
    GTEST_SKIP() << skip;
  }
  for (int round = 0; round < 3; ++round) {
    runOnce(ncclFuncAllReduce, {ncclFloat32, 256}, /*inPlace=*/round == 1, /*rank0Last=*/true);
    if (HasFailure() || IsSkipped()) {
      return;
    }
    runOnce(ncclFuncReduceScatter, {ncclBfloat16, size_t{1024} << round}, /*inPlace=*/round == 2, /*rank0Last=*/true);
    if (HasFailure() || IsSkipped()) {
      return;
    }
    if (bcDdaIpcExpected(getActiveCommunicator())) {
      runBroadcast(16384 << round, round % nRanks_, /*rootLast=*/true);
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
  }
}

// Each rank stages its input into scratch inside the kernel, block by block, and the same block index on every peer
// reads it after the barrier: one block per chunk up to multi-pass grids (all at or below the 512 KiB per-peer
// kernel-copy cutoff), out of place and in place.
TEST_F(DdaIpcMPI_IndexData, AlltoAll) {
  skipIfA2aRoutedAheadOfDda(kA2aPerPeerBytes);
  if (HasFailure() || IsSkipped()) {
    return;
  }
  for (ncclDataType_t dtype : {ncclFloat32, ncclBfloat16}) {
    for (size_t perPeerBytes : kA2aPerPeerBytes) {
      ASSERT_TRUE(dda::common::ddaAlltoAllIpcStaging(perPeerBytes, 1) == dda::common::DdaA2aIpcStaging::InKernel)
        << perPeerBytes << " B per peer misses the in-kernel staging";
      for (bool inPlace : {false, true}) {
        runAlltoAll(dtype, perPeerBytes, inPlace);
        if (HasFailure() || IsSkipped()) {
          return;
        }
      }
    }
  }
}

// Past the per-peer cutoff the host copies sendbuff into scratch and the kernel only reads it after the barrier. The
// gfx942 table stops DDA IPC AlltoAll at 4 MiB, the cutoff at 8 ranks, so a table copy sets the cap on every arch.
TEST_F(DdaIpcMPI_IndexData, AlltoAllHostPreCopy) {
  ncclComm* comm = getActiveCommunicator();
  const std::string skip =
    mpiCoordinatedSkipReason(comm->archThresholds == nullptr, "no arch table to lift the DDA IPC AlltoAll cap in");
  if (!skip.empty()) {
    GTEST_SKIP() << skip;
  }
  skipIfA2aRoutedAheadOfDda(kA2aHostPreCopyPerPeerBytes);
  if (HasFailure() || IsSkipped()) {
    return;
  }
  // A per-rank entry on a rank-scaled table would replace the total, and a zero-CTA cap would undercut it.
  ScopedArchTableEdit capGuard(comm, [](rcclArchThresholds& t) {
    t.ddaVmmMax[ncclFuncAlltoAll] = kA2aHostPreCopyCapBytes;
    t.ddaVmmMaxPerRank[ncclFuncAlltoAll] = 0;
    t.ddaA2aIpcZeroCtaMaxBytes = 0;
  });
  for (ncclDataType_t dtype : {ncclFloat32, ncclBfloat16}) {
    for (size_t perPeerBytes : kA2aHostPreCopyPerPeerBytes) {
      ASSERT_TRUE(dda::common::ddaAlltoAllIpcStaging(perPeerBytes, 1) == dda::common::DdaA2aIpcStaging::HostPreCopy)
        << perPeerBytes << " B per peer misses the host pre-copy";
      for (bool inPlace : {false, true}) {
        runAlltoAll(dtype, perPeerBytes, inPlace);
        if (HasFailure() || IsSkipped()) {
          return;
        }
      }
    }
  }
}

// Each rank sends chunk p of its buffer to peer p, at every size on both sides of the arch table's AlltoAll cap.
TEST_F(DdaIpcMPI_IndexData, AlltoAllDefaultCap) {
  runAlltoAllDefaultCap();
}

// Cap 0 and 2 MiB, out of place then in place, sizes around the flat/tree split and the cap; rounds rotate the order.
TEST_F(DdaIpcMPI_IndexData, AllReduceTreeStaging) {
  const ncclComm* comm = getActiveCommunicator();
  // The env cap wins over the table cap runTreeStaging sets, so both rounds would take the same path.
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

// One DDA IPC Simple call with its own buffers. count is the API count: AllReduce and Broadcast elements,
// ReduceScatter recvcount, AllGather sendcount, AlltoAll count per peer.
struct SimpleOp {
  SimpleOp(ncclFunc_t f, ncclDataType_t d, size_t n, bool ip = false, int r = 0, size_t off = 0)
    : func(f), dtype(d), count(n), inPlace(ip), root(r), offsetBytes(off) {}
  ncclFunc_t func;
  ncclDataType_t dtype;
  size_t count;
  bool inPlace;
  int root;            // Broadcast only
  size_t offsetBytes;  // of every user buffer from its 256 B-aligned allocation
  int offsetRank = -1; // the one rank whose buffers take offsetBytes; -1 for every rank
  // Filled by prepare().
  void* sendBuf = nullptr;
  void* recvBuf = nullptr;
  DeviceBufferAutoGuard sendGuard;
  DeviceBufferAutoGuard recvGuard;
  int generation = 0;
};

class DdaIpcMPI_Simple : public DdaIpcMPI_IndexData {
protected:
  int generation_ = 0;

  // DdaIpcMPI_IndexData's skips (no DDA IPC), then CE AllReduce, which takes AllReduce ahead of DDA.
  void SetUp() override {
    DdaIpcMPI_IndexData::SetUp();
    if (IsSkipped() || HasFatalFailure()) {
      return;
    }
    const std::string skip =
      mpiCoordinatedSkipReason(rcclCeAllReduceEnabled(getActiveCommunicator()), "CE AllReduce routes away from DDA");
    if (!skip.empty()) {
      GTEST_SKIP() << skip;
    }
  }

  size_t sendCount(const SimpleOp& op) const {
    const bool perRank = op.func == ncclFuncReduceScatter || op.func == ncclFuncAlltoAll;
    return perRank ? op.count * static_cast<size_t>(nRanks_) : op.count;
  }

  size_t recvCount(const SimpleOp& op) const {
    const bool all = op.func == ncclFuncAllGather || op.func == ncclFuncAlltoAll;
    return all ? op.count * static_cast<size_t>(nRanks_) : op.count;
  }

  // In place: ReduceScatter recvbuff = sendbuff + rank * recvcount, AllGather sendbuff = recvbuff + rank * sendcount.
  size_t inPlaceShardOffset(const SimpleOp& op) const {
    const bool shard = op.func == ncclFuncReduceScatter || op.func == ncclFuncAllGather;
    return shard ? static_cast<size_t>(rank_) * op.count : 0;
  }

  // All ranks go on only when none failed; a coordinated ASSERT_MPI skips the passing ranks, which must not run on.
  bool allRanksGoOn(const SimpleOp& op) {
    return expectAllRanksOk(!HasFailure() && !IsSkipped(), tag(op));
  }

  // Value recv element i must hold on this rank.
  float wantValue(const SimpleOp& op, size_t i) const {
    switch (op.func) {
    case ncclFuncBroadcast:
      return inputValue(op.dtype, op.root, i, op.generation);
    case ncclFuncAllGather:
      return inputValue(op.dtype, static_cast<int>(i / op.count), i % op.count, op.generation);
    case ncclFuncAlltoAll:
      return inputValue(op.dtype, static_cast<int>(i / op.count), static_cast<size_t>(rank_) * op.count + i % op.count,
                        op.generation);
    default:
      return expectedSum(op.dtype, nRanks_, (op.func == ncclFuncReduceScatter ? rank_ * op.count : 0) + i,
                         op.generation);
    }
  }

  // Allocates and fills op's buffers; in place they share one allocation.
  void prepare(SimpleOp& op) {
    op.generation = ++generation_;
    const size_t elem = elemBytes(op.dtype);
    const size_t recvBytes = recvCount(op) * elem;
    const size_t sendBytes = sendCount(op) * elem;
    const size_t bufBytes = op.inPlace ? std::max(recvBytes, sendBytes) : recvBytes;
    const size_t offset = op.offsetRank < 0 || op.offsetRank == rank_ ? op.offsetBytes : 0;
    void* alloc = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&alloc, bufBytes + 256));
    op.recvGuard.set(alloc);
    char* base = static_cast<char*>(alloc) + offset;
    // 0xFF is NaN in both types, so an element the kernel never writes cannot match.
    ASSERT_MPI_EQ(hipSuccess, hipMemset(alloc, 0xFF, bufBytes + 256));
    op.recvBuf = base;
    if (op.inPlace) {
      op.sendBuf = base;
      if (op.func == ncclFuncReduceScatter) {
        op.recvBuf = base + inPlaceShardOffset(op) * elem;
      } else if (op.func == ncclFuncAllGather) {
        op.sendBuf = base + inPlaceShardOffset(op) * elem;
      }
    } else {
      ASSERT_MPI_EQ(hipSuccess, hipMalloc(&alloc, sendBytes + 256));
      op.sendGuard.set(alloc);
      op.sendBuf = static_cast<char*>(alloc) + offset;
    }
    fillSend(op);
  }

  void fillSend(const SimpleOp& op) {
    const bool bc = op.func == ncclFuncBroadcast;
    // A Broadcast non-root in place must not see the root's data before the call; it still joins the collective check.
    const bool skip = bc && op.root != rank_ && op.inPlace;
    // AllGather sends values at its shard's own indices, so verify can name element j of rank r's shard.
    const int sourceRank = bc ? op.root : rank_;
    hipError_t filled = hipSuccess;
    if (!skip) {
      filled = op.dtype == ncclFloat32 ?
                 fillInput<float>(op.sendBuf, sendCount(op), op.dtype, sourceRank, op.generation) :
                 fillInput<hip_bfloat16>(op.sendBuf, sendCount(op), op.dtype, sourceRank, op.generation);
    }
    ASSERT_MPI_EQ(hipSuccess, filled);
  }

  std::string tag(const SimpleOp& op) const {
    const char* name = op.func == ncclFuncAllReduce      ? "AllReduce" :
                       op.func == ncclFuncReduceScatter ? "ReduceScatter" :
                       op.func == ncclFuncAllGather     ? "AllGather" :
                       op.func == ncclFuncAlltoAll      ? "AlltoAll" :
                                                          "Broadcast";
    return std::string(name) + " count=" + std::to_string(op.count) + (op.dtype == ncclFloat32 ? " fp32" : " bf16") +
           (op.inPlace ? " in-place" : " out-of-place") + " generation=" + std::to_string(op.generation) +
           " offset=" + std::to_string(op.offsetBytes) +
           (op.offsetRank >= 0 ? " on rank " + std::to_string(op.offsetRank) : "") +
           (op.func == ncclFuncBroadcast ? " root=" + std::to_string(op.root) : "");
  }

  ncclResult_t launch(const SimpleOp& op) {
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
  void verify(const SimpleOp& op) {
    size_t badIdx = 0;
    std::string detail;
    bool ok = false;
    const auto want = [&](size_t i) { return wantValue(op, i); };
    if (op.dtype == ncclFloat32) {
      float w = 0, g = 0;
      ok = verifyBufferData<float>(op.recvBuf, recvCount(op), [&](size_t i) { return float(want(i)); }, 0, 0.0,
                                   &badIdx, &w, &g);
      detail = std::to_string(g) + ", expected " + std::to_string(w);
    } else {
      hip_bfloat16 w{}, g{};
      ok = verifyBufferData<hip_bfloat16>(op.recvBuf, recvCount(op), [&](size_t i) { return hip_bfloat16(want(i)); },
                                          0, 0.0, &badIdx, &w, &g);
      detail = std::to_string(static_cast<float>(g)) + ", expected " + std::to_string(static_cast<float>(w));
    }
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": " << tag(op) << ": recv[" << badIdx << "] = " << detail;
    expectAllRanksOk(ok, tag(op) + " received wrong values");
  }

  // Prepares each op and checks it takes the IPC Simple one-shot, eager or (capturing) in a graph. Same on every rank.
  bool prepareAll(std::vector<SimpleOp>& ops, int capturing = 0) {
    for (SimpleOp& op : ops) {
      prepare(op);
      if (!allRanksGoOn(op)) {
        return false;
      }
      expectAlgo(op.func, op.count, op.dtype, op.sendBuf, op.recvBuf, static_cast<int>(RCCL_DDA_IPC), tag(op),
                 capturing);
      if (!allRanksGoOn(op)) {
        return false;
      }
    }
    return true;
  }

  // prepareAll, then launches all back to back with no sync and checks them. Same on every rank.
  bool runSimple(std::vector<SimpleOp>& ops) {
    if (!prepareAll(ops)) {
      return false;
    }
    launchAll(ops);
    return ops.empty() || allRanksGoOn(ops.back());
  }

  // Launches ops back to back with no sync, then checks each; stops on every rank at the first failure.
  void launchAll(const std::vector<SimpleOp>& ops) {
    for (const SimpleOp& op : ops) {
      ASSERT_MPI_EQ(ncclSuccess, launch(op));
    }
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
    for (const SimpleOp& op : ops) {
      verify(op);
      if (!allRanksGoOn(op)) {
        return;
      }
    }
  }

  // Each op alone, out of place and in place. Returns true on every rank or on none.
  bool runEach(ncclFunc_t func, ncclDataType_t dtype, std::initializer_list<size_t> counts, bool inPlaceToo = true) {
    for (size_t count : counts) {
      for (bool inPlace : {false, true}) {
        if (inPlace && !inPlaceToo) {
          continue;
        }
        std::vector<SimpleOp> ops;
        ops.emplace_back(func, dtype, count, inPlace);
        if (!runSimple(ops)) {
          return false;
        }
      }
    }
    return true;
  }
};

// The former LL window (1 KiB to 4 KiB) and the flat one-shot up to 256 KiB, one block to 24.
TEST_F(DdaIpcMPI_Simple, AllReduce) {
  if (!runEach(ncclFuncAllReduce, ncclFloat32, {4, 256, 512, 1024, 4096, 16384, 65536})) {
    return;
  }
  runEach(ncclFuncAllReduce, ncclBfloat16, {8, 512, 1032, 2048, 131072});
}

// Totals of 128 B to 1 MiB: the tuned grids from 64 KiB (2, 4, 8 and 16 blocks) and one size each side.
TEST_F(DdaIpcMPI_Simple, ReduceScatter) {
  if (!runEach(ncclFuncReduceScatter, ncclFloat32, {4, 32, 128, 1024, 2048, 4096, 8192, 16384, 32768})) {
    return;
  }
  runEach(ncclFuncReduceScatter, ncclBfloat16, {8, 64, 2048, 8192, 16384, 32768});
}

// Totals of 32 KiB to 256 KiB: the tuned 64 KiB and 128 KiB grids and one size each side.
TEST_F(DdaIpcMPI_Simple, AllGather) {
  if (!runEach(ncclFuncAllGather, ncclFloat32, {1024, 2048, 3072, 4096, 8192})) {
    return;
  }
  runEach(ncclFuncAllGather, ncclBfloat16, {4096, 8192});
}

// Totals of 1 KiB to 32 KiB, all staged in the kernel.
TEST_F(DdaIpcMPI_Simple, AlltoAll) {
  if (!runEach(ncclFuncAlltoAll, ncclFloat32, {32, 64, 128, 256, 512, 1024}, /*inPlaceToo=*/false)) {
    return;
  }
  runEach(ncclFuncAlltoAll, ncclBfloat16, {64, 512, 2048}, /*inPlaceToo=*/false);
}

// Back-to-back calls with no sync: grids of 1, 2, 4, 8, 16 and 24 blocks in a row, every collective, both places.
TEST_F(DdaIpcMPI_Simple, InterleavedCalls) {
  const bool bc = bcDdaIpcExpected(getActiveCommunicator());
  std::vector<SimpleOp> ops;
  for (int round = 0; round < 3; ++round) {
    ops.emplace_back(ncclFuncReduceScatter, ncclFloat32, 1024, round != 1);     // 32 KiB: 1 block
    ops.emplace_back(ncclFuncReduceScatter, ncclFloat32, 16384, round == 1);    // 512 KiB: 16 blocks
    ops.emplace_back(ncclFuncAllReduce, ncclFloat32, 256 << round, round == 1);
    ops.emplace_back(ncclFuncAllGather, ncclFloat32, 2048 << (round % 2), round == 2);
    if (bc) {
      ops.emplace_back(ncclFuncBroadcast, ncclFloat32, 32768 << (round % 2), false, (3 * round + 1) % nRanks_);
      ops.emplace_back(ncclFuncBroadcast, ncclFloat32, 64, round == 0, round, /*offsetBytes=*/4);
    }
    ops.emplace_back(ncclFuncAlltoAll, ncclBfloat16, 512);
    ops.emplace_back(ncclFuncAllReduce, ncclFloat32, 65536 >> round, false);    // 24, 16, 8 blocks
    ops.emplace_back(ncclFuncReduceScatter, ncclBfloat16, 8, round == 2);
  }
  runSimple(ops);
}

// One rank's buffers sit one element off 16 B alignment. Eligibility reads no pointer, so every rank still takes DDA IPC
// (checked before the launch, so a split fails instead of hanging) and that rank runs the unaligned instance. Each
// collective's kernels and staging paths, both places, the odd rank moving; every rank's data is checked.
TEST_F(DdaIpcMPI_Simple, OneRankMisaligned) {
  struct Case {
    ncclFunc_t func;
    ncclDataType_t dtype;
    size_t count;
  };
  const Case cases[] = {
    {ncclFuncAllReduce, ncclFloat32, 4},             // one block, the former LL window
    {ncclFuncAllReduce, ncclBfloat16, 1024},         // one block
    {ncclFuncAllReduce, ncclFloat32, 65536},         // flat, 24 blocks
    {ncclFuncAllReduce, ncclFloat32, 65568},         // tree, staged in the kernel
    {ncclFuncAllReduce, ncclFloat32, 3u << 19},      // tree, copied by the host
    {ncclFuncReduceScatter, ncclFloat32, 4},         // staged in the kernel
    {ncclFuncReduceScatter, ncclBfloat16, 8192},     // staged in the kernel, 8 blocks
    {ncclFuncReduceScatter, ncclFloat32, 1u << 18},  // 1 MiB shards, copied by the host
    {ncclFuncAllGather, ncclFloat32, 1024},
    {ncclFuncAllGather, ncclBfloat16, 8192},
    {ncclFuncAlltoAll, ncclFloat32, 32},             // staged in the kernel
    {ncclFuncAlltoAll, ncclBfloat16, 4096},          // 8 KiB per peer, staged in the kernel
    {ncclFuncBroadcast, ncclFloat32, 4096},
  };
  const bool bc = bcDdaIpcExpected(getActiveCommunicator());
  int k = 0;
  for (const Case& c : cases) {
    if (c.func == ncclFuncBroadcast && !bc) {
      continue;
    }
    for (bool inPlace : {false, true}) {
      if (inPlace && c.func == ncclFuncAlltoAll) {
        continue;
      }
      std::vector<SimpleOp> ops;
      ops.emplace_back(c.func, c.dtype, c.count, inPlace, k % nRanks_, elemBytes(c.dtype));
      ops.back().offsetRank = (3 * k + 1) % nRanks_;
      ++k;
      if (!runSimple(ops)) {
        return;
      }
    }
  }
}

// Captured Simple calls replayed 50 times with fresh data, eager calls with other grids between replays.
TEST_F(DdaIpcMPI_Simple, GraphReplays) {
  const bool bc = bcDdaIpcExpected(getActiveCommunicator());
  std::vector<SimpleOp> ops;
  ops.emplace_back(ncclFuncAllReduce, ncclFloat32, 1024);
  ops.emplace_back(ncclFuncReduceScatter, ncclFloat32, 1024, true);
  ops.emplace_back(ncclFuncReduceScatter, ncclFloat32, 16384);
  ops.emplace_back(ncclFuncAllGather, ncclFloat32, 2048, true);
  ops.emplace_back(ncclFuncAllReduce, ncclBfloat16, 8, true);
  ops.emplace_back(ncclFuncAlltoAll, ncclFloat32, 256);
  ops.emplace_back(ncclFuncAllGather, ncclBfloat16, 8192);
  ops.emplace_back(ncclFuncReduceScatter, ncclBfloat16, 64);
  if (bc) {
    ops.emplace_back(ncclFuncBroadcast, ncclFloat32, 65536, false, 3);
    ops.emplace_back(ncclFuncBroadcast, ncclBfloat16, 512, true, 0);
  }
  if (!prepareAll(ops, /*capturing=*/1)) {
    return;
  }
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
  for (const SimpleOp& op : ops) {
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
  for (int replay = 0; replay < 50; ++replay) {
    for (SimpleOp& op : ops) {
      op.generation = ++generation_;
      ASSERT_MPI_EQ(hipSuccess, hipMemset(op.recvBuf, 0xFF, recvCount(op) * elemBytes(op.dtype)));
      fillSend(op);
      if (!allRanksGoOn(op)) {
        return;
      }
    }
    ASSERT_MPI_EQ(hipSuccess, hipGraphLaunch(graphExec, getActiveStream()));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
    for (SimpleOp& op : ops) {
      verify(op);
    }
    if (!allRanksGoOn(ops.back())) {
      break;
    }
    // Eager calls on other grids between replays move each block's epoch by a different amount.
    if (replay % 5 == 0) {
      std::vector<SimpleOp> eager;
      eager.emplace_back(ncclFuncAllReduce, ncclFloat32, 65536);
      eager.emplace_back(ncclFuncReduceScatter, ncclFloat32, 4096);
      if (!runSimple(eager)) {
        break;
      }
    }
  }
}

// bf16 bits of an fp32 value, rounded to nearest even; NaN stays a quiet NaN.
static uint16_t bf16Rne(float v) {
  uint32_t x = 0;
  std::memcpy(&x, &v, sizeof(x));
  if ((x & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((x >> 16) | 0x40u);
  }
  return static_cast<uint16_t>((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

static float bf16ToFloat(uint16_t b) {
  const uint32_t x = static_cast<uint32_t>(b) << 16;
  float v = 0.0f;
  std::memcpy(&v, &x, sizeof(v));
  return v;
}

// Exact host references for the IPC Simple reductions: rank order 0..7 from zero, as the kernels sum.
class DdaIpcMPI_Numerics : public DdaIpcMPI_Simple {
protected:
  // bf16 input of rank r at index j: rank 0 a value of 1 to 4, the others small terms a per-add bf16 round drops.
  static uint16_t bf16Input(int r, size_t j) {
    if (r == 0) {
      return bf16Rne(static_cast<float>(1 + j % 4) * (1.0f + static_cast<float>(j % 7) / 128.0f));
    }
    const float small = std::ldexp(1.0f + static_cast<float>((j + r) % 4) / 4.0f, -9 + static_cast<int>(j % 3));
    return bf16Rne((j + r) % 5 == 0 ? -small : small);
  }

  // fp32 input: a large term and small terms so the rank-order fp32 sum rounds at most adds.
  static float floatInput(int r, size_t j) {
    if (r == 0) {
      return static_cast<float>(1u << 24) + static_cast<float>(j % 1000);
    }
    return 0.75f + static_cast<float>((j * 7 + r) % 9) * 0.125f;
  }

  // fp16 input in [1, 3), rounded to half as the device buffer holds it; a sum of two halves is exact in fp32.
  static float halfInput(int r, size_t j) {
    return static_cast<float>(__half(1.0f + static_cast<float>((j * 5 + r * 3) % 2048) / 1024.0f));
  }

  // Expected bits of element j (the reduced index, a global index for ReduceScatter).
  static uint16_t bf16Want(size_t j, bool perAdd) {
    float sum = 0.0f;
    for (int r = 0; r < kDdaIpcRanks; ++r) {
      sum += bf16ToFloat(bf16Input(r, j));
      if (perAdd) {
        sum = bf16ToFloat(bf16Rne(sum));
      }
    }
    return bf16Rne(sum);
  }

  static float floatWant(size_t j) {
    volatile float sum = 0.0f;
    for (int r = 0; r < kDdaIpcRanks; ++r) {
      sum = sum + floatInput(r, j);
    }
    return sum;
  }

  static uint16_t halfBits(float v) {
    const __half_raw raw = __half(v);
    return raw.x;
  }

  static uint16_t halfWant(size_t j) {
    float sum = 0.0f;
    for (int r = 0; r < kDdaIpcRanks; ++r) {
      sum = static_cast<float>(__half(sum + halfInput(r, j)));
    }
    return halfBits(sum);
  }

  // Runs AllReduce (recvcount = count) or ReduceScatter (recvcount = count) of dtype on IPC Simple and returns the
  // received words; fills and checks the selection. Same on every rank.
  bool runReduce(ncclFunc_t func, ncclDataType_t dtype, size_t count, bool inPlace, std::vector<uint32_t>* words) {
    const bool rs = func == ncclFuncReduceScatter;
    const size_t elem = elemBytes(dtype);
    const size_t sendCount = rs ? count * kDdaIpcRanks : count;
    std::vector<uint8_t> host(sendCount * elem);
    for (size_t j = 0; j < sendCount; ++j) {
      if (dtype == ncclBfloat16) {
        const uint16_t b = bf16Input(rank_, j);
        std::memcpy(&host[j * 2], &b, 2);
      } else if (dtype == ncclFloat16) {
        const uint16_t h = halfBits(halfInput(rank_, j));
        std::memcpy(&host[j * 2], &h, 2);
      } else {
        const float f = floatInput(rank_, j);
        std::memcpy(&host[j * 4], &f, 4);
      }
    }
    void* sendBuf = nullptr;
    EXPECT_EQ(hipSuccess, hipMalloc(&sendBuf, host.size()));
    DeviceBufferAutoGuard sendGuard(sendBuf);
    void* recvBuf = rs ? static_cast<char*>(sendBuf) + rank_ * count * elem : sendBuf;
    DeviceBufferAutoGuard recvGuard;
    if (!inPlace) {
      EXPECT_EQ(hipSuccess, hipMalloc(&recvBuf, count * elem));
      recvGuard.set(recvBuf);
    }
    EXPECT_EQ(hipSuccess, hipMemcpy(sendBuf, host.data(), host.size(), hipMemcpyHostToDevice));
    const std::string tag = std::string(rs ? "ReduceScatter" : "AllReduce") + " dtype=" + std::to_string(dtype) +
                            " count=" + std::to_string(count) + (inPlace ? " in-place" : "");
    if (!expectAllRanksOk(!HasFailure(), tag + " setup")) {
      return false;
    }
    expectAlgo(func, count, dtype, sendBuf, recvBuf, static_cast<int>(RCCL_DDA_IPC), tag);
    if (!expectAllRanksOk(!HasFailure() && !IsSkipped(), tag)) {
      return false;
    }
    const ncclResult_t res =
      rs ? ncclReduceScatter(sendBuf, recvBuf, count, dtype, ncclSum, getActiveCommunicator(), getActiveStream()) :
           ncclAllReduce(sendBuf, recvBuf, count, dtype, ncclSum, getActiveCommunicator(), getActiveStream());
    EXPECT_EQ(ncclSuccess, res);
    EXPECT_EQ(hipSuccess, hipStreamSynchronize(getActiveStream()));
    std::vector<uint8_t> out(count * elem);
    EXPECT_EQ(hipSuccess, hipMemcpy(out.data(), recvBuf, out.size(), hipMemcpyDeviceToHost));
    words->assign(count, 0);
    for (size_t i = 0; i < count; ++i) {
      std::memcpy(&(*words)[i], &out[i * elem], elem);
    }
    return expectAllRanksOk(!HasFailure(), tag + " run");
  }

  // Checks every element against the reference and that every rank holds the same bits (AllReduce).
  void checkReduce(ncclFunc_t func, ncclDataType_t dtype, size_t count, bool inPlace) {
    std::vector<uint32_t> got;
    if (!runReduce(func, dtype, count, inPlace, &got)) {
      return;
    }
    const size_t base = func == ncclFuncReduceScatter ? rank_ * count : 0;
    size_t bad = count;
    size_t differs = 0;  // elements where a per-add bf16 round gives other bits
    uint32_t want = 0;
    for (size_t i = 0; i < count && bad == count; ++i) {
      const size_t j = base + i;
      if (dtype == ncclBfloat16) {
        want = bf16Want(j, /*perAdd=*/false);
        differs += bf16Want(j, /*perAdd=*/true) != want;
      } else if (dtype == ncclFloat16) {
        want = halfWant(j);
      } else {
        const float f = floatWant(j);
        std::memcpy(&want, &f, sizeof(f));
      }
      if (got[i] != want) {
        bad = i;
      }
    }
    const std::string tag = std::string(func == ncclFuncReduceScatter ? "ReduceScatter" : "AllReduce") +
                            " dtype=" + std::to_string(dtype) + " count=" + std::to_string(count);
    EXPECT_EQ(count, bad) << "Rank " << rank_ << ": " << tag << ": element " << bad << " = 0x" << std::hex
                          << (bad < count ? got[bad] : 0) << ", expected 0x" << want;
    // The inputs must make fp32 accumulation observable, or the bf16 case checks nothing new.
    if (dtype == ncclBfloat16) {
      EXPECT_GT(differs, count / 4) << tag << ": too few elements where the rounding differs";
    }
    if (func == ncclFuncAllReduce) {
      uint64_t hash = 1469598103934665603ull;
      for (uint32_t w : got) {
        hash = (hash ^ w) * 1099511628211ull;
      }
      uint64_t lo = hash;
      uint64_t hi = hash;
      MPI_Allreduce(MPI_IN_PLACE, &lo, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &hi, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
      EXPECT_EQ(lo, hi) << tag << ": ranks hold different bits";
    }
    expectAllRanksOk(!HasFailure(), tag);
  }
};

// bf16 flat one-shot AllReduce at 1 KiB to 256 KiB: fp32 accumulation, one round, bit-identical on every rank.
TEST_F(DdaIpcMPI_Numerics, AllReduceBf16) {
  for (size_t count : {size_t{512}, size_t{2048}, size_t{16384}, size_t{131072}}) {
    for (bool inPlace : {false, true}) {
      checkReduce(ncclFuncAllReduce, ncclBfloat16, count, inPlace);
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
  }
}

// bf16 ReduceScatter totals of 1 KiB to 512 KiB.
TEST_F(DdaIpcMPI_Numerics, ReduceScatterBf16) {
  for (size_t count : {size_t{64}, size_t{256}, size_t{2048}, size_t{4096}, size_t{16384}, size_t{32768}}) {
    for (bool inPlace : {false, true}) {
      checkReduce(ncclFuncReduceScatter, ncclBfloat16, count, inPlace);
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
  }
}

// fp32 and fp16 keep their rank-order rounding: fp32 adds and a half round after every fp16 add.
TEST_F(DdaIpcMPI_Numerics, AllReduceAndReduceScatterFp32Fp16) {
  for (ncclDataType_t dtype : {ncclFloat32, ncclFloat16}) {
    for (size_t count : {size_t{256}, size_t{4096}, size_t{32768}}) {
      checkReduce(ncclFuncAllReduce, dtype, count, count == 4096);
      if (HasFailure() || IsSkipped()) {
        return;
      }
      checkReduce(ncclFuncReduceScatter, dtype, count / 4, count == 256);
      if (HasFailure() || IsSkipped()) {
        return;
      }
    }
  }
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

  // Rank r sends r + 1 + salt, summing to nRanks(nRanks + 1)/2 + nRanks * salt; per-cycle salts fail stale staging.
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
// then runs a one-block and a multi-block IPC Simple AllReduce on the new barrier.
TEST_F(DdaIpcMPI_CommLifecycle, RecreateAfterDestroy) {
  constexpr size_t kMaxCount = kLifecycleCounts[1];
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
    } else if (hipMalloc(&buf, kMaxCount * sizeof(float)) != hipSuccess) {
      detail = "hipMalloc failed";
    } else {
      guard.set(buf);
      ok = true;
    }
    // A rank that does not launch leaves its peers blocked in the collective, so all ranks launch or none does.
    for (size_t count : kLifecycleCounts) {
      if (MPIHelpers::allRanksTrue(ok)) {
        ok = prepareAllReduce(comm, buf, count, static_cast<int>(RCCL_DDA_IPC), cycle, &detail);
      }
      if (MPIHelpers::allRanksTrue(ok)) {
        ok = allReduceOk(comm, buf, count, getActiveStream(), cycle, &detail);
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
