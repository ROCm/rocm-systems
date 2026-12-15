/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

/**
 * @file DdaBroadcastMPITests.cpp
 * @brief MPI end-to-end data tests for the DDA fabric Broadcast one-shot kernels (LL, LL128) and the DDA Simple
 *        Broadcast over IPC on a single-node 8-rank comm on gfx942 and gfx950 (DdaMPI_BroadcastIpc), as well as
 *        the two-phase and pipelined IPC kernels (DdaMPI_BroadcastIpc2Phase, DdaMPI_BroadcastIpcPipe).
 *
 * Every call carries a payload derived from (root, call sequence, element), so a
 * stale bank or a missed handshake cannot pass. Every rank checks its whole
 * receive allocation: the payload and the guard bytes around it. Before each
 * call rcclGetCollImplInfo must report the DDA tier the case targets.
 *
 * Broadcast DDA caps and overrides come from RCCL_PARAM, which caches on
 * first read, so the settings below must be in the environment before the first
 * communicator. The standard_env_dda_bc category in test_categories_mpi.yaml does
 * that; a process whose cached settings differ skips on every rank.
 * standard_env_dda_ipc_unbanked repeats DdaMPI_BroadcastIpc with banked scratch off,
 * so the unbanked kernel and its trailing barrier run too.
 *
 * Run (example):
 *   RCCL_DDA_BC=1 RCCL_DDA_LL_THRESHOLD=262144 RCCL_DDA_LL128_THRESHOLD=4194304 \
 *   RCCL_DDA_BC_IPC_MIN_BYTES=262272 RCCL_DDA_BC_IPC_MAX_BYTES=8388608 RCCL_DDA_BC_IPC_PIPE_MIN_BYTES=0 \
 *     mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter='DdaMPI_Broadcast*:-DdaMPI_BroadcastIpcPipe.*'
 *   mpirun -np 8 ./rccl-UnitTestsMPI --gtest_filter='DdaMPI_BroadcastIpc.*'
 * The pipelined suite runs in its own process with RCCL_DDA_BC_IPC_MAX_BYTES=67108864 and
 * RCCL_DDA_BC_IPC_PIPE_MIN_BYTES=2097152 (standard_env_dda_bc_pipe).
 */

#ifdef MPI_TESTS_ENABLED

#include "DdaFabricMPITestFixture.hpp"
#include "DeviceBufferHelpers.hpp"
#include "ResourceGuards.hpp"
#include "algorithms/dda/broadcast/dda_broadcast.h"
#include "param.h"
#include "rccl_common.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

RCCL_PARAM_DECLARE(DdaBc);

using namespace MPITestConstants;
using RCCLTestGuards::makeScopeGuard;
using RCCLTestHelpers::initializeBufferWithPattern;
using RCCLTestHelpers::verifyBufferData;

namespace {

constexpr size_t kLLCap = 256 * 1024;
// The gfx942 / gfx950 table cap of the DDA Simple Broadcast over IPC.
constexpr size_t kIpcCap = 256 * 1024;
// expectAlgo: any native algorithm.
constexpr int kNativeAlgo = -1;
constexpr size_t kLL128Cap = 4 * 1024 * 1024;
// Two-phase IPC window: it runs ahead of LL, so it starts one granule above the LL cap to keep the LL cases on LL.
constexpr size_t kBcIpcMin = kLLCap + kDdaBcIpcGranuleBytes;
constexpr size_t kBcIpcMax = 8 * 1024 * 1024;
// Pipelined suite: the window runs to kBcPipeMax and the pipelined kernel takes kBcPipeMin and up.
constexpr size_t kBcPipeMin = 2 * 1024 * 1024;
constexpr size_t kBcPipeMax = 64 * 1024 * 1024;
// Guard bytes on each side of a payload; a multiple of 16 so the offset alone sets alignment.
constexpr size_t kGuard = 64;
constexpr uint8_t kGuardByte = 0xA5;
constexpr auto kStreamTimeout = std::chrono::seconds(60);
// Host delay before a slowed rank enqueues, so ranks reach a launch at different times.
constexpr auto kSlowRankDelay = std::chrono::milliseconds(5);
// Long enough that every non-root polls its whole bank before the root starts.
constexpr auto kLateRootDelay = std::chrono::milliseconds(200);

// 514 packets over 256 threads: three chunks, the last one partial.
constexpr size_t kLLMultiChunk = 4112;

// (send, recv) byte offsets. The LL launcher takes kAligned=false below 4-byte alignment; 4 and 8 keep its aligned path
// on buffers that are not 16-byte aligned. The two-phase launcher takes its unaligned variants for all of them.
constexpr std::pair<size_t, size_t> kLLOffsets[] = {{4, 4}, {8, 8}, {4, 8}, {1, 1}, {2, 6}, {3, 0}, {0, 5}};

// gfx1250 LL128 slice payload: 15 × 8-byte words per lane in a warp-32 group → 1920 B.
// One-shot sizes are all below kDdaLL128BcTwoShotMin (256 KiB).
constexpr size_t kLL128SliceBytes   = 1920;
constexpr size_t kLL128PartialSlice = kLL128SliceBytes + 16;    // 1936 B, partial last slice
constexpr size_t kLL128Mid          = 64  * kLL128SliceBytes;   // 122 880 B
constexpr size_t kLL128WholeSlices  = 133 * kLL128SliceBytes;   // 255 360 B, whole slices just under 256 KiB
static_assert(kLL128PartialSlice % kLL128SliceBytes != 0 && kLL128WholeSlices < 256 * 1024, "LL128 one-shot sizes");

// Two-shot sizes: all >= kDdaLL128BcTwoShotMin (256 KiB).
constexpr size_t kLL128TwoShotMin        = 256 * 1024 + 16;
constexpr size_t kLL128TwoShotMultiChunk = 256 * 1024 + 1920 * 5 + 960;  // partial two-shot chunk, ~265 KiB
constexpr size_t kLL128TwoShotMid        = 1024 * 1024;
constexpr size_t kLL128TwoShotCap        = 2 * 1024 * 1024;

// The LL128 launcher takes kAligned=false below 16-byte alignment.
constexpr std::pair<size_t, size_t> kLL128Offsets[] = {{4, 4}, {8, 8}, {4, 12}, {1, 3}, {0, 8}, {8, 0}};

// Exact in float: at most 24 significant bits.
float payload(int root, uint32_t seq, size_t i) {
  uint32_t h = static_cast<uint32_t>(i) * 2654435761u;
  h ^= seq * 0x9E3779B1u + static_cast<uint32_t>(root) * 0x85EBCA77u;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 13;
  return static_cast<float>(h & 0xFFFFFFu);
}

// Host image of one allocation: guard bytes, then the payload at kGuard + offset.
// A non-zero fill sets every 32-bit payload word to it instead. Bytes past the last whole word get hashed bytes.
std::vector<uint8_t> makeImage(size_t bytes, size_t offset, int src, uint32_t seq, uint32_t fill = 0) {
  std::vector<uint8_t> image(kGuard + offset + bytes + kGuard, kGuardByte);
  for (size_t i = 0; i < bytes / sizeof(float); ++i) {
    const float v = payload(src, seq, i);
    uint8_t* dst = image.data() + kGuard + offset + i * sizeof(float);
    if (fill != 0) {
      std::memcpy(dst, &fill, sizeof(fill));
    } else {
      std::memcpy(dst, &v, sizeof(v));
    }
  }
  for (size_t b = bytes / sizeof(float) * sizeof(float); b < bytes; ++b) {
    image[kGuard + offset + b] = static_cast<uint8_t>(static_cast<uint32_t>(payload(src, seq, b)) >> 3);
  }
  return image;
}

// Empty when they match, else the first differing byte.
std::string firstMismatch(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, size_t payloadBegin) {
  for (size_t b = 0; b < want.size(); ++b) {
    if (got[b] == want[b]) continue;
    std::ostringstream os;
    os << "byte " << b << " (payload offset " << static_cast<long long>(b) - static_cast<long long>(payloadBegin)
       << ") is 0x" << std::hex << static_cast<int>(got[b]) << ", expected 0x" << static_cast<int>(want[b]);
    return os.str();
  }
  return {};
}

}  // namespace

class DdaBroadcastMPITest : public DdaFabricMPITest {
protected:
  std::vector<std::unique_ptr<MPIHelpers::MpiEnvGuard>> envGuards_;
  int rank_{};
  int nRanks_{};
  bool overIpc_{};
  // Process-wide, so no two calls in a run share a payload.
  static inline uint32_t seq_{};

  // RCCL_DDA_* settings the tests size against; set before the communicator exists.
  virtual std::vector<std::pair<const char*, std::string>> ddaEnv() const {
    return {{"RCCL_DDA_BC", "1"},
            {"RCCL_DDA_LL_THRESHOLD", std::to_string(kLLCap)},
            {"RCCL_DDA_LL128_THRESHOLD", std::to_string(kLL128Cap)},
            {"RCCL_DDA_BC_IPC_MIN_BYTES", std::to_string(kBcIpcMin)},
            {"RCCL_DDA_BC_IPC_MAX_BYTES", std::to_string(bcIpcMax())},
            {"RCCL_DDA_BC_IPC_PIPE_MIN_BYTES", std::to_string(bcPipeMin())}};
  }

  // Top of the two-phase window and start of the pipelined kernel the sizes assume; 0 keeps the window two-phase only.
  virtual size_t bcIpcMax() const {
    return kBcIpcMax;
  }
  virtual size_t bcPipeMin() const {
    return 0;
  }

  // Why the cached settings are not the ones the sizes assume, or empty.
  virtual std::string configMismatch() {
    ncclComm* comm = getActiveCommunicator();
    if (rcclParamDdaBc() <= 0) return "RCCL_DDA_BC is not on in this process";
    if (rcclDdaLLThreshold(comm, ncclFuncBroadcast) != kLLCap) return "Broadcast LL cap is not RCCL_DDA_LL_THRESHOLD";
    if (rcclDdaLL128Threshold(comm, ncclFuncBroadcast) != kLL128Cap) {
      return "Broadcast LL128 cap is not RCCL_DDA_LL128_THRESHOLD";
    }
    size_t ipcMin = 0;
    size_t ipcMax = 0;
    rcclDdaBcIpcWindow(comm, &ipcMin, &ipcMax);
    if (overIpc_ && (ipcMin != kBcIpcMin || ipcMax != bcIpcMax())) {
      return "the two-phase window is not RCCL_DDA_BC_IPC_MIN_BYTES / RCCL_DDA_BC_IPC_MAX_BYTES";
    }
    if (overIpc_ && rcclDdaBcIpcPipeMinBytes(comm) != bcPipeMin()) {
      return "the pipelined kernel start is not RCCL_DDA_BC_IPC_PIPE_MIN_BYTES";
    }
    return {};
  }

  // True for the DDA Simple Broadcast over IPC suite on gfx942/gfx950; the default is gfx1250 fabric only.
  virtual bool runsOverIpc() const {
    return false;
  }

  // True where the suite runs over the IPC scratch only, so it skips on gfx1250 fabric.
  virtual bool requiresIpc() const {
    return false;
  }

  void SetUp() override {
    DdaFabricMPITest::SetUp();
    for (const auto& [name, value] : ddaEnv())
      envGuards_.push_back(std::make_unique<MPIHelpers::MpiEnvGuard>(name, value.c_str()));

    if (!validateTestPrerequisites(kMinProcessesForMPI)) GTEST_SKIP() << "Need at least 2 MPI ranks";
    // Decided on every rank together, so all ranks take the same coordinated skip below.
    const bool ipc = runsOverIpc() && MPIHelpers::allRanksTrue(DdaMPITestHelpers::isDdaIpcArchDevice());
    overIpc_ = ipc;
    if (requiresIpc() && !ipc) {
      GTEST_SKIP() << "This suite runs over DDA IPC only (single-node 8-rank gfx942/gfx950)";
    }
    if (!ipc) {
      DDA_FABRIC_SKIP_OR_FAIL(archSkipReason("DDA fabric Broadcast requires gfx1250"));
    }

    ASSERT_MPI_EQ(ncclSuccess, createTestCommunicator());
    ASSERT_MPI_EQ(ncclSuccess, ncclCommUserRank(getActiveCommunicator(), &rank_));
    ASSERT_MPI_EQ(ncclSuccess, ncclCommCount(getActiveCommunicator(), &nRanks_));

    const ncclComm* comm = getActiveCommunicator();
    if (ipc) {
      // DDA IPC comes up only on exactly 8 ranks on one node with P2P between every pair.
      DDA_FABRIC_SKIP_OR_FAIL(mpiCoordinatedSkipReason(comm->ddaIpcMemHandler == nullptr,
                                                       "DDA IPC did not initialize (needs 8 ranks on one node), so "
                                                       "Broadcast cannot take DDA"));
    } else {
      DDA_FABRIC_SKIP_OR_FAIL(mpiCoordinatedSkipReason(comm->ddaFabricBarrierState == nullptr,
                                                       "DDA fabric did not initialize (MNNVL off or ranks span "
                                                       "cliques), so Broadcast cannot take DDA"));
    }
    const std::string mismatch = configMismatch();
    DDA_FABRIC_SKIP_OR_FAIL(
      mpiCoordinatedSkipReason(!mismatch.empty(), (mismatch + "; run this suite in its own process").c_str()));
  }

  void TearDown() override {
    DdaFabricMPITest::TearDown();
    while (!envGuards_.empty()) envGuards_.pop_back();
  }

  // Grid the selection must report for an IPC call of `bytes`, or -1 for any; the pipelined suite pins its kernel's.
  virtual int expectedIpcChannels(size_t bytes) const {
    (void)bytes;
    return -1;
  }

  // kNativeAlgo accepts any native algorithm.
  void expectAlgo(size_t bytes, const void* sendBuf, void* recvBuf, int expectedAlgo,
                  ncclDataType_t dtype = ncclFloat32, int capturing = 0) {
    int algo = -1, protocol = -1, maxChannels = -1;
    EXPECT_EQ(ncclSuccess,
              rcclGetCollImplInfo(getActiveCommunicator(), ncclFuncBroadcast, bytes / ncclTypeSize(dtype), dtype,
                                  ncclSum, sendBuf, recvBuf, capturing, &algo, &protocol, &maxChannels));
    const char* algoName = nullptr;
    const char* expectedName = nullptr;
    rcclGetAlgoName(algo, &algoName);
    rcclGetAlgoName(expectedAlgo, &expectedName);
    const bool ok = expectedAlgo == kNativeAlgo ? algo >= 0 && algo < NCCL_NUM_ALGORITHMS : algo == expectedAlgo;
    EXPECT_TRUE(ok) << "Rank " << rank_ << ": bytes=" << bytes << " selected " << (algoName ? algoName : "?")
                    << ", expected " << (expectedAlgo == kNativeAlgo ? "native" : expectedName ? expectedName : "?");
    const int channels = expectedAlgo == RCCL_DDA_IPC ? expectedIpcChannels(bytes) : -1;
    if (channels >= 0) {
      EXPECT_EQ(maxChannels, channels) << "Rank " << rank_ << ": bytes=" << bytes << " IPC grid";
    }
  }

  // One allocation (in place) or two; payload at kGuard + offset.
  struct Buffers {
    void* sendBase{};
    void* recvBase{};
    size_t sendOff{};
    size_t recvOff{};
    char* send() const {
      return static_cast<char*>(sendBase) + kGuard + sendOff;
    }
    char* recv() const {
      return static_cast<char*>(recvBase) + kGuard + recvOff;
    }
  };

  struct Call {
    size_t bytes;
    int root;
    bool inPlace;
    size_t sendOff;
    size_t recvOff;
    // Root payload word, or 0 for the hashed pattern.
    uint32_t fill = 0;
    // The API type; bytes is a whole number of elements.
    ncclDataType_t dtype = ncclFloat32;
  };

  // This rank's buffers and expected images for one call; frees on destruction.
  struct Launch {
    Call c{};
    int expectedAlgo{};
    uint32_t seq{};
    Buffers buf{};
    void* separateSend{};
    std::vector<uint8_t> want;
    std::vector<uint8_t> sendInit;

    Launch() = default;
    Launch(const Launch&) = delete;
    Launch& operator=(const Launch&) = delete;
    ~Launch() {
      if (separateSend != nullptr) (void)hipFree(separateSend);
      if (buf.recvBase != nullptr) (void)hipFree(buf.recvBase);
    }
  };

  // Allocates and fills this rank's buffers; non-roots start from their own data.
  void prepare(Launch& l, const Call& c, int expectedAlgo) {
    l.c = c;
    l.expectedAlgo = expectedAlgo;
    l.seq = ++seq_;
    const size_t sendOff = c.inPlace ? c.recvOff : c.sendOff;
    const size_t allocBytes = 2 * kGuard + 16 + c.bytes;
    l.buf.sendOff = sendOff;
    l.buf.recvOff = c.recvOff;
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&l.buf.recvBase, allocBytes));
    if (c.inPlace) {
      l.buf.sendBase = l.buf.recvBase;
    } else {
      ASSERT_MPI_EQ(hipSuccess, hipMalloc(&l.separateSend, allocBytes));
      l.buf.sendBase = l.separateSend;
    }
    const int initSrc = rank_ == c.root ? c.root : nRanks_ + rank_;
    // Out of place, recv starts as junk on the root too, so its local copy is checked.
    const int recvSrc = c.inPlace ? initSrc : nRanks_ + rank_;
    l.want = makeImage(c.bytes, c.recvOff, c.root, l.seq, c.fill);
    const std::vector<uint8_t> recvInit =
      makeImage(c.bytes, c.recvOff, recvSrc, l.seq, rank_ == c.root && c.inPlace ? c.fill : 0);
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(l.buf.recvBase, recvInit.data(), recvInit.size(), hipMemcpyHostToDevice));
    if (!c.inPlace) {
      l.sendInit = makeImage(c.bytes, sendOff, initSrc, l.seq, rank_ == c.root ? c.fill : 0);
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(l.buf.sendBase, l.sendInit.data(), l.sendInit.size(), hipMemcpyHostToDevice));
    }
  }

  ncclResult_t enqueue(const Launch& l) {
    return ncclBroadcast(l.buf.send(), l.buf.recv(), l.c.bytes / ncclTypeSize(l.c.dtype), l.c.dtype, l.c.root,
                         getActiveCommunicator(), getActiveStream());
  }

  // New payloads in l's existing buffers, as a graph replay of the same call would see them.
  void refill(Launch& l) {
    l.seq = ++seq_;
    const Call& c = l.c;
    const int initSrc = rank_ == c.root ? c.root : nRanks_ + rank_;
    const int recvSrc = c.inPlace ? initSrc : nRanks_ + rank_;
    l.want = makeImage(c.bytes, c.recvOff, c.root, l.seq);
    const std::vector<uint8_t> recvInit = makeImage(c.bytes, c.recvOff, recvSrc, l.seq);
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(l.buf.recvBase, recvInit.data(), recvInit.size(), hipMemcpyHostToDevice));
    if (!c.inPlace) {
      l.sendInit = makeImage(c.bytes, l.buf.sendOff, initSrc, l.seq);
      ASSERT_MPI_EQ(hipSuccess, hipMemcpy(l.buf.sendBase, l.sendInit.data(), l.sendInit.size(), hipMemcpyHostToDevice));
    }
  }

  void drain() {
    DdaFabricMPI::abortJobUnlessAllRanksDrained(DdaFabricMPI::waitStreamBounded(getActiveStream(), kStreamTimeout),
                                                "DDA Broadcast");
  }

  // Empty when the recv allocation (and the root's send allocation) hold what they should.
  std::string verify(const Launch& l) {
    std::string err = checkAllocation(l.buf.recvBase, l.want, kGuard + l.c.recvOff, "recv");
    if (err.empty() && !l.c.inPlace && rank_ == l.c.root) {
      err = checkAllocation(l.buf.sendBase, l.sendInit, kGuard + l.buf.sendOff, "send");
    }
    if (err.empty()) return err;
    std::ostringstream os;
    os << "Rank " << rank_ << " seq=" << l.seq << " bytes=" << l.c.bytes << " root=" << l.c.root
       << " inPlace=" << l.c.inPlace << " sendOff=" << l.buf.sendOff << " recvOff=" << l.c.recvOff << ": " << err;
    return os.str();
  }

  // Every rank: fill, broadcast, wait (bounded), then check the payload and guards.
  void broadcastAndCheck(const Call& c, int expectedAlgo) {
    Launch l;
    prepare(l, c, expectedAlgo);
    if (HasFatalFailure() || IsSkipped()) return;
    expectAlgo(c.bytes, l.buf.send(), l.buf.recv(), expectedAlgo, c.dtype);
    ASSERT_MPI_EQ(ncclSuccess, enqueue(l));
    drain();
    const std::string err = verify(l);
    if (!err.empty()) ADD_FAILURE() << err;
    ASSERT_MPI_TRUE(err.empty());
  }

  // Enqueues every call on one stream with no sync or barrier in between, then checks them all.
  // slowRank(j) sleeps before enqueuing call j; -1 slows nobody.
  void backToBack(const std::vector<std::pair<Call, int>>& calls, const std::function<int(size_t)>& slowRank,
                  std::chrono::milliseconds delay = kSlowRankDelay) {
    std::vector<std::unique_ptr<Launch>> ls;
    for (const auto& [c, algo] : calls) {
      ls.push_back(std::make_unique<Launch>());
      prepare(*ls.back(), c, algo);
      if (HasFatalFailure() || IsSkipped()) return;
    }
    for (const auto& l : ls) {
      expectAlgo(l->c.bytes, l->buf.send(), l->buf.recv(), l->expectedAlgo, l->c.dtype);
    }
    // Only the fills are fenced; the launches below run unsynchronised.
    MPI_Barrier(MPI_COMM_WORLD);
    ncclResult_t res = ncclSuccess;
    for (size_t j = 0; j < ls.size() && res == ncclSuccess; ++j) {
      if (rank_ == slowRank(j)) std::this_thread::sleep_for(delay);
      res = enqueue(*ls[j]);
    }
    drain();
    ASSERT_MPI_EQ(ncclSuccess, res);
    bool ok = true;
    for (const auto& l : ls) {
      const std::string err = verify(*l);
      if (!err.empty()) ADD_FAILURE() << err;
      ok = ok && err.empty();
    }
    ASSERT_MPI_TRUE(ok);
  }

  // Seven calls, roots 0 0 1 n-1 n-1 2 0 (repeats and changes), odd calls in place; four slowing patterns.
  void backToBackRounds(const size_t (&sizes)[7], int expectedAlgo) {
    std::pair<size_t, int> steps[7];
    for (size_t j = 0; j < 7; ++j) steps[j] = {sizes[j], expectedAlgo};
    backToBackRounds(steps);
  }

  void backToBackRounds(const std::pair<size_t, int> (&steps)[7]) {
    const int roots[7] = {0, 0, 1 % nRanks_, nRanks_ - 1, nRanks_ - 1, 2 % nRanks_, 0};
    std::vector<std::pair<Call, int>> calls;
    for (size_t j = 0; j < 7; ++j) calls.push_back({{steps[j].first, roots[j], j % 2 == 1, 0, 0}, steps[j].second});
    const std::function<int(size_t)> patterns[] = {
      [&](size_t j) { return (roots[j] + 1 + static_cast<int>(j) % (nRanks_ - 1)) % nRanks_; },  // a non-root
      [&](size_t j) { return roots[j]; },                                                        // the root
      [&](size_t) { return nRanks_ - 1; },                                                       // one fixed rank
      [](size_t) { return -1; },                                                                 // nobody
    };
    for (const auto& slow : patterns) {
      backToBack(calls, slow);
      if (HasFatalFailure() || IsSkipped()) return;
    }
  }

  std::string checkAllocation(const void* base, const std::vector<uint8_t>& want, size_t payloadBegin,
                              const char* what) {
    std::vector<uint8_t> got(want.size());
    if (hipMemcpy(got.data(), base, got.size(), hipMemcpyDeviceToHost) != hipSuccess) return "copy-back failed";
    const std::string m = firstMismatch(got, want, payloadBegin);
    return m.empty() ? m : std::string(what) + " " + m;
  }

  void allRoots(std::initializer_list<size_t> sizes, bool inPlace, int expectedAlgo) {
    for (size_t bytes : sizes) {
      for (int root = 0; root < nRanks_; ++root) {
        broadcastAndCheck({bytes, root, inPlace, 0, 0}, expectedAlgo);
        if (HasFatalFailure() || IsSkipped()) return;
      }
    }
  }

  // Back-to-back launches on one comm, root rotating, each checked before the next.
  void repeated(size_t bytes, int iterations, int expectedAlgo) {
    for (int it = 0; it < iterations; ++it) {
      broadcastAndCheck({bytes, it % nRanks_, it % 2 == 1, 0, 0}, expectedAlgo);
      if (HasFatalFailure() || IsSkipped()) return;
    }
  }

  // Value of this rank's epoch cells; the stream must be idle.
  uint32_t currentEpoch() {
    uint32_t e = 0;
    if (hipMemcpy(&e, getActiveCommunicator()->ddaLLEpochDev, sizeof(e), hipMemcpyDeviceToHost) != hipSuccess) return 0;
    return e;
  }

  void unaligned(std::initializer_list<size_t> sizes, const std::pair<size_t, size_t>* offsets, size_t nOffsets,
                 int expectedAlgo) {
    int k = 0;
    for (size_t bytes : sizes) {
      for (size_t o = 0; o < nOffsets; ++o, ++k) {
        broadcastAndCheck({bytes, k % nRanks_, false, offsets[o].first, offsets[o].second}, expectedAlgo);
        if (HasFatalFailure() || IsSkipped()) return;
        broadcastAndCheck({bytes, (k + 1) % nRanks_, true, 0, offsets[o].second}, expectedAlgo);
        if (HasFatalFailure() || IsSkipped()) return;
      }
    }
  }
};

class DdaMPI_BroadcastLL : public DdaBroadcastMPITest {};

// Every root, every LL size up to the cap, separate buffers.
TEST_F(DdaMPI_BroadcastLL, AllRootsOutOfPlace) {
  allRoots({16, 1024, kLLMultiChunk, 64 * 1024, kLLCap}, false, RCCL_DDA_FABRIC_LL);
}

// Every root, every LL size up to the cap, sendbuff == recvbuff.
TEST_F(DdaMPI_BroadcastLL, AllRootsInPlace) {
  allRoots({16, 1024, kLLMultiChunk, 64 * 1024, kLLCap}, true, RCCL_DDA_FABRIC_LL);
}

// Odd then even run of launches: both banks, each start token, a fresh payload every call.
TEST_F(DdaMPI_BroadcastLL, RepeatedLaunches) {
  for (size_t bytes : {size_t{16}, kLLMultiChunk, kLLCap}) {
    repeated(bytes, 5, RCCL_DDA_FABRIC_LL);
    if (HasFatalFailure() || IsSkipped()) return;
    repeated(bytes, 4, RCCL_DDA_FABRIC_LL);
    if (HasFatalFailure() || IsSkipped()) return;
  }
}

// Buffers off 16-byte alignment (aligned path) and off 4-byte alignment (kAligned=false).
TEST_F(DdaMPI_BroadcastLL, UnalignedBuffers) {
  unaligned({16, kLLMultiChunk, 64 * 1024}, kLLOffsets, std::size(kLLOffsets), RCCL_DDA_FABRIC_LL);
}

// Seven launches with no sync between them: ranks run ahead into the reused bank and the start-token wait.
TEST_F(DdaMPI_BroadcastLL, BackToBackNoSync) {
  const size_t sizes[7] = {16, kLLMultiChunk, 64 * 1024, kLLCap, 1024, kLLMultiChunk, 16};
  backToBackRounds(sizes, RCCL_DDA_FABRIC_LL);
}

// ---- DDA IPC two-phase Broadcast (scatter + all-gather), window kBcIpcMin-kBcIpcMax ----

// Whole granules (1/8 slices of whole 16 B units) inside the window; 1 MiB + 1152 B leaves a partial grid.
constexpr size_t kBcIpcOdd = 1024 * 1024 + 1152;
constexpr size_t kBcIpcMid = 2 * 1024 * 1024;
// The two-phase kernel's largest grid (the IPC all-gather grid at its cap).
constexpr int kBcIpcMaxGrid = 24;

class DdaMPI_BroadcastIpc2Phase : public DdaMPI_BroadcastLL {
 protected:
  // The suite's sizes: smallest, odd (partial last unit of work), middle and largest.
  struct Sizes {
    size_t min, odd, mid, max;
  };
  virtual Sizes sizes() const {
    return {kBcIpcMin, kBcIpcOdd, kBcIpcMid, kBcIpcMax};
  }
  bool runsOverIpc() const override {
    return true;
  }
  bool requiresIpc() const override {
    return true;
  }

  void allRootsCase(bool inPlace) {
    const Sizes z = sizes();
    allRoots({z.min, z.odd, z.mid, z.max}, inPlace, RCCL_DDA_IPC);
  }
  void unalignedCase() {
    unaligned({sizes().min, sizes().odd}, kLLOffsets, std::size(kLLOffsets), RCCL_DDA_IPC);
  }
  void backToBackCase() {
    const Sizes z = sizes();
    const size_t steps[7] = {z.min, z.odd, z.max, z.mid, z.odd, z.min, z.max};
    backToBackRounds(steps, RCCL_DDA_IPC);
  }
};

// Every root, separate buffers, so the root's local copy is checked too.
TEST_F(DdaMPI_BroadcastIpc2Phase, AllRootsOutOfPlace) {
  allRootsCase(false);
}

// Every root, sendbuff == recvbuff.
TEST_F(DdaMPI_BroadcastIpc2Phase, AllRootsInPlace) {
  allRootsCase(true);
}

// Back-to-back launches on one comm, root rotating: each reuses the scratch the previous one read.
TEST_F(DdaMPI_BroadcastIpc2Phase, RepeatedLaunches) {
  repeated(sizes().odd, 9, RCCL_DDA_IPC);
}

// User buffers off 16-byte alignment take the unaligned variant on that rank only.
TEST_F(DdaMPI_BroadcastIpc2Phase, UnalignedBuffers) {
  unalignedCase();
}

// Seven two-phase launches with no sync between them: a rank runs ahead into scratch its peers may still read.
TEST_F(DdaMPI_BroadcastIpc2Phase, BackToBackNoSync) {
  backToBackCase();
}

// Two-phase and the Simple one-shot (up to 256 KiB) interleaved with no sync between launches, with the hand-off
// from the one-shot cap to the window.
TEST_F(DdaMPI_BroadcastIpc2Phase, BackToBackNoSyncWithOneShot) {
  const std::pair<size_t, int> steps[7] = {{16, RCCL_DDA_IPC},        {kBcIpcOdd, RCCL_DDA_IPC},
                                           {64 * 1024, RCCL_DDA_IPC}, {kBcIpcMax, RCCL_DDA_IPC},
                                           {kLLCap, RCCL_DDA_IPC},    {kBcIpcMin, RCCL_DDA_IPC},
                                           {16, RCCL_DDA_IPC}};
  backToBackRounds(steps);
}

// ---- DDA IPC pipelined Broadcast, kBcPipeMin-kBcPipeMax; two-phase keeps kBcIpcMin up to it ----

// 2 MiB is one chunk with a partial and an empty sub-slice; 5 MiB + 1152 B ends in a partial chunk; 64 MiB is 8 chunks.
constexpr size_t kBcPipeOdd = 5 * 1024 * 1024 + 1152;
constexpr size_t kBcPipeMid = 16 * 1024 * 1024;
// A last chunk of one 128 B granule (two chunks of 7 x 384 KiB first), and the gfx950 table's first pipelined size.
constexpr size_t kBcPipeTinyTail = 2 * 7 * 384 * 1024 + 128;
constexpr size_t kBcPipeGfx950Min = 8 * 1024 * 1024 + 128;

// Every IPC call also checks the grid it reports, so each data case names the kernel it validated.
class DdaMPI_BroadcastIpcPipe : public DdaMPI_BroadcastIpc2Phase {
 protected:
  Sizes sizes() const override {
    return {kBcPipeMin, kBcPipeOdd, kBcPipeMid, kBcPipeMax};
  }
  size_t bcIpcMax() const override {
    return kBcPipeMax;
  }
  size_t bcPipeMin() const override {
    return kBcPipeMin;
  }
  int expectedIpcChannels(size_t bytes) const override {
    return bytes >= kBcPipeMin ? static_cast<int>(kDdaBcIpcPipeBlocks) : -1;
  }
};

// The pipelined grid from kBcPipeMin up, the two-phase all-gather grid below it.
TEST_F(DdaMPI_BroadcastIpcPipe, GridFollowsPipeMin) {
  const std::pair<size_t, int> cases[] = {{kBcPipeMin - kDdaBcIpcGranuleBytes, kBcIpcMaxGrid},
                                          {kBcPipeMin, static_cast<int>(kDdaBcIpcPipeBlocks)},
                                          {kBcPipeMax, static_cast<int>(kDdaBcIpcPipeBlocks)}};
  for (const auto& [bytes, grid] : cases) {
    int algo = -1, protocol = -1, channels = -1;
    EXPECT_EQ(ncclSuccess, rcclGetCollImplInfo(getActiveCommunicator(), ncclFuncBroadcast, bytes, ncclInt8, ncclSum,
                                               nullptr, nullptr, /*graphCapturing=*/0, &algo, &protocol, &channels));
    EXPECT_EQ(algo, RCCL_DDA_IPC) << bytes;
    EXPECT_EQ(channels, grid) << bytes;
  }
}

// Every root, separate buffers, plus the smallest tail chunk and the gfx950 table's first pipelined size.
TEST_F(DdaMPI_BroadcastIpcPipe, AllRootsOutOfPlace) {
  allRootsCase(false);
  if (HasFatalFailure() || IsSkipped()) {
    return;
  }
  allRoots({kBcPipeTinyTail, kBcPipeGfx950Min}, false, RCCL_DDA_IPC);
}

TEST_F(DdaMPI_BroadcastIpcPipe, AllRootsInPlace) {
  allRootsCase(true);
}

TEST_F(DdaMPI_BroadcastIpcPipe, RepeatedLaunches) {
  repeated(sizes().odd, 9, RCCL_DDA_IPC);
}

TEST_F(DdaMPI_BroadcastIpcPipe, UnalignedBuffers) {
  unalignedCase();
}

TEST_F(DdaMPI_BroadcastIpcPipe, BackToBackNoSync) {
  backToBackCase();
}

// Pipelined, two-phase and the Simple one-shot interleaved with no sync: the IPC kernels share the scratch and the
// barrier epochs.
TEST_F(DdaMPI_BroadcastIpcPipe, BackToBackNoSyncWithTwoPhaseAndOneShot) {
  const std::pair<size_t, int> steps[7] = {{16, RCCL_DDA_IPC},
                                           {kBcPipeOdd, RCCL_DDA_IPC},
                                           {kBcIpcOdd, RCCL_DDA_IPC},
                                           {kBcPipeMin, RCCL_DDA_IPC},
                                           {kBcPipeMin - kDdaBcIpcGranuleBytes, RCCL_DDA_IPC},
                                           {kLLCap, RCCL_DDA_IPC},
                                           {kBcPipeMax, RCCL_DDA_IPC}};
  backToBackRounds(steps);
}

// ---- DDA fabric Broadcast LL128 one-shot ----

class DdaMPI_BroadcastLL128 : public DdaBroadcastMPITest {
 protected:
  std::vector<std::pair<const char*, std::string>> ddaEnv() const override {
    // Suppress LL so LL128 is chosen for sizes well below the LL cap.
    return {{"RCCL_DDA_BC", "1"},
            {"RCCL_DDA_LL_THRESHOLD", "0"},
            {"RCCL_DDA_LL128_THRESHOLD", std::to_string(kLL128Cap)}};
  }
  std::string configMismatch() override {
    ncclComm* comm = getActiveCommunicator();
    if (rcclParamDdaBc() <= 0) return "RCCL_DDA_BC is not on in this process";
    if (rcclDdaLLThreshold(comm, ncclFuncBroadcast) != 0) return "RCCL_DDA_LL_THRESHOLD is not 0";
    if (rcclDdaLL128Threshold(comm, ncclFuncBroadcast) != kLL128Cap)
      return "Broadcast LL128 cap is not kLL128Cap";
    return {};
  }
};

// Every root, partial and whole last slices, separate buffers.
TEST_F(DdaMPI_BroadcastLL128, AllRootsOutOfPlace) {
  allRoots({kLL128PartialSlice, kLL128Mid, kLL128WholeSlices}, false, RCCL_DDA_FABRIC_LL128);
}

// Every root, partial and whole last slices, sendbuff == recvbuff.
TEST_F(DdaMPI_BroadcastLL128, AllRootsInPlace) {
  allRoots({kLL128PartialSlice, kLL128Mid, kLL128WholeSlices}, true, RCCL_DDA_FABRIC_LL128);
}

// Odd then even run of launches: both banks, each start token, a fresh payload every call.
TEST_F(DdaMPI_BroadcastLL128, RepeatedLaunches) {
  for (size_t bytes : {kLL128PartialSlice, kLL128Mid}) {
    repeated(bytes, 5, RCCL_DDA_FABRIC_LL128);
    if (HasFatalFailure() || IsSkipped()) return;
    repeated(bytes, 4, RCCL_DDA_FABRIC_LL128);
    if (HasFatalFailure() || IsSkipped()) return;
  }
}

// Buffers off 16-byte alignment (kAligned=false).
TEST_F(DdaMPI_BroadcastLL128, UnalignedBuffers) {
  unaligned({kLL128PartialSlice, kLL128Mid}, kLL128Offsets, std::size(kLL128Offsets), RCCL_DDA_FABRIC_LL128);
}

// Seven launches with no sync between them: ranks run ahead into the reused bank and the start-token wait.
TEST_F(DdaMPI_BroadcastLL128, BackToBackNoSync) {
  const size_t sizes[7] = {kLL128PartialSlice, kLL128Mid, kLL128WholeSlices, kLL128Mid,
                           kLL128PartialSlice, kLL128WholeSlices, kLL128Mid};
  backToBackRounds(sizes, RCCL_DDA_FABRIC_LL128);
}

// ---- DDA fabric Broadcast LL128 two-shot ----
//
// Environment set by standard_env_dda_bc_ll128_two_shot in test_categories_mpi.yaml:
//   RCCL_DDA_BC=1                      -- opt-in to DDA Broadcast
//   RCCL_DDA_LL_THRESHOLD=0            -- suppress LL tier so LL128 is chosen
//   RCCL_DDA_LL128_THRESHOLD=<cap>     -- cap LL128 tier (kLL128TwoShotCap bytes)
//   RCCL_DDA_LL128_BC_FANOUT=1         -- exercise the two-shot fan-out path

class DdaMPI_BroadcastLL128TwoShot : public DdaBroadcastMPITest {
 protected:
  std::vector<std::pair<const char*, std::string>> ddaEnv() const override {
    return {
      {"RCCL_DDA_BC", "1"},
      {"RCCL_DDA_LL_THRESHOLD", "0"},
      {"RCCL_DDA_LL128_THRESHOLD", std::to_string(kLL128TwoShotCap)},
      {"RCCL_DDA_LL128_BC_FANOUT", "1"},
    };
  }

  std::string configMismatch() override {
    ncclComm* comm = getActiveCommunicator();
    if (rcclParamDdaBc() <= 0) return "RCCL_DDA_BC is not on in this process";
    if (rcclDdaLLThreshold(comm, ncclFuncBroadcast) != 0)
      return "RCCL_DDA_LL_THRESHOLD is not 0; LL tier is not suppressed";
    if (rcclDdaLL128Threshold(comm, ncclFuncBroadcast) != kLL128TwoShotCap)
      return "Broadcast LL128 cap is not kLL128TwoShotCap; check RCCL_DDA_LL128_THRESHOLD";
    return {};
  }
};

TEST_F(DdaMPI_BroadcastLL128TwoShot, AllRootsOutOfPlace) {
  allRoots({kLL128TwoShotMin, kLL128TwoShotMultiChunk, kLL128TwoShotMid, kLL128TwoShotCap}, false, RCCL_DDA_FABRIC_LL128);
}

TEST_F(DdaMPI_BroadcastLL128TwoShot, AllRootsInPlace) {
  allRoots({kLL128TwoShotMin, kLL128TwoShotMultiChunk, kLL128TwoShotMid, kLL128TwoShotCap}, true, RCCL_DDA_FABRIC_LL128);
}

// Partial last chunk: kLL128TwoShotMultiChunk exercises the tail-slice handling in the
// two-shot tiling where the last chunk is not a full set of slices.
TEST_F(DdaMPI_BroadcastLL128TwoShot, PartialLastChunk) {
  for (int root = 0; root < nRanks_; ++root) {
    broadcastAndCheck({kLL128TwoShotMultiChunk, root, false, 0, 0}, RCCL_DDA_FABRIC_LL128);
    if (HasFatalFailure() || IsSkipped()) return;
    broadcastAndCheck({kLL128TwoShotMultiChunk, root, true, 0, 0}, RCCL_DDA_FABRIC_LL128);
    if (HasFatalFailure() || IsSkipped()) return;
  }
}

// Back-to-back launches: exercises bank alternation and start-token reuse with RCCL_DDA_LL128_BC_FANOUT=1.
TEST_F(DdaMPI_BroadcastLL128TwoShot, BackToBackNoSync) {
  const size_t sizes[7] = {kLL128TwoShotMin, kLL128TwoShotMultiChunk, kLL128TwoShotMid, kLL128TwoShotCap,
                           kLL128TwoShotMultiChunk, kLL128TwoShotMin, kLL128TwoShotMid};
  backToBackRounds(sizes, RCCL_DDA_FABRIC_LL128);
}

// ---- DDA fabric Broadcast LL128 two-shot, default fan-out ----
//
// Environment set by standard_env_dda_bc_ll128_default_fanout in test_categories_mpi.yaml:
//   (no RCCL_DDA_LL128_BC_FANOUT)      -- exercises the default flat scatter path

class DdaMPI_BroadcastLL128DefaultFanOut : public DdaMPI_BroadcastLL128TwoShot {
 protected:
  std::vector<std::pair<const char*, std::string>> ddaEnv() const override {
    return {
      {"RCCL_DDA_BC", "1"},
      {"RCCL_DDA_LL_THRESHOLD", "0"},
      {"RCCL_DDA_LL128_THRESHOLD", std::to_string(kLL128TwoShotCap)},
    };
  }
};

TEST_F(DdaMPI_BroadcastLL128DefaultFanOut, AllRootsOutOfPlace) {
  allRoots({kLL128TwoShotMin, kLL128TwoShotMultiChunk, kLL128TwoShotMid, kLL128TwoShotCap}, false, RCCL_DDA_FABRIC_LL128);
}

TEST_F(DdaMPI_BroadcastLL128DefaultFanOut, AllRootsInPlace) {
  allRoots({kLL128TwoShotMin, kLL128TwoShotMultiChunk, kLL128TwoShotMid, kLL128TwoShotCap}, true, RCCL_DDA_FABRIC_LL128);
}

TEST_F(DdaMPI_BroadcastLL128DefaultFanOut, PartialLastChunk) {
  for (int root = 0; root < nRanks_; ++root) {
    broadcastAndCheck({kLL128TwoShotMultiChunk, root, false, 0, 0}, RCCL_DDA_FABRIC_LL128);
    if (HasFatalFailure() || IsSkipped()) return;
    broadcastAndCheck({kLL128TwoShotMultiChunk, root, true, 0, 0}, RCCL_DDA_FABRIC_LL128);
    if (HasFatalFailure() || IsSkipped()) return;
  }
}

TEST_F(DdaMPI_BroadcastLL128DefaultFanOut, BackToBackNoSync) {
  const size_t sizes[7] = {kLL128TwoShotMin, kLL128TwoShotMultiChunk, kLL128TwoShotMid, kLL128TwoShotCap,
                           kLL128TwoShotMultiChunk, kLL128TwoShotMin, kLL128TwoShotMid};
  backToBackRounds(sizes, RCCL_DDA_FABRIC_LL128);
}

class DdaMPI_BroadcastTransition : public DdaBroadcastMPITest {};

// LL, LL128 two-shot, LL on one comm, twice over: each protocol reads the scratch the other just wrote.
TEST_F(DdaMPI_BroadcastTransition, LLThenLL128ThenLL) {
  const std::pair<size_t, int> steps[] = {{kLLMultiChunk, RCCL_DDA_FABRIC_LL},
                                          {kLL128TwoShotMin, RCCL_DDA_FABRIC_LL128},
                                          {64 * 1024, RCCL_DDA_FABRIC_LL},
                                          {kLL128TwoShotMid, RCCL_DDA_FABRIC_LL128},
                                          {kLLCap, RCCL_DDA_FABRIC_LL}};
  int k = 0;
  for (int round = 0; round < 2; ++round) {
    for (const auto& [bytes, algo] : steps) {
      broadcastAndCheck({bytes, k % nRanks_, k % 2 == 1, 0, 0}, algo);
      if (HasFatalFailure() || IsSkipped()) return;
      ++k;
    }
  }
}

// LL and LL128 two-shot interleaved with no sync between launches.
TEST_F(DdaMPI_BroadcastTransition, BackToBackNoSync) {
  const std::pair<size_t, int> steps[7] = {{kLLMultiChunk, RCCL_DDA_FABRIC_LL},
                                           {kLL128TwoShotMin, RCCL_DDA_FABRIC_LL128},
                                           {64 * 1024, RCCL_DDA_FABRIC_LL},
                                           {kLL128TwoShotMid, RCCL_DDA_FABRIC_LL128},
                                           {kLLCap, RCCL_DDA_FABRIC_LL},
                                           {kLL128TwoShotCap, RCCL_DDA_FABRIC_LL128},
                                           {16, RCCL_DDA_FABRIC_LL}};
  backToBackRounds(steps);
}

// Stale flags: an LL128 two-shot call carries, in every 32-bit word, the flag of the LL call two launches
// later in the same bank, so its leftovers would pass that call's line polls. The LL root enqueues late,
// so non-roots poll the leftovers first; only the LL128 receivers clearing what they consumed keeps the LL
// data correct.
TEST_F(DdaMPI_BroadcastTransition, LL128LeftoversDoNotPassLLPoll) {
  for (int round = 0; round < 3; ++round) {
    const int root = round % nRanks_;
    const uint32_t epoch = currentEpoch();
    uint32_t lo = epoch, hi = epoch;
    MPI_Allreduce(MPI_IN_PLACE, &lo, 1, MPI_UINT32_T, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &hi, 1, MPI_UINT32_T, MPI_MAX, MPI_COMM_WORLD);
    ASSERT_MPI_EQ(lo, hi);
    // Flags: LL128 two-shot epoch+1, filler epoch+2 (other bank), target LL epoch+3 (the LL128 bank).
    broadcastAndCheck({kLL128TwoShotMin, root, false, 0, 0, epoch + 3}, RCCL_DDA_FABRIC_LL128);
    if (HasFatalFailure() || IsSkipped()) return;
    broadcastAndCheck({16, root, false, 0, 0}, RCCL_DDA_FABRIC_LL);
    if (HasFatalFailure() || IsSkipped()) return;
    backToBack({{{kLLCap, root, false, 0, 0}, RCCL_DDA_FABRIC_LL}}, [root](size_t) { return root; }, kLateRootDelay);
    if (HasFatalFailure() || IsSkipped()) return;
    ASSERT_MPI_EQ(currentEpoch(), epoch + 3);
  }
}

// ---- DDA Simple Broadcast over IPC (gfx942 / gfx950, 8 ranks on one node) ----

class DdaMPI_BroadcastIpc : public DdaBroadcastMPITest {
 protected:
  // The table defaults: no env.
  std::vector<std::pair<const char*, std::string>> ddaEnv() const override {
    return {};
  }

  std::string configMismatch() override {
    if (rcclParamDdaBc() == 0) {
      return "RCCL_DDA_BC=0 in this process";
    }
    if (rcclDdaVmmThreshold(getActiveCommunicator(), ncclFuncBroadcast) != kIpcCap) {
      return "Broadcast IPC cap is not the table's 256 KiB";
    }
    return {};
  }

  bool runsOverIpc() const override {
    return true;
  }
};

// One block of 64 to 512 threads (16 B to 8 KiB), 2 to 8 blocks (16 KiB to 256 KiB), every root, separate buffers.
TEST_F(DdaMPI_BroadcastIpc, AllRootsOutOfPlace) {
  allRoots({16, 1024, 4096, 16384, 64 * 1024, 128 * 1024, 192 * 1024, kIpcCap}, false, RCCL_DDA_IPC);
}

TEST_F(DdaMPI_BroadcastIpc, AllRootsInPlace) {
  allRoots({16, 1024, 4096, 16384, 64 * 1024, 128 * 1024, 192 * 1024, kIpcCap}, true, RCCL_DDA_IPC);
}

// Every API type takes the same byte path: whole 16 B lines run DDA, roots 0 and 3, both places.
TEST_F(DdaMPI_BroadcastIpc, Datatypes) {
  for (ncclDataType_t dtype : {ncclInt8, ncclFloat16, ncclBfloat16, ncclFloat32}) {
    for (size_t bytes : {size_t{1024}, size_t{64 * 1024}, kIpcCap}) {
      for (int root : {0, 3 % nRanks_}) {
        for (bool inPlace : {false, true}) {
          broadcastAndCheck({bytes, root, inPlace, 0, 0, 0, dtype}, RCCL_DDA_IPC);
          if (HasFatalFailure() || IsSkipped()) {
            return;
          }
        }
      }
    }
  }
}

// Messages that are not whole 16 B lines, and one line past the cap, take the ring; the guard bytes past recvbuff
// stay untouched on every rank.
TEST_F(DdaMPI_BroadcastIpc, PartialLinesTakeRing) {
  const std::pair<size_t, ncclDataType_t> cases[] = {{7, ncclInt8},         {1000, ncclInt8},
                                                     {4097, ncclInt8},      {2002, ncclFloat16},
                                                     {4100, ncclFloat32},   {kIpcCap + 16, ncclInt8}};
  int k = 0;
  for (const auto& [bytes, dtype] : cases) {
    for (bool inPlace : {false, true}) {
      broadcastAndCheck({bytes, k++ % nRanks_, inPlace, 0, 0, 0, dtype}, kNativeAlgo);
      if (HasFatalFailure() || IsSkipped()) {
        return;
      }
    }
  }
}

// Whole lines on buffers off 16-byte alignment run the bytewise DDA instance; payload and guards stay exact.
TEST_F(DdaMPI_BroadcastIpc, UnalignedBuffers) {
  unaligned({16, 4112, 64 * 1024, kIpcCap}, kLLOffsets, std::size(kLLOffsets), RCCL_DDA_IPC);
}

// Alternating staging banks, a fresh payload every call.
TEST_F(DdaMPI_BroadcastIpc, RepeatedLaunches) {
  for (size_t bytes : {size_t{16}, size_t{16384}, kIpcCap}) {
    repeated(bytes, 5, RCCL_DDA_IPC);
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    repeated(bytes, 4, RCCL_DDA_IPC);
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
  }
}

// Seven launches with no sync between them, grids of 1 to 8 blocks: a slow rank holds the others in the barrier.
TEST_F(DdaMPI_BroadcastIpc, BackToBackNoSync) {
  const size_t sizes[7] = {16, 128 * 1024, 4112, kIpcCap, 1024, 64 * 1024, 16};
  backToBackRounds(sizes, RCCL_DDA_IPC);
}

// Broadcasts of other sizes and roots and an AllReduce captured in one graph, replayed with new data each time.
TEST_F(DdaMPI_BroadcastIpc, GraphReplays) {
  const Call calls[] = {{16384, 0, false, 0, 0}, {kIpcCap, 3 % nRanks_, true, 0, 0}, {1024, nRanks_ - 1, false, 4, 8},
                        {128 * 1024, 1 % nRanks_, false, 0, 0}};
  std::vector<std::unique_ptr<Launch>> ls;
  for (const Call& c : calls) {
    ls.push_back(std::make_unique<Launch>());
    prepare(*ls.back(), c, RCCL_DDA_IPC);
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    expectAlgo(c.bytes, ls.back()->buf.send(), ls.back()->buf.recv(), RCCL_DDA_IPC, c.dtype, /*capturing=*/1);
  }
  constexpr size_t kArCount = 4096;
  void* arBuf = nullptr;
  ASSERT_MPI_EQ(hipSuccess, hipMalloc(&arBuf, kArCount * sizeof(float)));
  auto arGuard = makeScopeGuard([&]() { (void)hipFree(arBuf); });
  ASSERT_MPI_TRUE(!HasFailure());

  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  auto graphGuard = makeScopeGuard([&]() {
    if (exec != nullptr) {
      (void)hipGraphExecDestroy(exec);
    }
    if (graph != nullptr) {
      (void)hipGraphDestroy(graph);
    }
  });
  ASSERT_MPI_EQ(hipSuccess, hipStreamBeginCapture(getActiveStream(), hipStreamCaptureModeThreadLocal));
  ncclResult_t res = ncclSuccess;
  for (size_t j = 0; j < ls.size(); ++j) {
    res = res == ncclSuccess ? enqueue(*ls[j]) : res;
    if (j == 1) {
      res = res == ncclSuccess ? ncclAllReduce(arBuf, arBuf, kArCount, ncclFloat32, ncclSum, getActiveCommunicator(),
                                               getActiveStream()) :
                                 res;
    }
  }
  const hipError_t ended = hipStreamEndCapture(getActiveStream(), &graph);
  ASSERT_MPI_EQ(ncclSuccess, res);
  ASSERT_MPI_EQ(hipSuccess, ended);
  ASSERT_MPI_EQ(hipSuccess, hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

  for (int replay = 0; replay < 24; ++replay) {
    for (auto& l : ls) {
      refill(*l);
      if (HasFatalFailure()) {
        return;
      }
    }
    const float mine = static_cast<float>((rank_ + 1) * (replay + 1));
    ASSERT_MPI_EQ(hipSuccess, initializeBufferWithPattern<float>(arBuf, kArCount, [=](size_t) { return mine; }));
    ASSERT_MPI_EQ(hipSuccess, hipGraphLaunch(exec, getActiveStream()));
    drain();
    bool ok = true;
    for (const auto& l : ls) {
      const std::string err = verify(*l);
      if (!err.empty()) {
        ADD_FAILURE() << "replay " << replay << ": " << err;
      }
      ok = ok && err.empty();
    }
    const float want = static_cast<float>(nRanks_ * (nRanks_ + 1) / 2 * (replay + 1));
    size_t bad = 0;
    float w = 0, g = 0;
    const bool arOk = verifyBufferData<float>(arBuf, kArCount, [=](size_t) { return want; }, 0, 0.0, &bad, &w, &g);
    EXPECT_TRUE(arOk) << "Rank " << rank_ << " replay " << replay << ": AllReduce[" << bad << "] = " << g
                      << ", expected " << w;
    ASSERT_MPI_TRUE(ok && arOk);
  }
}

#endif  // MPI_TESTS_ENABLED
