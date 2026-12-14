/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// No HIP driver captures hipMemcpyBatchAsync, so captured host RMA to an LSA
// peer keeps a memcpy node per copy in each NCCL_CE_BATCH_CAPTURE_ENABLE arm.

#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include "common/GpuCountProbe.hpp"
#include "common/IsolatedChildSkip.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "nccl_device/host.h"

namespace RcclUnitTesting {
namespace {

constexpr int kRanks = 2;
constexpr size_t kBytes = size_t{1} << 20;
constexpr int kReplays = 5;
constexpr int kEagerSeed = 1;
constexpr int kFirstReplaySeed = 100;
constexpr int kTimeoutSeconds = 120;
constexpr char kSkipFileEnv[] = "RCCL_UT_CE_BATCH_CAPTURE_SKIP_FILE";

// Each rank puts with a signal to its right neighbour, then waits for one
// signal from its left neighbour.
constexpr int kPutsPerRank = 1;
constexpr int kSignalsWaitedPerRank = 1;
// Per-op path, one memcpy node per CE copy: a captured put copies its data
// and its signal, and a captured wait acks the sender once per signal.
constexpr int kExpectedMemcpyNodes =
    kPutsPerRank * 2 + kSignalsWaitedPerRank;

// Holds the per-rank threads at a phase boundary until all have arrived.
class PhaseBarrier {
 public:
  explicit PhaseBarrier(int count) : count_(count) {}

  void RequestStop() {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_requested_ = true;
  }

  // Returns whether any rank asked to stop before the last one arrived, so
  // every rank of one boundary gets the same answer.
  bool Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    const int generation = generation_;
    if (++arrived_ == count_) {
      arrived_ = 0;
      stop_latched_ = stop_requested_;
      ++generation_;
      cv_.notify_all();
      return stop_latched_;
    }
    cv_.wait(lock, [&] { return generation != generation_; });
    return stop_latched_;
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  const int count_;
  int arrived_ = 0;
  int generation_ = 0;
  bool stop_requested_ = false;
  bool stop_latched_ = false;
};

// State the rank threads share. Any rank that fails or skips asks the barrier
// to stop, and every rank leaves at the next phase boundary.
struct SharedState {
  ncclUniqueId id = {};
  PhaseBarrier barrier{kRanks};
  std::mutex skip_mutex;
  std::string skip_reason;
  int memcpy_nodes[kRanks] = {-1, -1};
  int replays_checked[kRanks] = {0, 0};
};

struct RankState {
  int rank = -1;
  ncclComm_t comm = nullptr;
  hipStream_t stream = nullptr;
  // [0, kBytes) is the put source; [kBytes, 2 * kBytes) receives the put of
  // the left neighbour.
  uint8_t* buf = nullptr;
  ncclWindow_t win = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
};

bool HipOk(SharedState& shared, hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  ADD_FAILURE() << what << ": " << hipGetErrorString(err);
  shared.barrier.RequestStop();
  return false;
}

bool NcclOk(SharedState& shared, ncclResult_t res, const char* what) {
  if (res == ncclSuccess) {
    return true;
  }
  ADD_FAILURE() << what << ": " << ncclGetErrorString(res);
  shared.barrier.RequestStop();
  return false;
}

void HandSkip(SharedState& shared, const std::string& reason) {
  std::lock_guard<std::mutex> lock(shared.skip_mutex);
  if (shared.skip_reason.empty()) {
    shared.skip_reason = reason;
  }
  shared.barrier.RequestStop();
}

// Ends a phase; returns whether every rank may go on to the next one.
bool EndPhase(SharedState& shared) {
  return !shared.barrier.Wait();
}

int LeftOf(int rank) {
  return (rank + kRanks - 1) % kRanks;
}

int RightOf(int rank) {
  return (rank + 1) % kRanks;
}

uint8_t PatternByte(int rank, int seed, size_t i) {
  return static_cast<uint8_t>((i * 131 + rank * 17 + seed) & 0xff);
}

// Writes this rank's source pattern for seed and clears its receive half.
bool Refill(SharedState& shared, RankState& r, int seed) {
  std::vector<uint8_t> host(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    host[i] = PatternByte(r.rank, seed, i);
  }
  return HipOk(shared,
               hipMemcpy(r.buf, host.data(), kBytes, hipMemcpyHostToDevice),
               "hipMemcpy source") &&
         HipOk(shared, hipMemset(r.buf + kBytes, 0, kBytes),
               "hipMemset receive") &&
         HipOk(shared, hipDeviceSynchronize(), "hipDeviceSynchronize");
}

// Checks the receive half holds the left neighbour's pattern for seed.
bool CheckReceived(SharedState& shared, RankState& r, int seed,
                   const std::string& what) {
  if (!HipOk(shared, hipStreamSynchronize(r.stream), "hipStreamSynchronize")) {
    return false;
  }
  std::vector<uint8_t> got(kBytes);
  if (!HipOk(shared,
             hipMemcpy(got.data(), r.buf + kBytes, kBytes,
                       hipMemcpyDeviceToHost),
             "hipMemcpy receive")) {
    return false;
  }
  const int from = LeftOf(r.rank);
  for (size_t i = 0; i < kBytes; ++i) {
    const uint8_t want = PatternByte(from, seed, i);
    if (got[i] != want) {
      ADD_FAILURE() << what << ": rank " << r.rank << " byte " << i
                    << " is " << int{got[i]} << ", want " << int{want};
      shared.barrier.RequestStop();
      return false;
    }
  }
  return true;
}

bool IssuePutAndWait(SharedState& shared, RankState& r) {
  ncclWaitSignalDesc_t desc = {kSignalsWaitedPerRank, LeftOf(r.rank), 0, 0};
  return NcclOk(shared,
                ncclPutSignal(r.buf, kBytes, ncclUint8, RightOf(r.rank), r.win,
                              kBytes, 0, 0, 0, r.comm, r.stream),
                "ncclPutSignal") &&
         NcclOk(shared, ncclWaitSignal(1, &desc, r.comm, r.stream),
                "ncclWaitSignal");
}

int CountMemcpyNodes(SharedState& shared, hipGraph_t graph) {
  size_t count = 0;
  if (!HipOk(shared, hipGraphGetNodes(graph, nullptr, &count),
             "hipGraphGetNodes")) {
    return -1;
  }
  std::vector<hipGraphNode_t> nodes(count);
  if (!HipOk(shared, hipGraphGetNodes(graph, nodes.data(), &count),
             "hipGraphGetNodes")) {
    return -1;
  }
  int memcpy_nodes = 0;
  for (hipGraphNode_t node : nodes) {
    hipGraphNodeType type;
    if (!HipOk(shared, hipGraphNodeGetType(node, &type),
               "hipGraphNodeGetType")) {
      return -1;
    }
    if (type == hipGraphNodeTypeMemcpy) {
      ++memcpy_nodes;
    }
  }
  return memcpy_nodes;
}

// Why this comm cannot reach the CE RMA path, or "" when it can.
std::string CeRmaUnsupportedReason(SharedState& shared, ncclComm_t comm) {
  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  if (!NcclOk(shared, ncclCommQueryProperties(comm, &props),
              "ncclCommQueryProperties")) {
    return "";
  }
  if (!props.deviceApiSupport) {
    return "no symmetric memory support (cuMem), so no CE RMA";
  }
  if (!props.hostRmaSupport) {
    return "no host RMA support on this communicator";
  }
  if (props.nLsaTeams != 1) {
    return "the GPUs are not one LSA team, so RMA goes through the proxy";
  }
  return "";
}

// All ranks pass each boundary and stop together at the first one after a
// failure. A rank failing inside a shared call can hold its peer to timeout.
void RunRank(SharedState& shared, int rank) {
  RankState r;
  r.rank = rank;
  bool ok = HipOk(shared, hipSetDevice(rank), "hipSetDevice");
  ok = EndPhase(shared) && ok;
  ok = ok && NcclOk(shared,
                    ncclCommInitRank(&r.comm, kRanks, shared.id, rank),
                    "ncclCommInitRank");

  ok = EndPhase(shared) && ok;
  if (ok) {
    const std::string reason = CeRmaUnsupportedReason(shared, r.comm);
    if (!reason.empty()) {
      HandSkip(shared, reason);
    }
  }

  ok = EndPhase(shared) && ok;
  if (ok) {
    void* raw = nullptr;
    ok = HipOk(shared,
               hipStreamCreateWithFlags(&r.stream, hipStreamNonBlocking),
               "hipStreamCreateWithFlags") &&
         NcclOk(shared, ncclMemAlloc(&raw, 2 * kBytes), "ncclMemAlloc");
    r.buf = static_cast<uint8_t*>(raw);
  }
  ok = EndPhase(shared) && ok;
  ok = ok && NcclOk(shared,
                    ncclCommWindowRegister(r.comm, r.buf, 2 * kBytes, &r.win,
                                           NCCL_WIN_COLL_SYMMETRIC),
                    "ncclCommWindowRegister");
  if (ok && r.win == nullptr) {
    HandSkip(shared, "symmetric window registration was declined");
  }

  // Eager put: the CE RMA path moves data before any capture.
  ok = EndPhase(shared) && ok;
  ok = ok && Refill(shared, r, kEagerSeed);
  ok = EndPhase(shared) && ok;
  ok = ok && IssuePutAndWait(shared, r) &&
       CheckReceived(shared, r, kEagerSeed, "eager put");

  ok = EndPhase(shared) && ok;
  if (ok) {
    ok = HipOk(shared,
               hipStreamBeginCapture(r.stream,
                                     hipStreamCaptureModeThreadLocal),
               "hipStreamBeginCapture");
    // End the capture even when the issue fails, so the stream stays usable.
    const bool issued = ok && IssuePutAndWait(shared, r);
    ok = ok &&
         HipOk(shared, hipStreamEndCapture(r.stream, &r.graph),
               "hipStreamEndCapture") &&
         issued;
    shared.memcpy_nodes[rank] = ok ? CountMemcpyNodes(shared, r.graph) : -1;
    // A graph of another shape hung in replay, so no rank replays it.
    if (ok && shared.memcpy_nodes[rank] != kExpectedMemcpyNodes) {
      shared.barrier.RequestStop();
    }
  }

  ok = EndPhase(shared) && ok;
  ok = ok && HipOk(shared,
                   hipGraphInstantiate(&r.exec, r.graph, nullptr, nullptr, 0),
                   "hipGraphInstantiate");
  for (int replay = 0; replay < kReplays; ++replay) {
    const int seed = kFirstReplaySeed + replay;
    ok = EndPhase(shared) && ok;
    ok = ok && Refill(shared, r, seed);
    // Every rank has refreshed its source and cleared its receive half here.
    ok = EndPhase(shared) && ok;
    if (!ok) {
      break;
    }
    ok = HipOk(shared, hipGraphLaunch(r.exec, r.stream), "hipGraphLaunch") &&
         CheckReceived(shared, r, seed, "replay " + std::to_string(replay));
    if (ok) {
      ++shared.replays_checked[rank];
    }
  }

  if (r.exec != nullptr) {
    (void)hipGraphExecDestroy(r.exec);
  }
  if (r.graph != nullptr) {
    (void)hipGraphDestroy(r.graph);
  }
  if (r.win != nullptr) {
    EXPECT_EQ(ncclCommWindowDeregister(r.comm, r.win), ncclSuccess);
  }
  if (r.buf != nullptr) {
    EXPECT_EQ(ncclMemFree(r.buf), ncclSuccess);
  }
  if (r.stream != nullptr) {
    (void)hipStreamDestroy(r.stream);
  }
  if (r.comm != nullptr) {
    EXPECT_EQ(ncclCommDestroy(r.comm), ncclSuccess);
  }
}

// Body of one isolated child; its arm comes from the environment it was given.
void RunCapturedPutSignal() {
  const char* arm = std::getenv("NCCL_CE_BATCH_CAPTURE_ENABLE");
  int driver_version = 0;
  (void)hipDriverGetVersion(&driver_version);
  std::printf("NCCL_CE_BATCH_CAPTURE_ENABLE=%s hipDriverGetVersion=%d\n",
              arm == nullptr ? "(unset)" : arm, driver_version);

  // The parent saw enough GPUs, so seeing fewer here is a runner fault.
  int gpus = 0;
  ASSERT_EQ(hipGetDeviceCount(&gpus), hipSuccess);
  ASSERT_GE(gpus, kRanks) << "the isolated child sees fewer GPUs than the "
                             "parent";

  SharedState shared;
  ASSERT_EQ(ncclGetUniqueId(&shared.id), ncclSuccess);
  std::vector<std::thread> threads;
  for (int rank = 0; rank < kRanks; ++rank) {
    threads.emplace_back(RunRank, std::ref(shared), rank);
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  if (!shared.skip_reason.empty()) {
    SkipOrHandToParent(kSkipFileEnv, shared.skip_reason);
    return;
  }
  for (int rank = 0; rank < kRanks; ++rank) {
    std::printf("rank %d: %d memcpy nodes, %d replays checked\n", rank,
                shared.memcpy_nodes[rank], shared.replays_checked[rank]);
    EXPECT_EQ(shared.memcpy_nodes[rank], kExpectedMemcpyNodes)
        << "rank " << rank << " captured a CE copy other than per-op "
        << "hipMemcpyAsync";
    EXPECT_EQ(shared.replays_checked[rank], kReplays) << "rank " << rank;
  }
}

ProcessIsolatedTestRunner::TestConfig Arm(const std::string& name,
                                          const char* capture_enable,
                                          const std::string& skip_file) {
  ProcessIsolatedTestRunner::TestConfig config(name, RunCapturedPutSignal);
  config.withEnvironment({{"NCCL_CUMEM_ENABLE", "1"},
                          {"NCCL_WIN_ENABLE", "1"},
                          {"NCCL_IB_DISABLE", "1"},
                          {"NCCL_SOCKET_IFNAME", "lo"},
                          {kSkipFileEnv, skip_file}})
      // A batch-path override would decide the arm instead of the default.
      .clearVariable("RCCL_CE_BATCH_ASYNC_ENABLE")
      .withTimeout(std::chrono::seconds(kTimeoutSeconds))
      .withNumGpus(kRanks);
  if (capture_enable == nullptr) {
    config.clearVariable("NCCL_CE_BATCH_CAPTURE_ENABLE");
  } else {
    config.setVariable("NCCL_CE_BATCH_CAPTURE_ENABLE", capture_enable);
  }
  return config;
}

}  // namespace

// The variable is read once per process, so each arm runs in its own child.
TEST(CeBatchCaptureRma, PutSignalGraphCapturesPerOpCopies) {
  // The child re-enters this body; only the parent decides on the GPU count.
  if (std::getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) == nullptr) {
    const int gpus = gpuCountViaFreshImage();
    if (gpus != kGpuCountProbeFailed && gpus < kRanks) {
      GTEST_SKIP() << "needs " << kRanks << " GPUs; found " << gpus;
    }
  }
  const std::string skip_file =
      "/tmp/rccl_ut_ce_batch_capture_skip_" + std::to_string(getpid());
  std::remove(skip_file.c_str());
  RUN_ISOLATED_TESTS(Arm("CaptureEnableUnset", nullptr, skip_file),
                     Arm("CaptureEnable0", "0", skip_file),
                     Arm("CaptureEnable1", "1", skip_file));
  const std::string reason = TakeHandedSkip(skip_file);
  if (!reason.empty()) {
    GTEST_SKIP() << reason;
  }
}

}  // namespace RcclUnitTesting
