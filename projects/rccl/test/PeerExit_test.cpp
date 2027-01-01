/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ROCM-35914: when a local peer process of a direct P2P communicator exits, every surviving rank must see
// ncclRemoteError from ncclCommGetAsyncError on its own, before any rank aborts. Without that, the survivors of
// an in-flight collective hang while the query keeps reporting ncclSuccess.
//
// A coordinator, forked from the gtest process so that process never initializes HIP, re-execs this binary once
// per rank. The ranks synchronize through marker files in a scratch directory. The coordinator SIGKILLs the last
// rank once the others are ready.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "ProcessIsolatedTestRunner.hpp"
#include "UniqueIdHex.hpp"

namespace RcclUnitTesting {
namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr int kRanks = 4;
constexpr int kVictim = kRanks - 1;
constexpr auto kObserveTimeout = 15s;
constexpr auto kStepTimeout = 60s;

constexpr const char* kEnvRank = "RCCL_PEER_EXIT_RANK";
constexpr const char* kEnvUid = "RCCL_PEER_EXIT_UID";
constexpr const char* kEnvDir = "RCCL_PEER_EXIT_DIR";
constexpr const char* kEnvCase = "RCCL_PEER_EXIT_CASE";

constexpr const char* kInFlight = "InFlight";
constexpr const char* kShrinkExcludesExited = "ShrinkExcludesExited";
constexpr const char* kShrinkKeepsExited = "ShrinkKeepsExited";
constexpr const char* kCleanFinalize = "CleanFinalize";

enum WorkerStatus {
  kOk = 0,
  kFailed = 1,
  kSkip = 2,
};

std::string marker(const std::string& dir, const char* name, int rank) {
  return dir + "/" + name + std::to_string(rank);
}

void touch(const std::string& path) {
  if (FILE* f = fopen(path.c_str(), "w")) fclose(f);
}

bool waitFor(const std::string& path, std::chrono::seconds timeout) {
  const auto deadline = Clock::now() + timeout;
  while (!std::filesystem::exists(path)) {
    if (Clock::now() > deadline) return false;
    std::this_thread::sleep_for(2ms);
  }
  return true;
}

bool waitForSurvivors(const std::string& dir, const char* name) {
  for (int r = 0; r < kVictim; ++r) {
    if (!waitFor(marker(dir, name, r), kStepTimeout)) return false;
  }
  return true;
}

// Polls a nonblocking communicator until its state leaves ncclInProgress.
ncclResult_t settle(ncclComm_t comm, ncclResult_t state) {
  const auto deadline = Clock::now() + kStepTimeout;
  while (state == ncclInProgress && Clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
    if (ncclCommGetAsyncError(comm, &state) != ncclSuccess) return ncclInternalError;
  }
  return state;
}

#define PE_CHECK(cond, ...)                                     \
  do {                                                          \
    if (!(cond)) {                                              \
      fprintf(stderr, "[peer-exit rank%d] %s: ", rank, #cond); \
      fprintf(stderr, __VA_ARGS__);                             \
      fprintf(stderr, "\n");                                    \
      return kFailed;                                           \
    }                                                           \
  } while (0)

// Runs nIters all-reduces of rank + 1 on comm and checks each sum.
int allReduceSum(int rank, ncclComm_t comm, hipStream_t stream, int* buf, int nIters, int expected) {
  const int value = rank + 1;
  for (int i = 0; i < nIters; ++i) {
    PE_CHECK(hipMemcpy(buf, &value, sizeof(int), hipMemcpyHostToDevice) == hipSuccess, "set input");
    const ncclResult_t r = settle(comm, ncclAllReduce(buf, buf + 1, 1, ncclInt32, ncclSum, comm, stream));
    PE_CHECK(r == ncclSuccess, "all-reduce enqueue returned %s", ncclGetErrorString(r));
    PE_CHECK(hipStreamSynchronize(stream) == hipSuccess, "stream sync");
    int sum = 0;
    PE_CHECK(hipMemcpy(&sum, buf + 1, sizeof(int), hipMemcpyDeviceToHost) == hipSuccess, "read result");
    PE_CHECK(sum == expected, "all-reduce sum %d, expected %d", sum, expected);
  }
  return kOk;
}

// Survivor half of the shrink cases: NCCL_SHRINK_ABORT without a preceding revoke and with no collective in flight.
int shrinkAfterExit(int rank, ncclComm_t comm, bool excludeExited) {
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  config.blocking = 0;
  int exclude = excludeExited ? kVictim : (rank == 0 ? 1 : 0);
  ncclComm_t child = nullptr;
  const ncclResult_t shrink = ncclCommShrink(comm, &exclude, 1, &child, &config, NCCL_SHRINK_ABORT);
  if (!excludeExited) {
    PE_CHECK(shrink == ncclRemoteError, "shrink keeping exited rank %d returned %s", kVictim,
             ncclGetErrorString(shrink));
    ncclResult_t parent = ncclSuccess;
    PE_CHECK(ncclCommGetAsyncError(comm, &parent) == ncclSuccess, "parent query");
    PE_CHECK(parent == ncclRemoteError, "parent reports %s after the rejected shrink", ncclGetErrorString(parent));
    return kOk;
  }
  PE_CHECK(shrink == ncclSuccess || shrink == ncclInProgress, "shrink returned %s", ncclGetErrorString(shrink));
  // *newcomm is written once the child job completes, and the parent leaves ncclInProgress at the same time.
  (void)settle(comm, ncclInProgress);
  const auto deadline = Clock::now() + kStepTimeout;
  while (!__atomic_load_n(&child, __ATOMIC_ACQUIRE) && Clock::now() < deadline) std::this_thread::sleep_for(1ms);
  PE_CHECK(child != nullptr, "no child communicator");
  const ncclResult_t state = settle(child, ncclInProgress);
  PE_CHECK(state == ncclSuccess, "child state %s", ncclGetErrorString(state));
  int size = 0;
  PE_CHECK(ncclCommCount(child, &size) == ncclSuccess && size == kRanks - 1, "child size %d", size);

  hipStream_t stream = nullptr;
  int* buf = nullptr;
  PE_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess, "child stream");
  PE_CHECK(hipMalloc(&buf, 2 * sizeof(int)) == hipSuccess, "child buffer");
  // Survivors hold ranks 0..kVictim-1 and contribute 1..kVictim.
  if (allReduceSum(rank, child, stream, buf, 10, kVictim * (kVictim + 1) / 2) != kOk) return kFailed;
  PE_CHECK(settle(child, ncclCommFinalize(child)) == ncclSuccess, "child finalize");
  PE_CHECK(ncclCommDestroy(child) == ncclSuccess, "child destroy");
  (void)hipFree(buf);
  (void)hipStreamDestroy(stream);
  return kOk;
}

int runWorker(int rank, const ncclUniqueId& id, const std::string& dir, const std::string& scenario) {
  PE_CHECK(hipSetDevice(rank) == hipSuccess, "set device");
  hipStream_t stream = nullptr;
  int* buf = nullptr;
  PE_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess, "create stream");
  PE_CHECK(hipMalloc(&buf, 2 * sizeof(int)) == hipSuccess, "allocate buffer");

  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  config.blocking = 0;
  ncclComm_t comm = nullptr;
  ncclResult_t init = ncclCommInitRankConfig(&comm, kRanks, id, rank, &config);
  init = settle(comm, init);
  PE_CHECK(init == ncclSuccess, "init returned %s", ncclGetErrorString(init));
  if (allReduceSum(rank, comm, stream, buf, 2, kRanks * (kRanks + 1) / 2) != kOk) return kFailed;

  if (scenario == kCleanFinalize) {
    PE_CHECK(settle(comm, ncclCommFinalize(comm)) == ncclSuccess, "finalize");
    if (rank == kVictim) {
      PE_CHECK(ncclCommDestroy(comm) == ncclSuccess, "destroy");
      return kOk;
    }
    // The coordinator writes this once the last rank has exited; then wait out the 100 ms sampling period.
    PE_CHECK(waitFor(dir + "/exited", kStepTimeout), "last rank did not exit");
    std::this_thread::sleep_for(300ms);
    ncclResult_t state = ncclInProgress;
    PE_CHECK(ncclCommGetAsyncError(comm, &state) == ncclSuccess, "query");
    PE_CHECK(state == ncclSuccess, "finalized communicator reports %s", ncclGetErrorString(state));
    PE_CHECK(ncclCommDestroy(comm) == ncclSuccess, "destroy");
    return kOk;
  }

  if (rank == kVictim) {
    touch(marker(dir, "armed", rank));
    for (;;) pause();
  }
  if (scenario == kInFlight) {
    // The last rank never joins, so this all-reduce is still running when that rank is killed.
    const ncclResult_t r = settle(comm, ncclAllReduce(buf, buf + 1, 1, ncclInt32, ncclSum, comm, stream));
    PE_CHECK(r == ncclSuccess, "in-flight all-reduce enqueue returned %s", ncclGetErrorString(r));
    PE_CHECK(hipStreamQuery(stream) == hipErrorNotReady, "all-reduce completed without rank %d", kVictim);
  }
  touch(marker(dir, "armed", rank));
  PE_CHECK(waitFor(dir + "/killed", kStepTimeout), "rank %d was not killed", kVictim);

  ncclResult_t state = ncclSuccess;
  const auto deadline = Clock::now() + kObserveTimeout;
  while (state == ncclSuccess && Clock::now() < deadline) {
    PE_CHECK(ncclCommGetAsyncError(comm, &state) == ncclSuccess, "query");
    std::this_thread::sleep_for(5ms);
  }
  PE_CHECK(state == ncclRemoteError, "communicator reports %s after rank %d exited", ncclGetErrorString(state),
           kVictim);
  // No survivor may abort or shrink before every survivor has seen the error on its own.
  touch(marker(dir, "observed", rank));
  PE_CHECK(waitForSurvivors(dir, "observed"), "a survivor did not see the error");

  if (scenario == kShrinkExcludesExited || scenario == kShrinkKeepsExited) {
    if (shrinkAfterExit(rank, comm, scenario == kShrinkExcludesExited) != kOk) return kFailed;
  }
  PE_CHECK(ncclCommAbort(comm) == ncclSuccess, "abort");
  return kOk;
}

pid_t spawnWorker(int rank, const std::string& uidHex, const std::string& dir, const char* scenario) {
  const pid_t pid = fork();
  if (pid != 0) return pid;
  setenv(kEnvRank, std::to_string(rank).c_str(), 1);
  setenv(kEnvUid, uidHex.c_str(), 1);
  setenv(kEnvDir, dir.c_str(), 1);
  setenv(kEnvCase, scenario, 1);
  // The worker filter lands on shard 0 only; inherited shard vars make it run 0 tests and exit kOk.
  unsetenv("GTEST_TOTAL_SHARDS");
  unsetenv("GTEST_SHARD_INDEX");
  unsetenv("GTEST_SHARD_STATUS_FILE");
  std::string filter = "--gtest_filter=PeerExitWorker.Run";
  char argv0[] = "rccl-UnitTests";
  char color[] = "--gtest_color=no";
  char* argv[] = {argv0, filter.data(), color, nullptr};
  execv("/proc/self/exe", argv);
  fprintf(stderr, "[peer-exit rank%d] execv failed: %s\n", rank, strerror(errno));
  _exit(127);
}

// Waits until path exists while no worker has exited. Returns false on timeout or when a worker exits.
bool waitWhileRunning(const std::string& path, const std::vector<pid_t>& pids) {
  const auto deadline = Clock::now() + kStepTimeout;
  while (!std::filesystem::exists(path)) {
    for (pid_t p : pids) {
      if (waitpid(p, nullptr, WNOHANG) != 0) {
        fprintf(stderr, "[peer-exit] worker %d exited early\n", p);
        return false;
      }
    }
    if (Clock::now() > deadline) return false;
    std::this_thread::sleep_for(2ms);
  }
  return true;
}

// Reaps the workers; kills the rest once one fails or the deadline passes.
int reap(std::vector<pid_t> pids) {
  const auto deadline = Clock::now() + 2 * kStepTimeout;
  int rc = kOk;
  while (!pids.empty()) {
    int status = 0;
    const pid_t done = waitpid(-1, &status, WNOHANG);
    if (done > 0) {
      for (size_t i = 0; i < pids.size(); ++i) {
        if (pids[i] != done) continue;
        pids.erase(pids.begin() + i);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != kOk) {
          fprintf(stderr, "[peer-exit] worker %d failed, status 0x%x\n", done, status);
          rc = kFailed;
        }
        break;
      }
    }
    if (!pids.empty() && (rc != kOk || Clock::now() > deadline)) {
      if (rc == kOk) fprintf(stderr, "[peer-exit] %zu worker(s) still running at the deadline\n", pids.size());
      for (pid_t p : pids) kill(p, SIGKILL);
      for (pid_t p : pids) waitpid(p, nullptr, 0);
      return kFailed;
    }
    if (done <= 0) std::this_thread::sleep_for(10ms);
  }
  return rc;
}

int runCoordinator(const char* scenario) {
  const int rank = -1;
  int numDevices = 0;
  PE_CHECK(hipGetDeviceCount(&numDevices) == hipSuccess, "device count");
  if (numDevices < kRanks) return kSkip;
#if defined(SYS_pidfd_open)
  const int fd = syscall(SYS_pidfd_open, getpid(), 0);
  if (fd < 0) return kSkip;
  close(fd);
#else
  return kSkip;
#endif

  char dirTemplate[] = "/tmp/rccl-peer-exit-XXXXXX";
  PE_CHECK(mkdtemp(dirTemplate) != nullptr, "mkdtemp: %s", strerror(errno));
  const std::string dir = dirTemplate;
  ncclUniqueId id;
  PE_CHECK(ncclGetUniqueId(&id) == ncclSuccess, "unique id");
  const std::string uidHex = uniqueIdToHex(id);

  std::vector<pid_t> pids;
  for (int r = 0; r < kRanks; ++r) {
    const pid_t pid = spawnWorker(r, uidHex, dir, scenario);
    if (pid < 0) {
      for (pid_t p : pids) kill(p, SIGKILL);
      for (pid_t p : pids) waitpid(p, nullptr, 0);
      PE_CHECK(false, "fork: %s", strerror(errno));
    }
    pids.push_back(pid);
  }

  const pid_t victim = pids[kVictim];
  int rc = kOk;
  if (strcmp(scenario, kCleanFinalize) == 0) {
    int status = 0;
    if (waitpid(victim, &status, 0) != victim || !WIFEXITED(status) || WEXITSTATUS(status) != kOk) {
      fprintf(stderr, "[peer-exit] rank %d failed to finalize and exit, status 0x%x\n", kVictim, status);
      rc = kFailed;
    }
    touch(dir + "/exited");
  } else {
    for (int r = 0; r < kRanks && rc == kOk; ++r) {
      if (!waitWhileRunning(marker(dir, "armed", r), pids)) rc = kFailed;
    }
    kill(victim, SIGKILL);
    waitpid(victim, nullptr, 0);
    touch(dir + "/killed");
  }
  pids.erase(pids.begin() + kVictim);
  if (rc != kOk) {
    for (pid_t p : pids) kill(p, SIGKILL);
    for (pid_t p : pids) waitpid(p, nullptr, 0);
  } else {
    rc = reap(pids);
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  return rc;
}

void runScenario(const char* scenario) {
  const char* p2pDisable = getenv("NCCL_P2P_DISABLE");
  if (p2pDisable && atoi(p2pDisable) != 0) GTEST_SKIP() << "local peers are only watched when P2P is enabled";
  const pid_t coord = fork();
  if (coord == 0) _exit(runCoordinator(scenario));
  ASSERT_GT(coord, 0) << "fork of coordinator process failed";
  int status = 0;
  ASSERT_EQ(waitpid(coord, &status, 0), coord);
  ASSERT_TRUE(WIFEXITED(status)) << "coordinator terminated abnormally";
  if (WEXITSTATUS(status) == kSkip) GTEST_SKIP() << "needs " << kRanks << " GPUs and pidfd_open";
  EXPECT_EQ(WEXITSTATUS(status), kOk) << "a rank failed; see stderr for the failing rank";
}

}  // namespace

// Worker entry point: only active when re-exec'd by the coordinator. In a normal run it skips.
TEST(PeerExitWorker, Run) {
  const char* rankEnv = getenv(kEnvRank);
  if (rankEnv == nullptr) GTEST_SKIP() << "worker entry point, driven by PeerExit.*";
  const char* uidEnv = getenv(kEnvUid);
  const char* dirEnv = getenv(kEnvDir);
  const char* caseEnv = getenv(kEnvCase);
  ASSERT_NE(uidEnv, nullptr);
  ASSERT_NE(dirEnv, nullptr);
  ASSERT_NE(caseEnv, nullptr);
  ncclUniqueId id;
  ASSERT_TRUE(uniqueIdFromHex(uidEnv, id)) << "malformed ncclUniqueId in environment";
  ProcessIsolatedTestRunner::exitChild(runWorker(atoi(rankEnv), id, dirEnv, caseEnv));
}

// Every survivor of an in-flight all-reduce sees ncclRemoteError before any rank aborts.
TEST(PeerExit, InFlightCollectiveReportsRemoteError) { runScenario(kInFlight); }

// NCCL_SHRINK_ABORT that excludes the exited rank, without a preceding revoke, creates a working child.
TEST(PeerExit, ShrinkAbortExcludesExitedRank) { runScenario(kShrinkExcludesExited); }

// NCCL_SHRINK_ABORT that keeps the exited rank fails, and the parent keeps reporting the exit.
TEST(PeerExit, ShrinkAbortKeepingExitedRankFails) { runScenario(kShrinkKeepsExited); }

// A rank that finalizes and exits normally does not make the others report an error.
TEST(PeerExit, NormalFinalizeReportsNoError) { runScenario(kCleanFinalize); }

}  // namespace RcclUnitTesting
