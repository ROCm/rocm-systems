/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
#pragma once

// Shared helpers for the RasProgressCounters* suites (RasProgressCountersTests.cpp,
// RasProgressCountersSlotTests.cpp, RasProgressCountersInFlightTests.cpp).
//
// Every test runs in a process-isolated child (ProcessIsolatedTestRunner) so that the counters env vars reach
// the parameter cache of a fresh process. The parent decides whether the test can run at all, because a
// GTEST_SKIP inside the child is reported to the parent as a pass.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "comm.h"
#include "GpuCountProbe.hpp"
#include "ProcessIsolatedTestRunner.hpp"

namespace RcclUnitTesting {
namespace RasCounters {

using Env = std::unordered_map<std::string, std::string>;
using Block = ncclProgressCountersBlock;

constexpr int kP2pSlot = NCCL_PROGRESS_P2P_COUNTER_INDEX;
constexpr int kMonitorPollMs = 50; // NCCL_PROGRESS_COUNTER_MONITOR_POLL_MS lower bound
constexpr std::chrono::seconds kChildTimeout{180};

// The environment every counters test starts from: RAS and the counters on, the fastest monitor poll, and DDA
// off. DDA, copy-engine and symmetric paths do not run the generic kernel that publishes the counters
// (src/device/common.h profiler()), so a collective that took one would count nothing.
inline Env CountersEnv(Env extra = {}) {
  Env env = {{"NCCL_RAS_ENABLE", "1"},
             {"NCCL_PROGRESS_COUNTERS", "1"},
             {"NCCL_PROGRESS_COUNTER_MONITOR_POLL_MS", std::to_string(kMonitorPollMs)},
             {"RCCL_DDA_ENABLE", "0"}};
  for (auto& kv : extra) env[kv.first] = kv.second;
  return env;
}

// True when the parent may run a test that needs `minGpus` devices. Probes in a fresh image so the parent never
// initializes HIP. An isolated child (re-exec marker set) re-enters the test body and skips the probe.
inline bool HasGpus(int minGpus) {
  if (std::getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) != nullptr) return true;
  int n = gpuCountViaFreshImage();
  return n == kGpuCountProbeFailed || n >= minGpus;
}

#define RAS_SKIP_UNLESS_GPUS(n)                                               \
  do {                                                                        \
    if (!::RcclUnitTesting::RasCounters::HasGpus(n)) {                        \
      GTEST_SKIP() << "requires at least " << (n) << " GPUs";                 \
    }                                                                         \
  } while (0)

// Runs `body` in an isolated child with `env`. The timeout bounds a hang: the runner terminates the child.
inline void RunIsolated(const std::string& name, std::function<void()> body, const Env& env,
                        std::chrono::seconds timeout = kChildTimeout) {
  ProcessIsolatedTestRunner::registerTest(
    ProcessIsolatedTestRunner::TestConfig(name, std::move(body)).withEnvironment(env).withTimeout(timeout));
  EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests()) << "Isolated test '" << name << "' failed";
}

// One isolated test of `suite`.`name` that needs `minGpus` devices. The trailing arguments are the body lambda.
#define RAS_ISOLATED_TEST(suite, name, minGpus, env, ...)                                              \
  TEST(suite, name) {                                                                                  \
    RAS_SKIP_UNLESS_GPUS(minGpus);                                                                     \
    ::RcclUnitTesting::RasCounters::RunIsolated(#suite "." #name, __VA_ARGS__, env);                   \
  }

inline int VisibleGpus() {
  int n = 0;
  return hipGetDeviceCount(&n) == hipSuccess ? n : 0;
}

// Reads the device counter block of `comm`. Only valid once the work that touches it has drained: a blocking
// hipMemcpy would otherwise queue behind the running kernel on the legacy stream.
inline Block ReadDevice(ncclComm_t comm) {
  Block b;
  std::memset(&b, 0, sizeof(b));
  EXPECT_EQ(hipSetDevice(comm->cudaDev), hipSuccess);
  EXPECT_EQ(hipMemcpy(&b, comm->deviceCountersBlock, sizeof(b), hipMemcpyDeviceToHost), hipSuccess);
  return b;
}

// Copy of the pinned host mirror the monitor thread refreshes. Safe to take while kernels are in flight: it
// touches only host memory.
inline Block ReadMirror(ncclComm_t comm) {
  Block b;
  std::memcpy(&b, comm->hostCountersBlock, sizeof(b));
  return b;
}

// Polls `pred` every few ms until it holds or `timeout` passes.
template <typename Pred>
bool WaitFor(Pred pred, std::chrono::milliseconds timeout = std::chrono::seconds(10)) {
  auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return true;
}

inline bool SameBlock(const Block& a, const Block& b) { return std::memcmp(&a, &b, sizeof(Block)) == 0; }

// Waits for the monitor to mirror exactly `expected` (the final device block of a drained comm).
inline bool WaitForMirror(ncclComm_t comm, const Block& expected) {
  return WaitFor([&] { return SameBlock(ReadMirror(comm), expected); });
}

inline std::string Describe(const Block& b) {
  std::ostringstream os;
  for (int s = 0; s < NCCL_NUM_PROGRESS_COUNTERS; s++) {
    if (b.completedWorkCount[s] != 0 || b.completedTimeNs[s] != 0) {
      os << " slot" << s << "{count=" << b.completedWorkCount[s] << ",timeNs=" << b.completedTimeNs[s] << "}";
    }
  }
  for (int c = 0; c < MAXCHANNELS; c++) {
    if (b.collOpActive[c] != 0) os << " active[" << c << "]=0x" << std::hex << b.collOpActive[c] << std::dec;
  }
  return os.str().empty() ? " <all zero>" : os.str();
}

// A drained block must hold exactly the completions in `expected` (slot -> count), each stamped, and nothing
// anywhere else: no other slot counted or stamped (profiler() publishes a timestamp only together with a
// count) and no channel still marked active.
inline void ExpectSlots(const Block& b, const std::map<int, uint64_t>& expected, const std::string& who) {
  SCOPED_TRACE(who + ":" + Describe(b));
  for (int s = 0; s < NCCL_NUM_PROGRESS_COUNTERS; s++) {
    auto it = expected.find(s);
    if (it != expected.end()) {
      EXPECT_EQ(b.completedWorkCount[s], it->second) << "slot " << s;
      EXPECT_NE(b.completedTimeNs[s], 0u) << "slot " << s << " not timestamped";
    } else {
      EXPECT_EQ(b.completedWorkCount[s], 0u) << "slot " << s << " counted";
      EXPECT_EQ(b.completedTimeNs[s], 0u) << "slot " << s << " stamped";
    }
  }
  for (int c = 0; c < MAXCHANNELS; c++) EXPECT_EQ(b.collOpActive[c], 0u) << "channel " << c << " still active";
}

inline void ExpectOnlySlot(const Block& b, int slot, uint64_t expected, const std::string& who) {
  ExpectSlots(b, {{slot, expected}}, who);
}

// One communicator per visible GPU created by ncclCommInitAll in this process, each with a stream and two
// float buffers. Everything is released in the destructor, including when an ASSERT leaves the test early.
class RankSet {
 public:
  struct Rank {
    int dev = 0;
    ncclComm_t comm = nullptr;
    hipStream_t stream = nullptr;
    float* send = nullptr;
    float* recv = nullptr;
  };

  ~RankSet() {
    if (abortOnExit_) {
      for (Rank& r : ranks_) {
        (void)hipSetDevice(r.dev);
        if (r.comm != nullptr) (void)ncclCommAbort(r.comm);
        r.comm = nullptr;
      }
    }
    for (Rank& r : ranks_) {
      (void)hipSetDevice(r.dev);
      if (r.stream != nullptr) (void)hipStreamSynchronize(r.stream);
    }
    for (Rank& r : ranks_) {
      (void)hipSetDevice(r.dev);
      if (r.comm != nullptr) (void)ncclCommDestroy(r.comm);
    }
    for (Rank& r : ranks_) {
      (void)hipSetDevice(r.dev);
      if (r.send != nullptr) (void)hipFree(r.send);
      if (r.recv != nullptr) (void)hipFree(r.recv);
      if (r.stream != nullptr) (void)hipStreamDestroy(r.stream);
    }
  }

  // Devices 0..n-1, send buffers filled with 1.0f.
  void Init(int n, size_t sendElems, size_t recvElems) {
    ranks_.resize(n);
    std::vector<ncclComm_t> comms(n);
    ASSERT_EQ(ncclCommInitAll(comms.data(), n, nullptr), ncclSuccess);
    std::vector<float> ones(sendElems, 1.0f);
    for (int i = 0; i < n; i++) {
      Rank& r = ranks_[i];
      r.dev = i;
      r.comm = comms[i];
      ASSERT_EQ(hipSetDevice(i), hipSuccess);
      ASSERT_EQ(hipStreamCreate(&r.stream), hipSuccess);
      ASSERT_EQ(hipMalloc(&r.send, sendElems * sizeof(float)), hipSuccess);
      ASSERT_EQ(hipMalloc(&r.recv, recvElems * sizeof(float)), hipSuccess);
      ASSERT_EQ(hipMemcpy(r.send, ones.data(), sendElems * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
      ASSERT_EQ(hipMemset(r.recv, 0, recvElems * sizeof(float)), hipSuccess);
    }
  }

  int size() const { return (int)ranks_.size(); }
  Rank& operator[](int i) { return ranks_[i]; }

  // Gives up ownership of a communicator the test already destroyed or aborted.
  void Forget(int i) { ranks_[i].comm = nullptr; }

  // For work posted on some ranks only, whose kernels wait for peers posted later: if an ASSERT returns before
  // those are posted, synchronizing the streams would wait for the kernels until the child's timeout. While on,
  // the destructor aborts the communicators first, which stops the kernels, so the failure is reported at once.
  void AbortOnExit(bool on) { abortOnExit_ = on; }

  // Waits for every stream, so that the device blocks are final.
  void Drain() {
    for (Rank& r : ranks_) {
      ASSERT_EQ(hipSetDevice(r.dev), hipSuccess);
      ASSERT_EQ(hipStreamSynchronize(r.stream), hipSuccess);
    }
  }

  // Calls post(rank, i) for every rank inside one ncclGroupStart/End, as one API call per rank would be
  // issued by one thread per GPU.
  void Group(const std::function<void(Rank&, int)>& post) {
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    for (int i = 0; i < size(); i++) {
      ASSERT_EQ(hipSetDevice(ranks_[i].dev), hipSuccess);
      post(ranks_[i], i);
    }
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
  }

 private:
  std::vector<Rank> ranks_;
  bool abortOnExit_ = false;
};

} // namespace RasCounters
} // namespace RcclUnitTesting
