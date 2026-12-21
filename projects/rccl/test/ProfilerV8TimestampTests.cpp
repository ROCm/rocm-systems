/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// ProfilerV8Timestamp: a plugin exporting only ncclProfiler_v8 that selects a CPU clock in
// ncclProfilerConfig_v8_t must be loaded, and must get every host API event start, stop and
// state transition stamped by RCCL on that clock (NCCL 2.32.6 profiler v8). With
// gpuClockSync on as well, the GPU-timed KernelCh events must arrive mapped onto the same
// clock, which on AMD also exercises RCCL's wall_clock64()-to-ns conversion.

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "common/IsolatedChildSkip.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "plugin/profiler_v8_stamp_plugin.h"

namespace RcclUnitTesting {
namespace {

// MAX_STR_LEN in src/plugin/plugin_open.cc: a longer NCCL_PROFILER_PLUGIN is truncated.
constexpr size_t kPluginPathLimit = 255;

// ncclProfilerCpuClock_v8_t, as the plugin passes it back to RCCL in the v8 config.
constexpr uint32_t kCpuClockMonotonic = 1;
constexpr uint32_t kCpuClockRealtime = 2;

// The parent scores a GTEST_SKIP in its isolated child as a pass, so the child hands its skip back through this file.
constexpr char kSkipFileEnv[] = "RCCL_UT_PROFILER_V8_SKIP_FILE";

// Built and installed beside the test binary.
std::string v8PluginPath() {
  std::error_code ec;
  std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (ec) return "";
  return (exe.parent_path() / RCCL_TEST_PROFILER_V8_NAME).string();
}

uint64_t clockNs(clockid_t clk) {
  struct timespec t;
  clock_gettime(clk, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

clockid_t clockIdOf(uint32_t cpuClock) {
  return cpuClock == kCpuClockRealtime ? CLOCK_REALTIME : CLOCK_MONOTONIC;
}

// Runs body in an isolated child -- the profiler plugin is loaded once per process, at the
// first communicator -- and raises here a skip the child handed back.
void runIsolated(const std::string& name, const std::function<void()>& body) {
  const std::string skipFile = "/tmp/rccl_ut_profiler_v8_skip_" + std::to_string(getpid());
  std::remove(skipFile.c_str());
  RUN_ISOLATED_TEST_WITH_ENV(name, body, {{kSkipFileEnv, skipFile}});
  const std::string reason = TakeHandedSkip(skipFile);
  if (!reason.empty()) GTEST_SKIP() << reason;
}

// In the child: the plugin's stats entry point, or nullptr with the skip already handed to the parent.
RcclProfV8SnapshotFn loadPlugin(uint32_t cpuClock, bool gpuClockSync) {
  const std::string path = v8PluginPath();
  if (path.empty()) {
    SkipOrHandToParent(kSkipFileEnv, "could not resolve the test binary's own directory");
    return nullptr;
  }
  if (path.size() >= kPluginPathLimit) {
    SkipOrHandToParent(kSkipFileEnv, "plugin path exceeds the plugin path limit: " + path);
    return nullptr;
  }
  // RCCL's own dlopen of the same path returns this handle, so the counters below are the ones it fills.
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  EXPECT_NE(handle, nullptr) << "cannot dlopen " << path << ": " << dlerror();
  if (handle == nullptr) return nullptr;
  auto snapshot = reinterpret_cast<RcclProfV8SnapshotFn>(dlsym(handle, RCCL_TEST_PROF_V8_SNAPSHOT));
  EXPECT_NE(snapshot, nullptr);
  if (snapshot == nullptr) return nullptr;
  // Read by the plugin in init(), which RCCL calls when the first communicator comes up.
  EXPECT_EQ(setenv(RCCL_TEST_PROF_V8_CLOCK_ENV, std::to_string(cpuClock).c_str(), 1), 0);
  EXPECT_EQ(setenv(RCCL_TEST_PROF_V8_GPUSYNC_ENV, gpuClockSync ? "1" : "0", 1), 0);
  EXPECT_EQ(setenv("NCCL_PROFILER_PLUGIN", path.c_str(), 1), 0);
  return snapshot;
}

// A synchronized stream only means the kernels finished: the profiler thread observes the
// device's KernelCh counters asynchronously, so one snapshot taken right after the loop can
// see none of them. ProfilerKernelChMPITests::waitForDrain polls for the same reason. Wait
// for the count to stop growing rather than for a fixed number, since how many channels a
// collective uses is not fixed here.
void drainGpuEvents(RcclProfV8SnapshotFn snapshot, RcclProfV8Stats* out) {
  constexpr auto kTimeout = std::chrono::seconds(5);
  constexpr auto kQuiet = std::chrono::milliseconds(50);
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  uint64_t seen = 0;
  auto lastChange = std::chrono::steady_clock::now();
  for (;;) {
    snapshot(out);
    const auto now = std::chrono::steady_clock::now();
    if (out->gpuEvents != seen) {
      seen = out->gpuEvents;
      lastChange = now;
    } else if (seen > 0 && now - lastChange >= kQuiet) {
      return;
    }
    if (now >= deadline) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// One grouped AllReduce per rank, repeated iters times, with the stats taken before teardown.
// Returns false when a fatal assertion already failed.
// drainGpu waits for the asynchronous KernelCh events instead of snapshotting once.
// pauseMs, when set, sleeps that long on the host at the half-way point, so the collectives
// before and after it are separated by an interval this process timed itself.
bool runGroupedAllReduce(int ranks, int iters, RcclProfV8SnapshotFn snapshot, RcclProfV8Stats* out, uint64_t* before,
                         uint64_t* after, clockid_t clk, bool drainGpu = false, int pauseMs = 0) {
  constexpr size_t kCount = 1024;
  std::vector<ncclComm_t> comms(ranks);
  std::vector<hipStream_t> streams(ranks);
  std::vector<float*> bufs(ranks);
  // Ahead of comm init, so any event RCCL emits while setting up also falls inside the window.
  *before = clockNs(clk);
  if (ncclCommInitAll(comms.data(), ranks, nullptr) != ncclSuccess) {
    ADD_FAILURE() << "ncclCommInitAll failed";
    return false;
  }
  for (int r = 0; r < ranks; ++r) {
    EXPECT_EQ(hipSetDevice(r), hipSuccess);
    EXPECT_EQ(hipStreamCreate(&streams[r]), hipSuccess);
    EXPECT_EQ(hipMalloc(&bufs[r], kCount * sizeof(float)), hipSuccess);
  }
  for (int i = 0; i < iters; ++i) {
    if (pauseMs > 0 && i == iters / 2) std::this_thread::sleep_for(std::chrono::milliseconds(pauseMs));
    EXPECT_EQ(ncclGroupStart(), ncclSuccess);
    for (int r = 0; r < ranks; ++r)
      EXPECT_EQ(ncclAllReduce(bufs[r], bufs[r], kCount, ncclFloat, ncclSum, comms[r], streams[r]), ncclSuccess);
    EXPECT_EQ(ncclGroupEnd(), ncclSuccess);
    for (int r = 0; r < ranks; ++r) EXPECT_EQ(hipStreamSynchronize(streams[r]), hipSuccess);
  }
  *after = clockNs(clk);
  if (drainGpu) {
    drainGpuEvents(snapshot, out);
  } else {
    snapshot(out);
  }
  for (int r = 0; r < ranks; ++r) {
    EXPECT_EQ(ncclCommDestroy(comms[r]), ncclSuccess);
    EXPECT_EQ(hipStreamDestroy(streams[r]), hipSuccess);
    EXPECT_EQ(hipFree(bufs[r]), hipSuccess);
  }
  return true;
}

// In the child: whether n GPUs are visible; if not, the skip goes to the parent.
bool hasGpus(int n) {
  int count = 0;
  if (hipGetDeviceCount(&count) == hipSuccess && count >= n) return true;
  SkipOrHandToParent(kSkipFileEnv, "requires at least " + std::to_string(n) + " GPUs");
  return false;
}

// The host-stamped half, shared by the monotonic and realtime variants: every API event
// start, stop and state transition arrives with a tsCpu on the clock the plugin selected,
// inside the window the caller measured on that same clock.
void checkHostApiEventsOnClock(uint32_t cpuClock) {
  constexpr int kRanks = 2;
  // Single-rank collectives return before any API event is emitted, so two ranks are needed.
  if (!hasGpus(kRanks)) return;
  // nullptr means loadPlugin already handed a skip to the parent or recorded the failure itself.
  RcclProfV8SnapshotFn snapshot = loadPlugin(cpuClock, /*gpuClockSync=*/false);
  if (snapshot == nullptr) return;

  RcclProfV8Stats s;
  uint64_t before = 0, after = 0;
  ASSERT_TRUE(runGroupedAllReduce(kRanks, 1, snapshot, &s, &before, &after, clockIdOf(cpuClock)));

  ASSERT_GE(s.inits, (uint64_t)kRanks) << "RCCL did not initialize the ncclProfiler_v8 plugin on every comm";
  EXPECT_EQ(s.initsNoConfig, 0u) << "init() got no ncclProfilerConfig_v8_t to opt in through";
  EXPECT_EQ(s.clock, cpuClock) << "the plugin did not ask for the clock this test selected";
  // One group API event with its start/end transitions, and one collective API event per rank.
  ASSERT_GE(s.starts, (uint64_t)kRanks + 1) << "API events missing";
  EXPECT_GE(s.stops, (uint64_t)kRanks + 1) << "API event stops missing";
  EXPECT_GE(s.states, 2u) << "group API state transitions missing";
  EXPECT_EQ(s.unstamped, 0u) << "events delivered without an NCCL-stamped tsCpu on the selected clock";
  EXPECT_EQ(s.stopBeforeStart, 0u) << "stop stamped before its own start";
  EXPECT_GE(s.minTs, before) << "tsCpu earlier than the calls that produced it: not the selected clock";
  EXPECT_LE(s.maxTs, after) << "tsCpu later than the calls that produced it: not the selected clock";
}

} // namespace

TEST(ProfilerV8Timestamp, HostApiEventsCarryNcclStampedCpuClock) {
  runIsolated("ProfilerV8Timestamp.HostApiEventsCarryNcclStampedCpuClock",
              []() { checkHostApiEventsOnClock(kCpuClockMonotonic); });
}

// CLOCK_REALTIME and CLOCK_MONOTONIC have different epochs, so a tsCpu inside a realtime
// window could not have come from the monotonic clock: this is what separates honouring
// ncclProfilerConfig_v8_t::cpuClock from stamping one hard-coded clock.
TEST(ProfilerV8Timestamp, HostApiEventsCarryNcclStampedRealtimeClock) {
  runIsolated("ProfilerV8Timestamp.HostApiEventsCarryNcclStampedRealtimeClock",
              []() { checkHostApiEventsOnClock(kCpuClockRealtime); });
}

// gpuClockSync is the expensive half of v8: KernelCh carries the raw GPU counter in pTimer,
// and RCCL maps it onto the selected CPU clock through its calibration anchor. On AMD that
// counter is wall_clock64() ticks, so a mapped tsCpu landing in the caller's window is also
// the only check that RCCL scaled it by hipDeviceAttributeWallClockRate.
TEST(ProfilerV8Timestamp, KernelChannelEventsMapOntoSelectedCpuClock) {
  runIsolated("ProfilerV8Timestamp.KernelChannelEventsMapOntoSelectedCpuClock", []() {
    constexpr int kRanks = 2;
    // The anchor is taken on the profiler thread and refreshed about once a second, so the
    // first KernelCh events can arrive before it is valid: iterate rather than ask for one.
    constexpr int kIters = 64;
    // Long enough that an unscaled wall_clock64() span could not reach half of it on any
    // supported tick rate, short enough not to lengthen the test noticeably.
    constexpr int kPauseMs = 200;
    if (!hasGpus(kRanks)) return;
    RcclProfV8SnapshotFn snapshot = loadPlugin(kCpuClockMonotonic, /*gpuClockSync=*/true);
    if (snapshot == nullptr) return;

    RcclProfV8Stats s;
    uint64_t before = 0, after = 0;
    ASSERT_TRUE(runGroupedAllReduce(kRanks, kIters, snapshot, &s, &before, &after, CLOCK_MONOTONIC,
                                    /*drainGpu=*/true, /*pauseMs=*/kPauseMs));

    EXPECT_EQ(s.gpuClockSync, 1u) << "the plugin did not ask for gpuClockSync";
    ASSERT_GT(s.gpuEvents, 0u) << "no KernelCh events delivered, so the mapping was never exercised"
                               << " (inits=" << s.inits << " starts=" << s.starts << " stops=" << s.stops
                               << " clock=" << s.clock << " gpuClockSync=" << s.gpuClockSync << ")";
    ASSERT_GT(s.gpuStamped, 0u)
        << "KernelCh events all arrived at NCCL_PROFILER_TS_NONE: the GPU->CPU calibration never produced an anchor";
    EXPECT_GT(s.gpuMaxUncertainty, 0u) << "a mapped tsCpu must carry the anchor's +/- bound, not 0";
    // The mapped value is an estimate from an anchor refreshed about once a second, so it is
    // bounded by the window plus the widest bound reported, not by the window alone.
    const uint64_t slack = s.gpuMaxUncertainty + 1000000000ull;
    EXPECT_GE(s.gpuMinTs, before - std::min(before, slack))
        << "KernelCh tsCpu far before the collectives that produced it: not mapped onto CLOCK_MONOTONIC";
    EXPECT_LE(s.gpuMaxTs, after + slack)
        << "KernelCh tsCpu far after the collectives that produced it: not mapped onto CLOCK_MONOTONIC";
    // Containment on its own also holds when the counter is left in raw wall_clock64() ticks:
    // that only shrinks each event's offset from the anchor, and the 0.95-1.05 slope clamp in
    // profilerClockCalibUpdate() rejects the correction. What catches an unscaled counter is
    // the span, which shrinks by the same tick rate. Compare it against the pause this process
    // timed, not against the whole loop: the first iteration carries channel setup and
    // dominates the loop, and the device publishes into a MAX_PROFILER_EVENTS_PER_CHANNEL ring
    // the profiler thread may not drain in time, so the span covers only part of the loop.
    // Half the pause leaves room for events lost from either side of it.
    ASSERT_GT(s.gpuMaxTs, s.gpuMinTs) << "every KernelCh event mapped onto a single instant";
    const uint64_t pauseNs = (uint64_t)kPauseMs * 1000000ull;
    EXPECT_GE(s.gpuMaxTs - s.gpuMinTs, pauseNs / 2)
        << "KernelCh span " << (s.gpuMaxTs - s.gpuMinTs) << " ns does not cover half the " << pauseNs
        << " ns pause the collectives straddle: the GPU counter was not scaled onto the CPU clock";
  });
}

} // namespace RcclUnitTesting
