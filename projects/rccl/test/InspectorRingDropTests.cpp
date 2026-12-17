/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Checks the Inspector's "dump_stats" record counts collectives that overflow a one-entry ring (NCCL 2.32.3).

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/GpuCountProbe.hpp"
#include "common/InspectorPlugin.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"

#ifndef RCCL_INSPECTOR_PLUGIN_SO
#define RCCL_INSPECTOR_PLUGIN_SO ""  // no in-tree Inspector build: the tests skip
#endif

#ifndef RCCL_INSPECTOR_PLUGIN_NAME
#define RCCL_INSPECTOR_PLUGIN_NAME ""
#endif

#ifndef RCCL_TEST_INSTALL_LIBDIR
#define RCCL_TEST_INSTALL_LIBDIR "lib"
#endif

namespace RcclUnitTesting {
namespace {

constexpr int kNumGpus = 2;         // a one-rank AllReduce is a local copy with no profiler events
constexpr int kIterations = 16;     // AllReduces per rank, all completed before the only dump
constexpr size_t kCount = 1 << 16;  // 256 KiB of floats, above the 8 KiB tracking floor

std::string inspectorPluginPath() {
  std::error_code ec;
  const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  return InspectorPluginPath(RCCL_INSPECTOR_PLUGIN_SO, ec ? std::filesystem::path() : exe, RCCL_TEST_INSTALL_LIBDIR,
                             RCCL_INSPECTOR_PLUGIN_NAME);
}

std::string inspectorSkipReason() {
  const bool child = std::getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) != nullptr;
  const bool built = RCCL_INSPECTOR_PLUGIN_NAME[0] != '\0';
  // The probe runs a fresh copy of the binary, so only a parent that may run the test pays for it.
  const int nGpus = (child || !built) ? kGpuCountProbeFailed : gpuCountViaFreshImage();
  return InspectorSkipReason(child, built, nGpus, kNumGpus);
}

// Integer value of `key` in one line of the Inspector's compact JSON, or -1.
long long jsonField(const std::string& line, const std::string& key) {
  const std::string tag = "\"" + key + "\":";
  const size_t pos = line.find(tag);
  return pos == std::string::npos ? -1 : std::strtoll(line.c_str() + pos + tag.size(), nullptr, 10);
}

// Runs kIterations AllReduces per rank through a one-entry collective ring that only
// communicator teardown drains, then hands the JSON the Inspector wrote to `check`.
void runInspector(void (*check)(const std::vector<std::string>& lines)) {
  const std::string pluginPath = inspectorPluginPath();
  ASSERT_FALSE(pluginPath.empty()) << "Inspector plugin built but found neither at " << RCCL_INSPECTOR_PLUGIN_SO
                                   << " nor in ../" << RCCL_TEST_INSTALL_LIBDIR << " of the test binary's directory";

  char tmpl[] = "/tmp/rccl_inspector_drop_XXXXXX";
  ASSERT_NE(mkdtemp(tmpl), nullptr);
  const std::filesystem::path dir(tmpl), dump = dir / "dump";
  // The real path, since a packaged plugin finds HIP through $ORIGIN; a /tmp link only past the limit.
  std::error_code ec;
  std::string pluginEnv = pluginPath;
  if (pluginPath.size() >= kProfilerPluginPathLimit) {
    pluginEnv = (dir / "inspector.so").string();
    std::filesystem::create_symlink(pluginPath, pluginEnv, ec);
    ASSERT_FALSE(ec) << ec.message();
  }
  setenv("NCCL_PROFILER_PLUGIN", pluginEnv.c_str(), 1);
  setenv("NCCL_INSPECTOR_ENABLE", "1", 1);
  // Already the default; pinned so the Inspector keeps asking for gpuClockSync, which runs NCCL's GPU clock probe.
  setenv("NCCL_INSPECTOR_NCCL_SOURCED_TIMINGS", "1", 1);
  setenv("NCCL_INSPECTOR_DUMP_DIR", dump.c_str(), 1);
  setenv("NCCL_INSPECTOR_DUMP_COLL_RING_SIZE", "1", 1);
  setenv("NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS", "-1", 1);
  setenv("NCCL_INSPECTOR_REQUIRE_KERNEL_TIMING", "0", 1);

  int devs[kNumGpus] = {0, 1};
  ncclComm_t comms[kNumGpus];
  void* bufs[kNumGpus];
  hipStream_t streams[kNumGpus];
  ASSERT_EQ(ncclCommInitAll(comms, kNumGpus, devs), ncclSuccess);
  for (int i = 0; i < kNumGpus; i++) {
    ASSERT_EQ(hipSetDevice(i), hipSuccess);
    ASSERT_EQ(hipMalloc(&bufs[i], kCount * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipStreamCreate(&streams[i]), hipSuccess);
  }
  // Grouped: RCCL's DDA, CE 2-shot and GIN SDMA AllReduce paths, which emit no
  // collective profiler events, only run ungrouped.
  for (int it = 0; it < kIterations; it++) {
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    for (int i = 0; i < kNumGpus; i++)
      ASSERT_EQ(ncclAllReduce(bufs[i], bufs[i], kCount, ncclFloat, ncclSum, comms[i], streams[i]), ncclSuccess);
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
    for (int i = 0; i < kNumGpus; i++) ASSERT_EQ(hipStreamSynchronize(streams[i]), hipSuccess);
  }
  // The profiler thread turns kernel completions into records asynchronously, and teardown discards
  // any it has not reached yet. A fixed wait, since a periodic dump would drain the ring; sized for
  // debug and coverage builds.
  usleep(2 * 1000 * 1000);
  for (int i = 0; i < kNumGpus; i++) {
    ASSERT_EQ(ncclCommDestroy(comms[i]), ncclSuccess);
    EXPECT_EQ(hipFree(bufs[i]), hipSuccess);
    EXPECT_EQ(hipStreamDestroy(streams[i]), hipSuccess);
  }
  std::vector<std::string> lines;
  for (const auto& entry : std::filesystem::directory_iterator(dump, ec)) {
    std::ifstream in(entry.path());
    for (std::string line; std::getline(in, line);) lines.push_back(line);
  }
  std::filesystem::remove_all(dir, ec);
  check(lines);
}

} // namespace

// Isolated because the profiler plugin and its settings are latched by the first
// communicator a process creates.
TEST(InspectorRingDrop, DumpStatsReportDrops) {
  if (const std::string reason = inspectorSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
  RUN_ISOLATED_TEST("InspectorRingDrop.DumpStatsReportDrops", []() {
    runInspector([](const std::vector<std::string>& lines) {
      long long dropped = -1;
      for (const std::string& line : lines) {
        if (line.find("\"dump_stats\":") == std::string::npos) continue;
        const long long records = jsonField(line, "coll_records");
        EXPECT_GE(records, 0) << "dump_stats record without coll_records: " << line;
        EXPECT_LE(records, 1) << line;
        dropped = std::max(dropped, jsonField(line, "coll_dropped_total"));
      }
      ASSERT_NE(dropped, -1) << "no dump_stats record in " << lines.size() << " lines of Inspector output";
      EXPECT_GT(dropped, 0) << kIterations << " AllReduces per rank through a one-entry ring, none reported dropped";
    });
  });
}

// Control arm: the same run, checked only for coll_perf records, which separates a broken drop count
// from a broken harness.
TEST(InspectorRingDrop, WritesCollRecords) {
  if (const std::string reason = inspectorSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
  RUN_ISOLATED_TEST("InspectorRingDrop.WritesCollRecords", []() {
    runInspector([](const std::vector<std::string>& lines) {
      EXPECT_TRUE(std::any_of(lines.begin(), lines.end(), [](const std::string& line) {
        return line.find("\"coll_perf\":") != std::string::npos;
      })) << "no coll_perf record in " << lines.size() << " lines of Inspector output";
    });
  });
}

} // namespace RcclUnitTesting
