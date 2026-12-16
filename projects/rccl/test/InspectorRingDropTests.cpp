/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// InspectorRingDrop: the Inspector profiler plugin counts completed collectives
// that overflow its per-communicator ring before a dump drains them, and each
// JSON dump carries a per-communicator "dump_stats" record with those counts
// (plugins/profiler/inspector, NCCL 2.32.3). WritesCollRecords is the control:
// the same run, checked only for the Inspector writing coll_perf records at all.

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

#include "common/IsolatedChildSkip.hpp"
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

// MAX_STR_LEN in src/plugin/plugin_open.cc: a longer NCCL_PROFILER_PLUGIN is truncated and never loads.
constexpr size_t kPluginPathLimit = 255;

// Names the file the child hands its skip reason to the parent through, since a GTEST_SKIP in an
// isolated child is scored as a pass.
constexpr char kSkipFileEnv[] = "RCCL_UT_INSPECTOR_DROP_SKIP_FILE";

// Where the plugin can be: installed in the library directory beside the test binary (in a build
// tree that is the build output itself), then the compiled-in build-tree path.
std::vector<std::filesystem::path> inspectorPluginCandidates() {
  std::vector<std::filesystem::path> candidates;
  std::error_code ec;
  const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (!ec && RCCL_INSPECTOR_PLUGIN_NAME[0] != '\0') {
    candidates.push_back(exe.parent_path().parent_path() / RCCL_TEST_INSTALL_LIBDIR / RCCL_INSPECTOR_PLUGIN_NAME);
  }
  const std::filesystem::path built = std::filesystem::path(RCCL_INSPECTOR_PLUGIN_SO).lexically_normal();
  if (!built.empty() && (candidates.empty() || candidates.front().lexically_normal() != built)) {
    candidates.push_back(built);
  }
  return candidates;
}

// The first candidate that is a readable file, or "".
std::string inspectorPluginPath() {
  for (const std::filesystem::path& candidate : inspectorPluginCandidates()) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(candidate, ec) && access(candidate.c_str(), R_OK) == 0) {
      return candidate.string();
    }
  }
  return "";
}

// The parent's skip, decided before it starts the child. Always "" in the child, which re-runs the
// TEST body: a skip there would score as a pass, and a plugin it cannot find fails in runInspector.
std::string inspectorSkipReason() {
  if (std::getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) != nullptr) return "";
  if (RCCL_INSPECTOR_PLUGIN_NAME[0] == '\0') return "Inspector plugin not built";
  if (!inspectorPluginPath().empty()) return "";
  std::string reason = "Inspector plugin built but not readable at any of:";
  for (const std::filesystem::path& candidate : inspectorPluginCandidates()) reason += " " + candidate.string();
  return reason;
}

// A new empty file for the child to write its skip reason to. mkstemp, so no file planted under a
// predictable name can turn the run into a skip. Not made in the child, which never reads it.
std::string makeSkipFile() {
  if (std::getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) != nullptr) return "";
  char tmpl[] = "/tmp/rccl_inspector_drop_skip_XXXXXX";
  const int fd = mkstemp(tmpl);
  if (fd < 0) {
    ADD_FAILURE() << "mkstemp failed for the skip file";
    return "";
  }
  close(fd);
  return tmpl;
}

// Removes a directory tree on scope exit, so a failed ASSERT does not leave it in /tmp.
struct RemoveDirOnExit {
  std::filesystem::path dir;
  ~RemoveDirOnExit() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

// Integer value of `key` in one line of the Inspector's compact JSON, or -1.
long long jsonField(const std::string& line, const std::string& key) {
  const std::string tag = "\"" + key + "\":";
  const size_t pos = line.find(tag);
  return pos == std::string::npos ? -1 : std::strtoll(line.c_str() + pos + tag.size(), nullptr, 10);
}

// Runs kIterations AllReduces per rank through a one-entry collective ring that only
// communicator teardown drains, then hands the JSON the Inspector wrote to `check`.
void runInspector(void (*check)(const std::vector<std::string>& lines)) {
  // Counted here, where HIP starts anyway; a skip is handed to the parent.
  int nGpus = 0;
  if (hipGetDeviceCount(&nGpus) != hipSuccess || nGpus < kNumGpus) {
    SkipOrHandToParent(kSkipFileEnv, "requires " + std::to_string(kNumGpus) + " GPUs");
    return;
  }
  const std::string pluginPath = inspectorPluginPath();
  ASSERT_FALSE(pluginPath.empty()) << "Inspector plugin not found";

  char tmpl[] = "/tmp/rccl_inspector_drop_XXXXXX";
  ASSERT_NE(mkdtemp(tmpl), nullptr);
  const std::filesystem::path dir(tmpl), dump = dir / "dump";
  const RemoveDirOnExit cleanup{dir};
  // The real path, since a packaged plugin finds HIP through $ORIGIN. A link in /tmp only when RCCL
  // cannot take the path as is: over the limit, or with a ',' that NCCL_PROFILER_PLUGIN splits on.
  std::error_code ec;
  std::string pluginEnv = pluginPath;
  if (pluginPath.size() >= kPluginPathLimit || pluginPath.find(',') != std::string::npos) {
    pluginEnv = (dir / "inspector.so").string();
    std::filesystem::create_symlink(pluginPath, pluginEnv, ec);
    ASSERT_FALSE(ec) << ec.message();
  }
  setenv("NCCL_PROFILER_PLUGIN", pluginEnv.c_str(), 1);
  setenv("NCCL_INSPECTOR_ENABLE", "1", 1);
  // Pinned rather than left to the default: it makes the Inspector ask for gpuClockSync, so NCCL
  // runs its GPU clock probe (ncclProfClockProbeKernel).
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
  // The profiler thread turns kernel completions into records asynchronously, and
  // teardown discards any it has not reached yet.
  usleep(500 * 1000);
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
  check(lines);
}

} // namespace

// Isolated because the profiler plugin and its settings are latched by the first
// communicator a process creates.
TEST(InspectorRingDrop, DumpStatsReportDrops) {
  if (const std::string reason = inspectorSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
  const std::string skipFile = makeSkipFile();
  RUN_ISOLATED_TESTS(ProcessIsolatedTestRunner::TestConfig("InspectorRingDrop.DumpStatsReportDrops", []() {
    runInspector([](const std::vector<std::string>& lines) {
      long long dropped = -1;
      for (const std::string& line : lines) {
        if (line.find("\"dump_stats\":") == std::string::npos) continue;
        EXPECT_LE(jsonField(line, "coll_records"), 1) << line;
        dropped = std::max(dropped, jsonField(line, "coll_dropped_total"));
      }
      ASSERT_NE(dropped, -1) << "no dump_stats record in " << lines.size() << " lines of Inspector output";
      EXPECT_GT(dropped, 0) << kIterations << " AllReduces per rank through a one-entry ring, none reported dropped";
    });
  }).withEnvironment({{kSkipFileEnv, skipFile}}));
  if (const std::string reason = TakeHandedSkip(skipFile); !reason.empty()) GTEST_SKIP() << reason;
}

TEST(InspectorRingDrop, WritesCollRecords) {
  if (const std::string reason = inspectorSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
  const std::string skipFile = makeSkipFile();
  RUN_ISOLATED_TESTS(ProcessIsolatedTestRunner::TestConfig("InspectorRingDrop.WritesCollRecords", []() {
    runInspector([](const std::vector<std::string>& lines) {
      EXPECT_TRUE(std::any_of(lines.begin(), lines.end(), [](const std::string& line) {
        return line.find("\"coll_perf\":") != std::string::npos;
      })) << "no coll_perf record in " << lines.size() << " lines of Inspector output";
    });
  }).withEnvironment({{kSkipFileEnv, skipFile}}));
  if (const std::string reason = TakeHandedSkip(skipFile); !reason.empty()) GTEST_SKIP() << reason;
}

} // namespace RcclUnitTesting
