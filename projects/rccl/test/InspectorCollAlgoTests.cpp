/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Checks each Inspector "coll_perf" record names the algorithm and protocol RCCL chose (NCCL 2.32.6).

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <unistd.h>

#include <chrono>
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
#define RCCL_INSPECTOR_PLUGIN_NAME ""  // same, for the installed copy looked up by name
#endif

namespace RcclUnitTesting {
namespace {

constexpr int kNumGpus = 2;         // a one-rank AllReduce is a local copy with no profiler events
constexpr int kIterations = 4;
constexpr size_t kCount = 1 << 16;  // 256 KiB of floats, above the 8 KiB tracking floor

// MAX_STR_LEN in src/plugin/plugin_open.cc: NCCL_PROFILER_PLUGIN is copied into a buffer of this
// size, so a longer path is silently truncated and never loads.
constexpr size_t kPluginPathLimit = 255;

// Dump periodically, so the test can wait for a record instead of guessing at a sleep.
constexpr char kDumpIntervalUsecs[] = "50000";  // 50 ms
constexpr useconds_t kPollUsecs = 50 * 1000;
constexpr std::chrono::seconds kRecordTimeout{30};

// Pin the choice so the reported pair has exactly one expected value. Ring and Simple
// are available on every arch and comm, and NCCL_ALGO/NCCL_PROTO match these names
// case-insensitively against ncclAlgoStr/ncclProtoStr (graph/tuning.cc).
constexpr char kAlgoEnv[] = "Ring";
constexpr char kProtoEnv[] = "Simple";
// What the core reports for them through ncclAlgoToString/ncclProtoToString (collectives.cc).
constexpr char kExpectedAlgo[] = "RING";
constexpr char kExpectedProto[] = "SIMPLE";

// Names the file a child writes its skip reason to, since a GTEST_SKIP in an isolated child scores as a pass.
constexpr char kSkipFileEnv[] = "RCCL_UT_INSPECTOR_ALGO_SKIP_FILE";

// One Inspector run: the "coll_perf" lines it wrote, and whether it got far enough
// to produce them. `ran` stays false when the run skipped or handed its skip up,
// and the caller then asserts nothing.
struct InspectorRun {
  std::vector<std::string> collLines;
  bool ran = false;
};

// Absolute path of the Inspector plugin, or "" when it is nowhere this run can read.
// A packaged run has no build tree, so the target path only resolves in one of the two
// layouts; look for the installed copy relative to the test binary as well, the way
// ProfilerPluginCloseTests resolves its stub.
std::string inspectorPluginPath() {
  std::vector<std::filesystem::path> candidates;
  if (RCCL_INSPECTOR_PLUGIN_SO[0] != '\0') {
    candidates.emplace_back(RCCL_INSPECTOR_PLUGIN_SO);  // build tree
  }
  std::error_code ec;
  const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (!ec && RCCL_INSPECTOR_PLUGIN_NAME[0] != '\0') {
    const std::filesystem::path dir = exe.parent_path();
    candidates.push_back(dir / RCCL_INSPECTOR_PLUGIN_NAME);                                // beside the binary
    candidates.push_back(dir.parent_path() / RCCL_TEST_INSTALL_LIBDIR / RCCL_INSPECTOR_PLUGIN_NAME);  // install tree
  }
  for (const std::filesystem::path& candidate : candidates) {
    if (access(candidate.c_str(), R_OK) == 0) {
      return candidate.string();
    }
  }
  return "";
}

// String value of `key` in one line of the Inspector's compact JSON; `found` says whether the key is there.
std::string jsonStrField(const std::string& line, const std::string& key, bool& found) {
  const std::string tag = "\"" + key + "\":\"";
  const size_t pos = line.find(tag);
  found = pos != std::string::npos;
  if (!found) return "";
  const size_t start = pos + tag.size();
  return line.substr(start, line.find('"', start) - start);
}

// The Inspector's "coll_perf" lines in every dump file under `dir`; empty while it has written none.
std::vector<std::string> collPerfLines(const std::filesystem::path& dir) {
  std::vector<std::string> lines;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    std::ifstream in(entry.path());
    for (std::string line; std::getline(in, line);) {
      if (line.find("\"coll_perf\":") != std::string::npos) {
        lines.push_back(line);
      }
    }
  }
  return lines;
}

// Runs grouped AllReduces with the Inspector loaded and collects the "coll_perf" lines it wrote.
void runInspector(InspectorRun& run) {
  const std::string pluginPath = inspectorPluginPath();
  int nGpus = 0;
  if (hipGetDeviceCount(&nGpus) != hipSuccess || nGpus < kNumGpus) {
    SkipOrHandToParent(kSkipFileEnv, "requires 2 GPUs");
    return;
  }
  if (pluginPath.empty()) {
    SkipOrHandToParent(kSkipFileEnv, "Inspector plugin not in the build tree nor installed with the test binary");
    return;
  }

  char tmpl[] = "/tmp/rccl_inspector_algo_XXXXXX";
  ASSERT_NE(mkdtemp(tmpl), nullptr);
  const std::filesystem::path dir(tmpl), dump = dir / "dump", plugin = dir / "inspector.so";
  // RCCL gets the real path: the plugin resolves $ORIGIN, and so the libamdhip64 it dlopens by
  // name, from the path it was opened by, and a packaged plugin (RUNPATH=$ORIGIN) has no HIP next
  // to a link in /tmp. A path over the limit gets the short link anyway, which loads only where
  // the plugin finds HIP without $ORIGIN, as in a build tree.
  std::error_code ec;
  std::string pluginEnv = pluginPath;
  if (pluginPath.size() >= kPluginPathLimit) {
    pluginEnv = plugin.string();
    std::filesystem::create_symlink(pluginPath, plugin, ec);
    ASSERT_FALSE(ec) << ec.message();
  }
  setenv("NCCL_PROFILER_PLUGIN", pluginEnv.c_str(), 1);
  setenv("NCCL_INSPECTOR_ENABLE", "1", 1);
  setenv("NCCL_INSPECTOR_DUMP_DIR", dump.c_str(), 1);
  setenv("NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS", kDumpIntervalUsecs, 1);
  setenv("NCCL_INSPECTOR_REQUIRE_KERNEL_TIMING", "0", 1);
  setenv("NCCL_ALGO", kAlgoEnv, 1);
  setenv("NCCL_PROTO", kProtoEnv, 1);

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
    for (int i = 0; i < kNumGpus; i++) {
      ASSERT_EQ(ncclAllReduce(bufs[i], bufs[i], kCount, ncclFloat, ncclSum, comms[i], streams[i]), ncclSuccess);
    }
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
    for (int i = 0; i < kNumGpus; i++) ASSERT_EQ(hipStreamSynchronize(streams[i]), hipSuccess);
  }
  // The profiler thread turns kernel completions into records asynchronously and
  // teardown discards any it has not reached yet, so wait for a dump to carry one
  // rather than for a fixed delay that is either flaky or wasted.
  const auto deadline = std::chrono::steady_clock::now() + kRecordTimeout;
  while (collPerfLines(dump).empty() && std::chrono::steady_clock::now() < deadline) {
    usleep(kPollUsecs);
  }
  for (int i = 0; i < kNumGpus; i++) {
    ASSERT_EQ(ncclCommDestroy(comms[i]), ncclSuccess);
    EXPECT_EQ(hipFree(bufs[i]), hipSuccess);
    EXPECT_EQ(hipStreamDestroy(streams[i]), hipSuccess);
  }
  // Read after teardown: it flushes the records the last periodic dump missed, and
  // the dump file is then complete rather than mid-write.
  run.collLines = collPerfLines(dump);
  std::filesystem::remove_all(dir, ec);
  run.ran = true;
}

// Path a child hands its skip reason to the parent through; per-pid so parallel runs do not share one.
std::string skipFilePath(const char* test) {
  return std::string("/tmp/rccl_inspector_algo_skip_") + test + "_" + std::to_string(getpid());
}

} // namespace

// Isolated because the profiler plugin and its settings are latched by the first
// communicator a process creates.
TEST(InspectorCollAlgo, CollPerfCarriesAlgoProto) {
  // The child judges eligibility, since only it has the GPUs and the plugin; the skip is scored here.
  const std::string skipFile = skipFilePath("algoproto");
  remove(skipFile.c_str());
  RUN_ISOLATED_TESTS(ProcessIsolatedTestRunner::TestConfig("InspectorCollAlgo.CollPerfCarriesAlgoProto", []() {
    InspectorRun run;
    runInspector(run);
    if (!run.ran || testing::Test::HasFatalFailure() || testing::Test::IsSkipped()) return;
    ASSERT_FALSE(run.collLines.empty()) << "no coll_perf record in the Inspector output";
    for (const std::string& line : run.collLines) {
      bool hasAlgo = false, hasProto = false;
      const std::string algo = jsonStrField(line, "coll_algo", hasAlgo);
      const std::string proto = jsonStrField(line, "coll_proto", hasProto);
      EXPECT_TRUE(hasAlgo) << "coll_perf without coll_algo: " << line;
      EXPECT_TRUE(hasProto) << "coll_perf without coll_proto: " << line;
      // An exact match is the only pass: the core's unset fallback is "Unknown", the
      // Inspector's fallback for a null is "unknown", and the symmetric path leaves
      // the protocol empty -- none of which may reach a pinned Ring/Simple AllReduce.
      EXPECT_EQ(algo, kExpectedAlgo) << "coll_algo is not the pinned algorithm: " << line;
      EXPECT_EQ(proto, kExpectedProto) << "coll_proto is not the pinned protocol: " << line;
    }
  }).withEnvironment({{kSkipFileEnv, skipFile}}));
  const std::string reason = TakeHandedSkip(skipFile);
  if (!reason.empty()) {
    GTEST_SKIP() << reason;
  }
}

// Control arm: on a tree without the feature this still passes while
// CollPerfCarriesAlgoProto fails, which separates missing fields from a broken harness.
TEST(InspectorCollAlgo, WritesCollRecords) {
  const std::string skipFile = skipFilePath("writescoll");
  remove(skipFile.c_str());
  RUN_ISOLATED_TESTS(ProcessIsolatedTestRunner::TestConfig("InspectorCollAlgo.WritesCollRecords", []() {
    InspectorRun run;
    runInspector(run);
    if (!run.ran || testing::Test::HasFatalFailure() || testing::Test::IsSkipped()) return;
    EXPECT_FALSE(run.collLines.empty()) << "no coll_perf record in the Inspector output";
  }).withEnvironment({{kSkipFileEnv, skipFile}}));
  const std::string reason = TakeHandedSkip(skipFile);
  if (!reason.empty()) {
    GTEST_SKIP() << reason;
  }
}

} // namespace RcclUnitTesting
