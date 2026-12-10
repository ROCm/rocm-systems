/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// InspectorUserTag: coll_perf records carry ncclCollConfig_t::userProfilerTag as the decimal
// string "coll_user_tag" (plugins/profiler/inspector, NCCL 2.32.6; the in-tree plugin exports
// ncclProfiler_v8).

#include <gtest/gtest.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "common/GpuCountProbe.hpp"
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
constexpr int kIterations = 4;
constexpr size_t kCount = 1 << 16;  // 256 KiB of floats, above the 8 KiB tracking floor

// Dump often enough that the records are on disk while the communicators are still up, so the test
// waits for the data it needs instead of for a fixed duration.
constexpr char kDumpIntervalUsecs[] = "5000";
constexpr auto kDumpPollInterval = std::chrono::milliseconds(20);
constexpr auto kDumpDeadline = std::chrono::seconds(60);

// MAX_STR_LEN in src/plugin/plugin_open.cc: NCCL_PROFILER_PLUGIN is copied into a buffer of this
// size, so a longer path is silently truncated and never loads.
constexpr size_t kPluginPathLimit = 255;

// Above 2^53, so a tag that went through a double would not print back the same, and with the
// most-significant bit clear because nccl.h.in:229-232 reserves values >= 0x8000000000000000 for
// possible future predefined tags.
constexpr uint64_t kUserTagBase = 0x7EDCBA9876543210ULL;

// A tag of its own per iteration: a record that carried a sticky per-communicator value, or the
// previous call's tag, then matches no expected tag or leaves one unseen.
uint64_t userTagFor(int iteration) {
  return kUserTagBase + (static_cast<uint64_t>(iteration) << 8);
}

std::string collUserTagField(uint64_t tag) {
  return "\"coll_user_tag\":\"" + std::to_string(tag) + "\"";
}

// In the build tree the plugin is at the path CMake compiled in; in an install it is in the library
// directory beside the test binary. Check both so the test runs from either layout.
//
// Both candidates are tested with is_regular_file rather than exists: with the Inspector not
// built, both macros below are "", and <prefix>/lib/"" is the library directory itself, which
// does exist. Only a regular file is a plugin to load.
std::string inspectorPluginPath() {
  std::error_code ec;
  const std::filesystem::path built(RCCL_INSPECTOR_PLUGIN_SO);
  if (std::filesystem::is_regular_file(built, ec)) return built.string();

  const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (ec) return "";
  const std::filesystem::path installed =
      exe.parent_path().parent_path() / RCCL_TEST_INSTALL_LIBDIR / RCCL_INSPECTOR_PLUGIN_NAME;
  if (std::filesystem::is_regular_file(installed, ec)) return installed.string();
  return "";
}

// Call in the parent before RUN_ISOLATED_TEST: a GTEST_SKIP inside the isolated child is scored as
// a pass, so a skip decided there would report both tests as PASSED without running them.
std::string inspectorSkipReason() {
  if (std::getenv(ProcessIsolatedTestRunner::kReexecMarkerEnvVar) == nullptr) {
    const int nGpus = gpuCountViaFreshImage();
    if (nGpus != kGpuCountProbeFailed && nGpus < kNumGpus) {
      return "requires " + std::to_string(kNumGpus) + " GPUs";
    }
  }
  if (inspectorPluginPath().empty()) return "Inspector plugin not built";
  return "";
}

// Every "coll_perf" line the Inspector has written to @p dump so far.
std::vector<std::string> readCollLines(const std::filesystem::path& dump) {
  std::vector<std::string> lines;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(dump, ec)) {
    std::ifstream in(entry.path());
    for (std::string line; std::getline(in, line);) {
      if (line.find("\"coll_perf\":") != std::string::npos) lines.push_back(line);
    }
  }
  return lines;
}

bool allTagsSeen(const std::vector<std::string>& collLines) {
  for (int it = 0; it < kIterations; it++) {
    const std::string field = collUserTagField(userTagFor(it));
    const bool seen = std::any_of(collLines.begin(), collLines.end(), [&field](const std::string& line) {
      return line.find(field) != std::string::npos;
    });
    if (!seen) return false;
  }
  return true;
}

// Runs one tagged AllReduce per iteration on two ranks and returns the "coll_perf" lines the
// Inspector wrote for them. The profiler thread turns kernel completions into records
// asynchronously, so this waits for every tag to appear rather than for a fixed duration; a slow
// node takes longer instead of losing records to teardown.
void runTaggedAllReduces(std::vector<std::string>& collLines) {
  const std::string pluginPath = inspectorPluginPath();
  ASSERT_FALSE(pluginPath.empty()) << "Inspector plugin not found";

  char tmpl[] = "/tmp/rccl_inspector_tag_XXXXXX";
  ASSERT_NE(mkdtemp(tmpl), nullptr);
  const std::filesystem::path dir(tmpl), dump = dir / "dump";
  std::error_code ec;
  std::filesystem::create_directories(dump, ec);
  ASSERT_FALSE(ec) << ec.message();

  // RCCL gets the real path: the plugin resolves $ORIGIN, and so the libamdhip64 it dlopens by
  // name, from the path it was opened by, and a packaged plugin (RUNPATH=$ORIGIN) has no HIP next
  // to a link in /tmp. A path over the limit gets the short link anyway, which loads only where
  // the plugin finds HIP without $ORIGIN, as in a build tree.
  std::string pluginEnv = pluginPath;
  const bool viaLink = pluginPath.size() >= kPluginPathLimit;
  if (viaLink) {
    pluginEnv = (dir / "inspector.so").string();
    std::filesystem::create_symlink(pluginPath, pluginEnv, ec);
    ASSERT_FALSE(ec) << ec.message();
  }
  setenv("NCCL_PROFILER_PLUGIN", pluginEnv.c_str(), 1);
  setenv("NCCL_INSPECTOR_ENABLE", "1", 1);
  setenv("NCCL_INSPECTOR_DUMP_DIR", dump.c_str(), 1);
  setenv("NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS", kDumpIntervalUsecs, 1);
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
    ncclCollConfig_t config = NCCL_COLLCONFIG_INITIALIZER;
    config.userProfilerTag = userTagFor(it);
    ASSERT_EQ(ncclGroupStart(), ncclSuccess);
    for (int i = 0; i < kNumGpus; i++) {
      ASSERT_EQ(ncclAllReduceConfig(bufs[i], bufs[i], kCount, ncclFloat, ncclSum, comms[i], streams[i], &config),
                ncclSuccess);
    }
    ASSERT_EQ(ncclGroupEnd(), ncclSuccess);
    for (int i = 0; i < kNumGpus; i++) ASSERT_EQ(hipStreamSynchronize(streams[i]), hipSuccess);
  }

  // Poll while the communicators are still up: teardown discards records the profiler thread has
  // not reached yet, so waiting for them here is what keeps a slow node from losing them.
  const auto deadline = std::chrono::steady_clock::now() + kDumpDeadline;
  while (std::chrono::steady_clock::now() < deadline) {
    collLines = readCollLines(dump);
    if (allTagsSeen(collLines)) break;
    std::this_thread::sleep_for(kDumpPollInterval);
  }
  if (!allTagsSeen(collLines)) {
    // A plugin that fails to initialise stays loaded but inert, and says nothing at the default log level.
    fprintf(stderr,
            "InspectorUserTag: not every tag reached the dump (%zu coll_perf records). Plugin: %s%s. "
            "Rerun with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,PROFILE and look for 'Inspector Init Failed'.\n",
            collLines.size(), pluginEnv.c_str(), viaLink ? " (link to the real path)" : "");
  }

  for (int i = 0; i < kNumGpus; i++) {
    ASSERT_EQ(ncclCommDestroy(comms[i]), ncclSuccess);
    EXPECT_EQ(hipFree(bufs[i]), hipSuccess);
    EXPECT_EQ(hipStreamDestroy(streams[i]), hipSuccess);
  }
  // Teardown flushes whatever the last periodic dump did not cover.
  collLines = readCollLines(dump);
  std::filesystem::remove_all(dir, ec);
}

} // namespace

// Isolated because the profiler plugin and its settings are latched by the first
// communicator a process creates.
TEST(InspectorUserTag, WritesCollRecords) {
  if (const std::string reason = inspectorSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
  RUN_ISOLATED_TEST("InspectorUserTag.WritesCollRecords", []() {
    std::vector<std::string> collLines;
    runTaggedAllReduces(collLines);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_FALSE(collLines.empty()) << "no coll_perf record in the Inspector output";
  });
}

TEST(InspectorUserTag, CollRecordsCarryUserTag) {
  if (const std::string reason = inspectorSkipReason(); !reason.empty()) GTEST_SKIP() << reason;
  RUN_ISOLATED_TEST("InspectorUserTag.CollRecordsCarryUserTag", []() {
    std::vector<std::string> collLines;
    runTaggedAllReduces(collLines);
    if (::testing::Test::HasFatalFailure()) return;
    ASSERT_FALSE(collLines.empty()) << "no coll_perf record in the Inspector output";

    // Every record carries one of the tags the test set, and every tag reaches a record: a value
    // latched per communicator, or carried over from the previous call, fails one or the other.
    std::set<uint64_t> seen;
    for (const std::string& line : collLines) {
      bool matched = false;
      for (int it = 0; it < kIterations; it++) {
        const uint64_t tag = userTagFor(it);
        if (line.find(collUserTagField(tag)) == std::string::npos) continue;
        seen.insert(tag);
        matched = true;
        break;
      }
      EXPECT_TRUE(matched) << "coll_perf record carries no tag this test set: " << line;
    }
    for (int it = 0; it < kIterations; it++) {
      EXPECT_TRUE(seen.count(userTagFor(it)) != 0)
          << "no coll_perf record carries the tag of iteration " << it << " ("
          << collUserTagField(userTagFor(it)) << ") in " << collLines.size() << " records";
    }
  });
}

} // namespace RcclUnitTesting
