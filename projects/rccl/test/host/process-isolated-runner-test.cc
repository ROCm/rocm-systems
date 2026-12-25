/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only tests for test/common/ProcessIsolatedTestRunner.cpp itself.

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include <gtest/gtest.h>

#include "../common/GpuCountProbe.hpp"
#include "../common/ProcessIsolatedTestRunner.hpp"
#include "../common/ScopedEnvVar.hpp"
#include "ScopedHook.h"
#include "fakes/hip_fakes.h"

namespace {

constexpr const char* kMarkerEnvVar = "RCCL_PIT_TEST_MARKER";

using RcclUnitTesting::ScopedEnvVar;
using RcclUnitTesting::gpuCountViaFreshImage;
using RcclUnitTesting::kGpuCountProbeFailed;

// hip_fakes.cc compiles in g_deviceCount = 8.
constexpr int kFakeDeviceCount = 8;

}  // namespace

// The pool clamp silently keeps the unclamped pool on kGpuCountProbeFailed, so a probe that
// always failed would not show up in any other test.
TEST(ProcessIsolatedRunnerMicrotest, GpuCountProbe_ReportsTheCountHipReports) {
  EXPECT_EQ(kFakeDeviceCount, gpuCountViaFreshImage());
}

// The probe re-execs, so it reads the fresh image's own fake and not this process's seam.
TEST(ProcessIsolatedRunnerMicrotest, GpuCountProbe_IgnoresTheCallersHipSeam) {
  ScopedHook count(g_hipGetDeviceCount, [](int* c) {
    if (c) *c = 1;
    return hipSuccess;
  });
  EXPECT_EQ(kFakeDeviceCount, gpuCountViaFreshImage());
  EXPECT_EQ(count.calls, 0) << "the probe called HIP in this process instead of a fresh image";
}

// gtest assigns the child's single filtered test to shard 0, so a non-zero shard index must not reach the child.
TEST(ProcessIsolatedRunnerMicrotest, NonZeroShard_ChildStillRunsBody) {
  // Private 0700 dir so another local user cannot pre-plant a symlink at the marker or status-file path.
  std::string dir = ::testing::TempDir() + "rccl_pit_XXXXXX";
  // The re-exec child re-enters this body only to reach its lambda and then _exit()s, so it must not create a dir.
  if (std::getenv(RcclUnitTesting::ProcessIsolatedTestRunner::kReexecMarkerEnvVar) == nullptr) {
    ASSERT_NE(nullptr, mkdtemp(&dir[0])) << "mkdtemp failed under " << ::testing::TempDir();
  }
  const std::string marker = dir + "/marker";
  const std::string statusFile = dir + "/shard_status";
  {
    ScopedEnvVar totalShards("GTEST_TOTAL_SHARDS", "2");
    ScopedEnvVar shardIndex("GTEST_SHARD_INDEX", "1");
    // Set after this process's gtest started, so only a child that inherits it would create the file.
    ScopedEnvVar shardStatusFile("GTEST_SHARD_STATUS_FILE", statusFile.c_str());
    RUN_ISOLATED_TEST_WITH_ENV(
      "Pit_NonZeroShard_ChildStillRunsBody",
      []() {
        const char* path = std::getenv(kMarkerEnvVar);
        ASSERT_NE(nullptr, path);
        std::FILE* f = std::fopen(path, "w");
        ASSERT_NE(nullptr, f);
        std::fclose(f);
      },
      {{kMarkerEnvVar, marker}});
  }
  const bool markerWritten = access(marker.c_str(), F_OK) == 0;
  const bool statusFileWritten = access(statusFile.c_str(), F_OK) == 0;
  std::remove(marker.c_str());
  std::remove(statusFile.c_str());
  rmdir(dir.c_str());
  EXPECT_TRUE(markerWritten) << "isolated body never ran: the child ran 0 tests and exited 0";
  EXPECT_FALSE(statusFileWritten) << "child inherited GTEST_SHARD_STATUS_FILE and its gtest wrote the status file";
}
