/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only tests for test/common/ProcessIsolatedTestRunner.cpp itself.

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include "../common/GpuCountProbe.hpp"
#include "../common/ProcessIsolatedTestRunner.hpp"
#include "../common/ScopedEnv.hpp"
#include "ScopedHook.h"
#include "fakes/hip_fakes.h"

namespace {

constexpr const char* kMarkerEnvVar = "RCCL_PIT_TEST_MARKER";

using RcclUnitTesting::ScopedEnv;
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
    ScopedEnv totalShards("GTEST_TOTAL_SHARDS", "2");
    ScopedEnv shardIndex("GTEST_SHARD_INDEX", "1");
    // Set after this process's gtest started, so only a child that inherits it would create the file.
    ScopedEnv shardStatusFile("GTEST_SHARD_STATUS_FILE", statusFile.c_str());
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

namespace {

using ::testing::TestPartResult;

// Whether this process is the re-exec child of an isolated test. It re-enters the TEST body, so it must not install
// the observer below: a body failure that the observer swallowed would reach the runner as a pass.
bool isReexecChild() {
  return std::getenv(RcclUnitTesting::ProcessIsolatedTestRunner::kReexecMarkerEnvVar) != nullptr;
}

// What the parent's gtest records while it runs the isolated bodies, kept apart from the real test result so that
// a case can check for a skip without being skipped itself.
class ObservedParts {
 public:
  ObservedParts() {
    if (!isReexecChild()) observer_.emplace(&parts_);
  }
  // Stops observing; later checks report to the real test again.
  void stop() { observer_.reset(); }
  int count(TestPartResult::Type type) const {
    int n = 0;
    for (int i = 0; i < parts_.size(); ++i) n += parts_.GetTestPartResult(i).type() == type;
    return n;
  }
  int failures() const { return count(TestPartResult::kNonFatalFailure) + count(TestPartResult::kFatalFailure); }
  // The first recorded skip, or nullptr.
  const TestPartResult* firstSkip() const {
    for (int i = 0; i < parts_.size(); ++i) {
      if (parts_.GetTestPartResult(i).skipped()) return &parts_.GetTestPartResult(i);
    }
    return nullptr;
  }
  std::string text() const {
    std::string all;
    for (int i = 0; i < parts_.size(); ++i) all += std::string(parts_.GetTestPartResult(i).message()) + "\n";
    return all;
  }

 private:
  ::testing::TestPartResultArray parts_;
  std::optional<::testing::ScopedFakeTestPartResultReporter> observer_;
};

// A private 0700 dir for marker files, made in the parent only: the re-exec child re-enters the TEST body.
std::string makePrivateDir() {
  std::string dir = ::testing::TempDir() + "rccl_pit_XXXXXX";
  if (!isReexecChild() && mkdtemp(&dir[0]) == nullptr) ADD_FAILURE() << "mkdtemp failed under " << ::testing::TempDir();
  return dir;
}

}  // namespace

// A child that skips must make the parent report a skip at the child's GTEST_SKIP line, with its reason.
TEST(ProcessIsolatedRunnerMicrotest, ChildSkip_ParentReportsSkippedWithReason) {
  ObservedParts seen;
  const int skipLine = __LINE__ + 1;
  RUN_ISOLATED_TEST("Pit_ChildSkip", []() { GTEST_SKIP() << "no GPU on this node"; });
  seen.stop();
  EXPECT_EQ(1, seen.count(TestPartResult::kSkip)) << seen.text();
  EXPECT_EQ(0, seen.failures()) << seen.text();
  EXPECT_NE(std::string::npos, seen.text().find("'Pit_ChildSkip' skipped: no GPU on this node")) << seen.text();
  const TestPartResult* skip = seen.firstSkip();
  ASSERT_NE(nullptr, skip);
  EXPECT_NE(nullptr, std::strstr(skip->file_name(), "process-isolated-runner-test.cc")) << skip->file_name();
  EXPECT_EQ(skipLine, skip->line_number());
}

// A child that fails must still fail the parent, and not be reported as a skip.
TEST(ProcessIsolatedRunnerMicrotest, ChildFailure_ParentStillFails) {
  ObservedParts seen;
  RUN_ISOLATED_TEST("Pit_ChildFail", []() { ADD_FAILURE() << "boom"; });
  seen.stop();
  EXPECT_EQ(0, seen.count(TestPartResult::kSkip)) << seen.text();
  EXPECT_EQ(1, seen.failures()) << seen.text();
}

// A child that passes must leave the parent's result untouched.
TEST(ProcessIsolatedRunnerMicrotest, ChildPass_ParentRecordsNothing) {
  ObservedParts seen;
  RUN_ISOLATED_TEST("Pit_ChildPass", []() { EXPECT_TRUE(true); });
  seen.stop();
  EXPECT_EQ(0, seen.count(TestPartResult::kSkip) + seen.failures()) << seen.text();
}

// A child that did work before it skipped is skipped: gtest scores that body as skipped, and the parent agrees.
TEST(ProcessIsolatedRunnerMicrotest, ChildWorksThenSkips_ParentReportsSkipped) {
  const std::string dir = makePrivateDir();
  const std::string marker = dir + "/first_half_ran";
  ObservedParts seen;
  RUN_ISOLATED_TEST_WITH_ENV(
      "Pit_ChildWorkThenSkip",
      []() {
        std::FILE* f = std::fopen(std::getenv(kMarkerEnvVar), "w");
        ASSERT_NE(nullptr, f);
        std::fclose(f);
        GTEST_SKIP() << "second half needs a peer";
      },
      {{kMarkerEnvVar, marker}});
  seen.stop();
  const bool firstHalfRan = access(marker.c_str(), F_OK) == 0;
  std::remove(marker.c_str());
  rmdir(dir.c_str());
  EXPECT_TRUE(firstHalfRan) << "the child skipped before doing its work";
  EXPECT_EQ(1, seen.count(TestPartResult::kSkip)) << seen.text();
  EXPECT_EQ(0, seen.failures()) << seen.text();
}

// A child that failed a check and then skipped has failed: a skip never hides a failure.
TEST(ProcessIsolatedRunnerMicrotest, ChildFailsThenSkips_ParentFails) {
  ObservedParts seen;
  RUN_ISOLATED_TEST("Pit_ChildFailThenSkip", []() {
    ADD_FAILURE() << "check failed";
    GTEST_SKIP() << "gave up after the failure";
  });
  seen.stop();
  EXPECT_EQ(0, seen.count(TestPartResult::kSkip)) << seen.text();
  EXPECT_EQ(1, seen.failures()) << seen.text();
}

// With several isolated bodies in one parent test, a skip among passes skips the parent test.
TEST(ProcessIsolatedRunnerMicrotest, SeveralChildren_SkipAmongPassesSkips) {
  using Runner = RcclUnitTesting::ProcessIsolatedTestRunner;
  ObservedParts seen;
  RUN_ISOLATED_TESTS(Runner::TestConfig("Pit_Many_Pass", []() { EXPECT_TRUE(true); }),
                     Runner::TestConfig("Pit_Many_Skip", []() { GTEST_SKIP() << "skipped child"; }));
  seen.stop();
  EXPECT_EQ(1, seen.count(TestPartResult::kSkip)) << seen.text();
  EXPECT_EQ(0, seen.failures()) << seen.text();
}

// Each skipped child is recorded once, under its own name.
TEST(ProcessIsolatedRunnerMicrotest, SeveralChildren_OneSkipPerSkippedChild) {
  using Runner = RcclUnitTesting::ProcessIsolatedTestRunner;
  ObservedParts seen;
  RUN_ISOLATED_TESTS(Runner::TestConfig("Pit_Two_SkipA", []() { GTEST_SKIP() << "reason A"; }),
                     Runner::TestConfig("Pit_Two_SkipB", []() { GTEST_SKIP() << "reason B"; }));
  seen.stop();
  EXPECT_EQ(2, seen.count(TestPartResult::kSkip)) << seen.text();
  EXPECT_EQ(0, seen.failures()) << seen.text();
  EXPECT_NE(std::string::npos, seen.text().find("'Pit_Two_SkipA' skipped: reason A")) << seen.text();
  EXPECT_NE(std::string::npos, seen.text().find("'Pit_Two_SkipB' skipped: reason B")) << seen.text();
}

// A failure anywhere fails the parent test, with no skip recorded.
TEST(ProcessIsolatedRunnerMicrotest, SeveralChildren_FailureAmongSkipsFailsWithoutSkip) {
  using Runner = RcclUnitTesting::ProcessIsolatedTestRunner;
  ObservedParts seen;
  RUN_ISOLATED_TESTS(Runner::TestConfig("Pit_Many_Skip", []() { GTEST_SKIP() << "skipped child"; }),
                     Runner::TestConfig("Pit_Many_Fail", []() { ADD_FAILURE() << "failing child"; }));
  seen.stop();
  EXPECT_EQ(0, seen.count(TestPartResult::kSkip)) << seen.text();
  EXPECT_EQ(1, seen.failures()) << seen.text();
}

// The summary API counts a skipped child and keeps its reason and source line, and leaves the caller unskipped.
TEST(ProcessIsolatedRunnerMicrotest, SummaryApi_CountsSkipWithoutSkippingTheCaller) {
  using Runner = RcclUnitTesting::ProcessIsolatedTestRunner;
  Runner::registerTest("Pit_Summary_Skip", []() { GTEST_SKIP() << "needs two GPUs"; });
  Runner::registerTest("Pit_Summary_Pass", []() { EXPECT_TRUE(true); });
  const Runner::Summary summary = Runner::executeAllTestsWithSummary();
  EXPECT_TRUE(summary.ok());
  EXPECT_EQ(1u, summary.passed);
  EXPECT_EQ(1u, summary.skipped);
  ASSERT_EQ(1u, summary.skips.size());
  EXPECT_EQ("Pit_Summary_Skip", summary.skips[0].testName);
  EXPECT_EQ("needs two GPUs", summary.skips[0].reason);
  EXPECT_NE(std::string::npos, summary.skips[0].file.find("process-isolated-runner-test.cc")) << summary.skips[0].file;
  EXPECT_GT(summary.skips[0].line, 0);
}

// A reason with newlines, tabs and backslashes reaches the parent unchanged.
TEST(ProcessIsolatedRunnerMicrotest, SkipReason_KeepsNewlinesTabsAndBackslashes) {
  using Runner = RcclUnitTesting::ProcessIsolatedTestRunner;
  Runner::registerTest("Pit_Reason_Skip", []() { GTEST_SKIP() << "first line\nsecond\t\\n line"; });
  const Runner::Summary summary = Runner::executeAllTestsWithSummary();
  ASSERT_EQ(1u, summary.skips.size());
  EXPECT_EQ("first line\nsecond\t\\n line", summary.skips[0].reason);
}

// The reason travels on its own pipe, so a child that redirected its stdout still reports it.
TEST(ProcessIsolatedRunnerMicrotest, SkipReason_ArrivesWhileChildStdoutIsRedirected) {
  using Runner = RcclUnitTesting::ProcessIsolatedTestRunner;
  Runner::registerTest("Pit_Redirected_Skip", []() {
    ::testing::internal::CaptureStdout();
    GTEST_SKIP() << "stdout was captured";
  });
  const Runner::Summary summary = Runner::executeAllTestsWithSummary();
  ASSERT_EQ(1u, summary.skips.size());
  EXPECT_EQ("stdout was captured", summary.skips[0].reason);
}

// An oversized reason is cut short rather than filling the pipe and hanging the child.
TEST(ProcessIsolatedRunnerMicrotest, SkipReason_OversizedIsTruncated) {
  using Runner = RcclUnitTesting::ProcessIsolatedTestRunner;
  Runner::registerTest(Runner::TestConfig("Pit_Huge_Skip", []() { GTEST_SKIP() << std::string(256 * 1024, 'x'); })
                           .withTimeout(std::chrono::seconds(60)));
  const Runner::Summary summary = Runner::executeAllTestsWithSummary();
  ASSERT_EQ(1u, summary.skips.size());
  EXPECT_FALSE(summary.skips[0].reason.empty());
  EXPECT_LT(summary.skips[0].reason.size(), 4096u);
  EXPECT_EQ(std::string::npos, summary.skips[0].reason.find_first_not_of('x'));
}

// A child that skips in the TEST body before it reaches its isolated body is a skip too, not a pass.
TEST(ProcessIsolatedRunnerMicrotest, ChildSkipsBeforeIsolatedBody_ParentReportsSkipped) {
  if (isReexecChild()) GTEST_SKIP() << "skipped on the way in";
  ObservedParts seen;
  RUN_ISOLATED_TEST("Pit_SkipOnTheWayIn", []() { ADD_FAILURE() << "the isolated body must not run"; });
  seen.stop();
  EXPECT_EQ(1, seen.count(TestPartResult::kSkip)) << seen.text();
  EXPECT_EQ(0, seen.failures()) << seen.text();
  EXPECT_NE(std::string::npos, seen.text().find("'Pit_SkipOnTheWayIn' skipped: skipped on the way in")) << seen.text();
}

// Children that run at the same time each report their own reason, under their own name.
TEST(ProcessIsolatedRunnerMicrotest, ParallelChildren_EachKeepsItsOwnSkipReason) {
  using Runner = RcclUnitTesting::ProcessIsolatedTestRunner;
  constexpr int kChildren = 6;
  for (int i = 0; i < kChildren; ++i) {
    Runner::registerTest(Runner::TestConfig("Pit_Parallel_Skip" + std::to_string(i), [i]() {
                           GTEST_SKIP() << "reason " << i;
                         }).withNumGpus(Runner::TestConfig::kCpuOnly));
  }
  Runner::ExecutionOptions options;
  options.maxParallelJobs = kChildren;
  const Runner::Summary summary = Runner::executeAllTestsWithSummary(options);
  EXPECT_TRUE(summary.ok());
  ASSERT_EQ(static_cast<size_t>(kChildren), summary.skips.size());
  for (const auto& skip : summary.skips) {
    EXPECT_EQ("reason " + skip.testName.substr(std::strlen("Pit_Parallel_Skip")), skip.reason) << skip.testName;
  }
}
