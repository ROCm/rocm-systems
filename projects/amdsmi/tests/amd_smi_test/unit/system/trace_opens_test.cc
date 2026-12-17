// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Unit tests for TraceOpens() (test_fixture_utils.h): it must count the opens made by the traced
// call and by nothing else, since an endpoint-security agent opening the same file is exactly what
// made an inotify count unreliable. Tests skip where ptrace or seccomp is refused.

#include <fcntl.h>
#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>
#include <linux/limits.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

#include "test_fixture_utils.h"

namespace {

using amd::smi::testing::OpenTraceResult;
using amd::smi::testing::TraceOpens;

constexpr char kFile[] = "device/features";
constexpr char kUnavailable[] = "open tracing (ptrace + seccomp) unavailable in this environment";

// Opens `path` through a copy of its name that ends at the very end of a mapped page: the NUL is
// the last byte, and the next page is unmapped.
amdsmi_status_t OpenNameEndingAtPageEnd(const std::string& path) {
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  char* mapping = static_cast<char*>(
      mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  if (mapping == MAP_FAILED) return AMDSMI_STATUS_UNKNOWN_ERROR;
  munmap(mapping + page, page);  // The second page, which the name must not be read into.

  char* name = mapping + page - (path.size() + 1);
  std::memcpy(name, path.c_str(), path.size() + 1);
  const long fd = syscall(SYS_openat, AT_FDCWD, name, O_RDONLY);
  if (fd >= 0) close(static_cast<int>(fd));
  munmap(mapping, page);
  return fd >= 0 ? AMDSMI_STATUS_SUCCESS : AMDSMI_STATUS_NOT_FOUND;
}

// A fixture file for one test: <root>/device/features.
struct TracedFile {
  TracedFile() {
    tree.WriteFile(kFile, "feature mask: 0x1\n");
    path = tree.root() + "/" + kFile;
  }

  FakeSysfsTree tree;
  std::string path;
};

TEST(SystemUnit, TRACE_OPENS__CountsNothingWhenTheCallOpensNothing) {
  TracedFile file;
  const OpenTraceResult trace = TraceOpens(file.path, [] { return AMDSMI_STATUS_SUCCESS; });
  if (!trace.available) GTEST_SKIP() << kUnavailable;
  EXPECT_EQ(trace.attempted, 0u);
  EXPECT_EQ(trace.succeeded, 0u);
}

TEST(SystemUnit, TRACE_OPENS__CountsEveryOpenAndReturnsTheCallsStatus) {
  constexpr unsigned kReads = 39;
  TracedFile file;
  const OpenTraceResult trace = TraceOpens(file.path, [&] {
    for (unsigned i = 0; i < kReads; ++i) file.tree.ReadFile(kFile);
    return AMDSMI_STATUS_NOT_SUPPORTED;
  });
  if (!trace.available) GTEST_SKIP() << kUnavailable;
  EXPECT_EQ(trace.attempted, kReads);
  EXPECT_EQ(trace.succeeded, kReads);
  EXPECT_EQ(trace.status, AMDSMI_STATUS_NOT_SUPPORTED);
}

TEST(SystemUnit, TRACE_OPENS__CountsOpensFromAnotherThread) {
  TracedFile file;
  const OpenTraceResult trace = TraceOpens(file.path, [&] {
    file.tree.ReadFile(kFile);
    std::thread other([&] { file.tree.ReadFile(kFile); });
    other.join();
    return AMDSMI_STATUS_SUCCESS;
  });
  if (!trace.available) GTEST_SKIP() << kUnavailable;
  EXPECT_EQ(trace.attempted, 2u);
}

TEST(SystemUnit, TRACE_OPENS__IgnoresOtherFilesAndRelativeNamesResolveAgainstCwd) {
  TracedFile file;
  file.tree.WriteFile("device/other", "x\n");
  const OpenTraceResult trace = TraceOpens(file.path, [&] {
    file.tree.ReadFile("device/other");
    if (chdir((file.tree.root() + "/device").c_str()) != 0) return AMDSMI_STATUS_UNKNOWN_ERROR;
    std::ifstream relative("features");  // Only a name, so it resolves against the cwd.
    return AMDSMI_STATUS_SUCCESS;
  });
  if (!trace.available) GTEST_SKIP() << kUnavailable;
  EXPECT_EQ(trace.status, AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(trace.attempted, 1u);
}

// Root in a default container has no CAP_SYS_PTRACE, so it can only read the cwd of a process
// owned by another user if the tracer runs as that user too. Without that, this open was missed.
TEST(SystemUnit, TRACE_OPENS__ResolvesRelativeNamesWhenRunningAsUnprivilegedUser) {
  TracedFile file;
  const OpenTraceResult trace = TraceOpens(
      file.path,
      [&] {
        if (chdir((file.tree.root() + "/device").c_str()) != 0) return AMDSMI_STATUS_UNKNOWN_ERROR;
        std::ifstream relative("features");
        return AMDSMI_STATUS_SUCCESS;
      },
      /*as_unprivileged=*/true);
  if (!trace.available) GTEST_SKIP() << kUnavailable;
  EXPECT_EQ(trace.status, AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(trace.attempted, 1u);
  EXPECT_EQ(trace.succeeded, 1u);
}

// The path may be relative: the tracee's opens are made absolute, so it has to be too.
TEST(SystemUnit, TRACE_OPENS__AcceptsARelativePath) {
  TracedFile file;
  char old_cwd[PATH_MAX];
  ASSERT_NE(getcwd(old_cwd, sizeof(old_cwd)), nullptr);
  ASSERT_EQ(chdir(file.tree.root().c_str()), 0);
  const OpenTraceResult trace = TraceOpens(kFile, [&] {
    file.tree.ReadFile(kFile);  // Opens the absolute path of the same file.
    return AMDSMI_STATUS_SUCCESS;
  });
  ASSERT_EQ(chdir(old_cwd), 0);
  if (!trace.available) GTEST_SKIP() << kUnavailable;
  EXPECT_EQ(trace.attempted, 1u);
}

// The tracer reads the opened name from the tracee's memory. This name ends at the end of a mapped
// page and the next page is unmapped, so that read must not go past the name.
TEST(SystemUnit, TRACE_OPENS__CountsAPathThatEndsAtTheEdgeOfAMappedPage) {
  TracedFile file;
  // Make the path length a multiple of 8. A word read starting at the NUL would then run past the
  // end of the page, as an unaligned read of the name would.
  std::string name = "edge";
  while ((file.tree.root() + "/device/" + name).size() % 8 != 0) name += 'x';
  file.tree.WriteFile("device/" + name, "x\n");
  const std::string path = file.tree.root() + "/device/" + name;

  const OpenTraceResult trace = TraceOpens(path, [&] { return OpenNameEndingAtPageEnd(path); });
  if (!trace.available) GTEST_SKIP() << kUnavailable;
  EXPECT_EQ(trace.status, AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(trace.attempted, 1u);
  EXPECT_EQ(trace.succeeded, 1u);
}

// The point of the helper: a different process opening the same file, as an endpoint-security
// agent does, must not show up in the count.
TEST(SystemUnit, TRACE_OPENS__DoesNotCountAnotherProcessOpeningTheFile) {
  TracedFile file;
  const pid_t noisy = fork();
  if (noisy == 0) {
    for (;;) file.tree.ReadFile(kFile);
  }
  ASSERT_GT(noisy, 0);

  const OpenTraceResult trace = TraceOpens(file.path, [&] {
    usleep(20 * 1000);  // Long enough for the other process to open the file many times.
    file.tree.ReadFile(kFile);
    return AMDSMI_STATUS_SUCCESS;
  });
  kill(noisy, SIGKILL);
  waitpid(noisy, nullptr, 0);

  if (!trace.available) GTEST_SKIP() << kUnavailable;
  EXPECT_EQ(trace.attempted, 1u);
  EXPECT_EQ(trace.succeeded, 1u);
}

// A refused open is an attempt but not a success, which tests of permission failures rely on.
TEST(SystemUnit, TRACE_OPENS__SeparatesRefusedOpensFromSuccessfulOnes) {
  TracedFile file;
  file.tree.SetPermissions(kFile, 0000);
  const OpenTraceResult trace = TraceOpens(
      file.path,
      [&] {
        file.tree.ReadFile(kFile);
        return AMDSMI_STATUS_SUCCESS;
      },
      /*as_unprivileged=*/true);
  if (!trace.available) GTEST_SKIP() << kUnavailable;
  EXPECT_EQ(trace.attempted, 1u);
  EXPECT_EQ(trace.succeeded, 0u);
}

// The status is the call's own, whatever it is: a test must be able to expect UNKNOWN_ERROR.
TEST(SystemUnit, TRACE_OPENS__ReturnsTheCallsOwnStatusEvenWhenItIsUnknownError) {
  TracedFile file;
  const OpenTraceResult trace = TraceOpens(file.path, [] { return AMDSMI_STATUS_UNKNOWN_ERROR; });
  if (!trace.available) GTEST_SKIP() << kUnavailable;
  EXPECT_EQ(trace.status, AMDSMI_STATUS_UNKNOWN_ERROR);
}

// A call that never returns a status is a failure of the calling test, and has no status to
// mistake for the call's own.
TEST(SystemUnit, TRACE_OPENS__FailsTheTestAndHasNoStatusWhenTheCallNeverReturns) {
  TracedFile file;
  const OpenTraceResult probe = TraceOpens(file.path, [] { return AMDSMI_STATUS_SUCCESS; });
  if (!probe.available) GTEST_SKIP() << kUnavailable;  // Else no failure would be recorded.

  OpenTraceResult trace;
  EXPECT_NONFATAL_FAILURE(
      trace = TraceOpens(file.path,
                         []() -> amdsmi_status_t {
                           _exit(3);  // Ends the traced child, as a crash would.
                         }),
      "the child did not report a status");
  EXPECT_TRUE(trace.available);
  EXPECT_FALSE(trace.status.has_value());
}

}  // namespace
