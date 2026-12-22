/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only unit tests for the inspector profiler plugin
// (plugins/profiler/inspector).
//
// inspector.cc is compiled by test/host/inspector_wrapper.cc, which also holds
// the stubs for the plugin's sibling TUs and the C forwarders these tests call.
// Reaches inspector.cc only through the C forwarders in inspector_wrapper.cc.
//
// ---------------------------------------------------------------------------
// InspectorOutputFileTest -- output-file creation contract
// ---------------------------------------------------------------------------
// The plugin writes its Prometheus and JSON output into a directory that, in the
// deployments its README describes, is shared with other local users. These
// tests pin the properties that makes safe:
//
//   1. Output files are not writable or executable by group/other, whatever the
//      umask. A world-writable telemetry file lets any local user forge the
//      metrics an exporter scrapes.
//   2. Output file creation does not follow a symlink at the output path, so a
//      link planted by another user cannot redirect the write onto a file of
//      their choosing.
//   3. Output file creation refuses any pre-existing path that is not a private
//      regular file the job itself owns. O_NOFOLLOW only rejects a symlink; a
//      hardlink, a FIFO and an attacker-created regular file all survive it, so
//      each gets its own test:
//        - hardlink: the open lands on the link target and truncates/appends to
//          a file the job never meant to touch;
//        - FIFO: the blocking open hangs the dump thread until a reader shows
//          up, which any local user can arrange for free;
//        - pre-created mode-0666 regular file: the creation mode is ignored for
//          an existing file, so the job writes its telemetry into a file that
//          stays world-writable and can be forged between scrapes.
//
// Both production sites are driven against a scratch directory:
// getOrCreateFileHandle() (Prometheus) and inspectorStateDumpJSON() (JSON). The
// real json.cc is linked too, so the file-creation path under test is
// production code end to end.

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>
#include <string>

// All exposed by test/host/inspector_wrapper.cc.
extern "C" {
void test_inspectorInstallNoOpLogger(void);
void test_inspectorSetPromDumpEnabled(int enabled);
void* test_inspectorDumpThreadCreate(const char* outputRoot,
                                     int64_t sampleIntervalUsecs);
void test_inspectorDumpThreadDestroy(void* dumper);
int test_inspectorGetOrCreateFileHandle(void* dumper,
                                        const char* deviceUuidStr,
                                        const char* filename,
                                        uint64_t currentTime);
int test_inspectorGetOrCreateFileHandleAndWrite(void* dumper,
                                                const char* deviceUuidStr,
                                                const char* filename,
                                                uint64_t currentTime,
                                                const char* text);
long test_jsonOpenAppendTell(const char* path);
int test_inspectorStateDumpJSON(void* dumper, const char* outputRoot);
int test_inspectorResultSuccess(void);
int test_inspectorResultFileOpenError(void);
}

namespace {

// Owns an inspectorDumpThread for the duration of a test.
class ScopedDumper {
 public:
  ScopedDumper(const std::string& root, int64_t intervalUsecs)
      : handle_(test_inspectorDumpThreadCreate(root.c_str(), intervalUsecs)) {}
  ~ScopedDumper() { test_inspectorDumpThreadDestroy(handle_); }
  ScopedDumper(const ScopedDumper&) = delete;
  ScopedDumper& operator=(const ScopedDumper&) = delete;
  void* get() const { return handle_; }

 private:
  void* handle_;
};

// Permission bits of `path`, following symlinks. Returns -1 if absent.
int PermsOf(const std::string& path) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) return -1;
  return static_cast<int>(st.st_mode & 07777);
}

bool IsSymlink(const std::string& path) {
  struct stat st {};
  return lstat(path.c_str(), &st) == 0 && S_ISLNK(st.st_mode);
}

std::string ReadFile(const std::string& path) {
  std::ifstream in(path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void WriteFile(const std::string& path, const std::string& contents) {
  std::ofstream out(path);
  out << contents;
}

// The JSON writer derives its filename from the host name and pid; mirror that
// so a test can pre-place a symlink at the exact path production will use.
std::string JsonOutputPathFor(const std::string& root) {
  char hostname[256];
  if (gethostname(hostname, sizeof(hostname)) != 0) {
    hostname[0] = '\0';
  } else {
    hostname[sizeof(hostname) - 1] = '\0';
  }
  char buf[2048];
  snprintf(buf, sizeof(buf), "%s/%s-pid%d.log", root.c_str(), hostname,
           getpid());
  return std::string(buf);
}

class InspectorOutputFileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    test_inspectorInstallNoOpLogger();
    test_inspectorSetPromDumpEnabled(1);

    // A permissive umask would mask the defect under test: assert the
    // production code narrows the mode itself rather than relying on the
    // caller's umask to do it.
    savedUmask_ = umask(0);

    char tmpl[] = "/tmp/rccl-inspector-perms-XXXXXX";
    const char* dir = mkdtemp(tmpl);
    ASSERT_NE(dir, nullptr) << "mkdtemp: " << strerror(errno);
    root_ = dir;
  }

  void TearDown() override {
    umask(savedUmask_);
    if (!root_.empty()) {
      // Best effort; a leaked scratch dir must not fail the test.
      std::error_code ec;
      std::filesystem::remove_all(root_, ec);
    }
  }

  std::string root_;
  mode_t savedUmask_ = 0;
};

// --- Prometheus writer: inspectorDumpThread::getOrCreateFileHandle ---------

TEST_F(InspectorOutputFileTest,
       GetOrCreateFileHandle_NewFile_CreatesFileNotGroupOrWorldAccessible) {
  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);
  const std::string path = root_ + "/nccl_inspector_metrics_uuid0.prom";

  const int opened = test_inspectorGetOrCreateFileHandle(
      dumper.get(), "uuid0", path.c_str(), /*currentTime=*/1);

  ASSERT_EQ(opened, 1);
  const int perms = PermsOf(path);
  ASSERT_NE(perms, -1) << "output file was not created";
  EXPECT_EQ(perms & S_IWGRP, 0) << "group-writable, mode " << std::oct << perms;
  EXPECT_EQ(perms & S_IWOTH, 0) << "world-writable, mode " << std::oct << perms;
  EXPECT_EQ(perms & 0111, 0) << "executable, mode " << std::oct << perms;
}

TEST_F(InspectorOutputFileTest,
       GetOrCreateFileHandle_SymlinkAtOutputPath_LeavesTargetIntact) {
  const std::string target = root_ + "/victim-owned-file";
  WriteFile(target, "original contents\n");
  ASSERT_EQ(chmod(target.c_str(), 0600), 0);

  const std::string link = root_ + "/nccl_inspector_metrics_uuid0.prom";
  ASSERT_EQ(symlink(target.c_str(), link.c_str()), 0);

  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);
  const int opened = test_inspectorGetOrCreateFileHandle(
      dumper.get(), "uuid0", link.c_str(), /*currentTime=*/1);

  // The link is unlinked and replaced by a regular file; the target is never
  // opened.
  EXPECT_EQ(opened, 1);
  EXPECT_FALSE(IsSymlink(link)) << "path still names the symlink";
  EXPECT_EQ(ReadFile(target), "original contents\n") << "target was truncated";
  EXPECT_EQ(PermsOf(target), 0600) << "target permissions were widened";
}

// --- JSON writer: inspectorDumpThread::inspectorStateDumpJSON -------------

TEST_F(InspectorOutputFileTest,
       StateDumpJSON_NewFile_CreatesFileNotGroupOrWorldAccessible) {
  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);

  ASSERT_EQ(test_inspectorStateDumpJSON(dumper.get(), root_.c_str()),
            test_inspectorResultSuccess());

  const std::string path = JsonOutputPathFor(root_);
  const int perms = PermsOf(path);
  ASSERT_NE(perms, -1) << "output file was not created";
  EXPECT_EQ(perms & S_IWGRP, 0) << "group-writable, mode " << std::oct << perms;
  EXPECT_EQ(perms & S_IWOTH, 0) << "world-writable, mode " << std::oct << perms;
  EXPECT_EQ(perms & 0111, 0) << "executable, mode " << std::oct << perms;
}

TEST_F(InspectorOutputFileTest,
       StateDumpJSON_SymlinkAtOutputPath_LeavesTargetIntact) {
  const std::string target = root_ + "/victim-owned-file";
  WriteFile(target, "original contents\n");
  ASSERT_EQ(chmod(target.c_str(), 0600), 0);

  const std::string link = JsonOutputPathFor(root_);
  ASSERT_EQ(symlink(target.c_str(), link.c_str()), 0);

  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);
  const int res = test_inspectorStateDumpJSON(dumper.get(), root_.c_str());

  EXPECT_EQ(res, test_inspectorResultSuccess());
  EXPECT_FALSE(IsSymlink(link)) << "path still names the symlink";
  EXPECT_EQ(ReadFile(target), "original contents\n") << "target was truncated";
  EXPECT_EQ(PermsOf(target), 0600) << "target permissions were widened";
}

// --- Pre-existing paths that are not a private regular file ---------------
// When truncating, whatever is at the output path is unlinked and recreated,
// so these pin that the old inode is never written through and a FIFO never
// blocks the open.

TEST_F(InspectorOutputFileTest,
       GetOrCreateFileHandle_HardlinkAtOutputPath_LeavesTargetIntact) {
  const std::string target = root_ + "/victim-owned-file";
  WriteFile(target, "original contents\n");
  ASSERT_EQ(chmod(target.c_str(), 0600), 0);

  // A hardlink is the file, not a reference to it, so O_NOFOLLOW lets it
  // through; only an st_nlink check on the opened fd catches it.
  const std::string path = root_ + "/nccl_inspector_metrics_uuid0.prom";
  ASSERT_EQ(link(target.c_str(), path.c_str()), 0);

  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);
  const int opened = test_inspectorGetOrCreateFileHandle(
      dumper.get(), "uuid0", path.c_str(), /*currentTime=*/1);

  // The hardlink name is removed and replaced; the other name is untouched.
  EXPECT_EQ(opened, 1);
  EXPECT_EQ(ReadFile(path), "") << "hardlink name was not replaced";
  EXPECT_EQ(ReadFile(target), "original contents\n") << "target was clobbered";
}

TEST_F(InspectorOutputFileTest,
       StateDumpJSON_HardlinkAtOutputPath_LeavesTargetIntact) {
  const std::string target = root_ + "/victim-owned-file";
  WriteFile(target, "original contents\n");
  ASSERT_EQ(chmod(target.c_str(), 0600), 0);

  ASSERT_EQ(link(target.c_str(), JsonOutputPathFor(root_).c_str()), 0);

  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);
  const int res = test_inspectorStateDumpJSON(dumper.get(), root_.c_str());

  EXPECT_EQ(res, test_inspectorResultSuccess());
  EXPECT_EQ(ReadFile(JsonOutputPathFor(root_)).find("original"),
            std::string::npos)
      << "hardlink name was not replaced";
  EXPECT_EQ(ReadFile(target), "original contents\n") << "target was clobbered";
}

TEST_F(InspectorOutputFileTest,
       GetOrCreateFileHandle_FifoAtOutputPath_RefusesWithoutBlocking) {
  const std::string path = root_ + "/nccl_inspector_metrics_uuid0.prom";
  ASSERT_EQ(mkfifo(path.c_str(), 0600), 0);

  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);

  // open(O_WRONLY) on a FIFO with no reader blocks forever, which is the defect
  // itself: the dump thread would never return. Run it off-thread so the test
  // reports a failure instead of hanging the suite, and open the read end to
  // release the production call before joining.
  auto opened = std::async(std::launch::async, [&] {
    return test_inspectorGetOrCreateFileHandle(dumper.get(), "uuid0",
                                               path.c_str(),
                                               /*currentTime=*/1);
  });

  const bool returned =
      opened.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
  if (!returned) {
    const int readEnd = open(path.c_str(), O_RDONLY | O_NONBLOCK);
    ADD_FAILURE() << "blocked on a FIFO at the output path";
    opened.wait();
    if (readEnd >= 0) close(readEnd);
  }

  // The FIFO is unlinked and replaced by a regular file, so the open succeeds
  // without ever blocking on it.
  EXPECT_EQ(opened.get(), 1);
  struct stat st;
  ASSERT_EQ(stat(path.c_str(), &st), 0);
  EXPECT_TRUE(S_ISREG(st.st_mode)) << "FIFO was not replaced";
}

TEST_F(InspectorOutputFileTest,
       GetOrCreateFileHandle_PreCreatedWorldWritableFile_IsReplaced) {
  // The creation mode is only applied when open() creates the file, so a file
  // left at the predictable output path would keep its 0666. When truncating,
  // the old file is unlinked and recreated, so the new one has no write bits.
  const std::string path = root_ + "/nccl_inspector_metrics_uuid0.prom";
  WriteFile(path, "");
  ASSERT_EQ(chmod(path.c_str(), 0666), 0);

  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);
  const int opened = test_inspectorGetOrCreateFileHandle(
      dumper.get(), "uuid0", path.c_str(), /*currentTime=*/1);

  ASSERT_EQ(opened, 1);
  const int perms = PermsOf(path);
  EXPECT_EQ(perms & S_IWGRP, 0)
      << "wrote into a group-writable file, mode " << std::oct << perms;
  EXPECT_EQ(perms & S_IWOTH, 0)
      << "wrote into a world-writable file, mode " << std::oct << perms;
}

TEST_F(InspectorOutputFileTest,
       OpenForAppend_PreCreatedWorldWritableFile_IsNarrowed) {
  // Append reopens the existing file rather than replacing it, so the write
  // bits must be removed in place. The file is ours, so it is opened.
  const std::string path = root_ + "/append.prom";
  WriteFile(path, "");
  ASSERT_EQ(chmod(path.c_str(), 0666), 0);

  ASSERT_GE(test_jsonOpenAppendTell(path.c_str()), 0);

  const int perms = PermsOf(path);
  EXPECT_EQ(perms & S_IWGRP, 0)
      << "wrote into a group-writable file, mode " << std::oct << perms;
  EXPECT_EQ(perms & S_IWOTH, 0)
      << "wrote into a world-writable file, mode " << std::oct << perms;
}

TEST_F(InspectorOutputFileTest,
       GetOrCreateFileHandle_PreCreatedFileOwnedByAnotherUser_IsReplaced) {
  if (geteuid() != 0) GTEST_SKIP() << "needs root to chown";
  const std::string path = root_ + "/nccl_inspector_metrics_uuid0.prom";
  WriteFile(path, "original contents\n");
  ASSERT_EQ(chown(path.c_str(), 65534, 65534), 0);

  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);
  const int opened = test_inspectorGetOrCreateFileHandle(
      dumper.get(), "uuid0", path.c_str(), /*currentTime=*/1);

  // A leftover file from another uid (e.g. nobody on a squashed export) must
  // not block the next run: it is unlinked and recreated as ours.
  EXPECT_EQ(opened, 1) << "blocked by a leftover file owned by another user";
  EXPECT_EQ(ReadFile(path), "");
  struct stat st;
  ASSERT_EQ(stat(path.c_str(), &st), 0);
  EXPECT_EQ(st.st_uid, geteuid());
}

TEST_F(InspectorOutputFileTest,
       GetOrCreateFileHandle_NewFileUnderRestrictiveUmask_IsWorldReadable) {
  // A scraper running as another user must still be able to read the file.
  umask(077);
  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);
  const std::string path = root_ + "/nccl_inspector_metrics_uuid0.prom";

  ASSERT_EQ(test_inspectorGetOrCreateFileHandle(dumper.get(), "uuid0",
                                                path.c_str(), /*currentTime=*/1),
            1);

  EXPECT_EQ(PermsOf(path), 0644);
}

TEST_F(InspectorOutputFileTest, OpenForAppend_ExistingContent_StreamStartsAtEnd) {
  // The Prometheus writer uses ftell() == 0 to decide whether to write the
  // HELP/TYPE header, so the stream must report the real size.
  const std::string path = root_ + "/append.prom";
  WriteFile(path, "# HELP existing\n");

  EXPECT_EQ(test_jsonOpenAppendTell(path.c_str()), 16);
}

TEST_F(InspectorOutputFileTest,
       GetOrCreateFileHandle_PreExistingContent_IsReplaced) {
  // fdopen(fd, "w") does not truncate, so the writer must do it itself or a
  // periodic flush leaves stale bytes after the new content.
  const std::string path = root_ + "/nccl_inspector_metrics_uuid0.prom";
  WriteFile(path, "stale\n");
  ASSERT_EQ(chmod(path.c_str(), 0600), 0);

  {
    ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/0);
    ASSERT_EQ(test_inspectorGetOrCreateFileHandle(
                  dumper.get(), "uuid0", path.c_str(), /*currentTime=*/1),
              1);
  }

  EXPECT_EQ(ReadFile(path), "");
}

TEST_F(InspectorOutputFileTest,
       GetOrCreateFileHandle_PeriodicFlush_TruncatesAndRewinds) {
  // The content check needs both the ftruncate and the rewind.
  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/10);
  const std::string path = root_ + "/nccl_inspector_metrics_uuid0.prom";

  ASSERT_EQ(test_inspectorGetOrCreateFileHandleAndWrite(
                dumper.get(), "uuid0", path.c_str(), /*currentTime=*/1,
                "old-and-longer\n"),
            1);
  ASSERT_EQ(test_inspectorGetOrCreateFileHandleAndWrite(
                dumper.get(), "uuid0", path.c_str(), /*currentTime=*/100,
                "new\n"),
            1);
  EXPECT_EQ(ReadFile(path), "new\n");
}

TEST_F(InspectorOutputFileTest,
       GetOrCreateFileHandle_PeriodicFlush_RecreatesFileRemovedFromPath) {
  // A cleanup of the dump directory must not leave us writing to an orphan.
  ScopedDumper dumper(root_, /*sampleIntervalUsecs=*/10);
  const std::string path = root_ + "/nccl_inspector_metrics_uuid0.prom";

  ASSERT_EQ(test_inspectorGetOrCreateFileHandleAndWrite(
                dumper.get(), "uuid0", path.c_str(), /*currentTime=*/1,
                "old\n"),
            1);
  ASSERT_EQ(unlink(path.c_str()), 0);
  ASSERT_EQ(test_inspectorGetOrCreateFileHandleAndWrite(
                dumper.get(), "uuid0", path.c_str(), /*currentTime=*/100,
                "new\n"),
            1);
  EXPECT_EQ(ReadFile(path), "new\n");
  EXPECT_EQ(PermsOf(path), 0644);
}

}  // namespace
