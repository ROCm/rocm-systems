////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in the
//    documentation and/or other materials provided with the distribution.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#include "core/tools/code_object/tests/e2e_test.hpp"
#include "core/tools/code_object/xxh64.hpp"

#include <rocprofiler-sdk-codeobj/memfd.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <linux/memfd.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace code_object_e2e {
namespace {

class Session {
 public:
  ~Session() { Close(); }
  void Close() {
    if (session != nullptr) rcmf_close(session);
    session = nullptr;
  }
  rcmf_session_t* session = nullptr;
};

void Open(pid_t pid, Session& session) {
  const int status = rcmf_open(pid, &session.session);
  ASSERT_EQ(status, RCMF_OK) << rcmf_last_error();
  ASSERT_NE(session.session, nullptr);
}

rcmf_object_t Read(Session& session, int expected = RCMF_OK) {
  rcmf_object_t object = {};
  object.size = RCMF_OBJECT_V1_SIZE;
  const int status = rcmf_read(session.session, &object, 5000);
  EXPECT_EQ(status, expected) << rcmf_last_error();
  return object;
}

struct SnapshotResult {
  std::vector<rcmf_object_t> objects;
  std::vector<std::string> uris;
  bool empty() const { return objects.empty(); }
  size_t size() const { return objects.size(); }
  const rcmf_object_t& operator[](size_t index) const { return objects[index]; }
};

SnapshotResult Snapshot(Session& session, bool allow_gaps = false) {
  SnapshotResult result;
  result.uris.reserve(1000);
  for (size_t i = 0; i < 1000; ++i) {
    const auto object = Read(session);
    if (object.type == RCMF_EVENT_SNAPSHOT_END) {
      EXPECT_EQ(object.snapshot_complete, allow_gaps ? 0 : 1);
      for (size_t j = 0; j < result.objects.size(); ++j)
        result.objects[j].uri = result.uris[j].c_str();
      return result;
    }
    if (object.type == RCMF_EVENT_GAP && allow_gaps) continue;
    if (object.type == RCMF_EVENT_OBJECT || object.type == RCMF_EVENT_UNLOAD) {
      result.uris.emplace_back(object.uri != nullptr ? object.uri : "");
      result.objects.push_back(object);
    } else {
      ADD_FAILURE() << "unexpected snapshot event " << object.type;
    }
  }
  ADD_FAILURE() << "snapshot did not terminate";
  return result;
}

rcmf_object_t ReadZeroUntil(Session& session, uint32_t expected_type) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  for (;;) {
    rcmf_object_t object = {};
    object.size = RCMF_OBJECT_V1_SIZE;
    const int status = rcmf_read(session.session, &object, 0);
    if (status == RCMF_OK) {
      EXPECT_EQ(object.type, expected_type) << rcmf_last_error();
      return object;
    }
    if (status != RCMF_TIMEOUT) {
      ADD_FAILURE() << "zero-timeout read failed with status " << status << ": "
                    << rcmf_last_error();
      return object;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      ADD_FAILURE() << "zero-timeout read did not produce event " << expected_type;
      return object;
    }
    std::this_thread::yield();
  }
}

class SdkIntegrationTest : public testing::Test {
 protected:
  void SetUp() override {
    char path[] = "/tmp/rocm-sdk-interop-XXXXXX";
    ASSERT_NE(mkdtemp(path), nullptr);
    directory = path;
    ASSERT_EQ(setenv("ROCM_CODEOBJ_SOCKET_DIR", directory.c_str(), 1), 0);
  }

  void TearDown() override {
    unsetenv("ROCM_CODEOBJ_SOCKET_DIR");
    rmdir(directory.c_str());
  }

  void CheckObject(const ExpectedObject& expected, const rcmf_object_t& actual) {
    const auto bytes = ReadFixture();
    EXPECT_EQ(actual.executable, expected.executable);
    EXPECT_EQ(actual.load_base, expected.load_base);
    EXPECT_EQ(actual.load_size, expected.load_size);
    EXPECT_EQ(actual.load_delta, expected.load_delta);
    EXPECT_EQ(actual.elf_size, expected.elf_size);
    EXPECT_EQ(actual.gpu_id, expected.gpu_id);
    EXPECT_EQ(actual.context, 0);
    EXPECT_EQ(actual.flags & RCMF_FLAG_NO_BYTES, 0);
    EXPECT_EQ(actual.hash, rocr::core::tools::Xxh64(bytes.data(), bytes.size()));
    ASSERT_NE(actual.uri, nullptr);
    EXPECT_STREQ(actual.uri, expected.uri);
    ASSERT_GE(actual.memfd, 0);
    CheckFd(actual.memfd, bytes);
  }

  void CheckFd(int fd, const std::vector<uint8_t>& bytes) {
    struct stat info = {};
    ASSERT_EQ(fstat(fd, &info), 0);
    EXPECT_EQ(info.st_size, static_cast<off_t>(bytes.size()));
    EXPECT_EQ(fcntl(fd, F_GET_SEALS), F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL);
    std::vector<uint8_t> actual(bytes.size());
    ASSERT_EQ(pread(fd, actual.data(), actual.size(), 0), static_cast<ssize_t>(actual.size()));
    EXPECT_EQ(actual, bytes);
  }

  std::string directory;
};

TEST_F(SdkIntegrationTest, LiveMemoryAndFileObjectsThenUnloadEvents) {
  auto target = StartTarget(TargetMode::live);
  ASSERT_GT(target.pid, 0);
  TargetMessage ready = {};
  ASSERT_TRUE(ReadMessage(target, ready));
  Session session;
  Open(target.pid, session);
  EXPECT_TRUE(Snapshot(session).empty());
  SendCommand(target, 'L');
  TargetMessage expected = {};
  ASSERT_TRUE(ReadMessage(target, expected));
  ASSERT_EQ(expected.count, 2);
  for (size_t i = 0; i < 2; ++i) {
    const auto object = Read(session);
    ASSERT_EQ(object.type, RCMF_EVENT_OBJECT);
    CheckObject(expected.objects[i], object);
  }
  SendCommand(target, 'D');
  TargetMessage unloaded = {};
  ASSERT_TRUE(ReadMessage(target, unloaded));
  for (size_t i = 0; i < 2; ++i) EXPECT_EQ(Read(session).type, RCMF_EVENT_UNLOAD);
  FinishTarget(target);
}

TEST_F(SdkIntegrationTest, AttachAfterUnloadReturnsArchive) {
  auto target = StartTarget(TargetMode::archive);
  ASSERT_GT(target.pid, 0);
  TargetMessage expected = {};
  ASSERT_TRUE(ReadMessage(target, expected));
  ASSERT_EQ(expected.count, 2);
  Session session;
  Open(target.pid, session);
  const auto objects = Snapshot(session);
  ASSERT_EQ(objects.size(), 2);
  for (size_t i = 0; i < 2; ++i) {
    CheckObject(expected.objects[i], objects[i]);
    EXPECT_EQ(objects[i].state, RCMF_STATE_UNLOADED);
    EXPECT_NE(objects[i].unload_ns, 0);
  }
  FinishTarget(target);
}

TEST_F(SdkIntegrationTest, ExitAfterAttachLeavesFdAndDupReadable) {
  auto target = StartTarget(TargetMode::exit_after_attach);
  ASSERT_GT(target.pid, 0);
  TargetMessage expected = {};
  ASSERT_TRUE(ReadMessage(target, expected));
  Session session;
  Open(target.pid, session);
  const auto objects = Snapshot(session);
  ASSERT_EQ(objects.size(), 1);
  CheckObject(expected.objects[0], objects[0]);
  const int duplicate = fcntl(objects[0].memfd, F_DUPFD_CLOEXEC, 0);
  ASSERT_GE(duplicate, 0);
  SendCommand(target, 'X');
  close(target.control);
  target.control = -1;
  close(target.output);
  target.output = -1;
  int status = 0;
  ASSERT_EQ(waitpid(target.pid, &status, 0), target.pid);
  target.pid = -1;
  EXPECT_EQ(Read(session, RCMF_EOF).type, 0);
  const auto bytes = ReadFixture();
  CheckFd(objects[0].memfd, bytes);
  session.Close();
  CheckFd(duplicate, bytes);
  close(duplicate);
}

TEST_F(SdkIntegrationTest, ExitBeforeAttachReturnsNotFound) {
  auto target = StartTarget(TargetMode::exit_before_attach);
  ASSERT_GT(target.pid, 0);
  close(target.output);
  close(target.control);
  target.output = target.control = -1;
  int status = 0;
  ASSERT_EQ(waitpid(target.pid, &status, 0), target.pid);
  const pid_t exited_pid = target.pid;
  target.pid = -1;
  Session session;
  EXPECT_EQ(rcmf_open(exited_pid, &session.session), RCMF_NOT_FOUND) << rcmf_last_error();
  EXPECT_EQ(session.session, nullptr);
}

TEST_F(SdkIntegrationTest, FailedReconnectReadErrorsImmediately) {
  auto target = StartTarget(TargetMode::exit_after_attach);
  ASSERT_GT(target.pid, 0);
  TargetMessage expected = {};
  ASSERT_TRUE(ReadMessage(target, expected));
  Session session;
  Open(target.pid, session);
  ASSERT_EQ(Snapshot(session).size(), 1);
  SendCommand(target, 'X');
  close(target.control);
  close(target.output);
  target.control = target.output = -1;
  int status = 0;
  ASSERT_EQ(waitpid(target.pid, &status, 0), target.pid);
  target.pid = -1;
  ASSERT_EQ(rcmf_reconnect(session.session), RCMF_NOT_FOUND) << rcmf_last_error();
  EXPECT_NE(std::strstr(rcmf_last_error(), "no live RCMF publisher"), nullptr) << rcmf_last_error();
  rcmf_object_t object = {};
  object.size = RCMF_OBJECT_V1_SIZE;
  const auto start = std::chrono::steady_clock::now();
  EXPECT_EQ(rcmf_read(session.session, &object, -1), RCMF_ERROR) << rcmf_last_error();
  const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - start);
  EXPECT_LT(elapsed.count(), 1000);
  EXPECT_STRNE(rcmf_last_error(), "");
}

TEST_F(SdkIntegrationTest, NoBytesReconnectReturnsUnload) {
  auto target = StartTarget(TargetMode::no_bytes_reinit);
  ASSERT_GT(target.pid, 0);
  TargetMessage ready = {};
  ASSERT_TRUE(ReadMessage(target, ready));
  Session session;
  Open(target.pid, session);
  EXPECT_TRUE(Snapshot(session).empty());
  SendCommand(target, 'L');
  TargetMessage first = {};
  ASSERT_TRUE(ReadMessage(target, first));
  ASSERT_EQ(first.count, 1);
  EXPECT_EQ(Read(session).type, RCMF_EVENT_GAP);
  const auto object = Read(session, RCMF_NO_BYTES);
  ASSERT_EQ(object.type, RCMF_EVENT_OBJECT);
  EXPECT_EQ(object.state, RCMF_STATE_LIVE);
  EXPECT_NE(object.flags & RCMF_FLAG_NO_BYTES, 0);
  EXPECT_EQ(object.memfd, -1);
  SendCommand(target, 'S');
  TargetMessage second = {};
  ASSERT_TRUE(ReadMessage(target, second));
  ASSERT_EQ(rcmf_reconnect(session.session), RCMF_OK) << rcmf_last_error();
  const auto merged = Snapshot(session, true);
  ASSERT_EQ(merged.size(), 2);
  EXPECT_EQ(merged[0].type, RCMF_EVENT_UNLOAD);
  EXPECT_EQ(merged[0].load_id, object.load_id);
  EXPECT_EQ(merged[0].state, RCMF_STATE_UNLOADED);
  EXPECT_NE(merged[0].flags & RCMF_FLAG_NO_BYTES, 0);
  EXPECT_EQ(merged[0].memfd, -1);
  EXPECT_NE(merged[0].unload_ns, 0);
  EXPECT_EQ(merged[1].type, RCMF_EVENT_OBJECT);
  EXPECT_EQ(merged[1].state, RCMF_STATE_LIVE);
  CheckObject(second.objects[0], merged[1]);
  FinishTarget(target);
}

TEST_F(SdkIntegrationTest, ZeroTimeoutReadsArchiveAndTimesOutAtLivePhase) {
  auto target = StartTarget(TargetMode::archive);
  ASSERT_GT(target.pid, 0);
  TargetMessage expected = {};
  ASSERT_TRUE(ReadMessage(target, expected));
  ASSERT_EQ(expected.count, 2);
  Session session;
  Open(target.pid, session);
  for (size_t i = 0; i < 2; ++i) {
    const auto object = ReadZeroUntil(session, RCMF_EVENT_OBJECT);
    CheckObject(expected.objects[i], object);
  }
  const auto end = ReadZeroUntil(session, RCMF_EVENT_SNAPSHOT_END);
  EXPECT_EQ(end.snapshot_complete, 1);
  rcmf_object_t object = {};
  object.size = RCMF_OBJECT_V1_SIZE;
  EXPECT_EQ(rcmf_read(session.session, &object, 0), RCMF_TIMEOUT) << rcmf_last_error();
  FinishTarget(target);
}

TEST_F(SdkIntegrationTest, ShutdownReinitReconnectPinsSessionAndMergesArchive) {
  auto target = StartTarget(TargetMode::reinit);
  ASSERT_GT(target.pid, 0);
  TargetMessage first = {};
  ASSERT_TRUE(ReadMessage(target, first));
  Session initial;
  Open(target.pid, initial);
  const auto initial_objects = Snapshot(initial);
  ASSERT_EQ(initial_objects.size(), 1);
  const uint64_t first_load_id = initial_objects[0].load_id;
  SendCommand(target, 'S');
  TargetMessage second = {};
  ASSERT_TRUE(ReadMessage(target, second));
  ASSERT_EQ(rcmf_reconnect(initial.session), RCMF_OK) << rcmf_last_error();
  const auto merged = Snapshot(initial);
  ASSERT_EQ(merged.size(), 2);
  EXPECT_EQ(merged[0].type, RCMF_EVENT_UNLOAD);
  EXPECT_EQ(merged[0].load_id, first_load_id);
  EXPECT_EQ(merged[0].state, RCMF_STATE_UNLOADED);
  EXPECT_NE(merged[0].unload_ns, 0);
  EXPECT_EQ(merged[1].type, RCMF_EVENT_OBJECT);
  EXPECT_GT(merged[1].load_id, first_load_id);
  EXPECT_EQ(merged[1].state, RCMF_STATE_LIVE);
  CheckObject(second.objects[0], merged[1]);
  initial.Close();

  Session fresh;
  Open(target.pid, fresh);
  const auto independent = Snapshot(fresh);
  ASSERT_EQ(independent.size(), 2);
  EXPECT_EQ(independent[0].type, RCMF_EVENT_OBJECT);
  EXPECT_EQ(independent[0].load_id, first_load_id);
  EXPECT_EQ(independent[0].state, RCMF_STATE_UNLOADED);
  EXPECT_EQ(independent[1].type, RCMF_EVENT_OBJECT);
  EXPECT_EQ(independent[1].state, RCMF_STATE_LIVE);
  FinishTarget(target);
}

}  // namespace
}  // namespace code_object_e2e
