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
#include "core/tools/code_object/tests/test_protocol.hpp"
#include "core/tools/code_object/xxh64.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace code_object_e2e {
namespace {

class EndToEndTest : public testing::Test {
 protected:
  void SetUp() override {
    char path[] = "/tmp/rocm-memfd-e2e-XXXXXX";
    ASSERT_NE(mkdtemp(path), nullptr);
    directory = path;
    ASSERT_EQ(setenv("ROCM_CODEOBJ_SOCKET_DIR", directory.c_str(), 1), 0);
  }

  void TearDown() override {
    unsetenv("ROCM_CODEOBJ_SOCKET_DIR");
    rmdir(directory.c_str());
  }

  void Attach(code_object_test::Client& client, pid_t pid) {
    std::string error;
    ASSERT_TRUE(code_object_test::OpenClient(pid, directory, client, error)) << error;
  }

  code_object_test::Message Read(code_object_test::Client& client) {
    code_object_test::Message message;
    std::string error;
    EXPECT_TRUE(code_object_test::ReadMessage(client, message, 5000, error)) << error;
    return message;
  }

  std::vector<code_object_test::Message> Snapshot(code_object_test::Client& client) {
    std::vector<code_object_test::Message> objects;
    std::string error;
    code_object_test::Message message;
    if (client.fd < 0 || !code_object_test::ReadMessage(client, message, 5000, error) ||
        message.type != RCMF_WIRE_SNAPSHOT_BEGIN) {
      ADD_FAILURE() << error;
      return objects;
    }
    for (size_t i = 0; i <= rocr::core::tools::rcmf::max_archive_records; ++i) {
      if (!code_object_test::ReadMessage(client, message, 5000, error)) {
        ADD_FAILURE() << error;
        return objects;
      }
      if (message.type == RCMF_WIRE_SNAPSHOT_END) return objects;
      if (message.type == RCMF_WIRE_OBJECT) objects.push_back(std::move(message));
    }
    ADD_FAILURE() << "snapshot did not terminate";
    return objects;
  }

  void CheckObject(const ExpectedObject& expected, const code_object_test::Message& actual) {
    const auto bytes = ReadFixture();
    EXPECT_EQ(actual.object.executable, expected.executable);
    EXPECT_EQ(actual.object.load_base, expected.load_base);
    EXPECT_EQ(actual.object.load_size, expected.load_size);
    EXPECT_EQ(actual.object.load_delta, expected.load_delta);
    EXPECT_EQ(actual.object.elf_size, expected.elf_size);
    EXPECT_EQ(actual.object.gpu_id, expected.gpu_id);
    EXPECT_EQ(actual.object.context, 0);
    EXPECT_EQ(actual.object.flags & RCMF_WIRE_FLAG_NO_BYTES, 0);
    EXPECT_EQ(actual.object.hash, rocr::core::tools::Xxh64(bytes.data(), bytes.size()));
    EXPECT_EQ(actual.uri, expected.uri);
    ASSERT_GE(actual.memfd, 0);
    struct stat info = {};
    ASSERT_EQ(fstat(actual.memfd, &info), 0);
    EXPECT_EQ(info.st_size, static_cast<off_t>(bytes.size()));
    EXPECT_EQ(fcntl(actual.memfd, F_GET_SEALS),
              F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL);
    std::vector<uint8_t> actual_bytes(bytes.size());
    ASSERT_EQ(pread(actual.memfd, actual_bytes.data(), actual_bytes.size(), 0),
              static_cast<ssize_t>(actual_bytes.size()));
    EXPECT_EQ(actual_bytes, bytes);
  }

  std::string directory;
};

TEST_F(EndToEndTest, LiveMemoryAndFileObjectsThenUnloadEvents) {
  auto target = StartTarget(TargetMode::live);
  ASSERT_GT(target.pid, 0);
  TargetMessage ready = {};
  ASSERT_TRUE(ReadMessage(target, ready));
  code_object_test::Client client;
  Attach(client, target.pid);
  EXPECT_TRUE(Snapshot(client).empty());
  SendCommand(target, 'L');
  TargetMessage expected = {};
  ASSERT_TRUE(ReadMessage(target, expected));
  ASSERT_EQ(expected.count, 2);
  std::vector<code_object_test::Message> objects;
  for (size_t i = 0; i < 2; ++i) objects.push_back(Read(client));
  for (size_t i = 0; i < 2; ++i) {
    ASSERT_EQ(objects[i].type, RCMF_WIRE_OBJECT);
    CheckObject(expected.objects[i], objects[i]);
  }
  SendCommand(target, 'D');
  TargetMessage unloaded = {};
  ASSERT_TRUE(ReadMessage(target, unloaded));
  for (size_t i = 0; i < 2; ++i) EXPECT_EQ(Read(client).type, RCMF_WIRE_UNLOAD);
  FinishTarget(target);
}

TEST_F(EndToEndTest, AttachAfterUnloadReturnsArchive) {
  auto target = StartTarget(TargetMode::archive);
  ASSERT_GT(target.pid, 0);
  TargetMessage expected = {};
  ASSERT_TRUE(ReadMessage(target, expected));
  ASSERT_EQ(expected.count, 2);
  code_object_test::Client client;
  Attach(client, target.pid);
  const auto objects = Snapshot(client);
  ASSERT_EQ(objects.size(), 2);
  for (size_t i = 0; i < 2; ++i) {
    CheckObject(expected.objects[i], objects[i]);
    EXPECT_EQ(objects[i].object.state, 2);
    EXPECT_NE(objects[i].object.unload_ns, 0);
  }
  FinishTarget(target);
}

TEST_F(EndToEndTest, TargetExitAfterAttachLeavesReceivedFdReadable) {
  auto target = StartTarget(TargetMode::exit_after_attach);
  ASSERT_GT(target.pid, 0);
  TargetMessage expected = {};
  ASSERT_TRUE(ReadMessage(target, expected));
  code_object_test::Client client;
  Attach(client, target.pid);
  const auto objects = Snapshot(client);
  ASSERT_EQ(objects.size(), 1);
  CheckObject(expected.objects[0], objects[0]);
  const int received_fd = objects[0].memfd;
  SendCommand(target, 'X');
  close(target.control);
  target.control = -1;
  close(target.output);
  target.output = -1;
  int status = 0;
  ASSERT_EQ(waitpid(target.pid, &status, 0), target.pid);
  target.pid = -1;
  code_object_test::Message message;
  std::string error;
  EXPECT_FALSE(code_object_test::ReadMessage(client, message, 5000, error));
  const auto bytes = ReadFixture();
  std::vector<uint8_t> actual(bytes.size());
  ASSERT_EQ(pread(received_fd, actual.data(), actual.size(), 0),
            static_cast<ssize_t>(actual.size()));
  EXPECT_EQ(actual, bytes);
}

TEST_F(EndToEndTest, TargetExitBeforeAttachFails) {
  auto target = StartTarget(TargetMode::exit_before_attach);
  ASSERT_GT(target.pid, 0);
  close(target.output);
  close(target.control);
  target.output = target.control = -1;
  int status = 0;
  ASSERT_EQ(waitpid(target.pid, &status, 0), target.pid);
  code_object_test::Client client;
  std::string error;
  EXPECT_FALSE(code_object_test::OpenClient(target.pid, directory, client, error));
}

TEST_F(EndToEndTest, ShutdownReinitRetainsSessionAndArchive) {
  auto target = StartTarget(TargetMode::reinit);
  ASSERT_GT(target.pid, 0);
  TargetMessage first = {};
  ASSERT_TRUE(ReadMessage(target, first));
  code_object_test::Client initial;
  Attach(initial, target.pid);
  ASSERT_EQ(Snapshot(initial).size(), 1);
  const auto session = initial.session_uuid;
  initial.Close();
  SendCommand(target, 'S');
  TargetMessage second = {};
  ASSERT_TRUE(ReadMessage(target, second));
  code_object_test::Client client;
  Attach(client, target.pid);
  EXPECT_EQ(client.session_uuid, session);
  const auto objects = Snapshot(client);
  ASSERT_EQ(objects.size(), 2);
  EXPECT_EQ(objects[0].object.state, 2);
  EXPECT_EQ(objects[1].object.state, 1);
  EXPECT_GT(objects[1].object.load_id, objects[0].object.load_id);
  CheckObject(second.objects[0], objects[1]);
  FinishTarget(target);
}

}  // namespace
}  // namespace code_object_e2e
