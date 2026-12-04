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

#include <rocprofiler-sdk-codeobj/rcot.h>

#include <gtest/gtest.h>

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace code_object_e2e {

struct SnapshotObject {
  rcot_code_object_t fields;
  std::string uri;
};

struct Snapshot {
  std::vector<SnapshotObject> objects;
};

void CollectObject(const rcot_code_object_t* object, void* user) {
  ASSERT_NE(object, nullptr);
  ASSERT_EQ(object->size, RCOT_CODE_OBJECT_V1_SIZE);
  ASSERT_EQ(object->reserved, 0);
  EXPECT_NE(object->marks & RCOT_MARK_STATE, 0);
  auto* snapshot = static_cast<Snapshot*>(user);
  SnapshotObject copy = {*object, object->uri};
  copy.fields.size = RCOT_CODE_OBJECT_V1_SIZE;
  copy.fields.reserved = 0;
  copy.fields.elf = nullptr;
  snapshot->objects.push_back(std::move(copy));
}

int TakeSnapshot(rcot_session_t* session, Snapshot& snapshot) {
  snapshot.objects.clear();
  return rcot_snapshot(session, CollectObject, &snapshot);
}

SnapshotObject* FindByUri(Snapshot& snapshot, const char* uri) {
  for (auto& object : snapshot.objects)
    if (object.uri == uri) return &object;
  return nullptr;
}

void CheckObject(const ExpectedObject& expected, const SnapshotObject& actual) {
  EXPECT_NE(actual.fields.load_id, 0);
  EXPECT_EQ(actual.fields.executable, expected.executable);
  EXPECT_EQ(actual.fields.load_base, expected.load_base);
  EXPECT_EQ(actual.fields.load_size, expected.load_size);
  EXPECT_EQ(actual.fields.load_delta, expected.load_delta);
  EXPECT_EQ(actual.fields.elf_addr, expected.elf_addr);
  EXPECT_EQ(actual.fields.elf_size, expected.elf_size);
  EXPECT_EQ(actual.fields.gpu_id, expected.gpu_id);
  EXPECT_EQ(actual.fields.context, 0);
  EXPECT_EQ(actual.fields.flags, 0);
  if (!expected.memory) {
    EXPECT_EQ(actual.fields.hash, 0);
    struct stat statbuf = {};
    const char* identity_path = expected.embedded ? "/proc/self/exe" : FixturePath().c_str();
    ASSERT_EQ(stat(identity_path, &statbuf), 0);
    EXPECT_EQ(actual.fields.file_dev, static_cast<uint64_t>(statbuf.st_dev));
    EXPECT_EQ(actual.fields.file_inode, static_cast<uint64_t>(statbuf.st_ino));
    EXPECT_EQ(actual.fields.file_mtime_ns,
              static_cast<uint64_t>(statbuf.st_mtim.tv_sec) * 1000000000ull +
                  static_cast<uint64_t>(statbuf.st_mtim.tv_nsec));
  } else {
    EXPECT_NE(actual.fields.hash, 0);
  }
}

struct FetchCheck {
  std::vector<uint8_t> bytes;
  bool matched;
};

void CheckFetchedBytes(const rcot_code_object_t* object, void* user) {
  auto* check = static_cast<FetchCheck*>(user);
  EXPECT_NE(object->elf, nullptr);
  check->matched = object->elf != nullptr && object->elf_size != 0;
  if (check->matched) {
    const auto* bytes = static_cast<const uint8_t*>(object->elf);
    check->bytes.assign(bytes, bytes + object->elf_size);
  }
  EXPECT_EQ(object->marks & RCOT_MARK_NO_BYTES, 0);
}

void CheckLibraryIdentity(const TargetMessage& message, pid_t pid) {
  const char* override_path = std::getenv("ROCR_CODEOBJ_EXPECTED_HSA_LIBRARY");
  const std::string expected_path = override_path != nullptr ? override_path : LoadedHsaPath();
  ASSERT_FALSE(expected_path.empty());
  char expected[PATH_MAX];
  ASSERT_NE(realpath(expected_path.c_str(), expected), nullptr);
  char actual[PATH_MAX];
  ASSERT_NE(realpath(message.hsa_path, actual), nullptr);
  EXPECT_STREQ(actual, expected) << "target pid " << pid << " loaded " << message.hsa_path;
}

TEST(CodeObjectEndToEnd, SnapshotMatchesLoaderAndUnload) {
  auto target = StartTarget(TargetMode::basic);
  ASSERT_GT(target.pid, 0);
  TargetMessage message = {};
  ASSERT_TRUE(ReadFull(target.output, &message, sizeof(message)));
  ASSERT_EQ(message.magic, message_magic);
  ASSERT_EQ(message.count, 2);

  rcot_session_t* session = nullptr;
  ASSERT_EQ(rcot_open(target.pid, &session), RCOT_OK) << rcot_last_error();
  Snapshot snapshot;
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  CheckLibraryIdentity(message, target.pid);
  ASSERT_EQ(snapshot.objects.size(), 2);
  for (const auto& expected : message.objects) {
    auto* actual = FindByUri(snapshot, expected.uri);
    ASSERT_NE(actual, nullptr) << expected.uri;
    CheckObject(expected, *actual);
    FetchCheck check = {};
    actual->fields.uri = actual->uri.c_str();
    ASSERT_EQ(rcot_fetch_bytes(session, &actual->fields, CheckFetchedBytes, &check), RCOT_OK)
        << rcot_last_error();
    ASSERT_TRUE(check.matched);
    if (expected.memory)
      EXPECT_EQ(rocr::core::tools::Xxh64(check.bytes.data(), check.bytes.size()),
                actual->fields.hash);
    else
      EXPECT_EQ(check.bytes, ReadFixture());
  }

  char command = 'D';
  ASSERT_TRUE(WriteFull(target.control, &command, 1));
  TargetMessage unloaded = {};
  ASSERT_TRUE(ReadFull(target.output, &unloaded, sizeof(unloaded)));
  ASSERT_EQ(unloaded.magic, message_magic);
  ASSERT_EQ(unloaded.count, 0);
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  EXPECT_TRUE(snapshot.objects.empty());
  EXPECT_EQ(rcot_close(session), RCOT_OK);
  FinishTarget(target);
}

TEST(CodeObjectEndToEnd, DisabledRegistryIsNotDiscoverable) {
  auto target = StartTarget(TargetMode::disabled);
  ASSERT_GT(target.pid, 0);
  TargetMessage message = {};
  ASSERT_TRUE(ReadFull(target.output, &message, sizeof(message)));
  ASSERT_EQ(message.count, 2);

  rcot_session_t* session = nullptr;
  ASSERT_EQ(rcot_open(target.pid, &session), RCOT_OK) << rcot_last_error();
  Snapshot snapshot;
  EXPECT_EQ(TakeSnapshot(session, snapshot), RCOT_NOT_FOUND) << rcot_last_error();
  EXPECT_EQ(rcot_close(session), RCOT_OK);
  char command = 'D';
  ASSERT_TRUE(WriteFull(target.control, &command, 1));
  TargetMessage unloaded = {};
  ASSERT_TRUE(ReadFull(target.output, &unloaded, sizeof(unloaded)));
  FinishTarget(target);
}

TEST(CodeObjectEndToEnd, ConcurrentChurnSnapshots) {
  auto target = StartTarget(TargetMode::churn);
  ASSERT_GT(target.pid, 0);
  char started;
  ASSERT_TRUE(ReadFull(target.output, &started, 1));
  ASSERT_EQ(started, 'S');

  rcot_session_t* session = nullptr;
  ASSERT_EQ(rcot_open(target.pid, &session), RCOT_OK) << rcot_last_error();
  ASSERT_EQ(fcntl(target.output, F_SETFL, fcntl(target.output, F_GETFL) | O_NONBLOCK), 0);
  char done = 0;
  size_t snapshots = 0;
  while (done == 0) {
    const ssize_t amount = read(target.output, &done, 1);
    if (amount == 1) break;
    ASSERT_TRUE(amount < 0 && (errno == EINTR || errno == EAGAIN));
    Snapshot snapshot;
    ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
    for (const auto& object : snapshot.objects) EXPECT_NE(object.fields.load_id, 0);
    ++snapshots;
    std::this_thread::yield();
  }
  EXPECT_EQ(done, 'D');
  EXPECT_GT(snapshots, 10);
  Snapshot final_snapshot;
  ASSERT_EQ(TakeSnapshot(session, final_snapshot), RCOT_OK) << rcot_last_error();
  EXPECT_TRUE(final_snapshot.objects.empty());
  EXPECT_EQ(rcot_close(session), RCOT_OK);
  FinishTarget(target);
}

TEST(CodeObjectEndToEnd, EmbeddedFileUriIsVisibleBeforeFreeze) {
  auto target = StartTarget(TargetMode::embedded);
  ASSERT_GT(target.pid, 0);
  TargetMessage message = {};
  ASSERT_TRUE(ReadFull(target.output, &message, sizeof(message)));
  ASSERT_EQ(message.count, 1);

  rcot_session_t* session = nullptr;
  ASSERT_EQ(rcot_open(target.pid, &session), RCOT_OK) << rcot_last_error();
  Snapshot snapshot;
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  CheckLibraryIdentity(message, target.pid);
  ASSERT_EQ(snapshot.objects.size(), 1);
  auto* actual = FindByUri(snapshot, message.objects[0].uri);
  ASSERT_NE(actual, nullptr);
  EXPECT_FALSE(message.objects[0].memory);
  CheckObject(message.objects[0], *actual);
  actual->fields.uri = actual->uri.c_str();
  FetchCheck check = {};
  ASSERT_EQ(rcot_fetch_bytes(session, &actual->fields, CheckFetchedBytes, &check), RCOT_OK)
      << rcot_last_error();
  ASSERT_TRUE(check.matched);
  EXPECT_EQ(check.bytes, ReadFixture());

  char command = 'F';
  ASSERT_TRUE(WriteFull(target.control, &command, 1));
  TargetMessage unloaded = {};
  ASSERT_TRUE(ReadFull(target.output, &unloaded, sizeof(unloaded)));
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  EXPECT_TRUE(snapshot.objects.empty());
  EXPECT_EQ(rcot_close(session), RCOT_OK);
  FinishTarget(target);
}

TEST(CodeObjectEndToEnd, ShutdownAndReinitializeClearRegistry) {
  auto target = StartTarget(TargetMode::shutdown);
  ASSERT_GT(target.pid, 0);
  TargetMessage message = {};
  ASSERT_TRUE(ReadFull(target.output, &message, sizeof(message)));
  ASSERT_EQ(message.count, 1);

  rcot_session_t* session = nullptr;
  ASSERT_EQ(rcot_open(target.pid, &session), RCOT_OK) << rcot_last_error();
  Snapshot snapshot;
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  CheckLibraryIdentity(message, target.pid);
  ASSERT_EQ(snapshot.objects.size(), 1);
  const uint64_t first_load_id = snapshot.objects[0].fields.load_id;

  char command = 'S';
  ASSERT_TRUE(WriteFull(target.control, &command, 1));
  ASSERT_TRUE(ReadFull(target.output, &message, sizeof(message)));
  ASSERT_EQ(message.count, 0);
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  EXPECT_TRUE(snapshot.objects.empty());

  command = 'R';
  ASSERT_TRUE(WriteFull(target.control, &command, 1));
  ASSERT_TRUE(ReadFull(target.output, &message, sizeof(message)));
  ASSERT_EQ(message.count, 1);
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  ASSERT_EQ(snapshot.objects.size(), 1);
  EXPECT_GT(snapshot.objects[0].fields.load_id, first_load_id);
  auto* actual = FindByUri(snapshot, message.objects[0].uri);
  ASSERT_NE(actual, nullptr);
  CheckObject(message.objects[0], *actual);

  command = 'D';
  ASSERT_TRUE(WriteFull(target.control, &command, 1));
  ASSERT_TRUE(ReadFull(target.output, &message, sizeof(message)));
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  EXPECT_TRUE(snapshot.objects.empty());
  EXPECT_EQ(rcot_close(session), RCOT_OK);
  FinishTarget(target);
}

TEST(CodeObjectEndToEnd, AmdLoaderAtAddressPassesFileIdentity) {
  auto target = StartTarget(TargetMode::ven_loader);
  ASSERT_GT(target.pid, 0);
  TargetMessage message = {};
  ASSERT_TRUE(ReadFull(target.output, &message, sizeof(message)));
  ASSERT_EQ(message.count, 1);

  rcot_session_t* session = nullptr;
  ASSERT_EQ(rcot_open(target.pid, &session), RCOT_OK) << rcot_last_error();
  Snapshot snapshot;
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  CheckLibraryIdentity(message, target.pid);
  ASSERT_EQ(snapshot.objects.size(), 1);
  auto* actual = FindByUri(snapshot, message.objects[0].uri);
  ASSERT_NE(actual, nullptr);
  CheckObject(message.objects[0], *actual);
  actual->fields.uri = actual->uri.c_str();
  FetchCheck check = {};
  ASSERT_EQ(rcot_fetch_bytes(session, &actual->fields, CheckFetchedBytes, &check), RCOT_OK)
      << rcot_last_error();
  ASSERT_TRUE(check.matched);
  EXPECT_EQ(check.bytes, ReadFixture());

  char command = 'D';
  ASSERT_TRUE(WriteFull(target.control, &command, 1));
  TargetMessage unloaded = {};
  ASSERT_TRUE(ReadFull(target.output, &unloaded, sizeof(unloaded)));
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  EXPECT_TRUE(snapshot.objects.empty());
  EXPECT_EQ(rcot_close(session), RCOT_OK);
  FinishTarget(target);
}

TEST(CodeObjectEndToEnd, ExternalToolChainsBuiltInCallbacks) {
  auto target = StartTarget(TargetMode::wrapper);
  ASSERT_GT(target.pid, 0);
  TargetMessage message = {};
  ASSERT_TRUE(ReadFull(target.output, &message, sizeof(message)));
  ASSERT_EQ(message.count, 2);
  EXPECT_EQ(message.wrapper_loads, 2);
  EXPECT_EQ(message.wrapper_unloads, 0);

  rcot_session_t* session = nullptr;
  ASSERT_EQ(rcot_open(target.pid, &session), RCOT_OK) << rcot_last_error();
  Snapshot snapshot;
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  CheckLibraryIdentity(message, target.pid);
  EXPECT_EQ(snapshot.objects.size(), 2);

  char command = 'D';
  ASSERT_TRUE(WriteFull(target.control, &command, 1));
  TargetMessage unloaded = {};
  ASSERT_TRUE(ReadFull(target.output, &unloaded, sizeof(unloaded)));
  EXPECT_EQ(unloaded.wrapper_loads, 2);
  EXPECT_EQ(unloaded.wrapper_unloads, 2);
  ASSERT_EQ(TakeSnapshot(session, snapshot), RCOT_OK) << rcot_last_error();
  EXPECT_TRUE(snapshot.objects.empty());
  EXPECT_EQ(rcot_close(session), RCOT_OK);
  FinishTarget(target);
}

}  // namespace code_object_e2e
