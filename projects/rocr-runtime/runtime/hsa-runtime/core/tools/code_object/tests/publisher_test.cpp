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

#include "core/tools/code_object/tests/publisher_test.hpp"

#include <stdexcept>

namespace {

using code_object_test::Client;
using code_object_test::MakeRecord;
using code_object_test::Message;
using code_object_test::PublisherTest;
using rocr::core::tools::rcmf::io_timeout_ms;

int partial_write_calls = 0;
int external_load_calls = 0;
int external_unload_calls = 0;
void (*builtin_load)(const hsa_tools_code_object_load_t*) = nullptr;
void (*builtin_unload)(const void*) = nullptr;

void ExternalLoad(const hsa_tools_code_object_load_t* record) {
  ++external_load_calls;
  if (builtin_load != nullptr) builtin_load(record);
}
void ExternalUnload(const void* key) {
  ++external_unload_calls;
  if (builtin_unload != nullptr) builtin_unload(key);
}

ssize_t PartialWrite(int fd, const void* data, size_t size, off_t offset) {
  ++partial_write_calls;
  if (partial_write_calls == 1) {
    errno = EINTR;
    return -1;
  }
  return pwrite(fd, data, size > 3 ? 3 : size, offset);
}

TEST_F(PublisherTest, PwriteHandlesPartialAndInterruptedWrites) {
  partial_write_calls = 0;
  const int fd = memfd_create("write-test", MFD_CLOEXEC);
  ASSERT_GE(fd, 0);
  const char bytes[] = "abcdefgh";
  ASSERT_TRUE(rocr::core::tools::PwriteFull(fd, bytes, sizeof(bytes), PartialWrite));
  char output[sizeof(bytes)] = {};
  ASSERT_EQ(pread(fd, output, sizeof(output), 0), sizeof(output));
  EXPECT_EQ(memcmp(output, bytes, sizeof(bytes)), 0);
  close(fd);
}

TEST_F(PublisherTest, Xxh64HandlesNullInputAndMatchesPublishedVectors) {
  EXPECT_EQ(rocr::core::tools::Xxh64("", 0), 0xef46db3751d8e999ull);
  EXPECT_EQ(rocr::core::tools::Xxh64("a", 1), 0xd24ec4f1a98c6e5bull);
  EXPECT_EQ(rocr::core::tools::Xxh64("abc", 3), 0x44bc2cf5ad770999ull);
  EXPECT_EQ(rocr::core::tools::Xxh64(nullptr, 0), 0xef46db3751d8e999ull);
  EXPECT_THROW(rocr::core::tools::Xxh64(nullptr, 1), std::invalid_argument);
  for (unsigned size : {64u, 80u, 129u}) {
    std::vector<uint8_t> bytes(size);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i);
    const uint64_t expected = size == 64 ? 0xf7c67301db6713f0ull
        : size == 80                     ? 0xbabc069ffd7e24b3ull
                                         : 0x0ba25dfd6e891fcfull;
    EXPECT_EQ(rocr::core::tools::Xxh64(bytes.data(), bytes.size()), expected) << size;
  }
}

TEST_F(PublisherTest, NoInitCleanupDoesNotCreatePublisherBeforeFork) {
  auto count_fds = [] {
    int count = 0;
    for (int fd = 0; fd < 64; ++fd) {
      if (fcntl(fd, F_GETFD) >= 0) ++count;
    }
    return count;
  };
  const int before = count_fds();
  rocr::core::tools::CleanupCodeObjectPublisher();
  EXPECT_EQ(count_fds(), before);
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    rocr::core::tools::CleanupCodeObjectPublisher();
    _exit(count_fds() == before ? 0 : 1);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

TEST_F(PublisherTest, LoadsAreSealedAndDuplicateContentSharesBlob) {
  const char bytes[] = "code-object";
  const auto first = MakeRecord(reinterpret_cast<void*>(1), bytes, sizeof(bytes));
  const auto second = MakeRecord(reinterpret_cast<void*>(2), bytes, sizeof(bytes));
  const uint64_t first_id = publisher->Load(first);
  const uint64_t second_id = publisher->Load(second);
  ASSERT_GT(first_id, 0);
  EXPECT_GT(second_id, first_id);
  EXPECT_EQ(publisher->Load(first), 0);
  auto snapshot = publisher->Snapshot();
  ASSERT_EQ(snapshot.records.size(), 2);
  EXPECT_EQ(snapshot.records[0].blob->fd, snapshot.records[1].blob->fd);
  const int fd = snapshot.records[0].blob->fd;
  EXPECT_EQ(fcntl(fd, F_GET_SEALS), F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL);
  char output[sizeof(bytes)] = {};
  ASSERT_EQ(pread(fd, output, sizeof(output), 0), sizeof(output));
  EXPECT_EQ(memcmp(output, bytes, sizeof(bytes)), 0);
  EXPECT_EQ(publisher->Unload(first.key), first_id);
  EXPECT_EQ(publisher->Snapshot().records[0].object.state, 2);
}

TEST_F(PublisherTest, RejectsLimitsAndMakesGapSticky) {
  const char byte = 1;
  auto large = MakeRecord(reinterpret_cast<void*>(1), &byte, 1);
  large.elf_size = RCMF_WIRE_MAX_ELF_SIZE + 1;
  EXPECT_EQ(publisher->Load(large), 0);
  std::string long_uri(RCMF_WIRE_MAX_URI_SIZE + 1, 'x');
  auto uri = MakeRecord(reinterpret_cast<void*>(2), &byte, 1, long_uri.c_str());
  EXPECT_GT(publisher->Load(uri), 0);
  publisher->AllocationFailure();
  EXPECT_EQ(publisher->Snapshot().archive_gap_count, 3);
  const auto omitted = publisher->Snapshot().records.front();
  EXPECT_NE(omitted.object.flags & RCMF_WIRE_FLAG_URI_OMITTED, 0);
  EXPECT_TRUE(omitted.uri.empty());

  ASSERT_TRUE(publisher->Start());
  Client client;
  Attach(client);
  ASSERT_EQ(Read(client).type, RCMF_WIRE_SNAPSHOT_BEGIN);
  EXPECT_EQ(Read(client).type, RCMF_WIRE_GAP);
  EXPECT_EQ(Read(client).type, RCMF_WIRE_GAP);
  EXPECT_EQ(Read(client).type, RCMF_WIRE_GAP);
  const auto object = Read(client);
  EXPECT_EQ(object.type, RCMF_WIRE_OBJECT);
  EXPECT_NE(object.object.flags & RCMF_WIRE_FLAG_URI_OMITTED, 0);
  const auto end = Read(client);
  EXPECT_EQ(end.type, RCMF_WIRE_SNAPSHOT_END);
  EXPECT_EQ(end.archive_gap_count, 3);
}

TEST_F(PublisherTest, SnapshotThenLiveObjectAndUnload) {
  ASSERT_TRUE(publisher->Start());
  Client client;
  Attach(client);
  ExpectEmptySnapshot(client);
  const char bytes[] = "live";
  const auto record = MakeRecord(reinterpret_cast<void*>(1), bytes, sizeof(bytes));
  const uint64_t id = publisher->Load(record);
  const auto object = Read(client);
  ASSERT_EQ(object.type, RCMF_WIRE_OBJECT);
  EXPECT_EQ(object.object.load_id, id);
  EXPECT_EQ(object.object.executable, record.executable);
  EXPECT_EQ(object.object.load_base, record.load_base);
  EXPECT_EQ(object.object.load_size, record.load_size);
  EXPECT_EQ(object.object.load_delta, record.load_delta);
  EXPECT_EQ(object.object.gpu_id, record.gpu_id);
  EXPECT_EQ(object.uri, record.uri);
  EXPECT_GE(object.memfd, 0);
  EXPECT_EQ(publisher->Unload(record.key), id);
  const auto unload = Read(client);
  EXPECT_EQ(unload.type, RCMF_WIRE_UNLOAD);
  EXPECT_EQ(unload.unload.load_id, id);
}

TEST_F(PublisherTest, LateAttachReturnsUnloadedRecord) {
  const char bytes[] = "old";
  const auto record = MakeRecord(reinterpret_cast<void*>(1), bytes, sizeof(bytes));
  const uint64_t id = publisher->Load(record);
  ASSERT_EQ(publisher->Unload(record.key), id);
  ASSERT_TRUE(publisher->Start());
  Client client;
  Attach(client);
  EXPECT_EQ(Read(client).type, RCMF_WIRE_SNAPSHOT_BEGIN);
  const auto object = Read(client);
  ASSERT_EQ(object.type, RCMF_WIRE_OBJECT);
  EXPECT_EQ(object.object.load_id, id);
  EXPECT_EQ(object.object.state, 2);
  EXPECT_NE(object.object.unload_ns, 0);
  EXPECT_EQ(Read(client).type, RCMF_WIRE_SNAPSHOT_END);
}

TEST_F(PublisherTest, ReconnectKeepsSessionAndMergesUnload) {
  ASSERT_TRUE(publisher->Start());
  Client first;
  Attach(first);
  ExpectEmptySnapshot(first);
  const auto session = first.session_uuid;
  const char bytes[] = "reconnect";
  const auto record = MakeRecord(reinterpret_cast<void*>(1), bytes, sizeof(bytes));
  const uint64_t id = publisher->Load(record);
  first.Close();
  EXPECT_EQ(publisher->Unload(record.key), id);
  Client second;
  second.session_uuid = session;
  Attach(second);
  EXPECT_EQ(second.session_uuid, session);
  EXPECT_EQ(Read(second).type, RCMF_WIRE_SNAPSHOT_BEGIN);
  const auto object = Read(second);
  EXPECT_EQ(object.object.load_id, id);
  EXPECT_EQ(object.object.state, 2);
  EXPECT_EQ(Read(second).type, RCMF_WIRE_SNAPSHOT_END);
}

TEST_F(PublisherTest, ShutdownReinitRetainsArchiveAndAllowsKeyReuse) {
  const char bytes[] = "shutdown";
  const auto record = MakeRecord(reinterpret_cast<void*>(1), bytes, sizeof(bytes));
  const uint64_t first = publisher->Load(record);
  publisher->Shutdown();
  ASSERT_TRUE(publisher->Start());
  const uint64_t second = publisher->Load(record);
  EXPECT_GT(second, first);
  auto snapshot = publisher->Snapshot();
  ASSERT_EQ(snapshot.records.size(), 2);
  EXPECT_EQ(snapshot.records[0].object.state, 2);
  EXPECT_EQ(snapshot.records[0].key, nullptr);
  EXPECT_EQ(snapshot.records[1].object.state, 1);
  EXPECT_EQ(snapshot.records[1].object.load_id, second);
}

TEST_F(PublisherTest, UnsafeSocketRootIsRejected) {
  ASSERT_EQ(chmod(directory.c_str(), 0755), 0);
  EXPECT_FALSE(publisher->Start());
  ASSERT_EQ(chmod(directory.c_str(), 0700), 0);
  const std::string link = directory + "-link";
  ASSERT_EQ(symlink(directory.c_str(), link.c_str()), 0);
  ASSERT_EQ(setenv("ROCM_CODEOBJ_SOCKET_DIR", link.c_str(), 1), 0);
  EXPECT_FALSE(publisher->Start());
  unlink(link.c_str());
}

TEST_F(PublisherTest, ForkChildDisablesPublisher) {
  ASSERT_TRUE(publisher->Start());
  publisher->PrepareFork();
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    publisher->ChildFork();
    const int disabled = publisher->Start() ? 1 : 0;
    publisher.reset();
    _exit(disabled);
  }
  publisher->ParentFork();
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  EXPECT_TRUE(publisher->Start());
}

TEST_F(PublisherTest, HashCollisionRemainsNoBytesOnLaterLoads) {
  const char original[] = "first";
  const char colliding[] = "other";
  ASSERT_GT(publisher->Load(MakeRecord(reinterpret_cast<void*>(1), original, sizeof(original))), 0);
  rocr::core::tools::CodeObjectPublisherTestPeer::ForceHash(
      *publisher, rocr::core::tools::Xxh64(colliding, sizeof(colliding)));
  const auto second = MakeRecord(reinterpret_cast<void*>(2), colliding, sizeof(colliding));
  ASSERT_GT(publisher->Load(second), 0);
  const auto third = MakeRecord(reinterpret_cast<void*>(3), colliding, sizeof(colliding));
  ASSERT_GT(publisher->Load(third), 0);
  const auto snapshot = publisher->Snapshot();
  ASSERT_EQ(snapshot.records.size(), 3);
  for (size_t i = 1; i < snapshot.records.size(); ++i) {
    EXPECT_NE(snapshot.records[i].object.flags & RCMF_WIRE_FLAG_NO_BYTES, 0);
    struct stat info = {};
    ASSERT_EQ(fstat(snapshot.records[i].blob->fd, &info), 0);
    EXPECT_EQ(info.st_size, 0);
  }
}

TEST_F(PublisherTest, CopyAndSealFailuresUseDedicatedEmptyBlob) {
  const char byte = 9;
  rocr::core::tools::CodeObjectPublisherTestPeer::FailCopy(*publisher);
  ASSERT_GT(publisher->Load(MakeRecord(reinterpret_cast<void*>(1), &byte, 1)), 0);
  rocr::core::tools::CodeObjectPublisherTestPeer::FailSeal(*publisher);
  ASSERT_GT(publisher->Load(MakeRecord(reinterpret_cast<void*>(2), &byte, 1)), 0);
  ASSERT_GT(publisher->Load(MakeRecord(reinterpret_cast<void*>(3), &byte, 1)), 0);
  const auto snapshot = publisher->Snapshot();
  ASSERT_EQ(snapshot.records.size(), 3);
  EXPECT_EQ(snapshot.archive_gap_count, 2);
  EXPECT_EQ(snapshot.records[0].blob->fd, snapshot.records[1].blob->fd);
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_NE(snapshot.records[i].object.flags & RCMF_WIRE_FLAG_NO_BYTES, 0);
    struct stat info = {};
    ASSERT_EQ(fstat(snapshot.records[i].blob->fd, &info), 0);
    EXPECT_EQ(info.st_size, 0);
    EXPECT_EQ(fcntl(snapshot.records[i].blob->fd, F_GET_SEALS),
              F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL);
  }
  EXPECT_EQ(snapshot.records[2].object.flags & RCMF_WIRE_FLAG_NO_BYTES, 0);
  struct stat valid_info = {};
  ASSERT_EQ(fstat(snapshot.records[2].blob->fd, &valid_info), 0);
  EXPECT_EQ(valid_info.st_size, 1);

  ASSERT_TRUE(publisher->Start());
  Client client;
  Attach(client);
  ASSERT_EQ(Read(client).type, RCMF_WIRE_SNAPSHOT_BEGIN);
  EXPECT_EQ(Read(client).type, RCMF_WIRE_GAP);
  EXPECT_EQ(Read(client).type, RCMF_WIRE_GAP);
  for (size_t i = 0; i < 3; ++i) EXPECT_EQ(Read(client).type, RCMF_WIRE_OBJECT);
  const auto end = Read(client);
  EXPECT_EQ(end.type, RCMF_WIRE_SNAPSHOT_END);
  EXPECT_EQ(end.archive_gap_count, 2);
}

TEST_F(PublisherTest, ExternalToolsCallbacksAreChained) {
  external_load_calls = external_unload_calls = 0;
  ToolsApiTable table = {};
  rocr::core::tools::InstallCodeObjectTool(&table);
  builtin_load = table.code_object_load_fn;
  builtin_unload = table.code_object_unload_fn;
  table.code_object_load_fn = ExternalLoad;
  table.code_object_unload_fn = ExternalUnload;
  const char byte = 4;
  const auto wrapped = MakeRecord(reinterpret_cast<void*>(99), &byte, 1);
  table.code_object_load_fn(&wrapped);
  table.code_object_unload_fn(wrapped.key);
  EXPECT_EQ(external_load_calls, 1);
  EXPECT_EQ(external_unload_calls, 1);

  rocr::core::tools::InstallCodeObjectTool(&table);
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    alarm(2);
    const auto reset = MakeRecord(reinterpret_cast<void*>(100), &byte, 1);
    table.code_object_load_fn(&reset);
    table.code_object_unload_fn(reset.key);
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);

  rocr::core::tools::ShutdownCodeObjectPublisher();
  rocr::core::tools::InitializeCodeObjectPublisher();
  table.code_object_load_fn = ExternalLoad;
  table.code_object_unload_fn = ExternalUnload;
  rocr::core::tools::InstallCodeObjectTool(&table);
  const auto reinit = MakeRecord(reinterpret_cast<void*>(101), &byte, 1);
  table.code_object_load_fn(&reinit);
  table.code_object_unload_fn(reinit.key);
  rocr::core::tools::ShutdownCodeObjectPublisher();
  EXPECT_EQ(external_load_calls, 1);
  EXPECT_EQ(external_unload_calls, 1);
  builtin_load = nullptr;
  builtin_unload = nullptr;
  ToolsApiTable reset = {};
  rocr::core::tools::InstallCodeObjectTool(&reset);
  rocr::core::tools::CleanupCodeObjectPublisher();
}

}  // namespace
