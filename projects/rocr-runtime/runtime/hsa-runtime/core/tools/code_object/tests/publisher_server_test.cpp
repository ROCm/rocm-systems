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

namespace {

using code_object_test::Client;
using code_object_test::MakeRecord;
using code_object_test::Message;
using code_object_test::PublisherTest;
using rocr::core::tools::rcmf::io_timeout_ms;

TEST_F(PublisherTest, MalformedPacketsAndDescriptorCountsAreRejected) {
  int sockets[2] = {-1, -1};
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets), 0);
  Client client;
  client.fd = sockets[0];
  const int memfd = memfd_create("packet-test", MFD_CLOEXEC);
  ASSERT_GE(memfd, 0);
  rcmf_wire_header header = {};
  header.magic = RCMF_WIRE_MAGIC;
  header.version = RCMF_WIRE_VERSION;
  header.type = RCMF_WIRE_OBJECT;
  header.sequence = 1;
  rcmf_wire_object object = {};
  header.payload_size = sizeof(object);
  iovec vectors[2] = {{&header, sizeof(header)}, {&object, sizeof(object)}};
  char control[CMSG_SPACE(2 * sizeof(int))] = {};
  msghdr message = {};
  message.msg_iov = vectors;
  message.msg_iovlen = 2;
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  cmsghdr* cmsg = CMSG_FIRSTHDR(&message);
  cmsg->cmsg_level = SOL_SOCKET;
  cmsg->cmsg_type = SCM_RIGHTS;
  cmsg->cmsg_len = CMSG_LEN(2 * sizeof(int));
  const int fds[2] = {memfd, memfd};
  memcpy(CMSG_DATA(cmsg), fds, sizeof(fds));
  ASSERT_EQ(sendmsg(sockets[1], &message, MSG_NOSIGNAL),
            static_cast<ssize_t>(sizeof(header) + sizeof(object)));
  Message output;
  std::string error;
  EXPECT_FALSE(code_object_test::ReadMessage(client, output, io_timeout_ms, error));
  EXPECT_EQ(error, "unexpected descriptor count");
  close(memfd);
  close(sockets[1]);
}

TEST_F(PublisherTest, PacketValidationRejectsTruncationBadHeadersAndDescriptorMisuse) {
  const int memfd = memfd_create("packet-validation", MFD_CLOEXEC);
  ASSERT_GE(memfd, 0);
  auto expect_reject = [&](rcmf_wire_header header, const void* payload, size_t payload_size,
                           size_t descriptor_count, size_t capacity, const char* expected_error) {
    int sockets[2] = {-1, -1};
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets), 0);
    header.payload_size = payload_size;
    iovec vectors[2] = {{&header, sizeof(header)}, {const_cast<void*>(payload), payload_size}};
    char control[CMSG_SPACE(2 * sizeof(int))] = {};
    msghdr message = {};
    message.msg_iov = vectors;
    message.msg_iovlen = 2;
    if (descriptor_count != 0) {
      message.msg_control = control;
      message.msg_controllen = CMSG_SPACE(descriptor_count * sizeof(int));
      cmsghdr* cmsg = CMSG_FIRSTHDR(&message);
      cmsg->cmsg_level = SOL_SOCKET;
      cmsg->cmsg_type = SCM_RIGHTS;
      cmsg->cmsg_len = CMSG_LEN(descriptor_count * sizeof(int));
      const int fds[2] = {memfd, memfd};
      memcpy(CMSG_DATA(cmsg), fds, descriptor_count * sizeof(int));
    }
    ASSERT_EQ(sendmsg(sockets[1], &message, MSG_NOSIGNAL),
              static_cast<ssize_t>(sizeof(header) + payload_size));
    Client client;
    client.fd = sockets[0];
    client.packet_capacity = capacity;
    Message output;
    std::string error;
    EXPECT_FALSE(code_object_test::ReadMessage(client, output, io_timeout_ms, error));
    EXPECT_EQ(error, expected_error);
    close(sockets[1]);
  };

  rcmf_wire_object object = {};
  rcmf_wire_header header = {RCMF_WIRE_MAGIC, RCMF_WIRE_VERSION, RCMF_WIRE_OBJECT, 1, 0, 0};
  expect_reject(header, &object, sizeof(object), 1, sizeof(header) + 4, "truncated packet");
  expect_reject(header, &object, sizeof(object), 0, 0, "unexpected descriptor count");
  header.magic = 0;
  expect_reject(header, &object, sizeof(object), 1, 0, "malformed header");
  header.magic = RCMF_WIRE_MAGIC;
  header.version = RCMF_WIRE_VERSION + 1;
  expect_reject(header, &object, sizeof(object), 1, 0, "malformed header");
  rcmf_wire_unload unload = {};
  header = {RCMF_WIRE_MAGIC, RCMF_WIRE_VERSION, RCMF_WIRE_UNLOAD, 1, 0, 0};
  expect_reject(header, &unload, sizeof(unload), 1, 0, "unexpected descriptor count");
  close(memfd);
}

TEST_F(PublisherTest, PausedSnapshotDoesNotDuplicateConcurrentLoadUnload) {
  std::mutex mutex;
  std::condition_variable cv;
  bool hello_sent = false;
  bool release_snapshot = false;
  rocr::core::tools::CodeObjectPublisherTestPeer::AfterHello(*publisher, [&] {
    std::unique_lock<std::mutex> lock(mutex);
    hello_sent = true;
    cv.notify_one();
    cv.wait(lock, [&] { return release_snapshot; });
  });
  ASSERT_TRUE(publisher->Start());
  Client client;
  std::string error;
  bool attached = false;
  std::thread attach_thread(
      [&] { attached = code_object_test::OpenClient(getpid(), directory, client, error); });
  {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [&] { return hello_sent; });
  }
  const char bytes[] = "atomic";
  const auto record = MakeRecord(reinterpret_cast<void*>(1), bytes, sizeof(bytes));
  ASSERT_GT(publisher->Load(record), 0);
  ASSERT_GT(publisher->Unload(record.key), 0);
  {
    std::lock_guard<std::mutex> lock(mutex);
    release_snapshot = true;
  }
  cv.notify_one();
  attach_thread.join();
  ASSERT_TRUE(attached) << error;
  ASSERT_EQ(Read(client).type, RCMF_WIRE_SNAPSHOT_BEGIN);
  const auto object = Read(client);
  ASSERT_EQ(object.type, RCMF_WIRE_OBJECT);
  EXPECT_EQ(object.object.state, 2);
  ASSERT_EQ(Read(client).type, RCMF_WIRE_SNAPSHOT_END);
  Message duplicate;
  EXPECT_FALSE(code_object_test::ReadMessage(client, duplicate, 200, error)) << error;
}
TEST_F(PublisherTest, QueueAllocationFailureDoesNotAbortShutdown) {
  ASSERT_TRUE(publisher->Start());
  Client client;
  Attach(client);
  ExpectEmptySnapshot(client);
  const char byte = 3;
  const auto first = MakeRecord(reinterpret_cast<void*>(1), &byte, 1);
  const auto second = MakeRecord(reinterpret_cast<void*>(2), &byte, 1);
  const auto third = MakeRecord(reinterpret_cast<void*>(3), &byte, 1);
  ASSERT_GT(publisher->Load(first), 0);
  ASSERT_GT(publisher->Load(second), 0);
  ASSERT_GT(publisher->Load(third), 0);
  rocr::core::tools::CodeObjectPublisherTestPeer::FailQueueEvent(*publisher);
  publisher->Shutdown();
  const auto snapshot = publisher->Snapshot();
  ASSERT_EQ(snapshot.records.size(), 3);
  for (const auto& record : snapshot.records) EXPECT_EQ(record.object.state, 2);
  EXPECT_GT(snapshot.delivery_gap_count, 0);
  EXPECT_EQ(publisher->Unload(first.key), 0);
  EXPECT_EQ(publisher->Unload(second.key), 0);
  EXPECT_EQ(publisher->Unload(third.key), 0);
  publisher->Stop();
}

TEST_F(PublisherTest, ConcurrentLoadUnloadChurn) {
  std::atomic<bool> start = false;
  std::atomic<bool> done = false;
  std::atomic<int> errors = 0;
  std::vector<std::thread> producers;
  for (size_t thread = 0; thread < 4; ++thread) {
    producers.emplace_back([&, thread] {
      while (!start.load()) std::this_thread::yield();
      for (size_t i = 0; i < 25; ++i) {
        const auto key = reinterpret_cast<void*>(thread * 25 + i + 1);
        const char byte = static_cast<char>(thread * 25 + i);
        const auto record = MakeRecord(key, &byte, 1);
        if (publisher->Load(record) == 0 || publisher->Unload(key) == 0) ++errors;
      }
    });
  }
  std::thread observer([&] {
    while (!done.load()) (void)publisher->Snapshot();
  });
  start = true;
  for (auto& producer : producers) producer.join();
  done = true;
  observer.join();
  EXPECT_EQ(errors.load(), 0);
  const auto snapshot = publisher->Snapshot();
  ASSERT_EQ(snapshot.records.size(), 100);
  for (const auto& record : snapshot.records) EXPECT_EQ(record.object.state, 2);
}

TEST_F(PublisherTest, QueueOverflowDisconnectsButArchiveSurvives) {
  std::mutex mutex;
  std::condition_variable cv;
  bool delivery_paused = false;
  bool release_delivery = false;
  rocr::core::tools::CodeObjectPublisherTestPeer::BeforeLiveEvents(*publisher, [&] {
    std::unique_lock<std::mutex> lock(mutex);
    delivery_paused = true;
    cv.notify_one();
    cv.wait(lock, [&] { return release_delivery; });
  });
  rocr::core::tools::CodeObjectPublisherTestPeer::SetConnectionEventLimit(*publisher, 64);
  ASSERT_TRUE(publisher->Start());
  Client client;
  Attach(client);
  ExpectEmptySnapshot(client);
  {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [&] { return delivery_paused; });
  }
  const char byte = 7;
  constexpr size_t event_count = 128;
  for (size_t i = 0; i < event_count; ++i) {
    const auto record = MakeRecord(reinterpret_cast<void*>(i + 1), &byte, 1);
    ASSERT_GT(publisher->Load(record), 0);
  }
  {
    std::lock_guard<std::mutex> lock(mutex);
    release_delivery = true;
  }
  cv.notify_one();
  Message message;
  std::string error;
  bool disconnected = false;
  for (size_t i = 0; i < event_count; ++i) {
    if (!code_object_test::ReadMessage(client, message, io_timeout_ms, error)) {
      disconnected = true;
      break;
    }
  }
  EXPECT_TRUE(disconnected) << error;
  EXPECT_EQ(publisher->Snapshot().records.size(), event_count);
  client.Close();
  Client replacement;
  Attach(replacement);
  ASSERT_EQ(Read(replacement).type, RCMF_WIRE_SNAPSHOT_BEGIN);
  for (size_t i = 0; i < event_count; ++i) EXPECT_EQ(Read(replacement).type, RCMF_WIRE_OBJECT);
  EXPECT_EQ(Read(replacement).type, RCMF_WIRE_SNAPSHOT_END);
  publisher->Stop();
}

}  // namespace
