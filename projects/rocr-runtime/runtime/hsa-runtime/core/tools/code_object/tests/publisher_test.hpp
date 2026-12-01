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

#ifndef HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_TESTS_PUBLISHER_TEST_HPP_
#define HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_TESTS_PUBLISHER_TEST_HPP_

#include "core/tools/code_object/code_object.hpp"
#include "core/tools/code_object/memfd_publisher.hpp"
#include "core/tools/code_object/tests/test_protocol.hpp"
#include "core/tools/code_object/xxh64.hpp"
#include "inc/hsa_api_trace.h"

#include <gtest/gtest.h>

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <linux/memfd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace rocr {
namespace core {
namespace tools {

struct CodeObjectPublisherTestPeer {
  static void AfterHello(CodeObjectPublisher& publisher, std::function<void()> hook) {
    publisher.after_hello_hook_ = std::move(hook);
  }
  static void BeforeLiveEvents(CodeObjectPublisher& publisher, std::function<void()> hook) {
    publisher.before_live_events_hook_ = std::move(hook);
  }
  static void FailCopy(CodeObjectPublisher& publisher) { publisher.fail_copy_for_test_ = true; }
  static void FailSeal(CodeObjectPublisher& publisher) { publisher.fail_seal_for_test_ = true; }
  static void FailQueueEvent(CodeObjectPublisher& publisher) {
    publisher.fail_queue_event_for_test_ = true;
  }
  static void SetConnectionEventLimit(CodeObjectPublisher& publisher, size_t limit) {
    publisher.connection_event_limit_ = limit;
  }
  static void ForceHash(CodeObjectPublisher& publisher, uint64_t hash) {
    auto blob = publisher.records_.front().blob;
    for (auto it = publisher.blobs_.begin(); it != publisher.blobs_.end(); ++it) {
      if (it->second != blob) continue;
      auto node = publisher.blobs_.extract(it);
      node.key() = hash;
      publisher.blobs_.insert(std::move(node));
      break;
    }
    blob->hash = hash;
  }
};

}  // namespace tools
}  // namespace core
}  // namespace rocr

namespace code_object_test {

using rocr::core::tools::CodeObjectPublisher;
using rocr::core::tools::rcmf::io_timeout_ms;

inline hsa_tools_code_object_load_t MakeRecord(const void* key, const void* bytes, size_t size,
                                               const char* uri = "memory://test") {
  hsa_tools_code_object_load_t record = {};
  record.key = key;
  record.executable = 11;
  record.load_base = 0x1000;
  record.load_size = 0x2000;
  record.load_delta = 0x3000;
  record.elf = bytes;
  record.elf_size = size;
  record.gpu_id = 42;
  record.file_fd = -1;
  record.uri = uri;
  return record;
}

class PublisherTest : public testing::Test {
 protected:
  void SetUp() override {
    char path[] = "/tmp/rocm-memfd-test-XXXXXX";
    ASSERT_NE(mkdtemp(path), nullptr);
    directory = path;
    ASSERT_EQ(setenv("ROCM_CODEOBJ_SOCKET_DIR", directory.c_str(), 1), 0);
    publisher = std::make_unique<CodeObjectPublisher>();
  }

  void TearDown() override {
    publisher.reset();
    unsetenv("ROCM_CODEOBJ_SOCKET_DIR");
    rmdir(directory.c_str());
  }

  void Attach(Client& client) {
    std::string error;
    ASSERT_TRUE(code_object_test::OpenClient(getpid(), directory, client, error)) << error;
  }

  Message Read(Client& client) {
    Message message;
    std::string error;
    EXPECT_TRUE(code_object_test::ReadMessage(client, message, io_timeout_ms, error)) << error;
    return message;
  }

  void ExpectEmptySnapshot(Client& client) {
    ASSERT_EQ(Read(client).type, RCMF_WIRE_SNAPSHOT_BEGIN);
    ASSERT_EQ(Read(client).type, RCMF_WIRE_SNAPSHOT_END);
  }

  std::string directory;
  std::unique_ptr<CodeObjectPublisher> publisher;
};

}  // namespace code_object_test

#endif  // HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_TESTS_PUBLISHER_TEST_HPP_
