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

#ifndef HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_MEMFD_PUBLISHER_HPP_
#define HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_MEMFD_PUBLISHER_HPP_

#include "rocm_codeobj/rcmf_protocol.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/types.h>

struct hsa_tools_code_object_load_t;

namespace rocr {
namespace core {
namespace tools {

struct CodeObjectBlob {
  CodeObjectBlob() = default;
  ~CodeObjectBlob();
  CodeObjectBlob(const CodeObjectBlob&) = delete;
  CodeObjectBlob& operator=(const CodeObjectBlob&) = delete;

  int fd = -1;
  uint64_t size = 0;
  uint64_t hash = 0;
};

struct CodeObjectRecord {
  rcmf_wire_object object = {};
  const void* key = nullptr;
  std::shared_ptr<CodeObjectBlob> blob;
  std::string uri;
  uint64_t sequence = 0;
};

struct CodeObjectGap {
  rcmf_wire_gap wire = {};
  std::string detail;
  uint64_t sequence = 0;
};

struct CodeObjectSnapshot {
  std::vector<CodeObjectRecord> records;
  std::vector<CodeObjectGap> gaps;
  uint64_t sequence = 0;
  uint64_t archive_gap_count = 0;
  uint64_t delivery_gap_count = 0;
};

namespace rcmf {
constexpr size_t max_archive_records = 1000000;
constexpr size_t max_connection_events = 1024;
constexpr size_t max_message_size = RCMF_WIRE_MAX_URI_SIZE + sizeof(rcmf_wire_object);
constexpr int io_timeout_ms = 5000;
}  // namespace rcmf

using PwriteFunction = ssize_t (*)(int, const void*, size_t, off_t);
bool PwriteFull(int fd, const void* data, size_t size, PwriteFunction pwrite_fn = nullptr);

class CodeObjectPublisher {
 public:
  CodeObjectPublisher();
  ~CodeObjectPublisher();
  CodeObjectPublisher(const CodeObjectPublisher&) = delete;
  CodeObjectPublisher& operator=(const CodeObjectPublisher&) = delete;

  bool Start();
  void Stop();
  void Shutdown();
  void PrepareFork();
  void ParentFork();
  void ChildFork();
  uint64_t Load(const hsa_tools_code_object_load_t& record);
  uint64_t Unload(const void* key);
  void AllocationFailure();
  CodeObjectSnapshot Snapshot() const;
  std::string SocketPath() const;
  std::array<uint8_t, 16> SessionUuid() const;

 private:
  friend struct CodeObjectPublisherTestPeer;

  struct Event {
    uint16_t type = RCMF_WIRE_ERROR;
    CodeObjectRecord record;
    rcmf_wire_unload unload = {};
    CodeObjectGap gap;
    uint64_t sequence = 0;
  };

  void ArchiveGapLocked(uint32_t kind, const char* detail);
  void DeliveryFailureLocked();
  void LogListenerError(const char* detail);
  void QueueEventLocked(Event event);
  void SignalWakeLocked();
  void ServerLoop();
  void ServeClient(int client);
  void CloseClientLocked();
  bool ReceiveHello(int client);
  bool SendHello(int client);
  bool SendSnapshot(int client, const CodeObjectSnapshot& snapshot);
  bool SendEvent(int client, const Event& event);
  bool SendMessage(int client, uint16_t type, uint64_t sequence, const void* payload, size_t size,
                   int fd = -1, const void* uri = nullptr, size_t uri_size = 0);

  mutable std::mutex mutex_;
  std::vector<CodeObjectRecord> records_;
  std::unordered_multimap<uint64_t, std::shared_ptr<CodeObjectBlob>> blobs_;
  std::unordered_map<const void*, size_t> active_keys_;
  std::shared_ptr<CodeObjectBlob> empty_blob_;
  std::vector<CodeObjectGap> gaps_;
  std::deque<Event> live_events_;
  uint64_t next_load_id_ = 1;
  uint64_t event_sequence_ = 0;
  uint64_t archive_gap_count_ = 0;
  uint64_t delivery_gap_count_ = 0;
  size_t connection_event_limit_ = rcmf::max_connection_events;
  bool running_ = false;
  bool stopping_ = false;
  bool session_initialized_ = false;
  bool client_active_ = false;
  bool subscription_active_ = false;
  bool disconnect_client_ = false;
  bool fork_disabled_ = false;
  std::atomic<bool> fail_copy_for_test_ = false;
  std::atomic<bool> fail_seal_for_test_ = false;
  std::atomic<bool> fail_queue_event_for_test_ = false;
  int listen_fd_ = -1;
  int client_fd_ = -1;
  int wake_fd_ = -1;
  pid_t socket_owner_pid_ = -1;
  std::string socket_path_;
  std::array<uint8_t, 16> session_uuid_ = {};
  std::function<void()> after_hello_hook_;
  std::function<void()> before_live_events_hook_;
  std::unique_ptr<std::thread> server_thread_;
};

}  // namespace tools
}  // namespace core
}  // namespace rocr

#endif  // HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_MEMFD_PUBLISHER_HPP_
