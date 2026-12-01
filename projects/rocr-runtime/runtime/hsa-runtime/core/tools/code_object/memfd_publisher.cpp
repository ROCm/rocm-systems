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

#include "core/tools/code_object/memfd_publisher.hpp"

#include "core/tools/code_object/xxh64.hpp"
#include "inc/hsa_api_trace.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>

#include <fcntl.h>
#include <linux/memfd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

namespace rocr {
namespace core {
namespace tools {
namespace {

class ScopedFd {
 public:
  explicit ScopedFd(int fd) : fd_(fd) {}
  ~ScopedFd() {
    if (fd_ >= 0) close(fd_);
  }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  ScopedFd(ScopedFd&&) = delete;
  ScopedFd& operator=(ScopedFd&&) = delete;

  int get() const { return fd_; }
  int release() {
    const int fd = fd_;
    fd_ = -1;
    return fd;
  }

 private:
  int fd_;
};

uint64_t NowNs() {
  timespec ts = {};
  if (clock_gettime(CLOCK_REALTIME, &ts) != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0) return 0;
  const auto sec = static_cast<uint64_t>(ts.tv_sec);
  const auto nsec = static_cast<uint64_t>(ts.tv_nsec);
  if (sec > (std::numeric_limits<uint64_t>::max() - nsec) / 1000000000ull) return 0;
  return sec * 1000000000ull + nsec;
}

int AddSeals(int fd) {
  constexpr unsigned seals = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
  int result;
  do {
    result = fcntl(fd, F_ADD_SEALS, seals);
  } while (result != 0 && errno == EINTR);
  return result == 0 && fcntl(fd, F_GET_SEALS) == static_cast<int>(seals) ? 0 : -1;
}

std::shared_ptr<CodeObjectBlob> CreateSealedBlob(const void* data, size_t size, bool fail_copy,
                                                 bool fail_seal) {
  ScopedFd fd(memfd_create("rocm-codeobj", MFD_ALLOW_SEALING | MFD_CLOEXEC));
  if (fd.get() < 0) return nullptr;
  int truncated;
  do {
    truncated = ftruncate(fd.get(), static_cast<off_t>(size));
  } while (truncated != 0 && errno == EINTR);
  if (truncated != 0 || fail_copy || !PwriteFull(fd.get(), data, size) || fail_seal ||
      AddSeals(fd.get()) != 0)
    return nullptr;
  auto blob = std::make_shared<CodeObjectBlob>();
  blob->size = size;
  blob->hash = Xxh64(data, size);
  blob->fd = fd.release();
  return blob;
}

bool ContentsEqual(int fd, const uint8_t* expected, uint64_t size) {
  std::array<uint8_t, 16 * 1024> buffer;
  size_t offset = 0;
  while (offset < size) {
    const size_t wanted = std::min(buffer.size(), static_cast<size_t>(size) - offset);
    size_t done = 0;
    while (done < wanted) {
      ssize_t amount;
      do {
        amount = pread(fd, buffer.data() + done, wanted - done, static_cast<off_t>(offset + done));
      } while (amount < 0 && errno == EINTR);
      if (amount <= 0) return false;
      done += static_cast<size_t>(amount);
    }
    if (memcmp(buffer.data(), expected + offset, wanted) != 0) return false;
    offset += wanted;
  }
  return true;
}

}  // namespace

CodeObjectBlob::~CodeObjectBlob() {
  if (fd >= 0) close(fd);
}

bool PwriteFull(int fd, const void* data, size_t size, PwriteFunction pwrite_fn) {
  if (pwrite_fn == nullptr) {
    pwrite_fn = [](int file, const void* buffer, size_t count, off_t offset) -> ssize_t {
      return ::pwrite(file, buffer, count, offset);
    };
  }
  const auto* bytes = static_cast<const uint8_t*>(data);
  size_t written = 0;
  while (written < size) {
    const size_t offset = written;
    if (offset > static_cast<size_t>(std::numeric_limits<off_t>::max())) return false;
    const ssize_t result =
        pwrite_fn(fd, bytes + written, size - written, static_cast<off_t>(offset));
    if (result < 0 && errno == EINTR) continue;
    if (result <= 0) return false;
    const auto amount = static_cast<size_t>(result);
    if (amount > size - written) return false;
    written += amount;
  }
  return true;
}

CodeObjectPublisher::CodeObjectPublisher() {
  static_assert(sizeof(size_t) == 8 && sizeof(void*) == 8, "RCMF v1 requires 64-bit targets");
  ScopedFd fd(memfd_create("rocm-codeobj-empty", MFD_ALLOW_SEALING | MFD_CLOEXEC));
  if (fd.get() >= 0 && AddSeals(fd.get()) == 0) {
    empty_blob_ = std::make_shared<CodeObjectBlob>();
    empty_blob_->fd = fd.release();
  } else {
    empty_blob_ = std::make_shared<CodeObjectBlob>();
  }
}

CodeObjectPublisher::~CodeObjectPublisher() { Stop(); }

uint64_t CodeObjectPublisher::Load(const hsa_tools_code_object_load_t& record) {
  if (fork_disabled_) return 0;
  auto fail = [this](const char* message) {
    std::lock_guard<std::mutex> lock(mutex_);
    ArchiveGapLocked(RCMF_WIRE_GAP_ARCHIVE, message);
    return uint64_t{0};
  };
  if (empty_blob_->fd < 0) return fail("dedicated empty memfd is unavailable");
  if (record.key == nullptr || record.uri == nullptr) return fail("missing load key or URI");
  if (record.elf_size > RCMF_WIRE_MAX_ELF_SIZE || (record.elf == nullptr && record.elf_size != 0))
    return fail("ELF size exceeds the RCMF limit or its pointer is null");
  const size_t uri_size = strnlen(record.uri, RCMF_WIRE_MAX_URI_SIZE + 1);
  const size_t elf_size = static_cast<size_t>(record.elf_size);
  auto blob = CreateSealedBlob(record.elf, elf_size, fail_copy_for_test_.exchange(false),
                               fail_seal_for_test_.exchange(false));

  std::lock_guard<std::mutex> lock(mutex_);
  if (records_.size() >= rcmf::max_archive_records || next_load_id_ == 0 ||
      event_sequence_ == std::numeric_limits<uint64_t>::max()) {
    ArchiveGapLocked(RCMF_WIRE_GAP_ARCHIVE, "code-object archive limits exhausted");
    return 0;
  }
  if (active_keys_.find(record.key) != active_keys_.end()) {
    ArchiveGapLocked(RCMF_WIRE_GAP_ARCHIVE, "duplicate active code-object key");
    return 0;
  }

  bool no_bytes = blob == nullptr;
  bool collision = false;
  bool reused = false;
  if (blob != nullptr) {
    auto candidates = blobs_.equal_range(blob->hash);
    for (auto it = candidates.first; it != candidates.second; ++it) {
      if (it->second->size != blob->size ||
          !ContentsEqual(it->second->fd, static_cast<const uint8_t*>(record.elf), blob->size)) {
        collision = true;
        continue;
      }
      blob = it->second;
      reused = true;
      break;
    }
  }
  if (collision && !reused) {
    no_bytes = true;
    blob.reset();
  }
  if (no_bytes)
    blob = empty_blob_;
  else if (!reused)
    blobs_.emplace(blob->hash, blob);

  CodeObjectRecord output;
  output.key = record.key;
  output.blob = blob;
  if (uri_size <= RCMF_WIRE_MAX_URI_SIZE) output.uri.assign(record.uri, uri_size);
  output.object.load_id = next_load_id_++;
  output.object.executable = record.executable;
  output.object.load_base = record.load_base;
  output.object.load_size = record.load_size;
  output.object.load_delta = record.load_delta;
  output.object.elf_size = record.elf_size;
  output.object.hash = no_bytes ? 0 : blob->hash;
  output.object.load_ns = NowNs();
  output.object.gpu_id = record.gpu_id;
  output.object.context = record.context;
  output.object.flags = (record.rewritten == 1 ? RCMF_WIRE_FLAG_REWRITTEN : 0) |
      (no_bytes ? RCMF_WIRE_FLAG_NO_BYTES : 0) |
      (uri_size > RCMF_WIRE_MAX_URI_SIZE ? RCMF_WIRE_FLAG_URI_OMITTED : 0);
  output.object.state = 1;
  output.object.uri_size = static_cast<uint32_t>(output.uri.size());

  if (uri_size > RCMF_WIRE_MAX_URI_SIZE)
    ArchiveGapLocked(RCMF_WIRE_GAP_URI, "code-object URI omitted above 64 KiB");
  if (no_bytes)
    ArchiveGapLocked(collision ? RCMF_WIRE_GAP_COLLISION : RCMF_WIRE_GAP_ARCHIVE,
                     collision ? "code-object hash collision" : "code-object copy or seal failed");
  if (event_sequence_ == std::numeric_limits<uint64_t>::max()) {
    ArchiveGapLocked(RCMF_WIRE_GAP_ARCHIVE, "event sequence exhausted");
    return 0;
  }
  output.sequence = ++event_sequence_;
  records_.push_back(output);
  try {
    active_keys_.emplace(record.key, records_.size() - 1);
  } catch (...) {
    records_.pop_back();
    throw;
  }
  QueueEventLocked(Event{RCMF_WIRE_OBJECT, output, {}, {}, output.sequence});
  return output.object.load_id;
}

uint64_t CodeObjectPublisher::Unload(const void* key) {
  if (fork_disabled_ || key == nullptr) return 0;
  std::lock_guard<std::mutex> lock(mutex_);
  const auto active = active_keys_.find(key);
  if (active == active_keys_.end()) return 0;
  auto& record = records_[active->second];
  const uint64_t load_id = record.object.load_id;
  record.object.state = 2;
  record.object.unload_ns = NowNs();
  record.key = nullptr;
  active_keys_.erase(active);
  if (event_sequence_ == std::numeric_limits<uint64_t>::max()) {
    ArchiveGapLocked(RCMF_WIRE_GAP_ARCHIVE, "event sequence exhausted");
    return load_id;
  }
  ++event_sequence_;
  rcmf_wire_unload unload = {load_id, record.object.unload_ns};
  QueueEventLocked(Event{RCMF_WIRE_UNLOAD, {}, unload, {}, event_sequence_});
  return load_id;
}

void CodeObjectPublisher::ArchiveGapLocked(uint32_t kind, const char* detail) {
  ++archive_gap_count_;
  if (event_sequence_ != std::numeric_limits<uint64_t>::max()) ++event_sequence_;
  try {
    CodeObjectGap gap = {{archive_gap_count_, kind, 0}, detail, event_sequence_};
    if (gaps_.size() < 64) gaps_.push_back(gap);
    QueueEventLocked(Event{RCMF_WIRE_GAP, {}, {}, gap, event_sequence_});
  } catch (const std::bad_alloc&) {
    DeliveryFailureLocked();
  }
}

void CodeObjectPublisher::AllocationFailure() {
  std::lock_guard<std::mutex> lock(mutex_);
  ArchiveGapLocked(RCMF_WIRE_GAP_ARCHIVE, "code-object publication allocation failure");
}

void CodeObjectPublisher::LogListenerError(const char* detail) {
  std::fprintf(stderr, "RCMF listener: %s\n", detail);
}

void CodeObjectPublisher::DeliveryFailureLocked() {
  ++delivery_gap_count_;
  disconnect_client_ = true;
  if (client_fd_ >= 0) shutdown(client_fd_, SHUT_RDWR);
  SignalWakeLocked();
}

void CodeObjectPublisher::QueueEventLocked(Event event) {
  if (!subscription_active_ || disconnect_client_) return;
  if (live_events_.size() >= connection_event_limit_) {
    DeliveryFailureLocked();
    return;
  }
  try {
    if (fail_queue_event_for_test_.exchange(false)) throw std::bad_alloc();
    live_events_.push_back(std::move(event));
  } catch (const std::bad_alloc&) {
    DeliveryFailureLocked();
    return;
  }
  SignalWakeLocked();
}

void CodeObjectPublisher::Shutdown() {
  if (fork_disabled_) return;
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& active : active_keys_) {
    auto& record = records_[active.second];
    record.object.state = 2;
    record.object.unload_ns = NowNs();
    record.key = nullptr;
    if (event_sequence_ != std::numeric_limits<uint64_t>::max()) {
      ++event_sequence_;
      QueueEventLocked(Event{RCMF_WIRE_UNLOAD,
                             {},
                             rcmf_wire_unload{record.object.load_id, record.object.unload_ns},
                             {},
                             event_sequence_});
    }
  }
  active_keys_.clear();
}

void CodeObjectPublisher::PrepareFork() { mutex_.lock(); }
void CodeObjectPublisher::ParentFork() { mutex_.unlock(); }

void CodeObjectPublisher::ChildFork() {
  if (listen_fd_ >= 0) close(listen_fd_);
  if (client_fd_ >= 0) close(client_fd_);
  if (wake_fd_ >= 0) close(wake_fd_);
  listen_fd_ = client_fd_ = wake_fd_ = -1;
  running_ = stopping_ = false;
  client_active_ = subscription_active_ = disconnect_client_ = false;
  live_events_.clear();
  active_keys_.clear();
  fork_disabled_ = true;
  session_uuid_.fill(0);
  session_initialized_ = false;
  socket_path_.clear();
  socket_owner_pid_ = -1;
  (void)server_thread_.release();
  mutex_.unlock();
}

CodeObjectSnapshot CodeObjectPublisher::Snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return {records_, gaps_, event_sequence_, archive_gap_count_, delivery_gap_count_};
}

std::string CodeObjectPublisher::SocketPath() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return socket_path_;
}

std::array<uint8_t, 16> CodeObjectPublisher::SessionUuid() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return session_uuid_;
}

}  // namespace tools
}  // namespace core
}  // namespace rocr
