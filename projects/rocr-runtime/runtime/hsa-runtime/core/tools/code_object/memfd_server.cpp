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

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>

#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace rocr {
namespace core {
namespace tools {
namespace {

using Clock = std::chrono::steady_clock;

std::string SocketDirectory() {
  std::string directory;
  if (const char* override_dir = getenv("ROCM_CODEOBJ_SOCKET_DIR")) {
    directory = override_dir;
  } else {
    const char* runtime_dir = getenv("XDG_RUNTIME_DIR");
    const std::string base = runtime_dir != nullptr && *runtime_dir != '\0' ? runtime_dir : "/tmp";
    directory = base + "/rocm-codeobj-v1-" + std::to_string(static_cast<uint64_t>(geteuid()));
  }
  while (directory.size() > 1 && directory.back() == '/') directory.pop_back();
  return directory;
}

bool RandomBytes(void* output, size_t size) {
  auto* bytes = static_cast<uint8_t*>(output);
  while (size != 0) {
    const ssize_t amount = getrandom(bytes, size, 0);
    if (amount < 0 && errno == EINTR) continue;
    if (amount <= 0) return false;
    bytes += amount;
    size -= static_cast<size_t>(amount);
  }
  return true;
}

bool CheckDirectory(const std::string& path) {
  if (path.empty() || path.front() != '/') return false;
  if (mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) return false;
  struct stat info = {};
  return lstat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode) && info.st_uid == geteuid() &&
      (info.st_mode & 07777) == 0700;
}

int RemainingMs(Clock::time_point deadline) {
  const auto now = Clock::now();
  if (now >= deadline) return 0;
  const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
  return std::max(1, static_cast<int>(std::min<int64_t>(remaining.count(), 5000)));
}

bool WaitFor(int fd, short events, Clock::time_point deadline) {
  for (;;) {
    pollfd item = {fd, events, 0};
    const int timeout = RemainingMs(deadline);
    if (timeout == 0) return false;
    const int ready = poll(&item, 1, timeout);
    if (ready < 0 && errno == EINTR) continue;
    if (ready <= 0 || (item.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return false;
    if ((item.revents & events) != 0) return true;
  }
}

void DrainWake(int fd) {
  if (fd < 0) return;
  uint64_t value;
  for (;;) {
    const ssize_t amount = read(fd, &value, sizeof(value));
    if (amount == sizeof(value)) continue;
    if (amount < 0 && errno == EINTR) continue;
    break;
  }
}

}  // namespace

bool CodeObjectPublisher::Start() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!running_ && server_thread_) {
    if (server_thread_->joinable()) server_thread_->join();
    server_thread_.reset();
  }
  if (running_) return true;
  if (fork_disabled_ || empty_blob_->fd < 0) {
    LogListenerError("publication is disabled or its empty memfd is unavailable");
    return false;
  }
  stopping_ = false;
  subscription_active_ = disconnect_client_ = false;
  live_events_.clear();
  const std::string directory = SocketDirectory();
  if (!CheckDirectory(directory)) {
    LogListenerError("cannot create an absolute secure RCMF socket directory");
    return false;
  }
  if (!session_initialized_) {
    if (!RandomBytes(session_uuid_.data(), session_uuid_.size())) {
      LogListenerError("cannot create RCMF session UUID");
      return false;
    }
    session_initialized_ = true;
  }

  char random_hex[33];
  static constexpr char hex[] = "0123456789abcdef";
  for (size_t i = 0; i < session_uuid_.size(); ++i) {
    random_hex[i * 2] = hex[session_uuid_[i] >> 4];
    random_hex[i * 2 + 1] = hex[session_uuid_[i] & 15];
  }
  random_hex[32] = '\0';
  socket_path_ = directory + "/pid-" + std::to_string(static_cast<uint64_t>(getpid())) + "-" +
      random_hex + ".sock";
  if (socket_path_.size() >= sizeof(sockaddr_un::sun_path)) {
    LogListenerError("RCMF socket path is too long");
    return false;
  }

  listen_fd_ = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  wake_fd_ = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (listen_fd_ < 0 || wake_fd_ < 0) {
    if (listen_fd_ >= 0) close(listen_fd_);
    if (wake_fd_ >= 0) close(wake_fd_);
    listen_fd_ = wake_fd_ = -1;
    LogListenerError("cannot create RCMF listener or eventfd");
    return false;
  }
  sockaddr_un address = {};
  address.sun_family = AF_UNIX;
  memcpy(address.sun_path, socket_path_.c_str(), socket_path_.size() + 1);
  bool ok = bind(listen_fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0;
  if (ok) ok = chmod(socket_path_.c_str(), 0600) == 0;
  if (ok) ok = listen(listen_fd_, 4) == 0;
  if (!ok) {
    close(listen_fd_);
    close(wake_fd_);
    listen_fd_ = wake_fd_ = -1;
    unlink(socket_path_.c_str());
    LogListenerError("cannot bind RCMF listening socket");
    return false;
  }

  socket_owner_pid_ = getpid();
  try {
    running_ = true;
    server_thread_ = std::make_unique<std::thread>(&CodeObjectPublisher::ServerLoop, this);
  } catch (...) {
    running_ = false;
    close(listen_fd_);
    close(wake_fd_);
    listen_fd_ = wake_fd_ = -1;
    unlink(socket_path_.c_str());
    socket_owner_pid_ = -1;
    LogListenerError("cannot start RCMF server thread");
    return false;
  }
  return true;
}

void CodeObjectPublisher::SignalWakeLocked() {
  if (wake_fd_ < 0) return;
  const uint64_t one = 1;
  for (;;) {
    const ssize_t amount = write(wake_fd_, &one, sizeof(one));
    if (amount == sizeof(one) || (amount < 0 && errno == EAGAIN)) return;
    if (amount < 0 && errno == EINTR) continue;
    return;
  }
}

void CodeObjectPublisher::Stop() {
  if (fork_disabled_) return;
  std::unique_ptr<std::thread> thread;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& record : records_) {
      if (record.object.state == 1) record.object.state = 2;
    }
    active_keys_.clear();
    stopping_ = true;
    if (listen_fd_ >= 0) shutdown(listen_fd_, SHUT_RDWR);
    if (client_fd_ >= 0) shutdown(client_fd_, SHUT_RDWR);
    SignalWakeLocked();
    thread = std::move(server_thread_);
  }
  if (thread && thread->joinable()) thread->join();
  std::lock_guard<std::mutex> lock(mutex_);
  if (listen_fd_ >= 0) close(listen_fd_);
  listen_fd_ = -1;
  CloseClientLocked();
  if (wake_fd_ >= 0) close(wake_fd_);
  wake_fd_ = -1;
  if (socket_owner_pid_ == getpid() && !socket_path_.empty()) unlink(socket_path_.c_str());
  socket_owner_pid_ = -1;
  socket_path_.clear();
  running_ = stopping_ = false;
}

void CodeObjectPublisher::ServerLoop() {
  try {
    for (;;) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) return;
      }
      pollfd inputs[2] = {{listen_fd_, POLLIN, 0}, {wake_fd_, POLLIN, 0}};
      const int ready = poll(inputs, 2, -1);
      if (ready < 0 && errno == EINTR) continue;
      if (ready < 0) break;
      if ((inputs[1].revents & POLLIN) != 0) DrainWake(wake_fd_);
      if ((inputs[0].revents & POLLIN) == 0) continue;
      const int client = accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
      if (client < 0) continue;
      ucred credentials = {};
      socklen_t size = sizeof(credentials);
      if (getsockopt(client, SOL_SOCKET, SO_PEERCRED, &credentials, &size) != 0 ||
          size != sizeof(credentials) || credentials.pid <= 0 || credentials.uid != geteuid()) {
        close(client);
        continue;
      }
      ServeClient(client);
    }
  } catch (const std::exception& error) {
    std::lock_guard<std::mutex> lock(mutex_);
    LogListenerError(error.what());
  } catch (...) {
    std::lock_guard<std::mutex> lock(mutex_);
    LogListenerError("unknown server-thread exception");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  CloseClientLocked();
  if (listen_fd_ >= 0) close(listen_fd_);
  listen_fd_ = -1;
  if (wake_fd_ >= 0) close(wake_fd_);
  wake_fd_ = -1;
  if (socket_owner_pid_ == getpid() && !socket_path_.empty()) unlink(socket_path_.c_str());
  socket_owner_pid_ = -1;
  socket_path_.clear();
  running_ = false;
}

void CodeObjectPublisher::ServeClient(int client) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || client_active_) {
      close(client);
      return;
    }
    client_fd_ = client;
    client_active_ = true;
    subscription_active_ = false;
    disconnect_client_ = false;
    live_events_.clear();
  }
  try {
    if (!ReceiveHello(client) || !SendHello(client)) {
      std::lock_guard<std::mutex> lock(mutex_);
      CloseClientLocked();
      return;
    }
    if (after_hello_hook_) after_hello_hook_();

    CodeObjectSnapshot snapshot;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_ || disconnect_client_) {
        CloseClientLocked();
        return;
      }
      snapshot = {records_, gaps_, event_sequence_, archive_gap_count_, delivery_gap_count_};
      live_events_.clear();
      subscription_active_ = true;
    }
    if (!SendSnapshot(client, snapshot)) {
      std::lock_guard<std::mutex> lock(mutex_);
      CloseClientLocked();
      return;
    }
    if (before_live_events_hook_) before_live_events_hook_();

    for (;;) {
      Event event;
      bool have_event = false;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_ || disconnect_client_) break;
        if (!live_events_.empty()) {
          event = std::move(live_events_.front());
          live_events_.pop_front();
          have_event = true;
        }
      }
      if (have_event) {
        if (!SendEvent(client, event)) break;
        continue;
      }
      DrainWake(wake_fd_);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_ || disconnect_client_) break;
        if (!live_events_.empty()) continue;
      }

      pollfd inputs[2] = {{client, POLLIN, 0}, {wake_fd_, POLLIN, 0}};
      const int ready = poll(inputs, 2, -1);
      if (ready < 0 && errno == EINTR) continue;
      if (ready <= 0 || (inputs[0].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) break;
      if ((inputs[0].revents & POLLIN) != 0) {
        char buffer[64];
        (void)recv(client, buffer, sizeof(buffer), MSG_DONTWAIT);
        break;
      }
    }
  } catch (const std::exception& error) {
    LogListenerError(error.what());
  } catch (...) {
    LogListenerError("unknown client-thread exception");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  CloseClientLocked();
}

void CodeObjectPublisher::CloseClientLocked() {
  if (client_fd_ >= 0) close(client_fd_);
  client_fd_ = -1;
  client_active_ = false;
  subscription_active_ = false;
  disconnect_client_ = false;
  live_events_.clear();
}

bool CodeObjectPublisher::ReceiveHello(int client) {
  const auto deadline = Clock::now() + std::chrono::milliseconds(rcmf::io_timeout_ms);
  rcmf_wire_header header = {};
  rcmf_wire_hello hello = {};
  iovec vectors[2] = {{&header, sizeof(header)}, {&hello, sizeof(hello)}};
  char control[CMSG_SPACE(sizeof(int))] = {};
  msghdr message = {};
  message.msg_iov = vectors;
  message.msg_iovlen = 2;
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  for (;;) {
    message.msg_controllen = sizeof(control);
    message.msg_flags = 0;
    const ssize_t amount = recvmsg(client, &message, MSG_CMSG_CLOEXEC | MSG_DONTWAIT);
    if (amount >= 0) {
      bool descriptors = false;
      for (cmsghdr* cmsg = CMSG_FIRSTHDR(&message); cmsg != nullptr;
           cmsg = CMSG_NXTHDR(&message, cmsg)) {
        if (cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) continue;
        const size_t bytes = cmsg->cmsg_len - CMSG_LEN(0);
        for (size_t offset = 0; offset + sizeof(int) <= bytes; offset += sizeof(int)) {
          int received = -1;
          memcpy(&received, static_cast<uint8_t*>(CMSG_DATA(cmsg)) + offset, sizeof(received));
          close(received);
          descriptors = true;
        }
      }
      if (descriptors || message.msg_controllen != 0 ||
          (message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) != 0 ||
          amount != static_cast<ssize_t>(sizeof(header) + sizeof(hello)))
        return false;
      uint64_t session_lo;
      uint64_t session_hi;
      memcpy(&session_lo, session_uuid_.data(), sizeof(session_lo));
      memcpy(&session_hi, session_uuid_.data() + sizeof(session_lo), sizeof(session_hi));
      const bool pinned = hello.session_lo != 0 || hello.session_hi != 0;
      const bool session_matches =
          !pinned || (hello.session_lo == session_lo && hello.session_hi == session_hi);
      return header.magic == RCMF_WIRE_MAGIC && header.version == RCMF_WIRE_VERSION &&
          header.type == RCMF_WIRE_HELLO && header.sequence == 0 &&
          header.payload_size == sizeof(hello) && header.reserved == 0 &&
          hello.version == RCMF_WIRE_VERSION && hello.flags == 0 && session_matches;
    }
    if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) return false;
    if (!WaitFor(client, POLLIN, deadline)) return false;
  }
}

bool CodeObjectPublisher::SendHello(int client) {
  rcmf_wire_hello hello = {};
  memcpy(&hello.session_lo, session_uuid_.data(), sizeof(hello.session_lo));
  memcpy(&hello.session_hi, session_uuid_.data() + sizeof(hello.session_lo),
         sizeof(hello.session_hi));
  hello.version = RCMF_WIRE_VERSION;
  return SendMessage(client, RCMF_WIRE_HELLO, 0, &hello, sizeof(hello));
}

bool CodeObjectPublisher::SendSnapshot(int client, const CodeObjectSnapshot& snapshot) {
  const rcmf_wire_watermark watermark = {snapshot.sequence, snapshot.archive_gap_count};
  if (!SendMessage(client, RCMF_WIRE_SNAPSHOT_BEGIN, snapshot.sequence, &watermark,
                   sizeof(watermark)))
    return false;
  for (const auto& gap : snapshot.gaps) {
    Event event{RCMF_WIRE_GAP, {}, {}, gap, gap.sequence};
    if (!SendEvent(client, event)) return false;
  }
  for (const auto& record : snapshot.records) {
    Event event{RCMF_WIRE_OBJECT, record, {}, {}, record.sequence};
    if (!SendEvent(client, event)) return false;
  }
  return SendMessage(client, RCMF_WIRE_SNAPSHOT_END, snapshot.sequence, &watermark,
                     sizeof(watermark));
}

bool CodeObjectPublisher::SendEvent(int client, const Event& event) {
  if (event.type == RCMF_WIRE_OBJECT) {
    const auto& record = event.record;
    if (!record.blob || record.blob->fd < 0 || record.object.uri_size != record.uri.size() ||
        record.uri.size() > RCMF_WIRE_MAX_URI_SIZE)
      return false;
    return SendMessage(client, RCMF_WIRE_OBJECT, event.sequence, &record.object,
                       sizeof(record.object), record.blob->fd, record.uri.data(),
                       record.uri.size());
  }
  if (event.type == RCMF_WIRE_UNLOAD)
    return SendMessage(client, RCMF_WIRE_UNLOAD, event.sequence, &event.unload,
                       sizeof(event.unload));
  if (event.type == RCMF_WIRE_GAP) {
    return SendMessage(client, RCMF_WIRE_GAP, event.sequence, &event.gap.wire,
                       sizeof(event.gap.wire), -1, event.gap.detail.data(),
                       event.gap.detail.size());
  }
  if (event.type == RCMF_WIRE_ERROR)
    return SendMessage(client, RCMF_WIRE_ERROR, event.sequence, event.gap.detail.data(),
                       event.gap.detail.size());
  return false;
}

bool CodeObjectPublisher::SendMessage(int client, uint16_t type, uint64_t sequence,
                                      const void* payload, size_t size, int fd, const void* extra,
                                      size_t extra_size) {
  if (size > rcmf::max_message_size || extra_size > rcmf::max_message_size - size ||
      size + extra_size > std::numeric_limits<uint32_t>::max())
    return false;
  rcmf_wire_header header = {RCMF_WIRE_MAGIC,
                             RCMF_WIRE_VERSION,
                             type,
                             sequence,
                             static_cast<uint32_t>(size + extra_size),
                             0};
  iovec vectors[3] = {{&header, sizeof(header)},
                      {const_cast<void*>(payload), size},
                      {const_cast<void*>(extra), extra_size}};
  char control[CMSG_SPACE(sizeof(int))] = {};
  msghdr message = {};
  message.msg_iov = vectors;
  message.msg_iovlen = extra_size == 0 ? (size == 0 ? 1 : 2) : 3;
  if (fd >= 0) {
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    cmsghdr* cmsg = CMSG_FIRSTHDR(&message);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cmsg), &fd, sizeof(fd));
  }

  const auto deadline = Clock::now() + std::chrono::milliseconds(rcmf::io_timeout_ms);
  for (;;) {
    const ssize_t amount = sendmsg(client, &message, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (amount == static_cast<ssize_t>(sizeof(header) + size + extra_size)) return true;
    if (amount >= 0 || (amount < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK))
      return false;
    if (!WaitFor(client, POLLOUT, deadline)) return false;
  }
}

}  // namespace tools
}  // namespace core
}  // namespace rocr
