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

#ifndef HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_TESTS_TEST_PROTOCOL_HPP_
#define HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_TESTS_TEST_PROTOCOL_HPP_

#include "core/tools/code_object/memfd_publisher.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

namespace code_object_test {

struct Message {
  uint16_t type = RCMF_WIRE_ERROR;
  uint64_t sequence = 0;
  rcmf_wire_hello hello = {};
  rcmf_wire_object object = {};
  rcmf_wire_unload unload = {};
  rcmf_wire_gap gap = {};
  uint64_t watermark = 0;
  uint64_t archive_gap_count = 0;
  std::string uri;
  std::string error;
  int memfd = -1;
};

class Client {
 public:
  Client() = default;
  ~Client() { Close(); }
  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  void Close() {
    if (fd >= 0) close(fd);
    fd = -1;
    for (int memfd : memfds) {
      if (memfd >= 0) close(memfd);
    }
    memfds.clear();
  }

  int fd = -1;
  std::array<uint8_t, 16> session_uuid = {};
  std::vector<int> memfds;
  std::vector<uint8_t> packet;
  size_t packet_capacity = 0;
};

inline bool ReadMessage(Client& client, Message& output, int timeout_ms, std::string& error) {
  namespace rcmf = rocr::core::tools::rcmf;
  pollfd input = {client.fd, POLLIN, 0};
  int ready;
  do {
    ready = poll(&input, 1, timeout_ms);
  } while (ready < 0 && errno == EINTR);
  if (ready == 0) {
    error = "timeout";
    return false;
  }
  if (ready < 0 || (input.revents & POLLIN) == 0) {
    error = "transport closed";
    return false;
  }

  const size_t capacity = client.packet_capacity == 0
      ? sizeof(rcmf_wire_header) + rcmf::max_message_size
      : client.packet_capacity;
  client.packet.resize(capacity);
  auto& packet = client.packet;
  std::vector<uint8_t> control(CMSG_SPACE(2 * sizeof(int)));
  iovec vector = {packet.data(), packet.size()};
  msghdr message = {};
  message.msg_iov = &vector;
  message.msg_iovlen = 1;
  message.msg_control = control.data();
  message.msg_controllen = control.size();
  ssize_t amount;
  do {
    amount = recvmsg(client.fd, &message, MSG_CMSG_CLOEXEC);
  } while (amount < 0 && errno == EINTR);
  if (amount < 0) {
    error = "transport closed";
    return false;
  }

  std::vector<int> received_fds;
  for (cmsghdr* cmsg = CMSG_FIRSTHDR(&message); cmsg != nullptr;
       cmsg = CMSG_NXTHDR(&message, cmsg)) {
    if (cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) continue;
    const size_t bytes = cmsg->cmsg_len - CMSG_LEN(0);
    for (size_t offset = 0; offset + sizeof(int) <= bytes; offset += sizeof(int)) {
      int fd = -1;
      memcpy(&fd, static_cast<uint8_t*>(CMSG_DATA(cmsg)) + offset, sizeof(fd));
      received_fds.push_back(fd);
    }
  }
  auto reject = [&](const char* reason) {
    for (int fd : received_fds) close(fd);
    error = reason;
    return false;
  };
  if ((message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) != 0 ||
      amount < static_cast<ssize_t>(sizeof(rcmf_wire_header))) {
    for (int fd : received_fds) close(fd);
    error = "truncated packet";
    return false;
  }

  rcmf_wire_header header = {};
  memcpy(&header, packet.data(), sizeof(header));
  const bool object_message = header.type == RCMF_WIRE_OBJECT;
  if (received_fds.size() != (object_message ? 1u : 0u))
    return reject("unexpected descriptor count");
  if (header.magic != RCMF_WIRE_MAGIC || header.version != RCMF_WIRE_VERSION ||
      header.reserved != 0 || header.payload_size > rcmf::max_message_size ||
      amount != static_cast<ssize_t>(sizeof(header) + header.payload_size))
    return reject("malformed header");

  output = {};
  output.sequence = header.sequence;
  output.type = static_cast<uint16_t>(header.type);
  const uint8_t* payload = packet.data() + sizeof(header);
  if (object_message) {
    if (header.payload_size < sizeof(rcmf_wire_object)) return reject("malformed object");
    memcpy(&output.object, payload, sizeof(output.object));
    if (output.object.uri_size != header.payload_size - sizeof(rcmf_wire_object) ||
        output.object.uri_size > RCMF_WIRE_MAX_URI_SIZE ||
        ((output.object.flags & RCMF_WIRE_FLAG_URI_OMITTED) != 0 && output.object.uri_size != 0))
      return reject("malformed URI");
    output.uri.assign(reinterpret_cast<const char*>(payload + sizeof(rcmf_wire_object)),
                      output.object.uri_size);
    output.memfd = received_fds.front();
    client.memfds.push_back(received_fds.front());
  } else if (header.type == RCMF_WIRE_UNLOAD) {
    if (header.payload_size != sizeof(rcmf_wire_unload)) return reject("malformed unload");
    memcpy(&output.unload, payload, sizeof(output.unload));
  } else if (header.type == RCMF_WIRE_SNAPSHOT_BEGIN || header.type == RCMF_WIRE_SNAPSHOT_END) {
    if (header.payload_size != sizeof(rcmf_wire_watermark)) return reject("malformed watermark");
    rcmf_wire_watermark watermark = {};
    memcpy(&watermark, payload, sizeof(watermark));
    if (watermark.sequence != header.sequence) return reject("watermark sequence mismatch");
    output.watermark = watermark.sequence;
    output.archive_gap_count = watermark.archive_gap_count;
  } else if (header.type == RCMF_WIRE_HELLO) {
    if (header.payload_size != sizeof(rcmf_wire_hello) || header.sequence != 0)
      return reject("malformed hello");
    memcpy(&output.hello, payload, sizeof(output.hello));
    if (output.hello.version != RCMF_WIRE_VERSION || output.hello.flags != 0)
      return reject("malformed hello");
  } else if (header.type == RCMF_WIRE_GAP) {
    if (header.payload_size < sizeof(rcmf_wire_gap)) return reject("malformed gap");
    memcpy(&output.gap, payload, sizeof(output.gap));
    if (output.gap.reserved != 0) return reject("malformed gap");
    output.archive_gap_count = output.gap.archive_gap_count;
    output.error.assign(reinterpret_cast<const char*>(payload + sizeof(rcmf_wire_gap)),
                        header.payload_size - sizeof(rcmf_wire_gap));
  } else if (header.type == RCMF_WIRE_ERROR) {
    output.error.assign(reinterpret_cast<const char*>(payload), header.payload_size);
  } else {
    return reject("unknown message type");
  }
  return true;
}

inline bool OpenClient(pid_t pid, const std::string& directory, Client& client,
                       std::string& error) {
  namespace rcmf = rocr::core::tools::rcmf;
  struct stat info = {};
  if (directory.empty() || directory.front() != '/' || lstat(directory.c_str(), &info) != 0 ||
      !S_ISDIR(info.st_mode) || info.st_uid != geteuid() || (info.st_mode & 07777) != 0700) {
    error = "unsafe socket root";
    return false;
  }
  DIR* dir = opendir(directory.c_str());
  if (dir == nullptr) {
    error = "socket directory not found";
    return false;
  }
  const std::string prefix = "pid-" + std::to_string(static_cast<uint64_t>(pid)) + "-";
  std::vector<std::string> candidates;
  while (dirent* entry = readdir(dir)) {
    const std::string name = entry->d_name;
    const bool suffix =
        name.size() == prefix.size() + 32 + 5 && name.compare(name.size() - 5, 5, ".sock") == 0;
    const bool hex = suffix &&
        std::all_of(name.begin() + prefix.size(), name.end() - 5,
                    [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
    if (name.compare(0, prefix.size(), prefix) == 0 && hex) candidates.push_back(name);
  }
  closedir(dir);
  for (const auto& name : candidates) {
    const std::string path = directory + "/" + name;
    if (path.size() >= sizeof(sockaddr_un::sun_path)) continue;
    const int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (fd < 0) continue;
    sockaddr_un address = {};
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, path.c_str(), path.size() + 1);
    ucred credentials = {};
    socklen_t credential_size = sizeof(credentials);
    if (connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
        getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &credentials, &credential_size) != 0 ||
        credential_size != sizeof(credentials) || credentials.pid <= 0 || credentials.pid != pid ||
        credentials.uid != geteuid()) {
      close(fd);
      continue;
    }
    client.fd = fd;
    rcmf_wire_hello hello = {};
    memcpy(&hello.session_lo, client.session_uuid.data(), sizeof(hello.session_lo));
    memcpy(&hello.session_hi, client.session_uuid.data() + sizeof(hello.session_lo),
           sizeof(hello.session_hi));
    hello.version = RCMF_WIRE_VERSION;
    rcmf_wire_header header = {
        RCMF_WIRE_MAGIC, RCMF_WIRE_VERSION, RCMF_WIRE_HELLO, 0, sizeof(hello), 0};
    iovec vectors[2] = {{&header, sizeof(header)}, {&hello, sizeof(hello)}};
    msghdr request = {};
    request.msg_iov = vectors;
    request.msg_iovlen = 2;
    Message response;
    if (sendmsg(fd, &request, MSG_NOSIGNAL) !=
            static_cast<ssize_t>(sizeof(header) + sizeof(hello)) ||
        !ReadMessage(client, response, rocr::core::tools::rcmf::io_timeout_ms, error) ||
        response.type != RCMF_WIRE_HELLO) {
      client.Close();
      continue;
    }
    std::array<uint8_t, 16> session = {};
    memcpy(session.data(), &response.hello.session_lo, sizeof(response.hello.session_lo));
    memcpy(session.data() + sizeof(response.hello.session_lo), &response.hello.session_hi,
           sizeof(response.hello.session_hi));
    const bool pinned = std::any_of(client.session_uuid.begin(), client.session_uuid.end(),
                                    [](uint8_t byte) { return byte != 0; });
    if (pinned && session != client.session_uuid) {
      client.Close();
      continue;
    }
    client.session_uuid = session;
    error.clear();
    return true;
  }
  client.Close();
  error = "publisher not found";
  return false;
}

}  // namespace code_object_test

#endif  // HSA_RUNTIME_CORE_TOOLS_CODE_OBJECT_TESTS_TEST_PROTOCOL_HPP_
