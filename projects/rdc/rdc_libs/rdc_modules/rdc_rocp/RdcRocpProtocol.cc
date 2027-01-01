/*
Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include "rdc_modules/rdc_rocp/RdcRocpProtocol.h"

#include <poll.h>
#include <sys/socket.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <type_traits>

namespace amd {
namespace rdc {
namespace rocp_ipc {

namespace {

struct Header {
  uint32_t magic;
  uint32_t version;
  uint32_t type;
  uint32_t reserved;
};

static_assert(std::is_trivially_copyable<FieldResult>::value && sizeof(FieldResult) == 24,
              "FieldResult is copied as bytes");

class Writer {
 public:
  explicit Writer(MessageType type) {
    const Header header = {kMagic, kVersion, static_cast<uint32_t>(type), 0};
    put(&header, sizeof(header));
  }
  template <typename T>
  void put(const T& value) {
    put(&value, sizeof(value));
  }
  void put(const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    out_.insert(out_.end(), bytes, bytes + size);
  }
  std::vector<uint8_t> take() { return std::move(out_); }

 private:
  std::vector<uint8_t> out_;
};

class Reader {
 public:
  Reader(const std::vector<uint8_t>& in, MessageType type) : in_(in), ok_(true) {
    Header header = {};
    ok_ = get(&header, sizeof(header)) && header.magic == kMagic && header.version == kVersion &&
          header.type == static_cast<uint32_t>(type) && header.reserved == 0;
  }
  template <typename T>
  bool get(T* value) {
    return get(value, sizeof(*value));
  }
  bool get(void* data, size_t size) {
    if (!ok_ || in_.size() - offset_ < size) {
      ok_ = false;
      return false;
    }
    std::memcpy(data, in_.data() + offset_, size);
    offset_ += size;
    return true;
  }
  // Whether every read so far succeeded and the reads used up the packet.
  bool done() const { return ok_ && offset_ == in_.size(); }

 private:
  const std::vector<uint8_t>& in_;
  size_t offset_ = 0;
  bool ok_;
};

bool is_value_type(uint32_t type) { return type == INTEGER || type == DOUBLE; }

}  // namespace

std::vector<uint8_t> encode(const Hello& hello) {
  Writer w(MessageType::kHello);
  w.put(static_cast<int32_t>(hello.status));
  w.put(static_cast<uint32_t>(hello.gpu_ids.size()));
  for (const uint64_t gpu_id : hello.gpu_ids) w.put(gpu_id);
  return w.take();
}

std::vector<uint8_t> encode(const Sample& sample) {
  Writer w(MessageType::kSample);
  w.put(sample.agent_index);
  w.put(static_cast<uint32_t>(sample.fields.size()));
  for (const uint32_t field : sample.fields) w.put(field);
  return w.take();
}

std::vector<uint8_t> encode(const SampleReply& reply) {
  Writer w(MessageType::kSampleReply);
  w.put(static_cast<uint32_t>(reply.results.size()));
  for (const FieldResult& result : reply.results) w.put(result);
  return w.take();
}

bool decode(const std::vector<uint8_t>& packet, Hello* hello) {
  Reader r(packet, MessageType::kHello);
  int32_t status = 0;
  uint32_t agents = 0;
  if (!r.get(&status) || !r.get(&agents) || agents > kMaxAgents) {
    return false;
  }
  hello->status = static_cast<rdc_status_t>(status);
  hello->gpu_ids.resize(agents);
  for (uint64_t& gpu_id : hello->gpu_ids) r.get(&gpu_id);
  return r.done();
}

bool decode(const std::vector<uint8_t>& packet, Sample* sample) {
  Reader r(packet, MessageType::kSample);
  uint32_t fields = 0;
  if (!r.get(&sample->agent_index) || !r.get(&fields) || fields > kMaxFields) {
    return false;
  }
  sample->fields.resize(fields);
  for (uint32_t& field : sample->fields) r.get(&field);
  return r.done();
}

bool decode(const std::vector<uint8_t>& packet, SampleReply* reply) {
  Reader r(packet, MessageType::kSampleReply);
  uint32_t results = 0;
  if (!r.get(&results) || results > kMaxFields) {
    return false;
  }
  reply->results.resize(results);
  for (FieldResult& result : reply->results) {
    if (!r.get(&result) || !is_value_type(result.type) || result.reserved != 0) {
      return false;
    }
  }
  return r.done();
}

bool send_packet(int fd, const std::vector<uint8_t>& packet) {
  if (packet.size() > kMaxMessageSize) {
    return false;
  }
  for (;;) {
    const ssize_t sent = send(fd, packet.data(), packet.size(), MSG_NOSIGNAL);
    if (sent >= 0) {
      return static_cast<size_t>(sent) == packet.size();
    }
    if (errno != EINTR) {
      return false;
    }
  }
}

ReceiveStatus receive_packet(int fd, int timeout_ms, std::vector<uint8_t>* packet) {
  using Clock = std::chrono::steady_clock;
  const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    int wait_ms = -1;
    if (timeout_ms >= 0) {
      const Clock::duration left = deadline - Clock::now();
      if (left <= Clock::duration::zero()) {
        return ReceiveStatus::kTimeout;
      }
      // Rounded up: a wait rounded down would end before the deadline.
      wait_ms = static_cast<int>(std::chrono::ceil<std::chrono::milliseconds>(left).count());
    }
    pollfd p = {fd, POLLIN, 0};
    const int ready = poll(&p, 1, wait_ms);
    if (ready < 0) {
      if (errno == EINTR) {
        continue;
      }
      return ReceiveStatus::kError;
    }
    if (ready == 0) {
      continue;  // the deadline check above ends the wait
    }
    if ((p.revents & POLLIN) == 0) {
      // No packet, and the socket was hung up or failed.
      return (p.revents & POLLHUP) != 0 ? ReceiveStatus::kClosed : ReceiveStatus::kError;
    }
    packet->resize(kMaxMessageSize);
    // MSG_TRUNC returns the packet's whole size, so a packet larger than the buffer is seen.
    const ssize_t size = recv(fd, packet->data(), packet->size(), MSG_TRUNC | MSG_DONTWAIT);
    if (size < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
        continue;
      }
      return ReceiveStatus::kError;
    }
    if (size == 0) {
      return ReceiveStatus::kClosed;  // no side sends an empty packet
    }
    if (static_cast<size_t>(size) > kMaxMessageSize) {
      return ReceiveStatus::kError;
    }
    packet->resize(static_cast<size_t>(size));
    return ReceiveStatus::kPacket;
  }
}

}  // namespace rocp_ipc
}  // namespace rdc
}  // namespace amd
