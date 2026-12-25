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

#ifndef RDC_MODULES_RDC_ROCP_RDCROCPPROTOCOL_H_
#define RDC_MODULES_RDC_ROCP_RDCROCPPROTOCOL_H_

// The messages between the profiler module (librdc_rocp.so, loaded by rdcd or by a process that
// embeds RDC) and its helper process (rdc_rocp_helper), which runs the profiler. A process that
// has used the GPUs' compute driver keeps them until it exits, so the profiler runs in a process
// of its own that exits when no profiling field is watched.
//
// The module starts the helper with one end of an AF_UNIX SOCK_SEQPACKET socket pair as file
// descriptor kHelperFd; each message is one packet:
//   helper -> module, once, when its profiler has started (or failed to): Hello
//   module -> helper: Sample, answered by one SampleReply
// The module stops the helper by shutting its end down: the helper exits when it reads the end.
// Both programs come from one RDC build, but a package update replaces the helper on disk while a
// running rdcd keeps the old module: a packet of another version, of another type than the one
// expected, or of a size that its counts do not account for ends the session. kVersion changes
// with any change to the messages or to what they mean.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "rdc/rdc.h"

namespace amd {
namespace rdc {
namespace rocp_ipc {

constexpr int kHelperFd = 3;
constexpr uint32_t kMagic = 0x50434452;  // "RDCP"
constexpr uint32_t kVersion = 1;
// Bounds of the counts in a packet, far above the profiler's GPU agents and fields.
constexpr uint32_t kMaxAgents = 256;
constexpr uint32_t kMaxFields = 256;
// The largest packet either side sends or accepts.
constexpr size_t kMaxMessageSize = 64 * 1024;

enum class MessageType : uint32_t { kHello = 1, kSample = 2, kSampleReply = 3 };

struct Hello {
  rdc_status_t status = RDC_ST_OK;  // the profiler's start: RDC_ST_OK, or why it failed
  std::vector<uint64_t> gpu_ids;    // the KFD id of each profiler agent, by agent index
};

struct Sample {
  uint32_t agent_index = 0;
  std::vector<uint32_t> fields;  // field ids, all of that agent
};

struct FieldResult {
  uint32_t field_id = 0;
  int32_t status = RDC_ST_OK;  // rdc_status_t
  uint32_t type = DOUBLE;      // INTEGER or DOUBLE
  uint32_t reserved = 0;
  union {
    double dbl;
    int64_t l_int;
  } value = {0.0};
};

struct SampleReply {
  std::vector<FieldResult> results;  // one per field of the Sample, in its order
};

std::vector<uint8_t> encode(const Hello& hello);
std::vector<uint8_t> encode(const Sample& sample);
std::vector<uint8_t> encode(const SampleReply& reply);

// Each returns false, and leaves its output unspecified, for a packet that is not one of its
// type: another magic, version or type, a reserved field that is not 0, a count above its bound,
// a size that the counts do not account for exactly, or a result of another type than INTEGER or
// DOUBLE.
bool decode(const std::vector<uint8_t>& packet, Hello* hello);
bool decode(const std::vector<uint8_t>& packet, Sample* sample);
bool decode(const std::vector<uint8_t>& packet, SampleReply* reply);

// Sends one packet; never raises SIGPIPE. False when the peer is gone or the send failed.
bool send_packet(int fd, const std::vector<uint8_t>& packet);

enum class ReceiveStatus {
  kPacket,   // one packet arrived
  kClosed,   // the peer shut its end down or exited
  kTimeout,  // nothing arrived in time
  kError,    // the socket failed, or the packet was larger than kMaxMessageSize
};

// Waits up to timeout_ms (a negative value waits without a limit) for one packet. A signal that
// interrupts the wait does not shorten it.
ReceiveStatus receive_packet(int fd, int timeout_ms, std::vector<uint8_t>* packet);

}  // namespace rocp_ipc
}  // namespace rdc
}  // namespace amd

#endif  // RDC_MODULES_RDC_ROCP_RDCROCPPROTOCOL_H_
