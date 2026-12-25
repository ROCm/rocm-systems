// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "internal.hpp"

#include <poll.h>
#include <sys/socket.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <new>

namespace rocprofiler::codeobj::memfd
{
namespace
{
class deadline
{
public:
    explicit deadline(int timeout_ms)
    : timeout_{timeout_ms}
    {}
    int remaining() const
    {
        if(timeout_ < 0) return -1;
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start_);
        return elapsed.count() >= timeout_
                   ? 0
                   : std::max(1, static_cast<int>(timeout_ - elapsed.count()));
    }

private:
    int                                   timeout_;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

int
wait_readable(int fd, const deadline& limit)
{
    bool attempted = false;
    while(true)
    {
        const int remaining = limit.remaining();
        if(remaining == 0 && attempted) return RCMF_TIMEOUT;
        attempted            = true;
        pollfd    descriptor = {fd, POLLIN, 0};
        const int result     = ::poll(&descriptor, 1, remaining);
        if(result > 0) return RCMF_OK;
        if(result == 0) return RCMF_TIMEOUT;
        if(errno == EINTR) continue;
        return fail(RCMF_ERROR, "poll failed with errno %d", errno);
    }
}

bool
valid_length(const wire_header& header)
{
    switch(header.type)
    {
        case WIRE_HELLO: return header.payload_size == sizeof(wire_hello);
        case WIRE_SNAPSHOT_BEGIN:
        case WIRE_SNAPSHOT_END: return header.payload_size == sizeof(wire_watermark);
        case WIRE_GAP:
            return header.payload_size >= sizeof(wire_gap) &&
                   header.payload_size <= sizeof(wire_gap) + RCMF_MAX_URI_SIZE;
        case WIRE_OBJECT:
            return header.payload_size >= sizeof(wire_object) &&
                   header.payload_size <= sizeof(wire_object) + RCMF_MAX_URI_SIZE;
        case WIRE_UNLOAD: return header.payload_size == sizeof(wire_unload);
        case WIRE_ERROR: return header.payload_size <= 65536;
        default: return false;
    }
}

int
cmsg_fd(const cmsghdr* cmsg, size_t index)
{
    int fd = -1;
    std::memcpy(&fd, CMSG_DATA(cmsg) + index * sizeof(int), sizeof(fd));
    return fd;
}

int
read_control(msghdr& msg, received_message& message)
{
    if((msg.msg_flags & (MSG_CTRUNC | MSG_TRUNC)) != 0)
    {
        for(auto* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg))
            if(cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
               cmsg->cmsg_len >= CMSG_LEN(0))
            {
                const size_t count = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                for(size_t i = 0; i < count; ++i)
                    (void) ::close(cmsg_fd(cmsg, i));
            }
        return fail(RCMF_ERROR, "truncated RCMF packet or control data");
    }
    for(auto* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg))
    {
        if(cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) continue;
        if(cmsg->cmsg_len < CMSG_LEN(0)) return fail(RCMF_ERROR, "invalid RCMF control data");
        const size_t bytes = cmsg->cmsg_len - CMSG_LEN(0);
        const size_t count = bytes / sizeof(int);
        if(count != 1 || message.memfd.is_open() || bytes % sizeof(int) != 0)
        {
            for(size_t i = 0; i < count; ++i)
                (void) ::close(cmsg_fd(cmsg, i));
            return fail(RCMF_ERROR, "RCMF message carries unexpected file descriptors");
        }
        message.memfd.reset(cmsg_fd(cmsg, 0));
    }
    return RCMF_OK;
}
}  // namespace

int
send_hello(int fd, const wire_hello& hello, int timeout_ms)
{
    wire_header header = {wire_magic, wire_version, WIRE_HELLO, 0, sizeof(wire_hello), 0};
    std::array<uint8_t, sizeof(header) + sizeof(hello)> bytes = {};
    std::memcpy(bytes.data(), &header, sizeof(header));
    std::memcpy(bytes.data() + sizeof(header), &hello, sizeof(hello));
    iovec  iov     = {bytes.data(), bytes.size()};
    msghdr msg     = {};
    msg.msg_iov    = &iov;
    msg.msg_iovlen = 1;
    deadline limit{timeout_ms};
    bool     attempted = false;
    while(true)
    {
        const int remaining = limit.remaining();
        if(remaining == 0 && attempted) return RCMF_TIMEOUT;
        attempted            = true;
        pollfd    descriptor = {fd, POLLOUT, 0};
        const int ready      = ::poll(&descriptor, 1, remaining);
        if(ready < 0 && errno == EINTR) continue;
        if(ready < 0) return fail(RCMF_ERROR, "HELLO poll failed with errno %d", errno);
        if(ready == 0) return RCMF_TIMEOUT;
        const ssize_t sent = ::sendmsg(fd, &msg, MSG_NOSIGNAL);
        if(sent < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if(sent != static_cast<ssize_t>(bytes.size()))
            return fail(RCMF_ERROR, "failed to send RCMF HELLO");
        return RCMF_OK;
    }
}

int
receive_message(int fd, int timeout_ms, received_message& message)
{
    received_message incoming;
    deadline         limit{timeout_ms};
    try
    {
        while(true)
        {
            const int status = wait_readable(fd, limit);
            if(status != RCMF_OK) return status;
            const ssize_t packet_size = ::recv(fd, nullptr, 0, MSG_PEEK | MSG_TRUNC);
            if(packet_size < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
                continue;
            if(packet_size == 0) return RCMF_EOF;
            if(packet_size < 0)
                return fail(RCMF_ERROR, "RCMF packet peek failed with errno %d", errno);
            if(packet_size < static_cast<ssize_t>(sizeof(wire_header)) ||
               packet_size > static_cast<ssize_t>(sizeof(wire_header) + sizeof(wire_object) +
                                                  RCMF_MAX_URI_SIZE))
                return fail(RCMF_ERROR, "RCMF packet exceeds protocol bounds");

            std::vector<uint8_t>  bytes(static_cast<size_t>(packet_size));
            iovec                 iov = {bytes.data(), bytes.size()};
            alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))];
            std::memset(control, 0, sizeof(control));
            msghdr msg           = {};
            msg.msg_iov          = &iov;
            msg.msg_iovlen       = 1;
            msg.msg_control      = control;
            msg.msg_controllen   = sizeof(control);
            const ssize_t amount = ::recvmsg(fd, &msg, MSG_CMSG_CLOEXEC);
            if(amount < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            if(amount < 0) return fail(RCMF_ERROR, "RCMF receive failed with errno %d", errno);
            if(amount == 0) return RCMF_EOF;
            const int control_status = read_control(msg, incoming);
            if(control_status != RCMF_OK) return control_status;
            if(amount != packet_size)
                return fail(RCMF_ERROR, "RCMF packet size changed during receive");

            std::memcpy(&incoming.header, bytes.data(), sizeof(incoming.header));
            if(incoming.header.magic != wire_magic || incoming.header.version != wire_version ||
               incoming.header.reserved != 0 ||
               incoming.header.payload_size != bytes.size() - sizeof(incoming.header) ||
               !valid_length(incoming.header))
                return fail(RCMF_ERROR, "invalid RCMF magic, version, type, or payload length");
            incoming.payload.assign(bytes.begin() + sizeof(incoming.header), bytes.end());
            if(incoming.header.type == WIRE_OBJECT && !incoming.memfd.is_open())
                return fail(RCMF_ERROR, "RCMF OBJECT has no memfd");
            if(incoming.header.type != WIRE_OBJECT && incoming.memfd.is_open())
                return fail(RCMF_ERROR, "RCMF non-OBJECT message carries a memfd");
            message = std::move(incoming);
            return RCMF_OK;
        }
    } catch(const std::bad_alloc&)
    {
        return fail(RCMF_ERROR, "out of memory receiving RCMF message");
    }
}
}  // namespace rocprofiler::codeobj::memfd
