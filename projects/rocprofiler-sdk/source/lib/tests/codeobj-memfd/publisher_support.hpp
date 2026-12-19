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

#ifndef RCMF_TEST_PUBLISHER_SUPPORT_HPP_
#define RCMF_TEST_PUBLISHER_SUPPORT_HPP_

#include "internal.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace
{
using namespace rocprofiler::codeobj::memfd;

struct record
{
    wire_object fields = {};
    std::string uri;
    uint64_t    sequence = 0;
    int         memfd    = -1;
};

struct outgoing
{
    uint16_t             type     = 0;
    uint64_t             sequence = 0;
    std::vector<uint8_t> payload;
    int                  memfd         = -1;
    uint32_t             declared_size = 0;
};

std::vector<uint8_t>
bytes_of(const void* data, size_t size)
{
    const auto* begin = static_cast<const uint8_t*>(data);
    return std::vector<uint8_t>(begin, begin + size);
}

outgoing
object_event(const record& item)
{
    outgoing event;
    event.type     = WIRE_OBJECT;
    event.sequence = item.sequence;
    event.payload.resize(sizeof(wire_object) + item.uri.size());
    std::memcpy(event.payload.data(), &item.fields, sizeof(item.fields));
    if(!item.uri.empty())
        std::memcpy(event.payload.data() + sizeof(item.fields), item.uri.data(), item.uri.size());
    event.memfd = item.memfd;
    return event;
}

outgoing
hello_event(const std::array<uint8_t, 16>& uuid)
{
    wire_hello hello = {};
    std::memcpy(&hello.session_lo, uuid.data(), 8);
    std::memcpy(&hello.session_hi, uuid.data() + 8, 8);
    hello.version = RCMF_WIRE_VERSION;
    return outgoing{WIRE_HELLO, 0, bytes_of(&hello, sizeof(hello))};
}

outgoing
watermark_event(uint16_t type, uint64_t sequence, uint64_t gaps)
{
    wire_watermark watermark = {sequence, gaps};
    return outgoing{type, sequence, bytes_of(&watermark, sizeof(watermark))};
}

outgoing
gap_event(uint64_t sequence, uint64_t count, uint32_t kind, const char* detail)
{
    wire_gap     gap = {count, kind, 0};
    outgoing     event{WIRE_GAP, sequence, bytes_of(&gap, sizeof(gap))};
    const size_t detail_size    = std::strlen(detail);
    const size_t payload_offset = event.payload.size();
    event.payload.resize(payload_offset + detail_size);
    std::memcpy(event.payload.data() + payload_offset, detail, detail_size);
    return event;
}

class connection
{
public:
    connection(file_descriptor                socket,
               std::vector<outgoing>          snapshot,
               std::string                    fault,
               const std::array<uint8_t, 16>& uuid)
    : socket_{std::move(socket)}
    , snapshot_{std::move(snapshot)}
    , fault_{std::move(fault)}
    , uuid_{uuid}
    {
        wake_.reset(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK));
        if(!wake_.is_open()) throw std::runtime_error("eventfd failed");
    }
    ~connection() { stop(); }

    void start()
    {
        worker_ = std::thread{[this] { run(); }};
    }

    void stop()
    {
        stop_ = true;
        if(socket_.is_open()) (void) ::shutdown(socket_.get(), SHUT_RDWR);
        wake();
        if(worker_.joinable()) worker_.join();
    }

    void pause() { paused_ = true; }

    uint64_t sent_packets() const { return sent_packets_.load(); }

    void enqueue(outgoing event)
    {
        {
            const std::lock_guard<std::mutex> lock{mutex_};
            if(stop_ || overflow_) return;
            if(queue_.size() >= 1024)
            {
                overflow_ = true;
                paused_   = false;
            }
            else
                queue_.push_back(std::move(event));
        }
        wake();
    }

private:
    void wake()
    {
        const uint64_t value = 1;
        while(true)
        {
            const ssize_t amount = ::write(wake_.get(), &value, sizeof(value));
            if(amount < 0 && errno == EINTR) continue;
            return;
        }
    }

    void drain_wake()
    {
        uint64_t value = 0;
        while(::read(wake_.get(), &value, sizeof(value)) < 0 && errno == EINTR)
        {}
    }

    bool receive_hello()
    {
        std::array<uint8_t, sizeof(wire_header) + sizeof(wire_hello)> bytes = {};
        iovec                 iov = {bytes.data(), bytes.size()};
        alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))];
        std::memset(control, 0, sizeof(control));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
        while(true)
        {
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());
            if(remaining.count() <= 0) return false;
            pollfd    descriptor = {socket_.get(), POLLIN, 0};
            const int ready      = ::poll(&descriptor, 1, static_cast<int>(remaining.count()));
            if(ready < 0 && errno == EINTR) continue;
            if(ready <= 0) return false;
            msghdr msg           = {};
            msg.msg_iov          = &iov;
            msg.msg_iovlen       = 1;
            msg.msg_control      = control;
            msg.msg_controllen   = sizeof(control);
            const ssize_t amount = ::recvmsg(socket_.get(), &msg, MSG_CMSG_CLOEXEC);
            if(amount < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            bool has_rights = false;
            for(auto* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg))
                if(cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
                   cmsg->cmsg_len >= CMSG_LEN(0))
                {
                    const size_t count = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                    for(size_t i = 0; i < count; ++i)
                    {
                        int fd = -1;
                        std::memcpy(&fd, CMSG_DATA(cmsg) + i * sizeof(int), sizeof(fd));
                        (void) ::close(fd);
                    }
                    has_rights = true;
                }
            if(amount != static_cast<ssize_t>(bytes.size()) || has_rights ||
               (msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) != 0)
                return false;
            break;
        }
        wire_header header = {};
        wire_hello  hello  = {};
        std::memcpy(&header, bytes.data(), sizeof(header));
        std::memcpy(&hello, bytes.data() + sizeof(header), sizeof(hello));
        return header.magic == RCMF_WIRE_MAGIC && header.version == RCMF_WIRE_VERSION &&
               header.type == WIRE_HELLO && header.sequence == 0 &&
               header.payload_size == sizeof(hello) && header.reserved == 0 &&
               hello.version == RCMF_WIRE_VERSION && hello.flags == 0;
    }

    bool send_packet(const outgoing& event)
    {
        wire_header header = {wire_magic,
                              wire_version,
                              event.type,
                              event.sequence,
                              event.declared_size != 0
                                  ? event.declared_size
                                  : static_cast<uint32_t>(event.payload.size()),
                              0};
        if(fault_ == "magic") header.magic = 0;
        if(fault_ == "version") header.version = 2;
        if(fault_ == "reserved") header.reserved = 1;
        std::vector<uint8_t> bytes(sizeof(header) + event.payload.size());
        std::memcpy(bytes.data(), &header, sizeof(header));
        if(!event.payload.empty())
            std::memcpy(bytes.data() + sizeof(header), event.payload.data(), event.payload.size());
        iovec                 iov = {bytes.data(), bytes.size()};
        alignas(cmsghdr) char control[CMSG_SPACE(2 * sizeof(int))];
        std::memset(control, 0, sizeof(control));
        msghdr msg     = {};
        msg.msg_iov    = &iov;
        msg.msg_iovlen = 1;
        if(event.memfd >= 0 && fault_ != "missing_fd")
        {
            msg.msg_control    = control;
            msg.msg_controllen = CMSG_SPACE(fault_ == "extra_fd" ? 2 * sizeof(int) : sizeof(int));
            auto* cmsg         = CMSG_FIRSTHDR(&msg);
            cmsg->cmsg_level   = SOL_SOCKET;
            cmsg->cmsg_type    = SCM_RIGHTS;
            cmsg->cmsg_len     = CMSG_LEN(fault_ == "extra_fd" ? 2 * sizeof(int) : sizeof(int));
            std::memcpy(CMSG_DATA(cmsg), &event.memfd, sizeof(event.memfd));
            if(fault_ == "extra_fd")
                std::memcpy(CMSG_DATA(cmsg) + sizeof(int), &event.memfd, sizeof(event.memfd));
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
        while(true)
        {
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());
            if(remaining.count() <= 0) return false;
            pollfd    descriptor = {socket_.get(), POLLOUT, 0};
            const int ready      = ::poll(&descriptor, 1, static_cast<int>(remaining.count()));
            if(ready < 0 && errno == EINTR) continue;
            if(ready <= 0) return false;
            const ssize_t sent = ::sendmsg(socket_.get(), &msg, MSG_NOSIGNAL);
            if(sent < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            if(sent != static_cast<ssize_t>(bytes.size())) return false;
            ++sent_packets_;
            return true;
        }
    }

    void run()
    {
        if(!receive_hello()) return;
        if(fault_ == "stall")
        {
            std::this_thread::sleep_for(std::chrono::seconds{6});
            return;
        }
        if(!send_packet(hello_event(uuid_))) return;
        for(const auto& event : snapshot_)
            if(!send_packet(event)) return;
        while(!stop_)
        {
            while(!stop_ && !paused_)
            {
                outgoing event;
                {
                    const std::lock_guard<std::mutex> lock{mutex_};
                    if(queue_.empty()) break;
                    event = std::move(queue_.front());
                    queue_.pop_front();
                }
                if(!send_packet(event)) return;
            }
            if(stop_) return;
            if(overflow_)
            {
                (void) ::shutdown(socket_.get(), SHUT_RDWR);
                return;
            }
            pollfd    descriptors[] = {{wake_.get(), POLLIN, 0}, {socket_.get(), 0, 0}};
            const int ready         = ::poll(descriptors, 2, -1);
            if(ready < 0 && errno == EINTR) continue;
            if(ready < 0) return;
            if((descriptors[0].revents & POLLIN) != 0) drain_wake();
            if(descriptors[1].revents != 0) return;
        }
    }

    file_descriptor         socket_;
    file_descriptor         wake_;
    std::vector<outgoing>   snapshot_;
    std::string             fault_;
    std::array<uint8_t, 16> uuid_;
    std::deque<outgoing>    queue_;
    std::mutex              mutex_;
    std::thread             worker_;
    std::atomic<bool>       stop_{false};
    std::atomic<bool>       paused_{false};
    std::atomic<bool>       overflow_{false};
    std::atomic<uint64_t>   sent_packets_{0};
};

}  // namespace

#endif
