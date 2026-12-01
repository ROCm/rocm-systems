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
    wire_gap    gap = {count, kind, 0};
    outgoing    event{WIRE_GAP, sequence, bytes_of(&gap, sizeof(gap))};
    const auto* begin = reinterpret_cast<const uint8_t*>(detail);
    event.payload.insert(event.payload.end(), begin, begin + std::strlen(detail));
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

class publisher
{
public:
    publisher(std::string directory, std::string fault, pid_t advertised_pid)
    : fault_{std::move(fault)}
    {
        if(::mkdir(directory.c_str(), 0700) != 0 && errno != EEXIST)
            throw std::runtime_error("mkdir failed");
        size_t done = 0;
        while(done < uuid_.size())
        {
            const ssize_t amount = ::getrandom(uuid_.data() + done, uuid_.size() - done, 0);
            if(amount < 0 && errno == EINTR) continue;
            if(amount <= 0) throw std::runtime_error("getrandom failed");
            done += static_cast<size_t>(amount);
        }
        constexpr char hex[] = "0123456789abcdef";
        std::string    session;
        session.reserve(32);
        for(const auto value : uuid_)
        {
            session.push_back(hex[value >> 4]);
            session.push_back(hex[value & 0xf]);
        }
        path_ = directory + "/pid-" + std::to_string(advertised_pid) + "-" + session + ".sock";
        listen_.reset(::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
        if(!listen_.is_open()) throw std::runtime_error("socket failed");
        sockaddr_un address = {};
        address.sun_family  = AF_UNIX;
        if(path_.size() >= sizeof(address.sun_path))
            throw std::runtime_error("socket path too long");
        std::memcpy(address.sun_path, path_.c_str(), path_.size() + 1);
        if(::bind(listen_.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
           ::chmod(path_.c_str(), 0600) != 0 || ::listen(listen_.get(), 4) != 0)
            throw std::runtime_error("socket bind/listen failed");
    }

    ~publisher()
    {
        close_connection();
        (void) ::unlink(path_.c_str());
        for(const auto& item : records_)
            if((item.fields.flags & RCMF_FLAG_NO_BYTES) != 0) (void) ::close(item.memfd);
        for(const auto& blob : blobs_)
            if(blob.second >= 0) (void) ::close(blob.second);
    }

    int run()
    {
        std::cout << "READY\n" << std::flush;
        bool running = true;
        while(running)
        {
            pollfd descriptors[] = {{STDIN_FILENO, POLLIN, 0}, {listen_.get(), POLLIN, 0}};
            if(::poll(descriptors, 2, -1) < 0)
            {
                if(errno == EINTR) continue;
                throw std::runtime_error("poll failed");
            }
            if((descriptors[1].revents & POLLIN) != 0) accept_client();
            if((descriptors[0].revents & POLLIN) != 0)
            {
                std::string line;
                if(!std::getline(std::cin, line)) break;
                running = command(line);
            }
        }
        return 0;
    }

private:
    void close_connection()
    {
        if(client_) client_->stop();
        client_.reset();
    }

    void accept_client()
    {
        file_descriptor incoming{
            ::accept4(listen_.get(), nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK)};
        if(!incoming.is_open() || client_) return;
        const std::lock_guard<std::mutex> lock{archive_mutex_};
        if(!fault_.empty() && fault_ != "magic" && fault_ != "version" && fault_ != "reserved" &&
           fault_ != "stall" && fault_ != "unsealed" && fault_ != "wrong_size" &&
           fault_ != "unsealed_empty" && fault_ != "nonempty_empty" && records_.empty())
            add_record_locked(1, false, 7, 0);
        std::vector<outgoing> snapshot;
        const uint64_t        watermark = next_sequence_ - 1;
        snapshot.push_back(watermark_event(WIRE_SNAPSHOT_BEGIN, watermark, archive_gap_count_));
        for(const auto& item : records_)
            snapshot.push_back(object_event(item));
        if(archive_gap_count_ != 0)
            snapshot.push_back(
                gap_event(watermark, archive_gap_count_, archive_gap_kind_, "archive"));
        snapshot.push_back(watermark_event(WIRE_SNAPSHOT_END, watermark, archive_gap_count_));
        if(!fault_.empty() && fault_ != "magic" && fault_ != "version" && fault_ != "reserved" &&
           fault_ != "stall" && fault_ != "unsealed" && fault_ != "wrong_size" &&
           fault_ != "unsealed_empty" && fault_ != "nonempty_empty")
        {
            if(fault_ == "wire_error")
            {
                snapshot.clear();
                const std::string text = "injected publisher error";
                snapshot.push_back(outgoing{WIRE_ERROR, 0, bytes_of(text.data(), text.size())});
            }
            else if(fault_ == "object_before")
            {
                snapshot.clear();
                snapshot.push_back(object_event(records_.front()));
            }
            else if(fault_ == "nonmonotonic")
            {
                snapshot.push_back(gap_event(watermark + 1, 1, RCMF_WIRE_GAP_ARCHIVE, "first"));
                snapshot.push_back(gap_event(watermark + 1, 1, RCMF_WIRE_GAP_ARCHIVE, "second"));
            }
            else if(fault_ == "watermark_mismatch")
                snapshot.back() =
                    watermark_event(WIRE_SNAPSHOT_END, watermark + 1, archive_gap_count_);
            else if(fault_ == "gap_count_mismatch")
                snapshot.back() =
                    watermark_event(WIRE_SNAPSHOT_END, watermark, archive_gap_count_ + 1);
            else if(fault_ == "fd_non_object")
                snapshot.back().memfd = records_.front().memfd;
            else if(fault_ == "unload_snapshot")
            {
                snapshot.clear();
                snapshot.push_back(watermark_event(WIRE_SNAPSHOT_BEGIN, watermark, 0));
                const wire_unload unload = {1, 5000};
                snapshot.push_back(
                    outgoing{WIRE_UNLOAD, watermark + 1, bytes_of(&unload, sizeof(unload))});
            }
            else if(fault_ == "delivery_gap")
                snapshot.push_back(gap_event(watermark + 1, 0, RCMF_WIRE_GAP_DELIVERY, "delivery"));
            else if(fault_ == "nul_gap")
            {
                auto gap = gap_event(watermark + 1, 1, RCMF_WIRE_GAP_ARCHIVE, "bad");
                gap.payload.push_back(0);
                snapshot.push_back(std::move(gap));
            }
            else if(fault_ == "load_id_zero")
            {
                auto        event  = object_event(records_.front());
                wire_object fields = {};
                std::memcpy(&fields, event.payload.data(), sizeof(fields));
                fields.load_id = 0;
                std::memcpy(event.payload.data(), &fields, sizeof(fields));
                snapshot.push_back(std::move(event));
            }
            else
            {
                snapshot.clear();
                snapshot.push_back(
                    watermark_event(WIRE_SNAPSHOT_BEGIN, watermark, archive_gap_count_));
                auto event = object_event(records_.front());
                if(fault_ == "length") event.declared_size = 87;
                if(fault_ == "uri_cap")
                    event.declared_size = sizeof(wire_object) + RCMF_MAX_URI_SIZE + 1;
                if(fault_ == "truncated")
                {
                    event.declared_size = event.payload.size();
                    event.payload.resize(10);
                }
                snapshot.push_back(std::move(event));
            }
        }
        client_ =
            std::make_unique<connection>(std::move(incoming), std::move(snapshot), fault_, uuid_);
        client_->start();
    }

    std::pair<int, uint64_t> create_blob(uint64_t variant, size_t size = 256, bool seal = true)
    {
        std::vector<uint8_t> bytes(size);
        for(size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = static_cast<uint8_t>(variant + i);
        file_descriptor fd{::memfd_create("rocm-codeobj", MFD_ALLOW_SEALING | MFD_CLOEXEC)};
        if(!fd.is_open() || ::ftruncate(fd.get(), bytes.size()) != 0)
            throw std::runtime_error("memfd create/truncate failed");
        size_t done = 0;
        while(done < bytes.size())
        {
            const ssize_t amount =
                ::pwrite(fd.get(), bytes.data() + done, bytes.size() - done, done);
            if(amount < 0 && errno == EINTR) continue;
            if(amount <= 0) throw std::runtime_error("memfd write failed");
            done += static_cast<size_t>(amount);
        }
        constexpr int seals = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
        if(seal && ::fcntl(fd.get(), F_ADD_SEALS, seals) != 0)
            throw std::runtime_error("memfd seal failed");
        const uint64_t hash     = xxh64(bytes.data(), bytes.size());
        const auto     existing = blobs_.find(hash);
        if(existing != blobs_.end()) return {existing->second, hash};
        return {blobs_.emplace(hash, fd.release()).first->second, hash};
    }

    int create_empty_blob(size_t size = 0, bool seal = true)
    {
        file_descriptor fd{::memfd_create("rocm-codeobj-empty", MFD_ALLOW_SEALING | MFD_CLOEXEC)};
        constexpr int   seals = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
        if(!fd.is_open() || ::ftruncate(fd.get(), size) != 0)
            throw std::runtime_error("empty memfd failed");
        if(size != 0)
        {
            const char byte = 0;
            if(::pwrite(fd.get(), &byte, 1, 0) != 1)
                throw std::runtime_error("empty memfd write failed");
        }
        if(seal && ::fcntl(fd.get(), F_ADD_SEALS, seals) != 0)
            throw std::runtime_error("empty memfd seal failed");
        return fd.release();
    }

    void add_record_locked(uint64_t id,
                           bool     bad_hash,
                           uint64_t variant,
                           uint64_t forced_hash,
                           bool     no_bytes  = false,
                           bool     long_uri  = false,
                           size_t   blob_size = 256,
                           bool     seal_blob = true)
    {
        const auto blob = create_blob(variant, blob_size, seal_blob);
        record     item;
        item.fields.load_id    = id;
        item.fields.executable = 0x5000 + id;
        item.fields.load_base  = 0x10000000 + id * 0x10000;
        item.fields.load_size  = 0x4000 + id;
        item.fields.load_delta = static_cast<int64_t>(id) - 64;
        item.fields.elf_size   = 256;
        item.fields.hash       = forced_hash != 0 ? forced_hash : blob.second;
        if(bad_hash) item.fields.hash ^= 1;
        item.fields.load_ns  = 1000 + id;
        item.fields.gpu_id   = 1234;
        item.fields.context  = 7;
        item.fields.flags    = RCMF_FLAG_REWRITTEN;
        item.fields.state    = RCMF_STATE_LIVE;
        item.uri             = "memory://" + std::to_string(id);
        item.fields.uri_size = item.uri.size();
        item.sequence        = next_sequence_++;
        item.memfd           = no_bytes ? create_empty_blob(fault_ == "nonempty_empty" ? 1 : 0,
                                                  fault_ != "unsealed_empty")
                                        : blob.first;
        if(no_bytes) item.fields.flags |= RCMF_FLAG_NO_BYTES;
        if(long_uri)
        {
            item.uri.assign(RCMF_MAX_URI_SIZE + 1, 'u');
            item.uri.clear();
            item.fields.uri_size = 0;
            item.fields.flags |= RCMF_FLAG_URI_OMITTED;
        }
        records_.push_back(std::move(item));
        if(client_) client_->enqueue(object_event(records_.back()));
        if(long_uri) add_gap_locked(RCMF_WIRE_GAP_URI);
    }

    void replace_uuid()
    {
        size_t done = 0;
        while(done < uuid_.size())
        {
            const ssize_t amount = ::getrandom(uuid_.data() + done, uuid_.size() - done, 0);
            if(amount < 0 && errno == EINTR) continue;
            if(amount <= 0) throw std::runtime_error("getrandom failed");
            done += static_cast<size_t>(amount);
        }
    }

    void add_gap_locked(uint32_t kind)
    {
        ++archive_gap_count_;
        archive_gap_kind_ = kind;
        if(client_)
            client_->enqueue(gap_event(next_sequence_, archive_gap_count_, kind, "archive gap"));
        ++next_sequence_;
    }

    bool command(const std::string& line)
    {
        std::istringstream input{line};
        std::string        action;
        uint64_t           id = 0;
        input >> action >> id;
        if(action == "quit" || action == "exit") return false;
        if(action == "sent")
        {
            std::cout << "SENT " << (client_ ? client_->sent_packets() : 0) << '\n' << std::flush;
            return true;
        }
        if(action == "drop")
            close_connection();
        else if(action == "pause")
        {
            if(client_) client_->pause();
        }
        else if(action == "gap")
        {
            const std::lock_guard<std::mutex> lock{archive_mutex_};
            add_gap_locked(RCMF_WIRE_GAP_ARCHIVE);
        }
        else if(action == "load" || action == "bad_hash" || action == "collision" ||
                action == "no_bytes" || action == "long_uri" || action == "unsealed" ||
                action == "wrong_size" || action == "unsealed_empty" || action == "nonempty_empty")
        {
            const std::lock_guard<std::mutex> lock{archive_mutex_};
            if(action == "collision")
            {
                const bool second = collision_hash_ != 0;
                if(!second) collision_hash_ = create_blob(7).second;
                add_record_locked(id, false, second ? 8 : 7, collision_hash_);
                if(second) add_gap_locked(RCMF_WIRE_GAP_COLLISION);
            }
            else
            {
                const bool no_bytes = action == "no_bytes" || action == "unsealed_empty" ||
                                      action == "nonempty_empty";
                add_record_locked(id,
                                  action == "bad_hash",
                                  7,
                                  0,
                                  no_bytes,
                                  action == "long_uri",
                                  action == "wrong_size" ? 128 : 256,
                                  action != "unsealed");
                if(no_bytes) add_gap_locked(RCMF_WIRE_GAP_ARCHIVE);
            }
        }
        else if(action == "reload")
        {
            const std::lock_guard<std::mutex> lock{archive_mutex_};
            const auto                        it =
                std::find_if(records_.begin(), records_.end(), [id](const record& item) {
                    return item.fields.load_id == id;
                });
            if(it == records_.end()) throw std::runtime_error("unknown reload id");
            it->fields.state = RCMF_STATE_LIVE;
            it->sequence     = next_sequence_++;
            if(client_) client_->enqueue(object_event(*it));
        }
        else if(action == "unload")
        {
            uint64_t unload_ns = 0;
            input >> unload_ns;
            const std::lock_guard<std::mutex> lock{archive_mutex_};
            const auto                        it =
                std::find_if(records_.begin(), records_.end(), [id](const record& item) {
                    return item.fields.load_id == id;
                });
            if(it == records_.end()) throw std::runtime_error("unknown unload id");
            it->fields.state     = RCMF_STATE_UNLOADED;
            it->fields.unload_ns = unload_ns;
            it->sequence         = next_sequence_++;
            wire_unload unload   = {id, unload_ns};
            if(client_)
                client_->enqueue(
                    outgoing{WIRE_UNLOAD, it->sequence, bytes_of(&unload, sizeof(unload))});
        }
        else if(action == "shutdown")
        {
            const std::lock_guard<std::mutex> lock{archive_mutex_};
            for(auto& item : records_)
            {
                if(item.fields.state != RCMF_STATE_LIVE) continue;
                item.fields.state     = RCMF_STATE_UNLOADED;
                item.fields.unload_ns = 9000;
                item.sequence         = next_sequence_++;
                wire_unload unload    = {item.fields.load_id, item.fields.unload_ns};
                if(client_)
                    client_->enqueue(
                        outgoing{WIRE_UNLOAD, item.sequence, bytes_of(&unload, sizeof(unload))});
            }
        }
        else if(action == "new_uuid")
            replace_uuid();
        else if(action == "zero_uuid")
            uuid_.fill(0);
        else if(action == "reinit")
        {}
        else if(action == "high_seq")
        {
            const std::lock_guard<std::mutex> lock{archive_mutex_};
            next_sequence_ = (uint64_t{1} << 32) + 1;
        }
        else if(action == "fork")
        {
            const pid_t child = ::fork();
            if(child == 0) _exit(0);
            if(child < 0) throw std::runtime_error("fork failed");
            int status = 0;
            while(::waitpid(child, &status, 0) < 0)
            {
                if(errno == EINTR) continue;
                throw std::runtime_error("fork waitpid failed");
            }
        }
        else
            throw std::runtime_error("unknown publisher command");
        std::cout << "OK\n" << std::flush;
        return true;
    }

    std::string                       fault_;
    std::string                       path_;
    std::array<uint8_t, 16>           uuid_ = {};
    file_descriptor                   listen_;
    std::unique_ptr<connection>       client_;
    std::mutex                        archive_mutex_;
    std::unordered_map<uint64_t, int> blobs_;
    std::vector<record>               records_;
    uint64_t                          archive_gap_count_ = 0;
    uint32_t                          archive_gap_kind_  = RCMF_WIRE_GAP_ARCHIVE;
    uint64_t                          collision_hash_    = 0;
    uint64_t                          next_sequence_     = 1;
};
}  // namespace

int
main(int argc, char** argv)
{
    (void) ::signal(SIGPIPE, SIG_IGN);
    if(argc < 3 || std::string{argv[1]} != "--dir") return 2;
    std::string fault;
    pid_t       advertised = ::getpid();
    for(int i = 3; i < argc; ++i)
    {
        if(std::string{argv[i]} == "--fault" && i + 1 < argc)
            fault = argv[++i];
        else if(std::string{argv[i]} == "--spoof-pid" && i + 1 < argc)
            advertised = std::stol(argv[++i]);
        else
            return 2;
    }
    try
    {
        publisher target{argv[2], fault, advertised};
        return target.run();
    } catch(const std::exception& error)
    {
        std::cerr << "publisher failure: " << error.what() << '\n';
        return 1;
    }
}
