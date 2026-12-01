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

#include "publisher_support.hpp"

namespace
{
class publisher
{
public:
    publisher(const std::string& directory, std::string fault, pid_t advertised_pid)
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

    static int create_empty_blob(size_t size = 0, bool seal = true)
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
