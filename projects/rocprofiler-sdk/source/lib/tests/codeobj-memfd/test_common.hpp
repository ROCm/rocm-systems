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

#ifndef RCMF_TEST_COMMON_HPP_
#define RCMF_TEST_COMMON_HPP_

#include "common/filesystem.hpp"
#include "internal.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
namespace fs = rocprofiler::common::filesystem;
using rocprofiler::codeobj::memfd::file_descriptor;
using rocprofiler::codeobj::memfd::xxh64;

struct pipe_fds
{
    pipe_fds()
    {
        int fds[2] = {-1, -1};
        if(::pipe(fds) != 0) throw std::runtime_error("pipe failed");
        read.reset(fds[0]);
        write.reset(fds[1]);
    }
    file_descriptor read;
    file_descriptor write;
};

void
write_all(int fd, const std::string& value)
{
    size_t done = 0;
    while(done < value.size())
    {
        const ssize_t amount = ::write(fd, value.data() + done, value.size() - done);
        if(amount < 0 && errno == EINTR) continue;
        if(amount <= 0) throw std::runtime_error("fixture write failed");
        done += static_cast<size_t>(amount);
    }
}

std::string
read_line(int fd)
{
    std::string output;
    while(output.empty() || output.back() != '\n')
    {
        pollfd    descriptor = {fd, POLLIN, 0};
        const int ready      = ::poll(&descriptor, 1, 5000);
        if(ready < 0 && errno == EINTR) continue;
        if(ready <= 0) throw std::runtime_error("fixture response timeout");
        char          buffer[256];
        const ssize_t amount = ::read(fd, buffer, sizeof(buffer));
        if(amount < 0 && errno == EINTR) continue;
        if(amount <= 0) throw std::runtime_error("fixture response EOF");
        output.append(buffer, static_cast<size_t>(amount));
    }
    if(output.back() == '\n') output.pop_back();
    return output;
}

int
wait_pid(pid_t child)
{
    int status = 0;
    while(true)
    {
        const pid_t result = ::waitpid(child, &status, 0);
        if(result == child) return status;
        if(result < 0 && errno == EINTR) continue;
        if(result < 0 && errno == ECHILD) return status;
        if(result < 0)
        {
            if(::kill(child, SIGKILL) != 0 && errno != ESRCH)
                throw std::runtime_error("fixture SIGKILL failed");
        }
    }
}

fs::path
publisher_path()
{
    const fs::path self      = fs::read_symlink("/proc/self/exe");
    fs::path       candidate = self.parent_path() / "rcmf-test-publisher";
    if(fs::is_regular_file(candidate)) return candidate;
    const fs::path build = fs::path{RCMF_FIXTURE_BINARY_DIR} / "rcmf-test-publisher";
    if(fs::is_regular_file(build)) return build;
    throw std::runtime_error("publisher not found");
}

class publisher_fixture
{
public:
    explicit publisher_fixture(const std::string& fault = {}, bool spoof = false)
    : spoof_{spoof}
    {
        static std::atomic<unsigned> sequence{0};
        directory_ = fs::temp_directory_path() /
                     ("rcmf-test-" + std::to_string(::getpid()) + "-" + std::to_string(sequence++));
        if(::mkdir(directory_.c_str(), 0700) != 0) throw std::runtime_error("test mkdir failed");
        const char* previous = ::getenv("ROCM_CODEOBJ_SOCKET_DIR");
        if(previous != nullptr) previous_root_ = previous;
        if(::setenv("ROCM_CODEOBJ_SOCKET_DIR", directory_.c_str(), 1) != 0)
            throw std::runtime_error("setenv failed");
        pipe_fds input;
        pipe_fds output;
        child_ = ::fork();
        if(child_ < 0) throw std::runtime_error("fork failed");
        if(child_ == 0)
        {
            if(::dup2(input.read.get(), STDIN_FILENO) < 0 ||
               ::dup2(output.write.get(), STDOUT_FILENO) < 0)
                _exit(126);
            input.read.reset();
            input.write.reset();
            output.read.reset();
            output.write.reset();
            std::vector<std::string> args{publisher_path().string(), "--dir", directory_.string()};
            if(!fault.empty()) args.insert(args.end(), {"--fault", fault});
            if(spoof) args.insert(args.end(), {"--spoof-pid", std::to_string(::getpid() + 1)});
            std::vector<char*> argv;
            argv.reserve(args.size() + 1);
            for(auto& arg : args)
                argv.push_back(arg.data());
            argv.push_back(nullptr);
            ::execv(args.front().c_str(), argv.data());
            _exit(127);
        }
        input_  = std::move(input.write);
        output_ = std::move(output.read);
        try
        {
            if(read_line(output_.get()) != "READY") throw std::runtime_error("publisher not ready");
        } catch(...)
        {
            stop();
            throw;
        }
    }

    ~publisher_fixture()
    {
        stop();
        if(previous_root_.empty())
            (void) ::unsetenv("ROCM_CODEOBJ_SOCKET_DIR");
        else
            (void) ::setenv("ROCM_CODEOBJ_SOCKET_DIR", previous_root_.c_str(), 1);
        std::error_code ec;
        fs::remove_all(directory_, ec);
        fs::remove(directory_.string() + "-link", ec);
    }

    publisher_fixture(const publisher_fixture&) = delete;
    publisher_fixture& operator=(const publisher_fixture&) = delete;

    pid_t           pid() const { return child_; }
    pid_t           requested_pid() const { return child_ + (spoof_ ? 1 : 0); }
    const fs::path& directory() const { return directory_; }

    std::string command(const std::string& value)
    {
        write_all(input_.get(), value + '\n');
        return read_line(output_.get());
    }

    void wait_for_packets(uint64_t minimum)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
        while(true)
        {
            const std::string response = command("sent");
            ASSERT_EQ(response.compare(0, 5, "SENT "), 0) << response;
            if(std::stoull(response.substr(5)) >= minimum) return;
            ASSERT_GT(std::chrono::duration_cast<std::chrono::milliseconds>(
                          deadline - std::chrono::steady_clock::now())
                          .count(),
                      0)
                << response;
        }
    }

    int exit_target()
    {
        write_all(input_.get(), "exit\n");
        input_.reset();
        output_.reset();
        const int status = wait_pid(child_);
        child_           = -1;
        return status;
    }

    void make_symlink_root() const
    {
        const std::string link = directory_.string() + "-link";
        if(::symlink(directory_.c_str(), link.c_str()) != 0 ||
           ::setenv("ROCM_CODEOBJ_SOCKET_DIR", link.c_str(), 1) != 0)
            throw std::runtime_error("symlink root failed");
    }

private:
    void stop()
    {
        if(child_ <= 0) return;
        if(input_.is_open())
        {
            try
            {
                write_all(input_.get(), "quit\n");
            } catch(...)
            {}
        }
        input_.reset();
        output_.reset();
        (void) wait_pid(child_);
        child_ = -1;
    }

    fs::path        directory_;
    std::string     previous_root_;
    pid_t           child_ = -1;
    file_descriptor input_;
    file_descriptor output_;
    bool            spoof_ = false;
};

struct session_deleter
{
    void operator()(rcmf_session_t* session) const { rcmf_close(session); }
};
using session_ptr = std::unique_ptr<rcmf_session_t, session_deleter>;

session_ptr
open_ok(pid_t pid)
{
    rcmf_session_t* raw = nullptr;
    EXPECT_EQ(rcmf_open(pid, &raw), RCMF_OK) << rcmf_last_error();
    if(raw == nullptr) throw std::runtime_error(rcmf_last_error());
    return session_ptr{raw};
}

inline void
reconnect_ok(rcmf_session_t* session)
{
    ASSERT_NE(session, nullptr);
    EXPECT_EQ(rcmf_reconnect(session), RCMF_OK) << rcmf_last_error();
}

inline unsigned
open_fd_count()
{
    unsigned count = 0;
    for(const auto& entry : fs::directory_iterator{"/proc/self/fd"})
    {
        (void) entry;
        ++count;
    }
    return count;
}

int
read_status(rcmf_session_t* session, rcmf_object_t& out, int timeout_ms = 1000)
{
    out       = rcmf_object_t{};
    out.size  = RCMF_OBJECT_V1_SIZE;
    out.memfd = -1;
    return rcmf_read(session, &out, timeout_ms);
}

rcmf_object_t
read_ok(rcmf_session_t* session)
{
    rcmf_object_t out = {};
    EXPECT_EQ(read_status(session, out), RCMF_OK) << rcmf_last_error();
    return out;
}

void
expect_end(const rcmf_object_t& object, uint64_t watermark, uint64_t gaps = 0)
{
    EXPECT_EQ(object.type, RCMF_EVENT_SNAPSHOT_END);
    EXPECT_EQ(object.sequence, watermark);
    EXPECT_EQ(object.archive_gap_count, gaps);
    EXPECT_EQ(object.snapshot_complete, gaps == 0 ? 1u : 0u);
    EXPECT_EQ(object.memfd, -1);
}

void
expect_poisoned_error(rcmf_session_t* session)
{
    rcmf_object_t object = {};
    EXPECT_EQ(read_status(session, object), RCMF_ERROR) << rcmf_last_error();
    EXPECT_EQ(read_status(session, object), RCMF_ERROR) << rcmf_last_error();
}

inline void
expect_blob(int fd, uint64_t variant = 7)
{
    ASSERT_GE(fd, 0);
    std::vector<uint8_t> bytes(256);
    ASSERT_EQ(::pread(fd, bytes.data(), bytes.size(), 0), static_cast<ssize_t>(bytes.size()));
    for(size_t i = 0; i < bytes.size(); ++i)
        EXPECT_EQ(bytes[i], static_cast<uint8_t>(variant + i));
}

void
expect_object(const rcmf_object_t& object, uint64_t id, uint32_t state = RCMF_STATE_LIVE)
{
    EXPECT_EQ(object.type, RCMF_EVENT_OBJECT);
    EXPECT_EQ(object.load_id, id);
    EXPECT_EQ(object.state, state);
    EXPECT_EQ(object.executable, 0x5000 + id);
    EXPECT_EQ(object.load_base, 0x10000000 + id * 0x10000);
    EXPECT_EQ(object.load_size, 0x4000 + id);
    EXPECT_EQ(object.load_delta, static_cast<int64_t>(id) - 64);
    EXPECT_EQ(object.elf_size, 256u);
    EXPECT_EQ(object.gpu_id, 1234u);
    EXPECT_EQ(object.context, 7u);
    EXPECT_EQ(object.flags, RCMF_FLAG_REWRITTEN);
    ASSERT_NE(object.uri, nullptr);
    EXPECT_EQ(std::string{object.uri}, "memory://" + std::to_string(id));
    EXPECT_EQ(object.uri_size, std::string{object.uri}.size());
}
}  // namespace

#endif
