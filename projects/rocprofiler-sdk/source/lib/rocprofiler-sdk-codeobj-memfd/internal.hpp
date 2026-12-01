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

#ifndef ROCPROFILER_SDK_CODEOBJ_MEMFD_INTERNAL_HPP_
#define ROCPROFILER_SDK_CODEOBJ_MEMFD_INTERNAL_HPP_

#include <rocm_codeobj/rcmf_protocol.h>
#include <rocprofiler-sdk-codeobj/memfd.h>

#include <unistd.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace rocprofiler::codeobj::memfd
{
inline constexpr uint32_t wire_magic   = RCMF_WIRE_MAGIC;
inline constexpr uint16_t wire_version = RCMF_WIRE_VERSION;

enum wire_type : uint16_t
{
    WIRE_HELLO          = RCMF_WIRE_HELLO,
    WIRE_SNAPSHOT_BEGIN = RCMF_WIRE_SNAPSHOT_BEGIN,
    WIRE_OBJECT         = RCMF_WIRE_OBJECT,
    WIRE_SNAPSHOT_END   = RCMF_WIRE_SNAPSHOT_END,
    WIRE_UNLOAD         = RCMF_WIRE_UNLOAD,
    WIRE_ERROR          = RCMF_WIRE_ERROR,
    WIRE_GAP            = RCMF_WIRE_GAP
};

using wire_header    = ::rcmf_wire_header;
using wire_hello     = ::rcmf_wire_hello;
using wire_watermark = ::rcmf_wire_watermark;
using wire_object    = ::rcmf_wire_object;
using wire_unload    = ::rcmf_wire_unload;
using wire_gap       = ::rcmf_wire_gap;

class file_descriptor
{
public:
    explicit file_descriptor(int fd = -1)
    : fd_{fd}
    {}
    ~file_descriptor() { reset(); }
    file_descriptor(const file_descriptor&)            = delete;
    file_descriptor& operator=(const file_descriptor&) = delete;
    file_descriptor(file_descriptor&& other) noexcept
    : fd_{other.release()}
    {}
    file_descriptor& operator=(file_descriptor&& other) noexcept
    {
        if(this != &other) reset(other.release());
        return *this;
    }
    int  get() const { return fd_; }
    bool is_open() const { return fd_ >= 0; }
    int  release() { return std::exchange(fd_, -1); }
    void reset(int fd = -1) noexcept
    {
        if(fd_ >= 0) (void) ::close(fd_);
        fd_ = fd;
    }

private:
    int fd_;
};

struct received_message
{
    wire_header          header = {};
    std::vector<uint8_t> payload;
    file_descriptor      memfd;
};

int
receive_message(int fd, int timeout_ms, received_message& message);
int
send_hello(int fd, const wire_hello& hello, int timeout_ms);
int
verify_blob(int fd, uint64_t elf_size, uint64_t expected_hash);
int
verify_empty_blob(int fd);
int
compare_blobs(int first, int second, uint64_t elf_size);
uint64_t
xxh64(const void* data, size_t size, uint64_t seed = 0);
int
fail(int status, const char* format, ...) __attribute__((format(printf, 2, 3)));
}  // namespace rocprofiler::codeobj::memfd

#endif
