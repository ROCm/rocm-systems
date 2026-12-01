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

#ifndef ROCPROFILER_SDK_CODEOBJ_INTERNAL_HPP_
#define ROCPROFILER_SDK_CODEOBJ_INTERNAL_HPP_

#include <rocprofiler-sdk-codeobj/rcot.h>

#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace rocprofiler::codeobj
{
inline constexpr uint64_t max_registry_entries   = 1024 * 1024;
inline constexpr uint64_t max_registry_bytes     = 512 * 1024 * 1024;
inline constexpr uint64_t max_snapshot_uri_bytes = 64 * 1024 * 1024;
inline constexpr size_t   max_uri_size           = 1024 * 1024;
inline constexpr uint64_t max_elf_size           = 1024 * 1024 * 1024;

class file_descriptor
{
public:
    explicit file_descriptor(int fd = -1)
    : m_fd{fd}
    {}
    ~file_descriptor() { reset(); }

    file_descriptor(const file_descriptor&)            = delete;
    file_descriptor& operator=(const file_descriptor&) = delete;
    file_descriptor(file_descriptor&& other) noexcept
    : m_fd{other.release()}
    {}
    file_descriptor& operator=(file_descriptor&& other) noexcept
    {
        if(this != &other) reset(other.release());
        return *this;
    }

    int  get() const { return m_fd; }
    bool is_open() const { return m_fd >= 0; }
    int  release() { return std::exchange(m_fd, -1); }
    void reset(int fd = -1) noexcept
    {
        if(m_fd >= 0) (void) ::close(m_fd);
        m_fd = fd;
    }

private:
    int m_fd;
};

struct memory_region
{
    uint64_t address = 0;
    void*    output  = nullptr;
    size_t   size    = 0;
};

class target_memory
{
public:
    target_memory() = default;
    explicit target_memory(pid_t pid);

    int   open();
    bool  read(uint64_t address, void* output, size_t size) const;
    bool  readv(const memory_region* regions, size_t count) const;
    pid_t pid() const;

private:
    pid_t           m_pid = 0;
    file_descriptor m_mem;
};

struct owned_record
{
    rcot_code_object_t fields = {};
    std::string        uri;
};

bool
pread_all(int fd, uint64_t offset, void* output, size_t size);
const char*
errno_text(int error, char* buffer, size_t size);
int
memory_open_error(pid_t pid, const char* path, int error);
int
discover_registries(const target_memory& memory, std::vector<uint64_t>& addresses);
int
read_registry(const target_memory&       memory,
              uint64_t                   address,
              std::vector<owned_record>& output,
              uint64_t&                  snapshot_uri_bytes);
void
fetch_bytes(const target_memory& memory, owned_record& record, std::vector<uint8_t>& bytes);
uint64_t
xxh64(const void* data, size_t size, uint64_t seed = 0);
int
fail(int status, const char* format, ...) __attribute__((format(printf, 2, 3)));
}  // namespace rocprofiler::codeobj

#endif
