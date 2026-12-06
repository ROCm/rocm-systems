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
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

namespace rocprofiler::codeobj
{
namespace
{
void*
remote_address(uint64_t address)
{
    // Supported Linux ABIs use the same flat representation for uintptr_t and remote addresses.
    static_assert(sizeof(void*) == sizeof(uintptr_t));
    const auto value = static_cast<uintptr_t>(address);
    void*      ptr   = nullptr;
    std::memcpy(&ptr, &value, sizeof(ptr));
    return ptr;
}
}  // namespace

const char*
errno_text(int error, char* buffer, size_t size)
{
    // Generic lambda instantiates only the branch for the active XSI (int) or GNU (char*) API.
    const char* text = [buffer](auto result) -> const char* {
        if constexpr(std::is_same_v<decltype(result), int>)
            return result == 0 ? buffer : nullptr;
        else
            return result;
    }(::strerror_r(error, buffer, size));
    if(text != nullptr) return text;
    (void) std::snprintf(buffer, size, "errno %d", error);
    return buffer;
}

bool
pread_all(int fd, uint64_t offset, void* output, size_t size)
{
    if(size == 0) return true;
    if(output == nullptr || offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
       size > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - offset)
    {
        errno = EINVAL;
        return false;
    }

    auto*  bytes = static_cast<uint8_t*>(output);
    size_t done  = 0;
    while(done < size)
    {
        ssize_t result;
        do
        {
            result = ::pread(fd, bytes + done, size - done, static_cast<off_t>(offset + done));
        } while(result < 0 && errno == EINTR);
        if(result <= 0)
        {
            if(result == 0) errno = EFAULT;
            return false;
        }
        done += static_cast<size_t>(result);
    }
    return true;
}

int
memory_open_error(pid_t pid, const char* path, int error)
{
    char text[256];
    if(error == EPERM || error == EACCES)
        return fail(
            RCOT_PERMISSION_DENIED,
            "cannot open %s for pid %d: %s: no code-object data; use collector launch mode, grant "
            "CAP_SYS_PTRACE, or call prctl(PR_SET_PTRACER) in the target",
            path,
            pid,
            errno_text(error, text, sizeof(text)));
    return fail(RCOT_ERROR, "cannot open %s: %s", path, errno_text(error, text, sizeof(text)));
}

target_memory::target_memory(pid_t pid)
: m_pid{pid}
{}

int
target_memory::open()
{
    char path[64] = {};
    if(std::snprintf(path, sizeof(path), "/proc/%d/mem", m_pid) < 0)
        return fail(RCOT_ERROR, "failed to format memory path for pid %d", m_pid);

    const int fd = ::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if(fd < 0) return memory_open_error(m_pid, path, errno);
    m_mem.reset(fd);
    return RCOT_OK;
}

bool
target_memory::read(uint64_t address, void* output, size_t size) const
{
    if(size == 0) return true;
    if(output == nullptr || address > std::numeric_limits<uint64_t>::max() - size ||
       size > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
       address > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - size ||
       size > static_cast<size_t>(std::numeric_limits<ssize_t>::max()))
    {
        errno = EINVAL;
        return false;
    }

    auto*  bytes = static_cast<uint8_t*>(output);
    size_t done  = 0;
    while(done < size)
    {
        iovec   local  = {bytes + done, size - done};
        iovec   remote = {remote_address(address + done), size - done};
        ssize_t result;
        do
        {
            result = ::process_vm_readv(m_pid, &local, 1, &remote, 1, 0);
        } while(result < 0 && errno == EINTR);
        if(result > 0)
        {
            done += static_cast<size_t>(result);
            continue;
        }
        if(result < 0 && (errno == ENOSYS || errno == EPERM))
            return pread_all(m_mem.get(), address + done, bytes + done, size - done);
        if(result == 0) errno = EFAULT;
        return false;
    }
    return true;
}

bool
target_memory::readv(const memory_region* regions, size_t count) const
{
    if(count == 0) return true;
    if(regions == nullptr)
    {
        errno = EINVAL;
        return false;
    }

    thread_local auto local  = std::vector<iovec>{};
    thread_local auto remote = std::vector<iovec>{};
    local.resize(count);
    remote.resize(count);
    size_t total = 0;
    for(size_t i = 0; i < count; ++i)
    {
        const auto& region = regions[i];
        if(region.output == nullptr ||
           region.address > std::numeric_limits<uint64_t>::max() - region.size ||
           region.size > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
           region.address >
               static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - region.size ||
           region.size > static_cast<size_t>(std::numeric_limits<ssize_t>::max()) - total)
        {
            errno = EINVAL;
            return false;
        }
        local[i]  = {region.output, region.size};
        remote[i] = {remote_address(region.address), region.size};
        total += region.size;
    }

    const long   configured_max = ::sysconf(_SC_IOV_MAX);
    const size_t max_batch =
        configured_max > 0 ? static_cast<size_t>(configured_max) : size_t{1024};
    for(size_t base = 0; base < count; base += max_batch)
    {
        const size_t batch = std::min(max_batch, count - base);
        size_t       bytes = 0;
        for(size_t i = 0; i < batch; ++i)
            bytes += regions[base + i].size;
        ssize_t result;
        do
        {
            result = ::process_vm_readv(
                m_pid, local.data() + base, batch, remote.data() + base, batch, 0);
        } while(result < 0 && errno == EINTR);
        if(result != static_cast<ssize_t>(bytes))
        {
            if(result >= 0) errno = EFAULT;
            return false;
        }
    }
    return true;
}

pid_t
target_memory::pid() const
{
    return m_pid;
}
}  // namespace rocprofiler::codeobj
