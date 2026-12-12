// SPDX-License-Identifier: MIT
#pragma once

#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <string_view>
#include <system_error>

namespace rocprofiler::tool::att_markers
{
// Trace rates can reach GB/s. Use direct I/O to keep bulk data out of the application's
// page cache, with a buffered fallback for filesystems that do not support O_DIRECT.
class StreamWriter
{
public:
    explicit StreamWriter(const std::string& path)
    : path_(path)
    {
        fd_ = ::open(path.c_str(), O_CREAT | O_EXCL | O_CLOEXEC | O_WRONLY, 0600);
        if(fd_ < 0) fail();
    }
    ~StreamWriter()
    {
        if(fd_ >= 0) ::close(fd_);
        std::free(buffer_);
    }
    StreamWriter(const StreamWriter&) = delete;
    StreamWriter& operator=(const StreamWriter&) = delete;

    void append(std::string_view bytes)
    {
        while(!bytes.empty())
        {
            size_t count = bytes.size();
            if(try_direct_ && count >= page_size_)
            {
                // Complete a partial file page with a regular write. At a page boundary
                // the entire run of whole pages is eligible for direct I/O.
                const size_t offset_in_page = offset_ % page_size_;
                count = offset_in_page ? page_size_ - offset_in_page : count - count % page_size_;
            }
            set_direct(try_direct_ && count >= page_size_);

            const char* data = bytes.data();
            if(direct_ && (stage_inputs_ || reinterpret_cast<uintptr_t>(data) % page_size_ != 0))
            {
                if(!buffer_)
                {
                    buffer_ = static_cast<char*>(std::aligned_alloc(page_size_, capacity));
                    if(!buffer_) throw std::bad_alloc();
                }
                count = std::min(count, capacity);
                std::memcpy(buffer_, data, count);
                data = buffer_;
            }

            const auto n = ::write(fd_, data, count);
            if(n < 0)
            {
                if(errno == EINTR) continue;
                // Some page-aligned KFD mappings cannot be pinned for direct I/O.
                if(direct_ && data != buffer_ && errno == EFAULT)
                    stage_inputs_ = true;
                else if(direct_ && (errno == EINVAL || errno == EOPNOTSUPP))
                    try_direct_ = false;
                else
                    fail();
                continue;  // Retry at the same file offset.
            }
            if(n == 0) throw std::system_error(EIO, std::generic_category(), path_);
            offset_ += n;
            bytes.remove_prefix(n);
        }
    }

    void close()
    {
        if(fd_ < 0) return;
        const int fd = fd_;
        fd_          = -1;
        if(::close(fd) < 0) fail();
    }

private:
    [[noreturn]] void fail() const
    {
        throw std::system_error(errno, std::generic_category(), path_);
    }

    // This stream exclusively owns the open file description. Switching its mode keeps
    // one sequential file offset for both regular and direct writes.
    void set_direct(bool enable)
    {
        if(enable == direct_) return;
        if(::fcntl(fd_, F_SETFL, enable ? O_DIRECT : 0) < 0)
        {
            if(enable && (errno == EINVAL || errno == EOPNOTSUPP))
            {
                try_direct_ = false;
                return;
            }
            fail();
        }
        direct_ = enable;
    }

    static constexpr size_t capacity      = 1 << 20;
    const size_t            page_size_    = ::getpagesize();
    bool                    try_direct_   = true;
    bool                    direct_       = false;
    bool                    stage_inputs_ = false;
    std::string             path_;
    int                     fd_     = -1;
    char*                   buffer_ = nullptr;
    uint64_t                offset_ = 0;
};
}  // namespace rocprofiler::tool::att_markers
