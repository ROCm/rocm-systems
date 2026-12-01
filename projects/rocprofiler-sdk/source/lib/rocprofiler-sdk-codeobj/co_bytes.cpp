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

#include <elf.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <charconv>
#include <cstring>
#include <limits>
#include <new>
#include <string>

namespace rocprofiler::codeobj
{
namespace
{
struct file_range
{
    std::string path;
    uint64_t    offset     = 0;
    uint64_t    size       = 0;
    bool        whole_file = false;
};

int
hex_digit(char c)
{
    if(c >= '0' && c <= '9') return c - '0';
    if(c >= 'a' && c <= 'f') return c - 'a' + 10;
    if(c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool
decode_path(const std::string& encoded, std::string& decoded)
{
    decoded.clear();
    decoded.reserve(encoded.size());
    for(size_t i = 0; i < encoded.size(); ++i)
    {
        if(encoded[i] != '%')
        {
            if(encoded[i] == '\0') return false;
            decoded.push_back(encoded[i]);
            continue;
        }
        if(i + 2 >= encoded.size()) return false;
        const int high = hex_digit(encoded[i + 1]);
        const int low  = hex_digit(encoded[i + 2]);
        if(high < 0 || low < 0) return false;
        const char value = static_cast<char>((high << 4) | low);
        if(value == '\0') return false;
        decoded.push_back(value);
        i += 2;
    }
    return !decoded.empty() && decoded.front() == '/';
}

bool
parse_u64(const std::string& text, uint64_t& value)
{
    if(text.empty()) return false;
    const char* begin = text.data();
    const char* end   = begin + text.size();
    int         base  = 10;
    if(text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X'))
    {
        begin += 2;
        base = 16;
    }
    else if(text.size() > 1 && text[0] == '0')
    {
        base = 8;
    }
    const auto result = std::from_chars(begin, end, value, base);
    return result.ec == std::errc{} && result.ptr == end;
}

bool
parse_file_uri(const std::string& uri, file_range& range)
{
    if(uri.compare(0, 7, "file://") != 0) return false;
    const size_t delimiter = uri.find_first_of("#?", 7);
    const size_t path_end  = delimiter == std::string::npos ? uri.size() : delimiter;
    if(!decode_path(uri.substr(7, path_end - 7), range.path)) return false;
    if(delimiter == std::string::npos)
    {
        range.whole_file = true;
        return true;
    }

    const std::string query     = uri.substr(delimiter + 1);
    const size_t      separator = query.find("&size=");
    if(query.compare(0, 7, "offset=") != 0 || separator == std::string::npos) return false;
    return parse_u64(query.substr(7, separator - 7), range.offset) &&
           parse_u64(query.substr(separator + 6), range.size);
}

bool
mtime_ns(const struct stat& statbuf, uint64_t& output)
{
    if(statbuf.st_mtim.tv_sec < 0 || statbuf.st_mtim.tv_nsec < 0 ||
       statbuf.st_mtim.tv_nsec >= 1000000000)
        return false;
    const auto sec  = static_cast<uint64_t>(statbuf.st_mtim.tv_sec);
    const auto nsec = static_cast<uint64_t>(statbuf.st_mtim.tv_nsec);
    if(sec > (std::numeric_limits<uint64_t>::max() - nsec) / 1000000000ull) return false;
    output = sec * 1000000000ull + nsec;
    return true;
}

bool
identity_matches(const struct stat& statbuf, const owned_record& record)
{
    uint64_t mtime = 0;
    return static_cast<uint64_t>(statbuf.st_dev) == record.fields.file_dev &&
           static_cast<uint64_t>(statbuf.st_ino) == record.fields.file_inode &&
           mtime_ns(statbuf, mtime) && mtime == record.fields.file_mtime_ns;
}

bool
valid_amd_elf(const std::vector<uint8_t>& bytes, uint16_t flags)
{
    if((flags & RCOT_FLAG_RAW_ISA) != 0) return true;
    if(bytes.size() < sizeof(Elf64_Ehdr) || std::memcmp(bytes.data(), ELFMAG, SELFMAG) != 0 ||
       bytes[EI_CLASS] != ELFCLASS64 || bytes[EI_DATA] != ELFDATA2LSB)
        return false;
    uint16_t machine = 0;
    std::memcpy(&machine, bytes.data() + offsetof(Elf64_Ehdr, e_machine), sizeof(machine));
    return machine == EM_AMDGPU;
}

void
no_bytes(owned_record& record, std::vector<uint8_t>& bytes)
{
    bytes.clear();
    record.fields.elf = nullptr;
    record.fields.marks |= RCOT_MARK_NO_BYTES;
}

void
fetch_bytes_impl(const target_memory& memory, owned_record& record, std::vector<uint8_t>& bytes)
{
    record.fields.marks &= ~RCOT_MARK_NO_BYTES;
    record.fields.elf = nullptr;
    bytes.clear();

    if(record.fields.hash != 0)
    {
        if(record.fields.elf_size == 0 || record.fields.elf_size > max_elf_size ||
           record.fields.elf_size > std::numeric_limits<size_t>::max())
        {
            no_bytes(record, bytes);
            return;
        }
        bytes.resize(static_cast<size_t>(record.fields.elf_size));
        if(!memory.read(record.fields.elf_addr, bytes.data(), bytes.size()) ||
           xxh64(bytes.data(), bytes.size()) != record.fields.hash ||
           !valid_amd_elf(bytes, record.fields.flags))
        {
            no_bytes(record, bytes);
            return;
        }
        record.fields.elf = bytes.data();
        return;
    }

    file_range range;
    if(record.uri.size() > max_uri_size || !parse_file_uri(record.uri, range))
    {
        no_bytes(record, bytes);
        return;
    }

    const std::string path = "/proc/" + std::to_string(memory.pid()) + "/root" + range.path;
    auto              fd = file_descriptor{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    if(!fd.is_open())
    {
        no_bytes(record, bytes);
        return;
    }

    struct stat statbuf = {};
    if(::fstat(fd.get(), &statbuf) != 0 || !S_ISREG(statbuf.st_mode) || statbuf.st_size < 0)
    {
        no_bytes(record, bytes);
        return;
    }
    if(range.whole_file)
    {
        range.offset = 0;
        range.size   = static_cast<uint64_t>(statbuf.st_size);
    }
    if(range.size == 0 || range.size > max_elf_size ||
       range.size > std::numeric_limits<size_t>::max() || record.fields.elf_size != range.size ||
       !identity_matches(statbuf, record) ||
       range.offset > static_cast<uint64_t>(statbuf.st_size) ||
       range.size > static_cast<uint64_t>(statbuf.st_size) - range.offset)
    {
        no_bytes(record, bytes);
        return;
    }

    bytes.resize(static_cast<size_t>(range.size));
    if(!pread_all(fd.get(), range.offset, bytes.data(), bytes.size()) ||
       ::fstat(fd.get(), &statbuf) != 0 || !identity_matches(statbuf, record) ||
       !valid_amd_elf(bytes, record.fields.flags))
    {
        no_bytes(record, bytes);
        return;
    }
    record.fields.elf = bytes.data();
}
}  // namespace

void
fetch_bytes(const target_memory& memory, owned_record& record, std::vector<uint8_t>& bytes)
{
    try
    {
        fetch_bytes_impl(memory, record, bytes);
    } catch(const std::bad_alloc&)
    {
        no_bytes(record, bytes);
    }
}
}  // namespace rocprofiler::codeobj
