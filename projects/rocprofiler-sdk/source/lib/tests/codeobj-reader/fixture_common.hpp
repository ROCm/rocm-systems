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

#ifndef ROCPROFILER_SDK_CODEOBJ_FIXTURE_COMMON_HPP_
#define ROCPROFILER_SDK_CODEOBJ_FIXTURE_COMMON_HPP_

#include "registry.h"

#include <elf.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace rcot_test
{
inline constexpr uint64_t file_offset = 16;
inline constexpr uint64_t elf_size    = sizeof(Elf64_Ehdr);

inline bool
write_all(int fd, const void* data, size_t size)
{
    const auto* bytes = static_cast<const uint8_t*>(data);
    size_t      done  = 0;
    while(done < size)
    {
        const ssize_t result = ::write(fd, bytes + done, size - done);
        if(result < 0 && errno == EINTR) continue;
        if(result <= 0) return false;
        done += static_cast<size_t>(result);
    }
    return true;
}

inline int
wait_child(pid_t pid, int& status)
{
    int result = 0;
    do
    {
        result = ::waitpid(pid, &status, 0);
    } while(result < 0 && errno == EINTR);
    return result;
}

inline std::vector<uint8_t>
make_elf(uint8_t variant)
{
    auto bytes = std::vector<uint8_t>(elf_size, 0);
    std::memcpy(bytes.data(), ELFMAG, SELFMAG);
    bytes[EI_CLASS]        = ELFCLASS64;
    bytes[EI_DATA]         = ELFDATA2LSB;
    bytes[EI_VERSION]      = EV_CURRENT;
    const uint16_t type    = ET_REL;
    const uint16_t machine = EM_AMDGPU;
    const uint32_t version = EV_CURRENT;
    std::memcpy(bytes.data() + offsetof(Elf64_Ehdr, e_type), &type, sizeof(type));
    std::memcpy(bytes.data() + offsetof(Elf64_Ehdr, e_machine), &machine, sizeof(machine));
    std::memcpy(bytes.data() + offsetof(Elf64_Ehdr, e_version), &version, sizeof(version));
    for(size_t i = 32; i < bytes.size(); ++i)
        bytes[i] = static_cast<uint8_t>(variant + i);
    return bytes;
}

inline std::string
percent_encode(const std::string& path)
{
    constexpr char hex[] = "0123456789ABCDEF";
    std::string    output;
    for(const unsigned char c : path)
    {
        if((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '/' ||
           c == '.' || c == '_' || c == '-')
            output.push_back(static_cast<char>(c));
        else
        {
            output.push_back('%');
            output.push_back(hex[c >> 4]);
            output.push_back(hex[c & 0xf]);
        }
    }
    return output;
}

inline std::string
memory_uri(uint64_t id)
{
    return id == 1 ? "memory://one" : "memory://churn-" + std::to_string(id);
}

inline amd_code_object_registry_entry_v1
make_entry(uint64_t id, uint64_t elf_addr, uint64_t hash, uint64_t uri)
{
    amd_code_object_registry_entry_v1 entry = {};
    entry.load_id                           = id;
    entry.executable                        = 0x5000 + id;
    entry.load_base                         = 0x10000000 + id * 0x10000;
    entry.load_size                         = 0x4000 + id;
    entry.load_delta                        = static_cast<int64_t>(id) - 2048;
    entry.elf_addr                          = elf_addr;
    entry.elf_size                          = elf_size;
    entry.hash                              = hash;
    entry.gpu_id                            = 1234;
    entry.context                           = 7;
    entry.flags                             = 0;
    entry.uri                               = uri;
    return entry;
}
}  // namespace rcot_test

#endif
