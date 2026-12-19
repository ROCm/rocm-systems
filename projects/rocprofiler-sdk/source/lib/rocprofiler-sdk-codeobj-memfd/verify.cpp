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
#include <sys/mman.h>
#include <sys/stat.h>

#include <cstring>

namespace rocprofiler::codeobj::memfd
{
int
verify_blob(int fd, uint64_t elf_size, uint64_t expected_hash)
{
    if(elf_size > RCMF_MAX_ELF_SIZE) return 0;
    struct stat statbuf = {};
    if(::fstat(fd, &statbuf) != 0 || statbuf.st_size < 0 ||
       static_cast<uint64_t>(statbuf.st_size) != elf_size)
        return 0;
    constexpr int required = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
    const int     seals    = ::fcntl(fd, F_GET_SEALS);
    if(seals < 0 || (seals & required) != required) return 0;
    if(elf_size == 0) return xxh64(nullptr, 0) == expected_hash ? 1 : 0;

    void* mapping = ::mmap(nullptr, elf_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if(mapping == MAP_FAILED) return 0;
    const uint64_t actual = xxh64(mapping, static_cast<size_t>(elf_size));
    const int      result = ::munmap(mapping, elf_size);
    return result == 0 && actual == expected_hash ? 1 : 0;
}
int
verify_empty_blob(int fd)
{
    return verify_blob(fd, 0, xxh64(nullptr, 0));
}
int
compare_blobs(int first, int second, uint64_t elf_size)
{
    struct stat first_stat  = {};
    struct stat second_stat = {};
    if(elf_size > RCMF_MAX_ELF_SIZE || ::fstat(first, &first_stat) != 0 ||
       ::fstat(second, &second_stat) != 0 || first_stat.st_size < 0 || second_stat.st_size < 0 ||
       static_cast<uint64_t>(first_stat.st_size) != elf_size ||
       static_cast<uint64_t>(second_stat.st_size) != elf_size)
        return 0;
    if(elf_size == 0) return 1;
    void* first_mapping  = ::mmap(nullptr, elf_size, PROT_READ, MAP_PRIVATE, first, 0);
    void* second_mapping = ::mmap(nullptr, elf_size, PROT_READ, MAP_PRIVATE, second, 0);
    if(first_mapping == MAP_FAILED || second_mapping == MAP_FAILED)
    {
        if(first_mapping != MAP_FAILED) (void) ::munmap(first_mapping, elf_size);
        if(second_mapping != MAP_FAILED) (void) ::munmap(second_mapping, elf_size);
        return 0;
    }
    const int different     = std::memcmp(first_mapping, second_mapping, elf_size);
    const int first_result  = ::munmap(first_mapping, elf_size);
    const int second_result = ::munmap(second_mapping, elf_size);
    return first_result == 0 && second_result == 0 && different == 0 ? 1 : 0;
}
}  // namespace rocprofiler::codeobj::memfd
