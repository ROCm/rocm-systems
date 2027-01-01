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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "internal.hpp"

#include <elf.h>
#include <fcntl.h>
#include <inttypes.h>
#include <link.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace rocprofiler::codeobj
{
namespace
{
constexpr char registry_symbol[] = "_amdgpu_code_object_registry";
constexpr char rdebug_symbol[]   = "_amdgpu_r_debug";

enum class symbol_kind
{
    registry,
    rdebug
};

struct map_record
{
    uint64_t    start      = 0;
    uint64_t    end        = 0;
    uint64_t    offset     = 0;
    bool        writable   = false;
    bool        executable = false;
    std::string path;
};

struct mapped_file
{
    file_descriptor                fd;
    struct stat                    statbuf = {};
    Elf64_Ehdr                     header  = {};
    std::vector<Elf64_Phdr>        phdrs;
    std::vector<map_record>        mappings;
    const std::vector<map_record>* vmas = nullptr;
};

bool
range_in_file(const struct stat& statbuf, uint64_t offset, uint64_t size)
{
    if(statbuf.st_size < 0) return false;
    const auto file_size = static_cast<uint64_t>(statbuf.st_size);
    return offset <= file_size && size <= file_size - offset;
}

template <typename T>
bool
read_region(int                fd,
            const struct stat& statbuf,
            uint64_t           offset,
            uint64_t           count,
            std::vector<T>&    output)
{
    if(count > std::numeric_limits<size_t>::max() / sizeof(T) ||
       !range_in_file(statbuf, offset, count * sizeof(T)))
        return false;
    output.resize(static_cast<size_t>(count));
    return count == 0 || pread_all(fd, offset, output.data(), output.size() * sizeof(T));
}

file_descriptor
open_map_file(pid_t pid, const map_record& map)
{
    if(map.path.compare(0, 5, "/dev/") == 0) return file_descriptor{};
    char path[4096] = {};
    int  length     = std::snprintf(
        path, sizeof(path), "/proc/%d/map_files/%" PRIx64 "-%" PRIx64, pid, map.start, map.end);
    if(length > 0 && static_cast<size_t>(length) < sizeof(path))
    {
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if(fd >= 0) return file_descriptor{fd};
    }

    constexpr const char* deleted = " (deleted)";
    if(map.path.size() >= 10 && map.path.compare(map.path.size() - 10, 10, deleted) == 0)
        return file_descriptor{};
    length = std::snprintf(path, sizeof(path), "/proc/%d/root%s", pid, map.path.c_str());
    if(length <= 0 || static_cast<size_t>(length) >= sizeof(path)) return file_descriptor{};
    return file_descriptor{::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
}

bool
read_program_headers(mapped_file& file)
{
    const auto& header = file.header;
    return header.e_phnum != 0 && header.e_phnum <= 4096 &&
           header.e_phentsize == sizeof(Elf64_Phdr) &&
           read_region(file.fd.get(), file.statbuf, header.e_phoff, header.e_phnum, file.phdrs);
}

bool
contains(const map_record& map, uint64_t address)
{
    return address >= map.start && address < map.end;
}

void
record_address(symbol_kind            kind,
               uint64_t               address,
               std::vector<uint64_t>& registries,
               std::vector<uint64_t>& rdebugs)
{
    (kind == symbol_kind::registry ? registries : rdebugs).push_back(address);
}

void
record_absolute(const Elf64_Sym&       symbol,
                symbol_kind            kind,
                const mapped_file&     file,
                std::vector<uint64_t>& registries,
                std::vector<uint64_t>& rdebugs)
{
    for(const auto& vma : *file.vmas)
        if(contains(vma, symbol.st_value))
            record_address(kind, symbol.st_value, registries, rdebugs);
}

bool
candidate_bias(const mapped_file& file,
               const map_record&  map,
               const Elf64_Phdr&  phdr,
               uint64_t&          bias)
{
    if(phdr.p_type != PT_LOAD || phdr.p_filesz == 0 ||
       (map.executable && (phdr.p_flags & PF_X) == 0) ||
       (!map.executable && (phdr.p_flags & PF_X) != 0) ||
       (map.writable && (phdr.p_flags & PF_W) == 0))
        return false;
    const uint64_t aligned_offset = phdr.p_offset & ~uint64_t{0xfff};
    const uint64_t aligned_vaddr  = phdr.p_vaddr & ~uint64_t{0xfff};
    if(map.offset < aligned_offset) return false;
    const uint64_t delta = map.offset - aligned_offset;
    if(phdr.p_filesz > std::numeric_limits<uint64_t>::max() - (phdr.p_offset - aligned_offset))
        return false;
    const uint64_t file_span = phdr.p_filesz + (phdr.p_offset - aligned_offset);
    if(delta >= file_span || aligned_vaddr > std::numeric_limits<uint64_t>::max() - delta)
        return false;
    const uint64_t mapped_vaddr = aligned_vaddr + delta;
    if(file.header.e_type == ET_DYN)
    {
        if(map.start < mapped_vaddr) return false;
        bias = map.start - mapped_vaddr;
        return true;
    }
    if(map.start != mapped_vaddr) return false;
    bias = 0;
    return true;
}

bool
valid_bias(const mapped_file& file, const Elf64_Sym& symbol, uint64_t bias)
{
    bool symbol_found = false;
    for(const auto& phdr : file.phdrs)
    {
        if(phdr.p_type != PT_LOAD || phdr.p_memsz == 0) continue;
        if(phdr.p_filesz != 0)
        {
            bool mapped = false;
            for(const auto& map : file.mappings)
            {
                uint64_t candidate = 0;
                if(candidate_bias(file, map, phdr, candidate) && candidate == bias)
                {
                    mapped = true;
                    break;
                }
            }
            if(!mapped) return false;
        }

        if(symbol.st_value < phdr.p_vaddr || symbol.st_value - phdr.p_vaddr >= phdr.p_memsz ||
           symbol.st_value > std::numeric_limits<uint64_t>::max() - bias)
            continue;
        const uint64_t address = bias + symbol.st_value;
        for(const auto& vma : *file.vmas)
            if(contains(vma, address) && ((phdr.p_flags & PF_W) == 0 || vma.writable))
                symbol_found = true;
    }
    return symbol_found;
}

void
record_mapped(const Elf64_Sym&       symbol,
              symbol_kind            kind,
              const mapped_file&     file,
              std::vector<uint64_t>& registries,
              std::vector<uint64_t>& rdebugs)
{
    auto biases = std::vector<uint64_t>{};
    for(const auto& map : file.mappings)
        for(const auto& phdr : file.phdrs)
        {
            uint64_t bias = 0;
            if(candidate_bias(file, map, phdr, bias) &&
               std::find(biases.begin(), biases.end(), bias) == biases.end())
                biases.push_back(bias);
        }
    for(const uint64_t bias : biases)
        if(valid_bias(file, symbol, bias))
            record_address(kind, bias + symbol.st_value, registries, rdebugs);
}

void
record_symbol(const Elf64_Sym&       symbol,
              symbol_kind            kind,
              const mapped_file&     file,
              std::vector<uint64_t>& registries,
              std::vector<uint64_t>& rdebugs)
{
    const auto binding = ELF64_ST_BIND(symbol.st_info);
    const auto type    = ELF64_ST_TYPE(symbol.st_info);
    if(symbol.st_shndx == SHN_UNDEF ||
       (binding != STB_GLOBAL && binding != STB_WEAK && binding != STB_GNU_UNIQUE) ||
       (type != STT_OBJECT && type != STT_NOTYPE) ||
       ELF64_ST_VISIBILITY(symbol.st_other) == STV_HIDDEN ||
       ELF64_ST_VISIBILITY(symbol.st_other) == STV_INTERNAL ||
       (symbol.st_shndx >= SHN_LORESERVE && symbol.st_shndx != SHN_ABS))
        return;
    if(symbol.st_shndx == SHN_ABS)
        record_absolute(symbol, kind, file, registries, rdebugs);
    else
        record_mapped(symbol, kind, file, registries, rdebugs);
}

void
scan_symbols(mapped_file& file, std::vector<uint64_t>& registries, std::vector<uint64_t>& rdebugs)
{
    const auto& header = file.header;
    if(header.e_shnum == 0 || header.e_shnum > 4096 || header.e_shentsize != sizeof(Elf64_Shdr))
        return;
    auto table = std::vector<Elf64_Shdr>{};
    if(!read_region(file.fd.get(), file.statbuf, header.e_shoff, header.e_shnum, table)) return;

    for(const auto& dynsym : table)
    {
        if(dynsym.sh_type != SHT_DYNSYM || dynsym.sh_entsize < sizeof(Elf64_Sym) ||
           dynsym.sh_entsize > dynsym.sh_size || dynsym.sh_link >= header.e_shnum ||
           dynsym.sh_size > 64 * 1024 * 1024)
            continue;

        const auto& strings = table[dynsym.sh_link];
        if(strings.sh_type != SHT_STRTAB || strings.sh_size > 64 * 1024 * 1024) continue;

        auto symbol_bytes = std::vector<uint8_t>{};
        auto string_bytes = std::vector<uint8_t>{};
        if(!read_region(
               file.fd.get(), file.statbuf, dynsym.sh_offset, dynsym.sh_size, symbol_bytes) ||
           !read_region(
               file.fd.get(), file.statbuf, strings.sh_offset, strings.sh_size, string_bytes))
            continue;

        const uint64_t count = dynsym.sh_size / dynsym.sh_entsize;
        for(uint64_t index = 0; index < count; ++index)
        {
            Elf64_Sym symbol = {};
            std::memcpy(&symbol, symbol_bytes.data() + index * dynsym.sh_entsize, sizeof(symbol));
            if(symbol.st_name >= string_bytes.size()) continue;
            const auto*  name      = string_bytes.data() + symbol.st_name;
            const size_t remaining = string_bytes.size() - symbol.st_name;
            if(remaining >= sizeof(registry_symbol) &&
               std::memcmp(name, registry_symbol, sizeof(registry_symbol)) == 0)
                record_symbol(symbol, symbol_kind::registry, file, registries, rdebugs);
            else if(remaining >= sizeof(rdebug_symbol) &&
                    std::memcmp(name, rdebug_symbol, sizeof(rdebug_symbol)) == 0)
                record_symbol(symbol, symbol_kind::rdebug, file, registries, rdebugs);
        }
    }
}

void
scan_file(pid_t                          pid,
          const map_record&              map,
          const std::vector<map_record>& maps,
          std::vector<uint64_t>&         registries,
          std::vector<uint64_t>&         rdebugs)
{
    mapped_file file;
    file.vmas = &maps;
    file.fd   = open_map_file(pid, map);
    if(!file.fd.is_open() || ::fstat(file.fd.get(), &file.statbuf) != 0 ||
       !S_ISREG(file.statbuf.st_mode))
        return;
    if(!pread_all(file.fd.get(), 0, &file.header, sizeof(file.header)) ||
       std::memcmp(file.header.e_ident, ELFMAG, SELFMAG) != 0 ||
       file.header.e_ident[EI_CLASS] != ELFCLASS64 || file.header.e_ident[EI_DATA] != ELFDATA2LSB ||
       (file.header.e_type != ET_DYN && file.header.e_type != ET_EXEC) ||
       file.header.e_machine != EM_X86_64 || !read_program_headers(file))
        return;
    for(const auto& candidate : maps)
        if(candidate.path == map.path) file.mappings.push_back(candidate);
    scan_symbols(file, registries, rdebugs);
}

void
deduplicate(std::vector<uint64_t>& values)
{
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}
}  // namespace

int
discover_registries(const target_memory& memory, std::vector<uint64_t>& addresses)
{
    char path[64] = {};
    if(std::snprintf(path, sizeof(path), "/proc/%d/maps", memory.pid()) < 0)
        return fail(RCOT_ERROR, "failed to format maps path for pid %d", memory.pid());
    file_descriptor maps_fd{::open(path, O_RDONLY | O_CLOEXEC)};
    if(!maps_fd.is_open()) return memory_open_error(memory.pid(), path, errno);
    std::string contents;
    char        buffer[4096];
    ssize_t     amount = 0;
    while(true)
    {
        amount = ::read(maps_fd.get(), buffer, sizeof(buffer));
        if(amount > 0)
            contents.append(buffer, static_cast<size_t>(amount));
        else if(amount < 0 && errno == EINTR)
            continue;
        else
            break;
    }
    if(amount < 0) return fail(RCOT_ERROR, "failed while reading %s", path);
    std::istringstream maps{contents};

    auto        maps_list = std::vector<map_record>{};
    std::string line;
    while(std::getline(maps, line))
    {
        map_record map            = {};
        char       permissions[5] = {};
        int        consumed       = 0;
        if(std::sscanf(line.c_str(),
                       "%" SCNx64 "-%" SCNx64 " %4s %" SCNx64 " %*s %*s %n",
                       &map.start,
                       &map.end,
                       permissions,
                       &map.offset,
                       &consumed) < 4 ||
           consumed <= 0 || map.end <= map.start || permissions[0] != 'r' || permissions[3] != 'p')
            continue;
        map.writable     = permissions[1] == 'w';
        map.executable   = permissions[2] == 'x';
        map.path         = line.substr(static_cast<size_t>(consumed));
        const auto first = map.path.find_first_not_of(' ');
        if(first == std::string::npos)
            map.path.clear();
        else
        {
            map.path.erase(0, first);
            if(map.path.front() == '[')
                map.path.clear();
            else if(map.path.front() != '/')
                continue;
        }
        maps_list.push_back(std::move(map));
    }
    auto                            registries = std::vector<uint64_t>{};
    auto                            rdebugs    = std::vector<uint64_t>{};
    std::unordered_set<std::string> scanned;
    for(const auto& map : maps_list)
        if(!map.path.empty() && scanned.insert(map.path).second)
            scan_file(memory.pid(), map, maps_list, registries, rdebugs);

    deduplicate(rdebugs);
    for(const uint64_t address : rdebugs)
    {
        struct r_debug debug = {};
        if(memory.read(address, &debug, sizeof(debug)) && debug.r_ldbase != 0)
            registries.push_back(debug.r_ldbase);
    }
    deduplicate(registries);
    addresses = std::move(registries);
    if(addresses.empty())
        return fail(RCOT_NOT_FOUND,
                    "pid %d has no exported _amdgpu_code_object_registry and no usable "
                    "_amdgpu_r_debug.r_ldbase: no code-object data (ROCr registry support is "
                    "required; there is no fallback)",
                    memory.pid());
    return RCOT_OK;
}
}  // namespace rocprofiler::codeobj
