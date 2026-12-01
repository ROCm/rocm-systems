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

#ifndef ROCPROFILER_SDK_CODEOBJ_FIXTURE_HPP_
#define ROCPROFILER_SDK_CODEOBJ_FIXTURE_HPP_

#include "fixture_common.hpp"
#include "internal.hpp"

#include <rocprofiler-sdk-codeobj/rcot.h>

#include <fcntl.h>
#include <inttypes.h>
#include <link.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(RCOT_FIXTURE_R_DEBUG_ONLY) || defined(RCOT_FIXTURE_NO_REGISTRY)
#    define RCOT_FIXTURE_REGISTRY_VISIBILITY __attribute__((visibility("hidden")))
#else
#    define RCOT_FIXTURE_REGISTRY_VISIBILITY __attribute__((visibility("default")))
#endif
#if defined(RCOT_FIXTURE_LARGE_BSS)
#    define RCOT_FIXTURE_REGISTRY_SECTION __attribute__((section(".bss.rcot_registry")))
#else
#    define RCOT_FIXTURE_REGISTRY_SECTION
#endif

extern "C" {
#if defined(RCOT_FIXTURE_PAGE_REGISTRY)
struct rcot_registry_page
{
    uint8_t                            prefix[4088];
    struct amd_code_object_registry_v1 registry;
};
extern rcot_registry_page _rcot_page;
#    define _amdgpu_code_object_registry _rcot_page.registry
#else
extern RCOT_FIXTURE_REGISTRY_VISIBILITY
    RCOT_FIXTURE_REGISTRY_SECTION struct amd_code_object_registry_v1 _amdgpu_code_object_registry;
#endif
extern __attribute__((visibility("default"))) struct r_debug _amdgpu_r_debug;
#if defined(RCOT_FIXTURE_INACTIVE_R_DEBUG)
extern __attribute__((
    visibility("hidden"))) struct amd_code_object_registry_v1 _rcot_fallback_registry;
#endif
}

namespace rcot_test
{
struct uri_deleter
{
    bool owns = true;
    void operator()(char* pointer) const
    {
        if(owns) std::free(pointer);
    }
};
using uri_ptr = std::unique_ptr<char, uri_deleter>;
}  // namespace rcot_test

namespace
{
using rcot_test::elf_size;
using rcot_test::file_offset;
using rcot_test::uri_ptr;
using rocprofiler::codeobj::xxh64;

struct extended_entry
{
    amd_code_object_registry_entry_v1 base;
    uint64_t                          future[2];
};

uint64_t
as_address(const void* pointer)
{
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pointer));
}

uri_ptr
duplicate(const std::string& value)
{
    auto* copy = ::strdup(value.c_str());
    if(copy == nullptr) throw std::bad_alloc{};
    return uri_ptr{copy};
}

}  // namespace

namespace rcot_test
{
class fixture
{
public:
    fixture() = default;
    ~fixture()
    {
        stop_writers();
        std::free(entries_);
        if(uri_page_ != nullptr) (void) ::munmap(uri_page_, 8192);
        if(memory_data_ != nullptr) (void) ::munmap(memory_data_, 4096);
        if(extra_data_ != nullptr) (void) ::munmap(extra_data_, extra_size_);
    }

    fixture(const fixture&) = delete;
    fixture& operator=(const fixture&) = delete;

    void initialize(const std::string& file_path)
    {
        file_path_ = file_path;
        map_memory(1);
        write_file(rcot_test::make_elf(1), false);

        stride_  = sizeof(amd_code_object_registry_entry_v1);
        slots_   = 2;
        entries_ = std::calloc(slots_, stride_);
        if(entries_ == nullptr) throw std::bad_alloc{};
        uris_.resize(slots_);

        auto entry = memory_entry(1, 0);
        put_entry(0, entry);

        const std::string uri = "file://" + rcot_test::percent_encode(file_path_) +
                                "#offset=" + std::to_string(file_offset) +
                                "&size=" + std::to_string(elf_size);
        uris_[1]            = duplicate(uri);
        entry               = rcot_test::make_entry(2, 0, 0, as_address(uris_[1].get()));
        entry.file_dev      = file_dev_;
        entry.file_inode    = file_inode_;
        entry.file_mtime_ns = file_mtime_ns_;
        put_entry(1, entry);

        _amdgpu_code_object_registry.magic      = AMD_CODE_OBJECT_REGISTRY_MAGIC;
        _amdgpu_code_object_registry.version    = AMD_CODE_OBJECT_REGISTRY_VERSION;
        _amdgpu_code_object_registry.entry_size = stride_;
        _amdgpu_code_object_registry.seq        = 0;
        _amdgpu_code_object_registry.count      = slots_;
        _amdgpu_code_object_registry.capacity   = slots_;
        _amdgpu_code_object_registry.entries    = as_address(entries_);
        history_.insert("1,2");
    }

    void start_writers(unsigned count, unsigned interval_us = 100, bool initialize = false)
    {
        stop_writers();
        stop_         = false;
        writer_error_ = false;
        try
        {
            for(unsigned i = 0; i < count; ++i)
                writers_.emplace_back([this, i, interval_us, initialize]() {
                    if(initialize)
                        initialization_loop(interval_us);
                    else
                        writer_loop(i, interval_us);
                });
        } catch(...)
        {
            stop_writers();
            throw;
        }
    }

    void stop_writers()
    {
        stop_ = true;
        for(auto& thread : writers_)
            if(thread.joinable()) thread.join();
        writers_.clear();
    }

    bool writer_failed() const { return writer_error_; }

    bool verify(const std::string& state)
    {
        const std::lock_guard<std::mutex> lock{history_mutex_};
        return history_.count(state) != 0;
    }

    void grow_entries(size_t target_count)
    {
        mutate(
            [&] {
                void* resized = std::realloc(entries_, target_count * stride_);
                if(resized == nullptr) throw std::bad_alloc{};
                entries_ = resized;
                uris_.resize(target_count);
                for(size_t i = slots_; i < target_count; ++i)
                    put_entry(i, memory_entry(1000 + i, i));
                slots_                                = target_count;
                churn_floor_                          = target_count;
                _amdgpu_code_object_registry.count    = slots_;
                _amdgpu_code_object_registry.capacity = slots_;
                _amdgpu_code_object_registry.entries  = as_address(entries_);
            },
            true);
    }

    void extend_entries()
    {
        mutate([&] { resize_entries(sizeof(extended_entry)); }, true);
    }

    void corrupt(const std::string& kind)
    {
        const std::lock_guard<std::mutex> lock{writer_mutex_};
        begin_write();
        if(kind == "bad_magic")
            _amdgpu_code_object_registry.magic = 0xdeadbeef;
        else if(kind == "zero_magic")
            _amdgpu_code_object_registry.magic = 0;
        else if(kind == "bad_version")
            _amdgpu_code_object_registry.version = 2;
        else if(kind == "huge_count")
            _amdgpu_code_object_registry.count = UINT64_MAX;
        else if(kind == "bad_capacity")
            _amdgpu_code_object_registry.count = 3;
        else if(kind == "null_entries")
            _amdgpu_code_object_registry.entries = 0;
        else if(kind == "odd_seq")
            return;
        else if(kind == "null_uri")
            set_first_uri_locked(uri_ptr{});
        else if(kind == "truncated")
            _amdgpu_code_object_registry.entry_size = sizeof(amd_code_object_registry_entry_v1) - 1;
        else if(kind == "huge_elf")
        {
            auto entry     = entry_at(0);
            entry.elf_size = UINT64_MAX;
            put_entry(0, entry);
        }
        else if(kind == "long_uri")
        {
            constexpr size_t size = 2 * 1024 * 1024;
            auto*            uri  = static_cast<char*>(std::malloc(size));
            if(uri == nullptr) throw std::bad_alloc{};
            std::memset(uri, 'x', size);
            set_first_uri_locked(uri_ptr{uri});
        }
        else
            throw std::invalid_argument("unknown fixture command: " + kind);
        end_write(false);
    }

    void rewrite_file() { write_file(rcot_test::make_elf(2), true); }
    void reuse_memory() { map_memory(2, true); }
    void free_memory()
    {
        if(memory_data_ != nullptr && ::munmap(memory_data_, 4096) != 0)
            throw std::runtime_error("munmap failed");
        memory_data_ = nullptr;
    }
    void map_extra(const char* path)
    {
        rocprofiler::codeobj::file_descriptor fd{::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
        struct stat                           statbuf = {};
        if(!fd.is_open() || ::fstat(fd.get(), &statbuf) != 0 || !S_ISREG(statbuf.st_mode) ||
           statbuf.st_size <= 0)
            throw std::runtime_error("invalid extra ELF");
        extra_size_ = static_cast<size_t>(statbuf.st_size);
        extra_data_ = ::mmap(nullptr, extra_size_, PROT_READ, MAP_PRIVATE, fd.get(), 0);
        if(extra_data_ == MAP_FAILED)
        {
            extra_data_ = nullptr;
            throw std::runtime_error("extra ELF map failed");
        }
    }

    static bool registry_is_anonymous()
    {
        std::ifstream  maps{"/proc/self/maps"};
        std::string    line;
        const uint64_t address = as_address(&_amdgpu_code_object_registry);
        while(std::getline(maps, line))
        {
            uint64_t start    = 0;
            uint64_t end      = 0;
            int      consumed = 0;
            if(std::sscanf(line.c_str(),
                           "%" SCNx64 "-%" SCNx64 " %*4s %*s %*s %*s %n",
                           &start,
                           &end,
                           &consumed) != 2 ||
               address < start || address >= end)
                continue;
            const auto first = line.find_first_not_of(" \t\r\n", static_cast<size_t>(consumed));
            return first == std::string::npos;
        }
        return false;
    }

    void whole_file_uri()
    {
        write_file(rcot_test::make_elf(1), false, true);
        replace_file_uri("file://" + rcot_test::percent_encode(file_path_));
    }

    void malformed_uri(const std::string& suffix)
    {
        replace_file_uri("file://" + rcot_test::percent_encode(file_path_) + suffix);
    }

    void long_valid_uri() { set_first_uri(duplicate("memory://" + std::string(300, 'x'))); }

    void page_boundary_uri()
    {
        mutate([&] {
            if(uri_page_ == nullptr)
            {
                uri_page_ = ::mmap(
                    nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if(uri_page_ == MAP_FAILED)
                {
                    uri_page_ = nullptr;
                    throw std::runtime_error("URI page mmap failed");
                }
                auto* guard = static_cast<uint8_t*>(uri_page_) + 4096;
                if(::mprotect(guard, 4096, PROT_NONE) != 0)
                    throw std::runtime_error("URI page mprotect failed");
                std::memcpy(guard - 16, "memory://page", sizeof("memory://page"));
            }
            set_first_uri_locked(uri_ptr{page_uri(), uri_deleter{false}});
        });
    }

    void replace_memory(const std::vector<uint8_t>& bytes)
    {
        mutate([&] {
            std::memset(memory_data_, 0, 4096);
            std::memcpy(memory_data_, bytes.data(), bytes.size());
            auto entry     = entry_at(0);
            entry.hash     = xxh64(memory_data_, elf_size);
            entry.elf_size = elf_size;
            put_entry(0, entry);
        });
    }

    void set_flags()
    {
        mutate([&] {
            auto entry  = entry_at(0);
            entry.flags = RCOT_FLAG_RAW_ISA | RCOT_FLAG_REWRITTEN;
            put_entry(0, entry);
        });
    }

    void set_first_uri_locked(uri_ptr uri)
    {
        auto entry = entry_at(0);
        entry.uri  = as_address(uri.get());
        uris_[0]   = std::move(uri);
        put_entry(0, entry);
    }

    void set_first_uri(uri_ptr uri)
    {
        mutate([&] { set_first_uri_locked(std::move(uri)); });
    }

    void replace_file_uri(const std::string& uri)
    {
        mutate([&] {
            auto replacement    = duplicate(uri);
            auto entry          = entry_at(1);
            entry.uri           = as_address(replacement.get());
            entry.file_dev      = file_dev_;
            entry.file_inode    = file_inode_;
            entry.file_mtime_ns = file_mtime_ns_;
            uris_[1]            = std::move(replacement);
            put_entry(1, entry);
        });
    }

private:
    template <typename F>
    void mutate(F action, bool history = false)
    {
        const std::lock_guard<std::mutex> lock{writer_mutex_};
        begin_write();
        action();
        end_write(history);
    }

    char* page_uri() const { return static_cast<char*>(uri_page_) + 4096 - 16; }

    void resize_entries(size_t new_stride)
    {
        if(new_stride == stride_) return;
        auto* replacement = std::calloc(slots_, new_stride);
        if(replacement == nullptr) throw std::bad_alloc{};
        for(size_t i = 0; i < slots_; ++i)
            std::memcpy(static_cast<uint8_t*>(replacement) + i * new_stride,
                        entry_data(i),
                        std::min(stride_, new_stride));
        std::free(entries_);
        entries_                                = replacement;
        stride_                                 = new_stride;
        _amdgpu_code_object_registry.entry_size = new_stride;
        _amdgpu_code_object_registry.entries    = as_address(entries_);
    }

    amd_code_object_registry_entry_v1 memory_entry(uint64_t id, size_t index)
    {
        auto uri   = duplicate(rcot_test::memory_uri(id));
        auto entry = rcot_test::make_entry(
            id, as_address(memory_data_), xxh64(memory_data_, elf_size), as_address(uri.get()));
        uris_[index] = std::move(uri);
        return entry;
    }

    void map_memory(uint8_t variant, bool reuse = false)
    {
        void* result = ::mmap(reuse ? memory_data_ : nullptr,
                              4096,
                              PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS | (reuse ? MAP_FIXED : 0),
                              -1,
                              0);
        if(result == MAP_FAILED) throw std::runtime_error("mmap failed");
        memory_data_     = static_cast<uint8_t*>(result);
        const auto bytes = rcot_test::make_elf(variant);
        std::memset(memory_data_, 0, 4096);
        std::memcpy(memory_data_, bytes.data(), bytes.size());
    }

    uint8_t* entry_data(size_t index) const
    {
        return static_cast<uint8_t*>(entries_) + index * stride_;
    }

    amd_code_object_registry_entry_v1 entry_at(size_t index) const
    {
        amd_code_object_registry_entry_v1 entry = {};
        std::memcpy(&entry, entry_data(index), sizeof(entry));
        return entry;
    }

    void put_entry(size_t index, const amd_code_object_registry_entry_v1& entry)
    {
        std::memcpy(entry_data(index), &entry, sizeof(entry));
    }

    static void begin_write()
    {
        const uint64_t seq = _amdgpu_code_object_registry.seq + 1;
        __atomic_store_n(&_amdgpu_code_object_registry.seq, seq, __ATOMIC_SEQ_CST);
    }

    void end_write(bool record_history = true)
    {
        if(record_history)
        {
            const std::lock_guard<std::mutex> lock{history_mutex_};
            if(history_.size() < 262144) history_.insert(current_state());
        }
        const uint64_t seq = _amdgpu_code_object_registry.seq + 1;
        __atomic_store_n(&_amdgpu_code_object_registry.seq, seq, __ATOMIC_RELEASE);
    }

    std::string current_state() const
    {
        std::string state;
        for(size_t i = 0; i < _amdgpu_code_object_registry.count; ++i)
        {
            if(i != 0) state.push_back(',');
            state += std::to_string(entry_at(i).load_id);
        }
        return state;
    }

    bool id_present(uint64_t id) const
    {
        for(size_t i = 0; i < _amdgpu_code_object_registry.count; ++i)
            if(entry_at(i).load_id == id) return true;
        return false;
    }

    void add_entry(unsigned& serial)
    {
        uint64_t id = 0;
        for(unsigned i = 0; i < 16; ++i)
        {
            id = 100 + serial++;
            if(!id_present(id)) break;
            id = 0;
        }
        if(id == 0) return;
        const size_t old_count = slots_;
        void*        resized   = std::realloc(entries_, (old_count + 1) * stride_);
        if(resized == nullptr) return;
        entries_ = resized;
        uris_.resize(old_count + 1);
        std::memset(entry_data(old_count), 0, stride_);
        slots_ = old_count + 1;
        put_entry(old_count, memory_entry(id, old_count));
        _amdgpu_code_object_registry.entries  = as_address(entries_);
        _amdgpu_code_object_registry.count    = slots_;
        _amdgpu_code_object_registry.capacity = slots_;
    }

    void remove_entry(std::mt19937& random)
    {
        const size_t count = _amdgpu_code_object_registry.count;
        if(count <= 2) return;
        const size_t index = 2 + random() % (count - 2);
        if(index + 1 < count)
        {
            std::memmove(entry_data(index), entry_data(count - 1), stride_);
            uris_[index] = std::move(uris_[count - 1]);
        }
        void* resized = std::realloc(entries_, (count - 1) * stride_);
        if(resized != nullptr) entries_ = resized;
        slots_ = count - 1;
        uris_.resize(slots_);
        _amdgpu_code_object_registry.entries  = as_address(entries_);
        _amdgpu_code_object_registry.count    = slots_;
        _amdgpu_code_object_registry.capacity = slots_;
    }

    void initialization_loop(unsigned interval_us)
    {
        try
        {
            while(!stop_)
            {
                for(unsigned phase = 0; phase < 3 && !stop_; ++phase)
                {
                    {
                        const std::lock_guard<std::mutex> lock{writer_mutex_};
                        begin_write();
                        if(phase == 0)
                        {
                            std::memset(&_amdgpu_code_object_registry,
                                        0,
                                        offsetof(amd_code_object_registry_v1, seq));
                            _amdgpu_code_object_registry.count    = 0;
                            _amdgpu_code_object_registry.capacity = 0;
                            _amdgpu_code_object_registry.entries  = 0;
                        }
                        else
                        {
                            resize_entries(phase == 1 ? sizeof(amd_code_object_registry_entry_v1)
                                                      : sizeof(extended_entry));
                            _amdgpu_code_object_registry.entry_size = stride_;
                            _amdgpu_code_object_registry.entries    = as_address(entries_);
                            _amdgpu_code_object_registry.magic   = AMD_CODE_OBJECT_REGISTRY_MAGIC;
                            _amdgpu_code_object_registry.version = AMD_CODE_OBJECT_REGISTRY_VERSION;
                            _amdgpu_code_object_registry.count   = slots_;
                            _amdgpu_code_object_registry.capacity = slots_;
                        }
                        end_write(false);
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(interval_us));
                }
            }
        } catch(...)
        {
            writer_error_ = true;
            stop_         = true;
        }
    }

    void writer_loop(unsigned index, unsigned interval_us)
    {
        try
        {
            std::mt19937 random{static_cast<unsigned>(0xc001 + index)};
            unsigned     serial = index * 3 + 100;
            while(!stop_)
            {
                {
                    const std::lock_guard<std::mutex> lock{writer_mutex_};
                    begin_write();
                    const size_t count = _amdgpu_code_object_registry.count;
                    if(count <= churn_floor_ || (count < churn_floor_ + 16 && (random() & 1) != 0))
                        add_entry(serial);
                    else
                        remove_entry(random);
                    end_write();
                }
                std::this_thread::sleep_for(std::chrono::microseconds(interval_us));
            }
        } catch(...)
        {
            writer_error_ = true;
            stop_         = true;
        }
    }

    void write_file(const std::vector<uint8_t>& elf, bool change_mtime, bool exact_file = false)
    {
        rocprofiler::codeobj::file_descriptor fd{
            ::open(file_path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600)};
        if(!fd.is_open()) throw std::runtime_error("fixture file open failed");
        std::vector<uint8_t> contents;
        if(!exact_file) contents.resize(file_offset, 0x5a);
        contents.insert(contents.end(), elf.begin(), elf.end());
        if(!exact_file) contents.resize(file_offset + elf.size() + 8, 0xa5);
        if(!write_all(fd.get(), contents.data(), contents.size()))
            throw std::runtime_error("fixture file write failed");
        struct stat statbuf = {};
        if(::fstat(fd.get(), &statbuf) != 0) throw std::runtime_error("fixture file stat failed");

        if(!change_mtime)
        {
            file_dev_      = statbuf.st_dev;
            file_inode_    = statbuf.st_ino;
            file_mtime_ns_ = static_cast<uint64_t>(statbuf.st_mtim.tv_sec) * 1000000000ull +
                             static_cast<uint64_t>(statbuf.st_mtim.tv_nsec);
            original_mtime_ = statbuf.st_mtim;
        }
        else
        {
            timespec times[2] = {};
            times[0].tv_nsec  = UTIME_OMIT;
            times[1]          = original_mtime_;
            times[1].tv_sec += 1;
            if(::utimensat(AT_FDCWD, file_path_.c_str(), times, 0) != 0)
                throw std::runtime_error("fixture file timestamp update failed");
        }
    }

    uint8_t*    memory_data_ = nullptr;
    void*       extra_data_  = nullptr;
    size_t      extra_size_  = 0;
    void*       uri_page_    = nullptr;
    std::string file_path_;
    timespec    original_mtime_ = {};
    uint64_t    file_dev_       = 0;
    uint64_t    file_inode_     = 0;
    uint64_t    file_mtime_ns_  = 0;

    void*                entries_ = nullptr;
    std::vector<uri_ptr> uris_;
    size_t               stride_      = sizeof(amd_code_object_registry_entry_v1);
    size_t               slots_       = 0;
    size_t               churn_floor_ = 2;

    std::mutex                      writer_mutex_;
    std::mutex                      history_mutex_;
    std::unordered_set<std::string> history_;
    std::vector<std::thread>        writers_;
    std::atomic<bool>               stop_{false};
    std::atomic<bool>               writer_error_{false};
};
}  // namespace rcot_test

#endif
