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

#ifndef ROCPROFILER_SDK_CODEOBJ_READER_TEST_COMMON_HPP_
#define ROCPROFILER_SDK_CODEOBJ_READER_TEST_COMMON_HPP_

#include "common/filesystem.hpp"
#include "fixture_common.hpp"
#include "internal.hpp"

#include <rocprofiler-sdk-codeobj/rcot.h>

#include <elf.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace
{
namespace fs = rocprofiler::common::filesystem;
using rocprofiler::codeobj::xxh64;

struct record
{
    rcot_code_object_t   fields = {};
    std::string          uri;
    std::vector<uint8_t> bytes;
    bool                 has_elf = false;
    bool                 has_uri = false;
};

using test_fd = rocprofiler::codeobj::file_descriptor;

struct pipe_fds
{
    pipe_fds()
    {
        int fds[2] = {-1, -1};
        if(::pipe(fds) != 0) throw std::runtime_error("pipe failed");
        read.reset(fds[0]);
        write.reset(fds[1]);
    }
    test_fd read;
    test_fd write;
};

inline fs::path
asset_path(const char* name)
{
    std::error_code ec;
    const fs::path  exe_dir = fs::read_symlink("/proc/self/exe", ec).parent_path();
    if(!ec)
    {
        const fs::path candidate = exe_dir / name;
        if(fs::is_regular_file(candidate, ec)) return candidate;
    }
    const fs::path candidate = fs::path{RCOT_FIXTURE_BINARY_DIR} / name;
    if(fs::is_regular_file(candidate, ec)) return candidate;
    throw std::runtime_error(std::string{"missing fixture asset: "} + name);
}

class target_fixture
{
public:
    explicit target_fixture(const char*        name,
                            const std::string& mapped_elf = {},
                            const std::string& library    = {},
                            const std::string& co_load    = {},
                            bool               late       = false)
    {
        static std::atomic<unsigned> sequence{0};
        file_path_ =
            (fs::temp_directory_path() / ("rocm-codeobj fixture #" + std::to_string(::getpid()) +
                                          "-" + std::to_string(sequence++) + "%.bin"))
                .string();
        const fs::path binary = asset_path(name);
        fs::path       library_path;
        fs::path       undef_path;
        if(!library.empty()) library_path = asset_path(library.c_str());
        if(!co_load.empty()) undef_path = asset_path(co_load.c_str());
        try
        {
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
                auto args = std::vector<std::string>{binary.string()};
                if(late) args.push_back("--late");
                if(!co_load.empty()) args.insert(args.end(), {"--with-undef", undef_path.string()});
                if(!library.empty()) args.push_back(library_path.string());
                args.insert(args.end(), {"--file", file_path_});
                if(!mapped_elf.empty()) args.insert(args.end(), {"--map-elf", mapped_elf});
                auto argv = std::vector<char*>{};
                for(auto& arg : args)
                    argv.push_back(arg.data());
                argv.push_back(nullptr);
                ::execv(args.front().c_str(), argv.data());
                _exit(127);
            }

            input_  = std::move(input.write);
            output_ = std::move(output.read);
            if(read_reply() != "READY") throw std::runtime_error("fixture did not start");
        } catch(...)
        {
            kill_and_reap();
            if(!file_path_.empty()) (void) ::unlink(file_path_.c_str());
            throw;
        }
    }

    ~target_fixture()
    {
        if(child_ <= 0) return;
        if(input_.get() >= 0)
        {
            const char command[] = "quit\n";
            (void) rcot_test::write_all(input_.get(), command, sizeof(command) - 1);
        }
        input_.reset();
        output_.reset();
        int       status = 0;
        const int result = rcot_test::wait_child(child_, status);
        EXPECT_EQ(result, child_);
        if(result == child_)
        {
            EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        }
        (void) ::unlink(file_path_.c_str());
    }

    target_fixture(const target_fixture&)            = delete;
    target_fixture& operator=(const target_fixture&) = delete;

    pid_t              pid() const { return child_; }
    const std::string& file_path() const { return file_path_; }

    std::string command(const std::string& value)
    {
        const std::string line = value + '\n';
        if(!rcot_test::write_all(input_.get(), line.data(), line.size()))
            throw std::runtime_error("fixture command write failed");
        return read_reply();
    }

private:
    void kill_and_reap()
    {
        if(child_ <= 0) return;
        (void) ::kill(child_, SIGKILL);
        int status = 0;
        (void) rcot_test::wait_child(child_, status);
        child_ = -1;
    }

    std::string read_reply()
    {
        std::string reply;
        while(reply.empty() || reply.back() != '\n')
        {
            pollfd descriptor = {output_.get(), POLLIN, 0};
            int    ready;
            do
            {
                ready = ::poll(&descriptor, 1, 10000);
            } while(ready < 0 && errno == EINTR);
            if(ready <= 0) throw std::runtime_error("fixture response timeout");
            char          buffer[256] = {};
            const ssize_t result      = ::read(output_.get(), buffer, sizeof(buffer));
            if(result < 0 && errno == EINTR) continue;
            if(result <= 0) throw std::runtime_error("fixture response EOF");
            reply.append(buffer, static_cast<size_t>(result));
        }
        if(reply.back() == '\n') reply.pop_back();
        return reply;
    }

    pid_t       child_ = -1;
    test_fd     input_;
    test_fd     output_;
    std::string file_path_;
};

struct session_deleter
{
    void operator()(rcot_session_t* session) const
    {
        if(session != nullptr)
        {
            EXPECT_EQ(rcot_close(session), RCOT_OK);
        }
    }
};
using session_ptr = std::unique_ptr<rcot_session_t, session_deleter>;

inline session_ptr
open_session(pid_t pid)
{
    rcot_session_t* raw = nullptr;
    EXPECT_EQ(rcot_open(pid, &raw), RCOT_OK) << rcot_last_error();
    return session_ptr{raw};
}

inline void
append_record(const rcot_code_object_t* input, void* user)
{
    auto&  output = *static_cast<std::vector<record>*>(user);
    record item;
    item.fields     = *input;
    item.fields.uri = nullptr;
    item.fields.elf = nullptr;
    item.has_uri    = input->uri != nullptr;
    item.has_elf    = input->elf != nullptr;
    if(item.has_uri) item.uri = input->uri;
    if(item.has_elf)
    {
        const auto* begin = static_cast<const uint8_t*>(input->elf);
        item.bytes.assign(begin, begin + input->elf_size);
    }
    output.push_back(std::move(item));
}

inline int
snapshot_status(rcot_session_t* session, std::vector<record>& records)
{
    return rcot_snapshot(session, append_record, &records);
}

inline std::vector<record>
snapshot(rcot_session_t* session)
{
    std::vector<record> records;
    EXPECT_EQ(snapshot_status(session, records), RCOT_OK) << rcot_last_error();
    return records;
}

inline std::vector<record>
fetch(rcot_session_t* session, const rcot_code_object_t& input)
{
    std::vector<record> records;
    EXPECT_EQ(rcot_fetch_bytes(session, &input, append_record, &records), RCOT_OK)
        << rcot_last_error();
    return records;
}

inline const record&
find_record(const std::vector<record>& records, uint64_t id)
{
    const auto it = std::find_if(records.begin(), records.end(), [id](const record& value) {
        return value.fields.load_id == id;
    });
    EXPECT_NE(it, records.end()) << "missing load id " << id;
    static const record empty;
    return it == records.end() ? empty : *it;
}

inline void
expect_no_bytes(const record& value)
{
    EXPECT_NE(value.fields.marks & RCOT_MARK_NO_BYTES, 0u);
    EXPECT_FALSE(value.has_elf);
    EXPECT_TRUE(value.bytes.empty());
}

inline void
expect_valid_record(const record&      value,
                    const std::string& file_path,
                    bool               state    = true,
                    const std::string& file_uri = {})
{
    const uint64_t id = value.fields.load_id;
    ASSERT_TRUE(id == 1 || id == 2 || id >= 100);
    ASSERT_EQ(value.fields.size, sizeof(rcot_code_object_t));
    const auto expected = rcot_test::make_entry(id, 0, 0, 0);
    EXPECT_EQ(value.fields.executable, expected.executable);
    EXPECT_EQ(value.fields.load_base, expected.load_base);
    EXPECT_EQ(value.fields.load_size, expected.load_size);
    EXPECT_EQ(value.fields.load_delta, expected.load_delta);
    EXPECT_EQ(value.fields.elf_size, rcot_test::elf_size);
    EXPECT_EQ(value.fields.gpu_id, expected.gpu_id);
    EXPECT_EQ(value.fields.context, expected.context);
    EXPECT_EQ((value.fields.marks & RCOT_MARK_STATE) != 0, state);
    EXPECT_EQ(value.fields.marks & RCOT_MARK_NO_BYTES, 0u);
    EXPECT_TRUE(value.has_elf);
    ASSERT_EQ(value.bytes, rcot_test::make_elf(1));

    if(id == 2)
    {
        struct stat statbuf = {};
        ASSERT_EQ(::stat(file_path.c_str(), &statbuf), 0);
        EXPECT_EQ(value.fields.elf_addr, uint64_t{0});
        EXPECT_EQ(value.fields.hash, uint64_t{0});
        EXPECT_EQ(value.fields.file_dev, static_cast<uint64_t>(statbuf.st_dev));
        EXPECT_EQ(value.fields.file_inode, static_cast<uint64_t>(statbuf.st_ino));
        EXPECT_EQ(value.fields.file_mtime_ns,
                  static_cast<uint64_t>(statbuf.st_mtim.tv_sec) * 1000000000ull +
                      static_cast<uint64_t>(statbuf.st_mtim.tv_nsec));
        const std::string default_uri =
            "file://" + rcot_test::percent_encode(file_path) + "#offset=16&size=64";
        EXPECT_EQ(value.uri, file_uri.empty() ? default_uri : file_uri);
    }
    else
    {
        const auto bytes = rcot_test::make_elf(1);
        EXPECT_NE(value.fields.elf_addr, uint64_t{0});
        EXPECT_EQ(value.fields.hash, xxh64(bytes.data(), bytes.size()));
        EXPECT_EQ(value.fields.file_dev, uint64_t{0});
        EXPECT_EQ(value.fields.file_inode, uint64_t{0});
        EXPECT_EQ(value.fields.file_mtime_ns, uint64_t{0});
        EXPECT_EQ(value.uri, rcot_test::memory_uri(id));
    }
}

inline void
expect_no_bytes_after(target_fixture&    target,
                      const session_ptr& session,
                      const std::string& command,
                      uint64_t           id = 2)
{
    ASSERT_EQ(target.command(command), "OK");
    const auto records = snapshot(session.get());
    ASSERT_EQ(records.size(), size_t{2});
    expect_no_bytes(find_record(records, id));
    expect_valid_record(find_record(records, id == 2 ? 1 : 2), target.file_path());
}

inline void
expect_valid_snapshot(target_fixture& target)
{
    auto session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    const auto records = snapshot(session.get());
    ASSERT_EQ(records.size(), size_t{2});
    for(const auto& value : records)
        expect_valid_record(value, target.file_path());
}

inline std::string
state_of(const std::vector<record>& records)
{
    std::string state;
    for(const auto& value : records)
    {
        if(!state.empty()) state.push_back(',');
        state += std::to_string(value.fields.load_id);
    }
    return state;
}

inline bool
has_cap_sys_ptrace()
{
    std::ifstream status{"/proc/self/status"};
    std::string   line;
    while(std::getline(status, line))
    {
        if(line.compare(0, 7, "CapEff:") != 0) continue;
        const auto begin = line.find_first_of("0123456789abcdefABCDEF", 7);
        if(begin == std::string::npos) return false;
        uint64_t   mask = 0;
        const auto result =
            std::from_chars(line.data() + begin, line.data() + line.size(), mask, 16);
        return result.ec == std::errc{} && (mask & (uint64_t{1} << 19)) != 0;
    }
    return false;
}

class temporary_file
{
public:
    explicit temporary_file(fs::path path)
    : path_{std::move(path)}
    {}
    ~temporary_file()
    {
        std::error_code ec;
        fs::remove(path_, ec);
    }
    const fs::path& path() const { return path_; }

private:
    fs::path path_;
};

inline temporary_file
make_malformed_elf()
{
    auto bytes =
        std::vector<uint8_t>(sizeof(Elf64_Ehdr) + sizeof(Elf64_Phdr) + 2 * sizeof(Elf64_Shdr));
    Elf64_Ehdr header = {};
    std::memcpy(header.e_ident, ELFMAG, SELFMAG);
    header.e_ident[EI_CLASS] = ELFCLASS64;
    header.e_ident[EI_DATA]  = ELFDATA2LSB;
    header.e_type            = ET_DYN;
    header.e_machine         = EM_X86_64;
    header.e_version         = EV_CURRENT;
    header.e_ehsize          = sizeof(header);
    header.e_phoff           = sizeof(header);
    header.e_phentsize       = sizeof(Elf64_Phdr);
    header.e_phnum           = 1;
    header.e_shoff           = sizeof(header) + sizeof(Elf64_Phdr);
    header.e_shentsize       = sizeof(Elf64_Shdr);
    header.e_shnum           = 2;
    Elf64_Phdr load          = {};
    load.p_type              = PT_LOAD;
    load.p_flags             = PF_R;
    load.p_filesz            = bytes.size();
    load.p_memsz             = bytes.size();
    load.p_align             = 4096;
    Elf64_Shdr symbols       = {};
    symbols.sh_type          = SHT_DYNSYM;
    symbols.sh_size          = sizeof(Elf64_Sym);
    symbols.sh_entsize       = UINT64_MAX;
    std::memcpy(bytes.data(), &header, sizeof(header));
    std::memcpy(bytes.data() + header.e_phoff, &load, sizeof(load));
    std::memcpy(bytes.data() + header.e_shoff + sizeof(Elf64_Shdr), &symbols, sizeof(symbols));

    static std::atomic<unsigned> sequence{0};
    const fs::path               output =
        fs::temp_directory_path() /
        ("rcot-malformed-" + std::to_string(::getpid()) + "-" + std::to_string(sequence++) + ".so");
    std::ofstream stream{output, std::ios::binary};
    stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if(!stream) throw std::runtime_error("cannot write malformed ELF");
    return temporary_file{output};
}
}  // namespace

#endif
