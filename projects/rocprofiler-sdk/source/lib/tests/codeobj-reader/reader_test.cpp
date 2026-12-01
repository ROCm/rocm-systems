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

#include "reader_test_common.hpp"

namespace
{
TEST(codeobj_reader, snapshot_matches_ground_truth)
{
    target_fixture target{"rcot-test-fixture"};
    expect_valid_snapshot(target);
}

TEST(codeobj_reader, live_fetch_and_reused_or_freed_memory)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    auto records = snapshot(session.get());
    ASSERT_EQ(records.size(), size_t{2});
    auto input   = find_record(records, 1).fields;
    auto uri     = find_record(records, 1).uri;
    input.uri    = uri.c_str();
    input.marks  = 0;
    auto fetched = fetch(session.get(), input);
    ASSERT_EQ(fetched.size(), size_t{1});
    expect_valid_record(fetched.front(), target.file_path(), false);

    ASSERT_EQ(target.command("reuse_memory"), "OK");
    fetched = fetch(session.get(), input);
    ASSERT_EQ(fetched.size(), size_t{1});
    expect_no_bytes(fetched.front());
    ASSERT_EQ(target.command("free_memory"), "OK");
    fetched = fetch(session.get(), input);
    ASSERT_EQ(fetched.size(), size_t{1});
    expect_no_bytes(fetched.front());
}

TEST(codeobj_reader, snapshot_rejects_invalid_or_stale_bytes)
{
    struct byte_case
    {
        const char* command;
        uint64_t    id;
    };
    for(const auto& item : {byte_case{"reuse_memory", 1},
                            byte_case{"rewrite_file", 2},
                            byte_case{"huge_elf", 1},
                            byte_case{"non_elf", 1},
                            byte_case{"wrong_machine", 1}})
    {
        SCOPED_TRACE(item.command);
        target_fixture target{"rcot-test-fixture"};
        auto           session = open_session(target.pid());
        ASSERT_NE(session, nullptr);
        expect_no_bytes_after(target, session, item.command, item.id);
    }
}

TEST(codeobj_reader, file_uri_variants_and_live_fetch)
{
    for(const char* mode : {"whole_file", "query_hex", "octal"})
    {
        target_fixture target{"rcot-test-fixture"};
        auto           session = open_session(target.pid());
        ASSERT_NE(session, nullptr) << mode;
        const std::string expected = std::string{"file://"} +
                                     rcot_test::percent_encode(target.file_path()) +
                                     (std::string{mode} == "whole_file"  ? ""
                                      : std::string{mode} == "query_hex" ? "?offset=0x10&size=0x40"
                                                                         : "?offset=020&size=0100");
        ASSERT_EQ(target.command(std::string{mode} == "whole_file" ? "whole_file"
                                                                   : "uri_absolute " + expected),
                  "OK");
        const auto records = snapshot(session.get());
        ASSERT_EQ(records.size(), size_t{2}) << mode;
        expect_valid_record(find_record(records, 2), target.file_path(), true, expected);

        auto input         = find_record(records, 2).fields;
        auto uri           = find_record(records, 2).uri;
        input.uri          = uri.c_str();
        input.marks        = 0;
        const auto fetched = fetch(session.get(), input);
        ASSERT_EQ(fetched.size(), size_t{1}) << mode;
        expect_valid_record(fetched.front(), target.file_path(), false, expected);
    }
}

TEST(codeobj_reader, malformed_file_uri_numbers_are_no_bytes)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    for(const char* suffix : {"?offset=0x&size=64",
                              "?offset=08&size=64",
                              "?offset=18446744073709551616&size=64",
                              "?offset=16&size=64&extra=1",
                              "?offset=-1&size=64"})
        expect_no_bytes_after(target, session, std::string{"uri_suffix "} + suffix);
}
TEST(codeobj_reader, uri_page_boundary_and_long_uri)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    for(const auto* command : {"page_boundary_uri", "long_valid_uri"})
    {
        ASSERT_EQ(target.command(command), "OK");
        const auto records = snapshot(session.get());
        ASSERT_EQ(records.size(), size_t{2});
        const auto& value = find_record(records, 1);
        EXPECT_EQ(value.fields.marks & RCOT_MARK_NO_BYTES, 0u);
        ASSERT_TRUE(value.has_elf);
        EXPECT_EQ(value.bytes, rcot_test::make_elf(1));
        const std::string expected = std::string{command} == "page_boundary_uri"
                                         ? "memory://page"
                                         : "memory://" + std::string(300, 'x');
        EXPECT_EQ(value.uri, expected);
    }
}

TEST(codeobj_reader, file_range_errors_are_no_bytes)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    for(const char* suffix : {"#offset=16&size=32", "#offset=0x1000000&size=64"})
    {
        expect_no_bytes_after(target, session, std::string{"uri_suffix "} + suffix);
    }
    expect_no_bytes_after(target, session, "uri_absolute file:///dev/null#offset=0&size=64");
}

TEST(codeobj_reader, raw_isa_allows_non_elf_bytes)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    ASSERT_EQ(target.command("non_elf"), "OK");
    ASSERT_EQ(target.command("flags"), "OK");
    const auto records = snapshot(session.get());
    ASSERT_EQ(records.size(), size_t{2});
    const auto& value = find_record(records, 1);
    EXPECT_EQ(value.fields.marks & RCOT_MARK_NO_BYTES, 0u);
    EXPECT_TRUE(value.has_elf);
    EXPECT_EQ(value.bytes, std::vector<uint8_t>(rcot_test::elf_size, 0x5a));
}

TEST(codeobj_reader, permanently_odd_sequence_uses_bounded_retry_budget)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    ASSERT_EQ(target.command("odd_seq"), "OK");
    const auto          start = std::chrono::steady_clock::now();
    std::vector<record> records;
    EXPECT_EQ(snapshot_status(session.get(), records), RCOT_RETRY_LIMIT);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    EXPECT_GE(elapsed.count(), 900);
    EXPECT_LT(elapsed.count(), 5000);
}

TEST(codeobj_reader, larger_entry_size_and_runtime_flags_are_preserved)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    ASSERT_EQ(target.command("extend"), "OK");
    ASSERT_EQ(target.command("flags"), "OK");
    const auto records = snapshot(session.get());
    ASSERT_EQ(records.size(), size_t{2});
    expect_valid_record(find_record(records, 2), target.file_path());
    const auto& memory = find_record(records, 1);
    EXPECT_EQ(memory.fields.flags, RCOT_FLAG_RAW_ISA | RCOT_FLAG_REWRITTEN);
    EXPECT_TRUE(memory.has_elf);
    EXPECT_EQ(memory.bytes, rcot_test::make_elf(1));
}

TEST(codeobj_reader, invalid_arguments_and_input_size)
{
    rcot_session_t* raw = nullptr;
    EXPECT_EQ(rcot_open(0, &raw), RCOT_INVALID_ARGUMENT);
    EXPECT_EQ(rcot_open(-1, &raw), RCOT_INVALID_ARGUMENT);
    EXPECT_EQ(rcot_open(1, nullptr), RCOT_INVALID_ARGUMENT);
    EXPECT_EQ(rcot_open(1 << 30, &raw), RCOT_ERROR);
    session_ptr unexpected{raw};
    EXPECT_EQ(rcot_snapshot(nullptr, append_record, nullptr), RCOT_INVALID_ARGUMENT);
    EXPECT_EQ(rcot_fetch_bytes(nullptr, nullptr, append_record, nullptr), RCOT_INVALID_ARGUMENT);
    EXPECT_EQ(rcot_close(nullptr), RCOT_INVALID_ARGUMENT);

    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    rcot_code_object_t input = {};
    for(uint64_t size : {uint64_t{0}, sizeof(input.size), sizeof(rcot_code_object_t) - 1})
    {
        input.size = size;
        std::vector<record> output;
        EXPECT_EQ(rcot_fetch_bytes(session.get(), &input, append_record, &output),
                  RCOT_INVALID_ARGUMENT)
            << size;
        EXPECT_NE(std::string{rcot_last_error()}.find("input->size=" + std::to_string(size)),
                  std::string::npos);
    }

    const auto records  = snapshot(session.get());
    input               = find_record(records, 1).fields;
    input.size          = sizeof(rcot_code_object_t) + 64;
    input.uri           = nullptr;
    const auto null_uri = fetch(session.get(), input);
    ASSERT_EQ(null_uri.size(), size_t{1});
    EXPECT_FALSE(null_uri.front().has_uri);
    EXPECT_TRUE(null_uri.front().has_elf);
}

TEST(xxh64, published_seed_zero_vectors)
{
    struct test_vector
    {
        const char* input;
        uint64_t    expected;
    };
    const test_vector vectors[] = {
        {"", 0xef46db3751d8e999ull},
        {"a", 0xd24ec4f1a98c6e5bull},
        {"abc", 0x44bc2cf5ad770999ull},
        {"abcdefghijklmnopqrstuvwxyz", 0xcfe1f278fa89835cull},
        {"Nobody inspects the spammish repetition", 0xfbcea83c8a378bf1ull},
    };
    for(const auto& vector : vectors)
        EXPECT_EQ(rocprofiler::codeobj::xxh64(vector.input, std::strlen(vector.input)),
                  vector.expected)
            << vector.input;
}

TEST(xxh64, long_inputs_and_empty_null_pointer)
{
    EXPECT_EQ(rocprofiler::codeobj::xxh64(nullptr, 0), 0xef46db3751d8e999ull);
    for(unsigned size : {64u, 80u, 129u})
    {
        std::vector<uint8_t> input(size);
        for(size_t i = 0; i < input.size(); ++i)
            input[i] = static_cast<uint8_t>(i);
        const uint64_t expected = size == 64   ? 0xf7c67301db6713f0ull
                                  : size == 80 ? 0xbabc069ffd7e24b3ull
                                               : 0x0ba25dfd6e891fcfull;
        EXPECT_EQ(rocprofiler::codeobj::xxh64(input.data(), input.size()), expected) << size;
    }
}
}  // namespace

#include <dlfcn.h>
#include <sys/uio.h>

namespace
{
TEST(codeobj_reader, discovers_registry_loaded_after_session_open)
{
    target_fixture target{"rcot-test-dlopen-fixture", {}, {}, {}, true};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    std::vector<record> records;
    EXPECT_EQ(snapshot_status(session.get(), records), RCOT_NOT_FOUND);
    ASSERT_EQ(target.command("load " + asset_path("librcot-test-registry.so").string()), "READY");
    const auto loaded = snapshot(session.get());
    ASSERT_EQ(loaded.size(), size_t{2});
    for(const auto& value : loaded)
        expect_valid_record(value, target.file_path());
}

TEST(codeobj_reader, discovers_registries_through_supported_load_paths)
{
    struct load_case
    {
        const char* fixture;
        const char* library;
        const char* co_load;
    };
    const load_case cases[] = {
        {"rcot-test-rdebug-fixture", "", ""},
        {"rcot-test-inactive-rdebug-fixture", "", ""},
        {"rcot-test-dlopen-fixture", "librcot-test-registry.so", ""},
        {"rcot-test-dlopen-fixture", "librcot-test-registry.so", "librcot-test-undef-registry.so"},
        {"rcot-test-dlopen-fixture", "librcot-test-registry.so", "librcot-test-zero-registry.so"},
    };
    for(const auto& item : cases)
    {
        SCOPED_TRACE(item.library);
        target_fixture target{item.fixture, {}, item.library, item.co_load};
        expect_valid_snapshot(target);
    }
}

void
expect_empty_linker_registry(const char* name, bool shared_page)
{
    const fs::path path = asset_path(name);
    std::ifstream  stream{path, std::ios::binary};
    Elf64_Ehdr     header = {};
    stream.read(reinterpret_cast<char*>(&header), sizeof(header));
    ASSERT_TRUE(stream.good());
    stream.seekg(header.e_phoff);
    auto phdrs = std::vector<Elf64_Phdr>(header.e_phnum);
    for(auto& phdr : phdrs)
    {
        stream.read(reinterpret_cast<char*>(&phdr), sizeof(phdr));
        ASSERT_TRUE(stream.good());
    }
    if(!shared_page)
    {
        ASSERT_EQ(phdrs.front().p_type, PT_LOAD);
        ASSERT_NE(phdrs.front().p_offset, 0);
    }
    else
    {
        bool found = false;
        for(size_t i = 0; i < phdrs.size(); ++i)
            for(size_t j = i + 1; j < phdrs.size(); ++j)
                found |= phdrs[i].p_type == PT_LOAD && phdrs[j].p_type == PT_LOAD &&
                         (phdrs[i].p_offset >> 12) == (phdrs[j].p_offset >> 12) &&
                         (phdrs[i].p_vaddr >> 12) != (phdrs[j].p_vaddr >> 12);
        ASSERT_TRUE(found);
    }
    target_fixture target{"rcot-test-dlopen-fixture", {}, path.filename().string()};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    EXPECT_TRUE(snapshot(session.get()).empty());
}

TEST(codeobj_reader, discovers_registries_with_special_linker_layouts)
{
    expect_empty_linker_registry("librcot-test-offset-registry.so", false);
    expect_empty_linker_registry("librcot-test-packed-registry.so", true);
}

TEST(codeobj_reader, non_registry_symbols_are_not_discovered)
{
    target_fixture function{"rcot-test-function-fixture"};
    target_fixture undefined{"rcot-test-dlopen-fixture", {}, "librcot-test-undef-registry.so"};
    for(auto* target : {&function, &undefined})
    {
        auto session = open_session(target->pid());
        ASSERT_NE(session, nullptr);
        std::vector<record> records;
        EXPECT_EQ(snapshot_status(session.get(), records), RCOT_NOT_FOUND) << rcot_last_error();
        EXPECT_TRUE(records.empty());
    }
}

TEST(codeobj_reader, zero_magic_with_nonzero_sequence_is_inactive)
{
    target_fixture target{"rcot-test-dlopen-fixture",
                          {},
                          "librcot-test-registry.so",
                          "librcot-test-zero-registry.so"};
    ASSERT_EQ(target.command("inactive_seq"), "42");
    auto session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    const auto records = snapshot(session.get());
    ASSERT_EQ(records.size(), size_t{2});
    for(const auto& value : records)
        expect_valid_record(value, target.file_path());
}

TEST(codeobj_reader, registry_in_anonymous_bss_is_discovered)
{
    target_fixture target{"rcot-test-bss-fixture"};
    ASSERT_EQ(target.command("registry_is_anonymous"), "YES");
    expect_valid_snapshot(target);
}

TEST(codeobj_reader, missing_registry_has_clear_error_at_snapshot)
{
    target_fixture target{"rcot-test-no-registry-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    std::vector<record> records;
    EXPECT_EQ(snapshot_status(session.get(), records), RCOT_NOT_FOUND);
    const std::string error = rcot_last_error();
    EXPECT_NE(error.find("no code-object data"), std::string::npos) << error;
    EXPECT_NE(error.find("no fallback"), std::string::npos) << error;
}

TEST(codeobj_reader, zero_magic_with_nonzero_fields_is_corrupt)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    ASSERT_EQ(target.command("zero_magic"), "OK");
    std::vector<record> records;
    EXPECT_EQ(snapshot_status(session.get(), records), RCOT_ERROR);
    const std::string error = rcot_last_error();
    EXPECT_NE(error.find("magic=0x0"), std::string::npos) << error;
    EXPECT_NE(error.find("version=1"), std::string::npos) << error;
}

TEST(codeobj_reader, malformed_registries_fail_without_crashing)
{
    for(const char* kind : {"bad_magic",
                            "bad_version",
                            "huge_count",
                            "bad_capacity",
                            "null_entries",
                            "null_uri",
                            "truncated",
                            "long_uri"})
    {
        target_fixture target{"rcot-test-fixture"};
        auto           session = open_session(target.pid());
        ASSERT_NE(session, nullptr) << kind;
        ASSERT_EQ(target.command(kind), "OK") << kind;
        const auto callback = [](const rcot_code_object_t*, void*) {
            ADD_FAILURE() << "callback for malformed registry";
        };
        EXPECT_NE(rcot_snapshot(session.get(), callback, nullptr), RCOT_OK) << kind;
        EXPECT_NE(std::string{rcot_last_error()}.find("pid"), std::string::npos) << kind;
    }
}

TEST(codeobj_reader, malformed_mapped_elf_does_not_crash_discovery)
{
    auto           malformed = make_malformed_elf();
    target_fixture target{"rcot-test-fixture", malformed.path().string()};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    const auto records = snapshot(session.get());
    ASSERT_EQ(records.size(), size_t{2});
}

TEST(codeobj_reader, permission_denied_names_supported_fixes)
{
    if(has_cap_sys_ptrace()) GTEST_SKIP() << "CAP_SYS_PTRACE makes denial impossible to exercise";
    target_fixture target{"rcot-test-fixture"};
    ASSERT_EQ(target.command("deny_access"), "OK");
    rcot_session_t* raw    = nullptr;
    const int       status = rcot_open(target.pid(), &raw);
    session_ptr     unexpected{raw};
    EXPECT_EQ(status, RCOT_PERMISSION_DENIED);
    if(status == RCOT_OK)
    {
        FAIL() << "non-dumpable child unexpectedly allowed access";
        return;
    }
    EXPECT_EQ(raw, nullptr);
    const std::string error = rcot_last_error();
    EXPECT_NE(error.find("no code-object data"), std::string::npos) << error;
    EXPECT_NE(error.find("launch mode"), std::string::npos) << error;
    EXPECT_NE(error.find("CAP_SYS_PTRACE"), std::string::npos) << error;
    EXPECT_NE(error.find("PR_SET_PTRACER"), std::string::npos) << error;
}

uint64_t        mixed_header_address = 0;
target_fixture* mixed_header_target  = nullptr;
}  // namespace

extern "C" __attribute__((visibility("default"))) ssize_t
process_vm_readv(pid_t               pid,
                 const struct iovec* local,
                 unsigned long       local_count,
                 const struct iovec* remote,
                 unsigned long       remote_count,
                 unsigned long       flags)
{
    using readv_fn             = ssize_t (*)(pid_t,
                                 const struct iovec*,
                                 unsigned long,
                                 const struct iovec*,
                                 unsigned long,
                                 unsigned long);
    static const readv_fn real = []() {
        void*    symbol = ::dlsym(RTLD_NEXT, "process_vm_readv");
        readv_fn fn     = nullptr;
        static_assert(sizeof(fn) == sizeof(symbol), "function pointer size");
        std::memcpy(&fn, &symbol, sizeof(fn));
        return fn;
    }();
    if(real == nullptr)
    {
        errno = ENOSYS;
        return -1;
    }

    if(mixed_header_target != nullptr && remote != nullptr && local_count == 1 &&
       remote_count == 1 && remote[0].iov_len == sizeof(amd_code_object_registry_v1))
    {
        const auto address = reinterpret_cast<uint64_t>(remote[0].iov_base);
        if(address != mixed_header_address)
            return real(pid, local, local_count, remote, remote_count, flags);
        auto*      target = std::exchange(mixed_header_target, nullptr);
        uint8_t    header[sizeof(amd_code_object_registry_v1)];
        const auto read_part = [&](size_t offset, size_t size) {
            iovec local_part  = {header + offset, size};
            iovec remote_part = {reinterpret_cast<void*>(address + offset), size};
            return real(pid, &local_part, 1, &remote_part, 1, 0);
        };
        const ssize_t prefix = read_part(0, offsetof(amd_code_object_registry_v1, seq));
        if(prefix != static_cast<ssize_t>(offsetof(amd_code_object_registry_v1, seq)))
            return prefix;
        if(target->command("extend") != "OK")
        {
            errno = EIO;
            return -1;
        }
        const ssize_t suffix =
            read_part(offsetof(amd_code_object_registry_v1, seq),
                      sizeof(header) - offsetof(amd_code_object_registry_v1, seq));
        if(suffix !=
           static_cast<ssize_t>(sizeof(header) - offsetof(amd_code_object_registry_v1, seq)))
            return suffix;
        std::memcpy(local[0].iov_base, header, sizeof(header));
        return sizeof(header);
    }
    return real(pid, local, local_count, remote, remote_count, flags);
}

namespace
{
TEST(codeobj_reader, seqlock_snapshots_match_published_history)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    ASSERT_EQ(target.command("churn_start 8 100"), "OK");

    auto states = std::vector<std::string>{};
    for(unsigned i = 0; i < 200; ++i)
    {
        const auto records = snapshot(session.get());
        ASSERT_FALSE(records.empty());
        states.push_back(state_of(records));
        EXPECT_EQ(target.command("verify " + states.back()), "YES") << states.back();
        for(const auto& value : records)
            expect_valid_record(value, target.file_path());
    }
    ASSERT_EQ(target.command("churn_stop"), "OK");
    const std::unordered_set<std::string> unique_states{states.begin(), states.end()};
    EXPECT_GT(unique_states.size(), size_t{10});
}

TEST(codeobj_reader, many_entries_under_churn)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    ASSERT_EQ(target.command("grow 2000"), "OK");
    ASSERT_EQ(target.command("churn_start 1 10000"), "OK");

    auto states = std::vector<std::string>{};
    for(unsigned i = 0; i < 10; ++i)
    {
        const auto records = snapshot(session.get());
        ASSERT_FALSE(records.empty());
        for(const auto& value : records)
            expect_valid_record(value, target.file_path());
        states.push_back(state_of(records));
    }
    ASSERT_EQ(target.command("churn_stop"), "OK");
    for(const auto& state : states)
        EXPECT_EQ(target.command("verify " + state), "YES") << state;
}

TEST(codeobj_reader, mixed_header_stride_is_rejected)
{
    target_fixture target{"rcot-test-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    mixed_header_address = std::stoull(target.command("registry_address"), nullptr, 16);
    mixed_header_target  = &target;
    std::vector<record> records;
    const int           status = snapshot_status(session.get(), records);
    mixed_header_target        = nullptr;
    mixed_header_address       = 0;
    ASSERT_EQ(status, RCOT_OK) << rcot_last_error();
    ASSERT_EQ(records.size(), size_t{2});
    for(const auto& value : records)
        expect_valid_record(value, target.file_path());
}

TEST(codeobj_reader, concurrent_initialization_never_uses_the_wrong_stride)
{
    target_fixture target{"rcot-test-page-fixture"};
    auto           session = open_session(target.pid());
    ASSERT_NE(session, nullptr);
    ASSERT_EQ(target.command("init_churn_start 1"), "OK");

    unsigned valid_snapshots = 0;
    for(unsigned i = 0; i < 2000; ++i)
    {
        std::vector<record> records;
        const int           status = snapshot_status(session.get(), records);
        if(status == RCOT_NOT_FOUND) continue;
        ASSERT_EQ(status, RCOT_OK) << rcot_last_error();
        ASSERT_EQ(records.size(), size_t{2});
        for(const auto& value : records)
            expect_valid_record(value, target.file_path());
        ++valid_snapshots;
    }
    ASSERT_EQ(target.command("churn_stop"), "OK");
    EXPECT_GT(valid_snapshots, 10u);
}

TEST(codeobj_reader, repeated_attach_detach_cycles)
{
    target_fixture target{"rcot-test-fixture"};
    for(unsigned i = 0; i < 200; ++i)
    {
        rcot_session_t* raw = nullptr;
        ASSERT_EQ(rcot_open(target.pid(), &raw), RCOT_OK) << i << ' ' << rcot_last_error();
        session_ptr         session{raw};
        std::vector<record> records;
        ASSERT_EQ(snapshot_status(session.get(), records), RCOT_OK)
            << i << ' ' << rcot_last_error();
        ASSERT_EQ(records.size(), size_t{2}) << i;
    }
}
}  // namespace
