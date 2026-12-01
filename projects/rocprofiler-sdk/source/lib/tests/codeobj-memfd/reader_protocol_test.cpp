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

#include "test_common.hpp"

#include <sys/mman.h>

#include <chrono>

namespace
{
file_descriptor
make_compare_blob(const std::string& bytes)
{
    file_descriptor fd{::memfd_create("rcmf-compare", MFD_CLOEXEC)};
    if(!fd.is_open()) throw std::runtime_error("compare memfd_create failed");
    write_all(fd.get(), bytes);
    return fd;
}

struct scoped_xdg_runtime_dir
{
    scoped_xdg_runtime_dir()
    {
        const char* current = ::getenv("XDG_RUNTIME_DIR");
        existed             = current != nullptr;
        if(existed) value = current;
    }
    ~scoped_xdg_runtime_dir()
    {
        if(existed)
            (void) ::setenv("XDG_RUNTIME_DIR", value.c_str(), 1);
        else
            (void) ::unsetenv("XDG_RUNTIME_DIR");
    }
    bool        existed = false;
    std::string value;
};

TEST(rcmf, sticky_gap_is_in_every_snapshot)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("gap"), "OK");
    auto session = open_ok(target.pid());
    auto gap     = read_ok(session.get());
    EXPECT_EQ(gap.type, RCMF_EVENT_GAP);
    EXPECT_EQ(gap.state, RCMF_GAP_ARCHIVE);
    EXPECT_EQ(gap.archive_gap_count, 1u);
    expect_end(read_ok(session.get()), 1, 1);
    session.reset();
    ASSERT_EQ(target.command("drop"), "OK");
    session = open_ok(target.pid());
    EXPECT_EQ(read_ok(session.get()).type, RCMF_EVENT_GAP);
    expect_end(read_ok(session.get()), 1, 1);
}

TEST(rcmf, delivery_gap_may_have_zero_archive_gaps)
{
    publisher_fixture target{"delivery_gap"};
    auto              session = open_ok(target.pid());
    expect_object(read_ok(session.get()), 1);
    expect_end(read_ok(session.get()), 1);
    const auto gap = read_ok(session.get());
    EXPECT_EQ(gap.type, RCMF_EVENT_GAP);
    EXPECT_EQ(gap.state, RCMF_GAP_DELIVERY);
    EXPECT_EQ(gap.archive_gap_count, 0u);
    EXPECT_STREQ(gap.uri, "delivery");
}

TEST(rcmf, queue_overflow_disconnects_but_preserves_archive)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    ASSERT_EQ(target.command("pause"), "OK");
    for(unsigned i = 0; i < 1025; ++i)
        ASSERT_EQ(target.command("gap"), "OK") << i;
    unsigned delivered = 0;
    int      status    = RCMF_OK;
    while(delivered < 1025)
    {
        rcmf_object_t object = {};
        status               = read_status(session.get(), object);
        if(status != RCMF_OK) break;
        EXPECT_EQ(object.type, RCMF_EVENT_GAP);
        ++delivered;
    }
    EXPECT_EQ(status, RCMF_EOF);
    EXPECT_EQ(delivered, 1024u);
    session.reset();
    ASSERT_EQ(target.command("drop"), "OK");
    session = open_ok(target.pid());
    EXPECT_EQ(read_ok(session.get()).type, RCMF_EVENT_GAP);
    expect_end(read_ok(session.get()), 1025, 1025);
}

TEST(rcmf, malformed_magic_and_version_are_fatal)
{
    for(const char* fault : {"magic", "version", "reserved"})
    {
        publisher_fixture target{fault};
        rcmf_session_t*   raw = nullptr;
        EXPECT_EQ(rcmf_open(target.pid(), &raw), RCMF_ERROR) << fault;
        EXPECT_EQ(raw, nullptr);
    }
}

TEST(rcmf, malformed_length_truncation_and_uri_cap_are_fatal)
{
    for(const char* fault : {"length", "truncated", "uri_cap"})
    {
        publisher_fixture target{fault};
        auto              session = open_ok(target.pid());
        rcmf_object_t     object  = {};
        EXPECT_EQ(read_status(session.get(), object), RCMF_ERROR) << fault;
    }
}

TEST(rcmf, missing_and_extra_descriptors_are_rejected)
{
    for(const char* fault : {"missing_fd", "extra_fd"})
    {
        publisher_fixture target{fault};
        auto              session = open_ok(target.pid());
        rcmf_object_t     object  = {};
        EXPECT_EQ(read_status(session.get(), object), RCMF_ERROR) << fault;
    }
}

TEST(rcmf, protocol_errors_poison_subsequent_reads)
{
    for(const char* fault : {"wire_error", "object_before", "unload_snapshot"})
    {
        publisher_fixture target{fault};
        auto              session = open_ok(target.pid());
        expect_poisoned_error(session.get());
    }
    for(const char* fault : {"watermark_mismatch", "gap_count_mismatch", "fd_non_object"})
    {
        publisher_fixture target{fault};
        auto              session = open_ok(target.pid());
        expect_object(read_ok(session.get()), 1);
        expect_poisoned_error(session.get());
    }
    for(const char* fault : {"nul_gap", "load_id_zero"})
    {
        publisher_fixture target{fault};
        auto              session = open_ok(target.pid());
        expect_object(read_ok(session.get()), 1);
        expect_end(read_ok(session.get()), 1);
        expect_poisoned_error(session.get());
    }
    publisher_fixture target{"nonmonotonic"};
    auto              session = open_ok(target.pid());
    expect_object(read_ok(session.get()), 1);
    expect_end(read_ok(session.get()), 1);
    EXPECT_EQ(read_ok(session.get()).type, RCMF_EVENT_GAP);
    expect_poisoned_error(session.get());
}

TEST(rcmf, peer_mismatch_is_permission_denied)
{
    publisher_fixture target{{}, true};
    rcmf_session_t*   raw = nullptr;
    EXPECT_EQ(rcmf_open(target.requested_pid(), &raw), RCMF_PERMISSION_DENIED) << rcmf_last_error();
    EXPECT_EQ(raw, nullptr);
}

TEST(rcmf, unsafe_socket_roots_are_rejected)
{
    publisher_fixture target;
    ASSERT_EQ(::chmod(target.directory().c_str(), 0755), 0);
    rcmf_session_t* raw = nullptr;
    EXPECT_EQ(rcmf_open(target.pid(), &raw), RCMF_PERMISSION_DENIED);
    target.make_symlink_root();
    EXPECT_EQ(rcmf_open(target.pid(), &raw), RCMF_PERMISSION_DENIED);
}

TEST(rcmf, socket_mode_empty_environment_and_overlong_root_are_checked)
{
    scoped_xdg_runtime_dir restore_xdg;
    publisher_fixture      target;
    for(const auto& entry : fs::directory_iterator{target.directory()})
        ASSERT_EQ(::chmod(entry.path().c_str(), 0644), 0);
    rcmf_session_t* raw = nullptr;
    EXPECT_EQ(rcmf_open(target.pid(), &raw), RCMF_PERMISSION_DENIED);

    const fs::path xdg      = target.directory() / "xdg";
    const fs::path fallback = xdg / ("rocm-codeobj-v1-" + std::to_string(::getuid()));
    ASSERT_EQ(::mkdir(xdg.c_str(), 0700), 0);
    ASSERT_EQ(::mkdir(fallback.c_str(), 0700), 0);
    ASSERT_EQ(::setenv("ROCM_CODEOBJ_SOCKET_DIR", "", 1), 0);
    ASSERT_EQ(::setenv("XDG_RUNTIME_DIR", xdg.c_str(), 1), 0);
    EXPECT_EQ(rcmf_open(0x7ffffff0, &raw), RCMF_NOT_FOUND) << rcmf_last_error();

    const std::string overlong(5000, 'x');
    ASSERT_EQ(::setenv("ROCM_CODEOBJ_SOCKET_DIR", overlong.c_str(), 1), 0);
    EXPECT_EQ(rcmf_open(1, &raw), RCMF_ERROR);
}

TEST(rcmf, timeout_and_size_first_abi_validation)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    rcmf_object_t object = {};
    EXPECT_EQ(read_status(session.get(), object, 0), RCMF_TIMEOUT);
    EXPECT_EQ(rcmf_read(session.get(), &object, -2), RCMF_INVALID_ARGUMENT);
    EXPECT_EQ(rcmf_read(session.get(), &object, 0), RCMF_TIMEOUT);
    object.size = 0;
    EXPECT_EQ(rcmf_read(session.get(), &object, 0), RCMF_INVALID_ARGUMENT);
    ASSERT_EQ(target.command("load 1"), "OK");
    struct padded_object
    {
        rcmf_object_t object;
        uint64_t      trailing;
    } padded           = {};
    padded.object.size = sizeof(padded);
    padded.trailing    = 0x0123456789abcdefull;
    EXPECT_EQ(rcmf_read(session.get(), &padded.object, 1000), RCMF_OK);
    EXPECT_EQ(padded.object.type, RCMF_EVENT_OBJECT);
    EXPECT_EQ(padded.object.reserved, 0u);
    EXPECT_EQ(padded.trailing, 0x0123456789abcdefull);
    rcmf_session_t* raw = nullptr;
    EXPECT_EQ(rcmf_open(0, &raw), RCMF_INVALID_ARGUMENT);
    EXPECT_EQ(rcmf_open(1, nullptr), RCMF_INVALID_ARGUMENT);
    EXPECT_EQ(rcmf_reconnect(nullptr), RCMF_INVALID_ARGUMENT);
    rcmf_close(nullptr);
    EXPECT_STREQ(rcmf_last_error(), "");
}

TEST(rcmf, shutdown_and_reinit_retain_archive_and_session)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    auto session = open_ok(target.pid());
    expect_object(read_ok(session.get()), 1);
    expect_end(read_ok(session.get()), 1);
    ASSERT_EQ(target.command("shutdown"), "OK");
    const auto unload = read_ok(session.get());
    EXPECT_EQ(unload.type, RCMF_EVENT_UNLOAD);
    EXPECT_EQ(unload.state, RCMF_STATE_UNLOADED);
    EXPECT_EQ(unload.unload_ns, 9000u);
    ASSERT_EQ(target.command("reinit"), "OK");
    ASSERT_EQ(target.command("load 2"), "OK");
    expect_object(read_ok(session.get()), 2);
}

TEST(rcmf, hash_collision_is_no_bytes_and_sticky_gap)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("collision 1"), "OK");
    auto session = open_ok(target.pid());
    expect_object(read_ok(session.get()), 1);
    expect_end(read_ok(session.get()), 1);
    ASSERT_EQ(target.command("collision 2"), "OK");
    rcmf_object_t object = {};
    EXPECT_EQ(read_status(session.get(), object), RCMF_NO_BYTES);
    EXPECT_EQ(object.flags & RCMF_FLAG_NO_BYTES, RCMF_FLAG_NO_BYTES);
    EXPECT_EQ(object.memfd, -1);
    const auto gap = read_ok(session.get());
    EXPECT_EQ(gap.type, RCMF_EVENT_GAP);
    EXPECT_EQ(gap.state, RCMF_GAP_COLLISION);
    ASSERT_EQ(target.command("unload 2 6000"), "OK");
    const auto unload = read_ok(session.get());
    EXPECT_EQ(unload.type, RCMF_EVENT_UNLOAD);
    EXPECT_EQ(unload.load_id, 2u);
    EXPECT_EQ(unload.memfd, -1);
}

TEST(rcmf, sequence_is_64_bit)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    ASSERT_EQ(target.command("high_seq"), "OK");
    ASSERT_EQ(target.command("load 9"), "OK");
    const auto object = read_ok(session.get());
    expect_object(object, 9);
    EXPECT_EQ(object.sequence, (uint64_t{1} << 32) + 1);
}

TEST(rcmf, forked_child_does_not_take_over_publication)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    ASSERT_EQ(target.command("fork"), "OK");
    ASSERT_EQ(target.command("load 2"), "OK");
    expect_object(read_ok(session.get()), 2);
}

TEST(rcmf, handshake_progress_is_bounded)
{
    publisher_fixture target{"stall"};
    rcmf_session_t*   raw   = nullptr;
    const auto        start = std::chrono::steady_clock::now();
    EXPECT_EQ(rcmf_open(target.pid(), &raw), RCMF_ERROR);
    EXPECT_LT(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start)
            .count(),
        10);
}

TEST(verify, compare_blobs_identical)
{
    const std::string bytes(32, 'a');
    auto              first  = make_compare_blob(bytes);
    auto              second = make_compare_blob(bytes);
    EXPECT_EQ(rocprofiler::codeobj::memfd::compare_blobs(first.get(), second.get(), bytes.size()),
              1);
}

TEST(verify, compare_blobs_same_size_different_bytes)
{
    auto first  = make_compare_blob(std::string(32, 'a'));
    auto second = make_compare_blob(std::string(32, 'b'));
    EXPECT_EQ(rocprofiler::codeobj::memfd::compare_blobs(first.get(), second.get(), 32), 0);
}

TEST(verify, compare_blobs_different_sizes)
{
    auto first  = make_compare_blob(std::string(32, 'a'));
    auto second = make_compare_blob(std::string(31, 'a'));
    EXPECT_EQ(rocprofiler::codeobj::memfd::compare_blobs(first.get(), second.get(), 32), 0);
}

TEST(xxh64, published_vectors)
{
    EXPECT_EQ(xxh64("", 0), 0xef46db3751d8e999ull);
    EXPECT_EQ(xxh64("a", 1), 0xd24ec4f1a98c6e5bull);
    EXPECT_EQ(xxh64("abc", 3), 0x44bc2cf5ad770999ull);
    EXPECT_EQ(xxh64(nullptr, 0), 0xef46db3751d8e999ull);
    for(unsigned size : {64u, 80u, 129u})
    {
        std::vector<uint8_t> bytes(size);
        for(size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = static_cast<uint8_t>(i);
        uint64_t expected = 0;
        if(size == 64)
            expected = 0xf7c67301db6713f0ull;
        else if(size == 80)
            expected = 0xbabc069ffd7e24b3ull;
        else
            expected = 0x0ba25dfd6e891fcfull;
        EXPECT_EQ(xxh64(bytes.data(), bytes.size()), expected) << size;
    }
}
}  // namespace
