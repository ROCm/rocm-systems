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
void
expect_end(const rcmf_object_t& object, uint64_t watermark, uint64_t gaps = 0)
{
    EXPECT_EQ(object.type, RCMF_EVENT_SNAPSHOT_END);
    EXPECT_EQ(object.sequence, watermark);
    EXPECT_EQ(object.archive_gap_count, gaps);
    EXPECT_EQ(object.snapshot_complete, gaps == 0 ? 1u : 0u);
    EXPECT_EQ(object.memfd, -1);
}

TEST(rcmf_protocol, frozen_layout_and_values)
{
    EXPECT_EQ(RCMF_WIRE_MAGIC, 0x464d4352u);
    EXPECT_EQ(RCMF_WIRE_VERSION, 1u);
    EXPECT_EQ(sizeof(rcmf_wire_header), 24u);
    EXPECT_EQ(offsetof(rcmf_wire_header, sequence), 8u);
    EXPECT_EQ(offsetof(rcmf_wire_header, payload_size), 16u);
    EXPECT_EQ(offsetof(rcmf_wire_header, reserved), 20u);
    EXPECT_EQ(sizeof(rcmf_wire_hello), 24u);
    EXPECT_EQ(sizeof(rcmf_wire_watermark), 16u);
    EXPECT_EQ(sizeof(rcmf_wire_unload), 16u);
    EXPECT_EQ(sizeof(rcmf_wire_gap), 16u);
    EXPECT_EQ(sizeof(rcmf_wire_object), 88u);
    EXPECT_EQ(RCMF_WIRE_HELLO, 1u);
    EXPECT_EQ(RCMF_WIRE_SNAPSHOT_BEGIN, 2u);
    EXPECT_EQ(RCMF_WIRE_OBJECT, 3u);
    EXPECT_EQ(RCMF_WIRE_SNAPSHOT_END, 4u);
    EXPECT_EQ(RCMF_WIRE_UNLOAD, 5u);
    EXPECT_EQ(RCMF_WIRE_ERROR, 6u);
    EXPECT_EQ(RCMF_WIRE_GAP, 7u);
    EXPECT_EQ(RCMF_WIRE_FLAG_RAW_ISA, 1u);
    EXPECT_EQ(RCMF_WIRE_FLAG_REWRITTEN, 2u);
    EXPECT_EQ(RCMF_WIRE_FLAG_NO_BYTES, 4u);
    EXPECT_EQ(RCMF_WIRE_FLAG_URI_OMITTED, 8u);
    EXPECT_EQ(RCMF_WIRE_GAP_ARCHIVE, 1u);
    EXPECT_EQ(RCMF_WIRE_GAP_DELIVERY, 2u);
    EXPECT_EQ(RCMF_WIRE_GAP_COLLISION, 3u);
    EXPECT_EQ(RCMF_WIRE_GAP_URI, 4u);
    EXPECT_EQ(RCMF_MAX_URI_SIZE, 64u * 1024u);
    EXPECT_EQ(RCMF_MAX_URI_SIZE, RCMF_WIRE_MAX_URI_SIZE);
}

TEST(rcmf, hello_and_snapshot)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    auto       session = open_ok(target.pid());
    const auto object  = read_ok(session.get());
    expect_object(object, 1);
    expect_blob(object.memfd);
    expect_end(read_ok(session.get()), 1);
}

TEST(rcmf, socket_name_uses_frozen_format)
{
    publisher_fixture target;
    const std::string prefix = "pid-" + std::to_string(target.pid()) + "-";
    unsigned          count  = 0;
    for(const auto& entry : fs::directory_iterator{target.directory()})
    {
        const std::string name = entry.path().filename();
        ASSERT_EQ(name.compare(0, prefix.size(), prefix), 0);
        ASSERT_EQ(name.size(), prefix.size() + 32 + 5);
        EXPECT_EQ(name.substr(name.size() - 5), ".sock");
        const auto hex = name.substr(prefix.size(), 32);
        EXPECT_EQ(hex.find_first_not_of("0123456789abcdef"), std::string::npos);
        ++count;
    }
    EXPECT_EQ(count, 1u);
}

TEST(rcmf, atomic_snapshot_then_live_load_and_unload)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 2"), "OK");
    auto session = open_ok(target.pid());
    ASSERT_EQ(target.command("unload 2 5000"), "OK");
    const auto object = read_ok(session.get());
    expect_object(object, 2);
    expect_end(read_ok(session.get()), 1);
    const auto unload = read_ok(session.get());
    EXPECT_EQ(unload.type, RCMF_EVENT_UNLOAD);
    EXPECT_EQ(unload.state, RCMF_STATE_UNLOADED);
    EXPECT_EQ(unload.unload_ns, 5000u);
    EXPECT_EQ(unload.memfd, object.memfd);
    ASSERT_EQ(target.command("load 3"), "OK");
    expect_object(read_ok(session.get()), 3);
}

TEST(rcmf, duplicate_hashes_share_fd_and_sealed_bytes_are_immutable)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    ASSERT_EQ(target.command("load 2"), "OK");
    auto       session = open_ok(target.pid());
    const auto first   = read_ok(session.get());
    const auto second  = read_ok(session.get());
    EXPECT_EQ(first.memfd, second.memfd);
    expect_blob(first.memfd);
    const int seals = ::fcntl(first.memfd, F_GET_SEALS);
    ASSERT_GE(seals, 0);
    EXPECT_EQ(seals & (F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL),
              F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL);
    expect_end(read_ok(session.get()), 2);
}

TEST(rcmf, hash_mismatch_returns_no_bytes)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    ASSERT_EQ(target.command("bad_hash 4"), "OK");
    rcmf_object_t object = {};
    EXPECT_EQ(read_status(session.get(), object), RCMF_NO_BYTES);
    EXPECT_EQ(object.load_id, 4u);
    EXPECT_EQ(object.memfd, -1);
}

TEST(rcmf, long_uri_is_omitted_with_sticky_gap)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    ASSERT_EQ(target.command("long_uri 5"), "OK");
    const auto object = read_ok(session.get());
    EXPECT_EQ(object.load_id, 5u);
    EXPECT_EQ(object.flags & RCMF_FLAG_URI_OMITTED, RCMF_FLAG_URI_OMITTED);
    EXPECT_EQ(object.uri_size, 0u);
    EXPECT_STREQ(object.uri, "");
    expect_blob(object.memfd);
    const auto gap = read_ok(session.get());
    EXPECT_EQ(gap.type, RCMF_EVENT_GAP);
    EXPECT_EQ(gap.state, RCMF_WIRE_GAP_URI);
    EXPECT_EQ(gap.archive_gap_count, 1u);
}

TEST(rcmf, no_bytes_uses_empty_placeholder_and_retains_metadata)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    ASSERT_EQ(target.command("no_bytes 4"), "OK");
    rcmf_object_t object = {};
    EXPECT_EQ(read_status(session.get(), object), RCMF_NO_BYTES);
    EXPECT_EQ(object.load_id, 4u);
    EXPECT_EQ(object.flags & RCMF_FLAG_NO_BYTES, RCMF_FLAG_NO_BYTES);
    EXPECT_EQ(object.memfd, -1);
    const auto gap = read_ok(session.get());
    EXPECT_EQ(gap.type, RCMF_EVENT_GAP);
    EXPECT_EQ(gap.state, RCMF_WIRE_GAP_ARCHIVE);
    ASSERT_EQ(target.command("unload 4 5000"), "OK");
    const auto unload = read_ok(session.get());
    EXPECT_EQ(unload.type, RCMF_EVENT_UNLOAD);
    EXPECT_EQ(unload.state, RCMF_STATE_UNLOADED);
    EXPECT_EQ(unload.memfd, -1);
}

TEST(rcmf, late_attach_after_unload_uses_archived_state)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    ASSERT_EQ(target.command("unload 1 4000"), "OK");
    auto       session = open_ok(target.pid());
    const auto object  = read_ok(session.get());
    expect_object(object, 1, RCMF_STATE_UNLOADED);
    EXPECT_EQ(object.unload_ns, 4000u);
    expect_blob(object.memfd);
    expect_end(read_ok(session.get()), 2);
}

TEST(rcmf, received_fd_survives_transport_eof_until_close)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    auto       session = open_ok(target.pid());
    const auto object  = read_ok(session.get());
    expect_end(read_ok(session.get()), 1);
    ASSERT_EQ(target.exit_target(), 0);
    rcmf_object_t eof = {};
    EXPECT_EQ(read_status(session.get(), eof), RCMF_EOF);
    EXPECT_EQ(read_status(session.get(), eof), RCMF_EOF);
    expect_blob(object.memfd);
    session.reset();
    std::vector<uint8_t> bytes(256);
    EXPECT_EQ(::pread(object.memfd, bytes.data(), bytes.size(), 0), -1);
    EXPECT_EQ(errno, EBADF);
}

TEST(rcmf, target_exit_before_attach_is_not_found)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    const pid_t pid = target.pid();
    ASSERT_EQ(target.exit_target(), 0);
    rcmf_session_t* raw = nullptr;
    EXPECT_EQ(rcmf_open(pid, &raw), RCMF_NOT_FOUND);
    EXPECT_EQ(raw, nullptr);
}

TEST(rcmf, reconnect_deduplicates_and_merges_unload)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    auto first = open_ok(target.pid());
    expect_object(read_ok(first.get()), 1);
    expect_end(read_ok(first.get()), 1);
    first.reset();
    ASSERT_EQ(target.command("drop"), "OK");
    auto second = open_ok(target.pid());
    expect_end(read_ok(second.get()), 1);
    ASSERT_EQ(target.command("unload 1 6000"), "OK");
    ASSERT_EQ(target.command("load 2"), "OK");
    expect_object(read_ok(second.get()), 2);
}

TEST(rcmf, sticky_gap_is_in_every_snapshot)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("gap"), "OK");
    auto session = open_ok(target.pid());
    auto gap     = read_ok(session.get());
    EXPECT_EQ(gap.type, RCMF_EVENT_GAP);
    EXPECT_EQ(gap.state, RCMF_WIRE_GAP_ARCHIVE);
    EXPECT_EQ(gap.archive_gap_count, 1u);
    expect_end(read_ok(session.get()), 1, 1);
    session.reset();
    ASSERT_EQ(target.command("drop"), "OK");
    session = open_ok(target.pid());
    EXPECT_EQ(read_ok(session.get()).type, RCMF_EVENT_GAP);
    expect_end(read_ok(session.get()), 1, 1);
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
    rcmf_session_t* raw = nullptr;
    EXPECT_EQ(rcmf_open(0, &raw), RCMF_INVALID_ARGUMENT);
    EXPECT_EQ(rcmf_open(1, nullptr), RCMF_INVALID_ARGUMENT);
    rcmf_close(nullptr);
    EXPECT_NE(rcmf_last_error(), nullptr);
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
    EXPECT_EQ(gap.state, RCMF_WIRE_GAP_COLLISION);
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
        8);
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
        const uint64_t expected = size == 64   ? 0xf7c67301db6713f0ull
                                  : size == 80 ? 0xbabc069ffd7e24b3ull
                                               : 0x0ba25dfd6e891fcfull;
        EXPECT_EQ(xxh64(bytes.data(), bytes.size()), expected) << size;
    }
}
}  // namespace
