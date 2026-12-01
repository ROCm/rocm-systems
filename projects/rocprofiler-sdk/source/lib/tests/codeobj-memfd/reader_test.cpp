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

void
expect_poisoned_error(rcmf_session_t* session)
{
    rcmf_object_t object = {};
    EXPECT_EQ(read_status(session, object), RCMF_ERROR) << rcmf_last_error();
    EXPECT_EQ(read_status(session, object), RCMF_ERROR) << rcmf_last_error();
}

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
    EXPECT_EQ(object.flags & RCMF_FLAG_NO_BYTES, RCMF_FLAG_NO_BYTES);
    EXPECT_EQ(object.memfd, -1);
    ASSERT_EQ(target.command("unload 4 5000"), "OK");
    const auto unload = read_ok(session.get());
    EXPECT_EQ(unload.type, RCMF_EVENT_UNLOAD);
    EXPECT_EQ(unload.load_id, 4u);
    EXPECT_EQ(unload.memfd, -1);
}

TEST(rcmf, client_detected_bad_fds_set_no_bytes_and_allow_unload)
{
    for(const char* action : {"unsealed", "wrong_size"})
    {
        publisher_fixture target{action};
        auto              session = open_ok(target.pid());
        expect_end(read_ok(session.get()), 0);
        ASSERT_EQ(target.command(std::string{action} + " 4"), "OK");
        rcmf_object_t object = {};
        EXPECT_EQ(read_status(session.get(), object), RCMF_NO_BYTES) << action;
        EXPECT_EQ(object.flags & RCMF_FLAG_NO_BYTES, RCMF_FLAG_NO_BYTES);
        EXPECT_EQ(object.memfd, -1);
        ASSERT_EQ(target.command("unload 4 5000"), "OK");
        const auto unload = read_ok(session.get());
        EXPECT_EQ(unload.type, RCMF_EVENT_UNLOAD);
        EXPECT_EQ(unload.memfd, -1);
    }
}

TEST(rcmf, reconnect_skips_unchanged_client_no_bytes)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    ASSERT_EQ(target.command("bad_hash 4"), "OK");
    rcmf_object_t object = {};
    EXPECT_EQ(read_status(session.get(), object), RCMF_NO_BYTES);
    ASSERT_EQ(target.command("drop"), "OK");
    reconnect_ok(session.get());
    expect_end(read_ok(session.get()), 1);
}

TEST(rcmf, reconnect_no_bytes_unload_transition_returns_unload)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    ASSERT_EQ(target.command("bad_hash 4"), "OK");
    rcmf_object_t object = {};
    EXPECT_EQ(read_status(session.get(), object), RCMF_NO_BYTES);
    ASSERT_EQ(target.command("drop"), "OK");
    ASSERT_EQ(target.command("unload 4 5000"), "OK");
    reconnect_ok(session.get());
    const auto unload = read_ok(session.get());
    EXPECT_EQ(unload.type, RCMF_EVENT_UNLOAD);
    EXPECT_EQ(unload.load_id, 4u);
    EXPECT_EQ(unload.state, RCMF_STATE_UNLOADED);
    EXPECT_EQ(unload.unload_ns, 5000u);
    EXPECT_EQ(unload.memfd, -1);
    expect_end(read_ok(session.get()), 2);
}

TEST(rcmf, unloaded_to_live_object_poisons_session)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    ASSERT_EQ(target.command("unload 1 4000"), "OK");
    auto session = open_ok(target.pid());
    expect_object(read_ok(session.get()), 1, RCMF_STATE_UNLOADED);
    expect_end(read_ok(session.get()), 2);
    ASSERT_EQ(target.command("reload 1"), "OK");
    expect_poisoned_error(session.get());
}

TEST(rcmf, duplicate_bad_fd_preserves_previous_valid_blob)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    auto       session = open_ok(target.pid());
    const auto object  = read_ok(session.get());
    expect_object(object, 1);
    expect_end(read_ok(session.get()), 1);
    ASSERT_EQ(target.command("bad_hash 1"), "OK");
    ASSERT_EQ(target.command("unload 1 5000"), "OK");
    const auto unload = read_ok(session.get());
    EXPECT_EQ(unload.type, RCMF_EVENT_UNLOAD);
    EXPECT_EQ(unload.memfd, object.memfd);
    expect_blob(unload.memfd);
}

TEST(rcmf, invalid_no_bytes_placeholders_are_fatal_and_poison_session)
{
    for(const char* fault : {"unsealed_empty", "nonempty_empty"})
    {
        publisher_fixture target{fault};
        auto              session = open_ok(target.pid());
        expect_end(read_ok(session.get()), 0);
        ASSERT_EQ(target.command(std::string{fault} + " 4"), "OK");
        expect_poisoned_error(session.get());
    }
}

TEST(rcmf, zero_timeout_polls_ready_packets)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    auto session = open_ok(target.pid());
    target.wait_for_packets(4);  // HELLO, SNAPSHOT_BEGIN, OBJECT, and SNAPSHOT_END.
    rcmf_object_t object = {};
    EXPECT_EQ(read_status(session.get(), object, 0), RCMF_OK) << rcmf_last_error();
    EXPECT_EQ(object.type, RCMF_EVENT_OBJECT);
    EXPECT_EQ(read_status(session.get(), object, 0), RCMF_OK) << rcmf_last_error();
    EXPECT_EQ(object.type, RCMF_EVENT_SNAPSHOT_END);
    EXPECT_EQ(read_status(session.get(), object, 0), RCMF_TIMEOUT);
}

TEST(rcmf, independent_opens_do_not_suppress_each_other)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    auto first = open_ok(target.pid());
    expect_object(read_ok(first.get()), 1);
    ASSERT_EQ(target.command("drop"), "OK");
    auto second = open_ok(target.pid());
    expect_object(read_ok(second.get()), 1);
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
    EXPECT_EQ(gap.state, RCMF_GAP_URI_OMITTED);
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
    EXPECT_EQ(gap.state, RCMF_GAP_ARCHIVE);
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
    const int duplicate = ::fcntl(object.memfd, F_DUPFD_CLOEXEC, 0);
    ASSERT_GE(duplicate, 0);
    session.reset();
    expect_blob(duplicate);
    EXPECT_EQ(::close(duplicate), 0);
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

TEST(rcmf, reconnect_merges_unload_while_disconnected)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    auto       session = open_ok(target.pid());
    const auto object  = read_ok(session.get());
    expect_object(object, 1);
    expect_end(read_ok(session.get()), 1);
    ASSERT_EQ(target.command("drop"), "OK");
    ASSERT_EQ(target.command("unload 1 6000"), "OK");
    reconnect_ok(session.get());
    const auto unload = read_ok(session.get());
    EXPECT_EQ(unload.type, RCMF_EVENT_UNLOAD);
    EXPECT_EQ(unload.load_id, 1u);
    EXPECT_EQ(unload.state, RCMF_STATE_UNLOADED);
    EXPECT_EQ(unload.unload_ns, 6000u);
    EXPECT_EQ(unload.memfd, object.memfd);
    expect_end(read_ok(session.get()), 2);
    ASSERT_EQ(target.command("load 2"), "OK");
    expect_object(read_ok(session.get()), 2);
}

TEST(rcmf, reconnect_retains_live_object_for_later_unload)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    auto session = open_ok(target.pid());
    expect_object(read_ok(session.get()), 1);
    expect_end(read_ok(session.get()), 1);
    ASSERT_EQ(target.command("drop"), "OK");
    reconnect_ok(session.get());
    expect_end(read_ok(session.get()), 1);
    ASSERT_EQ(target.command("unload 1 6000"), "OK");
    const auto unload = read_ok(session.get());
    EXPECT_EQ(unload.type, RCMF_EVENT_UNLOAD);
    EXPECT_EQ(unload.load_id, 1u);
    EXPECT_EQ(unload.unload_ns, 6000u);
}

TEST(rcmf, reconnect_closes_redundant_descriptors)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("load 1"), "OK");
    auto session = open_ok(target.pid());
    expect_object(read_ok(session.get()), 1);
    expect_end(read_ok(session.get()), 1);
    ASSERT_EQ(target.command("drop"), "OK");
    const auto before = open_fd_count();
    for(unsigned i = 0; i < 4; ++i)
    {
        reconnect_ok(session.get());
        rcmf_object_t end    = {};
        int           status = RCMF_TIMEOUT;
        for(unsigned attempt = 0; attempt < 1000 && status == RCMF_TIMEOUT; ++attempt)
            status = read_status(session.get(), end, 0);
        ASSERT_EQ(status, RCMF_OK) << rcmf_last_error();
        expect_end(end, 1);
        ASSERT_EQ(target.command("drop"), "OK");
    }
    EXPECT_EQ(open_fd_count(), before);
}

TEST(rcmf, failed_reconnect_read_errors_without_waiting)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    ASSERT_EQ(target.exit_target(), 0);
    EXPECT_EQ(rcmf_reconnect(session.get()), RCMF_NOT_FOUND);
    EXPECT_NE(std::strstr(rcmf_last_error(), "no live RCMF publisher"), nullptr)
        << rcmf_last_error();
    rcmf_object_t object = {};
    EXPECT_EQ(read_status(session.get(), object, -1), RCMF_ERROR);
    EXPECT_STRNE(rcmf_last_error(), "");
}

TEST(rcmf, reconnect_rejects_replacement_uuid_but_fresh_open_accepts_it)
{
    publisher_fixture target;
    auto              session = open_ok(target.pid());
    expect_end(read_ok(session.get()), 0);
    ASSERT_EQ(target.command("drop"), "OK");
    ASSERT_EQ(target.command("new_uuid"), "OK");
    EXPECT_EQ(rcmf_reconnect(session.get()), RCMF_ERROR) << rcmf_last_error();
    ASSERT_EQ(target.command("drop"), "OK");
    auto fresh = open_ok(target.pid());
    expect_end(read_ok(fresh.get()), 0);
}

TEST(rcmf, zero_uuid_is_rejected)
{
    publisher_fixture target;
    ASSERT_EQ(target.command("zero_uuid"), "OK");
    rcmf_session_t* raw = nullptr;
    EXPECT_EQ(rcmf_open(target.pid(), &raw), RCMF_ERROR);
    EXPECT_EQ(raw, nullptr);
}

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
        const uint64_t expected = size == 64   ? 0xf7c67301db6713f0ull
                                  : size == 80 ? 0xbabc069ffd7e24b3ull
                                               : 0x0ba25dfd6e891fcfull;
        EXPECT_EQ(xxh64(bytes.data(), bytes.size()), expected) << size;
    }
}
}  // namespace
