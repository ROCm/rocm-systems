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

namespace
{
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

}  // namespace
