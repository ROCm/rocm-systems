// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"

#include "core/perfetto/engine.hpp"

#include <thread>

// perfetto_processor_t::prepare_for_processing tags each parser thread with
//   core::set_emitting_pid(m_process_id);
// before the cached interceptor sees any TRACE_EVENT_*. This file verifies the
// contract that handshake relies on: two threads each setting a pid see only
// their own value, and the caller thread is unaffected.
//
// Engine-byte isolation (drain bytes don't cross pids) is covered by
// perfetto_engine_cached.drain_two_sources_no_cross_mixing. End-to-end
// integration is covered by tests/pytest/test_cached_perfetto_isolation.py.

namespace
{
constexpr int k_pid_a      = 101;
constexpr int k_pid_b      = 202;
constexpr int k_pid_worker = 999;

int
set_and_read_pid_on_this_thread(int pid)
{
    rocprofsys::core::set_emitting_pid(pid);
    return rocprofsys::core::get_emitting_pid();
}
}  // namespace

TEST(emission_handshake_tls_contract,
     prepare_handshake_on_two_threads_sees_no_cross_contamination)
{
    int observed_a = -1;
    int observed_b = -1;

    std::thread thread_a{ [&] {
        observed_a = set_and_read_pid_on_this_thread(k_pid_a);
    } };
    std::thread thread_b{ [&] {
        observed_b = set_and_read_pid_on_this_thread(k_pid_b);
    } };
    thread_a.join();
    thread_b.join();

    EXPECT_EQ(observed_a, k_pid_a);
    EXPECT_EQ(observed_b, k_pid_b);
}

TEST(emission_handshake_tls_contract, prepare_on_worker_does_not_leak_to_caller)
{
    rocprofsys::core::set_emitting_pid(-1);

    std::thread worker{ [&] { set_and_read_pid_on_this_thread(k_pid_worker); } };
    worker.join();

    EXPECT_EQ(rocprofsys::core::get_emitting_pid(), -1);
}
