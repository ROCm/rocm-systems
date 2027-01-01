// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file sampled_stream.hpp
 * @brief What the tests of the live sampler share: threads to sample, and the snapshots
 *        of the stream they give.
 */

#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/snapshot_codec.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <sys/syscall.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

namespace rocprofsys::services::callstack
{

/// What a test wants to know about one snapshot of a stream.
struct sampled_snapshot
{
    std::uint32_t tid          = 0;
    std::uint64_t timestamp_ns = 0;
    std::uint64_t cpu_time_ns  = 0;
    std::uint64_t stack_begin  = 0;
    std::uint64_t stack_size   = 0;
};

/// The units that a sink got, in order.
using stream_units = std::vector<std::vector<std::byte>>;

/// The snapshots of one stream; throws what the reader throws.
[[nodiscard]] inline std::vector<sampled_snapshot>
snapshots_of(std::span<const std::vector<std::byte>> units)
{
    struct collector : record_handler_interface
    {
        void on_maps_init(const maps_init_record&) override {}
        void on_maps_delta(const maps_delta_record&) override {}
        void on_snapshot(const snapshot_record& record) override
        {
            snapshots.push_back({ .tid          = record.tid,
                                  .timestamp_ns = record.timestamp_ns,
                                  .cpu_time_ns  = record.cpu_time_ns,
                                  .stack_begin  = record.stack_addr,
                                  .stack_size   = record.stack.size() });
        }

        std::vector<sampled_snapshot> snapshots;
    };

    collector handler;
    reader    stream_reader;
    for(const auto& unit : units)
    {
        stream_reader.feed(unit, handler);
    }
    return handler.snapshots;
}

[[nodiscard]] inline pid_t
current_tid()
{
    return static_cast<pid_t>(::syscall(SYS_gettid));
}

inline constexpr unsigned k_child_time_limit_s = 60;

/// Ends a child process that hangs, for example in a deadlock: SIGALRM kills it.
inline void
limit_the_time(unsigned seconds = k_child_time_limit_s)
{
    ::alarm(seconds);
}

inline constexpr auto k_wait_limit = std::chrono::seconds{ 20 };

/// Waits until @p condition holds. False after k_wait_limit.
template <typename Condition>
[[nodiscard]] bool
wait_until(Condition condition)
{
    const auto deadline = std::chrono::steady_clock::now() + k_wait_limit;
    while(!condition())
    {
        if(std::chrono::steady_clock::now() >= deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{ 1 });
    }
    return true;
}

/// As wait_until(), but the calling thread keeps running: for a condition that needs
/// samples of it, which it does not get while it sleeps.
template <typename Condition>
[[nodiscard]] bool
run_until(Condition condition)
{
    const auto deadline = std::chrono::steady_clock::now() + k_wait_limit;
    while(!condition())
    {
        if(std::chrono::steady_clock::now() >= deadline)
        {
            return false;
        }
    }
    return true;
}

/// CPU time of the calling thread, the clock of its sample timer.
[[nodiscard]] inline std::chrono::nanoseconds
thread_cpu_time()
{
    timespec now{};
    ::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
    return std::chrono::seconds{ now.tv_sec } + std::chrono::nanoseconds{ now.tv_nsec };
}

/// Changes a stack that is larger than a copy of it, as long as @p keep_on holds.
/// Every sample of the calling thread is then a large record.
template <typename Condition>
void
spin_on_a_changing_stack(Condition keep_on)
{
    constexpr std::size_t k_words =
        2 * std::size_t{ k_snapshot_stack_bytes } / sizeof(std::uint64_t);

    std::array<volatile std::uint64_t, k_words> words{};
    for(std::uint64_t round = 1; keep_on(); ++round)
    {
        for(auto& word : words)
        {
            word = round;
        }
    }
}

/// Runs the calling thread for @p duration of CPU time, with large samples.
inline void
spin_for_cpu_time(std::chrono::nanoseconds duration)
{
    const auto end = thread_cpu_time() + duration;
    spin_on_a_changing_stack([end] { return thread_cpu_time() < end; });
}

/// The process's POSIX timers, as the kernel lists them; false when it has none.
[[nodiscard]] inline bool
has_timers()
{
    std::ifstream timers{ "/proc/self/timers" };
    std::string   line;
    return static_cast<bool>(std::getline(timers, line));
}

}  // namespace rocprofsys::services::callstack
