// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The sampler of lifecycle is never destroyed, and only one signal_capture can exist in
// a process. So each test runs in a child process of its own.

#include "common/clocks.hpp"
#include "services/callstack/lifecycle.hpp"
#include "services/callstack/reader.hpp"
#include "services/callstack/records.hpp"
#include "services/callstack/snapshot_codec.hpp"
#include "services/callstack/tests/sampled_stream.hpp"
#include "services/threads/thread_registry.hpp"
#include "services/threads/types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include <signal.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

namespace rocprofsys::services::callstack
{
namespace
{
constexpr double k_freq_hz = 1'000.0;
// Some tens of periods, and more than one even when the machine is busy.
constexpr auto k_run_time = std::chrono::milliseconds{ 100 };

/// The times that lifecycle passed to on_resume.
std::vector<std::uint64_t>&
resume_times()
{
    static std::vector<std::uint64_t> s_times;
    return s_times;
}

void
record_resume(std::uint64_t resume_ns)
{
    resume_times().push_back(resume_ns);
}

/// The threads that lifecycle passed to on_attach. Written by the sampler's worker;
/// read it after stop().
std::vector<std::uint32_t>&
attached_tids()
{
    static std::vector<std::uint32_t> s_tids;
    return s_tids;
}

void
record_attach(threads::pid_type tid)
{
    attached_tids().push_back(static_cast<std::uint32_t>(tid));
}

/// A setup() whose sink keeps the units in @p units.
void
setup_into(stream_units& units)
{
    setup(
        k_freq_hz,
        [&units](std::span<const std::byte> unit) {
            units.emplace_back(unit.begin(), unit.end());
        },
        &record_resume, &record_attach);
}

/// Runs a new thread of @p kind, listed in the registry while it is busy, and returns
/// its id.
[[nodiscard]] std::uint32_t
run_listed_thread(threads::thread_kind kind)
{
    std::uint32_t tid = 0;
    std::thread{ [&tid, kind] {
        auto& registry = threads::get_thread_registry();
        tid            = static_cast<std::uint32_t>(current_tid());
        registry.add_thread(current_tid(), kind);
        spin_for_cpu_time(k_run_time);
        registry.remove_thread(current_tid());
    } }.join();
    return tid;
}

/// Snapshots of the thread @p tid in the stream of @p units.
[[nodiscard]] std::size_t
snapshots_of_thread(const stream_units& units, std::uint32_t tid)
{
    const auto snapshots = snapshots_of(units);
    return static_cast<std::size_t>(std::ranges::count_if(
        snapshots, [tid](const auto& snapshot) { return snapshot.tid == tid; }));
}

/// Ends a child process: with 0 only when none of its expectations failed.
[[noreturn]] void
exit_with_the_result()
{
    std::exit(::testing::Test::HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
}

void
calls_before_setup()
{
    limit_the_time();
    pause();
    resume();
    stop();
    post_process();
    postfork_child();

    EXPECT_FALSE(has_timers());
    // None of them left anything behind that keeps the setup() from working.
    stream_units units;
    setup_into(units);
    const auto tid = run_listed_thread(threads::thread_kind::application);
    stop();
    EXPECT_GT(snapshots_of_thread(units, tid), 0U);
    EXPECT_TRUE(resume_times().empty());

    exit_with_the_result();
}

void
setup_with_threads_of_both_kinds()
{
    limit_the_time();
    stream_units units;
    setup_into(units);

    const auto application = run_listed_thread(threads::thread_kind::application);
    const auto internal    = run_listed_thread(threads::thread_kind::internal);
    stop();

    EXPECT_GT(snapshots_of_thread(units, application), 0U);
    EXPECT_EQ(snapshots_of_thread(units, internal), 0U);
    EXPECT_EQ(attached_tids(), std::vector{ application });

    exit_with_the_result();
}

/// The times around the one resume() that found the sampler paused.
struct pause_times
{
    std::uint64_t paused_at     = 0;
    std::uint64_t before_resume = 0;
    std::uint64_t after_resume  = 0;
};

/// Checks the reported resume time and the samples of @p units against @p times.
void
check_resume(const stream_units& units, const pause_times& times)
{
    EXPECT_EQ(resume_times().size(), 1U);
    const auto resume_ns = resume_times().empty() ? 0 : resume_times().front();
    EXPECT_GE(resume_ns, times.before_resume);
    EXPECT_LE(resume_ns, times.after_resume);

    // One signal may have been on its way at the pause.
    const auto snapshots = snapshots_of(units);
    EXPECT_LE(std::ranges::count_if(snapshots,
                                    [&](const auto& snapshot) {
                                        return snapshot.timestamp_ns > times.paused_at &&
                                               snapshot.timestamp_ns < resume_ns;
                                    }),
              1);
    EXPECT_TRUE(std::ranges::any_of(snapshots, [resume_ns](const auto& snapshot) {
        return snapshot.timestamp_ns >= resume_ns;
    }));
}

void
pause_and_resume()
{
    constexpr auto k_paused_time = std::chrono::milliseconds{ 30 };

    limit_the_time();
    stream_units units;
    setup_into(units);
    threads::get_thread_registry().add_thread(current_tid(),
                                              threads::thread_kind::application);
    spin_for_cpu_time(k_run_time);
    resume();
    EXPECT_TRUE(resume_times().empty());

    pause();
    pause_times times{ .paused_at = clocks::timeline::now_ns() };
    spin_for_cpu_time(k_paused_time);
    times.before_resume = clocks::timeline::now_ns();
    resume();
    times.after_resume = clocks::timeline::now_ns();
    resume();
    spin_for_cpu_time(k_run_time);
    stop();

    check_resume(units, times);

    exit_with_the_result();
}

void
resume_after_a_stop_while_paused()
{
    limit_the_time();
    stream_units units;
    setup_into(units);
    pause();
    stop();

    resume();

    EXPECT_TRUE(resume_times().empty());

    exit_with_the_result();
}

void
setup_again()
{
    limit_the_time();
    stream_units first_units;
    stream_units unused_units;
    setup_into(first_units);
    const auto first = run_listed_thread(threads::thread_kind::application);
    stop();
    const auto first_run_units = first_units.size();

    // Another sink: only the first setup() takes its arguments.
    setup_into(unused_units);
    const auto second = run_listed_thread(threads::thread_kind::application);
    stop();

    EXPECT_TRUE(unused_units.empty());
    EXPECT_GT(first_units.size(), first_run_units);
    const std::span all{ first_units };
    const auto      second_run = all.subspan(first_run_units);
    // The second run starts a stream of its own: the reader takes it from the start.
    const auto snapshots = snapshots_of(second_run);
    EXPECT_TRUE(std::ranges::any_of(
        snapshots, [second](const auto& snapshot) { return snapshot.tid == second; }));
    EXPECT_TRUE(std::ranges::none_of(
        snapshots, [first](const auto& snapshot) { return snapshot.tid == first; }));

    exit_with_the_result();
}

void
sink_error_in_stop()
{
    limit_the_time();
    int calls = 0;
    setup(
        k_freq_hz,
        [&calls](std::span<const std::byte> /*unit*/) {
            ++calls;
            throw std::runtime_error{ "the sink of the test failed" };
        },
        &record_resume, &record_attach);
    // The module list alone does not fill a unit: stop() makes the first call.
    EXPECT_EQ(calls, 0);

    // An exception that leaves it fails the child process.
    stop();

    EXPECT_EQ(calls, 1);
    EXPECT_FALSE(has_timers());
    post_process();

    exit_with_the_result();
}

/// Whether the words of @p stack hold @p marker.
[[nodiscard]] bool
holds_word(std::span<const std::byte> stack, std::uint64_t marker)
{
    for(std::size_t offset = 0; offset + sizeof(marker) <= stack.size();
        offset += sizeof(marker))
    {
        std::uint64_t word = 0;
        std::memcpy(&word, stack.subspan(offset).data(), sizeof(word));
        if(word == marker)
        {
            return true;
        }
    }
    return false;
}

/// Snapshots of the stream of @p units whose stack copy holds @p marker.
[[nodiscard]] std::size_t
snapshots_with_marker(const stream_units& units, std::uint64_t marker)
{
    struct counter : record_handler_interface
    {
        explicit counter(std::uint64_t wanted)
        : marker{ wanted }
        {}
        void on_maps_init(const maps_init_record&) override {}
        void on_maps_delta(const maps_delta_record&) override {}
        void on_snapshot(const snapshot_record& record) override
        {
            found += holds_word(record.stack, marker) ? 1U : 0U;
        }

        std::uint64_t marker;
        std::size_t   found = 0;
    };

    counter handler{ marker };
    reader  stream_reader;
    for(const auto& unit : units)
    {
        stream_reader.feed(unit, handler);
    }
    return handler.found;
}

/// Runs the calling thread for k_run_time of CPU time with @p marker on its stack.
void
spin_with_marker(std::uint64_t marker)
{
    constexpr std::size_t k_words = 1024;

    std::array<volatile std::uint64_t, k_words> words{};
    const auto                                  end = thread_cpu_time() + k_run_time;
    while(thread_cpu_time() < end)
    {
        std::ranges::fill(words, marker);
    }
}

/// In the forked child: samples its only thread and looks for that thread's stack.
[[noreturn]] void
sample_in_forked_child(stream_units& units)
{
    constexpr std::uint64_t k_marker_base = 0xC0C0'0000'0000'0000ULL;

    limit_the_time();
    postfork_child();
    units.clear();
    // The sampler of the parent starts again, with the sink of the first setup().
    setup_into(units);
    // Only this process has this value: the parent's memory at the same address, which
    // a copy from the wrong process reads, does not.
    const auto marker = k_marker_base | static_cast<std::uint64_t>(::getpid());
    threads::get_thread_registry().add_thread(current_tid(),
                                              threads::thread_kind::application);
    spin_with_marker(marker);
    stop();

    EXPECT_GT(snapshots_with_marker(units, marker), 0U);

    // Not std::exit(): the exit handlers belong to the parent.
    std::fflush(nullptr);
    ::_exit(::testing::Test::HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
}

/// Waits for the process @p child and checks that it ends with EXIT_SUCCESS.
void
expect_success_of(threads::pid_type child)
{
    int status = 0;
    EXPECT_GT(child, 0);
    EXPECT_EQ(::waitpid(child, &status, 0), child);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS) << status;
}

void
forked_child_samples_its_own_stack()
{
    limit_the_time();
    stream_units units;
    setup_into(units);

    std::fflush(nullptr);
    const auto child = ::fork();
    if(child == 0)
    {
        sample_in_forked_child(units);
    }
    expect_success_of(child);
    stop();

    exit_with_the_result();
}

void
stop_in_a_child_without_fork_handlers()
{
    limit_the_time();
    stream_units units;
    setup_into(units);

    std::fflush(nullptr);
    // Unlike fork(), the system call runs no handlers: no postfork_child() here.
    const auto child =
        static_cast<threads::pid_type>(::syscall(SYS_clone, SIGCHLD, 0, 0, 0, 0));
    if(child == 0)
    {
        limit_the_time();
        const auto units_before = units.size();
        stop();
        // The sink belongs to the parent.
        ::_exit(units.size() == units_before ? EXIT_SUCCESS : EXIT_FAILURE);
    }
    expect_success_of(child);
    stop();

    exit_with_the_result();
}

class callstack_lifecycle_test_interface : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // The test binary has threads when the test starts: a child that is only
        // forked could wait forever for a lock of one of them.
        GTEST_FLAG_SET(death_test_style, "threadsafe");
    }
};
}  // namespace

TEST_F(callstack_lifecycle_test_interface, calls_before_setup_do_nothing)
{
    EXPECT_EXIT(calls_before_setup(), ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST_F(callstack_lifecycle_test_interface, setup_samples_the_published_threads)
{
    EXPECT_EXIT(setup_with_threads_of_both_kinds(),
                ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST_F(callstack_lifecycle_test_interface, resume_reports_a_time_only_after_a_pause)
{
    EXPECT_EXIT(pause_and_resume(), ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST_F(callstack_lifecycle_test_interface, resume_after_a_stop_while_paused_does_nothing)
{
    EXPECT_EXIT(resume_after_a_stop_while_paused(),
                ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST_F(callstack_lifecycle_test_interface, second_setup_restarts_the_same_sampler)
{
    EXPECT_EXIT(setup_again(), ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST_F(callstack_lifecycle_test_interface,
       forked_child_that_samples_again_gets_its_own_stack)
{
    EXPECT_EXIT(forked_child_samples_its_own_stack(),
                ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST_F(callstack_lifecycle_test_interface, stop_returns_in_a_child_without_fork_handlers)
{
    EXPECT_EXIT(stop_in_a_child_without_fork_handlers(),
                ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST_F(callstack_lifecycle_test_interface, sink_error_in_stop_does_not_escape)
{
    EXPECT_EXIT(sink_error_in_stop(), ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}
}  // namespace rocprofsys::services::callstack
