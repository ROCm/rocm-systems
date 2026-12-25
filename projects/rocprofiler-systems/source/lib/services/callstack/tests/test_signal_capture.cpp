// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/sampler.hpp"
#include "services/callstack/signal_capture.hpp"
#include "services/callstack/tests/sampled_stream.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <filesystem>
#include <system_error>
#include <vector>

#include <setjmp.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/select.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

namespace rocprofsys::services::callstack
{
namespace
{
constexpr double k_freq_hz = 1'000.0;

/// Holds every descriptor number that fits into an fd_set, as long as the object lives:
/// the next descriptor opened gets a higher one.
class no_low_descriptors
{
public:
    no_low_descriptors()
    {
        // More than the ones held here and the few that a test opens.
        constexpr rlim_t k_wanted = 2 * rlim_t{ FD_SETSIZE };

        EXPECT_EQ(::getrlimit(RLIMIT_NOFILE, &m_previous), 0);
        const rlimit raised{ .rlim_cur = std::max(m_previous.rlim_cur, k_wanted),
                             .rlim_max = m_previous.rlim_max };
        EXPECT_EQ(::setrlimit(RLIMIT_NOFILE, &raised), 0);
        do
        {
            m_held.push_back(::dup(STDERR_FILENO));
        } while(m_held.back() >= 0 && m_held.back() < FD_SETSIZE);
    }
    no_low_descriptors(const no_low_descriptors&)            = delete;
    no_low_descriptors& operator=(const no_low_descriptors&) = delete;
    no_low_descriptors(no_low_descriptors&&)                 = delete;
    no_low_descriptors& operator=(no_low_descriptors&&)      = delete;
    ~no_low_descriptors()
    {
        std::ranges::for_each(m_held, [](int descriptor) { ::close(descriptor); });
        ::setrlimit(RLIMIT_NOFILE, &m_previous);
    }

    [[nodiscard]] int last() const { return m_held.back(); }

private:
    rlimit           m_previous{};
    std::vector<int> m_held;
};

// Where jump_out() goes, and the thread that it may take there.
sigjmp_buf         g_jump_place;
std::atomic<pid_t> g_jumping_thread{ 0 };

/// The application's handler for SIGALRM: it does not return to what it interrupted.
void
jump_out(int /*signal_number*/)
{
    if(current_tid() == g_jumping_thread.load())
    {
        ::siglongjmp(g_jump_place, 1);
    }
}

/// Runs the calling thread, with large samples, while SIGALRM takes it out of whatever
/// it is in, many times.
void
run_and_jump_out()
{
    constexpr int k_jumps = 2'000;
    // Not a multiple of the sampler's period: the signals then meet in every phase.
    constexpr itimerval k_every_130_us{ .it_interval = { .tv_sec = 0, .tv_usec = 130 },
                                        .it_value    = { .tv_sec = 0, .tv_usec = 130 } };

    struct sigaction action
    {};
    struct sigaction previous
    {};
    action.sa_handler = &jump_out;
    ::sigemptyset(&action.sa_mask);
    ::sigaction(SIGALRM, &action, &previous);

    volatile int jumps = 0;
    if(::sigsetjmp(g_jump_place, 1) == 0)
    {
        g_jumping_thread.store(current_tid());
        ::setitimer(ITIMER_REAL, &k_every_130_us, nullptr);
    }
    else
    {
        jumps = jumps + 1;
    }
    if(jumps < k_jumps)
    {
        spin_on_a_changing_stack([] { return true; });
    }

    g_jumping_thread.store(0);
    constexpr itimerval k_never{};
    ::setitimer(ITIMER_REAL, &k_never, nullptr);
    ::sigaction(SIGALRM, &previous, nullptr);
}

/// The eventfds of the process.
[[nodiscard]] std::ptrdiff_t
eventfd_count()
{
    return std::ranges::count_if(
        std::filesystem::directory_iterator{ "/proc/self/fd" }, [](const auto& entry) {
            std::error_code error;
            return std::filesystem::read_symlink(entry, error) == "anon_inode:[eventfd]";
        });
}
}  // namespace

TEST(callstack_signal_capture_test, wakes_through_a_descriptor_that_no_fd_set_holds)
{
    const no_low_descriptors descriptors;
    ASSERT_GE(descriptors.last(), FD_SETSIZE);
    signal_capture capture{ k_freq_hz };

    capture.wake();
    EXPECT_EQ(capture.wait(0), 1);
    EXPECT_EQ(capture.wait(0), 0);

    // From here on only the signal handler wakes it, when the thread's ring has enough
    // samples.
    capture.attach_tid(current_tid(), 0);
    EXPECT_TRUE(wait_until([&capture] { return capture.wait(0) == 1; }));
}

TEST(callstack_signal_capture_test, handler_that_jumps_away_leaves_no_ring_in_use)
{
    constexpr double k_high_freq_hz = 10'000.0;

    const auto eventfds = eventfd_count();
    {
        sampler instance{ sampler::config{ .sample_freq_hz = k_high_freq_hz,
                                           .sink           = [](auto /*unit*/) {},
                                           .on_attach      = [](auto /*tid*/) {} } };
        instance.start();
        instance.register_thread(current_tid());
        EXPECT_TRUE(wait_until([&instance] { return instance.total_samples() > 0; }));

        run_and_jump_out();

        instance.stop();
        EXPECT_FALSE(instance.worker_failed());
    }

    // The capture keeps its eventfd open for ever when a slot of the ring table is still
    // in use at the end: when the signal handler entered it and never left.
    EXPECT_EQ(eventfd_count(), eventfds);
}
}  // namespace rocprofsys::services::callstack
