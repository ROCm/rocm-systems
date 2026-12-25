// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/signal_capture.hpp"
#include "services/callstack/tests/sampled_stream.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/select.h>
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
}  // namespace rocprofsys::services::callstack
