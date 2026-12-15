// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/clocks.hpp"

#include <chrono>
#include <cstdint>
#include <gtest/gtest.h>
#include <ratio>
#include <time.h>

namespace
{
namespace clocks   = rocprofsys::common::clocks;
namespace timeline = rocprofsys::common::clocks::timeline;

// The kernel rejects positive clock IDs past its last static clock with EINVAL.
constexpr clockid_t k_invalid_clock_id = 1'000;

std::uint64_t
read_clock_ns(clockid_t clock_id)
{
    timespec specs{};
    EXPECT_EQ(clock_gettime(clock_id, &specs), 0);
    return static_cast<std::uint64_t>(specs.tv_sec) * std::nano::den +
           static_cast<std::uint64_t>(specs.tv_nsec);
}
}  // namespace

TEST(clocks_read_test, returns_zero_when_the_clock_fails)
{
    EXPECT_EQ(clocks::read(k_invalid_clock_id), std::chrono::nanoseconds::zero());
}

TEST(clocks_read_test, reads_the_requested_clock)
{
    const auto before_ns = read_clock_ns(CLOCK_REALTIME);
    const auto read_ns = static_cast<std::uint64_t>(clocks::read(CLOCK_REALTIME).count());
    const auto after_ns = read_clock_ns(CLOCK_REALTIME);
    EXPECT_LE(before_ns, read_ns);
    EXPECT_LE(read_ns, after_ns);
}

TEST(timeline_clock_test, reads_the_timeline_clock)
{
    const auto before_duration = read_clock_ns(CLOCK_BOOTTIME);
    const auto now_duration    = timeline::now();
    const auto after_duration  = read_clock_ns(CLOCK_BOOTTIME);
    EXPECT_LE(before_duration, static_cast<std::uint64_t>(now_duration.count()));
    EXPECT_LE(static_cast<std::uint64_t>(now_duration.count()), after_duration);

    const auto before_ns = read_clock_ns(CLOCK_BOOTTIME);
    const auto now_ns    = timeline::now_ns();
    const auto after_ns  = read_clock_ns(CLOCK_BOOTTIME);
    EXPECT_LE(before_ns, now_ns);
    EXPECT_LE(now_ns, after_ns);
}
