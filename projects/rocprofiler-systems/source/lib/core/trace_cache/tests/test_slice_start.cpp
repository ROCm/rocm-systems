// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/callstack_decoder.hpp"

#include <gtest/gtest.h>

#include <cstdint>

namespace rocprofsys::trace_cache
{
namespace
{
constexpr std::uint64_t k_previous_ns = 10'000;
constexpr std::uint64_t k_cpu_time_ns = 3'000;
}  // namespace

// The sampler reads the CPU time after the timestamp.
TEST(slice_start_test, sample_with_more_cpu_time_than_time_starts_at_the_previous_one)
{
    EXPECT_EQ(
        slice_start(k_previous_ns, { .timestamp_ns = k_previous_ns + k_cpu_time_ns - 1,
                                     .cpu_time_ns  = k_cpu_time_ns }),
        k_previous_ns);
}

TEST(slice_start_test, sample_after_the_shortest_wait_covers_only_its_cpu_time)
{
    EXPECT_EQ(
        slice_start(k_previous_ns, { .timestamp_ns = k_previous_ns + k_cpu_time_ns + 1,
                                     .cpu_time_ns  = k_cpu_time_ns }),
        k_previous_ns + 1);
}

TEST(slice_start_test, first_sample_covers_its_cpu_time)
{
    EXPECT_EQ(
        slice_start(0, { .timestamp_ns = k_previous_ns, .cpu_time_ns = k_cpu_time_ns }),
        k_previous_ns - k_cpu_time_ns);
}
}  // namespace rocprofsys::trace_cache
