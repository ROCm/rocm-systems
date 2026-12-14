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
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lib/rocprofiler-sdk-collector/buffers.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

namespace
{
namespace collector = ::rocprofiler::collector;

constexpr uint64_t kib       = 1024;
constexpr uint64_t mib       = 1024 * kib;
constexpr uint64_t gib       = 1024 * mib;
constexpr uint64_t unlimited = std::numeric_limits<uint64_t>::max();

// The plan for a request that fits.
collector::buffer_plan
plan(uint64_t cpus, uint64_t shm)
{
    auto request          = collector::buffer_request{};
    request.possible_cpus = cpus;
    request.shm_available = shm;
    auto result           = collector::buffer_plan{};
    auto reason           = std::string{};
    EXPECT_TRUE(collector::plan_buffers(request, &result, &reason)) << reason;
    return result;
}
}  // namespace

TEST(buffers, counts_cpu_lists)
{
    EXPECT_EQ(collector::count_cpu_list("0-31\n"), 32u);
    EXPECT_EQ(collector::count_cpu_list("0"), 1u);
    EXPECT_EQ(collector::count_cpu_list("0-3,8-11"), 8u);
    EXPECT_EQ(collector::count_cpu_list("0,2,4-5"), 4u);
    EXPECT_EQ(collector::count_cpu_list(""), 0u);
    EXPECT_EQ(collector::count_cpu_list("3-1"), 0u);
    EXPECT_EQ(collector::count_cpu_list("x"), 0u);
    EXPECT_GE(collector::get_possible_cpus(), 1u);
}

TEST(buffers, sizes_from_the_budget)
{
    // Room in /dev/shm: the budget decides. Fewer CPUs, larger sub-buffers; the memory of one
    // traced process stays within the budget.
    auto small = plan(32, unlimited);
    EXPECT_EQ(small.subbuffer_size, 1 * mib);
    EXPECT_EQ(small.num_subbuffers, 4u);
    EXPECT_EQ(small.bytes_per_process, 5 * mib * 32 + collector::buffer_overhead_per_process);

    auto large = plan(192, unlimited);
    EXPECT_EQ(large.subbuffer_size, 256 * kib);
    EXPECT_LE(large.bytes_per_process, collector::buffer_budget_per_process);

    // Clamped: at most 4 MiB, at least 64 KiB.
    EXPECT_EQ(plan(1, unlimited).subbuffer_size, collector::max_subbuffer_size);
    EXPECT_EQ(plan(4096, unlimited).subbuffer_size, collector::min_subbuffer_size);
}

TEST(buffers, fits_a_small_dev_shm)
{
    // A container's default /dev/shm of 64 MiB: the buffers shrink to fit four processes.
    auto docker = plan(32, 64 * mib);
    EXPECT_EQ(docker.subbuffer_size, 64 * kib);
    EXPECT_LE(4 * docker.bytes_per_process, 64 * mib);

    // Plenty of /dev/shm, the budget decides again.
    EXPECT_EQ(plan(32, 32 * gib).subbuffer_size, 1 * mib);
}

TEST(buffers, reports_buffers_that_do_not_fit)
{
    // Even the smallest buffers of 192 CPUs (5 x 64 KiB x 192 = 60 MiB) exceed 32 MiB.
    auto reason           = std::string{};
    auto request          = collector::buffer_request{};
    request.possible_cpus = 192;
    request.shm_available = 32 * mib;
    auto result           = collector::buffer_plan{};
    EXPECT_FALSE(collector::plan_buffers(request, &result, &reason));
    EXPECT_NE(reason.find("/dev/shm"), std::string::npos) << reason;
    EXPECT_NE(reason.find("--shm-size"), std::string::npos) << reason;

    // A given size is used as is, and reported when it does not fit.
    request.possible_cpus  = 32;
    request.shm_available  = 1 * gib;
    request.subbuffer_size = 8 * mib;
    reason.clear();
    EXPECT_FALSE(collector::plan_buffers(request, &result, &reason));
    EXPECT_EQ(result.subbuffer_size, 8 * mib);
    EXPECT_NE(reason.find("smaller sub-buffers"), std::string::npos) << reason;

    request.subbuffer_size = 512 * kib;
    EXPECT_TRUE(collector::plan_buffers(request, &result, nullptr));
    EXPECT_EQ(result.subbuffer_size, 512 * kib);

    // 2 MiB (324 MiB per process) fits the 1 GiB but leaves no room for four processes.
    request.subbuffer_size = 2 * mib;
    EXPECT_FALSE(collector::plan_buffers(request, &result, nullptr));
}

TEST(buffers, chooses_where_the_buffers_go)
{
    auto request          = collector::buffer_request{};
    request.possible_cpus = 32;

    // Room in /dev/shm: there.
    request.shm_available = 1 * gib;
    auto location         = collector::buffer_location{};
    auto reason           = std::string{};
    ASSERT_TRUE(collector::choose_buffer_location(request, 100 * gib, &location, &reason));
    EXPECT_FALSE(location.outside_shm);
    EXPECT_EQ(location.plan.subbuffer_size, 1 * mib);

    // A small /dev/shm (8 MiB, less than the smallest buffers): the fallback directory, with
    // buffers sized as if there were room, and the reason for the warning.
    request.shm_available = 8 * mib;
    ASSERT_TRUE(collector::choose_buffer_location(request, 100 * gib, &location, &reason));
    EXPECT_TRUE(location.outside_shm);
    EXPECT_EQ(location.plan.subbuffer_size, 1 * mib);
    EXPECT_NE(reason.find("/dev/shm"), std::string::npos) << reason;

    // Room for one process but not four (1 MiB buffers, 164 MiB, in 300 MiB): the fallback
    // directory, so that the next process (a child, another session) still finds room.
    request.subbuffer_size = 1 * mib;
    request.shm_available  = 300 * mib;
    ASSERT_TRUE(collector::choose_buffer_location(request, 100 * gib, &location, &reason));
    EXPECT_TRUE(location.outside_shm);
    request.subbuffer_size = 0;
    request.shm_available  = 8 * mib;

    // Neither has room: an error naming both.
    reason.clear();
    EXPECT_FALSE(collector::choose_buffer_location(request, 4 * mib, &location, &reason));
    EXPECT_NE(reason.find("/dev/shm"), std::string::npos) << reason;
    EXPECT_NE(reason.find("temporary directory"), std::string::npos) << reason;
}
