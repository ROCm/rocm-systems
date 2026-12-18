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

// Pure-host unit tests for RCCL collective attribution in host range replay.

#include "lib/rocprofiler-sdk/range_replay/range_state.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <thread>

#if defined(__linux__)
#    include <pthread.h>
#endif

namespace range_replay = ::rocprofiler::range_replay;

namespace
{
constexpr uint64_t kAgentA = 0x3001;
}  // namespace

TEST(range_replay_rccl, identifies_rccl_kernel_names)
{
    EXPECT_TRUE(range_replay::is_rccl_kernel_name("ncclDevKernel_AllReduce_Sum_f32_RING_LL"));
    EXPECT_TRUE(range_replay::is_rccl_kernel_name("ncclSymkRun_AllReduce_AGxLL"));
    EXPECT_TRUE(range_replay::is_rccl_kernel_name("ncclSymkDevKernel_ReduceScatter"));
    EXPECT_TRUE(range_replay::is_rccl_kernel_name("ncclGenkRun_AllGather"));
    EXPECT_TRUE(range_replay::is_rccl_kernel_name("ncclGenkDevKernel_Broadcast"));
    EXPECT_TRUE(range_replay::is_rccl_kernel_name("oneRankReduce"));
    EXPECT_TRUE(range_replay::is_rccl_kernel_name("ncclCeLocalReduce"));
    EXPECT_TRUE(range_replay::is_rccl_kernel_name("mscclKernel_AllReduce"));

    EXPECT_FALSE(range_replay::is_rccl_kernel_name(""));
    EXPECT_FALSE(range_replay::is_rccl_kernel_name("vector_add"));
    EXPECT_FALSE(range_replay::is_rccl_kernel_name("gemm_nt_f32"));
}

TEST(range_replay_rccl, identifies_rccl_internal_thread_names)
{
    EXPECT_TRUE(range_replay::is_rccl_thread_name("NCCL Progress00"));
    EXPECT_TRUE(range_replay::is_rccl_thread_name("NCCL Service 00"));
    EXPECT_TRUE(range_replay::is_rccl_thread_name("NCCL UDS Svc 00"));
    EXPECT_TRUE(range_replay::is_rccl_thread_name("NCCL RMA PPrg00"));
    EXPECT_TRUE(range_replay::is_rccl_thread_name("NCCL GIN P00"));
    EXPECT_TRUE(range_replay::is_rccl_thread_name("RCCL Worker"));

    EXPECT_FALSE(range_replay::is_rccl_thread_name(""));
    EXPECT_FALSE(range_replay::is_rccl_thread_name("main"));
    EXPECT_FALSE(range_replay::is_rccl_thread_name("worker-0"));
}

TEST(range_replay_rccl, rccl_api_scope_attributes_helper_dispatches_and_device_writes)
{
    ASSERT_TRUE(range_replay::open_range(101));
    auto* open = range_replay::current_range();
    ASSERT_NE(open, nullptr);
    range_replay::set_host_mode(*open);

    {
        range_replay::scoped_rccl_api_call rccl_scope{};

        // Simulate an ncclGroupEnd() asyncJobLaunch helper thread submitting RCCL collective
        // dispatches and a device copy while the range-owning thread is inside the RCCL API.
        std::thread{[&]() {
            range_replay::note_foreign_dispatch(kAgentA, /*rccl_attributed=*/true, 2);
            range_replay::note_device_write(kAgentA);
        }}.join();

        range_replay::fold_external_decline(*open);
        EXPECT_TRUE(open->record.eligible());
        EXPECT_EQ(open->record.observed_dispatch_count(), 2U);
        EXPECT_EQ(open->agent_id.handle, kAgentA);
        EXPECT_EQ(open->external->owning_device_writes.load(), 1U);

        // An unrelated non-RCCL kernel submitted by another thread while inside the RCCL API scope
        // must still decline the range.
        std::thread{[&]() {
            range_replay::note_foreign_dispatch(kAgentA, /*rccl_attributed=*/false, 1);
        }}.join();
    }

    auto taken = range_replay::range_context_t{};
    ASSERT_TRUE(range_replay::take_range(taken));
    EXPECT_FALSE(taken.record.eligible());
    EXPECT_EQ(taken.record.status(), ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
    EXPECT_EQ(taken.record.observed_dispatch_count(), 2U);
}

#if defined(__linux__)
TEST(range_replay_rccl, rccl_proxy_thread_does_not_decline_rccl_range_but_foreign_user_thread_does)
{
    ASSERT_TRUE(range_replay::open_range(102));
    auto* open = range_replay::current_range();
    ASSERT_NE(open, nullptr);
    range_replay::set_host_mode(*open);

    {
        range_replay::scoped_rccl_api_call rccl_scope{};
    }

    // After the RCCL API call returned, RCCL's background proxy thread may still issue SDMA/CE
    // progress copies or helper dispatches while the collective runs asynchronously on the stream.
    std::thread{[&]() {
        (void) pthread_setname_np(pthread_self(), "NCCL Progress00");
        EXPECT_TRUE(range_replay::is_rccl_internal_thread());
        range_replay::note_foreign_dispatch(kAgentA, /*rccl_attributed=*/false, 1);
        range_replay::note_device_write(kAgentA);
    }}.join();

    range_replay::fold_external_decline(*open);
    EXPECT_TRUE(open->record.eligible());
    EXPECT_EQ(open->record.observed_dispatch_count(), 1U);
    EXPECT_EQ(open->external->owning_device_writes.load(), 1U);

    // An unrelated user thread writing to device memory outside an RCCL API scope still declines.
    std::thread{[&]() {
        (void) pthread_setname_np(pthread_self(), "user-worker");
        EXPECT_FALSE(range_replay::is_rccl_internal_thread());
        range_replay::note_device_write(kAgentA);
    }}.join();

    auto taken = range_replay::range_context_t{};
    ASSERT_TRUE(range_replay::take_range(taken));
    EXPECT_FALSE(taken.record.eligible());
    EXPECT_EQ(taken.record.status(), ROCPROFILER_RANGE_REPLAY_STATUS_MEMORY_COPY_IN_RANGE);
}
#endif

TEST(range_replay_rccl, non_rccl_range_still_declines_attributed_foreign_dispatches)
{
    ASSERT_TRUE(range_replay::open_range(103));
    auto* open = range_replay::current_range();
    ASSERT_NE(open, nullptr);
    range_replay::set_host_mode(*open);

    // Never entered an RCCL API scope on this range, so even an RCCL-attributed foreign dispatch
    // from another thread breaks isolation and declines the range.
    std::thread{[&]() {
        range_replay::note_foreign_dispatch(kAgentA, /*rccl_attributed=*/true, 1);
    }}.join();

    auto taken = range_replay::range_context_t{};
    ASSERT_TRUE(range_replay::take_range(taken));
    EXPECT_FALSE(taken.record.eligible());
    EXPECT_EQ(taken.record.status(), ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH);
}
