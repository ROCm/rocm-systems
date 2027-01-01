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

// AIPROFSDK-1211: pending entries may be legitimate in-flight work, so the hub has no
// count cap; CTest pins the removed MAX_PENDING_PER_GPU knob to 1 to prove it is inert.

#include "lib/rocprofiler-sdk/kfd/dispatch_hub.hpp"
#include "lib/rocprofiler-sdk/kfd/doorbell_map.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

namespace
{
using namespace rocprofiler::kfd;

struct tracked_payload
{
    uint64_t id = 0;
};
using hub_t = DispatchHub<tracked_payload>;

void
reset_disable()
{
    signal_less_disable_latch().store(false);
}

correlation_key
key_of(uint32_t slot, uint32_t dispatch_id, uint32_t gpu = 0)
{
    return correlation_key{slot, dispatch_id, gpu};
}

window_ptr
mk_window(uint32_t slot, uint64_t t_open, uint64_t t_close = kWindowOpen)
{
    auto w    = std::make_shared<owner_window>();
    w->slot   = slot;
    w->t_open = t_open;
    w->t_close.store(t_close);
    return w;
}

hub_t::registration
reg_of(correlation_key key, window_ptr window, uint64_t corr_id, uint64_t payload_id = 0)
{
    auto r           = hub_t::registration{};
    r.key            = key;
    r.correlation_id = corr_id;
    r.window         = std::move(window);
    r.payload        = tracked_payload{payload_id};
    return r;
}
}  // namespace

// Guards the premise: the old knob is pinned to 1 for this binary.
TEST(HubNoCap, old_cap_env_is_pinned_to_one)
{
    const char* v = std::getenv("ROCPROFILER_KFD_DISPATCH_LOG_MAX_PENDING_PER_GPU");
    ASSERT_NE(v, nullptr);
    EXPECT_EQ(std::string{v}, "1");
}

// Many OPEN-window entries on one GPU are all admitted, one batch at a time. The
// old cap refused the second batch (live == cap and no closed-window victim).
TEST(HubNoCap, many_open_window_entries_on_one_gpu_admitted)
{
    reset_disable();
    constexpr uint32_t kCount = 10000;

    auto   hub      = hub_t{};
    auto   w        = mk_window(1, /*t_open=*/100);
    size_t admitted = 0;
    for(uint32_t i = 1; i <= kCount; ++i)
    {
        auto batch = std::vector<hub_t::registration>{};
        batch.emplace_back(reg_of(key_of(1, i), w, /*corr_id=*/i));
        if(hub.register_batch(std::move(batch))) ++admitted;
    }
    EXPECT_EQ(admitted, kCount) << "every open-window entry must be admitted";
    EXPECT_EQ(hub.pending_count(), kCount);
}

// A single batch larger than the old cap is admitted whole.
TEST(HubNoCap, batch_larger_than_old_cap_admitted)
{
    reset_disable();
    constexpr uint32_t kCount = 8;

    auto hub   = hub_t{};
    auto w     = mk_window(2, /*t_open=*/100);
    auto batch = std::vector<hub_t::registration>{};
    for(uint32_t i = 1; i <= kCount; ++i)
        batch.emplace_back(reg_of(key_of(2, i), w, /*corr_id=*/20 + i));
    EXPECT_TRUE(hub.register_batch(std::move(batch)));
    EXPECT_EQ(hub.pending_count(), kCount);
}

// Admitted entries, on more than one GPU, are still proven and removed by
// record_kernel_end, and none is ledgered as lost.
TEST(HubNoCap, admitted_entries_complete_via_record_kernel_end)
{
    reset_disable();
    constexpr uint32_t kPerGpu = 64;

    auto hub = hub_t{};
    for(uint32_t gpu = 0; gpu < 2; ++gpu)
    {
        auto w     = mk_window(3, /*t_open=*/100);
        auto batch = std::vector<hub_t::registration>{};
        for(uint32_t i = 1; i <= kPerGpu; ++i)
            batch.emplace_back(reg_of(key_of(3, i, gpu),
                                      w,
                                      /*corr_id=*/(gpu * 1000) + i,
                                      /*payload_id=*/(gpu * 1000) + i + 500));
        ASSERT_TRUE(hub.register_batch(std::move(batch))) << "gpu " << gpu;
    }
    ASSERT_EQ(hub.pending_count(), 2 * kPerGpu);

    for(uint32_t gpu = 0; gpu < 2; ++gpu)
    {
        for(uint32_t i = 1; i <= kPerGpu; ++i)
        {
            const auto key = key_of(3, i, gpu);
            auto       p   = hub.record_kernel_end(key, std::optional<uint64_t>{150}, 200, gpu);
            ASSERT_TRUE(p.has_value()) << "gpu " << gpu << " dispatch " << i;
            EXPECT_EQ(p->correlation_id, (gpu * 1000) + i);
            EXPECT_EQ(p->end_ticks, 200u);
            EXPECT_EQ(p->region, gpu);
            EXPECT_EQ(p->payload.id, (gpu * 1000) + i + 500) << "payload must match its entry";
            EXPECT_FALSE(hub.is_ledgered(p->correlation_id));
        }
    }
    EXPECT_EQ(hub.pending_count(), 0u) << "every proven entry left the hub";
}

// At old cap 1, a one-entry batch evicted the expired closed-window entry; now it stays
// pending until gc_closed_windows() reclaims it.
TEST(HubNoCap, registration_leaves_expired_closed_window_entry_to_gc)
{
    reset_disable();
    auto hub               = hub_t{};
    auto closed            = mk_window(4, /*t_open=*/100, /*t_close=*/200);
    closed->gc_deadline_ns = 1000;  // long past for any steady_now_ns()
    {
        auto batch = std::vector<hub_t::registration>{};
        batch.emplace_back(reg_of(key_of(4, 1), closed, /*corr_id=*/41));
        ASSERT_TRUE(hub.register_batch(std::move(batch)));
    }

    auto batch = std::vector<hub_t::registration>{};
    batch.emplace_back(reg_of(key_of(5, 1), mk_window(5, /*t_open=*/300), /*corr_id=*/51));
    EXPECT_TRUE(hub.register_batch(std::move(batch)));
    EXPECT_EQ(hub.pending_count(), 2u) << "registration evicted nothing";
    EXPECT_FALSE(hub.is_ledgered(41u)) << "registration ledgered nothing";

    auto [leaked, stats] = hub.gc_closed_windows(/*now_ns=*/2000);
    ASSERT_EQ(leaked.size(), 1u);
    EXPECT_EQ(leaked[0].correlation_id, 41u);
    EXPECT_EQ(stats.dispatches, 1u);
    EXPECT_TRUE(hub.is_ledgered(41u)) << "reclaimed and ledgered by gc";
    EXPECT_EQ(hub.pending_count(), 1u) << "the open-window entry is kept";
}
