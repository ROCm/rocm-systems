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

// Note on assertions: real interception records EVERY device allocation, including runtime-internal
// ones from kernel launches / hipMemcpy (the known over-capture behavior). Tests therefore assert
// deltas around their own hipMalloc/hipFree and check pointer membership, never absolute inventory
// sizes.

#include "snap_kernels.hpp"

#include "lib/rocprofiler-sdk/agent.hpp"
#include "lib/rocprofiler-sdk/hsa/agent_cache.hpp"
#include "lib/rocprofiler-sdk/hsa/hsa.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_snapshot.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/memory_tracker.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/utils.hpp"

#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

using namespace rocprofiler;
namespace mt   = kernel_replay::memory_tracker;
namespace msnp = kernel_replay::memory_snapshot;

namespace
{
rocprofiler_context_id_t g_ctx{};

void
tracing_noop(rocprofiler_callback_tracing_record_t /*record*/,
             rocprofiler_user_data_t* /*user_data*/,
             void* /*callback_data*/)
{}

int
tool_init(rocprofiler_client_finalize_t /*fini*/, void* /*tool_data*/)
{
    if(rocprofiler_create_context(&g_ctx) != ROCPROFILER_STATUS_SUCCESS) return -1;
    rocprofiler_configure_callback_tracing_service(
        g_ctx, ROCPROFILER_CALLBACK_TRACING_HSA_AMD_EXT_API, nullptr, 0, tracing_noop, nullptr);
    rocprofiler_start_context(g_ctx);
    return 0;
}

void
tool_fini(void* /*tool_data*/)
{}

rocprofiler_tool_configure_result_t*
configure(uint32_t /*version*/,
          const char* /*runtime_version*/,
          uint32_t /*priority*/,
          rocprofiler_client_id_t* id)
{
    id->name        = "kernel-replay-snapshot-test";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}

bool
ensure_live_tracking()
{
    static bool ok = [] {
        if(rocprofiler_force_configure(&configure) != ROCPROFILER_STATUS_SUCCESS) return false;
        if(hipInit(0) != hipSuccess) return false;
        int devs = 0;
        if(hipGetDeviceCount(&devs) != hipSuccess || devs == 0) return false;
        return true;
    }();
    // Tracking is normally enabled when a tool configures the KERNEL_REPLAY callback-tracing
    // service (rocprofiler_configure_callback_tracing_service). This unit test drives snap/restore
    // directly without that service, so enable it here (same statically-linked instance).
    if(ok) mt::set_tracking_enabled(true);
    return ok;
}

// ------------------------- device helpers -------------------------
// The GPU agent that owns the test's device allocations. Tests run with a single visible device, so
// the first GPU agent is the one hipMalloc allocates on.
hsa_agent_t
gpu_agent()
{
    for(const auto* rocp_agent : rocprofiler::agent::get_agents())
    {
        if(rocp_agent == nullptr || rocp_agent->type != ROCPROFILER_AGENT_TYPE_GPU) continue;
        if(auto hsa = rocprofiler::agent::get_hsa_agent(rocp_agent); hsa.has_value()) return *hsa;
    }
    return hsa_agent_t{.handle = 0};
}

bool
inventory_contains(void* p, hsa_agent_t agent)
{
    auto inv = mt::snap_inventory(agent);
    return inv.find(p) != inv.end();
}

std::optional<msnp::capture_context_t>
capture_context(hsa_agent_t agent, msnp::capture_mode mode, bool gpu_backend_available = true)
{
    auto cache = rocprofiler::agent::get_agent_cache(agent);
    if(!cache) return std::nullopt;
    return msnp::capture_context_t{
        agent,
        cache->near_cpu(),
        cache->gpu_pool(),
        cache->cpu_pool(),
        mode,
        gpu_backend_available,
    };
}

void
record_for_snapshot_test(void* ptr, size_t size, hsa_agent_t agent)
{
    mt::modify_inventory([&](auto& map) {
        map[ptr] = mt::alloc_info_t{size, agent};
        return true;
    });
}

void
unrecord_for_snapshot_test(void* ptr)
{
    mt::modify_inventory([&](auto& map) { return map.erase(ptr) > 0; });
}

std::vector<float>
read_device(const float* d, int n)
{
    std::vector<float> out(n);
    EXPECT_EQ(
        hipMemcpy(out.data(), d, static_cast<size_t>(n) * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    return out;
}

void
sync_ok()
{
    EXPECT_EQ(hipGetLastError(), hipSuccess);
    EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
}

void
launch_fill(float* d, float val, int n)
{
    kernel_launch::fill(d, val, n);
    sync_ok();
}

void
launch_iota(float* d, float base, int n)
{
    kernel_launch::iota(d, base, n);
    sync_ok();
}

void
launch_saxpy(float* y, const float* x, float a, int n)
{
    kernel_launch::saxpy(y, x, a, n);
    sync_ok();
}

void
launch_add(float* d, float delta, int n)
{
    kernel_launch::add(d, delta, n);
    sync_ok();
}

// 32 MB/buffer (8Mi floats). Large enough to exercise real multi-MB DMA snap/restore, yet well
// under the FP32 exact-integer limit (2^24) so `base + i` compares exactly. These snapshot tests
// also share a ctest RESOURCE_LOCK (see tests/CMakeLists.txt) so they never run concurrently with
// each other, bounding the 3-buffer test to ~192 MB device+host. At 256 MB/buffer, and unlocked,
// the 3-buffer restore_reverts_multiple_buffers test intermittently OOM'd/partial-copied on shared
// CI GPUs (single/double-buffer variants passed), producing zeroed tail regions after restore.
constexpr size_t N_ELEMS = 8U * 1024U * 1024U;
}  // namespace

// A plain hipMalloc must be captured automatically by the tracker the SDK installed on the live HSA
// table (no manual record_alloc), and hipFree must auto-remove it.
TEST(kernel_replay_snapshot, hipmalloc_autocaptured_and_freed)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U) << "no GPU agent found";

    const size_t before_alloc = mt::snap_inventory(agent).size();
    const size_t bytes        = N_ELEMS * sizeof(float);

    float* buffer = nullptr;

    ASSERT_EQ(hipMalloc(&buffer, bytes), hipSuccess);
    ASSERT_NE(buffer, nullptr);

    EXPECT_EQ(mt::snap_inventory(agent).size(), before_alloc + 1)
        << "hipMalloc was not auto-captured by the live-table tracker";
    EXPECT_TRUE(inventory_contains(buffer, agent))
        << "our device pointer is not in the auto-populated inventory";

    const size_t before_free = mt::snap_inventory(agent).size();
    ASSERT_EQ(hipFree(buffer), hipSuccess);
    EXPECT_EQ(mt::snap_inventory(agent).size(), before_free - 1) << "hipFree was not auto-removed";
    EXPECT_FALSE(inventory_contains(buffer, agent)) << "freed pointer still present in inventory";
}

// iota A -> snapshot -> (sanity A) -> in-place kernel mutation (sanity mutated) -> restore -> A.
TEST(kernel_replay_snapshot, restore_reverts_device_memory)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U) << "no GPU agent found";

    const size_t bytes = N_ELEMS * sizeof(float);

    float* buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, bytes), hipSuccess);  // auto-captured
    ASSERT_NE(buffer, nullptr);
    ASSERT_TRUE(inventory_contains(buffer, agent));

    launch_iota(buffer, 1.0f, N_ELEMS);
    {
        // sanity: device holds A
        auto a = read_device(buffer, N_ELEMS);
        for(size_t i = 0; i < N_ELEMS; ++i)
            ASSERT_FLOAT_EQ(a[i], 1.0f + i) << "pre-mutation elem " << i;
    }

    auto snapshot = msnp::snap(agent);

    launch_add(buffer, 9000.0f, N_ELEMS);
    {
        // control: mutation landed
        auto b = read_device(buffer, N_ELEMS);
        for(size_t i = 0; i < N_ELEMS; ++i)
            ASSERT_FLOAT_EQ(b[i], 9001.0f + i) << "mutated elem " << i;
    }

    ASSERT_TRUE(msnp::restore(snapshot));
    {
        // restore reverted to A
        auto a = read_device(buffer, N_ELEMS);
        for(size_t i = 0; i < N_ELEMS; ++i)
            ASSERT_FLOAT_EQ(a[i], 1.0f + i) << "post-restore elem " << i;
    }

    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

TEST(kernel_replay_snapshot, forced_gpu_arena_restores_device_memory)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int n      = 4096;
    float*        buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto ctx = capture_context(agent, msnp::capture_mode::force_gpu);
    ASSERT_TRUE(ctx.has_value());
    record_for_snapshot_test(buffer, n * sizeof(float), agent);
    launch_fill(buffer, 7.0f, n);

    auto snapshot = msnp::snap(*ctx);
    ASSERT_TRUE(snapshot.complete());
    ASSERT_EQ(snapshot.storage(), msnp::storage_kind::gpu_local);

    launch_fill(buffer, 19.0f, n);
    bool batch_called = false;
    ASSERT_TRUE(msnp::restore(snapshot, [&](const auto& gpu_regions) {
        batch_called = true;
        EXPECT_FALSE(gpu_regions.empty());
        for(const auto& copy : gpu_regions)
        {
            EXPECT_GT(copy.size, 0);
            EXPECT_NE(copy.source, nullptr);
            EXPECT_NE(copy.dest, nullptr);
            const auto status = hsa_memory_copy(copy.dest, copy.source, copy.size);
            if(status != HSA_STATUS_SUCCESS) return status;
        }
        return HSA_STATUS_SUCCESS;
    }));
    EXPECT_TRUE(batch_called);
    const auto restored = read_device(buffer, n);
    for(const auto value : restored)
        EXPECT_FLOAT_EQ(value, 7.0f);

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

TEST(kernel_replay_snapshot, forced_gpu_arena_captures_through_batch_copy)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int n      = 4096;
    float*        buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto ctx = capture_context(agent, msnp::capture_mode::force_gpu);
    ASSERT_TRUE(ctx.has_value());
    record_for_snapshot_test(buffer, n * sizeof(float), agent);
    launch_fill(buffer, 7.0f, n);

    bool batch_called = false;
    auto snapshot     = msnp::snap(*ctx, [&](const auto& gpu_regions) {
        batch_called = true;
        EXPECT_FALSE(gpu_regions.empty());
        for(const auto& copy : gpu_regions)
        {
            const auto status = hsa_memory_copy(copy.dest, copy.source, copy.size);
            if(status != HSA_STATUS_SUCCESS) return status;
        }
        return HSA_STATUS_SUCCESS;
    });
    ASSERT_TRUE(snapshot.complete());
    ASSERT_EQ(snapshot.storage(), msnp::storage_kind::gpu_local);
    EXPECT_TRUE(batch_called);

    launch_fill(buffer, 19.0f, n);
    ASSERT_TRUE(msnp::restore(snapshot));
    const auto restored = read_device(buffer, n);
    for(const auto value : restored)
        EXPECT_FLOAT_EQ(value, 7.0f);

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

TEST(kernel_replay_snapshot, releasing_the_kept_gpu_arena_frees_it)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int n      = 4096;
    float*        buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto ctx = capture_context(agent, msnp::capture_mode::automatic);
    ASSERT_TRUE(ctx.has_value());
    record_for_snapshot_test(buffer, n * sizeof(float), agent);
    launch_fill(buffer, 7.0f, n);

    {
        auto snapshot =
            msnp::snap(*ctx, msnp::storage_budgets_t{512U * 1024U * 1024U, 512U * 1024U * 1024U});
        ASSERT_TRUE(snapshot.complete());
        ASSERT_EQ(snapshot.storage(), msnp::storage_kind::gpu_local);
    }
    EXPECT_GT(msnp::kept_arena_bytes(ctx->gpu_pool, agent), 0U);

    msnp::release_kept_arena(ctx->gpu_pool, agent);
    EXPECT_EQ(msnp::kept_arena_bytes(ctx->gpu_pool, agent), 0U);

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

// A snapshot limited to one memory takes over an arena an earlier replay kept, and frees it.
TEST(kernel_replay_snapshot, forced_snapshots_keep_no_arena_once_they_end)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int    n      = 4096;
    constexpr size_t room   = 512U * 1024U * 1024U;
    float*           buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto automatic   = capture_context(agent, msnp::capture_mode::automatic);
    const auto device_only = capture_context(agent, msnp::capture_mode::force_gpu);
    const auto host_only   = capture_context(agent, msnp::capture_mode::force_pinned);
    ASSERT_TRUE(automatic.has_value());
    ASSERT_TRUE(device_only.has_value());
    ASSERT_TRUE(host_only.has_value());
    record_for_snapshot_test(buffer, n * sizeof(float), agent);
    launch_fill(buffer, 7.0f, n);

    {
        auto kept = msnp::snap(*automatic, msnp::storage_budgets_t{room, room});
        ASSERT_TRUE(kept.complete());
        ASSERT_EQ(kept.storage(), msnp::storage_kind::gpu_local);
    }
    ASSERT_GT(msnp::kept_arena_bytes(automatic->gpu_pool, agent), 0U);
    {
        auto snapshot = msnp::snap(*device_only);
        ASSERT_TRUE(snapshot.complete());
        EXPECT_EQ(snapshot.storage(), msnp::storage_kind::gpu_local);
    }
    EXPECT_EQ(msnp::kept_arena_bytes(device_only->gpu_pool, agent), 0U);

    {
        auto kept = msnp::snap(*automatic, msnp::storage_budgets_t{0, room});
        ASSERT_TRUE(kept.complete());
        ASSERT_EQ(kept.storage(), msnp::storage_kind::pinned_host);
    }
    ASSERT_GT(msnp::kept_arena_bytes(automatic->pinned_pool, agent), 0U);
    {
        auto snapshot = msnp::snap(*host_only);
        ASSERT_TRUE(snapshot.complete());
        EXPECT_EQ(snapshot.storage(), msnp::storage_kind::pinned_host);
    }
    EXPECT_EQ(msnp::kept_arena_bytes(host_only->pinned_pool, agent), 0U);

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

// GPUs share the host pool, so an arena kept there belongs to the agent that allocated it, and only
// it: another agent's key sees none of it and cannot free it.
TEST(kernel_replay_snapshot, kept_arenas_belong_to_one_agent)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int n      = 4096;
    float*        buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto ctx = capture_context(agent, msnp::capture_mode::automatic);
    ASSERT_TRUE(ctx.has_value());
    // With one GPU visible, the CPU agent stands in for another agent of the shared host pool.
    const auto other = ctx->cpu_agent;
    ASSERT_NE(other.handle, agent.handle);
    record_for_snapshot_test(buffer, n * sizeof(float), agent);
    launch_fill(buffer, 7.0f, n);

    {
        auto snapshot = msnp::snap(*ctx, msnp::storage_budgets_t{0, 512U * 1024U * 1024U});
        ASSERT_TRUE(snapshot.complete());
        ASSERT_EQ(snapshot.storage(), msnp::storage_kind::pinned_host);
    }
    const auto kept = msnp::kept_arena_bytes(ctx->pinned_pool, agent);
    EXPECT_GT(kept, 0U);
    EXPECT_EQ(msnp::kept_arena_bytes(ctx->pinned_pool, other), 0U);

    msnp::release_kept_arena(ctx->pinned_pool, other);
    EXPECT_EQ(msnp::kept_arena_bytes(ctx->pinned_pool, agent), kept);

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

// The SDK's own limits apply only when it chooses where the snapshot goes. A mode the tool chose
// may use all of its memory, apart from the 5% of free device memory left for the replayed kernel.
TEST(kernel_replay_snapshot, tool_chosen_modes_drop_the_sdk_size_limits)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    float* buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto automatic   = capture_context(agent, msnp::capture_mode::automatic);
    const auto device_only = capture_context(agent, msnp::capture_mode::force_gpu);
    const auto host_only   = capture_context(agent, msnp::capture_mode::force_pinned);
    const auto both        = capture_context(agent, msnp::capture_mode::gpu_then_pinned);
    ASSERT_TRUE(automatic.has_value());
    ASSERT_TRUE(device_only.has_value());
    ASSERT_TRUE(host_only.has_value());
    ASSERT_TRUE(both.has_value());

    size_t gpu_pool_size = 0;
    size_t pinned_max    = 0;
    ASSERT_EQ(hsa_amd_memory_pool_get_info(
                  automatic->gpu_pool, HSA_AMD_MEMORY_POOL_INFO_SIZE, &gpu_pool_size),
              HSA_STATUS_SUCCESS);
    ASSERT_EQ(hsa_amd_memory_pool_get_info(
                  automatic->pinned_pool, HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE, &pinned_max),
              HSA_STATUS_SUCCESS);

    const auto chosen = msnp::plan_budgets(*automatic);
    EXPECT_LE(chosen.gpu_bytes, gpu_pool_size / 2);
    EXPECT_LE(chosen.host_bytes, pinned_max);

    const auto host_budgets = msnp::plan_budgets(*host_only);
    EXPECT_EQ(host_budgets.gpu_bytes, 0U);
    EXPECT_EQ(host_budgets.host_bytes, pinned_max);

    EXPECT_EQ(msnp::plan_budgets(*device_only).host_bytes, 0U);
    EXPECT_EQ(msnp::plan_budgets(*both).host_bytes, pinned_max);

    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

TEST(kernel_replay_snapshot, tool_chosen_device_budget_is_not_capped_at_half_the_device)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    float* buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto device_only = capture_context(agent, msnp::capture_mode::force_gpu);
    const auto both        = capture_context(agent, msnp::capture_mode::gpu_then_pinned);
    ASSERT_TRUE(device_only.has_value());
    ASSERT_TRUE(both.has_value());

    size_t   pool_size = 0;
    size_t   alloc_max = 0;
    uint64_t available = 0;
    ASSERT_EQ(hsa_amd_memory_pool_get_info(
                  device_only->gpu_pool, HSA_AMD_MEMORY_POOL_INFO_SIZE, &pool_size),
              HSA_STATUS_SUCCESS);
    ASSERT_EQ(hsa_amd_memory_pool_get_info(
                  device_only->gpu_pool, HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE, &alloc_max),
              HSA_STATUS_SUCCESS);
    ASSERT_EQ(
        hsa_agent_get_info(
            agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MEMORY_AVAIL), &available),
        HSA_STATUS_SUCCESS);
    ASSERT_EQ(hipFree(buffer), hipSuccess);

    const auto half_device = pool_size / 2;
    const auto margin      = size_t{64} << 20;
    if(alloc_max <= half_device + margin || available - available / 20 <= half_device + margin)
        GTEST_SKIP() << "needs a GPU whose free memory and largest allocation are well over half "
                        "of its memory";

    EXPECT_GT(msnp::plan_budgets(*device_only).gpu_bytes, half_device);
    EXPECT_GT(msnp::plan_budgets(*both).gpu_bytes, half_device);
}

TEST(kernel_replay_snapshot, host_only_snapshot_stays_out_of_device_memory)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int n      = 4096;
    float*        buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto ctx = capture_context(agent, msnp::capture_mode::force_pinned);
    ASSERT_TRUE(ctx.has_value());
    record_for_snapshot_test(buffer, n * sizeof(float), agent);
    launch_fill(buffer, 7.0f, n);

    // The budgets leave room on the GPU, which host-only must not use.
    auto snapshot =
        msnp::snap(*ctx, msnp::storage_budgets_t{512U * 1024U * 1024U, 512U * 1024U * 1024U});
    ASSERT_TRUE(snapshot.complete());
    EXPECT_EQ(snapshot.storage(), msnp::storage_kind::pinned_host);
    EXPECT_EQ(snapshot.stored_bytes(msnp::storage_kind::gpu_local), 0U);

    launch_fill(buffer, 19.0f, n);
    ASSERT_TRUE(msnp::restore(snapshot));
    for(const auto value : read_device(buffer, n))
        EXPECT_FLOAT_EQ(value, 7.0f);

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

TEST(kernel_replay_snapshot, device_only_snapshot_that_does_not_fit_is_declined)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int n      = 4096;
    float*        buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto ctx = capture_context(agent, msnp::capture_mode::force_gpu);
    ASSERT_TRUE(ctx.has_value());
    record_for_snapshot_test(buffer, n * sizeof(float), agent);

    // The GPU budget is smaller than the buffer; the room left in host memory must not be used.
    const auto snapshot =
        msnp::snap(*ctx, msnp::storage_budgets_t{8U * 1024U, 512U * 1024U * 1024U});
    EXPECT_FALSE(snapshot.complete());
    EXPECT_EQ(snapshot.status, msnp::capture_status::unavailable);

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

TEST(kernel_replay_snapshot, host_only_snapshot_that_does_not_fit_is_declined)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int n      = 4096;
    float*        buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto ctx = capture_context(agent, msnp::capture_mode::force_pinned);
    ASSERT_TRUE(ctx.has_value());
    record_for_snapshot_test(buffer, n * sizeof(float), agent);

    // The host budget is smaller than the buffer; the room left on the GPU must not be used.
    const auto snapshot =
        msnp::snap(*ctx, msnp::storage_budgets_t{512U * 1024U * 1024U, 8U * 1024U});
    EXPECT_FALSE(snapshot.complete());
    EXPECT_EQ(snapshot.status, msnp::capture_status::unavailable);

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

TEST(kernel_replay_snapshot, unavailable_gpu_backend_falls_back_to_one_pinned_arena)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int n      = 4096;
    float*        buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    ASSERT_NE(agent.handle, 0U);
    const auto ctx =
        capture_context(agent, msnp::capture_mode::automatic, /*gpu_backend_available=*/false);
    ASSERT_TRUE(ctx.has_value());
    record_for_snapshot_test(buffer, n * sizeof(float), agent);
    launch_fill(buffer, 11.0f, n);

    auto snapshot = msnp::snap(*ctx);
    ASSERT_TRUE(snapshot.complete());
    ASSERT_EQ(snapshot.storage(), msnp::storage_kind::pinned_host);
    ASSERT_EQ(snapshot.segments.size(), 1);

    launch_fill(buffer, 23.0f, n);
    bool continuation_called = false;
    ASSERT_TRUE(msnp::restore(snapshot, [&](const auto& gpu_regions) {
        EXPECT_TRUE(gpu_regions.empty());
        continuation_called = true;
        return HSA_STATUS_SUCCESS;
    }));
    EXPECT_TRUE(continuation_called);
    const auto restored = read_device(buffer, n);
    for(const auto value : restored)
        EXPECT_FLOAT_EQ(value, 11.0f);

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

TEST(kernel_replay_snapshot, failed_gpu_materialization_replans_all_regions_for_pinned_host)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int n      = 4096;
    float*        buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    record_for_snapshot_test(buffer, n * sizeof(float), agent);
    launch_fill(buffer, 13.0f, n);

    auto ctx = capture_context(agent, msnp::capture_mode::automatic);
    ASSERT_TRUE(ctx.has_value());
    ctx->gpu_pool.handle = 0;

    auto snapshot =
        msnp::snap(*ctx, msnp::storage_budgets_t{64U * 1024U * 1024U, 512U * 1024U * 1024U});
    ASSERT_TRUE(snapshot.complete());
    EXPECT_EQ(snapshot.storage(), msnp::storage_kind::pinned_host);
    ASSERT_EQ(snapshot.segments.size(), 1);

    launch_fill(buffer, 31.0f, n);
    ASSERT_TRUE(msnp::restore(snapshot));
    const auto restored = read_device(buffer, n);
    for(const auto value : restored)
        EXPECT_FLOAT_EQ(value, 13.0f);

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

TEST(kernel_replay_snapshot, planned_regions_materialize_into_gpu_and_pinned_arenas)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int              n     = 2 * 1024 * 1024;
    constexpr size_t           bytes = static_cast<size_t>(n) * sizeof(float);
    std::array<float*, 3>      buffers{};
    const std::array<float, 3> original = {3.0f, 5.0f, 7.0f};

    hsa_agent_t agent{.handle = 0};
    for(size_t i = 0; i < buffers.size(); ++i)
    {
        ASSERT_EQ(hipMalloc(&buffers[i], bytes), hipSuccess);
        const auto allocation = mt::query_alloc(buffers[i]);
        ASSERT_TRUE(allocation.trackable);
        if(agent.handle == 0) agent = allocation.agent;
        ASSERT_EQ(allocation.agent.handle, agent.handle);
        record_for_snapshot_test(buffers[i], bytes, agent);
        launch_fill(buffers[i], original[i], n);
    }

    auto ctx = capture_context(agent, msnp::capture_mode::automatic);
    ASSERT_TRUE(ctx.has_value());

    auto snapshot =
        msnp::snap(*ctx, msnp::storage_budgets_t{10U * 1024U * 1024U, 512U * 1024U * 1024U});
    ASSERT_TRUE(snapshot.complete());
    ASSERT_EQ(snapshot.storage(), msnp::storage_kind::mixed);
    ASSERT_EQ(snapshot.segments.size(), 2);

    // A buffer cut at the GPU budget starts on the GPU, so its pinned part is found by offset.
    size_t                               gpu_extents  = 0;
    size_t                               host_extents = 0;
    std::array<std::optional<size_t>, 3> pinned_offsets{};
    for(const auto& extent : snapshot.extents)
    {
        const auto kind = snapshot.segments.at(extent.segment_index).backing.kind();
        if(kind == msnp::storage_kind::gpu_local)
            ++gpu_extents;
        else if(kind == msnp::storage_kind::pinned_host)
        {
            ++host_extents;
            const auto* live = snapshot.regions.at(extent.region_index).live_address;
            for(size_t i = 0; i < buffers.size(); ++i)
                if(live == buffers[i]) pinned_offsets[i] = extent.region_offset / sizeof(float);
        }
    }
    EXPECT_GT(gpu_extents, 0);
    EXPECT_GT(host_extents, 0);
    EXPECT_TRUE(std::any_of(pinned_offsets.begin(), pinned_offsets.end(), [](const auto& offset) {
        return offset.has_value();
    }));

    for(auto* buffer : buffers)
        launch_fill(buffer, 29.0f, n);

    size_t callback_count = 0;
    ASSERT_TRUE(msnp::restore(snapshot, [&](const auto& gpu_regions) {
        ++callback_count;
        EXPECT_EQ(gpu_regions.size(), gpu_extents);
        // Pinned extents must be restored synchronously before the GPU batch/target continuation.
        for(size_t i = 0; i < buffers.size(); ++i)
        {
            if(!pinned_offsets[i]) continue;
            const auto sample = read_device(buffers[i] + *pinned_offsets[i], 64);
            for(const auto value : sample)
                EXPECT_FLOAT_EQ(value, original[i]);
        }
        for(const auto& copy : gpu_regions)
        {
            const auto status = hsa_memory_copy(copy.dest, copy.source, copy.size);
            if(status != HSA_STATUS_SUCCESS) return status;
        }
        return HSA_STATUS_SUCCESS;
    }));
    EXPECT_EQ(callback_count, 1);

    for(size_t i = 0; i < buffers.size(); ++i)
    {
        const auto restored = read_device(buffers[i], n);
        for(const auto value : restored)
            ASSERT_FLOAT_EQ(value, original[i]);
        unrecord_for_snapshot_test(buffers[i]);
        ASSERT_EQ(hipFree(buffers[i]), hipSuccess);
    }
}

// A region larger than what is left of the GPU budget is cut on a tile boundary: the front stays on
// the GPU and the rest goes to pinned host memory. Both restores put each piece back where it came
// from. Regions are placed in address order, so the GPU budget leaves the buffer 8 MiB + 1000 bytes
// after the regions below it, such as the device heap HIP allocates for kernels built without
// optimization.
TEST(kernel_replay_snapshot, region_over_the_gpu_budget_is_cut_into_pinned_host)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int    n                    = static_cast<int>(N_ELEMS);
    constexpr size_t bytes                = N_ELEMS * sizeof(float);
    constexpr size_t gpu_bytes_for_buffer = 8U * 1024U * 1024U + 1000U;
    constexpr size_t host_bytes           = 512U * 1024U * 1024U;
    constexpr size_t tile                 = 16U * 1024U;

    float* buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, bytes), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    record_for_snapshot_test(buffer, bytes, allocation.agent);

    auto ctx = capture_context(allocation.agent, msnp::capture_mode::automatic);
    ASSERT_TRUE(ctx.has_value());

    const auto copy_all = [](const auto& regions) {
        for(const auto& copy : regions)
        {
            const auto status = hsa_memory_copy(copy.dest, copy.source, copy.size);
            if(status != HSA_STATUS_SUCCESS) return status;
        }
        return HSA_STATUS_SUCCESS;
    };

    for(const bool batched : {false, true})
    {
        SCOPED_TRACE(batched ? "captured through a batch callback" : "captured directly");
        launch_iota(buffer, 1.0f, n);

        // A snapshot that keeps everything in pinned memory lists the regions below the buffer.
        auto below = size_t{0};
        {
            const auto probe = msnp::snap(*ctx, msnp::storage_budgets_t{0, host_bytes});
            ASSERT_TRUE(probe.complete());
            for(const auto& region : probe.regions)
                if(std::less<>{}(region.live_address, static_cast<void*>(buffer)))
                    below += region.size;
        }

        const auto budgets  = msnp::storage_budgets_t{below + gpu_bytes_for_buffer, host_bytes};
        auto       snapshot = msnp::snap(
            *ctx, budgets, batched ? msnp::batch_copy_fn_t{copy_all} : msnp::batch_copy_fn_t{});
        ASSERT_TRUE(snapshot.complete());

        auto pieces = std::vector<msnp::snapshot_extent_t>{};
        for(const auto& extent : snapshot.extents)
            if(snapshot.regions.at(extent.region_index).live_address == buffer)
                pieces.push_back(extent);
        const auto kind = [&](const msnp::snapshot_extent_t& extent) {
            return snapshot.segments.at(extent.segment_index).backing.kind();
        };
        ASSERT_EQ(pieces.size(), 2);
        EXPECT_EQ(kind(pieces[0]), msnp::storage_kind::gpu_local);
        EXPECT_EQ(pieces[0].region_offset, 0);
        EXPECT_GT(pieces[0].size, 0);
        EXPECT_EQ(pieces[0].size % tile, 0);
        EXPECT_EQ(kind(pieces[1]), msnp::storage_kind::pinned_host);
        EXPECT_EQ(pieces[1].region_offset, pieces[0].size);
        EXPECT_EQ(pieces[0].size + pieces[1].size, bytes);

        launch_fill(buffer, 29.0f, n);
        ASSERT_TRUE(batched ? msnp::restore(snapshot, copy_all) : msnp::restore(snapshot));
        const auto restored = read_device(buffer, n);
        for(int i = 0; i < n; ++i)
            ASSERT_FLOAT_EQ(restored[i], 1.0f + static_cast<float>(i)) << "at element " << i;
    }

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

// With batch callbacks, the blit copies the pinned arena too: nothing is copied around them.
TEST(kernel_replay_snapshot, batch_callbacks_copy_pinned_extents_too)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int              n     = 2 * 1024 * 1024;
    constexpr size_t           bytes = static_cast<size_t>(n) * sizeof(float);
    std::array<float*, 3>      buffers{};
    const std::array<float, 3> original = {3.0f, 5.0f, 7.0f};

    hsa_agent_t agent{.handle = 0};
    for(size_t i = 0; i < buffers.size(); ++i)
    {
        ASSERT_EQ(hipMalloc(&buffers[i], bytes), hipSuccess);
        const auto allocation = mt::query_alloc(buffers[i]);
        ASSERT_TRUE(allocation.trackable);
        if(agent.handle == 0) agent = allocation.agent;
        record_for_snapshot_test(buffers[i], bytes, agent);
        launch_fill(buffers[i], original[i], n);
    }

    auto ctx = capture_context(agent, msnp::capture_mode::automatic);
    ASSERT_TRUE(ctx.has_value());

    size_t     captured = 0;
    const auto copy_all = [&](const auto& regions) {
        captured += regions.size();
        for(const auto& copy : regions)
        {
            const auto status = hsa_memory_copy(copy.dest, copy.source, copy.size);
            if(status != HSA_STATUS_SUCCESS) return status;
        }
        return HSA_STATUS_SUCCESS;
    };
    auto snapshot = msnp::snap(
        *ctx, msnp::storage_budgets_t{10U * 1024U * 1024U, 512U * 1024U * 1024U}, copy_all);
    ASSERT_TRUE(snapshot.complete());
    ASSERT_EQ(snapshot.storage(), msnp::storage_kind::mixed);
    EXPECT_TRUE(snapshot.batched);
    EXPECT_EQ(captured, snapshot.extents.size());
    EXPECT_GT(snapshot.stored_bytes(msnp::storage_kind::gpu_local), 0);
    EXPECT_GT(snapshot.stored_bytes(msnp::storage_kind::pinned_host), 0);
    EXPECT_EQ(snapshot.stored_bytes(msnp::storage_kind::gpu_local) +
                  snapshot.stored_bytes(msnp::storage_kind::pinned_host),
              snapshot.footprint_bytes());

    for(auto* buffer : buffers)
        launch_fill(buffer, 29.0f, n);

    size_t restored = 0;
    ASSERT_TRUE(msnp::restore(snapshot, [&](const auto& regions) {
        restored = regions.size();
        return copy_all(regions);
    }));
    EXPECT_EQ(restored, snapshot.extents.size());

    for(size_t i = 0; i < buffers.size(); ++i)
    {
        const auto values = read_device(buffers[i], n);
        for(const auto value : values)
            ASSERT_FLOAT_EQ(value, original[i]);
        unrecord_for_snapshot_test(buffers[i]);
        ASSERT_EQ(hipFree(buffers[i]), hipSuccess);
    }
}

// Every change to the inventory counts, and a change that changes nothing does not.
TEST(kernel_replay_snapshot, inventory_generation_counts_changes)
{
    auto       entry  = 0;
    void*      ptr    = &entry;
    const auto before = mt::inventory_generation();

    record_for_snapshot_test(ptr, sizeof(entry), hsa_agent_t{.handle = 1});
    EXPECT_EQ(mt::inventory_generation(), before + 1);
    mt::modify_inventory([](auto&) { return false; });
    EXPECT_EQ(mt::inventory_generation(), before + 1);
    unrecord_for_snapshot_test(ptr);
    EXPECT_EQ(mt::inventory_generation(), before + 2);
    unrecord_for_snapshot_test(ptr);
    EXPECT_EQ(mt::inventory_generation(), before + 2);
}

// A replay looks at its captured regions again only after the inventory changes. Another
// allocation leaves them all live; freeing one makes with_captured_regions() decline, and
// restore() skip it.
TEST(kernel_replay_snapshot, captured_regions_checked_after_the_inventory_changes)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int         n = 4096;
    std::array<float*, 3> buffers{};
    hsa_agent_t           agent{.handle = 0};
    for(auto*& buffer : buffers)
    {
        ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
        const auto allocation = mt::query_alloc(buffer);
        ASSERT_TRUE(allocation.trackable);
        agent = allocation.agent;
        launch_fill(buffer, 11.0f, n);
    }
    record_for_snapshot_test(buffers[0], n * sizeof(float), agent);
    record_for_snapshot_test(buffers[1], n * sizeof(float), agent);
    unrecord_for_snapshot_test(buffers[2]);

    const auto ctx = capture_context(agent, msnp::capture_mode::force_gpu);
    ASSERT_TRUE(ctx.has_value());
    auto snapshot = msnp::snap(*ctx);
    ASSERT_TRUE(snapshot.complete());

    auto       uses = 0;
    const auto use  = [&]() {
        ++uses;
        return HSA_STATUS_SUCCESS;
    };
    auto status = msnp::with_captured_regions(snapshot, use);
    ASSERT_TRUE(status.has_value());
    EXPECT_EQ(*status, HSA_STATUS_SUCCESS);

    record_for_snapshot_test(buffers[2], n * sizeof(float), agent);
    EXPECT_NE(mt::inventory_generation(), snapshot.inventory_generation);
    status = msnp::with_captured_regions(snapshot, use);
    ASSERT_TRUE(status.has_value());
    EXPECT_EQ(uses, 2);

    unrecord_for_snapshot_test(buffers[1]);
    status = msnp::with_captured_regions(snapshot, use);
    EXPECT_FALSE(status.has_value());
    EXPECT_EQ(uses, 2);

    launch_fill(buffers[0], 23.0f, n);
    launch_fill(buffers[1], 23.0f, n);
    ASSERT_TRUE(msnp::restore(snapshot, [&](const auto& regions) {
        for(const auto& copy : regions)
        {
            const auto copy_status = hsa_memory_copy(copy.dest, copy.source, copy.size);
            if(copy_status != HSA_STATUS_SUCCESS) return copy_status;
        }
        return HSA_STATUS_SUCCESS;
    }));
    for(const auto value : read_device(buffers[0], n))
        ASSERT_FLOAT_EQ(value, 11.0f);
    for(const auto value : read_device(buffers[1], n))
        ASSERT_FLOAT_EQ(value, 23.0f);

    unrecord_for_snapshot_test(buffers[0]);
    unrecord_for_snapshot_test(buffers[2]);
    for(auto* buffer : buffers)
        ASSERT_EQ(hipFree(buffer), hipSuccess);
}

TEST(kernel_replay_snapshot, unavailable_gpu_and_pinned_arenas_decline_capture)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    constexpr int n      = 4096;
    float*        buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, n * sizeof(float)), hipSuccess);
    const auto allocation = mt::query_alloc(buffer);
    ASSERT_TRUE(allocation.trackable);
    const auto agent = allocation.agent;
    record_for_snapshot_test(buffer, n * sizeof(float), agent);

    const auto snapshot = msnp::snap(msnp::capture_context_t{
        agent,
        hsa_agent_t{.handle = 0},
        hsa_amd_memory_pool_t{.handle = 0},
        hsa_amd_memory_pool_t{.handle = 0},
        msnp::capture_mode::automatic,
        false,
    });

    EXPECT_FALSE(snapshot.complete());
    EXPECT_EQ(snapshot.status, msnp::capture_status::unavailable);
    EXPECT_TRUE(snapshot.segments.empty());
    EXPECT_TRUE(snapshot.extents.empty());

    unrecord_for_snapshot_test(buffer);
    ASSERT_EQ(hipFree(buffer), hipSuccess);
}

// Restoring between passes must stop an in-place kernel from accumulating: N saxpy passes with a
// restore each should net one application (y0 + a), not N. A no-op restore would leave y0 + N*a.
// The saxpy kernel also bumps a __device__ module global once per pass, so this covers both tracked
// buffer restore AND untracked module-variable restore (snap()'s HSA_SYMBOL_KIND_VARIABLE path).
TEST(kernel_replay_snapshot, restore_prevents_inplace_accumulation_across_passes)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U) << "no GPU agent found";

    constexpr int   passes = 5;
    constexpr float y0     = 100.0f;
    constexpr float a      = 2.0f;  // x == 1 -> each saxpy pass adds exactly `a`
    const size_t    bytes  = N_ELEMS * sizeof(float);

    float* x = nullptr;
    float* y = nullptr;
    ASSERT_EQ(hipMalloc(&x, bytes), hipSuccess);
    ASSERT_EQ(hipMalloc(&y, bytes), hipSuccess);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    launch_fill(x, 1.0f, N_ELEMS);
    launch_fill(y, y0, N_ELEMS);

    // Seed the __device__ module counter so snap() captures a known baseline (0); the saxpy kernel
    // bumps it once per pass, so a working module-variable restore keeps it at 0 across passes.
    kernel_launch::set_module_counter(0);

    auto snapshot = msnp::snap(agent);

    for(int pass = 0; pass < passes; ++pass)
    {
        launch_saxpy(y, x, a, N_ELEMS);
        {
            // sensitivity: buffer mutation landed this pass
            auto mutated = read_device(y, N_ELEMS);
            for(size_t i = 0; i < N_ELEMS; ++i)
                ASSERT_FLOAT_EQ(mutated[i], y0 + a) << "pass " << pass << " elem " << i;
            // and the __device__ module global was bumped this pass
            ASSERT_EQ(kernel_launch::read_module_counter(), 1)
                << "module counter after saxpy, pass " << pass;
        }

        ASSERT_TRUE(msnp::restore(snapshot));
        {
            // restore reverts to snapped inputs -- no accumulation into the next pass
            auto reverted = read_device(y, N_ELEMS);
            for(size_t i = 0; i < N_ELEMS; ++i)
                ASSERT_FLOAT_EQ(reverted[i], y0) << "post-restore pass " << pass << " elem " << i;
            // the module global was reverted too (not just the buffer)
            ASSERT_EQ(kernel_launch::read_module_counter(), 0)
                << "module counter post-restore, pass " << pass;
        }
    }

    {  // after N passes the buffer is exactly the snapped inputs, not y0 + N*a
        auto final_state = read_device(y, N_ELEMS);
        for(size_t i = 0; i < N_ELEMS; ++i)
            ASSERT_FLOAT_EQ(final_state[i], y0) << "final elem " << i;
    }
    EXPECT_EQ(kernel_launch::read_module_counter(), 0)
        << "final module counter accumulated across passes instead of being restored";

    ASSERT_EQ(hipFree(y), hipSuccess);
    ASSERT_EQ(hipFree(x), hipSuccess);
}

// A single snapshot must revert every tracked device allocation the test created, not just one.
TEST(kernel_replay_snapshot, restore_reverts_multiple_buffers)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U) << "no GPU agent found";

    const size_t bytes = N_ELEMS * sizeof(float);

    constexpr int                  kBufs = 3;
    std::array<float*, kBufs>      buffers{};
    const std::array<float, kBufs> base = {1.0f, 100.0f, 10000.0f};

    for(int b = 0; b < kBufs; ++b)
    {
        ASSERT_EQ(hipMalloc(&buffers[b], bytes), hipSuccess);  // auto-captured
        ASSERT_NE(buffers[b], nullptr);
        launch_iota(buffers[b], base[b], N_ELEMS);
    }

    auto snapshot = msnp::snap(agent);

    for(int b = 0; b < kBufs; ++b)
    {
        launch_add(buffers[b], 77000.0f, N_ELEMS);
    }

    for(int b = 0; b < kBufs; ++b)
    {
        // sensitivity: mutations landed on every buffer
        auto mutated = read_device(buffers[b], N_ELEMS);
        for(size_t i = 0; i < N_ELEMS; ++i)
            ASSERT_FLOAT_EQ(mutated[i], base[b] + 77000.0f + i) << "buf " << b << " elem " << i;
    }

    ASSERT_TRUE(msnp::restore(snapshot));

    for(int b = 0; b < kBufs; ++b)
    {
        // every buffer reverted to its own pattern
        auto reverted = read_device(buffers[b], N_ELEMS);
        for(size_t i = 0; i < N_ELEMS; ++i)
            ASSERT_FLOAT_EQ(reverted[i], base[b] + i) << "restored buf " << b << " elem " << i;
    }

    for(int b = 0; b < kBufs; ++b)
        ASSERT_EQ(hipFree(buffers[b]), hipSuccess);
}

// The tracking gate must fully suppress inventory population: a hipMalloc made while tracking is
// disabled must not be recorded (the fast-path check in the wrappers).
TEST(kernel_replay_snapshot, disabled_tracking_records_nothing)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U) << "no GPU agent found";

    const size_t bytes = 4096 * sizeof(float);

    ASSERT_EQ(mt::set_tracking_enabled(false), false);
    const size_t before = mt::snap_inventory(agent).size();

    float* d = nullptr;
    ASSERT_EQ(hipMalloc(&d, bytes), hipSuccess);
    ASSERT_NE(d, nullptr);
    EXPECT_EQ(mt::snap_inventory(agent).size(), before)
        << "allocation recorded while tracking disabled";
    EXPECT_FALSE(inventory_contains(d, agent)) << "disabled tracking still recorded the pointer";

    // restore the gate before freeing (and for subsequent tests)
    ASSERT_EQ(mt::set_tracking_enabled(true), true);
    ASSERT_EQ(hipFree(d), hipSuccess);
}

// Snapshots must exclude kernarg (restoring it mid-kernel faults the GPU) and host/CPU memory.
// query_alloc drops kernarg/fine-grained at record time; snap_inventory() scopes out other agents.
TEST(kernel_replay_snapshot, pool_filter_excludes_kernarg_and_cpu)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U) << "no GPU agent found";

    // device VRAM: trackable, lands in the snapshot.
    float* dev = nullptr;
    ASSERT_EQ(hipMalloc(&dev, 4096), hipSuccess);
    ASSERT_NE(dev, nullptr);
    EXPECT_TRUE(mt::query_alloc(dev).trackable) << "device VRAM should be snapshot-trackable";
    EXPECT_TRUE(inventory_contains(dev, agent)) << "device VRAM missing from the agent snapshot";

    // host memory: goes through interception, must not land in the GPU agent's snapshot.
    float* host = nullptr;
    ASSERT_EQ(hipHostMalloc(reinterpret_cast<void**>(&host), 4096), hipSuccess);
    ASSERT_NE(host, nullptr);
    EXPECT_FALSE(inventory_contains(host, agent)) << "host memory leaked into the agent snapshot";

    // kernarg: nothing routes it through the tracker, so classify a real kernarg pointer directly.
    auto cache = agent::get_agent_cache(agent);
    ASSERT_TRUE(cache.has_value()) << "no agent cache for the GPU agent";
    const auto kernarg_pool = cache->kernarg_pool();
    ASSERT_NE(kernarg_pool.handle, 0U) << "GPU agent has no kernarg pool";

    void* karg = nullptr;
    ASSERT_EQ(hsa_amd_memory_pool_allocate(kernarg_pool, 256, 0, &karg), HSA_STATUS_SUCCESS);
    ASSERT_NE(karg, nullptr);
    EXPECT_FALSE(mt::query_alloc(karg).trackable)
        << "kernarg memory must be excluded from snapshots (a stale restore faults the GPU)";
    EXPECT_FALSE(inventory_contains(karg, agent))
        << "kernarg pointer present in the agent snapshot";
    EXPECT_EQ(hsa_amd_memory_pool_free(karg), HSA_STATUS_SUCCESS);

    EXPECT_EQ(hipHostFree(host), hipSuccess);
    ASSERT_EQ(hipFree(dev), hipSuccess);
}

// Snapshots must exclude allocations carrying HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG from the main
// inventory (HIP kernarg pools / profiler buffers share that flag). When the allocation is
// otherwise trackable (coarse device VRAM -- what a direct-HSA app may put behind the flag), it is
// recorded in the unsupported side inventory. snap() does not decline on that side inventory: the
// HIP runtime routinely keeps trackable+executable allocations live, so declining would disable
// replay for ordinary HIP apps. Assert the inventory exclusion (and side-table bookkeeping)
// directly via the intercepted HSA table so the check does not depend on replay-window
// serialization.
TEST(kernel_replay_snapshot, executable_flag_excluded_from_inventory)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U) << "no GPU agent found";

    struct pool_pick_t
    {
        hsa_amd_memory_pool_t pool{};
        bool                  found = false;
    } pick{};

    (void) hsa_amd_agent_iterate_memory_pools(
        agent,
        [](hsa_amd_memory_pool_t p, void* data) -> hsa_status_t {
            auto*             out = static_cast<pool_pick_t*>(data);
            hsa_amd_segment_t segment{};
            if(hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
               HSA_STATUS_SUCCESS)
                return HSA_STATUS_SUCCESS;
            if(segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
            uint32_t flags = 0;
            if(hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
               HSA_STATUS_SUCCESS)
                return HSA_STATUS_SUCCESS;
            constexpr uint32_t kFine    = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED;
            constexpr uint32_t kKernarg = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT;
            if((flags & kFine) != 0 || (flags & kKernarg) != 0) return HSA_STATUS_SUCCESS;
            out->pool  = p;
            out->found = true;
            return HSA_STATUS_INFO_BREAK;
        },
        &pick);

    if(!pick.found) GTEST_SKIP() << "no coarse global memory pool on agent";

    // Interceptor wrappers are installed on the runtime-facing HSA table, not on
    // get_amd_ext_table()'s internal (unwrapped) copy. tracking_pool_allocate/free invoke those
    // same wrappers so this unit test exercises the executable-flag path directly.
    constexpr uint32_t kExecutableFlag = (1U << 2);  // HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG
    void*              ptr             = nullptr;
    ASSERT_EQ(mt::tracking_pool_allocate(pick.pool, 4096, kExecutableFlag, &ptr),
              HSA_STATUS_SUCCESS);
    ASSERT_NE(ptr, nullptr);

    EXPECT_FALSE(inventory_contains(ptr, agent))
        << "executable-flag allocation must not enter the snapshot inventory";

    const auto q = mt::query_alloc(ptr);
    if(q.trackable)
    {
        EXPECT_EQ(mt::unsupported_executable(agent).count(ptr), 1U)
            << "trackable+executable allocation must enter the unsupported side inventory";
        EXPECT_TRUE(mt::agent_has_unsupported_executable(agent));
    }

    ASSERT_EQ(mt::tracking_pool_free(ptr), HSA_STATUS_SUCCESS);
    EXPECT_EQ(mt::unsupported_executable(agent).count(ptr), 0U)
        << "side inventory must clear this pointer on free";
}

// A __device__ module global mutated by a kernel must be reverted by restore(). It is not a
// hipMalloc allocation -- it lives in the loaded executable's data segment and is captured only by
// snap()'s HSA_SYMBOL_KIND_VARIABLE path. Without that path this reads kBase+1 after restore.
TEST(kernel_replay_snapshot, restore_reverts_module_variable)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U) << "no GPU agent found";

    constexpr int kBase = 7;
    kernel_launch::set_module_counter(kBase);
    ASSERT_EQ(kernel_launch::read_module_counter(), kBase) << "failed to seed __device__ global";

    auto snapshot = msnp::snap(agent);

    kernel_launch::bump_module_counter();
    sync_ok();
    ASSERT_EQ(kernel_launch::read_module_counter(), kBase + 1) << "kernel mutation did not land";

    ASSERT_TRUE(msnp::restore(snapshot));
    EXPECT_EQ(kernel_launch::read_module_counter(), kBase)
        << "module variable (__device__ global) was not restored by snapshot/restore";
}

// The replay scenario for a module global: N passes each bump it; a restore between passes must
// prevent accumulation, so the final value stays kBase (each pass reverts kBase+1 -> kBase), never
// kBase + N. A no-op (missing) module-variable restore would leave kBase + N.
TEST(kernel_replay_snapshot, restore_prevents_module_variable_accumulation_across_passes)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U) << "no GPU agent found";

    constexpr int kBase  = 0;
    constexpr int passes = 5;
    kernel_launch::set_module_counter(kBase);

    auto snapshot = msnp::snap(agent);

    for(int pass = 0; pass < passes; ++pass)
    {
        kernel_launch::bump_module_counter();
        sync_ok();
        ASSERT_EQ(kernel_launch::read_module_counter(), kBase + 1) << "mutation, pass " << pass;

        ASSERT_TRUE(msnp::restore(snapshot));
        ASSERT_EQ(kernel_launch::read_module_counter(), kBase) << "post-restore, pass " << pass;
    }

    EXPECT_EQ(kernel_launch::read_module_counter(), kBase)
        << "module variable accumulated across passes instead of being restored";
}

TEST(kernel_replay_snapshot, rerecording_the_same_address_gets_a_new_allocation_lifetime)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U);
    void* ptr = nullptr;
    ASSERT_EQ(hipMalloc(&ptr, 4096), hipSuccess);
    const auto before = mt::snap_allocation_identity(agent);
    const auto first  = before.find(ptr);
    ASSERT_NE(first, before.end());
    EXPECT_NE(first->second.lifetime_id, 0U);
    EXPECT_TRUE(mt::allocations_match(agent, before));

    // Model address reuse without depending on HIP's allocator choosing the same address again.
    mt::record_free(ptr);
    mt::record_alloc(ptr, 4096);
    const auto after  = mt::snap_allocation_identity(agent);
    const auto second = after.find(ptr);
    ASSERT_NE(second, after.end());
    EXPECT_EQ(second->second.size, first->second.size);
    EXPECT_NE(second->second.lifetime_id, first->second.lifetime_id);
    EXPECT_FALSE(mt::allocations_match(agent, before));
    EXPECT_EQ(hipFree(ptr), hipSuccess);
}

TEST(kernel_replay_snapshot, restore_with_locked_inventory_copies_without_relocking_tracker)
{
    if(!ensure_live_tracking()) GTEST_SKIP() << "could not activate rocprofiler / no HIP GPU";

    const auto agent = gpu_agent();
    ASSERT_NE(agent.handle, 0U);
    void* ptr = nullptr;
    ASSERT_EQ(hipMalloc(&ptr, sizeof(int)), hipSuccess);
    ASSERT_EQ(hipMemset(ptr, 0, sizeof(int)), hipSuccess);
    sync_ok();
    const auto identity = mt::snap_allocation_identity(agent);
    const auto snapshot = msnp::snap(agent);
    ASSERT_TRUE(snapshot.complete());
    ASSERT_EQ(hipMemset(ptr, 0xFF, sizeof(int)), hipSuccess);
    sync_ok();

    const auto restored = mt::inventory().rlock([&](const auto& inventory) {
        return mt::allocations_match(agent, identity, inventory) &&
               msnp::restore(snapshot, inventory);
    });
    EXPECT_TRUE(restored);
    auto value = -1;
    EXPECT_EQ(hipMemcpy(&value, ptr, sizeof(value), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(value, 0);
    EXPECT_EQ(hipFree(ptr), hipSuccess);
}
