/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Async-contract test for the SDMA-disabled fallback of
 * hsa_amd_memory_async_batch_copy() (ROCM-34644).
 *
 * When SDMA is disabled the batch copy is serviced by a shader blit. Before the
 * fix, that fallback blocked the calling thread on the dependency signals
 * (sig->WaitRelaxed(..., HSA_WAIT_STATE_BLOCKED)) and then copied synchronously,
 * so hsa_amd_memory_async_batch_copy did not return until every dependency was
 * satisfied - breaking the asynchronous contract of the API. The fix submits the
 * copies to the blit behind the dependency signals and returns immediately.
 *
 * This test holds a dependency signal, submits a copy that waits on it, and
 * requires the submit call to return well before the dependency is satisfied.
 * A background thread satisfies the dependency after a fixed delay, so the
 * pre-fix (blocking) code FAILS the timing assertion rather than hanging, and
 * the copy still completes for the correctness check either way.
 *
 * Only the SDMA-disabled path exercises the fallback, so run with
 * HSA_ENABLE_SDMA=0 to make this discriminating; on the SDMA path the submit is
 * asynchronous regardless and the test passes trivially.
 *
 * No main() is defined here - these register with the rocrtst64 binary's gtest
 * main, as in the other files in this directory.
 */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

namespace {

std::string AgentName(hsa_agent_t agent) {
  char name[64] = {0};
  hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
  return std::string(name);
}

hsa_status_t CollectGpu(hsa_agent_t agent, void* data) {
  auto* gpus = static_cast<std::vector<hsa_agent_t>*>(data);
  hsa_device_type_t type;
  hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (type == HSA_DEVICE_TYPE_GPU) gpus->push_back(agent);
  return HSA_STATUS_SUCCESS;
}

void Note(const std::string& text) { std::cout << "[   INFO   ] " << text << std::endl; }

hsa_amd_memory_pool_t FindAllocatableCoarseGlobalPool(hsa_agent_t agent) {
  hsa_amd_memory_pool_t pool = {0};
  const hsa_status_t status = hsa_amd_agent_iterate_memory_pools(
      agent,
      [](hsa_amd_memory_pool_t p, void* data) {
        hsa_amd_segment_t segment;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
                HSA_STATUS_SUCCESS ||
            segment != HSA_AMD_SEGMENT_GLOBAL)
          return HSA_STATUS_SUCCESS;
        uint32_t flags = 0;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
                HSA_STATUS_SUCCESS ||
            (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) == 0)
          return HSA_STATUS_SUCCESS;
        bool alloc_allowed = false;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                         &alloc_allowed) != HSA_STATUS_SUCCESS ||
            !alloc_allowed)
          return HSA_STATUS_SUCCESS;
        *static_cast<hsa_amd_memory_pool_t*>(data) = p;
        return HSA_STATUS_INFO_BREAK;
      },
      &pool);
  EXPECT_TRUE(status == HSA_STATUS_SUCCESS || status == HSA_STATUS_INFO_BREAK)
      << "pool iteration failed on " << AgentName(agent) << " with status " << status;
  return pool;
}

struct PoolAlloc {
  void* ptr = nullptr;
  PoolAlloc() = default;
  PoolAlloc(const PoolAlloc&) = delete;
  PoolAlloc& operator=(const PoolAlloc&) = delete;
  ~PoolAlloc() {
    if (ptr != nullptr) hsa_amd_memory_pool_free(ptr);
  }
  hsa_status_t Allocate(hsa_amd_memory_pool_t pool, size_t bytes) {
    return hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr);
  }
  void Disown() { ptr = nullptr; }
};

struct ScopedSignal {
  hsa_signal_t signal = {0};
  ScopedSignal() = default;
  ScopedSignal(const ScopedSignal&) = delete;
  ScopedSignal& operator=(const ScopedSignal&) = delete;
  ~ScopedSignal() {
    if (signal.handle != 0) hsa_signal_destroy(signal);
  }
  hsa_status_t Create(hsa_signal_value_t initial) {
    return hsa_signal_create(initial, 0, nullptr, &signal);
  }
  void Disown() { signal.handle = 0; }
};

class BatchCopyFallbackContract : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectGpu, &gpus_));
    ASSERT_FALSE(gpus_.empty()) << "no GPU agent on this system";
  }
  void TearDown() override { EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down()); }
  std::vector<hsa_agent_t> gpus_;
};

// hsa_amd_memory_async_batch_copy() must return before a copy gated on an
// unsatisfied dependency runs. A background thread satisfies the dependency
// after kDelayMs; the submit call must return in well under that time. Pre-fix,
// the SDMA-disabled fallback blocked the caller on the dependency, so the submit
// would not return until ~kDelayMs - failing the assertion (not hanging, since
// the thread always releases the dependency).
TEST_F(BatchCopyFallbackContract, ReturnsBeforeHeldDependency) {
  constexpr size_t kBytes = 4096;
  constexpr int kDelayMs = 500;
  constexpr int kAsyncBudgetMs = 200;  // a true async return is sub-millisecond

  for (hsa_agent_t gpu : gpus_) {
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    ASSERT_NE(0u, pool.handle) << "no coarse-grained global pool on " << AgentName(gpu);

    PoolAlloc src, dst;
    ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(pool, kBytes));
    ASSERT_EQ(HSA_STATUS_SUCCESS, dst.Allocate(pool, kBytes));

    std::vector<uint8_t> pattern(kBytes), zero(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) pattern[i] = static_cast<uint8_t>(i & 0xFF);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(src.ptr, pattern.data(), kBytes));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(dst.ptr, zero.data(), kBytes));

    ScopedSignal dep, completion;
    ASSERT_EQ(HSA_STATUS_SUCCESS, dep.Create(1));         // held: copy must wait
    ASSERT_EQ(HSA_STATUS_SUCCESS, completion.Create(1));

    hsa_amd_memory_copy_op_t op;
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    op.num_entries = 0;
    op.completion_signal = completion.signal;
    op.src = src.ptr;
    op.src_agent = gpu;
    op.dst = dst.ptr;
    op.dst_agent = gpu;
    op.size = kBytes;

    // Release the dependency after a delay, from another thread.
    std::atomic<bool> released{false};
    std::thread satisfier([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(kDelayMs));
      released.store(true, std::memory_order_release);
      hsa_signal_store_screlease(dep.signal, 0);
    });

    const auto t0 = std::chrono::steady_clock::now();
    const hsa_status_t submit = hsa_amd_memory_async_batch_copy(&op, 1, 1, &dep.signal);
    const auto t1 = std::chrono::steady_clock::now();
    const bool dep_still_held = !released.load(std::memory_order_acquire);
    const auto submit_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    EXPECT_EQ(HSA_STATUS_SUCCESS, submit) << AgentName(gpu) << ": batch copy submit failed";
    EXPECT_LT(submit_ms, kAsyncBudgetMs)
        << AgentName(gpu) << ": submit took " << submit_ms << " ms - it blocked on the dependency"
        << " instead of returning asynchronously";
    EXPECT_TRUE(dep_still_held)
        << AgentName(gpu) << ": submit did not return until the dependency was satisfied";

    satisfier.join();

    // With the dependency now satisfied the copy runs; wait for it and check the
    // bytes moved (so a submit that returned early still did a real async copy).
    uint64_t tps = 0;
    hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &tps);
    const uint64_t timeout = (tps != 0) ? tps * 60 : UINT64_MAX;
    if (hsa_signal_wait_scacquire(completion.signal, HSA_SIGNAL_CONDITION_EQ, 0, timeout,
                                  HSA_WAIT_STATE_BLOCKED) != 0) {
      src.Disown();
      dst.Disown();
      completion.Disown();
      FAIL() << "the copy did not complete within the timeout on " << AgentName(gpu);
    }

    std::vector<uint8_t> readback(kBytes, 0);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dst.ptr, kBytes));
    EXPECT_EQ(0, std::memcmp(readback.data(), pattern.data(), kBytes))
        << AgentName(gpu) << ": the async copy completed but did not move the bytes";

    Note(AgentName(gpu) + ": batch copy returned in " + std::to_string(submit_ms) +
         " ms with the dependency still held, then completed the copy");
  }
}

}  // namespace
