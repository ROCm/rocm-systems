/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Async-contract tests for the SDMA-disabled fallback of
 * hsa_amd_memory_async_batch_copy() (ROCM-34644).
 *
 * When SDMA is disabled the batch copy is serviced by a shader blit. Before the
 * fix, that fallback blocked the calling thread on the dependency signals
 * (sig->WaitRelaxed(..., HSA_WAIT_STATE_BLOCKED)) and then copied synchronously,
 * so hsa_amd_memory_async_batch_copy did not return until every dependency was
 * satisfied - breaking the asynchronous contract of the API. The fix submits the
 * copies to the blit behind the dependency signals and returns immediately. For
 * a multi-entry op the shared completion signal is pre-incremented by (n - 1) so
 * the n per-entry decrements net to the op's single completion.
 *
 * Only the SDMA-disabled path exercises this fallback, so these tests SKIP unless
 * HSA_ENABLE_SDMA=0 (read once at hsa_init, so the test cannot set it itself) -
 * a passing run under any other configuration would say nothing about the fix.
 *
 * No main() is defined here - these register with the rocrtst64 binary's gtest
 * main, as in the other files in this directory.
 */

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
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

uint64_t SixtySecondTimeout() {
  uint64_t tps = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &tps);
  return (tps != 0) ? tps * 60 : UINT64_MAX;
}

hsa_amd_memory_copy_op_t MakeLinearOp(hsa_agent_t agent, const void* src, void* dst, size_t size,
                                      hsa_signal_t completion) {
  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = 0;
  op.completion_signal = completion;
  op.src = const_cast<void*>(src);
  op.src_agent = agent;
  op.dst = dst;
  op.dst_agent = agent;
  op.size = size;
  return op;
}

class BatchCopyFallbackContract : public ::testing::Test {
 protected:
  void SetUp() override {
    // This gtest is older than GTEST_SKIP, so gate with a flag the tests check.
    const char* sdma = std::getenv("HSA_ENABLE_SDMA");
    if (sdma == nullptr || std::string(sdma) != "0") {
      skip_ = true;
      Note("BatchCopyFallbackContract: set HSA_ENABLE_SDMA=0 to exercise the fallback; not run");
      return;
    }
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    inited_ = true;
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectGpu, &gpus_));
    ASSERT_FALSE(gpus_.empty()) << "no GPU agent on this system";
  }
  void TearDown() override {
    if (inited_) EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down());
  }

  // One dependency-free batch copy to warm the lazily-created blits (the
  // BlitDevToDev copy engine and the BlitHostToDev SDMA-availability probe), so
  // the timing window in the test below measures only the submit, not one-time
  // queue/shader setup.
  void WarmBlits(hsa_agent_t gpu, hsa_amd_memory_pool_t pool) {
    PoolAlloc s, d;
    ASSERT_EQ(HSA_STATUS_SUCCESS, s.Allocate(pool, 64));
    ASSERT_EQ(HSA_STATUS_SUCCESS, d.Allocate(pool, 64));
    ScopedSignal c;
    ASSERT_EQ(HSA_STATUS_SUCCESS, c.Create(1));
    hsa_amd_memory_copy_op_t op = MakeLinearOp(gpu, s.ptr, d.ptr, 64, c.signal);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr));
    ASSERT_EQ(0, hsa_signal_wait_scacquire(c.signal, HSA_SIGNAL_CONDITION_EQ, 0,
                                           SixtySecondTimeout(), HSA_WAIT_STATE_BLOCKED));
  }

  std::vector<hsa_agent_t> gpus_;
  bool inited_ = false;
  bool skip_ = false;
};

// hsa_amd_memory_async_batch_copy() must return before a copy gated on an
// unsatisfied dependency runs. A background thread satisfies the dependency
// after kDelayMs; the submit call must return in well under that time. Pre-fix,
// the fallback blocked the caller on the dependency, so the submit would not
// return until ~kDelayMs - failing the assertion (not hanging, since the thread
// always releases the dependency).
TEST_F(BatchCopyFallbackContract, ReturnsBeforeHeldDependency) {
  if (skip_) return;
  constexpr size_t kBytes = 4096;
  constexpr int kDelayMs = 500;
  constexpr int kAsyncBudgetMs = 200;  // a true async return is sub-millisecond

  for (hsa_agent_t gpu : gpus_) {
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    ASSERT_NE(0u, pool.handle) << "no coarse-grained global pool on " << AgentName(gpu);
    WarmBlits(gpu, pool);

    PoolAlloc src, dst;
    ASSERT_EQ(HSA_STATUS_SUCCESS, src.Allocate(pool, kBytes));
    ASSERT_EQ(HSA_STATUS_SUCCESS, dst.Allocate(pool, kBytes));

    std::vector<uint8_t> pattern(kBytes), zero(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) pattern[i] = static_cast<uint8_t>(i & 0xFF);
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(src.ptr, pattern.data(), kBytes));
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(dst.ptr, zero.data(), kBytes));

    ScopedSignal dep, completion;
    ASSERT_EQ(HSA_STATUS_SUCCESS, dep.Create(1));  // held: copy must wait
    ASSERT_EQ(HSA_STATUS_SUCCESS, completion.Create(1));

    hsa_amd_memory_copy_op_t op = MakeLinearOp(gpu, src.ptr, dst.ptr, kBytes, completion.signal);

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
    // Captured in the same window as dep_still_held: the copy is gated on the held
    // dependency, so while it is still held the completion signal must not have
    // moved. A regression that returned quickly but dropped dep_signals (e.g. an
    // empty list) would complete the copy immediately and fail this - the opposite
    // failure to the blocking one the EXPECT_LT guards.
    const hsa_signal_value_t completion_while_held =
        hsa_signal_load_scacquire(completion.signal);
    const auto submit_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    EXPECT_EQ(HSA_STATUS_SUCCESS, submit) << AgentName(gpu) << ": batch copy submit failed";
    EXPECT_LT(submit_ms, kAsyncBudgetMs)
        << AgentName(gpu) << ": submit took " << submit_ms << " ms - it blocked on the dependency"
        << " instead of returning asynchronously";
    EXPECT_TRUE(dep_still_held)
        << AgentName(gpu) << ": submit did not return until the dependency was satisfied";
    if (dep_still_held) {
      EXPECT_EQ(1, completion_while_held)
          << AgentName(gpu) << ": the copy completed while its dependency was still held"
          << " - the dependency was not honoured";
    }

    satisfier.join();

    if (hsa_signal_wait_scacquire(completion.signal, HSA_SIGNAL_CONDITION_EQ, 0,
                                  SixtySecondTimeout(), HSA_WAIT_STATE_BLOCKED) != 0) {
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

// A multi-entry fallback copy must decrement its single shared completion signal
// exactly once overall - exercising the (n - 1) pre-add. A wrong pre-add would
// either hang (too high: the signal never reaches 0) or over-decrement (too low:
// the signal falls below 0). Submit a 3-entry op, wait for the signal to reach
// 0, then confirm after a settle that it is still exactly 0 (not negative) and
// that every entry's bytes were moved.
TEST_F(BatchCopyFallbackContract, MultiEntryDecrementsOnce) {
  if (skip_) return;
  constexpr size_t kBytes = 4096;
  constexpr uint16_t kEntries = 3;

  for (hsa_agent_t gpu : gpus_) {
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    ASSERT_NE(0u, pool.handle) << "no coarse-grained global pool on " << AgentName(gpu);

    std::vector<PoolAlloc> srcs(kEntries), dsts(kEntries);
    std::vector<void*> src_ptrs(kEntries), dst_ptrs(kEntries);
    std::vector<hsa_agent_t> dst_agents(kEntries, gpu);
    std::vector<size_t> sizes(kEntries, kBytes);
    std::vector<std::vector<uint8_t>> pats(kEntries);
    std::vector<uint8_t> zero(kBytes, 0);

    for (uint16_t e = 0; e < kEntries; ++e) {
      ASSERT_EQ(HSA_STATUS_SUCCESS, srcs[e].Allocate(pool, kBytes));
      ASSERT_EQ(HSA_STATUS_SUCCESS, dsts[e].Allocate(pool, kBytes));
      src_ptrs[e] = srcs[e].ptr;
      dst_ptrs[e] = dsts[e].ptr;
      pats[e].resize(kBytes);
      for (size_t i = 0; i < kBytes; ++i)
        pats[e][i] = static_cast<uint8_t>((i + e * 37 + 1) & 0xFF);
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(srcs[e].ptr, pats[e].data(), kBytes));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(dsts[e].ptr, zero.data(), kBytes));
    }

    ScopedSignal completion;
    ASSERT_EQ(HSA_STATUS_SUCCESS, completion.Create(1));

    hsa_amd_memory_copy_op_t op;
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    op.num_entries = kEntries;
    op.completion_signal = completion.signal;
    op.src_agent = gpu;
    op.src_list = src_ptrs.data();
    op.dst_list = dst_ptrs.data();
    op.dst_agent_list = dst_agents.data();
    op.size_list = sizes.data();

    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr))
        << AgentName(gpu) << ": multi-entry batch copy submit failed";

    if (hsa_signal_wait_scacquire(completion.signal, HSA_SIGNAL_CONDITION_EQ, 0,
                                  SixtySecondTimeout(), HSA_WAIT_STATE_BLOCKED) != 0) {
      for (auto& a : srcs) a.Disown();
      for (auto& a : dsts) a.Disown();
      completion.Disown();
      FAIL() << "the multi-entry copy did not complete within the timeout on " << AgentName(gpu)
             << " - a pre-add that is too high would leave the signal above 0";
    }

    // Let any stray extra decrement land, then confirm the signal is exactly 0.
    // A pre-add that is too low would have driven it negative.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(0, hsa_signal_load_scacquire(completion.signal))
        << AgentName(gpu) << ": the shared completion signal is not 0 after a " << kEntries
        << "-entry op completed - the (n-1) pre-add is wrong";

    for (uint16_t e = 0; e < kEntries; ++e) {
      std::vector<uint8_t> readback(kBytes, 0);
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_memory_copy(readback.data(), dsts[e].ptr, kBytes));
      EXPECT_EQ(0, std::memcmp(readback.data(), pats[e].data(), kBytes))
          << AgentName(gpu) << ": entry " << e << " did not receive its bytes";
    }

    Note(AgentName(gpu) + ": 3-entry fallback copy completed, signal decremented exactly once");
  }
}

}  // namespace
